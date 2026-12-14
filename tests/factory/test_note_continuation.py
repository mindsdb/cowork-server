"""Start a new hosted session from the note reviewed in the window."""

from uuid import uuid4

import pytest

from cowork.factory.contract import FACTORY_COORDINATOR_PATH, LAUNCH_FAILED_PATH, SESSION_END_PATH, SESSION_RESUME_PATH
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import events_after
from cowork.factory.models import FactoryEventRow, FactorySessionRow
from cowork.factory.records import read_session_record
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_coordinator import _start
from tests.factory.test_hosted_tab_relaunch import Agent, exited, launched, spawned, started, stop_now
from tests.factory.test_launch_go import DESKTOP, OWNER, START_HEADERS, _client, check, store  # noqa: F401
from tests.factory.test_session_resume import confirm, preview, write_note


@pytest.fixture(autouse=True)
def signed_in(monkeypatch):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)


async def open_note(client, subject, target, revision, missing=False, headers=START_HEADERS):
    return await client.post(SESSION_RESUME_PATH.format(session_id=subject) + "/continuation", headers=headers, json={
        "target_session_id": target, "revision": revision, "missing_transcript": missing,
    })


async def public_status(client, session_id):
    response = await client.get("/api/v1/factory/state", headers=DESKTOP)
    assert response.status_code == 200, response.text
    row = next(row for row in response.json()["sessions"] if row["session_id"] == session_id)
    return row["state"], row["line_code"], row["action_code"]


async def test_missing_transcript_uses_reviewed_note_once_and_preserves_lineage(store):
    async with _client() as client:
        old = await launched(client=client, store=store)
        # A prior redo already advanced the attempt counter in this stored launch.
        with write_transaction(db_uri=store.db_uri) as session:
            launch = session.get(FactoryEventRow, old.launch_seq)
            launch.data = {**launch.data, "attempt": 3}
        write_note(store=store, agent=old, text="First version")
        await stop_now(client=client, agent=old)
        await exited(client=client, agent=old, quitting=True)
        shown = (await preview(client=client, session_id=old.session_id)).json()
        saved = await confirm(client=client, session_id=old.session_id, revision=shown["revision"],
                              edits=[{"session_id": old.session_id, "markdown": "Reviewed start line"}])
        assert saved.status_code == 200, saved.text
        revision = saved.json()["revision"]
        assert (await open_note(client, old.session_id, old.session_id, revision)).status_code == 409
        assert (await open_note(client, old.session_id, old.session_id, revision, True, headers={})).status_code != 200
        result = await open_note(client, old.session_id, old.session_id, revision, True)
        assert result.status_code == 200, result.text
        assert (await open_note(client, old.session_id, old.session_id, revision, True)).json() == result.json()
        opening = result.json()
        fresh = str(uuid4())
        go = await check(client, session_id=fresh, ask_id=opening["ask_id"], expected_opened_seq=opening["opened_seq"])
        assert go.status_code == 200, go.text
        assert go.json()["start_line"] == "Reviewed start line"
        assert (await check(client, session_id=str(uuid4()), ask_id=opening["ask_id"])).status_code == 409
        events = events_after(db_uri=store.db_uri, after=0)
        prior, continued = [e for e in events if e.kind == "session.launching"]
        assert (continued.session_id, continued.work_item_id, continued.data.get("flow_agent")) == (
            fresh, store.work_item_id, prior.data.get("flow_agent"),
        )
        assert (continued.data.get("continues"), continued.data.get("attempt"), continued.data.get("redo_of")) == (
            old.session_id, prior.data.get("attempt"), None,
        )
        record = read_session_record(db_uri=store.db_uri, session_id=fresh)
        assert (record.continues, record.attempt, record.redo_of) == (old.session_id, 3, None)
        with read_transaction(db_uri=store.db_uri) as session:
            assert session.get(FactorySessionRow, old.session_id).projection["line_code"] == "transcript_missing"
            assert session.get(FactorySessionRow, fresh).projection["resume_after_seq"] == 0
        assert await public_status(client, old.session_id) == ("done", "done", None)
        assert (await preview(client=client, session_id=old.session_id, params={"missing_transcript": "true"})).status_code == 409

        # A go may fail before its process starts. The historical row must offer another attempt.
        failed = await client.post(LAUNCH_FAILED_PATH.format(session_id=fresh), headers=DESKTOP, json={"reason": "spawn_failed"})
        assert failed.status_code == 204, failed.text
        assert await public_status(client, old.session_id) == ("done", "transcript_missing", "resume")
        assert (await preview(client=client, session_id=old.session_id, params={"missing_transcript": "true"})).status_code == 200


async def test_note_changed_after_opening_holds_the_go_and_preserves_the_stopped_agent(store):
    async with _client() as client:
        old = await launched(client=client, store=store)
        write_note(store=store, agent=old, text="First version")
        await stop_now(client=client, agent=old)
        shown = (await preview(client=client, session_id=old.session_id)).json()
        opening = await open_note(client, old.session_id, old.session_id, shown["revision"], True)
        assert opening.status_code == 200, opening.text
        write_note(store=store, agent=old, text="Different version")
        refused = await check(client, session_id=str(uuid4()), ask_id=opening.json()["ask_id"])
        assert refused.status_code == 409 and refused.json()["detail"] == "go_changed"
        after = (await preview(client=client, session_id=old.session_id)).json()
        assert after["agent"]["state"] == "stopped" and after["revision"] != shown["revision"]


async def test_ended_coordinator_starts_from_its_own_reviewed_note_before_the_worker(store):
    async with _client() as client:
        worker = await launched(client=client, store=store)
        opened = await client.post(FACTORY_COORDINATOR_PATH, headers=START_HEADERS, json=_start(store.project_id))
        coord_id = str(uuid4())
        launch = await check(client, session_id=coord_id, ask_id=opened.json()["proposal_ask_id"])
        coord = Agent(session_id=coord_id, launch_seq=launch.json()["launch_seq"], conversation=str(uuid4()))
        await spawned(client=client, agent=coord)
        started(store=store, agent=coord)
        write_note(store=store, agent=coord, text="Review dependencies", coordinator=True)
        await stop_now(client=client, agent=worker)
        ended = await client.post(SESSION_END_PATH.format(session_id=coord_id), headers=DESKTOP, json={"ask_ids": []})
        assert ended.status_code == 204
        shown = (await preview(client=client, session_id=worker.session_id)).json()
        assert shown["coordinator"]["state"] == "done"
        changed = await confirm(client=client, session_id=worker.session_id, revision=shown["revision"],
                                edits=[{"session_id": coord_id, "markdown": "Read the updated plan"}])
        assert changed.status_code == 200, changed.text
        opening = await open_note(client, worker.session_id, coord_id, changed.json()["revision"])
        assert opening.status_code == 200, opening.text
        new_id = str(uuid4())
        go = await check(client, session_id=new_id, ask_id=opening.json()["ask_id"])
        assert go.status_code == 200, go.text
        assert (go.json()["work_item_id"], go.json()["start_line"]) == (None, "Read the updated plan")
        event = next(e for e in events_after(db_uri=store.db_uri, after=0) if e.session_id == new_id)
        assert (event.data.get("continues"), event.data.get("attempt"), event.data.get("redo_of")) == (coord_id, 1, None)
        after = (await preview(client=client, session_id=worker.session_id)).json()
        assert after["agent"]["state"] == "stopped" and after["coordinator"] is None
        failed = await client.post(LAUNCH_FAILED_PATH.format(session_id=new_id), headers=DESKTOP, json={"reason": "spawn_failed"})
        assert failed.status_code == 204, failed.text
        retry = (await preview(client=client, session_id=worker.session_id)).json()
        assert retry["coordinator"]["session_id"] == coord_id
        reopened = await open_note(client, worker.session_id, coord_id, retry["revision"])
        assert reopened.status_code == 200, reopened.text
        second = await check(client, session_id=str(uuid4()), ask_id=reopened.json()["ask_id"],
                             expected_opened_seq=reopened.json()["opened_seq"])
        assert second.status_code == 200 and second.json()["start_line"] == "Read the updated plan"
