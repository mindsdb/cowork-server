"""Start a new hosted session from the note reviewed in the window."""

from uuid import uuid4

import pytest

from cowork.factory.contract import FACTORY_COORDINATOR_PATH, LAUNCH_FAILED_PATH, SESSION_END_PATH, SESSION_RESUME_PATH
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import events_after
from cowork.factory.models import AskRow, FactoryEventRow, FactorySessionRow
from cowork.factory.records import read_session_record
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_coordinator import _start
from tests.factory.test_hosted_tab_relaunch import Agent, exited, launched, spawned, started, stop_now
from tests.factory.test_launch_go import DESKTOP, OWNER, START_HEADERS, _client, check, store  # noqa: F401
from tests.factory.test_session_resume import confirm, preview, write_note


@pytest.fixture(autouse=True)
def signed_in(monkeypatch):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)


async def open_note(client, subject, target, revision, missing=False, headers=START_HEADERS, start_line=None):
    return await client.post(SESSION_RESUME_PATH.format(session_id=subject) + "/continuation", headers=headers, json={
        "target_session_id": target, "revision": revision, "missing_transcript": missing,
        **({"start_line": start_line} if start_line is not None else {}),
    })


async def public_status(client, session_id):
    response = await client.get("/api/v1/factory/state", headers=DESKTOP)
    assert response.status_code == 200, response.text
    row = next(row for row in response.json()["sessions"] if row["session_id"] == session_id)
    return row["state"], row["line_code"], row["action_code"]


async def test_missing_transcript_uses_reviewed_note_once_and_preserves_lineage(store):
    from tests.factory.test_launch_go import _your_start_work

    folder = _your_start_work(metadata='  cowork.steps: "design: Design (stop)"\n')
    async with _client() as client:
        old = await launched(client=client, store=store)
        path = folder / "SKILL.md"
        path.write_text(path.read_text().replace("design: Design (stop)", "risks: Risks"))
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
        assert 'design ("Design", skill stop)' in go.json()["memory_md"]
        assert "risks" not in go.json()["memory_md"]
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
        retry = await preview(client=client, session_id=old.session_id, params={"missing_transcript": "true"})
        assert retry.status_code == 200
        opened_again = await open_note(client, old.session_id, old.session_id, retry.json()["revision"], True)
        assert opened_again.status_code == 200, opened_again.text
        successor = await check(client, session_id=str(uuid4()), ask_id=opened_again.json()["ask_id"])
        assert successor.status_code == 200, successor.text
        with read_transaction(db_uri=store.db_uri) as session:
            assert session.get(AskRow, opening["ask_id"]).state == "withdrawn"


async def test_a_broken_declaration_never_holds_an_agent_that_keeps_its_stages_steps(store):
    """The continued agent runs the steps its stage pinned, and its Resume shows no warning to confirm."""
    from tests.factory.test_launch_go import _your_start_work

    folder = _your_start_work(metadata='  cowork.steps: "design: Design (stop)"\n')
    async with _client() as client:
        old = await launched(client=client, store=store)
        path = folder / "SKILL.md"
        path.write_text(path.read_text().replace("design: Design (stop)", "design: Design [stop]"))
        write_note(store=store, agent=old, text="First version")
        await stop_now(client=client, agent=old)
        await exited(client=client, agent=old, quitting=True)
        shown = (await preview(client=client, session_id=old.session_id)).json()
        opened = await open_note(client, old.session_id, old.session_id, shown["revision"], True)
        assert opened.status_code == 200, opened.text
        go = await check(client, session_id=str(uuid4()), ask_id=opened.json()["ask_id"],
                         expected_opened_seq=opened.json()["opened_seq"])
    assert go.status_code == 200, go.text
    assert 'design ("Design", skill stop)' in go.json()["memory_md"]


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


@pytest.mark.parametrize("with_note", [True, False])
async def test_ended_coordinator_starts_from_its_reviewed_line_before_the_worker(store, with_note):
    async with _client() as client:
        worker = await launched(client=client, store=store)
        opened = await client.post(FACTORY_COORDINATOR_PATH, headers=START_HEADERS, json=_start(store.project_id))
        coord_id = str(uuid4())
        launch = await check(client, session_id=coord_id, ask_id=opened.json()["proposal_ask_id"])
        coord = Agent(session_id=coord_id, launch_seq=launch.json()["launch_seq"], conversation=str(uuid4()))
        await spawned(client=client, agent=coord)
        started(store=store, agent=coord)
        if with_note:
            write_note(store=store, agent=coord, text="Review dependencies", coordinator=True)
        line = None if with_note else "Read the updated plan"
        await stop_now(client=client, agent=worker)
        ended = await client.post(SESSION_END_PATH.format(session_id=coord_id), headers=DESKTOP, json={"ask_ids": []})
        assert ended.status_code == 204
        shown = (await preview(client=client, session_id=worker.session_id)).json()
        assert shown["coordinator"]["state"] == "done"
        changed = await confirm(client=client, session_id=worker.session_id, revision=shown["revision"],
                                edits=[{"session_id": coord_id, "markdown": "Read the updated plan"}])
        assert changed.status_code == 200, changed.text
        if not with_note:
            assert changed.json()["coordinator"]["note"] is None
            different = await open_note(client, worker.session_id, coord_id, changed.json()["revision"], start_line="Other")
            assert different.status_code == 409
        opening = await open_note(client, worker.session_id, coord_id, changed.json()["revision"], start_line=line)
        assert opening.status_code == 200, opening.text
        new_id = str(uuid4())
        go = await check(client, session_id=new_id, ask_id=opening.json()["ask_id"])
        assert go.status_code == 200, go.text
        assert (go.json()["work_item_id"], go.json()["start_line"]) == (None, "Read the updated plan")
        event = next(e for e in events_after(db_uri=store.db_uri, after=0) if e.session_id == new_id)
        assert event.data["started_by"] == "user"
        assert (event.data.get("continues"), event.data.get("attempt"), event.data.get("redo_of")) == (coord_id, 1, None)
        after = (await preview(client=client, session_id=worker.session_id)).json()
        assert after["agent"]["state"] == "stopped" and after["coordinator"] is None
        failed = await client.post(LAUNCH_FAILED_PATH.format(session_id=new_id), headers=DESKTOP, json={"reason": "spawn_failed"})
        assert failed.status_code == 204, failed.text
        retry = (await preview(client=client, session_id=worker.session_id)).json()
        assert retry["coordinator"]["session_id"] == coord_id
        reopened = await open_note(client, worker.session_id, coord_id, retry["revision"], start_line=line)
        assert reopened.status_code == 200, reopened.text
        second = await check(client, session_id=str(uuid4()), ask_id=reopened.json()["ask_id"],
                             expected_opened_seq=reopened.json()["opened_seq"])
        assert second.status_code == 200 and second.json()["start_line"] == "Read the updated plan"


async def test_missing_transcript_without_a_note_binds_only_the_typed_replacement_line(store):
    async with _client() as client:
        old = await launched(client=client, store=store)
        await stop_now(client=client, agent=old)
        await exited(client=client, agent=old, quitting=True)
        shown = (await preview(client=client, session_id=old.session_id)).json()
        assert shown["agent"]["note"] is None
        revision = shown["revision"]
        line = "Finish the remaining changes"
        async def opening(text):
            return await open_note(client, old.session_id, old.session_id, revision, True, start_line=text)
        assert (await opening(line)).status_code == 409
        edit = {"session_id": old.session_id, "markdown": line}
        confirmed = await confirm(client=client, session_id=old.session_id, revision=revision, edits=[edit], missing=True)
        assert confirmed.status_code == 200 and confirmed.json()["agent"]["note"] is None
        approved = await opening(line)
        assert approved.status_code == 200, approved.text
        other = {**edit, "markdown": "Use the corrected line"}
        revised = await confirm(client=client, session_id=old.session_id, revision=revision, edits=[other], missing=True)
        assert revised.status_code == 200
        assert (await check(client, session_id=str(uuid4()), ask_id=approved.json()["ask_id"])).status_code == 409
        current = await opening(other["markdown"])
        assert current.status_code == 200, current.text
        started_agent = await check(client, session_id=str(uuid4()), ask_id=current.json()["ask_id"])
        assert started_agent.status_code == 200 and started_agent.json()["start_line"] == other["markdown"]
