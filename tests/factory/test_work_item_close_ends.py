"""A closed work item's agents end once each one's note is in, or its wait is over (``work_item_close_ends``).

Each test closes a work item through the lifecycle route, reads the ready poll as desktop main does, and ends a due
agent through the end route with the close's body. Time passes by moving the close's ``closed_at`` back, so the Undo
toast's grace and the note's wait are measured as the poll measures them.
"""

from datetime import timedelta
from uuid import uuid4

import pytest

from cowork.factory import events
from cowork.factory.contract import HOSTED_TAB_EXIT_PATH, HOSTED_TAB_PATH, SESSION_END_PATH, STOP_NOW_PATH, STOP_READY_PATH
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.lifecycle_receipt import LifecycleReceipt, read_receipt, stored_receipt
from cowork.factory.models import FactoryHostedTab, FactorySessionRow, FactoryWorkItemRow
from cowork.factory.records import read_interventions
from cowork.factory.relaunch import restorable_tabs
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_item_close_ends import CLOSE_NOTE_WAIT, CLOSE_UNDO_GRACE
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory import test_start_box
from tests.factory.test_handoff_answers import _answer, _next_gates, _start_item, _submit_draft
from tests.factory.test_launch_go import DESKTOP, OWNER
from tests.factory.test_start_box import START
from tests.factory.test_wrap_up import _end, _turn

api = test_start_box.api
body = test_start_box.body


def _root(item_id: str) -> str:
    return f"/api/v1/factory/work-items/{item_id}"


def _scope(project_id: str, item_id: str, session_id: str) -> dict:
    return dict(user_id=OWNER, project_id=project_id, work_item_id=item_id, session_id=session_id, harness="claude_code")


def _row(uri: str, session_id: str) -> dict:
    with read_transaction(db_uri=uri) as db:
        return dict(db.get(FactorySessionRow, session_id).projection)


def _receipt(uri: str, item_id: str) -> LifecycleReceipt:
    with read_transaction(db_uri=uri) as db:
        return read_receipt(stored=db.get(FactoryWorkItemRow, item_id).lifecycle_receipt)


def _closed_ago(uri: str, item_id: str, elapsed: timedelta) -> None:
    """Move the close back by ``elapsed``, as if that much time passed since it."""
    with write_transaction(db_uri=uri) as db:
        item = db.get(FactoryWorkItemRow, item_id)
        receipt = read_receipt(stored=item.lifecycle_receipt)
        receipt.closed_at -= elapsed
        item.lifecycle_receipt = stored_receipt(receipt=receipt)


async def _close(client, item_id: str, *, stop: list[str] = ()) -> dict:
    """Close the item as the window does: read the check, confirm it, then send each chosen Stop."""
    check = (await client.post(_root(item_id) + "/done", headers=START, json={})).json()
    if check.get("needs_confirm"):
        check = (await client.post(_root(item_id) + "/done", headers=START, json={
            "confirm": True, "confirmation_token": check["confirmation_token"],
        })).json()
    assert check["closed"], check
    receipt = None
    for session_id in stop:
        receipt = receipt or check
        seq = next(agent["launch_seq"] for agent in check["running_agents"] if agent["session_id"] == session_id)
        reply = await client.post(STOP_NOW_PATH, headers={**DESKTOP, "X-Cowork-Launch-Seq": str(seq)}, json={
            "session_id": session_id, "how": "wrap_up", "close_work_item_id": item_id,
        })
        assert reply.status_code == 200, reply.text
    return check


async def _ready(client) -> dict:
    reply = await client.post(STOP_READY_PATH, headers=DESKTOP)
    assert reply.status_code == 200, reply.text
    return reply.json()


async def _close_end(client, session_id: str, item_id: str, launch_seq: int):
    return await client.post(SESSION_END_PATH.format(session_id=session_id), headers=DESKTOP, json={
        "close": {"work_item_id": item_id, "launch_seq": launch_seq},
    })


async def _idle_agent(client, uri, body, project_id, *, background: int = 0) -> tuple[str, str, dict]:
    """An agent whose turn ended. With ``background`` tasks it still has work, so a close lists it."""
    item_id, session_id = await _start_item(client, body, "feature")
    scope = _scope(project_id, item_id, session_id)
    _turn(uri, scope, 1)
    _end(uri, scope, 1, background=background)
    assert _row(uri, session_id)["state"] == ("waiting_outside" if background else "idle")
    return item_id, session_id, scope


async def _stop_now(client, session_id: str) -> None:
    reply = await client.post(STOP_NOW_PATH, headers=DESKTOP, json={"session_id": session_id})
    assert reply.status_code == 200, reply.text


async def test_a_close_lets_a_working_agent_finish_its_turn_before_the_note(
    api, body, factory_home, factory_work_item_project,
):
    """Only the person's own Pause sends a key to the running turn."""
    uri = factory_home.db_uri
    async with api as client:
        item_id, sid = await _start_item(client, body, "feature")
        scope = _scope(factory_work_item_project, item_id, sid)
        _turn(uri, scope, 1)
        await _close(client, item_id, stop=[sid])
        assert _row(uri, sid)["stop_attempt"]["phase"] == "awaiting_turn_end"
        assert (await _ready(client))["commands"] == []
        _end(uri, scope, 1)
        note, = (await _ready(client))["commands"]
        assert (note["how"], note["step"]) == ("wrap_up", "note")


async def test_close_ends_an_agent_stopped_before_it_once_the_toast_is_gone(
    api, body, factory_home, factory_work_item_project,
):
    """The parity case: an agent the user stopped earlier keeps its process at its prompt until the close ends it."""
    uri = factory_home.db_uri
    async with api as client:
        item_id, sid, _ = await _idle_agent(client, uri, body, factory_work_item_project)
        await _stop_now(client, sid)
        assert _row(uri, sid)["state"] == "stopped"
        seq = _row(uri, sid)["launch_seq"]
        await _close(client, item_id)
        assert _receipt(uri, item_id).ends == {sid: seq}

        waiting = await _ready(client)
        assert "ending_agents" not in waiting and waiting["pending"]
        refused = await _close_end(client, sid, item_id, seq)
        assert refused.status_code == 409 and refused.json()["detail"] == "close_end_not_due"
        assert _row(uri, sid)["state"] == "stopped"

        _closed_ago(uri, item_id, CLOSE_UNDO_GRACE)
        due = await _ready(client)
        assert due["ending_agents"] == [{"session_id": sid, "work_item_id": item_id, "launch_seq": seq}]
        assert due["pending"]
        for forged in ({"work_item_id": "another-item", "launch_seq": seq}, {"work_item_id": item_id, "launch_seq": seq + 1}):
            reply = await client.post(SESSION_END_PATH.format(session_id=sid), headers=DESKTOP, json={"close": forged})
            assert reply.status_code == 409, reply.text
        both = await client.post(SESSION_END_PATH.format(session_id=sid), headers=DESKTOP, json={
            "close": {"work_item_id": item_id, "launch_seq": seq}, "ask_ids": [],
        })
        assert both.status_code == 422

        ended = await _close_end(client, sid, item_id, seq)
        assert ended.status_code == 204, ended.text
        # A retry after a lost answer ends nothing more and still answers 204, so desktop main ends the process.
        assert (await _close_end(client, sid, item_id, seq)).status_code == 204
        quiet = await _ready(client)

    assert "ending_agents" not in quiet and not quiet["pending"]
    assert _row(uri, sid)["state"] == "done"
    end, = [row for row in events_after(db_uri=uri, after=0) if row.kind == "session.ended" and row.session_id == sid]
    assert (end.source, end.data["reason"]) == ("launcher", events.CLOSE_END_REASON)
    with read_transaction(db_uri=uri) as db:
        assert db.get(FactoryHostedTab, sid).closed_at is not None
    assert _receipt(uri, item_id).ends is None
    # The close is no click on the agent, so Records counts no End.
    assert [entry.kind for entry in read_interventions(db_uri=uri, session_id=sid) if entry.kind == "end"] == []


@pytest.mark.parametrize("action", ["done", "drop"])
async def test_a_signed_off_agent_at_rest_is_not_listed_and_ends_once_the_toast_is_gone(
    api, body, factory_home, factory_work_item_project, action,
):
    """The person signs Plan off and chooses Not now for Build. Plan sits Idle with nothing left to do, so the close
    asks nothing about it and ends it."""
    uri = factory_home.db_uri
    async with api as client:
        item_id, sid = await _start_item(client, body, "feature")
        scope = _scope(factory_work_item_project, item_id, sid)
        _turn(uri, scope, 1)
        item = next(item for item in read_factory_state(db_uri=uri, owner_user_id=OWNER).work_items if item.id == item_id)
        signed = _submit_draft(db_uri=uri, item=item, sid=sid, draft="Fix the login condition.")
        waiting = (await client.post(f"{_root(item_id)}/{action}", headers=START, json={})).json()
        assert [(agent["session_id"], agent["doing"]) for agent in waiting["running_agents"]] == [(sid, "needs_you")]
        assert [ask["session_id"] for ask in waiting["open_asks"]] == ([sid] if action == "done" else [])
        assert (await _answer(client, signed, "sign_off")).status_code == 200
        build, = _next_gates(uri, item_id)
        assert (await _answer(client, build, "not_now")).status_code == 200
        _end(uri, scope, 1)
        assert _row(uri, sid)["state"] == "idle"
        seq = _row(uri, sid)["launch_seq"]

        closed = (await client.post(f"{_root(item_id)}/{action}", headers=START, json={})).json()
        assert not closed["needs_confirm"] and closed["running_agents"] == [] and closed["undo_token"]
        waits = await _ready(client)
        assert "ending_agents" not in waits and waits["pending"]
        _closed_ago(uri, item_id, CLOSE_UNDO_GRACE)
        due = await _ready(client)
        assert due["ending_agents"] == [{"session_id": sid, "work_item_id": item_id, "launch_seq": seq}]
        assert (await _close_end(client, sid, item_id, seq)).status_code == 204
    assert _row(uri, sid)["state"] == "done"


async def test_undo_inside_the_toast_leaves_an_agent_at_rest_open(api, body, factory_home, factory_work_item_project):
    uri = factory_home.db_uri
    async with api as client:
        item_id, sid, _ = await _idle_agent(client, uri, body, factory_work_item_project)
        closed = await _close(client, item_id)
        assert _receipt(uri, item_id).finished == {sid: _row(uri, sid)["launch_seq"]}
        undone = await client.post("/api/v1/factory/work-items/bulk/undo", headers=START, json={"undo_token": closed["undo_token"]})
        assert undone.status_code == 200, undone.text
        quiet = await _ready(client)
    assert "ending_agents" not in quiet and not quiet["pending"]
    assert _row(uri, sid)["state"] == "idle"


async def test_a_restart_inside_the_toast_leaves_an_agent_at_rest_to_its_close_until_an_undo(
    api, body, factory_home, factory_work_item_project,
):
    """A restart reads the same receipt, so the close still ends the agent once the toast is gone, and an Undo gives
    its tab back to the restore."""
    uri = factory_home.db_uri
    async with api as client:
        item_id, sid, _ = await _idle_agent(client, uri, body, factory_work_item_project)
        closed = await _close(client, item_id)
        assert sid not in {tab.session_id for tab in restorable_tabs(db_uri=uri, owner=OWNER).tabs}
        assert (await _ready(client))["pending"]
        undone = await client.post("/api/v1/factory/work-items/bulk/undo", headers=START, json={"undo_token": closed["undo_token"]})
        assert undone.status_code == 200, undone.text
        assert sid in {tab.session_id for tab in restorable_tabs(db_uri=uri, owner=OWNER).tabs}
        assert not (await _ready(client))["pending"]


async def test_close_waits_for_the_note_of_an_agent_it_stops_then_ends_it_without_one(
    api, body, factory_home, factory_work_item_project,
):
    uri = factory_home.db_uri
    async with api as client:
        item_id, sid = await _start_item(client, body, "feature")
        scope = _scope(factory_work_item_project, item_id, sid)
        _turn(uri, scope, 1)
        assert _row(uri, sid)["state"] == "working"
        seq = _row(uri, sid)["launch_seq"]
        await _close(client, item_id, stop=[sid])

        _closed_ago(uri, item_id, CLOSE_UNDO_GRACE)
        writing = await _ready(client)
        assert "ending_agents" not in writing and writing["pending"]
        assert (await _close_end(client, sid, item_id, seq)).status_code == 409

        _closed_ago(uri, item_id, CLOSE_NOTE_WAIT - CLOSE_UNDO_GRACE)
        due = await _ready(client)
        assert due["ending_agents"] == [{"session_id": sid, "work_item_id": item_id, "launch_seq": seq}]
        assert (await _close_end(client, sid, item_id, seq)).status_code == 204
    assert _row(uri, sid)["state"] == "done"


async def test_close_ends_an_agent_it_stops_once_its_note_is_in(api, body, factory_home, factory_work_item_project):
    uri = factory_home.db_uri
    async with api as client:
        item_id, sid, scope = await _idle_agent(client, uri, body, factory_work_item_project)
        # A wakeup it set keeps the Idle agent listed, so the close can ask it to stop.
        with write_transaction(db_uri=uri) as db:
            row = db.get(FactorySessionRow, sid)
            row.projection = {**row.projection, "pending_wakeups": 1}
        seq = _row(uri, sid)["launch_seq"]
        await _close(client, item_id, stop=[sid])
        # An idle agent stops at once and keeps the note it wrote last.
        assert _row(uri, sid)["state"] == "stopped"
        _closed_ago(uri, item_id, CLOSE_UNDO_GRACE)
        due = await _ready(client)
    assert due["ending_agents"] == [{"session_id": sid, "work_item_id": item_id, "launch_seq": seq}]


async def test_agent_kept_running_ends_only_once_the_user_stops_it_and_comes_back_after_a_quit(
    api, body, factory_home, factory_work_item_project,
):
    uri = factory_home.db_uri
    async with api as client:
        item_id, sid, scope = await _idle_agent(client, uri, body, factory_work_item_project, background=1)
        seq = _row(uri, sid)["launch_seq"]
        await _close(client, item_id)
        _closed_ago(uri, item_id, CLOSE_NOTE_WAIT * 10)
        kept = await _ready(client)
        assert "ending_agents" not in kept and not kept["pending"]
        assert (await _close_end(client, sid, item_id, seq)).status_code == 409
        assert sid in {tab.session_id for tab in restorable_tabs(db_uri=uri, owner=OWNER).tabs}

        await _stop_now(client, sid)
        due = await _ready(client)
    assert due["ending_agents"] == [{"session_id": sid, "work_item_id": item_id, "launch_seq": seq}]


async def test_agent_that_cannot_stop_at_the_close_ends_once_the_toast_is_gone(
    api, body, factory_home, factory_work_item_project,
):
    """An agent still starting can't take a Stop, so the close ends it without a note."""
    uri = factory_home.db_uri
    async with api as client:
        item_id, sid = await _start_item(client, body, "feature")
        assert _row(uri, sid)["state"] == "starting"
        seq = _row(uri, sid)["launch_seq"]
        check = await _close(client, item_id)
        assert [agent["stop_capability"] for agent in check["running_agents"]] == [None]
        assert "ending_agents" not in await _ready(client)
        _closed_ago(uri, item_id, CLOSE_UNDO_GRACE)
        due = await _ready(client)
        assert due["ending_agents"] == [{"session_id": sid, "work_item_id": item_id, "launch_seq": seq}]
        assert (await _close_end(client, sid, item_id, seq)).status_code == 204
    # The close withdrew the item's asks, and its end opens none.
    assert [ask.ask_id for ask in read_factory_state(db_uri=uri).open_asks if ask.work_item_id == item_id] == []


async def test_undo_and_a_relaunch_leave_the_agent_to_the_user(api, body, factory_home, factory_work_item_project):
    uri = factory_home.db_uri
    async with api as client:
        item_id, sid, scope = await _idle_agent(client, uri, body, factory_work_item_project)
        await _stop_now(client, sid)
        seq = _row(uri, sid)["launch_seq"]
        check = await _close(client, item_id)
        undone = await client.post("/api/v1/factory/work-items/bulk/undo", headers=START, json={"undo_token": check["undo_token"]})
        assert undone.status_code == 200, undone.text
        assert _receipt(uri, item_id).closed_at is None and _receipt(uri, item_id).ends is None
        assert "ending_agents" not in await _ready(client)
        assert (await _close_end(client, sid, item_id, seq)).status_code == 409

        # Closed again, then relaunched, as a Library note's reopen relaunches the writer: the new launch owes no end.
        await _close(client, item_id)
        _closed_ago(uri, item_id, CLOSE_UNDO_GRACE)
        append_event(db_uri=uri, event=events.SessionLaunching(
            **scope, source="launcher", data=events.SessionLaunchingData(
                name=_row(uri, sid)["name"], flow_agent="start_work", mode="manual", launch_mode="own_login",
                relaunch="reopen",
            ),
        ))
        relaunch_seq = _row(uri, sid)["launch_seq"]
        assert relaunch_seq != seq
        assert "ending_agents" not in await _ready(client)
        refused = await _close_end(client, sid, item_id, relaunch_seq)
    assert refused.status_code == 409


async def test_restore_leaves_out_an_agent_its_close_ends(api, body, factory_home, factory_work_item_project):
    """A quit between the close and the note brings the agent back no more."""
    uri = factory_home.db_uri
    async with api as client:
        item_id, sid = await _start_item(client, body, "feature")
        _turn(uri, _scope(factory_work_item_project, item_id, sid), 1)
        assert sid in {tab.session_id for tab in restorable_tabs(db_uri=uri, owner=OWNER).tabs}
        await _close(client, item_id, stop=[sid])
    assert sid not in {tab.session_id for tab in restorable_tabs(db_uri=uri, owner=OWNER, include_stopped=True).tabs}


@pytest.mark.parametrize("state", ["interrupted", "failed"])
async def test_kept_agent_that_a_restart_interrupts_keeps_running(
    api, body, factory_home, factory_work_item_project, state,
):
    """Only the user's Stop ends an agent the user kept running: an interrupted or failed turn doesn't."""
    uri = factory_home.db_uri
    async with api as client:
        item_id, sid, scope = await _idle_agent(client, uri, body, factory_work_item_project, background=1)
        await _close(client, item_id)
        _turn(uri, scope, 2)
        if state == "interrupted":
            append_event(db_uri=uri, event=events.Interrupted(**scope, source="launcher", data=events.InterruptedData()))
        else:
            append_event(db_uri=uri, event=events.Failed(**scope, source="hook", data=events.FailedData(reason="api_error")))
        assert _row(uri, sid)["state"] == state
        _closed_ago(uri, item_id, CLOSE_NOTE_WAIT * 10)
        kept = await _ready(client)
    assert "ending_agents" not in kept and not kept["pending"]


async def test_close_end_is_the_launch_end_its_exit_and_a_late_spawn_answer_to(
    api, body, factory_home, factory_work_item_project,
):
    """The exit after a close's end is that end's own stop, and a spawn of the ended launch is refused, as after End
    agent (``session_launches.ended_by_user_in_transaction``). An Interrupted agent the close asked to stop ends too."""
    uri = factory_home.db_uri
    async with api as client:
        item_id, sid = await _start_item(client, body, "feature")
        scope = _scope(factory_work_item_project, item_id, sid)
        _turn(uri, scope, 1)
        seq = _row(uri, sid)["launch_seq"]
        await _close(client, item_id, stop=[sid])
        append_event(db_uri=uri, event=events.Interrupted(**scope, source="launcher", data=events.InterruptedData()))
        assert _row(uri, sid)["state"] == "interrupted"
        _closed_ago(uri, item_id, CLOSE_UNDO_GRACE)
        assert (await _ready(client))["ending_agents"] == [{"session_id": sid, "work_item_id": item_id, "launch_seq": seq}]
        assert (await _close_end(client, sid, item_id, seq)).status_code == 204
        assert _row(uri, sid)["state"] == "done"
        exited = await client.post(HOSTED_TAB_EXIT_PATH.format(session_id=sid), headers=DESKTOP,
                                   json={"quitting": False, "exit_code": None, "pid": 1234})
        assert exited.status_code == 204, exited.text
        assert (_row(uri, sid)["state"], _row(uri, sid)["line_code"]) == ("done", "done")
        late = await client.put(HOSTED_TAB_PATH.format(session_id=sid), headers=DESKTOP, json={
            "harness_session_id": str(uuid4()), "pid": 4321, "cwd": "/work", "worktree": None, "extra_dirs": [],
            "resume_effort": None, "permission_pick": None, "cowork_tools": "flags",
        })
    assert (late.status_code, late.json()["detail"]) == (404, "launch_ended")


async def test_agent_already_stopping_at_the_close_gets_the_note_wait(api, body, factory_home, factory_work_item_project):
    """A Stop the user sent before the close leaves no Stop for the close to offer, and its note still gets its wait."""
    uri = factory_home.db_uri
    async with api as client:
        item_id, sid = await _start_item(client, body, "feature")
        _turn(uri, _scope(factory_work_item_project, item_id, sid), 1)
        reply = await client.post(STOP_NOW_PATH, headers=DESKTOP, json={"session_id": sid, "how": "wrap_up"})
        assert reply.status_code == 200, reply.text
        assert _row(uri, sid)["stop_attempt"] is not None
        seq = _row(uri, sid)["launch_seq"]
        check = await _close(client, item_id)
        assert [agent["stop_capability"] for agent in check["running_agents"]] == [None]
        _closed_ago(uri, item_id, CLOSE_UNDO_GRACE)
        writing = await _ready(client)
        assert "ending_agents" not in writing and writing["pending"]
        _closed_ago(uri, item_id, CLOSE_NOTE_WAIT - CLOSE_UNDO_GRACE)
        due = await _ready(client)
    assert due["ending_agents"] == [{"session_id": sid, "work_item_id": item_id, "launch_seq": seq}]


async def test_an_item_open_again_owes_no_end(api, body, factory_home, factory_work_item_project):
    """Only a closed item's receipt ends its agents, whatever else the receipt still holds."""
    uri = factory_home.db_uri
    async with api as client:
        item_id, sid, _ = await _idle_agent(client, uri, body, factory_work_item_project)
        await _stop_now(client, sid)
        seq = _row(uri, sid)["launch_seq"]
        await _close(client, item_id)
        _closed_ago(uri, item_id, CLOSE_UNDO_GRACE)
        with write_transaction(db_uri=uri) as db:
            db.get(FactoryWorkItemRow, item_id).state = "in_progress"
        assert "ending_agents" not in await _ready(client)
        refused = await _close_end(client, sid, item_id, seq)
    assert refused.status_code == 409


async def test_agent_whose_process_exited_alone_keeps_its_resume(api, body, factory_home, factory_work_item_project):
    """No process is left to end, so the close leaves the agent and its Resume as they are."""
    uri = factory_home.db_uri
    async with api as client:
        item_id, sid = await _start_item(client, body, "feature")
        _turn(uri, _scope(factory_work_item_project, item_id, sid), 1)
        await _close(client, item_id, stop=[sid])
        exited = await client.post(HOSTED_TAB_EXIT_PATH.format(session_id=sid), headers=DESKTOP,
                                   json={"quitting": False, "exit_code": 1, "pid": 1234})
        assert exited.status_code == 204, exited.text
        _closed_ago(uri, item_id, CLOSE_NOTE_WAIT * 2)
        left = await _ready(client)
    assert "ending_agents" not in left and not left["pending"]
    assert _row(uri, sid)["state"] != "done"
