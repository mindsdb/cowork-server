"""A next agent's Start that waits on its open ask until the agent that holds its folder is between turns."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from sqlmodel import select

from cowork.coding.project_models import RepositoryResource
from cowork.factory import branch_worktrees, engine_branch_use, events as ev, work_item_branch
from cowork.factory.ask_answers import AskError
from cowork.factory.ask_broker import finish_in_transaction, reopen_launch_ask
from cowork.factory.claude_hook_mapping import TASK_NAME_MAX_CHARS, _task_name
from cowork.factory.contract import QUEUED_START_MAX_BYTES
from cowork.factory.event_stream import append_event
from cowork.factory.models import AskRow, FactorySendRecordRow, FactorySessionRow, FactoryWorkItemRow
from cowork.factory.handoff_answers import HandoffStart
from cowork.factory.queued_starts import HoldRequest, cancel_queued_start, hold_queued_start, read_queued_starts, require_queue
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_items import get_work_item_in_transaction
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory import test_handoff_answers as handoff
from tests.factory import test_start_box
from tests.factory.test_launch_go import OWNER, WINDOW
from tests.factory.test_start_box import PICK, START
from tests.factory.test_worktrees import make_repository

api = test_start_box.api
body = test_start_box.body

ASKS = "/api/v1/factory/asks"
LIST = "/api/v1/factory/queued-starts"


def _put(client, card, holder, *, headers=START, pick=PICK, accepted=None, **answer):
    return client.put(f"{ASKS}/{card.ask_id}/queued-start", headers=headers, json={
        "answer": {"decision": "start", "opened_seq": card.opened_seq, "pick": pick, "memory_level": "normal", **answer},
        "holder_session_id": holder, "accepted": accepted or {}, "branch_name": None, "ui_locale": "en",
    })


def _cancel(client, card, queued_at):
    return client.delete(f"{ASKS}/{card.ask_id}/queued-start", headers=START, params={"queued_at": queued_at})


def _hold(client, card, queued_at, **hold):
    return client.put(f"{ASKS}/{card.ask_id}/queued-start/hold", headers=START,
                      json={"queued_at": queued_at, "hold": {"code": "checks", **hold}})


async def _listed(client):
    response = await client.get(LIST, headers=WINDOW)
    assert response.status_code == 200, response.text
    return response.json()


def _shown(home, card):
    return next(ask for ask in read_factory_state(db_uri=home.db_uri).open_asks if ask.ask_id == card.ask_id).queued_start


def _holder(home, session_id, **fields):
    with write_transaction(db_uri=home.db_uri) as db:
        row = db.get(FactorySessionRow, session_id)
        row.projection = {**row.projection, "state_since": datetime.now(UTC).isoformat(), **fields}


@pytest.fixture
def parser(tmp_path, add_work_item_project_resources):
    add_work_item_project_resources(RepositoryResource(
        id="parser", name="parser", source_url="https://github.com/example/parser",
        local_path=str(make_repository(tmp_path, "parser")), default_branch="staging",
    ))


def _hook(home, session_id, event, **data):
    with read_transaction(db_uri=home.db_uri) as db:
        row = db.get(FactorySessionRow, session_id)
        envelope = {"user_id": row.user_id, "project_id": row.project_id, "session_id": session_id,
                    "work_item_id": row.projection["work_item_id"], "harness": "claude_code", "source": "hook"}
    append_event(db_uri=home.db_uri, event=event(**envelope, data=event.model_fields["data"].annotation(**data)))


def _turn_after_sign_off(home, session_id):
    """The turn that the sign-off's line starts in the agent."""
    _hook(home, session_id, ev.TurnStarted, turn_index=2, opened_by="user")


async def _build_signed_off(client, body, home, *, turn=True):
    """Build holds the branch's folder, and Review's ask is open after the person's sign-off, whose line started
    Build's next turn unless ``turn`` is off."""
    item_id, _ = await handoff._start_item(client, body, "feature")
    await handoff._gate(client, item_id)
    card = handoff._only_card(home)
    assert (await handoff._branch_start(client, card, pick=PICK)).status_code == 200
    build = await handoff._launch_writer(client, card)
    await handoff._gate(client, item_id, "sign_off")
    assert (await handoff._answer(client, handoff._only_card(home), "sign_off")).status_code == 200
    await handoff._gate(client, item_id)
    review = handoff._only_card(home)
    assert review.proposal.flow_agent == "review"
    if turn:
        _turn_after_sign_off(home, build)
    return build, review


@pytest.mark.parametrize("opener", ["task_notification", "peer_message"])
async def test_a_cut_turn_holds_the_queue_through_a_turn_the_person_did_not_open(api, body, factory_home, parser, opener):
    """Claude Code opens a turn by itself once a background task ends. That turn finishes nothing the person stopped."""
    async with api as client:
        build, card = await _build_signed_off(client, body, factory_home)
        assert (await _put(client, card, build)).status_code == 200
        assert _shown(factory_home, card).waits_on == "turn"
        _hook(factory_home, build, ev.TurnEnded, turn_index=2, reason="interrupt", user_stop=True, by_user=True)
        _hook(factory_home, build, ev.TurnStarted, turn_index=3, opened_by=opener)
        shown = _shown(factory_home, card)
        assert (shown.waits_on, shown.needs_you) == ("cut", True)
        _hook(factory_home, build, ev.TurnEnded, turn_index=3, reason="stop")
        assert _shown(factory_home, card).waits_on == "cut"
        assert await _listed(client) == {"ready": [], "waiting": 0}

        # The person's own message goes on with the work, so the queue waits for that turn as it did before.
        _hook(factory_home, build, ev.TurnStarted, turn_index=4, opened_by="user")
        assert _shown(factory_home, card).waits_on == "turn"
        _hook(factory_home, build, ev.TurnEnded, turn_index=4, reason="stop")
        assert [ready["ask_id"] for ready in (await _listed(client))["ready"]] == [card.ask_id]


async def test_a_start_clicked_after_the_cut_queues_behind_the_turn_that_runs(api, body, factory_home, parser):
    async with api as client:
        build, card = await _build_signed_off(client, body, factory_home)
        assert (await _put(client, card, build)).status_code == 200
        _hook(factory_home, build, ev.TurnEnded, turn_index=2, reason="interrupt", user_stop=True, by_user=True)
        _hook(factory_home, build, ev.TurnStarted, turn_index=3, opened_by="task_notification")
        assert _shown(factory_home, card).waits_on == "cut"
        assert (await _put(client, card, build)).status_code == 200
        assert _shown(factory_home, card).waits_on == "turn"
        _hook(factory_home, build, ev.TurnEnded, turn_index=3, reason="stop")
        assert [ready["ask_id"] for ready in (await _listed(client))["ready"]] == [card.ask_id]


async def test_a_start_waits_for_the_working_build_and_starts_once_it_is_idle(api, body, factory_home, parser):
    async with api as client:
        build, card = await _build_signed_off(client, body, factory_home)
        _holder(factory_home, build, state="working")
        queued = await _put(client, card, build)
        assert queued.status_code == 200, queued.text
        queued_at = queued.json()["queued_at"]

        shown = _shown(factory_home, card)
        assert (shown.waits_on, shown.needs_you, shown.hold) == ("turn", False, None)
        assert (shown.holder.session_id, shown.holder.flow_agent) == (build, "build")
        assert (shown.click.pick.model, shown.click.start_line, shown.click.warnings) == (PICK["model"], None, [])
        assert await _listed(client) == {"ready": [], "waiting": 1}
        answer = {"pick": PICK, "memory_level": "normal", "queued_at": queued_at}
        early = await handoff._answer(client, card, "start", **answer)
        assert (early.status_code, early.json()) == (409, {"reason": "queue_waits"})

        _holder(factory_home, build, state="idle")
        listed = await _listed(client)
        ready, = listed["ready"]
        assert listed["waiting"] == 0 and _shown(factory_home, card).waits_on == "ready"
        assert (ready["ask_id"], ready["queued_at"], ready["flow_agent"], ready["expected_holder"]) == (
            card.ask_id, queued_at, "review", build)
        # The click comes back as the window sent it, so a field it left out stays out.
        assert ready["answer"] == {"decision": "start", "opened_seq": card.opened_seq, "pick": PICK, "memory_level": "normal"}

        changed = await handoff._answer(client, card, "start", **{**answer, "memory_level": "critical"})
        assert (changed.status_code, changed.json()) == (409, {"reason": "queue_changed"})
        go = await handoff._answer(client, card, "start", **answer)
        assert go.status_code == 200, go.text
        again = await handoff._answer(client, card, "start", **answer)
        assert (again.status_code, again.json()) == (409, {"reason": "ask_closed"})
        assert await _listed(client) == {"ready": [], "waiting": 0}
        late = await _cancel(client, card, queued_at)
        assert (late.status_code, late.json()) == (409, {"reason": "start_began"})
    with read_transaction(db_uri=factory_home.db_uri) as db:
        row = db.get(AskRow, card.ask_id)
        assert (row.state, row.decision, row.go_by, row.queued_start) == ("answered", "start", "click", None)


async def test_cancel_ends_the_queue_and_start_works_again(api, body, factory_home, parser):
    async with api as client:
        build, card = await _build_signed_off(client, body, factory_home)
        _holder(factory_home, build, state="working")
        first = (await _put(client, card, build)).json()["queued_at"]
        for _ in range(2):
            canceled = await _cancel(client, card, first)
            assert (canceled.status_code, canceled.json()) == (200, {"canceled": True})
        assert _shown(factory_home, card) is None
        _holder(factory_home, build, state="idle")
        assert await _listed(client) == {"ready": [], "waiting": 0}
        stale = await handoff._answer(client, card, "start", pick=PICK, memory_level="normal", queued_at=first)
        assert (stale.status_code, stale.json()) == (409, {"reason": "queue_changed"})

        _holder(factory_home, build, state="working")
        second = (await _put(client, card, build)).json()["queued_at"]
        old = await _cancel(client, card, first)
        assert (old.status_code, old.json()) == (409, {"reason": "queue_changed"})
        assert _shown(factory_home, card).queued_at == datetime.fromisoformat(second)
        # The person's own Start needs no queue, and its go ends the one that stands.
        assert (await handoff._answer(client, card, "start", pick=PICK)).status_code == 200


@pytest.mark.parametrize(("fields", "waits_on", "needs_you", "task"), [
    ({"state": "needs_you"}, "turn", False, None),
    ({"state": "limit_reached"}, "turn", False, None),
    ({"state": "stopping"}, "turn", False, None),
    ({"state": "idle", "deleted_turn_index": 3}, "turn", False, None),
    ({"state": "stopped"}, "cut", True, None),
    ({"state": "failed"}, "cut", True, None),
    ({"state": "interrupted"}, "cut", True, None),
    ({"state": "idle", "interrupted_step_at": "2027-01-01T12:00:00Z"}, "cut", True, None),
    ({"state": "waiting_outside", "background_tasks": 1, "background_task": "pnpm dev"}, "background", True, "pnpm dev"),
    ({"state": "idle", "background_tasks": 1, "background_task": None}, "background", True, None),
    ({"state": "idle", "pending_wakeups": 1, "background_task": "pnpm dev"}, "background", True, None),
    ({"state": "working", "harness": "codex_tab", "watch_level": "telemetry"}, "end_agent", True, None),
])
async def test_each_state_of_the_holder(api, body, factory_home, parser, fields, waits_on, needs_you, task):
    async with api as client:
        build, card = await _build_signed_off(client, body, factory_home)
        _holder(factory_home, build, state="working")
        queued_at = (await _put(client, card, build)).json()["queued_at"]
        _holder(factory_home, build, **fields)
        shown = _shown(factory_home, card)
        assert (shown.waits_on, shown.needs_you, shown.task) == (waits_on, needs_you, task)
        assert await _listed(client) == {"ready": [], "waiting": 0 if needs_you else 1}
        refused = await handoff._answer(client, card, "start", pick=PICK, memory_level="normal", queued_at=queued_at)
        assert (refused.status_code, refused.json()) == (409, {"reason": "queue_waits"})


async def test_text_on_its_way_to_an_idle_build_keeps_the_queue(api, body, factory_home, parser):
    async with api as client:
        build, card = await _build_signed_off(client, body, factory_home)
        _holder(factory_home, build, state="working")
        await _put(client, card, build)
        with write_transaction(db_uri=factory_home.db_uri) as db:
            row = db.get(FactorySessionRow, build)
            now = datetime.now(UTC)
            db.add(FactorySendRecordRow(
                record_id="queued-text", owner_user_id=OWNER, project_id=row.project_id, session_id=build,
                agent_name="Build", harness="claude_code", box="chat", state="queued", text="Run the tests again",
                launch_seq=row.projection["launch_seq"], created_at=now, updated_at=now,
            ))
        _holder(factory_home, build, state="idle")
        assert await _listed(client) == {"ready": [], "waiting": 1}


async def test_an_idle_build_that_still_asks_something_keeps_the_queue(api, body, factory_home, parser):
    async with api as client:
        build, card = await _build_signed_off(client, body, factory_home)
        _holder(factory_home, build, state="working")
        await _put(client, card, build)
        with write_transaction(db_uri=factory_home.db_uri) as db:
            signed = db.exec(select(AskRow).where(AskRow.session_id == build, AskRow.kind == "sign_off")).one()
            db.add(AskRow(**{**signed.model_dump(), "ask_id": "build-question", "opened_seq": 10_000, "kind": "question",
                             "state": "open", "handoff": None, "decision": None, "answered_at": None,
                             "go_used_at": None}))
        _holder(factory_home, build, state="idle")
        assert _shown(factory_home, card).waits_on == "turn"
        assert await _listed(client) == {"ready": [], "waiting": 1}


async def test_an_idle_engine_that_still_runs_an_operation_keeps_the_queue(api, body, factory_home, parser, monkeypatch):
    """The engine takes its next turn before the projection reads working."""
    async with api as client:
        build, card = await _build_signed_off(client, body, factory_home)
        _holder(factory_home, build, state="working", harness="codex_engine")
        await _put(client, card, build)
        _holder(factory_home, build, state="idle")
        monkeypatch.setattr(branch_worktrees, "check_branch_input", lambda **_: None)
        task = SimpleNamespace(id=build, factory_owned=True)
        with engine_branch_use.engine_workspace_use(db_uri=factory_home.db_uri, task=task):
            assert await _listed(client) == {"ready": [], "waiting": 1}
        ready, = (await _listed(client))["ready"]
        assert ready["ask_id"] == card.ask_id


async def test_the_sign_offs_line_reaches_build_before_the_start(api, body, factory_home, parser):
    """An idle Build that hasn't read the sign-off's line yet still has that turn to run. A line that never arrived
    needs the person's Continue, so the queue asks for them."""
    async with api as client:
        build, card = await _build_signed_off(client, body, factory_home, turn=False)
        _holder(factory_home, build, state="working")
        await _put(client, card, build)
        _holder(factory_home, build, state="idle")
        assert _shown(factory_home, card).waits_on == "turn"
        assert await _listed(client) == {"ready": [], "waiting": 1}
        with write_transaction(db_uri=factory_home.db_uri) as db:
            sign_off = db.exec(select(AskRow).where(AskRow.session_id == build, AskRow.kind == "sign_off")).one()
            sign_off.answered_at -= timedelta(minutes=5)
            sign_off.go_used_at = None
        shown = _shown(factory_home, card)
        assert (shown.waits_on, shown.needs_you) == ("cut", True)
        _turn_after_sign_off(factory_home, build)
        _holder(factory_home, build, state="idle")
        assert _shown(factory_home, card).waits_on == "ready"


async def test_another_agent_in_the_folder_needs_a_new_click(api, body, factory_home, parser):
    async with api as client:
        build, card = await _build_signed_off(client, body, factory_home)
        _holder(factory_home, build, state="working")
        # The card showed an agent that no longer holds the folder.
        earlier = (await _put(client, card, "earlier-build")).json()["queued_at"]
        shown = _shown(factory_home, card)
        assert (shown.waits_on, shown.needs_you, shown.holder.session_id) == ("other_agent", True, build)
        # A new click replaces a queue that waits on the person, and not one that waits by itself.
        assert (await _put(client, card, build)).status_code == 200
        twice = await _put(client, card, build)
        assert (twice.status_code, twice.json()) == (409, {"reason": "already_queued"})
        # A launch of the earlier click, which is the same in all but its time, starts nothing.
        _holder(factory_home, build, state="idle")
        late = await handoff._answer(client, card, "start", pick=PICK, memory_level="normal", queued_at=earlier)
        assert (late.status_code, late.json()) == (409, {"reason": "queue_changed"})


async def test_a_hold_returns_the_ask_to_the_person_until_their_click(api, body, factory_home, parser):
    check = {"code": "skill_missing", "level": "warning", "detail": {"skill": "review"}}
    async with api as client:
        build, card = await _build_signed_off(client, body, factory_home)
        _holder(factory_home, build, state="working")
        queued_at = (await _put(client, card, build)).json()["queued_at"]
        _holder(factory_home, build, state="idle")
        assert (await _hold(client, card, queued_at, checks=[check])).json() == {"held": True}
        shown = _shown(factory_home, card)
        assert shown.needs_you and shown.hold.code == "checks"
        assert [entry.model_dump() for entry in shown.hold.checks] == [check]
        assert await _listed(client) == {"ready": [], "waiting": 0}
        held = await handoff._answer(client, card, "start", pick=PICK, memory_level="normal", queued_at=queued_at)
        assert (held.status_code, held.json()) == (409, {"reason": "queue_changed"})
        # The row carries the click, so a window that reloaded starts on the person's own pick and line.
        chosen = {**PICK, "model": "claude-haiku-5-5", "effort": "low"}
        again = (await _put(client, card, build, pick=chosen, start_line="Review the parser first.",
                            accepted={"acknowledged_warnings": [check]})).json()["queued_at"]
        shown = _shown(factory_home, card)
        assert again != queued_at and shown.hold is None
        assert (shown.click.pick.model, shown.click.pick.effort) == ("claude-haiku-5-5", "low")
        assert shown.click.start_line == "Review the parser first."
        assert [entry.model_dump() for entry in shown.click.warnings] == [check]
        late = await _hold(client, card, queued_at)
        assert (late.status_code, late.json()) == (409, {"reason": "queue_changed"})
        ready, = (await _listed(client))["ready"]
        assert ready["accepted"]["acknowledged_warnings"] == [check]


async def test_a_mode_change_during_the_wait_records_no_go(api, body, factory_home, parser):
    async with api as client:
        build, card = await _build_signed_off(client, body, factory_home)
        _holder(factory_home, build, state="working")
        queued_at = (await _put(client, card, build)).json()["queued_at"]
        _holder(factory_home, build, state="idle")
        with write_transaction(db_uri=factory_home.db_uri) as db:
            item = db.get(FactoryWorkItemRow, card.work_item_id)
            item.mode = "auto" if item.mode != "auto" else "manual"
        refused = await handoff._answer(client, card, "start", pick=PICK, memory_level="normal", queued_at=queued_at)
        assert (refused.status_code, refused.json()) == (409, {"reason": "queue_changed"})
        assert _shown(factory_home, card) is not None


async def test_a_close_and_a_reopen_end_the_queue(api, body, factory_home, parser):
    async with api as client:
        build, card = await _build_signed_off(client, body, factory_home)
        _holder(factory_home, build, state="working")
        assert (await _put(client, card, build)).status_code == 200
        with write_transaction(db_uri=factory_home.db_uri) as db:
            row = db.get(AskRow, card.ask_id)
            finish_in_transaction(session=db, row=row, state="withdrawn", source="sidecar", reason="Report revised")
            reopen_launch_ask(session=db, row=row, reason=None)
            assert row.state == "open" and row.queued_start is None
        _holder(factory_home, build, state="idle")
        assert await _listed(client) == {"ready": [], "waiting": 0}


async def test_only_the_persons_click_on_a_hand_off_queues(api, body, factory_home, parser):
    async with api as client:
        build, card = await _build_signed_off(client, body, factory_home)
        _holder(factory_home, build, state="working")
        for mark in ({"by_auto": True}, {"by_send_back": True}, {"queued_at": "2027-01-01T12:00:00Z"}):
            assert (await _put(client, card, build, **mark)).status_code == 422, mark
        for level in ("refusal", "wait"):
            check = {"code": "claude_signed_out", "level": level}
            assert (await _put(client, card, build, accepted={"acknowledged_warnings": [check]})).status_code == 422, level
        large = {"check_context": {"projectId": "x" * QUEUED_START_MAX_BYTES}}
        assert (await _put(client, card, build, accepted=large)).status_code == 422
        reopened = await _put(client, card, build, opened_seq=card.opened_seq + 1)
        assert (reopened.status_code, reopened.json()) == (409, {"reason": "ask_reopened"})
        unproved = {name: value for name, value in START.items() if name not in WINDOW or name == "Authorization"}
        assert (await _put(client, card, build, headers=unproved)).status_code in {401, 403}
        assert _shown(factory_home, card) is None
        _holder(factory_home, build, harness="codex_tab", watch_level="telemetry")
        codex = await _put(client, card, build)
        assert (codex.status_code, codex.json()) == (409, {"reason": "not_queueable"})
        _holder(factory_home, build, harness="claude_code", watch_level="full")

        # Auto and a Send back never start an ask that waits in a queue.
        assert (await _put(client, card, build)).status_code == 200
        _holder(factory_home, build, state="idle")
        auto = await handoff._answer(client, card, "start", pick=PICK, by_auto=True)
        assert (auto.status_code, auto.json()) == (409, {"reason": "auto_declined"})
        sent_back = await handoff._answer(client, card, "start", pick=PICK, by_send_back=True)
        assert (sent_back.status_code, sent_back.json()) == (409, {"reason": "go_changed"})
        # The queue refuses them on its own too, on an ask that either could start without it.
        with read_transaction(db_uri=factory_home.db_uri) as db:
            row = db.get(AskRow, card.ask_id)
            item = get_work_item_in_transaction(session=db, owner_user_id=OWNER, work_item_id=card.work_item_id)
            for mark, reason in (({"by_auto": True}, "auto_declined"), ({"by_send_back": True}, "go_changed"), ({}, None)):
                answer = HandoffStart(decision="start", opened_seq=card.opened_seq, pick=PICK, **mark)
                if reason is None:
                    require_queue(session=db, db_uri=factory_home.db_uri, row=row, item=item, answer=answer)
                    continue
                with pytest.raises(AskError) as refused:
                    require_queue(session=db, db_uri=factory_home.db_uri, row=row, item=item, answer=answer)
                assert refused.value.body == {"reason": reason}


async def test_a_click_that_could_never_start_is_not_queued(api, body, factory_home, parser):
    """The ask of a sign-off, a work item that closed, a Codex pick made under another Project mode, and an agent that
    takes no folder."""
    engine = {"harness": "codex_engine", "model": "gpt", "effort": None, "ultracode": False, "engine_permission_mode": "read_only"}
    async with api as client:
        item_id, _ = await handoff._start_item(client, body, "feature")
        await handoff._gate(client, item_id)
        first = handoff._only_card(factory_home)
        assert (await handoff._branch_start(client, first, pick=PICK)).status_code == 200
        build = await handoff._launch_writer(client, first)
        await handoff._gate(client, item_id, "sign_off")
        sign_off = await _put(client, handoff._only_card(factory_home), build)
        assert (sign_off.status_code, sign_off.json()) == (409, {"reason": "not_queueable"})
        assert (await handoff._answer(client, handoff._only_card(factory_home), "sign_off")).status_code == 200
        await handoff._gate(client, item_id)
        card = handoff._only_card(factory_home)
        _holder(factory_home, build, state="working")
        mode = await _put(client, card, build, pick=engine)
        assert (mode.status_code, mode.json()) == (409, {"reason": "go_changed"})
        with write_transaction(db_uri=factory_home.db_uri) as db:
            db.get(FactoryWorkItemRow, item_id).state = "done"
        closed = await _put(client, card, build)
        assert (closed.status_code, closed.json()) == (409, {"reason": "not_open"})


async def test_an_agent_that_takes_no_folder_is_not_queued(api, body, factory_home):
    async with api as client:
        item_id, _ = await handoff._start_item(client, body, "general")
        await handoff._gate(client, item_id)
        card = handoff._only_card(factory_home)
        assert card.proposal.flow_agent == "answer"
        reader = await _put(client, card, "earlier-agent")
        assert (reader.status_code, reader.json()) == (409, {"reason": "not_queueable"})


async def test_a_closing_work_items_queue_waits(api, body, factory_home, parser):
    async with api as client:
        build, card = await _build_signed_off(client, body, factory_home)
        _holder(factory_home, build, state="working")
        assert (await _put(client, card, build)).status_code == 200
        _holder(factory_home, build, state="idle")
        for pending, waiting in (("cleanup", 1), (None, 0)):
            with write_transaction(db_uri=factory_home.db_uri) as db:
                db.get(FactoryWorkItemRow, card.work_item_id).pending_close = pending
            listed = await _listed(client)
            assert (len(listed["ready"]), listed["waiting"]) == (1 - waiting, waiting)


async def test_another_person_neither_lists_nor_ends_the_queue(api, body, factory_home, parser):
    async with api as client:
        build, card = await _build_signed_off(client, body, factory_home)
        _holder(factory_home, build, state="working")
        assert (await _put(client, card, build)).status_code == 200
    other = read_queued_starts(db_uri=factory_home.db_uri, owner="someone-else")
    assert (other.ready, other.waiting) == ([], 0)
    queued_at = _shown(factory_home, card).queued_at
    hold = HoldRequest(queued_at=queued_at, hold={"code": "checks"})
    for change in (lambda **ask: cancel_queued_start(**ask, queued_at=queued_at), lambda **ask: hold_queued_start(**ask, request=hold)):
        with pytest.raises(AskError) as refused:
            change(db_uri=factory_home.db_uri, owner="someone-else", ask_id=card.ask_id)
        assert (refused.value.status_code, refused.value.body) == (404, {"detail": "ask_not_found"})
    shown = _shown(factory_home, card)
    assert (shown.queued_at, shown.hold) == (queued_at, None)


async def test_a_branch_start_records_its_go_only_while_the_queue_stands(api, body, factory_home, parser, monkeypatch):
    """Build's first start makes the branch. A Cancel while Git runs records no go and leaves no branch."""
    async with api as client:
        item_id, _ = await handoff._start_item(client, body, "feature")
        await handoff._gate(client, item_id)
        card = handoff._only_card(factory_home)
        queued_at = (await _put(client, card, "earlier-agent")).json()["queued_at"]
        ready, = (await _listed(client))["ready"]
        assert (ready["flow_agent"], ready["expected_holder"]) == ("build", None)
        real = work_item_branch._make_one

        def cancel_then_make(*args, **kwargs):
            made = real(*args, **kwargs)
            with write_transaction(db_uri=factory_home.db_uri) as db:
                db.get(AskRow, card.ask_id).queued_start = None
            return made

        monkeypatch.setattr(work_item_branch, "_make_one", cancel_then_make)
        canceled = await handoff._branch_start(client, card, pick=PICK, memory_level="normal", queued_at=queued_at)
        assert (canceled.status_code, canceled.json()) == (409, {"error": "ask_changed"})
        with read_transaction(db_uri=factory_home.db_uri) as db:
            row = db.get(AskRow, card.ask_id)
            assert (row.state, row.go_recorded_at) == ("open", None)
            assert db.get(FactoryWorkItemRow, item_id).branch is None
        monkeypatch.setattr(work_item_branch, "_make_one", real)
        queued_at = (await _put(client, card, "earlier-agent")).json()["queued_at"]
        started = await handoff._branch_start(client, card, pick=PICK, memory_level="normal", queued_at=queued_at)
        assert started.status_code == 200, started.text


async def test_the_persons_start_takes_the_folder_from_a_build_that_left_a_task_running(api, body, factory_home, parser):
    route = "/api/v1/factory/worktrees"
    async with api as client:
        build, card = await _build_signed_off(client, body, factory_home)
        opening = {"work_item_id": card.work_item_id, "flow_agent": "review", "ask_id": card.ask_id, "opened_seq": card.opened_seq}
        _holder(factory_home, build, state="waiting_outside", background_tasks=1)
        for take, busy in ((False, True), (True, False)):
            preview = await client.post(f"{route}/preview", headers=WINDOW, json={**opening, "take_background": take})
            assert preview.json()["holder_busy"] is busy
        assert (await handoff._answer(client, card, "start", pick=PICK)).status_code == 200
        review = await handoff._launch(client, card.ask_id, confirm=False)
        prepare = {**opening, "session_id": review, "expected_holder_session_id": build, "env": {}}
        assert (await client.post(route, headers=WINDOW, json=prepare)).status_code == 409
        taken = await client.post(route, headers=WINDOW, json={**prepare, "take_background": True})
        assert taken.status_code == 200, taken.text
    with read_transaction(db_uri=factory_home.db_uri) as db:
        assert db.get(FactorySessionRow, build).projection["state"] == "stopped"


@pytest.mark.parametrize(("tasks", "name"), [
    ([], None),
    ([{"type": "teammate", "description": "twin probe"}], "twin probe"),
    ([{"type": "shell", "description": "Dev server", "command": "pnpm dev\nsleep 1"}], "pnpm dev"),
    ([{"type": "shell", "command": " "}, {"type": "shell", "command": "make watch"}], "make watch"),
    ([{"command": "x" * 500}], "x" * (TASK_NAME_MAX_CHARS - 1) + "…"),
    ([{"command": "y" * (TASK_NAME_MAX_CHARS - 30) + " https://me:hunter2hunter2@example.com/repo"}],
     "y" * (TASK_NAME_MAX_CHARS - 30) + " https://me:[redacted]@example.com/repo"[:29] + "…"),
])
def test_a_running_task_is_named_by_its_first_line(tasks, name):
    assert _task_name(tasks) == name
