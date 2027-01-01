"""A flow's last agent ends with a closing note that waits on no one.

The note is recorded as the agent's final hand-off and closed in the same write
(``handoffs.finish_final_handoff``), so its work item leaves Needs you and the
note stays in History. The step moves to the agent's last step, so a PR
review that skipped its Post report no longer reads Sign-off."""
from dataclasses import replace

import pytest
from sqlmodel import col, select

from cowork.factory.ask_broker import settle_in_transaction
from cowork.factory.contract import FINAL_HANDOFF_WITHDRAWAL
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.events import CLOSE_END_REASON, END_AGENT_REASON, TurnEnded, TurnStarted, WaitingUser
from cowork.factory.handoffs import close_waiting_final_handoffs, end_leaves_answer
from cowork.factory.inbox_new import read_unread
from cowork.factory.models import AskRow, FactorySessionRow
from cowork.factory.session_end import close_check, end_session
from cowork.factory.session_state import SessionProjection
from cowork.factory.stage_steps import StageStep
from cowork.factory.work_item_close_ends import owed_end
from cowork.factory.work_item_contracts import FLOW_AGENT_LABELS, short_work_item_id
from cowork.factory.work_items import get_work_item, join_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory import test_factory_mcp as mcp
from tests.factory import test_start_box as start_box
from tests.factory.test_handoffs import asks, end_event, running

caller = mcp.caller
api = start_box.api

FINDINGS = {"raised": 1, "confirmed": 1, "refuted": 0}


def step(scope, item):
    return get_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item.id).agent_step


def open_asks(scope):
    return [row for row in asks(scope) if row.state == "open"]


async def sign_off(scope, client, token, *, answer="sign_off"):
    """Open the agent's sign-off and answer it, as the person's click in the Inbox does."""
    receipt = await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="All checks pass")
    with write_transaction(db_uri=scope.db_uri) as db:
        settle_in_transaction(session=db, row=db.get(AskRow, receipt["gate_ask_id"]), decision=answer,
                              source="window", answered_in="inbox")
    return receipt


async def test_a_signed_off_review_closes_its_note_and_ends_at_its_sign_off(
    caller, factory_work_item_project,
):
    item, scope, _, token, client = running(caller, factory_work_item_project, role="review", kind="small_fix")
    await sign_off(scope, client, token)
    assert step(scope, item) == "sign_off"
    note = {"summary": "Review signed off. No defects in 86a7e83.", "next": None, "findings": FINDINGS}
    receipt = await mcp.library_call(client, token, "step_done", **note)

    final = next(row for row in asks(scope) if row.ask_id == receipt["gate_ask_id"])
    assert (final.kind, final.handoff["kind"], final.state, final.summary) == (
        "next_agent", "final", "withdrawn", note["summary"],
    )
    assert open_asks(scope) == []
    assert step(scope, item) == "sign_off"
    withdrawn = [event for event in events_after(db_uri=scope.db_uri, after=0) if event.kind == "ask.withdrawn"]
    assert [event.data["reason"] for event in withdrawn] == [FINAL_HANDOFF_WITHDRAWAL]
    # A retry of the same note returns the note on record and records nothing new.
    assert await mcp.library_call(client, token, "step_done", **note) == receipt
    assert len(asks(scope)) == 2


async def test_a_review_launched_with_the_old_last_step_can_still_finish(caller, factory_work_item_project):
    """Factory once had Review's Ask for reviews after Sign-off. A launch pins its steps only when its skill or its
    kind declares some, so such a Review keeps the step. Any other reads today's steps: a late report of the old step
    names them, and the closing note still finishes the stage."""
    item, scope, _, token, client = running(caller, factory_work_item_project, role="review", kind="feature")
    await sign_off(scope, client, token)
    refused = await mcp.library_call(client, token, "step_done", agent_step="ask_for_reviews")
    assert "Available steps: fix_plan, push_fixes, sign_off." in refused
    await mcp.library_call(client, token, "step_done", summary="Nothing left", next=None, findings=FINDINGS)
    assert open_asks(scope) == [] and step(scope, item) == "sign_off"

    item, scope, name, token, client = running(caller, factory_work_item_project, role="review", kind="refactor")
    pinned = [StageStep(id="fix_plan", kind="stop"), StageStep(id="lint", label="Lint", kind="work"),
              StageStep(id="push_fixes", kind="work"), StageStep(id="sign_off", kind="stop"),
              StageStep(id="ask_for_reviews", kind="stop")]
    with write_transaction(db_uri=scope.db_uri) as db:
        row = db.get(FactorySessionRow, name)
        row.projection = {**row.projection, "stage_steps": [step.model_dump(mode="json") for step in pinned]}
    await sign_off(scope, client, token)
    await mcp.library_call(client, token, "step_done", summary="Nothing left", next=None, findings=FINDINGS)
    assert open_asks(scope) == [] and step(scope, item) == "ask_for_reviews"


async def test_a_closing_note_before_the_sign_off_is_refused(caller, factory_work_item_project):
    item, scope, _, token, client = running(caller, factory_work_item_project, role="review", kind="feature")
    refused = await mcp.library_call(client, token, "step_done", summary="Done", next=None, findings=FINDINGS)
    assert refused.startswith("sign_off_required: Open Sign-off")
    assert asks(scope) == [] and step(scope, item) is None
    # A sign-off the person sent back is no sign-off either.
    await sign_off(scope, client, token, answer="send_back")
    refused = await mcp.library_call(client, token, "step_done", summary="Done", next=None, findings=FINDINGS)
    assert refused.startswith("sign_off_required")
    assert not any(row.handoff["kind"] == "final" for row in asks(scope))


async def test_a_pr_review_and_an_answer_close_their_notes(caller, factory_work_item_project):
    item, scope, _, token, client = running(caller, factory_work_item_project, role="pr_review", kind="pr_review")
    await sign_off(scope, client, token)
    await mcp.library_call(client, token, "step_done", summary="Posted nothing", next=None, findings=FINDINGS)
    assert open_asks(scope) == [] and step(scope, item) == "post"

    item, scope, _, token, client = running(caller, factory_work_item_project, role="answer", kind="general")
    await mcp.library_call(client, token, "step_done", summary="caf-, from line 12", next=None)
    assert open_asks(scope) == [] and step(scope, item) == "answer"


async def test_a_build_hand_off_still_waits_for_the_next_agents_start(caller, factory_work_item_project):
    _, scope, _, token, client = running(caller, factory_work_item_project, role="build", kind="docs")
    await mcp.library_call(client, token, "step_done", summary="Ready for review", next="review")
    waiting, = open_asks(scope)
    assert (waiting.kind, waiting.handoff["kind"], waiting.proposal["flow_agent"]) == ("next_agent", "next", "review")


async def test_a_closing_note_fills_the_final_hand_off_the_person_opened(caller, factory_work_item_project, api):
    item, scope, _, token, client = running(caller, factory_work_item_project, role="review", kind="feature")
    await sign_off(scope, client, token)
    async with api as web:
        opened = await web.post(f"/api/v1/factory/work-items/{item.id}/gate", headers=start_box.START)
    assert opened.status_code == 201
    # Opened by the person with no note yet, it waits for the agent's note.
    gate, = open_asks(scope)
    assert (gate.handoff["kind"], gate.source, gate.summary) == ("final", "window", "")
    with write_transaction(db_uri=scope.db_uri) as db:
        assert close_waiting_final_handoffs(session=db) == []
    receipt = await mcp.library_call(client, token, "step_done", summary="Nothing left", next=None, findings=FINDINGS)
    assert receipt == opened.json()
    assert open_asks(scope) == [] and step(scope, item) == "sign_off"


async def test_the_agents_end_after_its_note_opens_no_ended_card(caller, factory_work_item_project):
    _, scope, name, token, client = running(caller, factory_work_item_project, role="review", kind="feature")
    await sign_off(scope, client, token)
    await mcp.library_call(client, token, "step_done", summary="Nothing left", next=None, findings=FINDINGS)
    end_event(scope, name, "end_agent")
    assert open_asks(scope) == []
    assert not any(row.handoff["kind"] == "ended" for row in asks(scope))


async def test_a_wait_after_the_note_marks_nothing_new(caller, factory_work_item_project):
    item, scope, name, token, client = running(caller, factory_work_item_project, role="review", kind="feature")
    await sign_off(scope, client, token)
    await mcp.library_call(client, token, "step_done", summary="Nothing left", next=None, findings=FINDINGS)
    append_event(db_uri=scope.db_uri, event=WaitingUser(
        user_id=scope.user_id, project_id=scope.project_id, work_item_id=item.id, session_id=name,
        harness=scope.harness, source="hook", data={"marked_new": True},
    ))
    with write_transaction(db_uri=scope.db_uri) as db:
        reason, = [entry.unread_reason for entry in read_unread(session=db, user_id=scope.user_id)
                   if item.id in entry.entry_key]
    assert reason == "ask.next_agent_final"


async def test_the_start_sweep_closes_a_note_an_earlier_sidecar_left_waiting(caller, factory_work_item_project):
    item, scope, _, token, client = running(caller, factory_work_item_project, role="review", kind="feature")
    await sign_off(scope, client, token)
    await mcp.library_call(client, token, "step_done", summary="Nothing left", next=None, findings=FINDINGS)
    final, = [row for row in asks(scope) if row.handoff["kind"] == "final"]
    with write_transaction(db_uri=scope.db_uri) as db:
        # As an earlier sidecar left it: open, with the step still at Sign-off.
        row = db.get(AskRow, final.ask_id)
        row.state, row.closed_at = "open", None
        db.add(row)
    with write_transaction(db_uri=scope.db_uri) as db:
        from cowork.factory.models import FactoryWorkItemRow

        db.get(FactoryWorkItemRow, item.id).agent_step = "sign_off"
    with write_transaction(db_uri=scope.db_uri) as db:
        assert close_waiting_final_handoffs(session=db) == [final.ask_id]
    assert open_asks(scope) == [] and step(scope, item) == "sign_off"
    with write_transaction(db_uri=scope.db_uri) as db:
        assert db.exec(select(AskRow.ask_id).where(AskRow.state == "open", col(AskRow.kind) == "next_agent")).all() == []


async def test_a_note_for_a_hand_off_the_person_opened_before_any_sign_off_leaves_the_step(
    caller, factory_work_item_project, api,
):
    item, scope, _, token, client = running(caller, factory_work_item_project, role="review", kind="feature")
    assert await mcp.library_call(client, token, "step_done", agent_step="push_fixes") == {"agent_step": "push_fixes"}
    async with api as web:
        opened = await web.post(f"/api/v1/factory/work-items/{item.id}/gate", headers=start_box.START)
    assert opened.status_code == 201
    # The person's own hand-off takes the note, which closes it, but no sign-off says the steps before are done.
    assert await mcp.library_call(client, token, "step_done", summary="Stopped early", next=None,
                                  findings=FINDINGS) == opened.json()
    assert open_asks(scope) == [] and step(scope, item) == "push_fixes"


@pytest.mark.parametrize(("role", "kind", "last"), [
    ("answer", "general", "answer"), ("review", "feature", "sign_off"), ("pr_review", "pr_review", "post"),
])
def test_the_persons_end_of_an_anton_agent_that_hands_off_in_its_chat_is_its_closing_note(
    caller, factory_work_item_project, role, kind, last,
):
    item, scope, name, _, _ = running(caller, factory_work_item_project, role=role, kind=kind, harness="anton")
    end_event(scope, name, END_AGENT_REASON)
    assert open_asks(scope) == [] and step(scope, item) == last
    [note] = asks(scope)
    assert (note.handoff["kind"], note.state, note.summary) == ("final", "withdrawn", f"{FLOW_AGENT_LABELS[role]} handed off in its chat.")
    withdrawn = [event for event in events_after(db_uri=scope.db_uri, after=0) if event.kind == "ask.withdrawn"]
    assert withdrawn[-1].data["reason"] == FINAL_HANDOFF_WITHDRAWAL


@pytest.mark.parametrize(("harness", "reason"), [("anton", "process_exit"), ("claude_code", END_AGENT_REASON)])
def test_an_end_that_is_no_chat_hand_off_still_opens_the_ended_card(caller, factory_work_item_project, harness, reason):
    _, scope, name, _, _ = running(caller, factory_work_item_project, role="answer", kind="general", harness=harness)
    end_event(scope, name, reason)
    assert [(row.handoff["kind"], row.state) for row in open_asks(scope)] == [("ended", "open")]


@pytest.mark.parametrize(("role", "kind", "state"), [
    ("answer", "general", "done"), ("review", "feature", "in_progress"), ("pr_review", "pr_review", "in_progress"),
])
def test_the_persons_end_of_an_anton_answer_closes_its_question(caller, factory_work_item_project, role, kind, state):
    """Answer asks the person to End it, and the End closes the work item (``work_item_lifecycle.close_answered``).
    Review's and PR review's work items wait for their PRs, so their End closes nothing."""
    item, scope, name, _, _ = running(caller, factory_work_item_project, role=role, kind=kind, harness="anton")
    # End agent's confirm says so before the End: Anton's Answer hands off in its chat, so the End is its note. Any
    # other Anton agent of the same work item, such as its Plan, closes nothing.
    assert close_check(db_uri=scope.db_uri, session_id=name).closes_question == (state == "done")
    with read_transaction(db_uri=scope.db_uri) as db:
        assert not end_leaves_answer(session=db, item=item, session_id=name, flow_agent="start_work", harness="anton")
    end_session(db_uri=scope.db_uri, session_id=name)
    closed = get_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item.id)
    assert closed.state == state
    assert open_asks(scope) == []


def agent_state(scope, session_id):
    with read_transaction(db_uri=scope.db_uri) as db:
        return SessionProjection.model_validate(db.get(FactorySessionRow, session_id).projection).state


@pytest.mark.parametrize("plan_turn", [True, False], ids=["plan_idle", "plan_working"])
def test_the_close_of_an_anton_answer_ends_the_anton_plan_that_sits_idle(caller, factory_work_item_project, plan_turn):
    """An Anton agent runs no process, so the Plan the close counts done ends with it, with no Undo toast to wait out.
    A Plan still in a turn keeps the work item open."""
    item, scope, name, _, _ = running(caller, factory_work_item_project, role="answer", kind="general", harness="anton")
    plan = f"start_work-{short_work_item_id(item.id)}"
    mcp.agent_token(scope, plan, flow_agent="start_work")
    join_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item.id, session_id=plan)
    plan_scope = replace(scope, flow_agent="start_work")
    append_event(db_uri=scope.db_uri, event=TurnStarted(
        user_id=scope.user_id, project_id=scope.project_id, work_item_id=item.id, session_id=plan, harness="anton",
        source="anton_stream", data={"turn_index": 1, "opened_by": "user"},
    ))
    if plan_turn:
        append_event(db_uri=scope.db_uri, event=TurnEnded(
            user_id=scope.user_id, project_id=scope.project_id, work_item_id=item.id, session_id=plan, harness="anton",
            source="anton_stream", data={"turn_index": 1, "reason": "stop"},
        ))
    assert agent_state(plan_scope, plan) == ("idle" if plan_turn else "working")

    end_session(db_uri=scope.db_uri, session_id=name)

    closed = get_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item.id)
    assert closed.state == ("done" if plan_turn else "in_progress")
    assert agent_state(plan_scope, plan) == ("done" if plan_turn else "working")
    ended = [event.data["reason"] for event in events_after(db_uri=scope.db_uri, after=0)
             if event.kind == "session.ended" and event.session_id == plan]
    assert ended == ([CLOSE_END_REASON] if plan_turn else [])
    # The ended Plan is owed no second end.
    with read_transaction(db_uri=scope.db_uri) as db:
        launch_seq = db.get(FactorySessionRow, plan).projection["launch_seq"]
        assert owed_end(session=db, owner=scope.user_id, work_item_id=item.id, session_id=plan, launch_seq=launch_seq) is None
