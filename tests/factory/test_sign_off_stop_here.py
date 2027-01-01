"""A sign-off's Stop here (``decision: "stop_here"``) signs the agent off, opens no next agent, and leaves the work
item's close offered at that hand-off at once (``handoffs.close_after_sign_off``), so no agent goes on and nothing
opens for Auto or another window to start before the close lands."""

import pytest

from cowork.factory.ask_records import Handoff, SignOffThen
from cowork.factory.contract import FACTORY_WORK_ITEMS_PATH, SESSION_END_PATH
from cowork.factory.event_stream import events_after
from cowork.capability_tokens import SessionScope
from cowork.factory.handoffs import (
    STOPPED_HERE_HINT, HandoffError, StepDoneInput, hand_off_due_after_sign_off, sign_off_buttons, step_done,
)
from cowork.factory.models import AskRow
from cowork.factory.session_launches import active_launch_in_transaction
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_items import get_work_item
from cowork.factory.write_path import read_transaction
from tests.factory import test_factory_mcp as mcp
from tests.factory.both_ways_sign_off import SignOffCell, open_sign_off, plant_agent
from tests.factory.test_auto_mode import MINDSHUB, _set_mode
from tests.factory.test_close_handoff import finish, reference, snapshot
from tests.factory.test_handoff_answers import _answer, _next_gates, _set_state, _start_item, _submit_draft
from tests.factory.test_handoffs import running
from tests.factory.test_launch_go import DESKTOP, OWNER
from tests.factory.test_next_agent_http import _next
from tests.factory.test_start_box import START, api, body  # noqa: F401 - api and body are fixtures
from tests.factory.test_work_item_note_append import note_text, versions

caller = mcp.caller

DRAFT = "Retry the sync job three times, then show the error."


def _row(db_uri: str, ask_id: str) -> AskRow:
    with read_transaction(db_uri=db_uri) as db:
        row = db.get(AskRow, ask_id)
    assert row is not None
    return row


def _open_asks(db_uri: str, item_id: str) -> list:
    return [ask for ask in read_factory_state(db_uri=db_uri).open_asks if ask.work_item_id == item_id]


async def _stopped(web, sign_off) -> None:
    stopped = await _answer(web, sign_off, "stop_here")
    assert stopped.status_code == 200, stopped.text
    assert stopped.json().get("continue_line", False) is False


async def test_stop_here_after_plan_keeps_its_draft_opens_no_build_and_offers_the_close_at_once(
    api, body, factory_home,  # noqa: F811
):
    db_uri = factory_home.db_uri
    async with api as web:
        item_id, plan = await _start_item(web, body, "feature")
        item = get_work_item(db_uri=db_uri, owner_user_id=OWNER, work_item_id=item_id)
        sign_off = _submit_draft(db_uri=db_uri, item=item, sid=plan, draft=DRAFT)
        # Plan is still in its turn, which holds a Sign off's close. The person chose to stop, so Stop here's isn't.
        _set_state(factory_home, plan, "working")
        await _stopped(web, sign_off)
        signed = _row(db_uri, sign_off.ask_id)
        assert (signed.state, signed.decision) == ("answered", "stop_here")
        handoff = Handoff.model_validate(signed.handoff)
        assert (handoff.linear_ticket_due, handoff.continue_line) == (False, False)
        assert _next_gates(db_uri, item_id) == []
        # Stop here saves the plan as Sign off does: one new version by Plan, over the request at version 1.
        assert note_text(factory_home, item.notes_page_id) == DRAFT
        assert versions(factory_home, item.notes_page_id) == [(1, None, "user", OWNER), (2, 1, "session", plan)]
        findings = note_text(factory_home, item.findings_page_id)
        assert findings.count(
            "Plan: Signed off as version 2 of the User story. The user stopped the work item here.") == 1
        assert findings.count("· Plan:") == 1 and DRAFT not in findings
        shown = reference(plan, sign_off.opened_seq, "build", None)
        held = snapshot(db_uri, item_id)
        # No Sign off that Build's Start counts, so the page offers no Start of Build either.
        assert (held.start_sign_off, held.close_handoff.model_dump()) == (None, shown)
        result = await finish(web, item_id, shown)
        assert result["results"][0]["closed_reason"] == "done"
    done = snapshot(db_uri, item_id)
    assert (done.state, done.session_ids, done.close_handoff) == ("done", [plan], None)


@pytest.mark.parametrize(("kind", "agent", "after"), [("small_fix", "build", "review"), ("debug", "debug", "review")])
async def test_stop_here_after_a_writer_leaves_no_draft_pr_due_and_offers_the_close(
    caller, api, factory_work_item_project, kind, agent, after,  # noqa: F811
):
    item, scope, writer, token, client = running(caller, factory_work_item_project, role=agent, kind=kind,
                                                 harness="claude_code")
    async with api as web:
        receipt = await mcp.library_call(client, token, "step_done", agent_step="sign_off",
                                         summary="The fixes pass the test suite.")
        sign_off = _row(scope.db_uri, receipt["gate_ask_id"])
        assert Handoff.model_validate(sign_off.handoff).then == SignOffThen(goes_on="draft_pr", send_back_to=agent)
        await _stopped(web, sign_off)
        with read_transaction(db_uri=scope.db_uri) as db:
            assert not hand_off_due_after_sign_off(session=db, item=item, subject_session_id=writer)
        assert _open_asks(scope.db_uri, item.id) == []
        shown = reference(writer, sign_off.opened_seq, after, None)
        assert snapshot(scope.db_uri, item.id).close_handoff.model_dump() == shown
        await finish(web, item.id, shown)
    assert snapshot(scope.db_uri, item.id).state == "done"


async def test_after_stop_here_the_writers_own_hand_off_is_refused_and_opens_no_review(
    caller, api, factory_work_item_project,  # noqa: F811
):
    """Stop here sends Build no line, but a Build still in its turn can hand off by itself. Its hand-off is refused,
    so no Review ask opens for Auto or a window to start before the close lands."""
    item, scope, build, token, client = running(caller, factory_work_item_project, role="build", kind="small_fix",
                                                harness="claude_code")
    async with api as web:
        receipt = await mcp.library_call(client, token, "step_done", agent_step="sign_off",
                                         summary="The fixes pass the test suite.")
        sign_off = _row(scope.db_uri, receipt["gate_ask_id"])
        await _stopped(web, sign_off)
        refused = await mcp.library_call(client, token, "step_done", summary="Draft PR 27 is ready.", next="review")
        assert refused == f"not_open: {STOPPED_HERE_HINT}"
        assert _open_asks(scope.db_uri, item.id) == []
        assert snapshot(scope.db_uri, item.id).close_handoff.model_dump() == reference(
            build, sign_off.opened_seq, "review", None,
        )


async def test_a_repeated_stop_here_answers_as_the_first_did_and_changes_nothing(
    api, body, factory_home,  # noqa: F811
):
    db_uri = factory_home.db_uri
    async with api as web:
        item_id, plan = await _start_item(web, body, "feature")
        item = get_work_item(db_uri=db_uri, owner_user_id=OWNER, work_item_id=item_id)
        sign_off = _submit_draft(db_uri=db_uri, item=item, sid=plan, draft=DRAFT)
        first = await _answer(web, sign_off, "stop_here")
        assert first.status_code == 200, first.text
        described = note_text(factory_home, item.notes_page_id)
        seen = events_after(db_uri=db_uri, after=0, limit=1_000_000)[-1].seq
        again = await _answer(web, sign_off, "stop_here")
        assert (again.status_code, again.json()) == (200, first.json())
        assert events_after(db_uri=db_uri, after=seen) == []
        assert note_text(factory_home, item.notes_page_id) == described
        # Any other answer to the stopped sign-off is refused as an answered ask.
        for decision, fields in (("sign_off", {}), ("send_back", {"note": "Again."}),
                                 ("stop_here", {"opened_seq": sign_off.opened_seq - 1}),
                                 ("stop_here", {"by_auto": True})):
            refused = await _answer(web, sign_off, decision, **fields)
            assert (refused.status_code, refused.json()) == (409, {"reason": "ask_closed"}), decision
    assert _next_gates(db_uri, item_id) == []


async def test_stop_here_takes_sign_offs_checks_and_its_own_fields(
    caller, api, factory_work_item_project,  # noqa: F811
):
    item, scope, _, token, client = running(caller, factory_work_item_project, harness="claude_code")
    async with api as web:
        gate = await web.post(f"{FACTORY_WORK_ITEMS_PATH}/{item.id}/gate", headers=START, json={"kind": "sign_off"})
        assert gate.status_code == 201, gate.text
        empty = _row(scope.db_uri, gate.json()["gate_ask_id"])
        # A sign-off the window opened before Plan's draft arrived has no draft to sign off.
        refused = await _answer(web, empty, "stop_here")
        assert (refused.status_code, refused.json()) == (409, {"reason": "draft_required"})
        await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary=DRAFT)
        sign_off = _row(scope.db_uri, empty.ask_id)
        stale = await _answer(web, sign_off, "stop_here", opened_seq=sign_off.opened_seq - 1)
        assert (stale.status_code, stale.json()) == (409, {"reason": "ask_reopened"})
        for fields in ({"note": "Stop."}, {"memory_level": "warning"}):
            assert (await _answer(web, sign_off, "stop_here", **fields)).status_code == 422, fields
        declined = await _answer(web, sign_off, "stop_here", by_auto=True)
        assert (declined.status_code, declined.json()) == (409, {"reason": "auto_declined"})
    assert _row(scope.db_uri, sign_off.ask_id).state == "open"


@pytest.mark.parametrize(("kind", "agent"), [("feature", "review"), ("pr_fix", "review"), ("pr_review", "pr_review")])
async def test_stop_here_is_refused_on_a_sign_off_with_no_agent_to_skip(
    api, factory_home, factory_work_item_project, kind, agent,  # noqa: F811
):
    cell = SignOffCell(work_kind=kind, flow_agent=agent, harness="claude_code", draft_pr=False, decisions=("sign_off",))
    db_uri = factory_home.db_uri
    item_id, session_id = plant_agent(db_uri=db_uri, project_id=factory_work_item_project, cell=cell)
    sign_off = open_sign_off(db_uri=db_uri, project_id=factory_work_item_project, item_id=item_id,
                             session_id=session_id, flow_agent=agent)
    async with api as web:
        assert (await _answer(web, sign_off, "stop_here")).status_code == 422
    assert _row(db_uri, sign_off.ask_id).state == "open"


async def test_stop_here_is_refused_on_a_next_agents_ask(api, body, factory_home):  # noqa: F811
    db_uri = factory_home.db_uri
    async with api as web:
        item_id, plan = await _start_item(web, body, "feature")
        item = get_work_item(db_uri=db_uri, owner_user_id=OWNER, work_item_id=item_id)
        sign_off = _submit_draft(db_uri=db_uri, item=item, sid=plan, draft=DRAFT)
        assert (await _answer(web, sign_off, "sign_off")).status_code == 200
        build, = _next_gates(db_uri, item_id)
        assert (await _answer(web, build, "stop_here")).status_code == 422
    assert _row(db_uri, build.ask_id).state == "open"


async def test_stop_here_in_auto_opens_nothing_for_auto_to_start(api, body, factory_home):  # noqa: F811
    """In Auto, the ask a Sign off opens carries Auto's Start, which a window's sender sends. Stop here opens none, so
    nothing waits for Auto to start."""
    db_uri = factory_home.db_uri
    async with api as web:
        item_id, plan = await _start_item(web, {**body, "pick": MINDSHUB}, "general")
        await _set_mode(web, item_id, "auto")
        item = get_work_item(db_uri=db_uri, owner_user_id=OWNER, work_item_id=item_id)
        sign_off = _submit_draft(db_uri=db_uri, item=item, sid=plan, draft=DRAFT)
        assert sign_off.handoff.then.next_agent == "answer"
        await _stopped(web, sign_off)
    assert _open_asks(db_uri, item_id) == []
    assert snapshot(db_uri, item_id).close_handoff.model_dump() == reference(plan, sign_off.opened_seq, "answer", None)


async def _close_and_undo(web, item_id: str, shown: dict) -> None:
    """Close the work item at the stop's hand-off, as the window does after Stop here, then Undo that close, which
    reopens it (``work_item_lifecycle.transition``)."""
    closed = await finish(web, item_id, shown)
    assert closed["results"][0]["closed_reason"] == "done"
    undone = await web.post(f"{FACTORY_WORK_ITEMS_PATH}/bulk/undo", headers=START,
                            json={"undo_token": closed["undo_token"]})
    assert undone.status_code == 200, undone.text


def _hand_off(db_uri: str, item_id: str, session_id: str, next_agent: str) -> None:
    """The agent's own ``step_done`` hand-off to ``next_agent``, as its MCP call makes it."""
    item = get_work_item(db_uri=db_uri, owner_user_id=OWNER, work_item_id=item_id)
    with read_transaction(db_uri=db_uri) as db:
        launch = active_launch_in_transaction(session=db, session_id=session_id)
    scope = SessionScope(db_uri=db_uri, user_id=OWNER, project_id=item.project_id, work_item_id=item.id,
                         harness=launch.harness, flow_agent=item.flow_step, launch_mode=launch.data.get("launch_mode"),
                         launch_seq=launch.seq)
    step_done(session_id=session_id, scope=scope, args=StepDoneInput(summary="Ready for the next agent.", next=next_agent))


@pytest.mark.parametrize("reopened", [False, True], ids=["while the stop holds", "after Close and its Undo"])
async def test_a_stop_here_on_build_holds_until_the_work_item_reopens(
    caller, api, factory_work_item_project, reopened,  # noqa: F811
):
    item, scope, build, token, client = running(caller, factory_work_item_project, role="build", kind="refactor",
                                                harness="anton")
    async with api as web:
        receipt = await mcp.library_call(client, token, "step_done", agent_step="sign_off",
                                         summary="The refactor keeps every test green.")
        sign_off = _row(scope.db_uri, receipt["gate_ask_id"])
        assert sign_off_buttons(Handoff.model_validate(sign_off.handoff).then) == SignOffThen(
            next_agent="review", send_back_to="build",
        )
        await _stopped(web, sign_off)
        shown = reference(build, sign_off.opened_seq, "review", None)
        assert snapshot(scope.db_uri, item.id).close_handoff.model_dump() == shown
        if reopened:
            # The person undid the stop, not the Sign off it held, so Review starts as after a Sign off.
            await _close_and_undo(web, item.id, shown)
            started = await _next(web, item.id, "review")
            assert started.status_code == 201, started.text
        else:
            refused = await _next(web, item.id, "review")
            assert (refused.status_code, refused.json()) == (409, {"error": "not_open"})
            handed = await mcp.library_call(client, token, "step_done", summary="Ready for review.", next="review")
            assert handed == f"not_open: {STOPPED_HERE_HINT}"
            assert snapshot(scope.db_uri, item.id).close_handoff.model_dump() == shown
    assert [(ask.kind, ask.proposal.flow_agent) for ask in _open_asks(scope.db_uri, item.id)] == (
        [("next_agent", "review")] if reopened else []
    )


@pytest.mark.parametrize("reopened", [False, True], ids=["while the stop holds", "after Close and its Undo"])
async def test_a_stop_here_on_plan_holds_until_the_work_item_reopens(api, body, factory_home, reopened):  # noqa: F811
    db_uri = factory_home.db_uri
    async with api as web:
        item_id, plan = await _start_item(web, body, "feature")
        item = get_work_item(db_uri=db_uri, owner_user_id=OWNER, work_item_id=item_id)
        sign_off = _submit_draft(db_uri=db_uri, item=item, sid=plan, draft=DRAFT)
        await _stopped(web, sign_off)
        shown = reference(plan, sign_off.opened_seq, "build", None)
        assert snapshot(db_uri, item_id).close_handoff.model_dump() == shown
        if reopened:
            # The reopened Stop here counts as the Sign off it held, so Build opens on its signed draft.
            await _close_and_undo(web, item_id, shown)
            started = await _next(web, item_id, "build")
            assert started.status_code == 201, started.text
            build, = _next_gates(db_uri, item_id)
            assert (build.proposal.flow_agent, build.summary) == (
                "build", "The signed plan is version 2 of the User story.")
        else:
            refused = await _next(web, item_id, "build")
            assert (refused.status_code, refused.json()) == (409, {"error": "sign_off_required"})
            with pytest.raises(HandoffError, match="sign_off_required"):
                _hand_off(db_uri, item_id, plan, "build")
            assert _next_gates(db_uri, item_id) == []
            assert snapshot(db_uri, item_id).close_handoff.model_dump() == shown


async def test_after_close_and_undo_the_snapshot_offers_what_a_sign_off_does(api, body, factory_home):  # noqa: F811
    """Once the work item reopens, the Stop here reads as a Sign off whose next agent hasn't started: the page offers
    Build's Start on the signed draft, and the close at that hand-off only while Plan is out of its turn."""
    db_uri = factory_home.db_uri
    async with api as web:
        item_id, plan = await _start_item(web, body, "feature")
        item = get_work_item(db_uri=db_uri, owner_user_id=OWNER, work_item_id=item_id)
        sign_off = _submit_draft(db_uri=db_uri, item=item, sid=plan, draft=DRAFT)
        await _stopped(web, sign_off)
        shown = reference(plan, sign_off.opened_seq, "build", None)
        await _close_and_undo(web, item_id, shown)
    _set_state(factory_home, plan, "idle")
    reopened = snapshot(db_uri, item_id)
    assert reopened.state == "in_progress"
    assert (reopened.start_sign_off.session_id, reopened.start_sign_off.linear_ticket_due) == (plan, False)
    assert reopened.close_handoff.model_dump() == shown
    # A Sign off's close waits for its agent's turn to end, which the Stop here's didn't.
    _set_state(factory_home, plan, "working")
    assert snapshot(db_uri, item_id).close_handoff is None


async def test_end_agent_after_stop_here_opens_no_ended_card(api, body, factory_home):  # noqa: F811
    """While the stop holds, the close is offered and the next agent's Start refused, so an ended card would offer
    nothing the close doesn't."""
    db_uri = factory_home.db_uri
    async with api as web:
        item_id, plan = await _start_item(web, body, "feature")
        item = get_work_item(db_uri=db_uri, owner_user_id=OWNER, work_item_id=item_id)
        sign_off = _submit_draft(db_uri=db_uri, item=item, sid=plan, draft=DRAFT)
        await _stopped(web, sign_off)
        assert (await web.post(SESSION_END_PATH.format(session_id=plan), headers=DESKTOP)).status_code == 204
    assert _open_asks(db_uri, item_id) == []
    assert snapshot(db_uri, item_id).close_handoff.model_dump() == reference(plan, sign_off.opened_seq, "build", None)
