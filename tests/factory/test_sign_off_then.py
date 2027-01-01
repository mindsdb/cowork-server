"""A sign-off ask opens with what its two answers lead to (``Handoff.then``, ``handoffs.sign_off_then``), and the
window names its buttons from it: Sign off starts the next agent or lets the agent's own work go on, and Send back runs
an agent again. Each cell answers the sign-off through the answer route and checks that the answer did what ``then``
said, so a button's name can't drift from what its click does."""

from uuid import UUID, uuid4

import pytest

from cowork.factory import ask_routes
from cowork.factory.ask_records import Handoff, NextStagePick, SignOffThen
from cowork.factory.contract import FACTORY_WORK_ITEMS_PATH
from cowork.factory.handoffs import SIGN_OFF_THEN_CHANGED, sign_off_buttons
from cowork.factory.models import AskRow
from cowork.factory.project_connections import ProjectConnectionsPatch, update_connections
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_items import get_work_item
from cowork.factory.write_path import read_transaction
from tests.factory import test_factory_mcp as mcp
from tests.factory.both_ways_sign_off import SignOffCell, open_sign_off, plant_agent
from tests.factory.draft_pr_tool import offer_draft_pr
from tests.factory.test_auto_mode import _sign_off_ask
from tests.factory.test_handoff_answers import _answer, _start_item, _submit_draft
from tests.factory.test_handoffs import asks, running
from tests.factory.test_launch_go import OWNER
from tests.factory.test_linear_handoff import answer, clear_the_team, linear_project  # noqa: F401 - a fixture
from tests.factory.test_start_box import START, api, body  # noqa: F401 - api and body are fixtures
from tests.factory.test_suggested_picks import (  # noqa: F401 - work_settings_store is a fixture
    SONNET, SUGGESTION, _general_on_claude_code, put_work_settings, work_settings_store,
)

caller = mcp.caller

#: (kind, agent, harness, draft PR offered, the sign-off's ``then``). An offer of None keeps the real draft PR tool
#: (``mcp_tools.PR_CREATE_DRAFT``), whose harnesses leave Anton out.
CELLS = [
    ("feature", "start_work", "claude_code", True, SignOffThen(next_agent="build", send_back_to="start_work")),
    ("general", "start_work", "codex_tab", False, SignOffThen(next_agent="answer", send_back_to="start_work")),
    ("debug", "start_work", "claude_code", True, SignOffThen(next_agent="debug", send_back_to="start_work")),
    ("feature", "build", "claude_code", True, SignOffThen(goes_on="draft_pr", send_back_to="build")),
    ("small_fix", "build", "codex_tab", False, SignOffThen(next_agent="review", send_back_to="build")),
    ("feature", "build", "anton", None, SignOffThen(next_agent="review", send_back_to="build")),
    ("debug", "debug", "claude_code", True, SignOffThen(goes_on="draft_pr", send_back_to="debug")),
    ("feature", "review", "claude_code", False, SignOffThen(goes_on="own_work", send_back_to="build")),
    ("debug", "review", "claude_code", False, SignOffThen(goes_on="own_work", send_back_to="debug")),
    ("pr_fix", "review", "claude_code", False, SignOffThen(goes_on="own_work", send_back_to="review")),
    ("pr_review", "pr_review", "claude_code", False, SignOffThen(goes_on="own_work")),
]


def _then(row) -> SignOffThen | None:
    return Handoff.model_validate(row.handoff).then


def _where(row) -> SignOffThen | None:
    """``then`` without its previews of the next start: where each answer leads, which the cells name."""
    return sign_off_buttons(_then(row))


def _open_picks(db_uri: str, item_id: str) -> list[NextStagePick]:
    return [NextStagePick.model_validate(ask.proposal.model_dump(include=set(NextStagePick.model_fields)))
            for ask in read_factory_state(db_uri=db_uri).open_asks
            if ask.work_item_id == item_id and ask.kind == "next_agent"]


def _open_agents(db_uri: str, item_id: str) -> list[str]:
    return [ask.proposal.flow_agent for ask in read_factory_state(db_uri=db_uri).open_asks
            if ask.work_item_id == item_id and ask.kind == "next_agent"]


@pytest.mark.parametrize(("kind", "agent", "harness", "draft_pr", "then"), CELLS)
async def test_a_sign_offs_then_names_what_its_sign_off_opens(
    api, factory_home, factory_work_item_project, monkeypatch, kind, agent, harness, draft_pr, then,  # noqa: F811
):
    if draft_pr is not None:
        offer_draft_pr(monkeypatch, offered=draft_pr)
    monkeypatch.setattr(ask_routes, "send_engine_sign_off_line_now", lambda **call: None)
    cell = SignOffCell(work_kind=kind, flow_agent=agent, harness=harness, draft_pr=bool(draft_pr),
                       decisions=("sign_off",))
    db_uri = factory_home.db_uri
    item_id, session_id = plant_agent(db_uri=db_uri, project_id=factory_work_item_project, cell=cell)
    sign_off = open_sign_off(db_uri=db_uri, project_id=factory_work_item_project, item_id=item_id,
                             session_id=session_id, flow_agent=agent)
    assert _where(sign_off) == then
    # The pill opens on the pick the opened ask proposes, and only a Sign off that opens an agent has one.
    shown = _then(sign_off).next_pick
    assert (shown is not None) is (then.next_agent is not None)
    assert (_then(sign_off).next_start_line_heads is not None) is (then.next_agent is not None)
    async with api as client:
        answered = await _answer(client, sign_off, "sign_off")
    assert answered.status_code == 200, answered.text
    assert _open_agents(db_uri, item_id) == ([then.next_agent] if then.next_agent else [])
    assert _open_picks(db_uri, item_id) == ([shown] if shown else [])
    # The agent's own work goes on after a Sign off that opens no next agent, on every harness Cowork sends a line to.
    assert answered.json().get("continue_line", False) is (then.goes_on is not None)


@pytest.mark.parametrize(("kind", "agent", "harness", "draft_pr", "then"),
                         [cell for cell in CELLS if cell[4].send_back_to is not None])
async def test_a_sign_offs_send_back_runs_the_agent_its_then_names(
    api, factory_home, factory_work_item_project, monkeypatch, kind, agent, harness, draft_pr, then,  # noqa: F811
):
    if draft_pr is not None:
        offer_draft_pr(monkeypatch, offered=draft_pr)
    cell = SignOffCell(work_kind=kind, flow_agent=agent, harness=harness, draft_pr=bool(draft_pr),
                       decisions=("send_back",))
    db_uri = factory_home.db_uri
    item_id, session_id = plant_agent(db_uri=db_uri, project_id=factory_work_item_project, cell=cell)
    sign_off = open_sign_off(db_uri=db_uri, project_id=factory_work_item_project, item_id=item_id,
                             session_id=session_id, flow_agent=agent)
    async with api as client:
        sent = await _answer(client, sign_off, "send_back", note="Keep the cursor.")
    assert sent.status_code == 200, sent.text
    assert _open_agents(db_uri, item_id) == [then.send_back_to]


async def test_a_pr_reviews_sign_off_names_no_send_back_and_the_route_refuses_one(
    api, factory_home, factory_work_item_project,  # noqa: F811
):
    cell = SignOffCell(work_kind="pr_review", flow_agent="pr_review", harness="claude_code", draft_pr=False,
                       decisions=("send_back",))
    db_uri = factory_home.db_uri
    item_id, session_id = plant_agent(db_uri=db_uri, project_id=factory_work_item_project, cell=cell)
    sign_off = open_sign_off(db_uri=db_uri, project_id=factory_work_item_project, item_id=item_id,
                             session_id=session_id, flow_agent="pr_review")
    assert _then(sign_off).send_back_to is None
    async with api as client:
        refused = await _answer(client, sign_off, "send_back", note="Keep the cursor.")
    assert refused.status_code == 422, refused.text


async def test_a_plan_that_owes_its_linear_ticket_names_the_ticket_and_its_sign_off_opens_no_build(
    caller, api, factory_work_item_project, linear_project,  # noqa: F811
):
    _, scope, _, token, client = running(caller, factory_work_item_project, harness="claude_code")
    async with api as web:
        await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="Repair the sync worker.")
        sign_off, = asks(scope)
        assert _then(sign_off) == SignOffThen(goes_on="linear_ticket", send_back_to="start_work")
        receipt = await answer(web, sign_off, "sign_off")
    assert receipt.status_code == 200, receipt.text
    signed, = asks(scope)
    assert signed.handoff["linear_ticket_due"]


def test_a_then_leads_one_way_on():
    with pytest.raises(ValueError, match="exactly one of the two"):
        SignOffThen(next_agent="build", goes_on="draft_pr")
    with pytest.raises(ValueError, match="exactly one of the two"):
        SignOffThen(send_back_to="build")
    with pytest.raises(ValueError, match="only a Sign off that opens a next agent"):
        SignOffThen(goes_on="draft_pr", next_pick=NextStagePick(harness="claude_code"))
    with pytest.raises(ValueError, match="only a Sign off that opens a next agent has a start line"):
        SignOffThen(goes_on="draft_pr", next_start_line_heads={"claude_code": "Build on work item 1."})


def _row(db_uri: str, ask_id: str) -> AskRow:
    with read_transaction(db_uri=db_uri) as db:
        row = db.get(AskRow, ask_id)
    assert row is not None
    return row


async def test_a_sign_off_the_window_opened_takes_its_then_from_the_report_that_fills_it(
    api, body, factory_home,  # noqa: F811
):
    """No agent follows Plan until the kind arrives (``handoffs.following_agent``), so a sign-off the window opens
    on a work item with no kind has no ``then`` yet, and the window keeps Sign off's own name. The report that
    fills it brings the kind and the agent's suggestion, and ``then`` names the ask its Sign off opens."""
    db_uri = factory_home.db_uri
    async with api as client:
        item_id, first = await _start_item(client, body, None)
        gate = await client.post(f"{FACTORY_WORK_ITEMS_PATH}/{item_id}/gate", headers=START, json={"kind": "sign_off"})
        assert gate.status_code == 201, gate.text
        opened = _row(db_uri, gate.json()["gate_ask_id"])
        assert (opened.source, opened.summary or None, _then(opened)) == ("window", None, None)
        filled = _sign_off_ask(factory_home, item_id, first, work_kind="feature", recommended_model=SONNET)
        assert filled.ask_id == opened.ask_id
        then = filled.handoff.then
        assert sign_off_buttons(then) == SignOffThen(next_agent="build", send_back_to="start_work")
        assert (then.next_pick.launch_mode, then.next_pick.model) == ("own_login", "sonnet")
        signed = await _answer(client, filled, "sign_off")
        assert signed.status_code == 200, signed.text
    assert _open_agents(db_uri, item_id) == ["build"]
    assert _open_picks(db_uri, item_id) == [then.next_pick]


@pytest.mark.parametrize(("kind", "agent"), [("feature", "review"), ("pr_review", "pr_review")])
async def test_an_anton_reviews_sign_off_reaches_the_window_with_no_then(
    api, factory_home, factory_work_item_project, kind, agent,  # noqa: F811
):
    """``step_done`` takes an Anton agent's sign-off as any harness's, so an Anton Review's or PR review's sign-off
    reaches the window. Cowork sends no line to Anton, so its Sign off starts none of the agent's own work, and
    ``then`` names none: the window keeps Sign off's own name."""
    cell = SignOffCell(work_kind=kind, flow_agent=agent, harness="anton", draft_pr=False, decisions=("sign_off",))
    db_uri = factory_home.db_uri
    item_id, session_id = plant_agent(db_uri=db_uri, project_id=factory_work_item_project, cell=cell)
    sign_off = open_sign_off(db_uri=db_uri, project_id=factory_work_item_project, item_id=item_id,
                             session_id=session_id, flow_agent=agent)
    shown, = [ask for ask in read_factory_state(db_uri=db_uri).open_asks if ask.ask_id == sign_off.ask_id]
    assert shown.handoff.then is None
    async with api as client:
        answered = await _answer(client, sign_off, "sign_off")
    assert answered.status_code == 200, answered.text
    assert answered.json().get("continue_line", False) is False
    assert _open_agents(db_uri, item_id) == []


async def _refused_as_reopened(web, sign_off: AskRow, db_uri: str) -> AskRow:
    """Click Sign off on ``sign_off`` as it opened, which its answer refuses with ``ask_reopened`` once it has
    opened the sign-off again with what its answers lead to now. The sign-off as it opened again."""
    refused = await _answer(web, sign_off, "sign_off")
    assert (refused.status_code, refused.json()) == (409, {"reason": "ask_reopened"})
    reopened = _row(db_uri, sign_off.ask_id)
    assert (reopened.state, reopened.decision, reopened.launch_failure_reason) == ("open", None, SIGN_OFF_THEN_CHANGED)
    assert reopened.opened_seq > sign_off.opened_seq
    assert _open_agents(db_uri, sign_off.work_item_id) == []
    return reopened


async def test_a_kind_changed_after_the_sign_off_opened_opens_it_again_on_the_new_kinds_agent(
    api, body, factory_home,  # noqa: F811
):
    """The kind Plan picked with its sign-off stays the person's to change until the agent after Plan starts."""
    db_uri = factory_home.db_uri
    async with api as client:
        item_id, first = await _start_item(client, body, None)
        item = get_work_item(db_uri=db_uri, owner_user_id=OWNER, work_item_id=item_id)
        picked = _submit_draft(db_uri=db_uri, item=item, sid=first, draft="Repair the sync worker.",
                               work_kind="small_fix")
        sign_off = _row(db_uri, picked.ask_id)
        assert _where(sign_off) == SignOffThen(next_agent="build", send_back_to="start_work")
        changed = await client.patch(f"{FACTORY_WORK_ITEMS_PATH}/{item_id}", headers=START, json={"work_kind": "debug"})
        assert changed.status_code == 200, changed.text
        reopened = await _refused_as_reopened(client, sign_off, db_uri)
        assert _where(reopened) == SignOffThen(next_agent="debug", send_back_to="start_work")
        signed = await _answer(client, reopened, "sign_off")
        assert signed.status_code == 200, signed.text
    assert _open_agents(db_uri, item_id) == ["debug"]
    assert _open_picks(db_uri, item_id) == [_then(reopened).next_pick]


async def test_an_answer_auto_does_not_give_is_declined_before_the_sign_off_is_read_again(
    api, body, factory_home,  # noqa: F811
):
    """Auto never signs Plan off, so Auto's mark on a Plan sign-off whose kind changed is declined, and the refusal
    writes nothing: the sign-off keeps its ``then`` and its ``opened_seq``."""
    db_uri = factory_home.db_uri
    async with api as client:
        item_id, first = await _start_item(client, body, None)
        item = get_work_item(db_uri=db_uri, owner_user_id=OWNER, work_item_id=item_id)
        picked = _submit_draft(db_uri=db_uri, item=item, sid=first, draft="Repair the sync worker.",
                               work_kind="small_fix")
        sign_off = _row(db_uri, picked.ask_id)
        changed = await client.patch(f"{FACTORY_WORK_ITEMS_PATH}/{item_id}", headers=START, json={"work_kind": "debug"})
        assert changed.status_code == 200, changed.text
        declined = await _answer(client, sign_off, "sign_off", by_auto=True)
    assert (declined.status_code, declined.json()) == (409, {"reason": "auto_declined"})
    held = _row(db_uri, sign_off.ask_id)
    assert (held.state, held.opened_seq, held.handoff["then"]) == ("open", sign_off.opened_seq, sign_off.handoff["then"])


async def test_a_linear_team_set_after_the_sign_off_opened_opens_it_again_on_the_ticket(
    caller, api, factory_home, factory_work_item_project, linear_project,  # noqa: F811
):
    clear_the_team(db_uri=factory_home.db_uri, project_id=factory_work_item_project)
    item, scope, _, token, client = running(caller, factory_work_item_project, harness="claude_code")
    async with api as web:
        await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="Repair the sync worker.")
        sign_off, = asks(scope)
        assert _where(sign_off) == SignOffThen(next_agent="build", send_back_to="start_work")
        update_connections(db_uri=factory_home.db_uri, project_id=UUID(factory_work_item_project),
                           patch=ProjectConnectionsPatch(expected_linear_connection="tracker", linear_team="ENG"))
        reopened = await _refused_as_reopened(web, sign_off, scope.db_uri)
        assert _then(reopened) == SignOffThen(goes_on="linear_ticket", send_back_to="start_work")
        signed = await answer(web, reopened, "sign_off")
        assert signed.status_code == 200, signed.text
    assert _row(scope.db_uri, sign_off.ask_id).handoff["linear_ticket_due"]
    assert _open_agents(scope.db_uri, item.id) == []


async def test_a_suggestion_turned_off_after_the_sign_off_opened_signs_off_at_once_and_opens_on_the_kinds_pick(
    api, body, factory_home, work_settings_store,  # noqa: F811
):
    """``next_pick`` is the pick as the sign-off opened. A pick that changed after, as when the person turns off
    "Suggest each agent's picks", names no other button (``sign_off_buttons``), so the click signs off at once, and the
    next agent's ask proposes the pick as it stands."""
    db_uri = factory_home.db_uri
    async with api as client:
        await _general_on_claude_code(client)
        item_id, first = await _start_item(client, {**body, "request_id": str(uuid4())}, "general")
        sign_off = _sign_off_ask(factory_home, item_id, first, **SUGGESTION)
        suggested = sign_off.handoff.then.next_pick
        assert suggested.launch_mode == "own_login"
        assert (sign_off.handoff.then.next_agent, suggested.model, suggested.effort) == ("answer", "sonnet", "max")
        await put_work_settings(client, suggest_picks=False)
        signed = await _answer(client, _row(db_uri, sign_off.ask_id), "sign_off")
        assert signed.status_code == 200, signed.text
    row = _row(db_uri, sign_off.ask_id)
    assert (row.state, row.decision, row.launch_failure_reason) == ("answered", "sign_off", None)
    [opened] = _open_picks(db_uri, item_id)
    assert opened != suggested
