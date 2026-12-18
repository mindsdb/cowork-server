"""A sign-off ask opens with what its two answers lead to (``Handoff.then``, ``handoffs.sign_off_then``), and the
window names its buttons from it: Sign off starts the next agent or lets the agent's own work go on, and Send back runs
an agent again. Each cell answers the sign-off through the answer route and checks that the answer did what ``then``
said, so a button's name can't drift from what its click does."""

import pytest

from cowork.factory import ask_routes
from cowork.factory.ask_records import Handoff, NextStagePick, SignOffThen
from cowork.factory.snapshot import read_factory_state
from tests.factory.both_ways_sign_off import SignOffCell, open_sign_off, plant_agent
from tests.factory.draft_pr_tool import offer_draft_pr
from tests.factory.test_handoff_answers import _answer
from tests.factory.test_handoffs import asks, running
from tests.factory.test_linear_handoff import answer, linear_project  # noqa: F401 - linear_project is a fixture
from tests.factory.test_start_box import api  # noqa: F401 - api is a fixture
from tests.factory import test_factory_mcp as mcp

caller = mcp.caller

#: (kind, agent, harness, draft PR offered, the sign-off's ``then``)
CELLS = [
    ("feature", "start_work", "claude_code", True, SignOffThen(next_agent="build", send_back_to="start_work")),
    ("general", "start_work", "codex_tab", False, SignOffThen(next_agent="answer", send_back_to="start_work")),
    ("debug", "start_work", "claude_code", True, SignOffThen(next_agent="debug", send_back_to="start_work")),
    ("feature", "build", "claude_code", True, SignOffThen(goes_on="draft_pr", send_back_to="build")),
    ("small_fix", "build", "codex_tab", False, SignOffThen(next_agent="review", send_back_to="build")),
    ("debug", "debug", "claude_code", True, SignOffThen(goes_on="draft_pr", send_back_to="debug")),
    ("feature", "review", "claude_code", False, SignOffThen(goes_on="own_work", send_back_to="build")),
    ("debug", "review", "claude_code", False, SignOffThen(goes_on="own_work", send_back_to="debug")),
    ("pr_fix", "review", "claude_code", False, SignOffThen(goes_on="own_work", send_back_to="review")),
    ("pr_review", "pr_review", "claude_code", False, SignOffThen(goes_on="own_work")),
]


def _then(row) -> SignOffThen | None:
    return Handoff.model_validate(row.handoff).then


def _where(row) -> SignOffThen | None:
    """``then`` without its ``next_pick``: where each answer leads, which the cells name."""
    then = _then(row)
    return then and then.model_copy(update={"next_pick": None})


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
    offer_draft_pr(monkeypatch, offered=draft_pr)
    monkeypatch.setattr(ask_routes, "send_engine_sign_off_line_now", lambda **call: None)
    cell = SignOffCell(work_kind=kind, flow_agent=agent, harness=harness, draft_pr=draft_pr, decisions=("sign_off",))
    db_uri = factory_home.db_uri
    item_id, session_id = plant_agent(db_uri=db_uri, project_id=factory_work_item_project, cell=cell)
    sign_off = open_sign_off(db_uri=db_uri, project_id=factory_work_item_project, item_id=item_id,
                             session_id=session_id, flow_agent=agent)
    assert _where(sign_off) == then
    # The pill opens on the pick the opened ask proposes, and only a Sign off that opens an agent has one.
    shown = _then(sign_off).next_pick
    assert (shown is not None) is (then.next_agent is not None)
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
    offer_draft_pr(monkeypatch, offered=draft_pr)
    cell = SignOffCell(work_kind=kind, flow_agent=agent, harness=harness, draft_pr=draft_pr, decisions=("send_back",))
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
    item, scope, _, token, client = running(caller, factory_work_item_project, harness="claude_code")
    async with api as web:
        await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="Repair the sync worker.")
        sign_off, = asks(scope)
        assert _then(sign_off) == SignOffThen(goes_on="linear_ticket", send_back_to="start_work")
        receipt = await answer(web, sign_off, "sign_off")
    assert receipt.status_code == 200, receipt.text
    signed, = asks(scope)
    assert signed.handoff["linear_ticket_due"]


def test_a_then_leads_one_way_on():
    with pytest.raises(ValueError, match="never both"):
        SignOffThen(next_agent="build", goes_on="draft_pr")
    with pytest.raises(ValueError, match="never both"):
        SignOffThen(send_back_to="build")
    with pytest.raises(ValueError, match="only a Sign off that opens a next agent"):
        SignOffThen(goes_on="draft_pr", next_pick=NextStagePick(harness="claude_code"))


def test_a_work_item_with_no_kind_has_no_then_yet():
    """No agent follows Plan until the kind arrives (``handoffs.following_agent``), so the window keeps Sign off's
    own name."""
    from types import SimpleNamespace

    from cowork.factory.handoffs import sign_off_then

    item = SimpleNamespace(id="item", work_kind=None)
    assert sign_off_then(session=None, item=item, flow_agent="start_work", harness="claude_code") is None
