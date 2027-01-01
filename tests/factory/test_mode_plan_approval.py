"""Approve plan reads the work item's Mode, and the worktree rules it adds, when the answer arrives."""

import pytest

from cowork.factory import claude_permission_asks
from cowork.factory.first_start import FactoryStartPick
from cowork.factory.models import AskRow, FactoryHostedTab
from cowork.factory.work_item_contracts import FlowAgent, WorkItemCreate, WorkItemMode, WorkItemPatch
from cowork.factory.work_items import create_work_item, patch_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_claude_dialog_asks import PLAN, SESSION, Agent, answer, asks, hook_answer, home  # noqa: F401
from tests.factory.test_launch_go import OWNER
from tests.factory.work_item_mode_both_ways import _go_row

MODEL = "claude-opus-5-5"


def auto_agent(home, project_id: str, worktree: str, *, flow_agent: FlowAgent, item_mode: WorkItemMode,  # noqa: F811
               permission_pick: str = "auto", start_permission_mode: str = "auto") -> tuple[Agent, str]:
    """A Claude Code agent whose go picked auto mode in a work item that held Auto, and whose work item holds
    ``item_mode`` now. Its tab works in ``worktree``, as a worktree route made it, so a writer's rules name it."""
    item_id = create_work_item(db_uri=home.db_uri, owner_user_id=OWNER, project_id=project_id,
                               item=WorkItemCreate(title="Fix the flaky login test")).id
    patch_work_item(db_uri=home.db_uri, owner_user_id=OWNER, work_item_id=item_id, patch=WorkItemPatch(mode="auto"))
    go = FactoryStartPick(model=MODEL, effort=None, ultracode=False).go_pick(flow_agent=flow_agent, mode="auto")
    assert (go.permission_mode, go.ask_first) == ("auto", False)
    agent = Agent(home, flow_agent=flow_agent, work_item_id=item_id)
    agent.spawn(permission_pick=permission_pick)
    with write_transaction(db_uri=home.db_uri) as db:
        tab = db.get(FactoryHostedTab, SESSION)
        tab.cwd, tab.worktree = worktree, worktree
        db.add(_go_row(project_id="project", tab=SESSION, go=go.model_dump(mode="json")))
    agent.start(permission_mode=start_permission_mode)
    if item_mode != "auto":
        patch_work_item(db_uri=home.db_uri, owner_user_id=OWNER, work_item_id=item_id,
                        patch=WorkItemPatch(mode=item_mode))
    return agent, item_id


def switch(home, item_id: str, mode: WorkItemMode) -> None:  # noqa: F811
    patch_work_item(db_uri=home.db_uri, owner_user_id=OWNER, work_item_id=item_id, patch=WorkItemPatch(mode=mode))


def recorded_approval(home) -> int | None:  # noqa: F811
    with read_transaction(db_uri=home.db_uri) as db:
        return db.get(FactoryHostedTab, SESSION).approved_plan_seq


def updates(decision: dict) -> list[dict]:
    return decision["updatedPermissions"]


@pytest.mark.parametrize("flow_agent", ["build", "start_work"])
def test_a_switch_to_manual_while_the_plan_card_is_open_reaches_the_approval(
    home, factory_work_item_project, tmp_path, flow_agent,  # noqa: F811
):
    """The card opened while the work item held Auto, and the person switched it to Manual before Approve plan. The
    approval sends the agent on in ``default``, as a Manual agent goes on, and a writer gets its worktree rules. The
    tab records the approval for either agent, so a relaunch brings it back in ``default``."""
    worktree = str(tmp_path.resolve())
    agent, item_id = auto_agent(home, factory_work_item_project, worktree, flow_agent=flow_agent, item_mode="auto")
    wait = agent.request("ExitPlanMode", PLAN)
    switch(home, item_id, "manual")
    answer(home, {"decision": "plan_accepted"})
    sent = updates(hook_answer(wait))
    assert sent[0] == {"type": "setMode", "mode": "default", "destination": "session"}
    if flow_agent == "build":
        allow, ask = sent[1:]
        assert (allow["behavior"], [rule["ruleContent"] for rule in allow["rules"]]) == ("allow", [f"/{worktree}/**"])
        assert ask["behavior"] == "ask" and ask["rules"]
    else:
        assert sent[1:] == []
    plan, = asks(home)
    with read_transaction(db_uri=home.db_uri) as db:
        assert recorded_approval(home) == db.get(AskRow, plan.ask_id).opened_seq


def test_a_plain_auto_approval_sends_the_agent_back_to_auto_with_no_rules(home, factory_work_item_project, tmp_path):  # noqa: F811
    """The work item holds Auto from the card's opening to the approval, so the writer goes back to auto mode and its
    approval adds no rule, and the tab records none."""
    agent, _ = auto_agent(home, factory_work_item_project, str(tmp_path.resolve()), flow_agent="build", item_mode="auto")
    wait = agent.request("ExitPlanMode", PLAN)
    answer(home, {"decision": "plan_accepted"})
    assert updates(hook_answer(wait)) == [{"type": "setMode", "mode": "auto", "destination": "session"}]
    assert recorded_approval(home) is None


def test_a_switch_back_to_auto_while_the_plan_card_is_open_reaches_the_approval(
    home, factory_work_item_project, tmp_path,  # noqa: F811
):
    """The card opened while the work item held Manual, and the person switched it back to Auto before Approve plan,
    so the writer goes back to auto mode with no rule."""
    agent, item_id = auto_agent(home, factory_work_item_project, str(tmp_path.resolve()), flow_agent="build",
                                item_mode="manual")
    wait = agent.request("ExitPlanMode", PLAN)
    switch(home, item_id, "auto")
    answer(home, {"decision": "plan_accepted"})
    assert updates(hook_answer(wait)) == [{"type": "setMode", "mode": "auto", "destination": "session"}]
    assert recorded_approval(home) is None


@pytest.mark.parametrize("item_mode", ["manual", "auto"])
def test_a_relaunch_that_came_back_in_default_keeps_the_writers_rules_on_its_next_approval(
    home, factory_work_item_project, tmp_path, item_mode,  # noqa: F811
):
    """An approval sent the auto-started writer on in ``default``, and its restore started it in ``default`` with Ask
    in the Inbox (``relaunch``), which desktop main records as the tab's pick. The agent's next plan approval keeps
    it in ``default`` and adds its worktree rules again, whichever Mode the work item holds now."""
    worktree = str(tmp_path.resolve())
    agent, _ = auto_agent(home, factory_work_item_project, worktree, flow_agent="build", item_mode=item_mode,
                          permission_pick="default")
    with write_transaction(db_uri=home.db_uri) as db:
        db.get(FactoryHostedTab, SESSION).start_permission_mode = "auto"
    wait = agent.request("ExitPlanMode", PLAN)
    answer(home, {"decision": "plan_accepted"})
    sent = updates(hook_answer(wait))
    assert sent[0] == {"type": "setMode", "mode": "default", "destination": "session"}
    assert [rule["ruleContent"] for rule in sent[1]["rules"]] == [f"/{worktree}/**"]


def test_one_read_serves_both_the_approvals_record_and_its_decision(
    home, factory_work_item_project, tmp_path, monkeypatch,  # noqa: F811
):
    """The broker asks whether the approval adds rules inside the answer's write, and then delivers the decision.
    Both come from one read of the Mode and the rules, so the tab never records rules the decision didn't send."""
    worktree = str(tmp_path.resolve())
    agent, item_id = auto_agent(home, factory_work_item_project, worktree, flow_agent="build", item_mode="auto")
    wait = agent.request("ExitPlanMode", PLAN)
    switch(home, item_id, "manual")
    reads = []
    read = claude_permission_asks.plan_approval

    def counted(**fields):
        reads.append(fields["session_id"])
        return read(**fields)

    monkeypatch.setattr(claude_permission_asks, "plan_approval", counted)
    answer(home, {"decision": "plan_accepted"})
    sent = updates(hook_answer(wait))
    assert reads == [SESSION]
    assert [rule["ruleContent"] for rule in sent[1]["rules"]] == [f"/{worktree}/**"]
    assert recorded_approval(home) is not None
