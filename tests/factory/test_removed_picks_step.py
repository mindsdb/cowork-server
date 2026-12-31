"""An agent that reports the Picks step, which no agent takes now, reads which step comes next instead."""

import pytest

from tests.factory.test_factory_mcp import caller, library_call  # noqa: F401 - the agent's MCP fixture.
from tests.factory.test_handoffs import asks, running
from tests.factory.test_skill_stops import set_row


@pytest.mark.parametrize(("role", "kind", "first_step"), [
    ("start_work", "feature", "draft"), ("build", "feature", "plan"), ("review", "feature", "fix_plan"),
    ("review", "debug", "verify"), ("debug", "debug", "reproduce"), ("pr_review", "pr_review", "read_ask"),
    ("answer", "general", "answer"),
])
async def test_the_picks_step_is_refused_with_the_agents_first_step(
    caller, factory_work_item_project, role, kind, first_step,
):
    """Each agent's first step is the one its skill numbers first, and Review's on a Debug work item is Verify."""
    _, scope, _, token, client = running(caller, factory_work_item_project, role=role, kind=kind)
    refused = await library_call(client, token, "step_done", agent_step="picks")
    assert refused.startswith(
        "invalid_argument: Cowork has no picks step. Go on to your next step and report it with"
        f' step_done(agent_step="{first_step}").'
    )
    assert asks(scope) == []


async def test_the_picks_step_names_the_first_step_the_session_still_has(caller, factory_work_item_project):
    _, scope, session_id, token, client = running(caller, factory_work_item_project)
    set_row(scope, session_id, stage_steps=[
        {"id": "ticket_draft", "label": "Write it", "kind": "work"}, {"id": "sign_off", "label": None, "kind": "stop"}])
    refused = await library_call(client, token, "step_done", agent_step="picks")
    assert 'step_done(agent_step="ticket_draft")' in refused


async def test_another_step_the_agent_cant_take_names_the_available_steps(caller, factory_work_item_project):
    _, scope, _, token, client = running(caller, factory_work_item_project, role="build", kind="feature")
    assert await library_call(client, token, "step_done", agent_step="draft") == (
        "invalid_argument: Available steps: plan, code, sign_off."
    )
    assert asks(scope) == []
