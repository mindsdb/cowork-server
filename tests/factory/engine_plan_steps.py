"""A Codex · MindsHub writer's plan go, taken the way the agent and the person take it.

The agent reports its plan with step_done on its plan step, which opens its Plan ask. The person approves the ask
through the route the Inbox calls, and the go sends the agent's build turn (cowork.factory.engine_plan_go).
"""

import time

from cowork.coding.contracts import CodingSession, SessionStatus
from cowork.factory.engine_mcp import engine_scope
from cowork.factory.engine_plan_go import build_line
from cowork.factory.handoffs import PLAN_STEPS, StepDoneInput, step_done
from cowork.factory.models import AskRow
from cowork.factory.write_path import read_transaction
from tests.factory.test_start_box import START

PLAN = "Patch the retry loop"
APPROVE = "approve_review_edits"


def open_plan(*, db_uri: str, service, session_id: str, flow_agent: str, summary: str = PLAN) -> AskRow:
    """The agent's plan report, through the scope its Code task's MCP server carries."""
    scope = engine_scope(db_uri=db_uri, session=service.get_session(session_id))
    receipt = step_done(session_id=session_id, scope=scope,
                        args=StepDoneInput(agent_step=PLAN_STEPS[flow_agent], summary=summary))
    with read_transaction(db_uri=db_uri) as db:
        return db.get(AskRow, receipt["gate_ask_id"])


async def approve_plan(client, plan: AskRow):
    """The person's Approve plan, from the Inbox."""
    return await client.post(f"/api/v1/factory/asks/{plan.ask_id}/answer", headers=START,
                             json={"decision": APPROVE, "opened_seq": plan.opened_seq})


def until(condition, *, timeout: float = 20.0):
    """Wait for ``condition`` to return a true value, and return it."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if value := condition():
            return value
        time.sleep(0.01)
    raise AssertionError("The condition never held")


def wait_for_build(service, engine, session_id: str, flow_agent: str, *, timeout: float = 20.0) -> CodingSession:
    """The task once the go's build turn has run."""
    def built() -> CodingSession | None:
        task = service.get_session(session_id)
        return task if (task.task_mode == "build" and task.status == SessionStatus.completed
                        and build_line(flow_agent) in engine.prompts) else None

    try:
        return until(built, timeout=timeout)
    except AssertionError:
        raise AssertionError(f"No build turn: {service.get_session(session_id).task_mode}, {engine.prompts}") from None
