"""The cells of the closing note's both-ways table (test_final_note_both_ways.py), and the run that records them.

Each cell drives one realistic end of a flow agent through the routes and tools Factory uses: the agent's
``step_done`` over MCP, the person's answers through the ask route, the window's hand-off by hand through the gate
route, and the launcher's end. It records what the person then sees: the asks still open on the work item, the
agent's step, the result of the agent's last call, and whether an "ended without a hand-off" card opened. Fix my
PR's Review takes the same last-agent path as a feature's Review, and only the Start box's own check of the PR makes
that work item, so it has no cell of its own.

This module runs unchanged at the base, so it imports nothing the change adds. To capture a base, export the commit
with ``git archive``, copy this file into its tests/factory, and run it there as a test file with
FINAL_NOTE_BOTH_WAYS_CAPTURE naming the fixture's path and FINAL_NOTE_BOTH_WAYS_COMMIT the full commit.
"""

import os
from collections.abc import Awaitable, Callable
from pathlib import Path

from pydantic import BaseModel

from cowork.factory.ask_broker import settle_in_transaction
from cowork.factory.models import AskRow
from cowork.factory.work_items import get_work_item
from cowork.factory.write_path import write_transaction
from tests.factory import test_factory_mcp as mcp
from tests.factory import test_start_box as start_box
from tests.factory.test_handoffs import asks, end_event, running

caller = mcp.caller
api = start_box.api

FINDINGS = {"raised": 2, "confirmed": 1, "refuted": 1}
CAPTURE_VAR = "FINAL_NOTE_BOTH_WAYS_CAPTURE"
COMMIT_VAR = "FINAL_NOTE_BOTH_WAYS_COMMIT"


class CellOutcome(BaseModel):
    cell: str
    #: The agent's last call's result: "ok", or the refusal code it returned.
    result: str
    #: Each open ask on the work item, as "kind/handoff kind/flow agent".
    open: list[str]
    agent_step: str | None
    ended_card: bool


class CellOutcomes(BaseModel):
    commit: str
    outcomes: list[CellOutcome]


def _result(value) -> str:
    return value.split(":", 1)[0] if isinstance(value, str) else "ok"


def _outcome(cell: str, scope, item, result) -> CellOutcome:
    rows = asks(scope)
    return CellOutcome(
        cell=cell, result=_result(result),
        open=[f"{row.kind}/{(row.handoff or {}).get('kind')}/{(row.handoff or {}).get('flow_agent')}"
              for row in rows if row.state == "open"],
        agent_step=get_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item.id).agent_step,
        ended_card=any((row.handoff or {}).get("kind") == "ended" for row in rows),
    )


async def _sign_off(scope, client, token, web, *, decision="sign_off", **fields):
    """The agent opens its sign-off, and the person answers it in the Inbox through the ask route."""
    receipt = await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="Checks pass on 86a7e83")
    with write_transaction(db_uri=scope.db_uri) as db:
        row = db.get(AskRow, receipt["gate_ask_id"])
        opened_seq = row.opened_seq
    answered = await web.post(f"/api/v1/factory/asks/{receipt['gate_ask_id']}/answer", headers=start_box.START,
                              json={"decision": decision, "opened_seq": opened_seq, **fields})
    assert answered.status_code == 200, answered.text


async def _closing_note(scope, client, token, *, findings=True):
    return await mcp.library_call(client, token, "step_done", summary="Review signed off. No defects left.", next=None,
                                  **({"findings": FINDINGS} if findings else {}))


Cell = Callable[..., Awaitable[CellOutcome]]


async def review_feature_signed(caller, project, web):
    item, scope, _, token, client = running(caller, project, role="review", kind="feature")
    await _sign_off(scope, client, token, web)
    await mcp.library_call(client, token, "step_done", agent_step="ask_for_reviews")
    return _outcome("Review (feature): Sign off, Ask for reviews, closing note", scope, item,
                    await _closing_note(scope, client, token))


async def review_small_fix_skips_ask_for_reviews(caller, project, web):
    item, scope, _, token, client = running(caller, project, role="review", kind="small_fix")
    await _sign_off(scope, client, token, web)
    return _outcome("Review (small fix): Sign off, closing note with no Ask for reviews report", scope, item,
                    await _closing_note(scope, client, token))


async def pr_review_signed(caller, project, web):
    item, scope, _, token, client = running(caller, project, role="pr_review", kind="pr_review")
    await _sign_off(scope, client, token, web)
    await mcp.library_call(client, token, "step_done", agent_step="post")
    return _outcome("PR review: Sign off, Post, closing note", scope, item, await _closing_note(scope, client, token))


async def answer_note(caller, project, web):
    item, scope, _, token, client = running(caller, project, role="answer", kind="general")
    await mcp.library_call(client, token, "step_done", agent_step="answer")
    return _outcome("Answer (General): closing note", scope, item, await _closing_note(scope, client, token, findings=False))


async def note_then_end(caller, project, web):
    item, scope, name, token, client = running(caller, project, role="review", kind="feature")
    await _sign_off(scope, client, token, web)
    result = await _closing_note(scope, client, token)
    end_event(scope, name, "end_agent")
    return _outcome("Review: closing note, then End agent", scope, item, result)


async def build_hands_off(caller, project, web):
    item, scope, _, token, client = running(caller, project, role="build", kind="docs")
    result = await mcp.library_call(client, token, "step_done", summary="Ready for review", next="review")
    return _outcome("Build hands off to Review", scope, item, result)


async def debug_hands_off(caller, project, web):
    item, scope, _, token, client = running(caller, project, role="debug", kind="debug")
    result = await mcp.library_call(client, token, "step_done", summary="Fixed; ready for review", next="review")
    return _outcome("Debug hands off to Review", scope, item, result)


async def build_ends_without_hand_off(caller, project, web):
    item, scope, name, token, client = running(caller, project, role="build", kind="docs")
    await mcp.library_call(client, token, "step_done", agent_step="code")
    end_event(scope, name, "end_agent")
    return _outcome("Build ends without a hand-off", scope, item, "ok")


async def build_sign_off_waits(caller, project, web):
    item, scope, _, token, client = running(caller, project, role="build", kind="docs")
    result = await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="Checks pass on 86a7e83")
    return _outcome("Build's sign-off waits for the person", scope, item, result)


async def plan_signed_off(caller, project, web):
    item, scope, _, token, client = running(caller, project, role="start_work", kind="feature")
    await _sign_off(scope, client, token, web)
    return _outcome("Plan signed off offers Build", scope, item, "ok")


async def window_final_before_note(caller, project, web):
    item, scope, _, token, client = running(caller, project, role="review", kind="feature")
    await _sign_off(scope, client, token, web)
    opened = await web.post(f"/api/v1/factory/work-items/{item.id}/gate", headers=start_box.START)
    return _outcome("Review: the person hands off by hand before the note", scope, item,
                    "ok" if opened.status_code == 201 else str(opened.status_code))


async def window_final_then_note(caller, project, web):
    item, scope, _, token, client = running(caller, project, role="review", kind="feature")
    await _sign_off(scope, client, token, web)
    await web.post(f"/api/v1/factory/work-items/{item.id}/gate", headers=start_box.START)
    return _outcome("Review: the person hands off by hand, then the note", scope, item,
                    await _closing_note(scope, client, token))


async def review_note_before_sign_off(caller, project, web):
    item, scope, _, token, client = running(caller, project, role="review", kind="feature")
    return _outcome("Review: closing note with no sign-off", scope, item, await _closing_note(scope, client, token))


async def review_note_after_send_back(caller, project, web):
    item, scope, _, token, client = running(caller, project, role="review", kind="feature")
    # The route's Send back opens a run again of the Build before Review, which this work item never ran, so the
    # person's answer settles here as the route records it.
    receipt = await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="Checks pass on 86a7e83")
    with write_transaction(db_uri=scope.db_uri) as db:
        settle_in_transaction(session=db, row=db.get(AskRow, receipt["gate_ask_id"]), decision="send_back",
                              source="window", answered_in="inbox")
    return _outcome("Review: closing note after Send back", scope, item, await _closing_note(scope, client, token))


async def pr_review_note_before_sign_off(caller, project, web):
    item, scope, _, token, client = running(caller, project, role="pr_review", kind="pr_review")
    return _outcome("PR review: closing note with no sign-off", scope, item, await _closing_note(scope, client, token))


async def note_twice(caller, project, web):
    item, scope, _, token, client = running(caller, project, role="review", kind="feature")
    await _sign_off(scope, client, token, web)
    await _closing_note(scope, client, token)
    return _outcome("Review: the same closing note twice", scope, item, await _closing_note(scope, client, token))


CELLS: tuple[Cell, ...] = (
    review_feature_signed, review_small_fix_skips_ask_for_reviews, pr_review_signed,
    answer_note, note_then_end, build_hands_off, debug_hands_off, build_ends_without_hand_off, build_sign_off_waits,
    plan_signed_off,
    window_final_before_note, window_final_then_note, review_note_before_sign_off, review_note_after_send_back,
    pr_review_note_before_sign_off, note_twice,
)


async def run_cells(caller, project, api) -> list[CellOutcome]:
    async with api as web:
        return [await cell(caller, project, web) for cell in CELLS]


async def test_capture(caller, factory_work_item_project, api):
    """Write the outcomes to FINAL_NOTE_BOTH_WAYS_CAPTURE; a no-op without it."""
    path = os.environ.get(CAPTURE_VAR)
    if not path:
        return
    outcomes = CellOutcomes(commit=os.environ[COMMIT_VAR], outcomes=await run_cells(caller, factory_work_item_project, api))
    Path(path).write_text(outcomes.model_dump_json(indent=2) + "\n", encoding="utf-8")
