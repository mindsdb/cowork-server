"""``SnapshotWorkItem.done_stage_session``: the agent whose stage the person accepted, while its work item is still at
that stage. The window reads the stage Done by it (``stageState`` in cowork), before the next agent starts and
whatever the accepted agent still does."""

import pytest

from cowork.coding.project_models import RepositoryResource
from cowork.factory.ask_broker import settle_in_transaction
from cowork.factory.contract import SESSION_END_PATH
from cowork.factory.handoffs import GateRequest, open_manual_gate
from cowork.factory.models import AskRow
from cowork.factory.write_path import write_transaction
from tests.factory import test_factory_mcp as mcp
from tests.factory import test_linear_handoff, test_start_box
from tests.factory.test_close_handoff import finish, reference, snapshot
from tests.factory.test_final_handoff import FINDINGS, sign_off
from tests.factory.test_handoff_answers import (
    _answer, _branch_start, _launch_writer, _only_card, _set_state, _start_item, _submit_draft,
)
from tests.factory.test_handoffs import asks, running
from tests.factory.test_launch_go import DESKTOP
from tests.factory.test_start_draft_sign_off import start_from
from tests.factory.test_worktrees import make_repository

api = test_start_box.api
body = test_start_box.body
caller = mcp.caller
linear_project = test_linear_handoff.linear_project

DRAFT = "Retry the sync job three times, then show the error."


def _done(db_uri: str, item_id: str) -> str | None:
    return snapshot(db_uri, item_id).done_stage_session


@pytest.mark.parametrize(("answer", "done"), [("sign_off", True), ("stop_here", True), ("send_back", False)])
async def test_plans_stage_is_done_by_the_persons_answer_alone(api, body, factory_home, answer, done):
    uri = factory_home.db_uri
    async with api as web:
        item_id, plan = await _start_item(web, body, "feature")
        assert _done(uri, item_id) is None
        signed = _submit_draft(db_uri=uri, item=snapshot(uri, item_id), sid=plan, draft=DRAFT)
        assert _done(uri, item_id) is None
        note = {"note": "Keep the old limit."} if answer == "send_back" else {}
        assert (await _answer(web, signed, answer, **note)).status_code == 200
        # What the agent does afterwards doesn't undo it.
        for state in ("working", "idle"):
            _set_state(factory_home, plan, state)
            assert _done(uri, item_id) == (plan if done else None)


@pytest.mark.parametrize(("role", "kind"), [("build", "small_fix"), ("debug", "debug"), ("review", "feature"),
                                            ("pr_review", "pr_review")])
@pytest.mark.parametrize("harness", ["claude_code", "codex_engine"])
async def test_each_stage_with_a_sign_off_is_done_once_signed(caller, factory_work_item_project, role, kind, harness):
    item, scope, agent, token, client = running(caller, factory_work_item_project, role=role, kind=kind, harness=harness)
    receipt = await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="All checks pass")
    assert _done(scope.db_uri, item.id) is None
    with write_transaction(db_uri=scope.db_uri) as db:
        settle_in_transaction(session=db, row=db.get(AskRow, receipt["gate_ask_id"]), decision="sign_off",
                              source="window", answered_in="inbox")
    assert _done(scope.db_uri, item.id) == agent


async def test_a_stage_with_no_sign_off_is_done_by_its_closing_note(caller, factory_work_item_project):
    item, scope, answer, token, client = running(caller, factory_work_item_project, role="answer", kind="general")
    assert _done(scope.db_uri, item.id) is None
    await mcp.library_call(client, token, "step_done", summary="The job retries five times.", next=None)
    assert _done(scope.db_uri, item.id) == answer


async def test_a_closing_note_the_agent_never_wrote_leaves_the_stage_undone(caller, factory_work_item_project):
    """The person asked for the note from the window, then dismissed the request before the agent wrote one."""
    item, scope, answer, token, client = running(caller, factory_work_item_project, role="answer", kind="general")
    asked = open_manual_gate(db_uri=scope.db_uri, owner=scope.user_id, work_item_id=item.id, request=GateRequest())
    assert _done(scope.db_uri, item.id) is None
    with write_transaction(db_uri=scope.db_uri) as db:
        row = db.get(AskRow, asked.ask_id)
        assert (row.handoff["kind"], row.summary) == ("final", "")
        settle_in_transaction(session=db, row=row, decision="not_now", source="window", answered_in="inbox")
    assert _done(scope.db_uri, item.id) is None
    await mcp.library_call(client, token, "step_done", summary="The job retries five times.", next=None)
    assert _done(scope.db_uri, item.id) == answer


async def test_a_closing_note_after_a_sign_off_keeps_the_stage_done(caller, factory_work_item_project):
    item, scope, review, token, client = running(caller, factory_work_item_project, role="review", kind="small_fix")
    await sign_off(scope, client, token)
    await mcp.library_call(client, token, "step_done", summary="No defects.", next=None, findings=FINDINGS)
    assert [row.state for row in asks(scope)].count("open") == 0
    assert _done(scope.db_uri, item.id) == review


async def test_the_next_stage_starts_undone(api, body, factory_home, tmp_path, add_work_item_project_resources):
    uri = factory_home.db_uri
    add_work_item_project_resources(RepositoryResource(
        id="parser", name="parser", source_url="https://github.com/example/parser",
        local_path=str(make_repository(tmp_path, "parser")), default_branch="staging",
    ))
    async with api as web:
        item_id, plan = await _start_item(web, body, "feature")
        signed = _submit_draft(db_uri=uri, item=snapshot(uri, item_id), sid=plan, draft=DRAFT)
        assert (await _answer(web, signed, "sign_off")).status_code == 200
        assert _done(uri, item_id) == plan
        _set_state(factory_home, plan, "idle")
        card = _only_card(factory_home)
        assert (await _branch_start(web, card, pick=test_start_box.PICK)).status_code == 200
        build = await _launch_writer(web, card)
    item = snapshot(uri, item_id)
    assert (item.flow_step, build in item.session_ids, item.done_stage_session) == ("build", True, None)


async def test_a_plan_that_runs_again_on_its_signed_draft_stays_done(
    body, factory_home, factory_work_item_project, linear_project, api,
):
    """Plan ended before it created the ticket. Its next attempt carries the signed draft and asks for no sign-off."""
    uri = factory_home.db_uri
    async with api as web:
        item_id, plan = await _start_item(web, body, "feature")
        signed = _submit_draft(db_uri=uri, item=snapshot(uri, item_id), sid=plan, draft=DRAFT)
        assert (await _answer(web, signed, "sign_off")).status_code == 200
        assert (await web.post(SESSION_END_PATH.format(session_id=plan), headers=DESKTOP)).status_code == 204
        assert (await _answer(web, _only_card(factory_home), "rerun")).status_code == 200
        again = await start_from(web, _only_card(factory_home))
    assert _done(uri, item_id) == again


async def test_a_stop_here_still_counts_once_its_close_is_undone(api, body, factory_home):
    uri = factory_home.db_uri
    async with api as web:
        item_id, plan = await _start_item(web, body, "feature")
        signed = _submit_draft(db_uri=uri, item=snapshot(uri, item_id), sid=plan, draft=DRAFT)
        assert (await _answer(web, signed, "stop_here")).status_code == 200
        closed = await finish(web, item_id, reference(plan, signed.opened_seq, "build", None))
        assert _done(uri, item_id) is None
        undone = await web.post("/api/v1/factory/work-items/bulk/undo", headers=test_start_box.START,
                                json={"undo_token": closed["undo_token"]})
        assert undone.status_code == 200, undone.text
    assert _done(uri, item_id) == plan
