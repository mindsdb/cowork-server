"""The person's Close at a signed hand-off and the next agent's Start compete for the same opening."""
from uuid import uuid4

import pytest

from cowork.factory import work_item_lifecycle
from cowork.factory.contract import FACTORY_WORK_ITEMS_PATH, SESSION_END_PATH
from cowork.factory.pr_records import PRCaller, apply_pr_observations
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_item_cleanup import CleanupInventory, CleanupTarget
from tests.factory import test_factory_mcp as mcp
from tests.factory import test_linear_handoff, test_start_box
from tests.factory.test_auto_mode import MINDSHUB, _auto_next_ask, _opened_on
from tests.factory.test_handoff_answers import _answer, _next_gates, _only_card, _set_state, _start_item, _submit_draft
from tests.factory.test_handoffs import running
from tests.factory.test_launch_go import DESKTOP, OWNER
from tests.factory.test_next_agent_http import _card, _row
from tests.factory.test_pr_records import _pr
from tests.factory.test_session_end import Store, open_ask
from tests.factory.test_start_box import PICK, START
from tests.factory.test_start_draft_sign_off import start_from


api = test_start_box.api
body = test_start_box.body
caller = mcp.caller
linear_project = test_linear_handoff.linear_project


def snapshot(db_uri, item_id):
    return next(item for item in read_factory_state(db_uri=db_uri, owner_user_id=OWNER).work_items if item.id == item_id)


def reference(session_id, sign_off_seq, next_agent, handoff_seq):
    return dict(session_id=session_id, sign_off_seq=sign_off_seq, next_agent=next_agent, handoff_seq=handoff_seq)


async def close(web, item_id, handoff, **choice):
    response = await web.post(f"{FACTORY_WORK_ITEMS_PATH}/{item_id}/done", headers=START,
                              json={"close_handoff": handoff, **choice})
    assert response.status_code == 200, response.text
    return response.json()


async def finish(web, item_id, handoff, **choice):
    result = await close(web, item_id, handoff, **choice)
    if result["needs_confirm"]:
        result = await close(web, item_id, handoff, **choice, confirm=True, confirmation_token=result["confirmation_token"])
    assert result["closed"] and result["kind"] == "transition", result
    return result


@pytest.mark.parametrize("defer_start", [False, True], ids=["on the next-agent ask", "after Not now"])
async def test_plan_can_close_a_small_fix_before_build(api, body, factory_home, defer_start):
    uri = factory_home.db_uri
    async with api as web:
        item_id, plan = await _start_item(web, body, "small_fix")
        item = snapshot(uri, item_id)
        signed = _submit_draft(db_uri=uri, item=item, sid=plan, draft="Fix the condition that drops the final row.")
        assert snapshot(uri, item_id).close_handoff is None
        assert (await _answer(web, signed, "sign_off")).status_code == 200
        build, = _next_gates(uri, item_id)
        shown = reference(plan, signed.opened_seq, "build", build.opened_seq)
        assert snapshot(uri, item_id).close_handoff.model_dump() == shown
        if defer_start:
            assert (await _answer(web, build, "not_now")).status_code == 200
            _set_state(factory_home, plan, "idle")
            assert (await close(web, item_id, shown))["kind"] == "stale"
            shown = reference(plan, signed.opened_seq, "build", None)
            assert snapshot(uri, item_id).close_handoff.model_dump() == shown
            _set_state(factory_home, plan, "working")
            assert snapshot(uri, item_id).close_handoff is None
            stale = await close(web, item_id, shown)
            assert stale["kind"] == "stale" and not stale["closed"]
            # Plan signed off and sits Idle, so Close has nothing to list and asks nothing.
            _set_state(factory_home, plan, "idle")
        op = str(uuid4())
        result = await finish(web, item_id, shown, operation_id=op)
        assert result["results"][0]["closed_reason"] == "done"
        assert (await close(web, item_id, shown, operation_id=op, replay_only=True))["closed"]
        changed = {**shown, "sign_off_seq": signed.opened_seq + 1}
        assert (await close(web, item_id, changed, operation_id=op, replay_only=True))["kind"] == "stale"
        done = snapshot(uri, item_id)
        assert (done.state, done.session_ids, done.close_handoff) == ("done", [plan], None)
        if not defer_start:
            assert _row(uri, build.ask_id).state == "withdrawn"
        undo = await web.post(f"{FACTORY_WORK_ITEMS_PATH}/bulk/undo", headers=START, json={"undo_token": result["undo_token"]})
        assert undo.status_code == 200
        assert snapshot(uri, item_id).state == "in_progress"


async def test_build_keeps_its_draft_pr_on_close_and_never_starts_review(caller, factory_work_item_project, factory_home, api):
    item, scope, build, token, client = running(caller, factory_work_item_project, role="build", kind="small_fix",
                                                harness="claude_code")
    async with api as web:
        signed_id = (await mcp.library_call(client, token, "step_done", agent_step="sign_off",
                                            summary="The fixes pass the test suite."))["gate_ask_id"]
        signed = _row(scope.db_uri, signed_id)
        answered = await _answer(web, signed, "sign_off")
        assert answered.status_code == 200 and answered.json()["continue_line"]
        # Build has signed off but still owes its draft PR and hand-off report.
        _set_state(factory_home, build, "idle")
        assert snapshot(scope.db_uri, item.id).close_handoff is None
        too_early = reference(build, signed.opened_seq, "review", None)
        assert (await close(web, item.id, too_early))["kind"] == "stale"

        # Its line to go on is on its way, so Close lists Build although it sits Idle.
        check = await web.post(f"{FACTORY_WORK_ITEMS_PATH}/{item.id}/done", headers=START, json={})
        assert [(agent["session_id"], agent["doing"]) for agent in check.json()["running_agents"]] == [(build, "working")]

        linked, = apply_pr_observations(db_uri=scope.db_uri, owner_user_id=scope.user_id, project_id=item.project_id,
                                        work_item_id=item.id, observations=[_pr(number=27)], complete=False,
                                        caller=PRCaller(session_id=build))
        assert (linked.state, linked.number, linked.session_id) == ("draft", 27, build)
        receipt = await mcp.library_call(client, token, "step_done", summary="Draft PR 27 is ready.", next="review")
        review = _row(scope.db_uri, receipt["gate_ask_id"])
        shown = reference(build, signed.opened_seq, "review", review.opened_seq)
        assert snapshot(scope.db_uri, item.id).close_handoff.model_dump() == shown
        await finish(web, item.id, shown)
        done = snapshot(scope.db_uri, item.id)
        assert (done.state, done.session_ids, done.prs, done.outcome) == ("done", [build], [linked], "open")
        assert _row(scope.db_uri, review.ask_id).state == "withdrawn"


async def test_a_plan_waiting_to_create_its_linear_ticket_cannot_close_at_handoff(
    body, factory_home, factory_work_item_project, linear_project, api,
):
    uri = factory_home.db_uri
    async with api as web:
        item_id, plan = await _start_item(web, body, "feature")
        signed = _submit_draft(db_uri=uri, item=snapshot(uri, item_id), sid=plan, draft="Fix the login condition.")
        assert (await _answer(web, signed, "sign_off")).status_code == 200
        # This Plan ends before creating the ticket. Its next attempt carries the signed draft but has no
        # sign-off, continuation line, or open hand-off ask of its own that would independently block Close.
        assert (await web.post(SESSION_END_PATH.format(session_id=plan), headers=DESKTOP)).status_code == 204
        assert (await _answer(web, _only_card(factory_home), "rerun")).status_code == 200
        again = await start_from(web, _only_card(factory_home))
        _set_state(factory_home, again, "idle")
        pending = snapshot(uri, item_id)
        assert pending.start_sign_off.session_id == again
        assert pending.start_sign_off.linear_ticket_due and pending.close_handoff is None
        shown = reference(again, signed.opened_seq, "build", None)
        assert (await close(web, item_id, shown))["kind"] == "stale"
        test_linear_handoff.clear_the_team(db_uri=uri, project_id=factory_work_item_project)
        assert snapshot(uri, item_id).close_handoff.model_dump() == shown


async def test_sending_back_a_plan_cannot_turn_its_redo_into_a_finish(api, body, factory_home):
    uri = factory_home.db_uri
    async with api as web:
        item_id, plan = await _start_item(web, body, "small_fix")
        item = snapshot(uri, item_id)
        draft = _submit_draft(db_uri=uri, item=item, sid=plan, draft="Replace the parser.")
        assert (await _answer(web, draft, "send_back", note="Keep the existing parser.")).status_code == 200
        redo, = _next_gates(uri, item_id)
        assert redo.handoff.redo_of == plan
        assert snapshot(uri, item_id).close_handoff is None
        assert (await close(web, item_id, reference(plan, draft.opened_seq, "build", redo.opened_seq)))["kind"] == "stale"
        assert _row(uri, redo.ask_id).state == "open"


async def test_unsigned_builds_manual_next_agent_prompt_cannot_close(caller, factory_work_item_project, api):
    item, scope, build, _, _ = running(caller, factory_work_item_project, role="build", kind="small_fix")
    async with api as web:
        opened = await web.post(f"{FACTORY_WORK_ITEMS_PATH}/{item.id}/gate", headers=START)
        assert opened.status_code == 201, opened.text
        review = _row(scope.db_uri, opened.json()["gate_ask_id"])
        assert (review.handoff["kind"], review.proposal["flow_agent"]) == ("next", "review")
        assert snapshot(scope.db_uri, item.id).close_handoff is None
        forged = reference(build, review.opened_seq, "review", review.opened_seq)
        assert (await close(web, item.id, forged))["kind"] == "stale"
        assert _row(scope.db_uri, review.ask_id).state == "open"


@pytest.mark.parametrize("auto_first", [True, False], ids=["Auto records Start first", "user closes first"])
async def test_a_delayed_close_or_auto_start_cannot_override_the_winner(api, body, factory_home, auto_first):
    uri = factory_home.db_uri
    async with api as web:
        item_id, ask_id = await _auto_next_ask(web, body, factory_home, pick=MINDSHUB)
        successor = _card(uri, ask_id)
        assert successor.auto.decision == "start"
        item = snapshot(uri, item_id)
        shown = item.close_handoff.model_dump()
        assert shown["next_agent"] == "answer"
        permission = open_ask(Store(uri, item.project_id, item.id), successor.session_id, "permission")
        checked = await close(web, item_id, shown)
        assert checked["needs_confirm"] and [ask["ask_id"] for ask in checked["open_asks"]] == [permission]
        confirm = dict(confirm=True, confirmation_token=checked["confirmation_token"])
        if auto_first:
            start = await _answer(web, successor, "start", by_auto=True, pick=_opened_on(successor))
            assert start.status_code == 200, start.text
            assert _row(uri, ask_id).go_used_at is None
            assert (await close(web, item_id, shown, **confirm))["kind"] == "stale"
            current = snapshot(uri, item_id)
            assert (current.state, current.close_handoff, current.session_ids) == ("in_progress", None, [successor.session_id])
        else:
            assert (await close(web, item_id, shown, **confirm))["closed"]
            late = await _answer(web, successor, "start", by_auto=True, pick=_opened_on(successor))
            assert late.status_code == 409
            current = snapshot(uri, item_id)
            assert (current.state, current.session_ids) == ("done", [successor.session_id])


async def test_held_auto_waits_and_manual_close_still_shows_the_unpushed_branch(api, body, factory_home, monkeypatch):
    uri = factory_home.db_uri
    async with api as web:
        item_id, ask_id = await _auto_next_ask(web, body, factory_home, pick=PICK)
        successor = _card(uri, ask_id)
        assert successor.auto is None
        item = snapshot(uri, item_id)
        shown = item.close_handoff.model_dump()
        inventory = CleanupInventory(targets=[CleanupTarget(resource_id="app", repo="example/app", branch="fix",
                                                            unpushed=True, commits=2)])
        monkeypatch.setattr(work_item_lifecycle, "inspect_items",
                            lambda *, work_item_ids, **_: {key: inventory for key in work_item_ids})
        failed = await _answer(web, successor, "start", by_auto=True, pick=_opened_on(successor))
        assert failed.status_code == 409
        checked = await close(web, item_id, shown)
        assert checked["needs_confirm"] and not checked["closed"]
        assert [(branch["branch"], branch["commits"]) for branch in checked["unpushed_branches"]] == [("fix", 2)]
        assert _row(uri, ask_id).state == "open" and snapshot(uri, item_id).state == "in_progress"
