"""A writer's denied push leaves the next choice to the person on the work item's page."""

import asyncio
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from cowork.coding.project_models import RepositoryResource
from cowork.factory import draft_prs, events
from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.ask_records import DraftPr
from cowork.factory.contract import FACTORY_WORK_ITEMS_PATH
from tests.factory import test_factory_mcp as mcp
from tests.factory import test_start_box
from tests.factory.test_auto_mode import _opened_on, _set_mode
from tests.factory.test_close_handoff import snapshot
from tests.factory.test_handoff_answers import _answer, _branch_start, _gate, _launch_writer, _only_card, _start_item
from tests.factory.test_handoffs import running
from tests.factory.test_next_agent_http import _card, _handoffs, _next, _row
from tests.factory.test_skill_stops import agent_scope, emit, start_turn
from tests.factory.test_start_box import PICK, START
from tests.factory.test_worktrees import make_repository

api = test_start_box.api
body = test_start_box.body
caller = mcp.caller


async def _sign_off(*, web, agent, token, scope, sid):
    receipt = await mcp.library_call(agent, token, "step_done", agent_step="sign_off", summary="Checks pass")
    signed = await _answer(web, _row(scope.db_uri, receipt["gate_ask_id"]), "sign_off")
    assert signed.status_code == 200 and signed.json()["continue_line"], signed.text
    start_turn(scope, sid)


def _end_turn(*, scope, sid):
    emit(scope, sid, events.TurnEnded, source="hook", data=events.TurnEndedData(turn_index=1, reason="stop"))


def _draft(*, scope, sid, repo="example/parser", source="mcp"):
    broker = get_ask_broker(db_uri=scope.db_uri)
    draft = DraftPr(repo=repo, head="work-item-fixture", base="staging", title="Handle empty files",
                    body="Return an empty result.", agent=scope.flow_agent)
    deadline = datetime.now(UTC) + timedelta(minutes=10) if source == "mcp" else None
    opened = broker.open(
        ask=draft_prs._ask(ask_id=f"mcp-draft-pr-{uuid4()}", session_id=sid, scope=scope, draft=draft, expires_at=deadline),
        user_id=scope.user_id, project_id=scope.project_id, source=source, hold=draft_prs.DraftPrHold(),
        tool_name=draft_prs.DRAFT_PR_HOOK_TOOL,
    )
    assert opened is not None
    row = _row(scope.db_uri, opened.ask_id)
    return {"ask_id": row.ask_id, "opened_seq": row.opened_seq}


def _answer_draft(*, scope, ref, decision="deny", confirm=True):
    broker = get_ask_broker(db_uri=scope.db_uri)
    broker.answer(ask_id=ref["ask_id"], body={"decision": decision}, owner_for_mcp=lambda: scope.user_id)
    if confirm:
        broker.confirm(ask_id=ref["ask_id"])


async def _refused(*, web, item_id, ref):
    response = await _next(web, item_id, "review", denied_draft_pr=ref)
    assert (response.status_code, response.json()) == (409, {"error": "draft_pr_due"})


async def test_only_a_settled_denial_offers_one_review_that_waits_for_start_even_in_auto(
    api, caller, factory_work_item_project,
):
    item, scope, sid, token, agent = running(caller, factory_work_item_project, role="build", harness="claude_code")
    async with api as web:
        await _sign_off(web=web, agent=agent, token=token, scope=scope, sid=sid)
        await _set_mode(web, item.id, "auto")
        ref = _draft(scope=scope, sid=sid)
        _answer_draft(scope=scope, ref=ref, confirm=False)
        await _refused(web=web, item_id=item.id, ref=ref)
        broker = get_ask_broker(db_uri=scope.db_uri)
        broker.confirm(ask_id=ref["ask_id"])
        await _refused(web=web, item_id=item.id, ref=ref)
        early = await mcp.library_call(agent, token, "step_done", summary="The push was denied", next="review")
        assert "gate_open" in early
        _end_turn(scope=scope, sid=sid)
        broker.recover()
        shown = snapshot(scope.db_uri, item.id)
        assert shown.denied_draft_pr.model_dump() == {**ref, "session_id": sid}
        assert (await _next(web, item.id, "review")).status_code == 409
        gate = await web.post(f"{FACTORY_WORK_ITEMS_PATH}/{item.id}/gate", headers=START, json={"kind": "next_agent"})
        assert (gate.status_code, gate.json()) == (409, {"detail": "draft_pr_due"})
        await _refused(web=web, item_id=item.id, ref={**ref, "opened_seq": ref["opened_seq"] + 1})
        await _refused(web=web, item_id=item.id, ref={**ref, "ask_id": str(uuid4())})
        clicks = await asyncio.gather(*(_next(web, item.id, "review", denied_draft_pr=ref) for _ in range(2)))
        assert sorted(response.status_code for response in clicks) == [201, 409]
        opened, = _handoffs(scope.db_uri, item.id)
        assert opened.ask_id == next(reply.json()["ask_id"] for reply in clicks if reply.status_code == 201)
        assert (opened.session_id, opened.source, opened.proposal["flow_agent"]) == (sid, "window", "review")
        assert snapshot(scope.db_uri, item.id).denied_draft_pr is None
        late = await mcp.library_call(agent, token, "step_done", summary="The push was denied", next="review")
        assert late == {"gate_ask_id": opened.ask_id}
        card = _card(scope.db_uri, opened.ask_id)
        assert card.auto is None and card.summary == "The push was denied"
        auto = await _answer(web, card, "start", by_auto=True, pick=_opened_on(card))
        assert (auto.status_code, auto.json()) == (409, {"reason": "auto_declined"})
        assert _row(scope.db_uri, card.ask_id).go_recorded_at is None
        assert (await _answer(web, card, "not_now")).status_code == 200
        await _refused(web=web, item_id=item.id, ref=ref)
        assert _handoffs(scope.db_uri, item.id) == []
        assert _row(scope.db_uri, ref["ask_id"]).decision == "deny"


@pytest.mark.parametrize(("kind", "writer"), [("feature", "build"), ("debug", "debug")])
async def test_send_back_uses_the_writers_own_attempt_and_carries_the_note_once(
    api, body, factory_home, tmp_path, add_work_item_project_resources, kind, writer,
):
    add_work_item_project_resources(RepositoryResource(
        id="parser", name="parser", source_url="https://github.com/example/parser",
        local_path=str(make_repository(tmp_path, "parser")), default_branch="staging",
    ))
    note = "Handle an empty file before pushing."
    async with api as web:
        item_id, _ = await _start_item(web, body, kind)
        await _gate(web, item_id)
        first = _only_card(factory_home)
        assert (await _branch_start(web, first, pick=PICK)).status_code == 200
        sid = await _launch_writer(web, first)
        scope = agent_scope(factory_home.db_uri, sid)
        await _gate(web, item_id, "sign_off")
        assert (await _answer(web, _only_card(factory_home), "sign_off")).status_code == 200
        start_turn(scope, sid)
        ref = _draft(scope=scope, sid=sid)
        _answer_draft(scope=scope, ref=ref)
        _end_turn(scope=scope, sid=sid)
        for target, fields in ((writer, {}), (writer, {"note": "  "}), ("review", {"note": note}),
                               (writer, {"note": note, "session_id": sid}), (writer, {"note": note, "by_auto": True})):
            bad = await _next(web, item_id, target, denied_draft_pr={**ref, **fields})
            assert bad.status_code == 422, bad.text
        created = await _next(web, item_id, writer, denied_draft_pr={**ref, "note": note})
        assert created.status_code == 201, created.text
        redo = _only_card(factory_home)
        assert (redo.proposal.flow_agent, redo.handoff.redo_of, redo.handoff.sent_back) == (writer, sid, "starts")
        assert redo.proposal.start_line.count(note) == 1
        retry = await _next(web, item_id, writer, denied_draft_pr={**ref, "note": "A stale second click."})
        assert retry.status_code == 409
        started = await _branch_start(web, redo, pick=PICK, by_send_back=True)
        assert started.status_code == 200, started.text
        row = _row(scope.db_uri, redo.ask_id)
        assert row.go_by == "click" and row.go_start_line.count(note) == 1
        await _refused(web=web, item_id=item_id, ref=ref)


@pytest.mark.parametrize("retry", ["allow_once", "deny", "expired", "answered_in_tab"])
async def test_an_outstanding_sibling_holds_the_choice_and_a_newer_retry_replaces_it(
    api, caller, factory_work_item_project, retry,
):
    item, scope, sid, token, agent = running(caller, factory_work_item_project, role="build", harness="claude_code")
    async with api as web:
        await _sign_off(web=web, agent=agent, token=token, scope=scope, sid=sid)
        # The hook took its answer, so the next request is answerable while this older one awaits confirmation.
        sibling = _draft(scope=scope, sid=sid, repo="example/other", source="hook")
        _answer_draft(scope=scope, ref=sibling, confirm=False)
        first = _draft(scope=scope, sid=sid)
        _answer_draft(scope=scope, ref=first)
        _end_turn(scope=scope, sid=sid)
        await _refused(web=web, item_id=item.id, ref=first)
        broker = get_ask_broker(db_uri=scope.db_uri)
        broker.confirm(ask_id=sibling["ask_id"])
        assert snapshot(scope.db_uri, item.id).denied_draft_pr.ask_id == first["ask_id"]
        newest = _draft(scope=scope, sid=sid)
        await _refused(web=web, item_id=item.id, ref=first)
        if retry == "expired":
            assert broker.expire(ask_id=newest["ask_id"]).state == "expired"
        elif retry == "answered_in_tab":
            broker.answered_in_tab(ask_id=newest["ask_id"])
        else:
            _answer_draft(scope=scope, ref=newest, decision=retry)
        await _refused(web=web, item_id=item.id, ref=first)
        if retry == "deny":
            opened = await _next(web, item.id, "review", denied_draft_pr=newest)
            assert opened.status_code == 201, opened.text
        else:
            await _refused(web=web, item_id=item.id, ref=newest)
            assert "denied_draft_pr" not in snapshot(scope.db_uri, item.id).model_dump()


async def test_review_cannot_use_its_own_denial_or_a_denial_from_another_work_item(
    api, caller, factory_work_item_project,
):
    build, scope, sid, token, agent = running(caller, factory_work_item_project, role="build", harness="claude_code")
    async with api as web:
        ref = _draft(scope=scope, sid=sid)
        _answer_draft(scope=scope, ref=ref)
        await _sign_off(web=web, agent=agent, token=token, scope=scope, sid=sid)
        _end_turn(scope=scope, sid=sid)
        await _refused(web=web, item_id=build.id, ref=ref)
        other, review, reviewer, token, agent = running(caller, factory_work_item_project, role="review",
                                                       harness="claude_code")
        await _sign_off(web=web, agent=agent, token=token, scope=review, sid=reviewer)
        push = _draft(scope=review, sid=reviewer)
        _answer_draft(scope=review, ref=push)
        _end_turn(scope=review, sid=reviewer)
        await _refused(web=web, item_id=other.id, ref=push)
        await _refused(web=web, item_id=build.id, ref=push)
        assert snapshot(scope.db_uri, other.id).denied_draft_pr is None
        assert _handoffs(scope.db_uri, other.id) == []


@pytest.mark.parametrize("later", ["allow_once", "expired"])
async def test_a_newer_closed_draft_cannot_release_an_older_open_sibling(
    api, caller, factory_work_item_project, later,
):
    item, scope, sid, token, agent = running(caller, factory_work_item_project, role="build", harness="claude_code")
    async with api as web:
        await _sign_off(web=web, agent=agent, token=token, scope=scope, sid=sid)
        broker = get_ask_broker(db_uri=scope.db_uri)
        sibling = _draft(scope=scope, sid=sid, repo="example/other", source="hook")
        _answer_draft(scope=scope, ref=sibling, confirm=False)
        newest = _draft(scope=scope, sid=sid)
        if later == "expired":
            assert broker.expire(ask_id=newest["ask_id"]).state == "expired"
        else:
            _answer_draft(scope=scope, ref=newest, decision=later)

        gate = await web.post(f"{FACTORY_WORK_ITEMS_PATH}/{item.id}/gate", headers=START, json={"kind": "next_agent"})
        assert (gate.status_code, gate.json()) == (409, {"detail": "draft_pr_due"})
        early = await mcp.library_call(agent, token, "step_done", summary="Ready for review", next="review")
        assert "gate_open" in early
        assert _handoffs(scope.db_uri, item.id) == []

        # Confirming the older denial last cannot make it the newest request.
        broker.confirm(ask_id=sibling["ask_id"])
        released = await mcp.library_call(agent, token, "step_done", summary="Ready for review", next="review")
        opened, = _handoffs(scope.db_uri, item.id)
        assert released == {"gate_ask_id": opened.ask_id}
