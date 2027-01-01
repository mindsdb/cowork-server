"""The work item page's Start for an agent: ``POST /api/v1/factory/work-items/{id}/next-agent``.

Each test counts the hand-off asks in the store, never the snapshot's open cards alone, so a second open ask on
the subject would show."""

import asyncio
from uuid import uuid4

import pytest
from sqlmodel import col, select

from cowork.factory import handoffs, launches
from cowork.factory.contract import (
    FACTORY_WORK_ITEMS_PATH, SESSION_END_PATH, SESSION_RECORDS_PATH, WORK_ITEM_NEXT_AGENT_PATH, GoCheckRequest,
)
from cowork.factory.event_stream import events_after
from cowork.factory.handoffs import PLAN_STEPS, current_flow_session
from cowork.factory.measurement_rollups import measurement_work_item_id
from cowork.factory.models import AskRow, FactorySessionRecordRow, FactoryWorkItemRow
from cowork.factory.records import read_session_record
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_item_contracts import short_work_item_id
from cowork.factory.work_items import get_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory import test_factory_mcp as mcp
from tests.factory import test_start_box
from tests.factory.engine_plan_steps import PLAN
from tests.factory.test_codex_tab_handoffs import (
    CODEX, answer_hand_off, codex_exits, codex_go, codex_registers, ended_cards, start_again_fails,
    trust_step_then_start_again,
)
from tests.factory.test_handoff_answers import _answer, _launch, _start_item, _submit_draft
from tests.factory.test_handoffs import end_event, running
from tests.factory.test_hosted_tab_relaunch import relaunch
from tests.factory.test_launch_go import BEARER, DESKTOP, OWNER, WINDOW, check
from tests.factory.test_skill_stops import install_steps
from tests.factory.test_start_box import PICK, START

api = test_start_box.api
body = test_start_box.body
caller = mcp.caller

ENGINE_PICK = {"harness": "codex_engine", "model": "gpt", "effort": None, "ultracode": False}


async def _next(client, item_id, flow_agent, *, headers=START, **fields):
    return await client.post(WORK_ITEM_NEXT_AGENT_PATH.format(work_item_id=item_id), headers=headers,
                             json={"flow_agent": flow_agent, **fields})


def _ask_count(db_uri) -> int:
    with read_transaction(db_uri=db_uri) as db:
        return len(db.exec(select(AskRow.ask_id)).all())


def _handoffs(db_uri, item_id, *, state="open"):
    """The work item's hand-off asks in ``state``, oldest first, read from the store."""
    with read_transaction(db_uri=db_uri) as db:
        return db.exec(select(AskRow).where(
            AskRow.work_item_id == item_id, col(AskRow.handoff).is_not(None), AskRow.state == state,
        ).order_by(col(AskRow.opened_seq))).all()


def _row(db_uri, ask_id):
    with read_transaction(db_uri=db_uri) as db:
        return db.get(AskRow, ask_id)


def _card(db_uri, ask_id):
    return next(card for card in read_factory_state(db_uri=db_uri).open_asks if card.ask_id == ask_id)


def _verified(db_uri, session_id):
    with read_transaction(db_uri=db_uri) as db:
        return db.get(FactorySessionRecordRow, session_id).verified_launch_item


async def _signed_off(client, db_uri, item_id, first):
    """Start work's draft, signed off in the Inbox, which opens the sidecar's Answer ask."""
    item = get_work_item(db_uri=db_uri, owner_user_id=OWNER, work_item_id=item_id)
    sign_off = _submit_draft(db_uri=db_uri, item=item, sid=first, draft="Answer the question in the ticket")
    assert (await _answer(client, sign_off, "sign_off")).status_code == 200
    answer, = _handoffs(db_uri, item_id)
    return sign_off, answer


@pytest.mark.parametrize("ended", [False, True])
async def test_the_page_names_a_stop_the_current_agent_still_owes(caller, api, factory_work_item_project, ended):
    item, scope, sid, token, agent = running(caller, factory_work_item_project, role="build", harness="claude_code")
    install_steps(scope, sid, "risks: Risks (stop)")
    async with api as client:
        due = (409, {"error": "skill_stop_due"})
        refused = await _next(client, item.id, "review")
        assert (refused.status_code, refused.json()) == due
        await mcp.library_call(agent, token, "step_done", agent_step="risks", summary="Review the risks")
        if ended:
            end_event(scope, sid, "end_agent")
        refused = await _next(client, item.id, "review")
        assert (refused.status_code, refused.json()) == due
    # Nothing was written, so an ended agent's card still offers its run again.
    assert [row.handoff["kind"] for row in _handoffs(scope.db_uri, item.id)] == (["ended"] if ended else [])


@pytest.mark.parametrize("code", ["gate_open", "invalid_argument"])
async def test_a_refusal_the_page_has_no_code_for_is_still_a_refusal(
    caller, api, factory_work_item_project, monkeypatch, code,
):
    def refuse(**_):
        raise handoffs.HandoffError(code)

    item, *_ = running(caller, factory_work_item_project, role="build", harness="claude_code")
    monkeypatch.setattr(handoffs, "open_manual_gate_in_transaction", refuse)
    async with api as client:
        refused = await _next(client, item.id, "review")
    assert (refused.status_code, refused.json()) == (409, {"error": "wrong_agent"})


async def test_the_page_opens_the_next_agents_ask_once_and_names_the_ask_that_holds_it(api, body, factory_home):
    db_uri = factory_home.db_uri
    async with api as client:
        item_id, first = await _start_item(client, body, "general")

        refused = await _next(client, item_id, "answer", headers=BEARER)
        assert (refused.status_code, refused.json()["detail"]) == (403, "window_proof_required")
        refused = await _next(client, item_id, "answer", headers=WINDOW)
        assert (refused.status_code, refused.json()) == (401, {"detail": "factory_assertion_required"})
        for unknown in (str(uuid4()), "not-a-work-item"):
            refused = await _next(client, unknown, "answer")
            assert (refused.status_code, refused.json()) == (404, {"detail": "work_item_not_found"})
        refused = await _next(client, item_id, "build")
        assert (refused.status_code, refused.json()) == (422, {"error": "invalid_agent"})
        assert (await _next(client, item_id, "answer", ask_id="x")).status_code == 422
        assert (await _next(client, item_id, "nobody")).status_code == 422

        refused = await _next(client, item_id, "start_work")
        assert (refused.status_code, refused.json()) == (409, {"error": "agent_running"})
        # Start work's following agent still waits for its signed draft, as the gate does.
        refused = await _next(client, item_id, "answer")
        assert (refused.status_code, refused.json()) == (409, {"error": "sign_off_required"})
        assert _handoffs(db_uri, item_id) == []

        item = get_work_item(db_uri=db_uri, owner_user_id=OWNER, work_item_id=item_id)
        sign_off = _submit_draft(db_uri=db_uri, item=item, sid=first, draft="Answer the question in the ticket")
        refused = await _next(client, item_id, "answer")
        assert (refused.status_code, refused.json()) == (409, {"error": "ask_open", "ask_id": sign_off.ask_id})
        assert (await _answer(client, sign_off, "sign_off")).status_code == 200
        proposed, = _handoffs(db_uri, item_id)
        assert (proposed.source, proposed.proposal["flow_agent"]) == ("sidecar", "answer")

        # The ask the sign-off opened is that agent's ask: the button opens it and writes nothing.
        opened = await _next(client, item_id, "answer")
        assert (opened.status_code, opened.json()) == (200, {"ask_id": proposed.ask_id})
        refused = await _next(client, item_id, "start_work")
        assert (refused.status_code, refused.json()) == (409, {"error": "ask_open", "ask_id": proposed.ask_id})
        assert [row.ask_id for row in _handoffs(db_uri, item_id)] == [proposed.ask_id]

        assert (await _answer(client, _card(db_uri, proposed.ask_id), "not_now")).status_code == 200
        assert _handoffs(db_uri, item_id) == []
        created = await _next(client, item_id, "answer")
        assert created.status_code == 201, created.text
        ask_id = created.json()["ask_id"]
        assert ask_id != proposed.ask_id
        again = await _next(client, item_id, "answer")
        assert (again.status_code, again.json()) == (200, {"ask_id": ask_id})
        row, = _handoffs(db_uri, item_id)
        assert (row.ask_id, row.source, row.session_id, row.kind) == (ask_id, "window", first, "next_agent")
        # Start work's signed draft is its report, so the card says a report was written.
        assert row.handoff == {"kind": "next", "flow_agent": "start_work", "report_written": True, "redo_of": None}
        # Filled from the agent before it: which version of the User story holds the signed plan, and the kind's picks.
        assert row.summary == "The signed plan is version 2 of the User story."
        assert row.proposal["flow_agent"] == "answer"
        assert row.proposal["start_line"].startswith(
            f"Answer on work item {short_work_item_id(item_id)} (general). Read it with work_item_get for {item_id}"
        )
        assert row.start_opening["prefill"]["model"] == row.proposal["model"]

        card = _card(db_uri, ask_id)
        assert (await _answer(client, card, "start", pick=PICK)).status_code == 200
        refused = await _next(client, item_id, "answer")
        assert (refused.status_code, refused.json()) == (409, {"error": "go_pending"})
        second = await _launch(client, ask_id)
        item = get_work_item(db_uri=db_uri, owner_user_id=OWNER, work_item_id=item_id)
        assert (item.flow_step, item.session_ids) == ("answer", [first, second])

        refused = await _next(client, item_id, "answer")
        assert (refused.status_code, refused.json()) == (409, {"error": "agent_running"})
        # The kind runs no agent after Answer, and Start work isn't current any more.
        refused = await _next(client, item_id, "start_work")
        assert (refused.status_code, refused.json()) == (409, {"error": "wrong_agent"})
        assert _handoffs(db_uri, item_id) == []


async def test_two_starts_at_once_open_one_ask_that_the_running_agents_hand_off_joins(
    caller, factory_work_item_project, api,
):
    item, scope, name, token, client = running(caller, factory_work_item_project, role="build", kind="docs")
    async with api as web:
        refused = await _next(web, item.id, "build")
        assert (refused.status_code, refused.json()) == (409, {"error": "agent_running"})
        refused = await _next(web, item.id, "start_work")
        assert (refused.status_code, refused.json()) == (409, {"error": "wrong_agent"})

        both = await asyncio.gather(_next(web, item.id, "review"), _next(web, item.id, "review"))
        assert sorted(response.status_code for response in both) == [200, 201]
        ask_id, = {response.json()["ask_id"] for response in both}
        row, = _handoffs(scope.db_uri, item.id)
        assert (row.ask_id, row.source, row.session_id, row.summary) == (ask_id, "window", name, "")
        refused = await _next(web, item.id, "build")
        assert (refused.status_code, refused.json()) == (409, {"error": "ask_open", "ask_id": ask_id})

        joined = await mcp.library_call(client, token, "step_done", next="review", summary="Build is done")
        assert joined == {"gate_ask_id": ask_id}
        row, = _handoffs(scope.db_uri, item.id)
        assert (row.ask_id, row.source, row.summary) == (ask_id, "window", "Build is done")


async def test_the_page_settles_an_ended_card_as_rerun_and_its_go_records_attempt_two(api, body, factory_home):
    db_uri = factory_home.db_uri
    async with api as client:
        item_id, first = await _start_item(client, body, "general")
        assert (await client.post(SESSION_END_PATH.format(session_id=first), headers=DESKTOP)).status_code == 204
        ended, = _handoffs(db_uri, item_id)
        assert (ended.handoff["kind"], ended.session_id, ended.proposal) == ("ended", first, None)

        # The card's Start needs Start work's signed draft. The refusal rolls the card's settle back.
        refused = await _next(client, item_id, "answer")
        assert (refused.status_code, refused.json()) == (409, {"error": "sign_off_required"})
        assert [(row.ask_id, row.decision) for row in _handoffs(db_uri, item_id)] == [(ended.ask_id, None)]

        created = await _next(client, item_id, "start_work")
        assert created.status_code == 201, created.text
        ask_id = created.json()["ask_id"]
        assert (_row(db_uri, ended.ask_id).state, _row(db_uri, ended.ask_id).decision) == ("answered", "rerun")
        rerun, = _handoffs(db_uri, item_id)
        assert (rerun.ask_id, rerun.source, rerun.session_id, rerun.summary) == (ask_id, "window", first, "")
        assert (rerun.handoff["kind"], rerun.handoff["redo_of"], rerun.proposal["flow_agent"]) == (
            "next", first, "start_work",
        )
        again = await _next(client, item_id, "start_work")
        assert (again.status_code, again.json()) == (200, {"ask_id": ask_id})

        assert (await _answer(client, _card(db_uri, ask_id), "start", pick=PICK)).status_code == 200
        second = await _launch(client, ask_id)
        record = read_session_record(db_uri=db_uri, session_id=second)
        assert (record.started_by, record.attempt, record.redo_of, record.work_kind, record.flow_step) == (
            "user", 2, first, "general", "start_work",
        )


async def test_the_page_settles_an_ended_card_as_start_for_the_following_agent(
    caller, factory_work_item_project, api,
):
    item, scope, name, _, _ = running(caller, factory_work_item_project, role="build", kind="docs")
    end_event(scope, name, "end_agent")
    ended, = _handoffs(scope.db_uri, item.id)
    assert (ended.handoff["kind"], ended.proposal["flow_agent"]) == ("ended", "review")
    async with api as web:
        created = await _next(web, item.id, "review")
        assert created.status_code == 201, created.text
        ask_id = created.json()["ask_id"]
        assert (_row(scope.db_uri, ended.ask_id).state, _row(scope.db_uri, ended.ask_id).decision) == (
            "answered", "start",
        )
        row, = _handoffs(scope.db_uri, item.id)
        assert (row.ask_id, row.source, row.session_id, row.handoff["redo_of"]) == (ask_id, "window", name, None)
        assert row.proposal["flow_agent"] == "review"

        assert (await _answer(web, _card(scope.db_uri, ask_id), "start", pick=PICK)).status_code == 200
        review = str(uuid4())
        assert (await check(web, session_id=review, ask_id=ask_id)).status_code == 200
    record = read_session_record(db_uri=scope.db_uri, session_id=review)
    assert (record.started_by, record.attempt, record.redo_of, record.work_kind, record.flow_step) == (
        "user", 1, None, "docs", "review",
    )


@pytest.mark.parametrize("then", ["hands_off", "ends"])
async def test_the_agent_after_a_writer_whose_draft_pr_is_due_waits_for_the_writers_hand_off(
    caller, factory_work_item_project, api, then,
):
    """Build's Sign off with its draft PR due opens no next-agent ask, and Build hands off itself once the PR is
    open (``handoffs.sign_off_successor``). Until then the page's Start of Review answers draft_pr_due and opens
    nothing, so Review can't start before the PR and Build's report, and Build's own hand-off opens Review's one
    ask. When Build ends instead, its ended card holds the hand-off, and the page's Start settles that card."""
    item, scope, name, token, client = running(caller, factory_work_item_project, role="build", kind="feature",
                                               harness="claude_code")
    async with api as web:
        receipt = await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="Checks pass")
        signed = await _answer(web, _row(scope.db_uri, receipt["gate_ask_id"]), "sign_off")
        assert (signed.status_code, signed.json().get("continue_line")) == (200, True)
        assert _handoffs(scope.db_uri, item.id) == []
        asks_before = _ask_count(scope.db_uri)

        refused = await _next(web, item.id, "review")
        assert (refused.status_code, refused.json()) == (409, {"error": "draft_pr_due"})
        refused = await _next(web, item.id, "build")
        assert (refused.status_code, refused.json()) == (409, {"error": "agent_running"})
        assert _ask_count(scope.db_uri) == asks_before

        if then == "hands_off":
            handed = await mcp.library_call(client, token, "step_done", summary="Build is done", next="review")
            proposed, = _handoffs(scope.db_uri, item.id)
            assert handed == {"gate_ask_id": proposed.ask_id}
            assert (proposed.source, proposed.summary, proposed.proposal["flow_agent"]) == (
                "sidecar", "Build is done", "review",
            )
            opened = await _next(web, item.id, "review")
            assert (opened.status_code, opened.json()) == (200, {"ask_id": proposed.ask_id})
        else:
            end_event(scope, name, "end_agent")
            ended, = _handoffs(scope.db_uri, item.id)
            assert (ended.handoff["kind"], ended.proposal["flow_agent"]) == ("ended", "review")
            created = await _next(web, item.id, "review")
            assert created.status_code == 201, created.text
            assert (_row(scope.db_uri, ended.ask_id).state, _row(scope.db_uri, ended.ask_id).decision) == (
                "answered", "start",
            )
            row, = _handoffs(scope.db_uri, item.id)
            assert (row.ask_id, row.source, row.proposal["flow_agent"]) == (
                created.json()["ask_id"], "window", "review",
            )


async def test_a_rerun_of_an_agent_whose_records_were_deleted_answers_why_and_changes_nothing(
    api, body, factory_home,
):
    db_uri = factory_home.db_uri
    async with api as client:
        item_id, first = await _start_item(client, body, "general")
        assert (await client.post(SESSION_END_PATH.format(session_id=first), headers=DESKTOP)).status_code == 204
        ended, = _handoffs(db_uri, item_id)
        deleted = await client.delete(SESSION_RECORDS_PATH.format(session_id=first), headers=START)
        assert deleted.status_code == 204, deleted.text
        with read_transaction(db_uri=db_uri) as db:
            item = get_work_item(db_uri=db_uri, owner_user_id=OWNER, work_item_id=item_id)
            assert current_flow_session(session=db, item=item) == first
            asks_before = len(db.exec(select(AskRow.ask_id)).all())

        # Neither the card's Rerun nor its Start can open an ask from the deleted launch.
        for flow_agent in ("start_work", "answer"):
            refused = await _next(client, item_id, flow_agent)
            assert (refused.status_code, refused.json()) == (409, {"error": "redo_session_unavailable"})
        assert [(row.ask_id, row.decision) for row in _handoffs(db_uri, item_id)] == [(ended.ask_id, None)]
        with read_transaction(db_uri=db_uri) as db:
            assert len(db.exec(select(AskRow.ask_id)).all()) == asks_before


@pytest.mark.parametrize("records_deleted", [False, True])
async def test_the_page_runs_an_ended_agent_again_with_no_card_as_a_redo(api, body, factory_home, records_deleted):
    """Start work ends after the user's Not now on its Answer ask, so no ended card opens. Its run again from the
    page names it in ``redo_of`` and records attempt 2, and once its records are deleted it can't run again."""
    db_uri = factory_home.db_uri
    async with api as client:
        item_id, first = await _start_item(client, body, "general")
        _, proposed = await _signed_off(client, db_uri, item_id, first)
        assert (await _answer(client, _card(db_uri, proposed.ask_id), "not_now")).status_code == 200
        assert (await client.post(SESSION_END_PATH.format(session_id=first), headers=DESKTOP)).status_code == 204
        assert _handoffs(db_uri, item_id) == []
        if records_deleted:
            deleted = await client.delete(SESSION_RECORDS_PATH.format(session_id=first), headers=START)
            assert deleted.status_code == 204, deleted.text
            with read_transaction(db_uri=db_uri) as db:
                asks_before = len(db.exec(select(AskRow.ask_id)).all())
            refused = await _next(client, item_id, "start_work")
            assert (refused.status_code, refused.json()) == (409, {"error": "redo_session_unavailable"})
            with read_transaction(db_uri=db_uri) as db:
                assert len(db.exec(select(AskRow.ask_id)).all()) == asks_before
            return

        created = await _next(client, item_id, "start_work")
        assert created.status_code == 201, created.text
        ask_id = created.json()["ask_id"]
        row, = _handoffs(db_uri, item_id)
        assert (row.ask_id, row.source, row.session_id, row.summary) == (ask_id, "window", first, "")
        assert (row.handoff["kind"], row.handoff["redo_of"], row.proposal["flow_agent"]) == (
            "next", first, "start_work",
        )
        assert (await _answer(client, _card(db_uri, ask_id), "start", pick=PICK)).status_code == 200
        second = await _launch(client, ask_id)
    record = read_session_record(db_uri=db_uri, session_id=second)
    assert (record.started_by, record.attempt, record.redo_of, record.work_kind, record.flow_step) == (
        "user", 2, first, "general", "start_work",
    )


async def test_a_work_item_with_no_kind_yet_runs_only_start_work_again(caller, factory_work_item_project, api):
    """A work item with no kind runs Start work alone until Start work's sign-off picks the kind, so the page starts
    no agent after it, and runs Start work again once it ended, through its ended card's Rerun."""
    item, scope, name, _, _ = running(caller, factory_work_item_project, role="start_work", kind=None)
    async with api as web:
        refused = await _next(web, item.id, "build")
        assert (refused.status_code, refused.json()) == (422, {"error": "invalid_agent"})
        refused = await _next(web, item.id, "start_work")
        assert (refused.status_code, refused.json()) == (409, {"error": "agent_running"})
        assert _handoffs(scope.db_uri, item.id) == []

        end_event(scope, name, "end_agent")
        ended, = _handoffs(scope.db_uri, item.id)
        assert ended.handoff["kind"] == "ended"
        refused = await _next(web, item.id, "build")
        assert (refused.status_code, refused.json()) == (422, {"error": "invalid_agent"})
        created = await _next(web, item.id, "start_work")
        assert created.status_code == 201, created.text
    assert (_row(scope.db_uri, ended.ask_id).state, _row(scope.db_uri, ended.ask_id).decision) == ("answered", "rerun")
    row, = _handoffs(scope.db_uri, item.id)
    assert (row.ask_id, row.source, row.session_id, row.handoff["redo_of"], row.proposal["flow_agent"]) == (
        created.json()["ask_id"], "window", name, name, "start_work",
    )


async def test_a_draft_a_done_item_and_a_dropped_item_offer_no_start(api, body, factory_home):
    async with api as client:
        posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=body)
        assert posted.status_code == 201, posted.text
        draft = posted.json()["id"]
        assert get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=draft).state == "draft"
        refused = await _next(client, draft, "start_work")
        assert (refused.status_code, refused.json()) == (409, {"error": "not_open"})

        for action in ("done", "drop"):
            item_id, first = await _start_item(client, {**body, "request_id": str(uuid4())}, "general")
            ended = await client.post(SESSION_END_PATH.format(session_id=first), headers=DESKTOP)
            assert ended.status_code == 204, ended.text
            closed = await client.post(f"{FACTORY_WORK_ITEMS_PATH}/{item_id}/{action}", headers=START, json={})
            assert closed.status_code == 200, closed.text
            state = get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=item_id).state
            assert state == {"done": "done", "drop": "dropped"}[action]
            for flow_agent in ("start_work", "answer"):
                refused = await _next(client, item_id, flow_agent)
                assert (refused.status_code, refused.json()) == (409, {"error": "not_open"})
            assert _handoffs(factory_home.db_uri, item_id) == []


@pytest.mark.parametrize("change", ["combined", "no_agent_step"])
async def test_a_combined_item_or_one_with_no_agent_step_offers_no_start(
    caller, factory_work_item_project, api, change,
):
    """No route combines a work item yet, and none clears an in-progress item's agent step, so the row takes each
    state as a later route or an earlier store would leave it."""
    item, scope, _, _, _ = running(caller, factory_work_item_project, role="build", kind="docs")
    with write_transaction(db_uri=scope.db_uri) as db:
        row = db.get(FactoryWorkItemRow, item.id)
        if change == "combined":
            row.state = "combined"
        else:
            row.flow_step = None
        db.add(row)
    asks_before = _ask_count(scope.db_uri)
    async with api as web:
        for flow_agent in ("build", "review"):
            refused = await _next(web, item.id, flow_agent)
            assert (refused.status_code, refused.json()) == (409, {"error": "not_open"})
    assert _ask_count(scope.db_uri) == asks_before


async def test_a_held_plan_ask_names_itself_and_opens_nothing_beside_it(caller, factory_work_item_project, api):
    """A Codex writer's Plan ask holds its hand-off until the person answers it, for a run again and for the
    agent after it alike."""
    item, scope, _, token, client = running(
        caller, factory_work_item_project, role="build", kind="docs", harness="codex_tab",
    )
    receipt = await mcp.library_call(client, token, "step_done", agent_step=PLAN_STEPS["build"], summary=PLAN)
    plan, = _handoffs(scope.db_uri, item.id)
    assert (plan.ask_id, plan.kind) == (receipt["gate_ask_id"], "plan_review")
    async with api as web:
        for flow_agent in ("build", "review"):
            refused = await _next(web, item.id, flow_agent)
            assert (refused.status_code, refused.json()) == (409, {"error": "ask_open", "ask_id": plan.ask_id})
    assert [row.ask_id for row in _handoffs(scope.db_uri, item.id)] == [plan.ask_id]


async def test_a_held_final_ask_names_itself_and_opens_nothing_beside_it(caller, factory_work_item_project, api):
    """Answer is a general item's last agent, so the gate's hand-off for it opens the final ask."""
    item, scope, _, _, _ = running(caller, factory_work_item_project, role="answer", kind="general")
    async with api as web:
        gated = await web.post(f"{FACTORY_WORK_ITEMS_PATH}/{item.id}/gate", headers=START, json={"kind": "next_agent"})
        assert gated.status_code == 201, gated.text
        final, = _handoffs(scope.db_uri, item.id)
        assert (final.ask_id, final.handoff["kind"], final.proposal) == (gated.json()["gate_ask_id"], "final", None)
        refused = await _next(web, item.id, "answer")
        assert (refused.status_code, refused.json()) == (409, {"error": "ask_open", "ask_id": final.ask_id})
        refused = await _next(web, item.id, "start_work")
        assert (refused.status_code, refused.json()) == (409, {"error": "wrong_agent"})
    assert [row.ask_id for row in _handoffs(scope.db_uri, item.id)] == [final.ask_id]


async def test_the_agent_after_one_whose_records_were_deleted_answers_why_and_changes_nothing(
    api, body, factory_home,
):
    """Start work ends after the user's Not now on its Answer ask, so no card holds its hand-off. Each ask opens
    from the current agent's launch, which the records delete took, so the agent after it can't open either."""
    db_uri = factory_home.db_uri
    async with api as client:
        item_id, first = await _start_item(client, body, "general")
        _, proposed = await _signed_off(client, db_uri, item_id, first)
        assert (await _answer(client, _card(db_uri, proposed.ask_id), "not_now")).status_code == 200
        assert (await client.post(SESSION_END_PATH.format(session_id=first), headers=DESKTOP)).status_code == 204
        deleted = await client.delete(SESSION_RECORDS_PATH.format(session_id=first), headers=START)
        assert deleted.status_code == 204, deleted.text
        asks_before = _ask_count(db_uri)

        refused = await _next(client, item_id, "answer")

        assert (refused.status_code, refused.json()) == (409, {"error": "redo_session_unavailable"})
        assert _handoffs(db_uri, item_id) == []
        assert _ask_count(db_uri) == asks_before


async def _trust_step_exited(client, body, home) -> tuple[str, str, int]:
    """Answer's Codex tab ran only its trust step, which exited: it owes its start line."""
    item_id, ask_id = await answer_hand_off(client, body, home)
    session_id, seq = await codex_go(client, ask_id, trust_step=True)
    await codex_registers(client, session_id, seq)
    await codex_exits(client, session_id, seq)
    return item_id, session_id, seq


async def _start_again_failed(client, body, home) -> tuple[str, str, int]:
    """Answer's Start again that no process registered on: it still owes its start line."""
    item_id, session_id, seq = await trust_step_then_start_again(client, body, home)
    await start_again_fails(client, session_id, seq)
    return item_id, session_id, seq


@pytest.mark.parametrize("owed", [_trust_step_exited, _start_again_failed], ids=["trust_step", "start_again_failed"])
async def test_a_codex_tab_that_started_no_agent_runs_again_only_by_its_start_again(api, body, factory_home, owed):
    """No ended card opens on a Codex tab launch that ran no agent, since the user's Start again starts it, and
    the page's run again of the current agent would start a second one beside it."""
    async with api as client:
        item_id, session_id, seq = await owed(client, body, factory_home)
        assert ended_cards(factory_home, session_id) == []
        asks_before = _ask_count(factory_home.db_uri)

        refused = await _next(client, item_id, "answer")

        assert (refused.status_code, refused.json()) == (409, {"error": "agent_running"})
        assert _ask_count(factory_home.db_uri) == asks_before
        again = await relaunch(client=client, session_id=session_id, intent="start_again", seq=seq)
        assert again.status_code == 200, again.text


async def test_after_end_agent_on_a_trust_step_the_page_runs_the_agent_again(api, body, factory_home):
    """End agent rules Start again out. Once the ended card's Rerun ask got Not now, the page's run again opens a
    redo of the session that ran only its trust step."""
    db_uri = factory_home.db_uri
    async with api as client:
        item_id, session_id, _ = await _trust_step_exited(client, body, factory_home)
        assert (await client.post(SESSION_END_PATH.format(session_id=session_id), headers=DESKTOP)).status_code == 204
        ended, = ended_cards(factory_home, session_id)
        assert (await _answer(client, ended, "rerun")).status_code == 200
        rerun, = _handoffs(db_uri, item_id)
        assert (await _answer(client, _card(db_uri, rerun.ask_id), "not_now")).status_code == 200
        assert _handoffs(db_uri, item_id) == []

        created = await _next(client, item_id, "answer")

        assert created.status_code == 201, created.text
        row, = _handoffs(db_uri, item_id)
        assert (row.ask_id, row.source, row.session_id) == (created.json()["ask_id"], "window", session_id)
        assert (row.handoff["redo_of"], row.proposal["flow_agent"]) == (session_id, "answer")


async def test_an_ended_card_the_window_cannot_answer_is_named_and_left_open(api, body, factory_home):
    """The page settles an ended card only as the Inbox could answer it (``_answerable_handoff``). No path opens
    an ended card that only its tab answers, so the row takes that state by hand."""
    db_uri = factory_home.db_uri
    async with api as client:
        item_id, first = await _start_item(client, body, "general")
        assert (await client.post(SESSION_END_PATH.format(session_id=first), headers=DESKTOP)).status_code == 204
        ended, = _handoffs(db_uri, item_id)
        with write_transaction(db_uri=db_uri) as db:
            row = db.get(AskRow, ended.ask_id)
            row.answerable_in = ["tab"]
            db.add(row)

        refused = await _next(client, item_id, "start_work")

        assert (refused.status_code, refused.json()) == (409, {"error": "ask_open", "ask_id": ended.ask_id})
        assert [(row.ask_id, row.state, row.decision) for row in _handoffs(db_uri, item_id)] == [
            (ended.ask_id, "open", None),
        ]


def _engine_go(db_uri, ask_id):
    """The Codex engine's use of a recorded go, which joins the work item at the go."""
    session_id = str(uuid4())
    with write_transaction(db_uri=db_uri) as db:
        launches.use_go_in_transaction(session=db, request=GoCheckRequest(
            ask_id=ask_id, session_id=session_id, telemetry="cowork", harness_version=None, harness="codex_engine",
        ), memory_md="", extra_folders=[], library_folders=[])
    return session_id


@pytest.mark.parametrize("harness", ["claude_code", "codex_tab", "codex_engine"])
@pytest.mark.parametrize("opened_by", ["window", "sidecar"])
async def test_a_hand_started_go_records_the_user_and_keeps_its_kind_and_step(
    api, body, factory_home, harness, opened_by,
):
    """The page's Start records ``user``, and the ask the sign-off opened still records ``flow_step``. A hosted
    tab's record, Claude Code's or a Codex tab's, is written before its process joins the work item, so it reads
    the agent and the kind from the reserved go."""
    db_uri = factory_home.db_uri
    async with api as client:
        item_id, first = await _start_item(client, body, "general")
        _, proposed = await _signed_off(client, db_uri, item_id, first)
        ask_id = proposed.ask_id
        if opened_by == "window":
            assert (await _answer(client, _card(db_uri, ask_id), "not_now")).status_code == 200
            created = await _next(client, item_id, "answer")
            assert created.status_code == 201, created.text
            ask_id = created.json()["ask_id"]
        pick = {"claude_code": PICK, "codex_tab": CODEX, "codex_engine": ENGINE_PICK}[harness]
        assert (await _answer(client, _card(db_uri, ask_id), "start", pick=pick)).status_code == 200
        if harness == "claude_code":
            session_id = str(uuid4())
            assert (await check(client, session_id=session_id, ask_id=ask_id)).status_code == 200
        elif harness == "codex_tab":
            session_id, _ = await codex_go(client, ask_id)
        else:
            session_id = _engine_go(db_uri, ask_id)
    record = read_session_record(db_uri=db_uri, session_id=session_id)
    expected = "user" if opened_by == "window" else "flow_step"
    assert (record.started_by, record.agent, record.work_kind, record.flow_step, record.attempt) == (
        expected, harness, "general", "answer", 1,
    )
    assert _verified(db_uri, session_id) is (harness != "codex_engine")
    with read_transaction(db_uri=db_uri) as db:
        assert measurement_work_item_id(session=db, session_id=session_id) == item_id
    launched, = [event for event in events_after(db_uri=db_uri, after=0)
                 if event.kind == "session.launching" and event.session_id == session_id]
    assert launched.data["started_by"] == expected


@pytest.mark.parametrize(("source", "go_by", "expected"), [
    ("window", "click", "user"),
    # Auto's go records what it recorded before the page's Start existed.
    ("window", "auto", "flow_step"),
    ("sidecar", "click", "flow_step"),
    ("sidecar", "auto", "flow_step"),
])
def test_only_the_users_click_on_a_window_hand_off_records_the_user(source, go_by, expected):
    row = AskRow(
        ask_id="next", user_id=OWNER, project_id="project", kind="next_agent", source=source, go_by=go_by,
        handoff={"kind": "next", "flow_agent": "build", "report_written": False, "redo_of": None},
    )
    assert launches._started_by(row=row, flow_agent="review") == expected
    assert launches._started_by(row=row.model_copy(update={"update_page_id": "pg_" + "0" * 32}),
                                flow_agent="review") == "library_update"
