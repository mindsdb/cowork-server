"""The work item's current launch reports progress, hands off, or ends once."""

import asyncio
from dataclasses import replace
from typing import get_args
from uuid import UUID, uuid4

import pytest
from sqlmodel import col, select

from cowork.factory.ask_broker import get_ask_broker, settle_in_transaction
from cowork.factory.ask_records import Proposal
from cowork.factory.go_records import GoPick
from cowork.factory.contract import FINAL_HANDOFF_WITHDRAWAL, START_DRAFT_MAX_CHARS
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.events import ConversationEnded, SessionEnded
from cowork.factory.kind_pick_contract import (
    FACTORY_DEFAULT_PICKS_PATH, FACTORY_KIND_OF_WORK_PATH, FACTORY_START_PREFILL_PATH,
)
from cowork.factory.models import AskRow, FactoryWorkItemRow
from cowork.factory.work_item_contracts import WorkItemCreate, WorkKind, short_work_item_id
from cowork.factory.work_items import create_work_item, get_work_item, join_work_item, start_work_item
from cowork.factory import handoffs, launches
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory import test_factory_mcp as mcp
from tests.factory import test_start_box as start_box
from tests.factory.test_handoff_answers import _answer, _gate
from tests.factory.test_launch_go import BEARER


caller = mcp.caller
api = start_box.api
body = start_box.body


def running(caller, project, *, role="start_work", kind="feature", harness=None):
    """``harness`` is the agent's, by default the caller's."""
    original, _, client = caller
    item = create_work_item(db_uri=original.db_uri, owner_user_id=original.user_id, project_id=project,
                            item=WorkItemCreate(title="The title remains on the work item", work_kind=kind))
    name = f"{role}-{short_work_item_id(item.id)}"
    scope = replace(original, project_id=project, work_item_id=item.id, flow_agent=role,
                    harness=harness or original.harness)
    token = mcp.agent_token(scope, name, with_record=role in {"review", "pr_review"})
    item = start_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item.id,
                           session_id=name, flow_step=role, launch_id=name, start_line="Read the work item")
    return item, scope, name, token, client


def asks(scope):
    with read_transaction(db_uri=scope.db_uri) as db:
        return db.exec(select(AskRow).where(
            AskRow.work_item_id == scope.work_item_id,
        ).order_by(col(AskRow.opened_seq))).all()


def end_event(scope, session_id, reason, *, source="launcher", cls=SessionEnded):
    return append_event(db_uri=scope.db_uri, event=cls(
        user_id=scope.user_id, project_id=scope.project_id, work_item_id=scope.work_item_id,
        session_id=session_id, harness=scope.harness, source=source, data={"reason": reason},
    ))


@pytest.mark.parametrize("kind", get_args(WorkKind))
def test_each_kind_reaches_its_last_agent(kind):
    from cowork.factory.handoffs import flow_agents, following_agent

    expected = {
        "pr_review": ("pr_review",), "pr_fix": ("review",), "general": ("start_work", "answer"), "debug": ("start_work", "debug", "review"),
    }.get(kind, ("start_work", "build", "review"))
    assert flow_agents(kind) == expected
    assert [following_agent(work_kind=kind, flow_agent=agent) for agent in expected] == [*expected[1:], None]


async def test_one_manual_opening_takes_a_late_summary_and_a_deliberate_retry(caller, factory_work_item_project, api):
    item, scope, name, token, client = running(caller, factory_work_item_project, role="build", kind="docs")
    path = f"/api/v1/factory/work-items/{item.id}/gate"
    async with api as web:
        assert (await web.post(path, headers=BEARER)).status_code == 403
        results = await asyncio.gather(*[web.post(path, headers=start_box.START) for _ in range(2)])
        created, conflict = sorted(results, key=lambda result: result.status_code)
        assert (created.status_code, conflict.status_code, conflict.json()["detail"]) == (201, 409, "gate_open")
        opening = created.json()
        assert await mcp.library_call(client, token, "step_done", next="build", summary="Repeat Build") == "invalid_argument"
        request = {"next": "review", "summary": "The agent finished its draft"}
        assert await mcp.library_call(client, token, "step_done", **request) == opening
        assert await mcp.library_call(client, token, "step_done", **request) == opening
        get_ask_broker(db_uri=scope.db_uri).recover()
        row, = asks(scope)
        assert (row.ask_id, row.source, row.summary, row.state) == (opening["gate_ask_id"], "window", request["summary"], "open")
        assert row.handoff == {"kind": "next", "flow_agent": "build", "report_written": False, "redo_of": None}
        assert row.proposal["start_line"] == (
            f"Review on work item {short_work_item_id(item.id)} (docs). Read it with work_item_get for {item.id}, and load your Factory "
            "skills docs and review-own-pr (in Claude Code, cowork-factory:docs and cowork-factory:review-own-pr) "
            "and follow them."
        )
        assert row.start_opening["prefill"]["model"] == row.proposal["model"]
        assert [event.kind for event in events_after(db_uri=scope.db_uri, after=0)].count("ask.opened") == 1
        with write_transaction(db_uri=scope.db_uri) as db:
            settle_in_transaction(session=db, row=db.get(AskRow, row.ask_id), decision="not_now", source="window", answered_in="inbox")
        assert get_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item.id).flow_step == "build"
        again = await mcp.library_call(client, token, "step_done", **request)
        assert again["gate_ask_id"] != row.ask_id
        end_event(scope, name, "end_agent")
        assert [(r.state, r.handoff["kind"]) for r in asks(scope)] == [("answered", "next"), ("open", "next")]


async def test_the_manual_gate_names_a_stop_the_skill_declares(caller, factory_work_item_project, api):
    from tests.factory.test_skill_stops import install_steps

    item, scope, name, token, client = running(caller, factory_work_item_project, role="build", harness="claude_code")
    install_steps(scope, name, "risks: Risks (stop)")
    path = f"/api/v1/factory/work-items/{item.id}/gate"

    async def gate(kind):
        answered = await web.post(path, headers=start_box.START, json={"kind": kind})
        return answered.status_code, answered.json()

    async with api as web:
        due = (409, {"detail": "skill_stop_due"})
        assert [await gate(kind) for kind in ("sign_off", "next_agent")] == [due, due]
        await mcp.library_call(client, token, "step_done", agent_step="risks", summary="Review the risks")
        assert [await gate(kind) for kind in ("sign_off", "next_agent")] == [due, due]
        stop, = asks(scope)
        assert (await _answer(web, stop, "continue_step")).status_code == 200
        assert (await gate("sign_off"))[0] == 201
        # The sign-off that opened holds the hand-off now, which is not the stop's doing.
        assert await gate("next_agent") == (409, {"detail": "gate_open"})


async def test_progress_sign_off_answer_and_current_session(caller, factory_work_item_project):
    item, scope, name, token, client = running(caller, factory_work_item_project, role="build")
    peer = mcp.agent_token(scope, "other-build")
    join_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item.id, session_id="other-build")
    assert await mcp.library_call(client, peer, "step_done", agent_step="code") == "wrong_agent"
    assert await mcp.library_call(client, peer, "step_done", summary="another Build", next="review") == "wrong_agent"
    assert await mcp.library_call(client, token, "step_done", agent_step="verify") == (
        "invalid_argument: Available steps: plan, code, sign_off."
    )
    assert await mcp.library_call(client, token, "step_done", agent_step="code") == {"agent_step": "code"}
    changed = events_after(db_uri=scope.db_uri, after=0)[-1]
    assert changed.kind == "work_item.changed" and changed.data["agent_step"] == {"old": None, "new": "code"}
    assert "flow_step" not in changed.data and asks(scope) == []
    progress = await mcp.library_call(client, token, "work_item_get", work_item_id=item.id)
    assert (progress["flow_step"], progress["agent_step"]) == ("build", "code")
    assert set(progress["gates"].values()) == {"ask_me"}
    assert "sign_off" not in progress
    assert await mcp.library_call(client, token, "step_done", agent_step="sign_off") == {"agent_step": "sign_off"}
    assert asks(scope) == []
    await mcp.library_call(client, token, "library_write", kind="findings", title="Test results", markdown="Checks pass.")
    receipt = await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="Checks pass")
    row, = asks(scope)
    assert row.kind == "sign_off" and row.handoff["report_written"] and row.proposal is None
    assert await mcp.library_call(client, token, "step_done", summary="Ready", next="review") == "gate_open"
    with write_transaction(db_uri=scope.db_uri) as db:
        settle_in_transaction(session=db, row=db.get(AskRow, row.ask_id), decision="sign_off", source="window", answered_in="inbox")
    signed = (await mcp.library_call(client, token, "work_item_get", work_item_id=item.id))["sign_off"]
    assert signed == {**receipt, "opened_seq": row.opened_seq, "state": "answered", "decision": "sign_off"}
    assert "sign_off" not in await mcp.library_call(client, peer, "work_item_get", work_item_id=item.id)
    await mcp.library_call(client, token, "step_done", summary="Ready", next="review")
    assert asks(scope)[-1].proposal["flow_agent"] == "review"


async def test_closed_items_and_final_summary(caller, factory_work_item_project, api):
    item, scope, _, token, client = running(caller, factory_work_item_project, kind="general", role="answer")
    assert await mcp.library_call(client, token, "step_done", summary="Answered") == "invalid_argument"
    assert await mcp.library_call(client, token, "step_done", summary="Answered", next="review") == "invalid_argument"
    combined = {"agent_step": "answer", "summary": "Answered", "next": None}
    refused = await mcp.library_call(client, token, "step_done", **combined)
    assert refused == (
        "invalid_argument: Report the step with step_done(agent_step=...) alone. Then hand off with "
        "step_done(summary=..., next=...), omitting agent_step."
    )
    assert asks(scope) == []
    assert get_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item.id).agent_step is None
    assert await mcp.library_call(client, token, "step_done", agent_step="answer") == {"agent_step": "answer"}
    assert asks(scope) == []
    receipt = await mcp.library_call(client, token, "step_done", summary="Answered", next=None)
    final, = asks(scope)
    assert final.ask_id == receipt["gate_ask_id"] and final.handoff["kind"] == "final" and final.proposal is None
    # The closing note asks nothing: it closes as it opens, and stays in History with its note.
    assert (final.state, final.summary) == ("withdrawn", "Answered")
    closed = events_after(db_uri=scope.db_uri, after=0)[-1]
    assert (closed.kind, closed.data["reason"]) == ("ask.withdrawn", FINAL_HANDOFF_WITHDRAWAL)
    assert await mcp.library_call(client, token, "step_done", summary="Answered", next=None) == receipt
    assert len(asks(scope)) == 1
    async with api as web:
        for body in ({"decision": "start", "pick": start_box.PICK}, {"decision": "not_now"}):
            refused = await web.post(f"/api/v1/factory/asks/{final.ask_id}/answer", headers=start_box.START,
                                     json={**body, "opened_seq": final.opened_seq})
            assert refused.status_code == 409, refused.json()
        for state in ("done", "dropped", "combined"):
            with write_transaction(db_uri=scope.db_uri) as db:
                row = db.get(FactoryWorkItemRow, item.id)
                row.state = state
            assert await mcp.library_call(client, token, "step_done", agent_step="answer") == "not_open"
            response = await web.post(f"/api/v1/factory/work-items/{item.id}/gate", headers=start_box.START)
            assert (response.status_code, response.json()["detail"]) == (409, "not_open")
    assert len(asks(scope)) == 1


@pytest.mark.parametrize(("role", "kind", "next_agent", "offered"), [
    ("start_work", "general", "answer", True),
    # Build and Debug open their draft PRs after Sign off, so they name the next agent themselves.
    ("build", "docs", "review", False),
    ("debug", "debug", "review", False),
    ("review", "docs", None, False),
    ("pr_review", "pr_review", None, False),
])
async def test_combined_sign_off_and_handoff_explains_the_sign_off(
    caller, factory_work_item_project, api, role, kind, next_agent, offered,
):
    item, scope, _, token, client = running(caller, factory_work_item_project, role=role, kind=kind)
    combined = {"agent_step": "sign_off", "summary": "Checks pass", "next": next_agent}
    refused = await mcp.library_call(client, token, "step_done", **combined)
    opening = 'invalid_argument: Open Sign-off with step_done(agent_step="sign_off", summary=...), omitting next.'
    if offered:
        assert refused == f"{opening} End your turn. On Sign off, Cowork offers Start {next_agent.capitalize()}."
    else:
        assert refused == f"{opening} After approval, hand off with step_done(summary=..., next=...), omitting agent_step."
    async with api as web:
        response = await web.post(
            f"/api/v1/factory/work-items/{item.id}/gate", headers=start_box.START, json=combined,
        )
    assert response.status_code == 422
    assert {tuple(error["loc"]) for error in response.json()["detail"]} == {
        ("body", field) for field in combined
    }
    assert asks(scope) == []
    assert get_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item.id).agent_step is None


async def test_only_the_current_agents_confirmed_end_creates_a_recovery_ask(caller, factory_work_item_project):
    _, scope, name, _, _ = running(caller, factory_work_item_project, kind="debug", role="debug")
    for reason in ("clear", "resume", "fork"):
        end_event(scope, name, reason, source="hook", cls=ConversationEnded)
    mcp.agent_token(scope, "earlier-debug")
    end_event(scope, "earlier-debug", "process_exit")
    assert asks(scope) == []
    end_event(scope, name, "process_exit")
    end_event(scope, name, "end_agent")
    row, = asks(scope)
    assert row.kind == "next_agent" and row.handoff["kind"] == "ended"
    assert row.handoff["flow_agent"] == "debug" and row.proposal["flow_agent"] == "review"


async def test_split_plan_authorizes_only_the_parts_the_window_approved(caller, factory_work_item_project, api):
    item, scope, session_id, token, client = running(caller, factory_work_item_project, role="build")
    parts = [{"label": "a", "behavior": "Test retry", "low_hours": 1, "high_hours": 2, "repository_ids": []}]

    async def report(**arguments):
        return await mcp.library_call(client, token, "step_done", **arguments)

    async with api as web:
        request = {"summary": "Two changes", "parts": parts, "next": "build"}
        receipt = await report(**request)
        first, = asks(scope)
        assert first.ask_id == receipt["gate_ask_id"] and first.handoff["kind"] == "plan"
        assert first.parts[0]["label"] == "a"
        get_ask_broker(db_uri=scope.db_uri).recover()
        assert await report(**request) == await report(summary="Ready", next="review") == receipt
        assert (await web.post(f"/api/v1/factory/work-items/{item.id}/gate", headers=start_box.START)).status_code == 409

        async def approve(row, **overrides):
            return await web.post(f"/api/v1/factory/asks/{row.ask_id}/answer",
                                  headers=overrides.pop("headers", start_box.START),
                                  json={"decision": "approve_review_edits", "opened_seq": row.opened_seq, **overrides})

        assert (await approve(first, headers=BEARER)).status_code == 403
        assert (await approve(first, opened_seq=first.opened_seq + 1)).status_code == 409
        revised = [{**parts[0], "label": "b"}]
        assert await report(**{**request, "parts": revised}) != receipt
        old, second = asks(scope)
        assert old.state == "withdrawn" and second.parts[0]["label"] == "b"
        assert (await approve(old)).status_code == 409
        assert (await approve(second)).status_code == 200
        state = await mcp.library_call(client, token, "work_item_get", work_item_id=item.id)
        assert state["plan_review"] == {"gate_ask_id": second.ask_id, "opened_seq": second.opened_seq,
                                        "state": "answered", "decision": "approve_review_edits"}
        assert await report(**{**request, "parts": revised}) == {"gate_ask_id": second.ask_id}
        # A new parts list after sign-off also needs its own opening.
        third = await report(summary="Change parts", parts=parts, next="review")
        pending = asks(scope)[-1]
        assert pending.kind == "plan_review" and third == {"gate_ask_id": pending.ask_id}
        assert (await approve(pending)).status_code == 200
        handoff = await report(summary="Parts built and tested", parts=parts, next="review")
        assert await report(summary="Parts built and tested", parts=parts, next="review") == handoff
        assert asks(scope)[-1].handoff["kind"] == "next"
        from cowork.factory.ask_records import Ask
        get_ask_broker(db_uri=scope.db_uri).open(
            ask=Ask(ask_id="native-plan", kind="plan_review", harness=scope.harness, session_id=session_id, work_item_id=item.id,
                    summary="Harness plan", parts=parts, answerable_in=["tab"]),
            source="hook", user_id=scope.user_id, project_id=item.project_id,
        )
        native = asks(scope)[-1]
        assert native.handoff is None and (await approve(native)).status_code == 422


async def test_only_the_users_approval_of_the_newest_split_stands_for_its_parts_plan_approval(
    caller, factory_work_item_project, api,
):
    """A Build part never plans, so the user's Inbox approval of the newest split plan stands for its own: a part
    started under Ask in the Inbox then edits its worktree with no ask (``launches._part_plan_approved``). A newer
    split waiting for its answer takes that away."""
    item, scope, _, token, client = running(caller, factory_work_item_project, role="build")
    parts = [{"label": "a", "behavior": "Test retry", "low_hours": 1, "high_hours": 2, "repository_ids": []}]

    def approved() -> bool:
        with read_transaction(db_uri=scope.db_uri) as db:
            current = get_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item.id)
            return handoffs.split_plan_approved_by_user(session=db, item=current)

    async with api as web:
        await mcp.library_call(client, token, "step_done", summary="Two changes", parts=parts, next="build")
        split, = asks(scope)
        assert approved() is False
        answer = await web.post(f"/api/v1/factory/asks/{split.ask_id}/answer", headers=start_box.START,
                                json={"decision": "approve_review_edits", "opened_seq": split.opened_seq})
        assert answer.status_code == 200, answer.text
        assert approved() is True
        # A part's go carries the approval only for a Claude Code Build part that asks first in the Inbox.
        pick = GoPick(flow_agent="build", harness="claude_code", launch_mode="own_login", mode="manual", ask_first=True,
                      permission_mode="default")
        proposal = Proposal(flow_agent="build", work_item_id=item.id, start_line="Build part a", harness="claude_code",
                            launch_mode="own_login", working_folder="/tmp/work", part_label="a")
        with read_transaction(db_uri=scope.db_uri) as db:
            current = get_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item.id)

            def part_go(*, pick: GoPick = pick, proposal: Proposal | None = proposal) -> bool:
                return launches._part_plan_approved(session=db, pick=pick, proposal=proposal, item=current)

            assert part_go() is True
            assert part_go(pick=pick.model_copy(update={"ask_first": False})) is False
            assert part_go(pick=pick.model_copy(update={"harness": "codex_tab", "launch_mode": None})) is False
            assert part_go(pick=pick.model_copy(update={"flow_agent": "review"})) is False
            assert part_go(proposal=proposal.model_copy(update={"part_label": None})) is False
            assert part_go(proposal=None) is False
        await mcp.library_call(client, token, "step_done", summary="Change parts",
                               parts=[{**parts[0], "label": "b"}], next="build")
        newer = asks(scope)[-1]
        assert newer.state == "open"
        assert approved() is False
        # Auto's answer settles the split as handoff_answers._settle does, which grants a part nothing.
        with write_transaction(db_uri=scope.db_uri) as db:
            settle_in_transaction(session=db, row=db.get(AskRow, newer.ask_id), decision="approve_review_edits",
                                  source="sidecar", answered_in="auto")
        assert approved() is False


async def test_without_a_kind_row_the_later_gate_keeps_the_launch_over_the_user_default(api, body, factory_home):
    opening = {"prefill": {"harness": "claude_code", "launch_mode": "own_login", "mode": "manual",
                           "model": "sonnet", "effort": "low", "ultracode": False}, "prefill_source": "user_default"}
    async with api as client:
        removed = await client.delete(FACTORY_KIND_OF_WORK_PATH + "/general", headers=start_box.START)
        assert removed.status_code == 204, removed.text
        path = start_box.FACTORY_WORK_ITEMS_PATH
        first = await client.post(path, headers=start_box.START, json={**body, "opening": opening, "work_kind": "general"})
        assert first.status_code == 201, first.text
        receipt = first.json()
        launched = await start_box.check(client, session_id=str(uuid4()), ask_id=receipt["proposal_ask_id"])
        assert launched.status_code == 200, launched.text
        gate = await _gate(client, receipt["id"])
        with read_transaction(db_uri=factory_home.db_uri) as db:
            row = db.get(AskRow, gate)
            assert row.start_opening["prefill_source"] == "previous_launch"
            assert (row.proposal["model"], row.proposal["effort"]) == (body["pick"]["model"], body["pick"]["effort"])


async def test_sign_off_on_exit_and_delayed_reports_after_send_back(caller, factory_work_item_project):
    from cowork.factory.handoffs import open_next_in_transaction

    _, scope, name, token, client = running(caller, factory_work_item_project, role="build")
    await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="Ready for sign-off")
    end_event(scope, name, "process_exit")
    assert [(r.handoff["kind"], r.state) for r in asks(scope)] == [("sign_off", "withdrawn"), ("ended", "open")]

    item, scope, name, token, client = running(caller, factory_work_item_project, role="build")
    receipt = await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="Ready for sign-off")
    with write_transaction(db_uri=scope.db_uri) as db:
        sign_off = db.get(AskRow, receipt["gate_ask_id"])
        settle_in_transaction(session=db, row=sign_off, decision="send_back", source="window", answered_in="inbox")
        redo = open_next_in_transaction(session=db, item=item, subject_session_id=name, next_agent="build",
                                        summary="Review the fix", redo_of=name, note="The parser test still fails")
    for late in ({"agent_step": "code"}, {"summary": "Ready", "next": "review"},
                 {"agent_step": "sign_off", "summary": "A delayed sign-off"}):
        assert await mcp.library_call(client, token, "step_done", **late) == "gate_open"
    end_event(scope, name, "process_exit")
    opened, = [r for r in asks(scope) if r.state == "open"]
    assert opened.ask_id == redo.ask_id and opened.handoff["redo_of"] == name


async def test_handoff_replay_counts(caller, factory_work_item_project):
    """Replay the same producer calls on the base and head. Count real stored card changes."""
    catches, extras = {}, {}

    async def call(scope, client, token, label, expected, **arguments):
        before = len(asks(scope))
        # A base without the tool returns JSON-RPC "unknown tool".
        await mcp.rpc(client, token, "tools/call", name="step_done", arguments=arguments)
        (catches if expected else extras)[label] = len(asks(scope)) - before

    def end(scope, name, label, expected, reason, **kwargs):
        before = len(asks(scope))
        end_event(scope, name, reason, **kwargs)
        (catches if expected else extras)[label] = len(asks(scope)) - before

    _, scope, _, token, client = running(caller, factory_work_item_project)
    await call(scope, client, token, "skip Build", False, summary="Skip Build", next="review")
    await call(scope, client, token, "unsigned Start to Build", False, summary="Read the request", next="build")
    await call(scope, client, token, "repeat hand-off", False, summary="Read the request", next="build")
    _, scope, _, token, client = running(caller, factory_work_item_project, role="build")
    await call(scope, client, token, "Build Code progress", False, agent_step="code")
    await call(scope, client, token, "invalid Build step", False, agent_step="verify")
    peer = mcp.agent_token(scope, "peer-build")
    await call(scope, client, peer, "other Build", False, summary="Ready", next="review")
    await call(scope, client, token, "Build sign-off", True, agent_step="sign_off", summary="Tested")
    _, scope, _, token, client = running(caller, factory_work_item_project, role="answer", kind="general")
    await call(scope, client, token, "final Answer", True, summary="Answered", next=None)
    _, scope, name, _, _ = running(caller, factory_work_item_project, role="debug", kind="debug")
    for change in ("clear", "resume", "fork"):
        end(scope, name, change, False, change, cls=ConversationEnded, source="hook")
    end(scope, name, "confirmed exit", True, "process_exit")
    end(scope, name, "repeat exit", False, "process_exit")
    _, scope, name, _, _ = running(caller, factory_work_item_project)
    end(scope, name, "failed launch", False, "spawn_failed")
    print(f"Expected cards: {sum(catches.values())}/{len(catches)} {catches}")
    print(f"Extra cards: {sum(extras.values())}/{len(extras)} {extras}")
    assert all(count == 1 for count in catches.values())
    assert all(count == 0 for count in extras.values())


async def test_an_unreported_window_card_does_not_hide_the_agents_exit(caller, factory_work_item_project, api):
    item, scope, name, _, _ = running(caller, factory_work_item_project, role="build")
    async with api as web:
        created = await web.post(f"/api/v1/factory/work-items/{item.id}/gate", headers=start_box.START)
        assert created.status_code == 201
        empty, = asks(scope)
        closed = await web.post(f"/api/v1/factory/asks/{empty.ask_id}/answer", headers=start_box.START,
                                json={"decision": "not_now", "opened_seq": empty.opened_seq})
        assert closed.status_code == 200
        end_event(scope, name, "process_exit")
        end_event(scope, name, "end_agent")
        old, recovery = asks(scope)
        assert (old.decision, recovery.handoff["kind"], recovery.state) == ("not_now", "ended", "open")


@pytest.mark.parametrize(("role", "signed_off", "revised"), [
    # Start work's Sign off offers Build, and a revised report withdraws that card before it can start Build.
    ("start_work", ["sign_off", "next"], [("sign_off", "answered"), ("next", "withdrawn"), ("sign_off", "open")]),
    # Build opens its draft PRs after Sign off, so its Sign off offers no next agent yet.
    ("build", ["sign_off"], [("sign_off", "answered"), ("sign_off", "open")]),
])
async def test_sign_off_retries_return_the_human_decision_without_reopening(
    caller, factory_work_item_project, api, role, signed_off, revised,
):
    item, scope, _, token, client = running(caller, factory_work_item_project, role=role)
    async with api as web:
        report = {"agent_step": "sign_off", "summary": "All checks passed"}
        receipt = await mcp.library_call(client, token, "step_done", **report)
        row, = asks(scope)
        answer = await web.post(f"/api/v1/factory/asks/{row.ask_id}/answer", headers=start_box.START,
                                json={"decision": "sign_off", "opened_seq": row.opened_seq})
        assert answer.status_code == 200
        assert await mcp.library_call(client, token, "step_done", **report) == receipt
        assert (await mcp.library_call(client, token, "work_item_get", work_item_id=item.id))["sign_off"]["decision"] == "sign_off"
        assert [r.handoff["kind"] for r in asks(scope)] == signed_off
        new = await mcp.library_call(client, token, "step_done", **{**report, "summary": "Changed the fix and reran the checks"})
        assert new != receipt and asks(scope)[-1].state == "open"
        assert await mcp.library_call(client, token, "step_done", **report) == receipt
        assert [(r.handoff["kind"], r.state) for r in asks(scope)] == revised


@pytest.mark.parametrize(("project_model", "expected_model", "source"), [
    ("current-project-model", "current-project-model", "project_default"),
    (None, "personal-codex-model", "user_default"),
])
async def test_a_legacy_launch_without_picks_still_uses_the_original_harness_and_current_defaults(
    api, body, factory_home, project_model, expected_model, source,
):
    from cowork.factory.models import FactoryEventRow
    from cowork.models.project import Project

    opening = {"prefill": {"harness": "codex_engine", "launch_mode": None, "mode": "manual",
                           "model": "old-project-model", "effort": None, "ultracode": False},
               "prefill_source": "project_default"}
    async with api as client:
        removed = await client.delete(FACTORY_KIND_OF_WORK_PATH + "/general", headers=start_box.START)
        assert removed.status_code == 204, removed.text
        path = start_box.FACTORY_WORK_ITEMS_PATH
        first = await client.post(path, headers=start_box.START, json={**body, "opening": opening, "work_kind": "general"})
        assert first.status_code == 201
        receipt = first.json()
        first_session = str(uuid4())
        assert (await start_box.check(client, session_id=first_session, ask_id=receipt["proposal_ask_id"])).status_code == 200
        personal = await client.put(f"{FACTORY_DEFAULT_PICKS_PATH}/codex", headers=start_box.START,
                                    json={"model": "personal-codex-model"})
        assert personal.status_code == 200, personal.text
        with write_transaction(db_uri=factory_home.db_uri) as db:
            db.get(Project, UUID(body["project_id"])).code_default_model = project_model
            launch = db.exec(select(FactoryEventRow).where(
                FactoryEventRow.session_id == first_session, FactoryEventRow.kind == "session.launching",
            )).one()
            launch.data = {**launch.data, "launch": None, "model": None, "effort": None, "launch_mode": None}
        gate = await _gate(client, receipt["id"])
        with read_transaction(db_uri=factory_home.db_uri) as db:
            row = db.get(AskRow, gate)
            assert (row.proposal["harness"], row.proposal["model"]) == ("codex_engine", expected_model)
            assert row.start_opening["prefill_source"] == source


async def test_a_later_gate_keeps_the_actual_launch_over_the_first_starts_recommendation(api, body, factory_home):
    """Plan opened on the Codex engine's recommended picks, then the user chose Claude Code."""
    opening = {"prefill": {"harness": "codex_engine", "launch_mode": None, "mode": "manual",
                           "model": "gpt-sol-6-1", "effort": "medium", "ultracode": False},
               "prefill_source": "recommended"}
    async with api as client:
        removed = await client.delete(FACTORY_KIND_OF_WORK_PATH + "/general", headers=start_box.START)
        assert removed.status_code == 204, removed.text
        prefill = await client.get(FACTORY_START_PREFILL_PATH, headers=start_box.START, params={
            "work_kind": "general", "project_id": body["project_id"], "harness": "codex_engine",
        })
        assert prefill.json() == opening
        first = await client.post(start_box.FACTORY_WORK_ITEMS_PATH, headers=start_box.START,
                                  json={**body, "opening": opening, "work_kind": "general"})
        assert first.status_code == 201, first.text
        receipt = first.json()
        assert (await start_box.check(client, session_id=str(uuid4()), ask_id=receipt["proposal_ask_id"])).status_code == 200
        gate = await _gate(client, receipt["id"])
        with read_transaction(db_uri=factory_home.db_uri) as db:
            row = db.get(AskRow, gate)
            assert (row.proposal["harness"], row.proposal["model"], row.proposal["effort"]) == (
                "claude_code", body["pick"]["model"], body["pick"]["effort"],
            )
            assert row.start_opening["prefill_source"] == "previous_launch"


@pytest.mark.parametrize(("kind", "successor"), [("general", "answer"), ("docs", "build"), ("small_fix", "build"), ("debug", "debug")])
async def test_draft_requires_a_person_and_sign_off_opens_one_successor(caller, factory_work_item_project, api, kind, successor):
    item, scope, _, token, client = running(caller, factory_work_item_project, kind=kind)
    draft = "Use the existing Linear ticket" if kind == "small_fix" else "Draft for this item"
    finish = {"next": successor, "summary": "Ready"}
    report = {"agent_step": "sign_off", "summary": draft}
    path = f"/api/v1/factory/work-items/{item.id}/gate"
    for step in ("draft", "ticket_draft", "sign_off"):
        assert await mcp.library_call(client, token, "step_done", agent_step=step) == {"agent_step": step}
    if kind == "general":
        assert await mcp.library_call(client, token, "step_done", agent_step="create_ticket") == (
            "invalid_argument: Available steps: draft, ticket_draft, sign_off."
        )
    async with api as web:
        assert (await web.post(path, headers=start_box.START)).status_code == 409
        assert "sign_off_required:" in await mcp.library_call(client, token, "step_done", **finish)
        assert asks(scope) == []
        empty = await web.post(path, headers=start_box.START, json={"kind": "sign_off"})
        assert empty.status_code == 201
        gate, = asks(scope)
        decision = {"decision": "sign_off", "opened_seq": gate.opened_seq}
        url = f"/api/v1/factory/asks/{gate.ask_id}/answer"
        assert (await web.post(url, headers=start_box.START, json=decision)).status_code == 409
        assert await mcp.library_call(client, token, "step_done", **report) == empty.json()
        assert await mcp.library_call(client, token, "step_done", **report) == empty.json()
        conflict = await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="A different draft")
        assert conflict.startswith("gate_open:") and "earlier draft" in conflict
        gate, = asks(scope)
        assert gate.expires_at is None and gate.state == "open" and gate.summary == draft
        # The submitted draft waits in its sign-off, and the User story takes it only at Sign off.
        waiting = await mcp.library_call(client, token, "work_item_get", work_item_id=item.id)
        assert waiting["user_story"] == {"version": 1, "markdown": item.title}

        assert "sign_off_required:" in await mcp.library_call(client, token, "step_done", **finish)
        clicks = await asyncio.gather(*(web.post(url, headers=start_box.START, json=decision) for _ in range(2)))
        assert sorted(click.status_code for click in clicks) == [200, 409]
        # Of two clicks at once only one signs off, so the draft is the User story's one next version.
        saved = await mcp.library_call(client, token, "work_item_get", work_item_id=item.id)
        assert saved["user_story"] == {"version": 2, "markdown": draft}
        signed, following = asks(scope)
        pointer = "The signed plan is version 2 of the User story."
        assert (signed.decision, following.proposal["flow_agent"], following.summary) == ("sign_off", successor, pointer)
        assert following.go_recorded_at is None
        declined = await web.post(f"/api/v1/factory/asks/{following.ask_id}/answer", headers=start_box.START,
                                  json={"decision": "not_now", "opened_seq": following.opened_seq})
        assert declined.status_code == 200
        assert await mcp.library_call(client, token, "step_done", **finish) == {"gate_ask_id": following.ask_id}
        assert all(row.state == "answered" for row in asks(scope))
        reopened = await web.post(path, headers=start_box.START)
        assert reopened.status_code == 201 and reopened.json()["gate_ask_id"] != following.ask_id
        assert asks(scope)[-1].summary == pointer


async def test_a_signed_off_agent_takes_no_second_sign_off_by_hand(caller, factory_work_item_project, api):
    """Once the user signs the current agent off, the gate refuses another sign-off for it, even after Not now
    on the ask its sign-off opened leaves nothing outstanding."""
    item, scope, _, token, client = running(caller, factory_work_item_project, role="build", kind="docs")
    path = f"/api/v1/factory/work-items/{item.id}/gate"
    async with api as web:
        first = await web.post(path, headers=start_box.START, json={"kind": "sign_off"})
        assert first.status_code == 201, first.text
        await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="Checks pass")
        sign_off, = asks(scope)
        assert (sign_off.ask_id, sign_off.summary) == (first.json()["gate_ask_id"], "Checks pass")
        signed = await web.post(f"/api/v1/factory/asks/{sign_off.ask_id}/answer", headers=start_box.START,
                                json={"decision": "sign_off", "opened_seq": sign_off.opened_seq})
        assert signed.status_code == 200, signed.text
        for row in asks(scope):
            if row.state == "open":
                declined = await web.post(f"/api/v1/factory/asks/{row.ask_id}/answer", headers=start_box.START,
                                          json={"decision": "not_now", "opened_seq": row.opened_seq})
                assert declined.status_code == 200, declined.text
        before = [(row.ask_id, row.state) for row in asks(scope)]
        assert all(state == "answered" for _, state in before)

        again = await web.post(path, headers=start_box.START, json={"kind": "sign_off"})
        assert (again.status_code, again.json()) == (409, {"detail": "signed_off"})
        assert [(row.ask_id, row.state) for row in asks(scope)] == before


async def test_a_sign_off_sent_back_still_takes_an_empty_sign_off_by_hand(caller, factory_work_item_project, api):
    """Only Sign off ends an agent's sign-offs. After Send back and Not now on the redo, the same agent's sign-off
    by hand opens, and it shows none of the earlier draft."""
    item, scope, _, token, client = running(caller, factory_work_item_project, role="start_work", kind="docs")
    path = f"/api/v1/factory/work-items/{item.id}/gate"
    async with api as web:
        await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="The first draft")
        sign_off, = asks(scope)
        sent_back = await web.post(f"/api/v1/factory/asks/{sign_off.ask_id}/answer", headers=start_box.START,
                                   json={"decision": "send_back", "opened_seq": sign_off.opened_seq, "note": "Shorter"})
        assert sent_back.status_code == 200, sent_back.text
        _, redo = asks(scope)
        assert (redo.state, redo.handoff["redo_of"]) == ("open", sign_off.session_id)
        declined = await web.post(f"/api/v1/factory/asks/{redo.ask_id}/answer", headers=start_box.START,
                                  json={"decision": "not_now", "opened_seq": redo.opened_seq})
        assert declined.status_code == 200, declined.text

        opened = await web.post(path, headers=start_box.START, json={"kind": "sign_off"})
        assert opened.status_code == 201, opened.text
        *_, by_hand = asks(scope)
        assert (by_hand.ask_id, by_hand.kind, by_hand.source, by_hand.summary) == (
            opened.json()["gate_ask_id"], "sign_off", "window", "",
        )


async def test_old_successor_requires_approval_and_a_revised_draft_supersedes_a_declined_one(caller, factory_work_item_project, api):
    from cowork.factory.handoffs import open_next_in_transaction

    item, scope, sid, token, client = running(caller, factory_work_item_project, kind="general")
    with write_transaction(db_uri=scope.db_uri) as db:
        open_next_in_transaction(session=db, item=item, subject_session_id=sid, next_agent="answer", summary="Old hand-off")
    old, = asks(scope)
    async with api as web:
        async def answer(ask, decision, **fields):
            return await web.post(f"/api/v1/factory/asks/{ask.ask_id}/answer", headers=start_box.START,
                                  json={"decision": decision, "opened_seq": ask.opened_seq, **fields})
        assert (await answer(old, "start", pick=start_box.PICK)).json() == {"reason": "sign_off_required"}
        first = await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="First draft")
        old, draft = asks(scope)
        assert old.state == "withdrawn" and draft.ask_id == first["gate_ask_id"]
        assert (await answer(draft, "sign_off")).status_code == 200
        assert (await answer(asks(scope)[-1], "not_now")).status_code == 200

        await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="Different work")
        assert asks(scope)[-1].state == "open"
        refused = await mcp.library_call(client, token, "step_done", next="answer", summary="Reuse the prior approval")
        assert "sign_off_required" in refused
        end_event(scope, sid, "end_agent")
        assert [(r.handoff["kind"], r.proposal) for r in asks(scope) if r.state == "open"] == [("ended", None)]


@pytest.mark.parametrize(("kind", "role", "harness", "pr_due"), [
    ("feature", "build", "codex_engine", True),
    ("feature", "build", "claude_code", False),
    ("debug", "debug", "codex_engine", False),
])
async def test_sign_off_waits_for_a_draft_pr_only_when_offered_to_this_agent(
    caller, factory_work_item_project, api, monkeypatch, kind, role, harness, pr_due,
):
    from cowork.factory.launch_frame import agent_frame
    from cowork.factory.mcp_tools import STEP_DONE, TOOLS

    # A registered action for just one writer and harness. Its handler must never run on sign-off.
    draft_pr = replace(STEP_DONE, name="pr_create_draft", allowed_agents=frozenset({"build"}),
                       allowed_harnesses=frozenset({"codex_engine"}), handler=lambda *_: pytest.fail("unexpected push"))
    monkeypatch.setitem(TOOLS, draft_pr.name, draft_pr)
    item, scope, _, token, client = running(caller, factory_work_item_project, kind=kind, role=role, harness=harness)
    frame = agent_frame(item=item, flow_agent=role, harness=harness)
    assert ("call `pr_create_draft` once per changed repository" in frame) == pr_due
    assert ("On Sign off, Cowork offers Start Review." in frame) == (not pr_due)
    await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="Tests passed")
    sign_off, = asks(scope)
    async with api as web:
        answer = await web.post(f"/api/v1/factory/asks/{sign_off.ask_id}/answer", headers=start_box.START,
                                json={"decision": "sign_off", "opened_seq": sign_off.opened_seq})
        assert answer.status_code == 200, answer.text
    assert len(asks(scope)) == (1 if pr_due else 2)
    await mcp.library_call(client, token, "step_done", next="review", summary="PR ready for review")
    _, review = asks(scope)
    assert (review.proposal["flow_agent"], review.summary) == ("review", "PR ready for review" if pr_due else "Tests passed")


async def test_signing_off_a_draft_keeps_a_persons_user_story_edit_as_a_version(caller, factory_work_item_project, factory_home, api):
    from cowork.factory.library import get_page, get_page_version

    item, scope, _, token, client = running(caller, factory_work_item_project)
    page = get_page(db_uri=scope.db_uri, owner_user_id=scope.user_id, page_id=item.notes_page_id)
    path = factory_home.home / "library" / page.project_id / page.path
    path.write_text("A clarification from the person", encoding="utf-8")
    receipt = await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="The proposed change")
    gate, = asks(scope)
    assert receipt == {"gate_ask_id": gate.ask_id}
    # Submitting the draft saves nothing, so the file still holds only the person's words.
    assert path.read_text(encoding="utf-8") == "A clarification from the person"
    async with api as web:
        async def sign_off(shown):
            return await web.post(f"/api/v1/factory/asks/{shown.ask_id}/answer", headers=start_box.START,
                                  json={"decision": "sign_off", "opened_seq": shown.opened_seq})

        # No read kept the edit yet, so the first click keeps it and opens the sign-off again, which names it.
        refused = await sign_off(gate)
        assert (refused.status_code, refused.json()) == (409, {"reason": "ask_reopened"})
        gate, = asks(scope)
        assert gate.handoff["then"]["replaces_edit"] == 2
        signed = await sign_off(gate)
        assert signed.status_code == 200, signed.text
    saved = await mcp.library_call(client, token, "work_item_get", work_item_id=item.id)
    assert saved["user_story"] == {"version": 3, "markdown": "The proposed change"}
    assert path.read_text(encoding="utf-8") == "The proposed change"
    edited = get_page_version(db_uri=scope.db_uri, owner_user_id=scope.user_id, page_id=item.notes_page_id, version=2)
    assert (edited.actor.kind, edited.body_markdown) == ("external", "A clarification from the person")


async def test_draft_must_fit_the_sign_off_to_open_it(caller, factory_work_item_project):
    item, scope, _, token, client = running(caller, factory_work_item_project)
    original = await mcp.library_call(client, token, "work_item_get", work_item_id=item.id)
    refused = await mcp.library_call(client, token, "step_done", agent_step="sign_off",
                                     summary="x" * (START_DRAFT_MAX_CHARS + 1))
    assert "draft_not_shown_in_full" in refused and f"{START_DRAFT_MAX_CHARS:,} characters" in refused
    assert asks(scope) == []
    current = await mcp.library_call(client, token, "work_item_get", work_item_id=item.id)
    assert current["user_story"] == original["user_story"] and current["agent_step"] == original["agent_step"]
    # A draft past the 8,192 characters any other summary keeps opens its sign-off whole.
    await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="x" * 9000)
    gate, = asks(scope)
    assert gate.summary == "x" * 9000


async def test_send_back_proposes_a_fresh_start_work_with_the_note(api, caller, factory_work_item_project):
    item, scope, sid, token, client = running(caller, factory_work_item_project, kind="docs")
    receipt = await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="Write the guide")
    draft, = asks(scope)
    assert receipt["gate_ask_id"] == draft.ask_id
    async with api as web:
        answer = await web.post(f"/api/v1/factory/asks/{draft.ask_id}/answer", headers=start_box.START,
                                json={"decision": "send_back", "opened_seq": draft.opened_seq, "note": "Name the audience."})
        assert answer.status_code == 200, answer.text
    signed, redo = asks(scope)
    assert signed.decision == "send_back" and redo.handoff["redo_of"] == sid
    assert redo.proposal["flow_agent"] == "start_work" and redo.proposal["start_line"].endswith("Name the audience.")
    assert redo.summary == draft.summary
    assert "sign_off_required:" in await mcp.library_call(client, token, "step_done", next="build", summary="Skip revision")


async def test_only_a_late_summary_requests_a_full_snapshot_refresh(caller, factory_work_item_project, api, monkeypatch):
    from cowork.factory.notifier import notifier_for

    item, scope, _, token, client = running(caller, factory_work_item_project, role="build")
    notifications = []
    notifier = notifier_for(db_uri=scope.db_uri)
    monkeypatch.setattr(notifier, "publish", lambda: notifications.append("event"))
    monkeypatch.setattr(notifier, "publish_state_change", lambda: notifications.append("refresh"))
    for _ in range(2):
        assert await mcp.library_call(client, token, "step_done", agent_step="code") == {"agent_step": "code"}
    assert notifications == ["event"]
    async with api as web:
        gate = await web.post(f"/api/v1/factory/work-items/{item.id}/gate", headers=start_box.START)
        assert gate.status_code == 201
    for _ in range(2):
        assert await mcp.library_call(client, token, "step_done", summary="The draft is ready", next="review") == gate.json()
    assert notifications == ["event", "event", "refresh"]


async def test_start_rejects_unlaunchable_lines_before_recording_the_go(caller, factory_work_item_project, api):
    _, scope, _, token, client = running(caller, factory_work_item_project, kind="general")
    await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="Approved")
    draft, = asks(scope)
    async with api as web:
        assert (await web.post(f"/api/v1/factory/asks/{draft.ask_id}/answer", headers=start_box.START,
                               json={"decision": "sign_off", "opened_seq": draft.opened_seq})).status_code == 200
        _, gate = asks(scope)
        path = f"/api/v1/factory/asks/{gate.ask_id}/answer"
        payload = {"decision": "start", "opened_seq": gate.opened_seq, "pick": start_box.PICK}
        codex = {**start_box.PICK, "harness": "codex_engine"}
        for line, pick in (("\ufeffhelp ", start_box.PICK), ("--ignore-persisted-trust", start_box.PICK), ("x" * 200_001, codex)):
            rejected = await web.post(path, headers=start_box.START, json={**payload, "pick": pick, "start_line": line})
            assert rejected.status_code == 422
            assert asks(scope)[-1].go_recorded_at is None
        accepted = await web.post(path, headers=start_box.START, json={**payload, "pick": codex, "start_line": "help"})
        assert accepted.status_code == 200, accepted.text
        assert asks(scope)[-1].go_start_line == "help"
        from cowork.factory.ask_broker import reopen_launch_ask
        with write_transaction(db_uri=scope.db_uri) as db:
            reopen_launch_ask(session=db, row=db.get(AskRow, gate.ask_id), reason="spawn_failed")
        _, reopened = asks(scope)
        assert reopened.proposal["start_line"] == "help"
        retry = {**payload, "opened_seq": reopened.opened_seq}
        assert (await web.post(path, headers=start_box.START, json=retry)).status_code == 422
        assert asks(scope)[-1].state == "open"
        assert (await web.post(path, headers=start_box.START, json={**retry, "start_line": "Answer the question."})).status_code == 200
