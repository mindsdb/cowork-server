"""The work item's current launch reports progress, hands off, or ends once."""

import asyncio
from dataclasses import replace
from typing import get_args
from uuid import UUID, uuid4

import pytest
from sqlmodel import col, select

from cowork.factory.ask_broker import get_ask_broker, settle_in_transaction
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.events import ConversationEnded, SessionEnded
from cowork.factory.kind_pick_contract import FACTORY_DEFAULT_PICKS_PATH
from cowork.factory.models import AskRow, FactoryWorkItemRow
from cowork.factory.work_item_contracts import WorkItemCreate, WorkKind, work_item_row_id
from cowork.factory.work_items import create_work_item, get_work_item, join_work_item, start_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory import test_factory_mcp as mcp
from tests.factory import test_start_box as start_box
from tests.factory.test_launch_go import BEARER


caller = mcp.caller
api = start_box.api
body = start_box.body


def running(caller, project, *, role="start_work", kind="feature", harness=None):
    """``harness`` is the agent's, by default the caller's."""
    original, _, client = caller
    item = create_work_item(db_uri=original.db_uri, owner_user_id=original.user_id, project_id=project,
                            item=WorkItemCreate(title="The title remains on the work item", work_kind=kind))
    name = f"{role}-{item.number}"
    scope = replace(original, project_id=project, work_item_id=item.id, flow_agent=role,
                    harness=harness or original.harness)
    token = mcp.agent_token(scope, name)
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
        "pr_review": ("pr_review",), "general": ("start_work", "answer"), "debug": ("start_work", "debug", "review"),
    }.get(kind, ("start_work", "build", "review"))
    assert flow_agents(kind) == expected
    assert [following_agent(work_kind=kind, flow_agent=agent) for agent in expected] == [*expected[1:], None]


async def test_one_manual_opening_takes_a_late_summary_and_a_deliberate_retry(caller, factory_work_item_project, api):
    item, scope, name, token, client = running(caller, factory_work_item_project)
    path = f"/api/v1/factory/work-items/{item.id}/gate"
    async with api as web:
        assert (await web.post(path, headers=BEARER)).status_code == 403
        results = await asyncio.gather(*[web.post(path, headers=start_box.START) for _ in range(2)])
        created, conflict = sorted(results, key=lambda result: result.status_code)
        assert (created.status_code, conflict.status_code, conflict.json()["detail"]) == (201, 409, "gate_open")
        opening = created.json()
        assert await mcp.library_call(client, token, "step_done", next="review", summary="Skip Build") == "invalid_argument"
        request = {"next": "build", "summary": "The agent finished its draft"}
        assert await mcp.library_call(client, token, "step_done", **request) == opening
        assert await mcp.library_call(client, token, "step_done", **request) == opening
        get_ask_broker(db_uri=scope.db_uri).recover()
        row, = asks(scope)
        assert (row.ask_id, row.source, row.summary, row.state) == (opening["gate_ask_id"], "window", request["summary"], "open")
        assert row.handoff == {"kind": "next", "flow_agent": "start_work", "report_written": False, "redo_of": None}
        assert row.proposal["start_line"] == (
            f"Build on work item {item.number} (feature). Read it with work_item_get for {item.id}, and load your Factory "
            "skills feature and kickoff-ticket (in Claude Code, cowork-factory:feature and cowork-factory:kickoff-ticket) "
            "and follow them."
        )
        assert row.start_opening["prefill"]["model"] == row.proposal["model"]
        assert [event.kind for event in events_after(db_uri=scope.db_uri, after=0)].count("ask.opened") == 1
        with write_transaction(db_uri=scope.db_uri) as db:
            settle_in_transaction(session=db, row=db.get(AskRow, row.ask_id), decision="not_now", source="window", answered_in="inbox")
        assert get_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item.id).flow_step == "start_work"
        again = await mcp.library_call(client, token, "step_done", **request)
        assert again["gate_ask_id"] != row.ask_id
        end_event(scope, name, "end_agent")
        assert [(r.state, r.handoff["kind"]) for r in asks(scope)] == [("answered", "next"), ("open", "next")]


async def test_progress_sign_off_answer_and_current_session(caller, factory_work_item_project):
    item, scope, name, token, client = running(caller, factory_work_item_project, role="build")
    peer = mcp.agent_token(scope, "other-build")
    join_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item.id, session_id="other-build")
    assert await mcp.library_call(client, peer, "step_done", agent_step="code") == "wrong_agent"
    assert await mcp.library_call(client, peer, "step_done", summary="another Build", next="review") == "wrong_agent"
    assert await mcp.library_call(client, token, "step_done", agent_step="verify") == "invalid_argument"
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
    async with api as web:
        for state in ("done", "dropped", "combined"):
            with write_transaction(db_uri=scope.db_uri) as db:
                row = db.get(FactoryWorkItemRow, work_item_row_id(work_item_id=item.id))
                row.state = state
            assert await mcp.library_call(client, token, "step_done", agent_step="answer") == "not_open"
            response = await web.post(f"/api/v1/factory/work-items/{item.id}/gate", headers=start_box.START)
            assert (response.status_code, response.json()["detail"]) == (409, "not_open")
    assert len(asks(scope)) == 1


@pytest.mark.parametrize(("role", "kind", "next_agent"), [
    ("build", "docs", "review"),
    ("debug", "debug", "review"),
    ("review", "docs", None),
    ("pr_review", "pr_review", None),
])
async def test_combined_sign_off_and_handoff_explains_the_sign_off(
    caller, factory_work_item_project, api, role, kind, next_agent,
):
    item, scope, _, token, client = running(caller, factory_work_item_project, role=role, kind=kind)
    combined = {"agent_step": "sign_off", "summary": "Checks pass", "next": next_agent}
    refused = await mcp.library_call(client, token, "step_done", **combined)
    assert refused == (
        'invalid_argument: Open Your sign-off with step_done(agent_step="sign_off", summary=...), '
        "omitting next. After approval, hand off with step_done(summary=..., next=...), omitting agent_step."
    )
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


async def test_later_gate_retains_user_default_independent_of_first_agent_override(api, body, factory_home):
    opening = {"prefill": {"harness": "claude_code", "launch_mode": "own_login", "mode": "manual",
                           "model": "sonnet", "effort": "low", "ultracode": False}, "prefill_source": "user_default"}
    async with api as client:
        path = start_box.FACTORY_WORK_ITEMS_PATH
        first = await client.post(path, headers=start_box.START, json={**body, "opening": opening, "work_kind": "general"})
        assert first.status_code == 201, first.text
        receipt = first.json()
        launched = await start_box.check(client, session_id=str(uuid4()), ask_id=receipt["proposal_ask_id"])
        assert launched.status_code == 200, launched.text
        gate = await client.post(f"{path}/{receipt['id']}/gate", headers=start_box.START)
        assert gate.status_code == 201, gate.text
        with read_transaction(db_uri=factory_home.db_uri) as db:
            row = db.get(AskRow, gate.json()["gate_ask_id"])
            assert row.start_opening == opening
            assert (row.proposal["model"], row.proposal["effort"]) == ("sonnet", "low")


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
    await call(scope, client, token, "Start to Build", True, summary="Read the request", next="build")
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
    item, scope, name, _, _ = running(caller, factory_work_item_project)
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


async def test_sign_off_retries_return_the_human_decision_without_reopening(caller, factory_work_item_project, api):
    item, scope, _, token, client = running(caller, factory_work_item_project, role="build")
    async with api as web:
        report = {"agent_step": "sign_off", "summary": "All checks passed"}
        receipt = await mcp.library_call(client, token, "step_done", **report)
        row, = asks(scope)
        answer = await web.post(f"/api/v1/factory/asks/{row.ask_id}/answer", headers=start_box.START,
                                json={"decision": "sign_off", "opened_seq": row.opened_seq})
        assert answer.status_code == 200
        assert await mcp.library_call(client, token, "step_done", **report) == receipt
        assert (await mcp.library_call(client, token, "work_item_get", work_item_id=item.id))["sign_off"]["decision"] == "sign_off"
        assert len(asks(scope)) == 1
        new = await mcp.library_call(client, token, "step_done", **{**report, "summary": "Changed the fix and reran the checks"})
        assert new != receipt and asks(scope)[-1].state == "open"
        assert await mcp.library_call(client, token, "step_done", **report) == receipt
        assert len(asks(scope)) == 2


@pytest.mark.parametrize(("project_model", "expected_model", "source"), [
    ("current-project-model", "current-project-model", "project_default"),
    (None, "personal-codex-model", "user_default"),
])
async def test_later_gate_resolves_changed_project_model_using_original_harness(
    api, body, factory_home, project_model, expected_model, source,
):
    from cowork.models.project import Project

    opening = {"prefill": {"harness": "codex_engine", "launch_mode": None, "mode": "manual",
                           "model": "old-project-model", "effort": None, "ultracode": False},
               "prefill_source": "project_default"}
    async with api as client:
        path = start_box.FACTORY_WORK_ITEMS_PATH
        first = await client.post(path, headers=start_box.START, json={**body, "opening": opening, "work_kind": "general"})
        assert first.status_code == 201
        receipt = first.json()
        assert (await start_box.check(client, session_id=str(uuid4()), ask_id=receipt["proposal_ask_id"])).status_code == 200
        personal = await client.put(f"{FACTORY_DEFAULT_PICKS_PATH}/codex", headers=start_box.START,
                                    json={"model": "personal-codex-model"})
        assert personal.status_code == 200, personal.text
        with write_transaction(db_uri=factory_home.db_uri) as db:
            db.get(Project, UUID(body["project_id"])).code_default_model = project_model
        gate = await client.post(f"{path}/{receipt['id']}/gate", headers=start_box.START)
        assert gate.status_code == 201
        with read_transaction(db_uri=factory_home.db_uri) as db:
            row = db.get(AskRow, gate.json()["gate_ask_id"])
            assert (row.proposal["harness"], row.proposal["model"]) == ("codex_engine", expected_model)
            assert row.start_opening["prefill_source"] == source


async def test_general_starter_submits_its_retained_draft_and_handoff(caller, factory_work_item_project, api):
    from tests.factory import test_mcp_questions as questions
    from tests.factory.test_starter_skills import prose

    _, scope, _, token, client = running(caller, factory_work_item_project, kind="general")
    shipped = prose("start-work")
    # The hand-off lives in the launch frame, which names no recommendation fields; nor does step_done's schema.
    assert "recommended_" not in shipped
    listed = (await mcp.rpc(client, token, "tools/list"))["result"]["tools"]
    schema = next(t for t in listed if t["name"] == "step_done")["inputSchema"]
    assert not any(field.startswith("recommended_") for field in schema["properties"])
    assert "call ask_user with the draft" in shipped
    for step in ("picks", "draft", "ticket_draft", "sign_off"):
        assert await mcp.library_call(client, token, "step_done", agent_step=step) == {"agent_step": step}
    async with api as web:
        task = asyncio.create_task(questions.call(client, token, arguments={"question": "Approve this project question?",
                                                                           "options": ["Approve", "Revise"]}))
        pending, = await questions.wait_for_open(scope)
        answer = await web.post(f"/api/v1/factory/asks/{pending.ask_id}/answer", headers=start_box.START,
                                json={"answers": [{"index": 0, "values": ["Approve"]}]})
        assert answer.status_code == 200, answer.text
        await task
    receipt = await mcp.library_call(client, token, "step_done", summary="Retained draft approved", next="answer")
    question, gate = asks(scope)
    assert question.state == "answered" and gate.ask_id == receipt["gate_ask_id"] and gate.proposal["flow_agent"] == "answer"
    assert await mcp.library_call(client, token, "step_done", agent_step="create_ticket") == "invalid_argument"

#: The refusal's words beside its pointer to the start-work skill, which only a harness that skill reaches gets.
SIGN_OFF_REFUSAL = (
    "invalid_argument: Start work's approval is not a step_done sign-off. Call ask_user with the draft and the choices "
    "Approve or Revise, and wait for the answer{skill}. step_done(agent_step=\"sign_off\") with no summary still "
    "reports the step."
)


@pytest.mark.parametrize(("harness", "skill"), [
    ("codex_engine", ", as the start-work skill's Your sign-off step says"),
    ("claude_code", ", as the start-work skill's Your sign-off step says"),
    # No Factory skill reaches a Codex tab, so its refusal names none.
    ("codex_tab", ""),
])
@pytest.mark.parametrize("kind", ("general", "docs"))
async def test_a_start_work_sign_off_is_refused_with_a_pointer_to_ask_user(
    caller, factory_work_item_project, api, kind, harness, skill,
):
    item, scope, _, token, client = running(caller, factory_work_item_project, kind=kind, harness=harness)
    refused = await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="Draft: run npm test once")
    assert refused == SIGN_OFF_REFUSAL.format(skill=skill)
    assert asks(scope) == []
    # The progress report the hint points to still works, and the window's route keeps its bare code.
    assert await mcp.library_call(client, token, "step_done", agent_step="sign_off") == {"agent_step": "sign_off"}
    async with api as web:
        response = await web.post(f"/api/v1/factory/work-items/{item.id}/gate", headers=start_box.START,
                                  json={"kind": "sign_off"})
    assert (response.status_code, response.json()["detail"]) == (422, "invalid_argument")
    assert asks(scope) == []


async def test_only_a_late_summary_requests_a_full_snapshot_refresh(caller, factory_work_item_project, api, monkeypatch):
    from cowork.factory.notifier import notifier_for

    item, scope, _, token, client = running(caller, factory_work_item_project)
    notifications = []
    notifier = notifier_for(db_uri=scope.db_uri)
    monkeypatch.setattr(notifier, "publish", lambda: notifications.append("event"))
    monkeypatch.setattr(notifier, "publish_state_change", lambda: notifications.append("refresh"))
    for _ in range(2):
        assert await mcp.library_call(client, token, "step_done", agent_step="draft") == {"agent_step": "draft"}
    assert notifications == ["event"]
    async with api as web:
        gate = await web.post(f"/api/v1/factory/work-items/{item.id}/gate", headers=start_box.START)
        assert gate.status_code == 201
    for _ in range(2):
        assert await mcp.library_call(client, token, "step_done", summary="The draft is ready", next="build") == gate.json()
    assert notifications == ["event", "event", "refresh"]


async def test_start_rejects_unlaunchable_lines_before_recording_the_go(caller, factory_work_item_project, api):
    _, scope, _, token, client = running(caller, factory_work_item_project, kind="general")
    await mcp.library_call(client, token, "step_done", summary="Approved", next="answer")
    gate, = asks(scope)
    path = f"/api/v1/factory/asks/{gate.ask_id}/answer"
    async with api as web:
        payload = {"decision": "start", "opened_seq": gate.opened_seq, "pick": start_box.PICK}
        codex = {**start_box.PICK, "harness": "codex_engine"}
        for line, pick in (("\ufeffhelp ", start_box.PICK), ("--ignore-persisted-trust", start_box.PICK), ("x" * 200_001, codex)):
            rejected = await web.post(path, headers=start_box.START, json={**payload, "pick": pick, "start_line": line})
            assert rejected.status_code == 422
            assert asks(scope)[0].go_recorded_at is None
        accepted = await web.post(path, headers=start_box.START, json={**payload, "pick": codex, "start_line": "help"})
        assert accepted.status_code == 200, accepted.text
        assert asks(scope)[0].go_start_line == "help"
        from cowork.factory.ask_broker import reopen_launch_ask
        with write_transaction(db_uri=scope.db_uri) as db:
            reopen_launch_ask(session=db, row=db.get(AskRow, gate.ask_id), reason="spawn_failed")
        reopened, = asks(scope)
        assert reopened.proposal["start_line"] == "help"
        retry = {**payload, "opened_seq": reopened.opened_seq}
        assert (await web.post(path, headers=start_box.START, json=retry)).status_code == 422
        assert asks(scope)[0].state == "open"
        assert (await web.post(path, headers=start_box.START, json={**retry, "start_line": "Answer the question."})).status_code == 200
