"""A Codex · MindsHub writer saves its plan, asks for the go, and builds once it has it.

Build, Debug and Review start in Code's plan task mode, which keeps a Codex task's sandbox read-only and its
approval "never". Each opens its Plan ask with step_done on its plan step, split or not. The go on that ask sends
Code's mode turn to build, now, when the agent's running turn ends, or when the desktop pushes its MindsHub key after
a restart. Until that send claims the go, a mode turn to build, such as the Chat's, is refused. Each go starts one
build turn, so a writer the person moves to plan after it keeps that mode. A plan revised after the go moves the task back to plan
until the revised plan has its own go, whenever the person gives it: at the end of the revising turn, or when the
task's next turn starts.
"""

import asyncio
import logging
import threading
from contextlib import nullcontext
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import NamedTuple, get_args
from uuid import UUID, uuid4

import pytest
from sqlmodel import col, delete

from cowork.coding import service as coding_service
from cowork.coding import turns as coding_turns
from cowork.coding.contracts import ModeTurnRequest, PermissionMode, SessionStatus, SessionUpdateRequest
from cowork.coding.control_errors import StateConflict
from cowork.coding.contracts import SessionCreateRequest
from cowork.coding.redaction import MAX_SANITIZED_STRING_CHARS
from cowork.common import paths
from cowork.common.settings import runtime_credential
from cowork.db import session as db_session
from cowork.db.scoped import LOCAL_SCOPE
from cowork.factory import ask_routes, engine_events, engine_plan_go
from cowork.factory.ask_broker import record_opening_in_transaction
from cowork.factory.ask_records import Ask, Handoff
from cowork.factory.contract import GO_CHECK_PATH, SESSION_END_PATH, STOP_NOW_PATH
from cowork.factory.engine_mcp import engine_scope
from cowork.factory.event_stream import events_after
from cowork.factory.engine_plan_go import (
    build_line, build_turn_allowed, owed_before_build, plan_builds_in, plan_holds_build, send_build_turn, send_due_build_turns,
    writers_with_plans,
)
from cowork.factory.handoff_answers import answer_gate
from cowork.factory.handoffs import PLAN_STEPS, WRITER_PLANS, HandoffError, StepDoneInput, step_done
from cowork.factory.models import AskRow
from cowork.factory.send_record_contracts import SKILL_STEP_LINE
from cowork.factory.session_launches import last_launch_state_in_transaction
from cowork.factory.snapshot import read_factory_state
from cowork.factory.stage_steps import StageStep
from cowork.factory.work_item_contracts import DETACHED_AGENTS, WRITERS, FlowAgent, WorkItemCreate, short_work_item_id
from cowork.factory.work_items import create_work_item, get_work_item, start_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.models.project import Project
from cowork.services.skills import BUILTIN_SKILLS_DIR, SkillService
from tests.factory import test_engine_launch
from tests.factory import test_factory_mcp as mcp
from tests.factory.engine_plan_steps import APPROVE, PLAN, approve_plan, open_plan, until, wait_for_build
from tests.factory.test_engine_launch import _go, _prepare, _start
from tests.factory.test_handoff_answers import _answer, _branch_start, _gate, _only_card, _start_item
from tests.factory.test_handoff_engine_roles import (
    BRANCH, ENGINE, _parser_repository, _project_mode, prepare, start_engine,
)
from tests.factory.test_handoffs import asks
from tests.factory.test_launch_go import DESKTOP, WINDOW
from tests.factory.test_start_box import START
from tests.support.coding.service_fakes import (
    CREDS, FakeEngine, FakeSession, repository, service_with, wait_for_status,
)

api = test_engine_launch.api
body = test_engine_launch.body
local_engine = test_engine_launch.local_engine
local_engine_with_desktop_key = test_engine_launch.local_engine_with_desktop_key
caller = mcp.caller
#: The step each writer reports once it builds.
BUILD_STEPS = {"build": "code", "debug": "fix", "review": "push_fixes"}
PARTS = [{"label": "a", "behavior": "Test retry", "low_hours": 1, "high_hours": 2, "repository_ids": []}]


def _warnings(caplog) -> list[str]:
    """The warnings a failed attempt at a build turn, or at the sweep a credential push runs, logs."""
    return [record.getMessage() for record in caplog.records
            if record.name in {"cowork.factory.engine_plan_go", "cowork.api.v1.endpoints.runtime_credential"}
            and record.levelno >= logging.WARNING]


def _agent_step(*, db_uri: str, owner_user_id: str, work_item_id: str) -> str | None:
    """The step the work item's step strip shows."""
    return get_work_item(db_uri=db_uri, owner_user_id=owner_user_id, work_item_id=work_item_id).agent_step


def _agent(caller, project, *, role, harness, kind="feature"):
    """An agent in ``role`` on a new work item, holding its own MCP token."""
    original, _, client = caller
    item = create_work_item(db_uri=original.db_uri, owner_user_id=original.user_id, project_id=project,
                            item=WorkItemCreate(title="Retry the sync job", work_kind=kind))
    name = f"{role}-{short_work_item_id(item.id)}"
    scope = replace(original, project_id=project, work_item_id=item.id, flow_agent=role, harness=harness)
    token = mcp.agent_token(scope, name)
    start_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item.id,
                    session_id=name, flow_step=role, launch_id=name, start_line="Read the work item")
    return item, scope, name, token, client


@pytest.mark.parametrize(("role", "kind"), [("build", "feature"), ("debug", "debug"), ("review", "feature")])
async def test_a_hosted_codex_writer_can_submit_and_approve_an_unsplit_plan(
    caller, factory_work_item_project, api, monkeypatch, role, kind,
):
    """No go reaches a Codex tab, so the approval sends no build turn. The restore that takes the write setting from
    the go, with a registered tab for each writer, is in ``test_codex_tab_handoffs.py``."""
    sent = []
    monkeypatch.setattr(ask_routes, "reconcile_writer_now", lambda **call: sent.append(call))
    _, scope, _, token, client = _agent(caller, factory_work_item_project, role=role, harness="codex_tab", kind=kind)
    receipt = await mcp.library_call(client, token, "step_done", agent_step=PLAN_STEPS[role], summary=PLAN)
    plan, = asks(scope)
    assert (plan.ask_id, plan.harness, plan.plan, plan.parts) == (receipt["gate_ask_id"], "codex_tab", PLAN, [])
    async with api as web:
        response = await approve_plan(web, plan)
        assert response.status_code == 200, response.text
    assert sent == []


async def test_a_codex_tab_writer_is_told_to_read_its_plans_go_with_work_item_get(
    caller, factory_work_item_project, api,
):
    """A Codex tab start line carries no frame, so step_done's description is the writer's only word on the go. It
    tells the writer to read the decision under plan_review with work_item_get, which shows it, and keeps the
    engine's own words for Code."""
    item, scope, _, token, client = _agent(caller, factory_work_item_project, role="build", harness="codex_tab")
    tools = {tool["name"]: tool for tool in (await mcp.rpc(client, token, "tools/list"))["result"]["tools"]}
    description = tools["step_done"]["description"]
    assert ("In a Codex tab in the person's terminal, the person answers the plan in Cowork's Inbox, and Cowork types "
            "a line into your tab that tells you to go on or to keep planning, so read plan_review with work_item_get "
            "before you build: the decision approve_review_edits is the approval, and send_back carries the person's "
            "note, which your revised plan follows before you report it again with the same agent_step.") in description
    assert "In Code, the approval starts your build turn, and Code refuses a move to build until then." in description

    async def plan_review() -> dict:
        return (await mcp.library_call(client, token, "work_item_get", work_item_id=item.id))["plan_review"]

    receipt = await mcp.library_call(client, token, "step_done", agent_step="plan", summary=PLAN)
    assert (await plan_review())["state"] == "open"
    plan, = asks(scope)
    async with api as web:
        assert (await approve_plan(web, plan)).status_code == 200
    decided = await plan_review()
    assert (decided["gate_ask_id"], decided["state"], decided["decision"]) == (receipt["gate_ask_id"], "answered", APPROVE)


@pytest.mark.parametrize(("role", "kind"), [("build", "feature"), ("debug", "debug"), ("review", "feature")])
async def test_a_codex_writer_opens_a_plan_ask_for_an_unsplit_plan(
    caller, factory_work_item_project, api, monkeypatch, role, kind,
):
    sent = []
    monkeypatch.setattr(ask_routes, "reconcile_writer_now", lambda **call: sent.append(call))
    item, scope, session_id, token, client = _agent(caller, factory_work_item_project, role=role, harness="codex_engine",
                                                    kind=kind)

    def strip():
        return _agent_step(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item.id)

    async def report(summary):
        return await mcp.library_call(client, token, "step_done", agent_step=PLAN_STEPS[role], summary=summary)

    receipt = await report(PLAN)
    # The report moves the agent's step strip to its plan step, as a bare step report would.
    assert strip() == PLAN_STEPS[role]
    plan, = asks(scope)
    assert plan.ask_id == receipt["gate_ask_id"]
    assert (plan.kind, plan.state, plan.source, plan.harness, plan.plan, plan.parts) == (
        "plan_review", "open", "sidecar", "codex_engine", PLAN, [])
    assert (plan.handoff["kind"], plan.handoff["flow_agent"]) == ("plan", role)
    # A repeat keeps the opening, and a revised plan replaces it.
    assert await report(PLAN) == receipt
    revised = await report(PLAN + " and its test")
    old, new = asks(scope)
    assert (old.state, new.ask_id, new.state) == ("withdrawn", revised["gate_ask_id"], "open")
    async with api as web:
        assert (await approve_plan(web, old)).status_code == 409
        assert sent == []
        # The credential push's sweep reconciles the writer before its go too, which only holds its plan.
        assert writers_with_plans(db_uri=scope.db_uri) == [session_id]
        assert build_turn_allowed(db_uri=scope.db_uri, session_id=session_id) is False
        approved = await approve_plan(web, new)
        assert approved.status_code == 200, approved.text
    assert sent == [{"db_uri": scope.db_uri, "session_id": session_id}]
    # A move to build waits until Cowork's own send claims the go, which it does before its mode turn.
    assert build_turn_allowed(db_uri=scope.db_uri, session_id=session_id) is False
    assert engine_plan_go._claim_go(db_uri=scope.db_uri, session_id=session_id) is not None
    assert build_turn_allowed(db_uri=scope.db_uri, session_id=session_id) is True
    # The approved plan, reported again once the agent builds, names the same ask and leaves the strip.
    await mcp.library_call(client, token, "step_done", agent_step=BUILD_STEPS[role])
    assert await report(PLAN + " and its test") == revised
    assert strip() == BUILD_STEPS[role]


async def test_only_a_codex_writers_plan_report_opens_an_unsplit_plan_ask(caller, factory_work_item_project):
    _, claude, _, claude_token, client = _agent(caller, factory_work_item_project, role="build", harness="claude_code")
    # Claude Code asks for an unsplit plan's go through ExitPlanMode.
    assert await mcp.library_call(client, claude_token, "step_done", agent_step="plan", summary=PLAN) == "invalid_argument"
    _, codex, _, codex_token, _ = _agent(caller, factory_work_item_project, role="build", harness="codex_engine")
    assert await mcp.library_call(client, codex_token, "step_done", agent_step="code", summary=PLAN) == "invalid_argument"
    refusal = await mcp.library_call(client, codex_token, "step_done", agent_step="plan", summary=PLAN, next="review")
    assert refusal.partition(": ")[0] == "invalid_argument"
    _, start, _, start_token, _ = _agent(caller, factory_work_item_project, role="start_work", harness="codex_engine")
    assert await mcp.library_call(client, start_token, "step_done", agent_step="draft", summary=PLAN) == "invalid_argument"
    assert asks(claude) == asks(codex) == asks(start) == []


async def test_a_codex_plan_report_with_an_explicit_null_next_opens_its_plan_ask(caller, factory_work_item_project):
    """step_done's description has the model send next: null after the last agent, and Review is the last."""
    _, scope, _, token, client = _agent(caller, factory_work_item_project, role="review", harness="codex_engine")
    receipt = await mcp.library_call(client, token, "step_done", agent_step="fix_plan", summary=PLAN, next=None)
    plan, = asks(scope)
    assert (plan.ask_id, plan.kind, plan.state) == (receipt["gate_ask_id"], "plan_review", "open")


@pytest.mark.parametrize("summary", [
    "Keep the refresh token: x in the store", "Set password=x in the store",
    "r" * (MAX_SANITIZED_STRING_CHARS + 1),
], ids=["name_colon_value", "name_equals_value", "over_the_string_limit"])
async def test_a_codex_plan_the_inbox_cannot_show_in_full_opens_no_ask(caller, factory_work_item_project, summary):
    """The broker redacts credential-shaped text and cuts a string at MAX_SANITIZED_STRING_CHARS, so the Plan ask would
    show another plan than the agent's. The agent gets its own refusal, which it can answer by rephrasing."""
    item, scope, _, token, client = _agent(caller, factory_work_item_project, role="build", harness="codex_engine")
    before = _agent_step(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item.id)
    assert await mcp.library_call(client, token, "step_done", agent_step="plan",
                                  summary=summary) == "plan_not_shown_in_full"
    assert asks(scope) == []
    assert _agent_step(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item.id) == before


async def test_a_claude_code_split_plan_leaves_the_step_strip(caller, factory_work_item_project):
    """A Claude Code Build's split plan opens its Plan ask as before this change, and moves no step strip."""
    item, scope, _, token, client = _agent(caller, factory_work_item_project, role="build", harness="claude_code")
    before = _agent_step(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item.id)
    receipt = await mcp.library_call(client, token, "step_done", agent_step="plan", summary="Two changes",
                                     parts=PARTS, next="build")
    plan, = asks(scope)
    assert (plan.ask_id, plan.state) == (receipt["gate_ask_id"], "open")
    assert _agent_step(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item.id) == before != "plan"


async def test_approve_plan_takes_only_the_plan_asks_the_sidecar_opens(caller, factory_work_item_project, api, monkeypatch):
    sent = []
    monkeypatch.setattr(ask_routes, "reconcile_writer_now", lambda **call: sent.append(call))

    def unsplit_plan(*, role, harness):
        item, scope, session_id, _, _ = _agent(caller, factory_work_item_project, role=role, harness=harness)
        with write_transaction(db_uri=scope.db_uri) as db:
            record_opening_in_transaction(db=db, user_id=scope.user_id, project_id=scope.project_id, source="sidecar",
                                          ask=Ask(ask_id=str(uuid4()), kind="plan_review", work_item_id=item.id,
                                                  session_id=session_id, harness=harness, summary=PLAN, plan=PLAN,
                                                  handoff=Handoff(kind="plan", flow_agent=role, report_written=False),
                                                  answerable_in=["inbox"]))
        plan, = asks(scope)
        return plan

    split_item, split, _, split_token, client = _agent(caller, factory_work_item_project, role="build",
                                                       harness="claude_code")
    await mcp.library_call(client, split_token, "step_done", summary="Two changes", parts=PARTS, next="build")
    split_plan, = asks(split)
    async with api as web:
        assert (await approve_plan(web, unsplit_plan(role="build", harness="claude_code"))).status_code == 422
        assert (await approve_plan(web, unsplit_plan(role="start_work", harness="codex_engine"))).status_code == 422
        # A Claude Code Build's split plan still takes the answer, and sends no Code turn.
        assert (await approve_plan(web, split_plan)).status_code == 200
    assert sent == []


async def _writer(client, factory_home, service, body, *, role, branch=BRANCH):
    """Start a Codex · MindsHub writer in ``role`` from its hand-off, as desktop does, and wait out its plan turn."""
    item_id, _ = await _start_item(client, body, "debug" if role == "debug" else "feature")
    holder = session_id = None
    for agent in ("build", "review") if role == "review" else (role,):
        await _gate(client, item_id)
        card, = [ask for ask in read_factory_state(db_uri=factory_home.db_uri).open_asks
                 if ask.work_item_id == item_id and ask.kind == "next_agent"]
        assert card.proposal.flow_agent == agent
        approved = (await _branch_start(client, card, pick=ENGINE, name=branch) if agent in ("build", "debug")
                    else await _answer(client, card, "start", pick=ENGINE))
        assert approved.status_code == 200, approved.text
        session_id = str(uuid4())
        assert (await prepare(client, card, session_id, holder)).status_code == 200
        assert (await start_engine(client, card, session_id)).status_code == 200
        await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed, timeout=20)
        holder = session_id
    return session_id


def _ask_state(*, db_uri: str, ask_id: str) -> str:
    with read_transaction(db_uri=db_uri) as db:
        return db.get(AskRow, ask_id).state


def _go_used_at(*, db_uri: str, ask_id: str):
    """When a build turn's send claimed the Plan ask's go, or None while the go is due."""
    with read_transaction(db_uri=db_uri) as db:
        return db.get(AskRow, ask_id).go_used_at


def _record_go(*, db_uri, plan: AskRow) -> None:
    """Record the go as the answer route does, without the build turn it sends after its response."""
    answer_gate(db_uri=db_uri, owner=plan.user_id, ask_id=plan.ask_id, body={"decision": APPROVE,
                                                                               "opened_seq": plan.opened_seq})


def your_build(*, steps: str) -> None:
    """The user's own Build skill in Cowork's Skills library, which replaces the built-in and declares ``steps``."""
    folder = SkillService(LOCAL_SCOPE).root / "kickoff-ticket"
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text(
        '---\nname: kickoff-ticket\ndescription: My build.\nmetadata:\n'
        f'  cowork.builtin: "kickoff-ticket"\n  cowork.steps: "{steps}"\n---\nMy way to build.\n',
        encoding="utf-8",
    )


async def test_a_plans_go_names_the_stop_its_skill_puts_before_the_build_step(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources,
):
    """The go moves the task to build and its line names the stop, since Cowork refuses the build step's report until
    the person answers it. Their answer then starts the next turn in build, and a later go names the build step."""
    your_build(steps="design: Design (stop), code")
    service, engine = local_engine
    db_uri = factory_home.db_uri
    _parser_repository(tmp_path, add_work_item_project_resources)

    def ran(line: str):
        task = service.get_session(sid)
        return task if line in engine.prompts and task.status == SessionStatus.completed else None

    def report(step: str, **fields) -> dict:
        return step_done(session_id=sid, scope=scope, args=StepDoneInput(agent_step=step, **fields))

    def owed() -> StageStep | None:
        with read_transaction(db_uri=db_uri) as db:
            return owed_before_build(db=db, plan=db.get(AskRow, plan.ask_id), flow_agent="build")

    async with api as client:
        sid = await _writer(client, factory_home, service, body, role="build")
        scope = engine_scope(db_uri=db_uri, session=service.get_session(sid))
        plan = await asyncio.to_thread(open_plan, db_uri=db_uri, service=service, session_id=sid, flow_agent="build")
        stop = owed()
        assert stop == StageStep(id="design", label="Design", kind="stop")
        line = build_line("build", owed=stop)
        assert "Before Code, report design with step_done" in line and "Go on to" not in line
        sent = len(engine.prompts)
        assert (await approve_plan(client, plan)).status_code == 200
        assert (await asyncio.to_thread(until, lambda: ran(line))).task_mode == "build"
        assert engine.prompts[sent:] == [line]
        with pytest.raises(HandoffError, match="gate_open"):
            report("code")

        opened = report("design", summary="Read the design.")
        with read_transaction(db_uri=db_uri) as db:
            design = db.get(AskRow, opened["gate_ask_id"])
        assert (await _answer(client, design, "continue_step")).status_code == 200
        assert (await asyncio.to_thread(until, lambda: ran(SKILL_STEP_LINE))).task_mode == "build"
        assert report("code") == {"agent_step": "code"}
        assert owed() is None
    assert engine.prompts[sent:] == [line, SKILL_STEP_LINE]


async def test_a_personal_build_skill_cannot_turn_factory_sign_off_into_work(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources,
):
    from tests.factory.both_ways_sign_off import open_sign_off

    your_build(steps="lint: Lint, sign_off: Skip it (work)")
    service, engine = local_engine
    db_uri = factory_home.db_uri
    _parser_repository(tmp_path, add_work_item_project_resources)
    async with api as client:
        sid = await _writer(client, factory_home, service, body, role="build")
        task = service.get_session(sid)
        assert any(skill.name == "kickoff-ticket" and skill.origin == "personal" for skill in task.resolved_skills)
        scope = engine_scope(db_uri=db_uri, session=task)
        item = get_work_item(db_uri=db_uri, owner_user_id=scope.user_id, work_item_id=scope.work_item_id)
        assert (item.mode, item.flow_step, task.task_mode) == ("manual", "build", "plan")

        plan = await asyncio.to_thread(open_plan, db_uri=db_uri, service=service, session_id=sid, flow_agent="build")
        assert (plan.kind, plan.state) == ("plan_review", "open")
        assert (await approve_plan(client, plan)).status_code == 200
        await asyncio.to_thread(wait_for_build, service, engine, sid, "build")

        assert step_done(session_id=sid, scope=scope, args=StepDoneInput(agent_step="lint")) == {"agent_step": "lint"}
        sign_off = open_sign_off(db_uri=db_uri, project_id=scope.project_id, item_id=item.id, session_id=sid, flow_agent="build")
        assert (sign_off.kind, sign_off.state, sign_off.session_id, sign_off.handoff["kind"]) == (
            "sign_off", "open", plan.session_id, "sign_off",
        )
        assert (await _answer(client, sign_off, "continue_step")).status_code == 422
        assert _ask_state(db_uri=db_uri, ask_id=sign_off.ask_id) == "open"
        assert (await _answer(client, sign_off, "sign_off")).status_code == 200


@pytest.mark.parametrize("role", ["build", "debug", "review"])
async def test_a_codex_writer_builds_only_after_its_plan_go(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources, caplog, role,
):
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    caplog.set_level(logging.WARNING)
    async with api as client:
        session_id = await _writer(client, factory_home, service, body, role=role)
        planned = service.get_session(session_id)
        assert (planned.task_mode, engine.configs[-1].task_mode) == ("plan", "plan")
        # The Chat's Plan control sends a mode turn to build, which waits for the go.
        early = await client.post(f"/api/v1/coding/sessions/{session_id}/mode-turns", headers=WINDOW, json={
            "prompt": "Build it now", "task_mode": "build", "expected_event_count": planned.event_count,
        })
        assert early.status_code == 409, early.text
        assert "once its plan is approved" in early.text
        sent = len(engine.prompts)
        plan = await asyncio.to_thread(open_plan, db_uri=factory_home.db_uri, service=service, session_id=session_id,
                                       flow_agent=role)
        approved = await approve_plan(client, plan)
        assert approved.status_code == 200, approved.text
        built = await asyncio.to_thread(wait_for_build, service, engine, session_id, role)
    assert engine.prompts[sent:] == [build_line(role)]
    assert (engine.configs[-1].task_mode, engine.configs[-1].permission_mode) == ("build", planned.permission_mode)
    assert (built.task_mode, built.permission_mode) == ("build", planned.permission_mode)
    # Each turn that ended before the go found no go and tried nothing.
    assert _warnings(caplog) == []


def _pick_in_chat(service, session_id: str, mode: PermissionMode) -> None:
    """Pick a permission in the writer's Chat, as its permission picker does."""
    service.update_session_config(session_id, SessionUpdateRequest(permission_mode=mode))


def _permission_changes(*, factory_home, service, session_id: str) -> list[tuple[str, str]]:
    """The permission changes the writer's records follow, as (from, to)."""
    service.engine_events.drain(session_id=session_id)
    return [(event.data["from_permission_mode"], event.data["to_permission_mode"])
            for event in events_after(db_uri=factory_home.db_uri, after=0)
            if event.session_id == session_id and event.kind == "permission_mode.changed"]


@pytest.fixture
def desktop_store(local_engine, monkeypatch) -> None:
    """The desktop's Code store at the test service's own folder, where Auto reads the pick."""
    service, _ = local_engine
    monkeypatch.setattr(paths, "desktop_coding_root", lambda: service.store.root)


def _builds_in(*, factory_home, plan: AskRow) -> PermissionMode | None:
    """The mode Auto reads for the build that ``plan``'s approval starts. A test takes ``desktop_store`` for it."""
    with read_transaction(db_uri=factory_home.db_uri) as db:
        return plan_builds_in(session=db, ask=db.get(AskRow, plan.ask_id), flow_agent="build")


@pytest.mark.parametrize(("project_mode", "starts_in", "then", "builds_in"), [
    ("read_only", "read_only", None, "read_only"), ("supervised", "supervised", None, "supervised"),
    ("workspace", "supervised", None, "supervised"), ("full_access", "supervised", None, "supervised"),
    ("supervised", "supervised", "read_only", "read_only"),
])
async def test_the_plans_go_sets_the_permission_of_a_writer_whose_person_picked_none(
    api, body, local_engine, desktop_store, factory_home, tmp_path, add_work_item_project_resources, project_mode, starts_in, then,
    builds_in,
):
    """The launch's pick names no Project mode, as Fix my PR's from the Start box names none, so the launch and the go
    each read the Project's mode: Read only stays Read only, and any other mode builds in Ask for approval. The Chat
    shows that mode from the start. A Project the person changes ``then``, while the writer plans, sets the build's
    mode, and the build keeps no command the task was allowed for good."""
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    _project_mode(factory_home, body["project_id"], project_mode)
    async with api as client:
        session_id = await _writer(client, factory_home, service, body, role="build")
        assert service.get_session(session_id).permission_mode == starts_in
        if then:
            _project_mode(factory_home, body["project_id"], then)
        service.store.update_session(session_id, lambda task: setattr(task, "command_approval_grants", ["git push"]))
        plan = await asyncio.to_thread(open_plan, db_uri=factory_home.db_uri, service=service, session_id=session_id,
                                       flow_agent="build")
        assert _builds_in(factory_home=factory_home, plan=plan) == builds_in
        assert (await approve_plan(client, plan)).status_code == 200
        built = await asyncio.to_thread(wait_for_build, service, engine, session_id, "build")
    opened = engine.configs[-1]
    assert (opened.task_mode, opened.permission_mode, opened.network_access) == ("build", builds_in, False)
    assert (built.permission_mode, built.next_permission_mode, built.command_approval_grants) == (builds_in, None, [])
    changes = await asyncio.to_thread(_permission_changes, factory_home=factory_home, service=service,
                                      session_id=session_id)
    assert changes == ([] if starts_in == builds_in else [(starts_in, builds_in)])


@pytest.mark.parametrize(("project_mode", "starts_in", "picked", "network"), [
    ("supervised", "supervised", PermissionMode.full_access, True),
    ("supervised", "supervised", PermissionMode.workspace, False),
    ("full_access", "supervised", PermissionMode.read_only, False),
    ("read_only", "read_only", PermissionMode.supervised, False),
    ("read_only", "read_only", PermissionMode.full_access, True),
])
async def test_the_plans_go_keeps_the_permission_picked_in_chat(
    api, body, local_engine, desktop_store, factory_home, tmp_path, add_work_item_project_resources, project_mode, starts_in, picked,
    network,
):
    """The person can pick a permission at any time, and the build runs in it, on a Read only Project too. The plan
    stays read-only with its network off after the pick, and only Full access turns the build's network on."""
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    _project_mode(factory_home, body["project_id"], project_mode)
    async with api as client:
        session_id = await _writer(client, factory_home, service, body, role="build")
        await asyncio.to_thread(_pick_in_chat, service, session_id, picked)
        await asyncio.to_thread(service.submit_turn, session_id, "Name the tests too", CREDS)
        await asyncio.to_thread(until, lambda: len(engine.prompts) > 1)
        await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed, timeout=20)
        planned = engine.configs[-1]
        assert (planned.task_mode, planned.permission_mode, planned.network_access) == ("plan", picked, False)
        await asyncio.to_thread(service.submit_turn, session_id, "/status", CREDS)
        await asyncio.to_thread(until, lambda: "Network: off" in service.events(session_id).items[-1].text)
        plan = await asyncio.to_thread(open_plan, db_uri=factory_home.db_uri, service=service, session_id=session_id,
                                       flow_agent="build")
        assert _builds_in(factory_home=factory_home, plan=plan) == picked
        assert (await approve_plan(client, plan)).status_code == 200
        built = await asyncio.to_thread(wait_for_build, service, engine, session_id, "build")
    opened = engine.configs[-1]
    assert (opened.task_mode, opened.permission_mode, opened.network_access) == ("build", picked, network)
    assert (built.permission_mode, built.next_permission_mode) == (picked, None)
    changes = await asyncio.to_thread(_permission_changes, factory_home=factory_home, service=service,
                                      session_id=session_id)
    assert changes == [(starts_in, picked)]


async def test_leaving_full_access_turns_a_writers_network_off(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources,
):
    """A task keeps ``network_access`` from its time in Full access, as one an older build stored does, and its
    sandbox gets no network from it."""
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    async with api as client:
        session_id = await _writer(client, factory_home, service, body, role="build")
        await asyncio.to_thread(_pick_in_chat, service, session_id, PermissionMode.full_access)
        plan = await asyncio.to_thread(open_plan, db_uri=factory_home.db_uri, service=service, session_id=session_id,
                                       flow_agent="build")
        assert (await approve_plan(client, plan)).status_code == 200
        await asyncio.to_thread(wait_for_build, service, engine, session_id, "build")
        assert engine.configs[-1].network_access is True
        await asyncio.to_thread(_pick_in_chat, service, session_id, PermissionMode.supervised)
        sent = len(engine.prompts)
        await asyncio.to_thread(service.submit_turn, session_id, "Rename the flag", CREDS)
        await asyncio.to_thread(until, lambda: len(engine.prompts) > sent)
        await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed, timeout=20)
    asked = engine.configs[-1]
    assert (asked.task_mode, asked.permission_mode, asked.network_access) == ("build", "supervised", False)


async def test_the_plans_go_keeps_a_permission_picked_while_the_plan_turn_runs(
    api, body, local_engine, desktop_store, factory_home, tmp_path, add_work_item_project_resources,
):
    """A pick made during a turn starts with the next turn. The go given in that same turn builds in it, and Auto
    reads it before the turn ends."""
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    async with api as client:
        session_id, plan = await _running_plan_turn(client, factory_home, service, engine, body)
        await asyncio.to_thread(_pick_in_chat, service, session_id, PermissionMode.workspace)
        waiting = service.get_session(session_id)
        assert (waiting.permission_mode, waiting.next_permission_mode) == ("supervised", "workspace")
        assert _builds_in(factory_home=factory_home, plan=plan) == PermissionMode.workspace
        assert (await approve_plan(client, plan)).status_code == 200
        engine.release_events.set()
        built = await asyncio.to_thread(wait_for_build, service, engine, session_id, "build")
    assert (engine.configs[-1].task_mode, engine.configs[-1].permission_mode) == ("build", "workspace")
    assert (built.permission_mode, built.next_permission_mode) == ("workspace", None)
    changes = await asyncio.to_thread(_permission_changes, factory_home=factory_home, service=service,
                                      session_id=session_id)
    assert changes == [("supervised", "workspace")]


async def test_a_permission_picked_as_the_plan_turn_ends_keeps_the_build_and_the_pick(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources, monkeypatch, caplog,
):
    """The person approves the plan while its turn runs, and picks a permission after that turn's end read the task to
    send the build. Code refuses that send, since the task changed, and the second try builds in the pick."""
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    caplog.set_level(logging.WARNING)
    submit, tries = service.submit_mode_turn, []

    def picked_first(session_id, *args, **fields):
        tries.append(session_id)
        if len(tries) == 1:
            _pick_in_chat(service, session_id, PermissionMode.workspace)
        return submit(session_id, *args, **fields)

    async with api as client:
        session_id, plan = await _running_plan_turn(client, factory_home, service, engine, body)
        assert (await approve_plan(client, plan)).status_code == 200
        monkeypatch.setattr(service, "submit_mode_turn", picked_first)
        engine.release_events.set()
        await asyncio.to_thread(wait_for_build, service, engine, session_id, "build")
    assert (len(tries), engine.prompts.count(build_line("build"))) == (2, 1)
    assert (engine.configs[-1].task_mode, engine.configs[-1].permission_mode) == ("build", "workspace")
    assert _warnings(caplog) == []


async def test_a_revised_plans_go_keeps_the_permission_picked_before_the_first_build(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources,
):
    """One pick, made while the writer first plans, holds for the first build and for the build of a revised plan."""
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    async with api as client:
        session_id = await _writer(client, factory_home, service, body, role="build")
        await asyncio.to_thread(_pick_in_chat, service, session_id, PermissionMode.workspace)
        for count, summary in ((1, PLAN), (2, PLAN + " with two retries")):
            plan = await asyncio.to_thread(open_plan, db_uri=factory_home.db_uri, service=service,
                                           session_id=session_id, flow_agent="build", summary=summary)
            assert (await approve_plan(client, plan)).status_code == 200
            await asyncio.to_thread(_build_lines_sent, service, engine, session_id, count)
            assert (engine.configs[-1].task_mode, engine.configs[-1].permission_mode) == ("build", "workspace")


async def test_a_revised_plans_go_keeps_the_permission_picked_during_the_revision(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources,
):
    """The person picks Full access while the writer revises its plan. The records follow the pick when the build that
    takes it starts, and a go on the revised plan keeps it."""
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    async with api as client:
        session_id, revised = await _revising_turn(client, factory_home, service, engine, body)
        await asyncio.to_thread(_pick_in_chat, service, session_id, PermissionMode.full_access)
        engine.release_events.set()
        await asyncio.to_thread(until, lambda: service.get_session(session_id).task_mode == "plan")
        assert (await approve_plan(client, revised)).status_code == 200
        await asyncio.to_thread(_build_lines_sent, service, engine, session_id, 2)
    opened = engine.configs[-1]
    assert (opened.task_mode, opened.permission_mode, opened.network_access) == ("build", "full_access", True)
    changes = await asyncio.to_thread(_permission_changes, factory_home=factory_home, service=service,
                                      session_id=session_id)
    assert changes == [("supervised", "full_access")]


async def test_a_permission_picked_during_a_turn_reaches_the_records_as_the_next_turn_starts(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources,
):
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    async with api as client:
        session_id, _ = await _running_plan_turn(client, factory_home, service, engine, body)
        await asyncio.to_thread(_pick_in_chat, service, session_id, PermissionMode.workspace)
        changes = await asyncio.to_thread(_permission_changes, factory_home=factory_home, service=service,
                                          session_id=session_id)
        assert changes == []
        engine.release_events.set()
        await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed, timeout=20)
        await asyncio.to_thread(service.submit_turn, session_id, "Name the tests too", CREDS)
        await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed, timeout=20)
    changes = await asyncio.to_thread(_permission_changes, factory_home=factory_home, service=service,
                                      session_id=session_id)
    assert changes == [("supervised", "workspace")]
    row, = [row for row in read_factory_state(db_uri=factory_home.db_uri).sessions if row.session_id == session_id]
    assert row.permission_mode == "workspace"


async def test_a_build_turn_that_fails_to_start_restores_what_the_task_held(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources, monkeypatch,
):
    """The go stays due after a failed start, and the task keeps its plan and each setting it held, in its own
    metadata and in its records."""
    service, _ = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    async with api as client:
        session_id = await _writer(client, factory_home, service, body, role="build")
    held = {"permission_mode": PermissionMode.supervised, "next_permission_mode": PermissionMode.full_access,
            "permission_picked": True, "command_approval_grants": ["git push"]}

    def hold(task) -> None:
        for name, value in held.items():
            setattr(task, name, value)

    service.store.update_session(session_id, hold)
    plan = await asyncio.to_thread(open_plan, db_uri=factory_home.db_uri, service=service, session_id=session_id,
                                   flow_agent="build")
    await asyncio.to_thread(_record_go, db_uri=factory_home.db_uri, plan=plan)
    submitted = []

    def fail(*_args, **_fields):
        submitted.append(service.get_session(session_id))
        raise RuntimeError("cannot start")

    monkeypatch.setattr(service, "_submit_turn", fail)
    with pytest.raises(RuntimeError, match="cannot start"):
        await asyncio.to_thread(send_build_turn, db_uri=factory_home.db_uri, session_id=session_id, service=service,
                                credentials=CREDS)
    during, = submitted
    assert (during.task_mode, during.permission_mode, during.next_permission_mode, during.command_approval_grants) == (
        "build", "full_access", None, [],
    )
    restored = await asyncio.to_thread(service.get_session, session_id)
    assert restored.task_mode == "plan"
    assert {name: getattr(restored, name) for name in held} == held
    assert _go_used_at(db_uri=factory_home.db_uri, ask_id=plan.ask_id) is None
    changes = await asyncio.to_thread(_permission_changes, factory_home=factory_home, service=service,
                                      session_id=session_id)
    assert changes == [("supervised", "full_access"), ("full_access", "supervised")]


async def test_a_go_on_a_project_that_is_gone_starts_no_build_turn(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources,
):
    """With no Project there is no mode to build in, so the writer stays in plan and its go stays due."""
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    async with api as client:
        session_id = await _writer(client, factory_home, service, body, role="build")
    plan = await asyncio.to_thread(open_plan, db_uri=factory_home.db_uri, service=service, session_id=session_id,
                                   flow_agent="build")
    await asyncio.to_thread(_record_go, db_uri=factory_home.db_uri, plan=plan)
    with write_transaction(db_uri=factory_home.db_uri) as db:
        db.exec(delete(Project).where(col(Project.id) == UUID(body["project_id"])))
    sent = len(engine.prompts)
    assert await asyncio.to_thread(send_build_turn, db_uri=factory_home.db_uri, session_id=session_id,
                                   service=service, credentials=CREDS) is False
    assert (service.get_session(session_id).task_mode, engine.prompts[sent:]) == ("plan", [])
    assert _go_used_at(db_uri=factory_home.db_uri, ask_id=plan.ask_id) is None


def _plan_turn_ending(service, session_id: str) -> str:
    """How the task's first turn, its plan turn, ended, as Code records it for the Factory."""
    endings = [event.data["factory_terminal_status"] for event in service.events(session_id).items
               if "factory_terminal_status" in event.data]
    return endings[0]


def _sent_build_line(service, engine, session_id: str, flow_agent: str):
    """The task once its build line went out and the turn that carried it ended, however it ended."""
    def built():
        task = service.get_session(session_id)
        return task if (task.task_mode == "build" and build_line(flow_agent) in engine.prompts
                        and task.status not in {SessionStatus.running, SessionStatus.awaiting_approval}) else None

    return until(built)


def _build_lines_sent(service, engine, session_id: str, count: int):
    """The task once ``count`` build lines went out and the last turn ended."""
    def built():
        task = service.get_session(session_id)
        return task if (engine.prompts.count(build_line("build")) == count
                        and task.status == SessionStatus.completed) else None

    return until(built)


class RunningPlan(NamedTuple):
    """A Codex Build whose turn still runs after it opened its newest Plan ask."""

    session_id: str
    plan: AskRow


async def _running_plan_turn(client, factory_home, service, engine, body) -> RunningPlan:
    """Start a Codex Build whose first turn, its plan turn, opens its Plan ask and keeps running until the test
    releases the engine."""
    item_id, _ = await _start_item(client, body, "feature")
    await _gate(client, item_id)
    card = _only_card(factory_home)
    assert (await _branch_start(client, card, pick=ENGINE, name=BRANCH)).status_code == 200
    engine.block_until_release, engine.release_timeout = True, 30
    engine.release_events.clear()
    engine.started.clear()
    session_id = str(uuid4())
    assert (await prepare(client, card, session_id)).status_code == 200
    assert (await start_engine(client, card, session_id)).status_code == 200
    assert await asyncio.to_thread(engine.started.wait, 20)
    plan = await asyncio.to_thread(open_plan, db_uri=factory_home.db_uri, service=service, session_id=session_id,
                                   flow_agent="build")
    return RunningPlan(session_id=session_id, plan=plan)


async def _revising_turn(client, factory_home, service, engine, body) -> RunningPlan:
    """Start a Codex Build that builds after its plan's go, then revises its plan in a turn that keeps running until
    the test releases the engine: the person asks for a change in the Chat, and the agent opens a new Plan ask."""
    session_id = await _writer(client, factory_home, service, body, role="build")
    plan = await asyncio.to_thread(open_plan, db_uri=factory_home.db_uri, service=service, session_id=session_id,
                                   flow_agent="build")
    assert (await approve_plan(client, plan)).status_code == 200
    await asyncio.to_thread(wait_for_build, service, engine, session_id, "build")
    engine.block_until_release, engine.release_timeout = True, 30
    engine.release_events.clear()
    engine.started.clear()
    await asyncio.to_thread(service.submit_turn, session_id, "Retry twice, not once", CREDS)
    assert await asyncio.to_thread(engine.started.wait, 20)
    scope = engine_scope(db_uri=factory_home.db_uri, session=service.get_session(session_id))
    step_done(session_id=session_id, scope=scope, args=StepDoneInput(agent_step="code"))
    revised = await asyncio.to_thread(open_plan, db_uri=factory_home.db_uri, service=service,
                                      session_id=session_id, flow_agent="build", summary=PLAN + " with two retries")
    assert revised.ask_id != plan.ask_id
    return RunningPlan(session_id=session_id, plan=revised)


async def _stop(client, service, session_id: str) -> None:
    """The desktop's Stop for a Codex agent: Code's cancel route with the engine turn it shows."""
    running = await asyncio.to_thread(until, lambda: (turn := service._running.get(session_id)) and turn.turn_id and turn)
    stopped = await client.post(f"/api/v1/coding/sessions/{session_id}/cancel", headers=WINDOW,
                                json={"expected_turn_id": running.turn_id})
    assert stopped.status_code == 200, stopped.text


@pytest.mark.parametrize(("ending", "recorded"), [
    ("completed", "completed"), ("failed", "failed"), ("stopped", "cancelled"),
])
async def test_a_go_while_the_plan_turn_runs_starts_the_build_turn_when_that_turn_ends(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources, caplog, ending, recorded,
):
    """A go holds through any end of the plan turn but an app shutdown: the turn completes, fails, or the person
    stops it."""
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    async with api as client:
        session_id, plan = await _running_plan_turn(client, factory_home, service, engine, body)
        with caplog.at_level(logging.INFO):
            assert (await approve_plan(client, plan)).status_code == 200
            running = service.get_session(session_id)
            assert (running.task_mode, running.status) == ("plan", SessionStatus.running)
            assert build_line("build") not in engine.prompts
            if ending == "failed":
                # The build turn that follows fails the same way, which leaves its line sent.
                engine.turn_failure_message = "The model stopped responding"
            elif ending == "stopped":
                await _stop(client, service, session_id)
            engine.release_events.set()
            await asyncio.to_thread(_sent_build_line, service, engine, session_id, "build")
    assert _plan_turn_ending(service, session_id) == recorded
    assert engine.prompts.count(build_line("build")) == 1
    # The running turn holds the build turn back without a failed attempt.
    assert _warnings(caplog) == []


def _turn_ends_before_stop_confirms(service, engine, session_id: str, *, shutdown: bool = False,
                                    reply_lost: bool = False) -> str:
    """Make the engine confirm a Stop only once the plan turn has ended, so the turn ends under the Stop's
    reservation, and return the engine turn the Stop names. With ``shutdown``, Cowork's quit begins first. With
    ``reply_lost``, the engine interrupts the turn and then loses its reply, so Code can't confirm the Stop."""
    running = until(lambda: (turn := service._running.get(session_id)) and turn.turn_id and turn)
    plan_turn, runtime = running.thread, running.engine
    confirm = runtime.cancel

    def confirm_after_the_turn_ends(turn_id):
        if shutdown:
            assert service.prepare_shutdown() == 1
        engine.release_events.set()
        plan_turn.join(20)
        confirm(turn_id)
        if reply_lost:
            raise RuntimeError("engine reply lost")

    runtime.cancel = confirm_after_the_turn_ends
    return running.turn_id


async def test_a_stop_whose_hold_outlasts_the_plan_turn_sends_the_build_line_after_its_response(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources, caplog,
):
    """Code's Stop holds the task until the engine confirms the interrupt. When the plan turn ends first, that hold
    refuses the turn's own build send, which clears its claim, so the cancel route sends the go's build line after
    its response."""
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    async with api as client:
        session_id, plan = await _running_plan_turn(client, factory_home, service, engine, body)
        assert (await approve_plan(client, plan)).status_code == 200
        turn_id = await asyncio.to_thread(_turn_ends_before_stop_confirms, service, engine, session_id)
        with caplog.at_level(logging.WARNING):
            stopped = await client.post(f"/api/v1/coding/sessions/{session_id}/cancel", headers=WINDOW,
                                        json={"expected_turn_id": turn_id})
            assert stopped.status_code == 200, stopped.text
            await asyncio.to_thread(_sent_build_line, service, engine, session_id, "build")
    assert _plan_turn_ending(service, session_id) == "cancelled"
    assert engine.prompts.count(build_line("build")) == 1
    # The ended turn's own send met Stop's hold, which the race needs.
    assert _warnings(caplog) == ["Could not move a Factory writer between its plan and its build"]


async def test_a_stop_reports_a_turn_that_ended_under_it_and_leaves_the_writer_to_its_route(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources,
):
    """Code's cancel only reports that the turn ended under its reservation. The cancel route reconciles the writer
    after the Stop's response, so the Stop's request never waits for the engine to close and reopen."""
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    async with api as client:
        session_id, plan = await _running_plan_turn(client, factory_home, service, engine, body)
        assert (await approve_plan(client, plan)).status_code == 200
        turn_id = await asyncio.to_thread(_turn_ends_before_stop_confirms, service, engine, session_id)
        stopped = await asyncio.to_thread(service.cancel, session_id, expected_turn_id=turn_id)
        assert stopped.turn_ended_under_stop is True
        task = await asyncio.to_thread(service.get_session, session_id)
        assert (task.task_mode, build_line("build") in engine.prompts) == ("plan", False)
        await asyncio.to_thread(engine_plan_go.reconcile_writer_now, db_uri=factory_home.db_uri, session_id=session_id)
        await asyncio.to_thread(_sent_build_line, service, engine, session_id, "build")
    assert engine.prompts.count(build_line("build")) == 1


async def test_a_stop_the_engine_cannot_confirm_sends_the_build_line_after_its_502(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources,
):
    """The plan turn ends under the Stop's reservation, and then the engine loses its reply to the interrupt. The
    cancel route answers 502, and still sends the go's build line after that response."""
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    async with api as client:
        session_id, plan = await _running_plan_turn(client, factory_home, service, engine, body)
        assert (await approve_plan(client, plan)).status_code == 200
        turn_id = await asyncio.to_thread(_turn_ends_before_stop_confirms, service, engine, session_id,
                                          reply_lost=True)
        stopped = await client.post(f"/api/v1/coding/sessions/{session_id}/cancel", headers=WINDOW,
                                    json={"expected_turn_id": turn_id})
        assert (stopped.status_code, stopped.json()) == (
            502, {"detail": "The engine cancellation could not be confirmed"})
        await asyncio.to_thread(_sent_build_line, service, engine, session_id, "build")
    assert _plan_turn_ending(service, session_id) == "cancelled"
    assert engine.prompts.count(build_line("build")) == 1
    assert _go_used_at(db_uri=factory_home.db_uri, ask_id=plan.ask_id) is not None


async def test_a_stop_routes_reconcile_waits_for_the_turn_ends_refused_send_to_clear_its_claim(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources, monkeypatch,
):
    """The plan turn ends under the Stop's reservation. Its end's send claims the go, the reservation refuses its mode
    turn, and its clear of the claim is slow: in the app it can wait for the Factory write lock, which the
    engine-events projector holds while it drains this same turn end. The cancel route's reconcile, after the Stop's
    response, waits on the writer's sender lock for that clear, then reads the go as due and sends one build line."""
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    refused, route_reconciles, route_reconciled = threading.Event(), threading.Event(), threading.Event()
    clear, reconcile = engine_plan_go.clear_claim, engine_plan_go.reconcile_writer

    def clear_once_the_route_reconciles(*, db_uri, claim):
        refused.set()
        assert route_reconciles.wait(20)
        # The route's reconcile finishes at once unless the sender lock holds it back.
        route_reconciled.wait(1)
        clear(db_uri=db_uri, claim=claim)

    def route_reconcile(**call):
        route_reconciles.set()
        try:
            reconcile(**call)
        finally:
            route_reconciled.set()

    async with api as client:
        session_id, plan = await _running_plan_turn(client, factory_home, service, engine, body)
        assert (await approve_plan(client, plan)).status_code == 200
        # From here on, only the cancel route's reconcile and the turn end's clear go through these.
        monkeypatch.setattr(engine_plan_go, "clear_claim", clear_once_the_route_reconciles)
        monkeypatch.setattr(engine_plan_go, "reconcile_writer", route_reconcile)
        running = await asyncio.to_thread(
            until, lambda: (turn := service._running.get(session_id)) and turn.turn_id and turn)
        plan_turn, runtime = running.thread, running.engine
        confirm = runtime.cancel

        def confirm_once_the_turn_ends_send_was_refused(turn_id):
            engine.release_events.set()
            assert refused.wait(20)
            confirm(turn_id)

        runtime.cancel = confirm_once_the_turn_ends_send_was_refused
        stopped = await client.post(f"/api/v1/coding/sessions/{session_id}/cancel", headers=WINDOW,
                                    json={"expected_turn_id": running.turn_id})
        assert stopped.status_code == 200, stopped.text
        await asyncio.to_thread(plan_turn.join, 20)
        await asyncio.to_thread(_sent_build_line, service, engine, session_id, "build")
    assert engine.prompts.count(build_line("build")) == 1
    assert _go_used_at(db_uri=factory_home.db_uri, ask_id=plan.ask_id) is not None


async def test_a_stop_acknowledged_after_an_app_shutdown_starts_no_build_turn(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources,
):
    """Cowork's quit begins while a Stop waits for the engine, and the plan turn ends under the Stop's reservation.
    The Stop starts no build turn while the app closes, as the turn's own end starts none, and the sweep after the
    desktop's next credential push sends it."""
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    async with api as client:
        session_id, plan = await _running_plan_turn(client, factory_home, service, engine, body)
        assert (await approve_plan(client, plan)).status_code == 200
        turn_id = await asyncio.to_thread(_turn_ends_before_stop_confirms, service, engine, session_id, shutdown=True)
        stopped = await client.post(f"/api/v1/coding/sessions/{session_id}/cancel", headers=WINDOW,
                                    json={"expected_turn_id": turn_id})
        assert stopped.status_code == 200, stopped.text
        # The test client returns the response once the route's background work has run.
        task = await asyncio.to_thread(service.get_session, session_id)
        assert (task.status, task.task_mode) == (SessionStatus.interrupted, "plan")
        assert _go_used_at(db_uri=factory_home.db_uri, ask_id=plan.ask_id) is None
        assert build_line("build") not in engine.prompts
    await asyncio.to_thread(send_due_build_turns, db_uri=factory_home.db_uri)
    await asyncio.to_thread(wait_for_build, service, engine, session_id, "build")


async def test_an_app_shutdown_leaves_the_go_to_the_sweep(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources,
):
    """A plan turn that Cowork's quit interrupts starts no build turn while the app closes. The sweep, which the
    desktop's next credential push runs, sends it."""
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    async with api as client:
        session_id, plan = await _running_plan_turn(client, factory_home, service, engine, body)
        assert (await approve_plan(client, plan)).status_code == 200
        plan_turn = service._running[session_id].thread
        assert await asyncio.to_thread(service.prepare_shutdown) == 1
        engine.release_events.set()
        await asyncio.to_thread(plan_turn.join, 20)
        task = service.get_session(session_id)
        assert (task.status, task.task_mode, build_line("build") in engine.prompts) == (
            SessionStatus.interrupted, "plan", False)
    await asyncio.to_thread(send_due_build_turns, db_uri=factory_home.db_uri)
    await asyncio.to_thread(wait_for_build, service, engine, session_id, "build")


async def test_a_plan_revised_after_its_go_needs_a_go_of_its_own(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources, caplog,
):
    """The writer revises its plan while it builds. When that turn ends its task moves back to plan, so its next
    turn writes nothing, and the revised plan's go sends the build line again."""
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    caplog.set_level(logging.WARNING)
    async with api as client:
        session_id, revised = await _revising_turn(client, factory_home, service, engine, body)
        sent = len(engine.prompts)
        engine.release_events.set()
        held = await asyncio.to_thread(until, lambda: (
            (task := service.get_session(session_id)).task_mode == "plan" and task.status == SessionStatus.completed
            and task))
        assert engine.prompts[sent:] == []
        assert _agent_step(db_uri=factory_home.db_uri, owner_user_id=revised.user_id,
                           work_item_id=revised.work_item_id) == "plan"
        # A Chat move to build waits for the revised plan's go too.
        with pytest.raises(StateConflict, match="once its plan is approved"):
            service.submit_mode_turn(session_id, ModeTurnRequest(
                prompt="Build", task_mode="build", expected_event_count=held.event_count,
            ), CREDS)
        assert (await approve_plan(client, revised)).status_code == 200
        await asyncio.to_thread(_build_lines_sent, service, engine, session_id, 2)
    assert engine.prompts[sent:] == [build_line("build")]
    assert (engine.configs[-1].task_mode, service.get_session(session_id).task_mode) == ("build", "build")
    assert _warnings(caplog) == []


async def test_a_revised_plan_approved_while_its_turn_runs_builds_when_that_turn_ends(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources, caplog,
):
    """The person approves the revised plan before the revising turn ends, so the go's own send finds the turn
    running. The turn's end moves the task to plan, since that go started no build turn yet, and then sends it."""
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    caplog.set_level(logging.WARNING)
    async with api as client:
        session_id, revised = await _revising_turn(client, factory_home, service, engine, body)
        sent, configs = len(engine.prompts), len(engine.configs)
        assert (await approve_plan(client, revised)).status_code == 200
        assert service.get_session(session_id).status == SessionStatus.running
        engine.release_events.set()
        built = await asyncio.to_thread(_build_lines_sent, service, engine, session_id, 2)
    assert engine.prompts[sent:] == [build_line("build")]
    # The build line ran in a runtime the mode turn opened in build.
    assert ([config.task_mode for config in engine.configs[configs:]], built.task_mode) == (["build"], "build")
    assert _warnings(caplog) == []


def _task_modes_by_prompt(monkeypatch, engine: FakeEngine) -> dict[str, str]:
    """The task mode of the runtime each prompt started on. Each test here runs one task, which holds the engine's
    newest runtime."""
    modes: dict[str, str] = {}
    start_turn = FakeSession.start_turn

    def start(runtime, prompt, attachments=()):
        modes[prompt] = engine.configs[-1].task_mode
        return start_turn(runtime, prompt, attachments)

    monkeypatch.setattr(FakeSession, "start_turn", start)
    return modes


async def test_an_instruction_queued_while_the_writer_revises_its_plan_runs_read_only(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources, monkeypatch,
):
    """The revising turn's end moves the task back to plan before the queue continues, so the queued instruction
    runs in a plan runtime while the revised plan waits for its go."""
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    task_modes = _task_modes_by_prompt(monkeypatch, engine)
    async with api as client:
        session_id, _ = await _revising_turn(client, factory_home, service, engine, body)
        await asyncio.to_thread(service.queue_turn, session_id, "Also log each retry")
        engine.release_events.set()
        await asyncio.to_thread(until, lambda: "Also log each retry" in engine.prompts
                                and service.get_session(session_id).status == SessionStatus.completed)
    assert task_modes["Retry twice, not once"] == "build"
    assert task_modes["Also log each retry"] == "plan"
    assert (service.get_session(session_id).task_mode, engine.prompts.count(build_line("build"))) == ("plan", 1)


async def test_an_instruction_queued_after_the_go_runs_after_the_build_line_in_build(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources, monkeypatch,
):
    """The go comes while the plan turn runs, and the person queues an instruction. When the plan turn ends, the build
    line goes first, and the instruction runs at the build turn's end, in build."""
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    task_modes = _task_modes_by_prompt(monkeypatch, engine)
    instruction = "Also add a test for the retry"
    async with api as client:
        session_id, plan = await _running_plan_turn(client, factory_home, service, engine, body)
        assert (await approve_plan(client, plan)).status_code == 200
        await asyncio.to_thread(service.queue_turn, session_id, instruction)
        engine.release_events.set()
        await asyncio.to_thread(until, lambda: instruction in engine.prompts
                                and service.get_session(session_id).status == SessionStatus.completed)
    sent = [prompt for prompt in engine.prompts if prompt in (build_line("build"), instruction)]
    assert sent == [build_line("build"), instruction]
    assert (task_modes[build_line("build")], task_modes[instruction]) == ("build", "build")


async def test_an_instruction_after_a_refused_hold_runs_read_only(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources, monkeypatch, caplog,
):
    """Another operation's reservation holds the task while the revising turn ends, so that turn end's hold is
    refused and only logged. Code's turn start then holds the revised plan itself, and the person's next instruction
    starts on a plan runtime."""
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    task_modes = _task_modes_by_prompt(monkeypatch, engine)
    caplog.set_level(logging.WARNING)
    async with api as client:
        session_id, _ = await _revising_turn(client, factory_home, service, engine, body)
        revising_turn = service._running[session_id].thread
        with service._lock:
            # Another operation's reservation, such as a rename's, holds the task while the revising turn ends.
            service._maintenance.add(session_id)
        engine.release_events.set()
        await asyncio.to_thread(revising_turn.join, 20)
        with service._lock:
            service._maintenance.discard(session_id)
        assert (await asyncio.to_thread(service.get_session, session_id)).task_mode == "build"
        assert _warnings(caplog) == ["Could not move a Factory writer between its plan and its build"]
        await asyncio.to_thread(service.submit_turn, session_id, "Also log each retry", CREDS)
        await asyncio.to_thread(until, lambda: "Also log each retry" in engine.prompts
                                and service.get_session(session_id).status == SessionStatus.completed)
    assert task_modes["Retry twice, not once"] == "build"
    assert task_modes["Also log each retry"] == "plan"
    assert (service.get_session(session_id).task_mode, engine.prompts.count(build_line("build"))) == ("plan", 1)


async def test_the_gos_mode_turn_passes_the_turn_start_hold(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources, monkeypatch,
):
    """The go's send claims the go before its mode turn submits, so Code's turn-start hold reads a used go, and the
    build line starts on a build runtime."""
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    task_modes = _task_modes_by_prompt(monkeypatch, engine)
    held_at_submit = []
    submit = service.submit_mode_turn

    def submit_after_reading_the_hold(session_id, request, credentials, **fields):
        held_at_submit.append(plan_holds_build(db_uri=factory_home.db_uri, session_id=session_id))
        return submit(session_id, request, credentials, **fields)

    monkeypatch.setattr(service, "submit_mode_turn", submit_after_reading_the_hold)
    async with api as client:
        session_id = await _writer(client, factory_home, service, body, role="build")
        plan = await asyncio.to_thread(open_plan, db_uri=factory_home.db_uri, service=service, session_id=session_id,
                                       flow_agent="build")
        assert (await approve_plan(client, plan)).status_code == 200
        await asyncio.to_thread(wait_for_build, service, engine, session_id, "build")
    assert held_at_submit == [False]
    assert task_modes[build_line("build")] == "build"


async def test_an_app_shutdown_during_a_revising_turn_leaves_its_hold_to_the_sweep(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources,
):
    """Cowork's quit interrupts the turn that revised the plan, so that turn's end holds nothing, and the
    interruption withdraws the revised Plan ask. The sweep, which the desktop's next credential push runs, moves the
    task back to plan. The agent's next turn opens the revised plan's ask again, and its go sends the build line."""
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    async with api as client:
        session_id, revised = await _revising_turn(client, factory_home, service, engine, body)
        revising_turn = service._running[session_id].thread
        assert await asyncio.to_thread(service.prepare_shutdown) == 1
        engine.release_events.set()
        await asyncio.to_thread(revising_turn.join, 20)
        await asyncio.to_thread(service.engine_events.drain, session_id=session_id)
        task = service.get_session(session_id)
        assert (task.status, task.task_mode, _ask_state(db_uri=factory_home.db_uri, ask_id=revised.ask_id)) == (
            SessionStatus.interrupted, "build", "withdrawn")
        await asyncio.to_thread(send_due_build_turns, db_uri=factory_home.db_uri)
        assert service.get_session(session_id).task_mode == "plan"
        sent = len(engine.prompts)
        reopened = await asyncio.to_thread(open_plan, db_uri=factory_home.db_uri, service=service,
                                           session_id=session_id, flow_agent="build", summary=revised.plan)
        assert (await approve_plan(client, reopened)).status_code == 200
        await asyncio.to_thread(_build_lines_sent, service, engine, session_id, 2)
    assert engine.prompts[sent:] == [build_line("build")]


async def test_the_sweep_sends_a_go_its_process_recorded_but_never_sent(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources,
):
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    async with api as client:
        session_id = await _writer(client, factory_home, service, body, role="build")
    plan = open_plan(db_uri=factory_home.db_uri, service=service, session_id=session_id, flow_agent="build")
    _record_go(db_uri=factory_home.db_uri, plan=plan)
    sent = len(engine.prompts)
    # With no MindsHub key, Code's engine can't open, so the go stays due.
    assert send_build_turn(db_uri=factory_home.db_uri, session_id=session_id, service=service,
                           credentials=replace(CREDS, minds_api_key="")) is False
    assert (service.get_session(session_id).task_mode, engine.prompts[sent:]) == ("plan", [])
    await asyncio.to_thread(send_due_build_turns, db_uri=factory_home.db_uri)
    await asyncio.to_thread(wait_for_build, service, engine, session_id, "build")
    # A task already building has nothing more to send.
    assert send_build_turn(db_uri=factory_home.db_uri, session_id=session_id, service=service, credentials=CREDS) is False


@pytest.mark.parametrize(("picked", "builds_in"), [(None, "supervised"), (PermissionMode.workspace, "workspace")])
async def test_the_sweep_sends_a_go_whose_claim_outlived_its_process(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources, picked, builds_in,
):
    """A process claimed the go and ended before its mode turn wrote build, as when the person quits right after the
    go. The task stayed in plan and started no turn since the claim, so the sweep claims the go again and sends the
    build line, in the permission the person ``picked`` in between, if any."""
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    async with api as client:
        session_id = await _writer(client, factory_home, service, body, role="build")
    plan = await asyncio.to_thread(open_plan, db_uri=factory_home.db_uri, service=service, session_id=session_id,
                                   flow_agent="build")
    await asyncio.to_thread(_record_go, db_uri=factory_home.db_uri, plan=plan)
    stranded = engine_plan_go._claim_go(db_uri=factory_home.db_uri, session_id=session_id)
    assert stranded is not None
    if picked:
        await asyncio.to_thread(_pick_in_chat, service, session_id, picked)
    sent = len(engine.prompts)
    await asyncio.to_thread(send_due_build_turns, db_uri=factory_home.db_uri)
    await asyncio.to_thread(wait_for_build, service, engine, session_id, "build")
    assert engine.prompts[sent:] == [build_line("build")]
    assert engine.configs[-1].permission_mode == builds_in
    assert _go_used_at(db_uri=factory_home.db_uri, ask_id=plan.ask_id) not in (None, stranded.used_at)


async def test_the_sweep_sends_a_go_whose_process_ended_before_the_build_turn_started(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources, monkeypatch,
):
    """A process claimed the go, moved the task to build with the person's pick, and ended before the turn started.
    The sweep sends the build line once. A build that ran gets no second line, whatever the person sends next and
    after the computer's clock goes back."""
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    async with api as client:
        session_id = await _writer(client, factory_home, service, body, role="build")
    await asyncio.to_thread(_pick_in_chat, service, session_id, PermissionMode.workspace)
    plan = await asyncio.to_thread(open_plan, db_uri=factory_home.db_uri, service=service, session_id=session_id,
                                   flow_agent="build")
    await asyncio.to_thread(_record_go, db_uri=factory_home.db_uri, plan=plan)

    class ProcessEnded(BaseException):
        """Stands in for the app's process ending, which runs no handler."""

    def end(*_args, **_fields):
        raise ProcessEnded

    with monkeypatch.context() as ending:
        ending.setattr(service, "_submit_turn", end)
        with pytest.raises(ProcessEnded):
            await asyncio.to_thread(send_build_turn, db_uri=factory_home.db_uri, session_id=session_id,
                                    service=service, credentials=CREDS)
    stranded = _go_used_at(db_uri=factory_home.db_uri, ask_id=plan.ask_id)
    assert (service.get_session(session_id).task_mode, stranded is None) == ("build", False)
    sent = len(engine.prompts)
    await asyncio.to_thread(send_due_build_turns, db_uri=factory_home.db_uri)
    await asyncio.to_thread(wait_for_build, service, engine, session_id, "build")
    assert engine.prompts[sent:] == [build_line("build")]
    assert engine.configs[-1].permission_mode == PermissionMode.workspace
    assert _go_used_at(db_uri=factory_home.db_uri, ask_id=plan.ask_id) not in (None, stranded)
    await asyncio.to_thread(send_due_build_turns, db_uri=factory_home.db_uri)
    monkeypatch.setattr(coding_turns, "utc_now", lambda: datetime.now(UTC) - timedelta(hours=1))
    await asyncio.to_thread(service.submit_turn, session_id, "Rename the flag", CREDS)
    await asyncio.to_thread(until, lambda: engine.prompts[-1] == "Rename the flag")
    await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed, timeout=20)
    await asyncio.to_thread(send_due_build_turns, db_uri=factory_home.db_uri)
    assert engine.prompts[sent:] == [build_line("build"), "Rename the flag"]


async def test_a_go_for_a_writer_factory_stopped_waits_for_its_resume(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources,
):
    """Stop on a writer that waits on its Plan ask holds the wrap-up on the ask. The plan's go then closes the ask,
    and the row waits for its turn's end to write its note. The go starts no build turn, from the answer's reconcile,
    the sweep or a send: it stays due for the agent's Resume."""
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    async with api as client:
        session_id = await _writer(client, factory_home, service, body, role="build")
        plan = await asyncio.to_thread(open_plan, db_uri=factory_home.db_uri, service=service,
                                       session_id=session_id, flow_agent="build")
        await asyncio.to_thread(service.engine_events.drain, session_id=session_id)
        stopped = await client.post(STOP_NOW_PATH, headers=DESKTOP, json={"session_id": session_id, "how": "wrap_up"})
        assert stopped.status_code == 200, stopped.text
        sent = len(engine.prompts)
        assert (await approve_plan(client, plan)).status_code == 200
        await asyncio.to_thread(send_due_build_turns, db_uri=factory_home.db_uri)
    row, = [row for row in read_factory_state(db_uri=factory_home.db_uri).sessions if row.session_id == session_id]
    assert (row.state, row.line_code) == ("stopping", "stopping_wrap_up")
    assert send_build_turn(db_uri=factory_home.db_uri, session_id=session_id, service=service, credentials=CREDS) is False
    assert (service.get_session(session_id).task_mode, engine.prompts[sent:]) == ("plan", [])
    assert _go_used_at(db_uri=factory_home.db_uri, ask_id=plan.ask_id) is None


async def test_a_refused_build_send_clears_its_claim_so_a_later_reconcile_sends(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources,
):
    """Code refuses the go's mode turn while another reservation holds the task, as a Stop's does. The send clears
    the claim it made, so the go stays due, and the next reconcile sends the build line."""
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    async with api as client:
        session_id = await _writer(client, factory_home, service, body, role="build")
    plan = await asyncio.to_thread(open_plan, db_uri=factory_home.db_uri, service=service, session_id=session_id,
                                   flow_agent="build")
    await asyncio.to_thread(_record_go, db_uri=factory_home.db_uri, plan=plan)
    sent = len(engine.prompts)

    def refused_send():
        with service._maintenance_session(session_id, "Busy", writes_workspace=False):
            with pytest.raises(RuntimeError, match="already being updated"):
                send_build_turn(db_uri=factory_home.db_uri, session_id=session_id, service=service, credentials=CREDS)

    await asyncio.to_thread(refused_send)
    assert _go_used_at(db_uri=factory_home.db_uri, ask_id=plan.ask_id) is None
    assert ((await asyncio.to_thread(service.get_session, session_id)).task_mode, engine.prompts[sent:]) == ("plan", [])
    await asyncio.to_thread(engine_plan_go.reconcile_writer_now, db_uri=factory_home.db_uri, session_id=session_id)
    await asyncio.to_thread(wait_for_build, service, engine, session_id, "build")
    assert engine.prompts[sent:] == [build_line("build")]
    assert _go_used_at(db_uri=factory_home.db_uri, ask_id=plan.ask_id) is not None


class _Waits(NamedTuple):
    """The waits reconcile_writer_now took between its tries, recorded in place of sleeping."""

    seconds: list[float]


def _record_waits(monkeypatch, then=lambda: None) -> _Waits:
    """Record reconcile_writer_now's waits instead of sleeping, and run ``then`` at each one."""
    waits = _Waits([])

    def wait(seconds):
        waits.seconds.append(seconds)
        then()

    monkeypatch.setattr(engine_plan_go, "time", SimpleNamespace(sleep=wait))
    return waits


async def test_a_go_whose_send_a_reservation_refuses_builds_on_the_next_try(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources, monkeypatch, caplog,
):
    """The writer is idle in plan, and another operation's reservation, such as a rename's, holds its task at the
    go. The answer route's reconcile tries again after a short wait, once the reservation is gone, and the build
    line goes out with no failure logged."""
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    caplog.set_level(logging.WARNING)

    def release():
        with service._lock:
            service._maintenance.discard(session_id)

    waits = _record_waits(monkeypatch, then=release)
    async with api as client:
        session_id = await _writer(client, factory_home, service, body, role="build")
        plan = await asyncio.to_thread(open_plan, db_uri=factory_home.db_uri, service=service,
                                       session_id=session_id, flow_agent="build")
        with service._lock:
            service._maintenance.add(session_id)
        # The test client runs the route's reconcile before it returns.
        assert (await approve_plan(client, plan)).status_code == 200
        await asyncio.to_thread(wait_for_build, service, engine, session_id, "build")
    assert waits.seconds == [0.5]
    assert engine.prompts.count(build_line("build")) == 1
    assert _go_used_at(db_uri=factory_home.db_uri, ask_id=plan.ask_id) is not None
    assert _warnings(caplog) == []


async def test_a_send_refused_on_every_try_leaves_the_go_due(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources, monkeypatch, caplog,
):
    """A reservation that outlasts every try leaves the go due for the task's next turn end or the next sweep, with
    one failure logged."""
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    caplog.set_level(logging.WARNING)
    waits = _record_waits(monkeypatch)
    async with api as client:
        session_id = await _writer(client, factory_home, service, body, role="build")
    plan = await asyncio.to_thread(open_plan, db_uri=factory_home.db_uri, service=service, session_id=session_id,
                                   flow_agent="build")
    await asyncio.to_thread(_record_go, db_uri=factory_home.db_uri, plan=plan)
    sent = len(engine.prompts)

    def refused_reconcile():
        with service._maintenance_session(session_id, "Busy", writes_workspace=False):
            engine_plan_go.reconcile_writer_now(db_uri=factory_home.db_uri, session_id=session_id)

    await asyncio.to_thread(refused_reconcile)
    assert waits.seconds == [0.5, 1.0, 2.0]
    assert _warnings(caplog) == ["Could not move a Factory writer between its plan and its build"]
    assert _go_used_at(db_uri=factory_home.db_uri, ask_id=plan.ask_id) is None
    assert ((await asyncio.to_thread(service.get_session, session_id)).task_mode, engine.prompts[sent:]) == ("plan", [])


async def test_two_senders_that_read_the_same_due_go_start_one_build_turn(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources, monkeypatch,
):
    """The compare-and-set in _claim_go on its own. The writer's sender lock already keeps a second sender out, so
    this test lifts it: two senders both read the due go and meet at a barrier just before their claims. One claim
    wins, the other sender sends nothing, and the build turn's end sends no second build line."""
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    async with api as client:
        session_id = await _writer(client, factory_home, service, body, role="build")
    plan = await asyncio.to_thread(open_plan, db_uri=factory_home.db_uri, service=service, session_id=session_id,
                                   flow_agent="build")
    await asyncio.to_thread(_record_go, db_uri=factory_home.db_uri, plan=plan)
    barrier = threading.Barrier(2, timeout=20)
    claim = engine_plan_go._claim_go

    def claim_once_both_read(**call):
        barrier.wait()
        return claim(**call)

    monkeypatch.setattr(engine_plan_go, "sender_lock", lambda session_id: nullcontext())
    monkeypatch.setattr(engine_plan_go, "_claim_go", claim_once_both_read)
    engine.block_until_release, engine.release_timeout = True, 30
    engine.release_events.clear()
    results = []

    def sender():
        try:
            results.append(send_build_turn(db_uri=factory_home.db_uri, session_id=session_id, service=service,
                                           credentials=CREDS))
        except Exception as error:  # noqa: BLE001 - a sender that raises is one of the results here.
            results.append(type(error).__name__)

    senders = [threading.Thread(target=sender) for _ in range(2)]
    for thread in senders:
        thread.start()
    for thread in senders:
        thread.join(30)
    assert sorted(results, key=repr) == [False, True]
    # The winner's build turn holds the engine until it is released. Its end reads the go as used.
    build_turn = service._running[session_id].thread
    engine.release_events.set()
    await asyncio.to_thread(build_turn.join, 20)
    assert (session_id in service._running, engine.prompts.count(build_line("build"))) == (False, 1)
    assert _go_used_at(db_uri=factory_home.db_uri, ask_id=plan.ask_id) is not None


async def test_a_writer_moved_to_plan_after_its_go_keeps_that_mode(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources, caplog,
):
    """A go starts one build turn. The person then moves the writer to plan with a mode turn, to ask a read-only
    question. Neither that turn's end nor the sweep after the next credential push sends the build line again."""
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    caplog.set_level(logging.WARNING)
    question = "Explain the retry loop before you change more"
    async with api as client:
        session_id = await _writer(client, factory_home, service, body, role="build")
        plan = await asyncio.to_thread(open_plan, db_uri=factory_home.db_uri, service=service, session_id=session_id,
                                       flow_agent="build")
        assert (await approve_plan(client, plan)).status_code == 200
        built = await asyncio.to_thread(wait_for_build, service, engine, session_id, "build")
        engine.block_until_release, engine.release_timeout = True, 30
        engine.release_events.clear()
        moved = await client.post(f"/api/v1/coding/sessions/{session_id}/mode-turns", headers=WINDOW, json={
            "prompt": question, "task_mode": "plan", "expected_event_count": built.event_count,
        })
        assert moved.status_code == 200, moved.text
        question_turn = service._running[session_id].thread
        engine.release_events.set()
        await asyncio.to_thread(question_turn.join, 20)
        asked = await asyncio.to_thread(service.get_session, session_id)
        assert (asked.task_mode, asked.status, engine.prompts.count(build_line("build"))) == (
            "plan", SessionStatus.completed, 1)
    await asyncio.to_thread(send_due_build_turns, db_uri=factory_home.db_uri)
    swept = await asyncio.to_thread(service.get_session, session_id)
    assert (swept.task_mode, session_id in service._running, engine.prompts.count(build_line("build"))) == (
        "plan", False, 1)
    assert engine.prompts[-1] == question
    assert _warnings(caplog) == []


async def test_a_move_to_build_on_a_go_no_send_claimed_waits_for_cowork_to_send_it(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources, monkeypatch,
):
    """The gate and the turn-start hold read one rule (_holds_the_build). A mode turn to build on an approved go that
    no send claimed yet answers 409 rather than running read-only, and the next reconcile sends the build line."""
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    task_modes = _task_modes_by_prompt(monkeypatch, engine)
    async with api as client:
        session_id = await _writer(client, factory_home, service, body, role="build")
        plan = await asyncio.to_thread(open_plan, db_uri=factory_home.db_uri, service=service, session_id=session_id,
                                       flow_agent="build")
        # The go is recorded and no send claimed it: its send failed and cleared its claim, or it still waits.
        await asyncio.to_thread(_record_go, db_uri=factory_home.db_uri, plan=plan)
        idle = await asyncio.to_thread(service.get_session, session_id)
        moved = await client.post(f"/api/v1/coding/sessions/{session_id}/mode-turns", headers=WINDOW, json={
            "prompt": "Build it now", "task_mode": "build", "expected_event_count": idle.event_count,
        })
        assert moved.status_code == 409, moved.text
        assert moved.json()["detail"] == ("This agent builds once its plan is approved. Approve its plan in the Inbox, "
                                          "and Cowork starts the build itself")
        sent = len(engine.prompts)
        await asyncio.to_thread(engine_plan_go.reconcile_writer_now, db_uri=factory_home.db_uri,
                                session_id=session_id)
        await asyncio.to_thread(wait_for_build, service, engine, session_id, "build")
    assert engine.prompts[sent:] == [build_line("build")]
    assert "Build it now" not in task_modes
    assert task_modes[build_line("build")] == "build"


@pytest.mark.sqlite_only
async def test_a_go_waits_for_the_desktops_key_and_its_push_sends_the_build_turn(
    api, body, local_engine_with_desktop_key, factory_home, tmp_path, add_work_item_project_resources, caplog,
):
    """A restarted sidecar holds no MindsHub key until the desktop pushes it, and Code's engine opens only with
    that key. A go recorded before the push stays due, with the key read as a Factory start reads it, and the
    push's sweep sends the build turn."""
    service, engine = local_engine_with_desktop_key
    _parser_repository(tmp_path, add_work_item_project_resources)
    caplog.set_level(logging.WARNING)

    async def push(value):
        pushed = await client.put("/api/v1/runtime-credential/minds", headers=WINDOW, json={"value": value})
        assert pushed.status_code == 200, pushed.text

    async with api as client:
        # Code starts a task only with a key, so the desktop signed in before the writer started.
        await push("signed-in")
        session_id = await _writer(client, factory_home, service, body, role="build")
        plan = await asyncio.to_thread(open_plan, db_uri=factory_home.db_uri, service=service, session_id=session_id,
                                       flow_agent="build")
        sent = len(engine.prompts)
        # The sidecar restarts, and its new process holds no key until the desktop pushes it again.
        runtime_credential.clear_minds_credential()
        # The go's own send, and a sweep before the desktop's push, find no key.
        assert (await approve_plan(client, plan)).status_code == 200
        await asyncio.to_thread(send_due_build_turns, db_uri=factory_home.db_uri)
        assert (service.get_session(session_id).task_mode, engine.prompts[sent:]) == ("plan", [])
        await push("signed-in")
        await asyncio.to_thread(wait_for_build, service, engine, session_id, "build")
        # Each later push runs the sweep again, and a task that builds already sends nothing.
        await push("refreshed")
    assert engine.prompts[sent:] == [build_line("build")]
    assert _warnings(caplog) == []


async def test_a_revised_plan_or_an_ended_writer_gets_no_build_turn(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources, caplog,
):
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    async with api as client:
        revising = await _writer(client, factory_home, service, body, role="build")
        _record_go(db_uri=factory_home.db_uri, plan=open_plan(db_uri=factory_home.db_uri, service=service,
                                                               session_id=revising, flow_agent="build"))
        # The agent revised its plan after the go: the new plan needs its own.
        open_plan(db_uri=factory_home.db_uri, service=service, session_id=revising, flow_agent="build",
                  summary=PLAN + " again")
        ended = await _writer(client, factory_home, service, {**body, "request_id": str(uuid4())}, role="build",
                              branch="work-item-ended")
        _record_go(db_uri=factory_home.db_uri, plan=open_plan(db_uri=factory_home.db_uri, service=service,
                                                               session_id=ended, flow_agent="build"))
        await asyncio.to_thread(service.engine_events.drain, session_id=ended)
        assert (await client.post(SESSION_END_PATH.format(session_id=ended), headers=DESKTOP)).status_code == 204
    sent = len(engine.prompts)
    with caplog.at_level(logging.WARNING):
        await asyncio.to_thread(send_due_build_turns, db_uri=factory_home.db_uri)
    assert len(engine.prompts) == sent
    assert service.get_session(revising).task_mode == service.get_session(ended).task_mode == "plan"
    # Neither tried a build turn: an ended agent has nothing to build.
    assert _warnings(caplog) == []
    task = service.get_session(revising)
    with pytest.raises(StateConflict, match="once its plan is approved"):
        service.submit_mode_turn(revising, ModeTurnRequest(
            prompt="Build", task_mode="build", expected_event_count=task.event_count,
        ), CREDS)
    # A task stored before Code saved the Factory marker reads its launch instead, and waits all the same.
    unmarked = service.store.update_session(revising, lambda current: setattr(current, "factory_owned", False))
    assert unmarked.factory_owned is False
    with pytest.raises(StateConflict, match="once its plan is approved"):
        service.submit_mode_turn(revising, ModeTurnRequest(
            prompt="Build", task_mode="build", expected_event_count=unmarked.event_count,
        ), CREDS)


class ApprovedWriter(NamedTuple):
    """A Codex Build whose Plan ask has the go, with no Code task behind it."""

    db_uri: str
    session_id: str


async def _approved_codex_writer(caller, project) -> ApprovedWriter:
    _, scope, session_id, token, client = _agent(caller, project, role="build", harness="codex_engine")
    await mcp.library_call(client, token, "step_done", agent_step="plan", summary=PLAN)
    plan, = asks(scope)
    _record_go(db_uri=scope.db_uri, plan=plan)
    return ApprovedWriter(db_uri=scope.db_uri, session_id=session_id)


async def test_the_sweep_moves_only_the_desktops_own_code_tasks(caller, factory_work_item_project, monkeypatch, caplog):
    """The sweep and the routes' reconcile reach Code only on a deployment that serves one person, and only through a
    Code service that keeps this Factory store."""
    writer = await _approved_codex_writer(caller, factory_work_item_project)
    monkeypatch.setattr(db_session.settings.database, "uri", writer.db_uri)
    elsewhere = SimpleNamespace(factory_db_uri="sqlite:///elsewhere.db")
    services, credential_reads = [], []

    def code_service():
        services.append(elsewhere)
        return elsewhere

    def credentials():
        credential_reads.append(True)
        return CREDS

    monkeypatch.setattr(coding_service, "get_coding_service", code_service)
    monkeypatch.setattr(engine_plan_go, "desktop_credentials", credentials)
    with caplog.at_level(logging.WARNING):
        # A Code service that keeps another Factory store reads no task and no key for this one, from the sweep or
        # from a route's reconcile.
        send_due_build_turns(db_uri=writer.db_uri)
        engine_plan_go.reconcile_writer_now(db_uri=writer.db_uri, session_id=writer.session_id)
        assert (services, credential_reads) == ([elsewhere, elsewhere], [])
        # A deployment that scopes tenants runs no desktop Code service at all.
        monkeypatch.setattr(engine_events, "tenant_scope_required", lambda: True)
        send_due_build_turns(db_uri=writer.db_uri)
        engine_plan_go.reconcile_writer_now(db_uri=writer.db_uri, session_id=writer.session_id)
    assert (services, credential_reads) == ([elsewhere, elsewhere], [])
    assert _warnings(caplog) == []


async def test_the_sweep_passes_over_a_writer_whose_code_task_was_deleted(
    caller, factory_work_item_project, monkeypatch, caplog,
):
    writer = await _approved_codex_writer(caller, factory_work_item_project)
    monkeypatch.setattr(db_session.settings.database, "uri", writer.db_uri)
    reads = []

    def deleted(session_id):
        reads.append(session_id)
        raise KeyError(session_id)

    monkeypatch.setattr(coding_service, "get_coding_service",
                        lambda: SimpleNamespace(factory_db_uri=writer.db_uri, get_session=deleted))
    monkeypatch.setattr(engine_plan_go, "desktop_credentials", lambda: CREDS)
    with caplog.at_level(logging.WARNING):
        send_due_build_turns(db_uri=writer.db_uri)
    # The hold and the send each looked for the task, and neither had anything to move.
    assert reads == [writer.session_id, writer.session_id]
    assert _warnings(caplog) == []


async def test_a_second_claim_on_a_claimed_go_gets_none(caller, factory_work_item_project):
    """_claim_go is a compare-and-set: a go takes one claim, and a second claim leaves the first one's mark."""
    writer = await _approved_codex_writer(caller, factory_work_item_project)
    first = engine_plan_go._claim_go(db_uri=writer.db_uri, session_id=writer.session_id)
    assert first is not None
    assert engine_plan_go._claim_go(db_uri=writer.db_uri, session_id=writer.session_id) is None
    assert _go_used_at(db_uri=writer.db_uri, ask_id=first.ask_id) == first.used_at


def test_the_codex_writer_skills_name_the_brokers_string_limit():
    """A skill can't import the broker's limit (cowork.coding.redaction), so its sentence names the same number."""
    for name in ("kickoff-ticket", "find-and-fix", "review-own-pr"):
        text = (BUILTIN_SKILLS_DIR / name / "SKILL.md").read_text(encoding="utf-8")
        assert f"under {MAX_SANITIZED_STRING_CHARS:,} characters" in text, name


async def test_an_agent_that_writes_no_code_may_still_leave_plan_mode(api, body, local_engine, factory_home):
    """Start work runs Read only in either mode, so only a writer's move to build waits for a plan go."""
    service, _ = local_engine
    (factory_home.home / "projects" / "alpha").mkdir(parents=True, exist_ok=True)
    session_id = str(uuid4())
    async with api as client:
        receipt = await _start(client=client, body=body)
        await _prepare(client=client, receipt=receipt, session_id=session_id)
        response = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt=receipt, session_id=session_id))
        assert response.status_code == 200, response.text
    for mode in ("plan", "build"):
        task = await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed, timeout=20)
        await asyncio.to_thread(service.submit_mode_turn, session_id, ModeTurnRequest(
            prompt="Read on", task_mode=mode, expected_event_count=task.event_count,
        ), CREDS)
    task = await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed, timeout=20)
    assert task.task_mode == "build"


def test_a_build_turn_needs_a_store_and_a_launch(caller):
    scope, _, _ = caller
    assert build_turn_allowed(db_uri=None, session_id="task") is False
    assert build_turn_allowed(db_uri=scope.db_uri, session_id="task") is False


async def test_a_launch_that_does_not_read_as_one_keeps_its_task_in_plan(caller, factory_work_item_project):
    """A launch row with no agent names no writer and no agent that writes no code, so its task stays in plan, even
    with an approved plan."""
    _, scope, session_id, token, client = _agent(caller, factory_work_item_project, role="build",
                                                 harness="codex_engine")
    await mcp.library_call(client, token, "step_done", agent_step="plan", summary=PLAN)
    plan, = asks(scope)
    _record_go(db_uri=scope.db_uri, plan=plan)
    # The go's send claims it, as it does before its mode turn.
    assert engine_plan_go._claim_go(db_uri=scope.db_uri, session_id=session_id) is not None
    assert build_turn_allowed(db_uri=scope.db_uri, session_id=session_id) is True
    with write_transaction(db_uri=scope.db_uri) as db:
        launch, _ = last_launch_state_in_transaction(session=db, session_id=session_id)
        launch.data = {key: value for key, value in launch.data.items() if key != "flow_agent"}
        db.add(launch)
    assert build_turn_allowed(db_uri=scope.db_uri, session_id=session_id) is False


def test_every_agent_that_writes_code_has_a_plan_step():
    """The desktop pairs its writer set with DETACHED_AGENTS, so this table covers exactly the agents outside it, and
    so does WRITERS, which the branch folders and the relaunch contract read."""
    assert set(PLAN_STEPS) == set(WRITER_PLANS) == WRITERS == set(get_args(FlowAgent)) - DETACHED_AGENTS


async def test_only_a_plan_go_sends_a_build_turn(caller, factory_work_item_project, api, monkeypatch):
    sent = []
    monkeypatch.setattr(ask_routes, "reconcile_writer_now", lambda **call: sent.append(call))
    _, scope, _, token, client = _agent(caller, factory_work_item_project, role="build", harness="codex_engine")
    receipt = await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="Build opened PR #812")
    sign_off, = asks(scope)
    assert (sign_off.ask_id, sign_off.harness, sign_off.handoff["kind"]) == (receipt["gate_ask_id"], "codex_engine",
                                                                             "sign_off")
    async with api as web:
        signed = await web.post(f"/api/v1/factory/asks/{sign_off.ask_id}/answer", headers=START,
                                json={"decision": "sign_off", "opened_seq": sign_off.opened_seq})
        assert signed.status_code == 200, signed.text
    assert sent == []


def test_a_queue_waits_for_a_turn_that_took_the_task_first(tmp_path):
    """A turn's end continues the task's queue only while no other turn holds the task, such as a writer's build
    turn that the go's background send started first. That turn's own end continues the queue."""
    engine = FakeEngine()
    engine.block_until_release, engine.release_timeout = True, 30
    service = service_with(tmp_path, engine)
    try:
        created = service.create_session(SessionCreateRequest(
            path=str(repository(tmp_path)), prompt="Plan a timer", permission_mode="supervised",
        ), CREDS, "fake", "fake-model")
        assert engine.started.wait(20)
        service.queue_turn(created.id, "Then add its test")
        # The end of a turn that settled a moment ago, as the running turn took the task.
        service.turns._continue_queue(created.id, CREDS)
        assert [event.title for event in service.events(created.id).items
                if event.title == "Queued instruction could not start"] == []
        assert [item.prompt for item in service.get_session(created.id).queued_instructions] == ["Then add its test"]
        engine.release_events.set()
        until(lambda: "Then add its test" in engine.prompts
              and service.get_session(created.id).status == SessionStatus.completed)
    finally:
        service.close_all()


def test_a_code_task_with_no_factory_store_ends_its_turns_quietly(tmp_path, caplog):
    service = service_with(tmp_path, FakeEngine())
    with caplog.at_level(logging.WARNING):
        created = service.create_session(SessionCreateRequest(
            path=str(repository(tmp_path)), prompt="Plan a timer", task_mode="plan", permission_mode="supervised",
        ), CREDS, "fake", "fake-model")
        wait_for_status(service, created.id, SessionStatus.completed)
    assert _warnings(caplog) == []
