"""Real runs of a Codex · MindsHub agent for the both-ways table, through the routes desktop calls.

A run sets the Code Project's mode and opens Start work, Build and Review in turn. For each agent it reads the ask
on /state as the window does, sends the pick that window sends (the shown engine mode when the ask carries one),
prepares the agent's folders, starts its engine and takes the plan go. It records the setting the ask showed, the
mode the task runs in, and the approval policy and reviewer Codex runs with after the go, which say whether the
Inbox still gets asks from the agent.

test_permission_setting.py runs the module at the head and compares the rows with a fixture the module captured in
an export of an earlier base. That base took a writer's plan go as a bare mode turn to build, which Code refuses
before a writer's Plan ask has the go. Either way the build turn runs on the mode and policy the go recorded, which
is what the rows hold.
"""

import asyncio
from pathlib import Path
from uuid import UUID, uuid4

from pydantic import BaseModel

from cowork.coding.contracts import ModeTurnRequest, PermissionMode, SessionStatus
from cowork.coding.engines.codex_config import prepare_launch
from cowork.coding.project_models import RepositoryResource
from cowork.factory.contract import FACTORY_WORK_ITEMS_PATH, GO_CHECK_PATH
from cowork.factory.handoffs import PLAN_STEPS
from cowork.factory.write_path import write_transaction
from cowork.models.project import Project
from tests.factory.engine_plan_steps import approve_plan, open_plan, wait_for_build
from tests.factory.test_handoff_answers import _answer, _branch_start, _gate, _only_card, _start_item
from tests.factory.test_launch_go import BEARER, DESKTOP, WINDOW
from tests.factory.test_start_box import START
from tests.factory.test_worktrees import make_repository
from tests.support.coding.service_fakes import CREDS, wait_for_status

ENGINE = {"harness": "codex_engine", "model": "gpt", "effort": None, "ultracode": False}
WORKTREES = "/api/v1/factory/worktrees"
REPORTED_AGENTS = ("start_work", "build", "review")


class ShownPermission(BaseModel):
    """The engine setting an ask carried on /state."""

    engine_mode: PermissionMode
    skips_asks: bool


class EngineRun(BaseModel):
    """One agent's run on a Project in one mode."""

    agent: str
    project_mode: PermissionMode
    #: The setting the ask showed, or None where the ask carried none.
    shown: ShownPermission | None
    #: The mode the engine task runs in.
    runs: PermissionMode
    #: Codex's approval policy and reviewer once the plan go starts the build turn.
    approval_policy: str
    approvals_reviewer: str

    @property
    def warns(self) -> bool:
        return self.shown is not None and self.shown.skips_asks

    @property
    def skips_asks(self) -> bool:
        """Whether the Inbox gets no asks after the go: Codex never asks, or its reviewer answers each ask."""
        return self.approval_policy == "never" or self.approvals_reviewer == "auto_review"


class EngineRuns(BaseModel):
    """A fixture of runs, with the commit they ran at."""

    commit: str
    runs: list[EngineRun]


def set_project_mode(factory_home, project_id: str, mode: PermissionMode) -> None:
    """Set the Code Project's own permission mode, as its Code settings save it."""
    with write_transaction(db_uri=factory_home.db_uri) as session:
        project = session.get(Project, UUID(project_id))
        project.code_permission_mode = mode.value
        session.add(project)


async def _shown(client, ask_id: str) -> ShownPermission | None:
    state = await client.get("/api/v1/factory/state", headers=BEARER)
    assert state.status_code == 200, state.text
    ask = next((row for row in state.json()["open_asks"] if row["ask_id"] == ask_id), None)
    permission = ask.get("permission") if ask else None
    return ShownPermission.model_validate(permission) if permission else None


def _pick(shown: ShownPermission | None) -> dict:
    """The pick the window sends: the engine mode the ask showed, when it showed one."""
    return {**ENGINE, "engine_permission_mode": shown.engine_mode.value} if shown else ENGINE


async def _prepare(client, json: dict) -> None:
    prepared = await client.post(WORKTREES, headers=WINDOW, json={**json, "env": {}})
    assert prepared.status_code == 200, prepared.text


async def _after_go(
    client, service, engine, session_id: str, *, db_uri: str, agent: str, mode: PermissionMode,
    shown: ShownPermission | None,
) -> EngineRun:
    """Wait for the plan turn, take the plan go, and read the build turn's Codex launch policy. A writer's go is
    Approve plan on the Plan ask it opens, which sends its build turn. Start work takes a mode turn of its own."""
    task = await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed)
    if agent in PLAN_STEPS:
        plan = await asyncio.to_thread(open_plan, db_uri=db_uri, service=service, session_id=session_id,
                                       flow_agent=agent)
        approved = await approve_plan(client, plan)
        assert approved.status_code == 200, approved.text
        await asyncio.to_thread(wait_for_build, service, engine, session_id, agent)
    else:
        await asyncio.to_thread(service.submit_mode_turn, session_id, ModeTurnRequest(
            prompt="Build the plan", task_mode="build", expected_event_count=task.event_count,
        ), CREDS)
        await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed)
    built = engine.configs[-1]
    assert built.task_mode == "build"
    launch = prepare_launch(built, Path(task.workspace_path), "http://127.0.0.1:9")
    return EngineRun(agent=agent, project_mode=mode, shown=shown, runs=task.permission_mode,
                     approval_policy=launch.approval_policy, approvals_reviewer=launch.approvals_reviewer)


async def _start_engine(client, card, session_id: str) -> None:
    go = await client.post(GO_CHECK_PATH, headers=DESKTOP, json={
        "session_id": session_id, "ask_id": card.ask_id, "harness": "codex_engine", "telemetry": "cowork",
        "harness_version": None, "expected_opened_seq": card.opened_seq,
    })
    assert go.status_code == 200, go.text


def _opening(card) -> dict:
    return {"ask_id": card.ask_id, "opened_seq": card.opened_seq, "work_item_id": card.work_item_id,
            "flow_agent": card.proposal.flow_agent}


async def run_agents(
    *, client, body: dict, local_engine, factory_home, tmp_path: Path, add_resources, mode: PermissionMode,
) -> list[EngineRun]:
    """Run Start work, Build and Review on a Project in `mode`, each on the engine."""
    service, engine = local_engine
    set_project_mode(factory_home, body["project_id"], mode)
    add_resources(RepositoryResource(
        id="parser", name="parser", source_url="https://github.com/example/parser",
        local_path=str(make_repository(tmp_path, "parser")), default_branch="staging",
    ))
    runs: list[EngineRun] = []

    # Start work from the Start box, which records its go with the item.
    created = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={
        **body, "work_kind": "feature", "pick": ENGINE,
    })
    assert created.status_code == 201, created.text
    receipt = created.json()
    shown = await _shown(client, receipt["proposal_ask_id"])
    session_id = str(uuid4())
    await _prepare(client, {"work_item_id": receipt["id"], "session_id": session_id, "flow_agent": "start_work"})
    go = await client.post(GO_CHECK_PATH, headers=DESKTOP, json={
        "ask_id": receipt["proposal_ask_id"], "session_id": session_id, "harness": "codex_engine",
        "telemetry": "cowork", "harness_version": None,
    })
    assert go.status_code == 200, go.text
    runs.append(await _after_go(client, service, engine, session_id, db_uri=factory_home.db_uri, agent="start_work",
                                mode=mode, shown=shown))

    # Build, then Review on Build's branch folder, each from its hand-off, on a second work item.
    item_id, _ = await _start_item(client, {**body, "request_id": str(uuid4())}, "feature")
    holder = None
    for agent in ("build", "review"):
        await _gate(client, item_id)
        card = _only_card(factory_home)
        assert card.proposal.flow_agent == agent
        shown = await _shown(client, card.ask_id)
        approved = (await _branch_start(client, card, pick=_pick(shown)) if agent == "build"
                    else await _answer(client, card, "start", pick=_pick(shown)))
        assert approved.status_code == 200, approved.text
        session_id = str(uuid4())
        await _prepare(client, {**_opening(card), "session_id": session_id, "expected_holder_session_id": holder})
        await _start_engine(client, card, session_id)
        runs.append(await _after_go(client, service, engine, session_id, db_uri=factory_home.db_uri, agent=agent,
                                    mode=mode, shown=shown))
        holder = session_id
    return runs
