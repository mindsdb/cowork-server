"""A Factory engine task is created through the proved Start and existing launch routes."""

import asyncio
import json
import logging
import os
import shutil
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import get_args
from unittest.mock import Mock
from uuid import UUID, uuid4

import pytest
import yaml

from cowork.api.v1.endpoints import coding
from cowork.coding import service as coding_service
from cowork.coding.contracts import PermissionMode, SessionCreateRequest, SessionStatus
from cowork.coding.engines import codex_skills
from cowork.coding.engines.base import SteerOutcome
from cowork.coding.project_models import LocalFolderResource, RepositoryResource
from cowork.coding import service_turns, skill_runtime
from cowork.coding.workspace import WorkspaceManager
from cowork.common.settings import runtime_credential, user_settings
from cowork.common.structured_logging import make_formatter
from cowork.db import session as db_session
from cowork.db.scoped import LOCAL_SCOPE
from cowork.factory import engine_launch, launches, team_guidance
from cowork.factory.contract import FACTORY_WORK_ITEMS_PATH, GO_CHECK_PATH, LAUNCH_FAILED_PATH, GoCheckRequest
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.events import ReasonData, SessionEnded
from cowork.factory.go_records import GoPick, engine_task_mode
from cowork.factory.kind_pick_contract import FACTORY_START_PREFILL_PATH
from cowork.factory.library import store_library_folder
from cowork.factory.memory_versions import save_standard
from cowork.factory.models import AskRow, FactoryLaunchCancellation, FactoryWorkItemRow, KindOfWorkRow
from cowork.factory.records import read_interventions, read_session_record
from cowork.factory.session_rows import read_session_state
from cowork.factory.snapshot import read_factory_state
from cowork.factory.starter_skills import FACTORY_SKILL_SLUGS, starter_skill_names
from cowork.factory.work_item_contracts import NO_CODE_AGENTS, FlowAgent
from cowork.factory.work_items import get_work_item
from cowork.factory.write_path import read_transaction, write_transaction, writer_lock
from cowork.harnesses.memory.registry import StandardSlot
from cowork.models.project import Project
from cowork.services.skills import SkillService
from tests.factory.test_launch_go import BEARER, DESKTOP, OWNER, WINDOW, check, skill_switches  # noqa: F401 - the fixture
from tests.factory.test_handoff_answers import _gate
from tests.factory import test_start_box
from tests.factory.test_start_box import START
from tests.factory.test_team_skill_layer import NOTES, START_WORK, commit_start_work
from tests.test_coding_skill_library import repository
from tests.factory.test_worktrees import git, make_repository, snapshot
from tests.support.coding.service_fakes import CREDS, FakeEngine, FakeSession, service_with, wait_for_status, wait_for_steerable_turn


# Use the same HTTP and Start fixtures as the desktop launcher tests.
api = test_start_box.api
body = test_start_box.body


def _serve_local_engine(*, factory_home, tmp_path, monkeypatch, test_key: bool):
    """Code's desktop service on a fake Codex engine. With ``test_key``, every turn runs with CREDS. Without it, a
    turn's key comes from the stored settings and the credential the desktop pushes, as on the desktop."""
    monkeypatch.setattr(db_session.settings.database, "uri", factory_home.db_uri)
    engine = FakeEngine()
    engine.id = "codex"
    service = service_with(tmp_path, engine, factory_db_uri=factory_home.db_uri)
    settings = SimpleNamespace(coding_agent_engine="codex", coding_agent_model="gpt")
    monkeypatch.setattr(coding, "_service", lambda: service)
    monkeypatch.setattr(coding, "_settings", lambda *_: settings)
    monkeypatch.setattr(coding, "_model_levels", lambda _: None)
    monkeypatch.setattr(coding_service, "get_coding_service", lambda: service)
    if test_key:
        monkeypatch.setattr(coding, "_credentials", lambda *_: CREDS)
        monkeypatch.setattr(user_settings, "get_user_settings", lambda *_: settings)
    yield service, engine
    service.close_all()


@pytest.fixture
def local_engine(api, factory_home, tmp_path, monkeypatch, native_windows_factory_listener):
    yield from _serve_local_engine(factory_home=factory_home, tmp_path=tmp_path, monkeypatch=monkeypatch, test_key=True)


@pytest.fixture
def local_engine_with_desktop_key(api, factory_home, tmp_path, monkeypatch, native_windows_factory_listener):
    """local_engine, where a turn's MindsHub key is the one the desktop pushed, and none until it pushes one."""
    runtime_credential.clear_minds_credential()
    try:
        yield from _serve_local_engine(factory_home=factory_home, tmp_path=tmp_path, monkeypatch=monkeypatch,
                                       test_key=False)
    finally:
        runtime_credential.clear_minds_credential()


async def _start(*, client, body, effort="ultra", model="gpt"):
    body = {**body, "pick": {"harness": "codex_engine", "model": model, "effort": effort, "ultracode": False}}
    response = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=body)
    assert response.status_code == 201, response.text
    return response.json()


@pytest.mark.parametrize(("agent", "own_skill"), [("build", "kickoff-ticket"), ("review", "review-own-pr")])
def test_code_writing_agent_snapshot_pins_only_its_starter_bundle(agent, own_skill, tmp_path, monkeypatch):
    resolver = service_with(tmp_path, FakeEngine()).skill_runtime
    expected = {"small-fix", own_skill, "cowork-review", "findings-format", "work-item-format"}
    packaged = tmp_path / "packaged"
    for name in expected:
        shutil.copytree(skill_runtime.BUILTIN_SKILLS_DIR / name, packaged / name)
    monkeypatch.setattr(skill_runtime, "BUILTIN_SKILLS_DIR", packaged)

    session_id = str(uuid4())
    names = starter_skill_names("small_fix", agent)
    resolution = resolver.resolve(session_id, None, factory_skill_names=names)
    [root] = map(Path, resolution.roots)
    assert {folder.name for folder in root.iterdir()} == expected | {"bundle.json"}
    assert {item.name for item in resolution.items} == expected
    assert all(item.version and item.content_hash and item.origin == "built_in" for item in resolution.items)
    assert [skill.layer for skill in resolver.factory_bundle(session_id).skills] == ["built_in"] * len(names)
    packaged_file = packaged / own_skill / "SKILL.md"
    pinned = packaged_file.read_bytes()
    packaged_file.unlink()
    assert (root / own_skill / "SKILL.md").read_bytes() == pinned

    # A second launch sees the broken package, and cannot publish a partial snapshot.
    second_id = str(uuid4())
    with pytest.raises(ValueError, match=own_skill):
        resolver.resolve(second_id, None, factory_skill_names=names)
    assert not (resolver.snapshots / second_id).exists()
    assert not (resolver.snapshots / f".{second_id}.next").exists()


def test_each_engine_agent_starts_in_the_mode_its_work_needs():
    """Plan mode's instructions keep a model from calling Cowork's tools, so an
    agent that writes no code reads in build mode, Read only in every Project
    mode; one that writes code plans first."""
    assert {agent: engine_launch.codex_task_mode(agent) for agent in get_args(FlowAgent)} == {
        "start_work": "build", "answer": "build", "pr_review": "build", "coordinator": "build",
        "build": "plan", "review": "plan", "debug": "plan",
        # A sub-session follows no plan of its own.
        "sub_session": "build",
    }
    for agent in NO_CODE_AGENTS:
        for mode in PermissionMode:
            for ask_first in (False, True):
                pick = GoPick(flow_agent=agent, harness="codex_engine", mode="manual", engine_permission_mode=mode, ask_first=ask_first)
                assert engine_task_mode(pick=pick, project_mode=mode) == PermissionMode.read_only


@pytest.mark.parametrize("mode", list(PermissionMode))
@pytest.mark.parametrize("ask_first", [False, True])
def test_an_engine_sub_session_reads_only_unless_its_parent_may_write(mode, ask_first):
    pick = GoPick(flow_agent="sub_session", harness="codex_engine", mode="manual", engine_permission_mode=mode,
                  ask_first=ask_first)
    assert engine_task_mode(pick=pick, project_mode=mode, may_write=False) == PermissionMode.read_only
    writer = pick.model_copy(update={"flow_agent": "build"})
    assert (engine_task_mode(pick=pick, project_mode=mode, may_write=True)
            == engine_task_mode(pick=writer, project_mode=mode))


async def _prepare(*, client, receipt, session_id, flow_agent="start_work"):
    response = await client.post("/api/v1/factory/worktrees", headers=WINDOW, json={
        "work_item_id": receipt["id"], "session_id": session_id, "flow_agent": flow_agent, "env": {},
    })
    assert response.status_code == 200, response.text
    return [Path(entry["path"]) for entry in response.json()["worktrees"]]


def _go(*, receipt, session_id):
    return {
        "ask_id": receipt["proposal_ask_id"], "session_id": session_id, "harness": "codex_engine",
        "telemetry": "cowork", "harness_version": None,
    }


def test_internal_engine_request_requires_a_canonical_session_uuid(factory_home, monkeypatch):
    session_id = "60b629b5-87f1-4dfd-abbc-4af5aa06c36e"
    request = GoCheckRequest.model_validate(_go(receipt={"proposal_ask_id": "opening"}, session_id=session_id))
    files = Mock(side_effect=AssertionError("An invalid session reached launch preparation"))
    monkeypatch.setattr(engine_launch, "reinstall_mcp_shim_if_missing", files)
    for invalid in [session_id.upper(), str(UUID(session_id, version=1)), "old-label"]:
        # A model copy made by an internal caller has not passed the HTTP field validator.
        with pytest.raises(launches.GoRefused) as refusal:
            engine_launch.launch_engine(db_uri=factory_home.db_uri, request=request.model_copy(update={"session_id": invalid}),
                                        create_task=Mock(), deadline=float("inf"))
        assert (refusal.value.status_code, refusal.value.detail) == (404, "go_not_found")
    files.assert_not_called()


async def test_hosted_start_hands_a_general_item_to_an_engine_answer(api, body, local_engine, factory_home):
    service, engine = local_engine
    (factory_home.home / "projects" / "alpha").mkdir(parents=True, exist_ok=True)
    first, answer_id = str(uuid4()), str(uuid4())
    async with api as client:
        created = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={**body, "work_kind": "general"})
        assert created.status_code == 201, created.text
        receipt = created.json()
        work = FACTORY_WORK_ITEMS_PATH + "/" + receipt["id"]
        started = await check(client, session_id=first, ask_id=receipt["proposal_ask_id"])
        assert started.status_code == 200, started.text
        ask_id = await _gate(client, receipt["id"])
        [(seq,)] = factory_home.rows(sql="SELECT opened_seq FROM asks WHERE ask_id = ?", parameters=(ask_id,))
        line = "Answer the question. Read it with work_item_get."
        approved = await client.post(f"/api/v1/factory/asks/{ask_id}/answer", headers=START, json={
            "decision": "start", "opened_seq": seq, "start_line": line,
            "pick": {"harness": "codex_engine", "model": "gpt", "effort": None, "ultracode": False},
        })
        assert approved.status_code == 200, approved.text
        recover = work + "/launch-opening"
        assert (await client.get(recover, headers=BEARER)).status_code == 403
        assert (await client.get(recover, headers=START, params={"ask_id": "unrelated"})).status_code == 404
        opening = (await client.get(recover, headers=START)).json()
        assert (opening["ask_id"], opening["flow_agent"], opening["state"], opening["start_line"]) == (
            ask_id, "answer", "approved", line,
        )
        await _prepare(client=client, receipt=receipt, session_id=answer_id, flow_agent="answer")
        for kind, text in (("writing", "Write full sentences."), ("coding", "Prefer typed models.")):
            save_standard(db_uri=factory_home.db_uri, owner=OWNER, kind=StandardSlot(kind), text=text, source_name=None)
        go = {**_go(receipt=receipt, session_id=answer_id), "ask_id": ask_id, "expected_opened_seq": seq}
        started = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=go)
        assert started.status_code == 200, started.text
        # The engine reads its standards in its instructions, so the answer's memory.md holds none.
        assert started.json()["memory_md"] == ""
        # Its runtime grants the project's Library images/ itself, so the answer names no folder for desktop main.
        assert "read_folders" not in started.json()
        task = await asyncio.to_thread(wait_for_status, service, answer_id, SessionStatus.completed)
        assert (task.task_mode, task.permission_mode.value, task.factory_reads_only) == ("build", "read_only", True)
        assert engine.configs[0].factory_mcp.name == "cowork"
        images = store_library_folder(db_uri=factory_home.db_uri) / body["project_id"] / "images"
        assert engine.configs[0].read_folders == (os.path.realpath(images),)
        # The answer agent takes the writing standard alone.
        assert "## Writing register\nWrite full sentences." in engine.configs[0].developer_instructions
        assert "Prefer typed models." not in engine.configs[0].developer_instructions
        record = read_session_record(db_uri=factory_home.db_uri, session_id=answer_id)
        assert (record.started_by, record.flow_agent, record.attempt, record.redo_of) == ("flow_step", "answer", 1, None)
        used = (await client.get(recover, headers=START, params={"ask_id": ask_id})).json()
        assert (used["state"], used["session_id"]) == ("used", answer_id)
        duplicate = await client.post(GO_CHECK_PATH, headers=DESKTOP, json={**go, "session_id": str(uuid4())})
        assert (duplicate.status_code, duplicate.json()["detail"]) == (409, "go_used")


@pytest.mark.parametrize("shown", [None, "full_access"])
@pytest.mark.parametrize(("kind", "agent"), [("small_fix", "start_work"), ("pr_review", "pr_review"), ("general", "answer")])
async def test_an_agent_that_writes_no_code_runs_read_only_on_a_full_access_project(
    api, body, local_engine, factory_home, kind, agent, shown,
):
    """Start work, PR review and Answer write no code, so they run read only whatever mode their Project or
    their window holds."""
    service, engine = local_engine
    (factory_home.home / "projects" / "alpha").mkdir(parents=True, exist_ok=True)
    with write_transaction(db_uri=factory_home.db_uri) as session:
        project = session.get(Project, UUID(body["project_id"]))
        project.code_permission_mode = "full_access"
        session.add(project)
    pick = {"harness": "codex_engine", "model": "gpt", "effort": None, "ultracode": False}
    if shown:
        pick["engine_permission_mode"] = shown
    session_id = str(uuid4())
    async with api as client:
        if agent == "answer":
            created = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={**body, "work_kind": kind})
            receipt = created.json()
            assert (await check(client, session_id=str(uuid4()), ask_id=receipt["proposal_ask_id"])).status_code == 200
            ask_id = await _gate(client, receipt["id"])
            [(seq,)] = factory_home.rows(sql="SELECT opened_seq FROM asks WHERE ask_id = ?", parameters=(ask_id,))
            approved = await client.post(f"/api/v1/factory/asks/{ask_id}/answer", headers=START, json={
                "decision": "start", "opened_seq": seq, "pick": pick,
            })
            assert approved.status_code == 200, approved.text
            go = {**_go(receipt=receipt, session_id=session_id), "ask_id": ask_id, "expected_opened_seq": seq}
        else:
            response = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={**body, "work_kind": kind, "pick": pick})
            assert response.status_code == 201, response.text
            receipt = response.json()
            go = _go(receipt=receipt, session_id=session_id)
        await _prepare(client=client, receipt=receipt, session_id=session_id, flow_agent=agent)
        started = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=go)
        assert started.status_code == 200, started.text
        assert started.json()["flow_agent"] == agent
        task = await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed)
    assert (task.task_mode, task.permission_mode.value) == ("build", "read_only")
    assert (engine.configs[-1].task_mode, engine.configs[-1].permission_mode.value) == ("build", "read_only")


@pytest.mark.parametrize(("kind", "edits", "runtime_model", "runtime_effort"), [
    ("general", {}, "project-model", "high"),
    ("tests", {"model": "edited-model"}, "edited-model", "medium"),
    ("general", {"model": None}, "gpt", "high"),
    ("general", {"effort": None}, "project-model", None),
    ("general", {"model": None, "effort": None}, "gpt", None),
])
async def test_engine_runs_the_approved_start_pick(
    api, body, local_engine, factory_home, kind, edits, runtime_model, runtime_effort,
):
    service, _ = local_engine
    session_id = str(uuid4())
    (factory_home.home / "projects" / "alpha").mkdir(parents=True, exist_ok=True)
    with write_transaction(db_uri=factory_home.db_uri) as session:
        project = session.get(Project, UUID(body["project_id"]))
        project.code_default_model = "project-model"
        project.code_default_reasoning_effort = "high"
        session.add(project)
    async with api as client:
        response = await client.get(FACTORY_START_PREFILL_PATH, headers=START, params={
            "work_kind": kind, "project_id": body["project_id"], "harness": "codex_engine",
        })
        assert response.status_code == 200, response.text
        opening = response.json()
        source = "kind_of_work_table" if kind == "tests" else "project_default"
        assert opening["prefill_source"] == source
        pick = {key: opening["prefill"][key] for key in ("harness", "model", "effort", "ultracode")}
        pick.update(edits)
        response = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={
            **body, "work_kind": kind, "opening": opening, "pick": pick,
        })
        assert response.status_code == 201, response.text
        receipt = response.json()
        await _prepare(client=client, receipt=receipt, session_id=session_id)
        go = {**_go(receipt=receipt, session_id=session_id), "shell_effort_override": "low"}
        response = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=go)
        assert response.status_code == 200, response.text
        assert (response.json()["model"], response.json()["effort"]) == (pick["model"], pick["effort"])
        task = await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed)
        assert (task.model, task.reasoning_effort) == (runtime_model, runtime_effort)
    record = read_session_record(db_uri=factory_home.db_uri, session_id=session_id)
    assert (record.launch.prefill_source, record.launch.prefill.model_dump()) == (source, opening["prefill"])
    assert record.launch.took == ("own_pick" if edits else "prefill")
    # The work item starts in its kind's row's mode, Auto for Tests and Manual for General as shipped. The opening
    # reports that mode, and the launch records the mode the work item is in, which no Start picks.
    starts_in = "auto" if kind == "tests" else "manual"
    assert opening["prefill"]["mode"] == starts_in
    assert get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=receipt["id"]).mode == starts_in
    assert record.launch.launched.model_dump() == {**opening["prefill"], **edits, "mode": starts_in}


@pytest.mark.parametrize("repo_count", [0, 2])
async def test_engine_launch_runs_in_its_prepared_folders_and_direct_code_stays_direct(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources, repo_count, owned_logger,
):
    service, engine = local_engine
    slot_log = owned_logger("cowork.harnesses.memory.adapter", level=logging.WARNING)
    repo_paths = []
    for name in ("frontend", "backend")[:repo_count]:
        repo = make_repository(tmp_path, name)
        add_work_item_project_resources(RepositoryResource(
            id=name, name=name, source_url=f"https://github.com/example/{name}", local_path=str(repo),
            default_branch="staging",
        ))
        repo_paths.append((repo, snapshot(repo)))
    project_folder = factory_home.home / "projects" / "alpha"
    project_folder.mkdir(parents=True, exist_ok=True)
    slot = project_folder / ".anton" / "memory" / "rules.md"
    slot.parent.mkdir(parents=True)
    slot.write_text("## Never\n- Never push unreviewed changes.\n")
    invalid_slot = slot.with_name("lessons.md")
    invalid_slot.write_bytes(b"\xff")
    session_id = str(uuid4())
    async with api as client:
        receipt = await _start(client=client, body=body)
        go = _go(receipt=receipt, session_id=session_id)
        missing = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=go)
        assert (missing.status_code, missing.json()["detail"]) == (409, "engine_worktree_not_ready")
        paths = await _prepare(client=client, receipt=receipt, session_id=session_id)
        refused = await client.post(GO_CHECK_PATH, headers=WINDOW, json=go)
        assert refused.status_code == 403
        first, duplicate = sorted(await asyncio.gather(*(
            client.post(GO_CHECK_PATH, headers=DESKTOP, json=go) for _ in range(2)
        )), key=lambda r: r.status_code)
        assert first.status_code == 200, first.text
        assert (duplicate.status_code, duplicate.json()["detail"]) == (409, "go_used")
        launch = first.json()
        assert (launch["harness"], launch["launch_mode"], launch["session_id"]) == ("codex_engine", None, session_id)
        stale_release = await client.post("/api/v1/factory/worktrees/release", headers=WINDOW, json={"session_id": session_id})
        assert stale_release.status_code == 428
        assert all(path.is_dir() for path in paths)
        task = await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed)
        assert task.factory_owned and task.project_id == body["project_id"]
        assert {item.name for item in task.resolved_skills} == {
            "small-fix", "start-work", "findings-format", "work-item-format",
        }
        assert (task.task_mode, task.permission_mode.value, task.reasoning_effort, task.factory_reads_only) == (
            "build", "read_only", "ultra", True,
        )
        assert [Path(task.workspace_path), *map(Path, task.additional_dirs)] == paths
        assert "Never push unreviewed changes." in engine.configs[0].developer_instructions
        # The agent's frame opens the developer instructions, before the session's own and the memory.
        instructions = engine.configs[0].developer_instructions
        assert instructions.startswith("You are the Plan agent on work item ")
        assert "Your job skill is start-work." in instructions
        assert instructions.index("Your job skill is") < instructions.index("Never push unreviewed changes.")
        assert invalid_slot.read_bytes() == b"\xff"
        diagnostics = [json.loads(line) for line in slot_log.output().splitlines()]
        assert any(event.get("message") == "Skipping memory slot with invalid UTF-8"
                   and event.get("slot") == "lessons.md" for event in diagnostics)
        assert "call memory_propose once" in engine.configs[0].developer_instructions
        assert engine.opened_workspaces == [str(paths[0])]
        # With no repository, the Project's folder sits in the Cowork home, so the agent gets a private folder.
        assert list(engine.configs[0].factory_workspaces) == [str(path) for path in paths]
        assert (engine.configs[0].factory_mcp.name, engine.configs[0].task_mode) == ("cowork", "build")
        for path, (repo, before) in zip(paths, repo_paths, strict=bool(repo_count)):
            assert git(path, "branch", "--show-current") == ""
            assert git(path, "rev-parse", "HEAD") == git(repo, "rev-parse", "staging")
            assert snapshot(repo) == before
        if not repo_count:
            assert paths == [factory_home.home / "factory" / "worktrees" / "workspaces" / session_id / "private"]
            assert list(project_folder.iterdir()) == [project_folder / ".anton"]
        record = read_session_record(db_uri=factory_home.db_uri, session_id=session_id)
        assert (record.started_by, record.agent, record.flow_agent, record.attempt) == ("user", "codex_engine", "start_work", 1)
        assert record.launch.launched.effort == "ultra"
        item = get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=receipt["id"])
        assert item.session_ids == [session_id]
        assert [(p.session_id, p.text) for p in item.prompts] == [(session_id, launch["start_line"])]
        prompt = service.store.events_after(session_id, after=0)[0]
        assert prompt.text == launch["start_line"]
        assert [e.kind for e in events_after(db_uri=factory_home.db_uri, after=0) if e.session_id == session_id][0] == "session.launching"

        direct_folder = make_repository(tmp_path, "direct")
        direct = await client.post("/api/v1/coding/sessions", headers=WINDOW, json={
            "path": str(direct_folder), "prompt": "Read this folder", "task_mode": "plan", "factory_owned": True,
        })
        assert direct.status_code == 200, direct.text
        direct_id = direct.json()["id"]
        direct_task = await asyncio.to_thread(wait_for_status, service, direct_id, SessionStatus.completed)
        assert not direct_task.factory_owned and engine.configs[-1].factory_mcp is None
        assert "memory_propose" not in (engine.configs[-1].developer_instructions or "")
        assert not FACTORY_SKILL_SLUGS.intersection(item.name for item in direct_task.resolved_skills)
        listed = (await client.get("/api/v1/coding/sessions", headers=BEARER)).json()["items"]
        assert {s["id"]: s["factory_owned"] for s in listed} == {session_id: True, direct_id: False}
        detailed = (await client.get(f"/api/v1/coding/sessions/{session_id}", headers=BEARER)).json()
        assert detailed["factory_owned"] is True
        fork = await client.post(f"/api/v1/coding/sessions/{direct_id}/fork", headers=WINDOW)
        assert fork.status_code == 200, fork.text
        assert fork.json()["factory_owned"] is False
        outsiders = {direct_id, fork.json()["id"]}
        if repo_count:
            copied = await client.post(f"/api/v1/coding/sessions/{session_id}/fork", headers=WINDOW)
            assert copied.status_code == 200, copied.text
            assert copied.json()["factory_owned"] is False
            child_id = copied.json()["id"]
            continued = await client.post(f"/api/v1/coding/sessions/{child_id}/turns", headers=WINDOW,
                                          json={"prompt": "Read the fork"})
            assert continued.status_code == 200, continued.text
            child = await asyncio.to_thread(wait_for_status, service, child_id, SessionStatus.completed)
            assert child.resolved_skills == task.resolved_skills
            assert engine.configs[-1].factory_mcp is None
            outsiders.add(child_id)
        cursors = factory_home.rows(sql="SELECT session_id FROM engine_adapter_cursor")
        assert outsiders.isdisjoint(session_id for (session_id,) in cursors)
        assert not any(row.session_id in outsiders for row in events_after(db_uri=factory_home.db_uri, after=0))


@pytest.mark.parametrize("effort", ["none", "max", "ultra"])
async def test_an_engine_start_takes_a_level_its_model_advertises(api, body, local_engine, factory_home, monkeypatch, effort):
    """The reopened card and the approved launch keep the model's advertised effort."""
    service, _ = local_engine
    catalog = SimpleNamespace(ids=["gpt"], efforts={"gpt": {"efforts": ["none", "max", "ultra"]}})
    monkeypatch.setattr("cowork.factory.kind_of_work.cached_minds_models", lambda url, *, api_key: catalog)
    monkeypatch.setattr(coding, "_model_levels", lambda _: catalog)
    (factory_home.home / "projects" / "alpha").mkdir(parents=True)
    pick = {"harness": "codex_engine", "model": "gpt", "effort": effort, "ultracode": False}
    with write_transaction(db_uri=factory_home.db_uri) as session:
        session.add(KindOfWorkRow(
            id=str(uuid4()), owner_user_id=OWNER, project_id=body["project_id"], work_kind="docs", harness="codex_engine",
            model="gpt", effort=effort, ultracode=False, mode="manual",
        ))
    async with api as client:
        receipt = await _start(client=client, body=body, effort=effort)
        ask = receipt["proposal_ask_id"]
        status_path = f"{FACTORY_WORK_ITEMS_PATH}/{receipt['id']}/first-start"
        approved = (await client.get(status_path, headers=START)).json()
        assert (approved["state"], approved["pick"]) == ("approved", pick)
        # A changed Draft kind reopens the card on the new kind's opening, this project's Docs pick.
        changed = await client.patch(f"{FACTORY_WORK_ITEMS_PATH}/{receipt['id']}", headers=START, json={"work_kind": "docs"})
        assert changed.status_code == 200, changed.text
        (card,) = read_factory_state(db_uri=factory_home.db_uri).open_asks
        assert (card.ask_id, card.proposal.harness, card.proposal.effort) == (ask, "codex_engine", effort)
        opening = (await client.get(status_path, headers=START)).json()
        assert (opening["state"], opening["work_kind"], opening["pick"]) == ("open", "docs", pick)
        assert opening["opening"]["prefill_source"] == "kind_of_work_table"
        answer = {"decision": "start", "opened_seq": opening["opened_seq"], "pick": pick, "memory_level": None}
        answered = await client.post(f"/api/v1/factory/asks/{ask}/answer", headers=START, json=answer)
        assert answered.status_code == 200, answered.text
        session_id = str(uuid4())
        await _prepare(client=client, receipt=receipt, session_id=session_id)
        launch = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt=receipt, session_id=session_id))
        assert launch.status_code == 200, launch.text
        assert (launch.json()["harness"], launch.json()["effort"]) == ("codex_engine", effort)
        task = await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed)
        assert task.reasoning_effort == effort
    record = read_session_record(db_uri=factory_home.db_uri, session_id=session_id)
    assert (record.launch.prefill.effort, record.launch.launched.effort) == (effort, effort)


async def test_missing_engine_starter_refuses_before_creation_and_allows_the_go_after_repair(
    api, body, local_engine, factory_home, tmp_path, monkeypatch,
):
    service, engine = local_engine
    (factory_home.home / "projects" / "alpha").mkdir(parents=True)
    failed_id = str(uuid4())
    async with api as client:
        receipt = await _start(client=client, body=body)
        await _prepare(client=client, receipt=receipt, session_id=failed_id)
        failed_go = _go(receipt=receipt, session_id=failed_id)
        status_url = f"{FACTORY_WORK_ITEMS_PATH}/{receipt['id']}/first-start"
        with monkeypatch.context() as patch:
            patch.setattr(skill_runtime, "BUILTIN_SKILLS_DIR", tmp_path / "missing-starters")
            started = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=failed_go)
        assert (started.status_code, started.json()["detail"]) == (409, "skill_missing")
        opening = (await client.get(status_url, headers=START)).json()
        assert opening["state"] == "approved" and opening["session_id"] is None
        assert not service.list_sessions().items
        assert not engine.prompts and not engine.configs
        assert not (service.skill_runtime.snapshots / failed_id).exists()
        retried = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=failed_go)
        assert retried.status_code == 200, retried.text
        task = await asyncio.to_thread(wait_for_status, service, failed_id, SessionStatus.completed)
        assert {item.name for item in task.resolved_skills} == {
            "small-fix", "start-work", "findings-format", "work-item-format",
        }
        assert engine.prompts == [retried.json()["start_line"]]


async def test_an_engine_agent_resolves_its_skills_through_the_layers(api, body, local_engine, factory_home):
    service, engine = local_engine
    (factory_home.home / "projects" / "alpha").mkdir(parents=True)
    folder = SkillService(LOCAL_SCOPE).root / "start-work"
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text(
        '---\nname: start-work\ndescription: My Start work.\nmetadata:\n  cowork.builtin: "start-work"\n'
        '  cowork.steps: "design: Design (stop)"\n---\n'
        "My way to start.\n", encoding="utf-8",
    )
    session_id = str(uuid4())
    async with api as client:
        receipt = await _start(client=client, body=body)
        await _prepare(client=client, receipt=receipt, session_id=session_id)
        response = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt=receipt, session_id=session_id))
        assert response.status_code == 200, response.text
        assert response.json()["plugin_skills"] == []
        task = await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed)
    from cowork.factory.stage_steps import steps_for_session

    with read_transaction(db_uri=factory_home.db_uri) as db:
        assert [s.id for s in steps_for_session(session=db, session_id=session_id,
                                                flow_agent="start_work", work_kind="small_fix")] == [
            "draft", "ticket_draft", "design", "sign_off", "create_ticket",
        ]
    [start_work] = [item for item in task.resolved_skills if item.name == "start-work"]
    assert (start_work.id, start_work.origin, start_work.source_name) == ("factory:start-work", "personal", "Yours")
    copied = service.skill_runtime.snapshots / session_id / "start-work"
    assert "My way to start." in (copied / "SKILL.md").read_text(encoding="utf-8")
    assert (copied / "replaced" / "built-in.md").read_bytes() == (
        skill_runtime.BUILTIN_SKILLS_DIR / "start-work" / "SKILL.md"
    ).read_bytes()
    # The engine loads the user's skill as the bundle's own, and hides any other of its name.
    assert "start-work" in engine.configs[0].factory_skill_names


@pytest.mark.parametrize("damage", ["missing", "manifest", "skill_file", "task_roots"])
async def test_engine_reopen_and_agent_page_refuse_a_damaged_confirmed_pin(
    api, body, local_engine, factory_home, monkeypatch, damage,
):
    from cowork.coding.skill_layers import pinned_manifest
    from cowork.factory.skill_layer_contract import FACTORY_SESSION_SKILLS_PATH
    from cowork.factory.models import FactoryEventRow

    service, engine = local_engine
    (factory_home.home / "projects" / "alpha").mkdir(parents=True)
    monkeypatch.setattr(launches, "desktop_coding_root", lambda: service.store.root)
    monkeypatch.setattr(team_guidance, "desktop_coding_root", lambda: service.store.root)
    sid = str(uuid4())
    async with api as client:
        receipt = await _start(client=client, body=body)
        await _prepare(client=client, receipt=receipt, session_id=sid)
        launched = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt=receipt, session_id=sid))
        assert launched.status_code == 200, launched.text
        task = await asyncio.to_thread(wait_for_status, service, sid, SessionStatus.completed)
        snapshot = service.skill_runtime.snapshots / sid
        bundle, digest = pinned_manifest(snapshot)
        with read_transaction(db_uri=factory_home.db_uri) as db:
            assert db.get(FactoryEventRow, launched.json()["launch_seq"]).skill_bundle_digest == digest
        url = FACTORY_SESSION_SKILLS_PATH.format(session_id=sid)
        response = await client.get(url, headers=BEARER)
        assert [item["name"] for item in response.json()["skills"]] == [item.name for item in bundle.skills]

        service.runtimes.close_session(sid)
        before = len(engine.configs)
        if damage == "task_roots":
            task.skill_roots = [str(snapshot.parent)]
        elif damage == "missing":
            shutil.rmtree(snapshot)
        elif damage == "manifest":
            with (snapshot / "bundle.json").open("ab") as f:
                f.write(b" ")
        else:
            (snapshot / bundle.skills[0].name / "SKILL.md").write_text("edited role")
        if damage != "task_roots":
            refused = await client.get(url, headers=BEARER)
            assert (refused.status_code, refused.json()) == (409, {"detail": "skill_unavailable"})
        with pytest.raises((ValueError, FileNotFoundError)):
            await asyncio.to_thread(service.runtimes.open, task, CREDS)
        assert len(engine.configs) == before


def _codex_lists(*, root: Path) -> set[str]:
    """The skills a Codex ``skills/list`` finds under ``root``: a ``SKILL.md`` without both a ``name`` and a
    ``description`` is skipped as invalid, as Codex documents."""
    found = set()
    for document in root.glob("*/SKILL.md"):
        frontmatter = yaml.safe_load(document.read_text(encoding="utf-8").split("---\n")[1])
        if isinstance(frontmatter.get("name"), str) and str(frontmatter.get("description") or "").strip():
            found.add(frontmatter["name"])
    return found


async def test_an_engine_agents_thin_skill_without_a_description_is_listed_under_its_name(
    api, body, local_engine, factory_home,
):
    """A thin override that leaves out the name and description takes the slug and the built-in's description, so
    Codex lists it, rather than skipping it and hiding every other skill of the name."""
    service, engine = local_engine
    (factory_home.home / "projects" / "alpha").mkdir(parents=True)
    folder = SkillService(LOCAL_SCOPE).root / "start-work"
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text(
        '---\nmetadata:\n  cowork.builtin: "start-work"\n---\nFollow `replaced/built-in.md`, and say hello.\n',
        encoding="utf-8",
    )
    session_id = str(uuid4())
    async with api as client:
        receipt = await _start(client=client, body=body)
        await _prepare(client=client, receipt=receipt, session_id=session_id)
        response = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt=receipt, session_id=session_id))
        assert response.status_code == 200, response.text
        await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed)
    [root] = engine.configs[0].skill_roots
    assert {"start-work", "findings-format", "work-item-format"} <= _codex_lists(root=Path(root))
    assert "say hello" in (Path(root) / "start-work" / "SKILL.md").read_text(encoding="utf-8")


async def test_an_engine_agent_lists_only_its_bundle_though_a_winner_holds_a_nested_skill(
    api, body, local_engine, factory_home, tmp_path,
):
    """A winner's folder travels whole, with a ``SKILL.md`` nested in it that claims no name. Codex discovers that
    one too, so the task's skill policy hides it, and the agent lists its bundle alone, as Claude Code's plugin
    does."""
    service, engine = local_engine
    (factory_home.home / "projects" / "alpha").mkdir(parents=True)
    folder = SkillService(LOCAL_SCOPE).root / "start-work"
    (folder / "examples" / "lint-only").mkdir(parents=True)
    (folder / "SKILL.md").write_text(
        '---\nname: start-work\ndescription: My Start work.\nmetadata:\n  cowork.builtin: "start-work"\n---\n'
        "My way to start. See examples/lint-only.\n", encoding="utf-8",
    )
    (folder / "examples" / "lint-only" / "SKILL.md").write_text(
        "---\nname: lint-only\ndescription: Lint only.\n---\nLint, then stop.\n", encoding="utf-8",
    )
    session_id = str(uuid4())
    async with api as client:
        receipt = await _start(client=client, body=body)
        await _prepare(client=client, receipt=receipt, session_id=session_id)
        response = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt=receipt, session_id=session_id))
        assert response.status_code == 200, response.text
        await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed)
    config = engine.configs[0]
    [root] = config.skill_roots
    nested = Path(root) / "start-work" / "examples" / "lint-only" / "SKILL.md"
    assert nested.is_file()
    # The policy as the Codex engine builds it at its start (``CodexEngine``), over every SKILL.md it would list.
    allowed = frozenset((Path(root) / slug / "SKILL.md").resolve() for slug in config.factory_skill_names)
    (tmp_path / "codex").mkdir()
    policy = codex_skills.NativeSkillPolicy(
        tmp_path / "codex", tmp_path / "profile", tmp_path, allowed,
        bundled_names=frozenset(config.factory_skill_names),
    )
    found = [
        SimpleNamespace(name=yaml.safe_load(document.read_text(encoding="utf-8").split("---\n")[1])["name"],
                        path=SimpleNamespace(root=str(document)))
        for document in sorted(Path(root).rglob("SKILL.md"))
    ]
    codex = Mock()
    codex.request.return_value = SimpleNamespace(data=[SimpleNamespace(skills=found)])
    policy.refresh(codex)
    assert policy.hidden == {nested}
    assert {skill.name for skill in found if Path(skill.path.root) not in policy.hidden} == set(
        config.factory_skill_names,
    )


async def test_an_engine_agent_bundles_the_operators_managed_skill(
    api, body, local_engine, factory_home, managed_dir, skill_switches,
):
    """The operator's claiming skill wins over the user's own of the name, which the Skills library hides."""
    service, engine = local_engine
    (factory_home.home / "projects" / "alpha").mkdir(parents=True)
    for root, who in ((managed_dir.skills_dir, "operator"), (SkillService(LOCAL_SCOPE).root, "user")):
        folder = root / "start-work"
        folder.mkdir(parents=True)
        (folder / "SKILL.md").write_text(
            f'---\nname: start-work\ndescription: The {who}\'s Start work.\nmetadata:\n  cowork.builtin: "start-work"\n'
            f"---\nThe {who}'s way to start.\n", encoding="utf-8",
        )
    session_id = str(uuid4())
    async with api as client:
        receipt = await _start(client=client, body=body)
        await _prepare(client=client, receipt=receipt, session_id=session_id)
        response = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt=receipt, session_id=session_id))
        assert response.status_code == 200, response.text
        task = await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed)
    [start_work] = [item for item in task.resolved_skills if item.name == "start-work"]
    assert (start_work.origin, start_work.source_name) == ("team", "Managed")
    snapshot = service.skill_runtime.snapshots / session_id
    assert "The operator's way to start." in (snapshot / "start-work" / "SKILL.md").read_text(encoding="utf-8")
    [entry] = [skill for skill in service.skill_runtime.factory_bundle(session_id).skills if skill.name == "start-work"]
    assert (entry.layer, entry.replaced) == ("managed", ["built_in"])


async def test_an_engine_agent_bundles_the_teams_claiming_skill_and_still_skips_its_others(
    api, body, local_engine, factory_home, tmp_path, monkeypatch,
):
    """A team skill that claims one of the agent's names wins through the team layer, at the source's applied
    revision. The Project's other team skills stay out of a Factory task, as before."""
    service, engine = local_engine
    (factory_home.home / "projects" / "alpha").mkdir(parents=True)
    # The engine's Code store is the desktop's, where the go reads the team's sources.
    monkeypatch.setattr(launches, "desktop_coding_root", lambda: service.skill_library.root.parent)
    monkeypatch.setattr(team_guidance, "desktop_coding_root", lambda: service.skill_library.root.parent)
    repo = repository(tmp_path, "team-skills")
    commit_start_work(repo, body="The team's way, one.")
    (repo / "skills" / "notes").mkdir()
    (repo / "skills" / "notes" / "SKILL.md").write_text(
        "---\nname: notes\ndescription: Notes.\n---\nTake notes.\n", encoding="utf-8",
    )
    git(repo, "add", ".")
    git(repo, "commit", "-m", "notes")
    source = service.skill_library.add(str(repo), git(repo, "branch", "--show-current"), "Team standards")
    service.skill_library.set_project_items(body["project_id"], source.id, [START_WORK, NOTES])
    session_id = str(uuid4())
    async with api as client:
        receipt = await _start(client=client, body=body)
        await _prepare(client=client, receipt=receipt, session_id=session_id)
        response = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt=receipt, session_id=session_id))
        assert response.status_code == 200, response.text
        task = await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed)
    [start_work] = [item for item in task.resolved_skills if item.name == "start-work"]
    assert (start_work.id, start_work.origin, start_work.source_id, start_work.source_name, start_work.version) == (
        "factory:start-work", "team", source.id, "Team standards", git(repo, "rev-parse", "HEAD"),
    )
    assert "notes" not in {item.name for item in task.resolved_skills}
    snapshot = service.skill_runtime.snapshots / session_id
    assert "The team's way, one." in (snapshot / "start-work" / "SKILL.md").read_text(encoding="utf-8")
    assert (snapshot / "start-work" / "replaced" / "built-in.md").is_file()
    assert not (snapshot / "notes").exists()
    assert "start-work" in engine.configs[0].factory_skill_names


@pytest.mark.parametrize("gone", ["clone", "record"])
async def test_an_engine_agent_whose_team_source_is_gone_starts_with_the_built_in(
    api, body, local_engine, factory_home, tmp_path, monkeypatch, caplog, gone,
):
    """The go leaves out a switched-on source whose clone or record is gone, and so does the task's preparation,
    which also reads the Project's sources, so the agent starts with the next layer's skill and a warning rather
    than failing its start."""
    service, engine = local_engine
    (factory_home.home / "projects" / "alpha").mkdir(parents=True)
    monkeypatch.setattr(launches, "desktop_coding_root", lambda: service.skill_library.root.parent)
    monkeypatch.setattr(team_guidance, "desktop_coding_root", lambda: service.skill_library.root.parent)
    repo = repository(tmp_path, "team-skills")
    commit_start_work(repo, body="The team's way, one.")
    source = service.skill_library.add(str(repo), git(repo, "branch", "--show-current"), "Team standards")
    service.skill_library.set_project_items(body["project_id"], source.id, [START_WORK])
    if gone == "clone":
        shutil.rmtree(service.skill_library.store.get(source.id).cache_path)
    else:
        service.skill_library.store.delete(source.id)
    session_id = str(uuid4())
    with caplog.at_level(logging.WARNING):
        async with api as client:
            receipt = await _start(client=client, body=body)
            await _prepare(client=client, receipt=receipt, session_id=session_id)
            response = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt=receipt, session_id=session_id))
            assert response.status_code == 200, response.text
            task = await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed)
    [start_work] = [item for item in task.resolved_skills if item.name == "start-work"]
    assert (start_work.origin, start_work.source_id) == ("built_in", None)
    assert (service.skill_runtime.snapshots / session_id / "start-work" / "SKILL.md").read_bytes() == (
        skill_runtime.BUILTIN_SKILLS_DIR / "start-work" / "SKILL.md"
    ).read_bytes()
    logged, *_ = [record for record in caplog.records if record.name == team_guidance.__name__
                and getattr(record, "event", None) == "factory_team_source_unavailable"]
    # The JSON log line keeps only the fields ``EVENT_FIELDS`` names, so the source id must be one of them.
    line = json.loads(make_formatter().format(logged))
    assert (line["source_id"], line["error_class"]) == (source.id, "WorkspaceError" if gone == "clone" else "KeyError")


async def test_an_oversized_engine_skill_refuses_before_task_creation(
    api, body, local_engine, factory_home, caplog,
):
    service, engine = local_engine
    (factory_home.home / "projects" / "alpha").mkdir(parents=True)
    folder = SkillService(LOCAL_SCOPE).root / "start-work"
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text(
        '---\nname: start-work\ndescription: My Start work.\nmetadata:\n  cowork.builtin: "start-work"\n---\n'
        "My way to start.\n", encoding="utf-8",
    )
    with (folder / "data.bin").open("wb") as stream:
        stream.truncate(8 * 1024 * 1024 + 1)
    session_id = str(uuid4())
    async with api as client:
        receipt = await _start(client=client, body=body)
        await _prepare(client=client, receipt=receipt, session_id=session_id)
        with caplog.at_level(logging.WARNING):
            started = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt=receipt, session_id=session_id))
            assert (started.status_code, started.json()["detail"]) == (409, "skill_unavailable")
        opening = (await client.get(f"{FACTORY_WORK_ITEMS_PATH}/{receipt['id']}/first-start", headers=START)).json()
    [logged] = [record for record in caplog.records if getattr(record, "event", None) == "factory_skill_unavailable"]
    # The JSON log line keeps only the fields ``EVENT_FIELDS`` names, so the skill and its layer must be among them.
    line = json.loads(make_formatter().format(logged))
    assert (line["session_id"], line["skill"], line["layer"], line["error_class"]) == (
        session_id, "start-work", "yours", "SnapshotTooLarge",
    )
    assert opening["state"] == "approved" and opening["session_id"] is None
    assert not service.list_sessions().items and not engine.configs
    assert not (service.skill_runtime.snapshots / session_id).exists()
    failed = [event for event in events_after(db_uri=factory_home.db_uri, after=0)
              if event.session_id == session_id and event.kind == "session.ended"]
    assert not failed


async def test_an_engine_go_whose_catalog_of_team_sources_cant_be_read_refuses_and_starts_nothing(
    api, body, local_engine, factory_home, tmp_path, monkeypatch, caplog,
):
    """The task's preparation reads the same catalog, so a yes would only fail the start after the go was used. The
    go refuses before any write instead, with a code of its own, and the go's card stays answered for a click once
    the catalog is fixed."""
    service, engine = local_engine
    (factory_home.home / "projects" / "alpha").mkdir(parents=True)
    monkeypatch.setattr(launches, "desktop_coding_root", lambda: service.skill_library.root.parent)
    monkeypatch.setattr(team_guidance, "desktop_coding_root", lambda: service.skill_library.root.parent)
    repo = repository(tmp_path, "team-skills")
    commit_start_work(repo, body="The team's way, one.")
    source = service.skill_library.add(str(repo), git(repo, "branch", "--show-current"), "Team standards")
    service.skill_library.set_project_items(body["project_id"], source.id, [START_WORK])
    session_id = str(uuid4())
    async with api as client:
        receipt = await _start(client=client, body=body)
        await _prepare(client=client, receipt=receipt, session_id=session_id)
        service.skill_library.store.path.write_text('{"schema_version": 2, "items": []}\n', encoding="utf-8")
        response = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt=receipt, session_id=session_id))
        opening = (await client.get(f"{FACTORY_WORK_ITEMS_PATH}/{receipt['id']}/first-start", headers=START)).json()
    assert (response.status_code, response.json()) == (409, {"detail": "team_sources_unreadable"})
    assert opening["session_id"] is None
    assert not service.list_sessions().items and not engine.configs
    assert not [event for event in events_after(db_uri=factory_home.db_uri, after=0) if event.session_id == session_id]
    [logged] = [record for record in caplog.records if getattr(record, "event", None) == "factory_team_sources_unreadable"]
    assert logged.error_class == "ValueError"


async def test_failed_launch_commit_cannot_run_unbound_and_same_go_can_retry(api, body, local_engine, factory_home, monkeypatch):
    service, engine = local_engine
    (factory_home.home / "projects" / "alpha").mkdir(parents=True)
    session_id = str(uuid4())

    def reject_commit(**_):
        raise RuntimeError("injected launch failure")

    async with api as client:
        receipt = await _start(client=client, body=body)
        go = _go(receipt=receipt, session_id=session_id)
        await _prepare(client=client, receipt=receipt, session_id=session_id)
        with monkeypatch.context() as patch:
            patch.setattr(engine_launch, "use_go_in_transaction", reject_commit)
            failed = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=go)
        assert (failed.status_code, failed.json()["detail"]) == (409, "engine_start_failed")
        assert not engine.opened.is_set() and not service.list_sessions().items
        status = (await client.get(f"{FACTORY_WORK_ITEMS_PATH}/{receipt['id']}/first-start", headers=START)).json()
        assert status["state"] == "approved" and status["session_id"] is None
        retry = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=go)
        assert retry.status_code == 200, retry.text
        await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed)


async def test_an_engine_start_that_fails_after_its_item_closed_keeps_the_go_answered(
    api, body, local_engine, factory_home, monkeypatch,
):
    """Thread start can fail after the go commits. When the work item closed meanwhile, no go on it can start, so
    the failure ends the launch and binds its cancellation, and the go's ask stays answered rather than reopening."""
    from cowork.factory import launch_routes

    service, engine = local_engine
    (factory_home.home / "projects" / "alpha").mkdir(parents=True)
    session_id = str(uuid4())

    def closing_creator(*, db_uri):
        def create_task(*, body, factory_workspace):
            factory_workspace.before_start("0" * 64)
            with write_transaction(db_uri=db_uri) as db:
                db.get(FactoryWorkItemRow, receipt["id"]).state = "dropped"
            raise RuntimeError("thread start failed")

        return create_task

    monkeypatch.setattr(launch_routes, "engine_task_creator", closing_creator)
    async with api as client:
        receipt = await _start(client=client, body=body)
        await _prepare(client=client, receipt=receipt, session_id=session_id)
        failed = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt=receipt, session_id=session_id))
    assert (failed.status_code, failed.json()["detail"]) == (409, "engine_start_failed")
    assert not engine.prompts and not service.list_sessions().items
    assert read_factory_state(db_uri=factory_home.db_uri).open_asks == []
    with read_transaction(db_uri=factory_home.db_uri) as db:
        go = db.get(AskRow, receipt["proposal_ask_id"])
        assert (go.state, go.launch_session_id) == ("answered", session_id)
        assert db.get(FactoryLaunchCancellation, session_id).ask_id == go.ask_id


async def test_setup_failure_requires_start_anyway_and_checked_reservation(api, body, local_engine, factory_home, monkeypatch):
    service, _ = local_engine
    (factory_home.home / "projects" / "alpha").mkdir(parents=True)
    reserved_id = str(uuid4())
    async with api as client:
        receipt = await _start(client=client, body=body)
        other = await _start(client=client, body={**body, "request_id": str(uuid4())})
        go = _go(receipt=receipt, session_id=reserved_id)
        await _prepare(client=client, receipt=receipt, session_id=reserved_id)
        factory_home.execute(sql="UPDATE factory_worktrees SET setup=? WHERE session_id=?",
                             parameters=('{"ok":false,"output":"setup failed","timed_out":false}', reserved_id))
        refused = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=go)
        assert (refused.status_code, refused.json()["detail"]) == (409, "engine_worktree_not_ready")
        wrong_receipt = {**_go(receipt=other, session_id=reserved_id), "allow_failed_setup": True}
        refused = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=wrong_receipt)
        assert (refused.status_code, refused.json()["detail"]) == (409, "engine_worktree_not_ready")
        confirmed_go = {**go, "allow_failed_setup": True}
        stale_hosted_failure = await client.post(
            LAUNCH_FAILED_PATH.format(session_id=reserved_id), headers=DESKTOP,
            json={"ask_id": receipt["proposal_ask_id"], "reason": "go_check_unanswered"},
        )
        assert stale_hosted_failure.status_code == 404
        with monkeypatch.context() as patch:
            patch.setenv(FACTORY_OWNER_USER_ID_VAR, "other-owner")
            refused = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=confirmed_go)
            assert (refused.status_code, refused.json()["detail"]) == (404, "work_item_not_found")
        approved = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=confirmed_go)
        assert approved.status_code == 200, approved.text
        await asyncio.to_thread(wait_for_status, service, reserved_id, SessionStatus.completed)

        # A previous engine task has no saved Code marker. Its closed launch and
        # joined work item still establish ownership for the Code list and detail.
        service.store.update_session(reserved_id, lambda task: setattr(task, "factory_owned", False))
        append_event(db_uri=factory_home.db_uri, event=SessionEnded(
            user_id=OWNER, project_id=body["project_id"], session_id=reserved_id, work_item_id=receipt["id"],
            source="engine", harness="codex_engine", data=ReasonData(reason="completed"),
        ))
        page = (await client.get("/api/v1/coding/sessions", headers=BEARER)).json()["items"]
        detail = (await client.get(f"/api/v1/coding/sessions/{reserved_id}", headers=BEARER)).json()
        assert page[0]["id"] == detail["id"] == reserved_id
        assert page[0]["factory_owned"] is detail["factory_owned"] is True


async def test_confirmed_steers_replay_against_their_original_engine_turn(api, body, local_engine, factory_home, monkeypatch):
    service, engine = local_engine
    engine.block_until_release = True
    engine.release_timeout = 30
    starting = threading.Event()
    activate = threading.Event()
    start_turn = FakeSession.start_turn

    def await_activation(runtime, prompt, attachments=()):
        starting.set()
        assert activate.wait(timeout=15)
        return start_turn(runtime, prompt, attachments)

    monkeypatch.setattr(FakeSession, "start_turn", await_activation)
    (factory_home.home / "projects" / "alpha").mkdir(parents=True)
    session_id = str(uuid4())
    route = f"/api/v1/coding/sessions/{session_id}"
    db_uri = factory_home.db_uri

    def redirects():
        return [r for r in read_interventions(db_uri=db_uri, session_id=session_id) if r.kind == "redirect"]

    async with api as client:
        receipt = await _start(client=client, body=body)
        await _prepare(client=client, receipt=receipt, session_id=session_id)
        go = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt=receipt, session_id=session_id))
        try:
            assert go.status_code == 200, go.text
            assert await asyncio.to_thread(starting.wait, 10)
            # The first click queues in Code before Codex has returned a turn ID.
            early = await client.post(route + "/steer", headers=WINDOW, json={"prompt": "Inspect the folder"})
            assert early.status_code == 200, early.text
            with writer_lock(db_uri=db_uri):
                activate.set()
                await asyncio.to_thread(wait_for_steerable_turn, service, session_id)
                # A second instruction is promoted out of the persisted queue while
                # the Factory writer cannot yet project the opened native turn.
                queued = await client.post(route + "/queue", headers=WINDOW, json={"prompt": "Check staging"})
                queued_id = queued.json()["queued_instructions"][0]["id"]
                sent = await client.post(route + f"/queue/{queued_id}/steer", headers=WINDOW)
                assert sent.status_code == 200, sent.text
                assert redirects() == []
                late = engine.steer_pending = SteerOutcome()
                assert (await client.post(route + "/steer", headers=WINDOW, json={"prompt": "Check refs"})).status_code == 200
                rejected = engine.steer_pending = SteerOutcome()
                assert (await client.post(route + "/steer", headers=WINDOW, json={"prompt": "Rejected line"})).status_code == 200
                engine.steer_pending = None
            engine.release_events.set()
            await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed)
            engine.release_events.clear()
            followup = await client.post(route + "/turns", headers=WINDOW, json={"prompt": "Start the next turn"})
            assert followup.status_code == 200, followup.text
            await asyncio.to_thread(wait_for_steerable_turn, service, session_id)
            rejected.settle(False, "rejected")
            late.settle(True)
            for _ in range(2):
                await asyncio.to_thread(service.engine_events.drain, session_id=session_id)
            assert [r.turn_index for r in redirects()] == [1, 1, 1]
            assert [r.source for r in redirects()] == ["engine"] * 3
            assert read_session_state(db_uri=db_uri, user_id=OWNER, project_id=body["project_id"], session_id=session_id) == "working"
        finally:
            activate.set()
            engine.release_events.set()


async def test_direct_status_can_open_during_another_factory_start(api, body, local_engine, factory_home, tmp_path, monkeypatch):
    service, engine = local_engine
    (factory_home.home / "projects" / "alpha").mkdir(parents=True)
    direct_repo = make_repository(tmp_path, "direct-status")
    opening, release = threading.Event(), threading.Event()
    open_runtime = service.runtimes.open_locked

    def hold_direct(task, credentials, **options):
        if not task.factory_owned:
            opening.set()
            assert release.wait(timeout=8)
        return open_runtime(task, credentials, **options)

    monkeypatch.setattr(service.runtimes, "open_locked", hold_direct)
    async with api as client:
        receipt = await _start(client=client, body=body)
        factory_id = str(uuid4())
        await _prepare(client=client, receipt=receipt, session_id=factory_id)
        direct = await client.post("/api/v1/coding/sessions", headers=WINDOW, json={
            "path": str(direct_repo), "workspace_mode": "in_place", "prompt": "/status",
        })
        assert direct.status_code == 200
        assert await asyncio.to_thread(opening.wait, 3)
        try:
            with pytest.raises(RuntimeError, match="Another task is changing files in this folder"):
                await asyncio.to_thread(
                    service.create_session,
                    SessionCreateRequest(path=str(direct_repo), workspace_mode="in_place", prompt="Inspect the folder"),
                    CREDS, "codex", "gpt",
                )
            result = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt=receipt, session_id=factory_id))
            assert result.status_code == 200, result.text
        finally:
            release.set()
        await asyncio.to_thread(wait_for_status, service, factory_id, SessionStatus.completed)
        for _ in range(300):
            if any(event.title == "Task status" for event in service.events(direct.json()["id"]).items):
                break
            await asyncio.sleep(.01)
        assert any(event.title == "Task status" for event in service.events(direct.json()["id"]).items)
        assert len(engine.prompts) == 1


@pytest.mark.parametrize("stage", ["control", "placeholder", "bound", "legacy_placeholder", "legacy_bound", "cleanup", "unavailable_bound"])
async def test_restart_during_factory_start(
    api, body, local_engine, factory_home, tmp_path, monkeypatch, stage, add_work_item_project_resources,
):
    service, engine = local_engine
    (factory_home.home / "projects" / "alpha").mkdir(parents=True)
    session_id = str(uuid4())

    bound = stage.endswith("bound")
    if bound:
        repo = make_repository(tmp_path, "bound-start")
        add_work_item_project_resources(RepositoryResource(
            id="bound-start", name="Bound", source_url="https://github.com/example/bound-start",
            local_path=str(repo), default_branch="staging",
        ))

    def stop_here(*args, **kwargs):
        raise RuntimeError("simulated process exit")

    async with api as client:
        receipt = await _start(client=client, body=body)
        status_url = f"{FACTORY_WORK_ITEMS_PATH}/{receipt['id']}/first-start"
        go = _go(receipt=receipt, session_id=session_id)
        paths = await _prepare(client=client, receipt=receipt, session_id=session_id)
        with monkeypatch.context() as patch:
            # Leave the same durable records a new process would find.
            patch.setattr(service.session_factory, "abandon", lambda pending: None)
            if stage == "control":
                patch.setattr(service.store, "save_session", stop_here)
            elif stage.endswith("placeholder") or stage == "cleanup":
                patch.setattr(engine_launch, "use_go_in_transaction", stop_here)
            else:
                patch.setattr(service, "_prepare_and_start", lambda *args: None)
            pending = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=go)
        assert pending.status_code == (200 if bound else 409)
        if stage.startswith("legacy_"):
            run_id = service.store.load_session(session_id).run_id
            service.control.store.update_run(run_id, lambda run: setattr(run, "factory_start_pending", False))
        assert not engine.prompts
        if stage == "cleanup":
            # A second exit halfway through discarding the pending claim must
            # leave enough information for the next startup to finish.
            service.store.delete_session(session_id)
            unlink = service.control.store._delete

            def stop_before_retiring_run(collection, document_id):
                if collection == "runs":
                    stop_here()
                unlink(collection, document_id)

            with monkeypatch.context() as patch:
                patch.setattr(service.control.store, "_delete", stop_before_retiring_run)
                with pytest.raises(RuntimeError, match="simulated process exit"):
                    service.control.store.delete_task(session_id)
        service._running.pop(session_id, None)
        service.close_all()
        if stage == "unavailable_bound":
            # The OS leaves the checked-out directory in place. Start still
            # reopens and the durable claim lets the next service retire it.
            with monkeypatch.context() as patch:
                patch.setattr(WorkspaceManager, "discard_folder", lambda manager, path: None)
                recovering = service_with(tmp_path, engine, factory_db_uri=factory_home.db_uri)
                assert (await client.get(status_url, headers=START)).json()["state"] == "open"
                run_id = recovering.store.load_session(session_id).run_id
                assert recovering.control.store.get_run(run_id).factory_start_pending
                assert all(path.is_dir() for path in paths)
                assert factory_home.rows(sql="SELECT removed_at FROM factory_worktrees") == [(None,)]
                recovering.close_all()
        restarted = service_with(tmp_path, engine, factory_db_uri=factory_home.db_uri)
        monkeypatch.setattr(coding_service, "get_coding_service", lambda: restarted)
        assert not restarted.list_sessions().items
        opening = (await client.get(status_url, headers=START)).json()
        if bound:
            assert not any(path.exists() for path in paths)
            assert (opening["state"], opening["session_id"]) == ("open", None)
            assert (await client.post(GO_CHECK_PATH, headers=DESKTOP, json=go)).status_code == 409
            ask = receipt["proposal_ask_id"]
            reply = await client.post(f"/api/v1/factory/asks/{ask}/answer", headers=START, json={
                "decision": "start", "opened_seq": opening["opened_seq"], "pick": opening["pick"], "memory_level": None,
            })
            assert reply.status_code == 200, reply.text
            session_id = str(uuid4())
            await _prepare(client=client, receipt=receipt, session_id=session_id)
        else:
            assert (opening["state"], opening["session_id"]) == ("approved", None)
        go = {**go, "session_id": session_id, "expected_opened_seq": opening["opened_seq"]}
        result = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=go)
        assert result.status_code == 200, result.text
        await asyncio.to_thread(wait_for_status, restarted, session_id, SessionStatus.completed)
        assert engine.prompts == [result.json()["start_line"]]
        assert len(restarted.list_sessions().items) == 1


async def test_go_cold_initialization_counts_toward_deadline(api, body, local_engine, factory_home, monkeypatch):
    from cowork.factory import launch_routes
    from cowork.factory.contract import GO_CHECK_BUDGET_SECONDS

    service, engine = local_engine
    (factory_home.home / "projects" / "alpha").mkdir(parents=True)
    session_id = str(uuid4())
    clock = [0.]
    fake_time = SimpleNamespace(monotonic=lambda: clock[0])
    creator = launch_routes.engine_task_creator

    def delayed_creator(**kwargs):
        clock[0] += GO_CHECK_BUDGET_SECONDS + 1
        return creator(**kwargs)

    async with api as client:
        receipt = await _start(client=client, body=body)
        await _prepare(client=client, receipt=receipt, session_id=session_id)
        go = _go(receipt=receipt, session_id=session_id)
        with monkeypatch.context() as patch:
            patch.setattr(launch_routes, "time", fake_time)
            patch.setattr(engine_launch, "time", fake_time)
            patch.setattr(launch_routes, "engine_task_creator", delayed_creator)
            result = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=go)
        assert (result.status_code, result.json()["detail"]) == (503, "go_check_late")
        assert not service.list_sessions().items and not engine.prompts
        retry = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=go)
        assert retry.status_code == 200
        await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed)


async def test_changed_base_branch_refuses_prepared_engine_launch(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources,
):
    service, engine = local_engine
    repo = make_repository(tmp_path, "selected")
    add_work_item_project_resources(RepositoryResource(
        id="selected", name="Selected", source_url="https://github.com/example/selected", local_path=str(repo),
        default_branch="staging",
    ))
    git(repo, "branch", "other", "staging")
    session_id = str(uuid4())
    async with api as client:
        receipt = await _start(client=client, body=body)
        await _prepare(client=client, receipt=receipt, session_id=session_id)
        edited = await client.patch(f"{FACTORY_WORK_ITEMS_PATH}/{receipt['id']}", headers=START, json={
            "repositories": [{"resource_id": "selected", "base_branch": "other"}],
        })
        assert edited.status_code == 200, edited.text
        repeat = await client.post("/api/v1/factory/worktrees", headers=WINDOW, json={
            "work_item_id": receipt["id"], "session_id": session_id, "flow_agent": "start_work", "env": {},
        })
        assert repeat.status_code == 422 and "base branches or folders changed" in repeat.json()["git"]
        # The edit reopens the first start on the new base branch, so the old go is gone, as after a kind change.
        go = _go(receipt=receipt, session_id=session_id)
        result = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=go)
        assert (result.status_code, result.json()["detail"]) == (404, "go_not_found")
        assert not engine.prompts and not service.list_sessions().items
        card, = (ask for ask in read_factory_state(db_uri=factory_home.db_uri).open_asks
                 if ask.ask_id == receipt["proposal_ask_id"])
        assert card.launch_failure_reason == "repositories_changed"
        assert [repo.base_branch for repo in card.proposal.repositories] == ["other"]
        started = await client.post(f"/api/v1/factory/asks/{card.ask_id}/answer", headers=START, json={
            "decision": "start", "opened_seq": card.opened_seq, "memory_level": None,
            "pick": {"harness": "codex_engine", "model": "gpt", "effort": "ultra", "ultracode": False},
        })
        assert started.status_code == 200, started.text
        released = await client.post("/api/v1/factory/worktrees/release", headers=WINDOW, json={"session_id": session_id})
        assert released.status_code == 200, released.text
        await _prepare(client=client, receipt=receipt, session_id=session_id)
        retried = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=go)
        assert retried.status_code == 200, retried.text
        await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed)
        assert factory_home.rows(sql="SELECT base_branch FROM factory_worktrees") == [("other",)]


async def test_engine_launch_runs_in_a_listed_folder_and_a_checkout_with_no_remote(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources,
):
    service, engine = local_engine
    notes = tmp_path / "outside" / "notes"
    notes.mkdir(parents=True)
    scratch = make_repository(tmp_path, "scratch")
    add_work_item_project_resources(
        LocalFolderResource(id="notes", name="notes", path=str(notes), computer_id="this-mac"),
        RepositoryResource(id="scratch", name="scratch", local_path=str(scratch), computer_id="this-mac"),
    )
    session_id = str(uuid4())
    async with api as client:
        receipt = await _start(client=client, body=body)
        paths = await _prepare(client=client, receipt=receipt, session_id=session_id)
        assert paths == [notes, scratch]
        launch = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt=receipt, session_id=session_id))
        assert launch.status_code == 200, launch.text
        task = await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed)
        assert [Path(task.workspace_path), *map(Path, task.additional_dirs)] == paths


async def test_a_go_on_a_folder_another_task_works_in_is_refused_as_folder_busy(
    api, body, local_engine, factory_home, monkeypatch,
):
    service, engine = local_engine
    (factory_home.home / "projects" / "alpha").mkdir(parents=True)
    session_id = str(uuid4())
    async with api as client:
        receipt = await _start(client=client, body=body)
        go = _go(receipt=receipt, session_id=session_id)
        await _prepare(client=client, receipt=receipt, session_id=session_id)
        with monkeypatch.context() as patch:
            patch.setattr(
                service_turns.CodingTurnOperations, "_shared_folder_conflict", lambda *_: service_turns.IN_PLACE_BUSY,
            )
            busy = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=go)
        assert (busy.status_code, busy.json()["detail"]) == (409, "folder_busy")
        assert not engine.opened.is_set()
        retry = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=go)
        assert retry.status_code == 200, retry.text
        await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed)
