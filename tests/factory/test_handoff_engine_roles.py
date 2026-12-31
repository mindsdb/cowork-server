"""Exercise engine writers through the same prepare, start and reclaim routes as desktop, on a Code Project in
each of its permission modes."""

import asyncio
import json
import logging
import threading
from datetime import timedelta
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from sqlmodel import Session, col, create_engine, delete, select

from cowork.coding.contracts import (
    PermissionMode, SessionCreateRequest, SessionStatus, TaskWorkspace, WorkspaceKind, WorkspaceMode,
)
from cowork.coding.engines.codex_config import prepare_launch, task_private_rules
from cowork.coding.project_models import ProjectCommand, RepositoryResource
from cowork.coding.project_store import CodeProjectStore
from cowork.coding.session_factory import FactoryTaskWorkspace
from cowork.db import session as db_session
from cowork.factory import launch_routes, work_item_branch
from cowork.factory.contract import FACTORY_WORK_ITEMS_PATH, GO_CHECK_PATH, SESSION_END_PATH
from cowork.factory.models import AskRow, FactorySessionRecordRow, FactoryWorkItemRow
from cowork.factory.notifier import StreamNotifier
from cowork.factory.permission_contracts import AgentFolder, EnginePermission
from cowork.factory.permission_setting import project_permission_mode
from cowork.factory.pr_attribution import branch_targets
from cowork.factory.records import read_session_record
from cowork.factory.session_rows import read_session_state
from cowork.factory.work_items import get_work_item_in_transaction
from cowork.factory.worktree_ports import engine_ports
from cowork.factory.worktrees import AgentFolders
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.models.project import Project
from tests.factory import test_engine_launch
from tests.factory.engine_plan_steps import approve_plan, open_plan, wait_for_build
from tests.factory.test_handoff_answers import _answer, _branch_start, _gate, _only_card, _release, _start_item
from tests.factory.test_launch_go import BEARER, DESKTOP, OWNER, WINDOW
from tests.factory.test_no_kind_start import _engine_go
from tests.factory.test_start_box import START
from tests.factory.test_worktrees import commit_settings, git, make_repository, shared_settings_at
from tests.support.coding.service_fakes import CREDS, wait_for_status, wait_for_steerable_turn

api = test_engine_launch.api
body = test_engine_launch.body
local_engine = test_engine_launch.local_engine

ENGINE = {"harness": "codex_engine", "model": "gpt", "effort": None, "ultracode": False}
BRANCH = "work-item-fixture"


def _project_mode(factory_home, project_id: str, mode: str) -> None:
    """Set the Code Project's own permission mode, as its Code settings save it."""
    with write_transaction(db_uri=factory_home.db_uri) as session:
        project = session.get(Project, UUID(project_id))
        project.code_permission_mode = mode
        session.add(project)


async def _open_next_agent(client, home, body, kind: str, harness: str) -> str:
    """Plan hands off on its launch harness, so exercise the card after each kind of launch."""
    if harness == "codex_engine":
        response = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START,
                                     json={**body, "work_kind": kind, "pick": ENGINE})
        assert response.status_code == 201, response.text
        receipt = response.json()
        _engine_go(home.db_uri, ask_id=receipt["proposal_ask_id"], session_id=str(uuid4()))
        item_id = receipt["id"]
    else:
        item_id, _ = await _start_item(client, body, kind)
    return await _gate(client, item_id)


def _parser_repository(tmp_path, add_work_item_project_resources) -> Path:
    original = make_repository(tmp_path, "parser")
    add_work_item_project_resources(RepositoryResource(
        id="parser", name="parser", source_url="https://github.com/example/parser",
        local_path=str(original), default_branch="staging",
    ))
    return original


ROUTE = "/api/v1/factory/worktrees"
PICK = {"harness": "codex_engine", "model": "gpt", "effort": None, "ultracode": False}


def opening(card):
    return {"ask_id": card.ask_id, "opened_seq": card.opened_seq, "work_item_id": card.work_item_id,
            "flow_agent": card.proposal.flow_agent}


async def prepare(client, card, session_id, expected=None):
    return await client.post(ROUTE, headers=WINDOW, json={
        **opening(card), "env": {}, "session_id": session_id, "expected_holder_session_id": expected,
    })


async def start_engine(client, card, session_id):
    return await client.post(GO_CHECK_PATH, headers=DESKTOP, json={
        "session_id": session_id, "ask_id": card.ask_id, "harness": "codex_engine", "telemetry": "cowork",
        "harness_version": None, "expected_opened_seq": card.opened_seq,
    })


async def _go(client, card, expected=None):
    """Prepare a new writer session's branch folders for the card's go and start its engine, as desktop does."""
    session_id = str(uuid4())
    prepared = await prepare(client, card, session_id, expected)
    assert prepared.status_code == 200, prepared.text
    return session_id, prepared.json(), await start_engine(client, card, session_id)


async def assert_busy_holder_blocks_start(client, card, prior, service, engine, monkeypatch):
    # Work can start after the incoming window saw an idle holder.
    engine.block_until_release = True
    engine.release_timeout = 30
    engine.release_events.clear()
    execute = service.turns.execute
    allow_worker = threading.Event()

    def wait_to_run(*args, **kwargs):
        assert allow_worker.wait(30)
        execute(*args, **kwargs)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(service.turns, "execute", wait_to_run)
            reply = await client.post(f"/api/v1/coding/sessions/{prior}/turns", headers=WINDOW, json={"prompt": "Inspect the files"})
            assert reply.status_code == 200, reply.text
            # Input has been accepted, but the engine has not had a chance to emit a turn event.
            before_worker = await client.post(ROUTE + "/preview", headers=WINDOW, json=opening(card))
            assert before_worker.json()["holder_busy"]
        allow_worker.set()
        await asyncio.to_thread(wait_for_steerable_turn, service, prior)
        busy = await client.post(ROUTE + "/preview", headers=WINDOW, json=opening(card))
        assert busy.json()["holder_busy"] and busy.json()["holder_session_id"] == prior
        denied = await prepare(client, card, str(uuid4()), prior)
        assert denied.status_code == 409 and denied.json()["held_by"] == busy.json()["held_by"]
    finally:
        allow_worker.set()
        engine.release_events.set()
        engine.block_until_release = False
    await asyncio.to_thread(wait_for_status, service, prior, SessionStatus.completed, timeout=10)
    await asyncio.to_thread(service.engine_events.drain, session_id=prior)


async def assert_second_checkout_failure_is_atomic(client, card, prior, paths, status, branch, db_uri):
    # Simulate a second checkout that no longer holds its recorded branch.
    git(paths["web"], "switch", "--detach")
    incoming = str(uuid4())
    try:
        refused = await prepare(client, card, incoming, prior)
        assert (refused.status_code, refused.json()["error"]) == (422, "checkout_failed")
        assert read_session_record(db_uri=db_uri, session_id=incoming) is None
        assert not engine_ports(db_uri=db_uri, session_id=incoming)
        assert (await client.get(f"{ROUTE}/authority/{prior}", headers=WINDOW)).json()["authorized"]
        assert git(paths["parser"], "status", "--porcelain=v1") == status["parser"]
        assert git(paths["parser"], "branch", "--show-current") == branch
    finally:
        git(paths["web"], "switch", branch)


@pytest.mark.parametrize(("kind", "writer"), [("feature", "build"), ("debug", "debug")])
async def test_review_inherits_two_dirty_checkouts_and_old_writer_must_reclaim(
    api, body, local_engine, factory_home, tmp_path, monkeypatch, add_work_item_project_resources, kind, writer,
):
    service, engine = local_engine
    originals = {name: make_repository(tmp_path, name) for name in ("parser", "web")}
    setup = ProjectCommand(id="setup", label="Count setup runs", phase="setup",
                           argv=["sh", "-c", "echo setup >> setup-env.txt"])
    original_heads = {name: git(repo, "rev-parse", "HEAD") for name, repo in originals.items()}
    add_work_item_project_resources(*(RepositoryResource(
        id=name, name=name, source_url=f"https://github.com/example/{name}", local_path=str(repo), default_branch="staging", commands=[setup],
    ) for name, repo in originals.items()))
    branch = "work-item-fixture"
    prior = None
    paths = {}
    status = {}
    async with api as client:
        item_id, _ = await _start_item(client, body, kind)
        for role in (writer, "review"):
            await _gate(client, item_id)
            card = _only_card(factory_home)
            assert card.proposal.flow_agent == role
            preview = await client.post(ROUTE + "/preview", headers=WINDOW, json=opening(card))
            assert preview.status_code == 200, preview.text
            assert preview.json()["holder_session_id"] == prior and not preview.json()["holder_busy"]
            if prior:
                uncommitted = preview.json()["uncommitted"]
                assert len(uncommitted) == 2 and all(entry["repo"] and entry["more"] == 0 for entry in uncommitted)
                assert {path for entry in uncommitted for path in entry["paths"]} == {
                    "README.md", "staged-parser", "staged-web", "local-parser", "local-web",
                }
            approved = (await _branch_start(client, card, pick=PICK, name=branch) if role == writer
                        else await _answer(client, card, "start", pick=PICK))
            assert approved.status_code == 200, approved.text
            session_id = str(uuid4())
            if prior:
                await assert_busy_holder_blocks_start(client, card, prior, service, engine, monkeypatch)
                await assert_second_checkout_failure_is_atomic(client, card, prior, paths, status, branch, factory_home.db_uri)
                # Both windows observed the same idle holder. Only the winning session can launch.
                rival = str(uuid4())
                replies = await asyncio.gather(prepare(client, card, session_id, prior), prepare(client, card, rival, prior))
                assert sorted(reply.status_code for reply in replies) == [200, 409], [r.text for r in replies]
                if replies[1].status_code == 200:
                    session_id, rival = rival, session_id
                prepared = next(reply for reply in replies if reply.status_code == 200)
                assert read_session_record(db_uri=factory_home.db_uri, session_id=rival) is None
            else:
                prepared = await prepare(client, card, session_id)
            assert prepared.status_code == 200, prepared.text
            entries = prepared.json()["worktrees"]
            folders = {entry["resource_id"]: Path(entry["path"]) for entry in entries}
            assert folders.keys() == originals.keys()
            assert all(entry["reused"] == bool(prior) for entry in entries)
            if prior:
                assert folders == paths
                for name, folder in folders.items():
                    assert git(folder, "status", "--porcelain=v1") == status[name]
                    assert (folder / "setup-env.txt").read_text().splitlines() == ["setup"]
                    assert git(folder, "show", f":staged-{name}") == "staged"
                    assert (folder / f"local-{name}").read_text() == "untracked"
            go = await start_engine(client, card, session_id)
            assert go.status_code == 200, go.text
            task = await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed, timeout=10)
            await asyncio.to_thread(service.engine_events.drain, session_id=session_id)
            assert (task.task_mode, task.permission_mode.value, task.factory_reads_only) == ("plan", "supervised", False)
            assert Path(task.workspace_path) in folders.values()
            assert engine.configs[-1].factory_mcp.name == "cowork"
            record = read_session_record(db_uri=factory_home.db_uri, session_id=session_id)
            # Start work's sign-off opens the writer's ask. The writer never hands off, so the window opens
            # Review's through the gate, and the user's Start on it records the user.
            started_by = "flow_step" if role == writer else "user"
            assert (record.flow_agent, record.started_by, record.attempt) == (role, started_by, 1)
            assert {(a.repo, a.branch) for a in record.confirmed_worktrees} == {
                (f"example/{name}", branch) for name in originals}
            for name, folder in folders.items():
                assert git(originals[name], "branch", "--show-current") == "main"
                assert git(originals[name], "rev-parse", "HEAD") == original_heads[name]
                assert git(originals[name], "status", "--porcelain=v1") == ""
                assert git(folder, "branch", "--show-current") == branch
                if not prior:
                    (folder / "README.md").write_text("unstaged")
                    (folder / f"staged-{name}").write_text("staged")
                    git(folder, "add", f"staged-{name}")
                    (folder / f"local-{name}").write_text("untracked")
                    assert (folder / "setup-env.txt").read_text().splitlines() == ["setup"]
                    status[name] = git(folder, "status", "--porcelain=v1")
            if not prior:
                prior = session_id
                paths = folders
        assert read_session_state(db_uri=factory_home.db_uri, user_id=OWNER, project_id=body["project_id"],
                                  session_id=prior) == "stopped"
        old_turns = f"/api/v1/coding/sessions/{prior}/turns"
        rejected = await client.post(old_turns, headers=WINDOW, json={"prompt": "Edit again"})
        assert rejected.status_code == 409, rejected.text
        stale = await client.post(ROUTE + "/reacquire", headers=WINDOW,
                                  json={"session_id": prior, "expected_holder_session_id": None})
        assert stale.status_code == 409
        regained = await client.post(ROUTE + "/reacquire", headers=WINDOW,
                                     json={"session_id": prior, "expected_holder_session_id": session_id})
        assert regained.status_code == 200, regained.text
        assert (await client.get(f"{ROUTE}/authority/{session_id}", headers=WINDOW)).json()["authorized"] is False
        # A fresh connection, as used after restart, reconstructs all three ownership intervals.
        reader = create_engine(factory_home.db_uri)
        try:
            with Session(reader) as db:
                item = get_work_item_in_transaction(session=db, owner_user_id=OWNER, work_item_id=item_id)
                rows = db.exec(select(FactorySessionRecordRow)).all()
                targets = branch_targets(item=item, sessions=rows)
                for name in originals:
                    target = targets[f"example/{name}", branch]
                    owners = sorted(target.owners, key=lambda owner: owner.confirmed_at)
                    assert [owner.session_id for owner in owners] == [prior, session_id, prior]
                    for owner in owners:
                        after = max(owner.started_at, owner.confirmed_at) + timedelta(microseconds=1)
                        assert target.session_for(opened_at=after) == owner.session_id
        finally:
            reader.dispose()
        resumed = await client.post(old_turns, headers=WINDOW, json={"prompt": "Continue on the same branch"})
        assert resumed.status_code == 200, resumed.text
        await asyncio.to_thread(wait_for_status, service, prior, SessionStatus.completed, timeout=10)


PRIVATE_FOLDER = {"path": None, "base_ref": None}


@pytest.mark.parametrize(("kind", "harness", "project_mode", "permission", "agent_folder"), [
    ("feature", "codex_engine", "full_access", {"engine_mode": "full_access", "skips_asks": False}, None),
    ("feature", "codex_engine", "workspace", {"engine_mode": "workspace", "skips_asks": False}, None),
    ("feature", "codex_engine", "supervised", {"engine_mode": "supervised", "skips_asks": False}, None),
    ("feature", "codex_engine", "read_only", {"engine_mode": "read_only", "skips_asks": False}, None),
    ("general", "codex_engine", "full_access", {"engine_mode": "read_only", "skips_asks": False}, PRIVATE_FOLDER),
    ("feature", "claude_code", "full_access", {"engine_mode": "full_access", "skips_asks": False}, None),
    ("feature", "codex_engine", None, None, None),
], ids=["build_full_access", "build_workspace", "build_supervised", "build_read_only", "answer_full_access",
        "claude_code", "project_gone"])
async def test_an_engine_next_agent_ask_shows_the_agents_permission_setting(
    api, body, factory_home, kind, harness, project_mode, permission, agent_folder,
):
    """The Inbox shows the Code Project's mode now, which its click sends back, and warns of no skipped asks, since a
    writer builds in Ask for approval on any Project that writes."""
    async with api as client:
        ask_id = await _open_next_agent(client, factory_home, body, kind, harness)
        if project_mode is None:
            with write_transaction(db_uri=factory_home.db_uri) as session:
                session.exec(delete(Project).where(col(Project.id) == UUID(body["project_id"])))
        else:
            _project_mode(factory_home, body["project_id"], project_mode)
        state = await client.get("/api/v1/factory/state", headers=BEARER)
        assert state.status_code == 200, state.text
    ask, = state.json()["open_asks"]
    assert (ask["ask_id"], ask["kind"]) == (ask_id, "next_agent")
    assert ask["proposal"]["harness"] == harness
    assert ask["permission"] == permission
    # The Project has no repository, so a Build ask names no folder, and Answer works in a private folder, since
    # the Project's own folder is in Cowork's home.
    assert ask["agent_folder"] == agent_folder


@pytest.mark.parametrize("harness", ["claude_code", "codex_engine"])
async def test_a_next_agent_ask_carries_both_harnesses_settings_whatever_it_proposes(
    api, body, factory_home, tmp_path, add_work_item_project_resources, harness,
):
    """The card lets the user switch harness, so a Claude Code proposal's ask shows the engine's setting and an
    engine proposal's ask names the folder Claude Code would start in."""
    original = _parser_repository(tmp_path, add_work_item_project_resources)
    async with api as client:
        await _open_next_agent(client, factory_home, body, "feature", harness)
        _project_mode(factory_home, body["project_id"], "full_access")
        state = await client.get("/api/v1/factory/state", headers=BEARER)
        assert state.status_code == 200, state.text
    ask, = state.json()["open_asks"]
    assert (ask["proposal"]["flow_agent"], ask["proposal"]["harness"]) == ("build", harness)
    assert ask["permission"] == {"engine_mode": "full_access", "skips_asks": False}
    assert ask["agent_folder"] == {"path": str(original), "base_ref": "staging"}


async def test_a_checkout_the_sidecar_may_not_search_hides_only_its_own_asks_folder(
    api, body, factory_home, tmp_path, add_work_item_project_resources, caplog,
):
    """A checkout under a folder the sidecar can't search names no folder for the ask whose agent starts there,
    logs once, and fails no other read. A later ask of the same Project still names its own readable checkout."""
    locked = tmp_path / "locked"
    locked.mkdir()
    _parser_repository(locked, add_work_item_project_resources)
    lexer = make_repository(tmp_path, "lexer")
    add_work_item_project_resources(RepositoryResource(
        id="lexer", name="lexer", source_url="https://github.com/example/lexer",
        local_path=str(lexer), default_branch="staging",
    ))
    async with api as client:
        first_item, _ = await _start_item(client, body, "feature")
        await _gate(client, first_item)
        second_item, _ = await _start_item(client, {**body, "request_id": str(uuid4())}, "feature")
        selected = await client.patch(f"{FACTORY_WORK_ITEMS_PATH}/{second_item}", headers=START, json={
            "repositories": [{"resource_id": "lexer"}],
        })
        assert selected.status_code == 200, selected.text
        await _gate(client, second_item)
        locked.chmod(0)
        try:
            with caplog.at_level(logging.WARNING, logger="cowork.factory.snapshot"):
                state = await client.get("/api/v1/factory/state", headers=BEARER)
        finally:
            locked.chmod(0o755)
    assert state.status_code == 200, state.text
    supervised = {"engine_mode": "supervised", "skips_asks": False}
    assert [
        (ask["work_item_id"], ask["proposal"]["flow_agent"], ask["permission"], ask["agent_folder"])
        for ask in state.json()["open_asks"]
    ] == [
        (first_item, "build", supervised, None),
        (second_item, "build", supervised, {"path": str(lexer), "base_ref": "staging"}),
    ]
    warned = [record for record in caplog.records if record.name == "cowork.factory.snapshot"]
    assert [(record.getMessage(), record.project_id) for record in warned] == [
        ("A Code Project's folder can't be searched for a next-agent ask's Claude settings", body["project_id"]),
    ]


async def test_a_code_settings_save_has_the_inbox_read_the_mode_it_committed(api, body, factory_home, monkeypatch):
    """A save publishes no Factory event, so the Inbox reads its state again once the save commits."""
    monkeypatch.setattr(db_session.settings.database, "uri", factory_home.db_uri)
    seen = []

    def published(_notifier):
        with read_transaction(db_uri=factory_home.db_uri) as session:
            seen.append(project_permission_mode(session=session, project_id=body["project_id"]))

    monkeypatch.setattr(StreamNotifier, "publish_state_change", published)

    def full_access(project):
        project.permission_mode = PermissionMode.full_access

    await asyncio.to_thread(CodeProjectStore(factory_home.home).update, body["project_id"], full_access)
    assert seen == [PermissionMode.full_access]


async def test_a_claude_build_ask_names_a_repository_the_project_gained_after_the_hand_off(
    api, body, tmp_path, add_work_item_project_resources,
):
    """The ask's own refusal sends the user to add a repository; once added, the desktop reads the settings in
    the checkout Build's branch step takes, though the hand-off recorded no repository."""
    async with api as client:
        item_id, _ = await _start_item(client, body, "feature")
        await _gate(client, item_id)
        before = await client.get("/api/v1/factory/state", headers=BEARER)
        original = _parser_repository(tmp_path, add_work_item_project_resources)
        after = await client.get("/api/v1/factory/state", headers=BEARER)
    (ask_before,), (ask_after,) = before.json()["open_asks"], after.json()["open_asks"]
    assert (ask_after["proposal"]["flow_agent"], ask_after["proposal"]["harness"]) == ("build", "claude_code")
    assert ask_after["proposal"]["repositories"] == []
    assert (ask_before["agent_folder"], ask_after["agent_folder"]) == (
        None, {"path": str(original), "base_ref": "staging"},
    )


def _settings(mode: str) -> str:
    return json.dumps({"permissions": {"defaultMode": mode}})


def _settings_in(folder: Path) -> str:
    return (folder / ".claude" / "settings.json").read_text().strip()


def _shared_settings(folder: AgentFolder) -> str:
    """The shared settings file the desktop reads for an ask's folder: at ``base_ref`` when it names one, else in
    the folder as it is."""
    return _settings_in(Path(folder.path)) if folder.base_ref is None else shared_settings_at(folder)


async def _ask_folder(client) -> AgentFolder:
    state = await client.get("/api/v1/factory/state", headers=BEARER)
    assert state.status_code == 200, state.text
    ask, = state.json()["open_asks"]
    return AgentFolder.model_validate(ask["agent_folder"])


def _agent_folder(factory_home, item_id: str, flow_agent: str, part_label: str | None = None) -> AgentFolder | None:
    with read_transaction(db_uri=factory_home.db_uri) as session:
        item = get_work_item_in_transaction(session=session, owner_user_id=OWNER, work_item_id=item_id)
        return AgentFolders(session).folder(item=item, flow_agent=flow_agent, part_label=part_label)


@pytest.mark.parametrize("build_folder", ["kept", "removed"])
async def test_a_writers_ask_names_the_settings_its_branch_folder_starts_with(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources, build_folder,
):
    """Build's ask names the base branch its branch step makes the branch at. The next writer's names Build's
    folder as it is, uncommitted settings included, or, once that folder is removed, the branch it is added back
    on. A reader's names the work item's branch once the branch step made it."""
    service, _ = local_engine
    repo = _parser_repository(tmp_path, add_work_item_project_resources)
    commit_settings(repo, "staging", "dontAsk")
    commit_settings(repo, "main", "default")
    # The checkout's own working tree holds other settings, which no worktree starts with.
    (repo / ".claude" / "settings.json").write_text(_settings("bypassPermissions") + "\n")
    async with api as client:
        item_id, _ = await _start_item(client, body, "feature")
        await _gate(client, item_id)
        build = _only_card(factory_home)
        asked = await _ask_folder(client)
        assert asked == AgentFolder(path=str(repo), base_ref="staging")
        assert (await _branch_start(client, build, pick=PICK, name=BRANCH)).status_code == 200
        # Once the branch step made the branch, a folder not made yet is a worktree on it.
        assert _agent_folder(factory_home, item_id, "build") == AgentFolder(
            path=str(repo), base_ref=f"refs/heads/{BRANCH}",
        )
        build_session = str(uuid4())
        prepared = await prepare(client, build, build_session)
        assert prepared.status_code == 200, prepared.text
        [entry] = prepared.json()["worktrees"]
        worktree = Path(entry["path"])
        assert _settings_in(worktree) == _shared_settings(asked) == _settings("dontAsk")
        assert (await start_engine(client, build, build_session)).status_code == 200
        await asyncio.to_thread(wait_for_status, service, build_session, SessionStatus.completed)
        (worktree / ".claude" / "settings.json").write_text(_settings("acceptEdits") + "\n")
        holder = build_session
        if build_folder == "removed":
            git(worktree, "commit", "-q", "-am", "Ask before edits")
            # Ending Build releases its folder, and its ended card's Start opens the next agent's.
            ended = await client.post(SESSION_END_PATH.format(session_id=build_session), headers=DESKTOP)
            assert ended.status_code == 204, ended.text
            assert (await client.delete(f"{ROUTE}/{entry['worktree_id']}", headers=WINDOW)).status_code == 200
            holder = None
            assert (await _answer(client, _only_card(factory_home), "start")).status_code == 200
        else:
            await _gate(client, item_id)
        review = _only_card(factory_home)
        assert review.proposal.flow_agent == "review"
        asked = await _ask_folder(client)
        assert asked == (AgentFolder(path=str(worktree), base_ref=None) if build_folder == "kept"
                         else AgentFolder(path=str(repo), base_ref=f"refs/heads/{BRANCH}"))
        started = await _answer(client, review, "start", pick=PICK)
        assert started.status_code == 200, started.text
        reviewed = await prepare(client, review, str(uuid4()), holder)
        assert reviewed.status_code == 200, reviewed.text
        [entry] = reviewed.json()["worktrees"]
        assert Path(entry["path"]) == worktree
        assert _settings_in(worktree) == _shared_settings(asked) == _settings("acceptEdits")

        reads = _agent_folder(factory_home, item_id, "answer")
        assert reads == AgentFolder(path=str(repo), base_ref=BRANCH)
        reader = await client.post(ROUTE, headers=WINDOW, json={
            "work_item_id": item_id, "session_id": "reader", "flow_agent": "answer", "env": {},
        })
        assert reader.status_code == 200, reader.text
        [entry] = reader.json()["worktrees"]
        assert _settings_in(Path(entry["path"])) == _shared_settings(reads)


async def test_a_build_ask_names_a_base_branch_its_checkout_has_only_from_its_remote(
    api, body, factory_home, tmp_path, add_work_item_project_resources,
):
    """A clone can hold the base branch only as its remote's. Build's ask names the branch, which resolves as the
    worktree manager resolves it, to the remote's branch that the branch step starts the work item's branch at."""
    upstream = make_repository(tmp_path, "upstream")
    commit_settings(upstream, "staging", "dontAsk")
    clone = tmp_path / "parser"
    git(tmp_path, "clone", "-q", str(upstream), str(clone))
    assert git(clone, "branch", "--list", "staging") == ""
    add_work_item_project_resources(RepositoryResource(
        id="parser", name="parser", source_url="https://github.com/example/parser",
        local_path=str(clone), default_branch="staging",
    ))
    async with api as client:
        item_id, _ = await _start_item(client, body, "feature")
        await _gate(client, item_id)
        build = _only_card(factory_home)
        asked = await _ask_folder(client)
        assert asked == AgentFolder(path=str(clone), base_ref="staging")
        assert (await _branch_start(client, build, pick=PICK, name=BRANCH)).status_code == 200
        prepared = await prepare(client, build, str(uuid4()))
        assert prepared.status_code == 200, prepared.text
    [entry] = prepared.json()["worktrees"]
    assert _settings_in(Path(entry["path"])) == _shared_settings(asked) == _settings("dontAsk")


async def test_a_build_parts_folder_names_the_ref_its_new_branch_starts_at(
    api, body, factory_home, tmp_path, add_work_item_project_resources,
):
    """A Build part's new branch starts at the work item's branch in the same checkout, which the branch step
    makes at the base branch."""
    repo = _parser_repository(tmp_path, add_work_item_project_resources)
    commit_settings(repo, "staging", "dontAsk")
    async with api as client:
        item_id, _ = await _start_item(client, body, "feature")
        await _gate(client, item_id)
        parent = _only_card(factory_home)
        with write_transaction(db_uri=factory_home.db_uri) as db:
            row = db.get(FactoryWorkItemRow, item_id)
            row.parts = [{"label": "a", "behavior": "Edit parser", "repository_ids": ["parser"],
                          "low_hours": 1, "high_hours": 2, "state": "running"}]
        assert _agent_folder(factory_home, item_id, "build", "a") == AgentFolder(path=str(repo), base_ref="staging")
        assert (await _branch_start(client, parent, pick=PICK, name=BRANCH)).status_code == 200
        main = await prepare(client, parent, "parent-build")
        assert main.status_code == 200, main.text
        [entry] = main.json()["worktrees"]
        (Path(entry["path"]) / ".claude" / "settings.json").write_text(_settings("acceptEdits") + "\n")
        git(Path(entry["path"]), "commit", "-q", "-am", "Ask before edits")
        folder = _agent_folder(factory_home, item_id, "build", "a")
        assert folder == AgentFolder(path=str(repo), base_ref=f"refs/heads/{BRANCH}")
        # Split planning opens the part's own ask.
        part = {"ask_id": "part-a", "opened_seq": parent.opened_seq + 101}
        with write_transaction(db_uri=factory_home.db_uri) as db:
            template = db.get(AskRow, parent.ask_id).model_dump()
            db.add(AskRow.model_validate({**template, **part, "proposal": {**template["proposal"], "part_label": "a"}}))
        prepared = await client.post(ROUTE, headers=WINDOW, json={
            **opening(parent), **part, "part_label": "a", "session_id": "build-a", "env": {},
            "expected_holder_session_id": None,
        })
        assert prepared.status_code == 200, prepared.text
        [entry] = prepared.json()["worktrees"]
        assert git(Path(entry["path"]), "branch", "--show-current") == f"{BRANCH}-a"
        assert _settings_in(Path(entry["path"])) == _shared_settings(folder) == _settings("acceptEdits")


@pytest.mark.parametrize(("project_mode", "pick", "runs"), [
    ("read_only", {"engine_permission_mode": "read_only"}, "read_only"),
    ("supervised", {"engine_permission_mode": "supervised"}, "supervised"),
    ("workspace", {"engine_permission_mode": "workspace"}, "supervised"),
    ("full_access", {"engine_permission_mode": "full_access"}, "supervised"),
    ("full_access", {"engine_permission_mode": "full_access", "ask_first": True}, "supervised"),
    ("full_access", {}, "supervised"),
], ids=["read_only", "supervised", "workspace", "full_access", "sent_ask_first", "older_window"])
async def test_build_plans_and_builds_in_ask_for_approval_or_read_only(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources,
    project_mode, pick, runs,
):
    """Build runs in Ask for approval on every Code Project that writes, and read only on a Read only Project: in plan
    task mode with its network off, and once its plan is approved. The pick a window reads back leaves out Ask in the
    Inbox, which every Codex go sets."""
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    _project_mode(factory_home, body["project_id"], project_mode)
    clicked = {**ENGINE, **pick}
    async with api as client:
        item_id, _ = await _start_item(client, body, "feature")
        ask_id = await _gate(client, item_id)
        card = _only_card(factory_home)
        assert card.proposal.flow_agent == "build"
        approved = await _branch_start(client, card, pick=clicked, name=BRANCH)
        assert approved.status_code == 200, approved.text
        launch = await client.get(f"{FACTORY_WORK_ITEMS_PATH}/{item_id}/launch-opening", headers=START,
                                  params={"ask_id": ask_id})
        assert (launch.json()["state"], launch.json()["pick"]) == ("approved", {**ENGINE, **{
            name: value for name, value in pick.items() if name != "ask_first"}})
        session_id, prepared, go = await _go(client, card)
        assert go.status_code == 200, go.text
        task = await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed)
        workspace = Path(task.workspace_path)
        assert [Path(entry["path"]) for entry in prepared["worktrees"]] == [workspace]
        assert (task.task_mode, task.permission_mode.value) == ("plan", runs)
        planned = engine.configs[-1]
        assert (planned.task_mode, planned.permission_mode.value) == ("plan", runs)
        assert planned.network_access is False
        # Its branch's folder is in Cowork's own storage, which the macOS sandbox keeps the task out of unless it
        # holds the branch. Holding it, the task writes there in every mode that writes, and reads it in Read only.
        _, writable = task_private_rules(planned, workspace)
        assert (workspace in map(Path, writable)) is (runs != "read_only")
        prepare_launch(planned, workspace, "http://127.0.0.1:9", platform="darwin")
        plan = await asyncio.to_thread(open_plan, db_uri=factory_home.db_uri, service=service,
                                       session_id=session_id, flow_agent="build")
        assert (await approve_plan(client, plan)).status_code == 200
        await asyncio.to_thread(wait_for_build, service, engine, session_id, "build")
        built = engine.configs[-1]
        assert (built.task_mode, built.permission_mode.value) == ("build", runs)
        launch = prepare_launch(built, Path(task.workspace_path), "http://127.0.0.1:9", platform="linux")
        assert launch.sandbox_policy["type"] == ("readOnly" if runs == "read_only" else "workspaceWrite")


async def test_a_project_mode_changed_before_the_click_refuses_the_go(
    api, body, local_engine, factory_home, tmp_path, monkeypatch, add_work_item_project_resources,
):
    """A click carries the mode its card showed. Once the Project turns Read only, or no longer is, Build's Start makes
    no branch and Review's records no go, and each card stays open for a click on the current mode. A change between
    two other modes starts the agent alike, so the click holds."""
    service, _ = local_engine
    original = _parser_repository(tmp_path, add_work_item_project_resources)
    made = []
    make_one = work_item_branch._make_one

    def counted(git_run, **fields):
        made.append(fields["name"])
        return make_one(git_run, **fields)

    monkeypatch.setattr(work_item_branch, "_make_one", counted)
    async with api as client:
        item_id, _ = await _start_item(client, body, "feature")
        await _gate(client, item_id)
        build = _only_card(factory_home)
        _project_mode(factory_home, body["project_id"], "read_only")
        stale = await _branch_start(client, build, pick={**ENGINE, "engine_permission_mode": "supervised"}, name=BRANCH)
        assert (stale.status_code, stale.json()) == (409, {"error": "ask_changed"})
        # The stale click is refused before Git makes anything.
        assert made == [] and BRANCH not in git(original, "branch", "--list", BRANCH)
        assert _only_card(factory_home).opened_seq == build.opened_seq
        current = await _branch_start(client, build, pick={**ENGINE, "engine_permission_mode": "read_only"}, name=BRANCH)
        assert current.status_code == 200, current.text
        assert made == [BRANCH]
        session_id, _, go = await _go(client, build)
        assert go.status_code == 200, go.text
        await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed)

        await _gate(client, item_id)
        review = _only_card(factory_home)
        assert review.proposal.flow_agent == "review"
        _project_mode(factory_home, body["project_id"], "workspace")
        refused = await _answer(client, review, "start", pick={**ENGINE, "engine_permission_mode": "read_only"})
        assert (refused.status_code, refused.json()) == (409, {"reason": "go_changed"})
        assert _only_card(factory_home).opened_seq == review.opened_seq
        accepted = await _answer(client, review, "start", pick={**ENGINE, "engine_permission_mode": "full_access"})
        assert accepted.status_code == 200, accepted.text


async def test_ask_in_the_inbox_still_binds_the_project_mode_its_card_showed(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources,
):
    """Build runs read only on a Read only Project, so a click whose card showed Full access is
    refused once the Project is Read only, and the card stays open for a click on the current mode."""
    _parser_repository(tmp_path, add_work_item_project_resources)
    _project_mode(factory_home, body["project_id"], "full_access")
    async with api as client:
        item_id, _ = await _start_item(client, body, "feature")
        await _gate(client, item_id)
        build = _only_card(factory_home)
        _project_mode(factory_home, body["project_id"], "read_only")
        stale = await _branch_start(
            client, build, pick={**ENGINE, "engine_permission_mode": "full_access", "ask_first": True}, name=BRANCH,
        )
        assert (stale.status_code, stale.json()) == (409, {"error": "ask_changed"})
        assert _only_card(factory_home).opened_seq == build.opened_seq
        current = await _branch_start(
            client, build, pick={**ENGINE, "engine_permission_mode": "read_only", "ask_first": True}, name=BRANCH,
        )
        assert current.status_code == 200, current.text


async def test_a_project_mode_changed_as_code_mode_creates_the_task_reopens_the_card(
    api, body, local_engine, factory_home, tmp_path, monkeypatch, add_work_item_project_resources,
):
    """Code mode reads the Project's mode again when it creates the task. A Project turned Read only since the go
    check's read refuses the go as the go check does, so the card opens again on the current mode."""
    _, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    _project_mode(factory_home, body["project_id"], "full_access")
    creator = launch_routes.engine_task_creator

    def changed_first(*, db_uri):
        create = creator(db_uri=db_uri)

        def create_task(**fields):
            _project_mode(factory_home, body["project_id"], "read_only")
            return create(**fields)

        return create_task

    monkeypatch.setattr(launch_routes, "engine_task_creator", changed_first)
    async with api as client:
        item_id, _ = await _start_item(client, body, "feature")
        await _gate(client, item_id)
        card = _only_card(factory_home)
        clicked = await _branch_start(client, card, pick={**ENGINE, "engine_permission_mode": "full_access"}, name=BRANCH)
        assert clicked.status_code == 200, clicked.text
        _, _, refused = await _go(client, card)
    assert (refused.status_code, refused.json()) == (409, {"detail": "go_changed"})
    assert engine.configs == []
    reopened = _only_card(factory_home)
    assert (reopened.ask_id, reopened.state, reopened.launch_failure_reason) == (card.ask_id, "open", "permission_changed")
    assert reopened.permission == EnginePermission(engine_mode=PermissionMode.read_only, skips_asks=False)


async def test_a_project_mode_changed_after_the_click_refuses_the_launch_and_reopens_the_card(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources,
):
    """The go check reads the Project's mode again. A go for a Project that turned Read only since launches nothing,
    and its card opens again for a click on the current mode, which launches in it."""
    service, engine = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    async with api as client:
        item_id, _ = await _start_item(client, body, "feature")
        await _gate(client, item_id)
        card = _only_card(factory_home)
        clicked = await _branch_start(client, card, pick={**ENGINE, "engine_permission_mode": "supervised"}, name=BRANCH)
        assert clicked.status_code == 200, clicked.text
        _project_mode(factory_home, body["project_id"], "read_only")
        refused_session, _, refused = await _go(client, card)
        assert (refused.status_code, refused.json()) == (409, {"detail": "go_changed"})
        assert engine.configs == []
        # Desktop releases the refused session's hold, so the reopened card's Start can take the branch's folder.
        await _release(client, refused_session)
        reopened = _only_card(factory_home)
        assert (reopened.ask_id, reopened.state, reopened.launch_failure_reason) == (card.ask_id, "open", "permission_changed")
        assert reopened.opened_seq > card.opened_seq
        assert reopened.permission == EnginePermission(engine_mode=PermissionMode.read_only, skips_asks=False)
        again = await _branch_start(client, reopened, pick={**ENGINE, "engine_permission_mode": "read_only"}, name=BRANCH)
        assert again.status_code == 200, again.text
        session_id, _, go = await _go(client, reopened)
        assert go.status_code == 200, go.text
        task = await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed)
    assert (task.task_mode, task.permission_mode.value) == ("plan", "read_only")


async def test_a_project_changed_between_two_writing_modes_after_the_click_keeps_the_go(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources,
):
    """Build starts in Ask for approval on every Project that isn't Read only, so the go needs no second click."""
    service, _ = local_engine
    _parser_repository(tmp_path, add_work_item_project_resources)
    async with api as client:
        item_id, _ = await _start_item(client, body, "feature")
        await _gate(client, item_id)
        card = _only_card(factory_home)
        clicked = await _branch_start(client, card, pick={**ENGINE, "engine_permission_mode": "supervised"}, name=BRANCH)
        assert clicked.status_code == 200, clicked.text
        _project_mode(factory_home, body["project_id"], "full_access")
        session_id, _, go = await _go(client, card)
        assert go.status_code == 200, go.text
        task = await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed)
    assert (task.task_mode, task.permission_mode.value) == ("plan", "supervised")


@pytest.mark.parametrize(("request_mode", "reserved_mode", "project_mode", "refusal"), [
    ("full_access", "workspace", "full_access", "approved local Codex task"),
    ("workspace", "supervised", "workspace", "approved local Codex task"),
    ("full_access", "full_access", "supervised", "approved local Codex task"),
    ("workspace", "workspace", "full_access", "approved local Codex task"),
    ("workspace", "workspace", "workspace", "requires prepared repository worktrees"),
    ("full_access", "full_access", "full_access", "requires prepared repository worktrees"),
    ("supervised", "supervised", "full_access", "requires prepared repository worktrees"),
])
def test_a_factory_start_takes_only_the_mode_its_go_recorded(
    body, local_engine, factory_home, request_mode, reserved_mode, project_mode, refusal,
):
    """Code mode admits Approve for me and Full access for a Factory start only as the mode the go recorded and
    the Project's own, and every mode that writes only in the Factory's prepared worktrees."""
    service, engine = local_engine
    _project_mode(factory_home, body["project_id"], project_mode)
    ordinary = factory_home.home / "projects" / "alpha"
    ordinary.mkdir(parents=True, exist_ok=True)
    reservation = FactoryTaskWorkspace(
        session_id=str(uuid4()), skill_names=(), before_start=lambda digest: None, start_failed=lambda: None,
        permission_mode=PermissionMode(reserved_mode), writes_code=True, folders=(TaskWorkspace(
            folder_id="folder", folder_name="alpha", source_path=str(ordinary), workspace_path=str(ordinary),
            workspace_kind=WorkspaceKind.direct_folder, base_revision="0" * 40,
        ),),
    )
    request = SessionCreateRequest(
        project_id=body["project_id"], prompt="Build it", engine_id="codex", model="gpt", task_mode="plan",
        workspace_mode=WorkspaceMode.in_place, permission_mode=PermissionMode(request_mode),
    )
    with pytest.raises(ValueError, match=refusal):
        service.session_factory.begin(request, CREDS, "codex", "gpt", factory_workspace=reservation)
    assert not service.list_sessions().items and engine.configs == []


@pytest.mark.parametrize("shown", [
    *({"engine_permission_mode": mode.value} for mode in PermissionMode), {},
], ids=[*(mode.value for mode in PermissionMode), "no_mode"])
async def test_a_writing_role_cannot_use_the_ordinary_project_folder(
    api, body, local_engine, factory_home, monkeypatch, tmp_path, add_work_item_project_resources, shown,
):
    """A writer starts only in its branch's prepared worktree, in every mode it can run in, Read only included."""
    _, engine = local_engine
    if shown:
        _project_mode(factory_home, body["project_id"], shown["engine_permission_mode"])
    (factory_home.home / "projects" / "alpha").mkdir(parents=True, exist_ok=True)
    original = make_repository(tmp_path, "parser")
    add_work_item_project_resources(RepositoryResource(
        id="parser", name="parser", source_url="https://github.com/example/parser",
        local_path=str(original), default_branch="staging",
    ))
    # Simulate a faulty checkout provider returning only the ordinary Project folder.
    from cowork.factory import engine_launch
    ordinary = str(factory_home.home / "projects" / "alpha")
    monkeypatch.setattr(engine_launch, "engine_workspaces", lambda **_: (TaskWorkspace(
        folder_id="folder", folder_name="alpha", source_path=ordinary, workspace_path=ordinary,
        workspace_kind=WorkspaceKind.direct_folder,
    ),))
    async with api as client:
        item_id, _ = await _start_item(client, body, "feature")
        ask = await _gate(client, item_id)
        card = _only_card(factory_home)
        assert (await _branch_start(client, card, pick={**ENGINE, **shown})).status_code == 200
        session_id = str(uuid4())
        prepared = await prepare(client, card, session_id)
        assert prepared.status_code == 200, prepared.text
        go = await client.post(GO_CHECK_PATH, headers=DESKTOP, json={
            "session_id": session_id, "ask_id": ask, "harness": "codex_engine", "telemetry": "cowork",
            "harness_version": None, "expected_opened_seq": card.opened_seq,
        })
        assert (go.status_code, go.json()["detail"]) == (409, "engine_start_failed")
        assert engine.configs == []
        assert read_session_record(db_uri=factory_home.db_uri, session_id=session_id) is None


async def _started_writer(client, card, service, factory_home):
    assert (await _branch_start(client, card, pick=PICK)).status_code == 200
    session_id = str(uuid4())
    assert (await prepare(client, card, session_id)).status_code == 200
    assert (await start_engine(client, card, session_id)).status_code == 200
    await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed, timeout=20)
    return session_id


async def test_a_hold_released_before_the_first_turn_is_projected_keeps_the_projection_running(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources, caplog,
):
    from cowork.factory import branch_worktrees
    from cowork.factory.write_path import write_transaction

    service, _engine = local_engine
    source = make_repository(tmp_path, "source")
    add_work_item_project_resources(RepositoryResource(
        id="source", name="source", source_url="https://github.com/example/source", local_path=str(source),
        default_branch="staging",
    ))
    # Only the explicit drain below projects this session, after End's release commits.
    service.engine_events.store.on_event_written = None
    async with api as client:
        item_id, _ = await _start_item(client, body, "feature")
        await _gate(client, item_id)
        session_id = await _started_writer(client, _only_card(factory_home), service, factory_home)
        with write_transaction(db_uri=factory_home.db_uri) as db:
            assert branch_worktrees.release_in_transaction(session=db, session_id=session_id, owner=OWNER)
        await asyncio.to_thread(service.engine_events.drain, session_id=session_id)
    kinds = {kind for kind, in factory_home.rows(
        sql=f"SELECT kind FROM factory_events WHERE session_id = '{session_id}' AND source = 'engine'")}
    assert {"turn.started", "turn.ended"} <= kinds
    assert read_session_record(db_uri=factory_home.db_uri, session_id=session_id).confirmed_worktrees == []
    assert not any("Could not replay" in record.getMessage() for record in caplog.records)


async def test_an_ended_writers_code_task_can_be_deleted_and_its_controls_changed(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources,
):
    service, _engine = local_engine
    source = make_repository(tmp_path, "source")
    add_work_item_project_resources(RepositoryResource(
        id="source", name="source", source_url="https://github.com/example/source", local_path=str(source),
        default_branch="staging",
    ))
    async with api as client:
        item_id, _ = await _start_item(client, body, "feature")
        await _gate(client, item_id)
        session_id = await _started_writer(client, _only_card(factory_home), service, factory_home)
        await asyncio.to_thread(service.engine_events.drain, session_id=session_id)
        assert (await client.post(SESSION_END_PATH.format(session_id=session_id), headers=DESKTOP)).status_code == 204
        controls = await client.patch(f"/api/v1/coding/sessions/{session_id}", headers=WINDOW, json={"reasoning_effort": "low"})
        assert controls.status_code == 200, controls.text
        deleted = await client.delete(f"/api/v1/coding/sessions/{session_id}", headers=WINDOW)
        assert deleted.status_code in {200, 204}, deleted.text
    # The branch's folder stays for the work item's next agent.
    assert git(source, "branch", "--list", "work-item-fixture")
