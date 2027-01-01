"""The worktree routes, over desktop main's HTTP API, against real Git repositories.

FactoryBearerTokenMiddleware refuses these routes without desktop main's token,
also on a server started with authentication off.
test_the_routes_fail_closed_on_a_server_with_authentication_off takes
``_registration_store``, the second layer that refuses there, out of the way,
so its 401 can only come from the middleware. tests/test_window_proof_matrix.py
pins the middleware's path match for every route as well.
"""

from __future__ import annotations

import os
import re
import shutil
import sqlite3
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import anyio
import pytest
import sqlalchemy as sa
from alembic import command
from fastapi.testclient import TestClient
from sqlmodel import Session, SQLModel

from cowork import app_secret
from cowork.coding import project_workspaces
from cowork.coding.project_models import CodeProject, LocalFolderResource, ProjectCommand, RepositoryResource
from cowork.coding.workspace import WorkspaceError, WorkspaceManager
from cowork.common.settings.app_settings import get_app_settings
from cowork.db import session as db_session
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.factory import events, token_routes, worktree_routes
from cowork.factory import worktrees as worktrees_module
from cowork.factory.contract import LAUNCH_SEQ_HEADER
from cowork.factory.dialect import on_postgresql
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event
from cowork.factory.events import SessionLaunching, SessionLaunchingData
from cowork.factory.connection_rules import migration_engine
from cowork.factory.lineage import factory_alembic_config, run_factory_migrations
from cowork.factory.permission_contracts import AgentFolder
from cowork.factory.repository_import import add_repositories, preview_repositories
from cowork.factory.repository_import_contract import RepositoryImportSelection
from cowork.factory.session_end import end_session
from cowork.factory.work_item_contracts import NO_CODE_AGENTS, RepositorySelection, WorkItemCreate
from cowork.factory.work_item_branch import NoRepository, branch_repositories
from cowork.factory.work_items import WorkItemNotFound, create_work_item, get_work_item, get_work_item_in_transaction
from cowork.factory.write_path import read_transaction
from cowork.models.project import Project
from cowork.models.setting import Setting
from cowork.models.project_repository import ProjectRepository
from cowork.server import create_app
from cowork.services.project_repositories import ProjectRepositoryService
from cowork.services.projects import ProjectService
from tests._launch_handoff import PROOF, TOKEN

DESKTOP_ENV = {
    "PATH": os.environ["PATH"], "PROBE": "from-desktop", "COWORK_LEAKED": "1", "mindshub_key": "1",
    # The settings fold names with str.lower(), so they read this one as COWORK_KELVIN.
    "COWORK_KELVIN": "1",
    # The long s lowercases to itself, so the settings never read this one.
    "MINDſHUB_KEPT": "1",
    # Desktop main's own working folder, which no setup command may see.
    "PWD": "/desktop/main/cwd",
}
# Python writes the environment, not `sh -c env`: dash, Ubuntu's sh, drops a
# variable whose name isn't a shell identifier, such as MINDſHUB_KEPT.
WRITE_ENV = (
    "import os, pathlib; "
    "pathlib.Path('setup-env.txt').write_text(''.join(f'{name}={value}\\n' for name, value in os.environ.items()))"
)
SETUP = ProjectCommand(id="env", label="Write the environment", argv=[sys.executable, "-c", WRITE_ENV], phase="setup")
PRINT_ENV = ProjectCommand(id="print", label="Print the environment", argv=["env"], phase="setup")
WORKTREE_ID = re.compile(r"wt_[0-9a-f]{32}")


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", *args],
        cwd=repo, check=True, capture_output=True, text=True,
    ).stdout.strip()


def make_repository(root: Path, name: str) -> Path:
    """A checkout on main with a staging branch one commit behind, ignored env files and an include list."""
    repo = root / name
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    (repo / ".gitignore").write_text(".env.local\n.env.secret\nsetup-env.txt\n")
    (repo / ".worktreeinclude").write_text(".env.local\n")
    (repo / "README.md").write_text("one\n")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "one")
    git(repo, "branch", "staging")
    (repo / "README.md").write_text("two\n")
    git(repo, "commit", "-q", "-am", "two")
    (repo / ".env.local").write_text("LOCAL=1\n")
    (repo / ".env.secret").write_text("SECRET=1\n")
    return repo


def failing_filter(repo: Path, *, says: str = "lfs is missing") -> Path:
    """A required smudge filter on every file that exits 1, as git-lfs's does when
    git-lfs isn't on PATH. Cowork runs no repository hook in its own process, so a
    checkout fails on a filter, not a post-checkout hook. Removing the returned
    attributes file lets checkouts succeed again."""
    git(repo, "config", "filter.lfs-missing.smudge", f"sh -c 'echo {says} >&2; exit 1'")
    git(repo, "config", "filter.lfs-missing.clean", "cat")
    git(repo, "config", "filter.lfs-missing.required", "true")
    attributes = repo / ".git" / "info" / "attributes"
    attributes.write_text("* filter=lfs-missing\n")
    return attributes


def snapshot(repo: Path) -> dict[str, str]:
    """What the user's checkout must keep: HEAD, branch, status, branches, every commit and the ignore files."""
    exclude = repo / ".git" / "info" / "exclude"
    return {
        "head": git(repo, "rev-parse", "HEAD"),
        "branch": git(repo, "branch", "--show-current"),
        "status": git(repo, "status", "--porcelain", "--untracked-files=all"),
        "branches": git(repo, "for-each-ref", "--format=%(refname)", "refs/heads"),
        "commits": git(repo, "rev-list", "--all"),
        "gitignore": (repo / ".gitignore").read_text(),
        "exclude": exclude.read_text() if exclude.exists() else "",
    }


def worktree_list(repo: Path) -> list[dict[str, str]]:
    entries: list[dict[str, str]] = []
    for block in git(repo, "worktree", "list", "--porcelain").split("\n\n"):
        entry: dict[str, str] = {}
        for line in block.splitlines():
            key, _, value = line.partition(" ")
            entry[key] = value
        entries.append(entry)
    return entries


def setup_blocks(output: str) -> dict[str, list[str]]:
    """Each ``[repository] $ label`` block of a setup output, by its header line."""
    blocks: dict[str, list[str]] = {}
    current: list[str] = []
    for line in output.splitlines():
        if line.startswith("[") and "] $ " in line:
            current = blocks.setdefault(line, [])
        else:
            current.append(line)
    return blocks


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now


@pytest.fixture
def api(factory_home, factory_work_item_project, add_work_item_project_resources, tmp_path, monkeypatch, handoff_held):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "owner")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setenv("COWORK_AUTH_TOKEN", TOKEN)
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    # The sidecar runs with this; setup must not inherit it.
    monkeypatch.setenv("COWORK_SERVER_PORT", "26866")
    get_app_settings.cache_clear()
    run_factory_migrations(db_uri=factory_home.db_uri)
    worktrees_module._managers.clear()
    client = TestClient(create_app(), base_url="http://127.0.0.1", client=("127.0.0.1", 12345))
    client.headers["Authorization"] = f"Bearer {TOKEN}"
    client.headers[app_secret.WINDOW_PROOF_HEADER] = PROOF
    repos = tmp_path / "repos"
    repos.mkdir()

    def resource(name: str, *, commands: list[ProjectCommand] | None, local_path: Path | None) -> RepositoryResource:
        return RepositoryResource(
            id=name, name=name, source_url=f"https://github.com/example/{name}",
            local_path=str(local_path) if local_path else None, default_branch="staging", commands=commands or [],
        )

    class Api:
        home = factory_home.home
        db_uri = factory_home.db_uri
        project_id = factory_work_item_project

        @staticmethod
        def repository(name: str, *, commands: list[ProjectCommand] | None = None, checkout: bool = True) -> Path:
            repo = make_repository(repos, name)
            add_work_item_project_resources(resource(name, commands=commands, local_path=repo if checkout else None))
            return repo

        @staticmethod
        def folder(name: str) -> Path:
            """Add a plain folder outside the Cowork home to the Project, as its settings do."""
            path = tmp_path / "folders" / name
            path.mkdir(parents=True)
            add_work_item_project_resources(LocalFolderResource(id=name, name=name, path=str(path), computer_id="this-mac"))
            return path

        @staticmethod
        def move_project(path: Path) -> None:
            """Point the Project's own folder at ``path``."""
            factory_home.execute(sql="UPDATE projects SET path = ?", parameters=(str(path),))

        @staticmethod
        def point_checkout(name: str, path: Path, *, commands: list[ProjectCommand] | None = None) -> None:
            """Point the Project's repository at another checkout, as the Project settings do."""
            with Session(db_session.get_engine(factory_home.db_uri)) as session:
                scoped = ScopedSession(session, LOCAL_SCOPE)
                project = ProjectService(scoped).get_project(UUID(factory_work_item_project))
                service = ProjectRepositoryService(scoped)
                service.remove_resource(project, resource_id=name)
                service.add_resource(project, resource(name, commands=commands, local_path=path))

        @staticmethod
        def work_item(*selections: RepositorySelection, select_none: bool = False, kind: str | None = None) -> str:
            repositories = [] if select_none else (list(selections) if selections else None)
            item = create_work_item(
                db_uri=factory_home.db_uri, owner_user_id="owner", project_id=factory_work_item_project,
                item=WorkItemCreate(title="Read the request", repositories=repositories, work_kind=kind),
            )
            return item.id

        @staticmethod
        def launch_coordinator(session_id: str = "coord-1", *, owner: str = "owner", flow_agent: str = "coordinator",
                               work_item_id: str | None = None) -> None:
            """Record the coordinator's open launch, as the go check does before desktop main prepares."""
            append_event(db_uri=factory_home.db_uri, event=SessionLaunching(
                user_id=owner, project_id=factory_work_item_project, session_id=session_id, work_item_id=work_item_id,
                harness="claude_code", source="launcher",
                data=SessionLaunchingData(name="coord-alpha", flow_agent=flow_agent, mode="manual", launch_mode="own_login"),
            ))

        @staticmethod
        def end_coordinator(session_id: str = "coord-1") -> None:
            """End the coordinator as the user's End agent does, on its null work item."""
            end_session(db_uri=factory_home.db_uri, session_id=session_id)

        @staticmethod
        def prepare(work_item_id: str | None, *, session_id: str = "session-1", flow_agent: str = "start_work", env=None,
                    retry_setup=False):
            return client.post("/api/v1/factory/worktrees", json={
                "session_id": session_id, "work_item_id": work_item_id, "flow_agent": flow_agent,
                "env": DESKTOP_ENV if env is None else env, "retry_setup": retry_setup,
            })

        @staticmethod
        def restore(session_id: str = "session-1"):
            return client.post("/api/v1/factory/worktrees/restore", json={"session_id": session_id, "env": DESKTOP_ENV})

        @staticmethod
        def release(session_id: str = "session-1", *, seq: int | None = None):
            headers = {} if seq is None else {LAUNCH_SEQ_HEADER: str(seq)}
            return client.post("/api/v1/factory/worktrees/release", json={"session_id": session_id}, headers=headers)

        @staticmethod
        def delete(worktree_id: str):
            return client.delete(f"/api/v1/factory/worktrees/{worktree_id}")

        @staticmethod
        def manager() -> WorkspaceManager:
            return worktrees_module._manager()

        @staticmethod
        def without_proof():
            return {"Authorization": f"Bearer {TOKEN}"}

    try:
        yield Api
    finally:
        client.close()
        # A deleted worktree is removed on a background thread. Let it finish here, so it
        # never runs on into the next test on this worker.
        for manager in list(worktrees_module._managers.values()):
            assert manager.pending_removals.wait(60), "a worktree removal outlived its test"


@pytest.mark.parametrize("flow_agent", sorted(NO_CODE_AGENTS - {"coordinator"}))
def test_an_agent_that_writes_no_code_gets_a_detached_worktree_at_the_base_branch_and_the_checkout_is_untouched(
    api, flow_agent,
):
    repo = api.repository("server")
    (repo / "README.md").write_text("an edit the agent won't see\n")
    before = snapshot(repo)
    staging = git(repo, "rev-parse", "staging")

    response = api.prepare(api.work_item(), flow_agent=flow_agent)

    assert response.status_code == 200, response.text
    [entry] = response.json()["worktrees"]
    path = Path(entry["path"])
    assert WORKTREE_ID.fullmatch(entry["worktree_id"])
    assert path.is_relative_to(api.home / "factory" / "worktrees")
    assert not path.is_relative_to(repo)
    assert (entry["commit"], entry["source_dirty"], entry["reused"]) == (staging, True, False)
    factory = api.home / "factory"
    for folder in (factory, factory / "worktrees", path.parent.parent, path.parent, path):
        assert stat.S_IMODE(folder.stat().st_mode) == 0o700, folder
    listed = [item for item in worktree_list(repo) if item["worktree"] == str(path)]
    assert listed == [{"worktree": str(path), "HEAD": staging, "detached": ""}]
    assert (path / ".git").is_file(), "a linked worktree, never a copy"
    assert snapshot(repo) == before


@pytest.mark.parametrize(("remote", "keep_local_branch"), [("origin", True), ("upstream", False)])
def test_imported_default_uses_its_remote_tracking_commit_for_reader_and_coordinator(api, tmp_path, remote, keep_local_branch):
    parent = tmp_path / "team"
    parent.mkdir()
    repo = make_repository(parent, "server")
    git(repo, "remote", "add", remote, "https://github.com/example/server.git")
    tracking = f"refs/remotes/{remote}/staging"
    git(repo, "update-ref", tracking, "main")
    git(repo, "symbolic-ref", f"refs/remotes/{remote}/HEAD", tracking)
    if not keep_local_branch:
        git(repo, "branch", "-D", "staging")
    git(repo, "commit", "--allow-empty", "-m", "local-only work")
    expected = git(repo, "rev-parse", tracking)
    before = snapshot(repo)

    project_id = UUID(api.project_id)
    with read_transaction(db_uri=api.db_uri) as session:
        scoped = ScopedSession(session, LOCAL_SCOPE)
        project = ProjectService(scoped).get_project(project_id)
        revision = ProjectRepositoryService(scoped).code_project_for(project).settings_revision
    preview = preview_repositories(db_uri=api.db_uri, project_id=project_id, folder=str(parent))
    [row] = preview.rows
    assert (row.name, row.status) == ("server", "available")
    add_repositories(db_uri=api.db_uri, project_id=project_id, body=RepositoryImportSelection(
        folder=str(parent), names=[row.name], row_revisions={row.name: row.revision},
        expected_settings_revision=revision, preview_revision=preview.preview_revision,
    ))
    item = api.work_item()
    assert _agent_folder(api, item, "start_work") == AgentFolder(path=str(repo), base_ref=tracking)
    api.launch_coordinator()
    for answer in (api.prepare(item), api.prepare(None, session_id="coord-1", flow_agent="coordinator")):
        assert answer.status_code == 200, answer.text
        [entry] = answer.json()["worktrees"]
        assert entry["commit"] == git(Path(entry["path"]), "rev-parse", "HEAD") == expected
    assert snapshot(repo) == before


def test_two_repositories_get_one_worktree_each_with_the_first_as_the_working_folder(api):
    server, desktop = api.repository("server"), api.repository("desktop")
    item = api.work_item(RepositorySelection(resource_id="desktop"), RepositorySelection(resource_id="server"))

    entries = api.prepare(item).json()["worktrees"]

    assert [entry["resource_id"] for entry in entries] == ["desktop", "server"]
    for entry, repo in zip(entries, (desktop, server), strict=True):
        assert [item["HEAD"] for item in worktree_list(repo) if item["worktree"] == entry["path"]] == [
            git(repo, "rev-parse", "staging"),
        ]


def test_only_ignored_files_the_include_list_names_are_copied(api):
    repo = api.repository("server")
    (repo / "notes").mkdir()
    os.symlink("/etc/hosts", repo / ".env.link")
    (repo / ".worktreeinclude").write_text(".env.local\n.env.link\nREADME.md\nnotes/\n")
    (repo / ".gitignore").write_text(".env.local\n.env.secret\n.env.link\nsetup-env.txt\n")
    (repo / "notes" / "draft.md").write_text("untracked but not ignored\n")
    (repo / ".env.local").chmod(0o640)

    response = api.prepare(api.work_item()).json()

    path = Path(response["worktrees"][0]["path"])
    assert (path / ".env.local").read_text() == "LOCAL=1\n"
    assert stat.S_IMODE((path / ".env.local").stat().st_mode) == 0o640
    assert not (path / ".env.secret").exists()
    assert not (path / "notes").exists()
    assert os.readlink(path / ".env.link") == "/etc/hosts"
    assert (path / "README.md").read_text() == "one\n", "a tracked file comes from the base commit"
    assert response["setup"] is None, "nothing was skipped and no setup command ran"


def test_the_include_copy_skips_what_it_cannot_copy_names_it_and_copies_the_rest(api):
    repo = api.repository("server")
    nested = repo / "vendor" / "lib"
    nested.mkdir(parents=True)
    git(nested, "init", "-q", "-b", "main")
    (nested / "lib.py").write_text("x = 1\n")
    os.mkfifo(repo / "pipe")
    (repo / "locked.env").write_text("LOCKED=1\n")
    (repo / "locked.env").chmod(0)
    (repo / ".worktreeinclude").write_text(".env.local\nvendor/\npipe\nlocked.env\nzz.env\n")
    (repo / ".gitignore").write_text(".env.local\nvendor/\npipe\nlocked.env\nzz.env\n")
    (repo / "zz.env").write_text("LAST=1\n")

    try:
        response = api.prepare(api.work_item())
    finally:
        (repo / "locked.env").chmod(0o600)

    assert response.status_code == 200, response.text
    path = Path(response.json()["worktrees"][0]["path"])
    assert (path / ".env.local").read_text() == "LOCAL=1\n"
    assert (path / "zz.env").read_text() == "LAST=1\n", "a name after a skipped one is still copied"
    assert not (path / "vendor").exists() and not (path / "pipe").exists() and not (path / "locked.env").exists()
    setup = response.json()["setup"]
    assert (setup["ok"], setup["timed_out"]) == (True, False)
    # Git lists no FIFO, so the pipe never reaches the copy.
    assert setup["output"].splitlines() == [
        "[server] skipped locked.env: Permission denied",
        "[server] skipped vendor/lib/: not a file or a link",
    ]


def test_the_include_copy_skips_a_special_file_the_listing_names(tmp_path):
    source, worktree = tmp_path / "checkout", tmp_path / "worktree"
    source.mkdir()
    worktree.mkdir()
    (source / ".worktreeinclude").write_text("pipe\n")
    os.mkfifo(source / "pipe")

    class Listing:
        def run(self, cwd, *args, **options):
            return subprocess.CompletedProcess(args, 0, stdout="pipe\0", stderr="")

    notes = worktrees_module._copy_included(Listing(), repository="server", source_path=str(source), path=str(worktree))

    assert notes == ["[server] skipped pipe: not a file or a link"]
    assert list(worktree.iterdir()) == []


def test_the_include_copy_never_writes_through_a_link_the_base_commit_tracks(api, tmp_path):
    repo = api.repository("server")
    outside = tmp_path / "outside"
    outside.mkdir()
    git(repo, "checkout", "-q", "staging")
    os.symlink(outside, repo / "config")
    git(repo, "add", "config")
    git(repo, "commit", "-q", "-m", "config is a link")
    git(repo, "checkout", "-q", "main")
    (repo / "config").mkdir()
    (repo / "config" / ".env.local").write_text("SECRET=1\n")
    (repo / ".worktreeinclude").write_text("config/.env.local\n")

    response = api.prepare(api.work_item())

    assert response.status_code == 200, response.text
    path = Path(response.json()["worktrees"][0]["path"])
    assert (path / "config").is_symlink()
    assert list(outside.iterdir()) == []
    [line] = response.json()["setup"]["output"].splitlines()
    assert line.startswith("[server] skipped config/.env.local: ")


def test_a_failed_include_listing_is_reported_in_the_setup_output(tmp_path):
    (tmp_path / ".worktreeinclude").write_text(".env.local\n")

    class BrokenCheckIgnore:
        def run(self, cwd, *args, **options):
            if args[0] == "ls-files":
                return subprocess.CompletedProcess(args, 0, stdout=".env.local\0", stderr="")
            return subprocess.CompletedProcess(args, 128, stdout="", stderr="fatal: index file corrupt")

    notes = worktrees_module._copy_included(
        BrokenCheckIgnore(), repository="server", source_path=str(tmp_path), path=str(tmp_path / "worktree"),
    )

    assert notes == ["[server] could not list the .worktreeinclude files: fatal: index file corrupt"]


def test_setup_runs_in_the_environment_desktop_main_sent_without_cowork_variables(api):
    api.repository("server", commands=[SETUP])

    response = api.prepare(api.work_item()).json()

    assert response["setup"]["ok"] is True
    assert response["setup"]["timed_out"] is False
    written = (Path(response["worktrees"][0]["path"]) / "setup-env.txt").read_text().splitlines()
    assert "PROBE=from-desktop" in written
    assert "MINDſHUB_KEPT=1" in written
    assert [line for line in written if line.lower().startswith(("cowork_", "mindshub_"))] == []


def test_each_repositorys_setup_sees_its_own_worktree_as_pwd(api):
    api.repository("server", commands=[PRINT_ENV])
    api.repository("desktop", commands=[PRINT_ENV])
    item = api.work_item(RepositorySelection(resource_id="desktop"), RepositorySelection(resource_id="server"))

    response = api.prepare(item).json()

    paths = {entry["resource_id"]: entry["path"] for entry in response["worktrees"]}
    blocks = setup_blocks(response["setup"]["output"])
    assert list(blocks) == ["[desktop] $ Print the environment", "[server] $ Print the environment"]
    for name in ("desktop", "server"):
        assert [line for line in blocks[f"[{name}] $ Print the environment"] if line.startswith("PWD=")] == [
            f"PWD={paths[name]}",
        ]


def test_a_failed_setup_answers_ok_false_with_its_output(api):
    failing = ProjectCommand(id="fail", label="Fail", argv=["sh", "-c", "echo broke >&2; exit 3"], phase="setup")
    api.repository("server", commands=[failing])

    setup = api.prepare(api.work_item()).json()["setup"]

    assert setup == {"ok": False, "timed_out": False, "output": "[server] $ Fail\nbroke"}


def test_a_setup_command_that_passes_600_seconds_answers_timed_out_with_what_it_printed(api, monkeypatch):
    api.repository("server", commands=[SETUP])
    clock = FakeClock()

    def stopped(*args, **kwargs):
        # The runner's own timeout is the one timed_out reads.
        assert kwargs["timeout"] == worktrees_module.SETUP_TIMEOUT_SECONDS
        clock.now += kwargs["timeout"]
        raise subprocess.TimeoutExpired(
            cmd=args[0], timeout=kwargs["timeout"], output=b"installing\n", stderr=b"stuck on the lockfile\n",
        )

    # Only the setup runner's clock and subprocess: git and the test client keep the real ones.
    monkeypatch.setattr(worktrees_module, "time", SimpleNamespace(monotonic=clock.monotonic))
    monkeypatch.setattr(project_workspaces, "subprocess", SimpleNamespace(
        run=stopped, TimeoutExpired=subprocess.TimeoutExpired,
    ))

    setup = api.prepare(api.work_item()).json()["setup"]

    assert (setup["ok"], setup["timed_out"]) == (False, True)
    assert setup["output"].splitlines()[:3] == ["[server] $ Write the environment", "installing", "stuck on the lockfile"]
    assert setup["output"].endswith("timed out after 600 seconds")


def test_setup_starts_no_command_after_its_budget_and_names_each_one_skipped(api, monkeypatch):
    first = ProjectCommand(id="first", label="First", argv=["first"], phase="setup")
    second = ProjectCommand(id="second", label="Second", argv=["second"], phase="setup")
    third = ProjectCommand(id="third", label="Third", argv=["third"], phase="setup")
    api.repository("server", commands=[first, second])
    api.repository("desktop", commands=[third])
    item = api.work_item(RepositorySelection(resource_id="server"), RepositorySelection(resource_id="desktop"))
    clock = FakeClock()
    ran: list[str] = []

    def slow(argv, **kwargs):
        ran.append(argv[0])
        clock.now += worktrees_module.SETUP_BUDGET_SECONDS + 1
        return subprocess.CompletedProcess(argv, 0, stdout="done", stderr="")

    monkeypatch.setattr(worktrees_module, "time", SimpleNamespace(monotonic=clock.monotonic))
    monkeypatch.setattr(project_workspaces, "subprocess", SimpleNamespace(
        run=slow, TimeoutExpired=subprocess.TimeoutExpired,
    ))

    setup = api.prepare(item).json()["setup"]

    assert ran == ["first"]
    assert (setup["ok"], setup["timed_out"]) == (False, True)
    assert setup["output"] == (
        "[server] $ First\ndone\n"
        "[server] $ Second\nskipped: setup passed its 1800-second budget\n"
        "[desktop] $ Third\nskipped: setup passed its 1800-second budget"
    )


def test_the_setup_budget_counts_the_git_steps_and_the_copy_before_setup(api, monkeypatch):
    api.repository("server", commands=[SETUP])
    clock = FakeClock()
    copy = worktrees_module._copy_included

    def slow_copy(*args, **kwargs):
        clock.now += worktrees_module.SETUP_BUDGET_SECONDS + 1
        return copy(*args, **kwargs)

    monkeypatch.setattr(worktrees_module, "time", SimpleNamespace(monotonic=clock.monotonic))
    monkeypatch.setattr(worktrees_module, "_copy_included", slow_copy)

    prepared = api.prepare(api.work_item()).json()

    path = Path(prepared["worktrees"][0]["path"])
    assert (path / ".env.local").exists() and not (path / "setup-env.txt").exists()
    assert prepared["setup"] == {
        "ok": False, "timed_out": True,
        "output": "[server] $ Write the environment\nskipped: setup passed its 1800-second budget",
    }


def test_desktop_mains_deadline_covers_the_setup_budget_one_last_command_and_gits_time():
    # the cowork repository's src/main/factory/worktrees.ts PREPARE_DEADLINE_MS, in seconds.
    desktop_deadline = 2_700
    gits_time = 300

    assert worktrees_module.SETUP_BUDGET_SECONDS + worktrees_module.SETUP_TIMEOUT_SECONDS + gits_time == desktop_deadline


def test_the_setup_output_names_each_repository_and_keeps_its_end(api):
    fill = ProjectCommand(id="fill", label="Fill", argv=["sh", "-c", "head -c 40000 /dev/zero | tr '\\0' x"], phase="setup")
    fail = ProjectCommand(id="fail", label="Fail", argv=["sh", "-c", "echo the error; exit 1"], phase="setup")
    api.repository("server", commands=[fill])
    api.repository("desktop", commands=[fail])
    item = api.work_item(RepositorySelection(resource_id="server"), RepositorySelection(resource_id="desktop"))

    setup = api.prepare(item).json()["setup"]

    assert setup["ok"] is False
    assert len(setup["output"]) == worktrees_module.SETUP_OUTPUT_MAX_CHARS
    assert setup["output"].startswith("x")
    assert setup["output"].endswith("x\n[desktop] $ Fail\nthe error")


def test_the_runner_keeps_the_end_of_what_a_timed_out_command_printed(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    get_app_settings.cache_clear()
    printed = "y" * 40_000 + "\nthe last line"

    def stopped(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=args[0], timeout=kwargs["timeout"], output=printed.encode(), stderr=None)

    monkeypatch.setattr(project_workspaces, "subprocess", SimpleNamespace(
        run=stopped, TimeoutExpired=subprocess.TimeoutExpired,
    ))
    workspace = project_workspaces.TaskWorkspace(
        folder_id="r", folder_name="r", source_path=str(tmp_path), workspace_path=str(tmp_path),
        workspace_kind=project_workspaces.WorkspaceKind.direct_folder,
    )

    result = project_workspaces.ProjectCommandRunner._run_one(SETUP, workspace, {})

    assert result.return_code == -1
    assert len(result.output) == 32_000
    assert result.output.endswith(f"the last line\nCommand '{SETUP.argv}' timed out after 600 seconds")


def test_a_project_with_no_repository_answers_its_folder_with_no_id_and_writes_nothing_there(api, tmp_path):
    folder = tmp_path / "outside" / "alpha"
    folder.mkdir(parents=True)
    api.move_project(folder)
    (folder / "page.md").write_text("kept\n")
    before = sorted(folder.rglob("*"))

    response = api.prepare(api.work_item()).json()

    assert response == {
        "worktrees": [{
            "worktree_id": None, "resource_id": None, "path": str(folder), "commit": None,
            "source_dirty": False, "reused": False, "uncommitted": [],
        }],
        "setup": None, "ports": {},
    }
    assert api.release().json() == {"removed": []}
    assert sorted(folder.rglob("*")) == before


@pytest.mark.parametrize("kind", ["feature", "docs", None])
def test_a_project_whose_folder_is_in_the_cowork_home_runs_in_a_private_folder_and_writes_nothing_there(
    api, factory_home, kind,
):
    folder = api.home / "projects" / "alpha"
    folder.mkdir(parents=True)
    (folder / "page.md").write_text("kept\n")
    before = sorted(folder.rglob("*"))

    response = api.prepare(api.work_item(kind=kind))

    assert response.status_code == 200, response.text
    [entry] = response.json()["worktrees"]
    private = api.home / "factory" / "worktrees" / "workspaces" / "session-1" / "private"
    assert (entry["resource_id"], entry["path"], entry["commit"]) == (None, str(private), None)
    assert entry["worktree_id"] is not None and private.is_dir()
    assert factory_home.rows(sql="SELECT kind FROM factory_worktrees") == [("private_folder",)]
    assert sorted(folder.rglob("*")) == before


def test_the_projects_listed_folders_are_where_its_work_runs_and_release_keeps_them(api, factory_home):
    first, second = api.folder("notes"), api.folder("site")
    (first / "page.md").write_text("kept\n")

    response = api.prepare(api.work_item(kind="feature"))

    assert response.status_code == 200, response.text
    assert [(entry["resource_id"], entry["path"], entry["worktree_id"]) for entry in response.json()["worktrees"]] == [
        ("notes", str(first), None), ("site", str(second), None),
    ]
    assert factory_home.rows(sql="SELECT kind, position FROM factory_worktrees ORDER BY position") == [
        ("project_folder", 0), ("project_folder", 1),
    ]
    assert api.release().json() == {"removed": []}
    assert (first / "page.md").read_text() == "kept\n" and second.is_dir()
    assert [entry["path"] for entry in api.restore().json()["worktrees"]] == [str(first), str(second)]


def test_a_listed_folder_that_leaves_the_project_is_refused_at_restore(api, factory_home):
    api.folder("notes")
    api.prepare(api.work_item())
    with Session(db_session.get_engine(factory_home.db_uri)) as session:
        scoped = ScopedSession(session, LOCAL_SCOPE)
        project = ProjectService(scoped).get_project(UUID(api.project_id))
        ProjectRepositoryService(scoped).remove_resource(project, resource_id="notes")

    assert api.restore().json() == {"error": "checkout_failed", "git": "The Project's folder is no longer in this Project"}


def test_a_checkout_with_no_remote_runs_in_place_as_a_plain_folder(api, factory_home, add_work_item_project_resources, tmp_path):
    (tmp_path / "scratch").mkdir()
    checkout = make_repository(tmp_path / "scratch", "notes")
    head = git(checkout, "rev-parse", "HEAD")
    add_work_item_project_resources(RepositoryResource(id="notes", name="notes", local_path=str(checkout), computer_id="this-mac"))

    work_item_id = api.work_item(kind="feature")
    response = api.prepare(work_item_id)

    assert response.status_code == 200, response.text
    assert [(entry["resource_id"], entry["path"]) for entry in response.json()["worktrees"]] == [("notes", str(checkout))]
    assert factory_home.rows(sql="SELECT kind FROM factory_worktrees") == [("project_folder",)]
    assert factory_home.rows(sql="SELECT count(*) FROM factory_work_item_repositories") == [(0,)]
    assert len(worktree_list(checkout)) == 1 and git(checkout, "rev-parse", "HEAD") == head


def test_a_project_folder_entry_stays_when_the_project_lists_a_folder_later(api, tmp_path):
    folder = tmp_path / "outside" / "alpha"
    folder.mkdir(parents=True)
    api.move_project(folder)
    entry = api.prepare(api.work_item()).json()["worktrees"][0]
    api.folder("notes")

    assert api.restore().json()["worktrees"] == [{**entry, "reused": True}]


def test_a_project_folder_entry_whose_folder_moved_into_the_cowork_home_is_refused_at_restore(api, tmp_path):
    folder = tmp_path / "outside" / "alpha"
    folder.mkdir(parents=True)
    api.move_project(folder)
    api.prepare(api.work_item())
    inside = api.home / "projects" / "alpha"
    inside.mkdir(parents=True)
    api.move_project(inside)

    assert api.restore().json() == {
        "error": "checkout_failed",
        "git": "The Project's folder is inside Cowork's private storage, where no agent may work. Start a new session",
    }


def test_a_projects_own_outside_folder_comes_first_and_a_folder_named_twice_is_kept_once(
    api, tmp_path, add_work_item_project_resources,
):
    own = tmp_path / "outside" / "alpha"
    own.mkdir(parents=True)
    api.move_project(own)
    notes = api.folder("notes")
    link = tmp_path / "outside" / "notes-link"
    link.symlink_to(notes)
    add_work_item_project_resources(LocalFolderResource(id="again", name="again", path=str(link), computer_id="this-mac"))

    entries = api.prepare(api.work_item()).json()["worktrees"]

    assert [(entry["resource_id"], entry["path"]) for entry in entries] == [(None, str(own)), ("notes", str(notes))]


def test_a_projects_own_folder_that_is_also_a_listed_checkout_carries_that_checkouts_resource_id(
    api, tmp_path, add_work_item_project_resources,
):
    """A Project made from its repositories' folders has the first one as its own folder too. The agent's working
    folder then carries that repository's id, so the repository's answers, such as its Claude Code trust, reach it."""
    (tmp_path / "outside").mkdir()
    first = make_repository(tmp_path / "outside", "repo-01")
    second = make_repository(tmp_path / "outside", "repo-02")
    api.move_project(first)
    add_work_item_project_resources(
        RepositoryResource(id="repo-01", name="repo-01", local_path=str(first), computer_id="this-mac"),
        RepositoryResource(id="repo-02", name="repo-02", local_path=str(second), computer_id="this-mac"),
    )

    entries = api.prepare(api.work_item()).json()["worktrees"]

    assert [(entry["resource_id"], entry["path"]) for entry in entries] == [("repo-01", str(first)), ("repo-02", str(second))]
    assert api.restore().json()["worktrees"] == [{**entry, "reused": True} for entry in entries]


@pytest.mark.parametrize(("where", "kept"), [
    ("inside_the_home", False), ("a_link_into_the_home", False),
    ("outside", True), ("the_homes_parent", True), ("a_sibling_with_the_homes_prefix", True),
])
def test_a_listed_folder_is_left_out_only_when_it_is_inside_the_cowork_home(
    api, tmp_path, add_work_item_project_resources, where, kept,
):
    target = {
        "inside_the_home": api.home / "notes",
        "a_link_into_the_home": tmp_path / "outside" / "link",
        "outside": tmp_path / "outside" / "notes",
        "the_homes_parent": api.home.parent,
        "a_sibling_with_the_homes_prefix": api.home.parent / f"{api.home.name}-notes",
    }[where]
    if where == "a_link_into_the_home":
        (api.home / "linked").mkdir(parents=True)
        target.parent.mkdir(parents=True)
        target.symlink_to(api.home / "linked")
    else:
        target.mkdir(parents=True, exist_ok=True)
    add_work_item_project_resources(LocalFolderResource(id="notes", name="notes", path=str(target), computer_id="this-mac"))

    [entry] = api.prepare(api.work_item()).json()["worktrees"]

    private = api.home / "factory" / "worktrees" / "workspaces" / "session-1" / "private"
    assert (entry["resource_id"], entry["path"]) == (("notes", str(target)) if kept else (None, str(private)))


def test_an_unlaunched_session_takes_the_projects_folders_as_they_are_now(api):
    (api.home / "projects" / "alpha").mkdir(parents=True)
    work_item_id = api.work_item()
    [private] = api.prepare(work_item_id).json()["worktrees"]
    assert private["resource_id"] is None and private["worktree_id"] is not None
    notes = api.folder("notes")

    refused = api.prepare(work_item_id)

    assert (refused.status_code, refused.json()) == (422, {
        "error": "checkout_failed",
        "git": "The repositories, base branches or folders changed after preparation. Release the folders and retry.",
    })
    assert api.release().status_code == 200
    prepared = api.prepare(work_item_id)
    assert [(entry["resource_id"], entry["path"]) for entry in prepared.json()["worktrees"]] == [("notes", str(notes))]


@pytest.mark.parametrize("kind", ["feature", "small_fix", "debug", "pr_review", "refactor", "tests", "dependency_update", "security"])
def test_a_work_item_of_a_code_kind_that_selects_no_repository_is_refused(api, factory_home, kind):
    repo = api.repository("server")

    response = api.prepare(api.work_item(select_none=True, kind=kind))

    assert (response.status_code, response.json()) == (422, {"error": "no_repository_selected", "git": None})
    assert factory_home.rows(sql="SELECT count(*) FROM factory_worktrees") == [(0,)]
    assert len(worktree_list(repo)) == 1


@pytest.mark.parametrize("kind", ["docs", "ops", "architecture", "general", None])
def test_a_work_item_that_selects_no_repository_and_writes_no_code_gets_an_empty_private_folder(api, kind):
    repo = api.repository("server")

    response = api.prepare(api.work_item(select_none=True, kind=kind))

    assert response.status_code == 200, response.text
    [entry] = response.json()["worktrees"]
    path = Path(entry["path"])
    assert WORKTREE_ID.fullmatch(entry["worktree_id"])
    assert (entry["resource_id"], entry["commit"], entry["source_dirty"], entry["reused"]) == (None, None, False, False)
    assert response.json()["setup"] is None
    assert path == api.home / "factory" / "worktrees" / "workspaces" / "session-1" / "private"
    assert list(path.iterdir()) == []
    assert stat.S_IMODE(path.stat().st_mode) == 0o700
    assert len(worktree_list(repo)) == 1

    (path / "notes.md").write_text("the agent's\n")
    assert api.release().json() == {"removed": [entry["worktree_id"]]}
    assert not path.exists()
    assert api.restore().json() == {"worktrees": [entry], "setup": None, "ports": {}}
    assert list(path.iterdir()) == []
    assert stat.S_IMODE(path.stat().st_mode) == 0o700
    (path / "notes.md").write_text("kept\n")
    assert api.restore().json()["worktrees"] == [{**entry, "reused": True}]
    assert (path / "notes.md").read_text() == "kept\n"


def test_a_missing_base_branch_is_refused_naming_it_and_nothing_is_left(api, factory_home):
    repo = api.repository("server")
    before = snapshot(repo)

    response = api.prepare(api.work_item(RepositorySelection(resource_id="server", base_branch="release")))

    assert response.status_code == 422
    assert response.json()["error"] == "base_branch_missing"
    assert response.json()["git"].startswith("Repository server has no branch release: fatal: ")
    assert len(worktree_list(repo)) == 1
    assert factory_home.rows(sql="SELECT count(*) FROM factory_worktrees") == [(0,)]
    assert not (api.home / "factory" / "worktrees" / "workspaces" / "session-1").exists()
    assert snapshot(repo) == before


def test_a_tag_as_the_base_is_refused_as_not_a_branch(api):
    repo = api.repository("server")
    git(repo, "tag", "v1", "staging")

    response = api.prepare(api.work_item(RepositorySelection(resource_id="server", base_branch="v1")))

    assert response.json() == {"error": "base_branch_missing", "git": "Repository server has no branch v1: v1 is not a branch"}


def test_the_second_repository_failing_removes_the_first_ones_worktree(api, factory_home):
    first, _ = api.repository("server"), api.repository("desktop")
    item = api.work_item(
        RepositorySelection(resource_id="server"), RepositorySelection(resource_id="desktop", base_branch="release"),
    )

    assert api.prepare(item).status_code == 422
    assert len(worktree_list(first)) == 1
    assert not (api.home / "factory" / "worktrees" / "workspaces" / "session-1" / "server").exists()
    assert factory_home.rows(sql="SELECT count(*) FROM factory_worktrees") == [(0,)]


def test_a_folder_the_rollback_cannot_remove_still_answers_the_refusal_and_the_rest_go(api, monkeypatch):
    server, desktop = api.repository("server"), api.repository("desktop")
    api.repository("third")
    item = api.work_item(
        RepositorySelection(resource_id="server"), RepositorySelection(resource_id="desktop"),
        RepositorySelection(resource_id="third", base_branch="release"),
    )
    clear = worktrees_module._discard

    def stuck_on_server(manager, *, session_id, name, source_path, path):
        if name == "server":
            raise PermissionError("the folder is busy")
        clear(manager, session_id=session_id, name=name, source_path=source_path, path=path)

    monkeypatch.setattr(worktrees_module, "_discard", stuck_on_server)

    response = api.prepare(item)

    assert (response.status_code, response.json()["error"]) == (422, "base_branch_missing")
    assert len(worktree_list(desktop)) == 1
    assert len(worktree_list(server)) == 2, "only the stuck one stays"


@pytest.mark.parametrize("flow_agent", ["build", "review", "debug"])
def test_an_agent_that_writes_code_requires_its_approved_opening(api, flow_agent):
    api.repository("server")

    response = api.prepare(api.work_item(), flow_agent=flow_agent)

    assert (response.status_code, response.json()["error"]) == (422, "checkout_failed")


def test_the_coordinator_gets_each_project_repository_at_its_default_branch_with_no_copy_or_setup(api, factory_home):
    server = api.repository("server", commands=[SETUP])
    desktop = api.repository("desktop", commands=[SETUP])
    before = {repo: snapshot(repo) for repo in (server, desktop)}
    api.launch_coordinator()

    response = api.prepare(None, session_id="coord-1", flow_agent="coordinator")

    assert response.status_code == 200, response.text
    prepared = response.json()
    assert prepared["setup"] is None
    assert [entry["resource_id"] for entry in prepared["worktrees"]] == ["server", "desktop"]
    for entry, repo in zip(prepared["worktrees"], (server, desktop), strict=True):
        path = Path(entry["path"])
        assert WORKTREE_ID.fullmatch(entry["worktree_id"])
        assert entry["commit"] == git(repo, "rev-parse", "staging")
        assert [item for item in worktree_list(repo) if item["worktree"] == str(path)] == [
            {"worktree": str(path), "HEAD": entry["commit"], "detached": ""},
        ]
        assert not (path / ".env.local").exists(), "no .worktreeinclude copy"
        assert not (path / "setup-env.txt").exists(), "no setup command ran"
        assert snapshot(repo) == before[repo]
    rows = factory_home.rows(sql="SELECT work_item_id, project_id, prepared_at IS NOT NULL FROM factory_worktrees")
    assert rows == [(None, api.project_id, 1)] * 2
    again = api.prepare(None, session_id="coord-1", flow_agent="coordinator").json()
    assert [entry["reused"] for entry in again["worktrees"]] == [True, True]


def test_the_coordinators_worktrees_restore_and_release_without_setup(api, factory_home):
    repo = api.repository("server", commands=[SETUP])
    api.launch_coordinator()
    [entry] = api.prepare(None, session_id="coord-1", flow_agent="coordinator").json()["worktrees"]
    path = Path(entry["path"])

    assert api.delete(entry["worktree_id"]).json() == {"removed": True}
    assert not path.exists()
    restored = api.restore("coord-1").json()
    assert restored == {"worktrees": [{**entry, "source_dirty": False, "reused": False}], "setup": None, "ports": {}}
    assert not (path / "setup-env.txt").exists()
    assert factory_home.rows(sql="SELECT removed_at, prepared_at IS NOT NULL FROM factory_worktrees") == [(None, 1)]

    assert api.release("coord-1").json() == {"removed": [entry["worktree_id"]]}
    assert not path.exists()
    assert [item["worktree"] for item in worktree_list(repo)] == [str(repo)]


def test_a_coordinator_in_a_project_with_no_repository_gets_the_projects_folder(api, factory_home, tmp_path):
    folder = tmp_path / "outside" / "alpha"
    folder.mkdir(parents=True)
    api.move_project(folder)
    api.launch_coordinator()

    response = api.prepare(None, session_id="coord-1", flow_agent="coordinator")

    assert response.json() == {"worktrees": [{
        "worktree_id": None, "resource_id": None, "path": str(folder), "commit": None, "source_dirty": False,
        "reused": False, "uncommitted": [],
    }], "setup": None, "ports": {}}
    assert factory_home.rows(sql="SELECT kind, work_item_id, project_id FROM factory_worktrees") == [
        ("project_folder", None, api.project_id),
    ]


def test_a_coordinator_whose_project_folder_is_in_the_cowork_home_gets_a_private_folder(api, factory_home):
    (api.home / "projects" / "alpha").mkdir(parents=True)
    api.launch_coordinator()

    response = api.prepare(None, session_id="coord-1", flow_agent="coordinator")

    assert response.status_code == 200, response.text
    private = api.home / "factory" / "worktrees" / "workspaces" / "coord-1" / "private"
    assert [entry["path"] for entry in response.json()["worktrees"]] == [str(private)]
    assert factory_home.rows(sql="SELECT kind, work_item_id, project_id FROM factory_worktrees") == [
        ("private_folder", None, api.project_id),
    ]


def test_a_coordinator_reads_a_checkout_with_no_remote_in_place(api, factory_home, add_work_item_project_resources, tmp_path):
    (tmp_path / "scratch").mkdir()
    checkout = make_repository(tmp_path / "scratch", "notes")
    add_work_item_project_resources(RepositoryResource(id="notes", name="notes", local_path=str(checkout), computer_id="this-mac"))
    api.launch_coordinator()

    response = api.prepare(None, session_id="coord-1", flow_agent="coordinator")

    assert response.status_code == 200, response.text
    assert [(entry["resource_id"], entry["path"], entry["worktree_id"]) for entry in response.json()["worktrees"]] == [
        ("notes", str(checkout), None),
    ]
    assert factory_home.rows(sql="SELECT kind FROM factory_worktrees") == [("project_folder",)]
    assert len(worktree_list(checkout)) == 1


@pytest.mark.parametrize("launch", [
    None, {"owner": "someone-else"}, {"flow_agent": "start_work", "work_item_id": "wi_1"}, "ended",
])
def test_a_coordinator_prepare_needs_the_owners_open_coordinator_launch(api, factory_home, launch):
    repo = api.repository("server")
    if launch == "ended":
        api.launch_coordinator()
        api.end_coordinator()
    elif launch is not None:
        api.work_item()
        api.launch_coordinator(**launch)

    response = api.prepare(None, session_id="coord-1", flow_agent="coordinator")

    assert (response.status_code, response.json()) == (404, {"error": "session_not_found"})
    assert len(worktree_list(repo)) == 1
    assert factory_home.rows(sql="SELECT count(*) FROM factory_worktrees") == [(0,)]


@pytest.mark.parametrize(("flow_agent", "work_item"), [("coordinator", True), ("start_work", False)])
def test_only_the_coordinator_prepares_on_no_work_item(api, factory_home, flow_agent, work_item):
    api.repository("server")
    api.launch_coordinator()

    response = api.prepare(api.work_item() if work_item else None, session_id="coord-1", flow_agent=flow_agent)

    assert response.status_code == 422
    assert factory_home.rows(sql="SELECT count(*) FROM factory_worktrees") == [(0,)]


#: The head published right before the coordinator revision. Rolling back to it
#: undoes the coordinator revision and every revision after it in the chain.
HEAD_BELOW_COORDINATOR_WORKTREES = "bc5b137184e2"


def roll_back_coordinator_worktrees(factory_home) -> None:
    engine = migration_engine(db_uri=factory_home.db_uri)
    try:
        with engine.begin() as connection:
            config = factory_alembic_config()
            config.attributes["connection"] = connection
            command.downgrade(config, HEAD_BELOW_COORDINATOR_WORKTREES)
    finally:
        engine.dispose()


@pytest.mark.sqlite_only
def test_branch_revision_preserves_legacy_reader_and_guards_live_branch_folder(api, factory_home):
    api.repository("server")
    item = api.work_item()
    reader = api.prepare(item, session_id="legacy-reader").json()["worktrees"][0]
    folder = api.prepare(item, session_id="branch-fixture").json()["worktrees"][0]
    engine = migration_engine(db_uri=factory_home.db_uri)
    try:
        def move(operation, target):
            with engine.begin() as connection:
                config = factory_alembic_config()
                config.attributes["connection"] = connection
                operation(config, target)

        move(command.downgrade, "0584b2e637c0")
        move(command.upgrade, "b3a911077a01")
        assert not factory_home.rows(sql="SELECT worktree_id FROM factory_branch_worktrees")
        with factory_home.connect() as db:
            db.execute(
                "INSERT INTO factory_branch_worktrees (worktree_id, work_item_id, resource_id, branch) "
                "SELECT id, work_item_id, resource_id, 'feature' FROM factory_worktrees WHERE public_id=?",
                (folder["worktree_id"],),
            )
        with pytest.raises(RuntimeError, match="Remove the Factory branch worktrees"):
            move(command.downgrade, "0584b2e637c0")
        assert Path(folder["path"]).is_dir()
        # The running sidecar removes the folder against its own schema.
        move(command.upgrade, "heads")
        assert api.delete(folder["worktree_id"]).json() == {"removed": True}
        assert not Path(folder["path"]).exists()
        move(command.downgrade, "0584b2e637c0")
        move(command.upgrade, "heads")
        restored = api.restore("legacy-reader").json()["worktrees"][0]
        assert (restored["path"], restored["worktree_id"]) == (reader["path"], reader["worktree_id"])
    finally:
        engine.dispose()


@pytest.mark.sqlite_only
def test_the_coordinator_revision_downgrades_to_work_item_rows_alone_and_upgrades_again(api, factory_home):
    repo = api.repository("server")
    item = api.prepare(api.work_item()).json()["worktrees"][0]
    api.launch_coordinator()
    [coordinator] = api.prepare(None, session_id="coord-1", flow_agent="coordinator").json()["worktrees"]

    def columns() -> dict[str, int]:
        return {name: notnull for _, name, _, notnull, *_ in factory_home.rows(sql="PRAGMA table_info(factory_worktrees)")}

    def public_ids() -> list[tuple[str, str]]:
        return factory_home.rows(sql="SELECT public_id, session_id FROM factory_worktrees ORDER BY id")

    # The downgrade would delete the row of a coordinator's folder still in
    # place, leaving the folder and its Git record with nothing to remove them.
    with pytest.raises(RuntimeError, match="End each coordinator"):
        roll_back_coordinator_worktrees(factory_home)
    assert "project_id" in columns()
    assert public_ids() == [(item["worktree_id"], "session-1"), (coordinator["worktree_id"], "coord-1")]
    assert Path(coordinator["path"]).is_dir()

    # Once the coordinator ends, desktop main releases its folders, and the downgrade deletes its rows.
    api.end_coordinator()
    assert api.release("coord-1").json() == {"removed": [coordinator["worktree_id"]]}
    roll_back_coordinator_worktrees(factory_home)
    assert factory_home.rows(sql="SELECT version_num FROM alembic_version_factory") == [
        (HEAD_BELOW_COORDINATOR_WORKTREES,)
    ]
    assert public_ids() == [(item["worktree_id"], "session-1")]
    assert "project_id" not in columns() and columns()["work_item_id"] == 1
    assert str(Path(coordinator["path"])) not in [entry["worktree"] for entry in worktree_list(repo)]

    run_factory_migrations(db_uri=factory_home.db_uri)
    assert "project_id" in columns() and columns()["work_item_id"] == 0
    assert factory_home.rows(sql="SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'factory_worktrees' "
                                 "AND sql IS NOT NULL") == [("ix_factory_worktrees_work_item_id",)]
    connection = factory_home.connect()
    try:
        with pytest.raises(sqlite3.IntegrityError, match="ck_factory_worktrees_owner"):
            connection.execute(
                "INSERT INTO factory_worktrees (owner_user_id, session_id, position, kind, path, created_at) "
                "VALUES ('owner', 'nobody', 0, 'private_folder', '/tmp/x', '2026-12-04 00:00:00')",
            )
    finally:
        connection.close()


@pytest.mark.sqlite_only
def test_a_coordinators_project_folder_lets_the_revision_downgrade(api, factory_home):
    """Cowork never removes the Project's own folder, so a coordinator's row for it holds no downgrade."""
    folder = api.home.parent / "outside" / "alpha"
    folder.mkdir(parents=True)
    api.move_project(folder)
    api.launch_coordinator()
    assert api.prepare(None, session_id="coord-1", flow_agent="coordinator").status_code == 200

    roll_back_coordinator_worktrees(factory_home)

    assert factory_home.rows(sql="SELECT count(*) FROM factory_worktrees") == [(0,)]


def test_a_work_item_session_cannot_take_over_a_coordinators_folders(api):
    api.repository("server")
    api.launch_coordinator()
    assert api.prepare(None, session_id="coord-1", flow_agent="coordinator").status_code == 200

    response = api.prepare(api.work_item(), session_id="coord-1")

    assert (response.status_code, response.json()["error"]) == (422, "checkout_failed")
    assert response.json()["git"] == "This session already works on another work item or project"


def test_a_sessions_folders_belong_to_exactly_one_owner():
    assert worktrees_module._RowOwner.of_project("project").work_item_id is None
    for work_item_id, project_id in ((1, "project"), (None, None)):
        with pytest.raises(ValueError, match="exactly one"):
            worktrees_module._RowOwner(work_item_id=work_item_id, project_id=project_id)


def test_a_repository_with_no_checkout_on_this_computer_is_refused(api):
    api.repository("server", checkout=False)

    response = api.prepare(api.work_item())

    assert (response.status_code, response.json()["error"]) == (422, "checkout_failed")


def test_a_missing_checkout_and_a_folder_that_is_not_a_repository_are_told_apart(api, tmp_path):
    repo = api.repository("server")
    plain = tmp_path / "plain"
    plain.mkdir()
    api.point_checkout("server", plain)

    not_git = api.prepare(api.work_item()).json()

    assert not_git == {"error": "checkout_failed", "git": f"{plain} is not a Git repository"}
    shutil.rmtree(plain)
    missing = api.prepare(api.work_item(), session_id="session-2").json()
    assert missing == {"error": "checkout_failed", "git": f"The checkout of server at {plain} is missing"}
    assert repo.is_dir()


def test_unknown_work_items_sessions_and_worktrees_answer_404(api):
    api.repository("server")
    entry = api.prepare(api.work_item()).json()["worktrees"][0]

    assert api.prepare("wi_999", session_id="session-2").json() == {"error": "work_item_not_found"}
    assert api.restore("nobody").json() == {"error": "session_not_found"}
    assert api.release("nobody").json() == {"error": "session_not_found"}
    assert api.delete("wt_999").json() == {"error": "worktree_not_found"}
    for alias in ("wt_1", "wt_01", "wt_١", "wt_１", "wt_²", entry["worktree_id"].upper()):
        assert api.delete(alias).status_code == 404, alias
    assert Path(entry["path"]).is_dir()


def test_a_second_prepare_for_the_same_session_answers_the_same_worktree_and_its_stored_setup(api):
    api.repository("server", commands=[SETUP])
    item = api.work_item()
    first = api.prepare(item).json()

    again = api.prepare(item).json()

    assert again["worktrees"] == [{**first["worktrees"][0], "reused": True}]
    assert first["setup"]["ok"] is True
    assert again["setup"] == first["setup"]


def test_an_explicit_setup_retry_reuses_the_folder_and_runs_the_failed_setup_again(api):
    command = ProjectCommand(id="retry", label="Retry", argv=["sh", "-c", "test -f ready || { touch ready; exit 1; }"], phase="setup")
    api.repository("server", commands=[command])
    item = api.work_item()
    first = api.prepare(item).json()
    assert first["setup"]["ok"] is False
    assert api.prepare(item).json()["setup"] == first["setup"]
    retried = api.prepare(item, retry_setup=True).json()
    assert retried["setup"]["ok"] is True
    assert retried["worktrees"] == [{**first["worktrees"][0], "reused": True}]


def test_an_error_after_the_rows_are_written_is_prepared_on_the_retry(api, factory_home, monkeypatch):
    repo = api.repository("server", commands=[SETUP])
    item = api.work_item()
    run_setup = worktrees_module._run_setup
    calls: list[int] = []

    def crash_once(**kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("the sidecar stopped here")
        return run_setup(**kwargs)

    monkeypatch.setattr(worktrees_module, "_run_setup", crash_once)

    with pytest.raises(RuntimeError):
        api.prepare(item)
    assert factory_home.rows(sql="SELECT prepared_at, setup FROM factory_worktrees") == [(None, None)]
    path = Path(worktree_list(repo)[1]["worktree"])
    (path / ".env.local").unlink()

    again = api.prepare(item).json()

    assert again["worktrees"][0]["reused"] is True
    assert again["setup"]["ok"] is True
    assert (path / "setup-env.txt").exists() and (path / ".env.local").read_text() == "LOCAL=1\n"
    [(prepared_at,)] = factory_home.rows(sql="SELECT prepared_at FROM factory_worktrees")
    assert prepared_at is not None
    assert api.prepare(item).json()["setup"] == again["setup"]


@pytest.mark.parametrize("env", [{"A=B": "x"}, {"": "x"}, {"A\x00B": "x"}, {"V": "a\x00b"}])
def test_an_environment_the_os_cannot_set_is_refused_before_anything_is_made(api, factory_home, env):
    repo = api.repository("server", commands=[SETUP])

    response = api.prepare(api.work_item(), env={**DESKTOP_ENV, **env})

    assert response.status_code == 422
    assert list(response.json()) == ["detail"]
    assert factory_home.rows(sql="SELECT count(*) FROM factory_worktrees") == [(0,)]
    assert len(worktree_list(repo)) == 1
    assert api.restore().status_code == 404


def test_delete_removes_the_worktree_and_restore_brings_it_back_at_the_same_path_and_commit(api, factory_home):
    repo = api.repository("server", commands=[SETUP])
    entry = api.prepare(api.work_item()).json()["worktrees"][0]
    path = Path(entry["path"])
    before = snapshot(repo)

    assert api.delete(entry["worktree_id"]).json() == {"removed": True}
    assert not path.exists()
    assert [item["worktree"] for item in worktree_list(repo)] == [str(repo)]
    [(stored_path, commit, removed_at)] = factory_home.rows(sql="SELECT path, \"commit\", removed_at FROM factory_worktrees")
    assert (stored_path, commit) == (str(path), entry["commit"]) and removed_at is not None
    git(repo, "branch", "-f", "staging", "main")

    restored = api.restore().json()

    assert restored["worktrees"] == [{**entry, "source_dirty": False, "reused": False}]
    assert [item["HEAD"] for item in worktree_list(repo) if item["worktree"] == str(path)] == [entry["commit"]]
    assert stat.S_IMODE(path.stat().st_mode) == 0o700
    assert (path / ".env.local").exists() and not (path / ".env.secret").exists()
    assert restored["setup"]["ok"] is True
    written = (path / "setup-env.txt").read_text().splitlines()
    assert "PROBE=from-desktop" in written
    assert [line for line in written if line.lower().startswith(("cowork_", "mindshub_"))] == []
    assert factory_home.rows(sql="SELECT removed_at FROM factory_worktrees") == [(None,)]
    assert {key: value for key, value in snapshot(repo).items() if key != "branches"} == {
        key: value for key, value in before.items() if key != "branches"
    }


def test_a_second_delete_answers_removed_and_keeps_the_first_removal_time(api, factory_home):
    api.repository("server")
    entry = api.prepare(api.work_item()).json()["worktrees"][0]
    assert api.delete(entry["worktree_id"]).json() == {"removed": True}
    first = factory_home.rows(sql="SELECT removed_at FROM factory_worktrees")

    assert api.delete(entry["worktree_id"]).json() == {"removed": True}

    assert factory_home.rows(sql="SELECT removed_at FROM factory_worktrees") == first


def test_release_retry_leaves_a_relaunched_sessions_worktree_intact(api):
    repo = api.repository("server")
    item_id = api.work_item(RepositorySelection(resource_id="server"))
    launch = events.SessionLaunching(
        user_id="owner", project_id=api.project_id, work_item_id=item_id, session_id="session-1",
        harness="claude_code", source="launcher", data=events.SessionLaunchingData(
            name="Review", mode="manual", flow_agent="pr_review", launch_mode="own_login",
        ),
    )
    old_seq = append_event(db_uri=api.db_uri, event=launch).row.seq
    entry = api.prepare(item_id).json()["worktrees"][0]
    path = Path(entry["path"])
    assert api.release().json() == {"removed": [entry["worktree_id"]]}
    new_seq = append_event(db_uri=api.db_uri, event=launch).row.seq
    assert api.restore().is_success

    assert api.release(seq=old_seq).status_code == 412
    assert api.release().status_code == 428
    assert path.is_dir() and str(path) in [row["worktree"] for row in worktree_list(repo)]
    assert api.release(seq=new_seq).json() == {"removed": [entry["worktree_id"]]}
    assert not path.exists()


def test_a_release_without_a_seq_after_end_agent_releases_a_relaunched_sessions_worktree(api):
    """Desktop main's End agent may hold no tab for a relaunched agent, so it
    releases with no launch seq. Once End agent ended the newest launch, that
    release removes the folders instead of answering 428."""
    repo = api.repository("server")
    item_id = api.work_item(RepositorySelection(resource_id="server"))
    launch = events.SessionLaunching(
        user_id="owner", project_id=api.project_id, work_item_id=item_id, session_id="session-1",
        harness="claude_code", source="launcher", data=events.SessionLaunchingData(
            name="Review", mode="manual", flow_agent="pr_review", launch_mode="own_login",
        ),
    )
    append_event(db_uri=api.db_uri, event=launch)
    entry = api.prepare(item_id).json()["worktrees"][0]
    path = Path(entry["path"])
    append_event(db_uri=api.db_uri, event=launch)
    assert api.release().status_code == 428
    assert path.is_dir()

    end_session(db_uri=api.db_uri, session_id="session-1")

    assert api.release().json() == {"removed": [entry["worktree_id"]]}
    assert not path.exists()
    assert [item["worktree"] for item in worktree_list(repo)] == [str(repo)]


def test_delete_answers_at_once_and_removes_a_read_only_folder_in_the_background(api, factory_home):
    repo = api.repository("server")
    entry = api.prepare(api.work_item()).json()["worktrees"][0]
    path = Path(entry["path"])
    cache = path / ".gomodcache" / "pkg@v1"
    cache.mkdir(parents=True)
    (cache / "mod.go").write_text("package mod\n")
    cache.chmod(0o555)

    assert api.delete(entry["worktree_id"]).json() == {"removed": True}

    assert not path.exists()
    assert [item["worktree"] for item in worktree_list(repo)] == [str(repo)]
    [(removed_at,)] = factory_home.rows(sql="SELECT removed_at FROM factory_worktrees")
    assert removed_at is not None
    pending = api.manager().pending_removals
    assert pending.wait(60)
    assert list(pending.root.iterdir()) == []


def test_a_removal_goes_through_code_modes_own_discard(api, monkeypatch):
    api.repository("server")
    entry = api.prepare(api.work_item()).json()["worktrees"][0]
    discarded: list[Path] = []
    discard = WorkspaceManager._discard

    def recording(self, path):
        discarded.append(path)
        discard(self, path)

    monkeypatch.setattr(WorkspaceManager, "_discard", recording)

    assert api.delete(entry["worktree_id"]).json() == {"removed": True}

    assert discarded == [Path(entry["path"])]


def test_release_moves_every_folder_aside_and_answers_before_it_is_deleted(api, factory_home, monkeypatch):
    api.repository("server")
    api.repository("desktop")
    item = api.work_item(RepositorySelection(resource_id="server"), RepositorySelection(resource_id="desktop"))
    entries = api.prepare(item).json()["worktrees"]
    modules = Path(entries[0]["path"]) / "node_modules"
    for package in range(30):
        folder = modules / f"package-{package}"
        folder.mkdir(parents=True)
        for number in range(100):
            (folder / f"file-{number}.js").write_text("module.exports = 1\n")
    pending = api.manager().pending_removals
    start = pending._start
    # Hold the background removal, so the answer can only come from the move.
    monkeypatch.setattr(pending, "_start", lambda: None)

    began = time.monotonic()
    response = api.release()
    elapsed = time.monotonic() - began

    assert response.json() == {"removed": [entry["worktree_id"] for entry in entries]}
    assert elapsed < 10
    assert not any(Path(entry["path"]).exists() for entry in entries)
    assert not (api.home / "factory" / "worktrees" / "workspaces" / "session-1").exists()
    waiting = sorted(pending.root.iterdir())
    assert len(waiting) == 2
    assert sum(1 for _ in pending.root.rglob("file-*.js")) == 3_000
    assert api.release().json() == {"removed": []}
    start()
    assert pending.wait(60)
    assert list(pending.root.iterdir()) == []
    restored = api.restore().json()
    assert [entry["reused"] for entry in restored["worktrees"]] == [False, False]


def test_release_and_delete_answer_while_another_sessions_git_holds_the_managers_lock(api):
    api.repository("server")
    item = api.work_item()
    first = api.prepare(item, session_id="session-1").json()["worktrees"][0]
    second = api.prepare(item, session_id="session-2").json()["worktrees"][0]
    manager = api.manager()
    holding, done = threading.Event(), threading.Event()
    gave_up: list[bool] = []

    def another_sessions_git_worktree_add():
        # WorkspaceManager.prepare holds this lock for git status and git worktree add.
        with manager._mutation_lock:
            holding.set()
            gave_up.append(not done.wait(60))

    other = threading.Thread(target=another_sessions_git_worktree_add)
    other.start()
    try:
        assert holding.wait(10)
        released = api.release("session-1")
        deleted = api.delete(second["worktree_id"])
    finally:
        done.set()
        other.join()

    assert gave_up == [False], "the removals answered only once the lock was let go"
    assert released.json() == {"removed": [first["worktree_id"]]}
    assert deleted.json() == {"removed": True}
    assert not Path(first["path"]).exists() and not Path(second["path"]).exists()


def test_delete_of_a_folder_replaced_by_a_link_removes_the_link_and_not_what_it_points_at(api, tmp_path):
    api.repository("server")
    entry = api.prepare(api.work_item()).json()["worktrees"][0]
    path = Path(entry["path"])
    users = tmp_path / "users-folder"
    users.mkdir()
    (users / "work.txt").write_text("kept\n")
    shutil.rmtree(path)
    path.symlink_to(users)

    assert api.delete(entry["worktree_id"]).json() == {"removed": True}

    assert not os.path.lexists(path)
    assert (users / "work.txt").read_text() == "kept\n"


def test_restore_leaves_a_worktree_that_still_exists_as_it_is(api):
    api.repository("server", commands=[SETUP])
    prepared = api.prepare(api.work_item()).json()
    entry = prepared["worktrees"][0]
    marker = Path(entry["path"]) / "agent-note.txt"
    marker.write_text("kept\n")

    restored = api.restore().json()

    assert restored == {"worktrees": [{**entry, "reused": True}], "setup": prepared["setup"], "ports": {}}
    assert marker.read_text() == "kept\n"


def test_a_worktree_whose_folder_was_deleted_under_a_lock_comes_back_on_restore(api):
    repo = api.repository("server")
    entry = api.prepare(api.work_item()).json()["worktrees"][0]
    # A Git killed while adding a worktree leaves it locked; only add --force --force goes over that.
    git(repo, "worktree", "lock", "--reason", "initializing", entry["path"])
    shutil.rmtree(entry["path"])

    restored = api.restore()

    assert restored.status_code == 200, restored.text
    assert restored.json()["worktrees"] == [{**entry, "reused": False}]
    assert (Path(entry["path"]) / ".env.local").exists()


def test_restoring_a_commit_git_no_longer_has_is_refused_with_gits_error(api, factory_home):
    api.repository("server")
    entry = api.prepare(api.work_item()).json()["worktrees"][0]
    api.delete(entry["worktree_id"])
    factory_home.execute(sql="UPDATE factory_worktrees SET \"commit\" = ?", parameters=("0" * 40,))

    response = api.restore()

    assert (response.status_code, response.json()["error"]) == (422, "checkout_failed")
    assert response.json()["git"]
    assert not Path(entry["path"]).exists()


@pytest.mark.parametrize("column", ["path", "commit"])
def test_restore_refuses_a_record_cowork_did_not_make(api, factory_home, tmp_path, column):
    repo = api.repository("server")
    entry = api.prepare(api.work_item()).json()["worktrees"][0]
    api.delete(entry["worktree_id"])
    elsewhere = tmp_path / "elsewhere"
    factory_home.execute(
        sql=f"UPDATE factory_worktrees SET \"{column}\" = ?", parameters=(str(elsewhere) if column == "path" else "HEAD",),
    )

    response = api.restore()

    assert (response.status_code, response.json()["error"]) == (422, "checkout_failed")
    assert not elsewhere.exists() and not Path(entry["path"]).exists()
    assert len(worktree_list(repo)) == 1


def test_a_restore_that_fails_on_the_second_repository_keeps_nothing_and_the_retry_sets_both_up(api, factory_home):
    api.repository("server", commands=[SETUP])
    api.repository("desktop", commands=[SETUP])
    item = api.work_item(RepositorySelection(resource_id="server"), RepositorySelection(resource_id="desktop"))
    entries = api.prepare(item).json()["worktrees"]
    assert api.release().json()["removed"] == [entry["worktree_id"] for entry in entries]
    factory_home.execute(sql="UPDATE factory_worktrees SET \"commit\" = ? WHERE resource_id = 'desktop'", parameters=("0" * 40,))

    refused = api.restore()

    assert (refused.status_code, refused.json()["error"]) == (422, "checkout_failed")
    assert not Path(entries[0]["path"]).exists()
    assert [removed is not None for (removed,) in factory_home.rows(
        sql="SELECT removed_at FROM factory_worktrees ORDER BY position",
    )] == [True, True]
    factory_home.execute(
        sql="UPDATE factory_worktrees SET \"commit\" = ? WHERE resource_id = 'desktop'", parameters=(entries[1]["commit"],),
    )

    restored = api.restore().json()

    assert [entry["reused"] for entry in restored["worktrees"]] == [False, False]
    for entry in entries:
        assert (Path(entry["path"]) / ".env.local").exists() and (Path(entry["path"]) / "setup-env.txt").exists()


def test_a_failing_checkout_leaves_nothing_behind_and_the_retry_succeeds(api, factory_home):
    repo = api.repository("server")
    broken = failing_filter(repo)

    refused = api.prepare(api.work_item())

    assert (refused.status_code, refused.json()["error"]) == (422, "checkout_failed")
    assert refused.json()["git"].startswith("Preparing worktree (detached HEAD ")
    assert refused.json()["git"].endswith("smudge filter lfs-missing failed")
    assert factory_home.rows(sql="SELECT count(*) FROM factory_worktrees") == [(0,)]
    assert len(worktree_list(repo)) == 1
    assert not (api.home / "factory" / "worktrees" / "workspaces" / "session-1").exists()
    broken.unlink()

    retried = api.prepare(api.work_item())

    assert retried.status_code == 200, retried.text
    assert len(worktree_list(repo)) == 2


def test_a_filter_that_explains_its_failure_answers_in_its_own_words(api):
    repo = api.repository("server")
    failing_filter(repo, says="git-lfs was not found on your path")

    refused = api.prepare(api.work_item()).json()

    assert "\ngit-lfs was not found on your path\n" in refused["git"]


def test_a_restore_whose_add_fails_leaves_nothing_and_the_retry_sets_it_up(api, factory_home):
    repo = api.repository("server", commands=[SETUP])
    entry = api.prepare(api.work_item()).json()["worktrees"][0]
    api.delete(entry["worktree_id"])
    broken = failing_filter(repo)

    refused = api.restore()

    assert (refused.status_code, refused.json()["error"]) == (422, "checkout_failed")
    assert not Path(entry["path"]).exists()
    assert len(worktree_list(repo)) == 1
    [(removed_at,)] = factory_home.rows(sql="SELECT removed_at FROM factory_worktrees")
    assert removed_at is not None
    broken.unlink()

    restored = api.restore().json()

    assert restored["worktrees"] == [{**entry, "reused": False, "source_dirty": False}]
    assert restored["setup"]["ok"] is True
    path = Path(entry["path"])
    assert (path / ".env.local").exists() and (path / "setup-env.txt").exists()


def test_a_restore_stopped_after_its_git_add_is_copied_into_and_set_up_on_the_next_restore(api, factory_home):
    repo = api.repository("server", commands=[SETUP])
    entry = api.prepare(api.work_item()).json()["worktrees"][0]
    path = Path(entry["path"])
    assert api.delete(entry["worktree_id"]).json() == {"removed": True}
    # What a sidecar killed between restore's git worktree add and its record
    # leaves: the row still removed, and a bare worktree a killed Git locked.
    git(repo, "worktree", "add", "-q", "--force", "--force", "--detach", str(path), entry["commit"])
    git(repo, "worktree", "lock", "--reason", "initializing", str(path))
    (path / "half-written").write_text("x\n")

    restored = api.restore().json()

    assert restored["worktrees"] == [{**entry, "reused": False}]
    assert restored["setup"]["ok"] is True
    assert (path / ".env.local").exists() and (path / "setup-env.txt").exists()
    assert not (path / "half-written").exists()
    assert [item.get("locked") for item in worktree_list(repo) if item["worktree"] == str(path)] == [None]
    [(removed_at, prepared_at)] = factory_home.rows(sql="SELECT removed_at, prepared_at FROM factory_worktrees")
    assert removed_at is None and prepared_at is not None


def test_a_restore_stopped_after_its_git_add_for_a_folder_deleted_without_delete_is_set_up_next_time(
    api, factory_home, monkeypatch,
):
    repo = api.repository("server", commands=[SETUP])
    entry = api.prepare(api.work_item()).json()["worktrees"][0]
    path = Path(entry["path"])
    # The folder goes without a DELETE, so its row is not marked removed.
    shutil.rmtree(path)

    class Stopped(Exception):
        pass

    def stopped(**_arguments):
        raise Stopped

    with monkeypatch.context() as kill:
        # A sidecar killed between restore's git worktree add and its record
        # runs nothing after the add, its rollback included.
        kill.setattr(worktrees_module, "_mark_present", stopped)
        kill.setattr(worktrees_module, "_undo", lambda *_args, **_kwargs: None)
        with pytest.raises(Stopped):
            worktrees_module.restore_worktrees(
                db_uri=api.db_uri, owner_user_id="owner", session_id="session-1", environment=DESKTOP_ENV,
            )

    assert (path / ".git").exists() and not (path / ".env.local").exists()
    [(removed_at,)] = factory_home.rows(sql="SELECT removed_at FROM factory_worktrees")
    assert removed_at is not None, "the row is marked removed before its folder is made again"
    # A Git killed during the add also leaves its lock.
    git(repo, "worktree", "lock", "--reason", "initializing", str(path))

    restored = api.restore().json()

    assert restored["worktrees"] == [{**entry, "reused": False}]
    assert restored["setup"]["ok"] is True
    assert (path / ".env.local").exists() and (path / "setup-env.txt").exists()
    assert [item.get("locked") for item in worktree_list(repo) if item["worktree"] == str(path)] == [None]
    [(removed_at, prepared_at)] = factory_home.rows(sql="SELECT removed_at, prepared_at FROM factory_worktrees")
    assert removed_at is None and prepared_at is not None


@pytest.mark.parametrize("removal", ["release", "delete"])
def test_a_removal_clears_the_worktree_a_restore_stopped_after_its_git_add_left(api, factory_home, monkeypatch, removal):
    repo = api.repository("server", commands=[SETUP])
    entry = api.prepare(api.work_item()).json()["worktrees"][0]
    path = Path(entry["path"])
    shutil.rmtree(path)

    class Stopped(Exception):
        pass

    def stopped(**_arguments):
        raise Stopped

    with monkeypatch.context() as kill:
        kill.setattr(worktrees_module, "_mark_present", stopped)
        kill.setattr(worktrees_module, "_undo", lambda *_args, **_kwargs: None)
        with pytest.raises(Stopped):
            worktrees_module.restore_worktrees(
                db_uri=api.db_uri, owner_user_id="owner", session_id="session-1", environment=DESKTOP_ENV,
            )
    assert (path / ".git").exists()

    if removal == "release":
        # The row is already removed, so the answer names nothing.
        assert api.release().json() == {"removed": []}
    else:
        assert api.delete(entry["worktree_id"]).json() == {"removed": True}

    assert not os.path.lexists(path)
    assert str(path) not in [item["worktree"] for item in worktree_list(repo)]


def test_a_removal_drops_gits_record_through_a_linked_home_when_the_sessions_folder_is_gone(
    api, factory_home, monkeypatch, tmp_path,
):
    repo = api.repository("server")
    linked = tmp_path / "linked-home"
    linked.symlink_to(api.home)
    monkeypatch.setenv("COWORK_HOME", str(linked))
    worktrees_module._managers.clear()
    entry = api.prepare(api.work_item()).json()["worktrees"][0]
    assert entry["path"].startswith(str(linked))
    shutil.rmtree(Path(entry["path"]).parent)

    assert api.release().json() == {"removed": [entry["worktree_id"]]}

    assert not [item for item in worktree_list(repo) if "factory" in item["worktree"]]


def test_a_worktree_a_killed_git_left_is_cleared_before_a_new_prepare(api, factory_home):
    repo = api.repository("server")
    leftover = api.home / "factory" / "worktrees" / "workspaces" / "session-1" / "server"
    leftover.parent.mkdir(parents=True)
    git(repo, "worktree", "add", "-q", "--detach", str(leftover), "main")
    git(repo, "worktree", "lock", "--reason", "initializing", str(leftover))
    (leftover / "half-written").write_text("x\n")

    response = api.prepare(api.work_item())

    assert response.status_code == 200, response.text
    [entry] = response.json()["worktrees"]
    assert entry["path"] == str(leftover)
    assert [item["HEAD"] for item in worktree_list(repo) if item["worktree"] == str(leftover)] == [
        git(repo, "rev-parse", "staging"),
    ]
    assert not (leftover / "half-written").exists()


def test_a_rollback_moves_the_folder_aside_before_git_drops_its_record(api, monkeypatch):
    repo = api.repository("server")
    leftover = api.home / "factory" / "worktrees" / "workspaces" / "session-1" / "server"
    leftover.parent.mkdir(parents=True)
    git(repo, "worktree", "add", "-q", "--detach", str(leftover), "main")
    git(repo, "worktree", "lock", "--reason", "initializing", str(leftover))
    there_at_remove: list[bool] = []
    run = worktrees_module._FactoryGit.run

    def watching(self, cwd, *args, **options):
        if args[:2] == ("worktree", "remove"):
            there_at_remove.append(os.path.lexists(leftover))
        return run(self, cwd, *args, **options)

    monkeypatch.setattr(worktrees_module._FactoryGit, "run", watching)

    assert api.prepare(api.work_item()).status_code == 200
    # Git deletes nothing itself: the folder already went aside, to be deleted in the background.
    assert there_at_remove == [False]


def users_worktree(repo: Path, folder: Path) -> Path:
    """One of the user's own linked worktrees of ``repo``, with uncommitted work in it."""
    git(repo, "worktree", "add", "-q", "-b", "feature", str(folder))
    (folder / "work.txt").write_text("uncommitted work\n")
    return folder


def test_a_link_left_at_a_new_sessions_path_goes_and_the_users_worktree_it_points_at_stays(api, tmp_path):
    repo = api.repository("server")
    users = users_worktree(repo, tmp_path / "users-feature")
    session = api.home / "factory" / "worktrees" / "workspaces" / "session-9"
    session.mkdir(parents=True)
    (session / "server").symlink_to(users)

    response = api.prepare(api.work_item(), session_id="session-9")

    assert response.status_code == 200, response.text
    assert (users / "work.txt").read_text() == "uncommitted work\n"
    assert str(users) in [item["worktree"] for item in worktree_list(repo)]
    path = Path(response.json()["worktrees"][0]["path"])
    assert not path.is_symlink() and (path / ".env.local").exists()


def test_a_removal_never_follows_a_link_at_or_above_the_managed_path(api, tmp_path):
    repo = api.repository("server")
    users = users_worktree(repo, tmp_path / "users-feature")
    manager = api.manager()
    link = manager.worktrees_root / "session-9" / "server"
    link.parent.mkdir(parents=True)
    link.symlink_to(users)

    worktrees_module._discard(
        manager, session_id="session-9", name="server", source_path=str(repo), path=str(link),
    )

    assert not os.path.lexists(link)
    assert (users / "work.txt").read_text() == "uncommitted work\n"
    assert str(users) in [item["worktree"] for item in worktree_list(repo)]
    elsewhere = tmp_path / "elsewhere"
    (elsewhere / "server").mkdir(parents=True)
    (elsewhere / "server" / "work.txt").write_text("kept\n")
    (manager.worktrees_root / "session-8").symlink_to(elsewhere)

    with pytest.raises(WorkspaceError):
        worktrees_module._discard(
            manager, session_id="session-8", name="server", source_path=str(repo),
            path=str(manager.worktrees_root / "session-8" / "server"),
        )

    assert (elsewhere / "server" / "work.txt").read_text() == "kept\n"
    # A link at the workspaces root itself, so the manager's own root resolves there too.
    moved_root = tmp_path / "workspaces-elsewhere"
    manager.worktrees_root.rename(moved_root)
    (moved_root / "session-7" / "server").mkdir(parents=True)
    (moved_root / "session-7" / "server" / "work.txt").write_text("kept\n")
    manager.worktrees_root.symlink_to(moved_root)

    with pytest.raises(WorkspaceError):
        worktrees_module._discard(
            manager, session_id="session-7", name="server", source_path=str(repo),
            path=str(manager.worktrees_root / "session-7" / "server"),
        )

    assert (moved_root / "session-7" / "server" / "work.txt").read_text() == "kept\n"


@pytest.mark.parametrize("removal", ["release", "rollback"])
def test_a_removal_keeps_gits_record_of_a_users_worktree_whose_folder_is_away(api, tmp_path, removal):
    repo = api.repository("server")
    volume = tmp_path / "volume"
    users = users_worktree(repo, volume / "users-wt")
    unplugged = tmp_path / "unplugged"
    if removal == "release":
        entry = api.prepare(api.work_item()).json()["worktrees"][0]
        volume.rename(unplugged)
        assert api.release().json() == {"removed": [entry["worktree_id"]]}
    else:
        failing_filter(repo)
        volume.rename(unplugged)
        assert api.prepare(api.work_item()).status_code == 422

    assert [item["worktree"] for item in worktree_list(repo)] == [str(repo), str(users)]
    unplugged.rename(volume)
    assert git(users, "branch", "--show-current") == "feature"
    assert (users / "work.txt").read_text() == "uncommitted work\n"


@pytest.mark.parametrize("prepared", [True, False])
def test_restore_moves_a_link_at_a_worktrees_path_aside_without_what_it_points_at(
    api, factory_home, tmp_path, prepared,
):
    repo = api.repository("server", commands=[SETUP])
    entry = api.prepare(api.work_item()).json()["worktrees"][0]
    path = Path(entry["path"])
    users = users_worktree(repo, tmp_path / "users-feature")
    shutil.rmtree(path)
    path.symlink_to(users)
    if not prepared:
        # As after a sidecar stopped during setup, so a restore that took the
        # link for the worktree would copy into it and run setup there.
        factory_home.execute(sql="UPDATE factory_worktrees SET prepared_at = NULL")

    restored = api.restore()

    assert restored.status_code == 200, restored.text
    assert restored.json()["worktrees"] == [{**entry, "reused": False}]
    assert (users / "work.txt").read_text() == "uncommitted work\n"
    assert not (users / ".env.local").exists() and not (users / "setup-env.txt").exists()
    assert str(users) in [item["worktree"] for item in worktree_list(repo)]
    assert not path.is_symlink()
    assert (path / ".env.local").exists() and (path / "setup-env.txt").exists()
    assert api.manager().pending_removals.wait(60)
    assert (users / "work.txt").read_text() == "uncommitted work\n"


def test_restore_refuses_a_link_above_a_worktrees_path_and_writes_nothing_through_it(api, factory_home, tmp_path):
    api.repository("server", commands=[SETUP])
    entry = api.prepare(api.work_item()).json()["worktrees"][0]
    session = Path(entry["path"]).parent
    elsewhere = tmp_path / "elsewhere"
    session.rename(elsewhere)
    session.symlink_to(elsewhere)
    (elsewhere / "server" / ".env.local").unlink()
    (elsewhere / "server" / "setup-env.txt").unlink()
    factory_home.execute(sql="UPDATE factory_worktrees SET prepared_at = NULL")

    with pytest.raises(OSError):
        worktrees_module.restore_worktrees(
            db_uri=api.db_uri, owner_user_id="owner", session_id="session-1", environment=DESKTOP_ENV,
        )

    assert not (elsewhere / "server" / ".env.local").exists()
    assert not (elsewhere / "server" / "setup-env.txt").exists()


def test_worktree_ids_are_random_and_another_stores_id_is_not_found(api, tmp_path):
    repo = api.repository("server")
    entry = api.prepare(api.work_item()).json()["worktrees"][0]
    other = f"sqlite:///{tmp_path / 'other.db'}"
    engine = db_session.get_engine(other)
    SQLModel.metadata.create_all(engine, tables=[Project.__table__, ProjectRepository.__table__, Setting.__table__])
    with Session(engine) as session:
        project = Project(name="beta", path=str(tmp_path / "beta"))
        session.add(project)
        session.commit()
        project_id = str(project.id)
        scoped = ScopedSession(session, LOCAL_SCOPE)
        ProjectRepositoryService(scoped).add_resource(ProjectService(scoped).get_project(UUID(project_id)), RepositoryResource(
            id="server", name="server", source_url="https://github.com/example/server", local_path=str(repo),
            default_branch="staging",
        ))
    run_factory_migrations(db_uri=other)
    item = create_work_item(db_uri=other, owner_user_id="owner", project_id=project_id, item=WorkItemCreate(title="Other"))
    [other_entry] = worktrees_module.prepare_worktrees(
        db_uri=other, owner_user_id="owner", session_id="session-2", work_item_id=item.id, flow_agent="start_work",
        environment=DESKTOP_ENV,
    ).worktrees

    with pytest.raises(worktrees_module.WorktreeNotFound):
        worktrees_module.remove_worktree(db_uri=other, owner_user_id="owner", worktree_id=entry["worktree_id"])

    assert WORKTREE_ID.fullmatch(str(other_entry.worktree_id)) and other_entry.worktree_id != entry["worktree_id"]
    assert Path(entry["path"]).is_dir() and Path(other_entry.path).is_dir()


def test_the_recorded_commit_is_the_one_the_worktree_starts_at(api, monkeypatch):
    repo = api.repository("server")
    resolve = WorkspaceManager.branch_revision

    def moves_after_each_read(self, root, name, *, remote=None):
        revision = resolve(self, root, name, remote=remote)
        # A background fetch moves the branch right after the read.
        git(repo, "branch", "-f", "staging", "main")
        return revision

    monkeypatch.setattr(WorkspaceManager, "branch_revision", moves_after_each_read)

    entry = api.prepare(api.work_item()).json()["worktrees"][0]

    assert entry["commit"] == git(Path(entry["path"]), "rev-parse", "HEAD")


def test_restore_adds_the_worktree_from_the_repositorys_current_checkout(api, factory_home, tmp_path):
    repo = api.repository("server")
    entry = api.prepare(api.work_item()).json()["worktrees"][0]
    api.delete(entry["worktree_id"])
    moved = tmp_path / "moved"
    shutil.move(repo, moved)
    api.point_checkout("server", moved)

    restored = api.restore()

    assert restored.status_code == 200, restored.text
    assert [item["worktree"] for item in worktree_list(moved)] == [str(moved), entry["path"]]
    assert factory_home.rows(sql="SELECT source_path FROM factory_worktrees") == [(str(moved),)]


def test_restore_from_a_checkout_in_a_subfolder_adds_from_its_repository_root(api, factory_home):
    repo = api.repository("server")
    subfolder = repo / "services" / "api"
    subfolder.mkdir(parents=True)
    api.point_checkout("server", subfolder, commands=[SETUP])
    entry = api.prepare(api.work_item()).json()["worktrees"][0]
    path = Path(entry["path"])
    assert api.delete(entry["worktree_id"]).json() == {"removed": True}

    restored = api.restore().json()

    assert restored["worktrees"] == [{**entry, "reused": False}]
    assert restored["setup"]["ok"] is True
    assert (path / ".env.local").exists() and (path / "setup-env.txt").exists()
    assert factory_home.rows(sql="SELECT source_path FROM factory_worktrees") == [(str(repo),)]


def test_a_project_folder_entry_follows_the_projects_folder_and_a_missing_one_is_refused(api, tmp_path):
    folder = tmp_path / "outside" / "alpha"
    folder.mkdir(parents=True)
    api.move_project(folder)
    entry = api.prepare(api.work_item()).json()["worktrees"][0]
    renamed = tmp_path / "outside" / "beta"
    folder.rename(renamed)
    api.move_project(renamed)

    assert api.restore().json()["worktrees"] == [{**entry, "path": str(renamed), "reused": True}]
    renamed.rmdir()
    missing = api.restore()
    assert missing.json() == {"error": "checkout_failed", "git": f"The Project's folder {renamed} is missing"}


def test_prepare_runs_one_git_status_per_repository(api, monkeypatch):
    api.repository("server")
    commands: list[str] = []
    run = worktrees_module._FactoryGit.run

    def counting(self, cwd, *args, **options):
        commands.append(args[0])
        return run(self, cwd, *args, **options)

    monkeypatch.setattr(worktrees_module._FactoryGit, "run", counting)

    assert api.prepare(api.work_item()).status_code == 200
    assert commands.count("status") == 1


def test_prepare_and_restore_run_off_the_threads_sync_routes_share(api, monkeypatch):
    borrowed: list[float] = []

    def probe(**_arguments):
        borrowed.append(anyio.from_thread.run_sync(
            lambda: anyio.to_thread.current_default_thread_limiter().borrowed_tokens,
        ))
        raise WorkItemNotFound

    monkeypatch.setattr(worktree_routes, "prepare_worktrees", probe)
    monkeypatch.setattr(worktree_routes, "restore_worktrees", probe)

    assert api.prepare("wi_1").status_code == 404
    assert api.restore().status_code == 404
    assert borrowed == [0, 0]


def test_another_owners_worktree_answers_404(api, monkeypatch):
    api.repository("server")
    entry = api.prepare(api.work_item()).json()["worktrees"][0]
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "someone-else")

    assert api.delete(entry["worktree_id"]).status_code == 404
    assert api.release().status_code == 404
    assert Path(entry["path"]).is_dir()


def test_the_worktree_table_keeps_one_index_beside_its_unique_keys(factory_home):
    run_factory_migrations(db_uri=factory_home.db_uri)

    # SQLAlchemy's inspector reads either database's catalog. It leaves out SQLite's
    # automatic indexes, and it marks PostgreSQL's indexes that back a unique key.
    inspector = sa.inspect(db_session.get_engine(factory_home.db_uri))
    indexes = inspector.get_indexes("factory_worktrees")
    unique_keys = inspector.get_unique_constraints("factory_worktrees")

    assert sorted(index["name"] for index in indexes if not index.get("duplicates_constraint")) == [
        "ix_factory_worktrees_work_item_id",
    ]
    # On PostgreSQL each unique key starts with the organization.
    organization = ["org_id"] if on_postgresql(db_session.get_engine(factory_home.db_uri)) else []
    assert sorted(key["column_names"] for key in unique_keys) == [
        [*organization, "public_id"], [*organization, "session_id", "position"],
    ]


@pytest.mark.parametrize("method, path", [
    ("post", "/api/v1/factory/worktrees"),
    ("post", "/api/v1/factory/worktrees/restore"),
    ("post", "/api/v1/factory/worktrees/release"),
    ("delete", "/api/v1/factory/worktrees/wt_1"),
])
def test_the_routes_refuse_a_request_without_desktop_mains_token(api, method, path):
    client = TestClient(create_app(), base_url="http://127.0.0.1", client=("127.0.0.1", 12345))
    try:
        response = getattr(client, method)(path, **({"json": {}} if method == "post" else {}))
    finally:
        client.close()
    assert response.status_code == 401


def test_a_caller_with_the_token_but_not_the_window_proof_is_refused_and_nothing_runs(api, factory_home):
    repo = api.repository("server", commands=[SETUP])
    item = api.work_item()
    bare = TestClient(create_app(), base_url="http://127.0.0.1", client=("127.0.0.1", 12345))
    try:
        for headers in (api.without_proof(), {**api.without_proof(), app_secret.WINDOW_PROOF_HEADER: "ab" * 32}):
            answers = [
                bare.post("/api/v1/factory/worktrees", headers=headers, json={
                    "session_id": "session-1", "work_item_id": item, "flow_agent": "start_work", "env": DESKTOP_ENV,
                }),
                bare.post("/api/v1/factory/worktrees/restore", headers=headers, json={
                    "session_id": "session-1", "env": DESKTOP_ENV,
                }),
                bare.post("/api/v1/factory/worktrees/release", headers=headers, json={"session_id": "session-1"}),
                bare.delete("/api/v1/factory/worktrees/wt_1", headers=headers),
            ]
            assert [(answer.status_code, answer.headers["X-Cowork-Reason"]) for answer in answers] == [
                (403, "window_proof_required"),
            ] * 4
    finally:
        bare.close()
    assert len(worktree_list(repo)) == 1
    assert factory_home.rows(sql="SELECT count(*) FROM factory_worktrees") == [(0,)]


def test_the_routes_refuse_desktop_mains_token_on_a_server_with_no_launch_hand_off(api, factory_home, monkeypatch):
    # Started from a terminal, or by an older desktop app: the proof checks
    # nothing, and the token sits in cowork home's .env for agent code to read.
    repo = api.repository("server", commands=[SETUP])
    item = api.work_item()
    monkeypatch.setattr(app_secret, "_handoff", None)
    monkeypatch.setattr(app_secret, "_secret", None)
    client = TestClient(create_app(), base_url="http://127.0.0.1", client=("127.0.0.1", 12345))
    headers = api.without_proof()
    try:
        answers = [
            client.post("/api/v1/factory/worktrees", headers=headers, json={
                "session_id": "session-1", "work_item_id": item, "flow_agent": "start_work", "env": DESKTOP_ENV,
            }),
            client.post("/api/v1/factory/worktrees/restore", headers=headers, json={"session_id": "session-1", "env": DESKTOP_ENV}),
            client.post("/api/v1/factory/worktrees/release", headers=headers, json={"session_id": "session-1"}),
            client.delete("/api/v1/factory/worktrees/wt_1", headers=headers),
        ]
    finally:
        client.close()
    assert [(answer.status_code, answer.json()) for answer in answers] == [
        (401, {"detail": "signed_in_account_required"}),
    ] * 4
    assert len(worktree_list(repo)) == 1
    assert factory_home.rows(sql="SELECT count(*) FROM factory_worktrees") == [(0,)]


def test_the_routes_fail_closed_on_a_server_with_authentication_off(api, factory_home, monkeypatch):
    # A server started from a terminal holds no launch hand-off, so nothing else checks a token.
    repo = api.repository("server", commands=[SETUP])
    item = api.work_item()
    monkeypatch.setattr(app_secret, "_handoff", None)
    monkeypatch.setattr(app_secret, "_secret", None)
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "false")
    monkeypatch.delenv("COWORK_AUTH_TOKEN")
    get_app_settings.cache_clear()
    app = create_app()
    # With the store dependency out of the way, only FactoryBearerTokenMiddleware
    # can give this 401: without it, the requests reach the routes, whose own
    # 401 says signed_in_account_required.
    app.dependency_overrides[token_routes._registration_store] = lambda: factory_home.db_uri
    client = TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 12345))
    try:
        answers = [
            client.post("/api/v1/factory/worktrees", json={
                "session_id": "session-1", "work_item_id": item, "flow_agent": "start_work", "env": DESKTOP_ENV,
            }),
            client.post("/api/v1/factory/worktrees/restore", json={"session_id": "session-1", "env": DESKTOP_ENV}),
            client.post("/api/v1/factory/worktrees/release", json={"session_id": "session-1"}),
            client.delete("/api/v1/factory/worktrees/wt_1"),
        ]
    finally:
        client.close()
    assert [(answer.status_code, answer.json()) for answer in answers] == [(401, {"detail": "Unauthorized"})] * 4
    assert len(worktree_list(repo)) == 1
    assert factory_home.rows(sql="SELECT count(*) FROM factory_worktrees") == [(0,)]


def test_code_modes_runner_still_gives_its_commands_this_process_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_SERVER_PORT", "26866")
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    get_app_settings.cache_clear()
    folder = tmp_path / "folder"
    folder.mkdir()
    project = CodeProject(id="p", name="p", resources=[RepositoryResource(
        id="r", name="r", local_path=str(folder), computer_id="local", default_branch="main", commands=[SETUP],
    )])
    workspace = project_workspaces.TaskWorkspace(
        folder_id="r", folder_name="r", source_path=str(folder), workspace_path=str(folder),
        workspace_kind=project_workspaces.WorkspaceKind.direct_folder,
    )

    [result] = project_workspaces.ProjectCommandRunner().run(project, (workspace,), "setup", ports={})

    assert result.return_code == 0
    assert "COWORK_SERVER_PORT=26866" in (folder / "setup-env.txt").read_text().splitlines()


def _agent_folder(api, work_item_id: str, flow_agent: str) -> AgentFolder | None:
    with read_transaction(db_uri=api.db_uri) as session:
        item = get_work_item_in_transaction(session=session, owner_user_id="owner", work_item_id=work_item_id)
        return worktrees_module.AgentFolders(session).folder(item=item, flow_agent=flow_agent)


def shared_settings_at(folder: AgentFolder) -> str:
    """The shared Claude settings file at an ask's ``base_ref`` in its checkout, read as the desktop reads it: a
    full ref name names that ref, and a branch name resolves to the first of ``refs/heads/<name>``,
    ``refs/remotes/<name>`` and ``refs/remotes/origin/<name>`` that names a commit."""
    checkout, ref = Path(folder.path), folder.base_ref
    candidates = [ref] if ref.startswith("refs/") else [
        f"{prefix}{ref}" for prefix in ("refs/heads/", "refs/remotes/", "refs/remotes/origin/")
    ]
    for candidate in candidates:
        found = subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", f"{candidate}^{{commit}}"],
            cwd=checkout, capture_output=True, text=True,
        )
        if found.returncode == 0:
            return git(checkout, "cat-file", "blob", f"{found.stdout.strip()}:.claude/settings.json")
    raise AssertionError(f"{ref} names no commit in {checkout}")


def commit_settings(repo: Path, branch: str, mode: str) -> None:
    """Commit shared Claude settings on ``branch`` of the checkout, which stays on main."""
    git(repo, "switch", "-q", branch)
    (repo / ".claude").mkdir(exist_ok=True)
    (repo / ".claude" / "settings.json").write_text(f'{{"permissions": {{"defaultMode": "{mode}"}}}}\n')
    git(repo, "add", ".claude/settings.json")
    git(repo, "commit", "-q", "-m", f"Ask {mode}")
    git(repo, "switch", "-q", "main")


def test_a_next_agents_folder_is_its_first_repositorys_checkout(api):
    """The worktree the agent starts in comes from that checkout at the repository's base branch."""
    server = api.repository("server")
    api.repository("client")
    work_item_id = api.work_item()

    assert _agent_folder(api, work_item_id, "start_work") == AgentFolder(path=str(server), base_ref="staging")
    assert [entry["resource_id"] for entry in api.prepare(work_item_id).json()["worktrees"]] == ["server", "client"]


def test_a_next_agents_folder_names_the_base_branch_whose_shared_settings_its_worktree_holds(api):
    """The checkout's working tree can hold other Claude settings than the base branch the worktree is made
    at, so the ask names that ref, and reading the shared file at it gives the worktree's own."""
    server = api.repository("server")
    commit_settings(server, "staging", "dontAsk")
    (server / ".claude").mkdir(exist_ok=True)
    (server / ".claude" / "settings.json").write_text('{"permissions": {"defaultMode": "acceptEdits"}}\n')
    work_item_id = api.work_item()

    folder = _agent_folder(api, work_item_id, "start_work")
    assert folder == AgentFolder(path=str(server), base_ref="staging")
    shared = shared_settings_at(folder)
    [entry] = api.prepare(work_item_id).json()["worktrees"]
    assert (Path(entry["path"]) / ".claude" / "settings.json").read_text().strip() == shared
    assert "dontAsk" in shared


def test_a_next_agents_base_branch_resolves_as_the_worktree_manager_resolves_it(api):
    """The checkout can hold the base branch only as its remote's, beside a tag of the same name. The ask names the
    branch, and resolving it as the worktree manager does reads the settings the agent's worktree starts with,
    where Git's own reading of the name would take the tag."""
    server = api.repository("server")
    commit_settings(server, "staging", "dontAsk")
    git(server, "update-ref", "refs/remotes/origin/staging", "refs/heads/staging")
    git(server, "branch", "-q", "-D", "staging")
    git(server, "tag", "staging", "main")
    work_item_id = api.work_item()

    folder = _agent_folder(api, work_item_id, "start_work")
    assert folder == AgentFolder(path=str(server), base_ref="staging")
    [entry] = api.prepare(work_item_id).json()["worktrees"]
    shared = shared_settings_at(folder)
    assert (Path(entry["path"]) / ".claude" / "settings.json").read_text().strip() == shared
    assert "dontAsk" in shared
    assert git(server, "rev-parse", "staging^{commit}") == git(server, "rev-parse", "main")


def test_a_next_agent_with_no_repository_starts_in_the_projects_first_plain_folder(api, add_work_item_project_resources, tmp_path):
    notes = api.folder("notes")
    api.folder("site")
    checkout = make_repository(tmp_path, "scratch")
    add_work_item_project_resources(RepositoryResource(
        id="scratch", name="scratch", local_path=str(checkout), computer_id="this-mac",
    ))
    work_item_id = api.work_item(kind="general")

    assert _agent_folder(api, work_item_id, "answer") == AgentFolder(path=str(notes), base_ref=None)
    assert api.prepare(work_item_id, flow_agent="answer").json()["worktrees"][0]["path"] == str(notes)


@pytest.mark.parametrize("project", ["in_the_cowork_home", "with_an_unselected_repository"])
def test_a_next_agent_with_no_folder_to_work_in_starts_in_a_private_folder_with_no_settings(api, project, caplog):
    """Naming the folder logs nothing; only preparing a run logs the Project folder it leaves out."""
    select_none = project == "with_an_unselected_repository"
    if select_none:
        api.repository("server")
    work_item_id = api.work_item(select_none=select_none, kind="general")
    left_out = "A Project folder inside Cowork's private storage is left out of a Factory run"

    assert _agent_folder(api, work_item_id, "answer") == AgentFolder.private()
    assert left_out not in caplog.messages
    [entry] = api.prepare(work_item_id, flow_agent="answer").json()["worktrees"]
    assert (entry["resource_id"], Path(entry["path"]).name) == (None, "private")
    assert (left_out in caplog.messages) is not select_none


def test_a_next_agent_preparing_refuses_has_no_folder(api):
    api.repository("server")
    work_item_id = api.work_item(select_none=True, kind="feature")

    assert _agent_folder(api, work_item_id, "start_work") is None
    assert api.prepare(work_item_id).json()["error"] == "no_repository_selected"


def test_a_next_agents_repository_with_no_checkout_here_has_no_folder(api):
    api.repository("server", checkout=False)

    assert _agent_folder(api, api.work_item(), "start_work") is None


def test_a_writer_on_a_work_item_with_no_repository_starts_where_its_branch_step_puts_it(api):
    """Its branch step takes the Project's only repository with a remote, even one added after the hand-off."""
    work_item_id = api.work_item(kind="feature")
    assert _agent_folder(api, work_item_id, "build") is None

    server = api.repository("server")

    assert _agent_folder(api, work_item_id, "build") == AgentFolder(path=str(server), base_ref="staging")
    repositories, _ = branch_repositories(
        db_uri=api.db_uri, item=get_work_item(db_uri=api.db_uri, owner_user_id="owner", work_item_id=work_item_id),
    )
    assert [repository.resource_id for repository in repositories] == ["server"]


def test_a_writer_on_a_work_item_with_no_repository_has_no_folder_in_a_project_with_several(api):
    """Its Start refuses until the person picks, so no folder is named and Plan still has the folder rules it had."""
    work_item_id = api.work_item(kind="feature")
    api.repository("server")
    api.repository("client")

    assert _agent_folder(api, work_item_id, "build") is None
    with pytest.raises(NoRepository, match="no_repository_selected"):
        branch_repositories(
            db_uri=api.db_uri, item=get_work_item(db_uri=api.db_uri, owner_user_id="owner", work_item_id=work_item_id),
        )


def test_a_writer_has_no_folder_where_the_projects_only_repository_has_no_default_branch(
    api, add_work_item_project_resources, tmp_path,
):
    work_item_id = api.work_item(kind="feature")
    add_work_item_project_resources(RepositoryResource(
        id="server", name="server", source_url="https://github.com/example/server", local_path=str(tmp_path),
    ))

    assert _agent_folder(api, work_item_id, "build") is None


@pytest.mark.parametrize("kind", ["feature", "docs", "general", None])
def test_plan_with_no_repository_gets_a_private_folder_unless_its_kind_changes_code(api, kind):
    work_item_id = api.work_item(kind=kind)
    api.repository("server")
    api.repository("client")

    prepared = api.prepare(work_item_id)

    if kind == "feature":
        assert (prepared.status_code, prepared.json()["error"]) == (422, "no_repository_selected")
    else:
        [entry] = prepared.json()["worktrees"]
        assert (entry["resource_id"], Path(entry["path"]).name) == (None, "private")


def test_a_reader_uses_the_work_items_branch_only_where_the_branch_step_made_it():
    from datetime import UTC, datetime

    from cowork.factory.work_item_contracts import WorkItem, WorkItemRepository

    made = datetime.now(UTC)
    # The branch step made the branch in api, then failed in web.
    item = WorkItem(
        id="3f9a1c2e-7b4d-4c1a-9e2f-5a6b7c8d9e0f", title="Partial branch", project_id="project", owner_user_id="owner", branch="feat/x",
        created_at=made, updated_at=made, repositories=[
            WorkItemRepository(resource_id="api", repo="example/api", base_branch="main", branch_created_at=made),
            WorkItemRepository(resource_id="web", repo="example/web", base_branch="staging"),
        ],
    )
    assert [worktrees_module.reader_revision(item=item, repository=repo) for repo in item.repositories] == ["feat/x", "staging"]
    rows = [SimpleNamespace(resource_id="api", base_branch="feat/x", kind="worktree"),
            SimpleNamespace(resource_id="web", base_branch="staging", kind="worktree")]
    assert worktrees_module._same_selection(rows, item)
    assert not worktrees_module._same_selection([*rows[:1], SimpleNamespace(resource_id="web", base_branch="feat/x", kind="worktree")], item)


@pytest.mark.parametrize("worktree_id", [
    "wt_1/../wt_2",
    "wt_" + "0" * 31,
    "wt_" + "A" * 32,
    "wt_0x" + "0" * 30,
    "wt_" + "0" * 31 + " ",
    "WT_" + "0" * 32,
    "0" * 32,
])
def test_a_worktree_id_that_isnt_a_written_key_is_missing(worktree_id, monkeypatch):
    """The route refuses any id ``_new_public_id`` couldn't have written before it reads a row."""
    monkeypatch.setattr(worktree_routes, "_owner", lambda: "owner")
    answer = worktree_routes.remove(worktree_id, db_uri="sqlite:///unused.db")
    assert answer.status_code == 404
    assert b"worktree_not_found" in answer.body


def test_a_written_worktree_id_is_its_own_key():
    for _ in range(50):
        worktree_id = worktrees_module._new_public_id()
        assert worktrees_module.worktree_key(worktree_id) == worktree_id
    assert worktrees_module.worktree_key("wt_" + "0" * 32) == "wt_" + "0" * 32
