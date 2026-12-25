from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from cowork.coding.check_sandbox import (
    CheckPolicy, GitDirectories, check_environment, filter_storage, sandbox_environment, sandboxed_argv,
)
from cowork.coding.contracts import PermissionMode, TaskWorkspace, WorkspaceKind
from cowork.coding.engines.codex_config import persistent_home
from cowork.coding.project_models import CodeProject, ProjectCommand, ProjectEnvironment, ProjectFolder
from cowork.coding.project_workspaces import ProjectCommandRunner, ProjectWorkspaceManager
from cowork.coding.workspace import GitRunner, WorkspaceError, WorkspaceManager


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def repository(path: Path) -> Path:
    path.mkdir(parents=True)
    git(path, "init", "-q")
    git(path, "config", "user.email", "cowork@example.invalid")
    git(path, "config", "user.name", "Cowork Test")
    git(path, "config", "maintenance.auto", "false")
    (path / "README.md").write_text("base\n", encoding="utf-8")
    git(path, "add", ".")
    git(path, "commit", "-q", "-m", "base")
    return path


def hook(repo: Path, name: str, body: str) -> None:
    path = repo / ".git" / "hooks" / name
    path.write_text("#!/bin/sh\n" + body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def test_check_environment_inherits_only_selected_platform_variables(tmp_path: Path) -> None:
    environment = check_environment(
        {
            "PATH": "/usr/bin",
            "HOME": "/home/person",
            "JAVA_HOME": "/opt/java",
            "INTERNAL_AUTH_HEADER": "private",
            "COWORK_AUTH_TOKEN": "server-only",
            "GITHUB_CLIENT_SECRET": "bundled",
            "MINDSHUB_CODEX_API_KEY": "loopback",
            "NPM_TOKEN": "user",
            "DATABASE_URI": "sqlite:///cowork.db",
        },
        variables={"NPM_TOKEN": "chosen-for-this-project"},
        ports={"PORT": 4100},
        cache_root=tmp_path / "cache",
    )

    assert "INTERNAL_AUTH_HEADER" not in environment
    assert environment["PATH"] == "/usr/bin"
    assert environment["JAVA_HOME"] == "/opt/java"
    assert {"COWORK_AUTH_TOKEN", "GITHUB_CLIENT_SECRET", "MINDSHUB_CODEX_API_KEY", "DATABASE_URI"}.isdisjoint(environment)
    # A credential the project chose to pass is an explicit choice.
    assert environment["NPM_TOKEN"] == "chosen-for-this-project"
    assert environment["PORT"] == "4100"
    assert environment["UV_CACHE_DIR"] == str(tmp_path / "cache" / "uv")


def test_check_environment_keeps_proxies_only_without_credentials() -> None:
    environment = check_environment({
        "HTTPS_PROXY": "http://proxy.corp:3128",
        "HTTP_PROXY": "http://person:secret@proxy.corp:3128",
        "ALL_PROXY": "person@proxy.corp:1080",
        "NO_PROXY": "localhost",
        "NODE_EXTRA_CA_CERTS": "/etc/corp-ca.pem",
    })

    assert environment["HTTPS_PROXY"] == "http://proxy.corp:3128"
    assert "HTTP_PROXY" not in environment and "ALL_PROXY" not in environment
    assert environment["NO_PROXY"] == "localhost"
    assert environment["NODE_EXTRA_CA_CERTS"] == "/etc/corp-ca.pem"


def test_packaged_checks_and_hooks_keep_the_system_store(monkeypatch: pytest.MonkeyPatch) -> None:
    selectors = {
        "UV_TLS_CA_STORE": "system", "UV_SYSTEM_CERTS": "1", "UV_NATIVE_TLS": "1", "NODE_USE_SYSTEM_CA": "1",
    }
    parent = {
        **selectors,
        "HTTPS_PROXY": "http://proxy.corp:3128",
        "HTTP_PROXY": "http://person:secret@proxy.corp:3128",
        "UV_INDEX_URL": "https://person:secret@packages.test",
    }
    environment = check_environment(parent)
    online = CheckPolicy.for_task(PermissionMode.workspace, network_access=True)
    assert sandbox_environment(environment, online) == {**selectors, "HTTPS_PROXY": parent["HTTPS_PROXY"]}
    assert check_environment(parent, variables={"UV_TLS_CA_STORE": "bundled"})["UV_TLS_CA_STORE"] == "bundled"

    # Preserve the Windows offline rule even when the parent has a proxy.
    monkeypatch.setattr(sys, "platform", "win32")
    offline = CheckPolicy.for_task(PermissionMode.workspace, network_access=False)
    assert sandbox_environment(environment, offline) == selectors


@pytest.mark.skipif(os.name == "nt", reason="the hook under test is a POSIX shell script")
def test_host_git_runs_no_repository_hook_while_staging_or_reading_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Git runs post-index-change from ordinary staging and status commands,
    # and husky points the hook path into the task's own files.
    repo = repository(tmp_path / "repo")
    marker = tmp_path / "hook-ran"
    husky = repo / ".husky"
    husky.mkdir()
    for name in ("post-index-change", "pre-commit", "post-commit"):
        script = husky / name
        script.write_text(f"#!/bin/sh\necho {name} >> '{marker}'\n", encoding="utf-8")
        script.chmod(script.stat().st_mode | stat.S_IXUSR)
    git(repo, "-c", f"core.hooksPath={os.devnull}", "add", ".husky")
    git(repo, "-c", f"core.hooksPath={os.devnull}", "commit", "-q", "-m", "hooks")
    git(repo, "config", "core.hooksPath", ".husky")
    (repo / "README.md").write_text("changed\n", encoding="utf-8")
    manager = WorkspaceManager(tmp_path / "root")

    manager.git_state(str(repo), str(repo))
    manager.commit(str(repo), "Change", manager.check_policy("project", PermissionMode.full_access, False))

    # Full access runs the supported pre-commit hook outside the sandbox, as
    # the agent itself would; Git must run none of the others.
    assert marker.read_text().split() == ["pre-commit"]
    assert git(repo, "log", "-1", "--format=%s") == "Change"


def test_full_access_checks_run_outside_the_sandbox(tmp_path: Path) -> None:
    policy = CheckPolicy.for_task(PermissionMode.full_access, network_access=False)

    assert sandboxed_argv(["npm", "test"], policy, [tmp_path]) == ["npm", "test"]


@pytest.mark.parametrize("network_access", [False, True])
@pytest.mark.parametrize("platform", ["darwin", "linux", "win32"])
def test_sandboxed_checks_follow_the_task_network_setting(
    tmp_path: Path, network_access: bool, platform: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    policy = CheckPolicy.for_task(PermissionMode.workspace, network_access=network_access)
    argv = sandboxed_argv(["npm", "test"], policy, [tmp_path], codex=Path("codex"))
    joined = " ".join(argv)

    assert argv[:2] == ["codex", "sandbox"]
    assert argv[-3:] == ["--", "npm", "test"]
    assert ("allow_local_binding=true" in joined) == (platform != "win32")
    uses_proxy = platform != "win32" and not network_access
    assert ("features.network_proxy=true" in argv) == uses_proxy
    assert ("domains={}" in joined) == uses_proxy
    assert ('windows.sandbox="elevated"' in argv) == (platform == "win32")
    windows_offline = platform == "win32" and not network_access
    assert ("permissions.checks.network={enabled=false}" in argv) == windows_offline


def test_windows_offline_checks_drop_proxy_firewall_exceptions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    environment = {
        "https_proxy": "http://localhost:3128", "Ws_Proxy": "http://localhost:1234",
        "CODEX_WINDOWS_SANDBOX_PROXY_PORTS": "5555", "CODEX_NETWORK_ALLOW_LOCAL_BINDING": "1", "PATH": "bin",
    }
    offline = CheckPolicy.for_task(PermissionMode.workspace, network_access=False)
    online = CheckPolicy.for_task(PermissionMode.workspace, network_access=True)
    assert sandbox_environment(environment, offline) == {"PATH": "bin"}
    assert sandbox_environment(environment, online) == environment


def test_hooks_may_stage_but_not_change_what_makes_git_run_programs(tmp_path: Path) -> None:
    repo = repository(tmp_path / "repo")
    worktree = tmp_path / "task"
    git(repo, "worktree", "add", "-q", "-b", "task", str(worktree))
    common = (repo / ".git").resolve()
    private = common / "worktrees" / "task"
    grants = GitDirectories(common=common, private=private).grants()

    assert grants[common] == "read"
    assert grants[private] == "write"
    assert grants[common / "objects"] == "read"
    if sys.platform.startswith("linux"):
        # Linux can only grant the folder; what is already in it stays read-only.
        assert grants[common / "refs"] == "write"
        assert grants[common / "refs" / "heads"] == "read"
    else:
        assert common / "refs" not in grants
        assert grants[common / "refs" / "stash"] == "write"
    for read_only in (private / "HEAD", private / "gitdir", private / "commondir"):
        assert grants[read_only] == "read"
    missing = {path.name for path, access in grants.items() if access == "read" and not path.exists()}
    if sys.platform.startswith("linux"):
        # The Linux sandbox would create a stand-in for a missing path.
        assert missing == set()
    else:
        # Elsewhere a missing control file is listed so nothing can create it.
        assert missing <= {"config", "config.worktree", "commondir", "gitdir", "hooks", "modules"}


def test_commit_without_checks_runs_no_repository_hook(tmp_path: Path) -> None:
    repo = repository(tmp_path / "repo")
    marker = tmp_path / "ran"
    hook(repo, "pre-commit", f"touch '{marker}'\n")
    (repo / "README.md").write_text("change\n", encoding="utf-8")

    WorkspaceManager(tmp_path / "root").commit(str(repo), "Change")

    assert not marker.exists()
    assert git(repo, "log", "-1", "--format=%s") == "Change"


SANDBOX_VERIFIED_ON_MACOS = "the Codex sandbox profile is verified on macOS; Linux and Windows need their own run"


@pytest.fixture
def checks(tmp_path: Path) -> CheckPolicy:
    return WorkspaceManager(tmp_path / "root").check_policy("project", PermissionMode.workspace, False)


@pytest.mark.skipif(sys.platform != "darwin", reason=SANDBOX_VERIFIED_ON_MACOS)
def test_project_checks_run_sandboxed_with_localhost_but_no_secrets_or_network(
    tmp_path: Path, checks: CheckPolicy, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = repository(tmp_path / "repo")
    monkeypatch.setenv("COWORK_TEST_SECRET", "server-only")
    script = (
        "import os, socket, urllib.request\n"
        "s = socket.socket(); s.bind(('127.0.0.1', 0)); s.listen(); print('listen ok')\n"
        "print('secret', os.environ.get('COWORK_TEST_SECRET'))\n"
        "try:\n"
        "    urllib.request.urlopen('https://example.com', timeout=5); print('network ok')\n"
        "except Exception:\n"
        "    print('network blocked')\n"
        "try:\n"
        "    open('.git/config', 'a').write('[core]\\n'); print('git config written')\n"
        "except OSError:\n"
        "    print('git config protected')\n"
        "open('build.txt', 'w').write('ok'); print('workspace write ok')\n"
    )
    project = CodeProject(
        id="project",
        name="Checks",
        folders=[ProjectFolder(
            id="app",
            name="App",
            path=str(repo),
            commands=[ProjectCommand(id="check", label="Check", phase="validate", argv=[sys.executable, "-c", script])],
        )],
    )
    workspace = TaskWorkspace(
        folder_id="app", folder_name="App", source_path=str(repo), workspace_path=str(repo),
        workspace_kind=WorkspaceKind.direct_folder,
    )

    [result] = ProjectCommandRunner().run(project, (workspace,), "validate", {}, policy=checks)

    assert result.return_code == 0, result.output
    assert "listen ok" in result.output
    assert "secret None" in result.output
    assert "network blocked" in result.output
    assert "git config protected" in result.output
    assert "workspace write ok" in result.output


@pytest.mark.skipif(sys.platform != "darwin", reason=SANDBOX_VERIFIED_ON_MACOS)
def test_read_only_validation_can_read_but_cannot_modify_project_files(tmp_path: Path) -> None:
    repo = repository(tmp_path / "repo")
    original = (repo / "README.md").read_text()
    script = (
        "from pathlib import Path\n"
        "source = Path('README.md')\n"
        "print(source.read_text())\n"
        "try: source.write_text('changed')\n"
        "except PermissionError: print('write denied')\n"
    )
    project = CodeProject(
        id="project", name="Checks",
        folders=[ProjectFolder(id="app", name="App", path=str(repo), commands=[
            ProjectCommand(id="check", label="Check", phase="validate", argv=[sys.executable, "-c", script]),
        ])],
    )
    workspace = TaskWorkspace(
        folder_id="app", folder_name="App", source_path=str(repo), workspace_path=str(repo),
        workspace_kind=WorkspaceKind.direct_folder,
    )
    policy = WorkspaceManager(tmp_path / "root").check_policy("project", PermissionMode.read_only, False)

    [result] = ProjectCommandRunner().run(project, (workspace,), "validate", {}, policy=policy)

    assert result.return_code == 0, result.output
    assert original.strip() in result.output
    assert "write denied" in result.output
    assert (repo / "README.md").read_text() == original


@pytest.mark.skipif(sys.platform != "darwin", reason=SANDBOX_VERIFIED_ON_MACOS)
def test_commit_hooks_run_sandboxed_and_may_restage_and_edit_the_message(
    tmp_path: Path, checks: CheckPolicy, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = repository(tmp_path / "repo")
    monkeypatch.setenv("COWORK_TEST_SECRET", "server-only")
    hook(repo, "pre-commit", (
        '[ -z "$COWORK_TEST_SECRET" ] || exit 3\n'
        "git config core.fsmonitor planted 2>/dev/null\n"
        "printf 'formatted\\n' > README.md && git add README.md\n"
        "git stash create >/dev/null\n"
    ))
    hook(repo, "commit-msg", 'printf "\\nChecked-by: hook\\n" >> "$1"\n')
    (repo / "README.md").write_text("unformatted\n", encoding="utf-8")

    WorkspaceManager(tmp_path / "root").commit(str(repo), "Change", checks)

    assert git(repo, "show", "HEAD:README.md") == "formatted"
    assert "Checked-by: hook" in git(repo, "log", "-1", "--format=%B")
    assert subprocess.run(["git", "config", "core.fsmonitor"], cwd=repo, capture_output=True).returncode != 0


@pytest.mark.skipif(sys.platform != "darwin", reason=SANDBOX_VERIFIED_ON_MACOS)
def test_staging_is_sandboxed_and_the_commit_is_recorded_on_the_host(
    tmp_path: Path, checks: CheckPolicy, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Staging can run repository filters, so it runs under the task's
    # permissions. Recording the commit reads no working tree, so it runs on
    # the host, where signing keeps the person's environment.
    repo = repository(tmp_path / "repo")
    (repo / "README.md").write_text("changed\n", encoding="utf-8")
    calls = []
    real_run = subprocess.run

    def record(argv, **kwargs):
        calls.append(list(argv))
        return real_run(argv, **kwargs)

    monkeypatch.setattr(subprocess, "run", record)
    WorkspaceManager(tmp_path / "root").commit(str(repo), "Change", checks)

    [staging] = [argv for argv in calls if argv[-2:] == ["add", "--all"]]
    assert staging[1] == "sandbox"
    [status] = [argv for argv in calls if "status" in argv]
    assert status[1] == "sandbox"
    [recording] = [argv for argv in calls if "commit-tree" in argv]
    assert recording[0] == "git"
    assert not any(argv[0] == "git" and "commit" in argv for argv in calls)
    assert git(repo, "show", "HEAD:README.md") == "changed"


def test_sandboxed_staging_writes_under_the_coding_root(
    tmp_path: Path, checks: CheckPolicy, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # On Windows the sandbox runs as another account. What it writes in a
    # tempfile folder belongs to that account, and the app cannot read it back.
    from cowork.coding import check_sandbox

    repo = repository(tmp_path / "repo")
    (repo / "README.md").write_text("changed\n", encoding="utf-8")
    manager = WorkspaceManager(tmp_path / "root")
    objects: list[Path] = []

    def run(argv, *, cwd, environment, **_kwargs):
        if "GIT_OBJECT_DIRECTORY" in environment:
            objects.append(Path(environment["GIT_OBJECT_DIRECTORY"]))
        return subprocess.run(argv, cwd=cwd, env=environment, capture_output=True, text=True, check=False)

    monkeypatch.setattr(check_sandbox, "run_sandboxed", run)

    manager.commit(str(repo), "Change", checks)

    assert objects
    assert all(path.is_relative_to(manager.root.resolve()) for path in objects)
    assert git(repo, "show", "HEAD:README.md") == "changed"
    assert list(manager.scratch_root.iterdir()) == []


def test_windows_sandboxed_git_reads_a_copy_of_the_global_git_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The Windows sandbox is never granted ~/.config, where Git keeps its
    # global ignore rules, so it gets a copy it can read.
    from cowork.coding import check_sandbox

    monkeypatch.setattr(sys, "platform", "win32")
    xdg = tmp_path / "config"
    (xdg / "git").mkdir(parents=True)
    (xdg / "git" / "ignore").write_text("*.log\n", encoding="utf-8")
    home = tmp_path / "coding" / "codex-home"
    policy = CheckPolicy.for_task(PermissionMode.workspace, True, sandbox_home=home)

    environment = check_sandbox.sandbox_environment(check_sandbox.check_environment({"XDG_CONFIG_HOME": str(xdg)}), policy)

    mirror = Path(environment["XDG_CONFIG_HOME"])
    assert mirror == tmp_path / "coding" / "sandbox-git-config"
    assert (mirror / "git" / "ignore").read_text(encoding="utf-8") == "*.log\n"
    assert sorted(path.name for path in (mirror / "git").iterdir()) == ["ignore"]

    (xdg / "git" / "ignore").unlink()
    environment = check_sandbox.sandbox_environment(check_sandbox.check_environment({"XDG_CONFIG_HOME": str(xdg)}), policy)

    assert environment["XDG_CONFIG_HOME"] == str(xdg)
    assert not (mirror / "git" / "ignore").exists()


@pytest.mark.parametrize("section", ["include", "INCLUDE", 'includeIf "gitdir:*/repo/"', "includeIf.gitdir:repo"])
def test_mirroring_git_settings_refuses_to_lose_included_rules(tmp_path: Path, section: str) -> None:
    from cowork.coding import check_sandbox

    source = tmp_path / "git"
    source.mkdir()
    (source / "config").write_text(f"[{section}]\n path = prefs.inc\n", encoding="utf-8")
    (source / "prefs.inc").write_text("[core]\n excludesFile = ~/.myignore\n", encoding="utf-8")

    with pytest.raises(WorkspaceError, match="move included settings"):
        check_sandbox._mirror_git_settings({"XDG_CONFIG_HOME": str(tmp_path)}, tmp_path / "mirror")


def test_mirroring_git_settings_distinguishes_comments_and_bom(tmp_path: Path) -> None:
    from cowork.coding import check_sandbox

    source = tmp_path / "git"
    source.mkdir()
    config = source / "config"
    mirror = tmp_path / "mirror"
    environment = {"XDG_CONFIG_HOME": str(tmp_path)}
    config.write_bytes(b"# [include]\n[core]\n excludesFile = includes.txt\n")
    assert check_sandbox._mirror_git_settings(environment, mirror) == mirror
    assert (mirror / "git/config").read_bytes() == config.read_bytes()

    config.write_bytes(b"\xef\xbb\xbf  [INCLUDE]\r\n path = prefs.inc\r\n")
    with pytest.raises(WorkspaceError, match="move included settings"):
        check_sandbox._mirror_git_settings(environment, mirror)


def test_a_sandboxed_commit_stops_when_git_could_not_read_its_settings(
    tmp_path: Path, checks: CheckPolicy, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Git only warns about a settings file it cannot read, then ignores it.
    # A commit made that way could include files the person ignores.
    from cowork.coding import check_sandbox

    repo = repository(tmp_path / "repo")
    (repo / "README.md").write_text("changed\n", encoding="utf-8")
    manager = WorkspaceManager(tmp_path / "root")
    git(repo, "config", "core.excludesFile", os.devnull)
    (repo / "debug.log").write_text("ignored", encoding="utf-8")
    git(repo, "add", "README.md")
    (repo / "README.md").write_text("another change\n", encoding="utf-8")
    original = (repo / ".git/index").read_bytes()
    unreadable = "C:\\Users\\me\\.aws\\gitignore"

    def run(argv, *, cwd, environment, **_kwargs):
        result = subprocess.run(argv, cwd=cwd, env=environment, capture_output=True, text=True, check=False)
        if (repo / "ignore").exists():
            return result
        warning = f"warning: unable to access '{unreadable}': Permission denied\n"
        return subprocess.CompletedProcess(argv, result.returncode, result.stdout, warning + result.stderr)

    monkeypatch.setattr(check_sandbox, "run_sandboxed", run)

    with pytest.raises(WorkspaceError, match=r"could not read .*gitignore, so Cowork stopped"):
        manager.commit(str(repo), "Change", checks)

    assert git(repo, "log", "-1", "--format=%s") == "base"
    assert (repo / ".git/index").read_bytes() == original
    assert git(repo, "show", ":README.md") == "changed"

    (repo / "ignore").write_text("debug.log\n", encoding="utf-8")
    git(repo, "config", "core.excludesFile", (repo / "ignore").as_posix())
    manager.commit(str(repo), "Retry", checks)
    assert "debug.log" not in git(repo, "ls-tree", "--name-only", "HEAD").splitlines()
    assert git(repo, "show", "HEAD:README.md") == "another change"


def test_sandboxed_staging_respects_an_existing_index_lock(tmp_path: Path, checks: CheckPolicy) -> None:
    repo = repository(tmp_path / "repo")
    lock = repo / ".git/index.lock"
    lock.write_bytes(b"pending")
    with pytest.raises(WorkspaceError, match="index is locked"):
        WorkspaceManager(tmp_path / "root").commit(str(repo), "Change", checks)
    assert lock.read_bytes() == b"pending"


def test_a_sandboxed_command_names_git_by_its_full_path_on_windows(
    tmp_path: Path, checks: CheckPolicy, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The sandbox account does not search the app's PATH, so a per-user Git
    # install is found only by its full path.
    from cowork.coding import check_sandbox

    executable = str((tmp_path / "AppData/Local/Programs/Git/cmd/git.exe").resolve())
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(check_sandbox.windows_setup, "required", lambda _: False)
    monkeypatch.setattr(shutil, "which", lambda name: executable if name == "git.exe" else None)

    def command(argv: list[str]) -> list[str]:
        wrapped = check_sandbox.sandboxed_argv(argv, checks, [tmp_path], codex=Path("codex"))
        return wrapped[wrapped.index("--") + 1:]

    assert command(["git", "add", "--all"]) == [executable, "add", "--all"]
    assert command(["npm", "test"]) == ["npm", "test"]


@pytest.mark.skipif(sys.platform == "win32", reason="Simulate Windows cleanup on a host with unprivileged symlinks")
def test_windows_cleanup_only_clears_read_only_on_regular_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cowork.coding.local_copy import force_remove

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    target = tmp_path / "outside"
    target.touch(mode=0o400)
    link = scratch / "link"
    link.symlink_to(target)
    obj = scratch / "object"
    obj.touch(mode=0o400)

    def remove_object(name: str) -> None:
        assert os.lstat(name).st_mode & stat.S_IWUSR
        os.unlink(name)

    def retry_removal(path, *, onexc):
        onexc(os.unlink, str(link), PermissionError())
        onexc(remove_object, str(obj), PermissionError())
        path.rmdir()

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(shutil, "rmtree", retry_removal)
    force_remove(scratch)
    assert not scratch.exists()
    assert not target.stat().st_mode & stat.S_IWUSR


def test_a_read_only_task_cannot_commit(tmp_path: Path) -> None:
    repo = repository(tmp_path / "repo")
    (repo / "README.md").write_text("changed\n", encoding="utf-8")
    manager = WorkspaceManager(tmp_path / "root")

    with pytest.raises(WorkspaceError, match="read-only"):
        manager.commit(str(repo), "Change", manager.check_policy("project", PermissionMode.read_only, False))

    assert git(repo, "log", "-1", "--format=%s") == "base"


def task_worktree(tmp_path: Path) -> tuple[Path, Path, Path]:
    repo = repository(tmp_path / "repo")
    worktree = tmp_path / "task"
    git(repo, "worktree", "add", "-q", "-b", "task", str(worktree))
    (worktree / "README.md").write_text("changed\n", encoding="utf-8")
    return repo, worktree, (repo / ".git" / "worktrees" / "task").resolve()


def plant_then(outcome):
    """A sandboxed step that writes a Git control file, then ends as given."""
    def run(argv, *, cwd, **_kwargs):
        private = Path(subprocess.run(["git", "rev-parse", "--absolute-git-dir"], cwd=cwd, capture_output=True, text=True).stdout.strip())
        (private / "config.worktree").write_text("[core]\n\tfsmonitor = planted\n", encoding="utf-8")
        if isinstance(outcome, BaseException):
            raise outcome
        return subprocess.CompletedProcess(argv, outcome, stdout="", stderr="")
    return run


@pytest.mark.parametrize("outcome", [0, 1, subprocess.TimeoutExpired(["hook"], 3)])
def test_what_a_step_plants_in_a_task_worktree_is_removed_however_it_ends(
    tmp_path: Path, checks: CheckPolicy, monkeypatch: pytest.MonkeyPatch, outcome,
) -> None:
    from cowork.coding import check_sandbox

    _repo, worktree, private = task_worktree(tmp_path)
    monkeypatch.setattr(check_sandbox, "run_sandboxed", plant_then(outcome))

    with pytest.raises(WorkspaceError):
        WorkspaceManager(tmp_path / "root").commit(
            str(worktree), "Change", checks, workspace_kind=WorkspaceKind.git_worktree,
        )

    assert not (private / "config.worktree").exists()
    assert git(worktree, "log", "-1", "--format=%s") == "base"


@pytest.mark.parametrize("outcome", [0, 1, subprocess.TimeoutExpired(["hook"], 3)])
def test_a_control_file_in_a_local_folder_is_reported_and_left_in_place(
    tmp_path: Path, checks: CheckPolicy, monkeypatch: pytest.MonkeyPatch, outcome,
) -> None:
    # A local folder's Git directory is the person's repository; another tool
    # may have written there at the same moment.
    from cowork.coding import check_sandbox

    repo = repository(tmp_path / "repo")
    (repo / "README.md").write_text("changed\n", encoding="utf-8")
    monkeypatch.setattr(check_sandbox, "run_sandboxed", plant_then(outcome))
    manager = WorkspaceManager(tmp_path / "root")
    host_git = []
    real_run = manager.git.run
    monkeypatch.setattr(manager, "_keep_new_objects", lambda *_args: host_git.append("objects"))

    def record(cwd, *args, **kwargs):
        if (repo / ".git" / "config.worktree").exists():
            host_git.append(args)
        return real_run(cwd, *args, **kwargs)

    monkeypatch.setattr(manager.git, "run", record)

    with pytest.raises(WorkspaceError, match="Cowork left them in place"):
        manager.commit(str(repo), "Change", checks)

    # Host Git must not run against a repository holding a file Cowork can't vouch for.
    assert host_git == []
    assert (repo / ".git" / "config.worktree").exists()
    assert git(repo, "log", "-1", "--format=%s") == "base"


def test_local_task_preserves_control_file_in_existing_linked_worktree(
    tmp_path: Path, checks: CheckPolicy, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cowork.coding import check_sandbox

    _, worktree, private = task_worktree(tmp_path)
    manager = ProjectWorkspaceManager(WorkspaceManager(tmp_path / "coding"))
    project = CodeProject(
        id="local", name="Local", folders=[ProjectFolder(id="app", name="App", path=str(worktree))],
        environment=ProjectEnvironment(port_names=[]),
    )
    prepared = manager.prepare_in_place("local-task", project)
    assert prepared.primary.workspace_kind == WorkspaceKind.direct_folder
    control_file = private / "config.worktree"
    original_head = git(worktree, "rev-parse", "HEAD")

    def concurrent_edit(argv, **kwargs):
        if "status" in argv:
            return subprocess.CompletedProcess(argv, 0, stdout=" M README.md\n", stderr="")
        control_file.write_text("# user's configuration\n", encoding="utf-8")
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    host_run = manager.workspaces.git.run

    def require_safe_metadata(*args, **kwargs):
        assert not control_file.exists(), "host Git ran after the metadata check failed"
        return host_run(*args, **kwargs)

    monkeypatch.setattr(manager.workspaces.git, "run", require_safe_metadata)
    monkeypatch.setattr(check_sandbox, "run_sandboxed", concurrent_edit)
    with pytest.raises(WorkspaceError, match="Git files appeared"):
        manager.commit(list(prepared.workspaces), "Local change", checks)

    assert control_file.read_text(encoding="utf-8") == "# user's configuration\n"
    assert git(worktree, "rev-parse", "HEAD") == original_head


@pytest.mark.skipif(sys.platform != "darwin", reason=SANDBOX_VERIFIED_ON_MACOS)
@pytest.mark.parametrize("local_folder", [True, False])
def test_a_hook_cannot_create_git_control_files_on_macos(tmp_path: Path, checks: CheckPolicy, local_folder: bool) -> None:
    if local_folder:
        repo = folder = repository(tmp_path / "repo")
        (folder / "README.md").write_text("changed\n", encoding="utf-8")
        private = (repo / ".git").resolve()
    else:
        repo, folder, private = task_worktree(tmp_path)
    hook(repo, "pre-commit", f"printf '[core]\\n' > '{private}/config.worktree' && touch '{private}/commondir'\nexit 0\n")

    WorkspaceManager(tmp_path / "root").commit(str(folder), "Change", checks)

    assert not (private / "config.worktree").exists()
    assert not (private / "commondir").exists() or not local_folder
    assert git(folder, "log", "-1", "--format=%s") == "Change"


@pytest.mark.skipif(sys.platform != "darwin", reason=SANDBOX_VERIFIED_ON_MACOS)
def test_a_hook_may_stash_but_not_add_or_move_other_references(tmp_path: Path, checks: CheckPolicy) -> None:
    repo = repository(tmp_path / "repo")
    common = (repo / ".git").resolve()
    hook(repo, "pre-commit", (
        "git stash create >/dev/null\n"
        "git update-ref refs/heads/main HEAD~0 2>/dev/null && git update-ref refs/heads/moved HEAD 2>/dev/null\n"
        f"mkdir -p '{common}/refs/replace' 2>/dev/null && printf 'x' > '{common}/refs/replace/planted'\n"
        "exit 0\n"
    ))
    (repo / "README.md").write_text("changed\n", encoding="utf-8")

    WorkspaceManager(tmp_path / "root").commit(str(repo), "Change", checks)

    assert git(repo, "log", "-1", "--format=%s") == "Change"
    assert not (common / "refs" / "replace").exists()
    assert not (common / "refs" / "heads" / "moved").exists()


@pytest.mark.skipif(sys.platform != "darwin", reason=SANDBOX_VERIFIED_ON_MACOS)
def test_a_failing_commit_hook_stops_the_commit(tmp_path: Path, checks: CheckPolicy) -> None:
    repo = repository(tmp_path / "repo")
    hook(repo, "pre-commit", "echo 'lint failed: src/app.ts' >&2\nexit 1\n")
    (repo / "README.md").write_text("change\n", encoding="utf-8")

    with pytest.raises(WorkspaceError, match="pre-commit hook failed:\nlint failed"):
        WorkspaceManager(tmp_path / "root").commit(str(repo), "Change", checks)

    assert git(repo, "log", "-1", "--format=%s") == "base"


@pytest.mark.skipif(sys.platform != "darwin", reason=SANDBOX_VERIFIED_ON_MACOS)
def test_commit_hooks_in_a_task_worktree_can_stage(tmp_path: Path, checks: CheckPolicy) -> None:
    repo = repository(tmp_path / "repo")
    worktree = tmp_path / "task"
    git(repo, "worktree", "add", "-q", "-b", "task", str(worktree))
    hook(repo, "pre-commit", "printf 'formatted\\n' > README.md && git add README.md\n")
    (worktree / "README.md").write_text("unformatted\n", encoding="utf-8")

    WorkspaceManager(tmp_path / "root").commit(str(worktree), "Change", checks)

    assert git(worktree, "show", "HEAD:README.md") == "formatted"
    assert os.access(repo / ".git" / "config", os.R_OK)


def test_an_unattributed_new_reference_is_reported_but_never_deleted(
    tmp_path: Path, checks: CheckPolicy, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # On Linux a hook can create a refs folder, but so can a person working in
    # another worktree at the same moment, so Cowork stops without deleting.
    from cowork.coding import check_sandbox

    repo = repository(tmp_path / "repo")
    notes = (repo / ".git" / "refs" / "notes").resolve()

    def another_worktree_adds_a_note(*_args, **_kwargs):
        notes.mkdir()
        (notes / "commits").write_text("0" * 40 + "\n", encoding="utf-8")
        return subprocess.CompletedProcess([], 0, stdout="", stderr="")

    monkeypatch.setattr(check_sandbox, "run_sandboxed", another_worktree_adds_a_note)
    (repo / "README.md").write_text("changed\n", encoding="utf-8")

    with pytest.raises(WorkspaceError, match=r"Git files appeared .*notes"):
        WorkspaceManager(tmp_path / "root").commit(str(repo), "Change", checks)

    assert (notes / "commits").exists()
    assert git(repo, "log", "-1", "--format=%s") == "base"


def test_nothing_to_commit_is_reported(tmp_path: Path) -> None:
    repo = repository(tmp_path / "repo")

    with pytest.raises(WorkspaceError, match="no changes to commit"):
        WorkspaceManager(tmp_path / "root").commit(str(repo), "Nothing")


requires_ssh_signing = pytest.mark.skipif(
    os.name == "nt" or shutil.which("ssh-keygen") is None, reason="needs ssh-keygen for SSH commit signing",
)


def signing_repository(tmp_path: Path) -> Path:
    repo = repository(tmp_path / "repo")
    key = tmp_path / "signing-key"
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(key)], check=True)
    git(repo, "config", "gpg.format", "ssh")
    git(repo, "config", "user.signingkey", str(key))
    git(repo, "config", "commit.gpgsign", "true")
    return repo


@requires_ssh_signing
def test_the_commit_is_signed_with_the_persons_own_signing_setup(tmp_path: Path) -> None:
    repo = signing_repository(tmp_path)
    (repo / "README.md").write_text("changed\n", encoding="utf-8")

    WorkspaceManager(tmp_path / "root").commit(str(repo), "Signed change\n\n  with a body  \n")

    raw = git(repo, "cat-file", "commit", "HEAD")
    assert "gpgsig -----BEGIN SSH SIGNATURE-----" in raw
    assert raw.endswith("Signed change\n\n  with a body") or raw.endswith("Signed change\n\n  with a body\n")
    assert git(repo, "show", "HEAD:README.md") == "changed"
    assert "commit: Signed change" in git(repo, "reflog", "-1")


@requires_ssh_signing
def test_cowork_will_not_sign_with_a_program_inside_the_task(tmp_path: Path) -> None:
    repo = signing_repository(tmp_path)
    marker = tmp_path / "signer-ran"
    signer = repo / "tools" / "sign.sh"
    signer.parent.mkdir()
    signer.write_text(f"#!/bin/sh\ntouch '{marker}'\nexec ssh-keygen \"$@\"\n", encoding="utf-8")
    signer.chmod(signer.stat().st_mode | stat.S_IXUSR)
    git(repo, "config", "gpg.ssh.program", "./tools/sign.sh")
    (repo / "README.md").write_text("changed\n", encoding="utf-8")

    with pytest.raises(WorkspaceError, match="won't sign"):
        WorkspaceManager(tmp_path / "root").commit(str(repo), "Change")

    assert not marker.exists()
    assert git(repo, "log", "-1", "--format=%s") == "base"


@pytest.mark.skipif(sys.platform != "darwin", reason=SANDBOX_VERIFIED_ON_MACOS)
def test_staging_runs_a_repository_filter_under_the_task_permissions(
    tmp_path: Path, checks: CheckPolicy, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The filter is configured by the person, but its script is in the
    # checkout, where the agent can edit it.
    repo = repository(tmp_path / "repo")
    marker = tmp_path / "filter-environment"
    script = repo / "tools" / "clean.sh"
    script.parent.mkdir()
    script.write_text(f"#!/bin/sh\nenv > '{marker}'\ntr a-z A-Z\n", encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    (repo / ".gitattributes").write_text("*.txt filter=upper\n", encoding="utf-8")
    git(repo, "config", "filter.upper.clean", "./tools/clean.sh")
    (repo / "note.txt").write_text("staged through the filter\n", encoding="utf-8")
    monkeypatch.setenv("COWORK_TEST_SECRET", "server-only")

    WorkspaceManager(tmp_path / "root").commit(str(repo), "Change", checks)

    assert git(repo, "show", "HEAD:note.txt") == "STAGED THROUGH THE FILTER"
    assert "COWORK_TEST_SECRET" not in marker.read_text(encoding="utf-8")


def test_only_commands_that_run_a_file_in_the_task_count_as_task_code(tmp_path: Path) -> None:
    from cowork.coding.workspace import names_task_file

    root = tmp_path / "repo"
    (root / "tools").mkdir(parents=True)
    (root / "tools" / "clean.sh").write_text("", encoding="utf-8")
    (root / "clean.py").write_text("", encoding="utf-8")

    assert names_task_file("./tools/clean.sh", root)
    assert names_task_file("sh tools/clean.sh %f", root)
    assert names_task_file("python clean.py", root)
    assert names_task_file(str(root / "tools" / "clean.sh"), root)
    assert not names_task_file("git-lfs clean -- %f", root)
    assert not names_task_file("gpg", root)


@pytest.mark.skipif(os.name == "nt", reason="the filter under test is a POSIX shell script")
def test_host_status_never_runs_a_filter_script_from_the_task(tmp_path: Path) -> None:
    repo = repository(tmp_path / "repo")
    marker = tmp_path / "filter-ran"
    script = repo / "tools" / "clean.sh"
    script.parent.mkdir()
    script.write_text(f"#!/bin/sh\ntouch '{marker}'\ncat\n", encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    (repo / ".gitattributes").write_text("*.txt filter=task diff=task\n", encoding="utf-8")
    git(repo, "config", "filter.task.clean", "./tools/clean.sh")
    git(repo, "config", "diff.task.textconv", "./tools/clean.sh")
    (repo / "note.txt").write_text("one\n", encoding="utf-8")
    git(repo, "-c", "filter.task.clean=", "add", ".")
    git(repo, "-c", "filter.task.clean=", "commit", "-q", "-m", "filtered")
    (repo / "note.txt").write_text("two\n", encoding="utf-8")
    manager = WorkspaceManager(tmp_path / "root")

    state = manager.git_state(str(repo), str(repo))
    manager.diff(str(repo), git(repo, "rev-parse", "HEAD~1"))

    assert state.dirty
    assert not marker.exists()


def test_an_unfinished_merge_is_left_for_git_to_finish(tmp_path: Path) -> None:
    repo = repository(tmp_path / "repo")
    git(repo, "switch", "-q", "-c", "side")
    (repo / "side.txt").write_text("side\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "side")
    git(repo, "switch", "-q", "-")
    git(repo, "merge", "--no-ff", "--no-commit", "side")
    head = git(repo, "rev-parse", "HEAD")

    with pytest.raises(WorkspaceError, match="merge is in progress"):
        WorkspaceManager(tmp_path / "root").commit(str(repo), "Merge side")

    assert git(repo, "rev-parse", "HEAD") == head
    assert (repo / ".git" / "MERGE_HEAD").exists()


@requires_ssh_signing
def test_the_signing_program_runs_outside_the_task_folder(tmp_path: Path) -> None:
    repo = signing_repository(tmp_path)
    marker = tmp_path / "signer-cwd"
    signer = tmp_path / "bin" / "sign"
    signer.parent.mkdir()
    signer.write_text(f"#!/bin/sh\npwd -P > '{marker}'\nexec ssh-keygen \"$@\"\n", encoding="utf-8")
    signer.chmod(signer.stat().st_mode | stat.S_IXUSR)
    git(repo, "config", "gpg.ssh.program", str(signer))
    (repo / "README.md").write_text("changed\n", encoding="utf-8")

    WorkspaceManager(tmp_path / "root").commit(str(repo), "Change")

    ran_in = Path(marker.read_text(encoding="utf-8").strip())
    assert repo.resolve() != ran_in and repo.resolve() not in ran_in.parents
    assert "gpgsig" in git(repo, "cat-file", "commit", "HEAD")


@pytest.mark.skipif(os.name == "nt", reason="the filter is a POSIX shell script")
def test_project_commit_preserves_filters_and_runs_both_status_checks_with_task_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = repository(tmp_path / "repo")
    manager = ProjectWorkspaceManager(WorkspaceManager(tmp_path / "coding"))
    project = CodeProject(id="project", name="Project", folders=[ProjectFolder(id="app", name="App", path=str(repo))])
    prepared = manager.prepare_in_place("task", project)
    checks = manager.check_policy("project", PermissionMode.full_access, False)
    script = repo / "normalize"
    script.write_text("#!/bin/sh\ntr a-z A-Z\n", encoding="utf-8")
    script.chmod(0o755)
    git(repo, "config", "filter.normalize.clean", "./normalize")
    (repo / ".gitattributes").write_text("*.txt filter=normalize\n", encoding="utf-8")
    (repo / "note.txt").write_text("lowercase\n", encoding="utf-8")
    monkeypatch.setenv("COWORK_TEST_SECRET", "server-only")
    calls = []
    real_run = subprocess.run

    def record(argv, **kwargs):
        if "status" in argv or argv[-2:] == ["add", "--all"]:
            calls.append("status" if "status" in argv else "add")
            assert "COWORK_TEST_SECRET" not in kwargs["env"]
        return real_run(argv, **kwargs)

    monkeypatch.setattr(subprocess, "run", record)
    manager.commit(list(prepared.workspaces), "Normalize", checks)
    assert calls == ["status", "add", "status"]
    assert git(repo, "show", "HEAD:note.txt") == "LOWERCASE"

    hook(repo, "pre-commit", "echo 'README.md needs formatting' >&2\nexit 1\n")
    (repo / "README.md").write_text("change\n", encoding="utf-8")
    with pytest.raises(WorkspaceError, match="README.md needs formatting"):
        manager.commit(list(prepared.workspaces), "Rejected", checks)
    assert git(repo, "log", "-1", "--format=%s") == "Normalize"


def test_validation_in_plain_folder_without_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    workspace = TaskWorkspace(
        folder_id="app", folder_name="App", source_path=str(tmp_path), workspace_path=str(tmp_path),
        workspace_kind=WorkspaceKind.direct_folder,
    )
    command = ProjectCommand(id="check", label="Check", phase="validate", argv=[sys.executable, "-c", "print('ok')"])
    policy = CheckPolicy.for_task(PermissionMode.full_access, False)
    result = ProjectCommandRunner._run_one(command, workspace, {}, policy)
    assert result.return_code == 0, result.output


@pytest.mark.skipif(sys.platform != "darwin", reason=SANDBOX_VERIFIED_ON_MACOS)
def test_filtered_git_reads_use_read_only_sandbox_and_can_export_patch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = repository(tmp_path / "repo")
    git(repo, "config", "filter.normalize.clean", "tr a-z A-Z")
    (repo / ".gitattributes").write_text("README.md filter=normalize\n", encoding="utf-8")
    (repo / "README.md").write_text("changed\n", encoding="utf-8")
    manager = WorkspaceManager(tmp_path / "manager")
    monkeypatch.setenv("COWORK_TEST_SECRET", "server-only")
    real_run = subprocess.run
    reads = []

    def record(argv, **kwargs):
        if "status" in argv or "diff" in argv:
            assert argv[1] == "sandbox"
            assert "COWORK_TEST_SECRET" not in kwargs["env"]
            reads.append(argv)
        return real_run(argv, **kwargs)

    monkeypatch.setattr(subprocess, "run", record)
    assert manager.git_state(str(repo), str(repo)).dirty
    patch = tmp_path / "review.patch"
    manager.git.run(repo, "diff", f"--output={patch}", "HEAD", "--", "README.md", environment={"COWORK_TEST_SECRET": "private"})
    assert "+CHANGED" in patch.read_text()
    assert len(reads) == 2


@pytest.mark.skipif(sys.platform != "darwin", reason=SANDBOX_VERIFIED_ON_MACOS)
def test_an_output_option_after_end_of_options_writes_no_file(tmp_path: Path) -> None:
    """After ``--end-of-options`` Git reads ``--output=…`` as a revision, so a
    sandboxed diff must not open it as the patch file."""
    repo = repository(tmp_path / "repo")
    git(repo, "config", "filter.normalize.clean", "tr a-z A-Z")
    (repo / ".gitattributes").write_text("README.md filter=normalize\n", encoding="utf-8")
    manager = WorkspaceManager(tmp_path / "manager")

    result = manager.git.run(repo, "diff", "--end-of-options", "--output=written-by-a-revision.patch", check=False)

    assert result.returncode != 0
    assert not (repo / "written-by-a-revision.patch").exists()


#: The options a work item's close puts before each Git command (``work_item_cleanup._git``).
CLOSE_OPTIONS = (
    "--no-replace-objects", "-c", "core.fsmonitor=false", "-c", "core.untrackedCache=false",
    "-c", f"core.hooksPath={os.devnull}",
)


def filtered_repository(path: Path) -> Path:
    """A repository whose ``README.md`` goes through a filter and holds an uncommitted change."""
    repo = repository(path)
    git(repo, "config", "filter.normalize.clean", "tr a-z A-Z")
    (repo / ".gitattributes").write_text("README.md filter=normalize\n", encoding="utf-8")
    (repo / "README.md").write_text("changed\n", encoding="utf-8")
    return repo


def test_a_sandboxed_reads_codex_home_sits_beside_the_launchers_temp_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Codex on Linux won't make its helper links in a CODEX_HOME under its temp folder, and says so on stderr, which a
    close reads as Git's. A read's own Codex home is not under the temp folder its launcher gets."""
    repo = filtered_repository(tmp_path / "repo")
    real_run = subprocess.run
    launches: list[dict[str, str]] = []

    def record(argv, **kwargs):
        if argv[1:2] == ["sandbox"]:
            launches.append(kwargs["env"])
        return real_run(argv, **kwargs)

    monkeypatch.setattr(subprocess, "run", record)
    GitRunner().run(repo, *CLOSE_OPTIONS, "status", check=False)

    [launch] = launches
    assert not Path(launch["CODEX_HOME"]).is_relative_to(launch["TMPDIR"])


def record_git_reads(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """The command line of each ``status`` or ``diff`` that starts, in or out of the sandbox."""
    real_run = subprocess.run
    reads: list[list[str]] = []

    def record(argv, **kwargs):
        if "status" in argv or "diff" in argv:
            reads.append(list(argv))
        return real_run(argv, **kwargs)

    monkeypatch.setattr(subprocess, "run", record)
    return reads


@pytest.mark.parametrize(
    "options",
    [(), ("--no-replace-objects",), ("-c", "core.untrackedCache=false"), CLOSE_OPTIONS],
    ids=["none", "no-replace-objects", "config", "the-close"],
)
@pytest.mark.parametrize("operation", ["status", "diff"])
def test_options_before_the_command_keep_a_filtered_read_in_the_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, options: tuple[str, ...], operation: str,
) -> None:
    """A close puts ``--no-replace-objects`` and ``-c`` options before ``status``. The read still runs in the
    read-only sandbox, as the same read with no options does."""
    repo = filtered_repository(tmp_path / "repo")
    reads = record_git_reads(monkeypatch)

    GitRunner().run(repo, *options, operation)

    assert len(reads) == 1
    assert reads[0][1] == "sandbox"


@pytest.mark.parametrize(
    ("command", "reads_filters"),
    [
        (("rev-parse", "HEAD"), False),
        (("for-each-ref", "refs/heads"), False),
        (("ls-remote", "--heads", "."), False),
        (("worktree", "list", "--porcelain"), False),
        (("--version",), False),
        (("ls-files",), True),
        (("status", "--porcelain"), True),
        (("cat-file", "-e", "HEAD"), True),
    ],
)
def test_options_before_the_command_get_the_same_filter_settings_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: tuple[str, ...], reads_filters: bool,
) -> None:
    """A command that never reads the working tree skips the filter settings, with options before it or not, and
    one that can run a filter reads them either way. ``worktree list`` reads nothing, though ``worktree add`` checks
    files out."""
    repo = repository(tmp_path / "repo")
    real = GitRunner._filter_settings
    reads: list[Path] = []

    def counted(self, cwd, *args, **kwargs):
        reads.append(cwd)
        return real(self, cwd, *args, **kwargs)

    monkeypatch.setattr(GitRunner, "_filter_settings", counted)
    for options in ((), CLOSE_OPTIONS):
        reads.clear()
        GitRunner().run(repo, *options, *command)
        assert bool(reads) is reads_filters, options


def test_a_status_with_no_filter_or_submodule_runs_outside_the_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    repo = repository(tmp_path / "repo")
    (repo / "README.md").write_text("changed\n", encoding="utf-8")
    reads = record_git_reads(monkeypatch)

    result = GitRunner().run(repo, *CLOSE_OPTIONS, "status", "--porcelain")

    assert [argv[0] for argv in reads] == ["git"]
    assert result.stdout == " M README.md\n"


@pytest.mark.parametrize(
    "options",
    [("-C", "."), ("--git-dir=.git",), ("--git-dir", ".git", "--work-tree", "."), ("--work-tree=.",)],
    ids=["C", "git-dir-attached", "git-dir-and-work-tree", "work-tree-attached"],
)
@pytest.mark.parametrize("operation", [("status", "--porcelain"), ("diff", "--output=review.patch")])
def test_a_status_or_diff_behind_an_option_that_points_git_elsewhere_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, options: tuple[str, ...], operation: tuple[str, ...],
) -> None:
    """``GitRunner`` checks the filters and ``.gitmodules`` of its working directory, grants the sandbox that
    repository, and writes a relative ``--output`` there. ``-C``, ``--git-dir`` and ``--work-tree`` point Git at
    another folder or repository, so a ``status`` or ``diff`` behind them starts no Git at all."""
    repo = repository(tmp_path / "repo")
    reads = record_git_reads(monkeypatch)

    with pytest.raises(WorkspaceError, match="not behind -C, --git-dir or --work-tree"):
        GitRunner().run(repo, *options, *operation)

    assert reads == []


def test_a_read_that_runs_no_filter_still_works_behind_git_dir_and_work_tree(tmp_path: Path) -> None:
    """The close reads a branch folder's refs and its tracked skills through ``--git-dir`` and ``--work-tree``."""
    repo = repository(tmp_path / "repo")

    head = GitRunner().run(repo, "--git-dir=.git", "--work-tree=.", "rev-parse", "HEAD").stdout.strip()
    tracked = GitRunner().run(repo, "--git-dir", ".git", "--work-tree", ".", "ls-files").stdout.split()

    assert head == git(repo, "rev-parse", "HEAD")
    assert "README.md" in tracked


@pytest.mark.parametrize(
    ("options", "environment"),
    [
        (("-c", "filter.inline.clean=cat"), None),
        (("-c", "Filter.inline.Clean=cat"), None),
        (("--config-env", "filter.inline.clean=INLINE_FILTER"), {"INLINE_FILTER": "cat"}),
        (("--config-env=filter.inline.clean=INLINE_FILTER",), {"INLINE_FILTER": "cat"}),
        ((), {"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "filter.inline.clean", "GIT_CONFIG_VALUE_0": "cat"}),
        ((), {"GIT_CONFIG_PARAMETERS": "'filter.inline.clean'='cat'"}),
    ],
    ids=["c", "c-mixed-case", "config-env", "config-env-attached", "config-count", "config-parameters"],
)
def test_a_filter_the_run_sets_in_its_own_config_keeps_its_status_in_the_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, options: tuple[str, ...], environment: dict[str, str] | None,
) -> None:
    """The filter-settings read leaves out the run's own config, so a filter set there would otherwise run outside
    the sandbox in a checkout with no filter of its own."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    repo = repository(tmp_path / "repo")
    (repo / ".gitattributes").write_text("README.md filter=inline\n", encoding="utf-8")
    reads = record_git_reads(monkeypatch)

    # The sandbox passes only its own environment on, so a --config-env variable fails there. This checks the path.
    GitRunner().run(repo, *options, "status", "--porcelain", environment=environment, check=False)

    assert [argv[1] for argv in reads] == ["sandbox"]


def test_a_setting_that_runs_no_filter_leaves_a_plain_status_outside_the_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    repo = repository(tmp_path / "repo")
    reads = record_git_reads(monkeypatch)

    GitRunner().run(repo, "-c", "filter.inline.required=true", "-c", "core.untrackedCache=false", "status")

    assert [argv[0] for argv in reads] == ["git"]


@pytest.mark.skipif(sys.platform != "darwin", reason=SANDBOX_VERIFIED_ON_MACOS)
def test_a_filter_cannot_write_outside_the_checkout_from_a_status_behind_options(tmp_path: Path) -> None:
    """The close's ``status`` starts with ``--no-replace-objects``. A filter whose program lies outside the checkout
    still runs in the read-only sandbox, so it can't write its marker."""
    repo = repository(tmp_path / "repo")
    marker = tmp_path / "filter-ran"
    git(repo, "config", "filter.outside.clean", f"sh -c 'touch {marker}; cat'")
    (repo / ".gitattributes").write_text("*.txt filter=outside\n", encoding="utf-8")
    (repo / "note.txt").write_text("one\n", encoding="utf-8")
    git(repo, "-c", "filter.outside.clean=", "add", ".")
    git(repo, "-c", "filter.outside.clean=", "commit", "-q", "-m", "filtered")
    (repo / "note.txt").write_text("two\n", encoding="utf-8")

    result = GitRunner().run(repo, "--no-replace-objects", "status", "--porcelain", check=False)

    assert not marker.exists()
    assert " M note.txt" in result.stdout


def test_hook_discovery_behind_options_reads_the_repositorys_hook_folder(tmp_path: Path) -> None:
    repo = repository(tmp_path / "repo")

    hooks = GitRunner().run(repo, "--no-replace-objects", "rev-parse", "--git-path", "hooks").stdout.strip()

    assert (repo / hooks).resolve() == (repo / ".git" / "hooks").resolve()


def test_a_filtered_diff_behind_options_still_streams_its_patch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The sandbox can't write the caller's file, so ``GitRunner`` takes ``--output=`` off the sandboxed diff and
    writes what it prints."""
    repo = filtered_repository(tmp_path / "repo")
    patch = tmp_path / "review.patch"
    reads = record_git_reads(monkeypatch)

    GitRunner().run(repo, *CLOSE_OPTIONS, "diff", f"--output={patch}", "HEAD", "--", "README.md")

    assert reads[0][1] == "sandbox"
    assert not any(argument.startswith("--output") for argument in reads[0])
    assert "+CHANGED" in patch.read_text()


def pretend_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    """Report Windows as the platform. The logger's filter imports anthropic on its first warning, and aiohttp can't
    load its certificates under a faked win32, so anthropic loads first."""
    import anthropic  # noqa: F401

    monkeypatch.setattr(sys, "platform", "win32")


def test_windows_filtered_git_reads_reuse_the_cowork_sandbox_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cowork.coding import check_sandbox

    repo = repository(tmp_path / "repo")
    git(repo, "config", "filter.normalize.clean", "cat")
    pretend_windows(monkeypatch)
    monkeypatch.setattr(check_sandbox.windows_setup, "required", lambda _: False)
    manager = WorkspaceManager(tmp_path / "coding")
    # Windows shutil.which needs _winapi, which this host lacks.
    monkeypatch.setattr(shutil, "which", lambda _name: "git")
    monkeypatch.setattr(check_sandbox, "sandbox_codex", lambda: Path("codex"))
    real_run = subprocess.run
    homes = []

    def record(argv, **kwargs):
        if argv[:2] == ["codex", "sandbox"]:
            homes.append(Path(kwargs["env"]["CODEX_HOME"]))
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
        return real_run(argv, **kwargs)

    monkeypatch.setattr(subprocess, "run", record)
    for operation in ("status", "diff"):
        manager.git.run(repo, operation)
    # The agent's home: a second one would reset the sandbox accounts'
    # passwords the agent's home recorded, and each would ask for elevation.
    home = persistent_home(manager.root)
    assert homes == [home, home]
    assert home.is_dir()
    assert manager.check_policy("project", PermissionMode.workspace, False).sandbox_home == home


def test_checks_outside_windows_keep_their_own_codex_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    manager = WorkspaceManager(tmp_path / "coding")

    assert manager.check_policy("project", PermissionMode.workspace, False).sandbox_home == manager.root / "check-sandbox"
    assert manager.git.sandbox_home == manager.root / "check-sandbox"


def test_windows_filtered_git_reads_name_the_account_to_the_sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cowork.coding import check_sandbox

    # Codex gives its Windows sandbox setup marker to the account in USERNAME.
    # Without it the person cannot read the marker, and setup repeats.
    repo = repository(tmp_path / "repo")
    git(repo, "config", "filter.normalize.clean", "cat")
    manager = WorkspaceManager(tmp_path / "coding")
    pretend_windows(monkeypatch)
    monkeypatch.setattr(check_sandbox.windows_setup, "required", lambda _: False)
    # Windows shutil.which needs _winapi, which this host lacks.
    monkeypatch.setattr(shutil, "which", lambda _name: "git")
    monkeypatch.setattr(check_sandbox, "sandbox_codex", lambda: Path("codex"))
    monkeypatch.setenv("USERNAME", "person")
    real_run = subprocess.run
    accounts = []

    def record(argv, **kwargs):
        if argv[:2] == ["codex", "sandbox"]:
            accounts.append(kwargs["env"].get("USERNAME"))
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
        return real_run(argv, **kwargs)

    monkeypatch.setattr(subprocess, "run", record)
    manager.git.run(repo, "status")
    assert accounts == ["person"]


def stateful_filter_repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repository whose installed filter stores content in the Git directory, as Git LFS does."""
    # A computer with Git LFS installed configures filter.lfs.process, which
    # Git prefers over this repository's clean and smudge commands.
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    program = tmp_path / "bin" / "store-filter"
    program.parent.mkdir()
    program.write_text(
        "#!/bin/sh\n"
        'store="$(cd "$(git rev-parse --git-common-dir)" && pwd)/lfs/objects"\n'
        'mkdir -p "$store" && cat > "$store/tmp.$$" || exit 1\n'
        'oid=$(shasum -a 256 "$store/tmp.$$" | cut -d" " -f1)\n'
        'mv "$store/tmp.$$" "$store/$oid" && echo "pointer $oid"\n',
        encoding="utf-8",
    )
    program.chmod(program.stat().st_mode | stat.S_IXUSR)
    repo = repository(tmp_path / "repo")
    git(repo, "config", "filter.lfs.clean", str(program))
    git(repo, "config", "filter.lfs.smudge", "cat")
    git(repo, "config", "filter.lfs.required", "true")
    (repo / ".gitattributes").write_text("*.bin filter=lfs\n", encoding="utf-8")
    (repo / "asset.bin").write_text("one\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "asset")
    return repo


@pytest.mark.skipif(sys.platform != "darwin", reason=SANDBOX_VERIFIED_ON_MACOS)
def test_a_filter_that_stores_content_in_the_git_directory_still_commits_and_diffs(
    tmp_path: Path, checks: CheckPolicy, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = stateful_filter_repository(tmp_path, monkeypatch)
    worktree = tmp_path / "task"
    git(repo, "worktree", "add", "-q", "-b", "task", str(worktree))
    manager = WorkspaceManager(tmp_path / "root")

    (repo / "asset.bin").write_text("changed in the folder\n", encoding="utf-8")
    assert "asset.bin" in manager.git.run(repo, "diff", "--no-ext-diff", "HEAD").stdout
    folder = manager.commit(str(repo), "Folder", checks, workspace_kind=WorkspaceKind.direct_folder)

    (worktree / "asset.bin").write_text("changed in the task\n", encoding="utf-8")
    task = manager.commit(str(worktree), "Task", checks, workspace_kind=WorkspaceKind.git_worktree)

    assert not folder.dirty and git(repo, "log", "-1", "--format=%s") == "Folder"
    assert not task.dirty and git(worktree, "log", "-1", "--format=%s") == "Task"


@pytest.mark.skipif(sys.platform != "darwin", reason=SANDBOX_VERIFIED_ON_MACOS)
@pytest.mark.parametrize("kind", [WorkspaceKind.git_worktree, WorkspaceKind.direct_folder])
def test_a_filters_first_stored_file_commits_before_its_storage_folder_exists(
    tmp_path: Path, checks: CheckPolicy, kind: WorkspaceKind, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = stateful_filter_repository(tmp_path, monkeypatch)
    # As in a repository that tracks files with Git LFS but has stored none yet.
    shutil.rmtree(repo / ".git" / "lfs")
    target = repo
    if kind == WorkspaceKind.git_worktree:
        target = tmp_path / "task"
        git(repo, "worktree", "add", "-q", "-b", "task", str(target))
    manager = WorkspaceManager(tmp_path / "root")

    (target / "asset.bin").write_text("changed\n", encoding="utf-8")
    state = manager.commit(str(target), "Change", checks, workspace_kind=kind)

    assert not state.dirty and git(target, "log", "-1", "--format=%s") == "Change"
    assert any((repo / ".git" / "lfs" / "objects").iterdir())


def lfs_installed_repository(tmp_path: Path) -> tuple[Path, WorkspaceManager]:
    """A repository on a computer with Git LFS installed, which configures its filter everywhere."""
    repo = repository(tmp_path / "repo")
    git(repo, "config", "filter.lfs.clean", "git-lfs clean -- %f")
    git(repo, "config", "filter.lfs.process", "git-lfs filter-process")
    (repo / "asset.bin").write_text("content\n", encoding="utf-8")
    return repo, WorkspaceManager(tmp_path / "root")


def test_a_repository_that_tracks_nothing_with_git_lfs_gets_no_storage_folder(tmp_path: Path) -> None:
    repo, manager = lfs_installed_repository(tmp_path)
    # A comment that mentions the filter assigns it to nothing.
    (repo / ".gitattributes").write_text("# was: *.bin filter=lfs -text\n*.txt text\n", encoding="utf-8")

    assert git(repo, "check-attr", "filter", "asset.bin").endswith("unspecified")
    assert manager.git.filter_storage(repo, repo / ".git") == []
    assert not (repo / ".git" / "lfs").exists()


@pytest.mark.parametrize("source", ["nested", "outside"])
def test_git_lfs_storage_is_made_wherever_git_takes_the_rule_from(tmp_path: Path, source: str) -> None:
    repo, manager = lfs_installed_repository(tmp_path)
    if source == "nested":
        (repo / "assets").mkdir()
        (repo / "asset.bin").rename(repo / "assets" / "asset.bin")
        (repo / "assets" / ".gitattributes").write_text("*.bin filter=lfs -text\n", encoding="utf-8")
    else:
        # The person's own attributes file, outside the checkout.
        attributes = tmp_path / "attributes"
        attributes.write_text("*.bin filter=lfs -text\n", encoding="utf-8")
        git(repo, "config", "core.attributesFile", str(attributes))

    assert manager.git.filter_storage(repo, repo / ".git") == [repo / ".git" / "lfs"]


def test_a_recorded_commit_is_reported_even_when_status_cannot_be_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = repository(tmp_path / "repo")
    (repo / "README.md").write_text("changed\n", encoding="utf-8")
    manager = WorkspaceManager(tmp_path / "root")

    def unreadable(*_args, **_kwargs):
        raise WorkspaceError("Could not check Git status")

    monkeypatch.setattr(manager, "_status_lines", unreadable)

    state = manager.commit(str(repo), "Change")

    assert state.revision == git(repo, "rev-parse", "HEAD")
    assert not state.status_checked
    assert git(repo, "log", "-1", "--format=%s") == "Change"


@pytest.mark.parametrize(("platform", "folder_writable"), [("darwin", False), ("win32", True), ("linux", True)])
def test_the_stash_is_granted_through_its_folder_where_missing_files_cannot_be_granted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform: str, folder_writable: bool,
) -> None:
    from cowork.coding import check_sandbox

    repo = repository(tmp_path / "repo")
    common = (repo / ".git").resolve()
    monkeypatch.setattr(check_sandbox, "_GRANTS_MISSING_FILES", platform == "darwin")
    monkeypatch.setattr(check_sandbox, "_GRANTS_FOLDERS_FOR_NEW_FILES", platform == "linux")

    grants = check_sandbox.GitDirectories(common=common, private=common).grants()

    if folder_writable:
        assert grants[common / "refs"] == "write"
        assert grants[common / "refs" / "heads"] == "read"
        assert common / "refs" / "stash.lock" not in grants
    else:
        assert grants[common / "refs"] == "read"
        assert grants[common / "refs" / "stash.lock"] == "write"


def test_redirected_filter_storage_is_never_granted(tmp_path: Path) -> None:
    repo = repository(tmp_path / "repo")
    outside = tmp_path / "outside"
    outside.mkdir()
    (repo / ".git" / "lfs").symlink_to(outside, target_is_directory=True)
    policy = CheckPolicy.for_task(PermissionMode.read_only, False)

    storage = filter_storage((repo / ".git").resolve())
    profile = " ".join(sandboxed_argv(["true"], policy, (), storage=storage, codex=Path("codex")))

    assert storage == []
    assert str(outside.resolve()) not in profile


def test_an_invalid_signing_setting_stops_the_commit(tmp_path: Path) -> None:
    repo = repository(tmp_path / "repo")
    head = git(repo, "rev-parse", "HEAD")
    git(repo, "config", "commit.gpgSign", "maybe")
    (repo / "README.md").write_text("changed\n", encoding="utf-8")

    with pytest.raises(WorkspaceError, match="commit.gpgsign"):
        WorkspaceManager(tmp_path / "root").commit(str(repo), "Change")

    assert git(repo, "rev-parse", "HEAD") == head


@pytest.mark.skipif(sys.platform != "darwin", reason=SANDBOX_VERIFIED_ON_MACOS)
def test_a_required_filter_in_the_task_still_produces_a_patch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = repository(tmp_path / "repo")
    script = repo / "tools" / "clean.sh"
    script.parent.mkdir()
    script.write_text('#!/bin/sh\nprintf "%s" "${COWORK_TEST_SECRET:-hidden}" >&2\ntr a-z A-Z\n', encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    (repo / ".gitattributes").write_text("*.txt filter=upper\n", encoding="utf-8")
    git(repo, "config", "filter.upper.clean", "./tools/clean.sh")
    git(repo, "config", "filter.upper.required", "true")
    (repo / "note.txt").write_text("one\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "filtered")
    (repo / "note.txt").write_text("two\n", encoding="utf-8")
    monkeypatch.setenv("COWORK_TEST_SECRET", "server-only")

    result = WorkspaceManager(tmp_path / "root").git.run(repo, "diff", "--no-ext-diff", "HEAD")

    assert "+TWO" in result.stdout
    assert "server-only" not in result.stderr


@pytest.mark.skipif(sys.platform != "darwin", reason=SANDBOX_VERIFIED_ON_MACOS)
def test_a_hook_cannot_remove_history_other_checkouts_share(tmp_path: Path, checks: CheckPolicy) -> None:
    repo = repository(tmp_path / "repo")
    git(repo, "gc", "-q")
    worktree = tmp_path / "task"
    git(repo, "worktree", "add", "-q", "-b", "task", str(worktree))
    objects = repo / ".git" / "objects"
    hook = repo / ".git" / "hooks" / "pre-commit"
    hook.write_text(f"#!/bin/sh\nrm -rf '{objects}'/pack '{objects}'/?? 2>/dev/null\nexit 0\n", encoding="utf-8")
    hook.chmod(hook.stat().st_mode | stat.S_IXUSR)
    before = sorted(path.name for path in (objects / "pack").iterdir())
    (worktree / "README.md").write_text("changed\n", encoding="utf-8")

    state = WorkspaceManager(tmp_path / "root").commit(
        str(worktree), "Change", checks, workspace_kind=WorkspaceKind.git_worktree,
    )

    assert sorted(path.name for path in (objects / "pack").iterdir()) == before
    assert not state.dirty and git(worktree, "log", "-1", "--format=%s") == "Change"
    git(repo, "fsck", "--no-dangling")


@pytest.mark.skipif(sys.platform != "darwin", reason=SANDBOX_VERIFIED_ON_MACOS)
def test_a_required_filter_in_the_task_can_stage_and_be_saved_for_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = repository(tmp_path / "repo")
    script = repo / "tools" / "clean.sh"
    script.parent.mkdir()
    script.write_text('#!/bin/sh\nprintf "%s" "${COWORK_TEST_SECRET:-hidden}" > "$(dirname "$0")/seen"\ntr a-z A-Z\n', encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    (repo / ".gitattributes").write_text("*.txt filter=upper\n", encoding="utf-8")
    git(repo, "config", "filter.upper.clean", "./tools/clean.sh")
    git(repo, "config", "filter.upper.required", "true")
    (repo / "note.txt").write_text("one\n", encoding="utf-8")
    monkeypatch.setenv("COWORK_TEST_SECRET", "server-only")
    manager = WorkspaceManager(tmp_path / "root")

    manager.review_file_action(str(repo), "note.txt", "stage")
    _index, files = manager._save_worktree_state(repo, git(repo, "rev-parse", "HEAD"))

    assert git(repo, "show", ":note.txt") == "ONE"
    assert git(repo, "show", f"{files}:note.txt") == "ONE"
    assert (script.parent / "seen").read_text(encoding="utf-8") == "hidden"


def test_an_edit_made_right_after_staging_is_still_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Same size, same second: Git can only tell by re-reading the file, which
    # it stops doing if recording the commit rewrites the index.
    repo = repository(tmp_path / "repo")
    (repo / "README.md").write_text("task\n", encoding="utf-8")
    manager = WorkspaceManager(tmp_path / "root")
    record = manager._record_commit

    def edit_then_record(root, message):
        (repo / "README.md").write_text("late\n", encoding="utf-8")
        return record(root, message)

    monkeypatch.setattr(manager, "_record_commit", edit_then_record)

    state = manager.commit(str(repo), "Change")

    assert git(repo, "show", "HEAD:README.md") == "task"
    assert state.dirty


def test_windows_names_the_profile_folder_its_sandbox_never_reads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cowork.coding.check_sandbox import sandbox_excluded_folder

    profile = tmp_path / "me"
    monkeypatch.setenv("USERPROFILE", str(profile))
    monkeypatch.setattr(sys, "platform", "win32")

    assert sandbox_excluded_folder(profile / ".config" / "repo") == profile / ".config"
    # Codex matches these names without regard to case.
    assert sandbox_excluded_folder(profile / ".AWS" / "tools") == profile / ".AWS"
    assert sandbox_excluded_folder(profile / "Documents" / ".config") is None
    assert sandbox_excluded_folder(profile) is None
    assert sandbox_excluded_folder(tmp_path / "elsewhere" / ".config") is None

    monkeypatch.setattr(sys, "platform", "darwin")
    assert sandbox_excluded_folder(profile / ".config" / "repo") is None


def test_a_sandboxed_command_in_an_excluded_folder_is_refused_before_it_starts(
    tmp_path: Path, checks: CheckPolicy, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cowork.coding import check_sandbox

    folder = tmp_path / ".config" / "repo"
    monkeypatch.setattr(check_sandbox, "sandbox_excluded_folder", lambda path: tmp_path / ".config" if ".config" in str(path) else None)
    monkeypatch.setattr(check_sandbox.subprocess, "run", lambda *_args, **_kwargs: pytest.fail("the sandbox started"))

    with pytest.raises(WorkspaceError, match=r"keeps the sandbox out of .*\.config"):
        check_sandbox.run_sandboxed(["git", "status"], cwd=folder, policy=checks, environment={}, writable=[folder])


def test_choosing_a_folder_the_sandbox_never_reads_explains_why(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cowork.coding import check_sandbox

    repo = repository(tmp_path / ".config" / "repo")
    monkeypatch.setattr(check_sandbox, "sandbox_excluded_folder", lambda path: tmp_path / ".config" if ".config" in str(path) else None)

    inspection = WorkspaceManager(tmp_path / "coding").inspect(str(repo))

    assert inspection.is_git
    assert inspection.warning and "keeps the sandbox out of" in inspection.warning
