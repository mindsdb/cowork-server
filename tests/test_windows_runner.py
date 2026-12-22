"""Exercise staging with real Git. Only the Windows runner boundary is simulated."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from cowork.coding import check_sandbox, workspace
from cowork.coding.engines.codex_config import persistent_home

ERROR = "windows sandbox failed: CreateProcessWithLogonW failed: 267"


@pytest.mark.parametrize("filtered", [False, True])
def test_windows_runner_during_initialization(tmp_path, monkeypatch, filtered):
    git = shutil.which("git")
    assert git
    config = tmp_path / "gitconfig"
    config.write_text('[filter "lfs"]\n clean = git-lfs clean -- %f\n' if filtered else "")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setattr(workspace, "_org_mode", lambda: False)
    monkeypatch.setattr(check_sandbox, "_has_sandbox_read_grant", lambda cwd: bool(calls))
    monkeypatch.setattr(shutil, "which", lambda name: git)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(check_sandbox.windows_setup, "required", lambda _: False)
    monkeypatch.setattr(check_sandbox, "sandbox_codex", lambda: Path("codex.exe"))
    manager = workspace.WorkspaceManager(tmp_path / "coding")
    folder = tmp_path / "Downloads" / "code9"
    folder.mkdir(parents=True)
    run = subprocess.run
    calls = []
    fail = True
    transient = []

    def launch(argv, **kwargs):
        if argv[:2] != ["codex.exe", "sandbox"]:
            return run(argv, **kwargs)
        calls.append(Path(kwargs["cwd"]))
        assert Path(kwargs["env"]["CODEX_HOME"]) == persistent_home(manager.root)
        assert 'windows.sandbox="elevated"' in argv
        assert "permissions.checks.network={enabled=false}" in argv
        assert 'permissions.checks.filesystem={":root"="read"}' in argv
        assert argv[argv.index("--") + 1] == git
        assert "status" in argv
        error = transient.pop() if transient else (ERROR if fail else "")
        return subprocess.CompletedProcess(argv, int(bool(error)), stdout="", stderr=error)

    monkeypatch.setattr(subprocess, "run", launch)
    if filtered:
        with pytest.raises(workspace.WorkspaceError, match="Windows sandbox could not start in this folder .*267"):
            manager.initialize_git(str(folder))
        assert calls == [folder.resolve()] * 2
        assert (folder / ".git").is_dir()
        assert manager._head_revision(folder) is None
        fail = False
        calls.clear()
        transient.append(ERROR)
    manager.initialize_git(str(folder))
    assert manager._head_revision(folder)
    linked = tmp_path / "linked"
    manager.git.run(folder, "worktree", "add", "--detach", str(linked), "HEAD")
    assert manager.inspect(str(linked)).is_git
    if filtered:
        assert calls[-1] == linked.resolve()
        for other in ("ShellExecuteExW failed to launch setup helper: 1223", "permission denied", ERROR + "0"):
            before = len(calls)
            transient.append(other)
            with pytest.raises(workspace.WorkspaceError) as caught:
                manager.inspect(str(linked))
            assert str(caught.value) == other
            assert len(calls) == before + 1
        fail = True
        with pytest.raises(workspace.WorkspaceError, match="Windows sandbox could not start in this folder .*267"):
            workspace.WorkspaceManager(manager.root).inspect(str(linked))
    else:
        assert not calls


def test_missing_packaged_runtime_is_not_missing_git(monkeypatch):
    import codex_cli_bin

    def missing():
        raise FileNotFoundError("private installation path")

    monkeypatch.setattr(codex_cli_bin, "bundled_codex_path", missing)
    with pytest.raises(workspace.WorkspaceError, match="sandbox") as error:
        check_sandbox.sandbox_codex()
    assert not isinstance(error.value, workspace.GitUnavailableError)
    assert "private" not in str(error.value)


@pytest.mark.parametrize("permissions", [None, False, True])
def test_no_second_launch_without_a_new_sandbox_grant(monkeypatch, tmp_path, permissions):
    from types import SimpleNamespace

    calls = []
    clock = SimpleNamespace(now=0.0)

    def advance(seconds):
        clock.now += seconds

    monkeypatch.setattr(check_sandbox, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=advance))
    monkeypatch.setattr(check_sandbox, "_has_sandbox_read_grant", lambda cwd: permissions)

    def run(timeout):
        calls.append(timeout)
        return subprocess.CompletedProcess([], 1, stdout="", stderr=ERROR)

    assert check_sandbox.run_windows_read(tmp_path, 1, run).returncode == 1
    assert calls == [1]
    assert clock.now <= 1


@pytest.mark.parametrize("lookup_seconds", [2, 10])
def test_initial_grant_lookup_counts_toward_timeout(monkeypatch, tmp_path, lookup_seconds):
    from types import SimpleNamespace

    clock = SimpleNamespace(now=0.0)
    calls = []

    def lookup(cwd):
        clock.now += lookup_seconds
        return False

    def run(timeout):
        calls.append(timeout)
        return subprocess.CompletedProcess([], 0, stdout="", stderr="")

    monkeypatch.setattr(check_sandbox, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(check_sandbox, "_has_sandbox_read_grant", lookup)

    if lookup_seconds == 10:
        with pytest.raises(subprocess.TimeoutExpired) as error:
            check_sandbox.run_windows_read(tmp_path, 10, run)
        assert error.value.timeout == 10
        assert calls == []
    else:
        assert check_sandbox.run_windows_read(tmp_path, 10, run).returncode == 0
        assert calls == [8]


def test_waits_for_the_sandbox_grant_before_retrying_with_the_remaining_time(monkeypatch, tmp_path):
    from types import SimpleNamespace

    permissions = iter((False, False, True))
    monkeypatch.setattr(check_sandbox, "_has_sandbox_read_grant", lambda cwd: next(permissions))
    clock = SimpleNamespace(now=0.0)

    def advance(seconds):
        clock.now += seconds

    monkeypatch.setattr(check_sandbox, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=advance))
    calls = []

    def run(timeout):
        calls.append(timeout)
        advance(1)
        return subprocess.CompletedProcess([], 1, stdout="", stderr=ERROR)

    assert check_sandbox.run_windows_read(tmp_path, 10, run).returncode == 1
    assert len(calls) == 2
    assert 0 < calls[1] < 9


def test_only_the_sandbox_groups_directory_read_execute_grant_counts(monkeypatch, tmp_path):
    from types import SimpleNamespace

    entries = [
        ((0, 0), 3, "other"),
        ((1, 0), 3, "sandbox"),  # deny
        ((0, 8), 3, "sandbox"),  # children only
        ((0, 0), 1, "sandbox"),  # missing execute
    ]
    acl = SimpleNamespace(GetAceCount=entries.__len__, GetAce=entries.__getitem__)
    security = SimpleNamespace(
        LookupAccountName=lambda machine, name: ("sandbox", "", 4),
        GetFileSecurity=lambda path, flags: SimpleNamespace(GetSecurityDescriptorDacl=lambda: acl),
        ACCESS_ALLOWED_ACE_TYPE=0, INHERIT_ONLY_ACE=8, DACL_SECURITY_INFORMATION=4, error=OSError,
    )
    monkeypatch.setitem(sys.modules, "win32security", security)
    monkeypatch.setitem(sys.modules, "ntsecuritycon", SimpleNamespace(FILE_GENERIC_READ=1, FILE_GENERIC_EXECUTE=2))
    assert check_sandbox._has_sandbox_read_grant(tmp_path) is False
    entries.append(((0, 3), 3, "sandbox"))
    assert check_sandbox._has_sandbox_read_grant(tmp_path) is True


@pytest.mark.parametrize("stderr, code, stdout, expected", [
    ("CreateProcessWithLogonW (os error 267)", 1, "", 2),
    ("warning\nCreateProcessWithLogonW: 267 (directory)", 1, "", 2),
    ("ShellExecuteExW failed: 1223", 1, "", 1),
    ("CreateProcessWithLogonW failed: 1223 for path 267", 1, "", 1),
    ("CreateProcessWithLogonW failed: 2670", 1, "", 1),
    ("CreateProcessWithLogonW\nfile 267", 1, "", 1),
    ("fatal: cannot open 267", 1, "", 1),
    ("", 1, "", 1),
    (ERROR, 128, "", 1),
    (ERROR, 1, "git output", 1),
])
def test_grant_arriving_during_launch(monkeypatch, tmp_path, stderr, code, stdout, expected):
    calls = []
    monkeypatch.setattr(check_sandbox, "_has_sandbox_read_grant", lambda cwd: bool(calls))

    def run(timeout):
        calls.append(timeout)
        return subprocess.CompletedProcess([], code, stdout=stdout, stderr=stderr)

    check_sandbox.run_windows_read(tmp_path, 10, run)
    assert len(calls) == expected


@pytest.mark.parametrize("code, expected", [(1332, False), (5, None)])
def test_distinguishes_missing_group_from_failed_lookup(monkeypatch, tmp_path, code, expected):
    from types import SimpleNamespace

    class LookupFailure(Exception):
        winerror = code

    def lookup(machine, name):
        raise LookupFailure

    monkeypatch.setitem(sys.modules, "win32security", SimpleNamespace(LookupAccountName=lookup, error=LookupFailure))
    monkeypatch.setitem(sys.modules, "ntsecuritycon", SimpleNamespace())
    assert check_sandbox._has_sandbox_read_grant(tmp_path) is expected


def test_an_unknown_grant_is_logged_once(monkeypatch, tmp_path, caplog):
    from types import SimpleNamespace

    machines = []

    def lookup(machine, name):
        machines.append(machine)
        raise OSError("lookup failed")

    monkeypatch.setitem(sys.modules, "win32security", SimpleNamespace(LookupAccountName=lookup, error=RuntimeError))
    monkeypatch.setitem(sys.modules, "ntsecuritycon", SimpleNamespace())
    monkeypatch.setattr(check_sandbox, "_grant_check_warned", False)
    with caplog.at_level("WARNING", logger=check_sandbox.logger.name):
        assert check_sandbox._has_sandbox_read_grant(tmp_path) is None
        assert check_sandbox._has_sandbox_read_grant(tmp_path) is None
    assert machines == [None, None]
    assert [record.message for record in caplog.records].count(
        "Cannot check the Windows sandbox folder grant; Git reads will not retry: lookup failed"
    ) == 1


def test_windows_installs_keep_pywin32():
    # The grant check imports pywin32, which only arrives through mcp's Windows
    # dependency. Without it the retry quietly stops, so fail here instead.
    import re

    lock = (Path(__file__).resolve().parents[1] / "cowork" / "release-requirements.txt").read_text()
    assert re.search(r"^pywin32==\S+ ; sys_platform == 'win32'", lock, re.MULTILINE)
