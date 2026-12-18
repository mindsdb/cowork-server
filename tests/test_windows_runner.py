"""Exercise staging with real Git. Only the Windows runner boundary is simulated."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from cowork.coding import check_sandbox, workspace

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
    monkeypatch.setattr(workspace, "_WINDOWS_READ_RETRY_DELAYS", (0, 0))
    monkeypatch.setattr(shutil, "which", lambda name: git)
    monkeypatch.setattr(sys, "platform", "win32")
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
        assert Path(kwargs["env"]["CODEX_HOME"]) == manager.root / "check-sandbox"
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
        assert calls == [folder.resolve()] * 3
        assert (folder / ".git").is_dir()
        assert manager._head_revision(folder) is None
        fail = False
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
