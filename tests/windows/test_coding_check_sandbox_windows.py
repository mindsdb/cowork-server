"""Code Mode check sandbox cases that need a real Windows runner."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

import pytest

from cowork.coding import check_sandbox
from cowork.coding.check_sandbox import CheckPolicy, check_environment, run_sandboxed
from cowork.coding.contracts import PermissionMode
from cowork.coding.workspace import WorkspaceManager


def repository(path: Path) -> Path:
    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=path, check=True, capture_output=True, text=True)

    path.mkdir(parents=True)
    git("init", "-q")
    git("config", "user.email", "cowork@example.invalid")
    git("config", "user.name", "Cowork Test")
    git("config", "maintenance.auto", "false")
    (path / "README.md").write_text("base\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-q", "-m", "base")
    return path


@pytest.mark.skipif(sys.platform != "win32", reason="exercise the native Windows sandbox")
def test_windows_native_checks_run_with_and_without_network_access(tmp_path: Path) -> None:
    # Network off is the default for a task, so a check has to start under it
    # and still be kept from other computers. The pinned sandbox does not keep
    # its offline identity from services on this computer, so localhost is not
    # asserted. The network-on run is the control: it proves the endpoint is
    # reachable from the sandbox, so a blocked offline run is the policy.
    workspace = tmp_path / "project"
    workspace.mkdir()
    # Outside every folder the policy grants, which includes the temp folder
    # pytest works in. This process can write there, so a refusal inside the
    # sandbox comes from the sandbox.
    outside = Path.home() / f".cowork-check-sandbox-{uuid.uuid4().hex}"
    outside.touch()
    outside.unlink()
    script = (
        "from pathlib import Path\n"
        "import socket, sys\n"
        "Path('ran.txt').write_text('ran')\n"
        "try:\n"
        "    Path(sys.argv[1]).touch()\n"
        "except OSError:\n"
        "    print('confined')\n"
        "else:\n"
        "    print('escaped')\n"
        "try:\n"
        "    socket.create_connection(('github.com', 443), timeout=10).close()\n"
        "except OSError:\n"
        "    print('blocked')\n"
        "else:\n"
        "    print('connected')\n"
    )
    try:
        for network_access, expected in [(True, "connected"), (False, "blocked")]:
            (workspace / "ran.txt").unlink(missing_ok=True)
            policy = CheckPolicy.for_task(PermissionMode.workspace, network_access, sandbox_home=tmp_path / "check-sandbox")
            result = run_sandboxed(
                [sys.executable, "-c", script, str(outside)],
                cwd=workspace, policy=policy, environment=check_environment(os.environ), writable=[workspace],
            )
            assert result.returncode == 0, result.stderr
            assert (workspace / "ran.txt").exists()
            assert result.stdout.split() == ["confined", expected]
            assert not outside.exists()
    finally:
        outside.unlink(missing_ok=True)


def test_windows_hook_uses_git_interpreter_dispatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = repository(tmp_path / "repo")
    hooks = repo / "project hooks"
    hooks.mkdir()
    script = hooks / "commit-msg"
    script.write_text(
        '#!/usr/bin/env python\nimport sys\nfrom pathlib import Path\nPath(sys.argv[1]).write_text("checked")\n',
        encoding="utf-8",
    )
    script.chmod(0o755)
    message = tmp_path / "message with spaces"
    with monkeypatch.context() as platform:
        platform.setattr(sys, "platform", "win32")
        argv = check_sandbox.hook_argv(script, str(message))
    # Use Git's real interpreter dispatch, including the environment override
    # that normally prevents implicit hooks in a sandboxed Git step.
    env = {**os.environ, "GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "core.hooksPath", "GIT_CONFIG_VALUE_0": os.devnull}
    subprocess.run(argv, cwd=repo, env=env, check=True)
    assert message.read_text() == "checked"


def inherits_access(folder: Path) -> bool:
    listed = subprocess.run(
        ["powershell", "-NoProfile", "-Command", "(Get-Acl -LiteralPath $env:FOLDER).AreAccessRulesProtected"],
        env={**os.environ, "FOLDER": str(folder)}, check=True, capture_output=True, text=True,
    )
    return {"True": False, "False": True}[listed.stdout.strip()]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows access lists")
def test_handoff_index_folder_keeps_its_parents_access(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The sandbox account reads the private index, so its folder must inherit
    # access. This run has no filters, so Git stays outside the sandbox.
    empty = tmp_path / "gitconfig"
    empty.write_text("", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(empty))
    repo = repository(tmp_path / "repo")
    manager = WorkspaceManager(tmp_path / "coding")
    prepared = manager.prepare("session-index-access", str(repo))
    (prepared.workspace_path / "README.md").write_text("from task\n", encoding="utf-8")
    inherited: list[bool] = []
    run = manager.git.run

    def record(cwd: Path, *args: str, **options):
        index = (options.get("environment") or {}).get("GIT_INDEX_FILE")
        if args[:1] == ("diff",) and index:
            inherited.append(inherits_access(Path(index).parent))
        return run(cwd, *args, **options)

    monkeypatch.setattr(manager.git, "run", record)

    manager.apply_to_source("session-index-access", str(repo), str(prepared.workspace_path), prepared.base_revision)

    assert (repo / "README.md").read_text(encoding="utf-8") == "from task\n"
    assert inherited == [True]
    # Control: the probe reports the kind of folder that the sandbox cannot open.
    assert not inherits_access(Path(tempfile.mkdtemp(dir=tmp_path)))
