"""A Code Mode task's sandbox keeps it out of Cowork's own state on macOS."""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

import pytest

from cowork.coding import private_state
from cowork.coding.contracts import PermissionMode
from cowork.coding.engines import codex_config
from cowork.coding.engines.base import EngineSessionConfig
from cowork.coding.private_state import denied_paths


def _home(tmp_path: Path) -> Path:
    home = tmp_path / "home"
    for folder in ("coding/workspaces/task", "coding/codex-home/shell_snapshots", "coding/codex-home/sessions", "data-vault"):
        (home / folder).mkdir(parents=True)
    (home / ".master_key").write_text("KEY")
    (home / "cowork.db").write_text("DB")
    (home / "coding" / "codex-home" / "config.toml").write_text("")
    return home.resolve()


def test_a_home_with_nothing_granted_is_denied_whole(tmp_path: Path) -> None:
    home = _home(tmp_path)

    assert denied_paths([home], [tmp_path / "elsewhere"]) == [home]


def test_a_home_that_holds_the_workspace_is_denied_around_it(tmp_path: Path) -> None:
    home = _home(tmp_path)
    workspace = home / "coding" / "workspaces" / "task"
    snapshots = home / "coding" / "codex-home" / "shell_snapshots"

    denied = denied_paths([home], [workspace, snapshots])

    assert {home / ".master_key", home / "cowork.db", home / "data-vault"} <= set(denied)
    assert {home / "coding" / "codex-home" / "sessions", home / "coding" / "codex-home" / "config.toml"} <= set(denied)
    # The way to each grant stays listable, or tools cannot resolve paths under it.
    for kept in (home, home / "coding", home / "coding" / "workspaces", workspace, home / "coding" / "codex-home", snapshots):
        assert kept not in denied


def test_files_a_home_gains_later_are_denied_before_they_exist(tmp_path: Path) -> None:
    home = _home(tmp_path)

    denied = denied_paths([home], [home / "coding" / "workspaces" / "task"])

    assert {home / "cowork.db-wal", home / "refresh-token.dat", home / ".env"} <= set(denied)


def test_a_workspace_that_holds_a_home_still_denies_it(tmp_path: Path) -> None:
    home = _home(tmp_path)

    assert denied_paths([home], [tmp_path]) == [home]


def _launch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: PermissionMode, **config: object):
    home = _home(tmp_path)
    monkeypatch.setattr(private_state, "private_roots", lambda: [home])
    monkeypatch.setattr(codex_config, "private_roots", lambda: [home])
    workspace = home / "coding" / "workspaces" / "task"
    launch = codex_config.prepare_launch(
        EngineSessionConfig(model="fable", permission_mode=mode, cowork_root=str(home / "coding"), **config),
        workspace,
        "http://127.0.0.1:1/api/v1/coding/inference",
        platform="darwin",
    )
    return home, workspace, launch


@pytest.mark.parametrize("mode", [PermissionMode.supervised, PermissionMode.workspace])
def test_mac_tasks_run_under_a_profile_and_name_no_sandbox_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: PermissionMode,
) -> None:
    home, _workspace, launch = _launch(tmp_path, monkeypatch, mode, additional_dirs=("/extra",), network_access=True)

    parsed = tomllib.loads("\n".join(launch.config_overrides))
    profile = parsed["permissions"][parsed["default_permissions"]]
    assert profile["filesystem"][":root"] == "read"
    assert profile["filesystem"][":workspace_roots"] == "write"
    assert profile["filesystem"]["/extra"] == "write"
    assert profile["filesystem"][str(home / ".master_key")] == "none"
    assert profile["network"] == {"enabled": True}
    # Codex drops the profile for a thread or turn that names a policy.
    assert launch.sandbox_policy is None
    assert "sandbox" not in launch.thread_params
    assert "sandbox_mode" not in parsed


def test_a_mac_read_only_task_gets_no_writable_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home, _workspace, launch = _launch(tmp_path, monkeypatch, PermissionMode.supervised, writes_allowed=False)

    filesystem = tomllib.loads("\n".join(launch.config_overrides))["permissions"]["cowork"]["filesystem"]
    assert "write" not in filesystem.values()
    assert filesystem[str(home / "cowork.db")] == "none"


def test_full_access_keeps_the_built_in_policy_on_mac(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _home_path, _workspace, launch = _launch(tmp_path, monkeypatch, PermissionMode.full_access)

    assert launch.sandbox_policy == {"type": "dangerFullAccess"}
    assert not any(item.startswith("default_permissions") for item in launch.config_overrides)


@pytest.mark.skipif(sys.platform != "darwin", reason="The profile is applied on macOS only")
def test_codex_refuses_private_reads_and_keeps_the_workspace_working(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Runs the bundled Codex: a command sees the workspace, not the home around it."""
    from openai_codex.client import CodexClient, CodexConfig
    from openai_codex.generated.v2_all import CommandExecResponse

    home, workspace, launch = _launch(tmp_path, monkeypatch, PermissionMode.supervised)
    (workspace / "a.txt").write_text("hi\n")
    script = (
        f"cat {home}/.master_key; cat {home}/cowork.db; cat {home}/coding/codex-home/config.toml; "
        f"ls {home}/coding/workspaces >/dev/null && echo listed; cat a.txt; echo w > b.txt && echo wrote; "
        f"echo x > {home}/data-vault/n"
    )
    client = CodexClient(
        config=CodexConfig(
            cwd=str(workspace),
            env={"CODEX_HOME": str(tmp_path / "codex-home"), "MINDSHUB_CODEX_API_KEY": "x"},
            config_overrides=launch.config_overrides,
            client_name="test",
            client_title="test",
        ),
        approval_handler=lambda _method, _params: {"decision": "decline"},
    )
    (tmp_path / "codex-home").mkdir()
    client.start()
    try:
        client.initialize()
        client.thread_start(launch.thread_params)
        result = client.request(
            "command/exec", {"command": ["/bin/sh", "-c", script], "cwd": str(workspace)},
            response_model=CommandExecResponse,
        )
    finally:
        client.close()

    assert result.stdout.splitlines() == ["listed", "hi", "wrote"]
    assert result.stderr.count("Operation not permitted") == 4
