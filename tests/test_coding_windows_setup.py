"""Windows' administrator prompt appears once, when the person asks for it."""
from __future__ import annotations

import os
import subprocess
from types import SimpleNamespace

import pytest

from cowork.coding import check_sandbox, windows_setup
from cowork.coding.contracts import (
    CodingEvent,
    EventType,
    PermissionMode,
    WorkspaceMode,
    WorkspaceReasonCode,
)
from cowork.coding.engines import codex as codex_module
from cowork.coding.workspace import WorkspaceError

DECLINED = (
    "windows sandbox failed: orchestrator_helper_launch_canceled: "
    "ShellExecuteExW failed to launch setup helper: 1223"
)


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(windows_setup.sys, "platform", "win32")
    monkeypatch.setattr(windows_setup, "_is_elevated", lambda: False)
    monkeypatch.setattr(windows_setup, "_declined", set())
    monkeypatch.setattr(check_sandbox, "sandbox_codex", lambda: tmp_path / "codex.exe")
    monkeypatch.setattr(check_sandbox, "_has_sandbox_read_grant", lambda _: None)
    return tmp_path / "coding" / "codex-home"


def set_up(home, accounts="passwords"):
    for name, text in ((windows_setup._MARKER, "{}"), (windows_setup._ACCOUNTS, accounts)):
        (home / name).parent.mkdir(parents=True, exist_ok=True)
        (home / name).write_text(text)


def answer(monkeypatch, *, stderr="", code=0, effect=lambda: None):
    prompts = []

    def run(argv, **options):
        prompts.append((argv, options["env"]["CODEX_HOME"]))
        effect()
        return subprocess.CompletedProcess(argv, code, "", stderr)

    monkeypatch.setattr(windows_setup.subprocess, "run", run)
    return prompts


def read(home):
    policy = check_sandbox.CheckPolicy.for_task(PermissionMode.read_only, False, sandbox_home=home)
    return check_sandbox.run_sandboxed(["cmd"], cwd=home.parent, policy=policy, environment=dict(os.environ), writable=())


def test_a_sandboxed_command_never_shows_the_prompt_by_itself(home, monkeypatch):
    prompts = answer(monkeypatch)
    for _ in range(3):
        with pytest.raises(WorkspaceError) as refused:
            read(home)
        assert refused.value.reason == WorkspaceReasonCode.windows_sandbox_setup
    assert prompts == []


def test_setup_shows_the_prompt_once_then_commands_run(home, monkeypatch):
    prompts = answer(monkeypatch, effect=lambda: set_up(home))
    windows_setup.run(home)
    windows_setup.run(home)
    assert [used for _, used in prompts] == [str(home)]
    assert read(home).returncode == 0


def test_a_declined_setup_waits_for_the_next_click(home, monkeypatch):
    prompts = answer(monkeypatch, stderr=DECLINED, code=1)
    with pytest.raises(WorkspaceError):
        windows_setup.run(home)
    for _ in range(3):
        with pytest.raises(WorkspaceError):
            read(home)
    assert len(prompts) == 1
    answer(monkeypatch, effect=lambda: set_up(home))
    windows_setup.run(home)
    assert not windows_setup.required(home)


def test_a_prompt_declined_after_setup_is_not_shown_again(home, monkeypatch):
    # Codex also sets up again when, for example, an account was removed.
    set_up(home)
    prompts = answer(monkeypatch, stderr=DECLINED, code=1)
    for _ in range(3):
        with pytest.raises(WorkspaceError):
            read(home)
    assert len(prompts) == 1


def test_a_failed_setup_says_why(home, monkeypatch):
    answer(monkeypatch, stderr="windows sandbox failed: helper_firewall_policy_access_failed", code=1)
    with pytest.raises(WorkspaceError, match="helper_firewall_policy_access_failed"):
        windows_setup.run(home)
    assert windows_setup.required(home)


def test_setup_drops_the_passwords_it_replaced_in_the_other_home(home, monkeypatch):
    other = home.parent / "windows-local" / "codex-home"
    set_up(other)
    answer(monkeypatch, effect=lambda: set_up(home))
    windows_setup.run(home, other)
    assert not windows_setup.required(home)
    assert windows_setup.required(other)


def test_a_setup_that_changes_no_passwords_keeps_the_other_home(home):
    other = home.parent / "windows-local" / "codex-home"
    set_up(home)
    set_up(other)
    with windows_setup.recorded(home, other):
        pass
    assert not windows_setup.required(other)


def test_an_elevated_process_needs_no_prompt(home, monkeypatch):
    monkeypatch.setattr(windows_setup, "_is_elevated", lambda: True)
    assert not windows_setup.required(home)


def _agent(home, *, config='[windows]\nsandbox = "elevated"\n', full_access=False, events=()):
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.toml").write_text(config)
    session = object.__new__(codex_module.CodexEngineSession)
    session._config_path = home / "config.toml"
    session._windows_local = False
    session._full_access = full_access
    session._turn_events = lambda _: iter(events)
    session._client = SimpleNamespace(start_goal_operation=lambda *_: ("state", "turn"))
    session._skill_policy = SimpleNamespace(refresh=lambda _client: None)
    session._session_id = "thread"
    session._goal_states = {}
    return session


def test_a_turn_stops_at_the_first_declined_prompt(home):
    set_up(home)
    failed = CodingEvent(type=EventType.command, title="Run", phase="completed", data={"aggregatedOutput": DECLINED})
    session = _agent(home, events=[failed, failed])
    shown = []
    with pytest.raises(WorkspaceError):
        shown.extend(session.events("turn"))
    assert shown == [failed]
    with pytest.raises(WorkspaceError):
        session.start_goal("next")


@pytest.mark.parametrize("options", [{"config": ""}, {"full_access": True}])
def test_a_turn_outside_the_windows_sandbox_needs_no_setup(home, options):
    assert _agent(home, **options).start_goal("go") == "turn"


def test_a_turn_that_would_show_the_prompt_does_not_start(home):
    with pytest.raises(WorkspaceError):
        _agent(home).start_goal("go")


def test_a_new_task_offers_setup_and_starts_it_only_on_request(tmp_path, monkeypatch):
    from cowork.coding import service as service_module
    from tests.support.coding.service_fakes import FakeEngine, repository, service_with

    folder = repository(tmp_path)
    service = service_with(tmp_path, FakeEngine())
    monkeypatch.setattr(service_module, "sys", SimpleNamespace(platform="win32"))
    waiting, setups = [True], []

    def run(home, *others):
        setups.append((home, others))
        waiting[0] = False

    monkeypatch.setattr(windows_setup, "required", lambda _: waiting[0])
    monkeypatch.setattr(windows_setup, "run", run)
    options = service.workspace_mode_options(None, None, str(folder))
    assert options.worktree_unavailable_code == WorkspaceReasonCode.windows_sandbox_setup
    assert WorkspaceMode.worktree not in options.supported and not setups
    options = service.setup_windows_worktrees(str(folder), None)
    assert options.worktree_unavailable_code is None and WorkspaceMode.worktree in options.supported
    assert setups == [(service.workspaces.sandbox_home, (service.root / "windows-local" / "codex-home",))]
