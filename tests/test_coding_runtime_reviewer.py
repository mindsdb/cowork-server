from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from cowork.coding.engines.registry import CodingEngineRegistry
from cowork.coding.runtime import RuntimeManager
from cowork.coding.terminal import TerminalBuffer


class _Runtime:
    def __init__(self, reviewer_unavailable: bool) -> None:
        self.reviewer_unavailable = reviewer_unavailable
        self.closed = False

    @property
    def is_closed(self) -> bool:
        return self.closed

    def close(self) -> None:
        self.closed = True


def _manager(tmp_path: Path, monkeypatch, runtime: _Runtime) -> RuntimeManager:
    manager = RuntimeManager(tmp_path, CodingEngineRegistry(), lambda *_args: {})
    manager._runtimes["session"] = runtime
    # Reuse whatever runtime is cached, or report that a new one would open.
    monkeypatch.setattr(
        manager, "open_locked",
        lambda session, credentials: manager._runtimes.get(session.id) or "reopened",
    )
    return manager


@pytest.mark.parametrize(
    ("reviewer_unavailable", "retry_reviewer", "terminal_running", "reopened"),
    [
        (True, True, False, True),
        # Opens outside a turn start keep the runtime they find.
        (True, False, False, False),
        (False, True, False, False),
        # Closing would end the terminal tab the person has open.
        (True, True, True, False),
    ],
)
def test_a_turn_reopens_a_runtime_whose_reviewer_was_unavailable(
    tmp_path, monkeypatch, reviewer_unavailable, retry_reviewer, terminal_running, reopened,
):
    runtime = _Runtime(reviewer_unavailable)
    manager = _manager(tmp_path, monkeypatch, runtime)
    monkeypatch.setattr(manager, "terminal_is_running", lambda session_id, terminal_id=None: terminal_running)

    opened = manager.open(SimpleNamespace(id="session"), object(), retry_reviewer=retry_reviewer)

    assert runtime.closed is reopened
    assert opened == ("reopened" if reopened else runtime)


def test_reviewer_recovery_preserves_finished_terminal_output(tmp_path, monkeypatch):
    manager = _manager(tmp_path, monkeypatch, _Runtime(reviewer_unavailable=True))
    terminal = TerminalBuffer("process")
    terminal.append("b3V0", "stdout", False)
    terminal.finish(0, None)
    manager._terminals["session", "tab"] = terminal
    before = manager.terminal_page("session", "tab")

    assert manager.open(SimpleNamespace(id="session"), object(), retry_reviewer=True) == "reopened"
    assert manager.terminal_page("session", "tab") == before

    manager.close_session("session")
    assert manager.terminal_page("session", "tab").items == []
