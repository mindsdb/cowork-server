from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from cowork.coding.contracts import EventType
from cowork.coding.engines.codex import CodexEngineSession
from cowork.coding.engines.turn_files import new_files_event, untracked
from tests.support.coding.service_fakes import repository


def test_new_untracked_file_is_reported_once_before_completion(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    (repo / ".gitignore").write_text("ignored.txt\n")
    (repo / "existing.txt").write_text("earlier\n")
    session = object.__new__(CodexEngineSession)
    session._client = Mock()
    session._secrets = ()
    session._finish_cancel_watchdog = Mock()
    session._reap_turn_commands = Mock()
    session._goal_states = {}
    session._file_baselines = {"turn": {repo: untracked(repo)}}
    (repo / "ignored.txt").write_text("ignored")
    (repo / "local-only.txt").write_text("LOCAL")
    session._client.next_turn_notification.return_value = SimpleNamespace(
        method="turn/completed", payload={"turn": {"status": "completed"}},
    )
    extra, terminal = list(session.events("turn"))
    assert extra.type == EventType.diff
    assert extra.data == {"untracked_files": [{"path": "local-only.txt", "additions": 1}]}
    assert "LOCAL" not in extra.model_dump_json()
    assert terminal.type == EventType.session
    assert new_files_event({repo: untracked(repo)}, "later") is None
    assert new_files_event({repo: None}, "missing") is None
    assert session._file_baselines == {}


def test_new_files_do_not_follow_links_or_count_binary_content(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    before = {repo: untracked(repo)}
    (repo / "binary.bin").write_bytes(b"\x00abc")
    (repo / "link").symlink_to("README.md")
    result = new_files_event(before, "turn")
    assert result is not None
    assert result.data["untracked_files"] == [
        {"path": "binary.bin", "additions": 0}, {"path": "link", "additions": 0},
    ]
