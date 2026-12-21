import stat
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from cowork.coding.contracts import EventType
from cowork.coding.engines.codex import CodexEngineSession
from cowork.coding.engines.turn_files import _additions, new_files_event, untracked
from cowork.coding.workspace import GitRunner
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


def test_binary_and_text_counts_do_not_require_link_privileges(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    before = {repo: untracked(repo)}
    (repo / "binary.bin").write_bytes(b"\x00abc")
    (repo / "text.txt").write_bytes(b"one\ntwo\n")
    result = new_files_event(before, "turn")
    assert result is not None
    assert result.data["untracked_files"] == [
        {"path": "binary.bin", "additions": 0}, {"path": "text.txt", "additions": 2},
    ]


def test_new_file_does_not_follow_links(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    before = {repo: untracked(repo)}
    try:
        (repo / "link").symlink_to("README.md")
    except OSError as exc:
        if getattr(exc, "winerror", None) != 1314:
            raise
        # Standard Windows users may lack link creation rights. Exercise the
        # same no-open decision without asking for elevation or Developer Mode.
        with (
            patch.object(Path, "lstat", return_value=SimpleNamespace(st_mode=stat.S_IFLNK)),
            patch("cowork.coding.engines.turn_files.open_fd") as opened,
        ):
            assert _additions(repo, "link") == 0
            opened.assert_not_called()
        return
    result = new_files_event(before, "turn")
    assert result is not None
    assert result.data["untracked_files"] == [{"path": "link", "additions": 0}]


def test_path_only_scan_avoids_filter_probe_and_bounds_new_paths(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    with patch.object(GitRunner, "_filter_settings", side_effect=AssertionError("extra filter lookup")):
        before = {repo: untracked(repo)}
        for index in range(105):
            (repo / f"file-{index:03}").touch()
        result = new_files_event(before, "turn")
    assert result is not None
    assert [row["path"] for row in result.data["untracked_files"]] == [f"file-{i:03}" for i in range(100)]
