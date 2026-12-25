"""Deleting Codex threads with no task runtime open, and rewriting Codex's stores after a delete."""

from __future__ import annotations

import logging
import os
import sqlite3
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from cowork.coding.engines import codex_config, codex_threads

#: A string no writer redacts, to look for in Codex's files.
MARK = "zebra-codex-delete-check-7731"


def _holding(*, folder: Path, text: str) -> list[str]:
    return sorted(
        str(path.relative_to(folder)) for path in folder.rglob("*")
        if path.is_file() and not path.is_symlink() and text.encode() in path.read_bytes()
    )


def _events(caplog, event: str) -> list[logging.LogRecord]:
    return [record for record in caplog.records if getattr(record, "event", None) == event]


def _thread_index(*, root: Path, threads: dict[str, str], edges: tuple[tuple[str, str], ...] = ()) -> Path:
    """Code's Codex thread index with Codex's two thread tables: each thread's rollout path, and who spawned whom."""
    index = codex_config.persistent_home(root)
    index.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(index / "state_5.sqlite")
    try:
        connection.execute("CREATE TABLE threads (id TEXT PRIMARY KEY, rollout_path TEXT NOT NULL)")
        connection.execute("CREATE TABLE thread_spawn_edges (parent_thread_id TEXT, child_thread_id TEXT PRIMARY KEY)")
        connection.executemany("INSERT INTO threads VALUES (?, ?)", threads.items())
        connection.executemany("INSERT INTO thread_spawn_edges VALUES (?, ?)", edges)
        connection.commit()
    finally:
        connection.close()
    return index


@pytest.fixture
def app_server(monkeypatch):
    """CodexClient in place of the app-server: its config, the history its home links, its requests and its close."""
    seen = SimpleNamespace(
        config=None, links={}, requests=[], closed=False, close_called=threading.Event(), start_error=None,
    )

    class Client:
        def __init__(self, *, config) -> None:
            seen.config = config

        def start(self) -> None:
            if seen.start_error is not None:
                raise seen.start_error
            home = Path(seen.config.env["CODEX_HOME"])
            seen.links = {name: (home / name).resolve() for name in ("sessions", "archived_sessions")}

        def initialize(self) -> None:
            seen.requests.append("initialize")

        def request(self, method, params, *, response_model) -> None:
            seen.requests.append((method, params["threadId"]))
            if params["threadId"] == "refused":
                raise RuntimeError("thread not found")
            if params["threadId"] == "hangs":
                # The reader's end of file fails every request still waiting once the process is closed.
                seen.close_called.wait(10)
                raise RuntimeError("app-server closed")

        def close(self) -> None:
            seen.closed = True
            seen.close_called.set()

    monkeypatch.setattr("openai_codex.client.CodexClient", Client)
    monkeypatch.setattr("cowork.code_sandbox.code_sandbox_on", lambda: False)
    return seen


def test_codex_deletes_each_thread_through_one_app_server_on_codes_history(tmp_path, app_server, caplog):
    index = codex_config.persistent_home(tmp_path)

    with caplog.at_level(logging.WARNING, logger=codex_threads.__name__):
        kept = codex_threads.delete_threads(cowork_root=tmp_path, thread_ids=["thread-1", "refused", "thread-2"])

    assert app_server.requests == [
        "initialize", ("thread/delete", "thread-1"), ("thread/delete", "refused"), ("thread/delete", "thread-2"),
    ]
    # Codex's index holds no row for the thread it refused, so that thread is gone too.
    assert kept == []
    # The app-server finds rollouts in Code's shared history and threads in Code's index, as a task's runtime
    # does, and extracts no memory from a rollout while it runs.
    assert app_server.links == {name: (index / name).resolve() for name in ("sessions", "archived_sessions")}
    assert app_server.config.config_overrides == (
        f"sqlite_home={codex_config.toml_string(str(index))}", "features.memories=false",
    )
    assert app_server.closed and not list(tmp_path.glob(".codex-thread-delete-*"))
    [refusal] = _events(caplog, "codex_thread_delete_failed")
    assert refusal.error_class == "RuntimeError" and "thread not found" not in refusal.getMessage()


def test_an_app_server_that_cannot_start_is_logged_and_the_delete_goes_on(tmp_path, app_server, caplog):
    app_server.start_error = FileNotFoundError("codex")

    _thread_index(root=tmp_path, threads={"thread-1": "/rollout-thread-1.jsonl"})

    with caplog.at_level(logging.WARNING, logger=codex_threads.__name__):
        kept = codex_threads.delete_threads(cowork_root=tmp_path, thread_ids=["thread-1", "thread-2"])

    assert app_server.requests == [] and app_server.closed
    [failure] = _events(caplog, "codex_thread_delete_unavailable")
    assert failure.error_class == "FileNotFoundError"
    # The thread Codex's index still holds stays for a retry, and the one it never had is gone.
    assert kept == ["thread-1"]


def test_a_thread_codex_refused_and_still_indexes_is_returned(tmp_path, app_server):
    _thread_index(root=tmp_path, threads={"refused": "/rollout-refused.jsonl", "kept": "/rollout-kept.jsonl"})

    assert codex_threads.delete_threads(cowork_root=tmp_path, thread_ids=["refused", "thread-1"]) == ["refused"]


def test_an_index_that_cannot_be_read_returns_every_thread_codex_did_not_answer(tmp_path, app_server, caplog):
    index = codex_config.persistent_home(tmp_path)
    index.mkdir(parents=True)
    (index / "state_5.sqlite").write_bytes(b"not a database" * 100)

    with caplog.at_level(logging.WARNING, logger=codex_threads.__name__):
        kept = codex_threads.delete_threads(cowork_root=tmp_path, thread_ids=["thread-1", "refused"])

    assert kept == ["refused"]
    assert _events(caplog, "codex_thread_index_unreadable")


def test_an_app_server_that_stops_answering_is_closed_at_its_deadline(tmp_path, app_server, monkeypatch, caplog):
    """A start runs the delete before its port binds, so an app-server that never answers is closed, and the
    threads it didn't answer for stay for a retry."""
    monkeypatch.setattr(codex_threads, "APP_SERVER_DEADLINE_S", 0.2)
    _thread_index(root=tmp_path, threads={name: f"/rollout-{name}.jsonl" for name in ("hangs", "thread-2")})
    began = time.monotonic()

    with caplog.at_level(logging.WARNING, logger=codex_threads.__name__):
        kept = codex_threads.delete_threads(cowork_root=tmp_path, thread_ids=["thread-1", "hangs", "thread-2"])

    assert time.monotonic() - began < 5
    assert app_server.requests == ["initialize", ("thread/delete", "thread-1"), ("thread/delete", "hangs")]
    assert kept == ["hangs", "thread-2"]
    [timeout] = _events(caplog, "codex_thread_delete_timed_out")
    assert timeout.deadline_s == 0.2


def test_no_app_server_starts_under_the_code_sandbox_or_for_no_thread(tmp_path, app_server, monkeypatch):
    assert codex_threads.delete_threads(cowork_root=tmp_path, thread_ids=[]) == []
    monkeypatch.setattr("cowork.code_sandbox.code_sandbox_on", lambda: True)
    # Codex never starts under the sandbox, so it never wrote a thread there.
    assert codex_threads.delete_threads(cowork_root=tmp_path, thread_ids=["thread-1"]) == []

    assert app_server.config is None


def test_a_tasks_thread_family_lists_each_thread_after_the_threads_it_spawned(tmp_path):
    """The task's own thread, a reviewer's thread Codex wrote through the task's Codex home, and the threads
    they spawned, read before anything is deleted. Codex writes a rollout path from its resolved home, so a task
    folder reached through a link still finds them. A cycle, as a damaged index could hold, still ends."""
    real = tmp_path / "real"
    (real / "sessions" / "engine-task").mkdir(parents=True)
    root = tmp_path / "linked"
    root.symlink_to(real, target_is_directory=True)
    profile = real.resolve() / "sessions" / "engine-task" / "factory-codex-home" / "sessions" / "2026" / "12" / "07"
    neighbor = real.resolve() / "sessions" / "engine-task-2" / "factory-codex-home" / "sessions" / "2026" / "12" / "07"
    _thread_index(
        root=root,
        threads={
            "own": str(profile / "rollout-2026-12-07T10-00-00-own.jsonl"),
            "reviewer": str(profile / "rollout-2026-12-07T10-05-00-reviewer.jsonl"),
            "child": "/elsewhere/rollout-child.jsonl",
            "grandchild": "/elsewhere/rollout-grandchild.jsonl",
            "neighbor": str(neighbor / "rollout-2026-12-07T10-00-00-neighbor.jsonl"),
        },
        edges=(("own", "child"), ("child", "grandchild"), ("grandchild", "own"), ("neighbor", "stray")),
    )

    family = codex_threads.thread_family(
        cowork_root=root, thread_ids=["own"], task_folder=root / "sessions" / "engine-task",
    )

    assert family == ["grandchild", "child", "own", "reviewer"]


def test_a_thread_family_with_no_index_is_the_threads_given(tmp_path):
    assert codex_threads.thread_family(
        cowork_root=tmp_path, thread_ids=["own"], task_folder=tmp_path / "sessions" / "engine-task",
    ) == ["own"]


def test_a_thread_family_raises_when_the_index_cannot_be_read(tmp_path):
    index = codex_config.persistent_home(tmp_path)
    index.mkdir(parents=True)
    (index / "state_5.sqlite").write_bytes(b"not a database" * 100)

    with pytest.raises(sqlite3.DatabaseError):
        codex_threads.thread_family(cowork_root=tmp_path, thread_ids=["own"], task_folder=tmp_path / "sessions" / "x")


def test_a_standard_windows_account_links_codes_history_with_junctions(tmp_path, app_server, monkeypatch):
    """Windows refuses a symlink to an account without Developer Mode (winerror 1314), so the app-server's
    home links Code's history with junctions, as the Factory's own Codex home does, and Codex still deletes."""
    index = codex_config.persistent_home(tmp_path)
    junctions: list[tuple[str, str]] = []

    def refuse(self, target, target_is_directory=False):
        error = OSError(1314, "A required privilege is not held by the client")
        error.winerror = 1314
        raise error

    def create_junction(source: str, destination: str) -> None:
        junctions.append((source, destination))
        os.symlink(source, destination, target_is_directory=True)

    monkeypatch.setattr(Path, "symlink_to", refuse)
    monkeypatch.setitem(sys.modules, "_winapi", SimpleNamespace(CreateJunction=create_junction))
    monkeypatch.setattr(codex_config, "sys", SimpleNamespace(platform="win32"))

    codex_threads.delete_threads(cowork_root=tmp_path, thread_ids=["thread-1"])

    assert app_server.requests == ["initialize", ("thread/delete", "thread-1")]
    assert app_server.links == {name: (index / name).resolve() for name in ("sessions", "archived_sessions")}
    assert [(Path(source), Path(destination).name) for source, destination in junctions] == [
        ((index / name).resolve(), name) for name in ("sessions", "archived_sessions")
    ]


def _store_with_a_deleted_row(*, index: Path) -> sqlite3.Connection:
    """A Codex store in WAL mode whose deleted row's bytes stay in its free pages and log, as Codex leaves them."""
    index.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(index / "state_5.sqlite", isolation_level=None)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA secure_delete=OFF")
    connection.execute("CREATE TABLE threads (id TEXT PRIMARY KEY, first_user_message TEXT)")
    connection.execute("INSERT INTO threads VALUES ('kept', 'another thread')")
    connection.execute("INSERT INTO threads VALUES ('deleted', ?)", (MARK * 200,))
    connection.execute("DELETE FROM threads WHERE id = 'deleted'")
    assert _holding(folder=index, text=MARK)
    return connection


def test_the_scrub_leaves_no_byte_of_a_deleted_thread(tmp_path):
    index = codex_config.persistent_home(tmp_path)
    codex = _store_with_a_deleted_row(index=index)
    try:
        assert codex_threads.scrub_stores(cowork_root=tmp_path) is True

        assert _holding(folder=index, text=MARK) == []
        assert codex.execute("SELECT id FROM threads").fetchall() == [("kept",)]
    finally:
        codex.close()


def test_a_store_another_codex_reads_is_logged_and_scrubbed_again_once_it_is_free(tmp_path, caplog):
    index = codex_config.persistent_home(tmp_path)
    codex = _store_with_a_deleted_row(index=index)
    reader = sqlite3.connect(index / "state_5.sqlite", isolation_level=None)
    try:
        reader.execute("BEGIN")
        reader.execute("SELECT count(*) FROM threads").fetchall()
        with caplog.at_level(logging.WARNING, logger=codex_threads.__name__):
            assert codex_threads.scrub_stores(cowork_root=tmp_path) is False
        assert _events(caplog, "codex_store_scrub_busy")
        reader.rollback()

        assert codex_threads.scrub_stores(cowork_root=tmp_path) is True
        assert _holding(folder=index, text=MARK) == []
    finally:
        reader.close()
        codex.close()


def test_the_scrub_removes_the_copies_codex_kept_of_a_damaged_store(tmp_path):
    index = codex_config.persistent_home(tmp_path)
    backup = index / "db-backups" / "sqlite-1" / "state_5.sqlite"
    backup.parent.mkdir(parents=True)
    backup.write_text(MARK)

    assert codex_threads.scrub_stores(cowork_root=tmp_path) is True

    assert not (index / "db-backups").exists() and _holding(folder=tmp_path, text=MARK) == []


def test_a_link_at_the_damaged_store_copies_name_is_never_followed(tmp_path):
    index = codex_config.persistent_home(tmp_path)
    index.mkdir(parents=True)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "keep.txt").write_text("kept")
    (index / "db-backups").symlink_to(elsewhere, target_is_directory=True)

    assert codex_threads.scrub_stores(cowork_root=tmp_path) is True

    assert (elsewhere / "keep.txt").read_text() == "kept"


@pytest.mark.skipif(os.name == "nt", reason="a POSIX link stands for a link or a junction")
def test_a_codex_home_that_is_a_link_is_never_scrubbed_through(tmp_path, caplog):
    """Code makes its Codex home a real folder. A link at its name points at another folder, as one to
    ``~/.codex`` would, so the scrub rewrites no store there and removes none of its copies, and it answers unclean
    after logging why."""
    elsewhere = tmp_path / "elsewhere"
    codex = _store_with_a_deleted_row(index=elsewhere)
    backup = elsewhere / "db-backups" / "sqlite-1" / "state_5.sqlite"
    backup.parent.mkdir(parents=True)
    backup.write_text(MARK)
    root = tmp_path / "coding"
    root.mkdir()
    codex_config.persistent_home(root).symlink_to(elsewhere, target_is_directory=True)
    holding = _holding(folder=elsewhere, text=MARK)
    try:
        with caplog.at_level(logging.WARNING, logger=codex_threads.__name__):
            assert codex_threads.scrub_stores(cowork_root=root) is False

        assert backup.read_text() == MARK and _holding(folder=elsewhere, text=MARK) == holding
        [failure] = _events(caplog, "codex_store_scrub_failed")
        assert failure.error_class == "LinkedCodexHome"
    finally:
        codex.close()


def test_copies_that_cannot_be_removed_are_logged_and_scrubbed_again(tmp_path, monkeypatch, caplog):
    index = codex_config.persistent_home(tmp_path)
    (index / "db-backups" / "sqlite-1").mkdir(parents=True)

    def refuse(path, *args, **kwargs):
        raise PermissionError("operation not permitted")

    monkeypatch.setattr(codex_threads.shutil, "rmtree", refuse)
    with caplog.at_level(logging.WARNING, logger=codex_threads.__name__):
        assert codex_threads.scrub_stores(cowork_root=tmp_path) is False

    [failure] = _events(caplog, "codex_store_scrub_failed")
    assert failure.error_class == "PermissionError"


def test_a_code_root_with_no_codex_home_is_left_alone(tmp_path):
    assert codex_threads.scrub_stores(cowork_root=tmp_path) is True

    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(os.environ.get("COWORK_TEST_REAL_CODEX") != "1", reason="starts the bundled Codex app-server")
def test_the_bundled_codex_deletes_an_ended_tasks_thread_and_the_scrub_leaves_none_of_it(tmp_path):
    """A thread made as a Factory engine task makes it, with a model that never answers, so nothing leaves the Mac.
    A fork of it in the task's Codex home holds the same prompt, and the task's thread family finds it."""
    from openai_codex.client import CodexClient, CodexConfig

    index = codex_config.persistent_home(tmp_path)
    profile = tmp_path / "sessions" / "engine-task" / "factory-codex-home"
    profile.mkdir(parents=True)
    for name in ("sessions", "archived_sessions"):
        (index / name).mkdir(parents=True, exist_ok=True)
        (profile / name).symlink_to(index / name, target_is_directory=True)
    work = tmp_path / "work"
    work.mkdir()
    client = CodexClient(config=CodexConfig(
        cwd=str(work), env={"CODEX_HOME": str(profile), "DEAD_KEY": "none"},
        config_overrides=(
            f"sqlite_home={codex_config.toml_string(str(index))}",
            'model_provider="dead"', 'model="gpt-5"',
            'model_providers.dead={name="dead", base_url="http://127.0.0.1:9/v1", wire_api="responses", '
            'env_key="DEAD_KEY"}',
        ),
    ))
    client.start()
    try:
        client.initialize()
        thread_id = client._request_raw("thread/start", {"cwd": str(work)})["thread"]["id"]
        client._request_raw("turn/start", {"threadId": thread_id, "input": [{"type": "text", "text": MARK}]})
        deadline = time.monotonic() + 20
        while not list((index / "sessions").rglob(f"*{thread_id}*")) and time.monotonic() < deadline:
            time.sleep(0.2)
        fork_id = client._request_raw("thread/fork", {"threadId": thread_id})["thread"]["id"]
        deadline = time.monotonic() + 20
        while not list((index / "sessions").rglob(f"*{fork_id}*")) and time.monotonic() < deadline:
            time.sleep(0.2)
    finally:
        client.close()
    assert _holding(folder=tmp_path, text=MARK)

    family = codex_threads.thread_family(
        cowork_root=tmp_path, thread_ids=[thread_id], task_folder=tmp_path / "sessions" / "engine-task",
    )
    assert sorted(family) == sorted([thread_id, fork_id])
    assert codex_threads.delete_threads(cowork_root=tmp_path, thread_ids=family) == []
    assert codex_threads.scrub_stores(cowork_root=tmp_path) is True

    assert _holding(folder=tmp_path, text=MARK) == []
