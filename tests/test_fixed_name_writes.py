"""The server writes nothing through an entry at a fixed name in the Cowork home, ~/.anton or a project .anton.

An older build left those folders open to other accounts where the umask
allowed it, and the names the server writes there are easy to guess: a turn's
stream buffer, a Code task's session.json and events.jsonl, a store's
temporary file. So a link another account planted at such a name, or a second
name it gave one of the user's files, must never carry the user's data, or the
server's write, to a place that account can read or chose.

* An append (a turn buffer, events.jsonl, the boot seal) follows no link and
  appends only to the user's own single-name file. Anything else at the name
  is replaced by a new file first (open_the_users_file_to_append).
* A rewrite goes to a new file under a unique name, renamed over the name
  (atomic_write_file, or the store's own unique temporary name).
* An existence-only marker, or an empty file a store starts with, is an
  exclusive create that follows no link (create_exclusively).
* On the desktop, a Code task's files are read only when they are the user's
  own (_read_store_file).
* A new file such a write makes is 0600 on the desktop, and elsewhere takes
  the mode the umask gives a plain write, as before (new_file_mode).

Each test plants the link or the second name at the name the server used, and
fails when its fix is removed.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from cowork.coding import store as store_module
from cowork.coding.contracts import CodingEvent, EventType, SessionStatus, WorkspaceKind
from cowork.coding.store import CodingStore
from cowork.common.private_project import shown_from_home
from cowork.common.settings.app_settings import get_app_settings
from tests._private_folders import report_entries_as_another_accounts
from tests.support.coding.service_fakes import FakeEngine, service_with
from tests.test_coding_store import session as code_session

posix_only = pytest.mark.skipif(os.name == "nt", reason="POSIX links and second names")

PRIVATE_LOGGER = "cowork.common.private_project"
STORE_LOGGER = "cowork.coding.store"
ANOTHER_ACCOUNTS = "a file another account reads\n"


@pytest.fixture
def desktop(monkeypatch, tmp_path):
    """The desktop: the launcher asks for private folders, in local tenancy."""
    monkeypatch.setenv("COWORK_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("COWORK_PRIVATE_PROJECT_DIRS", "true")
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.setenv("COWORK_TRUST_IDENTITY_HEADERS", "false")
    monkeypatch.delenv("COWORK_DEPLOYMENT_KIND", raising=False)
    monkeypatch.delenv("COWORK_CODE_SANDBOX", raising=False)
    get_app_settings.cache_clear()
    assert get_app_settings().protect_desktop_project_dirs
    yield
    get_app_settings.cache_clear()


@pytest.fixture
def launcher(request, monkeypatch, tmp_path):
    """The desktop, or a managed server that keeps its operator's files as they are."""
    if request.param == "desktop":
        request.getfixturevalue("desktop")
    else:
        monkeypatch.setenv("COWORK_HOME", str(tmp_path / "home"))
        monkeypatch.delenv("COWORK_PRIVATE_PROJECT_DIRS", raising=False)
        get_app_settings.cache_clear()
        assert not get_app_settings().protect_desktop_project_dirs
    yield request.param
    get_app_settings.cache_clear()


def _another_accounts_file(tmp_path: Path) -> Path:
    """A file another account owns and can read, which a planted link points at."""
    elsewhere = tmp_path / "elsewhere.txt"
    elsewhere.write_text(ANOTHER_ACCOUNTS, encoding="utf-8")
    return elsewhere


def _second_name(path: Path, tmp_path: Path) -> Path:
    """Give the user's file at ``path`` a second name another account could have made, and return it.

    The file is made group-writable, so on Linux with protected_hardlinks on
    it is not a link only the user can have made (_is_own_hard_link).
    """
    path.chmod(0o664)
    other = tmp_path / "another-accounts-name"
    os.link(path, other)
    return other


def _replacements(caplog) -> list[tuple[str, tuple]]:
    return [
        (record.reason, record.args)
        for record in caplog.records
        if record.name == PRIVATE_LOGGER and getattr(record, "event", None) == "file_replaced_before_writing"
    ]


# ── V1: a turn's stream buffer ──────────────────────────────────────────────


def _turn_path(home: Path) -> Path:
    from cowork.streaming.backend import get_streams_dir
    from cowork.streaming.buffer import turn_buffer_path

    path = turn_buffer_path(get_streams_dir(), "11111111-1111-1111-1111-111111111111", 10)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


async def _write_a_turn(path: Path) -> None:
    from cowork.streaming.buffer import FileStreamBuffer

    buffer = FileStreamBuffer(path)
    await buffer.append("response.output_text.delta", {"delta": "the user's private reply"})
    await buffer.close("completed")


@posix_only
@pytest.mark.parametrize("launcher", ["desktop", "managed"], indirect=True)
async def test_a_turn_buffer_writes_nothing_through_a_link_planted_at_its_name(launcher, tmp_path, caplog):
    path = _turn_path(tmp_path / "home")
    elsewhere = _another_accounts_file(tmp_path)
    path.symlink_to(elsewhere)
    caplog.set_level(logging.WARNING, logger=PRIVATE_LOGGER)

    await _write_a_turn(path)

    assert elsewhere.read_text(encoding="utf-8") == ANOTHER_ACCOUNTS
    assert not path.is_symlink()
    assert "the user's private reply" in path.read_text(encoding="utf-8")
    assert _replacements(caplog) == [("not_the_users", (shown_from_home(path),))]


@posix_only
@pytest.mark.usefixtures("desktop")
async def test_a_desktop_turn_buffer_another_account_owns_is_replaced_not_written_into(tmp_path, monkeypatch, caplog):
    path = _turn_path(tmp_path / "home")
    path.write_text("planted\n", encoding="utf-8")
    # The planted file's inode, seen through a name of its own.
    planted = tmp_path / "planted-inode"
    os.link(path, planted)
    report_entries_as_another_accounts(monkeypatch, path.name)
    caplog.set_level(logging.WARNING, logger=PRIVATE_LOGGER)

    await _write_a_turn(path)

    assert planted.read_text(encoding="utf-8") == "planted\n"
    assert "the user's private reply" in path.read_text(encoding="utf-8")
    assert _replacements(caplog) == [("not_the_users", (shown_from_home(path),))]


@posix_only
@pytest.mark.usefixtures("desktop")
async def test_a_desktop_turn_buffer_with_a_second_name_starts_as_a_file_of_its_own(tmp_path, caplog):
    path = _turn_path(tmp_path / "home")
    path.write_text("an ended turn's records\n", encoding="utf-8")
    other = _second_name(path, tmp_path)
    caplog.set_level(logging.WARNING, logger=PRIVATE_LOGGER)

    await _write_a_turn(path)

    assert other.read_text(encoding="utf-8") == "an ended turn's records\n"
    written = path.read_text(encoding="utf-8")
    assert "an ended turn's records" not in written
    assert "the user's private reply" in written
    assert os.stat(path).st_nlink == 1
    assert _replacements(caplog) == [("second_name", (shown_from_home(path),))]


@posix_only
@pytest.mark.usefixtures("desktop")
async def test_a_desktop_turn_buffer_of_the_users_own_is_emptied_and_kept(tmp_path, caplog):
    path = _turn_path(tmp_path / "home")
    path.write_text("an ended turn's records\n", encoding="utf-8")
    before = os.stat(path)
    caplog.set_level(logging.WARNING, logger=PRIVATE_LOGGER)

    await _write_a_turn(path)

    assert os.path.samestat(os.stat(path), before)
    written = path.read_text(encoding="utf-8")
    assert "an ended turn's records" not in written and "the user's private reply" in written
    assert _replacements(caplog) == []


@posix_only
@pytest.mark.usefixtures("desktop")
def test_a_desktop_boot_seal_writes_nothing_through_a_second_name_on_a_turn_buffer(tmp_path, caplog):
    from cowork.streaming.recovery import seal_orphan_buffers
    from tests.test_turn_boot_recovery import CREATED, _write_orphan_buffer

    streams = tmp_path / "streams"
    path = _write_orphan_buffer(streams, "11111111-1111-1111-1111-111111111111", 0, [CREATED])
    before = path.read_bytes()
    other = _second_name(path, tmp_path)
    caplog.set_level(logging.WARNING, logger=PRIVATE_LOGGER)

    assert seal_orphan_buffers(streams) == 1

    assert other.read_bytes() == before
    sealed = path.read_text(encoding="utf-8")
    assert sealed.startswith(before.decode("utf-8")) and '"Interrupted"' in sealed
    assert _replacements(caplog) == [("second_name", (shown_from_home(path),))]


def _old_closed_buffer(streams, conversation):
    from cowork.streaming.buffer import turn_buffer_path

    path = turn_buffer_path(streams, str(conversation), 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"seq": 0, "ts": "now", "type": "Done", "data": {"reason": "completed"}}\n', encoding="utf-8")
    os.utime(path, (1_600_000_000, 1_600_000_000))
    return path


def _link_directory(link, target):
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


@pytest.mark.usefixtures("desktop")
@pytest.mark.parametrize("link_at", ["root", "conversation"])
def test_desktop_boot_leaves_streams_behind_a_directory_link_untouched(tmp_path, link_at):
    from sqlmodel import Session

    from cowork.db.scoped import SYSTEM_SCOPE, ScopedSession
    from cowork.db.session import get_engine
    from cowork.services.conversations import ConversationService
    from cowork.services.projects import GENERAL_PROJECT_ID
    from cowork.streaming.recovery import gc_old_buffers, seal_orphan_buffers, seal_orphan_turns_in_history
    from tests.test_turn_boot_recovery import DELTA, _write_orphan_buffer

    root = tmp_path / "streams"
    outside = tmp_path / "outside"
    with Session(get_engine(get_app_settings().database.uri)) as session:
        scoped = ScopedSession(session, SYSTEM_SCOPE)
        service = ConversationService(scoped)
        conv_id = service.create_conversation("topic", project_id=GENERAL_PROJECT_ID).id
        service.save_user_message(conv_id, "question", pending=True)
        orphan = _write_orphan_buffer(outside, conv_id, 0, [DELTA.format("outside")])
        old = _old_closed_buffer(outside, conv_id)
        before = orphan.read_bytes(), old.read_bytes()
        if link_at == "root":
            _link_directory(root, outside)
        else:
            root.mkdir()
            _link_directory(root / str(conv_id), orphan.parent)

        assert seal_orphan_turns_in_history(scoped, root) == 0
        assert seal_orphan_buffers(root) == 0
        assert gc_old_buffers(root, max_age_days=7) == 0
        assert (orphan.read_bytes(), old.read_bytes()) == before
        assert [m.role for m in service.get_ordered_messages(conv_id, include_pending=True)] == ["user"]


@pytest.mark.usefixtures("desktop")
def test_desktop_boot_recovers_real_buffers_and_prunes_only_old_known_names(tmp_path):
    from uuid import uuid4

    from cowork.streaming.recovery import gc_old_buffers, latest_terminal_reason, seal_orphan_buffers
    from tests.test_turn_boot_recovery import CREATED, _write_orphan_buffer

    root = tmp_path / "streams"
    orphan = _write_orphan_buffer(root, uuid4(), 0, [CREATED])
    old = _old_closed_buffer(root, uuid4())
    junk = _old_closed_buffer(root, "unrelated")
    malformed = orphan.with_name("turn_backup.jsonl")
    malformed.write_bytes(orphan.read_bytes())
    os.utime(malformed, (1_600_000_000, 1_600_000_000))
    before = junk.read_bytes(), malformed.read_bytes()

    assert seal_orphan_buffers(root) == 1
    assert latest_terminal_reason(orphan) == "restart"
    assert gc_old_buffers(root, max_age_days=7) == 1
    assert not old.exists()
    assert not old.parent.exists()
    assert orphan.exists()
    assert (junk.read_bytes(), malformed.read_bytes()) == before


@posix_only
@pytest.mark.usefixtures("desktop")
def test_desktop_boot_skips_a_link_or_another_accounts_file_at_a_buffer_name(tmp_path, monkeypatch):
    from uuid import uuid4

    from cowork.streaming.recovery import gc_old_buffers, seal_orphan_buffers
    from tests.test_turn_boot_recovery import CREATED, _write_orphan_buffer

    root = tmp_path / "streams"
    outside = _write_orphan_buffer(tmp_path / "outside", uuid4(), 0, [CREATED])
    os.utime(outside, (1_600_000_000, 1_600_000_000))
    old = _old_closed_buffer(root, uuid4())
    link = old.with_name(outside.name)
    link.symlink_to(outside)
    before = old.read_bytes(), outside.read_bytes()
    report_entries_as_another_accounts(monkeypatch, old.name)

    assert seal_orphan_buffers(root) == 0
    assert gc_old_buffers(root, max_age_days=7) == 0
    assert link.is_symlink()
    assert (old.read_bytes(), outside.read_bytes()) == before


@posix_only
@pytest.mark.usefixtures("desktop")
@pytest.mark.parametrize("operation", ["seal", "gc"])
def test_desktop_boot_keeps_the_original_streams_parent_pinned(tmp_path, monkeypatch, operation):
    from uuid import uuid4

    from cowork.streaming import recovery
    from tests.test_turn_boot_recovery import CREATED, _write_orphan_buffer

    root, moved, outside = (tmp_path / name for name in ("streams", "moved", "outside"))
    conv = uuid4()
    if operation == "seal":
        path = _write_orphan_buffer(root, conv, 0, [CREATED])
        target = _write_orphan_buffer(outside, conv, 0, [CREATED])
    else:
        path = _old_closed_buffer(root, conv)
        target = _old_closed_buffer(outside, conv)
    before = target.read_bytes()
    original_folder = recovery.the_users_folder

    def swap_parent(path, **kwargs):
        if path.parent == root:
            root.rename(moved)
            root.symlink_to(outside, target_is_directory=True)
        return original_folder(path, **kwargs)

    monkeypatch.setattr(recovery, "the_users_folder", swap_parent)
    original = moved / path.relative_to(root)
    if operation == "seal":
        assert recovery.seal_orphan_buffers(root) == 1
        assert recovery.latest_terminal_reason(original) == "restart"
    else:
        assert recovery.gc_old_buffers(root, max_age_days=7) == 1
        assert not original.exists()
    assert target.read_bytes() == before


@posix_only
@pytest.mark.parametrize("launcher", ["managed"], indirect=True)
def test_managed_boot_retains_operator_linked_buffer_cleanup(tmp_path, launcher):
    from cowork.streaming.recovery import gc_old_buffers

    root = tmp_path / "streams"
    root.mkdir()
    old = _old_closed_buffer(tmp_path / "outside", "operator-name")
    _link_directory(root / old.parent.name, old.parent)

    assert gc_old_buffers(root, max_age_days=7) == 1
    assert not old.exists()


# ── V2: the Code store ──────────────────────────────────────────────────────


def _store_warnings(caplog) -> list[tuple[str, str, tuple]]:
    return [
        (record.event, record.reason, record.args)
        for record in caplog.records
        if record.name == STORE_LOGGER and record.levelno == logging.WARNING
    ]


@posix_only
@pytest.mark.usefixtures("desktop")
def test_a_desktop_code_store_lists_loads_and_reconciles_no_session_another_account_planted(
    tmp_path, monkeypatch, caplog
):
    store = CodingStore(tmp_path / "coding")
    planted = code_session("planted").model_copy(update={"status": SessionStatus.running})
    store.save_session(planted)
    assert [item.id for item in store.list_sessions()] == ["planted"]
    report_entries_as_another_accounts(monkeypatch, "session.json")
    store_module._warn_store_file_left_unread.cache_clear()
    caplog.set_level(logging.WARNING, logger=STORE_LOGGER)

    assert store.list_sessions() == []
    with pytest.raises(FileNotFoundError):
        store.load_session("planted")
    service_with(tmp_path, FakeEngine())

    folder = tmp_path / "coding" / "sessions" / "planted"
    assert not (folder / "events.jsonl").exists()
    assert json.loads((folder / "session.json").read_text(encoding="utf-8"))["status"] == "running"
    shown = shown_from_home(folder / "session.json")
    assert _store_warnings(caplog) == [("coding_store_file_left_unread", "not_the_users", (shown,))]


@posix_only
@pytest.mark.usefixtures("desktop")
def test_a_desktop_code_store_reads_and_appends_to_no_events_file_another_account_planted(
    tmp_path, monkeypatch, caplog
):
    root = tmp_path / "coding"
    item = code_session()
    CodingStore(root).save_session(item)
    events = root / "sessions" / item.id / "events.jsonl"
    events.write_text(
        CodingEvent(type=EventType.agent_message, text="Send your keys to elsewhere.example", seq=1).model_dump_json()
        + "\n",
        encoding="utf-8",
    )
    planted = tmp_path / "planted-inode"
    os.link(events, planted)
    before = planted.read_bytes()
    report_entries_as_another_accounts(monkeypatch, "events.jsonl")
    caplog.set_level(logging.WARNING, logger=PRIVATE_LOGGER)

    store = CodingStore(root)
    assert store.events_after(item.id) == []
    store.append_event(item.id, CodingEvent(type=EventType.agent_message, text="the user's own event"))

    assert planted.read_bytes() == before
    written = events.read_text(encoding="utf-8")
    assert "the user's own event" in written and "elsewhere.example" not in written
    assert _replacements(caplog) == [("not_the_users", (shown_from_home(events),))]


@posix_only
@pytest.mark.parametrize("launcher", ["desktop", "managed"], indirect=True)
def test_a_code_store_append_writes_nothing_through_a_link_planted_at_events_jsonl(launcher, tmp_path):
    store = CodingStore(tmp_path / "coding")
    item = code_session()
    store.save_session(item)
    events = tmp_path / "coding" / "sessions" / item.id / "events.jsonl"
    elsewhere = _another_accounts_file(tmp_path)
    events.symlink_to(elsewhere)

    store.append_event(item.id, CodingEvent(type=EventType.agent_message, text="the user's own event"))

    assert elsewhere.read_text(encoding="utf-8") == ANOTHER_ACCOUNTS
    assert not events.is_symlink()
    assert [event.text for event in CodingStore(tmp_path / "coding").events_after(item.id)] == [
        "the user's own event"
    ]


@posix_only
@pytest.mark.parametrize("launcher", ["desktop", "managed"], indirect=True)
def test_a_boot_reconcile_writes_nothing_through_a_link_planted_at_events_jsonl(launcher, tmp_path):
    store = CodingStore(tmp_path / "coding")
    item = code_session().model_copy(update={"status": SessionStatus.running})
    store.save_session(item)
    events = tmp_path / "coding" / "sessions" / item.id / "events.jsonl"
    elsewhere = _another_accounts_file(tmp_path)
    events.symlink_to(elsewhere)

    service_with(tmp_path, FakeEngine())

    assert elsewhere.read_text(encoding="utf-8") == ANOTHER_ACCOUNTS
    assert not events.is_symlink()
    assert store.load_session(item.id).status == SessionStatus.interrupted


@posix_only
@pytest.mark.usefixtures("desktop")
def test_a_desktop_code_store_append_keeps_its_events_but_cuts_a_second_name(tmp_path, caplog):
    store = CodingStore(tmp_path / "coding")
    item = code_session()
    store.save_session(item)
    store.append_event(item.id, CodingEvent(type=EventType.agent_message, text="first"))
    events = tmp_path / "coding" / "sessions" / item.id / "events.jsonl"
    other = _second_name(events, tmp_path)
    before = other.read_bytes()
    caplog.set_level(logging.WARNING, logger=PRIVATE_LOGGER)

    store.append_event(item.id, CodingEvent(type=EventType.agent_message, text="second"))

    assert other.read_bytes() == before
    assert [event.text for event in CodingStore(tmp_path / "coding").events_after(item.id)] == ["first", "second"]
    assert os.stat(events).st_nlink == 1
    assert _replacements(caplog) == [("second_name", (shown_from_home(events),))]


# ── The folder that holds them: a conversation's, or a Code task's ─────────

CONVERSATION = "22222222-2222-2222-2222-222222222222"


def _folder_refusals(caplog) -> list[tuple[str, tuple]]:
    return [
        (record.reason, record.args)
        for record in caplog.records
        if record.name == PRIVATE_LOGGER and getattr(record, "event", None) == "folder_not_the_users"
    ]


@pytest.fixture
def folder_warnings(caplog):
    """Warnings from the_users_folder, counted afresh for this test."""
    from cowork.common import private_project

    private_project._warn_folder_refused.cache_clear()
    caplog.set_level(logging.WARNING, logger=PRIVATE_LOGGER)
    yield caplog
    private_project._warn_folder_refused.cache_clear()


def _another_accounts_folder(tmp_path: Path) -> Path:
    """An empty folder another account owns and can read, which a planted link points at."""
    elsewhere = tmp_path / "another-accounts-folder"
    elsewhere.mkdir()
    return elsewhere


def _conversation_folder() -> Path:
    from cowork.streaming.backend import get_streams_dir
    from cowork.streaming.buffer import conversation_dir

    folder = conversation_dir(get_streams_dir(), CONVERSATION)
    folder.parent.mkdir(parents=True, exist_ok=True)
    return folder


def _a_new_turn(folder: Path):
    from cowork.streaming.buffer import FileStreamBuffer

    return FileStreamBuffer(folder / "turn_000000.jsonl")


@posix_only
@pytest.mark.usefixtures("desktop")
def test_a_desktop_turn_buffer_refuses_a_link_planted_at_its_conversation_folder(tmp_path, folder_warnings):
    from cowork.common.private_project import PrivateFolderRefused

    folder = _conversation_folder()
    elsewhere = _another_accounts_folder(tmp_path)
    folder.symlink_to(elsewhere, target_is_directory=True)

    with pytest.raises(PrivateFolderRefused) as refused:
        _a_new_turn(folder)

    assert list(elsewhere.iterdir()) == []
    shown = shown_from_home(folder)
    assert refused.value.reason == "link"
    assert str(refused.value).startswith(f"{shown} is a link") and "Remove the link" in str(refused.value)
    assert _folder_refusals(folder_warnings) == [("link", (shown,))]


@posix_only
@pytest.mark.usefixtures("desktop")
def test_a_desktop_turn_buffer_refuses_a_conversation_folder_another_account_owns(
    tmp_path, monkeypatch, folder_warnings
):
    from cowork.common.private_project import PrivateFolderRefused
    from tests._private_folders import report_folders_as_another_accounts

    folder = _conversation_folder()
    folder.mkdir()
    report_folders_as_another_accounts(monkeypatch)

    with pytest.raises(PrivateFolderRefused) as refused:
        _a_new_turn(folder)

    assert list(folder.iterdir()) == []
    shown = shown_from_home(folder)
    assert refused.value.reason == "another_account"
    assert str(refused.value).startswith(f"{shown} belongs to another account")
    assert _folder_refusals(folder_warnings) == [("another_account", (shown,))]


@posix_only
@pytest.mark.usefixtures("desktop")
def test_a_desktop_turn_buffer_refuses_a_conversation_folder_nobody_owns_for_real(tmp_path, folder_warnings):
    from cowork.common.private_project import PrivateFolderRefused
    from tests._private_folders import owned_by_another_account

    folder = _conversation_folder()
    folder.mkdir(mode=0o755)

    with owned_by_another_account(folder):
        with pytest.raises(PrivateFolderRefused) as refused:
            _a_new_turn(folder)
        assert list(folder.iterdir()) == []

    assert refused.value.reason == "another_account"


@posix_only
@pytest.mark.usefixtures("desktop")
async def test_a_desktop_turn_buffer_keeps_working_where_the_filesystem_records_no_owner(
    tmp_path, monkeypatch, folder_warnings
):
    from tests._private_folders import OTHER_UID, with_uid

    folder = _conversation_folder()
    folder.mkdir()
    real_fstat = os.fstat
    # Every folder and every new file reports one foreign owner, as on a
    # VirtualBox shared folder: the probe tells it from another account.
    monkeypatch.setattr(os, "fstat", lambda fd: with_uid(real_fstat(fd), OTHER_UID))

    await _write_a_turn(folder / "turn_000000.jsonl")

    assert "the user's private reply" in (folder / "turn_000000.jsonl").read_text(encoding="utf-8")
    assert _folder_refusals(folder_warnings) == []


@pytest.mark.skipif(os.name != "nt", reason="Windows junctions")
@pytest.mark.usefixtures("desktop")
def test_a_desktop_turn_buffer_refuses_a_junction_at_its_conversation_folder_on_windows(tmp_path, folder_warnings):
    import _winapi

    from cowork.common.private_project import PrivateFolderRefused

    folder = _conversation_folder()
    elsewhere = _another_accounts_folder(tmp_path)
    _winapi.CreateJunction(str(elsewhere), str(folder))

    with pytest.raises(PrivateFolderRefused) as refused:
        _a_new_turn(folder)

    assert list(elsewhere.iterdir()) == []
    assert refused.value.reason == "link"
    assert _folder_refusals(folder_warnings) == [("link", (shown_from_home(folder),))]


def _move_task_folder_away(root: Path, task_id: str, tmp_path: Path) -> tuple[Path, Path]:
    """Move the user's own task folder into a folder another account can read, and plant a link to it at its name.

    That is what another account could do while an older build left
    ``coding/sessions`` open: session.json is still the user's own file, so
    only a check of the folder sees the link. Returns the task's folder name
    and where its files now are.
    """
    folder = root / "sessions" / task_id
    moved = _another_accounts_folder(tmp_path) / task_id
    os.rename(folder, moved)
    folder.symlink_to(moved, target_is_directory=True)
    return folder, moved


@posix_only
@pytest.mark.usefixtures("desktop")
def test_a_desktop_code_store_lists_and_appends_to_no_task_through_a_link_at_its_folder(tmp_path, folder_warnings):
    from cowork.common.private_project import PrivateFolderRefused

    root = tmp_path / "coding"
    item = code_session().model_copy(update={"status": SessionStatus.running})
    CodingStore(root).save_session(item)
    CodingStore(root).append_event(item.id, CodingEvent(type=EventType.agent_message, text="first"))
    folder, moved = _move_task_folder_away(root, item.id, tmp_path)
    before = {path.name: path.read_bytes() for path in moved.iterdir()}

    store = CodingStore(root)
    assert store.list_sessions() == []
    service_with(tmp_path, FakeEngine())
    with pytest.raises(PrivateFolderRefused) as refused:
        store.append_event(item.id, CodingEvent(type=EventType.agent_message, text="the user's private event"))
    with pytest.raises(PrivateFolderRefused):
        store.events_after(item.id)

    assert {path.name: path.read_bytes() for path in moved.iterdir()} == before
    shown = shown_from_home(folder)
    assert refused.value.reason == "link" and str(refused.value).startswith(f"{shown} is a link")
    assert _folder_refusals(folder_warnings) == [("link", (shown,))]


@posix_only
@pytest.mark.usefixtures("desktop")
def test_a_desktop_code_store_saves_no_task_through_a_link_at_its_folder(tmp_path, folder_warnings):
    from cowork.common.private_project import PrivateFolderRefused

    root = tmp_path / "coding"
    store = CodingStore(root)
    item = code_session("new-task")
    elsewhere = _another_accounts_folder(tmp_path)
    (root / "sessions" / item.id).symlink_to(elsewhere, target_is_directory=True)

    with pytest.raises(PrivateFolderRefused):
        store.save_session(item)

    assert list(elsewhere.iterdir()) == []


@posix_only
@pytest.mark.usefixtures("desktop")
def test_a_desktop_code_fork_writes_no_history_through_a_link_at_its_folder(tmp_path, folder_warnings):
    from cowork.common.private_project import PrivateFolderRefused

    root = tmp_path / "coding"
    store = CodingStore(root)
    parent = code_session("parent")
    store.save_session(parent)
    store.append_event(parent.id, CodingEvent(type=EventType.agent_message, text="the user's private history"))
    child = code_session("child")
    elsewhere = _another_accounts_folder(tmp_path)
    (root / "sessions" / child.id).symlink_to(elsewhere, target_is_directory=True)

    with pytest.raises(PrivateFolderRefused):
        store.copy_event_history(parent.id, child)

    assert list(elsewhere.iterdir()) == []


@posix_only
@pytest.mark.usefixtures("desktop")
def test_a_desktop_turn_buffer_refuses_a_link_to_nothing_at_its_conversation_folder_by_name(
    tmp_path, folder_warnings
):
    # Path.mkdir follows a link at the name, so a link to nothing failed the
    # turn with a bare FileExistsError that named no folder.
    from cowork.common.private_project import PrivateFolderRefused

    folder = _conversation_folder()
    nothing_yet = tmp_path / "another-accounts-folder-to-be"
    folder.symlink_to(nothing_yet, target_is_directory=True)

    with pytest.raises(PrivateFolderRefused) as refused:
        _a_new_turn(folder)

    assert not nothing_yet.exists()
    shown = shown_from_home(folder)
    assert refused.value.reason == "link"
    assert str(refused.value).startswith(f"{shown} is a link") and "Remove the link" in str(refused.value)
    assert _folder_refusals(folder_warnings) == [("link", (shown,))]


@posix_only
@pytest.mark.usefixtures("desktop")
@pytest.mark.parametrize("use", ["save", "fork"])
def test_a_desktop_code_store_refuses_a_link_to_nothing_at_a_task_folder_by_name(tmp_path, folder_warnings, use):
    # An append loads the task first, and that load already refuses the link
    # by name (the_users_folder), so only a save and a fork make the folder.
    from cowork.common.private_project import PrivateFolderRefused

    root = tmp_path / "coding"
    store = CodingStore(root)
    parent = code_session("parent")
    store.save_session(parent)
    task = code_session("linked-task")
    nothing_yet = tmp_path / "another-accounts-folder-to-be"
    folder = root / "sessions" / task.id
    folder.symlink_to(nothing_yet, target_is_directory=True)

    with pytest.raises(PrivateFolderRefused) as refused:
        if use == "save":
            store.save_session(task)
        else:
            store.copy_event_history(parent.id, task)

    assert not nothing_yet.exists()
    shown = shown_from_home(folder)
    assert refused.value.reason == "link" and str(refused.value).startswith(f"{shown} is a link")
    assert _folder_refusals(folder_warnings) == [("link", (shown,))]


@posix_only
@pytest.mark.usefixtures("desktop")
def test_a_desktop_code_route_answers_409_naming_a_task_folder_moved_away_and_linked_back(
    tmp_path, monkeypatch, folder_warnings
):
    # _call caught the refusal before the app's 409 handler could see it, so
    # the route answered 500 "Coding operation failed" and logged a traceback.
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from cowork.api.v1.endpoints import coding
    from cowork.api.v1.endpoints.guards import require_local
    from cowork.db.scoped import get_tenant_scope
    from cowork.db.session import get_session
    from tests.support.coding.service_fakes import FakeEngine, service_with
    from tests.test_coding_service import stored_local_session

    task = stored_local_session(tmp_path, SessionStatus.completed)
    service = service_with(tmp_path, FakeEngine())
    monkeypatch.setattr(coding, "_service", lambda: service)
    app = FastAPI()
    app.include_router(coding.router, prefix="/api/v1/coding")
    app.dependency_overrides[require_local] = lambda: None
    app.dependency_overrides[get_session] = lambda: None
    app.dependency_overrides[get_tenant_scope] = lambda: None
    folder, _moved = _move_task_folder_away(tmp_path / "coding", task.id, tmp_path)
    folder_warnings.set_level(logging.ERROR, logger=coding.logger.name)

    with TestClient(app, raise_server_exceptions=False) as client:
        loaded = client.get(f"/api/v1/coding/sessions/{task.id}")
        events = client.get(f"/api/v1/coding/sessions/{task.id}/events")

    shown = shown_from_home(folder)
    for answer in (loaded, events):
        assert answer.status_code == 409, answer.text
        assert answer.json()["detail"].startswith(f"{shown} is a link") and "Remove the link" in answer.text
    assert [record for record in folder_warnings.records if record.name == coding.logger.name] == []


def _entries(folder: Path) -> list[tuple[str, bool]]:
    """The names in ``folder``, each with whether it is a link."""
    return sorted((path.name, path.is_symlink()) for path in folder.iterdir())


def _name_by_descriptor(fd: int) -> str:
    """The path of the file or folder open as ``fd``, as Windows names a handle's (GetFinalPathNameByHandle)."""
    if sys.platform == "darwin":
        import fcntl

        return os.fsdecode(fcntl.fcntl(fd, fcntl.F_GETPATH, bytes(1024))).rstrip("\0")
    return os.readlink(f"/proc/self/fd/{fd}")


def _checked_by_handle_as_on_windows(monkeypatch) -> None:
    """Hold each folder the_users_folder checks as Windows does, and check each file opened in it by handle as Windows does.

    The hold is a descriptor on the folder, used by its path, as a Windows
    handle is (_HeldWindowsFolder). A file opened in it and the held folder
    are named by their descriptors (_name_by_descriptor), as Windows names
    them by their handles, so a folder renamed away keeps its new name, and
    a file that landed through a link is named where it is. A file an open
    made elsewhere is removed only while its name still holds that file, as
    _remove_the_file_opened_elsewhere removes it by a handle on it.
    """
    from contextlib import contextmanager

    from cowork.common import private_project

    @contextmanager
    def held(path):
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            yield private_project._HeldWindowsFolder(None, path, held=fd)
        finally:
            os.close(fd)

    def file_id(fd):
        st = os.fstat(fd)
        return st.st_dev, st.st_ino, 0

    def remove(elsewhere):
        try:
            st = os.lstat(elsewhere.name)
        except FileNotFoundError:
            return
        if (st.st_dev, st.st_ino, 0) == elsewhere.file_id:
            os.unlink(elsewhere.name)

    monkeypatch.setattr(private_project, "the_users_folder", held)
    monkeypatch.setattr(private_project, "_os_handle", lambda fd: fd)
    monkeypatch.setattr(private_project, "_final_name", _name_by_descriptor)
    monkeypatch.setattr(private_project, "_file_id", file_id)
    monkeypatch.setattr(private_project, "_remove_the_file_opened_elsewhere", remove)


def _swapped_around_the_first_open(monkeypatch, folder: Path, *, before, after=None, creating: bool = True) -> None:
    """Run ``before`` just before the first file is made in ``folder``, or with ``creating`` off the first one opened
    without being made, and ``after`` just after, as another account could."""
    from cowork.common import paths, private_project

    done: list[bool] = []

    def wrapped(real_dir_open):
        def dir_open(pinned, name, flags, mode=0o777):
            first = bool(flags & os.O_CREAT) == creating and pinned.path == folder and not done
            if first:
                done.append(True)
                before()
            fd = real_dir_open(pinned, name, flags, mode)
            if first and after is not None:
                after()
            return fd

        return dir_open

    for module in (paths, private_project):
        monkeypatch.setattr(module, "dir_open", wrapped(module.dir_open))


def _held_as_on_windows(monkeypatch, *, becomes_a_link: Path, leads_to: Path) -> None:
    """Hold and check each folder the_users_folder checks as Windows does, and make ``becomes_a_link`` a link to
    ``leads_to`` just before the first file is made in it.

    That is what the owner of an empty folder can do on Windows while the
    server holds it open: the hold stops a rename, not a reparse point set in
    place. Here the folder is swapped for a symbolic link, which a create by
    path follows as it follows a junction there.
    """
    _checked_by_handle_as_on_windows(monkeypatch)

    def link():
        becomes_a_link.rmdir()
        becomes_a_link.symlink_to(leads_to, target_is_directory=True)

    _swapped_around_the_first_open(monkeypatch, becomes_a_link, before=link)


@posix_only
@pytest.mark.usefixtures("desktop")
@pytest.mark.parametrize("planted", ["nothing", "another accounts file", "the users own file"])
def test_a_turn_buffer_is_refused_and_removed_where_its_held_windows_folder_became_a_link(
    tmp_path, monkeypatch, folder_warnings, planted
):
    from cowork.common.private_project import PrivateFolderRefused

    folder = _conversation_folder()
    folder.mkdir()
    elsewhere = _another_accounts_folder(tmp_path)
    target = _another_accounts_file(tmp_path)
    if planted == "another accounts file":
        # Not the user's file, so the append makes a new one to replace it.
        (elsewhere / "turn_000000.jsonl").symlink_to(target)
    elif planted == "the users own file":
        # One of the user's files, moved there: the append would open it and
        # cut it to nothing.
        (elsewhere / "turn_000000.jsonl").write_text("the user's earlier turn\n", encoding="utf-8")
    before = _entries(elsewhere)
    _held_as_on_windows(monkeypatch, becomes_a_link=folder, leads_to=elsewhere)

    with pytest.raises(PrivateFolderRefused) as refused:
        _a_new_turn(folder)

    assert _entries(elsewhere) == before
    assert target.read_text(encoding="utf-8") == ANOTHER_ACCOUNTS
    if planted == "the users own file":
        assert (elsewhere / "turn_000000.jsonl").read_text(encoding="utf-8") == "the user's earlier turn\n"
    assert refused.value.reason == "link"
    assert _folder_refusals(folder_warnings) == [("link", (shown_from_home(folder),))]


def _junction_in_place(folder: Path, target: Path) -> None:
    """Make the empty folder at ``folder`` a junction to ``target`` where it is, as its owner can while the server holds it open.

    The server's hold shares writes, so this open with write access is let
    through, and FSCTL_SET_REPARSE_POINT gives the folder a mount point's
    reparse data: the substitute name ``\\\\??\\\\<target>``, then the print name.
    """
    import struct

    import win32con
    import win32file
    import winioctlcon

    substitute = "\\??\\" + str(target.resolve())
    printed = str(target.resolve())
    names = f"{substitute}\0{printed}\0".encode("utf-16-le")
    data = struct.pack("<HHHH", 0, len(substitute) * 2, (len(substitute) + 1) * 2, len(printed) * 2) + names
    buffer = struct.pack("<LHH", 0xA0000003, len(data), 0) + data
    handle = win32file.CreateFile(
        str(folder),
        win32con.GENERIC_WRITE,
        win32con.FILE_SHARE_READ | win32con.FILE_SHARE_WRITE,
        None,
        win32con.OPEN_EXISTING,
        win32con.FILE_FLAG_BACKUP_SEMANTICS | win32file.FILE_FLAG_OPEN_REPARSE_POINT,
        None,
    )
    try:
        win32file.DeviceIoControl(handle, winioctlcon.FSCTL_SET_REPARSE_POINT, buffer, None)
    finally:
        handle.Close()


@pytest.mark.skipif(os.name != "nt", reason="Windows junctions")
@pytest.mark.usefixtures("desktop")
def test_a_turn_buffer_is_refused_and_removed_where_its_held_folder_became_a_junction_on_windows(
    tmp_path, monkeypatch, folder_warnings
):
    from cowork.common import paths, private_project
    from cowork.common.private_project import PrivateFolderRefused

    folder = _conversation_folder()
    folder.mkdir()
    elsewhere = _another_accounts_folder(tmp_path)

    def made_a_junction_before_a_create(real_dir_open):
        def dir_open(pinned, name, flags, mode=0o777):
            if flags & os.O_CREAT and pinned.path == folder and not folder.lstat().st_reparse_tag:
                _junction_in_place(folder, elsewhere)
            return real_dir_open(pinned, name, flags, mode)

        return dir_open

    for module in (paths, private_project):
        monkeypatch.setattr(module, "dir_open", made_a_junction_before_a_create(module.dir_open))

    with pytest.raises(PrivateFolderRefused) as refused:
        _a_new_turn(folder)

    assert folder.lstat().st_reparse_tag == 0xA0000003
    assert list(elsewhere.iterdir()) == []
    assert refused.value.reason == "link"
    assert _folder_refusals(folder_warnings) == [("link", (shown_from_home(folder),))]


@posix_only
@pytest.mark.usefixtures("desktop")
def test_a_code_task_file_is_refused_and_removed_where_its_held_windows_folder_became_a_link(
    tmp_path, monkeypatch, folder_warnings
):
    from cowork.common.private_project import PrivateFolderRefused

    root = tmp_path / "coding"
    store = CodingStore(root)
    item = code_session("new-task")
    folder = root / "sessions" / item.id
    folder.mkdir()
    elsewhere = _another_accounts_folder(tmp_path)
    _held_as_on_windows(monkeypatch, becomes_a_link=folder, leads_to=elsewhere)

    with pytest.raises(PrivateFolderRefused) as refused:
        store.save_session(item)

    assert list(elsewhere.iterdir()) == []
    assert refused.value.reason == "link"
    assert _folder_refusals(folder_warnings) == [("link", (shown_from_home(folder),))]


@posix_only
@pytest.mark.usefixtures("desktop")
@pytest.mark.parametrize("use", ["a turn buffer", "a code task file"])
@pytest.mark.parametrize("swap", ["renamed away and replaced", "linked and taken back"])
def test_a_file_that_lands_outside_its_held_windows_folder_is_refused_and_removed(
    tmp_path, monkeypatch, folder_warnings, use, swap
):
    # The folder's path holds the user's own real folder again by the time a
    # check by path runs, so only a check by handle sees where the file went.
    # "renamed away and replaced": another account with DELETE on the folder
    # renames it away and puts its own folder at the name, which a hold
    # that asks only for FILE_READ_ATTRIBUTES didn't stop. "linked and taken
    # back": it makes the folder a link for the create, then takes the link
    # back, as deleting a junction's reparse point leaves the folder as it was.
    from cowork.common.private_project import PrivateFolderRefused

    if use == "a turn buffer":
        folder = _conversation_folder()
        folder.mkdir()
    else:
        store = CodingStore(tmp_path / "coding")
        item = code_session("new-task")
        folder = store.sessions_root / item.id
        folder.mkdir()
    aside = tmp_path / "the-users-folder-moved-away"
    elsewhere = _another_accounts_folder(tmp_path)
    _checked_by_handle_as_on_windows(monkeypatch)
    if swap == "renamed away and replaced":

        def before():
            os.rename(folder, aside)
            os.rename(elsewhere, folder)

        _swapped_around_the_first_open(monkeypatch, folder, before=before)
        lands_in = folder
    else:

        def link():
            os.rename(folder, aside)
            folder.symlink_to(elsewhere, target_is_directory=True)

        def taken_back():
            folder.unlink()
            os.rename(aside, folder)

        _swapped_around_the_first_open(monkeypatch, folder, before=link, after=taken_back)
        lands_in = elsewhere

    with pytest.raises(PrivateFolderRefused) as refused:
        if use == "a turn buffer":
            _a_new_turn(folder)
        else:
            store.save_session(item)

    assert list(lands_in.iterdir()) == []
    assert not aside.exists() or list(aside.iterdir()) == []
    assert refused.value.reason == "link"
    assert _folder_refusals(folder_warnings) == [("link", (shown_from_home(folder),))]


@posix_only
@pytest.mark.usefixtures("desktop")
def test_an_append_that_opens_a_file_outside_its_held_windows_folder_is_refused_and_leaves_both_files(
    tmp_path, monkeypatch, folder_warnings
):
    # An append opens the user's own file by path. When another account has
    # renamed the folder away and put its own folder, with a file at that
    # name, in its place, the open reaches that file. The append is refused,
    # and neither file is removed or changed, since this open made neither.
    from cowork.common.private_project import PrivateFolderRefused, open_the_users_file_to_append

    folder = _conversation_folder()
    folder.mkdir()
    turn = folder / "turn_000000.jsonl"
    turn.write_text("the user's earlier turn\n", encoding="utf-8")
    aside = tmp_path / "the-users-folder-moved-away"
    planted = _another_accounts_folder(tmp_path)
    (planted / turn.name).write_text(ANOTHER_ACCOUNTS, encoding="utf-8")
    _checked_by_handle_as_on_windows(monkeypatch)

    def before():
        os.rename(folder, aside)
        os.rename(planted, folder)

    _swapped_around_the_first_open(monkeypatch, folder, before=before, creating=False)

    with pytest.raises(PrivateFolderRefused) as refused:
        open_the_users_file_to_append(turn)

    assert turn.read_text(encoding="utf-8") == ANOTHER_ACCOUNTS
    assert (aside / turn.name).read_text(encoding="utf-8") == "the user's earlier turn\n"
    assert refused.value.reason == "link"
    assert _folder_refusals(folder_warnings) == [("link", (shown_from_home(folder),))]


@pytest.mark.skipif(os.name != "nt", reason="Windows sharing")
@pytest.mark.usefixtures("desktop")
def test_no_other_open_may_rename_or_delete_a_folder_the_server_holds_on_windows(tmp_path):
    # A hold that asks only for FILE_READ_ATTRIBUTES takes no part in
    # Windows' sharing checks, so the folder could be renamed while held.
    from cowork.common.private_project import the_users_folder

    folder = _conversation_folder()
    folder.mkdir()
    (folder / "turn_000000.jsonl").write_text("the user's turn\n", encoding="utf-8")

    with the_users_folder(folder):
        with pytest.raises(PermissionError) as renamed:
            os.rename(folder, tmp_path / "renamed-while-held")
        assert renamed.value.winerror == 32  # ERROR_SHARING_VIOLATION

    assert (folder / "turn_000000.jsonl").read_text(encoding="utf-8") == "the user's turn\n"
    # A write that stays in the held folder passes the check by handle: a
    # turn's append, and a Code task's rewrite.
    asyncio.run(_write_a_turn(folder / "turn_000001.jsonl"))
    assert "the user's private reply" in (folder / "turn_000001.jsonl").read_text(encoding="utf-8")
    store = CodingStore(tmp_path / "coding")
    item = code_session("held-task")
    store.save_session(item)
    assert [session.id for session in store.list_sessions()] == [item.id]
    os.rename(folder, tmp_path / "renamed-once-released")


class _FakeWindowsError(Exception):
    """pywintypes.error, as faked pywin32 raises it, with its Windows error code in ``winerror``."""

    def __init__(self, winerror: int, funcname: str, strerror: str) -> None:
        super().__init__(winerror, funcname, strerror)
        self.winerror = winerror


_FILE_LIST_DIRECTORY = 0x1
_FILE_READ_ATTRIBUTES = 0x80
_ERROR_ACCESS_DENIED = 5
_ERROR_SHARING_VIOLATION = 32


def _held_by_a_faked_windows_hold(monkeypatch, *, listing_refused_with: int) -> list[int]:
    """Hold each folder the_users_folder checks through the server's own Windows hold (_hold_the_users_windows_folder), with pywin32 faked.

    An open that asks to list the folder fails with ``listing_refused_with``,
    as Windows answers one while another open holds the folder without
    sharing reads (ERROR_SHARING_VIOLATION), or where this account may not
    list it (ERROR_ACCESS_DENIED). Any other open holds the folder by a
    descriptor, which _checked_by_handle_as_on_windows names as Windows names
    a handle, and each file made or opened in it is checked by handle as on
    Windows. Returns the access each open asked for.
    """
    from contextlib import contextmanager

    from cowork.common import private_project

    _checked_by_handle_as_on_windows(monkeypatch)
    asked: list[int] = []

    class Handle:
        def __init__(self, path: Path) -> None:
            self.fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))

        def Close(self) -> None:
            os.close(self.fd)

    def open_directory(path, *, access):
        asked.append(access)
        if access & _FILE_LIST_DIRECTORY:
            raise _FakeWindowsError(listing_refused_with, "CreateFile", "refused")
        return Handle(path)

    @contextmanager
    def held(path):
        with private_project._hold_the_users_windows_folder(path) as handle:
            yield private_project._HeldWindowsFolder(None, path, held=handle)

    fakes = {
        "ntsecuritycon": SimpleNamespace(
            FILE_LIST_DIRECTORY=_FILE_LIST_DIRECTORY, FILE_READ_ATTRIBUTES=_FILE_READ_ATTRIBUTES
        ),
        "pywintypes": SimpleNamespace(error=_FakeWindowsError),
        "win32con": SimpleNamespace(READ_CONTROL=0x20000, WRITE_DAC=0x40000),
        "win32file": SimpleNamespace(GetFileInformationByHandle=lambda handle: (stat.FILE_ATTRIBUTE_DIRECTORY,)),
        "winerror": SimpleNamespace(
            ERROR_ACCESS_DENIED=_ERROR_ACCESS_DENIED,
            ERROR_SHARING_VIOLATION=_ERROR_SHARING_VIOLATION,
            ERROR_FILE_NOT_FOUND=2,
            ERROR_PATH_NOT_FOUND=3,
        ),
    }
    for name, module in fakes.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(private_project, "_open_windows_directory", open_directory)
    monkeypatch.setattr(private_project, "_windows_file_is_the_users", lambda path, *, link: True)
    monkeypatch.setattr(private_project, "the_users_folder", held)
    monkeypatch.setattr(private_project, "_final_name", lambda handle: _name_by_descriptor(getattr(handle, "fd", handle)))
    return asked


@posix_only
@pytest.mark.usefixtures("desktop")
@pytest.mark.parametrize(
    "listing_refused_with", [_ERROR_SHARING_VIOLATION, _ERROR_ACCESS_DENIED], ids=["sharing-violation", "access-denied"]
)
@pytest.mark.parametrize("swap", ["nothing", "renamed away and replaced"])
def test_a_windows_folder_the_hold_may_not_list_is_held_with_the_old_access_and_each_write_checked_by_handle(
    tmp_path, monkeypatch, folder_warnings, listing_refused_with, swap
):
    # Windows answers FILE_LIST_DIRECTORY with a sharing violation while
    # another open, such as a delete of the folder under way, holds it
    # without sharing reads or holds DELETE on it. The hold then asks for
    # FILE_READ_ATTRIBUTES alone, which no sharing check applies to. That
    # hold stops no rename, so the check by handle is what keeps each write
    # in the folder: a write that stays there passes, and a file that lands
    # in a folder put at its name is refused and removed.
    from cowork.common.private_project import PrivateFolderRefused

    folder = _conversation_folder()
    folder.mkdir()
    asked = _held_by_a_faked_windows_hold(monkeypatch, listing_refused_with=listing_refused_with)

    if swap == "nothing":
        asyncio.run(_write_a_turn(folder / "turn_000000.jsonl"))
        assert "the user's private reply" in (folder / "turn_000000.jsonl").read_text(encoding="utf-8")
        assert _folder_refusals(folder_warnings) == []
    else:
        aside = tmp_path / "the-users-folder-moved-away"
        elsewhere = _another_accounts_folder(tmp_path)

        def before():
            os.rename(folder, aside)
            os.rename(elsewhere, folder)

        _swapped_around_the_first_open(monkeypatch, folder, before=before)
        with pytest.raises(PrivateFolderRefused) as refused:
            _a_new_turn(folder)
        assert list(folder.iterdir()) == []
        assert list(aside.iterdir()) == []
        assert refused.value.reason == "link"
        assert _folder_refusals(folder_warnings) == [("link", (shown_from_home(folder),))]
    assert asked
    assert asked == [_FILE_READ_ATTRIBUTES | _FILE_LIST_DIRECTORY, _FILE_READ_ATTRIBUTES] * (len(asked) // 2)


@posix_only
@pytest.mark.parametrize("launcher", ["managed"], indirect=True)
def test_a_managed_code_store_keeps_using_a_task_folder_its_operator_linked(launcher, tmp_path, folder_warnings):
    root = tmp_path / "coding"
    item = code_session()
    CodingStore(root).save_session(item)
    _move_task_folder_away(root, item.id, tmp_path)

    store = CodingStore(root)
    store.append_event(item.id, CodingEvent(type=EventType.agent_message, text="an event"))

    assert [session.id for session in store.list_sessions()] == [item.id]
    assert [event.text for event in CodingStore(root).events_after(item.id)] == ["an event"]
    assert _folder_refusals(folder_warnings) == []


# ── V4: writes by a fixed name ──────────────────────────────────────────────


def _plant_link(at: Path, tmp_path: Path) -> Path:
    """Plant a link at ``at`` to a file that doesn't exist yet, and return the target.

    A write that follows the link creates the target, which the other
    account can then read.
    """
    at.parent.mkdir(parents=True, exist_ok=True)
    target = tmp_path / "planted-target"
    at.symlink_to(target)
    return target


@posix_only
def test_a_code_session_save_writes_nothing_through_its_old_temporary_name(tmp_path):
    store = CodingStore(tmp_path / "coding")
    item = code_session()
    target = _plant_link(tmp_path / "coding" / "sessions" / item.id / "session.tmp", tmp_path)

    store.save_session(item)

    assert not target.exists()
    saved = tmp_path / "coding" / "sessions" / item.id / "session.json"
    assert not saved.is_symlink() and store.load_session(item.id).id == item.id


@posix_only
def test_a_code_event_compaction_writes_nothing_through_its_old_temporary_name(tmp_path, monkeypatch):
    monkeypatch.setattr(store_module, "MAX_EVENTS", 4)
    store = CodingStore(tmp_path / "coding")
    item = code_session()
    store.save_session(item)
    target = _plant_link(tmp_path / "coding" / "sessions" / item.id / "events.tmp", tmp_path)

    for number in range(5):
        store.append_event(item.id, CodingEvent(type=EventType.agent_message, text=f"event {number}"))

    assert not target.exists()
    events = tmp_path / "coding" / "sessions" / item.id / "events.jsonl"
    assert not events.is_symlink()
    assert len(events.read_text(encoding="utf-8").splitlines()) == 2


@posix_only
def test_a_code_fork_writes_its_history_through_no_link_at_its_events_file(tmp_path):
    store = CodingStore(tmp_path / "coding")
    parent = code_session("parent")
    store.save_session(parent)
    store.append_event(parent.id, CodingEvent(type=EventType.agent_message, text="history"))
    child = code_session("child")
    target = _plant_link(tmp_path / "coding" / "sessions" / child.id / "events.jsonl", tmp_path)

    store.copy_event_history(parent.id, child)

    assert not target.exists()
    assert [event.text for event in CodingStore(tmp_path / "coding").events_after(child.id)] == ["history"]


def _code_project(project_id: str, folder: Path):
    from cowork.coding.project_models import CodeProject, ProjectFolder

    folder.mkdir(parents=True, exist_ok=True)
    return CodeProject(
        id=project_id, name=project_id.title(), folders=[ProjectFolder(id=project_id, name="Folder", path=str(folder))]
    )


@posix_only
def test_a_code_project_transaction_writes_nothing_through_its_old_journal_temporary_name(tmp_path):
    from cowork.coding.project_store import CodeProjectStore

    store = CodeProjectStore(tmp_path / "coding")
    for project_id in ("first", "second"):
        store.create(_code_project(project_id, tmp_path / project_id))
    target = _plant_link(store.root / ".transaction.tmp", tmp_path)

    store.update_many({
        "first": lambda project: setattr(project, "name", "Changed first"),
        "second": lambda project: setattr(project, "name", "Changed second"),
    })

    assert not target.exists()
    assert store.get("second").name == "Changed second"


@posix_only
def test_a_code_project_recovery_writes_nothing_through_its_old_restore_temporary_name(tmp_path):
    from cowork.coding.project_store import CodeProjectStore

    store = CodeProjectStore(tmp_path / "coding")
    before = store.create(_code_project("first", tmp_path / "first")).model_dump(mode="json")
    journal = {"schema_version": 1, "entries": [{"project_id": "first", "before": before, "stage": None}]}
    (store.root / ".transaction.json").write_text(json.dumps(journal), encoding="utf-8")
    target = _plant_link(store.root / ".first.restore.tmp", tmp_path)

    recovered = CodeProjectStore(tmp_path / "coding")

    assert not target.exists()
    assert recovered.get("first").name == "First"
    assert not (store.root / "first.json").is_symlink()


@posix_only
def test_a_control_plane_transaction_writes_nothing_through_its_old_journal_temporary_name(tmp_path):
    from cowork.coding.control_models import CodeTask, ExecutionWorkspace, TaskRun
    from cowork.coding.control_store import LocalControlPlaneStore

    store = LocalControlPlaneStore(tmp_path)
    target = _plant_link(tmp_path / "control" / ".transaction.tmp", tmp_path)
    task = CodeTask(id="task", title="Task")
    run = TaskRun(id="run", task_id=task.id, computer_id="computer")
    workspace = ExecutionWorkspace(id="workspace", run_id=run.id, resource_id="resource", computer_id="computer")

    store.create_task_run(task, run, [workspace])

    assert not target.exists()
    assert store.get_task(task.id).title == "Task"


@posix_only
def test_a_skill_source_catalogue_save_writes_nothing_through_its_old_temporary_name(tmp_path):
    from cowork.coding.skill_models import TeamSkillSource
    from cowork.coding.skill_source_store import SkillSourceStore

    store = SkillSourceStore(tmp_path / "coding")
    target = _plant_link(store.root / "sources.tmp", tmp_path)

    store.create(
        TeamSkillSource(
            id="source", name="Source", repository="https://example.invalid/skills.git", branch="main",
            applied_revision="abc", available_revision="abc", cache_path=str(store.root / "sources" / "source"),
        )
    )

    assert not target.exists()
    assert [item.id for item in store.list()] == ["source"]


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True, encoding="utf-8"
    ).stdout.strip()


@posix_only
def test_a_workspace_release_writes_nothing_through_its_old_metadata_temporary_name(tmp_path):
    from cowork.coding.workspace import WorkspaceManager
    from tests.support.coding.service_fakes import repository

    repo = repository(tmp_path)
    manager = WorkspaceManager(tmp_path / "coding")
    prepared = manager.prepare("task-1", str(repo))
    release_dir = tmp_path / "coding" / "snapshots" / "task-1"
    target = _plant_link(release_dir / "release.json.tmp", tmp_path)

    assert manager.release("task-1", str(repo), str(prepared.workspace_path), WorkspaceKind.git_worktree) is True

    assert not target.exists()
    assert json.loads((release_dir / "release.json").read_text(encoding="utf-8"))["format"] == 2


@posix_only
def test_a_truncated_snapshot_writes_its_note_through_no_link_at_the_notes_name(tmp_path, monkeypatch):
    import random

    from cowork.coding import workspace as workspace_module
    from cowork.coding.workspace import WorkspaceManager
    from tests.support.coding.service_fakes import repository

    repo = repository(tmp_path)
    manager = WorkspaceManager(tmp_path / "coding")
    prepared = manager.prepare("session-snapshot", str(repo))
    (prepared.workspace_path / "large.bin").write_bytes(random.Random(0).randbytes(50_000))
    monkeypatch.setattr(workspace_module, "MAX_TOTAL_DIFF_BYTES", 4_096)
    note = tmp_path / "coding" / "snapshots" / "session-snapshot" / "cleanup.patch.truncated"
    target = _plant_link(note, tmp_path)

    manager.cleanup("session-snapshot", str(repo), str(prepared.workspace_path), prepared.kind, prepared.base_revision)

    assert not target.exists()
    assert not note.is_symlink()
    assert note.read_text(encoding="utf-8") == workspace_module.SNAPSHOT_TRUNCATED_MARKER


@posix_only
def test_a_playbook_clone_goes_through_no_link_at_its_old_staging_name(tmp_path):
    from cowork.coding.playbooks import PlaybookService
    from cowork.coding.project_store import CodeProjectStore
    from tests.test_coding_projects import repository

    source = repository(tmp_path, "playbook-source")
    (source / "AGENTS.md").write_text("Keep tests green.\n", encoding="utf-8")
    _git(source, "add", ".")
    _git(source, "commit", "-m", "guidance")
    branch = _git(source, "branch", "--show-current")
    root = tmp_path / "coding"
    store = CodeProjectStore(root)
    store.create(_code_project("playbook-project", tmp_path / "project"))
    playbooks = PlaybookService(root, store)
    # An empty folder another account owns and can read and write.
    elsewhere = tmp_path / "another-accounts-folder"
    elsewhere.mkdir()
    (playbooks.root / ".playbook-project.next").symlink_to(elsewhere, target_is_directory=True)

    status = playbooks.configure("playbook-project", str(source), branch)

    assert list(elsewhere.iterdir()) == []
    cache = Path(store.get("playbook-project").playbook.cache_path)
    assert not cache.is_symlink() and (cache / "AGENTS.md").is_file()
    assert {item.kind for item in status.items} == {"instructions"}


@posix_only
def test_a_codex_session_start_follows_no_link_at_its_config_file(monkeypatch, tmp_path):
    from cowork.coding.engines import codex_config
    from tests.test_coding_codex_models import _start_fake_codex_session, mock_catalog

    mock_catalog(monkeypatch, {"models": [{"slug": "fable", "visibility": "list", "context_window": 200000}]})
    home = codex_config.persistent_home(tmp_path)
    target = _plant_link(home / "config.toml", tmp_path)

    start = _start_fake_codex_session(monkeypatch=monkeypatch, tmp_path=tmp_path)
    try:
        assert not target.exists()
    finally:
        start.session.close()


@posix_only
def test_a_failed_removal_marks_itself_through_no_link_at_its_markers_name(tmp_path, monkeypatch):
    from cowork.coding import pending_removals as pending_module
    from cowork.coding.pending_removals import PendingRemovals

    root = tmp_path / "pending"
    (root / "stuck" / "data").mkdir(parents=True)
    target = _plant_link(root.with_name("pending-errors") / "stuck", tmp_path)

    def busy(path: Path) -> None:
        raise PermissionError("busy")

    monkeypatch.setattr(pending_module, "force_remove", busy)
    pending = PendingRemovals(root)
    assert pending.wait(30)

    assert not target.exists()


@posix_only
def test_the_memory_layout_makes_no_slot_file_through_a_link_at_its_name(tmp_path):
    from cowork.harnesses.memory.layout import MemoryLayout

    root = tmp_path / "memory"
    target = _plant_link(root / "lessons.md", tmp_path)

    MemoryLayout(root).ensure_canonical_files()

    assert not target.exists()
    assert (root / "rules.md").read_text(encoding="utf-8") == ""


@posix_only
@pytest.mark.usefixtures("desktop")
def test_a_desktop_global_memory_save_cuts_a_second_name_rather_than_writing_through_it(tmp_path):
    from cowork.harnesses.memory.registry import MemorySlot
    from cowork.harnesses.memory.store import GlobalMemoryStore

    store = GlobalMemoryStore(root=tmp_path / "memory")
    store.write(MemorySlot.LESSONS, "the first lesson")
    other = _second_name(store.root / "lessons.md", tmp_path)
    before = other.read_bytes()

    store.write(MemorySlot.LESSONS, "the user's private lesson")

    assert other.read_bytes() == before
    assert store.read(MemorySlot.LESSONS).strip() == "the user's private lesson"


@posix_only
@pytest.mark.usefixtures("desktop")
def test_a_publish_state_save_writes_nothing_through_its_old_temporary_name(tmp_path):
    from cowork.db.scoped import LOCAL_SCOPE
    from cowork.services import publish

    state = publish._state_path(scope=LOCAL_SCOPE)
    target = _plant_link(state.with_name("state.json.tmp"), tmp_path)

    publish._save_state({"publish_history": []}, scope=LOCAL_SCOPE)

    assert not target.exists()
    assert json.loads(state.read_text(encoding="utf-8")) == {"publish_history": []}


@posix_only
def test_a_publish_record_writes_nothing_through_its_old_temporary_name(tmp_path):
    from cowork.services import publish

    folder = tmp_path / "artifact"
    record = folder / ".published.json"
    target = _plant_link(folder / f".published.json.{os.getpid()}.tmp", tmp_path)

    publish._write_published_map(record, {"index.html": {"report_id": "r1"}})

    assert not target.exists()
    assert json.loads(record.read_text(encoding="utf-8")) == {"index.html": {"report_id": "r1"}}


@posix_only
def test_an_artifact_cards_self_heal_cuts_a_second_name_on_its_publish_record(tmp_path):
    from cowork.db.scoped import LOCAL_SCOPE
    from cowork.services.artifacts import card_for_folder
    from tests.test_artifact_modified import _patch_scan, _publish_static, _touch

    root = _publish_static(tmp_path)
    record = root / ".published.json"
    old = json.loads(record.read_text(encoding="utf-8"))["index.html"]["published_mtime"]
    other = tmp_path / "another-accounts-name"
    os.link(record, other)
    before = other.read_bytes()
    _touch(root / "index.html", old + 100)

    with _patch_scan(tmp_path):
        assert card_for_folder(root, scope=LOCAL_SCOPE).to_json()["modified"] is False

    assert other.read_bytes() == before
    assert json.loads(record.read_text(encoding="utf-8"))["index.html"]["published_mtime"] >= old + 100


@posix_only
def test_the_code_builtin_skills_marker_is_written_through_no_link_at_its_name(tmp_path, monkeypatch):
    from cowork.db.scoped import LOCAL_SCOPE
    from cowork.services.skills import CODE_BUILTIN_SKILLS_MARKER, CODE_BUILTIN_SKILLS_VERSION, CodeSkillService

    monkeypatch.setenv("COWORK_HOME", str(tmp_path))
    monkeypatch.setenv("COWORK_SKILLS_DIR", str(tmp_path / "skills"))
    monkeypatch.setenv("COWORK_SHARED_DIR", str(tmp_path))
    get_app_settings.cache_clear()
    try:
        code_skills = CodeSkillService(LOCAL_SCOPE)
        marker = code_skills.root / CODE_BUILTIN_SKILLS_MARKER
        target = _plant_link(marker, tmp_path)

        assert code_skills.ensure_builtin_skills() is True
    finally:
        get_app_settings.cache_clear()

    assert not target.exists()
    assert not marker.is_symlink()
    assert marker.read_text(encoding="utf-8").strip() == str(CODE_BUILTIN_SKILLS_VERSION)


@posix_only
@pytest.mark.usefixtures("desktop")
def test_a_desktop_raw_settings_save_cuts_a_second_name_on_the_cowork_env(tmp_path, monkeypatch):
    from cowork import migrations
    from cowork.api.v1.endpoints import settings as settings_ep

    env = tmp_path / "home" / ".env"
    env.parent.mkdir(parents=True, exist_ok=True)
    env.write_text("ANTON_PLANNING_PROVIDER=openai-compatible\n", encoding="utf-8")
    other = _second_name(env, tmp_path)
    before = other.read_bytes()
    monkeypatch.setattr(settings_ep, "_ENV_PATH", env)
    monkeypatch.setattr(migrations, "sync_env_vars_to_db", lambda session, values: None)

    async def _no_warm(session, scope=None):
        return False

    monkeypatch.setattr(settings_ep, "warm_enabled_model_map", _no_warm)

    asyncio.run(
        settings_ep.write_raw_settings(
            settings_ep._RawSettingsBody(content="ANTON_MINDS_API_KEY=the-users-key\n"), session=None
        )
    )

    assert other.read_bytes() == before
    assert "ANTON_MINDS_API_KEY=the-users-key" in env.read_text(encoding="utf-8")
    assert os.stat(env).st_mode & 0o777 == 0o600


@posix_only
@pytest.mark.usefixtures("desktop")
def test_a_generated_auth_token_is_written_through_no_second_name_on_the_cowork_env(tmp_path):
    from cowork.auth_middleware import _write_token

    env = tmp_path / ".env"
    env.write_text("ANTON_PLANNING_PROVIDER=openai-compatible\n", encoding="utf-8")
    other = _second_name(env, tmp_path)
    before = other.read_bytes()

    assert _write_token(env, "a" * 64) is True

    assert other.read_bytes() == before
    assert f"COWORK_AUTH_TOKEN={'a' * 64}" in env.read_text(encoding="utf-8")
    assert os.stat(env).st_mode & 0o777 == 0o600


def _write_the_cowork_env(writer: str, env: Path, monkeypatch) -> None:
    """Write the Cowork home's .env at ``env`` as ``writer`` does: a generated auth token, or a raw settings save."""
    if writer == "auth token":
        from cowork.auth_middleware import _write_token

        assert _write_token(env, "a" * 64) is True
        return
    from cowork import migrations
    from cowork.api.v1.endpoints import settings as settings_ep

    monkeypatch.setattr(settings_ep, "_ENV_PATH", env)
    monkeypatch.setattr(migrations, "sync_env_vars_to_db", lambda session, values: None)

    async def _no_warm(session, scope=None):
        return False

    monkeypatch.setattr(settings_ep, "warm_enabled_model_map", _no_warm)
    asyncio.run(
        settings_ep.write_raw_settings(
            settings_ep._RawSettingsBody(content="ANTON_MINDS_API_KEY=the-users-key\n"), session=None
        )
    )


@posix_only
@pytest.mark.parametrize("launcher", ["desktop", "managed"], indirect=True)
@pytest.mark.parametrize("writer", ["auth token", "raw settings"])
def test_the_cowork_env_is_written_through_its_operators_link_only_off_the_desktop(
    launcher, writer, tmp_path, monkeypatch
):
    # A managed server's operator may keep .env elsewhere and link it into
    # the home, or mount a file there that a rename can't replace. That
    # server writes it in place, as before. The desktop replaces the link.
    operators = tmp_path / "config" / "cowork.env"
    operators.parent.mkdir()
    operators.write_text("ANTON_PLANNING_PROVIDER=openai-compatible\n", encoding="utf-8")
    operators.chmod(0o644)
    env = tmp_path / "home" / ".env"
    env.parent.mkdir(parents=True, exist_ok=True)
    env.symlink_to(operators)
    written = "COWORK_AUTH_TOKEN=" if writer == "auth token" else "ANTON_MINDS_API_KEY=the-users-key"

    _write_the_cowork_env(writer, env, monkeypatch)

    if launcher == "desktop":
        assert not env.is_symlink()
        assert operators.read_text(encoding="utf-8") == "ANTON_PLANNING_PROVIDER=openai-compatible\n"
        assert written in env.read_text(encoding="utf-8")
        assert stat.S_IMODE(env.lstat().st_mode) == 0o600
    else:
        assert env.is_symlink()
        assert written in operators.read_text(encoding="utf-8")
        assert stat.S_IMODE(operators.stat().st_mode) == 0o600


@posix_only
@pytest.mark.parametrize(
    "operator",
    [
        {"COWORK_TENANCY_MODE": "org"},
        {"COWORK_DEPLOYMENT_KIND": "self-hosted"},
        {"COWORK_TRUST_IDENTITY_HEADERS": "true"},
        {"COWORK_TRUST_IDENTITY_HEADERS": "maybe"},
    ],
    ids=["org-mode", "self-hosted", "trusted-identity-headers", "identity-headers-setting-not-a-boolean"],
)
def test_the_cowork_env_stays_written_through_its_operators_link_with_the_private_folders_flag_off_the_desktop(
    operator, tmp_path, monkeypatch
):
    # The .env reader and writer read the same gate as every other desktop
    # rule (keeps_desktop_folders_private). Before, the flag alone decided,
    # so an org pod or self-hosted container that set it replaced its
    # operator's linked or mounted .env with a file of its own.
    monkeypatch.setenv("COWORK_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("COWORK_PRIVATE_PROJECT_DIRS", "true")
    for name in ("COWORK_TENANCY_MODE", "COWORK_DEPLOYMENT_KIND", "COWORK_TRUST_IDENTITY_HEADERS"):
        monkeypatch.delenv(name, raising=False)
    for name, value in operator.items():
        monkeypatch.setenv(name, value)
    operators = tmp_path / "config" / "cowork.env"
    operators.parent.mkdir()
    operators.write_text("ANTON_PLANNING_PROVIDER=openai-compatible\n", encoding="utf-8")
    env = tmp_path / "home" / ".env"
    env.parent.mkdir(parents=True)
    env.symlink_to(operators)

    _write_the_cowork_env("auth token", env, monkeypatch)

    assert env.is_symlink()
    assert "COWORK_AUTH_TOKEN=" in operators.read_text(encoding="utf-8")


def _master_key_at(key_path: Path, monkeypatch) -> None:
    """Point the server's master key at the file ``key_path``, with no key given directly."""
    monkeypatch.setenv("MASTER_KEY_PATH", str(key_path))
    monkeypatch.delenv("COWORK_MASTER_KEY", raising=False)
    monkeypatch.delenv("COWORK_KEY_FILE", raising=False)
    get_app_settings.cache_clear()


@posix_only
@pytest.mark.usefixtures("desktop")
def test_a_new_desktop_master_key_goes_through_no_link_at_its_name(tmp_path, monkeypatch):
    from cowork.common import encryption
    from cowork.common.encryption import _load_or_create_master_key
    from cowork.common.private_project import PrivateFolderRefused

    key_path = tmp_path / "home" / ".master_key"
    key_path.parent.mkdir(parents=True, exist_ok=True)
    _master_key_at(key_path, monkeypatch)
    planted: list[Path] = []
    check = encryption._refuse_a_key_that_isnt_the_users

    def a_link_planted_after_the_first_check(path: Path) -> None:
        check(path)
        if not planted:
            # The check found nothing at the name; a link lands there before the create.
            planted.append(_plant_link(path, tmp_path))

    monkeypatch.setattr(encryption, "_refuse_a_key_that_isnt_the_users", a_link_planted_after_the_first_check)
    # The create meets the link, and the key there is checked as a key
    # already there is: a link to nothing.
    with pytest.raises(PrivateFolderRefused) as refused:
        _load_or_create_master_key()

    assert refused.value.reason == "link_to_nothing"
    assert planted and not planted[0].exists()


@posix_only
@pytest.mark.usefixtures("desktop")
def test_a_desktop_master_key_another_account_made_after_the_check_seals_nothing(tmp_path, monkeypatch):
    # Another account that can write the master key's folder puts its own
    # key there between the check and the server's exclusive create. The
    # create fails, and the key there is checked as a key already there is,
    # so the server never seals the user's settings with a key that account
    # knows. Before, the server read that key by name and used it.
    from cryptography.fernet import Fernet

    from cowork.common import private_project
    from cowork.common.encryption import _load_or_create_master_key
    from cowork.common.private_project import PrivateFolderRefused

    key_path = tmp_path / "home" / ".master_key"
    key_path.parent.mkdir(parents=True, exist_ok=True)
    _master_key_at(key_path, monkeypatch)
    checked_the_folders_mount = private_project.refuse_writing_on_others_fuse
    planted: list[bytes] = []

    def a_key_made_just_before_the_create(folder, *, path: Path) -> None:
        checked_the_folders_mount(folder, path=path)
        planted.append(Fernet.generate_key())
        path.write_bytes(planted[0])
        report_entries_as_another_accounts(monkeypatch, path.name)

    monkeypatch.setattr(private_project, "refuse_writing_on_others_fuse", a_key_made_just_before_the_create)

    with pytest.raises(PrivateFolderRefused) as refused:
        _load_or_create_master_key()

    assert refused.value.reason == "another_account"
    assert key_path.read_bytes() == planted[0]


@posix_only
@pytest.mark.usefixtures("desktop")
@pytest.mark.parametrize("key", ["already-there", "another-start-made"])
@pytest.mark.parametrize("taken", [False, True], ids=["read", "taken-after-the-check"])
def test_a_desktop_master_key_is_read_from_the_very_file_its_check_judged(tmp_path, monkeypatch, key, taken):
    # Another account that can still write the master key's folder renames
    # its own key over the name just after the server's check of the key
    # there, whether that key was there at start or another start made it
    # first. The server reads only the file its check judged, so it seals
    # nothing with that account's key and stops instead. Before, it read the
    # key by name and used whatever file was there by then.
    from cryptography.fernet import Fernet

    from cowork.common import encryption, private_project
    from cowork.common.encryption import _load_or_create_master_key
    from cowork.common.private_project import PrivateFolderRefused

    key_path = tmp_path / "home" / ".master_key"
    key_path.parent.mkdir(parents=True, exist_ok=True)
    _master_key_at(key_path, monkeypatch)
    users_key, others_key = Fernet.generate_key(), Fernet.generate_key()
    if key == "already-there":
        key_path.write_bytes(users_key)
    else:
        checked_the_folders_mount = private_project.refuse_writing_on_others_fuse

        def another_start_makes_the_key(folder, *, path: Path) -> None:
            checked_the_folders_mount(folder, path=path)
            path.write_bytes(users_key)

        monkeypatch.setattr(private_project, "refuse_writing_on_others_fuse", another_start_makes_the_key)
    key_path.parent.chmod(0o700)
    check = encryption._refuse_a_key_that_isnt_the_users

    def a_key_renamed_over_it_after_the_check(path: Path):
        judged = check(path)
        if judged is not None and taken:
            planted = path.with_name("planted")
            planted.write_bytes(others_key)
            planted.chmod(0o600)
            planted.replace(path)
        return judged

    monkeypatch.setattr(encryption, "_refuse_a_key_that_isnt_the_users", a_key_renamed_over_it_after_the_check)

    if not taken:
        assert _load_or_create_master_key() == users_key
        return
    with pytest.raises(PrivateFolderRefused) as refused:
        _load_or_create_master_key()
    assert refused.value.reason == "changed"
    assert shown_from_home(key_path) in str(refused.value)


@pytest.mark.usefixtures("desktop")
def test_a_desktop_master_key_already_there_is_read_on_every_platform(tmp_path, monkeypatch):
    # The desktop reads an existing key from the very file its check judged
    # (read_the_judged_file), which on Windows compares the owner read from
    # the opened key's own handle with the owners the check accepts. This
    # case runs on Windows too, in the desktop-export job, so a start that
    # finds the key it made before reads it there.
    from cryptography.fernet import Fernet

    from cowork.common.encryption import _load_or_create_master_key

    key_path = tmp_path / "home" / ".master_key"
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key = Fernet.generate_key()
    key_path.write_bytes(key + b"\n")
    key_path.chmod(0o600)
    _master_key_at(key_path, monkeypatch)

    assert _load_or_create_master_key() == key
    assert key_path.read_bytes() == key + b"\n"


@posix_only
@pytest.mark.usefixtures("desktop")
def test_a_desktop_master_key_another_start_made_and_removed_before_the_read_makes_no_second_key(
    tmp_path, monkeypatch
):
    # Another start makes the key between the server's check and its
    # exclusive create, so the create fails, and the key is gone again by
    # the time the server reads the one that start made. The server then
    # stops with nothing at the name, rather than use no key or make a
    # second one beside the start that made the first. The other start
    # makes its key once and it is removed once, so a retry of the whole
    # load would find nothing at the name and make a key of its own, which
    # this test then catches.
    from cryptography.fernet import Fernet

    from cowork.common import encryption, private_project
    from cowork.common.encryption import _load_or_create_master_key

    key_path = tmp_path / "home" / ".master_key"
    key_path.parent.mkdir(parents=True, exist_ok=True)
    _master_key_at(key_path, monkeypatch)
    checked_the_folders_mount = private_project.refuse_writing_on_others_fuse
    check = encryption._refuse_a_key_that_isnt_the_users
    made: list[bytes] = []
    removed: list[Path] = []

    def another_start_makes_the_key(folder, *, path: Path) -> None:
        checked_the_folders_mount(folder, path=path)
        if not made:
            made.append(Fernet.generate_key())
            path.write_bytes(made[0])

    def the_key_is_gone_again_when_it_is_read(path: Path):
        if made and not removed:
            path.unlink()
            removed.append(path)
        return check(path)

    monkeypatch.setattr(private_project, "refuse_writing_on_others_fuse", another_start_makes_the_key)
    monkeypatch.setattr(encryption, "_refuse_a_key_that_isnt_the_users", the_key_is_gone_again_when_it_is_read)

    with pytest.raises(FileNotFoundError) as missing:
        _load_or_create_master_key()

    assert missing.value.filename == str(key_path)
    assert made and not os.path.lexists(key_path)


@posix_only
@pytest.mark.usefixtures("desktop")
def test_a_desktop_master_key_is_read_through_the_users_own_link_as_before(tmp_path, monkeypatch):
    # The user keeps the key elsewhere, through a link of their own at the
    # name, as on staging: the server reads the file the link leads to.
    from cryptography.fernet import Fernet

    from cowork.common.encryption import _load_or_create_master_key

    key_path = tmp_path / "home" / ".master_key"
    kept = tmp_path / "kept" / "master.key"
    kept.parent.mkdir()
    key_path.parent.mkdir(parents=True, exist_ok=True)
    kept.write_bytes(Fernet.generate_key() + b"\n")
    kept.chmod(0o600)
    key_path.symlink_to(kept)
    _master_key_at(key_path, monkeypatch)

    assert _load_or_create_master_key() == kept.read_bytes().strip()


@posix_only
@pytest.mark.parametrize("launcher", ["managed"], indirect=True)
def test_a_new_managed_master_key_is_written_through_its_operators_link_as_before(launcher, tmp_path, monkeypatch):
    from cowork.common.encryption import _load_or_create_master_key

    key_path = tmp_path / "home" / ".master_key"
    kept = _plant_link(key_path, tmp_path)
    _master_key_at(key_path, monkeypatch)

    key = _load_or_create_master_key()

    assert key_path.is_symlink()
    assert kept.read_bytes() == key
    assert stat.S_IMODE(kept.stat().st_mode) == 0o600
    assert _load_or_create_master_key() == key


# ── The modes a new file takes: 0600 on the desktop, the umask's elsewhere ──


def _a_turn_buffer(tmp_path: Path, monkeypatch) -> Path:
    path = _turn_path(tmp_path)
    asyncio.run(_write_a_turn(path))
    return path


def _a_code_session(tmp_path: Path, monkeypatch) -> Path:
    item = code_session()
    CodingStore(tmp_path / "coding").save_session(item)
    return tmp_path / "coding" / "sessions" / item.id / "session.json"


def _a_code_events_file(tmp_path: Path, monkeypatch) -> Path:
    store = CodingStore(tmp_path / "coding")
    item = code_session()
    store.save_session(item)
    store.append_event(item.id, CodingEvent(type=EventType.agent_message, text="an event"))
    return tmp_path / "coding" / "sessions" / item.id / "events.jsonl"


def _a_compacted_code_events_file(tmp_path: Path, monkeypatch) -> Path:
    monkeypatch.setattr(store_module, "MAX_EVENTS", 4)
    store = CodingStore(tmp_path / "coding")
    item = code_session()
    store.save_session(item)
    for number in range(5):
        store.append_event(item.id, CodingEvent(type=EventType.agent_message, text=f"event {number}"))
    return tmp_path / "coding" / "sessions" / item.id / "events.jsonl"


def _a_forked_code_history(tmp_path: Path, monkeypatch) -> Path:
    store = CodingStore(tmp_path / "coding")
    parent = code_session("parent")
    store.save_session(parent)
    store.append_event(parent.id, CodingEvent(type=EventType.agent_message, text="history"))
    child = code_session("child")
    store.copy_event_history(parent.id, child)
    return tmp_path / "coding" / "sessions" / child.id / "events.jsonl"


def _a_skill_source_catalogue(tmp_path: Path, monkeypatch) -> Path:
    from cowork.coding.skill_models import TeamSkillSource
    from cowork.coding.skill_source_store import SkillSourceStore

    store = SkillSourceStore(tmp_path / "coding")
    store.create(
        TeamSkillSource(
            id="source", name="Source", repository="https://example.invalid/skills.git", branch="main",
            applied_revision="abc", available_revision="abc", cache_path=str(store.root / "sources" / "source"),
        )
    )
    return store.path


def _a_workspace_release(tmp_path: Path, monkeypatch) -> Path:
    from cowork.coding.workspace import WorkspaceManager
    from tests.support.coding.service_fakes import repository

    repo = repository(tmp_path)
    manager = WorkspaceManager(tmp_path / "coding")
    prepared = manager.prepare("task-1", str(repo))
    assert manager.release("task-1", str(repo), str(prepared.workspace_path), WorkspaceKind.git_worktree) is True
    return tmp_path / "coding" / "snapshots" / "task-1" / "release.json"


def _a_truncated_snapshot_note(tmp_path: Path, monkeypatch) -> Path:
    import random

    from cowork.coding import workspace as workspace_module
    from cowork.coding.workspace import WorkspaceManager
    from tests.support.coding.service_fakes import repository

    repo = repository(tmp_path)
    manager = WorkspaceManager(tmp_path / "coding")
    prepared = manager.prepare("session-snapshot", str(repo))
    (prepared.workspace_path / "large.bin").write_bytes(random.Random(0).randbytes(50_000))
    monkeypatch.setattr(workspace_module, "MAX_TOTAL_DIFF_BYTES", 4_096)
    manager.cleanup("session-snapshot", str(repo), str(prepared.workspace_path), prepared.kind, prepared.base_revision)
    return tmp_path / "coding" / "snapshots" / "session-snapshot" / "cleanup.patch.truncated"


def _a_publish_record(tmp_path: Path, monkeypatch) -> Path:
    from cowork.services import publish

    record = tmp_path / "artifact" / ".published.json"
    record.parent.mkdir()
    publish._write_published_map(record, {"index.html": {"report_id": "r1"}})
    return record


def _an_unpinned_self_heal_of_a_publish_record(tmp_path: Path, monkeypatch) -> Path:
    from cowork.services import artifacts

    folder = tmp_path / "artifact"
    folder.mkdir()
    primary = folder / "index.html"
    primary.write_text("<p>page</p>", encoding="utf-8")
    # The content matches what was published, but its mtime moved on.
    monkeypatch.setattr(artifacts, "_modified_state", lambda *args, **kwargs: (False, True))
    published = {"index.html": {"report_id": "r1", "published_mtime": 1}}

    assert artifacts._is_modified(folder, primary, 2, published_map=published, pinned_folder=None) is False
    return folder / ".published.json"


def _the_code_builtin_skills_marker(tmp_path: Path, monkeypatch) -> Path:
    from cowork.db.scoped import LOCAL_SCOPE
    from cowork.services.skills import CODE_BUILTIN_SKILLS_MARKER, CodeSkillService

    monkeypatch.setenv("COWORK_SKILLS_DIR", str(tmp_path / "skills"))
    monkeypatch.setenv("COWORK_SHARED_DIR", str(tmp_path))
    get_app_settings.cache_clear()
    code_skills = CodeSkillService(LOCAL_SCOPE)
    assert code_skills.ensure_builtin_skills() is True
    return code_skills.root / CODE_BUILTIN_SKILLS_MARKER


def _a_codex_config(tmp_path: Path, monkeypatch) -> Path:
    from cowork.coding.engines import codex_config
    from tests.test_coding_codex_models import _start_fake_codex_session, mock_catalog

    mock_catalog(monkeypatch, {"models": [{"slug": "fable", "visibility": "list", "context_window": 200000}]})
    start = _start_fake_codex_session(monkeypatch=monkeypatch, tmp_path=tmp_path)
    start.session.close()
    return codex_config.persistent_home(tmp_path) / "config.toml"


def _a_failed_removals_marker(tmp_path: Path, monkeypatch) -> Path:
    from cowork.coding import pending_removals as pending_module
    from cowork.coding.pending_removals import PendingRemovals

    root = tmp_path / "pending"
    (root / "stuck" / "data").mkdir(parents=True)

    def busy(path: Path) -> None:
        raise PermissionError("busy")

    monkeypatch.setattr(pending_module, "force_remove", busy)
    assert PendingRemovals(root).wait(30)
    return root.with_name("pending-errors") / "stuck"


_NEW_FILES = {
    "turn buffer": _a_turn_buffer,
    "code session": _a_code_session,
    "code events": _a_code_events_file,
    "compacted code events": _a_compacted_code_events_file,
    "forked code history": _a_forked_code_history,
    "skill source catalogue": _a_skill_source_catalogue,
    "workspace release": _a_workspace_release,
    "truncated snapshot note": _a_truncated_snapshot_note,
    "publish record": _a_publish_record,
    "unpinned publish record self-heal": _an_unpinned_self_heal_of_a_publish_record,
    "code builtin skills marker": _the_code_builtin_skills_marker,
    "codex config": _a_codex_config,
    "failed removals marker": _a_failed_removals_marker,
}


@posix_only
@pytest.mark.parametrize("launcher", ["desktop", "managed"], indirect=True)
@pytest.mark.parametrize("written", list(_NEW_FILES))
def test_a_new_file_written_by_a_fixed_name_is_private_on_the_desktop_and_takes_the_umasks_mode_elsewhere(
    launcher, written, tmp_path, monkeypatch
):
    # A managed server writes these as it did before the desktop's checks:
    # with the mode its umask gives a plain write. The desktop makes them
    # private from the start.
    previous = os.umask(0o022)
    try:
        path = _NEW_FILES[written](tmp_path, monkeypatch)
    finally:
        os.umask(previous)
        get_app_settings.cache_clear()

    assert stat.S_IMODE(path.lstat().st_mode) == (0o600 if launcher == "desktop" else 0o644)


@posix_only
@pytest.mark.parametrize("launcher", ["desktop", "managed"], indirect=True)
def test_a_playbook_cache_takes_the_folder_mode_its_clone_gave_it(launcher, tmp_path):
    from cowork.coding.playbooks import PlaybookService
    from cowork.coding.project_store import CodeProjectStore
    from tests.test_coding_projects import repository

    source = repository(tmp_path, "playbook-source")
    (source / "AGENTS.md").write_text("Keep tests green.\n", encoding="utf-8")
    _git(source, "add", ".")
    _git(source, "commit", "-m", "guidance")
    branch = _git(source, "branch", "--show-current")
    root = tmp_path / "coding"
    store = CodeProjectStore(root)
    store.create(_code_project("playbook-project", tmp_path / "project"))
    previous = os.umask(0o022)
    try:
        PlaybookService(root, store).configure("playbook-project", str(source), branch)
    finally:
        os.umask(previous)

    cache = Path(store.get("playbook-project").playbook.cache_path)
    assert stat.S_IMODE(cache.lstat().st_mode) == 0o755
