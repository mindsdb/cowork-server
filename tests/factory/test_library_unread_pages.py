"""A Library folder's listing reads no file. Each listed page has no version (``head_version`` 0) until its first
read keeps its file as version 1, and each page keeps its file's stamp, so the watcher's first look and the start
check read only a file whose stamp changed."""

import os
import sqlite3
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from sqlalchemy.exc import OperationalError
from sqlmodel import select

from cowork.factory import library, library_actions, library_folder, library_purge, library_watcher, lineage
from cowork.factory.connection_rules import migration_engine
from cowork.factory.contract import FACTORY_LIBRARY_PAGES_PATH, LIBRARY_MAX_BODY_BYTES
from cowork.factory.library import LibraryError
from cowork.factory.library_action_contracts import LibraryActionPage, LibraryActionRequest
from cowork.factory.models import LibraryPageRow
from cowork.factory.watch_inventory import FileStamp
from cowork.factory.write_path import read_transaction
from tests.factory.test_library_file_state import WINDOW
from tests.factory.test_library_own_folder_files import _edit, _own_folder
from tests.factory.test_library_project_folder import OWNER, _put
from tests.factory.test_library_watcher import _configured

#: The revision before the stamp's, which a rollback of it downgrades to.
BEFORE_THE_STAMP = "bfcf3693f440"


def _list(*, db_uri: str, project_id: str, folder: Path, files: dict[str, bytes]) -> dict[str, str]:
    """Put ``files`` in the project's own Library folder, list it, and answer each listed page's id by its path."""
    for path, body in files.items():
        _put(folder=folder, path=path, body=body)
    library_folder.list_library_folder(db_uri=db_uri, project_id=UUID(project_id), owner_user_id=OWNER)
    with read_transaction(db_uri=db_uri) as session:
        rows = session.exec(select(LibraryPageRow).where(LibraryPageRow.project_id == project_id)).all()
        return {row.path: row.page_id for row in rows if row.path in files}


def _page(*, db_uri: str, page_id: str) -> LibraryPageRow:
    with read_transaction(db_uri=db_uri) as session:
        return session.get(LibraryPageRow, page_id)


def _versions(*, home, page_id: str) -> list[tuple]:
    return home.rows(
        sql="SELECT version, actor ->> 'kind', actor ->> 'id' FROM page_versions WHERE page_id = ? ORDER BY version",
        parameters=(page_id,),
    )


def _stamp(file: Path) -> FileStamp:
    return FileStamp.from_stat(info=file.lstat())


@pytest.fixture
def notes(factory_home, factory_work_item_project, tmp_path) -> Path:
    """The project's own Library folder."""
    return _own_folder(db_uri=factory_home.db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)


def test_a_listed_page_keeps_the_walks_stamp_and_its_first_read_keeps_its_file_as_version_1(
    factory_home, factory_work_item_project, notes,
):
    db_uri = factory_home.db_uri
    page_id = _list(db_uri=db_uri, project_id=factory_work_item_project, folder=notes, files={
        "plans/retry.md": b"# Retry plan\n\nTwice.\n",
    })["plans/retry.md"]
    file = notes / "plans/retry.md"

    listed = _page(db_uri=db_uri, page_id=page_id)
    assert (listed.head_version, listed.title) == (0, "retry")
    assert library.stored_file_stamp(page=listed) == _stamp(file)
    assert _versions(home=factory_home, page_id=page_id) == []

    read = library.get_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)

    assert (read.version, read.body_markdown, read.title) == (1, "# Retry plan\n\nTwice.\n", "Retry plan")
    assert _versions(home=factory_home, page_id=page_id) == [(1, "external", None)]
    assert library.stored_file_stamp(page=_page(db_uri=db_uri, page_id=page_id)) == _stamp(file)
    assert library.get_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id).version == 1
    assert _versions(home=factory_home, page_id=page_id) == [(1, "external", None)]
    assert file.read_bytes() == b"# Retry plan\n\nTwice.\n"


def test_two_first_reads_at_once_keep_one_version_1(factory_home, factory_work_item_project, notes, monkeypatch):
    """Both reads find the page unread before either takes the writer, and the first read's version 1 is the one
    the second finds under the writer lock."""
    db_uri = factory_home.db_uri
    page_id = _list(db_uri=db_uri, project_id=factory_work_item_project, folder=notes, files={
        "plan.md": b"# Plan\n",
    })["plan.md"]
    both_looked = threading.Barrier(2, timeout=10)
    head_sha256 = library._head_sha256
    waited: set[int] = set()

    def look_together(**options):
        found = head_sha256(**options)
        if threading.get_ident() not in waited:
            waited.add(threading.get_ident())
            both_looked.wait()
        return found

    monkeypatch.setattr(library, "_head_sha256", look_together)
    answers: list[tuple[int, str]] = []
    errors: list[BaseException] = []

    def read() -> None:
        try:
            page = library.get_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
            answers.append((page.version, page.body_markdown))
        except BaseException as error:  # noqa: BLE001 (the test reports it)
            errors.append(error)

    readers = [threading.Thread(target=read) for _ in range(2)]
    for reader in readers:
        reader.start()
    for reader in readers:
        reader.join(30)

    assert errors == []
    assert answers == [(1, "# Plan\n"), (1, "# Plan\n")]
    assert _versions(home=factory_home, page_id=page_id) == [(1, "external", None)]


def test_an_edit_while_the_first_read_reads_keeps_the_bytes_read_and_no_stamp(
    factory_home, factory_work_item_project, notes, monkeypatch,
):
    """The read takes the file's stamp before and after it, and keeps no stamp when the two differ, so the next
    check reads the file again; a later read keeps the stamp it proved. A new head clears the stamp."""
    db_uri = factory_home.db_uri
    page_id = _list(db_uri=db_uri, project_id=factory_work_item_project, folder=notes, files={
        "plan.md": b"# Plan\n",
    })["plan.md"]
    file = notes / "plan.md"
    page_snapshot = library._page_snapshot

    def edited_during_the_read(*, location, **options):
        snapshot = page_snapshot(location=location, **options)
        file.write_bytes(b"# Plan\n\nWritten while Cowork read the file.\n")
        return snapshot

    with monkeypatch.context() as patch:
        patch.setattr(library, "_page_snapshot", edited_during_the_read)
        assert library.get_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id).body_markdown == "# Plan\n"
    assert library.stored_file_stamp(page=_page(db_uri=db_uri, page_id=page_id)) is None

    assert library.check_page_file(db_uri=db_uri, page_id=page_id) == "kept"
    assert _versions(home=factory_home, page_id=page_id) == [(1, "external", None), (2, "external", None)]
    assert library.stored_file_stamp(page=_page(db_uri=db_uri, page_id=page_id)) == _stamp(file)

    library.save_page_version(
        db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, base_version=2, markdown="# Plan\n\nMine.\n",
        summary=None, save_id=str(uuid4()),
    )
    assert library.stored_file_stamp(page=_page(db_uri=db_uri, page_id=page_id)) is None
    assert library.check_page_file(db_uri=db_uri, page_id=page_id) == "unchanged"
    assert library.stored_file_stamp(page=_page(db_uri=db_uri, page_id=page_id)) == _stamp(file)


def test_the_start_check_reads_only_a_file_whose_stamp_changed(
    factory_home, factory_work_item_project, notes, monkeypatch,
):
    """A restart reads a file only when its stamp differs from its page's. A file that still holds its head keeps
    its new stamp, so the next restart reads nothing; an edit becomes a version. An unread page's edit takes no
    version: its stamp follows the file, and it stays unread."""
    db_uri = factory_home.db_uri
    pages = _list(db_uri=db_uri, project_id=factory_work_item_project, folder=notes, files={
        "kept.md": b"# Kept\n", "touched.md": b"# Touched\n", "edited.md": b"# Edited\n", "unread.md": b"# Unread\n",
    })
    for path in ("kept.md", "touched.md", "edited.md"):
        assert library.get_page(db_uri=db_uri, owner_user_id=OWNER, page_id=pages[path]).version == 1
    os.utime(notes / "touched.md", ns=(10**18, 10**18))
    _edit(file=notes / "edited.md", body=b"# Edited\n\nWhile the sidecar was down.\n")
    _edit(file=notes / "unread.md", body=b"# Unread\n\nWhile the sidecar was down.\n")
    whole_file, page_snapshot = library_purge._whole_file, library._page_snapshot
    read: list[str] = []

    def recorded_whole(*, folder, name):
        read.append(name)
        return whole_file(folder=folder, name=name)

    def recorded(*, location, **options):
        read.append(location.name)
        return page_snapshot(location=location, **options)

    monkeypatch.setattr(library_purge, "_whole_file", recorded_whole)
    monkeypatch.setattr(library, "_page_snapshot", recorded)

    library.capture_outside_edits(db_uri=db_uri)

    # The edited file is read with no lock, then again under the writer lock to keep its version.
    assert sorted(read) == ["edited.md", "edited.md", "touched.md"]
    assert _versions(home=factory_home, page_id=pages["edited.md"]) == [(1, "external", None), (2, "external", None)]
    assert _versions(home=factory_home, page_id=pages["touched.md"]) == [(1, "external", None)]
    unread = _page(db_uri=db_uri, page_id=pages["unread.md"])
    assert (unread.head_version, library.stored_file_stamp(page=unread)) == (0, _stamp(notes / "unread.md"))
    for path in ("kept.md", "touched.md", "edited.md"):
        assert library.stored_file_stamp(page=_page(db_uri=db_uri, page_id=pages[path])) == _stamp(notes / path)

    read.clear()
    library.capture_outside_edits(db_uri=db_uri)
    assert read == []


@pytest.mark.sqlite_only
def test_the_watcher_reads_no_unchanged_file_at_its_first_look_and_leaves_an_unread_page_unread(
    watched_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """The first look at a listed file whose stamp is its page's reads nothing. A later edit of a page nobody has
    opened takes no version: the page's stamp follows the file, and the page stays unread whatever the file
    becomes, too large, a link or gone, while the watcher goes on."""
    home = watched_home
    folder = _own_folder(db_uri=home.db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    page_id = _list(db_uri=home.db_uri, project_id=factory_work_item_project, folder=folder, files={
        "notes/plan.md": b"# Plan\n",
    })["notes/plan.md"]
    file = folder / "notes/plan.md"
    checked: list[tuple[str, bool]] = []
    check = library_watcher.check_page_file

    def observed_check(*, db_uri, page_id, notify, keep_unread):
        checked.append((page_id, keep_unread))
        return check(db_uri=db_uri, page_id=page_id, notify=notify, keep_unread=keep_unread)

    monkeypatch.setattr(library_watcher, "check_page_file", observed_check)
    watcher = _configured(home=home, monkeypatch=monkeypatch)
    assert file in watcher.file_stamps and checked == []

    def changed(body: bytes | None = None) -> LibraryPageRow:
        if body is not None:
            _edit(file=file, body=body)
        watcher._process(changes={(library_watcher.Change.modified, os.fspath(file))})
        return _page(db_uri=home.db_uri, page_id=page_id)

    edited = changed(b"# Plan\n\nEdited before anyone opened it.\n")
    assert checked == [(page_id, True)]
    assert (edited.head_version, library.stored_file_stamp(page=edited)) == (0, _stamp(file))
    monkeypatch.setattr(library, "LIBRARY_MAX_BODY_BYTES", 8)
    assert changed(b"# Plan\n\nPast the size limit now.\n").head_version == 0
    assert watcher.page_states[page_id] == "too_large"
    if sys.platform != "win32":
        elsewhere = _put(folder=tmp_path / "elsewhere", path="plan.md", body=b"# Elsewhere\n")
        file.unlink()
        file.symlink_to(elsewhere)
        assert changed().head_version == 0
        assert watcher.page_states[page_id] == "link"
    file.unlink()
    gone = changed()
    assert (gone.head_version, library.stored_file_stamp(page=gone)) == (0, None)
    assert watcher.page_states[page_id] == "missing"
    assert _versions(home=home, page_id=page_id) == []


def test_a_first_read_of_a_file_it_cannot_keep_refuses_with_the_files_reason(
    factory_home, factory_work_item_project, notes, monkeypatch,
):
    db_uri = factory_home.db_uri
    pages = _list(db_uri=db_uri, project_id=factory_work_item_project, folder=notes, files={
        "grown.md": b"# Grown\n", "latin1.md": b"# Caf\xe9\n", "gone.md": b"# Gone\n",
    })
    _put(folder=notes, path="grown.md", body=b"# Grown\n\nPast the size limit since the listing.\n")
    (notes / "gone.md").unlink()
    monkeypatch.setattr(library, "LIBRARY_MAX_BODY_BYTES", 16)

    refused = {}
    for path, page_id in pages.items():
        with pytest.raises(LibraryError) as refusal:
            library.get_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
        refused[path] = (refusal.value.code, refusal.value.details)

    assert refused == {
        "grown.md": ("page_file_too_large", {"max_bytes": 16}),
        "latin1.md": ("page_file_not_text", {}),
        "gone.md": ("page_file_missing", {}),
    }
    assert factory_home.rows(sql="SELECT COUNT(*) FROM page_versions") == [(0,)]


def _failing_writer(code: int):
    """A ``write_transaction`` that SQLite fails with the result ``code`` before it begins."""

    @contextmanager
    def failing(**_):
        failure = sqlite3.OperationalError("the store refused the write")
        failure.sqlite_errorcode = code
        raise OperationalError("BEGIN IMMEDIATE", {}, failure)
        yield

    return failing


@pytest.mark.usefixtures("handoff_held")
@pytest.mark.parametrize(("code", "status", "error"), [
    (sqlite3.SQLITE_BUSY, 503, "store_busy"), (sqlite3.SQLITE_FULL, 507, "disk_full"),
])
def test_a_first_read_the_store_refuses_answers_as_a_save_does_and_a_later_read_keeps_version_1(
    factory_home, factory_work_item_project, notes, library_api, monkeypatch, code, status, error,
):
    """The file is fine, so the window gets an answer it offers Retry on, not a file refusal that tells the person
    to fix the file."""
    page_id = _list(db_uri=factory_home.db_uri, project_id=factory_work_item_project, folder=notes, files={
        "plan.md": b"# Plan\n",
    })["plan.md"]
    write_transaction = library.write_transaction
    monkeypatch.setattr(library, "write_transaction", _failing_writer(code))

    refused = library_api.get(f"{FACTORY_LIBRARY_PAGES_PATH}/{page_id}")

    assert (refused.status_code, refused.json()) == (status, {"detail": {"error": error}})
    assert ("retry-after" in refused.headers) == (error == "store_busy")
    monkeypatch.setattr(library, "write_transaction", write_transaction)
    opened = library_api.get(f"{FACTORY_LIBRARY_PAGES_PATH}/{page_id}")
    assert (opened.status_code, opened.json()["version"]) == (200, 1)


def test_a_first_read_sqlite_fails_otherwise_raises_its_error_and_names_no_file(
    factory_home, factory_work_item_project, notes, monkeypatch,
):
    page_id = _list(db_uri=factory_home.db_uri, project_id=factory_work_item_project, folder=notes, files={
        "plan.md": b"# Plan\n",
    })["plan.md"]
    monkeypatch.setattr(library, "write_transaction", _failing_writer(sqlite3.SQLITE_READONLY))

    with pytest.raises(OperationalError):
        library.get_page(db_uri=factory_home.db_uri, owner_user_id=OWNER, page_id=page_id)


@pytest.mark.usefixtures("handoff_held")
def test_the_window_opens_an_unread_page_and_answers_409_for_a_file_its_first_read_cannot_keep(
    factory_home, factory_work_item_project, notes, library_api,
):
    pages = _list(db_uri=factory_home.db_uri, project_id=factory_work_item_project, folder=notes, files={
        "plan.md": b"# Plan\n", "latin1.md": b"# Caf\xe9\n", "gone.md": b"# Gone\n",
    })

    (notes / "gone.md").unlink()

    opened = library_api.get(f"{FACTORY_LIBRARY_PAGES_PATH}/{pages['plan.md']}")
    refused = library_api.get(f"{FACTORY_LIBRARY_PAGES_PATH}/{pages['latin1.md']}")
    gone = library_api.get(f"{FACTORY_LIBRARY_PAGES_PATH}/{pages['gone.md']}")

    assert (opened.status_code, opened.json()["version"], opened.json()["title"]) == (200, 1, "Plan")
    assert (refused.status_code, refused.json()) == (409, {"detail": {"error": "page_file_not_text"}})
    assert (gone.status_code, gone.json()) == (409, {"detail": {"error": "page_file_missing"}})


def test_restore_file_refuses_an_unread_page_whose_file_it_cannot_keep_and_leaves_the_file(
    factory_home, factory_work_item_project, notes,
):
    """An unread page has no version to write back, so Restore file keeps the file as version 1 and refuses with
    ``file_changed``, as for any file that holds what Cowork didn't write, or refuses with the file's reason when it
    can't keep it."""
    db_uri = factory_home.db_uri
    pages = _list(db_uri=db_uri, project_id=factory_work_item_project, folder=notes, files={
        "plan.md": b"# Plan\n", "latin1.md": b"# Caf\xe9\n",
    })

    with pytest.raises(LibraryError, match="page_file_not_text"):
        library.restore_page_file(db_uri=db_uri, owner_user_id=OWNER, page_id=pages["latin1.md"], confirmed=True)
    with pytest.raises(LibraryError, match="file_changed"):
        library.restore_page_file(db_uri=db_uri, owner_user_id=OWNER, page_id=pages["plan.md"], confirmed=True)

    assert (notes / "latin1.md").read_bytes() == b"# Caf\xe9\n"
    assert (notes / "plan.md").read_bytes() == b"# Plan\n"
    assert _versions(home=factory_home, page_id=pages["latin1.md"]) == []
    assert _versions(home=factory_home, page_id=pages["plan.md"]) == [(1, "external", None)]


def test_an_unread_page_goes_to_the_trash_and_back_unread(factory_home, factory_work_item_project, notes):
    """The window's selection names an unread page's head as 0. Archive and Restore keep it unread, and Restore
    neither writes nor reads its file."""
    db_uri = factory_home.db_uri
    page_id = _list(db_uri=db_uri, project_id=factory_work_item_project, folder=notes, files={
        "plan.md": b"# Plan\n",
    })["plan.md"]
    before = _stamp(notes / "plan.md")

    library_actions.apply_action(db_uri=db_uri, owner=OWNER, request=LibraryActionRequest(
        request_id=uuid4(), project_id=factory_work_item_project, action="trash",
        pages=[LibraryActionPage(page_id=page_id, head_version=0)],
    ))
    assert _page(db_uri=db_uri, page_id=page_id).trashed_at is not None
    library.restore_trashed_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)

    page = _page(db_uri=db_uri, page_id=page_id)
    assert (page.trashed_at, page.head_version, page.pending_version) == (None, 0, None)
    assert _versions(home=factory_home, page_id=page_id) == []
    assert _stamp(notes / "plan.md") == before


@pytest.mark.sqlite_only
def test_the_stamps_rollback_deletes_each_unread_page_and_the_next_upgrade_adds_the_stamp_again(
    factory_home, factory_work_item_project, notes,
):
    """A build before the stamp can't open a page with no version, so the rollback deletes each unread page, which
    that build's next listing lists again from its file. A page Cowork has read stays."""
    from alembic import command
    from sqlalchemy import inspect

    db_uri = factory_home.db_uri
    pages = _list(db_uri=db_uri, project_id=factory_work_item_project, folder=notes, files={
        "read.md": b"# Read\n", "unread.md": b"# Unread\n",
    })
    library.get_page(db_uri=db_uri, owner_user_id=OWNER, page_id=pages["read.md"])
    stamp_columns = {"file_device", "file_inode", "file_links", "file_mode", "file_size", "file_mtime_ns",
                     "file_ctime_ns"}
    engine = migration_engine(db_uri=db_uri)

    def columns(connection) -> set[str]:
        return {column["name"] for column in inspect(connection).get_columns("library_pages")}

    try:
        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            assert stamp_columns <= columns(connection)
            command.downgrade(config, BEFORE_THE_STAMP)
            assert BEFORE_THE_STAMP in lineage.factory_heads(connection=connection)
            assert not stamp_columns & columns(connection)
            assert connection.exec_driver_sql(
                "SELECT path, head_version FROM library_pages WHERE path IN ('read.md', 'unread.md')"
            ).all() == [("read.md", 1)]
        lineage.run_factory_migrations(db_uri=db_uri)
        with engine.connect() as connection:
            assert stamp_columns <= columns(connection)
    finally:
        engine.dispose()
    assert (notes / "unread.md").read_bytes() == b"# Unread\n"


def _sqlite_failure(code: int) -> OperationalError:
    """An ``OperationalError`` whose SQLite result code is ``code``."""
    failure = sqlite3.OperationalError("the store refused the write")
    failure.sqlite_errorcode = code
    return OperationalError("UPDATE library_pages", {}, failure)


def test_a_full_disk_leaves_the_start_checks_stamps_unkept_and_the_start_goes_on(
    factory_home, factory_work_item_project, notes, monkeypatch, caplog,
):
    """The stamps only spare a later check its read, so a write of them that SQLite refuses with SQLITE_FULL logs
    once and the start still keeps the edit made while the sidecar was down."""
    db_uri = factory_home.db_uri
    pages = _list(db_uri=db_uri, project_id=factory_work_item_project, folder=notes, files={
        "touched.md": b"# Touched\n", "edited.md": b"# Edited\n",
    })
    for page_id in pages.values():
        assert library.get_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id).version == 1
    os.utime(notes / "touched.md", ns=(10**18, 10**18))
    _edit(file=notes / "edited.md", body=b"# Edited\n\nWhile the sidecar was down.\n")

    def full(*, session, checks):
        raise _sqlite_failure(sqlite3.SQLITE_FULL)

    monkeypatch.setattr(library, "_keep_start_stamps", full)

    library.capture_outside_edits(db_uri=db_uri)

    assert _versions(home=factory_home, page_id=pages["edited.md"]) == [(1, "external", None), (2, "external", None)]
    assert [record.event for record in caplog.records if getattr(record, "event", None) == (
        "factory_library_start_stamps_unkept"
    )] == ["factory_library_start_stamps_unkept"]


@pytest.mark.parametrize("code", [sqlite3.SQLITE_BUSY, sqlite3.SQLITE_FULL, sqlite3.SQLITE_READONLY, sqlite3.SQLITE_IOERR])
def test_a_stamp_the_store_refuses_to_keep_never_fails_the_read(
    factory_home, factory_work_item_project, notes, monkeypatch, caplog, code,
):
    """A touched file that still holds the head is read, and its stamp is kept in a write of its own; any SQLite
    error in that write is logged, and the read answers the head."""
    db_uri = factory_home.db_uri
    page_id = _list(db_uri=db_uri, project_id=factory_work_item_project, folder=notes, files={
        "plan.md": b"# Plan\n",
    })["plan.md"]
    assert library.get_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id).version == 1
    os.utime(notes / "plan.md", ns=(10**18, 10**18))

    def refused(*, session, page, stamp):
        raise _sqlite_failure(code)

    monkeypatch.setattr(library, "_proven_stamp", refused)

    assert library.get_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id).body_markdown == "# Plan\n"
    assert any(getattr(record, "event", None) == "factory_library_stamp_unkept" for record in caplog.records)
    assert library.stored_file_stamp(page=_page(db_uri=db_uri, page_id=page_id)) != _stamp(notes / "plan.md")


def test_a_stamp_from_a_coarse_time_volume_proves_nothing_within_its_step(
    factory_home, factory_work_item_project, notes,
):
    """A modification time on a whole 10 ms step, as FAT, HFS+ and exFAT keep them, within 2 s of now may hide a
    same-size edit, so its stamp isn't kept and the next check reads the file again. An older one, or a fine time,
    is kept."""
    db_uri = factory_home.db_uri
    file = notes / "plan.md"
    page_id = _list(db_uri=db_uri, project_id=factory_work_item_project, folder=notes, files={
        "plan.md": b"# Plan\n",
    })["plan.md"]
    assert library.get_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id).version == 1
    now = time.time_ns()
    step = now - now % 10_000_000

    os.utime(file, ns=(step, step))
    assert library.check_page_file(db_uri=db_uri, page_id=page_id) == "unchanged"
    assert library.stored_file_stamp(page=_page(db_uri=db_uri, page_id=page_id)) != _stamp(file)

    os.utime(file, ns=(step - 10**10, step - 10**10))
    assert library.check_page_file(db_uri=db_uri, page_id=page_id) == "unchanged"
    assert library.stored_file_stamp(page=_page(db_uri=db_uri, page_id=page_id)) == _stamp(file)

    os.utime(file, ns=(step - 1_234_567, step - 1_234_567))
    assert library.check_page_file(db_uri=db_uri, page_id=page_id) == "unchanged"
    assert library.stored_file_stamp(page=_page(db_uri=db_uri, page_id=page_id)) == _stamp(file)


@pytest.mark.skipif(sys.platform == "win32", reason="folder descriptors on POSIX")
def test_the_first_read_reads_the_file_its_stamps_describe_when_a_folder_on_the_way_is_swapped(
    factory_home, factory_work_item_project, notes, monkeypatch,
):
    """The read and both its stamps go through one open of the page's folder. A folder swapped in on the way after
    that open holds another file by the page's name, and the page keeps the first file's bytes and stamp."""
    db_uri = factory_home.db_uri
    page_id = _list(db_uri=db_uri, project_id=factory_work_item_project, folder=notes, files={
        "plan.md": b"# Plan\n",
    })["plan.md"]
    moved = notes.with_name("notes-moved")
    stamped_snapshot, stamp = library._stamped_snapshot, library.child_stamp
    reading: list[bool] = []

    def read(*, location):
        reading.append(True)
        return stamped_snapshot(location=location)

    def swapped_after_the_open(*, folder, name):
        if reading and not moved.exists():
            notes.rename(moved)
            notes.mkdir()
            (notes / "plan.md").write_bytes(b"# Other\n")
        return stamp(folder=folder, name=name)

    with monkeypatch.context() as patch:
        patch.setattr(library, "_stamped_snapshot", read)
        patch.setattr(library, "child_stamp", swapped_after_the_open)
        assert library.get_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id).body_markdown == "# Plan\n"
    assert moved.exists()
    assert library.stored_file_stamp(page=_page(db_uri=db_uri, page_id=page_id)) == _stamp(moved / "plan.md")


def test_the_watcher_keeps_no_new_stamp_on_a_page_its_first_read_opened_meanwhile(
    factory_home, factory_work_item_project, notes, monkeypatch,
):
    """The watcher stamps an unread page with no read. A first read that lands between its stamp and its write
    makes the page version 1 with the stamp it proved, and the watcher's newer stamp would hide the later edit."""
    db_uri = factory_home.db_uri
    file = notes / "plan.md"
    page_id = _list(db_uri=db_uri, project_id=factory_work_item_project, folder=notes, files={
        "plan.md": b"# Plan\n",
    })["plan.md"]
    listed = library.stored_file_stamp(page=_page(db_uri=db_uri, page_id=page_id))
    page_file_stamp = library._page_file_stamp
    first_read: list[FileStamp] = []

    def opened_then_edited(*, location):
        if first_read:
            return page_file_stamp(location=location)
        first_read.append(_stamp(file))
        assert library.get_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id).version == 1
        _edit(file=file, body=b"# Plan\n\nEdited after the first read.\n")
        return page_file_stamp(location=location)

    with read_transaction(db_uri=db_uri) as session:
        location = library._location(session=session, page=session.get(LibraryPageRow, page_id))
    monkeypatch.setattr(library, "_page_file_stamp", opened_then_edited)

    library._follow_unread_file(db_uri=db_uri, page_id=page_id, kind="source", location=location, stored=listed)

    assert _versions(home=factory_home, page_id=page_id) == [(1, "external", None)]
    assert library.stored_file_stamp(page=_page(db_uri=db_uri, page_id=page_id)) == first_read[0]


def test_the_start_check_keeps_no_stamp_on_a_page_whose_head_moved_after_its_read(
    factory_home, factory_work_item_project, notes, monkeypatch,
):
    """The start check reads with no lock, so a save between its read and its write gives the page a head the
    stamp never proved; the write leaves that page's stamp alone."""
    db_uri = factory_home.db_uri
    page_id = _list(db_uri=db_uri, project_id=factory_work_item_project, folder=notes, files={
        "plan.md": b"# Plan\n",
    })["plan.md"]
    assert library.get_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id).version == 1
    os.utime(notes / "plan.md", ns=(10**18, 10**18))
    start_checks = library._start_checks
    checked: list[FileStamp | None] = []

    def saved_meanwhile(*, folder, heads):
        checks = start_checks(folder=folder, heads=heads)
        checked.extend(check.stamp for check in checks if check.head.page_id == page_id)
        library.save_page_version(
            db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, base_version=1, markdown="# Plan\n\nMine.\n",
            summary=None, save_id=str(uuid4()),
        )
        return checks

    monkeypatch.setattr(library, "_start_checks", saved_meanwhile)

    library.capture_outside_edits(db_uri=db_uri)

    assert checked and checked[0] is not None
    assert _page(db_uri=db_uri, page_id=page_id).head_version == 2
    assert library.stored_file_stamp(page=_page(db_uri=db_uri, page_id=page_id)) != checked[0]


@pytest.mark.usefixtures("handoff_held")
def test_restore_file_of_an_unread_page_answers_the_refusals_details(
    factory_home, factory_work_item_project, notes, library_api,
):
    """A file over the size limit names the limit, as the first read's refusal does."""
    page_id = _list(db_uri=factory_home.db_uri, project_id=factory_work_item_project, folder=notes, files={
        "plan.md": b"# Plan\n",
    })["plan.md"]
    (notes / "plan.md").write_bytes(b"#" * (LIBRARY_MAX_BODY_BYTES + 1))

    refused = library_api.post(
        f"{FACTORY_LIBRARY_PAGES_PATH}/{page_id}/file", headers=WINDOW, json={"confirmed": True},
    )

    assert (refused.status_code, refused.json()) == (409, {"detail": {
        "error": "page_file_too_large", "max_bytes": LIBRARY_MAX_BODY_BYTES,
    }})
