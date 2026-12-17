"""Recover a page's file when a delete stopped after setting it aside."""

import errno
import hashlib
import logging
import os
import re
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from cowork.factory import library, library_actions, library_folder, library_purge
from cowork.factory.contract import LIBRARY_MAX_BODY_BYTES
from cowork.factory.library_action_contracts import LibraryActionPage, LibraryActionRequest
from cowork.factory.models import FactoryProjectLibraryFolder
from cowork.factory.write_path import write_transaction
from tests.factory.library_own_folder_deletes import (
    SET_ASIDE,
    _Crash,
    _OneInodeNumber,
    _archived_page_in_own_folder,
    _crash,
    _crash_after_the_move,
    _delete_refusal,
    _downgrade_here,
    _left_in,
    _logged,
    _mark_with_nothing_aside,
    _marker,
    _marker_of,
    _warned_about,
    _warnings,
)
from tests.factory.test_factory_lineage import (
    LIBRARY_FOLDER_ROLLBACK,
    LIBRARY_FOLDER_ROLLBACK_HEADS,
    _factory_heads,
    _stored_factory_heads,
)
from tests.factory.test_library_own_folder_files import (
    POSIX_ONLY,
    _edit,
    _factory_alembic,
    _own_folder,
    _save,
    _versions,
)
from tests.factory.test_library_project_folder import OWNER, _delete_archived, _delete_project, _row, _store_page


def _hidden_below(root: Path) -> dict[str, bytes]:
    """Every file under a delete's hidden name below ``root``, by its path there."""
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*")) if SET_ASIDE.fullmatch(path.name) and path.is_file()
    }


@pytest.mark.parametrize("held", ["edit", "version"])
def test_the_next_delete_settles_a_file_a_crashed_delete_left_aside(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, held,
):
    """A crash after the delete moved the page's file aside leaves it under a hidden name in the folder, and the page
    stays archived. The next delete puts the person's edit back at its name, where it stays, or removes the file
    when it holds one of the page's versions."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(
        db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path,
    )
    words = b"# source\n\nThe person's own notes.\n"
    if held == "edit":
        _edit(file=file, body=words)

    aside = _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    assert _left_in(file.parent) == {aside: words if held == "edit" else b"# source\n"}
    assert _marker(db_uri=db_uri, page_id=page_id) == _marker_of(own=file.parent.parent, aside=aside)

    assert _delete_archived(db_uri=db_uri) == 1

    assert _left_in(file.parent) == ({file.name: words} if held == "edit" else {})
    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_unlisted_files") == [(1 if held == "edit" else 0,)]


def _trash_by_action(*, db_uri: str, project_id: str, page_id: str) -> UUID:
    """Move the page to Archived as the window's selection does, so its toast's Undo can take it out again."""
    request = LibraryActionRequest(
        request_id=uuid4(), project_id=project_id, action="trash",
        pages=[LibraryActionPage(page_id=page_id, head_version=1)],
    )
    library_actions.apply_action(db_uri=db_uri, owner=OWNER, request=request)
    return request.request_id


@pytest.mark.parametrize("held", ["edit", "version"])
@pytest.mark.parametrize("restore", ["restore", "undo"])
def test_a_restore_after_a_crashed_delete_gives_the_page_its_file_back(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, held, restore,
):
    """A crash after the delete moved the page's file aside, then a Restore of the page, or an Undo of its move to
    Archived, before the next delete: the file gets its name back first, so the page reads the person's edit, kept
    as an external version, or its own head, and nothing stays under the delete's hidden name."""
    db_uri = factory_home.db_uri
    project = factory_work_item_project
    if restore == "undo":
        folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
        page_id = _store_page(db_uri=db_uri, project_id=project, kind="source")
        file = folder / _row(db_uri=db_uri, page_id=page_id).path
        action = _trash_by_action(db_uri=db_uri, project_id=project, page_id=page_id)
    else:
        page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes.\n"
    if held == "edit":
        _edit(file=file, body=words)
    _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)

    if restore == "undo":
        library_actions.undo_action(db_uri=db_uri, owner=OWNER, project=project, action_id=action)
    else:
        library.restore_trashed_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)

    body = words if held == "edit" else b"# source\n"
    assert _left_in(file.parent) == {file.name: body}
    page = library.get_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    assert (page.file_state, page.body_markdown) == ("ok", body.decode())
    assert _versions(home=factory_home, page_id=page_id) == (
        [(1, "user"), (2, "external")] if held == "edit" else [(1, "user")]
    )


@pytest.mark.parametrize("held", ["edit", "version"])
def test_the_sidecars_start_gives_back_a_file_a_crashed_delete_left_aside(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, held,
):
    """The start's recovery puts the file a crashed delete left aside back at its name before it publishes pending
    writes, so a Restore before the next delete finds the page's file, and the next delete settles it as any delete
    does."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes.\n"
    if held == "edit":
        _edit(file=file, body=words)
    _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)

    library.recover_pending_pages(db_uri=db_uri)

    body = words if held == "edit" else b"# source\n"
    assert _left_in(file.parent) == {file.name: body}
    assert _row(db_uri=db_uri, page_id=page_id).trashed_at is not None
    library.restore_trashed_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    page = library.get_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    assert (page.file_state, page.body_markdown) == ("ok", body.decode())


@pytest.mark.parametrize("held", ["edit", "version"])
def test_a_restore_settles_a_file_left_aside_as_the_delete_does_when_another_file_took_its_name(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, caplog, held,
):
    """A sync's copy lands at the page's name while the file sits aside. The file that took the name stays, the
    person's edit goes back beside it under a kept name, and Cowork's own bytes go, since a version holds them."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes.\n"
    if held == "edit":
        _edit(file=file, body=words)
    _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    landed = b"# source\n\nA sync's copy that landed while the file sat aside.\n"
    file.write_bytes(landed)

    with caplog.at_level(logging.WARNING, logger=library_purge.__name__):
        library.restore_trashed_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)

    left = _left_in(file.parent)
    beside = [name for name in left if name != file.name]
    if held == "edit":
        assert len(beside) == 1 and beside[0].startswith(f"{file.stem} (kept ") and beside[0].endswith(".md")
        assert (left[file.name], left[beside[0]]) == (landed, words)
        assert [record.event for record in caplog.records if record.name == library_purge.__name__] == [
            "factory_library_delete_kept_beside",
        ]
    else:
        assert left == {file.name: landed}
    assert library.get_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id).body_markdown == landed.decode()


def test_a_file_a_restore_could_not_give_back_gets_its_name_back_at_the_next_start(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, caplog,
):
    """A file error while a Restore gives back a file left aside is logged, and the page still leaves Archived,
    reading its file as missing. The sidecar's next start gives the file back."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes.\n"
    _edit(file=file, body=words)
    _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)

    def unreadable(**_arguments):
        raise OSError(errno.EIO, "Input/output error")

    with monkeypatch.context() as patch, caplog.at_level(logging.WARNING, logger=library.__name__):
        patch.setattr(library_purge, "_return_set_aside", unreadable)
        library.restore_trashed_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    assert [(record.event, record.page_id) for record in caplog.records if record.name == library.__name__] == [
        ("factory_library_restore_set_aside", page_id),
    ]
    assert library.get_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id).file_state == "missing"

    library.recover_pending_pages(db_uri=db_uri)

    assert _left_in(file.parent) == {file.name: words}
    page = library.get_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    assert (page.file_state, page.body_markdown) == ("ok", words.decode())


def test_a_delete_that_cant_put_a_file_back_leaves_the_page_archived(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, caplog,
):
    """The person edits the file after the window's list was read, so the Delete dialog said the file goes. When
    files took both the page's name and the kept name while the delete checked the edit, the edit stays under the
    delete's hidden name, with a warning whose JSON log line names the hidden file, the delete answers
    ``page_file_unwritable``, and the page stays archived, so its row still finds the file: the sidecar's next start
    puts it back beside them."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    edited = b"# source\n\nThe person's edit from last week.\n"
    landed = b"# source\n\nA sync's copy that landed during the delete.\n"
    taken = file.with_name(f"{file.stem} (kept 000000).md")
    _edit(file=file, body=edited)
    check = library_purge._holds_a_stored_version

    def landed_meanwhile(**arguments):
        file.write_bytes(landed)
        taken.write_bytes(b"Another file under the kept name.\n")
        return check(**arguments)

    with monkeypatch.context() as patch, caplog.at_level(logging.WARNING, logger=library_purge.__name__):
        patch.setattr(library_purge, "_holds_a_stored_version", landed_meanwhile)
        patch.setattr(library_purge, "kept_name", lambda name: taken.name)
        assert _delete_refusal(db_uri=db_uri, page_id=page_id, keep_file=False) == "page_file_unwritable"

    assert _row(db_uri=db_uri, page_id=page_id).trashed_at is not None
    left = _left_in(file.parent)
    aside = [name for name in left if SET_ASIDE.fullmatch(name)]
    assert len(aside) == 1 and left[aside[0]] == edited
    assert {
        "event": "factory_library_delete_set_aside", "page_id": page_id, "set_aside_file": str(file.parent / aside[0]),
    } in [_logged(record) for record in caplog.records if record.name == library_purge.__name__]
    assert _marker(db_uri=db_uri, page_id=page_id) == _marker_of(own=file.parent.parent, aside=aside[0])

    library.recover_pending_pages(db_uri=db_uri)

    left = _left_in(file.parent)
    beside = [name for name in left if name not in (file.name, taken.name)]
    assert len(beside) == 1 and beside[0].startswith(f"{file.stem} (kept ")
    assert (left[file.name], left[taken.name], left[beside[0]]) == (
        landed, b"Another file under the kept name.\n", edited,
    )


def test_a_page_whose_file_sits_aside_in_a_library_folder_that_is_away_stays_archived_until_it_is_back(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, caplog,
):
    """A crash after the delete moved the person's edit aside, then the drive with the project's own Library folder
    goes away before the next start. The page's marker still records the hidden file, and the folder it records is
    away, so neither the start nor the delete reads the missing folder as "nothing of the page is left": each logs a
    warning that names the folder and the hidden file, and the page stays archived with its marker while the
    folder is away. Once the folder is back under its name, the next delete puts the edit back at the page's name,
    keeps it there as the person's file, and only then deletes the page."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    _edit(file=file, body=words)
    aside = _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    original = tmp_path / "Team notes"
    moved = original.with_name("Team notes (drive away)")
    original.rename(moved)

    with caplog.at_level(logging.WARNING):
        library.recover_pending_pages(db_uri=db_uri)
        refusals = [_delete_refusal(db_uri=db_uri, page_id=page_id) for _ in range(2)]

    assert refusals == ["page_file_unwritable"] * 2
    assert _left_in(moved / file.parent.name) == {aside: words}
    assert _warnings(caplog=caplog, logger_name=library.__name__) == [
        ("factory_library_start_set_aside", page_id, "ENOENT"),
    ]
    assert [
        (record.event, record.library_folder, record.set_aside_file, record.reason) for record in caplog.records
        if record.name == library_purge.__name__
    ] == [("factory_library_set_aside_unreachable", str(original), str(file.parent / aside), "ENOENT")] * 3
    row = _row(db_uri=db_uri, page_id=page_id)
    assert row.trashed_at is not None
    assert _marker(db_uri=db_uri, page_id=page_id) == _marker_of(own=original, aside=aside)

    moved.rename(original)
    assert _delete_archived(db_uri=db_uri) == 1

    assert _left_in(file.parent) == {file.name: words}
    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_pages WHERE page_id = ?", parameters=(page_id,)) == [
        (0,),
    ]
    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_unlisted_files") == [(1,)]


def test_a_drive_unplugged_during_the_delete_leaves_the_page_and_its_marker_until_the_drive_is_back(
    factory_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """No crash: the drive goes away right after the move, so the check and the put-back both fail with EIO, and the
    page stays archived with its marker naming the hidden file. The next delete runs while the drive is still away
    and leaves the page again. Once the drive is back, the sidecar's next start gives the edit back at its name and
    clears the marker, and the delete after it keeps the edit as the person's file."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    _edit(file=file, body=words)
    own = tmp_path / "Team notes"
    away = own.with_name("Team notes (drive away)")

    def yanked(**_arguments):
        raise OSError(errno.EIO, "Input/output error")

    with monkeypatch.context() as patch:
        # The list's read of the file and the delete's check both go through ``_whole_file``.
        patch.setattr(library_purge, "_whole_file", yanked)
        patch.setattr(library_purge, "_publish_set_aside", yanked)
        # The list read the file before the drive went, so its dialog said the file goes.
        assert _delete_refusal(db_uri=db_uri, page_id=page_id, keep_file=False) == "page_file_unwritable"
    [aside] = _left_in(file.parent)
    assert SET_ASIDE.fullmatch(aside) and _left_in(file.parent)[aside] == words
    own.rename(away)

    assert _delete_archived(db_uri=db_uri) == 0
    assert _marker(db_uri=db_uri, page_id=page_id) == _marker_of(own=own, aside=aside)

    away.rename(own)
    library.recover_pending_pages(db_uri=db_uri)

    assert _left_in(file.parent) == {file.name: words}
    assert _row(db_uri=db_uri, page_id=page_id).trashed_at is not None
    assert _marker(db_uri=db_uri, page_id=page_id) is None
    assert _delete_archived(db_uri=db_uri) == 1
    assert _left_in(file.parent) == {file.name: words}
    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_unlisted_files") == [(1,)]


@pytest.mark.parametrize("next_run", ["start", "delete"])
def test_a_crash_between_the_deletes_mark_and_its_move_leaves_a_marker_that_clears_and_the_delete_goes_on(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, next_run,
):
    """The delete commits the page's marker in a write of its own and moves the file in the next. A crash between the
    two leaves the marker with no file under its name, and the page's file where it was. The folder is there, the
    name is empty and a walk of the Library folder finds it nowhere, so the move never happened: the sidecar's next
    start clears the marker and leaves the page archived. A delete before that start, as another sidecar on the
    store runs, looks only where the marker records the file, finds nothing there, and refuses with the marker kept,
    since only the start walks the Library folder. The delete after the start goes on and removes Cowork's own
    bytes."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)

    class Crash(BaseException):
        pass

    def crash(*_arguments):
        raise Crash

    with monkeypatch.context() as patch:
        patch.setattr(library_purge, "dir_rename", crash)
        with pytest.raises(Crash):
            library.delete_archived(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, keep_file=False)
    assert _marker(db_uri=db_uri, page_id=page_id) is not None
    assert _left_in(file.parent) == {file.name: b"# source\n"}

    marker = _marker(db_uri=db_uri, page_id=page_id)
    if next_run == "delete":
        assert _delete_refusal(db_uri=db_uri, page_id=page_id) == "page_file_unwritable"
        assert _marker(db_uri=db_uri, page_id=page_id) == marker
        assert _left_in(file.parent) == {file.name: b"# source\n"}
    library.recover_pending_pages(db_uri=db_uri)
    assert _row(db_uri=db_uri, page_id=page_id).trashed_at is not None
    assert _marker(db_uri=db_uri, page_id=page_id) is None
    assert _left_in(file.parent) == {file.name: b"# source\n"}
    assert _delete_archived(db_uri=db_uri) == 1

    assert _left_in(file.parent) == {}
    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_pages WHERE page_id = ?", parameters=(page_id,)) == [
        (0,),
    ]


def test_the_delete_of_a_page_whose_kind_folder_the_person_deleted_goes_on(
    factory_home, factory_work_item_project, tmp_path,
):
    """A page with no marker whose folder isn't there has nothing left in it to settle, so the delete gives it no
    marker and goes on: a kind folder the person deleted never keeps its pages archived."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    shutil.rmtree(file.parent)

    assert _delete_archived(db_uri=db_uri) == 1

    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_pages WHERE page_id = ?", parameters=(page_id,)) == [
        (0,),
    ]
    assert not file.parent.exists()


def test_the_start_looks_only_in_the_folder_of_a_page_whose_marker_names_a_file(
    factory_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """The start reads only the pages that have a marker, gives back only their files, opens only their folders,
    and looks there for exactly the name each marker holds. A page Cowork made in the same project's folder with no
    marker is never looked at, and a file beside it that looks like a delete's hidden name stays as it is."""
    db_uri = factory_home.db_uri
    project = factory_work_item_project
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    _edit(file=file, body=words)
    _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    other_id = _store_page(db_uri=db_uri, project_id=project, kind="answer")
    other = tmp_path / "Team notes" / _row(db_uri=db_uri, page_id=other_id).path
    lookalike = other.with_name(
        f".cowork-purge-{hashlib.sha256(os.fsencode(other.name)).hexdigest()[:12]}-{'0' * 16}.purge",
    )
    lookalike.write_bytes(b"Not a file any delete moved.\n")
    given, opened = [], []
    give_back, page_folder = library_purge.return_set_aside_files_in_transaction, library_purge._page_folder

    def recorded_give_back(*, session, page, walk):
        given.append((page.page_id, walk))
        give_back(session=session, page=page, walk=walk)

    def recorded_folder(*, folder, create):
        opened.append(folder.path())
        return page_folder(folder=folder, create=create)

    monkeypatch.setattr(library_purge, "return_set_aside_files_in_transaction", recorded_give_back)
    monkeypatch.setattr(library_purge, "_page_folder", recorded_folder)

    library.recover_pending_pages(db_uri=db_uri)

    assert (given, opened) == ([(page_id, True)], [file.parent])
    assert _left_in(file.parent) == {file.name: words}
    assert _left_in(other.parent) == {other.name: b"# answer\n", lookalike.name: b"Not a file any delete moved.\n"}
    assert _marker(db_uri=db_uri, page_id=page_id) is None


def test_the_start_gives_back_without_removing_the_file_of_a_page_whose_projects_own_folder_no_row_places(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, caplog,
):
    """The marker records the Library folder the delete moved the file in, so the start finds the file there when no
    folder row places the page in that folder any more and the store's Library folder has a folder of the same kind.
    That folder is no longer Cowork's, so the start gives the file back at the page's name even though it holds one
    of the page's versions, unlinks nothing, and clears the marker."""
    db_uri = factory_home.db_uri
    project = factory_work_item_project
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    with write_transaction(db_uri=db_uri) as session:
        session.delete(session.get(FactoryProjectLibraryFolder, UUID(project)))
    (factory_home.home / "library" / project / "source").mkdir(parents=True)

    with caplog.at_level(logging.WARNING):
        library.recover_pending_pages(db_uri=db_uri)

    assert [record.event for record in caplog.records if getattr(record, "page_id", None) == page_id] == []
    assert _left_in(file.parent) == {file.name: b"# source\n"}
    assert _marker(db_uri=db_uri, page_id=page_id) is None
    assert _left_in(factory_home.home / "library" / project / "source") == {}


@pytest.mark.parametrize("case", ["name", "kept", "kept-same-size", "copy", "renamed", "twin"])
def test_the_downgrade_gives_back_a_file_a_delete_left_aside_before_any_start_of_this_build(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, case,
):
    """A crash after the delete moved the person's edit aside, then a downgrade to the preceding build before any
    start of this one gives the file back. The preceding build knows no hidden name, so the downgrade puts the file
    back at the page's name, or beside a file that took the name under a kept name, and a volume with no hard link
    gets it by a copy to a file created only where no name is. In a kind folder the person renamed, a walk of the
    Library folder finds the file and gives it back there. When a crash between a give-back's hard link and its
    unlink left the page's name on the very file, only the hidden name goes, and a file of the very same size with
    other bytes at the page's name is never read as the hidden file. Each case ends at the preceding build's head,
    with no marker columns."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    landed = b"# source\n\nA sync's copy that took the name.\n"
    _edit(file=file, body=words)
    aside = _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    holder = file.parent
    if case == "kept":
        file.write_bytes(landed)
    elif case == "kept-same-size":
        landed = words.replace(b"own", b"OWN")
        file.write_bytes(landed)
    elif case == "copy":
        def no_hard_link(*_arguments, **_keywords):
            raise OSError(errno.ENOTSUP, "Operation not supported")

        monkeypatch.setattr(os, "link", no_hard_link)
    elif case == "renamed":
        holder = file.parent.with_name("Sources")
        file.parent.rename(holder)
    elif case == "twin":
        os.link(file.parent / aside, file)

    heads = _downgrade_here(db_uri=db_uri)

    left = _left_in(holder)
    assert aside not in left
    assert os.stat(holder / file.name).st_nlink == 1
    if case.startswith("kept"):
        beside = [name for name in left if name != file.name]
        assert len(beside) == 1 and beside[0].startswith(f"{file.stem} (kept ") and beside[0].endswith(".md")
        assert (left[file.name], left[beside[0]]) == (landed, words)
    else:
        assert left == {file.name: words}
    assert heads == LIBRARY_FOLDER_ROLLBACK_HEADS
    columns = [row[1] for row in factory_home.rows(sql="PRAGMA table_info(library_pages)")]
    assert not {"set_aside_root", "set_aside_path"} & set(columns)


def test_a_kind_folder_renamed_and_kept_gets_the_edit_back_in_it_at_the_next_start_and_the_page_is_deleted(
    factory_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """A crash after the delete moved the person's edit aside, then the person renames the page's kind folder and
    keeps the new name. The marker records the hidden file's path in the project's own Library folder, so the next
    start finds no file there, walks the Library folder for the hidden name, and gives the edit back at the page's
    name in the renamed folder, where it stays the person's file. The marker clears, and the next delete reads the
    page's missing kind folder as nothing of the page left and deletes it."""
    db_uri = factory_home.db_uri
    own = tmp_path / "Team notes"
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    _edit(file=file, body=words)
    aside = _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    assert _marker(db_uri=db_uri, page_id=page_id) == _marker_of(own=own, aside=aside)
    renamed = file.parent.with_name("Sources")
    file.parent.rename(renamed)

    library.recover_pending_pages(db_uri=db_uri)

    assert _left_in(renamed) == {file.name: words}
    assert _marker(db_uri=db_uri, page_id=page_id) is None
    assert _row(db_uri=db_uri, page_id=page_id).trashed_at is not None

    assert _delete_archived(db_uri=db_uri) == 1

    assert _left_in(renamed) == {file.name: words}
    assert not file.parent.exists()
    assert _hidden_below(own) == {}
    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_pages WHERE page_id = ?", parameters=(page_id,)) == [
        (0,),
    ]


@pytest.mark.parametrize("remade_by", ["another-page", "restore-file", "save"])
def test_a_kind_folder_cowork_makes_again_under_a_renamed_ones_name_never_strands_the_edit(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, remade_by,
):
    """A crash after the delete moved the person's edit aside, then the person renames the kind folder while the
    sidecar is down. Cowork makes the kind folder again under its old name when it publishes another page of that
    kind, or when the person restores the page and runs Restore file or saves it. Neither the start, the Restore,
    nor the delete after them reads the new folder's missing hidden name as settled: each walk of the Library folder
    finds the edit in the renamed folder, gives it back there at the page's name, and no file stays under a hidden
    name with no row recording it."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    own = tmp_path / "Team notes"
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    _edit(file=file, body=words)
    _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    renamed = file.parent.with_name("Old sources")
    file.parent.rename(renamed)

    library.recover_pending_pages(db_uri=db_uri)
    if remade_by == "another-page":
        _store_page(db_uri=db_uri, project_id=project, kind="source")
    else:
        library.restore_trashed_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
        if remade_by == "restore-file":
            library.restore_page_file(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, confirmed=False)
        else:
            _save(db_uri=db_uri, page_id=page_id, base_version=1, markdown="# source\n\nTyped in Cowork.\n")
    assert file.parent.is_dir()
    library.recover_pending_pages(db_uri=db_uri)
    _delete_archived(db_uri=db_uri)

    assert _hidden_below(own) == {}
    assert _left_in(renamed) == {file.name: words}
    assert _marker(db_uri=db_uri, page_id=page_id) is None


@pytest.mark.parametrize("then", ["save", "archive-again-and-delete"])
def test_a_restore_and_a_save_after_a_kind_folder_rename_leave_no_hidden_file(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, then,
):
    """A crash after the delete moved the person's edit aside, then the person renames the kind folder and keeps the
    new name, restores the page from Archived and saves it from the window, which makes the kind folder again
    under its old name. The Restore looks only where the marker records the file, finds no folder there, and
    leaves the marker with a warning, so the save writes a new file in the new folder. The sidecar's next start
    walks the Library folder and gives the edit back in the renamed folder, and a later trip to Archived and delete
    settles only the saved file."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    own = tmp_path / "Team notes"
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    _edit(file=file, body=words)
    _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    renamed = file.parent.with_name("Sources")
    file.parent.rename(renamed)

    marker = _marker(db_uri=db_uri, page_id=page_id)
    library.restore_trashed_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    assert _marker(db_uri=db_uri, page_id=page_id) == marker
    assert _hidden_below(renamed) != {}
    row = _row(db_uri=db_uri, page_id=page_id)
    _save(db_uri=db_uri, page_id=page_id, base_version=row.head_version, markdown="# source\n\nTyped in the window.\n")
    library.recover_pending_pages(db_uri=db_uri)
    assert _marker(db_uri=db_uri, page_id=page_id) is None
    if then == "archive-again-and-delete":
        library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
        assert _delete_archived(db_uri=db_uri) == 1
        assert not file.exists()
    else:
        assert file.read_bytes() == b"# source\n\nTyped in the window.\n"

    assert _hidden_below(own) == {}
    assert _left_in(renamed) == {file.name: words}


@pytest.mark.parametrize("held", ["edit", "version"])
@pytest.mark.parametrize("next_run", ["delete", "start-then-delete"])
def test_a_new_page_of_the_same_kind_after_a_kind_folder_rename_never_strands_the_moved_file(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, next_run, held,
):
    """No action on the page at all: after the person renames the kind folder, an agent's new page of that kind is
    published into a new kind folder under the old name before any start or delete settles the marker, so the page
    lives in the folder its marker names again. That folder lacks the hidden name. A delete before the next start
    looks only there, so it refuses and the page keeps its marker. The next start walks the Library folder, finds
    the moved file in the renamed folder, gives it back there as a visible file, even one that holds a version of
    the page, since the renamed folder is the person's, and the delete after it deletes the page."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    own = tmp_path / "Team notes"
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n" if held == "edit" else b"# source\n"
    if held == "edit":
        _edit(file=file, body=words)
    _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    renamed = file.parent.with_name("Sources")
    file.parent.rename(renamed)
    other = _store_page(db_uri=db_uri, project_id=project, kind="source")
    assert file.parent.is_dir()

    if next_run == "delete":
        marker = _marker(db_uri=db_uri, page_id=page_id)
        assert _delete_archived(db_uri=db_uri) == 0
        assert _marker(db_uri=db_uri, page_id=page_id) == marker
    library.recover_pending_pages(db_uri=db_uri)
    assert _marker(db_uri=db_uri, page_id=page_id) is None
    assert _delete_archived(db_uri=db_uri) == 1

    assert _hidden_below(own) == {}
    assert _left_in(renamed) == {file.name: words}
    assert _left_in(file.parent) == {Path(_row(db_uri=db_uri, page_id=other).path).name: b"# source\n"}


#: Where each row of the walk's test moves the kind folder in the Library folder: a place the Library's own walk
#: leaves out.
LEFT_OUT = {
    "git": ".git",
    "dot-folder-below": "Archive/.old",
    "node_modules": "site/node_modules",
    "worktrees-folder": "_Cowork-Factory",
    "windows-recycle-bin": "$Recycle.Bin/S-1-5-21-1000",
    "windows-system-volume-information": "System Volume Information",
}


@pytest.mark.parametrize("moved_into", ["link", *LEFT_OUT])
@pytest.mark.parametrize("next_run", ["start-then-delete", "downgrade"])
def test_the_walk_enters_no_link_and_no_folder_the_librarys_own_walk_leaves_out(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, next_run, moved_into,
):
    """A crash after the delete moved the person's edit aside, then the person moves the kind folder out of the
    Library folder and links it back in under another name, or moves it into a folder the Library's own walk
    leaves out: the Library folder's ``.git`` folder, a dot folder further down, ``node_modules``, the folder
    Factory keeps worktrees in, in another case, or Windows' Recycle Bin or ``System Volume Information`` on a drive
    Windows also uses. The start's walk and the downgrade's leave out the same folders, so
    neither finds the hidden name: the start clears the marker and the Delete then removes the page, or the downgrade
    reaches the preceding build's head, and the file stays where the person put it, under its hidden name, byte for
    byte."""
    db_uri = factory_home.db_uri
    own = tmp_path / "Team notes"
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    _edit(file=file, body=words)
    aside = _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    if moved_into == "link":
        holder = tmp_path / "Elsewhere" / "source"
        holder.parent.mkdir()
        file.parent.rename(holder)
        (own / "Sources").symlink_to(holder, target_is_directory=True)
    else:
        holder = own / LEFT_OUT[moved_into] / "source"
        holder.parent.mkdir(parents=True)
        file.parent.rename(holder)

    if next_run == "downgrade":
        down = _factory_alembic("downgrade", LIBRARY_FOLDER_ROLLBACK, db_uri=db_uri)
        assert down.returncode == 0, down.stdout + down.stderr
        assert _stored_factory_heads(store=factory_home) == LIBRARY_FOLDER_ROLLBACK_HEADS
    else:
        library.recover_pending_pages(db_uri=db_uri)
        assert _marker(db_uri=db_uri, page_id=page_id) is None
        assert _delete_archived(db_uri=db_uri) == 1
    assert _left_in(holder) == {aside: words}


@pytest.mark.parametrize("next_run", ["start", "downgrade"])
def test_the_start_and_the_downgrade_give_the_file_back_in_the_first_folder_depth_first_in_name_order(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, next_run,
):
    """A crash after the delete moved the person's edit aside, then the person moves the kind folder to
    ``Archive/Sources`` and copies it to ``Notes``, so two folders below the Library folder hold the hidden name,
    two levels down and one level down. The start and the downgrade walk the same way, depth first in name order,
    so each gives the edit back in ``Archive/Sources``, and the copy in ``Notes`` stays under the hidden name where
    the person put it."""
    db_uri = factory_home.db_uri
    own = tmp_path / "Team notes"
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    _edit(file=file, body=words)
    aside = _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    first, copy = own / "Archive" / "Sources", own / "Notes"
    first.parent.mkdir()
    file.parent.rename(first)
    shutil.copytree(first, copy)

    if next_run == "start":
        library.recover_pending_pages(db_uri=db_uri)
        assert _marker(db_uri=db_uri, page_id=page_id) is None
    else:
        down = _factory_alembic("downgrade", LIBRARY_FOLDER_ROLLBACK, db_uri=db_uri)
        assert down.returncode == 0, down.stdout + down.stderr

    assert _left_in(first) == {file.name: words}
    assert _left_in(copy) == {aside: words}


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads a folder it may not read")
@pytest.mark.parametrize("where", ["off-its-path", "kind-folder", "library-folder"])
def test_a_walk_leaves_out_a_folder_it_cant_read_unless_the_folder_is_on_the_markers_path(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, caplog, where,
):
    """A crash after the delete moved the person's edit aside. Off the marker's path, the person moves the kind
    folder into a folder the sidecar may not read: the walk leaves that folder out, as the Library's own walk does,
    so the start finds the hidden name nowhere and clears the marker, the Delete removes the page, and the edit stays
    under its hidden name where the person put it. On the marker's path, the person makes the kind folder itself
    unreadable, or renames the kind folder and makes the Library folder one that can be entered but not listed
    (mode 0333): the start keeps the marker with a warning that names the Library folder and the hidden file's
    recorded path, the delete leaves the page archived, and the downgrade refuses and says to make the folder
    readable. Once the folder can be read, the next start gives the edit back at the page's name."""
    db_uri = factory_home.db_uri
    own = tmp_path / "Team notes"
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    _edit(file=file, body=words)
    aside = _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    locked, holder, mode = {
        "off-its-path": (own / "Locked", own / "Locked" / "source", 0),
        "kind-folder": (file.parent, file.parent, 0),
        "library-folder": (own, own / "Sources", 0o333),
    }[where]
    if where == "off-its-path":
        locked.mkdir()
    if holder != file.parent:
        file.parent.rename(holder)
    locked.chmod(mode)
    try:
        with caplog.at_level(logging.WARNING):
            library.recover_pending_pages(db_uri=db_uri)
            refusal = _delete_refusal(db_uri=db_uri, page_id=page_id)
        refused = None if where == "off-its-path" else _factory_alembic("downgrade", LIBRARY_FOLDER_ROLLBACK, db_uri=db_uri)
    finally:
        locked.chmod(0o755)

    if where == "off-its-path":
        assert refusal is None
        assert _warned_about(caplog=caplog, page_id=page_id) == []
        assert _row(db_uri=db_uri, page_id=page_id) is None
        assert _left_in(holder) == {aside: words}
        return
    assert refusal == "page_file_unwritable"
    assert [
        (record.event, record.library_folder, record.set_aside_file, record.reason) for record in caplog.records
        if record.name == library_purge.__name__
    ] == [("factory_library_set_aside_unreachable", str(own), str(file.parent / aside), "EACCES")] * 2
    assert _warnings(caplog=caplog, logger_name=library.__name__) == [
        ("factory_library_start_set_aside", page_id, "EACCES"),
    ]
    assert refused.returncode != 0
    assert "EACCES: a folder on its path is there but can't be read or written: make it readable and writable" in (
        refused.stderr
    )
    assert _stored_factory_heads(store=factory_home) == _factory_heads()
    assert _marker(db_uri=db_uri, page_id=page_id) == _marker_of(own=own, aside=aside)
    assert _left_in(holder) == {aside: words}

    library.recover_pending_pages(db_uri=db_uri)

    assert _left_in(holder) == {file.name: words}
    assert _marker(db_uri=db_uri, page_id=page_id) is None


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads a folder it may not read")
@pytest.mark.parametrize("mode", [0o333, 0o111], ids=["0333", "0111"])
@pytest.mark.parametrize("next_run", ["start-then-delete", "downgrade"])
def test_the_start_and_the_downgrade_leave_out_a_folder_off_the_markers_path_that_can_be_entered_but_not_listed(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, next_run, mode,
):
    """A crash after the delete moved the person's edit aside, then the person renames the kind folder to ``Sources``
    and makes it a folder that can be entered but not listed (mode 0333 or 0111), off the marker's path. Both walks
    read a folder before they look in it, so the start's walk and the downgrade's leave it out alike: the start
    clears the marker and the Delete then removes the page, or the downgrade reaches the preceding build's head, and
    the edit stays under its hidden name where the person put it."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    _edit(file=file, body=words)
    aside = _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    holder = file.parent.with_name("Sources")
    file.parent.rename(holder)
    holder.chmod(mode)
    try:
        if next_run == "downgrade":
            down = _factory_alembic("downgrade", LIBRARY_FOLDER_ROLLBACK, db_uri=db_uri)
        else:
            library.recover_pending_pages(db_uri=db_uri)
            marker = _marker(db_uri=db_uri, page_id=page_id)
            deleted = _delete_archived(db_uri=db_uri)
    finally:
        holder.chmod(0o755)

    if next_run == "downgrade":
        assert down.returncode == 0, down.stdout + down.stderr
        assert _stored_factory_heads(store=factory_home) == LIBRARY_FOLDER_ROLLBACK_HEADS
    else:
        assert marker is None
        assert deleted == 1
        assert _row(db_uri=db_uri, page_id=page_id) is None
    assert _left_in(holder) == {aside: words}


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads a folder it may not read")
@pytest.mark.parametrize("blocker", [".Trashes", "postgres-data"])
@pytest.mark.parametrize("trigger", ["busy-writer", "crash-before-the-move", "crash-after-the-unlink"])
@pytest.mark.parametrize("next_run", ["start-then-delete", "downgrade"])
def test_a_folder_the_sidecar_may_not_read_beside_the_page_never_keeps_a_marked_page_archived(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, caplog, next_run, trigger, blocker,
):
    """A delete left a page's marker with no file under its hidden name, and the Library folder also holds a folder
    the sidecar may not read, beside the page's kind folder: ``.Trashes`` with the mode Finder gives it at a
    volume's root (01333), or a database's data folder (mode 000). The walk for the hidden name leaves that folder
    out, as the Library's own walk does, so the next start finds the name nowhere and clears the marker, and the
    delete removes the page with Cowork's own bytes; or the downgrade finds nothing to give back and reaches the
    preceding build's head. The folder the sidecar may not read stays as it was."""
    db_uri = factory_home.db_uri
    own = tmp_path / "Team notes"
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    blocked = own / blocker
    blocked.mkdir()
    (blocked / "unrelated").write_bytes(b"Not the page's.\n")
    blocked.chmod(0o1333 if blocker == ".Trashes" else 0)
    try:
        _mark_with_nothing_aside(home=factory_home, page_id=page_id, monkeypatch=monkeypatch, trigger=trigger)
        caplog.clear()
        if next_run == "downgrade":
            down = _factory_alembic("downgrade", LIBRARY_FOLDER_ROLLBACK, db_uri=db_uri)
        else:
            with caplog.at_level(logging.WARNING):
                deleted = []
                for _ in range(2):
                    library.recover_pending_pages(db_uri=db_uri)
                    deleted.append(_delete_archived(db_uri=db_uri))
    finally:
        blocked.chmod(0o755)

    if next_run == "downgrade":
        assert down.returncode == 0, down.stdout + down.stderr
        assert _stored_factory_heads(store=factory_home) == LIBRARY_FOLDER_ROLLBACK_HEADS
        assert file.exists() == (trigger != "crash-after-the-unlink")
    else:
        assert deleted == [1, 0]
        assert _warned_about(caplog=caplog, page_id=page_id) == []
        assert _row(db_uri=db_uri, page_id=page_id) is None
        assert not file.exists()
    assert _hidden_below(own) == {}
    assert _left_in(blocked) == {"unrelated": b"Not the page's.\n"}


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads a folder it may not read")
def test_a_renamed_kind_folders_edit_comes_back_past_a_trashes_folder_the_sidecar_may_not_read(
    factory_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """A crash after the delete moved the person's edit aside, then the person renames the kind folder, in a Library
    folder that holds ``.Trashes`` as Finder makes it at a volume's root. The walk leaves ``.Trashes`` out, which
    sorts before the renamed folder, so the start gives the edit back at the page's name in the renamed folder, and
    the next Delete removes the page."""
    db_uri = factory_home.db_uri
    own = tmp_path / "Team notes"
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    _edit(file=file, body=words)
    _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    renamed = file.parent.with_name("Sources")
    file.parent.rename(renamed)
    trashes = own / ".Trashes"
    trashes.mkdir()
    trashes.chmod(0o1333)
    try:
        library.recover_pending_pages(db_uri=db_uri)
        assert _marker(db_uri=db_uri, page_id=page_id) is None
        assert _delete_archived(db_uri=db_uri) == 1
    finally:
        trashes.chmod(0o755)

    assert _left_in(renamed) == {file.name: words}
    assert _row(db_uri=db_uri, page_id=page_id) is None


def test_a_second_sidecars_move_under_a_fresh_marker_then_a_kind_folder_rename_never_strands_the_edit(
    factory_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """Sidecar A's delete commits the page's marker. Before A's delete write, sidecar B on the same store deletes the
    same page: B's first write finds A's marker, looks for its file only where the marker records it, finds nothing
    there, since A hasn't moved it yet, and refuses with ``page_file_unwritable``, so B moves nothing. The person
    then renames the kind folder. A's write finds its own marker unchanged and the kind folder gone, so nothing of
    the page is left where it lives: the page goes, and the person's edit stays at the page's name in the renamed
    folder."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    _edit(file=file, body=words)
    renamed = file.parent.with_name("Sources")
    write, writes = library.write_transaction, []

    @contextmanager
    def b_runs_between_as_mark_and_as_delete(*, db_uri: str) -> Iterator:
        writes.append(db_uri)
        if len(writes) == 2:
            marker = _marker(db_uri=db_uri, page_id=page_id)
            with monkeypatch.context() as patch:
                patch.setattr(library, "write_transaction", write)
                assert _delete_refusal(db_uri=db_uri, page_id=page_id, keep_file=False) == "page_file_unwritable"
            assert _left_in(file.parent) == {file.name: words}
            assert _marker(db_uri=db_uri, page_id=page_id) == marker
            file.parent.rename(renamed)
        with write(db_uri=db_uri) as session:
            yield session

    with monkeypatch.context() as patch:
        patch.setattr(library, "write_transaction", b_runs_between_as_mark_and_as_delete)
        assert _delete_refusal(db_uri=db_uri, page_id=page_id, keep_file=False) is None

    assert _left_in(renamed) == {file.name: words}
    assert _row(db_uri=db_uri, page_id=page_id) is None


def test_a_second_sidecars_move_between_a_kept_files_two_writes_comes_back_before_the_page_goes(
    factory_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """Sidecar A's delete, told to keep the page's file, marks nothing. Between its two writes, sidecar B on the same
    store deletes the same page, told the file goes: B marks the move, moves the person's edit under its hidden name,
    and ends before it settles it. A's write finds B's marker, gives the edit back at the page's name, where that
    marker records it, and only then deletes the page, whose file stays and whose path is recorded."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    path = _row(db_uri=db_uri, page_id=page_id).path
    words = b"# source\n\nThe person's own notes, in no version.\n"
    _edit(file=file, body=words)
    write, writes = library.write_transaction, []

    @contextmanager
    def b_runs_between_as_writes(*, db_uri: str) -> Iterator:
        writes.append(db_uri)
        if len(writes) == 2:
            with monkeypatch.context() as patch:
                patch.setattr(library, "write_transaction", write)
                patch.setattr(library_purge, "_settle_set_aside", _crash)
                with pytest.raises(_Crash):
                    library.delete_archived(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, keep_file=False)
            assert [SET_ASIDE.fullmatch(name) is not None for name in _left_in(file.parent)] == [True]
            assert _marker(db_uri=db_uri, page_id=page_id) is not None
        with write(db_uri=db_uri) as session:
            yield session

    with monkeypatch.context() as patch:
        patch.setattr(library, "write_transaction", b_runs_between_as_writes)
        assert _delete_refusal(db_uri=db_uri, page_id=page_id, keep_file=True) is None

    assert _left_in(file.parent) == {file.name: words}
    assert _row(db_uri=db_uri, page_id=page_id) is None
    assert factory_home.rows(sql="SELECT path FROM library_unlisted_files") == [(path,)]


@pytest.mark.parametrize("then", ["kept-project", "project-deleted"])
def test_a_library_folder_the_person_moved_away_keeps_the_marker_and_the_page_until_it_is_back(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, caplog, then,
):
    """A crash after the delete moved the person's edit aside, then the person moves the whole Library folder
    elsewhere and puts nothing in its place, with the project kept or deleted. A Library folder that isn't there
    reads as a drive that is away, never as a file the person moved: each start and each delete warns with the folder
    and the hidden file's recorded path, and the page stays archived with its marker, its edit under the hidden
    name in the moved folder. Once the folder is back, the next start gives the edit back at the page's name, and
    the Delete removes the page."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    own = tmp_path / "Team notes"
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    _edit(file=file, body=words)
    aside = _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    moved = tmp_path / "Archive" / own.name
    moved.parent.mkdir()
    own.rename(moved)
    if then == "project-deleted":
        _delete_project(db_uri=db_uri, project_id=project)

    with caplog.at_level(logging.WARNING):
        deleted = []
        for _ in range(2):
            library.recover_pending_pages(db_uri=db_uri)
            deleted.append(_delete_archived(db_uri=db_uri))

    assert deleted == [0, 0]
    assert [
        (record.event, record.library_folder, record.set_aside_file) for record in caplog.records
        if record.name == library_purge.__name__
    ] == [("factory_library_set_aside_unreachable", str(own), str(file.parent / aside))] * 4
    assert _marker(db_uri=db_uri, page_id=page_id) == _marker_of(own=own, aside=aside)
    assert _left_in(moved / file.parent.name) == {aside: words}

    moved.rename(own)
    library.recover_pending_pages(db_uri=db_uri)
    assert _delete_archived(db_uri=db_uri) == 1

    assert _left_in(file.parent) == {file.name: words}
    assert _row(db_uri=db_uri, page_id=page_id) is None


@pytest.mark.parametrize("held", ["edit", "version"])
@pytest.mark.parametrize("next_run", ["start-then-delete", "delete"])
@pytest.mark.parametrize("gone", ["project", "folder-row"])
def test_a_page_whose_project_went_while_its_file_sits_aside_gives_the_file_back_before_it_goes(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, held, next_run, gone,
):
    """A crash after the delete moved the page's file aside, then the person deletes the project, whose cascade
    takes its Library folder's row, so the page now lives in the store's Library folder. The marker still records
    the project's former Library folder, so the start, or the delete with no start before it, gives the file back
    there at the page's name, as a visible file, never unlinked, since that folder is no longer Cowork's: the
    person's edit and Cowork's own bytes alike. Only then does the delete remove the page."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    own = tmp_path / "Team notes"
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    body = b"# source\n\nThe person's own notes, in no version.\n" if held == "edit" else b"# source\n"
    if held == "edit":
        _edit(file=file, body=body)
    _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    if gone == "project":
        _delete_project(db_uri=db_uri, project_id=project)
    else:
        with write_transaction(db_uri=db_uri) as session:
            session.delete(session.get(FactoryProjectLibraryFolder, UUID(project)))
    assert factory_home.rows(sql="SELECT COUNT(*) FROM factory_project_library_folders") == [(0,)]

    if next_run == "start-then-delete":
        library.recover_pending_pages(db_uri=db_uri)
        assert _left_in(file.parent) == {file.name: body}
        assert _marker(db_uri=db_uri, page_id=page_id) is None
    assert _delete_archived(db_uri=db_uri) == 1

    assert _left_in(file.parent) == {file.name: body}
    assert _hidden_below(own) == {}
    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_pages WHERE page_id = ?", parameters=(page_id,)) == [
        (0,),
    ]


def test_a_delete_write_that_fails_before_its_move_then_a_deleted_kind_folder_lets_the_page_go(
    factory_home, factory_work_item_project, tmp_path, caplog,
):
    """No crash: the delete's own write fails before its move, as on EACCES or SQLITE_BUSY, so its marker is
    committed and no file moved. A third write finds the marker's folder there with no file under its hidden name,
    so it clears the marker at once. The person then deletes the kind folder, and the next delete deletes the page,
    as it does a page with no marker in a deleted kind folder."""
    db_uri = factory_home.db_uri
    own = tmp_path / "Team notes"
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    remove = library_purge._remove_page_file

    def refused(**_arguments):
        raise OSError(errno.EACCES, "Permission denied")

    library_purge._remove_page_file = refused
    try:
        assert _delete_archived(db_uri=db_uri) == 0
    finally:
        library_purge._remove_page_file = remove
    assert _marker(db_uri=db_uri, page_id=page_id) is None
    assert _left_in(file.parent) == {file.name: b"# source\n"}
    shutil.rmtree(file.parent)

    assert _delete_archived(db_uri=db_uri) == 1

    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_pages WHERE page_id = ?", parameters=(page_id,)) == [
        (0,),
    ]
    assert _hidden_below(own) == {}


@pytest.mark.parametrize("length", ["short", "over-the-read-limit"])
@pytest.mark.parametrize("next_run", ["start", "restore", "delete", "downgrade"])
def test_a_file_of_the_same_size_that_took_the_pages_name_never_reads_as_the_hidden_file(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, next_run, length,
):
    """A crash after the delete moved the person's edit aside, then a file with other bytes of the very same size
    takes the page's name, as a sync's copy can, also an edit over the 2 MiB that a page's file may hold
    (``LIBRARY_MAX_BODY_BYTES``) with a copy whose bytes differ only at its end. Only the very same bytes, compared
    to the end, make a visible name hold the hidden file, so the next start, Restore, delete or downgrade puts the
    edit back beside that file under a kept name, and both stay."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    if length == "over-the-read-limit":
        words *= LIBRARY_MAX_BODY_BYTES // len(words) + 1
    landed = words[:-4] + b"OWN\n"
    _edit(file=file, body=words)
    _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    file.write_bytes(landed)

    if next_run == "start":
        library.recover_pending_pages(db_uri=db_uri)
    elif next_run == "restore":
        library.restore_trashed_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    elif next_run == "delete":
        assert _delete_archived(db_uri=db_uri) == 1
    else:
        assert _downgrade_here(db_uri=db_uri) == LIBRARY_FOLDER_ROLLBACK_HEADS

    left = _left_in(file.parent)
    [kept] = set(left) - {file.name}
    assert (left[file.name], left[kept]) == (landed, words)


@pytest.mark.parametrize("hidden_links", ["one-link", "second-link-elsewhere"])
@pytest.mark.parametrize("next_run", ["start", "restore", "delete", "downgrade"])
def test_a_volume_that_reports_one_inode_number_for_every_file_never_reads_another_file_as_the_hidden_one(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, next_run, hidden_links,
):
    """A crash after the delete moved the person's edit aside, then a sync's copy with other bytes and another size
    takes the page's name, on a volume that reports one inode number for every file. The delete's lstat reports
    ``st_ino`` 0 for every file, and for the downgrade, run in this process, ``os.path.samestat`` reads any two files
    on the device as one. The hidden file may also have a second link the person made outside the Library folder, as
    a backup by ``cp -al`` makes. The very file counts only while the hidden file and the file at the page's name
    each have a second link, so the next start, Restore, delete or downgrade puts the edit back beside the copy under
    a kept name, in the Library folder, and both stay, and so does the person's own link."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    landed = b"# source\n\nA sync's copy that took the name, other bytes.\n"
    _edit(file=file, body=words)
    aside = _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    backup = tmp_path / "backup.md"
    if hidden_links == "second-link-elsewhere":
        os.link(file.parent / aside, backup)
    file.write_bytes(landed)
    assert _left_in(file.parent) == {aside: words, file.name: landed}
    lstat = library_purge.dir_lstat

    with monkeypatch.context() as patch:
        if next_run == "downgrade":
            patch.setattr(os.path, "samestat", lambda first, second: first.st_dev == second.st_dev)
            assert _downgrade_here(db_uri=db_uri) == LIBRARY_FOLDER_ROLLBACK_HEADS
        else:
            patch.setattr(library_purge, "dir_lstat", lambda folder, name: _OneInodeNumber(lstat(folder, name)))
            if next_run == "start":
                library.recover_pending_pages(db_uri=db_uri)
            elif next_run == "restore":
                library.restore_trashed_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
            else:
                assert _delete_archived(db_uri=db_uri) == 1

    left = _left_in(file.parent)
    assert words in left.values(), "the person's edit left the Library folder"
    [kept] = set(left) - {file.name}
    assert (left[file.name], left[kept]) == (landed, words)
    if hidden_links == "second-link-elsewhere":
        assert backup.read_bytes() == words


@pytest.mark.parametrize("next_run", ["start-then-delete", "downgrade"])
def test_a_walk_that_meets_any_other_error_below_the_library_folder_keeps_the_marker(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, caplog, next_run,
):
    """A crash after the delete moved the person's edit aside, then the person renames the kind folder, and reading
    another folder of the Library folder fails with an error other than a refused read, as EIO from a failing disk.
    The walk can't tell whether that folder holds the edit, so the start keeps the marker with a warning that gives
    the reason, and the delete leaves the page archived; or the downgrade refuses and names the reason."""
    from alembic.util import CommandError

    db_uri = factory_home.db_uri
    own = tmp_path / "Team notes"
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    _edit(file=file, body=words)
    aside = _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    renamed = file.parent.with_name("Sources")
    file.parent.rename(renamed)
    flaky = own / "Flaky"
    flaky.mkdir()
    open_child, scan = library_purge.open_pinned_child, os.scandir

    def failing_open(folder, name, *arguments, **keywords):
        if name == flaky.name:
            raise OSError(errno.EIO, "Input/output error")
        return open_child(folder, name, *arguments, **keywords)

    def failing_scan(path=".", *arguments):
        if Path(os.fsdecode(path)) == flaky:
            raise OSError(errno.EIO, "Input/output error")
        return scan(path, *arguments)

    if next_run == "downgrade":
        monkeypatch.setattr(os, "scandir", failing_scan)
        with pytest.raises(CommandError) as refused:
            _downgrade_here(db_uri=db_uri)
        monkeypatch.setattr(os, "scandir", scan)

        assert f"(page {page_id}, EIO: fix that error)" in str(refused.value)
    else:
        monkeypatch.setattr(library_purge, "open_pinned_child", failing_open)
        with caplog.at_level(logging.WARNING):
            library.recover_pending_pages(db_uri=db_uri)
            assert _delete_refusal(db_uri=db_uri, page_id=page_id) == "page_file_unwritable"

        assert _warnings(caplog=caplog, logger_name=library.__name__) == [
            ("factory_library_start_set_aside", page_id, "EIO"),
        ]
    assert _marker(db_uri=db_uri, page_id=page_id) == _marker_of(own=own, aside=aside)
    assert _left_in(renamed) == {aside: words}


@pytest.mark.parametrize("next_run", ["restore", "delete"])
def test_a_restore_or_a_delete_looks_for_a_set_aside_file_only_where_its_marker_records_it(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, caplog, next_run,
):
    """A crash after the delete moved the person's edit aside, then the person moves the hidden file into another
    folder of the Library folder. A Restore or a Delete for good looks for it only at the path the marker records and
    walks no folder: the warning names the Library folder and that path, the marker stays, the delete refuses with
    ``page_file_unwritable`` and the Restore still takes the page out of Archived. The sidecar's next start walks
    the Library folder and gives the edit back as a visible file where the person put it."""
    db_uri = factory_home.db_uri
    own = tmp_path / "Team notes"
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    _edit(file=file, body=words)
    aside = _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    elsewhere = own / "Elsewhere"
    elsewhere.mkdir()
    (file.parent / aside).rename(elsewhere / aside)
    marker = _marker(db_uri=db_uri, page_id=page_id)
    walked = []
    holders_below = library_purge._holders_below

    def recorded_walk(**arguments):
        walked.append(arguments["parts"])
        return holders_below(**arguments)

    with monkeypatch.context() as patch, caplog.at_level(logging.WARNING):
        patch.setattr(library_purge, "_holders_below", recorded_walk)
        if next_run == "restore":
            library.restore_trashed_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
            assert _row(db_uri=db_uri, page_id=page_id).trashed_at is None
        else:
            assert _delete_refusal(db_uri=db_uri, page_id=page_id) == "page_file_unwritable"

    assert walked == []
    assert _marker(db_uri=db_uri, page_id=page_id) == marker
    assert [
        (record.event, record.library_folder, record.set_aside_file) for record in caplog.records
        if record.name == library_purge.__name__
    ] == [("factory_library_set_aside_elsewhere", str(own), str(file.parent / aside))]
    assert _left_in(elsewhere) == {aside: words}

    library.recover_pending_pages(db_uri=db_uri)

    assert _marker(db_uri=db_uri, page_id=page_id) is None
    assert _left_in(elsewhere) == {file.name: words}
    assert _hidden_below(own) == {}


@pytest.mark.parametrize("held", ["edit", "version"])
def test_a_delete_told_to_keep_the_file_gives_a_set_aside_file_back_or_removes_cowork_bytes_beside_a_new_file(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, held,
):
    """A crash after the delete moved the page's file aside, then another file takes the page's name, and the next
    delete is told to keep the page's file. Its first write gives the hidden file back as a Restore does: beside the
    new file under a kept name while it holds the person's edit, and removed while it holds a version Cowork wrote,
    Cowork's own bytes. The new file stays at the page's name."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    if held == "edit":
        _edit(file=file, body=words)
    _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    landed = b"# source\n\nA sync's copy that took the name.\n"
    file.write_bytes(landed)

    assert _delete_refusal(db_uri=db_uri, page_id=page_id, keep_file=True) is None

    left = _left_in(file.parent)
    assert left.pop(file.name) == landed
    if held == "edit":
        [(kept, body)] = left.items()
        assert re.fullmatch(r"[^/]+ \(kept [0-9a-f]{6}\)\.md", kept) and body == words
    else:
        assert left == {}
    assert _row(db_uri=db_uri, page_id=page_id) is None


@pytest.mark.parametrize("next_run", ["start", "restore", "delete"])
def test_a_give_back_syncs_the_folder_before_its_write_clears_the_marker(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, next_run,
):
    """A give-back renames the hidden file to a visible name, and its write then clears the marker. The folder is
    synced while the marker is still committed, so a host crash can't bring the hidden name back after the marker
    that records it is gone."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    _edit(file=file, body=words)
    _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    synced = []
    sync_folder = library_purge._sync_folder

    def recorded_sync(*, folder, page_id):
        synced.append((folder.path, _marker(db_uri=db_uri, page_id=page_id) is not None))
        sync_folder(folder=folder, page_id=page_id)

    monkeypatch.setattr(library_purge, "_sync_folder", recorded_sync)
    if next_run == "start":
        library.recover_pending_pages(db_uri=db_uri)
    elif next_run == "restore":
        library.restore_trashed_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    else:
        assert _delete_refusal(db_uri=db_uri, page_id=page_id, keep_file=True) is None

    assert synced[0] == (file.parent, True)
    assert _left_in(file.parent) == {file.name: words}


@pytest.mark.parametrize("next_run", ["start", "restore", "delete"])
def test_a_walk_past_the_entry_limit_keeps_the_marker_until_a_start_within_it(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, caplog, next_run,
):
    """The start's walk for a hidden file runs while it holds SQLite's writer, so it reads at most a set number of
    entries (``SET_ASIDE_SEARCH_ENTRY_LIMIT``). Past that, the warning gives ``EFBIG`` and the page
    keeps its marker, and a Restore or a delete meanwhile walks nothing. A start once the folder is within the limit
    finds the file in the renamed kind folder and gives it back there."""
    db_uri = factory_home.db_uri
    own = tmp_path / "Team notes"
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    _edit(file=file, body=words)
    aside = _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    renamed = file.parent.with_name("Sources")
    file.parent.rename(renamed)
    crowded = own / "Archive"
    crowded.mkdir()
    for index in range(8):
        (crowded / f"note {index}.md").write_bytes(b"An older note.\n")
    marker = _marker(db_uri=db_uri, page_id=page_id)

    with monkeypatch.context() as patch, caplog.at_level(logging.WARNING):
        patch.setattr(library_purge, "SET_ASIDE_SEARCH_ENTRY_LIMIT", 6)
        library.recover_pending_pages(db_uri=db_uri)
        if next_run == "restore":
            library.restore_trashed_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
        elif next_run == "delete":
            assert _delete_refusal(db_uri=db_uri, page_id=page_id) == "page_file_unwritable"

    assert _marker(db_uri=db_uri, page_id=page_id) == marker
    assert [
        (record.event, record.reason) for record in caplog.records
        if record.name == library_purge.__name__ and record.event == "factory_library_set_aside_unreachable"
    ] == [("factory_library_set_aside_unreachable", "EFBIG")]
    assert _left_in(renamed) == {aside: words}

    library.recover_pending_pages(db_uri=db_uri)

    assert _marker(db_uri=db_uri, page_id=page_id) is None
    assert _left_in(renamed) == {file.name: words}


@POSIX_ONLY
def test_the_starts_walk_gives_a_file_back_in_a_folder_whose_name_no_page_path_holds(
    factory_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """A crash after the delete moved the person's edit aside, then the person renames the kind folder to a name with
    a backslash, which no page's path holds, so the Library's own walk leaves it out. The start's walk for the hidden
    name still enters it, since a hidden file there is still the person's, and gives the edit back there as a visible
    file."""
    db_uri = factory_home.db_uri
    own = tmp_path / "Team notes"
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    _edit(file=file, body=words)
    _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    renamed = file.parent.with_name("back\\slash")
    file.parent.rename(renamed)

    library.recover_pending_pages(db_uri=db_uri)

    assert _marker(db_uri=db_uri, page_id=page_id) is None
    assert _left_in(renamed) == {file.name: words}
    assert _hidden_below(own) == {}


@pytest.mark.parametrize("ignore_file", [".gitignore", ".coworkignore"])
def test_the_starts_walk_gives_a_file_back_in_a_folder_the_ignore_files_name(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, ignore_file,
):
    """A crash after the delete moved the person's edit aside, then the person renames the kind folder and names it in
    the Library folder's ignore file, so the Library's own walk never enters it. The start's walk for the hidden name
    reads no ignore file, so it still enters that folder and gives the edit back there as a visible file."""
    db_uri = factory_home.db_uri
    own = tmp_path / "Team notes"
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    _edit(file=file, body=words)
    _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    renamed = file.parent.with_name("Evidence")
    file.parent.rename(renamed)
    (own / ignore_file).write_bytes(b"Evidence/\n")
    assert "Evidence" in library_folder.walk_library_folder(folder=own).ignored_folders

    library.recover_pending_pages(db_uri=db_uri)

    assert _marker(db_uri=db_uri, page_id=page_id) is None
    assert _left_in(renamed) == {file.name: words}
    assert _hidden_below(own) == {}
