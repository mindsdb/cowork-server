"""A project's own Library folder: where its pages' files live, which files
Cowork may write there, and the helpers the folder's listing and its first
copy build on."""

import errno
import logging
import os
import stat
import sys
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from sqlalchemy.exc import IntegrityError
from sqlmodel import col, delete, select

from cowork.factory import library
from cowork.factory.library import LibraryError, LibraryRoots, PageLocationError
from cowork.factory.library_contracts import (
    PAGE_KINDS, PageActor, created_page_id, initial_path, path_key,
)
from cowork.factory.library_files import PageImage, read_page_image
from cowork.factory.library_folder import (
    ProjectLibraryFolderListing,
    ProjectPageHandOver,
    plan_library_folder,
)
from cowork.factory.models import FactoryProjectLibraryFolder, LibraryPageRow, LibraryUnlistedFile, PageVersionRow
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.conftest import _set_folder, _tree
from tests.factory.library_folder_saves import save_and_list

OWNER = "owner"
POSIX_ONLY = pytest.mark.skipif(sys.platform == "win32", reason="links and permission bits on POSIX")
#: A file a person keeps in the folder: in a nested folder whose name holds a
#: space, under a name in NFD, as git on macOS can write it.
LISTED = "reports/Q4 review/Re\u0301sume\u0301.md"
PNG = b"\x89PNG\r\n\x1a\n" + bytes(64)


@dataclass(frozen=True)
class OwnFolder:
    """A project whose Library folder is a folder of the user's own."""

    project_id: str
    folder: Path


@pytest.fixture
def own_folder(factory_home, factory_work_item_project, tmp_path) -> OwnFolder:
    folder = tmp_path / "Team notes"
    folder.mkdir()
    _set_folder(db_uri=factory_home.db_uri, project_id=factory_work_item_project, folder=folder)
    return OwnFolder(project_id=factory_work_item_project, folder=folder)


def save_handing_over(*, db_uri: str, project_id: str, folder: Path) -> ProjectLibraryFolderListing:
    """Save the project's own Library folder as the person does who answers yes for each file its plan may take."""
    plan = plan_library_folder(db_uri=db_uri, project_id=UUID(project_id), picked=str(folder))
    return save_and_list(
        db_uri=db_uri, owner_user_id=OWNER, project_id=UUID(project_id), picked=str(folder),
        hand_over=[
            ProjectPageHandOver(path=offer.path, sha256=offer.sha256)
            for offer in plan.project_page_files if offer.may_take
        ],
    )


def _store_page(*, db_uri: str, project_id: str, kind: str = "findings", body: bytes | None = None) -> str:
    """Store a page as the sidecar stores a kind no agent writes, and publish its file."""
    at = datetime.now(UTC)
    with write_transaction(db_uri=db_uri) as session:
        page = library._new_page(
            owner_user_id=OWNER, project_id=project_id, work_item_id=None, title=f"A {kind} page", kind=kind, at=at,
        )
        library._save_version(
            session=session, page=page, body=body if body is not None else f"# {kind}\n".encode(),
            actor=PageActor(kind="user", id=OWNER), base_version=None, at=at,
        )
        page_id = page.page_id
    library.publish_pending_page(db_uri=db_uri, page_id=page_id)
    return page_id


def _save(*, db_uri: str, page_id: str, body: bytes) -> None:
    """Save the user's next version of a page and publish it."""
    at = datetime.now(UTC)
    with write_transaction(db_uri=db_uri) as session:
        page = session.get(LibraryPageRow, page_id)
        library._save_version(
            session=session, page=page, body=body, actor=PageActor(kind="user", id=OWNER),
            base_version=page.head_version, at=at,
        )
    library.publish_pending_page(db_uri=db_uri, page_id=page_id)


def _row(*, db_uri: str, page_id: str) -> LibraryPageRow:
    with read_transaction(db_uri=db_uri) as session:
        return session.get(LibraryPageRow, page_id)


def _list_file(
    *, db_uri: str, project_id: str, path: str, body: bytes | None, kind: str = "source",
    changed_at: datetime = datetime(2026, 12, 4, 9, 30, tzinfo=UTC),
) -> str:
    with write_transaction(db_uri=db_uri) as session:
        return library.list_folder_file_in_transaction(
            session=session, owner_user_id=OWNER, project_id=project_id, path=path, kind=kind, title="Listed",
            body=body, changed_at=changed_at, at=datetime.now(UTC),
        ).page_id


def _name_the_person_as_first_writer(*, db_uri: str, page_id: str) -> None:
    """Name the person, not ``external``, as the writer of a listed page's
    version 1, so only the page's path tells it from a page Cowork made."""
    with write_transaction(db_uri=db_uri) as session:
        first = session.get(PageVersionRow, (page_id, 1))
        first.actor = PageActor(kind="user", id=OWNER).model_dump()
        session.add(first)


def _put(*, folder: Path, path: str, body: bytes) -> Path:
    file = folder / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(body)
    return file


def _identity(*, file: Path) -> tuple[int, int, int, bytes]:
    """What a rewrite changes even when it writes the same bytes: the inode, the mode and the change time."""
    info = os.lstat(file)
    return info.st_ino, info.st_mode, info.st_mtime_ns, file.read_bytes()


def _versions(*, factory_home, page_id: str) -> list[tuple]:
    # The ->> operator reads one key of the actor as text on both SQLite and PostgreSQL.
    return factory_home.rows(
        sql="SELECT version, actor ->> 'kind', actor ->> 'id' FROM page_versions "
        "WHERE page_id = ? ORDER BY version",
        parameters=(page_id,),
    )


def _umask() -> int:
    mask = os.umask(0o077)
    os.umask(mask)
    return mask


def test_a_page_of_every_kind_lands_in_the_projects_own_folder_and_the_store_gets_nothing(factory_home, own_folder):
    pages = {
        kind: _store_page(db_uri=factory_home.db_uri, project_id=own_folder.project_id, kind=kind)
        for kind in PAGE_KINDS
    }

    for kind, page_id in pages.items():
        path = _row(db_uri=factory_home.db_uri, page_id=page_id).path
        folder = "note" if kind == "user_story" else kind
        assert path.startswith(f"{folder}/") and created_page_id(path=path) == page_id
        assert (own_folder.folder / path).read_bytes() == f"# {kind}\n".encode()
    assert sorted(child.name for child in own_folder.folder.iterdir()) == sorted({*PAGE_KINDS, "note"} - {"user_story"})
    assert not (factory_home.home / "library").exists()
    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_pages WHERE pending_version IS NOT NULL") == [(0,)]


def test_a_project_with_no_folder_keeps_the_stores_layout_and_private_files(
    factory_home, own_folder, add_factory_project,
):
    other = add_factory_project(name="beta")
    for project_id in (other, "alpha"):
        page_id = _store_page(db_uri=factory_home.db_uri, project_id=project_id)
        path = _row(db_uri=factory_home.db_uri, page_id=page_id).path
        file = factory_home.home / "library" / project_id / path
        assert file.read_bytes() == b"# findings\n"
        if os.name == "posix":
            assert stat.S_IMODE(file.stat().st_mode) == 0o600
    assert list(own_folder.folder.iterdir()) == []


def test_a_listed_file_is_never_rewritten_by_a_list_a_start_or_a_check(factory_home, own_folder):
    body = "# R\u00e9sum\u00e9\n\nWhat we learned.\n".encode()
    file = _put(folder=own_folder.folder, path=LISTED, body=body)
    file.chmod(0o640)
    before = _identity(file=file)
    changed_at = datetime.fromtimestamp(file.stat().st_mtime, UTC)

    page_id = _list_file(
        db_uri=factory_home.db_uri, project_id=own_folder.project_id, path=LISTED, body=body, changed_at=changed_at,
    )

    page = _row(db_uri=factory_home.db_uri, page_id=page_id)
    assert (page.path, page.path_key, page.file_origin, page.kind) == (LISTED, path_key(path=LISTED), "folder", "source")
    assert (page.head_version, page.pending_version, page.writer_session_id, page.work_item_id) == (1, None, None, None)
    assert page.read_at is not None
    assert page.created_at == page.updated_at == changed_at
    assert _versions(factory_home=factory_home, page_id=page_id) == [(1, "external", None)]
    listed = library.list_pages(db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=own_folder.project_id)
    assert [(item.page_id, item.path, item.file_missing, item.file_link) for item in listed] == [
        (page_id, LISTED, False, False),
    ]
    library.recover_pending_pages(db_uri=factory_home.db_uri)
    library.capture_outside_edits(db_uri=factory_home.db_uri)
    assert library.check_page_file(db_uri=factory_home.db_uri, page_id=page_id) == "unchanged"
    assert _identity(file=file) == before
    assert _versions(factory_home=factory_home, page_id=page_id) == [(1, "external", None)]


@pytest.mark.parametrize("read", ["list", "start", "check"])
def test_a_stale_pending_marker_on_a_listed_page_never_rewrites_the_persons_file(factory_home, own_folder, read):
    """A listed page whose marker stayed while its file already holds its
    head, byte for byte, has nothing to publish: a list, a start or a check
    clears the marker and leaves the person's file as it was, its inode, its
    bits and its time included."""
    body = b"# Notes\n"
    file = _put(folder=own_folder.folder, path=LISTED, body=body)
    file.chmod(0o640)
    page_id = _list_file(db_uri=factory_home.db_uri, project_id=own_folder.project_id, path=LISTED, body=body)
    before = _identity(file=file)
    with write_transaction(db_uri=factory_home.db_uri) as session:
        page = session.get(LibraryPageRow, page_id)
        page.pending_version = page.head_version
        session.add(page)

    if read == "list":
        library.list_pages(db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=own_folder.project_id)
    elif read == "start":
        library.recover_pending_pages(db_uri=factory_home.db_uri)
    else:
        assert library.check_page_file(db_uri=factory_home.db_uri, page_id=page_id) == "unchanged"

    assert _identity(file=file) == before
    assert _row(db_uri=factory_home.db_uri, page_id=page_id).pending_version is None
    assert _versions(factory_home=factory_home, page_id=page_id) == [(1, "external", None)]


def test_a_listed_pages_pending_save_still_reaches_the_persons_file(factory_home, own_folder):
    """Only a marker whose head the file already holds is stale: the
    person's save from the window that a busy writer left pending reaches
    their file at the next list, over the version the file holds."""
    file = _put(folder=own_folder.folder, path=LISTED, body=b"# Notes\n")
    page_id = _list_file(db_uri=factory_home.db_uri, project_id=own_folder.project_id, path=LISTED, body=b"# Notes\n")
    with write_transaction(db_uri=factory_home.db_uri) as session:
        page = session.get(LibraryPageRow, page_id)
        library._save_version(
            session=session, page=page, body=b"# Notes\n\nSaved in the window.\n",
            actor=PageActor(kind="user", id=OWNER), base_version=1, at=datetime.now(UTC),
        )

    library.list_pages(db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=own_folder.project_id)

    assert file.read_bytes() == b"# Notes\n\nSaved in the window.\n"
    assert _row(db_uri=factory_home.db_uri, page_id=page_id).pending_version is None


@pytest.mark.parametrize("first_writer", ["external", "user"])
def test_only_a_listed_pages_version_1_reads_as_an_outside_writers_words(
    factory_home, factory_work_item_project, tmp_path, first_writer,
):
    """A listing made the Context page from the folder's context.md, so its
    version 1 holds whatever anyone who writes the folder wrote, whatever
    date the file gave it and whichever writer the version names, until the
    person's save in the window. A finding Cowork made, whose file the Save
    found at its path, has the person's file too, but its version 1 is
    Cowork's own, so it reads as before."""
    db_uri, project_id = factory_home.db_uri, factory_work_item_project
    found = _store_page(db_uri=db_uri, project_id=project_id, body=b"# Finding\n")
    folder = tmp_path / "Team notes"
    _put(folder=folder, path=_row(db_uri=db_uri, page_id=found).path, body=b"# Finding\n")
    _set_folder(db_uri=db_uri, project_id=project_id, folder=folder)
    assert _copy(factory_home=factory_home, project_id=project_id, folder=folder) == 0
    _put(folder=folder, path="context.md", body=b"# Context\n")
    listed = _list_file(db_uri=db_uri, project_id=project_id, path="context.md", body=b"# Context\n", kind="context")
    if first_writer == "user":
        _name_the_person_as_first_writer(db_uri=db_uri, page_id=listed)
    first = library.outside_edit_in_own_folder(db_uri=db_uri, page_id=listed, version=1)
    library.save_page_version(
        db_uri=db_uri, owner_user_id=OWNER, page_id=listed, base_version=1, markdown="# Context\n\nMine.\n",
        summary=None, save_id=str(uuid4()),
    )

    assert first
    assert not library.outside_edit_in_own_folder(db_uri=db_uri, page_id=listed, version=2)
    assert _row(db_uri=db_uri, page_id=found).file_origin == "folder"
    assert not library.outside_edit_in_own_folder(db_uri=db_uri, page_id=found, version=1)


def test_a_list_names_a_missing_listed_file_and_watches_each_file_at_its_own_path(factory_home, own_folder):
    kept = _put(folder=own_folder.folder, path=LISTED, body=b"kept")
    gone = _put(folder=own_folder.folder, path="archive/old.md", body=b"gone")
    kept_id = _list_file(db_uri=factory_home.db_uri, project_id=own_folder.project_id, path=LISTED, body=b"kept")
    gone_id = _list_file(
        db_uri=factory_home.db_uri, project_id=own_folder.project_id, path="archive/old.md", body=b"gone",
    )
    gone.unlink()

    listed = library.list_pages(db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=own_folder.project_id)

    assert {item.page_id: item.file_missing for item in listed} == {kept_id: False, gone_id: True}

    def watched(*, page_id: str, below: tuple[str, ...]) -> library.WatchedPage:
        folder = library.LibraryFolder(
            base=own_folder.folder.parent, names=(own_folder.folder.name, *below), fixed=1, host_root=True,
        )
        # A page listed with its bytes keeps no stamp until a read proves one.
        return library.WatchedPage(page_id, own_folder.project_id, library.WatchedFolder(
            project_id=own_folder.project_id, folder=folder, relative="/".join(below),
        ), None)

    assert library.page_watch_targets(db_uri=factory_home.db_uri).pages == {
        kept: watched(page_id=kept_id, below=("reports", "Q4 review")),
        gone: watched(page_id=gone_id, below=("archive",)),
    }


@pytest.mark.parametrize("path", [
    pytest.param("../outside.md", id="parent"),
    pytest.param("notes/../../outside.md", id="parent-inside"),
    pytest.param("/etc/outside.md", id="absolute"),
    pytest.param(".obsidian/workspace.md", id="hidden-folder"),
    pytest.param("notes/.draft.md", id="hidden-file"),
    pytest.param("notes/./x.md", id="dot"),
    pytest.param("notes//x.md", id="empty-part"),
    pytest.param("notes/", id="trailing-separator"),
    pytest.param("", id="empty"),
    pytest.param("notes/x.txt", id="not-markdown"),
    pytest.param("notes\\x.md", id="backslash"),
    pytest.param("notes/x\0.md", id="nul"),
    pytest.param("a/" * 64 + "x.md", id="too-deep"),
])
def test_the_resolver_refuses_a_path_a_projects_folder_cannot_hold(tmp_path, path):
    project_id = uuid4()
    roots = LibraryRoots(store=tmp_path / "library", folders={project_id: tmp_path / "notes"})
    page = LibraryPageRow(page_id="pg_x", project_id=str(project_id), kind="source", path=path)

    with pytest.raises(PageLocationError):
        library.page_location(roots=roots, page=page)


def test_the_resolver_places_a_page_by_its_projects_folder(tmp_path):
    own, other = uuid4(), uuid4()
    roots = LibraryRoots(store=tmp_path / "library", folders={own: tmp_path / "notes"})

    def location(*, project_id: str, path: str, kind: str = "findings") -> Path:
        page = LibraryPageRow(page_id="pg_x", project_id=project_id, kind=kind, path=path)
        return library.page_location(roots=roots, page=page).path()

    assert location(project_id=str(own), path="a/b c/Notes.MD") == tmp_path / "notes" / "a" / "b c" / "Notes.MD"
    assert location(project_id=str(own), path="findings/x.md") == tmp_path / "notes" / "findings" / "x.md"
    assert location(project_id=str(other), path="findings/x.md") == (
        tmp_path / "library" / str(other) / "findings" / "x.md"
    )
    assert location(project_id="alpha", path="findings/x.md") == tmp_path / "library" / "alpha" / "findings" / "x.md"
    # The store's layout still takes exactly <kind>/<name>.
    for path, kind in (("a/b/x.md", "findings"), ("plan/x.md", "findings"), ("findings/x.md", "folder")):
        with pytest.raises(PageLocationError):
            location(project_id=str(other), path=path, kind=kind)
    relative = LibraryRoots(store=tmp_path / "library", folders={own: Path("notes")})
    with pytest.raises(PageLocationError):
        library.page_location(
            roots=relative, page=LibraryPageRow(page_id="pg_x", project_id=str(own), kind="source", path="x.md"),
        )


@POSIX_ONLY
def test_a_link_on_the_way_to_a_listed_file_is_never_followed(factory_home, own_folder):
    real = _put(folder=own_folder.folder, path="real/x.md", body=b"their words")
    (own_folder.folder / "linked").symlink_to(own_folder.folder / "real")
    page_id = _list_file(
        db_uri=factory_home.db_uri, project_id=own_folder.project_id, path="linked/x.md", body=b"their words",
    )

    assert library.check_page_file(db_uri=factory_home.db_uri, page_id=page_id) == "link"
    _save(db_uri=factory_home.db_uri, page_id=page_id, body=b"a save")
    with pytest.raises(LibraryError) as refused:
        library.restore_page_file(db_uri=factory_home.db_uri, owner_user_id=OWNER, page_id=page_id, confirmed=True)

    assert refused.value.code == "page_file_unwritable"
    assert real.read_bytes() == b"their words"
    assert sorted(path.name for path in (own_folder.folder / "real").iterdir()) == ["x.md"]


@POSIX_ONLY
def test_a_library_folder_that_is_a_link_is_never_followed(factory_home, factory_work_item_project, tmp_path):
    real = tmp_path / "real notes"
    real.mkdir()
    linked = tmp_path / "linked notes"
    linked.symlink_to(real)
    _set_folder(db_uri=factory_home.db_uri, project_id=factory_work_item_project, folder=linked)

    page_id = _store_page(db_uri=factory_home.db_uri, project_id=factory_work_item_project)

    assert library.check_page_file(db_uri=factory_home.db_uri, page_id=page_id) == "link"
    assert list(real.iterdir()) == []
    assert not (factory_home.home / "library").exists()


@pytest.mark.parametrize("parent_kept", [False, True], ids=["parent-gone", "folder-gone"])
def test_cowork_never_makes_a_projects_own_folder_or_the_folders_above_it(
    factory_home, factory_work_item_project, tmp_path, caplog, parent_kept,
):
    """A folder the user moved or renamed after picking it stays gone: a
    publish waits, Restore file refuses and the copy fails, and none of them
    makes the folder or a folder above it."""
    moved = tmp_path / "moved"
    folder = moved / "Team notes"
    if parent_kept:
        moved.mkdir()
    _set_folder(db_uri=factory_home.db_uri, project_id=factory_work_item_project, folder=folder)

    def left() -> list[str]:
        """What is at and below where the user's folder's parent was."""
        if not moved.exists():
            return []
        return sorted(str(path.relative_to(tmp_path)) for path in (moved, *moved.rglob("*")))

    with caplog.at_level(logging.WARNING, logger=library.__name__):
        page_id = _store_page(db_uri=factory_home.db_uri, project_id=factory_work_item_project)
    assert [record.event for record in caplog.records if record.name == library.__name__] == [
        "factory_library_publish_pending",
    ]
    assert _row(db_uri=factory_home.db_uri, page_id=page_id).pending_version == 1
    assert left() == (["moved"] if parent_kept else [])

    with pytest.raises(LibraryError) as refused:
        library.restore_page_file(db_uri=factory_home.db_uri, owner_user_id=OWNER, page_id=page_id, confirmed=True)
    assert refused.value.code == "page_file_unwritable"
    assert left() == (["moved"] if parent_kept else [])

    with pytest.raises(FileNotFoundError):
        _copy(factory_home=factory_home, project_id=factory_work_item_project, folder=folder)
    assert left() == (["moved"] if parent_kept else [])
    assert not (factory_home.home / "library").exists()


@POSIX_ONLY
@pytest.mark.parametrize("mode", [0o644, 0o640, 0o600])
def test_a_publish_onto_a_file_in_the_folder_keeps_its_permission_bits(factory_home, own_folder, mode):
    page_id = _store_page(db_uri=factory_home.db_uri, project_id=own_folder.project_id, body=b"one")
    file = own_folder.folder / _row(db_uri=factory_home.db_uri, page_id=page_id).path
    # A new file takes the bits a new file there gets, not the store's private ones.
    assert stat.S_IMODE(file.stat().st_mode) == 0o666 & ~_umask()
    file.chmod(mode)
    inode = file.stat().st_ino

    _save(db_uri=factory_home.db_uri, page_id=page_id, body=b"two")

    assert file.read_bytes() == b"two"
    assert file.stat().st_ino != inode
    assert stat.S_IMODE(file.stat().st_mode) == mode


@pytest.fixture
def earlier_pages(factory_home, factory_work_item_project, monkeypatch) -> dict[str, bytes]:
    """The pages a project held before it had a folder of its own, by path,
    with each one's head: a finding, a work item's note, a source in the
    Archived, and a plan whose last write never reached its file."""
    db_uri = factory_home.db_uri
    project_id = factory_work_item_project
    finding = _store_page(db_uri=db_uri, project_id=project_id, kind="findings", body=b"finding v1")
    _save(db_uri=db_uri, page_id=finding, body=b"finding v2")
    _store_page(db_uri=db_uri, project_id=project_id, kind="user_story", body=b"the description")
    trashed = _store_page(db_uri=db_uri, project_id=project_id, kind="source", body=b"a source")
    library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=trashed)
    plan = _store_page(db_uri=db_uri, project_id=project_id, kind="plan", body=b"plan v1")
    with monkeypatch.context() as patch:
        patch.setattr(library, "_publish_file", _unwritable)
        _save(db_uri=db_uri, page_id=plan, body=b"plan v2")
    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_pages WHERE pending_version IS NOT NULL") == [(1,)]
    return dict(factory_home.rows(sql=(
        "SELECT path, body FROM library_pages JOIN page_versions USING (page_id) JOIN page_blobs USING (sha256) "
        "WHERE version = head_version"
    )))


def _unwritable(**_):
    raise PermissionError(errno.EACCES, "the folder is read-only")


def _copy(*, factory_home, project_id: str, folder: Path) -> int:
    with write_transaction(db_uri=factory_home.db_uri) as session:
        return library.copy_pages_into_folder_in_transaction(
            session=session, project_id=project_id, folder=folder,
            store=library.store_library_folder(db_uri=factory_home.db_uri), at=datetime.now(UTC),
        ).count


def test_the_copy_puts_each_earlier_pages_head_in_the_new_folder(
    factory_home, factory_work_item_project, earlier_pages, tmp_path,
):
    store = factory_home.home / "library" / factory_work_item_project
    store_before = _tree(folder=store)
    folder = tmp_path / "notes"
    folder.mkdir()

    copied = _copy(factory_home=factory_home, project_id=factory_work_item_project, folder=folder)

    assert copied == len(earlier_pages) == 4
    assert {path: (folder / path).read_bytes() for path in earlier_pages} == earlier_pages
    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_pages WHERE pending_version IS NOT NULL") == [(0,)]
    assert factory_home.rows(sql="SELECT DISTINCT file_origin FROM library_pages") == [("cowork",)]
    assert _tree(folder=store) == store_before
    if os.name == "posix":
        assert {stat.S_IMODE((folder / path).stat().st_mode) for path in earlier_pages} == {0o666 & ~_umask()}


def test_each_file_the_copy_writes_keeps_its_pages_modification_time(
    factory_home, factory_work_item_project, earlier_pages, tmp_path,
):
    """A file the copy writes keeps the modification time of its page's file in the store when that file holds the
    page's head, as the finding, the note and the source archived do. The plan's file in the store still holds
    its first version, since its last write never reached it, so the plan's copy takes the time its head was saved.
    Either way the copy reads as no newer than the version it holds, which a resume preview needs to order an
    outside edit of a card (``session_resume._note``)."""
    store = factory_home.home / "library" / factory_work_item_project
    kept = 1_767_225_600_123_456_789  # 2026-01-01, with nanoseconds
    for path in earlier_pages:
        os.utime(store / path, ns=(kept, kept))
    plan_path = _path_of(earlier_pages=earlier_pages, kind="plan")
    with read_transaction(db_uri=factory_home.db_uri) as session:
        plan = session.exec(select(LibraryPageRow).where(LibraryPageRow.path == plan_path)).one()
        saved = session.get(PageVersionRow, (plan.page_id, plan.head_version)).created_at
    folder = tmp_path / "notes"
    folder.mkdir()

    _copy(factory_home=factory_home, project_id=factory_work_item_project, folder=folder)

    assert {path: (folder / path).stat().st_mtime_ns for path in earlier_pages} == {
        path: int(saved.timestamp() * 1_000_000_000) if path == plan_path else kept for path in earlier_pages
    }


def test_the_copy_accepts_a_file_that_already_holds_the_pages_head(
    factory_home, factory_work_item_project, earlier_pages, tmp_path,
):
    folder = tmp_path / "notes"
    path, body = next(iter(sorted(earlier_pages.items())))
    done = _put(folder=folder, path=path, body=body)
    before = _identity(file=done)

    copied = _copy(factory_home=factory_home, project_id=factory_work_item_project, folder=folder)

    assert copied == len(earlier_pages) - 1
    assert _identity(file=done) == before
    assert {path: (folder / path).read_bytes() for path in earlier_pages} == earlier_pages


def _occupy(*, folder: Path, path: str, occupant: str) -> None:
    target = folder / path
    target.parent.mkdir(parents=True, exist_ok=True)
    if occupant == "different-file":
        target.write_bytes(b"the user's own words")
    elif occupant == "folder":
        target.mkdir()
    elif occupant == "link":
        (folder / "elsewhere.md").write_bytes(b"elsewhere")
        target.symlink_to(folder / "elsewhere.md")
    elif occupant == "file-for-folder":
        target.parent.rmdir()
        target.parent.write_bytes(b"a file where the page's folder goes")
    else:
        target.parent.rmdir()
        (folder / "elsewhere").mkdir()
        target.parent.symlink_to(folder / "elsewhere")


@pytest.mark.parametrize("occupant", [
    "different-file", "folder",
    pytest.param("link", marks=POSIX_ONLY), "file-for-folder", pytest.param("link-for-folder", marks=POSIX_ONLY),
])
def test_the_copy_refuses_a_folder_that_holds_something_else_at_a_pages_path_and_writes_nothing(
    factory_home, factory_work_item_project, earlier_pages, tmp_path, occupant,
):
    folder = tmp_path / "notes"
    folder.mkdir()
    path = sorted(earlier_pages)[-1]
    _occupy(folder=folder, path=path, occupant=occupant)
    before = _tree(folder=folder)
    pending = factory_home.rows(sql="SELECT page_id, pending_version FROM library_pages ORDER BY page_id")

    with pytest.raises(LibraryError) as refused:
        _copy(factory_home=factory_home, project_id=factory_work_item_project, folder=folder)

    assert (refused.value.code, refused.value.details) == ("library_folder_file_exists", {"path": path})
    assert _tree(folder=folder) == before
    assert factory_home.rows(sql="SELECT page_id, pending_version FROM library_pages ORDER BY page_id") == pending


def test_a_file_that_appears_while_the_copy_writes_refuses_it_and_removes_what_it_wrote(
    factory_home, factory_work_item_project, earlier_pages, tmp_path, monkeypatch,
):
    folder = tmp_path / "notes"
    folder.mkdir()
    first, second = sorted(earlier_pages)[:2]
    write = library.dir_atomic_write

    def raced(pinned, name, **options):
        if name == Path(second).name:
            # The user's editor saves a file at the second page's path first.
            (folder / second).write_bytes(b"saved meanwhile")
        write(pinned, name, **options)

    monkeypatch.setattr(library, "dir_atomic_write", raced)
    with pytest.raises(LibraryError) as refused:
        _copy(factory_home=factory_home, project_id=factory_work_item_project, folder=folder)

    assert (refused.value.code, refused.value.details) == ("library_folder_file_exists", {"path": second})
    assert not (folder / first).exists()
    assert (folder / second).read_bytes() == b"saved meanwhile"
    assert [path for path, body in _tree(folder=folder).items() if body is not None] == [second]


def _path_of(*, earlier_pages: dict[str, bytes], kind: str) -> str:
    return next(path for path in earlier_pages if path.startswith(f"{kind}/"))


def test_the_copy_brings_an_earlier_copy_of_a_page_up_to_its_head(
    factory_home, factory_work_item_project, earlier_pages, tmp_path,
):
    """A copy that a crash, a quit or a failed commit cut short, or one from before a rollback, left each page's
    head of its day at the page's path, and the pages changed since. The next copy replaces each with the head,
    keeping the file's permission bits, as a publish does."""
    folder = tmp_path / "notes"
    finding = _put(folder=folder, path=_path_of(earlier_pages=earlier_pages, kind="findings"), body=b"finding v1")
    plan = _put(folder=folder, path=_path_of(earlier_pages=earlier_pages, kind="plan"), body=b"plan v1")
    if os.name == "posix":
        finding.chmod(0o640)

    copied = _copy(factory_home=factory_home, project_id=factory_work_item_project, folder=folder)

    assert copied == len(earlier_pages)
    assert {path: (folder / path).read_bytes() for path in earlier_pages} == earlier_pages
    assert (finding.read_bytes(), plan.read_bytes()) == (b"finding v2", b"plan v2")
    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_pages WHERE pending_version IS NOT NULL") == [(0,)]
    if os.name == "posix":
        assert stat.S_IMODE(finding.stat().st_mode) == 0o640


@pytest.mark.parametrize("held", ["head", "earlier"])
def test_a_file_the_save_found_at_a_pages_path_is_the_persons_and_delete_for_good_keeps_it(
    factory_home, factory_work_item_project, earlier_pages, tmp_path, held,
):
    """Before the Save, the person copied Cowork's store files into their notes repository and committed them, so
    the folder already holds the finding's file: one that holds its head, which the Save leaves as it is, or one that
    holds an earlier version, which the Save brings up to the head. Either file was there before the Save, so the
    finding takes ``file_origin`` ``folder``, the person's file, and only the pages whose files the Save made stay
    ``cowork``. Delete for good then says the finding's file stays, keeps it byte for byte, and no later listing
    lists it again."""
    from cowork.factory.library_folder import list_project_library_folder

    db_uri, project_id = factory_home.db_uri, factory_work_item_project
    finding = _path_of(earlier_pages=earlier_pages, kind="findings")
    folder = tmp_path / "notes"
    committed = _put(folder=folder, path=finding, body=earlier_pages[finding] if held == "head" else b"finding v1")
    found = _identity(file=committed)

    save_and_list(db_uri=db_uri, owner_user_id=OWNER, project_id=UUID(project_id), picked=str(folder))

    saved = _identity(file=committed)
    assert saved[3] == earlier_pages[finding]
    if held == "head":
        assert saved == found
    assert dict(factory_home.rows(sql="SELECT path, file_origin FROM library_pages")) == {
        path: "folder" if path == finding else "cowork" for path in earlier_pages
    }
    ((page_id,),) = factory_home.rows(sql="SELECT page_id FROM library_pages WHERE path = ?", parameters=(finding,))
    library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    assert _keeps_file(db_uri=db_uri, page_id=page_id)
    library.delete_archived(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, keep_file=True)

    assert not factory_home.rows(sql="SELECT page_id FROM library_pages WHERE page_id = ?", parameters=(page_id,))
    assert _identity(file=committed) == saved
    assert factory_home.rows(sql="SELECT path FROM library_unlisted_files") == [(finding,)]
    assert list_project_library_folder(db_uri=db_uri, project_id=UUID(project_id), owner_user_id=OWNER).listed == 0


def test_a_delete_for_good_that_says_the_found_file_goes_refuses_and_changes_nothing(
    factory_home, factory_work_item_project, earlier_pages, tmp_path,
):
    """A file the Save found is the person's, so a delete that says it goes, as a dialog read before the Save
    would, refuses with ``page_file_kept`` and leaves the page archived and its file as it was."""
    finding = _path_of(earlier_pages=earlier_pages, kind="findings")
    folder = tmp_path / "notes"
    committed = _put(folder=folder, path=finding, body=earlier_pages[finding])
    _set_folder(db_uri=factory_home.db_uri, project_id=factory_work_item_project, folder=folder)
    copied = _copy(factory_home=factory_home, project_id=factory_work_item_project, folder=folder)
    assert copied == len(earlier_pages) - 1
    ((page_id,),) = factory_home.rows(sql="SELECT page_id FROM library_pages WHERE path = ?", parameters=(finding,))
    library.trash_page(db_uri=factory_home.db_uri, owner_user_id=OWNER, page_id=page_id)
    before = _identity(file=committed)

    with pytest.raises(LibraryError) as refused:
        library.delete_archived(db_uri=factory_home.db_uri, owner_user_id=OWNER, page_id=page_id, keep_file=False)

    assert refused.value.code == "page_file_kept"
    assert _identity(file=committed) == before
    archived = "SELECT trashed_at IS NOT NULL FROM library_pages WHERE page_id = ?"
    assert factory_home.rows(sql=archived, parameters=(page_id,)) == [(1,)]


def test_an_earlier_copy_the_person_changes_before_its_rename_stays_and_refuses_the_copy(
    factory_home, factory_work_item_project, earlier_pages, tmp_path, monkeypatch,
):
    """The copy reads an earlier copy again right before its rename, so a save the person's editor makes after
    the check stays, and the copy refuses with the page's path. The refused copy leaves the folder as it found
    it: the files it made are removed, and an earlier copy it already replaced gets back the version it held."""
    folder = tmp_path / "notes"
    finding_path = _path_of(earlier_pages=earlier_pages, kind="findings")
    plan_path = _path_of(earlier_pages=earlier_pages, kind="plan")
    _put(folder=folder, path=finding_path, body=b"finding v1")
    plan = _put(folder=folder, path=plan_path, body=b"plan v1")
    write = library.dir_atomic_write

    def raced(pinned, name, **options):
        if name == plan.name:
            plan.write_bytes(b"the person's words")
        write(pinned, name, **options)

    monkeypatch.setattr(library, "dir_atomic_write", raced)
    with pytest.raises(LibraryError) as refused:
        _copy(factory_home=factory_home, project_id=factory_work_item_project, folder=folder)

    assert (refused.value.code, refused.value.details) == ("library_folder_file_exists", {"path": plan_path})
    assert {path: body for path, body in _tree(folder=folder).items() if body is not None} == {
        finding_path: b"finding v1", plan_path: b"the person's words",
    }


@pytest.mark.parametrize("body", [
    pytest.param(b"plan v1", id="another-pages-version"),
    pytest.param(b"finding v", id="part-written"),
    pytest.param(b"", id="empty"),
])
def test_the_copy_refuses_a_file_that_holds_no_version_of_the_page_at_its_path_and_writes_nothing(
    factory_home, factory_work_item_project, earlier_pages, tmp_path, body,
):
    """Only a file that holds a version of the page at that page's path counts as an earlier copy. A part-written
    file, as a crash inside an exclusive create on exFAT leaves it, holds none, and nothing on disk tells it from a
    file the person started, so it refuses, as another page's version there does."""
    folder = tmp_path / "notes"
    path = _path_of(earlier_pages=earlier_pages, kind="findings")
    _put(folder=folder, path=path, body=body)
    before = _tree(folder=folder)

    with pytest.raises(LibraryError) as refused:
        _copy(factory_home=factory_home, project_id=factory_work_item_project, folder=folder)

    assert (refused.value.code, refused.value.details) == ("library_folder_file_exists", {"path": path})
    assert _tree(folder=folder) == before


def test_path_key_folds_case_and_unicode_normalization():
    assert path_key(path="Findings/Login.md") == path_key(path="findings/login.md") == "findings/login.md"
    assert path_key(path="notes/R\u00e9sum\u00e9.md") == path_key(path="notes/Re\u0301sume\u0301.md") == "notes/r\u00e9sum\u00e9.md"
    assert path_key(path="NOTES/RE\u0301SUME\u0301.MD") == "notes/r\u00e9sum\u00e9.md"
    assert path_key(path="notes/a.md") != path_key(path="notes/b.md")
    assert path_key(path="a/b.md") != path_key(path="a b.md")


def test_a_listing_refuses_a_second_spelling_of_a_path_a_page_or_a_delete_holds(factory_home, own_folder):
    db_uri, project_id = factory_home.db_uri, own_folder.project_id
    page_id = _list_file(db_uri=db_uri, project_id=project_id, path="Findings/Login.md", body=b"one")
    library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    for spelling in ("Findings/Login.md", "findings/login.md", "FINDINGS/LOGIN.md"):
        with pytest.raises(LibraryError) as refused:
            _list_file(db_uri=db_uri, project_id=project_id, path=spelling, body=b"two")
        assert (refused.value.code, refused.value.details) == ("page_path_taken", {"path": spelling})

    unlisted = _list_file(db_uri=db_uri, project_id=project_id, path="notes/R\u00e9sum\u00e9.md", body=b"three")
    with write_transaction(db_uri=db_uri) as session:
        # As a delete of the listed page will: record its file, then remove its versions and its row.
        page = session.get(LibraryPageRow, unlisted)
        library.record_unlisted_file_in_transaction(session=session, page=page, at=datetime.now(UTC))
        session.exec(delete(PageVersionRow).where(col(PageVersionRow.page_id) == unlisted))
        session.delete(page)
    for spelling in ("notes/R\u00e9sum\u00e9.md", "notes/Re\u0301sume\u0301.md"):
        with pytest.raises(LibraryError) as refused:
            _list_file(db_uri=db_uri, project_id=project_id, path=spelling, body=b"four")
        assert refused.value.code == "page_path_taken"
    assert factory_home.rows(sql="SELECT project_id, path_key, path FROM library_unlisted_files") == [
        (project_id, "notes/r\u00e9sum\u00e9.md", "notes/R\u00e9sum\u00e9.md"),
    ]


@pytest.mark.parametrize(("path", "kind", "body", "code"), [
    pytest.param("notes/x.txt", "source", b"text", "invalid_argument", id="not-markdown"),
    pytest.param("../x.md", "source", b"text", "invalid_argument", id="outside"),
    pytest.param("notes/\udcff.md", "source", b"text", "invalid_argument", id="name-not-utf-8"),
    pytest.param("notes/x.md", "reports", b"text", "invalid_argument", id="unknown-kind"),
    pytest.param("notes/x.md", "source", b"caf\xe9", "page_file_not_text", id="not-text"),
    pytest.param("notes/x.md", "source", b"a" * (2 * 1024 * 1024 + 1), "page_file_too_large", id="too-large"),
])
def test_a_listing_refuses_what_no_page_keeps(factory_home, own_folder, path, kind, body, code):
    with pytest.raises(LibraryError) as refused:
        _list_file(db_uri=factory_home.db_uri, project_id=own_folder.project_id, path=path, kind=kind, body=body)

    assert refused.value.code == code
    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_pages") == [(0,)]


def test_a_listing_refuses_a_project_with_no_folder_of_its_own(factory_home, factory_work_item_project):
    for project_id in (factory_work_item_project, "alpha"):
        with pytest.raises(LibraryError) as refused:
            _list_file(db_uri=factory_home.db_uri, project_id=project_id, path="notes/x.md", body=b"x")
        assert refused.value.code == "invalid_argument"


@pytest.mark.parametrize("unmeasured", ["folds_case", "folds_normalization"])
def test_a_folder_row_with_no_measured_name_rule_never_saves(
    factory_home, factory_work_item_project, tmp_path, unmeasured,
):
    """A writer that never measured the folder's volume leaves its name rule
    out, and the row refuses rather than claim APFS's rule for a volume
    that may keep ``Notes.md`` and ``notes.md`` apart."""
    measured = {"folds_case": False, "folds_normalization": False}
    del measured[unmeasured]

    with pytest.raises(IntegrityError), write_transaction(db_uri=factory_home.db_uri) as session:
        session.add(FactoryProjectLibraryFolder(
            project_id=UUID(factory_work_item_project), owner_user_id=OWNER, folder=str(tmp_path),
            saved_at=datetime.now(UTC), **measured,
        ))

    assert factory_home.rows(sql="SELECT COUNT(*) FROM factory_project_library_folders") == [(0,)]


def test_the_unique_index_refuses_a_second_page_with_one_path_key(factory_home):
    at = datetime.now(UTC)

    def page(*, page_id: str, path: str, project_id: str = "alpha") -> LibraryPageRow:
        return LibraryPageRow(
            page_id=page_id, owner_user_id=OWNER, project_id=project_id, kind="source", title="Login", path=path,
            path_key=path_key(path=path), writer_session_id=None, writer_flow_agent=None, work_item_id=None,
            head_version=0, pending_version=None, created_at=at, updated_at=at,
        )

    with write_transaction(db_uri=factory_home.db_uri) as session:
        session.add(page(page_id="pg_first", path="Findings/Login.md"))
    with pytest.raises(IntegrityError), write_transaction(db_uri=factory_home.db_uri) as session:
        session.add(page(page_id="pg_second", path="findings/login.md"))
    with write_transaction(db_uri=factory_home.db_uri) as session:
        session.add(page(page_id="pg_other_project", path="findings/login.md", project_id="beta"))
    assert factory_home.rows(sql="SELECT page_id, file_origin FROM library_pages ORDER BY page_id") == [
        ("pg_first", "cowork"), ("pg_other_project", "cowork"),
    ]


@pytest.mark.parametrize("title", [
    "Login flake: the cookie parser throws on an empty Set-Cookie header",
    "",
    "???",
    "R\u00e9sum\u00e9 \u00fcber \u65e5\u672c",
    "\u0130stanbul \u212a",
    "x" * 200,
    "a" + " b" * 60,
    "  Spaces -- and   dashes --  ",
])
def test_created_page_id_reads_every_path_initial_path_makes(title):
    for kind in PAGE_KINDS:
        for day in (date(2026, 12, 4), date(999, 1, 2)):
            page_id = f"pg_{uuid4().hex}"
            assert created_page_id(path=initial_path(title=title, kind=kind, day=day, page_id=page_id)) == page_id


HEX = "0123456789abcdef" * 2


@pytest.mark.parametrize("path", [
    "findings/2026-12-04-login-flake.md",
    f"reports/2026-12-04-login-flake-pg_{HEX}.md",
    # The kind's folder is note, so no path starts with its own name.
    f"user_story/2026-12-04-login-flake-pg_{HEX}.md",
    f"Findings/2026-12-04-login-flake-pg_{HEX}.md",
    f"findings/2026-12-04-Login-flake-pg_{HEX}.md",
    f"findings/sub/2026-12-04-login-pg_{HEX}.md",
    f"2026-12-04-login-pg_{HEX}.md",
    f"findings/2026-12-04-login-pg_{HEX[:-1]}.md",
    f"findings/2026-12-04-login-pg_{HEX.upper()}.md",
    f"findings/2026-12-04-login-pg_{HEX}.MD",
    f"findings/2026-12-04-login--flake-pg_{HEX}.md",
    f"findings/2026-12-04--login-pg_{HEX}.md",
    f"findings/2026-12-04-pg_{HEX}.md",
    f"findings/2026-12-04-{'a' * 81}-pg_{HEX}.md",
    f"findings/26-12-04-login-pg_{HEX}.md",
    f"findings/2026-12-04-login-pg_{HEX}.md.bak",
    f"findings/2026-12-04-r\u00e9sum\u00e9-pg_{HEX}.md",
    # Arabic-Indic digits are decimal digits to Python's \d, and initial_path never writes them.
    f"findings/\u0662\u0660\u0662\u0666-\u0661\u0662-\u0660\u0664-login-pg_{HEX}.md",
    "README.md",
])
def test_created_page_id_reads_no_name_a_person_gives(path):
    assert created_page_id(path=path) is None


def test_an_image_resolves_against_the_projects_own_folder(factory_home, own_folder):
    _put(folder=own_folder.folder, path="reports/x.md", body=b"![](parser.png)\n")
    _put(folder=own_folder.folder, path="reports/parser.png", body=PNG)
    page_id = _list_file(
        db_uri=factory_home.db_uri, project_id=own_folder.project_id, path="reports/x.md", body=b"![](parser.png)\n",
    )

    image = read_page_image(db_uri=factory_home.db_uri, owner_user_id=OWNER, page_id=page_id, path="reports/parser.png")

    assert image == PageImage(data=PNG, media_type="image/png")
    for refused in ("reports/.parser.png", "../Team notes/reports/parser.png", "parser.png"):
        with pytest.raises(LibraryError) as error:
            read_page_image(db_uri=factory_home.db_uri, owner_user_id=OWNER, page_id=page_id, path=refused)
        assert error.value.code == "not_found"


def _paste(*, library_api, page_id: str, data: bytes):
    """Paste an image into the page's editor through the route the window calls."""
    from cowork import app_secret
    from tests._launch_handoff import PROOF

    return library_api.post(
        f"/api/v1/factory/library/pages/{page_id}/images", files={"file": ("shot.png", data, "image/png")},
        headers={app_secret.WINDOW_PROOF_HEADER: PROOF},
    )


@pytest.mark.usefixtures("handoff_held")
def test_a_pasted_image_lands_in_the_projects_own_folder_where_a_page_at_any_depth_links_it(
    factory_home, own_folder, library_api,
):
    """A page of a project with its own Library folder links a pasted image by a path relative to its own folder,
    and the page file route reads that path in the project's own Library folder. So the paste stores the image
    under ``images/`` there, never in the store's Library folder, for a nested listed page as for one Cowork made."""
    nested = _list_file(db_uri=factory_home.db_uri, project_id=own_folder.project_id, path=LISTED, body=b"# Notes\n")
    made = _store_page(db_uri=factory_home.db_uri, project_id=own_folder.project_id)
    store = factory_home.home / "library" / own_folder.project_id

    for page_id, up in ((nested, "../../"), (made, "../")):
        response = _paste(library_api=library_api, page_id=page_id, data=PNG)

        assert response.status_code == 201, response.text
        stored = response.json()
        assert stored["link"] == f"{up}{stored['path']}"
        assert (own_folder.folder / stored["path"]).read_bytes() == PNG
        served = library_api.get(f"/api/v1/factory/library/pages/{page_id}/files/{stored['path']}")
        assert (served.status_code, served.content) == (200, PNG)
    assert not (store / "images").exists()


@POSIX_ONLY
@pytest.mark.usefixtures("handoff_held")
@pytest.mark.parametrize("folder", ["own", "store"])
def test_a_pasted_image_takes_the_bits_of_the_page_files_beside_it(
    factory_home, factory_work_item_project, tmp_path, library_api, folder,
):
    """In a project's own Library folder, a page file Cowork writes takes the bits a new file there gets, not the
    store's private ones, so another account or a docs server that reads the folder reads its pages. A pasted image
    takes the same bits, so it reads the page's images too. In the store's Library folder, which is private, the
    page file and the image are both private."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    root = factory_home.home / "library" / project
    if folder == "own":
        root = tmp_path / "Team notes"
        root.mkdir()
        _set_folder(db_uri=db_uri, project_id=project, folder=root)
    page_id = _store_page(db_uri=db_uri, project_id=project)
    page_file = root / _row(db_uri=db_uri, page_id=page_id).path

    response = _paste(library_api=library_api, page_id=page_id, data=PNG)

    assert response.status_code == 201, response.text
    image = root / response.json()["path"]
    modes = (stat.S_IMODE(page_file.stat().st_mode), stat.S_IMODE(image.stat().st_mode))
    assert modes == ((0o666 & ~_umask(),) * 2 if folder == "own" else (0o600, 0o600))


@pytest.mark.usefixtures("handoff_held")
def test_a_paste_while_the_projects_own_folder_is_away_is_refused_and_writes_nothing(
    factory_home, own_folder, library_api,
):
    """Cowork never makes a project's own Library folder, so while it is away, as on a drive the person unplugged,
    the paste answers ``images_folder_missing`` and writes nothing, in the folder's place or in the store."""
    page_id = _list_file(db_uri=factory_home.db_uri, project_id=own_folder.project_id, path=LISTED, body=b"# Notes\n")
    away = own_folder.folder.with_name("Team notes (drive away)")
    own_folder.folder.rename(away)

    response = _paste(library_api=library_api, page_id=page_id, data=PNG)

    assert (response.status_code, response.json()) == (409, {"detail": {"error": "images_folder_missing"}})
    assert not own_folder.folder.exists()
    assert not (away / "images").exists()
    assert not (factory_home.home / "library" / own_folder.project_id / "images").exists()


@POSIX_ONLY
def test_an_image_behind_a_link_in_the_projects_own_folder_is_not_served(factory_home, own_folder):
    _put(folder=own_folder.folder, path="reports/parser.png", body=PNG)
    (own_folder.folder / "shots").symlink_to(own_folder.folder / "reports")
    page_id = _list_file(
        db_uri=factory_home.db_uri, project_id=own_folder.project_id, path="reports/x.md", body=b"x",
    )

    with pytest.raises(LibraryError) as error:
        read_page_image(db_uri=factory_home.db_uri, owner_user_id=OWNER, page_id=page_id, path="shots/parser.png")

    assert error.value.code == "not_found"


def test_a_page_whose_folder_row_is_gone_never_stops_a_list_a_start_or_the_watcher(
    factory_home, own_folder, caplog,
):
    """A deleted project takes its folder row with it, and its listed pages'
    nested paths fit no other folder. Each walk leaves those pages out, and
    an open shows the page from its last version. The watch's targets count
    the page left out, and the watcher logs that count (``LibraryWatcher._discover``)."""
    _put(folder=own_folder.folder, path=LISTED, body=b"listed")
    page_id = _list_file(db_uri=factory_home.db_uri, project_id=own_folder.project_id, path=LISTED, body=b"listed")
    with write_transaction(db_uri=factory_home.db_uri) as session:
        session.delete(session.get(FactoryProjectLibraryFolder, UUID(own_folder.project_id)))
        # A pending write too, which a list, a start and an open each try to publish.
        page = session.get(LibraryPageRow, page_id)
        page.pending_version = page.head_version
        session.add(page)

    with caplog.at_level(logging.WARNING, logger=library.__name__):
        listed = library.list_pages(db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=own_folder.project_id)
        library.recover_pending_pages(db_uri=factory_home.db_uri)
        library.capture_outside_edits(db_uri=factory_home.db_uri)
        detail = library.get_page(db_uri=factory_home.db_uri, owner_user_id=OWNER, page_id=page_id)
        targets = library.page_watch_targets(db_uri=factory_home.db_uri)

    assert [(item.page_id, item.file_missing) for item in listed] == [(page_id, False)]
    assert (targets.pages, targets.unplaced) == ({}, 1)
    assert (detail.file_state, detail.body_markdown) == ("unreadable", "listed")
    assert (own_folder.folder / LISTED).read_bytes() == b"listed"
    events = {record.event for record in caplog.records if record.name == library.__name__}
    assert events == {
        "factory_library_list_unplaced", "factory_library_publish_pending", "factory_library_start_check_unplaced",
        "factory_library_check_failed",
    }


def _drop_folder_row(*, db_uri: str, project_id: str) -> None:
    """Remove the project's folder row, as a delete of the project does."""
    with write_transaction(db_uri=db_uri) as session:
        session.delete(session.get(FactoryProjectLibraryFolder, UUID(project_id)))


def test_a_page_whose_folder_row_is_gone_refuses_a_save_a_file_restore_an_answer_and_a_send(factory_home, own_folder):
    """Each path on one page answers its own refusal for a page no Library
    folder holds, never an error a route turns into a 500."""
    from cowork.factory.ask_answers import AskError
    from cowork.factory.ask_broker import get_ask_broker
    from cowork.factory.tray import TrayError, _check_page_for_a_send

    db_uri = factory_home.db_uri
    body = b"## Needs your word\n\n- [q1] Ship it?\n"
    file = _put(folder=own_folder.folder, path=LISTED, body=body)
    page_id = _list_file(db_uri=db_uri, project_id=own_folder.project_id, path=LISTED, body=body, kind="findings")
    ((ask_id,),) = factory_home.rows(
        sql="SELECT ask_id FROM asks WHERE page_id = ? AND state = 'open'", parameters=(page_id,),
    )
    _drop_folder_row(db_uri=db_uri, project_id=own_folder.project_id)

    with pytest.raises(LibraryError) as refused:
        library.restore_page_version(
            db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, version=1, base_version=1, restore_id=str(uuid4()),
        )
    assert refused.value.code == "page_file_unreadable"
    with pytest.raises(LibraryError) as refused:
        library.restore_page_file(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, confirmed=True)
    assert refused.value.code == "page_file_unwritable"
    with pytest.raises(AskError) as refused_answer:
        get_ask_broker(db_uri=db_uri).answer(
            ask_id=ask_id, body={"answers": [{"index": 0, "values": [], "text": "Yes."}]},
        )
    assert (refused_answer.value.status_code, refused_answer.value.body) == (409, {"reason": "page_file_unreadable"})
    with pytest.raises(TrayError) as refused_send:
        _check_page_for_a_send(db_uri=db_uri, page_id=page_id)
    assert refused_send.value.code == "page_check_failed"

    assert _versions(factory_home=factory_home, page_id=page_id) == [(1, "external", None)]
    assert factory_home.rows(sql="SELECT state FROM asks WHERE ask_id = ?", parameters=(ask_id,)) == [("open",)]
    assert file.read_bytes() == body


def test_a_running_watch_goes_on_past_an_edit_of_a_page_whose_folder_row_went(watched_home, own_folder, monkeypatch):
    """A delete of the project takes its folder row while the running watch
    still has the project's listed page registered. An edit of that file
    then reads as unreadable, is never retried, and wakes the watch to read
    its targets again, which leave the page out. The watch goes on for
    every other project."""
    from cowork.factory import library_watcher

    db_uri = watched_home.db_uri
    file = _put(folder=own_folder.folder, path=LISTED, body=b"listed")
    page_id = _list_file(db_uri=db_uri, project_id=own_folder.project_id, path=LISTED, body=b"listed")

    def subscription(*_, **__):
        while True:
            yield set()

    monkeypatch.setattr(library_watcher, "watch", subscription)
    watcher = library_watcher.LibraryWatcher(db_uri=db_uri)
    watcher._configure()
    assert watcher.pages == {file: page_id}
    _drop_folder_row(db_uri=db_uri, project_id=own_folder.project_id)
    file.write_bytes(b"edited after the project went")
    watcher.refresh.clear()

    watcher._process(changes={(library_watcher.Change.modified, str(file))})

    assert watcher.page_states == {page_id: "unreadable"}
    assert file not in watcher.retry_files
    assert watcher.refresh.is_set()
    watcher._configure()
    assert watcher.pages == {}
    assert _versions(factory_home=watched_home, page_id=page_id) == [(1, "external", None)]
    assert file.read_bytes() == b"edited after the project went"


def _delete_project(*, db_uri: str, project_id: str) -> None:
    """Delete the project as the window's delete does. The cascade of its
    row takes the project's Library folder row."""
    from sqlmodel import Session, SQLModel

    from cowork.db import session as db_session
    from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
    from cowork.services.projects import ProjectService

    engine = db_session.get_engine(db_uri)
    # The tables of the app's rows a delete of a project reads, such as its conversations.
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        assert ProjectService(ScopedSession(session, LOCAL_SCOPE)).delete_project(UUID(project_id))


def test_a_delete_of_the_project_forgets_the_files_its_folder_left_unlisted(
    factory_home, factory_work_item_project, tmp_path,
):
    """A listed page deleted for good leaves its file in the folder with a
    record that keeps the listing from listing it again. Only that folder's
    listing reads the record, so a delete of the project takes it with the
    folder row, and another project's record stays."""
    db_uri = factory_home.db_uri
    folder = tmp_path / "Team notes"
    _put(folder=folder, path=LISTED, body=b"# Notes\n")
    _set_folder(db_uri=db_uri, project_id=factory_work_item_project, folder=folder)
    page_id = _list_file(db_uri=db_uri, project_id=factory_work_item_project, path=LISTED, body=b"# Notes\n")
    library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    library.delete_archived(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, keep_file=True)
    with write_transaction(db_uri=db_uri) as session:
        session.add(LibraryUnlistedFile(
            project_id="another", path_key=path_key(path="notes.md"), path="notes.md", unlisted_at=datetime.now(UTC),
        ))
    assert sorted(factory_home.rows(sql="SELECT project_id FROM library_unlisted_files")) == sorted([
        ("another",), (factory_work_item_project,),
    ])

    _delete_project(db_uri=db_uri, project_id=factory_work_item_project)

    assert factory_home.rows(sql="SELECT project_id FROM library_unlisted_files") == [("another",)]
    assert (folder / LISTED).read_bytes() == b"# Notes\n"


@pytest.mark.parametrize("first_writer", ["external", "user"])
def test_a_delete_of_the_project_leaves_a_page_a_listing_made_as_the_persons(
    factory_home, factory_work_item_project, tmp_path, first_writer,
):
    """A page a listing made from a file in the folder has no place in the
    store, so a delete of the project neither marks it for a publish there
    nor makes it Cowork's: it keeps ``file_origin`` ``folder`` and no
    pending write, and its file stays as it was. Its path, the person's
    file's own, tells it from a page Cowork made, whichever writer its
    version 1 names."""
    db_uri = factory_home.db_uri
    folder = tmp_path / "Team notes"
    file = _put(folder=folder, path=LISTED, body=b"# Notes\n")
    _set_folder(db_uri=db_uri, project_id=factory_work_item_project, folder=folder)
    page_id = _list_file(db_uri=db_uri, project_id=factory_work_item_project, path=LISTED, body=b"# Notes\n")
    if first_writer == "user":
        _name_the_person_as_first_writer(db_uri=db_uri, page_id=page_id)
    before = _identity(file=file)

    _delete_project(db_uri=db_uri, project_id=factory_work_item_project)

    listed = _row(db_uri=db_uri, page_id=page_id)
    assert (listed.file_origin, listed.pending_version) == ("folder", None)
    assert _identity(file=file) == before


@pytest.mark.parametrize("found", [False, True], ids=["made", "found"])
@pytest.mark.parametrize("check", ["open", "list", "start", "save"])
def test_a_page_cowork_copied_into_the_projects_own_folder_keeps_its_head_after_a_delete_of_the_project(
    factory_home, factory_work_item_project, tmp_path, check, found,
):
    """A delete of the project takes its folder row, so each page Cowork
    made has its file in the store's Library folder again, where a page
    copied at the folder's Save still has its file from before the Save. The
    next open, list, start or save writes the page's head there, and keeps
    no version of that older file as an edit made outside Cowork. So does a
    page whose file the Save found at its path, the person's file, which
    takes ``file_origin`` ``cowork`` again with its file in the store."""
    db_uri = factory_home.db_uri
    project = factory_work_item_project
    page_id = _store_page(db_uri=db_uri, project_id=project, body=b"# v1\n")
    path = _row(db_uri=db_uri, page_id=page_id).path
    in_store = library.store_library_folder(db_uri=db_uri) / project / path
    folder = tmp_path / "Team notes"
    folder.mkdir()
    if found:
        _put(folder=folder, path=path, body=b"# v1\n")
    _set_folder(db_uri=db_uri, project_id=project, folder=folder)
    assert _copy(factory_home=factory_home, project_id=project, folder=folder) == (0 if found else 1)
    assert _row(db_uri=db_uri, page_id=page_id).file_origin == ("folder" if found else "cowork")
    library.save_page_version(
        db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, base_version=1, markdown="# v2\n", summary=None,
        save_id=str(uuid4()),
    )
    assert ((folder / path).read_bytes(), in_store.read_bytes()) == (b"# v2\n", b"# v1\n")

    _delete_project(db_uri=db_uri, project_id=project)
    assert factory_home.rows(sql="SELECT COUNT(*) FROM factory_project_library_folders") == [(0,)]
    if check == "open":
        library.get_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    elif check == "list":
        library.list_pages(db_uri=db_uri, owner_user_id=OWNER, project_id=project)
    elif check == "start":
        library.recover_pending_pages(db_uri=db_uri)
        library.capture_outside_edits(db_uri=db_uri)
    else:
        library.save_page_version(
            db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, base_version=2, markdown="# v3\n", summary=None,
            save_id=str(uuid4()),
        )

    head = b"# v3\n" if check == "save" else b"# v2\n"
    assert in_store.read_bytes() == head
    assert [version[:2] for version in _versions(factory_home=factory_home, page_id=page_id)] == (
        [(1, "user"), (2, "user"), (3, "user")] if check == "save" else [(1, "user"), (2, "user")]
    )
    assert library.get_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id).body_markdown == head.decode()
    assert (_row(db_uri=db_uri, page_id=page_id).pending_version, _row(db_uri=db_uri, page_id=page_id).file_origin) == (
        None, "cowork",
    )
    assert (folder / path).read_bytes() == b"# v2\n"


def _keeps_file(*, db_uri: str, page_id: str) -> bool:
    """What the archived page's Delete dialog says about its file, as the window reads it from the list."""
    pages = library.list_pages(db_uri=db_uri, owner_user_id=OWNER, include_trashed=True, include_reminded=True)
    (page,) = (page for page in pages if page.page_id == page_id)
    return page.delete_keeps_file


def _delete_archived(*, db_uri: str) -> int:
    """Delete each archived page for good, one at a time as the person does
    through the window (``library.delete_archived``), and count the pages
    that went. Each delete sends what the page's dialog said about its file
    (``_keeps_file``). One that answers ``page_file_kept``, as after the
    person changed the file since the list was read, is deleted again with
    what the list says then, as the person does after the window says so.
    One that answers ``page_file_unwritable`` leaves its page archived."""
    with read_transaction(db_uri=db_uri) as session:
        archived = session.exec(
            select(LibraryPageRow.page_id).where(col(LibraryPageRow.trashed_at).is_not(None))
            .order_by(col(LibraryPageRow.trashed_at), col(LibraryPageRow.page_id))
        ).all()
    deleted = 0
    for page_id in archived:
        for _ in range(2):
            try:
                library.delete_archived(
                    db_uri=db_uri, owner_user_id=OWNER, page_id=page_id,
                    keep_file=_keeps_file(db_uri=db_uri, page_id=page_id),
                )
            except LibraryError as error:
                if error.code == "page_file_kept":
                    continue
                if error.code != "page_file_unwritable":
                    raise
                break
            deleted += 1
            break
    return deleted


def test_the_delete_of_a_page_no_folder_holds_removes_its_records_and_leaves_its_file(factory_home, own_folder, caplog):
    """A page of a deleted project that had its own Library folder still goes
    when the person deletes it. Cowork can't reach its file, so the file
    stays where it is."""
    from cowork.factory import library_purge

    db_uri = factory_home.db_uri
    file = _put(folder=own_folder.folder, path=LISTED, body=b"listed")
    page_id = _list_file(db_uri=db_uri, project_id=own_folder.project_id, path=LISTED, body=b"listed")
    library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    _drop_folder_row(db_uri=db_uri, project_id=own_folder.project_id)

    with caplog.at_level(logging.INFO, logger=library_purge.__name__):
        deleted = _delete_archived(db_uri=db_uri)

    assert deleted == 1
    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_pages") == [(0,)]
    assert factory_home.rows(sql="SELECT COUNT(*) FROM page_versions") == [(0,)]
    assert file.read_bytes() == b"listed"
    assert [
        (record.levelname, record.event) for record in caplog.records if record.name == library_purge.__name__
    ] == [("WARNING", "factory_library_delete_unplaced"), ("INFO", "factory_library_page_deleted")]


@pytest.mark.parametrize("copy", ["unchanged", "edited"])
def test_a_delete_removes_a_file_where_the_folder_row_it_reads_under_the_writer_places_it(
    factory_home, factory_work_item_project, tmp_path, copy,
):
    """A project's folder saved after the page was archived holds a copy of
    every page, the archived ones too. The delete places the page's file by
    the folder row it reads under the writer lock, so it removes that copy, a
    file Cowork made there, or keeps it once the person edited it. The page's
    file in the store's Library folder, which the Save left where it was,
    goes either way with the temporary copies beside it, since that folder
    is Cowork's own."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    page_id = _store_page(db_uri=db_uri, project_id=project, kind="source")
    library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    path = _row(db_uri=db_uri, page_id=page_id).path
    in_store = library.store_library_folder(db_uri=db_uri) / project / path
    staged = in_store.with_name(f".{in_store.name}.{uuid4().hex}.tmp")
    staged.write_bytes(b"# source\n")
    copied = tmp_path / "notes" / path
    copied.parent.parent.mkdir()
    _set_folder(db_uri=db_uri, project_id=project, folder=tmp_path / "notes")
    assert _copy(factory_home=factory_home, project_id=project, folder=tmp_path / "notes") == 1
    assert copied.exists() and in_store.exists()
    if copy == "edited":
        copied.write_bytes(b"# source\n\nThe person's own words.\n")

    deleted = _delete_archived(db_uri=db_uri)

    assert deleted == 1
    assert copied.exists() == (copy == "edited")
    assert not in_store.exists() and not staged.exists()
    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_pages") == [(0,)]
