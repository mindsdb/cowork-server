"""Let a Project name its own Library folder and remember how its volume
compares names, mark where each page's file came from, key each page's path
as its volume compares names, name the hidden file a delete moves a page's
file to, and remember the files whose listed page was deleted. Its downgrade
also copies the images pasted into a project's own Library folder back to
the store's Library folder, where the preceding build reads them."""

import errno
import os
import re
import secrets
import shlex
import stat
import sys
import unicodedata
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple
from uuid import UUID

import sqlalchemy as sa
from alembic import context, op
from alembic.util import CommandError

revision = "bd938e5909bb"
down_revision = "a6e9c78b1510"
branch_labels = None
depends_on = None


def _path_key(*, path: str) -> str:
    """``cowork.factory.library_contracts.path_key`` as this revision ships
    it, kept here so the backfill stays the same when a later build changes
    the module. Every page's path before this revision is the lowercase
    ASCII path ``initial_path`` makes, which this key and every volume's
    page key (``NameFolding.key``) keep as it is."""
    return "/".join(
        unicodedata.normalize("NFC", unicodedata.normalize("NFD", part).casefold()) for part in path.split("/")
    )


def upgrade() -> None:
    op.create_table(
        "factory_project_library_folders",
        sa.Column(
            "project_id",
            sa.Uuid(),
            sa.ForeignKey("projects.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("owner_user_id", sa.String(), nullable=False),
        sa.Column("folder", sa.String(4096), nullable=False),
        sa.Column("saved_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("over_limit_at", sa.DateTime(timezone=True)),
        sa.Column("over_limit", sa.String()),
        sa.Column("listed_at", sa.DateTime(timezone=True)),
        sa.Column("folds_case", sa.Boolean(), nullable=False),
        sa.Column("folds_normalization", sa.Boolean(), nullable=False),
    )
    op.add_column(
        "library_pages", sa.Column("file_origin", sa.String(), nullable=False, server_default="cowork"),
    )
    # SQLite adds a NOT NULL column to a table that has rows only with a
    # default. Every row gets its key below, and the model writes the key of
    # every page it adds.
    op.add_column("library_pages", sa.Column("path_key", sa.String(), nullable=False, server_default=""))
    connection = op.get_bind()
    keys = [
        {"page_id": page_id, "path_key": _path_key(path=path)}
        for page_id, path in connection.exec_driver_sql("SELECT page_id, path FROM library_pages")
    ]
    if keys:
        connection.execute(sa.text("UPDATE library_pages SET path_key = :path_key WHERE page_id = :page_id"), keys)
    op.create_index(
        "ux_library_pages_project_path_key", "library_pages", ["project_id", "path_key"], unique=True,
    )
    op.add_column("library_pages", sa.Column("set_aside_root", sa.String()))
    op.add_column("library_pages", sa.Column("set_aside_path", sa.String()))
    op.create_table(
        "library_unlisted_files",
        sa.Column("project_id", sa.String(), primary_key=True),
        sa.Column("path_key", sa.String(), primary_key=True),
        sa.Column("path", sa.String(), nullable=False),
        sa.Column("unlisted_at", sa.DateTime(timezone=True), nullable=False),
    )


#: The pages a listing found in a project's own Library folder.
_LISTED_PAGES = "SELECT page_id FROM library_pages WHERE file_origin = 'folder'"


def _store_path(*, kind: str, title: str, created_at: str, page_id: str) -> str:
    """``cowork.factory.library_contracts.initial_path`` as this revision
    ships it, on the day ``created_at`` names: ``<kind>/<day>-<slug>-<page
    id>.md``, which the preceding build places in the store's Library folder.
    A stored date that doesn't start with a day takes today's."""
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:80].rstrip("-") or "page"
    day = created_at[:10] if re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", created_at[:10]) else None
    return f"{kind}/{day or datetime.now(UTC).date().isoformat()}-{slug}-{page_id}.md"


#: The listed pages that may hold a version from Cowork no file ever held:
#: one whose publish still waits, and one with an outside edit kept right on
#: top of a version from Cowork (a save or a restore from the window, or an
#: agent's save, so any actor but ``external``). An outside edit that lands
#: before a pending publish, as a ``git pull`` or a sync while the folder was
#: away, or an editor's save between the publish's check and its rename, is
#: kept as an ``external`` version on top of the save and clears the pending
#: marker (``_capture_outside_edit`` in ``cowork/factory/library.py``), so
#: the save lives only in its version. A page's versions don't record
#: whether a version reached its file, so the same shape from a save that
#: did, edited later in the person's editor, is kept too. Each comes with
#: its project, its path in the project's own Library folder and its head's
#: body, which a page with no head blob, never stored, lacks.
_UNPUBLISHED_LISTED_PAGES = (
    "SELECT page.page_id, page.project_id, page.kind, page.title, page.created_at, page.path, head.body "
    "FROM library_pages AS page "
    "LEFT JOIN page_versions AS version ON version.page_id = page.page_id AND version.version = page.head_version "
    "LEFT JOIN page_blobs AS head ON head.sha256 = version.sha256 "
    "WHERE page.file_origin = 'folder' AND (page.pending_version IS NOT NULL OR EXISTS ("
    "SELECT 1 FROM page_versions AS saved JOIN page_versions AS edit "
    "ON edit.page_id = saved.page_id AND edit.version = saved.version + 1 "
    "WHERE saved.page_id = page.page_id AND json_extract(saved.actor, '$.kind') != 'external' "
    "AND json_extract(edit.actor, '$.kind') = 'external'))"
)


class _KeptPage(NamedTuple):
    """A listed page ``_keep_unpublished_listed_pages`` keeps."""

    project_id: str
    kind: str
    #: Its path in the project's own Library folder, where its links were written.
    listed_path: str
    #: Its path in the store's Library folder from now on (``_store_path``).
    kept_path: str
    head: bytes | None


def _keep_unpublished_listed_pages() -> None:
    """Keep each page listed from a project's own Library folder that may
    hold a version from Cowork no file ever held
    (``_UNPUBLISHED_LISTED_PAGES``), as a page of the store's Library folder
    that the preceding build publishes. A save kept as a pending write while
    the folder was away, as on a drive the person unplugged, is in no file,
    and so is a save an outside edit landed on before its publish, which
    lives only in its own version below the edit, so deleting the page would
    lose it. The rule also keeps a page whose save reached its file and that
    the person's editor changed later, since nothing tells the two apart.
    The page takes the path ``_store_path`` makes, under its own kind, which
    the preceding build places at ``<kind>/<name>`` in the store's Library
    folder, and ``file_origin`` ``cowork``, and waits for its publish at its
    head, so that build's start writes the head there. Its versions, the
    save among them, its tray notes and sends, and its source requests stay
    with it. Last, each pasted image its head links is put where its link
    reads it from the new path (``_reach_kept_pages_images``)."""
    connection = op.get_bind()
    kept = {
        page_id: _KeptPage(
            project_id=project_id, kind=kind, listed_path=path, head=None if head is None else bytes(head),
            kept_path=_store_path(kind=kind, title=title, created_at=str(created_at), page_id=page_id),
        )
        for page_id, project_id, kind, title, created_at, path, head
        in connection.exec_driver_sql(_UNPUBLISHED_LISTED_PAGES)
    }
    if kept:
        # A path the store's folder holds is lowercase ASCII, so its key is itself.
        connection.execute(sa.text(
            "UPDATE library_pages SET path = :path, path_key = :path, file_origin = 'cowork', "
            "pending_version = head_version WHERE page_id = :page_id"
        ), [{"page_id": page_id, "path": page.kept_path} for page_id, page in kept.items()])
        _reach_kept_pages_images(kept=list(kept.values()))


def _keep_found_pages() -> None:
    """Give each page whose file the folder's Save found at its path
    ``file_origin`` ``cowork`` again, before the rollback deletes the pages a
    listing made (``copy_pages_into_folder_in_transaction`` in
    ``cowork/factory/library.py`` gives it ``folder``, since the file may be
    the person's). Cowork made such a page in the store's Library folder,
    under its own kind, where the preceding build places it, so the rollback
    marks it for its publish there (``_republish_pages_in_own_folders``), and
    its versions stay. A page Cowork made has the path ``initial_path`` gave
    it, which ends in its own page id; a page a listing made has the path of
    the person's file, which never does. The person's file in the folder
    stays as it is."""
    connection = op.get_bind()
    found = [
        {"page_id": page_id}
        for page_id, path in connection.exec_driver_sql(
            "SELECT page_id, path FROM library_pages WHERE file_origin = 'folder'"
        )
        if path.endswith(f"-{page_id}.md")
    ]
    if found:
        connection.execute(sa.text("UPDATE library_pages SET file_origin = 'cowork' WHERE page_id = :page_id"), found)


def _republish_pages_in_own_folders() -> None:
    """Mark each page Cowork made in a project that has its own Library
    folder as waiting for its publish. The preceding build places those
    pages' files in the store's Library folder, where a page copied at the
    Save still has its file from before the Save and a page made since has
    none. Without the mark, that build's start check would keep the older
    file as an ``external`` version on top of the head. With it, the start's
    recovery writes the head there, as a crashed publish's would. A folder
    row's id is the project's UUID as 32 hex digits, and a page's is its
    hyphenated text."""
    op.execute(
        "UPDATE library_pages SET pending_version = head_version "
        "WHERE file_origin = 'cowork' AND head_version > 0 "
        "AND lower(replace(project_id, '-', '')) IN (SELECT lower(project_id) FROM factory_project_library_folders)"
    )


#: The hidden name this revision's delete gives a page's file while it
#: checks it (``cowork.factory.library_purge``): ``.cowork-purge-``, 12 hex
#: digits, ``-``, 16 hex digits and ``.purge``.
_SET_ASIDE_NAME = re.compile(r"\.cowork-purge-[0-9a-f]{12}-[0-9a-f]{16}\.purge")

#: Each page whose row records a file a delete left under its hidden name:
#: the project's own Library folder the delete moved it in and the hidden
#: file's path there, as the delete wrote them, whether or not the project
#: or its folder row is still there.
_SET_ASIDE_PAGES = (
    "SELECT page_id, path, set_aside_root, set_aside_path FROM library_pages "
    "WHERE set_aside_root IS NOT NULL ORDER BY page_id"
)

def _stem_and_suffix(name: str) -> tuple[str, str]:
    """``name`` without its last ``.`` part, and that part with its ``.``."""
    stem, dot, suffix = name.rpartition(".")
    return (stem, dot + suffix) if stem else (name, "")


def _kept_name(name: str) -> str:
    """``cowork.common.paths.kept_name`` as this revision ships it:
    ``<name without .md> (kept <6 hex>).md``."""
    stem, suffix = _stem_and_suffix(name)
    return f"{stem} (kept {secrets.token_hex(3)}){suffix}"


def _is_kept_name(entry: str, *, of: str) -> bool:
    """Whether ``entry`` is a name ``_kept_name`` makes for ``of``."""
    stem, suffix = _stem_and_suffix(of)
    return re.fullmatch(f"{re.escape(stem)} \\(kept [0-9a-f]{{6}}\\){re.escape(suffix)}", entry) is not None


#: ``os.O_NOFOLLOW`` where the platform has it.
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)


#: ``os.O_BINARY`` where the platform has it, so a copy keeps its bytes on
#: Windows, where a descriptor opened without it writes each LF as CRLF.
_O_BINARY = getattr(os, "O_BINARY", 0)


#: How many bytes of a file ``_copy_exclusively`` reads and writes at a time.
_COPY_CHUNK_BYTES = 1 << 16


def _holds(*, target: Path, fd: int) -> bool:
    """``cowork.common.paths._holds_open_file`` as this revision ships it:
    whether ``target`` is the file ``fd`` is open on, unchanged from what
    ``fd`` reports now (``_identity``). A name no entry has holds no file,
    and any other error of the lstat raises."""
    try:
        named = os.lstat(target)
    except FileNotFoundError:
        return False
    return _identity(named) == _identity(os.fstat(fd))


def _copy_exclusively(*, source: Path, target: Path, mode: int | None = None) -> None:
    """Copy ``source`` to a new file at ``target``, created only where no
    entry is before a byte is read, with the permission bits ``mode``, else
    those of ``source``, a chunk at a time, so the copy holds one chunk in
    memory whatever the file's size, and sync it. The copy counts
    only while ``source``, opened following no link (``_no_link``), is still
    the file its name held, unchanged, once copied (``_identity``), and
    ``target`` still holds the copy (``_holds``). A copy that fails
    part-way, or whose source changed meanwhile, raises, and ``source``
    stays as it is. A sync that renamed its own file over ``target`` while
    the copy ran, or a ``target`` that went meanwhile, leaves the copy in a
    file no name holds, so the copy raises ``FileExistsError``. It removes
    the file it made while ``target`` still holds it, so a file that took
    the name since stays. A new file on exFAT and FAT32 on macOS takes
    another inode number once its first bytes are written, so each
    comparison takes the copy as it is after the last write."""
    with open(source, "rb", opener=_no_link) as reader:
        read = os.fstat(reader.fileno())
        bits = stat.S_IMODE(read.st_mode) if mode is None else mode
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW | _O_BINARY, bits)
        with os.fdopen(fd, "wb") as writer:
            try:
                remaining = read.st_size
                while remaining > 0 and (chunk := reader.read(min(remaining, _COPY_CHUNK_BYTES))):
                    writer.write(chunk)
                    remaining -= len(chunk)
                writer.flush()
                os.fsync(writer.fileno())
                if not _identity(read) == _identity(os.fstat(reader.fileno())) == _identity(os.lstat(source)):
                    raise OSError(errno.EAGAIN, "The file changed while it was copied", str(source))
                if not _holds(target=target, fd=writer.fileno()):
                    raise FileExistsError(errno.EEXIST, "The name no longer holds the file copied to it", str(target))
            except BaseException:
                with suppress(OSError):
                    if _holds(target=target, fd=writer.fileno()):
                        os.unlink(target)
                raise


def _publish(*, folder: Path, aside: str, name: str) -> None:
    """Give the file at ``aside`` in ``folder`` the name ``name`` only while
    no entry has it: a hard link, or on a volume with no hard link, such as
    exFAT and FAT32 on macOS, a copy to a file created only where no entry
    is (``_copy_exclusively``). Only then does ``aside`` go, so a crash
    mid-copy leaves the whole file under its hidden name. A name that an
    entry has, before the copy or while it runs, raises ``FileExistsError``
    and leaves ``aside`` as it is."""
    source, target = folder / aside, folder / name
    follow = {"follow_symlinks": False} if os.link in os.supports_follow_symlinks else {}
    try:
        os.link(source, target, **follow)
    except (FileExistsError, FileNotFoundError):
        raise
    except OSError:
        _copy_exclusively(source=source, target=target)
    os.unlink(source)


def _a_folder(path: Path) -> bool:
    """Whether ``path`` is a folder and not a link to one."""
    try:
        return stat.S_ISDIR(os.lstat(path).st_mode)
    except (FileNotFoundError, NotADirectoryError):
        return False


def _there(path: Path) -> bool:
    """Whether an entry is at ``path``, a link included. Only a missing entry
    answers False; any other error of the lstat raises."""
    try:
        os.lstat(path)
    except FileNotFoundError:
        return False
    return True


#: What reading a folder answers when the person running the downgrade may
#: not read it, as a volume's ``.Trashes`` (mode 01333) answers even its
#: owner.
_UNREADABLE = frozenset({errno.EACCES, errno.EPERM})


def _walk_skips(name: str) -> bool:
    """``cowork.factory.library_folder.walk_skips_folder`` as this revision
    ships it, kept here so the downgrade walks as the start's walk for a
    marker does when a later build changes the module: it leaves out a
    folder whose name starts with ``.``, such as ``.git`` and a volume's
    ``.Trashes``, one named ``node_modules``, one named ``_cowork-factory``
    in any case, where Factory keeps worktrees, and Windows' ``$RECYCLE.BIN``
    and ``System Volume Information`` in any case."""
    if name.startswith(".") or name == "node_modules":
        return True
    return _path_key(path=name) in {
        _path_key(path=skipped) for skipped in ("_cowork-factory", "$RECYCLE.BIN", "System Volume Information")
    }


def _holder(*, root: Path, folder: tuple[str, ...], aside: str) -> Path | None:
    """The folder that holds the hidden name ``aside``, as this revision's
    start looks for it (``_find_set_aside`` in
    ``cowork.factory.library_purge``): ``folder`` below ``root`` when each
    folder on the way is a folder, not a link, and holds the name there;
    otherwise the first folder below ``root`` that a walk finds the name in,
    in name order and depth first, as the start's walk goes. The walk enters
    no link and leaves out each folder ``_walk_skips`` names, and a folder
    below ``root`` that it may not read. It enters a folder that only the
    Library's own walk leaves out, such as one whose name a page's path
    can't hold. It lists each folder before it looks for the name there, so
    it leaves out a folder that can be entered but not listed, as with mode
    0333, as the start's walk leaves out a folder it can't open to read. It
    has no limit on the entries it reads. None when no
    folder the walk reads holds the name. A root that isn't there or isn't a
    folder, a folder on ``folder``'s path that can't be read, and any other
    error of the walk raise."""
    if not stat.S_ISDIR(os.lstat(root).st_mode):
        raise NotADirectoryError(errno.ENOTDIR, "The Library folder is not a folder", str(root))
    if all(_a_folder(root.joinpath(*folder[:depth])) for depth in range(1, len(folder) + 1)):
        if _there(root.joinpath(*folder, aside)):
            return root.joinpath(*folder)
    unread: list[tuple[str, ...]] = [()]
    while unread:
        parts = unread.pop()
        current = root.joinpath(*parts)
        try:
            with os.scandir(current) as entries:
                below = sorted(
                    entry.name for entry in entries
                    if entry.is_dir(follow_symlinks=False) and not _walk_skips(entry.name)
                )
            if _there(current / aside):
                return current
        except OSError as error:
            # The root and the folders on the marker's own path raise, as the delete's walk does.
            if parts == folder[:len(parts)] or error.errno not in _UNREADABLE:
                raise
            continue
        unread.extend((*parts, name) for name in reversed(below))
    return None


#: ``os.O_NONBLOCK`` where the platform has it, so an open never waits on a
#: FIFO's writer.
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)


def _no_link(path: str, flags: int) -> int:
    """An ``open`` opener that follows no link at ``path`` and never waits on
    a FIFO's writer."""
    return os.open(path, flags | _O_NOFOLLOW | _O_NONBLOCK)


def _identity(info: os.stat_result) -> tuple[int, int, int, int, int]:
    """``cowork.common.paths.file_identity`` as this revision ships it: what
    changes when a file is replaced or written, its device and inode number,
    size, and change and modification times."""
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


#: How many bytes of each file ``_same_bytes`` compares at a time.
_COMPARE_CHUNK_BYTES = 1 << 16


def _same_bytes(*, aside: Path, other: Path) -> bool:
    """Whether ``other`` and ``aside`` are regular files of one size that
    hold the very same bytes, as a crash between a give-back's copy and its
    unlink leaves them on a volume with no hard link (``_publish``). As this
    revision's delete compares them (``_same_bytes`` in
    ``cowork.factory.library_purge``), the bytes are compared a chunk at a
    time whatever their size, and each file is opened following no link
    (``_no_link``) and is still the file its name held, unchanged, once
    read. A link, a folder, a file that changed while it was read, and a
    file that can't be read hold other bytes."""
    try:
        held, found = os.lstat(aside), os.lstat(other)
        if not (stat.S_ISREG(held.st_mode) and stat.S_ISREG(found.st_mode)) or held.st_size != found.st_size:
            return False
        with open(aside, "rb", opener=_no_link) as first, open(other, "rb", opener=_no_link) as second:
            before = os.fstat(first.fileno()), os.fstat(second.fileno())
            remaining = held.st_size
            while remaining > 0:
                chunk = first.read(min(remaining, _COMPARE_CHUNK_BYTES))
                if not chunk or chunk != second.read(len(chunk)):
                    return False
                remaining -= len(chunk)
            after = os.fstat(first.fileno()), os.fstat(second.fileno())
    except OSError:
        return False
    return all(
        _identity(named) == _identity(read) == _identity(then)
        for named, read, then in zip((held, found), before, after, strict=True)
    )


def _give_back(*, holder: Path, aside: str, name: str) -> None:
    """Give the file at ``aside`` in ``holder`` back at ``name``, or beside a
    file that has ``name`` as ``<name without .md> (kept <6 hex>).md``, only
    while no entry has that name (``_publish``). When ``name`` or a kept name
    already holds the file, as the very file or as a regular file with the
    very same bytes (``_same_bytes``), as a crash between a give-back's hard
    link or copy and its unlink leaves it, only ``aside`` goes, and no byte
    is lost. The very file counts only while the file at ``aside`` and the
    other file each have a second link, as one file under both names has,
    as the delete's twin check counts it: on a volume that reports one inode
    number for every file, as some network drives on Windows do,
    ``os.path.samestat`` reads any two files as one. Files at both names
    raise ``FileExistsError`` and leave ``aside`` as it is."""
    held = os.lstat(holder / aside)
    with os.scandir(holder) as entries:
        twins = [
            entry for entry in entries
            if (entry.name == name or _is_kept_name(entry.name, of=name)) and (
                (held.st_nlink > 1 and entry.stat(follow_symlinks=False).st_nlink > 1
                 and os.path.samestat(held, entry.stat(follow_symlinks=False)))
                or _same_bytes(aside=holder / aside, other=Path(entry.path))
            )
        ]
    if twins:
        os.unlink(holder / aside)
        return
    for target in (name, _kept_name(name)):
        try:
            _publish(folder=holder, aside=aside, name=target)
        except FileExistsError:
            continue
        return
    raise FileExistsError(errno.EEXIST, "Another file has the name and the kept name", str(holder / name))


def _what_to_do(error: Exception) -> str:
    """The step that lets the downgrade give a file back after ``error``."""
    code = getattr(error, "errno", None)
    if code in _UNREADABLE:
        return "a folder on its path is there but can't be read or written: make it readable and writable"
    if code in (errno.ENOENT, errno.ENOTDIR):
        return "its Library folder isn't there: bring it back where it was"
    if code == errno.EAGAIN:
        return "it changed while the downgrade copied it: run the downgrade again"
    return "fix that error"


def _leave_command() -> str:
    """The command that runs this downgrade again with the override, ``-x``
    before ``downgrade``: on the database ``DATABASE_URI`` names, when the
    environment names one, and to the revision the person gave."""
    revision = context.get_context().opts.get("destination_rev") or "<revision>"
    command = shlex.join(
        ["uv", "run", "alembic", "-c", "cowork/factory/alembic.ini", "-x", "set_aside=leave", "downgrade", revision],
    )
    database_uri = os.environ.get("DATABASE_URI")
    return f"DATABASE_URI={shlex.quote(database_uri)} {command}" if database_uri else command


def _give_back_set_aside_files() -> None:
    """Give back each file this revision's delete moved to its hidden name and
    left there, which the page's row records (``set_aside_root`` and
    ``set_aside_path``): a crash, or a folder that went away after the move,
    leaves one before any start of this revision's build gives it back. The
    preceding build knows no such name, so the person's edit would stay
    hidden for good. The rows alone find each file, so a page whose project
    was deleted counts too.

    Each file is looked for where its row records it, and when that folder
    lacks the name or isn't there, by a walk of the row's Library folder
    that enters no link and leaves out each folder ``_walk_skips`` names,
    dot folders such as ``.git`` and ``.Trashes`` among them, and a folder
    it may not read (``_holder``). A walk that finds it nowhere
    leaves nothing to give back: the person moved or removed it, or moved it
    into a folder the walk leaves out. A file found goes back in the folder
    it is in, at its page's name, or beside a file that has the name as
    ``<name without .md> (kept <6 hex>).md`` (``_give_back``). The give-back
    makes a name only where no entry is. It removes the hidden file once a
    visible name holds it, or when the page's name or a kept name already
    holds it, as the very file or with the very same bytes, and it removes
    the file of a copy that fails part-way, which it made itself. Nothing
    else is removed.

    When a file can't be given back, as when its Library folder isn't there
    or a folder on its path can't be read or written, the downgrade prints
    to stderr each such file's absolute path, the name it should take and
    what to do (``_what_to_do``), and the command that runs the downgrade
    again with the override, ``-x`` before ``downgrade``
    (``_leave_command``), and it raises ``CommandError`` with the same text
    before it changes the schema. Files given back before it raises stay
    given back. With ``-x set_aside=leave``, the downgrade prints the list
    and goes on, and each listed file stays under its hidden name, which no
    row records once the downgrade drops the columns."""
    connection = op.get_bind()
    stranded = []
    for page_id, path, root, hidden in connection.exec_driver_sql(_SET_ASIDE_PAGES).all():
        *folder, aside = hidden.split("/")
        name = path.split("/")[-1]
        where = Path(root).joinpath(*folder)
        try:
            if (not Path(root).is_absolute() or not _SET_ASIDE_NAME.fullmatch(aside)
                    or any(part in ("", ".", "..") for part in (*folder, name))):
                raise ValueError("Not a name or a path a delete of this revision makes")
            holder = _holder(root=Path(root), folder=tuple(folder), aside=aside)
            if holder is not None:
                where = holder
                _give_back(holder=holder, aside=aside, name=name)
        except (OSError, ValueError) as error:
            reason = errno.errorcode.get(getattr(error, "errno", None) or 0, type(error).__name__)
            stranded.append(
                f"  {where / aside}\n    should be {where / name} (page {page_id}, {reason}: {_what_to_do(error)})"
            )
    if not stranded:
        return
    files = "\n".join(stranded)
    if context.get_x_argument(as_dictionary=True).get("set_aside") == "leave":
        # Printed rather than logged: the alembic command line configures no logging.
        print(
            "The downgrade could not give back these files a delete left under hidden names, and leaves each one "
            f"under its hidden name, which no row records once the downgrade ends:\n{files}",
            file=sys.stderr,
        )
        return
    refusal = (
        "The downgrade could not give back these files a delete left under hidden names, and the preceding build "
        f"knows no such name:\n{files}\nDo what each file's line says, and run the downgrade again. To downgrade now "
        "and leave each of these files under its hidden name, run it with -x set_aside=leave before downgrade:\n"
        f"  {_leave_command()}"
    )
    # Printed as well as raised: the alembic command line wraps a failure's message to the terminal's width.
    print(refusal, file=sys.stderr)
    raise CommandError(refusal)


#: A name a paste gives an image, as this revision ships it (``IMAGE_ID`` in
#: ``cowork/services/comment_images.py``): 32 hex digits and the extension of
#: the image's type.
_PASTED_IMAGE = re.compile(r"[0-9a-f]{32}\.(?:png|jpg|gif|webp)")


def _store_library() -> Path:
    """``cowork.factory.library.store_library_folder`` as this revision ships
    it, for the database the downgrade runs on: the folder the app's
    ``COWORK_LIBRARY_DIR`` setting names, else ``library`` beside the
    database file, expanded and absolute. The preceding build places it the
    same way. The setting comes from the app's settings, which also read it
    from an ``.env`` file and match its name in any letter case, so the
    downgrade finds the folder the build reads."""
    from cowork.common.settings.app_settings import get_app_settings

    database = op.get_bind().engine.url.database
    if not database or database == ":memory:":
        raise ValueError("a Library requires a database file")
    return (get_app_settings().library_dir or Path(database).parent / "library").expanduser().absolute()


def _staged_image(name: str) -> str:
    """The hidden name in the store's ``images/`` that the copy of the
    pasted image ``name`` is written to before it takes ``name``. Only this
    downgrade makes it, so a copy a crash or a quit cut short there is
    removed and written again."""
    return f".{name}.copy-back"


def _unlink_second_name(*, path: Path, of: Path) -> None:
    """Unlink ``path`` while it is a second name of the very file at ``of``:
    both have a second name and ``os.path.samestat`` holds, since a volume
    that reports one inode number for every file reads any two files as
    one."""
    try:
        held, found = os.lstat(of), os.lstat(path)
    except FileNotFoundError:
        return
    if held.st_nlink > 1 and found.st_nlink > 1 and os.path.samestat(held, found):
        os.unlink(path)


def _copy_back_image(*, source: Path, target: Path, name: str) -> bool:
    """Copy the pasted image ``name`` in ``source`` to ``name`` in
    ``target``, whole: to its hidden staged name first, private as the
    preceding build's paste makes an image (``_copy_exclusively``), then to
    ``name`` only while no entry has it (``_publish``), so a copy cut short
    by a crash or a quit never shows under the image's name. A regular file
    at ``name`` that holds the very same bytes (``_same_bytes``) counts as
    copied, such as the image a paste stored before the project's Save. A
    downgrade that a crash or a quit cut short between ``_publish``'s hard
    link and its unlink of the staged name leaves that name as the image's
    second name, which the preceding build's image route refuses, so a run
    again unlinks it (``_unlink_second_name``). Returns False, and copies
    nothing, for any other entry at ``name``, which stays as it is: a
    different image, or a part-written copy, as a crash inside an in-place
    copy leaves it on a volume with no hard link."""
    staged = target / _staged_image(name)
    if _there(target / name):
        _unlink_second_name(path=staged, of=target / name)
        return _same_bytes(aside=source / name, other=target / name)
    with suppress(FileNotFoundError):
        os.unlink(staged)
    _copy_exclusively(source=source / name, target=staged, mode=0o600)
    try:
        _publish(folder=target, aside=staged.name, name=name)
    except FileExistsError:
        return _same_bytes(aside=source / name, other=target / name)
    finally:
        with suppress(FileNotFoundError):
            os.unlink(staged)
    return True


def _copy_back_pasted_images() -> None:
    """Copy each image a paste stored in a project's own Library folder,
    each regular file in ``images/`` there under a name a paste gives an
    image (``_PASTED_IMAGE``), to ``images/`` in the project's folder in the
    store's Library folder (``_store_library``). The preceding build places
    every page of the project in the store's Library folder once the folder
    row is gone, and reads a page's images there. Each copy is published
    whole, private as that build's paste makes an image, and a regular file
    that already holds the very same bytes counts as copied
    (``_copy_back_image``). The images stay in the project's own folder
    too, and a file the person keeps in ``images/`` under any other name is
    never copied.

    An image the downgrade can't copy, as when the project's Library folder
    isn't there, is printed to stderr with where it goes, and the downgrade
    goes on: the image stays in the person's folder, and the preceding build
    shows its page's alt text until the image is copied there by hand. So is
    an image whose name the store's ``images/`` already gives another file,
    which stays as it is: the preceding build shows that file until the
    image is copied over it by hand.

    A store with no project's own Library folder has nothing to copy, so
    the downgrade never looks for its store's Library folder."""
    rows = op.get_bind().exec_driver_sql(
        "SELECT project_id, folder FROM factory_project_library_folders ORDER BY project_id"
    ).all()
    if not rows:
        return
    store = _store_library()
    unreached = []
    taken = []
    for project_id, folder in rows:
        source = Path(folder) / "images"
        target = store / str(UUID(hex=project_id)) / "images"
        try:
            if not _a_folder(Path(folder)):
                raise FileNotFoundError(errno.ENOENT, "The Library folder isn't there", folder)
            if not _a_folder(source):
                continue
            with os.scandir(source) as entries:
                names = sorted(
                    entry.name for entry in entries
                    if _PASTED_IMAGE.fullmatch(entry.name) and entry.is_file(follow_symlinks=False)
                )
            if names:
                target.mkdir(parents=True, exist_ok=True)
                if not _a_folder(target):
                    raise NotADirectoryError(errno.ENOTDIR, "The store's images folder is not a folder", str(target))
        except OSError as error:
            reason = errno.errorcode.get(error.errno or 0, type(error).__name__)
            unreached.append(f"  {source}/<each pasted image>\n    goes to {target} ({reason})")
            continue
        for name in names:
            try:
                if not _copy_back_image(source=source, target=target, name=name):
                    taken.append(f"  {source / name}\n    goes to {target / name}")
            except OSError as error:
                reason = errno.errorcode.get(error.errno or 0, type(error).__name__)
                unreached.append(f"  {source / name}\n    goes to {target / name} ({reason})")
    # Printed rather than logged: the alembic command line configures no logging.
    if unreached:
        print(
            "The downgrade could not copy these images a paste stored in a project's own Library folder to the "
            "store's Library folder, where the preceding build reads a page's images, so their pages show each "
            "image's alt text there until it is copied by hand:\n" + "\n".join(unreached),
            file=sys.stderr,
        )
    if taken:
        print(
            "The downgrade left these images a paste stored in a project's own Library folder where they are, "
            "since the store's Library folder already gives each one's name another file, such as a different "
            "image or a copy cut short, which stays as it is. Their pages show that file in the preceding build "
            "until the image is copied over it by hand:\n" + "\n".join(taken),
            file=sys.stderr,
        )


def _linked_images(*, body: bytes, depth: int) -> list[str]:
    """``cowork.factory.library._linked_images`` as this revision ships it,
    for a page ``depth`` folders deep in its Library folder: the name of each
    pasted image ``body`` links as the paste links it from there,
    ``images/<name>`` behind one ``../`` for each folder, that no path or
    name runs on into from before it."""
    link = b"../" * depth + b"images/"
    names = set()
    for found in re.finditer(_PASTED_IMAGE.pattern.encode(), body):
        start = found.start() - len(link)
        if start >= 0 and body[start:found.start()] == link and not re.fullmatch(rb"[\w./\\-]", body[start - 1:start]):
            names.add(found.group().decode())
    return sorted(names)


def _reach_kept_pages_images(*, kept: list[_KeptPage]) -> None:
    """Put each pasted image a kept page's head links where its link reads
    it from the page's new path in the store's Library folder,
    ``<kind>/<name>``, one folder deep, as the preceding build resolves a
    link against its page's folder. A page that sat one folder deep in the
    project's own folder links ``../images/<name>``, which reads the
    project's ``images/`` in the store, where ``_copy_back_pasted_images``
    put the image. A top-level page links ``images/<name>``, which from
    ``<kind>/`` reads ``<kind>/images/<name>``, so the image is copied there
    too from the project's ``images/`` in the store, whole and private
    (``_copy_back_image``). A page two or more folders deep links
    ``../../images/<name>`` or deeper, which from ``<kind>/`` reaches above
    the project's folder, so no copy can make it show.

    Such a page, and an image the downgrade can't copy or whose name there
    gives another file, which stays as it is, is printed to stderr, and the
    downgrade goes on: the page shows the image's alt text in the preceding
    build until its link or the image is fixed by hand."""
    store = _store_library()
    unreached = []
    too_deep = []
    for page in kept:
        depth = page.listed_path.count("/")
        names = _linked_images(body=page.head or b"", depth=depth)
        if not names or depth == 1:
            # From <kind>/, a link written one folder deep reads the project's images/ as it did.
            continue
        project = store / str(UUID(page.project_id))
        if depth > 1:
            too_deep.append(f"  {project / page.kept_path}\n    was {page.listed_path}, and links " + ", ".join(
                f"{'../' * depth}images/{name}" for name in names
            ))
            continue
        source, target = project / "images", project / page.kind / "images"
        for name in names:
            try:
                target.mkdir(parents=True, exist_ok=True)
                if not _a_folder(target):
                    raise NotADirectoryError(errno.ENOTDIR, "The kind folder's images folder is not a folder", str(target))
                if not _copy_back_image(source=source, target=target, name=name):
                    raise FileExistsError(errno.EEXIST, "Another file has the image's name", str(target / name))
            except OSError as error:
                reason = errno.errorcode.get(error.errno or 0, type(error).__name__)
                unreached.append(f"  {source / name}\n    goes to {target / name} ({reason})")
    # Printed rather than logged: the alembic command line configures no logging.
    if unreached:
        print(
            "The downgrade could not copy these images a page it kept links to where the page's link reads them in "
            "the store's Library folder, so the page shows each image's alt text in the preceding build until it is "
            "copied there by hand:\n" + "\n".join(unreached),
            file=sys.stderr,
        )
    if too_deep:
        print(
            "The downgrade kept these pages of a project's own Library folder as pages of the store's Library folder, "
            "one folder deep, where their links to pasted images, written for a page deeper in the folder, reach "
            "above the project's folder. Each shows the image's alt text in the preceding build until its link is "
            "changed to ../images/<name> by hand:\n" + "\n".join(too_deep),
            file=sys.stderr,
        )


def downgrade() -> None:
    _give_back_set_aside_files()
    _copy_back_pasted_images()
    _keep_found_pages()
    _keep_unpublished_listed_pages()
    # Delete each page listed from a project's own Library folder, with every
    # row that names it. The preceding build places a page's file only at
    # <kind>/<name> in the store's Library folder and raises on any other path
    # at start, and without the folder rows no folder holds these pages.
    # Migrations run with foreign keys off, so each table is cleared here rather
    # than by its cascade. The files stay in the user's folder. Each page left
    # has no pending write and no outside edit kept right on top of a version
    # from Cowork, so its file held each of its versions that a later one from
    # Cowork didn't replace: a page that may hold one no file held is kept
    # first, as a page of the store's Library folder
    # (_keep_unpublished_listed_pages), and a page Cowork made whose file the
    # Save found at its path is Cowork's again (_keep_found_pages). These
    # statements sit in downgrade() itself, since only a downgrade clears the
    # tray's send notes, which the send checks' sibling revision ef7e5a025404
    # fills on its upgrade (scripts/check_factory_lineage.py reads downgrade()
    # as a store going back).
    op.execute(
        "DELETE FROM library_tray_send_notes "
        f"WHERE send_id IN (SELECT send_id FROM library_tray_sends WHERE page_id IN ({_LISTED_PAGES})) "
        f"OR note_id IN (SELECT note_id FROM library_tray_notes WHERE page_id IN ({_LISTED_PAGES}))"
    )
    for table in ("library_tray_sends", "library_tray_notes", "library_source_requests"):
        op.execute(f"DELETE FROM {table} WHERE page_id IN ({_LISTED_PAGES})")
    # A blob that only these pages' versions name goes with them, as a delete removes it. Neither sha256 column
    # has an index, so each check reads its table once as a list rather than once for each blob, and both columns
    # are NOT NULL, so NOT IN keeps every blob another row names.
    op.execute(
        "DELETE FROM page_blobs "
        f"WHERE sha256 IN (SELECT sha256 FROM page_versions WHERE page_id IN ({_LISTED_PAGES})) "
        f"AND sha256 NOT IN (SELECT sha256 FROM page_versions WHERE page_id NOT IN ({_LISTED_PAGES})) "
        "AND sha256 NOT IN (SELECT sha256 FROM factory_memory_slot_versions)"
    )
    op.execute(f"DELETE FROM page_versions WHERE page_id IN ({_LISTED_PAGES})")
    op.execute("DELETE FROM library_pages WHERE file_origin = 'folder'")
    _republish_pages_in_own_folders()
    op.drop_table("library_unlisted_files")
    op.drop_column("library_pages", "set_aside_path")
    op.drop_column("library_pages", "set_aside_root")
    op.drop_index("ux_library_pages_project_path_key", table_name="library_pages")
    op.drop_column("library_pages", "path_key")
    op.drop_column("library_pages", "file_origin")
    op.drop_table("factory_project_library_folders")
