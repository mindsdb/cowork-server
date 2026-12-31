"""A folder source's own folder: the Git folder on this computer that a team skill source was cloned from.

The Skills page reads the folder's state (``TeamSkillFolders.status``) and reads and edits a team skill's files in it
(``read`` and ``write``). Agents never read the folder: they run each source's clone at its applied revision
(``SkillLibraryService``, ``skill_layers``), so an edit reaches them only once someone commits it on the source's
branch and the Skills Library refreshes and applies the source.

Cowork never runs a Git command that writes in the folder. Its reads pass ``GIT_OPTIONAL_LOCKS=0``, so ``git status``
leaves the folder's index as it was, and they drop the variables that would point Git at another repository
(``REPOSITORY_VARIABLES``). A read and a write list the skill folder through the one folder they opened without following
links, and a write replaces one file that listing names, below that same opened folder, only while the file still
holds the bytes the edit started from. A write the folder refuses (no permission, a read-only volume, no room) answers
``skill_file_unwritable``. A walk or a file read that fails for another reason than nothing being there (no
permission, an I/O error) answers ``skill_folder_unreadable``, and a Git read of the folder's status that fails answers
``skill_folder_git_unreadable``.
"""

from __future__ import annotations

import hashlib
import os
import stat
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from cowork.coding.git_transport import is_local_git_source
from cowork.coding.guidance_items import discover_guidance_items
from cowork.coding.skill_folder_contract import SkillFolderRefusal, SkillFolderRefused
from cowork.coding.skill_library import (
    MAX_DOCUMENT_BYTES,
    NOTHING_THERE_ERRNOS,
    OBJECT_ID,
    ReadableFile,
    SkillLibraryService,
    document_text,
    readable_files_in,
)
from cowork.coding.skill_models import (
    SkillSourceFolderStatus,
    TeamSkillFolderDocument,
    TeamSkillFolderFile,
    TeamSkillFolderWrite,
    TeamSkillSource,
)
from cowork.coding.workspace import GitResult, WorkspaceError
from cowork.common.paths import (
    O_NOFOLLOW, O_NONBLOCK, PinnedDir, dir_atomic_write, dir_lstat, dir_open, dir_stat, open_pinned_child, read_bounded,
)
from cowork.factory.lineage import CheckoutUnreadable, checkout_head
from cowork.factory.watched_files import named_folder
from cowork.factory.work_item_branch import REPOSITORY_VARIABLES

#: The most uncommitted paths a folder's status names; ``uncommitted_count`` counts them all.
UNCOMMITTED_MAX = 50
#: Git's reads in the folder take no optional lock, so ``git status`` never rewrites the folder's index.
_READ_ENVIRONMENT = {"GIT_OPTIONAL_LOCKS": "0"}


@dataclass(frozen=True)
class _SkillFolder:
    """A team skill's folder in its source's own folder."""

    source: TeamSkillSource
    item_id: str
    #: The source's folder, the repository's top level.
    tree: Path
    #: The skill folder's parts below ``tree``; empty for a skill at the repository's top level.
    parts: tuple[str, ...]
    #: The item's own file in the skill folder, normally ``SKILL.md``.
    document: str


class TeamSkillFolders:
    """The folder of each folder source in ``library``, read and edited for the Skills page."""

    def __init__(self, library: SkillLibraryService) -> None:
        self.library = library
        self.git = library.git

    def status(self, source_id: str) -> SkillSourceFolderStatus:
        """The folder's checked-out branch, its uncommitted changes under the source's team skill folders, and
        whether the source's branch there names a commit the source hasn't applied."""
        source = self._folder_source(source_id, missing=SkillFolderRefusal.SOURCE_NOT_FOUND)
        tree = self._checked_tree(source)
        branch = self._branch(tree)
        folders = sorted({
            PurePosixPath(spec.path).parent.as_posix()
            for spec in discover_guidance_items(self._clone(source))
            if spec.kind == "skill"
        })
        uncommitted = self._uncommitted(tree, folders)
        return SkillSourceFolderStatus(
            source_id=source.id,
            branch=branch,
            on_source_branch=branch == source.branch,
            uncommitted=uncommitted[:UNCOMMITTED_MAX],
            uncommitted_count=len(uncommitted),
            unapplied_commit=self._unapplied_commit(tree, source),
        )

    def read(self, item_id: str, *, path: str | None = None) -> TeamSkillFolderDocument:
        """One file of a team skill, read from the working tree of its source's folder, with every editable file
        of the skill folder. ``path`` is relative to the skill folder and defaults to the skill's own file. The
        listing and the file come from the one folder the read opened (``_pinned_listing``)."""
        folder = self._skill_folder(item_id)
        selected = path or folder.document
        with self._pinned_listing(folder) as (directory, listed):
            if selected not in {file.path for file in listed}:
                raise SkillFolderRefused(SkillFolderRefusal.FILE_NOT_LISTED)
            body = _read_listed_file(directory, PurePosixPath(selected).parts)
        if body is None:
            # The file went, or a link or something other than a file took its name, since the listing.
            raise SkillFolderRefused(SkillFolderRefusal.FILE_NOT_LISTED)
        return _document(folder, files=listed, selected=selected, content=self._text(body), data=body)

    def write(self, request: TeamSkillFolderWrite) -> TeamSkillFolderDocument:
        """Replace one listed file of a team skill in its source's folder with ``request.content``'s UTF-8 bytes,
        while the file still holds the bytes ``request.base_sha256`` names. The file keeps its permission bits and
        extended attributes. Nothing is staged or committed. The answer is built from the bytes written, never from a
        second read of the file, which someone may have changed again since."""
        folder = self._skill_folder(request.item_id)
        data = self._content(request.content)
        with self._pinned_listing(folder) as (directory, listed):
            if request.path not in {file.path for file in listed}:
                raise SkillFolderRefused(SkillFolderRefusal.FILE_NOT_LISTED)
            # Split only a listed path, which has a file name: ``.`` has no parts at all.
            *below, name = PurePosixPath(request.path).parts
            with _opened_below(directory, below) as parent:
                try:
                    dir_atomic_write(
                        parent, name, content=data, mode=_file_mode(parent, name), keep_attributes=True,
                        may_replace=lambda folder_dir, entry: _holds_digest(
                            folder_dir, entry, expected=request.base_sha256,
                        ),
                    )
                except FileExistsError as error:
                    raise SkillFolderRefused(SkillFolderRefusal.FILE_CHANGED) from error
                except OSError as error:
                    raise SkillFolderRefused(SkillFolderRefusal.FILE_UNWRITABLE) from error
        written = ReadableFile(path=request.path, size=len(data), sha256=hashlib.sha256(data).hexdigest())
        files = [written if file.path == request.path else file for file in listed]
        return _document(folder, files=files, selected=request.path, content=request.content, data=data)

    def _folder_source(self, source_id: str, *, missing: SkillFolderRefusal) -> TeamSkillSource:
        # A source's id is one bare name (a UUID), so ``basename`` changes none, and an id it would change names no
        # source, which refuses as ``missing`` as below. It is here because Snyk counts a returned path leaf as a
        # sanitizer, and then treats the source that id selects, and the clone ``discover_guidance_items`` walks, as
        # clean.
        key = os.path.basename(source_id)
        if key != source_id:
            raise SkillFolderRefused(missing)
        try:
            source = self.library.store.get(key)
        except KeyError as error:
            raise SkillFolderRefused(missing) from error
        if not is_local_git_source(source.repository):
            raise SkillFolderRefused(SkillFolderRefusal.SOURCE_NOT_FOLDER)
        return source

    def _skill_folder(self, item_id: str) -> _SkillFolder:
        # A personal item's prefix names no source, so it refuses as an unknown item.
        prefix, _, item_path = item_id.partition(":")
        source = self._folder_source(prefix, missing=SkillFolderRefusal.ITEM_NOT_FOUND)
        specs = discover_guidance_items(self._clone(source))
        if not any(spec.path == item_path and spec.kind == "skill" for spec in specs):
            raise SkillFolderRefused(SkillFolderRefusal.ITEM_NOT_FOUND)
        tree = self._checked_tree(source)
        document = PurePosixPath(item_path)
        return _SkillFolder(
            source=source, item_id=item_id, tree=tree, parts=document.parent.parts, document=document.name,
        )

    def _clone(self, source: TeamSkillSource) -> Path:
        """The source's clone in Cowork's store, where its team skills are found. A clone that is gone refuses as an
        unavailable source, which the person fixes by reconnecting the source in Project settings. A source someone
        removed since ``_folder_source`` read it refuses as no such source."""
        try:
            _, cache = self.library.cache_for(source.id)
        except KeyError as error:
            raise SkillFolderRefused(SkillFolderRefusal.SOURCE_NOT_FOUND) from error
        except WorkspaceError as error:
            raise SkillFolderRefused(SkillFolderRefusal.SOURCE_UNAVAILABLE) from error
        return cache

    def _checked_tree(self, source: TeamSkillSource) -> Path:
        """The source's folder, once it is a Git working tree whose history holds the source's applied revision.
        A folder swapped for another repository holds no such commit."""
        tree = Path(source.repository.strip())
        # Only the folder's own ``.git`` counts, so Git never answers for a repository above the folder. The
        # revision comes from the catalog file, so one that isn't an object id never reaches Git.
        if not os.path.lexists(tree / ".git") or not OBJECT_ID.fullmatch(source.applied_revision):
            raise SkillFolderRefused(SkillFolderRefusal.FOLDER_UNAVAILABLE)
        # A Git that answers is the folder's answer; one it couldn't start or finish refuses as an unreadable read.
        if self._git_read(tree, "cat-file", "-e", f"{source.applied_revision}^{{commit}}").returncode != 0:
            raise SkillFolderRefused(SkillFolderRefusal.FOLDER_UNAVAILABLE)
        return tree

    def _branch(self, tree: Path) -> str | None:
        """The branch ``tree`` has checked out, read from its git files (``checkout_head``), or from Git where they
        name none, as in a repository that keeps its refs in the reftable format. None when HEAD is detached."""
        try:
            head = checkout_head(folder=tree)
            ref = head.ref if head is not None else None
        except CheckoutUnreadable:
            named = self._git_read(tree, "symbolic-ref", "--quiet", "HEAD")
            # Git answers 1 for a detached HEAD; any other failure is a read it couldn't make.
            if named.returncode not in (0, 1):
                raise _git_unreadable(result=named, fallback="Git could not read the folder's branch")
            ref = named.stdout.strip() if named.returncode == 0 else None
        return ref.removeprefix("refs/heads/") if ref else None

    def _uncommitted(self, tree: Path, folders: list[str]) -> list[str]:
        """The paths under ``folders`` with staged, unstaged or untracked changes, sorted. Renames count as the
        path removed and the path added."""
        if not folders:
            return []
        listed = self._git_read(
            tree, "status", "--porcelain=v1", "-z", "--untracked-files=all", "--no-renames", "--",
            *(f":(literal){folder}" for folder in folders),
        )
        if listed.returncode != 0:
            raise _git_unreadable(result=listed, fallback="Git could not read the folder's status")
        # Each entry is two status letters, a space, and the path.
        return sorted({entry[3:] for entry in listed.stdout.split("\0") if entry})

    def _unapplied_commit(self, tree: Path, source: TeamSkillSource) -> bool:
        """Whether the source's branch in ``tree`` names another commit than the source's applied revision. A
        branch the folder doesn't hold names no commit to apply. A read Git couldn't make raises, so it never reads
        as no update."""
        named = self._git_read(tree, "rev-parse", "--verify", "--quiet", f"refs/heads/{source.branch}^{{commit}}")
        # Git answers 1 for a branch the folder doesn't hold; any other failure is a read it couldn't make.
        if named.returncode not in (0, 1):
            raise _git_unreadable(result=named, fallback="Git could not read the source's branch in the folder")
        return named.returncode == 0 and named.stdout.strip() != source.applied_revision

    @contextmanager
    def _pinned_listing(self, folder: _SkillFolder) -> Iterator[tuple[PinnedDir, list[ReadableFile]]]:
        """The skill folder, opened without following a link, and its editable files, listed through that opened
        folder (``readable_files_in``). Once the walk ends, the folder's path must still name the folder it opened,
        the same device and inode, so a folder swapped during the walk refuses as a changed file. A walk that fails
        for another reason than nothing being there refuses as an unreadable folder (``_read_failure``)."""
        with self._directory(folder) as directory:
            try:
                listed = readable_files_in(directory, strict=True)
                opened = dir_stat(directory, ".")
                with self._directory(folder) as again:
                    named = dir_stat(again, ".")
            except SkillFolderRefused as error:
                # Only the second open refuses: nothing, or a link, at the folder's path now is a swapped folder.
                if error.refusal is not SkillFolderRefusal.FILE_NOT_LISTED:
                    raise
                raise SkillFolderRefused(SkillFolderRefusal.FILE_CHANGED) from error
            except OSError as error:
                raise _read_failure(error, nothing_there=SkillFolderRefusal.FILE_CHANGED) from error
            if (opened.st_dev, opened.st_ino) != (named.st_dev, named.st_ino):
                raise SkillFolderRefused(SkillFolderRefusal.FILE_CHANGED)
            yield directory, listed

    @contextmanager
    def _directory(self, folder: _SkillFolder) -> Iterator[PinnedDir]:
        """The skill folder, opened without following a link at any level below the source's folder. A link or
        nothing at one of those levels refuses as a file the read doesn't list, and so does a folder on the way whose
        name ``named_folder`` refuses, such as one with a backslash on macOS or Linux. Any other failed open refuses
        as an unreadable folder."""
        with ExitStack() as stack:
            try:
                directory = stack.enter_context(named_folder(base=folder.tree, parts=folder.parts))
            except ValueError as error:
                raise SkillFolderRefused(SkillFolderRefusal.FILE_NOT_LISTED) from error
            except OSError as error:
                raise _read_failure(error, nothing_there=SkillFolderRefusal.FILE_NOT_LISTED) from error
            yield directory

    def _git(self, tree: Path, *args: str) -> GitResult:
        return self.git.run(tree, *args, check=False, environment=dict(_READ_ENVIRONMENT), unset=REPOSITORY_VARIABLES)

    def _git_read(self, tree: Path, *args: str) -> GitResult:
        """One of the folder status's Git reads. A read Git couldn't start or finish, as when the folder went or Git
        timed out, refuses as ``skill_folder_git_unreadable``, as a read Git answered with a failure does."""
        try:
            return self._git(tree, *args)
        except WorkspaceError as error:
            raise SkillFolderRefused(SkillFolderRefusal.FOLDER_GIT_UNREADABLE, str(error)) from error

    @staticmethod
    def _text(data: bytes) -> str:
        try:
            return document_text(data)
        except WorkspaceError as error:
            raise SkillFolderRefused(SkillFolderRefusal.FILE_INVALID, str(error)) from error

    @classmethod
    def _content(cls, content: str) -> bytes:
        try:
            data = content.encode("utf-8")
        except UnicodeError as error:
            raise SkillFolderRefused(SkillFolderRefusal.FILE_INVALID, "That skill file is not UTF-8 text") from error
        cls._text(data)
        return data


def _document(
    folder: _SkillFolder, *, files: list[ReadableFile], selected: str, content: str, data: bytes,
) -> TeamSkillFolderDocument:
    """The answer for ``selected``, whose bytes are ``data`` and whose text is ``content``, among ``files``."""
    return TeamSkillFolderDocument(
        item_id=folder.item_id,
        source_id=folder.source.id,
        skill_path=PurePosixPath(*folder.parts).as_posix() if folder.parts else ".",
        files=[TeamSkillFolderFile(path=file.path, size=file.size, sha256=file.sha256) for file in files],
        selected_path=selected,
        content=content,
        sha256=hashlib.sha256(data).hexdigest(),
    )


@contextmanager
def _opened_below(directory: PinnedDir, parts: list[str] | tuple[str, ...]) -> Iterator[PinnedDir]:
    """The folder ``parts`` below the opened ``directory``, each level opened without following a link. A level
    that went, or turned into a link or a file, since the listing refuses as a changed file, and any other failed
    open as an unreadable folder."""
    with ExitStack() as stack:
        current = directory
        for name in parts:
            try:
                current = open_pinned_child(current, name)
            except OSError as error:
                raise _read_failure(error, nothing_there=SkillFolderRefusal.FILE_CHANGED) from error
            stack.callback(current.close)
        yield current


def _read_listed_file(directory: PinnedDir, parts: tuple[str, ...]) -> bytes | None:
    """The bytes of the regular file at ``parts`` below the opened ``directory``, through no link, up to
    ``MAX_DOCUMENT_BYTES``; None when nothing, a link, anything but a regular file or a file past the cap is
    there. Any other failed open or read refuses as an unreadable folder."""
    *below, name = parts
    try:
        with _opened_below(directory, below) as parent:
            fd = dir_open(parent, name, os.O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
    except SkillFolderRefused as error:
        if error.refusal is not SkillFolderRefusal.FILE_CHANGED:
            raise
        return None
    except OSError as error:
        if error.errno in NOTHING_THERE_ERRNOS:
            return None
        raise SkillFolderRefused(SkillFolderRefusal.FOLDER_UNREADABLE) from error
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_DOCUMENT_BYTES:
            return None
        return b"".join(read_bounded(fd, info.st_size))
    except OSError as error:
        raise SkillFolderRefused(SkillFolderRefusal.FOLDER_UNREADABLE) from error
    finally:
        os.close(fd)


def _git_unreadable(*, result: GitResult, fallback: str) -> SkillFolderRefused:
    """The refusal of a folder status's Git read that failed, with what Git printed, or ``fallback`` when it printed
    nothing."""
    return SkillFolderRefused(SkillFolderRefusal.FOLDER_GIT_UNREADABLE, (result.stderr or fallback).strip()[:4_000])


def _read_failure(error: OSError, *, nothing_there: SkillFolderRefusal) -> SkillFolderRefused:
    """The refusal of a folder walk or a file read that failed with ``error``: ``nothing_there`` when nothing, a file
    or a refused link is at the path (``NOTHING_THERE_ERRNOS``), and ``skill_folder_unreadable`` for any other failure,
    such as no permission or an I/O error."""
    return SkillFolderRefused(
        nothing_there if error.errno in NOTHING_THERE_ERRNOS else SkillFolderRefusal.FOLDER_UNREADABLE,
    )


def _file_mode(directory: PinnedDir, name: str) -> int | None:
    """The permission bits of the entry at ``name``, which the written file keeps; None when nothing is there, which
    the write's own check then refuses."""
    try:
        return stat.S_IMODE(dir_lstat(directory, name).st_mode)
    except FileNotFoundError:
        return None


def _holds_digest(directory: PinnedDir, name: str, *, expected: str) -> bool:
    """Whether ``name`` in ``directory`` is a regular file, opened without following a link, whose bytes hash to
    ``expected``. Nothing there, a link and a file past the byte cap answer False; any other failed read raises."""
    try:
        fd = dir_open(directory, name, os.O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
    except OSError as error:
        if error.errno in NOTHING_THERE_ERRNOS:
            return False
        raise
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_DOCUMENT_BYTES:
            return False
        return hashlib.sha256(b"".join(read_bounded(fd, info.st_size))).hexdigest() == expected
    finally:
        os.close(fd)
