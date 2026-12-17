"""A folder source's own folder: the Git folder on this computer that a team skill source was cloned from.

The Skills page reads the folder's state (``TeamSkillFolders.status``) and reads and edits a team skill's files in it
(``read`` and ``write``). Agents never read the folder: they run each source's clone at its applied revision
(``SkillLibraryService``, ``skill_layers``), so an edit reaches them only once someone commits it on the source's
branch and the Skills Library refreshes and applies the source.

Cowork never runs a Git command that writes in the folder. Its reads pass ``GIT_OPTIONAL_LOCKS=0``, so ``git status``
leaves the folder's index as it was, and they drop the variables that would point Git at another repository
(``REPOSITORY_VARIABLES``). A write replaces one file the read lists, through folders opened without following links,
and only while the file still holds the bytes the edit started from.
"""

from __future__ import annotations

import errno
import hashlib
import os
import stat
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from cowork.coding.git_transport import is_local_git_source
from cowork.coding.guidance_items import discover_guidance_items
from cowork.coding.skill_folder_contract import SkillFolderRefusal, SkillFolderRefused
from cowork.coding.skill_library import (
    MAX_DOCUMENT_BYTES,
    OBJECT_ID,
    ReadableFile,
    SkillLibraryService,
    document_text,
    readable_files,
)
from cowork.coding.skill_models import (
    SkillSourceFolderStatus,
    TeamSkillFolderDocument,
    TeamSkillFolderFile,
    TeamSkillFolderWrite,
    TeamSkillSource,
)
from cowork.coding.workspace import WorkspaceError
from cowork.common.paths import O_NOFOLLOW, O_NONBLOCK, PinnedDir, dir_atomic_write, dir_lstat, dir_open, read_bounded
from cowork.factory.lineage import CheckoutUnreadable, checkout_head
from cowork.factory.watched_files import named_folder, read_named_file
from cowork.factory.work_item_branch import REPOSITORY_VARIABLES

if TYPE_CHECKING:
    import subprocess

#: The most uncommitted paths a folder's status names; ``uncommitted_count`` counts them all.
UNCOMMITTED_MAX = 50
#: Git's reads in the folder take no optional lock, so ``git status`` never rewrites the folder's index.
_READ_ENVIRONMENT = {"GIT_OPTIONAL_LOCKS": "0"}
#: An open that finds nothing there: no entry, a path through a file, or a link it refused.
_NOTHING_THERE = frozenset({errno.ENOENT, errno.ENOTDIR, errno.ELOOP})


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
        _, cache = self.library.cache_for(source.id)
        folders = sorted({
            PurePosixPath(spec.path).parent.as_posix() for spec in discover_guidance_items(cache) if spec.kind == "skill"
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
        of the skill folder. ``path`` is relative to the skill folder and defaults to the skill's own file."""
        folder = self._skill_folder(item_id)
        listed = self._listed(folder)
        selected = path or folder.document
        if selected not in {file.path for file in listed}:
            raise SkillFolderRefused(SkillFolderRefusal.FILE_NOT_LISTED)
        body = read_named_file(
            base=folder.tree, parts=(*folder.parts, *PurePosixPath(selected).parts), limit=MAX_DOCUMENT_BYTES,
        )
        if not isinstance(body, bytes):
            # The file went, or a link or something other than a file took its name, since the listing.
            raise SkillFolderRefused(SkillFolderRefusal.FILE_NOT_LISTED)
        return TeamSkillFolderDocument(
            item_id=folder.item_id,
            source_id=folder.source.id,
            skill_path=PurePosixPath(*folder.parts).as_posix() if folder.parts else ".",
            files=[TeamSkillFolderFile(path=file.path, size=file.size, sha256=file.sha256) for file in listed],
            selected_path=selected,
            content=self._text(body),
            sha256=hashlib.sha256(body).hexdigest(),
        )

    def write(self, request: TeamSkillFolderWrite) -> TeamSkillFolderDocument:
        """Replace one listed file of a team skill in its source's folder with ``request.content``'s UTF-8 bytes,
        while the file still holds the bytes ``request.base_sha256`` names. The file keeps its permission bits and
        extended attributes. Nothing is staged or committed."""
        folder = self._skill_folder(request.item_id)
        if request.path not in {file.path for file in self._listed(folder)}:
            raise SkillFolderRefused(SkillFolderRefusal.FILE_NOT_LISTED)
        data = self._content(request.content)
        *below, name = PurePosixPath(request.path).parts
        with self._directory(folder, *below) as directory:
            try:
                dir_atomic_write(
                    directory, name, content=data, mode=_file_mode(directory, name), keep_attributes=True,
                    may_replace=lambda folder_dir, entry: _holds_digest(folder_dir, entry, expected=request.base_sha256),
                )
            except FileExistsError as error:
                raise SkillFolderRefused(SkillFolderRefusal.FILE_CHANGED) from error
        return self.read(request.item_id, path=request.path)

    def _folder_source(self, source_id: str, *, missing: SkillFolderRefusal) -> TeamSkillSource:
        try:
            source = self.library.store.get(source_id)
        except KeyError as error:
            raise SkillFolderRefused(missing) from error
        if not is_local_git_source(source.repository):
            raise SkillFolderRefused(SkillFolderRefusal.SOURCE_NOT_FOLDER)
        return source

    def _skill_folder(self, item_id: str) -> _SkillFolder:
        # A personal item's prefix names no source, so it refuses as an unknown item.
        prefix, _, item_path = item_id.partition(":")
        source = self._folder_source(prefix, missing=SkillFolderRefusal.ITEM_NOT_FOUND)
        _, cache = self.library.cache_for(source.id)
        if not any(spec.path == item_path and spec.kind == "skill" for spec in discover_guidance_items(cache)):
            raise SkillFolderRefused(SkillFolderRefusal.ITEM_NOT_FOUND)
        tree = self._checked_tree(source)
        document = PurePosixPath(item_path)
        return _SkillFolder(
            source=source, item_id=item_id, tree=tree, parts=document.parent.parts, document=document.name,
        )

    def _checked_tree(self, source: TeamSkillSource) -> Path:
        """The source's folder, once it is a Git working tree whose history holds the source's applied revision.
        A folder swapped for another repository holds no such commit."""
        tree = Path(source.repository.strip())
        # Only the folder's own ``.git`` counts, so Git never answers for a repository above the folder. The
        # revision comes from the catalog file, so one that isn't an object id never reaches Git.
        if not os.path.lexists(tree / ".git") or not OBJECT_ID.fullmatch(source.applied_revision):
            raise SkillFolderRefused(SkillFolderRefusal.FOLDER_UNAVAILABLE)
        if self._git(tree, "cat-file", "-e", f"{source.applied_revision}^{{commit}}").returncode != 0:
            raise SkillFolderRefused(SkillFolderRefusal.FOLDER_UNAVAILABLE)
        return tree

    def _branch(self, tree: Path) -> str | None:
        """The branch ``tree`` has checked out, read from its git files (``checkout_head``), or from Git where they
        name none, as in a repository that keeps its refs in the reftable format. None when HEAD is detached."""
        try:
            head = checkout_head(folder=tree)
            ref = head.ref if head is not None else None
        except CheckoutUnreadable:
            named = self._git(tree, "symbolic-ref", "--quiet", "HEAD")
            # Git answers 1 for a detached HEAD; any other failure is a read it couldn't make.
            if named.returncode not in (0, 1):
                raise WorkspaceError(_git_failure(result=named, fallback="Git could not read the folder's branch"))
            ref = named.stdout.strip() if named.returncode == 0 else None
        return ref.removeprefix("refs/heads/") if ref else None

    def _uncommitted(self, tree: Path, folders: list[str]) -> list[str]:
        """The paths under ``folders`` with staged, unstaged or untracked changes, sorted. Renames count as the
        path removed and the path added."""
        if not folders:
            return []
        listed = self._git(
            tree, "status", "--porcelain=v1", "-z", "--untracked-files=all", "--no-renames", "--",
            *(f":(literal){folder}" for folder in folders),
        )
        if listed.returncode != 0:
            raise WorkspaceError(_git_failure(result=listed, fallback="Git could not read the folder's status"))
        # Each entry is two status letters, a space, and the path.
        return sorted({entry[3:] for entry in listed.stdout.split("\0") if entry})

    def _unapplied_commit(self, tree: Path, source: TeamSkillSource) -> bool:
        """Whether the source's branch in ``tree`` names another commit than the source's applied revision. A
        branch the folder doesn't hold names no commit to apply. A read Git couldn't make raises, so it never reads
        as no update."""
        named = self._git(tree, "rev-parse", "--verify", "--quiet", f"refs/heads/{source.branch}^{{commit}}")
        # Git answers 1 for a branch the folder doesn't hold; any other failure is a read it couldn't make.
        if named.returncode not in (0, 1):
            raise WorkspaceError(
                _git_failure(result=named, fallback="Git could not read the source's branch in the folder"),
            )
        return named.returncode == 0 and named.stdout.strip() != source.applied_revision

    def _listed(self, folder: _SkillFolder) -> list[ReadableFile]:
        with self._directory(folder) as directory:
            return readable_files(directory.path)

    @contextmanager
    def _directory(self, folder: _SkillFolder, *below: str) -> Iterator[PinnedDir]:
        """The skill folder, or a folder ``below`` it, opened without following a link at any level below the
        source's folder. A link or nothing at one of those levels refuses as a file the read doesn't list."""
        with ExitStack() as stack:
            try:
                directory = stack.enter_context(named_folder(base=folder.tree, parts=(*folder.parts, *below)))
            except OSError as error:
                if error.errno not in _NOTHING_THERE:
                    raise
                raise SkillFolderRefused(SkillFolderRefusal.FILE_NOT_LISTED) from error
            yield directory

    def _git(self, tree: Path, *args: str) -> subprocess.CompletedProcess[str]:
        return self.git.run(tree, *args, check=False, environment=dict(_READ_ENVIRONMENT), unset=REPOSITORY_VARIABLES)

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


def _git_failure(*, result: subprocess.CompletedProcess[str], fallback: str) -> str:
    """What a failed Git read printed, or ``fallback`` when it printed nothing."""
    return (result.stderr or fallback).strip()[:4_000]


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
        if error.errno in _NOTHING_THERE:
            return False
        raise
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_DOCUMENT_BYTES:
            return False
        return hashlib.sha256(b"".join(read_bounded(fd, info.st_size))).hexdigest() == expected
    finally:
        os.close(fd)
