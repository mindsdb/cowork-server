"""Materialize an adopted preview from one validated directory tree.

The preview server and backend launcher consume paths, sometimes long after
mount returns. Give them a private directory; never hand those consumers a
path below the mutable adopted root.
"""
from __future__ import annotations

import hashlib
import os
import stat
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

from anton.core.artifacts.internal_files import (
    BACKEND_LOG_FILENAME, BACKEND_RECORD_FILENAME, BACKEND_RECORD_TMP_FILENAME, REVISIONS_DIRNAME,
)

from cowork.common.paths import (
    O_NOFOLLOW, O_NONBLOCK, PinnedDir, dir_lstat, dir_open, dir_scandir,
    open_pinned_child, read_bounded,
)
from cowork.services.artifact_identity import opened_artifact_folder
from cowork.services.artifacts import ProjectArtifacts


def _directory_stat(directory: PinnedDir) -> os.stat_result:
    return os.fstat(directory.fd) if directory.fd is not None else directory.path.lstat()


def _plain(info: os.stat_result) -> bool:
    return not getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT


@contextmanager
def _hold_directory(path: Path):
    """On Windows pin the name and refuse reparse changes during a path-based read."""
    if os.name != "nt":
        yield
        return
    import _winapi

    # FILE_READ_ATTRIBUTES, FILE_SHARE_READ, OPEN_EXISTING, and open the
    # directory itself, including when its name designates a reparse point.
    handle = _winapi.CreateFile(str(path), 0x80, 1, 0, 3, 0x02200000, 0)
    try:
        info = path.lstat()
        if not stat.S_ISDIR(info.st_mode) or not _plain(info):
            raise NotADirectoryError(path)
        yield
    finally:
        _winapi.CloseHandle(handle)


@contextmanager
def _open_folder(source: ProjectArtifacts, slug: str):
    with ExitStack() as leases:
        if os.name == "nt":
            path = source.base / slug
            for directory in (*reversed(path.parents), path):
                if directory != Path(path.anchor):
                    leases.enter_context(_hold_directory(directory))
        with opened_artifact_folder(source, slug) as folder:
            yield folder


@dataclass(frozen=True)
class AdoptedPreview:
    source: ProjectArtifacts
    slug: str
    entry: Path
    directory: os.stat_result
    primary: os.stat_result

    @classmethod
    def find(cls, source: ProjectArtifacts, path: Path) -> AdoptedPreview | None:
        parts = path.relative_to(source.base).parts
        if len(parts) < 2 or ".." in parts:
            return None
        with _open_folder(source, parts[0]) as folder:
            directory = _directory_stat(folder)
            if not _plain(directory) or path.resolve(strict=True) != path:
                return None
            primary = path.lstat()
            if not (_plain(primary) and stat.S_ISREG(primary.st_mode) and primary.st_nlink == 1):
                return None
            return cls(source, parts[0], Path(*parts[1:]), directory, primary)

    def same_directory(self, other: AdoptedPreview) -> bool:
        return (self.source == other.source and self.slug == other.slug
                and os.path.samestat(self.directory, other.directory))

    def current(self) -> bool:
        try:
            with _open_folder(self.source, self.slug) as folder:
                return os.path.samestat(self.directory, _directory_stat(folder))
        except (ValueError, OSError):
            return False

    def snapshot(self, destination: Path) -> dict[Path, bytes | None]:
        with _open_folder(self.source, self.slug) as folder:
            if not os.path.samestat(self.directory, _directory_stat(folder)):
                raise FileNotFoundError("Preview directory changed")
            budget = _CopyBudget()
            _copy(folder, destination, Path(), self.entry, self.primary, budget)
            if not budget.found_primary or not self.current():
                raise FileNotFoundError("Preview file changed")
            return budget.files


@dataclass
class _CopyBudget:
    # Bound the temporary storage and traversal of a single desktop preview.
    remaining_bytes: int = 256 * 1024 * 1024
    remaining_entries: int = 20_000
    found_primary: bool = False
    files: dict[Path, bytes | None] = field(default_factory=dict)


def _copy(
    folder: PinnedDir, dest: Path, relative: Path, entry: Path,
    primary: os.stat_result, budget: _CopyBudget,
) -> None:
    if len(relative.parts) > 64:
        raise ValueError("Preview folder is too deeply nested")
    dest.mkdir()
    with dir_scandir(folder) as children:
        for child in children:
            budget.remaining_entries -= 1
            if budget.remaining_entries < 0:
                raise ValueError("Preview has too many files")
            name = child.name
            if name in {BACKEND_RECORD_FILENAME, BACKEND_RECORD_TMP_FILENAME, BACKEND_LOG_FILENAME, REVISIONS_DIRNAME}:
                continue
            info = dir_lstat(folder, name)
            if not _plain(info):
                continue
            child_path = relative / name
            if stat.S_ISDIR(info.st_mode):
                with _hold_directory(folder.path / name), closing(open_pinned_child(folder, name)) as nested:
                    if not os.path.samestat(info, _directory_stat(nested)):
                        raise FileNotFoundError("Preview directory changed")
                    budget.files[child_path] = None
                    _copy(nested, dest / name, child_path, entry, primary, budget)
                continue
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                continue
            fd = dir_open(folder, name, os.O_RDONLY | O_NONBLOCK | O_NOFOLLOW)
            with os.fdopen(fd, "rb") as stream:
                opened = os.fstat(fd)
                if not os.path.samestat(info, opened) or opened.st_nlink != 1:
                    raise FileNotFoundError("Preview file changed")
                if child_path == entry:
                    budget.found_primary = os.path.samestat(primary, opened)
                budget.remaining_bytes -= opened.st_size
                if budget.remaining_bytes < 0:
                    raise ValueError("Preview exceeds the temporary storage limit")
                digest = hashlib.sha256()
                with (dest / name).open("xb") as output:
                    for chunk in read_bounded(stream.fileno(), opened.st_size):
                        output.write(chunk)
                        digest.update(chunk)
                if opened.st_mode & stat.S_IXUSR:
                    (dest / name).chmod(0o700)
                budget.files[child_path] = digest.digest()


@dataclass
class PreviewSnapshot:
    selection: AdoptedPreview
    temporary: TemporaryDirectory
    files: dict[Path, bytes | None] = field(default_factory=dict, repr=False)

    def matches(self, other: PreviewSnapshot) -> bool:
        return self.selection.same_directory(other.selection) and self.files == other.files

    @property
    def root(self) -> Path:
        return Path(self.temporary.name).resolve() / self.selection.slug

    @classmethod
    def create(cls, selection: AdoptedPreview) -> PreviewSnapshot:
        from anton.core.artifacts import backend_launcher

        factory = getattr(backend_launcher, "BackendPreviewDirectory", TemporaryDirectory)
        result = cls(selection, factory())
        try:
            result.files = selection.snapshot(result.root)
        except BaseException:
            result.temporary.cleanup()
            raise
        return result
