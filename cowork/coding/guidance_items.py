from __future__ import annotations

import os
import re
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import TextIO

from anton.core.tools.skill_format import parse_skill_text

from cowork.coding.skill_models import SOURCE_ITEMS_MAX
from cowork.harnesses.memory.registry import StandardSlot
from cowork.models.skill import is_factory_skill

#: A repository's top-level folder that holds its team's standards.
_STANDARDS_FOLDER = "standards"
#: The path of each file a team source supplies as a standard, exact in case, and the standard it is.
TEAM_STANDARD_FILES: Mapping[str, StandardSlot] = MappingProxyType({
    f"{_STANDARDS_FOLDER}/coding-standards.md": StandardSlot.CODING,
    f"{_STANDARDS_FOLDER}/writing-register.md": StandardSlot.WRITING,
    f"{_STANDARDS_FOLDER}/review-rules.md": StandardSlot.REVIEW,
})
_INSTRUCTION_FILES = {"agents.md", "claude.md", "instructions.md"}
_WORKFLOW_SUFFIXES = {".yml", ".yaml"}
_IGNORED_DIRECTORIES = {".git", ".next", ".venv", "__pycache__", "build", "dist", "node_modules", "venv"}
_FRONTMATTER_DESCRIPTION = re.compile(r"^description:\s*['\"]?(.*?)['\"]?\s*$", re.MULTILINE)


@dataclass(frozen=True)
class GuidanceItemSpec:
    #: ``skill``, ``instructions``, ``workflow`` or ``standard``.
    kind: str
    name: str
    path: str
    description: str = ""
    #: Which standard the file is; None for every kind but ``standard``.
    standard: StandardSlot | None = None
    #: The file's bytes, by stat.
    size: int = 0


def discover_guidance_items(cache: Path, *, limit: int = SOURCE_ITEMS_MAX) -> list[GuidanceItemSpec]:
    """Discover portable agent guidance without following repository symlinks. The team's standards come first and
    don't count toward ``limit``, so a source with many skills still lists them and they push no skill out."""
    items = _team_standards(cache)
    limit += len(items)
    for directory, directories, files in os.walk(cache, followlinks=False):
        current = Path(directory)
        directories[:] = sorted(
            name
            for name in directories
            if name.casefold() not in _IGNORED_DIRECTORIES
            and not (current / name).is_symlink()
        )
        for filename in sorted(files):
            path = current / filename
            size = _file_size(path)
            if size is None:
                continue
            relative_path = path.relative_to(cache)
            relative = relative_path.as_posix()
            lower_name = path.name.casefold()
            if lower_name == "skill.md":
                items.append(
                    GuidanceItemSpec(
                        kind="skill",
                        name=path.parent.name,
                        path=relative,
                        description=_skill_description(path),
                        size=size,
                    )
                )
            elif lower_name in _INSTRUCTION_FILES:
                items.append(GuidanceItemSpec(kind="instructions", name=path.name, path=relative, size=size))
            elif _is_github_workflow(relative_path):
                items.append(GuidanceItemSpec(kind="workflow", name=path.stem, path=relative, size=size))
            if len(items) >= limit:
                return items
    return items


def _team_standards(cache: Path) -> list[GuidanceItemSpec]:
    """The files of ``TEAM_STANDARD_FILES`` that the repository holds. Their names are matched against the folders'
    listings, since a file system that ignores case also opens ``Standards`` as ``standards``."""
    folder = cache / _STANDARDS_FOLDER
    if _STANDARDS_FOLDER not in _names(cache) or folder.is_symlink():
        return []
    names = _names(folder)
    items: list[GuidanceItemSpec] = []
    for relative, slot in TEAM_STANDARD_FILES.items():
        path = cache / relative
        size = _file_size(path) if path.name in names else None
        if size is not None:
            items.append(GuidanceItemSpec(kind="standard", name=path.name, path=relative, standard=slot, size=size))
    return items


def _names(folder: Path) -> set[str]:
    """The names in ``folder``; none for one that can't be listed, as ``os.walk`` passes over it."""
    try:
        return set(os.listdir(folder))
    except OSError:
        return set()


def _file_size(path: Path) -> int | None:
    """The bytes of the regular file at ``path``, by stat. None for a link, for anything else that isn't a file, and
    for one that went after its folder was listed."""
    try:
        info = path.lstat()
    except OSError:
        return None
    return info.st_size if stat.S_ISREG(info.st_mode) else None


def _delimiter_line(stream: TextIO, line: str) -> bool:
    """Anton's delimiter allows trailing whitespace of any length."""
    if line.rstrip() != "---":
        return False
    while not line.endswith("\n"):
        line = stream.readline(4096)
        if not line:
            break
        if line.strip():
            return False
    return True


def read_guidance_text(
    cache: Path, relative: str, *, limit: int, frontmatter_only: bool = False, strict_read: bool = False,
) -> str:
    """Read a discovered item while preserving the managed-cache boundary."""
    root = cache.resolve()
    candidate = root / relative
    if candidate.is_symlink():
        return ""
    path = candidate.resolve()
    if not path.is_relative_to(root) or (not strict_read and not path.is_file()):
        return ""
    try:
        if frontmatter_only:
            # Match Anton's universal newlines and character limit, including
            # CR-only skill files. Only the header is needed to classify it.
            with path.open(encoding="utf-8", errors="replace") as stream:
                if not _delimiter_line(stream, stream.readline(4096)):
                    return ""
                header = ["---\n"]
                # Anton counts the YAML alone, excluding the newline
                # immediately before the closing delimiter.
                remaining = limit + 1
                while True:
                    line = stream.readline(remaining + len("---\n"))
                    if _delimiter_line(stream, line):
                        header.append("---\n")
                        return "".join(header)
                    if not line or len(line) > remaining:
                        return ""
                    remaining -= len(line)
                    header.append(line)
        with path.open("rb") as stream:
            return stream.read(limit).decode("utf-8", errors="ignore")
    except (OSError, UnicodeError):
        if strict_read:
            raise
        return ""


def is_factory_guidance(root: Path, filename: str, *, strict_read: bool = False) -> bool:
    header = read_guidance_text(root, filename, limit=64 * 1024, frontmatter_only=True, strict_read=strict_read)
    skill = parse_skill_text(header, root.name)
    return skill is not None and is_factory_skill(skill.metadata)


def factory_document(document: Path) -> bool:
    """Cache only successful marker reads, invalidating after a file changes."""
    info = document.stat()
    return _factory_marker(document, info.st_ino, info.st_mtime_ns, info.st_ctime_ns, info.st_size)


@lru_cache(maxsize=4096)
def _factory_marker(document: Path, inode: int, mtime: int, ctime: int, size: int) -> bool:
    return is_factory_guidance(document.parent, document.name, strict_read=True)


def _skill_description(path: Path) -> str:
    try:
        with path.open("rb") as stream:
            text = stream.read(8_000).decode("utf-8", errors="ignore")
        match = _FRONTMATTER_DESCRIPTION.search(text)
        return match.group(1).strip() if match else ""
    except (OSError, UnicodeError):
        return ""


def _is_github_workflow(path: Path) -> bool:
    parts = tuple(part.casefold() for part in path.parts)
    return (
        len(parts) == 3
        and parts[:2] == (".github", "workflows")
        and path.suffix.casefold() in _WORKFLOW_SUFFIXES
    )
