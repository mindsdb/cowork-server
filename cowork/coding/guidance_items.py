from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TextIO

from anton.core.tools.skill_format import parse_skill_text

from cowork.models.skill import is_factory_skill

_INSTRUCTION_FILES = {"agents.md", "claude.md", "instructions.md"}
_WORKFLOW_SUFFIXES = {".yml", ".yaml"}
_IGNORED_DIRECTORIES = {".git", ".next", ".venv", "__pycache__", "build", "dist", "node_modules", "venv"}
_FRONTMATTER_DESCRIPTION = re.compile(r"^description:\s*['\"]?(.*?)['\"]?\s*$", re.MULTILINE)


@dataclass(frozen=True)
class GuidanceItemSpec:
    kind: str
    name: str
    path: str
    description: str = ""


def discover_guidance_items(cache: Path, *, limit: int = 250) -> list[GuidanceItemSpec]:
    """Discover portable agent guidance without following repository symlinks."""
    items: list[GuidanceItemSpec] = []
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
            if path.is_symlink():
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
                    )
                )
            elif lower_name in _INSTRUCTION_FILES:
                items.append(GuidanceItemSpec(kind="instructions", name=path.name, path=relative))
            elif _is_github_workflow(relative_path):
                items.append(GuidanceItemSpec(kind="workflow", name=path.stem, path=relative))
            if len(items) >= limit:
                return items
    return items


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
