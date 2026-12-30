"""Supplement the engine diff with untracked files created during a turn."""

from __future__ import annotations

import heapq
import os
import stat
from collections import Counter
from pathlib import Path

from cowork.coding.contracts import CodingEvent, EventType
from cowork.coding.workspace import UNTRACKED_PATHS, GitRunner, WorkspaceError
from cowork.common.paths import O_NOFOLLOW, open_fd

_MAX_FILES = 100
_MAX_BYTES = 256 * 1024


def untracked(root: Path) -> set[str] | None:
    """A failed baseline must never attribute pre-existing files to the turn."""
    if not (root / ".git").exists():
        return None
    try:
        result = GitRunner().run(
            root, *UNTRACKED_PATHS, timeout=3, check=False,
        )
        if result.returncode == 0:
            return set(filter(None, result.stdout.split("\0")))
    except (OSError, WorkspaceError):
        pass
    return None


def _additions(root: Path, name: str) -> int:
    # Never put file contents into the event log. Only count small regular files.
    path = root / name
    try:
        if not path.parent.resolve().is_relative_to(root.resolve()):
            return 0
        before = path.lstat()
        if not stat.S_ISREG(before.st_mode) or before.st_size > _MAX_BYTES:
            return 0
        with os.fdopen(open_fd(path, os.O_RDONLY | O_NOFOLLOW), "rb") as stream:
            if not os.path.samestat(before, os.fstat(stream.fileno())):
                return 0
            data = stream.read(_MAX_BYTES + 1)
    except (OSError, RuntimeError):
        return 0
    return 0 if b"\0" in data or len(data) > _MAX_BYTES else len(data.splitlines())


def new_files_event(baselines: dict[Path, set[str] | None], turn_id: str) -> CodingEvent | None:
    files = []
    # The baseline retains the ordered workspace list for this turn, even
    # when a scan fails. Index zero owns the engine's relative Git diff.
    labels = Counter(root.name for root in baselines)
    for index, (root, before) in enumerate(baselines.items()):
        if before is None:
            continue
        after = untracked(root)
        if not after:
            continue
        # Bound sorting and temporary storage even for generated trees.
        created = (name for name in after if name not in before)
        for name in heapq.nsmallest(_MAX_FILES - len(files), created):
            item: dict[str, str | int] = {"path": name, "additions": _additions(root, name)}
            if len(baselines) > 1:
                label = root.name if labels[root.name] == 1 else f"{root.name} ({index + 1})"
                # Keep path readable for older clients. Never publish absolute roots.
                item.update(path=f"{label}/{name}", workspace_index=index, relative_path=name)
            files.append(item)
        if len(files) >= _MAX_FILES:
            break
    if not files:
        return None
    return CodingEvent(
        type=EventType.diff, title="New files in this turn", phase="completed",
        turn_id=turn_id, data={"untracked_files": files},
    )
