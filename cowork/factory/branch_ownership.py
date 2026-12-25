"""Creation evidence for a local Factory branch and its PR-discovery windows."""

import hashlib
import os
import stat
from contextlib import ExitStack, closing
from datetime import datetime
from pathlib import Path

from cowork.common.paths import O_NOFOLLOW, dir_open, open_pinned_child, pinned_dir
from cowork.factory.models import FactoryWorkItemRepositoryRow


def branch_generation(common: Path, branch: str, *, creation_message: str | None = None) -> str | None:
    """Commits append to a files-backend reflog; deleting or copying a branch replaces its log.

    A store without a verifiable per-ref log (including reftable) can still finish its item.
    Factory leaves that local ref intact. Never infer lifetime from a loose or packed ref's tip.
    """
    parts = branch.split("/")
    with ExitStack() as stack:
        try:
            directory = stack.enter_context(pinned_dir(common, nofollow_base=True))
            for part in ("logs", "refs", "heads", *parts[:-1]):
                directory = stack.enter_context(closing(open_pinned_child(directory, part)))
            flags = os.O_RDONLY | O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
            with os.fdopen(dir_open(directory, parts[-1], flags), "rb") as stream:
                info = os.fstat(stream.fileno())
                if not stat.S_ISREG(info.st_mode):
                    return None
                first = stream.readline(65536)
                if not first.endswith(b"\n"):
                    return None
                if creation_message and not first.endswith(b"\t" + creation_message.encode() + b"\n"):
                    return None
                identity = (info.st_dev, info.st_ino, getattr(info, "st_birthtime_ns", 0))
                return hashlib.sha256(str(identity).encode() + first).hexdigest()
        except FileNotFoundError:
            return None


def record_lifetime(repository: FactoryWorkItemRepositoryRow, branch: str, at: datetime, *, retiring: bool) -> None:
    history = dict(repository.branch_ownership_intervals or {})
    intervals = list(history.get(branch, []))
    if retiring:
        if not intervals:
            intervals = [[None, at.isoformat()]]
        elif intervals[-1][1] is None:
            intervals[-1] = [intervals[-1][0], at.isoformat()]
    elif not intervals or intervals[-1][1] is not None:
        intervals.append([at.isoformat(), None])
    history[branch] = intervals
    repository.branch_ownership_intervals = history
