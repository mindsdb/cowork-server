"""What the app itself last wrote where an agent's code can write too.

A shared doc's page republishes by itself: after an edit, and when the app starts. An agent's step can change the doc
and its sharing record on disk like any other file of the project, with no card. So what goes out by itself is first
compared with a digest of the app's own last write, kept in the app's data folder and not in the project.

A digest belongs to a path, so a project that moves has none until the app next writes there. Only a server for one
person republishes this way, so an org deployment keeps none.
"""
from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
from typing import Literal

from cowork.common.paths import cowork_home
from cowork.common.settings.app_settings import get_app_settings

logger = logging.getLogger(__name__)

#: How content compares with the app's last write at its path. "unknown": the app has no digest for the path.
State = Literal["ours", "changed", "unknown"]


def _folder() -> Path:
    return cowork_home() / "app-written"


def _digest_file(path: Path) -> Path:
    # The folder resolved and not the file, which may be a link an agent left there.
    where = path.parent.resolve() / path.name
    return _folder() / hashlib.sha256(str(where).encode()).hexdigest()


def record(path: Path, content: bytes) -> None:
    """Remember ``content`` as the app's own last write at ``path``. Best-effort: the write itself has landed."""
    if get_app_settings().tenancy_mode == "org":
        return
    try:
        target = _digest_file(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        waiting = target.with_name(f"{target.name}.{os.getpid()}.tmp")
        waiting.write_text(hashlib.sha256(content).hexdigest(), encoding="utf-8")
        os.replace(waiting, target)
    except OSError:
        logger.warning("could not remember what the app wrote", exc_info=True)


def state(path: Path, content: bytes) -> State:
    try:
        kept = _digest_file(path).read_text(encoding="utf-8")
    except OSError:
        return "unknown"
    return "ours" if kept == hashlib.sha256(content).hexdigest() else "changed"


def first_start(projects: Path) -> bool:
    """Whether no earlier start of the app on this projects folder kept digests. What was shared before that is taken
    as it is, once. Each organization on a desktop has its own projects folder, and starts for the first time itself."""
    mark = _folder() / f"started-{hashlib.sha256(str(projects.resolve()).encode()).hexdigest()}"
    if mark.exists():
        return False
    mark.parent.mkdir(parents=True, exist_ok=True)
    mark.touch()
    return True
