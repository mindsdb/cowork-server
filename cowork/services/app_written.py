"""What the app itself last wrote where an agent's code can write too.

A shared doc's page republishes by itself: after an edit, and when the app starts. An agent's step can change the doc,
the images beside it, its name and its sharing record on disk like any other file of the project, with no card. So
what goes out by itself is first compared with a digest of the app's own last write or publish, kept in the app's data
folder and not in the project.

The digests are kept for everyone, and compared only once an Anton agent of the Factory has run here (``agent_ran``):
nobody else is asked before an edit reaches a shared page, so their pages follow every write.

A digest belongs to an artifact's folder, so a project that moves has none until the app next writes there. Only a
server for one person republishes this way, so an org deployment keeps none.
"""
from __future__ import annotations

import hashlib
import logging
import os
import shutil
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from cowork.common.paths import cowork_home
from cowork.common.settings.app_settings import get_app_settings

logger = logging.getLogger(__name__)

#: How a part compares with the app's last write of it. "unknown": the app has no digest for it.
State = Literal["ours", "changed", "unknown"]

#: The parts of a shared doc: its file, its page as rendered from that file, its name, and which page is live and who
#: can open it. An image or another file beside the page is a part under its path in the folder, which FILE_PART starts.
DOC_PART = "doc"
PAGE_PART = "page"
NAME_PART = "name"
SHARING_PART = "sharing"
FILE_PART = "file:"
#: The doc file whose page a publish is sending, with what the app wrote on top of it since. It becomes the doc's own
#: digest once the page is out, so a publish that fails leaves what waited waiting.
SENDING_PART = "sending"
#: The name a Factory agent gave an artifact, which waits for a person before it reaches the artifact's link.
HELD_NAME_PART = "held-name"

#: Kept in place of a digest for a part that isn't the app's own by now: a doc that waits for a person's next publish,
#: or a page the app couldn't render again. No content has it.
WAITS = "waits"
#: Kept as SHARING_PART while the person doesn't share the doc. No record of a live page has it.
NOT_SHARED = "not-shared"


def _folder() -> Path:
    return cowork_home() / "app-written"


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _digests_of(folder: Path) -> Path:
    # The parent resolved and not the folder, which may be a link an agent left there.
    return _folder() / _sha256(str(folder.parent.resolve() / folder.name))


def _keeps_none() -> bool:
    return get_app_settings().tenancy_mode == "org"


def record(folder: Path, parts: Mapping[str, str]) -> None:
    """Remember each part's digest as the app's own last write in ``folder``. Best-effort: the write itself has
    landed."""
    if not parts or _keeps_none():
        return
    try:
        kept = _digests_of(folder)
        kept.mkdir(parents=True, exist_ok=True)
        for part, value in parts.items():
            target = kept / _sha256(part)
            waiting = target.with_name(f"{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            waiting.write_text(value, encoding="utf-8")
            os.replace(waiting, target)
    except OSError:
        logger.warning("could not remember what the app wrote", exc_info=True)


def record_missing(folder: Path, parts: Mapping[str, str]) -> None:
    """Remember the digests of only the parts the app has none of. One that is recorded meanwhile stays."""
    if not parts or _keeps_none():
        return
    kept = _digests_of(folder)
    try:
        kept.mkdir(parents=True, exist_ok=True)
        for part, value in parts.items():
            try:
                with (kept / _sha256(part)).open("x", encoding="utf-8") as new:
                    new.write(value)
            except FileExistsError:
                continue
    except OSError:
        logger.warning("could not remember what the app wrote", exc_info=True)


def recorded(folder: Path, part: str) -> str | None:
    """The digest kept for ``part``, None when the app has none. Raises OSError when that can't be told."""
    try:
        # A digest that isn't text is one no content has.
        return (_digests_of(folder) / _sha256(part)).read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return None


def state(folder: Path, part: str, value: str) -> State:
    """How ``value``, the digest of ``part`` as it is now, compares with the app's last write. While the app's own
    digest can't be read, the part counts as changed: nothing goes out by itself on a guess."""
    try:
        kept = recorded(folder, part)
    except OSError:
        logger.warning("could not read what the app wrote", exc_info=True)
        return "changed"
    if kept is None:
        return "unknown"
    return "ours" if kept == value else "changed"


def drop(folder: Path, part: str) -> None:
    """Forget the digest of one part."""
    try:
        (_digests_of(folder) / _sha256(part)).unlink(missing_ok=True)
    except OSError:
        logger.warning("could not forget what the app wrote", exc_info=True)


def forget(folder: Path) -> None:
    """Drop the digests of an artifact that was deleted."""
    shutil.rmtree(_digests_of(folder), ignore_errors=True)


def note_agent_ran() -> None:
    """An Anton agent of the Factory gets its tools: from now on, what goes out by itself is compared first."""
    if _keeps_none():
        return
    try:
        _folder().mkdir(parents=True, exist_ok=True)
        (_folder() / "factory-agent-ran").touch()
    except OSError:
        logger.warning("could not remember that a Factory agent ran", exc_info=True)


def agent_ran() -> bool:
    return (_folder() / "factory-agent-ran").exists()


def _first_start_mark(projects: Path) -> Path:
    return _folder() / f"started-{_sha256(str(projects.resolve()))}"


def is_first_start(projects: Path) -> bool:
    """Whether no earlier start of the app on this projects folder kept digests. What was shared before that is taken
    as it is, once. Each organization on a desktop has its own projects folder, and starts for the first time itself."""
    return not _first_start_mark(projects).exists()


def first_start_done(projects: Path) -> None:
    """Every doc shared before is taken. A start that ends sooner is the first one again."""
    mark = _first_start_mark(projects)
    mark.parent.mkdir(parents=True, exist_ok=True)
    mark.touch()
