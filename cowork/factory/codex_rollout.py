"""Read a quota reset, and the instructions still held, from the authenticated Codex conversation's own rollout."""

import os
import re
import stat
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from cowork.coding.engines.codex_history import developer_texts
from cowork.common.paths import O_NOFOLLOW, O_NONBLOCK, dir_open, opened_subdir_nofollow, read_bounded
from cowork.factory.contract import CODEX_CONVERSATION_ID_PATTERN
from cowork.factory.watched_files import open_named_file

# A model request reports its token_count near the end of the rollout. Read
# backward from the end in chunks, at most this far, as for Claude's hook
# transcript, and discard the incomplete record a chunk starts in.
_TAIL_BYTES = 16 * 1024 * 1024
_CHUNK_BYTES = 64 * 1024


class _Window(BaseModel):
    model_config = ConfigDict(strict=True)

    used_percent: float
    resets_at: int | None = None


class _RateLimits(BaseModel):
    primary: _Window | None = None
    secondary: _Window | None = None

    @field_validator("primary", "secondary", mode="wrap")
    @classmethod
    def _readable_window(cls, value, handler):
        try:
            return handler(value)
        except ValidationError:
            return None


class _TokenCount(BaseModel):
    type: Literal["token_count"]
    rate_limits: _RateLimits | None = None

    @field_validator("rate_limits", mode="before")
    @classmethod
    def _readable_limits(cls, value):
        return value if isinstance(value, dict) else None


class _Event(BaseModel):
    type: Literal["event_msg"]
    payload: _TokenCount


def _newest_token_count(*, fd: int, size: int) -> bytes | None:
    """The newest line that names ``token_count``, read backward from ``size``.
    That line wins even while Codex is still writing it, so a torn newest line
    never hands back an older reset."""
    end, carried = size, b""
    while end > 0 and size - end < _TAIL_BYTES:
        start = max(0, end - _CHUNK_BYTES, size - _TAIL_BYTES)
        os.lseek(fd, start, os.SEEK_SET)
        lines = (b"".join(read_bounded(fd, end - start)) + carried).split(b"\n")
        end = start
        # The first piece can continue in the chunk before, unless it starts the file.
        carried = lines.pop(0) if start > 0 else b""
        for line in reversed(lines):
            if b'"token_count"' in line:
                return line
    return None


def _rollout_parts(
    *, transcript_path: str | None, conversation: str | None, codex_home: str | None,
) -> tuple[Path, tuple[str, ...]] | None:
    """The Codex home's real path and the names below it that lead to the conversation's rollout, or None when
    ``transcript_path`` isn't that conversation's rollout.

    ``codex_home`` is the tab's Codex home as its login shell sets it. Without
    one, the sidecar's own ``CODEX_HOME`` or ``~/.codex`` stands in. The home's
    real path is the trusted base, so a home behind a link reads as its target,
    and nothing below it (``sessions/<Y>/<M>/<D>/<rollout>``) may be a link."""
    if not transcript_path or not conversation or not re.fullmatch(CODEX_CONVERSATION_ID_PATTERN, conversation):
        return None
    home = Path(codex_home or os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    if not home.is_absolute():
        return None
    trusted = Path(os.path.realpath(home))
    path = Path(transcript_path)
    # Codex names the rollout under the home it was given or under its real path.
    base = next((base for base in (trusted, home) if path.is_relative_to(base)), None)
    if base is None:
        return None
    parts = path.relative_to(base).parts
    if len(parts) != 5 or parts[0] != "sessions":
        return None
    _, year, month, day, name = parts
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", f"{year}-{month}-{day}"):
        return None
    if not re.fullmatch(rf"rollout-{year}-{month}-{day}T[0-9]{{2}}-[0-9]{{2}}-[0-9]{{2}}-{conversation}\.jsonl", name):
        return None
    return trusted, parts


def held_developer_texts(
    *, transcript_path: str | None, conversation: str | None, codex_home: str | None,
) -> list[str] | None:
    """The developer texts the conversation still holds (``codex_history.developer_texts``), or None when its rollout
    can't be found or read."""
    found = _rollout_parts(transcript_path=transcript_path, conversation=conversation, codex_home=codex_home)
    if found is None:
        return None
    trusted, parts = found
    try:
        with open_named_file(base=trusted, parts=parts) as fd, open(fd, "rb", closefd=False) as rollout:
            return developer_texts(rollout)
    except (OSError, ValueError):
        return None


def reset_time(*, transcript_path: str | None, conversation: str | None, codex_home: str | None = None) -> datetime | None:
    """The reset of the rate-limit window the newest ``token_count`` line of the
    conversation's rollout reports at or above 100% used, or the later one when
    both are; None when the file, the line or such a window is missing."""
    if not O_NOFOLLOW:
        return None
    found = _rollout_parts(transcript_path=transcript_path, conversation=conversation, codex_home=codex_home)
    if found is None:
        return None
    trusted, parts = found
    try:
        with opened_subdir_nofollow(trusted, *parts[:-1]) as folder:
            fd = dir_open(folder, parts[-1], os.O_RDONLY | O_NONBLOCK | O_NOFOLLOW)
            try:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.getuid():
                    return None
                line = _newest_token_count(fd=fd, size=info.st_size)
            finally:
                os.close(fd)
    except (OSError, ValueError):
        return None
    if line is None:
        return None
    try:
        limits = _Event.model_validate_json(line).payload.rate_limits
    except ValidationError:
        # Codex may still be writing it. A later hook reads the file again.
        return None
    if limits is None:
        return None
    resets = [window.resets_at for window in (limits.primary, limits.secondary)
              if window is not None and window.used_percent >= 100 and window.resets_at is not None]
    if not resets:
        return None
    try:
        return datetime.fromtimestamp(max(resets), UTC)
    except (ValueError, OSError, OverflowError):
        return None
