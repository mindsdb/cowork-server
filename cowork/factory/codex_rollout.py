"""Read a quota reset from the authenticated Codex conversation's own rollout."""

import os
import re
import stat
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from cowork.common.paths import O_NOFOLLOW, O_NONBLOCK, dir_open, opened_subdir_nofollow, read_bounded
from cowork.factory.contract import CODEX_CONVERSATION_ID_PATTERN

# A model request reports its token_count near the end of the rollout. Read a bounded
# tail, as for Claude's hook transcript, and discard incomplete JSON records.
_TAIL_BYTES = 16 * 1024 * 1024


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


def reset_time(*, transcript_path: str | None, conversation: str | None) -> datetime | None:
    if not transcript_path or not conversation or not re.fullmatch(CODEX_CONVERSATION_ID_PATTERN, conversation) or not O_NOFOLLOW:
        return None
    home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    path = Path(transcript_path)
    if not home.is_absolute() or not path.is_relative_to(home):
        return None
    parts = path.relative_to(home).parts
    if len(parts) != 5 or parts[0] != "sessions":
        return None
    _, year, month, day, name = parts
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", f"{year}-{month}-{day}"):
        return None
    if not re.fullmatch(rf"rollout-{year}-{month}-{day}T[0-9]{{2}}-[0-9]{{2}}-[0-9]{{2}}-{conversation}\.jsonl", name):
        return None
    try:
        with opened_subdir_nofollow(home.parent, home.name, *parts[:-1]) as folder:
            fd = dir_open(folder, name, os.O_RDONLY | O_NONBLOCK | O_NOFOLLOW)
            try:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.getuid():
                    return None
                start = max(0, info.st_size - _TAIL_BYTES)
                os.lseek(fd, start, os.SEEK_SET)
                data = b"".join(read_bounded(fd, info.st_size - start))
            finally:
                os.close(fd)
    except (OSError, ValueError):
        return None
    lines = data.split(b"\n")
    for line in reversed(lines[bool(start):]):
        if b'"token_count"' not in line:
            continue
        try:
            event = _Event.model_validate_json(line)
        except ValidationError:
            continue
        limits = event.payload.rate_limits
        if limits is None:
            return None
        resets = [window.resets_at for window in (limits.primary, limits.secondary)
                  if window is not None and window.used_percent >= 100 and window.resets_at is not None]
        if resets:
            try:
                return datetime.fromtimestamp(max(resets), UTC)
            except (ValueError, OSError, OverflowError):
                return None
        return None
    return None
