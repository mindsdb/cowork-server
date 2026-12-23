"""Boot recovery + GC for file-backed turn buffers.

These operate on the on-disk JSONL files directly (no registry), so they
work across a process restart. No-ops for the Redis backend (WIP) — that
buffer's lifetime is managed by Redis stream trimming / TTL.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO
from uuid import UUID

from cowork.common.logger import log_context
from cowork.common.paths import PinnedDir, dir_scandir
from cowork.common.private_project import (
    open_the_users_entry,
    open_the_users_file_to_append,
    remove_old_users_entry,
    the_users_folder,
)
from cowork.streaming.buffer import _parse_record, read_records
from cowork.streaming.records import TerminalReason, TurnRecord, now_iso

logger = logging.getLogger(__name__)

# Read only the last _TAIL_READ_BYTES of a buffer file to find its terminal
# record, rather than replaying the whole thing. Terminal records fit inside
# this window; a normal SSE record may be larger and start outside it.
_TAIL_READ_BYTES = 8192


def latest_terminal_reason(path: Path) -> TerminalReason | None:
    """The buffer's terminal record, if it has one.

    A turn buffer's terminal record — if present — is always exactly its
    last line: `FileStreamBuffer.close()` appends it once, at the
    then-current end, and nothing ever appends after. So it is enough to
    read the file's tail rather than replay every record in it.
    """
    try:
        if path.stat().st_size == 0:
            return None
        with path.open("rb") as f:
            return _terminal_reason(f)
    except OSError:
        return None


def _terminal_reason(stream: BinaryIO) -> TerminalReason | None:
    size = stream.seek(0, os.SEEK_END)
    stream.seek(max(0, size - _TAIL_READ_BYTES))
    tail = stream.read(_TAIL_READ_BYTES)
    lines = [ln for ln in tail.split(b"\n") if ln.strip()]
    if not lines:
        return None
    try:
        obj = json.loads(lines[-1])
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None  # partial JSON or a tail starting inside a UTF-8 character
    rec = TurnRecord(
        seq=int(obj.get("seq", -1)), ts=str(obj.get("ts", "")),
        type=str(obj.get("type", "")), data=dict(obj.get("data") or {}),
    )
    if not rec.is_terminal:
        return None
    reason = rec.data.get("reason")
    return reason if isinstance(reason, str) else None


# Match the names written by turn_buffer_path, including turn IDs past 999999.
_TURN_NAME = re.compile(r"turn_(?:[0-9]{6}|[1-9][0-9]{6,})\.jsonl")

if os.name == "nt":
    import pywintypes

    _FILE_ERRORS = (OSError, pywintypes.error)
else:
    _FILE_ERRORS = (OSError,)


def _conversation_folders(
    streams_root: Path, *, prune: bool = False
) -> Iterator[tuple[Path, PinnedDir | None]]:
    """Keep both desktop directories pinned through each read, seal or cleanup.

    An older desktop could leave streams/ writable by another account.
    A checked leaf alone cannot tell whether a link redirected the sweep
    to a different directory of the user's. Managed servers keep the
    operator's original path traversal and naming rules.
    """
    from cowork.common.settings.app_settings import get_app_settings

    if not get_app_settings().protect_desktop_project_dirs:
        if streams_root.is_dir():
            for path in list(streams_root.iterdir()):
                if path.is_dir():
                    yield path, None
        return
    try:
        with the_users_folder(streams_root) as root:
            with dir_scandir(root) as entries:
                names = [entry.name for entry in entries]
            for name in names:
                try:
                    if str(UUID(name)) != name:
                        continue
                except ValueError:
                    continue
                path = streams_root / name
                try:
                    with the_users_folder(path, parent=root, remove_if_empty=prune) as folder:
                        yield path, folder
                except _FILE_ERRORS:
                    logger.debug("Skipped conversation folder %s at boot", path, exc_info=True)
    except FileNotFoundError:
        return
    except _FILE_ERRORS:
        logger.debug("Skipped streams folder %s at boot", streams_root, exc_info=True)


def _buffer_paths(path: Path, folder: PinnedDir | None) -> list[Path]:
    if folder is None:
        return list(path.glob("turn_*.jsonl"))
    try:
        with dir_scandir(folder) as entries:
            return [path / entry.name for entry in entries if _TURN_NAME.fullmatch(entry.name)]
    except _FILE_ERRORS:
        logger.debug("Could not list turn buffers in %s", path, exc_info=True)
        return []


@dataclass
class _Buffer:
    path: Path
    stream: BinaryIO | None = None

    def terminal_reason(self) -> TerminalReason | None:
        return latest_terminal_reason(self.path) if self.stream is None else _terminal_reason(self.stream)

    def records(self) -> Iterator[TurnRecord]:
        if self.stream is None:
            yield from read_records(self.path)
            return
        self.stream.seek(0)
        for line in self.stream:
            record = _parse_record(line)
            if record is not None and record.seq >= 0:
                yield record


def _recovery_buffers(path: Path, folder: PinnedDir | None) -> Iterator[_Buffer]:
    for entry in _buffer_paths(path, folder):
        if folder is None:
            yield _Buffer(entry)
            continue
        try:
            with open_the_users_entry(folder, entry.name) as stream:
                if stream is None:
                    logger.warning(
                        "Left a turn buffer unread at boot: another account owns it, or it is a link",
                        extra={"event": "turn_buffer_left_unread", "reason": "not_the_users"},
                    )
                    continue
                yield _Buffer(entry, stream)
        except _FILE_ERRORS:
            logger.debug("Could not open turn buffer %s", entry, exc_info=True)


def seal_orphan_buffers(streams_root: Path) -> int:
    """Append a synthetic ``Interrupted`` to any buffer left open by a
    crash/restart so future tail readers get a clean end-of-stream rather
    than waiting forever. Idempotent; safe on a missing dir. Returns the
    count sealed. A buffer that isn't the user's own on the desktop is left
    as it is, and the seal is never written through a link or a second
    name (open_the_users_file_to_append)."""
    sealed = 0
    for conv_dir, folder in _conversation_folders(streams_root):
        for buffer in _recovery_buffers(conv_dir, folder):
            try:
                if buffer.terminal_reason() is not None:
                    continue  # already cleanly closed
                next_seq = sum(1 for _ in buffer.records())
            except Exception:
                logger.debug("Could not inspect %s for terminal", buffer.path, exc_info=True)
                continue
            try:
                # Windows cannot replace a hard-linked buffer with an open reader.
                if buffer.stream is not None:
                    buffer.stream.close()
                with open_the_users_file_to_append(buffer.path, folder=folder) as f:
                    f.write(json.dumps({
                        "seq": next_seq, "ts": now_iso(),
                        "type": "Interrupted", "data": {"reason": "restart"},
                    }) + "\n")
                sealed += 1
            except _FILE_ERRORS:
                logger.warning("Could not seal orphan buffer %s", buffer.path, exc_info=True)
    if sealed:
        logger.info("Sealed %d orphan turn buffer(s) on boot.", sealed)
    return sealed


def _read_buffer_events(records: Iterable[TurnRecord]) -> Iterator[tuple[str, dict]]:
    """Replay a turn buffer's stored SSE frames back into ``(event_type,
    data)`` pairs — the same shape the live producer's ``event_sink`` sees.
    Only ``sse``-typed records carry one (the terminal record's own type is
    not an event); anything that fails to parse is skipped, matching
    `read_records`'s tolerance for a half-written line from the crash this
    exists to recover from."""
    for rec in records:
        if rec.type != "sse":
            continue
        for block in str(rec.data.get("sse") or "").split("\n\n"):
            line = next((ln for ln in block.split("\n") if ln.startswith("data:")), None)
            if not line:
                continue
            try:
                payload = json.loads(line[5:].strip())
            except json.JSONDecodeError:
                continue
            event_type = payload.get("type")
            if isinstance(event_type, str):
                yield event_type, payload


def seal_orphan_turns_in_history(session, streams_root: Path) -> int:
    """Write each crash-orphaned turn's streamed text into its conversation's
    history as a lost turn, so a reload shows it instead of nothing.

    Idempotent: an existing reply must have a durable terminal event. Retry
    restart/interrupted buffers too, so a failed DB write can recover on the
    next boot even after the separate buffer sweep closes the replay stream.
    A buffer that isn't the user's own on the desktop is never read
    (_recovery_buffers).
    """
    from cowork.handlers.turn_errors import (
        TURN_LOST_CODE,
        TURN_LOST_MESSAGE,
        response_failed_payload,
    )
    from cowork.services.conversations import ConversationService
    from cowork.streaming.answer_text import accumulate_answer_text

    svc = ConversationService(session)
    sealed = 0
    for conv_dir, folder in _conversation_folders(streams_root):
        try:
            conversation_id = UUID(conv_dir.name)
        except ValueError:
            logger.debug("Turn buffer dir %s is not a conversation id", conv_dir)
            continue
        for buffer in _recovery_buffers(conv_dir, folder):
            path = buffer.path
            try:
                if buffer.terminal_reason() not in {None, "restart", "interrupted"}:
                    continue  # completed, failed, or deliberately stopped
                turn_id = int(path.stem.removeprefix("turn_"))
            except Exception:
                logger.debug("Could not inspect %s for terminal", path, exc_info=True)
                continue
            try:
                collected: list[str] = []
                terminal_event = None
                for event_type, data in _read_buffer_events(buffer.records()):
                    accumulate_answer_text(collected, event_type, data)
                    if event_type in {"response.completed", "response.failed"}:
                        terminal_event = data
                # A completed frame is evidence the entire answer was produced;
                # otherwise an orphan must retain a visible turn-lost marker.
                terminal_event = terminal_event or response_failed_payload(
                    TURN_LOST_MESSAGE, TURN_LOST_CODE,
                )
                if svc.recover_interrupted_turn(
                    conversation_id, turn_id, "".join(collected), terminal_event,
                ):
                    sealed += 1
            except ValueError:
                session.rollback()
                continue  # conversation gone — nothing to seal
            except Exception:
                session.rollback()
                logger.exception(
                    "Could not seal orphan turn %d into history",
                    turn_id,
                    extra=log_context(conversation_id=conversation_id),
                )
    if sealed:
        logger.info("Sealed %d orphan turn(s) into conversation history on boot.", sealed)
    return sealed


def gc_old_buffers(streams_root: Path, max_age_days: int) -> int:
    """Delete buffer files older than ``max_age_days`` (the buffer is a UI
    replay log; canonical history lives in the DB). Best-effort. Returns
    the count deleted."""
    if max_age_days <= 0:
        return 0
    cutoff = time.time() - max_age_days * 86400.0
    deleted = 0
    for conv_dir, folder in _conversation_folders(streams_root, prune=True):
        for path in _buffer_paths(conv_dir, folder):
            try:
                if folder is not None:
                    if remove_old_users_entry(folder, path.name, before=cutoff):
                        deleted += 1
                elif path.stat().st_mtime < cutoff:
                    path.unlink()
                    deleted += 1
            except _FILE_ERRORS:
                logger.debug("Could not GC buffer %s", path, exc_info=True)
        if folder is None:
            try:
                if not any(conv_dir.iterdir()):
                    conv_dir.rmdir()
            except OSError:
                pass
    if deleted:
        logger.info("GC swept %d old turn buffer(s).", deleted)
    return deleted
