"""Create missing canonical slots and initialize harness copies using only ordinary slot files."""

from __future__ import annotations

import errno
import logging
import os
import stat
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from cowork.common.paths import O_NOFOLLOW, dir_lstat, dir_open, read_bounded
from cowork.common.private_project import open_the_users_entry
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.watched_files import NotRegularFile, is_link, named_folder, open_named_file, read_named_file
from cowork.harnesses.memory.registry import SLOT_REGISTRY, MemorySlot

if TYPE_CHECKING:
    from cowork.harnesses.memory.adapter import BaseMemoryAdapter
    from cowork.harnesses.memory.store import GlobalMemoryStore

logger = logging.getLogger(__name__)


def ensure_slot_files(*, directory: Path) -> set[MemorySlot]:
    """An occupied name stays in place, including a dangling link. Only regular slots may reach a harness."""
    directory = directory.absolute()
    base = directory.parent
    base.mkdir(parents=True, exist_ok=True)
    regular = set()
    try:
        with named_folder(base=base, parts=directory.relative_to(base).parts, create=True, host_root=True) as folder:
            for slot, meta in SLOT_REGISTRY.items():
                try:
                    fd = dir_open(folder, meta.filename, os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_NOFOLLOW, 0o600)
                except FileExistsError:
                    try:
                        info = dir_lstat(folder, meta.filename)
                    except FileNotFoundError:
                        continue
                    if not stat.S_ISREG(info.st_mode) or is_link(info=info):
                        continue
                else:
                    os.close(fd)
                regular.add(slot)
    except OSError as error:
        if error.errno not in (errno.ELOOP, errno.ENOTDIR):
            raise
    return regular


def copy_slot_file(*, source: Path, destination: Path) -> None:
    """A harness without symlink support gets one copy, only while the canonical name is still a regular file."""
    tier = source.parent
    base = tier.parent
    with open_named_file(base=base, parts=source.relative_to(base).parts, host_root=True) as fd:
        with destination.open("xb") as output:
            for chunk in read_bounded(fd, os.fstat(fd).st_size):
                output.write(chunk)


def _ensure_symlink(link: Path, target: Path) -> None:
    """Link a harness runtime path → the canonical slot file.

    Prefers a relative symlink. On Windows, creating a symlink needs
    Administrator or Developer Mode and otherwise raises OSError
    (WinError 1314), which would crash layout setup. When symlinks
    aren't permitted we fall back to a one-time copy so the app still
    starts — but the copy is independent of the canonical file, so that
    harness's memory is NOT shared on such a platform. We log a warning
    to make the degraded state visible (enable Developer Mode for
    sharing). Never clobbers a pre-existing real file.
    """
    link = link.expanduser()
    target = target.expanduser().absolute()

    if link.exists() and not link.is_symlink():
        return

    if link.is_symlink() and Path(os.path.abspath(link.parent / link.readlink())) == target:
        return

    if link.is_symlink() or link.exists():
        link.unlink()

    link.parent.mkdir(parents=True, exist_ok=True)
    rel = os.path.relpath(target, link.parent)

    try:
        link.symlink_to(rel)
    except FileExistsError:
        return
    except OSError as exc:
        try:
            copy_slot_file(source=target, destination=link)
        except (FileExistsError, FileNotFoundError, NotRegularFile):
            return
        logger.warning(
            "symlink %s -> %s failed (%s); copied instead — this harness's "
            "memory will NOT be shared on this platform (enable Developer "
            "Mode on Windows for sharing)", link, target, exc,
        )


def ensure_slot_layout(*, directory: Path, adapters: list[BaseMemoryAdapter]) -> None:
    """Ensure canonical files exist and create adapter-declared runtime symlinks."""
    available = ensure_slot_files(directory=directory)
    for adapter in adapters:
        for link_path, slot in adapter.RUNTIME_SYMLINKS.items():
            if slot in available:
                _ensure_symlink(link_path, directory / SLOT_REGISTRY[slot].filename)


def _combine_slot_memory(chunks: list[str]) -> str:
    """Merge legacy sources for the same slot, preserving source order."""
    parts: list[str] = []
    for chunk in chunks:
        text = chunk.strip()
        if text and text not in parts:
            parts.append(text)
    return "\n\n".join(parts)


def _legacy_slot_body(*, source: Path) -> bytes | None:
    """The bytes of the ordinary legacy slot file ``source``, or None for anything else at its name.

    The legacy layout also had runtime links, so no link on the way or at the name is followed, and a link is
    passed over. On the desktop (protect_desktop_project_dirs) the file must also be the user's own
    (open_the_users_entry): the sources sit in the Cowork home from before the upgrade, which an older build left
    open to other accounts where the umask allowed it, and the migration copies them into the user's own memory.
    Another account's file is left as it is, with a warning.
    """
    base = source.parent.parent.parent
    parts = source.relative_to(base).parts
    if not get_app_settings().protect_desktop_project_dirs:
        body = read_named_file(base=base, parts=parts, limit=sys.maxsize)
        return body if isinstance(body, bytes) else None
    try:
        with named_folder(base=base, parts=parts[:-1]) as folder:
            if is_link(info=dir_lstat(folder, parts[-1])):
                return None
            with open_the_users_entry(folder, parts[-1]) as stream:
                if stream is None:
                    logger.warning(
                        "Left a legacy memory file unread: another account owns it, or it isn't a regular file",
                        extra={"event": "legacy_memory_left_unread", "reason": "not_the_users"},
                    )
                    return None
                return stream.read()
    except OSError as error:
        if error.errno in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
            return None
        raise


def migrate_slot_files(*, store: GlobalMemoryStore, sources: list[tuple[Path, MemorySlot]]) -> bool:
    """Return whether every ordinary legacy slot has reached its canonical tier."""
    available = ensure_slot_files(directory=store.root)
    incoming_by_slot: dict[MemorySlot, list[tuple[Path, str]]] = {}

    for source, slot in sources:
        source = source.absolute()
        body = _legacy_slot_body(source=source)
        if body is None:
            continue
        incoming = body.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
        if not incoming.strip():
            continue
        incoming_by_slot.setdefault(slot, []).append((source, incoming))

    deferred = False
    for slot, entries in incoming_by_slot.items():
        if slot not in available:
            deferred = True
            continue
        combined = _combine_slot_memory([text for _, text in entries])
        if not combined:
            continue
        with store.version_writer(slot=slot, wait=True):
            existing = store.read_version_bytes(slot=slot, limit=sys.maxsize)
            if existing is not None and existing.decode("utf-8").strip():
                continue
            store.publish_version_bytes(slot=slot, body=(combined.rstrip() + "\n").encode(), create_only=existing is None)
        for source, _ in entries:
            logger.info("Migrated %s → %s", source, slot.value)

    return not deferred
