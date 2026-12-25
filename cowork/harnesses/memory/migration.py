"""
One-time migrations of legacy harness-local memory files into the shared
canonical store. The Hermes source paths stay listed so an install upgrading
straight from a pre-migration build still gets that content merged.
"""

from __future__ import annotations

import logging
from pathlib import Path

from sqlmodel import Session, select

from cowork.common.paths import cowork_home
from cowork.common.private_project import PrivateFolderRefused, read_the_users_file
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import LOCAL_SCOPE
from cowork.harnesses.memory.registry import MemorySlot
from cowork.harnesses.memory.store import GlobalMemoryStore
from cowork.models.setting import Setting


logger = logging.getLogger(__name__)

_MEMORY_MIGRATION_SENTINEL = "_memory_migrated"

_MIGRATION_SOURCES: list[tuple[Path, MemorySlot]] = [
    (cowork_home() / "anton/memory/rules.md", MemorySlot.RULES),
    (cowork_home() / "anton/memory/lessons.md", MemorySlot.LESSONS),
    (cowork_home() / "anton/memory/profile.md", MemorySlot.PROFILE),
    (cowork_home() / "hermes/memories/USER.md", MemorySlot.PROFILE),
    (cowork_home() / "hermes/memories/MEMORY.md", MemorySlot.LESSONS),
]


def _combine_slot_memory(chunks: list[str]) -> str:
    """Merge legacy sources for the same slot, preserving source order."""
    parts: list[str] = []
    for chunk in chunks:
        text = chunk.strip()
        if text and text not in parts:
            parts.append(text)
    return "\n\n".join(parts)


def _read_source(source: Path) -> str:
    """The text of the legacy memory file ``source``, or "" for one the desktop leaves unread.

    On the desktop the sources sit in the Cowork home from before the upgrade,
    which an older build left open to other accounts where the umask allowed
    it, and the migration copies them into the user's own memory. So one is
    read only when it is the user's own regular file (read_the_users_file);
    another account's file, or a link, is left as it is, with a warning.
    """
    if not get_app_settings().protect_desktop_project_dirs:
        return source.read_text(encoding="utf-8")
    content = read_the_users_file(source)
    if content is None:
        logger.warning(
            "Left a legacy memory file unread: another account owns it, or it is a link",
            extra={"event": "legacy_memory_left_unread", "reason": "not_the_users"},
        )
        return ""
    return content.decode("utf-8")


def migrate_harness_memory_to_shared(session: Session) -> bool:
    """Copy legacy harness memory into the canonical store if not already migrated.

    Returns True if migration ran, False if the sentinel indicates it already ran.

    On the desktop (protect_desktop_project_dirs) a source is read only when it
    is the user's own (_read_source), and a global tier the store refuses,
    since an entry in it isn't the user's (GlobalMemoryStore), leaves the
    migration for the next start, logged, rather than stopping this one.
    """
    if session.exec(
        select(Setting).where(Setting.key == _MEMORY_MIGRATION_SENTINEL)
    ).first() is not None:
        return False

    # The base global tier, named explicitly: a deployment that trusts
    # identity headers refuses a store with no scope.
    store = GlobalMemoryStore(scope=LOCAL_SCOPE)
    store._root.mkdir(parents=True, exist_ok=True)

    pre_existing = {slot: store.read(slot).strip() for slot in MemorySlot}
    incoming_by_slot: dict[MemorySlot, list[tuple[Path, str]]] = {}

    for source, slot in _MIGRATION_SOURCES:
        if not source.is_file():
            continue
        incoming = _read_source(source)
        if not incoming.strip():
            continue
        incoming_by_slot.setdefault(slot, []).append((source, incoming))

    for slot, entries in incoming_by_slot.items():
        if pre_existing.get(slot):
            continue
        combined = _combine_slot_memory([text for _, text in entries])
        if not combined:
            continue
        try:
            store.write(slot, combined)
        except PrivateFolderRefused as refused:
            logger.warning(
                "Left legacy memory where it is: Cowork won't use the global memory folder yet",
                extra={"event": "memory_migration_left", "reason": refused.reason},
            )
            return False
        for source, _ in entries:
            logger.info("Migrated %s → %s", source, slot.value)

    session.add(Setting(key=_MEMORY_MIGRATION_SENTINEL, value="1"))
    session.commit()
    return True
