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
from cowork.common.private_project import PrivateFolderRefused
from cowork.db.scoped import LOCAL_SCOPE
from cowork.factory.memory_slot_setup import migrate_slot_files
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


def migrate_harness_memory_to_shared(session: Session) -> bool:
    """Copy legacy harness memory into the canonical store if not already migrated.

    Returns True if migration ran, False if the sentinel indicates it already ran.

    On the desktop (protect_desktop_project_dirs) a source is read only when it
    is the user's own (migrate_slot_files), and a global tier the store refuses,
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
    try:
        migrated = migrate_slot_files(store=store, sources=_MIGRATION_SOURCES)
    except PrivateFolderRefused as refused:
        logger.warning(
            "Left legacy memory where it is: Cowork won't use the global memory folder yet",
            extra={"event": "memory_migration_left", "reason": refused.reason},
        )
        return False
    if not migrated:
        return False
    session.add(Setting(key=_MEMORY_MIGRATION_SENTINEL, value="1"))
    session.commit()
    return True
