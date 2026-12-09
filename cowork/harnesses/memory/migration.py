"""
One-time migrations of legacy harness-local memory files into the shared
canonical store. The Hermes source paths stay listed so an install upgrading
straight from a pre-migration build still gets that content merged.
"""

from __future__ import annotations

from pathlib import Path

from sqlmodel import Session, select

from cowork.common.paths import cowork_home
from cowork.db.scoped import LOCAL_SCOPE
from cowork.factory.memory_slot_setup import migrate_slot_files
from cowork.harnesses.memory.registry import MemorySlot
from cowork.harnesses.memory.store import GlobalMemoryStore
from cowork.models.setting import Setting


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
    """
    if session.exec(
        select(Setting).where(Setting.key == _MEMORY_MIGRATION_SENTINEL)
    ).first() is not None:
        return False

    # The base global tier, named explicitly: a deployment that trusts
    # identity headers refuses a store with no scope.
    store = GlobalMemoryStore(scope=LOCAL_SCOPE)
    if not migrate_slot_files(store=store, sources=_MIGRATION_SOURCES):
        return False
    session.add(Setting(key=_MEMORY_MIGRATION_SENTINEL, value="1"))
    session.commit()
    return True
