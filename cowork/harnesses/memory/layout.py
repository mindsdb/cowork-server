"""
This module is responsible for ensuring that the canonical memory files and 
harness runtime symlinks exist.
"""

from __future__ import annotations

from pathlib import Path

from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.memory_slot_setup import ensure_slot_files, ensure_slot_layout
from cowork.harnesses.memory.adapter import BaseMemoryAdapter


class MemoryLayout:
    def __init__(self, memory_root: Path | None = None) -> None:
        self._memory_root = (
            memory_root.expanduser()
            if memory_root is not None
            else Path(get_app_settings().memory.root_dir).expanduser()
        )

    @property
    def memory_root(self) -> Path:
        return self._memory_root

    def ensure_canonical_files(self) -> Path:
        """Create the canonical memory directory and empty slot files if missing.

        Each slot file is made by an exclusive create that follows no link
        (ensure_slot_files), so a link at its name, one to nothing included,
        is never followed to make its target.
        """
        ensure_slot_files(directory=self._memory_root)
        return self._memory_root

    def ensure_layout(self, adapters: list[BaseMemoryAdapter]) -> None:
        """Ensure canonical files exist and create adapter-declared runtime symlinks."""
        ensure_slot_layout(directory=self._memory_root, adapters=adapters)
