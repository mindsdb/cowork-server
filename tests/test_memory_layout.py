import os
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from cowork.factory import launch_memory
from cowork.factory.watched_files import memory_tier_folder
from cowork.harnesses.memory import adapter as memory_adapter
from cowork.harnesses.memory.adapter import BaseMemoryAdapter
from cowork.harnesses.memory.layout import MemoryLayout
from cowork.harnesses.memory.registry import MemorySlot, SLOT_REGISTRY
from cowork.harnesses.memory.store import GlobalMemoryStore, ProjectMemoryStore


class _TestAdapter(BaseMemoryAdapter):
    harness_id = "test"


@pytest.fixture
def memory_root(tmp_path):
    return tmp_path / "memory"


@pytest.fixture
def layout(memory_root):
    return MemoryLayout(memory_root=memory_root)


def test_ensure_canonical_files_creates_slot_files(layout, memory_root):
    layout.ensure_canonical_files()

    for slot in MemorySlot:
        assert (memory_root / SLOT_REGISTRY[slot].filename).is_file()


def test_ensure_canonical_files_is_idempotent(layout, memory_root):
    layout.ensure_canonical_files()
    rules = memory_root / "rules.md"
    rules.write_text("keep me\n", encoding="utf-8")

    layout.ensure_canonical_files()

    assert rules.read_text(encoding="utf-8") == "keep me\n"


@pytest.mark.parametrize("linked_tier", [False, True])
def test_start_keeps_linked_slots_and_tiers_untouched(layout, memory_root, tmp_path, linked_tier):
    outside = tmp_path / "other"
    outside.mkdir()
    if linked_tier:
        memory_root.symlink_to(outside, target_is_directory=True)
    else:
        memory_root.mkdir()
        (memory_root / "rules.md").symlink_to(outside / "unused")
    adapter = _TestAdapter()
    runtime = tmp_path / "runtime.md"
    adapter.RUNTIME_SYMLINKS = {runtime: MemorySlot.RULES}
    layout.ensure_layout([adapter])
    assert list(outside.iterdir()) == []
    assert not runtime.is_symlink()
    if linked_tier:
        assert memory_root.is_symlink()
    else:
        assert (memory_root / "rules.md").is_symlink()
        assert (memory_root / "lessons.md").is_file()


def test_ensure_layout_creates_symlinks(layout, memory_root, tmp_path):
    link_dir = tmp_path / "hermes" / "memories"
    adapter = _TestAdapter()
    adapter.RUNTIME_SYMLINKS = {
        link_dir / "USER.md": MemorySlot.PROFILE,
        link_dir / "MEMORY.md": MemorySlot.LESSONS,
    }

    layout.ensure_layout([adapter])

    user_link = link_dir / "USER.md"
    memory_link = link_dir / "MEMORY.md"

    assert user_link.is_symlink()
    assert memory_link.is_symlink()
    assert user_link.resolve() == (memory_root / "profile.md").resolve()
    assert memory_link.resolve() == (memory_root / "lessons.md").resolve()


def test_ensure_layout_skips_when_real_file_blocks_symlink(layout, tmp_path):
    link_dir = tmp_path / "hermes" / "memories"
    link_dir.mkdir(parents=True)
    user_file = link_dir / "USER.md"
    user_file.write_text("real file\n", encoding="utf-8")

    adapter = _TestAdapter()
    adapter.RUNTIME_SYMLINKS = {user_file: MemorySlot.PROFILE}

    layout.ensure_layout([adapter])

    assert user_file.is_file()
    assert not user_file.is_symlink()
    assert user_file.read_text(encoding="utf-8") == "real file\n"


def test_copy_fallback_keeps_a_regular_slots_exact_bytes(layout, memory_root, tmp_path, monkeypatch):
    layout.ensure_canonical_files()
    original = b"Harness preferences\r\n"
    (memory_root / "profile.md").write_bytes(original)
    runtime = tmp_path / "runtime.md"
    adapter = _TestAdapter()
    adapter.RUNTIME_SYMLINKS = {runtime: MemorySlot.PROFILE}

    def unsupported(self, *args, **kwargs):
        raise PermissionError("links unavailable")

    monkeypatch.setattr(Path, "symlink_to", unsupported)
    layout.ensure_layout([adapter])
    assert runtime.read_bytes() == original


def test_symlink_round_trip_via_store(layout, memory_root, tmp_path):
    link_path = tmp_path / "hermes" / "memories" / "MEMORY.md"
    adapter = _TestAdapter()
    adapter.RUNTIME_SYMLINKS = {link_path: MemorySlot.LESSONS}

    layout.ensure_layout([adapter])

    store = GlobalMemoryStore(root=memory_root)
    store.write(MemorySlot.LESSONS, "shared lesson")

    assert link_path.read_text(encoding="utf-8").strip() == "shared lesson"


@pytest.mark.parametrize("linked_tier", [False, True])
def test_factory_launch_and_checked_reads_share_slot_refusals(tmp_path, monkeypatch, linked_tier):
    tier = tmp_path / "memory"
    if linked_tier:
        ordinary = tmp_path / "ordinary"
        ordinary.mkdir()
        (ordinary / "rules.md").write_text("fixture rule")
        tier.symlink_to(ordinary, target_is_directory=True)
    else:
        tier.mkdir()
        ordinary = tmp_path / "ordinary.md"
        ordinary.write_text("fixture rule")
        (tier / "rules.md").symlink_to(ordinary)

    store = GlobalMemoryStore(root=tier)
    monkeypatch.setattr(memory_adapter, "GlobalMemoryStore", lambda: store)
    monkeypatch.setattr(launch_memory, "get_user_settings", lambda _scope: SimpleNamespace(memory_enabled=True))
    assert launch_memory.FactoryLaunchMemory().compose(project_path=None) == ""
    with pytest.raises(OSError):
        store.read_checked(MemorySlot.RULES)


@pytest.mark.skipif(os.name == "nt", reason="Backslash is a valid POSIX filename character")
def test_adopted_project_spelling_preserves_slot_read_semantics(tmp_path):
    project = tmp_path / r"design\notes"
    store = ProjectMemoryStore(project)
    store.root.mkdir(parents=True)
    with memory_tier_folder(directory=store.root, project_key=str(uuid4())) as folder:
        assert folder.path == store.root
    assert store.read_checked(MemorySlot.RULES) == (False, "")
    data = b"one\r\r\ntwo\rthree\r\n"
    (store.root / "rules.md").write_bytes(data)
    assert store.read(MemorySlot.RULES) == "one\ntwo\nthree\n"
    assert store.read_checked(MemorySlot.RULES) == (True, "one\r\ntwo\rthree\r\n")
    assert store.read_version_bytes(slot=MemorySlot.RULES, limit=len(data)) == data
    with pytest.raises(ValueError):
        store.read_version_bytes(slot=MemorySlot.RULES, limit=len(data) - 1)
