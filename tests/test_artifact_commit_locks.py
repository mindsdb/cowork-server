"""Commits of one staged artifact never overlap, and a long one keeps its lock."""
from __future__ import annotations

import os
import threading
import time

import anyio
import pytest

from cowork.db import units
from cowork.db.scoped import LOCAL_SCOPE
from cowork.services import artifact_commit_locks
from cowork.services.artifact_commit_locks import SlugBusy, held_slug
from cowork.services.artifact_lock import artifact_lock


def test_a_second_commit_of_the_same_slug_is_refused_without_waiting():
    with held_slug("c1", "report", wait_s=0):
        with pytest.raises(SlugBusy):
            with held_slug("c1", "report", wait_s=0):
                pass
        with held_slug("c2", "report", wait_s=0):
            pass
        with held_slug("c1", "chart", wait_s=0):
            pass


def test_the_turn_end_waits_for_a_running_commit():
    order: list[str] = []
    started, release = threading.Event(), threading.Event()

    def running():
        with held_slug("c1", "report", wait_s=0):
            order.append("mid-turn")
            started.set()
            release.wait(5)

    def turn_end():
        with held_slug("c1", "report", wait_s=5):
            order.append("turn end")

    first = threading.Thread(target=running)
    first.start()
    started.wait(5)
    second = threading.Thread(target=turn_end)
    second.start()
    time.sleep(0.1)
    assert order == ["mid-turn"]
    release.set()
    first.join(5)
    second.join(5)
    assert order == ["mid-turn", "turn end"]


def test_locks_are_forgotten_once_nobody_holds_them():
    with held_slug("c9", "report", wait_s=0):
        pass
    assert ("c9", "report") not in artifact_commit_locks._locks


def test_a_held_artifact_lock_can_be_refreshed(tmp_path):
    folder = tmp_path / "report"
    folder.mkdir()

    with artifact_lock(folder) as refresh:
        lock = folder / ".revisions" / ".lock"
        os.utime(lock, (1, 1))
        refresh()
        assert lock.stat().st_mtime > 1000


async def test_run_efs_gives_up_after_its_slot_wait(monkeypatch):
    limiter = anyio.CapacityLimiter(1)
    await limiter.acquire()
    monkeypatch.setattr(units, "_efs_slots", lambda: limiter)
    started = time.monotonic()
    try:
        with pytest.raises(units.FilesystemBusy):
            await units.run_efs(lambda: 1, scope=LOCAL_SCOPE, slot_wait_s=0.2)
    finally:
        limiter.release()
    assert time.monotonic() - started < 2
