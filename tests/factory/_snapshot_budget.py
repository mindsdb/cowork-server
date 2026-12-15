"""Time a write and the snapshot read after it, and say where the time went.

A budget test that only times the whole window can't tell a slow query from
a pause the process took for something else. ``time_window`` times the write
and the read apart and records what else happened in the window: the CPU the
process spent, the garbage collector's pauses, and the modules imported for
the first time.
"""

import gc
import sys
from collections.abc import Callable
from time import perf_counter, process_time
from typing import NamedTuple


class WindowSplit(NamedTuple):
    """Where one write-then-read window spent its time."""

    write_seconds: float
    read_seconds: float
    #: CPU time of the whole process over the window, every thread included.
    #: Far below the wall time means the window waited: for a lock, the disk,
    #: or a CPU the runner gave to another process.
    cpu_seconds: float
    #: Wall time the garbage collector held the process, summed over every
    #: collection that ran in the window.
    gc_seconds: float
    #: Modules imported for the first time inside the window.
    imported: tuple[str, ...]

    @property
    def seconds(self) -> float:
        return self.write_seconds + self.read_seconds

    def properties(self, *, name: str) -> dict[str, float | str]:
        """JUnit properties, under ``name`` and its split, so CI artifacts keep every window."""
        return {
            f"{name}_seconds": self.seconds,
            f"{name}_write_seconds": self.write_seconds,
            f"{name}_read_seconds": self.read_seconds,
            f"{name}_cpu_seconds": self.cpu_seconds,
            f"{name}_gc_seconds": self.gc_seconds,
            f"{name}_imported": " ".join(self.imported),
        }

    def describe(self) -> str:
        imported = ", ".join(self.imported) or "none"
        return (
            f"{self.seconds:.3f} s: write {self.write_seconds:.3f} s, read {self.read_seconds:.3f} s, "
            f"CPU {self.cpu_seconds:.3f} s, GC {self.gc_seconds:.3f} s, first imports: {imported}"
        )


def time_window[W, R](*, write: Callable[[], W], read: Callable[[], R]) -> tuple[W, R, WindowSplit]:
    """Run ``write`` and then ``read``, and return both results with the window's split."""
    pauses: list[float] = []
    collecting: list[float] = []

    def on_gc(phase: str, info: dict) -> None:
        if phase == "start":
            collecting.append(perf_counter())
        elif collecting:
            pauses.append(perf_counter() - collecting.pop())

    before = set(sys.modules)
    gc.callbacks.append(on_gc)
    try:
        cpu_started = process_time()
        started = perf_counter()
        written = write()
        wrote = perf_counter()
        state = read()
        ended = perf_counter()
        cpu = process_time() - cpu_started
    finally:
        gc.callbacks.remove(on_gc)
    split = WindowSplit(
        write_seconds=wrote - started, read_seconds=ended - wrote, cpu_seconds=cpu,
        gc_seconds=sum(pauses), imported=tuple(sorted(set(sys.modules) - before)),
    )
    return written, state, split
