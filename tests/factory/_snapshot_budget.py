"""Time a write and the snapshot read after it, apart.

A budget test that only times the whole window can't tell a slow write from
a slow read, or either from a window that waited. ``time_window`` times the
write and the read apart, beside the CPU time the process spent on them.
"""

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

    @property
    def seconds(self) -> float:
        return self.write_seconds + self.read_seconds

    def properties(self, *, name: str) -> dict[str, float]:
        """JUnit properties, under ``name`` and its split, so CI artifacts keep every window."""
        return {
            f"{name}_seconds": self.seconds,
            f"{name}_write_seconds": self.write_seconds,
            f"{name}_read_seconds": self.read_seconds,
            f"{name}_cpu_seconds": self.cpu_seconds,
        }

    def describe(self) -> str:
        return (
            f"{self.seconds:.3f} s: write {self.write_seconds:.3f} s, read {self.read_seconds:.3f} s, "
            f"CPU {self.cpu_seconds:.3f} s"
        )


def time_window[W, R](*, write: Callable[[], W], read: Callable[[], R]) -> tuple[W, R, WindowSplit]:
    """Run ``write`` and then ``read``, and return both results with the window's split."""
    cpu_started = process_time()
    started = perf_counter()
    written = write()
    wrote = perf_counter()
    state = read()
    ended = perf_counter()
    split = WindowSplit(
        write_seconds=wrote - started, read_seconds=ended - wrote, cpu_seconds=process_time() - cpu_started,
    )
    return written, state, split
