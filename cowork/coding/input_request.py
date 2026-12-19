"""A pending engine reply owned by the connection that asked for it."""
from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass


@dataclass(frozen=True)
class InputRequest[T]:
    future: Future[T]
    abandon: Callable[[], None] = lambda: None
    withdraw: Callable[[], None] = lambda: None

    @classmethod
    def answered(cls, *, result: T) -> InputRequest[T]:
        future: Future[T] = Future()
        future.set_result(result)
        return cls(future=future)
