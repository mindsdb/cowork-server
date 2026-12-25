"""Provider lookups that a click waits on for a few seconds at most."""

import threading
from collections.abc import Callable
from concurrent.futures import Future
from contextvars import copy_context


def start_lookup[T](*, look_up: Callable[[], T], name: str) -> Future[T]:
    """Run ``look_up`` on a daemon thread. The caller waits on the answer with its own time limit. httpx's timeout
    bounds each request's connect and read but not its DNS lookup, so a lookup the caller stops waiting for can run
    on. A daemon thread can't hold up the sidecar's exit while it does. The thread keeps the caller's context, which
    names whom the Factory works for in org mode (``cowork.factory.caller``)."""
    answer: Future[T] = Future()

    def run() -> None:
        try:
            answer.set_result(look_up())
        except Exception as error:
            answer.set_exception(error)

    threading.Thread(target=copy_context().run, args=(run,), name=name, daemon=True).start()
    return answer
