"""The Library watcher's helper process: it opens the native watch and prints
each batch of changes as one line.

``cowork.factory.library_watch_runner`` starts it, as
``python -m cowork.factory.library_watch_child``, and says why. The helper
reads one ``WatchRequest`` line from standard input, then writes one
``WatchBatch`` line for each batch watchfiles yields, an empty one at every
timeout included. A watch that can't open writes one ``WatchFailure`` line
and exits 1. The helper ends when the runner ends it, or at its next line
once nothing reads its output any more, as after the sidecar died.

It imports nothing of cowork's but this module, so it starts fast.
"""

from __future__ import annotations

import os
import sys
from typing import Annotated, BinaryIO, Literal

from pydantic import BaseModel, Field, TypeAdapter
from watchfiles import watch


class WatchRequest(BaseModel):
    """What the helper watches, and watchfiles' own options for it."""

    paths: list[str]
    recursive: bool
    force_polling: bool
    debounce: int
    step: int
    rust_timeout: int
    yield_on_timeout: bool
    ignore_permission_denied: bool


class WatchBatch(BaseModel):
    """One batch of changes: each as watchfiles' ``Change`` number and the path."""

    kind: Literal["batch"] = "batch"
    changes: list[tuple[int, str]]


class WatchFailure(BaseModel):
    """The exception that ended the watch, by its class's name, and whether
    it is an ``OSError``."""

    kind: Literal["failure"] = "failure"
    error_class: str
    os_error: bool


WATCH_LINE: TypeAdapter[WatchBatch | WatchFailure] = TypeAdapter(
    Annotated[WatchBatch | WatchFailure, Field(discriminator="kind")],
)


def _well_formed(*, path: str) -> str:
    """The path as text JSON can carry. A name that isn't Unicode reaches
    Python with lone surrogates, which the JSON writer refuses. No page's
    stored path holds one, so its replacement matches no page either."""
    return path.encode("utf-8", "surrogateescape").decode("utf-8", "replace")


def _write(*, output: BinaryIO, line: WatchBatch | WatchFailure) -> None:
    output.write(line.model_dump_json().encode("utf-8") + b"\n")
    output.flush()


def _discard_output() -> None:
    """Point standard output at the null device, so the interpreter's flush
    at exit doesn't fail on the pipe nothing reads."""
    os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())


def _report(*, request: WatchRequest, output: BinaryIO) -> int:
    try:
        for changes in watch(
            *request.paths, recursive=request.recursive, watch_filter=None, force_polling=request.force_polling,
            debounce=request.debounce, step=request.step, rust_timeout=request.rust_timeout,
            yield_on_timeout=request.yield_on_timeout, raise_interrupt=False,
            ignore_permission_denied=request.ignore_permission_denied,
        ):
            _write(output=output, line=WatchBatch(
                changes=[(int(change), _well_formed(path=path)) for change, path in changes],
            ))
    except Exception as error:
        _write(output=output, line=WatchFailure(error_class=type(error).__name__, os_error=isinstance(error, OSError)))
        return 1
    return 0


def main() -> int:
    request = WatchRequest.model_validate_json(sys.stdin.buffer.readline())
    try:
        return _report(request=request, output=sys.stdout.buffer)
    except BrokenPipeError:
        # Nothing reads the output any more.
        _discard_output()
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
