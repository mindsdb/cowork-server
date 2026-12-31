"""One writer per doc and process: edits wait in memory and land in batches.

Everyone who edits a doc, the person's editor and the agent alike, awaits
``submit``. The doc's writer takes what has gathered, applies it under the
doc's lock with one file write (``store.mutate_batch``), tells the editors, the
chat and the publisher (``sync.after_batch``) and then answers each edit. It
rests between batches so that another replica gets the lock.

The queue is in memory on purpose: whoever sent an edit keeps it until it is
answered and sends it again after a crash. An edit taken is never dropped
because its sender went away.

The page (doc.html) is not part of a write. The writer renders it once the
edits pause, and whoever is about to use it renders it first
(``service.refresh_page``).
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import time
import weakref
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

from cowork.db.scoped import TenantScope
from cowork.db.units import FilesystemBusy, run_efs
from cowork.services.publish_approval import PublishApproval

from . import applied, sync
from .changelog import State, get_changelog
from .hub import doc_topic
from .model import Doc, DocError
from .rebase import Trail
from .service import refresh_page
from .store import LOG_BUDGET_S, Write, Wrote, mutate_batch

logger = logging.getLogger(__name__)

MAX_BATCH = 100
MAX_QUEUED = 500
# A batch stops taking edits after this long, well inside the lock's 30 seconds.
BATCH_BUDGET_S = 1.0
# Longer than the lock's 50 ms poll, so a waiting replica gets its turn.
PAUSE_S = 0.075
PAGE_QUIET_S = 1.0
PAGE_MAX_S = 5.0
IDLE_S = 60.0
# Inside the wait for the scratchpad closes, together with the publish worker's stop (cowork.server).
STOP_BUDGET_S = 2.0
# Of that, what a batch already holding the lock has to finish in.
STOP_MARGIN_S = 0.5
# And what of that the log may take.
STOP_LOG_BUDGET_S = 0.25

_BUSY = "the doc couldn't be saved right now; try again in a moment."


@dataclass(eq=False)
class Edit:
    """One edit as its sender gives it. ``change`` is what ``store.Write`` takes.

    ``client_id`` and ``seq`` number a client's edits, so one sent twice lands
    once. Only the last number is kept: a client sends its next edit once this
    one is answered, or an edit refused as busy would later pass for a saved one.
    ``base`` is the doc the client made it on. ``on_written`` runs in a worker
    thread after the write and before this edit's answer, in the sender's context.
    """

    change: Callable[[Doc, Trail], tuple[Doc, dict[str, Any] | None]]
    by: str
    scope: TenantScope
    client_id: str | None = None
    seq: int | None = None
    base: State | None = None
    turn: str | None = None
    own_version: dict[str, Any] | None = None
    conversation_id: str | None = None
    project_id: str | None = None
    on_written: Callable[[], None] | None = None
    # What a person allowed the republish that follows a Factory agent's edit to do.
    approval: PublishApproval | None = None
    # What ``store.Write`` takes: the shared page waits for the person's next publish.
    waits: bool = False


class Written(NamedTuple):
    """An edit's answer. ``before`` and ``doc`` are the doc around this edit alone;
    ``latest`` is the doc after the whole batch, as the file holds it. ``again``:
    the doc already held this edit, and ``rev`` is the one it was written as."""

    before: Doc
    doc: Doc
    latest: Doc
    result: dict[str, Any] | None
    rev: int
    again: bool = False


class _AlreadyApplied(Exception):
    def __init__(self, doc: Doc, rev: int) -> None:
        super().__init__(rev)
        self.doc = doc
        self.rev = rev


@dataclass(eq=False)
class _Queued:
    edit: Edit
    answer: asyncio.Future
    context: contextvars.Context = field(default_factory=contextvars.copy_context)


def _once(edit: Edit) -> Callable[[Doc, Trail], tuple[Doc, dict[str, Any] | None]]:
    """``edit.change``, passed over when the doc already holds this edit."""
    seq, client_id = edit.seq, edit.client_id
    if seq is None or client_id is None:
        return edit.change

    def change(current: Doc, trail: Trail) -> tuple[Doc, dict[str, Any] | None]:
        held = applied.last(current, edit.scope.user_id, client_id)
        if held is not None and seq <= held.seq:
            raise _AlreadyApplied(current, held.rev)
        if held is None and edit.base is not None and edit.base.rev < applied.evicted_rev(current):
            raise DocError("unknown", "this edit may already be in the doc; read the doc again.")
        new_doc, result = edit.change(current, trail)
        if new_doc is not current:
            applied.record(new_doc, edit.scope.user_id, client_id, seq=seq, rev=new_doc["rev"])
        return new_doc, result

    return change


def _blocks(result: dict[str, Any] | None) -> set[str]:
    return {i for part in ("touched", "removed") for ids in (result or {}).get(part, {}).values() for i in ids}


def _frame(doc: Doc) -> Any:
    """What an edit can change besides blocks: the title, the theme and the list of tabs."""
    return doc["title"], doc.get("theme"), [(t["id"], t["title"]) for t in doc["tabs"]]


def _client(edit: Edit) -> tuple[str | None, str | None]:
    """A client is a person's: two people's clients may share a name."""
    return edit.scope.user_id, edit.client_id


def _changed_after(n: int, batch: list[tuple[Edit, Wrote]]) -> bool:
    """Whether a later edit of someone else in the batch changed what edit ``n`` did."""
    edit, wrote = batch[n]
    mine = _blocks(wrote.result)
    added = {t["id"] for t in wrote.doc["tabs"]} - {t["id"] for t in wrote.before["tabs"]}
    for later, theirs in batch[n + 1:]:
        if later.client_id is not None and _client(later) == _client(edit):
            continue
        # An edit that names no block (a restore, say) may have changed anything.
        blocks = _blocks(theirs.result)
        if not blocks or blocks & mine or _frame(theirs.before) != _frame(theirs.doc):
            return True
        # Undoing an added tab deletes it, with whatever was written into it since.
        if any(added & (theirs.result or {}).get(part, {}).keys() for part in ("touched", "removed")):
            return True
    return False


class DocWriter:
    def __init__(self, folder: Path, forget: Callable[[], None]) -> None:
        self._folder = folder
        self._forget = forget
        self._share = f"doc:{folder.name}"
        self._queue: list[_Queued] = []
        self._wake = asyncio.Event()
        self._task: asyncio.Task | None = None
        self._scope: TenantScope | None = None
        self._page_since: float | None = None  # when the page first fell behind the doc
        self._page_due = 0.0
        self._lock_released: float | None = None  # when a batch or a page render last let the lock go
        self._stop_at: float | None = None

    async def submit(self, edit: Edit) -> Written:
        if len(self._queue) >= MAX_QUEUED:
            raise DocError("busy", _BUSY)
        queued = _Queued(edit, asyncio.get_running_loop().create_future())
        # Retrieved here too: the sender may be gone when an error is set.
        queued.answer.add_done_callback(lambda f: f.cancelled() or f.exception())
        self._queue.append(queued)
        self._start(edit.scope)
        return await asyncio.shield(queued.answer)

    def page_behind(self, scope: TenantScope) -> None:
        """The page is older than the doc: render it soon."""
        self._mark_page()
        self._start(scope)

    def stop(self, deadline: float) -> asyncio.Task | None:
        """Write what is queued and end, waiting for the lock no later than
        ``deadline`` (time.monotonic()). Returns the task to wait for."""
        self._stop_at = deadline
        self._wake.set()
        return self._task

    def _out_of_time(self) -> bool:
        return self._stop_at is not None and time.monotonic() >= self._stop_at

    def _refuse_queued(self) -> None:
        left, self._queue = self._queue, []
        if left:
            logger.warning("doc edits left unwritten", extra={
                "event": "doc_edits_dropped", "artifact_slug": self._folder.name, "count": len(left)})
        for queued in left:
            if not queued.answer.done():
                queued.answer.set_exception(DocError("busy", _BUSY))

    def _start(self, scope: TenantScope) -> None:
        self._scope = scope
        self._wake.set()
        if self._task is None or self._task.done():
            # An empty context: the writer outlives the request or turn that started it,
            # and must not carry that one's settings or log ids into everyone else's edits.
            self._task = asyncio.get_running_loop().create_task(
                self._run(), name=f"doc-writer:{self._folder.name}", context=contextvars.Context())

    def _mark_page(self) -> None:
        now = time.monotonic()
        if self._page_since is None:
            self._page_since = now
        self._page_due = min(now + PAGE_QUIET_S, self._page_since + PAGE_MAX_S)

    async def _run(self) -> None:
        try:
            await self._serve()
        except BaseException:
            # Cancelled or broken, wherever it was: nothing else would answer what is queued.
            self._refuse_queued()
            raise

    async def _serve(self) -> None:
        idle_since = time.monotonic()
        while True:
            if self._stop_at is not None and (not self._queue or self._out_of_time()):
                self._refuse_queued()
                return
            if self._stop_at is None and self._page_since is not None and time.monotonic() >= self._page_due:
                await self._render_page()
            if self._queue:
                # Senders that wait for each answer leave the queue empty between their
                # edits, so the rest is counted from the last hold of the lock, not from the queue.
                if self._stop_at is None and self._lock_released is not None:
                    await asyncio.sleep(max(0.0, self._lock_released + PAUSE_S - time.monotonic()))
                await self._write(self._queue[:MAX_BATCH])
                self._lock_released = idle_since = time.monotonic()
                continue
            if self._stop_at is not None:
                continue
            until = self._page_due if self._page_since is not None else idle_since + IDLE_S
            self._wake.clear()
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=max(0.0, until - time.monotonic()))
            except asyncio.TimeoutError:
                if self._page_since is None and not self._queue:
                    # No await from the check to here, so no edit slips in between.
                    self._task = None
                    self._forget()
                    return

    async def _render_page(self) -> None:
        self._page_since = None
        try:
            await run_efs(partial(refresh_page, self._folder, give_up=self._out_of_time), scope=self._scope, share_as=self._share)
        except (DocError, FilesystemBusy) as exc:
            if getattr(exc, "code", "busy") == "busy":
                self._mark_page()
        except Exception:  # noqa: BLE001 - the page is made again after the next edit or open
            logger.warning("could not render a doc's page", exc_info=True, extra={"artifact_slug": self._folder.name})
        finally:
            self._lock_released = time.monotonic()

    async def _write(self, batch: list[_Queued]) -> None:
        """Write one batch, take what had time off the queue, and answer it."""
        started = time.monotonic()
        outcomes: list[Any]
        try:
            outcomes = await run_efs(partial(self._write_in_thread, batch), scope=batch[0].edit.scope,
                                     share_as=self._share)
        except FilesystemBusy as exc:
            logger.warning("Doc edits refused: no shared file store slot freed in time", extra={
                "event": "filesystem_busy", "limiter": exc.limiter, "share": exc.share,
                "artifact_slug": self._folder.name, "count": len(batch)})
            outcomes = [DocError("busy", _BUSY) for _ in batch]
        except Exception as exc:  # noqa: BLE001 - nothing was written; every sender hears why
            outcomes = [exc] * len(batch)
        except BaseException:
            # Cancelled: the thread may still save these, so they are never written again.
            del self._queue[:len(batch)]
            for queued in batch:
                if not queued.answer.done():
                    queued.answer.set_exception(RuntimeError("the doc's writer stopped; the edit may be saved"))
            raise
        del self._queue[:len(outcomes)]
        written = [(q.edit, o) for q, o in zip(batch, outcomes, strict=False)
                   if isinstance(o, Wrote) and o.doc is not o.before]
        latest = written[-1][1].doc if written else None
        if latest is not None:
            self._mark_page()
            # Before the answers: an editor passes over an event no newer than the answer it
            # has, and only the event says which blocks the agent changed in the same batch.
            try:
                sync.after_batch(self._folder, latest, written)
            except Exception:  # noqa: BLE001 - the edits are saved
                logger.warning("could not announce a doc's edits", exc_info=True,
                               extra={"artifact_slug": self._folder.name})
        follow_ups = [q for q, o in zip(batch, outcomes, strict=False)
                      if isinstance(o, Wrote) and q.edit.on_written is not None]
        self._answer(batch, outcomes, written, latest, but=follow_ups)
        if follow_ups:
            # Apart from the write: recording an agent's turn takes the doc's lock again,
            # and the people in its batch don't wait for that.
            try:
                await run_efs(partial(self._follow_up, follow_ups), scope=follow_ups[0].edit.scope, deadline=False,
                              share_as=self._share)
            except Exception:  # noqa: BLE001 - the edits are saved, and others may be queued
                logger.warning("what follows a batch of doc edits could not run", exc_info=True,
                               extra={"artifact_slug": self._folder.name})
            finally:
                self._answer(batch, outcomes, written, latest)
        refused = [o.code if isinstance(o, DocError) else type(o).__name__ for o in outcomes
                   if isinstance(o, Exception) and not isinstance(o, _AlreadyApplied)]
        # A batch refused whole as busy saved nothing, so it shows where logs start at WARNING.
        all_busy = len(refused) == len(outcomes) and set(refused) == {"busy"}
        logger.log(logging.WARNING if all_busy else logging.INFO, "doc batch", extra={
            "event": "doc_batch", "artifact_slug": self._folder.name, "count": len(outcomes),
            "failed_count": len(refused), "reason": ",".join(sorted(set(refused))) or None,
            "duration_ms": int((time.monotonic() - started) * 1000)})

    def _write_in_thread(self, batch: list[_Queued]) -> list[Wrote | Exception]:
        writes = [Write(_once(q.edit), q.edit.by, q.edit.turn, q.edit.scope.user_id, q.edit.own_version,
                        q.edit.client_id, q.edit.seq, q.edit.waits)
                  for q in batch]
        return mutate_batch(self._folder, writes, budget_s=BATCH_BUDGET_S, give_up=self._out_of_time,
                            log=get_changelog(),
                            log_budget_s=LOG_BUDGET_S if self._stop_at is None else STOP_LOG_BUDGET_S)

    def _follow_up(self, written: list[_Queued]) -> None:
        for queued in written:
            if queued.edit.on_written is None:
                continue
            try:
                queued.context.run(queued.edit.on_written)
            except Exception:  # noqa: BLE001 - the write already landed
                logger.warning("what follows a doc edit failed", exc_info=True,
                               extra={"artifact_slug": self._folder.name})

    @staticmethod
    def _answer(batch: list[_Queued], outcomes: list[Any], written: list[tuple[Edit, Wrote]],
                latest: Doc | None, *, but: Sequence[_Queued] = ()) -> None:
        """Answer each of ``batch`` that has no answer yet, except ``but``."""
        position = {id(edit): n for n, (edit, _wrote) in enumerate(written)}
        for queued, outcome in zip(batch, outcomes, strict=False):
            if queued.answer.done() or queued in but:
                continue
            if isinstance(outcome, _AlreadyApplied):
                doc = latest or outcome.doc
                queued.answer.set_result(Written(doc, doc, doc, None, outcome.rev, again=True))
            elif isinstance(outcome, Exception):
                queued.answer.set_exception(outcome)
            else:
                result = outcome.result
                n = position.get(id(queued.edit))
                if (n is not None and result and "undo" in result and queued.edit.base is None
                        and _changed_after(n, written)):
                    # The sender would take the batch's doc for its own edit's, and
                    # undoing would take the later change with it. One that names its
                    # base carries the undo over later edits instead.
                    result = {k: v for k, v in result.items() if k != "undo"}
                queued.answer.set_result(
                    Written(outcome.before, outcome.doc, latest or outcome.doc, result, outcome.doc["rev"]))


# One set per event loop: a writer's futures belong to the loop that made it.
_writers: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[str, DocWriter]] = weakref.WeakKeyDictionary()


def _writer(folder: Path) -> DocWriter:
    writers = _writers.setdefault(asyncio.get_running_loop(), {})
    key = doc_topic(folder)
    writer = writers.get(key)
    if writer is None:
        writer = writers[key] = DocWriter(Path(folder), forget=lambda: writers.pop(key, None))
    return writer


async def submit(folder: Path, edit: Edit) -> Written:
    """Apply ``edit`` to the doc in ``folder``; returns once it is saved. Raises DocError
    when it is refused. The sender's permission is the caller's to check first."""
    return await _writer(folder).submit(edit)


def page_behind(folder: Path, *, scope: TenantScope) -> None:
    """Render the doc's page soon: it is older than the doc."""
    _writer(folder).page_behind(scope)


async def stop(*, timeout: float = STOP_BUDGET_S) -> None:
    """Shutdown, within ``timeout``: write what is queued, and tell the rest it wasn't
    saved. A page left behind is made again when the doc is next opened or published."""
    writers = _writers.pop(asyncio.get_running_loop(), {})
    give_up_at = time.monotonic() + max(0.0, timeout - STOP_MARGIN_S)
    tasks = [t for w in writers.values() if (t := w.stop(give_up_at)) is not None]
    if not tasks:
        return
    # Not cancelled past the timeout: the write in its thread would land
    # with nobody left to answer or announce it.
    _done, slow = await asyncio.wait(tasks, timeout=timeout)
    if slow:
        logger.warning("doc writers still writing at shutdown", extra={
            "event": "doc_writers_unfinished", "count": len(slow)})


__all__ = ["Edit", "Written", "page_behind", "stop", "submit"]
