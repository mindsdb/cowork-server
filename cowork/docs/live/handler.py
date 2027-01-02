"""The ``doc.*`` messages an editor sends over the realtime connection.

    doc.open   {doc, clientId, rev, hash, token?}   subscribe, or go on from a doc read again
    doc.ops    {doc, seq, baseRev, baseHash, tab, ops}
    doc.cursor {doc, cursor}                        where the caret is: {rev, block, field, anchor, head}, or null
    doc.lock   {doc, blocks}                        all the blocks this editor's agent has in hand
    doc.close  {doc}

It hears ``doc.opened``, ``doc.changes``, ``doc.refused`` {seq, code, message},
``doc.reload``, ``doc.published``, ``doc.presence`` {people} and ``doc.closed`` {reason}.
An edit has no answer of its own when it is saved: it comes back among the changes,
marked ``own``. ``doc.cursor`` and ``doc.lock`` have none at all.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import weakref
from collections import deque
from collections.abc import Coroutine
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, ValidationError

from cowork.db.scoped import scope_from_principal
from cowork.docs.changelog import State, get_changelog
from cowork.docs.model import DocError
from cowork.docs.ops import MAX_OPS
from cowork.docs.service import ops_change
from cowork.docs.writer import Edit, submit
from cowork.realtime.connection import Connection
from cowork.realtime.tickets import TicketStoreUnavailable

from .subscription import Subscription
from .tokens import get_token_store

logger = logging.getLogger(__name__)

# Of one connection, in a second. An editor sends an edit when the last one is answered.
MAX_MESSAGES_PER_S = 20
MAX_DOCS = 16
# Messages of one connection being answered; the rest are dropped.
MAX_AT_WORK = 40
# Of one connection, in a second, apart from the rest; more are dropped. An editor sends 10 at most.
MAX_CURSORS_PER_S = 20
MAX_LOCKED = 500


class _Open(BaseModel):
    doc: str
    clientId: str = Field(min_length=1, max_length=100)
    rev: int = Field(ge=0)
    hash: str = Field(min_length=1, max_length=64)
    token: str | None = Field(default=None, max_length=200)


class _Ops(BaseModel):
    doc: str
    seq: int = Field(ge=1)
    baseRev: int = Field(ge=0)
    baseHash: str = Field(min_length=1, max_length=64)
    tab: str | None = Field(default=None, max_length=100)
    ops: list[dict[str, Any]] = Field(min_length=1, max_length=MAX_OPS)


_BlockId = Annotated[str, Field(min_length=1, max_length=100)]


class _Cursor(BaseModel):
    """``field``: the text the caret is in, ``anchor`` and ``head`` offsets in it; None for the block as a whole."""

    rev: int = Field(ge=0)
    block: _BlockId
    field: Literal["text", "title"] | None = None
    anchor: int = Field(default=0, ge=0, le=10_000_000)
    head: int = Field(default=0, ge=0, le=10_000_000)


class _Moved(BaseModel):
    cursor: _Cursor | None


class _Lock(BaseModel):
    blocks: list[_BlockId] = Field(max_length=MAX_LOCKED)


class _Session:
    """The docs one connection has open."""

    def __init__(self) -> None:
        self._docs: dict[str, Subscription] = {}
        self._recent: deque[float] = deque(maxlen=MAX_MESSAGES_PER_S)
        self._cursors: deque[float] = deque(maxlen=MAX_CURSORS_PER_S)
        self._tasks: dict[asyncio.Task[None], str | None] = {}  # and the doc a task opens

    def handle(self, connection: Connection, message: dict[str, Any]) -> None:
        kind, doc = message["type"], message.get("doc")
        if not isinstance(doc, str) or not doc.isascii() or len(doc) > 100:
            return
        if kind == "doc.close":
            self._leave(doc, opening=True)
        elif kind in ("doc.cursor", "doc.lock"):
            self._show(self._docs.get(doc), kind, message)
        elif len(self._tasks) >= MAX_AT_WORK:
            return  # it sends without reading the answers
        elif kind == "doc.open":
            self._start(self._open(connection, doc, message), opens=doc)
        elif kind == "doc.ops":
            # Whether it is taken is settled here: leaving may end the subscription before the task starts.
            sub = self._docs.get(doc)
            self._start(self._ops(connection, sub if sub is not None and sub.live else None, doc, message))

    def over(self) -> None:
        for doc in {*self._docs, *filter(None, self._tasks.values())}:
            self._leave(doc, opening=True)

    def _leave(self, doc: str, *, opening: bool = False) -> None:
        """End the doc's subscription and, with ``opening``, the one on its way."""
        sub = self._docs.pop(doc, None)
        if sub is not None:
            sub.stop()
        for task in [t for t, opens in self._tasks.items() if opening and opens == doc]:
            task.cancel()

    def _start(self, work: Coroutine[Any, Any, None], *, opens: str | None = None) -> None:
        # An edit's task outlives the connection: an edit taken is saved all the same.
        task = asyncio.get_running_loop().create_task(work)
        self._tasks[task] = opens
        task.add_done_callback(lambda done: self._tasks.pop(done, None))

    def _show(self, sub: Subscription | None, kind: str, message: dict[str, Any]) -> None:
        if sub is None or not sub.live or _too_fast(self._cursors):
            return
        try:
            if kind == "doc.lock":
                sub.show(locked=_Lock.model_validate(message).blocks)
            else:
                moved = _Moved.model_validate(message)
                sub.show(cursor=moved.cursor and moved.cursor.model_dump())
        except ValidationError:
            return  # nothing of the doc's is lost with it

    async def _open(self, connection: Connection, doc: str, message: dict[str, Any]) -> None:
        reason = await self._opened(connection, doc, message)
        if reason is not None:
            self._leave(doc)  # after doc.closed the client hears nothing more of the doc
            await connection.send_json({"type": "doc.closed", "doc": doc, "reason": reason})

    async def _opened(self, connection: Connection, doc: str, message: dict[str, Any]) -> str | None:
        """Subscribe; the subscription answers. Or why not."""
        if _too_fast(self._recent):
            return "rate_limited"
        try:
            given = _Open.model_validate(message)
        except ValidationError:
            return "bad_message"
        if get_changelog() is None:
            return "off"
        claims = None
        if given.token is not None:
            try:
                claims = await get_token_store().take(given.token)
            except TicketStoreUnavailable:
                return "busy"
        state = State(given.rev, given.hash)
        sub = self._docs.get(doc)
        if sub is not None and not (sub.live and sub.client_id == given.clientId):
            self._leave(doc)
            sub = None
        if claims is None:
            if sub is None:
                return "expired" if given.token is None else "token"
            sub.enter(state)
            return None
        scope = scope_from_principal(connection.principal)
        if (claims.user_id, claims.org_id, claims.artifact_id) != (scope.user_id, scope.org_id, doc):
            return "token"
        if sub is not None and str(sub.folder) == claims.folder:
            sub.renew(claims, state)
            return None
        for ended in [d for d, s in self._docs.items() if d == doc or not s.live]:
            self._leave(ended)
        if len(self._docs) >= MAX_DOCS:
            return "too_many"
        self._docs[doc] = Subscription(connection, claims, given.clientId, state)
        return None

    async def _ops(self, connection: Connection, sub: Subscription | None, doc: str, message: dict[str, Any]) -> None:
        seq = message.get("seq")
        if not isinstance(seq, int) or isinstance(seq, bool):
            return
        if _too_fast(self._recent):
            refused: DocError | None = DocError("rate_limited", "too many edits at once; try again in a moment.")
        elif sub is None:
            await connection.send_json({"type": "doc.closed", "doc": doc, "reason": "expired"})
            return
        else:
            refused = await self._edit(sub, message)
            if self._docs.get(doc) is not sub or not sub.live:
                return  # doc.closed was the last word; the next doc.opened tells whether it is saved
        if refused is not None:
            await connection.send_json({
                "type": "doc.refused", "doc": doc, "seq": seq, "code": refused.code, "message": refused.message})

    async def _edit(self, sub: Subscription, message: dict[str, Any]) -> DocError | None:
        """Save an edit; the subscription shows it. Or why it is refused."""
        if not sub.claims.can_edit:
            return DocError("forbidden", "only the doc's owner and editors can edit it.")
        try:
            given = _Ops.model_validate(message)
        except ValidationError:
            return DocError("bad_op", f"an edit has a base and 1 to {MAX_OPS} operations.")
        try:
            json.dumps(message, ensure_ascii=False).encode()
        except UnicodeEncodeError:
            return DocError("bad_op", "the edit holds half of a character.")
        undo = sub.sent(given.seq)
        if undo is None:
            return None  # sent twice; the stream shows the first
        base, client_id, user_id = State(given.baseRev, given.baseHash), sub.client_id, sub.scope.user_id
        try:
            written = await submit(sub.folder, Edit(
                ops_change(given.ops, tab=given.tab, by="user", base=base, user_id=user_id, client_id=client_id),
                by="user", scope=sub.scope, client_id=client_id, seq=given.seq, base=base,
                project_id=sub.claims.project_id))
        except DocError as err:
            sub.refused(given.seq)
            return err
        except Exception:
            sub.refused(given.seq)
            logger.exception("doc edit failed", extra={"event": "doc_live_failed", "artifact_slug": sub.folder.name})
            return DocError("failed", "the edit could not be saved.")
        undo.set_result((written.result or {}).get("undo"))
        return None


def _too_fast(recent: deque[float]) -> bool:
    """Whether ``recent`` has as many as it holds within the last second; notes one more if not."""
    now = time.monotonic()
    if len(recent) == recent.maxlen and recent[0] > now - 1.0:
        return True
    recent.append(now)
    return False


_sessions: weakref.WeakKeyDictionary[Connection, _Session] = weakref.WeakKeyDictionary()


def handle(connection: Connection, message: dict[str, Any]) -> None:
    session = _sessions.get(connection)
    if session is None:
        session = _sessions[connection] = _Session()
    session.handle(connection, message)


def closed(connection: Connection) -> None:
    session = _sessions.pop(connection, None)
    if session is not None:
        session.over()


__all__ = ["closed", "handle"]
