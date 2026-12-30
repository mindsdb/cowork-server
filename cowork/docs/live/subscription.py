"""One editor's subscription to one doc over a realtime connection.

It knows which state of the doc its editor has and sends the log's batches from
there on, each once and in order. When the log can't tell how the doc got where it
is, it sends ``doc.reload`` once and falls silent until the editor, having read the
doc again, opens it with the new state.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from collections.abc import Iterator
from functools import partial
from pathlib import Path
from typing import Any

from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import scope_from_principal
from cowork.db.units import FilesystemBusy, run_efs
from cowork.docs.changelog import MAX_BATCH_BYTES, Batch, ChangeLog, State, get_changelog
from cowork.docs.doc_diff import size
from cowork.docs.model import DocError
from cowork.docs.service import Changes, changes_since, last_seq, shown_to
from cowork.principal import Principal
from cowork.realtime.connection import Connection

from .presence import Person
from .tokens import LiveClaims
from .watch import live_doc

logger = logging.getLogger(__name__)

# How long the rights the token carries are taken as they were: whoever loses them edits and
# reads no longer than this. The editor asks again a minute before the end.
SUBSCRIPTION_S = 120.0
# An editor further behind than this reads the doc instead: that is no longer than the way there.
MAX_CATCH_UP_BYTES = 512 * 1024
BUSY_RETRY_S = 1.0


class Subscription:
    def __init__(self, connection: Connection, claims: LiveClaims, client_id: str, state: State) -> None:
        self.scope = scope_from_principal(connection.principal)
        self.folder = Path(claims.folder)
        self.state: State | None = None  # what the editor has; None while it has to read the doc
        self._connection = connection
        self._undo: dict[int, asyncio.Future[Any]] = {}  # by the number of an edit sent here and not shown yet
        self._wake = asyncio.Event()
        self._behind = False  # there may be batches to send
        self._check_file = False
        self._published = False
        self._people_changed = False
        self._people: list[Person] = []  # as the editor was last told
        self._person: Person = {"id": uuid.uuid4().hex, "userId": self.scope.user_id, "cursor": None, "locked": []}
        if name := _name(connection.principal):
            self._person["name"] = name
        self.client_id = client_id
        self._doc = live_doc(self.folder)
        self._doc.add(self)
        self.renew(claims, state)
        self._task = asyncio.get_running_loop().create_task(self._run(), name=f"doc-subscription:{self.folder.name}")

    # ------------------------------------------------------------ from the handler

    def renew(self, claims: LiveClaims, state: State) -> None:
        """New rights, for another SUBSCRIPTION_S."""
        self.claims = claims
        self._expires_at = time.monotonic() + SUBSCRIPTION_S
        self.show()
        self._people_changed = True  # whoever was there before hears no news
        self.enter(state)

    def show(self, **fields: Any) -> None:
        """Tell the others in the doc of this editor, with ``fields`` of it new. A reader isn't shown."""
        self._person = {**self._person, **fields}
        if self.claims.can_edit:
            self._doc.presence.put(self._person)
        else:
            self._doc.presence.drop(self._person["id"])

    def enter(self, state: State) -> None:
        """The editor has ``state`` and wants what came after it."""
        self._entering: State | None = state
        self.wake()

    @property
    def expired(self) -> bool:
        return time.monotonic() >= self._expires_at

    @property
    def live(self) -> bool:
        return not self._task.done() and not self.expired

    def sent(self, seq: int) -> asyncio.Future[Any] | None:
        """The editor's edit ``seq`` goes to the writer: where to put its undo. None while it is there already."""
        if seq in self._undo:
            return None
        self._undo[seq] = asyncio.get_running_loop().create_future()
        return self._undo[seq]

    def refused(self, seq: int) -> None:
        """That edit is not in the doc: its number is free again."""
        self._undo.pop(seq).set_result(None)

    def stop(self) -> None:
        self._task.cancel()
        self._leave()

    def _leave(self) -> None:
        self._doc.presence.drop(self._person["id"])
        self._doc.remove(self)

    # ------------------------------------------------------------ from the watch

    def wake(self, *, check_file: bool = False) -> None:
        """There may be something new. ``check_file``: the file isn't what the log ends with."""
        self._check_file = self._check_file or check_file
        self._behind = True
        self._wake.set()

    def published(self) -> None:
        self._published = True
        self._wake.set()

    def people_changed(self) -> None:
        self._people_changed = True
        self._wake.set()

    # ------------------------------------------------------------ sending

    async def _run(self) -> None:
        try:
            while not self.expired:
                self._wake.clear()
                entering, self._entering = self._entering, None
                if entering is not None:
                    await self._opened(entering)
                if self._behind:  # not when only a caret moved: it may take reading the log
                    self._behind = False
                    await self._catch_up()
                if self._published:
                    self._published = False
                    await self._send("doc.published")
                if self._people_changed:
                    self._people_changed = False
                    people = self._doc.presence.others(self.scope.user_id)
                    if people != self._people:
                        self._people = people
                        await self._send("doc.presence", people=people)
                try:
                    await asyncio.wait_for(self._wake.wait(), max(0.0, self._expires_at - time.monotonic()))
                except asyncio.TimeoutError:
                    pass
            await self._closed("expired")
        except DocError as err:
            await self._closed("gone" if err.code == "no_doc" else err.code)
        except Exception:
            logger.warning("doc subscription failed", exc_info=True, extra={
                "event": "doc_live_failed", "artifact_slug": self.folder.name})
            await self._closed("failed")

    async def _closed(self, reason: str) -> None:
        self._leave()
        await self._send("doc.closed", reason=reason)

    async def _send(self, kind: str, **fields: Any) -> None:
        await self._connection.send_json({"type": kind, "doc": self.claims.artifact_id, **fields})

    async def _opened(self, state: State) -> None:
        self.state = None
        saved = [seq for seq, answer in self._undo.items() if answer.done()]
        try:
            now = await self._by_the_file(state, at_most=MAX_CATCH_UP_BYTES)
        except FilesystemBusy:
            raise DocError("busy", "the doc couldn't be read right now; try again in a moment.") from None
        batches = now.batches
        shown = shown_to(batches or [], self.scope.user_id, self.client_id)
        await self._add_undo(shown)
        for seq in saved:  # the doc read here has them or has lost them: sent again, they go to the writer
            self._undo.pop(seq, None)
        await self._send(
            "doc.opened", projectId=self.claims.project_id, clientId=self.client_id, canEdit=self.claims.can_edit,
            expiresIn=int(self._expires_at - time.monotonic()),
            lastSeq=last_seq(now.doc, shown, self.scope.user_id, self.client_id),
            **({"reload": True} if batches is None else {"batches": shown}))
        if batches is None:
            self._lost("opened_too_far_behind")
        else:
            self.state = _end(batches) if batches else state

    def _lost(self, reason: str) -> None:
        self.state = None
        logger.info("doc subscription lost its place", extra={
            "event": "doc_reload", "artifact_slug": self.folder.name, "reason": reason})

    async def _catch_up(self) -> None:
        while self.state is not None:
            batches = await self._doc.after(self.state)
            if batches is None or (not batches and (self._check_file or self._doc.heard > self.state.rev)):
                self._check_file = False
                try:
                    batches = (await self._by_the_file(self.state)).batches
                except FilesystemBusy:
                    self._check_file = True
                    asyncio.get_running_loop().call_later(BUSY_RETRY_S, self.wake)
                    return
            if batches is None:
                self._lost("not_in_log")
                await self._send("doc.reload")
                return
            if not batches:
                return
            for part in _parts(batches):
                shown = shown_to(part, self.scope.user_id, self.client_id)
                await self._add_undo(shown)
                await self._send("doc.changes", batches=shown)
                self.state = _end(part)

    async def _by_the_file(self, state: State, *, at_most: int | None = None) -> Changes:
        """What came after ``state``, by the file and the log together; no batches when they
        are longer than ``at_most`` bytes."""
        log = get_changelog()
        if log is None:
            raise DocError("off", "editing together is off on this server.")
        now = await run_efs(partial(_since, self.folder, state, log, at_most), scope=self.scope)
        if now.batches and now.batches[-1]["hash"] == self._doc.ended:
            return now._replace(batches=None)  # they lead past the file to where it no longer is
        return now

    async def _add_undo(self, shown: list[Batch]) -> None:
        """Give the editor's own edits their undo, which only the writer's answer has. That
        answer is on its way when its batch is already in the log."""
        for edit in (e for b in shown for e in b["edits"] if e.get("own")):
            answer = self._undo.get(edit["seq"])
            if answer is not None:
                undo = await asyncio.shield(answer)
                self._undo.pop(edit["seq"], None)
                if undo is not None:
                    edit["undo"] = undo


def _name(principal: Principal | None) -> str | None:
    """A name made of the email, where no directory names people: ann.lee@acme.com is Ann Lee."""
    if principal is None or get_app_settings().tenancy_mode == "org":
        return None
    words = re.split(r"[._-]+", principal.email.partition("@")[0].partition("+")[0])
    return " ".join(w.capitalize() for w in words if w) or None


def _end(batches: list[Batch]) -> State:
    return State(batches[-1]["rev"], batches[-1]["hash"])


def _since(folder: Path, state: State, log: ChangeLog, at_most: int | None) -> Changes:
    now = changes_since(folder, state, log)
    return now if at_most is None or not now.batches or size(now.batches) <= at_most else now._replace(batches=None)


def _parts(batches: list[Batch]) -> Iterator[list[Batch]]:
    """``batches`` as messages of about MAX_BATCH_BYTES at most."""
    part: list[Batch] = []
    room = MAX_BATCH_BYTES
    for batch in batches:
        length = size(batch)
        if part and length > room:
            yield part
            part, room = [], MAX_BATCH_BYTES
        part.append(batch)
        room -= length
    if part:
        yield part


__all__ = ["SUBSCRIPTION_S", "Subscription"]
