"""Editors on the realtime connection, for the tests of cowork.docs.live."""
from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from cowork.docs.hub import DocHub, doc_topic, hub
from cowork.docs.live import handler
from cowork.docs.live.tokens import TOKEN_TTL_S, LiveClaims, get_token_store
from cowork.docs.store import load_doc, read_doc
from cowork.principal import Principal
from cowork.realtime.connection import Connection


class Socket:
    """The far end of a connection. ``slow``: it has stopped reading."""

    def __init__(self) -> None:
        self.heard: list[dict[str, Any]] = []
        self.reads = asyncio.Event()
        self.reads.set()

    async def send_text(self, text: str) -> None:
        await asyncio.sleep(0)
        await self.reads.wait()
        self.heard.append(json.loads(text))

    async def close(self, code: int = 1000, reason: str = "") -> None:
        pass


async def until(met: Callable[[], Any], timeout: float = 5.0) -> Any:
    """What ``met`` returns once that is true."""
    async with asyncio.timeout(timeout):
        while not (found := met()):
            await asyncio.sleep(0.005)
    return found


class Editor:
    """One open editor: it knows which doc it has and numbers its edits."""

    def __init__(self, folder: Path, name: str = "ann", *, user: str | None = None) -> None:
        self.folder, self.name, self.seq = folder, name, 0
        principal = None if user is None else Principal(user_id=user, org_id="org")
        self.socket = Socket()
        self.connection = Connection(websocket=self.socket, principal=principal, origin="", opened_at=0.0, lease_expires_at=0.0)
        self.read()

    def read(self) -> None:
        self.doc, state = read_doc(self.folder)
        self.rev, self.hash = state

    def heard(self, kind: str = "") -> list[dict[str, Any]]:
        return [m for m in self.socket.heard if m["type"].startswith(f"doc.{kind}")]

    def send(self, kind: str, **fields: Any) -> None:
        handler.handle(self.connection, {"type": f"doc.{kind}", "doc": self.doc["id"], **fields})

    async def token(self, *, can_edit: bool = True, **claims: Any) -> str:
        principal = self.connection.principal
        whole = {"user_id": principal.user_id if principal else None, "org_id": principal.org_id if principal else None,
                 "artifact_id": self.doc["id"], "project_id": None, "folder": str(self.folder), "can_edit": can_edit, **claims}
        return await get_token_store().put(LiveClaims(**whole), ttl_s=TOKEN_TTL_S)

    async def answer(self, *kinds: str) -> dict[str, Any]:
        """The next message of one of ``kinds``, from here on."""
        start = len(self.socket.heard)
        return await until(lambda: next((m for m in self.socket.heard[start:] if m["type"][4:] in kinds), None))

    async def open(self, *, token: str | None = None, **claims: Any) -> dict[str, Any]:
        """Open the doc with a new token, or ``token``."""
        given = token if token is not None else await self.token(**claims)
        return await self.enter(token=given)

    async def enter(self, **fields: Any) -> dict[str, Any]:
        self.send("open", clientId=self.name, rev=self.rev, hash=self.hash, **fields)
        return await self.answer("opened", "closed")

    def edit(self, *ops: dict[str, Any], seq: int | None = None) -> int:
        self.seq = seq or self.seq + 1
        self.send("ops", seq=self.seq, baseRev=self.rev, baseHash=self.hash, ops=list(ops))
        return self.seq

    def type(self, *edit: Any, block: int = 0, seq: int | None = None) -> int:
        return self.edit({"op": "text", "id": self.doc["tabs"][0]["blocks"][block]["id"], "field": "text",
                          "edit": list(edit)}, seq=seq)

    def batches(self) -> list[dict[str, Any]]:
        return [b for m in self.socket.heard for b in m.get("batches", ())]

    def edits(self) -> list[dict[str, Any]]:
        return [e for b in self.batches() for e in b["edits"]]

    async def saved(self, seq: int) -> dict[str, Any]:
        """Its own edit ``seq`` among the changes."""
        return await until(lambda: next((e for e in self.edits() if e.get("own") and e["seq"] == seq), None))

    def expire(self, in_s: float = 0.0) -> None:
        """Its subscription has only ``in_s`` left."""
        sub = handler._sessions[self.connection]._docs[self.doc["id"]]
        sub._expires_at = time.monotonic() + in_s
        sub._wake.set()

    async def idle(self) -> None:
        """Its subscription has nothing more to read and waits to be woken."""
        sub = handler._sessions[self.connection]._docs[self.doc["id"]]
        await until(lambda: sub._wake._waiters)

    def leave(self) -> None:
        handler.closed(self.connection)


def texts(folder: Path) -> list[str]:
    return [b.get("text", b["type"]) for b in load_doc(folder)["tabs"][0]["blocks"]]


def signal(folder: Path, rev: int, **fields: Any) -> None:
    """What the relay hands over when another replica wrote the doc."""
    hub.deliver_remote({"type": "doc.updated", "rev": rev, "clientId": None, "origin": DocHub().origin,
                        "topic": doc_topic(folder), **fields})
