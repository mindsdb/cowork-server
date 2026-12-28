"""Who else is in a doc: where each editor's caret is and which blocks their agent has in hand.

Kept in memory for as long as the doc is open here. A replica tells the others the whole of
what it knows at first hand, soon after a change and every BEAT_S: a message lost is made
good by the next, and a replica that went silent for GONE_S is forgotten at the next telling.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from cowork.docs.hub import hub, live_topic

# The least time between two tellings: carets move with every key.
GAP_S = 0.1
BEAT_S = 15.0
GONE_S = 40.0

Person = dict[str, Any]


class Presence:
    """The people in one doc. ``changed`` is called when somebody came, went or moved."""

    def __init__(self, folder: Path, changed: Callable[[], None]) -> None:
        self._topic = live_topic(folder)
        self._changed = changed
        self._id = uuid.uuid4().hex
        self._here: dict[str, Person] = {}
        self._elsewhere: dict[str, tuple[float, list[Person]]] = {}  # by replica: when it last spoke, and of whom
        self._news = asyncio.Event()
        self._queue = hub.subscribe(self._topic)
        loop = asyncio.get_running_loop()
        self._tasks = [loop.create_task(self._tell(), name=f"doc-presence-tell:{folder.name}"),
                       loop.create_task(self._hear(), name=f"doc-presence-hear:{folder.name}")]

    def put(self, person: Person) -> None:
        if self._here.get(person["id"]) != person:
            self._here[person["id"]] = person
            self._news.set()

    def drop(self, person_id: str) -> None:
        if self._here.pop(person_id, None) is not None:
            self._news.set()

    def others(self, user_id: str | None) -> list[Person]:
        """Everybody in the doc but ``user_id``, whose other windows aren't other people."""
        people = [*self._here.values(), *(p for _, there in self._elsewhere.values() for p in there)]
        return [p for p in people if p["userId"] != user_id]

    def stop(self) -> None:
        for task in self._tasks:
            task.cancel()
        hub.unsubscribe(self._topic, self._queue)
        self._here.clear()
        self._say()

    def _say(self, **fields: Any) -> None:
        hub.publish(self._topic, {"from": self._id, "people": list(self._here.values()), **fields})

    async def _tell(self) -> None:
        self._say(asks=True)  # the others answer with who is there
        while True:
            try:
                await asyncio.wait_for(self._news.wait(), BEAT_S)
            except asyncio.TimeoutError:
                pass
            self._news.clear()
            self._say()
            silent = time.monotonic() - GONE_S
            self._elsewhere = {k: v for k, v in self._elsewhere.items() if v[0] > silent}
            self._changed()
            await asyncio.sleep(GAP_S)

    async def _hear(self) -> None:
        while True:
            event = await self._queue.get()
            sender, people = event.get("from"), event.get("people")
            if sender == self._id or not isinstance(people, list):
                continue
            if people:
                self._elsewhere[sender] = (time.monotonic(), people)
            else:
                self._elsewhere.pop(sender, None)
            if event.get("asks"):
                self._news.set()
            self._changed()


__all__ = ["Person", "Presence"]
