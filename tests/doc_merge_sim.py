"""A model of several people editing one doc, for checking the merge rules by chance.

The server applies each message once, carried over what it applied since the
doc the message was made on. A client shows its copy of the server's doc with
its own waiting messages on top and carries those over what others did, as the
editor does. Whatever is typed is unique, so lost and doubled text show.
"""
from __future__ import annotations

import copy
import random

from cowork.docs import text_ot
from cowork.docs.model import DocError
from cowork.docs.steps import kind, run, shift


def key(tab):
    return [(b["id"], b["text"]) for b in tab["blocks"]]


def after(tab, steps):
    out = {**tab, "blocks": list(tab["blocks"])}
    run(out, steps)
    return out


def _find(tab, block_id):
    i = next(i for i, b in enumerate(tab["blocks"]) if b["id"] == block_id)
    return i, tab["blocks"][i], tab["blocks"][i - 1]["id"] if i else None


def undo(tab, steps):
    """The steps that take ``steps`` back, for ``tab`` as it was before them."""
    out = []
    for step in steps:
        what = kind(step)
        if what == "add":
            back = [{"rm": step["add"], "after": step["after"]}]
        else:
            _i, block, before = _find(tab, step[what])
            if what == "edit":
                back = [{**step, "ops": text_ot.invert(block["text"], step["ops"])}]
            elif what == "split":
                size = len(block["text"]) - step["at"]
                back = [{"merge": step["block"]["id"], "to": step["split"], "at": step["at"], "len": size, "tail": 0}]
            elif what == "rm":
                back = [{"add": step["rm"], "block": block, "after": before}]
            else:
                back = [{"split": step["to"], "at": step["at"], "block": block}]
                if step["tail"]:
                    between = f"z{step['merge']}"
                    back += [{"split": step["merge"], "at": step["len"], "block": {"id": between, "type": "paragraph"}},
                             {"merge": between, "to": step["to"], "at": step["at"], "len": step["tail"], "tail": 0}]
        tab = after(tab, [step])
        out = back + out
    return out


class World:
    """Ids and characters no one uses twice."""

    def __init__(self, seed: int) -> None:
        self.random = random.Random(seed)
        self._chars = iter(range(0x4E00, 0x10FFFF))
        self._ids = iter(range(10**6))

    def typed(self, least: int, most: int) -> str:
        return "".join(chr(next(self._chars)) for _ in range(self.random.randint(least, most)))

    def block(self, text: str = "") -> dict:
        return {"id": f"b{next(self._ids)}", "type": "paragraph", "text": text}

    def message(self, tab, *, deletes: bool = True, most: int = 3):
        """One to ``most`` steps someone seeing ``tab`` makes."""
        r, out = self.random, []
        for _ in range(r.randint(1, most)):
            if not tab["blocks"]:
                break
            i = r.randrange(len(tab["blocks"]))
            block = tab["blocks"][i]
            before = tab["blocks"][i - 1] if i else None
            size, chance = len(block["text"]), r.random()
            if chance < 0.45:
                at = r.randint(0, size)
                step = {"edit": block["id"], "field": "text", "ops": text_ot.check([*([at] if at else []), self.typed(1, 3)])}
            elif chance < 0.6 and size:
                at = r.randrange(size)
                step = {"edit": block["id"], "field": "text",
                        "ops": text_ot.check([*([at] if at else []), {"d": r.randint(1, min(3, size - at))}])}
            elif chance < 0.78:
                step = {"split": block["id"], "at": r.randint(0, size), "block": {k: v for k, v in self.block().items() if k != "text"}}
            elif chance < 0.92 and before:
                step = {"merge": block["id"], "to": before["id"], "at": len(before["text"]), "len": size, "tail": 0}
            elif deletes and len(tab["blocks"]) > 1 and r.random() < 0.6:
                step = {"rm": block["id"], "after": before["id"] if before else None}
            else:
                new = self.block(self.typed(0, 3))
                step = {"add": new["id"], "block": new, "after": r.choice([b["id"] for b in tab["blocks"]] + [None])}
            tab = after(tab, [step])
            out.append(step)
        return out


def typed_in(steps) -> set[str]:
    out = set()
    for step in steps:
        if "add" in step:
            out |= set(step["block"]["text"])
        elif "edit" in step:
            out |= {c for part in step["ops"] if isinstance(part, str) for c in part}
    return out


class Client:
    def __init__(self, tab) -> None:
        self.base, self.rev = copy.deepcopy(tab), 0
        self.sent = None  # (rev it was made on, steps, whether a refusal is expected)
        self.queue: list = []
        self.dropped: set[str] = set()

    def view(self):
        tab = self.base
        for steps in ([self.sent[1]] if self.sent else []) + self.queue:
            tab = after(tab, steps)
        return tab

    def _carry(self, theirs, queue, tab):
        """``queue``, made on ``tab``, carried over ``theirs``; a message that can't go
        ahead is dropped and those after it are carried over its undoing."""
        out = []
        for n, steps in enumerate(queue):
            try:
                mine, theirs = shift(steps, theirs, first=False)
            except DocError:
                return out + self._carry(theirs, self._without(steps, queue[n + 1:], tab), tab)
            tab = after(tab, steps)
            out.append(mine)
        return out

    def _without(self, steps, rest, tab):
        """``rest``, made after ``steps``, as if ``steps`` never was."""
        self.dropped |= typed_in(steps)
        return self._neighbours(self._carry(undo(tab, steps), rest, after(tab, steps)), tab)

    def _neighbours(self, queue, tab):
        """A joined pair may no longer stand together once a refusal put a block back."""
        for n, steps in enumerate(queue):
            seen = tab
            for step in steps:
                ids = [b["id"] for b in seen["blocks"]]
                if "merge" in step and not (step["merge"] in ids and step["to"] in ids
                                            and ids.index(step["merge"]) == ids.index(step["to"]) + 1):
                    return queue[:n] + self._without(steps, queue[n + 1:], tab)
                seen = after(seen, [step])
            tab = seen
        return queue

    def receive(self, rev, author, steps, faults) -> None:
        if author is self:
            if self.sent[2]:
                faults.append("an edit the client expected refused was applied")
            before = key(self.view())
            self.base, self.sent = after(self.base, steps), None
            if key(self.view()) != before:
                faults.append("the answer to its own edit moved the text")
        else:
            if self.sent:
                made_on, mine, refused = self.sent
                try:
                    carried, over = shift(mine, steps, first=False)
                    self.queue = self._carry(over, self.queue, after(self.base, mine))
                    self.sent = (made_on, carried, refused)
                except DocError:
                    self.queue = self._without(mine, self.queue, self.base)
                    self.sent = (made_on, [], True)
                    self.queue = self._carry(steps, self.queue, self.base)
            else:
                self.queue = self._carry(steps, self.queue, self.base)
            self.base = after(self.base, steps)
        self.rev = rev
        self.view()


def simulate(seed: int, *, deletes: bool, clients: int = 3, messages: int = 30) -> list[str]:
    """One run to the end, in a random order of events; what went wrong in it."""
    world, faults, removed = World(seed), [], set()
    r = world.random
    server = {"id": "t", "title": "T", "blocks": [world.block(world.typed(0, 6)) for _ in range(3)]}
    everything = {c for b in server["blocks"] for c in b["text"]}
    people = [Client(server) for _ in range(clients)]
    log, inbox, outbox = [], [], {id(c): [] for c in people}
    left = messages
    while left or inbox or any(outbox.values()) or any(c.sent or c.queue for c in people):
        chance, c = r.random(), r.choice(people)
        waiting = outbox[id(c)]
        if left and chance < 0.4:
            left -= 1
            seen = c.view()
            steps = world.message(seen, deletes=deletes)
            everything |= typed_in(steps)
            for step in steps:
                now = after(seen, [step])
                removed |= {ch for b in seen["blocks"] for ch in b["text"]} - {ch for b in now["blocks"] for ch in b["text"]}
                seen = now
            if steps:
                c.queue.append(steps)
        elif chance < 0.6:
            if not c.sent and c.queue:
                c.sent = (c.rev, c.queue.pop(0), False)
                inbox.append((c, *c.sent[:2]))
        elif chance < 0.75 and inbox:
            author, made_on, steps = inbox.pop(r.randrange(len(inbox)))
            try:
                for _rev, _author, theirs in log[made_on:]:
                    steps, _ = shift(steps, theirs, first=False)
            except DocError:
                outbox[id(author)].append(None)
                continue
            server = after(server, steps)
            log.append((len(log) + 1, author, steps))
            for person in people:
                outbox[id(person)].append(log[-1])
        elif waiting:
            told = waiting.pop(0)
            if told is None:
                if not c.sent[2]:
                    faults.append("a refusal the client did not expect")
                c.sent = None
            else:
                c.receive(*told, faults)
    have = [ch for b in server["blocks"] for ch in b["text"]]
    if len(have) != len(set(have)):
        faults.append("doubled text")
    if everything - set(have) - removed - set().union(*(c.dropped for c in people)):
        faults.append("lost text")
    if any(key(c.view()) != key(server) for c in people):
        faults.append("the copies differ")
    return faults
