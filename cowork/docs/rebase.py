"""A late edit made to fit the doc as it is now.

An edit names the doc it was made on (``base``). What was applied since is its
trail: the log's edits after that doc and, inside a batch, the edits before it.
Text is carried over the trail step by step (cowork.docs.steps). Other operations
name blocks: a place beside a block that went is found where it was, and deleting
or replacing something others changed since is refused, so no new text is lost.
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from datetime import datetime
from typing import Any

from .changelog import Batch, LogUnavailable, State, Timed, chain
from .model import Doc, DocError, find_tab
from .steps import Step, from_op, put_after, shift, to_op, touched

# Someone's older editor sends whole texts and doesn't say what it saw. A block
# another person or the agent wrote this recently was likely not on its screen.
RECENT_S = 10.0
# How many revs back the log is read for that.
_RECENT_REVS = 200

# How much carrying one message may take (_work): about a second, all of it under the doc's lock.
MAX_WORK = 300_000

_BY_STEP = frozenset({"text", "split", "merge"})
_TEXT_PROPS = frozenset({"text", "title", "code"})
_LONG = ("edit", "target", "ids")


class Trail:
    """What was applied to a doc after a given state, for the edits of one batch.

    ``state`` is the file the batch began with. ``log`` is None when there is none, and
    ``readable`` false when it didn't answer: then only edits of the newest doc fit.
    """

    def __init__(self, state: State, log: Timed | None = None, *, readable: bool = True) -> None:
        self.state = state
        self.added: list[dict[str, Any]] = []
        self.recording = log is not None
        self.readable = log is not None and readable
        self._log = log
        self._moved = False
        self._read: tuple[int, list[Batch]] | None = None

    def add(self, entry: dict[str, Any] | None) -> None:
        """One more edit of this batch was applied; None when none is recorded."""
        self._moved = True
        if entry is not None:
            self.added.append(entry)

    def since(self, base: State) -> list[dict[str, Any]]:
        """The edits applied after ``base``, oldest first. DocError: "reload" when that
        can't be told, "busy" when the log might tell but doesn't answer."""
        if self._moved and not self.recording:
            raise _reload()
        entries = list(self.added) if base == self.state else [*self._logged(base), *self.added]
        if any("reload" in e for e in entries):
            raise _reload()
        return entries

    def _logged(self, base: State) -> list[dict[str, Any]]:
        if self._log is None:
            raise _reload()
        try:
            batches = chain(self._batches(base.rev), base, self.state.hash)
        except LogUnavailable as exc:
            raise _busy() from exc
        if batches is None:
            raise _reload()
        return _edits(batches)

    def _batches(self, rev: int) -> list[Batch]:
        """The log's batches after ``rev``, read once for the batch's oldest edit."""
        if self._read is None or rev < self._read[0]:
            assert self._log is not None
            self._read = rev, self._log.after(rev)
        return [b for b in self._read[1] if b["rev"] > rev]

    def recent(self, now: float | None = None) -> list[dict[str, Any]]:
        """The edits of the last RECENT_S; those of this batch alone when the log doesn't answer."""
        logged: list[dict[str, Any]] = []
        if self.readable:
            oldest = (time.time() if now is None else now) - RECENT_S
            try:
                logged = _edits(b for b in self._batches(max(0, self.state.rev - _RECENT_REVS)) if _at(b) >= oldest)
            except LogUnavailable:
                pass
        return [*logged, *self.added]


def _edits(batches: Iterable[Batch]) -> list[dict[str, Any]]:
    return [edit for batch in batches for edit in batch["edits"]]


def _at(batch: Batch) -> float:
    return datetime.fromisoformat(batch["at"].replace("Z", "+00:00")).timestamp()


def _reload() -> DocError:
    return DocError("reload", "the doc changed too much since this edit was made; read the doc again.")


def _busy() -> DocError:
    return DocError("busy", "the doc couldn't be saved right now; try again in a moment.")


def _gone(block_id: str) -> DocError:
    return DocError("gone", f"block {block_id} is no longer in the doc.")


def _changed(what: str) -> DocError:
    return DocError("changed", f"someone changed {what} meanwhile; look at it again.")


class _Since:
    """What others did to each tab since the edit's base, as it stands after the message's
    operations handled so far."""

    def __init__(self, entries: list[dict[str, Any]]) -> None:
        self.steps: dict[str, list[Step]] = {}
        self._written: dict[str, set[str]] = {}
        self._cells: set[tuple[str, str, str]] = set()  # (table, row, column)
        self._props: set[tuple[str, str]] = set()  # (block, property)
        for entry in entries:
            for tab, made in entry["tabs"].items():
                self.steps.setdefault(tab, []).extend(made["steps"])
                self._written.setdefault(tab, set()).update(_written(made))
                self._cells |= {(c["table"], c["row"], c["col"]) for c in made["cells"]}
                self._props |= {(p["id"], name) for p in made["set"] for name in (*p["set"], *p["drop"])}

    def written(self, tab: str) -> set[str]:
        """The blocks others wrote or removed, and those the message has since put their text into."""
        return self._written.get(tab, set()) | {i for s in self.steps.get(tab, []) for i in touched(s)}

    def set_since(self, block_id: str, *names: str) -> bool:
        return any((block_id, name) in self._props for name in names)

    def typed_in(self, tab: str, block_id: str, *fields: str) -> bool:
        return any(s.get("edit") == block_id and s["field"] in fields for s in self.steps.get(tab, []))

    def cells_in(self, table: str, part: int, refs: list[Any], known: set[str]) -> bool:
        """Whether a cell was written in one of the table's rows (``part`` 1) or columns (2).
        A row or column not named by its id may be any of them."""
        written = {cell[part] for cell in self._cells if cell[0] == table}
        return bool(written) and any(not isinstance(r, str) or r in written or r not in known for r in refs)

    def carry(self, tab: str, mine: list[Step]) -> list[Step]:
        """``mine`` carried over what others did, which is then carried over ``mine``."""
        late, self.steps[tab] = shift(mine, self.steps.get(tab, []), first=False)
        return late

    def after(self, tab: str, block_id: str) -> str | None:
        """Which block one put after ``block_id`` goes after now."""
        [step], _ = shift([{"add": "", "block": {}, "after": block_id}], self.steps.get(tab, []), first=False)
        return step["after"]

    def deleted(self, tab: str) -> set[str]:
        return {s["rm"] for s in self.steps.get(tab, []) if "rm" in s}

    def left(self, tab: str, block_id: str) -> bool:
        """Whether ``block_id`` was deleted or joined to another block."""
        return any(s.get("rm") == block_id or s.get("merge") == block_id for s in self.steps.get(tab, []))


def _written(made: dict[str, Any]) -> set[str]:
    return {i for s in made["steps"] for i in touched(s)} | set(made["touched"])


def late_ops(ops: list[dict[str, Any]], entries: list[dict[str, Any]], doc: Doc, tab: str | None) -> list[dict[str, Any]]:
    """``ops``, made before ``entries`` were applied, for ``doc`` as it is now. Fewer when
    others already did the same, none when nothing is left to do. DocError: "gone",
    "changed" or "reload"; the message is refused whole."""
    if not entries:
        return ops
    if _work(ops, entries) > MAX_WORK:
        raise _reload()
    since = _Since(entries)
    out: list[dict[str, Any]] = []
    for op in ops:
        if not isinstance(op, dict):
            raise DocError("bad_op", "each operation is an object.")
        out += _late(op, since, doc, tab)
    return out


def _work(ops: list[Any], entries: list[dict[str, Any]]) -> int:
    """Each step of ``ops`` meets each step of ``entries``, and a pair takes as long as the two
    have parts: pieces of a text edit, or blocks of a delete."""
    named = [max([1, *(len(op[n]) for n in _LONG if isinstance(op.get(n), list))]) for op in ops if isinstance(op, dict)]
    steps = [len(s.get("ops", ())) or 1 for e in entries for made in e["tabs"].values() for s in made["steps"]]
    return sum(named) * len(steps) + len(named) * sum(steps)


def _tab_id(doc: Doc, ref: Any) -> str:
    if ref is not None and not isinstance(ref, str):
        raise DocError("bad_op", "\"tab\" is a tab's id or title.")
    return find_tab(doc, ref)["id"]


def _late(op: dict[str, Any], since: _Since, doc: Doc, default_tab: str | None) -> list[dict[str, Any]]:
    name = op.get("op")
    if name == "delete_tab":
        if since.written(_tab_id(doc, op.get("tab"))):
            raise _changed("this tab")
        return [op]
    if name in ("add_tab", "rename_tab", "move_tab", "rename_doc", "set_theme"):
        return [op]
    tab = _tab_id(doc, op.get("tab") or default_tab)
    if name in _BY_STEP:
        return [{**to_op(s), "tab": tab} for s in since.carry(tab, [from_op(op)])]
    if name == "delete":
        # ``after`` is unknown here and only orders blocks put beside this one later in the message.
        gone = since.deleted(tab) - {b["id"] for b in find_tab(doc, tab)["blocks"]}
        targets = [i for i in _ids(op, "target", "ids", "id") if i not in gone]
        if since.written(tab) & set(targets):
            raise _changed("the block this edit deletes")
        late = since.carry(tab, [{"rm": i, "after": i} for i in targets])
        return [{"op": "delete", "tab": tab, "target": [s["rm"] for s in late]}] if late else []
    if name == "insert":
        return [{**op, "tab": tab, "position": _position(op.get("position"), since, tab)}]
    if name == "move":
        moved = _ids(op, "ids", "id")
        for block_id in moved:
            _still_there(block_id, since, tab)
        position = _position(op.get("position"), since, tab)
        if isinstance(position, dict) and position.get("after") in moved:
            # The block it went beside is gone, and what stands there is what moves.
            if len(moved) == 1:
                return []
            position = put_after(_before(doc, tab, position["after"], set(moved)))
        return [{**op, "tab": tab, "position": position}]
    if name == "replace":
        targets = _ids(op, "target")
        for block_id in targets:
            _still_there(block_id, since, tab)
        if since.written(tab) & set(targets):
            raise _changed("the block this edit replaces")
        return [{**op, "tab": tab}]
    block_id = _ids(op, "table", "id")[0]
    _still_there(block_id, since, tab)
    if name == "update":
        _check_props(op.get("set"), block_id, since, doc, tab)
    elif name in ("delete_rows", "delete_column"):
        _check_grid(op, block_id, since, doc, tab)
    return [{**op, "tab": tab}]


def _check_props(given: Any, block_id: str, since: _Since, doc: Doc, tab: str) -> None:
    """Refuse an update that would take away what others wrote and its author didn't see."""
    if not isinstance(given, dict):
        return
    if _TEXT_PROPS & given.keys() and block_id in since.written(tab):
        raise _changed("this block's text")
    if "type" in given:
        # Another type may have no title or code. One that is gone already can't be lost.
        block = _block(doc, tab, block_id)
        if any(block.get(f) and (since.typed_in(tab, block_id, f) or since.set_since(block_id, f)) for f in ("title", "code")):
            raise _changed("this block's text")
    if {"columns", "rows"} & given.keys() and since.set_since(block_id, "columns", "rows"):
        raise _changed("this table")
    if "rows" in given and since.cells_in(block_id, 1, [None], set()):
        raise _changed("this table")
    if "columns" in given:
        left = given["columns"] if isinstance(given["columns"], list) else []
        kept = {c["id"] for c in left if isinstance(c, dict) and isinstance(c.get("id"), str)}
        dropped = [c["id"] for c in _block(doc, tab, block_id).get("columns", []) if c["id"] not in kept]
        if since.cells_in(block_id, 2, dropped, set(dropped)):
            raise _changed("this table")


def _block(doc: Doc, tab: str, block_id: str) -> dict[str, Any]:
    """The block as it is now; {} for one made earlier in the message."""
    return next((b for b in find_tab(doc, tab)["blocks"] if b["id"] == block_id), {})


def _check_grid(op: dict[str, Any], table_id: str, since: _Since, doc: Doc, tab: str) -> None:
    """Refuse deleting rows or a column with a cell someone has written since."""
    if since.set_since(table_id, "rows"):
        raise _changed("this table")  # the log has the new rows whole, not which cells are new
    table = _block(doc, tab, table_id)
    if op["op"] == "delete_rows":
        refs, part, known = op.get("rows"), 1, table.get("rows", [])
    else:
        refs, part, known = [op.get("col")], 2, table.get("columns", [])
    if isinstance(refs, list) and since.cells_in(table_id, part, refs, {x["id"] for x in known}):
        raise _changed("what this edit deletes")


def _before(doc: Doc, tab: str, block_id: str, but: set[str]) -> str | None:
    """The block that stands before ``block_id``, none of ``but``."""
    found = None
    for b in find_tab(doc, tab)["blocks"]:
        if b["id"] == block_id:
            return found
        if b["id"] not in but:
            found = b["id"]
    raise _reload()  # made earlier in the message: its place isn't known here


def _ids(op: dict[str, Any], *names: str) -> list[str]:
    """The blocks ``op`` names in the first of the fields ``names`` it has."""
    value = next((op[n] for n in names if op.get(n)), None)
    ids = [value] if isinstance(value, str) else value
    if not isinstance(ids, list) or not ids or not all(isinstance(i, str) for i in ids):
        raise DocError("bad_op", f"{op.get('op')} names its blocks by id.")
    return ids


def _still_there(block_id: str, since: _Since, tab: str) -> None:
    if since.left(tab, block_id):
        raise _gone(block_id)


def _position(position: Any, since: _Since, tab: str) -> Any:
    if not isinstance(position, dict):
        return position
    for name in ("after", "before", "end_of_section"):
        beside = position.get(name)
        if isinstance(beside, str) and (name == "after" or since.left(tab, beside)):
            return put_after(since.after(tab, beside))
    return position


# ---------------------------------------------------------------- older editors


def check_unseen(ops: list[dict[str, Any]], trail: Trail, *, user_id: str | None, client_id: str | None) -> None:
    """Refuse an edit that doesn't say which doc it was made on (an older editor's) when it
    would write whole over a block someone else has just changed: 409, and that editor
    reads the doc again."""
    names = {i for op in ops if isinstance(op, dict) for i in _overwritten(op)}
    if not names:
        return
    for entry in trail.recent():
        if entry["by"] != "agent" and (entry["userId"], entry["clientId"]) == (user_id, client_id):
            continue
        # A reload doesn't say which blocks: everyone was told to read the doc again.
        written = {i for made in entry.get("tabs", {}).values() for i in _written(made)}
        if written & names:
            raise DocError("stale", "someone else has just changed this block; read it again.", ids=sorted(written & names))


def _overwritten(op: dict[str, Any]) -> list[str]:
    name, given = op.get("op"), op.get("set")
    if name == "update" and not (isinstance(given, dict) and _TEXT_PROPS & given.keys()):
        return []
    if name not in ("update", "replace", "delete"):
        return []
    value = op.get("id") if name == "update" else op.get("target") or op.get("ids") or op.get("id")
    return [i for i in (value if isinstance(value, list) else [value]) if isinstance(i, str)]


__all__ = ["RECENT_S", "Trail", "check_unseen", "late_ops"]
