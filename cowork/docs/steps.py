"""The steps a doc's text changes by, and how one is carried over another.

An edit that arrives late was made on a doc others have changed since. It is
carried over their steps (``shift``) and lands where its author meant it. The
log keeps steps, and the editor carries its own waiting edits over them by the
same rules: ``tests/data/doc_merge_examples.json`` is the contract of both.

A step is one of (``ids`` are of blocks in one tab):
  {"add": id, "block": {…}, "after": id | None}     a new block, after another one or first
  {"edit": id, "field": "text" | "title" | "code", "ops": Edit}
  {"split": id, "at": n, "block": {…}}              the text from ``at`` on moves to a new block after it
  {"merge": from, "to": id, "at": n, "len": n, "tail": n}
      the text of ``from`` (``len`` long) goes into ``to`` at ``at``, and ``from`` goes;
      ``tail`` is how much text ``to`` holds after ``at``, none unless others put it there
  {"rm": id, "after": id | None}                    ``after``: the block that stood before it
A step's positions are of the doc as the steps before it leave it.
"""

from __future__ import annotations

from typing import Any

from . import text_ot
from .model import TEXT_TYPES, DocError, new_id

Step = dict[str, Any]

EDIT_FIELDS = ("text", "title", "code")
_KINDS = ("add", "edit", "split", "merge", "rm")


def kind(step: Step) -> str:
    return next(k for k in _KINDS if k in step)


def touched(step: Step) -> set[str]:
    """The blocks a step writes."""
    what = kind(step)
    if what == "split":
        return {step["split"], step["block"]["id"]}
    if what == "merge":
        return {step["merge"], step["to"]}
    return {step[what]}


# ---------------------------------------------------------------- applying


def has_field(block: dict[str, Any], field: str) -> bool:
    kind_ = block["type"]
    return (field == "text" and kind_ in TEXT_TYPES) or (field, kind_) in {("title", "callout"), ("code", "code")}


def with_field(block: dict[str, Any], field: str, value: str) -> dict[str, Any]:
    out = {**block, field: value}
    if field == "title" and not value:
        del out[field]  # a callout without a title has no such field
    return out


def _index(blocks: list[dict[str, Any]], block_id: str) -> int:
    for i, b in enumerate(blocks):
        if b["id"] == block_id:
            return i
    raise DocError("gone", f"block {block_id} is no longer in the doc.")


def _place(blocks: list[dict[str, Any]], after: str | None) -> int:
    return 0 if after is None else _index(blocks, after) + 1


def run(tab: dict[str, Any], steps: list[Step]) -> None:
    """Apply ``steps`` to ``tab``. Blocks are replaced, never written into, so a tab
    may share them with another. DocError: "gone" without the block, "reload" for a
    position the text doesn't have."""
    blocks = tab["blocks"]
    for step in steps:
        what = kind(step)
        if what == "add":
            blocks.insert(_place(blocks, step["after"]), step["block"])
            continue
        i = _index(blocks, step[what])
        block = blocks[i]
        if what == "rm":
            blocks.pop(i)
        elif what == "edit":
            field = step["field"]
            if not has_field(block, field):
                raise DocError("gone", f"block {block['id']} has no {field} any more.")
            blocks[i] = with_field(block, field, text_ot.apply(block.get(field, ""), step["ops"]))
        elif what == "split":
            text, at = _text(block), step["at"]
            _fits(at <= len(text))
            blocks[i:i + 1] = [{**block, "text": text[:at]}, {**step["block"], "text": text[at:]}]
        else:
            j = _index(blocks, step["to"])
            into, moved = _text(blocks[j]), _text(block)
            _fits(i != j and step["len"] == len(moved) and step["at"] + step["tail"] == len(into))
            blocks[j] = {**blocks[j], "text": into[:step["at"]] + moved + into[step["at"]:]}
            blocks.pop(i)


def _text(block: dict[str, Any]) -> str:
    if block["type"] not in TEXT_TYPES:
        raise DocError("gone", f"block {block['id']} no longer holds text.")
    return block["text"]


def _fits(ok: bool) -> None:
    if not ok:
        raise DocError("reload", "this edit does not fit the text; read the doc again.")


# ---------------------------------------------------------------- as operations


def _count(op: dict[str, Any], name: str) -> int:
    n = op.get(name)
    if not isinstance(n, int) or isinstance(n, bool) or n < 0:
        raise DocError("bad_op", f"{op['op']} needs \"{name}\": a number of characters.")
    return n


def _id(op: dict[str, Any], name: str) -> str:
    block_id = op.get(name)
    if not isinstance(block_id, str) or not block_id:
        raise DocError("bad_op", f"{op['op']} needs \"{name}\": a block id.")
    return block_id


def from_op(op: dict[str, Any]) -> Step:
    """The step a ``text``, ``split`` or ``merge`` operation asks for."""
    if op["op"] == "text":
        if op.get("field") not in EDIT_FIELDS:
            raise DocError("bad_op", f"text needs \"field\": one of {', '.join(EDIT_FIELDS)}.")
        return {"edit": _id(op, "id"), "field": op["field"], "ops": text_ot.check(op.get("edit"))}
    if op["op"] == "split":
        block = op.get("block")
        if not isinstance(block, dict):
            raise DocError("bad_op", "split needs \"block\": the new block, {id, type, …}.")
        _id({"op": "split", **block}, "id")
        return {"split": _id(op, "id"), "at": _count(op, "at"), "block": block}
    return {"merge": _id(op, "from"), "to": _id(op, "to"), "at": _count(op, "at"), "len": _count(op, "len"),
            "tail": _count(op, "tail") if "tail" in op else 0}


def to_op(step: Step) -> dict[str, Any]:
    """The operation that asks for ``step`` (from_op)."""
    what = kind(step)
    if what == "edit":
        return {"op": "text", "id": step["edit"], "field": step["field"], "edit": step["ops"]}
    if what == "split":
        return {"op": "split", "id": step["split"], "at": step["at"], "block": step["block"]}
    if what == "merge":
        return {"op": "merge", "from": step["merge"], **{k: step[k] for k in ("to", "at", "len", "tail")}}
    if what == "rm":
        return {"op": "delete", "target": [step["rm"]]}
    return {"op": "insert", "position": put_after(step["after"]), "blocks": [step["block"]]}


def put_after(after: str | None) -> Any:
    """The operations' ``position`` for "after this block, or first"."""
    return "start" if after is None else {"after": after}


# ---------------------------------------------------------------- carrying over


def shift(mine: list[Step], theirs: list[Step], *, first: bool) -> tuple[list[Step], list[Step]]:
    """Two lists of steps made on one doc: ``mine`` once ``theirs`` is applied, and the
    other way round. ``first``: whether ``mine`` goes first where both type in one place.
    DocError "gone" or "changed" when ``mine`` can't go ahead."""
    if len(mine) == 1 == len(theirs):
        return _over(mine[0], theirs[0], first), _over(theirs[0], mine[0], not first)
    out: list[Step] = []
    for step in mine:
        carried, passed = [step], []
        for other in theirs:
            carried, over = shift(carried, [other], first=first)
            passed += over
        out += carried
        theirs = passed
    return out, theirs


def _over(step: Step, other: Step, first: bool) -> list[Step]:
    """``step`` once ``other`` is applied."""
    what, by = kind(step), kind(other)
    if what in ("add", "rm"):
        return _over_place(step, what, other, by, first)
    if by == "rm":
        if other["rm"] in touched(step):
            raise DocError("gone", "someone deleted the block this edit changes.")
        return [step]
    if by == "add":
        return [step]
    return {"edit": _edit, "split": _split, "merge": _merge}[what](step, other, by, first)


def _over_place(step: Step, what: str, other: Step, by: str, first: bool) -> list[Step]:
    """An ``add`` or ``rm``: both name the block before them, which they follow."""
    after = step["after"]
    if what == "rm":
        if by == "rm" and other["rm"] == step["rm"]:
            return []
        if step["rm"] in touched(other):
            raise DocError("changed", "someone changed the block this edit deletes.")
    if by == "rm" and other["rm"] == after:
        after = other["after"]
    elif by == "merge" and other["merge"] == after:
        after = other["to"]
    elif by == "split" and other["split"] == after:
        after = other["block"]["id"]
    # Of two blocks put after the same one the later goes first, so the earlier follows it.
    elif by == "add" and other["after"] == after and (what == "rm" or first):
        after = other["add"]
    return [{**step, "after": after}]


def _edit(step: Step, other: Step, by: str, first: bool) -> list[Step]:
    block, ops = step["edit"], step["ops"]
    if by == "edit":
        if other["edit"] != block or other["field"] != step["field"]:
            return [step]
        ops = text_ot.transform(ops, other["ops"], first=first)
        return [{**step, "ops": ops}] if ops else []
    if step["field"] != "text":
        if by == "merge" and other["merge"] == block:
            raise DocError("gone", "someone joined this block to another one.")
        return [step]
    if by == "split":
        if other["split"] != block:
            return [step]
        here, there = text_ot.cut(ops, other["at"])
        parts = [{**step, "ops": here}, {**step, "edit": other["block"]["id"], "ops": there}]
        return [p for p in parts if p["ops"]]
    if other["merge"] == block:
        return [{**step, "edit": other["to"], "ops": text_ot.check([*([other["at"]] if other["at"] else []), *ops])}]
    if other["to"] == block and other["len"]:
        # What is typed exactly where the other block's text went goes before it.
        return [{**step, "ops": text_ot.transform(ops, _typed(other["at"], other["len"]), first=True)}]
    return [step]


def _typed(at: int, count: int) -> text_ot.Edit:
    return text_ot.check([*([at] if at else []), " " * count])


def _split(step: Step, other: Step, by: str, first: bool) -> list[Step]:
    block, at = step["split"], step["at"]
    if by == "edit":
        if other["edit"] == block and other["field"] == "text":
            return [{**step, "at": text_ot.moved(other["ops"], at, after=at > 0)}]
    elif by == "split":
        if other["split"] == block and (at > other["at"] or (at == other["at"] and first)):
            return [{**step, "split": other["block"]["id"], "at": at - other["at"]}]
    elif other["merge"] == block:
        return [{**step, "split": other["to"], "at": other["at"] + at}]
    elif other["to"] == block and at > other["at"]:
        return [{**step, "at": at + other["len"]}]
    return [step]


def _merge(step: Step, other: Step, by: str, first: bool) -> list[Step]:
    gone, into, at, size, tail = step["merge"], step["to"], step["at"], step["len"], step["tail"]
    if by == "edit":
        if other["field"] != "text":
            return [step]
        grown = text_ot.grown(other["ops"])
        if other["edit"] == gone:
            return [{**step, "len": size + grown}]
        if other["edit"] == into:
            moved = text_ot.moved(other["ops"], at, after=True)
            return [{**step, "at": moved, "tail": at + tail + grown - moved}]
        return [step]
    if by == "split":
        new, cut = other["block"]["id"], other["at"]
        if other["split"] == into:
            if new == gone:
                return []
            if at >= cut:
                return [{**step, "to": new, "at": at - cut}]
            return [{**step, "tail": cut - at}]
        if other["split"] == gone:
            here = {**step, "len": cut, "tail": 0}
            if not tail:
                return [here]
            # The new block starts inside ``gone``, so what ``into`` holds after it belongs to the
            # new block: it goes there through a block that lives only between these steps.
            between = new_id("b_")
            return [{"split": into, "at": at, "block": {"id": between, "type": "paragraph"}},
                    {"merge": between, "to": new, "at": size - cut, "len": tail, "tail": 0}, here]
        return [step]
    if other["merge"] == gone:
        if other["to"] == into and other["at"] == at:
            return []
        raise DocError("changed", "someone joined this block to another one.")
    if other["merge"] == into:
        if other["to"] == gone:
            raise DocError("changed", "someone joined these two blocks the other way round.")
        return [{**step, "to": other["to"], "at": other["at"] + at, "tail": tail + other["tail"]}]
    if other["to"] == gone:
        return [{**step, "len": size + other["len"]}]
    if other["to"] == into:
        if at < other["at"] or (at == other["at"] and first):
            return [{**step, "tail": tail + other["len"]}]
        return [{**step, "at": at + other["len"]}]
    return [step]


__all__ = ["EDIT_FIELDS", "Step", "from_op", "has_field", "kind", "put_after", "run", "shift", "to_op", "touched",
           "with_field"]
