"""Undo for the person's edits: the ops that put back what one write changed.

The editor's Cmd+Z used to be the browser's own, which knows only typing and
runs across every block on the page: it once emptied a table cell typed into
minutes before instead of undoing the last thing done, and a deleted tab or
column could not come back at all. So each of the person's writes answers
with ``undo``: ops that restore what that write changed and nothing else. The
write path computes them under the doc's lock, from the doc just before and
just after, so another writer's changes in between are never part of them.
The editor checks that what they would touch still reads as the write left
it before sending them (``undo`` is itself a write, so it answers with the
ops that redo it).

An editor that edits together with others gets ``undo_changes`` instead: text is
taken back by the opposite text edit and not by the old text, and a property by
itself, so what others wrote into the same block stays. That editor carries the
undo over later edits as it does its own waiting ones.
"""

from __future__ import annotations

from typing import Any

from . import text_ot
from .model import TEXT_TYPES, Block, Doc, Tab, new_id
from .steps import Step, kind, run, to_op


def _plain(b: Block) -> Block:
    """A block as it reads: without who wrote it, and when."""
    return {k: v for k, v in b.items() if k not in ("v", "by")}


def _position(order: list[str], i: int, present: list[str]) -> Any:
    """Where block ``order[i]`` goes back: after the one before it, else first."""
    if i:
        return {"after": order[i - 1]}
    return {"before": present[0]} if present else "start"


def _place(ids: list[str], bid: str, position: Any) -> list[str]:
    """``ids`` with ``bid`` put where ``position`` (from _position) puts it."""
    rest = [x for x in ids if x != bid]
    anchor = position.get("after") or position.get("before") if isinstance(position, dict) else None
    if anchor in rest:
        k = rest.index(anchor) + (1 if "after" in position else 0)
        return rest[:k] + [bid] + rest[k:]
    return [bid, *rest] if position == "start" else [*rest, bid]


def _undo_in_tab(before: Tab, after: Tab, changed: set[str]) -> list[dict[str, Any]]:
    tid = before["id"]
    ops: list[dict[str, Any]] = []
    if before["title"] != after["title"]:
        ops.append({"op": "rename_tab", "tab": tid, "title": before["title"]})
    was = {b["id"]: b for b in before["blocks"]}
    now = {b["id"]: b for b in after["blocks"]}
    added = [b["id"] for b in after["blocks"] if b["id"] in changed and b["id"] not in was]
    if added:
        ops.append({"op": "delete", "tab": tid, "target": added})
    left = [b["id"] for b in after["blocks"] if b["id"] not in added]
    order = [b["id"] for b in before["blocks"]]
    for i, bid in enumerate(order):
        if bid not in changed:
            continue
        old = was[bid]
        # `left` follows each op as it is emitted, so a later block is placed
        # against the order the undo has already put back, not the one it found.
        if bid not in now:
            position = _position(order, i, left)
            ops.append({"op": "insert", "tab": tid, "position": position, "blocks": [_plain(old)]})
            left = _place(left, bid, position)
            continue
        if _plain(old) != _plain(now[bid]):
            ops.append({"op": "replace", "tab": tid, "target": bid, "blocks": [_plain(old)]})
        at = left.index(bid)
        if (left[at - 1] if at else None) != (order[i - 1] if i else None):
            position = _position(order, i, [x for x in left if x != bid])
            ops.append({"op": "move", "tab": tid, "ids": [bid], "position": position})
            left = _place(left, bid, position)
    return ops


def undo_ops(before: Doc, after: Doc, result: dict[str, Any]) -> list[dict[str, Any]]:
    """The ops that turn ``after`` back into ``before`` where this write (``result``) changed it."""
    ops: list[dict[str, Any]] = []
    if before["title"] != after["title"]:
        ops.append({"op": "rename_doc", "title": before["title"]})
    if before.get("theme") != after.get("theme"):
        theme = before.get("theme")
        ops.append({"op": "set_theme", "theme": dict(theme) if theme else None})
    was = {t["id"]: t for t in before["tabs"]}
    now = {t["id"]: t for t in after["tabs"]}
    for t in after["tabs"]:
        if t["id"] not in was:
            ops.append({"op": "delete_tab", "tab": t["id"]})
    for i, t in enumerate(before["tabs"]):
        if t["id"] not in now:
            ops.append({"op": "add_tab", "id": t["id"], "title": t["title"], "index": i + 1,
                        "blocks": [_plain(b) for b in t["blocks"]]})
    named = set(result.get("touched") or {}) | set(result.get("removed") or {})
    for tid in [t["id"] for t in before["tabs"] if t["id"] in named and t["id"] in now]:
        changed = set((result.get("touched") or {}).get(tid, [])) | set((result.get("removed") or {}).get(tid, []))
        ops += _undo_in_tab(was[tid], now[tid], changed)
    order = [t["id"] for t in before["tabs"]]
    if [x for x in (t["id"] for t in after["tabs"]) if x in was] != [x for x in order if x in now]:
        ops += [{"op": "move_tab", "tab": tid, "index": i + 1} for i, tid in enumerate(order)]
    return ops


def undo_changes(before: Doc, after: Doc, made: dict[str, Any]) -> list[dict[str, Any]]:
    """The ops that take back ``made`` (doc_diff.changes), which turned ``before`` into ``after``."""
    if any(t["order"] is not None for t in made["tabs"].values()):
        everything = {tid: [b["id"] for t in (before, after) for x in t["tabs"] if x["id"] == tid for b in x["blocks"]]
                      for tid in made["tabs"]}
        return undo_ops(before, after, {"touched": everything})
    was = {t["id"]: t for t in before["tabs"]}
    # The title, the theme and the tabs; no block is named, so none of a tab that stays is touched.
    ops = undo_ops(before, after, {"touched": {tid: [] for tid in was}})
    for tid, tab in made["tabs"].items():
        if tid not in was:
            continue  # its tab goes as a whole
        # The steps are taken back last, so a property goes back to what it was after them.
        # A block they made goes as a whole.
        stepped = {**was[tid], "blocks": list(was[tid]["blocks"])}
        run(stepped, tab["steps"])
        fresh = {i for s in tab["steps"] for i in (s.get("add"), s["block"]["id"] if "split" in s else None)}
        old = {b["id"]: b for b in stepped["blocks"] if b["id"] not in fresh}
        with_cells = {c["table"] for c in tab["cells"]}
        for props in reversed(tab["set"]):
            block = old.get(props["id"])
            # A status typed into a cell became a choice of its column: taking the cell back leaves the choice.
            if block and not (props["id"] in with_cells and _only_choices(block, props)):
                ops.append({**_undo_set(block, props), "tab": tid})
        for cell in reversed(tab["cells"]):
            if cell["table"] not in old:
                continue
            row = next(r for r in old[cell["table"]]["rows"] if r["id"] == cell["row"])
            ops.append({"op": "update_cell", "tab": tid, **{k: cell[k] for k in ("table", "row", "col")},
                        "value": row["cells"].get(cell["col"], "")})
        ops += [{**to_op(s), "tab": tid} for s in undo_steps(was[tid], tab["steps"])]
    return ops


def _only_choices(table: Block, props: dict[str, Any]) -> bool:
    """Whether all that changed about the columns is which choices they offer."""
    def bare(columns: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{k: v for k, v in c.items() if k != "options"} for c in columns]
    return list(props["set"]) == ["columns"] and bare(props["set"]["columns"]) == bare(table["columns"])


def _undo_set(block: Block, props: dict[str, Any]) -> dict[str, Any]:
    names = [*props["set"], *props["drop"]]
    if block["type"] in TEXT_TYPES or block["type"] == "code" or names == ["columns"]:
        return {"op": "update", "id": block["id"], "set": {n: block[n] for n in names if n in block}}
    return {"op": "replace", "target": block["id"], "blocks": [_plain(block)]}


def undo_steps(tab: Tab, steps: list[Step]) -> list[Step]:
    """The steps that take ``steps`` back, for ``tab`` as it was before them."""
    tab = {**tab, "blocks": list(tab["blocks"])}
    out: list[Step] = []
    for step in steps:
        out = _undo_step(tab["blocks"], step) + out
        run(tab, [step])
    return out


def _undo_step(blocks: list[Block], step: Step) -> list[Step]:
    what = kind(step)
    if what == "add":
        return [{"rm": step["add"], "after": step["after"]}]
    block = next(b for b in blocks if b["id"] == step[what])
    if what == "edit":
        return [{**step, "ops": text_ot.invert(block.get(step["field"], ""), step["ops"])}]
    if what == "split":
        size = len(block["text"]) - step["at"]
        return [{"merge": step["block"]["id"], "to": step["split"], "at": step["at"], "len": size, "tail": 0}]
    if what == "rm":
        return [{"add": step["rm"], "block": _plain(block), "after": step["after"]}]
    again = {k: v for k, v in _plain(block).items() if k != "text"}
    back: list[Step] = [{"split": step["to"], "at": step["at"], "block": again}]
    if step["tail"]:
        # What stood after the joined text goes back to the block it was in.
        between = new_id("b_")
        back += [{"split": step["merge"], "at": step["len"], "block": {"id": between, "type": "paragraph"}},
                 {"merge": between, "to": step["to"], "at": step["at"], "len": step["tail"], "tail": 0}]
    return back


__all__ = ["undo_changes", "undo_ops", "undo_steps"]
