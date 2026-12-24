"""What one edit changed in a doc, as the log keeps it and editors apply it.

``changes`` answers {"doc", "tabs"}:
  doc    {"title", "theme", "tabs": [{"id", "title"}]} when any of them changed, else None.
         A tab it lists for the first time starts empty; one it leaves out is gone.
  tabs   {tab id: {"steps", "cells", "set", "order", "touched"}}, applied in this order:
    steps    text, new and deleted blocks (cowork.docs.steps)
    cells    [{"table", "row", "col", "value"}], for a table that kept its rows and columns
    set      [{"id", "set": {…}, "drop": [names]}]: the other properties of blocks that stay
    order    all the block ids, only when the steps leave them in another order
    touched  the blocks the edit wrote: they take its rev and author

``entry`` makes it one edit of the log, with who made it. An edit too big for the
log, and one that replaced the whole doc, is only {"reload": true}: whoever meets
it reads the doc again.
"""

from __future__ import annotations

import difflib
import json
import re
from typing import Any

from . import text_ot
from .model import Block, Doc, DocError, Tab
from .steps import EDIT_FIELDS, Step, has_field, run

# A chip ({{…}}) and a link's address stay whole: half of one is not Markdown.
# A word takes the space before it along, so spaces alone never match up two texts.
_TOKENS = re.compile(r"\s*(?:\{\{[^{}]*\}\}|\]\([^()\s]*\)|\w+|[^\w\s])|\s+")
# Past this many pairs of words the comparison would hold the doc's lock too long.
_MOST_PAIRS = 4_000_000
MAX_ENTRY_BYTES = 64 * 1024


def word_edit(old: str, new: str) -> text_ot.Edit:
    """The edit that turns ``old`` into ``new``, word by word."""
    a, b = _TOKENS.findall(old), _TOKENS.findall(new)
    head = 0
    while head < min(len(a), len(b)) and a[head] == b[head]:
        head += 1
    tail = 0
    while tail < min(len(a), len(b)) - head and a[-1 - tail] == b[-1 - tail]:
        tail += 1
    start = sum(map(len, a[:head]))
    a, b = a[head:len(a) - tail], b[head:len(b) - tail]
    edit: text_ot.Edit = [start] if start else []
    if len(a) * len(b) > _MOST_PAIRS:
        blocks = [("replace", 0, len(a), 0, len(b))]
    else:
        blocks = difflib.SequenceMatcher(None, a, b).get_opcodes()
    for what, i, j, k, m in blocks:
        was, now = "".join(a[i:j]), "".join(b[k:m])
        if what == "equal":
            edit.append(len(was))
            continue
        if now:
            edit.append(now)
        if was:
            edit.append({"d": len(was)})
    return text_ot.check(edit)


def changes(before: Doc, after: Doc, steps: dict[str, list[Step]] | None = None) -> dict[str, Any]:
    """What turned ``before`` into ``after`` (see the module docstring). ``steps``: those
    apply_ops recorded, by tab; the rest is found by comparing."""
    was = {t["id"]: t for t in before["tabs"]}
    tabs = {}
    for tab in after["tabs"]:
        old = was.get(tab["id"]) or {"id": tab["id"], "blocks": []}
        found = _tab_changes(old, tab, (steps or {}).get(tab["id"]) or [], after["rev"])
        if found is not None:
            tabs[tab["id"]] = found
    return {"doc": _frame(after) if _frame(before) != _frame(after) else None, "tabs": tabs}


def entry(made: dict[str, Any] | None, *, rev: int, by: str, user_id: str | None = None,
          client_id: str | None = None, seq: int | None = None) -> dict[str, Any]:
    """The log's record of one edit: ``made`` (``changes``), or a reload for None."""
    who = {"rev": rev, "by": by, "userId": user_id, "clientId": client_id, "seq": seq}
    if made is None or size({**who, **made}) > MAX_ENTRY_BYTES:
        return as_reload(who)
    return {**who, **made}


def as_reload(edit: dict[str, Any]) -> dict[str, Any]:
    """``edit`` without what it changed; who made it and its number stay."""
    return {**{k: edit[k] for k in ("rev", "by", "userId", "clientId", "seq")}, "reload": True}


def size(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _frame(doc: Doc) -> dict[str, Any]:
    return {"title": doc["title"], "theme": doc.get("theme"),
            "tabs": [{"id": t["id"], "title": t["title"]} for t in doc["tabs"]]}


def _tab_changes(before: Tab, after: Tab, recorded: list[Step], rev: int) -> dict[str, Any] | None:
    if before["blocks"] == after["blocks"]:
        return None
    now = {**before, "blocks": list(before["blocks"])}
    try:
        for step in recorded:
            if "rm" in step and step["after"] != _above(now["blocks"], step["rm"]):
                raise DocError("gone", "the block above came with an op no step describes.")
            run(now, [step])
        steps = list(recorded)
    except DocError:
        # An op no step describes came between them (a block replaced, then one put
        # after the new one): compare the whole tab instead.
        now, steps = {**before, "blocks": list(before["blocks"])}, []
    kept = {b["id"] for b in after["blocks"]}
    rest = []
    last = None
    for b in now["blocks"]:
        if b["id"] in kept:
            last = b["id"]
        else:
            rest.append({"rm": b["id"], "after": last})
    have = {b["id"] for b in now["blocks"]}
    last = None
    for b in after["blocks"]:
        if b["id"] not in have:
            rest.append({"add": b["id"], "block": b, "after": last})
        last = b["id"]
    run(now, rest)
    steps += rest
    cells: list[dict[str, Any]] = []
    props: list[dict[str, Any]] = []
    left = {b["id"]: b for b in now["blocks"]}
    for b in after["blocks"]:
        if left[b["id"]] is not b:
            _block_changes(left[b["id"]], b, steps, cells, props)
    order = [b["id"] for b in after["blocks"]]
    return {
        "steps": steps, "cells": cells, "set": props,
        "order": order if [b["id"] for b in now["blocks"]] != order else None,
        "touched": [b["id"] for b in after["blocks"] if b.get("v") == rev],
    }


def _above(blocks: list[Block], block_id: str) -> str | None:
    above = None
    for b in blocks:
        if b["id"] == block_id:
            break
        above = b["id"]
    return above


def _block_changes(old: Block, new: Block, steps: list[Step], cells: list[dict[str, Any]],
                   props: list[dict[str, Any]]) -> None:
    """Add what turns ``old`` into ``new`` to the lists it belongs to."""
    skip = {"id", "v", "by"}
    for field in EDIT_FIELDS:
        if has_field(old, field) and has_field(new, field):
            skip.add(field)
            if old.get(field, "") != new.get(field, ""):
                steps.append({"edit": new["id"], "field": field,
                              "ops": word_edit(old.get(field, ""), new.get(field, ""))})
    if old["type"] == new["type"] == "table" and _same_grid(old, new):
        skip.add("rows")
        for was, now in zip(old["rows"], new["rows"], strict=True):
            cells += [{"table": new["id"], "row": now["id"], "col": col, "value": value}
                      for col, value in now["cells"].items() if was["cells"].get(col) != value]
    changed = {k: v for k, v in new.items() if k not in skip and (k not in old or old[k] != v)}
    dropped = sorted(old.keys() - new.keys() - skip)
    if changed or dropped:
        props.append({"id": new["id"], "set": changed, "drop": dropped})


def _same_grid(old: Block, new: Block) -> bool:
    return ([c["id"] for c in old["columns"]] == [c["id"] for c in new["columns"]]
            and [r["id"] for r in old["rows"]] == [r["id"] for r in new["rows"]])


__all__ = ["as_reload", "changes", "entry", "size", "word_edit"]
