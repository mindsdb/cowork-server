"""One edit of every kind, with the doc before and after it, for tests/data/doc_edits.json.

The file is the contract with the editor, which applies the same edits to its own
copy of a doc. Write it again after changing what the log records:

    uv run python tests/doc_edits.py
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path
from unittest.mock import patch

from cowork.docs import markdown, model, ops
from cowork.docs.doc_diff import changes, entry
from cowork.docs.model import SCHEMA, normalize_doc
from cowork.docs.ops import apply_ops
from cowork.docs.steps import run

PATH = Path(__file__).parent / "data" / "doc_edits.json"


def doc() -> dict:
    return normalize_doc({"schema": SCHEMA, "id": "d", "title": "Plan", "rev": 1, "tabs": [
        {"id": "t_1", "title": "Plan", "blocks": [
            {"id": "b_lead0001", "type": "paragraph", "text": "One two three."},
            {"id": "b_next0001", "type": "paragraph", "text": "Four."},
            {"id": "b_task0001", "type": "task", "text": "Buy tea", "done": False},
            {"id": "b_note0001", "type": "callout", "tone": "info", "title": "Note", "text": "Body"},
            {"id": "b_code0001", "type": "code", "language": "python", "code": "x = 1"},
            {"id": "b_table001", "type": "table",
             "columns": [{"id": "c_name", "name": "Name"}, {"id": "c_size", "name": "Size", "kind": "number"},
                         {"id": "c_state", "name": "State", "kind": "status", "options": ["Done"]}],
             "rows": [{"id": "r_1", "cells": {"c_name": "Tea", "c_size": "2", "c_state": "Done"}},
                      {"id": "r_2", "cells": {"c_name": "Ale", "c_size": "1", "c_state": ""}}]},
            {"id": "b_chart001", "type": "chart", "chart": "bar", "title": "Sizes",
             "source": {"table": "b_table001", "x": "Name", "y": ["Size"]}},
        ]},
        {"id": "t_notes001", "title": "Notes", "blocks": [{"id": "b_other001", "type": "paragraph", "text": "Elsewhere."}]},
    ]})


def _new(text: str = "New.") -> dict:
    return {"id": "b_new00001", "type": "paragraph", "text": text}


# (name, who, the operations of one message)
CASES = [
    ("text", "user", [{"op": "text", "id": "b_lead0001", "field": "text", "edit": [4, "and "]}]),
    ("text of a title", "user", [{"op": "text", "id": "b_note0001", "field": "title", "edit": [{"d": 4}]}]),
    ("text of code", "user", [{"op": "text", "id": "b_code0001", "field": "code", "edit": [4, {"d": 1}, "2"]}]),
    ("split", "user", [{"op": "split", "id": "b_lead0001", "at": 4, "block": {"id": "b_new00001", "type": "paragraph"}}]),
    ("merge", "user", [{"op": "merge", "from": "b_next0001", "to": "b_lead0001", "at": 14, "len": 5}]),
    ("insert", "user", [{"op": "insert", "position": {"after": "b_lead0001"}, "blocks": [_new()]}]),
    ("insert first", "user", [{"op": "insert", "position": "start", "blocks": [_new()]}]),
    ("replace, keeping the id", "agent", [{"op": "replace", "target": "b_lead0001", "markdown": "## One four three."}]),
    ("replace by several", "agent", [{"op": "replace", "target": "b_next0001", "markdown": "A.\n\nB."}]),
    ("update text", "user", [{"op": "update", "id": "b_task0001", "set": {"text": "Buy green tea", "done": True}}]),
    ("update type", "user", [{"op": "update", "id": "b_note0001", "set": {"type": "paragraph"}}]),
    ("edit_text", "agent", [{"op": "edit_text", "find": "two", "replace": "2"}]),
    ("delete", "user", [{"op": "delete", "target": ["b_lead0001", "b_task0001"]}]),
    ("delete a chart's table", "user", [{"op": "delete", "target": "b_table001"}]),
    ("move", "user", [{"op": "move", "ids": ["b_chart001"], "position": "start"}]),
    ("update_cell", "user", [{"op": "update_cell", "table": "b_table001", "row": "r_2", "col": "c_state", "value": "Late"}]),
    ("add_rows", "user", [{"op": "add_rows", "table": "b_table001", "rows": [["Gin", "3", ""]]}]),
    ("delete_rows", "user", [{"op": "delete_rows", "table": "b_table001", "rows": ["r_1"]}]),
    ("add_column", "user", [{"op": "add_column", "table": "b_table001", "name": "Who"}]),
    ("update_column", "user", [{"op": "update_column", "table": "b_table001", "col": "c_size", "name": "Litres"}]),
    ("delete_column", "user", [{"op": "delete_column", "table": "b_table001", "col": "c_state"}]),
    ("sort_rows", "user", [{"op": "sort_rows", "table": "b_table001", "col": "c_size"}]),
    ("add_tab", "agent", [{"op": "add_tab", "title": "More", "markdown": "Lead.\n\nEnd."}]),
    ("rename_tab", "user", [{"op": "rename_tab", "tab": "t_notes001", "title": "Loose ends"}]),
    ("delete_tab", "user", [{"op": "delete_tab", "tab": "t_notes001"}]),
    ("move_tab", "user", [{"op": "move_tab", "tab": "t_notes001", "index": 1}]),
    ("rename_doc", "user", [{"op": "rename_doc", "title": "Our plan"}]),
    ("set_theme", "user", [{"op": "set_theme", "theme": {"name": "Ocean", "font": "inter", "text": "#e6e6e6",
                                                   "background": "#1e1f22", "pageWidth": 760, "tabs": "right"}}]),
    ("several at once", "user", [
        {"op": "text", "id": "b_lead0001", "field": "text", "edit": [3, "!"]},
        {"op": "split", "id": "b_lead0001", "at": 4, "block": {"id": "b_new00001", "type": "bullet"}},
        {"op": "update", "id": "b_new00001", "set": {"indent": 1}},
        {"op": "move", "ids": ["b_task0001"], "position": {"after": "b_lead0001"}},
        {"op": "replace", "target": "b_code0001", "blocks": [{"id": "b_new00002", "type": "divider"}]},
        {"op": "insert", "position": {"after": "b_new00002"}, "blocks": [{**_new(), "id": "b_new00003"}]},
        {"op": "delete", "target": "b_next0001"}]),
]


def make(by: str, message: list[dict]) -> tuple[dict, dict, dict]:
    """(the doc before, the log's record of the edit, the doc after), the same every time."""
    ids = itertools.count(1)
    before = doc()
    with patch.object(model, "new_id", lambda prefix: f"{prefix}made{next(ids):04d}"), \
            patch.object(ops, "new_id", model.new_id), patch.object(markdown, "new_id", model.new_id, create=True):
        after, result = apply_ops(before, message, tab="t_1", by=by)
    made = changes(before, after, result["steps"])
    return before, entry(made, rev=after["rev"], by=by, client_id="w1", seq=1), after


def applied(before: dict, edit: dict) -> dict:
    """``before`` with ``edit`` applied, as an editor does it."""
    out = {**before, "rev": edit["rev"]}
    if edit["doc"] is not None:
        out["title"] = edit["doc"]["title"]
        out.pop("theme", None)
        if edit["doc"]["theme"] is not None:
            out["theme"] = edit["doc"]["theme"]
        have = {t["id"]: t for t in before["tabs"]}
        out["tabs"] = [{**have.get(t["id"], {"blocks": []}), **t} for t in edit["doc"]["tabs"]]
    out["tabs"] = [_tab(t, edit["tabs"][t["id"]], edit) if t["id"] in edit["tabs"] else t for t in out["tabs"]]
    return out


def _tab(tab: dict, made: dict, edit: dict) -> dict:
    tab = {**tab, "blocks": list(tab["blocks"])}
    run(tab, made["steps"])
    blocks = {b["id"]: json.loads(json.dumps(b)) for b in tab["blocks"]}
    for cell in made["cells"]:
        row = next(r for r in blocks[cell["table"]]["rows"] if r["id"] == cell["row"])
        row["cells"][cell["col"]] = cell["value"]
    for props in made["set"]:
        block = blocks[props["id"]]
        for name in props["drop"]:
            del block[name]
        block.update(props["set"])
    for block_id in made["touched"]:
        blocks[block_id].update(v=edit["rev"], by=edit["by"])
    return {**tab, "blocks": [blocks[i] for i in made["order"] or [b["id"] for b in tab["blocks"]]]}


def rendered() -> str:
    rows = []
    for name, by, message in CASES:
        _before, edit, after = make(by, message)
        rows.append(json.dumps({"name": name, "edit": edit, "after": after}, ensure_ascii=False))
    return '{"version": 1,\n "before": %s,\n "edits": [\n  %s\n]}\n' % (json.dumps(doc(), ensure_ascii=False), ",\n  ".join(rows))


if __name__ == "__main__":
    PATH.write_text(rendered(), encoding="utf-8")
