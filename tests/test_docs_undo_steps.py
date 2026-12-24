"""The undo an editor that edits together with others gets."""
from __future__ import annotations

import pytest
from doc_edits import CASES, doc

from cowork.docs.doc_diff import changes
from cowork.docs.ops import apply_ops
from cowork.docs.undo import undo_changes


_TABLE = {"id": "b_new00002", "type": "table", "columns": [{"id": "c_new", "name": "A"}],
          "rows": [{"id": "r_new", "cells": {"c_new": "x"}}]}


def _edit(current: dict, *ops: dict) -> tuple[dict, list[dict]]:
    """The doc after ``ops``, and what takes them back."""
    after, result = apply_ops(current, list(ops), tab="t_1", by="user")
    return after, undo_changes(current, after, changes(current, after, result["steps"]))


def _reads(d: dict) -> dict:
    def plain(b: dict) -> dict:
        return {k: v for k, v in b.items() if k not in ("v", "by")}
    return {"title": d["title"], "theme": d.get("theme"),
            "tabs": [{**t, "blocks": [plain(b) for b in t["blocks"]]} for t in d["tabs"]]}


@pytest.mark.parametrize("message", [c[2] for c in CASES if c[1] == "user" and c[0] != "update_cell"],
                         ids=[c[0] for c in CASES if c[1] == "user" and c[0] != "update_cell"])
def test_undo_brings_the_doc_back(message):
    before = doc()
    after, undo = _edit(before, *message)
    back, _ = _edit(after, *undo)
    assert _reads(back) == _reads(before)


@pytest.mark.parametrize("message", [
    [{"op": "merge", "from": "b_next0001", "to": "b_lead0001", "at": 4, "len": 5, "tail": 10}],
    [{"op": "insert", "position": "end", "blocks": [{"id": "b_new00001", "type": "task", "text": "New"}]},
     {"op": "update", "id": "b_new00001", "set": {"done": True}}],
    [{"op": "insert", "position": "end", "markdown": "| A |\n| --- |\n| x |"},
     {"op": "insert", "position": "end", "blocks": [_TABLE]},
     {"op": "update_cell", "table": "b_new00002", "row": "r_new", "col": "c_new", "value": "y"}],
    [{"op": "replace", "target": "b_lead0001", "blocks": [{"id": "b_new00001", "type": "paragraph", "text": "New."},
                                                         {"id": "b_new00003", "type": "paragraph", "text": "Newer."}]},
     {"op": "delete", "target": "b_next0001"}],
    [{"op": "update_cell", "table": "b_table001", "row": "r_1", "col": "c_name", "value": "Mate"},
     {"op": "update_column", "table": "b_table001", "col": "c_name", "name": "Renamed"}],
    [{"op": "delete", "target": "b_table001"}, {"op": "insert", "position": "start", "blocks": [{**_TABLE, "id": "b_table001"}]},
     {"op": "update_cell", "table": "b_table001", "row": "r_new", "col": "c_new", "value": "y"}],
], ids=["merge into the middle", "a block made and changed", "a table made and filled", "a block replaced, the next deleted",
        "a cell and its column's name", "a table made again and filled"])
def test_undo_of_what_an_editor_seldom_sends_brings_the_doc_back(message):
    before = doc()
    after, undo = _edit(before, *message)
    assert _reads(_edit(after, *undo)[0]) == _reads(before)


def test_undo_of_a_title_typed_and_then_dropped_brings_the_title_back():
    note = {"id": "b_note0001", "type": "callout", "title": "Title", "text": "Body"}
    before, _ = _edit(doc(), {"op": "insert", "position": "end", "blocks": [note]})
    after, undo = _edit(before, {"op": "text", "id": note["id"], "field": "title", "edit": [2, "x"]},
                        {"op": "update", "id": note["id"], "set": {"type": "paragraph"}})
    assert _reads(_edit(after, *undo)[0]) == _reads(before)


@pytest.mark.parametrize("message, undo", [
    ([{"op": "text", "id": "b_lead0001", "field": "text", "edit": [4, "and ", {"d": 3}]}],
     [{"op": "text", "tab": "t_1", "id": "b_lead0001", "field": "text", "edit": [4, {"d": 4}, "two"]}]),
    ([{"op": "split", "id": "b_lead0001", "at": 4, "block": {"id": "b_new00001", "type": "paragraph"}}],
     [{"op": "merge", "tab": "t_1", "from": "b_new00001", "to": "b_lead0001", "at": 4, "len": 10, "tail": 0}]),
    ([{"op": "merge", "from": "b_next0001", "to": "b_lead0001", "at": 14, "len": 5}],
     [{"op": "split", "tab": "t_1", "id": "b_lead0001", "at": 14, "block": {"id": "b_next0001", "type": "paragraph"}}]),
    ([{"op": "update", "id": "b_task0001", "set": {"done": True}}],
     [{"op": "update", "tab": "t_1", "id": "b_task0001", "set": {"done": False}}]),
    ([{"op": "update_cell", "table": "b_table001", "row": "r_2", "col": "c_state", "value": "Late"}],
     [{"op": "update_cell", "tab": "t_1", "table": "b_table001", "row": "r_2", "col": "c_state", "value": ""}]),
], ids=["text", "split", "merge", "tick", "cell"])
def test_undo_names_only_what_the_edit_changed(message, undo):
    assert _edit(doc(), *message)[1] == undo


def test_a_column_made_wider_is_put_back_without_the_rows():
    (undo,) = _edit(doc(), {"op": "update_column", "table": "b_table001", "col": "c_size", "width": 200})[1]
    assert undo["op"] == "update" and list(undo["set"]) == ["columns"]


def test_a_table_whose_rows_changed_is_put_back_whole():
    (undo,) = _edit(doc(), {"op": "delete_rows", "table": "b_table001", "rows": ["r_1"]})[1]
    assert undo["op"] == "replace" and undo["target"] == "b_table001"


def test_undoing_a_tick_keeps_what_someone_wrote_beside_it():
    ticked, undo = _edit(doc(), {"op": "update", "id": "b_task0001", "set": {"done": True}})
    typed, _ = apply_ops(ticked, [{"op": "text", "id": "b_task0001", "field": "text", "edit": [7, " now"]}], tab="t_1", by="user")
    back, _ = apply_ops(typed, undo, tab="t_1", by="user")
    task = back["tabs"][0]["blocks"][2]
    assert task["done"] is False and task["text"] == "Buy tea now"
