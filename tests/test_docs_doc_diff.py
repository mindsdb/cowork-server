"""What the log records of an edit: enough to make the same change to another copy."""
from __future__ import annotations

import json
import time

import pytest
from doc_edits import CASES, PATH, applied, doc, make, rendered

from cowork.docs import text_ot
from cowork.docs.doc_diff import MAX_ENTRY_BYTES, changes, entry, size, word_edit
from cowork.docs.ops import OP_NAMES, apply_ops


@pytest.mark.parametrize("by, message", [c[1:] for c in CASES], ids=[c[0] for c in CASES])
def test_a_recorded_edit_turns_the_doc_before_into_the_doc_after(by, message):
    before, edit, after = make(by, message)
    kept = json.dumps(before)
    assert applied(before, json.loads(json.dumps(edit))) == after
    assert json.dumps(before) == kept


def test_every_operation_has_an_example():
    assert {op["op"] for _name, _by, message in CASES for op in message} == set(OP_NAMES)


def test_the_shared_file_is_up_to_date():
    assert PATH.read_text(encoding="utf-8") == rendered(), "run: python tests/doc_edits.py"


def _made(*ops: dict, by: str = "user") -> dict:
    before = doc()
    after, result = apply_ops(before, list(ops), tab="t_1", by=by)
    return changes(before, after, result["steps"])


def test_text_the_agent_rewrote_is_recorded_word_by_word():
    made = _made({"op": "replace", "target": "b_lead0001", "markdown": "One big two three."}, by="agent")
    assert made["tabs"]["t_1"]["steps"] == [{"edit": "b_lead0001", "field": "text", "ops": [3, " big"]}]
    assert made["tabs"]["t_1"]["set"] == [] and made["doc"] is None


def test_a_cell_is_recorded_alone():
    (made,) = _made({"op": "update_cell", "table": "b_table001", "row": "r_1", "col": "c_name", "value": "Mate"})["tabs"].values()
    assert made["cells"] == [{"table": "b_table001", "row": "r_1", "col": "c_name", "value": "Mate"}]
    assert made["set"] == [] and made["order"] is None


def test_a_deleted_block_is_recorded_after_one_the_doc_had_before():
    made = _made({"op": "replace", "target": "b_lead0001", "blocks": [{"type": "divider"}, {"type": "divider"}]},
                 {"op": "delete", "target": "b_next0001"})
    before = {None, *(b["id"] for b in doc()["tabs"][0]["blocks"])}
    assert {s["after"] for s in made["tabs"]["t_1"]["steps"] if "rm" in s} <= before


def test_a_tab_no_edit_wrote_is_left_out():
    assert set(_made({"op": "text", "id": "b_lead0001", "field": "text", "edit": ["x"]})["tabs"]) == {"t_1"}


def test_an_edit_too_big_for_the_log_is_recorded_as_a_reload():
    text = "x" * 15_000
    made = _made({"op": "insert", "position": "end", "blocks": [{"type": "paragraph", "text": text} for _ in range(5)]})
    assert size(made) > MAX_ENTRY_BYTES
    who = {"rev": 2, "by": "user", "userId": "ann", "clientId": "w1", "seq": 7}
    assert entry(made, rev=2, by="user", user_id="ann", client_id="w1", seq=7) == {**who, "reload": True}
    assert entry(None, rev=2, by="user", user_id="ann", client_id="w1", seq=7) == {**who, "reload": True}


@pytest.mark.parametrize("old, new, edit", [
    ("one two three", "one 2 three", [3, " 2", {"d": 4}]),
    ("same", "same", []),
    ("", "typed", ["typed"]),
    ("gone", "", [{"d": 4}]),
    ("see {{doc:old name}} now", "see {{doc:new name}} now", [3, " {{doc:new name}}", {"d": 17}]),
    ("a [link](https://a.example/x) b", "a [link](https://b.example/x) b",
     [7, "](https://b.example/x)", {"d": 22}]),
])
def test_text_is_compared_by_words_chips_and_link_addresses(old, new, edit):
    assert word_edit(old, new) == edit and text_ot.apply(old, edit) == new


def test_a_long_block_is_compared_quickly():
    words = [f"word{n % 700}" for n in range(900)]
    old = " ".join(words)
    new = " ".join(w if n % 3 else w.upper() for n, w in enumerate(words))
    started = time.perf_counter()
    edit = word_edit(old, new)
    # 5 ms here; it runs while the doc's lock is held.
    assert time.perf_counter() - started < 0.25
    assert text_ot.apply(old, edit) == new
