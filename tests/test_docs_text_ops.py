"""text, split and merge: the operations people's edits of one text are made of."""
from __future__ import annotations

import pytest

from cowork.docs.model import MAX_BLOCKS_PER_TAB, MAX_TEXT, SCHEMA, DocError, normalize_doc
from cowork.docs.ops import apply_ops

_NEW = {"id": "b_new00001", "type": "paragraph"}


def _doc(*blocks: dict) -> dict:
    return normalize_doc({"schema": SCHEMA, "id": "d", "title": "Plan", "rev": 1, "tabs": [{"id": "t", "title": "Plan", "blocks": [
        *(blocks or ({"id": "a", "type": "paragraph", "text": "one two"}, {"id": "b", "type": "paragraph", "text": "three"}))]}]})


def _blocks(doc: dict) -> list[dict]:
    return doc["tabs"][0]["blocks"]


def _apply(doc: dict, *ops: dict, by: str = "user") -> tuple[dict, dict]:
    return apply_ops(doc, list(ops), tab="t", by=by)


def _refused(doc: dict, *ops: dict, by: str = "user") -> str:
    with pytest.raises(DocError) as refused:
        _apply(doc, *ops, by=by)
    return refused.value.code


def _plain(doc: dict) -> list[dict]:
    return [{k: v for k, v in b.items() if k != "v"} for b in _blocks(doc)]


@pytest.mark.parametrize("new, old", [
    ([{"op": "text", "id": "a", "field": "text", "edit": [3, "!"]}], [{"op": "update", "id": "a", "set": {"text": "one! two"}}]),
    ([{"op": "split", "id": "a", "at": 4, "block": _NEW}],
     [{"op": "update", "id": "a", "set": {"text": "one "}},
      {"op": "insert", "position": {"after": "a"}, "blocks": [{**_NEW, "text": "two"}]}]),
    ([{"op": "merge", "from": "b", "to": "a", "at": 7, "len": 5}],
     [{"op": "update", "id": "a", "set": {"text": "one twothree"}}, {"op": "delete", "target": "b"}]),
], ids=["typing", "Enter", "Backspace"])
def test_the_doc_is_the_one_the_older_operations_make(new, old):
    assert _plain(_apply(_doc(), *new)[0]) == _plain(_apply(_doc(), *old)[0])


def test_a_result_names_the_blocks_written_and_removed():
    doc, result = _apply(_doc(), {"op": "merge", "from": "b", "to": "a", "at": 7, "len": 5})
    assert result["touched"] == {"t": ["a"]} and result["removed"] == {"t": ["b"]}
    assert _blocks(doc)[0]["v"] == 2 and _blocks(doc)[0]["by"] == "user"


def test_a_callouts_title_and_code_take_text_edits():
    doc = _doc({"id": "a", "type": "callout", "title": "Note", "text": "x"}, {"id": "b", "type": "code", "code": "x = 1"})
    done, _ = _apply(doc, {"op": "text", "id": "a", "field": "title", "edit": [4, "!"]},
                     {"op": "text", "id": "b", "field": "code", "edit": [4, {"d": 1}, "2"]})
    assert _blocks(done)[0]["title"] == "Note!" and _blocks(done)[1]["code"] == "x = 2"
    emptied, _ = _apply(doc, {"op": "text", "id": "a", "field": "title", "edit": [{"d": 4}]})
    assert "title" not in _blocks(emptied)[0]


@pytest.mark.parametrize("op", [
    {"op": "text", "id": "a", "field": "text", "edit": ["x"]},
    {"op": "split", "id": "a", "at": 0, "block": _NEW},
    {"op": "merge", "from": "b", "to": "a", "at": 7, "len": 5},
])
def test_the_agent_has_no_such_operations(op):
    assert _refused(_doc(), op, by="agent") == "bad_op"


@pytest.mark.parametrize("op, code", [
    ({"op": "text", "id": "a", "field": "level", "edit": ["x"]}, "bad_op"),
    ({"op": "text", "id": "a", "field": "code", "edit": ["x"]}, "gone"),
    ({"op": "text", "id": "a", "field": "text", "edit": [0]}, "bad_op"),
    ({"op": "text", "id": "a", "field": "text", "edit": [8, "x"]}, "reload"),
    ({"op": "text", "id": "nope", "field": "text", "edit": ["x"]}, "gone"),
    ({"op": "text", "id": "a", "field": "text", "edit": ["x" * MAX_TEXT]}, "too_long"),
    ({"op": "split", "id": "a", "at": -1, "block": _NEW}, "bad_op"),
    ({"op": "split", "id": "a", "at": 9, "block": _NEW}, "reload"),
    ({"op": "split", "id": "a", "at": 1, "block": {**_NEW, "id": "b"}}, "bad_op"),
    ({"op": "split", "id": "a", "at": 1, "block": {**_NEW, "type": "divider"}}, "bad_op"),
    ({"op": "split", "id": "a", "at": 1}, "bad_op"),
    ({"op": "merge", "from": "b", "to": "a", "at": 6, "len": 5}, "reload"),
    ({"op": "merge", "from": "b", "to": "a", "at": 7, "len": 4}, "reload"),
    ({"op": "merge", "from": "a", "to": "a", "at": 7, "len": 7}, "reload"),
    ({"op": "merge", "from": "b", "to": "a"}, "bad_op"),
])
def test_what_does_not_fit_is_refused(op, code):
    assert _refused(_doc(), op) == code


def test_a_split_id_already_used_in_another_tab_is_refused():
    doc, _ = _apply(_doc(), {"op": "add_tab", "title": "More", "blocks": [{**_NEW, "text": "x"}]})
    assert _refused(doc, {"op": "split", "id": "a", "at": 1, "block": _NEW}) == "bad_op"


def test_a_tab_full_of_blocks_takes_no_split():
    doc = _doc(*({"id": f"b{n}", "type": "paragraph", "text": "xy"} for n in range(MAX_BLOCKS_PER_TAB)))
    assert _refused(doc, {"op": "split", "id": "b0", "at": 1, "block": _NEW}) == "too_big"


def test_joining_a_callout_with_a_title_would_lose_the_title():
    doc = _doc({"id": "a", "type": "paragraph", "text": "one"}, {"id": "b", "type": "callout", "title": "Note", "text": "x"})
    assert _refused(doc, {"op": "merge", "from": "b", "to": "a", "at": 3, "len": 1}) == "bad_op"


def test_operations_of_one_message_build_on_each_other():
    doc, result = _apply(_doc(), {"op": "split", "id": "a", "at": 4, "block": _NEW},
                         {"op": "text", "id": "b_new00001", "field": "text", "edit": [3, "!"]},
                         {"op": "merge", "from": "b", "to": "b_new00001", "at": 4, "len": 5})
    assert [b["text"] for b in _blocks(doc)] == ["one ", "two!three"]
    assert [next(iter(s)) for s in result["steps"]["t"]] == ["split", "edit", "merge"]
