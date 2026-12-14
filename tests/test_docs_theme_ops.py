"""The person's ``set_theme`` op: what it writes, who may send it, its undo, and the history line."""
from __future__ import annotations

import pytest

from cowork.docs import history
from cowork.docs.changes import describe
from cowork.docs.model import DocError
from cowork.docs.ops import AGENT_OP_NAMES, apply_ops, build_new_doc
from cowork.docs.prompt import EDIT_DOC_SCHEMA
from cowork.docs.service import apply, create_doc
from cowork.docs.store import load_doc
from cowork.docs.undo import undo_ops

DARK = {"name": "Dark", "font": "inter", "text": "#e6e6e6", "background": "#1e1f22", "pageWidth": 760, "tabs": "left"}
CUSTOM = {**DARK, "name": "Custom", "font": "mono", "pageWidth": 1000, "tabs": "right"}


def _doc(theme=None):
    doc = build_new_doc("Plan", markdown="Lead.", by="user")
    if theme is not None:
        doc, _ = apply_ops(doc, [{"op": "set_theme", "theme": theme}], by="user")
    return doc


def test_set_theme_writes_the_validated_theme_and_bumps_the_rev():
    doc = _doc()
    new, result = apply_ops(doc, [{"op": "set_theme", "theme": {**DARK, "text": "#E6E6E6", "x": 1}}], by="user")
    assert new["theme"] == DARK
    assert new["rev"] == doc["rev"] + 1
    assert result["touched"] == {} and result["removed"] == {}


def test_set_theme_replaces_the_whole_theme():
    new, _ = apply_ops(_doc(DARK), [{"op": "set_theme", "theme": CUSTOM}], by="user")
    assert new["theme"] == CUSTOM


def test_a_null_theme_removes_the_key():
    new, _ = apply_ops(_doc(DARK), [{"op": "set_theme", "theme": None}], by="user")
    assert "theme" not in new


def test_a_missing_theme_key_is_refused():
    with pytest.raises(DocError) as err:
        apply_ops(_doc(DARK), [{"op": "set_theme"}], by="user")
    assert err.value.code == "bad_op" and "theme" in err.value.message


def test_an_invalid_theme_is_refused_and_names_the_field():
    with pytest.raises(DocError) as err:
        apply_ops(_doc(), [{"op": "set_theme", "theme": {**DARK, "pageWidth": True}}], by="user")
    assert err.value.code == "bad_op" and "pageWidth" in err.value.message


def test_the_agent_cannot_send_set_theme_and_is_not_told_it_exists():
    with pytest.raises(DocError) as err:
        apply_ops(_doc(), [{"op": "set_theme", "theme": DARK}], by="agent")
    assert err.value.code == "bad_op"
    assert "set_theme" not in err.value.message.split("one of ", 1)[1]


def test_the_agents_op_list_and_tool_schema_leave_set_theme_out():
    assert "set_theme" not in AGENT_OP_NAMES and "rename_doc" in AGENT_OP_NAMES
    enum = EDIT_DOC_SCHEMA["properties"]["ops"]["items"]["properties"]["op"]["enum"]
    assert enum == list(AGENT_OP_NAMES)
    with pytest.raises(DocError) as err:
        apply_ops(_doc(), [{"op": "explode"}], by="user")
    assert "set_theme" not in err.value.message


@pytest.mark.parametrize("before, after", [(None, DARK), (DARK, CUSTOM), (DARK, None)])
def test_undo_puts_back_the_previous_theme_or_removes_it(before, after):
    doc = _doc(before)
    new, result = apply_ops(doc, [{"op": "set_theme", "theme": after}], by="user")
    undo = undo_ops(doc, new, result)
    assert undo == [{"op": "set_theme", "theme": before}]
    back, _ = apply_ops(new, undo, by="user")
    assert back.get("theme") == doc.get("theme")
    assert ("theme" in back) == (before is not None)


def test_an_edit_that_leaves_the_theme_alone_has_no_theme_undo():
    doc = _doc(DARK)
    lead = doc["tabs"][0]["blocks"][0]
    new, result = apply_ops(doc, [{"op": "update", "id": lead["id"], "set": {"text": "Edited."}}], by="user")
    assert all(op["op"] != "set_theme" for op in undo_ops(doc, new, result))


# ---------------------------------------------------------------- history


def test_a_theme_change_is_named_in_the_history_alone_and_beside_other_changes():
    doc = _doc()
    themed, _ = apply_ops(doc, [{"op": "set_theme", "theme": DARK}], by="user")
    assert describe(doc, themed) == "Changed the appearance"
    lead = themed["tabs"][0]["blocks"][0]
    both, _ = apply_ops(doc, [{"op": "set_theme", "theme": DARK},
                              {"op": "update", "id": lead["id"], "set": {"text": "Edited."}}], by="user")
    assert describe(doc, both) == "Changed the appearance, and 1 more change"


def test_restoring_a_version_brings_back_its_theme(tmp_path):
    made = create_doc(tmp_path / "artifacts", title="Plan", markdown="Lead.", by="agent", turn="reply-1")
    apply(made.folder, [{"op": "set_theme", "theme": DARK}], by="user")
    restored, replaced = history.restore(made.folder, 1)
    assert "theme" not in restored and "theme" not in load_doc(made.folder)
    back, _ = history.restore(made.folder, replaced)
    assert back["theme"] == DARK == load_doc(made.folder)["theme"]
