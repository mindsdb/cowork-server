"""Which edit of each client a doc holds: what is kept in the file, and what readers see of it."""
from __future__ import annotations

from cowork.docs import applied
from cowork.docs.model import normalize_doc
from cowork.docs.ops import build_new_doc


def test_a_clients_last_edit_is_found_by_person_and_client():
    doc = build_new_doc("Plan", markdown="Lead.")
    applied.record(doc, "ann", "tab-1", seq=3, rev=7)
    applied.record(doc, "ann", "tab-1", seq=4, rev=9)
    assert applied.last(doc, "ann", "tab-1") == (4, 9)
    # Someone else naming the same client neither sees nor moves its number.
    assert applied.last(doc, "bob", "tab-1") is None
    applied.record(doc, "bob", "tab-1", seq=1, rev=10)
    assert applied.last(doc, "ann", "tab-1") == (4, 9)


def test_only_the_last_clients_are_kept_and_the_newest_rev_let_go_is_known():
    doc = build_new_doc("Plan", markdown="Lead.")
    for n in range(applied.KEPT_CLIENTS + 2):
        applied.record(doc, None, f"tab-{n}", seq=1, rev=n + 2)
    assert applied.last(doc, None, "tab-0") is None and applied.last(doc, None, "tab-2") == (1, 4)
    assert applied.evicted_rev(doc) == 3


def test_a_client_that_writes_again_is_not_the_first_to_go():
    doc = build_new_doc("Plan", markdown="Lead.")
    for n in range(applied.KEPT_CLIENTS):
        applied.record(doc, None, f"tab-{n}", seq=1, rev=n + 2)
    applied.record(doc, None, "tab-0", seq=2, rev=100)
    applied.record(doc, None, "new", seq=1, rev=101)
    assert applied.last(doc, None, "tab-0") == (2, 100) and applied.last(doc, None, "tab-1") is None


def test_the_field_survives_a_load_and_a_damaged_one_reads_as_none():
    doc = build_new_doc("Plan", markdown="Lead.")
    applied.record(doc, "ann", "tab-1", seq=3, rev=7)
    assert applied.last(normalize_doc(doc), "ann", "tab-1") == (3, 7)
    for bad in ("x", [], {"clients": "x"}, {"clients": [["c1", "3", 7], ["c1"], None]}, {"evicted": True}):
        assert applied.FIELD not in normalize_doc({**doc, applied.FIELD: bad})


def test_readers_never_get_the_field():
    doc = build_new_doc("Plan", markdown="Lead.")
    applied.record(doc, "ann", "tab-1", seq=3, rev=7)
    assert applied.FIELD not in applied.without_applied(doc) and applied.FIELD in doc


def test_the_newest_rev_let_go_survives_a_load():
    doc = build_new_doc("Plan", markdown="Lead.")
    for stored in ({"clients": [], "evicted": 5}, {"evicted": 5}):
        assert applied.evicted_rev(normalize_doc({**doc, applied.FIELD: stored})) == 5


def test_entries_that_are_sound_survive_beside_damaged_ones():
    doc = build_new_doc("Plan", markdown="Lead.")
    stored = {"clients": [["c1"], ["c1", 3, 7], None, ["c2", "1", 2]], "evicted": "x"}
    loaded = normalize_doc({**doc, applied.FIELD: stored})
    assert loaded[applied.FIELD] == {"clients": [["c1", 3, 7]], "evicted": 0}


def test_an_overlong_list_is_cut_and_the_revs_let_go_are_known():
    doc = build_new_doc("Plan", markdown="Lead.")
    clients = [[f"c{n}", 1, n + 2] for n in range(applied.KEPT_CLIENTS + 2)]
    loaded = normalize_doc({**doc, applied.FIELD: {"clients": clients, "evicted": 1}})
    assert loaded[applied.FIELD]["clients"] == clients[2:] and applied.evicted_rev(loaded) == 3


def test_the_field_names_neither_the_person_nor_the_client():
    doc = build_new_doc("Plan", markdown="Lead.")
    applied.record(doc, "ann", "tab-1", seq=3, rev=7)
    assert "ann" not in str(doc[applied.FIELD]) and "tab-1" not in str(doc[applied.FIELD])
