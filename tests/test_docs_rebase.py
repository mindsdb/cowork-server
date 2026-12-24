"""A late edit: made on an older doc, it lands where its author meant it, or is refused."""
from __future__ import annotations

import json
import time

import pytest

from cowork.docs import changelog, rebase, service, store
from cowork.docs.changelog import LogUnavailable, MemoryChangeLog, State
from cowork.docs.history import restore_change
from cowork.docs.model import DocError
from cowork.docs.redis_changelog import RedisChangeLog
from cowork.docs.service import changes_since, create_doc, ops_change
from cowork.docs.store import DOC_FILENAME, Write, load_doc, mutate_batch, read_doc
from cowork.turnqueue.redis_client import build_sync_redis

_NEW = {"id": "b_new00001", "type": "paragraph"}


class Room:
    """One doc, its log, and people editing it from the state they last read."""

    def __init__(self, folder, log) -> None:
        self.folder, self.log = folder, log
        self.tab = load_doc(folder)["tabs"][0]["id"]

    def now(self) -> State:
        return read_doc(self.folder)[1]

    def ids(self) -> list[str]:
        return [b["id"] for b in load_doc(self.folder)["tabs"][0]["blocks"]]

    def texts(self) -> list[str]:
        return [b.get("text", b["type"]) for b in load_doc(self.folder)["tabs"][0]["blocks"]]

    def write(self, *ops: dict, who: str = "ann", base: State | None = None, by: str = "user", if_rev: int | None = None) -> Write:
        change = ops_change(list(ops), tab=self.tab, by=by, if_rev=if_rev, base=base, user_id=who, client_id=f"{who}-tab")
        return Write(change, by, user_id=who, client_id=f"{who}-tab", turn="t1" if by == "agent" else None)

    def batch(self, *writes: Write, **options) -> list:
        return mutate_batch(self.folder, list(writes), log=self.log, **options)

    def edit(self, *ops: dict, **fields):
        [out] = self.batch(self.write(*ops, **fields))
        if isinstance(out, Exception):
            raise out
        return out

    def refused(self, *ops: dict, **fields) -> str:
        with pytest.raises(DocError) as refused:
            self.edit(*ops, **fields)
        return refused.value.code


@pytest.fixture
def room(tmp_path):
    made = create_doc(tmp_path / "artifacts", title="Plan", markdown="one two\n\nthree\n\nfour", by="user")
    return Room(made.folder, MemoryChangeLog())


def _type(block: str, *edit) -> dict:
    return {"op": "text", "id": block, "field": "text", "edit": list(edit)}


# ---------------------------------------------------------------- text


def test_two_people_typing_in_one_block_keep_both_texts(room):
    a, base = room.ids()[0], room.now()
    room.edit(_type(a, 3, "!"), who="ann", base=base)
    room.edit(_type(a, 7, "?"), who="bob", base=base)
    assert room.texts()[0] == "one! two?"


def test_edits_of_one_batch_are_carried_over_each_other(room):
    a, base = room.ids()[0], room.now()
    done = room.batch(*(room.write(_type(a, 3, sign), who=who, base=base) for who, sign in (("ann", "1"), ("bob", "2"), ("cat", "3"))))
    assert [d.doc["rev"] for d in done] == [2, 3, 4] and room.texts()[0] == "one123 two"


def test_text_is_carried_over_what_the_agent_rewrote(room):
    a, base = room.ids()[0], room.now()
    room.edit({"op": "replace", "target": a, "markdown": "one big two"}, by="agent")
    room.edit(_type(a, 7, "?"), who="bob", base=base)
    assert room.texts()[0] == "one big two?"


def test_typing_follows_its_text_through_a_split_and_a_merge(room):
    a, b, _c = room.ids()
    base = room.now()
    room.edit({"op": "split", "id": a, "at": 4, "block": _NEW}, base=base)
    room.edit({"op": "merge", "from": b, "to": _NEW["id"], "at": 3, "len": 5}, base=room.now())
    room.edit(_type(a, 7, "?"), _type(b, "* "), who="bob", base=base)
    assert room.texts() == ["one ", "two?* three", "four"]


# ---------------------------------------------------------------- other operations


def test_a_message_is_applied_whole_or_not_at_all(room):
    a, b, _c = room.ids()
    base = room.now()
    room.edit({"op": "delete", "target": b}, base=base)
    before = (room.folder / DOC_FILENAME).read_bytes()
    assert room.refused(_type(a, "X"), _type(b, "Y"), _type(a, "Z"), who="bob", base=base) == "gone"
    assert (room.folder / DOC_FILENAME).read_bytes() == before


@pytest.mark.parametrize("op", [
    lambda b: {"op": "delete", "target": b},
    lambda b: {"op": "delete", "target": [b]},
    lambda b: {"op": "replace", "target": b, "blocks": [{"type": "divider"}]},
], ids=["delete", "delete a list", "replace"])
def test_a_block_someone_changed_is_not_deleted_or_replaced(room, op):
    b, base = room.ids()[1], room.now()
    room.edit(_type(b, "X"), base=base)
    assert room.refused(op(b), who="bob", base=base) == "changed" and room.texts()[1] == "Xthree"


def test_a_table_whose_cell_someone_changed_is_not_deleted(room):
    room.edit({"op": "insert", "position": "end", "markdown": "| A |\n| --- |\n| x |"}, base=room.now())
    table, base = room.ids()[-1], room.now()
    room.edit({"op": "update_cell", "table": table, "row": 0, "col": 0, "value": "y"}, base=base)
    assert room.refused({"op": "delete", "target": table}, who="bob", base=base) == "changed"


def test_a_tab_someone_wrote_in_is_not_deleted(room):
    made = room.edit({"op": "add_tab", "title": "More", "markdown": "Text."}, base=room.now()).result["results"][0]
    base = room.now()
    room.edit({**_type(made["ids"][0], "X"), "tab": made["tab"]}, base=base)
    assert room.refused({"op": "delete_tab", "tab": made["tab"]}, who="bob", base=base) == "changed"
    room.edit({"op": "delete_tab", "tab": made["tab"]}, who="bob", base=room.now())


@pytest.mark.parametrize("op", [
    lambda b: {"op": "update", "id": b, "set": {"type": "bullet"}},
    lambda b: {"op": "move", "ids": [b], "position": "start"},
    lambda b: {"op": "replace", "target": b, "markdown": "x"},
], ids=["update", "move", "replace"])
def test_an_edit_of_a_block_someone_deleted_is_refused(room, op):
    b, base = room.ids()[1], room.now()
    room.edit({"op": "delete", "target": b}, base=base)
    assert room.refused(op(b), who="bob", base=base) == "gone"


def test_a_whole_text_does_not_wipe_out_what_others_typed(room):
    b, base = room.ids()[1], room.now()
    room.edit(_type(b, "X"), base=base)
    assert room.refused({"op": "update", "id": b, "set": {"text": "mine"}}, who="bob", base=base) == "changed"
    # A property is the last one's to set.
    room.edit({"op": "update", "id": b, "set": {"type": "bullet"}}, who="bob", base=base)
    assert room.texts()[1] == "Xthree"


_SPLIT = {"op": "split", "at": 4, "block": _NEW}


@pytest.mark.parametrize("typed_in, ops", [
    (0, lambda a, b: [{**_SPLIT, "id": a}, {"op": "replace", "target": _NEW["id"], "markdown": "two"}]),
    (0, lambda a, b: [{**_SPLIT, "id": a}, {"op": "update", "id": _NEW["id"], "set": {"text": "two"}}]),
    (1, lambda a, b: [{"op": "merge", "from": b, "to": a, "at": 7, "len": 5}, {"op": "replace", "target": a, "markdown": "x"}]),
], ids=["split, replace", "split, whole text", "merge, replace"])
def test_a_message_that_moved_someones_text_does_not_then_overwrite_it(room, typed_in, ops):
    a, b, _c = room.ids()
    base = room.now()
    room.edit(_type([a, b][typed_in], 5, "BOB"), who="bob", base=base)
    assert room.refused(*ops(a, b), base=base) == "changed" and "BOB" in "".join(room.texts())


@pytest.fixture
def grid(room):
    """A table of two rows and two columns."""
    room.edit({"op": "insert", "position": "end", "markdown": "| A | B |\n| --- | --- |\n| x | y |\n| z | w |"}, base=room.now())
    return load_doc(room.folder)["tabs"][0]["blocks"][-1]


def _cell(grid: dict, row: int, col: int) -> dict:
    return {"op": "update_cell", "table": grid["id"], "row": grid["rows"][row]["id"], "col": grid["columns"][col]["id"],
            "value": "BOB"}


def _delete_row(grid: dict, row: int | str) -> dict:
    return {"op": "delete_rows", "table": grid["id"], "rows": [row if isinstance(row, str) else grid["rows"][row]["id"]]}


@pytest.mark.parametrize("op", [
    lambda g: _delete_row(g, 0),
    lambda g: {"op": "delete_rows", "table": g["id"], "rows": [0]},
    lambda g: {"op": "delete_column", "table": g["id"], "col": g["columns"][0]["id"]},
    lambda g: {"op": "delete_column", "table": g["id"], "col": "A"},
    lambda g: {"op": "update", "id": g["id"], "set": {"rows": g["rows"]}},
    lambda g: {"op": "update", "id": g["id"], "set": {"columns": g["columns"][1:]}},
    lambda g: {"op": "delete_rows", "table": g["id"], "rows": [["r_1"]]},
], ids=["row", "row by its place", "column", "column by its name", "all rows", "the columns without it", "not a row"])
def test_a_cell_someone_filled_is_not_deleted_with_its_row_or_column(room, grid, op):
    base = room.now()
    room.edit(_cell(grid, 0, 0), who="bob", base=base)
    assert room.refused(op(grid), base=base) == "changed"


def test_the_other_rows_and_columns_can_still_be_deleted(room, grid):
    base = room.now()
    room.edit(_cell(grid, 0, 0), who="bob", base=base)
    room.edit({"op": "update", "id": grid["id"], "set": {"columns": grid["columns"]}}, base=base)
    room.edit(_delete_row(grid, 1), {"op": "delete_column", "table": grid["id"], "col": grid["columns"][1]["id"]}, base=base)
    table = load_doc(room.folder)["tabs"][0]["blocks"][-1]
    assert [list(r["cells"].values()) for r in table["rows"]] == [["BOB"]]


def test_a_table_someone_reshaped_loses_neither_rows_nor_columns(room, grid):
    undo = room.edit({"op": "update_column", "table": grid["id"], "col": "A", "width": 300}, base=room.now()).result["undo"]
    base = room.now()
    room.edit({"op": "add_column", "table": grid["id"], "name": "Bob"}, who="bob", base=base)
    assert room.refused(*undo, base=base) == "changed"
    assert room.refused(_delete_row(grid, 0), base=base) == "changed"


def test_a_callouts_title_someone_wrote_is_not_dropped_with_its_type(room):
    note = {"id": "b_note0001", "type": "callout", "title": "T", "text": "Body"}
    room.edit({"op": "insert", "position": "end", "blocks": [note]}, base=room.now())
    base = room.now()
    room.edit({**_type(note["id"], 1, "itle"), "field": "title"}, who="bob", base=base)
    assert room.refused({"op": "update", "id": note["id"], "set": {"type": "paragraph"}}, base=base) == "changed"


def test_a_title_the_agent_gave_a_block_is_not_dropped_with_its_type(room):
    a, base = room.ids()[0], room.now()
    titled = {"id": a, "type": "callout", "title": "Agent's", "text": "one two"}
    room.edit({"op": "replace", "target": a, "blocks": [titled]}, by="agent")
    assert room.refused({"op": "update", "id": a, "set": {"type": "heading"}}, base=base) == "changed"
    base = room.now()
    room.edit({"op": "update", "id": a, "set": {"type": "paragraph"}}, who="bob", base=base)
    room.edit({"op": "update", "id": a, "set": {"type": "heading"}}, base=base)


def test_a_tab_someone_typed_in_is_not_deleted_by_its_title_either(room):
    room.edit({"op": "add_tab", "id": "t_notes001", "title": "Notes", "blocks": [{**_NEW, "text": "n"}]})
    base = room.now()
    room.edit({**_type(_NEW["id"], "BOB "), "tab": "t_notes001"}, who="bob", base=base)
    assert room.refused({"op": "delete_tab", "tab": "Notes"}, base=base) == "changed"
    assert room.refused({"op": "delete_tab", "tab": ["Notes"]}, base=base) == "bad_op"


def test_blocks_deleted_with_one_someone_changed_and_deleted_go(room):
    a, b, _c = room.ids()
    base = room.now()
    room.edit(_type(b, "X"), {"op": "delete", "target": b}, who="bob", base=base)
    room.edit({"op": "delete", "target": [a, b]}, base=base)
    assert room.texts() == ["four"]


def test_a_block_someone_deleted_and_brought_back_is_not_deleted_unseen(room):
    b, base = room.ids()[1], room.now()
    undo = room.edit({"op": "delete", "target": b}, who="bob", base=base).result["undo"]
    room.edit(*undo, who="bob", base=room.now())
    assert room.refused({"op": "delete", "target": b}, base=base) == "changed"


def test_a_block_split_off_and_moved_beside_a_deleted_one_stays_in_its_place(room):
    a, b, _c = room.ids()
    base = room.now()
    room.edit({"op": "delete", "target": b}, who="bob", base=base)
    room.edit({**_SPLIT, "id": a}, {"op": "move", "ids": [_NEW["id"]], "position": {"after": b}}, base=base)
    assert room.texts() == ["one ", "two", "four"]


def test_a_block_moved_beside_a_deleted_one_that_stood_next_to_it_stays(room):
    a, b, _c = room.ids()
    base = room.now()
    room.edit({"op": "delete", "target": b}, who="bob", base=base)
    room.edit({"op": "move", "ids": [a], "position": {"after": b}}, base=base)
    assert room.texts() == ["one two", "four"]


def test_an_edit_too_far_behind_to_carry_in_time_reads_the_doc_again(room, monkeypatch):
    monkeypatch.setattr(rebase, "MAX_WORK", 4)
    a, base = room.ids()[0], room.now()
    room.edit(_type(a, "X"), _type(a, "Y"), who="bob", base=base)
    assert room.refused(_type(a, "1"), _type(a, "2"), base=base) == "reload"
    assert room.refused(_type(a, 1, "1", 1, "2"), base=base) == "reload"
    assert room.refused({"op": "delete", "target": room.ids()[1:]}, base=base) == "reload"
    room.edit(_type(a, "1"), base=base)


@pytest.mark.parametrize("position", ["after", "before"])
def test_a_block_put_beside_a_deleted_one_takes_its_place(room, position):
    b, base = room.ids()[1], room.now()
    room.edit({"op": "delete", "target": b}, base=base)
    room.edit({"op": "insert", "position": {position: b}, "blocks": [{**_NEW, "text": "new"}]}, who="bob", base=base)
    assert room.texts() == ["one two", "new", "four"]


def test_a_block_put_after_a_split_one_follows_its_last_part(room):
    a, base = room.ids()[0], room.now()
    room.edit({"op": "split", "id": a, "at": 4, "block": _NEW}, base=base)
    room.edit({"op": "insert", "position": {"after": a}, "blocks": [{"type": "paragraph", "text": "new"}]}, who="bob", base=base)
    assert room.texts() == ["one ", "two", "new", "three", "four"]


# ---------------------------------------------------------------- nothing left to do


@pytest.mark.parametrize("op", [
    lambda a, b: {"op": "delete", "target": b},
    lambda a, b: {"op": "merge", "from": b, "to": a, "at": 7, "len": 5},
], ids=["delete", "merge"])
def test_doing_what_someone_did_already_is_still_an_applied_edit(room, op):
    a, b, _c = room.ids()
    base = room.now()
    first, second = room.batch(room.write(op(a, b), base=base), room.write(op(a, b), who="bob", base=base))
    assert (first.doc["rev"], second.doc["rev"]) == (2, 3) and second.result["undo"] == []
    assert second.doc["tabs"] == first.doc["tabs"]
    entry = room.log.last(store.doc_topic(room.folder))["edits"][-1]
    assert (entry["rev"], entry["clientId"], entry["tabs"]) == (3, "bob-tab", {})


# ---------------------------------------------------------------- the log


def test_the_log_leads_from_any_state_to_the_file(room):
    a, states = room.ids()[0], [room.now()]
    for n in range(4):
        room.edit(_type(a, str(n)), base=room.now())
        states.append(room.now())
    for n, state in enumerate(states):
        assert [b["rev"] for b in changes_since(room.folder, state, room.log).batches] == list(range(n + 2, 6))


def test_a_restored_version_and_a_very_large_edit_are_not_carried_over(room):
    a = room.ids()[0]
    room.edit(_type(a, "X"), by="user", base=room.now())
    room.edit({"op": "rename_doc", "title": "Other"}, by="agent")
    for write in (Write((r := restore_change(room.folder, 2)).change, "user", own_version=r.own_version),
                  room.write({"op": "insert", "position": "end", "blocks": [{"type": "paragraph", "text": "x" * 15_000}] * 5})):
        base = room.now()
        [done] = room.batch(write)
        assert not isinstance(done, Exception)
        assert room.log.last(store.doc_topic(room.folder))["edits"][0]["reload"] is True
        assert room.refused(_type(a, "Y"), who="bob", base=base) == "reload"


def test_a_file_changed_by_hand_starts_a_new_chain(room):
    a, base = room.ids()[0], room.now()
    room.edit(_type(a, "X"), base=base)
    path = room.folder / DOC_FILENAME
    raw = json.loads(path.read_text())
    raw["tabs"][0]["blocks"][0]["text"] = "By hand."
    path.write_text(json.dumps(raw))
    assert room.refused(_type(a, "Y"), who="bob", base=base) == "reload"
    by_hand = room.now()
    room.edit(_type(a, "Z"), who="bob", base=by_hand)
    (batch,) = room.log.after(store.doc_topic(room.folder), 0)
    assert batch["prevHash"] == by_hand.hash and room.texts()[0] == "ZBy hand."


def test_an_edit_the_log_never_got_makes_older_ones_read_the_doc_again(room, monkeypatch):
    """A server that died between the file's write and the log's."""
    a, base = room.ids()[0], room.now()
    with monkeypatch.context() as died:
        died.setattr(store, "_log_batch", lambda *args, **kw: None)
        room.edit(_type(a, "X"), base=base)
    assert room.refused(_type(a, "Y"), who="bob", base=base) == "reload"
    room.edit(_type(a, "Y"), who="bob", base=room.now())
    assert room.texts()[0] == "YXone two"


def test_a_file_older_than_its_log_goes_on_from_the_logs_rev(room, monkeypatch):
    monkeypatch.setattr(store, "LAG_WAIT_S", 0)
    a = room.ids()[0]
    old = (room.folder / DOC_FILENAME).read_bytes()
    for text in "XYZ":
        room.edit(_type(a, text), base=room.now())
    (room.folder / DOC_FILENAME).write_bytes(old)
    done = room.edit(_type(a, "W"), base=room.now())
    assert done.doc["rev"] == 5 and room.texts()[0] == "Wone two"
    assert [b["rev"] for b in room.log.after(store.doc_topic(room.folder), 0)] == [5]


def test_a_stop_does_not_wait_for_a_file_older_than_its_log(room):
    a = room.ids()[0]
    old = (room.folder / DOC_FILENAME).read_bytes()
    room.edit(_type(a, "X"), base=room.now())
    (room.folder / DOC_FILENAME).write_bytes(old)
    started = time.monotonic()
    with pytest.raises(DocError) as busy:
        room.batch(room.write(_type(a, "Y"), base=room.now()), give_up=lambda: time.monotonic() > started + 0.1)
    assert busy.value.code == "busy" and time.monotonic() - started < 0.5


def test_blocks_written_by_hand_without_an_id_get_the_same_one_from_every_reader(room):
    path = room.folder / DOC_FILENAME
    raw = json.loads(path.read_text())
    raw["tabs"][0]["blocks"].append({"type": "paragraph", "text": "by hand"})
    path.write_text(json.dumps(raw))
    mine, theirs, base = room.ids(), room.ids(), room.now()
    assert mine == theirs and len(set(mine)) == 4
    room.edit(_type(mine[0], "X"), who="bob", base=base)
    room.edit(_type(mine[-1], "Y"), base=base)
    assert room.texts()[-1] == "Yby hand"


class Down(MemoryChangeLog):
    """A log that doesn't answer; ``ops``: which of its calls."""

    def __init__(self, *ops: str) -> None:
        super().__init__()
        self.down = set(ops)

    def last(self, topic):
        self._check("last")
        return super().last(topic)

    def after(self, topic, rev):
        self._check("after")
        return super().after(topic, rev)

    def append(self, topic, batch, *, clear):
        self._check("append")
        super().append(topic, batch, clear=clear)

    def _check(self, op):
        if op in self.down:
            raise LogUnavailable("down")


def test_without_the_log_edits_of_the_newest_doc_land_and_older_ones_wait(room):
    a, base = room.ids()[0], room.now()
    room.log = log = Down()
    room.edit(_type(a, "X"), base=base)
    log.down = {"last", "after", "append"}
    now = room.now()
    late, fresh, same_batch = room.batch(room.write(_type(a, "L"), who="bob", base=base), room.write(_type(a, "F"), base=now),
                                         room.write(_type(a, 1, "S"), who="cat", base=now))
    assert isinstance(late, DocError) and late.code == "busy"
    assert fresh.doc["rev"] == 3 and same_batch.doc["rev"] == 4 and room.texts()[0] == "FXSone two"
    # Not known to go on from its last batch, the log is left alone.
    log.down = {"last"}
    room.edit(_type(a, "M"), base=room.now())
    log.down = set()
    assert [b["rev"] for b in log.after(store.doc_topic(room.folder), 0)] == [2]
    # The next edit finds the log behind the file and starts a new chain.
    room.edit(_type(a, "N"), base=room.now())
    assert [b["rev"] for b in log.after(store.doc_topic(room.folder), 0)] == [6]


def test_an_edit_the_log_refused_is_saved_and_logged_at_warning(room, caplog):
    a = room.ids()[0]
    room.log = Down("append")
    room.edit(_type(a, "X"), base=room.now())
    assert room.texts()[0] == "Xone two"
    (record,) = [r for r in caplog.records if getattr(r, "event", None) == "doc_log_failed"]
    assert record.levelname == "WARNING" and record.artifact_slug == room.folder.name


def test_a_batch_too_big_for_one_message_is_not_carried_over(room, monkeypatch):
    monkeypatch.setattr(changelog, "MAX_BATCH_BYTES", 3000)
    a, base = room.ids()[0], room.now()
    big = {"op": "insert", "position": "end", "blocks": [{"type": "paragraph", "text": "x" * 4000}]}
    room.batch(room.write(_type(a, "X"), base=base), room.write(big, who="bob", base=base))
    assert ["reload" in e for e in room.log.last(store.doc_topic(room.folder))["edits"]] == [False, True]
    assert room.refused(_type(a, "Y"), who="cat", base=base) == "reload"


def test_a_batch_stops_once_its_docs_take_too_much_memory(room, monkeypatch):
    monkeypatch.setattr(store, "MAX_BATCH_DOC_BYTES", 1)
    a = room.ids()[0]
    assert len(room.batch(room.write(_type(a, "X")), room.write(_type(a, "Y")))) == 1


# ---------------------------------------------------------------- what changed since


def test_nothing_changed_since_the_newest_doc(room):
    doc, state = read_doc(room.folder)
    assert changes_since(room.folder, state, room.log) == (doc, state, [])


def test_a_batch_still_on_its_way_to_the_log_is_waited_for(room, monkeypatch):
    base = room.now()
    room.edit(_type(room.ids()[0], "X"), base=base)
    real, reads = room.log.after, []

    def late(topic, rev):
        reads.append(rev)
        return [] if len(reads) == 1 else real(topic, rev)

    monkeypatch.setattr(room.log, "after", late)
    assert len(changes_since(room.folder, base, room.log).batches) == 1 and len(reads) == 2


def test_a_file_the_log_does_not_lead_to_is_read_again(room):
    base = room.now()
    room.edit(_type(room.ids()[0], "X"), base=base)
    assert changes_since(room.folder, base, MemoryChangeLog()).batches is None
    assert changes_since(room.folder, base, Down("after")).batches is None
    # The same rev of another text.
    assert changes_since(room.folder, State(base.rev, "other"), room.log).batches is None


def test_what_changed_is_told_in_a_second_when_the_log_does_not_answer(room):
    base = room.now()
    room.edit(_type(room.ids()[0], "X"), base=base)
    started = time.monotonic()
    # A port nothing listens on: every call retries until its deadline.
    log = RedisChangeLog(build_sync_redis(url="redis://127.0.0.1:1/0"))
    assert changes_since(room.folder, base, log).batches is None
    assert time.monotonic() - started < store.LOG_BUDGET_S + 0.5


# ---------------------------------------------------------------- undo


def test_undo_is_carried_over_a_later_edit_as_any_other(room):
    a = room.ids()[0]
    undo = room.edit(_type(a, 7, "?"), base=room.now()).result["undo"]
    seen = room.now()
    room.edit(_type(a, "Now "), who="bob", base=seen)
    room.edit(*undo, base=seen)
    assert room.texts()[0] == "Now one two"


def test_an_undo_too_large_is_left_out(room, monkeypatch):
    monkeypatch.setattr(service, "MAX_UNDO_BYTES", 100)
    assert "undo" not in room.edit({"op": "delete", "target": room.ids()[1:]}, base=room.now()).result


def test_an_editor_that_does_not_name_its_doc_gets_the_undo_it_knows(room):
    result = room.edit({"op": "update", "id": room.ids()[0], "set": {"type": "quote"}}).result
    assert [op["op"] for op in result["undo"]] == ["replace"] and "changes" not in result


# ---------------------------------------------------------------- editing together is off


def test_without_a_log_only_edits_of_the_newest_doc_are_taken(room):
    room.log = None
    a, base = room.ids()[0], room.now()
    first, second = room.batch(room.write(_type(a, "X"), base=base), room.write(_type(a, "Y"), who="bob", base=base))
    assert first.doc["rev"] == 2 and isinstance(second, DocError) and second.code == "reload"
    assert room.refused(_type(a, "Y"), who="bob", base=base) == "reload"
    room.edit(_type(a, "Y"), who="bob", base=room.now())
    assert room.texts()[0] == "YXone two"


# ---------------------------------------------------------------- older editors


def test_an_older_editor_does_not_overwrite_what_someone_just_wrote(room):
    b = room.ids()[1]
    whole = {"op": "update", "id": b, "set": {"text": "mine"}}
    room.edit(_type(b, "X"), base=room.now())
    assert room.refused(whole, who="bob") == "stale" and room.refused({"op": "delete", "target": b}, who="bob") == "stale"
    # Its own last edit is no one else's, and other blocks and properties are free.
    room.edit(whole, who="ann")
    room.edit({"op": "update", "id": room.ids()[0], "set": {"text": "free"}}, who="bob")
    room.edit({"op": "update", "id": b, "set": {"type": "bullet"}}, who="bob")


def test_an_older_editor_does_not_overwrite_what_its_own_agent_just_wrote(room):
    b = room.ids()[1]
    room.edit({"op": "update", "id": b, "set": {"text": "Agent."}}, who="ann", by="agent")
    assert room.refused({"op": "update", "id": b, "set": {"text": "mine"}}, who="ann") == "stale"


def test_an_older_editor_is_refused_within_one_batch_too(room):
    b = room.ids()[1]
    first, second = room.batch(room.write(_type(b, "X"), base=room.now()),
                               room.write({"op": "update", "id": b, "set": {"text": "mine"}}, who="bob"))
    assert first.doc["rev"] == 2 and isinstance(second, DocError) and second.code == "stale"


def test_an_older_editor_writes_over_older_changes(room, monkeypatch):
    b = room.ids()[1]
    ago = time.time() - 11
    with monkeypatch.context() as then:
        then.setattr(changelog.time, "time", lambda: ago)
        room.edit(_type(b, "X"), base=room.now())
    room.edit({"op": "update", "id": b, "set": {"text": "mine"}}, who="bob")
    assert room.texts()[1] == "mine"


def test_the_agent_is_held_to_what_it_read_alone(room):
    b = room.ids()[1]
    room.edit(_type(b, "X"), base=room.now())
    room.edit({"op": "edit_text", "id": b, "find": "three", "replace": "3"}, by="agent", if_rev=room.now().rev)
    assert room.texts()[1] == "X3"
    assert room.refused({"op": "edit_text", "id": b, "find": "3", "replace": "4"}, by="agent", if_rev=1) == "stale"
