"""Several edits of a doc written under one hold of its lock, and the versions they leave."""
from __future__ import annotations

import os
import time

import pytest

from cowork.docs import applied, store
from cowork.docs.model import DocError
from cowork.docs.service import create_doc, ops_change, refresh_page
from cowork.docs.store import DOC_FILENAME, Write, list_history, load_doc, mutate_batch, open_session, read_version_bytes


@pytest.fixture
def made(tmp_path):
    return create_doc(tmp_path / "artifacts", title="Plan", markdown="Lead.\n\nSecond.", by="user")


def _set(doc, n: int, text: str, *, by: str = "user", **fields) -> Write:
    block = doc["tabs"][0]["blocks"][n]["id"]
    return Write(ops_change([{"op": "update", "id": block, "set": {"text": text}}], by=by), by, **fields)


def _texts(folder) -> list[str]:
    return [b["text"] for b in load_doc(folder)["tabs"][0]["blocks"]]


@pytest.fixture
def writes_of_the_doc(monkeypatch):
    """How many times the doc file itself was written."""
    seen = []
    real = store.write_child

    def count(folder, name, payload, **kw):
        if name == DOC_FILENAME:
            seen.append(name)
        return real(folder, name, payload, **kw)

    monkeypatch.setattr(store, "write_child", count)
    return seen


def test_a_batch_writes_the_file_once_and_gives_each_edit_its_own_rev(made, writes_of_the_doc):
    first, second = mutate_batch(made.folder, [_set(made.doc, 0, "A."), _set(made.doc, 1, "B.")])
    assert (first.before["rev"], first.doc["rev"], second.before["rev"], second.doc["rev"]) == (1, 2, 2, 3)
    assert _texts(made.folder) == ["A.", "B."] and load_doc(made.folder)["rev"] == 3
    assert len(writes_of_the_doc) == 1
    assert first.doc["tabs"][0]["blocks"][1]["text"] == "Second."


def test_a_refused_edit_leaves_the_others_of_its_batch(made):
    bad = Write(ops_change([{"op": "update", "id": "b_missing0", "set": {"text": "x"}}], by="user"), "user")
    one, refused, two = mutate_batch(made.folder, [_set(made.doc, 0, "A."), bad, _set(made.doc, 1, "B.")])
    assert isinstance(refused, DocError)
    assert (one.doc["rev"], two.doc["rev"]) == (2, 3) and _texts(made.folder) == ["A.", "B."]


def test_a_batch_of_refused_edits_writes_nothing(made, writes_of_the_doc):
    bad = Write(ops_change([{"op": "explode"}], by="user"), "user")
    (refused,) = mutate_batch(made.folder, [bad])
    assert isinstance(refused, DocError) and writes_of_the_doc == []


def test_a_batch_past_its_time_leaves_the_rest_for_the_next_one(made):
    done = mutate_batch(made.folder, [_set(made.doc, 0, "A."), _set(made.doc, 1, "B.")], budget_s=0)
    assert len(done) == 1 and _texts(made.folder) == ["A.", "Second."]


def _taken_over(folder) -> None:
    """Another replica takes the doc's lock: what a holder paused past 30 seconds finds."""
    (held,) = list(folder.rglob("*.lock"))
    held.unlink()
    held.write_text("another replica's token")
    os.utime(held, (time.time(), time.time()))


def test_a_writer_whose_lock_was_taken_over_writes_nothing(made):
    """The other replica may have written since: neither the doc nor its history is touched."""
    before = (made.folder / DOC_FILENAME).read_bytes()
    session = open_session(made.folder)

    def slow(current):
        _taken_over(made.folder)
        return ops_change([{"op": "rename_doc", "title": "Mine"}], by="agent")(current)

    with pytest.raises(DocError) as refused:
        mutate_batch(made.folder, [_set(made.doc, 0, "Typed."), Write(slow, "agent", "t1")])
    assert refused.value.code == "busy" and (made.folder / DOC_FILENAME).read_bytes() == before
    assert list_history(made.folder) == [] and open_session(made.folder) == session


def test_a_writer_whose_lock_was_taken_over_keeps_no_version_of_the_doc_on_disk(made):
    """The version before a reply's first edit goes to the history before the doc is written."""
    def slow(current):
        _taken_over(made.folder)
        return ops_change([{"op": "rename_doc", "title": "Mine"}], by="agent")(current)

    [refused] = mutate_batch(made.folder, [Write(slow, "agent", "t1")])
    assert isinstance(refused, DocError) and refused.code == "busy"
    assert list_history(made.folder) == [] and load_doc(made.folder)["title"] == "Plan"


# ---------------------------------------------------------------- versions


def test_an_agent_reply_leaves_one_version_even_when_a_person_types_between_its_edits(made):
    for n in range(5):
        mutate_batch(made.folder, [_set(made.doc, 0, f"Agent {n}.", by="agent", turn="t1"),
                                   _set(made.doc, 1, f"Typed {n}.", user_id="ann")])
    # The doc before the reply, and the reply's first edit when the person stepped in.
    assert [e["by"] for e in list_history(made.folder)] == ["agent", "user"]


def test_the_doc_before_a_replys_first_edit_is_kept_from_inside_the_batch(made):
    mutate_batch(made.folder, [_set(made.doc, 0, "Typed.", user_id="ann"),
                               _set(made.doc, 0, "Agent.", by="agent", turn="t1")])
    (kept,) = list_history(made.folder)
    assert kept["rev"] == 2 and kept["people"] == ["ann"]
    assert b"Typed." in read_version_bytes(made.folder, 2)


def test_people_typing_together_share_a_session_that_names_them(made):
    mutate_batch(made.folder, [_set(made.doc, 0, "A.", user_id="ann"), _set(made.doc, 1, "B.", user_id="bob")])
    mutate_batch(made.folder, [_set(made.doc, 0, "C.", user_id="ann")])
    assert list_history(made.folder) == []
    assert open_session(made.folder)["people"] == ["ann", "bob"]


def test_a_persons_session_the_agent_joins_again_says_so(made):
    mutate_batch(made.folder, [_set(made.doc, 0, "Agent.", by="agent", turn="t1")])
    mutate_batch(made.folder, [_set(made.doc, 1, "Typed.", user_id="ann")])
    mutate_batch(made.folder, [_set(made.doc, 0, "Agent again.", by="agent", turn="t1")])
    session = open_session(made.folder)
    assert session["by"] == "user" and session["agent"] is True and session["turns"] == ["t1"]


def test_two_replies_taking_turns_leave_a_version_each(made):
    for n in range(3):
        mutate_batch(made.folder, [_set(made.doc, 0, f"One {n}.", by="agent", turn="t1"),
                                   _set(made.doc, 1, f"Two {n}.", by="agent", turn="t2")])
    assert len(list_history(made.folder)) == 2


def test_a_session_file_is_not_rewritten_for_every_edit(made, monkeypatch):
    saved = []
    real = store._write_session
    monkeypatch.setattr(store, "_write_session", lambda folder, session: saved.append(1) or real(folder, session))
    now = time.time()
    monkeypatch.setattr(store.time, "time", lambda: now)
    mutate_batch(made.folder, [_set(made.doc, 0, "A.", user_id="ann")])  # names ann
    for n in range(5):
        mutate_batch(made.folder, [_set(made.doc, 0, f"A{n}.", user_id="ann")])
    assert len(saved) == 1
    monkeypatch.setattr(store.time, "time", lambda: now + store.SESSION_SAVE_S + 1)
    mutate_batch(made.folder, [_set(made.doc, 0, "Later.", user_id="ann")])
    assert len(saved) == 2


@pytest.fixture
def disk_full(monkeypatch):
    """Whether writing the doc file fails."""
    full = [False]
    real = store.write_child

    def write(folder, name, payload, **kw):
        if full[0] and name == DOC_FILENAME:
            raise OSError("no space left on device")
        return real(folder, name, payload, **kw)

    monkeypatch.setattr(store, "write_child", write)
    return full


def test_a_failed_write_leaves_no_version_of_a_doc_nobody_saw(made, disk_full):
    disk_full[0] = True
    with pytest.raises(OSError):
        mutate_batch(made.folder, [_set(made.doc, 0, "Never saved."),
                                   _set(made.doc, 0, "Agent.", by="agent", turn="t1")])
    assert list_history(made.folder) == []


def test_a_reply_sent_again_after_a_failed_write_still_keeps_the_doc_before_it(made, disk_full):
    disk_full[0] = True
    with pytest.raises(OSError):
        mutate_batch(made.folder, [_set(made.doc, 0, "Agent.", by="agent", turn="t1")])
    disk_full[0] = False
    mutate_batch(made.folder, [_set(made.doc, 0, "Typed meanwhile.", user_id="ann")])
    mutate_batch(made.folder, [_set(made.doc, 0, "Agent.", by="agent", turn="t1")])
    assert b"Typed meanwhile." in read_version_bytes(made.folder, list_history(made.folder)[0]["rev"])


def test_a_restore_starts_a_batch_so_the_version_it_replaces_is_the_files(made):
    restore = _set(made.doc, 0, "Restored.", own_version={"restored_from": {"rev": 1}})
    assert len(mutate_batch(made.folder, [_set(made.doc, 1, "Typed."), restore])) == 1
    assert len(mutate_batch(made.folder, [restore, _set(made.doc, 1, "After.")])) == 2
    assert b"Typed." in read_version_bytes(made.folder, 2)


def test_the_person_whose_agent_wrote_is_not_named_as_typing(made):
    mutate_batch(made.folder, [_set(made.doc, 0, "Agent.", by="agent", turn="t1", user_id="bob")])
    mutate_batch(made.folder, [_set(made.doc, 1, "Typed.", user_id="ann")])
    mutate_batch(made.folder, [_set(made.doc, 0, "Agent again.", by="agent", turn="t1", user_id="bob")])
    assert open_session(made.folder)["people"] == ["ann"]
    assert "people" not in list_history(made.folder)[0]


def test_kept_versions_do_not_hold_who_sent_which_edit(made):
    def note(current):
        new = {**current, "rev": current["rev"] + 1}
        applied.record(new, "ann", "tab-1", seq=1, rev=new["rev"])
        return new, None

    mutate_batch(made.folder, [Write(note, "user")])
    mutate_batch(made.folder, [_set(made.doc, 0, "Agent.", by="agent", turn="t1")])
    assert b"tab-1" not in read_version_bytes(made.folder, 2)


def test_rendering_a_page_that_shows_the_doc_already_leaves_its_date(made):
    """A card's date is its files' newest: publishing must not make an old doc look new."""
    old = time.time() - 30 * 86400
    page = made.folder / store.DOC_HTML
    for path in (made.folder / DOC_FILENAME, page):
        os.utime(path, (old, old))
    refresh_page(made.folder)
    assert page.stat().st_mtime == pytest.approx(old, abs=2)
    mutate_batch(made.folder, [_set(made.doc, 0, "New.")])
    refresh_page(made.folder)
    assert "New." in page.read_text() and not store.page_is_behind(made.folder)
