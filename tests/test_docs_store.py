"""Docs on disk and their announcements: the write path, kept versions, listing, the hub."""
from __future__ import annotations

import asyncio
import errno
import json
import os
import threading
import time
from pathlib import Path

import pytest

from cowork.docs import store
from cowork.docs.hub import DocHub
from cowork.docs.model import DocError
from cowork.docs.ops import apply_ops
from cowork.docs.service import apply, create_doc
from cowork.docs.store import DOC_FILENAME, doc_lock, list_doc_folders, list_history, load_doc, with_doc
from cowork.services.artifact_lock import artifact_lock


@pytest.fixture
def made(tmp_path):
    return create_doc(tmp_path / "artifacts", title="Plan", markdown="Lead.\n\n- [ ] One", by="agent")


def _edit(folder: Path, text: str, *, by: str, turn: str | None = None):
    lead = load_doc(folder)["tabs"][0]["blocks"][0]
    return apply(folder, [{"op": "update", "id": lead["id"], "set": {"text": text}}], by=by, turn=turn)


@pytest.fixture
def clock(monkeypatch):
    """The store's clock, moved on by hand: ``clock.minutes(6)``."""
    now = [time.time()]

    class Clock:
        @staticmethod
        def minutes(n: float) -> None:
            now[0] += n * 60

    monkeypatch.setattr(store.time, "time", lambda: now[0])
    return Clock


def test_a_new_doc_is_returned_as_it_was_written(made):
    on_disk = json.loads((made.folder / DOC_FILENAME).read_text())
    assert made.doc == on_disk and made.doc["created_at"] and made.doc["updated_at"]
    assert made.doc["id"] == made.artifact_id
    assert (made.folder / store.DOC_HTML).is_file()


def test_one_agent_reply_is_one_version_kept_when_the_next_session_starts(made):
    for n in range(3):
        _edit(made.folder, f"Agent {n}.", by="agent")  # the reply that created it (no turn named)
    assert list_history(made.folder) == []
    _edit(made.folder, "Typed.", by="user")
    (kept,) = list_history(made.folder)
    assert kept["rev"] == 4 and kept["by"] == "agent" and kept["first"] is True
    assert load_doc(made.folder)["rev"] == 5


def test_each_agent_reply_is_its_own_version(made):
    _edit(made.folder, "First reply.", by="agent", turn="reply-1")
    _edit(made.folder, "First reply, again.", by="agent", turn="reply-1")
    _edit(made.folder, "Second reply.", by="agent", turn="reply-2")
    # The doc as created (rev 1), then as reply 1 left it (rev 3); reply 2 is the doc now.
    assert [(v["rev"], v["by"]) for v in list_history(made.folder)] == [(3, "agent"), (1, "agent")]


def test_a_persons_typing_is_one_version_until_they_pause(made, clock):
    _edit(made.folder, "Typed.", by="user")
    for n in range(3):
        clock.minutes(2)
        _edit(made.folder, f"Typed {n}.", by="user")
    assert [v["rev"] for v in list_history(made.folder)] == [1]  # only the agent's draft, before the typing
    clock.minutes(store.SESSION_PAUSE_S / 60)
    _edit(made.folder, "After a pause.", by="user")
    newest = list_history(made.folder)[0]
    assert newest["rev"] == 5 and newest["by"] == "user"
    assert store._seconds_since(newest["at"], store.time.time()) == pytest.approx(store.SESSION_PAUSE_S, abs=1)


def test_a_long_stretch_of_typing_is_cut_every_half_hour(made, clock):
    for n in range(10):  # every four minutes for forty: never a pause
        _edit(made.folder, f"Typed {n}.", by="user")
        clock.minutes(4)
    users = [v for v in list_history(made.folder) if v["by"] == "user"]
    assert len(users) == 1  # one cut, at the thirty-minute mark
    assert store._seconds_since(users[0]["started"], store.time.time()) == pytest.approx(40 * 60, abs=1)


def test_the_agent_stepping_in_ends_the_persons_session_and_back(made):
    _edit(made.folder, "Typed.", by="user")
    _edit(made.folder, "Agent.", by="agent", turn="reply-2")
    _edit(made.folder, "Typed again.", by="user")
    assert [v["by"] for v in list_history(made.folder)] == ["agent", "user", "agent"]


def test_a_doc_written_before_sessions_were_recorded_keeps_its_version_too(made):
    (made.folder.joinpath(*store.HISTORY_DIR) / "open.json").unlink()
    _edit(made.folder, "Typed.", by="user")
    (kept,) = list_history(made.folder)
    assert kept["rev"] == 1 and kept["by"] is None and kept["at"] == made.doc["updated_at"]


def test_only_the_newest_versions_are_kept(made, monkeypatch):
    monkeypatch.setattr(store, "HISTORY_KEEP", 3)
    for n in range(7):
        _edit(made.folder, f"Agent {n}.", by="agent", turn=f"reply-{n}")
    assert [v["rev"] for v in list_history(made.folder)] == [7, 6, 5]
    kept = sorted(p.name for p in made.folder.joinpath(*store.HISTORY_DIR).glob("0*.json"))
    assert kept == ["0000005.json", "0000006.json", "0000007.json"]


def _kept_files(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.joinpath(*store.HISTORY_DIR).glob("0*.json"))


def test_the_newest_versions_are_kept_within_a_total_size(made, monkeypatch):
    """Up to a hundred versions of up to 8 MB each would be 800 MB of one doc."""
    _edit(made.folder, "Agent 0.", by="agent", turn="reply-0")
    one_version = (made.folder.joinpath(*store.HISTORY_DIR) / "0000001.json").stat().st_size
    monkeypatch.setattr(store, "HISTORY_MAX_BYTES", int(one_version * 2.5))
    _edit(made.folder, "Agent 1.", by="agent", turn="reply-1")
    # As a version kept before the index recorded sizes: read off the file instead.
    index = made.folder.joinpath(*store.HISTORY_DIR) / "index.json"
    index.write_text(json.dumps([{k: v for k, v in e.items() if k != "bytes"} for e in json.loads(index.read_text())]))
    for n in range(2, 5):
        _edit(made.folder, f"Agent {n}.", by="agent", turn=f"reply-{n}")
    assert [v["rev"] for v in list_history(made.folder)] == [5, 4]
    assert _kept_files(made.folder) == ["0000004.json", "0000005.json"]


def test_the_newest_version_is_kept_even_when_it_alone_is_past_the_size(made, monkeypatch):
    monkeypatch.setattr(store, "HISTORY_MAX_BYTES", 1)
    for n in range(3):
        _edit(made.folder, f"Agent {n}.", by="agent", turn=f"reply-{n}")
    assert [v["rev"] for v in list_history(made.folder)] == [3]
    assert _kept_files(made.folder) == ["0000003.json"]


def _texts(folder: Path) -> list[str]:
    return [b.get("text") for b in load_doc(folder)["tabs"][0]["blocks"]]


def test_a_write_waits_for_another_process_writing_the_doc_and_keeps_its_edit(made):
    """Hosted, two replicas write one shared tree: each read-change-write holds
    the artifact's lock file, so neither writes its rev over the other's."""
    read, done = threading.Event(), threading.Event()

    def other_replica():  # its own mutate_doc, midway: it has read the doc and not yet written it
        with artifact_lock(made.folder):
            doc = load_doc(made.folder)
            read.set()
            time.sleep(0.3)
            doc, _ = apply_ops(doc, [{"op": "insert", "position": "end", "markdown": "From the other replica."}],
                               by="user")
            store.write_child(made.folder, store.doc_file(made.folder).name, json.dumps(doc).encode("utf-8"))
        done.set()

    threading.Thread(target=other_replica).start()
    assert read.wait(1)
    _edit(made.folder, "From here.", by="user")
    assert done.is_set()  # it waited for the other write to finish
    assert load_doc(made.folder)["rev"] == 3
    assert {"From here.", "From the other replica."} <= set(_texts(made.folder))


def test_a_write_made_while_holding_the_doc_takes_its_lock_file_once(made):
    """cloud.apply_edit holds the doc's lock around a write; the lock file is not re-entrant."""
    lock_file = made.folder / ".revisions" / ".lock"
    with doc_lock(made.folder):
        assert lock_file.is_file()
        with_doc(made.folder, lambda doc, state: None)
        _edit(made.folder, "Nested.", by="user")
        assert lock_file.is_file()
    assert not lock_file.exists()
    assert _texts(made.folder)[0] == "Nested."


def test_a_write_kept_waiting_past_the_lock_files_wait_is_refused_as_busy(made, monkeypatch):
    from functools import partial

    monkeypatch.setattr(store, "artifact_lock", partial(artifact_lock, timeout=0.1))
    with artifact_lock(made.folder):  # another process, holding the doc too long
        with pytest.raises(DocError) as err:
            _edit(made.folder, "Refused.", by="user")
    assert err.value.code == "busy"
    _edit(made.folder, "Later.", by="user")  # nothing in this process was left holding it
    assert _texts(made.folder)[0] == "Later."


def test_a_write_to_a_doc_deleted_meanwhile_is_refused_and_leaves_no_folder(made):
    import shutil

    shutil.rmtree(made.folder)
    with pytest.raises(DocError) as err:
        apply(made.folder, [{"op": "insert", "position": "end", "markdown": "x"}], by="agent")
    assert err.value.code == "no_doc"
    assert not made.folder.exists()


def test_a_failed_change_writes_nothing(made):
    before = (made.folder / DOC_FILENAME).read_bytes()
    with pytest.raises(DocError):
        apply(made.folder, [{"op": "delete", "target": "b_nothere1"}], by="user")
    assert (made.folder / DOC_FILENAME).read_bytes() == before


def test_a_change_that_would_write_an_unloadable_doc_is_refused(made):
    before = (made.folder / DOC_FILENAME).read_bytes()

    def breaks_it(doc, trail):
        doc = {**doc, "tabs": [{**doc["tabs"][0], "title": "t" * 20_001}]}
        return doc, None

    with pytest.raises(DocError) as err:
        store.mutate_doc(made.folder, breaks_it, by="user")
    assert err.value.code == "too_long"
    assert (made.folder / DOC_FILENAME).read_bytes() == before
    load_doc(made.folder)


def test_listing_skips_a_doc_file_that_wont_parse(made, tmp_path):
    broken = create_doc(tmp_path / "artifacts", title="Broken", markdown="x").folder
    (broken / DOC_FILENAME).write_text("{not json")
    assert [d["title"] for d in list_doc_folders(tmp_path / "artifacts")] == ["Plan"]
    with pytest.raises(DocError) as err:
        load_doc(broken)
    assert err.value.code == "bad_doc"


def test_a_late_subscriber_hears_a_kept_event_and_a_slow_one_learns_it_missed_some():
    async def run():
        hub = DocHub()
        hub.publish("conv:1", {"type": "doc.created", "rev": 1}, keep=True)
        late = hub.subscribe("conv:1", replay=True)
        assert (await late.get()) == {"type": "doc.created", "rev": 1, "replayed": True}

        slow = hub.subscribe("doc:a")
        for rev in range(80):  # more than its queue holds
            hub.publish("doc:a", {"rev": rev})
        await asyncio.sleep(0)
        events = [slow.get_nowait() for _ in range(slow.qsize())]
        assert events[-1] == {"rev": 79, "gap": True}  # the client rereads the doc

    asyncio.run(run())


def test_a_conversation_with_nothing_left_to_replay_is_forgotten(monkeypatch):
    from cowork.docs import hub as hub_module

    hub = DocHub()
    clock = [1000.0]
    monkeypatch.setattr(hub_module.time, "monotonic", lambda: clock[0])
    hub.publish("conv:old", {"rev": 1}, keep=True)
    clock[0] += hub_module._REPLAY_S + 1
    hub.publish("conv:new", {"rev": 1}, keep=True)
    assert list(hub._recent) == ["conv:new"]


def test_a_doc_file_that_is_a_link_is_refused_not_followed(made, tmp_path):
    """The agent's code can write the doc's folder: a link planted at the doc's file
    must not hand the server another doc (or any file) to read and serve."""
    other = create_doc(tmp_path / "other", title="Other", markdown="Someone else's.", by="agent")
    (made.folder / DOC_FILENAME).unlink()
    (made.folder / DOC_FILENAME).symlink_to(other.folder / DOC_FILENAME)
    with pytest.raises(DocError) as refused:
        load_doc(made.folder)
    assert refused.value.code == "bad_doc"
    assert [d["slug"] for d in list_doc_folders(made.folder.parent)] == []


def test_a_doc_file_with_a_second_name_is_refused(made, tmp_path):
    # A hard link could be any file the agent's code can read.
    other = create_doc(tmp_path / "other", title="Other", markdown="Someone else's.", by="agent")
    (made.folder / DOC_FILENAME).unlink()
    (made.folder / DOC_FILENAME).hardlink_to(other.folder / DOC_FILENAME)
    with pytest.raises(DocError) as refused:
        load_doc(made.folder)
    assert refused.value.code == "bad_doc"


def test_history_is_never_written_through_a_link_planted_at_its_folder(made, tmp_path, clock):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    hist = made.folder.joinpath(*store.HISTORY_DIR)
    for name in [p.name for p in hist.iterdir()]:
        (hist / name).unlink()
    hist.rmdir()
    hist.symlink_to(elsewhere, target_is_directory=True)
    _edit(made.folder, "By hand.", by="user")
    assert list(elsewhere.iterdir()) == []
    # The link was replaced by a real folder, which keeps the history.
    assert hist.is_dir() and not hist.is_symlink()
    assert store.open_session(made.folder)["by"] == "user"


def test_a_write_racing_the_docs_deletion_does_not_bring_its_folder_back(made):
    import shutil

    def delete_then_change(doc, trail):
        shutil.rmtree(made.folder)
        return apply_ops(doc, [{"op": "insert", "position": "end", "markdown": "Late."}], by="user")

    with pytest.raises(DocError) as refused:
        store.mutate_doc(made.folder, delete_then_change, by="user")
    assert refused.value.code == "no_doc"
    assert not made.folder.exists()


def test_a_doc_that_cannot_be_written_leaves_no_folder_behind(tmp_path, monkeypatch):
    artifacts = tmp_path / "artifacts"
    # Every block within its limits, the whole past the 8 MB a doc file holds.
    with pytest.raises(DocError) as refused:
        create_doc(artifacts, title="Huge", markdown="\n\n".join(["y" * 9000] * 1000), by="agent")
    assert refused.value.code == "too_big"
    assert not artifacts.exists() or [p for p in artifacts.iterdir() if not p.name.startswith(".")] == []

    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(store, "write_child", broken)
    with pytest.raises(OSError):
        create_doc(artifacts, title="Plan", markdown="Lead.", by="agent")
    assert [p for p in artifacts.iterdir() if not p.name.startswith(".")] == []


def test_a_write_to_a_doc_whose_file_is_a_link_makes_nothing_where_it_points(made, tmp_path):
    """The lock is the doc folder's: a planted link must not have the write make
    `.revisions` (or its lock file) in the folder the link points into."""
    from cowork.docs.ops import apply_ops
    from cowork.docs.store import mutate_doc

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / DOC_FILENAME).write_text("{}")
    (made.folder / DOC_FILENAME).unlink()
    (made.folder / DOC_FILENAME).symlink_to(elsewhere / DOC_FILENAME)
    with pytest.raises(DocError):
        mutate_doc(made.folder, lambda d, trail: apply_ops(d, [{"op": "rename_doc", "title": "x"}]), by="user")
    assert sorted(p.name for p in elsewhere.iterdir()) == [DOC_FILENAME]


def test_a_doc_folder_that_is_a_link_is_not_locked_through(made, tmp_path):
    from cowork.docs.ops import apply_ops
    from cowork.docs.store import mutate_doc

    target = tmp_path / "target"
    target.mkdir()
    link = made.folder.parent / "linked-doc"
    link.symlink_to(target, target_is_directory=True)
    with pytest.raises(DocError):
        mutate_doc(link, lambda d, trail: apply_ops(d, [{"op": "rename_doc", "title": "x"}]), by="user")
    assert list(target.iterdir()) == []


def test_a_doc_nested_too_deeply_is_a_bad_doc_and_the_list_skips_it(made):
    (made.folder / DOC_FILENAME).write_text("[" * 100_000 + "]" * 100_000)
    with pytest.raises(DocError) as refused:
        load_doc(made.folder)
    assert refused.value.code == "bad_doc"
    assert list_doc_folders(made.folder.parent) == []


def test_a_docs_topic_is_its_folder_never_an_id_its_files_claim(tmp_path):
    """Two docs whose files claim one id (the agent's code can write them) never
    share a topic, so one's editor can't read or be fed the other's writes."""
    from cowork.docs.hub import doc_topic

    a = create_doc(tmp_path / "a", title="A", markdown="Mine.", by="user")
    b = create_doc(tmp_path / "b", title="B", markdown="Theirs.", by="user")
    assert doc_topic(a.folder) != doc_topic(b.folder)
    # One folder, however it is spelled, is one topic.
    assert doc_topic(a.folder) == doc_topic(a.folder.parent / "." / a.folder.name)


def test_a_doc_replaced_while_it_is_opened_is_read_again(tmp_path, monkeypatch):
    folder = create_doc(tmp_path / "artifacts", title="Plan", markdown="one", by="user").folder
    payload, real, writes = (folder / DOC_FILENAME).read_bytes(), store.dir_open, []

    def replaced(d, name, flags, *args):
        fd = real(d, name, flags, *args)
        if name == DOC_FILENAME and len(writes) < 2:
            writes.append(name)
            store.write_child(folder, DOC_FILENAME, payload)
        return fd

    monkeypatch.setattr(store, "dir_open", replaced)
    assert store.load_doc(folder)["title"] == "Plan" and len(writes) == 2


def test_a_file_that_cannot_be_looked_at_is_closed(tmp_path, monkeypatch):
    folder = create_doc(tmp_path / "artifacts", title="Plan", markdown="one", by="user").folder
    real, opened, closed = store.dir_open, [], []

    def noted(d, name, flags, *args):
        fd = real(d, name, flags, *args)
        opened.append(fd)
        return fd

    def fails(fd):
        raise OSError(errno.ESTALE, "stale")

    close = os.close
    with monkeypatch.context() as m:
        m.setattr(store, "dir_open", noted)
        m.setattr(store.os, "fstat", lambda fd: fails(fd) if fd in opened else os.stat(fd))
        m.setattr(store.os, "close", lambda fd: (closed.append(fd), close(fd)))
        with pytest.raises(OSError):
            store.load_doc(folder)
    assert opened and set(opened) <= set(closed)
