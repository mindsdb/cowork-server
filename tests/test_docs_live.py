"""Editors on the realtime connection: each hears every batch of the doc's log, once and in order."""
from __future__ import annotations

import asyncio
import logging
import os

import fakeredis
import fakeredis.aioredis
import pytest
from live_docs import Editor, signal, texts, until

from cowork.common.settings.app_settings import get_app_settings
from cowork.db.units import FilesystemBusy
from cowork.docs import changelog, service, writer
from cowork.docs.changelog import LogUnavailable, MemoryChangeLog
from cowork.docs.hub import DocHub
from cowork.docs.live import handler, subscription, tokens, watch
from cowork.docs.model import DocError
from cowork.docs.redis_changelog import RedisChangeLog
from cowork.docs.relay import DocRelay
from cowork.docs.service import create_doc, ops_change
from cowork.docs.store import DOC_FILENAME, Write, load_doc, mutate_batch


@pytest.fixture
def log(monkeypatch):
    monkeypatch.setenv("COWORK_DOC_COEDIT", "true")
    get_app_settings.cache_clear()
    monkeypatch.setattr(changelog, "_memory", MemoryChangeLog())
    monkeypatch.setattr(watch, "POLL_S", 60.0)
    tokens.reset_token_store_for_tests()
    yield changelog._memory
    watch.hub._subs.clear()  # of the editors a test left open
    get_app_settings.cache_clear()


@pytest.fixture
def folder(log, tmp_path):
    return create_doc(tmp_path / "artifacts", title="Plan", markdown="one two\n\nthree", by="user").folder


def busy(*_args):
    raise FilesystemBusy()


def elsewhere(folder, *edit, log=None, block: int = 0) -> int:
    """Another replica writes to the doc; returns the rev."""
    b = load_doc(folder)["tabs"][0]["blocks"][block]["id"]
    change = ops_change([{"op": "text", "id": b, "field": "text", "edit": list(edit)}], by="user", user_id="bob", client_id="b")
    [wrote] = mutate_batch(folder, [Write(change, "user", user_id="bob", client_id="b")], log=log)
    return wrote.doc["rev"]


# ---------------------------------------------------------------- one stream


async def test_everyone_hears_an_edit_and_its_author_alone_that_it_is_theirs(folder):
    ann, bob = Editor(folder), Editor(folder, "bob")
    opened = await ann.open()
    assert opened["batches"] == [] and opened["lastSeq"] is None and opened["canEdit"] is True and opened["expiresIn"] > 100
    await bob.open()
    own = await ann.saved(ann.type(3, "!"))
    assert own["undo"] == [{"op": "text", "id": ann.doc["tabs"][0]["blocks"][0]["id"], "field": "text",
                            "tab": ann.doc["tabs"][0]["id"], "edit": [3, {"d": 1}]}]
    [theirs] = await until(bob.edits)
    assert "own" not in theirs and "undo" not in theirs and "seq" not in theirs and theirs["rev"] == own["rev"]
    raw = str(ann.socket.heard + bob.socket.heard)
    assert "userId" not in raw and str(folder) not in raw
    await writer.stop()


async def test_edits_made_at_once_reach_everyone_in_one_order(folder):
    editors = [Editor(folder, n) for n in ("ann", "bob", "eve")]
    for e in editors:
        await e.open()
    for _ in range(5):
        seqs = [e.type("x") for e in editors]
        await asyncio.gather(*(e.saved(s) for e, s in zip(editors, seqs, strict=True)))
    await until(lambda: all(len(e.edits()) == 15 for e in editors))
    for e in editors:
        assert [x["rev"] for x in e.edits()] == list(range(2, 17))
        assert [b["prevHash"] for b in e.batches()] == [e.hash, *(b["hash"] for b in e.batches()[:-1])]
    assert texts(folder)[0] == "x" * 15 + "one two"
    await writer.stop()


async def test_another_replicas_edit_comes_from_the_log_in_its_place(folder, log):
    ann = Editor(folder)
    await ann.open()
    elsewhere(folder, "B", log=log)  # its signal hasn't come yet
    await ann.saved(ann.type("A"))
    assert [e.get("own", False) for e in ann.edits()] == [False, True]
    signal(folder, 2)
    signal(folder, 3)
    await asyncio.sleep(0.05)
    assert len(ann.edits()) == 2 and texts(folder)[0] in ("ABone two", "BAone two")
    await writer.stop()


async def test_a_signal_alone_brings_another_replicas_edit(folder, log):
    ann = Editor(folder)
    await ann.open()
    signal(folder, elsewhere(folder, "B", log=log))
    [edit] = await until(ann.edits)
    assert edit["rev"] == 2 and ann.heard("reload") == []


async def test_an_editor_that_reads_slowly_holds_nobody_up_and_misses_nothing(folder):
    ann, bob = Editor(folder), Editor(folder, "bob")
    await ann.open()
    await bob.open()
    bob.socket.reads.clear()
    for _ in range(5):
        await ann.saved(ann.type("x"))
    assert bob.edits() == []
    bob.socket.reads.set()
    await until(lambda: len(bob.edits()) == 5)
    assert [e["rev"] for e in bob.edits()] == [2, 3, 4, 5, 6]
    await writer.stop()


async def test_a_long_way_behind_comes_in_several_messages(folder, log, monkeypatch):
    ann = Editor(folder)
    await ann.open()
    ann.socket.reads.clear()
    revs = [elsewhere(folder, "y" * 300, log=log) for _ in range(6)]
    monkeypatch.setattr(subscription, "MAX_BATCH_BYTES", 1500)
    signal(folder, revs[-1])
    ann.socket.reads.set()
    await until(lambda: len(ann.edits()) == 6)
    assert [e["rev"] for e in ann.edits()] == revs and 2 < len(ann.heard("changes")) <= 6


async def test_an_editor_too_far_behind_reads_the_doc_instead(folder, log, monkeypatch, caplog):
    ann = Editor(folder)
    elsewhere(folder, "y" * 300, log=log)
    monkeypatch.setattr(subscription, "MAX_CATCH_UP_BYTES", 300)
    with caplog.at_level(logging.INFO, "cowork.docs.live"):
        opened = await ann.open()
    assert opened["reload"] is True and "batches" not in opened
    assert [r.reason for r in caplog.records if getattr(r, "event", None) == "doc_reload"] == ["opened_too_far_behind"]


# ---------------------------------------------------------------- losing the place


async def test_when_the_log_misses_an_edit_everyone_is_told_once_to_read_the_doc(folder, log, caplog):
    ann, bob = Editor(folder), Editor(folder, "bob")
    await ann.open()
    await bob.open()
    with caplog.at_level(logging.INFO, "cowork.docs.live"):
        signal(folder, elsewhere(folder, "B"))  # saved, not logged
        await until(lambda: ann.heard("reload") and bob.heard("reload"))
    assert [r.reason for r in caplog.records if getattr(r, "event", None) == "doc_reload"] == ["not_in_log"] * 2
    signal(folder, elsewhere(folder, "B", log=log))
    await asyncio.sleep(0.05)
    assert len(ann.heard("reload")) == 1 and ann.edits() == []
    ann.read()
    assert (await ann.enter())["batches"] == []
    await ann.saved(ann.type("A"))
    await writer.stop()


async def test_a_log_that_does_not_answer_costs_a_reload_and_no_text(folder, monkeypatch):
    ann = Editor(folder)
    await ann.open()

    class Down(MemoryChangeLog):
        def _batches(self, topic):
            raise LogUnavailable("down")

    monkeypatch.setattr(changelog, "_memory", Down())
    ann.type("A")
    await until(lambda: ann.heard("reload"))
    ann.read()
    opened = await ann.enter()
    assert opened["lastSeq"] == 1 and opened["batches"] == [] and texts(folder)[0] == "Aone two"
    await writer.stop()


async def test_an_edit_whose_signal_was_lost_is_found_in_the_file(folder, log, monkeypatch):
    monkeypatch.setattr(watch, "POLL_S", 0.05)
    ann = Editor(folder)
    await ann.open()
    elsewhere(folder, "B", log=log)
    [edit] = await until(ann.edits)
    assert edit["rev"] == 2 and ann.heard("reload") == []


async def test_a_file_rewritten_by_hand_is_noticed(folder, monkeypatch):
    monkeypatch.setattr(watch, "POLL_S", 0.05)
    ann = Editor(folder)
    await ann.open()
    path = folder / DOC_FILENAME
    path.write_text(path.read_text().replace("three", "THREE"))
    await until(lambda: ann.heard("reload"))
    ann.read()
    assert (await ann.enter())["batches"] == []
    await asyncio.sleep(0.2)
    assert len(ann.heard("reload")) == 1


async def test_a_file_that_went_back_to_a_state_the_log_knows_is_the_doc_again(folder, monkeypatch):
    monkeypatch.setattr(watch, "POLL_S", 0.05)
    ann = Editor(folder)
    old = (folder / DOC_FILENAME).read_bytes()
    await ann.open()
    for _ in range(3):
        await ann.saved(ann.type("x"))
    await writer.stop()
    (folder / DOC_FILENAME).write_bytes(old)
    await until(lambda: ann.heard("reload"))
    ann.read()
    assert ann.rev == 1 and (await ann.enter())["batches"] == []
    await asyncio.sleep(0.2)
    assert len(ann.edits()) == 3 and len(ann.heard("reload")) == 1
    await ann.saved(ann.type("y", seq=4))
    assert texts(folder)[0] == "yone two"
    signal(folder, elsewhere(folder, "B", log=changelog._memory))
    await until(lambda: len(ann.edits()) == 5)  # and the log goes on from there
    await writer.stop()


async def test_the_log_past_a_file_that_went_back_counts_only_when_the_file_does(folder):
    ann, bob = Editor(folder), Editor(folder, "bob")
    await ann.open()
    [live] = watch._docs[asyncio.get_running_loop()].values()
    files = [(folder / DOC_FILENAME).read_bytes()]
    for _ in range(2):
        await ann.saved(ann.type("x"))
        await writer.stop()
        files.append((folder / DOC_FILENAME).read_bytes())
    (folder / DOC_FILENAME).write_bytes(files[1])
    await live._look()
    await live._look()
    await until(lambda: ann.heard("reload"))
    assert (await bob.open())["reload"] is True  # from the first state the log leads past the file
    bob.read()
    assert (await bob.enter())["batches"] == []
    await bob.idle()  # still reading, it would find the file ahead of the last look and reload
    (folder / DOC_FILENAME).write_bytes(files[2])
    await live._look()
    [edit] = await until(bob.edits)
    assert edit["rev"] == 3 and len(bob.heard("reload")) == 0


async def test_this_hosts_older_view_of_the_file_costs_no_reload(folder, log, monkeypatch):
    ann = Editor(folder)
    older = watch.read_doc(folder)
    await ann.open()
    [live] = watch._docs[asyncio.get_running_loop()].values()
    signal(folder, elsewhere(folder, "B", log=log))
    await until(ann.edits)
    with monkeypatch.context() as m:
        m.setattr(watch, "read_doc", lambda _folder: older)
        m.setattr(service, "read_doc", lambda _folder: older)
        await live._look()
        await asyncio.sleep(0.1)
    await live._look()
    await asyncio.sleep(0.1)
    assert ann.heard("reload") == [] and live.ended is None


async def test_a_look_that_failed_is_made_again(folder, log, monkeypatch):
    ann = Editor(folder)
    await ann.open()
    [live] = watch._docs[asyncio.get_running_loop()].values()
    await live._look()
    elsewhere(folder, "B", log=log)  # its signal is lost
    with monkeypatch.context() as m:
        m.setattr(watch, "read_doc", busy)
        with pytest.raises(FilesystemBusy):
            await live._look()
    await live._look()
    await until(ann.edits)


async def test_a_file_rewritten_while_an_editor_catches_up_is_noticed(folder, log):
    ann = Editor(folder)
    await ann.open()
    [live] = watch._docs[asyncio.get_running_loop()].values()
    ann.socket.reads.clear()
    for text in ("B", "C"):
        signal(folder, elsewhere(folder, text, log=log))
        await asyncio.sleep(0.05)
    path = folder / DOC_FILENAME
    path.write_text(path.read_text().replace("three", "THREE"))
    await live._look()
    await live._look()
    ann.socket.reads.set()
    await until(lambda: ann.heard("reload"))


@pytest.mark.parametrize("renews", [False, True])
async def test_a_file_rewritten_while_a_slow_editor_opens_is_noticed(folder, renews):
    ann = Editor(folder)
    if renews:
        await ann.open()
    token = await ann.token()
    ann.socket.reads.clear()
    ann.send("open", clientId="ann", rev=ann.rev, hash=ann.hash, token=token)
    await asyncio.sleep(0.1)  # doc.opened is on its way out
    [live] = watch._docs[asyncio.get_running_loop()].values()
    path = folder / DOC_FILENAME
    path.write_text(path.read_text().replace("three", "THREE"))
    await live._look()
    await live._look()
    ann.socket.reads.set()
    await until(lambda: ann.heard("reload"))


async def test_a_busy_file_store_is_asked_again_and_costs_no_reload(folder, log, monkeypatch):
    monkeypatch.setattr(subscription, "BUSY_RETRY_S", 0.05)
    ann = Editor(folder)
    await ann.open()
    with monkeypatch.context() as m:
        m.setattr(subscription, "changes_since", busy)
        signal(folder, 2)  # comes before its batch
        await asyncio.sleep(0.2)
    assert ann.heard("reload") == []
    elsewhere(folder, "B", log=log)
    await until(ann.edits)


async def test_a_rewritten_file_is_noticed_once_the_file_store_answers(folder, monkeypatch):
    monkeypatch.setattr(subscription, "BUSY_RETRY_S", 0.05)
    ann = Editor(folder)
    await ann.open()
    [live] = watch._docs[asyncio.get_running_loop()].values()
    path = folder / DOC_FILENAME
    path.write_text(path.read_text().replace("three", "THREE"))
    with monkeypatch.context() as m:
        m.setattr(subscription, "changes_since", busy)
        await live._look()
        await live._look()
        await asyncio.sleep(0.2)
        assert ann.heard("reload") == []
    await until(lambda: ann.heard("reload"))


async def test_editors_do_not_wait_in_turn_for_a_log_that_hangs(folder, monkeypatch):
    editors = [Editor(folder, f"e{n}") for n in range(5)]
    for e in editors:
        await e.open()
    asked = []

    class Hangs(MemoryChangeLog):
        def after(self, topic, rev):
            asked.append(rev)
            raise LogUnavailable("down")

    monkeypatch.setattr(changelog, "_memory", Hangs())
    monkeypatch.setattr(subscription, "changes_since", lambda _folder, _state, _log: service.Changes({}, _state, None))
    signal(folder, elsewhere(folder, "B"))
    await until(lambda: all(e.heard("reload") for e in editors))
    assert len(asked) == 1


async def test_a_look_between_the_file_and_the_log_costs_no_reload(folder, log):
    ann = Editor(folder)
    await ann.open()
    [live] = watch._docs[asyncio.get_running_loop()].values()
    before = ann.hash
    rev = elsewhere(folder, "B")  # in the file, not yet in the log
    await live._look()
    await asyncio.sleep(0.3)
    doc, state = watch.read_doc(folder)
    edit = {"rev": rev, "by": "user", "clientId": "b", "userId": "bob", "seq": None, "ops": [], "steps": []}
    log.append(watch.doc_topic(folder), {"rev": rev, "prevHash": before, "hash": state.hash, "at": "", "edits": [edit]},
               clear=False)
    await live._look()
    await until(ann.edits)
    assert ann.heard("reload") == []


async def test_edits_made_on_a_file_rewritten_by_hand_are_not_sent_as_the_next_ones(folder, log):
    ann = Editor(folder)
    await ann.open()
    path = folder / DOC_FILENAME
    path.write_text(path.read_text().replace("three", "THREE"))
    signal(folder, elsewhere(folder, "B", log=log))
    await until(lambda: ann.heard("reload"))
    assert ann.edits() == []


async def test_a_deleted_doc_closes_the_subscription(folder, monkeypatch):
    monkeypatch.setattr(watch, "POLL_S", 0.05)
    ann = Editor(folder)
    await ann.open()
    os.remove(folder / DOC_FILENAME)
    [closed] = await until(lambda: ann.heard("closed"))
    assert closed["reason"] == "gone"


# ---------------------------------------------------------------- opening


async def test_opening_late_brings_what_was_missed(folder):
    ann, bob = Editor(folder), Editor(folder, "bob")
    await ann.open()
    await ann.saved(ann.type("x"))
    opened = await bob.open()
    assert [e["rev"] for b in opened["batches"] for e in b["edits"]] == [2]
    await ann.saved(ann.type("x"))
    await until(lambda: len(bob.edits()) == 2)
    await writer.stop()


async def test_an_edit_cut_off_before_its_answer_is_there_after_opening_again(folder):
    ann = Editor(folder)
    await ann.open()
    ann.type("A")
    ann.leave()
    await until(lambda: texts(folder)[0] == "Aone two")
    again = Editor(folder)
    again.rev, again.hash = ann.rev, ann.hash
    opened = await again.open()
    assert opened["lastSeq"] == 1 and opened["batches"][0]["edits"][0]["own"] is True
    again.type("A", seq=1)  # sent again all the same
    await again.saved(again.type("B", seq=2))
    assert texts(folder)[0].count("A") == 1
    await writer.stop()


@pytest.mark.parametrize("leave", [Editor.leave, lambda ann: ann.send("close")], ids=["hang up", "doc.close"])
async def test_an_edit_sent_right_before_leaving_is_saved(folder, leave):
    ann = Editor(folder)
    await ann.open()
    await ann.idle()
    handler._sessions[ann.connection]._docs[ann.doc["id"]].wake()  # so that it ends before the edit's task starts
    ann.type("A")
    leave(ann)
    await until(lambda: texts(folder)[0] == "Aone two")
    await writer.stop()


async def test_a_token_opens_once_and_only_for_whom_and_what_it_was_made(folder, monkeypatch):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    get_app_settings.cache_clear()
    ann, bob = Editor(folder, user="ann"), Editor(folder, user="bob")
    token = await ann.token()
    assert (await bob.open(token=token))["reason"] == "token"
    assert (await ann.open(token=token))["reason"] == "token"  # bob used it up
    assert (await ann.open(token=await ann.token(artifact_id="another")))["reason"] == "token"
    assert (await ann.open(token=await ann.token(org_id="another")))["reason"] == "token"
    assert (await ann.enter())["reason"] == "expired"
    assert (await ann.open())["type"] == "doc.opened"


async def test_a_subscription_ends_unless_it_is_renewed(folder):
    ann = Editor(folder)
    first = await ann.open()
    assert 110 < first["expiresIn"] <= 120
    assert (await ann.enter())["type"] == "doc.opened"  # no token while it lasts
    ann.expire(in_s=50)
    assert (await ann.enter())["expiresIn"] <= 50
    renewed = await ann.open(can_edit=False)
    assert renewed["canEdit"] is False and renewed["expiresIn"] > 110
    ann.expire()
    [closed] = await until(lambda: ann.heard("closed"))
    assert closed["reason"] == "expired"
    assert (await ann.enter())["reason"] == "expired"


async def test_an_edit_after_the_subscription_ended_is_not_saved(folder):
    ann, bob, eve = Editor(folder), Editor(folder, "bob"), Editor(folder, "eve")
    await ann.open()
    docs = watch._docs[asyncio.get_running_loop()]
    ann.expire()
    await until(lambda: ann.heard("closed"))
    assert not docs
    await bob.open()
    ann.type("x")
    assert (await ann.answer("closed", "refused"))["reason"] == "expired"
    assert texts(folder)[0] == "one two"
    ann.leave()
    assert len(docs) == 1  # ends nothing of bob's
    await eve.open()
    await bob.saved(bob.type("B"))
    await until(eve.edits)
    await writer.stop()


async def test_renewing_while_an_edit_is_on_its_way_keeps_its_undo(folder):
    ann = Editor(folder)
    await ann.open()
    ann.type("A")
    token = await ann.token()
    ann.send("open", clientId="ann", rev=ann.rev, hash=ann.hash, token=token)
    await until(lambda: len(ann.heard("opened")) == 2 and ann.edits())
    assert ann.edits()[0]["undo"]  # an editor takes a batch when it first comes, and passes over a second one
    await writer.stop()


async def test_an_edit_sent_twice_is_saved_once(folder):
    ann = Editor(folder)
    await ann.open()
    ann.type("A", seq=1)
    ann.type("A", seq=1)
    assert (await ann.saved(1))["undo"]
    await asyncio.sleep(0.05)
    assert texts(folder)[0] == "Aone two" and len(ann.edits()) == 1 and ann.heard("refused") == []
    await writer.stop()


async def test_another_client_id_on_the_connection_opens_anew(folder):
    ann = Editor(folder)
    await ann.open()
    ann.type("A")
    ann.name = "ann-2"
    assert (await ann.enter())["reason"] == "expired"
    assert (await ann.open())["clientId"] == "ann-2"
    await ann.saved(ann.type("B", seq=1))
    await writer.stop()


async def test_somebody_elses_client_id_makes_nothing_mine(folder, monkeypatch):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    get_app_settings.cache_clear()
    ann, bob = Editor(folder, "same", user="ann"), Editor(folder, "same", user="bob")
    await ann.open()
    await bob.open()
    await ann.saved(ann.type("A"))
    [edit] = await until(bob.edits)
    assert "own" not in edit
    await writer.stop()


async def test_a_connection_gone_while_its_token_is_taken_leaves_nothing_behind(folder, monkeypatch):
    ann = Editor(folder)
    token, store, taking = await ann.token(), tokens.get_token_store(), asyncio.Event()

    class Slow:
        async def take(self, given):
            taking.set()
            await asyncio.sleep(0.02)
            return await store.take(given)

    monkeypatch.setattr(handler, "get_token_store", Slow)
    ann.send("open", clientId="ann", rev=1, hash=ann.hash, token=token)
    await taking.wait()
    ann.leave()
    await asyncio.sleep(0.1)
    assert not watch._docs.get(asyncio.get_running_loop())


async def test_a_connection_opens_only_so_many_docs(tmp_path, log, monkeypatch):
    monkeypatch.setattr(handler, "MAX_DOCS", 2)
    made = [Editor(create_doc(tmp_path / "artifacts", title=t, by="user").folder) for t in ("A", "B", "C")]
    for other in made[1:]:
        other.connection, other.socket = made[0].connection, made[0].socket
    assert [(await e.open())["type"] for e in made] == ["doc.opened", "doc.opened", "doc.closed"]
    assert made[0].socket.heard[-1]["reason"] == "too_many"
    # An open doc is no way into another one.
    made[1].send("close")
    made[1].type("x") if made[1].doc["tabs"][0]["blocks"] else made[1].edit({"op": "text"})
    assert (await made[1].answer("closed"))["reason"] == "expired"


async def test_the_watch_ends_with_the_last_subscription(folder):
    ann, bob = Editor(folder), Editor(folder, "bob")
    await ann.open()
    await bob.open()
    docs = watch._docs[asyncio.get_running_loop()]
    [live] = docs.values()
    ann.leave()
    assert docs and not live._task.done()
    bob.send("close")
    await until(live._task.done)
    assert not docs and watch.doc_topic(folder) not in watch.hub._subs
    assert (await bob.open())["type"] == "doc.opened"


async def test_a_server_where_it_is_off_says_so(folder, monkeypatch):
    ann = Editor(folder)
    token = await ann.token()
    monkeypatch.setattr(handler, "get_changelog", lambda: None)
    assert (await ann.open(token=token))["reason"] == "off"


# ---------------------------------------------------------------- refusals


async def test_a_refused_edit_says_which_and_why(folder):
    ann, bob = Editor(folder), Editor(folder, "bob")
    await ann.open()
    await bob.open()
    block = ann.doc["tabs"][0]["blocks"][1]["id"]
    await bob.saved(bob.edit({"op": "delete", "target": block}))
    seq = ann.type("x", block=1)
    refused = await ann.answer("refused")
    assert refused["seq"] == seq and refused["code"] == "gone" and refused["message"]
    await ann.saved(ann.type("x", seq=seq))  # the number is free again
    await writer.stop()


async def test_a_reader_hears_but_does_not_edit(folder):
    ann, eve = Editor(folder), Editor(folder, "eve")
    await ann.open()
    assert (await eve.open(can_edit=False))["canEdit"] is False
    eve.type("x")
    assert (await eve.answer("refused"))["code"] == "forbidden"
    await ann.saved(ann.type("A"))
    await until(eve.edits)
    assert texts(folder)[0] == "Aone two"
    await writer.stop()


async def test_a_flood_is_slowed_down(folder):
    ann = Editor(folder)
    await ann.open()
    for n in range(25):
        ann.type("x", seq=n + 1)
    await until(lambda: len(ann.heard("refused")) >= 5)
    assert {m["code"] for m in ann.heard("refused")} == {"rate_limited"}
    await writer.stop()


@pytest.mark.parametrize("fields, code", [
    ({"seq": 1, "baseRev": 1, "baseHash": "h", "ops": []}, "bad_op"),
    ({"seq": 1, "baseRev": 1, "ops": [{"op": "text"}]}, "bad_op"),
    ({"seq": 1, "baseRev": 1, "baseHash": "h", "ops": "text"}, "bad_op"),
])
async def test_an_edit_that_makes_no_sense_is_refused(folder, fields, code):
    ann = Editor(folder)
    await ann.open()
    ann.send("ops", **fields)
    assert (await ann.answer("refused"))["code"] == code


async def test_messages_that_make_no_sense_are_passed_over(folder):
    ann = Editor(folder)
    for message in ({"type": "doc.ops"}, {"type": "doc.ops", "doc": 5}, {"type": "doc.ops", "doc": "x" * 101},
                    {"type": "doc.open", "doc": "\ud800"}, {"type": "doc.cursor", "doc": "x"}, {"type": "doc.close", "doc": "x"},
                    {"type": "doc.ops", "doc": "x", "seq": "1"}):
        handler.handle(ann.connection, message)
    ann.send("open", rev="1")
    assert (await ann.answer("closed"))["reason"] == "bad_message"
    assert len(ann.socket.heard) == 1


async def test_an_edit_that_breaks_the_writer_is_refused_and_the_rest_go_on(folder, monkeypatch):
    ann = Editor(folder)
    await ann.open()

    async def broken(*_args):
        raise RuntimeError("no")

    with monkeypatch.context() as m:
        m.setattr(handler, "submit", broken)
        ann.type("x")
        assert (await ann.answer("refused"))["code"] == "failed"
    await ann.saved(ann.type("y"))
    await writer.stop()


async def test_half_a_character_is_refused_for_good(folder):
    ann = Editor(folder)
    await ann.open()
    ann.type("\ud83d")
    assert (await ann.answer("refused"))["code"] == "bad_op"
    ann.edit({"op": "delete", "target": "\ud83d"})
    refused = await ann.answer("refused")
    assert refused["code"] == "bad_op" and refused["message"].encode()


async def test_an_edit_refused_after_the_subscription_ended_is_not_told(folder, monkeypatch):
    ann, let_go = Editor(folder), asyncio.Event()
    await ann.open()

    async def slow(*_args):
        await let_go.wait()
        raise DocError("gone", "gone")

    monkeypatch.setattr(handler, "submit", slow)
    ann.type("x")
    await asyncio.sleep(0.05)
    ann.expire()
    await until(lambda: ann.heard("closed"))
    let_go.set()
    await asyncio.sleep(0.05)
    assert ann.heard("refused") == []


async def test_a_publish_is_passed_on(folder):
    ann = Editor(folder)
    await ann.open()
    watch.hub.publish(watch.doc_topic(folder), {"type": "doc.published", "rev": 0})
    await until(lambda: ann.heard("published"))


async def test_after_doc_closed_an_editor_hears_nothing_more(folder, monkeypatch):
    ann, bob = Editor(folder), Editor(folder, "bob")
    await ann.open()
    await bob.open()
    assert (await ann.open(artifact_id="another"))["reason"] == "token"
    heard = len(ann.socket.heard)
    await bob.saved(bob.type("B"))
    await asyncio.sleep(0.05)
    assert len(ann.socket.heard) == heard
    await writer.stop()


async def test_a_doc_closed_while_it_opens_stays_closed(folder):
    ann = Editor(folder)
    ann.send("open", clientId="ann", rev=1, hash=ann.hash, token=await ann.token())
    ann.send("close")
    await asyncio.sleep(0.1)
    assert ann.socket.heard == [] and not watch._docs.get(asyncio.get_running_loop())


async def test_docs_that_ended_leave_room_for_others(tmp_path, log, monkeypatch):
    monkeypatch.setattr(handler, "MAX_DOCS", 1)
    ann, other = (Editor(create_doc(tmp_path / "artifacts", title=t, by="user").folder) for t in ("A", "B"))
    other.connection, other.socket = ann.connection, ann.socket
    await ann.open()
    ann.expire()
    await until(lambda: ann.heard("closed"))
    assert (await other.open())["type"] == "doc.opened"


async def test_an_edit_saved_unseen_and_then_lost_can_be_sent_again(folder, monkeypatch):
    ann = Editor(folder)
    old = (folder / DOC_FILENAME).read_bytes()
    await ann.open()

    def down(*_args, **_kwargs):
        raise LogUnavailable("down")

    with monkeypatch.context() as m:
        m.setattr(changelog._memory, "append", down)
        ann.type("A", seq=1)
        await until(lambda: ann.heard("reload"))
    (folder / DOC_FILENAME).write_bytes(old)
    ann.read()
    assert (await ann.enter())["lastSeq"] is None
    await ann.saved(ann.type("A", seq=1))
    await writer.stop()


async def test_a_client_that_sends_without_reading_does_not_pile_up(folder):
    ann = Editor(folder)
    ann.socket.reads.clear()
    for n in range(500):
        ann.type("x", seq=n + 1)
    await asyncio.sleep(0)
    assert len(asyncio.all_tasks()) < 60


# ---------------------------------------------------------------- replicas


async def test_an_edit_on_another_replica_comes_through_redis(folder, monkeypatch):
    server = fakeredis.FakeServer()
    log = RedisChangeLog(client=fakeredis.FakeRedis(server=server, decode_responses=True))
    for module in (handler, subscription, watch):
        monkeypatch.setattr(module, "get_changelog", lambda: log)
    there = DocHub()
    relays = [DocRelay(h, fakeredis.aioredis.FakeRedis(server=server, decode_responses=True)) for h in (watch.hub, there)]
    for relay in relays:
        relay.start()
    try:
        ann = Editor(folder)
        await ann.open()
        rev = 1
        async with asyncio.timeout(10):
            while len(ann.edits()) < 3:  # the first may go out before the relays listen
                rev = await asyncio.to_thread(elsewhere, folder, "B", log=log)
                there.publish(watch.doc_topic(folder), {"type": "doc.updated", "rev": rev, "clientId": "b"})
                await asyncio.sleep(0.1)
        assert [e["rev"] for e in ann.edits()] == list(range(2, rev + 1)) and ann.heard("reload") == []
    finally:
        for relay in relays:
            await relay.stop()
