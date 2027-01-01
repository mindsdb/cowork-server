"""A doc's writer: edits gathered into batches, answered one by one, and what follows them."""
from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import threading
import time
from dataclasses import replace

import pytest

from cowork.db.scoped import LOCAL_SCOPE, TenantScope
from cowork.db.units import FilesystemBusy, run_efs
from cowork.docs import applied, sync, writer
from cowork.docs.changelog import MemoryChangeLog, State
from cowork.docs.history import read_version, restore_change
from cowork.docs.model import DocError
from cowork.docs.redis_changelog import RedisChangeLog
from cowork.docs.service import create_doc, ops_change
from cowork.docs.store import DOC_FILENAME, DOC_HTML, doc_lock, load_doc, read_doc
from cowork.docs.writer import Edit, page_behind, submit
from cowork.services.artifact_lock import artifact_lock
from cowork.turnqueue.redis_client import build_sync_redis

ANN = TenantScope(org_mode=False, user_id="ann")
BOB = TenantScope(org_mode=False, user_id="bob")


@pytest.fixture
def made(tmp_path):
    return create_doc(tmp_path / "artifacts", title="Plan", markdown="Lead.\n\nSecond.", by="user")


@pytest.fixture(autouse=True)
async def stopped():
    yield
    await writer.stop(timeout=1)


@pytest.fixture
def heard(monkeypatch):
    """What the editors and the chats were told, and each republish asked for."""
    out = {"doc": [], "chat": [], "republish": []}
    monkeypatch.setattr(sync, "announce_doc", lambda folder, doc, **kw: out["doc"].append({"rev": doc["rev"], **kw}))
    monkeypatch.setattr(sync, "announce_in_chat", lambda conv, doc, **kw: out["chat"].append((conv, doc["rev"], kw["by"])))
    monkeypatch.setattr(sync.republish, "schedule", lambda folder, **kw: out["republish"].append(kw))
    return out


@pytest.fixture
def batches(monkeypatch):
    """The number of edits each write took."""
    sizes = []
    real = writer.mutate_batch

    def count(folder, writes, **kw):
        sizes.append(len(writes))
        return real(folder, writes, **kw)

    monkeypatch.setattr(writer, "mutate_batch", count)
    return sizes


def _edit(doc, n: int, text: str, *, by: str = "user", scope: TenantScope = LOCAL_SCOPE, **fields) -> Edit:
    block = doc["tabs"][0]["blocks"][n]["id"]
    return Edit(ops_change([{"op": "update", "id": block, "set": {"text": text}}], by=by), by, scope, **fields)


def _logged(caplog, event: str) -> logging.LogRecord:
    (record,) = [r for r in caplog.records if getattr(r, "event", None) == event]
    return record


def _texts(folder) -> list[str]:
    return [b["text"] for b in load_doc(folder)["tabs"][0]["blocks"]]


async def test_edits_sent_together_land_in_one_batch_and_each_is_answered(made, heard, batches):
    one, two = await asyncio.gather(submit(made.folder, _edit(made.doc, 0, "A.", client_id="t1")),
                                    submit(made.folder, _edit(made.doc, 1, "B.", client_id="t2")))
    assert batches == [2] and (one.rev, two.rev) == (2, 3)
    assert one.doc["rev"] == 2 and one.latest["rev"] == two.latest["rev"] == 3
    assert _texts(made.folder) == ["A.", "B."]
    (event,) = heard["doc"]
    assert event["rev"] == 3 and event["client_id"] is None and len(heard["republish"]) == 1


async def test_a_batch_of_one_client_names_it(made, heard):
    await asyncio.gather(*(submit(made.folder, _edit(made.doc, n, f"T{n}.", client_id="t1")) for n in (0, 1)))
    assert heard["doc"][0]["client_id"] == "t1"


async def test_a_refused_edit_is_told_why_and_the_others_land(made, heard):
    bad = Edit(ops_change([{"op": "explode"}], by="user"), "user", LOCAL_SCOPE)
    good, refused = await asyncio.gather(submit(made.folder, _edit(made.doc, 0, "A.")), submit(made.folder, bad),
                                         return_exceptions=True)
    assert good.rev == 2 and isinstance(refused, DocError) and refused.code == "bad_op"


async def test_an_edit_sent_twice_lands_once(made, heard):
    first = await submit(made.folder, _edit(made.doc, 0, "A.", scope=ANN, client_id="t1", seq=1))
    await submit(made.folder, _edit(made.doc, 0, "B.", scope=BOB, client_id="t2", seq=1))
    again = await submit(made.folder, _edit(made.doc, 0, "A.", scope=ANN, client_id="t1", seq=1))
    assert again.again and again.rev == first.rev == 2 and again.result is None
    assert _texts(made.folder)[0] == "B." and load_doc(made.folder)["rev"] == 3
    # The number is the person's: another person's client of the same name is another client.
    other = await submit(made.folder, _edit(made.doc, 0, "C.", scope=BOB, client_id="t1", seq=1))
    assert not other.again and _texts(made.folder)[0] == "C."


async def test_a_client_let_go_of_is_told_the_outcome_is_unknown(made, heard, monkeypatch):
    monkeypatch.setattr(applied, "KEPT_CLIENTS", 1)
    await submit(made.folder, _edit(made.doc, 0, "A.", client_id="t1", seq=1, base=State(1, "")))
    await submit(made.folder, _edit(made.doc, 0, "B.", client_id="t2", seq=1, base=State(2, "")))
    with pytest.raises(DocError) as unknown:
        await submit(made.folder, _edit(made.doc, 0, "A.", client_id="t1", seq=1, base=State(1, "")))
    assert unknown.value.code == "unknown" and _texts(made.folder)[0] == "B."
    fresh = await submit(made.folder, _edit(made.doc, 0, "C.", client_id="t3", seq=1, base=State(3, "")))
    assert not fresh.again


async def test_an_edit_is_saved_and_followed_up_when_its_sender_goes_away(made, heard):
    turn_id = contextvars.ContextVar("turn_id", default=None)
    followed = []

    async def turn():
        turn_id.set("turn-1")
        await submit(made.folder, _edit(made.doc, 0, "Agent.", by="agent", turn="turn-1",
                                        on_written=lambda: followed.append(turn_id.get())))

    with doc_lock_held(made.folder):
        task = asyncio.create_task(turn())
        await asyncio.sleep(0.05)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    # The follow-up runs after the edit is announced.
    await until(lambda: followed)
    assert task.cancelled() and _texts(made.folder)[0] == "Agent." and followed == ["turn-1"]


async def test_a_failing_follow_up_does_not_undo_the_edit(made, heard):
    def fails():
        raise RuntimeError("no database")

    done = await submit(made.folder, _edit(made.doc, 0, "Agent.", by="agent", on_written=fails))
    assert done.rev == 2 and _texts(made.folder)[0] == "Agent."


async def test_edits_queued_behind_a_follow_up_that_could_not_start_are_written(made, heard, monkeypatch):
    async def no_thread(fn, *, deadline=True, **kw):
        if not deadline:  # only the follow-up waits without one
            raise RuntimeError("can't start new thread")
        return await run_efs(fn, deadline=deadline, **kw)

    monkeypatch.setattr(writer, "run_efs", no_thread)
    monkeypatch.setattr(writer, "MAX_BATCH", 1)
    agents, anns = await asyncio.gather(
        submit(made.folder, _edit(made.doc, 0, "Agent.", by="agent", on_written=lambda: None)),
        submit(made.folder, _edit(made.doc, 1, "Ann.", scope=ANN)))
    assert (agents.rev, anns.rev) == (2, 3) and _texts(made.folder)[:2] == ["Agent.", "Ann."]


async def test_people_do_not_wait_for_what_follows_the_agents_edit(made, heard):
    follow_up = threading.Event()
    agents = asyncio.create_task(submit(made.folder, _edit(
        made.doc, 0, "Agent.", by="agent", on_written=lambda: follow_up.wait(5))))
    anns = asyncio.create_task(submit(made.folder, _edit(made.doc, 1, "Ann.", scope=ANN)))
    try:
        assert (await asyncio.wait_for(anns, 2)).rev == 3 and heard["doc"][0]["rev"] == 3
        # The agent's turn must know of the write by the time its tool answers.
        assert not agents.done()
    finally:
        follow_up.set()
    assert (await agents).rev == 2


async def test_a_full_queue_answers_busy(made, heard, monkeypatch):
    monkeypatch.setattr(writer, "MAX_QUEUED", 1)
    first = asyncio.create_task(submit(made.folder, _edit(made.doc, 0, "A.")))
    await asyncio.sleep(0)
    with pytest.raises(DocError) as busy:
        await submit(made.folder, _edit(made.doc, 1, "B."))
    assert busy.value.code == "busy" and (await first).rev == 2


async def test_a_lock_held_elsewhere_answers_the_whole_batch_busy(made, heard, monkeypatch):
    def held(folder, writes, **kw):
        raise DocError("busy", "held")

    monkeypatch.setattr(writer, "mutate_batch", held)
    answers = await asyncio.gather(submit(made.folder, _edit(made.doc, 0, "A.")),
                                   submit(made.folder, _edit(made.doc, 1, "B.")), return_exceptions=True)
    assert [a.code for a in answers] == ["busy", "busy"] and heard["doc"] == []


async def test_undo_is_left_out_when_someone_else_changed_the_same_block_after(made, heard):
    mine, theirs, elsewhere = await asyncio.gather(
        submit(made.folder, _edit(made.doc, 0, "Mine.", client_id="t1")),
        submit(made.folder, _edit(made.doc, 0, "Theirs.", client_id="t2")),
        submit(made.folder, _edit(made.doc, 1, "Elsewhere.", client_id="t3")))
    assert "undo" not in mine.result and "undo" in theirs.result and "undo" in elsewhere.result
    assert mine.doc["tabs"][0]["blocks"][0]["text"] == "Mine." and mine.latest["rev"] == 4


async def test_each_edit_reaches_its_chat_and_the_editors_light_up_the_agents_blocks(made, heard):
    lead, second = (b["id"] for b in made.doc["tabs"][0]["blocks"])
    await asyncio.gather(
        submit(made.folder, _edit(made.doc, 0, "Agent.", by="agent", turn="a", conversation_id="c1")),
        submit(made.folder, _edit(made.doc, 1, "Typed.")))
    assert heard["chat"] == [("c1", 2, "agent")]
    (event,) = heard["doc"]
    assert event["by"] == "agent" and event["touched"] == {made.doc["tabs"][0]["id"]: [lead]}
    assert second not in json.dumps(event["touched"])


async def test_the_page_follows_once_the_edits_pause_and_not_later_than_its_limit(made, heard, monkeypatch):
    monkeypatch.setattr(writer, "PAGE_QUIET_S", 0.15)
    monkeypatch.setattr(writer, "PAGE_MAX_S", 0.4)
    page = made.folder / DOC_HTML
    await submit(made.folder, _edit(made.doc, 0, "First."))
    assert "First." not in page.read_text()
    await until(lambda: "First." in page.read_text())
    # Edits that never pause still get their page.
    stop_at = asyncio.get_running_loop().time() + 1.0
    n = 0
    while asyncio.get_running_loop().time() < stop_at:
        n += 1
        await submit(made.folder, _edit(made.doc, 0, f"Typing {n}."))
        await asyncio.sleep(0.02)
    assert "Typing" in page.read_text()


async def test_a_page_found_behind_is_rendered_without_an_edit(made, heard, monkeypatch):
    monkeypatch.setattr(writer, "PAGE_QUIET_S", 0.01)
    page = made.folder / DOC_HTML
    page.write_text("old")
    page_behind(made.folder, scope=LOCAL_SCOPE)
    await until(lambda: "Lead." in page.read_text())


async def test_an_idle_writer_goes_away_and_the_next_edit_gets_another(made, heard, monkeypatch):
    monkeypatch.setattr(writer, "IDLE_S", 0.05)
    monkeypatch.setattr(writer, "PAGE_QUIET_S", 0.01)
    await submit(made.folder, _edit(made.doc, 0, "A."))
    await until(lambda: not writer._writers[asyncio.get_running_loop()])
    assert (await submit(made.folder, _edit(made.doc, 0, "B."))).rev == 3


async def test_stopping_writes_what_is_queued(made, heard):
    sent = [asyncio.create_task(submit(made.folder, _edit(made.doc, 0, f"T{n}."))) for n in range(3)]
    await asyncio.sleep(0)
    await writer.stop(timeout=2)
    assert [t.result().rev for t in sent] == [2, 3, 4] and _texts(made.folder)[0] == "T2."


async def test_the_file_keeps_each_clients_number_and_readers_do_not_see_it(made, heard):
    done = await submit(made.folder, _edit(made.doc, 0, "A.", scope=ANN, client_id="t1", seq=5))
    raw = json.loads((made.folder / DOC_FILENAME).read_text())
    ((client, *number),) = raw[applied.FIELD]["clients"]
    # Whoever may read the doc may read its file: no one's id is in it.
    assert number == [5, 2] and "ann" not in client and "t1" not in client
    assert applied.FIELD in done.doc and applied.FIELD not in applied.without_applied(done.doc)


async def test_edits_a_batch_had_no_time_for_land_in_the_next(made, heard, batches, monkeypatch):
    monkeypatch.setattr(writer, "BATCH_BUDGET_S", 0)
    monkeypatch.setattr(writer, "PAUSE_S", 0)
    done = await asyncio.gather(*(submit(made.folder, _edit(made.doc, 0, f"T{n}.")) for n in range(3)))
    assert batches == [3, 2, 1] and [d.rev for d in done] == [2, 3, 4]


async def test_the_writer_rests_between_batches_so_another_replica_gets_the_lock(made, heard, monkeypatch):
    monkeypatch.setattr(writer, "MAX_BATCH", 1)
    monkeypatch.setattr(writer, "PAUSE_S", 0.3)
    clock = asyncio.get_running_loop().time
    answered = []

    async def one(n):
        await submit(made.folder, _edit(made.doc, 0, f"T{n}."))
        answered.append(clock())

    await asyncio.gather(one(1), one(2))
    assert answered[1] - answered[0] >= 0.3


async def test_edits_wait_without_holding_their_authors_slots(made, heard):
    """Twelve of one person's agents at once: a slot each would use up the person's share."""
    ann = TenantScope(org_mode=True, org_id="org-1", user_id="ann")
    with doc_lock_held(made.folder):
        sent = [asyncio.create_task(submit(made.folder, _edit(made.doc, 0, f"T{n}.", by="agent", scope=ann)))
                for n in range(12)]
        await asyncio.sleep(0.05)
        assert await asyncio.wait_for(run_efs(lambda: "free", scope=ann), timeout=0.5) == "free"
    assert [t.rev for t in await asyncio.gather(*sent)] == list(range(2, 14))


async def test_the_slot_is_the_docs_and_a_full_file_store_answers_busy(made, heard, monkeypatch):
    asked = []

    async def full(fn, *, scope, share_as=None):
        asked.append(share_as)
        raise FilesystemBusy()

    with monkeypatch.context() as patched:
        patched.setattr(writer, "run_efs", full)
        with pytest.raises(DocError) as busy:
            await submit(made.folder, _edit(made.doc, 0, "A."))
    assert busy.value.code == "busy" and asked == [f"doc:{made.folder.name}"]
    assert (await submit(made.folder, _edit(made.doc, 0, "B."))).rev == 2


async def test_the_writer_does_not_carry_its_first_authors_context(made, heard):
    turn_id = contextvars.ContextVar("turn_id", default=None)
    turn_id.set("turn-1")
    seen = []
    edit = _edit(made.doc, 0, "A.")

    def change(current, trail):
        seen.append(turn_id.get())
        return edit.change(current, trail)

    await submit(made.folder, replace(edit, change=change))
    assert seen == [None]


async def test_a_batch_refused_for_want_of_a_slot_is_logged_at_warning(made, heard, monkeypatch, caplog):
    async def full(fn, *, scope, share_as=None):
        raise FilesystemBusy(limiter="efs_share", share=share_as)

    monkeypatch.setattr(writer, "run_efs", full)
    caplog.set_level(logging.INFO, logger=writer.__name__)
    with pytest.raises(DocError):
        await submit(made.folder, _edit(made.doc, 0, "A."))
    busy, batch = _logged(caplog, "filesystem_busy"), _logged(caplog, "doc_batch")
    slug = made.folder.name
    assert (busy.levelno, busy.limiter, busy.share) == (logging.WARNING, "efs_share", f"doc:{slug}")
    assert (busy.artifact_slug, busy.count) == (slug, 1)
    assert (batch.levelno, batch.reason, batch.failed_count) == (logging.WARNING, "busy", 1)


async def test_a_batch_that_lands_is_logged_at_info(made, heard, caplog):
    caplog.set_level(logging.INFO, logger=writer.__name__)
    await submit(made.folder, _edit(made.doc, 0, "A."))
    assert _logged(caplog, "doc_batch").levelno == logging.INFO


async def test_the_writer_rests_after_a_page_render_too(made, heard, monkeypatch):
    """The render holds the doc's lock, so another replica gets its turn after it as after a batch."""
    monkeypatch.setattr(writer, "PAUSE_S", 0.3)
    real_render, real_write = writer.refresh_page, writer.mutate_batch
    rendering, ended, started = threading.Event(), [], []

    def slow_render(folder, **kw):
        rendering.set()
        time.sleep(0.2)
        real_render(folder, **kw)
        ended.append(time.monotonic())

    def timed_write(folder, writes, **kw):
        started.append(time.monotonic())
        return real_write(folder, writes, **kw)

    monkeypatch.setattr(writer, "refresh_page", slow_render)
    monkeypatch.setattr(writer, "mutate_batch", timed_write)
    page_behind(made.folder, scope=LOCAL_SCOPE)
    await until(rendering.is_set)
    await submit(made.folder, _edit(made.doc, 0, "A."))
    assert started[0] - ended[0] >= 0.29


async def test_a_page_the_lock_kept_waiting_is_rendered_later(made, heard, monkeypatch):
    monkeypatch.setattr(writer, "PAGE_QUIET_S", 0.01)
    real, calls = writer.refresh_page, []

    def busy_once(folder, **kw):
        calls.append(1)
        if len(calls) == 1:
            raise DocError("busy", "held")
        real(folder, **kw)

    monkeypatch.setattr(writer, "refresh_page", busy_once)
    await submit(made.folder, _edit(made.doc, 0, "First."))
    await until(lambda: "First." in (made.folder / DOC_HTML).read_text())


async def test_a_writer_that_died_is_replaced(made, heard):
    await submit(made.folder, _edit(made.doc, 0, "A."))
    (one,) = writer._writers[asyncio.get_running_loop()].values()
    one._task.cancel()
    await asyncio.gather(one._task, return_exceptions=True)
    done = await asyncio.wait_for(submit(made.folder, _edit(made.doc, 0, "B.")), timeout=2)
    assert done.rev == 3


async def test_undoing_a_rename_is_left_out_when_the_title_changed_again(made, heard):
    lead = made.doc["tabs"][0]["blocks"][0]["id"]
    mine = Edit(ops_change([{"op": "rename_doc", "title": "Mine"}], by="user"), "user", LOCAL_SCOPE, client_id="t1")
    agents = Edit(ops_change([{"op": "rename_doc", "title": "Agent's"},
                              {"op": "update", "id": lead, "set": {"text": "Agent."}}], by="agent"), "agent", LOCAL_SCOPE)
    renamed, _ = await asyncio.gather(submit(made.folder, mine), submit(made.folder, agents))
    assert "undo" not in renamed.result


async def test_stopping_while_the_lock_is_held_elsewhere_ends_in_time_and_says_not_saved(made, heard, monkeypatch):
    monkeypatch.setattr(writer, "MAX_BATCH", 1)
    with doc_lock_held(made.folder, by_another_replica=True):
        sent = [asyncio.create_task(submit(made.folder, _edit(made.doc, n, "A."))) for n in (0, 1)]
        await asyncio.sleep(0.05)
        started = asyncio.get_running_loop().time()
        await writer.stop(timeout=1)
        assert asyncio.get_running_loop().time() - started < 1.2
        # The edit of the batch that waited, and the one still queued behind it.
        answers = await asyncio.wait_for(asyncio.gather(*sent, return_exceptions=True), timeout=0.2)
    assert [a.code for a in answers] == ["busy", "busy"] and _texts(made.folder)[0] == "Lead."


async def test_an_edit_saved_while_stopping_is_still_announced(made, heard):
    held = doc_lock_held(made.folder, by_another_replica=True)
    with held:
        sent = asyncio.create_task(submit(made.folder, _edit(made.doc, 0, "A.")))
        await asyncio.sleep(0.05)
        stopping = asyncio.create_task(writer.stop(timeout=2))
        await asyncio.sleep(0.2)
    await stopping
    assert (await sent).rev == 2 and heard["doc"] and heard["republish"]


async def test_a_writer_cancelled_mid_write_never_writes_its_batch_again(made, heard):
    edit = Edit(ops_change([{"op": "insert", "position": "end", "markdown": "Once."}], by="user"), "user", LOCAL_SCOPE)
    with doc_lock_held(made.folder):
        sent = asyncio.create_task(submit(made.folder, edit))
        await asyncio.sleep(0.05)
        (one,) = writer._writers[asyncio.get_running_loop()].values()
        one._task.cancel()
    with pytest.raises(RuntimeError):
        await sent
    await submit(made.folder, _edit(made.doc, 0, "After."))
    assert _texts(made.folder).count("Once.") == 1


async def test_an_agents_edit_is_announced_before_the_person_in_its_batch_is_answered(made, monkeypatch):
    """The editor passes over an event no newer than its answer, and would miss what the agent changed."""
    order = []
    monkeypatch.setattr(writer.sync, "after_batch", lambda *a, **kw: order.append("event"))

    async def send(by, name):
        await submit(made.folder, _edit(made.doc, 0, f"{name}.", by=by))
        order.append(name)

    await asyncio.gather(send("user", "person"), send("agent", "agent"))
    assert order[0] == "event" and sorted(order[1:]) == ["agent", "person"]


async def test_an_editor_that_names_its_base_always_gets_its_undo(made, heard, monkeypatch):
    """It carries the undo over the later edit itself."""
    log = MemoryChangeLog()
    monkeypatch.setattr(writer, "get_changelog", lambda: log)
    base = read_doc(made.folder)[1]

    def mine(scope, client_id):
        ops = [{"op": "text", "id": made.doc["tabs"][0]["blocks"][0]["id"], "field": "text", "edit": ["X"]}]
        return Edit(ops_change(ops, by="user", base=base), "user", scope, client_id=client_id, seq=1, base=base)

    first, second = await asyncio.gather(submit(made.folder, mine(ANN, "a")), submit(made.folder, mine(BOB, "b")))
    assert first.result["undo"] and second.result["undo"] and _texts(made.folder)[0] == "XXLead."


async def test_a_log_that_does_not_answer_holds_neither_the_lock_nor_the_stop(made, heard, monkeypatch):
    # A port nothing listens on: every call retries until its deadline.
    monkeypatch.setattr(writer, "get_changelog", lambda: RedisChangeLog(build_sync_redis(url="redis://127.0.0.1:1/0")))
    monkeypatch.setattr(writer, "MAX_BATCH", 1)
    started = time.monotonic()
    first = asyncio.create_task(submit(made.folder, _edit(made.doc, 0, "A.")))
    second = asyncio.create_task(submit(made.folder, _edit(made.doc, 1, "B.")))
    await first
    assert time.monotonic() - started < writer.LOG_BUDGET_S + 0.5
    await writer.stop()
    assert time.monotonic() - started < writer.LOG_BUDGET_S + 0.5 + writer.STOP_BUDGET_S
    assert second.done() and _texts(made.folder) == ["A.", "B."]


async def test_undo_is_left_out_after_an_edit_that_does_not_say_what_it_changed(made, heard):
    def whole(current, trail):
        return {**current, "rev": current["rev"] + 1}, None

    mine, _ = await asyncio.gather(submit(made.folder, _edit(made.doc, 0, "Mine.")),
                                   submit(made.folder, Edit(whole, "agent", LOCAL_SCOPE)))
    assert "undo" not in mine.result


async def test_stopping_does_not_wait_for_a_page_behind_a_lock_held_elsewhere(made, heard, monkeypatch):
    monkeypatch.setattr(writer, "PAGE_QUIET_S", 0)
    with doc_lock_held(made.folder, by_another_replica=True):
        page_behind(made.folder, scope=LOCAL_SCOPE)
        await asyncio.sleep(0.1)
        started = asyncio.get_running_loop().time()
        await writer.stop(timeout=2)
        assert asyncio.get_running_loop().time() - started < 1.9


async def test_an_edit_after_a_stop_gets_a_writer_of_its_own(made, heard):
    await submit(made.folder, _edit(made.doc, 0, "A."))
    await writer.stop(timeout=0)
    assert (await submit(made.folder, _edit(made.doc, 0, "B."))).rev == 3


async def test_undoing_an_added_tab_is_left_out_when_someone_else_wrote_into_it(made, heard):
    tab = "t_abcd1234"
    add = [{"op": "add_tab", "id": tab, "title": "New", "blocks": [{"type": "paragraph", "text": ""}]}]
    insert = [{"op": "insert", "tab": tab, "position": "end", "markdown": "Agent's."}]
    mine, _ = await asyncio.gather(
        submit(made.folder, Edit(ops_change(add, by="user"), "user", LOCAL_SCOPE, client_id="t1")),
        submit(made.folder, Edit(ops_change(insert, by="agent"), "agent", LOCAL_SCOPE)))
    assert "undo" not in mine.result


async def test_edits_queued_behind_a_cancelled_write_are_answered(made, heard, monkeypatch):
    monkeypatch.setattr(writer, "MAX_BATCH", 1)
    with doc_lock_held(made.folder):
        sent = [asyncio.create_task(submit(made.folder, _edit(made.doc, n, "A."))) for n in (0, 1)]
        await asyncio.sleep(0.05)
        (one,) = writer._writers[asyncio.get_running_loop()].values()
        one._task.cancel()
    first, second = await asyncio.wait_for(asyncio.gather(*sent, return_exceptions=True), timeout=2)
    assert isinstance(first, RuntimeError) and isinstance(second, DocError) and second.code == "busy"


async def test_the_republish_takes_the_project_of_the_last_edit_that_names_one(made, heard):
    await asyncio.gather(submit(made.folder, _edit(made.doc, 0, "Typed.", project_id="p1")),
                         submit(made.folder, _edit(made.doc, 1, "Agent.", by="agent")))
    (asked,) = heard["republish"]
    assert asked["project_id"] == "p1"


async def test_the_rest_holds_for_a_sender_that_waits_for_each_answer(made, heard, monkeypatch):
    monkeypatch.setattr(writer, "PAUSE_S", 0.3)
    clock = asyncio.get_running_loop().time
    await submit(made.folder, _edit(made.doc, 0, "A."))
    first = clock()
    await submit(made.folder, _edit(made.doc, 0, "B."))
    assert clock() - first >= 0.3
    await asyncio.sleep(0.4)
    quiet = clock()
    await submit(made.folder, _edit(made.doc, 0, "C."))
    assert clock() - quiet < 0.25


async def test_two_peoples_clients_of_one_name_are_two_clients(made, heard):
    mine, _ = await asyncio.gather(
        submit(made.folder, _edit(made.doc, 0, "Mine.", scope=ANN, client_id="t1")),
        submit(made.folder, _edit(made.doc, 0, "Theirs.", scope=BOB, client_id="t1")))
    assert "undo" not in mine.result and heard["doc"][0]["client_id"] is None


async def test_a_restore_queued_behind_an_edit_keeps_that_edit_in_the_version_it_replaces(made, heard, batches):
    await submit(made.folder, _edit(made.doc, 1, "Agent.", by="agent"))
    write = restore_change(made.folder, 1)
    restore = Edit(write.change, "user", LOCAL_SCOPE, own_version=write.own_version)
    batches.clear()
    with doc_lock_held(made.folder):
        sent = [asyncio.create_task(submit(made.folder, edit))
                for edit in (_edit(made.doc, 0, "Person."), restore)]
        await asyncio.sleep(0.05)
    person, restored = await asyncio.gather(*sent)
    assert batches == [2, 1] and (person.rev, restored.rev) == (3, 4)
    assert _texts(made.folder) == ["Lead.", "Second."]
    assert read_version(made.folder, person.rev)["tabs"][0]["blocks"][0]["text"] == "Person."


async def until(ready, timeout: float = 3.0) -> None:
    end = asyncio.get_running_loop().time() + timeout
    while not ready():
        assert asyncio.get_running_loop().time() < end, "never happened"
        await asyncio.sleep(0.01)


class doc_lock_held:
    """The doc's lock, held by another thread for the length of the block, or the
    lock file alone, as another replica holds it."""

    def __init__(self, folder, *, by_another_replica: bool = False) -> None:
        self._lock = artifact_lock if by_another_replica else doc_lock
        self._release = threading.Event()
        self._held = threading.Event()
        self._thread = threading.Thread(target=self._hold, args=(folder,))

    def _hold(self, folder) -> None:
        with self._lock(folder):
            self._held.set()
            self._release.wait(5)

    def __enter__(self) -> None:
        self._thread.start()
        self._held.wait(5)

    def __exit__(self, *exc) -> None:
        self._release.set()


async def test_edits_waiting_out_the_rest_are_answered_when_the_writer_is_cancelled(made, heard, monkeypatch):
    monkeypatch.setattr(writer, "PAUSE_S", 30)
    await submit(made.folder, _edit(made.doc, 0, "A."))
    sent = asyncio.create_task(submit(made.folder, _edit(made.doc, 0, "B.")))
    await asyncio.sleep(0.05)
    (one,) = writer._writers[asyncio.get_running_loop()].values()
    one._task.cancel()
    with pytest.raises(DocError) as refused:
        await asyncio.wait_for(sent, timeout=1)
    assert refused.value.code == "busy" and _texts(made.folder)[0] == "A."
