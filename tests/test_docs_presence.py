"""Who else is in a doc: carets and the blocks an agent has in hand, across editors and replicas."""
# ruff: noqa: F811 - fixtures of test_docs_live, taken by name
from __future__ import annotations

import asyncio
import time

import fakeredis
import fakeredis.aioredis
import pytest
from live_docs import Editor, until
from test_docs_live import folder, log  # noqa: F401

from cowork.common.settings.app_settings import get_app_settings
from cowork.docs.hub import DocHub, doc_topic, hub, live_topic
from cowork.docs.live import handler, presence, subscription, watch
from cowork.docs.live.presence import Presence
from cowork.docs.relay import DocRelay
from cowork.principal import Principal


@pytest.fixture(autouse=True)
def several_people(log, monkeypatch):
    monkeypatch.setenv("COWORK_TRUST_IDENTITY_HEADERS", "true")
    get_app_settings.cache_clear()


def caret(at: int, *, rev: int = 1, block: str = "b", head: int | None = None) -> dict:
    return {"rev": rev, "block": block, "field": "text", "anchor": at, "head": at if head is None else head}


def seen(editor: Editor) -> list[dict]:
    """The others as ``editor`` was last told of them, without the ids made for the occasion."""
    told = editor.heard("presence")
    return [{k: v for k, v in p.items() if k != "id"} for p in told[-1]["people"]] if told else []


def person(user: str, *, cursor: dict | None = None, locked: tuple[str, ...] = ()) -> dict:
    return {"userId": user, "cursor": cursor, "locked": list(locked)}


async def pair(folder) -> tuple[Editor, Editor]:
    ann, bob = Editor(folder, user="ann"), Editor(folder, "bob", user="bob")
    await ann.open()
    await bob.open()
    await until(lambda: seen(ann) and seen(bob))
    return ann, bob


async def test_everyone_sees_who_else_is_there_and_where(folder):
    ann, bob = await pair(folder)
    assert seen(ann) == [person("bob")] and seen(bob) == [person("ann")]
    ann.send("cursor", cursor=caret(3))
    await until(lambda: seen(bob) == [person("ann", cursor=caret(3))])
    ann.send("cursor", cursor=None)
    await until(lambda: seen(bob) == [person("ann")])
    assert seen(ann) == [person("bob")]


async def test_whoever_leaves_is_gone(folder):
    ann, bob = await pair(folder)
    ann.leave()
    await until(lambda: seen(bob) == [])


async def test_an_editor_back_on_a_new_connection_is_there_once_with_what_it_says_now(folder):
    ann, bob = await pair(folder)
    ann.send("cursor", cursor=caret(3))
    ann.send("lock", blocks=["b_1"])
    await until(lambda: seen(bob) == [person("ann", cursor=caret(3), locked=("b_1",))])
    again = Editor(folder, user="ann")  # nothing says yet that the first connection is lost
    await again.open()
    again.send("cursor", cursor=caret(9))
    await until(lambda: seen(bob) == [person("ann", cursor=caret(9))])
    ann.leave()
    await asyncio.sleep(0.25)
    assert seen(bob) == [person("ann", cursor=caret(9))]


async def test_whoever_is_not_let_in_any_more_is_gone_whatever_they_send(folder):
    ann, bob = await pair(folder)
    ann.send("lock", blocks=["b_1"])
    await until(lambda: seen(bob) == [person("ann", locked=("b_1",))])
    ann.expire()
    await until(lambda: ann.heard("closed"))
    ann.send("lock", blocks=["b_2"])
    await asyncio.sleep(0.25)
    assert seen(bob) == []


async def test_a_reader_is_told_at_once_who_is_there(folder):
    await pair(folder)
    await asyncio.sleep(0.25)
    cat = Editor(folder, "cat", user="cat")
    await cat.open(can_edit=False)
    await until(lambda: len(seen(cat)) == 2)


async def test_whoever_loses_the_right_to_edit_is_not_shown_but_sees_the_rest(folder):
    ann, bob = await pair(folder)
    assert (await ann.open(can_edit=False))["canEdit"] is False
    await until(lambda: seen(bob) == [])
    ann.send("cursor", cursor=caret(1))
    bob.send("cursor", cursor=caret(2))
    await until(lambda: seen(ann) == [person("bob", cursor=caret(2))])
    assert seen(bob) == []


async def test_a_persons_other_window_is_nobody_else(folder):
    one, two = Editor(folder, user="ann"), Editor(folder, "two", user="ann")
    await one.open()
    await two.open()
    two.send("cursor", cursor=caret(1))
    await asyncio.sleep(0.25)
    assert one.heard("presence") == two.heard("presence") == []


async def test_the_blocks_an_agent_has_in_hand_are_told_until_there_are_none(folder):
    ann, bob = await pair(folder)
    ann.send("lock", blocks=["b_1", "b_2"])
    await until(lambda: seen(bob) == [person("ann", locked=("b_1", "b_2"))])
    ann.send("lock", blocks=[])
    await until(lambda: seen(bob) == [person("ann")])


async def test_a_renewal_keeps_the_caret_and_the_blocks(folder):
    ann, bob = await pair(folder)
    ann.send("cursor", cursor=caret(3))
    ann.send("lock", blocks=["b_1"])
    whole = [person("ann", cursor=caret(3), locked=("b_1",))]
    await until(lambda: seen(bob) == whole)
    told = len(bob.heard("presence"))
    await ann.open()
    await asyncio.sleep(0.25)
    assert seen(bob) == whole and len(bob.heard("presence")) == told


async def test_a_caret_comes_after_the_text_it_is_in(folder):
    ann, bob = await pair(folder)
    await ann.saved(ann.type("A"))
    ann.send("cursor", cursor=caret(1, rev=2))
    await until(lambda: seen(bob) == [person("ann", cursor=caret(1, rev=2))])
    kinds = [m["type"] for m in bob.socket.heard]
    assert kinds.index("doc.changes") < len(kinds) - 1 - kinds[::-1].index("doc.presence")


async def test_carets_moving_fast_are_told_ten_times_a_second_and_read_no_log(folder, monkeypatch):
    ann, bob = await pair(folder)
    await asyncio.sleep(0.15)
    reads = []
    after = watch.LiveDoc.after
    monkeypatch.setattr(watch.LiveDoc, "after", lambda self, state: reads.append(state) or after(self, state))
    told, began = len(bob.heard("presence")), time.monotonic()
    for at in range(15):
        ann.send("cursor", cursor=caret(at))
        await asyncio.sleep(0.01)
    await until(lambda: seen(bob) == [person("ann", cursor=caret(14))])
    most = (time.monotonic() - began) / presence.GAP_S + 2
    assert len(bob.heard("presence")) - told <= most and reads == []


async def test_a_flood_of_carets_leaves_edits_alone(folder):
    ann, bob = await pair(folder)
    for at in range(100):
        ann.send("cursor", cursor=caret(at))
    await ann.saved(ann.type("A"))
    await until(lambda: seen(bob)[0]["cursor"])
    assert seen(bob) == [person("ann", cursor=caret(handler.MAX_CURSORS_PER_S - 1))]
    assert ann.heard("refused") == ann.heard("closed") == []


@pytest.mark.parametrize("kind, fields", [
    ("cursor", {}), ("cursor", {"cursor": "here"}), ("cursor", {"cursor": {"rev": 1}}),
    ("cursor", {"cursor": {**caret(1), "field": "html"}}), ("cursor", {"cursor": caret(-1)}),
    ("cursor", {"cursor": caret(1, block="b" * 101)}),
    ("lock", {}), ("lock", {"blocks": "b_1"}), ("lock", {"blocks": ["b"] * 501}), ("lock", {"blocks": [1]}),
])
async def test_what_makes_no_sense_is_passed_over(folder, kind, fields):
    ann, bob = await pair(folder)
    ann.send(kind, **fields)
    ann.send("cursor", cursor=caret(7))
    await until(lambda: seen(bob) == [person("ann", cursor=caret(7))])


async def test_nothing_is_taken_for_a_doc_not_open(folder):
    ann = Editor(folder, user="ann")
    ann.send("cursor", cursor=caret(1))
    ann.send("lock", blocks=["b"])
    assert ann.socket.heard == [] and not watch._docs.get(asyncio.get_running_loop())


async def test_a_name_comes_of_the_email_only_where_no_directory_has_it(folder, monkeypatch):
    def named(email):
        return subscription._name(Principal(user_id="u", org_id="o", email=email))

    assert [named(e) for e in ("ann.lee@acme.test", "bob+docs@acme.test", "", "@x")] == ["Ann Lee", "Bob", None, None]
    assert subscription._name(None) is None
    monkeypatch.setattr(get_app_settings(), "tenancy_mode", "org")
    assert named("ann.lee@acme.test") is None


# ---------------------------------------------------------------- replicas


async def test_replicas_tell_each_other_and_a_new_one_asks(folder, monkeypatch):
    """Two of them in one process: each is a sender of its own on the topic."""
    news = []
    there = Presence(folder, lambda: news.append(1))
    try:
        there.put({"id": "x", **person("bob", cursor=caret(2))})
        await asyncio.sleep(0.05)
        ann = Editor(folder, user="ann")
        await ann.open()
        await until(lambda: seen(ann) == [person("bob", cursor=caret(2))])
        assert [p["userId"] for p in there.others("bob")] == ["ann"]
        ann.leave()
        await until(lambda: there.others("bob") == [])
    finally:
        there.stop()


async def test_replicas_that_repeat_themselves_are_no_news(folder):
    ann, bob = await pair(folder)
    there = {name: {**person(name), "id": name} for name in ("cat", "dan")}
    for name in ("cat", "dan"):
        hub.publish(live_topic(folder), {"from": name, "people": [there[name]]})
    await until(lambda: len(seen(bob)) == 3)
    told = len(bob.heard("presence"))
    hub.publish(live_topic(folder), {"from": "cat", "people": [there["cat"]]})
    await asyncio.sleep(0.25)
    assert len(bob.heard("presence")) == told


async def test_a_replica_that_went_silent_is_forgotten(folder, monkeypatch):
    monkeypatch.setattr(presence, "BEAT_S", 0.05)
    monkeypatch.setattr(presence, "GAP_S", 0.0)
    monkeypatch.setattr(presence, "GONE_S", 0.3)
    ann = Editor(folder, user="ann")
    await ann.open()
    there = Presence(folder, lambda: None)
    there.put({"id": "x", **person("bob")})
    await until(lambda: seen(ann) == [person("bob")])
    await asyncio.sleep(0.5)  # it goes on speaking
    assert seen(ann) == [person("bob")]
    for task in there._tasks:
        task.cancel()
    await until(lambda: seen(ann) == [])


async def test_people_on_another_replica_come_through_redis_and_wake_no_reader_of_the_doc(folder):
    server = fakeredis.FakeServer()
    there = DocHub()
    relays = [DocRelay(h, fakeredis.aioredis.FakeRedis(server=server, decode_responses=True)) for h in (hub, there)]
    for relay in relays:
        relay.start()
    try:
        readers, theirs = hub.subscribe(doc_topic(folder)), there.subscribe(live_topic(folder))
        ann = Editor(folder, user="ann")
        await ann.open()
        async with asyncio.timeout(10):
            while not seen(ann):  # the first may go out before the relays listen
                there.publish(live_topic(folder), {"from": "r2", "people": [{"id": "x", **person("bob")}]})
                await asyncio.sleep(0.1)
        ann.send("cursor", cursor=caret(4))
        async with asyncio.timeout(10):
            while (await theirs.get())["people"] != [{"id": ann_id(ann), **person("ann", cursor=caret(4))}]:
                pass
        assert readers.empty()
    finally:
        for relay in relays:
            await relay.stop()


def ann_id(editor: Editor) -> str:
    return handler._sessions[editor.connection]._docs[editor.doc["id"]]._person["id"]
