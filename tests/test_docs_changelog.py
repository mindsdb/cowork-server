"""The log of a doc's applied edits, in memory and in Redis alike, and what is read out of it."""
from __future__ import annotations

import time

import fakeredis
import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from cowork.docs import changelog
from cowork.docs.changelog import (
    LogUnavailable,
    MemoryChangeLog,
    State,
    Timed,
    chain,
    get_changelog,
    new_batch,
)
from cowork.docs.doc_diff import size
from cowork.docs.redis_changelog import KEY_PREFIX, RedisChangeLog
from cowork.turnqueue.redis_client import build_sync_redis

TOPIC = "doc:/plan"


@pytest.fixture
def client():
    return fakeredis.FakeRedis(decode_responses=True)


@pytest.fixture(params=["memory", "redis"])
def log(request, client):
    return MemoryChangeLog() if request.param == "memory" else RedisChangeLog(client)


def _edit(rev: int, text: str = "") -> dict:
    return {"rev": rev, "by": "user", "userId": "ann", "clientId": "w1", "seq": rev, "doc": None, "tabs": {}, "text": text}


def _batch(rev: int, text: str = "") -> dict:
    """The batch from rev - 1 to ``rev``; a file's hash here is "h<rev>"."""
    return new_batch(State(rev - 1, f"h{rev - 1}"), State(rev, f"h{rev}"), [_edit(rev, text)])


def _fill(log, *revs: int, text: str = "") -> None:
    for rev in revs:
        log.append(TOPIC, _batch(rev, text), clear=False)


def _revs(batches) -> list[int]:
    return [b["rev"] for b in batches]


def test_what_is_added_is_read_back_in_order(log):
    assert log.last(TOPIC) is None and log.after(TOPIC, 0) == []
    _fill(log, 2, 3, 4)
    assert log.last(TOPIC) == {**_batch(4), "at": log.last(TOPIC)["at"]}
    assert _revs(log.after(TOPIC, 2)) == [3, 4] and _revs(log.after(TOPIC, 9)) == []
    assert log.last("doc:/other") is None


def test_a_new_chain_drops_the_old_one(log):
    _fill(log, 2, 3)
    log.append(TOPIC, _batch(9), clear=True)
    assert _revs(log.after(TOPIC, 0)) == [9]


def test_only_the_newest_batches_are_kept(log, monkeypatch):
    monkeypatch.setattr(changelog, "MAX_BATCHES", 3)
    _fill(log, *range(2, 8))
    assert _revs(log.after(TOPIC, 0)) == [5, 6, 7]


def test_the_log_is_cut_by_size_and_the_last_batch_always_stays(log, monkeypatch):
    each = size(_batch(2, "x" * 1000))
    monkeypatch.setattr(changelog, "MAX_LOG_BYTES", 3 * each + 100)
    _fill(log, *range(2, 12), text="x" * 1000)
    assert _revs(log.after(TOPIC, 0)) == [9, 10, 11]
    _fill(log, 12, text="x" * 20_000)
    assert _revs(log.after(TOPIC, 0)) == [12]
    _fill(log, 13)
    assert _revs(log.after(TOPIC, 0)) == [13]


def test_batches_already_dropped_do_not_count_toward_the_size(client, monkeypatch):
    """The count runs through the whole chain, so what the first limit cut must not be cut for twice."""
    log = RedisChangeLog(client)
    each = size(_batch(2, "x" * 1000))
    monkeypatch.setattr(changelog, "MAX_BATCHES", 4)
    monkeypatch.setattr(changelog, "MAX_LOG_BYTES", 5 * each)
    _fill(log, *range(2, 20), text="x" * 1000)
    assert _revs(log.after(TOPIC, 0)) == [16, 17, 18, 19]


def test_the_redis_log_lives_an_hour_after_the_last_edit(client):
    log = RedisChangeLog(client)
    _fill(log, 2)
    client.expire(KEY_PREFIX + TOPIC, 5)
    _fill(log, 3)
    assert client.ttl(KEY_PREFIX + TOPIC) > 3500 and client.keys("*") == [KEY_PREFIX + TOPIC]


def test_the_memory_log_forgets_docs_no_one_edits():
    now = [0.0]
    log = MemoryChangeLog(clock=lambda: now[0])
    _fill(log, 2)
    now[0] = changelog.TTL_S + 1
    assert log.last(TOPIC) is None
    log.append("doc:/other", _batch(2), clear=False)
    assert list(log._logs) == ["doc:/other"]


def _losing_answers(client, monkeypatch, *, applied: bool):
    """The transaction's answer never comes; ``applied``: Redis ran it all the same."""
    real = client.pipeline

    def pipeline(**kwargs):
        pipe = real(**kwargs)
        run = pipe.execute

        def execute():
            if applied:
                run()
            raise RedisConnectionError("gone")

        pipe.execute = execute
        return pipe

    monkeypatch.setattr(client, "pipeline", pipeline)


def test_a_write_whose_answer_was_lost_is_found_by_its_hash(client, monkeypatch):
    log = RedisChangeLog(client)
    _losing_answers(client, monkeypatch, applied=True)
    _fill(log, 2)
    assert _revs(log.after(TOPIC, 0)) == [2]


def test_a_write_that_did_not_happen_is_reported(client, monkeypatch):
    log = RedisChangeLog(client)
    _losing_answers(client, monkeypatch, applied=False)
    with pytest.raises(LogUnavailable):
        _fill(log, 2)


def test_a_batch_this_server_cannot_read_makes_the_log_unavailable(client):
    client.xadd(KEY_PREFIX + TOPIC, {"v2": "x"}, id="2-0")
    with pytest.raises(LogUnavailable):
        RedisChangeLog(client).last(TOPIC)


def test_a_redis_that_does_not_answer_costs_no_more_than_its_time():
    # A port nothing listens on: the client retries until its deadline.
    log = Timed(RedisChangeLog(build_sync_redis(url="redis://127.0.0.1:1/0")), TOPIC, 0.3)
    started = time.monotonic()
    for call in (log.last, lambda: log.after(1), lambda: log.append(_batch(2), clear=True)):
        with pytest.raises(LogUnavailable):
            call()
    assert time.monotonic() - started < 0.8


def test_once_the_time_is_up_the_log_is_not_asked():
    log = MemoryChangeLog()
    _fill(log, 2)
    with pytest.raises(LogUnavailable):
        Timed(log, TOPIC, 0).last()


def test_a_batch_too_big_gives_up_its_largest_edits():
    edits = [_edit(2, "a" * 150_000), _edit(3, "b"), _edit(4, "c" * 200_000), _edit(5, "d" * 150_000)]
    batch = new_batch(State(1, "h1"), State(5, "h5"), edits)
    assert ["reload" in e for e in batch["edits"]] == [False, False, True, False]
    assert batch["edits"][2] == {"rev": 4, "by": "user", "userId": "ann", "clientId": "w1", "seq": 4, "reload": True}
    assert size(batch) <= changelog.MAX_BATCH_BYTES + 200 and len(edits[2]["text"]) == 200_000


def test_a_chain_leads_from_one_state_to_the_file():
    batches = [_batch(3), _batch(4), _batch(5)]
    assert chain(batches, State(2, "h2"), "h5") == batches
    # A batch may already be there for a write this reader has not seen in the file.
    assert chain(batches, State(2, "h2"), "h4") == batches
    assert chain([], State(5, "h5"), "h5") == []


@pytest.mark.parametrize("batches, start, end", [
    ([_batch(4), _batch(5)], State(2, "h2"), "h5"),  # one is missing
    ([_batch(3), _batch(5)], State(2, "h2"), "h5"),
    ([_batch(3)], State(2, "h2"), "h4"),  # the file has an edit the log never got
    ([_batch(3)], State(2, "other"), "h3"),  # the same rev of another text
    ([], State(2, "h2"), "h3"),
], ids=["cut", "gap", "behind", "forked", "empty"])
def test_a_broken_chain_leads_nowhere(batches, start, end):
    assert chain(batches, start, end) is None


def test_there_is_no_log_unless_editing_together_is_on(monkeypatch):
    settings = type("Settings", (), {"doc_coedit": False})()
    monkeypatch.setattr(changelog, "get_app_settings", lambda: settings)
    monkeypatch.setattr("cowork.streaming.backend.get_backend", lambda: "file")
    assert get_changelog() is None
    settings.doc_coedit = True
    assert isinstance(get_changelog(), MemoryChangeLog) and get_changelog() is get_changelog()
    monkeypatch.setattr("cowork.streaming.backend.get_backend", lambda: "redis")
    assert isinstance(get_changelog(), RedisChangeLog)
