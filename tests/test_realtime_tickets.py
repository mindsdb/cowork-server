from __future__ import annotations

import asyncio

import fakeredis.aioredis
import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from cowork.principal import Principal
from cowork.realtime import tickets
from cowork.realtime.tickets import (
    MemoryTicketStore,
    RedisTicketStore,
    TicketClaims,
    TicketStoreUnavailable,
    ticket_digest,
)

ALICE = Principal(user_id="u-1", org_id="o-1", email="a@example.com", roles=frozenset({"member"}))


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def fake_redis():
    return fakeredis.aioredis.FakeRedis(decode_responses=True)


@pytest.fixture(params=["memory", "redis"])
def store(request, fake_redis):
    return MemoryTicketStore() if request.param == "memory" else RedisTicketStore(client=fake_redis)


async def test_a_ticket_gives_back_its_claims_once(store):
    claims = TicketClaims(principal=ALICE, issued_at=5.0)
    ticket = await store.put(claims, ttl_s=60)
    assert len(ticket) >= 43
    assert await store.take(ticket) == claims
    assert await store.take(ticket) is None


async def test_a_local_mode_ticket_has_no_principal(store):
    ticket = await store.put(TicketClaims(principal=None, issued_at=1.0), ttl_s=60)
    assert (await store.take(ticket)).principal is None


async def test_an_unknown_ticket_is_none(store):
    assert await store.take("not-a-ticket") is None


async def test_two_redemptions_at_once_get_one_claims(store):
    ticket = await store.put(TicketClaims(principal=ALICE, issued_at=1.0), ttl_s=60)
    results = await asyncio.gather(store.take(ticket), store.take(ticket))
    assert sorted(result is None for result in results) == [False, True]


async def test_the_memory_store_forgets_an_expired_ticket():
    clock = Clock()
    store = MemoryTicketStore(clock=clock)
    ticket = await store.put(TicketClaims(principal=None, issued_at=1.0), ttl_s=60)
    clock.now += 61
    assert await store.take(ticket) is None


async def test_redis_holds_the_digest_not_the_ticket(fake_redis):
    store = RedisTicketStore(client=fake_redis)
    ticket = await store.put(TicketClaims(principal=ALICE, issued_at=1.0), ttl_s=60)
    keys = await fake_redis.keys("cowork:ws:ticket:*")
    assert keys == [f"cowork:ws:ticket:{ticket_digest(ticket)}"]
    assert 0 < await fake_redis.ttl(keys[0]) <= 60


async def test_a_redis_failure_is_unavailable_not_unknown():
    class Broken:
        async def set(self, *args, **kwargs):
            raise RedisConnectionError("down")

        def pipeline(self, *args, **kwargs):
            raise RedisConnectionError("down")

    store = RedisTicketStore(client=Broken())
    with pytest.raises(TicketStoreUnavailable):
        await store.put(TicketClaims(principal=None, issued_at=1.0), ttl_s=60)
    with pytest.raises(TicketStoreUnavailable):
        await store.take("anything")


def test_the_store_follows_the_stream_backend(monkeypatch):
    monkeypatch.setattr(tickets, "get_backend", lambda: "redis")
    tickets.reset_ticket_store_for_tests()
    assert isinstance(tickets.get_ticket_store(), RedisTicketStore)
    monkeypatch.setattr(tickets, "get_backend", lambda: "file")
    tickets.reset_ticket_store_for_tests()
    assert isinstance(tickets.get_ticket_store(), MemoryTicketStore)
    tickets.reset_ticket_store_for_tests()


@pytest.mark.parametrize("raw", ["not json", '{"issued_at": 1.0}', '{"principal": {"user_id": "u"}, "issued_at": 1.0}'])
async def test_an_unreadable_record_is_unavailable_not_a_crash(fake_redis, raw):
    store = RedisTicketStore(client=fake_redis)
    ticket = await store.put(TicketClaims(principal=None, issued_at=1.0), ttl_s=60)
    keys = await fake_redis.keys("cowork:ws:ticket:*")
    await fake_redis.set(keys[0], raw)
    with pytest.raises(TicketStoreUnavailable):
        await store.take(ticket)


async def test_one_kind_of_ticket_is_not_taken_as_another(fake_redis):
    ticket = await RedisTicketStore(client=fake_redis).put(TicketClaims(principal=ALICE, issued_at=1.0), ttl_s=60)
    assert await RedisTicketStore(client=fake_redis, prefix="other:").take(ticket) is None
