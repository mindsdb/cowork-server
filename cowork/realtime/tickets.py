"""Single-use tickets that open the realtime WebSocket.

A browser cannot put Authorization on a WebSocket handshake, so the client
mints a ticket over ordinary HTTP, where every existing auth layer applies,
and presents it in the handshake's query string. The store keeps only the
ticket's sha256, so a dump of it holds no usable ticket.
"""
from __future__ import annotations

import hashlib
import json
import secrets
import time
from dataclasses import dataclass
from typing import Callable, Generic, Protocol, TypeVar

from redis.exceptions import RedisError

from cowork.principal import Principal
from cowork.streaming.backend import get_backend
from cowork.turnqueue.redis_client import get_redis, redis_deadline

KEY_PREFIX = "cowork:ws:ticket:"
_REDIS_BUDGET_S = 2.0


class TicketStoreUnavailable(Exception):
    """The store could not answer; says nothing about the ticket itself."""


@dataclass(frozen=True)
class TicketClaims:
    principal: Principal | None
    issued_at: float

    def to_json(self) -> str:
        principal = None
        if self.principal is not None:
            principal = {
                "user_id": self.principal.user_id,
                "org_id": self.principal.org_id,
                "email": self.principal.email,
                "roles": sorted(self.principal.roles),
            }
        return json.dumps({"principal": principal, "issued_at": self.issued_at})

    @classmethod
    def from_json(cls, raw: str) -> TicketClaims:
        data = json.loads(raw)
        stored = data["principal"]
        principal = None
        if stored is not None:
            principal = Principal(
                user_id=stored["user_id"],
                org_id=stored["org_id"],
                email=stored["email"],
                roles=frozenset(stored["roles"]),
            )
        return cls(principal=principal, issued_at=float(data["issued_at"]))


def ticket_digest(ticket: str) -> str:
    return hashlib.sha256(ticket.encode()).hexdigest()


class Claims(Protocol):
    def to_json(self) -> str: ...


C = TypeVar("C", bound=Claims)


class MemoryTicketStore(Generic[C]):
    """For a single process: desktop and self-hosted."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._entries: dict[str, tuple[float, C]] = {}

    async def put(self, claims: C, *, ttl_s: int) -> str:
        now = self._clock()
        self._entries = {key: entry for key, entry in self._entries.items() if entry[0] > now}
        ticket = secrets.token_urlsafe(32)
        self._entries[ticket_digest(ticket)] = (now + ttl_s, claims)
        return ticket

    async def take(self, ticket: str) -> C | None:
        entry = self._entries.pop(ticket_digest(ticket), None)
        if entry is None or entry[0] <= self._clock():
            return None
        return entry[1]


class RedisTicketStore(Generic[C]):
    """For several replicas: the POST and the handshake may reach different pods.
    ``prefix`` keeps one kind of ticket from being taken as another."""

    def __init__(self, client=None, *, prefix: str = KEY_PREFIX,
                 from_json: Callable[[str], C] = TicketClaims.from_json) -> None:
        self._client = client
        self._prefix = prefix
        self._from_json = from_json

    def _redis(self):
        return self._client if self._client is not None else get_redis()

    async def put(self, claims: C, *, ttl_s: int) -> str:
        ticket = secrets.token_urlsafe(32)
        try:
            with redis_deadline(budget_s=_REDIS_BUDGET_S):
                stored = await self._redis().set(self._prefix + ticket_digest(ticket), claims.to_json(), ex=ttl_s, nx=True)
        except (RedisError, OSError, TimeoutError) as error:
            raise TicketStoreUnavailable(type(error).__name__) from error
        if not stored:
            raise TicketStoreUnavailable("ticket collision")
        return ticket

    async def take(self, ticket: str) -> C | None:
        key = self._prefix + ticket_digest(ticket)
        try:
            with redis_deadline(budget_s=_REDIS_BUDGET_S):
                async with self._redis().pipeline(transaction=True) as pipe:
                    pipe.get(key)
                    pipe.delete(key)
                    raw, _deleted = await pipe.execute()
        except (RedisError, OSError, TimeoutError) as error:
            raise TicketStoreUnavailable(type(error).__name__) from error
        if raw is None:
            return None
        try:
            return self._from_json(raw)
        except (ValueError, KeyError, TypeError) as error:
            # A record this replica cannot read, e.g. written by a newer
            # rollout: the client backs off and retries instead of giving up.
            raise TicketStoreUnavailable("unreadable ticket") from error


TicketStore = MemoryTicketStore[C] | RedisTicketStore[C]

_store: TicketStore[TicketClaims] | None = None


def get_ticket_store() -> TicketStore[TicketClaims]:
    global _store
    if _store is None:
        _store = RedisTicketStore() if get_backend() == "redis" else MemoryTicketStore()
    return _store


def reset_ticket_store_for_tests() -> None:
    global _store
    _store = None
