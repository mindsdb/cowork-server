"""One-time tokens that let a realtime connection open one doc.

The connection carries no bearer, and which projects a person sees can't be
told without it, so the checks are HTTP's and the token says how they came out.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

from cowork.realtime.tickets import MemoryTicketStore, RedisTicketStore, TicketStore
from cowork.streaming.backend import get_backend

KEY_PREFIX = "cowork:doclive:"
TOKEN_TTL_S = 60


@dataclass(frozen=True)
class LiveClaims:
    user_id: str | None
    org_id: str | None
    artifact_id: str
    project_id: str | None
    folder: str
    can_edit: bool

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, raw: str) -> LiveClaims:
        return cls(**json.loads(raw))


_store: TicketStore[LiveClaims] | None = None


def get_token_store() -> TicketStore[LiveClaims]:
    global _store
    if _store is None:
        _store = (RedisTicketStore(prefix=KEY_PREFIX, from_json=LiveClaims.from_json) if get_backend() == "redis"
                  else MemoryTicketStore())
    return _store


def reset_token_store_for_tests() -> None:
    global _store
    _store = None
