"""The log of applied edits (cowork.docs.changelog) that replicas share, in Redis.

Imported where replicas share Redis only, so a desktop never loads the client.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from contextlib import AbstractContextManager
from functools import partial
from typing import TypeVar

from redis.exceptions import RedisError

from cowork.turnqueue.redis_client import get_sync_redis, redis_deadline, send_once

from . import changelog
from .changelog import Batch, LogUnavailable

T = TypeVar("T")

KEY_PREFIX = "cowork:doclog:"
# How many of the oldest batches are read at a time when the log is cut by size.
_TRIM_PAGE = 4


class RedisChangeLog:
    """For several replicas. A stream entry is a batch, ``<rev>-0`` its id; ``n`` counts the
    chain's bytes up to and with it, so what to cut is found without a second key. The
    doc's lock keeps other writers away between the reads here and the write."""

    def __init__(self, client=None) -> None:
        self._client = client

    def _redis(self):
        return self._client if self._client is not None else get_sync_redis()

    def within(self, seconds: float) -> AbstractContextManager[object]:
        return redis_deadline(budget_s=seconds)

    def last(self, topic: str) -> Batch | None:
        entry = self._newest(topic)
        return None if entry is None else entry[0]

    def _newest(self, topic: str) -> tuple[Batch, int] | None:
        found = _answered(lambda: self._redis().xrevrange(KEY_PREFIX + topic, count=1))
        return _decoded(found[0]) if found else None

    def after(self, topic: str, rev: int) -> list[Batch]:
        found = _answered(lambda: self._redis().xrange(KEY_PREFIX + topic, min=f"{rev + 1}-0"))
        return [_decoded(entry)[0] for entry in found]

    def append(self, topic: str, batch: Batch, *, clear: bool) -> None:
        key, payload = KEY_PREFIX + topic, json.dumps(batch, ensure_ascii=False, separators=(",", ":"))
        newest = None if clear else self._newest(topic)
        total = (newest[1] if newest else 0) + len(payload.encode("utf-8"))
        keep_from = self._first_kept(key, total - changelog.MAX_LOG_BYTES)

        def write() -> None:
            with send_once():
                pipe = self._redis().pipeline(transaction=True)
                if clear:
                    pipe.delete(key)
                pipe.xadd(key, {"b": payload, "n": total}, id=f"{batch['rev']}-0", maxlen=changelog.MAX_BATCHES, approximate=False)
                if keep_from is not None and not clear:
                    pipe.xtrim(key, minid=keep_from, approximate=False)
                pipe.expire(key, changelog.TTL_S)
                pipe.execute()

        try:
            _answered(write)
        except LogUnavailable:
            # The answer may be what got lost, not the write.
            written = self._newest(topic)
            if written is None or written[0]["hash"] != batch["hash"]:
                raise

    def _first_kept(self, key: str, surplus: int) -> str | None:
        """The id to cut the stream before, once the chain's first ``surplus`` bytes have to go."""
        start = "-"
        while surplus > 0:
            page = _answered(partial(self._redis().xrange, key, min=start, count=_TRIM_PAGE))
            for entry_id, fields in page:
                if int(fields["n"]) - len(fields["b"].encode("utf-8")) >= surplus:
                    return entry_id
            if len(page) < _TRIM_PAGE:
                return _next_id(page[-1][0]) if page else None
            start = f"({page[-1][0]}"
        return None


def _next_id(entry_id: str) -> str:
    return f"{int(entry_id.split('-')[0]) + 1}-0"


def _decoded(entry: tuple[str, dict[str, str]]) -> tuple[Batch, int]:
    try:
        return json.loads(entry[1]["b"]), int(entry[1]["n"])
    except (KeyError, ValueError, TypeError) as error:
        # Written by a newer rollout.
        raise LogUnavailable("unreadable batch") from error


def _answered(call: Callable[[], T]) -> T:
    try:
        return call()
    except (RedisError, OSError, TimeoutError) as error:
        raise LogUnavailable(type(error).__name__) from error


__all__ = ["KEY_PREFIX", "RedisChangeLog"]
