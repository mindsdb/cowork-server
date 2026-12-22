"""Cards this server asks during a remote (pod) turn, for a host tool.

A pod's own question lives in the pod: its card reaches the app as a
``turn_step`` reply and /answer queues the answer for the pod's stdin. A host
tool (turnqueue/host_tools.py) runs here, so a card it needs is asked here:

* ``ask_card`` adds the card to the turn's reply stream as the ``ask_user``
  step a pod would send, so the turn's relay renders, saves and retires it
  like any other, then waits for the answer and adds ``ask_user_answered``.
* /answer calls ``submit_card_answer`` first. An answer to one of these
  cards stops there and never reaches the pod, which doesn't know the
  question; any other id is the pod's and goes on to it.

Everything is in Redis, so /answer works from a replica that does not run the
turn. The first valid answer wins.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import redis.asyncio as aioredis
from redis.exceptions import RedisError, WatchError

from cowork.turnqueue.answers import RemoteAnswerResult
from cowork.turnqueue.redis_client import cancel_flag_key, get_redis, reply_stream_key

logger = logging.getLogger(__name__)

__all__ = ["CardOption", "ask_card", "submit_card_answer"]

#: Past the card's own wait, so a late answer still finds it and reads as late.
_KEY_GRACE_S = 30
#: How often a waiting card looks at whether its turn has ended.
_POLL_S = 1
#: How long a card out of time waits for an answer /answer has already claimed.
_LATE_ANSWER_WAIT_S = 2


@dataclass(frozen=True)
class CardOption:
    value: str
    label: str
    detail: str = ""


def _card_key(correlation_id: str, question_id: str) -> str:
    return f"cowork:hcard:{correlation_id}:{question_id}"


async def _add_step(r: aioredis.Redis, *, conversation_id: str, correlation_id: str, data: dict) -> None:
    # No reply number: the relay applies an unnumbered reply as it comes, and
    # the numbers are the controller's own.
    payload = json.dumps({"correlation_id": correlation_id, "kind": "turn_step", "data": data},
                         separators=(",", ":"), ensure_ascii=False)
    await r.xadd(reply_stream_key(conversation_id), {"payload": payload})


async def ask_card(
    *,
    conversation_id: str,
    correlation_id: str,
    prompt: str,
    options: Sequence[CardOption],
    timeout_s: int,
    closed: Callable[[], bool] = lambda: False,
    r: aioredis.Redis | None = None,
) -> tuple[str, str | None]:
    """Show a pick-one card and wait for its answer: ("answered", value),
    ("cancelled", None) for a skip, ("timeout", None), or ("error", None)
    when Redis failed or the turn ended (``closed``) first."""
    r = r or get_redis()
    question_id = f"host:{uuid.uuid4().hex}"
    key = _card_key(correlation_id, question_id)
    status, value = "error", None
    try:
        await r.set(key, json.dumps([option.value for option in options]), ex=timeout_s + _KEY_GRACE_S)
        await _add_step(r, conversation_id=conversation_id, correlation_id=correlation_id, data={
            "step": "ask_user", "id": question_id, "prompt": prompt, "timeout_s": timeout_s,
            "allow_custom": False,
            "options": [{"value": o.value, "label": o.label, "detail": o.detail} for o in options],
        })
        deadline = time.monotonic() + timeout_s
        popped = None
        while popped is None and (left := deadline - time.monotonic()) > 0:
            if closed():
                return "error", None
            popped = await r.blpop([f"{key}:answer"], timeout=min(_POLL_S, max(left, 0.1)))
        # Out of time: take the claim, so a late answer is refused rather than
        # accepted and dropped. If /answer holds it already, its answer is on
        # the way.
        if popped is None and not await r.set(f"{key}:claimed", "1", nx=True, ex=_KEY_GRACE_S):
            popped = await r.blpop([f"{key}:answer"], timeout=_LATE_ANSWER_WAIT_S)
        if closed():
            return "error", None
        if popped is None:
            status = "timeout"
        else:
            answer = json.loads(popped[1])
            status, value = ("cancelled", None) if answer.get("skipped") else ("answered", answer["values"][0])
    except (RedisError, ValueError, KeyError, IndexError):
        logger.warning("host card failed correlation_id=%s", correlation_id, exc_info=True)
        status, value = "error", None
    try:
        # The app closes the card on this step, whatever the outcome.
        await _add_step(r, conversation_id=conversation_id, correlation_id=correlation_id, data={
            "step": "ask_user_answered", "id": question_id, "status": status,
            "values": [value] if value is not None else [],
        })
    except RedisError:
        logger.warning("host card not closed correlation_id=%s", correlation_id, exc_info=True)
    return status, value


async def submit_card_answer(
    *, correlation_id: str, question_id: str, payload: dict, r: aioredis.Redis | None = None,
) -> RemoteAnswerResult | None:
    """Deliver /answer's ``payload`` to a card ``ask_card`` is waiting on.
    None when the turn has no such card: the question is the pod's."""
    r = r or get_redis()
    key = _card_key(correlation_id, question_id)
    offered = await r.get(key)
    if offered is None:
        return None
    if not payload.get("skipped"):
        values = payload.get("values") or []
        # One of the buttons, and nothing typed: the card offers no text box.
        if len(values) != 1 or values[0] not in json.loads(offered) or payload.get("text"):
            return RemoteAnswerResult.INVALID_OPTION
    claimed = f"{key}:claimed"
    cancel = cancel_flag_key(correlation_id)
    async with r.pipeline(transaction=True) as pipe:
        try:
            await pipe.watch(key, claimed, cancel)
            remaining_ms = await pipe.pttl(key)
            if remaining_ms <= 0 or await pipe.exists(cancel):
                return RemoteAnswerResult.NOT_FOUND
            if await pipe.exists(claimed):
                return RemoteAnswerResult.ALREADY_ANSWERED
            pipe.multi()
            # Keep the claim at least as long as the card can still be answered.
            pipe.set(claimed, "1", px=remaining_ms)
            pipe.rpush(f"{key}:answer", json.dumps(payload, separators=(",", ":"), ensure_ascii=False))
            pipe.pexpire(f"{key}:answer", remaining_ms)
            await pipe.execute()
        except WatchError:
            # A competing submission, timeout, Stop or expiry changed a watched key.
            if await r.exists(claimed):
                return RemoteAnswerResult.ALREADY_ANSWERED
            if not await r.exists(key) or await r.exists(cancel):
                return RemoteAnswerResult.NOT_FOUND
            # A connection failure while watching is also a WatchError. Let the
            # caller retry instead of acknowledging a choice we did not queue.
            raise
    return RemoteAnswerResult.ACCEPTED
