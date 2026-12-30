"""Cards this server asks for a host tool of a remote (pod) turn: shown on the
turn's reply stream, answered through /answer, and never sent to the pod."""
from __future__ import annotations

import asyncio
import json

import fakeredis.aioredis
import pytest

from cowork.turnqueue import host_cards
from cowork.turnqueue.answers import RemoteAnswerResult
from cowork.turnqueue.host_cards import CardOption, ask_card, submit_card_answer
from cowork.turnqueue.producer import step_stream_events
from cowork.turnqueue.redis_client import answer_queue_key, reply_stream_key

CORR = "corr-1"
CONV = "conv-1"
OPTIONS = [CardOption("confirm", "Schedule", "Create this scheduled task"), CardOption("cancel", "Cancel")]


@pytest.fixture
def redis():
    return fakeredis.aioredis.FakeRedis(decode_responses=True)


async def _steps(redis) -> list[dict]:
    entries = await redis.xrange(reply_stream_key(CONV))
    replies = [json.loads(fields["payload"]) for _id, fields in entries]
    assert all(reply["correlation_id"] == CORR and reply["kind"] == "turn_step" for reply in replies)
    return [reply["data"] for reply in replies]


async def _shown_card(redis) -> dict:
    for _ in range(200):
        steps = await _steps(redis)
        if steps:
            return steps[0]
        await asyncio.sleep(0.01)
    raise AssertionError("no card was shown")


def _ask(redis, **overrides):
    kwargs = {"conversation_id": CONV, "correlation_id": CORR, "prompt": "**Schedule “Digest”?**",
              "options": OPTIONS, "timeout_s": 30, "r": redis, **overrides}
    return asyncio.create_task(ask_card(**kwargs))


async def test_a_confirmed_card_returns_the_button_and_closes_on_the_stream(redis):
    asking = _ask(redis)
    card = await _shown_card(redis)
    assert card["step"] == "ask_user" and card["allow_custom"] is False
    assert [option["value"] for option in card["options"]] == ["confirm", "cancel"]
    # The relay renders it as it renders a pod's question.
    (event,) = step_stream_events(card)
    assert event.id == card["id"] and event.request.prompt == "**Schedule “Digest”?**"

    result = await submit_card_answer(correlation_id=CORR, question_id=card["id"], payload={"values": ["confirm"]}, r=redis)
    assert result is RemoteAnswerResult.ACCEPTED
    assert await asking == ("answered", "confirm")
    closing = (await _steps(redis))[-1]
    assert closing == {"step": "ask_user_answered", "id": card["id"], "status": "answered", "values": ["confirm"]}
    # Nothing went to the pod, which never asked this question.
    assert await redis.llen(answer_queue_key(CORR)) == 0


async def test_a_question_this_server_did_not_ask_is_left_for_the_pod(redis):
    assert await submit_card_answer(correlation_id=CORR, question_id="ask:1", payload={"values": ["a"]}, r=redis) is None


@pytest.mark.parametrize("payload", [
    {"values": ["delete-everything"]},
    {"values": ["confirm", "cancel"]},
    {"values": ["confirm"], "text": "and also"},
    {"text": "yes"},
])
async def test_an_answer_the_card_never_offered_is_refused_and_the_card_stays_open(redis, payload):
    asking = _ask(redis)
    card = await _shown_card(redis)
    result = await submit_card_answer(correlation_id=CORR, question_id=card["id"], payload=payload, r=redis)
    assert result is RemoteAnswerResult.INVALID_OPTION
    assert not asking.done()
    await submit_card_answer(correlation_id=CORR, question_id=card["id"], payload={"values": ["cancel"]}, r=redis)
    assert await asking == ("answered", "cancel")


async def test_only_the_first_answer_counts(redis):
    asking = _ask(redis)
    card = await _shown_card(redis)
    submit = lambda value: submit_card_answer(  # noqa: E731
        correlation_id=CORR, question_id=card["id"], payload={"values": [value]}, r=redis)
    assert await submit("cancel") is RemoteAnswerResult.ACCEPTED
    assert await submit("confirm") is RemoteAnswerResult.ALREADY_ANSWERED
    assert await asking == ("answered", "cancel")


async def test_a_skipped_card_is_cancelled(redis):
    asking = _ask(redis)
    card = await _shown_card(redis)
    await submit_card_answer(correlation_id=CORR, question_id=card["id"], payload={"skipped": True}, r=redis)
    assert await asking == ("cancelled", None)


async def test_an_unanswered_card_times_out_and_refuses_a_late_answer(redis):
    asking = _ask(redis, timeout_s=1)
    card = await _shown_card(redis)
    assert await asking == ("timeout", None)
    assert (await _steps(redis))[-1]["status"] == "timeout"
    late = await submit_card_answer(correlation_id=CORR, question_id=card["id"], payload={"values": ["confirm"]}, r=redis)
    assert late is RemoteAnswerResult.ALREADY_ANSWERED


async def test_a_card_stops_waiting_when_its_turn_ends(redis, monkeypatch):
    monkeypatch.setattr(host_cards, "_POLL_S", 0.1)
    ended = False
    asking = _ask(redis, closed=lambda: ended)
    await _shown_card(redis)
    ended = True
    assert await asyncio.wait_for(asking, 2) == ("error", None)


async def test_an_answer_can_be_retried_if_delivery_fails_before_commit(redis, monkeypatch):
    from redis.exceptions import ConnectionError

    asking = _ask(redis)
    card = await _shown_card(redis)
    submission = dict(correlation_id=CORR, question_id=card["id"], payload={"values": ["confirm"]}, r=redis)

    async def fail_delivery(*args, **kwargs):
        raise ConnectionError("connection lost before EXEC")

    with monkeypatch.context() as patch:
        patch.setattr(type(redis.pipeline()), "execute", fail_delivery)
        with pytest.raises(ConnectionError):
            await submit_card_answer(**submission)

    assert await submit_card_answer(**submission) is RemoteAnswerResult.ACCEPTED
    assert await asking == ("answered", "confirm")


async def test_a_finished_card_rejects_duplicates_for_its_full_lifetime(redis, monkeypatch):
    import time

    asking = _ask(redis, timeout_s=100)
    card = await _shown_card(redis)
    submission = dict(correlation_id=CORR, question_id=card["id"], payload={"values": ["confirm"]}, r=redis)
    assert await submit_card_answer(**submission) is RemoteAnswerResult.ACCEPTED
    assert await asking == ("answered", "confirm")

    later = time.time() + 95
    monkeypatch.setattr(time, "time", lambda: later)
    assert await submit_card_answer(**submission) is RemoteAnswerResult.ALREADY_ANSWERED
