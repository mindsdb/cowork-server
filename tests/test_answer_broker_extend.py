"""More time on a waiting question, and how a question ends.

- AnswerBroker.extend moves a waiting question's deadline, and refuses a
  question that was answered, that settled, whose deadline passed, or that
  it never saw.
- The deadline is wall-clock time, the time the Factory ask's expires_at
  names, so a sleep of the machine that stops the loop's clock still ends
  the wait then. The loop clock bounds the wait too, so a wall clock set
  back does not stretch it.
- An answer once the time is up is refused, as More time is, even before
  the elicitor settles the question.
- CoworkElicitor.ask waits on the moving deadline, and settles the question
  when it times out, so More time and the timeout never both win.
- A closed question leaves a tombstone: a late answer gets 409, not 404.
- The idle watchdog leaves a turn alone while its question waits, however
  far More time moved the deadline past the watchdog's bound.
"""
from __future__ import annotations

import asyncio
import sys
from datetime import datetime, timedelta, timezone

import pytest

from anton.core.interaction.elicit import AskOption, AskRequest
from cowork.harnesses.anton_harness import elicitor as elicitor_module
from cowork.harnesses.anton_harness.elicitor import CoworkElicitor
from cowork.streaming import answers, sse_frame
from cowork.streaming.answers import AnswerBroker, AnswerPayload, SubmitResult
from cowork.streaming.buffer import FileStreamBuffer
from cowork.streaming.registry import RunRegistry, TurnLifecycle

from _fakes import opens

_REGISTRY_MODULE = sys.modules["cowork.streaming.registry"]

CID = "conv-1"
QID = "ask:abc"


def _request(*, timeout_s=300, **over) -> AskRequest:
    base = dict(
        prompt="Which database?",
        timeout_s=timeout_s,
        options=(
            AskOption(value="pg", label="postgres"),
            AskOption(value="my", label="mysql"),
        ),
    )
    base.update(over)
    return AskRequest(**base)


@pytest.fixture()
def broker() -> AnswerBroker:
    return AnswerBroker()


@pytest.fixture()
def elicitor(broker) -> CoworkElicitor:
    return CoworkElicitor(CID, broker, timeout_s=300)


# ── AnswerBroker.extend ───────────────────────────────────────────────


async def test_more_time_moves_the_deadline_and_names_it_in_utc(broker):
    broker.open(CID, QID, _request(), timeout_s=300)
    before = broker.deadline(conversation_id=CID, question_id=QID)

    result = broker.extend(conversation_id=CID, question_id=QID, seconds=300)

    assert result.status == "accepted"
    assert broker.deadline(conversation_id=CID, question_id=QID) == before + timedelta(seconds=300)
    # One clock: the deadline More time names is the one the elicitor waits until.
    assert result.deadline_wall == broker.deadline(conversation_id=CID, question_id=QID)
    assert result.deadline_wall.tzinfo == timezone.utc
    expected = datetime.now(timezone.utc) + timedelta(seconds=600)
    assert abs((result.deadline_wall - expected).total_seconds()) < 5


async def test_more_time_adds_up_with_no_cap(broker):
    broker.open(CID, QID, _request(), timeout_s=300)
    before = broker.deadline(conversation_id=CID, question_id=QID)
    for _ in range(4):
        assert broker.extend(conversation_id=CID, question_id=QID, seconds=300).status == "accepted"
    assert broker.deadline(conversation_id=CID, question_id=QID) == before + timedelta(seconds=1200)


async def test_more_time_for_a_question_it_never_saw_is_not_found(broker):
    result = broker.extend(conversation_id=CID, question_id=QID, seconds=300)
    assert (result.status, result.deadline_wall) == ("not_found", None)
    # A question with no clock has nothing to move either.
    broker.open(CID, QID, _request())
    assert broker.extend(conversation_id=CID, question_id=QID, seconds=300).status == "not_found"


async def test_more_time_after_an_answer_is_already_answered(broker):
    broker.open(CID, QID, _request(), timeout_s=300)
    assert broker.submit(CID, QID, AnswerPayload(values=("pg",))) is SubmitResult.ACCEPTED
    assert broker.extend(conversation_id=CID, question_id=QID, seconds=300).status == "already_answered"

    broker.close(CID, QID)
    assert broker.extend(conversation_id=CID, question_id=QID, seconds=300).status == "already_answered"


async def test_more_time_once_the_deadline_passed_is_expired(broker):
    """Refused even before the elicitor settles the question: it is about
    to, and an accepted extension would then be undone by that settle."""
    broker.open(CID, QID, _request(), timeout_s=0.01)
    await asyncio.sleep(0.03)
    assert broker.extend(conversation_id=CID, question_id=QID, seconds=300).status == "expired"

    assert broker.expire(conversation_id=CID, question_id=QID) is True
    assert broker.extend(conversation_id=CID, question_id=QID, seconds=300).status == "expired"
    broker.close(CID, QID)
    assert broker.extend(conversation_id=CID, question_id=QID, seconds=300).status == "expired"


async def test_a_settled_question_takes_no_answer(broker):
    future = broker.open(CID, QID, _request(), timeout_s=0.01)
    await asyncio.sleep(0.03)
    assert broker.expire(conversation_id=CID, question_id=QID) is True

    assert broker.submit(CID, QID, AnswerPayload(values=("pg",))) is SubmitResult.ALREADY_ANSWERED
    assert not future.done()


async def test_expire_leaves_a_question_whose_deadline_moved_waiting(broker):
    broker.open(CID, QID, _request(), timeout_s=300)
    assert broker.expire(conversation_id=CID, question_id=QID) is False
    assert broker.submit(CID, QID, AnswerPayload(values=("pg",))) is SubmitResult.ACCEPTED


async def test_more_time_must_add_time(broker):
    broker.open(CID, QID, _request(), timeout_s=300)
    with pytest.raises(ValueError):
        broker.extend(conversation_id=CID, question_id=QID, seconds=0)


# ── tombstones ────────────────────────────────────────────────────────


async def test_a_second_answer_after_the_question_closed_is_already_answered(broker):
    broker.open(CID, QID, _request(), timeout_s=300)
    assert broker.submit(CID, QID, AnswerPayload(values=("pg",))) is SubmitResult.ACCEPTED
    broker.close(CID, QID)  # what anton's elicit() does once it has the answer

    assert broker.submit(CID, QID, AnswerPayload(values=("my",))) is SubmitResult.ALREADY_ANSWERED
    # Another question of the conversation never existed.
    assert broker.submit(CID, "ask:other", AnswerPayload(values=("pg",))) is SubmitResult.NOT_FOUND


async def test_a_reopened_question_id_takes_an_answer_again(broker):
    """A held write asks again under its old id."""
    broker.open(CID, QID, _request(), timeout_s=300)
    broker.close(CID, QID)
    broker.open(CID, QID, _request(), timeout_s=300)
    assert broker.submit(CID, QID, AnswerPayload(values=("pg",))) is SubmitResult.ACCEPTED


async def test_discard_forgets_the_conversation_s_questions_and_tombstones(broker):
    broker.open(CID, "ask:closed", _request(), timeout_s=300)
    broker.close(CID, "ask:closed")
    waiting = broker.open(CID, "ask:open", _request(), timeout_s=300)
    broker.open("conv-2", "ask:closed", _request(), timeout_s=300)
    broker.close("conv-2", "ask:closed")

    broker.discard(conversation_id=CID)

    assert waiting.cancelled()
    assert broker.submit(CID, "ask:closed", AnswerPayload(values=("pg",))) is SubmitResult.NOT_FOUND
    assert broker.submit(CID, "ask:open", AnswerPayload(values=("pg",))) is SubmitResult.NOT_FOUND
    # The open question closed with no tombstone, and the close anton's
    # elicit() then runs leaves none either.
    broker.close(CID, "ask:open")
    assert broker.submit(CID, "ask:open", AnswerPayload(values=("pg",))) is SubmitResult.NOT_FOUND
    # Another conversation keeps its own.
    assert broker.submit("conv-2", "ask:closed", AnswerPayload(values=("pg",))) is SubmitResult.ALREADY_ANSWERED


async def test_reset_forgets_every_tombstone(broker):
    broker.open(CID, QID, _request(), timeout_s=300)
    broker.close(CID, QID)
    broker.reset()
    assert broker.submit(CID, QID, AnswerPayload(values=("pg",))) is SubmitResult.NOT_FOUND


async def test_the_oldest_tombstones_go_past_the_bound(broker, monkeypatch):
    monkeypatch.setattr(answers, "_TOMBSTONE_LIMIT", 2)
    for question_id in ("ask:1", "ask:2", "ask:3"):
        broker.open(CID, question_id, _request(), timeout_s=300)
        broker.close(CID, question_id)

    assert broker.submit(CID, "ask:1", AnswerPayload(values=("pg",))) is SubmitResult.NOT_FOUND
    assert broker.submit(CID, "ask:2", AnswerPayload(values=("pg",))) is SubmitResult.ALREADY_ANSWERED
    assert broker.submit(CID, "ask:3", AnswerPayload(values=("pg",))) is SubmitResult.ALREADY_ANSWERED


# ── awaits_answer ─────────────────────────────────────────────────────


async def test_a_conversation_awaits_an_answer_while_one_of_its_questions_waits(broker):
    assert broker.awaits_answer(conversation_id=CID) is False
    broker.open(CID, "ask:short", _request(), timeout_s=100)
    broker.open(CID, "ask:long", _request(), timeout_s=200)
    broker.open(CID, "ask:no-clock", _request())
    broker.open("conv-2", "ask:other", _request(), timeout_s=900)
    assert broker.awaits_answer(conversation_id=CID) is True

    # An answered question no longer waits, and the other one still does.
    broker.submit(CID, "ask:long", AnswerPayload(values=("pg",)))
    assert broker.awaits_answer(conversation_id=CID) is True

    # A question with no clock is not counted, and another conversation's is its own.
    broker.close(CID, "ask:short")
    assert broker.awaits_answer(conversation_id=CID) is False
    assert broker.awaits_answer(conversation_id="conv-2") is True


async def test_a_settled_question_no_longer_waits(broker):
    broker.open(CID, QID, _request(), timeout_s=0.01)
    await asyncio.sleep(0.03)
    broker.expire(conversation_id=CID, question_id=QID)
    assert broker.awaits_answer(conversation_id=CID) is False


# ── CoworkElicitor.ask on a moving deadline ───────────────────────────


async def test_more_time_keeps_the_wait_past_its_first_deadline(broker, elicitor):
    request = _request(timeout_s=0.2)
    await elicitor.begin(QID, request)
    asked = asyncio.create_task(elicitor.ask(QID, request))
    await asyncio.sleep(0.05)
    assert broker.extend(conversation_id=CID, question_id=QID, seconds=0.5).status == "accepted"

    await asyncio.sleep(0.3)  # past the first deadline
    assert not asked.done()

    assert broker.submit(CID, QID, AnswerPayload(values=("my",))) is SubmitResult.ACCEPTED
    answer = await asyncio.wait_for(asked, timeout=5)
    assert (answer.status, answer.values) == ("answered", ("my",))


async def test_the_wait_times_out_at_the_moved_deadline_and_settles(broker, elicitor):
    request = _request(timeout_s=0.05)
    await elicitor.begin(QID, request)
    assert broker.extend(conversation_id=CID, question_id=QID, seconds=0.1).status == "accepted"
    deadline = broker.deadline(conversation_id=CID, question_id=QID)

    answer = await asyncio.wait_for(elicitor.ask(QID, request), timeout=5)

    assert answer.status == "timeout"
    assert datetime.now(timezone.utc) >= deadline - timedelta(seconds=0.01)
    # Settled: neither an answer nor More time lands after the timeout.
    assert broker.submit(CID, QID, AnswerPayload(values=("pg",))) is SubmitResult.ALREADY_ANSWERED
    assert broker.extend(conversation_id=CID, question_id=QID, seconds=300).status == "expired"


async def test_more_time_and_the_timeout_never_both_win(broker, elicitor):
    """More time lands in the loop pass the wait's timer fires in, over and
    over. Whichever way each race goes, an accepted extension means the wait
    goes on to the answer, and a refused one means it timed out."""
    loop = asyncio.get_running_loop()
    for attempt in range(25):
        question_id = f"ask:{attempt}"
        request = _request(timeout_s=0.01)
        await elicitor.begin(question_id, request)
        extended: list[str] = []

        def more_time(question_id=question_id, extended=extended):
            result = broker.extend(conversation_id=CID, question_id=question_id, seconds=30)
            extended.append(result.status)
            if result.status == "accepted":
                loop.call_later(0.02, broker.submit, CID, question_id, AnswerPayload(values=("pg",)))

        loop.call_later(broker.seconds_left(conversation_id=CID, question_id=question_id), more_time)
        answer = await asyncio.wait_for(elicitor.ask(question_id, request), timeout=5)
        await elicitor.end(question_id)

        assert extended in (["accepted"], ["expired"])
        assert answer.status == ("answered" if extended == ["accepted"] else "timeout")


# ── a sleep of the machine ───────────────────────────────────────────


class _WallClock:
    """The broker's wall clock, which a test moves on its own. The loop's
    clock, like the machine's monotonic clock during a sleep, stays put."""

    def __init__(self) -> None:
        self.ahead = timedelta(0)

    def __call__(self) -> datetime:
        return datetime.now(timezone.utc) + self.ahead


@pytest.fixture()
def wall_clock(monkeypatch) -> _WallClock:
    clock = _WallClock()
    monkeypatch.setattr(answers, "_wall_now", clock)
    return clock


async def test_a_sleep_past_the_deadline_ends_the_wait_within_one_check(broker, elicitor, wall_clock, monkeypatch):
    """The machine sleeps for an hour with five minutes left. The loop's
    clock stops, so a wait on it alone would go on for those five minutes
    after the wake, while the ask's expires_at has already passed. The wait
    reads the wall clock again within one check, and times out. An answer
    in the moment before that check is refused, as More time is."""
    monkeypatch.setattr(elicitor_module, "_WALL_CLOCK_CHECK_S", 0.05)
    request = _request(timeout_s=300)
    await elicitor.begin(QID, request)
    asked = asyncio.create_task(elicitor.ask(QID, request))
    await asyncio.sleep(0.02)
    assert not asked.done()
    assert broker.awaits_answer(conversation_id=CID) is True

    wall_clock.ahead = timedelta(hours=1)  # the wake

    assert broker.awaits_answer(conversation_id=CID) is False
    assert broker.submit(CID, QID, AnswerPayload(values=("pg",))) is SubmitResult.ALREADY_ANSWERED
    assert broker.extend(conversation_id=CID, question_id=QID, seconds=300).status == "expired"
    answer = await asyncio.wait_for(asked, timeout=1)
    assert answer.status == "timeout"
    assert broker.submit(CID, QID, AnswerPayload(values=("pg",))) is SubmitResult.ALREADY_ANSWERED


async def test_a_wall_clock_set_back_does_not_stretch_the_wait(broker, elicitor, wall_clock, monkeypatch):
    """The wall clock steps back an hour while a question waits. The loop
    clock never steps back, so the wait still ends once its granted time is
    up, and the watchdog no longer counts it, rather than an hour later."""
    monkeypatch.setattr(elicitor_module, "_WALL_CLOCK_CHECK_S", 0.05)
    request = _request(timeout_s=0.2)
    await elicitor.begin(QID, request)
    asked = asyncio.create_task(elicitor.ask(QID, request))
    await asyncio.sleep(0.02)

    wall_clock.ahead = -timedelta(hours=1)  # the step back

    assert broker.awaits_answer(conversation_id=CID) is True
    answer = await asyncio.wait_for(asked, timeout=2)
    assert answer.status == "timeout"
    assert broker.awaits_answer(conversation_id=CID) is False
    assert broker.submit(CID, QID, AnswerPayload(values=("pg",))) is SubmitResult.ALREADY_ANSWERED
    assert broker.extend(conversation_id=CID, question_id=QID, seconds=300).status == "expired"


async def test_more_time_moves_the_loop_clock_bound_too(broker, wall_clock):
    """After a step back, More time still adds its seconds to the wait the loop clock bounds."""
    broker.open(CID, QID, _request(), timeout_s=0.05)
    wall_clock.ahead = -timedelta(hours=1)
    assert broker.extend(conversation_id=CID, question_id=QID, seconds=0.2).status == "accepted"

    await asyncio.sleep(0.1)  # past the first grant, within the second
    assert broker.awaits_answer(conversation_id=CID) is True
    await asyncio.sleep(0.2)
    assert broker.awaits_answer(conversation_id=CID) is False


async def test_without_a_sleep_the_wait_keeps_checking_and_still_takes_the_answer(broker, elicitor, monkeypatch):
    """Many checks before the deadline neither end the wait nor settle it."""
    monkeypatch.setattr(elicitor_module, "_WALL_CLOCK_CHECK_S", 0.01)
    request = _request(timeout_s=300)
    await elicitor.begin(QID, request)
    asked = asyncio.create_task(elicitor.ask(QID, request))
    await asyncio.sleep(0.1)  # about ten checks
    assert not asked.done()

    assert broker.submit(CID, QID, AnswerPayload(values=("my",))) is SubmitResult.ACCEPTED
    answer = await asyncio.wait_for(asked, timeout=1)
    assert (answer.status, answer.values) == ("answered", ("my",))


# ── the idle watchdog ─────────────────────────────────────────────────


@pytest.fixture()
def fast_watchdog(monkeypatch):
    """A 0.05 s idle bound in place of 600 s, sampled every 0.01 s."""
    monkeypatch.setattr(_REGISTRY_MODULE, "_IDLE_POLL_SECONDS", 0.01)
    monkeypatch.setattr(_REGISTRY_MODULE, "_MAX_TURN_IDLE_SECONDS", 0.05)
    yield
    answers.broker.reset()


def _created() -> dict:
    return {"sse": sse_frame("response.created", {"type": "response.created"})}


async def test_the_watchdog_leaves_a_turn_whose_question_waits_past_its_bound(tmp_path, fast_watchdog):
    elicitor = CoworkElicitor(CID, answers.broker)  # the broker the watchdog reads
    request = _request(timeout_s=1)
    asked = asyncio.Event()
    lifecycle = TurnLifecycle()

    async def produce(buffer):
        await buffer.append("sse", _created())
        await elicitor.begin(QID, request)
        asked.set()
        try:
            answer = await elicitor.ask(QID, request)
        finally:
            await elicitor.end(QID)
        await buffer.append("sse", {"sse": sse_frame("response.output_text.delta", {"delta": answer.status})})
        await buffer.close("completed")

    runs = RunRegistry()
    handle = await runs.start(
        conversation_id=CID, turn_id=0, open_buffer=opens(FileStreamBuffer(tmp_path / "turn.jsonl")),
        produce=produce, lifecycle=lifecycle,
    )
    await asyncio.wait_for(asked.wait(), timeout=5)
    # Twice More time: the question now waits up to 3 s, sixty idle bounds.
    for _ in range(2):
        assert answers.broker.extend(conversation_id=CID, question_id=QID, seconds=1).status == "accepted"

    await asyncio.sleep(0.4)  # eight idle bounds with no record written

    assert handle.is_running
    assert lifecycle.timed_out is False
    assert answers.broker.submit(CID, QID, AnswerPayload(values=("pg",))) is SubmitResult.ACCEPTED
    await asyncio.wait_for(handle.task, timeout=5)
    assert lifecycle.timed_out is False
    assert handle.buffer.is_closed


async def test_the_watchdog_reaps_a_silent_turn_once_its_question_s_wait_ended(tmp_path, fast_watchdog):
    """The exemption lasts to the deadline: a turn that stays silent after
    its question timed out is reaped as before."""
    elicitor = CoworkElicitor(CID, answers.broker)
    request = _request(timeout_s=0.1)
    lifecycle = TurnLifecycle()

    async def produce(buffer):
        await buffer.append("sse", _created())
        await elicitor.begin(QID, request)
        try:
            await elicitor.ask(QID, request)
        finally:
            await elicitor.end(QID)
        await asyncio.sleep(3600)  # wedged after the question, writing nothing

    runs = RunRegistry()
    handle = await runs.start(
        conversation_id=CID, turn_id=0, open_buffer=opens(FileStreamBuffer(tmp_path / "turn.jsonl")),
        produce=produce, lifecycle=lifecycle,
    )
    await asyncio.wait_for(asyncio.gather(handle.task, return_exceptions=True), timeout=5)

    assert lifecycle.timed_out is True
