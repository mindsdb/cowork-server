"""The limit on a Stop's wrap-up text (``session_wrap_up.WRAP_UP_LIMIT``): a text that doesn't go within it names
what kept it and keeps Stop now, a wait the row already names doesn't count, and Stop now stops an agent whose text
opened no turn. Each test moves the clock the both-ways table uses (both_ways_wrap_up_limit.py)."""

import pytest
from sqlmodel import Session, create_engine

from cowork.factory.event_stream import events_after
from cowork.factory.models import FactorySessionRow
from tests.factory.both_ways_wrap_up_limit import RETRY_SECONDS, World, code, desktop, world  # noqa: F401 - fixtures

UNFINISHED = "stop_wrap_up_unfinished"
WRITING = "stopping_wrap_up"


def _row(world: World, name: str) -> dict:
    with Session(create_engine(world.uri)) as db:
        return db.get(FactorySessionRow, name).projection


def _line(world: World, name: str) -> tuple[str, str, str | None, str | None]:
    row = _row(world, name)
    return row["state"], row["line_code"], row["line_args"]["cause"], row["action_code"]


def _stops(world: World, name: str) -> list[str]:
    return [row.data["how"] for row in events_after(db_uri=world.uri, after=0)
            if row.kind == "stopped" and row.session_id == name]


@pytest.mark.parametrize(("outcome", "cause"), [("unconfirmed", "not_typed"), ("no_row", "no_row"), ("dialog", "dialog")])
def test_a_text_refused_past_the_limit_names_what_kept_it_and_keeps_stop_now(world, outcome, cause):
    world.ready_text("build")
    world.refuse("build", outcome, seconds=30)
    assert _line(world, "build") == ("stopping", WRITING, None, "stop_now")
    # One second short of the limit, the receipt still reads as a retry.
    world.advance(14)
    world.refuse("build", outcome, seconds=0)
    assert _line(world, "build") == ("stopping", WRITING, None, "stop_now")
    world.advance(RETRY_SECONDS)
    world.refuse("build", outcome, seconds=0)
    assert _line(world, "build") == ("stopping", UNFINISHED, cause, "stop_now")
    assert _row(world, "build")["stop_attempt"]["phase"] == "ready"


def test_the_cause_stays_through_the_next_claim_and_grant_and_goes_once_the_text_is_typed(world):
    scope = world.ready_text("build")
    world.refuse("build", "dialog", seconds=45)
    world.advance(RETRY_SECONDS)
    command = world.claim("build")
    assert _row(world, "build")["stop_attempt"]["phase"] == "claimed"
    assert _line(world, "build") == ("stopping", UNFINISHED, "dialog", "stop_now")
    world.receipt(command, "authorized")
    assert _line(world, "build") == ("stopping", UNFINISHED, "dialog", "stop_now")
    world.receipt(command, "dispatched")
    assert _line(world, "build") == ("stopping", WRITING, None, "stop_now")
    attempt = _row(world, "build")["stop_attempt"]
    assert (attempt["overdue"], attempt["ready_since"]) == (None, None)
    world.wrap_up_turn(scope, 2)
    assert _row(world, "build")["state"] == "stopped"


def test_a_later_receipt_names_the_newest_cause(world):
    world.ready_text("build")
    world.refuse("build", "dialog", seconds=45)
    world.advance(RETRY_SECONDS)
    world.refuse("build", "no_row", seconds=0)
    assert _line(world, "build") == ("stopping", UNFINISHED, "no_row", "stop_now")


def test_the_users_unsent_text_keeps_its_own_line_and_starts_the_limit_over(world):
    world.ready_text("build")
    world.refuse("build", "unconfirmed", seconds=60, reason="draft")
    assert _line(world, "build") == ("stopping", "stop_wrap_up_waits_draft", None, "stop_now")
    assert _row(world, "build")["stop_attempt"]["overdue"] is None
    # The box is empty again and the typing is still refused: the limit counts from the last draft receipt.
    world.advance(RETRY_SECONDS)
    world.refuse("build", "unconfirmed", seconds=15)
    assert _line(world, "build") == ("stopping", WRITING, None, "stop_now")
    world.advance(RETRY_SECONDS)
    world.refuse("build", "unconfirmed", seconds=0)
    assert _line(world, "build") == ("stopping", UNFINISHED, "not_typed", "stop_now")


def test_a_draft_after_the_limit_takes_the_line_back(world):
    world.ready_text("build")
    world.refuse("build", "dialog", seconds=45)
    world.advance(RETRY_SECONDS)
    world.refuse("build", "unconfirmed", seconds=0, reason="draft")
    assert _line(world, "build") == ("stopping", "stop_wrap_up_waits_draft", None, "stop_now")
    assert _row(world, "build")["stop_attempt"]["overdue"] is None


def test_an_open_ask_keeps_its_own_line_and_starts_the_limit_over(world):
    scope = world.ready_text("build")
    world.ask(scope, "ask-1")
    world.refuse("build", "dialog", seconds=60)
    assert _line(world, "build") == ("needs_you", "stop_wrap_up_waits_ask", None, "stop_now")
    assert _row(world, "build")["stop_attempt"]["overdue"] is None
    world.advance(1)
    world.answer(scope, "ask-1")
    world.advance(RETRY_SECONDS)
    world.refuse("build", "dialog", seconds=15)
    assert _line(world, "build") == ("stopping", WRITING, None, "stop_now")


def test_a_usage_limit_keeps_its_own_line_and_starts_the_limit_over(world):
    scope = world.ready_text("build")
    world.limit(scope)
    world.refuse("build", "unconfirmed", seconds=60)
    row = _row(world, "build")
    assert (row["state"], row["line_code"], row["action_code"]) == ("limit_reached", "stop_wrap_up_waits_limit", None)
    attempt = row["stop_attempt"]
    assert attempt["overdue"] is None
    # The last receipt under the limit restarted the count.
    assert attempt["ready_since"] == attempt["phase_at"]


def test_a_turn_that_opens_under_the_grant_takes_the_line_back_and_its_end_starts_the_limit_over(world):
    scope = world.ready_text("build")
    world.refuse("build", "unconfirmed", seconds=45)
    world.advance(RETRY_SECONDS)
    command = world.claim("build")
    assert _line(world, "build") == ("stopping", UNFINISHED, "not_typed", "stop_now")
    # The user's own prompt opens a turn while desktop main holds the grant.
    world.turn(scope, 2)
    assert _line(world, "build") == ("stopping", WRITING, None, "stop_now")
    world.receipt(command, "unconfirmed")
    attempt = _row(world, "build")["stop_attempt"]
    assert (attempt["phase"], attempt["overdue"], attempt["ready_since"]) == ("awaiting_turn_end", None, None)
    world.advance(120)
    world.end(scope, 2)
    world.refuse("build", "unconfirmed", seconds=30)
    assert _line(world, "build") == ("stopping", WRITING, None, "stop_now")


def test_a_stop_that_never_gets_its_note_reaches_the_line_and_stop_now_then_stops_it(world):
    world.ready_text("build")
    world.refuse("build", "unconfirmed", seconds=13 * 60)
    assert _line(world, "build") == ("stopping", UNFINISHED, "not_typed", "stop_now")
    assert world.stop("build", "now") == []
    row = _row(world, "build")
    assert (row["state"], row["line_code"], row["stop_attempt"]) == ("stopped", "stopped", None)
    assert _stops(world, "build") == ["now"]


def test_an_attempt_stored_before_the_limit_starts_its_count_at_its_first_receipt(world):
    world.ready_text("build")
    with Session(create_engine(world.uri)) as db:
        stored = db.get(FactorySessionRow, "build")
        attempt = {key: value for key, value in stored.projection["stop_attempt"].items()
                   if key not in {"ready_since", "overdue"}}
        stored.projection = {**stored.projection, "stop_attempt": attempt}
        db.add(stored)
        db.commit()
    world.advance(600)
    world.refuse("build", "unconfirmed", seconds=30)
    assert _line(world, "build") == ("stopping", WRITING, None, "stop_now")
    world.advance(RETRY_SECONDS)
    world.refuse("build", "unconfirmed", seconds=0)
    assert _line(world, "build") == ("stopping", UNFINISHED, "not_typed", "stop_now")


@pytest.mark.parametrize("harness", ["claude_code", "codex_tab"])
def test_stop_now_stops_an_agent_whose_typed_text_opened_no_turn_within_the_limit(world, harness):
    scope = world.agent("build", harness=harness)
    world.stop("build")
    world.end(scope, 1)
    world.type_text("build")
    world.advance(45)
    assert _line(world, "build") == ("stopping", WRITING, None, "stop_now")
    assert world.stop("build", "now") == []
    assert (_row(world, "build")["state"], _stops(world, "build")) == ("stopped", ["now"])


@pytest.mark.parametrize("harness", ["claude_code", "codex_tab"])
def test_stop_now_within_the_limit_still_sends_its_key_for_the_turn_about_to_open(world, harness):
    scope = world.agent("build", harness=harness)
    world.stop("build")
    world.end(scope, 1)
    world.type_text("build")
    world.advance(44)
    command, = world.stop("build", "now")
    assert (command["how"], _row(world, "build")["state"], _stops(world, "build")) == ("now", "working", [])


def test_stop_now_stops_an_agent_whose_grant_typed_nothing_within_the_limit(world):
    world.ready_text("build")
    command = world.claim("build")
    world.receipt(command, "authorized")
    world.advance(44)
    assert _row(world, "build")["stop_attempt"]["phase"] == "authorized"
    world.advance(1)
    assert world.stop("build", "now") == []
    assert (_row(world, "build")["state"], _stops(world, "build")) == ("stopped", ["now"])


def test_stop_now_sends_its_key_while_the_typed_texts_turn_runs_past_the_limit(world):
    scope = world.agent("build", harness="codex_tab")
    world.stop("build")
    world.end(scope, 1)
    world.type_text("build")
    # A Codex hook that reports the wrap-up's prompt as the user's: the turn runs in phase dispatched.
    world.turn(scope, 2)
    world.advance(120)
    command, = world.stop("build", "now")
    assert (command["how"], _row(world, "build")["state"], _stops(world, "build")) == ("now", "working", [])


def test_stop_now_sends_its_key_to_an_engine_whose_queued_text_waits_past_the_limit(world):
    scope = world.agent("build", harness="codex_engine")
    world.stop("build")
    assert _row(world, "build")["stop_attempt"]["phase"] == "dispatched"
    world.advance(300)
    world.end(scope, 1)
    attempt = _row(world, "build")["stop_attempt"]
    assert (attempt["phase"], attempt["turn_open"]) == ("dispatched", False)
    world.advance(1)
    command, = world.stop("build", "now")
    assert (command["how"], _row(world, "build")["state"], _stops(world, "build")) == ("now", "working", [])
