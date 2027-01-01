"""Both ways for the stop of two agents that keep waking each other: what bc441ebbb did for each case, beside what the
head does (both_ways_mail_loops.py).

The base column comes from the same module, run in an export of bc441ebbb, the factory-m0 commit the branch started
from. The bar:

- Must stop: a loop the user takes no part in, whatever opened the sender's turns. It wakes the partner three times.
- Must wake: mail between agents after the user acted on either of them, and mail that no pair repeats. None may
  change, since a message held here waits for the user."""

from pathlib import Path

import pytest

from tests.factory.both_ways_mail_loops import (
    CELLS, PARTNER, PEER, TASK_DONE, WAKEUP, CellOutcomes, Room, _long_turn, _woken_by, outcome,
)
from tests.factory.test_mail import mailroom  # noqa: F401
from tests.factory.test_mail_wake import _blocked

BASE = CellOutcomes.model_validate_json(
    (Path(__file__).parent / "fixtures" / "mail_loops_both_ways_bc441ebbb.json").read_text(encoding="utf-8"))
#: The loop the base stopped too.
STOPPED_AT_BASE = {"two agents answer each other"}


@pytest.mark.parametrize("cell", CELLS)
async def test_each_loop_stops_and_other_mail_wakes(mailroom, cell):
    found = await outcome(mailroom, cell)
    assert found.outcome == CELLS[cell].want
    if CELLS[cell].want == "stops" and cell != "two agents answer each other":
        assert found.woke == 3


def test_the_base_let_the_loops_run_and_lost_no_other_mail():
    base = {found.cell: found.outcome for found in BASE.outcomes}
    assert BASE.commit.startswith("bc441ebbb") and set(base) == set(CELLS)
    changed = {cell for cell, (want, _) in CELLS.items() if base[cell] != want}
    assert changed == {cell for cell, (want, _) in CELLS.items() if want == "stops"} - STOPPED_AT_BASE


@pytest.mark.parametrize(("run", "opener"), [
    (_long_turn, "user"), (_woken_by(TASK_DONE), "task_notification"), (_woken_by(PEER), "peer_message"),
    (_woken_by(WAKEUP, crons=((WAKEUP, False),)), "task_notification"),
    (_woken_by(WAKEUP, crons=((WAKEUP, True),)), "task_notification"),
])
async def test_the_fourth_message_of_a_loop_is_held_with_its_badge(mailroom, run, opener):
    room = Room(mailroom)
    try:
        assert await run(room) == [True] * 3 + [False] * 5
        assert room.openers()[-1] == opener
        assert room.badge() == "loop_stopped"
        assert {event["reason"] for event in _blocked(agent=room.agent(PARTNER))} == {"loop_stopped"}
    finally:
        await room.close()


async def test_a_held_message_stays_held_after_the_user_acts_and_the_next_one_wakes(mailroom):
    room = Room(mailroom)
    try:
        assert await _long_turn(room, times=4) == [True, True, True, False]
        [held] = [mail.id for mail in mailroom.rows() if mail.announced_at is None]
        room.answers(PARTNER, answered_in="inbox")
        assert await room.exchange()
        assert mailroom.row(held).announced_at is None and mailroom.row(held).read_at is None
        assert room.badge() == "loop_stopped"
    finally:
        await room.close()
