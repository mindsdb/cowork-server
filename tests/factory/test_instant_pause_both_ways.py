"""Both ways for the Pause that stops the turn: what each Pause did at BASE_COMMIT, beside what it does at the head, cell by
cell (both_ways_instant_pause.py).

Each column comes from a fixture that module captured: the base's in an export of the PR's merge base, and the head's at
the pushed commit after the last change to the rule. At the base a Pause waited for the agent's own turn to end, here 240
seconds after the click, while its row already said the agent was writing its note. The bar:

- Must change: a Pause in the middle of a turn ends it with one key, on each kind of agent. So does one with a sign-off
  open, one that loses its turn's end to a queued message, another session's message or a background task, and one clicked
  while the agent waits for a background task. A background task that finishes after the pause leaves the agent Paused.
- Must stay: a Pause that holds on a permission ask, a usage limit or the user's unsent text, a prompt the user sends after
  the click, which no key cuts off, an idle agent's Pause, a work item's close, which waits for the turn's end, a message
  that wakes a Paused agent, and every Stop.
- New flags: "Pause not finished" when a turn outlives its key for 20 seconds or a note runs for over 2 minutes, both of
  which the base showed as writing the note for as long as it took. A note of 100 seconds and a turn that ends 15 seconds
  after the key read no such thing.

Every cell names its reason in ``CHANGED`` or stands in ``SAME``. No measured rates exist for these pauses, so the counts
weigh every cell the same.
"""

from pathlib import Path

from tests.factory.both_ways_instant_pause import (  # noqa: F401 - the fixtures
    TASK_SECONDS,
    PauseOutcome,
    PauseOutcomes,
    code,
    desktop,
    run_cells,
    world,
)

BASE_COMMIT = "db4cc99e5dd237384d93033222ecb5c0ff39441c"
#: The pushed commit after the last change to the rule. A later change to the rule captures a new one beside it.
HEAD_COMMIT = "75b4f9b1283b305013af87ecb5f52ed4406d539b"
UNFINISHED = "stopping: stop_wrap_up_unfinished"


def _column(commit: str) -> dict[str, PauseOutcome]:
    path = Path(__file__).parent / "fixtures" / f"instant_pause_both_ways_{commit[:9]}.json"
    column = PauseOutcomes.model_validate_json(path.read_text(encoding="utf-8"))
    assert column.commit == commit
    return {outcome.cell: outcome for outcome in column.outcomes}


BASE, HEAD = _column(BASE_COMMIT), _column(HEAD_COMMIT)

ENDS = "the key ends the turn at the click, where the base let the agent work on"
AGAIN = "a turn the user didn't ask for opens before the note, and gets a key of its own"
RESTS = "the turn a background task opens gets a key, so the agent stays Paused, where the base read Working and then Idle"
SLOW = "the key can't end the turn sooner, and its row says that it stops its turn"
NAMED = "the row says Pause not finished and why, and keeps Stop, where the base said the agent was writing its note"
LATE = "the click's key was lost with the restart, so the next one goes once the lost claim expires, a minute later"
KEPT = "the key ends the turn the click found, and what follows is as it was"

CHANGED: dict[str, str] = {
    "Claude Code tab: Pause in the middle of a turn": ENDS,
    "Codex tab: Pause in the middle of a turn": ENDS,
    "Code mode: Pause in the middle of a turn": ENDS,
    "Anton: Pause in the middle of a turn": ENDS,
    "Claude Code tab: Pause in a turn with its sign-off open": ENDS,
    "Code mode: Pause in a turn with its sign-off open": ENDS,
    "Claude Code tab: another session's message opens a turn before the note": AGAIN,
    "Claude Code tab: a background task's notice opens a turn before the note": AGAIN,
    "Code mode: a message that waited in Code's queue runs as the turn ends": AGAIN,
    "Claude Code tab: a command it left in the background finishes once it is Paused": RESTS,
    "Claude Code tab: Pause while it waits for a background task, which then finishes": ENDS,
    "Claude Code tab: its turn outlives the key": NAMED,
    "Claude Code tab: its turn ends 15 s after the click, once its tool lets go": SLOW,
    "Codex tab: the hook that reports its turn's end never runs": NAMED,
    "Claude Code tab: Cowork restarts as the Pause is clicked": LATE,
    "Claude Code tab: its note takes 100 s": KEPT,
    "Claude Code tab: its note takes 3 min": NAMED,
    "Claude Code tab: the user sends a prompt of their own before the note": KEPT,
    "Codex tab: the user sends a prompt of their own before the note": KEPT,
    "Code mode: the user sends a prompt of their own before the note": KEPT,
    "Claude Code tab: the user's unsent text sits in the box": KEPT,
    "Claude Code tab: another session's message reaches the Paused agent": KEPT,
}

SAME = (
    "Claude Code tab: a permission ask stays open",
    "Codex tab: a permission ask stays open",
    "Claude Code tab: a usage limit holds its turn",
    "Claude Code tab: Pause on an idle agent",
    "Claude Code tab: its work item closes, which waits for the turn's end",
    "Claude Code tab: Stop in the middle of a turn",
    "Codex tab: Stop in the middle of a turn",
    "Code mode: Stop in the middle of a turn",
    "Anton: Stop in the middle of a turn",
)


def _flagged(column: dict[str, PauseOutcome]) -> set[str]:
    return {cell for cell, outcome in column.items() if any(shown.startswith(UNFINISHED) for shown in outcome.shown)}


def test_the_head_reads_as_recorded(world):
    assert {outcome.cell: outcome for outcome in run_cells(world)} == HEAD, (
        "the rule changed since the recorded head column: capture it again at the new commit")


def test_every_changed_pause_has_its_reason():
    assert list(HEAD) == list(BASE)
    assert set(CHANGED) | set(SAME) == set(BASE) and not set(CHANGED) & set(SAME)
    assert {cell for cell in BASE if HEAD[cell] != BASE[cell]} == set(CHANGED)


def test_a_pause_ends_the_work_the_base_let_run():
    for cell, reason in CHANGED.items():
        assert BASE[cell].keys == 0, cell
        if reason in {ENDS, AGAIN, RESTS}:
            # Each of these worked on until its turn ended by itself. The turns a key can't reach at the click wait for a poll.
            assert BASE[cell].worked_on == TASK_SECONDS and HEAD[cell].worked_on <= 5, cell
            assert HEAD[cell].shown[-1] == "stopped: stopped_wrote_note", cell
        elif reason == KEPT:
            assert HEAD[cell].keys == 1, cell


def test_the_new_flags_are_the_pauses_that_hang():
    assert not _flagged(BASE)
    assert _flagged(HEAD) == {cell for cell, reason in CHANGED.items() if reason in {NAMED, LATE}}
