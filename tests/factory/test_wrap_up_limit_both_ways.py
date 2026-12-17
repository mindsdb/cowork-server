"""Both ways for the wrap-up limit: what each Stop's row read at 8f2262eae, beside what the head reads, cell by cell
(both_ways_wrap_up_limit.py).

The base column comes from ``FIXTURE``, which the same module captured in an export of 8f2262eae, the factory-m0
commit the branch starts from. There a text that never goes keeps reading "Stopping… writing its note" for as long
as desktop main refuses it, and a Stop now on a typed text that opened no turn leaves the row Working. The bar:

- Must change: a text refused for a minute names what kept it (a dialog, no terminal, or not typed) and keeps Stop
  now, and Stop now stops an agent whose typed text opened no turn for a minute.
- Must stay: a restore dialog that closes within 40 seconds, the user's unsent text, an ask, a usage limit, a turn
  that runs for minutes after Stop, a Codex tab's long wrap-up turn, an engine's text queued behind a running turn,
  a Stop now within the limit, an idle agent's Stop, and every stop that ends in Stopped.
- New flag: a claim desktop main never answered expires after a minute, past the limit, so that row names
  ``not_typed`` until the next claim types the text, 15 seconds later at most. At the base it kept saying the agent
  was writing its note through a minute in which nothing was typed. It is in ``EXPLAINED``.

Every changed cell names its reason in ``EXPLAINED``, every reason there names a changed cell, and every must-stay
cell is as it was. No measured rates exist for these stops, so the counts weigh every cell the same.
"""

from pathlib import Path

from tests.factory.both_ways_wrap_up_limit import (  # noqa: F401 - the fixtures
    CellOutcome,
    CellOutcomes,
    code,
    desktop,
    run_cells,
    world,
)

BASE_COMMIT = "8f2262eae2a0aadc45d1cbcb2b142aa432546ed2"
FIXTURE = Path(__file__).parent / "fixtures" / f"wrap_up_limit_both_ways_{BASE_COMMIT[:9]}.json"
BASE = CellOutcomes.model_validate_json(FIXTURE.read_text(encoding="utf-8"))
#: The head column, captured at the pushed commit after the last change to the rule. A later change to the rule
#: captures a new one beside it.
HEAD_COMMIT = "2a0e3ff21f7a30c5eb16abc9c6e0b4bfb31600e3"
HEAD = CellOutcomes.model_validate_json(
    (Path(__file__).parent / "fixtures" / f"wrap_up_limit_both_ways_{HEAD_COMMIT[:9]}.json").read_text(encoding="utf-8"),
)

NAMED = "the text didn't go within the limit, so the row names what kept it and keeps Stop now"
STOPS = "no turn opened on the typed text within the limit, so Stop now stops the agent with no key"
LOST = (
    "the lost claim expired after a minute, past the limit: the row names not_typed until the next claim types the "
    "text, where the base said the agent was writing its note"
)


def _unfinished(cause: str) -> CellOutcome:
    return CellOutcome(cell="", state="stopping", line="stop_wrap_up_unfinished", cause=cause, action="stop_now")


#: Each changed cell, what the head reads, and why.
EXPLAINED: dict[str, tuple[CellOutcome, str]] = {
    "Claude Code tab: every typing refused for 60 s": (_unfinished("not_typed"), NAMED),
    "Claude Code tab: no terminal for 60 s": (_unfinished("no_row"), NAMED),
    "Claude Code tab: a dialog stays open for 60 s": (_unfinished("dialog"), NAMED),
    "Claude Code tab: the text went in, no turn for 60 s, then Stop now": (
        CellOutcome(cell="", state="stopped", line="stopped", cause=None, action="resume"), STOPS),
    "Claude Code tab: one claim lost, at the poll after it expired": (_unfinished("not_typed"), LOST),
}

MUST_STAY = (
    "Claude Code tab: every typing refused for 60 s, then Stop now",
    "Claude Code tab: a restore dialog open for 40 s",
    "Claude Code tab: the restore dialog closed, the text typed and its turn ended",
    "Claude Code tab: the user's unsent text sits in the box for 5 min",
    "Claude Code tab: the user's text is gone, and the next typing is refused once",
    "Claude Code tab: a permission ask waits for 5 min",
    "Claude Code tab: a usage limit holds it for 5 min",
    "Claude Code tab: its turn still runs 4 min after Stop",
    "Claude Code tab: its turn ended after 5 min, the text typed and its turn ended",
    "Claude Code tab: refused for 60 s, then the user's own prompt opens a turn",
    "Claude Code tab: the text went in, no turn 10 s later, then Stop now",
    "Claude Code tab: the text went in and no turn opened for 60 s",
    "Codex tab: its wrap-up turn runs for 2 min",
    "Codex tab: Stop now 2 min into its wrap-up turn, before the key's receipt",
    "Engine: its text queued behind a turn that runs 5 min",
    "Engine: Stop now 1 s after that turn ended, before the key's receipt",
    "Claude Code tab: one claim lost, the next one typed",
    "Claude Code tab: one claim lost, typed and its turn ended",
    "Claude Code tab: Stop on an idle agent",
)


def test_the_head_against_the_base(world):
    head = run_cells(world)
    base = {outcome.cell: outcome for outcome in BASE.outcomes}
    assert [outcome.cell for outcome in head] == list(base)
    assert head == HEAD.outcomes, "the rule changed since the recorded head column: capture it again at the new commit"
    assert set(EXPLAINED) | set(MUST_STAY) == set(base)
    changed = {outcome.cell for outcome in head if outcome != base[outcome.cell]}
    assert changed == set(EXPLAINED)
    for outcome in head:
        if outcome.cell in EXPLAINED:
            expected, _ = EXPLAINED[outcome.cell]
            assert outcome == expected.model_copy(update={"cell": outcome.cell})
    assert not changed & set(MUST_STAY)
    # The base named nothing that kept a text, and never read "Wrap-up not finished" in these cells.
    assert not [outcome for outcome in BASE.outcomes if outcome.line == "stop_wrap_up_unfinished"]
    flagged = [outcome.cell for outcome in head if outcome.line == "stop_wrap_up_unfinished"]
    assert flagged == [cell for cell in base if cell in EXPLAINED and EXPLAINED[cell][0].line == "stop_wrap_up_unfinished"]
