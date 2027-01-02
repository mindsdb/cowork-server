"""Both ways for a stopped coordinator's process: what each Stop did at 989f2786c, beside what the head does, cell by
cell (both_ways_process_end.py).

The base column comes from ``FIXTURE``, which the same module captured in an export of 989f2786c, the factory-m0
commit the branch starts from. There every stop reads Stopped at once and no process ends. The bar:

- Must change: each stop of a Claude Code coordinator whose process may run hands that process to desktop main, reads
  ``stopping_now`` until desktop main is done, and then reads what the base read. One that a Pause stopped after its
  note keeps reading ``stopping_wrap_up`` until then.
- Must stay: a coordinator that has no Stop, that the user prompted again or whose process quit with the app, a Codex
  coordinator, and every other agent.
- A Pause while the coordinator's turn runs ends no process either. Its row reads ``stopping_turn`` where the base read
  ``stopping_wrap_up``, because a Pause stops the turn before it asks for the note (wrap_up_interrupt.py).
"""

from pathlib import Path

from tests.factory.both_ways_process_end import (  # noqa: F401 - the fixtures
    CellOutcomes,
    Shown,
    desktop,
    run_cells,
    world,
)

BASE_COMMIT = "989f2786c"
FIXTURE = Path(__file__).parent / "fixtures" / f"process_end_both_ways_{BASE_COMMIT}.json"
BASE = CellOutcomes.model_validate_json(FIXTURE.read_text(encoding="utf-8"))
WROTE_ITS_NOTE = "Coordinator: Pause in a turn, its note written"
STOPS_ITS_TURN = "Coordinator: Pause while its turn still runs"
MUST_CHANGE = {
    "Coordinator: Stop while idle",
    "Coordinator: Pause all while idle",
    "Coordinator: Stop while background work runs",
    WROTE_ITS_NOTE,
    "Coordinator: Stop in a turn",
    "Coordinator: Stop before its process is reported",
}


def test_the_head_against_the_base(world):
    assert BASE.commit.startswith(BASE_COMMIT)
    assert not [outcome.cell for outcome in BASE.outcomes if outcome.process_ends]
    head = run_cells(world)
    assert [outcome.cell for outcome in head] == [outcome.cell for outcome in BASE.outcomes]
    changed = {after.cell for before, after in zip(BASE.outcomes, head, strict=True) if after != before}
    assert changed == MUST_CHANGE | {STOPS_ITS_TURN}
    for before, after in zip(BASE.outcomes, head, strict=True):
        if after.cell == STOPS_ITS_TURN:
            stops = Shown(state="stopping", line="stopping_turn", action="stop_now")
            assert after == before.model_copy(update={"stopped": stops, "settled": stops})
            continue
        assert after.settled == before.settled
        if after.cell in MUST_CHANGE:
            assert after.process_ends
            assert after.stopped == (
                Shown(state="stopping", line="stopping_wrap_up", action="stop_now") if after.cell == WROTE_ITS_NOTE
                else Shown(state="stopping", line="stopping_now", action=None)
            )
