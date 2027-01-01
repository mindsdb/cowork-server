"""Both ways for the Sign off line: every sign-off a flow agent reaches, on each harness, with the draft PR tool offered
or not, answered through the routes desktop calls (both_ways_sign_off.py). The base outcomes come from the fixture
below, which the same module captured in an export of 4ce9ed78f, the factory-m0 commit this branch merged in last.
No Sign off sends a line there.

The bar, cell by cell against the base:

- The line reaches exactly Review, PR review, and Build and Debug once the draft PR tool is offered to them, on a
  harness Cowork has a sender for (Claude Code, a Codex tab, a Codex engine agent), only on Sign off and only once.
  A hosted tab gets it as one accepted ``sign_off_delivery`` create, and a Codex engine agent as one Code turn, queued
  behind a running one. A stopped Codex engine agent gets none.
- Every cell's answers and the asks open after them are the base's.
- No cell that sent no line at the base sends one outside that set.

To capture the base again, export 4ce9ed78f with `git archive`, copy both_ways_sign_off.py and draft_pr_tool.py into
its tests/factory, and run both_ways_sign_off.py there as a test file with SIGN_OFF_BOTH_WAYS_CAPTURE naming this
fixture's path and SIGN_OFF_BOTH_WAYS_COMMIT the full commit.
"""

from pathlib import Path
from typing import get_args

import pytest

from cowork.factory.ask_records import Harness
from cowork.factory.work_item_contracts import WorkKind
from tests.factory.both_ways_sign_off import (
    ALL_CELLS,
    CELL_GROUPS,
    SignOffCell,
    SignOffOutcome,
    SignOffOutcomes,
    api,  # noqa: F401 - the answer and send record routes' client, a fixture
    run_sign_off_cells,
)

BASE_COMMIT = "4ce9ed78f41e923061241559b04bb97873ed938b"
BASE = SignOffOutcomes.model_validate_json(
    (Path(__file__).parent / "fixtures" / "sign_off_both_ways_4ce9ed78f.json").read_text(encoding="utf-8"),
)
#: The harnesses Cowork has a sender of the line for: desktop main's send queue, and the sidecar for the engine.
SENDERS = ("claude_code", "codex_tab", "codex_engine")


def _goes_on(cell: SignOffCell) -> bool:
    """Whether the cell's first answer signs off an agent whose own work goes on after its sign-off, on a harness
    with a sender."""
    goes_on = cell.flow_agent in ("review", "pr_review") or (cell.draft_pr and cell.flow_agent in ("build", "debug"))
    return goes_on and cell.decisions[0] == "sign_off" and cell.harness in SENDERS


def gets_the_line(cell: SignOffCell) -> bool:
    """Whether the bar sends the cell's agent the line: a stopped Codex engine agent's line is claimed unsent."""
    return _goes_on(cell) and not (cell.harness == "codex_engine" and cell.agent == "stopped")


def _bar_misses(head: SignOffOutcome, base: SignOffOutcome) -> list[str]:
    """Each way ``head`` misses the bar beside ``base``, the same cell's outcome at the base."""
    cell = head.cell
    misses = []
    expected_lines = 1 if gets_the_line(cell) else 0
    if head.lines != expected_lines:
        misses.append(f"(a) {head.lines} lines, {expected_lines} expected")
    first, *later = head.answers
    if first.continue_line != _goes_on(cell) or any(answer.continue_line for answer in later):
        misses.append(f"(a) receipts say continue_line {[answer.continue_line for answer in head.answers]}")
    if head.engine_send_scheduled != (_goes_on(cell) and cell.harness == "codex_engine"):
        misses.append(f"(a) the engine send scheduled: {head.engine_send_scheduled}")
    if gets_the_line(cell) and cell.harness == "codex_engine":
        took = "queued" if cell.agent == "turn_running" else "started"
        if head.engine_lines != [took]:
            misses.append(f"(a) Code took {head.engine_lines}, [{took!r}] expected")
    if [answer.status for answer in head.answers] != [answer.status for answer in base.answers]:
        misses.append(f"(b) answer statuses {[a.status for a in head.answers]} at the base "
                      f"{[a.status for a in base.answers]}")
    if head.open_asks != base.open_asks:
        misses.append(f"(b) open asks {head.open_asks} at the base {base.open_asks}")
    if base.lines == 0 and head.lines > 0 and not gets_the_line(cell):
        misses.append("(c) a new line the bar doesn't allow")
    return misses


def _base(cells: list[SignOffCell]) -> list[SignOffOutcome]:
    by_cell = {outcome.cell: outcome for outcome in BASE.outcomes}
    return [by_cell[cell] for cell in cells]


def test_the_fixture_holds_every_cell_at_the_base():
    assert BASE.commit == BASE_COMMIT
    assert [outcome.cell for outcome in BASE.outcomes] == ALL_CELLS
    # The base sends no line, and its receipts never carry continue_line.
    assert all(outcome.lines == 0 and not outcome.engine_send_scheduled for outcome in BASE.outcomes)
    assert not any(answer.continue_line for outcome in BASE.outcomes for answer in outcome.answers)


def test_the_cells_cover_every_agent_that_signs_off_on_every_harness():
    assert {cell.work_kind for cell in ALL_CELLS} == set(get_args(WorkKind))
    assert {cell.flow_agent for cell in ALL_CELLS} == {"start_work", "build", "debug", "review", "pr_review"}
    assert {cell.harness for cell in ALL_CELLS} == set(get_args(Harness))
    assert {cell.agent for cell in ALL_CELLS} == {"idle", "turn_running", "stopped"}
    assert {cell.decisions for cell in ALL_CELLS} == {
        ("sign_off",), ("send_back",), ("sign_off", "sign_off"), ("send_back", "sign_off"),
    }


@pytest.mark.parametrize("group", CELL_GROUPS)
async def test_the_line_reaches_only_the_agents_whose_work_goes_on_and_every_offer_stays_the_bases(
    api, factory_home, factory_work_item_project, monkeypatch, group,
):
    cells = CELL_GROUPS[group]
    async with api as client:
        head = await run_sign_off_cells(client=client, db_uri=factory_home.db_uri,
                                        project_id=factory_work_item_project, cells=cells, monkeypatch=monkeypatch)
    misses = {
        cell_outcome.cell: missed for cell_outcome, base in zip(head, _base(cells), strict=True)
        if (missed := _bar_misses(cell_outcome, base))
    }
    assert misses == {}
