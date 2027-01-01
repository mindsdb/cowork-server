"""Both ways for the restart of a running Claude Code agent for its saved picks: what 5186632e3 did for each
agent, beside what the head does (both_ways_picks_restart.py).

The base column comes from the same module, run in an export of 5186632e3, the factory-m0 commit the branch
started from. There no agent restarted for a pick, so each pick waited for the user's own Resume. The bar:

- Must restart: an idle agent whose saved pick differs from what it runs on, whatever part of the pick differs.
- Must wait: an agent with anything the restart would cut, and one with nothing new to restart for. One that restarts
  loses work, so none may change.

What only desktop main sees, such as unsent text in the Terminal, is in cowork's picks-restart.test.ts."""

from pathlib import Path

import pytest

from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from tests.factory.both_ways_picks_restart import CELLS, CellOutcomes, outcome
from tests.factory.test_launch_go import OWNER, store  # noqa: F401

FIXTURES = Path(__file__).parent / "fixtures"


def _column(commit: str) -> dict[str, str]:
    found = CellOutcomes.model_validate_json(
        (FIXTURES / f"picks_restart_both_ways_{commit}.json").read_text(encoding="utf-8"))
    assert found.commit.startswith(commit)
    return {one.cell: one.outcome for one in found.outcomes}


BASE = _column("5186632e3")
#: Captured at the commit that last changed the rule. A later change to the rule captures a new one beside it.
HEAD = _column("6480c0e9b")


@pytest.mark.parametrize("cell", CELLS)
async def test_each_agent_does_what_the_head_column_says(store, monkeypatch, cell):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    assert (await outcome(store, cell)).outcome == HEAD[cell] == CELLS[cell].want


def test_only_the_must_restart_agents_changed():
    assert set(BASE) == set(HEAD) == set(CELLS)
    changed = {cell for cell in CELLS if BASE[cell] != HEAD[cell]}
    assert changed == {cell for cell, (want, _) in CELLS.items() if want == "restarts"}
