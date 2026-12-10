"""The both-ways table for a Codex · MindsHub agent: each Code Project mode for every agent, and the report's rows.

The report's rows (Start work, Build and Review in each mode) come from real runs through the routes desktop calls
(both_ways_engine.py): at the head here, and at the base from the fixture below, which the same module captured in
an export of that commit. A row records whether the ask warned, the mode the task ran in, and whether the Inbox
still gets asks from the agent after its plan go. The Claude Code and Codex cells live in cowork's
src/main/factory/permission-reading.test.ts. BOTH_WAYS_TABLE=<file> writes the rows for the report.
"""

import json
import os
from pathlib import Path

import pytest

from cowork.coding.contracts import PermissionMode
from cowork.factory.go_records import GoPick, engine_task_mode
from cowork.factory.permission_contracts import engine_permission
from cowork.factory.work_item_contracts import NO_CODE_AGENTS
from tests.factory import test_engine_launch
from tests.factory.both_ways_engine import REPORTED_AGENTS, EngineRuns, run_agents

api = test_engine_launch.api
body = test_engine_launch.body
local_engine = test_engine_launch.local_engine

# The base runs, captured once per mode at factory-m0's commit before this change by an earlier revision of
# both_ways_engine.py. The current module imports helpers that commit lacks, so it can't run there.
BASE = EngineRuns.model_validate_json(
    (Path(__file__).parent / "fixtures" / "permission_both_ways_ad00701ffe97.json").read_text(encoding="utf-8"),
)
ROWS: list[dict[str, object]] = []

# (agent, the Project's mode, warns at the head, the task's mode at the head)
CELLS = [
    *[(agent, mode, False, PermissionMode.read_only) for agent in ("start_work", "answer", "pr_review")
      for mode in PermissionMode],
    *[(agent, mode, mode in {PermissionMode.workspace, PermissionMode.full_access}, mode)
      for agent in ("build", "debug", "review") for mode in PermissionMode],
]


def _go(agent: str, mode: PermissionMode, *, ask_first: bool) -> PermissionMode:
    return engine_task_mode(pick=GoPick(
        flow_agent=agent, harness="codex_engine", mode="manual", ask_first=ask_first,
        engine_permission_mode=engine_permission(flow_agent=agent, project_mode=mode).engine_mode,
    ))


@pytest.fixture(scope="module", autouse=True)
def _write_table():
    yield
    if path := os.environ.get("BOTH_WAYS_TABLE"):
        with open(path, "w", encoding="utf-8") as table:
            json.dump(ROWS, table, indent=2)


@pytest.mark.parametrize(("agent", "mode", "warns", "task_mode"), CELLS, ids=lambda value: str(getattr(value, "value", value)))
def test_engine_cell(agent, mode, warns, task_mode):
    assert engine_permission(flow_agent=agent, project_mode=mode).skips_asks is warns
    assert _go(agent, mode, ask_first=False) == task_mode
    # Ask in the Inbox runs an agent that writes code on Ask for approval, and never looser than its Project, so
    # an agent that writes no code and a Read only Project stay read only.
    read_only = agent in NO_CODE_AGENTS or mode == PermissionMode.read_only
    assert _go(agent, mode, ask_first=True) == (PermissionMode.read_only if read_only else PermissionMode.supervised)


@pytest.mark.parametrize("mode", list(PermissionMode), ids=lambda mode: mode.value)
async def test_the_reported_agents_both_ways(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources, mode,
):
    """Each agent warns exactly where the Inbox gets no asks from it after the go, and runs as its cell says."""
    (factory_home.home / "projects" / "alpha").mkdir(parents=True, exist_ok=True)
    async with api as client:
        head = await run_agents(client=client, body=body, local_engine=local_engine, factory_home=factory_home,
                                tmp_path=tmp_path, add_resources=add_work_item_project_resources, mode=mode)
    assert [run.agent for run in head] == list(REPORTED_AGENTS)
    cells = {(agent, cell_mode): (warns, task_mode) for agent, cell_mode, warns, task_mode in CELLS}
    for run in head:
        base, = (row for row in BASE.runs if (row.agent, row.project_mode) == (run.agent, mode))
        warns, task_mode = cells[run.agent, mode]
        assert (run.warns, run.runs) == (warns, task_mode)
        assert run.warns is run.skips_asks
        ROWS.append({
            "harness": "Codex · MindsHub", "agent": run.agent, "setting": mode.value,
            "base_warns": base.warns, "head_warns": run.warns,
            "base_skips_asks": base.skips_asks, "head_skips_asks": run.skips_asks,
            "base_runs": base.runs.value, "head_runs": run.runs.value,
            "ask_in_inbox_runs": _go(run.agent, mode, ask_first=True).value if run.warns else None,
        })
