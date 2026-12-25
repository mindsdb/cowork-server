"""The both-ways table for a Codex · MindsHub agent: each Code Project mode for every agent, and the report's rows.

The report's rows (Start work, Build and Review in each mode) come from real runs through the routes desktop calls
(both_ways_engine.py): at the head here, and at the base from the fixture below, which the same module captured in
an export of that commit. A row records whether the ask warned, the mode the task planned in and the mode it built
in, and whether the Inbox still gets asks from the agent after its plan go. The Claude Code and Codex cells live in
cowork's src/main/factory/permission-reading.test.ts. BOTH_WAYS_TABLE=<file> writes the rows for the report.
PERMISSION_BOTH_WAYS_OUT=<file> writes this commit's runs, for the export of a base, under the commit named by
PERMISSION_BOTH_WAYS_COMMIT, once each mode ran in this process (``-n 0``).
"""

import json
import os
from pathlib import Path

import pytest

from cowork.coding.contracts import PermissionMode
from cowork.factory.first_start import FactoryStartPick
from cowork.factory.go_records import engine_task_mode
from cowork.factory.permission_contracts import engine_permission
from cowork.factory.work_item_contracts import NO_CODE_AGENTS
from tests.factory import test_engine_launch
from tests.factory.both_ways_engine import REPORTED_AGENTS, EngineRun, EngineRuns, run_agents

api = test_engine_launch.api
body = test_engine_launch.body
local_engine = test_engine_launch.local_engine

# The base runs, captured once per mode in an export of the merge base.
FIXTURE = Path(__file__).parent / "fixtures" / "permission_both_ways_82f5afab1.json"
OUT_VAR = "PERMISSION_BOTH_WAYS_OUT"
COMMIT_VAR = "PERMISSION_BOTH_WAYS_COMMIT"
ROWS: list[dict[str, object]] = []
CAPTURED: list[EngineRun] = []

# (agent, the Project's mode, the mode it plans and builds in at the head). No agent warns at the head.
CELLS = [
    *[(agent, mode, PermissionMode.read_only) for agent in ("start_work", "answer", "pr_review")
      for mode in PermissionMode],
    *[(agent, mode, PermissionMode.read_only if mode == PermissionMode.read_only else PermissionMode.supervised)
      for agent in ("build", "debug", "review") for mode in PermissionMode],
]


def _go(agent: str, mode: PermissionMode) -> PermissionMode:
    """The mode the go of a click on the ask starts the task in."""
    pick = FactoryStartPick(
        harness="codex_engine", model=None, effort=None, ultracode=False,
        engine_permission_mode=engine_permission(flow_agent=agent, project_mode=mode).engine_mode,
    )
    return engine_task_mode(pick=pick.go_pick(flow_agent=agent, mode="manual"), project_mode=mode)


@pytest.fixture(scope="module", autouse=True)
def _write_table():
    yield
    if path := os.environ.get("BOTH_WAYS_TABLE"):
        with open(path, "w", encoding="utf-8") as table:
            json.dump(ROWS, table, indent=2)
    if CAPTURED:
        Path(os.environ[OUT_VAR]).write_text(
            EngineRuns(commit=os.environ[COMMIT_VAR], runs=CAPTURED).model_dump_json(indent=2) + "\n", encoding="utf-8")


@pytest.mark.parametrize(("agent", "mode", "task_mode"), CELLS, ids=lambda value: str(getattr(value, "value", value)))
def test_engine_cell(agent, mode, task_mode):
    """The ask carries the Project's own mode for an agent that writes code, which the click sends back."""
    shown = engine_permission(flow_agent=agent, project_mode=mode)
    assert (shown.engine_mode, shown.skips_asks) == (
        PermissionMode.read_only if agent in NO_CODE_AGENTS else mode, False,
    )
    assert _go(agent, mode) == task_mode


@pytest.mark.parametrize("mode", list(PermissionMode), ids=lambda mode: mode.value)
async def test_the_capture_records_this_commits_runs(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources, mode,
):
    if OUT_VAR not in os.environ:
        pytest.skip(f"{OUT_VAR} names no file")
    (factory_home.home / "projects" / "alpha").mkdir(parents=True, exist_ok=True)
    async with api as client:
        CAPTURED.extend(await run_agents(
            client=client, body=body, local_engine=local_engine, factory_home=factory_home, tmp_path=tmp_path,
            add_resources=add_work_item_project_resources, mode=mode,
        ))


@pytest.mark.parametrize("mode", list(PermissionMode), ids=lambda mode: mode.value)
async def test_the_reported_agents_both_ways(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources, mode,
):
    """Each agent warns exactly where the Inbox gets no asks from it after the go, which is nowhere, and it
    plans and builds as its cell says. At the base a writer ran in its Project's own mode, so its ask warned under
    Approve for me and Full access."""
    (factory_home.home / "projects" / "alpha").mkdir(parents=True, exist_ok=True)
    async with api as client:
        head = await run_agents(client=client, body=body, local_engine=local_engine, factory_home=factory_home,
                                tmp_path=tmp_path, add_resources=add_work_item_project_resources, mode=mode)
    assert [run.agent for run in head] == list(REPORTED_AGENTS)
    captured = EngineRuns.model_validate_json(FIXTURE.read_text(encoding="utf-8"))
    cells = {(agent, cell_mode): task_mode for agent, cell_mode, task_mode in CELLS}
    for run in head:
        base, = (row for row in captured.runs if (row.agent, row.project_mode) == (run.agent, mode))
        task_mode = cells[run.agent, mode]
        assert (run.warns, run.skips_asks, run.runs, run.builds) == (False, False, task_mode, task_mode)
        assert (base.runs, base.builds) == ((mode, mode) if run.agent not in NO_CODE_AGENTS else (task_mode, task_mode))
        assert base.warns is base.skips_asks
        ROWS.append({
            "harness": "Codex · MindsHub", "agent": run.agent, "setting": mode.value,
            "base_warns": base.warns, "head_warns": run.warns,
            "base_skips_asks": base.skips_asks, "head_skips_asks": run.skips_asks,
            "base_runs": base.runs.value, "head_runs": run.runs.value,
            "base_builds": base.builds.value, "head_builds": run.builds.value,
        })
