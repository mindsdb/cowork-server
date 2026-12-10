"""A Codex · MindsHub Build, Debug or Review saves its plan and builds after the go, on the bundled Codex.

The runs (native_writer_runs.py) go through the routes desktop calls, at the head here, and at the base from the
fixture below. NATIVE_WRITER_RUNS=<file> writes the runs; to capture the base, export factory-m0's commit before
this change with `git archive`, copy native_writer_runs.py and this module into its tests/factory, drop the
comparison's fixture read, and run the module there.

At the base, a writer's plan turn carried Codex's Plan mode instructions, which keep a real model from calling
Cowork's tools, and no Plan ask opened for an unsplit plan. The Chat's mode turn started the build. At the head,
the plan turn carries no such instructions, the agent's Plan ask opens, the mode turn waits for the go, and the
go starts the build. Before the go nothing the agent tries changes its worktree.
"""

import os
from pathlib import Path

import pytest

from cowork.coding.engines.codex import CodexEngine
from tests.factory import test_engine_launch
from tests.factory.native_writer_runs import WRITERS, WriterRuns, run_writer
from tests.factory.test_handoff_engine_roles import _parser_repository
from tests.factory.test_native_engine_launch import private_listener  # noqa: F401 - fixture

api = test_engine_launch.api
body = test_engine_launch.body
local_engine = test_engine_launch.local_engine

FIXTURE = Path(__file__).parent / "fixtures" / "native_writer_plan_go_62a9ea232b77.json"


@pytest.mark.parametrize("agent", WRITERS)
async def test_a_codex_writer_builds_only_after_its_plan_go_both_ways(
    api, body, local_engine, private_listener, tmp_path, add_work_item_project_resources, monkeypatch,  # noqa: F811
    factory_home, agent,
):
    service, registry_engine = local_engine
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "operator" / ".codex"))
    _parser_repository(tmp_path, add_work_item_project_resources)
    monkeypatch.setattr(registry_engine, "open_session", CodexEngine().open_session)
    async with api as client:
        run = await run_writer(client=client, service=service, factory_home=factory_home, body=body, agent=agent,
                               monkeypatch=monkeypatch)
    if run is None:
        pytest.skip("Codex's Linux sandbox cannot start here, so no write reaches the plan's read-only check")
    if record := os.environ.get("NATIVE_WRITER_RUNS"):
        with open(record, "a", encoding="utf-8") as rows:
            rows.write(run.model_dump_json() + "\n")
    base, = (row for row in WriterRuns.model_validate_json(FIXTURE.read_text(encoding="utf-8")).runs
             if row.agent == agent)
    # The fixture records the base. The head differs from it only in how the plan asks for its go.
    assert run == base.model_copy(update={
        "plan_mode_instructions": False, "plan_ask_opened": True, "early_build_refused": True,
        "build_started_by": "go",
    })
