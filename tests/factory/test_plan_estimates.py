"""A writer records estimates through MCP and the plan keeps its own display wording."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

from cowork import capability_tokens
from cowork.factory import events, measurement_rollup_tables as tables
from cowork.factory.claude_permission_asks import ClaudePermissions
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.lifecycle_contracts import Confirmation
from cowork.factory.measurement_contracts import RequestRecord
from cowork.factory.measurement_rollups import add_request, get_run_rollup, get_work_item_rollup, recover_unassigned_runs
from cowork.factory.models import FactorySessionRecordRow
from cowork.factory.records import launch_pick
from cowork.factory.records_delete import delete_agent_records, delete_all_records
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_item_cost import build_cost_line
from cowork.factory.work_item_lifecycle import transition
from cowork.factory.work_items import create_work_item, join_work_item, start_work_item
from cowork.factory.write_path import dispose_engines_for, read_transaction, write_transaction
from tests.factory import test_factory_mcp as mcp
from tests.factory.claude_hook_driver import LaunchedAgent, hook_asks
from tests.factory.test_handoffs import asks
from tests.factory.test_measurement_write_cost import _trace_writer
from tests.factory.test_work_item_cost import store
from tests.factory.test_work_item_took import move, working_item

caller = mcp.caller

FIRST = {"low_hours": 2, "high_hours": 4, "basis": "build_after_go", "text": "2 to 4 h of build after the go"}
SECOND = {"low_hours": 3, "high_hours": 6, "basis": "remaining", "text": "3 to 6 h remaining"}


def writer(caller, project, *, role="build", harness="codex_engine", after_launch=False, work_item_id=None):
    original, _, client = caller
    if work_item_id is None:
        work_item_id = create_work_item(
            db_uri=original.db_uri, owner_user_id=original.user_id, project_id=project,
            item=WorkItemCreate(title="Estimate the plan", work_kind="debug" if role == "debug" else "docs"),
        ).id
    session_id = f"{role}-{work_item_id}"
    scope = replace(original, project_id=project, work_item_id=work_item_id, flow_agent=role, harness=harness,
                    launch_mode="own_login" if harness == "claude_code" else None)
    if not after_launch:
        start_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=work_item_id,
                        session_id=session_id, flow_step=role, launch_id=session_id, start_line="Write the plan")
    pick = events.HarnessPick(harness=harness, launch_mode=scope.launch_mode, mode="manual", model="first-model", effort="high")
    launching = events.SessionLaunching(
        user_id=scope.user_id, project_id=project, session_id=session_id, work_item_id=work_item_id,
        harness=harness, source="launcher", data=events.SessionLaunchingData(
            name=session_id, flow_agent=role, mode="manual", model=pick.model, effort=pick.effort, launch_mode=pick.launch_mode,
            started_by="user", launch=launch_pick(launched=pick), harness_version="2.1.337",
        ),
    )
    scope = replace(scope, launch_seq=append_event(db_uri=scope.db_uri, event=launching).row.seq)
    if after_launch:
        join_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=work_item_id, session_id=session_id)
    token = capability_tokens.mint(purpose="mcp", session_id=session_id, scope=scope)
    return scope, session_id, token, client


async def test_codex_plan_revised_estimate_keeps_first_numeric_measurement(caller, factory_work_item_project):
    scope, session_id, token, client = writer(caller, factory_work_item_project)
    plan = {"agent_step": "plan", "summary": "Change the parser."}
    assert await mcp.library_call(client, token, "estimate_set", **FIRST) == {"stored": True}
    first = await mcp.library_call(client, token, "step_done", **plan)
    append_event(db_uri=scope.db_uri, event=events.ModelChanged(
        user_id=scope.user_id, project_id=scope.project_id, work_item_id=scope.work_item_id, session_id=session_id,
        source="window", harness=scope.harness, data={"from_model": "first-model", "to_model": "new-model", "by": "window"},
    ))
    append_event(db_uri=scope.db_uri, event=events.EffortChanged(
        user_id=scope.user_id, project_id=scope.project_id, work_item_id=scope.work_item_id, session_id=session_id,
        source="window", harness=scope.harness, data={"from_effort": "high", "to_effort": "medium"},
    ))
    assert await mcp.library_call(client, token, "estimate_set", **SECOND) == {"stored": True}
    dispose_engines_for(db_uri=scope.db_uri)
    revised = await mcp.library_call(client, token, "step_done", **plan)
    assert first["gate_ask_id"] != revised["gate_ask_id"]
    assert await mcp.library_call(client, token, "step_done", **plan) == revised
    old, new = asks(scope)
    assert (old.state, old.estimate_text, old.plan) == ("withdrawn", FIRST["text"], plan["summary"])
    assert (new.state, new.estimate_text, new.plan) == ("open", SECOND["text"], plan["summary"])
    with read_transaction(db_uri=scope.db_uri) as db:
        run = get_run_rollup(session=db, session_id=session_id)
        item = get_work_item_rollup(session=db, work_item_id=scope.work_item_id)
        assert [(e.low_hours, e.high_hours, e.basis, e.by, e.model, e.effort) for e in run.estimates] == [
            (2, 4, "build_after_go", "agent", "first-model", "high"),
            (3, 6, "remaining", "agent", "new-model", "medium"),
        ]
        assert item.first_estimate == run.estimates[0]
        assert all(text not in run.model_dump_json() and text not in item.model_dump_json()
                   for text in (FIRST["text"], SECOND["text"]))


async def test_debug_started_by_hand_can_estimate_after_join(caller, factory_work_item_project):
    scope, build, token, client = writer(caller, factory_work_item_project)
    assert await mcp.library_call(client, token, "estimate_set", **FIRST) == {"stored": True}
    _, debug, token, _ = writer(caller, factory_work_item_project, role="debug", after_launch=True,
                                work_item_id=scope.work_item_id)
    with write_transaction(db_uri=scope.db_uri) as db:
        for agent in (build, debug):
            add_request(session=db, request=RequestRecord(
                session_id=agent, request_id="initial", turn_index=0, model="first-model", source="engine",
                began_at=datetime.now(UTC), working_seconds=9, usd_list=3, price_source="mindshub_catalog",
            ))
        assert get_work_item_rollup(session=db, work_item_id=scope.work_item_id).slices[0].requests == 1
        engine = db.get_bind()
    with _trace_writer(engine) as statements:
        assert await mcp.library_call(client, token, "estimate_set", **SECOND) == {"stored": True}
    assert statements and all("DELETE FROM factory_measurement_slices" not in sql for sql, _ in statements)
    assert await mcp.library_call(client, token, "estimate_set", **SECOND) == {"stored": True}
    with read_transaction(db_uri=scope.db_uri) as db:
        item = get_work_item_rollup(session=db, work_item_id=scope.work_item_id)
        assert set(item.session_ids) == {build, debug}
        assert (item.working_hours, item.usd_priced, item.slices[0].requests) == (18 / 3600, 6, 2)
        assert item.first_estimate == get_run_rollup(session=db, session_id=build).estimates[0]
        assert get_run_rollup(session=db, session_id=debug).estimates[0].high_hours == 6


def test_startup_attaches_runs_before_rebuilding_one_closed_cost_line(store, monkeypatch):
    item = working_item(store)
    store.agent("joined", item, "build")
    store.request("joined", "opus", 1)
    closed = move(store, item, "done")
    for name in ("first", "second"):
        store.agent(name, None, "debug")
        store.request(name, "opus", 1)
    with write_transaction(db_uri=store.db_uri) as db:
        # Older stores have only the item-level Close measurement.
        db.execute(tables.runs.update().filter_by(session_id="joined").values(work_item_close_seconds=None))
        for name in ("first", "second"):
            record = db.get(FactorySessionRecordRow, name)
            record.work_item_id = item
            record.verified_launch_item = True

    build = Mock(wraps=build_cost_line)
    monkeypatch.setattr("cowork.factory.work_item_cost.build_cost_line", build)
    recover_unassigned_runs(db_uri=store.db_uri)
    recover_unassigned_runs(db_uri=store.db_uri)
    build.assert_called_once()
    line = store.saved(item)
    assert (line["sessions"], line["working_hours"], line["took_hours"]) == (3, 3 / 3600, closed.took_hours)
    assert closed.took_hours == 1 / 3600


async def test_estimate_revision_appends_one_row_regardless_of_run_history(caller, factory_work_item_project):
    scope, name, token, client = writer(caller, factory_work_item_project)
    assert await mcp.library_call(client, token, "estimate_set", **FIRST) == {"stored": True}
    with write_transaction(db_uri=scope.db_uri) as db:
        engine = db.get_bind()
        first = get_run_rollup(session=db, session_id=name).estimates[0]
        db.execute(tables.estimates.insert(), [{"session_id": name, "value": first.model_dump(mode="json")} for _ in range(512)])

    with _trace_writer(engine) as statements:
        assert await mcp.library_call(client, token, "estimate_set", **SECOND) == {"stored": True}
    touches = [sql for sql, _ in statements if tables.estimates.name in sql]
    assert len(touches) == 1 and touches[0].startswith("INSERT INTO factory_plan_estimates"), touches
    with read_transaction(db_uri=scope.db_uri) as db:
        history = get_run_rollup(session=db, session_id=name).estimates
        assert len(history) == 514 and history[0] == first and history[-1].high_hours == SECOND["high_hours"]


async def test_first_bound_replays_with_close_and_reopen(caller, factory_work_item_project):
    scope, agent, token, client = writer(caller, factory_work_item_project)

    def snapshot():
        return read_factory_state(db_uri=scope.db_uri, owner_user_id=scope.user_id)

    original = snapshot()
    field = "first_estimate_high_hours"

    def check_replay(expected):
        high = original.work_items[0].first_estimate_high_hours
        for event in events_after(db_uri=scope.db_uri, after=original.as_of_seq):
            if event.kind == "work_item.changed" and event.work_item_id == scope.work_item_id and field in event.data:
                change = event.data[field]
                assert high == change["old"]
                high = change["new"]
        assert high == snapshot().work_items[0].first_estimate_high_hours == expected

    for args in (FIRST, SECOND):
        assert await mcp.library_call(client, token, "estimate_set", **args) == {"stored": True}
        check_replay(None)
    mcp.end(scope, agent)
    for action, expected in (("done", FIRST["high_hours"]), ("reopen", None)):
        transition(db_uri=scope.db_uri, owner=scope.user_id, ids=[scope.work_item_id], action=action, choice=Confirmation())
        check_replay(expected)


async def test_estimate_refusals_store_nothing(caller, factory_work_item_project):
    scope, name, token, client = writer(caller, factory_work_item_project)
    for role in ("start_work", "review", "pr_review"):
        other = mcp.agent_token(scope, f"{role}-other", flow_agent=role)
        assert await mcp.library_call(client, other, "estimate_set", **FIRST) == "wrong_agent"
    for role in ("build", "coordinator"):
        unbound = mcp.agent_token(scope, f"{role}-unbound", flow_agent=role, work_item_id=None)
        assert await mcp.library_call(client, unbound, "estimate_set", **FIRST) == "not_your_work_item"
    for bad in ({"low_hours": -1}, {"low_hours": 5}, {"text": "  "}, {"basis": "elapsed"}, {"high_hours": "4"}):
        assert await mcp.library_call(client, token, "estimate_set", **(FIRST | bad)) == "invalid_argument"
    with read_transaction(db_uri=scope.db_uri) as db:
        assert get_work_item_rollup(session=db, work_item_id=scope.work_item_id).first_estimate is None
        assert get_run_rollup(session=db, session_id=name).estimates == []


async def test_running_writer_can_record_a_first_estimate_only_after_reopen(caller, factory_work_item_project):
    scope, name, token, client = writer(caller, factory_work_item_project)

    def move(action, **choice):
        return transition(db_uri=scope.db_uri, owner=scope.user_id, ids=[scope.work_item_id], action=action,
                          choice=Confirmation(**choice))

    close = move("done")
    assert [agent.session_id for agent in close.running_agents] == [name]
    confirmed = move("done", confirm=True, confirmation_token=close.confirmation_token, operation_id="close")
    assert confirmed.closed
    assert await mcp.library_call(client, token, "estimate_set", **FIRST) == "not_open"
    replayed, = move("done", operation_id="close", replay_only=True).results
    snapshot, = read_factory_state(db_uri=scope.db_uri, owner_user_id=scope.user_id).work_items
    assert replayed.first_estimate_high_hours is snapshot.first_estimate_high_hours is None
    with read_transaction(db_uri=scope.db_uri) as db:
        assert get_run_rollup(session=db, session_id=name).estimates == []
        item = get_work_item_rollup(session=db, work_item_id=scope.work_item_id)
        line = build_cost_line(session=db, work_item_id=scope.work_item_id)
        assert item.first_estimate is item.estimate_ratio is line.first_estimate is line.estimate_ratio is None

    reopened, = move("reopen").results
    assert reopened.state == "in_progress"
    assert await mcp.library_call(client, token, "estimate_set", **FIRST) == {"stored": True}
    with read_transaction(db_uri=scope.db_uri) as db:
        estimate, = get_run_rollup(session=db, session_id=name).estimates
        assert get_work_item_rollup(session=db, work_item_id=scope.work_item_id).first_estimate == estimate


async def test_deletion_clears_future_plan_wording_and_preserves_historical_asks(caller, factory_work_item_project):
    scope, name, token, client = writer(caller, factory_work_item_project)
    other, debug, other_token, _ = writer(caller, factory_work_item_project, role="debug", after_launch=True,
                                         work_item_id=scope.work_item_id)
    plan = {"agent_step": "plan", "summary": "Change the parser."}
    assert await mcp.library_call(client, token, "estimate_set", **FIRST) == {"stored": True}
    assert await mcp.library_call(client, other_token, "estimate_set", **SECOND) == {"stored": True}
    mcp.end(other, debug)
    delete_agent_records(db_uri=scope.db_uri, user_id=scope.user_id, session_id=debug)
    original = await mcp.library_call(client, token, "step_done", **plan)
    original_ask, = asks(scope)
    assert original_ask.estimate_text == FIRST["text"]
    delete_all_records(db_uri=scope.db_uri, user_id=scope.user_id)
    with read_transaction(db_uri=scope.db_uri) as db:
        assert get_run_rollup(session=db, session_id=name).estimates == []

    # The estimate is the reseeded session's only new record before the next deletion.
    assert await mcp.library_call(client, token, "estimate_set", **SECOND) == {"stored": True}
    delete_all_records(db_uri=scope.db_uri, user_id=scope.user_id)
    with read_transaction(db_uri=scope.db_uri) as db:
        assert get_run_rollup(session=db, session_id=name).estimates == []
        assert get_work_item_rollup(session=db, work_item_id=scope.work_item_id).first_estimate is None
    revised = await mcp.library_call(client, token, "step_done", **plan)
    assert original["gate_ask_id"] != revised["gate_ask_id"]
    old, new = asks(scope)
    assert (old.estimate_text, new.estimate_text) == (FIRST["text"], None)


async def test_claude_plan_carries_estimate_in_snapshot_and_opening(caller, factory_work_item_project):
    scope, name, token, client = writer(caller, factory_work_item_project, harness="claude_code")
    assert await mcp.library_call(client, token, "estimate_set", **FIRST) == {"stored": True}
    assert await mcp.library_call(client, token, "estimate_set", **SECOND) == {"stored": True}
    at = datetime.now(UTC)
    agent = LaunchedAgent(
        scope.db_uri, name, name, scope.flow_agent, scope.work_item_id, at, scope.launch_seq,
        capability_tokens.CapabilityRecord(purpose="hooks", session_id=name, scope=scope), ClaudePermissions(scope.db_uri),
    )
    hook = {"session_id": "ca1a6085-97bc-42b5-b635-4dbaf218c0bf", "cwd": "/test/project"}
    agent.send(received_at=at, fields={**hook, "hook_event_name": "SessionStart", "source": "startup"})
    agent.send(received_at=at + timedelta(seconds=1), fields={
        **hook, "hook_event_name": "UserPromptSubmit", "prompt": "Plan the work", "prompt_id": "p1",
    })
    agent.send(received_at=at + timedelta(seconds=2), fields={
        **hook, "hook_event_name": "PermissionRequest", "tool_name": "ExitPlanMode", "prompt_id": "p1",
        "tool_input": {"plan": "Implement the parser."},
    })
    card, = hook_asks(db_uri=scope.db_uri, session_id=name)
    assert (card.plan, card.estimate_text, card.answerable_in) == ("Implement the parser.", SECOND["text"], ["inbox", "tab"])
    opened, = [event.data for event in events_after(db_uri=scope.db_uri, after=0) if event.kind == "ask.opened"]
    assert opened["estimate_text"] == SECOND["text"]
