"""A Review handoff records the agent's counts even when no further measurement arrives."""

import json
from dataclasses import replace

import pytest

from cowork import capability_tokens
from cowork.factory import anton_bridge, events
from cowork.factory.event_stream import append_event
from cowork.factory.measurement_rollups import get_work_item_rollup, sync_session_findings
from cowork.factory.models import FactorySessionRecordRow
from cowork.factory.records import launch_pick, read_session_record
from cowork.factory.session_end import end_session
from cowork.factory.session_launches import active_launch_in_transaction
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_items import create_work_item, start_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory import test_factory_mcp as mcp, test_start_box
from tests.factory.test_final_handoff import sign_off
from tests.factory.test_handoff_answers import _answer
from tests.factory.test_next_agent_http import ENGINE_PICK, _card, _engine_go, _next

caller = mcp.caller
api = test_start_box.api
COUNTS = {"raised": 4, "confirmed": 3, "refuted": 1}
ZERO = {"raised": 0, "confirmed": 0, "refuted": 0}


def start_agent(*, caller, project, role, session_id, harness=None):
    original, _, _ = caller
    if harness is not None:
        original = replace(original, harness=harness)
    kind = {"review": "debug", "pr_review": "pr_review", "build": "feature"}[role]
    work_item = create_work_item(db_uri=original.db_uri, owner_user_id=original.user_id, project_id=project,
                                 item=WorkItemCreate(title="Check the work", work_kind=kind))
    start_work_item(db_uri=original.db_uri, owner_user_id=original.user_id, work_item_id=work_item.id,
                    session_id=session_id, flow_step=role, launch_id=session_id, start_line="Check the work")
    pick = events.HarnessPick(harness=original.harness, mode="manual")
    launch = append_event(db_uri=original.db_uri, event=events.SessionLaunching(
        user_id=original.user_id, project_id=project, session_id=session_id, work_item_id=work_item.id,
        harness=original.harness, source="launcher", data=events.SessionLaunchingData(
            name=session_id, mode="manual", flow_agent=role, launch=launch_pick(launched=pick), started_by="user",
        ),
    ))
    scope = replace(original, project_id=project, work_item_id=work_item.id, flow_agent=role, launch_seq=launch.row.seq)
    token = capability_tokens.mint(purpose="mcp", session_id=session_id, scope=scope)
    return work_item, token


def anton_step_done(db_uri, session_id):
    chat = anton_bridge.agent_scope(db_uri=db_uri, session_id=session_id)
    tool = next(t for t in anton_bridge.agent_tools(scope=chat, session_id=session_id) if t.name == "step_done")
    return chat, tool


@pytest.mark.parametrize("role", ["review", "pr_review"])
async def test_only_an_accepted_review_handoff_contributes_once(caller, factory_work_item_project, api, role):
    scope, _, client = caller
    item, _ = start_agent(caller=caller, project=factory_work_item_project, role=role, session_id="first", harness="anton")
    _, first_tool = anton_step_done(scope.db_uri, "first")
    first_counts = {"raised": 1, "confirmed": 0, "refuted": 1}
    first_receipt = await first_tool.handler(None, {"findings": first_counts})
    assert first_receipt.ok and json.loads(first_receipt.content) == {"findings": first_counts}
    end_session(db_uri=scope.db_uri, session_id="first")

    # The person's Run again starts the next attempt on the same work item.
    async with api as web:
        created = await _next(web, item.id, role)
        assert created.status_code == 201, created.text
        ask_id = created.json()["ask_id"]
        started = await _answer(web, _card(scope.db_uri, ask_id), "start", pick=ENGINE_PICK)
        assert started.status_code == 200, started.text
    second = _engine_go(scope.db_uri, ask_id)
    with read_transaction(db_uri=scope.db_uri) as db:
        launch = active_launch_in_transaction(session=db, session_id=second)
        second_scope = replace(scope, project_id=factory_work_item_project, work_item_id=item.id, flow_agent=role,
                               launch_seq=launch.seq)
    token = capability_tokens.mint(purpose="mcp", session_id=second, scope=second_scope)

    assert await mcp.library_call(client, token, "step_done", findings=COUNTS) == "invalid_argument"
    wrong_target = await mcp.library_call(client, token, "step_done", next="build", summary="Rejected", findings=COUNTS)
    assert wrong_target == "invalid_argument"
    # Review's closing note comes after the person's Sign off (``handoffs._check_final_note``).
    await sign_off(scope, client, token)
    missing = await mcp.library_call(client, token, "step_done", next=None, summary="Reviewed")
    assert missing == "invalid_argument: Include findings with raised, confirmed and refuted counts, even when zero."
    for malformed in ({"raised": True}, {"confirmed": "1"}, {"refuted": 1.0}, {"raised": -1}):
        assert await mcp.library_call(client, token, "step_done", summary="Reviewed", next=None,
                                      findings={**ZERO, **malformed}) == "invalid_argument"
    assert read_session_record(db_uri=scope.db_uri, session_id=second).findings is None
    assert not read_factory_state(db_uri=scope.db_uri).open_asks
    receipt = await mcp.library_call(client, token, "step_done", next=None, summary="Reviewed", findings=COUNTS)
    assert "gate_ask_id" in receipt
    assert await mcp.library_call(client, token, "step_done", next=None, summary="Reviewed", findings=ZERO) == receipt
    assert read_session_record(db_uri=scope.db_uri, session_id="first").findings.model_dump() == first_counts
    second_record = read_session_record(db_uri=scope.db_uri, session_id=second)
    assert second_record.redo_of == "first"
    assert second_record.findings.model_dump() == COUNTS
    with read_transaction(db_uri=scope.db_uri) as db:
        assert get_work_item_rollup(session=db, work_item_id=item.id).findings.model_dump() == {
            "raised": 5, "confirmed": 3, "refuted": 2,
        }


@pytest.mark.parametrize("role", ["review", "pr_review"])
async def test_older_receipt_accepts_one_missing_report(caller, factory_work_item_project, role):
    scope, _, client = caller
    item, token = start_agent(caller=caller, project=factory_work_item_project, role=role, session_id="writer")
    args = {"summary": "All checked", "next": None}
    await sign_off(scope, client, token)
    receipt = await mcp.library_call(client, token, "step_done", **args, findings=ZERO)
    assert "gate_ask_id" in receipt
    # Older sidecars could commit the receipt before the agent supplied its counts.
    with write_transaction(db_uri=scope.db_uri) as db:
        record = db.get(FactorySessionRecordRow, "writer")
        record.findings = None
        sync_session_findings(session=db, record=record)
    for counts in (COUNTS, ZERO):
        assert await mcp.library_call(client, token, "step_done", **args, findings=counts) == receipt
    assert read_session_record(db_uri=scope.db_uri, session_id="writer").findings.model_dump() == COUNTS
    with read_transaction(db_uri=scope.db_uri) as db:
        assert get_work_item_rollup(session=db, work_item_id=item.id).findings.model_dump() == COUNTS


@pytest.mark.parametrize(("role", "next_agent", "expected"), [("build", "review", None), ("review", None, ZERO)])
async def test_zero_counts_and_non_review_handoffs(caller, factory_work_item_project, role, next_agent, expected):
    scope, _, client = caller
    item, token = start_agent(caller=caller, project=factory_work_item_project, role=role, session_id="writer")
    step = "verify" if role == "review" else "code"
    assert await mcp.library_call(client, token, "step_done", agent_step=step, findings=COUNTS) == "invalid_argument"
    assert await mcp.library_call(client, token, "step_done", agent_step=step) == {"agent_step": step}
    assert read_session_record(db_uri=scope.db_uri, session_id="writer").findings is None
    if next_agent is None:
        await sign_off(scope, client, token)
    assert "gate_ask_id" in await mcp.library_call(client, token, "step_done", summary="Ready", next=next_agent,
                                                  findings=ZERO)
    with read_transaction(db_uri=scope.db_uri) as db:
        rollup_counts = get_work_item_rollup(session=db, work_item_id=item.id).findings
    record_counts = read_session_record(db_uri=scope.db_uri, session_id="writer").findings
    for counts in (record_counts, rollup_counts):
        assert (counts.model_dump() if counts is not None else None) == expected


@pytest.mark.parametrize(("role", "counts"), [("review", COUNTS), ("pr_review", ZERO)])
async def test_anton_records_final_counts_and_the_person_ends_the_chat(caller, factory_work_item_project, role, counts):
    scope, _, _ = caller
    session_id = "anton-review"
    item, _ = start_agent(caller=caller, project=factory_work_item_project, role=role, session_id=session_id, harness="anton")
    chat, tool = anton_step_done(scope.db_uri, session_id)
    before = read_factory_state(db_uri=scope.db_uri)
    changed = ZERO if counts == COUNTS else COUNTS
    general = {"summary": "Reviewed", "next": None, "findings": changed}
    hint = ("invalid_argument: Send findings alone with raised, confirmed and refuted counts. "
            "The person ends the agent in chat.")
    refused = await tool.handler(None, general)
    assert not refused.ok and refused.content == hint
    assert read_session_record(db_uri=scope.db_uri, session_id=session_id).findings is None
    for report in (counts, counts, changed):
        receipt = await tool.handler(None, {"findings": report})
        assert receipt.ok and json.loads(receipt.content) == {"findings": counts}
    refused = await tool.handler(None, general)
    assert not refused.ok and refused.content == hint
    after = read_factory_state(db_uri=scope.db_uri)
    assert after.open_asks == before.open_asks
    assert after.sessions == before.sessions
    assert anton_bridge.agent_scope(db_uri=scope.db_uri, session_id=session_id) == chat
    end_session(db_uri=scope.db_uri, session_id=session_id)
    late = await tool.handler(None, {"findings": COUNTS})
    assert not late.ok and late.content == "unknown_session"
    assert read_session_record(db_uri=scope.db_uri, session_id=session_id).findings.model_dump() == counts
    with read_transaction(db_uri=scope.db_uri) as db:
        assert get_work_item_rollup(session=db, work_item_id=item.id).findings.model_dump() == counts
