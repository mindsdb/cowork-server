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
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_items import create_work_item, join_work_item, start_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory import test_factory_mcp as mcp

caller = mcp.caller
COUNTS = {"raised": 4, "confirmed": 3, "refuted": 1}
ZERO = {"raised": 0, "confirmed": 0, "refuted": 0}


def start_agent(*, caller, project, role, session_id, work_item=None):
    original, _, _ = caller
    kind = {"review": "debug", "pr_review": "pr_review", "build": "feature"}[role]
    if work_item is None:
        work_item = create_work_item(db_uri=original.db_uri, owner_user_id=original.user_id, project_id=project,
                                     item=WorkItemCreate(title="Check the work", work_kind=kind))
        start_work_item(db_uri=original.db_uri, owner_user_id=original.user_id, work_item_id=work_item.id,
                        session_id=session_id, flow_step=role, launch_id=session_id, start_line="Check the work")
    else:
        join_work_item(db_uri=original.db_uri, owner_user_id=original.user_id, work_item_id=work_item.id,
                       session_id=session_id)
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


@pytest.mark.parametrize("role", ["review", "pr_review"])
async def test_only_an_accepted_review_handoff_contributes_once(caller, factory_work_item_project, role):
    scope, _, client = caller
    item, token = start_agent(caller=caller, project=factory_work_item_project, role=role, session_id="first")
    assert await mcp.library_call(client, token, "step_done", findings=COUNTS) == "invalid_argument"
    wrong_target = await mcp.library_call(client, token, "step_done", next="build", summary="Rejected", findings=COUNTS)
    assert wrong_target == "invalid_argument"
    missing = await mcp.library_call(client, token, "step_done", next=None, summary="Reviewed")
    assert missing == "invalid_argument: Include findings with raised, confirmed and refuted counts, even when zero."
    assert read_session_record(db_uri=scope.db_uri, session_id="first").findings is None

    # Another review already contributed its own report to this work item.
    start_agent(caller=caller, project=factory_work_item_project, role=role, session_id="another", work_item=item)
    with write_transaction(db_uri=scope.db_uri) as db:
        prior = db.get(FactorySessionRecordRow, "another")
        prior.findings = {"raised": 1, "confirmed": 0, "refuted": 1}
        sync_session_findings(session=db, record=prior)
    receipt = await mcp.library_call(client, token, "step_done", next=None, summary="Reviewed", findings=COUNTS)
    assert "gate_ask_id" in receipt
    assert await mcp.library_call(client, token, "step_done", next=None, summary="Reviewed", findings=ZERO) == receipt
    assert read_session_record(db_uri=scope.db_uri, session_id="first").findings.model_dump() == COUNTS
    with read_transaction(db_uri=scope.db_uri) as db:
        assert get_work_item_rollup(session=db, work_item_id=item.id).findings.model_dump() == {
            "raised": 5, "confirmed": 3, "refuted": 2,
        }


@pytest.mark.parametrize("role", ["review", "pr_review"])
async def test_older_receipt_accepts_one_missing_report(caller, factory_work_item_project, role):
    scope, _, client = caller
    item, token = start_agent(caller=caller, project=factory_work_item_project, role=role, session_id="writer")
    args = {"summary": "All checked", "next": None}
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
    assert "gate_ask_id" in await mcp.library_call(client, token, "step_done", summary="Ready", next=next_agent,
                                                  findings=ZERO)
    with read_transaction(db_uri=scope.db_uri) as db:
        rollup_counts = get_work_item_rollup(session=db, work_item_id=item.id).findings
    record_counts = read_session_record(db_uri=scope.db_uri, session_id="writer").findings
    for counts in (record_counts, rollup_counts):
        assert (counts.model_dump() if counts is not None else None) == expected


@pytest.mark.parametrize(("role", "counts"), [("review", COUNTS), ("pr_review", ZERO)])
async def test_anton_records_final_counts_and_the_person_ends_the_chat(caller, factory_work_item_project, role, counts):
    scope, token, client = caller
    session_id = "anton-review"
    item, _ = start_agent(caller=(replace(scope, harness="anton"), token, client), project=factory_work_item_project,
                          role=role, session_id=session_id)
    chat = anton_bridge.agent_scope(db_uri=scope.db_uri, session_id=session_id)
    tool = next(t for t in anton_bridge.agent_tools(scope=chat, session_id=session_id) if t.name == "step_done")
    before = read_factory_state(db_uri=scope.db_uri)
    for report in (counts, counts, ZERO if counts == COUNTS else COUNTS):
        receipt = await tool.handler(None, {"findings": report})
        assert receipt.ok and json.loads(receipt.content) == {"findings": counts}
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
