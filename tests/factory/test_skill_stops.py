"""A skill step waits in the same stage and carries only the person's own answer back to it."""

import pytest

from cowork.factory.ask_broker import get_ask_broker, withdraw_for_session_event
from cowork.factory.ask_records import ask_from_row
from cowork.factory.auto_mode import auto_answer
from cowork.factory.events import ReasonData, SessionEnded
from cowork.factory.models import AskRow, FactorySessionRow, FactoryWorkItemRow
from cowork.factory.send_record_contracts import SIGN_OFF_LINE, SKILL_STEP_LINE
from cowork.factory.sign_off_line import claim_typed_line
from cowork.factory.stage_steps import resolve_steps
from cowork.factory.write_path import write_transaction
from tests.factory import test_factory_mcp as mcp
from tests.factory.test_handoffs import asks, end_event, running
from tests.factory.test_start_box import START, api  # noqa: F401 - normal window route fixture
from tests.factory.test_launch_go import BEARER

caller = mcp.caller


def install_steps(scope, session_id, declaration):
    steps, _ = resolve_steps(declaration=declaration, flow_agent=scope.flow_agent, work_kind="feature")
    with write_transaction(db_uri=scope.db_uri) as db:
        row = db.get(FactorySessionRow, session_id)
        row.projection = {**row.projection, "stage_steps": [step.model_dump() for step in steps]}
        db.add(row)


def open_design(db_uri, session_id):
    from cowork.factory.handoffs import StepDoneInput, step_done
    from cowork.factory.session_launches import active_launch_in_transaction, launch_scope
    from cowork.factory.write_path import read_transaction

    with read_transaction(db_uri=db_uri) as db:
        launch = active_launch_in_transaction(session=db, session_id=session_id)
        scope = launch_scope(db_uri=db_uri, launch=launch)
    install_steps(scope, session_id, "design: Design (stop)")
    result = step_done(scope=scope, session_id=session_id, args=StepDoneInput(agent_step="design", summary="Read the design."))
    with read_transaction(db_uri=db_uri) as db:
        return db.get(AskRow, result["gate_ask_id"])


async def test_user_answer_releases_only_the_reported_skill_stop(caller, factory_work_item_project, api):
    item, scope, sid, token, client = running(caller, factory_work_item_project, harness="claude_code")
    install_steps(scope, sid, "design: Design (stop), risks: Risks, due: Due diligence (stop)")
    async def step(**fields):
        return await mcp.library_call(client, token, "step_done", **fields)
    report = {"agent_step": "design", "summary": "Review the design for this feature"}
    for call in ({"agent_step": "risks"}, {"agent_step": "sign_off", "summary": "Ready"}):
        assert "gate_open" in await step(**call)
    assert "summary" in await step(agent_step="design")
    assert "Available steps: draft, ticket_draft, design, risks, due, sign_off, create_ticket." in await step(agent_step="x")
    receipt = await step(**report)
    assert receipt == await step(**report)
    assert "gate_open" in await step(agent_step="draft")
    assert "gate_open" in await step(agent_step="due", summary="Later")
    row, = asks(scope)
    assert (row.kind, row.skill_step_id, row.summary, row.handoff) == ("skill_stop", "design", report["summary"], None)
    assert ask_from_row(row=row).answerable_in == ["inbox"]
    with write_transaction(db_uri=scope.db_uri) as db:
        stored = db.get(FactoryWorkItemRow, item.id)
        stored.mode = "auto"
        db.add(stored)
        assert auto_answer(session=db, row=db.get(AskRow, row.ask_id)) is None
    get_ask_broker(db_uri=scope.db_uri).recover()
    assert asks(scope)[0].state == "open"
    async with api as web:
        url = f"/api/v1/factory/asks/{row.ask_id}/answer"
        answer = {"decision": "continue_step", "opened_seq": row.opened_seq}
        assert (await web.post(url, headers=BEARER, json=answer)).status_code == 403
        assert (await web.post(url, headers=START, json={**answer, "by_auto": True})).status_code == 422
        assert (await web.post(url, headers=START, json={**answer, "opened_seq": row.opened_seq + 1})).status_code == 409
        first = await web.post(url, headers=START, json=answer)
        assert first.status_code == 200, first.text
        assert first.json()["continue_line"]
        assert (await web.post(url, headers=START, json=answer)).status_code == 200
    with write_transaction(db_uri=scope.db_uri) as db:
        args = dict(session=db, owner=scope.user_id, project_id=scope.project_id, ask_id=row.ask_id, session_id=sid)
        assert not claim_typed_line(**args, text=SIGN_OFF_LINE)
        assert claim_typed_line(**args, text=SKILL_STEP_LINE)
        assert not claim_typed_line(**args, text=SKILL_STEP_LINE)
    assert receipt == await step(**report)
    got = await mcp.library_call(client, token, "work_item_get", work_item_id=item.id)
    assert got["skill_stop"]["decision"] == "continue_step" and "sign_off" not in got
    assert got["flow_step"] == "start_work"
    assert await step(agent_step="risks") == {"agent_step": "risks"}
    assert "gate_open" in await step(agent_step="sign_off", summary="Ready")
    assert len(asks(scope)) == 1
    assert (await step(agent_step="due", summary="Complete the checks"))["gate_ask_id"] != row.ask_id
    due = asks(scope)[-1]
    # The dedicated answer applies only to this stop. The stage still needs a separate Sign-off.
    from cowork.factory.handoff_answers import answer_gate

    answer_gate(db_uri=scope.db_uri, owner=scope.user_id, ask_id=due.ask_id,
                body={"decision": "continue_step", "opened_seq": due.opened_seq})
    await step(agent_step="sign_off", summary="Ready for sign-off")
    assert [(ask.kind, ask.state) for ask in asks(scope)] == [
        ("skill_stop", "answered"), ("skill_stop", "answered"), ("sign_off", "open"),
    ]


async def test_ending_an_agent_with_a_custom_stop_withdraws_it(caller, factory_work_item_project, api):
    _, scope, sid, token, client = running(caller, factory_work_item_project, role="build")
    install_steps(scope, sid, "risks: Risks (stop)")
    await mcp.library_call(client, token, "step_done", agent_step="risks", summary="Review the risks")
    row, = asks(scope)
    end_event(scope, sid, "end_agent")
    async with api as web:
        response = await web.post(f"/api/v1/factory/asks/{row.ask_id}/answer", headers=START,
                                  json={"decision": "continue_step", "opened_seq": row.opened_seq})
        assert response.status_code == 409
    assert asks(scope)[0].state == "withdrawn"
    assert all(ask.proposal is None for ask in asks(scope))


async def open_risks(caller, project):
    _, scope, sid, token, client = running(caller, project, role="build")
    install_steps(scope, sid, "risks: Risks (stop)")
    await mcp.library_call(client, token, "step_done", agent_step="risks", summary="Review the risks")
    return scope, sid


@pytest.mark.parametrize(("source", "reason"), [("launcher", "process_exit"), ("hook", "prompt_input_exit")])
async def test_an_agents_own_end_withdraws_its_open_stop(caller, factory_work_item_project, source, reason):
    scope, sid = await open_risks(caller, factory_work_item_project)
    end_event(scope, sid, reason, source=source)
    assert [ask.state for ask in asks(scope) if ask.kind == "skill_stop"] == ["withdrawn"]


async def test_an_end_that_keeps_a_sign_off_keeps_an_open_stop(caller, factory_work_item_project):
    """Cowork's quit and a relaunch that never came back leave the agent waiting at its stop, as at a sign-off."""
    scope, sid = await open_risks(caller, factory_work_item_project)
    end = SessionEnded(
        user_id=scope.user_id, project_id=scope.project_id, work_item_id=scope.work_item_id, session_id=sid,
        harness=scope.harness, source="launcher", data=ReasonData(reason="process_exit"),
    )
    with write_transaction(db_uri=scope.db_uri) as db:
        assert withdraw_for_session_event(session=db, event=end, keeps_sign_off=True) == []
    assert [ask.state for ask in asks(scope)] == ["open"]
