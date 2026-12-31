"""A skill step waits in the same stage and carries only the person's own answer back to it."""

from datetime import UTC, datetime

import pytest

from cowork.factory import events
from cowork.factory.ask_broker import get_ask_broker, withdraw_for_session_event
from cowork.factory.ask_records import ask_from_row
from cowork.factory.auto_mode import auto_answer
from cowork.factory.contract import SESSION_END_PATH
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.events import ReasonData, SessionEnded
from cowork.factory.handoff_answers import answer_gate
from cowork.factory.handoffs import HandoffError, StepDoneInput, step_done
from cowork.factory.models import (
    AskRow, FactoryHostedTab, FactorySessionRecordRow, FactorySessionRow, FactoryWorkItemRow,
)
from cowork.factory.records import launch_pick, read_session_record
from cowork.factory.send_record_contracts import SIGN_OFF_LINE, SKILL_STEP_LINE
from cowork.factory.session_launches import active_launch_in_transaction, launch_scope
from cowork.factory.sign_off_line import claim_typed_line
from cowork.factory.stage_steps import resolve_steps
from cowork.factory.work_items import get_work_item, join_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory import test_factory_mcp as mcp
from tests.factory import test_linear_handoff as linear
from tests.factory import test_start_box as start_box
from tests.factory.draft_pr_world import BRIDGE
from tests.factory.test_handoff_answers import _answer, _only_card, _start_item, _submit_draft
from tests.factory.test_handoffs import asks, end_event, running
from tests.factory.test_launch_go import BEARER, DESKTOP, OWNER
from tests.factory.test_start_box import START
from tests.factory.test_start_draft_sign_off import start_from

caller = mcp.caller
api = start_box.api
body = start_box.body
linear_project = linear.linear_project


def set_row(scope, session_id, **changes):
    """Change what the agent's stored row reads."""
    with write_transaction(db_uri=scope.db_uri) as db:
        row = db.get(FactorySessionRow, session_id)
        row.projection = {**row.projection, **changes}
        db.add(row)


def install_steps(scope, session_id, declaration):
    steps, _ = resolve_steps(declaration=declaration, flow_agent=scope.flow_agent, work_kind="feature", edits=False)
    set_row(scope, session_id, stage_steps=[step.model_dump() for step in steps])


def agent_scope(db_uri, session_id):
    with read_transaction(db_uri=db_uri) as db:
        return launch_scope(db_uri=db_uri, launch=active_launch_in_transaction(session=db, session_id=session_id))


def emit(scope, session_id, event, *, source, data):
    append_event(db_uri=scope.db_uri, event=event(
        user_id=scope.user_id, project_id=scope.project_id, work_item_id=scope.work_item_id,
        session_id=session_id, harness=scope.harness, source=source, data=data,
    ))


def start_turn(scope, session_id):
    emit(scope, session_id, events.TurnStarted, source="hook", data=events.TurnStartedData(turn_index=1, opened_by="user"))


def request_stop(scope, session_id):
    emit(scope, session_id, events.StopRequested, source="window",
         data=events.StopRequestedData(attempt_id="stop", how="wrap_up"))


def continue_in_a_new_session(scope, first, *, same_attempt=True):
    """Start the agent that goes on from ``first``, as the work item's current agent, and end ``first``. Answer the new
    session and its token."""
    second = f"{first}-continued"
    with read_transaction(db_uri=scope.db_uri) as db:
        attempt = db.get(FactorySessionRecordRow, first).attempt
    pick = events.HarnessPick(harness=scope.harness, mode="manual")
    emit(scope, second, events.SessionLaunching, source="launcher", data=events.SessionLaunchingData(
        name=second, mode="manual", flow_agent=scope.flow_agent, launch_mode=scope.launch_mode,
        launch=launch_pick(launched=pick), started_by="user", continues=first,
        attempt=attempt if same_attempt else attempt + 1,
    ))
    join_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=scope.work_item_id, session_id=second)
    with write_transaction(db_uri=scope.db_uri) as db:
        item = db.get(FactoryWorkItemRow, scope.work_item_id)
        item.first_session_id = second
        db.add(item)
    end_event(scope, first, "process_exit")
    _, token = linear.agent(db_uri=scope.db_uri, session_id=second)
    return second, token


async def report(client, token, **fields):
    return await mcp.library_call(client, token, "step_done", **fields)


def open_design(db_uri, session_id):
    scope = agent_scope(db_uri, session_id)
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


async def test_a_new_summary_replaces_the_open_stop_and_a_continued_stop_keeps_its_words(
    caller, factory_work_item_project, api,
):
    _, scope, sid, token, client = running(caller, factory_work_item_project, role="build", harness="claude_code")
    install_steps(scope, sid, "design: Design (stop), risks: Risks")
    start_turn(scope, sid)
    await report(client, token, agent_step="design", summary="The first design")
    first, = asks(scope)
    replaced = await report(client, token, agent_step="design", summary="The second design")
    old, new = asks(scope)
    assert (old.ask_id, old.state, new.state, new.summary) == (first.ask_id, "withdrawn", "open", "The second design")
    assert replaced == {"gate_ask_id": new.ask_id}
    assert await report(client, token, agent_step="design", summary="The second design") == replaced
    # One write opens the new ask and closes the old one. The agent's turn goes on, and its row never stops waiting.
    written = [event.kind for event in events_after(db_uri=scope.db_uri, after=first.opened_seq)]
    assert [kind for kind in written if kind.startswith(("ask.", "turn."))] == ["ask.opened", "ask.withdrawn"]
    with read_transaction(db_uri=scope.db_uri) as db:
        row = db.get(FactorySessionRow, sid).projection
    assert (row["state"], [ask["ask_id"] for ask in row["blocking_asks"].values()]) == ("needs_you", [new.ask_id])
    async with api as web:
        late = await _answer(web, first, "continue_step")
        assert (late.status_code, late.json()) == (409, {"reason": "ask_closed"})
        assert "gate_open" in await report(client, token, agent_step="risks")
        assert (await _answer(web, new, "continue_step")).status_code == 200
    assert await report(client, token, agent_step="design", summary="The third design") == (
        "gate_open: The person already approved design. Go on to your next step."
    )
    assert await report(client, token, agent_step="design", summary="The second design") == replaced
    assert await report(client, token, agent_step="risks") == {"agent_step": "risks"}
    assert [ask.state for ask in asks(scope)] == ["withdrawn", "answered"]


@pytest.mark.parametrize("state", ["stopping", "stopped", "failed"])
async def test_a_stop_takes_continue_while_its_agent_is_stopping_stopped_or_failed(
    caller, factory_work_item_project, api, state,
):
    _, scope, sid, token, client = running(caller, factory_work_item_project, role="build", harness="claude_code")
    install_steps(scope, sid, "design: Design (stop)")
    start_turn(scope, sid)
    await report(client, token, agent_step="design", summary="Read the design.")
    if state == "stopping":
        request_stop(scope, sid)
    else:
        set_row(scope, sid, state=state)
    row, = asks(scope)
    async with api as web:
        answered = await _answer(web, row, "continue_step")
    assert answered.status_code == 200, answered.text
    assert (asks(scope)[0].state, asks(scope)[0].decision) == ("answered", "continue_step")
    assert "gate_ask_id" in await report(client, token, agent_step="sign_off", summary="Ready")


@pytest.mark.parametrize("change", ["tab_closed", "another_agent", "another_step"])
async def test_a_stop_refuses_continue_once_its_agent_or_step_is_no_longer_current(
    caller, factory_work_item_project, api, change,
):
    item, scope, sid, token, client = running(caller, factory_work_item_project, role="build", harness="claude_code")
    install_steps(scope, sid, "design: Design (stop)")
    await report(client, token, agent_step="design", summary="Read the design.")
    launch_seq = agent_scope(scope.db_uri, sid).launch_seq
    with write_transaction(db_uri=scope.db_uri) as db:
        stored = db.get(FactoryWorkItemRow, item.id)
        if change == "tab_closed":
            db.add(FactoryHostedTab(
                tab_id=sid, name=sid, user_id=scope.user_id, project_id=scope.project_id, launch_seq=launch_seq,
                harness=scope.harness, flow_agent=scope.flow_agent, work_item_id=item.id, cwd="/tmp", extra_dirs=[],
                launch_mode="own_login", ultracode=False, opened_at=datetime.now(UTC), closed_at=datetime.now(UTC),
                state="working", tab_open=False, permission_mode="default", bypass_available=False,
            ))
        elif change == "another_agent":
            stored.first_session_id = "another-build"
        else:
            stored.agent_step = "code"
        db.add(stored)
    row, = asks(scope)
    async with api as web:
        refused = await _answer(web, row, "continue_step")
    assert (refused.status_code, refused.json()) == (409, {"reason": "go_changed"})
    assert asks(scope)[0].state == "open"


async def test_a_stopping_agent_still_reports_work_and_signs_off(caller, factory_work_item_project):
    _, scope, sid, token, client = running(caller, factory_work_item_project, role="build", harness="claude_code")
    install_steps(scope, sid, "risks: Risks")
    start_turn(scope, sid)
    request_stop(scope, sid)
    assert await report(client, token, agent_step="risks") == {"agent_step": "risks"}
    assert "gate_ask_id" in await report(client, token, agent_step="sign_off", summary="Ready")


async def test_a_stopping_agent_opens_no_new_stop_and_can_still_revise_an_open_one(caller, factory_work_item_project, api):
    _, scope, sid, token, client = running(caller, factory_work_item_project, role="build", harness="claude_code")
    install_steps(scope, sid, "design: Design (stop), due: Due diligence (stop)")
    start_turn(scope, sid)
    await report(client, token, agent_step="design", summary="The first design")
    request_stop(scope, sid)
    # The Stop waits for this ask already, so the person gets the newest words to answer.
    await report(client, token, agent_step="design", summary="The second design")
    old, new = asks(scope)
    assert (old.state, new.state, new.summary) == ("withdrawn", "open", "The second design")
    async with api as web:
        assert (await _answer(web, new, "continue_step")).status_code == 200
    assert await report(client, token, agent_step="due", summary="Check the licenses") == (
        "not_open: The person is stopping you, so due can't open now. End your turn, and report due again when they "
        "resume you."
    )
    assert "gate_open" in await report(client, token, agent_step="sign_off", summary="Ready")
    assert len(asks(scope)) == 2


async def test_an_anton_reviews_final_findings_wait_for_its_stops(caller, factory_work_item_project):
    _, scope, sid, _, _ = running(caller, factory_work_item_project, role="review", harness="anton")
    install_steps(scope, sid, "risks: Risks (stop)")
    agent = agent_scope(scope.db_uri, sid)
    counts = {"raised": 2, "confirmed": 1, "refuted": 1}

    def done(**fields):
        return step_done(scope=agent, session_id=sid, args=StepDoneInput(**fields))

    with pytest.raises(HandoffError) as unreported:
        done(findings=counts)
    assert unreported.value.agent_text() == "gate_open: Report risks with a summary and wait for the person."
    done(agent_step="risks", summary="Review the risks")
    with pytest.raises(HandoffError) as unanswered:
        done(findings=counts)
    assert unanswered.value.agent_text() == "gate_open: Wait for the person to answer risks."
    assert read_session_record(db_uri=scope.db_uri, session_id=sid).findings is None
    row, = asks(scope)
    answer_gate(db_uri=scope.db_uri, owner=scope.user_id, ask_id=row.ask_id,
                body={"decision": "continue_step", "opened_seq": row.opened_seq})
    assert done(findings=counts) == {"findings": counts}


async def test_an_agent_that_continues_another_reads_its_approval_and_is_not_asked_again(
    caller, factory_work_item_project, api,
):
    item, scope, first, token, client = running(caller, factory_work_item_project, role="review", harness="claude_code")
    declaration = "design: Design (stop), risks: Risks, due: Due diligence (stop)"
    install_steps(scope, first, declaration)
    receipt = await report(client, token, agent_step="design", summary="Read the design.")
    row, = asks(scope)
    async with api as web:
        assert (await _answer(web, row, "continue_step")).status_code == 200
    second, token = continue_in_a_new_session(scope, first)
    install_steps(scope, second, declaration)
    got = await mcp.library_call(client, token, "work_item_get", work_item_id=item.id)
    assert got["skill_stop"] == {**receipt, "opened_seq": row.opened_seq, "step": "design", "state": "answered",
                                 "decision": "continue_step"}
    assert await report(client, token, agent_step="design", summary="Read the design.") == receipt
    assert await report(client, token, agent_step="design", summary="Another design") == (
        "gate_open: The person already approved design. Go on to your next step."
    )
    assert await report(client, token, agent_step="risks") == {"agent_step": "risks"}
    # The approval passes the one stop it was given for.
    assert await report(client, token, agent_step="sign_off", summary="Ready") == (
        "gate_open: Report due with a summary and wait for the person."
    )
    assert [ask.kind for ask in asks(scope)].count("skill_stop") == 1


@pytest.mark.parametrize("earlier", ["unanswered", "another_attempt"])
async def test_an_agent_reports_its_stop_again_without_an_approval_in_its_own_attempt(
    caller, factory_work_item_project, api, earlier,
):
    _, scope, first, token, client = running(caller, factory_work_item_project, role="review", harness="claude_code")
    install_steps(scope, first, "design: Design (stop), risks: Risks")
    await report(client, token, agent_step="design", summary="Read the design.")
    if earlier == "another_attempt":
        async with api as web:
            assert (await _answer(web, asks(scope)[0], "continue_step")).status_code == 200
    second, token = continue_in_a_new_session(scope, first, same_attempt=earlier == "unanswered")
    install_steps(scope, second, "design: Design (stop), risks: Risks")
    assert await report(client, token, agent_step="risks") == (
        "gate_open: Report design with a summary and wait for the person."
    )
    opened = await report(client, token, agent_step="design", summary="Read the design.")
    stops = [ask for ask in asks(scope) if ask.kind == "skill_stop"]
    assert [(ask.session_id, ask.state) for ask in stops] == [
        (first, "withdrawn" if earlier == "unanswered" else "answered"), (second, "open"),
    ]
    assert opened == {"gate_ask_id": stops[-1].ask_id}


async def test_a_plan_that_runs_again_on_its_signed_draft_owes_its_stops_only_to_a_new_draft(
    caller, api, body, factory_home, linear_project,
):
    uri, client = factory_home.db_uri, caller[2]
    client.headers["X-Cowork-MCP-Client"] = BRIDGE
    async with api as web:
        item_id, first = await _start_item(web, body, "feature")
        assert (await _answer(web, open_design(uri, first), "continue_step")).status_code == 200
        item = get_work_item(db_uri=uri, owner_user_id=OWNER, work_item_id=item_id)
        draft = _submit_draft(db_uri=uri, item=item, sid=first, draft=linear.DRAFT)
        assert (await _answer(web, draft, "sign_off")).status_code == 200
        ended = await web.post(SESSION_END_PATH.format(session_id=first), headers=DESKTOP)
        assert ended.status_code == 204, ended.text
        assert (await _answer(web, _only_card(factory_home), "rerun")).status_code == 200
        second = await start_from(web, _only_card(factory_home))
        scope, token = linear.agent(db_uri=uri, session_id=second)
        install_steps(scope, second, "design: Design (stop)")

        due = "gate_open: Report design with a summary and wait for the person."
        assert await report(client, token, agent_step="sign_off", summary="Another draft") == due
        assert await report(client, token, agent_step="create_ticket") == {"agent_step": "create_ticket"}
        created = await linear.create_ticket(web, client, scope=scope, token=token)
        assert created["id"] == "ENG-1"
        build = _only_card(factory_home)
        assert (build.session_id, build.proposal.flow_agent) == (second, "build")


async def test_a_plan_that_runs_again_on_its_signed_draft_waits_at_a_stop_no_person_answered(
    caller, api, body, factory_home, linear_project,
):
    """The skill gained the budget stop after the first Plan. Signing that Plan's draft answered no such stop."""
    uri, client = factory_home.db_uri, caller[2]
    client.headers["X-Cowork-MCP-Client"] = BRIDGE
    async with api as web:
        item_id, first = await _start_item(web, body, "feature")
        assert (await _answer(web, open_design(uri, first), "continue_step")).status_code == 200
        item = get_work_item(db_uri=uri, owner_user_id=OWNER, work_item_id=item_id)
        draft = _submit_draft(db_uri=uri, item=item, sid=first, draft=linear.DRAFT)
        assert (await _answer(web, draft, "sign_off")).status_code == 200
        ended = await web.post(SESSION_END_PATH.format(session_id=first), headers=DESKTOP)
        assert ended.status_code == 204, ended.text
        assert (await _answer(web, _only_card(factory_home), "rerun")).status_code == 200
        second = await start_from(web, _only_card(factory_home))
        scope, token = linear.agent(db_uri=uri, session_id=second)
        install_steps(scope, second, "design: Design (stop), budget: Budget (stop)")

        unreported = "gate_open: Report budget with a summary and wait for the person."
        assert await report(client, token, agent_step="create_ticket") == unreported
        await report(client, token, agent_step="budget", summary="Two days.")
        budget = next(ask for ask in asks(scope) if ask.skill_step_id == "budget")
        assert (budget.session_id, budget.state) == (second, "open")
        assert await report(client, token, agent_step="create_ticket") == (
            "gate_open: Wait for the person to answer budget."
        )
        assert (await _answer(web, budget, "continue_step")).status_code == 200
        # A new draft of its own still owes the stop that the person answered on the way to the first one.
        assert await report(client, token, agent_step="sign_off", summary="Another draft") == (
            "gate_open: Report design with a summary and wait for the person."
        )
        assert await report(client, token, agent_step="create_ticket") == {"agent_step": "create_ticket"}


@pytest.mark.parametrize("earlier", ["sent_back", "unsigned"])
async def test_a_plan_that_runs_again_with_no_signed_draft_owes_its_stops_again(
    caller, api, body, factory_home, linear_project, earlier,
):
    uri, client = factory_home.db_uri, caller[2]
    client.headers["X-Cowork-MCP-Client"] = BRIDGE
    async with api as web:
        item_id, first = await _start_item(web, body, "feature")
        assert (await _answer(web, open_design(uri, first), "continue_step")).status_code == 200
        item = get_work_item(db_uri=uri, owner_user_id=OWNER, work_item_id=item_id)
        draft = _submit_draft(db_uri=uri, item=item, sid=first, draft=linear.DRAFT)
        if earlier == "sent_back":
            assert (await _answer(web, draft, "send_back", note="Name the audience.")).status_code == 200
        else:
            ended = await web.post(SESSION_END_PATH.format(session_id=first), headers=DESKTOP)
            assert ended.status_code == 204, ended.text
            assert (await _answer(web, _only_card(factory_home), "rerun")).status_code == 200
        second = await start_from(web, _only_card(factory_home))
        scope, token = linear.agent(db_uri=uri, session_id=second)
        install_steps(scope, second, "design: Design (stop)")
        for step in ({"agent_step": "create_ticket"}, {"agent_step": "sign_off", "summary": linear.DRAFT}):
            assert await report(client, token, **step) == (
                "gate_open: Report design with a summary and wait for the person."
            )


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
