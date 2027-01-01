"""Window decisions, launch recovery, and attempt history through the Factory API."""

import asyncio
from uuid import uuid4

import pytest
from sqlmodel import select

from cowork.capability_tokens import SessionScope
from cowork.coding.contracts import PermissionMode
from cowork.coding.project_models import RepositoryResource
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory import library, work_item_branch, worktrees
from cowork.factory.ask_broker import withdraw_in_transaction
from cowork.factory.contract import (
    ASK_ID_MAX_CHARS, FACTORY_COORDINATOR_PATH, FACTORY_WORK_ITEMS_PATH, HOSTED_TAB_EXIT_PATH, HOSTED_TAB_PATH,
    LAUNCH_FAILED_PATH, SESSION_END_PATH,
)
from cowork.factory.event_stream import events_after
from cowork.factory.handoffs import StepDoneInput, current_flow_session, latest_sign_off, step_done
from cowork.factory.models import AskRow, FactoryWorkItemRepositoryRow
from cowork.factory.permission_contracts import AgentFolder, EnginePermission
from cowork.factory.records import read_session_record
from cowork.factory.session_launches import active_launch_in_transaction, latest_findings_page_id
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_items import create_work_item, get_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory import test_start_box
from tests.factory.test_coordinator import _propose, _proposer_notices
from tests.factory.test_launch_go import BEARER, DESKTOP, OWNER, WINDOW, check
from tests.factory.test_worktrees import git, make_repository
from tests.factory.test_start_box import PICK, START

api = test_start_box.api
body = test_start_box.body


async def _spawn(client, session_id, folders=()):
    response = await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=DESKTOP, json={
        "harness_session_id": str(uuid4()), "pid": 1234, "cwd": folders[0]["path"] if folders else "/work",
        "worktree": folders[0]["worktree_id"] if folders else None, "extra_dirs": [entry["path"] for entry in folders[1:]], "resume_effort": None, "permission_pick": None,
        "cowork_tools": "flags",
    })
    assert response.status_code == 204, response.text


async def _launch(client, ask_id, *, confirm=True):
    session_id = str(uuid4())
    response = await check(client, session_id=session_id, ask_id=ask_id)
    assert response.status_code == 200, response.text
    if confirm:
        await _spawn(client, session_id)
    return session_id


async def _launch_writer(client, card):
    session_id = await _launch(client, card.ask_id, confirm=False)
    opening = {"work_item_id": card.work_item_id, "flow_agent": card.proposal.flow_agent,
               "ask_id": card.ask_id, "opened_seq": card.opened_seq}
    prepared = await client.post("/api/v1/factory/worktrees", headers=WINDOW, json={
        **opening, "session_id": session_id, "expected_holder_session_id": None, "env": {},
    })
    assert prepared.status_code == 200, prepared.text
    await _spawn(client, session_id, folders=prepared.json()["worktrees"])
    return session_id


async def _release(client, session_id):
    assert (await client.post("/api/v1/factory/worktrees/release", headers=WINDOW, json={"session_id": session_id})).status_code == 200


async def _start_item(client, body, kind):
    response = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={**body, "work_kind": kind})
    assert response.status_code == 201, response.text
    receipt = response.json()
    return receipt["id"], await _launch(client, receipt["proposal_ask_id"])


def _next_gates(db_uri, item_id):
    return [ask for ask in read_factory_state(db_uri=db_uri).open_asks
            if ask.work_item_id == item_id and ask.handoff and ask.handoff.kind == "next"]


def _submit_draft(*, db_uri, item, sid, draft, work_kind=None):
    """The current agent's sign-off of ``draft``, with ``work_kind`` as Start work's pick on a work item with no
    kind."""
    with read_transaction(db_uri=db_uri) as db:
        launch = active_launch_in_transaction(session=db, session_id=sid)
    scope = SessionScope(db_uri=db_uri, user_id=OWNER, project_id=item.project_id, work_item_id=item.id,
                         harness=launch.harness, flow_agent=item.flow_step, launch_mode=launch.data.get("launch_mode"),
                         launch_seq=launch.seq)
    receipt = step_done(session_id=sid, scope=scope,
                        args=StepDoneInput(agent_step="sign_off", summary=draft, work_kind=work_kind))
    return next(ask for ask in read_factory_state(db_uri=db_uri).open_asks if ask.ask_id == receipt["gate_ask_id"])


async def _gate(client, item_id, kind="next_agent"):
    """Advance setup through the same draft, decision and hand-off a person sees."""
    db_uri = get_app_settings().database.uri
    if kind == "next_agent":
        item = get_work_item(db_uri=db_uri, owner_user_id=OWNER, work_item_id=item_id)
        open_next = _next_gates(db_uri, item_id)
        if open_next:
            only, = open_next
            return only.ask_id
        if item.flow_step == "start_work":
            with read_transaction(db_uri=db_uri) as db:
                sid = current_flow_session(session=db, item=item)
                latest = latest_sign_off(session=db, item=item, subject_session_id=sid)
            if latest is None:
                sign_off = _submit_draft(db_uri=db_uri, item=item, sid=sid, draft="Draft for the next agent")
                approved = await _answer(client, sign_off, "sign_off")
                assert approved.status_code == 200, approved.text
                successor, = _next_gates(db_uri, item_id)
                return successor.ask_id
    response = await client.post(f"{FACTORY_WORK_ITEMS_PATH}/{item_id}/gate", headers=START, json={"kind": kind})
    assert response.status_code == 201, response.text
    return response.json()["gate_ask_id"]


def _only_card(home):
    card, = read_factory_state(db_uri=home.db_uri).open_asks
    return card


async def _answer(client, card, decision, *, headers=START, **fields):
    return await client.post(f"/api/v1/factory/asks/{card.ask_id}/answer", headers=headers,
                             json={"decision": decision, "opened_seq": card.opened_seq, **fields})


async def _branch_start(client, card, *, pick, name="work-item-fixture", headers=START, **fields):
    return await client.post(f"{FACTORY_WORK_ITEMS_PATH}/{card.work_item_id}/branch", headers=headers, json={
        "ask_id": card.ask_id, "flow_agent": card.proposal.flow_agent, "name": name, "environment": {},
        "approval": {"decision": "start", "opened_seq": card.opened_seq, "pick": pick, **fields},
    })


async def test_only_one_window_can_approve_and_consume_the_displayed_opening(api, body, factory_home):
    async with api as client:
        item_id, first = await _start_item(client, body, "general")
        ask_id = await _gate(client, item_id)
        gate = _only_card(factory_home)
        assert gate.ask_id == ask_id and gate.proposal.flow_agent == "answer"
        assert (await _answer(client, gate, "start", headers=BEARER, pick=PICK)).status_code == 403
        assert (await _answer(client, gate, "start", pick=PICK, opened_seq=gate.opened_seq - 1)).status_code == 409
        assert (await _answer(client, gate, "rerun")).status_code == 422
        assert (await _answer(client, gate, "not_now", note="unexpected")).status_code == 422
        assert (await _answer(client, gate, "start", pick=PICK, start_line=" ")).status_code == 422
        assert (await _answer(client, gate, "not_now")).status_code == 200
        held = get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=item_id)
        assert (held.flow_step, held.session_ids) == ("start_work", [first])
        assert read_factory_state(db_uri=factory_home.db_uri).open_asks == []

        await _gate(client, item_id)
        fresh = _only_card(factory_home)
        edited = "Read the work item and answer its question."
        clicks = await asyncio.gather(*(_answer(client, fresh, "start", pick=PICK, start_line=edited) for _ in range(2)))
        assert sorted(click.status_code for click in clicks) == [200, 409]
        opening_url = f"{FACTORY_WORK_ITEMS_PATH}/{item_id}/launch-opening"
        recovered = (await client.get(opening_url, headers=START)).json()
        assert (recovered["ask_id"], recovered["state"], recovered["start_line"]) == (fresh.ask_id, "approved", edited)
        sessions = [str(uuid4()), str(uuid4())]
        launches = await asyncio.gather(*(check(client, session_id=sid, ask_id=fresh.ask_id,
                                                expected_opened_seq=fresh.opened_seq) for sid in sessions))
        assert sorted(go.status_code for go in launches) == [200, 409]
        used = (await client.get(opening_url, headers=START, params={"ask_id": fresh.ask_id})).json()
        assert used["state"] == "approved" and used["session_id"] in sessions
        pending = get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=item_id)
        assert (pending.flow_step, pending.session_ids) == ("start_work", [first])
        assert (await client.post(f"{FACTORY_WORK_ITEMS_PATH}/{item_id}/gate", headers=START, json={})).status_code == 409
        await _spawn(client, used["session_id"])
        assert (await client.get(opening_url, headers=START, params={"ask_id": fresh.ask_id})).json()["state"] == "used"
        assert (await _answer(client, fresh, "start", pick=PICK)).status_code == 409
        item = get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=item_id)
        assert (item.flow_step, item.agent_step, item.session_ids) == ("answer", None, [first, used["session_id"]])
        assert item.prompts[-1].text == edited


def _row(home, ask_id):
    with read_transaction(db_uri=home.db_uri) as db:
        return db.get(AskRow, ask_id)


async def _routed_cards(client, body, home):
    """A general item past Start work, a coordinator's proposal of its next agent, and the hand-off to that agent."""
    item_id, _ = await _start_item(client, body, "general")
    proposal_id = _propose(home, project_id=body["project_id"], work_item_id=item_id, flow_agent="answer")
    gate_id = await _gate(client, item_id)
    cards = {card.ask_id: card for card in read_factory_state(db_uri=home.db_uri).open_asks}
    assert set(cards) == {proposal_id, gate_id}
    return item_id, cards[proposal_id], cards[gate_id]


def _route(proposal, **fields):
    return {"start_line": proposal.proposal.start_line, "coordinator_proposal": {
        "ask_id": proposal.ask_id, "opened_seq": proposal.opened_seq, **fields,
    }}


async def test_a_coordinators_proposal_of_a_later_agent_shows_the_setting_once_its_hand_off_can_start_it(
    api, body, factory_home,
):
    """Its card starts the agent only through the hand-off to that agent, so only then does the snapshot read the
    setting and folder for its permission line."""
    async with api as client:
        item_id, _ = await _start_item(client, body, "general")
        proposal_id = _propose(factory_home, project_id=body["project_id"], work_item_id=item_id, flow_agent="answer")
        alone, = read_factory_state(db_uri=factory_home.db_uri).open_asks
        assert (alone.ask_id, alone.permission, alone.agent_folder) == (proposal_id, None, None)
        gate_id = await _gate(client, item_id)
    cards = {card.ask_id: card for card in read_factory_state(db_uri=factory_home.db_uri).open_asks}
    read_only = EnginePermission(engine_mode=PermissionMode.read_only, skips_asks=False)
    for ask_id in (proposal_id, gate_id):
        assert (cards[ask_id].permission, cards[ask_id].agent_folder) == (read_only, AgentFolder.private())


async def test_a_coordinator_proposals_start_records_the_hand_offs_go(api, body, factory_home):
    """The proposal's card starts its later agent through the hand-off, with the start line the card shows. The
    proposal is answered with no go of its own, and its coordinator hears once the agent's process registers."""
    async with api as client:
        item_id, proposal, gate = await _routed_cards(client, body, factory_home)
        route = _route(proposal)
        invalid = [
            {**route, "start_line": "Another line."},
            {**route, "start_line": None},
            {k: v for k, v in route.items() if k != "start_line"},
            {**route, "coordinator_proposal": {"ask_id": gate.ask_id, "opened_seq": gate.opened_seq}},
            {**route, "coordinator_proposal": {"ask_id": "ask-missing", "opened_seq": 1}},
            {**route, "coordinator_proposal": {"ask_id": proposal.ask_id, "opened_seq": "1"}},
            {**route, "coordinator_proposal": {"ask_id": proposal.ask_id, "opened_seq": 1, "extra": True}},
        ]
        for fields in invalid:
            refused = await _answer(client, gate, "start", pick=PICK, **fields)
            assert refused.status_code == 422, (fields, refused.text)
        stale = await _answer(client, gate, "start", pick=PICK, **_route(proposal, opened_seq=proposal.opened_seq + 1))
        assert (stale.status_code, stale.json()) == (409, {"reason": "ask_reopened"})
        assert {card.ask_id for card in read_factory_state(db_uri=factory_home.db_uri).open_asks} == {
            proposal.ask_id, gate.ask_id,
        }

        started = await _answer(client, gate, "start", pick=PICK, **route)
        assert (started.status_code, started.json()["ask_id"]) == (200, gate.ask_id), started.text
        assert read_factory_state(db_uri=factory_home.db_uri).open_asks == []
        answered = _row(factory_home, proposal.ask_id)
        assert (answered.state, answered.decision, answered.go_recorded_at) == ("answered", "start", None)
        assert _row(factory_home, gate.ask_id).go_proposal_ask_id == proposal.ask_id
        # The answered proposal takes no second Start and holds no go of its own.
        again = await _answer(client, gate, "start", pick=PICK, **route)
        assert again.status_code == 409
        assert (await check(client, session_id=str(uuid4()), ask_id=proposal.ask_id)).status_code == 404
        assert await _proposer_notices(factory_home, project_id=body["project_id"]) == []

        session_id = str(uuid4())
        launch = await check(client, session_id=session_id, ask_id=gate.ask_id)
        assert launch.status_code == 200, launch.text
        name = launch.json()["name"]
        await _spawn(client, session_id)
        panel = await client.get(FACTORY_COORDINATOR_PATH, params={"project_id": body["project_id"]}, headers=BEARER)
        (listed,) = panel.json()["started"]
        assert (listed["ask_id"], listed["flow_agent"], listed["work_item_id"]) == (proposal.ask_id, "answer", item_id)
    item = get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=item_id)
    assert (item.flow_step, item.session_ids[-1], item.prompts[-1].text) == (
        "answer", session_id, proposal.proposal.start_line,
    )
    assert read_session_record(db_uri=factory_home.db_uri, session_id=session_id).started_by == "flow_step"
    (notice,) = await _proposer_notices(factory_home, project_id=body["project_id"])
    assert notice["subject"] == f"{name} started"
    assert notice["body"] == f"The user started {name}, answer on {item_id}, from your proposal {proposal.ask_id}."


async def _cancel_launch(client, session_id, cancel):
    """A launch that fails to spawn, or that End agent ends before its process registers."""
    if cancel == "end_agent":
        result = await client.post(SESSION_END_PATH.format(session_id=session_id), headers=DESKTOP)
    else:
        result = await client.post(LAUNCH_FAILED_PATH.format(session_id=session_id), headers=DESKTOP,
                                   json={"reason": "spawn_failed"})
    assert result.status_code == 204, result.text


@pytest.mark.parametrize("payer", ["own_login", "mindshub"])
@pytest.mark.parametrize("cancel", ["spawn_failed", "end_agent"])
async def test_a_failed_routed_launch_reopens_both_cards(api, body, factory_home, cancel, payer):
    """The go that a proposal's card recorded fails as any hand-off's does, and its card opens again with the
    hand-off's, so either Start can follow. Each card keeps its own start line, and the proposal's card keeps
    the user's model, effort and Ultracode."""
    picked = {"model": "claude-sonnet-5-5", "effort": "max", "ultracode": True, "launch_mode": payer}
    async with api as client:
        _, proposal, gate = await _routed_cards(client, body, factory_home)
        assert gate.proposal.start_line != proposal.proposal.start_line
        assert (await _answer(client, gate, "start", pick=picked, **_route(proposal))).status_code == 200
        await _cancel_launch(client, await _launch(client, gate.ask_id, confirm=False), cancel)
        cards = {card.ask_id: card for card in read_factory_state(db_uri=factory_home.db_uri).open_asks}
        assert set(cards) == {proposal.ask_id, gate.ask_id}
        assert cards[proposal.ask_id].opened_seq > proposal.opened_seq
        assert _row(factory_home, gate.ask_id).go_proposal_ask_id is None
        assert _row(factory_home, proposal.ask_id).launch_failure_reason == cancel
        assert cards[gate.ask_id].proposal.start_line == gate.proposal.start_line
        for card in cards.values():
            assert card.launch_failure_reason == cancel
            assert (card.proposal.harness, card.proposal.launch_mode, card.proposal.model,
                    card.proposal.effort, card.proposal.ultracode) == ("claude_code", payer, "claude-sonnet-5-5", "max", True)
        reopened = cards[proposal.ask_id].proposal
        assert reopened.start_line == proposal.proposal.start_line
        assert (reopened.model, reopened.effort, reopened.ultracode) == ("claude-sonnet-5-5", "max", True)
        assert reopened.model_dump(exclude=set(picked)) == proposal.proposal.model_dump(
            exclude=set(picked),
        )
        # The card's old opening is stale, and its new one starts again.
        stale = await _answer(client, cards[gate.ask_id], "start", pick=PICK, **_route(proposal))
        assert (stale.status_code, stale.json()) == (409, {"reason": "ask_reopened"})
        retried = await _answer(client, cards[gate.ask_id], "start", pick=PICK, **_route(cards[proposal.ask_id]))
        assert retried.status_code == 200, retried.text
        await _launch(client, gate.ask_id)
    (notice,) = await _proposer_notices(factory_home, project_id=body["project_id"])
    assert notice["subject"].endswith(" started")


async def test_a_failed_routed_launch_leaves_the_coordinators_new_proposal_alone(api, body, factory_home):
    """A coordinator that proposes the agent again while the routed launch runs keeps one open proposal: the
    failed launch reopens the hand-off's card and leaves the answered proposal closed."""
    async with api as client:
        item_id, proposal, gate = await _routed_cards(client, body, factory_home)
        assert (await _answer(client, gate, "start", pick=PICK, **_route(proposal))).status_code == 200
        session_id = await _launch(client, gate.ask_id, confirm=False)
        again = _propose(factory_home, project_id=body["project_id"], work_item_id=item_id, flow_agent="answer")
        assert again != proposal.ask_id
        await _cancel_launch(client, session_id, "spawn_failed")
    assert {card.ask_id for card in read_factory_state(db_uri=factory_home.db_uri).open_asks} == {again, gate.ask_id}
    assert (_row(factory_home, proposal.ask_id).state, _row(factory_home, proposal.ask_id).decision) == (
        "answered", "start",
    )


def _rewrite(home, ask_id, **columns):
    """Set columns on the ask's row, and return their earlier values."""
    with write_transaction(db_uri=home.db_uri) as db:
        row = db.get(AskRow, ask_id)
        earlier = {column: getattr(row, column) for column in columns}
        for column, value in columns.items():
            setattr(row, column, value)
        db.add(row)
    return earlier


async def test_a_routed_start_refuses_a_proposal_that_doesnt_fit_the_hand_off(api, body, factory_home):
    """A link to a proposal of another agent or on another work item, a proposal moved to another owner or
    project or with no proposer, a Codex pick and an ask id past the bound get 422, and a closed proposal gets
    409. Each refusal records no go and leaves both cards open."""
    async with api as client:
        item_id, proposal, gate = await _routed_cards(client, body, factory_home)
        other_agent = _propose(factory_home, project_id=body["project_id"], work_item_id=item_id, flow_agent="build")
        other_item = create_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=body["project_id"],
                                      item=WorkItemCreate(title="Another question"))
        elsewhere = _propose(factory_home, project_id=body["project_id"], work_item_id=other_item.id, flow_agent="answer")
        cards = {card.ask_id: card for card in read_factory_state(db_uri=factory_home.db_uri).open_asks}
        codex = {"harness": "codex_engine", "model": "gpt", "effort": None, "ultracode": False}

        async def refused(pick, fields, status=422):
            response = await _answer(client, gate, "start", pick=pick, **fields)
            assert response.status_code == status, (fields, response.text)
            row, linked = _row(factory_home, gate.ask_id), _row(factory_home, proposal.ask_id)
            assert (row.state, row.go_recorded_at, row.go_proposal_ask_id) == ("open", None, None)
            assert (linked.state, linked.decision) == ("open", None)
            return response.json()

        for pick, fields in (
            (PICK, _route(cards[other_agent])),
            (PICK, _route(cards[elsewhere])),
            (codex, _route(proposal)),
        ):
            assert await refused(pick, fields) == {"detail": "invalid_start_proposal"}
        # The link's bound refuses a longer ask id before any lookup, and one at the bound reaches the lookup.
        assert await refused(PICK, _route(proposal, ask_id="p" * (ASK_ID_MAX_CHARS + 1))) == {
            "detail": "Invalid answer for this ask",
        }
        assert await refused(PICK, _route(proposal, ask_id="p" * ASK_ID_MAX_CHARS)) == {"detail": "invalid_start_proposal"}
        stored = _row(factory_home, proposal.ask_id).proposal
        for columns in (
            {"user_id": "other-owner"},
            {"project_id": "other-project"},
            {"proposal": {**stored, "proposed_by_session_id": None}},
        ):
            earlier = _rewrite(factory_home, proposal.ask_id, **columns)
            assert await refused(PICK, _route(proposal)) == {"detail": "invalid_start_proposal"}, columns
            _rewrite(factory_home, proposal.ask_id, **earlier)

        assert (await _answer(client, proposal, "not_now")).status_code == 200
        closed = await _answer(client, gate, "start", pick=PICK, **_route(proposal))
        assert (closed.status_code, closed.json()) == (409, {"reason": "ask_closed"})
        assert _row(factory_home, gate.ask_id).go_proposal_ask_id is None
        assert (await _answer(client, gate, "start", pick=PICK)).status_code == 200


async def _code_cards(client, body, home, tmp_path, add_work_item_project_resources):
    """A small fix past Start work with a repository, a coordinator's proposal of Build, and the hand-off to Build."""
    item_id, _ = await _start_item(client, body, "small_fix")
    proposal_id = _propose(home, project_id=body["project_id"], work_item_id=item_id, flow_agent="build")
    gate_id = await _gate(client, item_id)
    cards = {card.ask_id: card for card in read_factory_state(db_uri=home.db_uri).open_asks}
    checkout = make_repository(tmp_path, "parser")
    add_work_item_project_resources(RepositoryResource(
        id="parser", name="parser", source_url="https://github.com/example/parser",
        local_path=str(checkout), default_branch="staging",
    ))
    return item_id, cards[proposal_id], cards[gate_id], checkout


async def test_a_coordinator_proposals_start_of_a_code_agent_records_its_go_after_the_branch(
    api, body, factory_home, monkeypatch, tmp_path, add_work_item_project_resources,
):
    """A code agent's Start from a proposal's card goes through branch setup, which checks the proposal before Git
    and answers it with the hand-off's go once the branch exists."""
    monkeypatch.setattr(worktrees, "worktree_role_supported", lambda *, flow_agent: flow_agent == "build")
    async with api as client:
        item_id, proposal, gate, checkout = await _code_cards(
            client, body, factory_home, tmp_path, add_work_item_project_resources,
        )
        direct = await _answer(client, gate, "start", pick=PICK, **_route(proposal))
        assert (direct.status_code, direct.json()) == (409, {"reason": "branch_required"})
        wrong = await _branch_start(client, gate, pick=PICK, **{**_route(proposal), "start_line": "Another line."})
        assert wrong.status_code == 422, wrong.text
        assert git(checkout, "branch", "--list", "work-item-fixture") == ""
        started = await _branch_start(client, gate, pick=PICK, **_route(proposal))
        assert started.status_code == 200, started.text
        answered = _row(factory_home, proposal.ask_id)
        assert (answered.state, answered.decision, answered.go_recorded_at) == ("answered", "start", None)
        assert _row(factory_home, gate.ask_id).go_proposal_ask_id == proposal.ask_id
        await _launch_writer(client, gate)
    (notice,) = await _proposer_notices(factory_home, project_id=body["project_id"])
    assert notice["body"].endswith(f", build on {item_id}, from your proposal {proposal.ask_id}.")


async def test_a_proposal_closed_while_git_makes_the_branch_leaves_no_branch(
    api, body, factory_home, monkeypatch, tmp_path, add_work_item_project_resources,
):
    """The branch route checks the proposal again after Git: one closed meanwhile removes the new branch, records
    no go, and leaves the hand-off's card open."""
    monkeypatch.setattr(worktrees, "worktree_role_supported", lambda *, flow_agent: flow_agent == "build")
    async with api as client:
        item_id, proposal, gate, checkout = await _code_cards(
            client, body, factory_home, tmp_path, add_work_item_project_resources,
        )
        make_one = work_item_branch._make_one

        def close_then_make(*args, **kwargs):
            with write_transaction(db_uri=factory_home.db_uri) as db:
                withdraw_in_transaction(session=db, row=db.get(AskRow, proposal.ask_id), reason="test")
            return make_one(*args, **kwargs)

        monkeypatch.setattr(work_item_branch, "_make_one", close_then_make)
        refused = await _branch_start(client, gate, pick=PICK, **_route(proposal))
        assert (refused.status_code, refused.json()) == (409, {"error": "ask_changed"}), refused.text
    assert git(checkout, "branch", "--list", "work-item-fixture") == ""
    row = _row(factory_home, gate.ask_id)
    assert (row.state, row.go_recorded_at, row.go_proposal_ask_id) == ("open", None, None)
    assert get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=item_id).branch is None


async def test_a_start_auto_declines_is_refused_before_git_makes_the_branch(
    api, body, factory_home, monkeypatch, tmp_path, add_work_item_project_resources,
):
    """A Start marked ``by_auto`` on an ask Auto doesn't start is refused before the branch route touches Git, and
    the same Start as a click makes the branch."""
    monkeypatch.setattr(worktrees, "worktree_role_supported", lambda *, flow_agent: flow_agent == "build")
    async with api as client:
        item_id, _, gate, checkout = await _code_cards(
            client, body, factory_home, tmp_path, add_work_item_project_resources,
        )
        create = work_item_branch.create_repository_branches
        git_runs = []

        def counted(**kwargs):
            git_runs.append(kwargs["branch"])
            return create(**kwargs)

        monkeypatch.setattr(work_item_branch, "create_repository_branches", counted)
        declined = await _branch_start(client, gate, pick=PICK, by_auto=True)
        assert (declined.status_code, declined.json()) == (409, {"error": "auto_declined"}), declined.text
        assert git_runs == []
        assert git(checkout, "branch", "--list", "work-item-fixture") == ""
        row = _row(factory_home, gate.ask_id)
        assert (row.state, row.go_recorded_at) == ("open", None)
        assert get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=item_id).branch is None
        clicked = await _branch_start(client, gate, pick=PICK)
        assert clicked.status_code == 200, clicked.text
        assert git_runs == ["work-item-fixture"]


async def test_exit_before_spawn_registration_recovers_the_new_role_once(api, body, factory_home):
    async with api as client:
        item_id, _ = await _start_item(client, body, "general")
        await _gate(client, item_id)
        gate = _only_card(factory_home)
        assert (await _answer(client, gate, "start", pick=PICK)).status_code == 200
        sid = await _launch(client, gate.ask_id, confirm=False)
        exit_receipt = await client.post(HOSTED_TAB_EXIT_PATH.format(session_id=sid), headers=DESKTOP,
                                         json={"quitting": False, "exit_code": 1, "pid": 1234})
        assert exit_receipt.status_code == 204, exit_receipt.text
        assert read_factory_state(db_uri=factory_home.db_uri).open_asks == []
        await _spawn(client, sid)
        recovery = _only_card(factory_home)
        assert (recovery.handoff.kind, recovery.session_id) == ("ended", sid)
        await _spawn(client, sid)
        assert _only_card(factory_home).ask_id == recovery.ask_id


async def test_a_run_again_of_an_update_agent_updates_the_same_page(api, body, factory_home):
    page_id = test_start_box._page(home=factory_home, project_id=body["project_id"])
    async with api as client:
        posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={
            **test_start_box._naming(body, page_id), "work_kind": "small_fix",
        })
        assert posted.status_code == 201, posted.text
        item_id = posted.json()["id"]
        first = await _launch(client, posted.json()["proposal_ask_id"])
        assert (await client.post(SESSION_END_PATH.format(session_id=first), headers=DESKTOP)).status_code == 204
        ended = _only_card(factory_home)
        # The first agent saved nothing, so its hand-off says no report was written.
        assert (ended.handoff.kind, ended.session_id, ended.handoff.report_written) == ("ended", first, False)
        assert (await _answer(client, ended, "rerun")).status_code == 200
        rerun = _only_card(factory_home)
        assert (rerun.proposal.flow_agent, rerun.handoff.redo_of) == ("start_work", first)
        # The run again's start line sends it to the same page, as the first agent's did.
        assert rerun.proposal.start_line.endswith(
            f"and follow them. Then update Library page {page_id}: read it with library_read, "
            "and save a new version with library_write, its page_id and the base_version you read. "
            "Open the draft's sign-off with step_done(agent_step=\"sign_off\", summary=<draft>), as start-work says. "
            "Omit next and end your turn. Cowork saves the draft as the work item's User story and opens the next "
            "prompt when the person signs off."
        )
        assert (await _answer(client, rerun, "start", pick=PICK)).status_code == 200
        second = await _launch(client, rerun.ask_id)

        records = [read_session_record(db_uri=factory_home.db_uri, session_id=sid) for sid in (first, second)]
        assert [(record.started_by, record.update_page_id, record.attempt, record.redo_of, record.work_item_id,
                 record.work_kind, record.flow_step) for record in records] == [
            ("library_update", page_id, 1, None, item_id, "small_fix", "start_work"),
            ("library_update", page_id, 2, first, item_id, "small_fix", "start_work"),
        ]
        saved = library.write_page(
            db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=body["project_id"], session_id=second,
            flow_agent="start_work", harness="claude_code", work_item_id=item_id, kind="findings", title="Clock test",
            markdown="The clock drifts by 2 s.\n", page_id=page_id, base_version=1, summary="Add the drift",
        )
        assert (saved.page_id, saved.version) == (page_id, 2)
        page = factory_home.rows(sql="SELECT writer_session_id, head_version FROM library_pages WHERE page_id = ?",
                                 parameters=(page_id,))
        assert page == [("writer", 2)]
        # The version it saved is its report and its newest findings page, though the page keeps its writer.
        latest = {sid: latest_findings_page_id(db_uri=factory_home.db_uri, user_id=OWNER,
                                               project_id=body["project_id"], session_id=sid) for sid in (first, second)}
        assert latest == {first: None, second: page_id}
        assert (await client.post(SESSION_END_PATH.format(session_id=second), headers=DESKTOP)).status_code == 204
        ended = _only_card(factory_home)
        assert (ended.handoff.kind, ended.session_id, ended.handoff.report_written) == ("ended", second, True)


@pytest.mark.parametrize(("kind", "role"), [("small_fix", "build"), ("debug", "debug")])
async def test_refusal_and_two_consecutive_redos_then_a_fresh_review(
    api, body, factory_home, kind, role, tmp_path, add_work_item_project_resources,
):
    async with api as client:
        item_id, first = await _start_item(client, body, kind)
        await _gate(client, item_id)
        card = _only_card(factory_home)
        refused = await _answer(client, card, "start", pick=PICK)
        assert (refused.status_code, refused.json()) == (409, {"reason": "branch_required"})
        assert _only_card(factory_home).opened_seq == card.opened_seq
        item = get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=item_id)
        assert (item.flow_step, item.session_ids) == ("start_work", [first])

        missing = await _branch_start(client, card, pick=PICK)
        assert (missing.status_code, missing.json()) == (409, {"error": "no_repository"})
        checkout = make_repository(tmp_path, "parser")
        add_work_item_project_resources(RepositoryResource(
            id="parser", name="parser", source_url="https://github.com/example/parser",
            local_path=str(checkout), default_branch="staging",
        ))
        assert (await _answer(client, card, "start", pick=PICK)).json() == {"reason": "branch_required"}
        assert (await _branch_start(client, card, pick=PICK, opened_seq=card.opened_seq - 1)).status_code == 409
        assert git(checkout, "branch", "--list", "work-item-fixture") == ""
        assert (await _branch_start(client, card, pick=PICK)).status_code == 200
        writer = await _launch_writer(client, card)
        assert (await client.post(SESSION_END_PATH.format(session_id=writer), headers=DESKTOP)).status_code == 204
        await _release(client, writer)
        ended = _only_card(factory_home)
        assert ended.handoff.kind == "ended"
        assert (await _answer(client, ended, "rerun")).status_code == 200
        rerun = _only_card(factory_home)
        assert (rerun.proposal.flow_agent, rerun.handoff.redo_of) == (role, writer)
        assert (await _branch_start(client, rerun, pick=PICK)).status_code == 200
        second = await _launch_writer(client, rerun)
        await _gate(client, item_id, "sign_off")
        sign_off = _only_card(factory_home)
        assert (await _answer(client, sign_off, "send_back")).status_code == 422
        assert (await _answer(client, sign_off, "send_back", note="  ")).status_code == 422
        note = "x" * 3999 + "🧪"
        assert (await _answer(client, sign_off, "send_back", note=note + "!")).status_code == 422
        assert _only_card(factory_home).ask_id == sign_off.ask_id
        assert (await _answer(client, sign_off, "send_back", note=note)).status_code == 200
        redo = _only_card(factory_home)
        assert redo.handoff.redo_of == second and redo.proposal.start_line.endswith(note)
        assert (await _branch_start(client, redo, pick=PICK)).status_code == 200
        failed = await _launch(client, redo.ask_id, confirm=False)
        failure = await client.post(LAUNCH_FAILED_PATH.format(session_id=failed), headers=DESKTOP,
                                    json={"reason": "spawn_failed"})
        assert failure.status_code == 204, failure.text
        assert (await _answer(client, _only_card(factory_home), "not_now")).status_code == 200
        await _gate(client, item_id, "sign_off")
        assert (await _answer(client, _only_card(factory_home), "send_back", note=note)).status_code == 200
        redo = _only_card(factory_home)
        assert redo.handoff.redo_of == second
        assert (await _branch_start(client, redo, pick=PICK)).status_code == 200
        await _release(client, second)
        third = await _launch_writer(client, redo)
        await _gate(client, item_id, "sign_off")
        assert (await _answer(client, _only_card(factory_home), "sign_off")).status_code == 200
        await _gate(client, item_id)
        review_gate = _only_card(factory_home)
        assert review_gate.proposal.flow_agent == "review"
        assert (await _answer(client, review_gate, "start", pick=PICK)).status_code == 200
        await _release(client, third)
        review = await _launch_writer(client, review_gate)
        await _gate(client, item_id, "sign_off")
        assert (await _answer(client, _only_card(factory_home), "send_back", note=note)).status_code == 200
        from_review = _only_card(factory_home)
        assert (from_review.proposal.flow_agent, from_review.handoff.redo_of) == (role, third)

    records = [read_session_record(db_uri=factory_home.db_uri, session_id=sid) for sid in (writer, second, third, review)]
    # The ended card's Rerun opens the window's own ask, so its go records the user. So do a Send back, the
    # person's own call too, and the gate's ask that starts Review: the writer's Sign off opens no successor while
    # its draft PR is due (handoffs.sign_off_successor).
    assert [(record.started_by, record.attempt, record.redo_of) for record in records] == [
        ("flow_step", 1, None), ("user", 2, writer), ("user", 3, second), ("user", 1, None),
    ]


async def _debug_card_on_two_repositories(client, body, home, tmp_path, add_resources):
    """A debug work item on two repositories that the person picked, Debug's open card, and the two checkouts."""
    item_id, _ = await _start_item(client, body, "debug")
    await _gate(client, item_id)
    checkouts = [make_repository(tmp_path, name) for name in ("parser", "client")]
    add_resources(*(RepositoryResource(
        id=repo.name, name=repo.name, source_url=f"https://github.com/example/{repo.name}",
        local_path=str(repo), default_branch="staging",
    ) for repo in checkouts))
    selected = await _select_repositories(client, item_id, *(repo.name for repo in checkouts))
    assert selected.status_code == 200, selected.text
    return item_id, _only_card(home), checkouts


async def _select_repositories(client, item_id, *names):
    return await client.patch(f"{FACTORY_WORK_ITEMS_PATH}/{item_id}", headers=START,
                              json={"repositories": [{"resource_id": name} for name in names]})


async def test_partial_branch_creation_keeps_the_hand_off_open_and_resumes_only_missing_refs(
    api, body, factory_home, tmp_path, add_work_item_project_resources, monkeypatch,
):
    async with api as client:
        item_id, card, checkouts = await _debug_card_on_two_repositories(
            client, body, factory_home, tmp_path, add_work_item_project_resources,
        )
        make_one = work_item_branch._make_one
        calls = []
        def fail_second(repo, *, name, start):
            calls.append(repo.checkout.repository.resource_id)
            if len(calls) == 2:
                raise work_item_branch.GitFailed([work_item_branch.GitFailure(
                    resource_id=calls[-1], repo=calls[-1], git="fixture failure",
                )])
            return make_one(repo, name=name, start=start)
        monkeypatch.setattr(work_item_branch, "_make_one", fail_second)
        refused = await _branch_start(client, card, pick=PICK)
        assert (refused.status_code, refused.json()["error"]) == (503, "git_failed")
        assert _only_card(factory_home).opened_seq == card.opened_seq
        assert sum(bool(git(repo, "branch", "--list", "work-item-fixture")) for repo in checkouts) == 1
        retry = await _branch_start(client, card, pick=PICK)
        assert retry.status_code == 200, retry.text
        assert len(calls) == 3 and calls[0] != calls[1] == calls[2]
        assert all(git(repo, "branch", "--list", "work-item-fixture") for repo in checkouts)
        assert read_factory_state(db_uri=factory_home.db_uri).open_asks == []


async def test_a_retry_without_the_repository_that_failed_records_the_go_and_starts(
    api, body, factory_home, tmp_path, add_work_item_project_resources, monkeypatch,
):
    """A start that made the branch in one repository only goes on without the other: the person takes it off, and the
    retry finds nothing left to make, records the go and launches the agent in the repository that has the branch."""
    async with api as client:
        item_id, card, checkouts = await _debug_card_on_two_repositories(
            client, body, factory_home, tmp_path, add_work_item_project_resources,
        )
        make_one = work_item_branch._make_one

        def fail_second(repo, *, name, start):
            repository = repo.checkout.repository
            if repository.resource_id == "client":
                raise work_item_branch.GitFailed([work_item_branch.GitFailure(
                    resource_id=repository.resource_id, repo=repository.repo, git="fixture failure",
                )])
            return make_one(repo, name=name, start=start)

        monkeypatch.setattr(work_item_branch, "_make_one", fail_second)
        assert (await _branch_start(client, card, pick=PICK)).status_code == 503
        assert (await _select_repositories(client, item_id, "client")).json() == {"error": "repositories_fixed"}

        removed = await _select_repositories(client, item_id, "parser")
        assert removed.status_code == 200, removed.text
        fresh = _only_card(factory_home)
        assert fresh.opened_seq != card.opened_seq
        assert [repository.resource_id for repository in fresh.proposal.repositories] == ["parser"]
        assert (await _branch_start(client, card, pick=PICK)).status_code == 409

        def no_git(*_, **__):
            raise AssertionError("the retry has no branch left to make")

        monkeypatch.setattr(work_item_branch._Git, "run", no_git)
        retried = await _branch_start(client, fresh, pick=PICK)
        assert retried.status_code == 200, retried.text
        assert [(entry["resource_id"], entry["state"]) for entry in retried.json()["repositories"]] == [("parser", "own")]
        with read_transaction(db_uri=factory_home.db_uri) as db:
            row = db.get(AskRow, fresh.ask_id)
            assert (row.state, row.decision, row.go_recorded_at is not None) == ("answered", "start", True)
        await _launch(client, fresh.ask_id, confirm=False)
    assert not git(checkouts[1], "branch", "--list", "work-item-fixture")


async def test_an_opening_a_launch_claimed_keeps_a_repository_without_the_branch(
    api, body, factory_home, tmp_path, add_work_item_project_resources,
):
    async with api as client:
        item_id, card, _ = await _debug_card_on_two_repositories(
            client, body, factory_home, tmp_path, add_work_item_project_resources,
        )
        assert (await _branch_start(client, card, pick=PICK)).status_code == 200
        await _launch(client, card.ask_id, confirm=False)
        # Leave one repository without its branch, as one added while the launch prepares the folders.
        with write_transaction(db_uri=factory_home.db_uri) as db:
            row = db.exec(select(FactoryWorkItemRepositoryRow).where(
                FactoryWorkItemRepositoryRow.work_item_id == item_id, FactoryWorkItemRepositoryRow.resource_id == "client",
            )).one()
            row.branch_created_at = None
            db.add(row)
        refused = await _select_repositories(client, item_id, "parser")
        assert (refused.status_code, refused.json()) == (409, {"error": "repositories_fixed"})


@pytest.mark.parametrize("pick", [PICK, {"harness": "codex_engine", "model": "gpt", "effort": None, "ultracode": False}])
async def test_only_the_winning_writer_click_can_create_a_branch(
    api, body, factory_home, tmp_path, add_work_item_project_resources, pick,
):
    checkout = make_repository(tmp_path, "parser")
    add_work_item_project_resources(RepositoryResource(
        id="parser", name="parser", source_url="https://github.com/example/parser",
        local_path=str(checkout), default_branch="staging",
    ))
    async with api as client:
        item_id, _ = await _start_item(client, body, "feature")
        await _gate(client, item_id)
        card = _only_card(factory_home)
        async def start(name, **fields):
            return await _branch_start(client, card, name=name, pick=pick, **fields)

        assert (await start("no-identity", headers=BEARER)).status_code == 403
        assert (await start("no-generation", opened_seq=card.opened_seq - 1)).status_code == 409
        assert (await _answer(client, card, "not_now")).status_code == 200
        assert (await start("declined")).status_code == 409
        assert set(git(checkout, "branch", "--format=%(refname:short)").splitlines()) == {"main", "staging"}

        await _gate(client, item_id)
        card = _only_card(factory_home)
        double = await asyncio.gather(start("first-window", start_line="First edit"), start("second-window", start_line="Second edit"))
        assert sorted(response.status_code for response in double) == [200, 409]
        index = next(i for i, response in enumerate(double) if response.status_code == 200)
        winner = ("first-window", "second-window")[index]
        assert set(git(checkout, "branch", "--format=%(refname:short)").splitlines()) == {"main", "staging", winner}
        item = get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=item_id)
        assert item.branch == winner and all(repo.branch_created_at for repo in item.repositories)
        events = test_start_box._events(home=factory_home)
        assert [event.kind for event in events[-2:]] == ["work_item.changed", "ask.answered"]
        recovered = (await client.get(f"{FACTORY_WORK_ITEMS_PATH}/{item_id}/launch-opening", headers=START)).json()
        assert (recovered["state"], recovered["ask_id"], recovered["start_line"]) == ("approved", card.ask_id, ("First edit", "Second edit")[index])


async def test_ask_in_the_inbox_starts_a_claude_code_hand_off_in_its_default_permission_mode(api, body, factory_home):
    """A next-agent card's Ask in the Inbox records Claude Code's ``default`` mode, and its launch passes it. A
    Codex engine mode on a Claude Code pick is refused."""
    async with api as client:
        item_id, _ = await _start_item(client, body, "general")
        ask_id = await _gate(client, item_id)
        card = _only_card(factory_home)
        refused = await _answer(client, card, "start", pick={**PICK, "engine_permission_mode": "supervised"})
        assert refused.status_code == 422
        pick = {**PICK, "ask_first": True}
        assert (await _answer(client, card, "start", pick=pick)).status_code == 200
        opening = (await client.get(f"{FACTORY_WORK_ITEMS_PATH}/{item_id}/launch-opening", headers=START,
                                    params={"ask_id": ask_id})).json()
        assert (opening["state"], opening["pick"]) == ("approved", {**pick, "harness": "claude_code"})
        launch = await check(client, session_id=str(uuid4()), ask_id=ask_id, expected_opened_seq=card.opened_seq)
        assert launch.status_code == 200, launch.text
        assert (launch.json()["flow_agent"], launch.json()["permission_mode"]) == ("answer", "default")


async def test_a_start_work_redo_reads_the_note_and_needs_its_own_sign_off(api, body, factory_home):
    db_uri = factory_home.db_uri
    async with api as client:
        item_id, first = await _start_item(client, body, "docs")
        item = get_work_item(db_uri=db_uri, owner_user_id=OWNER, work_item_id=item_id)
        draft = _submit_draft(db_uri=db_uri, item=item, sid=first, draft="Write a guide")
        note = "Name the audience in the first line."
        assert (await _answer(client, draft, "send_back", note=note)).status_code == 200
        redo = _only_card(factory_home)
        assert (redo.handoff.redo_of, redo.summary) == (first, draft.summary)
        assert (await _answer(client, redo, "start", pick=PICK)).status_code == 200
        second = await _launch(client, redo.ask_id)
        updated = get_work_item(db_uri=db_uri, owner_user_id=OWNER, work_item_id=item_id)
        assert second != first and updated.prompts[-1].text.endswith(note)
        refused = await client.post(f"{FACTORY_WORK_ITEMS_PATH}/{item_id}/gate", headers=START)
        assert refused.status_code == 409 and refused.json()["detail"] == "sign_off_required"
        revised = _submit_draft(db_uri=db_uri, item=updated, sid=second, draft="For admins: write a guide")
        assert (revised.session_id, revised.state) == (second, "open")
        assert draft.ask_id != revised.ask_id and (await _answer(client, draft, "sign_off")).status_code == 409
        assert (await _answer(client, revised, "sign_off")).status_code == 200
        successor = _only_card(factory_home)
        assert (successor.proposal.flow_agent, successor.summary) == ("build", "The signed plan is version 2 of the User story.")


async def test_a_signed_off_draft_can_advance_after_its_process_exits(api, body, factory_home):
    db_uri = factory_home.db_uri
    async with api as client:
        item_id, first = await _start_item(client, body, "general")
        item = get_work_item(db_uri=db_uri, owner_user_id=OWNER, work_item_id=item_id)
        draft = _submit_draft(db_uri=db_uri, item=item, sid=first, draft="Answer the open question")
        exited = await client.post(HOSTED_TAB_EXIT_PATH.format(session_id=first), headers=DESKTOP,
                                   json={"quitting": False, "exit_code": 0, "pid": 1234})
        assert exited.status_code == 204, exited.text
        assert _only_card(factory_home).ask_id == draft.ask_id
        assert (await _answer(client, draft, "sign_off")).status_code == 200
        successor = _only_card(factory_home)
        assert (successor.proposal.flow_agent, successor.summary) == ("answer", "The signed plan is version 2 of the User story.")
        assert (await _answer(client, successor, "start", pick=PICK)).status_code == 200
        await _launch(client, successor.ask_id)


async def test_a_legacy_clicked_but_unused_handoff_cannot_launch_and_accepts_a_real_draft(api, body, factory_home):
    from cowork.factory.go_records import GoPick, record_go
    from cowork.factory.handoffs import open_next_in_transaction

    db_uri = factory_home.db_uri
    async with api as client:
        item_id, first = await _start_item(client, body, "general")
        item = get_work_item(db_uri=db_uri, owner_user_id=OWNER, work_item_id=item_id)
        with write_transaction(db_uri=db_uri) as db:
            legacy = open_next_in_transaction(session=db, item=item, subject_session_id=first,
                                              next_agent="answer", summary="Previously queued")
        pick = GoPick(flow_agent="answer", harness="claude_code", launch_mode="own_login", mode="manual")
        record_go(db_uri=db_uri, ask_id=legacy.ask_id, pick=pick, start_line="Answer now", go_by="click")
        refused = await check(client, session_id=str(uuid4()), ask_id=legacy.ask_id)
        assert refused.status_code == 409 and refused.json()["detail"] == "go_changed"
        draft = _submit_draft(db_uri=db_uri, item=item, sid=first, draft="Ready to answer")
        assert _row(factory_home, legacy.ask_id).state == "withdrawn"
        assert (await _answer(client, draft, "sign_off")).status_code == 200
        successor = _only_card(factory_home)
        assert successor.ask_id != legacy.ask_id and successor.summary == "The signed plan is version 2 of the User story."
        assert (await check(client, session_id=str(uuid4()), ask_id=legacy.ask_id)).status_code == 404
        assert (await _answer(client, successor, "start", pick=PICK)).status_code == 200
        await _launch(client, successor.ask_id)


async def test_a_legacy_first_go_names_each_work_items_own_first_session(api, body, factory_home):
    """Earlier stores recorded the first go only on the work item, with no used go on its ask. Each item's role
    then falls back to the first session its own row records, never to another item's."""
    db_uri = factory_home.db_uri
    async with api as client:
        starts = [await _start_item(client, {**body, "request_id": str(uuid4())}, "general") for _ in range(2)]
        for item_id, _first in starts:
            (ask_id,), = factory_home.rows(sql="SELECT ask_id FROM asks WHERE work_item_id = ? AND kind = 'next_agent'",
                                           parameters=(item_id,))
            _rewrite(factory_home, ask_id, go_used_at=None)
        for item_id, first in starts:
            item = get_work_item(db_uri=db_uri, owner_user_id=OWNER, work_item_id=item_id)
            with read_transaction(db_uri=db_uri) as db:
                assert current_flow_session(session=db, item=item) == first


async def test_ending_unsigned_start_work_offers_only_a_new_start_work_attempt(api, body, factory_home):
    async with api as client:
        item_id, first = await _start_item(client, body, "general")
        ended = await client.post(SESSION_END_PATH.format(session_id=first), headers=DESKTOP)
        assert ended.status_code == 204, ended.text
        recovery = _only_card(factory_home)
        assert recovery.handoff.kind == "ended" and recovery.proposal is None
        assert (await _answer(client, recovery, "start")).status_code == 409
        assert (await _answer(client, recovery, "rerun")).status_code == 200
        fresh = _only_card(factory_home)
        assert fresh.proposal.flow_agent == "start_work" and fresh.handoff.redo_of == first
        assert fresh.work_item_id == item_id



@pytest.mark.parametrize("cancel", ["spawn_failed", "end_agent"])
async def test_checkout_edits_invalidate_the_opening_and_pending_spawn_keeps_its_selection(
    api, body, factory_home, add_work_item_project_resources, cancel,
):
    async with api as client:
        item, first = await _start_item(client, body, "general")
        await _gate(client, item)
        old = _only_card(factory_home)
        add_work_item_project_resources(RepositoryResource(
            id="repo", name="Example", source_url="https://github.com/example/repo", default_branch="main",
        ))
        url = f"{FACTORY_WORK_ITEMS_PATH}/{item}"
        async def change(base):
            return await client.patch(url, headers=START, json={"repositories": [{"resource_id": "repo", "base_branch": base}]})

        assert (await change("main")).status_code == 200
        fresh = _only_card(factory_home)
        assert fresh.opened_seq != old.opened_seq and fresh.proposal.repositories[0].base_branch == "main"
        assert (await _answer(client, old, "start", pick=PICK)).status_code == 409
        assert (await _answer(client, fresh, "start", pick=PICK)).status_code == 200
        assert (await change("release")).status_code == 200
        updated = _only_card(factory_home)
        assert updated.proposal.repositories[0].base_branch == "release"
        assert (await _answer(client, updated, "start", pick=PICK)).status_code == 200
        sid = await _launch(client, updated.ask_id, confirm=False)
        assert (await change("main")).status_code == 409
        if cancel == "end_agent":
            result = await client.post(SESSION_END_PATH.format(session_id=sid), headers=DESKTOP)
        else:
            result = await client.post(LAUNCH_FAILED_PATH.format(session_id=sid), headers=DESKTOP,
                                       json={"reason": "spawn_failed"})
        assert result.status_code == 204, result.text
        assert _only_card(factory_home).handoff.kind == "next"
        current = get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=item)
        assert (current.flow_step, current.session_ids) == ("start_work", [first])
        # Setup recorded this launch against the verified hand-off before spawn could join it.
        dropped = (await client.post(url + "/drop", headers=START, json={})).json()
        if dropped["needs_confirm"]:
            dropped = (await client.post(url + "/drop", headers=START, json={
                "confirm": True, "confirmation_token": dropped["confirmation_token"],
            })).json()
        assert dropped["dropped"] and read_session_record(db_uri=factory_home.db_uri, session_id=sid).outcome == "abandoned"
        assert (await client.post(url + "/reopen", headers=START)).status_code == 200
        assert read_session_record(db_uri=factory_home.db_uri, session_id=sid).outcome == "open"


def _set_state(home, session_id, state, *, background_tasks=0):
    from datetime import UTC, datetime

    from cowork.factory.models import FactorySessionRow
    from cowork.factory.write_path import write_transaction

    with write_transaction(db_uri=home.db_uri) as db:
        row = db.get(FactorySessionRow, session_id)
        row.projection = {**row.projection, "state": state, "state_since": datetime.now(UTC).isoformat(),
                          "background_tasks": background_tasks}


async def test_review_takes_over_an_idle_hosted_build_which_must_reclaim_the_folder(
    api, body, factory_home, tmp_path, add_work_item_project_resources,
):
    from types import SimpleNamespace

    from cowork.factory import ask_hunks
    from cowork.factory.models import FactoryHostedTab, FactoryWorkItemRow
    from cowork.factory.write_path import read_transaction, write_transaction

    checkout = make_repository(tmp_path, "parser")
    add_work_item_project_resources(RepositoryResource(
        id="parser", name="parser", source_url="https://github.com/example/parser",
        local_path=str(checkout), default_branch="staging",
    ))
    route = "/api/v1/factory/worktrees"
    async with api as client:
        item_id, _ = await _start_item(client, body, "feature")
        await _gate(client, item_id)
        card = _only_card(factory_home)
        assert (await _branch_start(client, card, pick=PICK)).status_code == 200
        build = await _launch_writer(client, card)
        await _gate(client, item_id, "sign_off")
        assert (await _answer(client, _only_card(factory_home), "sign_off")).status_code == 200
        await _gate(client, item_id)
        review_card = _only_card(factory_home)
        assert review_card.proposal.flow_agent == "review"
        opening = {"work_item_id": item_id, "flow_agent": "review", "ask_id": review_card.ask_id,
                   "opened_seq": review_card.opened_seq}

        _set_state(factory_home, build, "working")
        busy = (await client.post(f"{route}/preview", headers=WINDOW, json=opening)).json()
        assert (busy["holder_session_id"], busy["holder_busy"]) == (build, True) and busy["held_by"]
        # An agent that an app quit left interrupted, or that failed, is between turns.
        for state in ("interrupted", "failed"):
            _set_state(factory_home, build, state)
            assert not (await client.post(f"{route}/preview", headers=WINDOW, json=opening)).json()["holder_busy"]
        _set_state(factory_home, build, "idle", background_tasks=1)
        idle = (await client.post(f"{route}/preview", headers=WINDOW, json=opening)).json()
        assert (idle["holder_busy"], idle["holder_background"]) == (False, True) and idle["holder_state_since"]

        assert (await _answer(client, review_card, "start", pick=PICK)).status_code == 200
        review = await _launch(client, review_card.ask_id, confirm=False)
        stale = await client.post(route, headers=WINDOW, json={
            **opening, "session_id": review, "expected_holder_session_id": None, "env": {},
        })
        assert stale.status_code == 409
        assert stale.json() == {"error": "worktree_held", "held_by": idle["held_by"], "holder_session_id": build}
        taken = await client.post(route, headers=WINDOW, json={
            **opening, "session_id": review, "expected_holder_session_id": build, "env": {},
        })
        assert taken.status_code == 200, taken.text
        # Review's go took the folders, so the sidecar asked for Build's Stop, which Activity reads as "Build stopped".
        # Idle, Build stopped at once, so its stopped event keeps the window's source, as any Stop that took at once.
        stops = [(row.kind, row.source) for row in events_after(db_uri=factory_home.db_uri, after=0)
                 if row.session_id == build and row.kind in {"stop.requested", "stopped"}]
        assert stops == [("stop.requested", "sidecar"), ("stopped", "window")]
        await _spawn(client, review, folders=taken.json()["worktrees"])

        authority = (await client.get(f"{route}/authority/{build}", headers=WINDOW)).json()
        assert authority["authorized"] is False and authority["holder_session_id"] == review
        # Review is still starting, so Build's reclaim names it.
        refused = await client.post(f"{route}/reacquire", headers=WINDOW,
                                    json={"session_id": build, "expected_holder_session_id": review})
        assert refused.status_code == 409 and refused.json()["error"] == "worktree_held"
        _set_state(factory_home, review, "idle")
        reclaimed = await client.post(f"{route}/reacquire", headers=WINDOW,
                                      json={"session_id": build, "expected_holder_session_id": review})
        assert reclaimed.status_code == 200, reclaimed.text
        assert (await client.get(f"{route}/authority/{build}", headers=WINDOW)).json()["authorized"]

        # A hosted writer's question names its repository, not its folder.
        with read_transaction(db_uri=factory_home.db_uri) as db:
            hosted = db.get(FactoryHostedTab, build)
            ask = SimpleNamespace(session_id=build, user_id=OWNER, project_id=hosted.project_id, work_item_id=item_id,
                                  harness=hosted.harness)
            roots = ask_hunks._hosted_roots(db, ask, hosted.launch_seq)
        assert set(roots.repositories.values()) == {"example/parser"}

        with write_transaction(db_uri=factory_home.db_uri) as db:
            db.get(FactoryWorkItemRow, item_id).state = "done"
        _set_state(factory_home, build, "stopped")
        _set_state(factory_home, review, "idle")
        closed = await client.post(f"{route}/reacquire", headers=WINDOW,
                                   json={"session_id": review, "expected_holder_session_id": build})
        assert (closed.status_code, closed.json()["error"]) == (409, "worktree_not_available")

    record = read_session_record(db_uri=factory_home.db_uri, session_id=build)
    assert [entry.repo for entry in record.confirmed_worktrees] == ["example/parser", "example/parser"]


def _projection_fields(home, session_id, **fields):
    from cowork.factory.models import FactorySessionRow
    from cowork.factory.write_path import write_transaction

    with write_transaction(db_uri=home.db_uri) as db:
        row = db.get(FactorySessionRow, session_id)
        row.projection = {**row.projection, **fields}


async def test_resume_refuses_an_engine_writer_whose_records_were_deleted_and_leaves_the_holder_alone(
    api, body, factory_home, tmp_path, add_work_item_project_resources,
):
    """Code refuses every turn of a Codex · MindsHub agent whose records were deleted, so taking its branch back
    refuses too, with the same code, before it stops the idle agent that holds the branch now. That agent stays
    idle and keeps the branch. A Claude Code agent whose records were deleted still resumes its own transcript, so
    it takes the branch back."""
    from cowork.factory.models import FactorySessionRow
    from cowork.factory.session_state import SessionProjection
    from cowork.factory.write_path import read_transaction

    def state(session_id):
        with read_transaction(db_uri=factory_home.db_uri) as db:
            return SessionProjection.model_validate(db.get(FactorySessionRow, session_id).projection).state

    checkout = make_repository(tmp_path, "parser")
    add_work_item_project_resources(RepositoryResource(
        id="parser", name="parser", source_url="https://github.com/example/parser",
        local_path=str(checkout), default_branch="staging",
    ))
    route = "/api/v1/factory/worktrees"
    async with api as client:
        item_id, _ = await _start_item(client, body, "feature")
        await _gate(client, item_id)
        card = _only_card(factory_home)
        assert (await _branch_start(client, card, pick=PICK)).status_code == 200
        build = await _launch_writer(client, card)
        await _gate(client, item_id, "sign_off")
        assert (await _answer(client, _only_card(factory_home), "sign_off")).status_code == 200
        await _gate(client, item_id)
        review_card = _only_card(factory_home)
        _set_state(factory_home, build, "idle")
        assert (await _answer(client, review_card, "start", pick=PICK)).status_code == 200
        review = await _launch(client, review_card.ask_id, confirm=False)
        taken = await client.post(route, headers=WINDOW, json={
            "work_item_id": item_id, "flow_agent": "review", "ask_id": review_card.ask_id,
            "opened_seq": review_card.opened_seq, "session_id": review, "expected_holder_session_id": build, "env": {},
        })
        assert taken.status_code == 200, taken.text
        await _spawn(client, review, folders=taken.json()["worktrees"])
        _set_state(factory_home, review, "idle")
        assert state(build) == "stopped"
        _projection_fields(factory_home, build, harness="codex_engine", records_deleted=True)

        refused = await client.post(f"{route}/reacquire", headers=WINDOW,
                                    json={"session_id": build, "expected_holder_session_id": review})

        assert (refused.status_code, refused.headers.get("X-MindsHub-Error-Code")) == (409, "records_deleted")
        assert state(review) == "idle"
        assert (await client.get(f"{route}/authority/{review}", headers=WINDOW)).json()["authorized"]

        _projection_fields(factory_home, build, harness="claude_code")
        back = await client.post(f"{route}/reacquire", headers=WINDOW,
                                 json={"session_id": build, "expected_holder_session_id": review})
        assert back.status_code == 200, back.text
        assert state(review) == "stopped"


async def test_a_writer_in_a_project_whose_folders_have_no_remote_is_told_why(
    api, body, factory_home, tmp_path, add_work_item_project_resources,
):
    from cowork.coding.project_models import LocalFolderResource

    folder = tmp_path / "notes"
    folder.mkdir()
    add_work_item_project_resources(LocalFolderResource(id="notes", name="notes", path=str(folder), computer_id="this-mac"))
    async with api as client:
        item_id, _ = await _start_item(client, body, "feature")
        await _gate(client, item_id)
        refused = await _branch_start(client, _only_card(factory_home), pick=PICK)
    assert (refused.status_code, refused.json()) == (409, {"error": "no_remote_repository"})


async def test_a_failed_start_gives_the_folder_back_to_the_holder_it_stopped(
    api, body, factory_home, tmp_path, add_work_item_project_resources,
):
    checkout = make_repository(tmp_path, "parser")
    add_work_item_project_resources(RepositoryResource(
        id="parser", name="parser", source_url="https://github.com/example/parser",
        local_path=str(checkout), default_branch="staging",
    ))
    route = "/api/v1/factory/worktrees"
    async with api as client:
        item_id, _ = await _start_item(client, body, "feature")
        await _gate(client, item_id)
        card = _only_card(factory_home)
        assert (await _branch_start(client, card, pick=PICK)).status_code == 200
        build = await _launch_writer(client, card)
        await _gate(client, item_id, "sign_off")
        assert (await _answer(client, _only_card(factory_home), "sign_off")).status_code == 200
        await _gate(client, item_id)
        review_card = _only_card(factory_home)
        _set_state(factory_home, build, "idle")
        assert (await _answer(client, review_card, "start", pick=PICK)).status_code == 200
        review = await _launch(client, review_card.ask_id, confirm=False)
        taken = await client.post(route, headers=WINDOW, json={
            "work_item_id": item_id, "flow_agent": "review", "ask_id": review_card.ask_id,
            "opened_seq": review_card.opened_seq, "session_id": review, "expected_holder_session_id": build, "env": {},
        })
        assert taken.status_code == 200, taken.text
        # Review's launch fails, so desktop releases it and gives the folder back to the Build it stopped.
        await _release(client, review)
        back = await client.post(f"{route}/reacquire", headers=WINDOW,
                                 json={"session_id": build, "expected_holder_session_id": None})
        assert back.status_code == 200, back.text
        assert (await client.get(f"{route}/authority/{build}", headers=WINDOW)).json()["authorized"]
