"""A work item started with no kind of work: Start work picks the kind at its sign-off, and the user can change an
agent's pick until the agent after Start work starts."""

from uuid import uuid4

import pytest
from sqlmodel import select

from cowork.factory.contract import FACTORY_WORK_ITEMS_PATH
from cowork.factory.handoffs import KIND_REQUIRED_HINT, START_WORK_KINDS
from cowork.factory.kind_pick_contract import FACTORY_START_PREFILL_PATH
from cowork.factory.models import AskRow, FactoryWorkItemRow, UserDefaultPickRow
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_item_contracts import short_work_item_id
from cowork.factory.work_items import get_work_item, launch_work_item_in_transaction
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory import test_factory_mcp as mcp
from tests.factory import test_start_box as start_box
from tests.factory.test_handoff_answers import _answer, _next_gates
from tests.factory.test_handoffs import asks, end_event, running
from tests.factory.test_launch_go import OWNER, check
from tests.factory.test_start_box import START

caller = mcp.caller
api = start_box.api
body = start_box.body

#: The user's default picks for Claude Code, which a Start with no kind opens on.
DEFAULT = {"model": "claude-opus-5-5", "effort": "high", "ultracode": False}


def _store_default(db_uri):
    with write_transaction(db_uri=db_uri) as db:
        db.add(UserDefaultPickRow(owner_user_id=OWNER, harness="claude_code", **DEFAULT))


def _item(scope):
    return get_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=scope.work_item_id)


async def _patch_kind(web, item_id, kind):
    return await web.patch(f"{FACTORY_WORK_ITEMS_PATH}/{item_id}", headers=START, json={"work_kind": kind})


async def test_a_prefill_with_no_kind_never_reads_a_kinds_row(api, body, factory_home):
    _store_default(factory_home.db_uri)
    async with api as client:
        params = {"project_id": body["project_id"], "harness": "claude_code"}
        no_kind = await client.get(FACTORY_START_PREFILL_PATH, headers=START, params=params)
        small_fix = await client.get(FACTORY_START_PREFILL_PATH, headers=START, params={**params, "work_kind": "small_fix"})
    assert no_kind.status_code == small_fix.status_code == 200, no_kind.text
    assert no_kind.json()["prefill_source"] == "user_default"
    assert {key: no_kind.json()["prefill"][key] for key in DEFAULT} == DEFAULT
    # The shipped rows hold a pick for every kind, so a read that took one would name the table.
    assert small_fix.json()["prefill_source"] == "kind_of_work_table"


async def test_one_start_with_no_kind_starts_one_start_work_that_picks_the_kind(api, body, factory_home):
    _store_default(factory_home.db_uri)
    async with api as client:
        created = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={**body, "work_kind": None})
        assert created.status_code == 201, created.text
        receipt = created.json()
        first = (await client.get(f"{FACTORY_WORK_ITEMS_PATH}/{receipt['id']}/first-start", headers=START)).json()
        assert (first["work_kind"], first["flow_agent"], first["state"]) == (None, "start_work", "approved")
        launch = await check(client, session_id=str(uuid4()), ask_id=receipt["proposal_ask_id"])
        assert launch.status_code == 200, launch.text
    short_id = short_work_item_id(work_item_id=receipt["id"])
    assert launch.json()["start_line"] == (
        f"Start work on work item {short_id}. Read it with work_item_get for {receipt['id']}, load your Factory skills "
        "start-work (in Claude Code, cowork-factory:start-work) and follow them. Then save your findings with "
        "library_write. Pick its kind of work and send it as work_kind with your sign-off."
        f"{start_box.APPROVAL_LINE['small_fix']}"
    )
    assert [skill["name"] for skill in launch.json()["plugin_skills"]] == ["start-work", "findings-format"]
    item = get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=receipt["id"])
    assert (item.state, item.flow_step, item.work_kind, item.work_kind_fixed) == ("in_progress", "start_work", None, False)
    with read_transaction(db_uri=factory_home.db_uri) as db:
        assert len(db.exec(select(AskRow).where(AskRow.work_item_id == receipt["id"])).all()) == 1


async def test_the_sign_off_carries_start_works_pick(caller, factory_work_item_project, api):
    item, scope, _, token, client = running(caller, factory_work_item_project, kind=None)
    draft = {"agent_step": "sign_off", "summary": "Fix the flaky login test"}
    assert await mcp.library_call(client, token, "step_done", **draft) == f"invalid_argument: {KIND_REQUIRED_HINT}"
    refused = await mcp.library_call(client, token, "step_done", **draft, work_kind="pr_review")
    assert refused == f"invalid_argument: {KIND_REQUIRED_HINT}"
    progress = await mcp.library_call(client, token, "step_done", agent_step="draft", work_kind="small_fix")
    assert progress.startswith("invalid_argument:")
    assert asks(scope) == [] and _item(scope).work_kind is None
    work_item = await mcp.library_call(client, token, "work_item_get", work_item_id=item.id)
    assert work_item["gates"] == {"start_work": "ask_me"}

    receipt = await mcp.library_call(client, token, "step_done", **draft, work_kind="small_fix")
    sign_off, = asks(scope)
    assert receipt == {"gate_ask_id": sign_off.ask_id}
    picked = _item(scope)
    assert (picked.work_kind, picked.work_kind_fixed) == ("small_fix", False)
    async with api as web:
        signed = await _answer(web, sign_off, "sign_off")
        assert signed.status_code == 200, signed.text
    following, = _next_gates(scope.db_uri, item.id)
    assert (following.proposal.flow_agent, following.proposal.work_kind) == ("build", "small_fix")
    assert following.proposal.start_line.startswith(f"Build on work item {short_work_item_id(item.id)} (small fix).")


async def test_a_later_pick_never_replaces_the_kind(caller, factory_work_item_project, api):
    item, scope, _, token, client = running(caller, factory_work_item_project, kind=None)
    async with api as web:
        # The user's Change while Start work runs is the first kind to arrive, and it is fixed at once.
        changed = await _patch_kind(web, item.id, "general")
        assert changed.status_code == 200, changed.text
        assert (changed.json()["work_kind"], changed.json()["work_kind_fixed"]) == ("general", True)
        receipt = await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="Answer it",
                                         work_kind="small_fix")
        sign_off, = asks(scope)
        assert receipt == {"gate_ask_id": sign_off.ask_id}
        assert _item(scope).work_kind == "general"
        assert (await _answer(web, sign_off, "sign_off")).status_code == 200
    following, = _next_gates(scope.db_uri, item.id)
    assert following.proposal.flow_agent == "answer"


async def test_a_kind_already_there_ignores_the_pick(caller, factory_work_item_project):
    _, scope, _, token, client = running(caller, factory_work_item_project, kind="docs")
    receipt = await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="Write the guide",
                                     work_kind="small_fix")
    assert "gate_ask_id" in receipt
    assert (_item(scope).work_kind, _item(scope).work_kind_fixed) == ("docs", True)


async def test_a_change_reopens_the_waiting_hand_off_for_the_new_kinds_next_agent(caller, factory_work_item_project, api):
    item, scope, _, token, client = running(caller, factory_work_item_project, kind=None)
    await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="Fix it", work_kind="small_fix")
    sign_off, = asks(scope)
    async with api as web:
        assert (await _answer(web, sign_off, "sign_off")).status_code == 200
        build, = _next_gates(scope.db_uri, item.id)
        assert build.proposal.flow_agent == "build"
        changed = await _patch_kind(web, item.id, "general")
        assert changed.status_code == 200, changed.text
        assert changed.json()["work_kind_fixed"] is True
    answer, = _next_gates(scope.db_uri, item.id)
    assert answer.ask_id == build.ask_id and answer.opened_seq > build.opened_seq
    assert (answer.proposal.flow_agent, answer.proposal.work_kind) == ("answer", "general")
    assert answer.proposal.start_line.startswith(f"Answer on work item {short_work_item_id(item.id)} (general).")


async def test_pr_review_is_refused_once_start_work_started(caller, factory_work_item_project, api):
    item, scope, _, _, _ = running(caller, factory_work_item_project, kind=None)
    async with api as web:
        refused = await _patch_kind(web, item.id, "pr_review")
    assert (refused.status_code, refused.json()) == (409, {"error": "work_kind_fixed"})
    assert _item(scope).work_kind is None


async def test_an_agents_pick_is_fixed_once_the_agent_after_start_work_starts(caller, factory_work_item_project, api):
    item, scope, _, token, client = running(caller, factory_work_item_project, kind=None)
    await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="Fix it", work_kind="small_fix")
    async with api as web:
        # Before the next agent starts, the user's Change replaces the agent's pick.
        assert (await _patch_kind(web, item.id, "docs")).status_code == 200
        with write_transaction(db_uri=scope.db_uri) as db:
            launch_work_item_in_transaction(
                session=db, owner_user_id=scope.user_id, work_item_id=item.id, session_id="build-1", flow_step="build",
                launch_id="build-1", start_line="Build it", mode="manual", advance=True,
            )
        assert (_item(scope).flow_step, _item(scope).work_kind_fixed) == ("build", True)
        refused = await _patch_kind(web, item.id, "general")
    assert (refused.status_code, refused.json()) == (409, {"error": "work_kind_fixed"})
    assert _item(scope).work_kind == "docs"


async def test_a_pick_that_isnt_fixed_still_takes_the_users_change(caller, factory_work_item_project, api):
    item, scope, _, token, client = running(caller, factory_work_item_project, kind=None)
    await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="Fix it", work_kind="small_fix")
    with write_transaction(db_uri=scope.db_uri) as db:
        # Start work running again keeps the pick open to the user's Change.
        launch_work_item_in_transaction(
            session=db, owner_user_id=scope.user_id, work_item_id=item.id, session_id="start-2",
            flow_step="start_work", launch_id="start-2", start_line="Revise it", mode="manual", advance=True,
        )
    assert _item(scope).work_kind_fixed is False
    async with api as web:
        assert (await _patch_kind(web, item.id, "tests")).status_code == 200


async def test_an_ended_start_work_with_no_kind_runs_again(caller, factory_work_item_project, api):
    item, scope, name, _, _ = running(caller, factory_work_item_project, kind=None)
    end_event(scope, name, "end_agent")
    ended, = [ask for ask in read_factory_state(db_uri=scope.db_uri).open_asks if ask.work_item_id == item.id]
    assert ended.handoff.kind == "ended" and ended.proposal is None
    async with api as web:
        # A Change keeps the card's Run again: the next agent waits for a signed-off draft.
        assert (await _patch_kind(web, item.id, "small_fix")).status_code == 200
        rerun = await _answer(web, ended, "rerun")
        assert rerun.status_code == 200, rerun.text
    again, = _next_gates(scope.db_uri, item.id)
    assert again.proposal.flow_agent == "start_work"
    assert again.proposal.start_line.startswith(f"Start work on work item {short_work_item_id(item.id)} (small fix).")


async def test_an_ended_start_work_runs_again_with_no_kind(caller, factory_work_item_project, api):
    item, scope, name, _, _ = running(caller, factory_work_item_project, kind=None)
    end_event(scope, name, "end_agent")
    ended, = [ask for ask in read_factory_state(db_uri=scope.db_uri).open_asks if ask.work_item_id == item.id]
    async with api as web:
        rerun = await _answer(web, ended, "rerun")
        assert rerun.status_code == 200, rerun.text
    again, = _next_gates(scope.db_uri, item.id)
    assert (again.proposal.flow_agent, again.proposal.work_kind) == ("start_work", None)
    assert " Pick its kind of work and send it as work_kind with your sign-off. " in again.proposal.start_line


def test_start_work_picks_every_kind_but_pr_review():
    assert "pr_review" not in START_WORK_KINDS and len(START_WORK_KINDS) == 11


@pytest.mark.parametrize("kind", sorted(START_WORK_KINDS))
async def test_each_kind_start_work_may_pick_opens_its_next_agent(caller, factory_work_item_project, api, kind):
    from cowork.factory.handoffs import following_agent

    item, scope, _, token, client = running(caller, factory_work_item_project, kind=None)
    await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="Do it", work_kind=kind)
    sign_off, = asks(scope)
    async with api as web:
        assert (await _answer(web, sign_off, "sign_off")).status_code == 200
    following, = _next_gates(scope.db_uri, item.id)
    assert following.proposal.flow_agent == following_agent(work_kind=kind, flow_agent="start_work")


async def test_a_closed_work_items_kind_is_fixed(caller, factory_work_item_project, api):
    item, scope, _, _, _ = running(caller, factory_work_item_project, kind=None)
    with write_transaction(db_uri=scope.db_uri) as db:
        row = db.get(FactoryWorkItemRow, item.id)
        row.state = "dropped"
        db.add(row)
    async with api as web:
        refused = await _patch_kind(web, item.id, "docs")
    assert (refused.status_code, refused.json()) == (409, {"error": "work_kind_fixed"})
