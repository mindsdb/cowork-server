"""A work item started with no kind of work: Start work picks the kind at its sign-off, and the user can change an
agent's pick until the agent after Start work starts."""

import re
from uuid import UUID, uuid4

import pytest
from sqlmodel import col, select

from cowork.factory.contract import FACTORY_WORK_ITEMS_PATH, SESSION_END_PATH, GoCheckAnswer, GoCheckRequest
from cowork.factory.handoffs import KIND_REQUIRED_HINT, START_WORK_KINDS
from cowork.factory.kind_pick_contract import FACTORY_START_PREFILL_PATH, StartPrefill
from cowork.factory.launch_memory import engine_memory_instructions
from cowork.factory.launches import fail_launch, use_go_in_transaction
from cowork.factory.models import AskRow, FactoryEventRow, FactoryWorkItemRow, UserDefaultPickRow
from cowork.factory.snapshot import read_factory_state
from cowork.factory.starter_skills import starter_skill_names
from cowork.factory.work_item_contracts import FlowAgent, WorkKind, short_work_item_id
from cowork.factory.work_items import get_work_item, launch_work_item_in_transaction
from cowork.factory.write_path import read_transaction, write_transaction, writer_lock
from cowork.models.project import Project
from cowork.services.skills import BUILTIN_SKILLS_DIR
from tests.factory import test_factory_mcp as mcp
from tests.factory import test_start_box as start_box
from tests.factory.test_handoff_answers import _answer, _next_gates, _only_card, _spawn, _start_item, _submit_draft
from tests.factory.test_handoffs import asks, end_event, running
from tests.factory.test_launch_go import DESKTOP, OWNER, check
from tests.factory.test_start_box import PICK, START

caller = mcp.caller
api = start_box.api
body = start_box.body

#: The user's default picks for Claude Code, which a Start with no kind opens on.
DEFAULT = {"model": "claude-opus-5-5", "effort": "high", "ultracode": False}
#: A Start card's pick of the Codex · MindsHub engine.
ENGINE_PICK = {"harness": "codex_engine", "model": "gpt", "effort": None, "ultracode": False}
#: The agent each kind Start work may pick offers after Start work's sign-off.
NEXT_AFTER_START_WORK: dict[WorkKind, FlowAgent] = {
    "feature": "build", "small_fix": "build", "debug": "debug", "refactor": "build", "tests": "build",
    "docs": "build", "dependency_update": "build", "security": "build", "ops": "build", "architecture": "build",
    "general": "answer",
}
#: Small fix's shipped picks, from the kind-of-work table.
SMALL_FIX_PICK = ("kind_of_work_table", "claude_code", "claude-sonnet-5-5", "medium")


def _store_default(db_uri):
    with write_transaction(db_uri=db_uri) as db:
        db.add(UserDefaultPickRow(owner_user_id=OWNER, harness="claude_code", **DEFAULT))


def _item(scope):
    return get_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=scope.work_item_id)


def _work_item(home, item_id):
    return get_work_item(db_uri=home.db_uri, owner_user_id=OWNER, work_item_id=item_id)


async def _patch_kind(web, item_id, kind):
    return await web.patch(f"{FACTORY_WORK_ITEMS_PATH}/{item_id}", headers=START, json={"work_kind": kind})


def _picks(db_uri, card):
    """Where the card's picks came from, and the harness, model and effort it opens on."""
    with read_transaction(db_uri=db_uri) as db:
        opening = StartPrefill.model_validate(db.get(AskRow, card.ask_id).start_opening)
    assert (opening.prefill.harness, opening.prefill.model, opening.prefill.effort) == (
        card.proposal.harness, card.proposal.model, card.proposal.effort,
    )
    return opening.prefill_source, card.proposal.harness, card.proposal.model, card.proposal.effort


def _changes(db_uri, item_id):
    """The seq of each work_item.changed event of the work item."""
    with read_transaction(db_uri=db_uri) as db:
        return db.exec(select(FactoryEventRow.seq).where(
            FactoryEventRow.work_item_id == item_id, FactoryEventRow.kind == "work_item.changed",
        ).order_by(col(FactoryEventRow.seq))).all()


def _engine_go(db_uri, *, ask_id, session_id) -> GoCheckAnswer:
    """The go of a Codex · MindsHub engine session, as engine_launch.launch_engine binds it before the engine's task
    starts (both_ways_standards._go)."""
    request = GoCheckRequest(
        ask_id=ask_id, session_id=session_id, telemetry="cowork", harness_version=None, harness="codex_engine",
    )
    with writer_lock(db_uri=db_uri), write_transaction(db_uri=db_uri) as db:
        answer = use_go_in_transaction(
            session=db, request=request, memory_md="", extra_folders=[], library_folders=[],
        )
    assert isinstance(answer, GoCheckAnswer), answer
    return answer


async def _answer_card_after_a_general_pick(client, home, body, *, pick):
    """Start with no kind, have Start work pick General with its sign-off, sign off, and click Start on the Answer
    card with ``pick``. Returns the work item's id and the card."""
    item_id, first = await _start_item(client, body, None)
    sign_off = _submit_draft(db_uri=home.db_uri, item=_work_item(home, item_id), sid=first,
                             draft="Answer the question", work_kind="general")
    assert (await _answer(client, sign_off, "sign_off")).status_code == 200
    card = _only_card(home)
    assert (card.proposal.flow_agent, card.proposal.work_kind) == ("answer", "general")
    assert (await _answer(client, card, "start", pick=pick)).status_code == 200
    picked = _work_item(home, item_id)
    assert (picked.flow_step, picked.work_kind, picked.work_kind_fixed) == ("start_work", "general", False)
    return item_id, card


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


async def test_a_start_with_no_kind_on_codex_mindshub_starts_start_work_alone(api, body, factory_home):
    with write_transaction(db_uri=factory_home.db_uri) as db:
        project = db.get(Project, UUID(body["project_id"]))
        project.code_default_model = "project-model"
        project.code_default_reasoning_effort = "high"
        db.add(project)
    async with api as client:
        prefill = await client.get(FACTORY_START_PREFILL_PATH, headers=START, params={
            "project_id": body["project_id"], "harness": "codex_engine",
        })
        assert prefill.status_code == 200, prefill.text
        opening = prefill.json()
        # With no kind, no kind's row applies, so the engine opens on the project's Code defaults.
        assert opening["prefill_source"] == "project_default"
        assert {key: opening["prefill"][key] for key in ("harness", "model", "effort")} == {
            "harness": "codex_engine", "model": "project-model", "effort": "high",
        }
        pick = {key: opening["prefill"][key] for key in ("harness", "model", "effort", "ultracode")}
        created = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={
            **body, "work_kind": None, "opening": opening, "pick": pick,
        })
        assert created.status_code == 201, created.text
        receipt = created.json()
        recovered = await client.get(f"{FACTORY_WORK_ITEMS_PATH}/{receipt['id']}/launch-opening", headers=START,
                                     params={"ask_id": receipt["proposal_ask_id"]})
    short_id = short_work_item_id(work_item_id=receipt["id"])
    line = (
        f"Start work on work item {short_id}. Read it with work_item_get for {receipt['id']}, load your Factory skills "
        "start-work (in Claude Code, cowork-factory:start-work) and follow them. Then save your findings with "
        "library_write. Pick its kind of work and send it as work_kind with your sign-off."
        f"{start_box.APPROVAL_LINE['small_fix']}"
    )
    assert recovered.status_code == 200, recovered.text
    assert {key: recovered.json()[key] for key in ("work_kind", "flow_agent", "state", "start_line")} == {
        "work_kind": None, "flow_agent": "start_work", "state": "approved", "start_line": line,
    }
    session_id = str(uuid4())
    launch = _engine_go(factory_home.db_uri, ask_id=receipt["proposal_ask_id"], session_id=session_id)
    assert (launch.flow_agent, launch.harness, launch.model, launch.effort, launch.start_line) == (
        "start_work", "codex_engine", "project-model", "high", line,
    )
    item = get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=receipt["id"])
    assert (item.state, item.flow_step, item.work_kind, item.work_kind_fixed) == ("in_progress", "start_work", None, False)
    # engine_launch.launch_engine loads the skills of the work item's kind and the go's agent: with no kind, only
    # start-work's own.
    assert starter_skill_names(item.work_kind, launch.flow_agent) == ("start-work", "findings-format")
    instructions = engine_memory_instructions(db_uri=factory_home.db_uri, session_id=session_id,
                                              project_id=body["project_id"], instructions="")
    assert instructions.startswith(f"You are Start work on work item {short_id} (no kind), ")
    assert "Your job skill is start-work." in instructions


async def test_the_sign_off_carries_start_works_pick(caller, factory_work_item_project, api):
    item, scope, _, token, client = running(caller, factory_work_item_project, kind=None)
    draft = {"agent_step": "sign_off", "summary": "Fix the flaky login test"}
    assert await mcp.library_call(client, token, "step_done", **draft) == f"invalid_argument: {KIND_REQUIRED_HINT}"
    for first_agents_kind in ("pr_review", "pr_fix"):
        refused = await mcp.library_call(client, token, "step_done", **draft, work_kind=first_agents_kind)
        assert refused == f"invalid_argument: {KIND_REQUIRED_HINT}"
    progress = await mcp.library_call(client, token, "step_done", agent_step="draft", work_kind="small_fix")
    assert progress == "invalid_argument: Send work_kind only with your sign-off."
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
    # The next agent opens on Small fix's picks.
    assert _picks(scope.db_uri, following) == SMALL_FIX_PICK


async def test_work_kind_goes_only_with_the_sign_off(caller, factory_work_item_project):
    _, scope, _, token, client = running(caller, factory_work_item_project, kind=None)
    # Start work hands off only through its sign-off, so a hand-off with next carries no pick.
    handed_off = await mcp.library_call(client, token, "step_done", summary="Fix it", next="build", work_kind="small_fix")
    assert handed_off == "invalid_argument: Send work_kind only with your sign-off."
    no_pick = await mcp.library_call(client, token, "step_done", summary="Fix it", next="build")
    assert no_pick == f"invalid_argument: {KIND_REQUIRED_HINT}"
    # A sign-off that also sends next is told to omit next, with the pick or without it.
    omit_next = ('invalid_argument: Open Your sign-off with step_done(agent_step="sign_off", summary=...), omitting '
                 f"next. {KIND_REQUIRED_HINT}")
    for pick in ({}, {"work_kind": "small_fix"}):
        signed = await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="Fix it",
                                        next="build", **pick)
        assert signed == omit_next
    assert asks(scope) == [] and _item(scope).work_kind is None
    receipt = await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="Fix it",
                                     work_kind="small_fix")
    assert receipt == {"gate_ask_id": asks(scope)[0].ask_id}
    assert _item(scope).work_kind == "small_fix"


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
        assert _picks(scope.db_uri, build) == SMALL_FIX_PICK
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


async def test_a_pick_of_the_kind_already_there_changes_nothing(caller, factory_work_item_project, api):
    item, scope, _, token, client = running(caller, factory_work_item_project, kind=None)
    await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="Fix it", work_kind="small_fix")
    before = _changes(scope.db_uri, item.id)
    async with api as web:
        # The checked kind's row sends the same kind, which neither fixes Start work's pick nor tells the window.
        same = await _patch_kind(web, item.id, "small_fix")
        assert same.status_code == 200, same.text
        assert (same.json()["work_kind"], same.json()["work_kind_fixed"]) == ("small_fix", False)
        assert _changes(scope.db_uri, item.id) == before
        with write_transaction(db_uri=scope.db_uri) as db:
            db.get(FactoryWorkItemRow, item.id).state = "dropped"
        closed = await _patch_kind(web, item.id, "small_fix")
    assert closed.status_code == 200, closed.text
    assert (closed.json()["state"], closed.json()["work_kind"], closed.json()["work_kind_fixed"]) == (
        "dropped", "small_fix", False,
    )
    assert _changes(scope.db_uri, item.id) == before


async def test_the_agent_after_start_work_fixes_the_pick_once_its_tab_registers(api, body, factory_home):
    async with api as client:
        item_id, card = await _answer_card_after_a_general_pick(client, factory_home, body, pick=PICK)
        answer = str(uuid4())
        assert (await check(client, session_id=answer, ask_id=card.ask_id)).status_code == 200
        # The go claimed its launch, so Answer starts on the kind it was offered for.
        claimed = await _patch_kind(client, item_id, "docs")
        assert (claimed.status_code, claimed.json()) == (409, {"error": "work_kind_fixed"})
        launching = _work_item(factory_home, item_id)
        assert (launching.flow_step, launching.work_kind, launching.work_kind_fixed) == ("start_work", "general", False)
        # hosted_tabs.record_spawned advances the work item to Answer, which fixes Start work's pick.
        await _spawn(client, answer)
        started = _work_item(factory_home, item_id)
        assert (started.flow_step, started.work_kind, started.work_kind_fixed) == ("answer", "general", True)
        refused = await _patch_kind(client, item_id, "docs")
    assert (refused.status_code, refused.json()) == (409, {"error": "work_kind_fixed"})


async def test_an_engine_go_of_the_agent_after_start_work_fixes_the_pick(api, body, factory_home):
    async with api as client:
        item_id, card = await _answer_card_after_a_general_pick(client, factory_home, body, pick=ENGINE_PICK)
        # The engine's go joins its session to the work item at once, and advances it to Answer.
        _engine_go(factory_home.db_uri, ask_id=card.ask_id, session_id=str(uuid4()))
        started = _work_item(factory_home, item_id)
        assert (started.flow_step, started.work_kind, started.work_kind_fixed) == ("answer", "general", True)
        refused = await _patch_kind(client, item_id, "docs")
    assert (refused.status_code, refused.json()) == (409, {"error": "work_kind_fixed"})


async def test_a_failed_engine_start_of_the_next_agent_reopens_the_pick_to_change(api, body, factory_home):
    async with api as client:
        item_id, card = await _answer_card_after_a_general_pick(client, factory_home, body, pick=ENGINE_PICK)
        answer = str(uuid4())
        _engine_go(factory_home.db_uri, ask_id=card.ask_id, session_id=answer)
        assert _work_item(factory_home, item_id).work_kind_fixed is True
        # The engine's task never started, so the work item returns to Start work with its pick open again.
        fail_launch(db_uri=factory_home.db_uri, session_id=answer, reason="spawn_failed", ask_id=card.ask_id,
                    harnesses=("codex_engine",))
        restored = _work_item(factory_home, item_id)
        assert (restored.flow_step, restored.work_kind, restored.work_kind_fixed) == ("start_work", "general", False)
        changed = await _patch_kind(client, item_id, "docs")
        assert changed.status_code == 200, changed.text
    build = _only_card(factory_home)
    assert (build.ask_id, build.proposal.flow_agent, build.proposal.work_kind) == (card.ask_id, "build", "docs")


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


async def test_a_change_while_a_run_again_waits_starts_start_work_on_the_new_kind(api, body, factory_home):
    async with api as client:
        item_id, first = await _start_item(client, body, None)
        assert (await client.post(SESSION_END_PATH.format(session_id=first), headers=DESKTOP)).status_code == 204
        assert (await _answer(client, _only_card(factory_home), "rerun")).status_code == 200
        waiting = _only_card(factory_home)
        assert (waiting.proposal.flow_agent, waiting.proposal.work_kind) == ("start_work", None)
        changed = await _patch_kind(client, item_id, "small_fix")
        assert changed.status_code == 200, changed.text
        rerun = _only_card(factory_home)
        assert (rerun.ask_id, rerun.handoff.redo_of) == (waiting.ask_id, first) and rerun.opened_seq > waiting.opened_seq
        assert (rerun.proposal.flow_agent, rerun.proposal.work_kind) == ("start_work", "small_fix")
        # A run again carries no note, so its line is the sidecar's own words for the new kind.
        assert rerun.proposal.start_line == rerun.proposal.start_line_heads[rerun.proposal.harness]
        assert (await _answer(client, rerun, "start", pick=PICK)).status_code == 200
        launch = await check(client, session_id=str(uuid4()), ask_id=rerun.ask_id)
    assert launch.status_code == 200, launch.text
    assert launch.json()["flow_agent"] == "start_work"
    assert launch.json()["start_line"] == rerun.proposal.start_line
    assert launch.json()["start_line"].startswith(f"Start work on work item {short_work_item_id(item_id)} (small fix). ")
    assert "Pick its kind of work" not in launch.json()["start_line"]


async def test_a_change_while_a_send_back_waits_keeps_the_note_on_the_new_kind(api, body, factory_home):
    note = "Name the audience."
    async with api as client:
        item_id, first = await _start_item(client, body, None)
        sign_off = _submit_draft(db_uri=factory_home.db_uri, item=_work_item(factory_home, item_id), sid=first,
                                 draft="Fix the flaky login test", work_kind="small_fix")
        assert (await _answer(client, sign_off, "send_back", note=note)).status_code == 200
        waiting = _only_card(factory_home)
        assert (waiting.proposal.flow_agent, waiting.proposal.work_kind) == ("start_work", "small_fix")
        assert waiting.proposal.start_line.endswith("\n" + note)
        changed = await _patch_kind(client, item_id, "docs")
        assert changed.status_code == 200, changed.text
        redo = _only_card(factory_home)
        assert (redo.ask_id, redo.handoff.redo_of) == (waiting.ask_id, first) and redo.opened_seq > waiting.opened_seq
        assert (redo.proposal.flow_agent, redo.proposal.work_kind) == ("start_work", "docs")
        assert redo.proposal.start_line == redo.proposal.start_line_heads[redo.proposal.harness] + "\n" + note
        assert (await _answer(client, redo, "start", pick=PICK)).status_code == 200
        launch = await check(client, session_id=str(uuid4()), ask_id=redo.ask_id)
    assert launch.status_code == 200, launch.text
    assert launch.json()["flow_agent"] == "start_work"
    assert launch.json()["start_line"] == redo.proposal.start_line
    assert launch.json()["start_line"].startswith(f"Start work on work item {short_work_item_id(item_id)} (docs). ")


async def test_an_ended_start_work_runs_again_with_no_kind(caller, factory_work_item_project, api):
    item, scope, name, _, _ = running(caller, factory_work_item_project, kind=None)
    end_event(scope, name, "end_agent")
    ended, = [ask for ask in read_factory_state(db_uri=scope.db_uri).open_asks if ask.work_item_id == item.id]
    async with api as web:
        # With no kind there is no next agent to start yet (handoffs.following_agent).
        assert (await _answer(web, ended, "start")).status_code == 422
        rerun = await _answer(web, ended, "rerun")
        assert rerun.status_code == 200, rerun.text
    again, = _next_gates(scope.db_uri, item.id)
    assert (again.proposal.flow_agent, again.proposal.work_kind) == ("start_work", None)
    assert " Pick its kind of work and send it as work_kind with your sign-off. " in again.proposal.start_line


def test_start_work_picks_every_kind_but_pr_review_and_pr_fix():
    assert {"pr_review", "pr_fix"}.isdisjoint(START_WORK_KINDS) and START_WORK_KINDS == set(NEXT_AFTER_START_WORK)


def test_the_start_work_skill_lists_the_kinds_start_work_may_pick():
    skill = (BUILTIN_SKILLS_DIR / "start-work" / "SKILL.md").read_text(encoding="utf-8")
    listed = skill.split("pick the kind that fits the draft, one of ", 1)[1].split(" (never `pr_review` or `pr_fix`)", 1)[0]
    assert set(re.findall(r"`([a-z_]+)`", listed)) == START_WORK_KINDS


@pytest.mark.parametrize(("kind", "following_agent"), sorted(NEXT_AFTER_START_WORK.items()))
async def test_each_kind_start_work_may_pick_opens_its_next_agent(
    caller, factory_work_item_project, api, kind, following_agent,
):
    item, scope, _, token, client = running(caller, factory_work_item_project, kind=None)
    await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="Do it", work_kind=kind)
    sign_off, = asks(scope)
    async with api as web:
        assert (await _answer(web, sign_off, "sign_off")).status_code == 200
    following, = _next_gates(scope.db_uri, item.id)
    assert (following.proposal.flow_agent, following.proposal.work_kind) == (following_agent, kind)


async def test_a_closed_work_items_kind_is_fixed(caller, factory_work_item_project, api):
    item, scope, _, _, _ = running(caller, factory_work_item_project, kind=None)
    with write_transaction(db_uri=scope.db_uri) as db:
        row = db.get(FactoryWorkItemRow, item.id)
        row.state = "dropped"
        db.add(row)
    async with api as web:
        refused = await _patch_kind(web, item.id, "docs")
    assert (refused.status_code, refused.json()) == (409, {"error": "work_kind_fixed"})


async def test_a_dropped_drafts_kind_changes_as_a_drafts_does(api, body, factory_home):
    async with api as client:
        created = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=body)
        assert created.status_code == 201, created.text
        item_id = created.json()["id"]
        dropped = await client.post(f"{FACTORY_WORK_ITEMS_PATH}/{item_id}/drop", headers=START, json={})
        if dropped.json()["needs_confirm"]:
            dropped = await client.post(f"{FACTORY_WORK_ITEMS_PATH}/{item_id}/drop", headers=START, json={
                "confirm": True, "confirmation_token": dropped.json()["confirmation_token"],
            })
        assert dropped.status_code == 200, dropped.text
        # Reopen returns it to a Draft, so it takes any kind, PR review too, and the kind stays open.
        changed = await _patch_kind(client, item_id, "pr_review")
        assert changed.status_code == 200, changed.text
        assert (changed.json()["state"], changed.json()["work_kind"], changed.json()["work_kind_fixed"]) == (
            "dropped", "pr_review", False,
        )
        reopened = await client.post(f"{FACTORY_WORK_ITEMS_PATH}/{item_id}/reopen", headers=START, json={})
        assert reopened.status_code == 200, reopened.text
    item = _work_item(factory_home, item_id)
    assert (item.state, item.work_kind, item.work_kind_fixed) == ("draft", "pr_review", False)
