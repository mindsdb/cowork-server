"""A Codex tab (``codex_tab``) on a work item's hand-offs and first Start, through the real app: the start line it
records, its go's reservation and spawn-time advance, its trust step's End agent, a Codex writer that holds the
branch, and a Codex writer's plan go with the write setting a restore takes from it. ``test_codex_tab.py`` covers the
go check, the tab row and the relaunch on their own."""

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

import pytest
from sqlmodel import select

from cowork.capability_tokens import CapabilityRecord, SessionScope
from cowork.coding.project_models import RepositoryResource
from cowork.factory.ask_broker import get_ask_broker, settle_in_transaction
from cowork.factory.ask_records import Ask, AskQuestion, HookMatch, OpenAsk
from cowork.factory.claude_permission_asks import id_digest
from cowork.factory.codex_hook_adapter import store_hook
from cowork.factory.codex_hook_inputs import CODEX_HOOK_INPUT
from cowork.factory.contract import (
    GO_CHECK_PATH, HOSTED_TAB_EXIT_PATH, HOSTED_TAB_PATH, SESSION_END_PATH, SESSION_RESUME_PATH,
)
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.events import TurnStarted, TurnStartedData
from cowork.factory.first_start import _first_start_line
from cowork.factory.go_records import CODEX_START_LINE_SHELL, CodexStartLineShell, codex_shell_line, record_go
from cowork.factory.handoffs import (
    CONVERSATION_CHANGED, PLAN_STEPS, HandoffError, StepDoneInput, _proposal, read_gate_decisions, start_line_for_harness,
    step_done, withdraw_hosted_plan_on_conversation_change,
)
from cowork.factory.hooks import ReceivedHook
from cowork.factory.kind_pick_contract import FACTORY_KIND_OF_WORK_PATH, StartPrefill
from cowork.factory.models import AskRow, FactoryHostedTab
from cowork.factory.session_launches import stored_projection
from cowork.factory.snapshot import read_factory_state
from cowork.factory.starter_skills import REVIEW_FACTS_TIMING
from cowork.factory.work_item_contracts import WorkItemCreate, short_work_item_id
from cowork.factory.work_items import create_work_item, get_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory import test_launch_go, test_start_box
from tests.factory.engine_plan_steps import PLAN, approve_plan
from tests.factory.test_codex_tab import CODEX_CONVERSATION, CODEX_PICK, PID, codex_spawn
from tests.factory.test_handoff_answers import (
    _answer, _branch_start, _gate, _only_card, _projection_fields, _row, _set_state, _start_item,
)
from tests.factory.test_hosted_tab_relaunch import relaunch, seq_headers
from tests.factory.test_launch_go import DESKTOP, OWNER, START_HEADERS, WINDOW, open_next_agent
from tests.factory.test_start_box import PICK, START
from tests.factory.test_worktrees import make_repository


api = test_start_box.api
body = test_start_box.body
store = test_launch_go.store

#: The pick a hand-off's card sends for Codex · your sign-in.
CODEX = {"model": None, "effort": "high", "ultracode": False, "harness": "codex_tab"}


def codex_answer_line(item_id: str) -> str:
    """The general item's Answer line on a Codex tab, which no Factory skill reaches."""
    return f"Answer on work item {short_work_item_id(item_id)} (general). Read it with work_item_get for {item_id}."


def answer_line(item_id: str) -> str:
    """The general item's hand-off proposal on Anton, which ``resolve_start_prefill`` opens for this account."""
    return codex_answer_line(item_id).removesuffix(".") + (
        ", and load your Factory skills general and answer-question (in Claude Code, cowork-factory:general and "
        "cowork-factory:answer-question) and follow them."
    )


#: The pick a hand-off's card sends on each hosted harness.
HOSTED_PICKS = {"claude_code": PICK, "codex_tab": CODEX}


async def codex_go(client, ask_id: str, *, trust_step: bool = False) -> tuple[str, int]:
    """Desktop main's go check for a Codex tab: the new session id and its launch seq."""
    session_id = str(uuid4())
    response = await client.post(GO_CHECK_PATH, headers=DESKTOP, json={
        "ask_id": ask_id, "session_id": session_id, "telemetry": "cowork", "harness_version": "0.175.0",
        "harness": "codex_tab", **({"trust_step": True} if trust_step else {}),
    })
    assert response.status_code == 200, response.text
    return session_id, response.json()["launch_seq"]


async def codex_registers(client, session_id: str, seq: int, **spawned) -> None:
    put = await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=seq_headers(seq=seq),
                           json={**codex_spawn(), **spawned})
    assert put.status_code == 204, put.text


async def codex_exits(client, session_id: str, seq: int, *, exit_code: int | None = 0) -> None:
    posted = await client.post(HOSTED_TAB_EXIT_PATH.format(session_id=session_id), headers=seq_headers(seq=seq),
                               json={"quitting": False, "exit_code": exit_code, "pid": PID})
    assert posted.status_code == 204, posted.text


async def build_hands_off_after_sign_off(client, home, *, item_id: str, project_id: str, build: str, seq: int) -> None:
    """The person's Sign off on a Codex tab Build, then Build's own hand-off, which opens Review's card. Build opens
    its draft PRs with pr_create_draft between the two, so the Sign off offers no next agent."""
    await _gate(client, item_id, "sign_off")
    assert (await _answer(client, _only_card(home), "sign_off")).status_code == 200
    assert read_factory_state(db_uri=home.db_uri).open_asks == []
    scope = SessionScope(db_uri=home.db_uri, user_id=OWNER, project_id=project_id, work_item_id=item_id,
                         harness="codex_tab", flow_agent="build", launch_mode=None, launch_seq=seq)
    step_done(session_id=build, scope=scope, args=StepDoneInput(summary="Done", next="review"))


def item_of(home, item_id: str):
    return get_work_item(db_uri=home.db_uri, owner_user_id=OWNER, work_item_id=item_id)


def ended_cards(home, session_id: str) -> list:
    return [card for card in read_factory_state(db_uri=home.db_uri).open_asks
            if card.kind == "next_agent" and card.handoff is not None and card.handoff.kind == "ended"
            and card.session_id == session_id]


async def answer_hand_off(client, body, home) -> tuple[str, str]:
    """A general item whose Start work hands off to Answer, the hand-off's go recorded on a Codex tab."""
    item_id, _ = await _start_item(client, body, "general")
    await _gate(client, item_id)
    card = _only_card(home)
    assert (card.proposal.harness, card.proposal.start_line) == ("anton", answer_line(item_id))
    started = await _answer(client, card, "start", pick=CODEX, start_line=card.proposal.start_line)
    assert started.status_code == 200, started.text
    return item_id, card.ask_id


# The start line a Codex tab records.


async def test_the_start_box_records_a_codex_tabs_line_with_no_factory_skill(api, body, factory_home):
    """The box showed Claude Code's line, and the click picked Codex · your sign-in."""
    opening = {"prefill_source": "harness_default", "prefill": {
        "harness": "claude_code", "launch_mode": "own_login", "model": None, "effort": None, "ultracode": False,
        "mode": "manual",
    }}
    async with api as client:
        posted = await client.post("/api/v1/factory/work-items", headers=START, json={
            **body, "work_kind": "docs", "opening": opening, "pick": CODEX,
        })
        assert posted.status_code == 201, posted.text
        item_id, ask_id = posted.json()["id"], posted.json()["proposal_ask_id"]
        assert "load your Factory skills docs and start-work" in _row(factory_home, ask_id).proposal["start_line"]
        await codex_go(client, ask_id)
    # The card shows the line for the harness it picks, which is the line the go records.
    row = _row(factory_home, ask_id)
    assert row.go_start_line == row.proposal["start_line_heads"]["codex_tab"]
    assert _row(factory_home, ask_id).go_start_line == (
        f"Scope on work item {short_work_item_id(item_id)} (docs). Read it with work_item_get for {item_id}. "
        "Then prepare the ticket draft. Open the draft's sign-off with step_done(agent_step=\"sign_off\", summary=<draft>). "
        "Omit next and end your turn. Cowork adds the draft to the work item's description and opens the next prompt "
        "when the person signs off."
    )
    assert item_of(factory_home, item_id).prompts[-1].text == _row(factory_home, ask_id).go_start_line


async def test_the_start_box_names_the_skills_again_when_the_click_leaves_a_codex_tab(api, body, factory_home):
    opening = {"prefill_source": "harness_default", "prefill": {
        "harness": "codex_tab", "launch_mode": None, "model": None, "effort": "high", "ultracode": False,
        "mode": "manual",
    }}
    async with api as client:
        posted = await client.post("/api/v1/factory/work-items", headers=START, json={
            **body, "work_kind": "docs", "opening": opening,
        })
        assert posted.status_code == 201, posted.text
    row = _row(factory_home, posted.json()["proposal_ask_id"])
    assert "Factory skills" not in row.proposal["start_line"]
    assert row.go_start_line == row.proposal["start_line_heads"]["claude_code"]
    assert "load your Factory skills docs and start-work (in Claude Code," in row.go_start_line
    assert row.go_start_line.endswith(
        "as start-work says. Omit next and end your turn. Cowork adds the draft to the work item's description and "
        "opens the next prompt when the person signs off."
    )


def test_a_hand_offs_proposal_carries_its_opening_words_on_each_harness_its_card_can_pick(store):
    """The card puts the picked harness's words in place of the shown harness's, and keeps the note after them."""
    item = create_work_item(db_uri=store.db_uri, owner_user_id=OWNER, project_id=store.project_id,
                            item=WorkItemCreate(title="Answer the question", work_kind="general"))
    opening = StartPrefill.model_validate({"prefill_source": "harness_default", "prefill": {
        "harness": "claude_code", "launch_mode": "own_login", "model": None, "effort": None, "mode": "manual",
    }})
    proposal = _proposal(item=item, next_agent="answer", note="Check the release notes first.", opening=opening,
                         update_page_id=None)
    codex_line, claude_line = codex_answer_line(item.id), answer_line(item.id)
    assert proposal.start_line_heads == {
        "anton": claude_line, "claude_code": claude_line, "codex_engine": claude_line, "codex_tab": codex_line,
    }
    assert proposal.start_line == claude_line + "\nCheck the release notes first."


def test_a_review_line_on_a_codex_tab_says_when_to_read_the_repositorys_facts(store):
    """No Factory skill reaches a Codex tab, so its Review and PR review lines carry the skills' time to read the
    facts: only after the provisional findings."""
    item = create_work_item(db_uri=store.db_uri, owner_user_id=OWNER, project_id=store.project_id,
                            item=WorkItemCreate(title="Add the export", work_kind="feature"))
    opening = StartPrefill.model_validate({"prefill_source": "harness_default", "prefill": {
        "harness": "claude_code", "launch_mode": "own_login", "model": None, "effort": None, "mode": "manual",
    }})
    heads = _proposal(item=item, next_agent="review", note=None, opening=opening, update_page_id=None).start_line_heads
    assert heads["codex_tab"].endswith(f"Read it with work_item_get for {item.id}. {REVIEW_FACTS_TIMING}")
    assert all(REVIEW_FACTS_TIMING not in heads[harness] for harness in ("claude_code", "codex_engine"))
    build = _proposal(item=item, next_agent="build", note=None, opening=opening, update_page_id=None)
    assert REVIEW_FACTS_TIMING not in build.start_line_heads["codex_tab"]
    review = create_work_item(db_uri=store.db_uri, owner_user_id=OWNER, project_id=store.project_id,
                              item=WorkItemCreate(title="Review the patch", work_kind="pr_review"))
    lines = {harness: _first_start_line(item=review, agent="pr_review", harness=harness, update_page_id=None, images=())
             for harness in ("claude_code", "codex_engine", "codex_tab")}
    assert lines["codex_tab"].endswith(f"save your findings with library_write. {REVIEW_FACTS_TIMING}")
    assert all(REVIEW_FACTS_TIMING not in lines[harness] for harness in ("claude_code", "codex_engine"))


@pytest.mark.parametrize("picked", ["codex_tab", "claude_code"])
def test_a_stored_line_gets_the_picked_harnesss_opening_words_only_where_it_opens_with_the_proposals(store, picked):
    item = create_work_item(db_uri=store.db_uri, owner_user_id=OWNER, project_id=store.project_id,
                            item=WorkItemCreate(title="Answer the question", work_kind="general"))
    lines = {"claude_code": answer_line(item.id), "codex_tab": codex_answer_line(item.id)}

    def rehead(line: str) -> str:
        return start_line_for_harness(start_line=line, item=item, next_agent="answer", update_page_id=None,
                                      proposed="claude_code", picked=picked)

    assert rehead(lines["claude_code"] + "\nCheck the release notes first.") == (
        lines[picked] + "\nCheck the release notes first."
    )
    # A line that opens with other words, such as another work item's, stays as written.
    other = create_work_item(db_uri=store.db_uri, owner_user_id=OWNER, project_id=store.project_id,
                             item=WorkItemCreate(title="Another question", work_kind="general"))
    for kept in (answer_line(other.id), lines["claude_code"].replace(item.id, short_work_item_id(item.id))):
        assert rehead(kept) == kept


async def hand_off_on(client, body, harness: str) -> str:
    """A general item whose Start work hands off to Answer, the hand-off proposed on ``harness``: the Start box's
    harness, which the hand-off falls back to when nothing else names one."""
    removed = await client.delete(FACTORY_KIND_OF_WORK_PATH + "/general", headers=START)
    assert removed.status_code == 204, removed.text
    opening = {"prefill_source": "harness_default", "prefill": {
        "harness": harness, "launch_mode": "own_login" if harness == "claude_code" else None, "model": None,
        "effort": None, "ultracode": False, "mode": "manual",
    }}
    posted = await client.post("/api/v1/factory/work-items", headers=START, json={
        **body, "work_kind": "general", "opening": opening,
    })
    assert posted.status_code == 201, posted.text
    session_id = str(uuid4())
    assert (await test_start_box.check(client, session_id=session_id,
                                       ask_id=posted.json()["proposal_ask_id"])).status_code == 200
    await _gate(client, posted.json()["id"])
    return posted.json()["id"]


@pytest.mark.parametrize(("proposed", "picked"), [("claude_code", "codex_tab"), ("codex_tab", "claude_code")])
async def test_a_hand_offs_go_on_another_harness_records_the_line_its_card_sent(
    api, body, factory_home, proposed, picked,
):
    """The card puts the picked harness's opening words in place, so the go records the line the click sent, and a
    retry or a lost answer's recovery reads that line back from the launch opening."""
    async with api as client:
        item_id = await hand_off_on(client, body, proposed)
        card = _only_card(factory_home)
        heads = card.proposal.start_line_heads
        assert (card.proposal.harness, card.proposal.start_line) == (proposed, heads[proposed])
        sent = heads[picked] + "\nCheck the release notes first."
        assert (await _answer(client, card, "start", pick=HOSTED_PICKS[picked], start_line=sent)).status_code == 200
        opening = await client.get(f"/api/v1/factory/work-items/{item_id}/launch-opening", headers=START,
                                   params={"ask_id": card.ask_id})
    assert _row(factory_home, card.ask_id).go_start_line == sent
    assert (opening.status_code, opening.json()["start_line"]) == (200, sent)


async def test_a_hand_offs_codex_go_rebuilds_the_sidecars_words_and_keeps_the_users(api, body, factory_home):
    async with api as client:
        item_id, _ = await _start_item(client, body, "general")
        await _gate(client, item_id)
        card = _only_card(factory_home)
        # The words after the sidecar's own, here a line the user added, stay as the user wrote them.
        added = card.proposal.start_line + "\nCheck the release notes first."
        assert (await _answer(client, card, "start", pick=CODEX, start_line=added)).status_code == 200
    assert _row(factory_home, card.ask_id).go_start_line == codex_answer_line(item_id) + "\nCheck the release notes first."


async def test_a_hand_offs_codex_go_keeps_a_line_whose_opening_the_user_rewrote(api, body, factory_home):
    async with api as client:
        item_id, _ = await _start_item(client, body, "general")
        await _gate(client, item_id)
        card = _only_card(factory_home)
        rewritten = f"Answer the question in work item {short_work_item_id(item_id)}, and load your docs skill."
        assert (await _answer(client, card, "start", pick=CODEX, start_line=rewritten)).status_code == 200
    assert _row(factory_home, card.ask_id).go_start_line == rewritten


# A line Codex would run as a shell command.


@pytest.mark.parametrize(("line", "refused"), [
    ("!touch x", True), (" \t!touch x", True), ("\ufeff!touch x", True), ("\n!touch x", True),
    ("Answer it.\n!touch x", False), ("Answer it! Now.", False), ("¡Hola!", False),
])
def test_codex_runs_only_a_line_that_opens_with_a_bang_as_a_shell_command(line, refused):
    assert codex_shell_line(start_line=line) is refused


async def test_a_hand_off_refuses_a_codex_line_that_codex_would_run_as_a_shell_command(api, body, factory_home):
    async with api as client:
        item_id, _ = await _start_item(client, body, "general")
        await _gate(client, item_id)
        card = _only_card(factory_home)
        for line in ("!touch x", "  !touch x"):
            refused = await _answer(client, card, "start", pick=CODEX, start_line=line)
            assert (refused.status_code, refused.json()) == (422, {"detail": CODEX_START_LINE_SHELL}), line
        row = _row(factory_home, card.ask_id)
        assert (row.state, row.go_recorded_at) == ("open", None)
        # A bang on a later line reaches Codex's model as text.
        assert (await _answer(client, card, "start", pick=CODEX, start_line="Answer it.\n!x")).status_code == 200
    assert _row(factory_home, card.ask_id).go_start_line == "Answer it.\n!x"


def test_the_go_refuses_a_codex_line_that_codex_would_run_as_a_shell_command(store):
    open_next_agent(store)
    with pytest.raises(CodexStartLineShell):
        record_go(db_uri=store.db_uri, ask_id=test_launch_go.ASK, pick=CODEX_PICK, start_line="!x", go_by="click")
    assert test_launch_go.stored_ask(store).go_recorded_at is None
    # The same line on Claude Code is Claude's to read.
    claude = record_go(db_uri=store.db_uri, ask_id=test_launch_go.ASK, pick=test_launch_go.PICK, start_line="!x",
                       go_by="click")
    assert claude.state == "answered"


def test_a_note_that_opens_with_a_bang_never_opens_the_hand_offs_line(store):
    item = create_work_item(db_uri=store.db_uri, owner_user_id=OWNER, project_id=store.project_id,
                            item=WorkItemCreate(title="Fix the login test", work_kind="feature"))
    opening = StartPrefill.model_validate({"prefill_source": "harness_default", "prefill": {
        "harness": "codex_tab", "model": None, "effort": None, "mode": "manual",
    }})
    proposal = _proposal(item=item, next_agent="build", note="!touch x", opening=opening, update_page_id=None)
    assert proposal.start_line.startswith(f"Build on work item {short_work_item_id(item.id)} (feature).")
    assert not codex_shell_line(start_line=proposal.start_line)


# A hand-off's go on a Codex tab, and its trust step.


async def test_a_codex_hand_off_advances_at_the_trust_steps_spawn_and_never_again(api, body, factory_home):
    async with api as client:
        item_id, ask_id = await answer_hand_off(client, body, factory_home)
        before = item_of(factory_home, item_id)
        session_id, seq = await codex_go(client, ask_id, trust_step=True)
        # The go check reserves a hand-off's go: no process exists yet.
        assert _row(factory_home, ask_id).go_used_at is None
        held = item_of(factory_home, item_id)
        assert (held.flow_step, held.session_ids) == ("start_work", before.session_ids)
        await codex_registers(client, session_id, seq)
        assert _row(factory_home, ask_id).go_used_at is not None
        advanced = item_of(factory_home, item_id)
        assert (advanced.flow_step, advanced.session_ids) == ("answer", [*before.session_ids, session_id])
        assert advanced.prompts[-1].text == codex_answer_line(item_id)
        # The trust step's own exit leaves the agent for Start again, with no ended card.
        await codex_exits(client, session_id, seq)
        assert ended_cards(factory_home, session_id) == []
        again = await relaunch(client=client, session_id=session_id, intent="start_again", seq=seq)
        assert again.status_code == 200, again.text
        assert again.json()["start_line"] == codex_answer_line(item_id)
        await codex_registers(client, session_id, again.json()["launch_seq"])
    after = item_of(factory_home, item_id)
    assert (after.flow_step, after.session_ids, len(after.prompts)) == (
        "answer", advanced.session_ids, len(advanced.prompts),
    )


async def test_a_codex_trust_step_that_exits_before_its_spawn_registers_still_advances_once(api, body, factory_home):
    async with api as client:
        item_id, ask_id = await answer_hand_off(client, body, factory_home)
        session_id, seq = await codex_go(client, ask_id, trust_step=True)
        await codex_exits(client, session_id, seq)
        assert item_of(factory_home, item_id).flow_step == "start_work"
        await codex_registers(client, session_id, seq)
    item = item_of(factory_home, item_id)
    assert (item.flow_step, item.session_ids[-1]) == ("answer", session_id)
    # The spawn's late call into agent_ended sees the trust step's own exit, which opens no ended card.
    assert ended_cards(factory_home, session_id) == []


@pytest.mark.parametrize("exited_first", [False, True])
async def test_end_agent_on_a_codex_trust_step_opens_the_ended_card_once(api, body, factory_home, exited_first):
    """Start again is gone after End agent, so the ended card's Run again is the way to run the step again."""
    async with api as client:
        item_id, ask_id = await answer_hand_off(client, body, factory_home)
        session_id, seq = await codex_go(client, ask_id, trust_step=True)
        await codex_registers(client, session_id, seq)
        if exited_first:
            await codex_exits(client, session_id, seq)
            assert ended_cards(factory_home, session_id) == []
        assert (await client.post(SESSION_END_PATH.format(session_id=session_id), headers=DESKTOP)).status_code == 204
        if not exited_first:
            await codex_exits(client, session_id, seq, exit_code=None)
        (ended,) = ended_cards(factory_home, session_id)
        assert (ended.handoff.flow_agent, ended.handoff.report_written) == ("answer", False)
        assert (await _answer(client, ended, "rerun")).status_code == 200
        (rerun,) = read_factory_state(db_uri=factory_home.db_uri).open_asks
    assert (rerun.proposal.flow_agent, rerun.handoff.redo_of) == ("answer", session_id)
    assert item_of(factory_home, item_id).flow_step == "answer"


async def start_again_fails(client, session_id: str, seq: int) -> None:
    """Desktop main's exit for a Start again that a step before its spawn failed: no process, no code."""
    posted = await client.post(HOSTED_TAB_EXIT_PATH.format(session_id=session_id), headers=seq_headers(seq=seq),
                               json={"quitting": False, "exit_code": None})
    assert posted.status_code == 204, posted.text


async def trust_step_then_start_again(client, body, home) -> tuple[str, str, int]:
    """A hand-off's Codex trust step that registered and exited, then the user's Start again: the work item, the
    session and the Start again's launch seq."""
    item_id, ask_id = await answer_hand_off(client, body, home)
    session_id, seq = await codex_go(client, ask_id, trust_step=True)
    await codex_registers(client, session_id, seq)
    await codex_exits(client, session_id, seq)
    again = await relaunch(client=client, session_id=session_id, intent="start_again", seq=seq)
    assert again.status_code == 200, again.text
    return item_id, session_id, again.json()["launch_seq"]


async def test_a_failed_start_again_opens_no_ended_card_and_starts_again(api, body, factory_home):
    """A Start again that no process registered on started no agent, as the trust step didn't, so its end opens no
    ended card, whose Run again would start a second agent beside this one. The next Start again starts it."""
    async with api as client:
        item_id, session_id, seq = await trust_step_then_start_again(client, body, factory_home)
        before = item_of(factory_home, item_id)
        await start_again_fails(client, session_id, seq)
        assert ended_cards(factory_home, session_id) == []
        retry = await relaunch(client=client, session_id=session_id, intent="start_again", seq=seq)
        assert (retry.status_code, retry.json()["start_line"]) == (200, codex_answer_line(item_id))
        await codex_registers(client, session_id, retry.json()["launch_seq"])
    after = item_of(factory_home, item_id)
    assert (after.flow_step, after.session_ids, len(after.prompts)) == (
        "answer", before.session_ids, len(before.prompts),
    )


@pytest.mark.parametrize("failed_first", [False, True])
async def test_end_agent_on_a_failed_start_again_opens_the_ended_card_once(api, body, factory_home, failed_first):
    """End agent rules Start again out, so the ended card's Run again is the way to run the step again, as on the
    trust step."""
    async with api as client:
        item_id, session_id, seq = await trust_step_then_start_again(client, body, factory_home)
        if failed_first:
            await start_again_fails(client, session_id, seq)
            assert ended_cards(factory_home, session_id) == []
        assert (await client.post(SESSION_END_PATH.format(session_id=session_id), headers=DESKTOP)).status_code == 204
        if not failed_first:
            await start_again_fails(client, session_id, seq)
        refused = await relaunch(client=client, session_id=session_id, intent="start_again", seq=seq)
        assert (refused.status_code, refused.json()["detail"]) == (409, "not_startable_again")
        (ended,) = ended_cards(factory_home, session_id)
        assert ended.handoff.flow_agent == "answer"
        assert (await _answer(client, ended, "rerun")).status_code == 200
        (rerun,) = read_factory_state(db_uri=factory_home.db_uri).open_asks
    assert (rerun.proposal.flow_agent, rerun.handoff.redo_of) == ("answer", session_id)
    assert item_of(factory_home, item_id).flow_step == "answer"


async def test_a_start_again_that_ran_and_exited_opens_the_ended_card(api, body, factory_home):
    """Its process registered, so the agent got its start line and ran: an end with no hand-off opens the ended
    card, as for any agent."""
    async with api as client:
        _, session_id, seq = await trust_step_then_start_again(client, body, factory_home)
        await codex_registers(client, session_id, seq)
        await codex_exits(client, session_id, seq, exit_code=1)
    (ended,) = ended_cards(factory_home, session_id)
    assert ended.handoff.flow_agent == "answer"


# A Codex writer that holds the branch.


@pytest.mark.parametrize("resource", ["binary", "wide"])
async def test_codex_go_refuses_an_incomplete_native_skill(api, body, factory_home, parser_checkout, resource):
    from cowork.db.scoped import LOCAL_SCOPE
    from cowork.services.skills import SkillService

    folder = SkillService(LOCAL_SCOPE).root / "kickoff-ticket"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "SKILL.md").write_text("---\nname: kickoff-ticket\ndescription: Custom build.\nmetadata:\n  cowork.builtin: kickoff-ticket\n---\nBuild instructions.")
    if resource == "binary":
        (folder / "image.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    else:
        for index in range(257):
            (folder / f"resource-{index}").write_text("support")
    async with api as client:
        item_id, _ = await _start_item(client, body, "feature")
        await _gate(client, item_id)
        card = _only_card(factory_home)
        assert (await _branch_start(client, card, pick=CODEX)).status_code == 200
        sid = str(uuid4())
        issue = await client.post(GO_CHECK_PATH, headers=DESKTOP, json={
            "ask_id": card.ask_id, "session_id": sid, "harness": "codex_tab",
            "harness_version": "0.173.0", "telemetry": "cowork",
        })
        assert issue.status_code == 409, issue.text
        assert issue.json()["detail"] == "skill_files_unsupported"
        assert issue.headers["X-MindsHub-Error-Skill"] == "kickoff-ticket"
        assert _row(factory_home, card.ask_id).launch_session_id is None


async def test_a_codex_writer_holding_the_branch_names_its_terminal_until_the_user_ends_it(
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
        # The branch route refuses the same shell line before Git makes the branch.
        refused = await _branch_start(client, card, pick=CODEX, start_line="!git push")
        assert refused.status_code == 422, refused.text
        assert [entry["type"] for entry in refused.json()["detail"]] == [CODEX_START_LINE_SHELL]
        assert _row(factory_home, card.ask_id).go_recorded_at is None
        assert (await _branch_start(client, card, pick=CODEX)).status_code == 200, card.ask_id
        build, seq = await codex_go(client, card.ask_id)
        prepared = await client.post(route, headers=WINDOW, json={
            "work_item_id": item_id, "flow_agent": "build", "ask_id": card.ask_id, "opened_seq": card.opened_seq,
            "session_id": build, "expected_holder_session_id": None, "env": {},
        })
        assert prepared.status_code == 200, prepared.text
        folders = prepared.json()["worktrees"]
        await codex_registers(client, build, seq, cwd=folders[0]["path"], worktree=folders[0]["worktree_id"],
                              extra_dirs=[entry["path"] for entry in folders[1:]])
        await build_hands_off_after_sign_off(client, factory_home, item_id=item_id, project_id=body["project_id"],
                                             build=build, seq=seq)
        review = _only_card(factory_home)
        assert review.proposal.flow_agent == "review"
        opening = {"work_item_id": item_id, "flow_agent": "review", "ask_id": review.ask_id,
                   "opened_seq": review.opened_seq}

        async def preview() -> dict:
            response = await client.post(f"{route}/preview", headers=WINDOW, json=opening)
            assert response.status_code == 200, response.text
            return response.json()

        def holder(answer: dict) -> tuple:
            return answer["holder_session_id"], answer["holder_busy"], answer["holder_reason"]

        # Build's Codex has sent no hook, so it reads Starting for as long as it runs.
        assert holder(await preview()) == (build, True, "holder_codex_terminal")
        # A Codex tab whose hooks reach Cowork is busy for its turn only, as any agent is.
        _projection_fields(factory_home, build, watch_level="full")
        assert holder(await preview()) == (build, True, None)
        _set_state(factory_home, build, "idle")
        assert holder(await preview()) == (build, False, None)
        _projection_fields(factory_home, build, watch_level="none")
        _set_state(factory_home, build, "starting")
        assert holder(await preview()) == (build, True, "holder_codex_terminal")
        # Build's hand-off after the person's Sign off offered Review. Ending Build releases its branch and keeps
        # that prompt.
        assert (await client.post(SESSION_END_PATH.format(session_id=build), headers=DESKTOP)).status_code == 204
        await codex_exits(client, build, seq, exit_code=None)
        assert _only_card(factory_home).ask_id == review.ask_id
        assert holder(await preview()) == (None, False, None)


# A hosted Codex writer's plan go, and the write setting a restore takes from it.

#: A conversation that ``/new`` in the tab opens after CODEX_CONVERSATION.
NEXT_CONVERSATION = "019a1111-1111-7111-a111-111111111111"


@pytest.fixture
def parser_checkout(tmp_path, add_work_item_project_resources):
    """The work item's one repository, in whose branch folders a writer works."""
    checkout = make_repository(tmp_path, "parser")
    add_work_item_project_resources(RepositoryResource(
        id="parser", name="parser", source_url="https://github.com/example/parser",
        local_path=str(checkout), default_branch="staging",
    ))
    return checkout


@dataclass
class HostedWriter:
    """A writer on a Codex tab with Ask in the Inbox, and the launch its process runs now."""

    db_uri: str
    item_id: str
    project_id: str
    session_id: str
    role: str
    seq: int
    spawn: dict

    def scope(self) -> SessionScope:
        return SessionScope(db_uri=self.db_uri, user_id=OWNER, project_id=self.project_id, work_item_id=self.item_id,
                            harness="codex_tab", flow_agent=self.role, launch_mode=None, launch_seq=self.seq)


async def codex_writer_registers(client, card, *, conversation: str | None) -> tuple[str, int, dict]:
    """The go check, the writer's branch folders, and its process's registration on ``conversation``: the session
    id, the launch seq and the spawn a restore registers again."""
    session_id, seq = await codex_go(client, card.ask_id)
    prepared = await client.post("/api/v1/factory/worktrees", headers=WINDOW, json={
        "work_item_id": card.work_item_id, "flow_agent": card.proposal.flow_agent, "ask_id": card.ask_id,
        "opened_seq": card.opened_seq, "session_id": session_id, "expected_holder_session_id": None, "env": {},
    })
    assert prepared.status_code == 200, prepared.text
    folders = prepared.json()["worktrees"]
    spawn = dict(cwd=folders[0]["path"], worktree=folders[0]["worktree_id"],
                 extra_dirs=[entry["path"] for entry in folders[1:]], harness_session_id=conversation)
    await codex_registers(client, session_id, seq, **spawn)
    return session_id, seq, spawn


async def hosted_codex_writer(
    client, body, home, *, role: str = "build", conversation: str | None = CODEX_CONVERSATION,
) -> HostedWriter:
    """``role`` started on a Codex tab with Ask in the Inbox. Debug works on a debug item. Review follows a Codex tab
    Build that signed off and ended, which frees the branch for it."""
    item_id, _ = await _start_item(client, body, "debug" if role == "debug" else "feature")
    await _gate(client, item_id)
    card = _only_card(home)
    ask_first = {**CODEX, "ask_first": True}
    if role == "review":
        assert (await _branch_start(client, card, pick=CODEX)).status_code == 200
        build, build_seq, _ = await codex_writer_registers(client, card, conversation=CODEX_CONVERSATION)
        await build_hands_off_after_sign_off(client, home, item_id=item_id, project_id=body["project_id"],
                                             build=build, seq=build_seq)
        assert (await client.post(SESSION_END_PATH.format(session_id=build), headers=DESKTOP)).status_code == 204
        await codex_exits(client, build, build_seq, exit_code=None)
        card = _only_card(home)
        started = await _answer(client, card, "start", pick=ask_first, start_line=card.proposal.start_line)
    else:
        started = await _branch_start(client, card, pick=ask_first)
    assert started.status_code == 200, started.text
    assert card.proposal.flow_agent == role
    session_id, seq, spawn = await codex_writer_registers(client, card, conversation=conversation)
    return HostedWriter(db_uri=home.db_uri, item_id=item_id, project_id=body["project_id"], session_id=session_id,
                        role=role, seq=seq, spawn=spawn)


def report_plan(writer: HostedWriter, summary: str = PLAN) -> AskRow:
    """The writer's plan report from the process it runs now: its Plan ask."""
    receipt = step_done(session_id=writer.session_id, scope=writer.scope(),
                        args=StepDoneInput(agent_step=PLAN_STEPS[writer.role], summary=summary))
    with read_transaction(db_uri=writer.db_uri) as db:
        return db.get(AskRow, receipt["gate_ask_id"])


def hand_off(writer: HostedWriter) -> dict:
    """The writer's hand-off to Review, or to nobody after Review."""
    target = None if writer.role == "review" else "review"
    return step_done(session_id=writer.session_id, scope=writer.scope(),
                     args=StepDoneInput(summary="Done", next=target))


async def relaunched(client, writer: HostedWriter, *, intent: str = "restore", register: bool = True) -> dict:
    """Desktop main's relaunch of the writer, and the new process's registration on the conversation it resumes."""
    response = await relaunch(client=client, session_id=writer.session_id, intent=intent, seq=writer.seq)
    assert response.status_code == 200, response.text
    answer = response.json()
    assert answer["ask_first"] is True
    writer.seq = answer["launch_seq"]
    if register:
        await codex_registers(client, writer.session_id, writer.seq,
                              **{**writer.spawn, "harness_session_id": answer["harness_session_id"]})
    return answer


def move_tab(writer: HostedWriter, conversation: str) -> None:
    """The tab's conversation moves and nothing withdraws its plan, as on a path the hook adapter doesn't report as
    a new conversation: the person can still see the plan's card, and the agent can still hand off."""
    with write_transaction(db_uri=writer.db_uri) as db:
        db.get(FactoryHostedTab, writer.session_id).harness_session_id = conversation


def new_conversation(writer: HostedWriter, conversation: str) -> list[str]:
    """Codex's SessionStart after ``/new`` or ``/resume`` in the tab, as the hook adapter takes it in one write: the
    tab moves to ``conversation`` and the open plan an earlier conversation reported is withdrawn."""
    with write_transaction(db_uri=writer.db_uri) as db:
        db.get(FactoryHostedTab, writer.session_id).harness_session_id = conversation
        return withdraw_hosted_plan_on_conversation_change(
            session=db, session_id=writer.session_id, conversation=conversation,
        )


def approved_plan_seq(writer: HostedWriter) -> int | None:
    with read_transaction(db_uri=writer.db_uri) as db:
        return db.get(FactoryHostedTab, writer.session_id).approved_plan_seq


def kept_cards_of(writer: HostedWriter) -> list[AskRow]:
    with read_transaction(db_uri=writer.db_uri) as db:
        return list(db.exec(select(AskRow).where(AskRow.session_id == writer.session_id, AskRow.kind == "kept_ask")))


def withdrawal_reasons(writer: HostedWriter, plan: AskRow) -> list[str]:
    return [event.data["reason"] for event in events_after(db_uri=writer.db_uri, after=0)
            if event.kind == "ask.withdrawn" and event.data.get("ask_id") == plan.ask_id]


@pytest.mark.parametrize("role", ["build", "debug", "review"])
async def test_a_hosted_writers_restore_takes_the_write_setting_only_after_its_plans_go(
    api, body, factory_home, parser_checkout, role,
):
    async with api as client:
        writer = await hosted_codex_writer(client, body, factory_home, role=role)
        pending = report_plan(writer)
        assert (await relaunched(client, writer))["plan_approved"] is False
        # The restore withdrew the plan, so the card the person still sees takes no go, and the agent's
        # work_item_get reads it withdrawn, which step_done's description answers with the same report again.
        assert (await approve_plan(client, pending)).status_code == 409
        assert withdrawal_reasons(writer, pending) == ["Agent relaunched"]
        # The restore followed no exit receipt, so the plan it cut off comes back in the Inbox as a kept card.
        kept = kept_cards_of(writer)
        assert [(card.state, card.kept_from, card.kept["cut"]) for card in kept] == [("open", pending.ask_id, "restart")]
        decisions = read_gate_decisions(db_uri=writer.db_uri, item=item_of(factory_home, writer.item_id),
                                        session_id=writer.session_id)
        assert (decisions["plan_review"]["gate_ask_id"], decisions["plan_review"]["state"]) == (pending.ask_id, "withdrawn")
        current = report_plan(writer)
        assert current.opened_seq > pending.opened_seq
        # The agent's new plan closes the kept copy of its old one.
        (card,) = kept_cards_of(writer)
        assert (card.state, withdrawal_reasons(writer, card)) == ("withdrawn", ["Superseded by a newer request"])
        assert (await approve_plan(client, current)).status_code == 200
        assert approved_plan_seq(writer) == current.opened_seq
        # An older go must neither grant write access by itself nor erase the current plan's approval.
        with write_transaction(db_uri=writer.db_uri) as db:
            go = db.exec(select(AskRow).where(AskRow.launch_session_id == writer.session_id)).one()
            go.go_pick = {**go.go_pick, "ask_first": False}
        await codex_exits(client, writer.session_id, writer.seq, exit_code=1)
        answer = await relaunched(client, writer, intent="resume")
        assert (answer["harness_session_id"], answer["ask_first"], answer["plan_approved"]) == (CODEX_CONVERSATION, True, True)
        assert (await relaunched(client, writer))["plan_approved"] is True


async def test_only_the_current_hosted_plan_click_restores_write_access(api, body, factory_home, parser_checkout):
    async with api as client:
        writer = await hosted_codex_writer(client, body, factory_home)
        current = report_plan(writer)
        assert (await approve_plan(client, current)).status_code == 200
        assert (await relaunched(client, writer))["plan_approved"] is True
        # The tab's pointer is the record of the go. A store without it, as after a rollback, resumes read-only
        # until the agent reports its plan again and the person approves it once more.
        with write_transaction(db_uri=writer.db_uri) as db:
            db.get(FactoryHostedTab, writer.session_id).approved_plan_seq = None
        assert (await relaunched(client, writer))["plan_approved"] is False
        again = report_plan(writer)
        assert again.opened_seq > current.opened_seq
        assert (await approve_plan(client, again)).status_code == 200
        assert (await relaunched(client, writer))["plan_approved"] is True
        revised = report_plan(writer, PLAN + " in the parser")
        assert revised.opened_seq > again.opened_seq
        assert (await relaunched(client, writer))["plan_approved"] is False
        assert (await approve_plan(client, revised)).status_code == 409


async def test_a_reopen_after_a_hosted_plans_go_resumes_read_only(api, body, factory_home, parser_checkout):
    """A Reopen is a new start of the session, so the go it followed no longer counts, even when no process
    registered on it and the tab still holds the go's pointer. Start again can't follow a plan: it follows only
    Codex's trust step, whose process gets none of Cowork's tools."""
    async with api as client:
        writer = await hosted_codex_writer(client, body, factory_home)
        plan = report_plan(writer)
        assert (await approve_plan(client, plan)).status_code == 200
        await codex_exits(client, writer.session_id, writer.seq, exit_code=1)
        reopened = await relaunched(client, writer, intent="reopen", register=False)
        assert (reopened["harness_session_id"], reopened["plan_approved"]) == (CODEX_CONVERSATION, False)
        assert approved_plan_seq(writer) == plan.opened_seq
        resumed = await relaunched(client, writer, intent="resume")
        assert (resumed["harness_session_id"], resumed["plan_approved"]) == (CODEX_CONVERSATION, False)
        assert (await relaunched(client, writer))["plan_approved"] is False


async def test_a_reopen_sets_ask_in_the_inbox_on_an_older_go_and_a_restore_keeps_it(
    api, body, factory_home, parser_checkout,
):
    """An older build recorded the go with Ask in the Inbox off. The person reopens the ended agent from the tray, so
    it starts as a new go does, and the go keeps that for the agent's later restore (``relaunched`` reads it)."""
    async with api as client:
        writer = await hosted_codex_writer(client, body, factory_home)
        with write_transaction(db_uri=writer.db_uri) as db:
            go = db.exec(select(AskRow).where(AskRow.launch_session_id == writer.session_id)).one()
            go.go_pick = {name: value for name, value in go.go_pick.items() if name != "ask_first"}
            db.add(go)
            ask_id = go.ask_id
        await codex_exits(client, writer.session_id, writer.seq)
        await relaunched(client, writer, intent="reopen")
        with read_transaction(db_uri=writer.db_uri) as db:
            assert db.get(AskRow, ask_id).go_pick["ask_first"] is True
        await relaunched(client, writer)


async def test_a_hosted_plans_go_covers_only_the_conversation_that_reported_it(api, body, factory_home, parser_checkout):
    async with api as client:
        writer = await hosted_codex_writer(client, body, factory_home)
        plan = report_plan(writer)
        assert (await approve_plan(client, plan)).status_code == 200
        # /new keeps the answered plan, and the restore resumes the new conversation read-only.
        assert new_conversation(writer, NEXT_CONVERSATION) == []
        answer = await relaunched(client, writer)
        assert (answer["harness_session_id"], answer["plan_approved"]) == (NEXT_CONVERSATION, False)
        # The new conversation's own plan takes its own go.
        current = report_plan(writer)
        assert current.conversation_id == NEXT_CONVERSATION
        assert (await approve_plan(client, current)).status_code == 200
        assert (await relaunched(client, writer))["plan_approved"] is True


async def test_a_refused_hosted_plan_approval_leaves_a_restore_read_only(api, body, factory_home, parser_checkout):
    async with api as client:
        writer = await hosted_codex_writer(client, body, factory_home)
        plan = report_plan(writer)
        stale = await client.post(f"/api/v1/factory/asks/{plan.ask_id}/answer", headers=START, json={
            "decision": "approve_review_edits", "opened_seq": plan.opened_seq - 1,
        })
        assert (stale.status_code, stale.json()["reason"]) == (409, "ask_reopened")
        # A plan from the conversation the tab left takes no go while it stays open.
        move_tab(writer, NEXT_CONVERSATION)
        moved = await approve_plan(client, plan)
        assert (moved.status_code, moved.json()["reason"]) == (409, "go_changed")
        move_tab(writer, CODEX_CONVERSATION)
        assert approved_plan_seq(writer) is None
        assert (await relaunched(client, writer))["plan_approved"] is False


async def test_a_plan_reported_before_the_tabs_conversation_reached_cowork_grants_no_write_setting(
    api, body, factory_home, parser_checkout,
):
    """Its Inbox go stands for the running process, but it names no conversation for a restore to resume."""
    async with api as client:
        writer = await hosted_codex_writer(client, body, factory_home, conversation=None)
        plan = report_plan(writer)
        assert plan.conversation_id is None
        move_tab(writer, CODEX_CONVERSATION)
        assert (await approve_plan(client, plan)).status_code == 200
        assert approved_plan_seq(writer) == plan.opened_seq
        answer = await relaunched(client, writer)
        assert (answer["harness_session_id"], answer["plan_approved"]) == (CODEX_CONVERSATION, False)


# A conversation change in the tab, and the plan the earlier conversation reported.


async def test_a_new_conversation_withdraws_the_open_plan_an_earlier_one_reported(
    api, body, factory_home, parser_checkout,
):
    """The person can approve a Codex tab's plan only in the conversation that reported it, so after /new its card
    closes, and the agent hands off or reports its plan again."""
    async with api as client:
        writer = await hosted_codex_writer(client, body, factory_home)
        plan = report_plan(writer)
        # A start that names the plan's own conversation keeps it.
        assert new_conversation(writer, CODEX_CONVERSATION) == []
        assert new_conversation(writer, NEXT_CONVERSATION) == [plan.ask_id]
        assert withdrawal_reasons(writer, plan) == [CONVERSATION_CHANGED]
        assert (await approve_plan(client, plan)).status_code == 409
        # The hand-off waits on no card that nobody can answer.
        handed = hand_off(writer)
        assert handed["gate_ask_id"] != plan.ask_id
        with read_transaction(db_uri=writer.db_uri) as db:
            assert db.get(AskRow, handed["gate_ask_id"]).handoff["kind"] == "next"


async def test_a_new_conversation_withdraws_a_plan_that_named_no_conversation_and_keeps_an_answered_one(
    api, body, factory_home, parser_checkout,
):
    async with api as client:
        writer = await hosted_codex_writer(client, body, factory_home, conversation=None)
        unnamed = report_plan(writer)
        assert unnamed.conversation_id is None
        assert new_conversation(writer, CODEX_CONVERSATION) == [unnamed.ask_id]
        current = report_plan(writer)
        assert current.conversation_id == CODEX_CONVERSATION
        assert (await approve_plan(client, current)).status_code == 200
        assert new_conversation(writer, NEXT_CONVERSATION) == []
        with read_transaction(db_uri=writer.db_uri) as db:
            assert db.get(AskRow, current.ask_id).state == "answered"


def codex_hook(writer: HostedWriter, name: str, conversation: str, **fields) -> None:
    """One Codex hook from the writer's process, through the hook adapter, as the private socket hands it over."""
    payload = CODEX_HOOK_INPUT.validate_python({"session_id": conversation, "hook_event_name": name, **fields})
    assert store_hook(hook=ReceivedHook(
        capability=CapabilityRecord(purpose="hooks", session_id=writer.session_id, scope=writer.scope()),
        payload=payload, received_at=datetime.now(UTC),
    ))


def tab_conversation(writer: HostedWriter) -> str | None:
    with read_transaction(db_uri=writer.db_uri) as db:
        return db.get(FactoryHostedTab, writer.session_id).harness_session_id


@pytest.mark.parametrize("first_hook", ["SessionStart", "UserPromptSubmit"])
async def test_a_sessionstart_under_a_new_id_withdraws_the_earlier_conversations_open_plan(
    api, body, factory_home, parser_checkout, first_hook,
):
    """The user types /new before approving the plan. Codex's SessionStart under the new id moves the tab and, in
    the same write, closes the plan's card, so the agent's hand-off waits on no card that nobody can answer. When
    that SessionStart never reached Cowork, as in a sidecar restart, the new conversation's first hook, the user's
    next prompt, does the same."""
    async with api as client:
        writer = await hosted_codex_writer(client, body, factory_home)
        codex_hook(writer, "SessionStart", CODEX_CONVERSATION, source="startup")
        codex_hook(writer, "UserPromptSubmit", CODEX_CONVERSATION, turn_id="turn-1", prompt="plan it")
        plan = report_plan(writer)
        assert plan.conversation_id == CODEX_CONVERSATION
        # Must stay free: a start that names the plan's own conversation, as /resume of it in the tab, keeps it.
        codex_hook(writer, "SessionStart", CODEX_CONVERSATION, source="resume")
        assert withdrawal_reasons(writer, plan) == []
        if first_hook == "SessionStart":
            codex_hook(writer, "SessionStart", NEXT_CONVERSATION, source="startup")
        else:
            codex_hook(writer, "UserPromptSubmit", NEXT_CONVERSATION, turn_id="turn-2", prompt="go on")
        assert tab_conversation(writer) == NEXT_CONVERSATION
        assert withdrawal_reasons(writer, plan) == [CONVERSATION_CHANGED]
        assert (await approve_plan(client, plan)).status_code == 409
        handed = hand_off(writer)
        assert handed["gate_ask_id"] != plan.ask_id
        with read_transaction(db_uri=writer.db_uri) as db:
            assert db.get(AskRow, handed["gate_ask_id"]).handoff["kind"] == "next"


async def test_a_plan_reported_before_the_first_id_stays_open_until_the_conversation_changes(
    api, body, factory_home, parser_checkout,
):
    """The plan names no conversation, since the agent reported it before the tab's first id reached Cowork. Only a
    move to another conversation closes it: the first id and a later start under that same id keep it."""
    async with api as client:
        writer = await hosted_codex_writer(client, body, factory_home, conversation=None)
        plan = report_plan(writer)
        assert plan.conversation_id is None
        codex_hook(writer, "SessionStart", CODEX_CONVERSATION, source="startup")
        codex_hook(writer, "UserPromptSubmit", CODEX_CONVERSATION, turn_id="turn-1", prompt="plan it")
        codex_hook(writer, "SessionStart", CODEX_CONVERSATION, source="resume")
        assert withdrawal_reasons(writer, plan) == []
        codex_hook(writer, "SessionStart", NEXT_CONVERSATION, source="clear")
        assert withdrawal_reasons(writer, plan) == [CONVERSATION_CHANGED]


async def test_a_plan_the_new_conversation_reports_again_takes_its_go_after_a_sessionstart_moved_the_tab(
    api, body, factory_home, parser_checkout,
):
    async with api as client:
        writer = await hosted_codex_writer(client, body, factory_home)
        codex_hook(writer, "SessionStart", CODEX_CONVERSATION, source="startup")
        stale = report_plan(writer)
        codex_hook(writer, "SessionStart", NEXT_CONVERSATION, source="startup")
        current = report_plan(writer)
        assert (current.conversation_id, withdrawal_reasons(writer, stale)) == (NEXT_CONVERSATION, [CONVERSATION_CHANGED])
        assert (await approve_plan(client, current)).status_code == 200
        # Must stay free: the answered plan outlives a later move, which restores without its write setting.
        codex_hook(writer, "SessionStart", CODEX_CONVERSATION, source="resume")
        with read_transaction(db_uri=writer.db_uri) as db:
            assert db.get(AskRow, current.ask_id).state == "answered"
        assert (await relaunched(client, writer))["plan_approved"] is False


@pytest.mark.parametrize("role", ["build", "debug"])
async def test_a_hand_off_held_by_an_open_plan_tells_the_agent_to_report_it_again(
    api, body, factory_home, parser_checkout, role,
):
    """Its Plan ask stays open while a conversation that no hook reported runs in the tab, so the agent's hand-off
    gets ``gate_open``. The hint names the report that opens a plan the person can approve."""
    async with api as client:
        writer = await hosted_codex_writer(client, body, factory_home, role=role)
        stale = report_plan(writer)
        move_tab(writer, NEXT_CONVERSATION)
        with pytest.raises(HandoffError) as refused:
            hand_off(writer)
        assert str(refused.value) == "gate_open"
        assert f'step_done(agent_step="{PLAN_STEPS[role]}", summary=...)' in refused.value.hint
        current = report_plan(writer)
        assert current.conversation_id == NEXT_CONVERSATION
        assert withdrawal_reasons(writer, stale) == ["Plan revised"]
        assert (await approve_plan(client, current)).status_code == 200


async def test_a_hand_off_held_by_another_open_gate_gets_no_plan_hint(api, body, factory_home, parser_checkout):
    async with api as client:
        writer = await hosted_codex_writer(client, body, factory_home)
        step_done(session_id=writer.session_id, scope=writer.scope(),
                  args=StepDoneInput(agent_step="sign_off", summary="Ready for sign-off"))
        with pytest.raises(HandoffError) as refused:
            hand_off(writer)
        assert (str(refused.value), refused.value.hint) == ("gate_open", None)


async def test_a_codex_builds_submitted_sign_off_outlives_a_restore(
    api, body, factory_home, tmp_path, add_work_item_project_resources,
):
    """Build waits at its sign-off when Cowork quits: the restore keeps the sign-off open, since Sign off and
    Send back need no process."""
    from tests.factory.test_handoff_answers import _submit_draft

    checkout = make_repository(tmp_path, "parser")
    add_work_item_project_resources(RepositoryResource(
        id="parser", name="parser", source_url="https://github.com/example/parser",
        local_path=str(checkout), default_branch="staging",
    ))
    async with api as client:
        item_id, _ = await _start_item(client, body, "feature")
        await _gate(client, item_id)
        card = _only_card(factory_home)
        assert (await _branch_start(client, card, pick=CODEX)).status_code == 200, card.ask_id
        build, seq = await codex_go(client, card.ask_id)
        prepared = await client.post("/api/v1/factory/worktrees", headers=WINDOW, json={
            "work_item_id": item_id, "flow_agent": "build", "ask_id": card.ask_id, "opened_seq": card.opened_seq,
            "session_id": build, "expected_holder_session_id": None, "env": {},
        })
        assert prepared.status_code == 200, prepared.text
        folder = prepared.json()["worktrees"][0]
        await codex_registers(client, build, seq, cwd=folder["path"], worktree=folder["worktree_id"])
        sign_off = _submit_draft(db_uri=factory_home.db_uri, item=item_of(factory_home, item_id), sid=build,
                                 draft="Built the parser change; tests pass.")
        posted = await client.post(HOSTED_TAB_EXIT_PATH.format(session_id=build), headers=seq_headers(seq=seq),
                                   json={"quitting": True, "exit_code": None, "pid": PID})
        assert posted.status_code == 204, posted.text
        restored = await relaunch(client=client, session_id=build, intent="restore", seq=seq)
        assert restored.status_code == 200, restored.text
        assert _row(factory_home, sign_off.ask_id).state == "open"
        assert _only_card(factory_home).ask_id == sign_off.ask_id
        assert (await _answer(client, _only_card(factory_home), "sign_off")).status_code == 200


async def build_relaunched_at_its_sign_off(
    client, body, home, tmp_path, add_work_item_project_resources, **restore,
) -> tuple[str, str, int, OpenAsk, dict]:
    """A Codex tab Build that waits at its submitted sign-off when Cowork quits, and the restore of the next start,
    whose process hasn't registered. It returns the work item's id, Build's session id, the restore's launch seq, the
    sign-off and the tab's spawn record."""
    from tests.factory.test_handoff_answers import _submit_draft

    checkout = make_repository(tmp_path, "parser")
    add_work_item_project_resources(RepositoryResource(
        id="parser", name="parser", source_url="https://github.com/example/parser",
        local_path=str(checkout), default_branch="staging",
    ))
    item_id, _ = await _start_item(client, body, "feature")
    await _gate(client, item_id)
    card = _only_card(home)
    assert (await _branch_start(client, card, pick=CODEX)).status_code == 200, card.ask_id
    build, seq = await codex_go(client, card.ask_id)
    prepared = await client.post("/api/v1/factory/worktrees", headers=WINDOW, json={
        "work_item_id": item_id, "flow_agent": "build", "ask_id": card.ask_id, "opened_seq": card.opened_seq,
        "session_id": build, "expected_holder_session_id": None, "env": {},
    })
    assert prepared.status_code == 200, prepared.text
    folder = prepared.json()["worktrees"][0]
    spawn = {"cwd": folder["path"], "worktree": folder["worktree_id"], "harness_session_id": CODEX_CONVERSATION}
    await codex_registers(client, build, seq, **spawn)
    sign_off = _submit_draft(db_uri=home.db_uri, item=item_of(home, item_id), sid=build,
                             draft="Built the parser change; tests pass.")
    posted = await client.post(HOSTED_TAB_EXIT_PATH.format(session_id=build), headers=seq_headers(seq=seq),
                               json={"quitting": True, "exit_code": None, "pid": PID})
    assert posted.status_code == 204, posted.text
    restored = await relaunch(client=client, session_id=build, intent="restore", seq=seq, **restore)
    assert restored.status_code == 200, restored.text
    return item_id, build, restored.json()["launch_seq"], sign_off, spawn


async def build_in_a_trust_step_in_place_of_its_restore(
    client, body, home, tmp_path, add_work_item_project_resources,
) -> tuple[str, str, int, OpenAsk]:
    """A Codex tab Build at its submitted sign-off after a restart. Codex doesn't trust Cowork's hooks, so desktop
    main runs Codex's trust step in place of the restore's ``codex resume``. It returns the work item's id, Build's
    session id, the trust step's launch seq and the sign-off."""
    item_id, build, seq, sign_off, spawn = await build_relaunched_at_its_sign_off(
        client, body, home, tmp_path, add_work_item_project_resources)
    await codex_registers(client, build, seq, **spawn, trust_step=True)
    return item_id, build, seq, sign_off


@pytest.mark.parametrize("exit_code", [0, 1, None])
async def test_a_codex_builds_submitted_sign_off_outlives_a_trust_step_in_place_of_its_restore(
    api, body, factory_home, tmp_path, add_work_item_project_resources, exit_code,
):
    """The trust step that desktop main runs in place of Build's restore runs no agent, so its own exit keeps the
    sign-off the restore kept, and Start again resumes Build with the sign-off still open."""
    async with api as client:
        _, build, seq, sign_off = await build_in_a_trust_step_in_place_of_its_restore(
            client, body, factory_home, tmp_path, add_work_item_project_resources)
        await codex_exits(client, build, seq, exit_code=exit_code)
        assert _row(factory_home, sign_off.ask_id).state == "open"
        resumed = await relaunch(client=client, session_id=build, intent="resume", seq=seq)
        assert resumed.status_code == 200, resumed.text
        assert (resumed.json()["trust_step"], resumed.json()["harness_session_id"]) == (False, CODEX_CONVERSATION)
        assert _only_card(factory_home).ask_id == sign_off.ask_id
        assert (await _answer(client, _only_card(factory_home), "sign_off")).status_code == 200


async def test_a_quit_of_a_trust_step_keeps_a_codex_builds_submitted_sign_off_beside_a_page_question(
    api, body, factory_home, tmp_path, add_work_item_project_resources,
):
    """A Library page's question outlives relaunches, so the quit of the trust step in place of Build's restore
    interrupts the agent. That process ran no agent, so the quit keeps the sign-off, as the trust step's own exit
    does."""
    async with api as client:
        item_id, build, seq, sign_off = await build_in_a_trust_step_in_place_of_its_restore(
            client, body, factory_home, tmp_path, add_work_item_project_resources)
        page_question = get_ask_broker(db_uri=factory_home.db_uri).open(
            ask=Ask(ask_id="pq_findings", kind="question", session_id=build, work_item_id=item_id, harness=None,
                    summary="Which parser?", questions=[AskQuestion(text="Which parser?")], answerable_in=["inbox"],
                    page_id="pg_findings", item_key="q1", line=3),
            user_id=OWNER, project_id=item_of(factory_home, item_id).project_id, source="sidecar",
        )
        assert page_question is not None
        posted = await client.post(HOSTED_TAB_EXIT_PATH.format(session_id=build), headers=seq_headers(seq=seq),
                                   json={"quitting": True, "exit_code": None, "pid": PID})
        assert posted.status_code == 204, posted.text
    assert [event.kind for event in events_after(db_uri=factory_home.db_uri, after=0)
            if event.session_id == build and event.seq > seq][-1:] == ["interrupted"]
    assert (_row(factory_home, page_question.ask_id).state, _row(factory_home, sign_off.ask_id).state) == (
        "open", "open")


def agent_line(home, session_id: str) -> tuple[str, str, str | None]:
    """The agent's state, line and action on its Agents row."""
    with read_transaction(db_uri=home.db_uri) as db:
        row = stored_projection(session=db, session_id=session_id)
    return row.state, row.line_code, row.action_code


def ends_after(home, session_id: str, seq: int) -> list[tuple[str, str | None]]:
    return [(event.kind, event.data.get("reason")) for event in events_after(db_uri=home.db_uri, after=seq)
            if event.session_id == session_id and event.kind in ("failed", "interrupted", "session.ended")]


@pytest.mark.parametrize("telemetry", ["cowork", "user_exporter"])
@pytest.mark.parametrize(("exit_code", "registered"), [(1, True), (1, False), (None, False)])
async def test_a_codex_build_that_never_came_back_keeps_its_sign_off_and_resumes(
    api, body, factory_home, tmp_path, add_work_item_project_resources, telemetry, exit_code, registered,
):
    """Codex refuses the restore's ``codex resume``, then a Resume's, before the agent runs. The exit can reach the
    sidecar before the spawn record does. Each time the row says the agent isn't back and offers Resume, the sign-off
    stays open with no ended card beside it, and Sign off moves the work item on."""
    async with api as client:
        _, build, seq, sign_off, spawn = await build_relaunched_at_its_sign_off(
            client, body, factory_home, tmp_path, add_work_item_project_resources, telemetry=telemetry)
        for relaunched in ("restore", "resume"):
            if registered:
                await codex_registers(client, build, seq, **spawn)
            await codex_exits(client, build, seq, exit_code=exit_code)
            assert agent_line(factory_home, build) == ("stopped", "not_back", "resume"), relaunched
            assert ends_after(factory_home, build, seq) == [("session.ended", "not_back")], relaunched
            assert ended_cards(factory_home, build) == []
            assert _only_card(factory_home).ask_id == sign_off.ask_id
            preview = await client.get(SESSION_RESUME_PATH.format(session_id=build), headers=START_HEADERS)
            assert preview.status_code == 200, preview.text
            resumed = await relaunch(client=client, session_id=build, intent="resume", seq=seq, telemetry=telemetry)
            assert resumed.status_code == 200, resumed.text
            assert resumed.json()["harness_session_id"] == CODEX_CONVERSATION
            seq = resumed.json()["launch_seq"]
        assert (await _answer(client, _only_card(factory_home), "sign_off")).status_code == 200


async def test_a_codex_build_that_came_back_and_then_failed_reads_failed(
    api, body, factory_home, tmp_path, add_work_item_project_resources,
):
    """The restore's process reported its conversation, so its later error exit is the agent's own failure."""
    async with api as client:
        item_id, build, seq, sign_off, spawn = await build_relaunched_at_its_sign_off(
            client, body, factory_home, tmp_path, add_work_item_project_resources)
        await codex_registers(client, build, seq, **spawn)
        writer = HostedWriter(db_uri=factory_home.db_uri, item_id=item_id, project_id=body["project_id"],
                              session_id=build, role="build", seq=seq, spawn=spawn)
        codex_hook(writer, "SessionStart", CODEX_CONVERSATION, source="resume")
        await codex_exits(client, build, seq, exit_code=1)
        assert agent_line(factory_home, build)[:2] == ("failed", "failed_exit")
        assert ends_after(factory_home, build, seq) == [("failed", "process_exit"), ("session.ended", "process_exit")]
        assert _row(factory_home, sign_off.ask_id).state == "withdrawn"


@pytest.mark.parametrize("harness", ["codex_tab", "claude_code"])
async def test_stop_at_a_submitted_sign_off_keeps_the_conversation_and_the_card_through_quit_and_resume(
    api, body, factory_home, parser_checkout, harness,
):
    from cowork.factory.contract import SESSION_RESUME_RECEIPT_PATH, STOP_NOW_PATH
    from cowork.factory.events import SessionStarted, SessionStartedData, TurnEnded, TurnEndedData
    from tests.factory.test_handoff_answers import _submit_draft
    from tests.factory.test_hosted_tab_relaunch import Agent, exited
    from tests.factory.test_session_resume import confirm, preview

    async with api as client:
        writer = (await hosted_codex_writer(client, body, factory_home) if harness == "codex_tab"
                  else await hosted_claude_writer(client, body, factory_home, conversation=str(uuid4())))
        sid = writer.session_id
        conversation = writer.spawn["harness_session_id"]
        scope = dict(user_id=OWNER, project_id=writer.project_id, work_item_id=writer.item_id, session_id=sid,
                     harness=harness, harness_session_id=conversation, source="hook")
        append_event(db_uri=writer.db_uri, event=TurnStarted(
            **scope, data=TurnStartedData(turn_index=1, opened_by="user"),
        ))
        card = _submit_draft(db_uri=writer.db_uri, item=item_of(factory_home, writer.item_id), sid=sid,
                             draft="Built the parser change and checked the tests.")
        append_event(db_uri=writer.db_uri, event=TurnEnded(**scope, data=TurnEndedData(turn_index=1, reason="stop")))
        stopped = await client.post(STOP_NOW_PATH, headers=DESKTOP, json={"session_id": sid})
        assert stopped.status_code == 200 and stopped.json()["commands"] == [], stopped.text
        assert agent_line(factory_home, sid) == ("stopped", "stopped", "resume")
        assert _only_card(factory_home).ask_id == card.ask_id

        agent = Agent(session_id=sid, launch_seq=writer.seq, conversation=conversation)
        await exited(client=client, agent=agent, quitting=True, pid=PID)
        refused = await relaunch(client=client, session_id=sid, intent="restore", seq=writer.seq)
        assert (refused.status_code, refused.json()["detail"]) == (409, "not_restorable")
        shown = await preview(client=client, session_id=sid)
        assert shown.status_code == 200, shown.text
        confirmed = await confirm(client=client, session_id=sid, revision=shown.json()["revision"])
        assert confirmed.status_code == 200, confirmed.text
        target = confirmed.json()["agent"]
        assert (target["state"], target["harness_session_id"], target["pid"]) == ("stopped", conversation, None)
        resumed = await relaunch(client=client, session_id=sid, intent="resume", seq=writer.seq,
                                 prompt_follows=harness == "claude_code")
        assert resumed.status_code == 200, resumed.text
        assert resumed.json()["harness_session_id"] == conversation
        seq = resumed.json()["launch_seq"]
        spawn = {**codex_spawn(), **writer.spawn} if harness == "codex_tab" else writer.spawn
        registered = await client.put(HOSTED_TAB_PATH.format(session_id=sid), headers=seq_headers(seq=seq),
                                      json={**spawn, "pid": PID + 1})
        assert registered.status_code == 204, registered.text
        append_event(db_uri=writer.db_uri, event=SessionStarted(**scope, data=SessionStartedData(cwd=spawn["cwd"])))
        turn = append_event(db_uri=writer.db_uri, event=TurnStarted(
            **scope, data=TurnStartedData(turn_index=2, opened_by="user", prompt=target["input"]),
        ))
        receipt = await client.post(SESSION_RESUME_RECEIPT_PATH.format(session_id=sid), headers=START_HEADERS,
                                    json={"launch_seq": seq, "turn_seq": turn.row.seq})
        assert receipt.status_code == 204, receipt.text
        assert agent_line(factory_home, sid)[0] == "working"
        assert _only_card(factory_home).ask_id == card.ask_id
        answered = await _answer(client, card, "sign_off")
        assert answered.status_code == 200, answered.text
        assert _row(factory_home, card.ask_id).state == "answered"


@pytest.mark.parametrize("harness", ["codex_tab", "claude_code"])
async def test_a_quit_in_the_middle_of_a_turn_keeps_the_builds_submitted_sign_off(
    api, body, factory_home, parser_checkout, harness,
):
    """The person typed to Build after it submitted its sign-off, and quit Cowork while that turn ran. The next
    start's restore keeps the sign-off, and Sign off moves the work item on."""
    from tests.factory.test_handoff_answers import _submit_draft

    async with api as client:
        writer = (await hosted_codex_writer(client, body, factory_home) if harness == "codex_tab"
                  else await hosted_claude_writer(client, body, factory_home, conversation=str(uuid4())))
        sign_off = _submit_draft(db_uri=factory_home.db_uri, item=item_of(factory_home, writer.item_id),
                                 sid=writer.session_id, draft="Built the parser change; tests pass.")
        append_event(db_uri=factory_home.db_uri, event=TurnStarted(
            user_id=OWNER, project_id=writer.project_id, session_id=writer.session_id, work_item_id=writer.item_id,
            harness=harness, source="hook", harness_session_id=writer.spawn["harness_session_id"],
            data=TurnStartedData(turn_index=7, opened_by="user"),
        ))
        posted = await client.post(HOSTED_TAB_EXIT_PATH.format(session_id=writer.session_id),
                                   headers=seq_headers(seq=writer.seq),
                                   json={"quitting": True, "exit_code": None, "pid": PID})
        assert posted.status_code == 204, posted.text
        assert ends_after(factory_home, writer.session_id, writer.seq) == [("interrupted", None)]
        assert _row(factory_home, sign_off.ask_id).state == "open"
        restored = await relaunch(client=client, session_id=writer.session_id, intent="restore", seq=writer.seq)
        assert restored.status_code == 200, restored.text
        assert _only_card(factory_home).ask_id == sign_off.ask_id
        assert (await _answer(client, _only_card(factory_home), "sign_off")).status_code == 200


async def hosted_claude_writer(client, body, home, *, conversation: str) -> HostedWriter:
    """A Build started on Claude Code with Ask in the Inbox, in its worktrees, its process registered on
    ``conversation``."""
    item_id, _ = await _start_item(client, body, "feature")
    await _gate(client, item_id)
    card = _only_card(home)
    started = await _branch_start(client, card, pick={**PICK, "harness": "claude_code", "launch_mode": "own_login",
                                                       "ask_first": True})
    assert started.status_code == 200, started.text
    session_id = str(uuid4())
    go = await client.post(GO_CHECK_PATH, headers=DESKTOP, json={
        "ask_id": card.ask_id, "session_id": session_id, "telemetry": "cowork", "harness_version": "2.1.351",
    })
    assert go.status_code == 200, go.text
    assert (go.json()["ask_first"], go.json()["plan_approved"]) == (True, False)
    seq = go.json()["launch_seq"]
    prepared = await client.post("/api/v1/factory/worktrees", headers=WINDOW, json={
        "work_item_id": card.work_item_id, "flow_agent": "build", "ask_id": card.ask_id,
        "opened_seq": card.opened_seq, "session_id": session_id, "expected_holder_session_id": None, "env": {},
    })
    assert prepared.status_code == 200, prepared.text
    folders = prepared.json()["worktrees"]
    spawn = {"harness_session_id": conversation, "pid": PID, "cwd": folders[0]["path"],
             "worktree": folders[0]["worktree_id"], "extra_dirs": [entry["path"] for entry in folders[1:]],
             "resume_effort": None, "permission_pick": "default", "cowork_tools": "flags"}
    put = await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=seq_headers(seq=seq), json=spawn)
    assert put.status_code == 204, put.text
    return HostedWriter(db_uri=home.db_uri, item_id=item_id, project_id=body["project_id"], session_id=session_id,
                        role="build", seq=seq, spawn=spawn)


def claude_plan(writer: HostedWriter, *, conversation: str, approved: Literal["no", "user", "auto", "unconfirmed"]) -> AskRow:
    """The writer's ExitPlanMode ask as its hook opens it, and as ``approved`` leaves it: ``user`` once the user's
    Approve plan reached the hook and the call's PostToolUse confirmed it, answered with its decision and recorded
    on the tab (``test_factory_hooks_transport`` drives that answer and record through the hook); ``auto`` once
    Auto approved it; ``unconfirmed`` once the user's answer reached the hook and no PostToolUse came."""
    mark = HookMatch(launch=writer.seq, conversation=id_digest(conversation), prompt=None, form=None, input=None,
                     origin="PermissionRequest", tool="ExitPlanMode", terminal_reason=None, agent=False, agent_id=None)
    opened = get_ask_broker(db_uri=writer.db_uri).open(
        ask=Ask(ask_id=str(uuid4()), kind="plan_review", summary="Plan", answerable_in=["inbox", "tab"],
                session_id=writer.session_id, work_item_id=writer.item_id, harness="claude_code", plan="# Plan"),
        user_id=OWNER, project_id=writer.project_id, source="hook", launch_seq=writer.seq,
        hook_match=mark.model_dump(mode="json"),
    )
    assert opened is not None
    with write_transaction(db_uri=writer.db_uri) as db:
        row = db.get(AskRow, opened.ask_id)
        if approved == "user":
            settle_in_transaction(session=db, row=row, decision="plan_accepted", source="hook", answered_in="inbox")
        elif approved == "auto":
            # Auto's approval records nothing on the tab (AskHold.records_plan_approval).
            settle_in_transaction(session=db, row=row, decision="plan_accepted", source="sidecar", answered_in="auto")
        elif approved == "unconfirmed":
            # The answer reached the hook, and no PostToolUse confirmed it before the process ended.
            row.decision = "plan_accepted"
        if approved in ("user", "unconfirmed"):
            db.get(FactoryHostedTab, writer.session_id).approved_plan_seq = row.opened_seq
        db.add(row)
        db.flush()
        db.expunge(row)
        return row


async def claude_relaunched(client, writer: HostedWriter, *, intent: str = "restore") -> dict:
    response = await relaunch(client=client, session_id=writer.session_id, intent=intent, seq=writer.seq)
    assert response.status_code == 200, response.text
    answer = response.json()
    writer.seq = answer["launch_seq"]
    put = await client.put(HOSTED_TAB_PATH.format(session_id=writer.session_id), headers=seq_headers(seq=writer.seq),
                           json=writer.spawn)
    assert put.status_code == 204, put.text
    return answer


async def test_a_claude_writers_relaunch_carries_the_users_plan_approval_until_a_reopen(
    api, body, factory_home, parser_checkout,
):
    """A Claude Code writer whose go picked Ask in the Inbox comes back with ``ask_first``, and with
    ``plan_approved`` once the user approved its newest plan in this conversation, so desktop main writes its
    worktree edit rules again. A newer plan, a moved conversation, a missing record and a Reopen each take it away."""
    conversation = str(uuid4())
    async with api as client:
        writer = await hosted_claude_writer(client, body, factory_home, conversation=conversation)
        claude_plan(writer, conversation=conversation, approved="no")
        answer = await claude_relaunched(client, writer)
        assert (answer["ask_first"], answer["plan_approved"]) == (True, False)
        claude_plan(writer, conversation=conversation, approved="user")
        assert (await claude_relaunched(client, writer))["plan_approved"] is True
        # The plan restart after an Effort change and a Resume after a crash both resume the conversation.
        await codex_exits(client, writer.session_id, writer.seq, exit_code=1)
        assert (await claude_relaunched(client, writer, intent="resume"))["plan_approved"] is True
        # The record is the approval: a store without it, as after a rollback, resumes asking for each edit.
        with write_transaction(db_uri=writer.db_uri) as db:
            seq = db.get(FactoryHostedTab, writer.session_id).approved_plan_seq
            db.get(FactoryHostedTab, writer.session_id).approved_plan_seq = None
        assert (await claude_relaunched(client, writer))["plan_approved"] is False
        with write_transaction(db_uri=writer.db_uri) as db:
            db.get(FactoryHostedTab, writer.session_id).approved_plan_seq = seq
        assert (await claude_relaunched(client, writer))["plan_approved"] is True
        # The tab moved to another conversation, as /clear does.
        move_tab(writer, str(uuid4()))
        assert (await claude_relaunched(client, writer))["plan_approved"] is False
        move_tab(writer, conversation)
        # A newer plan waits for its own approval.
        claude_plan(writer, conversation=conversation, approved="no")
        assert (await claude_relaunched(client, writer))["plan_approved"] is False
        claude_plan(writer, conversation=conversation, approved="user")
        assert (await claude_relaunched(client, writer))["plan_approved"] is True
        await codex_exits(client, writer.session_id, writer.seq, exit_code=0)
        assert (await client.post(SESSION_END_PATH.format(session_id=writer.session_id), headers=DESKTOP)).status_code == 204
        reopened = await relaunch(client=client, session_id=writer.session_id, intent="reopen", seq=writer.seq)
        assert reopened.status_code == 200, reopened.text
        assert reopened.json()["plan_approved"] is False
        # The reopen is a new start, so a restore after it resumes asking for each edit: before its process
        # registered, while the tab row still holds the approval's record, and after.
        writer.seq = reopened.json()["launch_seq"]
        restored = await relaunch(client=client, session_id=writer.session_id, intent="restore", seq=writer.seq)
        assert restored.status_code == 200, restored.text
        with read_transaction(db_uri=writer.db_uri) as db:
            assert db.get(FactoryHostedTab, writer.session_id).approved_plan_seq is not None
        assert restored.json()["plan_approved"] is False
        writer.seq = restored.json()["launch_seq"]
        put = await client.put(HOSTED_TAB_PATH.format(session_id=writer.session_id), headers=seq_headers(seq=writer.seq),
                               json=writer.spawn)
        assert put.status_code == 204, put.text
        assert (await claude_relaunched(client, writer))["plan_approved"] is False


async def test_only_the_users_confirmed_approval_of_the_newest_plan_carries_to_a_claude_writers_relaunch(
    api, body, factory_home, parser_checkout,
):
    """Auto's approval of a newer plan after the user's takes the edits away, since Auto grants no permission. An
    approval that no PostToolUse confirmed before the process ended never reached the agent: the restore withdraws
    the plan, so the relaunch asks again."""
    conversation = str(uuid4())
    async with api as client:
        writer = await hosted_claude_writer(client, body, factory_home, conversation=conversation)
        claude_plan(writer, conversation=conversation, approved="user")
        assert (await claude_relaunched(client, writer))["plan_approved"] is True
        claude_plan(writer, conversation=conversation, approved="auto")
        assert (await claude_relaunched(client, writer))["plan_approved"] is False
        claude_plan(writer, conversation=conversation, approved="unconfirmed")
        assert (await claude_relaunched(client, writer))["plan_approved"] is False
