"""A Codex tab (``codex_tab``) on a work item's hand-offs and first Start, through the real app: the start line it
records, its go's reservation and spawn-time advance, its trust step's End agent, and a Codex writer that holds the
branch. ``test_codex_tab.py`` covers the go check, the tab row and the relaunch on their own."""

from uuid import uuid4

import pytest

from cowork.capability_tokens import SessionScope
from cowork.coding.project_models import RepositoryResource
from cowork.factory.contract import GO_CHECK_PATH, HOSTED_TAB_EXIT_PATH, HOSTED_TAB_PATH, SESSION_END_PATH
from cowork.factory.event_stream import append_event
from cowork.factory.events import ConversationStarted, ConversationStartedData
from cowork.factory.go_records import CODEX_START_LINE_SHELL, CodexStartLineShell, codex_shell_line, record_go
from cowork.factory.handoffs import StepDoneInput, _proposal, step_done
from cowork.factory.kind_pick_contract import StartPrefill
from cowork.factory.models import AskRow, FactoryHostedTab
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_items import create_work_item, get_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory import test_launch_go, test_start_box
from tests.factory.engine_plan_steps import PLAN, approve_plan
from tests.factory.test_codex_tab import CODEX_CONVERSATION, CODEX_PICK, PID, codex_spawn
from tests.factory.test_handoff_answers import (
    _answer, _branch_start, _gate, _only_card, _projection_fields, _row, _set_state, _start_item,
)
from tests.factory.test_hosted_tab_relaunch import relaunch, seq_headers
from tests.factory.test_launch_go import DESKTOP, OWNER, WINDOW, open_next_agent
from tests.factory.test_start_box import PICK, START
from tests.factory.test_worktrees import make_repository

api = test_start_box.api
body = test_start_box.body
store = test_launch_go.store

#: The pick a hand-off's card sends for Codex · your sign-in.
CODEX = {"model": None, "effort": "high", "ultracode": False, "harness": "codex_tab"}
#: The general item's hand-off proposal on Claude Code, which ``resolve_start_prefill`` opens for this account.
ANSWER_LINE = (
    "Answer on work item 1 (general). Read it with work_item_get for wi_1, and load your Factory skills general and "
    "answer-question (in Claude Code, cowork-factory:general and cowork-factory:answer-question) and follow them."
)
#: The same agent's line on a Codex tab, which no Factory skill reaches.
CODEX_ANSWER_LINE = "Answer on work item 1 (general). Read it with work_item_get for wi_1."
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
    assert (card.proposal.harness, card.proposal.start_line) == ("claude_code", ANSWER_LINE)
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
        ask_id = posted.json()["proposal_ask_id"]
        assert "load your Factory skills docs and start-work" in _row(factory_home, ask_id).proposal["start_line"]
        await codex_go(client, ask_id)
    # The card shows the line for the harness it picks, which is the line the go records.
    row = _row(factory_home, ask_id)
    assert row.go_start_line == row.proposal["start_line_heads"]["codex_tab"]
    assert _row(factory_home, ask_id).go_start_line == (
        "Start work on work item 1 (docs). Read it with work_item_get for wi_1. Then save your findings with "
        "library_write. Save the draft on the item and open its sign-off with step_done(agent_step=\"sign_off\", summary=<draft>). "
        "Omit next and end your turn. Cowork opens the next prompt when the person signs off."
    )
    assert item_of(factory_home, "wi_1").prompts[-1].text == _row(factory_home, ask_id).go_start_line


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
    assert row.go_start_line.endswith("as start-work says. Omit next and end your turn. Cowork opens the next prompt when the person signs off.")


def test_a_hand_offs_proposal_carries_its_opening_words_on_each_harness_its_card_can_pick(store):
    """The card puts the picked harness's words in place of the shown harness's, and keeps the note after them."""
    item = create_work_item(db_uri=store.db_uri, owner_user_id=OWNER, project_id=store.project_id,
                            item=WorkItemCreate(title="Answer the question", work_kind="general"))
    opening = StartPrefill.model_validate({"prefill_source": "harness_default", "prefill": {
        "harness": "claude_code", "launch_mode": "own_login", "model": None, "effort": None, "mode": "manual",
    }})
    proposal = _proposal(item=item, next_agent="answer", note="Check the release notes first.", opening=opening,
                         update_page_id=None)
    codex_line = f"Answer on work item {item.number} (general). Read it with work_item_get for {item.id}."
    claude_line = codex_line.removesuffix(".") + (
        ", and load your Factory skills general and answer-question (in Claude Code, cowork-factory:general and "
        "cowork-factory:answer-question) and follow them."
    )
    assert proposal.start_line_heads == {
        "claude_code": claude_line, "codex_engine": claude_line, "codex_tab": codex_line,
    }
    assert proposal.start_line == claude_line + "\nCheck the release notes first."


async def hand_off_on(client, body, harness: str) -> str:
    """A general item whose Start work hands off to Answer, the hand-off proposed on ``harness``: the Start box's
    harness, which the hand-off falls back to when nothing else names one."""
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
    assert _row(factory_home, card.ask_id).go_start_line == CODEX_ANSWER_LINE + "\nCheck the release notes first."


async def test_a_hand_offs_codex_go_keeps_a_line_whose_opening_the_user_rewrote(api, body, factory_home):
    async with api as client:
        item_id, _ = await _start_item(client, body, "general")
        await _gate(client, item_id)
        card = _only_card(factory_home)
        rewritten = "Answer the question in work item 1, and load your docs skill."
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
    assert proposal.start_line.startswith(f"Build on work item {item.number} (feature).")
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
        assert advanced.prompts[-1].text == CODEX_ANSWER_LINE
        # The trust step's own exit leaves the agent for Start again, with no ended card.
        await codex_exits(client, session_id, seq)
        assert ended_cards(factory_home, session_id) == []
        again = await relaunch(client=client, session_id=session_id, intent="start_again", seq=seq)
        assert again.status_code == 200, again.text
        assert again.json()["start_line"] == CODEX_ANSWER_LINE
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
        assert (retry.status_code, retry.json()["start_line"]) == (200, CODEX_ANSWER_LINE)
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
        await _gate(client, item_id, "sign_off")
        assert (await _answer(client, _only_card(factory_home), "sign_off")).status_code == 200
        await _gate(client, item_id)
        review = _only_card(factory_home)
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
        # Review was offered by the person's sign-off. Ending Build releases its branch and keeps that prompt.
        assert (await client.post(SESSION_END_PATH.format(session_id=build), headers=DESKTOP)).status_code == 204
        await codex_exits(client, build, seq, exit_code=None)
        assert _only_card(factory_home).ask_id == review.ask_id
        assert holder(await preview()) == (None, False, None)



async def test_only_the_current_hosted_plan_click_restores_write_access(
    api, body, factory_home, tmp_path, add_work_item_project_resources,
):
    checkout = make_repository(tmp_path, "parser")
    add_work_item_project_resources(RepositoryResource(
        id="parser", name="parser", source_url="https://github.com/example/parser",
        local_path=str(checkout), default_branch="staging",
    ))
    db_uri = factory_home.db_uri
    async with api as client:
        item_id, _ = await _start_item(client, body, "feature")
        await _gate(client, item_id)
        card = _only_card(factory_home)
        started = await _branch_start(client, card, pick={**CODEX, "ask_first": True})
        assert started.status_code == 200, started.text
        writer, seq = await codex_go(client, card.ask_id)
        prepared = await client.post("/api/v1/factory/worktrees", headers=WINDOW, json={
            "work_item_id": item_id, "flow_agent": "build", "ask_id": card.ask_id, "opened_seq": card.opened_seq,
            "session_id": writer, "expected_holder_session_id": None, "env": {},
        })
        assert prepared.status_code == 200, prepared.text
        folders = prepared.json()["worktrees"]
        spawn = dict(cwd=folders[0]["path"], worktree=folders[0]["worktree_id"],
                     extra_dirs=[entry["path"] for entry in folders[1:]], harness_session_id=CODEX_CONVERSATION)
        await codex_registers(client, writer, seq, **spawn)

        def report(seq, summary):
            scope = SessionScope(db_uri=db_uri, user_id=OWNER, project_id=body["project_id"], work_item_id=item_id,
                                 harness="codex_tab", flow_agent="build", launch_mode=None, launch_seq=seq)
            receipt = step_done(session_id=writer, scope=scope, args=StepDoneInput(agent_step="plan", summary=summary))
            return _row(factory_home, receipt["gate_ask_id"])

        async def restart(seq, approved, intent="restore"):
            response = await relaunch(client=client, session_id=writer, intent=intent, seq=seq)
            assert response.status_code == 200, response.text
            answer = response.json()
            assert (answer["harness_session_id"], answer["ask_first"], answer["plan_approved"]) == (
                CODEX_CONVERSATION, True, approved)
            seq = answer["launch_seq"]
            await codex_registers(client, writer, seq, **spawn)
            return seq

        pending = report(seq, PLAN)
        seq = await restart(seq, False)
        assert (await approve_plan(client, pending)).status_code == 409
        append_event(db_uri=db_uri, event=ConversationStarted(
            user_id=OWNER, project_id=body["project_id"], session_id=writer, work_item_id=item_id,
            harness="codex_tab", source="hook", harness_session_id=CODEX_CONVERSATION,
            data=ConversationStartedData(opened_by="resume"),
        ))
        current = report(seq, PLAN)
        assert current.opened_seq > pending.opened_seq
        assert (await approve_plan(client, current)).status_code == 200
        with read_transaction(db_uri=db_uri) as db:
            assert db.get(FactoryHostedTab, writer).approved_plan_seq == current.opened_seq
        await codex_exits(client, writer, seq, exit_code=1)
        seq = await restart(seq, True, intent="resume")
        # An older store has the answered opening and its exact window receipt but neither pointer.
        with write_transaction(db_uri=db_uri) as db:
            db.get(FactoryHostedTab, writer).approved_plan_seq = None
            db.get(AskRow, current.ask_id).conversation_id = None
        seq = await restart(seq, True)
        with read_transaction(db_uri=db_uri) as db:
            assert db.get(FactoryHostedTab, writer).approved_plan_seq == current.opened_seq
        revised = report(seq, PLAN + " in the parser")
        assert revised.opened_seq > current.opened_seq
        await restart(seq, False)
        assert (await approve_plan(client, revised)).status_code == 409
