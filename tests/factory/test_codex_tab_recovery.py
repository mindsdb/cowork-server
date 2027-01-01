"""A Codex tab can still resume after a refused return. Exercise its row and pending work through the routes."""

import pytest

from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.ask_records import Ask, AskQuestion
from cowork.factory.contract import FACTORY_WORK_ITEMS_PATH, SESSION_END_PATH, STOP_NOW_PATH, WORK_ITEM_NEXT_AGENT_PATH
from cowork.factory.event_stream import append_event
from cowork.factory.events import TurnStarted, TurnStartedData
from cowork.factory.records_delete import delete_all_records
from tests.factory import test_factory_mcp, test_launch_go, test_linear_handoff, test_start_box
from tests.factory.draft_pr_world import BRIDGE
from tests.factory.test_codex_tab import CODEX_CONVERSATION, exit_tab, restored_idle_codex_tab, telemetry_started
from tests.factory.test_codex_tab_handoffs import (
    CODEX, agent_line, codex_go, codex_registers, ended_cards, ends_after, item_of,
)
from tests.factory.test_handoff_answers import _answer, _only_card, _row, _submit_draft
from tests.factory.test_hosted_tab_relaunch import relaunch
from tests.factory.test_launch_go import DESKTOP, OWNER
from tests.factory.test_skill_stops import open_design
from tests.factory.test_start_box import START

api = test_start_box.api
body = test_start_box.body
caller = test_factory_mcp.caller
linear_project = test_linear_handoff.linear_project
store = test_launch_go.store


async def _plan(web, body, tmp_path):
    response = await web.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={
        **body, "work_kind": "feature", "pick": CODEX,
    })
    assert response.status_code == 201, response.text
    item = response.json()
    sid, seq = await codex_go(web, item["proposal_ask_id"])
    spawn = dict(cwd=str(tmp_path), worktree=None, harness_session_id=CODEX_CONVERSATION)
    await codex_registers(web, sid, seq, **spawn)
    return item["id"], sid, seq, spawn


async def _restore_and_refuse(web, sid, seq, spawn):
    restored = await relaunch(client=web, session_id=sid, intent="restore", seq=seq)
    assert restored.status_code == 200, restored.text
    seq = restored.json()["launch_seq"]
    await codex_registers(web, sid, seq, **spawn)
    await exit_tab(web, session_id=sid, seq=seq, quitting=False, exit_code=1)
    return seq


async def test_signed_plan_still_owns_its_ticket_after_a_refused_restore(
    caller, api, body, factory_home, linear_project, tmp_path,
):
    """Sign off before Resume. The same Plan creates the one ticket and hands off to Build."""
    private = caller[2]
    private.headers["X-Cowork-MCP-Client"] = BRIDGE
    async with api as web:
        item_id, sid, seq, spawn = await _plan(web, body, tmp_path)
        draft = _submit_draft(db_uri=factory_home.db_uri, item=item_of(factory_home, item_id), sid=sid,
                              draft=test_linear_handoff.DRAFT)
        await exit_tab(web, session_id=sid, seq=seq, quitting=True, exit_code=None)
        seq = await _restore_and_refuse(web, sid, seq, spawn)
        assert _only_card(factory_home).ask_id == draft.ask_id
        signed = await _answer(web, draft, "sign_off")
        assert signed.status_code == 200, signed.text
        assert _row(factory_home, draft.ask_id).handoff["linear_ticket_due"]
        assert ended_cards(factory_home, sid) == []
        again = await web.post(WORK_ITEM_NEXT_AGENT_PATH.format(work_item_id=item_id), headers=START,
                               json={"flow_agent": "start_work"})
        assert (again.status_code, again.json()) == (409, {"error": "agent_running"})
        resumed = await relaunch(client=web, session_id=sid, intent="resume", seq=seq)
        assert resumed.status_code == 200, resumed.text
        await codex_registers(web, sid, resumed.json()["launch_seq"], **spawn)
        scope, token = test_linear_handoff.agent(db_uri=factory_home.db_uri, session_id=sid)
        await test_linear_handoff.create_ticket(web, private, scope=scope, token=token)
        assert len(linear_project.posts) == 1
        build = _only_card(factory_home)
        assert (build.session_id, build.proposal.flow_agent) == (sid, "build")


async def test_quit_mid_turn_and_refused_restore_keep_the_same_skill_stop_until_end_agent(
    api, body, factory_home, tmp_path,
):
    async with api as web:
        item_id, sid, seq, spawn = await _plan(web, body, tmp_path)
        stop = open_design(factory_home.db_uri, sid)
        append_event(db_uri=factory_home.db_uri, event=TurnStarted(
            user_id=OWNER, project_id=body["project_id"], session_id=sid, work_item_id=item_id,
            harness="codex_tab", source="hook", harness_session_id=CODEX_CONVERSATION,
            data=TurnStartedData(turn_index=1, opened_by="user"),
        ))
        await exit_tab(web, session_id=sid, seq=seq, quitting=True, exit_code=None)
        assert ends_after(factory_home, sid, seq) == [("interrupted", None)]
        assert _only_card(factory_home).ask_id == stop.ask_id
        await _restore_and_refuse(web, sid, seq, spawn)
        assert agent_line(factory_home, sid) == ("stopped", "not_back", "resume")
        assert _only_card(factory_home).ask_id == stop.ask_id
        ended = await web.post(SESSION_END_PATH.format(session_id=sid), headers=DESKTOP)
        assert ended.status_code == 204, ended.text
        assert _row(factory_home, stop.ask_id).state == "withdrawn"
        assert len(ended_cards(factory_home, sid)) == 1


@pytest.mark.parametrize("started", [True, False])
async def test_delete_all_during_restore_preserves_whether_the_agent_started(api, store, started):
    async with api as web:
        sid, seq = await restored_idle_codex_tab(web, store, trust_step=False)
        if started:
            telemetry_started(store, session_id=sid, seq=seq)
            assert agent_line(store, sid)[0] == "idle"
        delete_all_records(db_uri=store.db_uri, user_id=OWNER)
        await exit_tab(web, session_id=sid, seq=seq, quitting=False, exit_code=1)
        expected = ("failed", "failed_exit") if started else ("stopped", "not_back")
        assert agent_line(store, sid)[:2] == expected


@pytest.mark.parametrize("current", [True, False])
async def test_only_the_current_launch_can_signal_its_return_with_an_mcp_question(api, store, current):
    async with api as web:
        sid, seq = await restored_idle_codex_tab(web, store, trust_step=False, telemetry="user_exporter")
        opened = get_ask_broker(db_uri=store.db_uri).open(
            ask=Ask(ask_id="parser", kind="question", session_id=sid, harness="codex_tab",
                    work_item_id=store.work_item_id, summary="Which parser?",
                    questions=[AskQuestion(text="Which parser?")], answerable_in=["inbox", "tab"],
                    expiry_effect="no_answer"),
            user_id=OWNER, project_id=store.project_id, source="mcp", tool_name="ask_user",
            launch_seq=seq if current else seq - 1,
        )
        assert (opened is not None) == current
        await exit_tab(web, session_id=sid, seq=seq, quitting=False, exit_code=1)
        expected = ("failed", "failed_exit") if current else ("stopped", "not_back")
        assert agent_line(store, sid)[:2] == expected


@pytest.mark.parametrize("returns", [True, False])
async def test_plain_reopen_after_a_refusal_starts_a_new_attempt(api, store, returns):
    async with api as web:
        sid, seq = await restored_idle_codex_tab(web, store, trust_step=False)
        await exit_tab(web, session_id=sid, seq=seq, quitting=False, exit_code=1)
        assert agent_line(store, sid) == ("stopped", "not_back", "resume")
        reopened = await relaunch(client=web, session_id=sid, intent="reopen", seq=seq)
        assert reopened.status_code == 200, reopened.text
        seq = reopened.json()["launch_seq"]
        await codex_registers(web, sid, seq, harness_session_id=CODEX_CONVERSATION)
        assert agent_line(store, sid)[0] == "starting"
        if not returns:
            await exit_tab(web, session_id=sid, seq=seq, quitting=False, exit_code=1)
            assert agent_line(store, sid) == ("stopped", "not_back", "resume")
            return
        telemetry_started(store, session_id=sid, seq=seq)
        assert agent_line(store, sid)[0] == "idle"
        stopped = await web.post(STOP_NOW_PATH, headers=DESKTOP, json={"session_id": sid})
        assert stopped.status_code == 200, stopped.text
        await exit_tab(web, session_id=sid, seq=seq, quitting=True, exit_code=None)
        assert agent_line(store, sid) == ("stopped", "stopped", "resume")
