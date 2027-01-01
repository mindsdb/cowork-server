"""Start again on a Claude Code Build part that stopped at Claude Code's folder-trust prompt starts the part as its
go did, with the worktree edit rules the user's approval of its split plan gives it."""

from uuid import uuid4

import pytest

from cowork.factory import handoffs
from cowork.factory.contract import GO_CHECK_PATH, HOSTED_TAB_PATH
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.models import AskRow, FactoryWorkItemRow
from cowork.factory.work_item_contracts import WorkItemPatch
from cowork.factory.work_items import patch_work_item
from cowork.factory.write_path import write_transaction
from tests.factory import test_start_box as start_box
from tests.factory.test_claude_trust_wait import waits_on_trust
from tests.factory.test_codex_tab import PID
from tests.factory.test_codex_tab_handoffs import body, parser_checkout  # noqa: F401
from tests.factory.test_handoff_answers import _branch_start, _gate, _only_card, _start_item
from tests.factory.test_handoffs import api  # noqa: F401
from tests.factory.test_hosted_tab_relaunch import Agent, exited, relaunch, seq_headers
from tests.factory.test_launch_go import DESKTOP, OWNER, WINDOW


@pytest.mark.parametrize("mode", ["manual", "auto"])
async def test_start_again_on_a_build_part_carries_its_split_plans_approval(
    api, body, factory_home, parser_checkout, monkeypatch, mode,  # noqa: F811
):
    """A Build part whose split plan the user approved goes under Manual's Ask in the Inbox or Auto's auto mode, and
    its process stops at the trust prompt. Its Start again answers ``plan_approved`` beside the go's start line, as
    the go did, so desktop main writes the part's worktree edit rules again."""
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    # The user's Inbox approval of the newest split plan (``handoffs.split_plan_approved_by_user``), which
    # test_handoffs drives through a real split.
    monkeypatch.setattr(handoffs, "split_plan_approved_by_user", lambda *, session, item: True)
    async with api as client:
        item_id, _ = await _start_item(client, body, "feature")
        ask_id = await _gate(client, item_id)
        with write_transaction(db_uri=factory_home.db_uri) as db:
            row = db.get(FactoryWorkItemRow, item_id)
            row.parts = [{"label": "a", "behavior": "Edit the parser", "repository_ids": ["parser"], "low_hours": 1,
                          "high_hours": 2, "state": "running"}]
            ask = db.get(AskRow, ask_id)
            ask.proposal = {**ask.proposal, "part_label": "a"}
        card = _only_card(factory_home)
        if mode == "auto":
            patch_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=item_id,
                            patch=WorkItemPatch(mode="auto"))
        started = await _branch_start(client, card, pick={**start_box.PICK, "harness": "claude_code",
                                                          "launch_mode": "own_login"})
        assert started.status_code == 200, started.text
        session_id = str(uuid4())
        go = await client.post(GO_CHECK_PATH, headers=DESKTOP, json={
            "ask_id": card.ask_id, "session_id": session_id, "telemetry": "cowork", "harness_version": "2.1.351",
        })
        assert go.status_code == 200, go.text
        assert go.json()["plan_approved"] is True
        seq = go.json()["launch_seq"]
        prepared = await client.post("/api/v1/factory/worktrees", headers=WINDOW, json={
            "work_item_id": item_id, "flow_agent": "build", "ask_id": card.ask_id, "opened_seq": card.opened_seq,
            "part_label": "a", "session_id": session_id, "expected_holder_session_id": None, "env": {},
        })
        assert prepared.status_code == 200, prepared.text
        folders = prepared.json()["worktrees"]
        agent = Agent(session_id=session_id, launch_seq=seq, conversation=str(uuid4()))
        put = await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=seq_headers(seq=seq), json={
            "harness_session_id": agent.conversation, "pid": PID, "cwd": folders[0]["path"],
            "worktree": folders[0]["worktree_id"], "extra_dirs": [entry["path"] for entry in folders[1:]],
            "resume_effort": None, "permission_pick": go.json()["permission_mode"], "cowork_tools": "flags",
        })
        assert put.status_code == 204, put.text
        waits_on_trust(factory_home, session_id=session_id, seq=seq, pid=PID)
        await exited(client=client, agent=agent, quitting=True, exit_code=None, pid=PID)
        again = await relaunch(client=client, session_id=session_id, intent="start_again", seq=seq)
    assert again.status_code == 200, again.text
    answer = again.json()
    assert (answer["start_line"], answer["plan_approved"]) == (go.json()["start_line"], True)
    assert (answer["permission_pick"], answer["ask_first"]) == (go.json()["permission_mode"], go.json()["ask_first"])
