"""A Claude Code Build part takes its worktree rules from the user's approval of its split plan under either Mode's
pick."""

from uuid import uuid4

import pytest

from cowork.factory import handoffs, launches
from cowork.factory.ask_records import Proposal
from cowork.factory.contract import GO_CHECK_PATH, HOSTED_TAB_PATH
from cowork.factory.first_start import FactoryStartPick
from cowork.factory.go_records import GoPick
from cowork.factory.models import AskRow, FactoryWorkItemRow
from cowork.factory.work_item_contracts import WorkItemPatch
from cowork.factory.work_items import get_work_item, patch_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory import test_factory_mcp as mcp
from tests.factory import test_start_box as start_box
from tests.factory.test_codex_tab import PID
from tests.factory.test_codex_tab_handoffs import body, parser_checkout  # noqa: F401
from tests.factory.test_handoff_answers import _branch_start, _gate, _only_card, _start_item
from tests.factory.test_handoffs import api, asks, caller, running  # noqa: F401
from tests.factory.test_hosted_tab_relaunch import relaunch, seq_headers
from tests.factory.test_launch_go import DESKTOP, OWNER, WINDOW

MODEL = "claude-opus-5-5"


def part_pick(mode: str) -> GoPick:
    return FactoryStartPick(model=MODEL, effort=None, ultracode=False).go_pick(flow_agent="build", mode=mode)


@pytest.mark.parametrize(("pick", "takes"), [
    (part_pick("manual"), True),
    (part_pick("auto"), True),
    # A go an older build recorded with neither Ask in the Inbox nor a permission mode.
    (part_pick("manual").model_copy(update={"ask_first": False, "permission_mode": None}), False),
    (part_pick("auto").model_copy(update={"flow_agent": "review"}), False),
    (GoPick(flow_agent="build", harness="codex_tab", launch_mode=None, mode="auto", ask_first=False), False),
])
def test_a_build_parts_pick_takes_worktree_rules_under_either_mode(pick, takes):
    assert launches.part_takes_worktree_rules(pick=pick) is takes


async def test_a_part_whose_go_picked_auto_mode_starts_with_its_split_plans_approval(
    caller, factory_work_item_project, api,  # noqa: F811
):
    """A part never plans, so the user's approval of the split plan stands for its own whether its go picked
    Manual's Ask in the Inbox or Auto's auto mode: a settings file that turns auto mode off starts the part in
    ``default``, where it would ask for each edit."""
    item, scope, _, token, client = running(caller, factory_work_item_project, role="build")
    parts = [{"label": "a", "behavior": "Test retry", "low_hours": 1, "high_hours": 2, "repository_ids": []}]
    async with api as web:
        await mcp.library_call(client, token, "step_done", summary="Two changes", parts=parts, next="build")
        split, = asks(scope)
        answer = await web.post(f"/api/v1/factory/asks/{split.ask_id}/answer", headers=start_box.START,
                                json={"decision": "approve_review_edits", "opened_seq": split.opened_seq})
        assert answer.status_code == 200, answer.text
    proposal = Proposal(flow_agent="build", work_item_id=item.id, start_line="Build part a", harness="claude_code",
                        launch_mode="own_login", working_folder="/tmp/work", part_label="a")
    current = get_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item.id)
    with read_transaction(db_uri=scope.db_uri) as db:
        auto = part_pick("auto")
        assert (auto.permission_mode, auto.ask_first) == ("auto", False)
        assert launches._part_plan_approved(session=db, pick=auto, proposal=proposal, item=current) is True
        assert launches._part_plan_approved(session=db, pick=part_pick("manual"), proposal=proposal, item=current) is True
        assert launches._part_plan_approved(session=db, pick=auto, proposal=None, item=current) is False


async def test_an_auto_build_part_carries_its_split_plans_approval_at_the_go_check_and_at_its_restore(
    api, body, factory_home, parser_checkout, monkeypatch,  # noqa: F811
):
    """A Build part of a work item in Auto, whose split plan the user approved: its go answers ``plan_approved``
    beside auto mode and no Ask in the Inbox, and so does its restore, beside the ``auto`` pick its go recorded.
    Both answers pass the contract's checks, so the go and the restore each start the part with its worktree rules.
    """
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
        assert (go.json()["permission_mode"], go.json()["ask_first"], go.json()["plan_approved"]) == ("auto", False, True)
        prepared = await client.post("/api/v1/factory/worktrees", headers=WINDOW, json={
            "work_item_id": item_id, "flow_agent": "build", "ask_id": card.ask_id, "opened_seq": card.opened_seq,
            "part_label": "a", "session_id": session_id, "expected_holder_session_id": None, "env": {},
        })
        assert prepared.status_code == 200, prepared.text
        folders = prepared.json()["worktrees"]
        spawn = {"harness_session_id": str(uuid4()), "pid": PID, "cwd": folders[0]["path"],
                 "worktree": folders[0]["worktree_id"], "extra_dirs": [entry["path"] for entry in folders[1:]],
                 "resume_effort": None, "permission_pick": go.json()["permission_mode"], "cowork_tools": "flags"}
        put = await client.put(HOSTED_TAB_PATH.format(session_id=session_id),
                               headers=seq_headers(seq=go.json()["launch_seq"]), json=spawn)
        assert put.status_code == 204, put.text
        restored = await relaunch(client=client, session_id=session_id, intent="restore", seq=go.json()["launch_seq"])
        assert restored.status_code == 200, restored.text
        answer = restored.json()
        assert (answer["permission_pick"], answer["ask_first"], answer["plan_approved"]) == ("auto", False, True)
