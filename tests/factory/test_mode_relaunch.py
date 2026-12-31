"""A restore of a Claude Code agent whose go picked auto mode: it keeps auto mode, unless the user's approval of its
plan sent it on in ``default``, and then it comes back as a Manual agent does, with Ask in the Inbox, and a writer
with its worktree rules."""

from uuid import uuid4

import pytest

from cowork.factory.contract import GO_CHECK_PATH, HOSTED_TAB_PATH
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.first_start import FactoryStartPick
from cowork.factory.models import FactoryHostedTab
from cowork.factory.work_item_contracts import WorkItemMode, WorkItemPatch
from cowork.factory.work_items import patch_work_item
from cowork.factory.write_path import write_transaction
from tests.factory.test_codex_tab import PID
from tests.factory.test_codex_tab_handoffs import (  # noqa: F401
    HostedWriter, api, body, claude_plan, codex_exits, parser_checkout,
)
from tests.factory.test_handoff_answers import _branch_start, _gate, _only_card, _start_item
from tests.factory.test_hosted_tab_relaunch import (
    Agent, _client, exited, relaunch, seq_headers, spawn_body, spawned, started,
)
from tests.factory.test_launch_go import DESKTOP, OWNER, WINDOW, check, launches_of, recorded_go, store  # noqa: F401
from tests.factory.test_start_box import PICK


def switch(writer: HostedWriter, mode: WorkItemMode) -> None:
    patch_work_item(db_uri=writer.db_uri, owner_user_id=OWNER, work_item_id=writer.item_id,
                    patch=WorkItemPatch(mode=mode))


async def auto_claude_writer(client, body, home, *, conversation: str, started_in: str = "auto") -> HostedWriter:  # noqa: F811
    """A Build started on Claude Code in a work item that holds Auto, so its go picked ``--permission-mode auto``
    and no Ask in the Inbox, in its worktrees, its process registered on ``conversation``. Its first hook reported
    ``started_in``: ``default`` when a settings file turned auto mode off."""
    item_id, _ = await _start_item(client, body, "feature")
    await _gate(client, item_id)
    card = _only_card(home)
    patch_work_item(db_uri=home.db_uri, owner_user_id=OWNER, work_item_id=item_id, patch=WorkItemPatch(mode="auto"))
    started = await _branch_start(client, card, pick={**PICK, "harness": "claude_code", "launch_mode": "own_login"})
    assert started.status_code == 200, started.text
    session_id = str(uuid4())
    go = await client.post(GO_CHECK_PATH, headers=DESKTOP, json={
        "ask_id": card.ask_id, "session_id": session_id, "telemetry": "cowork", "harness_version": "2.1.351",
    })
    assert go.status_code == 200, go.text
    assert (go.json()["permission_mode"], go.json()["ask_first"], go.json()["plan_approved"]) == ("auto", False, False)
    seq = go.json()["launch_seq"]
    prepared = await client.post("/api/v1/factory/worktrees", headers=WINDOW, json={
        "work_item_id": card.work_item_id, "flow_agent": "build", "ask_id": card.ask_id,
        "opened_seq": card.opened_seq, "session_id": session_id, "expected_holder_session_id": None, "env": {},
    })
    assert prepared.status_code == 200, prepared.text
    folders = prepared.json()["worktrees"]
    # Desktop main registers the go's permission mode as the tab's pick.
    spawn = {"harness_session_id": conversation, "pid": PID, "cwd": folders[0]["path"],
             "worktree": folders[0]["worktree_id"], "extra_dirs": [entry["path"] for entry in folders[1:]],
             "resume_effort": None, "permission_pick": go.json()["permission_mode"], "cowork_tools": "flags"}
    put = await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=seq_headers(seq=seq), json=spawn)
    assert put.status_code == 204, put.text
    with write_transaction(db_uri=home.db_uri) as db:
        db.get(FactoryHostedTab, session_id).start_permission_mode = started_in
    return HostedWriter(db_uri=home.db_uri, item_id=item_id, project_id=body["project_id"], session_id=session_id,
                        role="build", seq=seq, spawn=spawn)


async def relaunched(client, writer: HostedWriter, *, intent: str = "restore") -> tuple[str | None, bool, bool]:
    """The relaunch's permission pick, Ask in the Inbox and plan approval. Desktop main then registers the new
    process with the pick the answer sent."""
    response = await relaunch(client=client, session_id=writer.session_id, intent=intent, seq=writer.seq)
    assert response.status_code == 200, response.text
    answer = response.json()
    writer.seq = answer["launch_seq"]
    writer.spawn = {**writer.spawn, "permission_pick": answer["permission_pick"]}
    put = await client.put(HOSTED_TAB_PATH.format(session_id=writer.session_id), headers=seq_headers(seq=writer.seq),
                           json=writer.spawn)
    assert put.status_code == 204, put.text
    return answer["permission_pick"], answer["ask_first"], answer["plan_approved"]


@pytest.mark.parametrize(("started_in", "item_mode"), [
    # The person switched the work item to Manual before Approve plan.
    ("auto", "manual"),
    # A settings file's disableAutoMode started the agent in default, and the work item still holds Auto.
    ("default", "auto"),
])
async def test_a_writer_whose_approval_left_auto_mode_comes_back_as_a_manual_writer(
    api, body, factory_home, parser_checkout, started_in, item_mode,  # noqa: F811
):
    """The approval sent the writer on in ``default`` and added its worktree rules, which the tab records. Each
    restore and resume after it starts the writer in ``default`` with Ask in the Inbox, and carries its plan's
    approval while that plan is the newest. A newer plan waits for its own approval and keeps the writer in
    ``default``."""
    conversation = str(uuid4())
    async with api as client:
        writer = await auto_claude_writer(client, body, factory_home, conversation=conversation, started_in=started_in)
        if item_mode != "auto":
            switch(writer, item_mode)
        claude_plan(writer, conversation=conversation, approved="user")
        assert await relaunched(client, writer) == ("default", True, True)
        assert await relaunched(client, writer) == ("default", True, True)
        await codex_exits(client, writer.session_id, writer.seq, exit_code=1)
        assert await relaunched(client, writer, intent="resume") == ("default", True, True)
        claude_plan(writer, conversation=conversation, approved="no")
        assert await relaunched(client, writer) == ("default", True, False)
        claude_plan(writer, conversation=conversation, approved="user")
        assert await relaunched(client, writer) == ("default", True, True)


@pytest.mark.parametrize("newer", ["no", "unconfirmed"])
async def test_a_writer_whose_approval_left_auto_mode_comes_back_in_default_with_a_newer_plan_open(
    api, body, factory_home, parser_checkout, newer,  # noqa: F811
):
    """The approval sent the writer on in ``default``, and the writer then planned again in that process: the newer
    plan waits for its answer, or its answer reached the agent and no PostToolUse confirmed it before the process
    ended. The first restore after it still starts the writer in ``default`` with Ask in the Inbox, since the
    tab's record of the approval that left auto mode stands, and carries no plan approval."""
    conversation = str(uuid4())
    async with api as client:
        writer = await auto_claude_writer(client, body, factory_home, conversation=conversation)
        switch(writer, "manual")
        claude_plan(writer, conversation=conversation, approved="user")
        claude_plan(writer, conversation=conversation, approved=newer)
        assert await relaunched(client, writer) == ("default", True, False)
        assert await relaunched(client, writer) == ("default", True, False)


async def test_a_writer_that_kept_auto_mode_comes_back_in_auto_mode(api, body, factory_home, parser_checkout):  # noqa: F811
    """A writer whose work item held Auto through its plan's approval went back to auto mode, and the approval
    added no rule and recorded none. Its restore keeps auto mode with no Ask in the Inbox, before any plan and after
    each approval."""
    conversation = str(uuid4())
    async with api as client:
        writer = await auto_claude_writer(client, body, factory_home, conversation=conversation)
        assert await relaunched(client, writer) == ("auto", False, False)
        claude_plan(writer, conversation=conversation, approved="no")
        assert await relaunched(client, writer) == ("auto", False, False)
        # Auto's approval records nothing on the tab, as the user's approval that keeps auto mode does.
        claude_plan(writer, conversation=conversation, approved="auto")
        assert await relaunched(client, writer) == ("auto", False, False)


@pytest.mark.parametrize(("item_mode", "holds"), [("manual", True), ("auto", False)])
async def test_the_pick_holds_over_the_transcripts_mode_only_once_an_approval_left_auto_mode(
    api, body, factory_home, parser_checkout, item_mode, holds,  # noqa: F811
):
    """Desktop main brings an agent back in the mode its transcript names last, as after the user's Shift+Tab. An
    approval that took the writer out of auto mode says its pick holds instead, since the transcript can still name
    auto. Any other relaunch leaves the field out."""
    conversation = str(uuid4())
    async with api as client:
        writer = await auto_claude_writer(client, body, factory_home, conversation=conversation)
        switch(writer, item_mode)
        claude_plan(writer, conversation=conversation, approved="user" if holds else "auto")
        response = await relaunch(client=client, session_id=writer.session_id, intent="restore", seq=writer.seq)
        assert response.status_code == 200, response.text
        assert response.json().get("permission_pick_holds") == (True if holds else None)


async def test_a_start_work_agent_whose_approval_left_auto_mode_comes_back_in_default(store, monkeypatch):  # noqa: F811
    """Start work writes no code, so the user's approval of its plan adds no rule. When the approval sends it on in
    ``default``, here after a switch to Manual while the card was open, the tab still records it
    (``PlanWait.records_plan_approval``, which test_mode_plan_approval.py drives through the hook). Each restore
    after it starts the agent in ``default`` with Ask in the Inbox, and with no plan approval to carry."""
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    patch_work_item(db_uri=store.db_uri, owner_user_id=OWNER, work_item_id=store.work_item_id,
                    patch=WorkItemPatch(mode="auto"))
    recorded_go(store, pick=FactoryStartPick(model=PICK["model"], effort=PICK["effort"], ultracode=False).go_pick(
        flow_agent="start_work", mode="auto",
    ))
    async with _client() as client:
        session_id = str(uuid4())
        go = await check(client, session_id=session_id)
        assert go.status_code == 200, go.text
        assert (go.json()["permission_mode"], go.json()["ask_first"]) == ("auto", False)
        agent = Agent(session_id=session_id, launch_seq=go.json()["launch_seq"], conversation=str(uuid4()))
        spawn = {**spawn_body(agent=agent), "permission_pick": go.json()["permission_mode"]}
        put = await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=seq_headers(seq=agent.launch_seq),
                               json=spawn)
        assert put.status_code == 204, put.text
        started(store=store, agent=agent, work_item_id=store.work_item_id)
        tab = HostedWriter(db_uri=store.db_uri, item_id=store.work_item_id, project_id=store.project_id,
                           session_id=session_id, role="start_work", seq=agent.launch_seq, spawn=spawn)
        assert await relaunched(client, tab) == ("auto", False, False)
        patch_work_item(db_uri=store.db_uri, owner_user_id=OWNER, work_item_id=store.work_item_id,
                        patch=WorkItemPatch(mode="manual"))
        claude_plan(tab, conversation=agent.conversation, approved="user")
        assert await relaunched(client, tab) == ("default", True, False)
        assert await relaunched(client, tab) == ("default", True, False)


async def test_an_agent_in_auto_moved_to_the_own_sign_in_keeps_its_mode_on_record(store, monkeypatch):  # noqa: F811
    """The person moves the agent from MindsHub to their own Claude sign-in. It goes on in auto mode, so its new
    launch records Auto, as the go did."""
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    patch_work_item(db_uri=store.db_uri, owner_user_id=OWNER, work_item_id=store.work_item_id,
                    patch=WorkItemPatch(mode="auto"))
    recorded_go(store, pick=FactoryStartPick(
        model=PICK["model"], effort=PICK["effort"], ultracode=False, launch_mode="mindshub",
    ).go_pick(flow_agent="start_work", mode="auto"))
    async with _client() as client:
        session_id = str(uuid4())
        go = await check(client, session_id=session_id)
        assert go.status_code == 200, go.text
        agent = Agent(session_id=session_id, launch_seq=go.json()["launch_seq"], conversation=str(uuid4()))
        await spawned(client=client, agent=agent, permission_pick=go.json()["permission_mode"])
        started(store=store, agent=agent, work_item_id=store.work_item_id)
        await exited(client=client, agent=agent, quitting=True)
        moved = await relaunch(client=client, session_id=session_id, intent="restore", seq=agent.launch_seq,
                               headers={**seq_headers(seq=agent.launch_seq), **WINDOW}, launch_mode="own_login")
        assert moved.status_code == 200, moved.text
    assert (moved.json()["launch_mode"], moved.json()["permission_pick"]) == ("own_login", "auto")
    recorded = launches_of(store)[-1].data
    assert (recorded["launch_mode"], recorded["mode"], recorded["launch"]["launched"]["mode"]) == (
        "own_login", "auto", "auto",
    )
