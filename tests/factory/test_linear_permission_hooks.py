"""Replay native hook requests, then call the real Linear tool using the same launch."""

import asyncio
import json
from contextlib import suppress
from datetime import UTC, datetime
from threading import Event
from uuid import UUID

import pytest
from sqlmodel import select

from cowork import capability_tokens
from cowork.factory import codex_permission_asks, linear_writes, mcp_tools
from cowork.factory.ask_broker import settle_in_transaction
from cowork.factory.connector_reads import LINEAR_CONNECTION_MISSING, LINEAR_TEAM_MISSING
from cowork.factory.contract import CLAUDE_CODE_INBOX_ANSWERS_VERSION, CODEX_TAB_INBOX_ANSWERS_VERSION
from cowork.factory.credentials import HOOK_TOKEN_HEADER, HOOKS_PATH, MCP_HOOKS_PATH, MCP_PATH, MCP_TOKEN_HEADER
from cowork.factory.event_stream import append_event
from cowork.factory.events import TurnEnded, TurnEndedData
from cowork.factory.models import AskRow, FactoryEventRow, FactoryProjectLinearTeam, FactoryWorkItemRow
from cowork.factory.write_path import write_transaction
from cowork.models.project import Project
from tests.factory import test_factory_mcp as mcp
from tests.factory.draft_pr_world import RECORDED
from tests.factory.test_codex_permission_asks import recorded_calls
from tests.factory.test_handoffs import asks
from tests.factory.test_linear_writes import CREATE, PARTS, ask_answer, caller, provider, signed, wait_for_ask, world  # noqa: F401


async def _native(client, *, scope, sid, name, arguments, request_id=7):
    native_name = f"mcp__cowork__{name}"
    if scope.harness == "claude_code":
        token = capability_tokens.mint(purpose="hooks", session_id=sid, scope=scope)
        response = await client.post(HOOKS_PATH, headers={HOOK_TOKEN_HEADER: token},
                                     json={**RECORDED, "tool_name": native_name, "tool_input": arguments})
        response.raise_for_status()
        return response.json()
    call = recorded_calls("mcp_tools")[0]
    call["id"] = request_id
    call["params"]["arguments"].update(tool_name=native_name, tool_input=arguments)
    token = capability_tokens.mint(purpose="mcp", session_id=sid, scope=scope)
    response = await client.post(MCP_HOOKS_PATH, json=call, headers={MCP_TOKEN_HEADER: token,
                                 "X-Cowork-MCP-Client": "e" * 32})
    response.raise_for_status()
    raw = response.json()["result"]["content"][0]["text"]
    return json.loads(raw) if raw else {}


async def _tool(client, *, scope, sid, name, arguments, request_id=7):
    token = capability_tokens.mint(purpose="mcp", session_id=sid, scope=scope)
    response = await client.post(MCP_PATH, headers={MCP_TOKEN_HEADER: token, "X-Cowork-MCP-Client": "c" * 32},
                                 json={"jsonrpc": "2.0", "id": request_id, "method": "tools/call",
                                       "params": {"name": name, "arguments": arguments}})
    response.raise_for_status()
    return response.json()["result"]


def _version(scope, *, fallback=False):
    with write_transaction(db_uri=scope.db_uri) as db:
        row = db.get(FactoryEventRow, scope.launch_seq)
        version = CLAUDE_CODE_INBOX_ANSWERS_VERSION if scope.harness == "claude_code" else CODEX_TAB_INBOX_ANSWERS_VERSION
        row.data = {**row.data, "harness_version": "0.1.0" if fallback else version}
        db.add(row)


async def _launch(caller, project, harness, *, fallback=False):
    _, scope, sid = await signed(caller, project, harness=harness)
    _version(scope, fallback=fallback)
    return caller[2], scope, sid


@pytest.mark.parametrize("harness", ["claude_code", "codex_tab"])
@pytest.mark.parametrize("allow", [True, False])
async def test_one_card_answers_the_hook_and_the_call_consumes_its_exact_draft(
    caller, factory_work_item_project, provider, monkeypatch, harness, allow,
):
    client, scope, sid = await _launch(caller, factory_work_item_project, harness)
    monkeypatch.setattr(mcp_tools, "factory_owner_user_id", lambda: scope.user_id)
    args = dict(scope=scope, sid=sid, name="linear_issue_create", arguments=CREATE.model_dump(mode="json"))
    pending = asyncio.create_task(_native(client, **args))
    row = await wait_for_ask(scope, pending)
    assert row.linear_write["title"] == CREATE.title
    assert not provider.created
    if allow:
        ask_answer(scope, row.ask_id, decision="allow_once", title="My edit", description="Shown in the window")
    else:
        ask_answer(scope, row.ask_id, decision="deny")
    output = (await pending)["hookSpecificOutput"]["decision"]
    assert output["behavior"] == ("allow" if allow else "deny")
    if allow:
        result = await asyncio.wait_for(_tool(client, **args), 4)
        assert not result["isError"], result
        assert len(provider.created) == 1
        assert provider.created[0]["title"] == "My edit"
    else:
        assert output["message"] == "ask_denied"
        assert not provider.created
    assert [ask.ask_id for ask in asks(scope) if ask.linear_write] == [row.ask_id]


@pytest.mark.parametrize("harness", ["claude_code", "codex_tab"])
@pytest.mark.parametrize("accounts,refusal", [([], LINEAR_CONNECTION_MISSING), (["team"], LINEAR_TEAM_MISSING)])
async def test_a_hook_without_linear_setup_denies_with_its_steps_and_opens_no_card(
    caller, factory_work_item_project, provider, monkeypatch, harness, accounts, refusal,
):
    client, scope, sid = await _launch(caller, factory_work_item_project, harness)
    monkeypatch.setattr(mcp_tools, "factory_owner_user_id", lambda: scope.user_id)
    with write_transaction(db_uri=scope.db_uri) as db:
        project = db.get(Project, UUID(scope.project_id))
        project.code_connections = [{"provider": "linear", "name": name} for name in accounts]
        db.delete(db.get(FactoryProjectLinearTeam, project.id))
    before = [row.ask_id for row in asks(scope)]
    reply = await _native(client, scope=scope, sid=sid, name="linear_issue_create", arguments=CREATE.model_dump(mode="json"))
    decision = reply["hookSpecificOutput"]["decision"]
    assert (decision["behavior"], decision["message"]) == ("deny", refusal)
    assert [row.ask_id for row in asks(scope)] == before
    assert not provider.created and provider.team is None


@pytest.mark.parametrize("harness", ["claude_code", "codex_tab"])
async def test_terminal_fallback_opens_no_hook_card_and_only_window_edits_reach_linear(
    caller, factory_work_item_project, provider, monkeypatch, harness,
):
    client, scope, sid = await _launch(caller, factory_work_item_project, harness, fallback=True)
    monkeypatch.setattr(mcp_tools, "factory_owner_user_id", lambda: scope.user_id)
    args = dict(scope=scope, sid=sid, name="linear_issue_create", arguments=CREATE.model_dump(mode="json"))
    assert await _native(client, **args) == {}
    assert not any(ask.linear_write for ask in asks(scope))
    # A native Allow admits the real call to the sidecar. The provider has seen nothing.
    pending = asyncio.create_task(_tool(client, **args))
    row = await wait_for_ask(scope, pending)
    assert not provider.created
    ask_answer(scope, row.ask_id, decision="allow_once", title="Approved", description="Edited at the window")
    result = await pending
    assert not result["isError"] and len(provider.created) == 1
    assert provider.created[0]["title"] == "Approved"


@pytest.mark.parametrize("harness", ["claude_code", "codex_tab"])
async def test_update_admits_only_the_previewed_change_and_consumes_one_click(
    caller, factory_work_item_project, provider, monkeypatch, harness,
):
    client, scope, sid = await _launch(caller, factory_work_item_project, harness)
    monkeypatch.setattr(mcp_tools, "factory_owner_user_id", lambda: scope.user_id)
    with write_transaction(db_uri=scope.db_uri) as db:
        db.get(FactoryWorkItemRow, scope.work_item_id).sources = [provider.issue("ENG-12").model_dump()]
    args = dict(scope=scope, sid=sid, name="linear_issue_update", arguments={"issue": "ENG-12", "status": "Done"})
    pending = asyncio.create_task(_native(client, **args))
    row = await wait_for_ask(scope, pending)
    assert row.linear_write["changes"] == [{"label": "status", "before": "Backlog", "after": "Done"}]
    assert not provider.updated
    ask_answer(scope, row.ask_id, decision="allow_once")
    assert (await pending)["hookSpecificOutput"]["decision"] == {"behavior": "allow"}
    result = await asyncio.wait_for(_tool(client, **args), 4)
    assert not result["isError"] and len(provider.updated) == 1
    assert [ask.ask_id for ask in asks(scope) if ask.linear_write] == [row.ask_id]


@pytest.mark.parametrize("harness", ["claude_code", "codex_tab"])
async def test_the_card_outlives_its_hook_and_the_call_takes_it_over(
    caller, factory_work_item_project, provider, monkeypatch, harness,
):
    """Codex ends a hook after its own limit, and Claude Code when the person answers the Terminal's prompt."""
    client, scope, sid = await _launch(caller, factory_work_item_project, harness)
    monkeypatch.setattr(mcp_tools, "factory_owner_user_id", lambda: scope.user_id)
    monkeypatch.setattr(codex_permission_asks, "CODEX_PERMISSION_HOLD_SECONDS", 0.1)
    args = dict(scope=scope, sid=sid, name="linear_issue_create", arguments=CREATE.model_dump(mode="json"))
    hook = asyncio.create_task(_native(client, **args))
    first = await wait_for_ask(scope, hook)
    # No deadline shows before the call brings its own.
    assert (first.expires_at, first.expiry_effect) == (None, None)
    if harness == "codex_tab":
        assert await hook == {}
    else:
        hook.cancel()
        with suppress(asyncio.CancelledError):
            await hook
    assert [ask.state for ask in asks(scope) if ask.linear_write] == ["open"] and not provider.created
    pending = asyncio.create_task(_tool(client, **args))
    async with asyncio.timeout(8):
        while (current := await wait_for_ask(scope, pending)).expires_at is None:
            await asyncio.sleep(0.01)
    assert (current.ask_id, current.expiry_effect) == (first.ask_id, "no_answer")
    ask_answer(scope, current.ask_id, decision="allow_once", title="My edit", description="Edited body")
    result = await asyncio.wait_for(pending, 8)
    assert not result["isError"], result
    assert [created["title"] for created in provider.created] == ["My edit"]
    assert [ask.ask_id for ask in asks(scope) if ask.linear_write] == [first.ask_id]


async def test_claudes_reminder_opens_no_second_card_for_a_linear_prompt(
    caller, factory_work_item_project, provider, monkeypatch,
):
    client, scope, sid = await _launch(caller, factory_work_item_project, "claude_code")
    monkeypatch.setattr(mcp_tools, "factory_owner_user_id", lambda: scope.user_id)
    preview, reading, read = linear_writes.preview_write, asyncio.Event(), Event()
    loop = asyncio.get_running_loop()

    def slow_preview(**kwargs):
        loop.call_soon_threadsafe(reading.set)
        assert read.wait(8)
        return preview(**kwargs)

    monkeypatch.setattr(linear_writes, "preview_write", slow_preview)

    async def remind():
        token = capability_tokens.mint(purpose="hooks", session_id=sid, scope=scope)
        (await client.post(HOOKS_PATH, headers={HOOK_TOKEN_HEADER: token}, json={
            **{key: RECORDED[key] for key in ("session_id", "cwd", "prompt_id") if key in RECORDED},
            "hook_event_name": "Notification", "notification_type": "permission_prompt",
            "message": "Claude needs your permission",
        })).raise_for_status()

    before = {ask.ask_id for ask in asks(scope)}
    hook = asyncio.create_task(_native(client, scope=scope, sid=sid, name="linear_issue_create",
                                       arguments=CREATE.model_dump(mode="json")))
    async with asyncio.timeout(8):
        await reading.wait()
    # Linear is still answering the preview, so no card is open yet, and the reminder is already here.
    await remind()
    read.set()
    row = await wait_for_ask(scope, hook)
    await remind()
    hook.cancel()
    with suppress(asyncio.CancelledError):
        await hook
    # The hook is gone, and its card still is the prompt.
    await remind()
    assert [ask.ask_id for ask in asks(scope) if ask.ask_id not in before] == [row.ask_id]


@pytest.mark.parametrize("answered", [False, True])
async def test_the_turns_end_closes_a_hook_card_no_call_took_over(
    caller, factory_work_item_project, provider, monkeypatch, answered,
):
    client, scope, sid = await _launch(caller, factory_work_item_project, "codex_tab")
    monkeypatch.setattr(mcp_tools, "factory_owner_user_id", lambda: scope.user_id)
    monkeypatch.setattr(codex_permission_asks, "CODEX_PERMISSION_HOLD_SECONDS", 0.1)
    args = dict(scope=scope, sid=sid, name="linear_issue_create", arguments=CREATE.model_dump(mode="json"))
    assert await _native(client, **args) == {}
    first, = [ask for ask in asks(scope) if ask.linear_write]
    if answered:
        ask_answer(scope, first.ask_id, decision="allow_once", title="Approved late", description="For a call that never came")
    # The person said No in the Terminal, so the turn ends without the tool call.
    append_event(db_uri=scope.db_uri, event=TurnEnded(
        user_id=scope.user_id, project_id=scope.project_id, session_id=sid, work_item_id=scope.work_item_id,
        harness="codex_tab", source="hook", at=datetime.now(UTC), data=TurnEndedData(turn_index=0, reason="unknown"),
    ))
    assert [ask.state for ask in asks(scope) if ask.linear_write] == ["answered" if answered else "withdrawn"]
    # A later call can't spend the earlier answer: it opens its own card.
    pending = asyncio.create_task(_tool(client, **args, request_id=8))
    current = await wait_for_ask(scope, pending)
    assert current.ask_id != first.ask_id
    ask_answer(scope, current.ask_id, decision="deny")
    assert (await pending)["isError"] and not provider.created


async def test_two_codex_part_hooks_share_the_fixture_approved_split(caller, factory_work_item_project, provider, monkeypatch):
    item, scope, sid, token, client = world(caller, factory_work_item_project, agent="build", harness="codex_tab")
    _version(scope)
    monkeypatch.setattr(mcp_tools, "factory_owner_user_id", lambda: scope.user_id)
    await mcp.library_call(client, token, "step_done", agent_step="plan", summary="Build both", parts=PARTS)
    with write_transaction(db_uri=scope.db_uri) as db:
        plan = db.exec(select(AskRow).where(AskRow.session_id == sid, AskRow.kind == "plan_review")).one()
        settle_in_transaction(session=db, row=plan, decision="approve_review_edits", source="window", answered_in="inbox")
        row = db.get(FactoryWorkItemRow, item.id)
        row.sources = [provider.issue("ENG-12").model_dump()]
        row.parts = [{**p, "state": "proposed"} for p in PARTS]
        group = linear_writes.open_linear_parts(db=db, scope=scope, session_id=sid)
    prepared = {p["label"]: asyncio.Event() for p in PARTS}
    prepare = linear_writes.prepare_hook
    loop = asyncio.get_running_loop()

    def observe(**kwargs):
        ask = prepare(**kwargs)
        assert ask.ask_id == group.ask_id
        loop.call_soon_threadsafe(prepared[kwargs["arguments"]["part_label"]].set)
        return ask

    monkeypatch.setattr(linear_writes, "prepare_hook", observe)
    calls = [dict(scope=scope, sid=sid, name="linear_issue_create", request_id=n,
                  arguments={"parent": "ENG-12", "part_label": p["label"], "title": p["label"], "description": "From plan"})
             for n, p in enumerate(PARTS, 1)]
    pending = [asyncio.create_task(_native(client, **args)) for args in calls]
    async with asyncio.timeout(4):
        await asyncio.gather(*(event.wait() for event in prepared.values()))
        assert all(not task.done() for task in pending) and not provider.created
        ask_answer(scope, group.ask_id, decision="allow_once")
        for result in await asyncio.gather(*pending):
            assert result["hookSpecificOutput"]["decision"] == {"behavior": "allow"}
        results = await asyncio.gather(*(_tool(client, **args) for args in calls))
    assert all(not result["isError"] for result in results), results
    assert sorted(part["title"] for part in provider.created) == ["Build a", "Build b"]
    assert [ask.ask_id for ask in asks(scope) if ask.linear_write] == [group.ask_id]
