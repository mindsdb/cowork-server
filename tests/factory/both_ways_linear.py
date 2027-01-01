"""Replay Linear writes and existing reads against the MCP route on both sides of the change.

Only the provider is simulated. Every card, decision, native hook, MCP reply, and receipt comes from
the loaded checkout. The module and its pre-existing test helpers also run against the merge base.

To record a base again, copy this module into tests/factory of a checkout of that commit, and run there:

    LINEAR_CAPTURE_DIR=<empty folder> python -m pytest tests/factory/both_ways_linear.py
    python -m tests.factory.both_ways_linear <that folder> <commit> > linear_writes_both_ways_<first 9 of commit>.json
"""

import asyncio
import importlib.util
import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from uuid import UUID

import pytest
from sqlmodel import select

from cowork import capability_tokens
from cowork.factory import mcp_tools
from cowork.factory.ask_answers import AskError
from cowork.factory.ask_broker import get_ask_broker, settle_in_transaction
from cowork.factory.contract import CLAUDE_CODE_INBOX_ANSWERS_VERSION
from cowork.factory.credentials import HOOK_TOKEN_HEADER, HOOKS_PATH, MCP_PATH, MCP_TOKEN_HEADER
from cowork.factory.mcp_questions import QuestionRequest
from cowork.factory.models import AskRow, FactoryProjectLinearTeam, FactoryWorkItemRow
from cowork.factory.session_launches import active_launch_in_transaction
from cowork.factory.work_item_contracts import SourceLink
from cowork.factory.write_path import write_transaction
from cowork.models.project import Project
from tests.factory import test_factory_mcp as mcp
from tests.factory.draft_pr_world import RECORDED
from tests.factory.test_handoffs import asks, running

caller = mcp.caller
CREATE = {"title": "Retry the sync job", "description": "Keep the row safe to repeat."}
UPDATE = {"issue": "ENG-12", "status": "Done"}
CASES = (
    "parent_allow", "parent_deny", "update_allow", "update_deny", "update_timeout", "auto_cannot_approve",
    "native_allow", "native_deny", "terminal_only", "concurrent_create", "foreign_update", "missing_team",
    "ambiguous_account", "split_group", "combined_part", "read_work_item", "read_in_build", "read_after_deny",
    "read_session", "list_sessions",
)
FREE = {"read_work_item", "read_in_build", "read_after_deny", "read_session", "list_sessions"}


async def scenario(*, case, caller, project, monkeypatch):
    from datetime import timedelta

    original, _, client = caller
    native = case in {"native_allow", "native_deny", "terminal_only"}
    role = "build" if case in {"read_in_build", "split_group", "combined_part"} else "start_work"
    item, scope, sid, token, _ = running(caller, project, role=role, harness="claude_code" if native else "codex_engine")
    with write_transaction(db_uri=scope.db_uri) as db:
        launch = active_launch_in_transaction(session=db, session_id=sid)
        scope = replace(scope, launch_seq=launch.seq)
        if native:
            launch.data = {**launch.data, "harness_version": "0.1.0" if case == "terminal_only" else CLAUDE_CODE_INBOX_ANSWERS_VERSION}
        selected = [{"provider": "linear", "name": "work"}]
        if case == "ambiguous_account":
            selected.append({"provider": "linear", "name": "other"})
        db.get(Project, UUID(project)).code_connections = selected
        if case != "missing_team":
            db.add(FactoryProjectLinearTeam(project_id=UUID(project), connection_name="work", team_key="ENG"))

    writes = []
    module = importlib.util.find_spec("cowork.factory.linear_provider")
    if module is not None:
        from cowork.factory import linear_provider
        from cowork.factory.linear_contracts import LinearTextChange

        class Provider:
            def __init__(self, **_):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *_):
                pass

            def create(self, *, id, parent, title, description, priority):
                writes.append({"title": title, "description": description, "priority": priority, "parent": parent})
                return SourceLink(provider="linear", ref="ENG-25", url="https://linear.app/test/issue/ENG-25")

            def team_name(self):
                return "Engineering"

            def reserved(self, id):
                return None

            def preview(self, args):
                change = LinearTextChange(label="status", before="Backlog", after=args.status)
                return linear_provider.UpdatePreview([change], None)

            def update(self, args, changes, description_digest):
                writes.append(f"status {changes[0].after}")
                return SourceLink(provider="linear", ref=args.issue, url=f"https://linear.app/test/issue/{args.issue}")

        monkeypatch.setattr(linear_provider, "LinearProvider", Provider)

    monkeypatch.setattr(mcp_tools, "factory_owner_user_id", lambda: original.user_id)
    if case in {"update_timeout", "terminal_only"}:
        allowance = 0
        if module is not None:
            from cowork.factory.linear_writes import WRITE_ALLOWANCE_SECONDS as allowance
        monkeypatch.setattr(QuestionRequest, "deadline",
                            lambda self, *, now, scope: now + timedelta(seconds=allowance + 0.35))

    update = case in {"update_allow", "update_deny", "update_timeout", "foreign_update"}
    parts = case in {"split_group", "combined_part"}
    if role == "start_work":
        await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary=CREATE["description"])
        with write_transaction(db_uri=scope.db_uri) as db:
            gate = db.exec(select(AskRow).where(AskRow.session_id == sid, AskRow.kind == "sign_off")).one()
            settle_in_transaction(session=db, row=gate, decision="sign_off", source="window", answered_in="inbox")
            db.get(FactoryWorkItemRow, item.id).agent_step = "create_ticket"
    if parts or update:
        with write_transaction(db_uri=scope.db_uri) as db:
            db.get(FactoryWorkItemRow, item.id).sources = [
                {"provider": "linear", "ref": "ENG-12", "url": "https://linear.app/test/issue/ENG-12"}]
    before = {r.ask_id for r in asks(scope)}
    name = "linear_issue_update" if update else "linear_issue_create"
    arguments = dict(UPDATE if update else CREATE)
    if case == "foreign_update":
        arguments["issue"] = "ENG-99"
    if parts:
        suggested = [{"label": "a", "behavior": "Retry with backoff", "repository_ids": [], "low_hours": 1, "high_hours": 2}]
        await mcp.library_call(client, token, "step_done", agent_step="plan", summary="Split this fix", parts=suggested)
        with write_transaction(db_uri=scope.db_uri) as db:
            plan = db.exec(select(AskRow).where(AskRow.session_id == sid, AskRow.kind == "plan_review")).one()
            settle_in_transaction(session=db, row=plan, decision="approve_review_edits", source="window", answered_in="inbox")
            db.get(FactoryWorkItemRow, item.id).parts = [
                {**suggested[0], "state": "proposed"}, {**suggested[0], "label": "historic", "state": "done"}]
            before.add(plan.ask_id)
            if module is not None:
                # The split owner calls this integration after its approval writes the work item's parts.
                from cowork.factory.linear_writes import open_linear_parts
                open_linear_parts(db=db, scope=scope, session_id=sid)
        arguments.update(parent="ENG-12", part_label="a" if case == "split_group" else "historic")

    async def tool(n, tool_name=name, data=arguments):
        response = await client.post(MCP_PATH, headers={MCP_TOKEN_HEADER: token, "X-Cowork-MCP-Client": "b" * 32},
            json={"jsonrpc": "2.0", "id": n, "method": "tools/call", "params": {"name": tool_name, "arguments": data}})
        response.raise_for_status()
        raw = response.json()
        if "error" in raw:
            return raw["error"]["message"]
        result = raw["result"]
        return result["content"][0]["text"] if result["isError"] else "ok"

    observed = []
    def new_cards():
        return [r for r in asks(scope) if r.ask_id not in before]

    async def first_open(task, *, linear_only=False):
        async with asyncio.timeout(6):
            while True:
                if task.done():
                    return None
                opened = [r for r in new_cards() if r.state == "open" and (not linear_only or r.kind == "reaches_people")]
                if opened:
                    return opened[-1]
                await asyncio.sleep(0.01)

    def decide(row, decision):
        body = {"decision": decision}
        if (getattr(row, "linear_write", None) or {}).get("kind") == "ticket" and decision == "allow_once":
            body.update(title="Edited retry ticket", description=CREATE["description"])
            if "story_version" in row.linear_write:
                body["story_version"] = row.linear_write["story_version"]
        return get_ask_broker(db_uri=scope.db_uri).answer(ask_id=row.ask_id, body=body, owner_for_mcp=lambda: scope.user_id)

    if case in FREE and case != "read_after_deny":
        reader, data = {
            "read_work_item": ("work_item_get", {"work_item_id": item.id}),
            "read_in_build": ("work_item_get", {"work_item_id": item.id}),
            "read_session": ("session_get", {}), "list_sessions": ("session_list", {}),
        }[case]
        observed.append(await tool(1, reader, data))
    else:
        hook_decision = None
        if native:
            hook_token = capability_tokens.mint(purpose="hooks", session_id=sid, scope=scope)
            hook = asyncio.create_task(client.post(HOOKS_PATH, headers={HOOK_TOKEN_HEADER: hook_token},
                json={**RECORDED, "tool_name": f"mcp__cowork__{name}", "tool_input": arguments}))
            opened = await first_open(hook)
            if opened is not None:
                # Old harness fallback may leave its card answerable only at the terminal.
                if "inbox" in opened.answerable_in and case != "terminal_only":
                    decide(opened, "deny" if case == "native_deny" else "allow_once")
            raw = (await asyncio.wait_for(hook, 5)).json()
            hook_decision = raw.get("hookSpecificOutput", {}).get("decision", {}).get("behavior", "terminal")
            observed.append(hook_decision)
        if hook_decision != "deny":
            pending = asyncio.create_task(tool(2))
            latest = await first_open(pending, linear_only=True)
            if case == "read_after_deny":
                observed.append(await tool(4, "work_item_get", {"work_item_id": item.id}))
            if latest is not None and case not in {"terminal_only", "update_timeout", "combined_part"}:
                if case == "concurrent_create":
                    observed.append(await asyncio.wait_for(tool(3), 3))
                if case == "auto_cannot_approve":
                    try:
                        get_ask_broker(db_uri=scope.db_uri).answer(ask_id=latest.ask_id,
                            body={"decision": "allow_once", "by_auto": True}, owner_for_mcp=lambda: scope.user_id)
                    except AskError as refused:
                        observed.append(f"auto {refused.status_code}")
                decision = "deny" if case in {"auto_cannot_approve", "parent_deny", "update_deny", "read_after_deny"} else "allow_once"
                decide(latest, decision)
            observed.append(await asyncio.wait_for(pending, 6))
        if case == "read_after_deny":
            observed.append(await tool(5, "work_item_get", {"work_item_id": item.id}))
    return {"results": observed, "cards": [{"kind": r.kind, "state": r.state} for r in new_cards()], "writes": writes}


@pytest.mark.parametrize("case", CASES)
async def test_capture(case, caller, factory_work_item_project, monkeypatch):
    result = await scenario(case=case, caller=caller, project=factory_work_item_project, monkeypatch=monkeypatch)
    folder = os.environ["LINEAR_CAPTURE_DIR"]
    (Path(folder) / f"{case}.json").write_text(json.dumps(result, sort_keys=True) + "\n")


if __name__ == "__main__":
    folder, commit = sys.argv[1:]
    cases = {case: json.loads((Path(folder) / f"{case}.json").read_text()) for case in CASES}
    print(json.dumps({"commit": commit, "cases": cases}, indent=2, sort_keys=True))
