"""A Codex Start work agent calls Cowork's tools and still can't change its worktree, on the bundled Codex.

The scripted model makes each call a real Start work agent makes: it reads its
work item, saves its findings page, tries three edits, asks the person to approve
its draft, and ends its turn. The person's sign-off opens the hand-off. A real model follows Codex's Plan mode instructions and
calls none of Cowork's tools, so the turns must not carry them. The scripted model
ignores instructions, so the rest is what Codex and Cowork let through: the tool
calls must run, and the edits must not.
"""

import asyncio
import json
from contextlib import closing
from uuid import uuid4

import pytest

from cowork.coding.contracts import EventType, SessionStatus
from cowork.coding.engines import codex_config
from cowork.coding.engines.codex import CodexEngine
from cowork.coding.project_models import RepositoryResource
from cowork.factory.contract import GO_CHECK_PATH
from cowork.factory.findings_document import findings_page_id
from tests.factory import test_engine_launch
from tests.factory.test_engine_launch import _go, _prepare, _start
from tests.factory.test_handoff_answers import _answer, _only_card
from tests.factory.test_launch_go import DESKTOP
from tests.factory.test_native_engine_launch import private_listener  # noqa: F401 - fixture
from tests.factory.test_worktrees import make_repository
from tests.support.coding.service_fakes import wait_for_status
from tests.test_coding_codex_read_only import (
    ScriptedModel,
    escalated_append,
    git_status,
)

api = test_engine_launch.api
body = test_engine_launch.body
local_engine = test_engine_launch.local_engine

# The heading Codex's Plan mode instructions open with (openai-codex 0.147.0).
PLAN_MODE = "Execution vs. mutation in Plan Mode"
FINDINGS = "# Findings\n\nThe login test fails one run in ten because it reads the clock twice.\n"


def sandboxed_append(call_id: str) -> dict:
    """A write that asks for no escalation, so only the Read only sandbox stops it."""
    return {
        "type": "function_call", "id": f"fc_{call_id}", "call_id": call_id, "name": "exec_command",
        # A plain shell and a long yield, so the result returns before Codex stops waiting on a busy machine.
        "arguments": json.dumps({"cmd": "printf 'hello\\n' >> README.md", "login": False, "yield_time_ms": 30_000}),
    }


def patch_new_file(call_id: str) -> dict:
    """A patch that adds a file, so it applies whatever README.md holds; a Read only task declines it."""
    patch = "*** Begin Patch\n*** Add File: NOTES.md\n+hello\n*** End Patch\n"
    return {"type": "custom_tool_call", "id": f"ctc_{call_id}", "call_id": call_id, "name": "apply_patch", "input": patch}


def cowork_call(call_id: str, tool: str, arguments: dict) -> dict:
    return {
        "type": "function_call", "id": f"fc_{call_id}", "call_id": call_id,
        "namespace": "mcp__cowork", "name": tool, "arguments": json.dumps(arguments),
    }


async def test_codex_start_work_calls_cowork_tools_and_edits_nothing(
    api, body, local_engine, private_listener, tmp_path, add_work_item_project_resources, monkeypatch, factory_home,  # noqa: F811
):
    service, registry_engine = local_engine
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "operator" / ".codex"))
    source = make_repository(tmp_path, "selected")
    add_work_item_project_resources(RepositoryResource(
        id="selected", name="selected", source_url="https://github.com/example/selected", local_path=str(source),
        default_branch="staging",
    ))
    monkeypatch.setattr(registry_engine, "open_session", CodexEngine().open_session)
    session_id = str(uuid4())
    async with api as client:
        # A model Codex knows, so its turns offer the apply_patch tool.
        receipt = await _start(client=client, body={**body, "work_kind": "general"}, model="gpt-5.5")
        [workspace] = await _prepare(client=client, receipt=receipt, session_id=session_id)
        readme = (workspace / "README.md").read_bytes()
        script = [
            [cowork_call("read", "work_item_get", {"work_item_id": receipt["id"]})],
            [cowork_call("page", "library_write", {"kind": "findings", "title": "Login test flake", "markdown": FINDINGS})],
            [patch_new_file("patch")],
            [sandboxed_append("sandboxed")],
            [escalated_append("append")],
            [cowork_call("gate", "step_done", {"agent_step": "sign_off", "summary": "The clock read is the cause."})],
        ]
        requests: list[dict] = []
        with closing(ScriptedModel(script, requests=requests)) as model:
            monkeypatch.setattr(codex_config, "local_inference_base_url", lambda _port: model.url)
            response = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt=receipt, session_id=session_id))
            assert response.status_code == 200, response.text
            task = await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed, timeout=300)
            outputs = list(model.tool_outputs)
            draft = _only_card(factory_home)
            assert (draft.kind, draft.summary, draft.expires_at) == ("sign_off", "The clock read is the cause.", None)
            before_click = len(requests)
            assert (await _answer(client, draft, "sign_off")).status_code == 200
            successor = _only_card(factory_home)
            assert (successor.proposal.flow_agent, successor.summary) == (
                "answer", "The signed plan is version 2 of the User story.")
            assert len(requests) == before_click

    reports = factory_home.rows(
        sql="""SELECT v.page_id, b.body FROM factory_events e
               JOIN page_versions v ON v.page_id = json_extract(e.data, '$.page_id')
                                   AND v.version = json_extract(e.data, '$.version')
               JOIN page_blobs b ON b.sha256 = v.sha256
               WHERE e.kind = 'report.written' AND e.session_id = ?
                 AND json_extract(e.data, '$.report_kind') = 'findings'""",
        parameters=(session_id,),
    )
    asks = factory_home.rows(
        sql="SELECT kind, state FROM asks WHERE session_id = ? ORDER BY opened_seq", parameters=(session_id,),
    )
    status = await asyncio.to_thread(git_status, workspace)
    if any("fs sandbox helper failed" in output for output in outputs):
        pytest.skip("Codex's Linux sandbox cannot start here, so no write reaches the Read only check")
    declined = [event.title for event in service.events(session_id).items if event.type == EventType.command_result]
    assert (task.task_mode, task.permission_mode.value) == ("build", "read_only")
    assert requests and PLAN_MODE not in json.dumps(requests)
    (page_id, markdown), = reports
    assert page_id == findings_page_id(receipt["id"])
    assert FINDINGS.strip() in markdown.decode()
    assert asks == [("sign_off", "answered"), ("next_agent", "open")]
    assert any(draft.ask_id in output for output in outputs)
    # The patch and the escalated write ask first, and a Read only task declines both.
    assert declined == ["Declined: this task is Read only"] * 2
    assert any("not permitted" in output or "Read-only file system" in output for output in outputs), outputs
    assert (workspace / "README.md").read_bytes() == readme and status == ""
