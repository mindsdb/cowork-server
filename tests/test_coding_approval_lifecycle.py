from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from tests.support.coding.service_fakes import CREDS, FakeEngine, repository, service_with, wait_for_status
from cowork.coding.approvals import MCP_ELICITATION_METHOD, PERMISSIONS_METHOD, ApprovalBroker, engine_reply
from cowork.coding.contracts import ApprovalDecision, EventType, PermissionMode, SessionCreateRequest, SessionStatus, SessionUpdateRequest
from cowork.coding.store import CodingStore
from test_coding_command_approvals import METHOD, request


class ApprovalEngine(FakeEngine):
    """Exercise the real turn -> approval -> store -> resume lifecycle."""

    next_request: dict | None = None
    next_method: str = METHOD
    # Runs on the turn thread just before the engine asks for approval.
    before_request = None

    def __init__(self):
        super().__init__()
        self.decisions: list[dict[str, str]] = []

    def open_session(self, **kwargs):
        runtime = super().open_session(**kwargs)
        original = runtime.events

        def events(turn_id):
            params, self.next_request = self.next_request, None
            if params:
                if self.before_request:
                    self.before_request()
                self.decisions.append(kwargs["approval_handler"](self.next_method, params))
            yield from original(turn_id)

        runtime.events = events
        return runtime


def make_task(tmp_path: Path, permission_mode: PermissionMode = PermissionMode.supervised):
    repo = repository(tmp_path)
    engine = ApprovalEngine()
    service = service_with(tmp_path, engine)
    task = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="Approval test", permission_mode=permission_mode),
        CREDS, "fake", "fake-model",
    )
    wait_for_status(service, task.id, SessionStatus.completed)
    return service, engine, task


def approve(service, engine, task_id, decision=ApprovalDecision.approve_session):
    engine.next_request = request()
    service.submit_turn(task_id, "Run the command", CREDS)
    wait_for_status(service, task_id, SessionStatus.awaiting_approval)
    pending = service.get_session(task_id).pending_approval
    assert pending and pending.allow_session
    service.resolve_approval(task_id, pending.id, decision)
    wait_for_status(service, task_id, SessionStatus.completed)
    assert service.get_session(task_id).pending_approval is None
    return engine.decisions[-1]


def test_similar_command_completes_without_another_approval_and_survives_reload(tmp_path):
    service, engine, task = make_task(tmp_path)
    assert approve(service, engine, task.id) == {"decision": "accept"}
    assert len(service.get_session(task.id).command_approval_grants) == 1
    engine.next_request = request("npm test -- --reporter=verbose")
    service.submit_turn(task.id, "Run the similar command", CREDS)
    wait_for_status(service, task.id, SessionStatus.completed)
    assert engine.decisions == [{"decision": "accept"}, {"decision": "accept"}]

    reloaded = CodingStore(service.root)
    broker = ApprovalBroker(
        lambda *_: pytest.fail("matching command should not prompt again"), lambda *_: None,
        lambda task_id: reloaded.load_session(task_id).command_approval_grants,
    )
    assert broker.request(task.id, METHOD, request("npm test -- --reporter=verbose")) == {"decision": "accept"}
    assert not (service.root / "codex-home" / "rules").exists()


@pytest.mark.parametrize("decision", [ApprovalDecision.approve_once, ApprovalDecision.deny])
def test_once_and_deny_never_persist_a_rule(tmp_path, decision):
    service, engine, task = make_task(tmp_path)
    assert approve(service, engine, task.id, decision) == {"decision": "accept" if decision == ApprovalDecision.approve_once else "decline"}
    assert service.get_session(task.id).command_approval_grants == []
    approve(service, engine, task.id, ApprovalDecision.deny)


def test_forks_do_not_inherit_grants_even_if_the_command_is_identical(tmp_path):
    service, engine, task = make_task(tmp_path)
    approve(service, engine, task.id)
    child = service.fork_session(task.id, CREDS)
    assert child.command_approval_grants == []
    assert service.get_session(task.id).command_approval_grants
    assert approve(service, engine, child.id) == {"decision": "accept"}


@pytest.mark.parametrize("change", [
    {"permission_mode": PermissionMode.workspace}, {"network_access": True}, {"additional_dirs": []},
])
def test_permission_changes_revoke_grants_but_model_changes_do_not(tmp_path, change):
    service, engine, task = make_task(tmp_path)
    if "additional_dirs" in change:
        folder = tmp_path / "extra"
        folder.mkdir()
        change = {"additional_dirs": [str(folder)]}
    approve(service, engine, task.id)
    updated = service.update_session_config(task.id, SessionUpdateRequest(model="another-model"))
    assert updated.command_approval_grants
    updated = service.update_session_config(task.id, SessionUpdateRequest(**change))
    assert updated.command_approval_grants == []
    assert approve(service, engine, task.id) == {"decision": "accept"}


def test_failed_grant_save_does_not_authorize_or_remember_command(tmp_path, monkeypatch):
    service, engine, task = make_task(tmp_path)
    engine.next_request = request()
    service.submit_turn(task.id, "Run the command", CREDS)
    wait_for_status(service, task.id, SessionStatus.awaiting_approval)
    pending = service.get_session(task.id).pending_approval
    original = service.store.save_session

    def fail_grant_save(session, **kwargs):
        if session.command_approval_grants:
            raise OSError("disk full")
        return original(session, **kwargs)

    monkeypatch.setattr(service.store, "save_session", fail_grant_save)
    with pytest.raises(OSError, match="disk full"):
        service.resolve_approval(task.id, pending.id, ApprovalDecision.approve_session)
    wait_for_status(service, task.id, SessionStatus.completed)
    assert engine.decisions == [{"decision": "decline"}]
    assert service.get_session(task.id).command_approval_grants == []


@pytest.mark.parametrize("method, params", [
    (METHOD, request()),
    ("item/fileChange/requestApproval", {"reason": "Append hello to README.md"}),
])
def test_read_only_task_declines_every_request_without_a_card(tmp_path, method, params):
    service, engine, task = make_task(tmp_path, PermissionMode.read_only)
    engine.next_method, engine.next_request = method, params
    service.submit_turn(task.id, "Add the line hello to the end of README.md", CREDS)
    wait_for_status(service, task.id, SessionStatus.completed)

    assert engine.decisions == [{"decision": "decline"}]
    events = service.events(task.id).items
    assert not [event for event in events if event.type == EventType.approval]
    refusal = next(event for event in events if event.type == EventType.command_result)
    assert refusal.phase == "failed"
    assert refusal.title == "Declined: this task is Read only"
    assert "Switch the task to Ask for approval" in refusal.text
    assert service.get_session(task.id).command_approval_grants == []


def test_an_approval_that_arrives_after_stop_is_declined_without_a_card(tmp_path):
    service, engine, task = make_task(tmp_path)
    # Stop lands after its clearing pass and before Codex sees the interrupt.
    engine.before_request = lambda: setattr(service._running[task.id], "cancel_requested", True)
    engine.next_request = request()
    service.submit_turn(task.id, "Run the command", CREDS)
    wait_for_status(service, task.id, SessionStatus.cancelled)

    assert engine.decisions == [{"decision": "decline"}]
    assert not [event for event in service.events(task.id).items if event.type == EventType.approval]
    assert service.get_session(task.id).pending_approval is None


def test_read_only_task_ignores_a_remembered_always_allow(tmp_path):
    service, engine, task = make_task(tmp_path)
    approve(service, engine, task.id, ApprovalDecision.approve_session)
    grants = service.get_session(task.id).command_approval_grants
    assert grants
    # Reach Read only with the grant still stored, as no supported path can,
    # so the refusal does not depend on a mode change clearing it first.
    service.store.update_session(task.id, lambda current: setattr(current, "permission_mode", PermissionMode.read_only))
    assert service.get_session(task.id).command_approval_grants == grants

    for script in ("npm test", "npm test -- --reporter=verbose"):
        engine.next_request = request(script)
        service.submit_turn(task.id, "Run the command again", CREDS)
        wait_for_status(service, task.id, SessionStatus.completed)
    assert engine.decisions[1:] == [{"decision": "decline"}, {"decision": "decline"}]


#: Codex asking before an MCP tool call (openai-codex 0.147.0 sends this shape).
TOOL_CALL = {
    "serverName": "linear", "threadId": "thread", "mode": "form", "requestedSchema": {"type": "object", "properties": {}},
    "message": 'Allow the linear MCP server to run tool "issue_create"?',
    "_meta": {
        "codex_approval_kind": "mcp_tool_call", "tool_title": "Create issue",
        "tool_params": {"title": "Fix login", "team": "ENG", "note": "Authorization: Bearer secret-token"},
    },
}


#: Codex asking to widen its sandbox (openai-codex 0.147.0 sends this shape).
NETWORK_ASK = {
    "cwd": "/work", "itemId": "item", "threadId": "thread", "turnId": "turn", "startedAtMs": 1,
    "reason": "Fetch the package index", "permissions": {"network": {"enabled": True}},
}


def run_turn(service, engine, task_id, method, params):
    engine.next_method, engine.next_request = method, params
    service.submit_turn(task_id, "Go ahead", CREDS)


def test_an_mcp_tool_approval_names_the_tool_and_answers_codex_with_an_action(tmp_path):
    service, engine, task = make_task(tmp_path)
    run_turn(service, engine, task.id, MCP_ELICITATION_METHOD, TOOL_CALL)
    wait_for_status(service, task.id, SessionStatus.awaiting_approval)
    pending = service.get_session(task.id).pending_approval
    assert (pending.title, pending.allow_session) == ("Run the Create issue tool", False)
    # The card shows the call's arguments, with secrets redacted.
    assert pending.detail.startswith('Allow the linear MCP server to run tool "issue_create"?\n\nArguments: {"note": ')
    assert pending.detail.endswith('"team": "ENG", "title": "Fix login"}')
    assert "Bearer [redacted]" in pending.detail and "secret-token" not in pending.detail
    service.resolve_approval(task.id, pending.id, ApprovalDecision.approve_once)
    wait_for_status(service, task.id, SessionStatus.completed)
    assert engine.decisions == [{"action": "accept"}]


@pytest.mark.parametrize(("permission_mode", "params"), [
    (PermissionMode.read_only, TOOL_CALL),
    # Cowork shows no form for an MCP server's own question, in any mode.
    (PermissionMode.supervised, {**TOOL_CALL, "_meta": None}),
])
def test_a_declined_mcp_elicitation_answers_codex_with_an_action_and_no_card(tmp_path, permission_mode, params):
    service, engine, task = make_task(tmp_path, permission_mode)
    run_turn(service, engine, task.id, MCP_ELICITATION_METHOD, params)
    wait_for_status(service, task.id, SessionStatus.completed)
    assert engine.decisions == [{"action": "decline"}]
    assert not [event for event in service.events(task.id).items if event.type == EventType.approval]


def test_approval_replies_match_the_bundled_codex_schema(tmp_path):
    jsonschema = pytest.importorskip("jsonschema")
    codex_cli_bin = pytest.importorskip("codex_cli_bin")
    binary = next(iter(sorted((Path(codex_cli_bin.__file__).parent / "bin").glob("codex*"))), None)
    if binary is None:
        pytest.skip("no bundled Codex binary")
    (tmp_path / "home").mkdir()
    subprocess.run(
        [str(binary), "app-server", "generate-json-schema", "--out", str(tmp_path / "schema")],
        check=True, capture_output=True, timeout=120, env={**os.environ, "CODEX_HOME": str(tmp_path / "home")},
    )
    tool_reply = json.loads((tmp_path / "schema" / "McpServerElicitationRequestResponse.json").read_text())
    for decision in ("accept", "decline"):
        jsonschema.validate(engine_reply(MCP_ELICITATION_METHOD, decision), tool_reply)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({"decision": "accept"}, tool_reply)
    grant = json.loads((tmp_path / "schema" / "PermissionsRequestApprovalResponse.json").read_text())
    for decision in ("accept", "decline"):
        jsonschema.validate(engine_reply(PERMISSIONS_METHOD, decision, NETWORK_ASK), grant)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({"decision": "accept"}, grant)


@pytest.mark.parametrize(("decision", "reply"), [
    (ApprovalDecision.approve_once, {"permissions": {"network": {"enabled": True}}}),
    (ApprovalDecision.deny, {"permissions": {}}),
])
def test_a_sandbox_permission_ask_answers_codex_with_a_grant(tmp_path, decision, reply):
    service, engine, task = make_task(tmp_path)
    run_turn(service, engine, task.id, PERMISSIONS_METHOD, NETWORK_ASK)
    wait_for_status(service, task.id, SessionStatus.awaiting_approval)
    pending = service.get_session(task.id).pending_approval
    assert (pending.title, pending.detail) == ("Grant additional access", "Fetch the package index")
    service.resolve_approval(task.id, pending.id, decision)
    wait_for_status(service, task.id, SessionStatus.completed)
    assert engine.decisions == [reply]


def test_a_read_only_task_grants_no_sandbox_permission(tmp_path):
    service, engine, task = make_task(tmp_path, PermissionMode.read_only)
    run_turn(service, engine, task.id, PERMISSIONS_METHOD, NETWORK_ASK)
    wait_for_status(service, task.id, SessionStatus.completed)
    assert engine.decisions == [{"permissions": {}}]
    assert [event.title for event in service.events(task.id).items if event.type == EventType.command_result] == [
        "Declined: this task is Read only",
    ]
