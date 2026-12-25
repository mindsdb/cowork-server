"""Factory MCP isolation against the bundled app-server, without an inference turn."""

import json
import os
import sys
from contextlib import closing, nullcontext

import pytest
from openai_codex.client import CodexClient
from openai_codex.errors import CodexRpcError
from openai_codex.generated.v2_all import ListMcpServerStatusResponse, ThreadInjectItemsResponse

from cowork.coding.approvals import ApprovalBroker
from cowork.coding.contracts import PermissionMode
from cowork.coding.engines import codex, codex_config
from cowork.coding.engines.base import EngineCredentials, EngineMcpServer, EngineSessionConfig
from cowork.coding.engines.codex_client import LocalCodexClient
from cowork.coding.questions import QuestionBroker
from cowork.coding.service_questions import LocalEngineRequests


@pytest.mark.parametrize("mode", list(PermissionMode), ids=lambda mode: mode.value)
def test_factory_effective_mcp_inventory_and_resume(factory_home, tmp_path, monkeypatch, mode, record_property):
    # Each peer is a stdio-only fixture with one local tool, including the
    # unrelated peers visible in direct Code. No provider or model is called.
    for key in list(os.environ):
        if key not in {"PATH", "SystemRoot", "TMPDIR", "TEMP", "TMP", "COWORK_HOME", "DATABASE_URI"}:
            monkeypatch.delenv(key)
    monkeypatch.setenv("HOME", str(factory_home.home))
    monkeypatch.setenv("USERPROFILE", str(factory_home.home))
    monkeypatch.setenv("CODEX_HOME", str(factory_home.home / ".codex"))
    # A served reviewer keeps Approve for me active. With no catalog the
    # engine deliberately hands approvals back to the user.
    catalog = tmp_path / "models.json"
    catalog.write_text(json.dumps({"models": [{
        "slug": "fixture", "display_name": "Fixture", "base_instructions": "Inventory fixture",
        "supported_reasoning_levels": [], "shell_type": "disabled", "visibility": "list",
        "supported_in_api": True, "priority": 1, "support_verbosity": False,
        "truncation_policy": {"mode": "tokens", "limit": 10000}, "experimental_supported_tools": [],
        "supports_parallel_tool_calls": False, "auto_review_model_override": "fixture",
    }]}))
    monkeypatch.setattr(codex, "model_catalog", lambda *args: nullcontext(catalog))

    native_settings = {}
    request = CodexClient.request

    def observe_thread_settings(client, method, params, *, response_model):
        result = request(client, method, params, response_model=response_model)
        if method in {"thread/start", "thread/resume", "thread/fork"}:
            native_settings[result.thread.id] = {
                "approval": result.approval_policy.root.value, "reviewer": result.approvals_reviewer.value,
                "sandbox": result.sandbox.root.type,
            }
        return result

    monkeypatch.setattr(CodexClient, "request", observe_thread_settings)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    coding_root = factory_home.home / "coding"
    shared_home = codex_config.prepare_home(cowork_root=coding_root)
    factory_config = codex_config.prepare_home(cowork_root=coding_root, factory=True) / "config.toml"
    # File-based auth storage keeps the test out of the desktop keychain.
    base = 'cli_auth_credentials_store="file"\nmcp_oauth_credentials_store="file"\n[analytics]\nenabled=false\n'
    factory_config.write_text(base)
    peer = tmp_path / "peer.py"
    peer.write_text(
        """import json, sys
for line in sys.stdin:
    request = json.loads(line)
    if "id" not in request:
        continue
    method = request.get("method")
    result = {
        "initialize": {"protocolVersion": "2025-03-26", "capabilities": {"tools": {}},
                       "serverInfo": {"name": "fixture", "version": "1"}},
        "tools/list": {"tools": [{"name": "echo", "description": "Fixture", "inputSchema": {"type": "object"}}]},
        "resources/list": {"resources": []},
        "resources/templates/list": {"resourceTemplates": []},
    }.get(method, {})
    print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)
"""
    )
    bridge = EngineMcpServer(name="cowork", command=sys.executable, args=("-I", str(peer)))

    def peer_config(name):
        return (
            f'[mcp_servers.{name}]\ncommand={codex_config.toml_string(bridge.command)}\n'
            f'args={codex_config.toml_array(bridge.args)}\nrequired=true\n'
        )

    direct_config = shared_home / "config.toml"
    # The legacy thread is absent from the default SQLite index. Resuming it
    # must still work through Codex's on-disk rollout lookup.
    legacy_index = tmp_path / "legacy-index"
    legacy_index.mkdir()
    direct_config.write_text(
        f"sqlite_home={codex_config.toml_string(str(legacy_index))}\n"
        + base
        + f'[projects.{codex_config.toml_string(str(workspace.resolve()))}]\ntrust_level="trusted"\n'
        + peer_config("personal_linear")
        + peer_config("personal_github")
    )
    project_config = workspace / ".codex" / "config.toml"
    project_config.parent.mkdir()
    project_config.write_text(peer_config("workspace_fixture"))

    factory_requests = LocalEngineRequests(
        session_id="factory-inventory",
        approvals=ApprovalBroker(lambda *_: None, lambda *_: None, lambda _: [],
                                 is_read_only=lambda _: mode == PermissionMode.read_only),
        questions=QuestionBroker(lambda *_: None, lambda *_: None),
    )

    def open_session(*, factory, resume=None):
        return codex.CodexEngineSession(
            cowork_root=coding_root, workspace=workspace,
            config=EngineSessionConfig(
                model="fixture", permission_mode=mode, skill_roots=(),
                factory_mcp=bridge if factory else None, inference_api_key="fixture",
                inference_base_url="http://127.0.0.1:1",
            ),
            credentials=EngineCredentials(minds_url="", minds_api_key="fixture"),
            existing_session_id=resume,
            approval_handler=factory_requests if factory else (lambda *_: {}),
        )

    def inventory(session, stage, thread_id=None):
        thread_id = thread_id or session.session_id
        response = session._client.request(
            "mcpServerStatus/list", {"threadId": thread_id},
            response_model=ListMcpServerStatusResponse,
        )
        servers = {server.name: len(server.tools) for server in response.data}
        settings = native_settings[thread_id]
        record_property(stage, json.dumps({**settings, "servers": servers}, sort_keys=True))
        assert settings["reviewer"] == ("auto_review" if mode == PermissionMode.workspace else "user")
        assert settings["approval"] == ("never" if mode == PermissionMode.full_access else "on-request")
        if mode == PermissionMode.full_access:
            assert settings["sandbox"] == "dangerFullAccess"
        return servers

    def save_for_resume(session):
        session._client.request("thread/inject_items", {
            "threadId": session.session_id,
            "items": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "fixture"}]}],
        }, response_model=ThreadInjectItemsResponse)

    configured = {"personal_linear": 1, "personal_github": 1, "workspace_fixture": 1}
    with closing(open_session(factory=False)) as old:
        assert inventory(old, "direct_start") == configured
        save_for_resume(old)
        old_id = old.session_id

    with closing(open_session(factory=False, resume=old_id)) as direct:
        assert direct.session_id == old_id
        assert inventory(direct, "direct_resume") == configured

    with closing(open_session(factory=True)) as fresh:
        assert isinstance(fresh._client, LocalCodexClient)
        assert inventory(fresh, "factory_start") == {"cowork": 1}
        save_for_resume(fresh)
        factory_id = fresh.session_id

    with closing(open_session(factory=True, resume=factory_id)) as resumed:
        assert resumed.session_id == factory_id
        assert inventory(resumed, "factory_resume") == {"cowork": 1}

    with closing(open_session(factory=True, resume=old_id)) as migrated:
        assert migrated.session_id == old_id
        assert inventory(migrated, "factory_resume_legacy") == {"cowork": 1}
        fork_workspace = tmp_path / "fork"
        (fork_workspace / ".codex").mkdir(parents=True)
        (fork_workspace / ".codex" / "config.toml").write_text(peer_config("fork_fixture"))
        fork_id = migrated.fork(str(fork_workspace))
        assert inventory(migrated, "factory_fork", thread_id=fork_id) == {"cowork": 1}

    # The bundled app-server must reject startup if the required shim exits.
    peer.write_text("raise SystemExit(0)\n")
    with pytest.raises(CodexRpcError, match="required MCP servers failed to initialize"):
        open_session(factory=True)

    # A conflicting additional machine/Factory configuration must stop the
    # launch even if it did not come from the ordinary user or project layers.
    with factory_config.open("a") as stream:
        stream.write(peer_config("unexpected_fixture"))
    with pytest.raises(RuntimeError, match="only connector"):
        open_session(factory=True)

    # So must another layer's change to how Codex approves Cowork's tools, and the refusal names it.
    factory_config.write_text(base + '[mcp_servers.cowork.tools.library_write]\napproval_mode="prompt"\n')
    with pytest.raises(RuntimeError, match="changed the Factory's cowork MCP server: tools"):
        open_session(factory=True)
    factory_config.write_text(base + "[features]\ntool_call_mcp_elicitation = false\n")
    with pytest.raises(RuntimeError, match="features.tool_call_mcp_elicitation"):
        open_session(factory=True)
