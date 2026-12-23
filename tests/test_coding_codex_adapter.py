from __future__ import annotations

import contextlib
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from cowork.coding.contracts import PERMISSION_LABELS, EventType, ExtensionInventory, PermissionMode
from cowork.coding.engines import codex as codex_module
from cowork.coding.engines import codex_config, codex_events, codex_skills
from cowork.coding.engines.base import (
    EngineCredentials,
    EngineInputReference,
    EngineMcpServer,
    EngineSessionConfig,
)
from cowork.coding import shells
from cowork.coding.engines.codex_extensions import add_extension_response
from cowork.coding.redaction import sanitize


def test_mindshub_responses_base_url_is_normalized_once() -> None:
    assert codex_config.responses_base_url("https://api.mindshub.ai") == "https://api.mindshub.ai/v1"
    assert codex_config.responses_base_url("https://api.mindshub.ai/v1/") == "https://api.mindshub.ai/v1"


def test_child_connection_forks_source_and_discards_only_its_new_thread(tmp_path, monkeypatch):
    from openai_codex.client import CodexClient

    client = Mock(spec=CodexClient)
    client._proc = None
    client.request.return_value = SimpleNamespace(data=[])
    client.thread_fork.return_value.thread.id = "new-child"
    client.next_notification.side_effect = OSError("end of test stream")
    monkeypatch.setattr("cowork.coding.engines.codex_client.PatchFilesCodexClient", lambda **_: client)
    monkeypatch.setattr(codex_module, "model_catalog", lambda *_: contextlib.nullcontext(None))
    child = codex_module.CodexEngineSession(
        cowork_root=tmp_path, workspace=tmp_path,
        config=EngineSessionConfig(
            model="test-model", permission_mode=PermissionMode.supervised, fork_from_thread_id="live-parent",
            session_id="child-task", skill_roots=(), inference_api_key="child-capability",
            inference_base_url="http://127.0.0.1:1",
        ),
        credentials=EngineCredentials(minds_url="", minds_api_key="test-key"),
        existing_session_id=None, approval_handler=lambda *_: {"decision": "decline"},
    )
    try:
        source, params = client.thread_fork.call_args.args
        assert source == "live-parent" and child.session_id == "new-child"
        assert params["cwd"] == str(tmp_path) and params["deferGoalContinuation"] is True
        client.thread_start.assert_not_called()
        client.thread_resume.assert_not_called()
        child.discard_unpublished_fork(child.session_id)
        assert client.request.call_args.args == ("thread/delete", {"threadId": "new-child"})
    finally:
        child.close()


@pytest.mark.parametrize(("task_mode", "factory", "collaboration"), [
    ("build", False, "default"), ("plan", False, "plan"), ("build", True, "default"), ("plan", True, "default"),
])
def test_only_codes_own_plan_task_sends_codex_plan_mode(tmp_path, monkeypatch, task_mode, factory, collaboration) -> None:
    """Plan mode's instructions tell the model not to act, so a build task must not carry them. Nor may a Factory
    agent's plan task, whose plan step saves its page and asks for the go through Cowork's tools: its sandbox stays
    read-only and its approval "never" until the go's build turn."""
    from openai_codex.client import CodexClient

    client = Mock(spec=CodexClient)
    client._proc = None
    client.request.return_value = SimpleNamespace(data=[])
    client.thread_start.return_value.thread.id = "thread"
    client.next_notification.side_effect = OSError("end of test stream")
    monkeypatch.setattr("cowork.coding.engines.codex_client.PatchFilesCodexClient", lambda **_: client)
    monkeypatch.setattr(codex_module, "model_catalog", lambda *_: contextlib.nullcontext(None))
    # The Mock client resolves no config layers for the Factory server check to read.
    monkeypatch.setattr(codex_module.CodexEngineSession, "_check_factory_mcp", lambda *_: None)
    session = codex_module.CodexEngineSession(
        cowork_root=tmp_path, workspace=tmp_path,
        config=EngineSessionConfig(
            model="test-model", permission_mode=PermissionMode.supervised, task_mode=task_mode, session_id="task",
            skill_roots=(), inference_api_key="capability", inference_base_url="http://127.0.0.1:1",
            factory_mcp=EngineMcpServer(name="cowork", command="/usr/bin/true", args=()) if factory else None,
        ),
        credentials=EngineCredentials(minds_url="", minds_api_key="test-key"),
        existing_session_id=None, approval_handler=lambda *_: {"decision": "decline"},
    )
    try:
        session.start_turn("Read the work item")
        params = client.turn_start.call_args.kwargs["params"]
        assert params["collaborationMode"]["mode"] == collaboration
        assert params["approvalPolicy"] == ("never" if task_mode == "plan" else "on-request")
    finally:
        session.close()


def test_permission_mode_maps_to_codex_approval_policy() -> None:
    assert codex_config.approval_policy(PermissionMode.read_only) == "on-request"
    assert codex_config.approval_policy(PermissionMode.supervised) == "on-request"
    assert codex_config.approval_policy(PermissionMode.workspace) == "on-request"
    assert codex_config.approval_policy(PermissionMode.full_access) == "never"


def test_only_approve_for_me_hands_approvals_to_the_codex_reviewer() -> None:
    assert codex_config.approvals_reviewer(PermissionMode.read_only) == "user"
    assert codex_config.approvals_reviewer(PermissionMode.supervised) == "user"
    assert codex_config.approvals_reviewer(PermissionMode.workspace) == "auto_review"
    assert codex_config.approvals_reviewer(PermissionMode.full_access) == "user"
    assert codex_config.sandbox_mode(PermissionMode.read_only) == "read-only"
    assert codex_config.sandbox_mode(PermissionMode.supervised) == "workspace-write"
    assert codex_config.sandbox_mode(PermissionMode.full_access) == "danger-full-access"
    assert codex_config.sandbox_policy(PermissionMode.read_only) == {"type": "readOnly", "networkAccess": False}
    assert codex_config.sandbox_policy(PermissionMode.full_access) == {"type": "dangerFullAccess"}
    assert codex_config.sandbox_policy(PermissionMode.workspace) == {
        "type": "workspaceWrite",
        "networkAccess": False,
        "writableRoots": [],
    }


def test_codex_uses_the_loopback_inference_proxy() -> None:
    assert codex_config.local_inference_base_url(26866) == "http://127.0.0.1:26866/api/v1/coding/inference"


def test_codex_model_discovery_keeps_models_that_need_credits(monkeypatch) -> None:
    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return {
                "data": [
                    {"id": "mindshub_air", "enabled": True},
                    {"id": "fable", "enabled": False},
                    {"id": "gpt-codex", "kind": "chat", "enabled": False},
                    {"id": "embed-small", "enabled": False, "embedding": True},
                    {"id": "jev", "kind": "decision", "enabled": True, "embedding": False},
                    {"id": "jev-1.13.0", "kind": "decision", "enabled": True},
                    {"id": "other-decision-model", "kind": "decision", "enabled": True},
                    {"id": "gpt-image-2.6-flare", "kind": "image", "enabled": True},
                    {"id": "gpt-image-2.6-sunburst", "kind": "image", "enabled": False},
                    {"id": "auto", "kind": "router", "enabled": True},
                ],
            }

    class FakeClient:
        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            return None

        def get(self, url: str, *, headers: dict[str, str]) -> FakeResponse:
            assert url == "https://api.mindshub.ai/v1/models"
            assert headers == {"Authorization": "Bearer mdb_test"}
            return FakeResponse()

    monkeypatch.setattr(codex_module.httpx, "Client", lambda **_kwargs: FakeClient())

    models = codex_module.CodexEngine().discover_models(
        EngineCredentials(minds_url="https://api.mindshub.ai", minds_api_key="mdb_test"),
    )

    assert models == ["mindshub_air", "fable", "gpt-codex"]


@pytest.mark.parametrize("status_code", [401, 403])
def test_codex_model_discovery_classifies_authentication_failures(
    monkeypatch: pytest.MonkeyPatch, status_code: int
) -> None:
    response = httpx.Response(
        status_code,
        request=httpx.Request("GET", "https://api.mindshub.ai/v1/models"),
    )

    class FakeClient:
        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            return None

        def get(self, *_args, **_kwargs) -> httpx.Response:
            return response

    monkeypatch.setattr(codex_module.httpx, "Client", lambda **_kwargs: FakeClient())

    with pytest.raises(
        codex_module.ModelDiscoveryAuthenticationError,
        match="sign-in does not match this server",
    ):
        codex_module.CodexEngine().discover_models(
            EngineCredentials(minds_url="https://api.mindshub.ai", minds_api_key="mdb_test"),
        )


def test_codex_model_discovery_reports_an_unreadable_model_list_plainly(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # A gzip body without a Content-Encoding header reaches httpx undecoded.
    response = httpx.Response(
        200,
        content=b"\x1f\x8b\x08\x00compressed",
        headers={"content-type": "application/json"},
        request=httpx.Request("GET", "https://api.mindshub.ai/v1/models"),
    )

    class FakeClient:
        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            return None

        def get(self, *_args, **_kwargs) -> httpx.Response:
            return response

    monkeypatch.setattr(codex_module.httpx, "Client", lambda **_kwargs: FakeClient())

    with pytest.raises(codex_module.ModelDiscoveryUnavailableError, match="Couldn't load models from MindsHub"):
        codex_module.CodexEngine().discover_models(
            EngineCredentials(minds_url="https://api.mindshub.ai", minds_api_key="mdb_test"),
        )
    assert "content-encoding None" in caplog.text
    assert "codec" not in caplog.text


def test_codex_child_environment_never_contains_the_real_mindshub_key() -> None:
    environment = codex_config.client_environment(
        Path("/tmp/codex-home"), inference_api_key="session-inference-token",
    )
    assert environment == {
        "CODEX_HOME": "/tmp/codex-home",
        "MINDSHUB_CODEX_API_KEY": "session-inference-token",
        "CODEX_API_KEY": "",
        "CODEX_ACCESS_TOKEN": "",
    }
    assert "mdb_real-secret" not in environment.values()


def test_codex_child_environment_refuses_a_session_without_its_own_credential() -> None:
    with pytest.raises(RuntimeError, match="own inference credential"):
        codex_config.client_environment(Path("/tmp/codex-home"), inference_api_key="")


def test_interactive_terminal_prefers_bash_over_the_users_shell(monkeypatch) -> None:
    monkeypatch.setenv("SHELL", "/bin/zsh")
    monkeypatch.setattr(
        shells,
        "_resolve_executable",
        lambda candidate: "/opt/homebrew/bin/bash" if candidate == "bash" else candidate,
    )

    assert codex_config.interactive_shell() == ["/opt/homebrew/bin/bash", "--login"]


def test_windows_skips_the_legacy_wsl_bash_launcher() -> None:
    assert shells._windows_bash_is_compatible(r"C:\Program Files\Git\bin\bash.exe") is True
    assert shells._windows_bash_is_compatible(r"C:\Windows\System32\bash.exe") is False


def test_bash_terminal_suppresses_the_misleading_macos_zsh_notice(monkeypatch) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("COLORTERM", "truecolor")
    assert codex_config.interactive_shell_environment(["/bin/bash", "--login"]) == {
        "BASH_SILENCE_DEPRECATION_WARNING": "1",
        "PREFIX": "",
        "npm_config_prefix": "",
    }
    assert codex_config.interactive_shell_environment(["/bin/zsh", "--login"]) == {
        "PREFIX": "",
        "npm_config_prefix": "",
    }


def test_interactive_terminal_does_not_inherit_the_apps_private_npm_prefix(
    monkeypatch,
) -> None:
    monkeypatch.setenv("npm_config_prefix", "/Users/example/.hermes/node")

    environment = codex_config.interactive_shell_environment(["/bin/zsh", "--login"])

    assert environment["npm_config_prefix"] == ""
    assert environment["PREFIX"] == ""


def test_terminal_workspace_uses_a_human_label_without_changing_the_target(tmp_path: Path) -> None:
    workspace = tmp_path / "workspaces" / "7cf89628-023b-44e1-ab3d-498d8153cff4"
    workspace.mkdir(parents=True)

    alias = codex_config.terminal_workspace(
        tmp_path / "cowork-data",
        "7cf89628-023b-44e1-ab3d-498d8153cff4",
        workspace,
        "MindsHub Code QA",
    )

    assert alias.name == "MindsHub Code QA"
    assert alias.is_symlink()
    assert alias.resolve() == workspace.resolve()
    assert codex_config.interactive_shell_environment(["/bin/bash", "--login"], alias)["PWD"] == str(alias)


def test_codex_runtime_values_cannot_be_overridden_by_project_environment() -> None:
    environment = codex_config.client_environment(
        Path("/tmp/codex-home"),
        (("PROJECT_NAME", "atlas"), ("CODEX_HOME", "/wrong"), ("MINDSHUB_CODEX_API_KEY", "wrong")),
        inference_api_key="session-inference-token",
    )

    assert environment["PROJECT_NAME"] == "atlas"
    assert environment["CODEX_HOME"] == "/tmp/codex-home"
    assert environment["MINDSHUB_CODEX_API_KEY"] == "session-inference-token"


def test_codex_runtime_home_is_persistent_and_isolated_from_shell_config(
    monkeypatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "unrelated-user-home"))

    assert codex_config.persistent_home(tmp_path / "coding") == tmp_path / "coding" / "codex-home"
    assert codex_config.user_skills_root() == tmp_path / "unrelated-user-home" / "skills"


def test_turn_input_lists_attached_files_as_text_and_keeps_local_images() -> None:
    # Codex drops a file sent as a ``mention`` input, so the model must be
    # told the path in text to read it.
    items = codex_config.turn_input(
        "Compare these files",
        (
            EngineInputReference(name="src/app.ts", path="/work/src/app.ts", kind="mention"),
            EngineInputReference(name="design.png", path="/tmp/design.png", kind="local_image"),
            EngineInputReference(
                name="notes.md", path="/home/me/notes.md", kind="mention", line_start=3, line_end=7,
            ),
        ),
    )

    assert items == [
        {"type": "text", "text": "Compare these files"},
        {
            "type": "text",
            "text": (
                "Attached files and folders. Read them from these paths:\n"
                "- src/app.ts: /work/src/app.ts\n"
                "- notes.md, lines 3-7: /home/me/notes.md"
            ),
        },
        {"type": "localImage", "path": "/tmp/design.png"},
    ]
    assert all(item["type"] != "mention" for item in items)


def test_turn_input_without_attachments_is_just_the_prompt() -> None:
    assert codex_config.turn_input("Do it", ()) == [{"type": "text", "text": "Do it"}]


def test_codex_launch_policy_is_resolved_once_for_client_and_thread(monkeypatch) -> None:
    monkeypatch.delenv(codex_config.AUTO_COMPACT_TOKEN_LIMIT_ENV, raising=False)
    launch = codex_config.prepare_launch(
        EngineSessionConfig(
            model="fable",
            permission_mode=PermissionMode.workspace,
            reasoning_effort="high",
            service_tier="priority",
            personality="pragmatic",
            network_access=True,
            web_search=True,
            additional_dirs=("/extra",),
            developer_instructions="Use the project playbook.",
            session_id="task-123",
            cowork_root="/cowork-data",
            project_linked=True,
        ),
        Path("/workspace"),
        "http://127.0.0.1:26866/api/v1/coding/inference",
        platform="linux",
    )

    assert launch.approval_policy == "on-request"
    assert launch.approvals_reviewer == "auto_review"
    assert launch.sandbox_policy == {
        "type": "workspaceWrite",
        "networkAccess": True,
        "writableRoots": ["/workspace", "/extra"],
    }
    assert 'model="fable"' in launch.config_overrides
    assert 'model_reasoning_effort="high"' in launch.config_overrides
    assert 'service_tier="priority"' in launch.config_overrides
    assert 'web_search="live"' in launch.config_overrides
    # The engine adds a compaction limit only once it knows whether the
    # catalog loaded.
    assert not any(item.startswith("model_auto_compact_token_limit=") for item in launch.config_overrides)
    assert any(item.startswith("mcp_servers.mindshub_code.command=") for item in launch.config_overrides)
    assert any('"cowork.coding.integration_mcp","/cowork-data","task-123"' in item for item in launch.config_overrides)
    assert "mcp_servers.mindshub_code.required=true" in launch.config_overrides
    assert launch.thread_params["developerInstructions"] == "Use the project playbook."
    assert launch.thread_params["approvalPolicy"] == launch.approval_policy
    assert launch.thread_params["approvalsReviewer"] == "auto_review"
    assert launch.thread_params["sandbox"] == "workspace-write"


def test_a_tasks_gateway_asks_through_its_approval_broker_beside_the_factory_parts(tmp_path, monkeypatch) -> None:
    import socket

    from openai_codex.client import CodexClient

    from cowork.coding.approvals import ApprovalBroker
    from cowork.coding.contracts import ApprovalDecision
    from cowork.coding.service_questions import LocalEngineRequests

    client, configs, opened = Mock(spec=CodexClient), [], []
    client._proc = None
    client.request.return_value = SimpleNamespace(data=[])
    client.thread_start.return_value.thread.id = "thread"
    client.next_notification.side_effect = OSError("end of test stream")
    monkeypatch.setattr(
        "cowork.coding.engines.codex_client.LocalCodexClient", lambda *, config, **_: configs.append(config) or client,
    )
    monkeypatch.setattr(codex_module, "model_catalog", lambda *_: contextlib.nullcontext(None))
    monkeypatch.setattr(codex_module.CodexEngineSession, "_check_factory_mcp", lambda *_: None)
    # Only a Mac's task uses the gateway. Its wiring is the same everywhere.
    monkeypatch.setattr(codex_config, "uses_site_gateway", lambda _config: True)
    disk_full = True

    def open_card(_task, pending) -> None:
        if disk_full:
            raise OSError("disk unavailable")
        opened.append(pending)
        broker.resolve("task", pending.id, ApprovalDecision.approve_once)

    broker = ApprovalBroker(open_card, lambda *_: None, lambda _task: [])
    session = codex_module.CodexEngineSession(
        cowork_root=tmp_path, workspace=tmp_path,
        config=EngineSessionConfig(
            model="test-model", permission_mode=PermissionMode.supervised, session_id="task", skill_roots=(),
            inference_api_key="capability", developer_instructions="Project rules.",
            factory_mcp=EngineMcpServer(name="cowork", command="/usr/bin/true", args=()),
        ),
        credentials=EngineCredentials(minds_url="", minds_api_key="test-key"),
        existing_session_id=None, approval_handler=LocalEngineRequests("task", broker, Mock()),
    )
    gateway = session._gateway
    address = gateway._server.server_address
    try:
        environment = configs[0].env
        assert environment["HTTPS_PROXY"] == f"http://127.0.0.1:{address[1]}"
        assert environment["CODEX_HOME"] == str(tmp_path / "sessions" / "task" / "factory-codex-home")
        instructions = client.thread_start.call_args.args[0]["developerInstructions"].split("\n\n")
        assert instructions[0] == "Project rules." and "cowork MCP server" in instructions[1]
        assert instructions[2] == codex_config._GATEWAY_INSTRUCTIONS

        # A card that couldn't open refuses the connection, and the next one asks again: no one answered it.
        assert gateway.allows("example.net", 443) is False
        disk_full = False
        assert gateway.allows("example.net", 443) is True
        assert gateway.allows("example.net", 443) is True and len(opened) == 1
        session.start_turn("Next")
        assert gateway.allows("example.net", 443) is True and len(opened) == 2
    finally:
        session.close()
    with pytest.raises(OSError):
        socket.create_connection(address, timeout=2)


def test_codex_integration_mcp_server_gets_this_installs_connector_storage(monkeypatch) -> None:
    monkeypatch.setenv("COWORK_HOME", "/Users/me/.cowork-stable")
    monkeypatch.setenv("COWORK_VAULT_DIR", "/Users/me/.cowork-stable/orgs/org-a/data-vault")
    monkeypatch.setenv("CONNECTOR_VAULT_DIR", "/legacy/vault")
    launch = codex_config.prepare_launch(
        EngineSessionConfig(
            model="gpt",
            permission_mode=PermissionMode.workspace,
            session_id="task-123",
            cowork_root="/cowork-data",
            project_linked=True,
        ),
        Path("/workspace"),
        "http://127.0.0.1:26866/api/v1/coding/inference",
    )

    assert 'mcp_servers.mindshub_code.env.COWORK_HOME="/Users/me/.cowork-stable"' in launch.config_overrides
    assert 'mcp_servers.mindshub_code.env.COWORK_VAULT_DIR="/Users/me/.cowork-stable/orgs/org-a/data-vault"' in launch.config_overrides
    assert 'mcp_servers.mindshub_code.env.CONNECTOR_VAULT_DIR="/legacy/vault"' in launch.config_overrides


def test_codex_folder_task_without_a_project_launches_no_integration_mcp_server() -> None:
    launch = codex_config.prepare_launch(
        EngineSessionConfig(
            model="gpt",
            permission_mode=PermissionMode.workspace,
            session_id="task-123",
            cowork_root="/cowork-data",
        ),
        Path("/workspace"),
        "http://127.0.0.1:26866/api/v1/coding/inference",
    )

    assert not any(item.startswith("mcp_servers.") for item in launch.config_overrides)


@pytest.mark.parametrize("has_catalog", [True, False])
def test_codex_auto_compact_threshold_can_be_tuned_for_runtime_verification(monkeypatch, has_catalog) -> None:
    monkeypatch.setenv(codex_config.AUTO_COMPACT_TOKEN_LIMIT_ENV, "12000")

    assert codex_config.auto_compact_token_limit(has_catalog=has_catalog) == 12000


def test_codex_auto_compact_threshold_comes_from_the_catalog_window(monkeypatch) -> None:
    monkeypatch.delenv(codex_config.AUTO_COMPACT_TOKEN_LIMIT_ENV, raising=False)

    assert codex_config.auto_compact_token_limit(has_catalog=True) is None


def test_codex_fallback_threshold_clears_the_fixed_prompt_prefix(monkeypatch) -> None:
    # Instructions plus forwarded Linear and GitHub tool schemas come to
    # roughly 35k tokens, and each tool call adds about 3k. A limit that
    # leaves little room above the prefix compacts every call.
    monkeypatch.delenv(codex_config.AUTO_COMPACT_TOKEN_LIMIT_ENV, raising=False)
    fixed_prefix, tokens_per_call = 35_000, 3_000

    limit = codex_config.auto_compact_token_limit(has_catalog=False)

    assert (limit - fixed_prefix) // tokens_per_call >= 20


@pytest.mark.parametrize("value", ["not-a-number", "0", "-1"])
def test_codex_auto_compact_threshold_ignores_invalid_overrides(monkeypatch, value: str) -> None:
    monkeypatch.setenv(codex_config.AUTO_COMPACT_TOKEN_LIMIT_ENV, value)

    assert codex_config.auto_compact_token_limit(has_catalog=True) is None
    assert codex_config.auto_compact_token_limit(has_catalog=False) == codex_config.FALLBACK_AUTO_COMPACT_TOKEN_LIMIT


def test_extension_inventory_normalizes_codex_skills_and_mcp_servers() -> None:
    inventory = ExtensionInventory()
    skill = SimpleNamespace(
        name="review",
        description="Review completed work",
        short_description=None,
        enabled=True,
        scope="user",
        path="/skills/review/SKILL.md",
    )
    add_extension_response(
        inventory,
        "skills",
        SimpleNamespace(data=[SimpleNamespace(skills=[skill])]),
    )
    server = SimpleNamespace(
        name="github",
        server_info=SimpleNamespace(name="github", title="GitHub", description="Repository tools"),
        auth_status="authenticated",
        tools={"issues": object(), "pulls": object()},
        resources=[],
    )
    add_extension_response(
        inventory,
        "mcp",
        SimpleNamespace(data=[server]),
    )

    assert inventory.skills[0].label == "review"
    assert inventory.skills[0].path == "/skills/review/SKILL.md"
    assert inventory.mcp_servers[0].label == "GitHub"
    assert inventory.mcp_servers[0].detail == "2 tools · 0 resources"


def test_extension_inventory_describes_mcp_sign_in_state_in_plain_words() -> None:
    from openai_codex.generated.v2_all import McpAuthStatus

    inventory = ExtensionInventory()
    servers = [
        SimpleNamespace(name=name, server_info=None, auth_status=auth_status, tools={"a": 1, "b": 2}, resources=[])
        for name, auth_status in (
            ("mindshub-code", McpAuthStatus.unsupported),
            ("github", McpAuthStatus.not_logged_in),
            ("linear", McpAuthStatus.o_auth),
        )
    ]
    add_extension_response(inventory, "mcp", SimpleNamespace(data=servers))

    assert [entry.status for entry in inventory.mcp_servers] == ["No sign-in needed", "Sign-in required", "Signed in"]
    assert inventory.mcp_servers[0].detail == "2 tools · 0 resources"


def _codex_skill(name: str, path: Path | None, scope: str) -> SimpleNamespace:
    from openai_codex.generated.v2_all import AbsolutePathBuf

    return SimpleNamespace(
        name=name,
        description=f"{name} skill",
        short_description=None,
        enabled=True,
        scope=scope,
        path=AbsolutePathBuf(str(path)) if path else None,
    )


def _skills_inventory(skills: list[SimpleNamespace], skill_roots: tuple[Path, ...]) -> ExtensionInventory:
    inventory = ExtensionInventory()
    add_extension_response(
        inventory,
        "skills",
        SimpleNamespace(data=[SimpleNamespace(skills=skills)]),
        skill_roots=skill_roots,
    )
    return inventory


def test_extension_inventory_folds_a_skill_installed_in_both_skill_roots(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    snapshot_root = tmp_path / "snapshot"
    user_root = tmp_path / "codex" / "skills"
    user_copy = _codex_skill("Thermo Nuclear Review", user_root / "thermo-nuclear-review" / "SKILL.md", "user")
    snapshot_copy = _codex_skill("thermo-nuclear-review", snapshot_root / "thermo-nuclear-review" / "SKILL.md", "user")

    inventory = _skills_inventory([user_copy, snapshot_copy], (snapshot_root,))

    assert [entry.path for entry in inventory.skills] == [str(snapshot_root / "thermo-nuclear-review" / "SKILL.md")]
    surviving = inventory.skills[0]
    assert [hidden.path for hidden in surviving.supersedes] == [str(user_root / "thermo-nuclear-review" / "SKILL.md")]
    assert surviving.supersedes[0].label == "Thermo Nuclear Review"
    assert surviving.supersedes[0].description == "Thermo Nuclear Review skill"
    assert surviving.detail == "Task snapshot · also installed in your Codex skills folder"
    assert len({entry.id for entry in inventory.skills}) == len(inventory.skills)


def test_extension_inventory_ids_survivors_by_their_fold_key(tmp_path: Path) -> None:
    user_root = tmp_path / "codex" / "skills"
    titled = _codex_skill("Thermo Nuclear Review", user_root / "Thermo Nuclear Review" / "SKILL.md", "user")
    hyphenated = _codex_skill("Thermo-Nuclear-Review", user_root / "thermo-nuclear-review" / "SKILL.md", "user")

    inventory = _skills_inventory([titled, hyphenated], ())

    assert [entry.id for entry in inventory.skills] == ["thermo-nuclear-review"]
    assert inventory.skills[0].label == "Thermo Nuclear Review"
    assert [hidden.id for hidden in inventory.skills[0].supersedes] == ["Thermo-Nuclear-Review"]


def test_extension_inventory_keeps_a_pathless_skill_out_of_the_snapshot_root(tmp_path: Path) -> None:
    snapshot_root = tmp_path / "snapshot"
    pathless = _codex_skill("review", None, "user")
    snapshot_copy = _codex_skill("review", snapshot_root / "review" / "SKILL.md", "repo")

    inventory = _skills_inventory([pathless, snapshot_copy], (snapshot_root,))

    assert [entry.path for entry in inventory.skills] == [str(snapshot_root / "review" / "SKILL.md")]
    assert inventory.skills[0].supersedes[0].path is None


def test_extension_inventory_keeps_distinct_skills_and_single_user_skills_untouched(tmp_path: Path) -> None:
    snapshot_root = tmp_path / "snapshot"
    user_root = tmp_path / "codex" / "skills"
    review = _codex_skill("review", user_root / "review" / "SKILL.md", "user")
    deploy = _codex_skill("deploy", snapshot_root / "deploy" / "SKILL.md", "repo")

    inventory = _skills_inventory([review, deploy], (snapshot_root,))

    assert [entry.id for entry in inventory.skills] == ["review", "deploy"]
    assert all(entry.supersedes == [] for entry in inventory.skills)
    assert inventory.skills[0].detail == "user"
    assert inventory.skills[1].detail == "Task snapshot"


def test_extension_inventory_renders_hook_and_plugin_paths_as_plain_paths(tmp_path: Path) -> None:
    from openai_codex.generated.v2_all import AbsolutePathBuf

    inventory = ExtensionInventory()
    hook = SimpleNamespace(
        key="format", event_name="PostToolUse", enabled=True, source="user", trust_status="trusted",
        source_path=AbsolutePathBuf(str(tmp_path / "hooks.json")),
    )
    add_extension_response(inventory, "hooks", SimpleNamespace(data=[SimpleNamespace(hooks=[hook])]))
    plugin = SimpleNamespace(id="lint", name="lint", installed=True, enabled=True, interface=None)
    marketplace = SimpleNamespace(name="Team", path=AbsolutePathBuf(str(tmp_path / "marketplace")), plugins=[plugin])
    add_extension_response(inventory, "plugins", SimpleNamespace(marketplaces=[marketplace]))

    assert inventory.hooks[0].path == str(tmp_path / "hooks.json")
    assert inventory.plugins[0].path == str(tmp_path / "marketplace")


def test_code_and_user_skill_roots_use_current_codex_rpc_name(monkeypatch, tmp_path: Path) -> None:
    calls: list[tuple[str, dict[str, object], object]] = []

    class FakeClient:
        def request(self, method: str, params: dict[str, object], *, response_model: object) -> None:
            calls.append((method, params, response_model))

    cowork_skill_root = tmp_path / "skills"
    code_skill_root = tmp_path / "code-skills"
    user_skill_root = tmp_path / "user-codex" / "skills"
    user_skill_root.mkdir(parents=True)
    monkeypatch.setenv("CODEX_HOME", str(user_skill_root.parent))
    monkeypatch.setattr(
        codex_config,
        "get_app_settings",
        lambda: SimpleNamespace(skill=SimpleNamespace(root_dir=str(cowork_skill_root))),
    )
    engine_session = object.__new__(codex_module.CodexEngineSession)
    engine_session._client = FakeClient()

    engine_session._register_skill_roots(codex_skills.extra_skill_roots(None))

    assert code_skill_root.is_dir()
    assert not cowork_skill_root.exists()
    assert calls[0][0] == "skills/extraRoots/set"
    assert calls[0][1] == {"extraRoots": [str(code_skill_root), str(user_skill_root)]}


def test_explicitly_empty_task_skill_snapshot_does_not_reload_global_code_skills(
    monkeypatch,
    tmp_path: Path,
) -> None:
    calls: list[tuple[str, dict[str, object]]] = []

    class FakeClient:
        def request(self, method: str, params: dict[str, object], *, response_model: object) -> None:
            calls.append((method, params))

    cowork_skill_root = tmp_path / "skills"
    code_skill_root = tmp_path / "code-skills"
    user_skill_root = tmp_path / "user-codex" / "skills"
    user_skill_root.mkdir(parents=True)
    monkeypatch.setenv("CODEX_HOME", str(user_skill_root.parent))
    monkeypatch.setattr(
        codex_config,
        "get_app_settings",
        lambda: SimpleNamespace(skill=SimpleNamespace(root_dir=str(cowork_skill_root))),
    )
    engine_session = object.__new__(codex_module.CodexEngineSession)
    engine_session._client = FakeClient()
    engine_session._register_skill_roots(codex_skills.extra_skill_roots(()))

    assert not code_skill_root.exists()
    assert calls == [("skills/extraRoots/set", {"extraRoots": [str(user_skill_root)]})]


def test_legacy_code_skill_root_keeps_personal_skills_and_excludes_factory_copies(monkeypatch, tmp_path: Path) -> None:
    code_root = tmp_path / "code-skills"
    for folder, metadata in [("docs", ""), ("my-review", 'metadata:\n  cowork.builtin: "review-own-pr"\n')]:
        skill = code_root / folder
        skill.mkdir(parents=True)
        (skill / "SKILL.md").write_text(
            f"---\nname: {folder}\ndescription: A personal skill.\n{metadata}---\nMy instructions.",
            encoding="utf-8",
        )
    monkeypatch.setattr(
        codex_config, "get_app_settings",
        lambda: SimpleNamespace(skill=SimpleNamespace(root_dir=str(tmp_path / "skills"))),
    )
    user_root = tmp_path / "codex" / "skills"
    native_marked = user_root / "nested" / "marked" / "SKILL.md"
    native_marked.parent.mkdir(parents=True)
    native_marked.write_bytes((code_root / "my-review" / "SKILL.md").read_bytes())
    (user_root / "nested" / "SKILL.md").write_bytes((code_root / "docs" / "SKILL.md").read_bytes())
    monkeypatch.setenv("CODEX_HOME", str(user_root.parent))
    assert codex_skills.extra_skill_roots(None) == [code_root, user_root]
    assert codex_skills.extra_skill_roots([str(tmp_path / "snapshot")]) == [tmp_path / "snapshot", user_root]
    monkeypatch.setattr(codex_module.codex_config, "user_skills_root", lambda: code_root)
    assert codex_skills.extra_skill_roots(None) == [code_root]

    policy = codex_skills.NativeSkillPolicy(user_root.parent, tmp_path / "task", tmp_path, frozenset())
    found = [code_root / name / "SKILL.md" for name in ("docs", "my-review")] + [native_marked]
    client = Mock()
    client.request.return_value = SimpleNamespace(data=[SimpleNamespace(skills=[
        _codex_skill(path.parent.name, path, "user") for path in found
    ])])
    policy.refresh(client)
    assert policy.hidden == {code_root / "my-review" / "SKILL.md", native_marked}


def test_skill_inventory_omits_a_marked_copy_before_grouping_same_name_skills(tmp_path: Path) -> None:
    root = tmp_path / "snapshot"
    allowed = _codex_skill("review", root / "review" / "SKILL.md", "user")
    personal = tmp_path / "personal" / "review" / "SKILL.md"
    marked = _codex_skill("review", personal, "user")
    marked.enabled = False
    inventory = ExtensionInventory()
    add_extension_response(inventory, "skills", SimpleNamespace(data=[SimpleNamespace(skills=[marked, allowed])]),
                           skill_roots=[root], hidden_skill_paths=frozenset({personal}))
    [entry] = inventory.skills
    assert entry.path == str(root / "review" / "SKILL.md") and not entry.supersedes


def test_personal_skill_discovery_follows_visible_directory_aliases_once(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "user" / "skills"
    shared = tmp_path / "shared"
    marker = '---\nname: copy\ndescription: Private copy.\nmetadata:\n  cowork.builtin: "small-fix"\n---\n'
    for directory in (root, root / ".system", shared):
        directory.mkdir(parents=True)
        (directory / "SKILL.md").write_text(marker, encoding="utf-8")
    try:
        (root / "alias").symlink_to(shared, target_is_directory=True)
        (shared / "cycle").symlink_to(root, target_is_directory=True)
    except OSError:
        pytest.skip("Creating directory aliases requires local symlink support")
    monkeypatch.setenv("CODEX_HOME", str(root.parent))
    assert codex_skills.extra_skill_roots(()) == [root]
    # Native discovery normalizes aliases and omits dot-prefixed descendants.
    paths = [root / "SKILL.md", (root / "alias" / "SKILL.md").resolve()]
    policy = codex_skills.NativeSkillPolicy(root.parent, tmp_path / "task", tmp_path, frozenset())
    client = Mock()
    client.request.return_value = SimpleNamespace(data=[SimpleNamespace(skills=[
        _codex_skill(path.parent.name, path, "user") for path in paths
    ])])
    policy.refresh(client)
    assert policy.hidden == set(paths)


@pytest.mark.parametrize("bundled", [True, False])
def test_a_factory_task_hides_each_other_skill_that_shares_a_bundled_name(tmp_path: Path, bundled: bool) -> None:
    snapshot = tmp_path / "snapshot" / "review-own-pr" / "SKILL.md"
    user_root = tmp_path / "codex" / "skills"
    same_name = user_root / "my-review" / "SKILL.md"
    other = user_root / "my-notes" / "SKILL.md"
    for path, name in ((snapshot, "review-own-pr"), (same_name, "Review-Own-PR"), (other, "my-notes")):
        path.parent.mkdir(parents=True)
        path.write_text(f"---\nname: {name}\ndescription: A skill.\n---\nInstructions.", encoding="utf-8")
    # A Code New task has no bundle, so a skill of a Factory name is the user's to load.
    policy = codex_skills.NativeSkillPolicy(
        user_root.parent, tmp_path / "task", tmp_path, frozenset({snapshot.resolve()}),
        bundled_names=frozenset({"review-own-pr"} if bundled else ()),
    )
    client = Mock()
    client.request.return_value = SimpleNamespace(data=[SimpleNamespace(skills=[
        _codex_skill("review-own-pr", snapshot, "user"), _codex_skill("Review-Own-PR", same_name, "user"),
        _codex_skill("my-notes", other, "user"),
    ])])
    policy.refresh(client)
    assert policy.hidden == ({same_name} if bundled else set())


def test_a_skill_nested_in_a_bundled_skills_folder_is_hidden(tmp_path: Path) -> None:
    """A winner's folder travels whole, and Codex discovers a SKILL.md nested in it, which is no skill of the
    bundle's, so a Factory task lists only the winner. A Code New task bundles nothing, so it hides nothing."""
    snapshot = tmp_path / "snapshot" / "review-own-pr"
    nested = snapshot / "examples" / "lint-only" / "SKILL.md"
    team = snapshot / "replaced" / "team" / "examples" / "other" / "SKILL.md"
    user = tmp_path / "codex" / "skills" / "my-notes" / "SKILL.md"
    found = [("review-own-pr", snapshot / "SKILL.md"), ("lint-only", nested), ("other", team), ("my-notes", user)]
    for name, path in found:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"---\nname: {name}\ndescription: A skill.\n---\nInstructions.", encoding="utf-8")
    client = Mock()
    client.request.return_value = SimpleNamespace(data=[SimpleNamespace(skills=[
        _codex_skill(name, path, "user") for name, path in found
    ])])
    for allowed, hidden in ((frozenset({(snapshot / "SKILL.md").resolve()}), {nested, team}), (frozenset(), set())):
        policy = codex_skills.NativeSkillPolicy(
            tmp_path / "codex", tmp_path / f"task-{len(allowed)}", tmp_path, allowed,
            bundled_names=frozenset({"review-own-pr"} if allowed else ()),
        )
        policy.refresh(client)
        assert policy.hidden == hidden


def test_a_verbatim_path_codex_reports_for_the_bundled_skill_stays_visible(tmp_path: Path) -> None:
    """Rust's canonicalize gives a Windows path the ``\\\\?\\`` prefix, which Python's own resolve leaves off, so the
    bundled copy would fall out of allowed and its own name would hide it."""
    document = tmp_path / "snapshot" / "review-own-pr" / "SKILL.md"
    document.parent.mkdir(parents=True)
    document.write_text("---\nname: review-own-pr\ndescription: A skill.\n---\nInstructions.", encoding="utf-8")
    (tmp_path / "codex").mkdir()
    policy = codex_skills.NativeSkillPolicy(
        tmp_path / "codex", tmp_path / "task", tmp_path, frozenset({Path("\\\\?\\" + str(document.resolve()))}),
        bundled_names=frozenset({"review-own-pr"}),
    )
    assert not policy._hidden(path=Path("\\\\?\\" + str(document)), name="review-own-pr")
    assert not policy._hidden(path=document, name="review-own-pr")
    assert codex_skills.without_verbatim_prefix(path="\\\\?\\C:\\Users\\x") == "C:\\Users\\x"
    assert codex_skills.without_verbatim_prefix(path="\\\\?\\UNC\\server\\share\\x") == "\\\\server\\share\\x"
    assert codex_skills.without_verbatim_prefix(path="\\\\server\\share\\x") == "\\\\server\\share\\x"


def test_nested_codex_error_maps_to_safe_text() -> None:
    event = codex_events.map_codex_notification(
        "error",
        _Payload({"error": {"message": "Authorization: Bearer secret-value"}}),
    )
    assert event is not None
    assert event.text == "Authorization: Bearer [redacted]"


def test_event_redaction_covers_exact_secret_and_sensitive_fields() -> None:
    event = codex_events.map_codex_notification(
        "item/completed",
        _Payload({"item": {"id": "1", "type": "commandExecution", "command": "echo exact-key", "apiKey": "other"}}),
    )
    assert event is not None
    redacted = codex_events.redact_event(event, ("exact-key",))
    assert "exact-key" not in redacted.title
    assert redacted.data["apiKey"] == "[redacted]"


def test_turn_completion_preserves_terminal_status() -> None:
    event = codex_events.map_codex_notification(
        "turn/completed",
        _Payload({"turn": {"id": "turn-1", "status": "interrupted"}}),
    )
    assert event is not None
    assert event.data == {"status": "interrupted"}
    assert event.turn_id == "turn-1"


def test_plain_dict_notification_payload_is_supported() -> None:
    event = codex_events.map_codex_notification("item/agentMessage/delta", {"delta": "hello"})
    assert event is not None
    assert event.text == "hello"


def _auto_review(status: str, action: dict, rationale: str | None = None) -> dict:
    review = {"status": status, "riskLevel": "high"}
    if rationale:
        review["rationale"] = rationale
    return {"reviewId": "review-1", "turnId": "turn-1", "targetItemId": "item-1", "action": action, "review": review}


def test_a_reviewer_approval_is_recorded_like_one_the_person_granted() -> None:
    event = codex_events.map_codex_notification(
        "item/autoApprovalReview/completed",
        _auto_review("approved", {"type": "command", "command": "npm install", "cwd": "/w", "source": "shell"}, "Routine install."),
    )

    assert event.type == EventType.approval
    assert event.phase == "completed"
    assert event.text == "npm install"
    assert event.turn_id == "turn-1"
    assert event.data["decision"] == "approve_once"
    assert event.data["reviewer"] == "auto_review"
    assert event.data["approvalId"] == "review-1"
    assert event.data["rationale"] == "Routine install."


@pytest.mark.parametrize(("status", "title"), [
    ("denied", "The reviewer blocked this: Network access to evil.example:443"),
    ("timedOut", "The review timed out, so this was blocked: Network access to evil.example:443"),
    ("aborted", "The review was cancelled, so this was blocked: Network access to evil.example:443"),
])
def test_a_blocked_review_is_a_visible_notice_with_the_reviewers_reason(status: str, title: str) -> None:
    action = {"type": "networkAccess", "host": "evil.example", "port": 443, "protocol": "https", "target": "evil.example:443"}
    event = codex_events.map_codex_notification(
        "item/autoApprovalReview/completed", _auto_review(status, action, "Sends the repository to an unknown host."),
    )

    assert event.type == EventType.command_result
    assert event.phase == "failed"
    assert event.title == title
    assert event.text == "Sends the repository to an unknown host."
    assert event.data["status"] == status
    assert event.data["riskLevel"] == "high"


def test_a_blocked_review_without_a_reason_still_says_what_happens_next() -> None:
    event = codex_events.map_codex_notification(
        "item/autoApprovalReview/completed",
        _auto_review("denied", {"type": "applyPatch", "cwd": "/w", "files": ["/etc/hosts"]}),
    )

    assert event.title == "The reviewer blocked this: Edit /etc/hosts"
    assert event.text == "The agent was told to find a safer way or stop."


def test_a_review_still_in_progress_adds_nothing_to_the_timeline() -> None:
    action = {"type": "command", "command": "ls", "cwd": "/w", "source": "shell"}

    assert codex_events.map_codex_notification("item/autoApprovalReview/started", _auto_review("inProgress", action)) is None
    assert codex_events.map_codex_notification("item/autoApprovalReview/completed", _auto_review("inProgress", action)) is None


def test_a_reviewed_action_is_redacted_like_any_other_event_text() -> None:
    event = codex_events.map_codex_notification(
        "item/autoApprovalReview/completed",
        _auto_review("denied", {"type": "command", "command": "curl -H 'Authorization: Bearer sk-abcdefghijklmnopqrstuvwxyz123456' x", "cwd": "/w", "source": "shell"}),
    )

    assert "sk-abcdefghijklmnopqrstuvwxyz123456" not in event.title


def test_status_text_names_permission_modes_as_the_picker_does() -> None:
    assert PERMISSION_LABELS == {
        PermissionMode.read_only: "Read only",
        PermissionMode.supervised: "Ask for approval",
        PermissionMode.workspace: "Approve for me",
        PermissionMode.full_access: "Full access",
    }


def test_collaboration_items_map_to_visible_child_work() -> None:
    event = codex_events.map_codex_notification(
        "item/started",
        {"item": {"id": "worker-1", "type": "collabAgentToolCall", "prompt": "Audit the API boundary"}},
    )

    assert event is not None
    assert event.type == EventType.child_work
    assert event.title == "Audit the API boundary"
    assert event.item_id == "worker-1"


def test_nested_payload_sanitizer_has_a_global_budget() -> None:
    payload: object = "leaf"
    for _ in range(8):
        payload = [payload] * 100

    bounded = sanitize(payload)

    assert len(json.dumps(bounded)) < 300_000


def test_cancel_arms_watchdog_before_interrupt_rpc(monkeypatch) -> None:
    order: list[str] = []

    class FakeThread:
        def __init__(self, **_kwargs) -> None:
            pass

        def start(self) -> None:
            order.append("watchdog")

    class FakeClient:
        def turn_interrupt(self, _session_id: str, _turn_id: str) -> None:
            order.append("interrupt")

    engine_session = object.__new__(codex_module.CodexEngineSession)
    engine_session._client = FakeClient()
    engine_session._session_id = "session-1"
    engine_session._cancel_watchdogs = {}
    engine_session._last_finished_turn = None
    engine_session._cancel_lock = codex_module.threading.Lock()
    engine_session._goal_states = {}
    monkeypatch.setattr(codex_module.threading, "Thread", FakeThread)

    engine_session.cancel("turn-1")
    watchdog = engine_session._cancel_watchdogs["turn-1"]
    engine_session.cancel("turn-1")

    assert order == ["watchdog", "interrupt", "interrupt"]
    assert engine_session._cancel_watchdogs["turn-1"] is watchdog
    engine_session._finish_cancel_watchdog("turn-1")
    engine_session.cancel("turn-1")
    assert engine_session._cancel_watchdogs == {}
    assert order == ["watchdog", "interrupt", "interrupt"]


def _cancellable_session(client) -> codex_module.CodexEngineSession:
    engine_session = object.__new__(codex_module.CodexEngineSession)
    engine_session._client = client
    engine_session._session_id = "session-1"
    engine_session._resources = contextlib.ExitStack()
    engine_session._cancel_watchdogs = {}
    engine_session._last_finished_turn = None
    engine_session._cancel_lock = codex_module.threading.Lock()
    engine_session._goal_states = {}
    engine_session._compaction_states = {}
    engine_session._file_baselines = {}
    engine_session._closed = codex_module.threading.Event()
    engine_session._close_lock = threading.Lock()
    engine_session._on_closed = None
    engine_session._secrets = ()
    engine_session._terminal_handlers = {"terminal-1": lambda *_args: None}
    engine_session._terminal_lock = codex_module.threading.Lock()
    return engine_session


def test_slow_cooperative_cancel_keeps_terminals_and_session_alive(monkeypatch) -> None:
    calls: list[str] = []

    class FakeClient:
        _proc = SimpleNamespace(pid=4321)

        def turn_interrupt(self, _session_id: str, _turn_id: str) -> None:
            calls.append("interrupt")

        def next_turn_notification(self, _turn_id: str):
            return SimpleNamespace(
                method="turn/completed",
                payload={"turn": {"id": "turn-1", "status": "interrupted"}},
            )

        def unregister_turn_notifications(self, _turn_id: str) -> None:
            return None

        def close(self) -> None:
            calls.append("close")

    class CapturedThread:
        def __init__(self, *, target, args, **_kwargs) -> None:
            self.run = lambda: target(*args)

        def start(self) -> None:
            watchdogs.append(self)

    watchdogs: list[CapturedThread] = []
    engine_session = _cancellable_session(FakeClient())
    monkeypatch.setattr(codex_module.threading, "Thread", CapturedThread)
    monkeypatch.setattr(codex_module, "_CANCEL_WATCHDOG_TIMEOUT_SECONDS", 0.0)
    monkeypatch.setattr(codex_module, "terminate_descendants", lambda pid: calls.append(f"terminate:{pid}"))

    engine_session.cancel("turn-1")
    events = list(engine_session.events("turn-1"))
    watchdogs[0].run()

    assert calls == ["interrupt"]
    assert events[-1].data == {"status": "interrupted"}
    assert not engine_session.is_closed
    assert set(engine_session._terminal_handlers) == {"terminal-1"}
    assert engine_session._cancel_watchdogs == {}


def test_idle_sdk_disconnect_closes_resources_then_notifies_runtime_owner() -> None:
    closed = []

    class DisconnectedClient:
        _proc = None

        def next_notification(self):
            raise EOFError("app-server closed stdout")

        def close(self):
            closed.append("client")

    runtime = _cancellable_session(DisconnectedClient())
    runtime._resources.callback(closed.append, "catalog")
    runtime._on_closed = closed.append
    runtime._route_global_notifications()
    runtime.close()

    assert runtime.is_closed
    assert closed == ["client", "catalog", runtime]


def test_unacknowledged_interrupt_terminates_turn_processes_before_closing(monkeypatch) -> None:
    calls: list[str] = []

    class FakeClient:
        _proc = SimpleNamespace(pid=4321)

        def close(self) -> None:
            calls.append("close")

    engine_session = _cancellable_session(FakeClient())
    monkeypatch.setattr(codex_module, "_CANCEL_WATCHDOG_TIMEOUT_SECONDS", 0.0)
    monkeypatch.setattr(codex_module, "terminate_descendants", lambda pid: calls.append(f"terminate:{pid}"))

    engine_session._cancel_watchdog(codex_module._CancelWatch())

    assert calls[0] == "terminate:4321"
    assert calls[-1] == "close"
    assert engine_session.is_closed


def test_acknowledged_interrupt_that_never_winds_down_closes_and_reconciles_the_runtime(monkeypatch) -> None:
    calls: list[str] = []

    class FakeClient:
        _proc = SimpleNamespace(pid=4321)

        def close(self) -> None:
            calls.append("close")

    engine_session = _cancellable_session(FakeClient())
    monkeypatch.setattr(codex_module, "_CANCEL_WIND_DOWN_TIMEOUT_SECONDS", 0.0)
    monkeypatch.setattr(codex_module, "terminate_descendants", lambda pid: calls.append(f"terminate:{pid}"))
    watch = codex_module._CancelWatch()
    watch.acknowledged.set()

    engine_session._cancel_watchdog(watch)

    assert calls == ["terminate:4321", "close"]
    assert engine_session.is_closed
    assert set(engine_session._terminal_handlers) == {"terminal-1"}


def test_close_fails_loudly_when_the_sdk_process_handle_is_renamed(monkeypatch) -> None:
    class RenamedClient:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    client = RenamedClient()
    engine_session = _cancellable_session(client)
    monkeypatch.setattr(codex_module, "terminate_descendants", lambda pid: pytest.fail("teardown ran without a pid"))

    with pytest.raises(AttributeError, match="_proc"):
        engine_session.close()

    assert client.closed


def test_resume_goal_registers_routing_before_reactivating_the_goal(monkeypatch) -> None:
    order: list[str] = []

    class FakeState:
        def activate_turn_routing(self) -> None:
            order.append("route")

        def wait_for_start(self, timeout: float) -> str:
            assert timeout == 30.0
            order.append("wait")
            return "goal-turn-2"

    state = FakeState()

    class FakeClient:
        def reserve_goal_operation(self, thread_id: str):
            assert thread_id == "session-1"
            order.append("reserve")
            return state

        def thread_goal_set(self, thread_id: str, *, status) -> None:
            assert thread_id == "session-1"
            assert status.value == "active"
            order.append("activate")

    engine_session = object.__new__(codex_module.CodexEngineSession)
    engine_session._client = FakeClient()
    engine_session._session_id = "session-1"
    engine_session._goal_states = {}
    engine_session._skill_policy = Mock()
    monkeypatch.setattr(engine_session, "goal_status", lambda: {"objective": "Ship", "status": "paused"})

    assert engine_session.resume_goal() == "goal-turn-2"
    assert order == ["reserve", "route", "activate", "wait"]
    assert engine_session._goal_states["goal-turn-2"] is state


def _codex_notification(method: str, params: dict):
    """A notification typed as the SDK's reader types it."""
    from openai_codex.generated.notification_registry import NOTIFICATION_MODELS
    from openai_codex.models import Notification

    return Notification(method=method, payload=NOTIFICATION_MODELS[method].model_validate(params))


def _compaction_turn(turn_id: str) -> list:
    """What Codex sends for a /compact: its own turn, holding one contextCompaction item."""
    item = {"id": "compaction-item", "type": "contextCompaction"}
    return [
        _codex_notification("turn/started", {"threadId": "session-1", "turn": {"id": turn_id, "items": [], "status": "inProgress"}}),
        _codex_notification("item/started", {"threadId": "session-1", "turnId": turn_id, "item": item, "startedAtMs": 1}),
        _codex_notification("item/completed", {"threadId": "session-1", "turnId": turn_id, "item": item, "completedAtMs": 2}),
        _codex_notification("turn/completed", {"threadId": "session-1", "turn": {"id": turn_id, "items": [], "status": "completed"}}),
    ]


class _RoutedCompactionClient:
    """The SDK's own router, fed the way its reader thread feeds it.

    Codex starts the compaction's turn while thread/compact/start is still in
    flight, so the turn's first events reach the router before the answer.
    """

    def __init__(self, *, sent_before_answer: list) -> None:
        from openai_codex._message_router import MessageRouter

        self.router = MessageRouter()
        self.sent_before_answer = sent_before_answer
        self.compactions: list[str] = []

    def register_goal_operation(self, thread_id: str):
        return self.router.register_goal(thread_id)

    def unregister_goal_operation(self, state) -> None:
        self.router.unregister_goal(state)

    def next_goal_notification(self, state):
        return state.next_notification()

    def thread_compact(self, thread_id: str) -> None:
        self.compactions.append(thread_id)
        for notification in self.sent_before_answer:
            self.router.route_notification(notification)


def test_a_compaction_streams_the_turn_codex_starts_for_it() -> None:
    sent = _compaction_turn("compact-turn")
    client = _RoutedCompactionClient(sent_before_answer=sent[:2])
    engine_session = _cancellable_session(client)

    turn_id = engine_session.start_compaction()
    for notification in sent[2:]:
        client.router.route_notification(notification)
    events = list(engine_session.events(turn_id))

    assert turn_id == "compact-turn"
    assert client.compactions == ["session-1"]
    assert [(event.title, event.phase, event.turn_id) for event in events] == [
        ("Agent started", "started", "compact-turn"),
        ("Context compaction", "started", "compact-turn"),
        ("Context compaction", "completed", "compact-turn"),
        ("Task completed", "completed", "compact-turn"),
    ]
    assert events[0].data == {"command": "compact"}
    assert [event.data.get("trigger") for event in events[1:3]] == ["manual", "manual"]
    assert events[-1].data == {"status": "completed"}
    # The thread route is released, so Codex accepts the next prompt's turn/start.
    assert not client.router.has_goal("session-1")
    assert engine_session._compaction_states == {}


@pytest.mark.parametrize(("decision", "allowed"), [("accept", True), ("decline", False)])
def test_a_compaction_asks_again_about_a_site_the_last_turn_answered(decision, allowed) -> None:
    from cowork.coding.site_gateway import SiteGateway

    asked: list[str] = []

    def answer(_method, params):
        asked.append(params["site"])
        return {"decision": decision}

    engine_session = _cancellable_session(_RoutedCompactionClient(sent_before_answer=_compaction_turn("compact-turn")))
    engine_session._gateway = gateway = SiteGateway(answer)
    try:
        gateway.start_turn()
        assert [gateway.allows("example.net", 443) for _ in range(2)] == [allowed] * 2
        assert asked == ["example.net"]
        engine_session.start_compaction()
        assert gateway.allows("example.net", 443) is allowed
        assert asked == ["example.net", "example.net"]
    finally:
        gateway.close()


def test_the_sdk_drops_a_turn_nobody_registered_once_it_completes() -> None:
    """Why start_compaction registers the thread route before it sends the request."""
    from openai_codex._message_router import MessageRouter

    router = MessageRouter()
    for notification in _compaction_turn("compact-turn"):
        router.route_notification(notification)
    router.register_turn("compact-turn")

    # The consumer registered after the turn finished has no event left to read.
    subscription = router._turn_notifications["compact-turn"]
    assert subscription._cursor == subscription._state.next_event


def test_a_compaction_codex_never_starts_releases_the_thread_route(monkeypatch) -> None:
    monkeypatch.setattr(codex_module, "_COMPACTION_START_TIMEOUT_SECONDS", 0.01)
    client = _RoutedCompactionClient(sent_before_answer=[])
    engine_session = _cancellable_session(client)

    with pytest.raises(RuntimeError, match="Timed out waiting for Codex to start compacting"):
        engine_session.start_compaction()

    assert not client.router.has_goal("session-1")
    assert engine_session._compaction_states == {}


def test_goal_steer_retries_with_the_server_reported_active_turn() -> None:
    from openai_codex.errors import InvalidRequestError

    class FakeState:
        def __init__(self) -> None:
            self.turn_id = "stale-turn"

        def current_turn(self) -> str:
            return self.turn_id

        def resolve_active_turn(self, expected: str, active: str) -> None:
            assert expected == "stale-turn"
            self.turn_id = active

    class FakeClient:
        def __init__(self) -> None:
            self.turn_ids: list[str] = []

        def turn_steer(self, _thread_id: str, turn_id: str, _items) -> None:
            self.turn_ids.append(turn_id)
            if turn_id == "stale-turn":
                raise InvalidRequestError(
                    -32600,
                    "expected active turn id `active-turn` but found `stale-turn`",
                )

    state = FakeState()
    client = FakeClient()
    engine_session = object.__new__(codex_module.CodexEngineSession)
    engine_session._client = client
    engine_session._session_id = "session-1"
    engine_session._goal_states = {"logical-goal-turn": state}

    engine_session.steer("logical-goal-turn", "Finish validation")

    assert client.turn_ids == ["stale-turn", "active-turn"]
    assert state.turn_id == "active-turn"


def test_goal_updates_use_native_thread_lifecycle(monkeypatch) -> None:
    calls: list[tuple] = []

    class FakeClient:
        def pause_goal(self, thread_id: str) -> None:
            calls.append(("pause", thread_id))

        def thread_goal_set(self, thread_id: str, *, objective: str) -> None:
            calls.append(("edit", thread_id, objective))

        def thread_goal_clear(self, thread_id: str) -> None:
            calls.append(("clear", thread_id))

    engine_session = object.__new__(codex_module.CodexEngineSession)
    engine_session._client = FakeClient()
    engine_session._session_id = "session-1"
    statuses = iter([
        {"objective": "Ship", "status": "active"},
        {"objective": "Ship", "status": "paused"},
        {"objective": "Ship", "status": "paused"},
        {"objective": "Ship safely", "status": "paused"},
    ])
    monkeypatch.setattr(engine_session, "goal_status", lambda: next(statuses))

    assert engine_session.update_goal("pause")["status"] == "paused"
    assert engine_session.update_goal("edit", "Ship safely")["objective"] == "Ship safely"
    assert engine_session.update_goal("clear") is None
    assert calls == [
        ("pause", "session-1"),
        ("edit", "session-1", "Ship safely"),
        ("clear", "session-1"),
    ]


def test_terminal_write_waits_for_codex_process_registration(monkeypatch) -> None:
    from openai_codex.errors import InvalidRequestError

    class FakeClient:
        def __init__(self) -> None:
            self.calls = 0

        def request(self, method: str, params: dict[str, object], *, response_model: object) -> object:
            assert method == "command/exec/write"
            assert params == {"processId": "process-1", "deltaBase64": "aGkK"}
            self.calls += 1
            if self.calls == 1:
                raise InvalidRequestError(-32600, "no active command/exec for process id process-1")
            return response_model.model_validate({})

    engine_session = object.__new__(codex_module.CodexEngineSession)
    engine_session._client = FakeClient()
    engine_session._closed = codex_module.threading.Event()
    monkeypatch.setattr(codex_module.time, "monotonic", lambda: 0.0)
    monkeypatch.setattr(codex_module, "_TERMINAL_WRITE_RETRY_SECONDS", 0.0)

    engine_session.write_terminal("process-1", "aGkK")

    assert engine_session._client.calls == 2


def test_terminal_write_does_not_retry_unrelated_rpc_failures(monkeypatch) -> None:
    from openai_codex.errors import InvalidRequestError

    class FakeClient:
        def __init__(self) -> None:
            self.calls = 0

        def request(self, *_args, **_kwargs) -> None:
            self.calls += 1
            raise InvalidRequestError(-32600, "terminal input was rejected")

    engine_session = object.__new__(codex_module.CodexEngineSession)
    engine_session._client = FakeClient()
    engine_session._closed = codex_module.threading.Event()
    monkeypatch.setattr(codex_module, "_TERMINAL_WRITE_RETRY_SECONDS", 0.0)

    with pytest.raises(InvalidRequestError, match="terminal input was rejected"):
        engine_session.write_terminal("process-1", "aGkK")

    assert engine_session._client.calls == 1


def test_user_terminal_is_not_restricted_by_agent_permissions() -> None:
    calls: list[tuple[str, dict[str, object]]] = []

    class FakeClient:
        def request(self, method: str, params: dict[str, object], *, response_model: object) -> object:
            calls.append((method, params))
            return SimpleNamespace(exit_code=0, stdout="", stderr="")

    engine_session = object.__new__(codex_module.CodexEngineSession)
    engine_session._client = FakeClient()
    engine_session._closed = codex_module.threading.Event()
    engine_session._terminal_workspace = Path("/tmp/preview")
    engine_session._config_path = Path("/tmp/codex-home/config.toml")
    engine_session._sandbox_policy = {"type": "readOnly", "networkAccess": False}
    engine_session._terminal_handlers = {"process-1": lambda *_args: None}
    engine_session._terminal_lock = codex_module.threading.Lock()
    engine_session._persistent_commands = set()
    engine_session._secrets = ()
    exits: list[tuple[int | None, str | None]] = []

    engine_session._run_terminal(
        "process-1",
        100,
        30,
        codex_module.TerminalShellPreference.bash,
        lambda code, error: exits.append((code, error)),
    )

    assert calls[0][0] == "command/exec"
    assert calls[0][1]["sandboxPolicy"] == {"type": "dangerFullAccess"}
    assert exits == [(0, None)]


class _Payload:
    def __init__(self, data: dict) -> None:
        self.data = data

    def model_dump(self, **_kwargs):
        return self.data


def test_steer_past_the_deadline_is_followed_not_rejected(monkeypatch) -> None:
    release = threading.Event()

    class HangingClient:
        def turn_steer(self, _thread_id: str, _turn_id: str, _items) -> None:
            release.wait(timeout=5)

    monkeypatch.setattr(codex_module, "_STEER_TIMEOUT_SECONDS", 0.05)
    engine_session = object.__new__(codex_module.CodexEngineSession)
    engine_session._client = HangingClient()
    engine_session._session_id = "session-1"
    engine_session._goal_states = {}

    started = time.monotonic()
    outcome = engine_session.steer("turn-1", "Change direction")
    assert time.monotonic() - started < 2
    # The request is still in flight: the caller gets something to follow, not
    # a rejection, and a second steer for the same turn is refused meanwhile.
    assert outcome is not None and outcome.settled is None
    with pytest.raises(RuntimeError, match="still being delivered"):
        engine_session.steer("turn-1", "Change direction again")

    settled: list[tuple[bool, str]] = []
    outcome.on_settled(lambda ok, detail: settled.append((ok, detail)))
    release.set()
    deadline = time.monotonic() + 2
    while not settled and time.monotonic() < deadline:
        time.sleep(0.01)
    assert settled == [(True, "")]
    # Once settled, the turn accepts new instructions again.
    assert engine_session.steer("turn-1", "Next instruction") is None


def test_steer_relays_the_codex_error_when_it_answers_in_time() -> None:
    class RejectingClient:
        def turn_steer(self, _thread_id: str, _turn_id: str, _items) -> None:
            raise RuntimeError("turn is not active")

    engine_session = object.__new__(codex_module.CodexEngineSession)
    engine_session._client = RejectingClient()
    engine_session._session_id = "session-1"
    engine_session._goal_states = {}

    with pytest.raises(RuntimeError, match="turn is not active"):
        engine_session.steer("turn-1", "Change direction")


def test_a_finished_turn_reaps_its_command_trees_but_keeps_codex_helpers(monkeypatch) -> None:
    """WIN-QA-007: the app-server stays open between turns, so the turn's own
    processes must be ended when it completes, without touching the MCP servers
    and code-mode host Codex keeps for the next turn."""
    import threading
    from types import SimpleNamespace

    from cowork.coding.engines import codex as codex_module
    from cowork.coding.engines.codex import CodexEngineSession

    class FakeClient:
        _proc = SimpleNamespace(pid=4242)

        def __init__(self) -> None:
            self.notifications = iter([
                SimpleNamespace(method="item/agentMessage/delta", payload={"delta": "hi"}),
                SimpleNamespace(method="turn/completed", payload={"turn": {"id": "turn-1", "status": "completed"}}),
            ])
            self.unregistered: list[str] = []

        def next_turn_notification(self, turn_id: str):
            return next(self.notifications)

        def unregister_turn_notifications(self, turn_id: str) -> None:
            self.unregistered.append(turn_id)

    session = object.__new__(CodexEngineSession)
    session._client = FakeClient()
    session._secrets = ()
    session._closed = threading.Event()
    session._cancel_watchdogs = {}
    session._cancel_lock = threading.Lock()
    session._goal_states = {}
    session._compaction_states = {}
    session._file_baselines = {}
    session._mcp_servers = (("node", ("mcp.js",)),)
    session._persistent_commands = {("/bin/bash", "--login")}

    reaped: list[tuple[int | None, object]] = []
    monkeypatch.setattr(codex_module, "terminate_command_trees", lambda pid, *, protected: reaped.append((pid, protected)) or 3)

    list(session.events("turn-1"))

    assert session._client.unregistered == ["turn-1"]
    assert [pid for pid, _ in reaped] == [4242]
    protected = reaped[0][1]

    def proc(name, cmdline, environ=None):
        return SimpleNamespace(name=lambda: name, cmdline=lambda: cmdline, environ=lambda: environ or {})

    assert protected(proc("codex-code-mode-host.exe", ["codex-code-mode-host.exe"]))
    assert protected(proc("python", ["python", "-m", "cowork.coding.integration_mcp", "/root", "task"]))
    assert protected(proc("node", ["/usr/bin/node", "mcp.js"]))
    # A terminal tab or Run action: the sidecar marks its environment, and on
    # macOS, where a PTY shell's environment is unreadable, its argv is known.
    assert protected(proc("zsh", ["/bin/zsh", "-il"], {"COWORK_CODE_TERMINAL": "terminal-1", "TERM": "xterm-256color"}))
    assert protected(proc("bash", ["/bin/bash", "--login"], {}))
    assert not protected(proc("bash", ["/bin/bash", "-lc", "npm test"], {}))
    assert not protected(proc("node", ["node", "server.js"]))
    assert not protected(proc("cmd.exe", ["cmd.exe", "/c", "npm test"]))
    assert not protected(proc("zsh", ["/bin/zsh", "-lc", "npm run dev"], {"TERM": "xterm-256color"}))

    class Opaque:
        def name(self):
            raise PermissionError("no access")

        def cmdline(self):
            return []

        def environ(self):
            return {}

    assert protected(Opaque())

    # Once the session is closed, close() has already torn everything down.
    session._closed.set()
    list(FakeClient().notifications)  # unused; keeps the fake independent
    session._client = FakeClient()
    list(session.events("turn-2"))
    assert len(reaped) == 1


def test_terminal_tabs_are_marked_so_a_finished_turn_leaves_them_running(tmp_path: Path) -> None:
    import threading
    from types import SimpleNamespace

    from cowork.coding.contracts import TerminalShellPreference
    from cowork.coding.engines.codex import CodexEngineSession
    from cowork.coding.processes import TERMINAL_ENV_MARKER

    requests: list[tuple[str, dict]] = []

    class FakeClient:
        def request(self, method, params, response_model=None):
            requests.append((method, params))
            return SimpleNamespace(exit_code=0, stdout="", stderr="")

    session = object.__new__(CodexEngineSession)
    session._client = FakeClient()
    session._terminal_workspace = tmp_path
    session._config_path = tmp_path / "codex-home" / "config.toml"
    session._terminal_handlers = {}
    session._terminal_lock = threading.Lock()
    session._secrets = ()
    session._closed = threading.Event()
    session._persistent_commands = set()
    exits: list[tuple[int | None, str | None]] = []

    session._run_terminal("terminal-7", 120, 40, TerminalShellPreference.bash, lambda code, error: exits.append((code, error)))

    (method, params), = requests
    assert method == "command/exec"
    assert params["processId"] == "terminal-7"
    assert params["env"][TERMINAL_ENV_MARKER] == "terminal-7"
    assert params["env"]["CODEX_HOME"] == str(tmp_path / "codex-home")
    assert tuple(params["command"]) in session._persistent_commands
    assert exits == [(0, None)]


def test_windows_setup_persists_to_the_operator_home(monkeypatch, tmp_path: Path) -> None:
    from openai_codex.client import CodexConfig

    native = Mock()
    native.request.return_value = SimpleNamespace(started=True)
    make_client = Mock(return_value=native)
    monkeypatch.setattr("openai_codex.client.CodexClient", make_client)
    monkeypatch.setattr(codex_module, "os", SimpleNamespace(name="nt"))
    session = object.__new__(codex_module.CodexEngineSession)
    session._client = Mock(config=CodexConfig(env={"CODEX_HOME": str(tmp_path / "task-profile")}))
    session._config_path = tmp_path / "durable" / "config.toml"
    session._windows_setup_client = None
    session._closed = threading.Event()
    session._close_lock = threading.Lock()
    session._workspace = tmp_path
    session.platform_status = Mock(return_value=SimpleNamespace())
    with contextlib.ExitStack() as session._resources:
        assert session.setup_windows_sandbox().setup_started
        assert session.setup_windows_sandbox().setup_started
        native.initialize.assert_called_once()
        assert make_client.call_args.kwargs["config"].env["CODEX_HOME"] == str(tmp_path / "durable")
        assert native.request.call_args.args == ("windowsSandbox/setupStart", {"mode": "elevated", "cwd": str(tmp_path)})
    native.close.assert_called_once()

def test_live_skill_controls_recover_failed_reload_and_missing_operator_config(tmp_path):
    home = tmp_path / "codex"
    home.mkdir()
    source = home / "config.toml"
    source.write_text('[[skills.config]]\nname = "ordinary"\nenabled = false\n', encoding="utf-8")
    profile = tmp_path / "task"
    policy = codex_skills.NativeSkillPolicy(home, profile, tmp_path, frozenset())
    client = Mock()
    result = SimpleNamespace(data=[])
    client.request.return_value = result
    for invalid in ("incomplete = ", "skills = []", "[[skills.config]]\nenabled = 42"):
        source.write_text(invalid, encoding="utf-8")
        policy.refresh(client)
    assert all(call.args[0] == "skills/list" for call in client.request.call_args_list)
    source.unlink()
    client.request.side_effect = [result, OSError("temporary write error")]
    with pytest.raises(OSError, match="temporary write error"):
        policy.refresh(client)
    client.request.side_effect = None
    policy.refresh(client)
    assert client.request.call_args_list[-2].args == (
        "config/batchWrite", {"edits": [{"keyPath": "skills.config", "value": [], "mergeStrategy": "replace"}],
                              "reloadUserConfig": True},
    )
    assert not source.exists()


def test_windows_profile_relinks_replaced_operator_files_and_removes_uninstalled_ones(tmp_path, monkeypatch):
    import sys

    if sys.platform != "win32":
        # Exercise Windows' hardlink behavior on POSIX too. Directory junctions
        # stand in for the corresponding directory symlinks here.
        monkeypatch.setitem(sys.modules, "_winapi", SimpleNamespace(
            CreateJunction=lambda source, dest: Path(dest).symlink_to(source, target_is_directory=True),
        ))
    monkeypatch.setattr(codex_skills, "sys", SimpleNamespace(platform="win32"))
    home = tmp_path / "codex"
    home.mkdir()
    profile = tmp_path / "task"
    guide = home / "AGENTS.md"
    guide.write_text("first", encoding="utf-8")
    codex_skills.NativeSkillPolicy(home, profile, tmp_path, frozenset())
    assert (profile / guide.name).samefile(guide)
    replacement = home / "replacement"
    replacement.write_text("second", encoding="utf-8")
    replacement.replace(guide)
    codex_skills.NativeSkillPolicy(home, profile, tmp_path, frozenset())
    assert (profile / guide.name).samefile(guide)
    guide.unlink()
    codex_skills.NativeSkillPolicy(home, profile, tmp_path, frozenset())
    assert not (profile / guide.name).exists()
