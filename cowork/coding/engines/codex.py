from __future__ import annotations

import base64
import contextlib
import importlib.util
import logging
import os
import re
import sys
import threading
import time
import tomllib
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import httpx
import psutil

from cowork.coding import windows_setup
from cowork.coding.contracts import (
    CodingEvent,
    EngineCapabilities,
    EngineCommand,
    EventType,
    ExtensionInventory,
    PermissionMode,
    RuntimePlatformStatus,
    TerminalShellPreference,
)
from cowork.coding.control_errors import ModelDiscoveryAuthenticationError, ModelDiscoveryUnavailableError
from cowork.coding.engines import codex_config, codex_events, codex_skills, turn_files
from cowork.coding.engines.base import (
    ApprovalHandler,
    EngineCredentials,
    EngineInputReference,
    EngineMcpServer,
    EngineSession,
    EngineSessionConfig,
    SteerOutcome,
    TerminalExitHandler,
    TerminalOutputHandler,
)
from cowork.coding.engines.codex_extensions import add_extension_response
from cowork.coding.engines.codex_history import developer_texts, text_to_send
from cowork.coding.engines.codex_models import model_catalog
from cowork.coding.site_gateway import SiteGateway, terminal_environment
from cowork.coding.processes import (
    TERMINAL_ENV_MARKER,
    executable_name,
    runs_command,
    terminate_command_trees,
    terminate_descendants,
)
from cowork.coding.redaction import redact_text, sanitize
from cowork.coding.service_questions import LocalEngineRequests
from cowork.common.paths import create_exclusively
from cowork.common.private_project import new_file_mode
from cowork.common.settings import runtime_credential
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.contract import COWORK_TOOL_TIMEOUT_SECONDS

logger = logging.getLogger(__name__)
ADAPTER_VERSION = "1"

_EXPECTED_ACTIVE_TURN = re.compile(r"expected active turn id `([^`]+)`")
_TERMINAL_NOT_READY = "no active command/exec for process id"
_TERMINAL_WRITE_READY_TIMEOUT_SECONDS = 5.0
_TERMINAL_WRITE_RETRY_SECONDS = 0.02
_CANCEL_WATCHDOG_TIMEOUT_SECONDS = 5.0
_STEER_TIMEOUT_SECONDS = 15.0
_CANCEL_WIND_DOWN_TIMEOUT_SECONDS = 60.0
# As long as resume_goal waits for the turn Codex starts by itself.
_COMPACTION_START_TIMEOUT_SECONDS = 30.0


@dataclass
class _CancelWatch:
    acknowledged: threading.Event = field(default_factory=threading.Event)
    finished: threading.Event = field(default_factory=threading.Event)

    def settle(self) -> None:
        self.acknowledged.set()
        self.finished.set()


class CodexEngine:
    id = "codex"

    def capabilities(self) -> EngineCapabilities:
        available = importlib.util.find_spec("openai_codex") is not None
        return EngineCapabilities(
            id=self.id,
            label="Codex",
            adapter_version=ADAPTER_VERSION,
            available=available,
            reason=None if available else "The bundled Codex runtime is unavailable.",
            supports_steering=True,
            supports_approvals=True,
            supports_reasoning=True,
            supports_diff_events=True,
            supports_models=True,
            supports_terminal=True,
            features={
                "turns": "supported",
                "steering": "supported",
                "approvals": "supported",
                "reasoning": "supported",
                "diff_events": "supported",
                "models": "supported",
                "terminal": "supported",
                "goals": "supported",
                "forking": "supported",
                "planning": "supported",
                "questions": "supported",
            },
            commands=[
                EngineCommand(name="goal", label="Goal", description="View it alone, or set, edit, pause, resume, or clear a durable objective", argument_hint="set|edit|pause|resume|clear", action="goal"),
                EngineCommand(name="review", label="Review", description="Review the current working changes", action="turn"),
                EngineCommand(name="compact", label="Compact", description="Compact this task's Codex context", action="compact"),
                EngineCommand(name="status", label="Status", description="Show task, model, workspace, and goal status", action="status"),
                EngineCommand(name="permissions", label="Permissions", description="Change filesystem, approval, and network access", action="client", client_action="controls"),
                EngineCommand(name="model", label="Model", description="Choose the model for future turns", action="client", client_action="controls"),
                EngineCommand(name="reasoning", label="Reasoning", description="Choose reasoning effort and speed", action="client", client_action="controls"),
                EngineCommand(name="skills", label="Skills", description="Browse skills available to this task", action="client", client_action="skills"),
                EngineCommand(name="mcp", label="MCP", description="Inspect connected MCP servers and tools", action="client", client_action="mcp"),
                EngineCommand(name="init", label="Init", description="Create or improve AGENTS.md instructions", action="turn"),
                EngineCommand(name="fork", label="Fork", description="Fork this coding task from its current history", action="client", client_action="fork"),
                EngineCommand(name="processes", label="Processes", description="Show and control task-owned processes", action="client", client_action="terminal"),
            ],
        )

    def open_session(
        self,
        *,
        cowork_root: str,
        workspace: str,
        config: EngineSessionConfig,
        credentials: EngineCredentials,
        existing_session_id: str | None,
        approval_handler: ApprovalHandler,
        on_closed: Callable[[EngineSession], None] | None = None,
    ) -> CodexEngineSession:
        return CodexEngineSession(
            cowork_root=Path(cowork_root),
            workspace=Path(workspace),
            config=config,
            credentials=credentials,
            existing_session_id=existing_session_id,
            approval_handler=approval_handler,
            on_closed=on_closed,
        )

    def discover_models(self, credentials: EngineCredentials) -> list[str]:
        if not credentials.minds_api_key:
            return []
        endpoint = codex_config.responses_base_url(credentials.minds_url)
        with httpx.Client(timeout=15.0) as client:
            response = client.get(
                f"{endpoint}/models",
                headers={"Authorization": f"Bearer {credentials.minds_api_key}"},
            )
            try:
                response.raise_for_status()
            except httpx.HTTPStatusError as exc:
                if response.status_code in {401, 403}:
                    raise ModelDiscoveryAuthenticationError(
                        "Your sign-in does not match this server. Sign in again, "
                        "or switch back to the environment you signed into."
                    ) from exc
                raise
            try:
                payload = response.json()
            except ValueError as exc:
                # A decode error names bytes, not a cause the user can act on.
                # Keep the transport details for diagnosis instead.
                logger.warning(
                    "MindsHub model list was not JSON (status %s, content-type %r, content-encoding %r, first bytes %r)",
                    response.status_code,
                    response.headers.get("content-type"),
                    response.headers.get("content-encoding"),
                    response.content[:8],
                )
                raise ModelDiscoveryUnavailableError("Couldn't load models from MindsHub. Try again.") from exc
        models: list[str] = []
        for row in payload.get("data", []) if isinstance(payload, dict) else []:
            if not isinstance(row, dict) or not isinstance(row.get("id"), str):
                continue
            # Image models share the listing too and cannot run a coding task, nor can a router.
            if row.get("kind") in ("decision", "image", "router") or row.get("embedding") is True:
                continue
            # Discovery describes what the MindsHub Responses API can run, not
            # what the current wallet can start right now. Keep disabled rows
            # so Code can mirror Cowork's catalogue and explain "Needs
            # credits" instead of making paid models appear not to exist.
            models.append(row["id"])
        return models


class CodexEngineSession:
    _gateway: SiteGateway | None = None

    def __init__(
        self,
        *,
        cowork_root: Path,
        workspace: Path,
        config: EngineSessionConfig,
        credentials: EngineCredentials,
        existing_session_id: str | None,
        approval_handler: ApprovalHandler,
        on_closed: Callable[[EngineSession], None] | None = None,
    ) -> None:
        from cowork.code_sandbox import NO_CODE_MODE_DETAIL, code_sandbox_on

        # Codex runs its app-server, terminals and MCP servers beside this
        # server, outside the sandbox's launcher. The coding routes already
        # refuse under the sandbox; this keeps the engine from starting even
        # if a new caller skips them.
        if code_sandbox_on():
            raise RuntimeError(NO_CODE_MODE_DETAIL)

        from openai_codex.client import CodexConfig

        from cowork.coding.engines.codex_client import LocalCodexClient, PatchFilesCodexClient

        if not credentials.minds_api_key:
            raise RuntimeError(runtime_credential.missing_minds_key_message())
        # Keep thread history under Cowork's data root. Factory uses its own
        # configuration home so direct Code and trusted workspace connectors
        # cannot become part of a Factory thread.
        self._factory_mcp = config.factory_mcp
        if config.windows_local:
            from cowork.coding.windows_local import local_home
            cowork_root = local_home(cowork_root)
        codex_home = codex_config.prepare_home(cowork_root=cowork_root, factory=self._factory_mcp is not None)
        self._config_path = codex_home / "config.toml"
        # Exclusive, so a link at the name is never followed to make its
        # target, with the mode a plain create gave it off the desktop.
        create_exclusively(self._config_path, mode=new_file_mode())
        self._windows_local = config.windows_local
        self._full_access = config.permission_mode == PermissionMode.full_access
        endpoint = config.inference_base_url or codex_config.local_inference_base_url(get_app_settings().port)
        self._resources = contextlib.ExitStack()
        self._gateway = None
        try:
            if codex_config.uses_site_gateway(config):
                # The gateway blocks its own connection's thread on the answer, never the engine's reader.
                self._gateway = SiteGateway(
                    approval_handler.ask if isinstance(approval_handler, LocalEngineRequests) else approval_handler
                )
                self._resources.callback(self._gateway.close)
            launch = codex_config.prepare_launch(config, workspace, endpoint, site_gateway=self._gateway is not None)
            allowed = frozenset(
                (Path(root) / slug / "SKILL.md").resolve()
                for root in config.skill_roots or () for slug in config.factory_skill_names
            )
            # Workers open a new thread for each lease. Desktop rollouts, by
            # contrast, retain their task profile path in the native thread index.
            if config.worker_storage_root:
                profile = Path(self._resources.enter_context(TemporaryDirectory(dir=cowork_root, prefix=".worker-codex-")))
            else:
                profile = cowork_root / "sessions" / (config.session_id or "local") / codex_home.name
            self._skill_policy = codex_skills.NativeSkillPolicy(
                codex_home, profile, workspace, allowed, bundled_names=frozenset(config.factory_skill_names),
            )
        except Exception:
            self._resources.close()
            raise
        client_config = CodexConfig(
            cwd=str(workspace),
            # Codex talks only to Cowork's loopback inference proxy, with the
            # session's own credential (RuntimeManager.open_locked mints it).
            # The real credential stays in the server process, outside agent
            # commands.
            env={
                **codex_config.client_environment(
                    profile,
                    config.environment,
                    inference_api_key=config.inference_api_key,
                ),
                **(self._gateway.environment if self._gateway is not None else {}),
            },
            config_overrides=launch.config_overrides,
            client_name="mindshub_cowork",
            client_title="MindsHub Cowork",
        )
        roots = codex_skills.extra_skill_roots(config.skill_roots)
        index_home = codex_config.persistent_home(cowork_root)
        sqlite_home = str(index_home) if self._factory_mcp else self._skill_policy.sqlite_home
        client_config.config_overrides += (f"sqlite_home={codex_config.toml_string(sqlite_home)}",)
        if isinstance(approval_handler, LocalEngineRequests):
            self._client = LocalCodexClient(config=client_config, requests=approval_handler)
        else:
            self._client = PatchFilesCodexClient(config=client_config, approval_handler=approval_handler)
        self._workspace = workspace
        self._turn_roots = tuple(dict.fromkeys([workspace, *map(Path, config.additional_dirs)]))
        self._file_baselines: dict[str, dict[Path, set[str] | None]] = {}
        self._terminal_workspace = codex_config.terminal_workspace(
            cowork_root,
            config.session_id,
            workspace,
            config.workspace_label,
        )
        self._skill_roots = None if config.skill_roots is None else tuple(config.skill_roots)
        self._model = config.model
        # A Factory agent's plan step saves its page and asks for the go through
        # Cowork's tools, which Plan mode's instructions keep the model from
        # calling. prepare_launch's read-only sandbox and approval "never"
        # still keep it from writing until its build turn.
        self._collaboration_mode = "plan" if config.task_mode == "plan" and config.factory_mcp is None else "default"
        self._reasoning_effort = config.reasoning_effort
        self._service_tier = config.service_tier
        self._personality = config.personality
        self._approval_policy = launch.approval_policy
        self._approvals_reviewer = launch.approvals_reviewer
        self._sandbox_policy = launch.sandbox_policy
        self._secrets = tuple(value for value in (credentials.minds_api_key, config.inference_api_key) if value)
        # The MCP servers Codex runs for this thread; they live under the
        # app-server next to the turn's commands and must outlive the turn.
        self._mcp_servers = tuple((server.command, tuple(server.args)) for server in (config.mcp_servers or ()))
        self._closed = threading.Event()
        self._close_lock = threading.Lock()
        self._on_closed = on_closed
        self._cancel_watchdogs: dict[str, _CancelWatch] = {}
        self._last_finished_turn: str | None = None
        self._cancel_lock = threading.Lock()
        self._terminal_handlers: dict[str, TerminalOutputHandler] = {}
        self._terminal_lock = threading.Lock()
        # Exact argv survives macOS hiding a terminal's environment, and the
        # Factory shim replacing itself with its isolated Python interpreter.
        self._persistent_commands: set[tuple[str, ...]] = set()
        if config.factory_mcp:
            from cowork.factory.mcp_bridge import shim_interpreter

            shim = (config.factory_mcp.command, *config.factory_mcp.args)
            self._persistent_commands.update((shim, ("/bin/sh", *shim), (*shim_interpreter(), *shim)))
        self._goal_states: dict[str, Any] = {}
        self._compaction_states: dict[str, Any] = {}
        self._windows_setup_client = None
        try:
            catalog_path = self._resources.enter_context(model_catalog(
                endpoint,
                config.inference_api_key,
                client_config.client_version,
                config.model,
            ))
            if catalog_path:
                client_config.config_overrides += (
                    f"model_catalog_json={codex_config.toml_string(str(catalog_path))}",
                )
            compact_limit = codex_config.auto_compact_token_limit(has_catalog=bool(catalog_path))
            if compact_limit:
                client_config.config_overrides += (f"model_auto_compact_token_limit={compact_limit}",)
            thread_params = launch.thread_params
            self._client.start()
            self._client.initialize()
            if self._factory_mcp:
                self._check_factory_mcp(workspace, self._factory_mcp)
            if config.windows_local:
                from cowork.coding.windows_local import ready
                if not ready(self._client):
                    raise RuntimeError("The Windows sandbox is not ready. Set up Local again.")
            self._register_skill_roots(roots)
            self._skill_policy.refresh(self._client)
            if config.fork_from_thread_id:
                response = self._client.thread_fork(config.fork_from_thread_id, {
                    **thread_params, "deferGoalContinuation": True,
                })
            elif existing_session_id:
                response = self._client.thread_resume(existing_session_id, thread_params)
                if self._factory_mcp:
                    self._renew_instructions(
                        thread_id=response.thread.id, rollout=response.thread.path,
                        text=thread_params.get("developerInstructions", ""),
                    )
            else:
                response = self._client.thread_start(thread_params)
        except Exception:
            try:
                self._client.close()
            finally:
                self._resources.close()
            raise
        self._session_id = response.thread.id
        self._notification_thread = threading.Thread(
            target=self._route_global_notifications,
            name=f"codex-notifications-{self._session_id[:8]}",
            daemon=True,
        )
        self._notification_thread.start()

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def is_closed(self) -> bool:
        return self._closed.is_set()

    def start_turn(
        self,
        prompt: str,
        attachments: tuple[EngineInputReference, ...] = (),
    ) -> str:
        self._require_windows_sandbox()
        self._skill_policy.refresh(self._client)
        before = {root: turn_files.untracked(root) for root in self._turn_roots}
        self._start_gateway_turn()
        response = self._client.turn_start(
            self._session_id,
            codex_config.turn_input(prompt, attachments),
            params={
                "cwd": str(self._workspace),
                "model": self._model,
                "effort": self._reasoning_effort,
                "serviceTier": self._service_tier,
                "personality": self._personality,
                "approvalPolicy": self._approval_policy,
                "approvalsReviewer": self._approvals_reviewer,
                **self._sandbox_params(self._sandbox_policy),
                "summary": "concise",
                "collaborationMode": {
                    "mode": self._collaboration_mode,
                    "settings": {
                        "model": self._model,
                        "reasoning_effort": self._reasoning_effort,
                        "developer_instructions": None,
                    },
                },
            },
        )
        self._file_baselines[response.turn.id] = before
        return response.turn.id

    def _windows_sandbox_home(self) -> Path | None:
        """The Codex home whose sandbox this session's commands run in, on Windows."""
        if sys.platform != "win32" or self._full_access:
            return None
        if not self._windows_local:
            # Setting the sandbox up from Task settings records it here. Without it the agent's
            # commands don't use this sandbox.
            try:
                config = tomllib.loads(self._config_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None
            if (config.get("windows") or {}).get("sandbox") != "elevated":
                return None
        return self._config_path.parent

    def _require_windows_sandbox(self, event: CodingEvent | None = None) -> None:
        """Refuse to go on when the next command would show Windows' administrator prompt."""
        home = self._windows_sandbox_home()
        if home is None:
            return
        if event is not None:
            windows_setup.note_output(home, str(event.data.get("aggregatedOutput") or event.text))
        windows_setup.require(home)

    def _start_gateway_turn(self) -> None:
        if self._gateway is not None:
            self._gateway.start_turn()

    def start_goal(self, objective: str) -> str:
        self._require_windows_sandbox()
        self._skill_policy.refresh(self._client)
        self._start_gateway_turn()
        state, turn_id = self._client.start_goal_operation(self._session_id, objective)
        self._goal_states[turn_id] = state
        return turn_id

    def resume_goal(self) -> str:
        self._require_windows_sandbox()
        from openai_codex.generated.v2_all import ThreadGoalStatus

        self._skill_policy.refresh(self._client)
        goal = self.goal_status()
        if goal is None:
            raise RuntimeError("There is no goal to resume")
        status = codex_events.string(goal.get("status"))
        if status == "active":
            raise RuntimeError("The goal is already active")
        if status == "complete":
            raise RuntimeError("The goal is complete. Set a new objective to continue goal work")

        state = self._client.reserve_goal_operation(self._session_id)
        activated = False
        try:
            self._start_gateway_turn()
            state.activate_turn_routing()
            self._client.thread_goal_set(self._session_id, status=ThreadGoalStatus.active)
            activated = True
            turn_id = state.wait_for_start(30.0)
            if not turn_id:
                raise RuntimeError("Timed out waiting for the resumed goal turn to start")
            self._goal_states[turn_id] = state
            return turn_id
        except BaseException:
            if activated:
                self._client.cancel_goal_operation(state)
            state.finish()
            self._client.unregister_goal_operation(state)
            raise

    def update_goal(self, action: str, objective: str | None = None) -> dict[str, Any] | None:
        if action == "clear":
            self._client.thread_goal_clear(self._session_id)
            return None
        current = self.goal_status()
        if current is None:
            raise RuntimeError("There is no goal to update")
        if action == "pause":
            self._client.pause_goal(self._session_id)
        elif action == "edit":
            if not objective:
                raise ValueError("Add the revised objective after /goal edit")
            self._client.thread_goal_set(self._session_id, objective=objective)
        else:
            raise ValueError(f"Unsupported goal action: {action}")
        return self.goal_status()

    def start_review(self) -> str:
        self._require_windows_sandbox()
        self._start_gateway_turn()
        from openai_codex.generated.v2_all import ReviewStartResponse

        self._skill_policy.refresh(self._client)
        response = self._client.request(
            "review/start",
            {
                "threadId": self._session_id,
                "delivery": "inline",
                "target": {"type": "uncommittedChanges"},
            },
            response_model=ReviewStartResponse,
        )
        self._client.register_turn_notifications(response.turn.id)
        return response.turn.id

    def events(self, turn_id: str) -> Iterator[CodingEvent]:
        for event in self._turn_events(turn_id):
            yield event
            # After a declined prompt the agent just tries the next command, which asks again. Ending the turn here
            # closes the runtime.
            if event.type == EventType.command and event.phase in ("completed", "failed"):
                self._require_windows_sandbox(event)

    def _turn_events(self, turn_id: str) -> Iterator[CodingEvent]:
        compaction_state = self._compaction_states.pop(turn_id, None)
        if compaction_state is not None:
            try:
                yield from self._compaction_events(turn_id, compaction_state)
            finally:
                compaction_state.finish()
                self._client.unregister_goal_operation(compaction_state)
                self._finish_cancel_watchdog(turn_id)
            return
        goal_state = self._goal_states.get(turn_id)
        if goal_state is not None:
            try:
                yield from self._goal_events(turn_id, goal_state)
            finally:
                self._finish_cancel_watchdog(turn_id)
                self._reap_turn_commands()
            return
        before = self._file_baselines.pop(turn_id, {})
        try:
            while True:
                notification = self._client.next_turn_notification(turn_id)
                if notification.method == "turn/completed" and before:
                    extra = turn_files.new_files_event(before, turn_id)
                    if extra is not None:
                        yield codex_events.redact_event(extra, self._secrets)
                event = codex_events.map_codex_notification(notification.method, notification.payload)
                if event is not None:
                    event = codex_events.redact_event(event, self._secrets)
                    event.turn_id = event.turn_id or turn_id
                    yield event
                if notification.method == "turn/completed":
                    break
        finally:
            self._client.unregister_turn_notifications(turn_id)
            self._finish_cancel_watchdog(turn_id)
            self._reap_turn_commands()

    # Codex's own long-lived children of the app-server. Everything else under
    # it after a turn is a command the turn left running.
    _CODEX_HELPERS = frozenset({"codex-code-mode-host"})

    def _is_persistent_helper(self, process: Any) -> bool:
        try:
            name = executable_name(process.name())
            cmdline = list(process.cmdline())
            environment = process.environ()
        except (psutil.Error, OSError):
            return True  # Cannot inspect it, so leave it alone.
        if name in self._CODEX_HELPERS or TERMINAL_ENV_MARKER in environment:
            return True
        # macOS hides a PTY shell's environment from psutil, so terminal tabs
        # are also recognised by the exact argv this session launched them with.
        if tuple(cmdline) in self._persistent_commands:
            return True
        if any("cowork.coding.integration_mcp" in part for part in cmdline):
            return True
        return any(runs_command(cmdline, command, args) for command, args in self._mcp_servers)

    def _reap_turn_commands(self) -> None:
        """End the command trees a finished turn left running.

        The thread, and so the app-server, stays open between turns for
        follow-ups and terminals, so without this a dev server or test watcher
        the agent started would keep running for as long as the task exists.
        Codex's helpers under the app-server (the MCP servers, the code-mode
        host) stay for the next turn, and so do the user's terminal tabs and
        Run actions, which run through the same app-server and carry
        TERMINAL_ENV_MARKER in their environment.
        """
        if self._closed.is_set():
            return
        with contextlib.suppress(Exception):
            terminate_command_trees(self._app_server_pid(), protected=self._is_persistent_helper)

    def steer(
        self,
        turn_id: str,
        prompt: str,
        attachments: tuple[EngineInputReference, ...] = (),
    ) -> SteerOutcome | None:
        goal_state = self._goal_states.get(turn_id)
        expected_turn_id = goal_state.current_turn() if goal_state is not None else turn_id
        if not expected_turn_id:
            raise RuntimeError("The goal is between turns; queue this guidance for the next turn")
        turn_input = codex_config.turn_input(prompt, attachments)
        if goal_state is None:
            return self._steer_bounded(expected_turn_id, turn_input)

        from openai_codex.errors import InvalidRequestError

        try:
            return self._steer_bounded(expected_turn_id, turn_input)
        except InvalidRequestError as exc:
            # A goal can roll into its next physical turn between reading the
            # routed state and sending guidance. Adopt the server's canonical
            # active id and retry once instead of presenting a spurious 500.
            match = _EXPECTED_ACTIVE_TURN.search(exc.message)
            active_turn_id = match.group(1) if match is not None else None
            if active_turn_id and active_turn_id != expected_turn_id:
                goal_state.resolve_active_turn(expected_turn_id, active_turn_id)
                try:
                    return self._steer_bounded(active_turn_id, turn_input)
                except InvalidRequestError as retry_exc:
                    raise RuntimeError(
                        "The goal advanced again before guidance arrived. Queue this instruction for the next turn."
                    ) from retry_exc
            raise RuntimeError(
                "The active goal could not accept guidance. Queue this instruction for the next turn."
            ) from exc

    def _steer_bounded(self, turn_id: str, turn_input: Any) -> SteerOutcome | None:
        """Send turn/steer without pinning the caller past the steer deadline.

        The SDK waits on the response without a deadline, and app-server does
        not answer while the turn is parked on an approval. When the deadline
        passes the request is still in flight and may yet succeed, so the
        caller gets a SteerOutcome to follow rather than a rejection; a second
        steer for the same turn is refused until that one has settled, so an
        instruction is never delivered twice.
        """
        registry: dict[str, SteerOutcome] = self.__dict__.setdefault("_pending_steers", {})
        registry_lock: threading.Lock = self.__dict__.setdefault("_pending_steers_lock", threading.Lock())
        with registry_lock:
            pending = registry.get(turn_id)
            if pending is not None and pending.settled is None:
                raise RuntimeError(
                    "A previous instruction is still being delivered to Codex; wait for it to be confirmed before sending another"
                )
            registry.pop(turn_id, None)

        state_lock = threading.Lock()
        state: dict[str, Any] = {"result": None, "outcome": None}

        def send() -> None:
            try:
                self._client.turn_steer(self._session_id, turn_id, turn_input)
                result: tuple[bool, str, BaseException | None] = (True, "", None)
            except BaseException as exc:  # noqa: BLE001 - relayed to the waiting caller or the outcome.
                result = (False, str(exc), exc)
            with state_lock:
                state["result"] = result
                outcome = state["outcome"]
            if outcome is not None:
                with registry_lock:
                    if registry.get(turn_id) is outcome:
                        registry.pop(turn_id, None)
                outcome.settle(result[0], result[1])

        worker = threading.Thread(target=send, name=f"codex-steer-{turn_id[:8]}", daemon=True)
        worker.start()
        worker.join(_STEER_TIMEOUT_SECONDS)
        with state_lock:
            result = state["result"]
            if result is None:
                outcome = SteerOutcome()
                state["outcome"] = outcome
                with registry_lock:
                    registry[turn_id] = outcome
                return outcome
        ok, _detail, exc = result
        if not ok and exc is not None:
            raise exc
        return None

    def cancel(self, turn_id: str) -> None:
        # Arm the process-tree watchdog before the cooperative RPC. If the
        # app-server itself hangs while accepting the interrupt, Stop must
        # still converge instead of waiting forever to start its fallback.
        start_watchdog = False
        with self._cancel_lock:
            # A stop can have been claimed while this stream was active and
            # reach the adapter after it finished. Its watchdog would never settle.
            if turn_id == self._last_finished_turn:
                return
            watch = self._cancel_watchdogs.get(turn_id)
            if watch is None:
                watch = _CancelWatch()
                self._cancel_watchdogs[turn_id] = watch
                start_watchdog = True
        if start_watchdog:
            threading.Thread(
                target=self._cancel_watchdog,
                args=(watch,),
                name="codex-cancel-watchdog",
                daemon=True,
            ).start()
        goal_state = self._goal_states.get(turn_id)
        if goal_state is not None:
            self._client.cancel_goal_operation(goal_state)
        else:
            self._client.turn_interrupt(self._session_id, turn_id)
        watch.acknowledged.set()

    def start_compaction(self) -> str:
        """Start Codex's /compact and return the turn Codex runs it in.

        thread/compact/start answers without a turn ID, and the SDK drops the
        events of a turn nobody registered once that turn completes. The SDK's
        thread route, which it names for goals, is its one public way to receive
        a turn the runtime starts by itself, so it is registered first.
        """
        state = self._client.register_goal_operation(self._session_id)
        try:
            # Codex can run the project's compaction hooks in this turn.
            self._start_gateway_turn()
            self._client.thread_compact(self._session_id)
            turn_id = state.wait_for_start(_COMPACTION_START_TIMEOUT_SECONDS)
            if not turn_id:
                raise RuntimeError("Timed out waiting for Codex to start compacting this task")
        except BaseException:
            state.finish()
            self._client.unregister_goal_operation(state)
            raise
        self._compaction_states[turn_id] = state
        return turn_id

    def _compaction_events(self, turn_id: str, state: Any) -> Iterator[CodingEvent]:
        while True:
            notification = self._client.next_goal_notification(state)
            event = codex_events.map_codex_notification(notification.method, notification.payload)
            if event is not None:
                event = codex_events.redact_event(event, self._secrets)
                event.turn_id = event.turn_id or turn_id
                # Codex marks neither as a /compact. An automatic compaction
                # inside a prompt turn has the same item, left unmarked.
                if notification.method == "turn/started":
                    event.data = {**event.data, "command": "compact"}
                elif event.data.get("type") == "contextCompaction":
                    event.data = {**event.data, "trigger": "manual"}
                yield event
            if notification.method == "turn/completed" and (event is None or event.turn_id == turn_id):
                return

    def goal_status(self) -> dict[str, Any] | None:
        from openai_codex.generated.v2_all import ThreadGoalGetResponse

        response = self._client.request(
            "thread/goal/get",
            {"threadId": self._session_id},
            response_model=ThreadGoalGetResponse,
        )
        if response.goal is None:
            return None
        dumped = response.goal.model_dump(by_alias=True, mode="json", exclude_none=True)
        return dumped if isinstance(dumped, dict) else None

    def extension_inventory(self) -> ExtensionInventory:
        from openai_codex.generated.v2_all import (
            AppsInstalledResponse,
            HooksListResponse,
            ListMcpServerStatusResponse,
            PluginInstalledResponse,
            SkillsListResponse,
        )

        inventory = ExtensionInventory(config_path=str(self._config_path))
        calls = (
            ("skills", "skills/list", {"cwds": [str(self._workspace)], "forceReload": True}, SkillsListResponse),
            ("mcp", "mcpServerStatus/list", {"threadId": self._session_id, "detail": "full"}, ListMcpServerStatusResponse),
            ("hooks", "hooks/list", {"cwds": [str(self._workspace)]}, HooksListResponse),
            ("apps", "app/installed", {"threadId": self._session_id, "forceRefresh": False}, AppsInstalledResponse),
            ("plugins", "plugin/installed", {"cwds": [str(self._workspace)]}, PluginInstalledResponse),
        )
        for kind, method, params, response_model in calls:
            try:
                response = (
                    self._skill_policy.refresh(self._client) if kind == "skills"
                    else self._client.request(method, params, response_model=response_model)
                )
                add_extension_response(
                    inventory, kind, response, skill_roots=self._skill_roots or (),
                    hidden_skill_paths=self._skill_policy.hidden,
                )
            except Exception as exc:  # noqa: BLE001 - one unavailable extension must not hide the rest.
                inventory.errors.append(f"{kind}: {redact_text(str(exc), self._secrets)[:1_000]}")
        return inventory

    def _check_factory_mcp(self, workspace: Path, bridge: EngineMcpServer) -> None:
        from openai_codex.generated.v2_all import ConfigReadResponse

        # Machine policy has higher priority than our flags. Inspect what the
        # pinned app-server resolved before starting a thread or MCP process.
        response = self._client.request("config/read", {"cwd": str(workspace)}, response_model=ConfigReadResponse)
        config = response.config.model_extra or {}
        servers = config.get("mcp_servers", {})
        enabled = {name: server for name, server in servers.items() if server["enabled"]}
        expected = {
            "command": bridge.command, "args": list(bridge.args), "enabled": True,
            "environment_id": "local", "required": True, "startup_timeout_sec": 30,
            "tool_timeout_sec": COWORK_TOOL_TIMEOUT_SECONDS,
            "default_tools_approval_mode": codex_config.FACTORY_MCP_TOOLS_APPROVAL,
        }
        features = config.get("features", {})
        if set(enabled) != {"cowork"} or any(
            features.get(key) is not False for key in ("apps", "plugins", "skill_mcp_dependency_install")
        ):
            raise RuntimeError("Factory requires the session-scoped cowork MCP server as its only connector.")
        cowork = enabled["cowork"]
        changed = sorted(key for key in expected.keys() | cowork.keys() if cowork.get(key) != expected.get(key))
        # Without MCP elicitation, Codex asks before a tool as a question,
        # which no Read only check answers.
        if features.get("tool_call_mcp_elicitation") is False:
            changed.append("features.tool_call_mcp_elicitation")
        if changed:
            raise RuntimeError(f"Another Codex config layer changed the Factory's cowork MCP server: {', '.join(changed)}.")

    def fork(self, workspace: str, additional_dirs: tuple[str, ...] = ()) -> str:
        if self._factory_mcp:
            self._check_factory_mcp(Path(workspace), self._factory_mcp)
        sandbox_policy = self._sandbox_policy and dict(self._sandbox_policy)
        if sandbox_policy and sandbox_policy.get("type") == "workspaceWrite":
            sandbox_policy["writableRoots"] = [workspace, *additional_dirs]
        response = self._client.thread_fork(
            self._session_id,
            {
                "cwd": workspace,
                "model": self._model,
                "approvalPolicy": self._approval_policy,
                "approvalsReviewer": self._approvals_reviewer,
                **self._sandbox_params(sandbox_policy),
            },
        )
        return response.thread.id

    def discard_unpublished_fork(self, thread_id: str) -> None:
        from openai_codex.generated.v2_all import ThreadDeleteResponse

        self._client.request("thread/delete", {"threadId": thread_id}, response_model=ThreadDeleteResponse)

    @staticmethod
    def _sandbox_params(policy: dict | None) -> dict:
        # With no policy the launch's permissions profile applies. Naming one
        # here would replace the profile and what it denies.
        return {"sandboxPolicy": policy} if policy is not None else {}

    def platform_status(self) -> RuntimePlatformStatus:
        if os.name != "nt":
            return RuntimePlatformStatus(platform=sys.platform)
        from openai_codex.generated.v2_all import WindowsSandboxReadinessResponse

        response = self._client.request(
            "windowsSandbox/readiness",
            {},
            response_model=WindowsSandboxReadinessResponse,
        )
        return RuntimePlatformStatus(platform=sys.platform, windows_sandbox=codex_events.enum_value(response.status))

    def setup_windows_sandbox(self) -> RuntimePlatformStatus:
        if os.name != "nt":
            raise RuntimeError("Windows sandbox setup is only available on Windows")
        from openai_codex.client import CodexClient
        from openai_codex.generated.v2_all import WindowsSandboxSetupStartResponse

        # Setup installs helpers and persists the chosen mode in config.toml.
        # Run the user-requested setup against the durable operator home.
        with self._close_lock:
            if self.is_closed:
                raise RuntimeError("The coding runtime is no longer connected")
            if self._windows_setup_client is None:
                config = self._client.config
                setup_client = CodexClient(config=replace(
                    config, env={**(config.env or {}), "CODEX_HOME": str(self._config_path.parent)},
                ))
                try:
                    setup_client.start()
                    setup_client.initialize()
                except Exception:
                    setup_client.close()
                    raise
                self._resources.callback(setup_client.close)
                self._windows_setup_client = setup_client
            client = self._windows_setup_client
        response = client.request(
            "windowsSandbox/setupStart",
            {"mode": "elevated", "cwd": str(self._workspace)},
            response_model=WindowsSandboxSetupStartResponse,
        )
        status = self.platform_status()
        status.setup_started = response.started
        return status

    def _register_skill_roots(self, roots: list[Path]) -> None:
        from openai_codex.generated.v2_all import SkillsExtraRootsSetResponse

        self._client.request(
            "skills/extraRoots/set",
            {"extraRoots": [str(root) for root in roots]},
            response_model=SkillsExtraRootsSetResponse,
        )

    def start_terminal(
        self,
        process_id: str,
        cols: int,
        rows: int,
        shell: TerminalShellPreference,
        output_handler: TerminalOutputHandler,
        exit_handler: TerminalExitHandler,
    ) -> None:
        if self.is_closed:
            raise RuntimeError("The coding runtime is no longer connected")
        with self._terminal_lock:
            if process_id in self._terminal_handlers:
                raise RuntimeError("Terminal process is already running")
            self._terminal_handlers[process_id] = output_handler
        worker = threading.Thread(
            target=self._run_terminal,
            args=(process_id, cols, rows, shell, exit_handler),
            name=f"codex-terminal-{process_id[:8]}",
            daemon=True,
        )
        try:
            worker.start()
        except Exception:
            with self._terminal_lock:
                self._terminal_handlers.pop(process_id, None)
            raise

    def write_terminal(self, process_id: str, data_base64: str) -> None:
        try:
            base64.b64decode(data_base64, validate=True)
        except (ValueError, TypeError) as exc:
            raise ValueError("Terminal input is not valid base64") from exc
        from openai_codex.errors import InvalidRequestError
        from openai_codex.generated.v2_all import CommandExecWriteResponse

        # command/exec is a long-running RPC. The SDK starts it on a worker
        # thread, so a user's first keystroke (or a managed Run action) can
        # reach app-server just before that process is registered. Retry only
        # that explicit readiness response; every other RPC failure remains
        # immediate and visible.
        deadline = time.monotonic() + _TERMINAL_WRITE_READY_TIMEOUT_SECONDS
        while True:
            try:
                self._client.request(
                    "command/exec/write",
                    {"processId": process_id, "deltaBase64": data_base64},
                    response_model=CommandExecWriteResponse,
                )
                return
            except InvalidRequestError as exc:
                if _TERMINAL_NOT_READY not in str(exc).lower() or time.monotonic() >= deadline:
                    raise
                if self._closed.wait(_TERMINAL_WRITE_RETRY_SECONDS):
                    raise RuntimeError("The coding runtime is no longer connected") from exc

    def resize_terminal(self, process_id: str, cols: int, rows: int) -> None:
        from openai_codex.generated.v2_all import CommandExecResizeResponse

        self._client.request(
            "command/exec/resize",
            {"processId": process_id, "size": {"cols": cols, "rows": rows}},
            response_model=CommandExecResizeResponse,
        )

    def stop_terminal(self, process_id: str) -> None:
        from openai_codex.generated.v2_all import CommandExecTerminateResponse

        self._client.request(
            "command/exec/terminate",
            {"processId": process_id},
            response_model=CommandExecTerminateResponse,
        )

    def close(self) -> None:
        # A manager close may coincide with the notification reader losing the
        # transport. Notify the owner once, after teardown and outside the lock.
        with contextlib.ExitStack() as finished, self._close_lock:
            if self._closed.is_set():
                return
            self._closed.set()
            if self._on_closed is not None:
                finished.callback(self._on_closed, self)
            with self._cancel_lock:
                watches = list(self._cancel_watchdogs.values())
                self._cancel_watchdogs.clear()
            for watch in watches:
                watch.settle()
            try:
                terminate_descendants(self._app_server_pid())
            finally:
                try:
                    self._client.close()
                finally:
                    self._resources.close()

    def _cancel_watchdog(self, watch: _CancelWatch) -> None:
        if not self._settled(watch.acknowledged, _CANCEL_WATCHDOG_TIMEOUT_SECONDS):
            # Interrupt is cooperative. If app-server does not acknowledge it,
            # tear down the turn's child processes first; only if that still
            # does not unblock the interrupt, close the session so Stop cannot
            # leave work running invisibly after the UI reports cancellation.
            terminate_descendants(self._app_server_pid())
            if not self._settled(watch.acknowledged, _CANCEL_WATCHDOG_TIMEOUT_SECONDS):
                self.close()
                return
        if not self._settled(watch.finished, _CANCEL_WIND_DOWN_TIMEOUT_SECONDS):
            # The interrupt was accepted but the turn never wound down. Codex
            # app-server does not expose ownership for individual descendants,
            # so killing its process tree while retaining this session would
            # also silently kill interactive terminals that the UI still marks
            # as live. Close the runtime instead: the manager will discard it,
            # terminal exit handlers reconcile their buffers, and the next turn
            # opens a clean session.
            self.close()

    def _settled(self, event: threading.Event, timeout: float) -> bool:
        return event.wait(timeout=timeout) or self._closed.is_set()

    def _finish_cancel_watchdog(self, turn_id: str) -> None:
        with self._cancel_lock:
            self._last_finished_turn = turn_id
            watch = self._cancel_watchdogs.pop(turn_id, None)
        if watch is not None:
            watch.settle()

    def _run_terminal(
        self,
        process_id: str,
        cols: int,
        rows: int,
        shell: TerminalShellPreference,
        exit_handler: TerminalExitHandler,
    ) -> None:
        from openai_codex.generated.v2_all import CommandExecResponse

        exit_code: int | None = None
        error: str | None = None
        try:
            command = codex_config.interactive_shell(shell)
            self._persistent_commands.add(tuple(command))
            response = self._client.request(
                "command/exec",
                {
                    "command": command,
                    "cwd": str(self._terminal_workspace),
                    "env": {
                        **(terminal_environment() if self._gateway is not None else {}),
                        **codex_config.interactive_shell_environment(command, self._terminal_workspace),
                        "CODEX_HOME": str(self._config_path.parent),
                        # Marks the shell (and everything started in it) as the
                        # user's, so finishing a turn never reaps a terminal tab
                        # or a Run action.
                        TERMINAL_ENV_MARKER: process_id,
                    },
                    "processId": process_id,
                    # This is a user-controlled shell (and the execution path
                    # for an explicitly clicked project action), not an agent
                    # tool call. Agent permissions continue to govern turns;
                    # applying them here makes Read only silently block local
                    # preview ports and makes the terminal unlike a normal
                    # developer shell.
                    "sandboxPolicy": {"type": "dangerFullAccess"},
                    "size": {"cols": cols, "rows": rows},
                    "streamStdin": True,
                    "streamStdoutStderr": True,
                    "disableOutputCap": True,
                    "disableTimeout": True,
                    "tty": True,
                },
                response_model=CommandExecResponse,
            )
            exit_code = response.exit_code
            self._emit_buffered_terminal_output(process_id, response.stdout, "stdout")
            self._emit_buffered_terminal_output(process_id, response.stderr, "stderr")
        except Exception as exc:  # noqa: BLE001 - SDK/background failures are surfaced through terminal state.
            if not self.is_closed:
                error = redact_text(str(exc), self._secrets)[:4_000] or "Terminal process failed"
        finally:
            with self._terminal_lock:
                self._terminal_handlers.pop(process_id, None)
            exit_handler(exit_code, error)

    def _goal_events(self, logical_turn_id: str, state: Any) -> Iterator[CodingEvent]:
        last_completion: CodingEvent | None = None
        try:
            while True:
                notification = self._client.next_goal_notification(state)
                if notification.method == "turn/completed":
                    mapped = codex_events.map_codex_notification(notification.method, notification.payload)
                    if mapped is not None:
                        last_completion = mapped
                    if state.is_finished():
                        break
                    continue
                if notification.method in {"thread/goal/updated", "thread/goal/cleared"}:
                    raw = codex_events.payload_dict(notification.payload)
                    goal = raw.get("goal") if isinstance(raw.get("goal"), dict) else {}
                    status = codex_events.string(goal.get("status")) or (
                        "cleared" if notification.method.endswith("cleared") else "active"
                    )
                    yield CodingEvent(
                        type=EventType.plan,
                        title=f"Goal {status.replace('Limited', ' limited')}",
                        text=codex_events.string(goal.get("objective")),
                        phase="completed" if status == "complete" else "progress",
                        turn_id=logical_turn_id,
                        data=sanitize(goal),
                    )
                    if state.is_finished():
                        break
                    continue
                mapped = codex_events.map_codex_notification(notification.method, notification.payload)
                if mapped is not None:
                    mapped = codex_events.redact_event(mapped, self._secrets)
                    mapped.turn_id = logical_turn_id
                    yield mapped
            terminal = last_completion or CodingEvent(
                type=EventType.session,
                title="Goal finished",
                phase="completed",
                data={"status": "completed"},
            )
            terminal.turn_id = logical_turn_id
            yield codex_events.redact_event(terminal, self._secrets)
        finally:
            self._goal_states.pop(logical_turn_id, None)
            state.finish()
            self._client.unregister_goal_operation(state)

    def _renew_instructions(self, *, thread_id: str, rollout: str | None, text: str) -> None:
        """Give a resumed thread ``text`` unless its newest copy is already that. Codex takes ``thread/resume``'s
        developer instructions only at the next compaction, so until then the agent would follow the ones the thread
        started with. A Factory agent's change between two opens, as when the user applies a team source's update."""
        from openai_codex.generated.v2_all import ThreadInjectItemsResponse

        held = None
        if rollout:
            try:
                with open(rollout, "rb") as lines:
                    held = developer_texts(lines)
            except (OSError, ValueError):
                logger.warning("A Codex thread's rollout can't be read, so it gets its instructions again")
        # A thread that holds none hasn't run a turn since it started or compacted. Its next turn takes the new ones.
        if not text or held == []:
            return
        renewed = text_to_send(text=text, held=held)
        if renewed:
            self._client.request("thread/inject_items", {"threadId": thread_id, "items": [
                {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": renewed}]},
            ]}, response_model=ThreadInjectItemsResponse)

    def _route_global_notifications(self) -> None:
        while not self.is_closed:
            try:
                notification = self._client.next_notification()
            except Exception:  # The SDK fails this queue when its reader exits.
                self.close()
                return
            if notification.method != "command/exec/outputDelta":
                continue
            raw = codex_events.payload_dict(notification.payload)
            process_id = codex_events.string(raw.get("processId") or raw.get("process_id"))
            with self._terminal_lock:
                handler = self._terminal_handlers.get(process_id)
            if handler is not None:
                handler(
                    codex_events.string(raw.get("deltaBase64") or raw.get("delta_base64")),
                    codex_events.string(raw.get("stream")),
                    bool(raw.get("capReached") or raw.get("cap_reached")),
                )

    def _emit_buffered_terminal_output(self, process_id: str, value: str, stream: str) -> None:
        if not value:
            return
        with self._terminal_lock:
            handler = self._terminal_handlers.get(process_id)
        if handler is not None:
            handler(base64.b64encode(value.encode()).decode(), stream, False)

    def _app_server_pid(self) -> int | None:
        # The SDK keeps its app-server Popen private. Read it directly so a
        # rename raises here instead of silently disabling process teardown.
        process = self._client._proc
        return process.pid if process is not None else None
