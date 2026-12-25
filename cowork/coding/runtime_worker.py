from __future__ import annotations

import argparse
import logging
import os
import platform
import sys
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from cowork.coding.context import classify_engine_failure, goal_status_text
from cowork.coding.approvals import (
    MCP_ELICITATION_METHOD, ApprovalBroker, engine_reply, is_mcp_tool_approval, read_only_refusal,
)
from cowork.coding.turns import terminal_status
from cowork.coding.contracts import (
    PERMISSION_LABELS,
    ApprovalDecision,
    CodingEvent,
    EventType,
    PermissionMode,
    SessionStatus,
)
from cowork.coding.control_models import RuntimeCommand
from cowork.coding.engines.base import (
    EngineCredentials,
    EngineMcpServer,
    EngineSession,
    EngineSessionConfig,
)
from cowork.coding.engines.registry import CodingEngineRegistry, engine_registry
from cowork.coding.project_workspaces import PreparedProjectWorkspace, ProjectWorkspaceManager
from cowork.coding.questions import unavailable_answers
from cowork.coding.remote_integration_mcp import (
    RemoteIntegrationConfig,
    write_remote_integration_config,
)
from cowork.coding.runtime_operations import RuntimeWorkspaceOperations
from cowork.coding.runtime_client import (
    RemoteRuntimeClient,
    RuntimeClientError,
    RuntimeIdentity as RuntimeIdentity,
    load_runtime_identity,
    run_runtime_forever,
    save_runtime_identity,
)
from cowork.coding.runtime_protocol import RuntimeLease
from cowork.coding.workspace import WorkspaceManager

_TURN_COMMANDS = frozenset({"steer", "agent_command", "approve", "cancel"})
_COMMAND_ROUTER_JOIN_SECONDS = 30.0
_NO_ACTIVE_TURN = "There is no active turn"
_UNSUPPORTED_COMMAND = "The selected computer does not support that command"
logger = logging.getLogger(__name__)


# A cloud task has no one to answer the agent's questions yet.
CLOUD_QUESTION_ANSWER = (
    "Nobody can answer questions in a cloud task. Continue with your best judgment, "
    "and say in your reply what you assumed."
)


def _check_caches() -> Path | None:
    """Where checks and commit hooks cache, below ``XDG_CACHE_HOME`` when it names a folder. An agent's pod sets it to its
    own disk, since the runtime's root there is the branch's volume, which downloads would fill. None keeps the caches
    in the root."""
    cache = Path(os.environ.get("XDG_CACHE_HOME", ""))
    return cache / "mindshub-code" / "check-caches" if cache.is_absolute() else None


class CodeOnlyRuntime:
    """Prepare isolated workspaces and run an agent without a desktop UI."""

    HEARTBEAT_INTERVAL_SECONDS = 10.0

    def __init__(
        self,
        root: Path,
        client: RemoteRuntimeClient,
        registry: CodingEngineRegistry = engine_registry,
        heartbeat_interval_seconds: float = HEARTBEAT_INTERVAL_SECONDS,
        approval_timeout_seconds: float = 600,
    ) -> None:
        self.root = root
        self.client = client
        self.registry = registry
        self.workspaces = ProjectWorkspaceManager(WorkspaceManager(root / "coding", check_caches=_check_caches()))
        self._approval_lock = threading.Lock()
        self._approval_waiters: dict[str, tuple[threading.Event, dict[str, str]]] = {}
        self._pending_commands: list[RuntimeCommand] = []
        self._pending_lock = threading.Lock()
        self._heartbeat_interval_seconds = heartbeat_interval_seconds
        self._approval_timeout_seconds = max(0, approval_timeout_seconds)
        # A /compact runs in the background, so the next started turn keeps the agent open.
        self._compacting = False
        self._turn_started = False
        self._web_search_postponed_noted = False

    def run_once(self, wait_seconds: float = 0) -> bool:
        self.client.heartbeat()
        lease = self.client.lease(wait_seconds)
        if lease is None:
            return False
        with self._pending_lock:
            self._pending_commands = []
        heartbeat_stop = threading.Event()
        heartbeat_thread = threading.Thread(
            target=self._heartbeat_while_active,
            args=(heartbeat_stop,),
            name=f"runtime-heartbeat-{lease.run.id[:8]}",
            daemon=True,
        )
        heartbeat_thread.start()
        try:
            self._execute(lease)
        except BaseException as exc:
            failure = classify_engine_failure(str(exc), model=lease.execution.model)
            try:
                self.client.event(lease, "error", {
                    "detail": (failure.detail or failure.message)[:4_000],
                    "message": failure.message[:4_000],
                    **failure.event_data(),
                })
            except RuntimeClientError:
                pass
            raise
        finally:
            heartbeat_stop.set()
            heartbeat_thread.join(timeout=2)
        return True

    def _heartbeat_while_active(self, stop: threading.Event) -> None:
        """Keep the computer online while workspace or agent work blocks the lease loop."""

        while not stop.is_set():
            try:
                self.client.heartbeat(active_run_count=1)
            except httpx.TransportError:
                # The event/command paths surface control-plane outages to the
                # main run. A transient heartbeat failure must not kill useful
                # local work or produce an unhandled daemon-thread exception.
                pass
            except RuntimeClientError as exc:
                if exc.status_code not in {429, 500, 502, 503, 504}:
                    return
            if stop.wait(self._heartbeat_interval_seconds):
                return

    def _execute(self, lease: RuntimeLease) -> None:
        if lease.project is None:
            raise RuntimeClientError("A remote Task Run requires portable project resources")
        can_restore = (
            lease.run.epoch > 1
            and bool(lease.workspaces)
            and all(
                item.computer_id == self.client.identity.computer_id
                for item in lease.workspaces
            )
        )
        prepared = (
            self.workspaces.restore(lease.task.id, lease.project, lease.workspaces)
            if lease.run.workspace_resume_mode == "restore" and can_restore
            else self.workspaces.prepare(lease.task.id, lease.project, lease.task.repository_setup)
        )
        self.client.event(lease, "workspace", {
            "items": [item.model_dump(mode="json") for item in prepared.workspaces],
            "ports": prepared.ports,
        })
        setup_note = self._run_setup(lease, prepared)
        self.client.event(lease, "status", {
            "status": "ready",
            "detail": f"Prepared {len(prepared.workspaces)} project resource(s)",
        })
        engine = self.registry.get(lease.execution.engine_id)
        connector_config_path = write_remote_integration_config(
            self.root / "run-secrets" / f"{lease.run.id}.json",
            RemoteIntegrationConfig(
                server_url=self.client.server_url,
                computer_id=self.client.identity.computer_id,
                run_id=lease.run.id,
                agent_token=lease.agent_token,
                project_context={
                    "project": lease.project.name,
                    "resources": [
                        {"id": item.id, "name": item.name, "kind": item.kind}
                        for item in lease.project.resources
                    ],
                    "linkedSources": [
                        {
                            "provider": item.provider,
                            "kind": item.kind,
                            "url": item.url,
                            "title": item.title,
                        }
                        for item in lease.task.source_contexts
                    ],
                    "connectedTools": [
                        {"provider": item.provider, "label": item.label or item.name}
                        for item in lease.project.connections
                    ],
                },
                capabilities=lease.connector_capabilities,
            ),
        )
        def open_engine(web_search: bool, existing_session_id: str | None) -> EngineSession:
            return engine.open_session(
                cowork_root=str(self.root / "coding"),
                workspace=prepared.primary.workspace_path,
                config=EngineSessionConfig(
                    model=lease.execution.model,
                    permission_mode=lease.execution.permission_mode,
                    reasoning_effort=lease.execution.reasoning_effort,
                    service_tier=lease.execution.service_tier,
                    personality=lease.execution.personality,
                    network_access=lease.execution.network_access,
                    web_search=web_search,
                    additional_dirs=tuple(item.workspace_path for item in prepared.workspaces[1:]),
                    worker_storage_root=str(self.root),
                    managed_workspaces=tuple(item.workspace_path for item in prepared.workspaces),
                    backing_repositories=tuple(item.repository_root for item in prepared.workspaces if item.repository_root),
                    developer_instructions="\n\n".join(
                        item for item in (lease.execution.developer_instructions, setup_note) if item
                    ),
                    session_id=lease.task.id,
                    cowork_root=str(self.root / "coding"),
                    environment=tuple({
                        **lease.execution.environment,
                        **{name: str(value) for name, value in prepared.ports.items()},
                    }.items()),
                    workspace_label=lease.project.name,
                    inference_base_url=self.client.inference_endpoint(lease),
                    inference_api_key=lease.agent_token,
                    mcp_servers=(EngineMcpServer(
                        name="mindshub_code",
                        command=sys.executable,
                        args=("-m", "cowork.coding.remote_integration_mcp", str(connector_config_path)),
                    ),),
                ),
                credentials=EngineCredentials(
                    minds_url=self.client.inference_endpoint(lease),
                    minds_api_key=lease.agent_token,
                ),
                existing_session_id=existing_session_id,
                approval_handler=lambda method, params: self._approval(lease, method, params),
            )

        web_search = lease.execution.web_search
        session = open_engine(web_search, None)
        operations = RuntimeWorkspaceOperations(lease, self.workspaces, prepared, session)
        self._compacting = False
        self._turn_started = False
        self._web_search_postponed_noted = False
        try:
            while True:
                start = self._wait_for_start(lease, operations)
                if start.kind == "release":
                    operations.release()
                    self.client.acknowledge(lease, start, {})
                    # A terminal status clears the fenced lease.  Acknowledge
                    # the release command while ownership is still valid, then
                    # close the run; doing this in the opposite order makes the
                    # worker reject its own acknowledgement and exit.
                    self.client.event(lease, "status", {"status": "completed", "detail": "Workspace released"})
                    return
                reopened: EngineSession | None = None
                # The turn right after a compaction keeps the agent, so a restart can't cut the compaction short.
                if start.drop_web_search and web_search and not self._compacting:
                    current = session

                    def reopen() -> EngineSession:
                        self.client.event(lease, "status", {"status": "running"})
                        return self._reopen_without_web_search(current, open_engine, self._turn_started)

                    try:
                        reopened = operations.reopen_engine(reopen)
                    except (RuntimeClientError, httpx.TransportError):
                        # A lease or transport failure is not a failed reopen.
                        raise
                    except Exception as exc:
                        detail = f"Could not reopen the agent without web search after ZDR came on: {exc}"[:4_000]
                        self.client.acknowledge(lease, start, error=detail)
                        raise RuntimeError(detail) from exc
                    if reopened is None:
                        self._note_web_search_postponed(lease)
                    else:
                        session, web_search = reopened, False
                self._run_turn(lease, session, operations, start, announce=reopened is None)
        finally:
            session.close()
            connector_config_path.unlink(missing_ok=True)

    def _note_web_search_postponed(self, lease: RuntimeLease) -> None:
        """A running terminal keeps the agent, and its web search, until it stops; said once per run."""
        if self._web_search_postponed_noted:
            return
        self._web_search_postponed_noted = True
        logger.info("Kept web search for run %s: ZDR is on but a terminal is running", lease.run.id)
        self._emit_session_event(
            lease,
            "Web search stays on for now",
            "Zero data retention is on, so web search turns off once the task's terminal stops. "
            "Until then, MindsHub drops any searches.",
            {"zdr": "web_search_postponed"},
        )

    @staticmethod
    def _reopen_without_web_search(
        session: EngineSession,
        open_engine: Callable[[bool, str | None], EngineSession],
        has_history: bool,
    ) -> EngineSession:
        """ZDR came on mid-run: reopen the agent without web search on the same thread."""
        thread_id = session.session_id
        session.close()
        try:
            return open_engine(False, thread_id)
        except Exception:
            if has_history or not thread_id:
                raise
            # No turn has run, so there is no history to lose: start a fresh thread.
            return open_engine(False, None)

    def _run_setup(self, lease: RuntimeLease, prepared: PreparedProjectWorkspace) -> str:
        assert lease.project is not None
        results = self.workspaces.run_commands(
            lease.project,
            list(prepared.workspaces),
            "setup",
            prepared.ports,
        )
        for result in results:
            event = CodingEvent(
                type=EventType.command,
                title=result.label,
                text=result.output,
                phase="completed" if result.return_code == 0 else "failed",
                data={
                    "folderId": result.folder_id,
                    "returnCode": result.return_code,
                    "phase": "setup",
                },
            )
            self.client.event(lease, "event", {"event": event.model_dump(mode="json")})
        failed = next((result for result in results if result.return_code != 0), None)
        if failed is None:
            return ""
        return (
            f"MindsHub Code setup note: {failed.label!r} failed in project resource "
            f"{failed.folder_id!r}. Inspect the workspace and recover as part of the task "
            f"when relevant.\nSetup output:\n{failed.output[:8_000]}"
        )

    def _wait_for_start(
        self,
        lease: RuntimeLease,
        operations: RuntimeWorkspaceOperations,
    ) -> RuntimeCommand:
        while True:
            selected: RuntimeCommand | None = None
            for command in self._take_commands(lease):
                if command.kind in {"start", "release"}:
                    if selected is None:
                        selected = command
                    else:
                        self._defer_command(command)
                elif command.kind == "operation":
                    if selected is None:
                        self._complete_operation(lease, operations, command)
                    else:
                        self._defer_command(command)
                elif command.kind in _TURN_COMMANDS:
                    self.client.acknowledge(lease, command, error=_NO_ACTIVE_TURN)
                else:
                    self.client.acknowledge(lease, command, error=_UNSUPPORTED_COMMAND)
            if selected is not None:
                return selected
            self.client.event(lease, "checkpoint", {"waiting": "start", "workspaceReady": True})
            time.sleep(2)

    def _run_turn(
        self,
        lease: RuntimeLease,
        session: EngineSession,
        operations: RuntimeWorkspaceOperations,
        start: RuntimeCommand,
        *,
        announce: bool = True,
    ) -> None:
        if announce:
            self.client.event(lease, "status", {"status": "running"})
        turn_id = self._start_turn(lease, session, start)
        self.client.acknowledge(lease, start)
        if turn_id is not None:
            # A started turn gives the thread history and lets a compaction finish first.
            self._turn_started = True
            self._compacting = False
        if turn_id is None:
            self.client.event(lease, "turn_completed", {"status": "completed"})
            return
        stop = threading.Event()
        cancelled = threading.Event()
        command_thread = threading.Thread(
            target=self._route_commands,
            args=(lease, session, operations, turn_id, stop, cancelled),
            name=f"runtime-commands-{lease.run.id[:8]}",
            daemon=True,
        )
        command_thread.start()
        reported = "completed"
        error_text = ""
        terminal_text = ""
        try:
            for event in session.events(turn_id):
                # The engine ends a turn with a session event naming its status,
                # as a local task reads it.
                if event.type == EventType.session and event.data.get("status"):
                    reported = str(event.data["status"])
                    terminal_text = event.text
                elif event.type == EventType.error and event.text:
                    error_text = event.text
                self.client.event(lease, "event", {"event": event.model_dump(mode="json")})
        finally:
            stop.set()
            command_thread.join(timeout=_COMMAND_ROUTER_JOIN_SECONDS)
        outcome = terminal_status(reported, cancelled.is_set())
        completion: dict[str, str] = {
            # A server older than this worker reads only status and accepts
            # no value but these two, so the real outcome travels beside it.
            "status": "cancelled" if cancelled.is_set() else "completed",
            "outcome": outcome.value,
        }
        if outcome == SessionStatus.failed:
            completion["error"] = (error_text or terminal_text)[:4_000]
        self.client.event(lease, "turn_completed", completion)

    def _start_turn(
        self,
        lease: RuntimeLease,
        session: EngineSession,
        start: RuntimeCommand,
    ) -> str | None:
        command = str(start.payload.get("command") or "")
        goal_action = str(start.payload.get("goal_action") or "")
        objective = start.payload.get("goal_objective")
        goal_objective = str(objective) if objective is not None else None
        if self._run_immediate_command(lease, session, command, goal_action, goal_objective):
            return None
        if command == "goal":
            if goal_action == "set":
                return session.start_goal(goal_objective or "")
            if goal_action == "resume":
                return session.resume_goal()
            goal = session.goal_status() if goal_action == "view" else session.update_goal(goal_action, goal_objective)
            labels = {
                "view": "Goal status",
                "edit": "Goal updated",
                "pause": "Goal paused",
                "clear": "Goal cleared",
            }
            text = goal_status_text(goal) if goal else (
                "No goal is active for this coding task."
                if goal_action == "view"
                else "The task goal has been cleared."
            )
            self._emit_session_event(lease, labels[goal_action], text, {"goal": goal or {}})
            return None
        if command == "review":
            return session.start_review()
        if command == "compact":
            return session.start_compaction()
        return session.start_turn(str(
            start.payload.get("engine_prompt")
            or start.payload.get("prompt")
            or lease.task.prompt
        ))

    def _run_immediate_command(
        self,
        lease: RuntimeLease,
        session: EngineSession,
        command: str,
        goal_action: str,
        goal_objective: str | None,
    ) -> bool:
        if command == "status":
            goal = session.goal_status()
            goal_line = goal_status_text(goal) if goal else "Goal: none"
            self._emit_session_event(
                lease,
                "Task status",
                "\n".join((
                    f"Model: {lease.execution.model}",
                    f"Permissions: {PERMISSION_LABELS[lease.execution.permission_mode]}",
                    f"Network: {'on' if lease.execution.network_access else 'off'}",
                    goal_line,
                )),
                {"command": "status", "goal": goal or {}},
            )
            return True
        if command == "goal" and goal_action in {"view", "edit", "pause", "clear"}:
            goal = session.goal_status() if goal_action == "view" else session.update_goal(
                goal_action,
                goal_objective,
            )
            labels = {
                "view": "Goal status",
                "edit": "Goal updated",
                "pause": "Goal paused",
                "clear": "Goal cleared",
            }
            text = goal_status_text(goal) if goal else (
                "No goal is active for this coding task."
                if goal_action == "view"
                else "The task goal has been cleared."
            )
            self._emit_session_event(lease, labels[goal_action], text, {"command": "goal", "goal": goal or {}})
            return True
        return False

    def _emit_session_event(
        self,
        lease: RuntimeLease,
        title: str,
        text: str,
        data: dict[str, object] | None = None,
    ) -> None:
        event = CodingEvent(
            type=EventType.session,
            title=title,
            text=text,
            phase="completed",
            data=data or {},
        )
        self.client.event(lease, "event", {"event": event.model_dump(mode="json")})

    def _route_commands(
        self,
        lease: RuntimeLease,
        session: EngineSession,
        operations: RuntimeWorkspaceOperations,
        turn_id: str,
        stop: threading.Event,
        cancelled: threading.Event,
    ) -> None:
        while not stop.wait(1):
            try:
                for command in self._take_commands(lease):
                    if stop.is_set():
                        # The turn ended during the poll. Its idle loop owns this claim.
                        self._defer_command(command)
                    else:
                        self._route_command(lease, session, operations, turn_id, cancelled, command)
                if stop.is_set():
                    return
                self.client.event(lease, "checkpoint", {"activeTurn": turn_id})
            except (RuntimeClientError, httpx.TransportError):
                return

    def _route_command(
        self,
        lease: RuntimeLease,
        session: EngineSession,
        operations: RuntimeWorkspaceOperations,
        turn_id: str,
        cancelled: threading.Event,
        command: RuntimeCommand,
    ) -> None:
        if command.kind in {"start", "release"}:
            self._defer_command(command)
            return
        try:
            if command.kind == "steer":
                session.steer(turn_id, str(command.payload.get("prompt") or ""))
            elif command.kind == "agent_command":
                action = str(command.payload.get("goal_action") or "")
                objective = command.payload.get("goal_objective")
                handled = self._run_immediate_command(
                    lease,
                    session,
                    str(command.payload.get("command") or ""),
                    action,
                    str(objective) if objective is not None else None,
                )
                if not handled:
                    self.client.acknowledge(
                        lease,
                        command,
                        error="The command cannot run during an active turn",
                    )
                    return
            elif command.kind == "cancel":
                session.cancel(turn_id)
                cancelled.set()
            elif command.kind == "approve":
                approval_id = str(command.payload.get("approvalId") or "")
                with self._approval_lock:
                    waiter = self._approval_waiters.get(approval_id)
                if waiter is None:
                    self.client.acknowledge(lease, command, error="That approval is no longer pending")
                    return
                waiter[1]["decision"] = str(command.payload.get("decision") or "decline")
                waiter[0].set()
            elif command.kind == "operation":
                self._complete_operation(lease, operations, command)
                return
            else:
                self.client.acknowledge(lease, command, error=_UNSUPPORTED_COMMAND)
                return
        except RuntimeClientError:
            raise
        except Exception as exc:  # noqa: BLE001 - one failed handler must not stop command routing.
            self.client.acknowledge(lease, command, error=str(exc)[:4_000])
            return
        self.client.acknowledge(lease, command)

    def _take_commands(self, lease: RuntimeLease) -> list[RuntimeCommand]:
        with self._pending_lock:
            pending = list(self._pending_commands)
        claimed = self.client.commands(lease)
        with self._pending_lock:
            taken = {command.id for command in pending}
            self._pending_commands = [command for command in self._pending_commands if command.id not in taken]
        merged = {command.id: command for command in pending}
        for command in claimed:
            merged[command.id] = _newer_copy(merged.get(command.id), command)
        return list(merged.values())

    def _defer_command(self, command: RuntimeCommand) -> None:
        with self._pending_lock:
            for index, pending in enumerate(self._pending_commands):
                if pending.id == command.id:
                    self._pending_commands[index] = _newer_copy(pending, command)
                    return
            self._pending_commands.append(command)

    def _complete_operation(
        self,
        lease: RuntimeLease,
        operations: RuntimeWorkspaceOperations,
        command: RuntimeCommand,
    ) -> None:
        result, error = operations.execute(command)
        self.client.acknowledge(lease, command, result, error)

    def _approval(self, lease: RuntimeLease, method: str, params: dict[str, Any] | None) -> dict[str, Any]:
        # Structured questions currently belong to local task control. Never
        # misrepresent an unsupported question as a remote security approval.
        if method == "item/tool/requestUserInput":
            return unavailable_answers(params, CLOUD_QUESTION_ANSWER)
        if method == MCP_ELICITATION_METHOD and not is_mcp_tool_approval(params):
            return engine_reply(method, "decline")
        if lease.execution.permission_mode == PermissionMode.read_only:
            # Codex runs an accepted request outside the read-only sandbox,
            # so a Read only task declines without offering a card.
            refusal = read_only_refusal(ApprovalBroker.describe(method, params))
            self.client.event(lease, "event", {"event": refusal.model_dump(mode="json")})
            return engine_reply(method, "decline", params)
        approval_id = f"approval-{lease.run.id}-{uuid.uuid4()}"
        resolved = threading.Event()
        decision: dict[str, str] = {}
        with self._approval_lock:
            self._approval_waiters[approval_id] = (resolved, decision)
        try:
            self.client.event(lease, "status", {"status": "awaiting_approval"})
            self.client.event(lease, "approval", {
                "approvalId": approval_id,
                "method": method,
                "params": params or {},
            })
            deadline = time.monotonic() + self._approval_timeout_seconds
            while time.monotonic() < deadline:
                if resolved.wait(timeout=5):
                    self.client.event(lease, "status", {"status": "running"})
                    approved = decision.get("decision") in {
                        ApprovalDecision.approve_once, ApprovalDecision.approve_session,
                    }
                    return engine_reply(method, "accept" if approved else "decline", params)
                self.client.event(lease, "checkpoint", {"waitingForApproval": approval_id})
            # The engine will continue after receiving the decline. Persist
            # that transition before returning so the control plane and UI do
            # not remain indefinitely stuck in awaiting_approval.
            self.client.event(lease, "status", {"status": "running"})
            return engine_reply(method, "decline", params)
        finally:
            with self._approval_lock:
                self._approval_waiters.pop(approval_id, None)


def _newer_copy(older: RuntimeCommand | None, newer: RuntimeCommand) -> RuntimeCommand:
    """A redelivered command, keeping a ZDR web search drop either claim carried."""
    if older is None or newer.drop_web_search or not older.drop_web_search:
        return newer
    return newer.model_copy(update={"drop_web_search": True})


def main() -> None:
    parser = argparse.ArgumentParser(description="Connect this computer to MindsHub Code")
    parser.add_argument("--server", default=os.environ.get("COWORK_RUNTIME_SERVER", ""))
    parser.add_argument("--code", default=os.environ.get("COWORK_RUNTIME_REGISTRATION_TOKEN", ""))
    parser.add_argument("--name", default=os.environ.get("COWORK_RUNTIME_NAME", platform.node() or "Code runtime"))
    parser.add_argument("--root", default=os.environ.get("COWORK_RUNTIME_ROOT", "~/.mindshub-code"))
    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()
    stored = load_runtime_identity(root)
    server_url = str(args.server).strip()
    if not server_url and stored:
        server_url = stored.server_url
    registration_token = str(args.code).strip()
    if registration_token:
        if not server_url:
            raise SystemExit("--server is required when connecting a computer")
        client = RemoteRuntimeClient.register(server_url, registration_token, str(args.name).strip())
        save_runtime_identity(root, server_url, client.identity)
    elif stored:
        client = RemoteRuntimeClient(server_url or stored.server_url, stored.identity)
    else:
        raise SystemExit("Connect this computer from Settings → Code → Computers first")
    runtime = CodeOnlyRuntime(root, client)
    try:
        run_runtime_forever(runtime)
    finally:
        client.close()


if __name__ == "__main__":
    main()
