from __future__ import annotations

import threading
import uuid
from collections.abc import Callable
from functools import partial

from cowork.coding.approvals import MCP_ELICITATION_METHOD, PERMISSIONS_METHOD, ApprovalBroker
from cowork.coding.commands import CommandIntent
from cowork.coding.connector_capabilities import ConnectorCapability
from cowork.coding.context import (
    BUDGET_MODEL_PATTERN,
    BUDGET_PERIOD_ADJECTIVES,
    BUDGET_SCOPE_PATTERN,
    is_context_exhaustion_error,
)
from cowork.coding.contracts import (
    CodingEvent,
    CodingSession,
    EventType,
    InputReference,
    PendingApproval,
    SessionStatus,
    TaskWorkspace,
    local_only_reason,
)
from cowork.coding.control_models import (
    RecoveryPlan,
    RunStatus,
    RuntimeCommand,
    RuntimeEvent,
    TaskResourceScope,
    TaskRun,
)
from cowork.coding.control_service import ControlPlaneService
from cowork.coding.project_service import CodeProjectService
from cowork.coding.redaction import redact_text
from cowork.coding.runtime_protocol import CHECK_POLICY_OPERATIONS, UNSUPPORTED_OPERATION, RuntimeExecutionConfig, RuntimeLease
from cowork.coding.session_factory import CodingSessionFactory
from cowork.coding.store import CodingStore
from cowork.services.skills import CodeSkillService


class RemoteExecutionCoordinator:
    """Project remote-runtime state into the existing desktop task read model."""

    def __init__(
        self,
        control: ControlPlaneService,
        store: CodingStore,
        projects: CodeProjectService,
        get_session: Callable[[str], CodingSession],
        session_factory: CodingSessionFactory,
    ) -> None:
        self.control = control
        self.store = store
        self.projects = projects
        self.get_session = get_session
        self.session_factory = session_factory

    def is_remote(self, session: CodingSession) -> bool:
        return bool(session.computer_id and session.computer_id != self.control.local_computer.id)

    def accept_event(self, event: RuntimeEvent) -> TaskRun:
        run = self.control.accept_event(event, self._applier(event))
        if event.kind == "turn_completed" and run.status == RunStatus.ready and self._turn_outcome(event) == "completed":
            latest = self.store.load_session(run.task_id)
            if latest.queued_instructions:
                self.start_next_queued(latest)
        return run

    def _applier(self, event: RuntimeEvent) -> Callable[[TaskRun], None] | None:
        """Choose the read-model side effects that must land together with the event's sequence."""

        if event.kind == "checkpoint":
            # Checkpoints are protocol heartbeats, not user-visible activity.  A
            # remote worker sends them while an already-completed task waits for
            # a follow-up command; projecting each one into the task timeline
            # both floods the UI and makes the completed task appear to become
            # "ready" again every polling interval.  The control plane stores
            # the checkpoint and renews the fenced lease, so no read-model
            # mutation is required here.
            return None
        if event.kind == "workspace":
            return partial(self._accept_workspace, event=event)
        if event.kind == "turn_completed":
            return partial(self._accept_turn_completed, event=event)
        return partial(self._accept_update, event=event)

    def _accept_update(self, run: TaskRun, event: RuntimeEvent) -> None:
        pending_approval, coding_event = self._coding_event(run, event)
        coding_event.source_event_id = event.id

        def update(current: CodingSession) -> None:
            current.status = _SESSION_STATUS[run.status]
            current.runtime_epoch = run.epoch
            current.last_error = run.last_error
            current.pending_approval = pending_approval
            if run.status == RunStatus.awaiting_approval:
                current.status = SessionStatus.awaiting_approval
            current.workspace_warning = (
                "The computer stopped responding. Reopen this task when it is available."
                if run.status == RunStatus.recovering
                else None
            )

        self.store.append_event(run.task_id, coding_event, update)
        if run.status in {RunStatus.completed, RunStatus.cancelled, RunStatus.failed}:
            self.control.release_workspaces(run.id)
            self.control.revoke_connector_grants(run.id)

    def acknowledge_command(
        self,
        run_id: str,
        command_id: str,
        computer_id: str,
        lease_id: str,
        epoch: int,
        result: dict[str, object] | None = None,
        error: str | None = None,
    ) -> RuntimeCommand:
        """Record a worker's acknowledgement and tell the session how its command fared.

        Operation results are consumed synchronously by ``operation`` and are
        not user-visible commands, so they never produce a timeline entry.
        """

        command, first_ack = self.control.acknowledge_command(
            run_id, command_id, computer_id, lease_id, epoch, result, error,
        )
        if not first_ack or command.kind == "operation":
            return command
        if command.error is None and command.kind not in _REPORTED_SUCCESSES:
            return command
        label = _COMMAND_LABELS.get(command.kind, command.kind.replace("_", " ").capitalize())
        self.store.append_event(
            self.control.store.get_run(run_id).task_id,
            CodingEvent(
                type=EventType.command_result,
                title=f"{label} {'rejected' if command.error else 'accepted'}",
                text=command.error or "",
                phase="failed" if command.error else "completed",
                data={"command": command.kind, "commandId": command.id},
            ),
        )
        return command

    def queue_turn(
        self,
        session: CodingSession,
        prompt: str,
        attachments: list[InputReference] | tuple[InputReference, ...],
        intent: CommandIntent,
    ) -> CodingSession:
        if not session.run_id:
            raise RuntimeError("Remote task is missing its Task Run")
        if attachments:
            raise RuntimeError("File attachments are not portable to another computer yet")
        command = self.control.queue_command(
            session.run_id,
            "start",
            intent.runtime_payload(prompt),
            f"turn-{uuid.uuid4().hex}",
        )
        self.store.append_event(
            session.id,
            CodingEvent(
                type=EventType.user_message,
                title="You",
                text=prompt,
                phase="pending",
                data={"commandId": command.id, "computerId": session.computer_id},
            ),
            lambda current: setattr(current, "workspace_warning", "Waiting for the selected computer"),
        )
        return self.get_session(session.id)

    def start_next_queued(self, session: CodingSession) -> CodingSession:
        if not session.queued_instructions:
            return self.get_session(session.id)
        instruction = session.queued_instructions[0]
        if instruction.attachments:
            raise RuntimeError("Queued file attachments cannot move to another computer yet")
        if not session.run_id:
            raise RuntimeError("Remote task is missing its Task Run")
        run = self.control.store.get_run(session.run_id)
        if run.status != RunStatus.ready:
            raise RuntimeError("Wait for the active turn to finish before resuming queued work")
        command = self.control.queue_command(
            session.run_id,
            "start",
            CommandIntent.parse(instruction.prompt).runtime_payload(instruction.prompt),
            f"queued-turn-{instruction.id}",
        )

        def update(current: CodingSession) -> None:
            current.queued_instructions = [
                item for item in current.queued_instructions if item.id != instruction.id
            ]
            current.workspace_warning = "Starting queued work"

        self.store.append_event(
            session.id,
            CodingEvent(
                type=EventType.session,
                title="Starting queued instruction",
                text=instruction.prompt,
                phase="pending",
                data={"queueId": instruction.id, "commandId": command.id},
            ),
            update,
        )
        return self.get_session(session.id)

    def _missing_local_workspace(self, session: CodingSession) -> bool:
        return session.computer_id == self.control.local_computer.id and not session.workspace_path

    def recovery_plan(self, session_id: str) -> RecoveryPlan:
        session = self.get_session(session_id)
        if not session.run_id:
            raise RuntimeError("This task does not have a recoverable run")
        plan = self.control.recovery_plan(session.run_id)
        if session.runs_only_here:
            # An older server may already have assigned this run to a worker.
            # Only an existing workspace on this computer can reopen it.
            plan.options = [
                option for option in plan.options
                if option.computer.id == self.control.local_computer.id and option.mode == "restore"
            ]
        if self._missing_local_workspace(session):
            # A portable task can still be recreated from Git on another computer.
            plan.options = [option for option in plan.options if option.mode == "recreate"]
            if plan.options:
                plan.options[0].recommended = True
        return plan

    def recover(
        self,
        session_id: str,
        computer_id: str | None = None,
        *,
        allow_recreate: bool = False,
        code_skills: CodeSkillService | None = None,
    ) -> CodingSession:
        session = self.get_session(session_id)
        if not session.run_id or not session.task_id:
            raise RuntimeError("This task does not have a recoverable run")
        run = self.control.store.get_run(session.run_id)
        if run.status not in {RunStatus.interrupted, RunStatus.failed, RunStatus.recovering}:
            raise RuntimeError("This task does not need to be restored")
        local_id = self.control.local_computer.id
        if session.runs_only_here and (run.computer_id != local_id or computer_id not in {None, local_id}):
            raise RuntimeError(f"{local_only_reason(session.task_mode)} can only reopen its original workspace on this computer")
        refresh_agent_session = (
            is_context_exhaustion_error(session.last_error)
            or is_context_exhaustion_error(run.last_error)
        )
        task = self.control.store.get_task(session.task_id)
        project = task.execution_project
        if project is None and task.project_id:
            project = self.projects.get(task.project_id)
        eligible = self.control.eligible_computers(
            project,
            TaskResourceScope(all_project_resources=True) if task.execution_project else task.resource_scope,
            session.engine_id,
        )
        target = computer_id or run.computer_id
        if not any(item.id == target for item in eligible):
            if not session.runs_only_here and computer_id is None and len(eligible) == 1:
                target = eligible[0].id
            else:
                raise RuntimeError("The selected computer is unavailable to restore this task")
        if self._missing_local_workspace(session):
            if target == run.computer_id:
                raise RuntimeError("This task has no prepared workspace to restore. Start a new task.")
            if allow_recreate and task.repository_setup is None and task.execution_project is not None:
                # Preparation never populated this session. Persist the same scoped
                # settings as a new remote task before the worker can claim it.
                settings = self.session_factory.remote_settings(
                    session.id, task.execution_project, session.source_contexts, code_skills,
                )
                self.store.update_session(session.id, settings.apply)
        recovered = self.control.recover_run(run.id, target, allow_recreate=allow_recreate)

        def mark_restored(current: CodingSession) -> None:
            current.computer_id = recovered.computer_id
            current.runtime_epoch = recovered.epoch
            current.status = SessionStatus.ready
            current.pending_approval = None
            current.last_error = None
            current.workspace_warning = None
            if refresh_agent_session:
                current.engine_session_id = None

        if refresh_agent_session:
            self.store.append_event(
                session.id,
                CodingEvent(
                    type=EventType.session,
                    title="Agent context refreshed",
                    text=(
                        "A fresh agent session is ready because the previous one reached its context limit. "
                        "Your task history, workspace, and changes are preserved."
                    ),
                    phase="completed",
                ),
                mark_restored,
            )
        else:
            self.store.update_session(session.id, mark_restored)

        restored = self.get_session(session_id)
        if recovered.computer_id == self.control.local_computer.id:
            # No worker leases local runs. Complete their recovery transition
            # synchronously so the renderer can accept the next instruction.
            self.control.sync_session(restored)
        return self.get_session(session_id)

    def operation(
        self,
        session: CodingSession,
        operation: str,
        payload: dict[str, object] | None = None,
        *,
        timeout: float = 20.0,
        stop: threading.Event | None = None,
    ) -> dict[str, object]:
        """Run one operation on the task's computer and return its result.

        Raises ``WaitStopped`` when ``stop`` is set before the reply arrives.
        """
        if not session.run_id:
            raise RuntimeError("Remote task is missing its Task Run")
        run = self.control.store.get_run(session.run_id)
        if run.status in {RunStatus.completed, RunStatus.cancelled, RunStatus.failed}:
            raise RuntimeError("The task execution workspace is no longer available")
        if operation in CHECK_POLICY_OPERATIONS:
            # The user can narrow task permissions while a worker holds its lease.
            payload = {
                **(payload or {}),
                "permission_mode": session.effective_permission_mode.value,
                "network_access": session.network_access,
            }
        command = self.control.queue_command(
            session.run_id,
            "operation",
            {**(payload or {}), "operation": CHECK_POLICY_OPERATIONS.get(operation, operation)},
            f"operation-{operation}-{uuid.uuid4().hex}",
        )
        completed = self.control.wait_for_command(session.run_id, command.id, timeout, stop=stop)
        if operation in CHECK_POLICY_OPERATIONS and completed.error == UNSUPPORTED_OPERATION:
            raise RuntimeError("Update Cowork on the selected execution computer before validating or committing this task")
        if completed.error:
            raise RuntimeError(redact_text(completed.error)[:4_000])
        return completed.result or {}

    def release_workspace(self, session: CodingSession) -> None:
        if not session.run_id:
            return
        run = self.control.store.get_run(session.run_id)
        if run.status in {RunStatus.completed, RunStatus.cancelled, RunStatus.failed}:
            return
        command = self.control.queue_command(
            run.id,
            "release",
            {},
            f"release-{run.epoch}",
        )
        try:
            self.control.wait_for_command(run.id, command.id, timeout=5)
        except RuntimeError as exc:
            raise RuntimeError(
                "The selected computer did not release this task workspace; retry when it is online"
            ) from exc

    @staticmethod
    def require_idle(session: CodingSession, action: str) -> None:
        if session.run_status in {"running", "awaiting_approval", "preparing"}:
            raise RuntimeError(f"Wait for the remote agent before {action}")

    def connector_capabilities(self, session: CodingSession) -> list[ConnectorCapability]:
        """Issue exact, short-lived connector authority for one leased run."""

        if not session.run_id or not session.task_id:
            return []
        task = self.control.store.get_task(session.task_id)
        project = task.execution_project
        if project is None:
            return []
        self.control.revoke_connector_grants(session.run_id)
        capabilities: list[ConnectorCapability] = []
        issued: set[tuple[str, str, str, tuple[str, ...]]] = set()

        def connection_name(provider: str, requested: str | None) -> str | None:
            if requested:
                return requested
            matches = [item.name for item in project.connections if item.provider == provider]
            return matches[0] if len(matches) == 1 else None

        def issue(
            provider: str,
            requested_connection: str | None,
            url: str,
            actions: list[str],
        ) -> None:
            selected = connection_name(provider, requested_connection)
            if provider not in {"github", "linear"} or not selected or not url:
                return
            normalized_actions = tuple(dict.fromkeys(actions))
            key = (provider, selected, url, normalized_actions)
            if key in issued:
                return
            issued.add(key)
            constraints = {"url": url}
            if "pull_request_status" in normalized_actions:
                constraints["target_url"] = url
            grant, token = self.control.issue_connector_grant(
                session.run_id,
                provider,
                selected,
                list(normalized_actions),
                constraints,
            )
            capabilities.append(ConnectorCapability(
                id=grant.id,
                provider=provider,
                token=token,
                actions=list(normalized_actions),
                resource_constraints=grant.resource_constraints,
                expires_at=grant.expires_at,
            ))

        for source in session.source_contexts:
            actions = ["read_source"]
            if source.provider == "github" and source.kind == "pull_request":
                actions.append("pull_request_status")
            issue(source.provider, source.connection_name, source.url, actions)
        for delivery in session.deliveries:
            if delivery.provider == "github" and delivery.external_url:
                issue("github", delivery.connection_name, delivery.external_url, ["pull_request_status"])
        return capabilities

    def acquire_lease(self, computer_id: str) -> RuntimeLease | None:
        """Lease one portable task and freeze its complete execution contract.

        Keeping this assembly below the HTTP layer makes the same lifecycle
        usable by the API, in-process verification, and future transports.
        """
        acquired = self.control.acquire_lease(computer_id)
        if acquired is None:
            return None
        run, lease_id = acquired
        session = self.store.load_session(run.task_id)
        if session.runs_only_here:
            # A previous server could already have queued this run for a
            # worker. Close that assignment before issuing an engine lease.
            self.control.set_run_status(
                run.id, RunStatus.failed, error=f"{local_only_reason(session.task_mode)} requires a workspace on this computer.",
            )
            return None
        task = self.control.store.get_task(run.task_id)
        runtime_project = self.control.runtime_project_for_task(task, computer_id)
        # One-time compatibility for tasks created before immutable execution
        # snapshots. Once leased, recovery no longer depends on live Project
        # metadata.
        if runtime_project is None and task.project_id:
            project = self.projects.get(task.project_id)
            scoped_resources = self.control.scoped_resources(project, task.resource_scope)
            runtime_project = self.control.runtime_project(project, task.resource_scope, computer_id)
            task.execution_project = self.control.execution_project_snapshot(project, scoped_resources)
            self.control.store.save_task(task)
        return RuntimeLease(
            task=task,
            run=run,
            lease_id=lease_id,
            agent_token=self.control.issue_run_token(run.id),
            project=runtime_project,
            execution=RuntimeExecutionConfig(
                engine_id=session.engine_id,
                model=session.model,
                permission_mode=session.effective_permission_mode,
                reasoning_effort=session.reasoning_effort,
                service_tier=session.service_tier,
                personality=session.personality,
                network_access=session.network_access,
                web_search=session.web_search,
                developer_instructions=session.developer_instructions,
                environment=session.environment,
            ),
            connector_capabilities=self.connector_capabilities(session),
            workspaces=self.control.store.list_workspaces(run.id),
        )

    def _accept_workspace(self, run: TaskRun, event: RuntimeEvent) -> None:
        raw_items = event.payload.get("items")
        if not isinstance(raw_items, list) or not raw_items:
            raise ValueError("Runtime workspace publication is empty")
        workspaces = [TaskWorkspace.model_validate(item) for item in raw_items]
        expected = {item.resource_id for item in self.control.store.list_workspaces(run.id)}
        received = {item.folder_id for item in workspaces}
        if received != expected:
            raise ValueError("Runtime workspace publication does not match the task resource scope")
        raw_ports = event.payload.get("ports")
        ports = {
            str(name): int(value)
            for name, value in raw_ports.items()
            if isinstance(name, str) and isinstance(value, int)
        } if isinstance(raw_ports, dict) else {}
        self.control.attach_prepared_workspaces(run.id, workspaces)
        primary = workspaces[0]

        def update(current: CodingSession) -> None:
            current.source_path = primary.source_path
            current.workspace_path = primary.workspace_path
            current.workspace_kind = primary.workspace_kind
            current.workspaces = workspaces
            current.repository_root = primary.repository_root
            current.base_revision = primary.base_revision
            current.source_dirty = primary.source_dirty
            current.allocated_ports = ports
            current.workspace_warning = None

        self.store.append_event(
            run.task_id,
            CodingEvent(
                type=EventType.session,
                title="Workspace prepared",
                text=f"{len(workspaces)} resource{'s' if len(workspaces) != 1 else ''} ready",
                phase="completed",
                source_event_id=event.id,
                data={"computerId": run.computer_id, "runId": run.id},
            ),
            update,
        )

    def _accept_turn_completed(self, run: TaskRun, event: RuntimeEvent) -> None:
        outcome = self._turn_outcome(event)
        failed = outcome == "failed"
        message = redact_text(str(event.payload.get("error") or "")).strip()[:4_000] or "The coding agent failed."

        def update(current: CodingSession) -> None:
            current.status = SessionStatus(outcome)
            current.active_turn_id = None
            current.pending_approval = None
            current.workspace_warning = None
            current.last_error = message if failed else None

        self.store.append_event(
            run.task_id,
            CodingEvent(
                type=EventType.error if failed else EventType.session,
                title={"cancelled": "Stopped", "failed": "Coding agent failed"}.get(outcome, "Completed"),
                text=message if failed else "The task workspace remains available for review and follow-up.",
                phase="failed" if failed else "completed",
                source_event_id=event.id,
                data={"computerId": run.computer_id, "runId": run.id},
            ),
            update,
        )

    @staticmethod
    def _turn_outcome(event: RuntimeEvent) -> str:
        status = str(event.payload.get("status") or "completed")
        if status not in {"completed", "cancelled"}:
            raise ValueError("Runtime turn completion status is invalid")
        # A worker that reports how the turn really ended puts it here. Older
        # workers send only status, which never says failed.
        outcome = event.payload.get("outcome")
        return "failed" if status == "completed" and outcome == "failed" else status

    @staticmethod
    def _coding_event(run: TaskRun, event: RuntimeEvent) -> tuple[PendingApproval | None, CodingEvent]:
        pending: PendingApproval | None = None
        if event.kind == "approval":
            parameters = event.payload.get("params")
            data = parameters if isinstance(parameters, dict) else {}
            method = str(event.payload.get("method") or "runtime")
            approval_id = str(event.payload.get("approvalId") or "")
            if method in {MCP_ELICITATION_METHOD, PERMISSIONS_METHOD} or "fileChange" in method:
                # An approved tool call runs the tool, an approved permission ask widens
                # the sandbox, and a file change names its item and the folder it asks
                # to write under, so the card says which, as a local card does.
                pending = ApprovalBroker.describe(method, data).model_copy(update={"id": approval_id})
            else:
                # Always allow is offered only with the words it keeps, shown whole.
                rule = data.get("sessionRule")
                session_rule = rule if isinstance(rule, str) and rule.strip() and redact_text(rule) == rule else None
                pending = PendingApproval(
                    id=approval_id,
                    method=method,
                    kind=str(data.get("kind") or "command"),
                    title=redact_text(str(data.get("title") or "Approve agent action"))[:512],
                    detail=redact_text(str(
                        data.get("reason") or data.get("command") or "The agent needs your approval."
                    ))[:8_192],
                    cwd=redact_text(str(data.get("cwd")))[:32_768] if data.get("cwd") else None,
                    risk=str(data.get("risk") or "review"),
                    scope=str(data.get("scope") or "once"),
                    allow_session=bool(data.get("allowSession")) and session_rule is not None,
                    session_rule=session_rule if data.get("allowSession") else None,
                )
            return pending, CodingEvent(
                type=EventType.approval,
                title=pending.title,
                text=pending.detail,
                phase="pending",
                data={
                    "approvalId": pending.id,
                    "kind": pending.kind,
                    "cwd": pending.cwd,
                    "risk": pending.risk,
                    "scope": pending.scope,
                    "allowSession": pending.allow_session,
                    "sessionRule": pending.session_rule,
                },
            )
        if event.kind == "event":
            raw = event.payload.get("event")
            return None, CodingEvent.model_validate(raw) if isinstance(raw, dict) else CodingEvent(
                type=EventType.session,
                title="Remote task update",
                text=str(event.payload.get("detail") or "The task reported progress."),
                phase="pending",
            )
        title = _STATUS_TITLES.get(run.status, "Task updated")
        failure = {
            key: redact_text(str(event.payload[key]))[:4_000]
            for key in ("code", "detail", "model")
            if run.status == RunStatus.failed and event.payload.get(key)
        }
        # A budget stop's scope and period ride along like a local run's, so the app can name them.
        if failure.get("code") == "budget_exceeded":
            scope, period = event.payload.get("budget_scope"), event.payload.get("budget_period")
            if isinstance(scope, str) and BUDGET_SCOPE_PATTERN.fullmatch(scope):
                failure["budget_scope"] = scope
            if isinstance(period, str) and period in BUDGET_PERIOD_ADJECTIVES:
                failure["budget_period"] = period
            budget_model = event.payload.get("budget_model")
            if isinstance(budget_model, str) and BUDGET_MODEL_PATTERN.fullmatch(budget_model):
                failure["budget_model"] = budget_model
        return None, CodingEvent(
            type=EventType.error if run.status == RunStatus.failed else EventType.session,
            title=title,
            text=redact_text(str(event.payload.get("message") or event.payload.get("detail") or run.last_error or "")),
            phase=(
                "failed" if run.status in {RunStatus.failed, RunStatus.interrupted}
                else "completed" if run.status in {RunStatus.completed, RunStatus.cancelled}
                else "pending"
            ),
            data={"computerId": run.computer_id, "runId": run.id, "runStatus": run.status.value, **failure},
        )


_SESSION_STATUS = {
    RunStatus.queued: SessionStatus.ready,
    RunStatus.preparing: SessionStatus.ready,
    RunStatus.ready: SessionStatus.ready,
    RunStatus.running: SessionStatus.running,
    RunStatus.awaiting_approval: SessionStatus.awaiting_approval,
    RunStatus.completed: SessionStatus.completed,
    RunStatus.cancelled: SessionStatus.cancelled,
    RunStatus.interrupted: SessionStatus.interrupted,
    RunStatus.failed: SessionStatus.failed,
    RunStatus.recovering: SessionStatus.interrupted,
}

_REPORTED_SUCCESSES = frozenset({"steer", "cancel", "approve"})

_COMMAND_LABELS = {
    "start": "Turn",
    "steer": "Steer",
    "agent_command": "Command",
    "approve": "Approval",
    "cancel": "Cancel",
    "release": "Release",
}

_STATUS_TITLES = {
    RunStatus.preparing: "Preparing task",
    RunStatus.ready: "Workspace ready",
    RunStatus.running: "Agent started",
    RunStatus.awaiting_approval: "Your approval is needed",
    RunStatus.completed: "Completed",
    RunStatus.cancelled: "Cancelled",
    RunStatus.interrupted: "Computer disconnected",
    RunStatus.failed: "Task failed",
    RunStatus.recovering: "Ready to resume",
}
