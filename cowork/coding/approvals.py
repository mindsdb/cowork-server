from __future__ import annotations

import logging
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field
from time import monotonic
from typing import Literal

from cowork.coding.command_approvals import command_rule
from cowork.coding.contracts import ApprovalDecision, CodingEvent, EventType, PendingApproval
from cowork.coding.input_request import InputRequest
from cowork.coding.redaction import redact_text


logger = logging.getLogger(__name__)
ApprovalOutcome = ApprovalDecision | Literal["expired", "withdrawn", "failed"]
ApprovalRequest = InputRequest[dict[str, str]]


@dataclass
class _Waiter:
    session_id: str
    pending: PendingApproval
    command_grant: str | None
    withdrawn: threading.Event | None
    future: Future[dict[str, str]] = field(default_factory=Future)
    lock: threading.RLock = field(default_factory=threading.RLock)
    timer: threading.Timer | None = None
    deadline: float = float("inf")
    closed: bool = False


class ApprovalBroker:
    """Own one visible approval per task until it is answered, cancelled, or expires."""

    def __init__(
        self,
        on_open: Callable[[str, PendingApproval], None],
        on_close: Callable[[str, PendingApproval, ApprovalOutcome, str | None], None],
        get_command_grants: Callable[[str], list[str]],
        is_read_only: Callable[[str], bool] = lambda _session_id: False,
        on_refuse: Callable[[str, PendingApproval], None] = lambda _session_id, _pending: None,
        *,
        timeout: float = 60 * 60,
    ) -> None:
        self._on_open = on_open
        self._on_close = on_close
        self._get_command_grants = get_command_grants
        self._is_read_only = is_read_only
        self._on_refuse = on_refuse
        self._timeout = timeout
        self._lock = threading.RLock()
        self._waiters: dict[str, _Waiter] = {}

    def request(self, session_id: str, method: str, params: dict | None) -> dict[str, str]:
        return self.begin_request(session_id, method, params).future.result()

    def begin_request(
        self, session_id: str, method: str, params: dict | None, *, withdrawn: threading.Event | None = None,
    ) -> ApprovalRequest:
        if withdrawn is not None and withdrawn.is_set():
            return InputRequest.answered(result={"decision": "decline"})
        pending = self._describe(method, params or {})
        if self._is_read_only(session_id):
            # Under on-request, Codex runs an accepted request outside the
            # read-only sandbox, so no answer on a card can keep Read only.
            # Decline before any card or remembered grant is consulted.
            self._on_refuse(session_id, pending)
            return InputRequest.answered(result={"decision": "decline"})
        rule = command_rule(method, params or {})
        waiter = _Waiter(
            session_id=session_id, pending=pending,
            command_grant=rule.grant if rule else None, withdrawn=withdrawn,
        )
        # A concurrent cancel must see the open before it can persist a close.
        # Other tasks can publish and settle their approvals independently.
        with waiter.lock:
            with self._lock:
                if session_id in self._waiters:
                    return InputRequest.answered(result={"decision": "decline"})
                if rule and rule.matches(self._get_command_grants(session_id)):
                    return InputRequest.answered(result={"decision": "accept"})
                self._waiters[session_id] = waiter
            try:
                self._on_open(session_id, pending)
            except Exception:
                waiter.closed = True
                with self._lock:
                    if self._waiters.get(session_id) is waiter:
                        del self._waiters[session_id]
                raise
            if not waiter.closed:
                waiter.deadline = monotonic() + self._timeout
                waiter.timer = threading.Timer(self._timeout, self._expire, args=(waiter,))
                waiter.timer.daemon = True
                try:
                    waiter.timer.start()
                except Exception:
                    self._finish(waiter=waiter, outcome="failed")
                    raise

        def withdraw() -> None:
            self._finish(waiter=waiter, outcome="withdrawn")

        return InputRequest(future=waiter.future, abandon=withdraw, withdraw=withdraw)

    def resolve(self, session_id: str, approval_id: str, decision: ApprovalDecision) -> PendingApproval:
        with self._lock:
            waiter = self._waiters.get(session_id)
        if waiter is None or waiter.pending.id != approval_id:
            raise KeyError("approval is no longer pending")
        if self._finish(waiter=waiter, outcome=decision) != decision:
            raise KeyError("approval is no longer pending")
        return waiter.pending

    def _finish(self, *, waiter: _Waiter, outcome: ApprovalOutcome) -> ApprovalOutcome | None:
        with waiter.lock:
            if waiter.closed:
                return None
            waiter.closed = True
            if waiter.timer is not None:
                waiter.timer.cancel()
            # The reader marks withdrawal immediately, even when the worker is
            # still persisting the card and cannot close it yet.
            if waiter.withdrawn is not None and waiter.withdrawn.is_set():
                outcome = "withdrawn"
            elif isinstance(outcome, ApprovalDecision) and monotonic() >= waiter.deadline:
                outcome = "expired"
        reply = "decline"
        try:
            # Winning the race reserves the decision. Only a successful save
            # authorizes the action, even if the deadline passes during I/O.
            self._on_close(
                waiter.session_id, waiter.pending, outcome,
                waiter.command_grant if outcome == ApprovalDecision.approve_session else None,
            )
            if outcome in (ApprovalDecision.approve_once, ApprovalDecision.approve_session):
                reply = "accept"
        finally:
            with self._lock:
                del self._waiters[waiter.session_id]
            waiter.future.set_result({"decision": reply})
        return outcome

    def _expire(self, waiter: _Waiter) -> None:
        try:
            self._finish(waiter=waiter, outcome="expired")
        except Exception:
            logger.exception("Could not record expired approval %s in task %s", waiter.pending.id, waiter.session_id)

    def cancel_session(self, session_id: str, *, shutdown: bool = False) -> None:
        with self._lock:
            waiter = self._waiters.get(session_id)
        if waiter is not None:
            self._finish(waiter=waiter, outcome="withdrawn" if shutdown else ApprovalDecision.deny)

    @staticmethod
    def describe(method: str, params: dict | None) -> PendingApproval:
        return ApprovalBroker._describe(method, params or {})

    @staticmethod
    def _describe(method: str, params: dict) -> PendingApproval:
        kind = "elevated_action"
        title = "Approve elevated action"
        risk = "This action requires access beyond the task's normal workspace policy."
        detail = "Codex requested elevated access."
        cwd = ApprovalBroker._string(params.get("cwd") or params.get("workingDirectory"))
        allow_session = False

        if "commandExecution" in method:
            kind = "command"
            title = "Run command"
            command = params.get("command") or params.get("commands") or params.get("reason")
            detail = ApprovalBroker._string(command) or "Codex requested permission to run a command."
            risk = "The command may modify files, start processes, or access resources outside the task sandbox."
            allow_session = command_rule(method, params) is not None
        elif "fileChange" in method:
            kind = "file_change"
            title = "Modify protected files"
            detail = ApprovalBroker._string(params.get("reason")) or "Codex requested a file change outside its normal write policy."
            risk = "This change may write outside the managed task worktree or alter protected files."
        elif "network" in method.lower() or "permission" in method.lower():
            kind = "network_or_permission"
            title = "Grant additional access"
            detail = ApprovalBroker._string(params.get("reason") or params.get("permissions")) or detail
            risk = "This may access the network or expand the agent's permissions."

        return PendingApproval(
            id=str(uuid.uuid4()),
            method=method[:256],
            kind=kind,
            title=title,
            detail=redact_text(detail)[:8_192],
            cwd=redact_text(cwd)[:32_768] if cwd else None,
            risk=risk,
            scope="This task only",
            allow_session=allow_session,
        )

    @staticmethod
    def _string(value: object) -> str:
        if isinstance(value, str):
            return value
        if isinstance(value, list):
            return "\n".join(str(item) for item in value[:20])
        if isinstance(value, dict):
            return ", ".join(f"{key}: {val}" for key, val in list(value.items())[:20])
        return ""


def read_only_refusal(pending: PendingApproval) -> CodingEvent:
    """Tell the person a request was declined because the task is Read only."""
    return CodingEvent(
        type=EventType.command_result,
        title="Declined: this task is Read only",
        text=f"Cowork declined the agent's request ({pending.title}). Switch the task to Ask for approval to allow changes.",
        phase="failed",
        data={"kind": pending.kind, "detail": pending.detail, "permissionMode": "read_only"},
    )
