from __future__ import annotations

import json
import logging
import posixpath
import shlex
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field
from time import monotonic
from typing import Any, Literal

from cowork.coding.command_approvals import APPROVAL_DETAIL_CHARS, command_rule, runs_only_the_command
from cowork.coding.contracts import (
    ApprovalDecision,
    ApprovalGrant,
    ChangedFile,
    CodingEvent,
    EventType,
    GrantedPath,
    PendingApproval,
)
from cowork.coding.input_request import InputRequest
from cowork.coding.redaction import redact_text


logger = logging.getLogger(__name__)
#: How Codex asks before an MCP tool call. Its reply carries ``action``, not ``decision``.
MCP_ELICITATION_METHOD = "mcpServer/elicitation/request"
#: How Codex asks to widen its sandbox. Its reply grants a permission profile, not a decision.
PERMISSIONS_METHOD = "item/permissions/requestApproval"
FILE_CHANGE_METHOD = "item/fileChange/requestApproval"
COMMAND_METHOD = "item/commandExecution/requestApproval"
#: Cowork's own key on a file change's request: the files of the patch it asks to apply. Codex's request names no
#: files, so the client adds them from the model's ``apply_patch`` call (``codex_client.PatchFilesCodexClient``).
PATCH_FILES = "coworkPatchFiles"
#: "cancelled" is Stop's own deny: the engine gets a decline, and Code records it as a deny tagged as no one's answer.
ApprovalOutcome = ApprovalDecision | Literal["expired", "withdrawn", "failed", "cancelled"]
_TRUNCATED = " [truncated]"
#: The most paths, or files, one card lists. The rest show under ``ApprovalGrant.other``.
GRANT_PATHS = 100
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
        is_stopping: Callable[[str], bool] = lambda _session_id: False,
        *,
        timeout: float = 60 * 60,
    ) -> None:
        self._on_open = on_open
        self._on_close = on_close
        self._get_command_grants = get_command_grants
        self._is_read_only = is_read_only
        self._on_refuse = on_refuse
        self._timeout = timeout
        self._is_stopping = is_stopping
        self._lock = threading.RLock()
        self._waiters: dict[str, _Waiter] = {}

    @property
    def timeout(self) -> float:
        """Seconds an open approval waits before it expires as a decline."""
        return self._timeout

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
                if self._is_stopping(session_id):
                    # Stop marks the task before it clears open cards under this
                    # lock, so a request seen here either is cleared by Stop or sees
                    # the mark. A card opened after Stop would hold the engine's
                    # only reader, and with it the interrupt Stop is waiting on.
                    return InputRequest.answered(result={"decision": "decline"})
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

    def is_waiting(self, *, session_id: str, approval_id: str) -> bool:
        """Whether the task's open approval is ``approval_id`` and still takes an answer."""
        with self._lock:
            waiter = self._waiters.get(session_id)
        return waiter is not None and waiter.pending.id == approval_id and not waiter.closed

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
            self._finish(waiter=waiter, outcome="withdrawn" if shutdown else "cancelled")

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
        session_rule = None
        command_only = False

        if method == MCP_ELICITATION_METHOD:
            meta = params.get("_meta") if isinstance(params.get("_meta"), dict) else {}
            tool = ApprovalBroker._string(meta.get("tool_title"))[:200]
            server = ApprovalBroker._string(params.get("serverName"))
            title = f"Run the {tool} tool" if tool else "Run an MCP tool"
            # Codex's message names the server and the tool. The arguments show what the call will do.
            detail = ApprovalBroker._string(params.get("message")) or f"Codex asks to run a tool from {server or 'an MCP server'}."
            if "tool_params" in meta:
                arguments = json.dumps(meta["tool_params"], ensure_ascii=False, sort_keys=True, default=str)
                if len(arguments) > 4_000:
                    arguments = arguments[:4_000 - len(_TRUNCATED)] + _TRUNCATED
                detail = f"{detail}\n\nArguments: {arguments}"
            risk = "The tool may read or change data in the service its MCP server connects to."
        elif "commandExecution" in method:
            kind = "command"
            title = "Run command"
            command = params.get("command") or params.get("commands") or params.get("reason")
            detail = ApprovalBroker._string(command) or "Codex requested permission to run a command."
            risk = "The command may modify files, start processes, or access resources outside the task sandbox."
            rule = command_rule(method, params)
            # Always allow shows the words it keeps, so a rule the card would show redacted isn't offered.
            shown_rule = shlex.join(rule.prefix) if rule else None
            session_rule = shown_rule if shown_rule and redact_text(shown_rule) == shown_rule else None
            command_only = runs_only_the_command(method, params)
        elif "fileChange" in method:
            kind = "file_change"
            title = "Modify protected files"
            detail = ApprovalBroker._string(params.get("reason")) or "Codex requested a file change outside its normal write policy."
            risk = "This change may write outside the managed task worktree or alter protected files."
        elif "network" in method.lower() or "permission" in method.lower():
            kind = "network_or_permission"
            title = "Grant additional access"
            # The grant lists what the request asks for, so the detail is the agent's reason alone.
            detail = ApprovalBroker._string(params.get("reason")) or "Codex asks for more access."
            risk = "This may access the network or expand the agent's permissions."

        shown_detail = ApprovalBroker._fit(redact_text(detail))
        shown_cwd = redact_text(cwd)[:32_768] if cwd else None
        # Only a card that shows the command and its folder exactly as they run says it runs only its command.
        command_only = command_only and shown_detail == params.get("command") and shown_cwd == cwd
        return PendingApproval(
            id=str(uuid.uuid4()),
            method=method[:256],
            kind=kind,
            title=title,
            detail=shown_detail,
            cwd=shown_cwd,
            risk=risk,
            scope="This task only",
            grant=approval_grant(method, params),
            allow_session=session_rule is not None,
            session_rule=session_rule,
            command_only=command_only,
        )

    @staticmethod
    def _fit(detail: str) -> str:
        """The detail as the card shows it, marked when it was cut, so no reader takes a part for the whole."""
        if len(detail) <= APPROVAL_DETAIL_CHARS:
            return detail
        return detail[:APPROVAL_DETAIL_CHARS - len(_TRUNCATED)] + _TRUNCATED

    @staticmethod
    def _string(value: object) -> str:
        if isinstance(value, str):
            return value
        if isinstance(value, list):
            return "\n".join(str(item) for item in value[:20])
        if isinstance(value, dict):
            return ", ".join(f"{key}: {val}" for key, val in list(value.items())[:20])
        return ""


def is_mcp_tool_approval(params: dict | None) -> bool:
    """Whether an MCP elicitation is Codex asking before a tool call, not a server's own form."""
    meta = (params or {}).get("_meta")
    return isinstance(meta, dict) and meta.get("codex_approval_kind") == "mcp_tool_call"


def approval_grant(method: str, params: dict) -> ApprovalGrant | None:
    """What a click on the card grants beyond the request's own command, from the request's structured fields: the
    files a file change writes and the folder it asks to write under, and the paths and network an access request
    asks for, or a command asks to run with. Accepting either grants all of it (``engine_reply``), so a field the card
    can't name shows under ``other`` as Codex sent it."""
    if "fileChange" in method:
        root = params.get("grantRoot")
        write_root = _shown_path(root) if isinstance(root, str) and root else None
        files = [
            ChangedFile(path=_shown_path(change["path"]), kind=change["kind"])
            for change in params.get(PATCH_FILES) or []
            if isinstance(change, dict) and isinstance(change.get("path"), str)
            and change.get("kind") in ("add", "update", "delete")
        ]
        more = {"moreFiles": [file.model_dump() for file in files[GRANT_PATHS:]]} if len(files) > GRANT_PATHS else None
        if not files and write_root is None:
            return None
        return ApprovalGrant(
            files=files[:GRANT_PATHS], write_root=write_root,
            other=ApprovalBroker._fit(json.dumps(more, ensure_ascii=False)) if more else None,
        )
    permissions = params.get({PERMISSIONS_METHOD: "permissions", COMMAND_METHOD: "additionalPermissions"}.get(method, ""))
    if not isinstance(permissions, dict):
        return None
    paths: list[GrantedPath] = []
    network = False
    unnamed: dict[str, Any] = {}
    for key, value in permissions.items():
        if key == "network" and isinstance(value, dict) and set(value) <= {"enabled"}:
            network = value.get("enabled") is True
        elif key == "fileSystem" and isinstance(value, dict):
            named, rest = _file_system_paths(value, cwd=params.get("cwd"))
            # Codex can send one path both as a list item and as an entry.
            paths += {(path.path, path.access): path for path in named}.values()
            if rest:
                unnamed[key] = rest
        elif value is not None:
            unnamed[key] = value
    if len(paths) > GRANT_PATHS:
        unnamed["morePaths"] = [path.model_dump() for path in paths[GRANT_PATHS:]]
        paths = paths[:GRANT_PATHS]
    other = json.dumps(unnamed, ensure_ascii=False, sort_keys=True, default=str) if unnamed else None
    return ApprovalGrant(
        paths=[path.model_copy(update={"path": _shown_path(path.path)}) for path in paths],
        network=network,
        other=ApprovalBroker._fit(redact_text(other)) if other else None,
    )


def _file_system_paths(file_system: dict, *, cwd: object) -> tuple[list[GrantedPath], dict[str, Any]]:
    """The paths a ``fileSystem`` permission names with their access, and what else it holds, as Codex sent it."""
    paths: list[GrantedPath] = []
    rest: dict[str, Any] = {}
    for key, value in file_system.items():
        if key in ("read", "write") and isinstance(value, list) and all(isinstance(path, str) for path in value):
            paths += [GrantedPath(path=path, access=key) for path in value]
        elif key == "entries" and isinstance(value, list):
            unnamed = []
            for entry in value:
                path = _entry_path(entry, cwd=cwd)
                access = entry.get("access") if isinstance(entry, dict) else None
                if path is not None and access in ("read", "write", "deny"):
                    paths.append(GrantedPath(path=path, access=access))
                else:
                    unnamed.append(entry)
            if unnamed:
                rest[key] = unnamed
        elif value is not None:
            rest[key] = value
    return paths, rest


def _entry_path(entry: object, *, cwd: object) -> str | None:
    """An entry's path as the card names it: a path, a glob pattern, or a special path that is one folder."""
    target = entry.get("path") if isinstance(entry, dict) else None
    if not isinstance(target, dict):
        return None
    kind = target.get("type")
    if kind == "path" and isinstance(target.get("path"), str):
        return target["path"]
    if kind == "glob_pattern" and isinstance(target.get("pattern"), str):
        return target["pattern"]
    special = target.get("value") if kind == "special" and isinstance(target.get("value"), dict) else {}
    name = special.get("kind")
    if name == "root":
        return "/"
    if name == "slash_tmp":
        return "/tmp"
    if name in ("project_roots", "current_working_directory") and isinstance(cwd, str) and cwd:
        subpath = special.get("subpath")
        return posixpath.join(cwd, subpath) if isinstance(subpath, str) and subpath else cwd
    return None


def _shown_path(path: str) -> str:
    return redact_text(path)[:4_096]


def engine_reply(method: str, decision: str, params: dict | None = None) -> dict[str, Any]:
    """Codex's reply to an approval request, in the shape its method takes."""
    accepted = decision == "accept"
    if method == MCP_ELICITATION_METHOD:
        return {"action": "accept" if accepted else "decline"}
    if method == PERMISSIONS_METHOD:
        # An accept grants what Codex asked for, for this turn; a refusal grants nothing.
        return {"permissions": dict((params or {}).get("permissions") or {}) if accepted else {}}
    return {"decision": decision}


def read_only_refusal(pending: PendingApproval, *, factory_reads_only: bool = False) -> CodingEvent:
    """Tell the person a request was declined because the task is Read only."""
    # A Factory agent that writes no code can't switch, so its refusal offers no switch.
    remedy = "This Factory agent reads only." if factory_reads_only else "Switch the task to Ask for approval to allow changes."
    return CodingEvent(
        type=EventType.command_result,
        title="Declined: this task is Read only",
        text=f"Cowork declined the agent's request ({pending.title}). {remedy}",
        phase="failed",
        data={"kind": pending.kind, "detail": pending.detail, "permissionMode": "read_only"},
    )
