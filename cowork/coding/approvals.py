from __future__ import annotations

import hashlib
import json
import posixpath
import shlex
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from cowork.coding.command_approvals import APPROVAL_DETAIL_CHARS, CommandRule, command_rule
from cowork.coding.contracts import (
    ApprovalDecision,
    ApprovalGrant,
    ChangedFile,
    CodingEvent,
    EventType,
    GrantedPath,
    PendingApproval,
)
from cowork.coding.redaction import redact_text


#: How Codex asks before an MCP tool call. Its reply carries ``action``, not ``decision``.
MCP_ELICITATION_METHOD = "mcpServer/elicitation/request"
#: How Codex asks to widen its sandbox. Its reply grants a permission profile, not a decision.
PERMISSIONS_METHOD = "item/permissions/requestApproval"
FILE_CHANGE_METHOD = "item/fileChange/requestApproval"
COMMAND_METHOD = "item/commandExecution/requestApproval"
#: Cowork's own request, from ``site_gateway``: a command wants to reach a site that isn't listed. ``site`` names it.
SITE_METHOD = "cowork/site/requestApproval"
#: Cowork's own key on a file change's request: the files of the patch it asks to apply. Codex's request names no
#: files, so the client adds them from the model's ``apply_patch`` call (``codex_client.PatchFilesCodexClient``).
PATCH_FILES = "coworkPatchFiles"
_TRUNCATED = " [truncated]"
#: The most paths, or files, one card lists. The rest show under ``ApprovalGrant.other``.
GRANT_PATHS = 100
_SITE_CARD_POLL_SECONDS = 0.1


@dataclass(frozen=True)
class SiteRule:
    """A site allowed for the rest of the task."""

    site: str

    @property
    def grant(self) -> str:
        return hashlib.sha256(json.dumps(["site-approval-v1", self.site]).encode()).hexdigest()

    def matches(self, grants: list[str]) -> bool:
        return self.grant in grants


def _remembered_rule(method: str, params: dict) -> CommandRule | SiteRule | None:
    if method == SITE_METHOD:
        return SiteRule(ApprovalBroker._string(params.get("site")))
    return command_rule(method, params)


@dataclass
class _Waiter:
    session_id: str
    pending: PendingApproval
    event: threading.Event
    command_grant: str | None = None
    decision: ApprovalDecision | None = None
    closed: bool = False


class ApprovalBroker:
    """Blocks the Codex reader thread until the user resolves an approval."""

    def __init__(
        self,
        on_open: Callable[[str, PendingApproval], None],
        on_close: Callable[[str, PendingApproval, ApprovalDecision, str | None], None],
        get_command_grants: Callable[[str], list[str]],
        is_read_only: Callable[[str], bool] = lambda _session_id: False,
        on_refuse: Callable[[str, PendingApproval], None] = lambda _session_id, _pending: None,
        is_stopping: Callable[[str], bool] = lambda _session_id: False,
    ) -> None:
        self._on_open = on_open
        self._on_close = on_close
        self._get_command_grants = get_command_grants
        self._is_read_only = is_read_only
        self._on_refuse = on_refuse
        self._is_stopping = is_stopping
        self._lock = threading.RLock()
        self._waiters: dict[str, _Waiter] = {}
        self._card_left = threading.Condition(self._lock)

    def request(self, session_id: str, method: str, params: dict | None) -> dict[str, str]:
        pending = self._describe(method, params or {})
        if self._is_read_only(session_id):
            # Under on-request, Codex runs an accepted request outside the
            # read-only sandbox, so no answer on a card can keep Read only.
            # Decline before any card or remembered grant is consulted.
            self._on_refuse(session_id, pending)
            return {"decision": "decline"}
        rule = _remembered_rule(method, params or {})
        waiter = _Waiter(
            session_id=session_id, pending=pending, event=threading.Event(),
            command_grant=rule.grant if rule else None,
        )
        with self._lock:
            while self._waits_for_site_card(session_id, method) and not self._is_stopping(session_id):
                self._card_left.wait(timeout=_SITE_CARD_POLL_SECONDS)
            if self._is_stopping(session_id):
                # Stop marks the task before it clears open cards under this
                # lock, so a request seen here either is cleared by Stop or sees
                # the mark. A card opened after Stop would hold the engine's
                # only reader, and with it the interrupt Stop is waiting on.
                return {"decision": "decline"}
            if any(item.session_id == session_id and not item.closed for item in self._waiters.values()):
                # CodingSession intentionally exposes one approval card. Fail a
                # concurrent request closed instead of replacing the visible
                # approval and leaving the first operation impossible to resume.
                return {"decision": "decline"}
            if rule and rule.matches(self._get_command_grants(session_id)):
                # Authorize this request only. The engine must consult us
                # again, so a permission change can revoke remembered rules.
                return {"decision": "accept"}
            self._waiters[pending.id] = waiter
        try:
            self._on_open(session_id, pending)
        except Exception:
            # Do not retain an unreachable approval if persisting its open
            # state fails. The engine request fails closed with the turn.
            with self._lock:
                self._waiters.pop(pending.id, None)
            raise
        # A forgotten approval must not leave a hidden command process alive
        # indefinitely. One hour is long enough for a deliberate pause while
        # still failing closed if the UI disappears.
        waiter.event.wait(timeout=60 * 60)
        with self._lock:
            decision = waiter.decision or ApprovalDecision.deny
            close_now = not waiter.closed
            waiter.closed = True
        try:
            if close_now:
                self._on_close(session_id, pending, decision, None)
        finally:
            with self._lock:
                self._waiters.pop(pending.id, None)
                self._card_left.notify_all()
        if decision in {ApprovalDecision.approve_once, ApprovalDecision.approve_session}:
            return {"decision": "accept"}
        return {"decision": "decline"}

    def _waits_for_site_card(self, session_id: str, method: str) -> bool:
        """Whether a request takes turns with an open card. A running command raises a site's card, so it can meet
        another request, and declining either would refuse something the person never saw."""
        return any(
            SITE_METHOD in (method, item.pending.method)
            # A closed card still counts until its close is saved, or that save would clear the next card.
            for item in self._waiters.values() if item.session_id == session_id
        )

    def resolve(self, session_id: str, approval_id: str, decision: ApprovalDecision) -> PendingApproval:
        with self._lock:
            waiter = self._waiters.get(approval_id)
            if waiter is None or waiter.session_id != session_id or waiter.closed:
                raise KeyError("approval is no longer pending")
            waiter.decision = decision
            waiter.closed = True
        try:
            # Persist the decision before waking Codex so the approval response
            # cannot still describe the task as awaiting the same decision.
            self._on_close(
                session_id, waiter.pending, decision,
                waiter.command_grant if decision == ApprovalDecision.approve_session else None,
            )
        except Exception:
            # An approval that the local store could not record must never
            # authorize the underlying action. Wake Codex with a denial while
            # preserving the persistence error for the HTTP caller.
            with self._lock:
                waiter.decision = ApprovalDecision.deny
            waiter.event.set()
            raise
        waiter.event.set()
        return waiter.pending

    def cancel_session(self, session_id: str) -> None:
        cancelled: list[_Waiter] = []
        with self._lock:
            for waiter in self._waiters.values():
                if waiter.session_id == session_id and not waiter.closed:
                    waiter.decision = ApprovalDecision.deny
                    waiter.closed = True
                    cancelled.append(waiter)
        first_error: Exception | None = None
        for waiter in cancelled:
            try:
                self._on_close(session_id, waiter.pending, ApprovalDecision.deny, None)
            except Exception as exc:  # noqa: BLE001 - every waiter still needs to be released.
                first_error = first_error or exc
            finally:
                waiter.event.set()
        if first_error is not None:
            raise first_error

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
        elif method == SITE_METHOD:
            kind = "site"
            title = "Connect to a site"
            session_rule = ApprovalBroker._string(params.get("site"))
            detail = f"A command wants to connect to {session_rule}.\n\nAllow once lasts until this turn ends."
            risk = "The command can send data to this site, including files it can read."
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

        return PendingApproval(
            id=str(uuid.uuid4()),
            method=method[:256],
            kind=kind,
            title=title,
            detail=redact_text(detail)[:8_192],
            cwd=redact_text(cwd)[:32_768] if cwd else None,
            risk=risk,
            scope="This task only",
            grant=approval_grant(method, params),
            allow_session=session_rule is not None,
            session_rule=session_rule,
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


def read_only_refusal(pending: PendingApproval) -> CodingEvent:
    """Tell the person a request was declined because the task is Read only."""
    return CodingEvent(
        type=EventType.command_result,
        title="Declined: this task is Read only",
        text=f"Cowork declined the agent's request ({pending.title}). Switch the task to Ask for approval to allow changes.",
        phase="failed",
        data={"kind": pending.kind, "detail": pending.detail, "permissionMode": "read_only"},
    )
