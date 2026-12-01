from __future__ import annotations

import threading
import uuid
import weakref
from collections.abc import Callable
from pathlib import Path
from typing import Any

from cowork import capability_tokens
from cowork.coding.contracts import CodingSession, TerminalPage, TerminalShellPreference
from cowork.coding.engines.base import (
    EngineCredentials,
    EngineSession,
    EngineSessionConfig,
)
from cowork.coding.engines.registry import CodingEngineRegistry
from cowork.coding.terminal import TerminalBuffer

ApprovalRequest = Callable[[str, str, dict[str, Any] | None], dict[str, Any]]


def engine_workspace_path(session: CodingSession) -> str:
    """Start the agent in the primary, reviewable task workspace.

    Other project resources remain available through ``additional_dirs``. The
    shared parent is an implementation detail: starting there allowed
    ambiguous relative writes to land outside every resource, where Files,
    Review, and delivery could not see them. The trade-off is that Codex reads
    project-level configuration (``.codex/config.toml``, skills, hooks) from
    its working directory, so only the primary resource's configuration is
    layered onto a multi-resource task.
    """
    return session.workspace_path


class RuntimeManager:
    """Own persistent engine runtimes and task terminals.

    Per-task locks serialize runtime creation and teardown without holding the
    CodingService state lock around app-server I/O.

    Each runtime gets its own ``inference`` capability token
    (cowork.capability_tokens), its credential for the loopback inference
    proxy. The token lives as long as the runtime: every path that drops a
    runtime from this manager, or fails to open one, revokes it.
    """

    def __init__(
        self,
        root: Path,
        registry: CodingEngineRegistry,
        approval_request: ApprovalRequest,
    ) -> None:
        self._root = root
        self._registry = registry
        self._approval_request = approval_request
        self._lock = threading.RLock()
        self._session_locks: weakref.WeakValueDictionary[str, threading.RLock] = weakref.WeakValueDictionary()
        self._runtimes: dict[str, EngineSession] = {}
        self._terminals: dict[tuple[str, str], TerminalBuffer] = {}
        self._closed = False

    def session_lock(self, session_id: str) -> threading.RLock:
        with self._lock:
            return self._session_locks.setdefault(session_id, threading.RLock())

    def open(
        self, session: CodingSession, credentials: EngineCredentials, *, retry_reviewer: bool = False,
    ) -> EngineSession:
        with self.session_lock(session.id):
            if retry_reviewer:
                self._close_if_reviewer_unavailable(session.id)
            return self.open_locked(session, credentials)

    def _close_if_reviewer_unavailable(self, session_id: str) -> None:
        """Start over a runtime that fell back from Approve for me to asking.

        A reviewer that was unreachable when the runtime opened stays that way
        for its lifetime, so a new turn reopens it to try again. A running
        terminal tab would die with it, so that runtime is kept as it is.
        """
        with self._lock:
            runtime = self._runtimes.get(session_id)
        if (
            runtime is not None
            and not runtime.is_closed
            and getattr(runtime, "reviewer_unavailable", False)
            and not self.terminal_is_running(session_id)
        ):
            self.close_locked(session_id, preserve_terminal_history=True)

    def open_locked(self, session: CodingSession, credentials: EngineCredentials) -> EngineSession:
        """Open or reuse a runtime while the caller owns ``session_lock``."""
        with self._lock:
            if self._closed:
                raise RuntimeError("The coding runtime manager is shutting down")
            existing = self._runtimes.get(session.id)
            if existing is not None and not existing.is_closed:
                return existing
            self._runtimes.pop(session.id, None)
            # A runtime that closed itself leaves its token behind.
            capability_tokens.revoke_session(session_id=session.id)

        engine = self._registry.get(session.engine_id)
        runtime_workspace = engine_workspace_path(session)
        inference_token = capability_tokens.mint(purpose="inference", session_id=session.id)
        try:
            opened = engine.open_session(
                cowork_root=str(self._root),
                workspace=runtime_workspace,
                config=EngineSessionConfig(
                    model=session.model,
                    permission_mode=session.permission_mode,
                    task_mode=session.task_mode,
                    reasoning_effort=session.reasoning_effort,
                    service_tier=None if session.service_tier == "standard" else session.service_tier,
                    personality=session.personality,
                    network_access=session.network_access,
                    web_search=session.web_search,
                    additional_dirs=tuple(session.additional_dirs),
                    writes_allowed=session.writes_allowed,
                    developer_instructions=session.developer_instructions,
                    skill_roots=tuple(session.skill_roots),
                    environment=tuple(session.environment.items()),
                    session_id=session.id,
                    cowork_root=str(self._root),
                    project_linked=bool(session.project_id),
                    workspace_label=session.project_name or Path(session.source_path).name or "Workspace",
                    inference_api_key=inference_token,
                ),
                credentials=credentials,
                existing_session_id=session.engine_session_id,
                approval_handler=lambda method, params: self._approval_request(session.id, method, params),
            )
        except BaseException:
            capability_tokens.revoke(token=inference_token)
            raise
        with self._lock:
            closing = self._closed
            if not closing:
                self._runtimes[session.id] = opened
        if closing:
            try:
                opened.close()
            finally:
                capability_tokens.revoke(token=inference_token)
            raise RuntimeError("The coding runtime manager is shutting down")
        return opened

    def close_session(self, session_id: str) -> None:
        with self.session_lock(session_id):
            self.close_locked(session_id)

    def close_locked(self, session_id: str, *, preserve_terminal_history: bool = False) -> None:
        """Close a runtime while the caller owns ``session_lock``."""
        with self._lock:
            runtime = self._runtimes.pop(session_id, None)
            terminals = [
                self._terminals.pop(key)
                for key in list(self._terminals)
                if key[0] == session_id and not preserve_terminal_history
            ]
        try:
            if runtime is not None:
                runtime.close()
        finally:
            capability_tokens.revoke_session(session_id=session_id)
        for terminal in terminals:
            if terminal.is_running:
                terminal.finish(None, None)

    def discard_if_closed(self, session_id: str, runtime: EngineSession) -> None:
        if not runtime.is_closed:
            return
        with self._lock:
            if self._runtimes.get(session_id) is runtime:
                self._runtimes.pop(session_id, None)
                # Under the lock, so a runtime opened for this session after
                # the pop keeps the token it mints.
                capability_tokens.revoke_session(session_id=session_id)

    def terminal_page(self, session_id: str, terminal_id: str, after: int = 0) -> TerminalPage:
        with self._lock:
            terminal = self._terminals.get((session_id, terminal_id))
        return terminal.page(after) if terminal is not None else TerminalPage()

    def wait_for_terminal(self, session_id: str, terminal_id: str, after: int, timeout: float) -> TerminalPage:
        with self._lock:
            terminal = self._terminals.get((session_id, terminal_id))
        return terminal.wait(after, timeout) if terminal is not None else TerminalPage()

    def terminal_is_running(self, session_id: str, terminal_id: str | None = None) -> bool:
        with self._lock:
            if terminal_id is not None:
                terminal = self._terminals.get((session_id, terminal_id))
                return terminal is not None and terminal.is_running
            return any(
                stored_session_id == session_id and terminal.is_running
                for (stored_session_id, _), terminal in self._terminals.items()
            )

    def start_terminal(
        self,
        session: CodingSession,
        credentials: EngineCredentials,
        terminal_id: str,
        cols: int,
        rows: int,
        shell: TerminalShellPreference = TerminalShellPreference.auto,
    ) -> TerminalPage:
        with self.session_lock(session.id):
            with self._lock:
                current = self._terminals.get((session.id, terminal_id))
            if current is not None and current.is_running:
                return current.page()

            runtime = self.open_locked(session, credentials)
            process_id = str(uuid.uuid4())
            terminal = TerminalBuffer(process_id)
            with self._lock:
                self._terminals[(session.id, terminal_id)] = terminal
            try:
                runtime.start_terminal(process_id, cols, rows, shell, terminal.append, terminal.finish)
            except Exception:
                terminal.finish(None, "Terminal process failed to start")
                raise
            return terminal.page()

    def write_terminal(self, session_id: str, terminal_id: str, data_base64: str) -> TerminalPage:
        runtime, terminal = self._active_terminal(session_id, terminal_id)
        runtime.write_terminal(terminal.process_id, data_base64)
        return terminal.page()

    def resize_terminal(self, session_id: str, terminal_id: str, cols: int, rows: int) -> TerminalPage:
        runtime, terminal = self._active_terminal(session_id, terminal_id)
        runtime.resize_terminal(terminal.process_id, cols, rows)
        return terminal.page()

    def stop_terminal(self, session_id: str, terminal_id: str) -> TerminalPage:
        runtime, terminal = self._active_terminal(session_id, terminal_id)
        runtime.stop_terminal(terminal.process_id)
        return terminal.page()

    def remove_terminal(self, session_id: str, terminal_id: str) -> None:
        with self.session_lock(session_id):
            with self._lock:
                runtime = self._runtimes.get(session_id)
                terminal = self._terminals.pop((session_id, terminal_id), None)
            if terminal is None or not terminal.is_running:
                return
            try:
                if runtime is not None and not runtime.is_closed:
                    runtime.stop_terminal(terminal.process_id)
            finally:
                terminal.finish(None, None)

    def terminal_status(self, session_id: str, terminal_id: str | None = None) -> str:
        if terminal_id is not None:
            return self.terminal_page(session_id, terminal_id).status.value
        with self._lock:
            terminals = [
                terminal
                for (stored_session_id, _), terminal in self._terminals.items()
                if stored_session_id == session_id
            ]
        if not terminals:
            return "stopped"
        running = sum(terminal.is_running for terminal in terminals)
        return f"{running} running · {len(terminals)} open"

    def close_all(self) -> None:
        with self._lock:
            self._closed = True
            runtimes = list(self._runtimes.items())
            terminals = list(self._terminals.values())
            self._runtimes.clear()
            self._terminals.clear()
        for session_id, runtime in runtimes:
            try:
                runtime.close()
            finally:
                capability_tokens.revoke_session(session_id=session_id)
        for terminal in terminals:
            if terminal.is_running:
                terminal.finish(None, None)

    def _active_terminal(self, session_id: str, terminal_id: str) -> tuple[EngineSession, TerminalBuffer]:
        with self._lock:
            runtime = self._runtimes.get(session_id)
            terminal = self._terminals.get((session_id, terminal_id))
        if terminal is None or not terminal.is_running:
            raise RuntimeError("There is no running terminal for this coding task")
        if runtime is None or runtime.is_closed:
            terminal.finish(None, "The coding runtime disconnected")
            raise RuntimeError("The coding runtime disconnected")
        return runtime, terminal
