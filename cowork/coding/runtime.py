from __future__ import annotations

from contextlib import contextmanager
import threading
import uuid
import weakref
from collections.abc import Callable
from pathlib import Path
from typing import Any

from cowork import capability_tokens
from cowork.coding import windows_local
from cowork.coding.contracts import WorkspaceMode
from cowork.coding.contracts import CodingSession, TerminalPage, TerminalShellPreference, WorkspaceKind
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


def _zdr_known_on(credentials: EngineCredentials) -> bool:
    """Codex runs on MindsHub, which drops web search under ZDR: asked only for a session that wants it."""
    from cowork.services.mindshub_zdr import zdr_known_on_blocking

    if not credentials.reads_zdr:
        return False
    return zdr_known_on_blocking(
        bearer_token=credentials.minds_api_key, org_id=credentials.org_id, user_id=credentials.user_id,
    )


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
        # Sessions whose runtime started with web search on, re-checked for ZDR when a turn reuses it.
        self._web_search_live: set[str] = set()
        # Sessions with a /compact Cowork can't see finish; their next turn keeps the runtime.
        self._compacting: set[str] = set()
        self._terminals: dict[tuple[str, str], TerminalBuffer] = {}
        self._closed = False

    def session_lock(self, session_id: str) -> threading.RLock:
        with self._lock:
            return self._session_locks.setdefault(session_id, threading.RLock())

    def _check_local(self, session: CodingSession) -> None:
        local = session.workspace_mode == WorkspaceMode.in_place and windows_local.on_windows()
        if local != (session.windows_local_identity is not None):
            raise RuntimeError("Windows Local requires a verified folder.")
        if local:
            windows_local.check_controls(session.permission_mode, session.network_access, session.additional_dirs)
            key = windows_local.folder_key(Path(session.workspace_path), self._root)
            if session.engine_id != "codex" or key[1:] != session.windows_local_identity:
                raise RuntimeError("The Windows Local folder or engine has changed.")

    @contextmanager
    def turn_access(self, session: CodingSession):
        from cowork.coding.windows_ancestors import access

        self._check_local(session)
        if session.windows_local_identity:
            with access(Path(session.workspace_path), session.windows_local_identity):
                yield
        else:
            yield

    def open(self, session: CodingSession, credentials: EngineCredentials, *, recheck_zdr: bool = False) -> EngineSession:
        with self.session_lock(session.id):
            return self.open_locked(session, credentials, recheck_zdr=recheck_zdr)

    def open_locked(
        self, session: CodingSession, credentials: EngineCredentials, *, recheck_zdr: bool = False,
    ) -> EngineSession:
        """Open or reuse a runtime while the caller owns ``session_lock``.

        ``recheck_zdr`` (between turns only) restarts a reused runtime without web search once ZDR is on."""
        self._check_local(session)
        with self._lock:
            if self._closed:
                raise RuntimeError("The coding runtime manager is shutting down")
            existing = self._runtimes.get(session.id)
            if existing is not None and not existing.is_closed:
                if not (recheck_zdr and session.id in self._web_search_live):
                    return existing
                if session.id in self._compacting:
                    # That turn runs after the compaction, so the turn after it re-checks.
                    self._compacting.discard(session.id)
                    return existing
            else:
                existing = None
                self._runtimes.pop(session.id, None)
                self._web_search_live.discard(session.id)
                self._compacting.discard(session.id)
                # A runtime that closed itself leaves its token behind.
                capability_tokens.revoke_session(session_id=session.id)
        zdr_on = False
        resume_id = session.engine_session_id
        if existing is not None:
            # Read outside the manager lock; a running terminal keeps the runtime, as MindsHub drops the search anyway.
            if self.terminal_is_running(session.id) or not _zdr_known_on(credentials):
                return existing
            # Resume the old runtime's own thread, so the task keeps its history even before it saved one (a first /goal).
            zdr_on = True
            resume_id = existing.session_id or resume_id
            self.close_locked(session.id)

        engine = self._registry.get(session.engine_id)
        runtime_workspace = engine_workspace_path(session)
        workspaces = session.workspaces or [session]
        isolated = {WorkspaceKind.git_worktree, WorkspaceKind.local_copy}
        web_search = not session.windows_local_identity and session.web_search and not (zdr_on or _zdr_known_on(credentials))
        inference_token = capability_tokens.mint(purpose="inference", session_id=session.id)
        def open_engine(existing_session_id: str | None) -> EngineSession:
            return engine.open_session(
                cowork_root=str(self._root),
                workspace=runtime_workspace,
                config=EngineSessionConfig(
                    windows_local=session.windows_local_identity is not None,
                    model=session.model,
                    permission_mode=session.permission_mode,
                    task_mode=session.task_mode,
                    reasoning_effort=session.reasoning_effort,
                    service_tier=None if session.service_tier == "standard" else session.service_tier,
                    personality=session.personality,
                    network_access=session.network_access,
                    web_search=web_search,
                    additional_dirs=tuple(session.additional_dirs),
                    managed_workspaces=tuple(item.workspace_path for item in workspaces if item.workspace_kind in isolated),
                    backing_repositories=tuple(item.repository_root for item in workspaces if item.repository_root),
                    writes_allowed=session.writes_allowed,
                    developer_instructions=session.developer_instructions,
                    skill_roots=None if session.skill_roots is None else tuple(session.skill_roots),
                    environment=tuple(session.environment.items()),
                    session_id=session.id,
                    cowork_root=str(self._root),
                    project_linked=bool(session.project_id),
                    workspace_label=session.project_name or Path(session.source_path).name or "Workspace",
                    inference_api_key=inference_token,
                ),
                credentials=credentials,
                existing_session_id=existing_session_id,
                approval_handler=lambda method, params: self._approval_request(session.id, method, params),
            )

        try:
            try:
                opened = open_engine(resume_id)
            except Exception:
                if resume_id == session.engine_session_id:
                    raise
                # A command-opened thread may have no history to resume yet; fall back to the task's own.
                opened = open_engine(session.engine_session_id)
        except BaseException:
            capability_tokens.revoke(token=inference_token)
            raise
        with self._lock:
            closing = self._closed
            if not closing:
                self._runtimes[session.id] = opened
                if web_search:
                    self._web_search_live.add(session.id)
                else:
                    self._web_search_live.discard(session.id)
        if closing:
            try:
                opened.close()
            finally:
                capability_tokens.revoke(token=inference_token)
            raise RuntimeError("The coding runtime manager is shutting down")
        return opened

    def mark_compacting(self, session_id: str) -> None:
        """Keep the runtime through the next turn: a ZDR restart would cut a background compaction short."""
        with self._lock:
            self._compacting.add(session_id)

    def close_session(self, session_id: str) -> None:
        with self.session_lock(session_id):
            self.close_locked(session_id)

    def close_locked(self, session_id: str) -> None:
        """Close a runtime while the caller owns ``session_lock``."""
        with self._lock:
            runtime = self._runtimes.pop(session_id, None)
            self._web_search_live.discard(session_id)
            self._compacting.discard(session_id)
            terminals = [
                self._terminals.pop(key)
                for key in list(self._terminals)
                if key[0] == session_id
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
                self._web_search_live.discard(session_id)
                self._compacting.discard(session_id)
                # Under the lock, so a runtime opened for this session after
                # the pop keeps the token it mints.
                capability_tokens.revoke_session(session_id=session_id)

    def terminal_page(self, session_id: str, terminal_id: str, after: int = 0) -> TerminalPage:
        with self._lock:
            terminal = self._terminals.get((session_id, terminal_id))
        return terminal.page(after) if terminal is not None else TerminalPage()

    def wait_for_terminal(
        self,
        session_id: str,
        terminal_id: str,
        after: int,
        timeout: float,
        *,
        stop: threading.Event | None = None,
    ) -> TerminalPage:
        with self._lock:
            terminal = self._terminals.get((session_id, terminal_id))
        return terminal.wait(after, timeout, stop=stop) if terminal is not None else TerminalPage()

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
            self._web_search_live.clear()
            self._compacting.clear()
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
