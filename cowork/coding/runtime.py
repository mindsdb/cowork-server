from __future__ import annotations

import logging
import threading
import uuid
import weakref
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path
from time import monotonic

from cowork import capability_tokens
from cowork.coding import windows_local
from cowork.coding.contracts import WorkspaceMode
from cowork.coding.contracts import CodingSession, TerminalPage, TerminalShellPreference, WorkspaceKind
from cowork.coding.engines.base import (
    ApprovalHandler,
    EngineCredentials,
    EngineSession,
    EngineSessionConfig,
)
from cowork.coding.engines.registry import CodingEngineRegistry
from cowork.coding.terminal import TerminalBuffer
from cowork.factory.engine_mcp import engine_mcp_server, engine_scope
from cowork.factory.launch_memory import engine_memory_instructions
from cowork.factory.library import agent_images_folder
from cowork.factory.project_extra_folders import launch_extra_folders
from cowork.factory.worktrees import engine_writes_own_folders, managed_engine_workspace_paths
from cowork.factory.worktree_ports import engine_ports

logger = logging.getLogger(__name__)

_FORK_SHUTDOWN_GRACE_SECONDS = 2.0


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
        requests_for_session: Callable[[str], ApprovalHandler],
        *,
        factory_db_uri: str | None = None,
    ) -> None:
        self._root = root
        self._registry = registry
        self._requests_for_session = requests_for_session
        self._factory_db_uri = factory_db_uri
        self._credentials: dict[str, ExitStack] = {}
        self._factory_scopes: dict[str, capability_tokens.SessionScope] = {}
        self._lock = threading.RLock()
        self._session_locks: weakref.WeakValueDictionary[str, threading.RLock] = weakref.WeakValueDictionary()
        self._runtimes: dict[str, EngineSession] = {}
        self._fork_writers: set[str] = set()
        # Sessions whose runtime started with web search on, re-checked for ZDR when a turn reuses it.
        self._web_search_live: set[str] = set()
        self._terminals: dict[tuple[str, str], TerminalBuffer] = {}
        self._closed = False

    def session_lock(self, session_id: str) -> threading.RLock:
        with self._lock:
            return self._session_locks.setdefault(session_id, threading.RLock())

    def _check_local(self, session: CodingSession) -> None:
        # A Factory agent's in-place folders are the ones Factory prepared, not the user's own (session_factory).
        local = session.workspace_mode == WorkspaceMode.in_place and windows_local.on_windows() and not session.factory_owned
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

    def check_factory_turn_terminal(self, session_id: str, launch_seq: int) -> None:
        """A new Factory launch cannot take over a runtime with a live task terminal."""
        with self._lock:
            previous = self._factory_scopes.get(session_id)
            if previous is not None and previous.launch_seq != launch_seq and self.terminal_is_running(session_id):
                raise RuntimeError("Close the running task terminal before resuming this Factory agent.")

    def open_for_turn(self, session: CodingSession, credentials: EngineCredentials) -> EngineSession:
        """Bind the next turn to its current Factory launch while keeping the saved Codex thread."""
        with self.session_lock(session.id):
            with self._lock:
                previous = self._factory_scopes.get(session.id)
                runtime = self._runtimes.get(session.id)
            if previous is not None and runtime is not None and not runtime.is_closed:
                scope = engine_scope(db_uri=self._factory_db_uri, session=session)
                if scope != previous:
                    if scope is None or scope.launch_seq is None or replace(scope, launch_seq=previous.launch_seq) != previous:
                        raise RuntimeError("This Codex thread belongs to a different Factory agent.")
                    self.check_factory_turn_terminal(session.id, scope.launch_seq)
                    thread_id = runtime.session_id or session.engine_session_id
                    session = session.model_copy(update={"engine_session_id": thread_id})
                    self.close_locked(session.id, expected_runtime=runtime)
                    return self.open_locked(session, credentials, recheck_zdr=True, expected_factory_scope=scope)
            return self.open_locked(session, credentials, recheck_zdr=True)

    @contextmanager
    def fork_thread(
        self, *, parent: CodingSession, child: CodingSession, credentials: EngineCredentials,
    ) -> Iterator[str]:
        """Own the fork's writer until its Cowork record is committed, with the parent lock held."""
        # A fork copies the parent's thread, so it is refused where opening that thread is.
        self._refuse_deleted_engine_thread(parent)
        waiting = parent.pending_approval is not None
        if waiting and not parent.engine_session_id:
            raise RuntimeError("The task has no engine thread to fork")
        # Native Codex records the writer's profile path in the child's
        # rollout index. Create the fork in its own profile so deleting its
        # parent never breaks resume. A waiting parent keeps its connection.
        source_id = parent.engine_session_id
        child_writer = waiting or parent.engine_id == "codex"
        if child_writer and source_id is None:
            source_id = self.open_locked(parent, credentials).session_id
        writer = child if child_writer else parent
        with self.session_lock(child.id):
            with self._lock:
                if self._closed:
                    raise RuntimeError("The coding runtime manager is shutting down")
                self._fork_writers.add(writer.id)
            close_writer = child_writer
            try:
                runtime = self.open_locked(
                    writer, credentials, fork_from_thread_id=source_id if child_writer else None,
                )
                if child_writer:
                    thread_id = runtime.session_id
                else:
                    source_id = runtime.session_id
                    thread_id = runtime.fork(engine_workspace_path(child), tuple(child.additional_dirs))
                close_writer = True
                if thread_id == source_id:
                    raise RuntimeError("Codex did not return a new thread for the fork")
                try:
                    with self._lock:
                        if self._closed:
                            raise RuntimeError("The coding runtime manager is shutting down")
                    yield thread_id
                except BaseException:
                    self._discard_unpublished_fork(runtime, thread_id, child.id)
                    raise
            finally:
                self._release_fork_writer(writer.id, close=close_writer)

    def _release_fork_writer(self, writer_id: str, *, close: bool) -> None:
        with self._lock:
            if not close and not self._closed:
                # If the idle parent's fork call failed, keep its runtime.
                self._fork_writers.remove(writer_id)
                return
        try:
            self.close_locked(writer_id)
        except Exception:
            logger.exception(
                "Failed to close the fork writer for task %s", writer_id,
                extra={"event": "coding_fork_writer_close_failed"},
            )
        finally:
            with self._lock:
                self._fork_writers.remove(writer_id)

    @staticmethod
    def _discard_unpublished_fork(runtime: EngineSession, thread_id: str, task_id: str) -> None:
        try:
            runtime.discard_unpublished_fork(thread_id)
        except Exception:
            logger.exception(
                "Failed to discard unpublished engine thread %s for task %s", thread_id, task_id,
                extra={"event": "coding_fork_discard_failed", "thread_id": thread_id, "task_id": task_id},
            )

    def open_locked(
        self, session: CodingSession, credentials: EngineCredentials, *,
        fork_from_thread_id: str | None = None, recheck_zdr: bool = False,
        expected_factory_scope: capability_tokens.SessionScope | None = None,
    ) -> EngineSession:
        """Open or reuse a runtime while the caller owns ``session_lock``.

        ``recheck_zdr`` (between turns only) restarts a reused runtime without web search once ZDR is on."""
        self._check_local(session)
        if fork_from_thread_id is None:
            self._refuse_deleted_engine_thread(session)
        previous = ExitStack()
        with self._lock:
            if self._closed:
                raise RuntimeError("The coding runtime manager is shutting down")
            existing = self._runtimes.get(session.id)
            live = existing is not None and not existing.is_closed
            if live:
                if not (recheck_zdr and session.id in self._web_search_live):
                    return existing
            else:
                self._runtimes.pop(session.id, None)
                self._web_search_live.discard(session.id)
                previous = self._take_credentials(session.id)
        zdr_on = False
        resume_id = session.engine_session_id
        if live:
            assert existing is not None
            # Read outside the manager lock; a running terminal keeps the runtime, as MindsHub drops the search anyway.
            if self.terminal_is_running(session.id) or not _zdr_known_on(credentials):
                return existing
            # Resume the old runtime's own thread, so the task keeps its history even before it saved one (a first /goal).
            zdr_on = True
            resume_id = existing.session_id or resume_id
            self.close_locked(session.id)
        else:
            self._close_runtime(existing, previous)

        engine = self._registry.get(session.engine_id)
        runtime_workspace = engine_workspace_path(session)
        workspaces = session.workspaces or [session]
        isolated = {WorkspaceKind.git_worktree, WorkspaceKind.local_copy}
        lifetime = ExitStack()
        try:
            inference_token = capability_tokens.mint(purpose="inference", session_id=session.id, lifetime=lifetime)
            mcp = None
            if fork_from_thread_id is None:
                mcp = lifetime.enter_context(engine_mcp_server(db_uri=self._factory_db_uri, session=session))
            if expected_factory_scope is not None and (mcp is None or mcp.scope != expected_factory_scope):
                raise RuntimeError("The Factory launch changed while the Codex thread was resuming.")
            ports = engine_ports(db_uri=self._factory_db_uri, session_id=session.id) if mcp else ()
            environment = {**session.environment, **{name: str(number) for name, number in ports}}
            instructions = session.developer_instructions
            extra_folders: tuple[str, ...] = ()
            read_folders: tuple[str, ...] = ()
            if mcp is not None and self._factory_db_uri is not None:
                # The Project's extra folders join this runtime only, never the
                # task's own folders, so agents never wait on each other for them.
                extra_folders = tuple(launch_extra_folders(
                    db_uri=self._factory_db_uri, project_id=session.project_id or "",
                    besides=(*(item.workspace_path for item in workspaces), *session.additional_dirs),
                    codex=True,
                ))
                instructions = engine_memory_instructions(
                    db_uri=self._factory_db_uri, session_id=session.id, project_id=session.project_id,
                    instructions=instructions, extra_folders=extra_folders, coding_root=self._root, task=session,
                )
                # The project's pasted images, which the work item's description links, are the agent's to read
                # whatever Shared context says.
                images = agent_images_folder(db_uri=self._factory_db_uri, project_id=mcp.scope.project_id)
                read_folders = (str(images),) if images is not None else ()
            web_search = not session.windows_local_identity and session.web_search and not (zdr_on or _zdr_known_on(credentials))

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
                        network_access=session.effective_network_access,
                        web_search=web_search,
                        additional_dirs=(*session.additional_dirs, *extra_folders),
                        extra_folders=extra_folders,
                        read_folders=read_folders,
                        managed_workspaces=tuple(item.workspace_path for item in workspaces if item.workspace_kind in isolated),
                        backing_repositories=tuple(item.repository_root for item in workspaces if item.repository_root),
                        writes_allowed=session.writes_allowed,
                        developer_instructions=instructions,
                        skill_roots=None if session.skill_roots is None else tuple(session.skill_roots),
                        factory_skill_names=tuple(
                            item.name for item in session.resolved_skills if item.factory_snapshot
                        ),
                        environment=tuple(environment.items()),
                        session_id=session.id,
                        cowork_root=str(self._root),
                        # The project's MCP server reads the saved task. A fork only
                        # copies history; its first normal open starts that server.
                        project_linked=bool(session.project_id or mcp) and fork_from_thread_id is None,
                        workspace_label=session.project_name or Path(session.source_path).name or "Workspace",
                        inference_api_key=inference_token,
                        factory_mcp=mcp,
                        factory_ports=ports,
                        factory_workspaces=managed_engine_workspace_paths(session.id, session.workspaces, db_uri=self._factory_db_uri) if mcp else (),
                        factory_writes_own_folders=mcp is not None and engine_writes_own_folders(
                            db_uri=self._factory_db_uri, session_id=session.id,
                        ),
                        fork_from_thread_id=fork_from_thread_id,
                    ),
                    credentials=credentials,
                    existing_session_id=existing_session_id,
                    approval_handler=self._requests_for_session(session.id),
                    on_closed=lambda runtime: self.discard_if_closed(session.id, runtime),
                )

            try:
                opened = open_engine(resume_id)
            except Exception:
                if resume_id == session.engine_session_id:
                    raise
                # A command-opened thread may have no history to resume yet; fall back to the task's own.
                opened = open_engine(session.engine_session_id)
        except BaseException:
            lifetime.close()
            raise
        with self._lock:
            closing = self._closed
            # If the reader exited before open_session returned, its callback
            # had no cached runtime to discard. The opener owns cleanup here.
            if not closing and not opened.is_closed:
                self._runtimes[session.id] = opened
                self._credentials[session.id] = lifetime
                if mcp is not None:
                    self._factory_scopes[session.id] = mcp.scope
                if web_search:
                    self._web_search_live.add(session.id)
                else:
                    self._web_search_live.discard(session.id)
                return opened
        if closing:
            try:
                if fork_from_thread_id is not None and opened.session_id != fork_from_thread_id:
                    self._discard_unpublished_fork(opened, opened.session_id, session.id)
            finally:
                try:
                    self._close_runtime(opened, lifetime)
                except Exception:
                    logger.exception("Failed to close a runtime opened during shutdown for task %s", session.id)
            raise RuntimeError("The coding runtime manager is shutting down")
        self._close_runtime(opened, lifetime)
        raise RuntimeError("The coding runtime disconnected during startup")

    def _refuse_deleted_engine_thread(self, session: CodingSession) -> None:
        """Every path that resumes, continues or copies a task's thread opens or forks it here, so a Factory
        engine agent whose records were deleted is refused here (``records_delete.refuse_deleted_engine_thread``)."""
        if self._factory_db_uri is not None and session.factory_owned:
            from cowork.factory.records_delete import refuse_deleted_engine_thread

            refuse_deleted_engine_thread(db_uri=self._factory_db_uri, session_id=session.id)

    def _take_credentials(self, session_id: str) -> ExitStack:
        """Detach this runtime's cleanup before taking the Factory writer lock."""
        with self._lock:
            # A replacement manager can open the same task during shutdown.
            # Each runtime's ExitStack owns its exact inference and MCP hashes.
            capability_tokens.revoke_session(session_id=session_id, include_runtime_owned=False)
            self._factory_scopes.pop(session_id, None)
            return self._credentials.pop(session_id, ExitStack())

    @staticmethod
    def _close_runtime(runtime: EngineSession | None, lifetime: ExitStack) -> None:
        try:
            if runtime is not None:
                runtime.close()
        finally:
            lifetime.close()

    def close_session(self, session_id: str, *, expected_runtime: EngineSession | None = None) -> None:
        with self.session_lock(session_id):
            self.close_locked(session_id, expected_runtime=expected_runtime)

    def close_locked(self, session_id: str, *, expected_runtime: EngineSession | None = None) -> None:
        """Close a runtime while the caller owns ``session_lock``."""
        with self._lock:
            if expected_runtime is not None and self._runtimes.get(session_id) is not expected_runtime:
                return
            runtime = self._runtimes.pop(session_id, None)
            self._web_search_live.discard(session_id)
            lifetime = self._take_credentials(session_id)
            terminals = [
                self._terminals.pop(key)
                for key in list(self._terminals)
                if key[0] == session_id
            ]
        try:
            self._close_runtime(runtime, lifetime)
        finally:
            for terminal in terminals:
                if terminal.is_running:
                    terminal.finish(None, None)

    def delete_threads_and_close(self, session_id: str, thread_ids: Sequence[str]) -> bool:
        """Delete engine threads through the task's open runtime, in the order given, then close the runtime.

        A records delete calls this before it removes the task's folder, so
        the engine removes each thread from its own store (Codex's
        ``thread/delete``, the call that discards an unpublished fork).
        Returns False, after closing nothing, when the task has no open
        runtime. A failed delete raises, and the runtime still closes.
        """
        with self.session_lock(session_id):
            with self._lock:
                runtime = self._runtimes.get(session_id)
            if runtime is None or runtime.is_closed:
                return False
            try:
                for thread_id in thread_ids:
                    runtime.discard_unpublished_fork(thread_id)
            finally:
                self.close_locked(session_id)
        return True

    def discard_if_closed(self, session_id: str, runtime: EngineSession) -> None:
        if not runtime.is_closed:
            return
        with self._lock:
            if self._runtimes.get(session_id) is not runtime:
                return
            self._runtimes.pop(session_id, None)
            self._web_search_live.discard(session_id)
            lifetime = self._take_credentials(session_id)
        self._close_runtime(runtime, lifetime)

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
        fork_deadline = monotonic() + _FORK_SHUTDOWN_GRACE_SECONDS
        with self._lock:
            self._closed = True
            writers = [
                (key, self._runtimes[key], self.session_lock(key))
                for key in self._fork_writers if key in self._runtimes
            ]
            runtimes = [
                (self._runtimes.pop(key), self._take_credentials(key))
                for key in list(self._runtimes) if key not in self._fork_writers
            ]
            terminals = list(self._terminals.values())
            self._terminals.clear()
            self._web_search_live.clear()
        try:
            with ExitStack() as closing:
                for runtime, lifetime in runtimes:
                    closing.callback(self._close_runtime, runtime, lifetime)
        finally:
            for terminal in terminals:
                if terminal.is_running:
                    terminal.finish(None, None)
            for session_id, runtime, lock in writers:
                if lock.acquire(timeout=max(0.0, fork_deadline - monotonic())):
                    lock.release()
                    continue
                # A stalled fork or delete RPC needs its connection closed to
                # wake up. Atomically claim only the writer shutdown observed.
                with self._lock:
                    if self._runtimes.get(session_id) is not runtime:
                        continue
                    del self._runtimes[session_id]
                    lifetime = self._take_credentials(session_id)
                try:
                    self._close_runtime(runtime, lifetime)
                except Exception:
                    logger.exception("Failed to close a stalled fork writer for task %s", session_id)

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
