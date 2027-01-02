from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, Protocol

from cowork.coding.contracts import (
    CodingEvent,
    EngineCapabilities,
    ExtensionInventory,
    PermissionMode,
    RuntimePlatformStatus,
    TerminalShellPreference,
    TaskMode,
)

# Names the task's model on every inference request, for the proxy to review
# approvals with.
TASK_MODEL_HEADER = "x-cowork-task-model"

# The SDK routes all server requests through this callback, including user input.
ApprovalHandler = Callable[[str, dict[str, Any] | None], dict[str, Any]]
TerminalOutputHandler = Callable[[str, str, bool], None]
TerminalExitHandler = Callable[[int | None, str | None], None]


@dataclass(frozen=True)
class EngineCredentials:
    minds_url: str
    minds_api_key: str
    # Who the key acts for, so ZDR reads name the org (and fall back to its last answer).
    org_id: str = ""
    user_id: str = ""
    # False where the key must not ask MindsHub for ZDR (a self-hosted server's unchosen auth host).
    reads_zdr: bool = True


@dataclass(frozen=True)
class EngineMcpServer:
    """Agent-neutral process contract for a task-scoped MCP server."""

    name: str
    command: str
    args: tuple[str, ...]


@dataclass(frozen=True)
class EngineSessionConfig:
    model: str
    permission_mode: PermissionMode
    task_mode: TaskMode = "build"
    reasoning_effort: str | None = None
    service_tier: str | None = None
    personality: str | None = None
    network_access: bool = False
    web_search: bool = False
    additional_dirs: tuple[str, ...] = ()
    # The Project's extra folders, which are in additional_dirs too. Each one's
    # .claude and .git stay read-only inside it.
    extra_folders: tuple[str, ...] = ()
    # Folders the agent reads and never writes, by real path: a Factory agent's project Library images/.
    read_folders: tuple[str, ...] = ()
    # Server-owned paths recorded when the task workspaces were prepared.
    managed_workspaces: tuple[str, ...] = ()
    backing_repositories: tuple[str, ...] = ()
    # False holds a sandboxed task to read-only while it has no starting commit.
    writes_allowed: bool = True
    developer_instructions: str = ""
    skill_roots: tuple[str, ...] | None = None
    factory_skill_names: tuple[str, ...] = ()
    environment: tuple[tuple[str, str], ...] = ()
    session_id: str = ""
    cowork_root: str = ""
    # The local integration MCP server serves a Code Project's connections.
    # A folder task has none, and the server would start only to exit.
    project_linked: bool = False
    workspace_label: str = ""
    inference_base_url: str = ""
    inference_api_key: str = ""
    mcp_servers: tuple[EngineMcpServer, ...] = ()
    factory_mcp: EngineMcpServer | None = None
    factory_ports: tuple[tuple[str, int], ...] = ()
    # Factory validates the writer's hold or the reader's detached folders before granting these paths.
    factory_workspaces: tuple[str, ...] = ()
    # The task is a sub-session that may write, so its detached folders in factory_workspaces are its to change.
    factory_writes_own_folders: bool = False
    # The connected worker keeps its identity and run credentials beside its coding tree.
    worker_storage_root: str | None = None
    # Fork this source thread in the new runtime, which owns the resulting child.
    fork_from_thread_id: str | None = None
    windows_local: bool = False


@dataclass(frozen=True)
class EngineInputReference:
    name: str
    path: str
    kind: str
    resource_id: str | None = None
    relative_path: str | None = None
    line_start: int | None = None
    line_end: int | None = None
    content_hash: str | None = None



class SteerOutcome:
    """A steer the engine has not confirmed within the deadline.

    The instruction may still be applied once the engine answers, so the
    caller records it as unconfirmed and learns the result through
    ``on_settled`` instead of reporting a rejection that could turn out wrong.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._settled: tuple[bool, str] | None = None
        self._callbacks: list[Callable[[bool, str], None]] = []

    @property
    def settled(self) -> tuple[bool, str] | None:
        with self._lock:
            return self._settled

    def settle(self, ok: bool, detail: str = "") -> None:
        with self._lock:
            if self._settled is not None:
                return
            self._settled = (ok, detail)
            callbacks, self._callbacks = self._callbacks, []
        for callback in callbacks:
            callback(ok, detail)

    def on_settled(self, callback: Callable[[bool, str], None]) -> None:
        with self._lock:
            if self._settled is None:
                self._callbacks.append(callback)
                return
            ok, detail = self._settled
        callback(ok, detail)

class EngineSession(Protocol):
    @property
    def session_id(self) -> str: ...

    @property
    def is_closed(self) -> bool: ...

    def start_turn(
        self,
        prompt: str,
        attachments: tuple[EngineInputReference, ...] = (),
    ) -> str: ...

    def start_goal(self, objective: str) -> str: ...

    def resume_goal(self) -> str: ...

    def update_goal(self, action: str, objective: str | None = None) -> dict[str, Any] | None: ...

    def start_review(self) -> str: ...

    def events(self, turn_id: str) -> Iterator[CodingEvent]: ...

    def steer(
        self,
        turn_id: str,
        prompt: str,
        attachments: tuple[EngineInputReference, ...] = (),
    ) -> SteerOutcome | None:
        """Deliver guidance to the active turn.

        Returns None once the engine confirmed it, or a SteerOutcome when the
        engine has not answered within its deadline.
        """
        ...

    def cancel(self, turn_id: str) -> None: ...

    def start_compaction(self) -> str:
        """Start compacting the task's context as a turn of its own, and return its turn ID.

        events() then streams that turn like any other.
        """
        ...

    def goal_status(self) -> dict[str, Any] | None: ...

    def extension_inventory(self) -> ExtensionInventory: ...

    def fork(self, workspace: str, additional_dirs: tuple[str, ...] = ()) -> str: ...

    def discard_unpublished_fork(self, thread_id: str) -> None: ...

    def platform_status(self) -> RuntimePlatformStatus: ...

    def setup_windows_sandbox(self) -> RuntimePlatformStatus: ...

    def start_terminal(
        self,
        process_id: str,
        cols: int,
        rows: int,
        shell: TerminalShellPreference,
        output_handler: TerminalOutputHandler,
        exit_handler: TerminalExitHandler,
    ) -> None: ...

    def write_terminal(self, process_id: str, data_base64: str) -> None: ...

    def resize_terminal(self, process_id: str, cols: int, rows: int) -> None: ...

    def stop_terminal(self, process_id: str) -> None: ...

    def close(self) -> None: ...


class CodingEngine(Protocol):
    id: str

    def capabilities(self) -> EngineCapabilities: ...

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
    ) -> EngineSession: ...

    def discover_models(self, credentials: EngineCredentials) -> list[str]: ...
