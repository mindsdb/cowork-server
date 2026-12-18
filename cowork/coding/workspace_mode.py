"""Choose the workspace mode a new task runs in.

The server owns this choice so a desktop and a web runtime computer resolve
the same request the same way, and a client can leave the mode unset.
"""

from __future__ import annotations

import sys

from cowork.coding.contracts import (
    WorkspaceMode,
    WorkspaceModeOptions,
    WorkspaceReasonCode,
)

# An in-place task relies on Codex's sandbox to keep writes inside the user's
# folder. Windows additionally needs explicit setup for the chosen folder.
_IN_PLACE_PLATFORMS = frozenset({"darwin", "linux"})
# Like Claude Code and the Codex app, a task works in the user's folder unless
# it asks for a worktree; isolation is opt-in.


class WorkspaceModeUnavailable(ValueError):
    """This computer cannot prepare the requested mode at all."""

    def __init__(self, message: str, reason: WorkspaceReasonCode | None = None) -> None:
        super().__init__(message)
        self.reason = reason


def supported_workspace_modes(
    *,
    runs_locally: bool,
    org_mode: bool,
    platform: str | None = None,
    windows_ready: bool = False,
) -> tuple[WorkspaceMode, ...]:
    """Modes the computer running a task can prepare for it.

    A web runtime computer has no user checkout to work in, and on a local
    computer org mode refuses local workspaces altogether.
    """
    system = platform or sys.platform
    if (
        runs_locally
        and not org_mode
        and (system in _IN_PLACE_PLATFORMS or (system == "win32" and windows_ready))
    ):
        return (WorkspaceMode.worktree, WorkspaceMode.in_place)
    return (WorkspaceMode.worktree,)


def resolve_workspace_mode(
    requested: WorkspaceMode | None,
    project_default: WorkspaceMode | None,
    *,
    runs_locally: bool,
    org_mode: bool,
    platform: str | None = None,
    windows_ready: bool = False,
) -> WorkspaceMode:
    """Return the mode for a new task.

    An explicit request must be honoured or refused; a project default is a
    preference, so a computer that cannot honour it falls back to its own
    default.
    """
    supported = supported_workspace_modes(
        runs_locally=runs_locally,
        org_mode=org_mode,
        platform=platform,
        windows_ready=windows_ready,
    )
    if requested is not None:
        if requested not in supported:
            raise _unsupported(requested, runs_locally=runs_locally, org_mode=org_mode)
        return requested
    if project_default is not None and project_default in supported:
        return project_default
    return (
        WorkspaceMode.in_place
        if WorkspaceMode.in_place in supported
        else WorkspaceMode.worktree
    )


def workspace_mode_options(
    project_default: WorkspaceMode | None,
    *,
    runs_locally: bool,
    org_mode: bool,
    platform: str | None = None,
    windows_ready: bool = False,
) -> WorkspaceModeOptions:
    """What a client may offer for a new task, resolved the way creation resolves it."""
    context = {
        "runs_locally": runs_locally,
        "org_mode": org_mode,
        "platform": platform,
        "windows_ready": windows_ready,
    }
    supported = supported_workspace_modes(**context)
    options = WorkspaceModeOptions(
        supported=list(supported),
        default=resolve_workspace_mode(None, project_default, **context),
    )
    if WorkspaceMode.in_place in supported:
        return options
    problem = _unsupported(
        WorkspaceMode.in_place, runs_locally=runs_locally, org_mode=org_mode
    )
    return options.model_copy(update=_unavailable(WorkspaceMode.in_place, problem))


def without_in_place(
    options: WorkspaceModeOptions, problem: Exception
) -> WorkspaceModeOptions:
    """``options`` for a folder that cannot be worked in directly."""
    if WorkspaceMode.in_place not in options.supported:
        return options
    return _without(
        options, WorkspaceMode.in_place, **_unavailable(WorkspaceMode.in_place, problem)
    )


def without_worktree(
    options: WorkspaceModeOptions,
    problem: Exception,
    *,
    can_initialize_git: bool = False,
) -> WorkspaceModeOptions:
    """``options`` for a folder a worktree cannot be made from."""
    if WorkspaceMode.worktree not in options.supported:
        return options.model_copy(update={"can_initialize_git": can_initialize_git})
    return _without(
        options,
        WorkspaceMode.worktree,
        **_unavailable(WorkspaceMode.worktree, problem),
        can_initialize_git=can_initialize_git,
    )


def _unavailable(mode: WorkspaceMode, problem: Exception) -> dict[str, object]:
    """The option fields saying why ``mode`` is refused: text, and a code where there is one."""
    reason = getattr(problem, "reason", None)
    return {
        f"{mode.value}_unavailable_reason": str(problem),
        f"{mode.value}_unavailable_code": reason
        if isinstance(reason, WorkspaceReasonCode)
        else None,
        f"{mode.value}_unavailable_folder": getattr(problem, "folder", None),
    }


def _without(
    options: WorkspaceModeOptions, mode: WorkspaceMode, **update: object
) -> WorkspaceModeOptions:
    supported = [item for item in options.supported if item != mode]
    default = (
        options.default
        if options.default in supported
        else (supported[0] if supported else None)
    )
    return options.model_copy(
        update={"supported": supported, "default": default, **update}
    )


def _unsupported(
    mode: WorkspaceMode, *, runs_locally: bool, org_mode: bool
) -> WorkspaceModeUnavailable:
    if mode == WorkspaceMode.in_place:
        if org_mode or not runs_locally:
            return WorkspaceModeUnavailable(
                "Tasks on another computer run in an isolated worktree; choose Worktree",
                WorkspaceReasonCode.in_place_other_computer,
            )
        return WorkspaceModeUnavailable(
            "Running a task in the original folder is not available on this platform yet; choose Worktree",
            WorkspaceReasonCode.in_place_unsupported_platform,
        )
    return WorkspaceModeUnavailable(
        f"This computer cannot prepare a {mode.value} workspace"
    )
