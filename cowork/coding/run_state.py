from __future__ import annotations

from cowork.coding.contracts import CodingSession, SessionStatus, utc_now
from cowork.coding.control_errors import StateConflict
from cowork.coding.control_models import TERMINAL_RUN_STATUSES, RunStatus, TaskRun

_ALLOWED_TRANSITIONS: dict[RunStatus, frozenset[RunStatus]] = {
    RunStatus.queued: frozenset({RunStatus.preparing, RunStatus.cancelled, RunStatus.failed}),
    RunStatus.preparing: frozenset({
        RunStatus.ready,
        RunStatus.cancelled,
        RunStatus.failed,
        RunStatus.interrupted,
        RunStatus.recovering,
    }),
    RunStatus.ready: frozenset({
        RunStatus.running,
        RunStatus.completed,
        RunStatus.cancelled,
        RunStatus.failed,
        RunStatus.recovering,
    }),
    RunStatus.running: frozenset({
        RunStatus.awaiting_approval,
        RunStatus.completed,
        RunStatus.ready,
        RunStatus.cancelled,
        RunStatus.interrupted,
        RunStatus.failed,
        RunStatus.recovering,
    }),
    RunStatus.awaiting_approval: frozenset({
        RunStatus.running,
        RunStatus.ready,
        RunStatus.completed,
        RunStatus.cancelled,
        RunStatus.interrupted,
        RunStatus.failed,
        RunStatus.recovering,
    }),
    RunStatus.interrupted: frozenset({RunStatus.recovering, RunStatus.cancelled, RunStatus.failed}),
    RunStatus.recovering: frozenset({
        RunStatus.preparing,
        RunStatus.ready,
        RunStatus.running,
        RunStatus.cancelled,
        RunStatus.failed,
    }),
    RunStatus.completed: frozenset(),
    RunStatus.cancelled: frozenset(),
    RunStatus.failed: frozenset({RunStatus.recovering}),
}


class InvalidRunTransition(StateConflict):
    pass


def transition_run(run: TaskRun, target: RunStatus, *, error: str | None = None) -> TaskRun:
    """Apply the one canonical Task Run transition table."""
    if target == run.status:
        return run
    if target not in _ALLOWED_TRANSITIONS[run.status]:
        raise InvalidRunTransition(f"Task Run cannot move from {run.status.value} to {target.value}")
    return _record_transition(run, target, error=error)


def close_abandoned_local_run(run: TaskRun, local_id: str, session: CodingSession | None) -> None:
    """Close work owned by the previous local process after an unclean shutdown."""
    if run.computer_id != local_id or run.status in TERMINAL_RUN_STATUSES:
        return
    if run.status == RunStatus.interrupted:
        run.lease_id = None
        run.lease_expires_at = None
        return
    if run.status == RunStatus.ready and (session is None or session.status == SessionStatus.ready):
        return
    # _emit saves a turn's session before its run. If a final result made it
    # to disk before the crash, keep it. Otherwise the local work died.
    target = RunStatus.interrupted
    error = None
    if session is not None and session.status.value in TERMINAL_RUN_STATUSES:
        target = RunStatus(session.status.value)
        error = session.last_error
    _record_transition(run, target, error=error, release_lease=True)


def _record_transition(run: TaskRun, target: RunStatus, *, error: str | None, release_lease: bool = False) -> TaskRun:
    now = utc_now()
    run.status = target
    run.updated_at = now
    run.last_error = error
    if target == RunStatus.running and run.started_at is None:
        run.started_at = now
    if target in TERMINAL_RUN_STATUSES:
        run.finished_at = now
        release_lease = True
    if release_lease:
        run.lease_id = None
        run.lease_expires_at = None
    return run
