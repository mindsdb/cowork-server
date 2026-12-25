from __future__ import annotations

from functools import partial

from cowork.coding.contracts import (
    CodingEvent, CodingSession, EventType, ModeTurnRequest, PermissionMode, SessionStatus,
)
from cowork.coding.control_errors import StateConflict
from cowork.coding.engines.base import EngineCredentials


class CodingPlanningOperations:
    def _hold_factory_plan(self, session_id: str) -> None:
        """Move a Factory writer whose newest plan has no used go back to plan task mode
        (cowork.factory.engine_plan_go.hold_revised_plan)."""
        if self.factory_db_uri is None:
            return
        from cowork.factory.engine_plan_go import hold_revised_plan

        hold_revised_plan(db_uri=self.factory_db_uri, session_id=session_id, service=self)

    def _send_factory_build(self, session_id: str, credentials: EngineCredentials) -> None:
        """Start a Factory writer's build turn once its plan has the go (cowork.factory.engine_plan_go.send_build_turn).

        A turn's end calls it, and nothing calls it again until the next turn ends, so a permission the person picks
        just as the turn ends, which makes Code refuse the send, gets a second try that reads the pick.
        """
        if self.factory_db_uri is None:
            return
        from cowork.factory.engine_plan_go import send_build_turn

        send = partial(send_build_turn, db_uri=self.factory_db_uri, session_id=session_id, service=self,
                       credentials=credentials)
        try:
            send()
        except StateConflict:
            send()

    def return_to_plan(self, session_id: str) -> CodingSession:
        """Move an idle task back to plan task mode without starting a turn.

        Closing the runtime makes the next turn open a new one, which takes its
        sandbox from the task mode, as a mode turn's does. The close also ends
        the task's terminals (RuntimeManager.close_locked), where a mode turn
        refuses while one runs. Only a Factory writer's plan hold calls this
        (cowork.factory.engine_plan_go.hold_revised_plan), and the desktop
        starts no terminal in such a task: it opens task terminals only from
        Code view, which hides Factory-owned tasks (cowork's CodeView.tsx).
        The Factory also closes an idle engine task's terminals before it
        hands over its folder (park_idle_engine,
        cowork/factory/engine_branch_use.py:115).
        """
        with self.runtimes.session_lock(session_id):
            with self._maintenance_session(
                session_id, "Wait for this turn to finish before changing mode", writes_workspace=False,
            ) as session:
                if self._is_remote(session):
                    raise ValueError("Plan mode is available on this computer only")
                self.runtimes.close_locked(session_id)
                return self.store.update_session(session_id, lambda current: setattr(current, "task_mode", "plan"))

    def submit_mode_turn(
        self, session_id: str, request: ModeTurnRequest, credentials: EngineCredentials, *,
        permission_mode: PermissionMode | None = None,
    ) -> CodingSession:
        """Change mode and start its turn under the same lifecycle reservation.

        A failed start restores the previous mode. The event-count precondition
        prevents two windows from approving a superseded plan.

        ``permission_mode`` is the permission a Factory writer's plan go builds
        in when the person picked none for the task
        (cowork.factory.engine_plan_go.send_build_turn), never a field of a
        window's request. A pick, one made while the last turn ran included,
        takes its place. The build's permission is saved with the task mode, and
        the commands the task was allowed for good end there. A failed start
        restores what the task held.
        """
        with self.runtimes.session_lock(session_id):
            with self._maintenance_session(session_id, "Wait for this turn to finish before changing mode") as session:
                if self._is_remote(session):
                    raise ValueError("Plan mode is available on this computer only")
                if session.event_count != request.expected_event_count:
                    raise StateConflict("This task changed. Review the latest plan and try again")
                if self.runtimes.terminal_is_running(session_id):
                    raise StateConflict("Stop the task terminal before changing mode")
                if session.task_mode == "plan" and request.task_mode == "build":
                    from cowork.factory.engine_mcp import with_factory_ownership
                    from cowork.factory.engine_plan_go import build_turn_allowed

                    # A task stored before the Factory marker carries none, so read the launch for it too.
                    factory_owned = session.factory_owned or with_factory_ownership(
                        db_uri=self.factory_db_uri, tasks=[session],
                    )[0].factory_owned
                    if factory_owned and not build_turn_allowed(db_uri=self.factory_db_uri, session_id=session_id):
                        raise StateConflict("This agent builds once its plan is approved. Approve its plan in the Inbox, "
                                            "and Cowork starts the build itself")
                target = session.model_copy(update={"task_mode": request.task_mode})
                intent = self._validated_command_intent(target, request.prompt, request.attachments)
                if intent.runs_immediately or intent.is_compaction:
                    raise ValueError("Send an instruction to change modes; run this command without changing mode")
                values: dict = {"task_mode": request.task_mode}
                if permission_mode is not None:
                    values |= {"permission_mode": session.picked_permission_mode or permission_mode,
                               "next_permission_mode": None, "command_approval_grants": []}
                previous = {name: getattr(session, name) for name in values}

                def change(current: CodingSession) -> None:
                    for name, value in values.items():
                        setattr(current, name, value)

                self.runtimes.close_locked(session_id)
                changed = self._save_config(session, values, change)
                try:
                    return self._submit_turn(
                        session_id, request.prompt, credentials, request.attachments,
                        maintenance_reserved=True, continue_completed=True,
                    )
                except Exception as exc:
                    def restore(current: CodingSession) -> None:
                        for name, value in previous.items():
                            setattr(current, name, value)
                        # Rejected preflight leaves the previous run unchanged.
                        # Worker-start failures already have a failed run and
                        # retain the normal recovery flow instead.
                        if current.status == SessionStatus.ready:
                            current.status = session.status
                            current.last_error = session.last_error

                    self._save_config(changed, previous, restore)
                    self._emit(session_id, CodingEvent(
                        type=EventType.session, title="Could not change task mode",
                        text=str(exc), phase="failed",
                    ))
                    raise
