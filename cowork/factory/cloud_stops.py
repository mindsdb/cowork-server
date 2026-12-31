"""Stop in org mode, where the agent's author isn't the only one who may stop it.

The author stops their own agent. The project's owner and the organization's admins stop any agent in a project they
see, since the agent runs on the organization's money and in the owner's project. Nobody else does, and stopping gives
nobody a right to send to the agent or to resume it.

No process runs an agent in org mode yet, so the write that asks for the stop also records it: nothing is left to end.
Desktop main's Stop (``cowork.factory.stop_commands``) waits for a key it sends to the agent's terminal instead.
"""

from __future__ import annotations

from uuid import UUID, uuid4

from sqlmodel import Session

from cowork.db.scoped import ScopedSession
from cowork.factory.access import RecordOwner, readable_owner, session_owner
from cowork.factory.ask_broker import get_ask_broker, withdraw_for_session_event
from cowork.factory.caller import caller_scope
from cowork.factory.event_stream import append_in_transaction
from cowork.factory.events import Stopped, StoppedData, StopRequested, StopRequestedData
from cowork.factory.models import FactorySessionRow
from cowork.factory.notifier import notifier_for
from cowork.factory.session_launches import launch_for_sequence
from cowork.factory.session_state import INACTIVE_SESSION_STATES, SessionProjection
from cowork.factory.write_path import write_transaction
from cowork.services.project_access import owns_project, visible_project_or_none

#: The states of a launch that has run no turn yet, so its agent has nothing to stop.
_STARTING_STATES = frozenset({"starting", "waiting_on_trust", "waiting_on_setup", "waiting_on_approval"})


class NoSuchAgent(ValueError):
    """No agent the caller can see has this id."""


class NotTheirsToStop(ValueError):
    """The caller sees the agent, and is neither its author, nor its project's owner, nor an organization admin."""


class AgentStarting(ValueError):
    """The agent has run no turn yet."""


def stop_agent(*, db_uri: str, session_id: str, launch_seq: int | None, by_admin: bool) -> None:
    """Stop the agent for the caller. ``by_admin`` says that the caller manages the organization, which their scope
    doesn't carry. An agent that already stopped or ended stays as it is.

    Who may stop is read inside the write, since a project can change hands while the write waits for its lock. The
    stop's events are the author's, as the agent is, and ``stopped_by`` names anyone else.

    Raises ``NoSuchAgent``, ``NotTheirsToStop``, ``AgentStarting``, ``LaunchSequenceError`` when ``launch_seq`` isn't
    the agent's newest launch, or ``MindsHubUnreachable`` while the caller's teams are unknown."""
    caller = str(caller_scope().user_id)
    with write_transaction(db_uri=db_uri) as session:
        owner = _stoppable(session=session, session_id=session_id, caller=caller, by_admin=by_admin)
        launch_for_sequence(session=session, session_id=session_id, expected_seq=launch_seq)
        row = SessionProjection.model_validate(session.get(FactorySessionRow, session_id).projection)
        if row.state in INACTIVE_SESSION_STATES:
            return
        if row.state in _STARTING_STATES:
            raise AgentStarting
        withdrawn = _record_stop(session=session, row=row, owner=owner, caller=caller)
    notifier_for(db_uri=db_uri).publish()
    if withdrawn:
        get_ask_broker(db_uri=db_uri).release_closed(ask_ids=withdrawn)


def _stoppable(*, session: Session, session_id: str, caller: str, by_admin: bool) -> RecordOwner:
    owner = readable_owner(session=session, owner=session_owner(session=session, session_id=session_id), reader=caller)
    if owner is None:
        raise NoSuchAgent
    if owner.author == caller or by_admin:
        return owner
    scoped = ScopedSession(session, caller_scope())
    project = visible_project_or_none(scoped, UUID(owner.project_id))
    if project is None or not owns_project(scoped, project):
        raise NotTheirsToStop
    return owner


def _record_stop(*, session: Session, row: SessionProjection, owner: RecordOwner, caller: str) -> list[str]:
    """Append the stop and withdraw the asks that wait for the agent, and answer their ids. A submitted sign-off
    stays, as at the desktop's Stop."""
    by_author = owner.author == caller
    stopped_by = None if by_author else caller
    scope = dict(
        session_id=row.session_id, user_id=owner.author, project_id=owner.project_id, work_item_id=row.work_item_id,
        harness=row.harness, harness_session_id=row.harness_session_id,
        # A window reads its own source as the author's click.
        source="window" if by_author else "sidecar",
    )
    # A stop that is already asked for is the one this carries out, unless it is a Pause, which Stop replaces.
    asked = row.stop_attempt
    attempt_id = asked.id if asked is not None and asked.how == "now" else str(uuid4())
    append_in_transaction(session=session, event=StopRequested(
        **scope, data=StopRequestedData(attempt_id=attempt_id, stopped_by=stopped_by),
    ))
    stopped = Stopped(**scope, data=StoppedData(
        attempt_id=attempt_id, how="now", no_process=True, stopped_by=stopped_by,
    ))
    # Resume refuses an agent with an open ask, so they close before the stop is recorded.
    withdrawn = withdraw_for_session_event(session=session, event=stopped, keeps_sign_off=True)
    append_in_transaction(session=session, event=stopped)
    return withdrawn
