"""A running hosted Claude Code agent's model and effort picks, which its
info line and its composer save (``SESSION_PICKS_PATH``).

A pick reaches the agent only when desktop main next starts its process again
(``cowork.factory.relaunch``), as ``--model`` and ``--effort``, with Ultracode
beside the effort. Cowork never types ``/model`` or ``/effort`` into the
agent's terminal and never sets ``CLAUDE_CODE_EFFORT_LEVEL``, so the running
process keeps its own model and level until then. The window asks for that
start once the agent is at rest (``agent_rest.picks_restart_due``), or at once
on Restart now.

The composer sends its whole pick. A null model keeps the agent's model, and a
null effort is Default effort, which the resume passes as no ``--effort``.
Desktop main passes Ultracode only beside ``--effort``, so Ultracode on a
Default effort rides on a level of its own: the one the tab already carries
it at, else the level the agent's process runs at. A write that turns on or
keeps Ultracode with no such level is refused, since the resume would never
pass it.

A save stores the window's ``model.changed`` and ``effort.changed``, each only
when its value changed, so the agent's pick on its Agents row and in the Inbox
moves at once (``session_state``). The relaunch takes the model from that pick
(``relaunch._model_picked_since_turn``), Ultracode from that pick too, and the
effort from the tab's ``resume_effort``, which the save sets. Two rules drop a
pick that the conversation already carries, and each keeps a composer pick
until a later launch takes it: ``_model_picked_since_turn`` counts only a turn
of a later launch as a reply on the pick, and
``resume_effort.observe_stop_effort`` clears no pick on a Stop at the level the
process ran at when the pick was saved, which the ``effort.changed`` keeps as
its ``running_effort``.
"""

from typing import NamedTuple

from sqlmodel import Session

from cowork.factory.event_stream import UnknownSession, append_in_transaction
from cowork.factory.events import EffortChanged, EffortChangedData, HarnessPick, ModelChanged, ModelChangedData
from cowork.factory.models import FactoryHostedTab, FactorySessionRow
from cowork.factory.notifier import notifier_for
from cowork.factory.resume_effort import running_level
from cowork.factory.schemas import SessionPicks, SessionPicksWrite
from cowork.factory.session_launches import last_launch_state_in_transaction, registered_on
from cowork.factory.session_state import SessionProjection
from cowork.factory.write_path import write_transaction


class PicksLocked(Exception):
    """The window can't change this agent's picks (``SESSION_PICKS_LOCKED``)."""


class EffortRequired(Exception):
    """The write keeps Ultracode on with no level for the resume to pass it
    beside (``SESSION_PICKS_EFFORT_REQUIRED``)."""


def save_session_picks(*, db_uri: str, owner: str, session_id: str, write: SessionPicksWrite) -> SessionPicks:
    """Save ``write`` for ``owner``'s hosted Claude Code agent and answer its
    picks after the save. A write that changes neither the pick nor what the
    next resume passes stores nothing.

    Raises ``UnknownSession`` for a session that isn't one of ``owner``'s
    agents. Raises ``PicksLocked`` for another harness's agent; a Done agent,
    whose row takes no event (``session_state.reduce_session``); a Claude
    Code agent whose newest launch's process hasn't registered, since its
    spawn sets the tab's resume effort (``hosted_tabs.record_spawned``) and
    would replace the pick; and a coordinator whose newest launch is open,
    whose picks stay as they are while it runs. Raises ``EffortRequired`` for
    Ultracode with no level to ride on. Each refusal writes nothing.
    """
    with write_transaction(db_uri=db_uri) as db:
        published = save_picks_in_transaction(db=db, owner=owner, session_id=session_id, write=write)
        saved = SessionProjection.model_validate(db.get(FactorySessionRow, session_id).projection).pick
    if published:
        notifier_for(db_uri=db_uri).publish()
    return SessionPicks(model=saved.model, effort=saved.effort, ultracode=saved.ultracode)


def picks_take_a_save(*, db: Session, owner: str, session_id: str) -> bool:
    """Whether the agent's picks take a save now, so a control that saves them shows only while they do."""
    try:
        _agent_taking_picks(db=db, owner=owner, session_id=session_id)
    except (UnknownSession, PicksLocked):
        return False
    return True


def save_picks_in_transaction(*, db: Session, owner: str, session_id: str, write: SessionPicksWrite) -> bool:
    """``save_session_picks`` in the caller's write, with its refusals. Answers whether it stored an event,
    which the caller publishes once its write commits."""
    taking = _agent_taking_picks(db=db, owner=owner, session_id=session_id)
    return _save(db=db, stored=taking.stored, agent=taking.agent, tab=taking.tab, launch_seq=taking.launch_seq, write=write)


class _TakingPicks(NamedTuple):
    stored: FactorySessionRow
    agent: SessionProjection
    tab: FactoryHostedTab
    launch_seq: int


def _agent_taking_picks(*, db: Session, owner: str, session_id: str) -> _TakingPicks:
    """The agent whose picks take a save now, with its tab and the launch its process runs. Raises
    ``UnknownSession`` and ``PicksLocked`` for every other agent."""
    stored = db.get(FactorySessionRow, session_id)
    if stored is None or stored.user_id != owner:
        raise UnknownSession(session_id)
    agent = SessionProjection.model_validate(stored.projection)
    if agent.harness != "claude_code" or agent.state == "done":
        raise PicksLocked(session_id)
    tab = db.get(FactoryHostedTab, session_id)
    newest = last_launch_state_in_transaction(session=db, session_id=session_id)
    if tab is None or newest is None:
        raise PicksLocked(session_id)
    launch, launch_open = newest
    if launch_open and (agent.flow_agent == "coordinator" or not registered_on(launch=launch, tab=tab)):
        raise PicksLocked(session_id)
    return _TakingPicks(stored=stored, agent=agent, tab=tab,
                        launch_seq=tab.launch_seq if tab.launch_seq is not None else launch.seq)


def _resume_effort(
    *, write: SessionPicksWrite, pick: HarnessPick, tab: FactoryHostedTab, running: str | None,
) -> str | None:
    """The level the next resume passes as ``--effort`` after ``write``: the
    effort the write names. A null effort is Default effort, which passes
    none, except that Ultracode on a pick that was already Default rides on
    the level the tab carries it at, else on the level the process runs at.
    None when no level is known."""
    if write.effort is not None:
        return write.effort
    if write.ultracode and pick.effort is None:
        return tab.resume_effort or running
    return None


def _save(
    *, db: Session, stored: FactorySessionRow, agent: SessionProjection, tab: FactoryHostedTab, launch_seq: int,
    write: SessionPicksWrite,
) -> bool:
    """Store the changed picks and set the tab's, in the caller's transaction. Answers whether it stored an event.
    Raises ``EffortRequired`` before it stores anything."""
    pick = agent.pick
    running = running_level(db=db, tab=tab, launch_seq=launch_seq)
    resume_effort = _resume_effort(write=write, pick=pick, tab=tab, running=running)
    if write.ultracode and resume_effort is None:
        raise EffortRequired(agent.session_id)
    published = False
    model = write.model if write.model is not None else pick.model
    if model != pick.model:
        append_in_transaction(session=db, event=ModelChanged(
            user_id=stored.user_id, project_id=stored.project_id, session_id=agent.session_id,
            work_item_id=agent.work_item_id, harness="claude_code", source="window",
            data=ModelChangedData(from_model=pick.model, to_model=model, by="window"),
        ))
        published = True
    if write.effort == pick.effort and write.ultracode == pick.ultracode and resume_effort == tab.resume_effort:
        return published
    append_in_transaction(session=db, event=EffortChanged(
        user_id=stored.user_id, project_id=stored.project_id, session_id=agent.session_id,
        work_item_id=agent.work_item_id, harness="claude_code", source="window",
        data=EffortChangedData(
            from_effort=pick.effort, to_effort=write.effort, ultracode=write.ultracode, running_effort=running,
        ),
    ))
    tab.resume_effort = resume_effort
    tab.ultracode = write.ultracode
    db.add(tab)
    return True
