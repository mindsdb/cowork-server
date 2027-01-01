"""Read the launch that currently owns a Factory session's identity."""

import logging
import re
from collections.abc import Collection
from itertools import batched
from pathlib import PurePath
from typing import NamedTuple, cast

from pydantic import ValidationError
from sqlalchemy import and_, case, func, or_, true, tuple_
from sqlalchemy.orm import aliased
from sqlalchemy.sql.elements import ColumnElement
from sqlmodel import Session, col, select
from sqlmodel.sql.expression import SelectOfScalar

from cowork.capability_tokens import SessionScope
from cowork.factory.contract import LaunchMode
from cowork.factory.coordinator_successors import visible_coordinator
from cowork.factory.events import NOT_BACK_REASON, USER_END_REASONS, Harness, SessionLaunchingData
from cowork.factory.library_listing import listed
from cowork.factory.models import (
    FactoryClaudeHookState, FactoryEventRow, FactoryHostedExit, FactoryHostedTab, FactoryLaunchCancellation,
    FactorySessionRow, LibraryPageRow,
)
from cowork.factory.session_state import STARTING_SESSION_STATES, SessionProjection, SessionRow
from cowork.factory.work_item_contracts import FlowAgent
from cowork.factory.write_path import read_transaction

logger = logging.getLogger(__name__)


def uncancelled_launch() -> ColumnElement[bool]:
    return ~select(FactoryLaunchCancellation.session_id).where(
        FactoryLaunchCancellation.session_id == FactoryEventRow.session_id,
    ).exists()


def continued_predecessors(*, session: Session, candidates: Collection[tuple[str, str, str]]) -> set[tuple[str, str, str]]:
    """The owner, project and previous session of each requested agent that already has a continuation."""
    if not candidates:
        return set()
    previous = col(FactoryEventRow.data)["continues"].as_string()
    keys = (FactoryEventRow.user_id, FactoryEventRow.project_id, previous)
    query = select(*keys).where(
        FactoryEventRow.kind == "session.launching", FactoryEventRow.source == "launcher", uncancelled_launch(),
    )
    found: set[tuple[str, str, str]] = set()
    # Each identity takes three SQL parameters. Bound the query even for older stores with many ended agents.
    for group in batched(candidates, 250):
        rows = session.exec(query.where(tuple_(*keys).in_(group)))
        found.update((owner, project, predecessor) for owner, project, predecessor in rows)
    return found


def session_boundary(row: type[FactoryEventRow]) -> ColumnElement[bool]:
    """Identify a launcher start or an adapter's authoritative process-exit event."""
    # Adapters publish session.ended on process exit. Clear and in-process
    # resume end a conversation only; neither replaces the launch.
    return or_(
        and_(row.kind == "session.launching", row.source == "launcher"),
        and_(
            row.kind == "session.ended",
            or_(
                col(row.source).in_(("launcher", "hook")),
                and_(row.harness == "codex_engine", row.source == "engine"),
                and_(row.harness == "anton", row.source == "anton_stream"),
            ),
        ),
    )


def opened_the_trust_step(*, launch: FactoryEventRow) -> bool:
    """Whether ``launch`` opened a Codex tab's trust step (``SessionLaunchingData.trust_step``)."""
    # The harness first: an old Claude Code launch can hold a cut-short launch snapshot that fails a whole read,
    # and every Codex tab launch was stored whole.
    return launch.harness == "codex_tab" and SessionLaunchingData.model_validate(launch.data).trust_step


def hosted_launch_mode(*, launch: FactoryEventRow, tab: FactoryHostedTab | None) -> LaunchMode | None:
    """The payer a resume will use. A switch takes effect when the new process registers its tab."""
    if launch.harness != "claude_code":
        return None
    if tab is not None and tab.launch_mode:
        return cast(LaunchMode, tab.launch_mode)
    return launch.data.get("launch_mode") or "own_login"


def registered_on(*, launch: FactoryEventRow, tab: FactoryHostedTab | None) -> bool:
    """Whether a process registered on ``launch``: ``tab``, the session's one hosted-tab row, is on it
    (``hosted_tabs.record_spawned``). Until a process registers, the row stays on an earlier launch, or there is
    none."""
    return tab is not None and tab.launch_seq == launch.seq


def trust_step_in_place(*, launch: FactoryEventRow, tab: FactoryHostedTab | None) -> bool:
    """Whether desktop main ran Codex's trust step in place of the process ``launch`` asked for, as it does while
    Codex doesn't trust Cowork's hooks: in place of a restore's, Resume's or Reopen's ``codex resume``, or of a
    Start again's start line. The process that registered on the launch (``registered_on``, with ``tab`` the
    session's hosted-tab row) said so in its spawn record (``FactoryHostedTab.trust_step``), and the launch didn't
    open the trust step itself (``opened_the_trust_step``). That process runs no agent. In place of a resume the
    launch owes no start line, so desktop main's Start again resumes the agent; in place of a Start again it still
    owes one (``owes_start_line``), so Start again sends it.
    """
    if launch.harness != "codex_tab" or tab is None or not registered_on(launch=launch, tab=tab):
        return False
    return tab.trust_step and not opened_the_trust_step(launch=launch)


def runs_the_trust_step(*, launch: FactoryEventRow, tab: FactoryHostedTab | None) -> bool:
    """Whether the process of the Codex tab launch ``launch`` runs Codex's trust step, which runs no agent: the
    launch opened it (``opened_the_trust_step``), or desktop main opened it in place of the process the launch
    asked for (``trust_step_in_place``). Its own exit, whatever its code, leaves the agent Stopped with its
    folders kept; a quit leaves it, as any quit does, for the next start's restore."""
    return opened_the_trust_step(launch=launch) or trust_step_in_place(launch=launch, tab=tab)


def stored_projection(*, session: Session, session_id: str) -> SessionProjection | None:
    """The agent's row as its projection stores it (``FactorySessionRow.projection``), or None for a session with
    no row. Raises ``ValidationError`` when the stored row no longer reads."""
    stored = session.get(FactorySessionRow, session_id)
    return SessionProjection.model_validate(stored.projection) if stored is not None else None


def reached_harness(*, session: Session, launch: FactoryEventRow, projection: SessionProjection | None) -> bool:
    """Whether this launch's process reached its harness, so that its exit code alone says whether it failed.
    ``projection`` is the agent's stored row (``stored_projection``), which the caller already read.

    The launch's own signals show it ran (``_signaled``). A Codex tab
    whose own ``[otel]`` table keeps Cowork's telemetry out
    (``user_exporter``) may run with no hook and no telemetry, so its exit
    code decides. Any other process that ends before its first event, as at
    a declined trust prompt, failed to start even when its CLI returned 0.
    ``hosted_tabs._project_exit`` and ``hosted_tabs._releases`` both read it,
    so a row that reads Done gives up its folders and one that reads Failed
    keeps them, and a Claude Code launch's owed start line reads it too
    (``owes_start_line``).
    """
    if launch.harness == "codex_tab" and SessionLaunchingData.model_validate(launch.data).telemetry == "user_exporter":
        return True
    return _signaled(session=session, launch=launch, projection=projection)


def _signaled(*, session: Session, launch: FactoryEventRow, projection: SessionProjection | None) -> bool:
    """Whether this launch has evidence of activity, even after a records delete.

    A Codex tab can open an MCP ask with no hook or telemetry. The broker checks the launch when it admits the
    opening (``ask_broker._current_opening``). Settling an older ask and opening a sidecar card prove nothing.
    """
    # A row still in a start state never reached the harness, so the delete removed no start there, and neither
    # did a Stopped row that its resume keeps Stopped until the new process's first start
    # (``awaiting_relaunch_start``).
    reseeded = (projection is not None and projection.reseeded_launch_seq == launch.seq and not projection.starting
                and not (projection.state == "stopped" and projection.awaiting_relaunch_start))
    if reseeded:
        return True
    return session.exec(after_launch(launch=launch).where(or_(
        col(FactoryEventRow.kind).in_(("session.started", "conversation.started", "turn.started", "turn.ended")),
        FactoryEventRow.source == "hook",
        and_(FactoryEventRow.harness == "codex_tab", FactoryEventRow.source == "mcp",
             FactoryEventRow.kind == "ask.opened"),
    )).limit(1)).first() is not None


def _returns_codex_tab(launch: FactoryEventRow) -> bool:
    return launch.harness == "codex_tab" and launch.data.get("relaunch") in (*_BRINGS_BACK, "reopen")


def never_came_back(
    *, session: Session, launch: FactoryEventRow, exit_code: int | None, projection: SessionProjection | None,
) -> bool:
    """Whether the process that ``launch`` opened to bring a Codex tab's agent back exited with an error before the
    agent came back, as when Codex refuses the resume's arguments or no longer has the conversation. ``exit_code`` is
    None for a process that never started. A user's own exporter can explain missing telemetry but cannot prove
    the agent ran. Without a signal the sign-off stays open and Resume tries again."""
    return (_returns_codex_tab(launch) and exit_code != 0
            and not _signaled(session=session, launch=launch, projection=projection))


#: The launch intents whose process gets the go's start line as its launch prompt: the go's own launch and Start again.
_GIVES_START_LINE = (None, "start_again")
#: The relaunch intents that bring the agent's process back on its own conversation, with no start line.
_BRINGS_BACK = ("restore", "resume")


def _claude_start_line_launch(*, session: Session, launch: FactoryEventRow) -> FactoryEventRow | None:
    """The Claude Code launch whose go's start line ``launch``'s process would have run: ``launch`` itself when it is
    the go's first launch or a Start again, which gave its process the line as its launch prompt, or, for a
    restore or Resume, the newest such launch before it, when only restores and Resumes followed it. None after a
    reopen, which starts the agent on its own conversation. Each launch's intent is read from its ``relaunch``
    alone, since an old Claude Code launch can hold a cut-short launch snapshot that fails a whole read."""
    if launch.data.get("relaunch") in _GIVES_START_LINE:
        return launch
    if launch.data.get("relaunch") not in _BRINGS_BACK:
        return None
    relaunch = col(FactoryEventRow.data)["relaunch"].as_string()
    before = session.exec(select(FactoryEventRow).where(
        FactoryEventRow.session_id == launch.session_id, FactoryEventRow.kind == "session.launching",
        FactoryEventRow.source == "launcher", FactoryEventRow.seq < launch.seq,
        or_(relaunch.is_(None), relaunch.not_in(_BRINGS_BACK)),
    ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()
    return before if before is not None and before.data.get("relaunch") in _GIVES_START_LINE else None


def claude_line_unrun(*, session: Session, launch: FactoryEventRow, projection: SessionProjection | None) -> bool:
    """Whether no process of the Claude Code launch ``launch``'s chain ran the go's start line: the launch that gave
    its process the line as its launch prompt (``_claude_start_line_launch``), the go's first launch or the newest
    Start again, has not reached Claude Code (``reached_harness``) through any process since, the restores and
    Resumes that brought such a process back included. Claude Code runs that prompt only once its folder-trust
    prompt clears. ``projection`` is the agent's stored row (``stored_projection``). False after a reopen, which
    starts the agent on its own conversation, whatever ended the launch."""
    origin = _claude_start_line_launch(session=session, launch=launch)
    return origin is not None and not reached_harness(session=session, launch=origin, projection=projection)


def owes_start_line(
    *, session: Session, launch: FactoryEventRow, tab: FactoryHostedTab | None, projection: SessionProjection | None,
) -> bool:
    """Whether the hosted launch ``launch`` still owes the agent its go's start line, which Start again sends.

    A Codex tab's launch owes it when it opened the trust step (``opened_the_trust_step``), or when it is a Start
    again whose start line no process received. Either no process registered on it (``registered_on``, with
    ``tab`` the session's hosted-tab row), as when desktop main lost the relaunch's answer or a step before its
    spawn failed, or the process that registered ran Codex's trust step in place of it (``trust_step_in_place``),
    as desktop main does while Codex doesn't trust Cowork's hooks. End agent doesn't change it; the relaunch reads
    End agent on its own (``ended_by_user_in_transaction``).

    A Claude Code launch owes it while no process since the go or the newest Start again reached Claude Code
    (``claude_line_unrun``) and no ``session.ended`` follows the launch, so its row reads a start state, as waiting
    on trust. Desktop main's kept stop, a quit, leaves the launch owing. A process that exited on its own, as when
    the person declined the prompt, and End agent both end the launch, so it owes nothing: the Failed row's Resume
    sends the line instead (``relaunch``). ``projection`` is the agent's stored row (``stored_projection``), which
    only a Claude Code launch reads."""
    if opened_the_trust_step(launch=launch):
        return True
    if launch.harness == "claude_code":
        return claude_line_unrun(session=session, launch=launch, projection=projection) and session.exec(
            after_launch(launch=launch).where(FactoryEventRow.kind == "session.ended").limit(1),
        ).first() is None
    if launch.harness != "codex_tab":
        return False
    data = SessionLaunchingData.model_validate(launch.data)
    if data.relaunch == "start_again":
        return not registered_on(launch=launch, tab=tab) or trust_step_in_place(launch=launch, tab=tab)
    # A coordinator's reviewed line is still owed if trust changed between its go and its first spawn.
    return data.replaces is not None and trust_step_in_place(launch=launch, tab=tab)


def started_no_agent(*, session: Session, launch: FactoryEventRow, tab: FactoryHostedTab | None) -> bool:
    """Whether no agent ran in the hosted launch ``launch``, with ``tab`` the session's hosted-tab row: the launch
    still owes the agent its go's start line (``owes_start_line``), or desktop main ran Codex's trust step in place
    of the process the launch asked for (``trust_step_in_place``), or the launcher recorded a refused return.
    Unless the user chose End agent (``ended_by_user_in_transaction``), Start again or Resume still starts the
    agent, so Run again would start a second agent beside it."""
    # Only a Claude Code launch reads the agent's stored row.
    projection = (stored_projection(session=session, session_id=launch.session_id)
                  if launch.harness == "claude_code" else None)
    if owes_start_line(session=session, launch=launch, tab=tab, projection=projection) or trust_step_in_place(
        launch=launch, tab=tab,
    ):
        return True
    # Sign off can arrive after the exit, while the Plan still needs to create the ticket. Only the launcher
    # can report a refused return on this launch. A hook can supply any end reason.
    return _returns_codex_tab(launch) and session.exec(after_launch(launch=launch).where(
        FactoryEventRow.kind == "session.ended", FactoryEventRow.source == "launcher",
        col(FactoryEventRow.data)["reason"].as_string() == NOT_BACK_REASON,
    ).limit(1)).first() is not None


def _may_owe(row: SessionRow) -> bool:
    """Whether the hosted agent's row can name a launch that owes the go's start line (``owes_start_line``): any
    Codex tab's, and a Claude Code agent's only while it reads a start state or Stopped, since the first sign that a
    process reached Claude Code moves the row on, and an end leaves it Failed or Done."""
    if row.harness == "claude_code":
        return row.state in STARTING_SESSION_STATES or row.state == "stopped"
    return row.harness == "codex_tab"


def start_lines_owed_in_transaction(*, session: Session, rows: Collection[SessionRow]) -> set[str]:
    """The sessions among ``rows`` whose newest launch, the one each row names in ``launch_seq``, owes the agent
    its go's start line (``owes_start_line``), read in the caller's transaction. Only a hosted agent's row, Claude
    Code's or a Codex tab's, can be one, and a Claude Code agent's only while it can owe (``_may_owe``), so no
    read runs for an agent that reached Claude Code or ended. A launch or row whose data no longer reads is logged
    and left out, so the other rows still read."""
    named = {row.launch_seq: row.session_id for row in rows if row.launch_seq is not None and _may_owe(row)}
    if not named:
        return set()
    launches = session.exec(select(FactoryEventRow).where(
        col(FactoryEventRow.seq).in_(named.keys()), FactoryEventRow.kind == "session.launching",
        FactoryEventRow.source == "launcher",
    )).all()
    tabs = {tab.tab_id: tab for tab in session.exec(select(FactoryHostedTab).where(
        col(FactoryHostedTab.tab_id).in_(named.values()),
    ))}
    owed: set[str] = set()
    for launch in launches:
        if launch.session_id is None or named[launch.seq] != launch.session_id:
            continue
        try:
            # Only a Claude Code launch reads the agent's stored row.
            projection = (stored_projection(session=session, session_id=launch.session_id)
                          if launch.harness == "claude_code" else None)
            if owes_start_line(session=session, launch=launch, tab=tabs.get(launch.session_id), projection=projection):
                owed.add(launch.session_id)
        except ValidationError:
            logger.warning(
                "factory agent row skipped a launch whose data does not read",
                extra={"event": "agent_row_launch_unreadable", "session_id": launch.session_id, "seq": launch.seq},
            )
    return owed


def _launch_is_active() -> ColumnElement[bool]:
    later = aliased(FactoryEventRow)
    later_boundary = select(later.seq).where(
        later.session_id == FactoryEventRow.session_id,
        session_boundary(later),
        later.seq > FactoryEventRow.seq,
    ).exists()
    closed_tab = select(FactoryHostedTab.tab_id).where(
        FactoryHostedTab.tab_id == FactoryEventRow.session_id, FactoryHostedTab.launch_seq == FactoryEventRow.seq,
        col(FactoryHostedTab.closed_at).is_not(None),
    ).exists()
    return ~later_boundary & ~closed_tab


class LaunchSequenceError(ValueError):
    def __init__(self, *, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code


def is_sub_session_in_transaction(*, session: Session, session_id: str) -> bool:
    """Whether the session's agent is a sub-session, from its newest launch. A session that never launched is none."""
    latest = last_launch_state_in_transaction(session=session, session_id=session_id)
    return latest is not None and latest[0].data.get("flow_agent") == "sub_session"


def launch_for_sequence(*, session: Session, session_id: str, expected_seq: int | None) -> FactoryEventRow | None:
    """Resolve the newest launch and the caller's precondition in one database snapshot."""
    launches = session.exec(select(FactoryEventRow).where(
        FactoryEventRow.session_id == session_id, FactoryEventRow.kind == "session.launching",
        FactoryEventRow.source == "launcher",
    ).order_by(col(FactoryEventRow.seq).desc()).limit(2)).all()
    row = launches[0] if launches else None
    if expected_seq is not None and (row is None or expected_seq != row.seq):
        raise LaunchSequenceError(status_code=412, detail="launch sequence does not match")
    if len(launches) > 1 and expected_seq is None:
        raise LaunchSequenceError(status_code=428, detail="X-Cowork-Launch-Seq is required after a relaunch")
    return row


def last_launch_state_in_transaction(*, session: Session, session_id: str) -> tuple[FactoryEventRow, bool] | None:
    """The session's newest launcher launch and whether it is still open, read in the caller's transaction."""
    result = session.exec(select(FactoryEventRow, _launch_is_active()).where(
        FactoryEventRow.session_id == session_id,
        FactoryEventRow.source == "launcher", FactoryEventRow.kind == "session.launching",
    ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()
    if result is None:
        return None
    row, active = result
    return row, active


def launch_scope(*, db_uri: str, launch: FactoryEventRow) -> SessionScope:
    """The scope a Factory capability of ``launch`` acts under. ``launch`` is a launcher's ``session.launching`` row
    in the store at ``db_uri``, whose harness the caller has checked. The scope holds the launch's account, project,
    work item, harness and seq, and the agent and sign-in its data names."""
    data = SessionLaunchingData.model_validate(launch.data)
    return SessionScope(
        db_uri=db_uri, user_id=launch.user_id, project_id=launch.project_id, work_item_id=launch.work_item_id,
        harness=cast(Harness, launch.harness), flow_agent=data.flow_agent, launch_mode=data.launch_mode,
        launch_seq=launch.seq,
    )


def last_launch_state(*, db_uri: str, session_id: str) -> tuple[FactoryEventRow, bool] | None:
    """Keep an ended Factory session distinct from a direct Code task with no launch."""
    with read_transaction(db_uri=db_uri) as db:
        return last_launch_state_in_transaction(session=db, session_id=session_id)


def after_launch(*, launch: FactoryEventRow) -> SelectOfScalar[FactoryEventRow]:
    """The events after ``launch`` in its own session, account, project and harness, and of its work item or of none,
    as the row's projection takes them (``session_rows``): a hook may omit the work item, and an event that names
    another one is not this launch's."""
    return select(FactoryEventRow).where(
        FactoryEventRow.session_id == launch.session_id, FactoryEventRow.seq > launch.seq,
        FactoryEventRow.user_id == launch.user_id, FactoryEventRow.project_id == launch.project_id,
        FactoryEventRow.harness == launch.harness,
        or_(col(FactoryEventRow.work_item_id).is_(None), FactoryEventRow.work_item_id == launch.work_item_id),
    )


def ended_by_user_in_transaction(*, session: Session, launch: FactoryEventRow) -> bool:
    """Whether End agent, or the close of its work item, ended this launch: a
    launcher ``session.ended`` with a reason of ``USER_END_REASONS`` after it
    (``after_launch``), whatever ends came later. A hook can send any reason,
    so its end never counts. A relaunch is a new launch, which the user hasn't
    ended."""
    return session.exec(after_launch(launch=launch).where(
        FactoryEventRow.kind == "session.ended", FactoryEventRow.source == "launcher",
        col(FactoryEventRow.data)["reason"].as_string().in_(USER_END_REASONS),
    ).limit(1)).first() is not None


def open_hosted_launches_in_transaction(
    *, session: Session, user_id: str, harnesses: Collection[str],
) -> list[FactoryEventRow]:
    """The user's open launcher launches of one of ``harnesses`` whose session
    has a hosted-tab row of the same user and harness, oldest first, read in
    the caller's transaction. Each is its session's newest launch, since a
    later launch is a boundary that closes it."""
    # An alias, so the closed-tab check in ``_launch_is_active`` keeps its own FROM.
    tab = aliased(FactoryHostedTab)
    return list(session.exec(select(FactoryEventRow).join(tab, and_(
        tab.tab_id == FactoryEventRow.session_id, tab.user_id == user_id, tab.harness == FactoryEventRow.harness,
    )).where(
        FactoryEventRow.user_id == user_id, col(FactoryEventRow.harness).in_(tuple(harnesses)),
        FactoryEventRow.source == "launcher", FactoryEventRow.kind == "session.launching",
        _launch_is_active(),
    ).order_by(col(FactoryEventRow.seq))).all())


#: The file name of a Claude Code session's socket, which names the session's process.
_SESSION_SOCKET = re.compile(r"([1-9][0-9]{0,9})\.sock")


def _socket_pid(*, socket: str) -> int | None:
    """The process ID in the socket path ``socket``, or None for a file name of another form."""
    named = _SESSION_SOCKET.fullmatch(PurePath(socket).name)
    return int(named[1]) if named is not None else None


def hosting_launch_in_transaction(
    *, session: Session, harness_session_id: str, name: str, socket: str,
) -> FactoryEventRow | None:
    """The open Claude Code launch, in any account and project of the store, that runs the Claude Code session ``name``
    with the conversation ``harness_session_id`` and the socket path ``socket``, or None for a session no agent of
    Cowork's runs. Any of these finds the launch:

    - Its tab holds the conversation.
    - Its tab holds the process ID that names the socket. When the SessionStart hook of a new conversation is lost, the
      tab keeps the earlier one, and the process is still the same.
    - Its hooks reported the conversation, which they can do before the process registers (``registered_on``).
    - It has the session's name, which desktop main passes to Claude Code, and it holds neither a registered process
      nor an exit record. Until the first hook, the store holds no other sign of the process. A stop before the
      spawn, as by a quit, leaves the launch open with an exit record, and no process runs on it.

    A tab's process ID counts only on the launch it registered on, so the ID of a process that ended with no exit
    record, as in a crash, stops counting at the agent's next launch."""
    # An alias, so the closed-tab check in ``_launch_is_active`` keeps its own FROM.
    tab = aliased(FactoryHostedTab)
    hooks = aliased(FactoryClaudeHookState)
    known = [tab.harness_session_id == harness_session_id, hooks.harness_session_id == harness_session_id]
    pid = _socket_pid(socket=socket)
    if pid is not None:
        known.append(and_(tab.pid == pid, tab.launch_seq == FactoryEventRow.seq))
    runs_it = or_(*known)
    exited = select(FactoryHostedExit.session_id).where(
        FactoryHostedExit.session_id == FactoryEventRow.session_id, FactoryHostedExit.launch_seq == FactoryEventRow.seq,
    ).exists()
    starts_it = and_(
        col(FactoryEventRow.data)["name"].as_string() == name,
        col(tab.launch_seq).is_distinct_from(FactoryEventRow.seq), ~exited,
    )
    launches = select(FactoryEventRow).outerjoin(tab, tab.tab_id == FactoryEventRow.session_id).outerjoin(
        hooks, and_(hooks.session_id == FactoryEventRow.session_id, hooks.launch_seq == FactoryEventRow.seq),
    ).where(
        FactoryEventRow.source == "launcher", FactoryEventRow.kind == "session.launching",
        FactoryEventRow.harness == "claude_code", or_(runs_it, starts_it), _launch_is_active(),
    )
    # The user can give an agent's session the name of another agent that is starting, so the sure match comes first.
    return session.exec(launches.order_by(
        case((runs_it, 0), else_=1), col(FactoryEventRow.seq).desc(),
    ).limit(1)).first()


def active_launch_in_transaction(*, session: Session, session_id: str) -> FactoryEventRow | None:
    result = last_launch_state_in_transaction(session=session, session_id=session_id)
    return result[0] if result and result[1] else None


def active_launch(*, db_uri: str, session_id: str) -> FactoryEventRow | None:
    result = last_launch_state(db_uri=db_uri, session_id=session_id)
    return result[0] if result and result[1] else None


class OpenAgent(NamedTuple):
    session_id: str
    #: The stable name Agents shows, else the launch's own name.
    name: str
    flow_agent: FlowAgent
    #: None for an agent whose harness keeps no Agents row.
    state: str | None
    #: The name of the agent a sub-session was started from, while that agent is open.
    parent: str | None = None


def _open_launches() -> SelectOfScalar[FactoryEventRow]:
    """Every open launcher launch, joined to its Agents row when it has one."""
    # The stable display name survives a relaunch. Match its projection only
    # when it belongs to this launch's account, project, harness and work item.
    return select(FactoryEventRow).select_from(FactoryEventRow).outerjoin(FactorySessionRow, and_(
        FactorySessionRow.session_id == FactoryEventRow.session_id,
        FactorySessionRow.user_id == FactoryEventRow.user_id,
        FactorySessionRow.project_id == FactoryEventRow.project_id,
        col(FactorySessionRow.projection)["harness"].as_string() == FactoryEventRow.harness,
        col(FactorySessionRow.projection)["work_item_id"].as_string().is_not_distinct_from(FactoryEventRow.work_item_id),
    )).where(
        FactoryEventRow.source == "launcher",
        FactoryEventRow.kind == "session.launching",
        _launch_is_active(), visible_coordinator(col(FactoryEventRow.session_id)),
    )


def _active_launches(*, user_id: str, project_id: str) -> SelectOfScalar[FactoryEventRow]:
    return _open_launches().where(FactoryEventRow.user_id == user_id, FactoryEventRow.project_id == project_id)


def active_project_launch(*, db_uri: str, user_id: str, project_id: str, session_id: str) -> FactoryEventRow | None:
    """The published launch that can use tools in this user's project."""
    with read_transaction(db_uri=db_uri) as session:
        return session.exec(_active_launches(user_id=user_id, project_id=project_id).where(
            FactoryEventRow.session_id == session_id,
        )).one_or_none()


def _named(name: str) -> ColumnElement[bool]:
    """The launch's current name or its stable display name is ``name``."""
    # A relaunch keeps the display name and also answers to its new launch
    # name. Callers count sessions across both names for ambiguity.
    return or_(
        col(FactoryEventRow.data)["name"].as_string() == name,
        col(FactorySessionRow.projection)["name"].as_string() == name,
    )


def launch_name_held_in_transaction(
    *, session: Session, user_id: str, project_id: str, name: str, session_id: str,
) -> bool:
    """Whether an open launch of a session other than ``session_id`` in the
    project goes by ``name``, read in the caller's transaction."""
    return session.exec(_active_launches(user_id=user_id, project_id=project_id).where(
        _named(name), FactoryEventRow.session_id != session_id,
    ).limit(1)).first() is not None


def active_launch_named(*, db_uri: str, user_id: str, project_id: str, name: str) -> FactoryEventRow | None:
    """Match one open launch in the caller's project. A name may have been reused."""
    with read_transaction(db_uri=db_uri) as db:
        return active_launch_named_in_transaction(session=db, user_id=user_id, project_id=project_id, name=name)


def active_launch_named_in_transaction(*, session: Session, user_id: str, project_id: str, name: str) -> FactoryEventRow | None:
    rows = session.exec(_active_launches(user_id=user_id, project_id=project_id).where(_named(name)).limit(2)).all()
    return rows[0] if len(rows) == 1 else None


def another_users_launch_named(*, session: Session, user_id: str, name: str) -> bool:
    """Whether an open launch of a user other than ``user_id`` goes by ``name``."""
    return session.exec(_open_launches().where(FactoryEventRow.user_id != user_id, _named(name)).limit(1)).first() is not None


def agent_names(*, session: Session, user_id: str, project_id: str, session_ids: Collection[str]) -> dict[str, str]:
    """Each session's name as Agents shows it: its row's stable name, else its newest launch's name.
    A session in another user's account or project has no name here."""
    names: dict[str, str] = {}
    for row in session.exec(select(FactorySessionRow).where(
        col(FactorySessionRow.session_id).in_(session_ids),
        FactorySessionRow.user_id == user_id, FactorySessionRow.project_id == project_id,
    )):
        names[row.session_id] = SessionRow.model_validate(row.projection).name
    for launch in session.exec(select(FactoryEventRow).where(
        col(FactoryEventRow.session_id).in_(set(session_ids) - names.keys()),
        FactoryEventRow.user_id == user_id, FactoryEventRow.project_id == project_id,
        FactoryEventRow.source == "launcher", FactoryEventRow.kind == "session.launching",
    ).order_by(col(FactoryEventRow.seq))):
        assert launch.session_id is not None
        names[launch.session_id] = SessionLaunchingData.model_validate(launch.data).name
    return names


def open_session_ids_in_transaction(*, session: Session, user_id: str, project_id: str) -> set[str]:
    """The sessions with an open launch in one user's Cowork project, read in the caller's transaction."""
    query = _active_launches(user_id=user_id, project_id=project_id).with_only_columns(FactoryEventRow.session_id)
    return {session_id for (session_id,) in session.execute(query) if session_id is not None}


def open_agents(*, db_uri: str, user_id: str, project_id: str) -> list[OpenAgent]:
    """The agents with an open launch in one user's Cowork project, in launch order."""
    with read_transaction(db_uri=db_uri) as db:
        launches = db.exec(_active_launches(user_id=user_id, project_id=project_id).order_by(col(FactoryEventRow.seq))).all()
        session_ids = [launch.session_id for launch in launches if launch.session_id is not None]
        names = agent_names(session=db, user_id=user_id, project_id=project_id, session_ids=session_ids)
        states = {
            row.session_id: SessionRow.model_validate(row.projection).state
            for row in db.exec(select(FactorySessionRow).where(
                col(FactorySessionRow.session_id).in_(session_ids),
                FactorySessionRow.user_id == user_id, FactorySessionRow.project_id == project_id,
            ))
        }
    agents = []
    for launch in launches:
        if launch.session_id is None:
            continue
        data = SessionLaunchingData.model_validate(launch.data)
        agents.append(OpenAgent(
            session_id=launch.session_id, name=names[launch.session_id], flow_agent=data.flow_agent,
            state=states.get(launch.session_id),
            parent=names.get(data.sub_session.parent_session_id) if data.sub_session is not None else None,
        ))
    return agents


def active_agent_launch_in_transaction(
    *, session: Session, user_id: str, project_id: str, flow_agent: FlowAgent,
) -> FactoryEventRow | None:
    """The newest open launch of ``flow_agent`` in the user's project, read in the caller's transaction."""
    return session.exec(_active_launches(user_id=user_id, project_id=project_id).where(
        col(FactoryEventRow.data)["flow_agent"].as_string() == flow_agent,
    ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()


def _newest_coordinator_launch(*, session: Session, user_id: str, project_id: str) -> FactoryEventRow | None:
    """The user's newest coordinator launch in the project, open or ended, that wasn't cancelled and isn't a
    replacement still waiting for its spawn (``visible_coordinator``)."""
    return session.exec(select(FactoryEventRow).where(
        FactoryEventRow.source == "launcher", FactoryEventRow.kind == "session.launching",
        FactoryEventRow.user_id == user_id, FactoryEventRow.project_id == project_id,
        col(FactoryEventRow.data)["flow_agent"].as_string() == "coordinator", uncancelled_launch(),
        visible_coordinator(col(FactoryEventRow.session_id)),
    ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()


def coordinator_notice_session_id_in_transaction(*, session: Session, user_id: str, project_id: str) -> str | None:
    """The session that gets the project's coordinator notices, read in the caller's transaction. It is the current
    coordinator, the session of the newest open coordinator launch, since only that session keeps the project's
    Context, State and Log. With no coordinator open, it is the session of the newest coordinator launch
    (``_newest_coordinator_launch``), so a reopened coordinator reads what happened while it was gone. None when no
    coordinator launch in the project stands."""
    current = active_agent_launch_in_transaction(
        session=session, user_id=user_id, project_id=project_id, flow_agent="coordinator",
    )
    if current is not None:
        return current.session_id
    newest = _newest_coordinator_launch(session=session, user_id=user_id, project_id=project_id)
    return None if newest is None else newest.session_id


def coordinator_launch_in_transaction(*, session: Session, user_id: str, project_id: str) -> FactoryEventRow | None:
    """The user's coordinator launch in the project, read in the caller's transaction: the newest open one, or else
    the newest coordinator launch whose process exited while Cowork ran and whose Agents row still offers Resume.
    Its launch is closed, but it is still the project's one coordinator, so Start resumes it rather than starting a
    second. A clean exit and End agent offer no Resume, so after them the project has no coordinator. A cancelled
    launch and an unconfirmed successor are never it, as in ``coordinator_lifecycle.current_launch``."""
    launch = active_agent_launch_in_transaction(
        session=session, user_id=user_id, project_id=project_id, flow_agent="coordinator",
    )
    if launch is not None:
        return launch
    newest = _newest_coordinator_launch(session=session, user_id=user_id, project_id=project_id)
    if newest is None or newest.session_id is None or ended_by_user_in_transaction(session=session, launch=newest):
        return None
    stored = session.exec(select(FactorySessionRow).where(
        FactorySessionRow.session_id == newest.session_id, FactorySessionRow.user_id == user_id,
        FactorySessionRow.project_id == project_id,
    )).one_or_none()
    if stored is None:
        return None
    row = SessionRow.model_validate(stored.projection)
    return newest if row.launch_seq == newest.seq and row.action_code == "resume" else None


def latest_page_ids_in_transaction(
    *, session: Session, user_id: str, project_id: str, session_ids: Collection[str], kinds: Collection[str],
    not_written_by: str | None = None,
) -> dict[str, str]:
    """The page of one of ``kinds`` each session most recently saved with ``library_write`` in this project, among
    the listed pages, by session ID, in the caller's transaction. A session that saved none has no entry.

    Each ``library_write`` save appends ``report.written`` under the session that saved it, whether the page is
    the session's own or one it updates through its grant (``cowork.factory.library_update``). The session's
    newest such event on a listed page of ``kinds`` names the page, in the stream's order, so two saves in one
    instant still rank. A save of the same page by the user, by another session or outside Cowork leaves the
    session's page as it is. An archived page doesn't count, so the session's save before it names the page.
    A resume card appends no ``report.written`` and never counts. One query reads every session.

    ``not_written_by`` leaves out the pages that session wrote, so a session's save before its update of one of
    those names its page."""
    saved_page_id = col(FactoryEventRow.data)["page_id"].as_string()
    # The page's owner and project scope the saves. A filter on the event's own user could lead SQLite to
    # ux_factory_events_user_seq, which reads every event of the user.
    ranked = select(
        FactoryEventRow.session_id, LibraryPageRow.page_id,
        func.row_number().over(
            partition_by=FactoryEventRow.session_id,
            # Ordered on an expression, which no index serves, so SQLite finds each session's few saves through
            # ix_factory_event_turn_boundary (session_id, kind) and sorts those. Ordered on the column, it could
            # walk all of the session's events through ix_factory_events_session_seq.
            order_by=(col(FactoryEventRow.seq) + 0).desc(),
        ).label("newest"),
    ).join(LibraryPageRow, col(LibraryPageRow.page_id) == saved_page_id).where(
        col(FactoryEventRow.session_id).in_(session_ids),
        FactoryEventRow.kind == "report.written",
        LibraryPageRow.owner_user_id == user_id,
        LibraryPageRow.project_id == project_id,
        col(LibraryPageRow.kind).in_(kinds),
        listed(),
        # A page the folder gave has no writer, so it counts for every caller.
        true() if not_written_by is None else col(LibraryPageRow.writer_session_id).is_distinct_from(not_written_by),
    ).subquery()
    return dict(session.exec(select(ranked.c.session_id, ranked.c.page_id).where(ranked.c.newest == 1)).all())


def latest_findings_page_id(*, db_uri: str, user_id: str, project_id: str, session_id: str) -> str | None:
    """Return the findings page this session most recently saved in this
    project, among the listed pages."""
    with read_transaction(db_uri=db_uri) as db:
        return latest_page_ids_in_transaction(
            session=db, user_id=user_id, project_id=project_id, session_ids=[session_id], kinds=("findings",),
        ).get(session_id)


def taken_launch_names(*, session: Session, user_id: str, project_id: str, prefix: str) -> set[str]:
    """Read all occupied suffixes for this role and work item in one snapshot."""
    launch_name = col(FactoryEventRow.data)["name"].as_string()
    display_name = col(FactorySessionRow.projection)["name"].as_string()
    query = _active_launches(user_id=user_id, project_id=project_id).where(or_(
        launch_name.startswith(prefix, autoescape=True), display_name.startswith(prefix, autoescape=True),
    ))
    return {name for names in session.execute(query.with_only_columns(launch_name, display_name))
            for name in names if name is not None}
