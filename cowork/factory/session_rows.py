"""Persist the Factory agent state in the event writer's transaction."""

from collections.abc import Iterable
from datetime import datetime
from typing import TYPE_CHECKING, Literal, NamedTuple

from pydantic import BaseModel
from sqlalchemy import ColumnElement, ScalarSelect
from sqlmodel import Session, col, select

from cowork.factory.contract import HOSTED_HARNESSES
from cowork.factory.coordinator_successors import visible_coordinator
from cowork.factory.deleted_projects import StoredProjects, is_deleted_projects_coordinator, stored_projects
from cowork.factory.events import Stopped
from cowork.factory.claude_hook_watch import open_window
from cowork.factory.models import ClaudeHookPolicy, FactoryEventRow, FactoryHostedTab, FactorySessionRow
from cowork.factory.session_launches import (
    continued_predecessors, latest_page_ids_in_transaction, open_session_ids_in_transaction,
)
from cowork.factory.session_state import LineArguments, SessionProjection, SessionRow, SessionState, reduce_session
from cowork.factory.session_stops import confirmation, forget_stop, signal_attempt
from cowork.factory.session_wrap_up import STOPPED_LINES
from cowork.factory.session_wrap_up import confirmation as wrap_up_confirmation
from cowork.factory.work_item_contracts import FlowAgent
from cowork.factory.write_path import read_transaction

if TYPE_CHECKING:
    from cowork.factory.access import Audience

#: How many of a project's ended agents ``session_list`` returns at most: the
#: most recently launched. Every agent with an open launch is listed.
SESSION_LIST_ENDED_LIMIT = 50


class SessionSummary(BaseModel):
    """One agent in its project's session list: the fields any agent there may read about another."""

    name: str
    flow_agent: FlowAgent
    state: SessionState
    latest_findings_page_id: str | None


def agents_row_name(
    *, session_id: ColumnElement[str | None], user_id: str | ColumnElement[str], project_id: str | ColumnElement[str],
    field: Literal["name", "flow_agent"] = "name",
) -> ScalarSelect[str | None]:
    """The agent's name, or with ``field`` its flow agent, from its Agents row, as a subquery
    correlated to the caller's columns (``user_id`` and ``project_id`` may be values).

    A records delete removes a stopped or ended agent's launch events and keeps
    its row (``cowork.factory.records_delete``), so a reader that names an
    agent from its launch falls back to this.
    """
    return select(col(FactorySessionRow.projection)[field].as_string()).where(
        FactorySessionRow.session_id == session_id, FactorySessionRow.user_id == user_id,
        FactorySessionRow.project_id == project_id,
    ).scalar_subquery()


class SessionEffects(NamedTuple):
    stopped: Stopped | None = None
    awaiting_read: bool = False
    natural_end: FactoryEventRow | None = None
    #: The state the event moved the session into; None when its state stayed.
    entered: SessionState | None = None


def _ignored(*, row: FactoryEventRow) -> SessionEffects:
    if row.kind == "stopped":
        # A missing owner or a stale attempt cannot create an intervention.
        raise ValueError("the stop confirmation does not belong to the current attempt")
    return SessionEffects()


def _stop_effects(session: Session, current: SessionProjection, updated: SessionProjection,
                  row: FactoryEventRow) -> tuple[SessionProjection, SessionEffects]:
    stop_kind = row.kind.startswith("stop.") or row.kind == "stopped"
    wrap_up = current.stop_attempt if current.stop_attempt is not None and current.stop_attempt.how == "wrap_up" else None
    if wrap_up is not None and not stop_kind:
        # A Stop's wrap-up ends with the turn its text opened (``session_wrap_up``), never on a key's evidence.
        return updated, SessionEffects(stopped=wrap_up_confirmation(current=current, reduced=updated, event=row, attempt=wrap_up))
    if stop_kind:
        attempt = current.stop_by_id(row.data.get("attempt_id"))
    else:
        attempt = signal_attempt(current, row)
    if attempt is None or attempt.how == "wrap_up":
        return updated, SessionEffects()

    retained = updated.stop_by_id(attempt.id)
    signal = row
    evidence = attempt
    if row.kind == "stop.updated" and retained is not None and attempt.confirmation_seq is not None:
        # The harness may report the effect before desktop records delivery.
        # Compare the source timestamps while retaining the append order of the journal.
        if retained.phase in {"dispatched", "forced", "awaiting_confirmation"}:
            early = session.get(FactoryEventRow, attempt.confirmation_seq)
            if early is not None:
                signal, evidence = early, retained
    stopped = confirmation(current=current, reduced=updated, event=signal, attempt=evidence)
    if signal is not row and stopped is None:
        updated = forget_stop(updated, retained)
        retained = None
    held = (row.kind == "turn.ended" and stopped is None and retained is not None
            and retained.held_end_seq is not None and (attempt.turn_index is None or row.data["turn_index"] == attempt.turn_index))
    natural = None
    if attempt.held_end_seq and retained is None and stopped is None and row.kind != "stopped":
        natural = session.get(FactoryEventRow, attempt.held_end_seq)
        if (natural is not None and attempt.id not in current.past_stops and current.turn_index == updated.turn_index
                and current.harness_session_id == updated.harness_session_id and row.kind == "stop.updated"):
            # Restore the discarded attempt's natural turn end, at the hook time.
            # A newer turn still owns its own visible row.
            updated = reduce_session(updated, natural)
    return updated, SessionEffects(stopped=stopped, awaiting_read=held, natural_end=natural)


def finish_managed_hook_gap(*, session: Session, session_id: str, until: datetime, recovered: bool = False) -> bool:
    """Close polling coverage at the first valid hook or process boundary, including generic fallback."""
    window = open_window(session=session, session_id=session_id)
    stored = session.get(FactorySessionRow, session_id)
    if stored is None:
        return False
    changes = {"managed_hook_gap_since": None}
    if recovered and window is not None and until < window.began_at:
        # This callback was already waiting when a later lock and missing turn were
        # confirmed. Its journal event can still supply history, but it cannot end
        # a coverage interval that had not begun at the time of this receipt.
        cause = stored.projection.get("watch_cause")
        if cause is None:
            policy = session.get(ClaudeHookPolicy, (session_id, window.launch_seq, window.began_at))
            cause = policy.cause if policy and policy.cause else "no_hooks"
        changes = {"watch_level": "agent_list", "watch_cause": cause, "seen_hook": False}
    else:
        if window is not None:
            window.ended_at = until
        if recovered and stored.projection.get("watch_level") != "full":
            changes.update(watch_level="full", watch_cause=None, seen_hook=True)
    if any(stored.projection.get(key) != value for key, value in changes.items()):
        stored.projection = {**stored.projection, **changes}
        return True
    return False


def _process_may_run(*, session: Session, row: SessionProjection) -> bool:
    """Whether the process of ``row``'s latest launch may still run. Its tab's row says so once that launch's spawn
    receipt came. A hook can beat the receipt, so a launch with none yet counts as running."""
    tab = session.get(FactoryHostedTab, row.session_id)
    if tab is None or tab.launch_seq != row.launch_seq:
        return True
    return tab.pid is not None and tab.closed_at is None


def _identify_waits(*, session: Session, owner: str, current: SessionProjection) -> SessionProjection:
    """Older projections kept only the ask id and opening sequence. Trust only a matching original opening."""
    asks = current.blocking_asks.copy()
    for seq, ask in asks.items():
        if ask.kind is not None:
            continue
        opened = session.get(FactoryEventRow, seq)
        if (opened is not None and opened.kind == "ask.opened" and opened.session_id == current.session_id
                and opened.user_id == owner and opened.project_id == current.project_id
                and opened.harness == current.harness and opened.data.get("ask_id") == ask.ask_id):
            asks[seq] = ask.model_copy(update={"kind": opened.data.get("kind"), "source": opened.source})
    return current.model_copy(update={"blocking_asks": asks})


def project_session_event(*, session: Session, row: FactoryEventRow) -> SessionEffects:
    """Apply one stored event. Only an authoritative launcher event can create a row."""
    # A quiet receipt has an explicit null decision, including when the
    # projection ignores it. Historical receipts have no decision field.
    if row.kind in {"failed", "interrupted", "session.ended", "turn.ended", "limit.reached"}:
        row.data = {**row.data, "session_state_transition": None}
    if row.session_id is None or row.harness not in ("claude_code", "codex_engine", "codex_tab", "anton"):
        return _ignored(row=row)
    launch = row.kind == "session.launching" and row.source == "launcher"
    stored = session.get(FactorySessionRow, row.session_id)
    current = None
    if stored is None:
        if not launch:
            return _ignored(row=row)
    else:
        if (stored.user_id, stored.project_id) != (row.user_id, row.project_id):
            return _ignored(row=row)
        current = SessionProjection.model_validate(stored.projection)
        if current.harness != row.harness:
            return _ignored(row=row)
        # A hook can omit the work item. An explicit item or a relaunch must
        # match the owner recorded by the original launcher.
        if (launch or row.work_item_id is not None) and row.work_item_id != current.work_item_id:
            return _ignored(row=row)
    if (current is not None and row.at >= current.launched_at
            and row.source == "launcher" and row.kind in {"session.ended", "session.launching"}):
        finish_managed_hook_gap(session=session, session_id=row.session_id, until=row.at)
        current = current.model_copy(update={"managed_hook_gap_since": None})
    if (row.kind == "stopped" and current is not None and current.flow_agent == "coordinator"
            and current.harness == "claude_code"
            and not row.data.get("next_prompt") and not row.data.get("preserve_current_turn")
            and not row.data.get("no_process") and _process_may_run(session=session, row=current)):
        # The row is reduced from its events alone, so the event says what the tab's row says now. A Codex tab keeps
        # its process: its Resume after an exit opens the conversation with nothing typed. A stop that a newer turn
        # outlived leaves the coordinator running.
        row.data = {**row.data, "ends_process": True}
    if current and current.harness in HOSTED_HARNESSES and row.kind == "stop.requested" and current.blocking_asks:
        current = _identify_waits(session=session, owner=row.user_id, current=current)
    updated = reduce_session(current, row)
    effects = SessionEffects()
    if current is not None and updated is not None and (current.stop_attempt or current.past_stops):
        updated, effects = _stop_effects(session, current, updated, row)
    if updated is None or updated == current:
        return effects if effects.stopped or effects.awaiting_read or effects.natural_end else _ignored(row=row)
    if current is not None and updated.state != current.state and updated.state in {"failed", "interrupted"}:
        row.data = {**row.data, "session_state_transition": updated.state}
    payload = updated.model_dump(mode="json", exclude_computed_fields=True)
    if stored is not None and "unread_mail" not in stored.projection:
        from cowork.factory.mail_wake import legacy_mail_fields

        payload.update(legacy_mail_fields(db=session, row=stored))
    if stored is None:
        stored = FactorySessionRow(
            session_id=row.session_id, user_id=row.user_id, project_id=row.project_id, projection=payload,
        )
        session.add(stored)
    else:
        stored.projection = payload
    if current is not None and (current.permission_mode != updated.permission_mode or current.launch_seq != updated.launch_seq):
        from cowork.factory.mail_wake import notify_mail_permission_change

        notify_mail_permission_change(session, session_id=row.session_id)
    if updated.harness in HOSTED_HARNESSES and (updated.state == "stopped" or (current and current.state == "stopped")):
        tab = session.get(FactoryHostedTab, row.session_id)
        if tab is not None:
            tab.state = updated.state
    if current is None or updated.state != current.state:
        effects = effects._replace(entered=updated.state)
    return effects


def _public_row(*, session: Session, stored: FactorySessionRow) -> SessionRow:
    # Rows persisted before idle wakes have no counts. Use the snapshot's transaction
    # to read their existing mail without marking it read or appending retrospective events.
    row = SessionRow.model_validate(stored.projection)
    if stored.projection.get("ending_process") is not None:
        # The coordinator stopped and its process still ends, so the row doesn't read Stopped or offer Resume yet. One
        # that a Pause stopped keeps reading Pausing until then.
        line, action = ("stopping_wrap_up", "stop_now") if row.line_code in STOPPED_LINES else ("stopping_now", None)
        row = row.model_copy(update={
            "state": "stopping", "line_code": line, "line_args": LineArguments(), "action_code": action,
        })
    if "unread_mail" not in stored.projection:
        from cowork.factory.mail_wake import legacy_mail_fields

        return row.model_copy(update=legacy_mail_fields(db=session, row=stored))
    return row


def _public_rows(*, session: Session, stored: Iterable[FactorySessionRow]) -> list[SessionRow]:
    # The reducer retains why the original conversation ended. The public row offers a replacement
    # until an uncancelled launch actually continues it, including after reopening an older store.
    rows = {
        (entry.user_id, entry.project_id, entry.session_id): _public_row(session=session, stored=entry) for entry in stored
    }
    missing = [key for key, row in rows.items() if row.state == "done" and row.line_code == "transcript_missing"]
    for key in continued_predecessors(session=session, candidates=missing):
        rows[key] = rows[key].model_copy(update={"line_code": "done", "action_code": None})
    return list(rows.values())


def read_session_rows(*, session: Session, audience: "Audience | None" = None) -> list[SessionRow]:
    """Read the agents at the caller's snapshot cursor, including ended agents, each with its last finding. A deleted
    project's coordinator is left out, and so is an agent ``audience`` doesn't see."""
    from cowork.factory.findings_document import session_report_summaries
    from cowork.factory.library import page_summary_lines

    projects = stored_projects(session=session)
    listed = select(FactorySessionRow).where(visible_coordinator(col(FactorySessionRow.session_id)))
    if audience is not None:
        listed = listed.where(audience.clause(
            author=col(FactorySessionRow.user_id), project_id=col(FactorySessionRow.project_id),
        ))
    stored = [row for row in session.exec(listed.order_by(FactorySessionRow.session_id))
              if not is_deleted_projects_coordinator(row=row, projects=projects)]
    by_project: dict[tuple[str, str], list[str]] = {}
    for row in stored:
        by_project.setdefault((row.user_id, row.project_id), []).append(row.session_id)
    pages: dict[str, str] = {}
    for (user_id, project_id), session_ids in by_project.items():
        pages.update(latest_page_ids_in_transaction(
            session=session, user_id=user_id, project_id=project_id, session_ids=session_ids, kinds=("findings",),
        ))
    attributed = session_report_summaries(session=session, pages=pages)
    remaining = {page_id for writer, page_id in pages.items() if writer not in attributed}
    summaries = page_summary_lines(session=session, page_ids=remaining) if remaining else {}
    return [
        row.model_copy(update={"last_finding": attributed.get(row.session_id) or summaries.get(pages[row.session_id])})
        if row.session_id in pages else row
        for row in _public_rows(session=session, stored=stored)
    ]


def read_session_authors(*, session: Session, session_ids: list[str]) -> dict[str, str]:
    """The person whose agent each session is, by session id."""
    return dict(session.exec(select(FactorySessionRow.session_id, FactorySessionRow.user_id).where(
        col(FactorySessionRow.session_id).in_(session_ids),
    )).all())


def read_deleted_projects_coordinators(*, session: Session, projects: StoredProjects) -> list[SessionRow]:
    """The deleted projects' coordinators that ``read_session_rows`` leaves out. Today's total still holds their spend."""
    return [SessionRow.model_validate(row.projection) for row in session.exec(select(FactorySessionRow).where(
        visible_coordinator(col(FactorySessionRow.session_id)),
        col(FactorySessionRow.projection)["flow_agent"].as_string() == "coordinator",
    ).order_by(FactorySessionRow.session_id)) if is_deleted_projects_coordinator(row=row, projects=projects)]


def read_project_sessions_in_transaction(*, session: Session, user_id: str, project_id: str) -> list[SessionProjection]:
    """Every agent the user launched in the project, ended agents included, oldest launch first."""
    rows = session.exec(select(FactorySessionRow).where(
        FactorySessionRow.user_id == user_id, FactorySessionRow.project_id == project_id,
        visible_coordinator(col(FactorySessionRow.session_id)),
    ))
    projections = [SessionProjection.model_validate(row.projection) for row in rows]
    return sorted(projections, key=lambda row: (row.launched_at, row.session_id))


def list_project_sessions(*, db_uri: str, user_id: str, project_id: str) -> list[SessionSummary]:
    """Every agent with an open launch in the user's project, and the ``SESSION_LIST_ENDED_LIMIT`` most recently
    launched ended ones, oldest launch first."""
    with read_transaction(db_uri=db_uri) as session:
        rows = read_project_sessions_in_transaction(session=session, user_id=user_id, project_id=project_id)
        open_ids = open_session_ids_in_transaction(session=session, user_id=user_id, project_id=project_id)
        # Oldest launch first, so the ended agents past the bound are the first ones.
        ended = [row.session_id for row in rows if row.session_id not in open_ids]
        dropped = set(ended[:max(len(ended) - SESSION_LIST_ENDED_LIMIT, 0)])
        listed = [row for row in rows if row.session_id not in dropped]
        findings = latest_page_ids_in_transaction(
            session=session, user_id=user_id, project_id=project_id, session_ids=[row.session_id for row in listed],
            kinds=("findings",),
        )
    return [
        SessionSummary(
            name=row.name, flow_agent=row.flow_agent, state=row.shown_state,
            latest_findings_page_id=findings.get(row.session_id),
        )
        for row in listed
    ]


def read_session_row_in_transaction(
    *, session: Session, user_id: str, project_id: str, session_id: str,
) -> SessionRow | None:
    """Read one agent's row in the caller's account and project, in the caller's transaction."""
    row = session.exec(select(FactorySessionRow).where(
        FactorySessionRow.session_id == session_id,
        FactorySessionRow.user_id == user_id,
        FactorySessionRow.project_id == project_id,
    )).one_or_none()
    return _public_rows(session=session, stored=[row])[0] if row is not None else None


def read_session_state(*, db_uri: str, user_id: str, project_id: str, session_id: str) -> str | None:
    """Read one agent's state in the caller's account and project."""
    with read_transaction(db_uri=db_uri) as session:
        row = read_session_row_in_transaction(
            session=session, user_id=user_id, project_id=project_id, session_id=session_id,
        )
        return row.state if row is not None else None
