"""The snapshot a consumer loads before it follows the event stream.

Every part comes from one read transaction, so ``as_of_seq`` is exactly the
last event the parts include, and a stream opened with
``Last-Event-ID: <epoch>:<as_of_seq>`` (or ``?after=<as_of_seq>``) carries on
from there with nothing missed or doubled. A part a later view needs, such as
its agents or work items, is read here in the same transaction.

Each open next-agent ask with a work item carries ``permission`` and
``agent_folder`` (``OpenAsk``), whatever its proposal's harness, since its card
lets the user switch harness. Either is None when the snapshot can't read
the ask's Code Project. ``agent_folder`` is also None for that ask alone when
a folder on the way to its agent's folder can't be searched. The snapshot
logs each once per Project. Both are None for a coordinator's proposal of a
later agent while no hand-off to that agent is open, since its card shows no
permission line until that hand-off can take its Start. An open sign-off whose
answer opens a next agent (``then.next_agent``) carries both for that next agent,
since its picks menu shows the checks before that agent starts.

In org mode a snapshot holds the caller's own records in the projects they see (``access.Audience``), and with
``whose="everyone"`` everyone else's there too. Another person's record says how the work stands and nothing more. It
leaves out the words that person typed (``hidden_prompts``), and each field a window acts on by itself or that holds
that person's own choice: an ask's ``auto`` answer and a Send back's start, an agent's owed start line and restarts,
and a work item's pending close, snooze, sign-offs and suggestion. The New marks, the costs and the lists of recent
asks stay the caller's own. An ask's fields that say how this computer is set up are None there, since they read the
server's own disk.
"""

import logging
from collections import defaultdict
from collections.abc import Callable, Collection
from datetime import UTC, datetime, timedelta
from functools import partial
from typing import get_args

from pydantic import ValidationError
from sqlalchemy import Select, and_, case, exists, func, or_, tuple_
from sqlalchemy.orm import aliased
from sqlalchemy.sql.elements import ColumnElement
from sqlmodel import Session, col, select

from cowork.coding.contracts import PermissionMode
from cowork.factory import skill_stops
from cowork.factory.access import Audience, Whose, caller_audience
from cowork.factory.agent_costs import local_midnight, read_session_costs, read_today
from cowork.factory.ask_answers import hook_plan
from cowork.factory.auto_mode import auto_offer
from cowork.factory.codex_health import missing_telemetry
from cowork.factory.plan_picks import held_approvals_in_transaction, launch_restart, plan_picks, suggests_picks
from cowork.factory.agent_rest import picks_restart_due, texts_on_their_way
from cowork.factory.ask_broker import (
    COWORK_RESTARTED, TerminalState, ask_holders, clock_waits, deadline_action, event_session_id, get_ask_broker,
)
from cowork.factory.ask_records import (
    NOT_IN_INBOX, AutoAnswer, Handoff, OpenAsk, Proposal, WorkItemChange, proposal_of, terminal_reason,
)
from cowork.factory.change_decisions import current_work_items, undo_available
from cowork.factory.contract import FIRST_AGENTS, AnswerHistoryWithdrawal
from cowork.factory.coordinator_lifecycle import reviewing_replacement
from cowork.factory.coordinator_suggestions import window_suggestions
from cowork.factory.deleted_projects import StoredProjects, stored_projects
from cowork.factory.dialect import json_type_of
from cowork.factory.launch_frame import launch_part_labels
from cowork.factory.library_contracts import ANALYSIS_KINDS
from cowork.factory.event_stream import read_stream_position
from cowork.factory.handoffs import (
    STOP_HERE_AGENTS, StageSignOff, approved_start_draft, close_after_sign_off, counts_as_sign_off, denied_draft_pr,
    done_stage_session,
    linear_ticket_pending, read_stage_sign_off, starts_on_their_way, stop_in_force, takes_linear_ticket,
)
from cowork.factory.hidden_prompts import hide_in_ask
from cowork.factory.inbox_new import marked_seqs, read_unread
from cowork.factory.kind_of_work import personal_kind_behind_override
from cowork.factory.models import (
    AskRow, FactoryEventRow, FactoryRuleTurn, FactorySendRecordRow, FactorySessionRecordRow, FactorySessionRow,
    FactoryWorkItemMember, FactoryWorkItemRow, LibraryPageRow,
)
from cowork.factory.memory_versions import blocked_rule_undos
from cowork.factory.permission_contracts import AgentFolder, AntonWriteApproval, EnginePermission, engine_permission
from cowork.factory.permission_setting import claude_mindshub_skips_asks, project_permission_mode
from cowork.factory.queued_starts import queued_start_view
from cowork.factory.reply_waits import agents_waiting_for_reply
from cowork.factory.rule_decisions import rule_card_undone, save_pending
from cowork.factory.schemas import (
    FACTORY_STATE_INCLUDES, INBOX_ORDER_ONLY_KINDS, INBOX_USER_FIELDS, RECENT_CHANGE_CARDS_LIMIT, AnswerCursor,
    AnsweredAsk, AnswerHistory, AnswerHistoryQuery, ChangeCard, DeniedDraftPr, FactoryStartedRows, FactoryState,
    FactoryStateInclude, LatestPage,
    SnapshotSessionRow, SnapshotWorkItem, StartSignOff, UnreadEntry,
)
from cowork.factory.session_launches import latest_page_ids_in_transaction, start_lines_owed_in_transaction
from cowork.factory.session_rows import (
    agents_row_name, read_deleted_projects_coordinators, read_session_authors, read_session_rows,
)
from cowork.factory.session_state import SessionProjection, SessionRow
from cowork.factory.sign_off_line import lines_on_their_way
from cowork.factory.suggested_picks import read_anton_on_mindshub
from cowork.factory.work_item_contracts import CLOSED_WORK_ITEM_STATES, PR_FIX, CloseHandoff, FlowAgent, WorkItem, WorkKind
from cowork.factory.work_items import WorkItemNotFound, get_work_item_in_transaction, read_listed_work_items
from cowork.factory.worktrees import AgentFolders
from cowork.factory.write_path import read_transaction
from cowork.harnesses.anton_harness.settings import anton_write_approval

logger = logging.getLogger(__name__)


#: The kinds of open ask the snapshot lists only to their owner.
OWNER_ONLY_ASK_KINDS = (
    "rule_proposal", "memory_change", "work_item_change", "coordinator_replace", "coordinator_restart", "kept_ask",
)

_kept_card = aliased(AskRow)
#: Not an original ask that a cut kept as a card, which shows it in its place (``cowork.factory.kept_asks``).
NOT_KEPT = ~exists().where(_kept_card.kept_from == AskRow.ask_id)


def _asks_with_agent_name():
    name = (
        select(col(FactoryEventRow.data)["name"].as_string())
        .where(
            FactoryEventRow.session_id == AskRow.session_id,
            FactoryEventRow.user_id == AskRow.user_id,
            FactoryEventRow.project_id == AskRow.project_id,
            FactoryEventRow.source == "launcher",
            FactoryEventRow.kind == "session.launching",
        )
        # Ordered on an expression, which no index serves, so SQLite finds the
        # session's few launches through ix_factory_event_turn_boundary
        # (session_id, kind) and sorts those. Ordered on the column, it walks
        # the session's events backwards through ix_factory_events_session_seq
        # until it meets a launch, once for every ask it names.
        .order_by((col(FactoryEventRow.seq) + 0).desc()).limit(1).scalar_subquery()
    )
    # An agent whose records were deleted has no launch left, and its Agents row still names it.
    row_name = agents_row_name(session_id=AskRow.session_id, user_id=AskRow.user_id, project_id=AskRow.project_id)
    return select(AskRow, func.coalesce(name, row_name))


def _closing_event(*, kind: str, value):
    """``value`` read from the ask's latest closing event of ``kind``, which carries the session ``_scope`` wrote:
    none for a Library question that no harness holds."""
    close = select(value).where(
        col(FactoryEventRow.session_id).is_not_distinct_from(event_session_id()),
        FactoryEventRow.user_id == AskRow.user_id, FactoryEventRow.kind == kind,
        col(FactoryEventRow.data)["ask_id"].as_string() == AskRow.ask_id,
    )
    # Ordered on an expression, so SQLite finds the ask's few closing events through
    # ix_factory_event_turn_boundary (session_id, kind), as _asks_with_agent_name's launch does.
    return close.order_by((col(FactoryEventRow.seq) + 0).desc()).limit(1).scalar_subquery()


def _closed_ask(*, row: AskRow, name: str | None, model: type[OpenAsk] = OpenAsk, **fields) -> OpenAsk:
    """A closed ask as a list of closed asks carries it. A Library page question's typed answer stays out: only
    its length, ``answer_chars``, leaves the sidecar."""
    return model(
        **row.model_dump(exclude={"answer_text", "closed_at"}), terminal_reason=terminal_reason(row=row),
        agent_name=name, queue_blocked=False, repeatedly_asking=False, repeatedly_asking_until=None, **fields,
    )


def _page_titles(*, session: Session, page_ids: set[str]) -> dict[str, str]:
    """The titles of the Library pages a list of asks asks about, for each card's "From the finding" line."""
    if not page_ids:
        return {}
    return dict(session.exec(
        select(LibraryPageRow.page_id, LibraryPageRow.title).where(col(LibraryPageRow.page_id).in_(page_ids))
    ).all())


def _recent_expired_asks(*, session: Session, owner: str | None) -> list[OpenAsk]:
    """The latest expired asks whose card closes to one row: MCP questions, a Codex engine's approvals and
    questions, and an Anton agent's questions and approval cards.

    Each carries the time it expired as ``closed_at``, the time its ``ask.expired`` event names. A
    Codex engine counts its own deadline, which a sleep delays past ``expires_at``,
    and More time moves an Anton question's ``expires_at`` along with Anton's wait.
    """
    if owner is None:
        return []
    rows = session.exec(
        _asks_with_agent_name().where(
            AskRow.user_id == owner, AskRow.state == "expired", NOT_KEPT,
            or_(
                and_(AskRow.source == "mcp", AskRow.kind == "question", AskRow.expiry_effect == "no_answer"),
                and_(AskRow.source == "engine", AskRow.harness == "codex_engine"),
                and_(AskRow.source == "anton_stream", AskRow.harness == "anton"),
            ),
        ).order_by(col(AskRow.expires_at).desc().nulls_last(), col(AskRow.opened_seq).desc(), AskRow.ask_id).limit(50)
    )
    return [_closed_ask(row=row, name=name, closed_at=row.closed_at) for row, name in rows]


def _newest_restart_withdrawals(*, owner: str):
    """The owner's 50 newest ``ask.withdrawn`` events that close an Anton or a
    Codex engine ask as "Cowork restarted", each as its ask's id, the event's
    time and the ask's opening seq, newest close first."""
    return select(
        AskRow.ask_id, FactoryEventRow.at.label("closed_at"), AskRow.opened_seq,
    ).join(FactoryEventRow, and_(
        col(FactoryEventRow.data)["ask_id"].as_string() == AskRow.ask_id,
        FactoryEventRow.session_id == AskRow.session_id, FactoryEventRow.user_id == AskRow.user_id,
    )).where(
        FactoryEventRow.user_id == owner, FactoryEventRow.kind == "ask.withdrawn",
        col(FactoryEventRow.data)["reason"].as_string() == COWORK_RESTARTED,
        AskRow.user_id == owner, AskRow.state == "withdrawn",
        or_(
            and_(AskRow.source == "engine", AskRow.harness == "codex_engine"),
            and_(AskRow.source == "anton_stream", AskRow.harness == "anton"),
        ),
    ).order_by(col(FactoryEventRow.at).desc(), col(AskRow.opened_seq).desc(), AskRow.ask_id).limit(50)


def _recent_restarted_asks(*, session: Session, owner: str | None) -> list[OpenAsk]:
    """The latest Anton and Codex engine asks a quit or restart withdrew as "Cowork restarted", newest close first.

    Anton's closes give that reason at the quit's turn end (``turn_end_plan``'s
    ``shutdown``) and, for an ask the quit left open, at the next start's
    ``AskBroker.recover``. A Codex engine's ask closes with it when its engine's
    turn did not survive the restart. Each ask carries the time its ``ask.withdrawn``
    event names as ``closed_at``, and the reason as ``withdrawal_reason``.

    The read picks the 50 newest withdrawals first (``_newest_restart_withdrawals``)
    and names the agent of those 50 asks only, each from its session's
    launches (``_asks_with_agent_name``). So the naming costs the same however
    many asks a restart withdrew, and however many events their sessions hold.
    """
    if owner is None:
        return []
    newest = _newest_restart_withdrawals(owner=owner).subquery()
    rows = session.exec(
        _asks_with_agent_name().add_columns(newest.c.closed_at).join(newest, newest.c.ask_id == AskRow.ask_id)
        .order_by(newest.c.closed_at.desc(), newest.c.opened_seq.desc(), AskRow.ask_id)
    )
    return [_closed_ask(row=row, name=name, closed_at=at, withdrawal_reason=COWORK_RESTARTED) for row, name, at in rows]


#: The states of a closed ask, which the answer history lists.
_CLOSED_STATES = get_args(TerminalState)
#: History names these reasons. A question removed from a revised finding carries only its withdrawn state.
_HISTORY_WITHDRAWALS = frozenset(get_args(AnswerHistoryWithdrawal))


def read_answer_history(*, db_uri: str, owner_user_id: str | None, query: AnswerHistoryQuery) -> AnswerHistory:
    """One page of the owner's closed asks of a work item or an agent, newest close first.

    A work item's asks are those that name it, and those of its agents that name no work item. Each ask is named as
    the snapshot names it (``_asks_with_agent_name``), and a Library page question carries its page's title. The
    page is ordered and paged by ``AskRow.closed_at``, then by opening, so an ask that stayed open long lists by
    when it closed.

    Asks with ``opened_seq`` 0 are left out. Only rows stored before asks kept their opening's seq have it,
    and the cursor could not page past them: many of them share it.
    """
    if owner_user_id is None:
        return AnswerHistory(asks=[], next_before=None)
    reason = case((AskRow.state == "withdrawn", _closing_event(
        kind="ask.withdrawn", value=col(FactoryEventRow.data)["reason"].as_string(),
    )))
    if query.work_item_id is not None:
        # An agent's own asks, such as a Claude Code permission, name no work item: its member row ties them to one,
        # as the Inbox ties them (askWorkItemId).
        members = select(FactoryWorkItemMember.session_id).where(
            FactoryWorkItemMember.work_item_id == query.work_item_id,
        )
        subject = or_(AskRow.work_item_id == query.work_item_id,
                      and_(col(AskRow.work_item_id).is_(None), col(AskRow.session_id).in_(members)))
    else:
        subject = AskRow.session_id == query.session_id
    newest = select(AskRow.ask_id).where(
        AskRow.user_id == owner_user_id, col(AskRow.state).in_(_CLOSED_STATES), AskRow.opened_seq > 0, NOT_IN_INBOX,
        col(AskRow.closed_at).is_not(None), subject, NOT_KEPT,
    )
    if (cursor := query.cursor) is not None:
        newest = newest.where(or_(
            col(AskRow.closed_at) < cursor.closed_at,
            and_(AskRow.closed_at == cursor.closed_at, col(AskRow.opened_seq) < cursor.opened_seq),
        ))
    newest_first = (col(AskRow.closed_at).desc(), col(AskRow.opened_seq).desc())
    # The page's asks are picked first, so only they are named and read for their withdrawal.
    page = newest.order_by(*newest_first).limit(query.limit).subquery()
    with read_transaction(db_uri=db_uri) as session:
        rows = session.exec(
            _asks_with_agent_name().add_columns(reason).join(page, page.c.ask_id == AskRow.ask_id)
            .order_by(*newest_first)
        ).all()
        titles = _page_titles(session=session, page_ids={row.page_id for row, *_ in rows if row.page_id is not None})
    asks = [
        _closed_ask(
            row=row, name=name, model=AnsweredAsk, closed_at=row.closed_at,
            withdrawal_reason=why if why in _HISTORY_WITHDRAWALS else None,
            page_title=titles.get(row.page_id) if row.page_id is not None else None,
        )
        for row, name, why in rows
    ]
    if len(asks) < query.limit:
        return AnswerHistory(asks=asks, next_before=None)
    last = AnswerCursor(closed_at=asks[-1].closed_at, opened_seq=asks[-1].opened_seq)
    return AnswerHistory(asks=asks, next_before=last.encode())


def _recent_rule_saves(*, session: Session, owner: str | None, now: datetime) -> list[OpenAsk]:
    if owner is None:
        return []
    # A records delete removes the agent's rule turns and keeps its cards (``rule_card_undone``).
    rows = session.exec(
        _asks_with_agent_name().outerjoin(FactoryRuleTurn, FactoryRuleTurn.ask_id == AskRow.ask_id).where(
            AskRow.user_id == owner, AskRow.kind == "rule_proposal", AskRow.state == "answered",
            col(AskRow.answered_at) >= local_midnight(now=now), ~rule_card_undone(),
        ).order_by(col(AskRow.answered_at).desc())
    )
    saved = [(row, name) for row, name in rows if any(item.get("decision") in {"save", "edit"} for item in row.rules)]
    blocked = blocked_rule_undos(session=session, ask_ids=[row.ask_id for row, _ in saved])
    return [_closed_ask(row=row, name=name) for row, name in saved if row.ask_id not in blocked]


def _recent_change_cards(*, session: Session, owner: str | None, now: datetime) -> list[ChangeCard]:
    if owner is None:
        return []
    answered = [
        (row, name, [WorkItemChange.model_validate(data) for data in row.changes])
        for row, name in session.exec(_asks_with_agent_name().where(
            AskRow.user_id == owner, AskRow.kind == "work_item_change", AskRow.state == "answered",
        ).order_by(col(AskRow.answered_at).desc().nulls_last(), col(AskRow.opened_seq).desc()))
    ]
    current = current_work_items(session=session, work_item_ids={
        change.work_item_id for _, _, changes in answered for change in changes if change.outcome == "applied"
    })
    since = now - timedelta(hours=24)
    cards: list[ChangeCard] = []
    for row, name, changes in answered:
        if not any(change.outcome in ("applied", "refused") for change in changes):
            continue
        available = undo_available(changes=changes, current=current)
        if row.answered_at is not None and row.answered_at >= since or available:
            cards.append(_closed_ask(row=row, name=name, model=ChangeCard, undo_available=available))
        if len(cards) == RECENT_CHANGE_CARDS_LIMIT:
            break
    return cards


class _AskSettings:
    """What one snapshot reads for its next-agent asks' permission lines: each Code Project's mode and folders,
    once per Project. A Project whose stored settings fail validation gives all its asks None. A folder the
    sidecar may not search, such as a checkout under a folder it can't open, gives only the ask whose agent
    would work there a None folder. Each logs one warning per Project and snapshot; the go check reads the
    Project again strictly. It also reads the person's "Suggest each agent's picks" once for the open plans
    (``suggest_picks``), and Anton's write approval and whether the person's Anton runs on MindsHub once for the
    asks Auto may answer (``anton_write_approval``, ``anton_on_mindshub``)."""

    def __init__(self, session: Session) -> None:
        self._session = session
        self._modes: dict[str, PermissionMode | None] = {}
        self._folders = AgentFolders(session)
        self._claude_skips: dict[str, bool | None] = {}
        self._personal_kind_rows: dict[tuple[str, str, WorkKind], bool] = {}
        #: Whether this snapshot read Anton's write approval yet, and what it read: None for a read that failed.
        self._write_approval_read = False
        self._write_approval: AntonWriteApproval | None = None
        #: Whether this snapshot read the person's "Suggest each agent's picks" yet, and what it read: None for a
        #: read that failed.
        self._suggest_picks_read = False
        self._suggest_picks: bool | None = None
        #: Whether this snapshot read where the person's Anton runs yet, and what it read: None for a read that
        #: failed.
        self._anton_on_mindshub_read = False
        self._anton_on_mindshub: bool | None = None
        #: The Projects this snapshot couldn't read, each logged once.
        self._unreadable: set[str] = set()
        #: The Projects with a folder this snapshot couldn't search, each logged once.
        self._unsearchable: set[str] = set()

    def claude_skips_asks(self, *, project_id: str) -> bool | None:
        if project_id not in self._claude_skips:
            self._claude_skips[project_id] = claude_mindshub_skips_asks(project_id=project_id)
        return self._claude_skips[project_id]

    def personal_hold_row(self, *, row: AskRow, kind: WorkKind) -> bool:
        recorded = row.start_opening["prefill"].get("personal_row_behind_override")
        if isinstance(recorded, bool):
            return recorded
        # Older asks record the pick without its Settings scope.
        key = (row.user_id, row.project_id, kind)
        if key not in self._personal_kind_rows:
            try:
                self._personal_kind_rows[key] = personal_kind_behind_override(
                    session=self._session, owner=row.user_id, project_id=row.project_id, work_kind=kind,
                )
            except (ValidationError, OSError) as error:
                logger.warning("Cannot read the effective kind row for the held start", extra={"error_type": type(error).__name__})
                self._personal_kind_rows[key] = False
        return self._personal_kind_rows[key]

    def anton_write_approval(self) -> AntonWriteApproval | None:
        """Anton's write approval (``anton_write_approval``), read once per snapshot for the next-agent cards' mark
        and Auto's answers, or None when it can't be read."""
        if not self._write_approval_read:
            self._write_approval_read = True
            self._write_approval = anton_write_approval()
        return self._write_approval

    def suggest_picks(self, *, session: Session) -> bool | None:
        """The person's "Suggest each agent's picks", read once per snapshot when a plan's card needs it, or None
        when the app's settings can't be read (``suggests_picks``, which logs the failure). The snapshot then
        shows each plan with no suggestion."""
        if not self._suggest_picks_read:
            self._suggest_picks_read = True
            self._suggest_picks = suggests_picks(session=session)
        return self._suggest_picks

    def anton_on_mindshub(self, *, session: Session) -> bool | None:
        """Whether the person's Anton runs on MindsHub, read once per snapshot when Auto weighs an Anton ask or
        start, or None when the person's settings can't be read (``read_anton_on_mindshub``, which logs the
        failure). Auto then answers no Anton ask, and an answer's route reads the settings again."""
        if not self._anton_on_mindshub_read:
            self._anton_on_mindshub_read = True
            self._anton_on_mindshub = read_anton_on_mindshub(session=session)
        return self._anton_on_mindshub

    def permission(self, *, row: AskRow, flow_agent: FlowAgent) -> EnginePermission | None:
        """The agent's setting on the Codex engine, from its Code Project's mode."""
        if row.project_id not in self._modes:
            try:
                self._modes[row.project_id] = project_permission_mode(session=self._session, project_id=row.project_id)
            except (ValidationError, OSError):
                self._mark_unreadable(row=row)
                self._modes[row.project_id] = None
        mode = self._modes[row.project_id]
        return None if mode is None else engine_permission(flow_agent=flow_agent, project_mode=mode)

    def agent_folder(self, *, row: AskRow, flow_agent: FlowAgent, part_label: str | None) -> AgentFolder | None:
        """The folder the agent would work in first on Claude Code (``AgentFolders``)."""
        if row.work_item_id is None or row.project_id in self._unreadable:
            return None
        try:
            item = get_work_item_in_transaction(
                session=self._session, owner_user_id=row.user_id, work_item_id=row.work_item_id,
            )
        except WorkItemNotFound:
            return None
        try:
            return self._folders.folder(item=item, flow_agent=flow_agent, part_label=part_label)
        except WorkItemNotFound:
            return None
        except ValidationError:
            # The Project's stored settings fail validation, so none of its asks can name a folder.
            self._mark_unreadable(row=row)
        except OSError:
            # Only this ask's folder is out of reach; the Project's other asks name their own.
            if row.project_id not in self._unsearchable:
                self._unsearchable.add(row.project_id)
                logger.warning(
                    "A Code Project's folder can't be searched for a next-agent ask's Claude settings",
                    extra={"project_id": row.project_id},
                )
        return None

    def _mark_unreadable(self, *, row: AskRow) -> None:
        if row.project_id not in self._unreadable:
            self._unreadable.add(row.project_id)
            logger.warning(
                "A Code Project can't be read for its next-agent asks' permission settings",
                extra={"project_id": row.project_id},
            )


def _shows_permission_line(
    *, row: AskRow, proposal: Proposal, handoff: Handoff | None, open_handoffs: set[tuple[str, str, FlowAgent]],
) -> bool:
    """Whether the ask's card can show a permission line: an open next-agent ask with a work item and a proposal,
    except a coordinator's proposal of a later agent, which can start only through that agent's open hand-off."""
    if row.kind != "next_agent" or row.work_item_id is None:
        return False
    # Review is a first agent on Fix my PR alone; on every other kind it starts from its hand-off.
    first = proposal.flow_agent in FIRST_AGENTS and (proposal.flow_agent != "review" or proposal.work_kind == PR_FIX)
    if proposal.proposed_by_session_id is None or handoff is not None or first:
        return True
    return (row.project_id, row.work_item_id, proposal.flow_agent) in open_handoffs


def _kept_send_holds(*, session: Session, ask_ids: list[str]) -> dict[str, str]:
    """The hold reason of each Sent kept card's queued ``kept_ask`` record, by the card's id."""
    if not ask_ids:
        return {}
    record = FactorySendRecordRow
    return {ask_id: reason for ask_id, reason in session.exec(select(record.ask_id, record.reason).where(
        record.box == "kept_ask", record.state == "queued", col(record.ask_id).in_(ask_ids),
        col(record.reason).is_not(None),
    )).all()}


def _open_asks(
    *, session: Session, now: datetime, owner: str | None = None, stopped_waiting: Callable[[str], bool] = lambda _: False,
    work_item_id: str | None = None, audience: Audience | None = None,
) -> list[OpenAsk]:
    """The open asks the Inbox lists, oldest first. ``work_item_id`` lists only that work item's: the query reads
    them and the other open asks of their agents, which can hold them (``ask_holders``), and builds only the item's.
    ``audience`` lists the ones its reader sees (the module's docstring)."""
    # Count received openings, including asks already closed. A producer's
    # own clock cannot make its stream of arrivals disappear from the fold.
    # A Codex engine's own approvals and questions follow the person's approval
    # policy and each one stops the engine until it closes, so they never fold
    # the agent's other asks.
    window = timedelta(seconds=60)
    recent = (
        select(FactoryEventRow.user_id, FactoryEventRow.project_id, FactoryEventRow.session_id,
               FactoryEventRow.received_at, func.row_number().over(
                   partition_by=(FactoryEventRow.user_id, FactoryEventRow.project_id, FactoryEventRow.session_id),
                   order_by=(col(FactoryEventRow.received_at).desc(), col(FactoryEventRow.seq).desc()),
               ).label("rank"))
        .where(
            FactoryEventRow.kind == "ask.opened",
            FactoryEventRow.source != "engine",
            col(FactoryEventRow.received_at) > now - window,
            col(FactoryEventRow.received_at) <= now,
            col(FactoryEventRow.session_id).is_not(None),
        )
        .subquery()
    )
    # The fold ends when this agent's eleventh-newest opening leaves the window.
    # Send the deadline with the projection so even an idle view can unfold.
    fold_deadlines = {
        (user_id, project_id, session_id): received_at + window
        for user_id, project_id, session_id, received_at in session.exec(
            select(recent.c.user_id, recent.c.project_id, recent.c.session_id, recent.c.received_at)
            .where(recent.c.rank == 11)
        )
    }
    listed = _asks_with_agent_name().where(
        AskRow.state == "open",
        or_(col(AskRow.kind).not_in(OWNER_ONLY_ASK_KINDS), AskRow.user_id == owner),
        # A tray send's reopen go shows on that send's Sent row alone.
        NOT_IN_INBOX,
    )
    if audience is not None:
        listed = listed.where(audience.clause(author=col(AskRow.user_id), project_id=col(AskRow.project_id)))
    if work_item_id is not None:
        item_agents = select(AskRow.user_id, AskRow.project_id, AskRow.session_id).where(
            col(AskRow.state) == "open", col(AskRow.work_item_id) == work_item_id, col(AskRow.session_id).is_not(None),
        )
        listed = listed.where(or_(
            col(AskRow.work_item_id) == work_item_id,
            tuple_(col(AskRow.user_id), col(AskRow.project_id), col(AskRow.session_id)).in_(item_agents),
        ))
    rows = [
        (row, name, proposal_of(row=row), None if row.handoff is None else Handoff.model_validate(row.handoff))
        for row, name in session.exec(listed.order_by(AskRow.opened_at, AskRow.opened_seq, AskRow.ask_id))
    ]
    titles = _page_titles(session=session, page_ids={row.page_id for row, *_ in rows if row.page_id is not None})
    # A coordinator's proposal of a later agent starts through that agent's open hand-off on its work item.
    open_handoffs = {
        (row.project_id, row.work_item_id, proposal.flow_agent) for row, _, proposal, handoff in rows
        if row.kind == "next_agent" and row.work_item_id is not None and proposal is not None
        and handoff is not None and handoff.kind == "next"
    }
    settings = _AskSettings(session)
    # The fields ``settings`` answers say how this computer is set up. In org mode they'd read the server's own disk.
    on_this_computer = audience is None
    send_holds = _kept_send_holds(session=session, ask_ids=[
        row.ask_id for row, *_ in rows if row.kind == "kept_ask" and row.sent_at is not None
    ])
    # The same rule the answer route refuses by, so a card shows held exactly while its holder holds it.
    holders = ask_holders(rows=[row for row, *_ in rows], stopped_waiting=stopped_waiting)
    result: list[OpenAsk] = []
    for row, name, proposal, handoff in rows:
        if work_item_id is not None and row.work_item_id != work_item_id:
            # An ask of the item's agents that isn't the item's own, read only because it can hold theirs.
            continue
        agent = (row.user_id, row.project_id, row.session_id)
        queue_blocked_by = holders.get(row.ask_id)
        queue_blocked = queue_blocked_by is not None
        permission, agent_folder = None, None
        if on_this_computer and proposal is not None and _shows_permission_line(
            row=row, proposal=proposal, handoff=handoff, open_handoffs=open_handoffs,
        ):
            permission = settings.permission(row=row, flow_agent=proposal.flow_agent)
            agent_folder = settings.agent_folder(row=row, flow_agent=proposal.flow_agent, part_label=proposal.part_label)
        elif (on_this_computer and handoff is not None and handoff.then is not None
              and (next_agent := handoff.then.next_agent) is not None):
            # An open sign-off (only a sign-off carries ``then``) reads for the agent its answer opens, whose
            # checks its picks menu shows. Its preview takes no part, so neither does the folder.
            permission = settings.permission(row=row, flow_agent=next_agent)
            agent_folder = settings.agent_folder(row=row, flow_agent=next_agent, part_label=None)
        # The broker takes only the head of the queue. Share the card's reads with Auto once the ask reaches it.
        queued = queued_start_view(session=session, row=row) if row.queued_start is not None and on_this_computer else None
        offer = None if queue_blocked or queued is not None or not on_this_computer else auto_offer(
            session=session, row=row, claude_skips_asks=settings.claude_skips_asks,
            write_approval=settings.anton_write_approval, anton_payer=settings.anton_on_mindshub,
        )
        kept = row.kept
        if kept is not None and row.ask_id in send_holds:
            kept = {**kept, "send_hold": send_holds[row.ask_id]}
        ask = OpenAsk(
            **(row.model_dump() | {"proposal": proposal, "handoff": handoff, "kept": kept, "queued_start": queued}),
            author_id=None if audience is None else row.user_id,
            terminal_reason=terminal_reason(row=row), agent_name=name,
            coordinator_writing=(
                row.kind == "coordinator_replace" and row.sent_at is not None and not reviewing_replacement(
                    session=session, owner=row.user_id, project_id=row.project_id, session_id=row.session_id, ask_id=row.ask_id,
                )
            ),
            rule_publication_pending=save_pending(row=row), queue_blocked=queue_blocked,
            queue_blocked_by=queue_blocked_by, repeatedly_asking=agent in fold_deadlines,
            repeatedly_asking_until=fold_deadlines.get(agent),
            page_title=titles.get(row.page_id) if row.page_id is not None else None,
            permission=permission, agent_folder=agent_folder,
            claude_mindshub_skips_asks=(
                settings.claude_skips_asks(project_id=row.project_id)
                if row.kind == "next_agent" and on_this_computer else None
            ),
            anton_write_approval=(
                settings.anton_write_approval() if row.kind == "next_agent" and on_this_computer else None
            ),
            # A setting the snapshot can't read shows the plan with no suggestion.
            plan_picks=(
                plan_picks(session=session, row=row, suggest=settings.suggest_picks(session=session) is True)
                if hook_plan(row=row) and "inbox" in row.answerable_in and on_this_computer else None
            ),
            auto=offer if isinstance(offer, AutoAnswer) else None,
            auto_start_hold=offer if isinstance(offer, str) else None,
            auto_start_hold_personal_row=(
                isinstance(offer, str) and proposal is not None and proposal.work_kind is not None
                and settings.personal_hold_row(row=row, kind=proposal.work_kind)
            ),
        )
        result.append(ask if audience is None or row.user_id == audience.reader else _teammates_ask(ask))
    return result


def _teammates_ask(ask: OpenAsk) -> OpenAsk:
    """``ask`` as someone other than its author reads it. A Send back's ``sent_back`` starts the agent from the
    window that reads it, so it stays with the author."""
    handoff = None if ask.handoff is None else ask.handoff.model_copy(update={"sent_back": None, "sent_back_at": None})
    return hide_in_ask(ask.model_copy(update={"handoff": handoff}))


def _without_deleted_coordinators[A: OpenAsk](
    *, session: Session, projects: StoredProjects, asks: list[A], lost: Collection[str] = (),
) -> list[A]:
    """``asks`` without the ones a deleted project's coordinator asks, or any in the ``lost`` projects. The deleted
    project's other asks stay."""
    asks = [ask for ask in asks if ask.project_id not in lost]
    gone = [ask for ask in asks if projects.deleted(ask.project_id)]
    if not gone:
        return asks
    coordinators = set(session.exec(select(FactorySessionRow.session_id).where(
        col(FactorySessionRow.session_id).in_({ask.session_id for ask in gone if ask.session_id is not None}),
        col(FactorySessionRow.projection)["flow_agent"].as_string() == "coordinator",
    )))
    return [ask for ask in asks if ask.session_id not in coordinators]


def with_members[Q: Select](query: Q) -> Q:
    """``query`` over ``factory_events`` with each event's session's work
    item membership outer-joined beside it, NULL for a session that joined
    no work item. A session joins at most one work item, so each event stays
    one row."""
    return query.outerjoin(
        FactoryWorkItemMember, col(FactoryWorkItemMember.session_id) == col(FactoryEventRow.session_id),
    )


def named_by_work_item(*, work_item_id: str) -> ColumnElement[bool]:
    """Whether an event names the work item: the first way an event belongs to it (``of_work_item``)."""
    return FactoryEventRow.work_item_id == work_item_id


def joined_member(*, work_item_id: str) -> ColumnElement[bool]:
    """Whether an event of a ``with_members`` query names no work item and
    its session joined this one: the second way an event belongs to it
    (``of_work_item``)."""
    return col(FactoryEventRow.work_item_id).is_(None) & (FactoryWorkItemMember.work_item_id == work_item_id)


def of_work_item(*, work_item_id: str) -> ColumnElement[bool]:
    """Whether an event of a ``with_members`` query belongs to the work item:
    it names the item, or it names none and its session joined the item. A
    reader that pages through one item's events runs each way as its own
    query (``work_item_events``), so each finds its events by an index."""
    return or_(named_by_work_item(work_item_id=work_item_id), joined_member(work_item_id=work_item_id))


def _changed_by_events(*, session: Session, owner_user_id: str, work_item_id: str | None = None) -> dict[str, int]:
    """The seq of the last event that changes each of the owner's work items' Inbox entry, by the item's ID."""
    def changes(field: str) -> ColumnElement[bool]:
        return json_type_of(session, col(FactoryEventRow.data), field).is_not(None)

    # A source's own title names ``title_from`` beside ``title``. No person made that change, so it moves nothing.
    user_change = or_(
        *(changes(field) for field in INBOX_USER_FIELDS if field != "title"), changes("title") & ~changes("title_from"),
    )
    query = (
        with_members(
            select(FactoryEventRow.work_item_id, FactoryWorkItemMember.work_item_id, func.max(FactoryEventRow.seq))
            .select_from(FactoryEventRow)
        )
        .where(
            FactoryEventRow.user_id == owner_user_id,
            or_(col(FactoryEventRow.work_item_id).is_not(None), col(FactoryWorkItemMember.work_item_id).is_not(None)),
            or_(
                col(FactoryEventRow.kind).in_(INBOX_ORDER_ONLY_KINDS),
                FactoryEventRow.kind == "work_item.created",
                (FactoryEventRow.kind == "work_item.changed") & user_change,
            ),
        )
        .group_by(FactoryEventRow.work_item_id, FactoryWorkItemMember.work_item_id)
    )
    if work_item_id is not None:
        query = query.where(of_work_item(work_item_id=work_item_id))
    changed: dict[str, int] = {}
    for event_item_id, member_item_id, seq in session.exec(query):
        # An event that names its work item counts for that item; otherwise
        # it counts for the item its session joined.
        item_id = event_item_id if event_item_id is not None else member_item_id
        changed[item_id] = max(seq, changed.get(item_id, 0))
    return changed


def _changed_seqs(*, session: Session, owner_user_id: str, work_item_id: str | None = None) -> dict[str, int]:
    """Each work item's last seq that changes its Inbox entry, by the item's ID."""
    changed = _changed_by_events(session=session, owner_user_id=owner_user_id, work_item_id=work_item_id)
    # A New mark orders its entry; an event the rule left unmarked moves nothing.
    for item_id, seq in marked_seqs(session=session, user_id=owner_user_id).items():
        if work_item_id is None or item_id == work_item_id:
            changed[item_id] = max(seq, changed.get(item_id, 0))
    return changed


def handoff_choices(
    *, session: Session, item: WorkItem, start_pending: bool, stage: StageSignOff | None,
) -> tuple[StartSignOff | None, CloseHandoff | None]:
    """Read the current Plan's sign-off and the forward hand-off the person may close. The Done route reads
    these same choices again in its closing transaction, after any concurrent Start or new sign-off."""
    if (item.item_type != "work_item" or item.state != "in_progress"
            or item.flow_step not in STOP_HERE_AGENTS):
        return None, None
    if stage is None:
        return None, None
    subject, latest = stage
    if latest is not None and stop_in_force(session=session, item=item, signed=latest):
        # The person's Stop here opened no next agent, so its close is offered at once. While it holds, a Plan
        # stopped here has no Sign off that Build's Start counts (``approved_start_draft``), so no
        # ``start_sign_off`` either. Once the work item reopens, it reads below as a Sign off.
        return None, (None if start_pending
                      else close_after_sign_off(session=session, item=item, subject=subject, signed=latest))
    if item.flow_step not in ("start_work", "build"):
        # Only Plan's and Build's Sign off offer the close at the hand-off they open.
        return None, None
    plan = None
    if item.flow_step == "start_work":
        signed = approved_start_draft(session=session, item=item, subject_session_id=subject)
        if signed is not None:
            plan = StartSignOff(session_id=subject, linear_ticket_due=linear_ticket_pending(
                session=session, item=item, signed=signed,
            ))
    else:
        signed = latest
    if (not counts_as_sign_off(session=session, item=item, signed=signed) or start_pending
            or (plan is not None and plan.linear_ticket_due)):
        return plan, None
    return plan, close_after_sign_off(session=session, item=item, subject=subject, signed=signed)


def handoffs_under_way(*, session: Session, owner_user_id: str, starts: set[str] | None = None) -> set[str]:
    """The owner's open work items with a hand-off on its way to an agent (``SnapshotWorkItem.handoff_under_way``): a
    Start whose launch hasn't used its go yet, or a Sign off whose line hasn't started the agent's next turn yet. The
    side bar and ⌘K search both read it."""
    if starts is None:
        starts = starts_on_their_way(session=session, owner_user_id=owner_user_id)
    items = starts | lines_on_their_way(db=session, owner=owner_user_id)
    if not items:
        return items
    closed = session.exec(select(FactoryWorkItemRow.id).where(
        col(FactoryWorkItemRow.id).in_(items), col(FactoryWorkItemRow.state).in_(CLOSED_WORK_ITEM_STATES),
    )).all()
    return items - set(closed)


def _work_items(
    *, session: Session, owner_user_id: str | None, include: Collection[FactoryStateInclude], only: str | None = None,
    lost: Collection[str] = (),
) -> list[SnapshotWorkItem]:
    """The owner's work items as the snapshot carries them. Without ``dropped`` in ``include`` it leaves out the
    dropped ones whose ``pending_close`` is null and none of whose agents still runs, and without ``repositories`` it
    reads no repository and sends each item's ``repositories`` as None (``read_listed_work_items``). ``only`` reads
    the one work item with that ID, and ``lost`` names projects whose work items it leaves out."""
    if owner_user_id is None:
        return []
    changed = _changed_seqs(session=session, owner_user_id=owner_user_id, work_item_id=only)
    belongs = col(FactoryWorkItemRow.owner_user_id) == owner_user_id
    if lost:
        belongs &= col(FactoryWorkItemRow.project_id).not_in(sorted(lost))
    items = read_listed_work_items(
        session=session, belongs=belongs, with_repositories="repositories" in include, with_dropped="dropped" in include,
        only=only,
    )
    suggestions = window_suggestions(session=session, owner=owner_user_id, items=items)
    starts = starts_on_their_way(session=session, owner_user_id=owner_user_id)
    under_way = handoffs_under_way(session=session, owner_user_id=owner_user_id, starts=starts)
    result = []
    for item in items:
        stage = read_stage_sign_off(session=session, item=item)
        plan, close = handoff_choices(session=session, item=item, start_pending=item.id in starts, stage=stage)
        denied = denied_draft_pr(session=session, item=item, stage=stage)
        result.append(SnapshotWorkItem(
            **item.model_dump(exclude={"repositories"}), repositories=item.repositories,
            changed_seq=changed.get(item.id, 0), suggestion=suggestions.get(item.id),
            # Only an item in progress at Plan waits for its ticket, so no other item's Project is read.
            takes_linear_ticket=(item.state == "in_progress" and item.flow_step == "start_work"
                                 and takes_linear_ticket(session=session, item=item)),
            start_sign_off=plan, close_handoff=close, handoff_under_way=item.id in under_way,
            denied_draft_pr=DeniedDraftPr(
                session_id=stage.subject, ask_id=denied.ask_id, opened_seq=denied.opened_seq,
            ) if denied is not None and stage is not None else None,
            done_stage_session=done_stage_session(session=session, item=item, stage=stage),
        ))
    return result


def _teammates_work_items(
    *, session: Session, audience: Audience, include: Collection[FactoryStateInclude],
) -> list[SnapshotWorkItem]:
    """The work items other people made in the projects ``audience``'s reader sees, as ``_work_items`` reads them and
    without their authors' choices (the module's docstring)."""
    items = read_listed_work_items(
        session=session, belongs=audience.teammates(
            author=col(FactoryWorkItemRow.owner_user_id), project_id=col(FactoryWorkItemRow.project_id),
        ), with_repositories="repositories" in include, with_dropped="dropped" in include,
    )
    changed: dict[str, int] = {}
    under_way: set[str] = set()
    for author in sorted({item.owner_user_id for item in items}):
        changed |= _changed_by_events(session=session, owner_user_id=author)
        under_way |= handoffs_under_way(session=session, owner_user_id=author)
    return [
        SnapshotWorkItem(
            **item.model_dump(exclude={"repositories", "prompts", "pending_close", "snoozed_until"}),
            repositories=item.repositories, prompt_hidden=bool(item.prompts), changed_seq=changed.get(item.id, 0),
            takes_linear_ticket=False, start_sign_off=None, handoff_under_way=item.id in under_way,
            done_stage_session=done_stage_session(
                session=session, item=item, stage=read_stage_sign_off(session=session, item=item),
            ),
        )
        for item in items
    ]


def _latest_pages(
    *, session: Session, owner_user_id: str | None, rows: Collection[SessionRow],
) -> dict[str, LatestPage]:
    """The analysis page each of the owner's agents among ``rows`` most recently saved, by session ID
    (``SnapshotSessionRow.latest_page``); none with no owner. It reads one query per project for the pages, and
    one more for their titles."""
    if owner_user_id is None:
        return {}
    by_project: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        by_project[row.project_id].append(row.session_id)
    page_ids: dict[str, str] = {}
    for project_id, session_ids in by_project.items():
        page_ids.update(latest_page_ids_in_transaction(
            session=session, user_id=owner_user_id, project_id=project_id, session_ids=session_ids,
            kinds=ANALYSIS_KINDS,
        ))
    if not page_ids:
        return {}
    titles = dict(session.exec(select(LibraryPageRow.page_id, LibraryPageRow.title).where(
        col(LibraryPageRow.page_id).in_(set(page_ids.values())),
    )).all())
    return {
        session_id: LatestPage(page_id=page_id, title=titles[page_id]) for session_id, page_id in page_ids.items()
    }


def _approved_stops(*, session: Session, rows: list[SessionRow]) -> dict[str, list[str]]:
    """The declared stops a person approved in each agent's attempt (``SnapshotSessionRow.approved_stops``), by session.
    It reads nothing while no agent's skill declares a stop. One read answers for every agent that continues none."""
    declared = {
        row.session_id: stops for row in rows
        if (stops := [step.id for step in row.stage_steps or () if step.label is not None and step.kind == "stop"])
    }
    if not declared:
        return {}
    record = FactorySessionRecordRow
    answers = skill_stops.approved_by_session(db=session, session_ids=declared)
    for session_id, user_id, work_item_id in session.exec(select(
        record.session_id, record.user_id, record.work_item_id,
    ).where(col(record.session_id).in_(list(declared)), col(record.continues).is_not(None))).all():
        if work_item_id is None:
            continue
        try:
            item = get_work_item_in_transaction(session=session, owner_user_id=user_id, work_item_id=work_item_id)
        except WorkItemNotFound:
            continue
        answers[session_id] = skill_stops.approved(db=session, item=item, session_id=session_id)
    return {session_id: [step_id for step_id in declared[session_id] if step_id in answered]
            for session_id, answered in answers.items()}


def _picks_restarts_due(*, session: Session, owner_user_id: str | None, rows: Collection[SessionRow]) -> set[str]:
    """The owner's agents among ``rows`` that the window may start again now for the picks it saved
    (``SnapshotSessionRow.picks_restart_due``). It reads nothing while no saved pick waits; none with no owner."""
    waiting = [row.session_id for row in rows if row.runs_on is not None and row.state == "idle"]
    if owner_user_id is None or not waiting:
        return set()
    stored = session.exec(select(FactorySessionRow).where(
        col(FactorySessionRow.session_id).in_(waiting), FactorySessionRow.user_id == owner_user_id,
    )).all()
    return {row.session_id for row in stored if picks_restart_due(
        session=session, owner=owner_user_id, agent=SessionProjection.model_validate(row.projection),
    )}


def _read_snapshot(
    *, db_uri: str, now: datetime, owner_user_id: str | None,
    include: Collection[FactoryStateInclude] = FACTORY_STATE_INCLUDES,
    stopped_waiting: Callable[[str], bool] = lambda _: False, whose: Whose = "me",
) -> FactoryState:
    with read_transaction(db_uri=db_uri) as session:
        position = read_stream_position(session=session)
        audience = caller_audience(session=session, whose=whose)
        lost = frozenset() if audience is None else audience.lost
        rows = read_session_rows(session=session, audience=audience)
        authors = {} if audience is None else read_session_authors(session=session, session_ids=[row.session_id for row in rows])
        # Only its author's window acts on an agent, so what tells a window to act is read for the caller's own.
        own = rows if audience is None else [row for row in rows if authors[row.session_id] == audience.reader]
        owed = start_lines_owed_in_transaction(session=session, rows=own)
        part_labels = launch_part_labels(session=session, session_ids=[row.session_id for row in rows])
        approved_stops = _approved_stops(session=session, rows=rows)
        pages = _latest_pages(session=session, owner_user_id=owner_user_id, rows=own)
        for author in sorted(set(authors.values()) - {owner_user_id}):
            pages |= _latest_pages(
                session=session, owner_user_id=author, rows=[row for row in rows if authors[row.session_id] == author],
            )
        # Only a Claude Code agent's own plan holds a go.
        held_gos = held_approvals_in_transaction(
            session=session, session_ids=[row.session_id for row in own if row.harness == "claude_code"],
        )
        missing = missing_telemetry(
            session=session, now=now, launches={row.session_id: row.launch_seq for row in own if row.harness == "codex_tab"},
        )
        texts = texts_on_their_way(session=session, agents=[row for row in rows if row.state == "idle"])
        replies = {} if owner_user_id is None else agents_waiting_for_reply(session=session, owner=owner_user_id)
        restarts = _picks_restarts_due(session=session, owner_user_id=owner_user_id, rows=own)
        projects = stored_projects(session=session)
        listed = {row.session_id for row in rows}
        costs = read_session_costs(
            session=session, rows=[*own, *read_deleted_projects_coordinators(session=session, projects=projects)],
            owner_user_id=owner_user_id, now=now,
        )
        shown = partial(_without_deleted_coordinators, session=session, projects=projects, lost=lost)
        work_items = _work_items(session=session, owner_user_id=owner_user_id, include=include, lost=lost)
        if audience is not None and audience.whose == "everyone":
            work_items += _teammates_work_items(session=session, audience=audience, include=include)
            work_items.sort(key=lambda item: (item.created_at, item.id))
        return FactoryState(
            as_of_seq=position.last_seq, epoch=position.epoch, included=sorted(set(include)),
            open_asks=shown(asks=_open_asks(
                session=session, now=now, owner=owner_user_id, stopped_waiting=stopped_waiting, audience=audience,
            )),
            recent_rule_saves=shown(asks=_recent_rule_saves(session=session, owner=owner_user_id, now=now)),
            recent_change_cards=shown(asks=_recent_change_cards(session=session, owner=owner_user_id, now=now)),
            recent_expired_asks=shown(asks=_recent_expired_asks(session=session, owner=owner_user_id)),
            recent_restarted_asks=shown(asks=_recent_restarted_asks(session=session, owner=owner_user_id)),
            sessions=[
                SnapshotSessionRow(**dict(row), owes_start_line=row.session_id in owed,
                                   latest_page=pages.get(row.session_id), codex_telemetry_missing=row.session_id in missing,
                                   plan_restart=launch_restart(session=session, held=held_gos.get(row.session_id),
                                                               launch_seq=row.launch_seq),
                                   part_label=part_labels.get(row.session_id), text_on_its_way=row.session_id in texts,
                                   picks_restart_due=row.session_id in restarts,
                                   approved_stops=approved_stops.get(row.session_id, []),
                                   reply_wait=replies.get(row.session_id),
                                   author_id=authors.get(row.session_id))
                for row in rows
            ],
            work_items=work_items,
            unread=_unread(session=session, owner_user_id=owner_user_id, lost=lost),
            session_costs=[cost for cost in costs if cost.session_id in listed],
            today=read_today(
                session=session, owner_user_id=owner_user_id, since=local_midnight(now=now),
                unavailable=[cost.session_id for cost in costs if cost.cost_unavailable],
            ),
        )


def _unread(*, session: Session, owner_user_id: str | None, lost: Collection[str]) -> list[UnreadEntry]:
    """The owner's New entries, except those of work items in the ``lost`` projects."""
    if owner_user_id is None:
        return []
    entries = read_unread(session=session, user_id=owner_user_id)
    if not lost or not entries:
        return entries
    gone = set(session.exec(select(FactoryWorkItemRow.id).where(
        col(FactoryWorkItemRow.id).in_([entry.entry_key for entry in entries]),
        col(FactoryWorkItemRow.project_id).in_(sorted(lost)),
    )))
    return [entry for entry in entries if entry.entry_key not in gone]


def _read_settled[R: (FactoryState, FactoryStartedRows)](
    *, db_uri: str, now: datetime, read: Callable[[Callable[[str], bool]], R], owner: str | None,
) -> R:
    """``read`` with the ask broker's ``stopped_waiting``. When an open ask it read is past its deadline, or
    is a question whose ten minutes start now, the broker settles each such ask and ``read`` runs again, so the
    answer shows those asks as they are. In org mode only the author's own read writes to an ask."""
    broker = get_ask_broker(db_uri=db_uri)

    def stopped_waiting(ask_id: str) -> bool:
        return broker.stopped_waiting(ask_id=ask_id)

    result = read(stopped_waiting)
    due = [ask.ask_id for ask in result.open_asks if ask.author_id in (None, owner) and ((action := deadline_action(row=ask, now=now)) is not None
           and (action != "engine_overdue" or stopped_waiting(ask.ask_id)))
           # An older ask let go of this question, so its ten minutes start.
           or (clock_waits(row=ask) and not ask.queue_blocked)]
    if not due:
        return result
    broker.settle_deadlines(ask_ids=due, now=now)
    return read(stopped_waiting)


def read_started_rows(*, db_uri: str, owner_user_id: str, work_item_id: str) -> FactoryStartedRows:
    """``work_item_id``'s row and open asks as the lean snapshot carries them (``FactoryStartedRows``), with each of
    those asks past its deadline settled as ``read_factory_state`` settles it."""
    now = datetime.now(UTC)

    def read(stopped_waiting: Callable[[str], bool]) -> FactoryStartedRows:
        with read_transaction(db_uri=db_uri) as session:
            position = read_stream_position(session=session)
            return FactoryStartedRows(
                epoch=position.epoch, as_of_seq=position.last_seq,
                work_items=_work_items(session=session, owner_user_id=owner_user_id, include=(), only=work_item_id),
                open_asks=_without_deleted_coordinators(
                    session=session, projects=stored_projects(session=session), asks=_open_asks(
                        session=session, now=now, owner=owner_user_id, stopped_waiting=stopped_waiting,
                        work_item_id=work_item_id, audience=caller_audience(session=session, whose="me"),
                    ),
                ),
            )

    return _read_settled(db_uri=db_uri, now=now, read=read, owner=owner_user_id)


def read_factory_state(
    *, db_uri: str, owner_user_id: str | None = None,
    include: Collection[FactoryStateInclude] = FACTORY_STATE_INCLUDES, whose: Whose = "me",
) -> FactoryState:
    """The snapshot; ``work_items``, ``session_costs``, ``today`` and each row's
    ``latest_page`` hold ``owner_user_id``'s work items, agents' costs and
    totals and pages, and none without an owner. ``include`` names what
    ``work_items`` carries beyond the lean answer (``FactoryStateInclude``);
    it holds every value unless the caller narrows it, as the state route
    does from its ``?include=``. In org mode ``whose="everyone"`` adds other
    people's records (the module's docstring)."""
    now = datetime.now(UTC)
    return _read_settled(db_uri=db_uri, now=now, owner=owner_user_id, read=lambda stopped_waiting: _read_snapshot(
        db_uri=db_uri, now=now, owner_user_id=owner_user_id, include=include, stopped_waiting=stopped_waiting, whose=whose,
    ))
