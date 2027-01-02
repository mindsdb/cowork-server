"""One session record per agent Factory starts, with its conversations and interventions.

Only the launcher's ``session.launching`` that carries the start's picks
(``launch``) and ``started_by`` creates a record, so a session Factory didn't
start never gets one. Every later event of that session updates the record in
the event's own write transaction: ``cowork.factory.event_stream`` calls
``update_session_records`` once per stored event. The update runs in a
savepoint, so a failure in it rolls back the record's change alone, logs one
error line, and still stores the event.

Records hold no message text: no prompt, reply, title or note, and a source
link keeps its URL only up to the ticket's id. They're kept until a user
deletes them.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Annotated, Any, Literal, NamedTuple
from urllib.parse import urlsplit

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, TypeAdapter
from sqlmodel import Session, col, func, or_, select

from cowork.coding.git_transport import is_valid_branch_name
from cowork.factory.ask_records import NONBLOCKING_ASK_KINDS, AskKind, Harness, opened_ahead
from cowork.factory.events import (
    END_AGENT_REASON,
    ConversationOpener,
    EventSource,
    FactoryEvent,
    HarnessPick,
    LaunchPick,
    ModelEffort,
    PrefillSource,
    SessionLaunching,
    SessionLaunchingData,
    SuggestedModelEffort,
)
from cowork.factory.library_contracts import PageId
from cowork.factory.measurement_contracts import FindingCounts, InterventionKind, PullRequestId, RequestInput
from cowork.factory.models import (
    AskRow,
    FactoryConversationRecordRow,
    FactoryEventRow,
    FactoryInterventionRecordRow,
    FactorySessionRecordRow,
    FactorySessionRow,
    FactoryWorkItemMember,
    FactoryWorkItemRepositoryRow,
    FactoryWorkItemRow,
)
from cowork.factory.pr_attribution import RecordBranchFacts
from cowork.factory.session_state import SessionProjection
from cowork.factory.work_item_contracts import ConfirmedWorktree, DETACHED_AGENTS, FlowAgent, SourceLink, WorkKind
from cowork.factory.write_path import read_transaction, write_transaction

logger = logging.getLogger(__name__)

#: The version of the three records' shapes. A breaking change takes a new
#: version, with the old shape kept to read old rows.
SCHEMA_VERSION = 1

#: ``teammate``: someone else who may stop the person's agent did (``cowork.factory.cloud_stops``).
InterventionActor = Literal["user", "coordinator", "auto", "teammate"]

#: Which intervention an answered ask writes. A next-agent answer is a start,
#: recorded in the next agent's ``launch``, or a Not now, which starts nothing,
#: so it writes none, and neither does any other kind this map leaves out. A
#: kept card's Ask again or Answer reaches its agent as a line, and its Dismiss
#: reaches no agent, so only the first two count.
ASK_INTERVENTIONS: dict[AskKind, InterventionKind] = {
    "permission": "approval",
    "question": "answer",
    "plan_review": "answer",
    "sign_off": "answer",
    "skill_stop": "answer",
    "rule_proposal": "answer",
    "kept_ask": "answer",
}

#: The kinds this module reads. Every other kind skips the record write.
_RECORD_KINDS = frozenset({
    "session.launching", "session.started", "conversation.started", "conversation.ended", "session.ended",
    "turn.started", "turn.ended", "stopped", "interrupted", "failed", "ask.answered", "memory.proposed", "model.changed",
    "effort.changed", "resumed",
})


class _SessionRecordFields(BaseModel):
    model_config = ConfigDict(frozen=True)

    schema_version: int
    record_version: int
    session_id: str
    user_id: str
    project_id: str
    work_item_id: str | None
    flow_agent: FlowAgent
    work_kind: WorkKind | None
    flow_step: FlowAgent | None
    #: The step its agent last reported; None until its first report.
    agent_step: str | None
    source_ref: SourceLink | None
    #: "owner/name".
    repo: str | None
    #: None in a detached worktree.
    branch: str | None
    #: Each repository and branch the session took, in order. A repository appears again each time
    #: the session reclaimed its branch's folder from another agent.
    confirmed_worktrees: list[ConfirmedWorktree] | None = None
    prs: list[PullRequestId]
    attempt: int
    redo_of: str | None
    continues: str | None
    #: The agent a sub-session was started from; None for every other agent.
    parent_session_id: str | None = None
    launch: LaunchPick
    agent: Harness
    harness_version: str | None
    models: list[ModelEffort]
    working_seconds: float
    elapsed_seconds: float
    #: Micro-USD; None when any request is unpriced.
    usd_list: int | None
    usd_unpriced_requests: int
    interventions: dict[InterventionKind, int]
    outcome: Literal["merged", "accepted", "abandoned", "open"]
    outcome_source: Literal["pr", "work_item", "none"]
    finished_at: AwareDatetime | None = None
    findings: FindingCounts | None
    started_at: AwareDatetime
    ended_at: AwareDatetime | None
    last_activity_at: AwareDatetime


class StartBoxSessionRecord(_SessionRecordFields):
    """An agent the user started from the Start box, a coordinator from its start card, or an agent from a
    hand-off ask the window opened: the work item page's Start, or the ended card's Rerun or Start."""

    started_by: Literal["user"]


class NextAgentSessionRecord(_SessionRecordFields):
    """An agent the flow's next-agent ask started."""

    started_by: Literal["flow_step"]


class ProposalSessionRecord(_SessionRecordFields):
    """An agent the user started with Start on a coordinator's ``session_propose`` ask."""

    started_by: Literal["proposal"]


class LibraryUpdateSessionRecord(_SessionRecordFields):
    """An agent the user started to update one Library page, from the Start box or
    with a hand-off's run again of that agent."""

    started_by: Literal["library_update"]
    #: The page this agent may read and save as its writer would (``cowork.factory.library_update``).
    update_page_id: PageId


class SubSessionRecord(_SessionRecordFields):
    """A sub-session, which the user started from another agent's work (``cowork.factory.sub_sessions``)."""

    started_by: Literal["sub_session"]


SessionRecord = Annotated[
    StartBoxSessionRecord | NextAgentSessionRecord | ProposalSessionRecord | LibraryUpdateSessionRecord
    | SubSessionRecord,
    Field(discriminator="started_by"),
]
_SESSION_RECORD = TypeAdapter(SessionRecord)


class ConversationRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    schema_version: int
    record_version: int
    session_id: str
    #: 1 for the session's first conversation, then one more for each.
    index: int
    harness_session_id: str | None
    opened_by: ConversationOpener
    previous_index: int | None
    started_at: AwareDatetime
    ended_at: AwareDatetime | None
    turns: int
    usd_list: int | None
    usd_priced: int
    unpriced_requests: int
    #: Requests without an identified user turn. Any nonzero count means turn coverage is incomplete.
    unattributed_requests: int
    input_tokens: int


class InterventionRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    schema_version: int
    record_version: int
    session_id: str
    conversation_index: int | None
    harness_session_id: str | None
    turn_index: int | None
    kind: InterventionKind
    actor: InterventionActor
    at: AwareDatetime
    waited_seconds: float | None
    ask_id: str | None
    #: The source of the event that wrote it, or of the route a redirect came through.
    source: EventSource


def harness_default_pick(*, launched: HarnessPick) -> HarnessPick:
    """The pick a start opens on before anything fills it: the harness's own model and effort."""
    return HarnessPick(harness=launched.harness, launch_mode=launched.launch_mode, mode=launched.mode)


def _runs_where_suggested(*, selected: HarnessPick, opened_on: HarnessPick, recommended_harness: Harness | None) -> bool:
    harness = recommended_harness or opened_on.harness
    if selected.harness != harness:
        return False
    return harness != opened_on.harness or selected.launch_mode == opened_on.launch_mode


def launch_pick(
    *,
    launched: HarnessPick,
    approved: HarnessPick | None = None,
    prefill: HarnessPick | None = None,
    prefill_source: PrefillSource = "harness_default",
    resolved_prefill_model: str | None = None,
    recommended: SuggestedModelEffort | None = None,
    recommended_ultracode: bool | None = None,
    recommended_harness: Harness | None = None,
    agent_suggested: bool = False,
    by_auto: bool = False,
) -> LaunchPick:
    """The ``launch`` for a start's ``session.launching``: what the start
    opened on, what it recommended, and what launched.

    ``prefill`` defaults to the harness's own default, with ``prefill_source``
    ``harness_default``, until a start fills its picks from elsewhere. When
    the shell overrides an approved pick, the approval still determines ``took``.

    ``recommended`` is the suggestion the start's card showed (``launches._recommended``). A start that names
    ``recommended_harness`` took the recommendation only where it runs on that harness.
    ``agent_suggested`` marks a recommendation an agent's hand-off made, which names ``recommended_harness`` or
    keeps the prefill's harness. A start took it only where it also runs on that harness, and on the prefill's
    Claude path unless the suggestion moved to Claude Code from another harness, where it names no path.
    """
    selected = approved or launched
    opened_on = prefill or harness_default_pick(launched=selected)
    as_opened = selected.model_copy(update={"mode": opened_on.mode})
    if resolved_prefill_model is not None and selected.model == resolved_prefill_model:
        as_opened = as_opened.model_copy(update={"model": opened_on.model})
    if by_auto:
        took = "auto_mode"
    # The mode is the work item's, which no start picks, so a start in Auto on the picks it opened on took them.
    elif as_opened == opened_on:
        took = "prefill"
    elif recommended is not None and (selected.model, selected.effort) == (recommended.model, recommended.effort) and (
        recommended_ultracode is None or selected.ultracode == recommended_ultracode
    ) and (
        _runs_where_suggested(selected=selected, opened_on=opened_on, recommended_harness=recommended_harness)
        if agent_suggested else recommended_harness is None or selected.harness == recommended_harness
    ):
        took = "recommendation"
    else:
        took = "own_pick"
    return LaunchPick(
        prefill=opened_on, prefill_source=prefill_source, recommended=recommended,
        recommended_ultracode=recommended_ultracode, launched=launched, took=took,
    )


def source_ref_without_title(*, source: SourceLink) -> SourceLink:
    """``source`` with its URL cut after the ticket's id, so no title or text
    is kept. A URL with no id where the provider puts it keeps only its host.
    A user and password before the host are dropped too."""
    parts = urlsplit(source.url)
    host = parts.netloc.rpartition("@")[2]
    segments = [segment for segment in parts.path.split("/") if segment]
    if source.provider == "linear":
        marks, ticket = {"issue"}, source.ref
    else:
        marks, ticket = {"issues", "pull"}, source.ref.rpartition("#")[2]
    for position, segment in enumerate(segments[1:], start=1):
        if segments[position - 1] in marks and segment.casefold() == ticket.casefold():
            path = "/" + "/".join(segments[: position + 1])
            return source.model_copy(update={"url": f"{parts.scheme}://{host}{path}"})
    return source.model_copy(update={"url": f"{parts.scheme}://{host}"})


def update_session_records(*, session: Session, event: FactoryEvent, row: FactoryEventRow) -> None:
    """Update the records ``event`` touches, in the event's transaction."""
    if event.session_id is None or event.kind not in _RECORD_KINDS:
        return
    if event.kind in {"stopped", "resumed"}:
        # Acknowledgement and intervention commit together. Retrying an
        # acknowledged delivery cannot repair a missing record.
        _apply(session=session, event=event, row=row)
        return
    # The caller's own pending writes flush here, so an error in them is never
    # logged as the record's.
    session.flush()
    try:
        with session.begin_nested():
            _apply(session=session, event=event, row=row)
    except Exception:
        logger.exception(
            "factory session record update failed",
            extra={"session_id": event.session_id, "seq": row.seq, "event_kind": event.kind},
        )


#: The openers of a conversation that holds no history until its first turn: a first start and a ``/clear``.
_EMPTY_OPENERS = ("startup", "clear")

#: How a reseeded record's conversation is opened (``reseed_session_record``): as one that holds history from its
#: first moment, as a ``/resume`` opens one. No hook opens a ``resume`` with no conversation before it, since a
#: ``/resume`` always leaves one.
_KEPT_CONVERSATION_OPENER: ConversationOpener = "resume"


class KeptConversation(NamedTuple):
    """A conversation that holds history, whose record a records delete removes while the harness keeps it."""

    harness_session_id: str | None


def reseed_session_record(
    *, session: Session, launch: FactoryEventRow, branch_facts: RecordBranchFacts | None,
    conversation: KeptConversation | None,
) -> bool:
    """Create an empty session record from a stored launcher ``session.launching``, as storing it first did.

    A records delete calls this for an agent whose launch is still open, so
    the agent records again from its next turn. The new record keeps the
    deleted record's branch facts (``branch_facts``), as the launcher stored
    them for the launch: its ``confirmed_worktrees``, None included, and its
    ``repo`` and ``branch``, which a record with None there owns its branch
    by. So a pull request the agent opens on its branch still finds it
    (``pr_attribution.branch_targets``). With no deleted record, the new one
    keeps what ``_create`` gives it. ``conversation`` is the newest
    conversation the delete removed the record of while the harness keeps it.
    The new record then opens on it as a conversation that holds history from
    its first moment, opened by ``resume`` with no conversation before it and
    no turn, so a relaunch still resumes it
    (``latest_conversation_empty_in_transaction``) and the agent's next turn
    counts in it. The record's write runs in a savepoint:
    a stored launch that no longer parses, or a record that fails, logs one
    line, writes nothing and returns False, and the delete still commits.
    """
    session.flush()
    try:
        event = SessionLaunching(
            user_id=launch.user_id, project_id=launch.project_id, session_id=launch.session_id,
            harness_session_id=launch.harness_session_id, work_item_id=launch.work_item_id,
            harness=launch.harness, source="launcher", at=launch.at,
            data=SessionLaunchingData.model_validate(launch.data),
        )
        with session.begin_nested():
            _create(session=session, event=event, at=launch.at)
            created = session.get(FactorySessionRecordRow, launch.session_id)
            if created is not None and branch_facts is not None:
                created.repo, created.branch = branch_facts.repo, branch_facts.branch
                worktrees = branch_facts.confirmed_worktrees
                created.confirmed_worktrees = (
                    None if worktrees is None else [worktree.model_dump(mode="json") for worktree in worktrees]
                )
            if created is not None and conversation is not None:
                session.add(_conversation(
                    session_id=launch.session_id, index=1, opened_by=_KEPT_CONVERSATION_OPENER, previous_index=None,
                    at=launch.at, harness_session_id=conversation.harness_session_id,
                ))
    except Exception:
        logger.exception(
            "factory session record reseed failed",
            extra={"session_id": launch.session_id, "seq": launch.seq, "event_kind": launch.kind},
        )
        return False
    return session.get(FactorySessionRecordRow, launch.session_id) is not None


def record_redirect(*, db_uri: str, session_id: str, at: datetime, source: EventSource) -> bool:
    """Count a line the user sent to a working session, in its own transaction.

    A time later than now counts as now. A read checks first, so a session
    with nothing to count never waits on the writer lock. Call it from a
    worker thread, never on the event loop.
    """
    at = min(at.astimezone(UTC), datetime.now(UTC))
    with read_transaction(db_uri=db_uri) as session:
        if _redirect_turn(session=session, session_id=session_id, at=at) is None:
            return False
    with write_transaction(db_uri=db_uri) as session:
        return add_redirect(session=session, session_id=session_id, at=at, source=source)


def record_send_now(*, db_uri: str, session_id: str, at: datetime) -> bool:
    """Count the user's Send now that desktop main typed into the session's
    tab at ``at`` as one ``redirect``, in its own transaction.

    Desktop main types a Send now whatever the writer does, except into a
    dialog, so unlike ``record_redirect`` it counts while no turn runs and
    checks no ask the session waits on. It counts on the session's latest
    turn that started at or before ``at``, running or ended
    (``_latest_turn``), and on no turn, with ``turn_index`` None, before the
    session's first turn. A time later than now counts as now. Writes
    nothing, and answers False, when the session has no record. Call it
    from a worker thread, never on the event loop.
    """
    at = min(at.astimezone(UTC), datetime.now(UTC))
    with write_transaction(db_uri=db_uri) as session:
        record = session.get(FactorySessionRecordRow, session_id)
        if record is None:
            return False
        _add_intervention(
            session=session, record=record, kind="redirect", actor="user", at=at, source="window",
            turn_index=_latest_turn(session=session, session_id=session_id, at=at),
        )
        _touch(record=record, at=at)
        session.add(record)
        return True


def count_engine_steer(*, db_uri: str | None, session_id: str) -> None:
    """Count a steer the Code mode engine took, on a desktop with a factory store.

    The steer already happened, so a failed count logs one error line and
    leaves the steer as it was.
    """
    if db_uri is None:
        return
    try:
        record_redirect(db_uri=db_uri, session_id=session_id, at=datetime.now(UTC), source="engine")
    except Exception:
        logger.exception("factory steer count failed", extra={"session_id": session_id})


def add_redirect(*, session: Session, session_id: str, at: datetime, source: EventSource,
                 engine_turn_id: str | None = None) -> bool:
    """Count a line the user sent to a working session. Writes nothing, and
    answers False, unless the session has a record and was Working at ``at``."""
    turn_index = _redirect_turn(session=session, session_id=session_id, at=at, engine_turn_id=engine_turn_id)
    record = session.get(FactorySessionRecordRow, session_id)
    if turn_index is None or record is None:
        return False
    _add_intervention(
        session=session, record=record, kind="redirect", actor="user", at=at, source=source, turn_index=turn_index,
    )
    _touch(record=record, at=at)
    session.add(record)
    return True


def confirm_session_worktrees(
    *, session: Session, owner_user_id: str, project_id: str, work_item_id: str, session_id: str,
    assignments: Sequence[ConfirmedWorktree], reacquired: bool = False,
) -> None:
    """Record successful branch checkouts or handovers in the launcher's transaction.

    A session has one working branch per repository. A retry keeps its original
    confirmation time. An initial empty sequence records that no checkout was
    confirmed. Reclaiming the same branch adds the new effective time and
    preserves the earlier owner's interval for PRs opened before the reclaim.
    """
    row = session.get(FactorySessionRecordRow, session_id)
    item = _joined_work_item(session=session, session_id=session_id, work_item_id=work_item_id)
    if (
        item is None or row is None or row.work_item_id != work_item_id
        or item.owner_user_id != owner_user_id or row.user_id != owner_user_id
        or item.project_id != project_id or row.project_id != project_id
    ):
        raise ValueError("worktree confirmations require a session of the work item")
    repositories = {repo.casefold() for repo in session.exec(
        select(FactoryWorkItemRepositoryRow.repo).where(FactoryWorkItemRepositoryRow.work_item_id == item.id)
    )}
    history = [ConfirmedWorktree.model_validate(raw) for raw in row.confirmed_worktrees or []]
    by_repo = {entry.repo.casefold(): entry for entry in history}
    for assignment in assignments:
        key = assignment.repo.casefold()
        if key not in repositories or not is_valid_branch_name(assignment.branch):
            raise ValueError("worktree must name a selected repository and a valid branch")
        previous = by_repo.get(key)
        if previous and previous.branch != assignment.branch:
            raise ValueError("session already confirmed a different branch in this repository")
        if previous is None or (reacquired and assignment != previous):
            history.append(assignment)
            by_repo[key] = assignment
    stored = [entry.model_dump(mode="json") for entry in history]
    if stored != row.confirmed_worktrees:
        row.confirmed_worktrees = stored
        row.record_version += 1


def read_session_record(*, db_uri: str, session_id: str) -> SessionRecord | None:
    with read_transaction(db_uri=db_uri) as session:
        record = session.get(FactorySessionRecordRow, session_id)
        return None if record is None else session_record(row=record)


def session_record(*, row: FactorySessionRecordRow) -> SessionRecord:
    """A stored record, read as the arm its ``started_by`` names."""
    return _SESSION_RECORD.validate_python(row.model_dump(exclude={"verified_launch_item"}))


def read_conversations(*, db_uri: str, session_id: str) -> list[ConversationRecord]:
    with read_transaction(db_uri=db_uri) as session:
        rows = session.exec(
            select(FactoryConversationRecordRow)
            .where(FactoryConversationRecordRow.session_id == session_id)
            .order_by(col(FactoryConversationRecordRow.index))
        ).all()
        return [ConversationRecord.model_validate(row.model_dump()) for row in rows]


def read_interventions(*, db_uri: str, session_id: str) -> list[InterventionRecord]:
    with read_transaction(db_uri=db_uri) as session:
        rows = session.exec(
            select(FactoryInterventionRecordRow)
            .where(FactoryInterventionRecordRow.session_id == session_id)
            .order_by(col(FactoryInterventionRecordRow.id))
        ).all()
        return [InterventionRecord.model_validate(row.model_dump()) for row in rows]


def _apply(*, session: Session, event: FactoryEvent, row: FactoryEventRow) -> None:
    session_id = event.session_id
    assert session_id is not None
    record = session.get(FactorySessionRecordRow, session_id)
    if isinstance(event, SessionLaunching):
        if event.source != "launcher":
            return
        if record is None:
            _create(session=session, event=event, at=row.at)
        else:
            _relaunch(session=session, record=record, data=event.data, at=row.at)
        return
    if record is None:
        return
    at = row.at
    match event.kind:
        case "session.started":
            if event.source == "hook" and event.harness == "claude_code" and event.data.model:
                original = LaunchPick.model_validate(record.launch)
                launched = original.launched.with_reported_model(model=event.data.model)
                if launched != original.launched:
                    # Two launches can share a timestamp. Only the first can supply the record's release.
                    launches = session.exec(select(FactoryEventRow.seq).where(
                        FactoryEventRow.session_id == session_id, FactoryEventRow.kind == "session.launching",
                        FactoryEventRow.source == "launcher",
                    ).limit(2)).all()
                    if len(launches) == 1:
                        record.launch = {**record.launch, "launched": launched.model_dump(mode="json")}
            _current_conversation(session=session, record=record, at=at, harness_session_id=event.harness_session_id)
        case "conversation.started":
            _open_conversation(
                session=session, record=record, opened_by=event.data.opened_by, at=at,
                harness_session_id=event.harness_session_id,
            )
        case "conversation.ended":
            current = _latest_conversation(session=session, session_id=session_id)
            if current is not None and current.ended_at is None:
                current.ended_at = at
                current.record_version += 1
                session.add(current)
        case "turn.started":
            current = _current_conversation(
                session=session, record=record, at=at, harness_session_id=event.harness_session_id,
            )
            if not _joins_started_turn(session=session, row=row):
                current.turns += 1
                current.record_version += 1
                session.add(current)
        case "turn.ended":
            record.last_activity_at = max(record.last_activity_at, at)
            # A turn interrupted at or after the session's end stopped as part
            # of that end, as when End agent cancels an engine turn, so one End
            # counts once. An Esc before the end still counts when its report
            # arrives after the end. A turn Stop already recorded counts once too.
            # An abort Claude Code pins on the system or the session is no
            # intervention of the user's (``TurnEndedData.by_user``). A Pause
            # counts once, as the stop that ends it.
            if (
                event.data.reason == "interrupt" and event.data.by_user is not False
                and (record.ended_at is None or at < record.ended_at)
                and not _pausing(session=session, session_id=session_id)
                and not _already_stopped(session=session, session_id=session_id, turn_index=event.data.turn_index)
            ):
                _add_intervention(
                    session=session, record=record, kind="interrupt", actor="user", at=at, source=event.source,
                    turn_index=event.data.turn_index,
                )
        case "stopped" | "resumed":
            by_teammate = event.kind == "stopped" and event.data.stopped_by is not None
            _add_intervention(
                session=session, record=record, kind="resume" if event.kind == "resumed" else "stop",
                actor="teammate" if by_teammate else "user", at=at, source=event.source,
                turn_index=event.data.turn_index,
            )
        case "interrupted" | "failed":
            record.last_activity_at = max(record.last_activity_at, at)
        case "session.ended":
            _end(session=session, record=record, at=at)
            # Only the launcher's end is the user's click; a hook can send any reason.
            if event.data.reason == END_AGENT_REASON and event.source == "launcher":
                _add_intervention(session=session, record=record, kind="end", actor="user", at=at, source=event.source)
        case "ask.answered":
            ask = session.get(AskRow, event.data.ask_id)
            kind = ASK_INTERVENTIONS.get(ask.kind) if ask is not None else None
            # A completion observes the tool, not who approved it. User-configured
            # Claude hooks can answer the same native prompt as a person.
            if ask is not None and ask.hook_match is not None and event.data.answered_in == "tab":
                kind = None
            if ask is not None and ask.kind == "kept_ask" and event.data.decision == "dismiss":
                kind = None
            if kind is not None:
                _add_intervention(
                    session=session, record=record, kind=kind, at=at, source=event.source,
                    actor="auto" if event.data.answered_in == "auto" else "user",
                    # A Claude Code hook ask settles at a later hook, which can store the turn's end or the next
                    # turn's start first. The answer belongs to the turn open when the window sent it.
                    turn_index=(_turn_at(session=session, session_id=session_id, at=ask.sent_at)
                                if ask.hook_match is not None and ask.sent_at is not None
                                else _open_turn(session=session, session_id=session_id, before_seq=row.seq)),
                    waited_seconds=event.data.waited_seconds, ask_id=event.data.ask_id,
                )
        case "memory.proposed":
            if event.data.quote_passed:
                _add_intervention(
                    session=session, record=record, kind="correction", actor="user", at=at, source=event.source,
                    turn_index=_open_turn(session=session, session_id=session_id, before_seq=row.seq),
                )
        case "model.changed" | "effort.changed":
            _add_intervention(
                session=session, record=record, at=at, source=event.source, actor="user",
                kind="model_change" if event.kind == "model.changed" else "effort_change",
                turn_index=_open_turn(session=session, session_id=session_id, before_seq=row.seq),
            )
    _touch(record=record, at=at)
    session.add(record)


def _create(*, session: Session, event: SessionLaunching, at: datetime) -> None:
    data = event.data
    if data.launch is None or data.started_by is None:
        logger.warning(
            "factory session launch carries no start picks; no session record written",
            extra={"session_id": event.session_id},
        )
        return
    work_kind = flow_step = source_ref = repo = branch = None
    outcome, outcome_source, finished_at = "open", "none", None
    item = _joined_work_item(session=session, session_id=event.session_id, work_item_id=event.work_item_id)
    reserved = False
    if item is None and event.work_item_id and event.source == "launcher" and data.started_by in (
        "flow_step", "library_update", "user",
    ):
        # Hosted setup has reserved a hand-off's click, such as a run again of
        # an update agent or a Start the user opened from the work item's
        # page. Its process joins the item only after spawn, but its attempt
        # already has the approved launch context.
        claim = session.exec(select(AskRow.ask_id).where(
            AskRow.launch_session_id == event.session_id, AskRow.work_item_id == event.work_item_id,
            AskRow.user_id == event.user_id, AskRow.project_id == event.project_id, AskRow.kind == "next_agent",
            AskRow.state == "answered", AskRow.decision == "start", col(AskRow.handoff).is_not(None),
            col(AskRow.go_pick)["harness"].as_string() == event.harness,
            col(AskRow.go_pick)["flow_agent"].as_string() == data.flow_agent,
        )).first()
        if claim:
            item = session.get(FactoryWorkItemRow, event.work_item_id)
            reserved = item is not None and (item.owner_user_id, item.project_id) == (event.user_id, event.project_id)
    if item is not None and (item.owner_user_id, item.project_id) == (event.user_id, event.project_id):
        work_kind = item.work_kind
        # A hosted hand-off advances the item only at spawn, so the item still names the agent before this one.
        if data.flow_agent == "sub_session":
            # It runs no stage, so it counts in none.
            flow_step = None
        else:
            flow_step = data.flow_agent if data.started_by in ("flow_step", "user") else item.flow_step
        if item.sources:
            source_ref = source_ref_without_title(source=SourceLink.model_validate(item.sources[0])).model_dump()
        repo = session.exec(
            select(FactoryWorkItemRepositoryRow.repo)
            .where(FactoryWorkItemRepositoryRow.work_item_id == item.id)
            .order_by(col(FactoryWorkItemRepositoryRow.position))
            .limit(1)
        ).first()
        branch = None if data.flow_agent in DETACHED_AGENTS else item.branch
        from cowork.factory import measurement_rollup_tables as totals

        inherited = session.execute(select(totals.items.c.outcome, totals.items.c.finished_at).where(
            totals.items.c.work_item_id == item.id
        )).first()
        if inherited and inherited.outcome in {"open", "accepted", "merged", "abandoned"}:
            outcome, finished_at = inherited
            outcome_source = "pr" if item.prs else "work_item"
    values: dict[str, Any] = dict(
        session_id=event.session_id, schema_version=SCHEMA_VERSION, record_version=1, started_by=data.started_by,
        update_page_id=data.update_page_id, user_id=event.user_id, project_id=event.project_id, work_item_id=event.work_item_id,
        flow_agent=data.flow_agent, work_kind=work_kind, flow_step=flow_step, agent_step=None,
        source_ref=source_ref, repo=repo, branch=branch, confirmed_worktrees=[], prs=[], attempt=data.attempt, redo_of=data.redo_of,
        continues=data.continues,
        parent_session_id=data.sub_session.parent_session_id if data.sub_session else None,
        launch=data.launch.model_dump(mode="json"), agent=event.harness,
        harness_version=data.harness_version, models=[], working_seconds=0.0, elapsed_seconds=0.0, usd_list=0,
        usd_unpriced_requests=0, interventions={}, outcome=outcome, outcome_source=outcome_source, finished_at=finished_at, findings=None,
        started_at=at, ended_at=None, last_activity_at=at,
    )
    # A value no read could parse fails here, inside the savepoint, and never commits.
    _SESSION_RECORD.validate_python(values)
    session.add(FactorySessionRecordRow(**values, verified_launch_item=reserved))


def _relaunch(*, session: Session, record: FactorySessionRecordRow, data: SessionLaunchingData, at: datetime) -> None:
    """A relaunch under the same session id, as after a quit, keeps the one
    record. Its first ``session.started`` continues the newest conversation
    and opens none, so an ended record and its newest conversation open
    again."""
    if record.ended_at is not None:
        record.ended_at = None
        current = _latest_conversation(session=session, session_id=record.session_id)
        if current is not None and current.ended_at is not None:
            current.ended_at = None
            current.record_version += 1
            session.add(current)
    if data.harness_version is not None:
        record.harness_version = data.harness_version
    _touch(record=record, at=at)
    session.add(record)


def _joined_work_item(*, session: Session, session_id: str | None, work_item_id: str | None) -> FactoryWorkItemRow | None:
    """The work item the launcher joined this session to before its launch,
    when it's the one the launch names."""
    if session_id is None or work_item_id is None:
        return None
    member = session.exec(
        select(FactoryWorkItemMember).where(FactoryWorkItemMember.session_id == session_id)
    ).one_or_none()
    if member is None or member.work_item_id != work_item_id:
        return None
    return session.get(FactoryWorkItemRow, member.work_item_id)


def _touch(*, record: FactorySessionRecordRow, at: datetime) -> None:
    """Every update bumps ``record_version`` and moves the wall clock on."""
    record.record_version += 1
    elapsed = ((record.ended_at or at) - record.started_at).total_seconds()
    record.elapsed_seconds = max(record.elapsed_seconds, elapsed)


def _end(*, session: Session, record: FactorySessionRecordRow, at: datetime) -> None:
    if record.ended_at is None:
        record.ended_at = at
    record.last_activity_at = max(record.last_activity_at, at)
    current = _latest_conversation(session=session, session_id=record.session_id)
    if current is not None and current.ended_at is None:
        current.ended_at = at
        current.record_version += 1
        session.add(current)


def _latest_conversation(*, session: Session, session_id: str) -> FactoryConversationRecordRow | None:
    return session.exec(_foreground_conversations(session_id=session_id).limit(1)).first()


def _foreground_conversations(*, session_id: str):
    table = FactoryConversationRecordRow
    return select(table).where(table.session_id == session_id, col(table.codex_usage_only).is_(False)).order_by(
        col(table.ended_at).is_(None).desc(), col(table.ended_at).desc(), col(table.index).desc(),
    )


def latest_conversation_empty_in_transaction(*, session: Session, session_id: str) -> bool:
    """Whether the session's newest conversation holds no history, read in the
    caller's transaction: the session has none yet, or its newest is a first
    start or a ``/clear`` with no turn since. A ``/resume`` or ``/branch``
    opens on a conversation that already holds history, so it is never empty.

    Conversation rows exist only beside the session's record, so a session
    with no record, as from an older build or a record write that failed,
    reads as not empty: nothing says its conversation holds no history."""
    if session.get(FactorySessionRecordRow, session_id) is None:
        return False
    latest = _latest_conversation(session=session, session_id=session_id)
    return latest is None or (latest.turns == 0 and latest.opened_by in _EMPTY_OPENERS)


def kept_conversation_in_transaction(*, session: Session, session_id: str) -> KeptConversation | None:
    """The session's newest conversation when it holds history, read in the caller's transaction; None when the
    session has none, or its newest is a first start or a ``/clear`` with no turn since.

    A records delete reads it before it removes the conversation's record. It reads columns only, so no loaded
    row holds the key that the reseeded record's conversation takes (``reseed_session_record``)."""
    conversation = FactoryConversationRecordRow
    latest = session.execute(
        _foreground_conversations(session_id=session_id).with_only_columns(
            col(conversation.harness_session_id), col(conversation.opened_by), col(conversation.turns),
        ).limit(1)
    ).first()
    if latest is None or (latest.turns == 0 and latest.opened_by in _EMPTY_OPENERS):
        return None
    return KeptConversation(harness_session_id=latest.harness_session_id)


def has_recorded_conversation_in_transaction(*, session: Session, session_id: str, conversation: str | None) -> bool:
    """Positive evidence that this hosted conversation has history, including before a records deletion."""
    if not conversation:
        return False
    kept = kept_conversation_in_transaction(session=session, session_id=session_id)
    if kept is not None:
        return kept.harness_session_id == conversation
    # A turn can survive a missing record from an older build. An empty record by itself proves no history.
    return session.exec(select(FactoryEventRow.seq).where(
        FactoryEventRow.session_id == session_id, FactoryEventRow.harness_session_id == conversation,
        FactoryEventRow.kind == "turn.started", col(FactoryEventRow.source).in_(("hook", "agent_view")),
    ).limit(1)).first() is not None


def latest_conversation_reseeded_in_transaction(*, session: Session, session_id: str) -> bool:
    """Whether the session's newest conversation is the one a records delete opened its reseeded record on
    (``reseed_session_record``), with no turn in it yet, read in the caller's transaction."""
    latest = _latest_conversation(session=session, session_id=session_id)
    return (
        latest is not None and latest.turns == 0 and latest.previous_index is None
        and latest.opened_by == _KEPT_CONVERSATION_OPENER
    )


def _joins_started_turn(*, session: Session, row: FactoryEventRow) -> bool:
    """Whether the stored ``turn.started`` ``row`` is a further prompt of a turn the session already started: an
    earlier start carries its turn index and its native prompt id, as for a Codex tab's message entered while a turn
    runs, which joins that turn (``codex_hook_adapter``). Another Claude Code session's message joins by its turn index
    alone, since the start of a turn mail opened has no prompt id and a drained turn's id is new
    (``claude_hook_adapter``)."""
    earlier = select(FactoryEventRow.seq).where(
        FactoryEventRow.session_id == row.session_id, FactoryEventRow.kind == "turn.started",
        FactoryEventRow.seq < row.seq, FactoryEventRow.turn_index == row.data.get("turn_index"),
    )
    if row.data.get("opened_by") != "peer_message":
        if row.prompt_id is None:
            return False
        earlier = earlier.where(FactoryEventRow.prompt_id == row.prompt_id)
    return session.exec(earlier.limit(1)).first() is not None


def _current_conversation(
    *, session: Session, record: FactorySessionRecordRow, at: datetime, harness_session_id: str | None,
) -> FactoryConversationRecordRow:
    """The session's latest conversation, opening its first when it has none.

    A relaunch whose newest conversation is empty
    (``latest_conversation_empty_in_transaction``) starts a fresh harness
    session, so that conversation takes the new id.
    """
    current = _latest_conversation(session=session, session_id=record.session_id)
    if current is None:
        return _open_conversation(session=session, record=record, opened_by="startup", at=at,
                                  harness_session_id=harness_session_id)
    if current.turns == 0 and harness_session_id is not None and current.harness_session_id != harness_session_id:
        if record.agent == "codex_tab" and (
            current.has_codex_measurements and current.harness_session_id is not None
            or _usage_only_conversation(session, record.session_id, harness_session_id) is not None
        ):
            # A startup request may cost money without opening a user turn. Keep its original conversation.
            return _open_conversation(session=session, record=record, opened_by="startup", at=at,
                                      harness_session_id=harness_session_id)
        current.harness_session_id = harness_session_id
        current.record_version += 1
        session.add(current)
    return current


def _open_conversation(
    *, session: Session, record: FactorySessionRecordRow, opened_by: ConversationOpener, at: datetime,
    harness_session_id: str | None,
) -> FactoryConversationRecordRow:
    previous = _latest_conversation(session=session, session_id=record.session_id)
    if previous is not None and previous.ended_at is None:
        previous.ended_at = at
        previous.record_version += 1
        session.add(previous)
    conversation = _usage_only_conversation(session, record.session_id, harness_session_id) if record.agent == "codex_tab" else None
    previous_index = previous.index if previous else None
    if conversation is None:
        index = _next_conversation_index(session, record.session_id) if record.agent == "codex_tab" else (previous_index or 0) + 1
        conversation = _conversation(
            session_id=record.session_id, index=index, opened_by=opened_by,
            previous_index=previous_index, at=at, harness_session_id=harness_session_id,
        )
    else:
        # The tab's own boundary identifies this previously unassigned thread as its conversation.
        conversation.codex_usage_only = False
        conversation.opened_by = opened_by
        conversation.previous_index = previous_index
        conversation.ended_at = None
        conversation.record_version += 1
    session.add(conversation)
    session.flush()
    return conversation


def _next_conversation_index(session: Session, session_id: str) -> int:
    table = FactoryConversationRecordRow
    return (session.scalar(select(func.max(table.index)).where(table.session_id == session_id)) or 0) + 1


def _usage_only_conversation(session: Session, session_id: str, native: str | None) -> FactoryConversationRecordRow | None:
    table = FactoryConversationRecordRow
    return session.exec(select(table).where(
        table.session_id == session_id, table.harness_session_id == native, col(table.codex_usage_only).is_(True),
    ).order_by(col(table.index).desc()).limit(1)).first()


def codex_observed_conversation(*, session: Session, session_id: str, native: str, at: datetime,
                                create: bool, before: datetime | None = None) -> int | None:
    """Find a native thread's conversation at event time without changing the tab's foreground lifecycle."""
    table = FactoryConversationRecordRow
    candidates = select(table).where(table.session_id == session_id, table.harness_session_id == native)
    if before is not None:
        candidates = candidates.where(table.started_at < before)
    known = session.exec(candidates.where(table.started_at <= at).order_by(
        col(table.started_at).desc(), col(table.index).desc()).limit(1)).first()
    if known is None:
        # Conversation-start hooks and the exporter arrive independently. A start's receipt can follow its usage.
        known = session.exec(candidates.order_by(table.started_at, table.index).limit(1)).first()
    if known is None:
        if not create:
            return None
        known = _conversation(session_id=session_id, index=_next_conversation_index(session, session_id),
                              opened_by="startup", previous_index=None, at=at, harness_session_id=native)
        known.codex_usage_only = True
        known.ended_at = at
        session.add(known)
    if known.codex_usage_only:
        known.started_at = min(known.started_at, at)
        known.ended_at = max(known.ended_at, at)
    known.has_codex_measurements = True
    return known.index


def codex_measurement_conversation(*, session: Session, session_id: str, harness_session_id: str, at: datetime) -> int:
    """Reserve a conversation when an authenticated launch first supplies pending usage.

    An older launch can still have pending requests when the process starts a new conversation.
    The reservation keeps those totals attached to the conversation that produced them.
    """
    record = session.get(FactorySessionRecordRow, session_id)
    if record is None or record.agent != "codex_tab":
        raise ValueError("Codex usage must belong to a recorded tab")
    table = FactoryConversationRecordRow
    known = session.exec(select(table).where(
        table.session_id == session_id, table.harness_session_id == harness_session_id,
        col(table.codex_usage_only).is_(False), table.started_at <= at,
    ).order_by(col(table.index).desc()).limit(1)).first()
    if known is None:
        known = _current_conversation(session=session, record=record, at=at, harness_session_id=harness_session_id)
        if known.harness_session_id != harness_session_id:
            known = _open_conversation(session=session, record=record, opened_by="startup", at=at,
                                       harness_session_id=harness_session_id)
    if not known.has_codex_measurements:
        known.has_codex_measurements = True
        session.add(known)
    return known.index


def _conversation(
    *, session_id: str, index: int, opened_by: ConversationOpener, previous_index: int | None, at: datetime,
    harness_session_id: str | None,
) -> FactoryConversationRecordRow:
    return FactoryConversationRecordRow(
        session_id=session_id, index=index, schema_version=SCHEMA_VERSION, record_version=1,
        harness_session_id=harness_session_id, opened_by=opened_by, previous_index=previous_index, started_at=at,
        ended_at=None, turns=0, usd_list=0, input_tokens=0,
    )


def _latest_open_turn(*, session: Session, session_id: str, through, order, engine_turn_id: str | None = None) -> int | None:
    # An interrupt for an older turn may arrive after a newer turn opens. Only
    # that newer turn's end (or a whole-session boundary) can close it.
    rows = select(FactoryEventRow.kind, FactoryEventRow.data).where(FactoryEventRow.session_id == session_id, through)
    opener = session.exec(rows.where(FactoryEventRow.kind == "turn.started").order_by(*order).limit(1)).first()
    if opener is None or type(opener.data.get("turn_index")) is not int:
        return None
    if engine_turn_id is not None and opener.data.get("engine_turn_id") != engine_turn_id:
        return None
    turn_index = opener.data["turn_index"]
    index = col(FactoryEventRow.turn_index)
    boundary = or_(
        col(FactoryEventRow.kind).in_(("turn.started", "interrupted", "failed", "session.ended", "session.launching")),
        (FactoryEventRow.kind == "turn.ended") & (index >= turn_index),
        ((FactoryEventRow.kind == "stopped") & (index.is_(None) | (index >= turn_index))
         & col(FactoryEventRow.data)["next_prompt"].as_boolean().is_(False)
         & col(FactoryEventRow.data)["preserve_current_turn"].as_boolean().is_not(True)),
    )
    latest = session.exec(rows.where(boundary).order_by(*order).limit(1)).one()
    return turn_index if latest.kind == "turn.started" else None


def _open_turn(*, session: Session, session_id: str, before_seq: int) -> int | None:
    return _latest_open_turn(session=session, session_id=session_id, through=FactoryEventRow.seq < before_seq,
                             order=(col(FactoryEventRow.seq).desc(),))


def _latest_turn(*, session: Session, session_id: str, at: datetime) -> int | None:
    """The index of the session's latest turn that started at or before ``at``, whether it still runs or ended;
    None before its first turn."""
    opener = session.exec(select(FactoryEventRow.data).where(
        FactoryEventRow.session_id == session_id, FactoryEventRow.kind == "turn.started", FactoryEventRow.at <= at,
    ).order_by(col(FactoryEventRow.at).desc(), col(FactoryEventRow.seq).desc()).limit(1)).first()
    turn_index = None if opener is None else opener.get("turn_index")
    return turn_index if type(turn_index) is int else None


def _turn_at(*, session: Session, session_id: str, at: datetime, engine_turn_id: str | None = None) -> int | None:
    """The turn open at ``at`` by event time, including late openers and closers."""
    return _latest_open_turn(session=session, session_id=session_id, through=FactoryEventRow.at <= at,
                             order=(col(FactoryEventRow.at).desc(), col(FactoryEventRow.seq).desc()), engine_turn_id=engine_turn_id)


def _redirect_turn(*, session: Session, session_id: str, at: datetime, engine_turn_id: str | None = None) -> int | None:
    """Attribute a line by event time, including late openers and closers."""
    if session.get(FactorySessionRecordRow, session_id) is None:
        return None
    turn = _turn_at(session=session, session_id=session_id, at=at, engine_turn_id=engine_turn_id)
    return None if turn is None or _waits_on_an_ask(session=session, session_id=session_id, at=at) else turn


def _waits_on_an_ask(*, session: Session, session_id: str, at: datetime) -> bool:
    """Whether the session waited on an ask at ``at``. An ask it waits on
    moves it from Working to Needs you. An Enter then answers the
    ask's menu, and the answer counts on its own. An ask the agent doesn't
    wait on, such as a rule proposal or a question on its Library page,
    leaves it Working, and so does an ask whose answer the window delivered. The sub-issues' card, which Cowork opens
    ahead of Build's calls, holds Build only once a part's hook or call waits on it, which its ``ask.returned`` says,
    as in ``session_state``."""
    query = select(AskRow.ask_id, AskRow.kind, AskRow.source).where(
        AskRow.session_id == session_id,
        col(AskRow.kind).not_in(NONBLOCKING_ASK_KINDS), col(AskRow.page_id).is_(None),
        AskRow.opened_at <= at,
        or_(AskRow.state == "open", col(AskRow.answered_at) > at),
        or_(col(AskRow.sent_at).is_(None), col(AskRow.sent_at) > at),
    )
    rows = session.exec(query).all()
    ahead = [ask_id for ask_id, kind, source in rows if opened_ahead(kind=kind, source=source)]
    if len(ahead) < len(rows):
        return True
    return bool(ahead) and session.exec(select(FactoryEventRow.seq).where(
        FactoryEventRow.session_id == session_id, FactoryEventRow.kind == "ask.returned", FactoryEventRow.at <= at,
        col(FactoryEventRow.data)["ask_id"].as_string().in_(ahead),
    ).limit(1)).first() is not None


def _pausing(*, session: Session, session_id: str) -> bool:
    """Whether the person's Pause is under way for the agent, so its key ended the turn."""
    stored = session.get(FactorySessionRow, session_id)
    attempt = SessionProjection.model_validate(stored.projection).stop_attempt if stored is not None else None
    return attempt is not None and attempt.interrupt_turn


def _already_stopped(*, session: Session, session_id: str, turn_index: int) -> bool:
    conversation = _latest_conversation(session=session, session_id=session_id)
    return session.exec(select(FactoryInterventionRecordRow.id).where(
        FactoryInterventionRecordRow.session_id == session_id, FactoryInterventionRecordRow.kind == "stop",
        FactoryInterventionRecordRow.turn_index == turn_index,
        FactoryInterventionRecordRow.conversation_index == (conversation.index if conversation else None),
    ).limit(1)).first() is not None


def record_page_answer_in_transaction(*, session: Session, ask: AskRow) -> None:
    """Write the writer's ``answer`` intervention for its Library page question, answered in the Inbox, in the
    answer's own write. The ask's ``ask.answered`` names no session, since no harness holds a page's question, so
    the event fold never reaches the writer's record."""
    if ask.session_id is None or ask.answered_at is None:
        return
    record = session.get(FactorySessionRecordRow, ask.session_id)
    if record is None or (record.user_id, record.project_id) != (ask.user_id, ask.project_id):
        return
    _add_intervention(
        session=session, record=record, kind=ASK_INTERVENTIONS["question"], actor="user", at=ask.answered_at,
        source="window", waited_seconds=ask.waited_seconds, ask_id=ask.ask_id,
    )
    _touch(record=record, at=ask.answered_at)
    session.add(record)


def _add_intervention(
    *, session: Session, record: FactorySessionRecordRow, kind: InterventionKind, actor: InterventionActor,
    at: datetime, source: EventSource, turn_index: int | None = None, waited_seconds: float | None = None,
    ask_id: str | None = None,
) -> None:
    current = _latest_conversation(session=session, session_id=record.session_id)
    session.add(FactoryInterventionRecordRow(
        session_id=record.session_id, schema_version=SCHEMA_VERSION, record_version=1,
        conversation_index=None if current is None else current.index,
        harness_session_id=None if current is None else current.harness_session_id,
        turn_index=turn_index, kind=kind, actor=actor, at=at, waited_seconds=waited_seconds, ask_id=ask_id,
        source=source,
    ))
    # A new dict, so the JSON column sees the change.
    record.interventions = {**record.interventions, kind: record.interventions.get(kind, 0) + 1}
    from cowork.factory.measurement_rollups import add_intervention

    add_intervention(session=session, session_id=record.session_id, kind=kind)

def record_request(*, db_uri: str, request: RequestInput, now: datetime | None = None) -> None:
    """Submit one model attempt to the session's durable measurement writer."""
    from cowork.factory.measurement_writer import record_request as submit

    submit(db_uri=db_uri, request=request, now=now)
