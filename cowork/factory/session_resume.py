"""The state and note the window shows before resuming an agent, and the turn that acknowledges that click."""

import hashlib
import os
from collections.abc import Collection, Sequence
from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field
from sqlmodel import Session, col, select
from sqlmodel.sql.expression import SelectOfScalar

from cowork.common.paths import is_child_name
from cowork.factory import branch_worktrees, library
from cowork.factory.ask_broker import get_ask_broker, withdraw_for_session_event
from cowork.factory.contract import HOSTED_HARNESSES, TRAY_RECENT_PROMPTS, CodexConversationIdText, LaunchMode
from cowork.factory.event_stream import append_in_transaction
from cowork.factory.coordinator_successors import visible_coordinator
from cowork.factory.deleted_projects import stored_projects
from cowork.factory.events import STREAM_SOURCES, ReasonData, Resumed, ResumedData, SessionEnded
from cowork.factory.go_records import GoPickInvalid, valid_start_line
from cowork.factory.library_contracts import PageActor, PageActorKind
from cowork.factory.library_listing import listed
from cowork.factory.models import (
    FactoryClaudeHookState, FactoryEventRow, FactoryHostedExit, FactoryHostedTab, FactoryLaunchCancellation,
    FactorySessionRow, LibraryPageRow, PageVersionRow,
)
from cowork.factory.notifier import notifier_for
from cowork.factory.records import has_recorded_conversation_in_transaction, latest_conversation_empty_in_transaction
from cowork.factory.session_launches import (
    active_agent_launch_in_transaction, continued_predecessors, ended_by_user_in_transaction, last_launch_state_in_transaction,
    uncancelled_launch,
)
from cowork.factory.session_state import AgentHarness, SessionProjection, SessionState
from cowork.factory.tray_contracts import TrayPrompt
from cowork.factory.tray_message import prompt_digest
from cowork.factory.tray_reopen import closed_writer_followup, mark_reopens_transcript_missing_in_transaction, reopen_pending
from cowork.factory.tray_turns import stored_prompt_digest, typing_reads
from cowork.factory.work_item_contracts import FlowAgent
from cowork.factory.write_path import read_transaction, write_transaction


class ResumeError(ValueError):
    """A target or a version that the window's click can no longer continue."""


class ResumeNote(BaseModel):
    page_id: str
    version: int
    markdown: str
    written_at: AwareDatetime
    writer_kind: PageActorKind
    writer_name: str | None
    changed_since_stop: bool


class ResumeSignal(BaseModel):
    launch_seq: int
    turn_seq: int
    harness_session_id: str | None
    hook_ready: bool
    state: SessionState


class ResumeTypingSignal(ResumeSignal):
    """The guarded terminal writer's prompt history, read in the same snapshot as its launch signal."""

    asked_since_prompt: bool
    recent_prompts: list[TrayPrompt] = Field(max_length=TRAY_RECENT_PROMPTS)


class ResumeTarget(ResumeSignal):
    session_id: str
    project_id: str
    work_item_id: str | None
    name: str
    flow_agent: FlowAgent
    harness: AgentHarness
    stopped_at: AwareDatetime
    note: ResumeNote | None
    input: Literal["continue", "Continue from your resume card."]
    pid: int | None
    claude_config_dir: str | None = None
    launch_mode: LaunchMode | None
    conversation_empty: bool
    #: The Codex home of the tab's process, where desktop main finds a Codex tab's rollout file; None for any other
    #: harness, and when the tab row is on another launch.
    codex_home: str | None = None


class ResumePreview(BaseModel):
    revision: str
    agent: ResumeTarget
    coordinator: ResumeTarget | None


class ResumeEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: str
    markdown: str


class ResumeConfirm(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    revision: str = Field(pattern=r"^[0-9a-f]{64}$")
    replacement_ask_id: str | None = Field(default=None, min_length=1, max_length=255)
    coordinator_prompt: str | None = Field(default=None, min_length=1)
    # Only the review dialog shows the cards in this exact preview revision.
    reviewed: bool = False
    edits: list[ResumeEdit] = Field(default_factory=list, max_length=2)
    missing_transcript: bool = False


class ResumeReceipt(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    launch_seq: int = Field(gt=0)
    turn_seq: int = Field(gt=0)
    #: A native turn ID returned directly by the engine or Anton dispatch that submitted the confirmed input.
    native_turn_id: str | None = Field(default=None, min_length=1, max_length=255)


class MissingTranscript(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    launch_seq: int = Field(gt=0)
    #: A Claude Code session id or a Codex conversation id: the Codex pattern takes every UUID form, a Claude Code
    #: session id's included.
    harness_session_id: CodexConversationIdText


def _owned(*, session: Session, owner: str, session_id: str) -> FactorySessionRow:
    if not is_child_name(session_id):
        raise ResumeError("session_not_found")
    stored = session.get(FactorySessionRow, os.path.basename(session_id))
    if stored is None or stored.user_id != owner:
        raise ResumeError("session_not_found")
    return stored


def _session_events(*, row: SessionProjection, owner: str):
    return select(FactoryEventRow).where(
        FactoryEventRow.user_id == owner, FactoryEventRow.project_id == row.project_id,
        FactoryEventRow.session_id == row.session_id, FactoryEventRow.harness == row.harness,
    )


def _turns(*, row: SessionProjection, owner: str):
    return _session_events(row=row, owner=owner).where(
        FactoryEventRow.kind == "turn.started",
        col(FactoryEventRow.source).in_((STREAM_SOURCES.get(row.harness, "hook"), "agent_view") if row.harness == "claude_code"
                                        else (STREAM_SOURCES.get(row.harness, "hook"),)),
    )


def _native_turns(*, row: SessionProjection, owner: str):
    # A delayed hook may reach the journal after a relaunch. Bound replies to the actual launch and conversation.
    query = _session_events(row=row, owner=owner).where(
        FactoryEventRow.seq > row.launch_seq, FactoryEventRow.at >= row.launched_at,
        FactoryEventRow.kind == "turn.started", FactoryEventRow.source == STREAM_SOURCES.get(row.harness, "hook"),
        col(FactoryEventRow.data)["opened_by"].as_string().in_(("user", "resume", "start_line")),
    )
    if row.harness_session_id is not None:
        query = query.where(FactoryEventRow.harness_session_id == row.harness_session_id)
    return query


def _signal(*, session: Session, owner: str, row: SessionProjection, pending_receipt: bool = False) -> ResumeSignal:
    if row.launch_seq is None:
        raise ResumeError("not_resumable")
    turns = _native_turns(row=row, owner=owner)
    # Give the window the first acknowledgement owed to its click, even when a later turn has already arrived.
    if pending_receipt and row.resume_after_seq is not None:
        turns = turns.where(FactoryEventRow.seq > row.resume_after_seq).order_by(col(FactoryEventRow.seq))
    else:
        turns = turns.order_by(col(FactoryEventRow.seq).desc())
    turn = session.exec(turns.limit(1)).first()
    hook_state = session.get(FactoryClaudeHookState, row.session_id)
    exit_row = session.get(FactoryHostedExit, row.session_id)
    hook_ready = row.seen_hook and not row.awaiting_relaunch_start and not row.trust_step
    if (hook_state and (hook_state.launch_seq != row.launch_seq or hook_state.expected_restore_id or hook_state.conversation_ended)
            or exit_row and exit_row.launch_seq == row.launch_seq):
        hook_ready = False
    before = row.resume_after_seq if row.resume_after_seq and row.resume_after_seq > row.launch_seq else 0
    return ResumeSignal(launch_seq=row.launch_seq, turn_seq=turn.seq if turn else before, state=row.state,
                        harness_session_id=row.harness_session_id, hook_ready=hook_ready)


def resume_signal(*, db_uri: str, owner: str, session_id: str, typing: bool = False) -> ResumeTypingSignal | ResumeSignal:
    with read_transaction(db_uri=db_uri) as session:
        stored = _owned(session=session, owner=owner, session_id=session_id)
        row = SessionProjection.model_validate(stored.projection)
        signal = _signal(session=session, owner=owner, row=row, pending_receipt=True)
        if not typing:
            return signal
        latest = last_launch_state_in_transaction(session=session, session_id=session_id)
        if not latest or not latest[1] or row.harness not in HOSTED_HARNESSES:
            raise ResumeError("not_resumable")
        launch = latest[0]
        if ((launch.user_id, launch.project_id, launch.session_id, launch.harness, launch.seq)
                != (owner, row.project_id, row.session_id, row.harness, signal.launch_seq)
                or row.project_id != stored.project_id):
            raise ResumeError("not_resumable")
        reads = typing_reads(session=session, launch=launch)
        return ResumeTypingSignal(**signal.model_dump(), asked_since_prompt=reads.asked_since_prompt,
                                  recent_prompts=reads.recent_prompts)


def _resume_cards(*, owner: str, project_id: str, session_ids: Collection[str]) -> SelectOfScalar[LibraryPageRow]:
    return select(LibraryPageRow).where(
        col(LibraryPageRow.writer_session_id).in_(session_ids), LibraryPageRow.owner_user_id == owner,
        LibraryPageRow.project_id == project_id, LibraryPageRow.kind == "resume", listed(),
    )


def _last_stop(*, session: Session, owner: str, row: SessionProjection) -> FactoryEventRow | None:
    """The agent's newest stop that ended its work, not one that keeps its turn or sends its next prompt."""
    return session.exec(_session_events(row=row, owner=owner).where(
        FactoryEventRow.kind == "stopped",
        col(FactoryEventRow.data)["preserve_current_turn"].as_boolean().is_not(True),
        col(FactoryEventRow.data)["next_prompt"].as_boolean().is_not(True),
    ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()


def _predates_a_failed_wrap_up(
    *, session: Session, owner: str, row: SessionProjection, page_id: str, last_stop: FactoryEventRow | None,
) -> bool:
    """Whether an ended agent's last Stop asked for a card and got none, so its card is an older one.

    The completed wrap-up's own "stopped" distinguishes its failed note from an idle stop. An end changes the row's
    line, but cannot resurrect the older card. A later turn must actually write a new card."""
    if not (row.state == "done" and last_stop is not None and last_stop.source == "sidecar"
            and last_stop.data.get("how") == "wrap_up" and not last_stop.data.get("wrote_note")
            and last_stop.source_event_id == f"stopped:{last_stop.data.get('attempt_id')}"):
        return False
    newer_card = _session_events(row=row, owner=owner).where(
        FactoryEventRow.kind == "resume_card.written", FactoryEventRow.seq > last_stop.seq,
        col(FactoryEventRow.data)["page_id"].as_string() == page_id,
    )
    return session.exec(newer_card.limit(1)).first() is None


def shown_resume_cards(
    *, session: Session, owner: str, project_id: str, rows: Sequence[SessionProjection],
) -> dict[str, str]:
    """The resume card of each of the project's agents in ``rows`` that has one the window shows, by session ID. The
    card of an agent whose last Stop wrote none is an older one, which the window hides (``_note``)."""
    shown = {row.session_id: row for row in rows if row.line_code != "stopped_no_note"}
    if not shown:
        return {}
    cards = {}
    for card in session.exec(_resume_cards(owner=owner, project_id=project_id, session_ids=shown)):
        assert card.writer_session_id is not None
        row = shown[card.writer_session_id]
        # Only an ended agent can have the older card of a wrap-up that failed, so no other one needs its last stop.
        if row.state == "done" and _predates_a_failed_wrap_up(
            session=session, owner=owner, row=row, page_id=card.page_id,
            last_stop=_last_stop(session=session, owner=owner, row=row),
        ):
            continue
        cards[row.session_id] = card.page_id
    return cards


def _note(*, session: Session, owner: str, row: SessionProjection) -> tuple[ResumeNote | None, bool]:
    if row.line_code == "stopped_no_note":
        return None, False
    page = session.exec(_resume_cards(owner=owner, project_id=row.project_id, session_ids=[row.session_id])).first()
    if page is None:
        return None, False
    # Check on every preview and confirmation. The watcher can lag behind a file edit.
    snapshot = library._keep_outside_edit_before_save(session=session, page=page, at=datetime.now(UTC))
    version = session.get(PageVersionRow, (page.page_id, page.head_version))
    assert version is not None
    actor = PageActor.model_validate(version.actor)
    last_stop = _last_stop(session=session, owner=owner, row=row)
    if _predates_a_failed_wrap_up(session=session, owner=owner, row=row, page_id=page.page_id, last_stop=last_stop):
        return None, False
    written = session.exec(_session_events(row=row, owner=owner).where(
        FactoryEventRow.kind == "resume_card.written", col(FactoryEventRow.data)["page_id"].as_string() == page.page_id,
        col(FactoryEventRow.data)["version"].as_integer() == version.version,
    ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()
    turns = _turns(row=row, owner=owner)
    written_at = version.created_at
    ordered = True
    if actor.kind == "external":
        # The watcher may first see an edit on this preview, after a turn and Stop that followed the edit.
        # Use the file clock only when the same stable body still matches the captured version. A newer
        # timestamp on identical bytes cannot prove those bytes were written again after a turn.
        ordered = (isinstance(snapshot.body, bytes) and snapshot.modified_ns is not None
                   and 0 <= snapshot.modified_ns <= int(version.created_at.timestamp() * 1_000_000_000)
                   and hashlib.sha256(snapshot.body).hexdigest() == version.sha256)
        if ordered:
            written_at = datetime.fromtimestamp(snapshot.modified_ns / 1_000_000_000, UTC)
    later = turns.where(FactoryEventRow.seq > written.seq if written else FactoryEventRow.received_at >= written_at)
    fresh = ordered and not row.records_deleted and session.exec(later.limit(1)).first() is None
    changed = ordered and written_at > (row.interrupted_step_at or row.state_since)
    if last_stop is not None and row.state == "stopped":
        changed = written.seq > last_stop.seq if written else ordered and written_at > last_stop.received_at
    return ResumeNote(page_id=page.page_id, version=version.version, markdown=library._markdown(
        body=library._head_body(session=session, page=page)), written_at=written_at, writer_kind=actor.kind,
        writer_name=row.name if actor.kind == "session" else None, changed_since_stop=changed), fresh


def _target(*, session: Session, owner: str, row: SessionProjection, allow_ended: bool) -> ResumeTarget:
    if (row.state == "starting" and row.interrupted_step_at is not None) or row.awaits_continue:
        # The user can review the interrupted work before the first hook makes the new process ready for input,
        # and after it, until the user's next turn. Its process runs, so Resume types and relaunches nothing.
        row = row.model_copy(update={"state": "interrupted"})
    if row.state not in {"stopped", "interrupted"} and not (allow_ended and row.state == "done"):
        raise ResumeError("not_resumable")
    launch = session.get(FactoryEventRow, row.launch_seq) if row.launch_seq is not None else None
    if (launch is None or launch.kind != "session.launching" or launch.source != "launcher"
            or (launch.user_id, launch.project_id, launch.session_id, launch.harness)
            != (owner, row.project_id, row.session_id, row.harness)
            or session.get(FactoryLaunchCancellation, row.session_id) is not None):
        raise ResumeError("not_resumable")
    if row.trust_step or row.engine_thread_deleted or row.blocking_asks:
        raise ResumeError("not_resumable")
    if row.state == "done" and continued_predecessors(session=session, candidates=[(owner, row.project_id, row.session_id)]):
        raise ResumeError("not_resumable")
    if row.state != "done" and branch_worktrees.approved_writer(
        session=session, session_id=row.session_id, flow_agent=row.flow_agent,
    ) and not branch_worktrees.has_branch_authority(session=session, session_id=row.session_id):
        raise ResumeError("branch_not_held")
    signal = _signal(session=session, owner=owner, row=row)
    note, fresh = _note(session=session, owner=owner, row=row)
    tab = session.get(FactoryHostedTab, row.session_id)
    exit_row = session.get(FactoryHostedExit, row.session_id)
    same_tab = tab is not None and (tab.user_id, tab.project_id, tab.launch_seq) == (owner, row.project_id, row.launch_seq)
    exited = exit_row is not None and exit_row.launch_seq == row.launch_seq
    mode = tab.launch_mode if same_tab and row.harness == "claude_code" else row.pick.launch_mode
    empty = not has_recorded_conversation_in_transaction(
        session=session, session_id=row.session_id, conversation=row.harness_session_id,
    ) if row.harness in HOSTED_HARNESSES else latest_conversation_empty_in_transaction(session=session, session_id=row.session_id)
    return ResumeTarget(**signal.model_dump(), session_id=row.session_id, project_id=row.project_id,
                        work_item_id=row.work_item_id, name=row.name, flow_agent=row.flow_agent, harness=row.harness,
                        stopped_at=row.interrupted_step_at or row.state_since, note=note,
                        input="Continue from your resume card." if row.state == "stopped" and fresh else "continue",
                        pid=tab.pid if same_tab and not exited and tab.closed_at is None else None,
                        claude_config_dir=tab.claude_config_dir if same_tab and row.harness == "claude_code" else None,
                        launch_mode=None if row.harness == "codex_tab" else mode,
                        conversation_empty=empty,
                        codex_home=tab.codex_home if same_tab and row.harness == "codex_tab" else None)


def _coordinator(*, session: Session, owner: str, row: SessionProjection) -> SessionProjection | None:
    if row.flow_agent == "coordinator" or stored_projects(session=session).deleted(row.project_id):
        return None
    current = active_agent_launch_in_transaction(session=session, user_id=owner, project_id=row.project_id,
                                                flow_agent="coordinator")
    if current is None or session.get(FactoryLaunchCancellation, current.session_id) is not None:
        # No open coordinator. Read the latest launch, including the account and project, so a replacement
        # supersedes every earlier coordinator even when it too has ended.
        current = session.exec(select(FactoryEventRow).where(
            FactoryEventRow.user_id == owner, FactoryEventRow.project_id == row.project_id,
            FactoryEventRow.kind == "session.launching", FactoryEventRow.source == "launcher",
            col(FactoryEventRow.data)["flow_agent"].as_string() == "coordinator", uncancelled_launch(),
            visible_coordinator(col(FactoryEventRow.session_id)),
        ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()
    if current is None or current.session_id is None:
        return None
    coordinator = SessionProjection.model_validate(_owned(session=session, owner=owner, session_id=current.session_id).projection)
    # While its process still ends, the coordinator can't resume yet.
    return coordinator if coordinator.shown_state in {"stopped", "done"} else None


def resume_preview_in_transaction(*, session: Session, owner: str, session_id: str,
                                  missing_transcript: bool = False, reopen: bool = False) -> ResumePreview:
    """The resume preview of the owner's agent ``session_id``. An Ended Claude Code agent answers with
    ``missing_transcript`` once its row says the transcript is gone. An Ended hosted agent answers with ``reopen``
    while a tray send waits on a go to reopen it (``tray_reopen.reopen_pending``), so desktop main can check its
    conversation file (Claude Code transcript or Codex rollout) before the reopen. That preview names no
    coordinator, which the reopen never resumes."""
    row = SessionProjection.model_validate(_owned(session=session, owner=owner, session_id=session_id).projection)
    ended = (
        (row.harness == "claude_code" and missing_transcript and row.line_code == "transcript_missing")
        or (row.harness in HOSTED_HARNESSES and reopen
            and reopen_pending(session=session, owner=owner, session_id=session_id))
    )
    agent = _target(session=session, owner=owner, row=row, allow_ended=ended)
    companion = None if reopen else _coordinator(session=session, owner=owner, row=row)
    coordinator = (_target(session=session, owner=owner, row=companion, allow_ended=True)
                   if companion is not None else None)
    preview = ResumePreview(agent=agent, coordinator=coordinator, revision="")
    # A stopped coordinator's process ends on its own, also while the user reviews its note, so whether it runs is no
    # part of what the user reviewed.
    unreviewed = {"agent": {"pid", "hook_ready"}} if agent.flow_agent == "coordinator" else None
    revision = hashlib.sha256(preview.model_dump_json(exclude=unreviewed).encode()).hexdigest()
    return preview.model_copy(update={"revision": revision})


def preview_resume(
    *, db_uri: str, owner: str, session_id: str, missing_transcript: bool = False, reopen: bool = False,
) -> ResumePreview:
    with write_transaction(db_uri=db_uri) as session:
        return resume_preview_in_transaction(session=session, owner=owner, session_id=session_id,
                                             missing_transcript=missing_transcript, reopen=reopen)


def mark_missing_transcript_in_transaction(*, session: Session, owner: str, session_id: str,
                                           evidence: MissingTranscript) -> list[str]:
    """Close the exact nonempty Claude conversation whose transcript the desktop verified as missing. An Ended Claude
    Code or Codex tab agent whose tray send waits on a go to reopen it (``tray_reopen.reopen_pending``) takes the
    same report for its conversation file (Claude Code transcript or Codex rollout) at a Reopen: its row stays Ended
    and says the transcript is gone, and Reopen turns off for each send then waiting on its reopen
    (``tray_reopen.mark_reopens_transcript_missing_in_transaction``), also when the row already says so."""
    row = SessionProjection.model_validate(_owned(session=session, owner=owner, session_id=session_id).projection)
    latest = last_launch_state_in_transaction(session=session, session_id=session_id)
    tab = session.get(FactoryHostedTab, session_id)
    closed_followup = (row.state == "stopped" and row.harness == "claude_code" and latest is not None
                       and closed_writer_followup(session=session, launch=latest[0], projection=row))
    reopening = (latest is not None and (row.state == "done" and not latest[1] or closed_followup)
                 and reopen_pending(session=session, owner=owner, session_id=session_id))
    checked = row.harness == "claude_code" or (row.harness == "codex_tab" and reopening)
    if (latest is None or tab is None or not checked
            or (row.launch_seq, row.harness_session_id) != (evidence.launch_seq, evidence.harness_session_id)
            or (tab.user_id, tab.project_id, tab.launch_seq, tab.harness_session_id)
            != (owner, row.project_id, evidence.launch_seq, evidence.harness_session_id)
            or latest[0].seq != evidence.launch_seq
            or session.get(FactoryLaunchCancellation, session_id) is not None
            or (ended_by_user_in_transaction(session=session, launch=latest[0]) and not reopening)):
        raise ResumeError("resume_changed")
    at = datetime.now(UTC)
    if reopening:
        mark_reopens_transcript_missing_in_transaction(session=session, owner=owner, session_id=session_id, at=at)
    if row.state == "done" and row.line_code == "transcript_missing":
        return []
    exit_row = session.get(FactoryHostedExit, session_id)
    if ((not reopening and row.state != "stopped" and (not latest[1] or row.state in {"failed", "done"}
            or (exit_row and exit_row.launch_seq == evidence.launch_seq and not exit_row.quitting)))
            or not has_recorded_conversation_in_transaction(
                session=session, session_id=session_id, conversation=evidence.harness_session_id,
            )):
        raise ResumeError("resume_changed")
    if closed_followup and reopening:
        # The still-stopped writer keeps its process or quit receipt. Only its pending sends change.
        return []
    end = SessionEnded(user_id=owner, project_id=row.project_id, session_id=session_id, work_item_id=row.work_item_id,
                       harness=row.harness, harness_session_id=evidence.harness_session_id, source="launcher", at=at,
                       source_event_id=f"transcript_missing:{evidence.launch_seq}", data=ReasonData(reason="transcript_missing"))
    append_in_transaction(session=session, event=end)
    if not reopening:
        tab.pid, tab.closed_at = None, at
    return withdraw_for_session_event(session=session, event=end)


def mark_missing_transcript(*, db_uri: str, owner: str, session_id: str, evidence: MissingTranscript) -> None:
    with write_transaction(db_uri=db_uri) as session:
        released = mark_missing_transcript_in_transaction(session=session, owner=owner, session_id=session_id, evidence=evidence)
    if released:
        get_ask_broker(db_uri=db_uri).release_closed(ask_ids=released)
    notifier_for(db_uri=db_uri).publish()


def mark_resume_confirmed_in_transaction(*, session: Session, owner: str, session_id: str,
                                         turn_seq: int, expected_input: str) -> None:
    stored = _owned(session=session, owner=owner, session_id=session_id)
    digest = prompt_digest(text=expected_input)
    if (stored.projection.get("resume_after_seq") == turn_seq and stored.projection.get("resume_input_digest") == digest
            and stored.projection.get("resume_confirmed_at")):
        return
    stored.projection = {**stored.projection, "resume_after_seq": turn_seq, "resume_input_digest": digest,
                         "resume_confirmed_at": datetime.now(UTC).isoformat()}


def continuation_line_digest(*, target: ResumeTarget, start_line: str) -> str:
    try:
        valid_start_line(start_line=start_line)
    except GoPickInvalid as exc:
        raise ResumeError("invalid_start_line") from exc
    return hashlib.sha256(target.model_dump_json().encode() + b"\0" + library._body_bytes(markdown=start_line)).hexdigest()


def confirm_resume(*, db_uri: str, owner: str, session_id: str, request: ResumeConfirm) -> ResumePreview:
    edited = []
    start_lines: dict[str, str] = {}
    with write_transaction(db_uri=db_uri) as session:
        scope = dict(session=session, owner=owner, session_id=session_id,
                     missing_transcript=request.missing_transcript)
        before = resume_preview_in_transaction(**scope)
        if before.revision != request.revision:
            raise ResumeError("resume_changed")
        if request.coordinator_prompt is not None:
            from cowork.factory.coordinator_lifecycle import current_launch, read_card

            agent = before.agent
            if (request.edits or request.missing_transcript or request.replacement_ask_id or before.coordinator
                    or agent.flow_agent != "coordinator" or agent.harness not in HOSTED_HARNESSES
                    or agent.state != "stopped" or not request.coordinator_prompt.strip()):
                raise ResumeError("resume_changed")
            current = current_launch(session=session, owner=owner, project_id=agent.project_id)
            card = read_card(session=session, owner=owner, project_id=agent.project_id, session_id=session_id)
            if current is None or current.session_id != session_id or card is None or card.kind != "coordinator_restart":
                raise ResumeError("resume_changed")
        if request.replacement_ask_id:
            from cowork.factory.coordinator_lifecycle import reviewing_replacement

            if (request.missing_transcript or before.agent.flow_agent != "coordinator"
                    or before.agent.state != "stopped" or before.agent.note is None
                    or not reviewing_replacement(session=session, owner=owner, project_id=before.agent.project_id,
                                                 session_id=session_id, ask_id=request.replacement_ask_id)):
                raise ResumeError("resume_changed")
        targets = {t.session_id: t for t in (before.agent, before.coordinator) if t is not None}
        for edit in request.edits:
            target = targets.get(edit.session_id)
            if target is None:
                raise ResumeError("resume_changed")
            if target.note is None:
                replacing = (request.missing_transcript and target.session_id == session_id and target.harness == "claude_code"
                             or target.state == "done" and target.flow_agent == "coordinator")
                if not replacing or target.session_id in start_lines:
                    raise ResumeError("resume_changed")
                start_lines[target.session_id] = continuation_line_digest(target=target, start_line=edit.markdown)
                continue
            if target.note.page_id in edited:
                raise ResumeError("resume_changed")
            page = library.owned_page(session=session, owner_user_id=owner, page_id=target.note.page_id)
            body = library._body_bytes(markdown=edit.markdown)
            library._refuse_a_file_the_save_cannot_write(session=session, page=page, size=len(body))
            saved = library._save_as_user(session=session, owner_user_id=owner, page=page, body=body,
                                          base_version=target.note.version, save_id=str(uuid4()))
            if saved.concurrent_with is not None:
                raise ResumeError("resume_changed")
            edited.append(page.page_id)
        confirmed = []
        for target in (before.agent, before.coordinator):
            # A Resume that tells the agent to continue from the card the window showed is the person's word on the
            # card's text. One that sends "continue" leaves the card as it is, since the agent's conversation went
            # on past it, and so does a card the person edited above. A coordinator's restart with the person's own
            # prompt sends that prompt rather than the card's line, and the panel never draws the card's text, so
            # it leaves the card as it is too.
            if (target is None or target.note is None or target.note.page_id in edited or target.input == "continue"
                    or not request.reviewed or request.coordinator_prompt is not None):
                continue
            page = library.owned_page(session=session, owner_user_id=owner, page_id=target.note.page_id)
            if library.confirm_shown_text_in_transaction(
                session=session, page=page, shown_version=target.note.version, save_id=str(uuid4()),
                summary=library.RESUMED_FROM_SHOWN_SUMMARY,
            ) is not None:
                confirmed.append(page.page_id)
        after = resume_preview_in_transaction(**scope) if edited or confirmed else before
        for target in (after.agent, after.coordinator):
            if target is None:
                continue
            if target.note is None:
                stored = _owned(session=session, owner=owner, session_id=target.session_id)
                stored.projection = {**stored.projection, "continuation_line_digest": start_lines.get(target.session_id)}
            if target.state != "done" and not request.replacement_ask_id:
                mark_resume_confirmed_in_transaction(session=session, owner=owner, session_id=target.session_id,
                                                     turn_seq=target.turn_seq, expected_input=request.coordinator_prompt or target.input)
    for page_id in (*edited, *confirmed):
        library.publish_pending_page(db_uri=db_uri, page_id=page_id)
    if edited or confirmed:
        notifier_for(db_uri=db_uri).publish_state_change()
    return after


def record_resume_receipt(*, db_uri: str, owner: str, session_id: str, receipt: ResumeReceipt) -> None:
    with write_transaction(db_uri=db_uri) as session:
        stored = _owned(session=session, owner=owner, session_id=session_id)
        row = SessionProjection.model_validate(stored.projection)
        key = f"resumed:{receipt.launch_seq}:{receipt.turn_seq}"
        if session.exec(_session_events(row=row, owner=owner).where(
            FactoryEventRow.source == "window", FactoryEventRow.source_event_id == key, FactoryEventRow.kind == "resumed",
        )).first() is not None:
            return
        if row.launch_seq != receipt.launch_seq or row.resume_after_seq is None or row.resume_input_digest is None:
            raise ResumeError("resume_turn_changed")
        # An unrelated manual turn consumes the first position. A later identical prompt cannot claim that click.
        turn = session.exec(_native_turns(row=row, owner=owner).where(
            FactoryEventRow.seq > row.resume_after_seq,
        ).order_by(col(FactoryEventRow.seq)).limit(1)).first()
        if turn is None or turn.seq != receipt.turn_seq or row.resume_confirmed_at is None or turn.at < row.resume_confirmed_at:
            raise ResumeError("resume_turn_changed")
        if hook_started := turn.data.get("hook_started_at"):
            if datetime.fromisoformat(hook_started) < row.resume_confirmed_at:
                raise ResumeError("resume_turn_changed")
        observed = stored_prompt_digest(data=turn.data)
        native_id = turn.data.get("engine_turn_id") if row.harness in STREAM_SOURCES else None
        if receipt.native_turn_id is not None and receipt.native_turn_id != native_id:
            raise ResumeError("resume_turn_changed")
        # A hosted prompt or a Code turn with saved native input supplies the submitted text. Anton binds the
        # run ID of its response.created instead. An uncorrelated turn can never acknowledge a dispatch.
        if observed is not None and observed != row.resume_input_digest:
            raise ResumeError("resume_turn_changed")
        if observed is None and receipt.native_turn_id is None:
            raise ResumeError("resume_turn_changed")
        append_in_transaction(session=session, event=Resumed(
            user_id=owner, project_id=row.project_id, session_id=session_id, harness=row.harness, at=turn.at,
            work_item_id=row.work_item_id, harness_session_id=turn.harness_session_id, source_event_id=key,
            data=ResumedData(launch_seq=receipt.launch_seq, turn_seq=turn.seq, turn_index=turn.data["turn_index"]),
        ))
        stored.projection = {**stored.projection, "resume_after_seq": None, "resume_input_digest": None, "resume_confirmed_at": None}
    notifier_for(db_uri=db_uri).publish()
