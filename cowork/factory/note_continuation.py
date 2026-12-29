"""Open a new hosted agent from the note the user reviewed on Resume."""

import hashlib
from typing import Annotated, Literal
from uuid import NAMESPACE_URL, uuid5

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from sqlmodel import Session, col, select

from cowork.api.v1.permissions import WindowProof, require
from cowork.factory.ask_broker import reopen_launch_ask, withdraw_in_transaction
from cowork.factory.ask_records import Proposal
from cowork.factory.branch_worktrees import authority, branch_leases
from cowork.factory.coordinator_lifecycle import ReplaceNoteRefused, refuse_replacement
from cowork.factory.coordinator_successors import AbandonedReplacement, replacement_reservation
from cowork.factory.contract import HOSTED_HARNESSES, SESSION_RESUME_CONTINUATION_PATH, SessionIdText
from cowork.factory.events import SessionLaunchingData
from cowork.factory.go_records import (
    GoNotRecorded, GoPick, claude_command_line, codex_asks_first, record_go_in_transaction,
)
from cowork.factory.handoffs import current_flow_session
from cowork.factory.launch_routes import LaunchRoute, factory_route
from cowork.factory.library import LibraryError
from cowork.factory.models import AskRow, FactoryEventRow, FactoryHostedTab, FactorySessionRow
from cowork.factory.notifier import notifier_for
from cowork.factory.session_resume import (
    MissingTranscript, ResumeError, ResumeTarget, continuation_line_digest, mark_missing_transcript_in_transaction,
    resume_preview_in_transaction,
)
from cowork.factory.session_state import SessionProjection
from cowork.factory.start_box import _open_proposal
from cowork.factory.start_routes import start_owner
from cowork.factory.token_routes import RegistrationStore
from cowork.factory.work_item_contracts import WRITERS, FlowAgent, WorkKind
from cowork.factory.work_items import WorkItemNotFound, get_work_item_in_transaction
from cowork.factory.write_path import write_transaction, writer_lock


class ContinuationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    revision: str = Field(pattern=r"^[0-9a-f]{64}$")
    target_session_id: SessionIdText
    missing_transcript: bool = False
    replacement_ask_id: str | None = Field(default=None, min_length=1, max_length=255)
    #: With ``replacement_ask_id``: the version of the old coordinator's resume page to start its successor
    #: from (``coordinator_lifecycle.bound_note``), and never a start line, which that version supplies.
    note_page_id: str | None = Field(default=None, min_length=1, max_length=255)
    note_version: int | None = Field(default=None, ge=1)
    start_line: str | None = None


class ContinuationOpening(BaseModel):
    ask_id: str
    opened_seq: int
    work_item_id: str | None
    work_kind: WorkKind | None
    flow_agent: FlowAgent
    harness: Literal["claude_code", "codex_tab"]
    expected_holder: str | None
    part_label: str | None
    trust_session_id: SessionIdText | None = Field(default=None, exclude_if=lambda value: value is None)


#: The answer to a start from a Replace's note while that Replace's own launch still holds the reservation.
REPLACEMENT_PENDING = "replacement_pending"


def _changed() -> HTTPException:
    return HTTPException(status_code=409, detail="resume_changed")


def _reviewed_target(*, session: Session, owner: str, subject: str, body: ContinuationRequest) -> tuple[ResumeTarget, str]:
    preview = resume_preview_in_transaction(
        session=session, owner=owner, session_id=subject, missing_transcript=body.missing_transcript,
    )
    target = preview.agent if subject == body.target_session_id else preview.coordinator
    if preview.revision != body.revision or target is None or target.session_id != body.target_session_id:
        raise ResumeError("resume_changed")
    if body.replacement_ask_id is not None:
        from cowork.factory.coordinator_lifecycle import CoordinatorChanged, bound_note

        if (body.missing_transcript or subject != target.session_id or target.flow_agent != "coordinator"
                or target.harness not in HOSTED_HARNESSES or target.state != "stopped" or target.note is None
                or body.start_line is not None or body.note_page_id is None or body.note_version is None):
            raise ResumeError("resume_changed")
        try:
            note = bound_note(session=session, owner=owner, project_id=target.project_id, session_id=subject,
                              ask_id=body.replacement_ask_id, page_id=body.note_page_id, version=body.note_version)
        except CoordinatorChanged:
            raise ResumeError("resume_changed") from None
        return target, note.markdown
    if body.note_page_id is not None or body.note_version is not None:
        raise ResumeError("resume_changed")
    missing = body.missing_transcript and target.session_id == subject and target.harness == "claude_code"
    if (target.harness not in HOSTED_HARNESSES
            or (missing and (target.conversation_empty or not target.harness_session_id))
            or not (missing or target.flow_agent == "coordinator" and target.state == "done")):
        raise ResumeError("resume_changed")
    if target.work_item_id is not None:
        item = get_work_item_in_transaction(session=session, owner_user_id=owner, work_item_id=target.work_item_id)
        current = current_flow_session(session=session, item=item, same_part_as=target.session_id)
        if item.project_id != target.project_id or current != target.session_id:
            raise ResumeError("resume_changed")
    if target.note is not None and body.start_line is None:
        return target, target.note.markdown
    if target.note is None and body.start_line is not None:
        digest = continuation_line_digest(target=target, start_line=body.start_line)
        if session.get(FactorySessionRow, target.session_id).projection.get("continuation_line_digest") == digest:
            return target, body.start_line
    raise ResumeError("resume_changed")


def _open(*, session: Session, db_uri: str, owner: str, session_id: str, body: ContinuationRequest) -> ContinuationOpening:
    target, line = _reviewed_target(session=session, owner=owner, subject=session_id, body=body)
    if target.harness == "claude_code" and claude_command_line(start_line=line):
        if body.replacement_ask_id:
            raise ReplaceNoteRefused("note_invalid")
        raise HTTPException(status_code=422, detail="invalid_start_line")
    binding = {**body.model_dump(exclude_none=True), "subject": session_id}
    if body.replacement_ask_id:
        reservation = replacement_reservation(session=session, owner=owner, project_id=target.project_id)
        if reservation is not None:
            claim = reservation.ask
            if reservation.trust_session_id is not None and claim.note_continuation == binding:
                # The user returned to the review while this exact click's trust dialog was open.
                return ContinuationOpening(
                    ask_id=claim.ask_id, opened_seq=claim.opened_seq, work_item_id=None, work_kind=None,
                    flow_agent="coordinator", harness="codex_tab", expected_holder=None, part_label=None,
                    trust_session_id=reservation.trust_session_id,
                )
            if claim.note_continuation == binding:
                # This Replace's own launch holds the reservation, as after a reply that never came back. It
                # registers or fails within the reservation's time, so the caller waits rather than starting again.
                raise HTTPException(status_code=409, detail=REPLACEMENT_PENDING)
            raise _changed()
    previous = session.exec(select(AskRow).where(
        AskRow.launch_session_id == target.session_id, AskRow.user_id == owner, AskRow.project_id == target.project_id,
    )).first()
    if previous is None or previous.go_pick is None:
        raise _changed()
    folder = session.get(FactoryHostedTab, target.session_id)
    if folder is None or (folder.user_id, folder.project_id, folder.launch_seq) != (owner, target.project_id, target.launch_seq):
        raise _changed()
    current = SessionProjection.model_validate(session.get(FactorySessionRow, target.session_id).projection)
    if previous.go_pick.get("flow_agent") != target.flow_agent or previous.go_pick.get("harness") != target.harness:
        raise _changed()
    # A Codex go starts with Ask in the Inbox, whatever the go it copies recorded.
    pick = codex_asks_first(pick=GoPick.model_validate({**previous.go_pick, **current.pick.model_dump()}))
    item = None
    expected_holder = None
    if target.work_item_id:
        item = get_work_item_in_transaction(session=session, owner_user_id=owner, work_item_id=target.work_item_id)
        if item.project_id != target.project_id or item.state != "in_progress":
            raise _changed()
        if pick.flow_agent in WRITERS:
            holder = authority(session=session, db_uri=db_uri, owner=owner, session_id=target.session_id)
            if holder.holder_busy or holder.holder_session_id is not None:
                raise HTTPException(status_code=409, detail="worktree_not_available")
            expected_holder = (target.session_id if holder.authorized and branch_leases(
                session=session, session_id=target.session_id,
            ) else None)
    part = (previous.proposal or {}).get("part_label")
    proposal = Proposal(
        flow_agent=pick.flow_agent, harness=pick.harness, launch_mode=pick.launch_mode, model=pick.model,
        effort=pick.effort, ultracode=pick.ultracode, work_item_id=target.work_item_id,
        work_kind=item.work_kind if item else None, repositories=item.repositories if item else [],
        branch=item.branch if item else None, working_folder=folder.cwd, part_label=part, start_line=line,
        replaces=target.session_id if body.replacement_ask_id else None,
    )
    # Both entry points and a lost response recover the same opening for this predecessor.
    opening_key = f"factory/resume-note/{owner}/{target.session_id}/{body.revision}"
    if body.replacement_ask_id:
        opening_key += "/replacement/" + body.replacement_ask_id
    if body.start_line is not None:
        opening_key += "/" + hashlib.sha256(body.start_line.encode()).hexdigest()
    ask_id = str(uuid5(NAMESPACE_URL, opening_key))
    # A failed spawn reopens its ask. If the previous attempt ended the predecessor,
    # or the user reviewed another note, only the new opening can be consumed.
    obsolete = session.exec(select(AskRow).where(
        AskRow.user_id == owner, AskRow.project_id == target.project_id, AskRow.ask_id != ask_id,
        col(AskRow.note_continuation)["target_session_id"].as_string() == target.session_id,
        col(AskRow.state).in_(("open", "answered")), col(AskRow.go_used_at).is_(None),
    )).all()
    for prior in obsolete:
        withdraw_in_transaction(session=session, row=prior, reason="resume_changed")
        prior.launch_failure_reason = "resume_changed"
    row = session.get(AskRow, ask_id)
    if row is not None:
        if row.note_continuation != binding or row.launch_session_id is not None or row.go_used_at is not None:
            raise _changed()
        if row.state == "answered" and row.go_start_line != line:
            raise _changed()
        if row.state == "withdrawn" and row.launch_failure_reason == "resume_changed":
            reopen_launch_ask(session=session, row=row, reason=None, proposal=proposal)
        if row.state not in {"open", "answered"}:
            raise _changed()
    else:
        row = _open_proposal(session=session, ask_id=ask_id, owner=owner, project_id=target.project_id, proposal=proposal)
        row.note_continuation = binding
        row.update_page_id = previous.update_page_id
        session.add(row)
    if row.state == "open":
        try:
            record_go_in_transaction(db=session, ask_id=row.ask_id, pick=pick, start_line=line, go_by="click",
                                     memory_level=previous.memory_level)
        except GoNotRecorded as exc:
            if body.replacement_ask_id:
                raise ReplaceNoteRefused("note_invalid") from exc
            raise HTTPException(status_code=422, detail="invalid_start_line") from exc
    return ContinuationOpening(ask_id=row.ask_id, opened_seq=row.opened_seq, work_item_id=target.work_item_id, work_kind=proposal.work_kind,
                               flow_agent=pick.flow_agent, harness=pick.harness, expected_holder=expected_holder, part_label=part)


def consume_continuation(*, session: Session, row: AskRow, pick: GoPick) -> tuple[str, SessionLaunchingData, list[str]]:
    """Recheck the exact reviewed version at go consumption, after desktop preflight."""
    binding = dict(row.note_continuation)
    subject = binding.pop("subject")
    body = ContinuationRequest.model_validate(binding)
    target, line = _reviewed_target(session=session, owner=row.user_id, subject=subject, body=body)
    if ((target.project_id, target.work_item_id, target.flow_agent, target.harness)
            != (row.project_id, row.work_item_id, pick.flow_agent, pick.harness)
            or row.go_start_line != line or row.handoff is not None or row.go_by != "click"):
        raise ResumeError("resume_changed")
    predecessor = session.get(FactoryEventRow, target.launch_seq)
    if predecessor is None or (predecessor.session_id, predecessor.kind, predecessor.source) != (
        target.session_id, "session.launching", "launcher",
    ):
        raise ResumeError("resume_changed")
    released = []
    if body.missing_transcript and subject == target.session_id:
        released = mark_missing_transcript_in_transaction(
            session=session, owner=row.user_id, session_id=target.session_id,
            evidence=MissingTranscript(launch_seq=target.launch_seq, harness_session_id=target.harness_session_id),
        )
    return target.session_id, SessionLaunchingData.model_validate(predecessor.data), released


router = APIRouter(route_class=LaunchRoute, dependencies=[Depends(require(WindowProof))])


@router.post(factory_route(SESSION_RESUME_CONTINUATION_PATH))
def start_from_note(*, session_id: SessionIdText, db_uri: RegistrationStore, owner: Annotated[str, Depends(start_owner)],
                    body: ContinuationRequest) -> ContinuationOpening:
    def open_reviewed() -> ContinuationOpening:
        with write_transaction(db_uri=db_uri) as session:
            return _open(session=session, db_uri=db_uri, owner=owner, session_id=session_id, body=body)

    try:
        with writer_lock(db_uri=db_uri):
            try:
                result = open_reviewed()
            except AbandonedReplacement as abandoned:
                # Keep a concurrent registration or trust relaunch from changing the
                # reservation between the rolled-back check and its cancellation.
                from cowork.factory.launches import fail_launch

                fail_launch(db_uri=db_uri, session_id=abandoned.session_id, ask_id=abandoned.ask_id,
                            reason="spawn_failed", abandoned_replacement=True)
                result = open_reviewed()
    except ReplaceNoteRefused as refused:
        with write_transaction(db_uri=db_uri) as session:
            refuse_replacement(session=session, ask_id=body.replacement_ask_id, reason=refused.reason)
        notifier_for(db_uri=db_uri).publish_state_change()
        raise HTTPException(status_code=409, detail=refused.reason) from None
    except (AbandonedReplacement, WorkItemNotFound):
        raise _changed() from None
    except ResumeError as exc:
        raise HTTPException(status_code=404 if str(exc) == "session_not_found" else 409, detail=str(exc)) from None
    except LibraryError as exc:
        raise HTTPException(status_code=409, detail=exc.code) from None
    notifier_for(db_uri=db_uri).publish()
    return result
