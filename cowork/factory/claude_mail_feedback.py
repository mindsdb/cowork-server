"""Durably admit Claude's mail feedback before replying to the hook that lets it write its native origin."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import PurePath
from typing import TYPE_CHECKING

from pydantic import ValidationError
from sqlmodel import Session, col, select

from cowork.capability_tokens import CapabilityRecord, SessionScope
from cowork.factory.claude_transcript import transcript_conversation
from cowork.factory.contract import CODEX_HOME_MAX_CHARS, SESSION_ID_PATTERN
from cowork.factory.events import SessionLaunchingData
from cowork.factory.hook_inputs import UserPromptSubmit
from cowork.factory.models import FactoryEventRow, FactoryHostedExit, FactoryHostedTab, FactoryPromptSubmission
from cowork.factory.session_launches import active_launch_in_transaction
from cowork.factory.write_path import read_transaction, write_transaction

if TYPE_CHECKING:
    from cowork.factory.hooks import ReceivedHook

_KIND = "mail_feedback"
_SETTLED = "settled_mail_feedback"
# No shell environment, working directory, capability or tool data is needed to replay this submit.
_FIELDS = {"hook_event_name", "session_id", "prompt_id", "transcript_path", "prompt", "started_at"}


def _receipt_id(payload: UserPromptSubmit) -> str | None:
    if (not re.fullmatch(SESSION_ID_PATTERN, payload.session_id) or not payload.prompt_id
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,254}", payload.prompt_id)):
        return None
    pair = json.dumps([payload.session_id, payload.prompt_id], separators=(",", ":"))
    return "mail-feedback:" + hashlib.sha256(pair.encode("ascii")).hexdigest()


def feedback_transcript(payload: UserPromptSubmit) -> str | None:
    path = payload.transcript_path
    if path and len(path) <= CODEX_HOME_MAX_CHARS and ".." not in PurePath(path).parts and transcript_conversation(path) == payload.session_id:
        return path
    return None


def _same_submit(row: FactoryPromptSubmission, payload: UserPromptSubmit) -> bool:
    # A retry may have a later relay start. It can settle only the same submitted text and transcript.
    try:
        saved = UserPromptSubmit.model_validate_json(row.prompt)
    except ValidationError:
        return False
    return (saved.session_id, saved.prompt_id, saved.prompt, saved.transcript_path) == (
        payload.session_id, payload.prompt_id, payload.prompt, feedback_transcript(payload),
    )


def settled_feedback(db: Session, hook: ReceivedHook) -> bool:
    """Look up the submitted prompt in its original launch and conversation, even after a later wake."""
    key = _receipt_id(hook.payload)
    scope = hook.capability.scope
    if key is None or scope is None or scope.launch_seq is None:
        return False
    row = db.get(FactoryPromptSubmission, (scope.launch_seq, key))
    if row is not None and row.kind == _SETTLED and row.prompt == hashlib.sha256(hook.payload.prompt.encode()).hexdigest():
        return True
    # A native receipt already has a durable identity, including on older builds. Claude can
    # give a queued human submission its running turn's ID, so match its submitted text as well.
    known = select(FactoryEventRow.seq).where(
        FactoryEventRow.session_id == hook.capability.session_id, FactoryEventRow.seq > scope.launch_seq,
        FactoryEventRow.harness_session_id == hook.payload.session_id, FactoryEventRow.prompt_id == hook.payload.prompt_id,
        FactoryEventRow.source == "hook",
    )
    return db.exec(known.where(
        (FactoryEventRow.kind == "mail.wake_observed") |
        ((FactoryEventRow.kind == "turn.started") & (col(FactoryEventRow.data)["prompt"].as_string() == hook.payload.prompt)),
    ).limit(1)).first() is not None


def feedback_tab(db: Session, hook: ReceivedHook) -> FactoryHostedTab | None:
    """The open Claude process to which this authenticated hook and native conversation both belong."""
    scope = hook.capability.scope
    session_id = hook.capability.session_id
    if hook.capability.purpose != "hooks" or scope is None or scope.harness != "claude_code" or scope.launch_seq is None:
        return None
    launch = active_launch_in_transaction(session=db, session_id=session_id)
    if (launch is None or launch.seq != scope.launch_seq or launch.harness != scope.harness or
            (launch.user_id, launch.project_id, launch.work_item_id) != (scope.user_id, scope.project_id, scope.work_item_id)):
        return None
    tab = db.get(FactoryHostedTab, session_id)
    if (tab is None or tab.launch_seq != scope.launch_seq or tab.harness != scope.harness
            or (tab.user_id, tab.project_id, tab.work_item_id) != (scope.user_id, scope.project_id, scope.work_item_id)
            or tab.harness_session_id != hook.payload.session_id):
        return None
    exit_receipt = db.get(FactoryHostedExit, session_id)
    return None if exit_receipt is not None and exit_receipt.launch_seq == scope.launch_seq else tab


def admit_feedback(hook: ReceivedHook) -> bool:
    """Persist this exact issued wake in the private store before the socket acknowledges the submit."""
    from cowork.factory.claude_hook_adapter import feedback_candidate, outstanding_feedback

    scope = hook.capability.scope
    payload = hook.payload
    if not isinstance(payload, UserPromptSubmit) or scope is None or scope.launch_seq is None:
        return False
    line = feedback_candidate(hook)
    key = _receipt_id(payload)
    if line is None or key is None:
        return False
    with write_transaction(db_uri=scope.db_uri) as db:
        if feedback_tab(db, hook) is None or settled_feedback(db, hook) or not outstanding_feedback(db, hook, line):
            return False
        existing = db.get(FactoryPromptSubmission, (scope.launch_seq, key))
        if existing is None:
            saved = payload.model_copy(update={"transcript_path": feedback_transcript(payload)})
            db.add(FactoryPromptSubmission(launch_seq=scope.launch_seq, id=key, kind=_KIND, native_turn=payload.prompt_id,
                                           at=hook.received_at, prompt=saved.model_dump_json(include=_FIELDS, exclude_none=True),
                                           spans=[]))
        return existing is None or (existing.kind == _KIND and _same_submit(existing, payload))


def admitted_feedback(db: Session, hook: ReceivedHook) -> FactoryPromptSubmission | None:
    """Find this worker's exact admission before it can act on a wake."""
    key = _receipt_id(hook.payload)
    if key is None:
        return None
    row = db.get(FactoryPromptSubmission, (hook.capability.scope.launch_seq, key))
    return row if row is not None and row.kind == _KIND and row.at == hook.received_at and _same_submit(row, hook.payload) else None


def retain_unmatched_feedback(db: Session, hook: ReceivedHook) -> None:
    """Keep the submission identity when no particular mail opener can carry a receipt."""
    key = _receipt_id(hook.payload)
    if key is None:
        return
    digest = hashlib.sha256(hook.payload.prompt.encode()).hexdigest()
    row = db.get(FactoryPromptSubmission, (hook.capability.scope.launch_seq, key))
    if row is None:
        db.add(FactoryPromptSubmission(launch_seq=hook.capability.scope.launch_seq, id=key, native_turn=hook.payload.prompt_id,
                                       at=hook.received_at, kind=_SETTLED, prompt=digest, spans=[]))
    else:
        row.kind = _SETTLED
        row.prompt = digest


def _restore(db: Session, db_uri: str, row: FactoryPromptSubmission) -> ReceivedHook | None:
    from cowork.factory.claude_hook_adapter import feedback_candidate
    from cowork.factory.hooks import ReceivedHook

    launch = db.get(FactoryEventRow, row.launch_seq)
    if (launch is None or not launch.session_id or launch.kind != "session.launching" or launch.source != "launcher"
            or launch.harness != "claude_code"):
        return None
    try:
        data = SessionLaunchingData.model_validate(launch.data)
        payload = UserPromptSubmit.model_validate_json(row.prompt)
    except ValidationError:
        return None
    if (not payload.model_fields_set.issubset(_FIELDS) or row.native_turn != payload.prompt_id
            or row.id != _receipt_id(payload) or payload.transcript_path != feedback_transcript(payload)):
        return None
    scope = SessionScope(db_uri=db_uri, user_id=launch.user_id, project_id=launch.project_id,
                         work_item_id=launch.work_item_id, harness="claude_code", flow_agent=data.flow_agent,
                         launch_mode=data.launch_mode, launch_seq=launch.seq)
    hook = ReceivedHook(capability=CapabilityRecord(purpose="hooks", session_id=launch.session_id, scope=scope),
                        payload=payload, received_at=row.at, feedback_admitted=True)
    return hook if feedback_candidate(hook) is not None and feedback_tab(db, hook) is not None else None


def pending_feedback(db_uri: str, *, launch_seq: int | None = None) -> list[ReceivedHook]:
    """Recover the original authenticated submissions, ordered for the new listener."""
    with read_transaction(db_uri=db_uri) as db:
        statement = select(FactoryPromptSubmission.launch_seq, FactoryPromptSubmission.id).where(FactoryPromptSubmission.kind == _KIND)
        if launch_seq is not None:
            statement = statement.where(FactoryPromptSubmission.launch_seq == launch_seq)
        keys = db.exec(statement.order_by(FactoryPromptSubmission.at, FactoryPromptSubmission.launch_seq, FactoryPromptSubmission.id)).all()
    pending = []
    for launch_seq, key in keys:
        with write_transaction(db_uri=db_uri) as db:
            row = db.get(FactoryPromptSubmission, (launch_seq, key))
            if row is None or row.kind != _KIND:
                continue
            hook = _restore(db, db_uri, row)
            if hook is None:
                db.delete(row)
        if hook is not None:
            pending.append(hook)
    return pending
