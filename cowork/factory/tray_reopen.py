"""A tray send to an ended writer, and the go that reopens that writer with its notes.

A send to a writer whose Agents row is Ended types nothing. It is ``proposed``: its notes leave the tray with it, and it
holds a ``writer_reopen`` ask, the go that the user's Reopen on the send's Sent row answers. Only that row shows the
ask: the snapshot lists no such ask (``snapshot._open_asks``), and no agent's end or launch withdraws it
(``ask_broker.withdrawable``). Resolve, Back to tray, Send to the coordinator and a records delete each take the send
out of ``proposed`` and withdraw its ask while that ask is still open. The launch that reopens the writer uses the
go. A hosted tab's reopen is desktop main's relaunch (``relaunch.reopen``): a Claude Code writer's first prompt, which
holds the send's message, reads the send (``tray_joins._read``), and a Codex tab's send joins desktop main's send
queue. A Codex · MindsHub or Anton writer reopens at the user's Send in its Chat composer, which holds the notes
(``tray.retry_send`` with ``reopen``): its new launch moves its row out of Ended, and the send goes as a send to a
running writer does, through the engine or the window's chat queue.
"""

import logging
from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from pydantic import ValidationError
from sqlalchemy import and_, or_
from sqlmodel import Session, col, select

from cowork.factory.ask_answers import AskError, invalid_answer
from cowork.factory.ask_broker import (
    AnswerConflict, record_opening_in_transaction, settle_in_transaction, withdraw_in_transaction,
)
from cowork.factory.ask_records import Ask, ask_from_row
from cowork.factory.event_stream import append_in_transaction
from cowork.factory.events import SessionLaunching, SessionLaunchingData
from cowork.factory.models import AskRow, FactorySessionRow, LibraryTraySendRow
from cowork.factory.notifier import notifier_for
from cowork.factory.session_launches import last_launch_state_in_transaction
from cowork.factory.tray_contracts import TrayReopen, TrayReopenGoAnswer
from cowork.factory.write_path import read_transaction, write_transaction

logger = logging.getLogger(__name__)

#: Why a Proposed send's open go closed without a launch: the send left ``proposed`` another way.
REOPEN_WITHDRAW_REASON = "send_moved_on"
#: The decision the user's Reopen records on the ask.
REOPEN_DECISION = "reopen"


#: Why a reopen's go can't launch, as the reopen route answers it (``RelaunchRefusal``).
ReopenRefusal = Literal["reopen_unavailable", "go_used", "branch_not_held"]


class ReopenRefused(Exception):
    def __init__(self, code: ReopenRefusal) -> None:
        super().__init__(code)
        self.code: ReopenRefusal = code


def open_reopen_ask(*, session: Session, send: LibraryTraySendRow, at: datetime) -> None:
    """Record the ``writer_reopen`` ask of ``send``, a send to an ended writer, in the caller's write, and link the
    send to it. The send must be stored first, so the ask's event follows the send's."""
    ask = Ask(
        ask_id=f"reopen-{uuid4()}", kind="writer_reopen", session_id=send.session_id, work_item_id=send.work_item_id,
        harness=send.harness, summary=f"Reopen {send.agent_name}?", answerable_in=["inbox"], opened_at=at,
    )
    _, created = record_opening_in_transaction(
        db=session, ask=ask, user_id=send.owner_user_id, project_id=send.project_id, source="sidecar",
    )
    assert created
    send.reopen_ask_id = ask.ask_id


def _reopen_ask(*, session: Session, send: LibraryTraySendRow) -> AskRow | None:
    if send.reopen_ask_id is None:
        return None
    ask = session.get(AskRow, send.reopen_ask_id)
    if ask is None or (ask.user_id, ask.project_id, ask.kind) != (send.owner_user_id, send.project_id, "writer_reopen"):
        return None
    return ask


def reopen_of(*, session: Session, send: LibraryTraySendRow) -> TrayReopen | None:
    """The reopen a ``proposed`` send offers, or None for a send in any other state. Reopen is off once this
    send's own Reopen found the writer's Claude Code transcript gone: its go is recorded, not yet used, and desktop
    main's check marked the row. A later send offers Reopen again, and its Reopen checks the transcript again, so a
    transcript that came back reopens."""
    if send.state != "proposed":
        return None
    ask = _reopen_ask(session=session, send=send)
    if ask is None:
        return None
    go = "used" if ask.go_used_at is not None else "recorded" if ask.go_recorded_at is not None else "open"
    row = session.get(FactorySessionRow, send.session_id)
    gone = row is not None and row.user_id == send.owner_user_id and row.projection.get("line_code") == "transcript_missing"
    return TrayReopen(ask_id=ask.ask_id, opened_seq=ask.opened_seq, go=go,
                      off="transcript_missing" if gone and go == "recorded" else None)


def reopen_go_used(*, session: Session, send: LibraryTraySendRow) -> bool:
    """Whether the launch that reopens the writer of ``send`` has used the send's go."""
    ask = _reopen_ask(session=session, send=send)
    return ask is not None and ask.go_used_at is not None


def _moved_on() -> AskError:
    return AskError(status_code=409, body=AnswerConflict(reason="moved_on").model_dump())


def writer_reopen_ask(*, db_uri: str, ask_id: str) -> bool:
    """Whether ``ask_id`` names a tray send's reopen go, which only ``record_reopen_go`` answers."""
    with read_transaction(db_uri=db_uri) as session:
        row = session.get(AskRow, ask_id)
    return row is not None and row.kind == "writer_reopen"


def record_reopen_go(*, db_uri: str, owner: str, ask_id: str, body: object) -> Ask:
    """Record the user's Reopen on the owner's ``writer_reopen`` ask: the go that the launch reopening the send's
    ended writer uses. A repeated Reopen on a go that is recorded and still unused answers the ask as it stands, so
    the window goes on to desktop main's reopen. Refuses a body that is no Reopen (422), an ask of another
    account's or kind (404), an opening other than the one the Sent row showed, a send that left ``proposed``
    and a writer whose transcript is gone (409 ``moved_on``), an ask that is closed (409 with its state), and an
    Anton writer's go while this sidecar's Anton can't run it (409 ``anton_too_old``, with the ``problem`` and the
    ``installed`` version that ``anton_launch.AntonTooOld`` names)."""
    try:
        answer = TrayReopenGoAnswer.model_validate(body)
    except ValidationError:
        raise invalid_answer() from None
    with write_transaction(db_uri=db_uri) as session:
        ask = session.get(AskRow, ask_id)
        if ask is None or ask.user_id != owner or ask.kind != "writer_reopen":
            raise AskError(status_code=404, body={"detail": "Ask not found"})
        if ask.opened_seq != answer.opened_seq:
            raise _moved_on()
        if ask.state == "answered" and ask.go_recorded_at is not None and ask.go_used_at is None:
            return ask_from_row(row=ask)
        if ask.state != "open":
            raise AskError(status_code=409, body={"state": ask.state})
        send = session.exec(select(LibraryTraySendRow).where(
            LibraryTraySendRow.reopen_ask_id == ask.ask_id, LibraryTraySendRow.owner_user_id == owner,
        )).first()
        reopen = reopen_of(session=session, send=send) if send is not None else None
        if reopen is None or reopen.off is not None:
            raise _moved_on()
        if send.harness == "anton":
            from cowork.factory.anton_launch import AntonTooOld, installed_anton_version

            # A missing or old Anton would refuse the reopened turn, so the go is never recorded for it.
            try:
                installed_anton_version()
            except AntonTooOld as refusal:
                raise AskError(status_code=409, body={"detail": refusal.detail, "problem": refusal.problem,
                                                      "installed": refusal.installed}) from None
        ask.go_by = "click"
        ask.go_recorded_at = datetime.now(UTC)
        settle_in_transaction(session=session, row=ask, decision=REOPEN_DECISION, source="window", answered_in="inbox")
        recorded = ask_from_row(row=ask)
    notifier_for(db_uri=db_uri).publish()
    return recorded


def claim_reopen_go(*, session: Session, owner: str, send_id: str, session_id: str, replay: bool) -> LibraryTraySendRow:
    """Use the recorded go of the owner's Proposed send ``send_id`` for the launch that reopens its ended writer
    ``session_id``, in that launch's write, and answer the send. ``replay`` is a retry of a reopen whose answer
    desktop main lost, which left its own launch open with no process: its go is already used, by that launch.
    Raises ``ReopenRefused``, having written nothing."""
    send = session.get(LibraryTraySendRow, send_id)
    if send is None or send.owner_user_id != owner or send.session_id != session_id:
        raise ReopenRefused("reopen_unavailable")
    ask = _reopen_ask(session=session, send=send)
    if ask is None or ask.state != "answered" or ask.go_recorded_at is None:
        raise ReopenRefused("reopen_unavailable")
    if ask.go_used_at is not None and not replay:
        raise ReopenRefused("go_used")
    if send.state != "proposed":
        raise ReopenRefused("reopen_unavailable")
    if ask.go_used_at is None:
        ask.go_used_at = datetime.now(UTC)
        session.add(ask)
    return send


def take_branch_back(*, db_uri: str, owner: str, session_id: str) -> None:
    """Reacquire the branch folders of the ended writer ``session_id`` that a go approved, before the write that
    reopens it, when the writer no longer holds them and the user's Reopen recorded an unused go. End agent released
    them, so this takes them back as Resume's reacquire does, while no other agent holds them and they are still on
    disk. Every other session is left to the reopen's own checks, so a reopen with no recorded go names that go.
    Raises ``ReopenRefused`` with ``branch_not_held`` when the folders can't come back."""
    from cowork.coding.control_errors import EngineRecordsDeleted
    from cowork.factory import branch_worktrees
    from cowork.factory import worktrees as wt

    with read_transaction(db_uri=db_uri) as db:
        latest = last_launch_state_in_transaction(session=db, session_id=session_id)
        if latest is None or latest[0].user_id != owner:
            return
        flow_agent = SessionLaunchingData.model_validate(latest[0].data).flow_agent
        if (not branch_worktrees.approved_writer(session=db, session_id=session_id, flow_agent=flow_agent)
                or branch_worktrees.has_branch_authority(session=db, session_id=session_id)
                or not reopen_go_recorded(session=db, owner=owner, session_id=session_id)):
            return
    try:
        branch_worktrees.reacquire(db_uri=db_uri, owner=owner, session_id=session_id, expected=None, reopening=True)
    except (branch_worktrees.WorktreeHeld, EngineRecordsDeleted, wt.WorktreeRefused, wt.SessionNotFound):
        raise ReopenRefused("branch_not_held") from None


def pin_reopen_skills(*, db_uri: str, owner: str, session_id: str) -> str | None:
    """Pin the skills of the ended Codex · MindsHub or Anton writer ``session_id`` again, before the write that
    reopens it, while its Proposed send's go is recorded and unused. End removed the session's snapshot, which the
    engine's saved ``skill_roots`` and an Anton turn's pinned skills read, so the reopen pins the skills a launch of
    the same agent takes now, as the hosted reopen does (``launches.relaunch_plugin_skills``). Answers the bundle's
    digest, which an Anton reopen's launch records, or None when nothing was pinned: for any other writer, or for
    skills that can't be read now, which the reopened writer then runs without."""
    from cowork.coding.skill_layers import SkillUnavailable, log_skill_unavailable, pinned_manifest
    from cowork.factory.launches import GoRefused, TeamSourcesUnreadable, hosted_skill_runtime, launch_plugin_skills
    from cowork.factory.work_items import WorkItemNotFound, get_work_item_in_transaction

    with read_transaction(db_uri=db_uri) as db:
        latest = last_launch_state_in_transaction(session=db, session_id=session_id)
        # A writer whose launch is still open runs with its skills, as after another send's reopen.
        if (latest is None or latest[1] or latest[0].user_id != owner or latest[0].harness not in ("codex_engine", "anton")
                or not reopen_go_recorded(session=db, owner=owner, session_id=session_id)):
            return None
        launch = latest[0]
        try:
            item = None if launch.work_item_id is None else get_work_item_in_transaction(
                session=db, owner_user_id=owner, work_item_id=launch.work_item_id,
            )
        except WorkItemNotFound:
            item = None
        try:
            launch_plugin_skills(
                session=db, session_id=session_id, project_id=launch.project_id,
                work_kind=item.work_kind if item is not None else None,
                flow_agent=SessionLaunchingData.model_validate(launch.data).flow_agent, harness=launch.harness,
            )
            _, digest = pinned_manifest(hosted_skill_runtime().snapshots / session_id)
        except (GoRefused, SkillUnavailable, TeamSourcesUnreadable, ValueError, OSError) as error:
            if isinstance(error, SkillUnavailable):
                log_skill_unavailable(error=error, session_id=session_id)
            logger.warning(
                "A reopened writer's skills could not be pinned again; it runs without them",
                extra={"event": "factory_reopen_skills_unpinned", "session_id": session_id,
                       "error_class": type(error).__name__},
            )
            return None
    return digest


def record_reopen_launch_in_transaction(*, session: Session, send: LibraryTraySendRow,
                                        skill_bundle_digest: str | None = None) -> None:
    """Record the launch that reopens the ended Codex · MindsHub or Anton writer of ``send``, in the caller's write:
    its last launch's picks again, as ``reopen``, with the digest of the skills ``pin_reopen_skills`` pinned again,
    which an Anton turn verifies. The new launch moves the writer's row out of Ended, opens the engine's next event
    window (``engine_events.record_engine_boundary``), and admits the send's delivery."""
    latest = last_launch_state_in_transaction(session=session, session_id=send.session_id)
    assert latest is not None and not latest[1] and latest[0].harness in ("codex_engine", "anton")
    launch = latest[0]
    data = SessionLaunchingData.model_validate(launch.data).model_copy(update={"relaunch": "reopen"})
    reopened = append_in_transaction(session=session, event=SessionLaunching(
        user_id=launch.user_id, project_id=launch.project_id, session_id=send.session_id,
        work_item_id=launch.work_item_id, harness=launch.harness, harness_session_id=launch.harness_session_id,
        source="launcher", data=data,
    ))
    reopened.row.skill_bundle_digest = skill_bundle_digest


def _proposed_reopens(*, owner: str, session_id: str):
    """The ``writer_reopen`` asks of the owner's sends that still wait, Proposed, on the ended writer ``session_id``.
    A go whose send left ``proposed`` another way stays recorded and launches nothing (``withdraw_reopen``)."""
    return select(AskRow.ask_id).join(LibraryTraySendRow, LibraryTraySendRow.reopen_ask_id == AskRow.ask_id).where(
        AskRow.user_id == owner, AskRow.session_id == session_id, AskRow.kind == "writer_reopen",
        LibraryTraySendRow.owner_user_id == owner, LibraryTraySendRow.state == "proposed",
    )


_UNUSED_GO = and_(AskRow.state == "answered", col(AskRow.go_recorded_at).is_not(None), col(AskRow.go_used_at).is_(None))


def reopen_go_recorded(*, session: Session, owner: str, session_id: str) -> bool:
    """Whether a Proposed send's go to reopen the ended writer ``session_id`` is recorded and unused, so its launch
    may take the writer's branch folders back (``branch_worktrees.reacquire``)."""
    query = _proposed_reopens(owner=owner, session_id=session_id).where(_UNUSED_GO)
    return session.exec(query.limit(1)).first() is not None


def reopen_pending(*, session: Session, owner: str, session_id: str) -> bool:
    """Whether a Proposed send to the ended writer ``session_id`` waits on a go to reopen it that no launch has used:
    an open ``writer_reopen`` ask, or one whose go is recorded and unused."""
    query = _proposed_reopens(owner=owner, session_id=session_id).where(or_(AskRow.state == "open", _UNUSED_GO))
    return session.exec(query.limit(1)).first() is not None


def withdraw_reopen(*, session: Session, send: LibraryTraySendRow) -> None:
    """Withdraw the reopen ask of ``send``, which is leaving ``proposed`` by a way other than its go, while the ask
    is open, in the caller's write. A go already recorded stays, and launches nothing: the reopen requires a
    ``proposed`` send."""
    ask = _reopen_ask(session=session, send=send)
    if ask is not None and ask.state == "open":
        withdraw_in_transaction(session=session, row=ask, reason=REOPEN_WITHDRAW_REASON)
