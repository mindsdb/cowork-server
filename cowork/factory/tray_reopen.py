"""A tray send to an ended writer, and the go that reopens that writer with its notes.

A send to a writer whose Agents row is Ended types nothing. It is ``proposed``: its notes leave the tray with it, and it
holds a ``writer_reopen`` ask, the go that the user's Reopen on the send's Sent row answers. Only that row shows the
ask: the snapshot lists no such ask (``snapshot._open_asks``), and no agent's end or launch withdraws it
(``ask_broker.withdrawable``). Resolve, Back to tray, Send to the coordinator and a records delete each take the send
out of ``proposed`` and withdraw its ask while that ask is still open. The launch that reopens the writer uses the
go. A hosted tab's reopen is desktop main's relaunch (``relaunch.reopen``): the first prompt of a Claude Code writer,
and of a Codex tab, holds the send's message and reads the send (``tray_joins._read``), as
``tray.reopen_send_in_transaction`` describes. Before the go, desktop main checks the writer's conversation file, a
Claude Code transcript or a Codex rollout. A missing one turns Reopen off for each send then waiting on the writer's
reopen, and that send's next go turns it on again (``mark_reopens_transcript_missing_in_transaction``). A Codex ·
MindsHub or Anton writer reopens at the user's Send in its Chat composer, which holds the notes (``tray.retry_send``
with ``reopen``): its new launch moves its row out of Ended, and the send goes as a send to a running writer does,
through the engine or the window's chat queue. A failure to pin its skills leaves the go unused.
Closing the work item keeps the send on the Sent row. A supported writer can answer on its own Done work item.
"""

import logging
from datetime import UTC, datetime
from typing import Literal, NamedTuple, cast, get_args
from uuid import uuid4

from pydantic import ValidationError
from sqlalchemy import and_, or_
from sqlmodel import Session, col, select

from cowork.factory.ask_answers import AskError, invalid_answer
from cowork.factory.ask_broker import (
    AnswerConflict, record_opening_in_transaction, settle_in_transaction, window_conflict, withdraw_in_transaction,
)
from cowork.factory.ask_records import Ask, ask_from_row
from cowork.factory.event_stream import append_in_transaction
from cowork.factory.events import SessionLaunching, SessionLaunchingData
from cowork.factory.lifecycle_receipt import read_receipt, stored_receipt
from cowork.factory.measurement_contracts import EventSource
from cowork.factory.models import (
    AskRow, FactoryEventRow, FactoryHostedTab, FactorySessionRow, FactoryWorkItemRow, FactoryWorktree, LibraryTraySendRow,
)
from cowork.factory.notifier import notifier_for
from cowork.factory.session_launches import last_launch_state_in_transaction
from cowork.factory.session_state import SessionProjection
from cowork.factory.tray_contracts import TrayReopen, TrayReopenGo, TrayReopenGoAnswer, TrayReopenOff
from cowork.factory.work_item_contracts import CLOSED_WORK_ITEM_STATES, WRITERS
from cowork.factory.write_path import read_transaction, write_transaction

logger = logging.getLogger(__name__)

#: Why a Proposed send's open go closed without a launch: the send left ``proposed`` another way.
REOPEN_WITHDRAW_REASON = "send_moved_on"
#: The decision the user's Reopen records on the ask.
REOPEN_DECISION = "reopen"


#: Why a reopen's go can't launch, as the reopen route answers it (``RelaunchRefusal``).
ReopenRefusal = Literal[
    "reopen_unavailable", "go_used", "branch_not_held", "skill_unavailable", "team_sources_unreadable", "checkout_unavailable",
]

#: The Ended lines of a writer whose Code task or Anton chat was deleted, which no reopen brings back.
GoneLine = Literal["task_deleted", "chat_deleted"]
GONE_LINES: frozenset[GoneLine] = frozenset(get_args(GoneLine))


class ReopenRefused(Exception):
    def __init__(self, code: ReopenRefusal) -> None:
        super().__init__(code)
        self.code: ReopenRefusal = code


def open_reopen_ask(*, session: Session, send: LibraryTraySendRow, at: datetime) -> None:
    """Record the ``writer_reopen`` ask of ``send``, a send to an ended writer, in the caller's write, and link the
    send to it. The send must be stored first, so the ask's event follows the send's. A writer whose row already
    says its conversation file is gone stamps the send at ``at``, so its Reopen is off until its go
    (``mark_reopens_transcript_missing_in_transaction``)."""
    ask = Ask(
        ask_id=f"reopen-{uuid4()}", kind="writer_reopen", session_id=send.session_id, work_item_id=send.work_item_id,
        harness=send.harness, summary=f"Reopen {send.agent_name}?", answerable_in=["inbox"], opened_at=at,
    )
    _, created = record_opening_in_transaction(
        db=session, ask=ask, user_id=send.owner_user_id, project_id=send.project_id, source="sidecar",
    )
    assert created
    send.reopen_ask_id = ask.ask_id
    projection = _owned_projection(
        session=session, owner=send.owner_user_id, project_id=send.project_id, session_id=send.session_id,
    )
    gone = projection is not None and projection.state == "done" and projection.line_code == "transcript_missing"
    # A Retry's new go starts from the writer's row, not from a stamp an earlier wait on its reopen left.
    send.reopen_transcript_missing_at = at if gone else None


def _reopen_ask(*, session: Session, send: LibraryTraySendRow) -> AskRow | None:
    if send.reopen_ask_id is None:
        return None
    ask = session.get(AskRow, send.reopen_ask_id)
    if ask is None or (ask.user_id, ask.project_id, ask.kind) != (send.owner_user_id, send.project_id, "writer_reopen"):
        return None
    return ask


def _owned_projection(*, session: Session, owner: str, project_id: str, session_id: str) -> SessionProjection | None:
    row = session.get(FactorySessionRow, session_id)
    if row is None or (row.user_id, row.project_id) != (owner, project_id):
        return None
    return SessionProjection.model_validate(row.projection)


def _gone(projection: SessionProjection | None) -> GoneLine | None:
    if projection is None or projection.state != "done" or projection.line_code not in GONE_LINES:
        return None
    return cast(GoneLine, projection.line_code)


def gone_line(*, session: Session, owner: str, project_id: str, session_id: str) -> GoneLine | None:
    """The Ended line of the owner's writer ``session_id`` when its Code task or Anton chat was deleted, else None.
    Such a writer never reopens, so a send to it is held rather than Proposed."""
    return _gone(_owned_projection(session=session, owner=owner, project_id=project_id, session_id=session_id))


def _writer_item(*, session: Session, launch: FactoryEventRow) -> FactoryWorkItemRow | None:
    item = session.get(FactoryWorkItemRow, launch.work_item_id) if launch.work_item_id else None
    if item is None or (item.owner_user_id, item.project_id) != (launch.user_id, launch.project_id):
        return None
    return item


def closed_writer_item_state(*, session: Session, launch: FactoryEventRow, projection: SessionProjection | None) -> str | None:
    """The supported writer's own terminal work item state, including states that disable Reopen."""
    if (projection is None or projection.state not in {"stopped", "done"}
            or launch.harness not in {"claude_code", "codex_engine", "anton"}
            or (projection.session_id, projection.project_id, projection.work_item_id, projection.harness)
            != (launch.session_id, launch.project_id, launch.work_item_id, launch.harness)):
        return None
    item = _writer_item(session=session, launch=launch)
    return item.state if item is not None and item.state in CLOSED_WORK_ITEM_STATES else None


def closed_writer_followup(*, session: Session, launch: FactoryEventRow, projection: SessionProjection | None) -> bool:
    return closed_writer_item_state(session=session, launch=launch, projection=projection) == "done"


def _reader_folders(send: LibraryTraySendRow, launch: FactoryEventRow):
    return select(FactoryWorktree).where(
        FactoryWorktree.owner_user_id == send.owner_user_id, FactoryWorktree.session_id == send.session_id,
        FactoryWorktree.work_item_id == launch.work_item_id,
    )


def retain_followup_skills(*, session: Session, launch: FactoryEventRow) -> None:
    """A pending Close may remove only the skill snapshots that existed before this follow-up."""
    if launch.work_item_id is None:
        return
    item = session.get(FactoryWorkItemRow, launch.work_item_id)
    if (item is None or (item.owner_user_id, item.project_id) != (launch.user_id, launch.project_id)
            or item.state != "done" or item.cleanup_consent is None):
        return
    receipt = read_receipt(stored=item.lifecycle_receipt)
    if launch.session_id not in receipt.retained_skills:
        receipt.retained_skills = [*receipt.retained_skills, launch.session_id]
        item.lifecycle_receipt = stored_receipt(receipt=receipt)


def _matching_launch(*, session: Session, send: LibraryTraySendRow) -> FactoryEventRow | None:
    latest = last_launch_state_in_transaction(session=session, session_id=send.session_id)
    if latest and (latest[0].user_id, latest[0].project_id, latest[0].harness) == (
        send.owner_user_id, send.project_id, send.harness,
    ):
        return latest[0]
    return None


def check_followup_checkout(*, db_uri: str, owner: str, ask_id: str, opened_seq: int | None = None) -> None:
    """Check the reader's actual folders at a click. Listing its send reads only stored facts."""
    from cowork.factory.tray_joins import send_changed
    from cowork.factory.worktrees import followup_folder_available

    with read_transaction(db_uri=db_uri) as db:
        send = db.exec(_reopen_send_query(owner=owner, ask_id=ask_id)).first()
        if send is None or send.state != "proposed":
            return
        ask = _reopen_ask(session=db, send=send)
        if (ask is None or ask.go_used_at is not None or ask.state not in {"open", "answered"}
                or (opened_seq is None and ask.go_recorded_at is None)
                or (opened_seq is not None and ask.opened_seq != opened_seq)):
            return
        launch = _matching_launch(session=db, send=send)
        projection = _owned_projection(session=db, owner=owner, project_id=send.project_id, session_id=send.session_id)
        if (not launch or not closed_writer_followup(session=db, launch=launch, projection=projection)
                or projection.flow_agent in WRITERS):
            return
        folders = db.exec(_reader_folders(send, launch)).all()
        send_id, launch_seq = send.send_id, launch.seq
        commits_freely = projection.flow_agent == "sub_session"
    if all(followup_folder_available(row=row, commits_freely=commits_freely) for row in folders):
        return
    # A late disk read cannot revoke a different submission or a subsequent launch.
    with write_transaction(db_uri=db_uri) as db:
        send = db.get(LibraryTraySendRow, send_id)
        if (send is None or send.reopen_ask_id != ask_id or send.state != "proposed"
                or reopen_go_used(session=db, send=send)):
            return
        launch = _matching_launch(session=db, send=send)
        if launch is None or launch.seq != launch_seq:
            return
        if send.reason != "checkout_unavailable":
            send.reason = "checkout_unavailable"
            send.updated_at = datetime.now(UTC)
            db.add(send)
            db.flush()
            append_in_transaction(session=db, event=send_changed(session=db, send=send, source="sidecar"))
    notifier_for(db_uri=db_uri).publish()
    raise ReopenRefused("checkout_unavailable")


def _unknown_conversation(*, session: Session, send: LibraryTraySendRow) -> bool:
    tab = session.get(FactoryHostedTab, send.session_id)
    return tab is not None and tab.user_id == send.owner_user_id and tab.harness_session_id is None


def reopen_of(*, session: Session, send: LibraryTraySendRow) -> TrayReopen | None:
    """The reopen a ``proposed`` send offers, or None for a send in any other state, with why its Reopen is off,
    tested in ``TrayReopenOff``'s order so the first that applies names it. At any go state, Reopen is off when the
    writer's work item forbids the launch, the writer's Code task or Anton chat was deleted, or a later coordinator took over
    from the writer. While the go is not used, it is off for a Codex tab writer that ended with no conversation
    recorded, and for an ended writer that a go approved and that released its branch folders, when one of them was
    removed or another agent holds them (``branch_worktrees.released_branch_block``), which ``held_by`` names. It is
    also off while this send carries the stamp of desktop main's check that found the writer's conversation file
    gone, a Claude Code transcript or a Codex rollout (``mark_reopens_transcript_missing_in_transaction``). That off
    alone leaves Reopen clickable in the window as a check again, and the send's go clears the stamp once the
    check finds the file back."""
    if send.state != "proposed":
        return None
    ask = _reopen_ask(session=session, send=send)
    if ask is None or ask.state not in ("open", "answered"):
        return None
    go: TrayReopenGo = (
        "used" if ask.go_used_at is not None else "recorded" if ask.go_recorded_at is not None else "open"
    )
    projection = _owned_projection(
        session=session, owner=send.owner_user_id, project_id=send.project_id, session_id=send.session_id,
    )
    off = _off(session=session, send=send, projection=projection, go=go)
    held_by = None
    if off is None and go != "used" and projection is not None and projection.state == "done":
        # branch_worktrees reads tray_reopen's go, so it is imported here.
        from cowork.factory import branch_worktrees

        if branch_worktrees.approved_writer(session=session, session_id=send.session_id,
                                            flow_agent=projection.flow_agent):
            released = branch_worktrees.released_branch_block(session=session, session_id=send.session_id)
            if released is not None:
                off, held_by = released.off, released.held_by
    return TrayReopen(ask_id=ask.ask_id, opened_seq=ask.opened_seq, go=go, off=off, held_by=held_by)


def _off(*, session: Session, send: LibraryTraySendRow, projection: SessionProjection | None,
         go: TrayReopenGo) -> TrayReopenOff | None:
    """Why the send's Reopen is off before its branch is read (``reopen_of``), or None."""
    # session_resume, which coordinator_lifecycle imports, reads tray_reopen's go, so it is imported here.
    from cowork.factory.coordinator_lifecycle import superseded_coordinator

    launch = _matching_launch(session=session, send=send)
    if launch is None or projection is None:
        previous = session.get(FactoryWorkItemRow, send.work_item_id) if send.work_item_id else None
        return ("work_item_closed" if previous is not None and previous.owner_user_id == send.owner_user_id
                and previous.state in CLOSED_WORK_ITEM_STATES else None)
    item = session.get(FactoryWorkItemRow, launch.work_item_id) if launch.work_item_id else None
    if item and (item.owner_user_id != send.owner_user_id or item.project_id != send.project_id):
        return "work_item_closed"
    if item is not None and item.state in CLOSED_WORK_ITEM_STATES:
        if (item.state != "done" or send.harness not in {"codex_engine", "anton", "claude_code"}
                or send.recipient_kind != "writer"
                or projection.work_item_id != item.id or projection.flow_agent in WRITERS):
            return "work_item_closed"
        if send.reason == "checkout_unavailable" or session.exec(
            _reader_folders(send, launch).where(col(FactoryWorktree.removed_at).is_not(None)).limit(1)
        ).first() is not None:
            return "checkout_unavailable"
    gone = _gone(projection)
    if gone is not None:
        return gone
    if projection.flow_agent == "coordinator" and superseded_coordinator(
        session=session, owner=send.owner_user_id, project_id=send.project_id, session_id=send.session_id,
    ):
        return "coordinator_replaced"
    if (go != "used" and projection.state == "done" and send.harness == "codex_tab"
            and _unknown_conversation(session=session, send=send)):
        return "conversation_unknown"
    if go != "used" and send.reopen_transcript_missing_at is not None:
        return "transcript_missing"
    return None


def reopen_off_refusal(off: TrayReopenOff | None) -> ReopenRefusal | None:
    """The reopen's refusal for a send whose Reopen is ``off`` (``reopen_of``): ``branch_not_held`` for a branch
    another agent holds or a removed branch folder, and ``reopen_unavailable`` for every other reason, except an
    unknown Codex conversation, which the relaunch's own check answers with ``conversation_unknown``."""
    if off is None or off == "conversation_unknown":
        return None
    if off == "checkout_unavailable":
        return off
    if off in ("branch_held", "branch_folder_removed"):
        return "branch_not_held"
    return "reopen_unavailable"


def writer_reopen_go_used(*, session: Session, owner: str, session_id: str) -> bool:
    """An engine writer's reopen is a resume even when its first delivery failed."""
    return session.exec(select(AskRow.ask_id).where(
        AskRow.user_id == owner, AskRow.session_id == session_id, AskRow.kind == "writer_reopen",
        col(AskRow.go_used_at).is_not(None),
    ).limit(1)).first() is not None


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


def _reopen_send_query(*, owner: str, ask_id: str):
    return select(LibraryTraySendRow).where(
        LibraryTraySendRow.reopen_ask_id == ask_id, LibraryTraySendRow.owner_user_id == owner,
    )


def _require_anton_for_go(*, db_uri: str, owner: str, ask_id: str) -> None:
    """Refuse the Reopen on the owner's open ``writer_reopen`` ask of a Proposed Anton send while this sidecar's
    Anton can't run the reopened turn, in a read before the go's write: Anton's check may import its package."""
    with read_transaction(db_uri=db_uri) as session:
        ask = session.get(AskRow, ask_id)
        if ask is None or (ask.user_id, ask.kind, ask.state) != (owner, "writer_reopen", "open"):
            return
        send = session.exec(_reopen_send_query(owner=owner, ask_id=ask_id)).first()
        if send is None or send.state != "proposed" or send.harness != "anton":
            return
        from cowork.factory.anton_launch import AntonTooOld, installed_anton_version

        try:
            installed_anton_version()
        except AntonTooOld as refusal:
            raise AskError(status_code=409, body={"detail": refusal.detail}) from None


def record_reopen_go(*, db_uri: str, owner: str, ask_id: str, body: object) -> Ask:
    """Record the user's Reopen on the owner's ``writer_reopen`` ask: the go that the launch reopening the send's
    ended writer uses. A repeated Reopen on a go that is recorded and still unused answers the ask as it stands, so
    the window goes on to desktop main's reopen. Refuses a body that is no Reopen (422), an ask of another
    account's or kind (404), and with 409 ``moved_on`` an opening other than the one the Sent row showed, a send
    that left ``proposed``, and a send whose Reopen is off (``reopen_of``): a work item that forbids reopening, a deleted Code task
    or Anton chat, a replaced coordinator, an unknown Codex conversation, a branch another agent holds, or a
    removed branch folder. A repeated Reopen is refused the same way, since the send's Reopen can turn off after
    its go was recorded. It refuses an ask that is closed with 409 and its state (``ask_broker.window_conflict``),
    and an Anton writer's go while this sidecar's Anton can't run it with 409 {``detail``: ``anton_too_old``}. The
    window posts the go only once desktop main's check found the writer's conversation file, so a send whose Reopen
    is off for a missing one still takes the go, and the go, a repeated one included, clears that send's stamp."""
    try:
        answer = TrayReopenGoAnswer.model_validate(body)
    except ValidationError:
        raise invalid_answer() from None
    # A missing or old Anton would refuse the reopened turn, so the go is never recorded for it.
    try:
        check_followup_checkout(db_uri=db_uri, owner=owner, ask_id=ask_id, opened_seq=answer.opened_seq)
    except ReopenRefused as refusal:
        raise AskError(status_code=409, body={"detail": refusal.code}) from None
    _require_anton_for_go(db_uri=db_uri, owner=owner, ask_id=ask_id)
    with write_transaction(db_uri=db_uri) as session:
        ask = session.get(AskRow, ask_id)
        if ask is None or ask.user_id != owner or ask.kind != "writer_reopen":
            raise AskError(status_code=404, body={"detail": "Ask not found"})
        if ask.opened_seq != answer.opened_seq:
            raise _moved_on()
        repeated = ask.state == "answered" and ask.go_recorded_at is not None and ask.go_used_at is None
        if ask.state != "open" and not repeated:
            raise window_conflict(row=ask)
        send = session.exec(_reopen_send_query(owner=owner, ask_id=ask.ask_id)).first()
        reopen = reopen_of(session=session, send=send) if send is not None else None
        if send is None or reopen is None or reopen.off not in (None, "transcript_missing"):
            raise _moved_on()
        cleared = send.reopen_transcript_missing_at is not None
        if cleared:
            _stamp_transcript_missing(session=session, send=send, missing_at=None, at=datetime.now(UTC),
                                      source="window")
        if not repeated:
            ask.go_by = "click"
            ask.go_recorded_at = datetime.now(UTC)
            settle_in_transaction(session=session, row=ask, decision=REOPEN_DECISION, source="window",
                                  answered_in="inbox")
        recorded = ask_from_row(row=ask)
    if cleared or not repeated:
        notifier_for(db_uri=db_uri).publish()
    return recorded


def claim_reopen_go(*, session: Session, owner: str, send_id: str, session_id: str, replay: bool) -> LibraryTraySendRow:
    """Use the recorded go of the owner's Proposed send ``send_id`` for the launch that reopens its ended writer
    ``session_id``, in that launch's write, and answer the send. ``replay`` is a retry of the same send's reopen whose answer
    desktop main lost, which left its own launch open with no process: its go is already used, by that launch.
    A go not yet used is refused while the send's Reopen is off (``reopen_off_refusal``), as when its work item was dropped
    or another coordinator took over after approval. Raises ``ReopenRefused``, having written
    nothing."""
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
        reopen = reopen_of(session=session, send=send)
        assert reopen is not None
        refusal = reopen_off_refusal(reopen.off)
        if refusal is not None:
            raise ReopenRefused(refusal)
        ask.go_used_at = datetime.now(UTC)
        session.add(ask)
    return send


def take_branch_back(*, db_uri: str, owner: str, session_id: str, send_id: str) -> bool:
    """Reacquire the branch folders of the ended writer ``session_id`` that a go approved, before the write that
    reopens it with the Proposed send ``send_id``, when the writer no longer holds them and the user's Reopen
    recorded that send's go, unused. End agent released them, so this takes them back as Resume's reacquire does,
    while no other agent holds them and they are still on disk. Every other session is left to the reopen's own
    checks: a reopen with no recorded go names that go, and a writer that no longer reads Ended, as one that runs
    again, takes the send as a Retry. Answers whether it took the folders back, which the caller gives back
    (``give_branch_back``) when the reopen then launches nothing. Raises ``ReopenRefused`` with ``branch_not_held``
    when the folders can't come back, as when another agent holds them, one was removed, or git can't read the
    checkout they came from."""
    from cowork.coding.control_errors import EngineRecordsDeleted
    from cowork.coding.workspace import WorkspaceError
    from cowork.factory import branch_worktrees
    from cowork.factory import worktrees as wt
    from cowork.factory.work_items import WorkItemNotFound

    with read_transaction(db_uri=db_uri) as db:
        latest = last_launch_state_in_transaction(session=db, session_id=session_id)
        if latest is None or latest[0].user_id != owner:
            return False
        row = db.get(FactorySessionRow, session_id)
        if row is None or row.user_id != owner or SessionProjection.model_validate(row.projection).state != "done":
            return False
        flow_agent = SessionLaunchingData.model_validate(latest[0].data).flow_agent
        if (not branch_worktrees.approved_writer(session=db, session_id=session_id, flow_agent=flow_agent)
                or branch_worktrees.has_branch_authority(session=db, session_id=session_id)
                or not reopen_go_recorded(session=db, owner=owner, session_id=session_id, send_id=send_id)):
            return False
    try:
        branch_worktrees.reacquire(db_uri=db_uri, owner=owner, session_id=session_id, expected=None,
                                   reopen_send_id=send_id)
    except (branch_worktrees.WorktreeHeld, EngineRecordsDeleted, wt.WorktreeRefused, wt.SessionNotFound,
            WorkItemNotFound, WorkspaceError, OSError):
        raise ReopenRefused("branch_not_held") from None
    return True


def give_branch_back(*, db_uri: str, owner: str, session_id: str) -> None:
    """Release the branch folders and ports of the owner's writer ``session_id`` that a reopen took back
    (``take_branch_back``) and then launched nothing with, so no other agent's Start on the branch is refused for a
    writer that stays Ended. A writer that no longer reads Ended, or whose launch is open, as after the reopen
    launched it, keeps them. It takes the branch's lock before its write, as the reacquire does. A failure is
    logged and never raised: it runs after the reopen's own answer or refusal, which stands."""
    from cowork.factory import branch_worktrees

    try:
        with read_transaction(db_uri=db_uri) as db:
            leases = branch_worktrees.branch_leases(session=db, session_id=session_id)
            if not leases:
                return
            work_item_id = leases[0].tree.work_item_id
        with branch_worktrees.branch_operation_lock(db_uri=db_uri, work_item_id=work_item_id):
            with write_transaction(db_uri=db_uri) as db:
                row = db.get(FactorySessionRow, session_id)
                latest = last_launch_state_in_transaction(session=db, session_id=session_id)
                leases = branch_worktrees.branch_leases(session=db, session_id=session_id)
                if (row is None or row.user_id != owner
                        or SessionProjection.model_validate(row.projection).state != "done"
                        or (latest is not None and latest[1])
                        or not any(entry.tree.holder_session_id == session_id for entry in leases)):
                    return
                branch_worktrees.release_in_transaction(session=db, session_id=session_id, owner=owner)
        notifier_for(db_uri=db_uri).publish()
    except Exception as error:
        logger.warning(
            "A reopen that launched nothing could not give its writer's branch folders back",
            extra={"event": "factory_reopen_branch_not_given_back", "session_id": session_id,
                   "error_class": type(error).__name__},
        )


class PinnedReopenSkills(NamedTuple):
    digest: str
    # Only a newly written snapshot may be removed after a refused launch.
    created_for_launch_seq: int | None


def pin_reopen_skills(*, db_uri: str, owner: str, session_id: str, send_id: str) -> PinnedReopenSkills | None:
    """Pin the skills of the ended Codex · MindsHub or Anton writer ``session_id`` again, before the write that
    reopens it, while the go of its Proposed send ``send_id`` is recorded and unused. End removed the session's
    snapshot, which the engine's saved ``skill_roots`` and an Anton turn's pinned skills read, so the reopen pins
    the skills a launch of the same agent takes now, as the hosted reopen does (``launches.relaunch_plugin_skills``).
    Answers the verified digest and whether this pin wrote the snapshot, or None for any
    other writer. Refuse the reopen if its skills cannot be pinned."""
    from cowork.coding.skill_runtime import SERVERS_OWN_ERRNOS
    from cowork.coding.skill_layers import SkillUnavailable, log_skill_unavailable, pinned_manifest
    from cowork.factory.launches import GoRefused, TeamSourcesUnreadable, hosted_skill_runtime, launch_plugin_skills
    from cowork.factory.work_items import WorkItemNotFound, get_work_item_in_transaction

    with read_transaction(db_uri=db_uri) as db:
        latest = last_launch_state_in_transaction(session=db, session_id=session_id)
        # An approved older Stop can leave a native launch open through Close. A running writer keeps its skills.
        if (latest is None or latest[0].user_id != owner or latest[0].harness not in ("codex_engine", "anton")
                or not reopen_go_recorded(session=db, owner=owner, session_id=session_id, send_id=send_id)):
            return None
        launch = latest[0]
        if latest[1]:
            projection = _owned_projection(session=db, owner=owner, project_id=launch.project_id, session_id=session_id)
            if not closed_writer_followup(session=db, launch=launch, projection=projection):
                return None
            # Older Close records leave the launch open. Keep its existing pin intact if another check refuses
            # the follow-up. When Close already removed it, rebuild it as for an ended writer.
            snapshot = hosted_skill_runtime().snapshots / session_id
            if snapshot.exists():
                try:
                    _, digest = pinned_manifest(snapshot, expected=launch.skill_bundle_digest, verify_files=True)
                except (ValueError, OSError) as error:
                    if isinstance(error, OSError) and error.errno in SERVERS_OWN_ERRNOS:
                        raise
                    raise ReopenRefused("skill_unavailable") from error
                return PinnedReopenSkills(digest, None)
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
            if isinstance(error, OSError) and error.errno in SERVERS_OWN_ERRNOS:
                raise
            hosted_skill_runtime().cleanup(session_id)
            if isinstance(error, SkillUnavailable):
                log_skill_unavailable(error=error, session_id=session_id)
            logger.warning(
                "Cannot reopen the writer because its skills could not be pinned",
                extra={"event": "factory_reopen_skills_refused", "session_id": session_id,
                       "error_class": type(error).__name__},
            )
            raise ReopenRefused(
                "team_sources_unreadable" if isinstance(error, TeamSourcesUnreadable) else "skill_unavailable"
            ) from error
    return PinnedReopenSkills(digest, launch.seq)


def drop_unused_reopen_skills(*, db_uri: str, owner: str, session_id: str, launch_seq: int) -> None:
    """Drop the snapshot a refused reopen created only while its original launch is still the latest."""
    from cowork.factory.launches import hosted_skill_runtime

    with read_transaction(db_uri=db_uri) as db:
        latest = last_launch_state_in_transaction(session=db, session_id=session_id)
        if latest is not None and latest[0].seq == launch_seq and latest[0].user_id == owner:
            hosted_skill_runtime().cleanup(session_id)


def record_reopen_launch_in_transaction(*, session: Session, send: LibraryTraySendRow,
                                        skill_bundle_digest: str | None = None) -> None:
    """Record the launch that reopens the ended Codex · MindsHub or Anton writer of ``send``, in the caller's write:
    its last launch's picks again, as ``reopen``, with the digest of the skills ``pin_reopen_skills`` pinned again,
    which an Anton turn verifies. The new launch moves the writer's row out of Ended, opens the engine's next event
    window (``engine_events.record_engine_boundary``), and admits the send's delivery."""
    latest = last_launch_state_in_transaction(session=session, session_id=send.session_id)
    if latest is None or latest[0].harness not in ("codex_engine", "anton"):
        raise ReopenRefused("reopen_unavailable")
    if latest[1]:
        projection = _owned_projection(session=session, owner=send.owner_user_id, project_id=send.project_id,
                                       session_id=send.session_id)
        if not closed_writer_followup(session=session, launch=latest[0], projection=projection):
            raise ReopenRefused("reopen_unavailable")
    launch = latest[0]
    data = SessionLaunchingData.model_validate(launch.data).model_copy(update={
        "relaunch": "reopen", "reopen_send_id": send.send_id,
    })
    reopened = append_in_transaction(session=session, event=SessionLaunching(
        user_id=launch.user_id, project_id=launch.project_id, session_id=send.session_id,
        work_item_id=launch.work_item_id, harness=launch.harness, harness_session_id=launch.harness_session_id,
        source="launcher", data=data,
    ))
    reopened.row.skill_bundle_digest = skill_bundle_digest
    retain_followup_skills(session=session, launch=reopened.row)


def _proposed_reopens(*, owner: str, session_id: str):
    """The ``writer_reopen`` asks of the owner's sends that still wait, Proposed, on the ended writer ``session_id``.
    A go whose send left ``proposed`` another way stays recorded and launches nothing (``withdraw_reopen``)."""
    return select(AskRow.ask_id).join(LibraryTraySendRow, LibraryTraySendRow.reopen_ask_id == AskRow.ask_id).where(
        AskRow.user_id == owner, AskRow.session_id == session_id, AskRow.kind == "writer_reopen",
        LibraryTraySendRow.owner_user_id == owner, LibraryTraySendRow.state == "proposed",
    )


_UNUSED_GO = and_(AskRow.state == "answered", col(AskRow.go_recorded_at).is_not(None), col(AskRow.go_used_at).is_(None))


def reopen_go_recorded(*, session: Session, owner: str, session_id: str, send_id: str) -> bool:
    """Whether the go of the owner's send ``send_id``, Proposed to the ended writer ``session_id``, is recorded and
    unused, so the launch that reopens the writer with that send may take its branch folders back
    (``branch_worktrees.reacquire``)."""
    query = _proposed_reopens(owner=owner, session_id=session_id).where(
        _UNUSED_GO, LibraryTraySendRow.send_id == send_id,
    )
    return session.exec(query.limit(1)).first() is not None


#: A go no launch has used: an open ``writer_reopen`` ask, or one whose go is recorded and unused.
_PENDING_GO = or_(AskRow.state == "open", _UNUSED_GO)


def reopen_pending(*, session: Session, owner: str, session_id: str) -> bool:
    """Whether a Proposed send to the ended writer ``session_id`` waits on a go to reopen it that no launch has used:
    an open ``writer_reopen`` ask, or one whose go is recorded and unused."""
    query = _proposed_reopens(owner=owner, session_id=session_id).where(_PENDING_GO)
    return session.exec(query.limit(1)).first() is not None


def mark_reopens_transcript_missing_in_transaction(*, session: Session, owner: str, session_id: str,
                                                   at: datetime) -> None:
    """Stamp with ``at``, in the caller's write, each of the owner's Proposed sends that waits on a go no launch has
    used to reopen the ended writer ``session_id``: desktop main's check found the writer's conversation file gone,
    a Claude Code transcript or a Codex rollout (``session_resume.mark_missing_transcript_in_transaction``). The
    stamp turns that send's Reopen off (``reopen_of``) until its go clears it (``record_reopen_go``). A send already
    stamped keeps its stamp."""
    ask_ids = session.exec(_proposed_reopens(owner=owner, session_id=session_id).where(_PENDING_GO)).all()
    sends = session.exec(select(LibraryTraySendRow).where(
        col(LibraryTraySendRow.reopen_ask_id).in_(ask_ids), LibraryTraySendRow.owner_user_id == owner,
        col(LibraryTraySendRow.reopen_transcript_missing_at).is_(None),
    )).all()
    for send in sends:
        _stamp_transcript_missing(session=session, send=send, missing_at=at, at=at, source="sidecar")


def _stamp_transcript_missing(*, session: Session, send: LibraryTraySendRow, missing_at: datetime | None,
                              at: datetime, source: EventSource) -> None:
    """Set the missing-transcript stamp of ``send`` to ``missing_at`` at ``at``, and tell the window, whose Sent row
    reads the send's Reopen again."""
    # tray_joins reads tray_reopen's go, so it is imported here.
    from cowork.factory.tray_joins import send_changed

    send.reopen_transcript_missing_at = missing_at
    send.updated_at = at
    session.add(send)
    append_in_transaction(session=session, event=send_changed(session=session, send=send, source=source))


def withdraw_reopen(*, session: Session, send: LibraryTraySendRow) -> None:
    """Withdraw the reopen ask of ``send``, which is leaving ``proposed`` by a way other than its go, while the ask
    is open, in the caller's write. A go already recorded stays, and launches nothing: the reopen requires a
    ``proposed`` send."""
    ask = _reopen_ask(session=session, send=send)
    if ask is not None and ask.state == "open":
        withdraw_in_transaction(session=session, row=ask, reason=REOPEN_WITHDRAW_REASON)
