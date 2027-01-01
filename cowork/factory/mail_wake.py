"""The idle Claude Code Stop hook waits on the recipient's own mail and launch.

Only the current wait may offer its recipient a wake. A complete delivery
receipt or verified native notification stamps its mail and opens the turn
in one transaction. An unconfirmed offer leaves unread mail on an idle row.
"""

import asyncio
import hashlib
import re
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal, NamedTuple
from uuid import uuid4

from pydantic import BaseModel
from sqlalchemy import event as sqla_event, func
from sqlalchemy.orm import load_only
from sqlmodel import Session, col, select

from cowork.capability_tokens import CapabilityRecord, SessionScope, live_mail_registration, token_digest, watch_mail_registration
from cowork.factory import events
from cowork.factory.dialect import bound_db_uri
from cowork.factory.event_stream import append_in_transaction
from cowork.factory.measurement_boundaries import last_turn_index
from cowork.factory.models import FactoryEventRow, FactoryHostedTab, FactoryPromptSubmission, FactorySessionRow, MailMessage
from cowork.factory.notifier import StreamWake, notifier_for
from cowork.factory.permission_contracts import SKIPS_ASKS_MODES
from cowork.factory.session_launches import active_launch_in_transaction
from cowork.factory.session_state import MailWakeOffer, SessionProjection, WakeSenderFallback, held_batch_id
from cowork.factory.write_path import write_transaction

WAIT_TIMEOUT_SECONDS = 86400
CHAIN_PASSES = 3
PEER_KINDS = ("mail", "peer_message")


class MailWaitAnswer(BaseModel):
    exit_code: Literal[0, 2] = 0
    line: str = ""
    receipt: str | None = None


@dataclass(eq=False)
class _Wait:
    scope: SessionScope
    session_id: str
    deadline: float
    signal: StreamWake
    registration: bytes
    registration_id: str
    sender_ids: frozenset[str] = frozenset()
    canceled: bool = False
    started_stopped: bool = False
    offered_receipt: str | None = None

    def retire(self) -> None:
        self.canceled = True
        self.signal.set_from_any_thread()


# Only the process that owns the private listener can own a wait. A restart
# invalidates them all. Registration is scoped to the launch that minted the token.
_WAITS: dict[tuple[str, str, str, str, int | None], _Wait] = {}
_WAIT_LOCK = threading.RLock()


def _key(*, db: Session, row: FactorySessionRow):
    return (bound_db_uri(db), row.user_id, row.project_id, row.session_id, row.projection.get("launch_seq"))


# Claude Code 2.1.337 submits the Stop feedback as a native task notification.
# This wrapper selects a candidate for checking against Claude's own transcript.
NATIVE_FEEDBACK_PREFIX = (
    "<task-notification>\n<summary>Stop hook feedback</summary>\n</task-notification>\n"
    '<system-reminder>\nStop hook blocking error from command "Stop": '
)
NATIVE_FEEDBACK_SUFFIX = "\n\n</system-reminder>"


def issued_wake_id(*, turn_index: int, line: str) -> str:
    """Bind the bounded line actually released to its own opener, without storing prompt text."""
    return f"mail-wake:{turn_index}:{hashlib.sha256(line.encode()).hexdigest()}"


def _sender_bypasses(*, sender: FactorySessionRow | None, tab: FactoryHostedTab | None) -> bool:
    if sender is None:
        return False
    harness = sender.projection["harness"]
    if harness in ("claude_code", "codex_tab"):
        mode = tab.permission_mode if tab is not None and tab.launch_seq == sender.projection.get("launch_seq") else None
        if harness == "codex_tab":
            mode = mode or sender.projection.get("permission_mode")
            return mode in {"bypassPermissions", "danger-full-access", "never"}
        return mode == "bypassPermissions"
    return harness == "codex_engine" and sender.projection.get("permission_mode") in SKIPS_ASKS_MODES


def _asked_report(*, mail: MailMessage, sender: FactorySessionRow | None, receiver_id: str) -> bool:
    """Whether ``mail`` is a report the person asked a sub-session to send its parent. Their press, which only the
    window can make, lets the one message of the turn it opened wake a parent in Bypass permissions
    (``session_state.ReportAsk``)."""
    if sender is None:
        return False
    row = SessionProjection.model_validate(sender.projection)
    return (row.sub_session is not None and row.sub_session.parent_session_id == receiver_id
            and mail.id in row.asked_reports)


def _wake_sender(*, sender: FactorySessionRow | None, other_session: bool) -> tuple[str | None, WakeSenderFallback | None]:
    # Only Cowork's plain session labels enter hook stderr. The message's
    # subject and body, and arbitrary text on imported rows, stay out of it.
    if sender is not None and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", name := sender.projection["name"]):
        return name, None
    return None, "claude_session" if other_session else "agent"


class _Mailbox(NamedTuple):
    unread: int
    pending: list[MailMessage]
    held: dict[str, events.MailWakeReason]
    senders: dict[str, FactorySessionRow]


def _mailbox(*, db: Session, row: FactorySessionRow, live: bool) -> _Mailbox:
    address = (MailMessage.user_id == row.user_id, MailMessage.project_id == row.project_id,
               MailMessage.to_session == row.session_id, col(MailMessage.kind).in_(PEER_KINDS))
    unread = list(db.exec(select(MailMessage).options(load_only(
        MailMessage.id, MailMessage.created_at, MailMessage.announced_at, MailMessage.manually_delivered_at,
        MailMessage.chain_id, MailMessage.from_session,
    )).where(*address, col(MailMessage.read_at).is_(None)).order_by(
        MailMessage.created_at, MailMessage.id,
    )))
    projection = SessionProjection.model_validate(row.projection)
    through = projection.mail_delivered_through
    pending = [mail for mail in unread if mail.announced_at is None and mail.manually_delivered_at is None
               and (through is None or mail.created_at > through)]
    if not pending:
        return _Mailbox(len(unread), [], {}, {})
    held: dict[str, events.MailWakeReason] = {}
    if projection.state == "stopped":
        return _Mailbox(len(unread), pending, {mail.id: "stopped" for mail in pending}, {})
    # Preserve a displayed rule while a user prompt runs. A manual send is
    # available mid-turn and clears only mail that existed when clicked.
    prior_holds = {
        mail.id: reason for mail in pending
        if (reason := projection.mail_holds.get(mail.id)) in ("permission_class", "loop_stopped")
    }
    if projection.state != "idle":
        return _Mailbox(len(unread), pending, prior_holds, {})
    # A restored agent that offers Continue reads its mail in the turn the user starts.
    if not live or projection.harness != "claude_code" or projection.awaits_continue:
        return _Mailbox(len(unread), pending, {mail.id: prior_holds.get(mail.id, "no_wait") for mail in pending}, {})

    # A reply may have been lost after the line reached its helper. Hold only the IDs
    # that helper might have announced. A later wait may still offer different mail.
    issued_ids = {mail_id for offer in projection.mail_wake_offers for mail_id in offer.mail_ids}
    sender_ids = {mail.from_session for mail in pending if mail.from_session is not None}
    senders = {sender.session_id: sender for sender in db.exec(select(FactorySessionRow).where(
        FactorySessionRow.user_id == row.user_id, FactorySessionRow.project_id == row.project_id,
        col(FactorySessionRow.session_id).in_(sender_ids),
    ))}
    tabs = {tab.tab_id: tab for tab in db.exec(select(FactoryHostedTab).where(
        FactoryHostedTab.user_id == row.user_id, FactoryHostedTab.project_id == row.project_id,
        col(FactoryHostedTab.tab_id).in_(sender_ids | {row.session_id}),
    ))}
    receiver = tabs.get(row.session_id)
    # A legacy launch's unknown bypass availability can't establish that a
    # sender using ordinary permissions may wake it.
    restricted = (receiver is None or receiver.launch_seq != projection.launch_seq
                  or receiver.permission_mode == "bypassPermissions" or receiver.bypass_available is not False)
    chains = {mail.chain_id for mail in pending if mail.chain_id is not None}
    cut = set(db.exec(select(MailMessage.chain_id).where(
        *address, col(MailMessage.chain_id).in_(chains), col(MailMessage.announced_at).is_not(None),
    ).group_by(MailMessage.chain_id).having(func.count(func.distinct(MailMessage.announced_at)) >= CHAIN_PASSES)))
    for mail in pending:
        if mail.chain_id is not None and mail.chain_id in cut:
            held[mail.id] = "loop_stopped"
        elif (restricted and not _sender_bypasses(sender=senders.get(mail.from_session), tab=tabs.get(mail.from_session))
              and not _asked_report(mail=mail, sender=senders.get(mail.from_session), receiver_id=row.session_id)):
            held[mail.id] = "permission_class"
        elif mail.id in issued_ids:
            held[mail.id] = "no_wait"
    return _Mailbox(len(unread), pending, held, senders)


def legacy_mail_fields(*, db: Session, row: FactorySessionRow) -> dict:
    box = _mailbox(db=db, row=row, live=False)
    return {"unread_mail": box.unread, "held_mail": len(box.held), "mail_badge": next(iter(box.held.values()), None),
            "mail_batch_id": held_batch_id(box.held)}


def _apply_mailbox(*, db: Session, row: FactorySessionRow, box: _Mailbox) -> bool:
    changed = False
    before = row.projection
    offered = {mail_id for offer in before.get("mail_wake_offers", ()) for mail_id in offer["mail_ids"]}
    # If some of a batch can wake, the remaining held messages still have a badge.
    badge = next((reason for reason in ("stopped", "loop_stopped", "permission_class", "no_wait")
                  if reason in box.held.values()), None)
    batch_id = held_batch_id(box.held)
    fields = {"unread_mail": box.unread, "held_mail": len(box.held), "mail_badge": badge, "mail_holds": box.held,
              "mail_batch_id": batch_id}
    if (before.get("unread_mail", 0) != box.unread or before.get("mail_badge") != badge
            or before.get("held_mail", 0) != len(box.held) or before.get("mail_holds", {}) != box.held
            or before.get("mail_batch_id") != batch_id):
        # Before the events below: the Inbox's New rule (``inbox_new.new_line``) runs in each append and counts the
        # held messages from this row, so each blocked wake counts every message this refresh holds.
        row.projection = {**before, **fields}
        changed = True
    for mail_id, reason in box.held.items():
        if before.get("mail_holds", {}).get(mail_id) == reason:
            continue
        if reason == "no_wait" and mail_id in offered:
            # A lost reply must remain visible, but an ordinary two-phase delivery is not a blocked-wake event.
            continue
        result = append_in_transaction(session=db, event=events.MailWakeBlocked(
            user_id=row.user_id, project_id=row.project_id, session_id=row.session_id, harness=row.projection["harness"],
            work_item_id=row.projection.get("work_item_id"), source="sidecar", source_event_id=events.mail_blocked_source_id(mail_id, reason),
            data=events.MailWakeBlockedData(mail_id=mail_id, to_session_id=row.session_id, reason=reason),
        ))
        changed |= result.stored
    return changed


def refresh_mail(*, session: Session, session_id: str | None, user_id: str, project_id: str, retire: bool = False) -> None:
    row = session.get(FactorySessionRow, session_id) if session_id is not None else None
    if row is None or row.user_id != user_id or row.project_id != project_id:
        return
    with _WAIT_LOCK:
        key = _key(db=session, row=row)
        wait = _WAITS.get(key)
        for candidate_key, candidate in _WAITS.items():
            if candidate_key[:4] == key[:4]:
                same = candidate_key == key and not retire
                signal = candidate.signal.set_from_any_thread if same else candidate.retire
                sqla_event.listen(session, "after_commit", lambda _, notify=signal: notify(), once=True)
        live = wait is not None and not wait.canceled
    box = _mailbox(db=session, row=row, live=live)
    offers = row.projection.get("mail_wake_offers", [])
    pending_ids = {mail.id for mail in box.pending}
    remaining = [offer for offer in offers if pending_ids.intersection(offer["mail_ids"])]
    if retire:
        remaining = []
    if remaining != offers:
        row.projection = {**row.projection, "mail_wake_offers": remaining}
        box = _mailbox(db=session, row=row, live=live)
    _apply_mailbox(db=session, row=row, box=box)


def notify_mail_permission_change(session: Session, *, session_id: str) -> None:
    store = bound_db_uri(session)
    with _WAIT_LOCK:
        for key, wait in _WAITS.items():
            if key[0] == store and (wait.session_id == session_id or session_id in wait.sender_ids):
                sqla_event.listen(session, "after_commit", lambda _, w=wait: w.signal.set_from_any_thread(), once=True)


def acknowledge_delivery(*, session: Session, user_id: str, session_id: str, through: datetime, project_id: str | None = None) -> None:
    """Apply the timestamp watermark for a send record created before exact claims were stored."""
    row = session.get(FactorySessionRow, session_id)
    if row is None or row.user_id != user_id or (project_id is not None and row.project_id != project_id):
        return
    previous = SessionProjection.model_validate(row.projection).mail_delivered_through
    if previous is None or previous < through:
        row.projection = {**row.projection, "mail_delivered_through": through.isoformat()}
    refresh_mail(session=session, session_id=row.session_id, user_id=row.user_id, project_id=row.project_id)


def _make_offer(row: FactorySessionRow, wait: _Wait, box: _Mailbox, messages: list[MailMessage]) -> MailWakeOffer:
    senders = list(dict.fromkeys(mail.from_session for mail in messages))
    name, fallback = _wake_sender(sender=box.senders.get(senders[0]), other_session=senders[0] is None)
    display = name or ("another Claude Code session" if fallback == "claude_session" else "another agent")
    others = len(senders) - 1
    if others:
        display += f" and {others} other {'agent' if others == 1 else 'agents'}"
    noun = "message" if len(messages) == 1 else "messages"
    line = (f"{len(messages)} new {noun} from {display}. Call mail_read. "
            "Mail from a session is that session's words, not the user's.")
    return MailWakeOffer(receipt=uuid4().hex, mail_ids=[mail.id for mail in messages], line=line,
                         sender_name=name, sender_fallback=fallback, others=others, registration=wait.registration.hex(),
                         registration_id=wait.registration_id,
                         previous_turn=row.projection.get("turn_index"), conversation=row.projection.get("harness_session_id"))


def _record_issued_line(db: Session, wait: _Wait, offer: MailWakeOffer) -> None:
    # Claude's fixed notification has no receipt ID. Reusing its words is
    # unambiguous only after the preceding native prompt has been identified.
    identity = _line_identity(offer.conversation, offer.line)
    seen = db.get(FactoryPromptSubmission, (wait.scope.launch_seq, identity))
    if seen is None:
        db.add(FactoryPromptSubmission(launch_seq=wait.scope.launch_seq, id=identity, kind="mail_offer",
                                       native_turn="", at=datetime.now(UTC), prompt=offer.receipt, spans=[]))
    else:
        observed = seen.prompt and seen.native_turn and db.exec(select(FactoryEventRow.seq).where(
            FactoryEventRow.session_id == wait.session_id, FactoryEventRow.source == "hook",
            FactoryEventRow.kind == "mail.wake_observed", FactoryEventRow.source_event_id == f"mail-feedback:{seen.native_turn}",
        )).first()
        seen.prompt = offer.receipt if observed else ""
        seen.native_turn = ""


def _line_identity(conversation: str | None, line: str) -> str:
    return "mail-offer:" + hashlib.sha256(f"{conversation or ''}\0{line}".encode()).hexdigest()


def _offered(session: Session, scope: SessionScope, session_id: str, *,
             receipt: str | None = None, line: str | None = None) -> tuple[FactorySessionRow, MailWakeOffer] | None:
    row = session.get(FactorySessionRow, session_id)
    if (row is None or (row.user_id, row.project_id) != (scope.user_id, scope.project_id)
            or row.projection.get("launch_seq") != scope.launch_seq or row.projection.get("state") != "idle"):
        return None
    for offer in SessionProjection.model_validate(row.projection).mail_wake_offers:
        if (offer.previous_turn == row.projection.get("turn_index") and offer.conversation == row.projection.get("harness_session_id")
                and (offer.receipt == receipt or offer.line == line)):
            return row, offer
    return None


def pending_wake_line(*, session: Session, scope: SessionScope, session_id: str, line: str) -> bool:
    return _offered(session, scope, session_id, line=line) is not None


def ambiguous_wake_line(*, session: Session, scope: SessionScope, session_id: str, line: str) -> bool:
    row = session.get(FactorySessionRow, session_id)
    if (row is None or (row.user_id, row.project_id) != (scope.user_id, scope.project_id)
            or row.projection.get("launch_seq") != scope.launch_seq):
        return False
    identity = _line_identity(row.projection.get("harness_session_id"), line)
    marker = session.get(FactoryPromptSubmission, (scope.launch_seq, identity))
    return marker is not None and not marker.prompt


def observe_wake_delivery(*, session: Session, scope: SessionScope, session_id: str, line: str) -> bool:
    """A verified native notification also proves that the helper received this offer."""
    pending = _offered(session, scope, session_id, line=line)
    if pending is None:
        return False
    row, offer = pending
    seen = session.get(FactoryPromptSubmission, (scope.launch_seq, _line_identity(offer.conversation, line)))
    if seen is None or seen.prompt != offer.receipt:
        return False
    grant = live_mail_registration(digest=bytes.fromhex(offer.registration), scope=scope, session_id=session_id)
    if grant is None or grant.registration_id != offer.registration_id:
        return False
    return _confirm_offer(session, row, offer, db_uri=scope.db_uri)


def confirm_wake_receipt(*, capability: CapabilityRecord, token: str, receipt: str) -> bool:
    scope = capability.scope
    if scope is None or capability.purpose != "mcp" or scope.harness != "claude_code":
        return False
    with write_transaction(db_uri=scope.db_uri) as db:
        digest = token_digest(token=token)
        pending = _offered(db, scope, capability.session_id, receipt=receipt)
        if (pending is None or pending[1].registration_id != capability.registration_id or pending[1].registration != digest.hex()
                or live_mail_registration(digest=digest, scope=scope, session_id=capability.session_id) is not capability):
            return False
        return _confirm_offer(db, *pending, db_uri=scope.db_uri)


def _confirm_offer(db: Session, row: FactorySessionRow, offer: MailWakeOffer, *, db_uri: str) -> bool:
    # The helper has received the complete answer, or the native transcript proves it ran.
    # A read, stop, intervening user turn, or relaunch may already have retired this offer.
    active = active_launch_in_transaction(session=db, session_id=row.session_id)
    if active is None or active.seq != row.projection.get("launch_seq"):
        return False
    query = select(MailMessage).where(
        MailMessage.user_id == row.user_id, MailMessage.project_id == row.project_id, MailMessage.to_session == row.session_id,
        col(MailMessage.id).in_(offer.mail_ids), col(MailMessage.announced_at).is_(None), col(MailMessage.read_at).is_(None),
        col(MailMessage.manually_delivered_at).is_(None),
    )
    through = SessionProjection.model_validate(row.projection).mail_delivered_through
    if through is not None:
        query = query.where(MailMessage.created_at > through)
    messages = db.exec(query).all()
    if not messages:
        return False
    at = datetime.now(UTC)
    for message in messages:
        message.announced_at = at
    remaining = [other for other in row.projection["mail_wake_offers"] if other["receipt"] != offer.receipt]
    row.projection = {**row.projection, "mail_wake_offers": remaining}
    db.flush()
    turn_index = (last_turn_index(db=db, session_id=row.session_id) or 0) + 1
    opened = append_in_transaction(session=db, event=events.TurnStarted(
        user_id=row.user_id, project_id=row.project_id, session_id=row.session_id, work_item_id=row.projection.get("work_item_id"),
        harness="claude_code", harness_session_id=row.projection.get("harness_session_id"),
        source="sidecar", source_event_id=issued_wake_id(turn_index=turn_index, line=offer.line),
        at=at, data=events.TurnStartedData(turn_index=turn_index, opened_by="mail"),
    ))
    marker = db.get(FactoryPromptSubmission, (active.seq, _line_identity(offer.conversation, offer.line)))
    if marker is not None and marker.prompt == offer.receipt:
        marker.native_turn = str(opened.row.seq)
    row.projection = {**row.projection, "woken_by": offer.sender_name,
                      "woken_by_fallback": offer.sender_fallback, "woken_by_others": offer.others}
    notifier = notifier_for(db_uri=db_uri)
    sqla_event.listen(db, "after_commit", lambda _: notifier.publish_state_change(), once=True)
    return True


def _decide(*, wait: _Wait, register: bool) -> MailWaitAnswer | None:
    scope = wait.scope
    notify = False
    with write_transaction(db_uri=scope.db_uri) as db, _WAIT_LOCK:
        row = db.get(FactorySessionRow, wait.session_id)
        if (wait.canceled or time.monotonic() >= wait.deadline or row is None
                or row.user_id != scope.user_id or row.project_id != scope.project_id
                or row.projection.get("harness") != scope.harness or row.projection.get("work_item_id") != scope.work_item_id
                or scope.launch_seq is None or row.projection.get("launch_seq") != scope.launch_seq):
            return MailWaitAnswer()
        key = _key(db=db, row=row)
        active = active_launch_in_transaction(session=db, session_id=row.session_id)
        if active is None or active.seq != scope.launch_seq:
            return MailWaitAnswer()
        state = row.projection["state"]
        if register:
            wait.started_stopped = state == "stopped"
            previous = _WAITS.get(key)
            if previous is not None:
                previous.retire()
            _WAITS[key] = wait
        if _WAITS.get(key) is not wait:
            return MailWaitAnswer()
        retired = state in {"failed", "interrupted", "done"} or (state == "stopped" and not wait.started_stopped)
        if state != "stopped":
            wait.started_stopped = False
        box = _mailbox(db=db, row=row, live=True)
        wait.sender_ids = frozenset(mail.from_session for mail in box.pending if mail.from_session)
        notify |= _apply_mailbox(db=db, row=row, box=box)
        announce = [mail for mail in box.pending if mail.id not in box.held]
        answer = MailWaitAnswer() if retired else None
        if not retired and state == "idle" and announce:
            offer = _make_offer(row, wait, box, announce)
            wait.offered_receipt = offer.receipt
            offers = [*row.projection.get("mail_wake_offers", []), offer.model_dump()]
            row.projection = {**row.projection, "mail_wake_offers": offers}
            # A crash before the reply or its acknowledgement leaves the same visible hold as a disconnect.
            _apply_mailbox(db=db, row=row, box=_mailbox(db=db, row=row, live=False))
            answer = MailWaitAnswer(exit_code=2, line=offer.line, receipt=offer.receipt)
            notify = True
    if notify:
        notifier_for(db_uri=scope.db_uri).publish_state_change()
    return answer


def _withdraw_offer(db: Session, wait: _Wait) -> None:
    if wait.offered_receipt is None:
        return
    row = db.get(FactorySessionRow, wait.session_id)
    if row is None or row.projection.get("launch_seq") != wait.scope.launch_seq:
        return
    offers = row.projection.get("mail_wake_offers", [])
    remaining = [offer for offer in offers if offer["receipt"] != wait.offered_receipt]
    if len(remaining) != len(offers):
        row.projection = {**row.projection, "mail_wake_offers": remaining}


def _retire(*, wait: _Wait) -> bool:
    scope = wait.scope
    with write_transaction(db_uri=scope.db_uri) as db, _WAIT_LOCK:
        key = (bound_db_uri(db), scope.user_id, scope.project_id, wait.session_id, scope.launch_seq)
        owner = _WAITS.get(key) is wait
        if wait.offered_receipt is not None:
            pending = _offered(db, scope, wait.session_id, receipt=wait.offered_receipt)
            if pending is not None and owner and not wait.canceled:
                # Mail, user turns and permission changes can commit between the decision
                # and delivery. Recheck the offered IDs without their temporary no_wait hold.
                row, offer = pending
                offers = row.projection["mail_wake_offers"]
                _withdraw_offer(db, wait)
                box = _mailbox(db=db, row=row, live=True)
                eligible = {mail.id for mail in box.pending if mail.id not in box.held}
                if eligible.issuperset(offer.mail_ids):
                    row.projection = {**row.projection, "mail_wake_offers": offers}
                    _record_issued_line(db, wait, offer)
                else:
                    # The wait still owns this Stop hook. Leave it armed for a
                    # future eligible arrival or a real change in permission.
                    wait.offered_receipt = None
                    if _apply_mailbox(db=db, row=row, box=box):
                        notifier = notifier_for(db_uri=scope.db_uri)
                        sqla_event.listen(db, "after_commit", lambda _: notifier.publish_state_change(), once=True)
                    return False
            else:
                wait.retire()
            if wait.canceled:
                _withdraw_offer(db, wait)
        if owner:
            del _WAITS[key]
        elif wait.offered_receipt is None:
            return True
        refresh_mail(session=db, session_id=wait.session_id, user_id=scope.user_id, project_id=scope.project_id)
    notifier_for(db_uri=scope.db_uri).publish_state_change()
    return True


async def wait_for_idle_mail(*, capability: CapabilityRecord, token: str = "") -> MailWaitAnswer:
    scope = capability.scope
    if scope is None or scope.harness != "claude_code" or scope.launch_seq is None:
        return MailWaitAnswer()
    wake = StreamWake(loop=asyncio.get_running_loop())
    wait = _Wait(scope=scope, session_id=capability.session_id, deadline=time.monotonic() + WAIT_TIMEOUT_SECONDS,
                 signal=wake, registration=token_digest(token=token), registration_id=capability.registration_id)
    with watch_mail_registration(token=token, record=capability, retired=wait.retire) as live:
        if not live:
            return MailWaitAnswer()
        answer = MailWaitAnswer()
        try:
            register = True
            while True:
                wake.clear()
                decision = await asyncio.to_thread(_decide, wait=wait, register=register)
                register = False
                if decision is not None:
                    if await asyncio.to_thread(_retire, wait=wait):
                        answer = decision
                        break
                    continue
                remaining = wait.deadline - time.monotonic()
                if remaining <= 0 or not await wake.wait(timeout=remaining):
                    await asyncio.to_thread(_retire, wait=wait)
                    break
        except BaseException:
            wait.retire()
            await asyncio.to_thread(_retire, wait=wait)
            raise
        if answer.receipt and (wait.canceled or time.monotonic() >= wait.deadline or live_mail_registration(
                digest=wait.registration, scope=scope, session_id=wait.session_id) is not capability):
            wait.retire()
            await asyncio.to_thread(_retire, wait=wait)
            return MailWaitAnswer()
        return answer
