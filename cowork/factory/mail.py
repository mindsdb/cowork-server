"""Messages between one user's agents in one Cowork project, which the mail tools serve.

Each message is one ``MailMessage`` row (``cowork.factory.models``). An agent
sends ``mail``; Cowork writes ``notice`` rows through ``write_notice``, which no
tool reaches; a ``peer_message`` is a held Claude Code peer message, or one an
agent sent to a Claude Code session Cowork doesn't host (``peer_sends``). The
log is append-only: reading and finishing a message set ``read_at`` and
``done_at``.

A message is another agent's words, never the user's and never a go, so
``read_mail`` and ``wait_for_mail`` mark every message an agent wrote with
``PEER_SESSION_MESSAGE`` (``cowork.common.reference_data``).

Sends follow Claude Code's own limits between sessions, as measured on
2.1.334: per sender and recipient, a burst of ``SEND_BURST`` and then one send
every ``SEND_INTERVAL_SECONDS``; no repeat of the sender's last body to that
recipient within ``REPEAT_WINDOW``; and no more than ``UNREAD_LIMIT`` unread
messages per receiving agent. A refusal stores nothing.

The server sets each message's chain as it is sent (``_sending_chain``). A
turn that a message opened (``turn.started`` with ``opened_by`` ``mail``)
continues the chain of the messages its wake announced, and any other message
continues the sender's last chain to that recipient. Only the user's own act on
either agent, a prompt or an answered ask, starts a new chain between them, so
``mail_wake`` stops two agents however the sender's turns were opened.
"""

import asyncio
import math
import threading
import time
from bisect import bisect_left
from collections.abc import Collection, Sequence
from datetime import UTC, datetime, timedelta
from typing import NamedTuple, NotRequired, TypedDict
from uuid import uuid4

from sqlalchemy import and_, case, func, or_, update
from sqlalchemy.orm import aliased
from sqlmodel import Session, col, select

from cowork.capability_tokens import SessionScope
from cowork.common.reference_data import PEER_SESSION_MESSAGE
from cowork.factory.coordinator_successors import successor_id
from cowork.factory.event_stream import append_in_transaction
from cowork.factory.events import MailRead, MailReadData, MailSent, MailSentData
from cowork.factory.measurement_contracts import UNATTENDED_OPENERS
from cowork.factory.message_sessions import names_a_listed_session, project_message_sessions
from cowork.factory.models import FactoryEventRow, MailKind, MailMessage
from cowork.factory.notifier import notifier_for
from cowork.factory.send_record_contracts import PLAN_LINES, SIGN_OFF_LINE, SKILL_STEP_LINE
from cowork.factory.session_launches import (
    OpenAgent,
    active_launch_named_in_transaction,
    agent_names,
    another_users_launch_named,
    coordinator_notice_session_id_in_transaction,
    open_agents,
    open_session_ids_in_transaction,
)
from cowork.factory.write_path import read_transaction, write_transaction

#: The recipient name for a message to the user, which the coordinator's panel shows.
USER_RECIPIENT = "user"
#: Marks the recipient of a message to a Claude Code session Cowork doesn't host. That session's name follows it.
OUTSIDE_RECIPIENT_PREFIX = "claude_session:"
_RECIPIENT_MAX_CHARS = 255

MAIL_SUBJECT_MAX_CHARS = 200
MAIL_BODY_MAX_CHARS = 32 * 1024

SEND_BURST = 30
SEND_INTERVAL_SECONDS = 2.0
REPEAT_WINDOW = timedelta(seconds=30)
UNREAD_LIMIT = 50
#: The longest a ``mail_wait`` holds, whatever timeout it asks for.
MAX_WAIT_SECONDS = 50.0
#: The fixed lines that carry an answer on to an agent's tab.
_ANSWER_LINES = (SIGN_OFF_LINE, SKILL_STEP_LINE, *PLAN_LINES.values())
#: How many messages a read of all messages, read ones included, returns at most.
READ_ALL_LIMIT = 100

_PEER_KINDS: frozenset[MailKind] = frozenset({"mail", "peer_message"})
#: The subject of the notice that tells a coordinator which coordinator it replaced (``hand_off_mail``).
REPLACED_SUBJECT = "replaced"

#: One message as ``mail_read`` returns it. A message another session wrote
#: also carries ``PEER_SESSION_MESSAGE``'s trust and instruction.
MailView = TypedDict("MailView", {
    "id": str, "from": str | None, "kind": MailKind, "subject": str, "body": str, "in_reply_to": str | None,
    "created_at": str, "trust": NotRequired[str], "instruction": NotRequired[str],
})
#: One unread message as ``mail_wait`` announces it, always from another agent.
WaitingMail = TypedDict("WaitingMail", {
    "id": str, "from": str | None, "subject": str, "trust": str, "instruction": str,
})


class MailError(ValueError):
    """A refusal safe to return to the agent: its code, and details that tell it what to do."""

    def __init__(self, code: str, **details: object) -> None:
        super().__init__(code)
        self.code = code
        self.details = details


class Sent(NamedTuple):
    id: str
    delivered: bool


def _now() -> datetime:
    return datetime.now(UTC)


def _monotonic() -> float:
    return time.monotonic()


class _SendRate:
    """The burst and per-minute limit for each sender and recipient pair, as a
    generic cell rate: each pair keeps the time its bucket is full again."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._full_at: dict[tuple[str, str, str], float] = {}

    def wait_seconds(self, *, key: tuple[str, str, str], now: float) -> float:
        """How long the pair must wait before one more send; 0 when it may send now."""
        with self._lock:
            full_at = self._full_at.get(key, now)
        return max(0.0, full_at - now - (SEND_BURST - 1) * SEND_INTERVAL_SECONDS)

    def take(self, *, key: tuple[str, str, str], now: float) -> None:
        with self._lock:
            for stale in [pair for pair, full_at in self._full_at.items() if full_at <= now]:
                del self._full_at[stale]
            self._full_at[key] = max(self._full_at.get(key, now), now) + SEND_INTERVAL_SECONDS


_SEND_RATE = _SendRate()


def list_agents(*, scope: SessionScope) -> list[OpenAgent]:
    """The agents in the caller's user and Cowork project that take mail."""
    return open_agents(db_uri=scope.db_uri, user_id=scope.user_id, project_id=scope.project_id)


def _unknown_session(*, scope: SessionScope, **details: object) -> MailError:
    return MailError("unknown_session", names=[agent.name for agent in list_agents(scope=scope)], **details)


def _listed_session_refusal(*, scope: SessionScope) -> MailError:
    """The refusal of a name that is no agent's and that the Project's list of Claude Code sessions covers."""
    if scope.harness == "claude_code":
        # A wildcard can also cover the name of an agent that ended, or a mistyped one.
        action = (
            "If you mean a Claude Code session outside Cowork, use SendMessage. Otherwise, use one of the names in "
            "this answer."
        )
    else:
        action = "Only a Claude Code agent can message that session. Mail one of this project's agents instead."
    return _unknown_session(scope=scope, message=(
        "That name is on this project's list of Claude Code sessions, and mail_send reaches only Cowork agents. "
        + action
    ))


def outside_recipient(*, name: str) -> str:
    """The ``to_session`` of a message to the Claude Code session ``name``, which Cowork doesn't host."""
    return f"{OUTSIDE_RECIPIENT_PREFIX}{name}"[:_RECIPIENT_MAX_CHARS]


def outside_recipient_name(*, to_session: str) -> str | None:
    """The name of the session ``outside_recipient`` made ``to_session`` from, or None for any other recipient."""
    return to_session.removeprefix(OUTSIDE_RECIPIENT_PREFIX) if to_session.startswith(OUTSIDE_RECIPIENT_PREFIX) else None


def _current_recipient(*, session: Session, owner: str, project_id: str, session_id: str) -> str:
    # A reply can name a coordinator several replacements back. Resolve each hop in the
    # same write as the message, so a switch and a send have a single commit order.
    seen = {session_id}
    while successor := successor_id(session=session, owner=owner, project_id=project_id, session_id=session_id):
        if successor in seen:
            raise MailError("unknown_session")
        seen.add(successor)
        session_id = successor
    return session_id


def _open_recipient(*, session: Session, scope: SessionScope, session_id: str) -> str:
    if session_id not in open_session_ids_in_transaction(session=session, user_id=scope.user_id, project_id=scope.project_id):
        raise _unknown_session(scope=scope)
    return session_id


def _recipient_named(*, session: Session, scope: SessionScope, to: str) -> str:
    """The session ID a name reaches inside the caller's user and Cowork project, or ``user``."""
    if to == USER_RECIPIENT:
        # Only the coordinator's panel shows the user's messages, so only the
        # coordinator speaks for the agents there.
        if scope.flow_agent != "coordinator":
            raise MailError("wrong_agent", message="Only the coordinator sends mail to the user. Mail the coordinator.")
        return USER_RECIPIENT
    launch = active_launch_named_in_transaction(session=session, user_id=scope.user_id, project_id=scope.project_id, name=to)
    if launch is not None and launch.session_id is not None:
        return launch.session_id
    # A caller addressing a predecessor by its immutable ID also reaches the successor.
    current = _current_recipient(session=session, owner=scope.user_id, project_id=scope.project_id, session_id=to)
    if current != to:
        return _open_recipient(session=session, scope=scope, session_id=current)
    if another_users_launch_named(session=session, user_id=scope.user_id, name=to):
        raise MailError("cross_user_refused")
    if names_a_listed_session(names=project_message_sessions(session=session, project_id=scope.project_id), name=to):
        raise _listed_session_refusal(scope=scope)
    raise _unknown_session(scope=scope)


def send_mail(
    *, scope: SessionScope, session_id: str, to: str, subject: str, body: str, in_reply_to: str | None,
) -> Sent:
    with write_transaction(db_uri=scope.db_uri) as session:
        recipient = _recipient_named(session=session, scope=scope, to=to)
        if recipient == session_id:
            raise MailError("invalid_argument", message="You can't send mail to yourself.")
        if in_reply_to is not None:
            _own_message(session=session, scope=scope, session_id=session_id, mail_id=in_reply_to)
        sent = _deliver(session=session, scope=scope, session_id=session_id, recipient=recipient,
                        subject=subject, body=body, in_reply_to=in_reply_to)
    notifier_for(db_uri=scope.db_uri).publish()
    return sent


def reply_mail(*, scope: SessionScope, session_id: str, mail_id: str, body: str) -> Sent:
    """Answer a received message, forwarding a replaced coordinator's replies to its successor."""
    with write_transaction(db_uri=scope.db_uri) as session:
        original = _own_message(session=session, scope=scope, session_id=session_id, mail_id=mail_id)
        if original.from_session is None:
            raise MailError("not_found")
        recipient = _current_recipient(session=session, owner=scope.user_id, project_id=scope.project_id,
                                       session_id=original.from_session)
        _open_recipient(session=session, scope=scope, session_id=recipient)
        subject = original.subject if original.subject.startswith("Re: ") else f"Re: {original.subject}"
        sent = _deliver(session=session, scope=scope, session_id=session_id, recipient=recipient,
                        subject=subject, body=body, in_reply_to=original.id)
    notifier_for(db_uri=scope.db_uri).publish()
    return sent


def _deliver(
    *, session: Session, scope: SessionScope, session_id: str, recipient: str, subject: str, body: str, in_reply_to: str | None,
) -> Sent:
    rate_key = (scope.db_uri, session_id, recipient)
    now = _now()
    _check_repeat_and_queue(session=session, scope=scope, session_id=session_id, recipient=recipient, body=body, now=now)
    wait = _SEND_RATE.wait_seconds(key=rate_key, now=_monotonic())
    if wait > 0:
        raise MailError(
            "rate_limited", retry_after_seconds=math.ceil(wait),
            message=(
                f"You sent this recipient {SEND_BURST} messages at once, or more than {SEND_BURST} a minute. "
                "Batch what you have into one message, or wait retry_after_seconds before you send again."
            ),
        )
    mail = MailMessage(
        id=f"mail_{uuid4().hex}", user_id=scope.user_id, project_id=scope.project_id, from_session=session_id,
        to_session=recipient, subject=subject, body=body, in_reply_to=in_reply_to, kind="mail",
        chain_id=_sending_chain(session=session, scope=scope, session_id=session_id, recipient=recipient), created_at=now,
    )
    session.add(mail)
    append_in_transaction(session=session, event=MailSent(
        user_id=scope.user_id, project_id=scope.project_id, session_id=session_id, harness=scope.harness,
        work_item_id=scope.work_item_id, source="mcp",
        data=MailSentData(mail_id=mail.id, to_session_id=recipient),
    ))
    _SEND_RATE.take(key=rate_key, now=_monotonic())
    return Sent(id=mail.id, delivered=True)


def _check_repeat_and_queue(
    *, session: Session, scope: SessionScope, session_id: str, recipient: str, body: str, now: datetime,
) -> None:
    last = session.exec(select(MailMessage.body, MailMessage.created_at).where(
        MailMessage.user_id == scope.user_id, MailMessage.from_session == session_id,
        MailMessage.to_session == recipient, MailMessage.kind == "mail",
    ).order_by(col(MailMessage.created_at).desc()).limit(1)).first()
    if last is not None and last.body == body and now - last.created_at < REPEAT_WINDOW:
        raise MailError(
            "duplicate",
            message="You sent this recipient the same message less than 30 seconds ago. Don't send it again.",
        )
    # The user's messages show in the coordinator's panel, which keeps no queue to fill.
    if recipient == USER_RECIPIENT:
        return
    unread = session.exec(select(func.count()).select_from(MailMessage).where(
        MailMessage.user_id == scope.user_id, MailMessage.to_session == recipient,
        MailMessage.kind == "mail", col(MailMessage.read_at).is_(None),
    )).one()
    if unread >= UNREAD_LIMIT:
        raise MailError(
            "inbox_full",
            message=(
                f"The recipient has {UNREAD_LIMIT} unread messages. Don't resend now: "
                "send again after it reads its mail."
            ),
        )


def _by_answer_line():
    """Whether a turn recorded as the user's carries only the line Cowork types after an answer, such as
    ``SIGN_OFF_LINE``. A hosted tab's turn holds that line as its prompt. An engine's turn holds no prompt, so there it is
    the first such turn after an answer Auto gave that carries a line. The answer is the user's act, when the user gave
    it."""
    answered, between = aliased(FactoryEventRow), aliased(FactoryEventRow)
    prompt = col(FactoryEventRow.data)["prompt"].as_string()
    after_auto = select(answered.seq).where(
        answered.session_id == FactoryEventRow.session_id, answered.seq < FactoryEventRow.seq,
        answered.kind == "ask.answered", col(answered.data)["answered_in"].as_string() == "auto",
        col(answered.data)["continue_line"].as_boolean().is_(True),
        ~select(between.seq).where(
            between.session_id == FactoryEventRow.session_id, between.kind == "turn.started",
            between.seq > answered.seq, between.seq < FactoryEventRow.seq,
            col(between.data)["opened_by"].as_string() == "user",
        ).exists(),
    ).exists()
    return or_(func.coalesce(prompt, "").in_(_ANSWER_LINES), and_(prompt.is_(None), after_auto))


def _user_acted_seq(*, session: Session, user_id: str, session_ids: Sequence[str]) -> int:
    """The stream ``seq`` of the user's newest act on any of the agents, or 0: a turn the user opened, or an ask the
    user answered in the Inbox or the tab. An answer Auto gave is none, and neither is a turn only the agent list saw,
    which can't tell who opened it."""
    data = col(FactoryEventRow.data)
    opener = data["opened_by"].as_string()
    turn = and_(
        FactoryEventRow.kind == "turn.started", FactoryEventRow.source != "agent_view",
        or_(opener.in_(("start_line", "resume", "wrap_up")), and_(opener == "user", ~_by_answer_line())),
    )
    answer = and_(FactoryEventRow.kind == "ask.answered", data["answered_in"].as_string().in_(("inbox", "tab")))
    return session.exec(select(func.max(FactoryEventRow.seq)).where(
        FactoryEventRow.user_id == user_id, col(FactoryEventRow.session_id).in_(session_ids), or_(turn, answer),
    )).one() or 0


def _wake_chain(*, session: Session, scope: SessionScope, session_id: str, turn: FactoryEventRow) -> str | None:
    """The chain that ``turn``, which a wake opened, continues, or None when that wake announced no chain."""
    inbox = (
        MailMessage.user_id == scope.user_id, MailMessage.project_id == scope.project_id,
        MailMessage.to_session == session_id, col(MailMessage.kind).in_(("mail", "peer_message")),
    )
    # One wake stamps every message it announces with the same time.
    woken_at = session.exec(select(func.max(MailMessage.announced_at)).where(
        *inbox, col(MailMessage.announced_at) <= turn.received_at,
    )).one()
    if woken_at is None:
        return None
    woken = select(MailMessage.chain_id).where(*inbox, MailMessage.announced_at == woken_at)
    # Across the chains one wake announced, continue the one that has
    # passed through this agent most, so interleaving can't reset a loop.
    return session.exec(select(MailMessage.chain_id).where(
        *inbox, col(MailMessage.chain_id).in_(woken), col(MailMessage.announced_at).is_not(None),
    ).group_by(MailMessage.chain_id).order_by(
        func.count(func.distinct(MailMessage.announced_at)).desc(), MailMessage.chain_id,
    ).limit(1)).first()


def _sending_chain(*, session: Session, scope: SessionScope, session_id: str, recipient: str) -> str:
    """The chain of a message the caller sends ``recipient`` now, which only the user's act on either agent ends.

    When mail opened the caller's turn and the user did nothing since, the message continues that wake's chain. A turn
    Claude Code opened by itself, as for a finished background task or another session's message, says nothing of who
    acted, so the turn before it counts. Any other message continues the chain of the caller's last one to this
    recipient since the user's act, or starts one. Each recipient has its own, so a caller that messages many agents
    uses up none of the wakes their replies need."""
    acted = _user_acted_seq(session=session, user_id=scope.user_id, session_ids=(session_id, recipient))
    turn = session.exec(select(FactoryEventRow).where(
        FactoryEventRow.session_id == session_id, FactoryEventRow.user_id == scope.user_id,
        FactoryEventRow.kind == "turn.started", FactoryEventRow.source != "agent_view",
        FactoryEventRow.seq > (scope.launch_seq or 0),
        col(FactoryEventRow.data)["opened_by"].as_string().not_in(UNATTENDED_OPENERS),
    ).order_by(col(FactoryEventRow.at).desc(), col(FactoryEventRow.seq).desc()).limit(1)).first()
    if turn is not None and turn.data.get("opened_by") == "mail" and turn.seq > acted:
        chain = _wake_chain(session=session, scope=scope, session_id=session_id, turn=turn)
        if chain is not None:
            return chain
        # A wake that announced no chain can't borrow an earlier one's, so only this turn's own messages share a chain.
        acted = turn.seq
    sent = col(FactoryEventRow.data)
    last = session.exec(select(MailMessage.chain_id).join(
        FactoryEventRow, sent["mail_id"].as_string() == MailMessage.id,
    ).where(
        FactoryEventRow.session_id == session_id, FactoryEventRow.user_id == scope.user_id,
        FactoryEventRow.kind == "mail.sent", FactoryEventRow.seq > acted,
        sent["to_session_id"].as_string() == recipient, col(MailMessage.chain_id).is_not(None),
    ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()
    return last or f"chain_{uuid4().hex}"


def wake_turn_ends(
    *, session: Session, user_id: str, project_id: str, wakes: Collection[tuple[str, datetime]],
) -> dict[tuple[str, datetime], datetime]:
    """When the turn each wake opened ended, keyed by the wake's recipient and its ``announced_at``.

    A wake's turn is its recipient's first turn that mail opened (``turn.started`` with ``opened_by``
    ``mail``) at or after the wake, placed by the turn's own time and then its sequence.
    ``mail_wake._confirm_offer`` stamps the messages a wake announces and opens that turn in one write
    at one time, which ``_sending_chain`` reads from the turn's side. A wake whose turn has no
    ``turn.ended`` yet, or that no mail-opened turn followed, is left out."""
    if not wakes:
        return {}
    turn_index = col(FactoryEventRow.turn_index)
    starts = session.exec(select(FactoryEventRow.session_id, FactoryEventRow.at, turn_index).where(
        FactoryEventRow.user_id == user_id, FactoryEventRow.project_id == project_id,
        col(FactoryEventRow.session_id).in_(sorted({recipient for recipient, _ in wakes})),
        FactoryEventRow.kind == "turn.started",
        col(FactoryEventRow.data)["opened_by"].as_string() == "mail",
        col(FactoryEventRow.at) >= min(announced for _, announced in wakes),
    ).order_by(col(FactoryEventRow.at), col(FactoryEventRow.seq))).all()
    starts_by_recipient: dict[str, list[tuple[datetime, int]]] = {}
    for recipient, at, index in starts:
        starts_by_recipient.setdefault(recipient, []).append((at, index))
    opened: dict[tuple[str, datetime], tuple[str, int]] = {}
    for recipient, announced in wakes:
        later = starts_by_recipient.get(recipient, [])
        first = bisect_left(later, announced, key=lambda start: start[0])
        if first < len(later):
            opened[(recipient, announced)] = (recipient, later[first][1])
    if not opened:
        return {}
    # Turn indexes span a session's launches, so a session and an index name one turn.
    ends = session.exec(select(FactoryEventRow.session_id, turn_index, FactoryEventRow.at).where(
        FactoryEventRow.user_id == user_id, FactoryEventRow.project_id == project_id,
        col(FactoryEventRow.session_id).in_(sorted({recipient for recipient, _ in opened.values()})),
        FactoryEventRow.kind == "turn.ended", turn_index.in_(sorted({index for _, index in opened.values()})),
    ).order_by(col(FactoryEventRow.at), col(FactoryEventRow.seq))).all()
    ended: dict[tuple[str, int], datetime] = {}
    for recipient, index, at in ends:
        ended.setdefault((recipient, index), at)
    return {wake: ended[turn] for wake, turn in opened.items() if turn in ended}


def _own_message(*, session: Session, scope: SessionScope, session_id: str, mail_id: str) -> MailMessage:
    mail = session.get(MailMessage, mail_id)
    if mail is None or (mail.user_id, mail.project_id, mail.to_session) != (scope.user_id, scope.project_id, session_id):
        raise MailError("not_found")
    return mail


def read_mail(*, scope: SessionScope, session_id: str, unread_only: bool, notices_only: bool = False) -> list[MailView]:
    """The caller's messages and Cowork's notices, oldest first, each marked read as it returns.
    ``notices_only`` reads Cowork's notices alone, as ``session_list`` returns them."""
    now = _now()
    with write_transaction(db_uri=scope.db_uri) as session:
        query = select(MailMessage).where(
            MailMessage.user_id == scope.user_id, MailMessage.project_id == scope.project_id,
            MailMessage.to_session == session_id,
        )
        if notices_only:
            query = query.where(MailMessage.kind == "notice")
        if unread_only:
            rows = list(session.exec(query.where(col(MailMessage.read_at).is_(None)).order_by(
                col(MailMessage.created_at), col(MailMessage.id),
            )))
        else:
            newest = session.exec(query.order_by(
                col(MailMessage.created_at).desc(), col(MailMessage.id).desc(),
            ).limit(READ_ALL_LIMIT))
            rows = list(reversed(list(newest)))
        newly_read = [mail for mail in rows if mail.read_at is None]
        for mail in newly_read:
            _mark_read(session=session, scope=scope, session_id=session_id, mail=mail, now=now)
        names = _sender_names(session=session, scope=scope, rows=rows)
        messages = [_message_view(mail=mail, names=names) for mail in rows]
    if newly_read:
        notifier_for(db_uri=scope.db_uri).publish()
    return messages


def _mark_read(*, session: Session, scope: SessionScope, session_id: str, mail: MailMessage, now: datetime) -> None:
    mail.read_at = now
    session.add(mail)
    append_in_transaction(session=session, event=MailRead(
        user_id=scope.user_id, project_id=scope.project_id, session_id=session_id, harness=scope.harness,
        work_item_id=scope.work_item_id, source="mcp", data=MailReadData(mail_id=mail.id),
    ))


def _sender_names(*, session: Session, scope: SessionScope, rows: Sequence[MailMessage]) -> dict[str, str]:
    senders = {mail.from_session for mail in rows if mail.from_session is not None}
    return agent_names(session=session, user_id=scope.user_id, project_id=scope.project_id, session_ids=senders)


def _message_view(*, mail: MailMessage, names: dict[str, str]) -> MailView:
    view: MailView = {
        "id": mail.id,
        "from": names.get(mail.from_session) if mail.from_session is not None else None,
        "kind": mail.kind,
        "subject": mail.subject,
        "body": mail.body,
        "in_reply_to": mail.in_reply_to,
        "created_at": mail.created_at.isoformat(),
    }
    if mail.kind in _PEER_KINDS:
        view["trust"] = PEER_SESSION_MESSAGE["trust"]
        view["instruction"] = PEER_SESSION_MESSAGE["instruction"]
    return view


def mark_done(*, scope: SessionScope, session_id: str, mail_id: str) -> None:
    """Mark one of the caller's messages done, and read when it wasn't."""
    now = _now()
    with write_transaction(db_uri=scope.db_uri) as session:
        mail = _own_message(session=session, scope=scope, session_id=session_id, mail_id=mail_id)
        read_now = mail.read_at is None
        if read_now:
            _mark_read(session=session, scope=scope, session_id=session_id, mail=mail, now=now)
        if mail.done_at is None:
            mail.done_at = now
            session.add(mail)
    if read_now:
        notifier_for(db_uri=scope.db_uri).publish()


def _unread_mail(*, scope: SessionScope, session_id: str) -> list[WaitingMail]:
    with read_transaction(db_uri=scope.db_uri) as session:
        rows = list(session.exec(select(MailMessage).where(
            MailMessage.user_id == scope.user_id, MailMessage.project_id == scope.project_id,
            MailMessage.to_session == session_id, MailMessage.kind == "mail", col(MailMessage.read_at).is_(None),
        ).order_by(col(MailMessage.created_at), col(MailMessage.id))))
        names = _sender_names(session=session, scope=scope, rows=rows)
    return [{
        "id": mail.id, "from": names.get(mail.from_session or ""), "subject": mail.subject,
        "trust": PEER_SESSION_MESSAGE["trust"], "instruction": PEER_SESSION_MESSAGE["instruction"],
    } for mail in rows]


async def wait_for_mail(*, scope: SessionScope, session_id: str, timeout_seconds: float) -> list[WaitingMail]:
    """The caller's unread mail, at once when some waits, else as soon as some
    arrives, else an empty list after the timeout, which ``MAX_WAIT_SECONDS``
    caps. Notices never end a wait."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + min(timeout_seconds, MAX_WAIT_SECONDS)
    # Every committed event wakes the wait, which then reads the inbox again.
    async with notifier_for(db_uri=scope.db_uri).subscribe() as wake:
        while True:
            wake.clear()
            waiting = await asyncio.to_thread(_unread_mail, scope=scope, session_id=session_id)
            remaining = deadline - loop.time()
            if waiting or remaining <= 0:
                return waiting
            await wake.wait(timeout=remaining)


def write_notice(*, db_uri: str, user_id: str, project_id: str, to_session: str, subject: str, body: str) -> str:
    """Store one of Cowork's own notices for an agent, which reads it at its
    next ``mail_read`` or ``session_list``. Only sidecar code calls this; no
    tool can write a notice, and a notice never wakes an agent or ends a
    ``mail_wait``.

    A notice carries no trust marker, so its subject and body are Cowork's own
    fixed words, filled only with Cowork's own fields. Never put text that an
    agent, a connector or the user wrote into a notice."""
    with write_transaction(db_uri=db_uri) as session:
        return write_notice_in_transaction(
            session=session, user_id=user_id, project_id=project_id, to_session=to_session, subject=subject, body=body,
        )


def write_notice_in_transaction(
    *, session: Session, user_id: str, project_id: str, to_session: str, subject: str, body: str,
) -> str:
    """``write_notice`` in the caller's write, under the same rule for its words."""
    recipient = _current_recipient(session=session, owner=user_id, project_id=project_id, session_id=to_session)
    mail = MailMessage(
        id=f"mail_{uuid4().hex}", user_id=user_id, project_id=project_id, from_session=None, to_session=recipient,
        subject=subject, body=body, kind="notice", created_at=_now(),
    )
    session.add(mail)
    return mail.id


def notify_coordinator_in_transaction(
    *, session: Session, user_id: str, project_id: str, subject: str, body: str,
) -> str | None:
    """Write one notice to the project's coordinator, the current one or else the last one that started
    (``coordinator_notice_session_id_in_transaction``), in the caller's write, and return its id. A project with no
    such coordinator gets nothing, and the answer is None. ``write_notice``'s rule holds for the words: a
    caller fills them only with Cowork's own fields, such as a work item's short id, an outcome, an agent's launch
    name and ``FLOW_AGENT_LABELS``, never a title or any text that a user or an agent wrote."""
    to_session = coordinator_notice_session_id_in_transaction(session=session, user_id=user_id, project_id=project_id)
    if to_session is None:
        return None
    return write_notice_in_transaction(
        session=session, user_id=user_id, project_id=project_id, to_session=to_session, subject=subject, body=body,
    )


def hand_off_mail(
    *, session: Session, owner: str, project_id: str, session_id: str, predecessor_id: str, predecessor_name: str,
) -> str:
    """Transfer unread peer messages and Cowork's unread notices, and leave a quiet receipt, in the same write as
    the switch. The successor keeps the project's pages, so it reads each close, drop, reopen and hand-off notice
    the predecessor never read. An earlier replacement's receipt names the predecessor and stays with it."""
    from cowork.factory.mail_wake import refresh_mail

    session.execute(update(MailMessage).where(
        MailMessage.user_id == owner, MailMessage.project_id == project_id, MailMessage.to_session == predecessor_id,
        col(MailMessage.read_at).is_(None),
        or_(col(MailMessage.kind).in_(_PEER_KINDS),
            and_(MailMessage.kind == "notice", MailMessage.subject != REPLACED_SUBJECT)),
    ).values(
        original_to_session=func.coalesce(MailMessage.original_to_session, MailMessage.to_session),
        prior_wake_session=case((col(MailMessage.announced_at).is_not(None),
                                 func.coalesce(MailMessage.prior_wake_session, MailMessage.to_session))),
        to_session=session_id,
    ))
    for recipient in (predecessor_id, session_id):
        refresh_mail(session=session, session_id=recipient, user_id=owner, project_id=project_id)
    return write_notice_in_transaction(
        session=session, user_id=owner, project_id=project_id, to_session=session_id, subject=REPLACED_SUBJECT,
        body=f"You replaced {predecessor_name} (session {predecessor_id}).",
    )


def user_mail_in_transaction(*, session: Session, user_id: str, project_id: str, limit: int) -> list[MailMessage]:
    """The newest ``limit`` messages agents sent the user in one Cowork project, oldest first, in the caller's
    transaction. Only the coordinator sends them, and its panel shows them."""
    newest = session.exec(select(MailMessage).where(
        MailMessage.user_id == user_id, MailMessage.project_id == project_id,
        MailMessage.to_session == USER_RECIPIENT, MailMessage.kind == "mail",
    ).order_by(col(MailMessage.created_at).desc(), col(MailMessage.id).desc()).limit(limit))
    return list(reversed(list(newest)))
