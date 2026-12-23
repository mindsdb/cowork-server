"""What a Claude Code agent's messages to sessions Cowork doesn't host leave in the Project's mail, and what tells such
a session's own words from the user's.

Claude Code delivers these messages itself. Cowork learns that one went from the hook after the SendMessage call
(``record_send``), and what became of it from Claude Code's later delivery notices (``apply_delivery_notice``). Each
message is one ``peer_message`` row from the agent to ``mail.outside_recipient`` of the session's name. No wait, wake,
unread count or chain reads that recipient, since it is no agent's session.

Claude Code puts a message from another session, and its own notices about one, to the agent as a prompt, and fires
the same hook as for a prompt the user types. ``reads_as_peer_prompt`` tells them apart by how they start.
"""

import hashlib
import json
import logging
import re
from datetime import datetime

from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError
from sqlmodel import Session, col, select

from cowork.capability_tokens import SessionScope
from cowork.factory.credentials import SEND_GATE_PATH
from cowork.factory.event_stream import append_in_transaction
from cowork.factory.events import SecurityDenied, SecurityDeniedData
from cowork.factory.hook_inputs import PostToolUse
from cowork.factory.mail import MAIL_BODY_MAX_CHARS, MAIL_SUBJECT_MAX_CHARS, outside_recipient
from cowork.factory.models import FactorySessionSendDecision, MailDelivery, MailMessage

logger = logging.getLogger(__name__)

_SEND_TOOL = "SendMessage"
#: The ``security.denied`` reason of a message that reached a session with no allow of the send gate behind it.
SEND_NOT_CHECKED = "send_not_checked"

_DELIVERY_NOTICE = "[Cross-session delivery notice]"
#: How Claude Code 2.1.355 starts the prompts it writes for another session: the session's message, what became of a
#: message this session sent, and the idle notice it asked for.
_PEER_PROMPT_STARTS = ("<cross-session-message from=", _DELIVERY_NOTICE, "[Cross-session idle notice]")
_NOTICE_MSG_IDS = re.compile(r"msg_ids?: ([^);]+)")
#: What a notice says of a message, from Claude Code 2.1.355's own texts. ``released`` is the word its held notice
#: promises for a later one.
_SENT = ("has now been given", "has now accepted", "accepted after all", "delivered after all", "released")
_HELD = ("held by",)
#: The advice of a notice that groups several messages, whatever became of each. It can follow "held by".
_UNSENT = "treat them as unsent"
_NOT_DELIVERED = (_UNSENT, "denied", "refused", "declined", "dropped", "expired", "before expiry", "not delivered")
_UNKNOWN = "not known whether"


class _SendInput(BaseModel):
    model_config = ConfigDict(frozen=True)

    to: str = ""
    summary: str | None = None
    message: JsonValue = ""


class _SendResponse(BaseModel):
    """Claude Code's answer to a SendMessage call. Only a message it handed to another session's inbox has a ``msg_id``
    and no ``routing``: a teammate's has both, and a subagent's or an idle subscription's has no ``msg_id``."""

    model_config = ConfigDict(frozen=True)

    success: bool = False
    msg_id: str | None = None
    routing: JsonValue = None

    def reached_another_session(self) -> bool:
        return self.success and bool(self.msg_id) and "routing" not in self.model_fields_set


def _mail_id(*, session_id: str, tool_use_id: str) -> str:
    call = json.dumps([session_id, tool_use_id], separators=(",", ":"))
    return f"mail_{hashlib.sha256(call.encode()).hexdigest()[:32]}"


def record_send(*, db: Session, scope: SessionScope, session_id: str, payload: PostToolUse, at: datetime) -> None:
    """Record the message the finished SendMessage call ``payload`` handed to a session Cowork doesn't host, in the
    transaction that stored the call's ``tool.used``. Every other call records nothing.

    The session's name is the one the send gate allowed for this call, and the call must have gone to that name or to
    that session's socket. With no allow, as when the gate never ran, or with another recipient, as when another hook
    changed it after the gate's answer, no name is known to be right, so the send leaves a ``security.denied`` event."""
    if payload.tool_name != _SEND_TOOL or not isinstance(payload.tool_response, dict):
        return
    try:
        response = _SendResponse.model_validate(payload.tool_response)
        sent = _SendInput.model_validate(payload.tool_input)
    except ValidationError:
        # The error's input holds the message.
        logger.warning("Could not read a SendMessage call's shape, so its message has no record")
        return
    if not response.reached_another_session():
        return
    decision = db.get(FactorySessionSendDecision, (session_id, payload.tool_use_id))
    if decision is None or sent.to not in (decision.target_name, f"uds:{decision.target_socket}"):
        append_in_transaction(session=db, event=SecurityDenied(
            user_id=scope.user_id, project_id=scope.project_id, session_id=session_id, work_item_id=scope.work_item_id,
            harness=scope.harness, source="sidecar", at=at,
            data=SecurityDeniedData(route=SEND_GATE_PATH, reason=SEND_NOT_CHECKED),
        ))
        return
    body = sent.message if isinstance(sent.message, str) else json.dumps(sent.message, ensure_ascii=False)
    first_line = next((line.strip() for line in body.splitlines() if line.strip()), "")
    db.add(MailMessage(
        id=_mail_id(session_id=session_id, tool_use_id=payload.tool_use_id), user_id=scope.user_id,
        project_id=scope.project_id, from_session=session_id, to_session=outside_recipient(name=decision.target_name),
        subject=((sent.summary or "").strip() or first_line)[:MAIL_SUBJECT_MAX_CHARS], body=body[:MAIL_BODY_MAX_CHARS],
        kind="peer_message", created_at=at, peer_msg_id=response.msg_id, delivery="sent",
    ))


def reads_as_peer_prompt(prompt: str) -> bool:
    """Whether ``prompt`` starts as the prompts Claude Code writes for another session do. A user can type or paste the
    same text, which only the window's own receipt shows (``prompt_origins.typed_in_window``)."""
    return prompt.lstrip().startswith(_PEER_PROMPT_STARTS)


def _noticed_delivery(notice: str) -> MailDelivery | None:
    text = notice.lower()
    if _UNKNOWN in text:
        return None
    if any(words in text for words in _SENT):
        return "sent"
    if _UNSENT in text:
        return "not_delivered"
    # A held notice also says that the message isn't delivered yet and that it can expire, after it names the message.
    if any(words in text.partition("(recipient:")[0] for words in _HELD):
        return "held"
    return "not_delivered" if any(words in text for words in _NOT_DELIVERED) else None


def apply_delivery_notice(*, db: Session, scope: SessionScope, session_id: str, prompt: str) -> None:
    """Keep what the delivery notice ``prompt`` says of the messages it names, on this agent's own records of them. Any
    other prompt, and a notice that says nothing certain, changes nothing."""
    notice = prompt.lstrip()
    if not notice.startswith(_DELIVERY_NOTICE):
        return
    delivery = _noticed_delivery(notice)
    if delivery is None:
        logger.warning("A cross-session delivery notice named no outcome Cowork knows")
        return
    named = {msg_id for ids in _NOTICE_MSG_IDS.findall(notice) for msg_id in re.split(r"[,\s]+", ids) if msg_id}
    for mail in db.exec(select(MailMessage).where(
        MailMessage.user_id == scope.user_id, MailMessage.project_id == scope.project_id,
        MailMessage.from_session == session_id, MailMessage.kind == "peer_message",
        col(MailMessage.peer_msg_id).in_(named),
    )).all():
        mail.delivery = delivery
