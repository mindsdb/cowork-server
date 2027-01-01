"""The question an agent ends its turn on in its reply, and whether the agent waits on the person for the answer.

An agent should ask with its ask tool, which opens an ask. One that only writes its question in its reply ends its turn
and sits Idle, so nothing in the Inbox says that it waits. Each harness's adapter keeps the question on its
``turn.ended`` (``last_question``), the agent's projection holds it until the next turn, and the snapshot shows it once
the agent waited (``inbox_watch.IDLE_WAIT``) and nothing else says what the agent needs (``reply_wait``).
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from pydantic import AwareDatetime, BaseModel

from cowork.coding.redaction import redact_text

if TYPE_CHECKING:
    from sqlmodel import Session

    from cowork.factory.session_state import SessionProjection

#: The most of a question's paragraph that an event and the snapshot keep. A longer one keeps its end, where the
#: question usually is, and says that it was cut.
QUESTION_MAX_CHARS = 1_000
_FENCE = re.compile(r"^[ \t]*(```|~~~).*?(?:^[ \t]*\1[^\n]*$|\Z)", re.MULTILINE | re.DOTALL)
#: What can hold a question mark that asks nothing: inline code and a URL's query.
_NOT_PROSE = re.compile(r"`[^`\n]*`|\bhttps?://\S+")
_QUESTION_MARKS = ("?", "？")


class ReplyQuestion(BaseModel):
    """The last paragraph of a reply that asks something, as the agent wrote it, with secrets redacted."""

    text: str
    cut: bool = False


class ReplyWait(BaseModel):
    """An agent that waits for the person's reply. Mirrored in cowork's ``InboxAgent``
    (src/renderer/cowork/factory/inbox/inboxModel.ts)."""

    question: str
    #: Only the end of a long question is here, so the window offers the whole reply.
    cut: bool
    #: The turn that asked.
    turn_index: int | None
    since: AwareDatetime


def last_question(reply: str | None) -> ReplyQuestion | None:
    """The last paragraph of ``reply`` when it holds a question mark, or None. Call it on the whole reply, before the
    event's own bound cuts its end."""
    if not reply:
        return None
    # A quoted line repeats someone else's words.
    prose = "\n".join(line for line in _FENCE.sub("", reply).splitlines() if not line.lstrip().startswith(">"))
    paragraphs = [part.strip() for part in re.split(r"\n[ \t]*\n", prose) if part.strip()]
    if not paragraphs or not any(mark in _NOT_PROSE.sub("", paragraphs[-1]) for mark in _QUESTION_MARKS):
        return None
    text = redact_text(paragraphs[-1])
    cut = len(text) > QUESTION_MAX_CHARS
    return ReplyQuestion(text=text[-QUESTION_MAX_CHARS:] if cut else text, cut=cut)


def reply_wait(*, session: Session, agent: SessionProjection) -> ReplyWait | None:
    """What ``agent`` waits for a reply to, or None while it doesn't wait or something else already says
    what it needs: an ask that holds it, a hand-off, text of Cowork's on its way to it, or a wakeup of its own. A
    question the agent asked with its tool and that was cut off (``kept_ask``) hides nothing. A sub-session, which the
    window shows as needing the person between its turns, and an agent of no work item never show one."""
    from cowork.factory.agent_rest import texts_on_their_way
    from cowork.factory.ask_broker import open_waits
    from cowork.factory.inbox_new import holds_hand_off, waits_for_nothing

    question, since = agent.reply_question, agent.reply_waits_since
    if (question is None or since is None or agent.state != "idle" or agent.pending_wakeups
            or agent.work_item_id is None or agent.flow_agent == "sub_session"):
        return None
    if (open_waits(session=session, session_id=agent.session_id)
            or holds_hand_off(session=session, session_id=agent.session_id)
            or waits_for_nothing(session=session, session_id=agent.session_id, work_item_id=agent.work_item_id)
            or texts_on_their_way(session=session, agents=[agent])):
        return None
    return ReplyWait(question=question.text, cut=question.cut, turn_index=agent.turn_index, since=since)


def agents_waiting_for_reply(*, session: Session, owner: str) -> dict[str, ReplyWait]:
    """``reply_wait`` of each of ``owner``'s agents that has one, by its session."""
    from sqlmodel import col, select

    from cowork.factory.models import FactorySessionRow
    from cowork.factory.session_state import SessionProjection

    idle = session.exec(select(FactorySessionRow).where(
        FactorySessionRow.user_id == owner,
        col(FactorySessionRow.projection)["state"].as_string() == "idle",
        col(FactorySessionRow.projection)["reply_waits_since"].as_string().is_not(None),
    )).all()
    return {
        row.session_id: wait for row in idle
        if (wait := reply_wait(session=session, agent=SessionProjection.model_validate(row.projection)))
    }


def items_waiting_for_reply(*, session: Session, owner: str) -> set[str]:
    """The work items of ``owner``'s agents that wait for a reply."""
    from sqlmodel import col, select

    from cowork.factory.models import FactorySessionRow

    waits = agents_waiting_for_reply(session=session, owner=owner)
    return set(session.exec(select(col(FactorySessionRow.projection)["work_item_id"].as_string()).where(
        col(FactorySessionRow.session_id).in_(list(waits)),
    ))) if waits else set()
