"""Whether a Claude Code agent's SendMessage call may go to the session it names.

The desktop's hook on the call finds the Claude Code session on this computer that the agent's recipient reaches, and
asks here (``credentials.SEND_GATE_PATH``) before Claude Code sends anything. The agent's Project and session come from
the hook's token, never from the body. The Project's list (``cowork.factory.message_sessions``) is read at each call,
so a name the user adds or removes counts at the running agent's next message.

An allowed send to a listed session is stored under the call's id (``FactorySessionSendDecision``). The hook after the
call reads it for the message's record.
"""

import unicodedata
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, StringConstraints
from sqlalchemy import func, or_
from sqlmodel import Session, col, select
from sqlmodel.sql.expression import SelectOfScalar

from cowork.capability_tokens import SessionScope
from cowork.factory.contract import MESSAGE_SESSION_NAME_MAX_CHARS
from cowork.factory.message_sessions import UNSHOWN_CATEGORIES, names_a_listed_session, project_message_sessions
from cowork.factory.models import FactoryEventRow, FactorySessionSendDecision
from cowork.factory.session_launches import hosting_launch_in_transaction
from cowork.factory.write_path import read_transaction, write_transaction

_ID_MAX_CHARS = 255
_TARGET_NAME_MAX_CHARS = 255

IdText = Annotated[str, StringConstraints(min_length=1, max_length=_ID_MAX_CHARS)]
NonEmptyText = Annotated[str, StringConstraints(min_length=1)]


class SendTarget(BaseModel):
    """The live Claude Code session on this computer that the recipient reaches, as the desktop read it."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    name: NonEmptyText
    session_id: IdText
    #: The path of the session's socket, which a ``uds:`` address names.
    socket: IdText


class SendGateRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    tool_use_id: IdText
    #: The recipient as the agent wrote it.
    to: NonEmptyText
    #: None when the recipient reaches no live session.
    target: SendTarget | None


class SendGateAnswer(BaseModel):
    model_config = ConfigDict(frozen=True)

    decision: Literal["allow", "deny"]
    #: What the agent reads on a deny; "" on an allow.
    reason: str = ""
    #: The recipient is also a name of the agent's own subagent or teammate, which may be the one it means, so the
    #: desktop never turns an allowed recipient into the session's address.
    own_agent: bool = False


_ALLOW = SendGateAnswer(decision="allow")


def _deny(reason: str) -> SendGateAnswer:
    return SendGateAnswer(decision="deny", reason=f"Cowork refused this message: {reason}")


def _shown(name: str) -> str:
    """``name`` on one line and cut to a listed name's length, since a session or an agent chose it."""
    line = "".join(" " if unicodedata.category(char) in UNSHOWN_CATEGORIES else char for char in name).strip()
    if len(line) <= MESSAGE_SESSION_NAME_MAX_CHARS:
        return line
    return line[:MESSAGE_SESSION_NAME_MAX_CHARS - 1] + "…"


def _own_agent_names(*, session_id: str, to: str) -> SelectOfScalar[int]:
    """The successful Agent calls of this session that started a subagent or a teammate named exactly ``to``, by the
    name the call asked for or the one Claude Code gave."""
    data = col(FactoryEventRow.data)
    return select(FactoryEventRow.seq).where(
        FactoryEventRow.session_id == session_id, FactoryEventRow.kind == "tool.used", FactoryEventRow.source == "hook",
        data["tool_name"].as_string() == "Agent", data["success"].as_boolean().is_(True),
        or_(data[("input", "name")].as_string() == to, data["agent_name"].as_string() == to),
    ).limit(1)


def _may_name_own_agent(*, session: Session, session_id: str, to: str) -> bool:
    """Whether a message to ``to`` may be meant for a subagent or a teammate of this session. A teammate ends with the
    session's process. A subagent, whose call has no ``agent_name``, can keep its name past a relaunch."""
    launched = select(func.max(FactoryEventRow.seq)).where(
        FactoryEventRow.session_id == session_id, FactoryEventRow.kind == "session.launching",
    ).scalar_subquery()
    return session.exec(_own_agent_names(session_id=session_id, to=to).where(
        or_(col(FactoryEventRow.data)["agent_name"].as_string().is_(None), FactoryEventRow.seq > launched),
    )).first() is not None


def _names_own_agent(*, session: Session, session_id: str, to: str) -> bool:
    """Whether this session started a subagent or a teammate named ``to`` since its process or its conversation last
    started. Claude Code can forget a name at each of those starts, and the name can then reach a session on this
    computer."""
    started = select(func.max(FactoryEventRow.seq)).where(
        FactoryEventRow.session_id == session_id,
        col(FactoryEventRow.kind).in_(("session.launching", "session.started", "conversation.started")),
    ).scalar_subquery()
    data = col(FactoryEventRow.data)
    return session.exec(_own_agent_names(session_id=session_id, to=to).where(
        FactoryEventRow.seq > started,
        # A late hook of the process or conversation before that start is stored after it, with one of these marks.
        data["after_process_exit"].as_boolean().is_(None), data["after_conversation_end"].as_boolean().is_(None),
    )).first() is not None


def _decide(*, session: Session, scope: SessionScope, session_id: str, request: SendGateRequest) -> SendGateAnswer:
    target = request.target
    if target is None:
        if _names_own_agent(session=session, session_id=session_id, to=request.to):
            return _ALLOW
        return _deny(
            f"no Claude Code session named {_shown(request.to)} is running on this computer. Agents can message only "
            'the sessions the user lists in Project settings, under Factory, in "Claude Code sessions". To message '
            "your own subagent, use its agent ID."
        )
    # A Cowork agent's tab is a Claude Code session too, and the user can rename it to a listed name.
    hosted = hosting_launch_in_transaction(session=session, harness_session_id=target.session_id)
    if hosted is not None and hosted.project_id == scope.project_id:
        return _deny(f"{_shown(target.name)} is a Cowork agent. Use mail_send to message it.")
    if hosted is not None:
        return _deny(f"{_shown(target.name)} is an agent of another Cowork project.")
    listed = project_message_sessions(session=session, project_id=scope.project_id)
    if names_a_listed_session(names=listed, name=target.name):
        return SendGateAnswer(
            decision="allow", own_agent=_may_name_own_agent(session=session, session_id=session_id, to=request.to),
        )
    return _deny(
        f"{_shown(target.name)} isn't on this project's list of Claude Code sessions its agents can message. The user "
        'can add it in Project settings, under Factory, in "Claude Code sessions". If you meant your own subagent, use '
        "its agent ID."
    )


def decide_send(*, scope: SessionScope, session_id: str, request: SendGateRequest) -> SendGateAnswer:
    """The answer to one SendMessage call of the Claude Code agent ``session_id``. An allowed send to a listed session
    is stored before it is answered, and the same call asked again stores the same row."""
    with read_transaction(db_uri=scope.db_uri) as session:
        answer = _decide(session=session, scope=scope, session_id=session_id, request=request)
    if answer.decision == "allow" and request.target is not None:
        with write_transaction(db_uri=scope.db_uri) as session:
            session.merge(FactorySessionSendDecision(
                session_id=session_id, tool_use_id=request.tool_use_id,
                target_name=request.target.name[:_TARGET_NAME_MAX_CHARS], target_socket=request.target.socket,
            ))
    return answer
