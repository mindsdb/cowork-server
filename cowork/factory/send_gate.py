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
from sqlmodel.sql.expression import Select

from cowork.capability_tokens import SessionScope
from cowork.common.unshown_text import UNSHOWN_CATEGORIES
from cowork.factory.contract import MESSAGE_SESSION_NAME_MAX_CHARS
from cowork.factory.message_sessions import names_a_listed_session, project_message_sessions, recipient_name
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


#: A subagent, or a teammate, which runs in the agent's team and gets a name of its own from Claude Code.
OwnAgent = Literal["subagent", "teammate"]

_ALLOW = SendGateAnswer(decision="allow")
#: The name a teammate has for the agent that leads its team, which Claude Code never takes for a session's own name.
_TEAM_LEAD = "team-lead"
#: The fewest characters of a session's name that Claude Code completes to the whole name.
_NAME_BEGINNING_MIN_CHARS = 3
#: Ends each refusal, since a recipient's name can also be the agent's own subagent's. A message to an agent ID asks
#: nothing here.
_OWN_SUBAGENT = "If you meant your own subagent, use its agent ID."


def _deny(reason: str) -> SendGateAnswer:
    return SendGateAnswer(decision="deny", reason=f"Cowork refused this message: {reason} {_OWN_SUBAGENT}")


def _shown(name: str) -> str:
    """``name`` on one line and cut to a listed name's length, since a session or an agent chose it."""
    line = "".join(" " if unicodedata.category(char) in UNSHOWN_CATEGORIES else char for char in name).strip()
    if len(line) <= MESSAGE_SESSION_NAME_MAX_CHARS:
        return line
    return line[:MESSAGE_SESSION_NAME_MAX_CHARS - 1] + "…"


def _own_agent_names(*, session_id: str) -> Select[tuple[str | None, str | None]]:
    """The names of the subagents and teammates that this session's successful Agent calls started: the one each call
    asked for and the one Claude Code gave."""
    data = col(FactoryEventRow.data)
    return select(data[("input", "name")].as_string(), data["agent_name"].as_string()).where(
        FactoryEventRow.session_id == session_id, FactoryEventRow.kind == "tool.used", FactoryEventRow.source == "hook",
        data["tool_name"].as_string() == "Agent", data["success"].as_boolean().is_(True),
    )


def _reading_as(*, session: Session, names: Select[tuple[str | None, str | None]], to: str) -> list[OwnAgent]:
    """The kind of each agent in ``names`` that Claude Code takes the recipient ``to`` for."""
    wanted = recipient_name(to)
    return ["teammate" if given is not None else "subagent" for asked, given in session.exec(names)
            if any(name is not None and recipient_name(name) == wanted for name in (asked, given))]


def _may_name_own_agent(*, session: Session, session_id: str, to: str) -> bool:
    """Whether a message to ``to`` may be meant for a subagent or a teammate of this session. A teammate ends with the
    session's process. A subagent, whose call has no ``agent_name``, can keep its name past a relaunch."""
    launched = select(func.max(FactoryEventRow.seq)).where(
        FactoryEventRow.session_id == session_id, FactoryEventRow.kind == "session.launching",
    ).scalar_subquery()
    return bool(_reading_as(session=session, to=to, names=_own_agent_names(session_id=session_id).where(
        or_(col(FactoryEventRow.data)["agent_name"].as_string().is_(None), FactoryEventRow.seq > launched),
    )))


def _current_agent_names(*, session_id: str) -> Select[tuple[str | None, str | None]]:
    """``_own_agent_names`` since the session's process or its conversation last started. Claude Code can forget a name at
    each of those starts, and the name can then reach a session on this computer."""
    started = select(func.max(FactoryEventRow.seq)).where(
        FactoryEventRow.session_id == session_id,
        col(FactoryEventRow.kind).in_(("session.launching", "session.started", "conversation.started")),
    ).scalar_subquery()
    data = col(FactoryEventRow.data)
    return _own_agent_names(session_id=session_id).where(
        FactoryEventRow.seq > started,
        # A late hook of a process that exited or of a conversation that ended is stored with one of these marks.
        data["after_process_exit"].as_boolean().is_(None), data["after_conversation_end"].as_boolean().is_(None),
    )


def _taken_off_the_list(*, session: Session, scope: SessionScope, session_id: str, to: str) -> str | None:
    """The name of a session that this agent messaged, whose name begins with ``to``, and that the user took off the
    Project's list since; None when there is none. When no agent or session has the name ``to`` itself, Claude Code
    takes it for the beginning of the name of a session that the conversation already messaged."""
    beginning = recipient_name(to)
    if len(beginning) < _NAME_BEGINNING_MIN_CHARS:
        return None
    listed = project_message_sessions(session=session, project_id=scope.project_id)
    messaged = session.exec(select(FactorySessionSendDecision.target_name).where(
        FactorySessionSendDecision.session_id == session_id,
    ).distinct().order_by(FactorySessionSendDecision.target_name))
    return next((name for name in messaged if recipient_name(name).startswith(beginning)
                 and not names_a_listed_session(names=listed, name=name)), None)


def _without_a_session(*, session: Session, scope: SessionScope, session_id: str, to: str) -> SendGateAnswer:
    """The answer for a recipient that no live session has as its name.

    Claude Code keeps a subagent's name after the subagent ends, and reads it before any session's. A teammate's name
    goes when the teammate ends, and ``team-lead`` names the lead only in a session with a team, which its first
    teammate starts. After that, either can be the beginning of a session's name (``_taken_off_the_list``)."""
    current = _current_agent_names(session_id=session_id)
    if to == _TEAM_LEAD:
        reaches_own = any(given is not None for _, given in session.exec(current))
        may_be_own = True
    else:
        agents = _reading_as(session=session, to=to, names=current)
        reaches_own, may_be_own = "subagent" in agents, bool(agents)
    if reaches_own:
        return _ALLOW
    if not may_be_own:
        return _deny(
            f"no Claude Code session named {_shown(to)} is running on this computer. If you meant a running "
            "session, use its full name, which ListAgents or the user can give you. Agents can message only the "
            'sessions the user lists in Project settings, under Factory, in "Claude Code sessions".'
        )
    removed = _taken_off_the_list(session=session, scope=scope, session_id=session_id, to=to)
    if removed is None:
        return _ALLOW
    return _deny(f"it could reach {_shown(removed)}, which isn't on this project's list of Claude Code sessions any more.")


def _hosted_refusal(*, scope: SessionScope, hosted: FactoryEventRow, name: str) -> SendGateAnswer:
    """The refusal of a message to the Claude Code session ``name`` of a Cowork agent, whose open launch is
    ``hosted``."""
    if hosted.project_id != scope.project_id:
        return _deny(f"{_shown(name)} is an agent of another Cowork project.")
    # mail_send takes the launch's name, and not one the user gave the agent's Claude Code session.
    agent = hosted.data["name"]
    if agent == name:
        return _deny(f"{_shown(name)} is a Cowork agent. Use mail_send to message it.")
    return _deny(f"{_shown(name)} is the Cowork agent {_shown(agent)}. Use mail_send to message {_shown(agent)}.")


def _decide(*, session: Session, scope: SessionScope, session_id: str, request: SendGateRequest) -> SendGateAnswer:
    target = request.target
    if target is None:
        return _without_a_session(session=session, scope=scope, session_id=session_id, to=request.to)
    # A Cowork agent's tab is a Claude Code session too, and the user can rename it to a listed name.
    hosted = hosting_launch_in_transaction(
        session=session, harness_session_id=target.session_id, name=target.name, socket=target.socket,
    )
    if hosted is not None:
        return _hosted_refusal(scope=scope, hosted=hosted, name=target.name)
    listed = project_message_sessions(session=session, project_id=scope.project_id)
    if names_a_listed_session(names=listed, name=target.name):
        return SendGateAnswer(
            decision="allow", own_agent=_may_name_own_agent(session=session, session_id=session_id, to=request.to),
        )
    return _deny(
        f"{_shown(target.name)} isn't on this project's list of Claude Code sessions its agents can message. The user "
        'can add it in Project settings, under Factory, in "Claude Code sessions".'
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
