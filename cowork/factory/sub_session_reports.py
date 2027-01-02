"""A sub-session's report to the agent it was started from, when the person presses "Report to {agent}".

The press gives the sub-session one line that asks for the report. A hosted agent's line goes through desktop main's
queue as a send record (``send_records.write_send_record``), a Codex · MindsHub agent's through Code, and an Anton
agent's as a turn of its chat. Each press is a ``sub_session.report_asked`` event, so the session's row says when the
report was asked for and when it arrived (``session_state.SubSessionReport``). The one report it asked for may wake a
parent that runs in Bypass permissions (``mail_wake._asked_report``): the first message of the turn the line opens. A
``sub_session.report_line`` event says when the line went to the agent, or that it never will, which takes the press
back.

The report goes to the parent's Messages. Once the parent's run is closed it goes to the sub-session's own section of
the findings page, and never to the stage's next agent.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Literal

from sqlmodel import Session

from cowork.factory import events
from cowork.factory.ask_answers import AskError
from cowork.factory.engine_kept_line import desktop_engine, give_line, refuse_blocked
from cowork.factory.engine_plan_go import sender_lock
from cowork.factory.event_stream import append_in_transaction
from cowork.factory.notifier import notifier_for
from cowork.factory.session_launches import (
    active_launch_in_transaction, agent_names, last_launch_state_in_transaction, stored_projection,
)
from cowork.factory.session_state import SessionProjection
from cowork.factory.write_path import read_transaction, write_transaction

if TYPE_CHECKING:
    from cowork.factory.anton_ticket_line import Delivery

logger = logging.getLogger(__name__)

_ASKS = "what you found, what you changed with its folder and each commit, and what is still open"


def _line(*, row: SessionProjection, parent_name: str | None) -> str:
    assert row.sub_session is not None
    parent = row.sub_session.parent_title
    if parent_name is None:
        return (f"{parent} has ended. Write your report in your own section of the work item's "
                f"findings page now: {_ASKS}. Then say that you did.")
    return (f"Send {parent} your report now, in one message to {parent_name} with mail_send: {_ASKS}. If {parent} no "
            "longer takes mail, write it in your own section of the work item's findings page and say so.")


def ask_for_report_in_transaction(*, session: Session, owner: str, session_id: str) -> str | None:
    """Record the person's press on their sub-session and return the line that asks for its report. None when the
    session is no open sub-session of theirs."""
    row = stored_projection(session=session, session_id=session_id)
    launch = active_launch_in_transaction(session=session, session_id=session_id)
    if row is None or row.sub_session is None or launch is None or launch.user_id != owner:
        return None
    parent_id = row.sub_session.parent_session_id
    name = None
    if active_launch_in_transaction(session=session, session_id=parent_id) is not None:
        name = agent_names(
            session=session, user_id=owner, project_id=launch.project_id, session_ids=[parent_id],
        ).get(parent_id)
    line = _line(row=row, parent_name=name)
    append_in_transaction(session=session, event=events.SubSessionReportAsked(
        user_id=owner, project_id=launch.project_id, session_id=session_id, harness=row.harness,
        work_item_id=row.work_item_id,
        data=events.SubSessionReportAskedData(to="parent" if name is not None else "findings", line=line),
    ))
    return line


def report_line_moved_in_transaction(*, session: Session, session_id: str, state: Literal["given", "dropped"]) -> None:
    """Record that the line of the latest press went to the sub-session, or that it never will, so the exception its
    report gets starts with the line's turn or ends with the line (``session_state.ReportAsk``)."""
    row = stored_projection(session=session, session_id=session_id)
    launch = last_launch_state_in_transaction(session=session, session_id=session_id)
    if row is None or row.report_ask is None or launch is None:
        return
    append_in_transaction(session=session, event=events.SubSessionReportLine(
        user_id=launch[0].user_id, project_id=launch[0].project_id, session_id=session_id, harness=row.harness,
        work_item_id=row.work_item_id, data=events.SubSessionReportLineData(state=state),
    ))


def _line_moved(*, db_uri: str, session_id: str, state: Literal["given", "dropped"]) -> None:
    with write_transaction(db_uri=db_uri) as session:
        report_line_moved_in_transaction(session=session, session_id=session_id, state=state)
    notifier_for(db_uri=db_uri).publish()


def _refused(reason: str) -> AskError:
    return AskError(status_code=409, body={"reason": reason})


def _ask(*, db_uri: str, owner: str, session_id: str) -> tuple[str, SessionProjection]:
    with write_transaction(db_uri=db_uri) as session:
        row = stored_projection(session=session, session_id=session_id)
        if row is not None and row.harness == "codex_engine":
            refuse_blocked(db=session, session_id=session_id)
        elif row is not None and row.harness != "anton":
            raise _refused("harness_not_supported")
        elif row is not None and (row.stop_attempt is not None or row.state == "stopped"):
            raise _refused("agent_stopped")
        line = ask_for_report_in_transaction(session=session, owner=owner, session_id=session_id)
        if row is None or line is None:
            raise AskError(status_code=404, body={"reason": "unknown_session"})
    notifier_for(db_uri=db_uri).publish()
    return line, row


def _anton_delivery(*, db_uri: str, session_id: str, line: str, launch_seq: int) -> Delivery | None:
    """The line while the chat's agent still runs the launch the person pressed on, and no Stop holds it."""
    from cowork.factory.anton_events import read_anton_launch
    from cowork.factory.anton_ticket_line import Delivery

    with read_transaction(db_uri=db_uri) as session:
        launch = read_anton_launch(db=session, db_uri=db_uri, session_id=session_id)
        row = stored_projection(session=session, session_id=session_id)
    if (launch is None or launch.launch_seq != launch_seq or row is None or row.stop_attempt is not None
            or row.state == "stopped"):
        return None
    return Delivery(session_id=session_id, line=line, launch_seq=launch_seq, model=row.pick.model, effort=row.pick.effort)


async def _send_to_chat(*, db_uri: str, session_id: str, line: str, launch_seq: int,
                        agent_warmup: asyncio.Task | None) -> None:
    # Every agent's send records load this module, so only an Anton report loads the chat's code.
    from cowork.factory.anton_ticket_line import send_when_free

    given = False

    def read() -> Delivery | None:
        # Read again before each try, so a try that failed gave the chat nothing.
        nonlocal given
        given = False
        return _anton_delivery(db_uri=db_uri, session_id=session_id, line=line, launch_seq=launch_seq)

    def starting() -> None:
        nonlocal given
        _line_moved(db_uri=db_uri, session_id=session_id, state="given")
        given = True

    try:
        if not await send_when_free(read=read, settle=lambda _: False, agent_warmup=agent_warmup, starting=starting):
            given = False
    except Exception:
        logger.exception("Could not ask an Anton sub-session for its report", extra={"session_id": session_id})
        given = False
    if not given:
        logger.warning("An Anton sub-session wasn't asked for its report", extra={"session_id": session_id})
        await asyncio.to_thread(_line_moved, db_uri=db_uri, session_id=session_id, state="dropped")


#: The sends that wait for their chat. The event loop keeps only a weak reference to a task.
_sending: set[asyncio.Task] = set()


async def ask_for_report(*, db_uri: str, owner: str, session_id: str, agent_warmup: asyncio.Task | None) -> None:
    """Ask a Codex · MindsHub or Anton sub-session for its report. Raises ``AskError`` with the route's refusal."""
    line, row = await asyncio.to_thread(_ask, db_uri=db_uri, owner=owner, session_id=session_id)
    if row.harness == "codex_engine":
        await asyncio.to_thread(_give_engine, db_uri=db_uri, session_id=session_id, line=line)
        return
    assert row.launch_seq is not None
    task = asyncio.create_task(_send_to_chat(
        db_uri=db_uri, session_id=session_id, line=line, launch_seq=row.launch_seq, agent_warmup=agent_warmup,
    ))
    _sending.add(task)
    task.add_done_callback(_sending.discard)


def _give_engine(*, db_uri: str, session_id: str, line: str) -> None:
    def still_waits() -> bool:
        with read_transaction(db_uri=db_uri) as session:
            refuse_blocked(db=session, session_id=session_id)
        return True

    taken = False
    with sender_lock(session_id):
        # Before the send, since the line's turn can start before Code answers.
        _line_moved(db_uri=db_uri, session_id=session_id, state="given")
        try:
            service, credentials = desktop_engine(db_uri=db_uri)
            taken = give_line(
                service=service, session_id=session_id, text=line, credentials=credentials, still_waits=still_waits,
            )
        finally:
            if not taken:
                _line_moved(db_uri=db_uri, session_id=session_id, state="dropped")
