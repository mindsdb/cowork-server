"""End an agent for good, and what End agent's confirm reads first.

Only the user ends an agent. Desktop main posts the end after the user's yes
on End agent's confirm (``launch_routes``). An agent's own ``session_close``
opens that same confirm in the Inbox as a ``session_close`` ask, which the
end answers, or which the user's Cancel answers with ``keep_running``.

The confirm's ``open_asks``, and ``session_close``'s, list the asks End
withdraws: the agent's open asks that ``ask_broker.withdrawable`` lets go with
it. The end answers the agent's own ``session_close`` request instead, and
every other ask outlives the agent.
"""

import asyncio
import logging
from concurrent.futures import Future
from contextlib import ExitStack
from functools import partial
from datetime import UTC, datetime
from uuid import uuid4

from pydantic import BaseModel, Field, NonNegativeInt
from sqlmodel import Session, col, select

from cowork.capability_tokens import SessionScope
from cowork.coding.service import get_coding_service
from cowork.coding.skill_runtime import remove_skill_snapshot
from cowork.common.paths import desktop_coding_root
from cowork.common.logger import log_context
from cowork.factory.ask_answers import hook_question_texts
from cowork.factory.ask_broker import (
    get_ask_broker, open_session_asks, reopen_launch_ask, settle_in_transaction, withdraw_for_session_event, withdrawable,
)
from cowork.factory.ask_records import Ask, AskKind, DraftPr, draft_pr_of, linear_kind_of
from cowork.factory.contract import HOSTED_HARNESSES, SessionCloseEnd, session_key
from cowork.factory.event_stream import append_in_transaction
from cowork.factory.events import CLOSE_END_REASON, END_AGENT_REASON, ReasonData, SessionEnded
from cowork.factory.library import publish_auto_log
from cowork.factory.linear_contracts import LinearWriteKind
from cowork.factory.models import AskRow, FactoryHostedTab, FactoryLaunchCancellation, FactorySessionRow
from cowork.factory.notifier import notifier_for
from cowork.factory.records_delete import remove_pending_engine_files
from cowork.factory.session_state import SessionProjection, SessionRow
from cowork.factory.work_item_close_ends import owed_end, settle_in_transaction as settle_close_end
from cowork.factory.work_item_contracts import FLOW_AGENT_LABELS
from cowork.factory.write_path import read_transaction, write_transaction, writer_lock

logger = logging.getLogger(__name__)

SESSION_CLOSE_KIND: AskKind = "session_close"

#: The states in which the agent's turn is still open: running, stopping, or
#: waiting on an ask it opened mid-turn, such as a permission prompt. Only an
#: ask the agent waits on moves its row to Needs you (``session_state._ask``).
_RUNNING_TURN_STATES = frozenset({"working", "stopping", "needs_you"})


class SessionNotFound(LookupError):
    """No agent with this session id is in the store."""


class CloseRequestNotFound(LookupError):
    """The agent has no open ``session_close`` request."""


class CloseCheckChanged(Exception):
    """The asks the end would withdraw differ from the ones End agent's confirm named."""


class CloseEndNotDue(Exception):
    """A close's end names a launch whose end the close doesn't owe now (``work_item_close_ends``)."""


class CloseCheckAsk(BaseModel):
    """One ask End withdraws, as End agent's confirm names it. cowork's
    Agents list reads these fields (src/renderer/cowork/factory/agents/agentsRequests.ts);
    change both sides together."""

    ask_id: str
    kind: AskKind
    summary: str
    #: A draft PR ask's push and PR, for the confirm to word its question in the window's language; left off every
    #: other ask.
    draft_pr: DraftPr | None = Field(default=None, exclude_if=lambda value: value is None)
    #: What a Linear ask writes, for the same reason; left off every other ask.
    linear_kind: LinearWriteKind | None = Field(default=None, exclude_if=lambda value: value is None)
    #: A Claude Code agent's own question's texts, for the confirm to name it as its card does; left off every other
    #: ask (``hook_question_texts``).
    question_texts: list[str] | None = Field(default=None, exclude_if=lambda value: value is None)


class CloseCheck(BaseModel):
    """What End agent's confirm names before the user ends the agent.
    cowork's Agents list reads these fields
    (src/renderer/cowork/factory/agents/agentsRequests.ts); change both sides together."""

    session_id: str
    name: str
    #: The asks End withdraws, oldest first: each open ask ``withdrawable``
    #: lets go with the agent, apart from its own ``session_close`` request.
    open_asks: list[CloseCheckAsk]
    running_turn: bool
    background_tasks: NonNegativeInt
    recurring_crons: NonNegativeInt
    #: The latest Stop's session crons, one-shot or recurring.
    pending_wakeups: NonNegativeInt
    #: The End closes the agent's work item, a General work item whose Answer this agent is
    #: (``handoffs.end_leaves_answer``), unless Close finds something else still open on it.
    closes_question: bool = False
    #: The files in a sub-session's folders that no commit holds, which its end loses, a private folder's included: at
    #: most ``worktrees.UNCOMMITTED_FILES_MAX`` paths, and how many there are. With several folders each path starts
    #: with its repository's name. Its commits are kept.
    uncommitted_files: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)
    uncommitted_count: NonNegativeInt = Field(default=0, exclude_if=lambda value: not value)
    #: The folders Cowork could not read, by name, so what their end loses is unknown.
    unread_folders: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)


class CloseRequest(BaseModel):
    """``session_close``'s answer: the agent stays open until the user answers in the Inbox."""

    closed: bool = False
    needs_confirm: bool = True
    #: The ids of the asks End withdraws, as the close check lists them.
    open_asks: list[str]


def _stored_row(*, db: Session, session_id: str) -> FactorySessionRow:
    stored = db.get(FactorySessionRow, session_id)
    if stored is None:
        raise SessionNotFound(session_id)
    return stored


def _open_asks(*, db: Session, stored: FactorySessionRow, row: SessionRow) -> list[AskRow]:
    return open_session_asks(
        session=db, user_id=stored.user_id, project_id=stored.project_id, session_id=stored.session_id,
        harness=row.harness,
    )


def _withdrawn_by_end(asks: list[AskRow]) -> list[AskRow]:
    """The asks End withdraws: each one ``withdrawable`` lets go with the agent,
    apart from its ``session_close`` request, which the end answers instead."""
    return [ask for ask in asks if ask.kind != SESSION_CLOSE_KIND and withdrawable(row=ask)]


def _close_requests(asks: list[AskRow]) -> list[AskRow]:
    return [ask for ask in asks if ask.kind == SESSION_CLOSE_KIND]


def read_close_check(*, session: Session, session_id: str) -> CloseCheck:
    stored = _stored_row(db=session, session_id=session_id)
    row = SessionProjection.model_validate(stored.projection)
    return CloseCheck(
        session_id=row.session_id, name=row.name,
        open_asks=[
            CloseCheckAsk(ask_id=ask.ask_id, kind=ask.kind, summary=ask.summary, draft_pr=draft_pr_of(row=ask),
                          linear_kind=linear_kind_of(row=ask), question_texts=hook_question_texts(row=ask))
            for ask in _withdrawn_by_end(_open_asks(db=session, stored=stored, row=row))
        ],
        # A records delete leaves idle a row whose agent may still run its turn.
        running_turn=row.state in _RUNNING_TURN_STATES or row.deleted_turn_index is not None,
        background_tasks=row.background_tasks, recurring_crons=row.recurring_crons,
        pending_wakeups=row.pending_wakeups, closes_question=_closes_question(session=session, stored=stored, row=row),
    )


def _closes_question(*, session: Session, stored: FactorySessionRow, row: SessionProjection) -> bool:
    from cowork.factory.handoffs import end_leaves_answer
    from cowork.factory.work_items import WorkItemNotFound, get_work_item_in_transaction

    if row.work_item_id is None:
        return False
    try:
        item = get_work_item_in_transaction(session=session, owner_user_id=stored.user_id, work_item_id=row.work_item_id)
    except WorkItemNotFound:
        return False
    return end_leaves_answer(session=session, item=item, session_id=row.session_id, flow_agent=row.flow_agent,
                             harness=row.harness)


def close_check(*, db_uri: str, session_id: str) -> CloseCheck:
    from cowork.factory.worktrees import UNCOMMITTED_FILES_MAX, folder_names, session_folder_rows, uncommitted_files

    with read_transaction(db_uri=db_uri) as session:
        check = read_close_check(session=session, session_id=session_id)
        stored = _stored_row(db=session, session_id=session_id)
        if stored.projection["flow_agent"] != "sub_session":
            return check
        rows = list(session_folder_rows(session=session, owner=stored.user_id, session_id=session_id))
        names = folder_names(session=session, project_id=stored.project_id)
        session.expunge_all()
    held = uncommitted_files(rows=rows, names=names)
    return check.model_copy(update={
        "uncommitted_files": held.files[:UNCOMMITTED_FILES_MAX], "uncommitted_count": len(held.files),
        "unread_folders": held.unread,
    })


def _stop_engine_session(*, db_uri: str, session_id: str) -> None:
    """Stop a Codex · MindsHub agent's engine session. Its factory session id is its Code mode task's id.

    The cancel marks a running turn cancelled. Once the turn runs on the
    engine, the cancel returns after the engine took the interrupt
    (``CodexEngineSession.cancel``). The close then shuts the task's runtime,
    which closes its credentials lifetime and revokes the engine's inference
    and MCP tokens (``RuntimeManager.close_session``). The runtime's close
    settles the cancel's watchdog (``CodexEngineSession.close``), so the
    watchdog never acts on a runtime the end already closed, and the turn
    still ends as cancelled, since the cancel marked it first
    (``TurnExecutor._record_failure``). With no turn running, the close alone
    ends the session. A cancel that fails another way, such as an app-server
    that is gone, is logged and does not fail the end, and the close still runs.

    A records delete that found the agent running left its Code task for its
    end. The task goes between the cancel and the close, while the runtime is
    still open, so Codex deletes the thread through the open runtime, which
    the removal then closes before the task's folder goes
    (``records_delete.remove_pending_engine_files``).
    """
    coding = get_coding_service()
    try:
        coding.cancel(session_id)
    except (KeyError, RuntimeError):
        # No such task, or no turn running: the close below still ends the runtime.
        logger.info("factory_end_found_no_engine_turn", extra={"session_id": session_id})
    except Exception:
        # The end is already stored, so only a failed close, which can leave the tokens live, fails it.
        logger.warning("factory_end_engine_cancel_failed", extra={"session_id": session_id}, exc_info=True)
    finally:
        try:
            remove_pending_engine_files(db_uri=db_uri, session_id=session_id)
        finally:
            coding.runtimes.close_session(session_id)


def _cancel_anton_turn(*, session_id: str) -> None:
    """Cancel an Anton agent's running turn. Its factory session id is its conversation id.

    The end runs on a route's worker thread, and the turn runs on the server's
    event loop, so the cancel is handed to that loop and the end does not wait
    for it. The turn then ends as cancelled, and the Anton adapter writes
    nothing for it, since the launch has ended. A failed cancel is logged and
    does not fail the end, which is already stored.
    """
    from cowork.streaming.registry import registry

    handle = registry.get(session_id)
    if handle is None or not handle.is_running:
        return

    def log_failure(done: Future) -> None:
        if not done.cancelled() and done.exception() is not None:
            logger.warning("factory_end_anton_cancel_failed", exc_info=done.exception(), extra={
                "event": "operation_failed", "operation": "end_anton_cancel", "session_id": session_id,
                **log_context(conversation_id=session_id),
            })

    loop = handle.task.get_loop()
    # Checked before the cancel coroutine is built, so a closed loop leaves no coroutine never awaited.
    if loop.is_closed():
        # Nothing runs the turn any more.
        logger.info("factory_end_found_no_anton_loop", extra={"session_id": session_id})
        return
    coroutine = handle.cancel()
    try:
        cancel = asyncio.run_coroutine_threadsafe(coroutine, loop)
    except RuntimeError:
        # The loop closed after the check above.
        coroutine.close()
        logger.info("factory_end_found_no_anton_loop", extra={"session_id": session_id})
        return
    cancel.add_done_callback(log_failure)


def end_session_in_transaction(
    *, db: Session, session_id: str, ask_ids: list[str] | None = None, close: SessionCloseEnd | None = None,
) -> tuple[SessionRow, str, list[str]]:
    """End the current session in the caller's write; release the returned broker waits after commit.

    ``close`` ends the agent for its work item's close, once the close's end is due, and raises ``CloseEndNotDue``
    with nothing written when it isn't. The end then stores ``CLOSE_END_REASON``."""
    released = []
    stored = _stored_row(db=db, session_id=session_id)
    row = SessionRow.model_validate(stored.projection)
    if row.session_id != stored.session_id:
        raise SessionNotFound(session_id)
    if row.state != "done":
        if close is not None:
            owed = owed_end(session=db, owner=stored.user_id, work_item_id=close.work_item_id, session_id=session_id,
                            launch_seq=close.launch_seq)
            if owed is None or owed.due_at is None or owed.due_at > datetime.now(UTC):
                raise CloseEndNotDue(session_id)
        asks = _open_asks(db=db, stored=stored, row=row)
        if ask_ids is not None and set(ask_ids) != {ask.ask_id for ask in _withdrawn_by_end(asks)}:
            raise CloseCheckChanged(session_id)
        for request in _close_requests(asks):
            settle_in_transaction(session=db, row=request, decision="end_agent", source="launcher", answered_in="inbox")
        query = select(AskRow).where(AskRow.launch_session_id == session_id, col(AskRow.go_used_at).is_(None))
        if row.harness != "anton":
            query = query.where(col(AskRow.handoff).is_not(None))
        claim = db.exec(query).first()
        # A cancelled first send never ran an agent. The End event must see its cancellation
        # before deciding whether to offer the ended agent a second way to run the step.
        if claim is not None and row.harness == "anton":
            from cowork.factory.anton_launch import end_pending_anton_start

            end_pending_anton_start(session=db, ask=claim, session_id=session_id, reason=END_AGENT_REASON)
        event = SessionEnded(
            user_id=stored.user_id, project_id=stored.project_id, session_id=session_id,
            work_item_id=row.work_item_id, harness=row.harness, source="launcher",
            data=ReasonData(reason=END_AGENT_REASON if close is None else CLOSE_END_REASON),
        )
        append_in_transaction(session=db, event=event)
        released = withdraw_for_session_event(session=db, event=event)
        settle_close_end(session=db, owner=stored.user_id, work_item_id=row.work_item_id, session_id=session_id)
        # The ended agent's row closes now, so no restart brings it back.
        # Its pid stays for the exit that desktop main's stop reports.
        tab = db.get(FactoryHostedTab, session_id)
        if tab is not None and tab.closed_at is None:
            tab.closed_at = datetime.now(UTC)
            db.add(tab)
        if claim is not None and row.harness != "anton":
            db.add(FactoryLaunchCancellation(session_id=session_id, ask_id=claim.ask_id))
            reopen_launch_ask(session=db, row=claim, reason=END_AGENT_REASON)
    return row, stored.user_id, released


def end_session(*, db_uri: str, session_id: str, ask_ids: list[str] | None = None,
                close: SessionCloseEnd | None = None) -> None:
    """End the agent for the user, in one write: answer its ``session_close``
    request, store ``session.ended`` with reason ``end_agent``, and withdraw
    the asks the close check lists. The session record's ``end`` intervention
    and the row's move to Ended follow from that event.

    ``ask_ids`` holds the asks End agent's confirm named. The end compares them
    as a set with the asks it would withdraw, inside its write, and raises
    ``CloseCheckChanged`` with nothing written when they differ. None ends
    without comparing. A repeated End retries runtime and file cleanup for the ended agent.

    ``close`` ends the agent for its work item's close instead (``end_session_in_transaction``).
    """
    with ExitStack() as after_commit, writer_lock(db_uri=db_uri):
        with write_transaction(db_uri=db_uri) as db:
            row, owner, released = end_session_in_transaction(db=db, session_id=session_id, ask_ids=ask_ids, close=close)
            key = session_key(row.session_id)
            if row.harness == "codex_tab" and key is not None:
                from cowork.factory.work_item_cleanup import remove_tab_skill_copies
                remove_tab_skill_copies(session=db, session_id=key, owner=owner)
        if released:
            after_commit.callback(get_ask_broker(db_uri=db_uri).release_closed, ask_ids=released)
        if row.work_item_id is not None:
            # Reopening a go during End can add an Auto decision to the work item's log.
            after_commit.callback(publish_auto_log, db_uri=db_uri, owner_user_id=owner, work_item_id=row.work_item_id)
        after_commit.callback(notifier_for(db_uri=db_uri).publish)
        # Reopen takes this same writer lock before publishing a new snapshot for the UUID.
        if row.harness in HOSTED_HARNESSES and key is not None:
            remove_skill_snapshot(coding_root=desktop_coding_root(), session_id=key)
    if row.harness == "anton":
        from cowork.factory.anton_launch import release_ended_anton

        _cancel_anton_turn(session_id=row.session_id)
        release_ended_anton(db_uri=db_uri, session_id=row.session_id)
    if row.harness == "codex_engine":
        _stop_engine_session(db_uri=db_uri, session_id=row.session_id)
        from cowork.factory.branch_worktrees import release_in_transaction
        with write_transaction(db_uri=db_uri) as db:
            release_in_transaction(session=db, session_id=row.session_id, owner=owner)
        if key is not None:
            remove_skill_snapshot(coding_root=desktop_coding_root(), session_id=key)
    if row.work_item_id is not None:
        # Called through a partial, as the Close route calls transition (lifecycle_routes._transition).
        close = partial(_close_answered, db_uri=db_uri, owner=owner, work_item_id=row.work_item_id,
                        session_id=row.session_id)
        close()


def _close_answered(*, db_uri: str, owner: str, work_item_id: str, session_id: str) -> None:
    """Close the work item whose Answer the person ended (``work_item_lifecycle.close_answered``). The End has
    committed, so a close that fails leaves the work item open for the person's Close and fails no End."""
    from cowork.factory.work_item_lifecycle import close_answered

    try:
        close_answered(db_uri=db_uri, owner=owner, work_item_id=work_item_id, session_id=session_id)
    except Exception as error:
        logger.warning("factory_answer_end_left_work_item_open",
                       extra={"work_item_id": work_item_id, "session_id": session_id, "error": type(error).__name__})


def keep_running(*, db_uri: str, session_id: str) -> None:
    """The user's Cancel on the Inbox's confirm: answer the open request with ``keep_running``."""
    with write_transaction(db_uri=db_uri) as db:
        stored = _stored_row(db=db, session_id=session_id)
        row = SessionRow.model_validate(stored.projection)
        requests = _close_requests(_open_asks(db=db, stored=stored, row=row))
        if not requests:
            raise CloseRequestNotFound(session_id)
        for request in requests:
            settle_in_transaction(session=db, row=request, decision="keep_running", source="window", answered_in="inbox")
    notifier_for(db_uri=db_uri).publish()


def request_close(*, scope: SessionScope, session_id: str) -> CloseRequest | None:
    """Open the agent's ``session_close`` request in the Inbox, once, and
    answer with the asks End withdraws. Its summary names the agent's kind
    alone, such as "End Build?" for ``build-3f9a1c2e``, ``build-3f9a1c2e-b``
    and ``build-3f9a1c2e-27``: a handle's suffix tells same-named launches apart
    (``launches._launch_names``) and is no part of the agent's title. None
    when the store no longer admits an opening for this launch."""
    broker = get_ask_broker(db_uri=scope.db_uri)
    # Holding the writer between the read and the opening keeps two calls from opening two requests.
    with writer_lock(db_uri=scope.db_uri):
        with read_transaction(db_uri=scope.db_uri) as session:
            stored = _stored_row(db=session, session_id=session_id)
            if (stored.user_id, stored.project_id) != (scope.user_id, scope.project_id):
                raise SessionNotFound(session_id)
            row = SessionRow.model_validate(stored.projection)
            open_request = next(iter(_close_requests(_open_asks(db=session, stored=stored, row=row))), None)
        if open_request is None:
            opened = broker.open(
                ask=Ask(
                    ask_id=f"close_{uuid4().hex}", kind=SESSION_CLOSE_KIND, session_id=session_id,
                    work_item_id=scope.work_item_id, harness=scope.harness,
                    summary=f"End {FLOW_AGENT_LABELS[row.flow_agent]}?", answerable_in=["inbox"],
                ),
                user_id=scope.user_id, project_id=scope.project_id, source="mcp", launch_seq=scope.launch_seq,
            )
            if opened is None:
                return None
    check = close_check(db_uri=scope.db_uri, session_id=session_id)
    return CloseRequest(open_asks=[ask.ask_id for ask in check.open_asks])
