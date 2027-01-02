"""Own Factory ask transitions and the live adapter holds of one sidecar store.

Call these methods on a worker thread. The Factory writer lock orders opening
a hold, recording a decision, and handing it to the adapter. A hold must only
enqueue the answer or release a waiter; it must never wait for the harness to
confirm. Confirmation is a separate broker transition.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from datetime import UTC, datetime, timedelta
from threading import Lock
from abc import ABC, abstractmethod
from typing import Literal, NamedTuple

from pydantic import BaseModel, ValidationError
from sqlalchemy import and_, case, or_
from sqlmodel import Session, col, select

from cowork.factory.ask_answers import (
    AskError, KeptDismiss, PlanAnswer, QuestionAnswer, WindowAnswer, claude_dialog, hook_plan, invalid_answer,
    prepare_opening, validate_answer,
)
from cowork.factory.contract import (
    ASK_USER_TIMEOUT_SECONDS, COWORK_TOOL_TIMEOUT_SECONDS, HOSTED_HARNESSES, AnswerRefusal, EngineWithdrawal,
)
from cowork.factory.ask_records import (
    NONBLOCKING_ASK_KINDS, Ask, AskOpenedData, Harness, HookMatch, OpenAsk, Proposal, ask_from_row, ask_row,
    opened_ahead, proposal_of,
)
from cowork.factory.event_stream import append_in_transaction
from cowork.factory.events import (
    AskAnswered, AskAnsweredData, AskExpired, AskExpiredData, AskOpened, AskReturned, AskReturnedData, AskSent,
    AskSentData, AskWithdrawn, AskWithdrawnData,
    END_AGENT_REASON, ENGINE_INTERRUPTION_REASONS, USER_END_REASONS, EventSource, FactoryEvent, HarnessPick,
)
from cowork.factory.models import AskRow, EngineAdapterCursor, FactoryEventRow, FactoryHostedTab, FactorySessionRow
from cowork.factory.notifier import notifier_for
from cowork.factory.session_launches import session_boundary
from cowork.factory.session_state import INACTIVE_SESSION_STATES, WAITING_ASK_KINDS, SessionProjection
from cowork.factory.work_item_contracts import FlowAgent
from cowork.factory.worktree_ports import close_port_previews
from cowork.factory.write_path import read_transaction, write_transaction, writer_lock


logger = logging.getLogger(__name__)

#: Why an open ask closed when its agent's turn was interrupted, and when Cowork quit or restarted.
AGENT_INTERRUPTED: EngineWithdrawal = "Agent interrupted"
COWORK_RESTARTED: EngineWithdrawal = "Cowork restarted"
#: Why a Claude Code ask closed with no answer sent when another PermissionRequest hook of the user's, such as a
#: plugin's, denied its call first (``claude_permission_asks._denied_by_another_hook``).
DENIED_BY_ANOTHER_HOOK: EngineWithdrawal = "Denied by another hook"
#: Why an open ask closed when its harness no longer waits for any answer to it.
HOLD_LOST: EngineWithdrawal = "Hold lost"
#: Why a Claude Code or Codex tab's ``pr_create_draft`` or Linear call withdrew its ask when its MCP client
#: canceled the call, as the user's Esc does. The bridge's exit or the end of the call's own task loses the hold
#: instead (``HOLD_LOST``).
REQUEST_CANCELED: EngineWithdrawal = "Request canceled"
#: Why a Dismiss closed a kept card whose line was already queued: the card closes withdrawn, and the record is
#: refused at its next queued write (``cowork.factory.kept_asks.card_holds_record``).
DISMISSED_WHILE_SENT = "Dismissed"
#: Why a Codex engine's canceled call withdrew its ask: the engine withdrew its own request.
ENGINE_CANCELLED: EngineWithdrawal = "Agent withdrew the request"
#: Why an ``ask_user`` question closed when its MCP bridge went away while the call waited
#: (``cowork.factory.mcp_questions.QuestionCalls.cancel``).
AGENT_DISCONNECTED = "Agent disconnected"
#: Why an open ask closed when its agent's turn or session failed.
AGENT_FAILED: EngineWithdrawal = "Agent failed"
#: Why an open question closed when its agent's turn ended on its own without an answer.
QUESTION_WITHDRAWN: EngineWithdrawal = "Agent withdrew the question"
#: The reason a launcher relaunch's withdrawals give, both here and for the
#: recovery ask ``cowork.factory.relaunch`` withdraws.
RELAUNCH_WITHDRAW_REASON: EngineWithdrawal = "Agent relaunched"
#: The reason an agent's session event gives the asks it withdraws; any other event interrupts them.
SESSION_WITHDRAWALS: dict[str, EngineWithdrawal] = {
    "session.launching": RELAUNCH_WITHDRAW_REASON, "session.ended": "Agent ended", "stopped": "Agent stopped",
}
#: How long past a Codex engine ask's deadline the Factory waits for the
#: engine's own record of the close before it asks the engine's broker.
ENGINE_RECORD_GRACE = timedelta(minutes=2)
#: How long before its harness gives up on a held question's call the Factory ends the call itself. It covers the
#: call's way to the sidecar, which the harness's clock counts and the ask's ``opened_at`` doesn't, and the way back.
HOLD_LIMIT_RESERVE = timedelta(minutes=1)
#: Why the answer route refuses an answer to an open ask with 409: one of the
#: agent's moves (``AnswerRefusal``), or an older ask of the same agent that
#: waits for its answer first.
AnswerConflictReason = Literal[AnswerRefusal, "older_ask_open"]


class AnswerConflict(BaseModel):
    """The 409 body ``AskBroker.answer`` sends when the ask can't take this answer now."""

    reason: AnswerConflictReason


class HoldLost(Exception):
    """The adapter knows that no waiter received this delivery."""


class MovedOn(Exception):
    """The harness's request closed before this delivery reached it, so another answer settled it."""


class AnswerDropped(Exception):
    """The harness's request closed while it took this delivery, without acting on it.

    Nothing waits for an answer any more, so ``AskBroker.answer`` withdraws the
    ask itself. The harness may have recorded the answer before it failed.
    ``AskBroker.answer`` withdraws the ask before it releases the writer lock,
    so an adapter that reads records under that lock, as
    ``EngineEventAdapter.drain`` does, finds the ask already closed.
    """


class AskHold(ABC):
    """deliver enqueues one answer. release unblocks any waiter still held without a decision.

    check refuses, with an AskError, an answer the harness would refuse, before
    the broker reserves it. By default a hold accepts every answer the ask's
    own validation accepts.
    """

    @abstractmethod
    def deliver(self, *, answer: WindowAnswer) -> None: ...

    @abstractmethod
    def release(self) -> None: ...

    def check(self, *, answer: WindowAnswer) -> None:
        return None

    def records_plan_approval(self, *, answer: WindowAnswer) -> bool:
        """Whether delivering ``answer`` is an approval of the agent's plan that a relaunch of the agent must carry,
        so the broker records it on the tab in the answer's transaction: one that adds the writer's worktree edit
        rules, or one that sends an agent whose go picked auto mode on in another mode."""
        return False

    def waiting(self) -> bool:
        """Whether the harness still waits for an answer through this hold."""
        return True


def _release_waiter(hold: AskHold) -> None:
    try:
        hold.release()
    except Exception:
        # A failing adapter cannot interrupt cleanup or notification of already committed state.
        logger.error("Could not release a Factory ask hold", extra={
            "event": "operation_failed", "operation": "release_ask_hold",
        })


class _Reservation(NamedTuple):
    ask: Ask
    hold: AskHold | None = None
    body: WindowAnswer | None = None
    refusal: AskError | None = None
    #: Auto gave the answer (``cowork.factory.auto_mode``): the page of its work item's decision log, which
    #: took the answer's line in the reservation's write and is published once that write commits.
    auto_log_page_id: str | None = None


def _scope(*, row: AskRow) -> dict:
    # A Library question keeps its writer on the record, but no harness holds its event.
    session_id = None if _from_page(row=row) and row.harness is None else row.session_id
    return dict(user_id=row.user_id, project_id=row.project_id, session_id=session_id,
                work_item_id=row.work_item_id, harness=row.harness)


def event_session_id():
    """The session an ask's events carry, as ``_scope`` writes it, in SQL over ``AskRow``: none for a Library
    question that no harness holds, else the ask's own."""
    return case(
        (and_(AskRow.kind == "question", col(AskRow.page_id).is_not(None), col(AskRow.harness).is_(None)), None),
        else_=AskRow.session_id,
    )


def window_conflict(*, row: AskRow) -> AskError:
    """The window's 409 on an ask it can't answer as it stands: the ask's state, and when an open ask was sent."""
    body = {"state": row.state}
    if row.state == "open" and row.sent_at is not None:
        body["sent_at"] = row.sent_at.isoformat()
    return AskError(status_code=409, body=body)


def _refused(*, reason: AnswerConflictReason) -> AskError:
    return AskError(status_code=409, body=AnswerConflict(reason=reason).model_dump())


def _lost() -> AskError:
    return _refused(reason="hold_lost")


def _require_row(*, session: Session, ask_id: str) -> AskRow:
    row = session.get(AskRow, ask_id)
    if row is None:
        raise AskError(status_code=404, body={"detail": "Ask not found"})
    return row


#: Why the Factory answer route refuses an Anton agent's question.
ANSWERS_IN_CHAT = "anton_answers_in_chat"


def answers_in_chat(*, row: AskRow) -> bool:
    """Whether the ask is an Anton agent's question, which only its chat's answer route answers.

    Anton waits in its own answer broker (``cowork.streaming.answers``), so
    the window answers it through ``POST /api/v1/responses/answer``, and the
    Factory answer route refuses it before writing anything.
    """
    return row.harness == "anton" and row.source == "anton_stream"


def _in_chat() -> AskError:
    return AskError(status_code=422, body={"detail": ANSWERS_IN_CHAT, "reason": ANSWERS_IN_CHAT})


def refuse_chat_answers(*, db_uri: str, ask_id: str) -> None:
    """Raise the Factory answer route's refusal for an Anton question, before any branch of the route writes."""
    with read_transaction(db_uri=db_uri) as session:
        row = session.get(AskRow, ask_id)
    if row is not None and answers_in_chat(row=row):
        raise _in_chat()


def hook_plan_ask(*, db_uri: str, ask_id: str) -> bool:
    """Whether the ask is a Claude Code agent's own plan, which its hook raised (``hook_plan``). The answer route
    sends such an ask's ``send_back``, its Keep planning, to the broker. ``send_back`` also names a hand-off's
    answer, so on every other ask it goes to the hand-off gate with the other hand-off decisions."""
    with read_transaction(db_uri=db_uri) as session:
        row = session.get(AskRow, ask_id)
    return row is not None and hook_plan(row=row)


TerminalState = Literal["answered", "answered_in_tab", "withdrawn", "expired"]


def _discard_unconfirmed_answer(*, session: Session, row: AskRow) -> None:
    """Forget the answer the window sent ``row``, which its agent never confirmed, in the caller's write: the
    ask closes another way or goes back to its tab. An answer Auto gave is in its work item's decision log
    already, so the log gets the line that says the agent did not receive it, in the same write. A go Auto
    recorded on a next-agent ask reaches no agent: its log says the agent did not start instead
    (``auto_mode.log_auto_not_started_in_transaction``)."""
    if row.answered_in == "auto" and row.work_item_id is not None and row.kind != "next_agent":
        from cowork.factory.auto_mode import log_auto_undelivered_in_transaction

        log_auto_undelivered_in_transaction(session=session, row=row)
    row.decision = None
    row.answered_in = None
    row.answer_chars = None
    row.answer_text = None
    if row.hook_match is not None and HookMatch.model_validate(row.hook_match).held:
        # The approval that held the agent in plan mode is gone, with the note it carried and the rows it asked
        # for, which were never saved as the agent's picks. A later answer reads as itself again. A new value,
        # since SQLAlchemy does not see a change made inside a JSON column's value.
        row.hook_match = HookMatch.model_validate(row.hook_match).model_copy(
            update={"held": False, "held_note": None, "held_restart": None},
        ).model_dump(mode="json")


def finish_in_transaction(*, session: Session, row: AskRow, state: TerminalState, reason: str = "", source: EventSource,
            at: datetime | None = None, answered_in: Literal["inbox", "auto"] = "inbox", pick: HarnessPick | None = None,
            answer_chars_in_tab: int | None = None, decision_in_tab: str | None = None,
            approved: bool | None = None, decision: str | None = None, starts_clocks: bool = True) -> None:
    """Store the final state with its one event, in the caller's transaction.
    ``answered_in`` names who answered an ``answered`` ask: the user, or Auto. A sent
    answer that Auto gave stays Auto's when the agent's harness confirms it.
    ``answer_chars_in_tab`` is the length of a typed answer the harness itself
    reports for an ``answered_in_tab`` close; a window's unsent answer never counts.
    ``decision_in_tab`` is the decision the harness itself reports for that
    close, such as an Anton option's label. ``approved`` is an Anton approval
    card's outcome (``AskAnsweredData.approved``). ``starts_clocks`` is False for a close that is about to close
    the agent's other asks too, so none of them reads as answerable in between."""
    if answered_in == "auto" and state == "answered" and answers_in_chat(row=row) and row.expiry_effect == "deny":
        # Only Anton's human answer broker can grant a write or browser-step approval.
        raise _in_chat()
    if decision is not None:
        row.decision = decision
    at = at or datetime.now(UTC)
    row.state = state
    row.closed_at = at
    if row.kind == "sign_off" or (row.kind == "next_agent" and (state != "answered" or row.decision != "start")):
        # A sign-off's picks menu previews the ports of the agent its Sign off opens (``branch_worktrees._opening``).
        # They go with the sign-off, so the next agent's ask takes the same free numbers when it opens.
        close_port_previews(session=session, ask_id=row.ask_id, opened_seq=row.opened_seq)
    scope = _scope(row=row)
    receipt = {"ask_id": row.ask_id, "opened_seq": row.opened_seq or None}
    if row.kind == "memory_change":
        receipt["display_kind"] = row.kind
    if row.hook_match and row.hook_match.get("enriched") and not row.secret:
        # The prepared label can be replayed without any grant or form contents.
        receipt.update(display_kind=row.kind, display_summary=row.summary)
    if state != "answered":
        _discard_unconfirmed_answer(session=session, row=row)
    elif (row.hook_match or {}).get("held"):
        # The agent has the held approval of its plan, so the rows it asked for become the agent's picks.
        from cowork.factory.plan_picks import save_held_picks_in_transaction
        save_held_picks_in_transaction(session=session, row=row)
    if state == "answered_in_tab":
        row.answer_chars = answer_chars_in_tab
        row.decision = decision_in_tab
    if state in ("answered", "answered_in_tab"):
        row.answered_at = at
        answered_by_user_at = row.sent_at if state == "answered" and row.sent_at is not None else at
        row.waited_seconds = max(0.0, (answered_by_user_at - row.opened_at).total_seconds())
        if state == "answered_in_tab":
            row.answered_in = "tab"
        elif row.answered_in != "auto":
            row.answered_in = answered_in
        opening = row.start_opening if pick is not None else None
        event = AskAnswered(
            **scope, source=source, at=at, data=AskAnsweredData(
                **receipt, decision=row.decision, answered_in=row.answered_in,
                waited_seconds=row.waited_seconds, answer_chars=row.answer_chars, pick=pick, memory_level=row.memory_level,
                work_kind=row.proposal["work_kind"] if opening else None, approved=approved,
                # The mark the answer just stored on the hand-off, so the event carries its cause.
                continue_line=(bool((row.handoff or {}).get("continue_line"))
                               or (row.kind == "skill_stop" and row.decision == "continue_step" and row.harness != "anton")),
                linear_ticket_due=bool((row.handoff or {}).get("linear_ticket_due")), **(opening or {}),
            ),
        )
    elif state == "withdrawn":
        event = AskWithdrawn(**scope, source=source, at=at, data=AskWithdrawnData(**receipt, reason=reason))
    else:
        event = AskExpired(**scope, source=source, at=at, data=AskExpiredData(**receipt))
    session.add(row)
    append_in_transaction(session=session, event=event)
    if starts_clocks:
        # The ask may have held a later question of its agent, whose ten minutes start now.
        start_clocks_in_transaction(session=session, agent=row, stopped_waiting=lambda _: False)


def tab_only_in_transaction(*, session: Session, row: AskRow) -> None:
    """Leave the ask open for its Terminal only, and forget any answer the window sent, in the caller's write."""
    row.answerable_in = ["tab"]
    row.sent_at = None
    _discard_unconfirmed_answer(session=session, row=row)
    session.add(row)


def return_to_tab_in_transaction(*, session: Session, row: AskRow, at: datetime,
                                 source: EventSource = "agent_view", keep_answer: bool = False) -> None:
    """Send an ask back to its tab, which still shows the prompt after the window's sent answer, in the caller's
    write. Its ``ask.returned`` puts back the agent's wait that ``ask.sent`` ended.

    With ``keep_answer`` only the tab answers it now, and the ask keeps the sent answer, its ``sent_at`` and its
    ``decision``: a Claude Code hook still holds that answer, which Claude Code applies once its other hooks let go,
    and Claude Code's own record then settles the ask (``claude_permission_asks._settle``). Without it the window's
    answer is forgotten, as for a Codex tab whose bridge never wrote it."""
    if keep_answer:
        row.answerable_in = ["tab"]
        session.add(row)
    else:
        tab_only_in_transaction(session=session, row=row)
    tool = HookMatch.model_validate(row.hook_match).tool if row.hook_match is not None else None
    append_in_transaction(session=session, event=AskReturned(
        **_scope(row=row), source=source, at=at,
        data=AskReturnedData(ask_id=row.ask_id, opened_seq=row.opened_seq or None, tool_name=tool),
    ))


def reopen_tab_card_in_transaction(*, session: Session, row: AskRow, at: datetime, source: EventSource) -> None:
    """Open again, in the caller's write, a Terminal card that closed as answered in the Terminal, or expired, while its
    dialog still showed, so the same card stands for that dialog again rather than a second one. The card keeps its
    ``opened_at``, since it still stands for the dialog that opened then, and its new ``ask.opened`` at ``at`` gives it
    a new ``opened_seq``, so its next close settles the reopened wait. Its earlier close no longer counts as the
    answer: the answer fields it set are cleared, and the next close sets them again."""
    if row.state not in ("answered_in_tab", "expired") or row.answerable_in != ["tab"]:
        raise ValueError("Only a Terminal card that closed as answered in the Terminal or expired opens again")
    row.state = "open"
    row.closed_at = row.answered_at = row.answered_in = row.waited_seconds = row.answer_chars = row.decision = None
    reopened = append_in_transaction(session=session, event=AskOpened(
        **_scope(row=row), source=source, at=at, data=AskOpenedData(**ask_from_row(row=row).model_dump()),
    ))
    row.opened_seq = reopened.row.seq
    session.add(row)


def call_cancel_reason(*, engine: bool, disconnected: bool) -> EngineWithdrawal:
    """Why a cancel of an agent's ``pr_create_draft`` or Linear call withdraws the ask the call holds. A Codex engine
    (``engine``) withdrew its own request. On any other harness, the bridge's exit or the end of the call's own task
    lost the hold (``disconnected``), and any other cancel is the MCP client's, as after the user's Esc."""
    if engine:
        return ENGINE_CANCELLED
    return HOLD_LOST if disconnected else REQUEST_CANCELED


def prompt_gone_in_transaction(*, session: Session, row: AskRow, at: datetime, source: EventSource) -> None:
    """Undo a return that kept the window's answer (``return_to_tab_in_transaction``), in the caller's write, once the
    prompt that kept showing is gone: Claude Code applied the allow, or the person answered in the Terminal. The ask
    stays open with its answer until Claude Code's record says which, and the Inbox shows it as sent again. A sent
    hook ask was one the Inbox answers, which ``claude_permission_asks`` opens answerable in both places.

    Its new ``ask.sent`` ends the agent's wait again at ``at``, when a poll or a hook saw the prompt gone, and never
    at the original ``sent_at``: a Stop pressed while the prompt showed reads no event from before its request
    (``session_stops.apply_stop``)."""
    row.hook_match = HookMatch.model_validate(row.hook_match).model_copy(
        update={"terminal_reason": None},
    ).model_dump(mode="json")
    row.answerable_in = ["inbox", "tab"]
    session.add(row)
    append_in_transaction(session=session, event=AskSent(
        **_scope(row=row), source=source, at=at,
        data=AskSentData(ask_id=row.ask_id, opened_seq=row.opened_seq or None, decision=row.decision),
    ))


def held_by_tool_call(*, row: AskRow | OpenAsk) -> bool:
    """Whether the agent's own Cowork tool call holds the ask and waits for its answer: an ``ask_user``
    question, a draft PR ask that ``pr_create_draft`` opened or took over (``cowork.factory.draft_prs``), the
    card of a ticket or an update in Linear (``cowork.factory.linear_writes``), or a ``repository_add`` ask
    (``cowork.factory.repository_asks``)."""
    return row.source == "mcp" and row.kind in ("question", "reaches_people", "repository_add")


def awaits_draft_pr_call(*, row: AskRow) -> bool:
    """Whether the ask is a draft PR ask that a Claude Code tab's hook opened, which the agent's
    ``pr_create_draft`` call takes over once the tab's own prompt lets the call through."""
    return row.source == "hook" and row.kind == "reaches_people"


def _lose_hold(*, session: Session, row: AskRow) -> None:
    if awaits_draft_pr_call(row=row):
        # An answer at the tab's own prompt never counts as the user's. The ask stays open for
        # the Inbox, the call that the prompt let through takes it over, and the turn's end closes it.
        return
    # A tab keeps its own prompt, and a Codex engine keeps its own card in the
    # agent's Chat, which the engine's next record closes.
    tab_keeps_prompt = row.harness in HOSTED_HARNESSES and not held_by_tool_call(row=row)
    if row.harness == "codex_tab" and row.source == "hook" and row.sent_at is not None:
        if row.hook_match is not None and HookMatch.model_validate(row.hook_match).moved_past:
            # The agent's hooks showed it moved past the card, so no prompt waits in the tab, whichever answer ran.
            finish_in_transaction(session=session, row=row, state="answered_in_tab", source="sidecar")
        else:
            # The bridge never wrote the sent answer to Codex, which shows its own prompt, so the agent waits again.
            return_to_tab_in_transaction(session=session, row=row, at=datetime.now(UTC), source="sidecar")
    elif tab_keeps_prompt or (row.harness == "codex_engine" and row.source == "engine"):
        tab_only_in_transaction(session=session, row=row)
    else:
        finish_in_transaction(session=session, row=row, state="withdrawn", source="sidecar", reason=HOLD_LOST)


def _from_page(*, row: AskRow | Ask) -> bool:
    return row.kind == "question" and row.page_id is not None


def claude_permission_dialog(*, row: AskRow) -> bool:
    """Whether the ask is a Claude Code tab's permission dialog, which its hooks opened and settle
    (``cowork.factory.claude_permission_asks``)."""
    return claude_dialog(row=row) and row.kind == "permission"


def answers_in_any_order(*, row: AskRow) -> bool:
    """Whether the Inbox answers the ask apart from its agent's other asks, so it neither waits behind the agent's
    older asks nor holds its later ones in the agent's queue (``ask_holders``).

    A Codex tab's hook ask does: each held ``permission_request`` call is its own MCP call
    (``cowork.factory.codex_permission_asks``), and Codex shows no prompt while it waits. A Claude Code tab's
    permission dialog does too: each PermissionRequest hook holds its own tool call, and Claude Code applies the
    hook's answer to that call, whichever dialog shows. Its twin is the exception (``ask_holders``)."""
    return (row.harness == "codex_tab" and row.source == "hook") or claude_permission_dialog(row=row)


def queues_inbox_answers(*, row: AskRow) -> bool:
    """Whether an open ask holds its agent's later asks in the Inbox until it closes.

    Only an ask that holds its agent and that the Inbox can answer does. A
    hand-off's next-agent card never holds its agent, which keeps working and
    may ask again. One that only the agent's own tab or Chat can answer leaves
    the agent's later asks free, so they never wait on a card the Inbox offers
    no answer for. A question on the agent's Library page waits on the user,
    never the agent, so it holds nothing either, and neither does an ask the
    Inbox answers in any order (``answers_in_any_order``) or the sub-issues'
    card, which Build works on beside (``opened_ahead``). ``ask_holders`` names
    the oldest such ask as the holder of the agent's later asks.
    """
    if answers_in_any_order(row=row) or opened_ahead(kind=row.kind, source=row.source):
        return False
    if row.sent_at is not None and (row.harness, row.source) in (("codex_engine", "engine"), ("claude_code", "hook")):
        # ``AskBroker.answer`` keeps ``sent_at`` past the writer lock only once
        # the harness took the answer, so the agent's later asks no longer wait
        # on it. The engine's own record or Claude Code's transcript
        # (cowork.factory.claude_permission_asks._settle) then closes it.
        return False
    return row.kind in WAITING_ASK_KINDS and "inbox" in row.answerable_in and not row.secret and not _from_page(row=row)


def _waits_in_queue(*, row: AskRow) -> bool:
    """Whether an open ask can wait behind the ask that holds its agent's queue (``queues_inbox_answers``). An ask
    that never holds its agent waits behind nothing (``NONBLOCKING_ASK_KINDS``), and neither does a question on the
    agent's Library page, an ask the Inbox answers in any order, or the sub-issues' card."""
    return (row.kind not in NONBLOCKING_ASK_KINDS and row.page_id is None and not answers_in_any_order(row=row)
            and not opened_ahead(kind=row.kind, source=row.source))


def _twins(*, older: HookMatch, newer: HookMatch) -> bool:
    """Whether two Claude Code permission dialogs of one agent are twins, whose tool reports Cowork can't tell apart.

    A PermissionRequest carries no ``tool_use_id``, so ``claude_permission_asks._settle`` binds a PostToolUse to
    the oldest open dialog that has the call's input, was opened by the same kind of reporter (the writer, or a
    subagent or teammate), and has the report's prompt or, for a subagent's or teammate's report, its agent. The
    report of the newer twin's call could then settle the older twin in its place. A dialog with no input matches
    no report."""
    if newer.input is None or older.input != newer.input or older.agent != newer.agent:
        return False
    return (newer.prompt is not None and older.prompt == newer.prompt) or (
        newer.agent_id is not None and older.agent_id == newer.agent_id)


def ask_holders(*, rows: Iterable[AskRow], stopped_waiting: Callable[[str], bool]) -> dict[str, str]:
    """The ask that holds each held open ask in the Inbox, its holder, by the held ask's id.

    ``rows`` are open asks in the order they opened (``opened_at``, ``opened_seq``, ``ask_id``), of any agents. An
    ask holds only asks of its own agent. The agent's oldest ask that queues the Inbox's answers
    (``queues_inbox_answers``) and that its harness still waits on (``stopped_waiting``) holds each later ask of the
    agent that can wait behind it (``_waits_in_queue``). A Claude Code permission dialog takes no part in that queue
    (``answers_in_any_order``). Only its twin holds it: the oldest older twin (``_twins``) with no answer sent, even
    one only the Terminal answers. So twins answer in the order they opened, and each tool's report settles the
    dialog it belongs to. Only an engine's hold stops waiting while its ask is open (``AskHold.waiting``), so a
    twin's hold never does.

    ``AskBroker.require_oldest`` refuses an answer to a held ask with ``older_ask_open``, and the snapshot names
    each holder in ``queue_blocked_by``, so the two never disagree about which ask holds which.
    """
    heads: dict[tuple[str, str, str], str] = {}
    dialogs: dict[tuple[str, str, str], list[tuple[str, HookMatch]]] = {}
    holders: dict[str, str] = {}
    for row in rows:
        if row.session_id is None:
            continue
        agent = (row.user_id, row.project_id, row.session_id)
        if claude_permission_dialog(row=row):
            if row.hook_match is None:
                continue
            mark = HookMatch.model_validate(row.hook_match)
            unsent = dialogs.setdefault(agent, [])
            holder = next((ask_id for ask_id, older in unsent if _twins(older=older, newer=mark)), None)
            if holder is not None:
                holders[row.ask_id] = holder
            if row.sent_at is None:
                unsent.append((row.ask_id, mark))
            continue
        head = heads.get(agent)
        if head is not None:
            if _waits_in_queue(row=row):
                holders[row.ask_id] = head
        elif queues_inbox_answers(row=row) and not stopped_waiting(row.ask_id):
            heads[agent] = row.ask_id
    return holders


def clock_waits(*, row: AskRow | OpenAsk) -> bool:
    """Whether the ask is an open ``ask_user`` question whose ten minutes have not started, because an older ask of
    its agent held it when it opened (``mcp_questions.QuestionCalls.open``). It has no ``expires_at`` yet."""
    return (row.state == "open" and row.sent_at is None and row.expires_at is None and row.kind == "question"
            and held_by_tool_call(row=row) and row.expiry_effect == "no_answer")


def hold_ends_at(*, opened_at: datetime) -> datetime:
    """When a question that opened held ends, whatever its clock says: before its harness gives up on the call, which
    ``COWORK_TOOL_TIMEOUT_SECONDS`` bounds. ``opened_at`` is the opening of the call's first ask."""
    return opened_at + timedelta(seconds=COWORK_TOOL_TIMEOUT_SECONDS) - HOLD_LIMIT_RESERVE


def _engine_stopping(*, session: Session, session_id: str | None) -> bool:
    """Whether the user's Stop was still stopping the Codex engine agent's turn when its log ended."""
    cursor = session.get(EngineAdapterCursor, session_id) if session_id is not None else None
    return cursor is not None and cursor.cancel_requested


def _hold_ends_at(*, session: Session, row: AskRow) -> datetime:
    # A restart retry's ask opens later than the call its harness has timed since the first ask.
    from cowork.factory.mcp_questions import retried_ask_id

    original_id = retried_ask_id(ask_id=row.ask_id)
    original = session.get(AskRow, original_id) if original_id is not None else None
    return hold_ends_at(opened_at=(original or row).opened_at)


def _open_agent_asks(*, session: Session, agent: AskRow) -> list[AskRow]:
    """The open asks of ``agent``'s agent, in the order ``ask_holders`` reads them."""
    return list(session.exec(select(AskRow).where(
        AskRow.session_id == agent.session_id, AskRow.user_id == agent.user_id,
        AskRow.project_id == agent.project_id, AskRow.state == "open",
    ).order_by(AskRow.opened_at, AskRow.opened_seq, AskRow.ask_id)).all())


def start_clocks_in_transaction(
    *, session: Session, agent: AskRow, stopped_waiting: Callable[[str], bool],
) -> list[str]:
    """Start the ten minutes of each question of ``agent``'s agent that waited for an older ask (``clock_waits``) and
    that none holds any more, in the caller's write, and return their ids. A clock that runs never pauses.

    ``finish_in_transaction`` calls it as an ask closes. An older ask can also stop holding while it stays open, as
    when the agent's harness took its answer, so ``AskBroker.settle_deadlines`` calls it too."""
    if agent.session_id is None:
        return []
    rows = _open_agent_asks(session=session, agent=agent)
    if not any(clock_waits(row=row) for row in rows):
        return []
    holders = ask_holders(rows=rows, stopped_waiting=stopped_waiting)
    now = datetime.now(UTC)
    started = []
    for row in rows:
        if clock_waits(row=row) and row.ask_id not in holders:
            row.expires_at = min(now + timedelta(seconds=ASK_USER_TIMEOUT_SECONDS), _hold_ends_at(session=session, row=row))
            session.add(row)
            started.append(row.ask_id)
    return started


def _can_expire(*, row: AskRow | OpenAsk) -> bool:
    """Whether the Factory's own clock may expire the ask.

    A Codex engine counts its own deadline and writes its own record when it
    ends, which closes the engine's ask, so its asks are left to the engine.
    Anton counts its own deadline too, which More time moves, and its
    stream's ``timeout`` closes the ask.
    """
    return held_by_tool_call(row=row) and row.expiry_effect == "no_answer"


def deadline_action(
    *, row: AskRow | OpenAsk, now: datetime,
) -> Literal["expired", "tab_only", "engine_overdue"] | None:
    if (row.state != "open" or row.sent_at is not None or row.expires_at is None
            or row.expires_at > now or _from_page(row=row)):
        return None
    if _can_expire(row=row):
        return "expired"
    if row.harness == "codex_tab" and row.expiry_effect == "tab_dialog" and "inbox" in row.answerable_in:
        return "tab_only"
    if (row.harness == "codex_engine" and row.source == "engine" and "inbox" in row.answerable_in
            and row.expires_at + ENGINE_RECORD_GRACE <= now):
        # Only the engine's broker can say whether it still waits (AskBroker.stopped_waiting).
        return "engine_overdue"
    return None


def _apply_deadline(*, session: Session, row: AskRow, now: datetime, stopped_waiting: bool) -> AskError | None:
    action = deadline_action(row=row, now=now)
    if action == "engine_overdue":
        if not stopped_waiting:
            # The engine counts its own deadline, which a sleep delays.
            return None
        # The engine closed its waiter, and its record of the close never came.
        finish_in_transaction(session=session, row=row, state="withdrawn", source="sidecar", reason=HOLD_LOST)
        return _lost()
    if action == "expired":
        from cowork.factory.kept_asks import keep_in_transaction

        finish_in_transaction(session=session, row=row, state="expired", source="sidecar", at=now)
        # The tool call that waited stops waiting, and the request stays in the user's Inbox as a kept card.
        keep_in_transaction(session=session, row=row, cut="timeout", reason=None)
        return window_conflict(row=row)
    if action == "tab_only":
        tab_only_in_transaction(session=session, row=row)
        return _lost()
    return None


def settle_in_transaction(*, session: Session, row: AskRow, decision: str, source: EventSource,
                          answered_in: Literal["inbox", "auto"], pick: HarnessPick | None = None) -> None:
    """Answer an ask no session holds with ``decision``, and write its one ``ask.answered``, in the caller's write."""
    finish_in_transaction(session=session, row=row, state="answered", source=source, answered_in=answered_in,
                          pick=pick, decision=decision)


def withdraw_in_transaction(*, session: Session, row: AskRow, reason: str) -> None:
    """Withdraw an ask no session holds, such as the coordinator's go after its launch failed, and write its one
    ``ask.withdrawn``, in the caller's write."""
    finish_in_transaction(session=session, row=row, state="withdrawn", source="sidecar", reason=reason)


def open_proposal_from(
    *, session: Session, owner: str, project_id: str, work_item_id: str, proposed_by_session_id: str,
    flow_agent: FlowAgent,
) -> str | None:
    """The ask id of this coordinator's open proposal of ``flow_agent`` on the work item, if one is open."""
    return session.exec(select(AskRow.ask_id).where(
        AskRow.user_id == owner, AskRow.project_id == project_id, AskRow.kind == "next_agent",
        AskRow.state == "open", AskRow.work_item_id == work_item_id,
        col(AskRow.proposal)["proposed_by_session_id"].as_string() == proposed_by_session_id,
        col(AskRow.proposal)["flow_agent"].as_string() == flow_agent,
    ).limit(1)).first()


def reopen_launch_ask(
    *, session: Session, row: AskRow, reason: str | None, proposal: Proposal | None = None, folder: str | None = None,
) -> str | None:
    """Publish the actionable card again. A retry requires a new Start click, a Send back's new attempt's included
    (``Handoff.sent_back``). A hand-off's go that a
    coordinator proposal's card recorded reopens that card too, with the user's harness, payer, model, effort
    and Ultracode, unless the coordinator has proposed the agent again since. Each card keeps its own
    start line.

    A go Auto recorded wrote "Started" into its work item's Auto decision log, so the same write adds the line
    that says the agent did not start, and why (``auto_mode.log_auto_not_started_in_transaction``). Answers that
    log's page id for the caller to publish once its write commits, or None. A caller that publishes none leaves
    the page to publish at its next read.

    ``folder`` is the Project's extra folder that stopped the go, with ``reason`` ``extra_folder_unavailable``
    (``Ask.launch_failure_folder``). Every other reopen clears it with the reason it replaces.

    A sub-session's go had no card, since its box opens a fresh ask at each Start. So its ask is withdrawn, which also
    gives its number to the next one. One that continues from a note has its card and reopens like any other."""
    started = proposal_of(row=row)
    if started is not None and started.flow_agent == "sub_session" and row.note_continuation is None:
        if row.state != "withdrawn":
            withdraw_in_transaction(session=session, row=row, reason=reason or "")
        return None
    auto_log_page_id = None
    if row.go_by == "auto":
        from cowork.factory.auto_mode import log_auto_not_started_in_transaction

        auto_log_page_id = log_auto_not_started_in_transaction(session=session, row=row, reason=reason)
    routed = session.get(AskRow, row.go_proposal_ask_id) if row.go_proposal_ask_id else None
    # Older go records can omit pick fields. Keep the card's stored values for those.
    picked = {key: value for key, value in (row.go_pick or {}).items()
              if key in ("flow_agent", "harness", "launch_mode", "model", "effort", "ultracode")}
    if row.state == "open":
        finish_in_transaction(session=session, row=row, state="withdrawn", source="sidecar", reason=reason or "")
    row.state = "open"
    row.opened_at = datetime.now(UTC)
    row.sent_at = row.answered_at = row.closed_at = row.answered_in = row.waited_seconds = row.decision = None
    if proposal is not None:
        row.proposal = proposal.model_dump(mode="json")
    elif row.proposal is not None and row.go_proposal_ask_id is not None and picked:
        # The hand-off keeps its own prompt, including any note following its harness-specific opening.
        line = row.proposal["start_line"]
        heads = row.proposal.get("start_line_heads") or {}
        old_head, new_head = heads.get(row.proposal["harness"]), heads.get(picked.get("harness"))
        if old_head and new_head and line.startswith(old_head):
            line = new_head + line[len(old_head):]
        row.proposal = {**row.proposal, **picked, "start_line": line}
    elif row.proposal is not None and picked:
        # Preserve the user's final selection on the reopened card, using the same
        # display sanitizer as the original. The work item's saved prompt is exact.
        row.proposal = {**row.proposal, **picked, "start_line": row.go_start_line}
    if row.proposal is not None:
        safe = prepare_opening(ask=ask_from_row(row=row))
        row.proposal = safe.proposal.model_dump(mode="json") if safe.proposal else None
    close_port_previews(session=session, ask_id=row.ask_id, opened_seq=row.opened_seq)
    row.go_recorded_at = row.go_used_at = row.go_by = row.go_start_line = row.go_pick = row.launch_session_id = None
    row.go_start_line_without_plugin = row.go_proposal_ask_id = None
    row.memory_level = None
    row.launch_failure_reason = reason
    row.launch_failure_folder = folder
    if row.handoff is not None and row.handoff.get("sent_back") == "starts":
        # A Send back's go held for the opening it made, so the reopened card waits on the person's Start. A new
        # value, since SQLAlchemy does not see a change made inside a JSON column's value.
        row.handoff = {**row.handoff, "sent_back": "waits"}
    ask = ask_from_row(row=row)
    reopened = append_in_transaction(session=session, event=AskOpened(
        **_scope(row=row), source="sidecar", at=row.opened_at,
        data=AskOpenedData(**ask.model_dump()),
    ))
    row.opened_seq = reopened.row.seq
    session.add(row)
    if (
        routed is not None and routed.state == "answered" and routed.decision == "start"
        and routed.go_recorded_at is None and routed.proposal is not None
        and open_proposal_from(
            session=session, owner=routed.user_id, project_id=routed.project_id, work_item_id=routed.work_item_id,
            proposed_by_session_id=routed.proposal["proposed_by_session_id"], flow_agent=routed.proposal["flow_agent"],
        ) is None
    ):
        kept = Proposal.model_validate({**routed.proposal, **picked})
        reopen_launch_ask(session=session, row=routed, reason=reason, proposal=kept)
    return auto_log_page_id


def open_waits(*, session: Session, session_id: str) -> list[AskRow]:
    """The session's open asks that hold the agent, oldest first. The sub-issues' card holds nothing
    (``opened_ahead``), and neither does a question on the agent's Library page."""
    rows = session.exec(select(AskRow).where(
        AskRow.session_id == session_id, AskRow.state == "open", col(AskRow.kind).in_(WAITING_ASK_KINDS),
        col(AskRow.page_id).is_(None),
    ).order_by(col(AskRow.opened_at), col(AskRow.opened_seq), col(AskRow.ask_id))).all()
    return [row for row in rows if not opened_ahead(kind=row.kind, source=row.source)]


def submitted_sign_off(*, row: AskRow) -> bool:
    """An agent's submitted sign-off, which a relaunch, such as a restore after Cowork quits, leaves open: Sign off
    and Send back start the next agent or a redo, so neither needs the process that asked."""
    return bool(row.state == "open" and row.kind == "sign_off" and row.summary and row.handoff
                and row.handoff.get("kind") == "sign_off")


def pending_start_draft(*, row: AskRow) -> bool:
    """A submitted draft takes its answer from the person even when its submitting process is gone."""
    return submitted_sign_off(row=row) and row.handoff is not None and row.handoff.get("flow_agent") == "start_work"


def withdrawable(*, row: AskRow) -> bool:
    """Whether an agent's end, relaunch or interruption withdraws this open ask. A rule card,
    a next-agent ask, a work item change, a tray send's reopen go and a Library page's question outlive the agent."""
    return row.kind not in (
        "next_agent", "rule_proposal", "work_item_change", "coordinator_replace", "coordinator_restart", "writer_reopen",
    ) and not _from_page(row=row)


def open_session_asks(
    *, session: Session, user_id: str, project_id: str, session_id: str | None, harness: Harness | None,
) -> list[AskRow]:
    """The agent's open asks, oldest first: the ones its end, relaunch or
    interruption filters through ``withdrawable``, and End agent's close
    check reads (``cowork.factory.session_end``)."""
    return list(session.exec(select(AskRow).where(
        AskRow.state == "open", AskRow.user_id == user_id, AskRow.project_id == project_id,
        AskRow.session_id == session_id, AskRow.harness == harness,
    ).order_by(AskRow.opened_at, AskRow.opened_seq, AskRow.ask_id)).all())


_ENGINE_TURN_END_REASONS = (*ENGINE_INTERRUPTION_REASONS, "failed")


def _engine_state(*, db: Session, user_id: str, project_id: str, session_id: str | None) -> str | None:
    """Use the same generation-aware state as the snapshot for a Factory-launched engine."""
    if session_id is None:
        return None
    row = db.get(FactorySessionRow, session_id)
    if row is None or (row.user_id, row.project_id) != (user_id, project_id):
        return None
    return row.projection["state"] if row.projection["harness"] == "codex_engine" else None


def _pause_ended_turn(*, session: Session, event: FactoryEvent) -> bool:
    """Whether ``event`` is the end of the turn that a Pause just cancelled in this Code mode agent, whose row goes on
    to its note (``wrap_up_interrupt.ended_turn``)."""
    if event.kind != "turn.ended" or event.data.reason != "interrupt":
        return False
    row = SessionProjection.model_validate(session.get(FactorySessionRow, event.session_id).projection)
    attempt = row.stop_attempt
    return (attempt is not None and attempt.interrupt_turn and attempt.step == "note"
            and row.turn_index == event.data.turn_index)


def _session_done(*, session: Session, session_id: str | None) -> bool:
    """Whether the agent's row, which this write already reduced, reads Done."""
    stored = session.get(FactorySessionRow, session_id) if session_id is not None else None
    return stored is not None and SessionProjection.model_validate(stored.projection).state == "done"


def withdraw_for_session_event(*, session: Session, event: FactoryEvent, keeps_sign_off: bool = False) -> list[str]:
    """An end or relaunch and the withdrawals it causes occupy one stream transaction.

    A launcher's relaunch keeps an agent's submitted sign-off (``submitted_sign_off``), and so does an event with
    ``keeps_sign_off``: Cowork's quit, a Stop in the cloud (``cloud_stops``), and the exit of a process that ran no
    agent, which is Codex's trust step (``session_launches.runs_the_trust_step``) or a relaunch that never came back
    (``session_launches.never_came_back``). The agent still waits at its sign-off, so none of them withdraws it. Any
    other end keeps only a Start work draft (``pending_start_draft``).
    An open ``skill_stop`` follows the sign-off's rule.

    The sub-issues' card (``opened_ahead``) stays through both too, since it opens only once, at the split's
    approval, and the agent's next process asks for the same parts. No turn waits on it, so an interrupted or failed
    turn leaves it open as well. Only an end of the agent withdraws it."""
    if event.kind == "session.launching" and event.source != "launcher":
        return []
    if event.kind == "session.ended" and event.source not in ("launcher", "hook"):
        if (event.source, event.harness) not in (("engine", "codex_engine"), ("anton_stream", "anton")):
            return []
    if event.harness == "codex_engine" and event.kind in {"turn.ended", "interrupted", "failed"}:
        if event.source != "engine" or (event.kind == "turn.ended" and event.data.reason not in _ENGINE_TURN_END_REASONS):
            return []
        state = _engine_state(db=session, user_id=event.user_id, project_id=event.project_id, session_id=event.session_id)
        if state is not None:
            # Projection ran before this hook in the same transaction. A delayed
            # end from a previous launch or turn cannot close a current hold.
            if state not in INACTIVE_SESSION_STATES:
                if not _pause_ended_turn(session=session, event=event):
                    return []
                # The cancelled turn's permission waits for nothing now. Its sign-off waits through the Pause, as a
                # Claude Code or Codex tab's does.
                keeps_sign_off = True
        elif event.kind == "turn.ended":
            # Broker-only sessions can predate any Factory launch.
            latest_turn = session.exec(select(FactoryEventRow).where(
                FactoryEventRow.user_id == event.user_id, FactoryEventRow.project_id == event.project_id,
                FactoryEventRow.session_id == event.session_id, FactoryEventRow.harness == event.harness,
                FactoryEventRow.source == "engine", FactoryEventRow.kind == "turn.started",
            ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()
            if latest_turn and latest_turn.data["turn_index"] != event.data.turn_index:
                return []
    elif event.kind in {"turn.ended", "failed"}:
        return []
    reason = SESSION_WITHDRAWALS.get(event.kind, AGENT_INTERRUPTED)
    if event.kind == "failed" or (event.kind == "turn.ended" and event.data.reason == "failed"):
        reason = AGENT_FAILED
    explicit_end = event.kind == "session.ended" and event.source == "launcher" and event.data.reason == END_AGENT_REASON
    ends_agent = explicit_end or (event.kind == "session.ended" and not keeps_sign_off)
    kept = submitted_sign_off if event.kind == "session.launching" or keeps_sign_off else pending_start_draft
    # A kept card waits for the user while its agent comes and goes: only the user's end (End agent, or the close
    # of its work item) and an end that leaves the agent Done close it. A trust step's exit and a crash that leaves
    # the agent Failed keep it.
    user_end = event.kind == "session.ended" and event.source == "launcher" and event.data.reason in USER_END_REASONS
    closes_kept_cards = user_end or (ends_agent and _session_done(session=session, session_id=event.session_id))
    closed = []
    for row in open_session_asks(
        session=session, user_id=event.user_id, project_id=event.project_id, session_id=event.session_id,
        harness=event.harness,
    ):
        if opened_ahead(kind=row.kind, source=row.source) and not ends_agent:
            continue
        if row.kind == "skill_stop" and not explicit_end and (event.kind == "session.launching" or keeps_sign_off):
            continue
        if row.kind == "kept_ask" and not closes_kept_cards:
            continue
        if withdrawable(row=row) and (explicit_end or not kept(row=row)):
            finish_in_transaction(session=session, row=row, state="withdrawn", source="sidecar", reason=reason, at=event.at)
            closed.append(row.ask_id)
    return closed


def _current_opening(*, db: Session, ask: Ask, user_id: str, project_id: str, launch_seq: int | None,
                     turn_seq: int | None) -> bool:
    events = select(FactoryEventRow).where(
        FactoryEventRow.session_id == ask.session_id, FactoryEventRow.user_id == user_id,
        FactoryEventRow.project_id == project_id,
    ).order_by(col(FactoryEventRow.seq).desc())
    boundaries = db.exec(events.where(session_boundary(FactoryEventRow)).limit(2)).all()
    launch = boundaries[0] if boundaries else None
    if launch and (launch.kind != "session.launching" or launch.harness != ask.harness):
        return False
    if launch_seq is not None and (launch is None or launch.seq != launch_seq):
        return False
    if len(boundaries) > 1 and launch_seq is None:
        return False

    # A turn may be interrupted and resumed without the engine launching a new process.
    turns = events.where(FactoryEventRow.harness == ask.harness)
    if launch is not None:
        turns = turns.where(FactoryEventRow.seq > launch.seq)
    starts = turns.where(FactoryEventRow.kind == "turn.started")
    if ask.harness == "codex_engine":
        starts = starts.where(FactoryEventRow.source == "engine")
    started = db.exec(starts.limit(1)).first()
    if turn_seq is not None and (started is None or started.seq != turn_seq):
        return False
    if ask.harness == "codex_engine":
        state = _engine_state(db=db, user_id=user_id, project_id=project_id, session_id=ask.session_id)
        if state is not None:
            if state in INACTIVE_SESSION_STATES:
                return False
        else:
            terminal_turn = and_(
                FactoryEventRow.kind == "turn.ended",
                col(FactoryEventRow.data)["reason"].as_string().in_(_ENGINE_TURN_END_REASONS),
            )
            if started is not None:
                terminal_turn = and_(terminal_turn, FactoryEventRow.turn_index == started.data["turn_index"])
            terminal = turns.where(FactoryEventRow.source == "engine", or_(
                col(FactoryEventRow.kind).in_(("interrupted", "failed")), terminal_turn,
            ))
            if started is not None:
                terminal = terminal.where(FactoryEventRow.seq > started.seq)
            if db.exec(terminal.limit(1)).first() is not None:
                return False
    else:
        interrupted = db.exec(turns.where(FactoryEventRow.kind == "interrupted").limit(1)).first()
        if interrupted and (started is None or interrupted.seq > started.seq):
            return False
    return started is None or turn_seq is not None or ask.opened_at >= started.at


def record_opening_in_transaction(
    *, db: Session, ask: Ask, user_id: str, project_id: str, source: EventSource,
    source_event_id: str | None = None, tool_name: str | None = None, tool_use_id: str | None = None,
    launch_seq: int | None = None,
    turn_seq: int | None = None, hook_match: dict | None = None,
) -> tuple[Ask | None, bool]:
    """Admit an opening with its event inside the caller's transaction."""
    if ask.state != "open" or any(value is not None for value in (
        ask.sent_at, ask.answered_at, ask.answered_in, ask.decision, ask.answer_chars,
        ask.answer_text, ask.waited_seconds, ask.refused_at, ask.memory_level,
    )):
        raise ValueError("A new ask must be open and unanswered")
    if ask.page_id is not None and (ask.kind != "question" or source != "sidecar" or not ask.item_key or ask.secret):
        raise ValueError("A Library question has a sidecar-owned page and item key")
    if ask.kind == "skill_stop" and (source != "sidecar" or not ask.skill_step_id or not ask.work_item_id):
        raise ValueError("A skill stop belongs to a sidecar stage step")
    if ask.kind != "skill_stop" and ask.skill_step_id is not None:
        raise ValueError("Only a skill stop carries a step id")
    ask = prepare_opening(ask=ask, tool_name=tool_name)
    if ask.kind == "permission" and "inbox" in ask.answerable_in and not (tool_name and tool_name.strip()):
        raise ValueError("A window-answerable permission identifies its tool")
    existing = db.get(AskRow, ask.ask_id)
    if existing is not None:
        if (existing.user_id, existing.project_id, existing.session_id, existing.harness, existing.kind) != (
            user_id, project_id, ask.session_id, ask.harness, ask.kind,
        ):
            raise ValueError("The ask id belongs to another opening")
        return ask_from_row(row=existing), False
    sidecar_owned = (
        source in ("window", "sidecar") and ask.handoff is not None
        or source == "sidecar" and (_from_page(row=ask) or ask.kind in {
            "next_agent", "rule_proposal", "work_item_change", "coordinator_replace", "coordinator_restart",
            "writer_reopen", "kept_ask", "skill_stop",
        })
    )
    if ask.session_id is not None and not sidecar_owned and not _current_opening(
        db=db, ask=ask, user_id=user_id, project_id=project_id, launch_seq=launch_seq, turn_seq=turn_seq,
    ):
        logger.warning("An ask's opening was refused", extra={
            "event": "ask_opening_refused", "session_id": ask.session_id, "source": source, "kind": ask.kind,
            "reason": "not_current_launch_or_turn",
        })
        return None, False
    row = ask_row(ask=ask, user_id=user_id, project_id=project_id, source=source)
    row.hook_match = hook_match
    opened = AskOpened(
        **_scope(row=row), source=source, source_event_id=source_event_id, at=ask.opened_at,
        data=AskOpenedData(**ask.model_dump(), tool_name=tool_name, tool_use_id=tool_use_id),
    )

    def store_opening(transaction: Session, event_row: FactoryEventRow) -> None:
        row.opened_seq = event_row.seq
        transaction.add(row)

    result = append_in_transaction(session=db, event=opened, records=store_opening)
    if not result.stored:
        if (result.row.kind, result.row.user_id, result.row.project_id, result.row.harness) != (
            "ask.opened", user_id, project_id, ask.harness,
        ):
            raise ValueError("The opening event id already belongs to a different event")
        original = db.exec(select(AskRow).where(AskRow.opened_seq == result.row.seq)).one()
        return ask_from_row(row=original), False
    from cowork.factory.kept_asks import supersede_in_transaction

    supersede_in_transaction(session=db, opened=ask, user_id=user_id, project_id=project_id)
    return ask, True


class AskBroker:
    def __init__(self, *, db_uri: str) -> None:
        self.db_uri = db_uri
        self._holds: dict[str, AskHold] = {}

    def open(self, *, ask: Ask, user_id: str, project_id: str, source: EventSource,
             hold: AskHold | None = None, source_event_id: str | None = None,
             tool_name: str | None = None, tool_use_id: str | None = None, launch_seq: int | None = None,
             turn_seq: int | None = None, hook_match: dict | None = None) -> Ask | None:
        """Admit an opening once. A late opening from an ended or replaced launch is ignored."""
        if hold is not None and (ask.session_id is None or _from_page(row=ask)):
            raise ValueError("A sidecar-settled ask has no harness hold")
        with writer_lock(db_uri=self.db_uri):
            with write_transaction(db_uri=self.db_uri) as db:
                admitted, created = record_opening_in_transaction(
                    db=db, ask=ask, user_id=user_id, project_id=project_id, source=source,
                    launch_seq=launch_seq, source_event_id=source_event_id, tool_name=tool_name, tool_use_id=tool_use_id,
                    turn_seq=turn_seq, hook_match=hook_match,
                )
            if hold is not None:
                if created and admitted is not None and "inbox" in admitted.answerable_in:
                    self.attach_hold(ask.ask_id, hold)
                elif admitted is None or self._holds.get(admitted.ask_id) is not hold:
                    _release_waiter(hold)
        if created:
            notifier_for(db_uri=self.db_uri).publish()
        return admitted

    def attach_hold(self, ask_id: str, hold: AskHold) -> None:
        """Called under the store's writer lock, once the opening has committed."""
        self._holds[ask_id] = hold

    def replace_hold(self, *, ask_id: str, hold: AskHold) -> None:
        """Hand an open ask to a new waiter, and release the one that held it. Called under the store's writer
        lock, once the handover has committed."""
        previous = self._holds.pop(ask_id, None)
        if previous is not None and previous is not hold:
            _release_waiter(previous)
        self._holds[ask_id] = hold

    def holding(self, *, ask_id: str) -> bool:
        """Whether an adapter still waits on this ask in this process. Read it under the store's writer lock."""
        return ask_id in self._holds

    def stopped_waiting(self, *, ask_id: str) -> bool:
        """Whether this process holds the ask and its harness no longer waits for an answer to it."""
        hold = self._holds.get(ask_id)
        return hold is not None and not hold.waiting()

    def _drain_stopped(self, *, ask_ids: list[str]) -> None:
        """Read the engine's record of each close it already made, so the record decides how the ask closed.

        The engine marks its waiter closed just before Code writes that record.
        Call it under the writer lock and outside a write transaction.
        """
        from cowork.factory.engine_events import drain_engine_events

        stopped = [ask_id for ask_id in ask_ids if self.stopped_waiting(ask_id=ask_id)]
        if not stopped:
            return
        with read_transaction(db_uri=self.db_uri) as db:
            sessions = db.exec(select(AskRow.session_id).where(
                col(AskRow.ask_id).in_(stopped), AskRow.source == "engine", col(AskRow.session_id).is_not(None),
            ).distinct()).all()
        for session_id in sessions:
            drain_engine_events(db_uri=self.db_uri, session_id=session_id)

    def require_oldest(self, *, session: Session, row: AskRow) -> None:
        """Refuse an answer to an ask that an older ask of the same agent holds (``ask_holders``). Only an ask that
        holds its agent's later asks itself (``queues_inbox_answers``) and a Claude Code permission dialog behind its
        twin are refused: a next-agent card behind an older ask takes its answer, since its agent keeps working."""
        if row.session_id is None or not (queues_inbox_answers(row=row) or claude_permission_dialog(row=row)):
            return
        agent_asks = _open_agent_asks(session=session, agent=row)
        # An ask whose engine no longer waits holds nothing, though its record has yet to close it.
        holders = ask_holders(rows=agent_asks, stopped_waiting=lambda ask_id: self.stopped_waiting(ask_id=ask_id))
        if row.ask_id in holders:
            raise _refused(reason="older_ask_open")

    def _dismiss_kept(self, *, session: Session, row: AskRow, body: object) -> _Reservation:
        """A kept card's Dismiss, the only answer the broker takes for one: Ask again and Answer go through a
        ``kept_ask`` send record, or for a Codex engine agent through ``cowork.factory.engine_kept_line``
        (``cowork.factory.kept_asks.claim_kept_line``). A Dismiss after Ask again or Answer queued the line closes the
        card withdrawn, and the record is refused at its next queued write."""
        if row.state != "open":
            raise window_conflict(row=row)
        try:
            KeptDismiss.model_validate(body)
        except ValidationError:
            raise invalid_answer() from None
        if row.sent_at is None:
            settle_in_transaction(session=session, row=row, decision="dismiss", source="window", answered_in="inbox")
        else:
            finish_in_transaction(session=session, row=row, state="withdrawn", source="window",
                                  reason=DISMISSED_WHILE_SENT)
        return _Reservation(ask_from_row(row=row))

    def _reserve(self, *, session: Session, ask_id: str, body: object, owner_for_mcp: Callable[[], str] | None) -> _Reservation:
        row = _require_row(session=session, ask_id=ask_id)
        if answers_in_chat(row=row):
            raise _in_chat()
        mcp_question = row.source == "mcp" and row.kind == "question"
        # A draft PR ask's allow pushes with the signed-in account's GitHub connection, and a change card's answer
        # and a repository ask's allow change the signed-in account's work items.
        if mcp_question or row.kind in {
            "rule_proposal", "memory_change", "reaches_people", "work_item_change", "kept_ask", "repository_add",
        }:
            if owner_for_mcp is None:
                raise AskError(status_code=401, body={"detail": "signed_in_account_required"})
            if row.user_id != owner_for_mcp():
                raise AskError(status_code=404, body={"detail": "Ask not found"})
        if row.kind == "kept_ask":
            return self._dismiss_kept(session=session, row=row, body=body)
        if row.state != "open" or row.sent_at is not None:
            raise window_conflict(row=row)
        now = datetime.now(UTC)
        if row.kind == "memory_change":
            from cowork.factory.memory_change_asks import MemoryChangeAnswer, stale_change
            from cowork.factory.memory_change_versions import stage_memory_change

            if (row.source != "sidecar" or row.session_id is not None or row.memory_change is None
                    or row.secret or "inbox" not in row.answerable_in):
                raise invalid_answer()
            try:
                choice = MemoryChangeAnswer.model_validate(body)
            except ValidationError:
                raise invalid_answer() from None
            result = stage_memory_change(session=session, row=row, decision=choice.decision,
                                         external_version_id=choice.external_version_id, at=now)
            # Commit an edit discovered during this click before telling the window to reload.
            return _Reservation(ask_from_row(row=row), refusal=stale_change() if result == "stale" else None)
        if row.kind == "rule_proposal":
            from cowork.factory.rule_decisions import decide

            if row.source != "sidecar" or row.secret or "inbox" not in row.answerable_in:
                raise _lost()
            refusal = decide(session=session, db_uri=self.db_uri, row=row, body=body, at=now)
            return _Reservation(ask_from_row(row=row), refusal=refusal)
        if row.kind == "work_item_change":
            from cowork.factory.change_decisions import apply_changes

            if row.source != "sidecar" or row.secret or "inbox" not in row.answerable_in:
                raise _lost()
            apply_changes(session=session, row=row, body=body)
            return _Reservation(ask_from_row(row=row))
        deadline = _apply_deadline(session=session, row=row, now=now, stopped_waiting=self.stopped_waiting(ask_id=ask_id))
        if deadline is not None:
            return _Reservation(ask_from_row(row=row), refusal=deadline)
        if "inbox" not in row.answerable_in or row.secret:
            raise _lost()
        if row.linear_write is not None:
            from cowork.factory.linear_writes import answer_linear

            self.require_oldest(session=session, row=row)
            answer_linear(db=session, row=row, body=body)
            return _Reservation(ask_from_row(row=row))
        validated = validate_answer(row=row, body=body)
        self.require_oldest(session=session, row=row)
        sidecar_settles = _from_page(row=row)
        hold = self._holds.get(ask_id)
        # A draft PR ask whose hook no longer holds it keeps the window's answer for the
        # agent's pr_create_draft call, which reads it (cowork.factory.draft_prs).
        if not sidecar_settles and hold is None and not awaits_draft_pr_call(row=row):
            _lose_hold(session=session, row=row)
            return _Reservation(ask_from_row(row=row), refusal=_lost())
        if hold is not None:
            hold.check(answer=validated.body)
        by_auto = isinstance(validated.body, (PlanAnswer, QuestionAnswer)) and validated.body.by_auto
        auto_log_page_id = None
        if by_auto:
            from cowork.factory.auto_mode import claimed_answer, log_auto_answer_in_transaction, require_auto_answer

            claimed = claimed_answer(body=validated.body)
            require_auto_answer(session=session, row=row, answer=claimed)
            assert claimed is not None
            # The line goes into the log in the write that sends the answer, so no answer of Auto's leaves
            # without one.
            auto_log_page_id = log_auto_answer_in_transaction(session=session, row=row, answer=claimed)
        if isinstance(validated.body, PlanAnswer) and validated.body.restart is not None:
            from cowork.factory.plan_picks import hold_plan_go_in_transaction

            hold_plan_go_in_transaction(
                session=session, row=row, restart=validated.body.restart, note=validated.body.note,
            )
        if hold is not None and row.session_id is not None and hold.records_plan_approval(answer=validated.body):
            # The record a relaunch reads (relaunch._claude_plan_approved and the mode it restores the agent in), as
            # an approved Codex plan's.
            tab = session.get(FactoryHostedTab, row.session_id)
            if tab is not None:
                tab.approved_plan_seq = row.opened_seq
                session.add(tab)
        row.decision = validated.decision
        row.answered_in = "auto" if by_auto else None
        row.answer_chars = validated.answer_chars
        row.answer_text = validated.page_text
        if sidecar_settles:
            from cowork.factory.library import LibraryError, answer_page_question_in_transaction

            try:
                answer_page_question_in_transaction(
                    session=session, ask=row,
                    settle=lambda: finish_in_transaction(session=session, row=row, state="answered", source="window", at=now),
                )
            except LibraryError as error:
                # Nothing is written: the page moved on, or its file holds what Cowork can't keep.
                raise AskError(status_code=409, body={"reason": error.code}) from None
        else:
            row.sent_at = now
            session.add(row)
        return _Reservation(ask_from_row(row=row), hold=hold, body=validated.body, auto_log_page_id=auto_log_page_id)

    def _keep_page_file(self, *, ask_id: str) -> None:
        """Keep an edit someone made in a page question's file as its own version, in its own write, before the
        answer's write reads the page. That version's read may close the ask, and the close then stays even
        though the answer is refused."""
        with read_transaction(db_uri=self.db_uri) as session:
            row = session.get(AskRow, ask_id)
            page_id = row.page_id if row is not None and _from_page(row=row) and row.state == "open" else None
        if page_id is None:
            return
        from cowork.factory.library import PageLocationError, check_page_file

        try:
            check_page_file(db_uri=self.db_uri, page_id=page_id)
        except (OSError, PageLocationError):
            # The answer's own check refuses a file it can't read or place, with its reason.
            logger.warning("Could not check a page question's file before its answer", extra={
                "event": "operation_failed", "operation": "check_page_file",
            })

    def answer(self, *, ask_id: str, body: object, owner_for_mcp: Callable[[], str] | None = None) -> Ask:
        with writer_lock(db_uri=self.db_uri):
            self._drain_stopped(ask_ids=[ask_id])
            self._keep_page_file(ask_id=ask_id)
            with write_transaction(db_uri=self.db_uri) as db:
                reservation = self._reserve(session=db, ask_id=ask_id, body=body, owner_for_mcp=owner_for_mcp)
            if reservation.refusal is not None:
                if reservation.ask.kind in {"rule_proposal", "memory_change"}:
                    notifier_for(db_uri=self.db_uri).publish_state_change()
                    raise reservation.refusal
                self.release_closed(ask_ids=[ask_id])
                self._notify_hold_loss(ask=reservation.ask)
                raise reservation.refusal
            if reservation.ask.kind == "memory_change" and reservation.ask.state == "open":
                from cowork.factory.memory_change_versions import publish_memory_revert

                return ask_from_row(row=publish_memory_revert(db_uri=self.db_uri, ask_id=ask_id))
            if reservation.ask.kind == "rule_proposal":
                from cowork.factory.memory_versions import publish_rule_slots

                try:
                    published = publish_rule_slots(db_uri=self.db_uri, ask_id=ask_id)
                except AskError:
                    notifier_for(db_uri=self.db_uri).publish_state_change()
                    raise
                notifier_for(db_uri=self.db_uri).publish()
                assert published is not None
                return ask_from_row(row=published)
            if reservation.hold is None:
                if reservation.auto_log_page_id is not None:
                    self._publish_auto_log(page_id=reservation.auto_log_page_id)
                if reservation.ask.kind == "work_item_change":
                    from cowork.factory.change_decisions import publish_changed_auto_logs

                    publish_changed_auto_logs(db_uri=self.db_uri, ask_id=ask_id)
                notifier_for(db_uri=self.db_uri).publish()
                if _from_page(row=reservation.ask):
                    from cowork.factory.library import publish_pending_page

                    # The answer's version of the page: the Library reloads it, and its file gets it.
                    notifier_for(db_uri=self.db_uri).publish_state_change()
                    assert reservation.ask.page_id is not None
                    publish_pending_page(db_uri=self.db_uri, page_id=reservation.ask.page_id)
            else:
                # Commit before handing the answer to the adapter. If it cannot
                # confirm receipt, a retry sees the reservation and never resends.
                assert reservation.body is not None
                try:
                    reservation.hold.deliver(answer=reservation.body)
                except HoldLost:
                    self.release(ask_id=ask_id)
                    raise _lost() from None
                except AnswerDropped:
                    self.withdraw(ask_id=ask_id, reason=HOLD_LOST)
                    raise _lost() from None
                except MovedOn:
                    self._withdraw_reservation(ask_id=ask_id)
                    raise _refused(reason="moved_on") from None
                else:
                    self._record_delivery(ask_id=ask_id)
                finally:
                    if reservation.auto_log_page_id is not None:
                        self._publish_auto_log(page_id=reservation.auto_log_page_id)
                    notifier_for(db_uri=self.db_uri).publish_state_change()
            return reservation.ask

    def _publish_auto_log(self, *, page_id: str) -> None:
        """Publish the lines Auto's answer wrote into its work item's decision log: the answer's own, in the
        write that reserved it, and for an answer that did not reach the agent the line that says so, in the
        write that discarded it (``_discard_unconfirmed_answer``)."""
        from cowork.factory.library import publish_pending_page

        publish_pending_page(db_uri=self.db_uri, page_id=page_id)

    def _record_delivery(self, *, ask_id: str) -> None:
        """End the agent's wait once a Claude Code hook ask's answer reaches the harness (Agents §2.2). The ask
        itself stays open until the harness's own record shows which answer won."""
        with write_transaction(db_uri=self.db_uri) as db:
            row = db.get(AskRow, ask_id)
            if row is None or row.state != "open" or row.sent_at is None or row.hook_match is None:
                return
            append_in_transaction(session=db, event=AskSent(
                **_scope(row=row), source="window", at=row.sent_at,
                data=AskSentData(ask_id=row.ask_id, opened_seq=row.opened_seq or None, decision=row.decision),
            ))

    def _withdraw_reservation(self, *, ask_id: str) -> None:
        """Keep the ask open with no answer. The harness's own record of what settled it closes it."""
        with write_transaction(db_uri=self.db_uri) as db:
            row = _require_row(session=db, ask_id=ask_id)
            if row.state == "open":
                row.sent_at = None
                _discard_unconfirmed_answer(session=db, row=row)
                db.add(row)

    def settle_deadlines(self, *, ask_ids: list[str], now: datetime) -> None:
        """Recheck the snapshot's candidates under the same lock as delivery and confirmation. A question whose ten
        minutes have not started (``clock_waits``) starts them once nothing holds it, and expires with the hold's own
        limit (``hold_ends_at``) while something does."""
        changed = []
        tab_only = False
        started = False
        with writer_lock(db_uri=self.db_uri):
            self._drain_stopped(ask_ids=ask_ids)
            with write_transaction(db_uri=self.db_uri) as db:
                for ask_id in ask_ids:
                    row = db.get(AskRow, ask_id)
                    if row is not None and clock_waits(row=row):
                        started |= bool(start_clocks_in_transaction(
                            session=db, agent=row, stopped_waiting=lambda held: self.stopped_waiting(ask_id=held),
                        ))
                        if row.expires_at is None and _hold_ends_at(session=db, row=row) <= now:
                            row.expires_at = now
                    if row is not None and _apply_deadline(
                        session=db, row=row, now=now, stopped_waiting=self.stopped_waiting(ask_id=ask_id),
                    ) is not None:
                        changed.append(ask_id)
                        tab_only |= row.state == "open"
            self.release_closed(ask_ids=changed)
        if tab_only or started:
            notifier_for(db_uri=self.db_uri).publish_state_change()
        elif changed:
            notifier_for(db_uri=self.db_uri).publish()

    def confirm(self, *, ask_id: str) -> Ask:
        return self._close(ask_id=ask_id, state="answered", source="window")

    def answered_in_tab(self, *, ask_id: str, source: EventSource = "agent_view") -> Ask:
        return self._close(ask_id=ask_id, state="answered_in_tab", source=source)

    def expire(self, *, ask_id: str) -> Ask:
        return self._close(ask_id=ask_id, state="expired", source="sidecar")

    def withdraw(self, *, ask_id: str, reason: str) -> Ask:
        return self._close(ask_id=ask_id, state="withdrawn", source="sidecar", reason=reason)

    def supersede_page_question(self, *, ask_id: str, page_id: str) -> Ask:
        return self._close(ask_id=ask_id, state="withdrawn", source="sidecar",
                           reason="A newer version of the page is available", superseded_page_id=page_id)

    def _close(self, *, ask_id: str, state: TerminalState, source: EventSource, reason: str = "",
               superseded_page_id: str | None = None) -> Ask:
        with writer_lock(db_uri=self.db_uri):
            with write_transaction(db_uri=self.db_uri) as db:
                row = _require_row(session=db, ask_id=ask_id)
                if row.state != "open":
                    return ask_from_row(row=row)
                if _from_page(row=row) or superseded_page_id is not None:
                    if not _from_page(row=row) or superseded_page_id != row.page_id or state != "withdrawn":
                        raise window_conflict(row=row)
                if state == "answered" and row.sent_at is None:
                    raise window_conflict(row=row)
                if state == "expired" and not _can_expire(row=row):
                    raise window_conflict(row=row)
                finish_in_transaction(session=db, row=row, state=state, source=source, reason=reason)
                result = ask_from_row(row=row)
            self.release_closed(ask_ids=[ask_id])
        notifier_for(db_uri=self.db_uri).publish()
        return result

    def release(self, *, ask_id: str, hold: AskHold | None = None) -> Ask:
        """Settle an ask whose hold the adapter lost.

        A tab's prompt and a Codex engine's card in the agent's Chat both survive it,
        so the ask stays open for that view alone. Any other ask is withdrawn.
        ``hold`` names the hold that was lost, and the ask stays as it is when another
        hold holds it now, as when a draft PR call took a tab hook's ask over
        (``cowork.factory.draft_prs``) before that hook's request ended.
        """
        with writer_lock(db_uri=self.db_uri):
            with write_transaction(db_uri=self.db_uri) as db:
                row = _require_row(session=db, ask_id=ask_id)
                replaced = hold is not None and self._holds.get(ask_id) is not hold
                if row.state != "open" or _from_page(row=row) or replaced:
                    return ask_from_row(row=row)
                _lose_hold(session=db, row=row)
                result = ask_from_row(row=row)
            self.release_closed(ask_ids=[ask_id])
        self._notify_hold_loss(ask=result)
        return result

    def _notify_hold_loss(self, *, ask: Ask) -> None:
        notifier = notifier_for(db_uri=self.db_uri)
        if ask.state == "open":
            notifier.publish_state_change()
        else:
            notifier.publish()

    def release_closed(self, *, ask_ids: list[str]) -> None:
        with writer_lock(db_uri=self.db_uri):
            for ask_id in ask_ids:
                hold = self._holds.pop(ask_id, None)
                if hold is not None:
                    _release_waiter(hold)

    def recover(self) -> None:
        """Settle holds from the previous process before serving the first snapshot.

        A Codex engine's records close its asks first: the replay reads an
        answer the agent's Chat or the Inbox gave before the quit, the user's
        Stop, and the quit's own marker. Only an ask the replay leaves open closes
        here as "Cowork restarted", as after a crash. An Anton agent's
        question waited in the previous process's memory, so it closes here
        the same way. A Codex tab's hook ask, a sent one included, turns
        tab-only, since its call ended with the previous process, unless the
        agent's hooks showed it moved past a sent one (``_lose_hold``). A
        hand-off's card and the sub-issues' card (``opened_ahead``) had no
        hold in the previous process, so both stay open. So does a kept card,
        and a Codex engine agent's card whose line the previous process was
        sending takes a new click, unless Code already queued the line, which
        answers the card. Its question that closes here stays as a kept card,
        since no relaunch of a tab keeps it later, unless the user was
        stopping the agent.
        """
        from cowork.factory.engine_events import drain_engine_events
        from cowork.factory.engine_kept_line import cards_with_queued_lines
        from cowork.factory.kept_asks import clear_kept_sent, keep_in_transaction

        with read_transaction(db_uri=self.db_uri) as db:
            engine_sessions = db.exec(select(AskRow.session_id).where(
                AskRow.state == "open", AskRow.kind != "kept_ask", AskRow.harness == "codex_engine",
                col(AskRow.session_id).is_not(None),
            ).distinct()).all()
        for session_id in engine_sessions:
            try:
                drain_engine_events(db_uri=self.db_uri, session_id=session_id)
            except Exception:
                logger.exception("Could not replay a Codex engine session before closing its asks", extra={
                    "event": "operation_failed", "operation": "recover_engine_asks", "session_id": session_id,
                })
        queued_cards = cards_with_queued_lines(db_uri=self.db_uri)
        with writer_lock(db_uri=self.db_uri):
            changed = []
            tab_only = False
            with write_transaction(db_uri=self.db_uri) as db:
                rows = db.exec(select(AskRow).where(AskRow.state == "open")).all()
                for row in rows:
                    if (row.kind == "skill_stop" or _from_page(row=row) or row.handoff is not None
                            or opened_ahead(kind=row.kind, source=row.source)):
                        continue
                    if row.kind == "kept_ask":
                        # A hosted tab's card stays Sent for its send record, which outlives this process.
                        if row.harness != "codex_engine" or row.sent_at is None:
                            continue
                        if row.ask_id in queued_cards:
                            finish_in_transaction(session=db, row=row, state="answered", source="window",
                                                  answered_in="inbox")
                        else:
                            clear_kept_sent(row=row)
                            db.add(row)
                        changed.append(row.ask_id)
                        continue
                    if claude_dialog(row=row):
                        if row.answerable_in == ["tab"] or row.sent_at is not None:
                            # Claude Code may have applied a sent answer already. Its transcript says which
                            # answer it applied, and the conversation's next hook reads it
                            # (cowork.factory.claude_permission_asks._settle).
                            continue
                        tab_only_in_transaction(session=db, row=row)
                        tab_only = True
                    elif row.harness == "codex_tab" and row.source == "hook" and row.kind in ("permission", "question"):
                        if row.answerable_in == ["tab"] and row.sent_at is None:
                            continue
                        # The previous process's call ended with it, so Codex shows its own prompt. A sent answer
                        # may never have reached Codex, and only the tab can answer now.
                        _lose_hold(session=db, row=row)
                        tab_only = True
                    elif held_by_tool_call(row=row) or awaits_draft_pr_call(row=row) or (
                        row.harness == "codex_engine" and withdrawable(row=row)
                    ) or (answers_in_chat(row=row) and withdrawable(row=row)):
                        finish_in_transaction(session=db, row=row, state="withdrawn", reason=COWORK_RESTARTED, source="sidecar",
                                              starts_clocks=False)
                        if row.harness == "codex_engine" and not _engine_stopping(session=db, session_id=row.session_id):
                            keep_in_transaction(session=db, row=row, cut="quit", reason=COWORK_RESTARTED)
                    else:
                        continue
                    changed.append(row.ask_id)
            # A restored store can have fewer rows than the previous process had waiters.
            self.release_closed(ask_ids=list(self._holds))
        notifier = notifier_for(db_uri=self.db_uri)
        if tab_only:
            notifier.publish_state_change()
        elif changed:
            notifier.publish()


_brokers: dict[str, AskBroker] = {}
_brokers_lock = Lock()


def get_ask_broker(*, db_uri: str) -> AskBroker:
    # An HTTP handler can get its broker on the event loop. The registry lock
    # only protects object construction, and never waits for a database writer.
    with _brokers_lock:
        if db_uri not in _brokers:
            _brokers[db_uri] = AskBroker(db_uri=db_uri)
        return _brokers[db_uri]
