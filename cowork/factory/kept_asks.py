"""Kept cards: an ask that a restart, a quit or the ten-minute limit cut off, copied into the Inbox as a
``kept_ask`` card that its agent no longer waits on.

Four points keep a cut-off ask. A quitting exit receipt keeps what it withdraws itself and what the dying process
closed after desktop main hung it up (``keep_quit_closes_in_transaction``). A restore or resume after a crash or a
quit keeps what the relaunch withdraws and what the previous launch closed after its last turn started, or after
that turn's own end when the agent's hooks reported one (``keep_relaunch_closes_in_transaction``). A Codex engine
agent has no tab to restore, so the end of a turn that a quit or a crash cut keeps the turn's questions
(``keep_engine_closes_in_transaction``), and Cowork's next start keeps a question still open then
(``ask_broker.AskBroker.recover``). The deadline of a tool call that waits on the user keeps what it expires
(``keep_in_transaction`` with cut ``timeout``, from ``ask_broker._apply_deadline``).

A card offers Ask again and Dismiss, and Answer on a question whose answer can't have reached its agent. Dismiss
goes through the answer route (``ask_broker.AskBroker._reserve``). Ask again and Answer go through a ``kept_ask``
send record, whose create claims the card (``claim_kept_line``) and whose later moves settle it
(``settle_kept_record_in_transaction``). A Codex engine agent has no tab to type into, so its card's Ask again and
Answer go through the answer route, and Code takes the line (``cowork.factory.engine_kept_line``).
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from datetime import datetime, timedelta

from sqlmodel import Session, col, select
from sqlmodel.sql.expression import SelectOfScalar

from cowork.coding.redaction import MAX_SANITIZED_STRING_CHARS
from cowork.factory.ask_answers import hook_plan
from cowork.factory.ask_broker import (
    AGENT_DISCONNECTED, AGENT_INTERRUPTED, COWORK_RESTARTED, HOLD_LOST, RELAUNCH_WITHDRAW_REASON, SESSION_WITHDRAWALS,
    finish_in_transaction, record_opening_in_transaction,
)
from cowork.factory.ask_records import (
    Ask, AskQuestion, HookMatch, KeptAsk, KeptDraftPr, KeptDraftPrHead, KeptLinear, KeptPlan, KeptQuestions, KeptShown,
    draft_pr_of, linear_kind_of, opened_ahead,
)
from cowork.factory.contract import (
    ASK_PLAN_MAX_CHARS, HOSTED_HARNESSES, LINEAR_CREATE_TOOL, LINEAR_UPDATE_TOOL, KeptAction, KeptCut, KeptOnQuit, KeptShows,
    RelaunchIntent,
)
from cowork.factory.events import TurnEnded
from cowork.factory.models import AskRow, FactoryEventRow, FactoryHostedExit, FactorySendRecordRow
from cowork.factory.write_path import read_transaction
from cowork.factory.send_record_contracts import (
    KEPT_DRAFT_PR_ASK_AGAIN_LINE, KEPT_LINEAR_ASK_AGAIN_LINE, KEPT_PLAN_ASK_AGAIN_LINE, KEPT_QUESTION_ANSWER_LINE,
    KEPT_QUESTION_ASK_AGAIN_LINE, SEND_RECORD_TEXT_MAX_CHARS, KeptAnswerLine, KeptLine,
)

#: The keepable closes of an ask whose Inbox answer was sent and never confirmed: its card offers no Answer.
UNCONFIRMED_ANSWER_CLOSES: frozenset[str] = frozenset({
    "Answer source unconfirmed", "Answer delivery was not confirmed",
})
#: The withdrawal reasons a keep point keeps: the closes a crash, a quit or a lost process writes. The reason alone
#: leaves out most of the user's own ends: an Esc ("Request canceled", or the tab's own answer), /clear or /resume
#: ("Conversation ended"), Drop or Done ("work item dropped", "withdrawn at close"), and a newer ask that replaced the
#: card ("Superseded by a newer request"). Nor is an agent's own close kept ("Agent withdrew the question", "Agent
#: withdrew the request"). End agent and /exit write "Agent ended", which this set holds, so other guards keep their
#: asks out. After End agent, the exit receipt keeps nothing (``ended_by_user_in_transaction`` in
#: ``hosted_tabs._project_exit``), and ``relaunch_keeps`` refuses the Reopen. After /exit, ``relaunch_keeps``
#: refuses a Resume after exit code 0 and a Reopen, and the quit's look-back reads no close from more than a second
#: before desktop main's hang-up (``quit_cutoff``). An ``expired`` close is kept only at the deadline.
KEEPABLE_CLOSES: frozenset[str] = frozenset({
    SESSION_WITHDRAWALS["session.ended"], AGENT_DISCONNECTED, HOLD_LOST, AGENT_INTERRUPTED, RELAUNCH_WITHDRAW_REASON,
    COWORK_RESTARTED,
}) | UNCONFIRMED_ANSWER_CLOSES
#: How far before desktop main's hang-up a quit's look-back reaches, which absorbs rounding to milliseconds and a
#: sub-second clock step.
QUIT_CLOSE_MARGIN = timedelta(seconds=1)
#: How far past its receipt a quit's hang-up time may read before the look-back ignores it.
_HUNG_UP_AFTER_RECEIPT = timedelta(seconds=5)
#: The longest ``{time}`` a line names, "Sep 30, 12:59 PM", which ``answer_max_chars`` reserves.
_LONGEST_TIME_CHARS = len("Sep 30, 12:59 PM")
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


class KeptAnswerInvalid(Exception):
    """A kept question's answer that its questions or its length bound refuse."""


def kept_ask_id(original_ask_id: str) -> str:
    """The kept card's id: one per original, and within ``ASK_ID_MAX_CHARS`` whatever the original's length."""
    return "kept-" + hashlib.sha256(original_ask_id.encode()).hexdigest()[:40]


def keepable(*, row: AskRow) -> bool:
    """Whether a cut would keep ``row`` as a card, by what it is: a plan, a question or a draft PR or Linear request
    of a Claude Code or Codex tab agent, or a Codex engine agent's ``ask_user`` question. Never a Library page's
    question, a secret ask, a subagent's or a teammate's dialog, the sub-issues' card or an ask of no agent."""
    if row.session_id is None:
        return False
    if row.harness == "codex_engine":
        # The engine closes its own approvals and questions, and its Chat shows them.
        if row.kind != "question" or row.source != "mcp":
            return False
    elif row.harness not in HOSTED_HARNESSES:
        return False
    if row.secret or row.page_id is not None:
        return False
    if row.hook_match is not None and HookMatch.model_validate(row.hook_match).agent:
        return False
    match row.kind:
        case "plan_review":
            return bool(row.plan)
        case "question":
            # A Claude Code MCP server's form holds no questions, so no card could show it.
            return bool(row.questions) and row.source in ("mcp", "hook")
        case "reaches_people":
            return not opened_ahead(kind=row.kind, source=row.source) and (
                row.draft_pr is not None or row.linear_write is not None
            )
    return False


def _shown(*, row: AskRow) -> KeptShown:
    if row.kind == "plan_review":
        assert row.plan is not None
        bound = ASK_PLAN_MAX_CHARS if hook_plan(row=row) else MAX_SANITIZED_STRING_CHARS
        return KeptPlan(plan=row.plan, plan_truncated=len(row.plan) >= bound)
    if row.kind == "question":
        return KeptQuestions(questions=[AskQuestion.model_validate(question) for question in row.questions])
    draft = draft_pr_of(row=row)
    if draft is not None:
        return KeptDraftPr(draft_pr=KeptDraftPrHead(
            repo=draft.repo, head=draft.head, base=draft.base, title=draft.title,
        ))
    linear_kind = linear_kind_of(row=row)
    assert linear_kind is not None
    return KeptLinear(linear_kind=linear_kind, summary=row.summary)


def answer_max_chars(*, questions: list[AskQuestion]) -> int:
    """The most code points the typed text of a kept question's answers may hold: the record's bound less the
    longest line around it, with the longest ``{time}``, every option label of every question and each question's
    ``Question {n}: `` and separator. Any choice of options then fits, and the window counts only the typed text."""
    head = len(KEPT_QUESTION_ANSWER_LINE.format(time="x" * _LONGEST_TIME_CHARS, answer=""))
    reserve = head + sum(
        len(f"Question {number}: ") + sum(len(option.label) + len(", ") for option in question.options) + len("; ")
        for number, question in enumerate(questions, start=1)
    )
    return SEND_RECORD_TEXT_MAX_CHARS - reserve


def _kept(*, row: AskRow, cut: KeptCut, reason: str | None) -> KeptAsk:
    shown = _shown(row=row)
    may_have_reached = row.sent_at is not None or reason in UNCONFIRMED_ANSWER_CLOSES
    actions: list[KeptAction] = ["ask_again", "dismiss"]
    max_chars = None
    # A Codex tab's own question waits on Codex's prompt, which takes no typed line as its answer.
    answers_by_line = row.source == "mcp" or (row.source == "hook" and row.harness == "claude_code")
    if isinstance(shown, KeptQuestions) and answers_by_line and not may_have_reached:
        room = answer_max_chars(questions=shown.questions)
        if room >= 1:
            actions = ["answer", "ask_again", "dismiss"]
            max_chars = room
    return KeptAsk(
        kept_from=row.ask_id, original_kind=row.kind, original_opened_at=row.opened_at, cut=cut, shown=shown,
        actions=actions, answer_max_chars=max_chars, answer_may_have_reached=may_have_reached,
    )


def keep_in_transaction(*, session: Session, row: AskRow, cut: KeptCut, reason: str | None) -> str | None:
    """Open the kept card of ``row``, which a cut just closed with ``reason``, in the caller's write, and return
    its id; None when ``row`` is not one a cut keeps. A second keep of the same original finds its card."""
    if not keepable(row=row):
        return None
    if row.state == "expired":
        if cut != "timeout":
            return None
    elif row.state != "withdrawn" or reason not in KEEPABLE_CLOSES:
        return None
    assert row.session_id is not None and row.harness is not None
    card = Ask(
        ask_id=kept_ask_id(row.ask_id), kind="kept_ask", session_id=row.session_id, work_item_id=row.work_item_id,
        harness=row.harness, summary=row.summary, answerable_in=["inbox"], kept=_kept(row=row, cut=cut, reason=reason),
    )
    opened, _ = record_opening_in_transaction(
        db=session, ask=card, user_id=row.user_id, project_id=row.project_id, source="sidecar",
    )
    assert opened is not None
    return opened.ask_id


def kept_card_opened(*, db_uri: str, original_ask_id: str) -> bool:
    """Whether a cut kept ``original_ask_id`` as a card."""
    with read_transaction(db_uri=db_uri) as db:
        return db.exec(select(AskRow.ask_id).where(AskRow.kept_from == original_ask_id)).first() is not None


def _keep_closes(*, session: Session, closes: Iterable[FactoryEventRow], cut: KeptCut) -> list[str]:
    """Keep each original that an ``ask.withdrawn`` of ``closes`` closed and that is still withdrawn. An ``ask_user``
    question that the bridge's restart retry asked again is left out: the retry stands in for it, and a cut keeps the
    retry on its own."""
    # mcp_questions reads kept cards (``kept_card_opened``), so the retry's id comes through a local import.
    from cowork.factory.mcp_questions import retry_ask_id

    kept = []
    for event in closes:
        row = session.get(AskRow, event.data.get("ask_id"))
        if row is None or row.state != "withdrawn" or row.session_id != event.session_id:
            continue
        if session.get(AskRow, retry_ask_id(call_id=row.ask_id)) is not None:
            continue
        card = keep_in_transaction(session=session, row=row, cut=cut, reason=event.data.get("reason"))
        if card is not None:
            kept.append(card)
    return kept


def _withdrawals(*, launch: FactoryEventRow) -> SelectOfScalar[FactoryEventRow]:
    return select(FactoryEventRow).where(
        FactoryEventRow.session_id == launch.session_id, FactoryEventRow.user_id == launch.user_id,
        FactoryEventRow.project_id == launch.project_id, FactoryEventRow.seq > launch.seq,
        FactoryEventRow.kind == "ask.withdrawn",
    ).order_by(col(FactoryEventRow.seq))


def quit_cutoff(*, launch: FactoryEventRow, receipt: FactoryHostedExit) -> datetime | None:
    """The earliest close a quitting receipt's look-back keeps: desktop main's hang-up less ``QUIT_CLOSE_MARGIN``.
    None when the receipt has no hang-up time, or one before this launch began or past the receipt itself, which no
    real hang-up gives."""
    hung_up_at = receipt.hung_up_at
    if hung_up_at is None or hung_up_at < launch.received_at or hung_up_at > receipt.at + _HUNG_UP_AFTER_RECEIPT:
        return None
    return hung_up_at - QUIT_CLOSE_MARGIN


def keep_quit_closes_in_transaction(
    *, session: Session, launch: FactoryEventRow, receipt: FactoryHostedExit,
) -> list[str]:
    """Keep what the dying process of ``launch`` closed after desktop main hung it up for a quit: its tool calls'
    disconnects, its SessionEnd hook's ends and its lost holds."""
    cutoff = quit_cutoff(launch=launch, receipt=receipt)
    if cutoff is None:
        return []
    closes = session.exec(_withdrawals(launch=launch).where(FactoryEventRow.received_at >= cutoff)).all()
    return _keep_closes(session=session, closes=closes, cut="quit")


def keep_withdrawn_in_transaction(*, session: Session, ask_ids: Iterable[str], cut: KeptCut, reason: str) -> list[str]:
    """Keep each of ``ask_ids``, which a session event of the caller's write just withdrew with ``reason``."""
    kept = []
    for ask_id in ask_ids:
        row = session.get(AskRow, ask_id)
        if row is None:
            continue
        card = keep_in_transaction(session=session, row=row, cut=cut, reason=reason)
        if card is not None:
            kept.append(card)
    return kept


def relaunch_keeps(*, intent: RelaunchIntent, previous: FactoryEventRow, receipt: FactoryHostedExit | None) -> bool:
    """Whether a relaunch keeps what cut the previous launch off: a restore or a resume after a crash, which left no
    exit receipt for that launch, after a quit, or, for a resume, after a non-zero exit. A Reopen follows the user's
    own end, and Start again follows Codex's trust step."""
    if intent not in ("restore", "resume"):
        return False
    if receipt is None or receipt.launch_seq != previous.seq:
        return True
    return receipt.quitting or (intent == "resume" and receipt.exit_code not in (None, 0))


def keep_relaunch_closes_in_transaction(
    *, session: Session, previous: FactoryEventRow, relaunch_seq: int,
) -> list[str]:
    """Keep what the previous launch closed after its last turn started and before the relaunch: ``recover()``'s
    closes at Cowork's next start, and the dying process's closes. When the agent's own hooks report that turn's
    end, only the closes after that end count: the process outlived an earlier close, as after an MCP reconnect
    closed a question, so the restart didn't cut it. A sidecar's or a launcher's turn end is no such report."""
    events = _withdrawals(launch=previous).where(FactoryEventRow.seq < relaunch_seq)
    launch_events = select(col(FactoryEventRow.seq)).where(
        FactoryEventRow.session_id == previous.session_id, FactoryEventRow.user_id == previous.user_id,
        FactoryEventRow.project_id == previous.project_id, FactoryEventRow.seq > previous.seq,
        FactoryEventRow.seq < relaunch_seq,
    ).order_by(col(FactoryEventRow.seq).desc()).limit(1)
    since = session.exec(launch_events.where(FactoryEventRow.kind == "turn.started")).first()
    turn_end = session.exec(launch_events.where(
        FactoryEventRow.kind == "turn.ended", col(FactoryEventRow.source).not_in(("sidecar", "launcher")),
        FactoryEventRow.seq > (since or previous.seq),
    )).first()
    since = turn_end or since
    if since is not None:
        events = events.where(FactoryEventRow.seq > since)
    return _keep_closes(session=session, closes=session.exec(events).all(), cut="restart")


def keep_engine_closes_in_transaction(*, session: Session, launch: FactoryEventRow, ended: TurnEnded) -> list[str]:
    """Keep the questions that closed inside the Codex engine turn that ``ended``, which a quit or a crash cut
    (``interrupted``), in the caller's write. The engine's process and its MCP bridge die with Cowork, so the
    question may have closed before this end, as "Agent disconnected" or "Cowork restarted". A user's Stop ends its
    turn as ``interrupt``, and keeps nothing. The caller leaves out a turn that a quit cut while a Stop was still
    stopping it."""
    if ended.data.reason != "interrupted":
        return []
    started = session.exec(select(FactoryEventRow).where(
        FactoryEventRow.session_id == launch.session_id, FactoryEventRow.user_id == launch.user_id,
        FactoryEventRow.project_id == launch.project_id, FactoryEventRow.seq > launch.seq,
        FactoryEventRow.source == "engine", FactoryEventRow.kind == "turn.started",
    ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()
    if started is None or started.data["turn_index"] != ended.data.turn_index:
        return []
    closes = session.exec(_withdrawals(launch=launch).where(FactoryEventRow.seq > started.seq)).all()
    return _keep_closes(session=session, closes=closes, cut="quit")


def supersede_in_transaction(*, session: Session, opened: Ask, user_id: str, project_id: str) -> None:
    """Close the unsent kept cards of ``opened``'s agent that ``opened`` replaces: a new plan closes a kept plan, and
    a new draft PR request closes a kept draft PR request."""
    shows: KeptShows | None = None
    if opened.kind == "plan_review":
        shows = "plan"
    elif opened.kind == "reaches_people" and opened.draft_pr is not None:
        shows = "draft_pr"
    if shows is None or opened.session_id is None:
        return
    for card in session.exec(select(AskRow).where(
        AskRow.kind == "kept_ask", AskRow.state == "open", col(AskRow.sent_at).is_(None),
        AskRow.user_id == user_id, AskRow.project_id == project_id, AskRow.session_id == opened.session_id,
        col(AskRow.kept)["shown"]["shows"].as_string() == shows,
    )).all():
        finish_in_transaction(session=session, row=card, state="withdrawn", source="sidecar",
                              reason="Superseded by a newer request")


def _line_time(*, opened_at: datetime, now: datetime) -> str:
    """``opened_at`` in ``now``'s zone as ``h:mm AM``, with ``Mon D, `` before it on an earlier day. English, built
    without ``%-I``, which Windows can't format."""
    local = opened_at.astimezone(now.tzinfo)
    clock = f"{local.hour % 12 or 12}:{local.minute:02d} {'AM' if local.hour < 12 else 'PM'}"
    if local.date() < now.date():
        return f"{_MONTHS[local.month - 1]} {local.day}, {clock}"
    return clock


def _checked_answer(*, questions: list[AskQuestion], line: KeptAnswerLine, max_chars: int) -> list[str]:
    """Each answered question's part of the line, in question order, after the checks the answer route runs on a
    question's answer. A kept card may leave a question unanswered."""
    by_index = {item.index: item for item in line.answers}
    if len(by_index) != len(line.answers) or any(index >= len(questions) for index in by_index):
        raise KeptAnswerInvalid
    parts = []
    typed = 0
    for index in sorted(by_index):
        question, item = questions[index], by_index[index]
        if not question.multi_select and len(item.values) > 1:
            raise KeptAnswerInvalid
        if any(value not in {option.label for option in question.options} for value in item.values):
            raise KeptAnswerInvalid
        if item.text is not None and question.options and not question.is_other:
            raise KeptAnswerInvalid
        if item.text is not None:
            typed += len(item.text)
            parts.append(item.text)
        else:
            parts.append(", ".join(item.values))
    if typed > max_chars:
        raise KeptAnswerInvalid
    if len(questions) == 1:
        return parts
    return [f"Question {index + 1}: {part}" for index, part in zip(sorted(by_index), parts, strict=True)]


def sent_line_start(*, row: AskRow) -> str:
    """How the line of a Sent question card begins, rebuilt from its claim. The card doesn't keep the answer's words, so
    an answer's line ends here before them."""
    assert row.sent_at is not None
    kept = KeptAsk.model_validate(row.kept)
    time = _line_time(opened_at=kept.original_opened_at, now=row.sent_at.astimezone())
    if row.decision == "answer":
        return KEPT_QUESTION_ANSWER_LINE.format(time=time, answer="")
    return KEPT_QUESTION_ASK_AGAIN_LINE.format(time=time)


def kept_line(*, kept: KeptAsk, line: KeptLine, now: datetime) -> str:
    """The line a kept card's click types into its agent. ``now`` is the machine's local time, whose zone and day
    ``{time}`` reads."""
    time = _line_time(opened_at=kept.original_opened_at, now=now)
    shown = kept.shown
    if isinstance(line, KeptAnswerLine):
        assert isinstance(shown, KeptQuestions) and kept.answer_max_chars is not None
        parts = _checked_answer(questions=shown.questions, line=line, max_chars=kept.answer_max_chars)
        return KEPT_QUESTION_ANSWER_LINE.format(time=time, answer="; ".join(parts))
    match shown:
        case KeptPlan():
            return KEPT_PLAN_ASK_AGAIN_LINE
        case KeptQuestions():
            return KEPT_QUESTION_ASK_AGAIN_LINE.format(time=time)
        case KeptDraftPr():
            return KEPT_DRAFT_PR_ASK_AGAIN_LINE.format(time=time)
        case KeptLinear():
            tool = LINEAR_UPDATE_TOOL if shown.linear_kind == "update" else LINEAR_CREATE_TOOL
            return KEPT_LINEAR_ASK_AGAIN_LINE.format(time=time, tool=tool)


def claim_kept_line(*, session: Session, owner: str, project_id: str, ask_id: str, session_id: str, line: KeptLine,
                    at: datetime) -> str | None:
    """Claim the owner's open kept card ``ask_id`` for a send of ``line`` to the agent of ``session_id``, in the
    caller's write, and return the line. The card reads Sent until a hosted tab's send record settles it
    (``settle_kept_record_in_transaction``), or Code takes or refuses a Codex engine agent's line
    (``cowork.factory.engine_kept_line``). None when the card isn't that agent's open, unsent card, or
    doesn't offer ``line``'s decision. Raises ``KeptAnswerInvalid`` for an answer its questions refuse."""
    row = session.exec(select(AskRow).where(
        AskRow.ask_id == ask_id, AskRow.kind == "kept_ask", AskRow.state == "open", col(AskRow.sent_at).is_(None),
        AskRow.user_id == owner, AskRow.project_id == project_id, AskRow.session_id == session_id,
    )).first()
    if row is None:
        return None
    kept = KeptAsk.model_validate(row.kept)
    if line.decision not in kept.actions:
        return None
    text = kept_line(kept=kept, line=line, now=at.astimezone())
    typed = [item.text for item in line.answers if item.text is not None] if isinstance(line, KeptAnswerLine) else []
    row.sent_at = at
    row.decision = line.decision
    # As on any question, the ask keeps only the typed answer's length, and the record drops its words at Enter.
    row.answer_chars = sum(map(len, typed)) if typed else None
    session.add(row)
    return text


def card_holds_record(*, session: Session, record: FactorySendRecordRow) -> bool:
    """Whether the kept card a queued ``kept_ask`` record claimed is still open and Sent for it: the same owner,
    project and agent. A Dismiss, a Drop, End agent or a done exit that closed the card refuses the record."""
    if record.ask_id is None:
        return False
    row = session.get(AskRow, record.ask_id)
    return (row is not None and row.kind == "kept_ask" and row.state == "open" and row.sent_at is not None
            and (row.user_id, row.project_id, row.session_id) == (record.owner_user_id, record.project_id,
                                                                   record.session_id))


def settle_kept_record_in_transaction(*, session: Session, record: FactorySendRecordRow) -> bool:
    """Settle the kept card of a ``kept_ask`` record that just moved, in the caller's write, and return whether the
    card changed. Cowork's Enter (``written``) answers the card with the click's decision. A record that closed
    unsent clears the card's Sent mark, so the card takes a new click."""
    if record.box != "kept_ask" or record.ask_id is None:
        return False
    row = session.get(AskRow, record.ask_id)
    if row is None or row.kind != "kept_ask" or row.state != "open" or row.sent_at is None:
        return False
    if record.state == "written":
        finish_in_transaction(session=session, row=row, state="answered", source="window", answered_in="inbox")
        return True
    if record.state in ("tab_gone", "removed"):
        clear_kept_sent(row=row)
        session.add(row)
        return True
    return False


def clear_kept_sent(*, row: AskRow) -> None:
    """Make an open kept card clickable again: its line never reached the agent."""
    row.sent_at = None
    row.decision = None
    row.answer_chars = None


def kept_on_quit(*, open_asks: Iterable[AskRow]) -> KeptOnQuit:
    """What a quit now would keep of an agent whose open asks are ``open_asks``, and its kept cards already open, by
    what each shows. The quit dialog names the sum."""
    counts: dict[KeptShows, int] = {"plan": 0, "questions": 0, "draft_pr": 0, "linear_write": 0}
    for row in open_asks:
        if row.kind == "kept_ask":
            counts[KeptAsk.model_validate(row.kept).shown.shows] += 1
        elif keepable(row=row):
            counts[_shown(row=row).shows] += 1
    return KeptOnQuit(plans=counts["plan"], questions=counts["questions"],
                      requests=counts["draft_pr"] + counts["linear_write"])
