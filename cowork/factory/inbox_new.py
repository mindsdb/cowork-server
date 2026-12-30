"""Which events mark an Inbox entry New, the line each one sets, and the entry's read state.

One rule, keyed by event kind and transition, runs inside the write that
stores each event (``cowork.factory.event_stream._append``). An event on the
list marks its work item's entry New with a line code and its values, and the
newest mark's line wins. Every other event, and every event without a work
item, marks nothing. The window renders the line through ``t()`` from the code
and values, and opening the entry moves ``last_read_seq`` past the mark.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlmodel import Session, col, select

from cowork.factory.ask_records import AskKind
from cowork.factory.contract import CLAUDE_TRUST_WAIT_FOLDER_MAX_CHARS
from cowork.factory.events import SessionTrustPendingData
from cowork.factory.models import (
    AskRow,
    FactoryEventRow,
    FactoryInboxReadState,
    FactorySessionRow,
    FactoryWorkItemMember,
    FactoryWorkItemRow,
    MailMessage,
)
from cowork.factory.stage_steps import steps_for_session
from cowork.factory.session_state import SessionProjection
from cowork.factory.work_item_contracts import CLOSED_WORK_ITEM_STATES, FlowAgent, SubSessionLink

logger = logging.getLogger(__name__)

#: The ask kinds whose opening marks New and brings a reminded work item back.
#: Rule cards, outside-edit cards, change cards and close cards stay quiet.
NEW_ASK_KINDS: frozenset[AskKind] = frozenset({
    "permission", "question", "plan_review", "next_agent", "sign_off", "skill_stop", "reaches_people",
})

#: The event kinds the rule reads; each one's transition decides whether it marks.
INBOX_NEW_KINDS = frozenset({
    "ask.opened", "session.trust_pending", "waiting.user", "report.written", "limit.resume_needed", "failed",
    "interrupted", "pr.state", "ci.state", "part.state", "mail.wake_blocked", "tray_send.changed", "stopped",
})

#: Mirrored in cowork's src/shared/factory-contract.ts (``InboxNewLineCode``),
#: whose ``factoryInbox`` catalogs hold each code's text under ``newLine.<code>``.
NewLineCode = Literal[
    "ask.permission.command", "ask.permission.file_write", "ask.permission.network", "ask.permission.tool",
    "ask.question", "ask.plan_review", "ask.next_agent", "ask.next_agent_final", "ask.next_agent_ended",
    "ask.next_agent_sent_back", "ask.sign_off", "ask.skill_stop", "ask.reaches_people", "ask.draft_pr",
    "ask.linear_ticket", "ask.linear_sub_issues", "ask.linear_update",
    "trust_pending", "setup_pending", "waiting", "report.findings", "report.plan", "report.answer",
    "pr.opened", "pr.merged", "pr.closed", "ci.failing", "ci.passing_again", "part.done", "part.failed",
    "failed", "interrupted", "resume_needed", "mail.stopped", "mail.loop_stopped", "mail.permission_class",
    "notes_answered", "reminder_due", "stopped_by",
]
_NEW_LINE_CODES: frozenset[str] = frozenset(get_args(NewLineCode))


class NewLineParams(BaseModel):
    """A New line's values. The window names each agent by its flow agent's label."""

    model_config = ConfigDict(extra="forbid")

    #: The agent the line is about; None when the event names no agent the sidecar knows.
    agent: FlowAgent | None = None
    #: The agent a Next agent ask starts, or the other agent of a cut message chain.
    other_agent: FlowAgent | None = None
    #: With ``agent`` a sub-session: its number on the work item, which people see as "Session 2". Left out when None.
    agent_number: int | None = Field(default=None, ge=1, exclude_if=lambda value: value is None)
    #: With ``other_agent`` a sub-session: its number on the work item. Left out when None.
    other_agent_number: int | None = Field(default=None, ge=1, exclude_if=lambda value: value is None)
    #: A permission's command, path, host or tool, a Reaches other people ask's action, the branch a draft PR ask
    #: pushes, the Linear issue that a Linear ask changes or adds sub-issues to, or the name of the folder a Claude
    #: Code agent waits to trust (``trust_pending``).
    target: str | None = None
    #: The repository, as ``owner/name``, that a draft PR ask opens its PR on.
    repo: str | None = None
    #: A page's summary line (``library_contracts.summary_line``).
    summary: str | None = None
    #: A PR's number.
    number: int | None = None
    #: The failing CI checks.
    checks: list[str] = Field(default_factory=list)
    #: A part's label.
    part: str | None = None
    #: With ``ask.skill_stop``: the label that the agent's skill declares for the stop. Left out when None.
    step: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: Held messages, the passes a cut chain made, or how many more folders a Claude Code agent waits to trust after
    #: ``target`` (``trust_pending``; None when none).
    count: int | None = None
    #: With ``trust_pending``: the path of the folder the agent waits to trust (``ClaudeTrustWaitFolder.folder``), for a
    #: folder the Project's trust question doesn't answer, which the window names by its path as the agent's row does.
    #: Left out when None.
    folder: str | None = Field(
        default=None, min_length=1, max_length=CLAUDE_TRUST_WAIT_FOLDER_MAX_CHARS,
        exclude_if=lambda value: value is None,
    )
    #: With ``trust_pending``, for a folder inside a repository's checkout: the name the window shows for that
    #: checkout (``ClaudeTrustWaitFolder.inside_name``). Left out when None.
    inside: str | None = Field(
        default=None, min_length=1, max_length=CLAUDE_TRUST_WAIT_FOLDER_MAX_CHARS,
        exclude_if=lambda value: value is None,
    )
    #: With ``stopped_by``: the person who stopped the agent (``StoppedData.stopped_by``). Left out when None.
    stopped_by: str | None = Field(default=None, min_length=1, exclude_if=lambda value: value is None)


class NewLine(BaseModel):
    code: NewLineCode
    params: NewLineParams = Field(default_factory=NewLineParams)


def _flow_agent(*, session: Session, session_id: str | None) -> FlowAgent | None:
    row = session.get(FactorySessionRow, session_id) if session_id is not None else None
    return row.projection.get("flow_agent") if row is not None else None


def _session_number(*, session: Session, session_id: str | None) -> int | None:
    """A sub-session's number on its work item; None for any other agent."""
    row = session.get(FactorySessionRow, session_id) if session_id is not None else None
    link = row.projection.get("sub_session") if row is not None else None
    return SubSessionLink.model_validate(link).numbers[-1] if link is not None else None


def _declared_label(
    *, session: Session, session_id: str | None, agent: FlowAgent | None, step_id: str | None,
) -> str | None:
    """The label that the agent's skill declares for the step, from the steps its launch pinned."""
    if agent is None:
        return None
    steps = steps_for_session(session=session, session_id=session_id, flow_agent=agent, work_kind=None)
    return next((step.label for step in steps if step.id == step_id), None)


def _item_id(*, session: Session, row: FactoryEventRow) -> str | None:
    if row.work_item_id is not None:
        return row.work_item_id
    if row.session_id is None:
        return None
    return session.exec(
        select(FactoryWorkItemMember.work_item_id).where(FactoryWorkItemMember.session_id == row.session_id)
    ).first()


def _previous(*, session: Session, row: FactoryEventRow, work_item_id: str, settled: bool = False) -> dict | None:
    """The data of the work item's last event of the row's kind for the same PR, before the row; with ``settled``,
    the last one whose state is not ``pending``."""
    data = row.data
    earlier = select(FactoryEventRow.data).where(
        FactoryEventRow.kind == row.kind, FactoryEventRow.work_item_id == work_item_id,
        FactoryEventRow.seq < row.seq,
        col(FactoryEventRow.data)["repo"].as_string() == data["repo"],
        col(FactoryEventRow.data)["number"].as_integer() == data["number"],
    )
    if settled:
        earlier = earlier.where(col(FactoryEventRow.data)["state"].as_string() != "pending")
    return session.exec(earlier.order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()


def _holds_hand_off(*, session: Session, session_id: str | None) -> bool:
    """Whether the agent holds an open Next agent or Sign off ask, or has written its closing note, whose line says
    more than a wait after it. A closing note closes as it opens (``handoffs.finish_final_handoff``), and the agent
    it ends waits with nothing left to do."""
    from cowork.factory.handoffs import wrote_closing_note

    if session_id is None:
        return False
    if session.exec(select(AskRow.ask_id).where(
        AskRow.state == "open", AskRow.session_id == session_id, col(AskRow.kind).in_(("next_agent", "sign_off")),
    ).limit(1)).first() is not None:
        return True
    return wrote_closing_note(session=session, session_id=session_id)


def _waits_for_nothing(*, session: Session, session_id: str | None, work_item_id: str) -> bool:
    """Whether the agent's wait holds up nothing: its work item has closed, it is a sub-session that sent its report, or
    another launch now runs the work item's flow, as Answer does once Plan has signed off. A Build part's own launch runs its part's step
    (``handoffs.current_flow_session``)."""
    from cowork.factory.handoffs import current_flow_session
    from cowork.factory.work_items import WorkItemNotFound, get_work_item_in_transaction

    agent = session.get(FactorySessionRow, session_id) if session_id is not None else None
    if agent is None:
        return False
    try:
        item = get_work_item_in_transaction(session=session, owner_user_id=agent.user_id, work_item_id=work_item_id)
    except WorkItemNotFound:
        return False
    if item.state in CLOSED_WORK_ITEM_STATES:
        return True
    if agent.projection["flow_agent"] == "sub_session":
        # It runs beside the work item's flow, so it waits on the person whichever agent runs the flow, until its
        # report arrived. The window then shows it as Done.
        report = SessionProjection.model_validate(agent.projection).sub_session_report
        return report is not None and report.arrived_at is not None
    current = current_flow_session(session=session, item=item, same_part_as=session_id)
    return current is not None and current != session_id


def _linear_line(*, agent: FlowAgent | None, write: dict | str) -> NewLine:
    """The line of a Linear ask, from the card its event stored, whose long text may be cut. A card the event's bounds
    cut whole is plain text, and its line then says only that the ask reaches other people."""
    match write:
        case {"kind": "ticket"}:
            return NewLine(code="ask.linear_ticket", params=NewLineParams(agent=agent))
        case {"kind": "sub_issues"}:
            return NewLine(code="ask.linear_sub_issues", params=NewLineParams(agent=agent, target=write.get("parent")))
        case {"kind": "update"}:
            return NewLine(code="ask.linear_update", params=NewLineParams(agent=agent, target=write.get("issue")))
    return NewLine(code="ask.reaches_people", params=NewLineParams(agent=agent))


def _ask_line(*, session: Session, row: FactoryEventRow) -> NewLine | None:
    data = row.data
    kind = data.get("kind")
    if kind not in NEW_ASK_KINDS:
        return None
    if kind == "next_agent" and (data.get("handoff") or {}).get("sent_back") is not None:
        # The person's Send back opened this ask for the agent's new attempt, which starts on it, so the line names
        # the agent that revises its work, never a hand-off from one agent to the next.
        return NewLine(code="ask.next_agent_sent_back",
                       params=NewLineParams(agent=(data.get("proposal") or {}).get("flow_agent")))
    if kind in ("next_agent", "sign_off") and row.source == "window":
        # The user opened this gate from the window, so the click is the user's own and nothing is new.
        return None
    session_id = data.get("session_id") or row.session_id
    agent = _flow_agent(session=session, session_id=session_id)
    if kind == "skill_stop":
        step = _declared_label(session=session, session_id=session_id, agent=agent, step_id=data.get("skill_step_id"))
        return NewLine(code="ask.skill_stop", params=NewLineParams(agent=agent, step=step))
    if kind == "permission":
        grant = data.get("grant") or {}
        match grant.get("type"):
            case "command" if grant.get("command"):
                return NewLine(code="ask.permission.command", params=NewLineParams(agent=agent, target=grant["command"]))
            case "file_write" if grant.get("paths"):
                return NewLine(code="ask.permission.file_write", params=NewLineParams(agent=agent, target=grant["paths"][0]))
            case "network" if grant.get("hosts"):
                return NewLine(code="ask.permission.network", params=NewLineParams(agent=agent, target=grant["hosts"][0]))
        tool = grant.get("tool_name") or data.get("tool_name")
        return NewLine(code="ask.permission.tool", params=NewLineParams(agent=agent, target=tool))
    if kind == "next_agent":
        if not (data.get("session_id") or row.session_id):
            # The Start box's own proposal: no agent is done, and the user's Start click answers it.
            return None
        other_agent = (data.get("proposal") or {}).get("flow_agent")
        match (data.get("handoff") or {}).get("kind"):
            case "final":
                return NewLine(code="ask.next_agent_final", params=NewLineParams(agent=agent))
            case "ended":
                return NewLine(code="ask.next_agent_ended", params=NewLineParams(agent=agent, other_agent=other_agent))
        return NewLine(code="ask.next_agent", params=NewLineParams(agent=agent, other_agent=other_agent))
    if kind == "reaches_people":
        from cowork.factory.draft_prs import DRAFT_PR_HOOK_TOOL

        # A draft PR ask's summary is the sidecar's English question, so the line carries the branch and the
        # repository, which the window words in its own language.
        if draft := data.get("draft_pr"):
            return NewLine(code="ask.draft_pr", params=NewLineParams(agent=agent, target=draft["head"], repo=draft["repo"]))
        # A Linear ask's summary is the sidecar's English too, so its line says which write it is and names the issue.
        if (write := data.get("linear_write")) is not None:
            return _linear_line(agent=agent, write=write)
        # A draft PR call whose input the card can't show keeps the tool's name as its summary, which names no action.
        tool = (data.get("grant") or {}).get("tool_name")
        target = None if tool == DRAFT_PR_HOOK_TOOL else data.get("summary")
        return NewLine(code="ask.reaches_people", params=NewLineParams(agent=agent, target=target))
    return NewLine(code=f"ask.{kind}", params=NewLineParams(agent=agent))  # type: ignore[arg-type]


def _mail_line(*, session: Session, row: FactoryEventRow) -> NewLine | None:
    reason = row.data["reason"]
    agent = _flow_agent(session=session, session_id=row.session_id)
    if reason == "loop_stopped":
        from cowork.factory.mail_wake import CHAIN_PASSES

        mail = session.get(MailMessage, row.data["mail_id"])
        sender = mail.from_session if mail is not None else None
        return NewLine(code="mail.loop_stopped", params=NewLineParams(
            agent=agent, other_agent=_flow_agent(session=session, session_id=sender),
            other_agent_number=_session_number(session=session, session_id=sender), count=CHAIN_PASSES,
        ))
    if reason not in ("stopped", "permission_class"):
        return None
    # ``mail_wake._apply_mailbox`` stores the refresh's holds before it appends a blocked wake for each new one.
    receiver = session.get(FactorySessionRow, row.session_id) if row.session_id is not None else None
    holds = dict(receiver.projection.get("mail_holds", {})) if receiver is not None else {}
    holds[row.data["mail_id"]] = reason
    count = sum(1 for held in holds.values() if held == reason)
    return NewLine(code=f"mail.{reason}", params=NewLineParams(agent=agent, count=count))  # type: ignore[arg-type]


def _names_who_stopped(
    *, session: Session, user_id: str, work_item_id: str, agent: FlowAgent | None, number: int | None,
) -> bool:
    """Whether the entry's unread line says who stopped ``agent``, a sub-session by its ``number``."""
    state = session.get(FactoryInboxReadState, (user_id, work_item_id))
    return (state is not None and state.marked_seq > state.last_read_seq and state.unread_reason == "stopped_by"
            and (state.unread_params or {}).get("agent") == agent
            and (state.unread_params or {}).get("agent_number") == number)


def new_line(*, session: Session, row: FactoryEventRow, work_item_id: str) -> NewLine | None:
    """The New line a stored event sets on its work item's entry, or None when it marks nothing. A line about a
    sub-session carries its number, since a work item can have several."""
    line = _event_line(session=session, row=row, work_item_id=work_item_id)
    if line is None or line.params.agent != "sub_session":
        return line
    number = _session_number(session=session, session_id=row.data.get("session_id") or row.session_id)
    return line.model_copy(update={"params": line.params.model_copy(update={"agent_number": number})})


def _event_line(*, session: Session, row: FactoryEventRow, work_item_id: str) -> NewLine | None:
    """The event's line, before a sub-session's number."""
    kind, data = row.kind, row.data
    agent = _flow_agent(session=session, session_id=row.session_id)
    match kind:
        case "ask.opened":
            return _ask_line(session=session, row=row)
        case "session.trust_pending" if data.get("prompt") == "first_run_setup":
            return NewLine(code="setup_pending", params=NewLineParams(agent=agent))
        case "session.trust_pending":
            waiting = SessionTrustPendingData.model_validate(data)
            folder = waiting.trust_folder
            if folder is None:
                return NewLine(code="trust_pending", params=NewLineParams(agent=agent))
            # As on the agent's row, a folder the Project's trust question doesn't answer goes by its path, which is how
            # Claude Code's prompt in the agent's terminal names it, and a folder inside a checkout names the
            # repository it sits in.
            return NewLine(code="trust_pending", params=NewLineParams(
                agent=agent, target=folder.name, count=waiting.more_folders or None,
                folder=None if folder.answerable else folder.folder, inside=folder.inside_name,
            ))
        case "waiting.user" if data.get("marked_new") is True:
            # A hand-off often leaves its agent waiting, and the hand-off's line keeps the next step's name. An agent
            # whose step another launch now runs waits on nothing the person has to do.
            if (_holds_hand_off(session=session, session_id=row.session_id)
                    or _waits_for_nothing(session=session, session_id=row.session_id, work_item_id=work_item_id)):
                return None
            return NewLine(code="waiting", params=NewLineParams(agent=agent))
        case "report.written" if data.get("report_kind") in ("findings", "plan", "answer"):
            from cowork.factory.library import page_summary_line

            summary = data.get("contribution_summary") or page_summary_line(session=session, page_id=data["page_id"])
            return NewLine(code=f"report.{data['report_kind']}", params=NewLineParams(agent=agent, summary=summary))  # type: ignore[arg-type]
        case "limit.resume_needed":
            return NewLine(code="resume_needed", params=NewLineParams(agent=agent))
        case "failed" | "interrupted" if not data.get("historical"):
            # A historical failure ended a turn before the running one, and the agent works on.
            return NewLine(code=kind, params=NewLineParams(agent=agent))
        case "pr.state":
            before = _previous(session=session, row=row, work_item_id=work_item_id)
            was = before["state"] if before is not None else None
            state = data["state"]
            if state in ("merged", "closed") and was != state:
                return NewLine(code=f"pr.{state}", params=NewLineParams(number=data["number"]))  # type: ignore[arg-type]
            if state in ("open", "draft") and was in (None, "merged", "closed"):
                return NewLine(code="pr.opened", params=NewLineParams(number=data["number"]))
            return None
        case "ci.state" if data["state"] == "failing":
            # From passing or pending: a fix push that fails again, through a pending run, marks once more.
            before = _previous(session=session, row=row, work_item_id=work_item_id)
            if before is not None and before["state"] == "failing":
                return None
            return NewLine(code="ci.failing", params=NewLineParams(number=data["number"], checks=data["failing_checks"]))
        case "ci.state" if data["state"] == "passing":
            # A fix push shows its run pending first, so passing compares with the last settled state.
            settled = _previous(session=session, row=row, work_item_id=work_item_id, settled=True)
            if settled is not None and settled["state"] == "failing":
                return NewLine(code="ci.passing_again", params=NewLineParams(number=data["number"]))
            return None
        case "part.state" if data.get("state") in ("done", "failed"):
            return NewLine(code=f"part.{data['state']}", params=NewLineParams(part=data["label"]))  # type: ignore[arg-type]
        case "stopped" if data.get("stopped_by") is not None:
            return NewLine(code="stopped_by", params=NewLineParams(agent=agent, stopped_by=data["stopped_by"]))
        case "mail.wake_blocked":
            line = _mail_line(session=session, row=row)
            if line is not None and line.code == "mail.stopped" and _names_who_stopped(
                session=session, user_id=row.user_id, work_item_id=work_item_id, agent=agent,
                number=_session_number(session=session, session_id=row.session_id),
            ):
                # The entry already says why the agent holds its messages, and who to ask.
                return None
            return line
        case "tray_send.changed" if data.get("state") == "answered":
            return NewLine(code="notes_answered", params=NewLineParams(agent=agent))
    return None


def mark(*, session: Session, user_id: str, work_item_id: str, seq: int, line: NewLine) -> None:
    """Mark the entry New at ``seq`` with ``line``; a mark at an older seq never replaces a newer one."""
    state = session.get(FactoryInboxReadState, (user_id, work_item_id))
    if state is None:
        state = FactoryInboxReadState(user_id=user_id, entry_key=work_item_id)
    if seq < state.marked_seq:
        return
    state.marked_seq = seq
    state.unread_reason = line.code
    state.unread_params = line.params.model_dump(mode="json", exclude_defaults=True)
    session.add(state)


def mark_new(*, session: Session, row: FactoryEventRow) -> None:
    """Apply the rule to a stored event: mark its work item New, and bring a reminded item back on a new ask."""
    if row.kind not in INBOX_NEW_KINDS:
        return
    work_item_id = _item_id(session=session, row=row)
    item = session.get(FactoryWorkItemRow, work_item_id) if work_item_id is not None else None
    if item is None or item.owner_user_id != row.user_id:
        return
    line = new_line(session=session, row=row, work_item_id=item.id)
    if line is None:
        return
    mark(session=session, user_id=item.owner_user_id, work_item_id=item.id, seq=row.seq, line=line)
    if row.kind == "ask.opened" and item.snoozed_until is not None:
        from cowork.factory.work_items import set_snooze_in_transaction

        set_snooze_in_transaction(session=session, owner_user_id=item.owner_user_id, work_item_id=item.id, until=None)


def read_waiting_line(*, session: Session, user_id: str, work_item_id: str) -> None:
    """Read the work item's New line in the caller's write when the line says an agent waits for the person: once the
    work item closes, its agents wait on nothing."""
    state = session.get(FactoryInboxReadState, (user_id, work_item_id))
    if state is not None and state.unread_reason == "waiting" and state.marked_seq > state.last_read_seq:
        state.last_read_seq = state.marked_seq
        session.add(state)


def mark_read(*, session: Session, user_id: str, work_item_id: str, through_seq: int) -> FactoryInboxReadState:
    """Move the entry's read point to ``through_seq``; it never moves back, nor past the stream's end."""
    from cowork.factory.event_stream import read_stream_position

    through = min(through_seq, read_stream_position(session=session).last_seq)
    state = session.get(FactoryInboxReadState, (user_id, work_item_id))
    if state is None:
        state = FactoryInboxReadState(user_id=user_id, entry_key=work_item_id)
    if through > state.last_read_seq:
        state.last_read_seq = through
        session.add(state)
    return state


class UnreadEntry(BaseModel):
    """One New entry, as the snapshot carries it. Mirrored in cowork's src/shared/factory-notifications.ts."""

    entry_key: str
    last_read_seq: int
    #: The New line's code (``NewLineCode``).
    unread_reason: NewLineCode
    unread_params: NewLineParams
    #: The seq of the mark; the entry is New because it is above ``last_read_seq``.
    marked_seq: int


def read_unread(*, session: Session, user_id: str) -> list[UnreadEntry]:
    """The user's New entries, oldest mark first. A stored line this build can't read, such as one a newer build
    wrote before a downgrade, is left out and logged, so the snapshot still loads."""
    rows = session.exec(
        select(FactoryInboxReadState).where(
            FactoryInboxReadState.user_id == user_id,
            col(FactoryInboxReadState.marked_seq) > col(FactoryInboxReadState.last_read_seq),
            col(FactoryInboxReadState.unread_reason).is_not(None),
        ).order_by(col(FactoryInboxReadState.marked_seq))
    )
    entries: list[UnreadEntry] = []
    unreadable: set[str] = set()
    for row in rows:
        if row.unread_reason not in _NEW_LINE_CODES:
            unreadable.add(row.unread_reason)
            continue
        try:
            params = NewLineParams.model_validate(row.unread_params or {})
        except ValidationError:
            unreadable.add(row.unread_reason)
            continue
        entries.append(UnreadEntry(
            entry_key=row.entry_key, last_read_seq=row.last_read_seq, unread_reason=row.unread_reason,
            unread_params=params, marked_seq=row.marked_seq,
        ))
    if unreadable:
        logger.warning("The Inbox left out New lines this build can't read", extra={"line_codes": sorted(unreadable)})
    return entries


def marked_seqs(*, session: Session, user_id: str) -> dict[str, int]:
    """Each work item's newest mark, read or not, by the item's ID."""
    return dict(session.exec(
        select(FactoryInboxReadState.entry_key, FactoryInboxReadState.marked_seq).where(
            FactoryInboxReadState.user_id == user_id, FactoryInboxReadState.marked_seq > 0,
        )
    ).all())


def release_due_reminders(*, session: Session, now: datetime | None = None) -> list[str]:
    """Bring back each work item whose reminder came due, marked New with the reminder's line. A work item that
    closed while it waited loses its reminder and stays unmarked."""
    from cowork.factory.event_stream import read_stream_position
    from cowork.factory.work_items import set_snooze_in_transaction

    at = now or datetime.now(UTC)
    due = session.exec(
        select(FactoryWorkItemRow).where(
            col(FactoryWorkItemRow.snoozed_until).is_not(None), col(FactoryWorkItemRow.snoozed_until) <= at,
        )
    ).all()
    for item in due:
        set_snooze_in_transaction(session=session, owner_user_id=item.owner_user_id, work_item_id=item.id, until=None)
        if item.state in CLOSED_WORK_ITEM_STATES:
            continue
        mark(session=session, user_id=item.owner_user_id, work_item_id=item.id,
             seq=read_stream_position(session=session).last_seq, line=NewLine(code="reminder_due"))
    return [item.id for item in due]
