"""Work-item progress and the asks that hand control from one Factory agent to the next."""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from typing import Literal, NamedTuple, get_args
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from sqlmodel import Session, col, select

from cowork.capability_tokens import SessionScope
from cowork.coding.redaction import MAX_REDACTION_INPUT_CHARS, REDACTED, redact_text
from cowork.factory import skill_stops
from cowork.factory.ask_answers import prepare_opening
from cowork.factory.ask_broker import (
    finish_in_transaction, pending_start_draft, record_opening_in_transaction, reopen_launch_ask,
)
from cowork.factory.ask_records import (
    CODEX_HARNESSES, Ask, Handoff, Harness, NextStagePick, Proposal, ProposedPart, SentBack, SignOffGoesOn, SignOffThen,
    SuggestedPicks, ask_from_row, proposal_of,
)
from cowork.factory.contract import (
    CLAUDE_MODEL_ALIASES, DRAFT_PR_TOOL, FINAL_HANDOFF_WITHDRAWAL, LINEAR_CREATE_TOOL, START_DRAFT_MAX_CHARS,
    ClaudeStartEffort, CodexEffort, LaunchFailedReason, ModelId, StartHarness, claude_model_version,
)
from cowork.factory.events import (
    END_AGENT_REASON, EventSource, HarnessPick, LaunchPick, SessionEnded, SessionLaunchingData,
)
from cowork.factory.findings_document import item_findings_id
from cowork.factory.findings_section import page_lines
from cowork.factory.first_start import PICK_KIND_INSTRUCTION, first_start_row, kind_words, update_page_instruction
from cowork.factory.kind_of_work import EngineStartEfforts, resolve_start_prefill, startable_pick
from cowork.factory.kind_pick_contract import CODEX_START_EFFORTS, ResolvedKindPick, StartPrefill
from cowork.factory.library_update import update_page_of
from cowork.factory.mail import notify_coordinator_in_transaction
from cowork.factory.measurement_contracts import FindingCounts
from cowork.factory.measurement_rollups import sync_session_findings
from cowork.factory.mindshub_reads import mark_read_due
from cowork.factory.model_menu import (
    ClaudeSuggestionUnavailable, claude_handoff_pick, model_menu_in_transaction, resolve_suggested_claude_model,
)
from cowork.factory.models import (
    AskRow, FactoryEventRow, FactoryHostedTab, FactoryLaunchCancellation, FactorySessionRecordRow, FactorySessionRow, FactoryWorkItemRow,
    LibraryPageRow, PageVersionRow,
)
from cowork.factory.notifier import notifier_for
from cowork.factory.plan_estimates import plan_estimate_text
from cowork.factory.project_connections import connector_read_scope_in_session
from cowork.factory.session_launches import (
    active_launch_in_transaction, last_launch_state_in_transaction, session_boundary, started_no_agent,
)
from cowork.factory.session_state import SessionProjection
from cowork.factory.stage_steps import (
    BUILD_STEPS, CUSTOMIZABLE_STAGES, DEFAULT_STEP_IDS, StageStep, StepsError, default_steps,
)
from cowork.factory.starter_skills import approval_instruction, review_facts_instruction, skills_instruction
from cowork.factory.suggested_picks import SuggestionRefused, runs_on_mindshub, suggested_pick
from cowork.factory.user_story import (
    newest_plan_sign_off, newest_user_version, newest_version_since, only_the_user_saved_since, signed_story_version,
    signed_version_line,
)
from cowork.factory.work_item_contracts import (
    CLOSED_WORK_ITEM_STATES, CODE_FIRST_AGENTS, FLOW_AGENT_LABELS, PR_FIX, WRITERS, CloseHandoff, FlowAgent,
    RepositorySelection, WorkItem, WorkItemPatch, WorkKind, flow_agents, makes_branch, short_work_item_id,
)
from cowork.factory.work_item_repositories import (
    UnknownRepositoryName, WorkItemProjectNotFound, WorkItemRepositoryError, repository_choices, resources_by_name,
)
from cowork.factory.work_items import (
    RepositoriesFixed, WorkItemNotFound, WorkKindFixed, get_work_item_in_transaction, patch_work_item_in_transaction,
    report_agent_step, set_agent_kind_pick,
)
from cowork.factory.work_settings import keeps_suggestions_in_transaction
from cowork.factory.write_path import read_transaction, startup_sessions, write_transaction


class HandoffError(ValueError):
    """A refusal code shared by the MCP caller and the gate route. ``str()`` stays the bare code, which the routes
    compare; ``hint`` tells an agent what to do instead, and only the MCP refusal shows it."""

    def __init__(self, code: str, *, hint: str | None = None) -> None:
        super().__init__(code)
        self.hint = hint

    def agent_text(self) -> str:
        return f"{self}: {self.hint}" if self.hint else str(self)


class StepDoneInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    agent_step: str | None = None
    summary: str | None = Field(default=None, min_length=1)
    next: FlowAgent | None = None
    findings: FindingCounts | None = None
    parts: list[ProposedPart] | None = None
    #: Start work's pick of the kind of work, sent with its sign-off. It sets the kind only on a work item that has
    #: none, and needs one there; on a work item with a kind, it changes nothing. The field takes every kind, and
    #: ``_take_kind_pick`` refuses pr_review with ``KIND_REQUIRED_HINT``, which lists the kinds Start work may pick,
    #: since the MCP layer answers a validation error with a bare invalid_argument and no hint.
    work_kind: WorkKind | None = None
    #: The picks the agent suggests for the next agent, named as ``session_propose`` names them, with a sign-off
    #: or a hand-off. The next agent's ask opens on them (``cowork.factory.suggested_picks``). ``_submit``
    #: refuses them on any other call, with a hint. A writer's plan suggests its own build's effort and
    #: Ultracode in the plan's last line instead (``cowork.factory.plan_picks``).
    recommended_harness: StartHarness | None = None
    recommended_model: ModelId | None = None
    recommended_effort: ClaudeStartEffort | CodexEffort | None = None
    recommended_ultracode: bool | None = None
    #: The repositories Start work's plan names that the work item lacks, by name or owner/name, sent with its
    #: sign-off. ``_take_repositories`` adds them, so Build and every later agent get folders there too.
    repositories: list[str] | None = Field(default=None, min_length=1, max_length=24)
    #: How many high findings of its vulnerability pass Review leaves open, sent with its sign-off. ``_submit`` needs
    #: it in Auto, where only a zero lets Auto sign off (``auto_mode._sign_off``).
    open_high_findings: int | None = Field(default=None, ge=0)

    @field_validator("findings", mode="before")
    @classmethod
    def _strict_finding_counts(cls, value: object) -> FindingCounts | None:
        # Tool arguments must be integers even though older stored counts are read permissively.
        return None if value is None else FindingCounts.model_validate(value, strict=True)

    @field_validator("summary")
    @classmethod
    def _readable_summary(cls, value: str | None) -> str | None:
        if value is not None:
            if not value.strip() or "\x00" in value:
                raise ValueError("The summary must contain text")
            value.encode("utf-8")
        return value

    @property
    def suggested(self) -> SuggestedPicks | None:
        """The suggestion the ``recommended_*`` fields hold, or None when the call sends none. Each field's type
        is checked already. Whether the picks fit the harness they land on is checked where the suggestion is
        used (``_suggestion``), which refuses with a hint for the agent whether or not the suggestion names its
        harness. ``SuggestedPicks``' own check of a named harness would refuse here first, as a validation error
        that the agent reads with no hint, so it is skipped."""
        picks = SuggestedPicks.model_construct(
            harness=self.recommended_harness, model=self.recommended_model, effort=self.recommended_effort,
            ultracode=self.recommended_ultracode,
        )
        return None if picks.empty else picks


class GateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["next_agent", "sign_off"] = "next_agent"


def stage_names(item: WorkItem | FactoryWorkItemRow) -> dict[FlowAgent, str]:
    """The name of each agent's stage on ``item``, as the stage row and the headings of its Findings show it: the
    stages of the item's flow in order, then the agents outside its flow."""
    flow = flow_agents(item.work_kind)
    return {agent: FLOW_AGENT_LABELS[agent] for agent in (*flow, *(agent for agent in FLOW_AGENT_LABELS if agent not in flow))}


def may_make_branch(work_kind: WorkKind | None) -> bool:
    """Whether an agent of the kind's flow makes the work item's branch, or could once Start work picks a kind."""
    return work_kind is None or any(
        makes_branch(flow_agent=agent, work_kind=work_kind) for agent in flow_agents(work_kind)
    )


def first_writer(work_kind: WorkKind | None) -> FlowAgent:
    """The writer a sign-off's send back runs again: the first writer in the kind's flow, Review on Fix my PR. A work
    item with no kind has no writer yet, so it is refused, as ``following_agent`` refuses it."""
    if work_kind is None:
        raise HandoffError("invalid_argument", hint=KIND_REQUIRED_HINT)
    return next(agent for agent in flow_agents(work_kind) if agent in WRITERS)


def following_agent(*, work_kind: WorkKind | None, flow_agent: FlowAgent) -> FlowAgent | None:
    """The agent after ``flow_agent`` in the kind's flow, or None after the last. A work item with no kind has no
    next agent yet, so it is refused rather than read as the end of the flow."""
    if work_kind is None:
        raise HandoffError("invalid_argument", hint=KIND_REQUIRED_HINT)
    flow = flow_agents(work_kind)
    if flow_agent not in flow:
        raise HandoffError("invalid_argument")
    index = flow.index(flow_agent) + 1
    return flow[index] if index < len(flow) else None


#: The kinds Start work may pick: every kind but PR review and Fix my PR, whose flows have no Start work. A work item
#: becomes Fix my PR only at its Start, which names the PR.
START_WORK_KINDS: frozenset[WorkKind] = frozenset(get_args(WorkKind)) - {"pr_review", PR_FIX}
KIND_REQUIRED_HINT = (
    "This work item has no kind of work yet. Read it again with work_item_get. If it still has none, pick one of "
    + ", ".join(sorted(START_WORK_KINDS)) + " and send it as work_kind with your sign-off."
)


#: Each work-item agent's built-in step ids. Review's ``verify`` and Start work's ``create_ticket`` depend on the kind
#: of work, which ``step_allowed`` reads as well. An agent's report is checked against its own session's steps
#: (``skill_stops.stage_steps``), which also hold the steps its skill declares.
AGENT_STEPS: dict[FlowAgent, frozenset[str]] = {
    agent: frozenset(ids) for agent, ids in DEFAULT_STEP_IDS.items()
}

#: The agents that can end their kind's flow. The closing note of one moves the work item's step to the last of its
#: session's steps (``finish_final_handoff``), since a weaker model can skip the step report before it.
FLOW_ENDING_AGENTS: frozenset[FlowAgent] = frozenset({"review", "pr_review", "answer"})


@dataclass(frozen=True)
class WriterPlan:
    """A writer's plan step, and Factory's label of the step its build turn goes on to (``build_step_label``)."""

    plan_step: str
    build_step_label: str


#: Each stage's agent that writes code, which plans before it builds. A sub-session holds no stage and plans nothing.
WRITER_PLANS: dict[FlowAgent, WriterPlan] = {
    "build": WriterPlan(plan_step="plan", build_step_label="Code"),
    "debug": WriterPlan(plan_step="plan_fix", build_step_label="Fix"),
    "review": WriterPlan(plan_step="fix_plan", build_step_label="Push fixes"),
}
#: Each writer's plan step: Build plan for Build, and Fix plan for Debug and Review.
PLAN_STEPS: dict[FlowAgent, str] = {writer: plan.plan_step for writer, plan in WRITER_PLANS.items()}


def build_step_label(*, flow_agent: FlowAgent, steps: Sequence[StageStep] | None) -> str:
    """The name of the step the writer's build turn goes on to: Factory's, or the one that ``steps``, the agent's own,
    gives it. A given name is quoted, so the line it stands in can't read it as Cowork's own words."""
    renamed = next((step.label for step in steps or () if step.id == BUILD_STEPS[flow_agent]), None)
    return json.dumps(renamed, ensure_ascii=False) if renamed else WRITER_PLANS[flow_agent].build_step_label


def step_allowed(*, work_kind: WorkKind | None, flow_agent: FlowAgent, step: str) -> bool:
    """Whether this step is one of the agent's built-in steps on this kind of work."""
    return any(built_in.id == step for built_in in default_steps(flow_agent, work_kind))


#: A step no agent takes. An agent that reports it reads which step to report instead (``_step_hint``).
PICKS_STEP = "picks"


def _step_hint(*, steps: Sequence[StageStep], step: str) -> str | None:
    """Which step an agent that reports the Picks step reports instead: the first of ``steps``, its session's own. None
    for any other step the agent can't take."""
    if step != PICKS_STEP:
        return None
    return f'Cowork has no picks step. Go on to your next step and report it with step_done(agent_step="{steps[0].id}").'


def current_flow_session(
    *, session: Session, item: WorkItem, same_part_as: str | None = None, whole_stage: bool = False,
) -> str | None:
    """Only the most recent successful start owns this role, including after a redo. With ``same_part_as``, only the
    starts with that session's part label count, and with ``whole_stage`` only those that build no part of an approved
    split (``launch_frame.builds_a_split_part``), whatever their labels."""
    if item.state != "in_progress" or not item.flow_step:
        return None
    cancelled = select(FactoryLaunchCancellation.session_id)
    launches = select(AskRow.launch_session_id).where(
        AskRow.user_id == item.owner_user_id, AskRow.project_id == item.project_id, AskRow.work_item_id == item.id,
        AskRow.kind == "next_agent", col(AskRow.go_used_at).is_not(None),
        col(AskRow.launch_session_id).is_not(None), col(AskRow.launch_session_id).not_in(cancelled),
        col(AskRow.go_pick)["flow_agent"].as_string() == item.flow_step,
    )
    part = None
    if same_part_as is not None:
        from cowork.factory.launch_frame import launch_part_label

        part = launch_part_label(session=session, session_id=same_part_as)
        launches = launches.where(col(AskRow.proposal)["part_label"].as_string() == part)
    newest_first = launches.order_by(col(AskRow.go_used_at).desc(), col(AskRow.opened_seq).desc())
    if whole_stage:
        from cowork.factory.launch_frame import builds_a_split_part

        started = session.exec(newest_first).all()
        current = next((each for each in started if each is not None
                        and not builds_a_split_part(session=session, session_id=each, item=item)), None)
    else:
        current = session.exec(newest_first.limit(1)).first()
    if current is not None or part is not None:
        return current
    # Earlier stores recorded the first go on the work item itself.
    first = session.exec(select(FactoryWorkItemRow.first_session_id).where(
        FactoryWorkItemRow.id == item.id,
        col(FactoryWorkItemRow.first_session_id).not_in(cancelled),
    )).first()
    if first is None:
        return None
    launch = last_launch_state_in_transaction(session=session, session_id=first)
    if launch and (launch[0].user_id, launch[0].project_id, launch[0].work_item_id, launch[0].data["flow_agent"]) == (
        item.owner_user_id, item.project_id, item.id, item.flow_step,
    ):
        return first
    return None


def wrote_closing_note(*, session: Session, session_id: str) -> bool:
    """Whether the agent's newest hand-off is its closing note, which the last agent of a flow writes with ``step_done``
    and no next (``finish_final_handoff``), or with the person's End of its chat hand-off (``close_chat_handoff``)."""
    newest = session.exec(select(AskRow.handoff).where(
        AskRow.session_id == session_id, col(AskRow.handoff).is_not(None),
    ).order_by(col(AskRow.opened_seq).desc()).limit(1)).first()
    return newest is not None and newest.get("kind") == "final"


def _subject_asks(*, item: WorkItem, subject_session_id: str):
    return select(AskRow).where(
        AskRow.user_id == item.owner_user_id, AskRow.project_id == item.project_id,
        AskRow.work_item_id == item.id, AskRow.session_id == subject_session_id,
        col(AskRow.handoff).is_not(None),
    ).order_by(col(AskRow.opened_seq).desc())


def latest_sign_off(*, session: Session, item: WorkItem, subject_session_id: str) -> AskRow | None:
    return session.exec(_subject_asks(item=item, subject_session_id=subject_session_id).where(
        AskRow.kind == "sign_off", col(AskRow.handoff)["kind"].as_string() == "sign_off",
    ).limit(1)).first()


def stop_in_force(*, session: Session, item: WorkItem, signed: AskRow) -> bool:
    """Whether the person's Stop here on the sign-off ``signed`` still holds: ``signed`` is answered ``stop_here`` and
    its work item hasn't reopened since that answer. Close's Undo reopens the work item (``work_item_lifecycle``),
    which undoes the stop and not the Sign off it held, so from then on the answer counts as a Sign off
    (``counts_as_sign_off``). Both are read by event seq: the sign-off's ``ask.answered`` and the reopen's
    ``work_item.changed`` out of a closed state."""
    if signed.state != "answered" or signed.decision != "stop_here":
        return False
    events = select(FactoryEventRow.seq).where(
        FactoryEventRow.user_id == item.owner_user_id, FactoryEventRow.work_item_id == item.id,
    )
    answered = session.exec(events.where(
        FactoryEventRow.kind == "ask.answered", FactoryEventRow.seq > signed.opened_seq,
        col(FactoryEventRow.data)["ask_id"].as_string() == signed.ask_id,
    ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()
    reopened = session.exec(events.where(
        FactoryEventRow.kind == "work_item.changed", FactoryEventRow.seq > (answered or signed.opened_seq),
        col(FactoryEventRow.data)[("state", "old")].as_string().in_(CLOSED_WORK_ITEM_STATES),
    ).limit(1)).first()
    return reopened is None


def counts_as_sign_off(*, session: Session, item: WorkItem, signed: AskRow | None) -> bool:
    """Whether the sign-off ``signed`` stands answered as a Sign off: the person's Sign off, or their Stop here once
    the work item has reopened after it (``stop_in_force``). Every reader that asks whether an agent was signed off
    asks this, so a reopened Stop here goes on as after a Sign off whose next agent hasn't started."""
    if signed is None or signed.state != "answered":
        return False
    return signed.decision == "sign_off" or (
        signed.decision == "stop_here" and not stop_in_force(session=session, item=item, signed=signed)
    )


class StageSignOff(NamedTuple):
    """The agent that runs the stage a work item is at (``current_flow_session``), and its newest sign-off."""

    subject: str
    signed: AskRow | None


def read_stage_sign_off(*, session: Session, item: WorkItem) -> StageSignOff | None:
    """The stage's agent and sign-off, or None while no agent runs a stage of ``item``. The snapshot reads it once
    for each work item, for ``done_stage_session`` and ``snapshot.handoff_choices``."""
    subject = current_flow_session(session=session, item=item)
    if subject is None:
        return None
    return StageSignOff(subject, latest_sign_off(session=session, item=item, subject_session_id=subject))


def done_stage_session(*, session: Session, item: WorkItem, stage: StageSignOff | None) -> str | None:
    """The agent whose stage of ``item``, the one the work item is at, the person has accepted, or None while the
    stage isn't done. Its newest sign-off is answered Sign off or Stop here, or a Plan that runs again goes on with a
    signed draft (``approved_start_draft``), or its newest hand-off is a closing note, which ends a stage with no
    sign-off, such as Answer's. What the agent does afterwards, such as opening its draft PR, doesn't undo it."""
    if stage is None:
        return None
    subject, signed = stage
    if signed is not None and signed.state == "answered" and signed.decision in ("sign_off", "stop_here"):
        return subject
    if item.flow_step == "start_work" and approved_start_draft(session=session, item=item, subject_session_id=subject):
        return subject
    newest = session.exec(_subject_asks(item=item, subject_session_id=subject).limit(1)).first()
    # A closing note the person asked for from the window stays open, with no summary, until the agent writes it.
    closed = (newest is not None and newest.state != "open" and newest.summary != ""
              and Handoff.model_validate(newest.handoff).kind == "final")
    return subject if closed else None


def takes_linear_ticket(*, session: Session, item: WorkItem) -> bool:
    """Whether a signed draft of ``item`` can still become a Linear ticket: its kind of work has Start work's
    ``create_ticket`` step, it has no Linear issue yet, and its Project names one Linear connection with a team.

    Sign off asks this before it marks the ticket due, and every later read asks it again, since the person may
    change the kind, the connection or the team after their Sign off. A Project that is gone, or whose connections
    can't be read, takes no ticket, so the work item still hands off without one."""
    if ("start_work" not in flow_agents(item.work_kind)
            or not step_allowed(work_kind=item.work_kind, flow_agent="start_work", step="create_ticket")
            or any(source.provider == "linear" for source in item.sources)):
        return False
    try:
        _, team = connector_read_scope_in_session(session=session, project_id=item.project_id)
    except ValueError:
        # ProjectNotFoundError and pydantic's ValidationError are ValueErrors too.
        return False
    return team is not None


def linear_ticket_pending(*, session: Session, item: WorkItem, signed: AskRow | None) -> bool:
    """Whether the hand-off waits for the ticket of the ``signed`` draft: its Sign off left the ticket due
    (``Handoff.linear_ticket_due``), and the ticket can still be created."""
    return bool(signed and signed.handoff and signed.handoff.get("linear_ticket_due")
                and takes_linear_ticket(session=session, item=item))


def hand_off_due_after_sign_off(*, session: Session, item: WorkItem, subject_session_id: str) -> bool:
    """Whether the subject's newest sign-off was answered Sign off while its own work goes on after it
    (``Handoff.continue_line``), as a writer's draft PR does (``sign_off_successor``), and no next-agent or final
    ask has opened on the subject since. The agent hands off itself once that work is done. Start work goes on only
    for its Linear ticket, so nothing is due once that ticket can't be created (``takes_linear_ticket``)."""
    signed = latest_sign_off(session=session, item=item, subject_session_id=subject_session_id)
    if signed is None or not counts_as_sign_off(session=session, item=item, signed=signed):
        return False
    handoff = Handoff.model_validate(signed.handoff)
    if not handoff.continue_line or (
        handoff.linear_ticket_due and not linear_ticket_pending(session=session, item=item, signed=signed)
    ):
        return False
    handed_off = session.exec(_subject_asks(item=item, subject_session_id=subject_session_id).where(
        AskRow.opened_seq > signed.opened_seq, col(AskRow.handoff)["kind"].as_string().in_(("next", "final")),
    ).limit(1)).first()
    return handed_off is None


def _draft_signed_off(*, session: Session, item: WorkItem, sign_off: AskRow) -> bool:
    return bool(sign_off.summary and sign_off.answered_in == "inbox"
                and counts_as_sign_off(session=session, item=item, signed=sign_off))


def carried_start_draft(*, session: Session, item: WorkItem, subject_session_id: str) -> AskRow | None:
    """The sign-off of an earlier Start work session whose draft the subject, the Start work session that runs now,
    goes on with: the person signed it off and it left a Linear ticket due. The person approved those words already,
    so a Start work that runs again creates the ticket from them, with no second Sign off.

    Only the work item's newest sign-off counts, so a draft the person sent back, or one that still waits for their
    answer, is never passed over for an earlier one. A draft whose session already offered the agent after it has
    done its part, so a Start work that runs after that writes a draft of its own."""
    if item.flow_step != "start_work" or current_flow_session(session=session, item=item) != subject_session_id:
        return None
    asks = select(AskRow).where(
        AskRow.user_id == item.owner_user_id, AskRow.project_id == item.project_id, AskRow.work_item_id == item.id,
        col(AskRow.handoff).is_not(None),
    ).order_by(col(AskRow.opened_seq).desc()).limit(1)
    signed = session.exec(asks.where(AskRow.kind == "sign_off")).first()
    if (signed is None or signed.session_id == subject_session_id
            or not _draft_signed_off(session=session, item=item, sign_off=signed)):
        return None
    handoff = Handoff.model_validate(signed.handoff)
    if handoff.flow_agent != "start_work" or not handoff.linear_ticket_due:
        return None
    offered = session.exec(asks.where(
        AskRow.session_id != subject_session_id, AskRow.opened_seq > signed.opened_seq,
        col(AskRow.handoff)["kind"].as_string().in_(("next", "final")),
        col(AskRow.handoff)["redo_of"].as_string().is_(None),
    )).first()
    return signed if offered is None else None


def approved_start_draft(*, session: Session, item: WorkItem, subject_session_id: str) -> AskRow | None:
    """The sign-off whose draft the person approved for the subject: the subject's own newest sign-off, or the one a
    Start work that runs again goes on with when it opened none of its own (``carried_start_draft``)."""
    sign_off = latest_sign_off(session=session, item=item, subject_session_id=subject_session_id)
    if sign_off is None:
        return carried_start_draft(session=session, item=item, subject_session_id=subject_session_id)
    return sign_off if _draft_signed_off(session=session, item=item, sign_off=sign_off) else None


def _require_start_draft(*, session: Session, item: WorkItem, subject_session_id: str) -> AskRow | None:
    if item.flow_step != "start_work":
        return None
    signed = approved_start_draft(session=session, item=item, subject_session_id=subject_session_id)
    if signed is None:
        raise HandoffError("sign_off_required", hint=(
            'Open the draft with step_done(agent_step="sign_off", summary=...) and wait for the person to sign off.'
        ))
    if linear_ticket_pending(session=session, item=item, signed=signed):
        raise HandoffError("linear_ticket_due", hint="Create the signed ticket through its own approval before handing off.")
    return signed


def _starts_a_stage():
    """The condition that leaves out a sub-session's go, which holds no stage and answers no hand-off."""
    return col(AskRow.go_pick)["flow_agent"].as_string().is_distinct_from("sub_session")


def _start_unused():
    """The condition that picks a Start whose go is recorded and not used yet: its launch hasn't claimed it."""
    return (AskRow.decision == "start") & col(AskRow.go_recorded_at).is_not(None) & col(AskRow.go_used_at).is_(None)


def outstanding_handoff(*, session: Session, item: WorkItem, subject_session_id: str) -> AskRow | None:
    """The subject's newest hand-off ask that holds its hand-off: an open one, or a go recorded and not used yet.
    While one exists, no path opens another hand-off ask on the subject."""
    asks = _subject_asks(item=item, subject_session_id=subject_session_id)
    return session.exec(asks.where((AskRow.state == "open") | _start_unused()).limit(1)).first()


def _draft_holding_handoff(*, session: Session, item: WorkItem, stage: StageSignOff) -> AskRow | None:
    """Every open draft after Sign off holds the hand-off, even when a newer one has settled.
    Once all are closed, only the newest counts. An expired retry supersedes an earlier denial too."""
    subject, signed = stage
    if (item.flow_step not in CODE_FIRST_AGENTS or signed is None or signed.state != "answered"
            or signed.decision != "sign_off" or not (signed.handoff or {}).get("continue_line")):
        return None
    signed_before = select(FactoryEventRow.seq).where(
        FactoryEventRow.user_id == item.owner_user_id, FactoryEventRow.work_item_id == item.id,
        FactoryEventRow.kind == "ask.answered", col(FactoryEventRow.data)["ask_id"].as_string() == signed.ask_id,
        FactoryEventRow.seq > signed.opened_seq, FactoryEventRow.seq < AskRow.opened_seq,
    ).exists()
    draft = session.exec(select(AskRow).where(
        AskRow.user_id == item.owner_user_id, AskRow.project_id == item.project_id, AskRow.work_item_id == item.id,
        AskRow.session_id == subject, AskRow.kind == "reaches_people",
        col(AskRow.draft_pr)["agent"].as_string() == item.flow_step,
        AskRow.opened_seq > signed.opened_seq, signed_before,
    ).order_by((col(AskRow.state) == "open").desc(), col(AskRow.opened_seq).desc()).limit(1)).first()
    if draft is None:
        return None
    if draft.state != "open" and (draft.state, draft.decision, draft.answered_in) != ("answered", "deny", "inbox"):
        return None
    return draft


def denied_draft_pr(*, session: Session, item: WorkItem, stage: StageSignOff | None) -> AskRow | None:
    """The denial the work item page may act on, read again inside the click's write. A pending sibling draft
    or Start still owns its work. Any later hand-off spends this offer, even after Not now or a restart."""
    from cowork.factory.agent_rest import agent_hold

    if stage is None or stage.signed is None or item.pending_close is not None:
        return None
    draft = _draft_holding_handoff(session=session, item=item, stage=stage)
    if draft is None or draft.state != "answered":
        return None
    competing = session.exec(select(AskRow.ask_id).where(
        AskRow.user_id == item.owner_user_id, AskRow.project_id == item.project_id, AskRow.work_item_id == item.id,
        ((AskRow.state == "open") & (col(AskRow.draft_pr).is_not(None) | col(AskRow.handoff).is_not(None)))
        | ((AskRow.kind == "next_agent") & _start_unused() & _starts_a_stage())
        | ((AskRow.session_id == stage.subject) & col(AskRow.handoff).is_not(None)
           & (AskRow.opened_seq > stage.signed.opened_seq)),
    ).limit(1)).first()
    record = session.get(FactorySessionRow, stage.subject)
    if competing is not None or record is None:
        return None
    agent = SessionProjection.model_validate(record.projection)
    if agent_hold(session=session, owner=item.owner_user_id, agent=agent) is not None:
        return None
    return draft


def close_after_sign_off(*, session: Session, item: WorkItem, subject: str, signed: AskRow) -> CloseHandoff | None:
    """The forward offer that can close the signed work, either on its open ask or on the page after Not now, or at
    once after the person's Stop here."""
    if item.work_kind is None or item.flow_step is None or item.flow_step not in flow_agents(item.work_kind):
        return None
    successor = following_agent(work_kind=item.work_kind, flow_agent=item.flow_step)
    if successor is None:
        return None
    if stop_in_force(session=session, item=item, signed=signed):
        # Stop here opened no next agent's ask and sent the agent no line (``handoff_answers``), so nothing holds the
        # hand-off. The person chose to stop, so the close is offered whatever the signed agent's turn. Once the work
        # item reopens, the Stop here is a Sign off whose next agent hasn't started, and the offer below applies.
        return CloseHandoff(session_id=subject, sign_off_seq=signed.opened_seq, next_agent=successor, handoff_seq=None)
    held = outstanding_handoff(session=session, item=item, subject_session_id=subject)
    # A declined forward offer leaves Start on the page. A consumed, withdrawn or replaced one cannot grant Close.
    offer = held or session.exec(_subject_asks(item=item, subject_session_id=subject).where(
        AskRow.kind == "next_agent", AskRow.opened_seq > signed.opened_seq,
    ).limit(1)).first()
    if offer is not None:
        handoff = Handoff.model_validate(offer.handoff)
        proposal = proposal_of(row=offer)
        if (offer.opened_seq <= signed.opened_seq or handoff.kind != "next" or handoff.flow_agent != item.flow_step
                or handoff.redo_of or proposal is None or proposal.flow_agent != successor):
            return None
        if held is not None:
            if held.state != "open" or held.sent_at is not None:
                return None
        elif offer.state != "answered" or offer.decision != "not_now":
            return None
    elif hand_off_due_after_sign_off(session=session, item=item, subject_session_id=subject):
        # The writer is still opening its draft PR.
        return None
    if held is None:
        # When no ask owns Start the page offers it only while the signed agent is out of its turn.
        record = session.get(FactorySessionRow, subject)
        if record is None or SessionProjection.model_validate(record.projection).group in ("working", "needs_you"):
            return None
    return CloseHandoff(session_id=subject, sign_off_seq=signed.opened_seq, next_agent=successor,
                        handoff_seq=held.opened_seq if held is not None else None)


def starts_on_their_way(*, session: Session, owner_user_id: str) -> set[str]:
    """The owner's work items with a Start on its way to its agent: a next-agent go recorded and not used yet
    (_start_unused), from the click until the launch that uses it, whose attempt no cancellation took
    (``FactoryLaunchCancellation``). A launch that fails opens its ask again and clears the go
    (``ask_broker.reopen_launch_ask``), so the item waits on the person then."""
    return {item_id for item_id in session.exec(select(AskRow.work_item_id).where(
        AskRow.user_id == owner_user_id, AskRow.kind == "next_agent", col(AskRow.work_item_id).is_not(None),
        _start_unused(), _starts_a_stage(),
        col(AskRow.launch_session_id).is_(None)
        | col(AskRow.launch_session_id).not_in(select(FactoryLaunchCancellation.session_id)),
    )).all() if item_id is not None}


def _report_written(*, session: Session, item: WorkItem, subject_session_id: str, draft: str = "") -> bool:
    """Whether the subject wrote its report: a page on the work item, or a version of the page it was started to
    update. Start work's report is its ticket draft, which no page holds until the person signs it off, so a Start
    work subject wrote its report once it submitted a draft: ``draft``, the one its sign-off submits now, or the draft
    an earlier sign-off of its holds, whether the person signed it off, sent it back or never answered it. A Start
    work that goes on with the draft of the session before it has that one (``carried_start_draft``)."""
    if item.flow_step == "start_work" and (draft or session.exec(select(AskRow.ask_id).where(
        AskRow.user_id == item.owner_user_id, AskRow.project_id == item.project_id, AskRow.work_item_id == item.id,
        AskRow.session_id == subject_session_id, AskRow.kind == "sign_off", AskRow.summary != "",
    ).limit(1)).first() is not None
            or carried_start_draft(session=session, item=item, subject_session_id=subject_session_id) is not None):
        return True
    if session.exec(select(LibraryPageRow.page_id).where(
        LibraryPageRow.owner_user_id == item.owner_user_id, LibraryPageRow.project_id == item.project_id,
        LibraryPageRow.work_item_id == item.id, LibraryPageRow.writer_session_id == subject_session_id,
    ).limit(1)).first() is not None:
        return True
    canonical_id = item_findings_id(session=session, work_item_id=item.id)
    if session.exec(select(FactoryEventRow.seq).where(
        FactoryEventRow.user_id == item.owner_user_id, FactoryEventRow.project_id == item.project_id,
        FactoryEventRow.work_item_id == item.id, FactoryEventRow.session_id == subject_session_id,
        FactoryEventRow.kind == "report.written", FactoryEventRow.source == "mcp",
        col(FactoryEventRow.data)["page_id"].as_string() == canonical_id,
    ).limit(1)).first() is not None:
        return True
    page_id = update_page_of(session=session, owner_user_id=item.owner_user_id, project_id=item.project_id,
                             session_id=subject_session_id)
    if page_id is None or page_id == canonical_id:
        return False
    return session.exec(select(PageVersionRow.version).where(
        PageVersionRow.page_id == page_id,
        col(PageVersionRow.actor)["kind"].as_string() == "session",
        col(PageVersionRow.actor)["id"].as_string() == subject_session_id,
    ).limit(1)).first() is not None


def _start_line_head(*, item: WorkItem, next_agent: FlowAgent, harness: Harness, update_page_id: str | None) -> str:
    """The sidecar's own words that open a hand-off's start line on ``harness``. A note follows on its own line."""
    kind = item.work_kind
    if kind is None and next_agent != "start_work":
        raise HandoffError("invalid_argument", hint=KIND_REQUIRED_HINT)
    skills = skills_instruction(kind, next_agent, harness=harness)
    short_id = short_work_item_id(work_item_id=item.id)
    head = (
        f"{FLOW_AGENT_LABELS[next_agent]} on work item {short_id}{kind_words(kind)}. "
        f"Read it with work_item_get for {item.id}" + (f", and {skills}." if skills else ".")
    )
    if kind is None:
        head += PICK_KIND_INSTRUCTION
    if update_page_id:
        head += f" Then {update_page_instruction(update_page_id)}"
    return (head + review_facts_instruction(next_agent, harness=harness)
            + approval_instruction(next_agent, harness=harness))


def _start_line_heads(*, item: WorkItem, next_agent: FlowAgent, update_page_id: str | None) -> dict[StartHarness, str]:
    """The opening words of a hand-off's start line on each harness a Start can pick (``Proposal.start_line_heads``)."""
    return {harness: _start_line_head(item=item, next_agent=next_agent, harness=harness, update_page_id=update_page_id)
            for harness in get_args(StartHarness)}


def start_line_for_harness(
    *, start_line: str, item: WorkItem, next_agent: FlowAgent, update_page_id: str | None, proposed: Harness,
    picked: Harness,
) -> str:
    """A hand-off go's start line on the harness the user picked. The card already puts the picked harness's
    opening words in place (``Proposal.start_line_heads``), so its line passes unchanged. A line that still opens
    with the words for the proposal's harness names skills that may not reach ``picked``, so those words are
    rebuilt for ``picked``, and the rest of the line, the note and any edit after those words, stays. A line
    whose opening words the user edited stays as written."""
    head = _start_line_head(item=item, next_agent=next_agent, harness=proposed, update_page_id=update_page_id)
    if picked == proposed or not start_line.startswith(head):
        return start_line
    rebuilt = _start_line_head(item=item, next_agent=next_agent, harness=picked, update_page_id=update_page_id)
    return rebuilt + start_line.removeprefix(head)


class Suggestion(NamedTuple):
    """The pick a hand-off's next-agent ask opens on in place of its prefill, and the agent that suggested it."""

    pick: HarnessPick
    by: FlowAgent
    model_alias: str | None = None
    unavailable_suggested_model: bool = False


def _proposal(
    *, item: WorkItem, next_agent: FlowAgent, note: str | None, opening: StartPrefill, update_page_id: str | None,
    suggestion: Suggestion | None = None,
) -> Proposal:
    """The proposal a hand-off's next-agent ask shows. It opens on ``opening``'s prefill, or on ``suggestion``'s
    pick, which it then also stores whole as its ``recommended_*`` fields with ``suggested_by``, so the card can
    mark each pick that still holds the suggestion and the launch can record what was recommended."""
    kind = item.work_kind
    pick = suggestion.pick if suggestion is not None else opening.prefill
    start_line = _start_line_head(item=item, next_agent=next_agent, harness=pick.harness,
                                  update_page_id=update_page_id)
    if note:
        start_line += "\n" + note
    heads = _start_line_heads(item=item, next_agent=next_agent, update_page_id=update_page_id)
    unavailable = suggestion is not None and suggestion.unavailable_suggested_model
    recommended = {} if suggestion is None or unavailable else {
        "recommended_harness": pick.harness, "recommended_model": pick.model,
        "recommended_effort": pick.effort, "recommended_ultracode": pick.ultracode,
        "suggested_by": suggestion.by,
    }
    # Validated with extra keys forbidden, so a key ``Proposal`` lacks fails here rather than being dropped. Built
    # with ``dict(...)`` keywords, so a key the pick or the suggestion repeats raises rather than overwriting.
    return Proposal.model_validate(dict(
        flow_agent=next_agent, work_item_id=item.id, work_kind=kind, start_line=start_line,
        repositories=item.repositories, branch=item.branch, working_folder="", start_line_heads=heads,
        model_alias=suggestion.model_alias if suggestion else opening.model_alias,
        unavailable_suggested_model=unavailable, **pick.model_dump(exclude={"mode"}), **recommended,
    ), extra="forbid")


def kept_suggestion(*, session: Session, suggested: SuggestedPicks | None) -> SuggestedPicks | None:
    """``suggested`` while the person's "Suggest each agent's picks" is on, and None while it is off, so a
    suggestion that arrives then is dropped."""
    if suggested is None or not keeps_suggestions_in_transaction(session=session):
        return None
    return suggested


def _suggestion(
    *, session: Session, launch: FactoryEventRow, flow_agent: FlowAgent, opening: StartPrefill,
    suggested: SuggestedPicks | None, signed_off: bool = False,
) -> Suggestion | None:
    """The suggestion a next-agent ask opens on: ``suggested`` laid over the prefill, by the agent whose launch
    is ``launch``. Refuses, with a hint for that agent, picks no start on the landing harness takes.
    ``signed_off`` marks the suggestion of a sign-off the person just signed: the agent's call checked it against
    the kind's picks of that moment, so one that no longer fits them is dropped, and the person's Sign off stands."""
    enabled = kept_suggestion(session=session, suggested=suggested) is not None
    # A click can still carry the original preview after suggestions were turned off. Check that the
    # preview can run, but do not put a disabled suggestion on the new card.
    if suggested is None or (not enabled and not signed_off):
        return None
    try:
        pick = suggested_pick(
            prefill=opening.prefill, suggested=suggested,
            suggester_on_mindshub=runs_on_mindshub(
                session=session, harness=launch.harness, launch_mode=launch.data.get("launch_mode"),
            ),
        )
        model_alias = opening.model_alias if suggested.model is None and pick.harness == opening.prefill.harness else None
        if pick.harness == "claude_code":
            assert pick.launch_mode is not None
            menu = model_menu_in_transaction(session=session, owner=launch.user_id)
            if suggested.model is not None:
                model = resolve_suggested_claude_model(menu=menu, launch_mode=pick.launch_mode, model=suggested.model)
                version = claude_model_version(model=model)
                model_alias = version.family if version else None
                pick = pick.model_copy(update={"model": model})
            pick = claude_handoff_pick(session=session, menu=menu, pick=pick, suggested=suggested)
        if not enabled:
            return None
        if pick.harness == "codex_engine" and not EngineStartEfforts(session).offers(pick.model, pick.effort):
            raise SuggestionRefused(
                "Codex · MindsHub offers no such effort for that model. Suggest a lower effort, or leave it out."
            )
    except SuggestionRefused as refused:
        if signed_off:
            if isinstance(refused, ClaudeSuggestionUnavailable):
                return Suggestion(pick=opening.prefill, by=flow_agent, model_alias=opening.model_alias,
                                  unavailable_suggested_model=True)
            return None
        raise HandoffError("invalid_argument", hint=str(refused)) from None
    return Suggestion(pick=pick, by=flow_agent, model_alias=model_alias)


def _sign_off_suggestion(
    *, session: Session, item: WorkItem, launch: FactoryEventRow, suggested: SuggestedPicks | None,
) -> SuggestedPicks | None:
    """The suggestion a sign-off keeps for the ask its Sign off opens: ``suggested`` while the person's setting
    is on. Refuses, as a hand-off does, picks the next agent's card could not open on."""
    kept = kept_suggestion(session=session, suggested=suggested)
    if kept is not None:
        assert item.flow_step is not None
        _suggestion(session=session, launch=launch, flow_agent=item.flow_step,
                    opening=_handoff_opening(session=session, item=item, launch=launch), suggested=kept)
    return kept


def _previous_launch_pick(*, session: Session, item: WorkItem, launch: FactoryEventRow | None) -> HarnessPick | None:
    """The current agent's newest usable launch picks. A relaunch writes these at the top level and keeps
    the original start in launch.launched. Early agents can have neither a start record nor any picks."""
    if launch is None or (launch.user_id, launch.project_id, launch.work_item_id) != (
        item.owner_user_id, item.project_id, item.id,
    ):
        return None
    if not any(launch.data.get(key) for key in ("launch", "launch_mode", "model", "effort")):
        return None
    try:
        pick = HarnessPick.model_validate({**launch.data, "harness": launch.harness, "mode": item.mode})
    except ValidationError:
        return None
    # A catalog that went offline since an engine launch cannot change which harness the user chose.
    # Keep the level the engine ran on. Auto still needs a current offer for it before starting.
    check = pick
    if pick.harness == "codex_engine" and pick.effort in CODEX_START_EFFORTS:
        check = pick.model_copy(update={"effort": None})
    return pick if startable_pick(session=session, pick=check) else None


def _handoff_opening(*, session: Session, item: WorkItem, launch: FactoryEventRow | None) -> StartPrefill:
    """A forward hand-off keeps the previous agent's harness and sign-in. The effective kind row supplies
    the other picks only on that harness. A run again or a launch with no usable picks keeps the usual order."""
    previous = _previous_launch_pick(session=session, item=item, launch=launch)
    # A gate opened by the agent has no window to supply the user's defaults. Keep the original default
    # available for a run again or a hand-off without a usable launch.
    first = first_start_row(session=session, owner=item.owner_user_id, work_item_id=item.id) if previous is None else None
    default = None
    fallback_harness = None
    if first and first.start_opening:
        original = StartPrefill.model_validate(first.start_opening)
        if original.prefill_source == "user_default":
            default = original.prefill.model_copy(update={"model": original.model_alias or original.prefill.model})
        elif original.prefill_source in ("project_default", "recommended", "harness_default"):
            # None of these is a pick the user saved, so the hand-off keeps only the harness and reads its
            # defaults as they stand now.
            fallback_harness = original.prefill.harness
    # Resolve the project override before comparing harnesses. A matching personal row cannot displace it.
    opening = resolve_start_prefill(
        session=session, owner=item.owner_user_id, project_id=item.project_id, work_kind=item.work_kind, mode=item.mode,
        user_default=default, fallback_harness=fallback_harness, record_handoff_scope=True,
        claude_launch_mode=previous.launch_mode if previous is not None else None,
    )
    # A family can now resolve to a release with fewer levels than the original pick.
    if opening.prefill.harness == "claude_code" and (opening.model_alias or opening.prefill.model in CLAUDE_MODEL_ALIASES):
        menu = model_menu_in_transaction(session=session, owner=item.owner_user_id)
        shown = claude_handoff_pick(session=session, menu=menu, pick=opening.prefill)
        opening = opening.model_copy(update={"prefill": shown})
    if previous is None:
        return opening
    kind = opening.prefill
    if not isinstance(kind, ResolvedKindPick):
        return StartPrefill(prefill=previous, prefill_source="previous_launch")
    if kind.harness == previous.harness:
        if kind.launch_mode == previous.launch_mode:
            return opening
        shown = kind.model_copy(update={"launch_mode": previous.launch_mode, "kind_pick": kind})
        return opening.model_copy(update={"prefill": shown})
    shown = kind.model_copy(update={**previous.model_dump(), "kind_pick": kind})
    return StartPrefill(prefill=shown, prefill_source="previous_launch")


def _sent_back_opening(*, session: Session, item: WorkItem, redo_of: str) -> StartPrefill | None:
    """The picks a Send back's new attempt opens on: the harness, launch mode, model, effort and Ultracode the
    sent-back attempt ``redo_of`` launched on, in the work item's mode now. None when its launch left no record, or
    when a Start can't launch those picks now, such as a model its harness no longer takes."""
    record = session.get(FactorySessionRecordRow, redo_of)
    if record is None:
        return None
    try:
        launched = LaunchPick.model_validate(record.launch).launched.model_copy(update={"mode": item.mode})
        opening = StartPrefill(prefill=launched, prefill_source="sent_back_attempt")
    except ValidationError:
        return None
    return opening if startable_pick(session=session, pick=launched) else None


def _handoff_note(proposal: Proposal) -> str | None:
    """The person's note on a hand-off's start line, which follows the sidecar's opening words for the proposal's
    harness on its own line (``_proposal``). A line whose opening words the person edited is all their own words."""
    head = (proposal.start_line_heads or {}).get(proposal.harness, "")
    return proposal.start_line.removeprefix(head).removeprefix("\n") or None


def reopen_handoffs_for_kind(*, session: Session, item: WorkItem) -> None:
    """Open each waiting hand-off of ``item`` to a next agent again on its new kind and that kind's picks, in the
    caller's write. A run again or a Send back offers the same agent again on the new kind, a Send back with the
    person's note; any other hand-off offers the new kind's next agent. A go that already claimed its launch keeps
    the kind, since that agent is starting."""
    rows = session.exec(select(AskRow).where(
        AskRow.user_id == item.owner_user_id, AskRow.project_id == item.project_id, AskRow.work_item_id == item.id,
        AskRow.kind == "next_agent", col(AskRow.go_used_at).is_(None),
        (AskRow.state == "open") | (AskRow.decision == "start"),
    )).all()
    for row in rows:
        proposal = proposal_of(row=row)
        # An ended agent's card holds no proposal until the person picks, and that pick reads the kind then.
        if row.handoff is None or proposal is None:
            continue
        if row.launch_session_id is not None:
            raise WorkKindFixed
        subject = Handoff.model_validate(row.handoff).flow_agent
        if proposal.flow_agent == subject:
            next_agent, note = subject, _handoff_note(proposal)
        else:
            next_agent, note = following_agent(work_kind=item.work_kind, flow_agent=subject), None
        if next_agent is None:
            continue
        launch = None
        if next_agent != subject and row.session_id is not None:
            state = last_launch_state_in_transaction(session=session, session_id=row.session_id)
            if state is not None:
                launch = state[0]
        opening = _handoff_opening(session=session, item=item, launch=launch)
        row.start_opening = opening.for_handoff_storage()
        reopen_launch_ask(session=session, row=row, reason="work_kind_changed", proposal=_proposal(
            item=item, next_agent=next_agent, note=note, opening=opening, update_page_id=row.update_page_id,
        ))


def record_document_handoff(*, session: Session, item: WorkItem, session_id: str, stage: FlowAgent, summary: str) -> None:
    """One entry per completed stage run, whether the agent or the window opens its successor. Plan's stage gets none
    here, since each of its sign-offs writes its own (``record_plan_sign_off``)."""
    from cowork.factory.library import append_findings_handoff

    if stage == "start_work":
        return
    append_findings_handoff(
        session=session, item=item, session_id=session_id, stage=stage, handoff_id=f"handoff:{session_id}",
        summary=summary, at=datetime.now(UTC),
    )


def record_plan_sign_off(*, session: Session, item: WorkItem, signed: AskRow, version: int) -> None:
    """The Findings' change log entry of the Plan sign-off ``signed``, one for each sign-off, which names the
    ``version`` of the User story that holds the signed plan and never the plan's own text."""
    from cowork.factory.library import append_findings_handoff

    assert signed.session_id is not None
    stopped = " The user stopped the work item here." if signed.decision == "stop_here" else ""
    append_findings_handoff(
        session=session, item=item, session_id=signed.session_id, stage="start_work", handoff_id=f"plan:{signed.ask_id}",
        summary=f"Signed off as version {version} of the User story.{stopped}", at=datetime.now(UTC),
    )


def signed_plan_pointer(*, session: Session, item: WorkItem) -> str:
    """What the ask of the agent after Plan says in place of the plan: which version of the User story holds it. A plan
    signed off before the sign-off saved it as a version of its own is named with no version."""
    version = signed_story_version(session=session, work_item_id=item.id)
    if version is None:
        return "The signed plan is in the User story."
    return signed_version_line(version)


def _open(
    *, session: Session, item: WorkItem, subject_session_id: str, kind: Literal["next", "ended", "final", "sign_off"],
    next_agent: FlowAgent | None, summary: str, source: EventSource = "sidecar", redo_of: str | None = None,
    note: str | None = None, report_digest: str | None = None, update_page_id: str | None = None,
    suggested: SuggestedPicks | None = None, signed_off: bool = False, sent_back: bool = False,
    open_high_findings: int | None = None,
) -> Ask:
    """Open the subject's hand-off ask. ``update_page_id`` is the Library page the next agent may update, which
    only a run again of an agent started to update it carries. ``suggested`` is the picks the subject suggested
    for the next agent: a next-agent ask opens on them, and a sign-off keeps them for the ask its Sign off opens.
    ``signed_off`` marks them as the picks of the sign-off the person just signed (``_suggestion``). ``sent_back``
    marks the new attempt of ``redo_of`` that the person's Send back asks for: it opens on that attempt's own picks
    and starts at once, or on the kind's picks and waits on the person's Start when those can't start now
    (``Handoff.sent_back``)."""
    assert update_page_id is None or next_agent is not None
    subject = last_launch_state_in_transaction(session=session, session_id=subject_session_id)
    if subject is None or item.flow_step is None:
        raise HandoffError("wrong_agent")
    launch = subject[0]
    if (launch.user_id, launch.project_id, launch.work_item_id, launch.data["flow_agent"]) != (
        item.owner_user_id, item.project_id, item.id, item.flow_step,
    ):
        raise HandoffError("wrong_agent")
    if kind in ("sign_off", "next", "final") and redo_of is None:
        preceding = skill_stops.owed(
            db=session, item=item, session_id=subject_session_id,
            steps=skill_stops.stage_steps(db=session, item=item, session_id=subject_session_id),
            before="sign_off" if kind == "sign_off" else None,
        )
        if preceding:
            # The person's own calls end here, which their routes answer with this code. An agent's call for the same
            # progress was refused with a hint before it opens anything (``_refuse_owed_stop``).
            raise HandoffError("skill_stop_due", hint=f"Wait for the person to answer {preceding.id}.")
    if kind == "next" and redo_of is None:
        # Every forward hand-off opens here: the agent's own ``step_done``, the page's Start and an ended card's Start.
        _refuse_after_stop_here(session=session, item=item, subject_session_id=subject_session_id)
    # A hand-off often leaves its agent idle and never ended, so mark its MindsHub total due.
    mark_read_due(session=session, session_id=subject_session_id)
    opening = proposal = None
    sent_back_mark: SentBack | None = None
    if sent_back:
        assert next_agent is not None and redo_of is not None and suggested is None
        opening = _sent_back_opening(session=session, item=item, redo_of=redo_of)
        sent_back_mark = "waits" if opening is None else "starts"
    if next_agent:
        opening = opening or _handoff_opening(session=session, item=item, launch=launch if redo_of is None else None)
        proposal = _proposal(
            item=item, next_agent=next_agent, note=note, opening=opening, update_page_id=update_page_id,
            suggestion=_suggestion(session=session, launch=launch, flow_agent=item.flow_step, opening=opening,
                                   suggested=suggested, signed_off=signed_off),
        )
    kept = _sign_off_suggestion(session=session, item=item, launch=launch, suggested=suggested) if kind == "sign_off" else None
    opened, _ = record_opening_in_transaction(
        db=session, user_id=item.owner_user_id, project_id=item.project_id, source=source,
        ask=Ask(
            ask_id=str(uuid4()), kind="sign_off" if kind == "sign_off" else "next_agent",
            session_id=subject_session_id, work_item_id=item.id, harness=launch.harness, summary=summary,
            proposal=proposal, answerable_in=["inbox", "tab"],
            handoff=Handoff(kind=kind, flow_agent=item.flow_step, redo_of=redo_of, report_digest=report_digest,
                            report_written=_report_written(
                                session=session, item=item, subject_session_id=subject_session_id,
                                draft=summary if kind == "sign_off" else "",
                            ),
                            suggested=kept, sent_back=sent_back_mark, open_high_findings=open_high_findings,
                            sent_back_at=datetime.now(UTC) if sent_back_mark is not None else None,
                            then=sign_off_then(session=session, item=item, flow_agent=item.flow_step, launch=launch,
                                               suggested=kept) if kind == "sign_off" else None),
        ),
    )
    assert opened is not None
    if kind == "next" and redo_of is None and summary:
        record_document_handoff(session=session, item=item, stage=item.flow_step, session_id=subject_session_id,
                                summary=opened.summary)
    if note and (not opened.proposal or opened.proposal.start_line != proposal.start_line):
        raise HandoffError("invalid_argument")
    if opening is not None:
        row = session.get(AskRow, opened.ask_id)
        assert row is not None
        row.start_opening = opening.for_handoff_storage()
        row.update_page_id = update_page_id
    return opened


def open_next_in_transaction(
    *, session: Session, item: WorkItem, subject_session_id: str, next_agent: FlowAgent | None,
    summary: str, redo_of: str | None = None, note: str | None = None, update_page_id: str | None = None,
    source: EventSource = "sidecar", suggested: SuggestedPicks | None = None, sent_back: bool = False,
) -> Ask:
    """Open the subject's next-agent ask. ``source`` is ``window`` when the user's own call opens it, so the go
    on it records ``started_by`` ``user`` (``launches._started_by``). ``suggested`` is the picks the subject
    suggested for ``next_agent`` with the sign-off the person just signed. ``sent_back`` opens the new attempt a
    Send back asks for (``_open``)."""
    return _open(
        session=session, item=item, subject_session_id=subject_session_id, kind="next" if next_agent else "final",
        next_agent=next_agent, summary=summary, source=source, redo_of=redo_of, note=note,
        update_page_id=update_page_id, suggested=suggested, signed_off=True, sent_back=sent_back,
    )


_SIGN_OFF_AGENTS = {"start_work", "build", "debug", "review", "pr_review"}


def _offers_draft_pr(*, item: WorkItem, flow_agent: FlowAgent, harness: Harness | None) -> bool:
    """Whether this writer's own draft PR requests come after its Sign off, so the Sign off opens no next agent."""
    from cowork.factory.mcp_tools import TOOLS

    draft_pr = TOOLS.get(DRAFT_PR_TOOL)
    return flow_agent in CODE_FIRST_AGENTS and draft_pr is not None and draft_pr.offered_to(
        flow_agent=flow_agent, harness=harness, work_item_id=item.id,
    )


def sign_off_successor(*, item: WorkItem, flow_agent: FlowAgent, harness: Harness | None) -> FlowAgent | None:
    """The successor Cowork proposes on approval, once this writer has no separate draft PR action due."""
    if _offers_draft_pr(item=item, flow_agent=flow_agent, harness=harness):
        return None
    return following_agent(work_kind=item.work_kind, flow_agent=flow_agent)


def _offers_linear_ticket(*, session: Session, item: WorkItem, harness: Harness | None) -> bool:
    """Whether Plan's draft Sign off leaves a Linear ticket due: the Plan has the tool that creates it, and the work
    item can take the ticket now (``takes_linear_ticket``)."""
    from cowork.factory.mcp_tools import TOOLS

    tool = TOOLS.get(LINEAR_CREATE_TOOL)
    return (tool is not None and tool.offered_to(flow_agent="start_work", harness=harness, work_item_id=item.id)
            and takes_linear_ticket(session=session, item=item))


def send_back_agent(*, work_kind: WorkKind | None, flow_agent: FlowAgent) -> FlowAgent | None:
    """The agent a sign-off's Send back runs again: Plan its own draft, and a writer the kind's first writer
    (``first_writer``). None where a sign-off takes no Send back."""
    if flow_agent == "start_work":
        return "start_work"
    return first_writer(work_kind) if flow_agent in WRITERS else None


def send_back_target(*, item: WorkItem, flow_agent: FlowAgent) -> FlowAgent | None:
    return send_back_agent(work_kind=item.work_kind, flow_agent=flow_agent)


def _plan_started_at(*, session: Session, launch: FactoryEventRow) -> datetime | None:
    """When the Plan of ``launch`` started: the first launch of its session, or of the earliest session it goes on
    from, as a new attempt after a Send back or a run again (``redo_of``) or from a resume card (``continues``). A
    relaunch and a new attempt come after edits the draft may not hold, so neither moves the start. None when a delete
    of agent records took that first launch: it leaves an earlier session no launch, and an agent that runs its newest
    one alone, which can be a relaunch."""
    started = launch
    seen: set[str] = set()
    session_id: str | None = launch.session_id
    while session_id is not None and session_id not in seen:
        seen.add(session_id)
        first = session.exec(select(FactoryEventRow).where(
            FactoryEventRow.session_id == session_id, FactoryEventRow.source == "launcher",
            FactoryEventRow.kind == "session.launching",
        ).order_by(col(FactoryEventRow.seq)).limit(1)).first()
        if first is None:
            return None
        data = SessionLaunchingData.model_validate(first.data)
        if data.relaunch is not None:
            return None
        started = first
        session_id = data.redo_of or data.continues
    return started.at


def sign_off_then(
    *, session: Session, item: WorkItem, flow_agent: FlowAgent, launch: FactoryEventRow,
    suggested: SuggestedPicks | None,
) -> SignOffThen | None:
    """What a sign-off of ``flow_agent`` leads to now (``SignOffThen``): the one rule that names the sign-off's
    buttons and that its answer acts on (``handoff_answers``). ``launch`` is the signed-off agent's newest launch,
    whose harness decides what its Sign off leaves due, and ``suggested`` is the suggestion the sign-off keeps. A
    next agent's ``next_pick`` is the pick its opened ask would propose: the hand-off's opening with ``suggested``
    laid over it, as ``_open`` lays it, and its ``next_start_line_heads`` the opening words of that ask's start line,
    which a Sign off opens with no note and no Library page to update. Plan's ``replaces_edit`` is the newest version
    of the User story that anyone made since Plan started (``_plan_started_at``) and since the last signed version,
    which the signed plan replaces.

    None while the work item has no kind, since no agent follows Plan yet. None too where the agent's own work goes
    on and only Cowork's line would carry it there, on a harness Cowork has no sender for
    (``sign_off_line.LINE_HARNESSES``), such as an Anton Review's: its click sends nothing, so the window keeps Sign
    off's own name rather than name a step the click doesn't start."""
    from cowork.factory.sign_off_line import LINE_HARNESSES

    if item.work_kind is None:
        return None
    send_back_to = send_back_target(item=item, flow_agent=flow_agent)
    replaces_edit = None
    if flow_agent == "start_work" and item.notes_page_id is not None:
        replaces_edit = newest_version_since(
            session=session, page_id=item.notes_page_id, at=_plan_started_at(session=session, launch=launch),
            signed=signed_story_version(session=session, work_item_id=item.id),
        )
    if flow_agent == "start_work" and _offers_linear_ticket(session=session, item=item, harness=launch.harness):
        # Plan's ticket has a line on every harness, an Anton Plan's by its own sender (``anton_ticket_line``).
        return SignOffThen(goes_on="linear_ticket", send_back_to=send_back_to, replaces_edit=replaces_edit)
    goes_on: SignOffGoesOn = "draft_pr"
    if not _offers_draft_pr(item=item, flow_agent=flow_agent, harness=launch.harness):
        next_agent = following_agent(work_kind=item.work_kind, flow_agent=flow_agent)
        if next_agent is not None:
            opening = _handoff_opening(session=session, item=item, launch=launch)
            suggestion = _suggestion(session=session, launch=launch, flow_agent=flow_agent, opening=opening,
                                     suggested=suggested, signed_off=True)
            pick = suggestion.pick if suggestion else opening.prefill
            next_pick = NextStagePick(
                **pick.model_dump(include=set(NextStagePick.model_fields)),
                model_alias=suggestion.model_alias if suggestion else opening.model_alias,
            )
            return SignOffThen(
                next_agent=next_agent, send_back_to=send_back_to, next_pick=next_pick,
                next_start_line_heads=_start_line_heads(item=item, next_agent=next_agent, update_page_id=None),
                replaces_edit=replaces_edit,
            )
        goes_on = "own_work"
    if launch.harness not in LINE_HARNESSES:
        return None
    return SignOffThen(goes_on=goes_on, send_back_to=send_back_to, replaces_edit=replaces_edit)


def sign_off_buttons(then: SignOffThen | None) -> SignOffThen | None:
    """What the buttons of a sign-off with ``then`` name, and the version its card says they replace: all of it but
    ``next_pick``, the pick the window's picks pill opens on, and ``next_start_line_heads``, the start line its menu
    shows. The one-click Start sends the pick the pill shows, so a pick that changed after the sign-off opened, as when
    the person turned off "Suggest each agent's picks", changes no button, and the answer takes the click as it is. The
    next agent's ask then proposes the pick and the start line as they stand."""
    return then.model_copy(update={"next_pick": None, "next_start_line_heads": None}) if then is not None else None


def card_says(*, session: Session, item: WorkItem, shown: SignOffThen, now: SignOffThen | None) -> bool:
    """Whether the card of a sign-off with ``shown`` already says what its answer does ``now`` (``sign_off_buttons``).
    A card that names a version the signed plan replaces says so of the user's own later edits too: they read the line
    and edited on, and a card opened again would show them the same line. A later version by anyone else is news."""
    if (now is not None and item.notes_page_id is not None
            and shown.replaces_edit is not None and now.replaces_edit is not None
            and only_the_user_saved_since(session=session, page_id=item.notes_page_id, version=shown.replaces_edit)):
        shown = shown.model_copy(update={"replaces_edit": now.replaces_edit})
    return sign_off_buttons(shown) == sign_off_buttons(now)


#: The agents whose sign-off takes Stop here (``handoff_answers``) on a work item whose kind has an agent after them:
#: it signs the agent off, opens no next agent's ask, and offers the work item's close at once
#: (``close_after_sign_off``). Mirrored in cowork's ``STOP_HERE_AGENTS`` in
#: ``src/renderer/cowork/factory/asks/SignOffControls.tsx``.
STOP_HERE_AGENTS: frozenset[FlowAgent] = frozenset({"start_work", "build", "debug"})

#: What an agent's hand-off after the person's Stop here tells it (``_refuse_after_stop_here``).
STOPPED_HERE_HINT = ("The person chose Stop here on your sign-off: they are closing the work item at this hand-off, so "
                     "no agent follows yours. Don't hand off. End your turn.")


def _refuse_after_stop_here(*, session: Session, item: WorkItem, subject_session_id: str) -> None:
    """Refuse a forward hand-off from the subject once the person answered its newest sign-off with Stop here. Stop
    here opens no next agent and sends the agent no line (``handoff_answers``), but an agent still in its turn could
    hand off by itself, and the ask that opened would let Auto or a window start the next agent before the close
    lands. The refusal reads ``not_open``, as a hand-off on a closed work item does, since the person is closing this
    one. It holds only while the stop does (``stop_in_force``): the work item's reopen, as Close's Undo, lifts it."""
    signed = latest_sign_off(session=session, item=item, subject_session_id=subject_session_id)
    if signed is not None and stop_in_force(session=session, item=item, signed=signed):
        raise HandoffError("not_open", hint=STOPPED_HERE_HINT)

#: Why a sign-off opened again at its answer: what its answers lead to changed after it opened (``reopen_sign_off``).
#: The window reads it as a reopen whose reason it names nowhere.
SIGN_OFF_THEN_CHANGED = "sign_off_then_changed"


def reopen_sign_off(*, session: Session, row: AskRow, then: SignOffThen | None) -> None:
    """Open the sign-off ``row`` again with ``then``, what its answers lead to now, in the caller's write. The work
    item changed after the sign-off opened, such as its kind or its Project's Linear team, so its buttons named what a
    click no longer does (``sign_off_buttons``). It opens under a new ``opened_seq``, as a
    next-agent ask does when its work item changes (``ask_broker.reopen_launch_ask``), so the window draws the new
    buttons, and only a click on them answers it."""
    row.handoff = Handoff.model_validate(row.handoff).model_copy(update={"then": then}).model_dump(mode="json")
    reopen_launch_ask(session=session, row=row, reason=SIGN_OFF_THEN_CHANGED)


def _check_sign_off(*, item: WorkItem) -> None:
    if item.flow_step not in _SIGN_OFF_AGENTS:
        raise HandoffError("invalid_argument")


def open_manual_gate_in_transaction(*, session: Session, item: WorkItem, subject_session_id: str,
                                    request: GateRequest) -> Ask:
    signed = None
    if request.kind == "next_agent":
        signed = _require_start_draft(session=session, item=item, subject_session_id=subject_session_id)
    if outstanding_handoff(session=session, item=item, subject_session_id=subject_session_id):
        raise HandoffError("gate_open")
    if item.flow_step is None:
        raise HandoffError("not_open")
    if request.kind == "sign_off":
        _check_sign_off(item=item)
        # A signed-off agent's work is accepted, so a second sign-off would only open another next-agent ask.
        latest = latest_sign_off(session=session, item=item, subject_session_id=subject_session_id)
        if counts_as_sign_off(session=session, item=item, signed=latest):
            raise HandoffError("signed_off")
        target = None
        kind = "sign_off"
    else:
        target = following_agent(work_kind=item.work_kind, flow_agent=item.flow_step)
        kind = "next" if target else "final"
    return _open(session=session, item=item, subject_session_id=subject_session_id, source="window", kind=kind,
                 next_agent=target, summary=signed_plan_pointer(session=session, item=item) if signed else "")


def open_manual_gate(*, db_uri: str, owner: str, work_item_id: str, request: GateRequest) -> Ask:
    with write_transaction(db_uri=db_uri) as db:
        item = get_work_item_in_transaction(session=db, owner_user_id=owner, work_item_id=work_item_id)
        subject = current_flow_session(session=db, item=item)
        if subject is None:
            raise HandoffError("not_open")
        # The unbound gate must not skip a pending answer or make the person's choice after Deny.
        if request.kind == "next_agent" and item.flow_step in CODE_FIRST_AGENTS:
            stage = StageSignOff(subject, latest_sign_off(session=db, item=item, subject_session_id=subject))
            if (_draft_holding_handoff(session=db, item=item, stage=stage)
                    and hand_off_due_after_sign_off(session=db, item=item, subject_session_id=subject)):
                raise HandoffError("draft_pr_due")
        opened = open_manual_gate_in_transaction(session=db, item=item, subject_session_id=subject, request=request)
    notifier_for(db_uri=db_uri).publish()
    return opened


def _codex_writer_plan(*, item: WorkItem, scope: SessionScope, args: StepDoneInput) -> bool:
    """Both Codex harnesses report their writer's plan through step_done, including an unsplit plan."""
    return (scope.harness in CODEX_HARNESSES and item.flow_step in PLAN_STEPS
            and args.agent_step == PLAN_STEPS[item.flow_step] and args.next is None)


def latest_writer_plan(*, session: Session, item: WorkItem, session_id: str) -> AskRow | None:
    return session.exec(_subject_asks(item=item, subject_session_id=session_id).where(
        AskRow.source == "sidecar", AskRow.kind == "plan_review", col(AskRow.handoff)["kind"].as_string() == "plan",
    ).limit(1)).first()


#: Why a Codex tab writer's open Plan ask closed when ``/new`` or ``/resume`` moved its tab to another conversation.
CONVERSATION_CHANGED = "Conversation changed"


def withdraw_hosted_plan_on_conversation_change(*, session: Session, session_id: str, conversation: str) -> list[str]:
    """Withdraw a Codex tab writer's open Plan ask from an earlier conversation, in the caller's transaction, now
    that its tab runs ``conversation``. Return the ids of the asks it withdrew.

    The Inbox approves a Codex tab's plan only in the conversation that reported it (``hosted_plan_approved``), so
    no click could approve such an ask, and it would hold the agent's hand-off. A plan reported before the tab's
    conversation reached Cowork names none, so it goes too. A plan the conversation itself reported stays open, as
    does an answered one, which ``hosted_plan_approved`` checks against the conversation at a restore."""
    withdrawn = []
    for row in session.exec(select(AskRow).where(
        AskRow.session_id == session_id, AskRow.harness == "codex_tab", AskRow.source == "sidecar",
        AskRow.kind == "plan_review", AskRow.state == "open", col(AskRow.handoff)["kind"].as_string() == "plan",
    )).all():
        if row.conversation_id != conversation:
            finish_in_transaction(session=session, row=row, state="withdrawn", reason=CONVERSATION_CHANGED,
                                  source="sidecar")
            withdrawn.append(row.ask_id)
    return withdrawn


def hosted_plan_approved(*, session: Session, tab: FactoryHostedTab, plan: AskRow) -> bool:
    """Whether a Codex tab writer's restore may resume with the write setting its plan's go grants.

    ``tab.approved_plan_seq`` is the record of the go: the Inbox approval sets it in the transaction that settles
    the ask (``handoff_answers._decide``), and only a restore or Resume carries it to the next process
    (``hosted_tabs.record_spawned``). A tab with no pointer gets no write setting, so after a rollback, or an
    approval that landed before the launch's process registered, the agent reports its plan again and the person
    approves it once more. The plan must also come from the conversation the tab runs now, and no Start, Reopen or
    Start again may have followed it.

    An approval covers the newest plan the sidecar accepted. When the agent revises its plan and the sidecar refuses
    the revision (``plan_not_shown_in_full``), the earlier approval stays in force, so a restore before the agent
    reports an accepted revision resumes with write access, although the agent was told its report failed."""
    if (plan.harness != "codex_tab" or plan.state != "answered" or plan.answered_in != "inbox"
            or plan.decision != "approve_review_edits" or not tab.harness_session_id
            or plan.conversation_id != tab.harness_session_id or tab.approved_plan_seq != plan.opened_seq):
        return False
    return only_resumed_since(session=session, tab=tab, seq=plan.opened_seq)


def only_resumed_since(*, session: Session, tab: FactoryHostedTab, seq: int) -> bool:
    """Whether every launch of the tab after ``seq`` restored or resumed its conversation. A new Start, Reopen or
    Start again can reuse the Cowork session id, and only resuming the existing conversation keeps a plan's
    approval. The durable launches count even when a new process never registered."""
    intent = col(FactoryEventRow.data)["relaunch"].as_string()
    restart = session.exec(select(FactoryEventRow.seq).where(
        FactoryEventRow.session_id == tab.tab_id, FactoryEventRow.source == "launcher",
        FactoryEventRow.kind == "session.launching", FactoryEventRow.seq > seq,
        intent.is_(None) | intent.not_in(("restore", "resume")),
    ).limit(1)).first()
    return restart is None


def split_plan_approved_by_user(*, session: Session, item: WorkItem) -> bool:
    """Whether the user approved the work item's newest split Build plan in the Inbox. That approval started the
    Build parts, which never plan on their own, so it stands for their plan approval. Auto's approval of a split
    grants a part no edits, since Auto never grants a permission."""
    plans = session.exec(select(AskRow).where(
        AskRow.user_id == item.owner_user_id, AskRow.project_id == item.project_id, AskRow.work_item_id == item.id,
        AskRow.source == "sidecar", AskRow.kind == "plan_review", col(AskRow.handoff)["kind"].as_string() == "plan",
        col(AskRow.handoff)["flow_agent"].as_string() == "build",
    ).order_by(col(AskRow.opened_seq).desc())).all()
    split = next((plan for plan in plans if plan.parts), None)
    return (split is not None and split.state == "answered" and split.answered_in == "inbox"
            and split.decision == "approve_review_edits")


class PlanSubmission(NamedTuple):
    """The subject's Plan ask after a plan report: its id, or None when the report names none, whether this report
    opened it, and whether it still waits for the user's answer."""

    ask_id: str | None
    opened: bool
    is_open: bool


_NO_PLAN = PlanSubmission(ask_id=None, opened=False, is_open=False)


def _plan_submission(
    *, session: Session, item: WorkItem, session_id: str, scope: SessionScope, args: StepDoneInput, gate_open: bool,
    unsplit: bool,
) -> PlanSubmission:
    """Open or keep the subject's Plan ask. Only a plan with parts opens one, unless ``unsplit`` lets a plan
    without them open it too."""
    existing = latest_writer_plan(session=session, item=item, session_id=session_id)
    tab = session.get(FactoryHostedTab, session_id) if scope.harness == "codex_tab" else None
    conversation = tab.harness_session_id if tab and tab.launch_seq == scope.launch_seq else None
    reusable = True
    if scope.harness == "codex_tab" and existing is not None:
        assert scope.launch_seq is not None
        reusable = (existing.opened_seq > scope.launch_seq
                    and (existing.conversation_id is None or existing.conversation_id == conversation))
        if not reusable and tab is not None and existing.state == "answered":
            reusable = hosted_plan_approved(session=session, tab=tab, plan=existing)
    if not args.parts and not unsplit:
        if reusable and existing and existing.state == "open":
            return PlanSubmission(ask_id=existing.ask_id, opened=False, is_open=True)
        return _NO_PLAN

    finishing = args.next == "review"
    parts = [part.model_dump(mode="json") for part in args.parts or ()]
    estimate_text = plan_estimate_text(session=session, session_id=session_id, scope=scope)
    if (reusable and existing and existing.parts == parts
            and (finishing or existing.plan == args.summary and existing.estimate_text == estimate_text)):
        if existing.state == "open":
            return PlanSubmission(ask_id=existing.ask_id, opened=False, is_open=True)
        if existing.state == "answered" and existing.decision == "approve_review_edits":
            return _NO_PLAN if finishing else PlanSubmission(ask_id=existing.ask_id, opened=False, is_open=False)
    if gate_open:
        raise HandoffError("gate_open")
    if existing and existing.state == "open":
        finish_in_transaction(session=session, row=existing, state="withdrawn", reason="Plan revised", source="sidecar")
    opened, _ = record_opening_in_transaction(
        db=session, user_id=item.owner_user_id, project_id=item.project_id, source="sidecar", launch_seq=scope.launch_seq,
        ask=Ask(ask_id=str(uuid4()), kind="plan_review", work_item_id=item.id, session_id=session_id,
                handoff=Handoff(kind="plan", flow_agent=item.flow_step, report_written=False),
                harness=scope.harness, summary=args.summary, plan=args.summary, parts=args.parts or [],
                conversation_id=conversation, estimate_text=estimate_text,
                answerable_in=["inbox"]),
    )
    if opened is None:
        raise HandoffError("invalid_argument")
    if opened.plan != args.summary or opened.parts != (args.parts or []):
        # Only offer an approval for content the user can read in full. The broker's redaction of credential-shaped
        # text, or its cut of a long string, changed what the agent sent, so the agent can shorten or rephrase it.
        raise HandoffError("plan_not_shown_in_full")
    return PlanSubmission(ask_id=opened.ask_id, opened=True, is_open=True)


def _notify_handoff(
    *, session: Session, item: WorkItem, launch_name: str, kind: Literal["next", "final", "sign_off"],
    next_agent: FlowAgent | None,
) -> None:
    """Tell the project's coordinator (``notify_coordinator_in_transaction``), in the caller's write, that the agent
    ``launch_name`` handed off its step on ``item``. The notice names only the agent's launch name, the work item's ids, the step's label
    and its stop: the next agent's label, ``final`` or ``sign-off``. It never carries the agent's summary or the
    work item's title."""
    assert item.flow_step is not None
    step = FLOW_AGENT_LABELS[item.flow_step]
    if kind == "next":
        assert next_agent is not None
        stop = f"next: {FLOW_AGENT_LABELS[next_agent]}"
    elif kind == "final":
        stop = "final"
    else:
        stop = "sign-off"
    short_id = short_work_item_id(work_item_id=item.id)
    notify_coordinator_in_transaction(
        session=session, user_id=item.owner_user_id, project_id=item.project_id,
        subject=f"{launch_name} handed off {step}",
        body=f"{launch_name} handed off {step} on work item {short_id} ({item.id}). Stop: {stop}.",
    )


def finish_final_handoff(*, session: Session, item: WorkItem, row: AskRow) -> WorkItem:
    """Close ``row``, the closing note of the last agent of ``item``'s flow, in the caller's write, and return the
    work item as the rest of the write reads it.

    No agent follows, so nothing is left to answer: the note closes as ``withdrawn`` with ``FINAL_HANDOFF_WITHDRAWAL``
    and stays in History, so the work item leaves Needs you. Every reader of a final hand-off reads it whatever its
    state (``hand_off_due_after_sign_off``, ``carried_start_draft``, and the window's ``externalWriteDue``). The step
    moves to the last of the session's own steps when the agent has no Sign-off step or its newest sign-off was
    answered Sign off, so a PR review that skipped its Post report no longer reads Sign-off."""
    finish_in_transaction(session=session, row=row, state="withdrawn", reason=FINAL_HANDOFF_WITHDRAWAL, source="sidecar")
    handoff = Handoff.model_validate(row.handoff)
    assert row.session_id is not None
    record_document_handoff(session=session, item=item, stage=handoff.flow_agent, session_id=row.session_id,
                            summary=row.summary)
    if handoff.flow_agent not in FLOW_ENDING_AGENTS or item.flow_step != handoff.flow_agent:
        return item
    last = skill_stops.stage_steps(db=session, item=item, session_id=row.session_id)[-1].id
    if item.agent_step == last:
        return item
    if handoff.flow_agent in _SIGN_OFF_AGENTS:
        assert row.session_id is not None
        signed = latest_sign_off(session=session, item=item, subject_session_id=row.session_id)
        if not counts_as_sign_off(session=session, item=item, signed=signed):
            return item
    return report_agent_step(session=session, item=item, agent_step=last)


def close_waiting_final_handoffs_at_start(*, db_uri: str) -> None:
    """At start: close each closing note an earlier sidecar left waiting (``close_waiting_final_handoffs``)."""
    with startup_sessions(db_uri=db_uri) as (_, writer):
        with writer.begin():
            close_waiting_final_handoffs(session=writer)


def close_waiting_final_handoffs(*, session: Session) -> list[str]:
    """Close each closing note that still waits, in the caller's write, and return the ids it closed. A note an
    earlier sidecar opened before ``finish_final_handoff`` existed stays open with nothing to answer it. A final
    hand-off the person opened from the window with no note yet keeps waiting for the agent's note."""
    rows = session.exec(select(AskRow).where(
        AskRow.kind == "next_agent", AskRow.state == "open", col(AskRow.work_item_id).is_not(None),
        col(AskRow.handoff)["kind"].as_string() == "final", AskRow.summary != "",
    ).order_by(col(AskRow.opened_seq))).all()
    closed = []
    for row in rows:
        assert row.work_item_id is not None
        try:
            item = get_work_item_in_transaction(session=session, owner_user_id=row.user_id, work_item_id=row.work_item_id)
        except WorkItemNotFound:
            continue
        finish_final_handoff(session=session, item=item, row=row)
        closed.append(row.ask_id)
    return closed


def _check_final_note(*, session: Session, item: WorkItem, session_id: str) -> None:
    """Refuse the closing note of an agent with a Sign-off step that the person hasn't signed off. The note closes as
    it opens (``finish_final_handoff``), so nothing else would show that the person never signed the work off."""
    if item.flow_step not in _SIGN_OFF_AGENTS:
        return
    signed = latest_sign_off(session=session, item=item, subject_session_id=session_id)
    if not counts_as_sign_off(session=session, item=item, signed=signed):
        raise HandoffError("sign_off_required", hint=(
            'Open Sign-off with step_done(agent_step="sign_off", summary=...), omitting next, and wait for the '
            "person to sign off. Then write your closing note."
        ))


def _check_open_high_findings(*, item: WorkItem, args: StepDoneInput) -> None:
    """Review's sign-off alone carries the count, and in Auto it must, since Auto signs off without a person."""
    review_signs_off = item.flow_step == "review" and args.agent_step == "sign_off"
    if args.open_high_findings is not None and not review_signs_off:
        raise HandoffError("invalid_argument", hint="Send open_high_findings only with Review's sign-off.")
    if args.open_high_findings is None and review_signs_off and item.mode == "auto" and args.summary is not None:
        raise HandoffError("invalid_argument", hint=(
            "Send open_high_findings with your sign-off: how many high findings from the vulnerability pass are still "
            "open, even when zero."
        ))


def _take_kind_pick(*, session: Session, item: WorkItem, args: StepDoneInput) -> WorkItem:
    """Apply Start work's pick of the kind, sent with its sign-off, and return the work item as the rest of the call
    reads it. The first kind to arrive stays: a pick on a work item that has a kind changes nothing. A sign-off on a
    work item with no kind needs a pick, since the next agent comes from the kind. A sign-off that also sends next
    gets the hint to omit next (``_submit``)."""
    signs_off = args.agent_step == "sign_off" and args.summary is not None
    if args.work_kind is not None and not signs_off:
        raise HandoffError("invalid_argument", hint="Send work_kind only with your sign-off.")
    if item.work_kind is not None or not signs_off or "next" in args.model_fields_set:
        return item
    if args.work_kind is None or args.work_kind not in START_WORK_KINDS:
        raise HandoffError("invalid_argument", hint=KIND_REQUIRED_HINT)
    return set_agent_kind_pick(session=session, item=item, work_kind=args.work_kind)


class _PickedKindStop(HandoffError):
    """The refusal of the sign-off that picked a kind whose Plan has a stop. The pick and the kind's steps stay saved,
    so the agent can report the stop next."""


def _require_picked_kinds_stops(*, session: Session, item: WorkItem, session_id: str) -> None:
    """Hold the sign-off that just picked ``item``'s kind for the stops that this kind's Plan has. A Plan that starts
    with no kind pins none of them, since the kind isn't known until this pick. Settings says that such a stop needs
    the person's approval, also in Auto, so the running Plan takes the kind's steps and owes the first one."""
    from cowork.coding.skill_layers import SkillUnavailable
    from cowork.factory.launches import TeamSourcesUnreadable, kind_stage_steps

    assert item.work_kind is not None and item.flow_step is not None
    try:
        steps = kind_stage_steps(session=session, project_id=item.project_id, work_kind=item.work_kind,
                                 flow_agent=item.flow_step)
    except (SkillUnavailable, TeamSourcesUnreadable, StepsError):
        raise HandoffError("invalid_argument", hint=(
            f"Cowork can't read the steps of the kind {item.work_kind}, so it can't tell what the person must approve. "
            "Tell the person to check that kind in Settings, Factory, Kinds of work, then sign off again."
        )) from None
    missed = skill_stops.owed(db=session, item=item, session_id=session_id, steps=steps, before="sign_off")
    if missed is None:
        return
    skill_stops.pin(db=session, session_id=session_id, steps=steps)
    raise _PickedKindStop("gate_open", hint=(
        f"The kind {item.work_kind} adds the stop {missed.id} ({json.dumps(missed.label, ensure_ascii=False)}) to your "
        f"stage. Report {missed.id} with a summary and wait for the person, then sign off again."
    ))


def _take_repositories(*, session: Session, item: WorkItem, args: StepDoneInput) -> WorkItem:
    """Add the repositories Start work's plan names, sent with its sign-off, to the work item's, after its own, and
    return the work item as the rest of the call reads it. Names the work item already has change nothing. The list
    is fixed once the work item's branch exists, as for the person's own change (``work_items.RepositoriesFixed``).
    A repository no work item can take, such as one with no default branch, is refused with the reason, and so is any
    name in a Project that is gone."""
    if args.repositories is None:
        return item
    if args.agent_step != "sign_off" or args.summary is None or item.flow_step != "start_work":
        raise HandoffError("invalid_argument", hint=(
            "Send repositories only with the Plan agent's sign-off. To work in another repository later, ask for it"
            " with repository_add."
        ))
    try:
        named = resources_by_name(session=session, project_id=item.project_id, names=args.repositories)
    except UnknownRepositoryName as unknown:
        raise HandoffError("invalid_argument", hint=str(unknown)) from None
    except WorkItemProjectNotFound:
        raise HandoffError("invalid_argument", hint=(
            "The work item's project is gone, so it has no repository to name. Sign off without repositories."
        )) from None
    held = {repository.resource_id for repository in item.repositories}
    added = [resource for resource in named if resource.id not in held]
    if not added:
        return item
    selection = [
        RepositorySelection(resource_id=repository.resource_id, base_branch=repository.base_branch)
        for repository in item.repositories
    ] + [RepositorySelection(resource_id=resource.id) for resource in added]
    try:
        return patch_work_item_in_transaction(
            session=session, owner_user_id=item.owner_user_id, work_item_id=item.id,
            patch=WorkItemPatch(repositories=selection),
        )
    except RepositoriesFixed:
        raise HandoffError("invalid_argument", hint=(
            "The work item's repositories are fixed now. Sign off without repositories, and ask for another"
            " repository with repository_add when an agent needs it."
        )) from None
    except WorkItemRepositoryError as error:
        raise _unusable_repository(str(error)) from None


def _unusable_repository(*problems: str) -> HandoffError:
    """The refusal of a sign-off that waits for the person to fix a repository no work item can take."""
    return HandoffError("invalid_argument", hint=(
        f"{'. '.join(problems)}. Tell the person to fix it in Project settings, then sign off again."
    ))


def _require_repository(*, session: Session, item: WorkItem) -> None:
    """Refuse a sign-off, which is Start work's, while the work item has no repository, the next agent makes its
    branch and the Project has several repositories, so that agent's Start doesn't stop for one
    (``work_item_repositories.repositories_to_pick_from``). The hint lists the ones a sign-off can name, as owner/name
    since two can share a name, or, when no work item can take any of them, what the person must fix. In a Project
    that is gone there is nothing to name, so the sign-off goes through."""
    if item.repositories:
        return
    following = following_agent(work_kind=item.work_kind, flow_agent=item.flow_step)
    if following is None or not makes_branch(flow_agent=following, work_kind=item.work_kind):
        return
    try:
        choices = repository_choices(session=session, project_id=item.project_id)
    except WorkItemProjectNotFound:
        return
    if choices.usable:
        raise HandoffError("invalid_argument", hint=(
            f"This work item has no repository yet, and {FLOW_AGENT_LABELS[following]} needs one for its branch. Send"
            f" repositories with your sign-off, one or more of: {', '.join(entry.repo for entry in choices.usable)}."
        ))
    if choices.problems:
        raise _unusable_repository(*choices.problems)


def _refuse_owed_stop(
    *, session: Session, item: WorkItem, session_id: str, steps: list[StageStep], before: str | None,
) -> None:
    """Refuse the agent's progress past a stop that its skill declares and no person has answered, with a hint that
    names the stop. ``before`` is the step the agent reports, and None for a hand-off or its final findings."""
    if not any(step.label is not None and step.kind == "stop" for step in steps):
        return
    waiting = skill_stops.waiting(db=session, item=item, session_id=session_id)
    if waiting is not None and waiting.skill_step_id != before:
        raise HandoffError("gate_open", hint=f"Wait for the person to answer {waiting.skill_step_id}.")
    missed = skill_stops.owed(db=session, item=item, session_id=session_id, steps=steps, before=before)
    if missed:
        raise HandoffError("gate_open", hint=f"Report {missed.id} with a summary and wait for the person.")


def _submit(
    *, session: Session, item: WorkItem, session_id: str, launch_name: str, scope: SessionScope, args: StepDoneInput,
) -> tuple[dict, Literal["event", "refresh"] | None]:
    """Take the agent's report. Only a hand-off tells the coordinator (``_notify_handoff``): the report that opens a
    new Next, Final or Sign-off ask, or that fills the one the user opened from the window. ``launch_name`` is the
    name of the agent's current launch."""
    existing = outstanding_handoff(session=session, item=item, subject_session_id=session_id)
    if args.agent_step is not None and item.flow_step not in flow_agents(item.work_kind):
        raise HandoffError("invalid_argument")
    steps = skill_stops.stage_steps(db=session, item=item, session_id=session_id)
    reported = next((step for step in steps if step.id == args.agent_step), None)
    if args.agent_step is not None and reported is None:
        hint = _step_hint(steps=steps, step=args.agent_step)
        if item.flow_step in CUSTOMIZABLE_STAGES:
            available = "Available steps: " + ", ".join(step.id for step in steps) + "."
            hint = f"{hint} {available}" if hint else available
        raise HandoffError("invalid_argument", hint=hint)
    _refuse_owed_stop(session=session, item=item, session_id=session_id, steps=steps, before=args.agent_step)
    if reported is not None and reported.label is not None and reported.kind == "stop":
        if not args.summary or args.model_fields_set != {"agent_step", "summary"}:
            raise HandoffError("invalid_argument", hint="Report a skill stop with its step id and summary only.")
        if existing is not None:
            raise HandoffError("gate_open")
        return skill_stops.submit(db=session, item=item, session_id=session_id, harness=scope.harness,
                                  step=reported, summary=args.summary)
    suggested = args.suggested
    if suggested is not None and "next" not in args.model_fields_set and args.agent_step != "sign_off":
        raise HandoffError("invalid_argument", hint=(
            "Send recommended_harness, recommended_model, recommended_effort and recommended_ultracode only with "
            "your sign-off or your hand-off: they suggest the next agent's picks."
        ))
    _check_open_high_findings(item=item, args=args)
    had_kind = item.work_kind is not None
    item = _take_kind_pick(session=session, item=item, args=args)
    if not had_kind and item.work_kind is not None:
        _require_picked_kinds_stops(session=session, item=item, session_id=session_id)
    item = _take_repositories(session=session, item=item, args=args)
    if args.next and args.agent_step is None and args.next == following_agent(work_kind=item.work_kind, flow_agent=item.flow_step):
        _require_start_draft(session=session, item=item, subject_session_id=session_id)
    sign_off_digest = None
    if args.agent_step == "sign_off" and args.summary and "next" not in args.model_fields_set:
        sign_off_digest = sha256(args.summary.encode()).hexdigest()
        if not (existing and existing.kind == "sign_off" and existing.source == "window" and not existing.summary):
            # A deliberately reopened window can receive a new report. Otherwise a
            # delayed retry still refers to the exact report the user already answered.
            saved_digest = col(AskRow.handoff)["report_digest"].as_string()
            previous = session.exec(_subject_asks(item=item, subject_session_id=session_id).where(
                AskRow.kind == "sign_off", AskRow.state == "answered",
                (saved_digest == sign_off_digest) | (saved_digest.is_(None) & (AskRow.summary == args.summary)),
            ).limit(1)).first()
            if previous:
                return {"gate_ask_id": previous.ask_id}, None
        _require_repository(session=session, item=item)
        if (existing and existing.handoff["kind"] == "next" and not existing.handoff.get("redo_of")
                and (existing.state == "open" or (item.flow_step == "start_work" and existing.launch_session_id is None
                                                   and not approved_start_draft(session=session, item=item, subject_session_id=session_id)))):
            # A new report needs its own go. Retire the old proposal before it can start a successor.
            finish_in_transaction(session=session, row=existing, state="withdrawn", reason="Report revised", source="sidecar")
            existing = None
    if existing is not None and (existing.handoff.get("redo_of") or existing.go_recorded_at is not None):
        raise HandoffError("gate_open")
    if args.model_fields_set == {"agent_step"} and args.agent_step is not None:
        if item.agent_step == args.agent_step:
            return {"agent_step": args.agent_step}, None
        report_agent_step(session=session, item=item, agent_step=args.agent_step)
        return {"agent_step": args.agent_step}, "event"
    if args.summary is None:
        raise HandoffError("invalid_argument")
    if args.parts and (item.flow_step != "build" or args.agent_step not in (None, "plan")
                       or args.next not in (None, "build", "review")):
        raise HandoffError("invalid_argument")
    codex_plan = _codex_writer_plan(item=item, scope=scope, args=args)
    if item.flow_step == "build" or codex_plan:
        plan = _plan_submission(
            session=session, item=item, session_id=session_id, scope=scope, args=args,
            gate_open=existing is not None and existing.kind != "plan_review", unsplit=codex_plan,
        )
        if plan.ask_id:
            changed = plan.opened
            if codex_plan and item.agent_step != args.agent_step and plan.is_open:
                # A Codex writer's plan that waits for its go moves the step strip to its plan step, as the step
                # alone would. A repeat of an approved plan, and a Claude Code split plan, leave the strip.
                report_agent_step(session=session, item=item, agent_step=args.agent_step)
                changed = True
            return {"gate_ask_id": plan.ask_id}, "event" if changed else None
    if "next" in args.model_fields_set:
        if args.agent_step is not None:
            if args.agent_step == "sign_off" and item.flow_step in _SIGN_OFF_AGENTS:
                opening = 'Open Sign-off with step_done(agent_step="sign_off", summary=...), omitting next.'
                if item.work_kind is None:
                    # The sign-off carries Start work's pick, and the kind names the agent Cowork offers next.
                    raise HandoffError("invalid_argument", hint=f"{opening} {KIND_REQUIRED_HINT}")
                successor = sign_off_successor(item=item, flow_agent=item.flow_step, harness=scope.harness)
                if successor is not None:
                    raise HandoffError("invalid_argument", hint=(
                        f"{opening} End your turn. On Sign off, Cowork offers Start {FLOW_AGENT_LABELS[successor]}."
                    ))
                first_call = f"{opening} After approval,"
            else:
                first_call = "Report the step with step_done(agent_step=...) alone. Then"
            raise HandoffError(
                "invalid_argument",
                hint=f"{first_call} hand off with step_done(summary=..., next=...), omitting agent_step.",
            )
        target = following_agent(work_kind=item.work_kind, flow_agent=item.flow_step)
        if args.next != target:
            raise HandoffError("invalid_argument")
        kind = "next" if target else "final"
    elif args.agent_step == "sign_off":
        _check_sign_off(item=item)
        target = None
        kind = "sign_off"
    else:
        raise HandoffError("invalid_argument")
    if existing:
        if existing.handoff["kind"] != kind:
            hint = None
            if existing.kind == "plan_review" and item.flow_step in PLAN_STEPS:
                # A Codex tab's /new or /resume leaves an agent that may never have seen the plan it holds.
                hint = ("Your Plan ask still waits for the person in Cowork's Inbox, so hand off after they approve it. "
                        "If this conversation never reported that plan, report it again with "
                        f'step_done(agent_step="{PLAN_STEPS[item.flow_step]}", summary=...), omitting next.')
            raise HandoffError("gate_open", hint=hint)
        if existing.source == "window" and not existing.summary and existing.state == "open":
            if kind == "sign_off":
                report_agent_step(session=session, item=item, agent_step="sign_off")
            update = prepare_opening(ask=ask_from_row(row=existing).model_copy(update={"summary": args.summary}))
            existing.summary = update.summary
            handoff = Handoff.model_validate(existing.handoff).model_copy(update={"report_written": _report_written(
                session=session, item=item, subject_session_id=session_id,
                draft=existing.summary if kind == "sign_off" else "",
            )})
            if sign_off_digest:
                handoff = handoff.model_copy(update={"report_digest": sign_off_digest})
            if kind == "sign_off":
                handoff = handoff.model_copy(update={"open_high_findings": args.open_high_findings})
                subject = last_launch_state_in_transaction(session=session, session_id=session_id)
                assert subject is not None
                kept = _sign_off_suggestion(session=session, item=item, launch=subject[0], suggested=suggested)
                if kept is not None:
                    # The sign-off the person opened from the window keeps the suggestion its report arrives with.
                    handoff = handoff.model_copy(update={"suggested": kept})
                # The report can bring Plan's kind and the agent's suggestion, so what the sign-off leads to is read
                # again from them and the work item as it stands, as ``_open`` reads it.
                handoff = handoff.model_copy(update={"then": sign_off_then(
                    session=session, item=item, flow_agent=item.flow_step, launch=subject[0],
                    suggested=handoff.suggested,
                )})
            existing.handoff = handoff.model_dump(mode="json")
            if kind == "next" and handoff.redo_of is None:
                record_document_handoff(session=session, item=item, stage=handoff.flow_agent, session_id=session_id,
                                        summary=existing.summary)
            _notify_handoff(session=session, item=item, launch_name=launch_name, kind=kind, next_agent=target)
            if kind == "final":
                finish_final_handoff(session=session, item=item, row=existing)
                return {"gate_ask_id": existing.ask_id}, "event"
            return {"gate_ask_id": existing.ask_id}, "refresh"
        if kind == "sign_off" and item.flow_step == "start_work" and existing.summary != args.summary:
            raise HandoffError("gate_open", hint="The person is still deciding on the earlier draft shown for sign-off.")
        return {"gate_ask_id": existing.ask_id}, None
    if kind == "next":
        approved = (latest_sign_off(session=session, item=item, subject_session_id=session_id)
                    or carried_start_draft(session=session, item=item, subject_session_id=session_id))
        if counts_as_sign_off(session=session, item=item, signed=approved):
            # A delayed completion after Not now returns the proposal that the user's sign-off, or the ticket
            # created from it, already opened.
            successor = session.exec(_subject_asks(item=item, subject_session_id=session_id).where(
                AskRow.opened_seq > approved.opened_seq, col(AskRow.handoff)["kind"].as_string() == "next",
            ).limit(1)).first()
            if successor:
                return {"gate_ask_id": successor.ask_id}, None
            # A late agent report can join the person's Review above. It cannot create a sidecar offer that
            # Auto could start before the person chooses between Review and another attempt.
            if _draft_holding_handoff(session=session, item=item, stage=StageSignOff(session_id, approved)):
                raise HandoffError("gate_open", hint="Wait for the person to decide how to continue with the draft PR.")
    if kind == "final":
        _check_final_note(session=session, item=item, session_id=session_id)
        noted = session.exec(_subject_asks(item=item, subject_session_id=session_id).limit(1)).first()
        if noted is not None and noted.handoff["kind"] == "final" and noted.summary == args.summary:
            # A retry of the same closing note returns the note already on record.
            return {"gate_ask_id": noted.ask_id}, None
    if kind == "sign_off":
        report_agent_step(session=session, item=item, agent_step="sign_off")
    opened = _open(session=session, item=item, subject_session_id=session_id, kind=kind, next_agent=target,
                   summary=args.summary, report_digest=sign_off_digest, suggested=suggested,
                   open_high_findings=args.open_high_findings)
    _notify_handoff(session=session, item=item, launch_name=launch_name, kind=kind, next_agent=target)
    if kind == "final":
        row = session.get(AskRow, opened.ask_id)
        assert row is not None
        finish_final_handoff(session=session, item=item, row=row)
    return {"gate_ask_id": opened.ask_id}, "event"


def _record_findings(
    *, session: Session, session_id: str, findings: FindingCounts | None, new_handoff: bool,
) -> dict | None:
    record = session.get(FactorySessionRecordRow, session_id)
    if record is None:
        raise HandoffError("unknown_session")
    # A retry returns the first saved report, and can fill an older receipt whose counts were missing.
    if findings is not None and (new_handoff or record.findings is None):
        record.findings = findings.model_dump()
        record.record_version += 1
        sync_session_findings(session=session, record=record)
    return record.findings


#: The name before a value that redaction replaced, read in the text before the redaction marker on its line: the
#: last name there, such as ``password``, ``API_KEY`` or ``X-Cowork-Hook-Token``, with the separator, the quotes and
#: any auth scheme that may stand between it and the marker.
_NAME_BEFORE_VALUE = re.compile(r"([\w.-]+)[\"'\s>]*[:=]?[\"'\s]*(?:(?:bearer|basic|token)\s+)?\Z", re.IGNORECASE)
#: How much of a line's end ``_NAME_BEFORE_VALUE`` reads, so a long line costs no more than a short one.
_NAME_WINDOW_CHARS = 256


def _name_before_value(text: str) -> str | None:
    match = _NAME_BEFORE_VALUE.search(text[-_NAME_WINDOW_CHARS:])
    return match.group(1) if match else None


def _first_redacted_line(*, draft: str) -> tuple[int, str | None] | None:
    """The first line of ``draft`` that redaction changes, counted from 1 as the window counts lines
    (``page_lines``), and the name before the first value redaction replaced there, or None when redaction changes
    no line. A value on the line after its name takes the name from the line before. Both sides are read within the
    redactor's input limit, so its own cut changes no line."""
    text = draft[:MAX_REDACTION_INPUT_CHARS]
    shown = page_lines(redact_text(text))
    for number, line in enumerate(page_lines(text), start=1):
        redacted = shown[number - 1] if number <= len(shown) else ""
        if redacted == line:
            continue
        marker = redacted.find(REDACTED)
        while marker >= 0 and line.startswith(REDACTED, marker):
            marker = redacted.find(REDACTED, marker + len(REDACTED))
        name = _name_before_value(redacted[:marker]) if marker >= 0 else None
        if name is None and marker >= 0 and number > 1:
            name = _name_before_value(shown[number - 2])
        return number, name
    return None


def draft_refusal_hint(*, draft: str) -> str:
    """What ``draft_not_shown_in_full`` tells Start work about ``draft``: the draft's bound and the rule on
    credential-shaped text, the draft's length when it passes the bound, and the first line that redaction changes,
    by its number and the name before the value. The hint never holds a value, which the person's card would hide."""
    hint = (f"Keep the draft within {START_DRAFT_MAX_CHARS:,} characters and leave credential-shaped name: value or "
            "name=value text out of it.")
    if len(draft) > START_DRAFT_MAX_CHARS:
        hint += f" This draft holds {len(draft):,} characters."
    changed = _first_redacted_line(draft=draft)
    if changed is not None:
        number, name = changed
        after = f" after `{name}`" if name else ""
        hint += (f" Line {number} holds credential-shaped text{after}, which the sign-off would hide. Rephrase that "
                 "line so no value follows a name.")
    return hint


def step_done(*, session_id: str, scope: SessionScope, args: StepDoneInput) -> dict:
    if scope.work_item_id is None:
        raise HandoffError("wrong_agent")
    picked_kind_stop: _PickedKindStop | None = None
    result: dict = {}
    notification: Literal["event", "refresh"] | None = None
    with write_transaction(db_uri=scope.db_uri) as db:
        try:
            item = get_work_item_in_transaction(session=db, owner_user_id=scope.user_id, work_item_id=scope.work_item_id)
        except WorkItemNotFound:
            raise HandoffError("wrong_agent") from None
        if item.project_id != scope.project_id:
            raise HandoffError("wrong_agent")
        if item.state != "in_progress":
            raise HandoffError("not_open")
        launch = active_launch_in_transaction(session=db, session_id=session_id)
        if (not launch or launch.seq != scope.launch_seq or item.flow_step != scope.flow_agent
                or session_id != current_flow_session(session=db, item=item)):
            raise HandoffError("wrong_agent")
        reviewer = scope.flow_agent in {"review", "pr_review"}
        if scope.harness == "anton" and reviewer and args.agent_step is None:
            if args.model_fields_set != {"findings"} or args.findings is None:
                raise HandoffError("invalid_argument", hint=(
                    "Send findings alone with raised, confirmed and refuted counts. The person ends the agent in chat."
                ))
            # The final findings end the review as a hand-off does, so they wait for every stop too.
            _refuse_owed_stop(session=db, item=item, session_id=session_id, before=None,
                              steps=skill_stops.stage_steps(db=db, item=item, session_id=session_id))
            saved = _record_findings(session=db, session_id=session_id, findings=args.findings, new_handoff=False)
            return {"findings": saved}
        try:
            result, notification = _submit(session=db, item=item, session_id=session_id, launch_name=launch.data["name"],
                                           scope=scope, args=args)
        except _PickedKindStop as stop:
            picked_kind_stop = stop  # Raised after the commit, which saves the pick and the steps.
        if args.agent_step is None and reviewer:
            if notification and args.findings is None:
                raise HandoffError("invalid_argument", hint="Include findings with raised, confirmed and refuted counts, even when zero.")
            _record_findings(session=db, session_id=session_id, findings=args.findings, new_handoff=bool(notification))
        if notification and item.flow_step == "start_work" and args.agent_step == "sign_off" and args.summary:
            # The person signs off the draft the ask shows, and their Sign off saves that text as the work item's
            # User story (``handoff_answers``), so a draft the ask cut or redacted opens no sign-off.
            ask = db.get(AskRow, result["gate_ask_id"])
            if ask.summary != args.summary:
                raise HandoffError("draft_not_shown_in_full", hint=draft_refusal_hint(draft=args.summary))
    if picked_kind_stop is not None:
        notifier_for(db_uri=scope.db_uri).publish()
        raise picked_kind_stop
    # A late agent summary enriches the window's existing opening without a second ask.opened event.
    if notification == "refresh":
        notifier_for(db_uri=scope.db_uri).publish_state_change()
    elif notification == "event":
        notifier_for(db_uri=scope.db_uri).publish()
    return result


def read_gate_decisions(*, db_uri: str, item: WorkItem, session_id: str) -> dict:
    """The answer to the session's newest sign-off and to its newest plan, as ``work_item_get`` reads them to an
    agent, with Keep planning's note on a plan sent back. A Start work that runs again and goes on with the draft signed
    before it reads that sign-off, so it creates the ticket instead of writing a second draft
    (``carried_start_draft``). ``skill_stop`` is the newest stop of the session's attempt, so an agent
    that continues another also reads the person's answer to that agent's stop. One that closed with no answer reads
    withdrawn, and needs a new report."""
    with read_transaction(db_uri=db_uri) as db:
        asks = _subject_asks(item=item, subject_session_id=session_id)
        result = {}
        stop = db.exec(skill_stops.rows(db=db, item=item, session_id=session_id).limit(1)).first()
        if stop is not None:
            result["skill_stop"] = {"gate_ask_id": stop.ask_id, "opened_seq": stop.opened_seq, "step": stop.skill_step_id,
                                    "state": stop.state, "decision": stop.decision}
        for kind in ("sign_off", "plan_review"):
            row = db.exec(asks.where(AskRow.kind == kind).limit(1)).first()
            if row is None and kind == "sign_off":
                row = carried_start_draft(session=db, item=item, subject_session_id=session_id)
            if row is not None:
                result[kind] = {"gate_ask_id": row.ask_id, "opened_seq": row.opened_seq,
                                "state": row.state, "decision": row.decision}
                if kind == "plan_review" and row.decision == "send_back":
                    # Keep planning on a Codex tab's plan: the agent revises its plan to the person's note.
                    result[kind]["note"] = Handoff.model_validate(row.handoff).note
        return result


class SentBackDraft(BaseModel):
    """The Start work draft that the person sent back, or that they never answered before its agent ended, as
    ``work_item_get`` answers it to a Start work agent."""

    #: The draft as its sign-off showed it to the person, whole.
    draft: str
    #: What the person typed with Send back, and None for a draft they never answered.
    note: str | None


def read_sent_back_draft(*, db_uri: str, item: WorkItem) -> SentBackDraft | None:
    """The Start work draft on ``item`` that the next Start work agent revises: the draft the person sent back last,
    with their note, or the draft they never answered before its agent ended, with no note. Neither draft is in any
    page, so this is where that agent reads it.

    It is the summary of the work item's newest Start work sign-off with a draft in it that the person answered, or
    that closed unanswered. End agent closes a waiting draft that way (``agent_ended``), and so does marking the work
    item Done (``work_item_lifecycle``). Drop leaves the draft open, so Reopen finds it still waiting for the
    person's answer, and an end the person did not choose leaves it open too (``ask_broker.pending_start_draft``). A
    later draft of either kind replaces an earlier one. A sign-off with no draft in it, as one the person opened by
    hand, replaces nothing, whether it closed unanswered or the person sent it back. A draft the person signed off
    is the User story, so that answer carries nothing and ends the carrying of any draft before it."""
    with read_transaction(db_uri=db_uri) as db:
        newest = db.exec(select(AskRow).where(
            AskRow.user_id == item.owner_user_id, AskRow.project_id == item.project_id,
            AskRow.work_item_id == item.id, AskRow.kind == "sign_off",
            col(AskRow.handoff)["flow_agent"].as_string() == "start_work",
            col(AskRow.state).in_(("answered", "withdrawn")), AskRow.summary != "",
        ).order_by(col(AskRow.opened_seq).desc()).limit(1)).first()
        if newest is None:
            return None
        if newest.state == "withdrawn":
            return SentBackDraft(draft=newest.summary, note=None)
        if newest.decision != "send_back":
            return None
        return SentBackDraft(draft=newest.summary, note=Handoff.model_validate(newest.handoff).note)


class SignedDraft(BaseModel):
    """The plan the person signed off last, in their own words since."""

    #: The draft as its sign-off showed it to the person, whole, or the User story as they edited it after that.
    draft: str


def signed_draft_in_transaction(*, session: Session, item: WorkItem) -> SignedDraft | None:
    """The draft of the work item's newest Start work sign-off that the person signed off, with Sign off or Stop here
    (``plan_signed_off``), in the caller's transaction, or None before any. Each such sign-off holds a draft, since
    both answers refuse one with none (``draft_required``), and the answer saved that draft as the User story
    (``handoff_answers``)."""
    signed = newest_plan_sign_off(session=session, item=item)
    return None if signed is None else SignedDraft(draft=signed.summary)


def read_signed_draft(*, db_uri: str, item: WorkItem, with_later_edits: bool) -> SignedDraft | None:
    """The Start work draft the person signed off last on ``item`` (``signed_draft_in_transaction``).

    ``with_later_edits`` is for a User story that reads as untrusted reference data after an outside edit. It answers
    the newest version of the page since the sign-off that is the person's own word, the signed version or a later
    one they wrote, so an agent reads their plan as they left it, unmarked. A plan signed off before the sign-off
    saved it as a version of its own is answered as its sign-off showed it."""
    with read_transaction(db_uri=db_uri) as db:
        signed = signed_draft_in_transaction(session=db, item=item)
        if signed is None or not with_later_edits or item.notes_page_id is None:
            return signed
        version = signed_story_version(session=db, work_item_id=item.id)
        if version is None:
            return signed
        return SignedDraft(draft=_user_text(session=db, page_id=item.notes_page_id, signed=version) or signed.draft)


def read_own_request(*, db_uri: str, item: WorkItem) -> str | None:
    """The newest version of the work item's User story that the person wrote, or None when they wrote none. Before a
    plan is signed off, that is their own request, which Plan reads beside a head an outside edit changed. The first
    version of a work item that the coordinator added holds the coordinator's words, so it is no request of theirs."""
    if item.notes_page_id is None:
        return None
    coordinators = item.origin is not None and item.origin.added_by == "coordinator"
    with read_transaction(db_uri=db_uri) as db:
        if coordinators and newest_user_version(session=db, page_id=item.notes_page_id) == 1:
            return None
        return _user_text(session=db, page_id=item.notes_page_id, signed=None)


def _user_text(*, session: Session, page_id: str, signed: int | None) -> str | None:
    from cowork.factory.library import page_version_markdown_in_transaction

    version = newest_user_version(session=session, page_id=page_id, signed=signed)
    if version is None:
        return None
    return page_version_markdown_in_transaction(session=session, page_id=page_id, version=version)


def open_ended_card(*, session: Session, item: WorkItem, subject_session_id: str) -> Ask:
    """Open the card of a subject that ended without a hand-off. It offers the subject's run again, and the agent
    after it where the work item is ready for that one: after Start work, only once its draft is signed off and waits
    for no Linear ticket."""
    assert item.flow_step is not None
    next_agent = (following_agent(work_kind=item.work_kind, flow_agent=item.flow_step)
                  if item.work_kind and item.flow_step in flow_agents(item.work_kind) else None)
    if item.flow_step == "start_work":
        signed = approved_start_draft(session=session, item=item, subject_session_id=subject_session_id)
        if signed is None or linear_ticket_pending(session=session, item=item, signed=signed):
            next_agent = None
    if next_agent and skill_stops.owed(db=session, item=item, session_id=subject_session_id, before=None,
                                      steps=skill_stops.stage_steps(db=session, item=item, session_id=subject_session_id)):
        next_agent = None
    return _open(session=session, item=item, subject_session_id=subject_session_id, kind="ended", next_agent=next_agent,
                 summary=f"{FLOW_AGENT_LABELS[item.flow_step]} ended without a hand-off.")


def _hands_off_in_chat(*, item: WorkItem, harness: Harness) -> bool:
    """Whether the agent's frame has it write its hand-off in the chat and ask the person to End it
    (``launch_frame.signs_off_in_chat``): an Anton agent that ends its work item's flow."""
    from cowork.factory.launch_frame import signs_off_in_chat

    return (harness == "anton" and item.flow_step in FLOW_ENDING_AGENTS
            and signs_off_in_chat(item=item, flow_agent=item.flow_step, harness=harness))


def close_chat_handoff(*, session: Session, item: WorkItem, subject_session_id: str) -> None:
    """Record the person's End of an agent that hands off in its chat (``_hands_off_in_chat``) as its closing note, in
    the caller's write. The agent wrote its hand-off in the chat and asked the person to End it, so the End is the
    hand-off: the note points at the chat, closes as ``finish_final_handoff`` closes one, and the step moves to the
    agent's last step. Cowork never sees a Sign off asked with Anton's own ``ask_user``, so the End stands for it.
    Any ask the agent left open closes as the agent's end closes it."""
    assert item.flow_step is not None
    for gate in session.exec(_subject_asks(item=item, subject_session_id=subject_session_id).where(
        AskRow.state == "open",
    )).all():
        finish_in_transaction(session=session, row=gate, state="withdrawn", reason="Agent ended", source="sidecar")
    opened = _open(session=session, item=item, subject_session_id=subject_session_id, kind="final", next_agent=None,
                   summary=f"{FLOW_AGENT_LABELS[item.flow_step]} handed off in its chat.")
    row = session.get(AskRow, opened.ask_id)
    assert row is not None
    record_document_handoff(session=session, item=item, stage=item.flow_step, session_id=subject_session_id,
                            summary=row.summary)
    finish_in_transaction(session=session, row=row, state="withdrawn", reason=FINAL_HANDOFF_WITHDRAWAL, source="sidecar")
    last = skill_stops.stage_steps(db=session, item=item, session_id=subject_session_id)[-1].id
    if item.agent_step != last:
        report_agent_step(session=session, item=item, agent_step=last)


def end_leaves_answer(*, session: Session, item: WorkItem, session_id: str, flow_agent: FlowAgent, harness: Harness) -> bool:
    """Whether the person's End of the agent ``session_id`` would leave its General work item's answer as its closing
    note, so that the End closes the question (``work_item_lifecycle.close_answered``): the agent is the open work
    item's Answer, and it has written its closing note or hands off in its chat, where the End is the note
    (``close_chat_handoff``)."""
    if flow_agent != "answer" or item.state != "in_progress":
        return False
    return wrote_closing_note(session=session, session_id=session_id) or _hands_off_in_chat(item=item, harness=harness)


def agent_ended(*, session: Session, event: SessionEnded, row: FactoryEventRow) -> None:
    if (not event.work_item_id or not event.session_id or event.data.reason in {"clear", "resume", "fork", "branch"}
            or event.source == "launcher" and event.data.reason in get_args(LaunchFailedReason)):
        return
    if not session.exec(select(FactoryEventRow.seq).where(
        FactoryEventRow.seq == row.seq, session_boundary(FactoryEventRow),
    )).first():
        return
    try:
        item = get_work_item_in_transaction(session=session, owner_user_id=event.user_id, work_item_id=event.work_item_id)
    except WorkItemNotFound:
        return
    if item.project_id != event.project_id or current_flow_session(session=session, item=item) != event.session_id:
        return
    subject = last_launch_state_in_transaction(session=session, session_id=event.session_id)
    if not subject or subject[0].harness != event.harness or subject[0].data["flow_agent"] != item.flow_step:
        return
    users_end = event.source == "launcher" and event.data.reason == END_AGENT_REASON
    launch, tab = subject[0], session.get(FactoryHostedTab, event.session_id)
    if not users_end and started_no_agent(session=session, launch=launch, tab=tab):
        # The user's Start again or Resume still starts this agent after a trust step or a refused relaunch.
        # An ended card's Run again would start a second one beside it. End agent rules that recovery out.
        return
    owed = skill_stops.owed(db=session, item=item, session_id=event.session_id,
                          steps=skill_stops.stage_steps(db=session, item=item, session_id=event.session_id), before=None)
    if users_end and not owed and _hands_off_in_chat(item=item, harness=event.harness):
        close_chat_handoff(session=session, item=item, subject_session_id=event.session_id)
        return
    asks = _subject_asks(item=item, subject_session_id=event.session_id)
    saw_sign_off = False
    for gate in session.exec(asks).all():
        if not users_end and pending_start_draft(row=gate):
            return
        if gate.kind == "sign_off":
            saw_sign_off = True
        if gate.kind == "next_agent" and not saw_sign_off and (gate.state != "withdrawn" or gate.handoff["kind"] == "final"):
            # A later revised report supersedes a prior proposal, even one the user declined. A closing note
            # closes as it opens (``finish_final_handoff``) and is still the agent's hand-off.
            # An empty window proposal was never submitted by the agent. A declined
            # manual opening must not conceal the agent's subsequent exit.
            if gate.source != "window" or gate.summary or gate.decision == "start" or gate.handoff.get("redo_of"):
                return
        if gate.state == "open":
            finish_in_transaction(session=session, row=gate, state="withdrawn", reason="Agent ended", source="sidecar")
    signed = latest_sign_off(session=session, item=item, subject_session_id=event.session_id)
    if signed is not None and stop_in_force(session=session, item=item, signed=signed):
        # The person's Stop here offers the work item's close at once and refuses the next agent's Start while it
        # holds, so an ended card would offer nothing the close doesn't. Once the work item reopens, the page offers
        # the next agent's Start and the close, as after a Sign off whose next agent hasn't started.
        return
    open_ended_card(session=session, item=item, subject_session_id=event.session_id)
