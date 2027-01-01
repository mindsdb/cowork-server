"""The current opening and agent selection for a work item's first Start."""

from collections.abc import Sequence
from pathlib import Path
from typing import Literal, NamedTuple, get_args

from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator
from sqlmodel import Session, col, select

from cowork.coding.contracts import PermissionMode, ReasoningEffort
from cowork.factory.ask_broker import reopen_launch_ask
from cowork.factory.ask_records import OwnEffort, Proposal, StartOwnPicks, harness_offers, proposal_of
from cowork.factory.contract import (
    ClaudeStartEffort, CodexEffort, FirstAgent, LaunchMode, ModelId, StartHarness, lacks_auto_mode, start_launch_mode,
    supports_launch_mode,
)
from cowork.factory.coordinator_notes import with_coordinator_notes
from cowork.factory.go_records import CODEX_HARNESSES, GoPick, codex_asks_first
from cowork.factory.kind_of_work import resolve_start_prefill
from cowork.factory.library import note_image_files
from cowork.factory.kind_pick_contract import StartPrefill
from cowork.factory.model_menu import model_levels, model_menu_in_transaction
from cowork.factory.models import AskRow, FactoryEventRow
from cowork.factory.starter_skills import approval_instruction, review_facts_instruction, skills_instruction
from cowork.factory.work_item_contracts import (
    FLOW_AGENT_LABELS, PR_FIX, FlowAgent, WorkItem, WorkItemMode, WorkKind, short_work_item_id,
)

FIRST_AGENT_LABELS: dict[FirstAgent, str] = {agent: FLOW_AGENT_LABELS[agent] for agent in get_args(FirstAgent)}


class FactoryStartPick(BaseModel):
    """The picks a window's Start sends. Mirrored in cowork's src/shared/factory-contract.ts."""

    model_config = ConfigDict(extra="forbid")

    model: ModelId | None
    effort: ReasoningEffort | None
    ultracode: StrictBool
    harness: StartHarness = "claude_code"
    # Keep the original request digest for personal-login Claude and both Codex paths.
    launch_mode: LaunchMode | None = Field(default=None, exclude_if=lambda value: value != "mindshub")
    # Both permission fields are left out at their defaults, so a click from an
    # older window still hashes to its stored digest and reads back unchanged.
    #: "Ask in the Inbox for this agent", which an older window's Codex cards offer. No go of Claude Code or Codex
    #: reads it: a Claude Code go takes Ask in the Inbox from its work item's Mode (``claude_permission``), and every
    #: Codex go sets it (``go_records.codex_asks_first``).
    ask_first: StrictBool = Field(default=False, exclude_if=lambda value: not value)
    #: Codex engine only: the Code Project's mode as the next-agent ask carried it (its ``permission``'s
    #: ``engine_mode``), which the go compares with the Project's own. None from the Start box, which reads none.
    engine_permission_mode: PermissionMode | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def validate_harness_pick(self) -> "FactoryStartPick":
        if self.launch_mode is None:
            self.launch_mode = start_launch_mode(harness=self.harness)
        if not supports_launch_mode(harness=self.harness, mode=self.launch_mode):
            raise ValueError("Only Claude Code takes a launch mode")
        if self.harness == "claude_code" and self.effort is not None and self.effort not in get_args(ClaudeStartEffort):
            raise ValueError("Unsupported Claude effort")
        if self.harness == "codex_tab" and self.effort is not None and self.effort not in get_args(CodexEffort):
            raise ValueError("Unsupported Codex effort")
        if self.harness != "claude_code" and self.ultracode:
            raise ValueError("Ultracode is a Claude setting")
        if self.harness != "codex_engine" and self.engine_permission_mode is not None:
            raise ValueError("The engine permission mode is a Codex engine setting")
        return self

    def go_pick(self, *, flow_agent: FlowAgent, mode: WorkItemMode | None) -> GoPick:
        """The go this click records for ``flow_agent``, in the work item's ``mode`` as it stands, or None for an
        agent that runs on no work item, the project's coordinator. Only the Start box's first Start sets the mode,
        from its Mode pill, and it sets it before the go; any later start leaves it as it is, so each agent takes
        the mode the work item holds at its go.

        A Claude Code agent takes its permission mode from its work item's mode, whatever the window sent as
        ``ask_first`` (``claude_permission``). The coordinator holds no work item, so its go records Manual here and
        takes its project's Mode at the launch (``launches.coordinator_go_pick``). Every Codex agent starts with Ask
        in the Inbox in either mode, whatever the window sent (``go_records.codex_asks_first``): desktop main starts a
        Codex tab with its Codex recommendation, and the go records the Code Project's mode as the engine's ask showed
        it."""
        if self.harness == "claude_code":
            claude = claude_permission(mode=mode or "manual", model=self.model)
            permission_mode, ask_first = claude.permission_mode, claude.ask_first
        else:
            permission_mode, ask_first = None, self.ask_first
        return codex_asks_first(pick=GoPick(
            flow_agent=flow_agent, harness=self.harness, launch_mode=self.launch_mode, model=self.model,
            effort=self.effort, ultracode=self.ultracode, mode=mode or "manual",
            permission_mode=permission_mode, ask_first=ask_first, engine_permission_mode=self.engine_permission_mode,
        ))


class ClaudePermission(NamedTuple):
    """A Claude Code agent's permission at its launch, from its work item's mode (``claude_permission``)."""

    #: The ``--permission-mode`` the agent starts with.
    permission_mode: Literal["default", "auto"]
    #: Whether the go records Ask in the Inbox, which desktop main and the plan's approval read.
    ask_first: bool


def claude_permission(*, mode: WorkItemMode, model: str | None) -> ClaudePermission:
    """The ``--permission-mode`` a Claude Code agent of a work item in ``mode`` on ``model`` starts with, and whether
    its go asks in the Inbox. Manual starts it in ``default`` with Ask in the Inbox, so each action that needs a
    permission asks the user. Auto starts it in ``auto``, where Claude Code's classifier decides each action it
    can, and only what it won't decide asks. A model that can't run auto mode starts as Manual starts it, so its
    asks reach the Inbox rather than wait on a mode Claude Code won't turn on. Linear and GitHub writes,
    ``git push`` and ``gh``'s writes ask in both, through the ask rules and the read gate desktop main writes
    (``claudeAsks`` in cowork's ``src/main/factory/ask-rules.ts``)."""
    if mode == "manual" or lacks_auto_mode(model=model):
        return ClaudePermission(permission_mode="default", ask_first=True)
    return ClaudePermission(permission_mode="auto", ask_first=False)


class FactoryFirstStart(BaseModel):
    work_item_id: str
    ask_id: str
    opened_seq: int
    original_opening: bool
    #: None for a work item started with no kind of work, whose Start work picks one at its sign-off.
    work_kind: WorkKind | None
    flow_agent: FirstAgent
    state: Literal["open", "approved", "used"]
    pick: FactoryStartPick
    opening: StartPrefill | None = Field(default=None, exclude_if=lambda value: value is None)
    session_id: str | None
    launch_failure_reason: str | None = Field(default=None, exclude_if=lambda value: value is None)


class FactoryLaunchOpening(FactoryFirstStart):
    """The exact opening whose recorded approval the launcher may consume."""

    flow_agent: FlowAgent
    start_line: str


def first_start_row(*, session: Session, owner: str, work_item_id: str) -> AskRow | None:
    return session.exec(select(AskRow).where(
        AskRow.user_id == owner, AskRow.work_item_id == work_item_id, col(AskRow.start_request_digest).is_not(None),
    )).one_or_none()


def first_start_waits(*, row: AskRow) -> bool:
    """Whether the first agent's ask ``row`` still has a start to give: it is open, or the user clicked its Start and
    no launch has used that go, which the work item's page then offers again."""
    return row.state == "open" or (row.state == "answered" and row.go_recorded_at is not None and row.go_used_at is None)


def is_original_opening(*, session: Session, row: AskRow) -> bool:
    # Recording a go clears the row's failure reason. Its opening event keeps
    # that reason even if a second click accepts all the same settings.
    opening = session.get(FactoryEventRow, row.opened_seq)
    if opening is None or opening.kind != "ask.opened" or opening.data.get("ask_id") != row.ask_id:
        return False
    if "launch_failure_reason" in opening.data:
        return opening.data["launch_failure_reason"] is None
    # An older bounded preview could omit the reason after a large proposal.
    first_seq = session.exec(select(FactoryEventRow.seq).where(
        FactoryEventRow.user_id == row.user_id, FactoryEventRow.work_item_id == row.work_item_id,
        FactoryEventRow.kind == "ask.opened", col(FactoryEventRow.data)["ask_id"].as_string() == row.ask_id,
    ).order_by(col(FactoryEventRow.seq)).limit(1)).first()
    return first_seq == row.opened_seq


def first_agent(kind: WorkKind | None) -> FirstAgent:
    if kind == "pr_review":
        return "pr_review"
    return "review" if kind == PR_FIX else "start_work"


#: What a start line adds for Start work on a work item with no kind of work. ``handoffs.StepDoneInput.work_kind``
#: takes the pick, and the start-work skill says how to choose it.
PICK_KIND_INSTRUCTION = " Pick its kind of work and send it as work_kind with your sign-off."


def kind_words(kind: WorkKind | None) -> str:
    """The start line's ``(kind)`` after the work item's id, or nothing when the work item has no kind yet."""
    return f" ({kind.replace('_', ' ')})" if kind else ""


def update_page_instruction(page_id: str) -> str:
    """The start line's words that send an agent started to update Library page ``page_id`` to that page."""
    return (f"update Library page {page_id}: read it with library_read, and save a new version with "
            "library_write, its page_id and the base_version you read.")


def _quoted_path(path: Path) -> str:
    """``path`` in single quotes, as a shell reads it, so a quote in a folder's name can't end it early."""
    return "'" + str(path).replace("'", "'\\''") + "'"


def images_instruction(images: Sequence[Path]) -> str:
    """The start line's sentence that names the absolute path of each image the work item's User story links
    (``library.note_image_files``), which every harness's agent opens with its own file tools, or nothing for none."""
    if not images:
        return ""
    quoted = ", ".join(map(_quoted_path, images))
    if len(images) == 1:
        return f" Its User story links an image: {quoted}. Open it with your file tools."
    return f" Its User story links {len(images)} images: {quoted}. Open each with your file tools."


def _first_start_line(
    *, item: WorkItem, agent: FirstAgent, harness: StartHarness, update_page_id: str | None, images: Sequence[Path],
) -> str:
    # A Start that names a Library page has its agent update that page, not write a new one.
    if update_page_id:
        then = update_page_instruction(update_page_id)
    elif agent == "start_work":
        then = "prepare the ticket draft."
    else:
        then = "save your findings with library_write."
    skills = skills_instruction(item.work_kind, agent, harness=harness)
    read = f"Read it with work_item_get for {item.id}" + (f", {skills}" if skills else "")
    short_id = short_work_item_id(work_item_id=item.id)
    pick_kind = PICK_KIND_INSTRUCTION if item.work_kind is None else ""
    return (f"{FIRST_AGENT_LABELS[agent]} on work item {short_id}{kind_words(item.work_kind)}. {read}."
            f"{images_instruction(images)} Then {then}"
            f"{pick_kind}{review_facts_instruction(agent, harness=harness)}{approval_instruction(agent, harness=harness)}")


def first_proposal(
    *, item: WorkItem, pick: FactoryStartPick, images: Sequence[Path], update_page_id: str | None = None,
    own_picks: StartOwnPicks | None = None, own_effort: OwnEffort | None = None, notes: str | None = None,
    model_alias: str | None = None,
) -> Proposal:
    """The first agent's proposal on ``pick``'s harness. Its line is all the sidecar's words, so the line on each
    harness the card can pick is its head there. A work item with no kind of work starts Start work, which picks
    the kind at its sign-off. ``images`` are the images the work item's User story links
    (``library.note_image_files``), which the line names on every harness. ``own_picks`` names which of ``pick``'s
    values the user made, which the waiting card keeps, and ``own_effort`` the effort the user picked, which a later
    kind may take again. ``notes`` are the coordinator's, which Plan's line quotes after its head."""
    agent = first_agent(item.work_kind)
    lines = {
        harness: _first_start_line(
            item=item, agent=agent, harness=harness, update_page_id=update_page_id, images=images,
        )
        for harness in get_args(StartHarness)
    }
    start_line = lines[pick.harness]
    if notes and agent == "start_work":
        start_line = with_coordinator_notes(start_line=start_line, notes=notes, harness=pick.harness)
    return Proposal(
        work_item_id=item.id, work_kind=item.work_kind, flow_agent=agent, start_line=start_line,
        start_line_heads=lines, launch_mode=pick.launch_mode, repositories=item.repositories, branch=item.branch,
        working_folder="", own_picks=own_picks, own_effort=own_effort, model_alias=model_alias,
        **pick.model_dump(exclude={"launch_mode"}),
    )


def displayed_pick(fields: dict) -> FactoryStartPick:
    """The pick ``fields`` hold, as a window shows it. A Codex pick leaves out Ask in the Inbox, which every Codex go
    sets: an older window compares it with the pick it clicked, which held it only with that window's "Ask in the
    Inbox for this agent" on, and would refuse the start (``samePick`` in cowork's
    src/renderer/cowork/factory/start/firstStart.ts)."""
    hidden = {"ask_first"} if fields.get("harness") in CODEX_HARNESSES else set()
    return FactoryStartPick.model_validate({
        key: fields[key] for key in FactoryStartPick.model_fields if key in fields and key not in hidden
    })


def _proposal_on_row(
    *, session: Session, item: WorkItem, row_pick: FactoryStartPick, held: Proposal | None, update_page_id: str | None,
) -> Proposal:
    """The first agent's proposal on a kind's row, with the picks the user made in the Start box, which ``held`` holds,
    over it. The harness with its sign-in and the model stay. The user's effort stays where the row's harness offers
    it and the proposal's model takes it (``model_menu.model_levels``), with Ultracode only on Claude Code and a model
    that takes Xhigh. An effort the row can't take leaves the row's, and stays in ``own_effort`` for the next kind."""
    own = held.own_picks if held is not None else None
    effort = held.own_effort if held is not None else None
    images = note_image_files(session=session, page_id=item.notes_page_id)
    if held is None or (own is None and effort is None):
        return first_proposal(item=item, pick=row_pick, images=images, update_page_id=update_page_id)
    keeps_harness = own is not None and own.harness
    keeps_model = own is not None and own.model
    model = held.model if keeps_model else row_pick.model
    levels = model_levels(
        session=session, menu=model_menu_in_transaction(session=session, owner=item.owner_user_id),
        harness=row_pick.harness, model=model,
    )
    keeps_effort = effort is not None and harness_offers(harness=row_pick.harness, effort=effort.effort) and (
        effort.effort is None or effort.effort in levels)
    pick = FactoryStartPick.model_validate({
        **row_pick.model_dump(),
        **({"launch_mode": held.launch_mode} if keeps_harness else {}),
        "model": model,
        **({"effort": effort.effort, "ultracode": effort.ultracode and row_pick.harness == "claude_code"
            and "xhigh" in levels} if keeps_effort else {}),
    })
    shown = StartOwnPicks(harness=keeps_harness, model=keeps_model, effort=keeps_effort) if (
        keeps_harness or keeps_effort) else None
    return first_proposal(
        item=item, pick=pick, images=images, update_page_id=update_page_id, own_picks=shown, own_effort=effort,
    )


def reopen_for_kind(*, session: Session, item: WorkItem, reason: str = "work_kind_changed") -> None:
    """Reopen a work item's first agent's card on its current kind's row and repositories. The picks the user made
    in the Start box stay (``Proposal.own_picks``), and a harness of theirs reads its own row, as the box did.
    ``reason`` says what changed: the kind, or the repositories (``repositories_changed``)."""
    row = first_start_row(session=session, owner=item.owner_user_id, work_item_id=item.id)
    if row is None or row.state not in ("open", "answered") or row.go_used_at is not None:
        return
    held = proposal_of(row=row)
    # A Draft keeps the mode it was made in when its kind changes, and its first start runs in that mode.
    opening = resolve_start_prefill(
        session=session, owner=item.owner_user_id, project_id=item.project_id, work_kind=item.work_kind, mode=item.mode,
        harness=held.harness if held is not None and held.own_picks is not None and held.own_picks.harness else None,
    )
    row.start_opening = opening.model_dump(mode="json")
    proposal = _proposal_on_row(
        session=session, item=item, row_pick=displayed_pick(opening.prefill.model_dump()), held=held,
        update_page_id=row.update_page_id,
    )
    if opening.model_alias and not (proposal.own_picks and proposal.own_picks.model):
        proposal = proposal.model_copy(update={"model_alias": opening.model_alias})
    row.summary = FIRST_AGENT_LABELS[proposal.flow_agent]
    reopen_launch_ask(session=session, row=row, reason=reason, proposal=proposal)
