"""A work item's mode, both ways: what each agent of a work item starts in, at one commit's code.

``CELLS`` names every cell by its inputs, one typed model per group, and ``capture`` runs each cell through the code of
the commit whose ``cowork`` package it imports. test_work_item_mode_both_ways.py holds the head's run to the base's,
which it reads from a fixture this module wrote in an export of the base commit (git archive, with this module and its
test copied in). A cell's ``id`` only labels it in the table and in a failure: each group reads its inputs from the
cell's own fields.

- ``first_start``: one Start box click in a project with no earlier work item, through the HTTP route, for each
  kind (Small fix and General ship in Manual, Docs in Auto), each Mode pill (none, Manual, Auto) and each value of
  the window's Ask in the Inbox, read back through the launch's go check.
- ``project_run``: eight clicks in a row across two projects, as a person starts work through a day, read back
  the same way. A later click's mode can depend on an earlier click's pick.
- ``later_go``: the go a hand-off, a Start or Cowork's Auto records for a later agent
  (``FactoryStartPick.go_pick``), for each work item mode, harness, value of Ask in the Inbox and flow agent, and
  for Claude Code each model (``MODELS``) and each launch mode (own sign-in and MindsHub). The project's coordinator
  runs on no work item: a commit whose ``go_pick`` takes no mode gets None, as its click recorder passes, and an
  older one gets ``manual``, as its own passes.
- ``plan_go``: the mode Approve plan sets (``go_mode`` and ``plan_decision``) for a tab seeded with each start
  mode, each flow agent that plans, and the person's approval or Auto's.
- ``plan_chain``: a go for Build or Start work, from each work item mode, value of Ask in the Inbox, model and
  mode of the person's own Claude Code settings (or settings that turn auto mode off). The agent's hooks then
  reach the hook route: its start, and its ExitPlanMode, whose plan card opens. The work item stays in its mode,
  or the person switches it while the card is open, and then approves the plan.
- ``restore``: Build's go through the routes the window and desktop main call (its hand-off card, the go check,
  its worktrees and its spawn), from each work item mode, value of Ask in the Inbox, model and own settings. Its
  hooks open its plan's card, the work item stays in its mode or is switched while the card is open, the person
  approves, and the plan's ask settles as the hook's answer, as the call's PostToolUse settles it once Claude Code's
  transcript shows the agent took it. Then Cowork restores the agent.
- ``held_go``: a Start box click with each Mode pill, value of Ask in the Inbox and model. The person then switches
  the work item on its page before the launch takes the go (not at all, to the other Mode, or there and back), as
  for a held go or a Retry, and the go check answers.
- ``shown_mode``: a Start with no pick that sends the mode its pill shows, for each kind, each last pick another
  Start box made in the project (none, Manual, Auto) and each shown mode.
- ``codex_held_go``: the same click, switch and go check for a Codex tab and for the Codex engine, whose folders the
  desktop prepares between the click and the switch. The go is as this commit recorded it, or as an older build
  recorded it with Ask in the Inbox off.
- ``coordinator_replacement``: the project's coordinator, replaced through its reviewed note. The replacement's go
  copies the go it replaces as this commit recorded it, or as an older build recorded it with Ask in the Inbox off
  or on, and the go check answers.
- ``codex_coordinator``: the same replacement for a coordinator in a Codex tab, whose older go holds Ask in the Inbox
  off or on.

Each outcome holds what its group measures: the Start box's status, and a refusal's reason and mode (``start``);
the go's ``mode``, ``permission_mode`` and ``ask_first`` (``go``), or a Codex go's refusal; the approval's
``set_mode`` and whether it adds the writer's worktree rules (``approval``); a restore's ``permission_pick``,
``ask_first`` and ``plan_approved`` (``restored``); a go check's status and the reason its card opened again
(``check``); and the coordinator's or the Codex go as stored once the check took it (``kept``).

The harness imports only what the base commit already has, and reads the base's own signatures with ``inspect``
where they differ (``_coordinator_mode``), so a commit answers each cell with its own code.
"""

import inspect
from collections.abc import Collection
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal, NamedTuple, get_args
from uuid import uuid4

import cowork
from pydantic import BaseModel, ConfigDict, Field, computed_field
from sqlalchemy import create_engine
from sqlmodel import Session, select

from cowork.capability_tokens import CapabilityRecord, SessionScope
from cowork.factory.ask_answers import PlanAnswer
from cowork.factory.ask_broker import get_ask_broker, settle_in_transaction
from cowork.factory.claude_hook_adapter import store_hook_with_permissions
from cowork.factory.claude_hook_decisions import plan_decision
from cowork.factory.claude_permission_asks import ClaudePermissions, HookWait, go_mode
from cowork.factory.contract import FACTORY_WORK_ITEMS_PATH, GO_CHECK_PATH, HOSTED_TAB_PATH
from cowork.factory.first_start import FactoryStartPick
from cowork.factory.go_records import GoPick
from cowork.factory.hook_inputs import HOOK_INPUT
from cowork.factory.hooks import ReceivedHook
from cowork.factory.models import FACTORY_METADATA, AskRow, FactoryHostedTab
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_item_contracts import FlowAgent, WorkItemCreate, WorkItemMode, WorkItemPatch
from cowork.factory.work_items import create_work_item, patch_work_item
from cowork.factory.worktree_edit_rules import NO_EDIT_RULES
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.claude_hook_driver import hook_asks, launch
from tests.factory.test_codex_tab import PID, codex_check
from tests.factory.test_coordinator_replacement import post_review, accepted_replacement
from tests.factory.test_handoff_answers import _branch_start, _gate, _start_item
from tests.factory.test_hosted_tab_relaunch import relaunch, seq_headers
from tests.factory.test_launch_go import DESKTOP, OWNER, WINDOW, Store, check
from tests.factory.test_start_box import START

PICK = {"model": "claude-opus-5-5", "effort": "high", "ultracode": False}
PLAN = {"plan": "# Plan\n\n1. Split the parser.", "planFilePath": "/plans/plan.md"}
KINDS = ("small_fix", "general", "docs")
PILLS = (None, "manual", "auto")
#: Every flow agent of a work item: all but the project's coordinator, which runs on no work item.
#: The bases have no ``sub_session``, whose mode ``test_sub_sessions.py`` covers.
WRITERS_AND_READERS: tuple[FlowAgent, ...] = tuple(
    agent for agent in get_args(FlowAgent) if agent not in ("coordinator", "sub_session"))
STARTS = (None, "default", "acceptEdits", "auto", "plan")
#: A current model; Opus 4.6 and Sonnet 4.6, the oldest of their families that run Claude Code's auto mode; Haiku
#: 4.5, older than Haiku 5.5, the oldest Haiku that runs it; and Claude Code's own model.
MODELS = ("claude-opus-5-5", "claude-opus-4-6", "claude-sonnet-4-6", "claude-haiku-4-5", None)
#: The models a writer's go names, every one of ``MODELS`` but Claude Code's own.
NAMED_MODELS = tuple(model for model in MODELS if model is not None)
#: The person's own Claude Code settings: the mode they start an agent in when the go passes no flag, or
#: ``auto_off``, a file that sets ``disableAutoMode``, which starts the agent in ``default`` whatever the flag.
OwnMode = Literal["default", "acceptEdits", "auto", "auto_off"]
OWN_MODES: tuple[OwnMode, ...] = get_args(OwnMode)
#: The own settings a restore's cells take: the default, and settings that turn auto mode off.
RESTORE_OWN_MODES: tuple[OwnMode, ...] = ("default", "auto_off")
#: A held go's switches of its work item before the go check: none, to the other Mode, or there and back.
Switch = Literal["none", "other", "other_and_back"]
#: The go a coordinator's replacement copies: as this commit recorded it, or as an older build recorded it with Ask
#: in the Inbox off (no permission mode) or on (``default``).
PreviousGo = Literal["as_recorded", "older_ask_first_off", "older_ask_first_on"]


class OlderGo(BaseModel):
    """The permission fields an older build recorded on a go."""

    model_config = ConfigDict(frozen=True)

    permission_mode: str | None
    ask_first: bool


#: A Codex go: as this commit recorded it, or as an older build recorded it with Ask in the Inbox off or on.
CodexGo = Literal["as_recorded", "older_ask_first_off", "older_ask_first_on"]
#: The harnesses a Codex go names.
CodexHarness = Literal["codex_tab", "codex_engine"]
OLDER_GOS: dict[PreviousGo, OlderGo] = {
    "older_ask_first_off": OlderGo(permission_mode=None, ask_first=False),
    "older_ask_first_on": OlderGo(permission_mode="default", ask_first=True),
}
#: The Claude Code version the plan's hooks come from: one whose dialogs the Inbox answers.
HOOK_VERSION = "2.1.337"
#: The Claude Code version desktop main sends with a writer's go check.
GO_VERSION = "2.1.351"


class RunClick(NamedTuple):
    """One click of a run: its project, its kind, the Mode pill's pick or None, and the window's Ask in the Inbox."""

    project: str
    kind: str
    pill: WorkItemMode | None
    ask_first: bool


#: The run of clicks, as a person starts work through a day.
PROJECT_RUN: tuple[RunClick, ...] = (
    RunClick("alpha", "small_fix", "auto", True),
    RunClick("alpha", "general", None, True),
    RunClick("alpha", "docs", None, True),
    RunClick("alpha", "small_fix", None, False),
    RunClick("beta", "small_fix", None, True),
    RunClick("alpha", "docs", "manual", True),
    RunClick("alpha", "docs", None, True),
    RunClick("alpha", "general", None, False),
)


class _Cell(BaseModel):
    model_config = ConfigDict(frozen=True)


def _named(model: str | None) -> str:
    return model or "no_model"


class FirstStartCell(_Cell):
    """One Start box click in a project with no earlier work item."""

    group: Literal["first_start"] = "first_start"
    kind: str
    pill: WorkItemMode | None = None
    ask_first: bool

    @computed_field
    @property
    def id(self) -> str:
        return f"{self.kind}/{self.pill or 'no_pick'}/ask_first={self.ask_first}"


class ProjectRunCell(_Cell):
    """The ``at``-th click of ``PROJECT_RUN``, counted from 1."""

    group: Literal["project_run"] = "project_run"
    at: int
    project: str
    kind: str
    pill: WorkItemMode | None = None
    ask_first: bool

    @computed_field
    @property
    def id(self) -> str:
        return f"{self.at}:{self.project}/{self.kind}/{self.pill or 'no_pick'}/ask_first={self.ask_first}"


class LaterGoCell(_Cell):
    """The go recorded for a later agent. ``mode`` is None for the project's coordinator, which runs on no work
    item; ``model`` and ``launch_mode`` are Claude Code's."""

    group: Literal["later_go"] = "later_go"
    mode: WorkItemMode | None = None
    harness: Literal["claude_code", "codex_tab", "codex_engine"]
    model: str | None = None
    launch_mode: Literal["own_login", "mindshub"] | None = None
    ask_first: bool
    flow_agent: FlowAgent

    @computed_field
    @property
    def id(self) -> str:
        if self.flow_agent == "coordinator":
            return f"coordinator/{self.harness}/ask_first={self.ask_first}"
        if self.harness == "claude_code":
            return (f"{self.mode}/claude_code/{_named(self.model)}/{self.launch_mode}/ask_first={self.ask_first}/"
                    f"{self.flow_agent}")
        return f"{self.mode}/{self.harness}/ask_first={self.ask_first}/{self.flow_agent}"


class PlanGoCell(_Cell):
    """Approve plan for a tab whose agent started in ``start``, by the person or by Auto."""

    group: Literal["plan_go"] = "plan_go"
    start: Literal["default", "acceptEdits", "auto", "plan"] | None = None
    flow_agent: FlowAgent
    by_auto: bool

    @computed_field
    @property
    def id(self) -> str:
        return f"{self.start or 'none'}/{self.flow_agent}/by={'auto' if self.by_auto else 'user'}"


class PlanChainCell(_Cell):
    """A go in a work item in ``mode``, then the person's approval of its plan, with the work item switched to the
    other Mode while the plan's card is open when ``switched``."""

    group: Literal["plan_chain"] = "plan_chain"
    mode: WorkItemMode
    switched: bool
    ask_first: bool
    own: OwnMode
    model: str
    flow_agent: FlowAgent

    @computed_field
    @property
    def id(self) -> str:
        return (f"{self.mode}/{'switched' if self.switched else 'kept'}/ask_first={self.ask_first}/own={self.own}/"
                f"{self.model}/{self.flow_agent}")


class RestoreCell(_Cell):
    """Build's go in a work item in ``mode``, the person's approval of its plan with the work item switched while the
    card is open when ``switched``, then a Restore."""

    group: Literal["restore"] = "restore"
    mode: WorkItemMode
    switched: bool
    ask_first: bool
    own: OwnMode
    model: str
    flow_agent: Literal["build"] = "build"

    @computed_field
    @property
    def id(self) -> str:
        return (f"{self.mode}/{'switched' if self.switched else 'kept'}/ask_first={self.ask_first}/own={self.own}/"
                f"{self.model}/{self.flow_agent}")


class HeldGoCell(_Cell):
    """A Start box click with the ``pill`` pick, then ``switch`` before the go check."""

    group: Literal["held_go"] = "held_go"
    pill: WorkItemMode
    switch: Switch
    ask_first: bool
    model: str | None = None

    @computed_field
    @property
    def id(self) -> str:
        return f"{self.pill}/switch={self.switch}/ask_first={self.ask_first}/{_named(self.model)}"


class CodexHeldGoCell(_Cell):
    """A Start box click with the ``pill`` pick on ``harness``, then ``switch`` before the go check of the ``recorded``
    go."""

    group: Literal["codex_held_go"] = "codex_held_go"
    harness: CodexHarness
    pill: WorkItemMode
    switch: Switch
    recorded: Literal["as_recorded", "older_ask_first_off"]

    @computed_field
    @property
    def id(self) -> str:
        return f"{self.harness}/{self.pill}/switch={self.switch}/{self.recorded}"


class ShownModeCell(_Cell):
    """A Start with no pick that sends the mode its pill shows, ``shown``, in a project whose last pick, made in
    another Start box, is ``picked``."""

    group: Literal["shown_mode"] = "shown_mode"
    kind: str
    picked: WorkItemMode | None = None
    shown: WorkItemMode

    @computed_field
    @property
    def id(self) -> str:
        return f"{self.kind}/picked={self.picked or 'none'}/shown={self.shown}"


class CoordinatorCell(_Cell):
    """A coordinator's replacement whose go copies the ``previous`` go."""

    group: Literal["coordinator_replacement"] = "coordinator_replacement"
    previous: PreviousGo

    @computed_field
    @property
    def id(self) -> str:
        return f"previous={self.previous}"


class CodexCoordinatorCell(_Cell):
    """The replacement of a coordinator in a Codex tab, whose go copies the ``previous`` go."""

    group: Literal["codex_coordinator"] = "codex_coordinator"
    previous: CodexGo

    @computed_field
    @property
    def id(self) -> str:
        return f"previous={self.previous}"


ModeCell = Annotated[
    FirstStartCell | ProjectRunCell | LaterGoCell | PlanGoCell | PlanChainCell | RestoreCell | HeldGoCell
    | ShownModeCell | CoordinatorCell | CodexHeldGoCell | CodexCoordinatorCell,
    Field(discriminator="group"),
]


class _Part(BaseModel):
    model_config = ConfigDict(frozen=True)


class GoStart(_Part):
    """What a go starts its agent with, as the go check answers or the go records it."""

    mode: WorkItemMode
    permission_mode: str | None = None
    ask_first: bool


class Approval(_Part):
    """What Approve plan sends the agent: the mode it goes on in, and whether it adds the writer's worktree rules.
    ``adds_rules`` is None in ``plan_go``, which passes no rules."""

    set_mode: str
    adds_rules: bool | None = None


class Restored(_Part):
    """What a Restore answers desktop main: the permission flag, Ask in the Inbox and the plan's approval."""

    permission_pick: str | None = None
    ask_first: bool
    plan_approved: bool


class GoCheck(_Part):
    """The go check's status and refusal, and the reason the go's card opened again with, or None."""

    status: int
    detail: str | None = None
    reopened: str | None = None


class StartAnswer(_Part):
    """The Start box's status, and for its refusal of a shown mode, the reason and the mode the work item starts in."""

    status: int
    reason: str | None = None
    mode: WorkItemMode | None = None


class StartRefusal(BaseModel):
    """The body of the Start box's refusal of a shown mode."""

    reason: str
    mode: WorkItemMode | None = None


class ModeOutcome(_Part):
    """One cell's outcome at one commit. Each group fills the parts it measures."""

    cell: ModeCell
    start: StartAnswer | None = None
    go: GoStart | None = None
    #: The error a Codex pick refused with, where ``go_pick`` refuses it.
    refused: str | None = None
    check: GoCheck | None = None
    approval: Approval | None = None
    restored: Restored | None = None
    #: A coordinator's or a Codex go as stored once the go check took it, which its relaunches and the next replacement
    #: read.
    kept: GoStart | None = None


class ModeCapture(BaseModel):
    """Every cell's outcome at ``commit``. ``tree`` names the folder that holds the ``cowork`` package, so a run can
    show it read the export it names."""

    commit: str
    tree: str
    outcomes: list[ModeOutcome]

    def dump(self) -> str:
        return self.model_dump_json(indent=2, exclude_none=True) + "\n"


def _other(mode: WorkItemMode) -> WorkItemMode:
    return "manual" if mode == "auto" else "auto"


def _first_start_cells() -> list[FirstStartCell]:
    return [FirstStartCell(kind=kind, pill=pill, ask_first=ask_first)
            for kind in KINDS for pill in PILLS for ask_first in (False, True)]


def _project_run_cells() -> list[ProjectRunCell]:
    return [ProjectRunCell(at=at, project=click.project, kind=click.kind, pill=click.pill, ask_first=click.ask_first)
            for at, click in enumerate(PROJECT_RUN, start=1)]


def _later_go_cells() -> list[LaterGoCell]:
    cells = []
    for mode in ("manual", "auto"):
        for ask_first in (False, True):
            for flow_agent in WRITERS_AND_READERS:
                cells += [LaterGoCell(mode=mode, harness="claude_code", model=model, launch_mode=launch_mode,
                                      ask_first=ask_first, flow_agent=flow_agent)
                          for model in MODELS for launch_mode in ("own_login", "mindshub")]
                cells += [LaterGoCell(mode=mode, harness=harness, ask_first=ask_first, flow_agent=flow_agent)
                          for harness in ("codex_tab", "codex_engine")]
    cells += [LaterGoCell(harness="claude_code", model=PICK["model"], launch_mode="own_login", ask_first=ask_first,
                          flow_agent="coordinator") for ask_first in (False, True)]
    return cells


def _plan_go_cells() -> list[PlanGoCell]:
    return [PlanGoCell(start=start, flow_agent=flow_agent, by_auto=by_auto)
            for start in STARTS for flow_agent in WRITERS_AND_READERS for by_auto in (False, True)]


def _plan_chain_cells() -> list[PlanChainCell]:
    return [PlanChainCell(mode=mode, switched=switched, ask_first=ask_first, own=own, model=model,
                          flow_agent=flow_agent)
            for mode in ("manual", "auto") for switched in (False, True) for ask_first in (False, True)
            for own in OWN_MODES for model in NAMED_MODELS for flow_agent in ("build", "start_work")]


def _restore_cells() -> list[RestoreCell]:
    return [RestoreCell(mode=mode, switched=switched, ask_first=ask_first, own=own, model=model)
            for mode in ("manual", "auto") for switched in (False, True) for ask_first in (False, True)
            for own in RESTORE_OWN_MODES for model in NAMED_MODELS]


def _held_go_cells() -> list[HeldGoCell]:
    return [HeldGoCell(pill=pill, switch=switch, ask_first=ask_first, model=model)
            for pill in ("manual", "auto") for switch in get_args(Switch) for ask_first in (False, True)
            for model in MODELS]


def _shown_mode_cells() -> list[ShownModeCell]:
    return [ShownModeCell(kind=kind, picked=picked, shown=shown)
            for kind in ("small_fix", "docs") for picked in PILLS for shown in ("manual", "auto")]


def _codex_held_go_cells() -> list[CodexHeldGoCell]:
    return [CodexHeldGoCell(harness=harness, pill=pill, switch=switch, recorded=recorded)
            for harness in get_args(CodexHarness) for pill in ("manual", "auto") for switch in get_args(Switch)
            for recorded in ("as_recorded", "older_ask_first_off")]


#: Every cell, in the order ``capture`` writes them.
CELLS: tuple[ModeCell, ...] = (
    *_first_start_cells(), *_project_run_cells(), *_later_go_cells(), *_plan_go_cells(), *_plan_chain_cells(),
    *_restore_cells(), *_held_go_cells(), *_shown_mode_cells(),
    *(CoordinatorCell(previous=previous) for previous in get_args(PreviousGo)),
    *_codex_held_go_cells(), *(CodexCoordinatorCell(previous=previous) for previous in get_args(CodexGo)),
)
#: Each group's name, in the order of ``CELLS``.
GROUPS: tuple[str, ...] = tuple(dict.fromkeys(cell.group for cell in CELLS))


def _switch(db_uri: str, work_item_id: str, mode: WorkItemMode) -> None:
    """The switch on the work item's page."""
    patch_work_item(db_uri=db_uri, owner_user_id=OWNER, work_item_id=work_item_id, patch=WorkItemPatch(mode=mode))


def _claude_pick(*, model: str | None, ask_first: bool, effort: str | None = None) -> dict:
    """A window's Claude Code pick on the person's own sign-in, with Ask in the Inbox as the window sent it."""
    return {"model": model, "effort": effort, "ultracode": False, "harness": "claude_code", "launch_mode": "own_login",
            **({"ask_first": True} if ask_first else {})}


def _go_start(answer: dict) -> GoStart:
    return GoStart(mode=answer["mode"], permission_mode=answer["permission_mode"],
                   ask_first=answer.get("ask_first", False))


async def _click(client, *, project_id: str, kind: str, pill: WorkItemMode | None, ask_first: bool) -> GoStart:
    """One Start box click, read back through the launch's go check."""
    request = {
        "request_id": str(uuid4()), "project_id": project_id, "work_kind": kind, "text": "Fix the flaky login test",
        "pick": {**PICK, "ask_first": True} if ask_first else PICK, "memory_level": None,
        **({"mode": pill} if pill is not None else {}),
    }
    posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=request)
    assert posted.status_code == 201, posted.text
    launched = await check(client, session_id=str(uuid4()), ask_id=posted.json()["proposal_ask_id"])
    assert launched.status_code == 200, launched.text
    return _go_start(launched.json())


async def _first_start(client, add_project, cell: FirstStartCell, at: int) -> ModeOutcome:
    project_id = add_project(name=f"first-{at}")
    go = await _click(client, project_id=project_id, kind=cell.kind, pill=cell.pill, ask_first=cell.ask_first)
    return ModeOutcome(cell=cell, go=go)


async def _project_run(client, projects: dict[str, str], cell: ProjectRunCell) -> ModeOutcome:
    go = await _click(client, project_id=projects[cell.project], kind=cell.kind, pill=cell.pill,
                      ask_first=cell.ask_first)
    return ModeOutcome(cell=cell, go=go)


def _coordinator_mode() -> WorkItemMode | None:
    """The mode the commit's click recorder passes for an agent on no work item: None where its ``go_pick`` takes
    None, and ``manual`` before that."""
    annotation = inspect.signature(FactoryStartPick.go_pick).parameters["mode"].annotation
    return None if type(None) in get_args(annotation) else "manual"


def _later_go(cell: LaterGoCell) -> ModeOutcome:
    if cell.harness == "claude_code":
        pick = FactoryStartPick(model=cell.model, effort=None, ultracode=False, ask_first=cell.ask_first,
                                launch_mode=cell.launch_mode)
    else:
        pick = FactoryStartPick(harness=cell.harness, model=None, effort=None, ultracode=False,
                                ask_first=cell.ask_first)
    mode = _coordinator_mode() if cell.flow_agent == "coordinator" else cell.mode
    try:
        go = pick.go_pick(flow_agent=cell.flow_agent, mode=mode)
    except ValueError as error:
        return ModeOutcome(cell=cell, refused=type(error).__name__)
    return ModeOutcome(cell=cell, go=GoStart(mode=go.mode, permission_mode=go.permission_mode, ask_first=go.ask_first))


def _plan_gos(cells: list[PlanGoCell]) -> list[ModeOutcome]:
    engine = create_engine("sqlite://")
    FACTORY_METADATA.create_all(engine)
    outcomes = []
    with Session(engine) as db:
        for cell in cells:
            tab = f"tab-{cell.start}-{cell.flow_agent}-{cell.by_auto}"
            db.add(FactoryHostedTab(
                tab_id=tab, user_id="owner", project_id="project", harness="claude_code", name=cell.flow_agent,
                flow_agent=cell.flow_agent, cwd="/project", extra_dirs=[], launch_mode="own_login", ultracode=False,
                state="running", tab_open=True, opened_at=datetime.now(UTC), permission_pick=cell.start,
                start_permission_mode=cell.start,
            ))
            db.flush()
            mode = go_mode(db=db, session_id=tab, flow_agent=cell.flow_agent)
            answer = PlanAnswer(decision="plan_accepted", by_auto=cell.by_auto)
            body = plan_decision(tool_input=PLAN, answer=answer, go_mode=mode, edit_rules=NO_EDIT_RULES).body()
            (set_mode,) = [update["mode"] for update in body["hookSpecificOutput"]["decision"]["updatedPermissions"]
                           if update["type"] == "setMode"]
            outcomes.append(ModeOutcome(cell=cell, approval=Approval(set_mode=set_mode)))
    return outcomes


def _go_row(*, project_id: str, tab: str, go: dict) -> AskRow:
    """A next-agent ask whose recorded go launched ``tab``. Each other column the commit's table needs a value for
    is a JSON list, which starts empty."""
    given = {
        "ask_id": str(uuid4()), "user_id": OWNER, "project_id": project_id, "source": "launch", "kind": "next_agent",
        "summary": "Start", "secret": False, "messages_unchecked": False, "state": "answered",
        "opened_at": datetime.now(UTC), "launch_session_id": tab, "go_pick": go,
    }
    required = {column.name for column in AskRow.__table__.columns
                if not column.nullable and column.default is None and column.server_default is None}
    return AskRow(**given, **{name: [] for name in required - set(given)})


@dataclass(frozen=True)
class Hooks:
    """One launched Claude Code agent's hooks, stored as the hook route stores them."""

    capability: CapabilityRecord
    permissions: ClaudePermissions
    conversation: str
    cwd: str

    def send(self, kind: str, **fields) -> HookWait | None:
        """Store one hook, and return the hold its PermissionRequest's ask opened."""
        _, wait = store_hook_with_permissions(ReceivedHook(
            capability=self.capability, received_at=datetime.now(UTC), payload=HOOK_INPUT.validate_python({
                "session_id": self.conversation, "hook_event_name": kind, "cwd": self.cwd, **fields,
            }),
        ), permissions=self.permissions)
        return wait


def _started_in(*, go: GoPick, own: OwnMode) -> str:
    """The mode the agent's first hook reports: ``default`` under settings that turn auto mode off, else the flag the
    go passed, else the person's own mode."""
    return "default" if own == "auto_off" else go.permission_mode or own


def _plan_card(hooks: Hooks, *, started_in: str) -> HookWait:
    """The agent starts in ``started_in``, then calls ExitPlanMode, whose PermissionRequest opens the plan's card."""
    hooks.send("SessionStart", source="startup")
    hooks.send("UserPromptSubmit", prompt="Plan the ticket", prompt_id="p1", permission_mode=started_in)
    wait = hooks.send("PermissionRequest", prompt_id="p1", tool_name="ExitPlanMode", tool_input=PLAN,
                      permission_mode="plan")
    assert wait is not None
    return wait


def _approve(*, db_uri: str, session_id: str, wait: HookWait) -> Approval:
    """The person's Approve plan on the session's open plan card, and what its hook answer sends the agent."""
    (plan,) = [ask for ask in hook_asks(db_uri=db_uri, session_id=session_id) if ask.state == "open"]
    get_ask_broker(db_uri=db_uri).answer(ask_id=plan.ask_id, body={"decision": "plan_accepted"})
    decided = wait.response.result(timeout=5)
    assert decided is not None
    updates = decided.body()["hookSpecificOutput"]["decision"]["updatedPermissions"]
    (set_mode,) = [update["mode"] for update in updates if update["type"] == "setMode"]
    return Approval(set_mode=set_mode, adds_rules=any(update["type"] == "addRules" for update in updates))


def _plan_chain(home, project_id: str, cell: PlanChainCell) -> ModeOutcome:
    """The go, its agent's start and plan card through the hook route, the switch while the card is open, and the
    person's approval."""
    go = FactoryStartPick(model=cell.model, effort=None, ultracode=False, ask_first=cell.ask_first).go_pick(
        flow_agent=cell.flow_agent, mode=cell.mode)
    item = create_work_item(db_uri=home.db_uri, owner_user_id=OWNER, project_id=project_id,
                            item=WorkItemCreate(title="Fix the flaky login test"))
    _switch(home.db_uri, item.id, cell.mode)
    session_id = str(uuid4())
    launched = launch(db_uri=home.db_uri, session_id=session_id, at=datetime.now(UTC), flow_agent=cell.flow_agent,
                      work_item_id=item.id, harness_version=HOOK_VERSION, name=f"{cell.flow_agent}-1")
    # Desktop main registers the flag the go passed as the tab's pick.
    launched.spawn(cwd=str(home.home), permission_pick=go.permission_mode)
    with write_transaction(db_uri=home.db_uri) as db:
        db.get(FactoryHostedTab, session_id).worktree = str(home.home)
        db.add(_go_row(project_id=project_id, tab=session_id, go=go.model_dump(mode="json")))
    hooks = Hooks(capability=launched.capability, permissions=launched.permissions, conversation=str(uuid4()),
                  cwd=str(home.home))
    wait = _plan_card(hooks, started_in=_started_in(go=go, own=cell.own))
    if cell.switched:
        _switch(home.db_uri, item.id, _other(cell.mode))
    return ModeOutcome(cell=cell, approval=_approve(db_uri=home.db_uri, session_id=session_id, wait=wait))


async def _restore(client, home, project_id: str, cell: RestoreCell, at: int) -> ModeOutcome:
    """Build's go and spawn through the routes, its plan's approval through the hook route, then a Restore."""
    db_uri = home.db_uri
    body = {"request_id": str(uuid4()), "project_id": project_id, "text": "Fix the flaky login test", "pick": PICK,
            "memory_level": None}
    item_id, _ = await _start_item(client, body, "feature")
    gate_id = await _gate(client, item_id)
    (card,) = [ask for ask in read_factory_state(db_uri=db_uri).open_asks if ask.ask_id == gate_id]
    _switch(db_uri, item_id, cell.mode)
    started = await _branch_start(client, card, pick=_claude_pick(model=cell.model, ask_first=cell.ask_first),
                                  name=f"restore-{at}")
    assert started.status_code == 200, started.text
    session_id = str(uuid4())
    checked = await client.post(GO_CHECK_PATH, headers=DESKTOP, json={
        "ask_id": card.ask_id, "session_id": session_id, "telemetry": "cowork", "harness_version": GO_VERSION,
    })
    assert checked.status_code == 200, checked.text
    seq = checked.json()["launch_seq"]
    prepared = await client.post("/api/v1/factory/worktrees", headers=WINDOW, json={
        "work_item_id": item_id, "flow_agent": "build", "ask_id": card.ask_id, "opened_seq": card.opened_seq,
        "session_id": session_id, "expected_holder_session_id": None, "env": {},
    })
    assert prepared.status_code == 200, prepared.text
    folders = prepared.json()["worktrees"]
    conversation = str(uuid4())
    # Desktop main registers the flag the go passed as the tab's pick.
    spawn = {"harness_session_id": conversation, "pid": PID, "cwd": folders[0]["path"],
             "worktree": folders[0]["worktree_id"], "extra_dirs": [folder["path"] for folder in folders[1:]],
             "resume_effort": None, "permission_pick": checked.json()["permission_mode"], "cowork_tools": "flags"}
    put = await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=seq_headers(seq=seq), json=spawn)
    assert put.status_code == 204, put.text
    hooks = Hooks(capability=CapabilityRecord(purpose="hooks", session_id=session_id, scope=SessionScope(
        db_uri=db_uri, user_id=OWNER, project_id=project_id, work_item_id=item_id, harness="claude_code",
        flow_agent="build", launch_mode="own_login", launch_seq=seq,
    )), permissions=ClaudePermissions(db_uri), conversation=conversation, cwd=folders[0]["path"])
    go = GoPick.model_validate(_launch_go(db_uri, session_id).go_pick)
    wait = _plan_card(hooks, started_in=_started_in(go=go, own=cell.own))
    if cell.switched:
        _switch(db_uri, item_id, _other(cell.mode))
    approval = _approve(db_uri=db_uri, session_id=session_id, wait=wait)
    _confirm(db_uri=db_uri, session_id=session_id)
    restored = await relaunch(client=client, session_id=session_id, intent="restore", seq=seq)
    assert restored.status_code == 200, restored.text
    answer = restored.json()
    return ModeOutcome(cell=cell, approval=approval, restored=Restored(
        permission_pick=answer["permission_pick"], ask_first=answer["ask_first"], plan_approved=answer["plan_approved"],
    ))


def _confirm(*, db_uri: str, session_id: str) -> None:
    """Settle the plan's ask as the hook's answer, as the call's PostToolUse does once Claude Code's transcript shows
    the agent took it, so a relaunch keeps the approval. The broker records the approval on the tab as the answer
    arrives (``_approve``), and ``test_codex_tab_handoffs.claude_plan`` settles an approved plan the same way."""
    (plan,) = [ask for ask in hook_asks(db_uri=db_uri, session_id=session_id) if ask.state == "open"]
    with write_transaction(db_uri=db_uri) as db:
        settle_in_transaction(session=db, row=db.get(AskRow, plan.ask_id), decision="plan_accepted", source="hook",
                              answered_in="inbox")


def _launch_go(db_uri: str, session_id: str) -> AskRow:
    with read_transaction(db_uri=db_uri) as db:
        return db.exec(select(AskRow).where(AskRow.launch_session_id == session_id)).one()


def _stored_go(db_uri: str, ask_id: str) -> GoStart:
    """The go on ``ask_id`` as the store holds it."""
    with read_transaction(db_uri=db_uri) as db:
        go = GoPick.model_validate(db.get(AskRow, ask_id).go_pick)
    return GoStart(mode=go.mode, permission_mode=go.permission_mode, ask_first=go.ask_first)


def _go_check(db_uri: str, ask_id: str, checked) -> GoCheck:
    """The go check's answer ``checked``, and the reason the go's card opened again with."""
    with read_transaction(db_uri=db_uri) as db:
        card = db.get(AskRow, ask_id)
        reopened = card.launch_failure_reason if card.state == "open" else None
    return GoCheck(status=checked.status_code,
                   detail=None if checked.status_code == 200 else checked.json()["detail"], reopened=reopened)


async def _codex_held_go(client, db_uri: str, project_id: str, cell: CodexHeldGoCell) -> ModeOutcome:
    """A Start box click of Start work on a Codex harness, its folders for the engine, the switches on the work item's
    page, then the go check."""
    request = {"request_id": str(uuid4()), "project_id": project_id, "work_kind": "feature",
               "text": "Fix the flaky login test", "memory_level": None, "mode": cell.pill,
               "pick": {"harness": cell.harness, "model": None, "effort": None, "ultracode": False}}
    posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=request)
    assert posted.status_code == 201, posted.text
    item_id, ask_id = posted.json()["id"], posted.json()["proposal_ask_id"]
    if cell.recorded == "older_ask_first_off":
        with write_transaction(db_uri=db_uri) as db:
            go = db.get(AskRow, ask_id)
            go.go_pick = {**go.go_pick, "ask_first": False}
    session_id = str(uuid4())
    if cell.harness == "codex_engine":
        prepared = await client.post("/api/v1/factory/worktrees", headers=WINDOW, json={
            "work_item_id": item_id, "session_id": session_id, "flow_agent": "start_work", "env": {},
        })
        assert prepared.status_code == 200, prepared.text
    if cell.switch != "none":
        _switch(db_uri, item_id, _other(cell.pill))
    if cell.switch == "other_and_back":
        _switch(db_uri, item_id, cell.pill)
    checked = await client.post(GO_CHECK_PATH, headers=DESKTOP, json={
        "ask_id": ask_id, "session_id": session_id, "telemetry": "cowork", "harness_version": None,
        "harness": cell.harness,
    })
    outcome = ModeOutcome(cell=cell, check=_go_check(db_uri, ask_id, checked))
    if checked.status_code != 200:
        return outcome
    return outcome.model_copy(update={"go": _go_start(checked.json()), "kept": _stored_go(db_uri, ask_id)})


async def _held_go(client, db_uri: str, project_id: str, cell: HeldGoCell) -> ModeOutcome:
    """A Start box click, the switches on the work item's page, then the go check."""
    request = {"request_id": str(uuid4()), "project_id": project_id, "work_kind": "small_fix",
               "text": "Fix the flaky login test", "pick": _claude_pick(model=cell.model, ask_first=cell.ask_first),
               "memory_level": None, "mode": cell.pill}
    posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=request)
    assert posted.status_code == 201, posted.text
    receipt = posted.json()
    if cell.switch != "none":
        _switch(db_uri, receipt["id"], _other(cell.pill))
    if cell.switch == "other_and_back":
        _switch(db_uri, receipt["id"], cell.pill)
    checked = await check(client, session_id=str(uuid4()), ask_id=receipt["proposal_ask_id"])
    return ModeOutcome(
        cell=cell, go=_go_start(checked.json()) if checked.status_code == 200 else None,
        check=_go_check(db_uri, receipt["proposal_ask_id"], checked),
    )


async def _shown_mode(client, add_project, cell: ShownModeCell, at: int) -> ModeOutcome:
    """A pick in one Start box, then another box's Start with no pick that sends the mode it showed, read back through
    the launch's go check when it starts."""
    project_id = add_project(name=f"shown-{at}")
    if cell.picked is not None:
        await _click(client, project_id=project_id, kind=cell.kind, pill=cell.picked, ask_first=False)
    request = {"request_id": str(uuid4()), "project_id": project_id, "work_kind": cell.kind,
               "text": "Fix the flaky login test", "pick": PICK, "memory_level": None, "shown_mode": cell.shown}
    posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=request)
    if posted.status_code == 409:
        refusal = StartRefusal.model_validate(posted.json())
        return ModeOutcome(cell=cell, start=StartAnswer(status=409, reason=refusal.reason, mode=refusal.mode))
    if posted.status_code != 201:
        return ModeOutcome(cell=cell, start=StartAnswer(status=posted.status_code))
    launched = await check(client, session_id=str(uuid4()), ask_id=posted.json()["proposal_ask_id"])
    assert launched.status_code == 200, launched.text
    return ModeOutcome(cell=cell, start=StartAnswer(status=201), go=_go_start(launched.json()))


async def _coordinator_replacement(
    client, store: Store, add_project, cell: CoordinatorCell | CodexCoordinatorCell, at: int,
) -> ModeOutcome:
    """The coordinator of a project of its own, replaced through its reviewed note, then the replacement's go
    check."""
    codex = isinstance(cell, CodexCoordinatorCell)
    project_id = add_project(name=f"{cell.group}-{at}")
    project = replace(store, project_id=project_id)
    body = await accepted_replacement(client, project, codex=codex)
    previous = _launch_go(store.db_uri, body["target_session_id"])
    if cell.previous != "as_recorded":
        # A Codex go never records a permission mode.
        older = ({"ask_first": cell.previous == "older_ask_first_on"} if codex
                 else OLDER_GOS[cell.previous].model_dump())
        with write_transaction(db_uri=store.db_uri) as db:
            db.get(AskRow, previous.ask_id).go_pick = {**previous.go_pick, **older}
    opened = await post_review(client, body)
    assert opened.status_code == 200, opened.text
    ask_id = opened.json()["ask_id"]
    checked = await (codex_check if codex else check)(client, session_id=str(uuid4()), ask_id=ask_id)
    assert checked.status_code == 200, checked.text
    return ModeOutcome(cell=cell, go=_go_start(checked.json()), kept=_stored_go(store.db_uri, ask_id))


async def capture(*, client, home, add_project, store: Store, commit: str,
                  groups: Collection[str] = GROUPS) -> ModeCapture:
    """The outcome of every cell of ``groups`` at the code this process imports, under ``commit``'s name. ``store``'s
    project holds the repository a writer's worktrees come from; each other group makes the projects it needs with
    ``add_project``. The caller stands in for Code mode's task creation, which ``codex_held_go`` reaches on the engine
    (``launch_routes.engine_task_creator``)."""
    outcomes: list[ModeOutcome] = []
    wanted = [cell for cell in CELLS if cell.group in groups]
    of = {group: [cell for cell in wanted if cell.group == group] for group in GROUPS}
    # The groups that go through the routes run first, before ``plan_chain`` adds its work items, since several
    # routes read every open ask of the owner.
    async with client:
        for at, cell in enumerate(of["first_start"]):
            outcomes.append(await _first_start(client, add_project, cell, at))
        projects = {name: add_project(name=name) for name in ("alpha", "beta")}
        for cell in of["project_run"]:
            outcomes.append(await _project_run(client, projects, cell))
        for at, cell in enumerate(of["restore"]):
            outcomes.append(await _restore(client, home, store.project_id, cell, at))
        held = add_project(name="held")
        for cell in of["held_go"]:
            outcomes.append(await _held_go(client, home.db_uri, held, cell))
        for at, cell in enumerate(of["shown_mode"]):
            outcomes.append(await _shown_mode(client, add_project, cell, at))
        for at, cell in enumerate(of["coordinator_replacement"]):
            outcomes.append(await _coordinator_replacement(client, store, add_project, cell, at))
        codex_held = add_project(name="codex-held")
        for cell in of["codex_held_go"]:
            outcomes.append(await _codex_held_go(client, home.db_uri, codex_held, cell))
        for at, cell in enumerate(of["codex_coordinator"]):
            outcomes.append(await _coordinator_replacement(client, store, add_project, cell, at))
    outcomes += [_later_go(cell) for cell in of["later_go"]]
    outcomes += _plan_gos(of["plan_go"])
    chain = add_project(name="chain")
    outcomes += [_plan_chain(home, chain, cell) for cell in of["plan_chain"]]
    order = {cell: at for at, cell in enumerate(CELLS)}
    outcomes.sort(key=lambda outcome: order[outcome.cell])
    assert [outcome.cell for outcome in outcomes] == wanted
    return ModeCapture(commit=commit, tree=Path(cowork.__path__[0]).parent.name, outcomes=outcomes)
