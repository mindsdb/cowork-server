"""Record the go on a next-agent ask: the pick the user clicked Start on.

``record_go`` is the one writer of a go. The Start box records Start work's
go with it, and the next-agent ask records each later agent's. It settles the
ask as answered with the decision ``start`` and stores the clicked pick and
start line beside the answer, in one write with its ``ask.answered`` event.
The go check (``cowork.factory.launches``) later reads that go and lets one
launch use it.
"""

from datetime import UTC, datetime
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from sqlmodel import Session, select

from cowork.coding.contracts import PermissionMode
from cowork.factory.ask_broker import settle_in_transaction
from cowork.factory.ask_records import CODEX_HARNESSES, Ask, Harness, ask_from_row, harness_offers
from cowork.factory.contract import CLAUDE_MODEL_ALIASES, ModelId, PermissionModeFlag
from cowork.factory.events import Effort, HarnessPick, MemoryLevel
from cowork.factory.model_menu import model_menu_in_transaction, resolve_claude_alias
from cowork.factory.models import AskRow
from cowork.factory.notifier import notifier_for
from cowork.factory.permission_contracts import engine_mode
from cowork.factory.permission_setting import claude_mindshub_skips_asks, project_permission_mode
from cowork.factory.suggested_picks import runs_on_mindshub
from cowork.factory.work_item_contracts import NO_CODE_AGENTS, FlowAgent, WorkItemMode
from cowork.factory.write_path import write_transaction
from cowork.harnesses.anton_harness.settings import anton_write_approval

GoBy = Literal["click", "auto"]

#: The decision a go records on its next-agent ask.
GO_DECISION = "start"


class GoPick(BaseModel):
    """The picks the user clicked Start on, which may differ from the ask's proposal."""

    # A pick handed in as a model is validated again, so one built with
    # ``model_construct`` can't skip the checks.
    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    flow_agent: FlowAgent
    harness: Harness
    #: Claude Code only: "Claude · your sign-in" or "Claude · MindsHub".
    launch_mode: Literal["own_login", "mindshub"] | None = None
    model: ModelId | None = None
    effort: Effort | None = None
    ultracode: bool = False
    #: The work item's mode when the go was recorded. The go never changes it. A coordinator holds no work item, so
    #: the launch of its Claude Code go sets this, ``permission_mode`` and ``ask_first``
    #: (``launches.coordinator_go_pick``).
    mode: WorkItemMode
    #: A permission pick for this agent only; None keeps the user's own Claude Code setting.
    permission_mode: PermissionModeFlag | None = None
    # Both permission fields are left out at their defaults, so a go stored here keeps the keys an earlier
    # sidecar's pick accepts, and a held go still launches after a rollback.
    #: Ask in the Inbox, which a Claude Code go takes from its work item's Mode (``first_start.claude_permission``)
    #: and every Codex go sets (``codex_asks_first``). Claude Code then starts with ``permission_mode`` ``default``, a
    #: Codex tab with its Codex recommendation, and a Codex engine agent that writes code runs ``supervised`` after
    #: its plan go, or ``read_only`` on a Read only Project, unless the person picked another mode in its Chat.
    ask_first: bool = Field(default=False, exclude_if=lambda value: not value)
    #: Codex engine only: the Code Project's mode as the next-agent ask carried it for the agent, and the window sent
    #: it back. The go holds while its Code Project is still Read only, or still isn't (``engine_go_holds``).
    engine_permission_mode: PermissionMode | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _permission_fits_the_harness(self) -> Self:
        if self.engine_permission_mode is not None and self.harness != "codex_engine":
            raise ValueError("the engine permission mode is a Codex engine setting")
        if self.ask_first and self.harness == "claude_code" and self.permission_mode != "default":
            raise ValueError("Ask in the Inbox starts Claude Code in its default permission mode")
        if self.harness == "anton" and (self.launch_mode is not None or self.permission_mode or self.ultracode):
            raise ValueError("Anton takes no Claude launch mode, permission flag or Ultracode")
        # A Codex tab passes Codex's own flags: Ask in the Inbox picks its Codex recommendation in desktop main.
        if self.harness == "codex_tab" and (
            self.launch_mode is not None or self.permission_mode is not None or self.ultracode
            or not harness_offers(harness="codex_tab", effort=self.effort)
        ):
            raise ValueError("a Codex tab takes a Codex effort and no launch mode, Claude permission flag or Ultracode")
        return self


class GoNotRecorded(Exception):
    """Base of the reasons ``record_go`` records nothing."""


class GoAskNotFound(GoNotRecorded, LookupError):
    """No ask has this id."""


class GoAskNotNextAgent(GoNotRecorded, ValueError):
    """Only a next-agent ask takes a go."""


def codex_asks_first(*, pick: GoPick) -> GoPick:
    """``pick`` as a go launches it: a Codex pick with Ask in the Inbox, whatever the window sent or an older build
    recorded, and any other harness's pick as it is. Auto starts a Codex agent as Manual does."""
    return pick.model_copy(update={"ask_first": True}) if pick.harness in CODEX_HARNESSES else pick


def launch_go(*, session: Session, session_id: str) -> AskRow | None:
    """The go that launched the session, which every relaunch of it keeps."""
    return session.exec(select(AskRow).where(AskRow.launch_session_id == session_id)).first()


def recorded_pick(*, go: AskRow | None) -> GoPick | None:
    """The pick ``go`` recorded for its agent, or None with no go or no pick."""
    return GoPick.model_validate(go.go_pick) if go is not None and go.go_pick is not None else None


def go_asked_first(*, go: AskRow | None) -> bool:
    """Whether ``go`` picked Ask in the Inbox for its agent."""
    pick = recorded_pick(go=go)
    return pick is not None and pick.ask_first


class GoAskClosed(GoNotRecorded, ValueError):
    """The ask is no longer open: answered, a go recorded already, withdrawn or expired."""


class GoPickInvalid(GoNotRecorded, ValueError):
    """The pick or the start line fails its checks. The message never repeats the input."""


class CodexStartLineShell(GoPickInvalid):
    """A Codex tab's start line opens with ``!`` (``codex_shell_line``), which Codex runs as a shell command."""


class GoPermissionChanged(GoNotRecorded, ValueError):
    """The ask of a Codex engine agent that writes code opened on a Read only Code Project that no longer is one, or
    on another that now is, or the Project no longer exists (``engine_go_holds``)."""


class AutoGoNeedsClick(GoNotRecorded, ValueError):
    """Auto records a go only for an agent that runs on MindsHub and asks before it writes.

    A start on the user's own sign-in or key (Claude · your sign-in, a Codex
    tab, Anton on the user's own provider key) waits for the user's click:
    Cowork never starts an agent on a personal login by itself
    (``auto_may_start``). So does a start whose agent could write without
    asking (``auto_needs_click``).
    """


def auto_needs_click(*, project_id: str, pick: GoPick) -> bool:
    """Whether Auto's go on ``pick`` waits on the user's click because its agent could write without asking:
    Claude · MindsHub while the hosted Claude setting or the permission pick skips asks, or the setting can't be
    read, and any Anton agent while Anton's write approval doesn't hold every write or can't be read
    (``AntonWriteApproval.holds_every_write``). An Anton agent that writes no code can still run a cell that
    changes connected data or a file, so it needs write approval too."""
    if pick.harness == "anton":
        approval = anton_write_approval()
        return approval is None or not approval.holds_every_write
    return (pick.harness == "claude_code" and pick.launch_mode == "mindshub"
            and (pick.permission_mode in ("bypassPermissions", "dontAsk")
                 or claude_mindshub_skips_asks(project_id=project_id) is not False))


def auto_may_start(*, session: Session, pick: GoPick) -> bool:
    """Whether Auto may start this pick without the user's click: only an agent that runs on MindsHub, read in the
    caller's transaction (``runs_on_mindshub``)."""
    return runs_on_mindshub(session=session, harness=pick.harness, launch_mode=pick.launch_mode)


def binds_project_mode(*, pick: GoPick) -> bool:
    """Whether the go holds only while its Code Project stays Read only, or stays not Read only, as its ask showed
    (``engine_go_holds``): a Codex engine agent that writes code, on a pick that names the Project's mode."""
    return (pick.harness == "codex_engine" and pick.flow_agent not in NO_CODE_AGENTS
            and pick.engine_permission_mode is not None)


def engine_task_mode(*, pick: GoPick, project_mode: PermissionMode | None, may_write: bool = True) -> PermissionMode:
    """The permission mode a Codex engine agent's task is made with, by ``engine_mode`` from its Code Project's mode
    at the launch, so a writer's Chat shows the mode its build takes: a pick from the Start box names no Project mode.
    A writer plans in it, held to reading by its task mode, and its plan's go sets the mode it builds in
    (``engine_build_mode``). With no ``project_mode``, the Project is gone, and making the task fails."""
    return engine_mode(
        flow_agent=pick.flow_agent, project_mode=project_mode or PermissionMode.supervised, ask_first=pick.ask_first,
        may_write=may_write,
    )


def engine_build_mode(*, session: Session, project_id: str, flow_agent: FlowAgent) -> PermissionMode | None:
    """The permission mode a Codex engine writer builds in from its plan's go when the person picked none in its Chat
    (``CodingSession.picked_permission_mode``): Ask for approval, or Read only on a Read only Project, in Manual and in
    Auto. It reads the Code Project's mode as it stands in the caller's transaction, as the go's build turn is sent,
    since the Project can change while the agent plans. None when the Project no longer exists."""
    project_mode = project_permission_mode(session=session, project_id=project_id)
    if project_mode is None:
        return None
    return engine_mode(flow_agent=flow_agent, project_mode=project_mode, ask_first=True)


def engine_go_holds(*, session: Session, project_id: str, pick: GoPick) -> bool:
    """Whether the Code Project is still Read only, or still isn't, as a go's ask opened on it.

    Only a go that binds the Project's mode (``binds_project_mode``) depends on it, and only on whether that mode is
    Read only: the task runs read only on such a Project, and in Ask for approval on any other. The Project is read in
    the caller's transaction, and one that no longer exists holds no go.
    """
    if not binds_project_mode(pick=pick):
        return True
    project_mode = project_permission_mode(session=session, project_id=project_id)
    read_only = PermissionMode.read_only
    return project_mode is not None and (project_mode == read_only) == (pick.engine_permission_mode == read_only)


def _valid_pick(*, pick: GoPick) -> GoPick:
    try:
        return GoPick.model_validate(pick)
    except ValidationError:
        raise GoPickInvalid("the pick fails its checks") from None


# Mirrors the hosted Claude launcher's command and argv flag words in
# the cowork repository's src/shared/factory-start-line.ts.
_CLAUDE_RESERVED_LINES = frozenset("""
    agents attach auth auto-mode doctor gateway import install logs mcp plugin plugins purge respawn rm setup-token
    stop kill ultrareview update upgrade remote-control rc remote-control-only-plugins sandbox import-conversations
    edit-hook project workspace-trust worktree-hook edit-permission-rules edit-memory-settings edit-skill-overrides
    edit-sandbox-settings edit-chrome-settings design-login help daemon remote sync bridge self-hosted-runner
    self-hosted-agent-proxy --ignore-persisted-trust --hard-fail --agent-teams
""".split())
# ECMAScript String.trim() includes the byte-order mark.
_ECMASCRIPT_WHITESPACE = (
    "\t\n\v\f\r \u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006"
    "\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
)


def claude_command_line(*, start_line: str) -> bool:
    """Whether Claude Code reads the start line as a command or flag of its own rather than as a prompt."""
    trimmed = start_line.strip(_ECMASCRIPT_WHITESPACE)
    return not trimmed or trimmed in _CLAUDE_RESERVED_LINES


#: The 422 ``detail`` of a Codex tab's start line that ``codex_shell_line`` refuses, at the go and at a hand-off's
#: Start. Desktop main refuses the same line before it sends the go, in cowork's src/shared/factory-start-line.ts.
CODEX_START_LINE_SHELL = "codex_start_line_shell"


def codex_shell_line(*, start_line: str) -> bool:
    """Whether Codex runs ``start_line`` as a shell command rather than sending it to the model: Codex 0.175.0's
    composer runs a first prompt that opens with ``!`` that way. Leading whitespace is skipped as ECMAScript's
    ``trimStart()`` skips it, so the line desktop main refuses is the line refused here."""
    return start_line.lstrip(_ECMASCRIPT_WHITESPACE).startswith("!")


def valid_start_line(*, start_line: str) -> str:
    """The start line, refused with ``GoPickInvalid`` when it is blank or not well-formed text."""
    if not start_line.strip():
        raise GoPickInvalid("a go needs a start line")
    if "\x00" in start_line:
        # Desktop main refuses to launch a line with a NUL.
        raise GoPickInvalid("the start line is not well-formed text")
    try:
        # A lone surrogate from a JSON body can't be written back as UTF-8.
        start_line.encode("utf-8")
    except UnicodeEncodeError:
        raise GoPickInvalid("the start line is not well-formed text") from None
    return start_line


def record_go(*, db_uri: str, ask_id: str, pick: GoPick, start_line: str, go_by: GoBy) -> Ask:
    """Record the go on an open next-agent ask and answer the ask with ``start``.

    ``go_by`` is ``click`` for the user's Start (with the window's proof) and
    ``auto`` for Auto's start on the user's standing go. Raises a
    ``GoNotRecorded`` subclass, having written nothing, for an unknown ask,
    an ask of another kind, an ask that isn't open, a pick or start line that
    fails its checks, an Auto go on the user's own sign-in, and a Codex
    engine pick whose Code Project turned to or from Read only since the ask
    showed its mode.
    """
    with write_transaction(db_uri=db_uri) as db:
        recorded = record_go_in_transaction(db=db, ask_id=ask_id, pick=pick, start_line=start_line, go_by=go_by)
    notifier_for(db_uri=db_uri).publish()
    return recorded


def record_go_in_transaction(
    *, db: Session, ask_id: str, pick: GoPick, start_line: str, go_by: GoBy, memory_level: MemoryLevel | None = None,
) -> Ask:
    """Record and settle the go inside the caller's write, which notifies on commit."""
    pick = _valid_pick(pick=pick)
    start_line = valid_start_line(start_line=start_line)
    if pick.harness == "codex_tab" and codex_shell_line(start_line=start_line):
        raise CodexStartLineShell("Codex would run the start line as a shell command")
    if go_by not in ("click", "auto"):
        raise GoPickInvalid("unknown go origin")
    if go_by == "auto" and not auto_may_start(session=db, pick=pick):
        raise AutoGoNeedsClick("Auto never starts an agent on the user's own sign-in or provider key")
    row = db.get(AskRow, ask_id)
    if row is None:
        raise GoAskNotFound("no ask has this id")
    if row.kind != "next_agent":
        raise GoAskNotNextAgent("only a next-agent ask takes a go")
    # The broker's own test for an ask the window can still answer.
    if row.state != "open" or row.sent_at is not None:
        raise GoAskClosed("the ask is not open")
    if go_by == "auto" and auto_needs_click(project_id=row.project_id, pick=pick):
        raise AutoGoNeedsClick("go_auto_skips_asks")
    if not engine_go_holds(session=db, project_id=row.project_id, pick=pick):
        raise GoPermissionChanged("the Code Project changed to or from Read only after the ask opened")
    if row.start_opening and pick.harness == "claude_code" and pick.launch_mode == "mindshub":
        # A card can open before its catalog arrives. Save the family resolution at the click, since a
        # later menu change or sidecar restart must not turn that unchanged choice into a user edit.
        prefill = row.start_opening["prefill"]
        alias = row.start_opening.get("model_alias") or prefill.get("model")
        if alias in CLAUDE_MODEL_ALIASES and prefill.get("harness") == "claude_code":
            resolved = resolve_claude_alias(
                menu=model_menu_in_transaction(session=db, owner=row.user_id), launch_mode="mindshub", model=alias,
            )
            row.start_opening = {**row.start_opening, "prefill": {**prefill, "resolved_model": resolved}}
    row.memory_level = memory_level
    row.launch_failure_reason = row.launch_failure_folder = None
    row.go_pick = pick.model_dump(mode="json")
    row.go_start_line = start_line
    # The go check writes the line without Cowork's skills beside the line it rewrites.
    row.go_start_line_without_plugin = None
    row.go_by = go_by
    row.go_recorded_at = datetime.now(UTC)
    settle_in_transaction(
        session=db, row=row, decision=GO_DECISION,
        source="window" if go_by == "click" else "sidecar",
        answered_in="inbox" if go_by == "click" else "auto",
        pick=HarnessPick.model_validate(pick.model_dump()),
    )
    return ask_from_row(row=row)
