"""The permission setting of the agent that a next-agent ask starts, as the ask shows it.

A Codex · MindsHub agent that writes code runs in Ask for approval once its
plan has the go, or read only on a Read only Project, and an agent in
``NO_CODE_AGENTS`` runs read only. A sub-session has no plan of its own: it
starts in Ask for approval when its parent may write, and else runs read only.
``engine_mode`` is the one statement of that
rule, which the go's task and its plan's go read. The ask carries the Code
Project's own mode for a writer, which the window sends back and the go
compares (``go_records.engine_go_holds``).

A Claude Code agent takes its setting from the Claude settings files, some of
them in the folder it works in, so the ask names that folder (``AgentFolder``)
for the desktop to read them.

An Anton agent asks before a write only through Anton's write approval, a
setting of the whole server, so the ask carries it (``AntonWriteApproval``).

These models import no database or service code, so the ask records can
carry them.
"""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, model_validator

from cowork.coding.contracts import PermissionMode
from cowork.factory.work_item_contracts import NO_CODE_AGENTS, FlowAgent

#: The engine modes whose agent sends the Inbox no permission asks, as after the person picks one for it in Chat:
#: under Approve for me (``workspace``), Codex's reviewer agent answers each request to leave the sandbox, and Full
#: access asks nothing.
SKIPS_ASKS_MODES: frozenset[PermissionMode] = frozenset({PermissionMode.workspace, PermissionMode.full_access})


class EnginePermission(BaseModel):
    """A Codex engine agent's permission setting, on the next-agent ask that may start it. Mirrored in
    cowork's src/renderer/cowork/factory/asks/types.ts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: The Code Project's own mode for a writer, which the window sends back as the go's ``engine_permission_mode``;
    #: ``read_only`` for an agent that writes no code. A writer builds in Ask for approval, or read only when this is
    #: ``read_only`` (``go_records.engine_build_mode``), unless the person picks another mode in its Chat.
    engine_mode: PermissionMode
    #: Whether the Inbox would get no permission asks from the agent. Always False, since a writer starts on its way
    #: to Ask for approval whatever its Project's mode. An older window warns on it, and refuses an ask without it.
    skips_asks: bool


#: The values of ANTON_WRITE_APPROVAL_UNCHECKED, as anton's ``anton.core.settings.UncheckedMode`` names them.
UncheckedMode = Literal["all", "own", "off"]


class AntonWriteApproval(BaseModel):
    """How this server's Anton turns hold a write for the person's approval, as anton's own settings read it: the
    settings each turn builds, whose write gate reads them (``anton_harness.settings.anton_write_approval``).
    Mirrored in cowork's src/renderer/cowork/factory/asks/types.ts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: ANTON_WRITE_APPROVAL: whether a cell that writes waits on a card the person approves.
    on: bool
    #: ANTON_WRITE_APPROVAL_UNCHECKED: which cells whose code the write check can't read wait on a card. Only
    #: ``all`` holds each of them, and ``own`` and ``off`` let some writes run with no card. None for an anton
    #: without the setting.
    unchecked: UncheckedMode | None

    @property
    def holds_every_write(self) -> bool:
        """Whether no write of an Anton turn runs without a card the person approves. Auto starts any Anton agent
        only then: every Anton agent can run a cell that writes."""
        return self.on and self.unchecked == "all"


class AgentFolder(BaseModel):
    """The folder a Claude Code agent works in first, on the next-agent ask that may start it. Mirrored in
    cowork's src/renderer/cowork/factory/asks/types.ts.

    It has three forms, and the ask's own null is a fourth meaning:

    - a worktree (``path`` and ``base_ref``): the agent works in a new worktree of the checkout at ``path``,
      made at the commit ``base_ref`` names there, so the repository's shared settings file is the one that
      commit holds, and the checkout holds the local one;
    - a folder in place (``path`` only): the agent works in that folder as it is, uncommitted files included:
      a plain folder of the Project, or the branch's folder that a writer takes over from the writer before it;
    - a private folder (neither): the agent works in an empty folder that holds no settings, so only the
      user's own files apply.

    An ask whose sidecar can't name the folder carries ``agent_folder`` null instead.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: The folder on this computer whose Claude settings apply: a repository's checkout, which the agent's
    #: worktree comes from, or a folder the agent works in as it is. None for a private folder.
    path: str | None
    #: The Git ref in ``path`` that the agent's worktree is made at. The shared settings the agent starts with
    #: are ``.claude/settings.json`` at the commit it names. A full ref name, such as ``refs/heads/<branch>``,
    #: names that ref. A branch name, such as ``main``, resolves as the worktree manager resolves it
    #: (``WorkspaceManager.branch_revision``): ``refs/heads/<name>``, else ``refs/remotes/<name>``, else
    #: ``refs/remotes/origin/<name>``, the first that names a commit. Git's own reading of a bare name tries
    #: ``refs/tags/<name>`` first and never ``refs/remotes/origin/<name>``, so a reader resolves the name that way
    #: before it reads the file.
    #:
    #: For an agent that writes no code, the ref is the work item's branch name once the branch step made it in
    #: that repository, else the base branch's name, as preparing its folders hands them to the worktree manager.
    #: A writer checks out its branch, the work item's or a Build part's own, so its ref is
    #: ``refs/heads/<that branch>``, and a part whose branch doesn't exist yet names
    #: ``refs/heads/<the work item's branch>``, where its new branch starts. Before Build's or Debug's branch
    #: step makes the work item's branch, the ref is the base branch's name. With a remote, the step makes the
    #: branch at the base as it fetches it from that remote at Start, which can be ahead of the checkout's own
    #: base branch. None when the agent works in its folder as it is, or in a private folder.
    base_ref: str | None

    @model_validator(mode="after")
    def _a_ref_names_a_checkout(self) -> Self:
        if self.base_ref is not None and self.path is None:
            raise ValueError("a worktree's base ref belongs to a checkout")
        return self

    @classmethod
    def private(cls) -> Self:
        """The empty private folder an agent with no folder of the Project works in."""
        return cls(path=None, base_ref=None)


def engine_mode(
    *, flow_agent: FlowAgent, project_mode: PermissionMode, ask_first: bool = False, may_write: bool = True,
) -> PermissionMode:
    """The mode a Codex engine agent runs in: ``read_only`` for an agent that writes no code, which reads in
    build mode from its start, for a sub-session that only reads (``may_write``, ``SubSessionLink.may_write``), and
    for a writer on a Read only Project. Any other writer runs ``supervised`` with
    Ask in the Inbox, which every go sets (``go_records.codex_asks_first``), and without it reads as the Code
    Project's own mode, as the ask shows it. So Ask in the Inbox never runs an agent looser than its Project."""
    if flow_agent in NO_CODE_AGENTS or not may_write or project_mode == PermissionMode.read_only:
        return PermissionMode.read_only
    return PermissionMode.supervised if ask_first else project_mode


def engine_permission(*, flow_agent: FlowAgent, project_mode: PermissionMode) -> EnginePermission:
    """The setting a next-agent ask carries for ``flow_agent`` on the Codex engine, in the Code Project's own mode."""
    return EnginePermission(engine_mode=engine_mode(flow_agent=flow_agent, project_mode=project_mode), skips_asks=False)
