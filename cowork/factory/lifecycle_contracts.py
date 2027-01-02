"""Window requests and the findings confirmed before a work item closes."""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from cowork.factory.ask_records import DraftPr
from cowork.factory.linear_contracts import LinearWriteKind
from cowork.factory.work_item_contracts import CloseHandoff, WorkItem


Action = Literal["done", "drop", "reopen"]
#: The stop a Close dialog offers a running launch. ``graceful`` is Stop: the agent writes its note, then stops.
StopCapability = Literal["graceful"]
#: Why a close lists an agent: it still has work of its own, or an ask of its own holds it for the person.
AgentDoing = Literal["working", "needs_you"]
#: Why Close could not compare a local branch with its remote: ``remote_unreachable`` when the remote did not list its
#: branches, ``fetch_failed`` when it listed commits this clone lacks and their fetch failed. The branch then counts as
#: unpushed, and its commit count is against the clone's own remote-tracking refs for that remote.
CompareError = Literal["remote_unreachable", "fetch_failed"]


class PendingCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reason: Literal["merge", "cleanup"]
    changed_seq: int = Field(ge=0)


class Confirmation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    operation_id: str | None = Field(default=None, min_length=1, max_length=128)
    pending: PendingCheck | None = None
    close_handoff: CloseHandoff | None = None
    replay_only: bool = False
    confirm: bool = False
    confirmation_token: str | None = Field(default=None, max_length=64)
    #: Whether a confirmed Close or Drop keeps each unpushed local branch, and with it the work item's ownership of
    #: it, while it retires the branch's worktree folder. False deletes them. The confirmation token leaves it out.
    keep_branches: bool = True


class BulkChange(Confirmation):
    ids: Annotated[list[str], Field(min_length=1)]
    action: Literal["done", "drop"]
    value: None = None

    @field_validator("ids")
    @classmethod
    def distinct(cls, ids: list[str]) -> list[str]:
        if len(set(ids)) != len(ids):
            raise ValueError("A work item may be selected only once")
        return ids


class GroupUndo(BaseModel):
    model_config = ConfigDict(extra="forbid")
    undo_token: str = Field(min_length=1, max_length=64)


class OpenAsk(BaseModel):
    work_item_id: str
    ask_id: str
    #: The agent that asks, so the close dialog names an agent and its own ask once. None on an ask of no agent.
    session_id: str | None = None
    summary: str
    #: A draft PR ask's push and PR, for the close dialog to word its question in the window's language; left off
    #: every other ask.
    draft_pr: DraftPr | None = Field(default=None, exclude_if=lambda value: value is None)
    #: What a Linear ask writes, for the close dialog to word it in the window's language; left off every other ask.
    linear_kind: LinearWriteKind | None = Field(default=None, exclude_if=lambda value: value is None)
    #: A Claude Code agent's own question's texts, for the close dialog to name it as its card does; left off every
    #: other ask (``hook_question_texts``).
    question_texts: list[str] | None = Field(default=None, exclude_if=lambda value: value is None)


class RunningAgent(BaseModel):
    stop_capability: StopCapability | None
    launch_seq: int | None
    work_item_id: str
    session_id: str
    name: str
    harness: str
    #: Read with the answer, so the confirmation token leaves it out.
    doing: AgentDoing


class LocalFile(BaseModel):
    work_item_id: str
    repo: str
    branch: str
    path: str


class SessionFiles(BaseModel):
    """What the end of one of the work item's sub-sessions loses with its folders: the files no commit holds. Its commits
    are kept. Mirrored by ``SessionFiles`` in cowork's src/renderer/cowork/factory/inbox/workItemLifecycle.ts."""

    work_item_id: str
    session_id: str
    #: The number in its name: 2 for Session 2.
    number: int
    #: At most ``worktrees.UNCOMMITTED_FILES_MAX`` paths. With several folders each starts with its repository's name.
    files: list[str]
    count: int
    #: The folders Cowork could not read, by name, so what their end loses is unknown.
    unread_folders: list[str]


class LocalBranch(BaseModel):
    work_item_id: str
    repo: str
    branch: str
    #: The branch's commits the remote lacks. With ``compare_error``, the ones the clone's remote-tracking refs for
    #: that remote lack.
    commits: int
    compare_error: CompareError | None = None


class MissingCheckout(BaseModel):
    """A deleted project's repository whose checkout Cowork can't check. A confirmed Close or Drop retires the
    branch's records and removes nothing from disk. Mirrored by ``MissingCheckout`` in cowork's
    src/renderer/cowork/factory/inbox/workItemLifecycle.ts."""

    work_item_id: str
    repo: str
    branch: str
    #: Where the checkout last was, or None when no record names it.
    path: str | None
    #: The Factory worktree folder that stays on disk, or None when none is there.
    folder: str | None


class Unavailable(BaseModel):
    work_item_id: str
    reason: str


class LifecycleResult(BaseModel):
    kind: Literal["transition", "cleanup", "stale"] = "transition"
    closed: bool = False
    dropped: bool = False
    needs_confirm: bool = False
    confirmation_token: str | None = None
    undo_token: str | None = None
    #: When the Undo of a close that offers one stops keeping the work item's folders: the background removal takes
    #: them from then on (``work_item_close_ends.undo_toast_ends``). ``showUndo`` in cowork's
    #: src/renderer/cowork/factory/inbox/WorkItemLifecycleHost.tsx closes the Undo toast a second before it, so an
    #: Undo the toast offers always finds every folder. None when the answer offers no Undo.
    undo_until: datetime | None = None
    results: list[WorkItem] = Field(default_factory=list)
    open_asks: list[OpenAsk] = Field(default_factory=list)
    running_agents: list[RunningAgent] = Field(default_factory=list)
    uncommitted_files: list[LocalFile] = Field(default_factory=list)
    session_files: list[SessionFiles] = Field(default_factory=list)
    unpushed_branches: list[LocalBranch] = Field(default_factory=list)
    missing_checkouts: list[MissingCheckout] = Field(default_factory=list)
    unavailable: list[Unavailable] = Field(default_factory=list)
