"""Window requests and the findings confirmed before a work item closes."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from cowork.factory.ask_records import DraftPr
from cowork.factory.linear_contracts import LinearWriteKind
from cowork.factory.work_item_contracts import WorkItem


Action = Literal["done", "drop", "reopen"]
#: The stop a Close dialog offers a running launch. ``graceful`` is Stop: the agent writes its note, then stops.
StopCapability = Literal["graceful"]


class PendingCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reason: Literal["merge", "cleanup"]
    changed_seq: int = Field(ge=0)


class Confirmation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    operation_id: str | None = Field(default=None, min_length=1, max_length=128)
    pending: PendingCheck | None = None
    replay_only: bool = False
    confirm: bool = False
    confirmation_token: str | None = Field(default=None, max_length=64)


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


class LocalFile(BaseModel):
    work_item_id: str
    repo: str
    branch: str
    path: str


class LocalBranch(BaseModel):
    work_item_id: str
    repo: str
    branch: str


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
    results: list[WorkItem] = Field(default_factory=list)
    open_asks: list[OpenAsk] = Field(default_factory=list)
    running_agents: list[RunningAgent] = Field(default_factory=list)
    uncommitted_files: list[LocalFile] = Field(default_factory=list)
    unpushed_branches: list[LocalBranch] = Field(default_factory=list)
    unavailable: list[Unavailable] = Field(default_factory=list)
