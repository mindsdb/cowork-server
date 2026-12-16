"""Agent inputs and the exact Linear change the window asks its user to approve."""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class LinearRefusal(Exception):
    """A refusal the agent reads, optionally followed by the provider's message."""


class _Fields(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


IssueRef = Annotated[str, Field(min_length=1, max_length=128)]
TicketTitle = Annotated[str, Field(min_length=1, max_length=255)]
Description = Annotated[str, Field(max_length=65_536)]


class LinearCreateInput(_Fields):
    parent: IssueRef | None = None
    part_label: str | None = None
    title: TicketTitle
    description: Description

    @field_validator("title")
    @classmethod
    def _title_has_text(cls, title: str) -> str:
        if not title.strip():
            raise ValueError("Give the ticket a title")
        return title

    @model_validator(mode="after")
    def _identify_part(self) -> Self:
        if (self.parent is None) != (self.part_label is None):
            raise ValueError("A sub-issue needs its parent and part label")
        return self


class DescriptionPatch(_Fields):
    old: Annotated[str, Field(min_length=1, max_length=65_536)]
    new: Description


class RelationEdit(_Fields):
    action: Literal["add", "remove"]
    type: Literal["blocks", "blocked_by", "related"]
    issue: IssueRef


class LinearUpdateInput(_Fields):
    issue: IssueRef
    status: Annotated[str, Field(min_length=1, max_length=255)] | None = None
    description_patch: DescriptionPatch | None = None
    relations: list[RelationEdit] = Field(default_factory=list, max_length=30)

    @model_validator(mode="after")
    def _has_changes(self) -> Self:
        if not (self.status or self.description_patch or self.relations):
            raise ValueError("Specify a status, description patch, or relation change")
        peers = {(edit.issue.casefold(), edit.type) for edit in self.relations}
        if len(peers) != len(self.relations):
            raise ValueError("Specify each relation only once")
        return self


class LinearTicketCard(_Fields):
    kind: Literal["ticket"] = "ticket"
    team: str
    priority: int = Field(ge=0, le=4)
    title: TicketTitle
    description: Description


class LinearPart(_Fields):
    label: str
    title: TicketTitle
    description: Description


class LinearPartsCard(_Fields):
    kind: Literal["sub_issues"] = "sub_issues"
    team: str
    parent: IssueRef
    parts: list[LinearPart] = Field(min_length=1)


class LinearChange(_Fields):
    label: Literal["status", "description", "relation"]
    before: str
    after: str


class LinearUpdateCard(_Fields):
    kind: Literal["update"] = "update"
    team: str
    issue: IssueRef
    changes: list[LinearChange] = Field(min_length=1)


LinearCard = Annotated[LinearTicketCard | LinearPartsCard | LinearUpdateCard, Field(discriminator="kind")]
