"""Requests and receipts for a window's action on selected Library pages."""

from datetime import UTC
from typing import Literal, Self
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

LibraryAction = Literal["mark_read", "remind", "remind_now", "trash"]


class LibraryActionPage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    page_id: str = Field(min_length=1)
    #: The head the window showed: 0 for a page whose text Cowork hasn't read yet.
    head_version: int = Field(ge=0, strict=True)


class LibraryActionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: UUID
    project_id: str = Field(min_length=1)
    action: LibraryAction
    pages: list[LibraryActionPage] = Field(min_length=1)
    until: AwareDatetime | None = None

    @model_validator(mode="after")
    def _check_selection(self) -> Self:
        if (self.until is not None) != (self.action == "remind"):
            raise ValueError("Only Remind me later takes a time, and it requires one")
        if self.until is not None:
            self.until = self.until.astimezone(UTC)
        if len({page.page_id for page in self.pages}) != len(self.pages):
            raise ValueError("A page can appear only once in a selection")
        return self


class LibraryUndoRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_id: str = Field(min_length=1)


class LibraryActionResult(BaseModel):
    action_id: UUID
    changed_page_ids: list[str]
