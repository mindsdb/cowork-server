"""The user's standards and Claude Code's memory folder, as Settings reads and writes them."""

from typing import Annotated
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints

from cowork.harnesses.memory.registry import StandardSlot

# Mirrored in cowork's src/shared/factory-contract.ts.
FACTORY_STANDARDS_PATH = "/api/v1/factory/standards"
FACTORY_STANDARD_PATH = FACTORY_STANDARDS_PATH + "/{kind}"
FACTORY_MEMORY_FOLDER_PATH = "/api/v1/factory/memory-folder"

#: The source a standard's version records for text the user typed or cleared in Cowork, in place of an imported
#: file's name.
STANDARD_EDITED = "edited"

#: The longest file name a standard's save records as its source.
STANDARD_SOURCE_MAX_CHARS = 255


class Standard(BaseModel):
    """One standard as agents get it: the newest version within ``GUIDANCE_MAX_BYTES``."""

    model_config = ConfigDict(frozen=True)

    kind: StandardSlot
    #: Empty when the user has none, or cleared it.
    text: str
    #: ``text``'s UTF-8 bytes.
    bytes: int
    #: The imported file's name, ``STANDARD_EDITED`` for text typed in Cowork, or None for an edit made outside
    #: Cowork and before any version.
    source_name: str | None
    #: The version ``text`` comes from; None before the first.
    version: int | None
    updated_at: AwareDatetime | None
    #: The file in Cowork's home is over ``GUIDANCE_MAX_BYTES``, as only an edit outside Cowork can make it.
    #: Agents then get ``text``, the newest version within the bound.
    over_cap_on_disk: bool


class StandardWrite(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    #: The imported file's name; None when the user typed the text in Cowork.
    source_name: Annotated[str, StringConstraints(min_length=1, max_length=STANDARD_SOURCE_MAX_CHARS)] | None = None


class MemoryFolders(BaseModel):
    """Claude Code's memory folder: the user's default, the project's own, and the one a launch in the project
    takes. Cowork stores only the path, and never reads or writes inside the folder."""

    model_config = ConfigDict(frozen=True)

    default: str | None
    #: None when no project was asked for, or the project uses the default.
    project: str | None
    #: ``project``, else ``default``.
    effective: str | None


class MemoryFolderWrite(BaseModel):
    model_config = ConfigDict(extra="forbid")

    #: An absolute path; the sidecar stores it normalized.
    path: str = Field(min_length=1)
    #: The project whose own folder this sets; None sets the default.
    project_id: UUID | None = None
