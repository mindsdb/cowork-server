"""The user's standards and Claude Code's memory folder, as Settings reads and writes them."""

from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints, model_validator

from cowork.harnesses.memory.registry import StandardSlot

# Mirrored in cowork's src/shared/factory-contract.ts.
FACTORY_STANDARDS_PATH = "/api/v1/factory/standards"
FACTORY_STANDARD_PATH = FACTORY_STANDARDS_PATH + "/{kind}"
FACTORY_MEMORY_FOLDER_PATH = "/api/v1/factory/memory-folder"

#: The longest file name a standard's save records as its source.
STANDARD_SOURCE_MAX_CHARS = 255

#: Where a standard's version came from: an Import or a Re-import; text the user typed or cleared in Cowork, or a
#: Keep or Revert that restored such a version; or an edit made outside Cowork that the watcher recorded. Mirrored in
#: cowork's src/shared/factory-contract.ts as ``STANDARD_SOURCES``.
StandardSource = Literal["imported", "edited", "outside"]

#: A save's 409 detail when Cowork's standards folder is a link or not a folder. A save never writes through it.
#: Mirrored in cowork's src/shared/factory-contract.ts.
STANDARDS_FOLDER_UNUSABLE = "standards_folder_unusable"

#: The 422 detail of a memory folder Cowork refuses. ``invalid_argument``: no absolute folder on this machine, as
#: ``cowork.factory.standards.normalized_memory_folder`` checks, or a folder whose links a link loop keeps from
#: resolving. ``memory_folder_private``: inside Cowork's private storage or holding it.
#: ``memory_folder_overlaps_code``: the folder is, holds or sits inside a registered Project's folder or repository,
#: Factory's worktrees, or another agent's or tool's config folder, such as ``~/.codex``, ``$CODEX_HOME`` or
#: ``~/.agents``; or it is or holds Claude Code's own config folder or that folder's ``projects`` folder, or sits
#: inside the config folder anywhere but strictly inside ``projects``. ``memory_folder_overlaps_library``: the folder
#: is, holds or sits inside any Project's own Library folder in any store on this desktop, which every start lists, so
#: each Markdown file Claude Code wrote there unasked would become a source page every agent in the project reads. The
#: Library folder's Save refuses the same overlap from its side (``library_folder_memory_folder`` in
#: cowork/factory/contract.py). Mirrored in cowork's src/shared/factory-contract.ts as ``MEMORY_FOLDER_REFUSALS``.
MemoryFolderRefusal = Literal[
    "invalid_argument", "memory_folder_private", "memory_folder_overlaps_code", "memory_folder_overlaps_library",
]


class Standard(BaseModel):
    """One standard as agents get it: the newest version within ``GUIDANCE_MAX_BYTES``."""

    model_config = ConfigDict(frozen=True)

    kind: StandardSlot
    #: Empty when the user has none, or cleared it.
    text: str
    #: ``text``'s UTF-8 bytes.
    bytes: int
    #: Where ``version`` came from; None before the first version.
    source: StandardSource | None
    #: The imported file's name when ``source`` is ``imported``; None otherwise.
    source_name: str | None
    #: The version ``text`` comes from; None before the first.
    version: int | None
    updated_at: AwareDatetime | None
    #: The file in Cowork's standards folder is over ``GUIDANCE_MAX_BYTES``, as only an edit outside Cowork can make
    #: it. Agents then get ``text``, the newest version within the bound.
    over_cap_on_disk: bool
    #: The file in Cowork's standards folder is a link or not a regular file, so agents load the last version saved
    #: in Cowork, and the next save replaces it.
    unreadable_on_disk: bool

    @model_validator(mode="after")
    def _source_name_only_when_imported(self) -> Self:
        if (self.source == "imported") != (self.source_name is not None):
            raise ValueError("A standard names its source file exactly when it was imported")
        return self


class StandardWrite(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    #: The imported file's name; None when the user typed the text in Cowork.
    source_name: Annotated[str, StringConstraints(min_length=1, max_length=STANDARD_SOURCE_MAX_CHARS)] | None = None


class StandardTooLargeDetail(BaseModel):
    """The 413's ``detail`` for a save over ``GUIDANCE_MAX_BYTES``, which the sidecar refuses whole. Mirrored in
    cowork's src/shared/factory-contract.ts."""

    model_config = ConfigDict(frozen=True)

    error: Literal["too_large"] = "too_large"
    #: The refused text's UTF-8 bytes.
    bytes: int
    #: ``GUIDANCE_MAX_BYTES``.
    limit: int


class MemoryFolders(BaseModel):
    """Claude Code's memory folder: the user's default and the project's own, as stored, and the one a launch in the
    project takes. Cowork stores only the path, and never reads or writes inside the folder."""

    model_config = ConfigDict(frozen=True)

    default: str | None
    #: None when no project was asked for, or the project uses the default.
    project: str | None
    #: The folder a launch takes: ``project``, else ``default``. None when none is stored, or when Cowork now refuses
    #: the stored one, as it does once a Project registers a repository inside it
    #: (``cowork.factory.standards.effective_memory_folder``).
    effective: str | None


class MemoryFolderWrite(BaseModel):
    model_config = ConfigDict(extra="forbid")

    #: An absolute path; the sidecar stores it normalized, or answers 422 with a ``MemoryFolderRefusal``.
    path: str = Field(min_length=1)
    #: The project whose own folder this sets; None sets the default.
    project_id: UUID | None = None
