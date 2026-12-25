"""Desktop contracts for publishing one Library page to its selected Linear container."""

from datetime import datetime
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, PositiveInt

from cowork.factory.linear_library_provider import LibraryLinearIdentity, LibraryLinearTarget


class PageSyncTarget(LibraryLinearIdentity):
    owner_user_id: str
    page_id: str
    project_id: str
    connection: str
    team: str

    def is_same_place(self, other: "PageSyncTarget") -> bool:
        """Whether both name one place. A ticket or project keeps its place when someone renames it in Linear."""
        names = {"label", "url"}
        return self.model_dump(exclude=names) == other.model_dump(exclude=names)


class ApprovedUpload(BaseModel):
    """What the person approved for a page's first transfer. ``digest`` covers the text and every image's bytes."""

    version: PositiveInt
    title: str
    digest: str
    #: The versions earlier approvals sent without an answer. Linear may still show one later, under the same id.
    unanswered: list[PositiveInt] = []
    #: Tells which of a page's stopped destinations it had last. None for an approval stored before this field.
    approved_at: AwareDatetime | None = None

    def covers(self, *, version: int, title: str, digest: str) -> bool:
        return (self.version, self.title, self.digest) == (version, title, digest)


class SyncProgress(BaseModel):
    page_id: str
    state: Literal["local", "needs_consent", "stopped", "pending", "synced", "conflict", "unavailable"]
    document_url: str | None = None
    last_synced_at: datetime | None = None
    error: str | None = None
    common_version: int | None = None
    conflict_version: int | None = None


class LibrarySyncState(SyncProgress):
    destination: PageSyncTarget | None = None
    #: The image ``error`` names, by its Library path or by the address the page writes.
    error_image: str | None = None
    #: Whether the conflict only asks which of Linear's links are the page's images. Nobody edited the page here.
    conflict_images: bool = False


class PageTargets(BaseModel):
    targets: list[LibraryLinearTarget]


class TargetChoice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["issue", "project"]
    ref: str


class UploadPreview(BaseModel):
    page_id: str
    title: str
    version: PositiveInt
    image_count: int
    image_names: list[str]
    image_digest: str
    #: The HTML comments the reader hides, which go to Linear with the text.
    hidden_comments: int
    destination: PageSyncTarget


class UploadConfirmation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    preview: UploadPreview


class PageResolution(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["apply", "discard"]
    destination: PageSyncTarget
    conflict_version: PositiveInt
    common_version: PositiveInt
