"""Desktop contracts for publishing one Library page to its selected Linear container."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, PositiveInt

from cowork.factory.linear_library_provider import LibraryLinearIdentity, LibraryLinearTarget


class PageSyncTarget(LibraryLinearIdentity):
    owner_user_id: str
    page_id: str
    project_id: str
    connection: str
    team: str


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
