"""An artifact card: what the artifacts list, an inline chat card and a live
app copy send for one artifact folder. cowork.services.artifacts
._prepare_artifact_card builds it.

Fields are declared in the order the card's keys go out, and the card
serializes only the fields that were set, however it is dumped (`to_json`,
`model_dump`, FastAPI). So a key a card leaves out (the access password and
emails in org mode, `draftUrl` without a primary, `capabilities` on an
inline card) stays out.

Each default is the value a consumer reading the card takes for a missing key.
"""
from __future__ import annotations

from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    model_serializer,
)
from pydantic.alias_generators import to_camel

from cowork.models.artifact_owner_choice import AccessMode


class ArtifactCard(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, validate_assignment=True)

    id: str
    slug: str
    title: str
    description: str
    type: str
    kind: str
    ext: str
    updated: str
    mtime: int
    live: bool
    bg: str
    file_count: int
    folder: str
    path: str
    primary: str | None
    # "inline" or "widget" for an artifact the chat reply shows live
    # (metadata.json `display`, artifact_metadata.INLINE_DISPLAYS); set only
    # then, so other cards carry no key.
    display: str | None = None
    # True for a slide deck (metadata.json `presentation`); set only then.
    presentation: bool | None = None
    # On an inline or widget card, the primary's revision the card shows: the head
    # revision while it still matches the file. Set only then.
    revision_id: str | None = None
    project_id: str | None
    project_name: str
    origin_conversation_id: str
    published_url: str = ""
    modified: bool = False
    # The access fields, in ArtifactAccessView's order and types, less
    # ``roles``: a card is read from .published.json, which keeps none (only
    # GET .../access reads them, from MindsHub's rule).
    access_emails: list[str] | None = Field(default_factory=list)
    org_allowed: bool | None = False
    owner_only: bool | None = False
    allowed_team_ids: list[str] | None = Field(default_factory=list)
    allowed_user_ids: list[str] | None = Field(default_factory=list)
    access_mode: AccessMode = AccessMode.PUBLIC
    access_protected: bool = False
    access_password: str = ""
    artifact_key: str = ""
    report_id: str = ""
    serve_url: str
    draft_url: str = ""
    capabilities: dict | None = None
    received_from: dict | None = None
    # A doc (cowork.docs) only: "doc", and the rendered page it is shared as.
    format: str | None = None
    html_path: str | None = None

    @model_serializer(mode="wrap")
    def _set_fields_only(
        self, handler: SerializerFunctionWrapHandler, info: SerializationInfo
    ) -> dict[str, Any]:
        data = handler(self)
        fields = type(self).model_fields
        kept = {
            (fields[name].alias or name) if info.by_alias else name
            for name in self.model_fields_set
        }
        return {key: value for key, value in data.items() if key in kept}

    def to_json(self) -> dict[str, Any]:
        return self.model_dump(mode="json", by_alias=True)
