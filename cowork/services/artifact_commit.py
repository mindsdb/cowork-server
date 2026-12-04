"""Commit what a remote turn staged into the project's shared artifacts root.

The pod writes new artifacts and copies of the ones it changes into the
conversation's staging folder (anton.core.artifacts.staging_contract). This
module decides, per slug, whether the turn's user may write the artifact and
hands the copy to artifact_staging_apply. Only the recorded owner may change
an existing artifact; a new one is claimed for the turn's user before its
folder is made.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

from cowork.db.scoped import TenantScope
from cowork.services.artifact_ownership import artifact_root_for_base, resolve_artifact_owners

CommitStatus = Literal["saved", "unchanged", "refused", "failed"]
RefusalReason = Literal["not_owner", "no_owner", "deleted", "invalid_staging", "invalid_target"]


@dataclass(frozen=True)
class SourceAccess:
    """What the turn's user may do with one artifact of the shared root."""

    level: Literal["owner", "view"]
    owner_id: str | None
    recorded: bool


def effective_source_access(
    session, *, project_id, artifacts_base, slugs: Iterable[str], user_id: str | None
) -> dict[str, SourceAccess]:
    """Owner for the slugs whose attribution row names ``user_id``; View for
    every other slug, one with no row included, as the UI's canEdit. One query
    for all slugs. artifact.manage is not checked here: only a persistent
    workspace stages, and the producer gives one only to a user who has it."""
    wanted = tuple(dict.fromkeys(slugs))
    source = artifact_root_for_base(session, project_id, artifacts_base)
    if source is None:
        return {slug: SourceAccess("view", None, False) for slug in wanted}
    resolved = resolve_artifact_owners(session, source, wanted)
    access: dict[str, SourceAccess] = {}
    for slug in wanted:
        resolution = resolved[slug]
        recorded = resolution.state == "recorded" and resolution.owner_user_id is not None
        owner = str(resolution.owner_user_id) if recorded else None
        mine = recorded and user_id is not None and owner == str(user_id)
        access[slug] = SourceAccess("owner" if mine else "view", owner, recorded)
    return access


@dataclass(frozen=True)
class StagingTurn:
    """The turn whose staging folder a commit reads, and the root it writes."""

    scope: TenantScope
    conversation_id: UUID
    project_id: str
    project_path: Path
    artifacts_base: Path
    user_id: str | None


@dataclass(frozen=True)
class SlugCommit:
    """The outcome of one slug's commit. ``silent`` marks a create the pod
    undid before saving: nothing was saved and nothing is reported.
    ``content_changed`` says the artifact's content differs from the content
    the turn started from (the base), which decides its card and autopublish.
    ``created`` marks a slug the turn created (base kind ``create``)."""

    slug: str
    status: CommitStatus
    reason: RefusalReason | None = None
    detail: str | None = None
    owner_id: str | None = None
    name: str = ""
    skipped: tuple[str, ...] = ()
    silent: bool = False
    content_changed: bool = False
    created: bool = False

    @property
    def display_name(self) -> str:
        return self.name or self.slug

    def wire(self, owner_name: str | None) -> dict[str, Any]:
        """The result entry the commit_artifacts host tool answers with."""
        return {
            "slug": self.slug,
            "status": self.status,
            "reason": self.reason,
            "owner": owner_name if self.reason == "not_owner" else None,
            "detail": self.detail,
            "skipped": list(self.skipped),
        }
