"""Read one memory slot for a Factory agent as its file holds it, without recording a version."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from cowork.capability_tokens import SessionScope
from cowork.common.settings.user_settings import get_user_settings
from cowork.db.scoped import LOCAL_SCOPE
from cowork.factory.ask_answers import AskError
from cowork.factory.ask_records import MemorySlot
from cowork.factory.memory_versions import read_slot
from cowork.factory.repository_memory import matching_tier, repository_hint, work_item_repository_tiers
from cowork.factory.rule_proposals import RuleRefusal
from cowork.factory.watched_files import memory_slot_key
from cowork.factory.write_path import read_transaction
from cowork.harnesses.memory.policy import memory_reads_off

#: A repository read stops at whichever of these it reaches first, and says so with ``truncated``.
REPOSITORY_READ_LINES = 200
REPOSITORY_READ_BYTES = 25 * 1024

#: The slots each tier's store holds.
_TIER_SLOTS: dict[str, frozenset[str]] = {
    "global": frozenset({"profile", "rules", "lessons"}),
    "project": frozenset({"rules", "lessons"}),
    "managed": frozenset({"profile", "rules", "lessons"}),
    "repository": frozenset({"lessons"}),
}


class MemoryReadInput(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    scope: Literal["global", "project", "managed", "repository"] = Field(
        description="global: yours. project: your Cowork project's. managed: your organization's. "
                    "repository: the facts agents learned about one of your work item's repositories.")
    slot: MemorySlot | None = Field(default=None, description="Required, except for repository, which reads lessons.")
    repo: str | None = Field(default=None, min_length=1, max_length=512, description=(
        "Repository scope only: one of your work item's repositories, as owner/path or host/owner/path. Optional "
        "when the work item has one repository."))

    @model_validator(mode="after")
    def _scope_fields(self) -> Self:
        if self.scope == "repository":
            if self.slot not in (None, "lessons"):
                raise ValueError("A repository read reads its lessons")
        elif self.slot is None or self.repo is not None:
            raise ValueError("Only a repository read names a repository, and every other read names its slot")
        return self


def _capped(markdown: str) -> tuple[str, bool]:
    lines = markdown.splitlines(keepends=True)
    kept: list[str] = []
    size = 0
    for line in lines[:REPOSITORY_READ_LINES]:
        size += len(line.encode("utf-8"))
        if size > REPOSITORY_READ_BYTES:
            break
        kept.append(line)
    return "".join(kept), len(kept) < len(lines)


def read_memory(*, scope: SessionScope, args: MemoryReadInput) -> dict:
    """``{markdown, version}``: the slot's text and its newest recorded version, or null when Cowork recorded none.

    Memory mode Off still reads; only memory switched off refuses.
    """
    settings = get_user_settings(LOCAL_SCOPE)
    if memory_reads_off(memory_enabled=settings.memory_enabled, memory_mode=settings.memory_mode, read_in_off_mode=True):
        raise RuleRefusal("memory_off")
    slot = args.slot or "lessons"
    if slot not in _TIER_SLOTS[args.scope]:
        raise RuleRefusal("invalid_argument")
    with read_transaction(db_uri=scope.db_uri) as db:
        if args.scope == "repository":
            tiers = work_item_repository_tiers(session=db, owner_user_id=scope.user_id, project_id=scope.project_id,
                                               work_item_id=scope.work_item_id)
            tier = matching_tier(repo=args.repo, tiers=tiers)
            if tier is None:
                raise RuleRefusal("invalid_argument", hint=repository_hint(tiers=tiers))
            key = tier.key
        else:
            key = memory_slot_key(scope=args.scope, project_id=scope.project_id)
        try:
            markdown, version = read_slot(session=db, key=key, slot=slot)
        except AskError as error:
            raise RuleRefusal(error.body["detail"]) from None
    if args.scope != "repository":
        return {"markdown": markdown, "version": version}
    capped, truncated = _capped(markdown)
    return {"markdown": capped, "version": version, **({"truncated": True} if truncated else {})}
