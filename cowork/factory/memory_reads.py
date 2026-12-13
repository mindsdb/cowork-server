"""Read a memory slot for an authenticated Factory session."""

import io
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
from cowork.factory.watched_files import MANAGED_PROJECT_KEY
from cowork.factory.write_path import read_transaction, writer_lock
from cowork.harnesses.memory.policy import memory_reads_off
from cowork.harnesses.memory.store import PROJECT_SLOTS

#: A repository read stops at whichever of these it reaches first, and says so with ``truncated``.
REPOSITORY_READ_LINES = 200
REPOSITORY_READ_BYTES = 25_000


class MemoryReadInput(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    scope: Literal["global", "project", "managed", "repository"] = Field(
        description="Read your own memory, your Cowork project's memory, your organization's managed memory, or "
                    "the facts agents learned about one of your work item's repositories."
    )
    slot: MemorySlot | None = Field(default=None, description=(
        "Project memory has rules and lessons. Global and managed memory also have a profile. A repository read "
        "reads its lessons and may leave slot out."
    ))
    repo: str | None = Field(default=None, min_length=1, max_length=512, description=(
        "Repository scope only: one of your work item's repositories, as owner/path or host/owner/path. Optional "
        "when the work item has one repository."
    ))

    @model_validator(mode="after")
    def _scope_fields(self) -> Self:
        if self.scope == "repository":
            if self.slot not in (None, "lessons"):
                raise ValueError("A repository read reads its lessons")
        elif self.slot is None or self.repo is not None:
            raise ValueError("Only a repository read names a repository, and every other read names its slot")
        return self


def _capped(markdown: str) -> tuple[str, bool]:
    """The whole lines of ``markdown`` within the read cap, and whether the cap cut anything. A line ends at "\n"
    alone, as the file counts lines, and a first line past the byte cap keeps the whole characters that fit."""
    kept: list[str] = []
    size = 0
    for line in io.StringIO(markdown, newline="\n").readlines()[:REPOSITORY_READ_LINES]:
        size += len(line.encode("utf-8"))
        if size > REPOSITORY_READ_BYTES:
            if not kept:
                # A cut through a character leaves a partial UTF-8 sequence at the end, which the decode drops.
                kept.append(line.encode("utf-8")[:REPOSITORY_READ_BYTES].decode("utf-8", errors="ignore"))
            break
        kept.append(line)
    capped = "".join(kept)
    return capped, capped != markdown


def read_memory(*, scope: SessionScope, args: MemoryReadInput) -> dict:
    """``{markdown, version}``: the slot's text and its newest recorded version, or null when Cowork recorded none.
    A repository read stops at the read cap and then adds ``truncated``.

    Memory mode Off still reads; only memory switched off refuses.
    """
    settings = get_user_settings(LOCAL_SCOPE)
    if memory_reads_off(
        memory_enabled=settings.memory_enabled, memory_mode=settings.memory_mode, read_in_off_mode=True,
    ):
        raise RuleRefusal("memory_off")
    if args.scope == "project" and args.slot not in PROJECT_SLOTS:
        raise RuleRefusal("invalid_argument")
    slot = args.slot or "lessons"
    # AskBroker.answer holds this lock across staging the version and publishing the file.
    with writer_lock(db_uri=scope.db_uri), read_transaction(db_uri=scope.db_uri) as db:
        if args.scope == "repository":
            tiers = work_item_repository_tiers(session=db, owner_user_id=scope.user_id, project_id=scope.project_id,
                                               work_item_id=scope.work_item_id)
            tier = matching_tier(repo=args.repo, tiers=tiers)
            if tier is None:
                raise RuleRefusal("invalid_argument", hint=repository_hint(tiers=tiers))
            key = tier.key
        else:
            key = {"global": "", "project": scope.project_id, "managed": MANAGED_PROJECT_KEY}[args.scope]
        try:
            markdown, version = read_slot(session=db, key=key, slot=slot)
        except AskError as error:
            raise RuleRefusal(error.body["detail"]) from None
    if args.scope != "repository":
        return {"markdown": markdown, "version": version}
    capped, truncated = _capped(markdown)
    return {"markdown": capped, "version": version, **({"truncated": True} if truncated else {})}
