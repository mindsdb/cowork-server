"""Read a memory slot for an authenticated Factory session."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from cowork.capability_tokens import SessionScope
from cowork.common.settings.user_settings import get_user_settings
from cowork.db.scoped import LOCAL_SCOPE
from cowork.factory.ask_answers import AskError
from cowork.factory.ask_records import MemorySlot
from cowork.factory.memory_versions import read_slot
from cowork.factory.rule_proposals import RuleRefusal
from cowork.factory.watched_files import MANAGED_PROJECT_KEY
from cowork.factory.write_path import read_transaction, writer_lock
from cowork.harnesses.memory.policy import memory_reads_off
from cowork.harnesses.memory.store import PROJECT_SLOTS


class MemoryReadInput(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    scope: Literal["global", "project", "managed"] = Field(
        description="Read your own memory, your Cowork project's memory, or your organization's managed memory."
    )
    slot: MemorySlot = Field(
        description="Project memory has rules and lessons. Global and managed memory also have a profile."
    )


def read_memory(*, scope: SessionScope, args: MemoryReadInput) -> dict:
    settings = get_user_settings(LOCAL_SCOPE)
    if memory_reads_off(
        memory_enabled=settings.memory_enabled, memory_mode=settings.memory_mode, read_in_off_mode=True,
    ):
        raise RuleRefusal("memory_off")
    if args.scope == "project" and args.slot not in PROJECT_SLOTS:
        raise RuleRefusal("invalid_argument")
    key = {"global": "", "project": scope.project_id, "managed": MANAGED_PROJECT_KEY}[args.scope]
    # AskBroker.answer holds this lock across staging the version and publishing the file.
    with writer_lock(db_uri=scope.db_uri), read_transaction(db_uri=scope.db_uri) as db:
        try:
            markdown, version = read_slot(session=db, key=key, slot=args.slot)
        except AskError as error:
            raise RuleRefusal(error.body["detail"]) from None
    return {"markdown": markdown, "version": version}
