"""The user's standards, and Claude Code's memory folder.

A standard is a document of the user's own rules for one kind of work, kept
global in Cowork's home (``StandardsStore``) and versioned by the memory
slots' writer under ``STANDARDS_KEY`` (``memory_versions.save_standard``). Every save from Cowork records a
version, and the watcher records an edit made outside Cowork as one, which
opens a Keep or Revert card. An agent gets the newest version within
``GUIDANCE_MAX_BYTES`` of each standard its flow agent takes, after its
memory, whether memory is on or off.
"""

import os
from collections.abc import Mapping
from typing import get_args
from uuid import UUID

from sqlalchemy import func
from sqlmodel import Session, col, select

from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.factory.contract import GUIDANCE_MAX_BYTES
from cowork.factory.memory_slot_files import SlotTooLarge
from cowork.factory.models import MemoryFolderRow, MemorySlotVersion, PageBlobRow
from cowork.factory.standards_contract import MemoryFolders, Standard
from cowork.factory.watched_files import STANDARDS_KEY
from cowork.factory.work_item_contracts import FlowAgent
from cowork.harnesses.memory.registry import STANDARD_REGISTRY, StandardSlot
from cowork.harnesses.memory.store import StandardsStore
from cowork.services.projects import ProjectService

#: The flow agents that get each standard.
STANDARD_AGENTS: dict[StandardSlot, frozenset[FlowAgent]] = {
    StandardSlot.CODING: frozenset({"build", "review", "debug", "pr_review"}),
    StandardSlot.WRITING: frozenset(get_args(FlowAgent)),
    StandardSlot.REVIEW: frozenset({"review", "pr_review"}),
}
STANDARDS_HEADING = "# Your standards"
STANDARDS_PRECEDENCE = "Where one of your rules above conflicts with a standard, follow the rule."


class StandardTooLarge(ValueError):
    """A save over ``GUIDANCE_MAX_BYTES``, refused whole: no version, and the file unchanged."""

    def __init__(self, *, size: int) -> None:
        super().__init__("too_large")
        self.size = size
        self.limit = GUIDANCE_MAX_BYTES


class InvalidMemoryFolder(ValueError):
    """A memory folder that is no absolute path."""


def _loaded(*, session: Session, kind: StandardSlot) -> tuple[MemorySlotVersion, bytes] | None:
    """The newest published version within ``GUIDANCE_MAX_BYTES``, and its bytes."""
    return session.exec(
        select(MemorySlotVersion, PageBlobRow.body)
        .join(PageBlobRow, col(PageBlobRow.sha256) == col(MemorySlotVersion.sha256))
        .where(
            MemorySlotVersion.project_key == STANDARDS_KEY, MemorySlotVersion.slot == kind.value,
            col(MemorySlotVersion.publish_from).is_(None), func.length(PageBlobRow.body) <= GUIDANCE_MAX_BYTES,
        )
        .order_by(col(MemorySlotVersion.version).desc()).limit(1)
    ).first()


def _over_cap_on_disk(*, kind: StandardSlot) -> bool:
    """Whether the file is over the bound. A missing file or a link is not; a read that fails raises."""
    try:
        StandardsStore().read_version_bytes(slot=kind, limit=GUIDANCE_MAX_BYTES)
    except SlotTooLarge:
        return True
    except ValueError:
        # A link or another file that isn't regular: no standard bytes at all.
        return False
    return False


def read_standard(*, session: Session, kind: StandardSlot) -> Standard:
    loaded = _loaded(session=session, kind=kind)
    if loaded is None:
        version, body = None, b""
    else:
        version, body = loaded
    return Standard(
        kind=kind, text=body.decode("utf-8"), bytes=len(body),
        source_name=version.source_name if version else None, version=version.version if version else None,
        updated_at=version.created_at if version else None, over_cap_on_disk=_over_cap_on_disk(kind=kind),
    )


def list_standards(*, session: Session) -> list[Standard]:
    return [read_standard(session=session, kind=kind) for kind in StandardSlot]


def launch_standards(*, session: Session) -> dict[StandardSlot, str]:
    """Each standard that holds text, as an agent gets it, in ``StandardSlot`` order."""
    texts = {}
    for kind in StandardSlot:
        loaded = _loaded(session=session, kind=kind)
        text = loaded[1].decode("utf-8").strip() if loaded else ""
        if text:
            texts[kind] = text
    return texts


def with_standards(*, memory_md: str, standards: Mapping[StandardSlot, str], flow_agent: FlowAgent) -> str:
    """``memory_md`` and then the standards ``flow_agent`` takes, under their own heading. ``memory_md``
    unchanged when it takes none that holds text."""
    sections = [
        f"## {STANDARD_REGISTRY[kind].description}\n{text}"
        for kind, text in standards.items() if flow_agent in STANDARD_AGENTS[kind]
    ]
    if not sections:
        return memory_md
    block = "\n\n".join((STANDARDS_HEADING, STANDARDS_PRECEDENCE, *sections))
    return "\n\n".join(filter(None, (memory_md, block)))


def normalized_memory_folder(path: str) -> str:
    """``path`` normalized, as an absolute path on this machine. Raises ``InvalidMemoryFolder`` otherwise."""
    if "\0" in path or not os.path.isabs(path):
        raise InvalidMemoryFolder(path)
    return os.path.normpath(path)


def _folder(*, session: Session, owner: str, project_key: str) -> str | None:
    row = session.get(MemoryFolderRow, (owner, project_key))
    return row.path if row else None


def memory_folders(*, session: Session, owner: str, project_id: UUID | str | None) -> MemoryFolders:
    default = _folder(session=session, owner=owner, project_key="")
    project = _folder(session=session, owner=owner, project_key=str(project_id)) if project_id else None
    return MemoryFolders(default=default, project=project, effective=project or default)


def effective_memory_folder(*, session: Session, owner: str, project_id: str) -> str | None:
    """The memory folder a launch in ``project_id`` takes: the project's own, else the owner's default."""
    return memory_folders(session=session, owner=owner, project_id=project_id).effective


def _project_key(*, session: Session, project_id: UUID | None) -> str:
    """Raises ``ProjectNotFoundError`` for a project id that names no Cowork project."""
    if project_id is None:
        return ""
    ProjectService(ScopedSession(session, LOCAL_SCOPE)).get_project(project_id)
    return str(project_id)


def set_memory_folder(*, session: Session, owner: str, project_id: UUID | None, path: str) -> MemoryFolders:
    folder = normalized_memory_folder(path)
    session.merge(MemoryFolderRow(owner_user_id=owner, project_key=_project_key(session=session, project_id=project_id),
                                  path=folder))
    session.flush()
    return memory_folders(session=session, owner=owner, project_id=project_id)


def clear_memory_folder(*, session: Session, owner: str, project_id: UUID | None) -> MemoryFolders:
    """Clear the default, or the project's own folder, so the project uses the default."""
    row = session.get(MemoryFolderRow, (owner, _project_key(session=session, project_id=project_id)))
    if row is not None:
        session.delete(row)
        session.flush()
    return memory_folders(session=session, owner=owner, project_id=project_id)
