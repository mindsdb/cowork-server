"""Read Factory launch memory from the owning Cowork project."""

from pathlib import Path
from uuid import UUID

from sqlmodel import Session

from cowork.common.settings.user_settings import get_user_settings
from cowork.factory.events import SessionLaunchingData
from cowork.factory.memory_instructions import MEMORY_PROPOSAL_INSTRUCTION
from cowork.factory.session_launches import last_launch_state_in_transaction
from cowork.factory.standards import launch_standards, with_standards
from cowork.factory.write_path import read_transaction
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.harnesses.memory.adapter import BaseMemoryAdapter
from cowork.harnesses.memory.registry import MemorySlot
from cowork.services.projects import ProjectNotFoundError, ProjectService


class FactoryLaunchMemory(BaseMemoryAdapter):
    """The memory a hosted tab's ``memory.md`` holds: the user's profile and
    rules, then the Cowork project's rules and lessons, read and headed by the
    shared memory adapter."""

    PROMPT_INJECT_SLOTS = [MemorySlot.PROFILE, MemorySlot.RULES]

    def compose(self, *, project_path: Path | None) -> str:
        if not get_user_settings(LOCAL_SCOPE).memory_enabled:
            return ""
        if project_path is None:
            return self._format_global_prompt_context().strip()
        return self.build_prompt_context(project_path).strip()


def memory_project_path(*, session: Session, project_id: str) -> Path | None:
    try:
        project = ProjectService(ScopedSession(session, LOCAL_SCOPE)).get_project(UUID(project_id))
    except (ValueError, ProjectNotFoundError):
        return None
    return Path(project.path)


def engine_memory_instructions(
    *, db_uri: str, session_id: str, project_id: str | None, instructions: str | None,
) -> str:
    """Read the tiers once when opening an authenticated Factory engine runtime, and then the standards the
    session's flow agent takes. A session no Factory launch started takes none."""
    with read_transaction(db_uri=db_uri) as session:
        path = memory_project_path(session=session, project_id=project_id) if project_id else None
        launch = last_launch_state_in_transaction(session=session, session_id=session_id)
        standards = launch_standards(session=session)
    memory = FactoryLaunchMemory().compose(project_path=path)
    if launch is not None:
        flow_agent = SessionLaunchingData.model_validate(launch[0].data).flow_agent
        memory = with_standards(memory_md=memory, standards=standards, flow_agent=flow_agent)
    return "\n\n".join(filter(None, (instructions, memory, MEMORY_PROPOSAL_INSTRUCTION)))
