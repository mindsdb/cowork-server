"""Read Factory launch memory from the owning Cowork project."""

import re
from collections.abc import Sequence
from pathlib import Path
from uuid import UUID

from sqlmodel import Session

from cowork.coding.contracts import CodingSession
from cowork.coding.skill_layers import pinned_manifest, read_bundle
from cowork.coding.skill_models import SKILL_LIBRARY_FOLDER, SNAPSHOTS_FOLDER, ProjectSkillSource
from cowork.common.paths import desktop_coding_root
from cowork.factory.contract import SESSION_ID_PATTERN
from cowork.common.settings.user_settings import get_user_settings
from cowork.factory.events import SessionLaunchingData
from cowork.factory.launch_frame import factory_frame, launch_part_label, with_frame
from cowork.factory.memory_instructions import MEMORY_PROPOSAL_INSTRUCTION
from cowork.factory.models import FactoryEventRow, FactoryProjectLibraryFolder
from cowork.factory.repository_memory import RepositoryTier, repository_facts_line, work_item_repository_tiers
from cowork.factory.session_launches import last_launch_state_in_transaction
from cowork.factory.shared_context import shared_context_instruction
from cowork.factory.stage_steps import stage_steps_instruction
from cowork.factory.standards import launch_standards, quoted_path, with_standards
from cowork.factory.team_guidance import read_team_guidance, team_bindings
from cowork.factory.work_item_contracts import FlowAgent
from cowork.factory.work_items import WorkItemNotFound, get_work_item_in_transaction
from cowork.factory.write_path import read_transaction
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.harnesses.memory.adapter import BaseMemoryAdapter
from cowork.harnesses.memory.registry import MemorySlot, StandardSlot
from cowork.services.projects import ProjectNotFoundError, ProjectService


class FactoryLaunchMemory(BaseMemoryAdapter):
    """The memory a hosted tab's ``memory.md`` holds: the user's profile and
    rules, then the Cowork project's rules and lessons, read and headed by the
    shared memory adapter."""

    PROMPT_INJECT_SLOTS = [MemorySlot.PROFILE, MemorySlot.RULES]

    def compose(self, *, project_path: Path | None, repositories: list[RepositoryTier] | None = None) -> str:
        """The tiers' text, then a line naming the work item's repositories and their fact counts."""
        if not get_user_settings(LOCAL_SCOPE).memory_enabled:
            return ""
        if project_path is None:
            memory = self._format_global_prompt_context().strip()
        else:
            memory = self.build_prompt_context(project_path).strip()
        return "\n\n".join(part for part in (memory, repository_facts_line(tiers=repositories or [])) if part)


def memory_project_path(*, session: Session, project_id: str) -> Path | None:
    try:
        project = ProjectService(ScopedSession(session, LOCAL_SCOPE)).get_project(UUID(project_id))
    except (ValueError, ProjectNotFoundError):
        return None
    return Path(project.path)


def _engine_frame(*, session: Session, launch: FactoryEventRow, flow_agent: FlowAgent, coding_root: Path,
                  task: CodingSession | None) -> str:
    """The frame for the engine session's own launch, using the same files Codex will load."""
    bundle = None
    if re.fullmatch(SESSION_ID_PATTERN, launch.session_id):
        snapshot = coding_root / SKILL_LIBRARY_FOLDER / SNAPSHOTS_FOLDER / launch.session_id
        if launch.skill_bundle_digest is not None:
            bundle, _ = pinned_manifest(snapshot, launch.skill_bundle_digest, verify_files=True)
            if task is not None:
                roots = tuple(task.skill_roots or ())
                names = [item.name for item in task.resolved_skills if item.factory_snapshot]
                if (roots or bundle.skills) and roots != (str(snapshot.resolve()),):
                    raise ValueError("The engine task's Factory skill root changed.")
                if names != [skill.name for skill in bundle.skills]:
                    raise ValueError("The engine task's Factory skill names changed.")
        else:
            try:
                bundle = read_bundle(snapshot=snapshot)
            except FileNotFoundError:
                pass  # An older engine launch has no Factory manifest.
    if launch.work_item_id is None:
        return ""
    try:
        item = get_work_item_in_transaction(
            session=session, owner_user_id=launch.user_id, work_item_id=launch.work_item_id,
        )
    except WorkItemNotFound:
        return ""
    role = bundle.agent_skill if bundle else None
    available = bundle is None or role is None or any(node.name == role for node in bundle.skills)
    stage_steps = SessionLaunchingData.model_validate(launch.data).stage_steps
    frame = factory_frame(
        item=item, flow_agent=flow_agent, harness="codex_engine", skill_slug=role, skill_available=available,
        part_label=launch_part_label(session=session, session_id=launch.session_id), stage_steps=stage_steps,
    )
    return with_frame(frame, stage_steps_instruction(stage_steps))


def engine_memory_instructions(
    *, db_uri: str, session_id: str, project_id: str | None, instructions: str | None,
    extra_folders: Sequence[str] = (), coding_root: Path | None = None, task: CodingSession | None = None,
) -> str:
    """Read the frame, the tiers, the work item's repositories and the standards once when opening an authenticated
    Factory engine runtime. The frame comes first, then the line that says the project shares its pages when it does,
    the session's own instructions, the memory with its repository facts line, the standards the session's flow
    agent takes and the team's files the Project switches on, the Project's extra folders and the proposal
    instruction. A session no Factory launch started takes no frame, no sharing line, no repositories, no standards
    and no team files. The session's newest launch is read and validated once, for all of them. The team's files are
    read from git, so only after the transaction closes, and the copy an older task saved of them is left out."""
    frame = ""
    shared = ""
    flow_agent: FlowAgent | None = None
    standards: dict[StandardSlot, str] = {}
    tiers: list[RepositoryTier] = []
    bindings: tuple[ProjectSkillSource, ...] = ()
    with read_transaction(db_uri=db_uri) as session:
        state = last_launch_state_in_transaction(session=session, session_id=session_id)
        if state is not None:
            launch = state[0]
            flow_agent = SessionLaunchingData.model_validate(launch.data).flow_agent
            frame = _engine_frame(session=session, launch=launch, flow_agent=flow_agent, task=task,
                                  coding_root=coding_root or desktop_coding_root())
            shared = shared_context_instruction(
                session=session, project_id=launch.project_id, flow_agent=flow_agent,
            )
            standards = launch_standards(session=session)
            bindings = team_bindings(session=session, project_id=launch.project_id)
            tiers = work_item_repository_tiers(
                session=session, owner_user_id=launch.user_id, project_id=launch.project_id,
                work_item_id=launch.work_item_id,
            )
        path = memory_project_path(session=session, project_id=project_id) if project_id else None
        library_folder = _own_library_folder(session=session, project_id=project_id)
    memory = FactoryLaunchMemory().compose(project_path=path, repositories=tiers)
    if flow_agent is not None:
        memory = with_standards(
            memory_md=memory, standards=standards, flow_agent=flow_agent, team=read_team_guidance(bindings=bindings),
        )
        instructions = _without_saved_guidance(instructions=instructions, task=task)
    folders = extra_folders_instruction(folders=extra_folders, library_folder=library_folder)
    return with_frame(frame, shared, instructions, memory, folders, MEMORY_PROPOSAL_INSTRUCTION)


def _without_saved_guidance(*, instructions: str | None, task: CodingSession | None) -> str | None:
    """``instructions`` without the team's instruction files that a Factory task made before its launch text carried
    them saved in its own, since the agent now gets them at the applied revision. A failed setup command can add a
    note after them, so only the exact block goes and the text on both sides of it stays."""
    # The task saved its instructions stripped, so the block may have lost the white space at its end.
    saved = task.skill_instructions.strip() if task is not None else ""
    if not saved or not instructions or saved not in instructions:
        return instructions
    before, _, after = instructions.partition(saved)
    return "\n\n".join(part for part in (before.rstrip(), after.lstrip()) if part)


def _own_library_folder(*, session: Session, project_id: str | None) -> str | None:
    """The Project's own Library folder as its Save stored it, or None for a Project that keeps its pages in
    Cowork's data folder or an id that names none."""
    try:
        key = UUID(project_id or "")
    except ValueError:
        return None
    row = session.get(FactoryProjectLibraryFolder, key)
    return row.folder if row is not None else None


def extra_folders_instruction(*, folders: Sequence[str], library_folder: str | None = None) -> str:
    """The paragraphs that name an engine agent's extra folders, or "" for none. The Project's own Library folder,
    which a launch grants beside them (``project_extra_folders.launch_extra_folders``), gets a paragraph of its own
    when ``folders`` holds it, so the agent knows its edits there change the Project's pages. Each path is
    JSON-quoted, with every line break escaped."""
    granted = library_folder if library_folder is not None and library_folder in folders else None
    extra = [folder for folder in folders if folder != granted]
    paragraphs = []
    if extra:
        listed = "\n".join(f"- {quoted_path(folder)}" for folder in extra)
        paragraphs.append(
            "The Project lists these extra folders outside your working folders. You can read them, and change files "
            f"in them when your task may write:\n{listed}"
        )
    if granted is not None:
        paragraphs.append(
            "The Project keeps its Library in this folder. You can read its files, and change them when your task "
            "may write. Cowork keeps each change to a page's file as a new version of the page. Write a new page "
            f"with `library_write`, not as a new file:\n- {quoted_path(granted)}"
        )
    return "\n\n".join(paragraphs)
