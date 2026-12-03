"""Giving someone's work back out of a project that is not theirs (ENG-4943).

In MindsHub mode a project is shared by its owner, and other people work in
it: their conversations, and the artifacts they own. When that work can't
stay (the owner removes an artifact, deletes the project, or stops sharing
it with them), it is given back rather than deleted: moved into the person's
own private project named ``personal-<project>``, created if missing, with
everything a task's move keeps (TaskObjectService.relocate_to_project,
TaskObjectService.give_back_artifact): the artifact owner records, their
sharing and their published pages.

- ``give_back_conversation``: one conversation, with the artifacts its
  creator owns, and its legacy workspace folder.
- ``give_back_artifact``: one artifact of the project's shared root.
- ``give_back_for_delete``: everything of other people's in a project about
  to be deleted.
- ``give_back_unshared``: the conversations of people a sharing save took
  out of a project, as soon as the owner saves.
- ``give_back_stranded``: a person's conversations in projects they can no
  longer see, when their project list is computed (anyone the save couldn't
  tell about, such as someone who left one of the project's teams).

File store work, so each runs in a file store unit (run_efs_unit).
"""

from __future__ import annotations

import logging
import shutil
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from uuid import UUID

from cowork.common.logger import log_context
from cowork.models.conversation import Conversation
from cowork.models.project import Project
from cowork.services.project_access import audiences
from cowork.services.projects import ProjectService, display_label

logger = logging.getLogger(__name__)

PERSONAL_PREFIX = "personal-"
_DISPLAY_NAME_MAX_LEN = 255


@dataclass
class Returned:
    """What one person got back out of a project."""

    user_id: str
    conversations: int = 0
    artifacts: int = 0
    schedules: int = 0

    def as_dict(self) -> dict:
        return {
            "user_id": self.user_id,
            "conversations": self.conversations,
            "artifacts": self.artifacts,
            "schedules": self.schedules,
        }


@dataclass
class GiveBack:
    """Everyone's returns out of one project, by person."""

    by_user: dict[str, Returned] = field(default_factory=dict)

    def of(self, user_id: str) -> Returned:
        return self.by_user.setdefault(user_id, Returned(user_id=user_id))

    def as_list(self) -> list[dict]:
        return [r.as_dict() for r in sorted(self.by_user.values(), key=lambda r: r.user_id)]


def personal_label(source: Project) -> str:
    return f"{PERSONAL_PREFIX}{display_label(source)}"[:_DISPLAY_NAME_MAX_LEN]


def personal_project_for(service: ProjectService, owner_user_id: str, source: Project) -> Project:
    """``owner_user_id``'s own private ``personal-<project>``: theirs if they
    have one, else a new one, created by them and private (no audience row).
    Its folder gets a name of its own, as any project's does."""
    label = personal_label(source)
    candidates = [
        p
        for p in service.list_org_projects()
        if p.created_by == owner_user_id and p.display_name == label and p.id != source.id
    ]
    if candidates:
        by_id = audiences(service.session, candidates)
        for project in candidates:
            audience = by_id[project.id]
            if audience.owner_user_id == owner_user_id and audience.mode == "private":
                return project
    name, path = service._allocate_project_dir(service._sanitize_name(f"{PERSONAL_PREFIX}{source.name}"))
    project = Project(
        name=name,
        display_name=label,
        path=str(path),
        is_active=False,
        created_by=owner_user_id,
    )
    try:
        service.session.add(project)
        service.session.commit()
    except Exception:
        service.session.rollback()
        service._rmtree_in_root(path)
        raise
    return project


def _move_legacy_workspace(source: Project, dest: Project, conversation_id: UUID) -> None:
    """A conversation's own workspace (`<project>/conversations/<id>`, where
    its legacy artifacts sit) follows it. Left where it is when the
    destination already has one, or it is a link."""
    from cowork.services.artifact_roots import CONVERSATIONS_DIRNAME

    try:
        old_path = Path(source.path) / CONVERSATIONS_DIRNAME / str(conversation_id)
        if not old_path.is_dir() or old_path.is_symlink():
            return
        new_path = Path(dest.path) / CONVERSATIONS_DIRNAME / str(conversation_id)
        if new_path.exists():
            return
        new_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(old_path), str(new_path))
        from cowork.services.published_page_ownership import rekey_published_page_paths

        rekey_published_page_paths(old_path, new_path)
    except OSError:
        logger.warning(
            "Could not move a given-back conversation's workspace",
            exc_info=True,
            extra=log_context(project_id=dest.id, conversation_id=conversation_id),
        )


def give_back_conversation(
    service: ProjectService, conversation: Conversation, source: Project, dest: Project
) -> int:
    """Move ``conversation`` from ``source`` into ``dest`` with the artifacts
    its creator owns. Returns how many artifacts moved. A turn still running
    in it is stopped first, as a conversation delete stops one: it can't
    follow its folders mid-run."""
    from cowork.services.conversations import _discard_conversation_streams
    from cowork.services.task_objects import TaskObjectService

    _discard_conversation_streams(conversation.id)
    moved = TaskObjectService(service.session).relocate_to_project(conversation, source, dest)
    _move_legacy_workspace(source, dest, conversation.id)
    conversation.project_id = dest.id
    service.session.add(conversation)
    service.session.commit()
    return moved


def give_back_artifact(service: ProjectService, source: Project, slug: str, owner_user_id: str) -> Project:
    """Move one artifact of ``source``'s shared root to its owner's
    ``personal-<project>``. Returns that project."""
    from cowork.services.task_objects import TaskObjectService

    dest = personal_project_for(service, owner_user_id, source)
    if TaskObjectService(service.session).give_back_artifact(source, dest, slug) is None:
        raise FileNotFoundError("Artifact not found")
    return dest


def _others_conversations(service: ProjectService, project: Project, actor_id: str) -> list[Conversation]:
    return [
        c
        for c in service.session.exec(
            service.session.select(Conversation).where(Conversation.project_id == project.id)
        ).all()
        if c.created_by and c.created_by != actor_id
    ]


def ownerless_artifacts(session, project: Project) -> list[str]:
    """The artifact folders of ``project``'s shared root no owner record names:
    never claimed, or one whose record a failed give-back lost."""
    from cowork.services.artifact_identity import artifact_folders_below
    from cowork.services.artifact_ownership import project_root_source, resolve_artifact_owners

    source = project_root_source(project)
    slugs = sorted(artifact_folders_below(base=source.base).found)
    if not slugs:
        return []
    owners = resolve_artifact_owners(session, source, slugs)
    return [slug for slug, resolution in owners.items() if resolution.unknown]


def _others_artifacts(service: ProjectService, project: Project, actor_id: str) -> dict[str, str]:
    """slug -> owner of each artifact of the project's shared root that a
    recorded owner other than ``actor_id`` owns."""
    from cowork.services.artifact_identity import artifact_folders_below
    from cowork.services.artifact_ownership import project_root_source, resolve_artifact_owners

    source = project_root_source(project)
    listing = artifact_folders_below(base=source.base)
    slugs = sorted(listing.found)
    if not slugs:
        return {}
    owners = resolve_artifact_owners(service.session, source, slugs)
    return {
        slug: resolution.owner_user_id
        for slug, resolution in owners.items()
        if resolution.state == "recorded" and resolution.owner_user_id and resolution.owner_user_id != actor_id
    }


def _others_schedules(service: ProjectService, project: Project, actor_id: str) -> list:
    from cowork.models.schedule import Schedule

    return [
        s
        for s in service.session.exec(
            service.session.select(Schedule).where(Schedule.project_id == project.id)
        ).all()
        if s.created_by and s.created_by != actor_id
    ]


def give_back_schedules(service: ProjectService, source: Project, user_id: str, dest: Project) -> int:
    """Move ``user_id``'s schedules in ``source`` into ``dest``, so they run
    there from now on and never again in a project that isn't theirs. The
    caller commits. Returns how many moved."""
    from cowork.models.schedule import Schedule

    moved = 0
    for schedule in service.session.exec(
        service.session.select(Schedule).where(
            Schedule.project_id == source.id, Schedule.created_by == user_id
        )
    ).all():
        schedule.project_id = dest.id
        service.session.add(schedule)
        moved += 1
    return moved


def delete_impact(service: ProjectService, project: Project, actor_id: str) -> GiveBack:
    """What deleting ``project`` would give back, without moving anything."""
    impact = GiveBack()
    for conversation in _others_conversations(service, project, actor_id):
        impact.of(conversation.created_by).conversations += 1
    for owner in _others_artifacts(service, project, actor_id).values():
        impact.of(owner).artifacts += 1
    for schedule in _others_schedules(service, project, actor_id):
        impact.of(schedule.created_by).schedules += 1
    return impact


def give_back_for_delete(service: ProjectService, project: Project, actor_id: str) -> GiveBack:
    """Give everything of other people's in ``project`` back to them, before
    the project is deleted: their conversations (with the artifacts they own),
    any other artifact they own in its shared root, and their schedules."""
    returned = GiveBack()
    destinations: dict[str, Project] = {}

    def dest_for(user_id: str) -> Project:
        if user_id not in destinations:
            destinations[user_id] = personal_project_for(service, user_id, project)
        return destinations[user_id]

    for conversation in _others_conversations(service, project, actor_id):
        owner = conversation.created_by
        dest = dest_for(owner)
        moved = give_back_conversation(service, conversation, project, dest)
        entry = returned.of(owner)
        entry.conversations += 1
        entry.artifacts += moved
    from cowork.services.task_objects import TaskObjectService

    for slug, owner in _others_artifacts(service, project, actor_id).items():
        dest = dest_for(owner)
        if TaskObjectService(service.session).give_back_artifact(project, dest, slug) is not None:
            returned.of(owner).artifacts += 1
    # Their schedules too: the project's delete would otherwise take them
    # with it (Project.schedules cascades).
    for user_id in {s.created_by for s in _others_schedules(service, project, actor_id)}:
        returned.of(user_id).schedules += give_back_schedules(service, project, user_id, dest_for(user_id))
    service.session.commit()
    return returned


def give_back_unshared(service: ProjectService, project: Project, owner_id: str | None) -> int:
    """Give back the conversations and schedules of everyone a sharing save
    just took out of ``project``: anyone but its owner who isn't named in its audience now,
    while it isn't shared with everyone. Someone it is still shared with
    through a team may be in that team, which only MindsHub can say for them:
    their conversations stay until their own listing (give_back_stranded).
    Returns how many conversations moved."""
    from cowork.services.project_access import project_audience

    audience = project_audience(service.session, project)
    if audience.org_allowed or audience.allowed_team_ids:
        return 0
    keep = {u.lower() for u in audience.allowed_user_ids}
    moved = 0
    destinations: dict[str, Project] = {}

    def dest_for(user_id: str) -> Project:
        if user_id not in destinations:
            destinations[user_id] = personal_project_for(service, user_id, project)
        return destinations[user_id]

    from cowork.services.task_objects import ArtifactOwnerLost

    lost: list[UUID] = []
    for conversation in _others_conversations(service, project, owner_id or ""):
        if conversation.created_by.lower() in keep:
            continue
        conversation_id = conversation.id
        try:
            # Commits on success, so a later Lost can't take this one back.
            give_back_conversation(service, conversation, project, dest_for(conversation.created_by))
        except ArtifactOwnerLost:
            # Logged as artifact_owner_lost; the next listing moves it (give_back_stranded).
            service.session.rollback()
            logger.error(
                "A removed member's conversation stays in the project: an artifact's owner record was lost",
                extra={"event": "give_back_skipped_owner_lost", **log_context(project_id=project.id, conversation_id=conversation_id)},
            )
            lost.append(conversation_id)
            continue
        moved += 1
    for user_id in {s.created_by for s in _others_schedules(service, project, owner_id or "")}:
        if user_id.lower() not in keep:
            give_back_schedules(service, project, user_id, dest_for(user_id))
    service.session.commit()
    if lost:
        raise ArtifactOwnerLost(f"{len(lost)} conversations of {project.id} kept")
    return moved


def stranded_project_ids(service: ProjectService, visible_ids: set[UUID]) -> set[UUID]:
    """Projects holding the person's conversations or schedules that they can
    no longer see. One query over each's project ids. A project shared
    with teams is left out while the person's teams are unknown (MindsHub
    couldn't be asked): it may well be theirs to see, and an outage must
    never move anyone's work."""
    from cowork.services.project_access import current_viewer, lost_access

    session = service.session
    user_id = session.scope.user_id
    if not user_id:
        return set()
    from cowork.models.schedule import Schedule

    candidates: set[UUID] = set()
    for model in (Conversation, Schedule):
        stmt = (
            session.select(model)
            .where(model.created_by == user_id)
            .with_only_columns(model.project_id)
            .distinct()
        )
        candidates |= {pid for pid in session.exec(stmt).all() if pid is not None and pid not in visible_ids}
    if not candidates:
        return set()
    projects = [p for pid in candidates if (p := session.get(Project, pid)) is not None]
    by_id = audiences(session, projects)
    viewer = current_viewer(session.scope)
    return {p.id for p in projects if lost_access(viewer, by_id[p.id])}


def give_back_stranded(service: ProjectService, project_ids: set[UUID]) -> int:
    """Give the person's conversations and schedules in ``project_ids``
    (projects they can no longer see) back to their own
    ``personal-<project>``. Returns how many conversations moved. A failure
    on one project is logged and the rest still move; the next listing tries
    it again."""
    user_id = service.session.scope.user_id
    moved = 0
    by_project: dict[UUID, list[Conversation]] = defaultdict(list)
    for conversation in service.session.exec(
        service.session.select(Conversation).where(
            Conversation.created_by == user_id,
            Conversation.project_id.in_(list(project_ids)),  # type: ignore[union-attr]
        )
    ).all():
        by_project[conversation.project_id].append(conversation)
    for project_id in project_ids:
        source = service.session.get(Project, project_id)
        if source is None:
            continue
        from cowork.services.task_objects import ArtifactOwnerLost

        try:
            dest = personal_project_for(service, user_id, source)
            for conversation in by_project.get(project_id, []):
                conversation_id = conversation.id
                try:
                    # Commits on success, so a later Lost can't take this one back.
                    give_back_conversation(service, conversation, source, dest)
                except ArtifactOwnerLost:
                    # Logged as artifact_owner_lost. Only this conversation's
                    # uncommitted bits go; the next listing moves it without the
                    # ownerless folder, which the project delete's 409 protects.
                    service.session.rollback()
                    logger.error(
                        "A conversation stays in a project its person no longer sees: an artifact's owner record was lost",
                        extra={"event": "give_back_skipped_owner_lost", **log_context(project_id=project_id, conversation_id=conversation_id)},
                    )
                    continue
                moved += 1
            give_back_schedules(service, source, user_id, dest)
            service.session.commit()
        except Exception:
            service.session.rollback()
            logger.warning(
                "Could not give work back out of a project the person no longer sees",
                exc_info=True,
                extra=log_context(project_id=project_id),
            )
    return moved
