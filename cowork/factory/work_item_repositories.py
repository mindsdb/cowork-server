"""Copy the selected repositories from the Project in the active store."""

import re
from collections.abc import Sequence
from typing import NamedTuple
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from sqlmodel import Session

from cowork.coding.git_transport import is_local_git_source, is_valid_branch_name
from cowork.coding.project_models import LocalFolderResource, ProjectResource, RepositoryResource
from cowork.db.scoped import ScopedSession
from cowork.factory.caller import caller_scope
from cowork.factory.contract import LibraryFolderClashKind, RepositoryWithoutRemoteDetail
from cowork.factory.repository_memory import resource_tier
from cowork.factory.work_item_contracts import RepositorySelection, WorkItemRepository
from cowork.factory.write_path import read_transaction
from cowork.models.project import Project
from cowork.services.project_repositories import ProjectRepositoryService
from cowork.services.projects import ProjectNotFoundError, ProjectService


#: What a Start and the coordinator's start say while a repository they need has no checkout on this computer. The
#: Start box compares a refusal's text with it (``startRefusal`` in cowork's
#: src/renderer/cowork/factory/start/startRequest.ts).
CLONE_REPOSITORY = "Clone this repository to start an agent on it."


class WorkItemProjectNotFound(LookupError):
    pass


def local_project_in_transaction(*, session: Session, project_id: str) -> Project:
    """The Project in the active store, read in the caller's transaction.

    Raises ``WorkItemProjectNotFound`` for an ID that isn't a UUID or names no Project there, and in org mode for one
    the caller can't see.
    """
    # The desktop selects a separate database for the signed-in account and
    # organization, so its Project service filters by neither.
    try:
        project_uuid = UUID(project_id)
    except ValueError as error:
        raise WorkItemProjectNotFound("Project not found") from error
    try:
        return ProjectService(ScopedSession(session, caller_scope())).get_project(project_uuid)
    except ProjectNotFoundError as error:
        raise WorkItemProjectNotFound("Project not found") from error


class WorkItemRepositoryError(ValueError):
    """The selected Project row cannot supply a work-item repository."""


class RepositoryWithoutRemote(WorkItemRepositoryError):
    """A work item selects a repository with no remote, which a branch and PR need."""

    def __init__(self, resource: RepositoryResource) -> None:
        self.repository = resource.name
        super().__init__(f"Repository {resource.name} ({resource.id}) is missing its remote repository identity")


class NoRepositorySelected(Exception):
    """A work item has no repository, and its Project has several a branch can go in, so the person picks."""


def refusal_detail(*, error: WorkItemRepositoryError) -> str | dict[str, str]:
    """The 422 detail for a repository a work item can't take: a code and the repository's name when it lacks a remote."""
    if isinstance(error, RepositoryWithoutRemote):
        return RepositoryWithoutRemoteDetail(message=str(error), repository=error.repository).model_dump()
    return str(error)


def has_remote_identity(*, resource: RepositoryResource) -> bool:
    """Whether the repository names a remote that branches, PRs and connectors can key on."""
    identity = resource.repository or ""
    # RepositoryResource also accepts an absolute checkout path as source_url.
    # Its derived repository string can look like a namespace but names a local file.
    if resource.source_url and is_local_git_source(resource.source_url):
        return False
    segments = identity.split("/")
    return (
        len(segments) >= 2 and all(part not in ("", ".", "..") for part in segments)
        and not re.search(r"[\s\\:?#\x00-\x1f]", identity)
    )


def runs_as_folder(*, resource: RepositoryResource) -> bool:
    """A checkout with no remote: Factory works in it in place, as a plain folder, with no branch or PR."""
    return bool(resource.local_path) and not has_remote_identity(resource=resource)


def in_place_folder(*, resource: ProjectResource) -> str | None:
    """The folder a Factory agent works in in place for one of a Project's resources, as stored: a folder the
    Project lists, or a checkout with no remote (``runs_as_folder``). None for a repository with a remote, whose
    agents work in worktrees of it, and for a repository with no checkout on this computer."""
    if isinstance(resource, LocalFolderResource):
        return resource.path
    return resource.local_path if runs_as_folder(resource=resource) else None


def in_place_kind(*, resource: ProjectResource) -> LibraryFolderClashKind:
    """What kind of folder ``in_place_folder`` answers for a resource it answers one for: ``listed`` for a folder the
    Project lists, ``repository`` for a checkout with no remote."""
    return "listed" if isinstance(resource, LocalFolderResource) else "repository"


def tier_key(*, resource: RepositoryResource | None, repo: str) -> str | None:
    """``WorkItemRepository.tier_key`` for the work item's ``repo`` on the Project's ``resource``."""
    tier = resource_tier(resource=resource, repo=repo)
    return tier.path if tier is not None else None


def _snapshot(resource: RepositoryResource, branch: str | None) -> WorkItemRepository:
    if not has_remote_identity(resource=resource):
        raise RepositoryWithoutRemote(resource)
    default_branch = _default_branch(resource)
    if branch is not None and not is_valid_branch_name(branch):
        raise WorkItemRepositoryError(f"Repository {resource.name} ({resource.id}) has an invalid base branch")
    repo = resource.repository or ""
    return WorkItemRepository(resource_id=resource.id, repo=repo, base_branch=branch or default_branch,
                              tier_key=tier_key(resource=resource, repo=repo))


def work_item_repository(*, resource: RepositoryResource) -> WorkItemRepository:
    """The work item's record of the Project's ``resource`` at its default branch, as a new work item takes it.
    Raises ``WorkItemRepositoryError`` naming the repository when it has no remote or no valid default branch."""
    return _snapshot(resource, None)


def _default_branch(resource: RepositoryResource) -> str:
    """The repository's default branch. Raises ``WorkItemRepositoryError`` naming the repository when the branch
    is missing or invalid."""
    default_branch = resource.default_branch or ""
    if not default_branch.strip():
        raise WorkItemRepositoryError(f"Repository {resource.name} ({resource.id}) is missing its default branch")
    if not is_valid_branch_name(default_branch):
        raise WorkItemRepositoryError(f"Repository {resource.name} ({resource.id}) has an invalid default branch")
    return default_branch


def project_repository_resources(*, session: Session, project_id: str) -> dict[str, RepositoryResource]:
    """The Project's repositories by resource id. Raises ``WorkItemProjectNotFound``."""
    project = local_project_in_transaction(session=session, project_id=project_id)
    return {
        row.id: row for row in ProjectRepositoryService(ScopedSession(session, caller_scope())).list_resources(project)
        if isinstance(row, RepositoryResource)
    }


def check_coordinator_repositories(*, session: Session, project_id: str) -> None:
    """Refuse a Project whose repositories the coordinator's worktrees can't come from: one with no checkout on
    this computer, or with a missing or invalid default branch. A checkout with no remote is a plain folder the
    coordinator reads in place, as a work item's agent does, so it needs no default branch.

    Raises ``WorkItemProjectNotFound``, or ``WorkItemRepositoryError`` with the Start box's text.
    """
    resources = project_repository_resources(session=session, project_id=project_id).values()
    if any(not resource.local_path for resource in resources):
        raise WorkItemRepositoryError(CLONE_REPOSITORY)
    for resource in resources:
        if not runs_as_folder(resource=resource):
            _default_branch(resource)


def uncloned_repositories(
    *, session: Session, project_id: str, repositories: Sequence[WorkItemRepository],
) -> list[str]:
    """The names of the Project's repositories among a work item's ``repositories`` that have no checkout on this
    computer, in the work item's order. Leaves out one the Project no longer holds, which a first agent's Start takes
    off the work item (``work_items.leave_out_departed_repositories_in_transaction``)."""
    try:
        resources = project_repository_resources(session=session, project_id=project_id)
    except WorkItemProjectNotFound:
        return []
    held = (resources.get(repository.resource_id) for repository in repositories)
    return [resource.name for resource in held if resource is not None and not resource.local_path]


def resolve_work_item_repositories(
    *, session: Session, project_id: str, selection: list[RepositorySelection] | None, leave_out_unusable: bool = False,
) -> list[WorkItemRepository]:
    """The work item's records of the selected repositories, or of every repository Factory can branch in for no
    selection. A repository needs no checkout here: a Start checks for one (``uncloned_repositories``).

    One without a remote or a valid default branch refuses the whole item. With ``leave_out_unusable`` and no
    selection it is left out instead. A to-do's Start keeps the repositories the to-do has, so one left out joins it
    only when the person picks it, or when the to-do has none (``work_items.start_todo_in_transaction``)."""
    resources = project_repository_resources(session=session, project_id=project_id)
    if selection is None:
        # A new item takes every repository Factory can branch in. A checkout
        # with no remote stays a plain folder of the Project instead.
        taken = []
        for resource in resources.values():
            if runs_as_folder(resource=resource):
                continue
            try:
                taken.append(work_item_repository(resource=resource))
            except WorkItemRepositoryError:
                if not leave_out_unusable:
                    raise
        return taken
    selected = []
    seen = set()
    for entry in selection:
        if entry.resource_id in seen:
            raise WorkItemRepositoryError(f"Repository {entry.resource_id} is selected twice")
        resource = resources.get(entry.resource_id)
        if resource is None:
            raise WorkItemRepositoryError(f"Repository {entry.resource_id} is not a repository of this Project")
        selected.append(_snapshot(resource, entry.base_branch))
        seen.add(entry.resource_id)
    return selected


class ProjectRepositoryName(BaseModel):
    """One repository a work item can take, as an agent names it: its name in Project settings and owner/name."""

    model_config = ConfigDict(extra="forbid")

    name: str
    repo: str


class UnknownRepositoryName(WorkItemRepositoryError):
    """A name that matches none of the Project's repositories a work item can take."""

    def __init__(self, name: str, listed: list[ProjectRepositoryName]) -> None:
        self.name = name
        names = ", ".join(entry.name for entry in listed) or "none"
        super().__init__(f"{name!r} is not a repository of this project. Name one of: {names}.")


def branchable_repositories(*, session: Session, project_id: str) -> list[RepositoryResource]:
    """The Project's repositories a work item can take, in the Project's order: each with a remote, as a new work
    item with no selection takes them (``resolve_work_item_repositories``). Raises ``WorkItemProjectNotFound``."""
    return [
        resource for resource in project_repository_resources(session=session, project_id=project_id).values()
        if not runs_as_folder(resource=resource)
    ]


def repositories_to_pick_from(*, session: Session, project_id: str) -> list[RepositoryResource]:
    """The Project's repositories the person picks from for a work item that has none, before an agent makes its
    branch: every one a branch can go in while there are several, and none while there is at most one. A repository
    with no valid default branch counts too. Raises ``WorkItemProjectNotFound``."""
    resources = branchable_repositories(session=session, project_id=project_id)
    return resources if len(resources) > 1 else []


class RepositoryChoices(NamedTuple):
    usable: list[WorkItemRepository]
    #: Why no work item can take each of the others, which the person fixes in Project settings.
    problems: list[str]


def repository_choices(*, session: Session, project_id: str) -> RepositoryChoices:
    """``repositories_to_pick_from``, as the ones a work item can take and what is wrong with each other one."""
    usable, problems = [], []
    for resource in repositories_to_pick_from(session=session, project_id=project_id):
        try:
            usable.append(work_item_repository(resource=resource))
        except WorkItemRepositoryError as error:
            problems.append(str(error))
    return RepositoryChoices(usable, problems)


def only_repository(*, session: Session, project_id: str) -> list[WorkItemRepository]:
    """The repositories of a work item that has none of its own: the one its Project has that a branch can go in, or
    an empty list for a Project with none. Raises ``NoRepositorySelected`` when the Project has several,
    ``WorkItemRepositoryError`` when its only one has no valid default branch, and ``WorkItemProjectNotFound``."""
    if repositories_to_pick_from(session=session, project_id=project_id):
        raise NoRepositorySelected
    return resolve_work_item_repositories(session=session, project_id=project_id, selection=None)


def repository_names(resources: list[RepositoryResource]) -> list[ProjectRepositoryName]:
    return [ProjectRepositoryName(name=resource.name, repo=resource.repository or "") for resource in resources]


def resources_by_name(
    *, session: Session, project_id: str, names: list[str],
) -> list[RepositoryResource]:
    """The Project's repositories ``names`` names, in that order and once each: a name matches a repository's name in
    Project settings or its owner/name, with case ignored. Raises ``UnknownRepositoryName`` for a name that matches
    none of the repositories a work item can take, and ``WorkItemProjectNotFound``."""
    resources = branchable_repositories(session=session, project_id=project_id)
    picked: list[RepositoryResource] = []
    for name in names:
        wanted = name.strip().casefold()
        match = next((
            resource for resource in resources
            if wanted in (resource.name.casefold(), (resource.repository or "").casefold())
        ), None)
        if match is None:
            raise UnknownRepositoryName(name, repository_names(resources))
        if match not in picked:
            picked.append(match)
    return picked


def read_repository_names(*, db_uri: str, project_id: str) -> list[ProjectRepositoryName]:
    """The names of the Project's repositories a work item can take, for an agent to name one; none for a Project
    that is gone."""
    with read_transaction(db_uri=db_uri) as session:
        try:
            return repository_names(branchable_repositories(session=session, project_id=project_id))
        except WorkItemProjectNotFound:
            return []
