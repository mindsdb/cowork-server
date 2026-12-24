"""Who sees a project in MindsHub mode, and which project each person selected
(ENG-4943).

A project is private to its owner until they share it, with the same choices
as an artifact: everyone at the org (``org_allowed``), teams of the org
(``allowed_team_ids``) or people of the org (``allowed_user_ids``). Its
audience lives in the ``project_access`` table (cowork.models.project_access).
A project with no row is private to its ``created_by``; the org's General
(the one ``general`` row of an org) is org-wide and owned by nobody.

Each person, team and everyone a project is shared with has a role
(cowork.services.sharing_contract.ShareRole): a ``viewer`` reads it, an
``editor`` also runs tasks in it and changes its files and instructions, and
its owner does everything (ProjectViewer.role). The best role the caller
holds wins; one with no role reads as ``viewer``.

A project the caller can't see is not found, everywhere: ProjectService's
lookups filter by ``visible_projects`` / ``is_visible``. Org admins get no
extra read access. Desktop, the operator view and a personal partition are
never filtered (``visibility_applies``), and neither is a scope with no person
in it, which only background work holds.

The caller's MindsHub teams are the ones skill sharing reads
(cowork.services.mindshub_teams.fetch_mindshub_teams, cached per caller). A
request binds who the caller is (``bind_project_viewer``) without asking
MindsHub; the teams are read the first time a project shared only with teams
is checked, from the database unit's worker thread, or ahead of a check that
must not wait for MindsHub (``learn_teams``). Where they can't be read
the caller is in no team, which fails closed: they still see their own
projects, the org-wide ones and the ones naming them.

Each person also has a built-in private project of their own, "My
workspace" (``projects.name`` ``_general-<id>``, ENG-4943, renamed in
ENG-5823), a default project for new tasks (``is_default``: the built-in one
until they pick another private project), and their own selected project
(``project_selections``), instead of the org-wide ``Project.is_active`` flag.
A person's default is always private: only its owner picks it, never a
shared project, and it can't be shared while it is the default.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Literal
from uuid import UUID

from fastapi import Depends, Request

from cowork.db.scoped import ScopedSession, TenantScope, get_tenant_scope
from cowork.models.project import Project
from cowork.models.project_access import ProjectAccess, ProjectSelection
from cowork.principal import caller_bearer
from cowork.services.sharing_contract import (
    ORG_PRINCIPAL,
    ROLE_RANK,
    ShareRole,
    SharedKind,
    allows,
    best_role,
    joined_roles,
    role_or_viewer,
    split_roles,
    team_principal,
    user_principal,
)

logger = logging.getLogger(__name__)

AccessMode = Literal["private", "org", "specific"]

# What a person's built-in private project reads as until they rename it
# (ENG-5823). The org's General keeps its name.
OWN_DEFAULT_LABEL = "My workspace"


def visibility_applies(scope: TenantScope | None) -> bool:
    """Whether projects are filtered by who they are shared with: MindsHub
    mode, for a person. Desktop, the operator view, a personal partition and
    background work with no person keep seeing every project in scope."""
    return bool(scope is not None and scope.org_mode and scope.user_id)


def is_org_general(project: Project) -> bool:
    """The org's General: the one ``general`` row of an org, kept org-wide."""
    from cowork.services.projects import GENERAL_PROJECT

    return project.name == GENERAL_PROJECT


ORG_GENERAL_INSTRUCTIONS_REFUSAL = (
    "Only an organization admin can edit the organization's General project instructions"
)


def instructions_take_an_admin(project: Project) -> bool:
    """Whether ``project``'s instructions are an org admin's alone to change
    (ENG-5283): the org's General. Every member edits it, so its tasks and
    files are everyone's, but its instructions shape every member's tasks
    there, and nobody owns it to choose who may change them. Its recorded
    creator (whoever first reached the org) gets no say."""
    return is_org_general(project)


@dataclass(frozen=True)
class ProjectAudience:
    """Who one project is shared with, as its row records it (or its
    default, with no row)."""

    owner_user_id: str | None
    org_allowed: bool = False
    allowed_team_ids: tuple[str, ...] = ()
    allowed_user_ids: tuple[str, ...] = ()
    shared_notice: bool = False
    is_default: bool = False
    project_id: UUID | None = None
    # Each principal's role, by principal key (sharing_contract): only the
    # principals the audience names.
    roles: tuple[tuple[str, str], ...] = ()

    def role_of(self, principal: str) -> ShareRole:
        """``principal``'s role; ``viewer`` for one it gives none."""
        return role_or_viewer(dict(self.roles).get(principal))

    @property
    def mode(self) -> AccessMode:
        if self.org_allowed:
            return "org"
        if self.allowed_team_ids or self.allowed_user_ids:
            return "specific"
        return "private"


def audience_for(project: Project, row: ProjectAccess | None) -> ProjectAudience:
    """``project``'s audience: its row's, else private to its creator. The
    org's General is org-wide and nobody's, row or not. A project with no
    row and no recorded creator predates attribution; it stays org-wide, as
    the migration leaves such a project, so nothing disappears."""
    everyone_edits = ((ORG_PRINCIPAL, ShareRole.EDITOR.value),)
    if is_org_general(project):
        return ProjectAudience(
            owner_user_id=None, org_allowed=True, project_id=project.id, roles=everyone_edits
        )
    if row is None:
        org_wide = not project.created_by
        return ProjectAudience(
            owner_user_id=project.created_by,
            org_allowed=org_wide,
            project_id=project.id,
            roles=everyone_edits if org_wide else (),
        )
    team_ids = tuple(row.allowed_team_ids or ())
    user_ids = tuple(row.allowed_user_ids or ())
    return ProjectAudience(
        project_id=project.id,
        owner_user_id=row.owner_user_id or project.created_by,
        org_allowed=bool(row.org_allowed),
        allowed_team_ids=team_ids,
        allowed_user_ids=user_ids,
        shared_notice=bool(row.shared_notice),
        is_default=bool(row.is_default),
        roles=tuple(
            joined_roles(
                org_allowed=bool(row.org_allowed),
                team_ids=team_ids,
                user_ids=user_ids,
                org_role=row.org_role,
                team_roles=row.team_roles,
                user_roles=row.user_roles,
                kind=SharedKind.PROJECT,
            ).items()
        ),
    )


# ── who is asking ─────────────────────────────────────────────────────────


@dataclass
class ProjectViewer:
    """One person in MindsHub mode, as project visibility needs them. Their
    teams are read on first use (team_ids), at most once per request."""

    user_id: str | None
    org_id: str | None = None
    bearer_token: str = field(default="", repr=False)
    # Background work (acting_for_standing_work): projects the person set it
    # up in, whose team sharing counts while their teams can't be read.
    standing_project_ids: frozenset[UUID] = frozenset()
    _team_ids: frozenset[str] | None = field(default=None, repr=False)
    _teams_known: bool = field(default=False, repr=False)

    def owns(self, audience: ProjectAudience) -> bool:
        return bool(self.user_id and audience.owner_user_id and audience.owner_user_id == self.user_id)

    def named_in(self, audience: ProjectAudience) -> bool:
        return bool(self.user_id) and self.user_id.lower() in audience.allowed_user_ids

    def team_ids(self) -> frozenset[str]:
        if self._team_ids is None:
            self._team_ids, self._teams_known = _read_team_ids(self)
        return self._team_ids

    async def learn_teams(self) -> None:
        """Read the teams now, on the event loop, so ``team_ids`` answers from memory."""
        if self._team_ids is None:
            self._team_ids, self._teams_known = await _ask_team_ids(self)

    def teams_unanswered(self) -> bool:
        """Whether MindsHub was asked for the caller's teams and couldn't say, so a refusal may be wrong and a
        retry can help. False for a caller with no credential to ask with, whom a retry doesn't help."""
        return self._can_ask() and not self.teams_known()

    def may_edit_through_a_team(self, audience: ProjectAudience) -> bool:
        """Whether a team of the project could make the caller its editor, while MindsHub can't say which teams they
        are in."""
        return self.teams_unanswered() and any(
            allows(audience.role_of(team_principal(team)), ShareRole.EDITOR) for team in audience.allowed_team_ids
        )

    def _can_ask(self) -> bool:
        return bool(self.bearer_token and self.user_id and self.org_id)

    def teams_known(self) -> bool:
        """Whether MindsHub answered with the caller's teams. While it
        hasn't, a project shared only with teams reads as not visible, and
        nothing may be decided from that (give_back_stranded)."""
        self.team_ids()
        return self._teams_known

    def sees(self, audience: ProjectAudience) -> bool:
        """Owner, everyone, the caller named, or one of the caller's teams.
        The teams are asked for last, and only for a project shared with
        teams."""
        if self.owns(audience) or audience.org_allowed or self.named_in(audience):
            return True
        if not audience.allowed_team_ids:
            return False
        if not self.team_ids().isdisjoint(audience.allowed_team_ids):
            return True
        return self._standing_in(audience)

    def _standing_in(self, audience: ProjectAudience) -> bool:
        """Background work in a project shared with teams, while the
        person's teams can't be read (acting_for_standing_work)."""
        return audience.project_id in self.standing_project_ids and not self.teams_known()

    def role(self, audience: ProjectAudience) -> ShareRole | None:
        """The caller's role in a project with ``audience``: ``owner`` for
        its owner, else the best role among everyone's, their own and each
        of their teams'; None when it isn't shared with them. Background
        work whose person's teams can't be read
        (acting_for_standing_work) gets the narrowest role among the
        project's teams, never a wider one than any team holds."""
        if self.owns(audience):
            return ShareRole.OWNER
        held: list[ShareRole | None] = []
        if audience.org_allowed:
            held.append(audience.role_of(ORG_PRINCIPAL))
        if self.named_in(audience):
            held.append(audience.role_of(user_principal(self.user_id or "")))
        if audience.allowed_team_ids:
            mine = self.team_ids().intersection(audience.allowed_team_ids)
            held += [audience.role_of(team_principal(team)) for team in mine]
            if not mine and self._standing_in(audience):
                team_roles = [audience.role_of(team_principal(team)) for team in audience.allowed_team_ids]
                held.append(min(team_roles, key=ROLE_RANK.__getitem__))
        return best_role(held)

    def edits(self, audience: ProjectAudience) -> bool:
        """Whether the caller may run tasks in the project and change its
        files and instructions: its owner or an editor."""
        return allows(self.role(audience), ShareRole.EDITOR)


def _read_team_ids(viewer: ProjectViewer) -> tuple[frozenset[str], bool]:
    """``_ask_team_ids``, asked from the database unit's worker thread on the
    event loop that runs the request (anyio.from_thread). Anywhere else: no
    team, unknown."""
    if not viewer._can_ask():
        return frozenset(), False
    import anyio.from_thread

    try:
        return anyio.from_thread.run(_ask_team_ids, viewer)
    except RuntimeError:
        # Not on a worker thread of a running event loop: nothing to ask with.
        logger.debug("project visibility read no teams: no event loop to ask MindsHub from")
        return frozenset(), False


async def _ask_team_ids(viewer: ProjectViewer) -> tuple[frozenset[str], bool]:
    """The viewer's MindsHub teams, and whether MindsHub answered, read
    through the cache skill sharing reads them through. Without the caller's
    bearer, or while MindsHub can't be asked: no team, unknown."""
    if not viewer._can_ask():
        return frozenset(), False
    from cowork.services.mindshub_teams import fetch_mindshub_teams

    try:
        listing = await fetch_mindshub_teams(
            bearer_token=viewer.bearer_token, org_id=viewer.org_id or "", user_id=viewer.user_id or "",
        )
    except Exception:
        logger.warning("project visibility could not read the caller's teams", exc_info=True)
        return frozenset(), False
    if not listing.reachable:
        return frozenset(), False
    return listing.team_ids, True


_bound_viewer: ContextVar[ProjectViewer | None] = ContextVar("project_viewer", default=None)


async def bind_project_viewer(
    request: Request, scope: TenantScope = Depends(get_tenant_scope)
) -> None:
    """FastAPI dependency: who this request's caller is, for project
    visibility, bound for the request (its database units copy the context).
    No I/O: MindsHub is asked for the caller's teams only when a project
    shared with teams is checked. A coroutine, so it takes no thread."""
    if not visibility_applies(scope):
        return
    _bound_viewer.set(
        ProjectViewer(user_id=scope.user_id, org_id=scope.org_id, bearer_token=caller_bearer(request))
    )


@contextmanager
def acting_for_standing_work(scope: TenantScope, project_id: UUID | None) -> Iterator[None]:
    """Background work (a scheduled run, a channel's message) acting for the
    person who set it up in ``project_id``. There is no request to read their
    MindsHub teams with, so a project shared with teams counts as shared with
    them, as it was when they set the work up there. A project that is no
    longer shared with them at all (not with everyone, not naming them, with
    no team) is still refused."""
    if project_id is None or not visibility_applies(scope):
        yield
        return
    token = _bound_viewer.set(
        ProjectViewer(
            user_id=scope.user_id, org_id=scope.org_id, standing_project_ids=frozenset({project_id})
        )
    )
    try:
        yield
    finally:
        _bound_viewer.reset(token)


def current_viewer(scope: TenantScope) -> ProjectViewer:
    """The viewer the request bound for ``scope``'s person, else one whose
    teams are unknown (background work, a test calling a service)."""
    bound = _bound_viewer.get()
    if bound is not None and bound.user_id == scope.user_id and bound.org_id == scope.org_id:
        return bound
    return ProjectViewer(user_id=scope.user_id, org_id=scope.org_id)


async def learn_teams(scope: TenantScope) -> None:
    """Read the MindsHub teams of ``scope``'s person now, for the rest of the
    request, so a project check that holds a transaction or a lock never waits
    for MindsHub. It keeps what it read on the viewer the request bound."""
    if visibility_applies(scope):
        await current_viewer(scope).learn_teams()


# ── reads ─────────────────────────────────────────────────────────────────


def access_rows(session: ScopedSession, project_ids: Iterable[UUID] | None = None) -> dict[UUID, ProjectAccess]:
    """The audience rows of ``project_ids``, or of every project in scope."""
    stmt = session.select(ProjectAccess)
    if project_ids is not None:
        ids = list(dict.fromkeys(project_ids))
        if not ids:
            return {}
        stmt = stmt.where(ProjectAccess.project_id.in_(ids))  # type: ignore[attr-defined]
    return {row.project_id: row for row in session.exec(stmt).all()}


# Past this many projects, one read of every row in scope beats an IN list
# that long (and stays under SQLite's bound-parameter limit).
_IN_LIST_MAX = 500


def audiences(session: ScopedSession, projects: Iterable[Project]) -> dict[UUID, ProjectAudience]:
    """Each project's audience, read in one query."""
    projects = list(projects)
    if len(projects) < _IN_LIST_MAX:
        rows = access_rows(session, [p.id for p in projects])
    else:
        rows = access_rows(session)
    return {p.id: audience_for(p, rows.get(p.id)) for p in projects}


def project_audience(session: ScopedSession, project: Project) -> ProjectAudience:
    return audiences(session, [project])[project.id]


def visible_projects(session: ScopedSession, projects: Iterable[Project]) -> list[Project]:
    """``projects`` the session's person can see, in order; all of them where
    visibility doesn't apply."""
    projects = list(projects)
    if not visibility_applies(getattr(session, "scope", None)) or not projects:
        return projects
    viewer = current_viewer(session.scope)
    by_id = audiences(session, projects)
    return [p for p in projects if viewer.sees(by_id[p.id])]


def is_visible(session: ScopedSession, project: Project | None) -> bool:
    if project is None:
        return False
    return bool(visible_projects(session, [project]))


def visible_project_or_none(session: ScopedSession, project_id: UUID | None) -> Project | None:
    """The project by id when it is in scope and the person can see it. The
    one check every request path that names a project by id makes, so an
    invisible project is not found, as a missing one is."""
    if project_id is None:
        return None
    project = session.get(Project, project_id)
    return project if is_visible(session, project) else None


def lost_access(viewer: ProjectViewer, audience: ProjectAudience) -> bool:
    """Whether ``viewer`` can't see a project with ``audience``, and that is
    known. A project shared with teams reads as lost only once MindsHub has
    said which teams the viewer is in: an outage must never take anyone's
    work away."""
    if viewer.sees(audience):
        return False
    return not audience.allowed_team_ids or viewer.teams_known()


def has_lost_access(session: ScopedSession, project_id: UUID | None) -> bool:
    """Whether the session's person may no longer work in ``project_id``,
    which they may hold a conversation in from before it was unshared. False
    outside MindsHub mode."""
    if project_id is None or not visibility_applies(session.scope):
        return False
    project = session.get(Project, project_id)
    if project is None:
        return False
    return lost_access(current_viewer(session.scope), project_audience(session, project))


class ProjectRoleRefused(PermissionError):
    """A person who can see a project, but only as a ``viewer``, asked to
    change it: run a task in it, or change its files or instructions. A
    route answers 403 with its text."""


VIEWER_RUN_REFUSAL = "You can view this project but not run tasks in it. Ask its owner to make you an editor."
VIEWER_SCHEDULE_REFUSAL = (
    "You can view this project but not schedule tasks in it. Ask its owner to make you an editor."
)
VIEWER_WORK_ITEM_REFUSAL = "You can view this project but not add work to it. Ask its owner to make you an editor."
VIEWER_WRITE_REFUSAL = "You can view this project but not change its files. Ask its owner to make you an editor."


def edits_project(session: ScopedSession, project: Project, *, audience: ProjectAudience | None = None) -> bool:
    """Whether the session's person may run tasks in ``project`` and change
    its files and instructions: its owner or an editor. Outside MindsHub
    mode everyone in scope may, as before. ``audience`` is the project's,
    when the caller already read it."""
    if not visibility_applies(session.scope):
        return True
    return current_viewer(session.scope).edits(audience or project_audience(session, project))


def require_project_editor(session: ScopedSession, project_id: UUID | None, *, refusal: str) -> None:
    """ProjectRoleRefused (``refusal``) unless the session's person may
    change ``project_id`` (edits_project). A project that isn't there is left
    to the caller's own lookup."""
    if project_id is None or not visibility_applies(getattr(session, "scope", None)):
        return
    project = session.get(Project, project_id)
    if project is not None and not edits_project(session, project):
        raise ProjectRoleRefused(refusal)


def owns_project(session: ScopedSession, project: Project) -> bool:
    """Whether the session's person owns ``project``. Outside MindsHub mode
    everyone in scope does, as before."""
    if not visibility_applies(session.scope):
        return True
    return current_viewer(session.scope).owns(project_audience(session, project))


# ── each person's default project ─────────────────────────────────────────

DEFAULT_SHARING_REFUSAL = (
    "This project is your default for new tasks, which stay private. "
    "Pick another default project before you share it."
)
DEFAULT_MUST_BE_PRIVATE = (
    "Only a project that only you can see can be your default. Stop sharing it first."
)
DEFAULT_OWNER_REFUSAL = "Only the project's owner can make it their default."
DEFAULT_ORG_GENERAL_REFUSAL = "The organization's General project can't be a default project."
DEFAULT_UNAVAILABLE = "A default project is chosen in organizations only"


class DefaultProjectRefused(ValueError):
    """A default-project rule refused a change: making a project the
    default, or sharing the current default. ``status_code`` is what a
    route answers, ``str()`` its detail."""

    def __init__(self, detail: str, status_code: int) -> None:
        super().__init__(detail)
        self.status_code = status_code


def own_default_row(session: ScopedSession, user_id: str) -> ProjectAccess | None:
    """The access row of ``user_id``'s current default project, one per
    person per org (``uq_project_access_default_per_owner``)."""
    return session.exec(
        session.select(ProjectAccess).where(
            ProjectAccess.owner_user_id == user_id,  # type: ignore[arg-type]
            ProjectAccess.is_default.is_(True),  # type: ignore[union-attr]
        )
    ).first()


def stage_default(session: ScopedSession, project: Project, user_id: str) -> ProjectAccess:
    """Make ``project`` ``user_id``'s default; the caller checks the project
    may be one and commits. The old default's flag is cleared and flushed
    before the new one is set, so the partial unique index never sees two.
    A private project with no access row gets one naming its owner."""
    current = own_default_row(session, user_id)
    if current is not None and current.project_id == project.id:
        return current
    if current is not None:
        current.is_default = False
        session.add(current)
        session.flush()
    row = access_rows(session, [project.id]).get(project.id)
    if row is None:
        row = ProjectAccess(project_id=project.id, owner_user_id=user_id)
    row.owner_user_id = row.owner_user_id or user_id
    row.is_default = True
    session.add(row)
    session.flush()
    return row


def lock_project_row(session: ScopedSession, project_id: UUID) -> None:
    """Hold ``project_id``'s row until the transaction ends, as
    ProjectRepositoryService locks it: making a project the default and
    saving its sharing both take it first, before they read its access row,
    so on PostgreSQL one waits for the other and then sees what it wrote.
    SQLAlchemy renders no FOR UPDATE on SQLite, where there is no per-person
    mode."""
    session.exec(session.select(Project).where(Project.id == project_id).with_for_update()).first()


def refuse_default_change(session: ScopedSession, project: Project) -> None:
    """DefaultProjectRefused unless the session's person may make
    ``project`` their default: never the org's General (400), only its owner
    (403), and only while it is private (409)."""
    if is_org_general(project):
        raise DefaultProjectRefused(DEFAULT_ORG_GENERAL_REFUSAL, 400)
    audience = project_audience(session, project)
    if not current_viewer(session.scope).owns(audience):
        raise DefaultProjectRefused(DEFAULT_OWNER_REFUSAL, 403)
    if audience.mode != "private":
        raise DefaultProjectRefused(DEFAULT_MUST_BE_PRIVATE, 409)


# ── writes ────────────────────────────────────────────────────────────────


def stage_audience(
    session: ScopedSession,
    project: Project,
    *,
    owner_user_id: str | None,
    org_allowed: bool,
    team_ids: Iterable[str],
    user_ids: Iterable[str],
    roles: Mapping[str, str],
) -> ProjectAccess:
    """Stage ``project``'s audience and each principal's role (by principal
    key, sharing_contract.checked_roles); the caller commits. Any save
    clears the migration's notice: the owner has chosen. The owner's default
    project stays private (DefaultProjectRefused, 409)."""
    team_ids, user_ids = tuple(team_ids), tuple(user_ids)
    row = access_rows(session, [project.id]).get(project.id)
    if row is not None and row.is_default and (org_allowed or team_ids or user_ids):
        raise DefaultProjectRefused(DEFAULT_SHARING_REFUSAL, 409)
    if row is None:
        row = ProjectAccess(project_id=project.id, owner_user_id=owner_user_id)
    row.owner_user_id = row.owner_user_id or owner_user_id
    row.org_allowed = bool(org_allowed)
    row.allowed_team_ids = list(team_ids)
    row.allowed_user_ids = list(user_ids)
    row.org_role, row.team_roles, row.user_roles = split_roles(roles, kind=SharedKind.PROJECT)
    row.shared_notice = False
    session.add(row)
    return row


def dismiss_notice(session: ScopedSession, project: Project) -> None:
    row = access_rows(session, [project.id]).get(project.id)
    if row is not None and row.shared_notice:
        row.shared_notice = False
        session.add(row)
        session.commit()


# ── each person's selection ───────────────────────────────────────────────


def selection_for(session: ScopedSession, user_id: str) -> ProjectSelection | None:
    return session.exec(
        session.select(ProjectSelection).where(ProjectSelection.user_id == user_id)  # type: ignore[arg-type]
    ).first()


def stage_selection(session: ScopedSession, project: Project, active: bool) -> None:
    """Select ``project`` for the session's person, or clear their selection
    of it. Nobody else's selection changes. The caller commits."""
    user_id = session.scope.user_id
    if not user_id:
        return
    row = selection_for(session, user_id)
    if active:
        if row is None:
            row = ProjectSelection(project_id=project.id, user_id=user_id)
        row.project_id = project.id
        session.add(row)
    elif row is not None and row.project_id == project.id:
        session.delete(row)


def selected_project_id(session: ScopedSession, *, default_id: UUID | None) -> UUID | None:
    """The project the session's person selected, while they can still see
    it; else ``default_id``, their default project."""
    user_id = session.scope.user_id
    row = selection_for(session, user_id) if user_id else None
    if row is not None and visible_project_or_none(session, row.project_id) is not None:
        return row.project_id
    return default_id


# ── what the API shows ────────────────────────────────────────────────────


def can_share(project: Project, audience: ProjectAudience, user_id: str | None) -> bool:
    """Whether ``user_id`` may change who ``project`` is shared with: its
    owner, on any project but the org's General, a person's built-in "My
    workspace" and their current default (ENG-5823), which all stay as they
    are."""
    from cowork.services.projects import is_own_general

    return bool(
        user_id
        and audience.owner_user_id == user_id
        and not is_org_general(project)
        and not is_own_general(project.name)
        and not audience.is_default
    )


def can_set_default(project: Project, audience: ProjectAudience, user_id: str | None) -> bool:
    """Whether ``user_id`` may make ``project`` their default (ENG-5823):
    its owner, while only they can see it, never the org's General. True
    for the current default too."""
    return bool(
        user_id
        and audience.owner_user_id == user_id
        and not is_org_general(project)
        and audience.mode == "private"
    )


def access_view(audience: ProjectAudience, viewer: ProjectViewer) -> dict:
    """The ``access`` block of a project payload. Who it is shared with, each
    one's role, and the migration's notice, are listed to the owner only;
    ``role`` is the caller's own (ProjectViewer.role)."""
    is_owner = viewer.owns(audience)
    role = viewer.role(audience)
    return {
        "mode": audience.mode,
        "owner_user_id": audience.owner_user_id,
        "is_owner": is_owner,
        "role": role.value if role is not None else None,
        "org_allowed": audience.org_allowed,
        "allowed_team_ids": list(audience.allowed_team_ids) if is_owner else [],
        "allowed_user_ids": list(audience.allowed_user_ids) if is_owner else [],
        "roles": dict(audience.roles) if is_owner else {},
        "shared_notice": audience.shared_notice if is_owner else False,
    }


def local_access_view(project: Project) -> dict:
    """The ``access`` block where sharing doesn't apply (desktop, a personal
    partition): every project in scope is the caller's to use, as before, and
    the client shows no Share button there."""
    return {
        "mode": "private",
        "owner_user_id": project.created_by,
        "is_owner": True,
        "role": ShareRole.OWNER.value,
        "org_allowed": False,
        "allowed_team_ids": [],
        "allowed_user_ids": [],
        "roles": {},
        "shared_notice": False,
    }
