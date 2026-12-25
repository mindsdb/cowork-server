"""Fix my PR's Start: the one PR the Start box links must be open, in one of the Project's repositories, on a branch
of that repository, and opened by the account of the Project's GitHub connection.

Each refusal leaves nothing behind: Start checks the PR before it creates the work item, so a refused click makes no
work item, no ask and no branch. The check reads GitHub, so it runs outside the Start's write transaction, and a read
that fails refuses with ``pr_unreadable`` rather than counting as someone else's PR.
"""

from contextlib import closing
from typing import Literal, get_args

import httpx
from pydantic import BaseModel

from cowork.coding.git_transport import is_valid_branch_name
from cowork.coding.integrations import DeveloperIntegrationService, ProjectSourceOutOfScope
from cowork.coding.project_models import CodeProject, RepositoryResource
from cowork.coding.workspace import WorkspaceError
from cowork.db.scoped import LOCAL_SCOPE
from cowork.factory.connector_reads import (
    FactoryConnectorRefusal, ProjectGitHubScope, ProjectRepository, project_github_repository,
)
from cowork.factory.project_connections import connector_read_scope
from cowork.factory.work_item_contracts import SourceLink

#: Why Fix my PR's Start refused. Mirrored as PR_FIX_REFUSALS in cowork's src/shared/factory-contract.ts, which
#: gives each its line under the Start box.
PrFixRefusal = Literal[
    "pr_link_missing", "pr_out_of_project", "pr_unreadable", "pr_not_open", "pr_head_in_fork", "pr_not_yours",
]
PR_FIX_REFUSALS: tuple[PrFixRefusal, ...] = get_args(PrFixRefusal)

#: The errors a GitHub read raises for a provider that can't answer: none of them says whose PR it is.
_READ_ERRORS = (WorkspaceError, ProjectSourceOutOfScope, httpx.HTTPError, OSError, ValueError, KeyError, TypeError)


class PrFixRefused(Exception):
    def __init__(self, reason: PrFixRefusal) -> None:
        super().__init__(reason)
        self.reason = reason


class PrFixTarget(BaseModel):
    """The PR's repository in the Project, its branches and its title on GitHub."""

    resource_id: str
    repo: str
    number: int
    head: str
    base: str
    title: str | None = None


def pr_source(sources: list[SourceLink]) -> SourceLink | None:
    """The first GitHub PR the Start box's text links, in the order the text names them."""
    return next((source for source in sources if source.provider == "github" and source.kind == "pull_request"), None)


def _resource_id(*, project: CodeProject, target: ProjectRepository) -> str:
    for row in project.resources:
        if isinstance(row, RepositoryResource) and project_github_repository(row=row) == target:
            return row.id
    raise PrFixRefused("pr_out_of_project")


def check_own_pr(*, db_uri: str, project_id: str, sources: list[SourceLink]) -> PrFixTarget:
    """The PR the Start links, once each check passes; else ``PrFixRefused`` with the first check that failed."""
    source = pr_source(sources)
    if source is None:
        raise PrFixRefused("pr_link_missing")
    repo, _, number = source.ref.rpartition("#")
    try:
        project, _ = connector_read_scope(db_uri=db_uri, project_id=project_id)
        target, connection = ProjectGitHubScope(project=project).binding(repo=repo, origin="https://github.com")
    except FactoryConnectorRefusal as refusal:
        # A repository outside the Project, or one whose GitHub account the Project hasn't settled.
        raise PrFixRefused("pr_out_of_project" if str(refusal) == "out_of_scope" else "pr_unreadable") from None
    resource_id = _resource_id(project=project, target=target)
    url = f"{target.origin}/{target.repo}/pull/{number}"
    try:
        with closing(DeveloperIntegrationService(LOCAL_SCOPE)) as integrations:
            pr = integrations.pull_request_status(project, url, connection, github_origin=target.origin)
            login = integrations.github_login(project, connection, github_origin=target.origin)
    except _READ_ERRORS:
        raise PrFixRefused("pr_unreadable") from None
    if pr.detail or pr.author is None:
        raise PrFixRefused("pr_unreadable")
    if pr.state not in ("open", "draft"):
        raise PrFixRefused("pr_not_open")
    if pr.head_repository is None or pr.head_repository.casefold() != target.repo.casefold():
        raise PrFixRefused("pr_head_in_fork")
    # GitHub logins are unique without case.
    if pr.author.casefold() != login.casefold():
        raise PrFixRefused("pr_not_yours")
    if not is_valid_branch_name(pr.head_branch) or not is_valid_branch_name(pr.base_branch):
        raise PrFixRefused("pr_unreadable")
    return PrFixTarget(
        resource_id=resource_id, repo=target.repo, number=int(number), head=pr.head_branch, base=pr.base_branch,
        title=pr.title,
    )
