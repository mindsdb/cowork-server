"""Read the GitHub facts the local PR worker can store, through a Project's own accounts."""

from collections.abc import Callable, Iterator
from datetime import datetime
from functools import partial
from threading import Event
from typing import Any, Literal, NamedTuple

import httpx
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from cowork.coding.github_pull_requests import GitHubPullRequests
from cowork.coding.integrations import (
    DeveloperAccessRefused, DeveloperConnectionUnusable, DeveloperIntegrationService, DeveloperRequestRefused,
    ProjectSourceOutOfScope,
)
from cowork.coding.project_models import CodeProject
from cowork.coding.work_discovery import DeveloperItemNotFound
from cowork.coding.workspace import WorkspaceError
from cowork.factory.connector_reads import FactoryConnectorRefusal, ProjectGitHubScope, ProjectRepository
from cowork.services.connectors.developer_validation import DeveloperProviderUnavailable


class PRSnapshot(BaseModel):
    """CI is null on a branch listing or an incomplete CI read. An empty suite reads 'none'."""

    model_config = ConfigDict(frozen=True)

    origin: str = "https://github.com"
    repo: str
    number: int = Field(gt=0, strict=True)
    branch: str
    head_sha: str = ""
    state: Literal["draft", "open", "closed", "merged"]
    opened_at: AwareDatetime
    updated_at: AwareDatetime
    merged_at: AwareDatetime | None = None
    closed_at: AwareDatetime | None = None
    ci: Literal["pending", "passing", "failing", "none"] | None = None
    failing_checks: tuple[str, ...] = ()
    ci_updated_at: AwareDatetime | None = None


class _Repository(BaseModel):
    full_name: str


class _Head(BaseModel):
    ref: str
    sha: str = Field(pattern=r"^[a-fA-F0-9]{40}(?:[a-fA-F0-9]{24})?$")
    # GitHub returns null for the head repository of a deleted fork.
    repo: _Repository | None


class _Pull(BaseModel):
    number: int = Field(gt=0, strict=True)
    html_url: str
    head: _Head
    state: Literal["open", "closed"]
    draft: bool = False
    created_at: AwareDatetime
    updated_at: AwareDatetime
    merged_at: AwareDatetime | None
    closed_at: AwareDatetime | None

    def snapshot(self, *, target: ProjectRepository) -> PRSnapshot:
        url = f"{target.origin}/{target.repo}/pull/{self.number}"
        if url.casefold() != self.html_url.casefold():
            raise ProjectSourceOutOfScope("out_of_scope")
        state = self.state
        if self.merged_at is not None:
            state = "merged"
        elif self.state == "open" and self.draft:
            state = "draft"
        return PRSnapshot(
            origin=target.origin, repo=target.repo, number=self.number, branch=self.head.ref,
            head_sha=self.head.sha, state=state, opened_at=self.created_at, updated_at=self.updated_at,
            merged_at=self.merged_at, closed_at=self.closed_at,
        )


class DraftPullCreate(BaseModel):
    """The body of GitHub's create-a-pull-request call for a draft PR from ``head`` into ``base``."""

    model_config = ConfigDict(frozen=True)

    title: str
    body: str
    head: str
    base: str
    draft: Literal[True] = True


class _GitHubErrorDetail(BaseModel):
    """One check that failed: a custom check's own message, or the field and code of a standard one."""

    message: str | None = None
    field: str | None = None
    code: str | None = None

    def text(self) -> str:
        return self.message or " ".join(part for part in (self.field, self.code) if part)


class _GitHubRefusal(BaseModel):
    """GitHub's 422 body: a summary such as "Validation Failed", and a message per check that failed, such as "No
    commits between main and feature"."""

    message: str | None = None
    errors: list[_GitHubErrorDetail | str] = Field(default_factory=list)

    def reason(self) -> str:
        details = [error if isinstance(error, str) else error.text() for error in self.errors]
        said = "; ".join(detail for detail in details if detail)
        if self.message and said:
            return f"{self.message}: {said}"
        return self.message or said or "GitHub gave no reason"


class PullRequestRefused(Exception):
    """GitHub read the create-a-pull-request call and refused it; the text is GitHub's own reason."""


class PullRequestAccessRefused(FactoryConnectorRefusal):
    """GitHub refused the connection itself or answered not found, or the connection can't sign in. It reads as
    ``provider_unavailable``, and ``refused`` holds the error for a caller that names what the connection lacks."""

    def __init__(
        self, *, refused: DeveloperAccessRefused | DeveloperItemNotFound | DeveloperConnectionUnusable,
    ) -> None:
        super().__init__("provider_unavailable")
        self.refused = refused


class RepositoryAccess(NamedTuple):
    """What GitHub's read of a repository says before a push: its visibility, and what the connection's account
    may do there."""

    visibility: Literal["public", "private", "unknown"]
    #: GitHub's ``permissions.push`` for the connection's account; None when the answer holds no such field or the
    #: read failed. It describes the account's role, never a fine-grained token's own grants.
    push: bool | None = None
    #: True when GitHub answered the read with 401: it no longer accepts the connection.
    signed_out: bool = False


_Get = Callable[..., httpx.Response]
_Date = TypeAdapter(AwareDatetime)
_UNAVAILABLE = (WorkspaceError, httpx.HTTPError, OSError, ValueError, TypeError, KeyError, AttributeError)


def _rows(
    *, get: _Get, path: tuple[str, ...], key: str | None = None, filters: dict[str, str] | None = None,
) -> Iterator[dict[str, Any]]:
    """Request each page at the bound repository; GitHub's Link header never supplies a destination."""
    page = 1
    count = 0
    while True:
        response = get(path=path, params={**(filters or {}), "per_page": 100, "page": page})
        payload = response.json()
        rows = payload[key] if key is not None else payload
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            raise ValueError("Invalid GitHub collection")
        yield from rows
        count += len(rows)
        more = "next" in response.links or (key is not None and payload.get("total_count", 0) > count)
        if not more:
            return
        if not rows:
            raise ValueError("Incomplete GitHub collection")
        page += 1


def _with_ci(*, get: _Get, pr: PRSnapshot) -> PRSnapshot:
    commit = ("commits", pr.head_sha)
    checks = list(_rows(get=get, path=(*commit, "check-runs"), key="check_runs"))
    statuses = list(_rows(get=get, path=(*commit, "status"), key="statuses"))
    # The combined-status endpoint returns the latest status for each context.
    status_states = {status["state"] for status in statuses}
    if status_states - {"success", "pending", "failure", "error"} or any(not run.get("status") for run in checks):
        raise ValueError("Invalid GitHub CI state")
    combined_state = "failure" if status_states & {"failure", "error"} else (
        "pending" if "pending" in status_states else "success"
    )
    state = GitHubPullRequests.ci_state(
        checks={"check_runs": checks}, combined={"statuses": statuses, "state": combined_state},
    )
    failing = {
        run["name"] for run in checks
        if GitHubPullRequests.check_state(status=run["status"], conclusion=run.get("conclusion")) == "failing"
    }
    failing.update(status["context"] for status in statuses if status["state"] in {"failure", "error"})
    clocks: list[datetime] = []
    for row in (*checks, *statuses):
        for key in ("updated_at", "completed_at", "started_at", "created_at"):
            if row.get(key):
                clocks.append(_Date.validate_python(row[key]))
    return PRSnapshot(
        **pr.model_dump(exclude={"ci", "failing_checks", "ci_updated_at"}),
        ci=state, failing_checks=tuple(sorted(failing)), ci_updated_at=max(clocks, default=pr.updated_at),
    )


class FactoryPRProvider:
    def __init__(
        self, *, project: CodeProject, integrations: DeveloperIntegrationService, stop: Event | None = None,
    ) -> None:
        self.stop = stop
        self.project = project
        self.integrations = integrations
        self.scope = ProjectGitHubScope(project=project)

    def _repository(self, *, repo: str | ProjectRepository) -> tuple[ProjectRepository, _Get]:
        if isinstance(repo, ProjectRepository):
            if repo not in self.scope.repositories:
                raise FactoryConnectorRefusal("out_of_scope")
            target, connection = repo, self.scope.connection(target=repo)
        else:
            target, connection = self.scope.binding(repo=repo)
        return target, partial(self._get, target=target, connection=connection)

    def _get(
        self, *, target: ProjectRepository, connection: str, path: tuple[str, ...],
        params: dict[str, str | int] | None = None,
    ) -> httpx.Response:
        # A shutdown waits for the synchronous read in flight. Do not start its next page or CI read.
        if self.stop is not None and self.stop.is_set():
            raise FactoryConnectorRefusal("poll_stopped")
        return self.integrations.project_repository_get(
            project=self.project, origin=target.origin, repo=target.repo, connection_name=connection,
            path=path, params=params,
        )

    def list_branch(
        self, *, repo: str | ProjectRepository, branch: str, state: Literal["all", "open"] = "all",
    ) -> list[PRSnapshot]:
        """The PRs on ``branch`` from the repository itself, never a fork: every one, or only the open and draft ones."""
        target, get = self._repository(repo=repo)
        owner = target.repo.split("/")[0]
        result = []
        try:
            for row in _rows(get=get, path=("pulls",), filters={"state": state, "head": f"{owner}:{branch}"}):
                pull = _Pull.model_validate(row)
                if pull.head.ref != branch or not pull.head.repo or pull.head.repo.full_name.casefold() != target.repo.casefold():
                    continue
                result.append(pull.snapshot(target=target))
        except ProjectSourceOutOfScope:
            raise FactoryConnectorRefusal("out_of_scope") from None
        except (DeveloperAccessRefused, DeveloperItemNotFound, DeveloperConnectionUnusable) as refused:
            raise PullRequestAccessRefused(refused=refused) from None
        except _UNAVAILABLE:
            raise FactoryConnectorRefusal("provider_unavailable") from None
        return result

    def visibility(self, *, repo: str | ProjectRepository) -> Literal["public", "private", "unknown"]:
        """The repository's visibility as GitHub reads it now: ``unknown`` when the read fails, and ``private``
        for an internal repository, which only its enterprise's members see."""
        return self.access(repo=repo).visibility

    def access(self, *, repo: str | ProjectRepository) -> RepositoryAccess:
        """One read of the repository: its visibility, the account's ``permissions.push``, and whether GitHub answered
        401. Any other failed read is ``unknown``, with the push unknown too."""
        try:
            target, get = self._repository(repo=repo)
            payload = get(path=()).json()
        except DeveloperAccessRefused as refused:
            return RepositoryAccess(visibility="unknown", signed_out=refused.response.status_code == 401)
        except (FactoryConnectorRefusal, *_UNAVAILABLE):
            return RepositoryAccess(visibility="unknown")
        if not isinstance(payload, dict) or not isinstance(payload.get("private"), bool):
            return RepositoryAccess(visibility="unknown")
        visibility = ("public" if payload["private"] is False and payload.get("visibility", "public") == "public"
                      else "private")
        permissions = payload.get("permissions")
        push = permissions.get("push") if isinstance(permissions, dict) else None
        return RepositoryAccess(visibility=visibility, push=push if isinstance(push, bool) else None)

    def open_draft(
        self, *, repo: ProjectRepository, head: str, base: str, title: str, body: str,
    ) -> PRSnapshot:
        """Open a draft PR from ``head`` into ``base`` in the repository itself. GitHub's 422, such as for a branch
        with no commit past ``base`` or a PR already open on the same head and base, raises ``PullRequestRefused``
        with GitHub's reason; any other refusal raises its ``WorkspaceError`` for the caller to name."""
        target, _ = self._repository(repo=repo)
        if self.stop is not None and self.stop.is_set():
            raise FactoryConnectorRefusal("poll_stopped")
        try:
            response = self.integrations.project_repository_post(
                project=self.project, origin=target.origin, repo=target.repo,
                connection_name=self.scope.connection(target=target),
                path=("pulls",), body=DraftPullCreate(title=title, body=body, head=head, base=base),
            )
            pull = _Pull.model_validate(response.json())
            if pull.head.ref != head:
                raise ProjectSourceOutOfScope("out_of_scope")
            return pull.snapshot(target=target)
        except ProjectSourceOutOfScope:
            raise FactoryConnectorRefusal("out_of_scope") from None
        except DeveloperRequestRefused as refused:
            try:
                reason = _GitHubRefusal.model_validate_json(refused.response.content).reason()
            except ValidationError:
                reason = str(refused)
            raise PullRequestRefused(reason) from None
        except WorkspaceError:
            raise
        except (*_UNAVAILABLE, DeveloperProviderUnavailable):
            raise FactoryConnectorRefusal("provider_unavailable") from None

    def read_pr(
        self, *, repo: str | ProjectRepository, number: int, checked_closed_head: str | None = None,
    ) -> PRSnapshot:
        target, get = self._repository(repo=repo)
        try:
            pull = _Pull.model_validate(get(path=("pulls", str(number))).json())
            if pull.number != number:
                raise ProjectSourceOutOfScope("out_of_scope")
            pr = pull.snapshot(target=target)
        except ProjectSourceOutOfScope:
            raise FactoryConnectorRefusal("out_of_scope") from None
        except _UNAVAILABLE:
            raise FactoryConnectorRefusal("provider_unavailable") from None
        if pr.state == "closed" and pr.head_sha == checked_closed_head:
            # Reopening needs a fresh CI read. A still-closed PR on its checked head needs only metadata.
            return pr
        try:
            return _with_ci(get=get, pr=pr)
        except _UNAVAILABLE:
            # A failed check/status read leaves the worker its good PR metadata. It keeps the previous CI.
            return pr
