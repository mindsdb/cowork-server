from __future__ import annotations

import base64
import logging
import re
import socket
from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

import httpx
from anton.core.mcp.servers import mcp_server_url
from pydantic import BaseModel

from cowork.coding.contracts import LinearIssueContext, SourceAttachment, SourceComment
from cowork.coding.git_transport import GitConfigEntry, with_git_config
from cowork.coding.github_pull_requests import GitHubPullRequests
from cowork.coding.project_models import (
    CodeProject,
    DeliveryRecord,
    IntegrationStatus,
    ProjectConnection,
    RepositoryResource,
    PublishRequest,
    PullRequestActionRequest,
    PullRequestStatus,
    SourceActionRequest,
    SourceContext,
    SourceContextRequest,
    WorkItemPage,
    WorkItemSearchRequest,
    WorkItemSummary,
)
from cowork.coding.work_discovery import DeveloperItemNotFound, DeveloperWorkDiscovery, ProjectSourceOutOfScope
from cowork.coding.repository_discovery import GitHubRepositoryPage, github_repositories
from cowork.coding.workspace import WorkspaceError
from cowork.db.scoped import TenantScope, scope_for_background_context
from cowork.services.connectors.connections import ConnectionsService
from cowork.services.connectors.developer_validation import (
    DeveloperCredentialError,
    DeveloperProviderUnavailable,
    PinnedHostError,
    PinnedHostTransport,
    require_public_host,
)
from cowork.services.connectors.identity import (
    CREDENTIAL_FIELDS,
    credential_field as credential_field,
    fine_grained_github_token,
)

logger = logging.getLogger(__name__)

_LINEAR_RELATION_LIMIT = 50


def _linear_context(*, issue: dict[str, Any]) -> LinearIssueContext:
    """Linear stores a related link in either direction. A blocking link runs from issue to relatedIssue."""
    related: list[str] = []
    blocks: list[str] = []
    blocked_by: list[str] = []
    truncated = False
    for field, peer, blocking in (
        ("relations", "relatedIssue", blocks),
        ("inverseRelations", "issue", blocked_by),
    ):
        page = issue[field]
        nodes, more = page["nodes"], page["pageInfo"]["hasNextPage"]
        if not isinstance(nodes, list) or not isinstance(more, bool):
            raise WorkspaceError("Linear returned an incomplete issue relation page")
        truncated |= more or len(nodes) > _LINEAR_RELATION_LIMIT
        for node in nodes[:_LINEAR_RELATION_LIMIT]:
            kind = node["type"]
            if kind in ("duplicate", "similar"):
                continue
            if kind not in ("related", "blocks"):
                raise WorkspaceError("Linear returned an unknown relation type")
            targets = related if kind == "related" else blocking
            targets.append(node[peer]["identifier"])
    parent = issue["parent"]
    if parent is not None and not parent["identifier"]:
        raise WorkspaceError("Linear returned an incomplete parent")
    return LinearIssueContext(
        updated_at=issue["updatedAt"],
        parent=parent["identifier"] if parent is not None else None,
        related=list(dict.fromkeys(related)),
        blocks=list(dict.fromkeys(blocks)),
        blocked_by=list(dict.fromkeys(blocked_by)),
        relations_truncated=truncated,
    )


def code_provider_mcp_url(provider: str) -> str | None:
    return mcp_server_url(provider) if provider in {"github", "linear"} else None


def github_base_url(*, fields: Mapping[str, Any]) -> str:
    """A GitHub connection's base URL, github.com when it names none."""
    return str(fields.get("base_url") or fields.get("url") or "https://github.com").rstrip("/")


def github_host(*, fields: Mapping[str, Any]) -> str | None:
    """The host of a GitHub connection's base URL, or None when that isn't a
    valid HTTPS URL. Any host but github.com is a GitHub Enterprise Server,
    which has no hosted MCP server."""
    try:
        parsed = urlparse(github_base_url(fields=fields))
    except ValueError:
        return None
    host = (parsed.hostname or "").casefold()
    return host if parsed.scheme == "https" and host else None


def github_origin_matches(*, fields: Mapping[str, Any], origin: str) -> bool:
    """Whether a GitHub connection's base URL is ``origin``'s scheme, host and port, the only origin it may serve."""
    base = httpx.URL(str(fields.get("base_url") or fields.get("url") or "https://github.com"))
    remote = httpx.URL(origin)
    return (base.scheme, base.host, base.port) == (remote.scheme, remote.host, remote.port)


class DeveloperConnectionUnusable(WorkspaceError):
    """The Project's connection has no credential the developer tool would take: it is gone, or needs a reconnect."""


class DeveloperAccessRefused(WorkspaceError):
    """The connected developer tool refused the credential with HTTP 401 or 403. ``response`` holds the body that says
    why, for a caller that knows the provider's error shape."""

    def __init__(self, message: str, *, response: httpx.Response) -> None:
        super().__init__(message)
        self.response = response

    @property
    def github_message(self) -> str:
        """GitHub's own refusal message, or an empty string for any other response shape."""
        try:
            body = self.response.json()
        except ValueError:
            return ""
        message = body.get("message") if isinstance(body, dict) else None
        return message if isinstance(message, str) else ""


class DeveloperRequestRefused(WorkspaceError):
    """The connected developer tool read the request and refused it, with HTTP 422 or with a GraphQL error. ``response``
    holds the body that says why, for a caller that knows the provider's error shape."""

    def __init__(self, message: str, *, response: httpx.Response) -> None:
        super().__init__(message)
        self.response = response


@dataclass(frozen=True)
class SlackTarget:
    channel: str
    thread_ts: str | None


@dataclass(frozen=True)
class GitPushCredentials:
    remote_url: str
    #: The Git environment for every clone, fetch and push with this auth. The auth stays in this process's
    #: environment and scoped to ``remote_url``. Git follows no redirect, so the token never reaches another host or
    #: the repository's saved config. Git asks no credential helper, so when GitHub refuses the token, Git neither
    #: falls back to a login the user's helper stores nor tells that helper to erase it.
    environment: dict[str, str]


def local_repository_credentials(project: CodeProject, resource: RepositoryResource) -> GitPushCredentials:
    """Resolve credentials at use time, only on the local desktop execution plane."""
    if not any(
        connection.provider == "github" and connection.name == resource.connector_name
        for connection in project.connections
    ):
        raise WorkspaceError("Add this repository's GitHub connection to the Code Project before starting a task")
    integration = DeveloperIntegrationService(scope_for_background_context())
    try:
        return integration.git_push_credentials(project, resource.source_url or "", resource.connector_name)
    finally:
        integration.close()


class LinkedFileTooLarge(WorkspaceError):
    """A file a developer tool stores is over the size the caller takes."""


class DeveloperIntegrationService:
    """Agent-neutral reads and explicit, user-confirmed developer-tool writes."""

    def __init__(
        self,
        scope: TenantScope | None,
        transport: httpx.BaseTransport | None = None,
        resolver: Callable[..., list[tuple]] = socket.getaddrinfo,
    ) -> None:
        self.connections = ConnectionsService(scope)
        self.record_draft_pr_refusals = False
        self._egress = PinnedHostTransport(transport or httpx.HTTPTransport(), resolver)
        # As with httpx itself, a caller-supplied transport owns routing and bypasses environment proxies.
        self.client = self._egress.client(timeout=20.0, follow_redirects=True, trust_env=transport is None)
        self._resolver = resolver

    def close(self) -> None:
        self.client.close()

    def statuses(self, project: CodeProject) -> list[IntegrationStatus]:
        available = {(item.engine, item.name): item for item in self.connections.list()}
        result: list[IntegrationStatus] = []
        for configured in project.connections:
            connection = available.get((configured.provider, configured.name))
            if connection is None:
                status, detail = "missing", "Connection is no longer available"
            elif connection.status == "needs_reconnect":
                status, detail = "reconnect", "Reconnect to continue using this tool"
            else:
                status, detail = "connected", ""
            result.append(
                IntegrationStatus(
                    provider=configured.provider,
                    connection_name=configured.name,
                    label=configured.label or (connection.display_name if connection else None) or configured.name,
                    status=status,
                    detail=detail,
                )
            )
        return result

    def read(
        self, project: CodeProject | None, request: SourceContextRequest, *,
        github_origin: str | None = None, linear_team: str | None = None, include_linear_context: bool = False,
    ) -> SourceContext:
        scoped = github_origin is not None or linear_team is not None
        if (scoped and project is None) or (include_linear_context and linear_team is None):
            raise ProjectSourceOutOfScope("out_of_scope")
        connection, fields = (
            self._connection(project, request.provider, request.connection_name, exact=scoped)
            if project is not None
            else self._account_connection(request.provider, request.connection_name)
        )
        if request.provider == "github":
            if github_origin is not None:
                self._check_github_origin(fields=fields, origin=github_origin)
            return self._read_github(request, connection, fields, scoped=github_origin is not None)
        if request.provider == "linear":
            return self._read_linear(request, connection, fields, team=linear_team, include_context=include_linear_context)
        return self._read_slack(request, connection, fields)

    def hosted_mcp_token(self, project: CodeProject, connection: ProjectConnection) -> str | None:
        """The credential for the provider's own hosted MCP server, or None when it cannot reach one."""
        _, fields = self._connection(project, connection.provider, connection.name)
        if connection.provider == "linear":
            return self._secret(fields, *CREDENTIAL_FIELDS["linear"])
        if connection.provider == "github":
            _, token, host = self._github_credentials(fields)
            # GitHub hosts its server for github.com only, not Enterprise Server.
            return token if host == "github.com" else None
        return None

    def search(self, project: CodeProject | None, request: WorkItemSearchRequest) -> WorkItemPage:
        # Discovery is account-scoped: opening the picker must not silently
        # mutate a project. The chosen account is added to the project only
        # when the user actually links one of its work items.
        connection, fields = self._account_connection(request.provider, request.connection_name)
        discovery = DeveloperWorkDiscovery(self._request)
        if request.provider == "github":
            api, token, _ = self._github_credentials(fields)
            return discovery.github(
                api=api,
                token=token,
                query=request.query,
                limit=request.limit,
                connection_name=connection.name,
            )
        return discovery.linear(
            token=self._secret(fields, "access_token", "api_key", "token"),
            query=request.query,
            limit=request.limit,
            connection_name=connection.name,
        )

    def repositories(self, connection_name: str, page: int = 1) -> GitHubRepositoryPage:
        connection, fields = self._account_connection("github", connection_name)
        api, token, host = self._github_credentials(fields)
        return github_repositories(
            self._request, api=api, token=token, host=host, connection_name=connection.name, page=page,
        )

    def search_project_repositories(
        self, *, project: CodeProject, connection_name: str, origin: str, repos: list[str],
        query: str, limit: int, linked_refs: set[str],
    ) -> list[WorkItemSummary]:
        _, fields = self._connection(project, "github", connection_name, exact=True)
        self._check_github_origin(fields=fields, origin=origin)
        api, token, _ = self._github_credentials(fields)
        return DeveloperWorkDiscovery(partial(self._request, allow_redirects=False)).project_repositories(
            api=api, token=token, origin=origin, repos=repos, connection_name=connection_name,
            query=query, limit=limit, linked_refs=linked_refs,
        )

    def search_project_team(
        self, *, project: CodeProject, connection_name: str, team: str, query: str, limit: int,
        linked_refs: dict[str, set[str]],
    ) -> list[WorkItemSummary]:
        _, fields = self._connection(project, "linear", connection_name, exact=True)
        return DeveloperWorkDiscovery(partial(self._request, allow_redirects=False)).project_team(
            token=self._linear_authorization(fields=fields), connection_name=connection_name,
            team=team, query=query, limit=limit, linked_refs=linked_refs,
        )

    def project_linear_graphql(
        self, *, project: CodeProject, connection_name: str, query: str, variables: dict[str, Any],
    ) -> dict[str, Any]:
        """Run one project-scoped operation on Linear's fixed API origin with the selected credential."""
        call = self.pin_project_linear_graphql(project=project, connection_name=connection_name)
        return call(query=query, variables=variables)

    def pin_project_linear_graphql(self, *, project: CodeProject, connection_name: str) -> Callable[..., dict[str, Any]]:
        """Use one selected account for a bounded sequence of reads and writes, even if the name is reconnected."""
        _, fields = self._connection(project, "linear", connection_name, exact=True)
        return partial(self._linear_graphql, authorization=self._linear_authorization(fields=fields))

    def pin_project_linear_image(self, *, project: CodeProject, connection_name: str) -> Callable[..., bytes]:
        """Read the private files Linear stores with the one selected account."""
        _, fields = self._connection(project, "linear", connection_name, exact=True)
        return partial(self._linear_image, authorization=self._linear_authorization(fields=fields))

    def _linear_image(self, *, authorization: str, url: str, max_bytes: int) -> bytes:
        """The file's bytes. The credential goes to Linear's own file host alone, so a redirect is refused."""
        target = urlparse(url)
        if (target.scheme, target.netloc) != ("https", "uploads.linear.app"):
            raise ProjectSourceOutOfScope("out_of_scope")
        data = bytearray()
        try:
            with self.client.stream("GET", url, follow_redirects=False,
                                    headers={"Authorization": authorization}) as response:
                if response.status_code != 200:
                    raise WorkspaceError(f"The connected developer tool returned HTTP {response.status_code}")
                for chunk in response.iter_bytes():
                    data += chunk
                    if len(data) > max_bytes:
                        raise LinkedFileTooLarge("The linked file is too large")
        except (httpx.HTTPError, httpx.InvalidURL) as error:
            raise WorkspaceError("The connected developer tool is currently unavailable") from error
        return bytes(data)

    def _linear_graphql(self, *, authorization: str, query: str, variables: dict[str, Any]) -> dict[str, Any]:
        response = self._request(
            "POST", "https://api.linear.app/graphql", allow_redirects=False, graphql_errors=True,
            headers={"Authorization": authorization},
            json={"query": query, "variables": variables},
        )
        result = response.json()
        if not isinstance(result, dict) or not isinstance(result.get("data"), dict):
            raise WorkspaceError("Linear returned an incomplete result")
        return result["data"]

    def _account_connection(
        self,
        provider: str,
        requested_name: str | None,
    ) -> tuple[ProjectConnection, dict[str, Any]]:
        candidates = [item for item in self.connections.list() if item.engine == provider]
        summary = next((item for item in candidates if item.name == requested_name), None) if requested_name else None
        if not requested_name and len(candidates) == 1:
            summary = candidates[0]
        provider_label = "GitHub" if provider == "github" else provider.title()
        if summary is None:
            if candidates:
                raise WorkspaceError(f"Choose which {provider_label} connection to use")
            raise WorkspaceError(f"Connect {provider_label} in Cowork before searching its work")
        fields = self.connections.runtime_fields(provider, summary.name)
        if fields is None:
            raise WorkspaceError(f"The {provider_label} connection is unavailable")
        if fields.get("status") == "needs_reconnect":
            raise WorkspaceError(f"Reconnect {provider_label} before searching its work")
        return ProjectConnection(
            provider=provider,
            name=summary.name,
            label=summary.user_label or summary.display_name or summary.name,
        ), fields

    def publish(self, project: CodeProject, request: PublishRequest) -> DeliveryRecord:
        if not request.confirmed:
            raise WorkspaceError("Confirm this external update before publishing it")
        connection, fields = self._connection(project, request.provider, request.connection_name)
        if request.provider == "github":
            external_url = self._publish_github(request, fields)
        elif request.provider == "linear":
            external_url = self._publish_linear(request, fields)
        else:
            external_url = self._publish_slack(request, fields)
        return DeliveryRecord(
            provider=request.provider,
            action=request.action,
            target_url=request.target_url,
            status="published",
            external_url=external_url,
            detail=f"Published with {connection.label or connection.name}",
        )

    def complete_source(self, project: CodeProject, request: SourceActionRequest) -> DeliveryRecord:
        if not request.confirmed:
            raise WorkspaceError("Confirm this external work-item update before publishing it")
        connection, fields = self._connection(project, request.provider, request.connection_name)
        if request.provider == "github":
            self._complete_github_source(request, fields)
        else:
            self._complete_linear_source(request, fields)
        return DeliveryRecord(
            provider=request.provider,
            action="complete_source",
            target_url=request.target_url,
            status="published",
            external_url=request.target_url,
            detail=f"Marked complete with {connection.label or connection.name}",
            connection_name=connection.name,
        )

    def create_draft_pull_request(
        self,
        project: CodeProject,
        *,
        repository_url: str,
        title: str,
        body: str,
        head: str,
        base_branch: str,
        connection_name: str | None,
    ) -> str:
        """Create a draft PR through a project-scoped GitHub connection."""
        _, fields = self._connection(project, "github", connection_name)
        api, token, host = self._github_credentials(fields)
        owner, repository = self._github_repository(repository_url, host)
        headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
        existing = self._request(
            "GET",
            f"{api}/repos/{owner}/{repository}/pulls",
            headers=headers,
            params={"state": "all", "head": f"{owner}:{head}", "per_page": 10},
        ).json()
        existing_items = existing if isinstance(existing, list) else []
        for item in existing_items:
            if str((item.get("head") or {}).get("ref") or "") == head and item.get("html_url"):
                return str(item["html_url"])
        response = self._request(
            "POST",
            f"{api}/repos/{owner}/{repository}/pulls",
            headers=headers,
            json={"title": title, "body": body, "head": head, "base": base_branch, "draft": True},
        )
        payload = response.json()
        external_url = payload.get("html_url")
        if not isinstance(external_url, str) or not external_url:
            raise WorkspaceError("GitHub created the draft pull request without returning its link")
        return external_url

    def git_push_credentials(
        self,
        project: CodeProject,
        repository_url: str,
        connection_name: str | None = None,
    ) -> GitPushCredentials:
        """Create ephemeral Git HTTP auth without putting a token in argv or persisted state."""
        _, fields = self._connection(project, "github", connection_name)
        return self._git_credentials(fields=fields, repository_url=repository_url)

    def git_clone_credentials(self, *, repository_url: str, connection_name: str) -> GitPushCredentials:
        """Git HTTP auth for cloning one repository through the GitHub account
        the person picked, whether or not a Project holds that account."""
        _, fields = self._account_connection("github", connection_name)
        return self._git_credentials(fields=fields, repository_url=repository_url)

    def _git_credentials(self, *, fields: dict[str, Any], repository_url: str) -> GitPushCredentials:
        """Git HTTP auth for one repository from a GitHub connection's fields,
        with the token in Git's environment, never in argv or saved config."""
        _, token, host = self._github_credentials(fields)
        if host != "github.com":
            try:
                require_public_host(host, self._resolver)
            except (DeveloperCredentialError, DeveloperProviderUnavailable) as exc:
                raise WorkspaceError(str(exc)) from exc
        owner, repository = self._github_repository(repository_url, host)
        base = str(fields.get("base_url") or fields.get("url") or "https://github.com").rstrip("/")
        parsed = urlparse(base)
        remote_url = f"{parsed.scheme}://{parsed.netloc}/{owner}/{repository}.git"
        encoded = base64.b64encode(f"x-access-token:{token}".encode()).decode()
        return GitPushCredentials(remote_url=remote_url, environment=with_git_config(environment={}, entries=(
            GitConfigEntry(key=f"http.{remote_url}.extraHeader", value=f"Authorization: Basic {encoded}"),
            # An empty value clears every helper the user's config files name.
            GitConfigEntry(key="credential.helper", value=""),
            GitConfigEntry(key="http.followRedirects", value="false"),
        )))

    def project_repository_get(
        self, *, project: CodeProject, origin: str, repo: str, connection_name: str,
        path: tuple[str, ...], params: dict[str, str | int] | None = None,
    ) -> httpx.Response:
        """GET one repository, or a resource inside it, with its exact Project account. An empty ``path`` reads
        the repository itself."""
        return self._project_repository_request(
            "GET", project=project, origin=origin, repo=repo, connection_name=connection_name, path=path, params=params,
        )

    def project_repository_post(
        self, *, project: CodeProject, origin: str, repo: str, connection_name: str,
        path: tuple[str, ...], body: BaseModel,
    ) -> httpx.Response:
        """POST ``body`` as JSON to a resource inside one repository with its exact Project account."""
        return self._project_repository_request(
            "POST", project=project, origin=origin, repo=repo, connection_name=connection_name, path=path,
            json=body.model_dump(mode="json"),
        )

    def _project_repository_request(
        self, method: str, *, project: CodeProject, origin: str, repo: str, connection_name: str,
        path: tuple[str, ...], **kwargs: Any,
    ) -> httpx.Response:
        _, fields = self._connection(project, "github", connection_name, exact=True)
        self._check_github_origin(fields=fields, origin=origin)
        api, token, host = self._github_credentials(fields)
        owner, repository = self._github_repository(f"{origin}/{repo}", host)
        if not all(re.fullmatch(r"[A-Za-z0-9_-]+", part) for part in path):
            raise WorkspaceError("Invalid GitHub resource path")
        url = "/".join((f"{api}/repos/{owner}/{repository}", *path))
        try:
            return self._request(
                method, url, headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
                allow_redirects=False, **kwargs,
            )
        except DeveloperAccessRefused as error:
            if (
                self.record_draft_pr_refusals
                and path == ("pulls",)
                and error.response.status_code == 403
                and error.github_message.casefold() == "resource not accessible by personal access token"
                and fine_grained_github_token(fields) == token
            ):
                # The name may now refer to a replacement. Compare the token this request used under the vault lock.
                try:
                    self.connections.mark_github_pr_permission_refusal(connection_name, token=token)
                except Exception:
                    logger.warning("Couldn't save the GitHub connection's draft PR warning")
            raise

    def pull_request_status(
        self,
        project: CodeProject,
        url: str,
        connection_name: str | None = None,
        *, github_origin: str | None = None,
    ) -> PullRequestStatus:
        """Return the small review/CI summary Code needs for a linked draft."""
        _, fields = self._connection(project, "github", connection_name, exact=github_origin is not None)
        if github_origin is not None:
            self._check_github_origin(fields=fields, origin=github_origin)
        api, token, host = self._github_credentials(fields)
        owner, repository, resource, number = self._github_target(url, host)
        if resource != "pulls":
            raise WorkspaceError("The linked GitHub delivery is not a pull request")
        return GitHubPullRequests(
            partial(self._request, allow_redirects=github_origin is None),
            api=api,
            token=token,
            host=host,
            owner=owner,
            repository=repository,
            number=number,
            url=url,
        ).status(include_details=github_origin is None)

    def github_login(self, project: CodeProject, connection_name: str, *, github_origin: str) -> str:
        """The login of the account a Project's GitHub connection signs in as."""
        _, fields = self._connection(project, "github", connection_name, exact=True)
        self._check_github_origin(fields=fields, origin=github_origin)
        api, token, _ = self._github_credentials(fields)
        payload = self._request(
            "GET", f"{api}/user", headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
            allow_redirects=False,
        ).json()
        login = payload.get("login") if isinstance(payload, dict) else None
        if not isinstance(login, str) or not login:
            raise WorkspaceError("GitHub did not name the connection's account")
        return login

    def pull_request_action(
        self,
        project: CodeProject,
        request: PullRequestActionRequest,
    ) -> PullRequestStatus:
        if not request.confirmed:
            raise WorkspaceError("Confirm this GitHub action before publishing it")
        _, fields = self._connection(project, "github", request.connection_name)
        api, token, host = self._github_credentials(fields)
        owner, repository, resource, number = self._github_target(request.target_url, host)
        if resource != "pulls":
            raise WorkspaceError("The linked GitHub delivery is not a pull request")
        pull_requests = GitHubPullRequests(
            self._request,
            api=api,
            token=token,
            host=host,
            owner=owner,
            repository=repository,
            number=number,
            url=request.target_url,
        )
        if request.action == "ready":
            return pull_requests.mark_ready()
        if request.action == "merge":
            return pull_requests.merge()
        return pull_requests.resolve_thread(request.thread_id or "")

    def _connection(
        self,
        project: CodeProject,
        provider: str,
        requested_name: str | None,
        *, exact: bool = False,
    ) -> tuple[ProjectConnection, dict[str, Any]]:
        candidates = [item for item in project.connections if item.provider == provider]
        connection = next((item for item in candidates if item.name == requested_name), None) if requested_name else None
        if connection is None and not exact and len(candidates) == 1:
            connection = candidates[0]
        provider_label = "GitHub" if provider == "github" else provider.title()
        if connection is None:
            if candidates:
                raise WorkspaceError(f"Choose which {provider_label} connection to use")
            raise WorkspaceError(f"Connect {provider_label} in Cowork, then add it to this Code Project")
        fields = self.connections.runtime_fields(provider, connection.name)
        if fields is None:
            raise DeveloperConnectionUnusable(f"The {provider_label} connection is unavailable")
        if fields.get("status") == "needs_reconnect":
            raise DeveloperConnectionUnusable(f"Reconnect {provider_label} before using this project source")
        return connection, fields

    def _read_github(
        self,
        request: SourceContextRequest,
        connection: ProjectConnection,
        fields: dict[str, Any],
        *, scoped: bool = False,
    ) -> SourceContext:
        api, token, host = self._github_credentials(fields)
        owner, repository, resource, number = self._github_target(request.url, host)
        headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
        response = self._request(
            "GET",
            f"{api}/repos/{owner}/{repository}/{resource}/{number}",
            headers=headers,
            allow_redirects=not scoped,
        )
        payload = response.json()
        comments_response = self._request(
            "GET",
            f"{api}/repos/{owner}/{repository}/issues/{number}/comments",
            headers=headers,
            params={"per_page": 50},
            allow_redirects=not scoped,
        )
        comments_payload = comments_response.json()
        body = str(payload.get("body") or "")
        comments = [
            SourceComment(
                id=str(item.get("id") or ""),
                author=str((item.get("user") or {}).get("login") or ""),
                body=str(item.get("body") or "")[:20_000],
                body_truncated=len(str(item.get("body") or "")) > 20_000,
                url=str(item.get("html_url") or ""),
                created_at=str(item.get("created_at") or ""),
            )
            for item in (comments_payload if isinstance(comments_payload, list) else [])[:50]
        ]
        attachment_texts = [str(payload.get("body") or ""), *(comment.body for comment in comments)]
        return SourceContext(
            provider="github",
            kind="pull_request" if resource == "pulls" else "issue",
            url=str(payload.get("html_url") or request.url),
            title=str(payload.get("title") or ""),
            external_id=f"{owner}/{repository}#{number}",
            connection_name=connection.name,
            body=body[:100_000] if scoped else body,
            body_truncated=scoped and len(body) > 100_000,
            state=str(payload.get("state") or ""),
            author=str((payload.get("user") or {}).get("login") or ""),
            comments=comments,
            comments_truncated="next" in comments_response.links or int(payload.get("comments") or 0) > len(comments),
            attachments=self._markdown_attachments(attachment_texts),
        )

    def _read_linear(
        self,
        request: SourceContextRequest,
        connection: ProjectConnection,
        fields: dict[str, Any],
        *, team: str | None = None, include_context: bool = False,
    ) -> SourceContext:
        identifier = self._linear_identifier(request.url)
        token = (
            self._linear_authorization(fields=fields) if team is not None
            else self._secret(fields, "access_token", "api_key", "token")
        )
        issue = self._linear_issue(identifier, token, team=team, include_context=include_context)
        body = str(issue.get("description") or "")
        discussion = issue.get("comments") or {}
        return SourceContext(
            provider="linear",
            kind="issue",
            url=str(issue.get("url") or request.url),
            title=str(issue.get("title") or ""),
            external_id=str(issue.get("identifier") or issue.get("id") or identifier),
            connection_name=connection.name,
            body=body[:100_000] if team is not None else body,
            body_truncated=team is not None and len(body) > 100_000,
            state=str((issue.get("state") or {}).get("name") or ""),
            author=str((issue.get("creator") or {}).get("name") or ""),
            comments=[
                SourceComment(
                    id=str(item.get("id") or ""),
                    author=str((item.get("user") or {}).get("name") or ""),
                    body=str(item.get("body") or "")[:20_000],
                    body_truncated=len(str(item.get("body") or "")) > 20_000,
                    url=str(item.get("url") or ""),
                    created_at=str(item.get("createdAt") or ""),
                )
                for item in (discussion.get("nodes") or [])[:50]
                if isinstance(item, dict)
            ],
            comments_truncated=bool((discussion.get("pageInfo") or {}).get("hasNextPage")),
            linear_context=_linear_context(issue=issue) if include_context else None,
            attachments=[
                SourceAttachment(
                    id=str(item.get("id") or ""),
                    title=str(item.get("title") or "Attachment"),
                    url=str(item.get("url") or ""),
                )
                for item in ((issue.get("attachments") or {}).get("nodes") or [])[:50]
                if isinstance(item, dict) and item.get("url")
            ],
        )

    def _linear_issue(
        self, identifier: str, token: str, *, team: str | None = None, include_context: bool = False,
    ) -> dict[str, Any]:
        fields = (
            "id identifier title description url state { name } creator { name } "
            "comments(first: 50) { pageInfo { hasNextPage } nodes { id body url createdAt user { name } } } "
            "attachments(first: 50) { nodes { id title url } }"
        )
        if team is None:
            query = f"query CodeIssue($id: String!) {{ issue(id: $id) {{ {fields} }} }}"
            variables: dict[str, Any] = {"id": identifier}
        else:
            if include_context:
                fields += (
                    " updatedAt parent { identifier } "
                    f"relations(first: {_LINEAR_RELATION_LIMIT}) {{ "
                    "pageInfo { hasNextPage } nodes { type relatedIssue { identifier } } } "
                    f"inverseRelations(first: {_LINEAR_RELATION_LIMIT}) {{ "
                    "pageInfo { hasNextPage } nodes { type issue { identifier } } }"
                )
            query = (
                "query ProjectIssue($filter: IssueFilter!) { issues(first: 1, filter: $filter, includeArchived: true) { "
                f"nodes {{ team {{ key }} {fields} }} }} }}"
            )
            number = int(identifier.rsplit("-", 1)[1])
            variables = {"filter": {"team": {"key": {"eq": team}}, "number": {"eq": number}}}
        response = self._request(
            "POST",
            "https://api.linear.app/graphql",
            headers={"Authorization": token, "Content-Type": "application/json"},
            json={"query": query, "variables": variables},
            allow_redirects=team is None,
        )
        payload = response.json()
        if payload.get("errors"):
            raise WorkspaceError(str(payload["errors"][0].get("message") or "Linear could not load this issue"))
        data = payload.get("data") or {}
        if team is not None:
            nodes = (data.get("issues") or {}).get("nodes")
            if not isinstance(nodes, list):
                raise WorkspaceError("Linear returned an incomplete issue lookup")
            if not nodes:
                raise DeveloperItemNotFound("Linear could not find this issue")
            issue = nodes[0]
            if (issue.get("team") or {}).get("key") != team or issue.get("identifier") != identifier:
                raise ProjectSourceOutOfScope("out_of_scope")
        else:
            issue = data.get("issue") or {}
        if not issue.get("id"):
            raise WorkspaceError("Linear could not find this issue")
        return issue

    def _read_slack(
        self,
        request: SourceContextRequest,
        connection: ProjectConnection,
        fields: dict[str, Any],
    ) -> SourceContext:
        target = self._slack_target(request.url)
        token = self._secret(fields, "bot_token", "access_token", "token")
        method = "conversations.replies" if target.thread_ts else "conversations.history"
        params: dict[str, Any] = {"channel": target.channel, "limit": 100}
        if target.thread_ts:
            params["ts"] = target.thread_ts
        response = self._request(
            "GET",
            f"https://slack.com/api/{method}",
            headers={"Authorization": f"Bearer {token}"},
            params=params,
        )
        payload = response.json()
        if not payload.get("ok"):
            raise WorkspaceError(f"Slack could not load this conversation: {payload.get('error') or 'unknown error'}")
        messages = payload.get("messages") or []
        body = "\n\n".join(str(item.get("text") or "") for item in messages if item.get("text"))
        return SourceContext(
            provider="slack",
            kind="conversation",
            url=request.url,
            title="Slack conversation",
            external_id=f"{target.channel}:{target.thread_ts or ''}",
            connection_name=connection.name,
            body=body[:100_000],
        )

    def _publish_github(self, request: PublishRequest, fields: dict[str, Any]) -> str | None:
        api, token, host = self._github_credentials(fields)
        owner, repository, _, number = self._github_target(request.target_url, host)
        response = self._request(
            "POST",
            f"{api}/repos/{owner}/{repository}/issues/{number}/comments",
            headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
            json={"body": request.text},
        )
        return response.json().get("html_url")

    def _publish_linear(self, request: PublishRequest, fields: dict[str, Any]) -> str | None:
        identifier = self._linear_identifier(request.target_url)
        token = self._secret(fields, "access_token", "api_key", "token")
        issue_id = str(self._linear_issue(identifier, token)["id"])
        response = self._request(
            "POST",
            "https://api.linear.app/graphql",
            headers={"Authorization": token, "Content-Type": "application/json"},
            json={
                "query": "mutation CodeComment($input: CommentCreateInput!) { commentCreate(input: $input) { success comment { url } } }",
                "variables": {"input": {"issueId": issue_id, "body": request.text}},
            },
        )
        payload = response.json()
        if payload.get("errors"):
            raise WorkspaceError(str(payload["errors"][0].get("message") or "Linear could not publish this update"))
        comment = (((payload.get("data") or {}).get("commentCreate") or {}).get("comment") or {})
        return comment.get("url")

    def _publish_slack(self, request: PublishRequest, fields: dict[str, Any]) -> str | None:
        target = self._slack_target(request.target_url)
        token = self._secret(fields, "bot_token", "access_token", "token")
        body: dict[str, Any] = {"channel": target.channel, "text": request.text}
        if target.thread_ts:
            body["thread_ts"] = target.thread_ts
        response = self._request(
            "POST",
            "https://slack.com/api/chat.postMessage",
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            json=body,
        )
        payload = response.json()
        if not payload.get("ok"):
            raise WorkspaceError(f"Slack could not publish this update: {payload.get('error') or 'unknown error'}")
        return request.target_url

    def _complete_github_source(self, request: SourceActionRequest, fields: dict[str, Any]) -> None:
        api, token, host = self._github_credentials(fields)
        owner, repository, resource, number = self._github_target(request.target_url, host)
        if resource != "issues":
            raise WorkspaceError("Complete the originating GitHub issue, not its pull request")
        self._request(
            "PATCH",
            f"{api}/repos/{owner}/{repository}/issues/{number}",
            headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
            json={"state": "closed"},
        )

    def _complete_linear_source(self, request: SourceActionRequest, fields: dict[str, Any]) -> None:
        identifier = self._linear_identifier(request.target_url)
        token = self._secret(fields, "access_token", "api_key", "token")
        issue = self._linear_issue(identifier, token)
        response = self._request(
            "POST",
            "https://api.linear.app/graphql",
            headers={"Authorization": token, "Content-Type": "application/json"},
            json={
                "query": (
                    "query CodeCompletion($id: String!) { issue(id: $id) { id team { states(first: 50) { "
                    "nodes { id name type } } } } }"
                ),
                "variables": {"id": str(issue.get("id") or identifier)},
            },
        ).json()
        if response.get("errors"):
            raise WorkspaceError(str(response["errors"][0].get("message") or "Linear could not load completion states"))
        loaded = (response.get("data") or {}).get("issue") or {}
        states = (((loaded.get("team") or {}).get("states") or {}).get("nodes") or [])
        completed = next(
            (item for item in states if str((item or {}).get("type") or "").casefold() == "completed"),
            None,
        )
        if not completed:
            raise WorkspaceError("This Linear team does not have a completed workflow state")
        update = self._request(
            "POST",
            "https://api.linear.app/graphql",
            headers={"Authorization": token, "Content-Type": "application/json"},
            json={
                "query": "mutation CodeComplete($id: String!, $stateId: String!) { issueUpdate(id: $id, input: {stateId: $stateId}) { success } }",
                "variables": {"id": str(loaded.get("id") or issue.get("id")), "stateId": str(completed.get("id") or "")},
            },
        ).json()
        if update.get("errors") or not (((update.get("data") or {}).get("issueUpdate") or {}).get("success")):
            message = ((update.get("errors") or [{}])[0].get("message") or "Linear could not complete this issue")
            raise WorkspaceError(str(message))

    @staticmethod
    def _linear_identifier(url: str) -> str:
        path_parts = urlparse(url).path.rstrip("/").split("/")
        # Canonical Linear URLs append a human-readable title slug after the
        # stable identifier: /issue/ENG-289/fix-login.
        return next(
            (part for part in path_parts if re.fullmatch(r"[A-Za-z][A-Za-z0-9]*-\d+", part)),
            path_parts[-1],
        )

    def _request(
        self, method: str, url: str, *, allow_redirects: bool = True, graphql_errors: bool = False, **kwargs,
    ) -> httpx.Response:
        try:
            response = self.client.request(method, url, follow_redirects=False, **kwargs)
            hops = 0
            while response.next_request is not None:
                if not allow_redirects:
                    raise ProjectSourceOutOfScope("out_of_scope")
                origin, target = response.request.url, response.next_request.url
                if (target.scheme, target.host, target.port) != (origin.scheme, origin.host, origin.port):
                    raise WorkspaceError("The connected developer tool redirected to another host")
                hops += 1
                if hops > self.client.max_redirects:
                    raise WorkspaceError("The connected developer tool is currently unavailable")
                response = self.client.send(response.next_request, follow_redirects=False)
        except PinnedHostError as exc:
            raise WorkspaceError(str(exc)) from exc
        except httpx.HTTPError as exc:
            raise WorkspaceError("The connected developer tool is currently unavailable") from exc
        if graphql_errors:
            try:
                result = response.json()
            except ValueError:
                result = None
            errors = result.get("errors") if isinstance(result, dict) else None
            if isinstance(errors, list) and errors:
                error = errors[0] if isinstance(errors[0], dict) else {}
                extensions = error.get("extensions")
                # Linear writes its readable reason beside a generic message such as "Argument Validation Error".
                readable = extensions.get("userPresentableMessage") if isinstance(extensions, dict) else None
                message = next((text for text in (readable, error.get("message")) if isinstance(text, str) and text), None)
                refused = DeveloperAccessRefused if response.status_code in {401, 403} else DeveloperRequestRefused
                raise refused(message or "Linear refused the operation", response=response)
        if response.status_code in {401, 403}:
            raise DeveloperAccessRefused(
                "This connection has expired or lacks permission for that resource", response=response,
            )
        if response.status_code in {404, 410}:
            raise DeveloperItemNotFound("The linked developer resource is unavailable or no longer accessible")
        if response.status_code == 422:
            raise DeveloperRequestRefused(
                f"The connected developer tool returned HTTP {response.status_code}", response=response,
            )
        if response.is_error:
            raise WorkspaceError(f"The connected developer tool returned HTTP {response.status_code}")
        return response

    @staticmethod
    def _markdown_attachments(texts: list[str]) -> list[SourceAttachment]:
        pattern = re.compile(r"(?:!\[[^\]]*\]\(|\[[^\]]+\]\()(?P<url>https?://[^)\s]+)\)")
        result: list[SourceAttachment] = []
        seen: set[str] = set()
        for text in texts:
            for match in pattern.finditer(text):
                url = match.group("url")
                path = urlparse(url).path
                if url in seen or not ("/user-attachments/" in path or "." in path.rsplit("/", 1)[-1]):
                    continue
                seen.add(url)
                title = path.rsplit("/", 1)[-1] or "Attachment"
                result.append(SourceAttachment(id=url, title=title[:512], url=url))
                if len(result) >= 100:
                    return result
        return result

    @staticmethod
    def _secret(fields: dict[str, Any], *names: str) -> str:
        for name in names:
            value = fields.get(name)
            if isinstance(value, str) and value:
                return value
        raise DeveloperConnectionUnusable("This connection is missing its authentication credential; reconnect it")

    def _github_credentials(self, fields: dict[str, Any]) -> tuple[str, str, str]:
        base = github_base_url(fields=fields)
        host = github_host(fields=fields)
        if host is None:
            raise WorkspaceError("The GitHub connection URL must be a valid HTTPS URL; reconnect it")
        if host != "github.com":
            self._egress.pin(host)
        api = "https://api.github.com" if base == "https://github.com" else f"{base}/api/v3"
        token = self._secret(fields, *CREDENTIAL_FIELDS["github"])
        return api, token, host

    @staticmethod
    def _check_github_origin(*, fields: dict[str, Any], origin: str) -> None:
        if not github_origin_matches(fields=fields, origin=origin):
            raise ProjectSourceOutOfScope("out_of_scope")

    def _linear_authorization(self, *, fields: dict[str, Any]) -> str:
        if fields.get("access_token"):
            return f"Bearer {fields['access_token']}"
        return self._secret(fields, "api_key", "token")

    @staticmethod
    def _github_target(url: str, expected_host: str) -> tuple[str, str, str, str]:
        parsed = urlparse(url)
        if (parsed.hostname or "").casefold() != expected_host:
            raise WorkspaceError("Use a link from the GitHub host connected to this Code Project")
        path = parsed.path.strip("/").split("/")
        if len(path) < 4 or path[2] not in {"issues", "pull"} or not path[3].isdigit():
            raise WorkspaceError("Enter a GitHub issue or pull-request link")
        return path[0], path[1], "pulls" if path[2] == "pull" else "issues", path[3]

    @staticmethod
    def _github_repository(url: str, expected_host: str) -> tuple[str, str]:
        normalized = url.strip()
        if normalized.startswith("git@") and ":" in normalized:
            normalized = "ssh://" + normalized.replace(":", "/", 1)
        parsed = urlparse(normalized)
        if (parsed.hostname or "").casefold() != expected_host:
            raise WorkspaceError("The repository remote does not match this Code Project's GitHub connection")
        path = parsed.path.strip("/").removesuffix(".git").split("/")
        if len(path) < 2 or not path[-2] or not path[-1]:
            raise WorkspaceError("The Git remote does not identify a GitHub repository")
        return path[-2], path[-1]

    @staticmethod
    def _slack_target(url: str) -> SlackTarget:
        parsed = urlparse(url)
        parts = parsed.path.strip("/").split("/")
        query = parse_qs(parsed.query)
        if "archives" in parts:
            index = parts.index("archives")
            channel = parts[index + 1] if len(parts) > index + 1 else ""
            compact = parts[index + 2].removeprefix("p") if len(parts) > index + 2 else ""
            thread_ts = query.get("thread_ts", [None])[0]
            if not thread_ts and len(compact) > 10 and compact.isdigit():
                thread_ts = f"{compact[:10]}.{compact[10:]}"
        elif "client" in parts and len(parts) >= parts.index("client") + 3:
            index = parts.index("client")
            channel = parts[index + 2]
            thread_ts = parts[index + 3] if len(parts) > index + 3 else None
        else:
            channel, thread_ts = "", None
        if not channel:
            raise WorkspaceError("Enter a Slack channel or thread link")
        return SlackTarget(channel=channel, thread_ts=thread_ts)
