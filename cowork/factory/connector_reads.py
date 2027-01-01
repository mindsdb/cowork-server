"""Read provider items using the attached accounts and remote repositories of one Factory Project."""

import json
import re
import string
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any
from urllib.parse import urlsplit

import httpx

from cowork.coding.contracts import SourceContext
from cowork.coding.git_transport import SCP_REMOTE, is_local_git_source
from cowork.coding.integrations import DeveloperConnectionUnusable, DeveloperIntegrationService, ProjectSourceOutOfScope
from cowork.coding.project_models import (
    CodeProject, RepositoryResource, SourceContextRequest, WorkItemSummary, repository_identity,
)
from cowork.coding.workspace import WorkspaceError
from cowork.coding.work_discovery import DeveloperItemNotFound, linear_issue_link
from cowork.common.reference_data import UNTRUSTED_REFERENCE
from cowork.factory.work_item_contracts import GITHUB_REPOSITORY_PATTERN, SourceLink


class FactoryConnectorRefusal(Exception):
    """Only safe, agent-facing text may leave the reader in this exception."""


class GitHubConnectionMissing(FactoryConnectorRefusal):
    """The Project holds the repository but settles on no GitHub account for it. The user picks one in Project
    settings, or keeps one of the repository's entries when ``twice``: the Project holds it more than once, under
    different GitHub hosts or accounts."""

    def __init__(self, text: str, *, twice: bool = False) -> None:
        super().__init__(text)
        self.twice = twice


LINEAR_CONNECTION_MISSING = (
    "linear_connection_missing: This project has no Linear connection. "
    "Tell the user to connect Linear in Connect Apps and Data if needed, "
    "then select the account and set the Linear team key on the project's page in Cowork, under Connections. "
    "Wait for the user to finish project setup before trying Linear again. Use only the project's Linear connection."
)
# The code stays out_of_scope, which a Project without a team has always answered.
LINEAR_TEAM_MISSING = (
    "out_of_scope: This project's Linear connection has no team key. "
    "Tell the user to set the Linear team key on the project's page in Cowork, under Connections. "
    "Wait for the user to finish project setup before trying Linear again."
)
LINEAR_CONNECTION_UNUSABLE = (
    "linear_connection_unusable: This project's Linear account is gone from Cowork or needs reconnecting. "
    "Tell the user to reconnect Linear in Connect Apps and Data, "
    "or to select another account on the project's page in Cowork, under Connections. "
    "Wait for the user to finish project setup before trying Linear again."
)


_PROVIDER_ERRORS = (WorkspaceError, httpx.HTTPError, OSError, ValueError, TypeError, KeyError, AttributeError)
_MAX_ISSUE_RESPONSE_BYTES = 4 * 1024 * 1024


@dataclass(frozen=True)
class ProjectRepository:
    repo: str
    origin: str
    connection_name: str | None


def project_github_repository(*, row: RepositoryResource) -> ProjectRepository | None:
    """Identify a repository eligible for a Project's scoped GitHub connection."""
    source = row.source_url
    if not source or is_local_git_source(source):
        return None
    provider, name = repository_identity(source)
    if provider not in {"github", "git"} or not re.fullmatch(GITHUB_REPOSITORY_PATTERN, name):
        return None
    if name.split("/")[1] in {".", ".."}:
        return None
    if scp := SCP_REMOTE.fullmatch(source):
        host = scp.group(1)
    else:
        parsed = urlsplit(source)
        if not parsed.hostname or parsed.query or parsed.fragment:
            return None
        host = parsed.hostname
        try:
            port = parsed.port
        except ValueError:
            return None
        if parsed.scheme == "ssh" and host == "ssh.github.com" and port == 443:
            host = "github.com"
        if ":" in host:
            host = f"[{host}]"
        # An SSH port identifies the clone transport, not the HTTPS API.
        if parsed.scheme == "https" and port not in {None, 443}:
            host = f"{host}:{port}"
    if host.casefold() == "www.github.com":
        host = "github.com"
    return ProjectRepository(repo=name, origin=f"https://{host.lower()}", connection_name=row.connector_name)


_LINEAR_TEAM_KEY_CHARS = frozenset(string.ascii_uppercase + string.digits + "_")


def linear_issue_team(*, identifier: str) -> str | None:
    """The team key of a Linear issue identifier such as ``ENG-42``, or None.

    Plain string checks rather than a regular expression, so a long identifier costs linear time."""
    team, _, number = identifier.partition("-")
    if not team or team[0] not in string.ascii_uppercase or not _LINEAR_TEAM_KEY_CHARS.issuperset(team):
        return None
    if not 1 <= len(number) <= 16 or number[0] == "0" or not (number.isascii() and number.isdigit()):
        return None
    # Linear compares issue numbers as GraphQL Float. Preserve the exact integer.
    return team if int(number) <= 2**53 - 1 else None


def linear_team_refusal(*, team: str) -> str:
    return f"out_of_scope: This project's Linear team is {team}."


def team_issue(*, identifier: str, team: str | None) -> bool:
    return team is not None and linear_issue_team(identifier=identifier) == team


def _issue_text(*, item: SourceContext, body_field: str) -> dict:
    fields = {"title": item.title, body_field: item.body, "comments": []}
    if links := item.linear_context:
        refs = [*links.related, *links.blocks, *links.blocked_by]
        if links.parent is not None:
            refs.append(links.parent)
        # Other teams' identifiers are references only. Each subsequent read still checks the Project's team.
        if any(len(ref) > 512 or linear_issue_team(identifier=ref) is None for ref in refs):
            raise WorkspaceError("Linear returned an invalid issue identifier")
        fields.update(links.model_dump())
    if item.body_truncated:
        fields[f"{body_field}_truncated"] = True
    if item.comments_truncated:
        fields["comments_truncated"] = True

    # The MCP encodes the tool result as a JSON string inside a second JSON object.
    # Reserve room for the issue URLs, identifiers, trust marker and protocol envelope.
    remaining = _MAX_ISSUE_RESPONSE_BYTES - 128 * 1024 - len(json.dumps(json.dumps(fields)))
    for comment in item.comments:
        row = comment.model_dump()
        if comment.body_truncated:
            row["body_truncated"] = True
        remaining -= len(json.dumps(json.dumps(row))) + 2
        if remaining < 0:
            fields["comments_truncated"] = True
            break
        fields["comments"].append(row)
    return fields


class ProjectGitHubScope:
    """Repositories and attached accounts as they stand in this Project."""

    def __init__(self, *, project: CodeProject) -> None:
        self.names = {item.name for item in project.connections if item.provider == "github"}
        self.repositories = [
            target for row in project.resources if isinstance(row, RepositoryResource)
            if (target := project_github_repository(row=row)) is not None
        ]

    def connection(self, *, target: ProjectRepository) -> str:
        if target.connection_name:
            if target.connection_name in self.names:
                return target.connection_name
        elif len(self.names) == 1:
            return next(iter(self.names))
        elif len(self.names) > 1:
            raise GitHubConnectionMissing(
                f"connection_ambiguous: {target.repo} has no GitHub connection. Pick one in Project settings"
            )
        raise GitHubConnectionMissing(
            f"connection_missing: {target.repo} has no GitHub connection. Pick one in Project settings"
        )

    def binding(self, *, repo: str, origin: str | None = None) -> tuple[ProjectRepository, str]:
        targets = [
            target for target in self.repositories
            if target.repo.casefold() == repo.casefold() and (origin is None or target.origin == origin)
        ]
        if not targets:
            raise FactoryConnectorRefusal("out_of_scope")
        bindings = {(row.origin, self.connection(target=row)) for row in targets}
        if len(bindings) > 1:
            raise GitHubConnectionMissing(
                f"connection_ambiguous: {repo} matches multiple GitHub hosts or accounts in Project settings",
                twice=True,
            )
        _, connection = next(iter(bindings))
        return targets[0], connection


class FactoryConnectorReader:
    def __init__(
        self, *, integrations: DeveloperIntegrationService, project: CodeProject,
        linear_team: str | None, sources: Sequence[SourceLink],
    ) -> None:
        self.integrations = integrations
        self.project = project
        self.team = linear_team
        self.github = ProjectGitHubScope(project=project)
        self.linear_names = {item.name for item in project.connections if item.provider == "linear"}
        self.sources = sources

    def call(self, *, name: str, arguments: dict[str, Any]) -> dict:
        # The registry validates the argument model before dispatch, including
        # bounds and additional properties. Authority always comes from the Project.
        try:
            if name == "search_work":
                result = self._search(query=arguments["query"], limit=arguments.get("limit", 10))
            elif name == "linear_issue_get":
                result = self._linear_issue(identifier=arguments["id"].upper())
            elif name in {"github_issue_get", "github_pr_status"}:
                result = self._github_item(name=name, repo=arguments["repo"], number=arguments["number"])
            else:
                raise FactoryConnectorRefusal("invalid_argument")
        except ProjectSourceOutOfScope:
            raise FactoryConnectorRefusal("out_of_scope") from None
        except DeveloperItemNotFound:
            raise FactoryConnectorRefusal("not_found") from None
        except _PROVIDER_ERRORS:
            # Provider error bodies, malformed responses and vault errors are not tool output.
            raise FactoryConnectorRefusal("provider_unavailable") from None
        return {**UNTRUSTED_REFERENCE, **result}

    def _github_item(self, *, name: str, repo: str, number: int) -> dict:
        target, connection = self.github.binding(repo=repo)
        is_pr = name == "github_pr_status"
        url = f"{target.origin}/{target.repo}/{'pull' if is_pr else 'issues'}/{number}"
        if is_pr:
            pr = self.integrations.pull_request_status(self.project, url, connection, github_origin=target.origin)
            if pr.detail:
                raise FactoryConnectorRefusal("provider_unavailable")
            result = {
                "head": pr.head_branch, "base": pr.base_branch, "ci": pr.ci_state, "reviews": pr.reviews,
                "author": pr.author, "unresolved_threads": [thread.model_dump() for thread in pr.unresolved_threads],
            }
            state, actual_url = pr.state, pr.url
        else:
            item = self.integrations.read(self.project, SourceContextRequest(
                provider="github", kind="issue", url=url, connection_name=connection,
            ), github_origin=target.origin)
            result = _issue_text(item=item, body_field="body")
            state, actual_url = item.state, item.url
        if actual_url.casefold() != url.casefold():
            raise FactoryConnectorRefusal("out_of_scope")
        return {"repo": target.repo, "number": number, "state": state, "url": actual_url, **result}

    def _linear_setup(self) -> str | None:
        """What the user still has to set up before this Project can read Linear, or None when it can."""
        if not self.linear_names:
            return LINEAR_CONNECTION_MISSING
        if len(self.linear_names) > 1:
            return "connection_ambiguous"
        if not self.team:
            return LINEAR_TEAM_MISSING
        return None

    def _linear_issue(self, *, identifier: str) -> dict:
        if setup := self._linear_setup():
            raise FactoryConnectorRefusal(setup)
        assert self.team is not None
        issue_team = linear_issue_team(identifier=identifier)
        if not issue_team:
            raise FactoryConnectorRefusal("out_of_scope")
        if issue_team != self.team:
            raise FactoryConnectorRefusal(linear_team_refusal(team=self.team))
        try:
            item = self.integrations.read(self.project, SourceContextRequest(
                provider="linear", kind="issue", url=identifier, connection_name=next(iter(self.linear_names)),
            ), linear_team=self.team, include_linear_context=True)
        except DeveloperConnectionUnusable:
            raise FactoryConnectorRefusal(LINEAR_CONNECTION_UNUSABLE) from None
        if item.linear_context is None:
            raise WorkspaceError("Linear returned an incomplete issue lookup")
        return {
            "id": item.external_id, "state": item.state, "url": item.url, **_issue_text(item=item, body_field="description"),
        }

    def _search(self, *, query: str, limit: int) -> dict:
        # Source links confer no access. They can promote only a result that
        # the selected provider already returned for an authorized repository or team.
        linked_urls = {
            source.url.split("#", 1)[0].split("?", 1)[0].rstrip("/").casefold()
            for source in self.sources if source.provider == "github"
        }
        groups: dict[tuple[str, str], set[str]] = defaultdict(set)
        for target in self.github.repositories:
            try:
                connection = self.github.connection(target=target)
            except FactoryConnectorRefusal:
                continue
            groups[(target.origin, connection)].add(target.repo.casefold())
        searches = [
            ("github", partial(
                self.integrations.search_project_repositories, project=self.project, connection_name=connection,
                origin=origin, repos=sorted(repos), query=query, limit=limit, linked_refs=linked_urls,
            ))
            for (origin, connection), repos in groups.items()
        ]
        linear_links: dict[str, set[str]] = defaultdict(set)
        linear_setup = self._linear_setup()
        if linear_setup is None:
            for source in self.sources:
                identifier = source.ref.upper()
                if source.provider == "linear" and team_issue(identifier=identifier, team=self.team):
                    if link := linear_issue_link(source.url, identifier):
                        linear_links[identifier].add(link)
            searches.append(("linear", partial(
                self.integrations.search_project_team, project=self.project, connection_name=next(iter(self.linear_names)),
                team=self.team, query=query, limit=limit, linked_refs=linear_links,
            )))

        candidates: list[WorkItemSummary] = []
        unavailable = set()
        completed = False
        for provider, search in searches:
            try:
                candidates.extend(search())
                completed = True
            except ProjectSourceOutOfScope:
                continue
            except _PROVIDER_ERRORS:
                unavailable.add(provider)
        if unavailable and not completed:
            raise FactoryConnectorRefusal("provider_unavailable")
        items = {}
        for item in sorted(candidates, key=lambda candidate: candidate.updated_at, reverse=True):
            if item.provider == "github":
                linked = item.url.casefold() in linked_urls
            else:
                linked = linear_issue_link(item.url, item.external_id) in linear_links.get(item.external_id, set())
            items[(item.provider, item.url.casefold())] = {
                "provider": item.provider, "ref": item.external_id, "title": item.title, "linked": linked, "url": item.url,
            }
        result = {"items": sorted(items.values(), key=lambda item: not item["linked"])[:limit]}
        if unavailable:
            result["unavailable_providers"] = sorted(unavailable)
        # A Project that selects no Linear account isn't using Linear, so only a started setup gets a note.
        if linear_setup is not None and self.linear_names:
            result["linear_setup"] = linear_setup
        return result
