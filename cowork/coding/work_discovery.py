from __future__ import annotations

import re
from collections.abc import Callable
from itertools import batched
from typing import Any
from urllib.parse import urlparse

import httpx

from cowork.coding.project_models import WorkItemPage, WorkItemSummary
from cowork.coding.workspace import WorkspaceError

Request = Callable[..., httpx.Response]


class DeveloperItemNotFound(WorkspaceError):
    """The provider could not find an accessible item at the supplied reference."""


class ProjectSourceOutOfScope(WorkspaceError):
    """A provider resource does not belong to the authorized Project scope."""


def linear_issue_link(url: str, identifier: str) -> str | None:
    """Identify an issue within its workspace, allowing the title slug to change."""
    try:
        parsed = urlparse(url)
        port = parsed.port
    except ValueError:
        return None
    parts = parsed.path.strip("/").split("/")
    if (
        parsed.scheme != "https" or not parsed.netloc or len(parts) < 3
        or not parts[0] or parts[1] != "issue" or parts[2].casefold() != identifier.casefold()
    ):
        return None
    host = parsed.netloc.removesuffix(":443") if port == 443 else parsed.netloc
    return f"{host}/{parts[0]}/issue/{identifier}".casefold()


class DeveloperWorkDiscovery:
    """Provider-specific work search behind Code's normalized work-item contract."""

    def __init__(self, request: Request) -> None:
        self._request = request

    def github(
        self,
        *,
        api: str,
        token: str,
        query: str,
        limit: int,
        connection_name: str,
    ) -> WorkItemPage:
        search = f"{query.strip()} is:open" if query.strip() else "is:open assignee:@me"
        items: dict[str, WorkItemSummary] = {}
        incomplete = False
        # GitHub app tokens reject mixed issue/PR searches. Keep the user's
        # qualifiers last so an explicit type filter still takes precedence.
        for kind in ("issue", "pull-request"):
            response = self._github_search(api=api, token=token, query=f"is:{kind} {search}", limit=limit)
            if not isinstance(response, dict):
                continue
            incomplete |= bool(response.get("incomplete_results"))
            page_items = response.get("items")
            for item in (page_items if isinstance(page_items, list) else [])[:limit]:
                if isinstance(item, dict) and item.get("html_url"):
                    summary = self._github_item(item, connection_name)
                    items[summary.url] = summary
        return WorkItemPage(
            items=sorted(items.values(), key=lambda item: item.updated_at, reverse=True)[:limit],
            incomplete=incomplete,
        )

    def _github_search(self, *, api: str, token: str, query: str, limit: int, page: int = 1, advanced: bool = False) -> dict:
        params: dict[str, str | int] = {"q": query, "sort": "updated", "order": "desc", "per_page": limit}
        if advanced:
            params["advanced_search"] = "true"
        if page > 1:
            params["page"] = page
        return self._request(
            "GET", f"{api}/search/issues",
            headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}, params=params,
        ).json()

    def project_repositories(
        self, *, api: str, token: str, origin: str, repos: list[str], connection_name: str,
        query: str, limit: int, linked_refs: set[str],
    ) -> list[WorkItemSummary]:
        # The user supplies search text. Only the trusted Project supplies search qualifiers.
        terms = " ".join(f'"{word}"' for word in re.findall(r"[\w.-]+", query))
        if query.strip() and not terms:
            return []
        candidates: dict[str, WorkItemSummary] = {}
        # GitHub allows five OR operators per query. One account can search a
        # 24-repository Project in eight requests across the two item kinds.
        for group in batched(repos, 6):
            repo_filter = self._any_qualifier([f"repo:{repo}" for repo in group])
            for kind, path in (("issue", "issues"), ("pull-request", "pull")):
                prefixes = {f"{api}/repos/{repo}".casefold(): f"{origin}/{repo}/{path}/".casefold() for repo in group}
                search = f"is:{kind} {repo_filter} {terms}".strip()
                response = self._github_search(api=api, token=token, query=search, limit=limit, advanced=len(group) > 1)
                matches = self._project_matches(response["items"], prefixes, connection_name)
                candidates.update(matches)
                if len(matches.keys() & linked_refs) >= limit:
                    continue
                if not response.get("incomplete_results") and response.get("total_count") == len(response["items"]):
                    continue
                # A linked match can fall beyond GitHub's 1,000-result window.
                # Look up its creation time in the authorized repo, then ask the
                # search index if it matches the same text at that instant.
                wanted = linked_refs - matches.keys()
                buckets = self._linked_creation_times(api=api, token=token, origin=origin, repos=group, path=path, wanted=wanted)
                for filters in batched(buckets, 6):
                    scope = self._any_qualifier(list(filters))
                    search = f"is:{kind} {scope} {terms}".strip()
                    targets = set().union(*(buckets[key] for key in filters))
                    for page in range(1, 11):
                        narrowed = self._github_search(api=api, token=token, query=search, limit=100, page=page,
                                                       advanced=len(filters) > 1)
                        found = self._project_matches(narrowed["items"], prefixes, connection_name)
                        for url in targets.intersection(found):
                            candidates[url] = found[url]
                        if targets <= candidates.keys() or len(narrowed["items"]) < 100 or page * 100 >= narrowed.get("total_count", 1000):
                            break
        return list(candidates.values())

    @staticmethod
    def _any_qualifier(qualifiers: list[str]) -> str:
        return qualifiers[0] if len(qualifiers) == 1 else "(" + " OR ".join(f"({value})" for value in qualifiers) + ")"

    def _project_matches(self, rows: list, prefixes: dict[str, str], connection_name: str) -> dict[str, WorkItemSummary]:
        matches = {}
        for item in rows:
            if not isinstance(item, dict):
                continue
            prefix = prefixes.get(str(item.get("repository_url") or "").casefold())
            number = item.get("number")
            url = str(item.get("html_url") or "").casefold()
            if prefix and type(number) is int and number > 0 and url == f"{prefix}{number}":
                matches[url] = self._github_item(item, connection_name)
        return matches

    def _linked_creation_times(
        self, *, api: str, token: str, origin: str, repos: tuple[str, ...], path: str, wanted: set[str],
    ) -> dict[str, set[str]]:
        parents = {f"{origin}/{repo}/{path}".casefold(): repo for repo in repos}
        buckets: dict[str, set[str]] = {}
        for url in sorted(wanted):
            parent, _, number = url.rpartition("/")
            repo = parents.get(parent)
            if not repo or not re.fullmatch(r"[1-9][0-9]*", number):
                continue
            try:
                issue = self._request("GET", f"{api}/repos/{repo}/issues/{number}",
                                      headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}).json()
            except (DeveloperItemNotFound, ProjectSourceOutOfScope):
                # A missing source link contributes no match. Other failures make the search incomplete.
                continue
            created = str(issue.get("created_at") or "")
            if str(issue.get("html_url") or "").casefold() == url and re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", created):
                buckets.setdefault(f"repo:{repo} created:{created}", set()).add(url)
        return buckets

    def project_team(
        self, *, token: str, connection_name: str, team: str, query: str, limit: int, linked_refs: dict[str, set[str]],
    ) -> list[WorkItemSummary]:
        team_filter = {"team": {"key": {"eq": team}}}
        fields = "identifier title url updatedAt team { key }"
        if query.strip():
            operation = (
                "query ProjectSearch($filter: IssueFilter!, $term: String!, $first: Int!) { "
                f"results: searchIssues(filter: $filter, term: $term, first: $first) {{ nodes {{ {fields} }} }} }}"
            )
            variables = {"term": query}
        else:
            operation = (
                "query ProjectSearch($filter: IssueFilter!, $first: Int!) { "
                f"results: issues(filter: $filter, first: $first, orderBy: updatedAt) {{ nodes {{ {fields} }} }} }}"
            )
            variables = {}
        # Ask for linked matches separately so a provider's page limit cannot hide them.
        numbers = sorted(int(ref.rsplit("-", 1)[1]) for ref in linked_refs)
        filters: list[dict[str, Any]] = [team_filter]
        filters.extend({**team_filter, "number": {"in": numbers[i:i + 50]}} for i in range(0, len(numbers), 50))
        matches = {}
        for issue_filter in filters:
            page_size = max(limit, len(issue_filter.get("number", {}).get("in", [])))
            payload = self._request(
                "POST", "https://api.linear.app/graphql", headers={"Authorization": token},
                json={"query": operation, "variables": {**variables, "filter": issue_filter, "first": page_size}},
            ).json()
            if payload.get("errors"):
                raise WorkspaceError("Linear could not search issues")
            for item in payload["data"]["results"]["nodes"]:
                if (item.get("team") or {}).get("key") == team and item.get("url"):
                    summary = self._linear_item(item, connection_name)
                    if not re.fullmatch(re.escape(team) + r"-[0-9]+", summary.external_id):
                        continue
                    # Supplemental searches consider only the work item's original workspace.
                    if "number" in issue_filter:
                        link = linear_issue_link(summary.url, summary.external_id)
                        if link not in linked_refs.get(summary.external_id, set()):
                            continue
                    matches[summary.external_id] = summary
        return list(matches.values())

    def linear(
        self,
        *,
        token: str,
        query: str,
        limit: int,
        connection_name: str,
    ) -> WorkItemPage:
        term = query.strip()
        issue_fields = "id identifier title url updatedAt state { name } team { key name } assignee { name }"
        if term:
            graph_query = (
                "query CodeWorkSearch($first: Int!, $term: String!) { "
                f"searchIssues(first: $first, term: $term) {{ nodes {{ {issue_fields} }} }} }}"
            )
            variables: dict[str, Any] = {"first": limit, "term": term}
        else:
            graph_query = (
                "query CodeAssignedWork($first: Int!, $filter: IssueFilter) { viewer { "
                f"assignedIssues(first: $first, orderBy: updatedAt, filter: $filter) {{ nodes {{ {issue_fields} }} }} }} }}"
            )
            variables = {
                "first": limit,
                "filter": {"state": {"type": {"nin": ["completed", "canceled"]}}},
            }
        response = self._request(
            "POST",
            "https://api.linear.app/graphql",
            headers={"Authorization": token, "Content-Type": "application/json"},
            json={"query": graph_query, "variables": variables},
        ).json()
        if response.get("errors"):
            raise WorkspaceError(str(response["errors"][0].get("message") or "Linear could not search issues"))
        data = response.get("data") or {}
        collection = data.get("searchIssues") if term else (data.get("viewer") or {}).get("assignedIssues")
        items = (collection or {}).get("nodes") or []
        return WorkItemPage(
            items=[
                self._linear_item(item, connection_name)
                for item in items[:limit]
                if isinstance(item, dict) and item.get("url")
            ],
        )

    @staticmethod
    def _github_item(item: dict[str, Any], connection_name: str) -> WorkItemSummary:
        repository_api = str(item.get("repository_url") or "")
        repository_path = urlparse(repository_api).path.strip("/").split("/")
        scope = "/".join(repository_path[-2:]) if len(repository_path) >= 2 else ""
        number = str(item.get("number") or "")
        assignees = item.get("assignees") if isinstance(item.get("assignees"), list) else []
        return WorkItemSummary(
            provider="github",
            kind="pull_request" if item.get("pull_request") else "issue",
            url=str(item.get("html_url") or ""),
            title=str(item.get("title") or ""),
            external_id=f"{scope}#{number}" if scope else f"#{number}",
            state=str(item.get("state") or ""),
            scope=scope,
            assignee=", ".join(
                str((assignee or {}).get("login") or "")
                for assignee in assignees
                if isinstance(assignee, dict) and (assignee or {}).get("login")
            ),
            updated_at=str(item.get("updated_at") or ""),
            connection_name=connection_name,
        )

    @staticmethod
    def _linear_item(item: dict[str, Any], connection_name: str) -> WorkItemSummary:
        team = item.get("team") if isinstance(item.get("team"), dict) else {}
        assignee = item.get("assignee") if isinstance(item.get("assignee"), dict) else {}
        state = item.get("state") if isinstance(item.get("state"), dict) else {}
        return WorkItemSummary(
            provider="linear",
            kind="issue",
            url=str(item.get("url") or ""),
            title=str(item.get("title") or ""),
            external_id=str(item.get("identifier") or item.get("id") or ""),
            state=str(state.get("name") or ""),
            scope=str(team.get("name") or team.get("key") or ""),
            assignee=str(assignee.get("name") or ""),
            updated_at=str(item.get("updatedAt") or ""),
            connection_name=connection_name,
        )
