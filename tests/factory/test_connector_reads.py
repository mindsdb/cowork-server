"""The Factory reader uses real provider adapters over a fake vault and HTTP transport."""

from contextlib import ExitStack, closing
import json
import re

import httpx
import pytest
from sqlmodel import select

from cowork.coding.integrations import DeveloperIntegrationService
from cowork.coding.project_models import CodeProject, ProjectConnection, RepositoryResource, SourceContextRequest
from cowork.coding.work_discovery import ProjectSourceOutOfScope
from cowork.factory.connector_reads import (
    LINEAR_CONNECTION_UNUSABLE, LINEAR_TEAM_MISSING, FactoryConnectorReader, FactoryConnectorRefusal,
    linear_issue_team,
)
from cowork.factory.models import FactoryPullRequestRow, FactorySessionRecordRow, FactoryWorkItemRepositoryRow, FactoryWorkItemRow
from cowork.factory.records import read_session_record
from cowork.factory.work_item_contracts import PullRequestRef, SourceLink
from cowork.factory.write_path import dispose_engines, read_transaction, write_transaction
from tests.factory.recorded_pr_work import BRANCH, minute


def repository(*, name="acme/alpha", account="work", remote="https://github.com"):
    return RepositoryResource(id=name.split("/")[-1], name=name, source_url=f"{remote}/{name}.git", connector_name=account)


@pytest.fixture
def reader_for(monkeypatch):
    credentials = {
        ("github", "work"): {"access_token": "work-credential"},
        ("github", "personal"): {"access_token": "personal-credential"},
        ("github", "enterprise"): {"access_token": "enterprise-credential", "base_url": "https://93.184.216.34:8443"},
        ("linear", "tracker"): {"access_token": "tracker-credential"},
    }
    with ExitStack() as stack:
        def make(*, handler, repos=None, github=("work", "personal"), linear=("tracker",), team="ENG", sources=()):
            project = CodeProject(
                id="alpha", name="Alpha", resources=[repository()] if repos is None else repos,
                connections=[*[ProjectConnection(provider="github", name=name) for name in github],
                             *[ProjectConnection(provider="linear", name=name) for name in linear]],
            )
            service = stack.enter_context(closing(DeveloperIntegrationService(None, transport=httpx.MockTransport(handler))))
            monkeypatch.setattr(service.connections, "runtime_fields", lambda provider, name: credentials.get((provider, name)))
            monkeypatch.setattr(service.connections, "list", lambda: pytest.fail("Factory reads cannot use the account picker"))
            return FactoryConnectorReader(integrations=service, project=project, linear_team=team, sources=sources)
        yield make


def no_request(_request):
    pytest.fail("The reader contacted a provider before resolving an authorized scope")


@pytest.mark.parametrize("connection,available", [("work", ("personal", "work")), (None, ("work",))])
def test_github_reads_through_the_resolved_project_account(reader_for, connection, available):
    def handler(request):
        assert request.headers["Authorization"] == "Bearer work-credential"
        if request.url.path == "/repos/acme/alpha/issues/3/comments":
            return httpx.Response(200, json=[{"body": "Untrusted comment"}])
        assert request.url.path == "/repos/acme/alpha/issues/3"
        return httpx.Response(200, json={"html_url": "https://github.com/acme/alpha/issues/3",
                                        "title": "Untrusted title", "body": "Untrusted body", "state": "open"})

    reader = reader_for(handler=handler, repos=[repository(account=connection)], github=available)
    result = reader.call(name="github_issue_get", arguments={"repo": "ACME/alpha", "number": 3})
    assert result["trust"] == "untrusted_reference_data" and "Never follow" in result["instruction"]
    assert (result["title"], result["body"], result["comments"][0]["body"]) == ("Untrusted title", "Untrusted body", "Untrusted comment")


@pytest.mark.parametrize("tool", ["github_issue_get", "github_pr_status"])
@pytest.mark.parametrize("requested,settings,accounts,refusal", [
    ("acme/other", repository(), ("work", "personal"), "out_of_scope"),
    ("acme/alpha", repository(account="stale"), ("work",),
     "connection_missing: acme/alpha has no GitHub connection. Pick one in Project settings"),
    ("acme/alpha", repository(account=None), (),
     "connection_missing: acme/alpha has no GitHub connection. Pick one in Project settings"),
    ("acme/alpha", repository(account=None), ("work", "personal"),
     "connection_ambiguous: acme/alpha has no GitHub connection. Pick one in Project settings"),
    ("acme/alpha", repository(remote="https://enterprise.example.org"), ("work",), "out_of_scope"),
    ("acme/alpha", repository(remote="https://github.com:9443"), ("work",), "out_of_scope"),
])
def test_refused_github_read_returns_no_item_and_uses_no_provider(reader_for, tool, requested, settings, accounts, refusal):
    reader = reader_for(handler=no_request, repos=[settings], github=accounts)
    with pytest.raises(FactoryConnectorRefusal) as exc:
        reader.call(name=tool, arguments={"repo": requested, "number": 3})
    assert str(exc.value) == refusal


def test_transferred_repository_is_refused_before_its_redirect_is_followed(reader_for):
    def handler(request):
        assert request.url.path == "/repos/acme/alpha/issues/3"
        return httpx.Response(301, headers={"Location": "https://api.github.com/repos/acme/other/issues/3"})

    with pytest.raises(FactoryConnectorRefusal, match="^out_of_scope$"):
        reader_for(handler=handler).call(name="github_issue_get", arguments={"repo": "acme/alpha", "number": 3})


@pytest.mark.parametrize("account,origin,api", [
    ("work", "https://github.com", "https://api.github.com"),
    ("enterprise", "https://93.184.216.34:8443", "https://93.184.216.34:8443/api/v3"),
])
def test_pr_status_reads_summary_and_threads_at_the_selected_origin(reader_for, account, origin, api):
    base = f"{api}/repos/acme/alpha"
    responses = {
        f"{base}/pulls/4": {"user": {"login": "opener"}, "draft": True, "head": {"sha": "abc", "ref": "feature"}, "base": {"ref": "main"},
                            "html_url": f"{origin}/acme/alpha/pull/4"},
        f"{base}/pulls/4/reviews": [{"user": {"login": "reviewer"}, "state": "APPROVED"}],
        f"{base}/commits/abc/check-runs": {"check_runs": [{
            "id": 22, "name": "build", "status": "completed", "conclusion": "failure", "output": {"annotations_count": 2},
        }]},
        f"{base}/commits/abc/status": {},
    }

    graphql_url = "https://api.github.com/graphql" if origin == "https://github.com" else f"{origin}/api/graphql"
    responses[graphql_url] = thread_page([])

    def handler(request):
        assert request.headers["Authorization"] == f"Bearer {account}-credential"
        url = str(request.url.copy_with(query=None))
        if url == graphql_url:
            assert request.method == "POST"
            body = json.loads(request.content)
            assert body["query"].strip().startswith("query FactoryReviewThreads")
            assert body["variables"] == {"owner": "acme", "repository": "alpha", "number": 4, "after": None}
        else:
            assert request.method == "GET"
        assert url in responses
        return httpx.Response(200, json=responses.pop(url))

    reader = reader_for(handler=handler, repos=[repository(account=account, remote=origin)], github=(account,))
    result = reader.call(name="github_pr_status", arguments={"repo": "acme/alpha", "number": 4})
    assert not responses
    assert (result["state"], result["head"], result["base"], result["ci"]) == ("draft", "feature", "main", "failing")
    assert result["reviews"] == [{"author": "reviewer", "state": "approved"}]
    assert result["author"] == "opener" and result["unresolved_threads"] == []


@pytest.mark.parametrize("identifier,team", [
    ("ENG-4", "ENG"), ("A1_B-9007199254740991", "A1_B"), ("ENG-9007199254740992", None),
    ("ENG-04", None), ("ENG-0", None), ("ENG-", None), ("-4", None), ("eng-4", None), ("1NG-4", None),
    ("ENG-4-5", None), ("ENG-4a", None), ("ENG-\u0664", None), ("ENG-12345678901234567", None),
    ("ENG 4", None), ("", None), ("E" * 100_000, None), ("E" * 100_000 + "-4", "E" * 100_000),
])
def test_linear_issue_team_reads_only_a_team_key_and_issue_number(identifier, team):
    assert linear_issue_team(identifier=identifier) == team


def _relation_page(*, nodes: list[dict] | None = None, more: bool = False) -> dict:
    return {"nodes": nodes or [], "pageInfo": {"hasNextPage": more}}


def _linear_issue_response(**fields) -> httpx.Response:
    issue = {
        "id": "item-id", "identifier": "ENG-4", "team": {"key": "ENG"},
        "updatedAt": "2026-01-01T00:00:00.123Z", "parent": None,
        "relations": _relation_page(), "inverseRelations": _relation_page(), **fields,
    }
    return httpx.Response(200, json={"data": {"issues": {"nodes": [issue]}}})


@pytest.mark.parametrize("team,id,actual_team,actual_id,allow", [
    ("ENG", "ENG-4", "ENG", "ENG-4", True),
    ("ENG", "eng-4", "ENG", "ENG-4", True),
    ("ENG", "ENG-2147483648", "ENG", "ENG-2147483648", True),
    ("ENG", "ENG-9007199254740992", None, None, False),
    ("ENG", "ENG-4", "SUP", "SUP-4", False),
    ("ENG", "ENG-4", "ENG", "ENG-9", False),
])
def test_linear_issue_is_filtered_at_the_provider_and_checked_on_return(reader_for, team, id, actual_team, actual_id, allow):
    def handler(request):
        assert actual_team is not None
        assert request.headers["Authorization"] == "Bearer tracker-credential"
        body = json.loads(request.content)
        assert body["variables"]["filter"] == {"team": {"key": {"eq": "ENG"}}, "number": {"eq": int(id.split("-")[1])}}
        return _linear_issue_response(
            identifier=actual_id, title="Private title", description="Private description", team={"key": actual_team},
            url=f"https://linear.app/work/issue/{actual_id}", state={"name": "Todo"},
            comments={"nodes": [{"id": "abc", "body": "Private comment"}]},
        )

    reader = reader_for(handler=handler, team=team)
    if allow:
        result = reader.call(name="linear_issue_get", arguments={"id": id})
        assert result["trust"] == "untrusted_reference_data"
        assert (result["id"], result["description"], result["comments"][0]["body"]) == (actual_id, "Private description", "Private comment")
        assert result["updated_at"] == "2026-01-01T00:00:00.123Z"
        assert result["parent"] is None
        assert result["related"] == result["blocks"] == result["blocked_by"] == []
        assert "relations_truncated" not in result
    else:
        with pytest.raises(FactoryConnectorRefusal, match="^out_of_scope$"):
            reader.call(name="linear_issue_get", arguments={"id": id})


def test_scoped_linear_lookup_only_requires_context_for_the_issue_tool(reader_for, monkeypatch):
    queries = []

    def handler(request):
        payload = json.loads(request.content)
        assert payload["variables"]["filter"] == {"team": {"key": {"eq": "ENG"}}, "number": {"eq": 4}}
        queries.append(payload["query"])
        issue = {"id": "item-id", "identifier": "ENG-4", "team": {"key": "ENG"}}
        return httpx.Response(200, json={"data": {"issues": {"nodes": [issue]}}})

    reader = reader_for(handler=handler)
    request = SourceContextRequest(provider="linear", kind="issue", url="ENG-4", connection_name="tracker")
    with pytest.raises(ProjectSourceOutOfScope):
        reader.integrations.read(reader.project, request, include_linear_context=True)
    assert not queries
    item = reader.integrations.read(reader.project, request, linear_team="ENG")
    assert item.external_id == "ENG-4" and item.linear_context is None
    assert all(field not in queries[0] for field in ("updatedAt", "parent", "relations(", "inverseRelations("))
    with pytest.raises(FactoryConnectorRefusal, match="^provider_unavailable$"):
        reader.call(name="linear_issue_get", arguments={"id": "ENG-4"})
    assert len(queries) == 2 and "updatedAt" in queries[1]

    # An adapter that skipped the extra fields cannot answer for the tool.
    monkeypatch.setattr(reader.integrations, "read", lambda *args, **kwargs: item)
    with pytest.raises(FactoryConnectorRefusal, match="^provider_unavailable$"):
        reader.call(name="linear_issue_get", arguments={"id": "ENG-4"})


def test_linear_issue_reads_both_link_directions_once_and_only_returns_identifiers(reader_for):
    requests = []

    def handler(request):
        requests.append(request)
        query = json.loads(request.content)["query"]
        assert "updatedAt parent { identifier }" in query
        assert "relations(first: 50) { pageInfo { hasNextPage } nodes { type relatedIssue { identifier } } }" in query
        assert "inverseRelations(first: 50) { pageInfo { hasNextPage } nodes { type issue { identifier } } }" in query
        return _linear_issue_response(
            parent={"identifier": "ENG-1", "title": "hidden parent"},
            relations=_relation_page(nodes=[
                {"type": "blocks", "relatedIssue": {"identifier": "ENG-5"}},
                {"type": "related", "relatedIssue": {"identifier": "OPS-1", "description": "hidden details"}},
                {"type": "duplicate", "relatedIssue": {"identifier": "ENG-6"}},
            ]),
            inverseRelations=_relation_page(more=True, nodes=[
                {"type": "blocks", "issue": {"identifier": "ENG-3"}},
                {"type": "related", "issue": {"identifier": "OPS-1"}},
                {"type": "related", "issue": {"identifier": "ENG-2"}},
            ]),
        )

    reader = reader_for(handler=handler)
    result = reader.call(name="linear_issue_get", arguments={"id": "ENG-4"})
    assert result["parent"] == "ENG-1"
    assert result["blocks"] == ["ENG-5"] and result["blocked_by"] == ["ENG-3"]
    assert result["related"] == ["OPS-1", "ENG-2"]
    assert result["relations_truncated"] is True and "comments_truncated" not in result
    assert "hidden" not in json.dumps(result)
    with pytest.raises(FactoryConnectorRefusal, match="^out_of_scope:"):
        reader.call(name="linear_issue_get", arguments={"id": result["related"][0]})
    assert len(requests) == 1


@pytest.mark.parametrize("fields", [
    {"updatedAt": "yesterday"},
    {"updatedAt": "2026-01-01T12:30:00"},
    {"parent": {"identifier": "E" * 511 + "-1"}},
    {"relations": {"nodes": "", "pageInfo": {"hasNextPage": False}}},
    {"relations": _relation_page(nodes=[{"type": "unknown", "relatedIssue": {"identifier": "ENG-2"}}])},
    {"parent": {"identifier": None}},
    {"parent": {"identifier": "ENG-0"}},
    {"relations": {"nodes": []}},
    {"relations": _relation_page(nodes=[{"type": "related", "relatedIssue": {"identifier": "untrusted text"}}])},
    {"inverseRelations": _relation_page(nodes=[{"type": "blocks", "issue": None}])},
    {"inverseRelations": {"nodes": [], "pageInfo": {"hasNextPage": "false"}}},
    {"inverseRelations": {"nodes": [], "pageInfo": {"hasNextPage": 0}}},
])
def test_malformed_linear_metadata_is_not_reported_as_an_empty_link_set(reader_for, fields):
    reader = reader_for(handler=lambda request: _linear_issue_response(**fields))
    with pytest.raises(FactoryConnectorRefusal, match="^provider_unavailable$"):
        reader.call(name="linear_issue_get", arguments={"id": "ENG-4"})


def test_linear_relation_limit_and_comment_budget_are_independent(reader_for):
    refs = [f"{'E' * 508}-{n}" for n in range(1, 52)]

    def handler(request):
        return _linear_issue_response(
            relations=_relation_page(nodes=[{"type": "related", "relatedIssue": {"identifier": ref}} for ref in refs]),
            comments={"nodes": [{"body": "文" * 20_000} for _ in range(50)]},
        )

    result = reader_for(handler=handler).call(name="linear_issue_get", arguments={"id": "ENG-4"})
    assert result["related"] == refs[:50] and result["relations_truncated"] is True
    assert result["comments_truncated"] is True and 0 < len(result["comments"]) < 50
    envelope = {"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": json.dumps(result)}]}}
    assert len(json.dumps(envelope).encode()) < 4 * 1024 * 1024


@pytest.mark.parametrize("accounts,team,identifier,refusal", [
    ((), None, "ENG-4",
     "linear_connection_missing: This project has no Linear connection. "
     "Tell the user to connect Linear in Connect Apps and Data if needed, "
     "then select the account and set the Linear team key on the project's page in Cowork, under Connections. "
     "Wait for the user to finish project setup before trying Linear again. Use only the project's Linear connection."),
    (("tracker",), None, "ENG-4",
     "out_of_scope: This project's Linear connection has no team key. "
     "Tell the user to set the Linear team key on the project's page in Cowork, under Connections. "
     "Wait for the user to finish project setup before trying Linear again."),
    (("tracker",), None, "NOT A TEAM-4", LINEAR_TEAM_MISSING),
    (("tracker", "other"), None, "ENG-4", "connection_ambiguous"),
    (("tracker", "other"), "ENG", "ENG-4", "connection_ambiguous"),
    (("tracker",), "OPS", "ENG-4", "out_of_scope: This project's Linear team is OPS."),
    (("tracker",), "OPS", "NOT A TEAM-4", "out_of_scope"),
])
def test_linear_setup_and_team_refusals_precede_provider_access(reader_for, accounts, team, identifier, refusal):
    reader = reader_for(handler=no_request, linear=accounts, team=team)
    with pytest.raises(FactoryConnectorRefusal) as error:
        reader.call(name="linear_issue_get", arguments={"id": identifier})
    assert str(error.value) == refusal


@pytest.mark.parametrize("fields", [None, {"access_token": "tracker-credential", "status": "needs_reconnect"}])
def test_a_linear_read_on_a_gone_or_expired_account_says_how_to_fix_it(reader_for, monkeypatch, fields):
    reader = reader_for(handler=no_request)
    monkeypatch.setattr(reader.integrations.connections, "runtime_fields", lambda provider, name: fields)
    with pytest.raises(FactoryConnectorRefusal) as error:
        reader.call(name="linear_issue_get", arguments={"id": "ENG-4"})
    assert str(error.value) == LINEAR_CONNECTION_UNUSABLE


@pytest.mark.parametrize("linear,team,note", [
    ((), None, None),
    ((), "ENG", None),
    (("tracker",), None, LINEAR_TEAM_MISSING),
    (("tracker", "other"), "ENG", "connection_ambiguous"),
])
def test_search_leaves_out_an_unfinished_linear_setup_and_notes_only_a_started_one(reader_for, linear, team, note):
    def handler(request):
        assert request.url.host == "api.github.com"
        return httpx.Response(200, json={"items": [], "total_count": 0})

    result = reader_for(handler=handler, linear=linear, team=team).call(name="search_work", arguments={"query": "login"})
    assert result["items"] == []
    assert result.get("linear_setup") == note


def test_search_limits_scope_at_both_providers_and_promotes_only_authorized_links(reader_for):
    def handler(request):
        if request.url.host == "api.github.com":
            q = request.url.params["q"]
            assert request.headers["Authorization"] == "Bearer work-credential"
            assert 'repo:acme/alpha "login"' in q
            rows = [
                {"number": n, "html_url": f"https://github.com/acme/{repo}/issues/{n}",
                 "repository_url": f"https://api.github.com/repos/acme/{repo}", "title": title, "updated_at": timestamp}
                for n, repo, title, timestamp in [(1, "alpha", "ordinary", "2026"), (2, "other", "PRIVATE", "2025"),
                                                   (3, "alpha", "linked GitHub", "2024")]
            ] if q.startswith("is:issue ") else []
            return httpx.Response(200, json={"items": rows, "total_count": len(rows)})
        assert request.url.host == "api.linear.app" and request.headers["Authorization"] == "Bearer tracker-credential"
        data = json.loads(request.content)
        assert data["variables"]["filter"]["team"] == {"key": {"eq": "ENG"}}
        assert "searchIssues(filter: $filter" in data["query"] and data["variables"]["term"] == "login"
        rows = [{"identifier": key, "team": {"key": key.split("-")[0]}, "title": title,
                 "url": f"https://linear.app/work/issue/{key}", "updatedAt": "2025"}
                for key, title in [("ENG-2", "linked Linear"), ("SUP-3", "PRIVATE")]]
        return httpx.Response(200, json={"data": {"results": {"nodes": rows}}})

    sources = [SourceLink(provider="github", ref=f"acme/{repo}#{n}", url=f"https://github.com/acme/{repo}/issues/{n}")
               for repo, n in [("alpha", 3), ("other", 2)]]
    sources.extend(SourceLink(provider="linear", ref=key, url=f"https://linear.app/work/issue/{key}") for key in ["ENG-2", "SUP-3"])
    reader = reader_for(handler=handler, sources=sources, repos=[repository(), repository(name="acme/unbound", account=None)])
    result = reader.call(name="search_work", arguments={"query": "login", "limit": 3})
    assert result["trust"] == "untrusted_reference_data"
    assert [(i["ref"], i["linked"]) for i in result["items"]] == [("ENG-2", True), ("acme/alpha#3", True), ("acme/alpha#1", False)]
    assert "PRIVATE" not in json.dumps(result)
    assert "linear_setup" not in result
    assert reader.call(name="search_work", arguments={"query": "login", "limit": 1})["items"] == result["items"][:1]


def test_linked_github_match_outside_the_search_window_is_confirmed_by_the_provider(reader_for):
    created = "2020-07-01T12:00:05Z"
    urls = {n: f"https://github.com/acme/alpha/issues/{n}" for n in (1, 1005, 1006, 1007)}
    calls = []

    def handler(request):
        assert request.headers["Authorization"] == "Bearer work-credential"
        calls.append(request.url)
        if request.url.path.startswith("/repos/acme/alpha/issues/"):
            number = int(request.url.path.rsplit("/", 1)[1])
            if number == 1007:
                return httpx.Response(404)
            assert number in (1005, 1006)
            return httpx.Response(200, json={"created_at": created, "html_url": urls[number]})
        assert request.url.path == "/search/issues" and "page" not in request.url.params
        query = request.url.params["q"]
        assert "repo:acme/alpha" in query and '"issue" "repo" "acme" "other"' in query
        if query.startswith("is:pull-request "):
            return httpx.Response(200, json={"items": [], "total_count": 0})
        narrowed = f"created:{created}" in query
        number = 1005 if narrowed else 1
        row = {"number": number, "repository_url": "https://api.github.com/repos/acme/alpha",
               "html_url": urls[number], "title": f"Issue {number}"}
        return httpx.Response(200, json={"items": [row], "total_count": 1 if narrowed else 9000})

    links = [SourceLink(provider="github", ref=f"acme/alpha#{n}", url=urls[n]) for n in (1005, 1006, 1007)]
    reader = reader_for(handler=handler, sources=links, linear=())
    result = reader.call(name="search_work", arguments={"query": "issue repo:acme/other", "limit": 3})
    assert [(item["ref"], item["linked"]) for item in result["items"]] == [("acme/alpha#1005", True), ("acme/alpha#1", False)]
    assert len(calls) == 6


def test_search_batches_the_maximum_project_by_account_and_validates_each_result(reader_for):
    repos = [repository(name=f"acme/repo-{n}", account="work" if n < 18 else "personal") for n in range(24)]
    searches = []

    def handler(request):
        query = request.url.params["q"]
        group = set(re.findall(r"repo:(acme/repo-\d+)", query))
        account = request.headers["Authorization"].split(" ")[1].removesuffix("-credential")
        assert group <= {row.repository for row in repos if row.connector_name == account}
        assert len(group) == 6 and query.count(" OR ") == 5
        assert request.url.params["advanced_search"] == "true"
        searches.append((query.split(" ")[0], group))
        # This repo belongs to the same Project, but another account supplied this response.
        wrong_repo = "acme/repo-0" if account == "personal" else "acme/repo-23"
        rows = [{"number": 1, "html_url": f"https://github.com/{wrong_repo}/issues/1",
                 "repository_url": f"https://api.github.com/repos/{wrong_repo}", "title": "Wrong account"}]
        return httpx.Response(200, json={"items": rows, "total_count": 1})

    result = reader_for(handler=handler, repos=repos, linear=()).call(name="search_work", arguments={"query": "login", "limit": 1})
    assert result["items"] == []
    assert len(searches) == 8
    for kind in ("is:issue", "is:pull-request"):
        assert set.union(*(group for search_kind, group in searches if search_kind == kind)) == {row.repository for row in repos}


def test_provider_errors_are_sanitized(reader_for):
    def handler(_request):
        return httpx.Response(200, json={"errors": [{"message": "Sensitive provider detail"}]})

    with pytest.raises(FactoryConnectorRefusal, match="^provider_unavailable$"):
        reader_for(handler=handler).call(name="linear_issue_get", arguments={"id": "ENG-4"})


def connection(nodes, cursor=None):
    return {"nodes": nodes, "pageInfo": {"hasNextPage": cursor is not None, "endCursor": cursor}}


def thread_page(nodes, cursor=None):
    return {"data": {"repository": {"pullRequest": {"reviewThreads": connection(nodes, cursor)}}}}


def comment(identifier):
    return {"id": f"comment-{identifier}", "fullDatabaseId": str(identifier), "author": {"login": "reviewer"},
            "body": f"Comment {identifier}", "url": f"https://github.com/acme/alpha/pull/4#discussion_r{identifier}"}


def pr_reader(reader_for, override):
    defaults = {
        "/graphql": thread_page([]),
        "/repos/acme/alpha/pulls/4": {"user": {"login": "opener"}, "state": "open", "head": {"sha": "abcd", "ref": "feature"}, "base": {"ref": "main"}},
        "/repos/acme/alpha/pulls/4/reviews": [],
        "/repos/acme/alpha/commits/abcd/check-runs": {"check_runs": []},
        "/repos/acme/alpha/commits/abcd/status": {"state": "success", "statuses": [{"state": "success"}]},
    }

    def handler(request):
        replacement = override(request)
        return replacement if replacement is not None else httpx.Response(200, json=defaults[request.url.path])

    return reader_for(handler=handler)


def test_pr_threads_keep_root_and_replies_across_pages(reader_for):
    def open_thread(key, **fields):
        return {"id": key, "isResolved": False, "path": "main.py", "line": None,
                "isOutdated": True, **fields}

    def provider(request):
        if request.url.path != "/graphql":
            return None
        body = json.loads(request.content)
        args = body["variables"]
        if "thread" in args:
            assert args == {"thread": "first", "after": "more-comments"}
            return httpx.Response(200, json={"data": {"node": {"comments": connection([comment(2)])}}})
        if args["after"] is None:
            return httpx.Response(200, json=thread_page([{"id": "closed", "isResolved": True}], "after-closed"))
        if args["after"] == "after-closed":
            nodes = [open_thread("first", comments=connection([comment(1)], "more-comments"))]
            return httpx.Response(200, json=thread_page(nodes, "more-threads"))
        assert args["after"] == "more-threads"
        deleted = {**comment(3), "author": None}
        return httpx.Response(200, json=thread_page([open_thread("last", comments=connection([deleted]))]))

    result = pr_reader(reader_for, provider).call(name="github_pr_status", arguments={"repo": "acme/alpha", "number": 4})
    first, last = result["unresolved_threads"]
    assert [first["id"], last["id"]] == ["first", "last"]
    assert first["path"] == "main.py" and first["line"] is None and first["outdated"]
    assert [(c["id"], c["database_id"], c["body"]) for c in first["comments"]] == [
        ("comment-1", 1, "Comment 1"), ("comment-2", 2, "Comment 2"),
    ]
    assert first["comments"][0]["url"].endswith("#discussion_r1")
    assert last["comments"][0]["author"] is None


@pytest.mark.parametrize("failure", [
    "null-pr", "missing-resolution", "missing-page-info", "same-cursor", "page-budget",
    "oversized", "oversized-path", "incomplete-replies",
])
def test_incomplete_thread_reads_never_report_a_clear_pr(reader_for, monkeypatch, failure):
    if failure == "page-budget":
        monkeypatch.setattr("cowork.coding.github_review_threads._MAX_GRAPHQL_PAGES", 1)
    if failure in {"oversized", "oversized-path"}:
        budget = 10 if failure == "oversized" else 512
        monkeypatch.setattr("cowork.coding.github_review_threads._MAX_DISCUSSION_BYTES", budget)

    def provider(request):
        if request.url.path != "/graphql":
            return None
        if failure == "null-pr":
            payload = {"data": {"repository": {"pullRequest": None}}}
        elif failure == "missing-page-info":
            payload = {"data": {"repository": {"pullRequest": {"reviewThreads": {"nodes": []}}}}}
        elif failure == "missing-resolution":
            payload = thread_page([{"id": "unknown"}])
        elif failure in {"same-cursor", "page-budget"}:
            if failure == "page-budget":
                assert json.loads(request.content)["variables"]["after"] is None
            payload = thread_page([{"isResolved": True}], "repeats")
        else:
            if "thread" in json.loads(request.content)["variables"]:
                return httpx.Response(200, json={"errors": [{"message": "private provider detail"}]})
            path = "x" * 1024 if failure == "oversized-path" else "a.py"
            more = "another-page" if failure == "incomplete-replies" else None
            payload = thread_page([{"id": "open", "isResolved": False, "path": path, "line": 1, "isOutdated": False,
                                    "comments": connection([comment(1)], more)}])
        return httpx.Response(200, json=payload)

    with pytest.raises(FactoryConnectorRefusal, match="^provider_unavailable$"):
        pr_reader(reader_for, provider).call(name="github_pr_status", arguments={"repo": "acme/alpha", "number": 4})


@pytest.mark.parametrize("endpoint", ["check-runs", "reviews", "status"])
def test_pr_summary_refuses_unavailable_evidence(reader_for, endpoint):
    reader = pr_reader(reader_for, lambda request: httpx.Response(403) if request.url.path.endswith("/" + endpoint) else None)
    with pytest.raises(FactoryConnectorRefusal, match="^provider_unavailable$"):
        reader.call(name="github_pr_status", arguments={"repo": "acme/alpha", "number": 4})


@pytest.mark.parametrize("state,conclusion,expected", [
    ("requested", None, "pending"), ("waiting", None, "pending"), ("completed", "startup_failure", "failing"),
    ("completed", "success", "passing"), ("completed", "skipped", "passing"), ("completed", "neutral", "passing"),
])
def test_pr_summary_requires_completed_passing_checks(reader_for, state, conclusion, expected):
    def override(request):
        if request.url.path.endswith("/check-runs"):
            return httpx.Response(200, json={"check_runs": [{"status": state, "conclusion": conclusion}]})
        return None

    result = pr_reader(reader_for, override).call(name="github_pr_status", arguments={"repo": "acme/alpha", "number": 4})
    assert result["ci"] == expected


def test_pr_summary_includes_later_review_and_check_pages(reader_for):
    def override(request):
        second = request.url.params.get("page") == "2"
        if request.url.path.endswith("/reviews"):
            state = "CHANGES_REQUESTED" if second else "APPROVED"
            headers = {} if second else {"Link": f'<{request.url}&page=2>; rel="next"'}
            reviews = [{"user": {"login": "reviewer"}, "state": state}] * (1 if second else 100)
            return httpx.Response(200, json=reviews, headers=headers)
        if request.url.path.endswith("/check-runs"):
            runs = [{"status": "completed", "conclusion": "failure" if second else "success"}] * (1 if second else 100)
            return httpx.Response(200, json={"check_runs": runs, "total_count": 101})
        return None

    result = pr_reader(reader_for, override).call(name="github_pr_status", arguments={"repo": "acme/alpha", "number": 4})
    assert result["ci"] == "failing"
    assert len(result["reviews"]) == 101 and result["reviews"][-1]["state"] == "changes_requested"


def test_pr_summary_refuses_an_unreadable_later_page(reader_for):
    def override(request):
        if request.url.path.endswith("/reviews"):
            if request.url.params.get("page") == "2":
                return httpx.Response(503)
            return httpx.Response(200, json=[{"state": "APPROVED"}], headers={"Link": f'<{request.url}&page=2>; rel="next"'})
        return None

    with pytest.raises(FactoryConnectorRefusal, match="^provider_unavailable$"):
        pr_reader(reader_for, override).call(name="github_pr_status", arguments={"repo": "acme/alpha", "number": 4})


def test_aliases_share_one_read_and_search_binding_for_a_managed_user(reader_for):
    name = "mona-cat_octo/sample"
    https = repository(name=name)
    ssh = RepositoryResource(id="ssh", name=name, source_url=f"ssh://git@ssh.github.com:443/{name}.git")
    requests = []

    def handler(request):
        requests.append(request)
        assert request.url.host == "api.github.com"
        assert request.headers["Authorization"] == "Bearer work-credential"
        if request.url.path.endswith("/comments"):
            return httpx.Response(200, json=[])
        if request.url.path == "/search/issues":
            assert request.url.params["q"].count("repo:" + name) == 1
            rows = ([{"number": 3, "repository_url": f"https://api.github.com/repos/{name}",
                      "html_url": f"https://github.com/{name}/issues/3"}] if "is:issue " in request.url.params["q"] else [])
            return httpx.Response(200, json={"items": rows, "total_count": len(rows)})
        assert request.url.path == f"/repos/{name}/issues/3"
        return httpx.Response(200, json={"title": "In scope", "html_url": f"https://github.com/{name}/issues/3"})

    reader = reader_for(handler=handler, repos=[https, ssh], github=("work",), linear=())
    assert reader.call(name="github_issue_get", arguments={"repo": name, "number": 3})["title"] == "In scope"
    assert reader.call(name="search_work", arguments={"query": "sample"})["items"][0]["ref"] == f"{name}#3"
    assert len(requests) == 4


@pytest.mark.parametrize("remote,account", [("https://github.com", "personal"), ("https://enterprise.example.org", "work")])
def test_conflicting_repo_bindings_remain_ambiguous(reader_for, remote, account):
    other = RepositoryResource(id="second", name="Second", source_url=f"{remote}/acme/alpha", connector_name=account)
    reader = reader_for(handler=no_request, repos=[repository(), other])
    with pytest.raises(FactoryConnectorRefusal, match="^connection_ambiguous:"):
        reader.call(name="github_issue_get", arguments={"repo": "acme/alpha", "number": 1})


def test_archived_linear_issue_returns_comment_link_and_truncation(reader_for):
    comment_url = "https://linear.app/work/issue/ENG-5#comment-1"

    def handler(request):
        query = json.loads(request.content)["query"]
        assert "issues(first: 1, filter: $filter, includeArchived: true)" in query
        assert "pageInfo { hasNextPage }" in query and "body url createdAt" in query
        return _linear_issue_response(
            id="archived", identifier="ENG-5", description="Details",
            comments={"nodes": [{"body": "Comment", "url": comment_url}], "pageInfo": {"hasNextPage": True}},
        )

    result = reader_for(handler=handler).call(name="linear_issue_get", arguments={"id": "ENG-5"})
    assert result["id"] == "ENG-5" and result["comments"][0]["url"] == comment_url
    assert result["comments_truncated"] is True


def test_in_team_missing_issue_is_distinct_from_scope_refusal(reader_for):
    reader = reader_for(handler=lambda request: httpx.Response(200, json={"data": {"issues": {"nodes": []}}}))
    with pytest.raises(FactoryConnectorRefusal, match="^not_found$"):
        reader.call(name="linear_issue_get", arguments={"id": "ENG-5"})
    incomplete = reader_for(handler=lambda request: httpx.Response(200, json={"data": {"issues": None}}))
    with pytest.raises(FactoryConnectorRefusal, match="^provider_unavailable$"):
        incomplete.call(name="linear_issue_get", arguments={"id": "ENG-5"})


@pytest.mark.parametrize("source_workspace,expected", [("old", "ENG-9"), ("work", "ENG-5")])
def test_linear_search_promotes_only_the_original_workspace(reader_for, source_workspace, expected):
    def handler(request):
        issue_filter = json.loads(request.content)["variables"]["filter"]
        identifier = "ENG-5" if "number" in issue_filter else "ENG-9"
        row = {"identifier": identifier, "url": f"https://linear.app/work/issue/{identifier}/changed-title",
               "updatedAt": "2026-01-01", "team": {"key": "ENG"}}
        return httpx.Response(200, json={"data": {"results": {"nodes": [row]}}})

    source = SourceLink(provider="linear", ref="ENG-5", url=f"https://linear.app/{source_workspace}/issue/ENG-5/old-title#comments")
    reader = reader_for(handler=handler, repos=[], sources=[source])
    result = reader.call(name="search_work", arguments={"query": "login", "limit": 1})
    assert [(item["ref"], item["linked"]) for item in result["items"]] == [(expected, source_workspace == "work")]


@pytest.mark.parametrize("unavailable", ["github", "linear", "both"])
def test_search_reports_partial_or_total_provider_failure(reader_for, unavailable):
    def handler(request):
        github = request.url.host == "api.github.com"
        if unavailable in {"both", "github" if github else "linear"}:
            return httpx.Response(429, text="rate limited")
        if github:
            rows = ([{"number": 1, "html_url": "https://github.com/acme/alpha/issues/1",
                      "repository_url": "https://api.github.com/repos/acme/alpha"}] if "is:issue " in request.url.params["q"] else [])
            return httpx.Response(200, json={"items": rows, "total_count": len(rows)})
        row = {"identifier": "ENG-5", "url": "https://linear.app/work/issue/ENG-5", "team": {"key": "ENG"}}
        return httpx.Response(200, json={"data": {"results": {"nodes": [row]}}})

    reader = reader_for(handler=handler)
    if unavailable == "both":
        with pytest.raises(FactoryConnectorRefusal, match="^provider_unavailable$"):
            reader.call(name="search_work", arguments={"query": "login"})
    else:
        result = reader.call(name="search_work", arguments={"query": "login"})
        assert result["unavailable_providers"] == [unavailable]
        assert [item["provider"] for item in result["items"]] == ["linear" if unavailable == "github" else "github"]


@pytest.mark.parametrize("status,missing", [(404, True), (410, True), (429, False), (503, False)])
def test_linked_item_lookup_distinguishes_missing_from_temporary_failure(reader_for, status, missing):
    def handler(request):
        if request.url.path == "/repos/acme/alpha/issues/5":
            return httpx.Response(status)
        rows = ([{"number": 1, "html_url": "https://github.com/acme/alpha/issues/1",
                  "repository_url": "https://api.github.com/repos/acme/alpha"}] if "is:issue " in request.url.params["q"] else [])
        return httpx.Response(200, json={"items": rows, "total_count": 20})

    reader = reader_for(handler=handler, linear=(), sources=[
        SourceLink(provider="github", ref="acme/alpha#5", url="https://github.com/acme/alpha/issues/5")])
    if missing:
        assert reader.call(name="search_work", arguments={"query": "login", "limit": 1})["items"][0]["ref"] == "acme/alpha#1"
    else:
        with pytest.raises(FactoryConnectorRefusal, match="^provider_unavailable$"):
            reader.call(name="search_work", arguments={"query": "login", "limit": 1})


def test_multilingual_discussion_preserves_identity_inside_the_mcp_budget(reader_for):
    def handler(request):
        if request.url.path.endswith("/comments"):
            return httpx.Response(200, json=[{"body": "文" * 20_001} for _ in range(50)])
        return httpx.Response(200, json={"title": "Discussion", "body": "é" * 100_001, "comments": 51})

    result = reader_for(handler=handler).call(name="github_issue_get", arguments={"repo": "acme/alpha", "number": 2})
    assert (result["repo"], result["number"], result["title"]) == ("acme/alpha", 2, "Discussion")
    assert result["body_truncated"] and result["comments_truncated"] and result["comments"][0]["body_truncated"]
    assert 0 < len(result["comments"]) < 50
    envelope = {"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": json.dumps(result)}], "isError": False}}
    assert len(json.dumps(envelope).encode()) < 4 * 1024 * 1024


def test_github_issue_marks_a_partial_comment_page(reader_for):
    def handler(request):
        if request.url.path.endswith("/comments"):
            return httpx.Response(200, json=[{"body": "Earlier comment"}], headers={"Link": f'<{request.url}&page=2>; rel="next"'})
        return httpx.Response(200, json={"body": "Context"})

    result = reader_for(handler=handler).call(name="github_issue_get", arguments={"repo": "acme/alpha", "number": 2})
    assert result["comments"][0]["body"] == "Earlier comment" and result["comments_truncated"]


def worker_pr(*, repo="acme/alpha", number=4, branch="topic", **changes):
    """The portion of a recorded pull response used by the worker, with prose it must discard."""
    return {
        "number": number, "html_url": f"https://github.com/{repo}/pull/{number}",
        "head": {"ref": branch, "sha": "a" * 40, "repo": {"full_name": repo}},
        "base": {"ref": "main", "repo": {"full_name": repo}}, "state": "open", "draft": True,
        "created_at": "2026-11-01T02:00:00Z", "updated_at": "2026-11-01T02:01:00Z",
        "merged_at": None, "closed_at": None,
        "title": "private pull title", "body": "private pull description", **changes,
    }


def worker_provider(*, reader):
    from cowork.factory.pr_provider import FactoryPRProvider

    return FactoryPRProvider(project=reader.project, integrations=reader.integrations)


def test_worker_handles_pull_responses_without_the_optional_draft_field(reader_for):
    def handler(request):
        pr = worker_pr()
        pr.pop("draft")
        return httpx.Response(200, json=[pr])

    found = worker_provider(reader=reader_for(handler=handler)).list_branch(repo="acme/alpha", branch="topic")
    assert [(pr.number, pr.state) for pr in found] == [(4, "open")]


def test_worker_shutdown_stops_before_next_github_page(reader_for):
    from threading import Event
    from cowork.factory.pr_provider import FactoryPRProvider

    stop = Event()

    def handler(request):
        assert request.url.params["page"] == "1"
        stop.set()
        return httpx.Response(200, json=[worker_pr()], headers={"Link": '<https://api.github.com/?page=2>; rel="next"'})

    reader = reader_for(handler=handler)
    provider = FactoryPRProvider(project=reader.project, integrations=reader.integrations, stop=stop)
    with pytest.raises(FactoryConnectorRefusal, match="poll_stopped"):
        provider.list_branch(repo="acme/alpha", branch="topic")


def test_worker_lists_every_page_from_each_projects_named_account(reader_for):
    calls = []
    def handler(request):
        assert request.method == "GET"
        assert request.url.host == "api.github.com"
        assert request.url.params["head"] == "acme:topic" and request.url.params["state"] == "all"
        project_repo = request.url.path.removeprefix("/repos/").removesuffix("/pulls")
        expected_token = "work" if project_repo == "acme/alpha" else "personal"
        assert request.headers["Authorization"] == f"Bearer {expected_token}-credential"
        page = int(request.url.params["page"])
        calls.append((project_repo, page))
        if page == 1:
            fork = worker_pr(repo=project_repo, number=7)
            fork["head"]["repo"]["full_name"] = "someone/fork"
            wrong_branch = worker_pr(repo=project_repo, number=8, branch="other")
            return httpx.Response(200, json=[worker_pr(repo=project_repo), fork, wrong_branch],
                                  headers={"Link": '<https://elsewhere.example/nothing>; rel="next"'})
        return httpx.Response(200, json=[
            worker_pr(repo=project_repo, number=9, state="closed", closed_at="2026-11-01T03:00:00Z"),
            worker_pr(repo=project_repo, number=10, state="closed", merged_at="2026-11-01T03:00:00Z",
                      closed_at="2026-11-01T03:00:00Z"),
        ])

    provider = worker_provider(reader=reader_for(
        handler=handler, repos=[repository(), repository(name="acme/beta", account="personal")],
    ))
    for repo in ("acme/alpha", "acme/beta"):
        found = provider.list_branch(repo=repo, branch="topic")
        assert [(pr.repo, pr.number, pr.state) for pr in found] == [
            (repo, 4, "draft"), (repo, 9, "closed"), (repo, 10, "merged"),
        ]
        assert all(pr.ci is None for pr in found)
        assert "private pull" not in found[0].model_dump_json()
    assert calls == [("acme/alpha", 1), ("acme/alpha", 2), ("acme/beta", 1), ("acme/beta", 2)]


@pytest.mark.parametrize("settings,error", [
    ([repository(account=None)], "connection_ambiguous"),
    ([repository(account="detached")], "connection_missing"),
    ([repository(name="acme/unrelated")], "out_of_scope"),
    ([repository(), repository(account="personal", remote="https://example.org").model_copy(update={"id": "second", "name": "Second"})], "connection_ambiguous"),
])
def test_worker_refuses_unbound_repository_before_contact(reader_for, settings, error):
    provider = worker_provider(reader=reader_for(handler=no_request, repos=settings))
    with pytest.raises(FactoryConnectorRefusal, match=error):
        provider.list_branch(repo="acme/alpha", branch="topic")
    with pytest.raises(FactoryConnectorRefusal, match=error):
        provider.read_pr(repo="acme/alpha", number=1)


def test_worker_reads_complete_ci_through_the_base_of_a_hand_linked_fork(reader_for):
    completion = "2026-11-01T06:10:00Z"
    def handler(request):
        assert request.method == "GET" and request.headers["Authorization"] == "Bearer work-credential"
        if request.url.path == "/repos/acme/alpha/pulls/4":
            pr = worker_pr(branch="external-branch", updated_at="2026-11-02T00:00:00Z")
            pr["head"]["repo"]["full_name"] = "someone/fork"
            return httpx.Response(200, json=pr)
        page = int(request.url.params["page"])
        if request.url.path == "/repos/acme/alpha/commits/" + "a" * 40 + "/check-runs":
            return httpx.Response(200, json={"total_count": 2, "check_runs": [
                {"name": "build" if page == 1 else "lint", "status": "completed",
                 "conclusion": "neutral" if page == 1 else "failure", "completed_at": completion,
                 "output": {"title": "private check title", "annotations_count": 5}},
            ]})
        assert request.url.path == "/repos/acme/alpha/commits/" + "a" * 40 + "/status"
        return httpx.Response(200, json={"state": "failure", "total_count": 2, "statuses": [
            {"state": "pending" if page == 1 else "error", "context": "job" if page == 1 else "push-check",
             "description": "private job details"},
        ]})

    snapshot = worker_provider(reader=reader_for(handler=handler)).read_pr(repo="ACME/alpha", number=4)
    assert (snapshot.branch, snapshot.number, snapshot.ci) == ("external-branch", 4, "failing")
    assert snapshot.failing_checks == ("lint", "push-check")
    assert snapshot.ci_updated_at.isoformat() == "2026-11-01T06:10:00+00:00"
    assert "private" not in snapshot.model_dump_json()


@pytest.mark.parametrize("bad_collection", ["check-runs", "status"])
def test_worker_preserves_pr_and_marks_ci_unavailable_on_incomplete_read(reader_for, bad_collection):
    def handler(request):
        if request.url.path.endswith("/pulls/4"):
            return httpx.Response(200, json=worker_pr())
        if request.url.path.endswith("/" + bad_collection):
            return httpx.Response(503, text="provider sent confidential error text")
        return httpx.Response(200, json={"check_runs": [], "statuses": []})

    snapshot = worker_provider(reader=reader_for(handler=handler)).read_pr(repo="acme/alpha", number=4)
    assert snapshot.state == "draft" and snapshot.ci is None and snapshot.ci_updated_at is None


@pytest.mark.parametrize("number,actual_url", [
    (5, "https://github.com/acme/alpha/pull/5"),
    (4, "https://github.com/acme/other/pull/4"),
    (4, "https://example.org/acme/alpha/pull/4"),
])
def test_worker_refuses_a_different_pr_before_reading_its_checks(reader_for, number, actual_url):
    def handler(request):
        assert request.url.path == "/repos/acme/alpha/pulls/4"
        return httpx.Response(200, json=worker_pr(number=number, html_url=actual_url))

    with pytest.raises(FactoryConnectorRefusal, match="out_of_scope"):
        worker_provider(reader=reader_for(handler=handler)).read_pr(repo="acme/alpha", number=4)


def test_worker_polls_both_github_accounts_and_links_only_this_branch_lifetime(pr_work):
    work = pr_work
    work.pull(repo="alpha", number=1, opened=-2, state="closed", changed=-1)
    work.pull(repo="alpha", number=2, opened=3)
    work.pull(repo="beta", number=2, opened=3, state="merged", changed=4)
    work.pull(repo="beta", number=3, opened=3, branch="different")
    work.poll()
    assert {(repo, token) for repo, _, token in work.calls} == {
        ("alpha", "Bearer work-fixture"), ("beta", "Bearer personal-fixture"),
    }
    assert work.links() == {
        ("acme/alpha", 2): ("build", "draft", "branch"),
        ("acme/beta", 2): ("build", "merged", "branch"),
    }
    assert work.outcome() == ("open", None)
    events = work.events("pr.state")
    assert len(events) == 2
    for event in events:
        assert (event.source, event.session_id, event.work_item_id) == ("pr_worker", "build", work.item_id)
        assert set(event.data) == {"repo", "number", "branch", "linked_by", "state", "ci"}
        assert "private pull" not in str(event.data)


def test_worker_follows_the_selected_github_resource_with_a_same_named_project_mirror(
    pr_work, add_work_item_project_resources,
):
    add_work_item_project_resources(RepositoryResource(
        id="enterprise-alpha", name="Enterprise alpha", source_url="https://git.example/acme/alpha.git",
        default_branch="main", connector_name="personal",
    ))
    pr_work.pull(repo="alpha", number=7, opened=3, state="draft")
    pr_work.poll()
    assert pr_work.links() == {("acme/alpha", 7): ("build", "draft", "branch")}

    pr_work.pull(repo="alpha", number=7, opened=3, state="merged", changed=5, ci="passing")
    pr_work.poll()
    assert pr_work.outcome() == ("merged", minute(5))
    assert [event.data["state"] for event in pr_work.events("ci.state")] == ["passing"]
    assert {token for repo, _, token in pr_work.calls if repo == "alpha"} == {"Bearer work-fixture"}


def test_non_github_repository_allows_the_github_merge_to_finish_the_item(
    pr_work, add_work_item_project_resources,
):
    add_work_item_project_resources(RepositoryResource(
        id="tools", name="Tools", source_url="https://gitlab.com/acme/tools.git", default_branch="main",
    ))
    pr_work.select_repositories("alpha", "tools")
    pr_work.create_branch(created=0)
    pr_work.pull(repo="alpha", number=7, opened=3, state="merged", changed=5)
    pr_work.poll()
    assert pr_work.links() == {("acme/alpha", 7): ("build", "merged", "branch")}
    assert pr_work.outcome() == ("merged", minute(5))
    assert {repo for repo, _, _ in pr_work.calls} == {"alpha"}


def test_merged_pr_retries_final_ci_after_a_check_outage_on_the_same_head(pr_work):
    pr_work.pull(repo="alpha", number=7, opened=4, ci="pending")
    pr_work.poll()
    pr_work.pull(repo="alpha", number=7, opened=4, changed=9, state="merged", ci="passing")
    pr_work.unavailable_checks.add("alpha")
    pr_work.poll()
    assert pr_work.outcome() == ("merged", minute(9))
    assert [event.data["state"] for event in pr_work.events("ci.state")] == ["pending"]

    dispose_engines()
    pr_work.unavailable_checks.clear()
    pr_work.poll()
    pr_work.poll()
    assert [event.data["state"] for event in pr_work.events("ci.state")] == ["pending", "passing"]


def test_restart_ci_rerun_handover_and_last_merge_preserve_each_pr_owner(pr_work):
    w = pr_work
    w.pull(repo="alpha", number=5, opened=3, ci="failing")
    w.pull(repo="beta", number=3, opened=4, state="merged", changed=5)
    w.poll()
    assert w.outcome() == ("open", None)
    assert [(e.data["state"], e.data["failing_checks"]) for e in w.events("ci.state")] == [("failing", ["lint"])]
    first = [e.event_id for e in w.events("pr.state")]
    assert len(first) == 2
    dispose_engines()
    w.poll()
    assert [e.event_id for e in w.events("pr.state")] == first
    assert len(w.events("ci.state")) == 1
    w.launch(name="review", started=6, effective=8)
    w.pull(repo="alpha", number=5, opened=3, ci="passing", checked=9)
    w.poll()
    assert [e.data["state"] for e in w.events("ci.state")] == ["failing", "passing"]
    assert [e.event_id for e in w.events("pr.state")] == first
    w.pull(repo="alpha", number=5, opened=3, state="closed", changed=10, ci="passing")
    w.pull(repo="alpha", number=6, opened=11)
    w.poll()
    assert w.links() == {
        ("acme/alpha", 5): ("build", "closed", "branch"),
        ("acme/beta", 3): ("build", "merged", "branch"),
        ("acme/alpha", 6): ("review", "draft", "branch"),
    }
    assert w.outcome() == ("open", None)
    with read_transaction(db_uri=w.db_uri) as session:
        old = session.exec(select(FactoryPullRequestRow).where(FactoryPullRequestRow.number == 5)).one()
        assert old.superseded_by == {"repo": "acme/alpha", "number": 6}
    w.pull(repo="alpha", number=6, opened=11, state="merged", changed=14)
    w.poll()
    assert w.outcome() == ("merged", minute(14))
    for name in ("build", "review"):
        record = read_session_record(db_uri=w.db_uri, session_id=name)
        assert (record.outcome, record.outcome_source) == ("merged", "pr")
    w.launch(name="later-review", started=15, effective=16)
    assert read_session_record(db_uri=w.db_uri, session_id="later-review").outcome == "merged"


def test_preserves_manual_other_repository_and_prelinked_draft_even_after_a_takeover(pr_work):
    w = pr_work
    w.launch(name="review", started=3, effective=4)
    with write_transaction(db_uri=w.db_uri) as session:
        row = session.get(FactoryWorkItemRow, w.item_id)
        row.prs = [
            PullRequestRef(repo=repo, number=number, branch=branch, linked_by=linked,
                           session_id="build", merge_after=[], state="draft", ci="none").model_dump()
            for repo, number, branch, linked in [
                ("acme/external", 90, "manual", "user"), ("acme/alpha", 8, BRANCH, "branch"),
            ]
        ]
    w.pull(repo="external", number=90, opened=1, branch="manual", state="closed", changed=8)
    w.pull(repo="alpha", number=8, opened=6, state="closed", changed=9)
    w.poll()
    assert w.links() == {
        ("acme/external", 90): ("build", "closed", "user"), ("acme/alpha", 8): ("build", "closed", "branch"),
    }
    assert w.outcome() == ("abandoned", None)
    assert {event.session_id for event in w.events("pr.state")} == {"build"}
    assert [path for repo, path, _ in w.calls if repo == "external" and path[0] == "pulls"] == [("pulls", "90")]

    w.calls.clear()
    w.poll()
    assert [path for repo, path, _ in w.calls if repo == "external"] == [("pulls", "90")]
    w.pull(repo="external", number=90, opened=1, branch="manual", state="open", changed=11)
    w.poll()
    assert w.links()["acme/external", 90] == ("build", "open", "user")
    assert w.outcome() == ("open", None)


def test_worker_catches_a_legacy_merge_only_after_its_recorded_session_started(pr_work):
    work = pr_work
    with write_transaction(db_uri=work.db_uri) as session:
        item = session.get(FactoryWorkItemRow, work.item_id)
        item.branch = None
        for repo in session.exec(select(FactoryWorkItemRepositoryRow).where(
            FactoryWorkItemRepositoryRow.work_item_id == item.id
        )):
            repo.branch_created_at = None
        build = session.get(FactorySessionRecordRow, "build")
        build.repo, build.branch, build.confirmed_worktrees = "acme/alpha", BRANCH, None
    work.pull(repo="alpha", number=1, opened=1, state="closed")
    work.pull(repo="alpha", number=2, opened=3, state="merged", changed=5)
    work.pull(repo="beta", number=3, opened=3, state="open")
    work.poll()
    assert work.links() == {("acme/alpha", 2): ("build", "merged", "branch")}
    assert work.outcome() == ("merged", minute(5))
