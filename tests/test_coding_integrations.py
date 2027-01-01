from __future__ import annotations

import base64
import json
from pathlib import Path

import httpx
import pytest

from cowork.coding.integrations import DeveloperIntegrationService
from cowork.coding.project_models import (
    CodeProject,
    ProjectConnection,
    ProjectFolder,
    PublishRequest,
    PullRequestActionRequest,
    SourceContextRequest,
    SourceActionRequest,
    WorkItemSearchRequest,
)
from cowork.coding.workspace import GitRunner, WorkspaceError
from cowork.schemas.connectors import ConnectionSummaryResponse
from tests.support.git_https import git_https_remote, plant_credential_helper


class FakeConnections:
    def __init__(self, fields: dict[tuple[str, str], dict]) -> None:
        self.fields = fields

    def list(self):
        return [
            ConnectionSummaryResponse(engine=provider, name=name, display_name=name, status=values.get("status"))
            for (provider, name), values in self.fields.items()
        ]

    def runtime_fields(self, provider: str, name: str):
        return self.fields.get((provider, name))


def project(tmp_path: Path) -> CodeProject:
    return CodeProject(
        id="project",
        name="Product",
        folders=[ProjectFolder(id="folder", name="Folder", path=str(tmp_path))],
        connections=[
            ProjectConnection(provider="github", name="github-work", label="GitHub work"),
            ProjectConnection(provider="linear", name="linear-work", label="Linear work"),
            ProjectConnection(provider="slack", name="slack-work", label="Slack work"),
        ],
    )


def service(handler, fields: dict[tuple[str, str], dict], **kwargs) -> DeveloperIntegrationService:
    integration = DeveloperIntegrationService(None, transport=httpx.MockTransport(handler), **kwargs)
    integration.connections = FakeConnections(fields)  # type: ignore[assignment]
    return integration


def private_resolver(_host, _port, **_kwargs):
    return [(2, 1, 6, "", ("10.0.0.5", 443))]


@pytest.mark.parametrize("base_url", ["http://github.com", "https://10.0.0.5", "https://ghe.internal.example"])
def test_github_token_is_never_attached_to_an_insecure_or_private_base_url(tmp_path: Path, base_url: str) -> None:
    integration = service(
        lambda _request: pytest.fail("the token was sent to the network"),
        {("github", "github-work"): {"access_token": "secret", "base_url": base_url}},
        resolver=private_resolver,
    )
    current = project(tmp_path)

    with pytest.raises(WorkspaceError):
        integration.read(current, SourceContextRequest(
            provider="github", kind="issue", url=f"{base_url}/mindsdb/cowork/issues/42",
        ))
    with pytest.raises(WorkspaceError):
        integration.git_push_credentials(current, f"{base_url}/mindsdb/cowork.git", "github-work")
    with pytest.raises(WorkspaceError):
        integration.git_clone_credentials(repository_url=f"{base_url}/mindsdb/cowork.git", connection_name="github-work")
    with pytest.raises(WorkspaceError):
        integration.search(current, WorkItemSearchRequest(provider="github", query="login"))


def public_resolver(_host, _port, **_kwargs):
    return [(2, 1, 6, "", ("140.82.112.3", 443))]


GHE_ISSUE = SourceContextRequest(
    provider="github", kind="issue", url="https://ghe.example.com/mindsdb/cowork/issues/42",
)
GHE_FIELDS = {("github", "github-work"): {"access_token": "secret", "base_url": "https://ghe.example.com"}}


def test_github_enterprise_requests_connect_to_the_address_validated_at_resolution(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "140.82.112.3"
        assert request.headers["Host"] == "ghe.example.com"
        assert request.extensions["sni_hostname"] == "ghe.example.com"
        assert request.headers["Authorization"] == "Bearer secret"
        if request.url.path.endswith("/comments"):
            return httpx.Response(200, json=[])
        return httpx.Response(200, json={"title": "Pinned", "html_url": "https://ghe.example.com/mindsdb/cowork/issues/42"})

    integration = service(handler, GHE_FIELDS, resolver=public_resolver)

    assert integration.read(project(tmp_path), GHE_ISSUE).title == "Pinned"


def test_github_enterprise_request_is_refused_when_the_host_rebinds_to_a_private_address(tmp_path: Path) -> None:
    answers = iter([public_resolver, private_resolver])

    def rebinding_resolver(host, port, **kwargs):
        return next(answers)(host, port, **kwargs)

    served: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "140.82.112.3"
        served.append(request.url.path)
        return httpx.Response(200, json={"title": "Pinned"})

    integration = service(handler, GHE_FIELDS, resolver=rebinding_resolver)

    with pytest.raises(WorkspaceError, match="publicly routable"):
        integration.read(project(tmp_path), GHE_ISSUE)
    assert served == ["/api/v3/repos/mindsdb/cowork/issues/42"]


def test_github_enterprise_hosts_are_resolved_once_per_request(tmp_path: Path) -> None:
    resolutions: list[str] = []

    def counting_resolver(host, port, **kwargs):
        resolutions.append(host)
        return public_resolver(host, port, **kwargs)

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "140.82.112.3"
        return httpx.Response(200, json=[] if request.url.path.endswith("/comments") else {"title": "Pinned"})

    integration = service(handler, GHE_FIELDS, resolver=counting_resolver)
    integration.read(project(tmp_path), GHE_ISSUE)

    assert resolutions == ["ghe.example.com", "ghe.example.com"]


def test_github_enterprise_requests_fall_back_to_the_next_validated_address(tmp_path: Path) -> None:
    def dual_stack_resolver(_host, _port, **_kwargs):
        return [(30, 1, 6, "", ("2606:4700::6810:1", 443, 0, 0)), (2, 1, 6, "", ("140.82.112.3", 443))]

    attempts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request.url.host)
        if request.url.host != "140.82.112.3":
            raise httpx.ConnectError("Network is unreachable", request=request)
        assert request.headers["Host"] == "ghe.example.com"
        return httpx.Response(200, json=[] if request.url.path.endswith("/comments") else {"title": "Pinned"})

    integration = service(handler, GHE_FIELDS, resolver=dual_stack_resolver)

    assert integration.read(project(tmp_path), GHE_ISSUE).title == "Pinned"
    assert attempts[:2] == ["2606:4700::6810:1", "140.82.112.3"]


def test_github_enterprise_requests_spend_one_short_attempt_on_a_family_that_drops_packets(tmp_path: Path) -> None:
    def many_record_resolver(_host, _port, **_kwargs):
        v6 = [(30, 1, 6, "", (f"2606:4700::6810:{index}", 443, 0, 0)) for index in range(1, 9)]
        v4 = [(2, 1, 6, "", (f"140.82.112.{index}", 443)) for index in range(1, 9)]
        return v6 + v4

    attempts: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        if ":" in request.url.host:
            raise httpx.ConnectTimeout("timed out", request=request)
        return httpx.Response(200, json=[] if request.url.path.endswith("/comments") else {"title": "Pinned"})

    integration = service(handler, GHE_FIELDS, resolver=many_record_resolver)

    assert integration.read(project(tmp_path), GHE_ISSUE).title == "Pinned"
    first_request = attempts[:2]
    assert [request.url.host for request in first_request] == ["2606:4700::6810:1", "140.82.112.1"]
    assert first_request[0].extensions["timeout"]["connect"] < first_request[0].extensions["timeout"]["read"]
    assert first_request[0].extensions["sni_hostname"] == "ghe.example.com"


def test_github_enterprise_attempts_split_the_client_connect_timeout(tmp_path: Path) -> None:
    """The last attempt gets what the short ones left of the client's own
    connect timeout, which is 20 s for this service."""
    def many_record_resolver(_host, _port, **_kwargs):
        v6 = [(30, 1, 6, "", (f"2606:4700::6810:{index}", 443, 0, 0)) for index in range(1, 9)]
        v4 = [(2, 1, 6, "", (f"140.82.112.{index}", 443)) for index in range(1, 9)]
        return v6 + v4

    attempts: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        if request.url.host != "140.82.112.2":
            raise httpx.ConnectTimeout("timed out", request=request)
        return httpx.Response(200, json=[] if request.url.path.endswith("/comments") else {"title": "Pinned"})

    integration = service(handler, GHE_FIELDS, resolver=many_record_resolver)

    assert integration.read(project(tmp_path), GHE_ISSUE).title == "Pinned"
    first_request = attempts[:4]
    assert [request.url.host for request in first_request] == [
        "2606:4700::6810:1", "140.82.112.1", "2606:4700::6810:2", "140.82.112.2",
    ]
    assert [request.extensions["timeout"]["connect"] for request in first_request] == [3.0, 3.0, 3.0, 11.0]


def test_github_enterprise_requests_stay_pinned_through_an_environment_proxy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:3128")
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    proxies: list[object] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "140.82.112.3"
        assert request.headers["Host"] == "ghe.example.com"
        assert request.extensions["sni_hostname"] == "ghe.example.com"
        return httpx.Response(200, json=[] if request.url.path.endswith("/comments") else {"title": "Pinned"})

    def recording_transport(*, proxy=None, **_kwargs):
        proxies.append(proxy)
        return httpx.MockTransport(handler)

    monkeypatch.setattr(httpx, "HTTPTransport", recording_transport)
    integration = DeveloperIntegrationService(None, resolver=public_resolver)
    integration.connections = FakeConnections(GHE_FIELDS)  # type: ignore[assignment]

    assert integration.read(project(tmp_path), GHE_ISSUE).title == "Pinned"
    assert "http://proxy.example:3128" in proxies


def test_github_enterprise_same_origin_redirects_are_pinned_again(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "140.82.112.3"
        assert request.headers["Host"] == "ghe.example.com"
        if request.url.path == "/api/v3/repos/mindsdb/cowork/issues/42":
            return httpx.Response(301, headers={"Location": "https://ghe.example.com/api/v3/repos/mindsdb/renamed/issues/42"})
        if request.url.path.endswith("/comments"):
            return httpx.Response(200, json=[])
        assert request.url.path == "/api/v3/repos/mindsdb/renamed/issues/42"
        return httpx.Response(200, json={"title": "Renamed"})

    integration = service(handler, GHE_FIELDS, resolver=public_resolver)

    assert integration.read(project(tmp_path), GHE_ISSUE).title == "Renamed"


def test_github_enterprise_request_fails_closed_when_the_host_has_no_addresses(tmp_path: Path) -> None:
    integration = service(
        lambda _request: pytest.fail("connected to a host that resolved to nothing"),
        GHE_FIELDS,
        resolver=lambda *_args, **_kwargs: [],
    )

    with pytest.raises(WorkspaceError, match="publicly routable"):
        integration.read(project(tmp_path), GHE_ISSUE)


def test_github_enterprise_ipv6_literal_host_keeps_its_brackets_and_port(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url).startswith("https://[2606:4700::6810:1]:8443/api/v3/")
        assert request.headers["Host"] == "[2606:4700::6810:1]:8443"
        assert request.extensions["sni_hostname"] == "2606:4700::6810:1"
        return httpx.Response(200, json=[] if request.url.path.endswith("/comments") else {"title": "Literal"})

    integration = service(
        handler,
        {("github", "github-work"): {"access_token": "secret", "base_url": "https://[2606:4700::6810:1]:8443"}},
        resolver=lambda *_args, **_kwargs: pytest.fail("an address literal must not be resolved"),
    )
    context = integration.read(project(tmp_path), SourceContextRequest(
        provider="github", kind="issue", url="https://[2606:4700::6810:1]:8443/mindsdb/cowork/issues/42",
    ))

    assert context.title == "Literal"


def test_github_com_requests_are_sent_without_address_pinning(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "api.github.com"
        assert "sni_hostname" not in request.extensions
        return httpx.Response(200, json=[] if request.url.path.endswith("/comments") else {"title": "Public"})

    integration = service(
        handler,
        {("github", "github-work"): {"access_token": "secret"}},
        resolver=lambda *_args, **_kwargs: pytest.fail("github.com must not be resolved by the service"),
    )
    context = integration.read(project(tmp_path), SourceContextRequest(
        provider="github", kind="issue", url="https://github.com/mindsdb/cowork/issues/42",
    ))

    assert context.title == "Public"


def test_github_requests_do_not_follow_redirects_to_another_host(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host != "api.github.com":
            pytest.fail(f"followed a redirect to {request.url.host}")
        return httpx.Response(302, headers={"Location": "https://attacker.example/repos/mindsdb/cowork/issues/42"})

    integration = service(handler, {("github", "github-work"): {"access_token": "secret"}})

    with pytest.raises(WorkspaceError, match="redirected to another host"):
        integration.read(project(tmp_path), SourceContextRequest(
            provider="github", kind="issue", url="https://github.com/mindsdb/cowork/issues/42",
        ))


def test_github_requests_still_follow_same_origin_redirects(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer secret"
        if request.url.path == "/repos/mindsdb/cowork/issues/42":
            return httpx.Response(301, headers={"Location": "https://api.github.com/repos/mindsdb/renamed/issues/42"})
        if request.url.path.endswith("/comments"):
            return httpx.Response(200, json=[])
        assert request.url.path == "/repos/mindsdb/renamed/issues/42"
        return httpx.Response(200, json={"title": "Renamed", "html_url": "https://github.com/mindsdb/renamed/issues/42"})

    integration = service(handler, {("github", "github-work"): {"access_token": "secret"}})
    context = integration.read(project(tmp_path), SourceContextRequest(
        provider="github", kind="issue", url="https://github.com/mindsdb/cowork/issues/42",
    ))

    assert context.title == "Renamed"


@pytest.mark.parametrize("standalone", [False, True])
def test_connected_github_issue_becomes_normalized_source_context(tmp_path: Path, standalone: bool) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer secret"
        if request.url.path.endswith("/comments"):
            return httpx.Response(200, json=[{
                "id": 7,
                "body": "Design: [mockup](https://github.com/user-attachments/assets/mockup.png)",
                "html_url": "https://github.com/mindsdb/cowork/issues/42#issuecomment-7",
                "created_at": "2026-08-24T09:00:00Z",
                "user": {"login": "reviewer"},
            }])
        assert request.url.path == "/repos/mindsdb/cowork/issues/42"
        return httpx.Response(200, json={
            "title": "Make Code projects first class",
            "body": "Project context should persist.",
            "html_url": "https://github.com/mindsdb/cowork/issues/42",
            "state": "open",
            "user": {"login": "ian"},
        })

    integration = service(handler, {("github", "github-work"): {"access_token": "secret"}})
    context = integration.read(
        None if standalone else project(tmp_path),
        SourceContextRequest(
            provider="github",
            kind="issue",
            url="https://github.com/mindsdb/cowork/issues/42",
        ),
    )

    assert context.external_id == "mindsdb/cowork#42"
    assert context.title == "Make Code projects first class"
    assert context.connection_name == "github-work"
    assert context.state == "open"
    assert context.author == "ian"
    assert context.comments[0].author == "reviewer"
    assert context.attachments[0].url.endswith("mockup.png")


@pytest.mark.parametrize("standalone", [False, True])
def test_github_work_search_returns_normalized_issue_and_pull_request_results(tmp_path: Path, standalone: bool) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/search/issues"
        assert request.url.params["q"] in {"is:issue delivery is:open", "is:pull-request delivery is:open"}
        assert request.url.params["sort"] == "updated"
        return httpx.Response(200, json={
            "incomplete_results": False,
            "items": [
                {
                    "number": 42,
                    "title": "Ship delivery groups",
                    "html_url": "https://github.com/mindsdb/cowork/issues/42",
                    "repository_url": "https://api.github.com/repos/mindsdb/cowork",
                    "state": "open",
                    "updated_at": "2026-08-25T08:00:00Z",
                    "assignees": [{"login": "ian"}],
                },
                {
                    "number": 99,
                    "title": "Review lifecycle",
                    "html_url": "https://github.com/mindsdb/cowork/pull/99",
                    "repository_url": "https://api.github.com/repos/mindsdb/cowork",
                    "state": "open",
                    "updated_at": "2026-08-25T08:01:00Z",
                    "pull_request": {"url": "https://api.github.com/repos/mindsdb/cowork/pulls/99"},
                    "assignees": [],
                },
            ],
        })

    integration = service(handler, {("github", "github-work"): {"access_token": "secret"}})
    current = project(tmp_path)
    current.connections = []
    page = integration.search(None if standalone else current, WorkItemSearchRequest(
        provider="github",
        query="delivery",
        connection_name="github-work",
    ))

    assert [(item.external_id, item.kind) for item in page.items] == [
        ("mindsdb/cowork#99", "pull_request"),
        ("mindsdb/cowork#42", "issue"),
    ]
    assert page.items[1].assignee == "ian"
    assert current.connections == []


@pytest.mark.parametrize("standalone", [False, True])
def test_linear_work_search_uses_assigned_issues_for_an_empty_query(tmp_path: Path, standalone: bool) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert "viewer { assignedIssues" in body["query"]
        assert body["variables"] == {
            "first": 20,
            "filter": {"state": {"type": {"nin": ["completed", "canceled"]}}},
        }
        return httpx.Response(200, json={"data": {"viewer": {"assignedIssues": {"nodes": [{
            "id": "linear-id",
            "identifier": "ENG-19",
            "title": "Multi-repo delivery",
            "url": "https://linear.app/work/issue/ENG-19",
            "updatedAt": "2026-08-25T08:00:00Z",
            "state": {"name": "In Progress"},
            "team": {"key": "ENG", "name": "Engineering"},
            "assignee": {"name": "Ian"},
        }]}}}})

    integration = service(handler, {("linear", "linear-work"): {"api_key": "linear-secret"}})
    page = integration.search(None if standalone else project(tmp_path), WorkItemSearchRequest(provider="linear"))

    assert len(page.items) == 1
    assert page.items[0].external_id == "ENG-19"
    assert page.items[0].scope == "Engineering"
    assert page.items[0].state == "In Progress"


def test_linear_work_search_uses_the_full_text_search_resolver(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert "searchIssues(first: $first, term: $term)" in body["query"]
        assert "identifier:" not in body["query"]
        assert body["variables"] == {"first": 20, "term": "ENG-19 checkout"}
        return httpx.Response(200, json={"data": {"searchIssues": {"nodes": [{
            "id": "linear-id", "identifier": "ENG-19", "title": "Repair checkout",
            "url": "https://linear.app/work/issue/ENG-19", "updatedAt": "2026-08-25T08:00:00Z",
        }]}}})

    integration = service(handler, {("linear", "linear-work"): {"api_key": "linear-secret"}})
    page = integration.search(
        project(tmp_path),
        WorkItemSearchRequest(provider="linear", query="ENG-19 checkout"),
    )

    assert [item.external_id for item in page.items] == ["ENG-19"]


@pytest.mark.parametrize("standalone", [False, True])
def test_linear_and_slack_reads_use_their_connected_credentials(tmp_path: Path, standalone: bool) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.host == "api.linear.app":
            assert request.headers["Authorization"] == "linear-secret"
            payload = json.loads(request.content)
            assert payload["variables"] == {"id": "ENG-19"}
            assert "updatedAt" not in payload["query"] and "relations(" not in payload["query"]
            return httpx.Response(200, json={"data": {"issue": {
                "id": "linear-id", "identifier": "ENG-19", "title": "Multi-repo delivery",
                "description": "Ship both repositories.",
                "url": "https://linear.app/work/issue/ENG-19/multi-repo-delivery",
            }}})
        assert request.url.path == "/api/conversations.replies"
        assert request.url.params["channel"] == "C123"
        assert request.url.params["ts"] == "1234567890.123456"
        return httpx.Response(200, json={"ok": True, "messages": [{"text": "First"}, {"text": "Second"}]})

    integration = service(handler, {
        ("linear", "linear-work"): {"api_key": "linear-secret"},
        ("slack", "slack-work"): {"bot_token": "slack-secret"},
    })
    current = None if standalone else project(tmp_path)
    linear = integration.read(current, SourceContextRequest(
        provider="linear",
        kind="issue",
        url="https://linear.app/work/issue/ENG-19/multi-repo-delivery",
    ))
    slack = integration.read(current, SourceContextRequest(
        provider="slack", kind="conversation", url="https://workspace.slack.com/archives/C123/p1234567890123456",
    ))

    assert linear.external_id == "ENG-19"
    assert "linear_context" not in linear.model_dump()
    assert slack.body == "First\n\nSecond"
    assert len(requests) == 2


def test_external_publish_requires_confirmation_and_posts_only_after_it(tmp_path: Path) -> None:
    posted: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        posted.append(json.loads(request.content))
        return httpx.Response(201, json={"html_url": "https://github.com/mindsdb/cowork/issues/42#issuecomment-1"})

    integration = service(handler, {("github", "github-work"): {"access_token": "secret"}})
    body = PublishRequest(
        provider="github",
        action="result",
        target_url="https://github.com/mindsdb/cowork/issues/42",
        text="Implemented and verified.",
    )
    with pytest.raises(WorkspaceError, match="Confirm"):
        integration.publish(project(tmp_path), body)
    assert posted == []

    delivery = integration.publish(project(tmp_path), body.model_copy(update={"confirmed": True}))
    assert posted == [{"body": "Implemented and verified."}]
    assert delivery.status == "published"


def test_github_issue_completion_requires_confirmation_and_closes_only_issues(tmp_path: Path) -> None:
    patches: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        patches.append(json.loads(request.content))
        return httpx.Response(200, json={"state": "closed"})

    integration = service(handler, {("github", "github-work"): {"access_token": "secret"}})
    request = SourceActionRequest(
        provider="github",
        action="complete",
        target_url="https://github.com/mindsdb/cowork/issues/42",
    )
    with pytest.raises(WorkspaceError, match="Confirm"):
        integration.complete_source(project(tmp_path), request)
    delivery = integration.complete_source(project(tmp_path), request.model_copy(update={"confirmed": True}))

    assert patches == [{"state": "closed"}]
    assert delivery.action == "complete_source"


def test_linear_issue_completion_uses_the_teams_completed_state(tmp_path: Path) -> None:
    requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        if "query CodeIssue" in body["query"]:
            assert body["variables"] == {"id": "ENG-19"}
            return httpx.Response(200, json={"data": {"issue": {
                "id": "issue-id", "identifier": "ENG-19", "title": "Delivery",
                "url": "https://linear.app/work/issue/ENG-19",
            }}})
        if "query CodeCompletion" in body["query"]:
            return httpx.Response(200, json={"data": {"issue": {
                "id": "issue-id", "team": {"states": {"nodes": [
                    {"id": "started", "name": "In Progress", "type": "started"},
                    {"id": "done", "name": "Done", "type": "completed"},
                ]}},
            }}})
        return httpx.Response(200, json={"data": {"issueUpdate": {"success": True}}})

    integration = service(handler, {("linear", "linear-work"): {"api_key": "linear-secret"}})
    delivery = integration.complete_source(project(tmp_path), SourceActionRequest(
        provider="linear",
        action="complete",
        target_url="https://linear.app/work/issue/ENG-19/multi-repo-delivery",
        confirmed=True,
    ))

    assert requests[-1]["variables"] == {"id": "issue-id", "stateId": "done"}
    assert delivery.status == "published"


def test_linear_publish_resolves_the_issue_identifier_before_creating_a_comment(tmp_path: Path) -> None:
    requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        if "query CodeIssue" in body["query"]:
            assert body["variables"] == {"id": "ENG-19"}
            return httpx.Response(200, json={"data": {"issue": {
                "id": "2d70a5b3-issue-uuid",
                "identifier": "ENG-19",
                "title": "Multi-repo delivery",
                "description": "Ship both repositories.",
                "url": "https://linear.app/work/issue/ENG-19",
            }}})
        assert body["variables"]["input"]["issueId"] == "2d70a5b3-issue-uuid"
        return httpx.Response(200, json={"data": {"commentCreate": {
            "success": True,
            "comment": {"url": "https://linear.app/work/issue/ENG-19#comment-1"},
        }}})

    integration = service(handler, {("linear", "linear-work"): {"api_key": "linear-secret"}})
    delivery = integration.publish(project(tmp_path), PublishRequest(
        provider="linear",
        action="result",
        target_url="https://linear.app/work/issue/ENG-19/multi-repo-delivery",
        text="Implemented and verified.",
        confirmed=True,
    ))

    assert len(requests) == 2
    assert delivery.external_url == "https://linear.app/work/issue/ENG-19#comment-1"


def test_github_draft_pull_request_uses_project_connection_and_remote_identity(tmp_path: Path) -> None:
    posted: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/repos/mindsdb/cowork/pulls"
        assert request.headers["Authorization"] == "Bearer secret"
        if request.method == "GET":
            assert request.url.params["head"] == "mindsdb:cowork/product/task"
            return httpx.Response(200, json=[])
        posted.append(json.loads(request.content))
        return httpx.Response(201, json={"html_url": "https://github.com/mindsdb/cowork/pull/99"})

    integration = service(handler, {("github", "github-work"): {"access_token": "secret"}})
    link = integration.create_draft_pull_request(
        project(tmp_path),
        repository_url="git@github.com:mindsdb/cowork.git",
        title="Project delivery",
        body="Verified locally.",
        head="cowork/product/task",
        base_branch="staging",
        connection_name="github-work",
    )

    assert link == "https://github.com/mindsdb/cowork/pull/99"
    assert posted == [{
        "title": "Project delivery",
        "body": "Verified locally.",
        "head": "cowork/product/task",
        "base": "staging",
        "draft": True,
    }]


def test_github_draft_pull_request_retry_reuses_the_task_branch(tmp_path: Path) -> None:
    posted: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json=[{
                "html_url": "https://github.com/mindsdb/cowork/pull/99",
                "head": {"ref": "cowork/product/task"},
            }])
        posted.append(json.loads(request.content))
        return httpx.Response(500)

    integration = service(handler, {("github", "github-work"): {"access_token": "secret"}})
    link = integration.create_draft_pull_request(
        project(tmp_path),
        repository_url="https://github.com/mindsdb/cowork.git",
        title="Project delivery",
        body="Verified locally.",
        head="cowork/product/task",
        base_branch="staging",
        connection_name="github-work",
    )

    assert link == "https://github.com/mindsdb/cowork/pull/99"
    assert posted == []


@pytest.mark.parametrize("check_status,conclusion,aggregate", [
    ("completed", "success", "passing"), ("Completed", "Success", "pending"), ("completed", "SUCCESS", "failing"),
])
def test_github_pull_request_status_condenses_review_and_ci_state(
    tmp_path: Path, check_status: str, conclusion: str, aggregate: str,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/pulls/99"):
            return httpx.Response(200, json={
                "state": "open", "draft": False, "merged": False, "head": {"sha": "head-sha"},
                "title": "Project delivery", "html_url": "https://github.com/mindsdb/cowork/pull/99",
                "updated_at": "2026-08-24T10:00:00Z",
            })
        if request.url.path.endswith("/pulls/99/reviews"):
            return httpx.Response(200, json=[{
                "id": 1, "state": "APPROVED", "body": "Looks good.",
                "html_url": "https://github.com/mindsdb/cowork/pull/99#pullrequestreview-1",
                "user": {"login": "reviewer"},
            }])
        if request.url.path.endswith("/pulls/99/comments"):
            return httpx.Response(200, json=[{
                "id": 2, "body": "Please keep this typed.", "path": "src/app.ts",
                "html_url": "https://github.com/mindsdb/cowork/pull/99#discussion_r2",
                "user": {"login": "maintainer"},
            }])
        if request.url.path.endswith("/commits/head-sha/check-runs"):
            return httpx.Response(200, json={
                "check_runs": [{
                    "name": "test", "status": check_status, "conclusion": conclusion,
                    "details_url": "https://github.com/mindsdb/cowork/actions/runs/1",
                }],
            })
        if request.url.path.endswith("/commits/head-sha/status"):
            return httpx.Response(200, json={"state": "success"})
        return httpx.Response(404)

    integration = service(handler, {("github", "github-work"): {"access_token": "secret"}})
    status = integration.pull_request_status(
        project(tmp_path),
        "https://github.com/mindsdb/cowork/pull/99",
        "github-work",
    )

    assert status.state == "open"
    assert status.review_state == "approved"
    assert status.ci_state == aggregate
    assert status.title == "Project delivery"
    assert status.updated_at == "2026-08-24T10:00:00Z"
    assert [(item.name, item.state) for item in status.checks] == [("test", "passing")]
    assert [(item.author, item.path) for item in status.feedback] == [
        ("reviewer", ""),
        ("maintainer", "src/app.ts"),
    ]


def test_github_status_exposes_actionable_review_threads_and_check_annotations(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.github.com" and request.url.path == "/graphql":
            return httpx.Response(200, json={"data": {"repository": {"pullRequest": {
                "reviewThreads": {"nodes": [{
                    "id": "PRRT_thread",
                    "isResolved": False,
                    "isOutdated": False,
                    "path": "src/app.ts",
                    "line": 42,
                    "comments": {"nodes": [{
                        "databaseId": 2,
                        "author": {"login": "maintainer"},
                        "body": "Please keep this typed.",
                        "url": "https://github.com/mindsdb/cowork/pull/99#discussion_r2",
                        "createdAt": "2026-08-25T08:00:00Z",
                    }]},
                }]},
            }}}})
        if request.url.path.endswith("/pulls/99"):
            return httpx.Response(200, json={
                "state": "open", "draft": False, "head": {"sha": "head-sha"},
                "title": "Project delivery", "html_url": "https://github.com/mindsdb/cowork/pull/99",
            })
        if request.url.path.endswith("/pulls/99/reviews"):
            return httpx.Response(200, json=[])
        if request.url.path.endswith("/pulls/99/comments"):
            return httpx.Response(200, json=[])
        if request.url.path.endswith("/commits/head-sha/check-runs"):
            return httpx.Response(200, json={"check_runs": [{
                "id": 17,
                "name": "typecheck",
                "status": "completed",
                "conclusion": "failure",
                "details_url": "https://github.com/mindsdb/cowork/actions/runs/17",
                "output": {
                    "title": "TypeScript failed",
                    "summary": "One type error",
                    "annotations_count": 1,
                },
            }]})
        if request.url.path.endswith("/check-runs/17/annotations"):
            return httpx.Response(200, json=[{
                "path": "src/app.ts",
                "start_line": 42,
                "end_line": 42,
                "annotation_level": "failure",
                "title": "Type mismatch",
                "message": "Type string is not assignable to number.",
            }])
        if request.url.path.endswith("/commits/head-sha/status"):
            return httpx.Response(200, json={"state": "failure", "statuses": []})
        return httpx.Response(404)

    integration = service(handler, {("github", "github-work"): {"access_token": "secret"}})
    status = integration.pull_request_status(project(tmp_path), "https://github.com/mindsdb/cowork/pull/99")

    assert status.ci_state == "failing"
    assert status.checks[0].detail == "TypeScript failed\n\nOne type error"
    assert status.checks[0].annotations[0].path == "src/app.ts"
    assert status.checks[0].annotations[0].start_line == 42
    assert status.feedback[0].thread_id == "PRRT_thread"
    assert status.feedback[0].resolved is False
    assert status.feedback[0].line == 42


def test_review_thread_resolution_is_explicit_and_refreshes_the_pull_request(tmp_path: Path) -> None:
    mutations: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/graphql":
            body = json.loads(request.content)
            if "mutation CodeResolve" in body["query"]:
                mutations.append(body)
                return httpx.Response(200, json={"data": {"resolveReviewThread": {
                    "thread": {"id": "PRRT_thread", "isResolved": True},
                }}})
            return httpx.Response(200, json={"data": {"repository": {"pullRequest": {
                "reviewThreads": {"nodes": []},
            }}}})
        if request.url.path.endswith("/pulls/99"):
            return httpx.Response(200, json={
                "state": "open", "draft": False, "head": {"sha": ""},
                "title": "Project delivery", "html_url": "https://github.com/mindsdb/cowork/pull/99",
            })
        if request.url.path.endswith("/pulls/99/reviews") or request.url.path.endswith("/pulls/99/comments"):
            return httpx.Response(200, json=[])
        return httpx.Response(404)

    integration = service(handler, {("github", "github-work"): {"access_token": "secret"}})
    request = PullRequestActionRequest(
        action="resolve_thread",
        target_url="https://github.com/mindsdb/cowork/pull/99",
        thread_id="PRRT_thread",
        confirmed=True,
    )
    status = integration.pull_request_action(project(tmp_path), request)

    assert status.state == "open"
    assert mutations[0]["variables"] == {"thread": "PRRT_thread"}


def test_github_pull_request_actions_require_confirmation_and_refresh_status(tmp_path: Path) -> None:
    requests: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append((request.method, request.url.path))
        if request.url.path.endswith("/pulls/99/merge"):
            return httpx.Response(200, json={"merged": True})
        if request.url.path.endswith("/pulls/99"):
            return httpx.Response(200, json={
                "state": "closed", "merged": True, "draft": False,
                "title": "Project delivery", "html_url": "https://github.com/mindsdb/cowork/pull/99",
                "head": {"sha": ""},
            })
        if request.url.path.endswith("/pulls/99/reviews") or request.url.path.endswith("/pulls/99/comments"):
            return httpx.Response(200, json=[])
        return httpx.Response(404)

    integration = service(handler, {("github", "github-work"): {"access_token": "secret"}})
    request = PullRequestActionRequest(
        action="merge",
        target_url="https://github.com/mindsdb/cowork/pull/99",
        connection_name="github-work",
    )
    with pytest.raises(WorkspaceError, match="Confirm"):
        integration.pull_request_action(project(tmp_path), request)

    status = integration.pull_request_action(
        project(tmp_path),
        request.model_copy(update={"confirmed": True}),
    )

    assert status.state == "merged"
    assert requests[0] == ("PUT", "/repos/mindsdb/cowork/pulls/99/merge")


def test_github_delivery_rejects_a_remote_from_another_host(tmp_path: Path) -> None:
    integration = service(lambda _: httpx.Response(500), {
        ("github", "github-work"): {"access_token": "secret"},
    })

    with pytest.raises(WorkspaceError, match="does not match"):
        integration.create_draft_pull_request(
            project(tmp_path),
            repository_url="git@gitlab.com:mindsdb/cowork.git",
            title="Project delivery",
            body="Verified locally.",
            head="cowork/product/task",
            base_branch="staging",
            connection_name="github-work",
        )


def test_github_push_credentials_keep_the_token_out_of_the_remote_url(tmp_path: Path) -> None:
    integration = service(lambda _: httpx.Response(500), {
        ("github", "github-work"): {"access_token": "secret"},
    })

    credentials = integration.git_push_credentials(
        project(tmp_path),
        "git@github.com:mindsdb/cowork.git",
        "github-work",
    )

    assert credentials.remote_url == "https://github.com/mindsdb/cowork.git"
    assert "secret" not in credentials.remote_url
    assert credentials.environment["GIT_CONFIG_KEY_0"].endswith(".extraHeader")
    assert credentials.environment["GIT_CONFIG_VALUE_0"].startswith("Authorization: Basic ")


def test_github_clone_credentials_come_from_the_picked_account_without_a_project() -> None:
    integration = service(lambda _: httpx.Response(500), {
        ("github", "github-work"): {"access_token": "work-secret"},
        ("github", "github-personal"): {"access_token": "personal-secret"},
    })

    credentials = integration.git_clone_credentials(
        repository_url="git@github.com:mindsdb/cowork.git", connection_name="github-personal",
    )

    assert credentials.remote_url == "https://github.com/mindsdb/cowork.git"
    assert "secret" not in credentials.remote_url
    assert credentials.environment == {
        "GIT_CONFIG_COUNT": "3",
        "GIT_CONFIG_KEY_0": "http.https://github.com/mindsdb/cowork.git.extraHeader",
        "GIT_CONFIG_VALUE_0": "Authorization: Basic " + base64.b64encode(b"x-access-token:personal-secret").decode(),
        "GIT_CONFIG_KEY_1": "credential.helper",
        "GIT_CONFIG_VALUE_1": "",
        "GIT_CONFIG_KEY_2": "http.followRedirects",
        "GIT_CONFIG_VALUE_2": "false",
    }


@pytest.mark.parametrize("scope_variable", ["GIT_CONFIG_GLOBAL", "GIT_CONFIG_SYSTEM"])
def test_github_git_credentials_ask_no_credential_helper_from_the_users_git_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scope_variable: str,
) -> None:
    """A clone and a fetch keep the user's Git config, so the connection's environment itself keeps a helper the
    user's config names from hearing a refused request."""
    integration = service(lambda _: httpx.Response(500), {("github", "github-work"): {"access_token": "secret"}})
    environment = integration.git_clone_credentials(
        repository_url="https://github.com/mindsdb/cowork.git", connection_name="github-work",
    ).environment
    planted = plant_credential_helper(folder=tmp_path, monkeypatch=monkeypatch, variable=scope_variable)
    git = GitRunner()
    with git_https_remote(folder=tmp_path / "remote") as github:
        url = f"{github.origin}/mindsdb/cowork.git"
        assert git.run(tmp_path, "ls-remote", url, environment=environment, check=False).returncode != 0
        assert github.seen and not planted.asked.exists()
        # Without the connection's environment the planted helper hears the refusal.
        git.run(tmp_path, "ls-remote", url, check=False)
    assert "get" in planted.asked.read_text(encoding="utf-8").split()


@pytest.mark.parametrize("accounts", [
    {("github", "github-work"): {"access_token": "secret"}},
    {("github", "github-work"): {"access_token": "secret"}, ("github", "github-personal"): {"access_token": "other"}},
])
def test_github_clone_credentials_refuse_an_account_name_that_is_not_connected(accounts: dict) -> None:
    """The picked name must match exactly, even when one account is the only one connected."""
    integration = service(lambda _: httpx.Response(500), accounts)

    with pytest.raises(WorkspaceError, match="Choose which GitHub connection"):
        integration.git_clone_credentials(
            repository_url="https://github.com/mindsdb/cowork.git", connection_name="github-gone",
        )


def test_github_clone_credentials_refuse_an_account_that_needs_reconnecting() -> None:
    integration = service(lambda _: httpx.Response(500), {
        ("github", "github-work"): {"status": "needs_reconnect", "access_token": "old"},
    })

    with pytest.raises(WorkspaceError, match="Reconnect GitHub"):
        integration.git_clone_credentials(
            repository_url="https://github.com/mindsdb/cowork.git", connection_name="github-work",
        )


def test_missing_expired_and_ambiguous_connections_have_actionable_errors(tmp_path: Path) -> None:
    current = project(tmp_path)
    current.connections.append(ProjectConnection(provider="github", name="github-second", label="Second"))
    integration = service(lambda _: httpx.Response(500), {
        ("github", "github-work"): {"status": "needs_reconnect", "access_token": "old"},
    })

    statuses = integration.statuses(current)
    assert [(item.connection_name, item.status) for item in statuses] == [
        ("github-work", "reconnect"),
        ("linear-work", "missing"),
        ("slack-work", "missing"),
        ("github-second", "missing"),
    ]
    with pytest.raises(WorkspaceError, match="Choose which GitHub connection"):
        integration.read(current, SourceContextRequest(
            provider="github", kind="issue", url="https://github.com/mindsdb/cowork/issues/42",
        ))


LINEAR_IMAGE = "https://uploads.linear.app/workspace/image"


def linear_image_reader(handler, tmp_path: Path):
    integration = service(handler, {("linear", "linear-work"): {"api_key": "linear-secret"}})
    return integration.pin_project_linear_image(project=project(tmp_path), connection_name="linear-work")


def test_a_linear_image_is_read_with_the_projects_own_credential(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert (str(request.url), request.headers["authorization"]) == (LINEAR_IMAGE, "linear-secret")
        return httpx.Response(200, content=b"image")

    assert linear_image_reader(handler, tmp_path)(url=LINEAR_IMAGE, max_bytes=5) == b"image"


@pytest.mark.parametrize("url", [
    "http://uploads.linear.app/image",
    "https://uploads.linear.app.example/image",
    "https://uploads.linear.app@evil.example/image",
    "https://uploads.linear.app:8443/image",
    "https://linear.app/image",
])
def test_the_linear_credential_never_goes_to_another_host(tmp_path: Path, url: str) -> None:
    read = linear_image_reader(lambda _request: pytest.fail("the token was sent to the network"), tmp_path)
    with pytest.raises(WorkspaceError):
        read(url=url, max_bytes=9)


@pytest.mark.parametrize("response", [
    httpx.Response(302, headers={"location": "https://evil.example/image"}),
    httpx.Response(200, content=b"0123456789"),
])
def test_a_redirected_or_oversized_linear_image_is_refused(tmp_path: Path, response: httpx.Response) -> None:
    asked = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.host)
        return response

    with pytest.raises(WorkspaceError):
        linear_image_reader(handler, tmp_path)(url=LINEAR_IMAGE, max_bytes=9)
    assert asked == ["uploads.linear.app"]
