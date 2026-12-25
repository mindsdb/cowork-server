"""Linear and GitHub as a Start reads them, answered at the HTTP edge for a test's Project.

This module runs unchanged at the base commit of the both-ways table (both_ways_source_titles.py), so it imports
nothing the Start's title reads add.
"""

import json
from uuid import UUID

import httpx
from sqlmodel import Session

from cowork.coding.integrations import DeveloperIntegrationService
from cowork.coding.project_models import ProjectConnection, RepositoryResource
from cowork.db import session as db_session
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.factory.models import FactoryProjectLinearTeam
from cowork.services.connectors.connections import ConnectionsService
from cowork.services.project_repositories import ProjectRepositoryService
from cowork.services.projects import ProjectService

WORKSPACE = "https://linear.app/acme/issue"
REPOSITORY = "acme/alpha"
PR_NUMBER = 4


def ticket(ref: str, title: str, *, workspace: str = WORKSPACE, trashed: bool | None = None) -> dict:
    return {"identifier": ref, "url": f"{workspace}/{ref}/slug", "title": title, "trashed": trashed,
            "team": {"key": ref.split("-")[0]}}


class Providers:
    """What the two services hold, and each request they got. A test changes the fields before its click."""

    def __init__(self) -> None:
        self.tickets = {ref: ticket(ref, title) for ref, title in {
            "ENG-1234": "Export drops empty rows", "ENG-1235": "Retry the sync job", "ENG-9": "An older export fix",
            "ENG-1": "The first ticket",
        }.items()}
        self.teams = {"ENG", "OPS"}
        self.github = {
            ("issues", 7): "The importer fails on UTF-16", ("pulls", PR_NUMBER): "Fix the login redirect",
        }
        #: An HTTP status either service answers instead, or an httpx error it raises.
        self.linear_fails: int | Exception | None = None
        self.github_fails: int | Exception | None = None
        self.requests: list[str] = []
        #: Called with each request before its answer, for a change that lands during a read.
        self.during = lambda request: None

    def _failed(self, failure: int | Exception | None) -> httpx.Response | None:
        if isinstance(failure, Exception):
            raise failure
        return httpx.Response(failure, json={"message": "no"}) if failure is not None else None

    def answer(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.linear.app":
            self.requests.append("linear")
            self.during(request)
            return self._failed(self.linear_fails) or self._linear(json.loads(request.content)["variables"])
        self.requests.append(request.url.path)
        self.during(request)
        assert request.headers["Authorization"] == "Bearer github-token"
        return self._failed(self.github_fails) or self._github(request.url.path)

    def _linear(self, variables: dict) -> httpx.Response:
        wanted = variables["filter"]
        team, numbers = wanted["team"]["key"]["eq"], wanted["number"]["in"]
        issues = [issue for ref, issue in self.tickets.items()
                  if ref.split("-")[0] == team and int(ref.split("-")[1]) in numbers]
        data: dict = {"issues": {"nodes": issues[:variables["first"]]}}
        if "keys" in variables:
            data["teams"] = {"nodes": [{"key": key} for key in variables["keys"] if key in self.teams]}
        return httpx.Response(200, json={"data": data})

    def _github(self, path: str) -> httpx.Response:
        prefix = f"/repos/{REPOSITORY}/"
        if path == "/user":
            return httpx.Response(200, json={"login": "opener"})
        if path == "/graphql":
            return httpx.Response(200, json={"data": {"repository": {"pullRequest": {"reviewThreads": {
                "nodes": [], "pageInfo": {"hasNextPage": False, "endCursor": None}}}}}})
        parts = path.removeprefix(prefix).split("/")
        if parts[0] == "commits":
            return httpx.Response(200, json={"check_runs": []} if parts[-1] == "check-runs" else {
                "state": "success", "statuses": []})
        if parts[-1] == "reviews":
            return httpx.Response(200, json=[])
        title = self.github.get((parts[0], int(parts[1]))) if path.startswith(prefix) else None
        if title is None:
            return httpx.Response(404, json={"message": "Not Found"})
        kind = "pull" if parts[0] == "pulls" else "issues"
        return httpx.Response(200, json={
            "title": title, "number": int(parts[1]), "html_url": f"https://github.com/{REPOSITORY}/{kind}/{parts[1]}",
            "user": {"login": "opener"}, "state": "open", "draft": False, "base": {"ref": "main"},
            "head": {"sha": "abcd", "ref": "fix/login", "repo": {"full_name": REPOSITORY}},
        })


def connect_project(*, monkeypatch, db_uri: str, project_id: str, linear: bool = True, team: str | None = "ENG") -> Providers:
    """Give the Project one GitHub account with its repository and, with ``linear``, one Linear account and team."""
    providers = Providers()
    with Session(db_session.get_engine(db_uri)) as session:
        scoped = ScopedSession(session, LOCAL_SCOPE)
        project = ProjectService(scoped).get_project(UUID(project_id))
        connections = [ProjectConnection(provider="github", name="code")]
        if linear:
            connections.append(ProjectConnection(provider="linear", name="tracker"))
        project.code_connections = [item.model_dump(mode="json") for item in connections]
        ProjectRepositoryService(scoped).add_resource(project, RepositoryResource(
            id="alpha-repo", name=REPOSITORY, repository=REPOSITORY, provider="github",
            source_url=f"https://github.com/{REPOSITORY}.git", connector_name="code", default_branch="main",
        ))
        if linear and team is not None:
            session.add(FactoryProjectLinearTeam(project_id=UUID(project_id), connection_name="tracker", team_key=team))
        session.commit()
    build = DeveloperIntegrationService.__init__

    def init(service, scope, transport=None, **kwargs):
        build(service, scope, transport=httpx.MockTransport(providers.answer), **kwargs)

    monkeypatch.setattr(DeveloperIntegrationService, "__init__", init)
    monkeypatch.setattr(ConnectionsService, "runtime_fields", lambda service, provider, name: {
        "access_token": f"{provider}-token"} if name in ("code", "tracker") else None)
    return providers
