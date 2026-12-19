"""Fakes the branch prefix and work item branch tests share."""

import httpx

from cowork.coding.integrations import DeveloperIntegrationService
from cowork.schemas.connectors import ConnectionSummaryResponse


def connection(name: str, *, created_at: str | None, status: str | None = None, engine: str = "github"):
    return ConnectionSummaryResponse(engine=engine, name=name, created_at=created_at, status=status)


class GitHub:
    """GitHub's ``GET /user`` for each connection's token, counted."""

    def __init__(self) -> None:
        self.connections = [connection("work", created_at="2026-01-02T00:00:00+00:00")]
        self.calls: list[str] = []
        self.down = False
        #: Runs while GitHub's answer is on its way, as a save the person makes then.
        self.meanwhile = lambda: None

    def service(self, scope):
        service = DeveloperIntegrationService(scope, transport=httpx.MockTransport(self.respond))
        service.connections.list = lambda: self.connections
        service.connections.runtime_fields = lambda provider, name: {"access_token": f"{name}-token"}
        return service

    def respond(self, request: httpx.Request) -> httpx.Response:
        assert (request.method, request.url.host, request.url.path) == ("GET", "api.github.com", "/user")
        self.calls.append(request.headers["Authorization"])
        if self.down:
            raise httpx.ConnectError("no network")
        self.meanwhile()
        # The account has a public email, which a connection stores as its identity.
        return httpx.Response(200, json={"login": "jdoe", "email": "jdoe@example.com"})
