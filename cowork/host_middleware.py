"""Host header check for a local server running without bearer-token auth.

A DNS-rebound page reaches the server under the attacker's own hostname, and
the browser sends that name as Host. With no token in front of the API, the
Host is the only part of such a request that gives it away, so only names a
page cannot be served from are accepted: localhost, IP literals, and the
names an operator configures (COWORK_ALLOWED_HOSTS, COWORK_PUBLIC_BASE_URL).
"""

from __future__ import annotations

import ipaddress
from collections.abc import Collection, Iterable

from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send
from starlette.websockets import WebSocketClose

from cowork.common import trusted_hosts


def _is_ip_literal(hostname: str) -> bool:
    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        return False
    return True


class RebindingHostMiddleware:
    """Refuse requests whose Host a rebinding page could have sent.

    Registered in create_app() only in local tenancy with no bearer token
    (COWORK_REQUIRE_AUTH off and no desktop hand-off); with a token, or behind
    the org ingress, that auth is the boundary.
    """

    def __init__(
        self,
        app: ASGIApp,
        allowed_hosts: Iterable[str] = (),
        exempt_paths: Collection[str] = (),
    ) -> None:
        self.app = app
        # A bare IPv6 address (the public URL's host comes unbracketed) would
        # parse to its first segment; IP literals pass on their own anyway.
        self._allowed_hosts = frozenset(
            trusted_hosts.hostname(host) for host in allowed_hosts if not _is_ip_literal(host)
        ) - {""}
        # Routes that check their own caller, the same set the bearer layer exempts.
        # create_app keeps filling it while mounting routes, before any request.
        self._exempt_paths = exempt_paths

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] not in ("http", "websocket")
            or scope["path"] in self._exempt_paths
            or self._trusted(Headers(scope=scope).get("host", ""))
        ):
            await self.app(scope, receive, send)
            return

        if scope["type"] == "websocket":
            await WebSocketClose(code=1008)(scope, receive, send)
            return
        # Named for the final request log (request_logging.py), so an operator
        # whose domain broke on upgrade sees why, not a generic "forbidden".
        scope.setdefault("state", {})["_request_log_reason"] = "untrusted_host"
        await JSONResponse({"detail": "untrusted host"}, status_code=403)(scope, receive, send)

    def _trusted(self, host: str) -> bool:
        # Browsers always send Host, so a request without one is not a page's.
        if not host:
            return True
        name = trusted_hosts.hostname(host)
        return (
            name in trusted_hosts.TRUSTED_HOSTS
            or name in self._allowed_hosts
            or _is_ip_literal(name)
        )
