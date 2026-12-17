"""PublicAddressTransport sends only to a public address over https, every redirect hop included.

The client hands each request, each redirect hop among them, to its
transport, so these drive a real ``httpx.AsyncClient`` over the transport,
with a fake resolver and a recording inner transport in place of the
network. A refused request must never reach the inner transport.
"""
from __future__ import annotations

import socket
import time

import httpx
import pytest

from cowork.services.connectors import egress
from cowork.services.connectors.egress import (
    EgressHostNotPublic,
    EgressHostUnresolved,
    EgressRefused,
    EgressTimeout,
    PublicAddressTransport,
)

_PUBLIC = "93.184.216.34"
_OTHER_PUBLIC = "93.184.216.35"


def _resolver(table: dict[str, list[str]], asked: list[str] | None = None):
    """A getaddrinfo stand-in answering from ``table``, keyed by the name as asked."""

    def resolve(host, port, *args, **kwargs):
        if asked is not None:
            asked.append(host)
        if host not in table:
            raise socket.gaierror(socket.EAI_NONAME, "unknown name")
        return [
            (socket.AF_INET6 if ":" in address else socket.AF_INET, socket.SOCK_STREAM, 0, "", (address, port))
            for address in table[host]
        ]

    return resolve


@pytest.fixture
def network(monkeypatch):
    """Install a resolver and a recording inner transport; returns the requests that reached it."""
    seen: list[httpx.Request] = []

    def use(table: dict[str, list[str]], handler=None, asked: list[str] | None = None):
        async def record(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            if handler is not None:
                return handler(request)
            return httpx.Response(200, text="ok")

        monkeypatch.setattr(egress, "_RESOLVER", _resolver(table, asked))
        monkeypatch.setattr(egress, "_TRANSPORT", httpx.MockTransport(record))
        return seen

    return use


async def _get(url: str, *, timeout: float = 5.0, follow_redirects: bool = True) -> httpx.Response:
    async with httpx.AsyncClient(
        transport=PublicAddressTransport(), timeout=timeout, follow_redirects=follow_redirects
    ) as client:
        return await client.get(url)


async def test_a_public_host_is_dialed_at_its_vetted_address_with_its_name_kept(network):
    asked: list[str] = []
    seen = network({"api.example.test.": [_PUBLIC]}, asked=asked)

    response = await _get("https://api.example.test/v1/models?x=1")

    assert response.status_code == 200
    # The trailing dot keeps a search domain from turning the name into a cluster name.
    assert asked == ["api.example.test."]
    (sent,) = seen
    assert sent.url.host == _PUBLIC
    assert sent.url.path == "/v1/models"
    assert sent.url.query == b"x=1"
    assert sent.headers["host"] == "api.example.test"
    assert sent.extensions["sni_hostname"] == "api.example.test"
    # The client puts its own request on the response, so callers still see the hostname.
    assert response.request.url.host == "api.example.test"


@pytest.mark.parametrize(
    "url",
    [
        "http://api.example.test/v1/models",
        "http://169.254.169.254/latest/meta-data/",
    ],
)
async def test_a_url_that_is_not_https_is_refused_before_resolving(network, url):
    asked: list[str] = []
    seen = network({"api.example.test.": [_PUBLIC]}, asked=asked)

    with pytest.raises(EgressRefused):
        await _get(url)

    assert asked == []
    assert seen == []


@pytest.mark.parametrize(
    "addresses",
    [
        ["169.254.169.254"],
        ["10.0.0.5"],
        ["127.0.0.1"],
        ["::1"],
        ["fd00::1"],
        ["::ffff:169.254.169.254"],
        # Every address must be public, not just the first one dialed.
        [_PUBLIC, "172.20.0.10"],
    ],
)
async def test_a_name_that_resolves_to_any_private_address_is_refused(network, addresses):
    seen = network({"metadata.example.test.": addresses})

    with pytest.raises(EgressHostNotPublic):
        await _get("https://metadata.example.test/latest/meta-data/")

    assert seen == []


@pytest.mark.parametrize(
    "url",
    [
        "https://169.254.169.254/latest/meta-data/",
        "https://10.0.0.5/v1/models",
        "https://127.0.0.1:8443/v1/models",
        "https://[::1]/v1/models",
        "https://[fd00::1]/v1/models",
        "https://[::ffff:169.254.169.254]/latest/meta-data/",
        "https://[64:ff9b::a9fe:a9fe]/latest/meta-data/",
        # The part before "@" is userinfo; the host is the metadata address.
        "https://api.openai.com@169.254.169.254/latest/meta-data/",
    ],
)
async def test_a_private_address_literal_is_refused_without_a_lookup(network, url):
    asked: list[str] = []
    seen = network({}, asked=asked)

    with pytest.raises(EgressHostNotPublic):
        await _get(url)

    assert asked == []
    assert seen == []


async def test_a_name_that_does_not_resolve_is_refused(network):
    seen = network({})

    with pytest.raises(EgressHostUnresolved):
        await _get("https://llm.svc.cluster.local/v1/models")

    assert seen == []


@pytest.mark.parametrize(
    "location",
    [
        "http://169.254.169.254/latest/meta-data/",
        "https://169.254.169.254/latest/meta-data/",
        "https://metadata.example.test/latest/meta-data/",
    ],
)
async def test_a_redirect_to_a_private_address_is_refused_before_it_is_followed(network, location):
    def redirect(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": location})

    seen = network(
        {"api.example.test.": [_PUBLIC], "metadata.example.test.": ["169.254.169.254"]}, handler=redirect
    )

    with pytest.raises((EgressRefused, EgressHostNotPublic)):
        await _get("https://api.example.test/v1/models")

    # Only the first hop was sent.
    assert [request.url.host for request in seen] == [_PUBLIC]


async def test_a_redirect_to_another_public_host_is_followed(network):
    def redirect_once(request: httpx.Request) -> httpx.Response:
        if request.headers["host"] == "api.example.test":
            return httpx.Response(302, headers={"Location": "https://api2.example.test/v1/models"})
        return httpx.Response(200, text="ok")

    seen = network(
        {"api.example.test.": [_PUBLIC], "api2.example.test.": [_OTHER_PUBLIC]}, handler=redirect_once
    )

    response = await _get("https://api.example.test/v1/models")

    assert response.status_code == 200
    assert [(r.url.host, r.headers["host"]) for r in seen] == [
        (_PUBLIC, "api.example.test"),
        (_OTHER_PUBLIC, "api2.example.test"),
    ]
    assert response.url.host == "api2.example.test"


async def test_a_failed_connect_moves_on_to_the_next_vetted_address(network):
    def first_refuses(request: httpx.Request) -> httpx.Response:
        if request.url.host == _PUBLIC:
            raise httpx.ConnectError("refused", request=request)
        return httpx.Response(200, text="ok")

    seen = network({"api.example.test.": [_PUBLIC, _OTHER_PUBLIC]}, handler=first_refuses)

    response = await _get("https://api.example.test/v1/models")

    assert response.status_code == 200
    assert [request.url.host for request in seen] == [_PUBLIC, _OTHER_PUBLIC]


async def test_a_failure_after_connecting_is_not_retried_on_another_address(network):
    def read_fails(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    seen = network({"api.example.test.": [_PUBLIC, _OTHER_PUBLIC]}, handler=read_fails)

    with pytest.raises(httpx.ReadTimeout):
        await _get("https://api.example.test/v1/models")

    assert [request.url.host for request in seen] == [_PUBLIC]


async def test_resolution_that_outlasts_the_connect_timeout_is_a_timeout(network, monkeypatch):
    seen = network({})

    def slow(host, port, *args, **kwargs):
        time.sleep(0.5)
        return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", (_PUBLIC, port))]

    monkeypatch.setattr(egress, "_RESOLVER", slow)

    with pytest.raises(EgressTimeout):
        await _get("https://api.example.test/v1/models", timeout=0.05)

    assert seen == []


async def test_each_hostname_gets_a_connection_pool_of_its_own(monkeypatch):
    # A shared pool keys connections by the dialed address, so two names
    # behind one address would share a connection checked for only one name.
    monkeypatch.setattr(egress, "_TRANSPORT", None)
    transport = PublicAddressTransport()
    try:
        first = transport._pool_for("a.example.test")
        assert transport._pool_for("a.example.test") is first
        assert transport._pool_for("b.example.test") is not first
    finally:
        await transport.aclose()


async def test_an_international_host_is_resolved_and_named_in_its_ascii_form(network):
    # Python encodes a Unicode name with IDNA 2003, which turns straße.de into
    # strasse.de, another domain; httpx itself connects to the xn-- form.
    asked: list[str] = []
    seen = network({"xn--strae-oqa.de.": [_PUBLIC], "strasse.de.": [_OTHER_PUBLIC]}, asked=asked)

    response = await _get("https://xn--strae-oqa.de/v1/models")

    assert response.status_code == 200
    assert asked == ["xn--strae-oqa.de."]
    (sent,) = seen
    assert sent.url.host == _PUBLIC
    assert sent.extensions["sni_hostname"] == "xn--strae-oqa.de"
    assert sent.headers["host"] == "xn--strae-oqa.de"


async def test_resolution_never_takes_a_thread_from_the_connectors_pool(network, monkeypatch):
    # A name whose lookup hangs holds its thread past the timeout. A member
    # chooses these names, so their lookups must not starve the connectors.
    class _Refuses:
        def submit(self, *args, **kwargs):
            raise AssertionError("resolved in the connectors' pool")

    monkeypatch.setattr(egress, "_RESOLVER_POOL", _Refuses())
    network({"api.example.test.": [_PUBLIC]})

    response = await _get("https://api.example.test/v1/models")

    assert response.status_code == 200
