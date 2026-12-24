"""On the hosted server, a provider check reaches only a public address over https.

A signed-in member chooses the URL that ``validate-provider`` and
``test-providers`` send their check to, and the hosted pod reaches addresses
the member can't: the cluster's services and the cloud's metadata address.
In org tenancy every check but one to this deployment's own MindsHub goes
through ``PublicAddressTransport``, and a failure answers a fixed class
instead of the upstream's own text, so the check is no oracle into the
cluster. Local tenancy, the desktop and a self-hosted stack, keeps its
private model hosts.

The network here is a fake resolver plus two recording transports: one for a
check sent as before (``direct``) and one under the pinned transport
(``pinned``), so each test sees which path a check took and that a refused
check sent nothing at all.
"""
from __future__ import annotations

import socket
from collections.abc import Callable
from dataclasses import dataclass, field

import httpx
import pytest

from cowork.api.v1.endpoints import settings as settings_endpoint
from cowork.common.settings.app_settings import default_minds_api_host, get_app_settings
from cowork.common.settings.user_settings import UserSettings
from cowork.db.scoped import LOCAL_SCOPE, TenantScope
from cowork.handlers import turn_errors as te
from cowork.handlers.turn_errors import GatewayDenial
from cowork.schemas.settings import ProviderProbeCard
from cowork.services import providers
from cowork.services.connectors import egress
from cowork.services.providers import CANNOT_CONNECT, PROBE_ADDRESS_REFUSED, ping_provider

_PUBLIC = "93.184.216.34"
_PLANTED = "PLANTED upstream text: redis at 10.0.3.7 answered"

#: Names the fake resolver knows, as the transport asks for them (with the trailing dot).
_DNS = {
    "api.example.test.": [_PUBLIC],
    "redirector.example.test.": [_PUBLIC],
    "api.openai.com.": ["162.159.140.245"],
    "api.anthropic.com.": ["160.79.104.10"],
    "generativelanguage.googleapis.com.": ["142.250.80.10"],
    "169.254.169.254.nip.io.": ["169.254.169.254"],
    "llm.cowork.svc.cluster.local.": ["172.20.14.9"],
    "staff.dev.mindshub.ai.": ["10.8.4.21"],
    "api.other.mindshub.ai.": [_PUBLIC],
}

#: Check targets an org-mode check must refuse before it connects.
_PRIVATE_TARGETS = [
    "http://kubernetes.default.svc/",
    "https://kubernetes.default.svc/",
    "http://169.254.169.254.nip.io/",
    "https://169.254.169.254.nip.io/v1",
    "https://169.254.169.254/latest/meta-data",
    "https://10.0.0.5:11434/v1",
    "https://[::1]:8443/v1",
    "https://[::ffff:169.254.169.254]/v1",
    "https://llm.cowork.svc.cluster.local/v1",
    "https://api.openai.com@169.254.169.254/v1",
    # A MindsHub name that is not this deployment's MindsHub is vetted like any other.
    "https://staff.dev.mindshub.ai/v1",
    # A public host, but not over https.
    "http://api.example.test/v1",
]


def _default_answer(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"data": [], "choices": [{"message": {"content": "pong"}}]})


@dataclass
class _Network:
    """The requests each path sent, and the handler that answers them."""

    direct: list[httpx.Request] = field(default_factory=list)
    pinned: list[httpx.Request] = field(default_factory=list)
    answer: Callable[[httpx.Request], httpx.Response] = _default_answer

    @property
    def sent(self) -> list[httpx.Request]:
        return self.direct + self.pinned

    def serve(self, handler: Callable[[httpx.Request], httpx.Response]) -> None:
        self.answer = handler


def _resolve(host, port, *args, **kwargs):
    if host not in _DNS:
        raise socket.gaierror(socket.EAI_NONAME, "unknown name")
    return [
        (socket.AF_INET6 if ":" in address else socket.AF_INET, socket.SOCK_STREAM, 0, "", (address, port))
        for address in _DNS[host]
    ]


@pytest.fixture
def network(monkeypatch):
    """Route every check through recording transports; ``serve`` picks each response."""
    seen = _Network()

    async def pinned(request: httpx.Request) -> httpx.Response:
        seen.pinned.append(request)
        return seen.answer(request)

    async def direct(request: httpx.Request) -> httpx.Response:
        seen.direct.append(request)
        return seen.answer(request)

    real_client = httpx.AsyncClient

    class _Client(real_client):
        """A client with no transport of its own sends through ``direct``."""

        def __init__(self, *args, transport=None, **kwargs):
            super().__init__(*args, transport=transport or httpx.MockTransport(direct), **kwargs)

    monkeypatch.setattr(providers.httpx, "AsyncClient", _Client)
    monkeypatch.setattr(egress, "_RESOLVER", _resolve)
    monkeypatch.setattr(egress, "_TRANSPORT", httpx.MockTransport(pinned))
    return seen


def _host_of(request: httpx.Request) -> str:
    return request.headers["host"]


@pytest.fixture
def org_mode(monkeypatch):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    get_app_settings.cache_clear()
    yield
    get_app_settings.cache_clear()


@pytest.fixture
def local_mode(monkeypatch):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    get_app_settings.cache_clear()
    yield
    get_app_settings.cache_clear()


async def _validate(provider: str, base_url: str | None, *, api_key: str = "sk-x") -> dict:
    body = settings_endpoint._ValidateProviderBody(provider=provider, api_key=api_key, base_url=base_url)
    return await settings_endpoint.validate_provider_endpoint(body, LOCAL_SCOPE)


async def _test_providers(monkeypatch, cards: list[dict]) -> dict:
    class _Service:
        def load(self):
            return UserSettings()

    async def _run_db(fn, *, scope=None):
        return fn(None)

    monkeypatch.setattr(settings_endpoint, "run_db", _run_db)
    monkeypatch.setattr(settings_endpoint, "unit_setting_service", lambda session: _Service())
    body = settings_endpoint._TestProvidersBody(providers=[ProviderProbeCard(**card) for card in cards])
    return await settings_endpoint.test_providers(
        scope=TenantScope(org_mode=True, org_id="org-probe", user_id="u-probe"), body=body
    )


def _error_body(status: int, message: str = _PLANTED, headers: dict | None = None):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, headers=headers or {}, json={"error": {"message": message}})

    return handler


# ── Refusals ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("provider", ["openai-compatible", "minds"])
@pytest.mark.parametrize("base_url", _PRIVATE_TARGETS)
async def test_validate_provider_refuses_a_private_target_and_sends_nothing(
    org_mode, network, provider, base_url
):
    result = await _validate(provider, base_url)

    assert result == {"ok": False, "error": PROBE_ADDRESS_REFUSED}
    assert network.sent == []


@pytest.mark.parametrize("base_url", _PRIVATE_TARGETS)
async def test_test_providers_refuses_a_card_with_its_own_key_aimed_at_a_private_target(
    org_mode, network, monkeypatch, base_url
):
    result = await _test_providers(
        monkeypatch,
        [
            {"type": "openai-compatible", "apiKey": "sk-own", "baseUrl": base_url},
            {"type": "minds-cloud", "apiKey": "mdb-own", "mindsUrl": base_url},
        ],
    )

    assert result["providerStatus"] == {"openai-compatible": "fail", "minds-cloud": "fail"}
    assert result["providerStatusDetails"] == {
        "openai-compatible": PROBE_ADDRESS_REFUSED,
        "minds-cloud": PROBE_ADDRESS_REFUSED,
    }
    assert network.sent == []


@pytest.mark.parametrize("provider", ["openai-compatible", "minds"])
@pytest.mark.parametrize(
    "location",
    ["http://169.254.169.254/latest/meta-data/", "https://169.254.169.254.nip.io/", "https://10.0.0.5/v1"],
)
async def test_a_redirect_to_a_private_target_is_refused_at_the_redirect(org_mode, network, provider, location):
    network.serve(lambda request: httpx.Response(302, headers={"Location": location}))

    result = await _validate(provider, "https://redirector.example.test/v1")

    assert result == {"ok": False, "error": PROBE_ADDRESS_REFUSED}
    assert [_host_of(request) for request in network.pinned] == ["redirector.example.test"]
    assert network.direct == []


# ── Fixed answers ─────────────────────────────────────────────────────


@pytest.mark.parametrize("provider", ["openai-compatible", "minds"])
async def test_a_public_endpoint_with_a_working_key_still_validates_through_the_pin(org_mode, network, provider):
    result = await _validate(provider, "https://api.example.test/v1")

    assert result == {"ok": True}
    assert network.direct == []
    (sent,) = network.pinned
    assert sent.url.host == _PUBLIC
    assert _host_of(sent) == "api.example.test"
    assert sent.extensions["sni_hostname"] == "api.example.test"
    assert sent.url.path == "/v1/chat/completions"


@pytest.mark.parametrize(
    ("status", "message", "expected"),
    [
        (400, _PLANTED, "HTTP 400"),
        (404, _PLANTED, "HTTP 404"),
        (500, _PLANTED, "HTTP 500"),
        (401, _PLANTED, "Invalid API key"),
        (403, _PLANTED, "Invalid API key"),
        # The message still decides the class; it is just never shown.
        (400, "Please pass a valid API key. " + _PLANTED, "Invalid API key"),
    ],
)
async def test_validate_answers_a_fixed_class_never_the_upstream_text(org_mode, network, status, message, expected):
    network.serve(_error_body(status, message))

    result = await _validate("openai-compatible", "https://api.example.test/v1")

    assert result == {"ok": False, "error": expected}


@pytest.mark.parametrize("provider", ["openai-compatible", "minds"])
async def test_a_view_only_refusal_from_a_vetted_host_never_shows_its_text(org_mode, network, provider):
    # A public MindsHub host that isn't this deployment's own: the member sees only our copy.
    network.serve(_error_body(403, headers={"X-MindsHub-Deny-Detail": "workspace_read_only"}))

    result = await _validate(provider, "https://api.other.mindshub.ai/v1")

    assert result == {"ok": False, "error": te.WORKSPACE_READ_ONLY_USER_MESSAGE}


@pytest.mark.parametrize("provider", ["openai-compatible", "minds", "anthropic"])
async def test_a_failed_connection_answers_cannot_connect_not_the_error_text(org_mode, network, provider):
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(_PLANTED, request=request)

    network.serve(refuse)

    result = await _validate(provider, "https://api.example.test/v1")

    assert result == {"ok": False, "error": CANNOT_CONNECT}


@pytest.mark.parametrize(
    ("provider", "status", "expected"),
    [
        ("minds", 402, "HTTP 402"),
        ("minds", 401, "Invalid API key"),
        ("anthropic", 400, "HTTP 400"),
        ("anthropic", 401, "Invalid API key"),
    ],
)
async def test_a_vetted_failure_names_no_message(org_mode, network, provider, status, expected):
    network.serve(_error_body(status))

    result = await _validate(provider, "https://api.example.test")

    assert result == {"ok": False, "error": expected}
    assert network.direct == []


@pytest.mark.parametrize(
    ("card", "status", "message", "expected"),
    [
        ({"type": "openai-compatible", "apiKey": "sk-own", "baseUrl": "https://api.example.test/v1"}, 400, _PLANTED, "HTTP 400"),
        ({"type": "minds-cloud", "apiKey": "mdb-own", "mindsUrl": "https://api.example.test"}, 429, _PLANTED, "HTTP 429"),
        ({"type": "minds-cloud", "apiKey": "mdb-own", "mindsUrl": "https://api.example.test"}, 401, _PLANTED, "HTTP 401: Invalid API key"),
        ({"type": "openai", "apiKey": "sk-own"}, 401, _PLANTED, "HTTP 401: Invalid API key"),
        ({"type": "anthropic", "apiKey": "sk-ant-own"}, 500, _PLANTED, "HTTP 500"),
        # Gemini answers a bad key with 400: the message still tells it apart, unshown.
        ({"type": "gemini", "apiKey": "AIza-own"}, 400, "API key not valid. Please pass a valid API key. " + _PLANTED, "HTTP 400: Invalid API key"),
    ],
)
async def test_a_ping_answers_a_fixed_detail_and_names_no_gateway_reason(org_mode, network, card, status, message, expected):
    network.serve(_error_body(status, message, headers={"X-MindsHub-Reason": "wallet_empty"}))

    ping = await ping_provider(card)

    assert ping.status == "fail"
    assert ping.detail == expected
    assert ping.denial is None
    assert network.direct == []


async def test_a_ping_that_cannot_connect_names_no_error_text(org_mode, network):
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(_PLANTED, request=request)

    network.serve(refuse)

    ping = await ping_provider({"type": "openai-compatible", "apiKey": "sk-own", "baseUrl": "https://api.example.test/v1"})

    assert ping.status == "fail"
    assert ping.detail == CANNOT_CONNECT


# ── This deployment's own MindsHub ────────────────────────────────────


async def test_the_deployments_own_mindshub_keeps_its_message_and_gateway_reason(org_mode, network):
    # MindsHub's message and reason name a spent allowance or an empty wallet,
    # which the Settings notice reads. Only this deployment's own MindsHub
    # keeps them, and the check goes as it always did.
    network.serve(_error_body(402, "No credits available", headers={"X-MindsHub-Reason": "wallet_empty"}))

    ping = await ping_provider(
        {"type": "minds-cloud", "apiKey": "mdb-own", "mindsUrl": f"https://{te._configured_minds_host()}"}
    )

    assert ping.detail == "HTTP 402: No credits available"
    assert ping.denial == GatewayDenial(reason="wallet_empty", reset_at=None)
    assert network.pinned == []
    assert len(network.direct) == 1


@pytest.mark.parametrize("base_url", [None, default_minds_api_host(), f"{default_minds_api_host()}/v1"])
async def test_validate_minds_against_the_deployments_own_mindshub_keeps_its_message(org_mode, network, base_url):
    network.serve(_error_body(402, "No credits available"))

    result = await _validate("minds", base_url)

    assert result == {"ok": False, "error": "No credits available"}
    assert network.pinned == []


async def test_the_deployments_own_mindshub_is_never_followed_through_a_redirect(org_mode, network):
    network.serve(lambda request: httpx.Response(307, headers={"Location": "http://169.254.169.254/latest/meta-data/"}))

    result = await _validate("minds", default_minds_api_host())

    assert result == {"ok": False, "error": "HTTP 307"}
    assert [request.url.host for request in network.direct] == [te._configured_minds_host()]
    assert network.pinned == []


async def test_the_deployments_own_mindshub_with_a_trailing_dot_is_still_its_own(org_mode, network):
    network.serve(_error_body(402, "No credits available"))

    result = await _validate("minds", f"https://{te._configured_minds_host()}./v1")

    assert result == {"ok": False, "error": "No credits available"}
    assert network.pinned == []


async def test_the_operators_turn_endpoint_is_this_deployments_mindshub(org_mode, network, monkeypatch):
    monkeypatch.setenv("COWORK_TURN_MINDS_BASE_URL", "https://api-pr-42.dev.mindshub.example.test/v1")
    network.serve(_error_body(402, "No credits available"))

    result = await _validate("minds", "https://api-pr-42.dev.mindshub.example.test")

    assert result == {"ok": False, "error": "No credits available"}
    assert network.pinned == []


async def test_a_lookalike_of_the_deployments_mindshub_is_vetted(org_mode, network, monkeypatch):
    lookalike = f"{te._configured_minds_host()}.example.test"
    monkeypatch.setitem(_DNS, f"{lookalike}.", [_PUBLIC])
    network.serve(_error_body(402, _PLANTED))

    result = await _validate("minds", f"https://{lookalike}")

    assert result == {"ok": False, "error": "HTTP 402"}
    assert network.direct == []


# ── Local tenancy keeps private model hosts ───────────────────────────


@pytest.mark.parametrize(
    "base_url", ["http://localhost:11434/v1", "http://192.168.1.20:8000/v1", "https://llm.cowork.svc.cluster.local/v1"]
)
async def test_local_mode_still_checks_a_private_model_host_and_shows_its_message(local_mode, network, base_url):
    network.serve(_error_body(400, "model 'x' not found, try pulling it first"))

    result = await _validate("openai-compatible", base_url)

    assert result == {"ok": False, "error": "model 'x' not found, try pulling it first"}
    assert network.pinned == []
    assert len(network.direct) == 1


async def test_local_mode_pings_a_private_model_host(local_mode, network):
    ping = await ping_provider({"type": "openai-compatible", "apiKey": "", "baseUrl": "http://localhost:11434/v1"})

    assert ping.status == "ok"
    assert network.pinned == []
    assert [request.url.host for request in network.direct] == ["localhost"]
