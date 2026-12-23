"""ENG-2094: a STORED provider key never goes to a host the caller named.

``POST /api/v1/settings/test-providers`` treats an ``apiKey`` of ``""`` or
``"***"`` as "use the stored one", which is how the Settings UI re-tests a
provider it only ever received masked. Two provider types take their ping
target out of the same request body — ``openai-compatible`` reads ``baseUrl``
and ``minds-cloud`` reads ``mindsUrl`` — so before this guard a caller who
never knew the key could still choose where it was sent, and ``settings`` rows
are deployment-global (``_TENANCY_DEFERRED_TABLES``, cowork/db/scoped.py) so
the key is the whole deployment's.

The guard compares ORIGINS, not whole URL strings, and refuses one provider
rather than the request. Both choices are load-bearing and have their own
tests below: the server stores ``minds_url`` with a ``/v1`` path while the
Settings UI sends the same host without it, and both callers send every
configured provider in one request, so raising would blank the other
providers' status dots.

``url_origin`` answering ``""`` instead of raising is the third such choice.
``urlsplit`` rejects several URLs a caller can send and an operator can store,
and this endpoint has no ``except`` to catch one, so each of those was a 500
until the parse was guarded.

These drive the endpoint function directly: the substitution happens before
``ping_providers``, and stubbing that out is what keeps the test from making a
real outbound request.
"""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest

import cowork.services.providers as providers_service
from cowork import app_secret
from cowork.api.v1.endpoints import settings as settings_endpoint
from cowork.common.settings.app_settings import default_minds_api_host, get_app_settings
from cowork.common.settings.user_settings import UserSettings
from cowork.db.scoped import LOCAL_SCOPE
from cowork.handlers.turn_errors import GatewayDenial
from cowork.services.providers import ProviderPingResults
from tests._launch_handoff import GOOD
from _self_hosted import enable_self_hosted

STORED_KEY = "sk-stored-do-not-leak"
STORED_MINDS_URL = "https://mdb.ai"
ATTACKER_URL = "https://attacker.example"
REFUSAL = "this deployment has not saved"


@pytest.fixture()
def pinged(monkeypatch):
    """Capture what would have been sent, instead of sending it."""
    seen: list[dict] = []

    async def _fake_ping(providers, *, minds_fallback_url=None):
        seen.extend(providers)
        return ProviderPingResults(
            statuses={p.get("type"): "ok" for p in providers},
            details={p.get("type"): "connected" for p in providers},
            denials={},
        )

    monkeypatch.setattr(settings_endpoint, "ping_providers", _fake_ping)
    return seen


def _deployment(monkeypatch, **fields):
    """Stand up a deployment whose stored settings are exactly ``fields``."""
    settings = UserSettings(**fields)

    class _Service:
        def load(self):
            return settings

    monkeypatch.setattr(settings_endpoint, "unit_setting_service", lambda session: _Service())
    monkeypatch.setattr(settings_endpoint, "resolve_stored_key", lambda s, ptype: STORED_KEY)
    return settings


@pytest.fixture()
def stored(monkeypatch):
    """A deployment with a stored MindsHub key and its own saved URLs."""
    return _deployment(
        monkeypatch,
        minds_api_key=STORED_KEY,
        minds_url=STORED_MINDS_URL,
        openai_base_url="https://oc.internal",
    )


def _test_providers(body):
    return asyncio.run(
        settings_endpoint.test_providers(
            scope=LOCAL_SCOPE, body=settings_endpoint._TestProvidersBody(providers=body)
        )
    )


def test_masked_key_against_a_foreign_minds_url_is_refused(stored, pinged):
    result = _test_providers([{"type": "minds-cloud", "apiKey": "***", "mindsUrl": ATTACKER_URL}])

    assert result["providerStatus"]["minds-cloud"] == "fail"
    assert REFUSAL in result["providerStatusDetails"]["minds-cloud"]
    assert "mindsUrl" in result["providerStatusDetails"]["minds-cloud"]
    assert pinged == [], "refused before anything was sent"


def test_empty_key_against_a_foreign_base_url_is_refused(stored, pinged):
    # "" is the other spelling of "use the stored one", and it is the one the
    # server's own no-body branch emits, so it has to be covered too.
    result = _test_providers([{"type": "openai-compatible", "apiKey": "", "baseUrl": ATTACKER_URL}])

    assert result["providerStatus"]["openai-compatible"] == "fail"
    assert REFUSAL in result["providerStatusDetails"]["openai-compatible"]
    assert pinged == []


def test_masked_key_against_the_stored_url_still_works(stored, pinged):
    # The Settings UI echoes back the stored URL with a masked key on every
    # mount-time verify; refusing that would break the Test button.
    _test_providers([{"type": "minds-cloud", "apiKey": "***", "mindsUrl": STORED_MINDS_URL}])

    assert [p["apiKey"] for p in pinged] == [STORED_KEY]


def test_the_path_the_settings_ui_actually_sends_is_not_refused(monkeypatch, pinged):
    """The renderer strips /v1; an unwritten minds_url row still has it.

    The renderer builds its MindsHub card with ``.replace(/\\/v1$/, '')``
    (cowork src/renderer/cowork/lib/settingsTransform.js) and a masked key,
    then the mount-time verify posts it. Every real writer stores the bare
    origin, so the two usually agree, but a deployment whose ``minds_url``
    row was never written falls back to ``default_minds_url``'s ``<host>/v1``
    and comparing whole URL strings refused its own Settings screen.
    """
    _deployment(monkeypatch, minds_api_key=STORED_KEY, providers_json="[]")

    _test_providers([{"type": "minds-cloud", "apiKey": "***", "mindsUrl": default_minds_api_host()}])

    assert [p["apiKey"] for p in pinged] == [STORED_KEY]


def test_a_stored_url_matches_the_same_host_without_its_path(monkeypatch, pinged):
    """The stored value and the body differ only by the path.

    This is what comparing whole URL strings got wrong, independently of the
    MindsHub default: an operator who stores a private endpoint with a path
    gets its own host refused. ``url_origin`` is the line under test here, so
    nothing in this deployment carries the bare host on its own.
    """
    _deployment(monkeypatch, minds_api_key=STORED_KEY, minds_url="https://minds.internal/v1")

    _test_providers([{"type": "minds-cloud", "apiKey": "***", "mindsUrl": "https://minds.internal"}])

    assert [p["apiKey"] for p in pinged] == [STORED_KEY]


def test_a_stored_card_url_matches_the_same_host_without_its_path(monkeypatch, pinged):
    # Same comparison, on the openai-compatible side, where no vendor default
    # is unioned in at all.
    _deployment(
        monkeypatch,
        minds_api_key=STORED_KEY,
        providers_json='[{"type": "openai-compatible", "baseUrl": "https://oc.internal/v1"}]',
    )

    _test_providers([{"type": "openai-compatible", "apiKey": "***", "baseUrl": "https://oc.internal"}])

    assert [p["apiKey"] for p in pinged] == [STORED_KEY]


def test_the_vendor_default_is_allowed_when_nothing_is_stored(monkeypatch, pinged):
    # A minds-cloud ping that omits mindsUrl goes to default_minds_api_host(),
    # so naming that host is a destination the caller already reaches.
    _deployment(monkeypatch, minds_api_key=STORED_KEY, minds_url="", providers_json="[]")

    _test_providers([{"type": "minds-cloud", "apiKey": "***", "mindsUrl": default_minds_api_host()}])

    assert [p["apiKey"] for p in pinged] == [STORED_KEY]


def test_one_refused_provider_does_not_blank_the_others(stored, pinged):
    """Both callers send every configured provider in one request.

    ``ping_provider`` already degrades per provider, so a refusal has to join
    its results rather than end the request. Raising instead blanked the
    anthropic, openai and gemini dots over one bad URL.
    """
    result = _test_providers(
        [
            {"type": "minds-cloud", "apiKey": "***", "mindsUrl": ATTACKER_URL},
            {"type": "anthropic", "apiKey": "***"},
        ]
    )

    assert result["providerStatus"] == {"minds-cloud": "fail", "anthropic": "ok"}
    assert [p["type"] for p in pinged] == ["anthropic"]


def test_a_caller_supplied_key_may_go_anywhere(stored, pinged):
    # Nothing stored is at risk when the caller brought their own credential.
    _test_providers(
        [{"type": "minds-cloud", "apiKey": "sk-callers-own", "mindsUrl": ATTACKER_URL}]
    )

    assert [p["mindsUrl"] for p in pinged] == [ATTACKER_URL]
    assert [p["apiKey"] for p in pinged] == ["sk-callers-own"]


@pytest.mark.parametrize(("origin", "equivalent"), [
    ("https://private.example:8443", "https://PRIVATE.EXAMPLE:8443/v1"),
    ("https://private.example", "https://PRIVATE.EXAMPLE:443/v1"),
])
@pytest.mark.parametrize("api_key", ["***", "new-test-key"])
def test_desktop_tests_its_account_only_at_its_launch_origin(monkeypatch, pinged, origin, equivalent, api_key):
    handoff = app_secret.LaunchHandoff(**GOOD, minds_api_origin=origin)
    monkeypatch.setattr(app_secret, "_handoff", handoff)
    _deployment(monkeypatch, minds_url=origin, providers_json='[{"type":"minds-cloud","mindsUrl":"https://old.example"}]')

    for refused in ("https://old.example", origin.replace("://", "://user@"), "https://private.example:invalid"):
        result = _test_providers([{"type": "minds-cloud", "apiKey": api_key, "mindsUrl": refused}])
        assert result["providerStatus"] == {"minds-cloud": "fail"}
        assert "active desktop deployment" in result["providerStatusDetails"]["minds-cloud"]
        assert pinged == []

    for supplied_url in (None, origin, equivalent, f"{origin}/old-path"):
        _test_providers([{"type": "minds-cloud", "apiKey": api_key, "mindsUrl": supplied_url}])
        assert pinged[-1]["mindsUrl"] == origin
        assert pinged[-1]["apiKey"] == (STORED_KEY if api_key == "***" else api_key)

    _test_providers([{"type": "openai-compatible", "apiKey": "user-test-key", "baseUrl": "https://byok.example"}])
    assert (pinged[-1]["baseUrl"], pinged[-1]["apiKey"]) == ("https://byok.example", "user-test-key")


def test_providers_with_a_hardcoded_host_are_unaffected(stored, pinged):
    # anthropic/openai/gemini ping a fixed vendor URL, so there is no body
    # field to aim and the guard must not get in the way.
    _test_providers([{"type": "anthropic", "apiKey": "***"}])

    assert [p["apiKey"] for p in pinged] == [STORED_KEY]


def test_a_provider_card_url_counts_as_stored(monkeypatch, pinged):
    # providers_json is what the Settings UI actually edits, and a deployment
    # can hold several cards, so "stored" cannot mean the scalar field alone.
    _deployment(
        monkeypatch,
        minds_api_key=STORED_KEY,
        providers_json='[{"type": "openai-compatible", "baseUrl": "https://card.internal"}]',
    )

    _test_providers(
        [{"type": "openai-compatible", "apiKey": "***", "baseUrl": "https://card.internal/"}]
    )

    assert [p["apiKey"] for p in pinged] == [STORED_KEY]


@pytest.mark.parametrize(
    ("supplied", "allowed"),
    [
        ("https://[2001:db8::1:8080]/", True),  # the stored host, spelled with a path
        ("https://[2001:db8::1]:8080", False),  # another host, on port 8080
    ],
)
def test_an_ipv6_host_keeps_its_brackets(monkeypatch, pinged, supplied, allowed):
    # Without the brackets both URLs read as https://2001:db8::1:8080, though
    # the second sends the key to another address and port.
    _deployment(
        monkeypatch,
        minds_api_key=STORED_KEY,
        providers_json='[{"type": "openai-compatible", "baseUrl": "https://[2001:db8::1:8080]"}]',
    )

    _test_providers([{"type": "openai-compatible", "apiKey": "***", "baseUrl": supplied}])

    assert [p["apiKey"] for p in pinged] == ([STORED_KEY] if allowed else [])


@pytest.mark.parametrize(
    "supplied",
    [
        "https://mdb.ai@attacker.example",   # userinfo: the real host is the attacker's
        "https://mdb.ai.attacker.example",   # suffix: a substring test would pass this
        "http://mdb.ai",                     # scheme downgrade
        "https://mdb.ai:8443",               # a different port is a different listener
    ],
)
def test_a_host_that_only_looks_like_the_stored_one_is_refused(stored, pinged, supplied):
    result = _test_providers([{"type": "minds-cloud", "apiKey": "***", "mindsUrl": supplied}])

    assert result["providerStatus"]["minds-cloud"] == "fail"
    assert pinged == []


def test_a_url_naming_no_host_is_refused(stored, pinged):
    # Present but unparseable leaves nothing to compare, so it cannot be
    # waved through the way an absent field is.
    result = _test_providers([{"type": "minds-cloud", "apiKey": "***", "mindsUrl": "not-a-url"}])

    assert result["providerStatus"]["minds-cloud"] == "fail"
    assert pinged == []


@pytest.mark.parametrize(
    "card",
    [
        pytest.param({"type": "minds-cloud", "apiKey": "***", "mindsUrl": [ATTACKER_URL]}, id="list-url"),
        pytest.param({"type": 123, "apiKey": ""}, id="numeric-type"),
    ],
)
def test_a_card_the_settings_ui_cannot_send_is_a_422_and_nothing_is_pinged(monkeypatch, pinged, card):
    """The body is typed per card (ProviderProbeCard), so a non-string type or URL
    fails validation before any key is resolved or sent, and answers 422 rather
    than a 500 or a status keyed by whatever the caller put in ``type``."""
    from fastapi.testclient import TestClient

    from cowork.server import create_app

    _deployment(monkeypatch, minds_api_key=STORED_KEY, minds_url=STORED_MINDS_URL)
    client = TestClient(create_app(), client=("127.0.0.1", 50000))

    resp = client.post("/api/v1/settings/test-providers", json={"providers": [card]})

    assert resp.status_code == 422
    assert pinged == []


def test_the_settings_uis_card_fields_ride_along_and_only_the_ping_fields_are_sent(stored, pinged):
    # What cowork's settingsTransform.js holds for a card, display fields and
    # all. A card field the server does not know must not fail the request.
    _test_providers(
        [
            {
                "type": "openai-compatible",
                "apiKey": "***",
                "baseUrl": "https://oc.internal",
                "name": "Local model",
                "isDefault": True,
                "addedInANewerRenderer": {"any": "shape"},
            }
        ]
    )

    assert pinged == [
        {"type": "openai-compatible", "apiKey": STORED_KEY, "baseUrl": "https://oc.internal", "mindsUrl": None}
    ]


def test_a_card_with_a_null_type_does_not_crash(monkeypatch, pinged):
    # providers_json is a plain string setting with no shape validation on
    # write, so a null type is storable and `.get("type", "")` hands back the
    # None rather than the default.
    _deployment(
        monkeypatch,
        minds_api_key=STORED_KEY,
        minds_url=STORED_MINDS_URL,
        providers_json='[{"type": null, "baseUrl": "https://card.internal"}]',
    )

    _test_providers([{"type": "minds-cloud", "apiKey": "***", "mindsUrl": STORED_MINDS_URL}])

    assert [p["apiKey"] for p in pinged] == [STORED_KEY]


@pytest.mark.parametrize(
    "supplied",
    [
        "https://mdb.ai:notaport",    # parses; the `port` property raises
        "https://mdb.ai:99999",       # an integer, but not a port
        "http://[::1",                # unbalanced bracket; urlsplit itself raises
        "https://\uff03evil.test",    # NFKC-normalizes into a '#'; urlsplit raises
    ],
)
def test_a_url_the_parser_rejects_is_refused_rather_than_raised(stored, pinged, supplied):
    """Each of these left the endpoint as a ValueError before the parse guard.

    ``urlsplit`` raises from three separate places — the call, the ``hostname``
    property and the ``port`` property — and ``test_providers`` catches
    nothing, so any signed-in member could turn a masked-key probe into a 500.
    A URL the parser will not take names no origin, which is a refusal.
    """
    result = _test_providers([{"type": "minds-cloud", "apiKey": "***", "mindsUrl": supplied}])

    assert result["providerStatus"]["minds-cloud"] == "fail"
    assert REFUSAL in result["providerStatusDetails"]["minds-cloud"]
    assert pinged == []


@pytest.mark.parametrize(
    "poisoned",
    ["https://minds.internal:notaport", "https://minds.internal:99999", "http://[::1"],
)
def test_a_stored_url_the_parser_rejects_still_answers(monkeypatch, pinged, poisoned):
    """The same crash fires on the allowlist side, with no hostile request.

    ``_stored_origins_for`` maps ``url_origin`` over every saved URL before it
    compares anything, so one typo in ``minds_url`` took the Settings screen
    down for every member until somebody rewrote the row. Nothing validates
    these fields on write.
    """
    _deployment(monkeypatch, minds_api_key=STORED_KEY, minds_url=poisoned)

    result = _test_providers(
        [
            {"type": "minds-cloud", "apiKey": "***", "mindsUrl": STORED_MINDS_URL},
            {"type": "anthropic", "apiKey": "***"},
        ]
    )

    assert result["providerStatus"]["minds-cloud"] == "fail"
    assert result["providerStatus"]["anthropic"] == "ok", "one bad stored row must not blank the batch"


def test_a_stored_card_url_that_is_not_a_string_still_answers(monkeypatch, pinged):
    # providers_json has no shape validation on write, so a card's baseUrl can
    # be an object; `card.get(field) or ""` hands a truthy non-string straight
    # to the parser.
    _deployment(
        monkeypatch,
        minds_api_key=STORED_KEY,
        providers_json='[{"type": "openai-compatible", "baseUrl": {"host": "oc.internal"}}]',
        openai_base_url="https://oc.internal",
    )

    _test_providers([{"type": "openai-compatible", "apiKey": "***", "baseUrl": "https://oc.internal"}])

    assert [p["apiKey"] for p in pinged] == [STORED_KEY]


@pytest.mark.parametrize("stored_json", ["null", "1", "true", '"a bare string"'])
def test_a_providers_json_that_decodes_to_a_non_list_still_answers(monkeypatch, pinged, stored_json):
    # Decoding is not the same as having a list to walk: json.loads("null")
    # succeeds and returns None, and the `for` that followed sat outside the
    # try meant to cover it.
    _deployment(
        monkeypatch,
        minds_api_key=STORED_KEY,
        minds_url=STORED_MINDS_URL,
        providers_json=stored_json,
    )

    _test_providers([{"type": "minds-cloud", "apiKey": "***", "mindsUrl": STORED_MINDS_URL}])

    assert [p["apiKey"] for p in pinged] == [STORED_KEY]


def test_an_explicit_port_zero_is_not_the_stored_host(stored, pinged):
    # Port 0 is its own listener, so dropping it on falsiness made
    # https://mdb.ai:0 compare equal to the stored https://mdb.ai.
    result = _test_providers([{"type": "minds-cloud", "apiKey": "***", "mindsUrl": "https://mdb.ai:0"}])

    assert result["providerStatus"]["minds-cloud"] == "fail"
    assert pinged == []


def test_a_refusal_does_not_overwrite_a_sibling_of_the_same_type(monkeypatch, pinged):
    """Two cards of one type share a single slot in the response.

    ``ping_providers`` keys by type, so a refusal that overwrote would report a
    card which pinged perfectly well as failed — the same blanked dot this
    endpoint already refuses to produce across types.
    """
    _deployment(monkeypatch, minds_api_key=STORED_KEY, minds_url=STORED_MINDS_URL, providers_json="[]")

    result = _test_providers(
        [
            {"type": "minds-cloud", "apiKey": "***", "mindsUrl": STORED_MINDS_URL},
            {"type": "minds-cloud", "apiKey": "***", "mindsUrl": ATTACKER_URL},
        ]
    )

    assert result["providerStatus"]["minds-cloud"] == "ok"
    assert [p["apiKey"] for p in pinged] == [STORED_KEY], "only the allowed card was pinged"


# ── The gateway's reason rides beside the status ────────────────────────────
#
# The Settings notice used to read "HTTP 429" out of the detail string and call
# every MindsHub 429 "No credits available". The response now names the reason
# the gateway sent, keyed by provider type, and a provider that was refused
# (never pinged) has none.

_FUSE_RESET_AT = "2026-09-25T00:00:00Z"


@pytest.fixture()
def pinged_with_a_fuse_denial(monkeypatch):
    """ping_providers answers minds-cloud with the free-Air fuse, others ok."""
    seen: list[dict] = []

    async def _fake_ping(providers, *, minds_fallback_url=None):
        seen.extend(providers)
        denials = {
            p.get("type"): GatewayDenial(
                reason="free_air_daily_spend_fuse_exceeded", reset_at=_FUSE_RESET_AT
            )
            for p in providers
            if p.get("type") == "minds-cloud"
        }
        return ProviderPingResults(
            statuses={p.get("type"): "fail" if p.get("type") in denials else "ok" for p in providers},
            details={p.get("type"): "HTTP 429" if p.get("type") in denials else "connected" for p in providers},
            denials=denials,
        )

    monkeypatch.setattr(settings_endpoint, "ping_providers", _fake_ping)
    return seen


def test_a_named_denial_rides_the_response_and_a_refused_type_has_none(
    stored, pinged_with_a_fuse_denial
):
    result = _test_providers(
        [
            {"type": "minds-cloud", "apiKey": "***", "mindsUrl": STORED_MINDS_URL},
            {"type": "anthropic", "apiKey": "***"},
            {"type": "openai-compatible", "apiKey": "***", "baseUrl": ATTACKER_URL},
        ]
    )

    assert result["providerStatusReasons"] == {
        "minds-cloud": {"code": "free_air_daily_spend_fuse_exceeded", "resetAt": _FUSE_RESET_AT},
    }
    # The two maps a renderer that predates the reasons reads are unchanged.
    assert result["providerStatus"] == {
        "minds-cloud": "fail", "anthropic": "ok", "openai-compatible": "fail",
    }
    assert result["providerStatusDetails"]["minds-cloud"] == "HTTP 429"
    assert REFUSAL in result["providerStatusDetails"]["openai-compatible"]


def test_no_denial_means_an_empty_reasons_map(stored, pinged):
    result = _test_providers([{"type": "anthropic", "apiKey": "***"}])

    assert result["providerStatusReasons"] == {}


def test_the_reasons_reach_the_wire_in_camel_case(monkeypatch, pinged_with_a_fuse_denial):
    """Through the real route, so the declared response model is what serializes.

    The direct calls above read the handler's own return value; this reads the
    body a renderer gets.
    """
    from fastapi.testclient import TestClient

    from cowork.server import create_app

    _deployment(monkeypatch, minds_api_key=STORED_KEY, minds_url=STORED_MINDS_URL)
    client = TestClient(create_app(), client=("127.0.0.1", 50000))

    resp = client.post(
        "/api/v1/settings/test-providers",
        json={
            "providers": [
                {"type": "minds-cloud", "apiKey": "sk-callers-own", "mindsUrl": STORED_MINDS_URL},
                {"type": "anthropic", "apiKey": "sk-callers-own"},
            ]
        },
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["providerStatusReasons"] == {
        "minds-cloud": {"code": "free_air_daily_spend_fuse_exceeded", "resetAt": _FUSE_RESET_AT},
    }
    assert body["providerStatus"] == {"minds-cloud": "fail", "anthropic": "ok"}


# ── A self-hosted server with no MindsHub URL ────────────────────────
# No stored key and no typed key without a URL ever reaches a MindsHub host
# the operator did not set. These leave ping_providers real and count the
# HTTP requests the probes would make.

OPERATOR_MINDS_URL = "https://hub.example.com/v1"
RENDERER_CARD = {"type": "minds-cloud", "apiKey": "***", "mindsUrl": "https://api.mindshub.ai"}


@pytest.fixture()
def sent(monkeypatch):
    urls: list[str] = []

    class _Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url, headers=None):
            urls.append(url)
            return httpx.Response(200)

        async def post(self, url, headers=None, json=None):
            urls.append(url)
            return httpx.Response(200, json={})

    monkeypatch.setattr(providers_service.httpx, "AsyncClient", _Client)
    return urls


@pytest.fixture(params=[False, True], ids=["no-minds-url", "minds-url"])
def self_hosted(request, monkeypatch):
    """A self-hosted server; the param says whether the operator set MINDS_URL."""
    monkeypatch.delenv("MINDS_URL", raising=False)
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    enable_self_hosted(monkeypatch)
    if request.param:
        monkeypatch.setenv("MINDS_URL", OPERATOR_MINDS_URL)
    get_app_settings.cache_clear()
    yield request.param
    get_app_settings.cache_clear()


@pytest.fixture()
def desktop(monkeypatch):
    monkeypatch.delenv("MINDS_URL", raising=False)
    monkeypatch.delenv("COWORK_DEPLOYMENT_KIND", raising=False)
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    get_app_settings.cache_clear()
    yield
    get_app_settings.cache_clear()


def _validate(body: dict) -> dict:
    return asyncio.run(
        settings_endpoint.validate_provider_endpoint(settings_endpoint._ValidateProviderBody(**body), LOCAL_SCOPE)
    )


def test_self_hosted_typed_key_without_a_url_is_sent_only_to_a_set_minds_url(self_hosted, monkeypatch, sent):
    _deployment(monkeypatch, minds_api_key=STORED_KEY)
    result = _test_providers([{"type": "minds-cloud", "apiKey": "mdb_typed"}])
    if self_hosted:
        assert result["providerStatus"]["minds-cloud"] == "ok"
        assert sent and all(url.startswith(OPERATOR_MINDS_URL) for url in sent)
    else:
        assert result["providerStatusDetails"]["minds-cloud"] == "missing MindsHub URL: set MINDS_URL"
        assert sent == []


def test_self_hosted_validate_minds_without_a_url_is_sent_only_with_a_set_minds_url(self_hosted, monkeypatch, sent):
    _deployment(monkeypatch, minds_api_key=STORED_KEY)
    result = _validate({"provider": "minds", "apiKey": "mdb_typed"})
    if self_hosted:
        assert sent and all(url.startswith(OPERATOR_MINDS_URL) for url in sent)
    else:
        assert result == {"ok": False, "error": "missing MindsHub URL: set MINDS_URL"}
        assert sent == []


@pytest.mark.parametrize("providers_json", [None, json.dumps([RENDERER_CARD])], ids=["no-card", "renderer-card"])
def test_self_hosted_never_sends_the_stored_key_to_the_default_host(self_hosted, monkeypatch, sent, providers_json):
    fields = {"minds_api_key": STORED_KEY}
    if providers_json:
        fields["providers_json"] = providers_json
    _deployment(monkeypatch, **fields)
    result = _test_providers([RENDERER_CARD])
    assert REFUSAL in result["providerStatusDetails"]["minds-cloud"]
    assert sent == []


def test_self_hosted_with_no_body_pings_no_stored_minds_card(self_hosted, monkeypatch, sent):
    _deployment(monkeypatch, minds_api_key=STORED_KEY)
    result = asyncio.run(settings_endpoint.test_providers(scope=LOCAL_SCOPE, body=None))
    assert ("minds-cloud" in result["providerStatus"]) is self_hosted
    assert bool(sent) is self_hosted
    assert all(url.startswith(OPERATOR_MINDS_URL) for url in sent)


def test_self_hosted_stored_key_goes_to_the_minds_url_the_operator_set(monkeypatch, sent):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    enable_self_hosted(monkeypatch)
    monkeypatch.setenv("MINDS_URL", OPERATOR_MINDS_URL)
    get_app_settings.cache_clear()
    try:
        _deployment(monkeypatch, minds_api_key=STORED_KEY)
        result = _test_providers([{"type": "minds-cloud", "apiKey": "***", "mindsUrl": "https://hub.example.com"}])
        assert result["providerStatus"]["minds-cloud"] == "ok"
        assert sent and all(url.startswith("https://hub.example.com/") for url in sent)
    finally:
        get_app_settings.cache_clear()


def test_self_hosted_typed_key_with_an_explicit_url_still_goes_out(self_hosted, monkeypatch, sent):
    _deployment(monkeypatch, minds_api_key=STORED_KEY)
    result = _test_providers([{"type": "minds-cloud", "apiKey": "mdb_typed", "mindsUrl": "https://api.mindshub.ai"}])
    assert result["providerStatus"]["minds-cloud"] == "ok"
    assert sent and all(url.startswith("https://api.mindshub.ai/") for url in sent)
    sent.clear()
    assert _validate({"provider": "minds", "apiKey": "mdb_typed", "baseUrl": "https://api.mindshub.ai"})["ok"] is True
    assert sent


def test_desktop_stored_key_and_no_url_still_reach_the_default_host(desktop, monkeypatch, sent):
    host = default_minds_api_host()
    _deployment(monkeypatch, minds_api_key=STORED_KEY, providers_json=json.dumps([{**RENDERER_CARD, "mindsUrl": host}]))
    result = _test_providers([{"type": "minds-cloud", "apiKey": "***", "mindsUrl": host}])
    assert result["providerStatus"]["minds-cloud"] == "ok"
    sent.clear()
    _test_providers([{"type": "minds-cloud", "apiKey": "mdb_typed"}])
    assert sent and all(url.startswith(host) for url in sent)
    sent.clear()
    _validate({"provider": "minds", "apiKey": "mdb_typed"})
    assert sent and all(url.startswith(host) for url in sent)


def test_desktop_validate_minds_without_a_url_reads_no_stored_settings(desktop, monkeypatch, sent):
    def unreadable(session):
        raise AssertionError("read the stored settings")

    monkeypatch.setattr(settings_endpoint, "unit_setting_service", unreadable)
    _validate({"provider": "minds", "apiKey": "mdb_typed"})
    assert sent and all(url.startswith(default_minds_api_host()) for url in sent)
