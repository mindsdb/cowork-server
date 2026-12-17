"""The org's brand on a turn (ENG-5738): auth's branding made into the
``brand`` anton's artifact builders take, its logo fetched and embedded as
``data:``; how a turn reads it (cloud request param, desktop
ChatSessionConfig field); how the producer sheds it; and GET /styles.

auth is stubbed at fetch_auth_branding's transport and the logo at the image
proxy's fetch_image, so nothing leaves the process.
"""

from __future__ import annotations

import asyncio
import base64
import inspect
import logging
from types import SimpleNamespace

import pytest

from cowork.db.scoped import LOCAL_SCOPE, TenantScope
from cowork.services import image_proxy, org_branding
from cowork.services.image_proxy import ImageProxyError, ProxiedImage
from cowork.services.mindshub_client import MindsHubAnswer, MindsHubReply
from cowork.services.org_branding import (
    BRAND_GUIDELINES_MAX_CHARS,
    BRAND_LOGO_MAX_CHARS,
    AuthBranding,
    fetch_turn_brand,
    parse_auth_branding,
    turn_brand,
)

ORG_ID = "33333333-3333-4333-8333-333333333333"
USER_ID = "a1111111-1111-4111-8111-111111111111"
AUTH = f"https://auth.acme.com/v1/organizations/{ORG_ID}/branding"
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 24
SVG = b'<svg xmlns="http://www.w3.org/2000/svg"></svg>'
GIF = b"GIF89a" + b"\x00" * 24


def _branding(*, logo_url=f"{AUTH}/logo?v=1", logo_dark_url=None, **appearance) -> AuthBranding:
    return parse_auth_branding({
        "org_name": "Acme",
        "logo_url": logo_url,
        "logo_dark_url": logo_dark_url,
        "icon_url": None,
        "appearance": {"sidebar_title_mode": "company", "members_can_choose": True, **appearance},
    })


class FakeImages:
    """The image proxy: answers ``body`` (sniffed as image_proxy does) or
    raises ``error``, and counts its fetches."""

    def __init__(self) -> None:
        self.body: bytes = PNG
        self.error: Exception | None = None
        self.delay = 0.0
        self.urls: list[str] = []
        self.finished: list[str] = []

    async def fetch(self, url: str) -> ProxiedImage:
        self.urls.append(url)
        if self.delay:
            await asyncio.sleep(self.delay)
        self.finished.append(url)
        if self.error is not None:
            raise self.error
        return ProxiedImage(media_type=image_proxy.sniff_image_type(self.body) or "x/unknown", body=self.body)


@pytest.fixture
def images(monkeypatch):
    fake = FakeImages()
    monkeypatch.setattr(image_proxy, "fetch_image", fake.fetch)
    org_branding._failed_logos.clear()
    yield fake
    org_branding._failed_logos.clear()


def _data_uri(media_type: str, body: bytes) -> str:
    return f"data:{media_type};base64,{base64.b64encode(body).decode()}"


# ── the brand ────────────────────────────────────────────────────────────────


def test_the_brand_carries_only_what_the_org_set(images):
    brand = asyncio.run(turn_brand(_branding(
        accent="#d43f1e", background_light="#ffffff", background_dark="#111111", font="mono", radius=8,
        guidelines="Say 'customers'.", house_style="swiss", allowed_styles=["swiss", "editorial"],
        skin="custom", greeting="Hi",
    )))
    assert brand == {
        "name": "Acme", "accent": "#d43f1e", "background_light": "#ffffff", "background_dark": "#111111",
        "font": "mono", "radius": 8, "logo_data_uri": _data_uri("image/png", PNG),
        "guidelines": "Say 'customers'.", "house_style": "swiss", "allowed_styles": ["swiss", "editorial"],
    }
    # App-only fields never reach the page builders.
    brand = asyncio.run(turn_brand(_branding(logo_url=None, accent="#d43f1e")))
    assert brand == {"name": "Acme", "accent": "#d43f1e"}


def test_long_guidelines_are_clipped(images):
    lines = "\n".join(f"Rule {n}: keep it short and clear." for n in range(200))
    brand = asyncio.run(turn_brand(_branding(logo_url=None, guidelines=lines)))
    assert len(brand["guidelines"]) <= BRAND_GUIDELINES_MAX_CHARS
    assert lines.startswith(brand["guidelines"]) and brand["guidelines"].endswith(".")
    one_line = "x" * 5000
    brand = asyncio.run(turn_brand(_branding(logo_url=None, guidelines=one_line)))
    assert brand["guidelines"] == "x" * BRAND_GUIDELINES_MAX_CHARS


@pytest.mark.parametrize(
    "branding",
    [
        AuthBranding(answer=MindsHubAnswer.REFUSED),
        AuthBranding(answer=MindsHubAnswer.UNREACHABLE),
        # An org with a name and nothing else has no brand to apply.
        _branding(logo_url=None),
        # App-only fields alone aren't a brand either.
        _branding(logo_url=None, skin="8bit", greeting="Hi", sidebar_title_mode="none"),
    ],
)
def test_no_brand_without_one(images, branding):
    assert asyncio.run(turn_brand(branding)) is None
    assert images.urls == []


def test_styles_alone_make_a_brand(images):
    assert asyncio.run(turn_brand(_branding(logo_url=None, house_style="swiss"))) == {
        "name": "Acme", "house_style": "swiss",
    }
    assert asyncio.run(turn_brand(_branding(logo_url=None, allowed_styles=["bauhaus"]))) == {
        "name": "Acme", "allowed_styles": ["bauhaus"],
    }


# ── the logo ─────────────────────────────────────────────────────────────────


def test_the_logo_comes_from_the_image_proxy_every_turn(images):
    """The image proxy caches what it fetched (image_proxy.CACHE_SECONDS);
    the brand keeps no copy of its own."""
    branding = _branding()
    for _ in range(2):
        assert asyncio.run(turn_brand(branding))["logo_data_uri"] == _data_uri("image/png", PNG)
    assert images.urls == [f"{AUTH}/logo?v=1"] * 2


def test_a_dark_only_logo_is_left_out(images):
    brand = asyncio.run(turn_brand(_branding(logo_url=None, logo_dark_url=f"{AUTH}/logo-dark?v=2", accent="#d43f1e")))
    assert brand == {"name": "Acme", "accent": "#d43f1e"}
    assert images.urls == []
    # A dark logo and nothing else is no brand at all.
    assert asyncio.run(turn_brand(_branding(logo_url=None, logo_dark_url=f"{AUTH}/logo-dark?v=2"))) is None


@pytest.mark.parametrize("error", [ImageProxyError(502, "down"), ImageProxyError(403, "not public"), RuntimeError("boom")])
def test_a_logo_that_cant_be_fetched_is_left_out_never_failing_the_turn(images, error):
    images.error = error
    brand = asyncio.run(turn_brand(_branding(accent="#d43f1e")))
    assert brand == {"name": "Acme", "accent": "#d43f1e"}
    # The failure is remembered briefly: the next turn doesn't ask again.
    asyncio.run(turn_brand(_branding(accent="#d43f1e")))
    assert len(images.urls) == 1


def test_a_failed_logo_is_asked_again_once_its_short_wait_is_over(images, monkeypatch):
    images.error = ImageProxyError(502, "down")
    asyncio.run(turn_brand(_branding(accent="#d43f1e")))
    images.error = None
    monkeypatch.setattr(org_branding, "BRAND_LOGO_FAILED_TTL_S", -1.0)
    assert "logo_data_uri" in asyncio.run(turn_brand(_branding(accent="#d43f1e")))
    assert len(images.urls) == 2


def test_a_slow_logo_is_left_out_and_keeps_fetching_for_the_next_turn(images):
    images.delay = 0.2

    async def turn_then_wait():
        brand = await turn_brand(_branding(accent="#d43f1e"), logo_timeout_s=0.01)
        await asyncio.sleep(0.4)
        return brand

    assert "logo_data_uri" not in asyncio.run(turn_then_wait())
    # It went on to the end (filling the proxy's cache), and isn't counted a failure.
    assert images.finished == [f"{AUTH}/logo?v=1"]
    assert org_branding._failed_logos == {}


def test_a_logo_of_a_type_pages_dont_take_is_left_out(images):
    images.body = GIF
    assert "logo_data_uri" not in asyncio.run(turn_brand(_branding(accent="#d43f1e")))


def test_a_logo_over_the_cap_is_left_out(images):
    images.body = PNG + b"\x00" * (BRAND_LOGO_MAX_CHARS * 3 // 4)
    assert "logo_data_uri" not in asyncio.run(turn_brand(_branding(accent="#d43f1e")))
    images.body = PNG + b"\x00" * 1000
    org_branding._failed_logos.clear()
    assert len(asyncio.run(turn_brand(_branding(accent="#d43f1e")))["logo_data_uri"]) <= BRAND_LOGO_MAX_CHARS


def test_a_new_logo_version_is_a_new_fetch(images):
    asyncio.run(turn_brand(_branding(logo_url=f"{AUTH}/logo?v=1", accent="#d43f1e")))
    asyncio.run(turn_brand(_branding(logo_url=f"{AUTH}/logo?v=2", accent="#d43f1e")))
    assert images.urls == [f"{AUTH}/logo?v=1", f"{AUTH}/logo?v=2"]


# ── reading it as the caller ─────────────────────────────────────────────────


class _Auth:
    def __init__(self) -> None:
        self.reply = MindsHubReply(MindsHubAnswer.OK, payload={
            "org_name": "Acme", "logo_url": None,
            "appearance": {"accent": "#d43f1e", "house_style": "swiss"},
        }, status_code=200)
        self.delay = 0.0
        self.seen: list[tuple[str, str]] = []

    async def get(self, path, bearer):
        self.seen.append((path, bearer))
        if self.delay:
            await asyncio.sleep(self.delay)
        return self.reply


@pytest.fixture
def auth(monkeypatch):
    fake = _Auth()
    monkeypatch.setattr(org_branding, "get_mindshub_reply", fake.get)
    org_branding._branding_cache.clear()
    org_branding._turn_unreachable.clear()
    yield fake
    org_branding._branding_cache.clear()
    org_branding._turn_unreachable.clear()


def _read() -> dict | None:
    return asyncio.run(fetch_turn_brand(bearer_token="tok", org_id=ORG_ID, user_id=USER_ID))


BRAND = {"name": "Acme", "accent": "#d43f1e", "house_style": "swiss"}


def test_fetch_turn_brand_reads_auth_with_the_callers_credential(images, auth):
    assert _read() == BRAND
    # Cached per caller, as the app's own read is.
    _read()
    assert auth.seen == [("/organizations/current/branding/", "tok")]
    # No credential is no org: auth isn't asked.
    assert asyncio.run(fetch_turn_brand(bearer_token="", org_id=ORG_ID, user_id=USER_ID)) is None
    assert len(auth.seen) == 1


def test_auth_not_answering_is_remembered_on_the_turn_path_only(images, auth):
    assert _read() == BRAND
    org_branding._branding_cache.clear()
    auth.reply = MindsHubReply(MindsHubAnswer.UNREACHABLE, status_code=503)
    assert _read() is None
    # The next turn doesn't ask auth again while the miss is fresh ...
    assert _read() is None
    assert len(auth.seen) == 2
    # ... but the app's own read does.
    asyncio.run(org_branding.fetch_auth_branding(bearer_token="tok", org_id=ORG_ID, user_id=USER_ID))
    assert len(auth.seen) == 3


def test_a_turn_serves_the_callers_last_answer_while_auth_is_down(images, auth, monkeypatch):
    assert _read() == BRAND
    # The answer goes stale, and auth stops answering.
    monkeypatch.setattr(org_branding._branding_cache, "fresh", lambda key: None)
    auth.reply = MindsHubReply(MindsHubAnswer.UNREACHABLE, status_code=503)
    assert _read() == BRAND
    assert _read() == BRAND
    assert len(auth.seen) == 2


def test_a_slow_auth_costs_a_turn_at_most_its_budget(images, auth, monkeypatch):
    import time

    monkeypatch.setattr(org_branding, "TURN_BRAND_READ_S", 0.05)
    auth.delay = 1.0
    started = time.monotonic()
    assert _read() is None
    assert time.monotonic() - started < 0.5
    # Remembered: the next turn doesn't wait at all.
    assert _read() is None
    assert len(auth.seen) == 1


def test_fetch_turn_brand_never_raises(monkeypatch):
    async def broken(**_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(org_branding, "fetch_auth_branding", broken)
    assert asyncio.run(fetch_turn_brand(bearer_token="tok", org_id=ORG_ID, user_id=USER_ID)) is None


def _handler(scope: TenantScope, bearer: str = ""):
    from cowork.handlers.responses import ResponsesHandler

    handler = ResponsesHandler.__new__(ResponsesHandler)
    handler.scope = scope
    handler.mindshub_bearer = bearer
    return handler


@pytest.fixture
def turn_brand_reads(monkeypatch):
    from cowork import principal
    from cowork.handlers import responses

    calls = []

    async def fake(**kwargs):
        calls.append(kwargs)
        return {"name": "Acme"}

    monkeypatch.setattr(responses, "fetch_turn_brand", fake)
    monkeypatch.setattr(principal, "get_app_settings", lambda: SimpleNamespace(deployment_kind=None))
    return calls


def test_a_hosted_turn_reads_the_brand_with_the_gateways_credential(turn_brand_reads):
    scope = TenantScope(org_mode=True, org_id=ORG_ID, user_id=USER_ID)
    assert asyncio.run(_handler(scope, "jwt")._turn_brand()) == {"name": "Acme"}
    assert turn_brand_reads == [{"bearer_token": "jwt", "org_id": ORG_ID, "user_id": USER_ID}]


def test_a_hosted_turn_without_a_caller_or_an_org_has_no_brand(turn_brand_reads):
    # A scheduled run: nobody's credential to read with.
    assert asyncio.run(_handler(TenantScope(org_mode=True, org_id=ORG_ID, user_id=USER_ID))._turn_brand()) is None
    assert asyncio.run(_handler(TenantScope(org_mode=True), "jwt")._turn_brand()) is None
    assert turn_brand_reads == []


def test_a_desktop_turn_reads_with_the_credential_the_app_handed_over(turn_brand_reads, monkeypatch):
    from cowork.common.settings import runtime_credential

    monkeypatch.setattr(runtime_credential, "get_minds_credential", lambda: "held")
    # The local server's own Authorization is never forwarded.
    assert asyncio.run(_handler(LOCAL_SCOPE, "local-token")._turn_brand()) == {"name": "Acme"}
    assert turn_brand_reads == [{"bearer_token": "held", "org_id": "", "user_id": ""}]
    monkeypatch.setattr(runtime_credential, "get_minds_credential", lambda: None)
    assert asyncio.run(_handler(LOCAL_SCOPE)._turn_brand()) is None
    assert len(turn_brand_reads) == 1


def test_a_self_hosted_turn_asks_mindshub_nothing(turn_brand_reads, monkeypatch):
    from cowork import principal

    monkeypatch.setattr(principal, "get_app_settings", lambda: SimpleNamespace(deployment_kind="self-hosted"))
    scope = TenantScope(org_mode=True, org_id=ORG_ID, user_id=USER_ID)
    assert asyncio.run(_handler(scope, "jwt")._turn_brand()) is None
    assert turn_brand_reads == []


def test_the_turn_and_the_branding_routes_choose_the_credential_alike():
    from cowork.handlers.responses import ResponsesHandler
    from cowork.principal import hub_credential_for

    assert "select_hub_credential(" in inspect.getsource(hub_credential_for)
    assert "select_hub_credential(" in inspect.getsource(ResponsesHandler._turn_brand)


def test_the_brand_is_read_beside_routing_and_awaited_on_every_turn_path():
    """Started with the turn, beside routing and the ZDR read; awaited by
    the remote producer's request and the in-process harness on the
    streaming and non-streaming paths."""
    from cowork.handlers.responses import ResponsesHandler

    source = inspect.getsource(ResponsesHandler)
    assert source.count("brand=await self._started_turn_brand()") == 3
    assert "self.turn_brand = asyncio.create_task(self._turn_brand())" in inspect.getsource(ResponsesHandler.handle)


def test_a_started_brand_is_awaited_once_read():
    handler = _handler(LOCAL_SCOPE)

    async def run():
        assert await handler._started_turn_brand() is None

        async def brand():
            return {"name": "Acme"}

        handler.turn_brand = asyncio.ensure_future(brand())
        return [await handler._started_turn_brand(), await handler._started_turn_brand()]

    handler.turn_brand = None
    assert asyncio.run(run()) == [{"name": "Acme"}] * 2


# ── the desktop: ChatSessionConfig.brand ─────────────────────────────────────


class _FakeSession:
    async def turn_stream(self, user_input, *, turn_id=None):
        return
        yield  # marks this an async generator


def test_the_harness_hands_the_brand_to_the_session_builder(monkeypatch):
    import cowork.services.artifact_autopublish as autopublish
    import cowork.services.task_objects as task_objects
    from cowork.harnesses.anton_harness import harness

    monkeypatch.setattr(task_objects, "snapshot_artifact_state", lambda *_a, **_k: (set(), {}))
    monkeypatch.setattr(task_objects, "cards_for_slugs", lambda *_a, **_k: [])

    async def _no_autopublish(*_a, **_k):
        return set()

    monkeypatch.setattr(autopublish, "autopublish_project_artifacts", _no_autopublish)
    received = []

    async def _fake_build(self, conversation, **kwargs):
        received.append(kwargs["brand"])
        return harness.BuiltChatSession(session=_FakeSession(), turn_scratch_dir=None, seed_info=None, learns=True)

    monkeypatch.setattr(harness.AntonHarness, "_build_chat_session", _fake_build)
    conversation = SimpleNamespace(id="conv-1", project_id="proj-1", project=SimpleNamespace(path="/tmp", name="tmp"))

    async def _drain(**extra):
        return [
            event
            async for event in harness.AntonHarness().stream_response(
                conversation=conversation, input=[{"type": "text", "text": "hi"}], **extra,
            )
        ]

    asyncio.run(_drain())
    asyncio.run(_drain(brand={"name": "Acme"}))
    assert received == [None, {"name": "Acme"}]


def test_the_session_builder_passes_the_brand_and_an_older_anton_drops_it():
    from anton.core.session import ChatSessionConfig

    from cowork.build_info import supported_kwargs
    from cowork.harnesses.anton_harness import harness

    source = inspect.getsource(harness.AntonHarness._build_turn_session)
    assert "**supported_kwargs(ChatSessionConfig, brand=brand)" in source
    assert "brand=brand" in inspect.getsource(harness.AntonHarness._build_chat_session)
    import dataclasses

    declared = {f.name for f in dataclasses.fields(ChatSessionConfig)}
    expected = {"brand": {"name": "Acme"}} if "brand" in declared else {}
    assert supported_kwargs(ChatSessionConfig, brand={"name": "Acme"}) == expected


# ── the cloud: the request's brand ───────────────────────────────────────────


def _producer_params(monkeypatch, **kwargs) -> dict:
    from cowork.turnqueue import producer

    captured: list[dict] = []

    def capture(params, conversation_id):
        captured.append(params)
        raise RuntimeError("stop here")

    async def noop(*a, **k):
        return None

    async def has(*a, **k):
        return True

    class _Redis:
        async def delete(self, *a):
            return 0

    monkeypatch.setattr(producer, "_fit_request", capture)
    monkeypatch.setattr(producer, "require_product_permission", noop)
    monkeypatch.setattr(producer.product_permissions, "has_product_permission", has)
    monkeypatch.setattr(producer, "get_redis", lambda: _Redis())
    monkeypatch.setattr(producer, "_mint_oauth_block", noop)
    monkeypatch.setattr(producer, "_mint_datasource_block", noop)

    async def run():
        gen = producer.stream_remote_replies(
            conversation_id="c", org_id=ORG_ID, user_id=USER_ID, input_text="hi", model="m",
            llm=producer.TurnLlm(block={"api_key": "k"}, turn_key_id=None, ttl_seconds=1200), **kwargs,
        )
        with pytest.raises(RuntimeError):
            await gen.__anext__()

    asyncio.run(run())
    return captured[0]


def test_the_request_carries_the_brand_only_when_there_is_one(monkeypatch):
    brand = {"name": "Acme", "accent": "#d43f1e", "logo_data_uri": "data:image/png;base64,AAAA"}
    assert _producer_params(monkeypatch, brand=brand)["brand"] == brand
    assert "brand" not in _producer_params(monkeypatch)
    assert "brand" not in _producer_params(monkeypatch, brand={})


def test_the_brands_logo_goes_after_on_demand_skills_and_before_project_memory(monkeypatch):
    from cowork.turnqueue import producer
    from cowork.turnqueue.producer import _fit_request, _request_wire_size

    monkeypatch.setattr(producer, "_REQUEST_BYTES_MARGIN", 0)
    logo = "data:image/png;base64," + "A" * 400
    brand = {"name": "Acme", "accent": "#d43f1e", "logo_data_uri": logo}
    no_logo = {"name": "Acme", "accent": "#d43f1e"}
    memory = {"project": {"rules": "m" * 200}}
    skills = {
        "rule": {"files": {"SKILL.md": "r" * 100}, "always_on": True},
        "alpha": {"files": {"SKILL.md": "a" * 300}},
    }

    def params(**over) -> dict:
        return {"input": "hi", "brand": brand, "memory": memory, "skills": skills, **over}

    def fit(budget: int) -> dict:
        monkeypatch.setattr(producer, "_MAX_REQUEST_BYTES", budget)
        return _fit_request(params(), "conv")

    # Room for all but the on-demand skill: it goes, the logo stays.
    fitted = fit(_request_wire_size(params(skills={"rule": skills["rule"]})))
    assert (list(fitted["skills"]), fitted["brand"], fitted["memory"]) == (["rule"], brand, memory)
    # A byte less: the logo goes, the memory and the rest of the brand stay.
    fitted = fit(_request_wire_size(params(skills={"rule": skills["rule"]})) - 1)
    assert (fitted["brand"], fitted["memory"]) == (no_logo, memory)
    # Room for nothing: the memory and the always-on skill go, the brand's look stays.
    fitted = fit(10)
    assert (fitted["brand"], "memory" in fitted, fitted["skills"]) == (no_logo, False, {})
    # The caller's brand is left as it was.
    assert brand["logo_data_uri"] == logo


def test_dropping_the_logo_is_logged_with_its_conversation_and_sizes(monkeypatch, caplog):
    from cowork.turnqueue import producer
    from cowork.turnqueue.producer import _fit_request, _request_wire_size

    monkeypatch.setattr(producer, "_MAX_REQUEST_BYTES", 100)
    monkeypatch.setattr(producer, "_REQUEST_BYTES_MARGIN", 0)
    params = {"input": "hi", "brand": {"name": "Acme", "logo_data_uri": "data:image/png;base64," + "A" * 400}}
    size = _request_wire_size(params)
    with caplog.at_level(logging.WARNING, logger="cowork.turnqueue.producer"):
        _fit_request(params, "conv-9")
    [dropped] = [r for r in caplog.records if getattr(r, "event", None) == "turn_brand_logo_dropped"]
    assert (dropped.conversation_id, dropped.request_bytes, dropped.cap_bytes, dropped.args) == ("conv-9", size, 100, ())


# ── GET /styles ──────────────────────────────────────────────────────────────


SUMMARY = [
    {"slug": "swiss", "name": "Swiss", "family": "Modernism", "tier": "auto",
     "page_kinds": ["dashboard", "deck"], "one_line": "Grid, scale contrast, one red."},
]


def test_styles_answer_antons_catalog_summary(monkeypatch):
    from cowork.api.v1.endpoints import styles

    monkeypatch.setattr(styles, "style_catalog", lambda: SimpleNamespace(summary=lambda: list(SUMMARY)))
    assert styles.list_styles() == SUMMARY


def test_styles_are_empty_on_an_anton_without_the_catalog(monkeypatch):
    from cowork.api.v1.endpoints import styles

    monkeypatch.setattr(styles, "style_catalog", lambda: None)
    assert styles.list_styles() == []

    def broken():
        raise RuntimeError("bad catalog")

    monkeypatch.setattr(styles, "style_catalog", lambda: SimpleNamespace(summary=broken))
    assert styles.list_styles() == []


def test_styles_on_todays_anton_never_fail():
    from cowork.api.v1.endpoints import styles

    assert isinstance(styles.list_styles(), list)


def test_the_styles_route_is_mounted_for_any_signed_in_caller():
    from fastapi.routing import APIRoute

    from cowork.api.v1.permissions import AuthenticatedInOrgMode
    from cowork.api.v1.route_walker import declared_permissions
    from cowork.server import create_app

    [route] = [
        r for r in create_app().routes if isinstance(r, APIRoute) and r.path == "/api/v1/styles"
    ]
    assert route.methods == {"GET"}
    assert declared_permissions(route) == [AuthenticatedInOrgMode]
