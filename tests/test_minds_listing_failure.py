"""A failed MindsHub model listing leaves the picker on the stored catalog.

``fetch_minds_models`` has a hard total budget and answers an empty listing on
any failure: a timeout, an error status, or a body it cannot read. Before this,
``recommended_models`` then answered ``minds-cloud: []``, so a signed-in member
was told to connect a provider. It now lists the availability maps the last
good listing stored, in their order and with their locks, and writes nothing.
Its ``mindsCatalog`` key says which list it served, so the app can keep
retrying a stored one. Each failed fetch also logs one WARNING that the JSON
console prints, and a stored URL it cannot parse never turns that into a 500.

These drive the real endpoint, the real ``fetch_minds_models`` behind a fake
transport, and the real settings service on a private in-memory database.
"""
from __future__ import annotations

import asyncio
import json
import logging
from urllib.parse import urlparse

import httpx
import pytest
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine, select

from cowork.api.v1.endpoints import settings as ep
from cowork.common.settings.app_settings import IMAGE_MODEL_DEFAULT, MINDS_FREE_MODEL
from cowork.db.scoped import LOCAL_SCOPE, TenantScope
from cowork.services import providers
from cowork.services.settings import SettingService
from _fakes import FakeRequest, units_on_engine
from _logging_assertions import assert_log_fields

AIR = MINDS_FREE_MODEL
FLARE = IMAGE_MODEL_DEFAULT
SUNBURST = "gpt-image-2.6-sunburst"
MEMBER = TenantScope(org_mode=True, org_id="org-listing-failure", user_id="u-member")
# What the last good listing stored, in a catalog order that is neither
# alphabetical nor free-model first, with a wallet lock on `opus`.
STORED_CHAT = {"sonnet": True, "opus": False, AIR: True}
STORED_IMAGES = {SUNBURST: False, FLARE: True}
STORED_ROLES = {"planning": "sonnet", "coding": AIR, "router": AIR}
# A custom openai-compatible endpoint the fake answers on its own.
CUSTOM_BASE = "https://byo-llm.example/v1"
# A stored URL with a stray `[`: urlparse's `.hostname` raises ValueError on it.
BRACKET_TYPO = "https://[llm.example/v1"
_BAD_JSON = object()


class _Resp:
    def __init__(self, *, status_code, body):
        self.status_code = status_code
        self._body = body

    def json(self):
        if self._body is _BAD_JSON:
            raise json.JSONDecodeError("Expecting value", "<html>", 0)
        return self._body


def _gateway(
    *, monkeypatch, status_code=200, chat=(), images=(), body=None, hang=False, error=None, custom=()
) -> list[str]:
    """Answer every listing fetch from a fake MindsHub; returns the URLs it was asked.

    ``hang`` holds each request past a 0.05 s total budget. ``body`` replaces
    the ``{"data": [...]}`` answer. ``error`` is raised for every request, as
    httpx raises a transport error. ``CUSTOM_BASE`` answers ``custom`` with a 200.
    """
    asked: list[str] = []

    class _Client:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url, headers=None):
            asked.append(url)
            if error is not None:
                raise error
            if url.startswith(f"{CUSTOM_BASE}/"):
                return _Resp(status_code=200, body={"data": list(custom)})
            if hang:
                await asyncio.sleep(5)
            rows = images if "?kind=image" in url else chat
            return _Resp(status_code=status_code, body={"data": list(rows)} if body is None else body)

    monkeypatch.setattr(providers.httpx, "AsyncClient", _Client)
    if hang:
        monkeypatch.setattr(providers, "_MINDS_MODELS_TIMEOUT_S", 0.05)
    return asked


# The two failures production sees: the listing outlasts the budget, or answers 5xx.
FAILURES = {
    "timeout": ({"hang": True}, {"reason": "request_error", "error_type": "TimeoutError"}),
    "server_error": ({"status_code": 503}, {"reason": "http_error", "status_code": 503}),
}


@pytest.fixture(autouse=True)
def empty_listing_cache():
    providers._minds_models_cache.clear()
    yield
    providers._minds_models_cache.clear()


@pytest.fixture()
def session(monkeypatch):
    import cowork.models.setting  # noqa: F401

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    SQLModel.metadata.create_all(engine)
    units_on_engine(monkeypatch, engine)
    with Session(engine) as s:
        yield s


def _store(*, session, scope, **values: str) -> None:
    service = SettingService(session, scope)
    for key, value in values.items():
        service.upsert_setting(key, value)


def _store_last_good_listing(*, session, scope) -> None:
    _store(
        session=session, scope=scope,
        minds_model_enabled=json.dumps(STORED_CHAT),
        minds_image_model_enabled=json.dumps(STORED_IMAGES),
        minds_role_defaults=json.dumps(STORED_ROLES),
    )


def _rows(*, session) -> list[tuple]:
    """Every settings row, as stored: key, value, scope, owner and last change."""
    from cowork.models.setting import Setting

    session.expire_all()
    return sorted(
        (r.key, r.value, r.scope, r.org_id, r.user_id, str(r.modified_at))
        for r in session.exec(select(Setting))
    )


def _open_member_picker() -> dict:
    return asyncio.run(ep.recommended_models(FakeRequest({"Authorization": "Bearer jwt-member"}), MEMBER))


def _open_desktop_picker() -> dict:
    return asyncio.run(ep.recommended_models(FakeRequest(), LOCAL_SCOPE))


def _store_desktop_key(*, session, minds_url: str = "https://api.mindshub.ai") -> None:
    _store(
        session=session, scope=LOCAL_SCOPE,
        minds_api_key="mdb_desktop", minds_url=minds_url,
        planning_provider="minds_cloud", coding_provider="minds_cloud",
    )


def _store_custom_card(*, session, base_url: str) -> None:
    _store(
        session=session, scope=LOCAL_SCOPE,
        providers_json=json.dumps([{"type": "openai-compatible", "baseUrl": base_url, "apiKey": "***"}]),
        openai_api_key="sk-custom",
    )


def _warnings(*, caplog) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.name == providers.logger.name and r.levelno == logging.WARNING]


def _fetch_failures(*, caplog) -> list[logging.LogRecord]:
    """Every ``model_listing_fetch_failed`` record, at any level."""
    return [
        r for r in caplog.records
        if r.name == providers.logger.name and getattr(r, "event", None) == "model_listing_fetch_failed"
    ]


def _org_catalog_host() -> str | None:
    return urlparse(providers.minds_chat_base_url(providers._org_catalog_url())).hostname


# ── The endpoint, in org mode ─────────────────────────────────────────


@pytest.mark.parametrize("failure", FAILURES)
def test_a_failed_listing_lists_the_stored_models_with_their_locks(
    session, monkeypatch, caplog, org_deployment, failure
):
    answer, cause = FAILURES[failure]
    _store_last_good_listing(session=session, scope=MEMBER)
    # This member's model rules restrict `sonnet`; the org map leaves it enabled.
    _store(session=session, scope=MEMBER, minds_model_restricted=json.dumps(["sonnet"]))
    before = _rows(session=session)
    _gateway(monkeypatch=monkeypatch, **answer)
    caplog.set_level(logging.WARNING, logger=providers.logger.name)

    payload = _open_member_picker()

    assert payload["recommendedModels"]["minds-cloud"] == ["sonnet", "opus", AIR]
    assert payload["imageModels"] == [SUNBURST, FLARE]
    assert payload["modelEnabled"] == {"sonnet": False, "opus": False, AIR: True, SUNBURST: False, FLARE: True}
    # The restriction keeps its own reason, so it reads "Restricted" and offers
    # no credits; the wallet lock on `opus` has no reason, as a listing gives it.
    assert payload["modelDisabledReasons"] == {"sonnet": "model_restricted"}
    # The pair reads the same stored maps: the declared planning default is
    # restricted for this member, so it starts on the free model.
    assert payload["recommendedPair"]["minds-cloud"] == [AIR, AIR, AIR]
    assert payload["imageModelDefault"] == FLARE
    assert payload["mindsCatalog"] == "stored"
    assert _rows(session=session) == before
    (warning,) = _warnings(caplog=caplog)
    assert {key: getattr(warning, key) for key in cause} == cause
    assert warning.host == _org_catalog_host()


def test_a_failed_listing_keeps_the_zdr_reason_for_a_stored_zdr_block(session, monkeypatch, org_deployment):
    # `opus` is stored locked and ZDR-blocked; `sonnet` is restricted and ZDR-blocked, and the rule wins.
    _store_last_good_listing(session=session, scope=MEMBER)
    _store(
        session=session, scope=MEMBER,
        minds_model_restricted=json.dumps(["sonnet"]),
        minds_model_zdr_blocked=json.dumps(["opus", "sonnet"]),
    )
    _gateway(monkeypatch=monkeypatch, **FAILURES["server_error"][0])

    payload = _open_member_picker()

    assert payload["mindsCatalog"] == "stored"
    assert payload["modelDisabledReasons"] == {"sonnet": "model_restricted", "opus": "zdr_restricted"}


def test_a_failed_listing_with_nothing_stored_lists_nothing(session, monkeypatch, org_deployment):
    _gateway(monkeypatch=monkeypatch, status_code=503)

    payload = _open_member_picker()

    assert payload["recommendedModels"]["minds-cloud"] == []
    assert payload["imageModels"] == []
    assert payload["modelEnabled"] == {}
    assert "mindsCatalog" not in payload


def test_no_listing_to_ask_leaves_the_catalog_marker_out(session, monkeypatch):
    # A desktop with no MindsHub key runs no listing, whatever is stored.
    _store_last_good_listing(session=session, scope=LOCAL_SCOPE)
    asked = _gateway(monkeypatch=monkeypatch, chat=[{"id": AIR, "enabled": True}])

    payload = _open_desktop_picker()

    assert asked == []
    assert payload["recommendedModels"]["minds-cloud"] == []
    assert "mindsCatalog" not in payload


def test_a_healthy_listing_is_served_as_listed(session, monkeypatch, caplog, org_deployment):
    # A stored map that disagrees with the listing, so serving it would show.
    _store(session=session, scope=MEMBER, minds_model_enabled=json.dumps({"retired": True, "sonnet": False}))
    _gateway(
        monkeypatch=monkeypatch,
        chat=[
            {"id": AIR, "enabled": True, "label": "MindsHub Air"},
            {"id": "opus", "enabled": False, "label": "Claude Opus", "disabled_reason": "wallet_empty"},
        ],
        images=[{"id": FLARE, "kind": "image", "enabled": True}],
    )
    caplog.set_level(logging.WARNING, logger=providers.logger.name)

    payload = _open_member_picker()

    assert payload["recommendedModels"]["minds-cloud"] == [AIR, "opus"]
    assert payload["imageModels"] == [FLARE]
    assert payload["modelEnabled"] == {AIR: True, "opus": False, FLARE: True}
    assert payload["modelLabels"] == {AIR: "MindsHub Air", "opus": "Claude Opus"}
    assert payload["modelDisabledReasons"] == {"opus": "wallet_empty"}
    assert payload["mindsCatalog"] == "live"
    assert _warnings(caplog=caplog) == []


def test_a_cached_failure_logs_nothing_and_still_lists_the_stored_models(
    session, monkeypatch, caplog, org_deployment
):
    _store_last_good_listing(session=session, scope=MEMBER)
    asked = _gateway(monkeypatch=monkeypatch, status_code=503)
    caplog.set_level(logging.WARNING, logger=providers.logger.name)

    _open_member_picker()
    fetched = len(asked)
    again = _open_member_picker()

    assert len(asked) == fetched, "the second open must be served the cached failure"
    assert again["recommendedModels"]["minds-cloud"] == list(STORED_CHAT)
    assert len(_warnings(caplog=caplog)) == 1


# ── The endpoint, on the desktop ──────────────────────────────────────


@pytest.mark.parametrize("failure", FAILURES)
def test_a_desktop_failed_listing_lists_the_stored_models(session, monkeypatch, failure):
    answer, _ = FAILURES[failure]
    _store_desktop_key(session=session)
    # The last good listing runs through the endpoint, so the stored rows are
    # the ones the desktop itself writes: an admin restricts `sonnet` and the
    # wallet locks `opus`.
    _gateway(
        monkeypatch=monkeypatch,
        chat=[
            {"id": "sonnet", "enabled": False, "disabled_reason": "model_restricted", "default_for": ["planning"]},
            {"id": "opus", "enabled": False, "disabled_reason": "wallet_empty"},
            {"id": AIR, "enabled": True, "default_for": ["coding", "router"]},
        ],
        images=[
            {"id": SUNBURST, "kind": "image", "enabled": False},
            {"id": FLARE, "kind": "image", "enabled": True},
        ],
    )
    assert _open_desktop_picker()["mindsCatalog"] == "live"
    providers._minds_models_cache.clear()
    before = _rows(session=session)
    _gateway(monkeypatch=monkeypatch, **answer)

    payload = _open_desktop_picker()

    assert payload["recommendedModels"]["minds-cloud"] == ["sonnet", "opus", AIR]
    assert payload["imageModels"] == [SUNBURST, FLARE]
    assert payload["modelEnabled"] == {"sonnet": False, "opus": False, AIR: True, SUNBURST: False, FLARE: True}
    # The admin's rule keeps its reason, so the picker offers no credits for it.
    assert payload["modelDisabledReasons"] == {"sonnet": "model_restricted"}
    assert payload["recommendedPair"]["minds-cloud"] == [AIR, AIR, AIR]
    assert payload["mindsCatalog"] == "stored"
    assert _rows(session=session) == before


def test_a_custom_endpoint_does_not_describe_a_stored_minds_model(session, monkeypatch):
    # The stored ids carry no label or effort levels. A custom endpoint that
    # serves the same id describes its own model, not MindsHub's.
    _store_desktop_key(session=session)
    _store_last_good_listing(session=session, scope=LOCAL_SCOPE)
    _store_custom_card(session=session, base_url=CUSTOM_BASE)
    _gateway(
        monkeypatch=monkeypatch,
        status_code=503,
        custom=[
            {"id": "sonnet", "label": "Some Other Sonnet", "reasoning_efforts": ["none"], "enabled": False},
            {"id": "local-llama", "label": "Local Llama", "reasoning_efforts": ["low", "high"]},
        ],
    )

    payload = _open_desktop_picker()

    assert payload["mindsCatalog"] == "stored"
    assert "sonnet" not in payload["modelLabels"]
    assert "sonnet" not in payload["modelEfforts"]
    # The stored lock state wins, as the first writer.
    assert payload["modelEnabled"]["sonnet"] is True
    # The custom endpoint still describes the ids MindsHub never listed.
    assert payload["modelLabels"]["local-llama"] == "Local Llama"
    assert payload["modelEfforts"]["local-llama"] == {"efforts": ["low", "high"]}
    assert payload["recommendedModels"]["openai-compatible"] == ["sonnet", "local-llama"]


# ── A stored URL that cannot be parsed ────────────────────────────────


def test_a_custom_endpoint_url_with_a_stray_bracket_still_answers(session, monkeypatch, caplog):
    # Nothing validates a provider card's baseUrl. httpx sends the request and
    # fails to resolve the host; the log line must not raise on it.
    _store_custom_card(session=session, base_url=BRACKET_TYPO)
    _gateway(monkeypatch=monkeypatch, error=httpx.ConnectError("nodename nor servname provided"))
    caplog.set_level(logging.DEBUG, logger=providers.logger.name)

    payload = _open_desktop_picker()

    assert payload["recommendedModels"]["openai-compatible"] == []
    (logged,) = _fetch_failures(caplog=caplog)
    assert (logged.levelno, logged.reason, logged.error_type, logged.host) == (
        logging.DEBUG, "request_error", "ConnectError", None
    )


def test_a_desktop_minds_url_with_a_stray_bracket_still_answers(session, monkeypatch, caplog):
    _store_desktop_key(session=session, minds_url="https://[llm.example")
    _gateway(monkeypatch=monkeypatch, error=httpx.ConnectError("nodename nor servname provided"))
    caplog.set_level(logging.DEBUG, logger=providers.logger.name)

    payload = _open_desktop_picker()

    assert payload["recommendedModels"]["minds-cloud"] == []
    assert "mindsCatalog" not in payload
    (logged,) = _fetch_failures(caplog=caplog)
    assert (logged.levelno, logged.reason, logged.error_type, logged.host) == (
        logging.WARNING, "request_error", "ConnectError", None
    )


# ── The failure log ───────────────────────────────────────────────────


@pytest.mark.parametrize(
    "answer, cause",
    [
        *FAILURES.values(),
        # An error status is read before the body: an HTML error page logs its status.
        ({"status_code": 503, "body": _BAD_JSON}, {"reason": "http_error", "status_code": 503}),
        ({"body": _BAD_JSON}, {"reason": "unexpected_body", "error_type": None}),
        ({"body": {"data": "not rows"}}, {"reason": "unexpected_body"}),
        ({}, {"reason": "no_chat_models", "status_code": None}),
        ({"chat": [{"id": "text-embedding-3-small", "kind": "embedding"}]}, {"reason": "no_chat_models"}),
    ],
    ids=[*FAILURES, "html_error_page", "bad_json", "unexpected_body", "no_rows", "embedding_rows_only"],
)
def test_each_failed_fetch_logs_one_warning_and_a_cached_failure_none(monkeypatch, caplog, answer, cause):
    _gateway(monkeypatch=monkeypatch, **answer)
    caplog.set_level(logging.WARNING, logger=providers.logger.name)

    asyncio.run(providers.fetch_minds_models("https://api.mindshub.ai", "mdb_test", mindshub=True))
    asyncio.run(providers.fetch_minds_models("https://api.mindshub.ai", "mdb_test", mindshub=True))

    (warning,) = _warnings(caplog=caplog)
    assert warning.getMessage() == "Model listing fetch failed"
    assert warning.event == "model_listing_fetch_failed"
    assert {key: getattr(warning, key) for key in cause} == cause
    assert warning.host == "api.mindshub.ai"
    assert isinstance(warning.duration_ms, int)


def test_a_listing_with_no_chat_model_still_hands_back_its_image_models(monkeypatch, caplog):
    _gateway(monkeypatch=monkeypatch, images=[{"id": FLARE, "kind": "image", "enabled": True}])
    caplog.set_level(logging.WARNING, logger=providers.logger.name)

    listing = asyncio.run(providers.fetch_minds_models("https://api.mindshub.ai", "mdb_test", mindshub=True))

    assert listing.ids is None
    assert listing.image_models == {FLARE: True}
    (warning,) = _warnings(caplog=caplog)
    assert warning.reason == "no_chat_models"


def test_a_custom_endpoint_that_lists_no_model_logs_nothing(monkeypatch, caplog):
    # Only MindsHub's empty answer is a failure: the picker takes a typed id here.
    _gateway(monkeypatch=monkeypatch, custom=[])
    caplog.set_level(logging.DEBUG, logger=providers.logger.name)

    listing = asyncio.run(providers.fetch_minds_models(CUSTOM_BASE, "sk-test"))

    assert listing.ids is None
    assert _fetch_failures(caplog=caplog) == []


def test_a_custom_endpoints_failed_fetch_logs_below_warning(monkeypatch, caplog):
    # A server that lists no models is expected there: the picker takes a typed id.
    _gateway(monkeypatch=monkeypatch, status_code=404)
    caplog.set_level(logging.DEBUG, logger=providers.logger.name)

    asyncio.run(providers.fetch_minds_models("https://llm.example/v1", "sk-test"))

    logged = [r for r in caplog.records if r.name == providers.logger.name and r.levelno >= logging.DEBUG]
    assert [(r.levelno, r.event, r.status_code) for r in logged] == [
        (logging.DEBUG, "model_listing_fetch_failed", 404)
    ]


def test_the_console_prints_the_failure_fields_and_no_credential(monkeypatch, owned_logger):
    logged = owned_logger(providers.logger.name, level=logging.WARNING)
    _gateway(monkeypatch=monkeypatch, status_code=503)

    asyncio.run(
        providers.fetch_minds_models("https://ops:url-secret@api.mindshub.ai", "mdb_token_secret", mindshub=True)
    )

    output = logged.output()
    assert_log_fields(
        output,
        log_level="WARNING",
        message="Model listing fetch failed",
        event="model_listing_fetch_failed",
        operation="fetch_minds_models",
        reason="http_error",
        status_code=503,
        host="api.mindshub.ai",
    )
    assert isinstance(json.loads(output.splitlines()[0])["duration_ms"], int)
    assert "url-secret" not in output and "mdb_token_secret" not in output
