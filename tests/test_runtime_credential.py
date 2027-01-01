"""The MindsHub credential the desktop app hands over instead of storing.

The overlay lives in ``SettingService._with_runtime_key``, which every reader of
``get_user_settings()`` goes through, so these tests exercise the resolved
``UserSettings`` rather than the holder alone: that is what the harnesses, the
publish path and the readiness gate actually read.
"""

import pytest
from fastapi.testclient import TestClient

from cowork.common.settings import runtime_credential
from cowork.common.settings.app_settings import get_app_settings

_CREDENTIAL_KEYS = (
    "minds_api_key",
    "anthropic_api_key",
    "openai_api_key",
    "gemini_api_key",
    "openai_compatible_api_key",
)


@pytest.fixture(autouse=True)
def clear_hand_over():
    """The holder is a module global, so a value left behind would change every
    later test's idea of whether MindsHub is configured."""
    runtime_credential.clear_minds_credential()
    yield
    runtime_credential.clear_minds_credential()


@pytest.fixture
def session():
    from cowork.db.session import get_open_session

    db = get_open_session()
    try:
        yield db
    finally:
        db.close()


def _clear_rows(session, *keys: str) -> None:
    from cowork.services.settings import SettingService

    service = SettingService(session)
    for key in keys:
        try:
            service.delete_setting(key)
        except ValueError:
            pass


@pytest.fixture
def no_stored_credentials(session):
    _clear_rows(session, *_CREDENTIAL_KEYS)
    yield
    _clear_rows(session, *_CREDENTIAL_KEYS)


def _loaded(session):
    from cowork.services.settings import SettingService

    return SettingService(session).load()


def _minds_key(session) -> str | None:
    value = _loaded(session).minds_api_key
    return value.get_secret_value() if value is not None else None


def test_hand_over_beats_a_stored_row(session, no_stored_credentials):
    # An install upgrading from a build that persisted its key still has that
    # row until the migration clears it. The live credential has to win, or the
    # first turn after the upgrade spends a key the app no longer manages.
    from cowork.services.settings import SettingService

    SettingService(session).upsert_setting("minds_api_key", "mdb_stored")
    runtime_credential.set_minds_credential("handed-over-token")

    assert _minds_key(session) == "handed-over-token"


def test_stored_row_answers_when_nothing_was_handed_over(session, no_stored_credentials):
    from cowork.services.settings import SettingService

    SettingService(session).upsert_setting("minds_api_key", "mdb_stored")

    assert _minds_key(session) == "mdb_stored"


def test_clearing_falls_back_to_the_stored_row(session, no_stored_credentials):
    from cowork.services.settings import SettingService

    SettingService(session).upsert_setting("minds_api_key", "mdb_stored")
    runtime_credential.set_minds_credential("handed-over-token")
    runtime_credential.clear_minds_credential()

    assert _minds_key(session) == "mdb_stored"


def test_a_blank_hand_over_clears_rather_than_storing_empty(session, no_stored_credentials):
    # Matches how _raw_data already treats a blank stored credential: no
    # credential, so the provider reads as unconfigured rather than configured
    # with something that cannot work.
    runtime_credential.set_minds_credential("handed-over-token")
    runtime_credential.set_minds_credential("")

    assert runtime_credential.get_minds_credential() is None
    assert _minds_key(session) is None


def test_the_hand_over_alone_makes_the_app_configured(session, no_stored_credentials):
    # config_status is what /health reports as config_ready, which decides
    # whether a launch lands on the app or on onboarding. With nothing stored,
    # the hand-over is the only thing that can answer.
    assert _loaded(session).config_status["config_ready"] is False

    runtime_credential.set_minds_credential("handed-over-token")

    status = _loaded(session).config_status
    assert status["config_ready"] is True
    assert status["config_error"] is None


def test_the_route_hands_over_and_clears():
    from cowork.server import create_app

    # No context manager: entering one runs the lifespan, which migrates the DB
    # the conftest already built from the models. Every TestClient in this
    # suite is built the same way.
    client = TestClient(create_app(), client=("127.0.0.1", 40000))

    response = client.put("/api/v1/runtime-credential/minds", json={"value": "from-the-route"})
    assert response.status_code == 200
    assert runtime_credential.get_minds_credential() == "from-the-route"

    response = client.put("/api/v1/runtime-credential/minds", json={"value": ""})
    assert response.status_code == 200
    assert runtime_credential.get_minds_credential() is None


def test_every_push_that_sets_a_credential_sends_the_build_turns_due(monkeypatch):
    """A Codex writer's plan go waits for the key a push carries (cowork.factory.engine_plan_go), so every push
    that sets a credential runs the sweep after its response, an API key that replaces a sign-in included.
    Sign-out runs none."""
    from cowork.api.v1.endpoints import runtime_credential as credential_endpoint
    from cowork.server import create_app

    sweeps = []
    monkeypatch.setattr(credential_endpoint, "_send_due_build_turns",
                        lambda: sweeps.append(runtime_credential.get_minds_credential()))
    # A key that replaces a sign-in revokes the sign-in's turn keys at MindsHub.
    monkeypatch.setattr(credential_endpoint, "revoke_all_inference_keys", lambda _token: None)
    client = TestClient(create_app(), client=("127.0.0.1", 40000))

    for value in ("signed-in", "mdb_manual", ""):
        assert client.put("/api/v1/runtime-credential/minds", json={"value": value}).status_code == 200
    assert sweeps == ["signed-in", "mdb_manual"]


def test_the_route_refuses_a_caller_that_is_not_loopback():
    # The route accepts a bearer token, so a network-exposed deployment must
    # not let a remote peer choose which credential the agent spends.
    from cowork.server import create_app

    client = TestClient(create_app(), client=("10.1.2.3", 40000))
    response = client.put("/api/v1/runtime-credential/minds", json={"value": "from-elsewhere"})

    assert response.status_code == 403
    assert runtime_credential.get_minds_credential() is None


def test_org_mode_ignores_a_hand_over(monkeypatch):
    # An org pod is handed a per-turn credential and never a stored one, so a
    # value accepted here would be one tenant's credential answering for every
    # tenant. The route guard refuses first; this is the layer under it.
    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    get_app_settings.cache_clear()
    try:
        runtime_credential.set_minds_credential("handed-over-token")
        assert runtime_credential.get_minds_credential() is None
    finally:
        get_app_settings.cache_clear()


# ── the desktop app's own browser ──────────────────────────────────────────

_LAUNCH_KEY = "Ab3_-" + "x" * 38


@pytest.fixture
def no_browser_host():
    runtime_credential.clear_browser_host()
    yield
    runtime_credential.clear_browser_host()


def _loopback_client() -> TestClient:
    from cowork.server import create_app

    return TestClient(create_app(), client=("127.0.0.1", 40000))


def test_the_browser_route_holds_and_clears(no_browser_host):
    client = _loopback_client()

    response = client.put(
        "/api/v1/runtime-credential/browser", json={"url": "http://127.0.0.1:51234", "token": _LAUNCH_KEY},
    )
    assert response.status_code == 200 and response.json() == {"ok": True}
    held = runtime_credential.get_browser_host()
    assert (held.url, held.token.get_secret_value()) == ("http://127.0.0.1:51234", _LAUNCH_KEY)

    response = client.put("/api/v1/runtime-credential/browser", json={"url": "", "token": ""})
    assert response.status_code == 200
    assert runtime_credential.get_browser_host() is None


@pytest.mark.parametrize("body", [
    {"url": "http://localhost:51234", "token": _LAUNCH_KEY},
    {"url": "http://127.0.0.1", "token": _LAUNCH_KEY},
    {"url": "http://127.0.0.1:0", "token": _LAUNCH_KEY},
    {"url": "http://127.0.0.1:05123", "token": _LAUNCH_KEY},
    {"url": "http://127.0.0.1:70000", "token": _LAUNCH_KEY},
    {"url": "https://127.0.0.1:51234", "token": _LAUNCH_KEY},
    {"url": "http://127.0.0.1:51234/", "token": _LAUNCH_KEY},
    {"url": "http://10.0.0.5:51234", "token": _LAUNCH_KEY},
    {"url": "http://127.0.0.1:51234", "token": _LAUNCH_KEY[:-1]},
    {"url": "http://127.0.0.1:51234", "token": _LAUNCH_KEY[:-1] + "="},
    {"url": "http://127.0.0.1:51234", "token": ""},
    {"url": "", "token": _LAUNCH_KEY},
    {"url": "http://127.0.0.1:51234", "token": _LAUNCH_KEY, "extra": "x"},
])
def test_the_browser_route_refuses_a_malformed_body_without_echoing_the_key(no_browser_host, body):
    response = _loopback_client().put("/api/v1/runtime-credential/browser", json=body)

    assert response.status_code == 422
    assert _LAUNCH_KEY[:-1] not in response.text
    assert runtime_credential.get_browser_host() is None


def test_the_browser_route_refuses_a_caller_that_is_not_loopback(no_browser_host):
    # A remote peer must never choose which browser the agent drives.
    from cowork.server import create_app

    client = TestClient(create_app(), client=("10.1.2.3", 40000))
    response = client.put(
        "/api/v1/runtime-credential/browser", json={"url": "http://127.0.0.1:51234", "token": _LAUNCH_KEY},
    )

    assert response.status_code == 403
    assert runtime_credential.get_browser_host() is None


def test_the_browser_route_is_refused_in_org_mode(no_browser_host, org_deployment):
    # A signed-in member on loopback still reaches only the desktop-only refusal.
    response = _loopback_client().put(
        "/api/v1/runtime-credential/browser",
        json={"url": "http://127.0.0.1:51234", "token": _LAUNCH_KEY},
        headers={
            "X-User-Id": "11111111-1111-4111-8111-111111111111",
            "X-Organization-Id": "6ba7b810-9dad-11d1-80b4-00c04fd430c8",
        },
    )

    assert response.status_code == 403
    assert runtime_credential.get_browser_host() is None


def test_the_browser_holder_refuses_wherever_people_share_the_process(no_browser_host, monkeypatch):
    """Org tenancy and a deployment that trusts identity headers serve several
    people: a browser set there would answer every person's turn. The route
    guard refuses org mode first; this is the layer under it, and the only
    layer for identity headers, where the hand-over is a quiet no-op."""
    host = runtime_credential.LocalBrowserHost(url="http://127.0.0.1:51234", token=_LAUNCH_KEY)
    for env in ({"COWORK_TENANCY_MODE": "org"}, {"COWORK_TRUST_IDENTITY_HEADERS": "true"}):
        with monkeypatch.context() as patch:
            for name, value in env.items():
                patch.setenv(name, value)
            get_app_settings.cache_clear()
            try:
                runtime_credential.set_browser_host(host)
                assert runtime_credential.get_browser_host() is None, env
            finally:
                get_app_settings.cache_clear()
        # Nothing was stored, so nothing appears once the process is single-person.
        assert runtime_credential.get_browser_host() is None, env
        # Held before, it is still not served there.
        runtime_credential.set_browser_host(host)
        with monkeypatch.context() as patch:
            for name, value in env.items():
                patch.setenv(name, value)
            get_app_settings.cache_clear()
            try:
                assert runtime_credential.get_browser_host() is None, env
            finally:
                get_app_settings.cache_clear()
        runtime_credential.clear_browser_host()


# ── which organization the held credential acts in ─────────────────────────


@pytest.fixture
def entitlements(monkeypatch):
    """MindsHub's entitlements answer, per credential."""
    from types import SimpleNamespace

    from cowork.services import mindshub_teams
    from cowork.services.mindshub_client import MindsHubAnswer, MindsHubReply

    state = SimpleNamespace(asked=[], replies={})

    async def reply(path, bearer):
        state.asked.append((path, bearer))
        return state.replies.get(bearer, MindsHubReply(MindsHubAnswer.UNREACHABLE))

    mindshub_teams.reset_caches_for_tests()
    monkeypatch.setattr(mindshub_teams, "get_mindshub_reply", reply)
    yield state
    mindshub_teams.reset_caches_for_tests()


def _answer_for(organization_id):
    from cowork.services.mindshub_client import MindsHubAnswer, MindsHubReply

    browser = {"enabled": True, "daily_bytes": 1, "disabled_reason": None}
    if organization_id is not None:
        browser["organization_id"] = organization_id
    return MindsHubReply(MindsHubAnswer.OK, payload={"permissions": ["browser.use"], "browser": browser})


def _organization(client) -> tuple[int, dict]:
    response = client.get("/api/v1/runtime-credential/minds/organization")
    return response.status_code, response.json()


def test_the_organization_is_the_held_keys_own(entitlements):
    # A key the person pasted can belong to another organization than the one
    # they are signed in to. The answer is MindsHub's for the credential the
    # app handed over, which is the key when there is one.
    runtime_credential.set_minds_credential("mdb_key_of_org_b")
    entitlements.replies["mdb_key_of_org_b"] = _answer_for("org-b")

    assert _organization(_loopback_client()) == (200, {"organizationId": "org-b"})
    assert entitlements.asked == [("/entitlements/me/", "mdb_key_of_org_b")]


def test_no_held_credential_has_no_organization_and_asks_nothing(entitlements):
    assert _organization(_loopback_client()) == (200, {"organizationId": None})
    assert entitlements.asked == []


@pytest.mark.parametrize("reply", ["unreachable", "refused", "no_block", "no_id"])
def test_an_answer_that_names_no_organization_is_none(entitlements, reply):
    from cowork.services.mindshub_client import MindsHubAnswer, MindsHubReply

    runtime_credential.set_minds_credential("mdb_key")
    entitlements.replies["mdb_key"] = {
        "unreachable": MindsHubReply(MindsHubAnswer.UNREACHABLE),
        "refused": MindsHubReply(MindsHubAnswer.REFUSED, status_code=401),
        "no_block": MindsHubReply(MindsHubAnswer.OK, payload={"permissions": []}),
        "no_id": _answer_for(None),
    }[reply]

    assert _organization(_loopback_client()) == (200, {"organizationId": None})


def test_the_organization_read_refuses_a_caller_that_is_not_loopback(entitlements):
    from cowork.server import create_app

    runtime_credential.set_minds_credential("mdb_key")
    client = TestClient(create_app(), client=("10.1.2.3", 40000))

    assert client.get("/api/v1/runtime-credential/minds/organization").status_code == 403
    assert entitlements.asked == []
