"""Whether ZDR is on for the caller (cowork.services.mindshub_zdr), read from
``zdr_mode`` on their cached entitlements."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from cowork.common.settings.app_settings import get_app_settings
from cowork.common.settings.user_settings import Provider, UserSettings
from cowork.handlers.responses import ResponsesHandler
from cowork.services import mindshub_teams, mindshub_zdr
from cowork.services.mindshub_client import MindsHubAnswer, MindsHubReply
from cowork.services.mindshub_zdr import ZdrState, zdr_on, zdr_on_for, zdr_state, zdr_state_for
from _self_hosted import enable_self_hosted

_BROWSER = {"permitted": True, "enabled": True, "daily_bytes": 1073741824, "disabled_reason": None}


def _entitlements(**fields):
    return {"permissions": ["skills.share_org"], "browser": _BROWSER, **fields}


@pytest.fixture
def mindshub(monkeypatch):
    """MindsHub's entitlements answer; ``reply`` overrides it."""
    state = SimpleNamespace(asked=[], reply=MindsHubReply(MindsHubAnswer.OK, payload=_entitlements(zdr_mode="off")))

    async def reply(path, bearer):
        state.asked.append((path, bearer))
        return state.reply

    mindshub_teams.reset_caches_for_tests()
    monkeypatch.setattr(mindshub_teams, "get_mindshub_reply", reply)
    yield state
    mindshub_teams.reset_caches_for_tests()


def _zdr_on(bearer="jwt-alice"):
    return asyncio.run(zdr_on(bearer_token=bearer, org_id="o", user_id="u"))


@pytest.mark.parametrize(("payload", "on"), [
    (_entitlements(zdr_mode="off"), False),
    (_entitlements(zdr_mode="standard"), True),
    (_entitlements(zdr_mode="strict"), True),
    # An auth build from before zdr_mode: off.
    (_entitlements(), False),
    # A mode that isn't a string can't be read: on.
    (_entitlements(zdr_mode=None), True),
    # auth's outage answer, which can't say: on.
    ({"permissions": [], "browser": None}, True),
])
def test_zdr_follows_the_entitlements_mode(mindshub, payload, on):
    mindshub.reply = MindsHubReply(MindsHubAnswer.OK, payload=payload)

    assert _zdr_on() is on


@pytest.mark.parametrize("reply", [
    MindsHubReply(MindsHubAnswer.UNREACHABLE),
    MindsHubReply(MindsHubAnswer.REFUSED, status_code=401),
    MindsHubReply(MindsHubAnswer.THROTTLED, status_code=429),
])
def test_zdr_counts_as_on_when_entitlements_cant_be_read(mindshub, reply):
    mindshub.reply = reply

    assert _zdr_on() is True


def test_zdr_counts_as_on_without_a_credential(mindshub):
    assert _zdr_on(bearer="") is True
    assert mindshub.asked == []


def test_zdr_shares_the_permissions_read_and_its_cache(mindshub):
    assert _zdr_on() is False
    asyncio.run(mindshub_teams.fetch_mindshub_permissions(bearer_token="jwt-alice", org_id="o", user_id="u"))
    assert _zdr_on() is False

    assert mindshub.asked == [("/entitlements/me/", "jwt-alice")]


def test_an_unreadable_answer_is_kept_only_as_long_as_a_failure(mindshub):
    mindshub.reply = MindsHubReply(MindsHubAnswer.UNREACHABLE)
    assert _zdr_on() is True

    key = mindshub_teams.CallerCacheKey.for_caller(org_id="o", user_id="u", bearer_token="jwt-alice")
    cache = mindshub_teams._permissions_cache
    entry = cache._entries[key]
    assert entry.fresh_until - entry.stored_at == pytest.approx(cache.ttl_fail_s)


@pytest.mark.parametrize(
    ("org_mode", "org_bearer", "turn_key", "expected"),
    [
        (True, "jwt-alice", "turn-key", "jwt-alice"),
        (True, "", "turn-key", "turn-key"),
        (False, "jwt-alice", "turn-key", "turn-key"),
        (False, "", "", "mdb_stored"),
    ],
)
def test_zdr_on_for_asks_with_the_callers_credential(mindshub, monkeypatch, org_mode, org_bearer, turn_key, expected):
    # The web caller's bearer first, else the turn's minted key, else the stored MindsHub key.
    import cowork.common.settings.user_settings as user_settings

    monkeypatch.setattr(user_settings, "provider_api_key_str", lambda _settings, _provider: "mdb_stored")
    scope = SimpleNamespace(org_mode=org_mode, org_id="o", user_id="u")
    asyncio.run(zdr_on_for(scope=scope, settings=None, org_bearer=org_bearer, turn_key=turn_key))
    assert mindshub.asked[-1][1] == expected


@pytest.mark.parametrize(("needs", "read", "expected", "asked"), [
    (False, True, False, False),
    (True, True, True, True),
    (True, False, False, True),
    (True, RuntimeError("auth down"), True, True),
])
@pytest.mark.asyncio
async def test_the_browser_asks_zdr_only_when_jev_would_pick_its_steps(monkeypatch, needs, read, expected, asked):
    from cowork.handlers import jev_route

    monkeypatch.setattr(jev_route, "browser_needs_zdr", lambda settings: needs)
    calls = []

    async def zdr_on_for(**kwargs):
        calls.append(kwargs)
        if isinstance(read, Exception):
            raise read
        return read

    monkeypatch.setattr(mindshub_zdr, "zdr_on_for", zdr_on_for)
    assert await mindshub_zdr.browser_zdr_on(scope=None, settings=None, org_bearer="tok") is expected
    assert bool(calls) is asked


@pytest.mark.parametrize(("reply", "state"), [
    (MindsHubReply(MindsHubAnswer.OK, payload=_entitlements(zdr_mode="off")), ZdrState.OFF),
    (MindsHubReply(MindsHubAnswer.OK, payload=_entitlements(zdr_mode="strict")), ZdrState.ON),
    (MindsHubReply(MindsHubAnswer.OK, payload=_entitlements(zdr_mode=None)), ZdrState.UNKNOWN),
    (MindsHubReply(MindsHubAnswer.OK, payload={"permissions": [], "browser": None}), ZdrState.UNKNOWN),
    (MindsHubReply(MindsHubAnswer.UNREACHABLE), ZdrState.UNKNOWN),
    (MindsHubReply(MindsHubAnswer.REFUSED, status_code=401), ZdrState.UNKNOWN),
])
def test_zdr_state_tells_an_unreadable_answer_from_zdr_on(mindshub, reply, state):
    mindshub.reply = reply

    assert asyncio.run(zdr_state(bearer_token="jwt-alice", org_id="o", user_id="u")) is state


def test_zdr_state_is_unknown_without_a_credential(mindshub):
    assert asyncio.run(zdr_state(bearer_token="", org_id="o", user_id="u")) is ZdrState.UNKNOWN
    assert mindshub.asked == []


def _remember(org_id, state, *, age_s=0.0):
    import time

    mindshub_teams._org_zdr_seen[org_id] = (state, time.monotonic() - age_s)


@pytest.mark.parametrize("known", [ZdrState.OFF, ZdrState.ON])
@pytest.mark.parametrize("bearer", ["jwt-alice", ""])
def test_a_failed_read_falls_back_to_the_orgs_last_answer(mindshub, known, bearer):
    # An auth blip keeps the org's last answer, so a non-ZDR org keeps its features.
    mindshub.reply = MindsHubReply(MindsHubAnswer.UNREACHABLE)
    _remember("o", known)

    assert asyncio.run(zdr_state(bearer_token=bearer, org_id="o", user_id="u")) is known


def test_a_stale_or_other_orgs_answer_is_not_a_fallback(mindshub):
    mindshub.reply = MindsHubReply(MindsHubAnswer.UNREACHABLE)
    _remember("o", ZdrState.OFF, age_s=mindshub_zdr.LAST_ZDR_ANSWER_MAX_AGE_S + 1)
    _remember("other", ZdrState.OFF)

    assert asyncio.run(zdr_state(bearer_token="jwt-alice", org_id="o", user_id="u")) is ZdrState.UNKNOWN


def test_a_read_answer_beats_the_remembered_one(mindshub):
    mindshub.reply = MindsHubReply(MindsHubAnswer.OK, payload=_entitlements(zdr_mode="strict"))
    _remember("o", ZdrState.OFF)

    assert asyncio.run(zdr_state(bearer_token="jwt-alice", org_id="o", user_id="u")) is ZdrState.ON


@pytest.mark.parametrize(("needs", "read", "expected"), [
    (False, ZdrState.ON, ZdrState.OFF),
    (True, ZdrState.ON, ZdrState.ON),
    (True, ZdrState.UNKNOWN, ZdrState.UNKNOWN),
    (True, RuntimeError("auth down"), ZdrState.UNKNOWN),
])
@pytest.mark.asyncio
async def test_the_browsers_zdr_state_marks_a_failed_read_unknown(monkeypatch, needs, read, expected):
    from cowork.handlers import jev_route

    monkeypatch.setattr(jev_route, "browser_needs_zdr", lambda settings: needs)

    async def zdr_state_for(**kwargs):
        if isinstance(read, Exception):
            raise read
        return read

    monkeypatch.setattr(mindshub_zdr, "zdr_state_for", zdr_state_for)
    assert await mindshub_zdr.browser_zdr_state(scope=None, settings=None, org_bearer="tok") is expected


def test_a_blocking_read_is_true_only_for_a_known_on(monkeypatch):
    from cowork.services import mindshub_zdr
    from cowork.services.mindshub_teams import ZdrState

    states = iter([ZdrState.ON, ZdrState.UNKNOWN])

    async def zdr_state_quietly(**_kwargs):
        return next(states)

    monkeypatch.setattr(mindshub_zdr, "zdr_state_quietly", zdr_state_quietly)
    assert mindshub_zdr.zdr_known_on_blocking(bearer_token="k") is True
    assert mindshub_zdr.zdr_known_on_blocking(bearer_token="k") is False
    assert mindshub_zdr.zdr_known_on_blocking(bearer_token="") is False


async def test_a_blocking_read_never_runs_on_the_event_loop(monkeypatch):
    from cowork.services import mindshub_zdr

    async def zdr_state_quietly(**_kwargs):
        raise AssertionError("read on the event loop")

    monkeypatch.setattr(mindshub_zdr, "zdr_state_quietly", zdr_state_quietly)
    assert mindshub_zdr.zdr_known_on_blocking(bearer_token="k") is False


@pytest.fixture
def self_hosted(monkeypatch):
    monkeypatch.delenv("MINDS_URL", raising=False)
    monkeypatch.delenv("AUTH_SERVICE_BASE_URL", raising=False)
    monkeypatch.delenv("COWORK_TURN_AUTH_INTERNAL_BASE_URL", raising=False)
    monkeypatch.delenv("ENV", raising=False)
    monkeypatch.delenv("COWORK_MINDS_AUTH_ORIGIN", raising=False)
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    enable_self_hosted(monkeypatch)
    get_app_settings.cache_clear()
    yield
    get_app_settings.cache_clear()


def _stored_key_read(settings: UserSettings) -> ZdrState:
    scope = SimpleNamespace(org_mode=False, org_id="o", user_id="u")
    return asyncio.run(zdr_state_for(scope=scope, settings=settings))


def test_self_hosted_with_no_role_on_mindshub_never_reads_zdr(mindshub, self_hosted):
    settings = UserSettings(
        minds_api_key="mdb_x",
        openai_base_url="http://llm.internal/v1",
        planning_provider=Provider.OPENAI_COMPATIBLE,
        coding_provider=Provider.OPENAI_COMPATIBLE,
        router_provider=Provider.OPENAI_COMPATIBLE,
    )
    assert _stored_key_read(settings) is ZdrState.UNKNOWN
    assert mindshub.asked == []


@pytest.mark.parametrize("auth_base", ["", "https://auth.hub.example.com"])
@pytest.mark.parametrize("read", ["stored key", "turn"])
def test_self_hosted_with_no_minds_url_never_reads_zdr_for_a_role_stored_as_mindshub(
    mindshub, self_hosted, monkeypatch, auth_base, read
):
    if auth_base:
        monkeypatch.setenv("AUTH_SERVICE_BASE_URL", auth_base)
    settings = UserSettings(minds_api_key="mdb_x", planning_provider=Provider.MINDS_CLOUD)
    if read == "turn":
        state = asyncio.run(ResponsesHandler().zdr_state(None, settings))
    else:
        state = _stored_key_read(settings)
    assert state is ZdrState.UNKNOWN
    assert mindshub.asked == []


def test_the_self_hosted_zdr_gate_needs_minds_url_whatever_the_roles_resolve_to(self_hosted, monkeypatch):
    monkeypatch.setenv("AUTH_SERVICE_BASE_URL", "https://auth.hub.example.com")
    on_mindshub = SimpleNamespace(
        model_fields_set=set(), minds_url="https://api.mindshub.ai/v1", resolved_planning_provider=Provider.MINDS_CLOUD,
        resolved_coding_provider=Provider.MINDS_CLOUD, resolved_router_provider=Provider.MINDS_CLOUD,
    )
    assert mindshub_zdr.self_hosted_skips_zdr(on_mindshub) is True


def test_self_hosted_with_a_role_on_mindshub_reads_zdr(mindshub, self_hosted, monkeypatch):
    monkeypatch.setenv("MINDS_URL", "https://api.mindshub.ai/v1")
    settings = UserSettings(minds_api_key="mdb_x", planning_provider=Provider.MINDS_CLOUD)
    assert _stored_key_read(settings) is ZdrState.OFF
    assert [bearer for _path, bearer in mindshub.asked] == ["mdb_x"]


def test_self_hosted_with_minds_url_elsewhere_never_reads_zdr(mindshub, self_hosted, monkeypatch):
    # The read goes to MindsHub's auth host whatever MINDS_URL says.
    monkeypatch.setenv("MINDS_URL", "https://minds.invalid")
    settings = UserSettings(minds_api_key="mdb_x", planning_provider=Provider.MINDS_CLOUD)
    assert _stored_key_read(settings) is ZdrState.UNKNOWN
    assert mindshub.asked == []


def test_self_hosted_with_minds_url_on_another_mindshub_never_reads_zdr(mindshub, self_hosted, monkeypatch):
    # Without its own auth host the read goes to production's, which a staging key doesn't belong to.
    monkeypatch.setenv("MINDS_URL", "https://api.staging.mindshub.ai/v1")
    settings = UserSettings(minds_api_key="mdb_x", planning_provider=Provider.MINDS_CLOUD)
    assert _stored_key_read(settings) is ZdrState.UNKNOWN
    assert mindshub.asked == []


def test_self_hosted_with_minds_url_on_mindshubs_auth_host_never_reads_zdr(mindshub, self_hosted, monkeypatch):
    # Only MindsHub's API host pairs with its default auth host; the read never goes to MINDS_URL itself.
    monkeypatch.setenv("MINDS_URL", "https://auth.mindshub.ai/v1")
    settings = UserSettings(minds_api_key="mdb_x", planning_provider=Provider.MINDS_CLOUD)
    assert _stored_key_read(settings) is ZdrState.UNKNOWN
    assert mindshub.asked == []


def test_a_self_hosted_turn_with_minds_url_elsewhere_never_reads_zdr(mindshub, self_hosted, monkeypatch):
    monkeypatch.setenv("MINDS_URL", "https://hub.example.com/v1")
    settings = UserSettings(minds_api_key="mdb_x", planning_provider=Provider.MINDS_CLOUD)
    assert asyncio.run(ResponsesHandler().zdr_state(None, settings)) is ZdrState.UNKNOWN
    assert mindshub.asked == []


def test_a_self_hosted_turn_with_a_role_on_mindshub_reads_zdr(mindshub, self_hosted, monkeypatch):
    monkeypatch.setenv("MINDS_URL", "https://api.mindshub.ai/v1")
    settings = UserSettings(minds_api_key="mdb_x", planning_provider=Provider.MINDS_CLOUD)
    assert asyncio.run(ResponsesHandler().zdr_state(None, settings)) is ZdrState.OFF
    assert [bearer for _path, bearer in mindshub.asked] == ["mdb_x"]


def test_self_hosted_with_minds_url_elsewhere_reads_zdr_from_the_operators_auth_host(
    mindshub, self_hosted, monkeypatch
):
    monkeypatch.setenv("MINDS_URL", "https://hub.example.com/v1")
    monkeypatch.setenv("AUTH_SERVICE_BASE_URL", "https://auth.hub.example.com")
    settings = UserSettings(minds_api_key="mdb_x", planning_provider=Provider.MINDS_CLOUD)
    assert _stored_key_read(settings) is ZdrState.OFF
    assert [bearer for _path, bearer in mindshub.asked] == ["mdb_x"]
