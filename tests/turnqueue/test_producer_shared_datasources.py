"""Connections another member shared, on a hosted turn: the mark, the retry when
access moves during setup, and what the turn leaves for a scheduled run's report."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from cowork.services.product_permissions import ProductPermissionUnavailable, UnavailableCause
from cowork.turnqueue import producer as prod
from cowork.turnqueue.auth_keys import DATASOURCE_GRANTS_ROUTE
from tests.turnqueue.test_producer import FakeRedis, _drain, _echo, _reply, _verified

_BLOCK = {"provider": "minds-cloud", "api_key": "mdb_gate.secret", "base_url": "https://minds.internal/v1"}


def _shared(connection_id, name="Sales", version=1):
    """A verified connection another member shared: auth lists it ``editable: false``."""
    return {**_verified(connection_id, name=name, version=version), "editable": False}


def _own(connection_id, name="Sales", version=1):
    return {**_verified(connection_id, name=name, version=version), "editable": True}


def _refused(status_code):
    return ProductPermissionUnavailable(UnavailableCause(route=DATASOURCE_GRANTS_ROUTE, status_code=status_code))


async def _run(monkeypatch, *, listing, register):
    """One hosted turn with datasources on; returns its queued params, or None when it failed before enqueue."""
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setenv("COWORK_TURN_DATASOURCE_ENABLED", "true")
    monkeypatch.setattr(prod, "list_verified_datasource_connections", listing)
    monkeypatch.setattr(prod, "register_datasource_grants", register)
    events = await _drain(prod.stream_remote_replies(
        memory_writable=True,
        conversation_id="conv-1", org_id="o1", user_id="u1", input_text="hi", model="m",
        correlation_id="r", llm=prod.TurnLlm(block=_BLOCK, turn_key_id="mdb_prefix", ttl_seconds=1200),
    ))
    if not fake.added:
        return None, events
    return json.loads(fake.added[0][1]["payload"])["params"], events


@pytest.mark.asyncio
async def test_a_shared_connection_reaches_the_pod_marked_shared(monkeypatch):
    listing = AsyncMock(return_value=[_shared(69), _own(80, name="Mine")])
    register = AsyncMock(return_value=_echo([(69, 1), (80, 1)]))

    params, _ = await _run(monkeypatch, listing=listing, register=register)

    assert params["datasource"]["connections"] == [
        {"connection_id": 69, "credential_version": 1, "shared": True},
        {"connection_id": 80, "credential_version": 1},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [404, 409])
async def test_access_lost_during_setup_lists_again_and_runs_with_what_is_left(monkeypatch, status_code):
    listing = AsyncMock(side_effect=[[_shared(69), _own(80, name="Mine")], [_own(80, name="Mine")]])
    register = AsyncMock(side_effect=[_refused(status_code), _echo([(80, 1)])])

    params, _ = await _run(monkeypatch, listing=listing, register=register)

    assert listing.await_count == 2
    assert register.await_args_list[1].kwargs["connection_ids"] == [80]
    assert params["datasource"]["connections"] == [{"connection_id": 80, "credential_version": 1}]


@pytest.mark.asyncio
async def test_refused_twice_the_turn_runs_without_databases(monkeypatch):
    listing = AsyncMock(return_value=[_shared(69)])
    register = AsyncMock(side_effect=[_refused(404), _refused(409)])

    params, _ = await _run(monkeypatch, listing=listing, register=register)

    assert register.await_count == 2
    assert params is not None
    assert "datasource" not in params


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [429, 503, None])
async def test_a_quota_or_an_outage_still_fails_the_turn(monkeypatch, status_code):
    listing = AsyncMock(return_value=[_shared(69)])
    register = AsyncMock(side_effect=_refused(status_code))

    params, events = await _run(monkeypatch, listing=listing, register=register)

    assert params is None
    assert register.await_count == 1
    assert any(kind == "turn_failed" for kind, _ in events)


# What the turn leaves on its run handle for a scheduled run's report.


@pytest.fixture
def handle(monkeypatch):
    run_handle = SimpleNamespace(datasource_grants=None)
    monkeypatch.setattr(prod.stream_registry, "get", lambda conversation_id: run_handle)
    return run_handle


def _settings(monkeypatch):
    from cowork.common.settings.app_settings import TurnQueueSettings

    monkeypatch.setenv("COWORK_TURN_DATASOURCE_ENABLED", "true")
    return TurnQueueSettings()


async def _mint(monkeypatch, *, listing, register=None):
    monkeypatch.setattr(prod, "list_verified_datasource_connections", listing)
    if register is not None:
        monkeypatch.setattr(prod, "register_datasource_grants", register)
    return await prod._mint_datasource_block(
        org_id="o1", user_id="u1", correlation_id="r", turn_key_id="mdb_prefix", disabled=None,
        settings=_settings(monkeypatch), conversation_id="conv-1",
    )


@pytest.mark.asyncio
async def test_the_turn_leaves_what_it_was_granted_with_the_latest_names(monkeypatch, handle):
    await _mint(
        monkeypatch,
        listing=AsyncMock(return_value=[_shared(69, name="Sales warehouse"), _own(80, name="Mine")]),
        register=AsyncMock(return_value=_echo([(69, 1), (80, 1)])),
    )

    assert handle.datasource_grants == [
        {"id": 69, "name": "Sales warehouse", "connector_id": "postgres", "shared": True},
        {"id": 80, "name": "Mine", "connector_id": "postgres", "shared": False},
    ]


@pytest.mark.asyncio
async def test_a_listing_with_nothing_left_is_a_known_empty_set(monkeypatch, handle):
    """Member sharing turned off: the person's listing answers, empty. Known, so the loss is named."""
    block = await _mint(monkeypatch, listing=AsyncMock(return_value=[]))

    assert block is None
    assert handle.datasource_grants == []


@pytest.mark.asyncio
async def test_a_listing_auth_cannot_answer_leaves_the_set_unknown(monkeypatch, handle):
    block = await _mint(monkeypatch, listing=AsyncMock(side_effect=ProductPermissionUnavailable()))

    assert block is None
    assert handle.datasource_grants is None


@pytest.mark.asyncio
async def test_refused_twice_leaves_the_set_unknown(monkeypatch, handle):
    await _mint(
        monkeypatch,
        listing=AsyncMock(return_value=[_shared(69)]),
        register=AsyncMock(side_effect=[_refused(404), _refused(404)]),
    )

    assert handle.datasource_grants is None


# Exclusions and mutes: a shared entry matches its id only; a name matches own rows only.


def _ids(connections, disabled, *, scheduled=False):
    return [ref["connection_id"] for ref in prod._datasource_connection_refs(connections, disabled, scheduled=scheduled)]


def test_excluding_a_shared_connection_never_excludes_an_own_one_with_its_name():
    shared_entry = {"engine": "postgres", "name": "Sales", "datasource_id": 69, "shared": True}

    assert _ids([_shared(69), _own(80)], [shared_entry]) == [80]
    # B stops sharing: the id leaves the listing, and C's own "Sales" stays in.
    assert _ids([_own(80)], [shared_entry]) == [80]


def test_a_name_only_entry_matches_own_connections_only():
    name_only = {"engine": "postgres", "name": "Sales"}

    assert _ids([_shared(69), _own(80)], [name_only]) == [69]
    assert _ids([_shared(69), _own(80)], [name_only], scheduled=True) == [69]


def test_a_deleted_and_re_added_own_connection_stays_excluded():
    own_entry = {"engine": "postgres", "name": "Sales", "datasource_id": 80}

    assert _ids([_own(81), _shared(69)], [own_entry]) == [69]
