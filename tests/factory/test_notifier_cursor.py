"""The desktop's durable notification cursor on a test-owned Factory store."""

import asyncio

import httpx
import pytest

from cowork import app_secret
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.contract import FACTORY_NOTIFIER_CURSOR_PATH, RESTORE_MARKER_SUFFIX
from cowork.factory.epoch import settle_stream_epoch
from cowork.factory.event_stream import append_event, stream_position
from cowork.factory.events import Failed, FailedData
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.write_path import dispose_engines
from cowork.server import create_app
from tests._launch_handoff import PROOF, TOKEN

PATH = FACTORY_NOTIFIER_CURSOR_PATH
BEARER = {"Authorization": f"Bearer {TOKEN}"}
WINDOW = {**BEARER, app_secret.WINDOW_PROOF_HEADER: PROOF}


def _client():
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://127.0.0.1:8769")


@pytest.fixture
def store(factory_home, monkeypatch, handoff_held):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setenv("COWORK_AUTH_TOKEN", TOKEN)
    get_app_settings.cache_clear()
    run_factory_migrations(db_uri=factory_home.db_uri)
    return factory_home


def _append(*, store):
    return append_event(db_uri=store.db_uri, event=Failed(
        user_id="owner", project_id="project", session_id="build", harness="claude_code",
        source="hook", data=FailedData(reason="error"),
    )).row.seq


async def test_cursor_survives_restart_and_out_of_order_retries(store):
    seq = _append(store=store)
    # Read after the first write, which makes an organization's stream on PostgreSQL.
    epoch = stream_position(db_uri=store.db_uri).epoch
    first = {"epoch": epoch, "last_notified_seq": seq}
    second = {"epoch": epoch, "last_notified_seq": _append(store=store)}
    async with _client() as client:
        initial = await client.get(PATH, headers=BEARER)
        assert initial.status_code == 200 and initial.json() is None
        results = await asyncio.gather(*(client.put(PATH, headers=WINDOW, json=body) for body in (second, first)))
        assert all(response.status_code == 200 for response in results)
        assert results[0].json() == second
        assert (await client.put(PATH, headers=WINDOW, json=first)).json() == second

    dispose_engines()
    async with _client() as restarted:
        assert (await restarted.get(PATH, headers=BEARER)).json() == second
        assert (await restarted.put(PATH, headers=WINDOW, json=second)).json() == second
        snapshot = (await restarted.get("/api/v1/factory/state", headers=BEARER)).json()
        assert snapshot["as_of_seq"] == second["last_notified_seq"]


@pytest.mark.sqlite_only
async def test_stale_writes_leave_the_cursor_intact_and_a_new_epoch_can_start_lower(store):
    epoch = stream_position(db_uri=store.db_uri).epoch
    cursor = {"epoch": epoch, "last_notified_seq": _append(store=store)}
    async with _client() as client:
        assert (await client.put(PATH, headers=WINDOW, json=cursor)).json() == cursor
        ahead = {**cursor, "last_notified_seq": cursor["last_notified_seq"] + 1}
        refused = await client.put(PATH, headers=WINDOW, json=ahead)
        assert (refused.status_code, refused.json()) == (409, {"error": "cursor_stale"})

        store.database.with_name(store.database.name + RESTORE_MARKER_SUFFIX).touch()
        settle_stream_epoch(db_uri=store.db_uri)
        refused = await client.put(PATH, headers=WINDOW, json=cursor)
        assert (refused.status_code, refused.json()) == (409, {"error": "cursor_stale"})
        assert (await client.get(PATH, headers=BEARER)).json() == cursor
        fresh = {"epoch": stream_position(db_uri=store.db_uri).epoch, "last_notified_seq": 0}
        assert fresh["epoch"] > epoch
        assert (await client.put(PATH, headers=WINDOW, json=fresh)).json() == fresh
        assert (await client.get(PATH, headers=BEARER)).json() == fresh


async def test_only_the_launched_desktop_can_write_the_cursor(store, monkeypatch):
    cursor = {"epoch": stream_position(db_uri=store.db_uri).epoch, "last_notified_seq": 0}
    async with _client() as client:
        assert (await client.get(PATH)).status_code == 401
        assert (await client.put(PATH, json=cursor)).status_code == 401
        refused = await client.put(PATH, headers=BEARER, json=cursor)
        assert (refused.status_code, refused.json()) == (403, {"detail": "window_proof_required"})
        assert (await client.get(PATH, headers=BEARER)).json() is None
        assert (await client.put(PATH, headers=WINDOW, json={**cursor, "last_notified_seq": -1})).status_code == 422
        assert (await client.put(PATH, headers=WINDOW, json={**cursor, "epoch": True})).status_code == 422
        monkeypatch.setattr(app_secret, "_handoff", None)
        refused = await client.put(PATH, headers=WINDOW, json=cursor)
        assert (refused.status_code, refused.json()) == (403, {"detail": "window_proof_required"})
        assert store.rows(sql="SELECT * FROM factory_notifier_cursor") == []
