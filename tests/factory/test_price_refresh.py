"""The sidecar's first start, successful refresh, and last-good price fallback."""

import asyncio
import json
import logging
from datetime import timedelta
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import SecretStr
from sqlmodel import select

from cowork.common.settings.app_settings import AppSettings
from cowork.dev_setup import run_dev_setup
from cowork.factory import price_refresh
from cowork.factory.models import FactoryPriceRow
from cowork.factory.price_catalog import CATALOG_NAME, SNAPSHOT_DATE
from cowork.factory.price_store import current_prices
from cowork.factory.write_path import read_transaction

# These tests run the whole start, the app's chain first.
pytestmark = pytest.mark.usefixtures("empty_factory_database")


def _config(cents):
    point = {"placeholder_unit_price_cents": cents}
    row = {"provider": "openai", "name": "sol", "pricing": {"input": point, "output": point}}
    return {"name": CATALOG_NAME, "defaultValue": {"models": {"test-sol": row}}}


def _input_price_history(session, alias):
    versions = session.exec(
        select(FactoryPriceRow).where(FactoryPriceRow.alias == alias).order_by(FactoryPriceRow.id)
    ).all()
    return [(row.effective_from, Decimal(row.details["usd_per_mtok_input"])) for row in versions]


def test_boot_without_key_seeds_dated_prices(factory_home, monkeypatch, caplog):
    monkeypatch.delenv("COWORK_FACTORY_STATSIG_CLIENT_KEY", raising=False)
    assert AppSettings(_env_file=None).factory_statsig_client_key is None
    caplog.set_level(logging.INFO, logger=price_refresh.__name__)
    run_dev_setup()
    assert f"prices loaded from the {SNAPSHOT_DATE.date()} snapshot" in caplog.text
    with read_transaction(db_uri=factory_home.db_uri) as session:
        sol = current_prices(session=session)["gpt-sol-6-1"]
    assert sol.usd_per_mtok_input == Decimal("2")
    assert sol.usd_per_mtok_output == Decimal("10")


def test_snapshot_only_installation_adopts_the_next_bundled_rate(factory_home, monkeypatch):
    run_dev_setup()
    entries = price_refresh.load_snapshot()
    alias = "gpt-sol-6-1"
    next_rate = Decimal("3")
    entries[alias] = entries[alias].model_copy(update={"usd_per_mtok_input": next_rate})
    next_date = SNAPSHOT_DATE + timedelta(days=1)
    monkeypatch.setattr(price_refresh, "SNAPSHOT_DATE", next_date)
    monkeypatch.setattr(price_refresh, "load_snapshot", lambda: entries)

    price_refresh.seed_prices(db_uri=factory_home.db_uri)
    price_refresh.seed_prices(db_uri=factory_home.db_uri)

    with read_transaction(db_uri=factory_home.db_uri) as session:
        assert current_prices(session=session)[alias].usd_per_mtok_input == next_rate
        assert _input_price_history(session, alias) == [
            (SNAPSHOT_DATE, Decimal("2")),
            (next_date, next_rate),
        ]


async def test_restart_and_failed_reads_preserve_last_good_prices(factory_home, monkeypatch, caplog):
    await asyncio.to_thread(run_dev_setup)
    uri = factory_home.db_uri
    key = SecretStr("sample/key")
    caplog.set_level(logging.DEBUG, logger=price_refresh.__name__)
    config = _config(325)
    # The content of an unexpected config or an HTTP error may itself be sensitive.
    extra = {"name": "unexpected", "defaultValue": key.get_secret_value()}
    valid = json.dumps({"time": 1000, "dynamic_configs": [config]}).encode()
    overbroad = json.dumps({"time": 2000, "dynamic_configs": [config, extra]}).encode()
    connection = Mock()
    responses = []
    for status, body in [(200, valid), (200, valid), (401, b""), (200, overbroad)]:
        response = Mock(status=status)
        response.read.return_value = body
        responses.append(response)
    connection.getresponse.side_effect = responses + [OSError("sample/key")]
    connect = Mock(return_value=connection)
    monkeypatch.setattr(price_refresh, "HTTPSConnection", connect)

    for _ in range(5):
        await price_refresh.refresh_prices(db_uri=uri, key=key)
    monkeypatch.setattr(price_refresh, "SNAPSHOT_DATE", SNAPSHOT_DATE + timedelta(days=30))
    await asyncio.to_thread(price_refresh.seed_prices, db_uri=uri)

    def read_prices():
        with read_transaction(db_uri=uri) as session:
            return current_prices(session=session)

    prices = await asyncio.to_thread(read_prices)
    assert set(prices) == {"test-sol"}
    assert prices["test-sol"].usd_per_mtok_input == Decimal("3.25")
    assert "HTTP 200 (0 changed aliases)" in caplog.text
    assert "HTTP 401" in caplog.text
    assert "failed (ValueError)" in caplog.text
    assert "failed (OSError)" in caplog.text
    assert "sample/key" not in caplog.text
    assert "sample%2Fkey" not in caplog.text
    assert "unexpected" not in caplog.text
    responses[2].read.assert_not_called()
    assert connection.close.call_count == 5
    connect.assert_called_with("api.statsigcdn.com", timeout=10)
    connection.request.assert_called_with(
        "GET", "/v1/download_config_specs/sample%2Fkey.json", headers={"Accept": "application/json"},
    )


async def test_refresh_orders_cdn_publications_and_versions_rates_at_observation(factory_home, monkeypatch):
    await asyncio.to_thread(run_dev_setup)
    # Publication 12 confirms the same price. A later read from a stale edge
    # serves publication 11; publication 14 genuinely restores the original rate.
    publications = [(10, 100), (12, 100), (11, 900), (13, 200), (14, 100)]
    responses = [
        (200, json.dumps({"time": version, "dynamic_configs": [_config(cents)]}).encode())
        for version, cents in publications
    ]
    monkeypatch.setattr(price_refresh, "_download", Mock(side_effect=responses))
    observations = [SNAPSHOT_DATE + timedelta(hours=i + 1) for i in range(len(publications))]
    clock = Mock()
    clock.now.side_effect = observations
    monkeypatch.setattr(price_refresh, "datetime", clock)

    for _ in publications:
        await price_refresh.refresh_prices(db_uri=factory_home.db_uri, key=SecretStr("fixture"))

    with read_transaction(db_uri=factory_home.db_uri) as session:
        assert _input_price_history(session, "test-sol") == [
            (observations[0], Decimal("1")),
            (observations[3], Decimal("2")),
            (observations[4], Decimal("1")),
        ]
        assert current_prices(session=session)["test-sol"].usd_per_mtok_input == Decimal("1")


@pytest.mark.parametrize(
    "timestamp",
    [{}, {"time": None}, {"time": True}, {"time": 0}, {"time": -1}, {"time": 1.5}, {"time": "10"}],
)
def test_wire_publication_time_must_be_a_positive_integer(timestamp):
    body = json.dumps({**timestamp, "dynamic_configs": [_config(100)]}).encode()
    with pytest.raises(ValueError, match="publication time"):
        price_refresh._store_refresh(db_uri="unused", body=body, observed_at=SNAPSHOT_DATE)


async def test_refresh_runs_at_startup_and_repeats_until_shutdown(monkeypatch):
    calls = []

    async def refreshed(*, db_uri, key):
        calls.append(db_uri)
        assert len(calls) <= 3

    async def wait_for_next_read(seconds):
        calls.append(seconds)
        if len(calls) >= 4:
            raise asyncio.CancelledError

    monkeypatch.setattr(price_refresh, "asyncio", SimpleNamespace(sleep=wait_for_next_read))
    monkeypatch.setattr(price_refresh, "refresh_prices", refreshed)
    with pytest.raises(asyncio.CancelledError):
        await price_refresh.refresh_prices_daily(db_uri="sqlite://", key=SecretStr("fixture"))
    assert calls == ["sqlite://", 86400, "sqlite://", 86400]
