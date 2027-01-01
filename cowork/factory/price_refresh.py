"""Seed the local price catalog and refresh it as one versioned write."""

import asyncio
import json
import logging
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from http.client import HTTPSConnection
from urllib.parse import quote

from pydantic import SecretStr
from sqlmodel import Session

from cowork.db.session import get_engine
from cowork.factory.connection_rules import BUSY_TIMEOUT_MS
from cowork.factory.dialect import on_postgresql
from cowork.factory.price_catalog import SNAPSHOT_DATE, load_snapshot, parse_specs
from cowork.factory.price_store import import_prices, should_seed_snapshot
from cowork.factory.write_path import FACTORY_WRITE_LOCK_KEY, write_transaction

logger = logging.getLogger(__name__)
_REFRESH_INTERVAL = timedelta(days=1)
_MAX_SPECS_BYTES = 4 * 1024 * 1024


def seed_prices(*, db_uri: str) -> None:
    # Startup already owns the app engine. Opening the runtime factory pool
    # here would keep its WAL open even after the CLI bootstrap ends.
    with Session(get_engine(db_uri)) as session:
        if not should_seed_snapshot(session=session, snapshot_date=SNAPSHOT_DATE):
            return
        session.rollback()
        entries = load_snapshot()
        with session.begin():
            _take_write_lock(session=session)
            if not should_seed_snapshot(session=session, snapshot_date=SNAPSHOT_DATE):
                return
            added = import_prices(session=session, entries=entries, effective_from=SNAPSHOT_DATE)
    logger.info("Factory prices loaded from the %s snapshot (%d aliases)", SNAPSHOT_DATE.date(), added)


def _take_write_lock(*, session: Session) -> None:
    """Take the write lock before the seed checks whether a concurrent start won.

    The app's SQLite engine uses legacy transaction control, so the seed opens
    the transaction with ``BEGIN IMMEDIATE``. On PostgreSQL the transaction is
    already open, and the seed takes the advisory lock every Factory writer
    takes (``write_path.FACTORY_WRITE_LOCK_KEY``), with the writers' wait.
    """
    connection = session.connection()
    if on_postgresql(session):
        connection.exec_driver_sql(f"SET LOCAL lock_timeout = {BUSY_TIMEOUT_MS}")
        connection.exec_driver_sql(f"SELECT pg_advisory_xact_lock({FACTORY_WRITE_LOCK_KEY})")
        return
    connection.exec_driver_sql("BEGIN IMMEDIATE")


def _download(*, key: SecretStr) -> tuple[int, bytes]:
    # The credential is in the URL path. Use a transport that does not log
    # request URLs or follow redirects to a different host.
    path = f"/v1/download_config_specs/{quote(key.get_secret_value(), safe='')}.json"
    connection = HTTPSConnection("api.statsigcdn.com", timeout=10)
    try:
        connection.request("GET", path, headers={"Accept": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            return response.status, b""
        data = response.read(_MAX_SPECS_BYTES + 1)
        if len(data) > _MAX_SPECS_BYTES:
            raise ValueError("catalog response exceeds the size limit")
        return response.status, data
    finally:
        connection.close()


def _store_refresh(*, db_uri: str, body: bytes, observed_at: datetime) -> int:
    payload = json.loads(body, parse_float=Decimal)
    entries = parse_specs(payload=payload)
    publication_time = payload.get("time")
    if type(publication_time) is not int or publication_time <= 0:
        raise ValueError("Expected a positive Statsig publication time")
    with write_transaction(db_uri=db_uri) as session:
        return import_prices(
            session=session, entries=entries, effective_from=observed_at,
            publication_time=publication_time,
        )


async def refresh_prices(*, db_uri: str, key: SecretStr) -> None:
    """Fetch and validate before taking the factory write lock."""
    try:
        observed_at = datetime.now(UTC)
        status, body = await asyncio.to_thread(_download, key=key)
        if status != 200:
            logger.warning("Factory price catalog refresh HTTP %d. Keeping the stored prices", status)
            return
        changes = await asyncio.to_thread(_store_refresh, db_uri=db_uri, body=body, observed_at=observed_at)
        logger.info("Factory price catalog refresh HTTP %d (%d changed aliases)", status, changes)
    except Exception as exc:
        # Transport errors may include the URL; validation errors can
        # contain response data. Keep both out of the log.
        logger.warning("Factory price catalog refresh failed (%s). Keeping the stored prices", type(exc).__name__)


async def refresh_prices_daily(*, db_uri: str, key: SecretStr) -> None:
    """Read immediately at startup, then once a day while the sidecar runs."""
    while True:
        await refresh_prices(db_uri=db_uri, key=key)
        await asyncio.sleep(_REFRESH_INTERVAL.total_seconds())
