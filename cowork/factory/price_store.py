"""Import complete catalogs and look up their current prices within a caller's transaction."""

from collections.abc import Sequence
from datetime import datetime, timedelta

from sqlalchemy import func, insert
from sqlmodel import Session, col, select

from cowork.factory.models import FactoryPriceCatalog, FactoryPriceRow
from cowork.factory.price_catalog import PriceEntry


def should_seed_snapshot(*, session: Session, snapshot_date: datetime) -> bool:
    catalog = session.get(FactoryPriceCatalog, 1)
    return catalog is None or (
        catalog.publication_time is None and (
            catalog.observed_at < snapshot_date or (catalog.observed_at == snapshot_date and not catalog.image_rates_loaded)
        )
    )


def _active_rows(*, session: Session, catalog: FactoryPriceCatalog) -> dict[str, FactoryPriceRow]:
    rows = session.exec(
        select(FactoryPriceRow).where(col(FactoryPriceRow.id).in_(catalog.active_price_ids))
    ).all()
    if len(rows) != len(catalog.active_price_ids):
        raise ValueError("current catalog references a missing price")
    by_id = {row.id: row for row in rows}
    ordered_rows = (by_id[price_id] for price_id in catalog.active_price_ids)
    return {row.alias: row for row in ordered_rows}


def _entry(*, row: FactoryPriceRow, accepted_aliases: Sequence[str]) -> PriceEntry:
    return PriceEntry.model_validate({"alias": row.alias, **row.details, "accepted_aliases": accepted_aliases})


def current_prices(*, session: Session) -> dict[str, PriceEntry]:
    """Only current versions take part in model matching, even on a write after a restart."""
    catalog = session.get(FactoryPriceCatalog, 1)
    if catalog is None:
        return {}
    return {
        alias: _entry(row=row, accepted_aliases=catalog.accepted_aliases.get(alias, ()))
        for alias, row in _active_rows(session=session, catalog=catalog).items()
    }


def import_prices(
    *, session: Session, entries: dict[str, PriceEntry], effective_from: datetime, publication_time: int | None = None
) -> int:
    """Apply one complete read under write_transaction and count the changed and retired aliases.

    A bundle advances only a snapshot-only installation. Live reads are
    ordered by Statsig's publication time, independently of the local clock.
    """
    if not entries or any(alias != entry.alias for alias, entry in entries.items()):
        raise ValueError("expected a nonempty catalog keyed by its aliases")
    if effective_from.utcoffset() is None:
        raise ValueError("a catalog read carries its time zone")
    if publication_time is not None and publication_time <= 0:
        raise ValueError("a live catalog needs a positive publication time")

    observed_at = effective_from
    catalog = session.get(FactoryPriceCatalog, 1)
    if catalog is not None:
        if publication_time is None:
            if not should_seed_snapshot(session=session, snapshot_date=effective_from):
                return 0
        elif catalog.publication_time is not None and (
            publication_time < catalog.publication_time or
            (publication_time == catalog.publication_time and catalog.image_rates_loaded)
        ):
            return 0
        # An image-rate repair keeps the bundle's publication date but needs a distinct immutable row.
        # Its version time can be later than the snapshot watermark after more than one downgrade/upgrade.
        latest_version = session.scalar(select(func.max(FactoryPriceRow.effective_from)))
        latest = max(catalog.observed_at, latest_version) if latest_version is not None else catalog.observed_at
        if effective_from <= latest:
            effective_from = latest + timedelta(microseconds=1)
        if publication_time is not None:
            observed_at = effective_from
    previous = _active_rows(session=session, catalog=catalog) if catalog is not None else {}
    ids_by_alias = {}
    new_rows = []
    for alias, entry in entries.items():
        row = previous.get(alias)
        # Spellings belong to the current catalog. Compare the old prices
        # with the incoming spellings so a routing change reuses the row.
        if row is not None and _entry(row=row, accepted_aliases=entry.accepted_aliases) == entry:
            ids_by_alias[alias] = row.id
        else:
            new_rows.append({
                "alias": alias,
                "effective_from": effective_from,
                "details": entry.model_dump(mode="json", exclude={"alias", "accepted_aliases"}),
            })
    if new_rows:
        statement = insert(FactoryPriceRow).returning(FactoryPriceRow.alias, FactoryPriceRow.id)
        for alias, row_id in session.execute(statement, new_rows):
            ids_by_alias[alias] = row_id

    # The producer resolves duplicate accepted spellings in catalog order.
    active_ids = [ids_by_alias[alias] for alias in entries]
    spellings = {alias: list(entry.accepted_aliases) for alias, entry in entries.items() if entry.accepted_aliases}
    if catalog is None:
        session.add(FactoryPriceCatalog(
            observed_at=observed_at, publication_time=publication_time, active_price_ids=active_ids,
            accepted_aliases=spellings, image_rates_loaded=True,
        ))
    else:
        catalog.observed_at = observed_at
        catalog.publication_time = publication_time
        catalog.active_price_ids = active_ids
        catalog.accepted_aliases = spellings
        catalog.image_rates_loaded = True
    return len(new_rows) + len(previous.keys() - entries.keys())
