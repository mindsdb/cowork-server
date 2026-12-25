from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from sqlalchemy import Row, create_engine
from sqlmodel import Session, select

from cowork.factory.models import FACTORY_METADATA, FactoryPriceCatalog, FactoryPriceRow
from cowork.factory.price_catalog import PriceEntry
from cowork.factory.price_store import current_prices, import_prices, should_seed_snapshot
from cowork.factory.write_path import read_transaction, write_transaction


START = datetime(2026, 1, 1, tzinfo=UTC)
DAY = timedelta(days=1)


@pytest.fixture
def db_uri(factory_home):
    engine = create_engine(factory_home.db_uri)
    try:
        FACTORY_METADATA.create_all(engine, tables=[FactoryPriceRow.__table__, FactoryPriceCatalog.__table__])
    finally:
        engine.dispose()
    return factory_home.db_uri


def price(*, alias: str, rate: str = "1.00225") -> PriceEntry:
    return PriceEntry(
        alias=alias, model=f"{alias}-1", provider="example",
        usd_per_mtok_input=Decimal(rate), usd_per_mtok_output=Decimal("4"),
    )


def versions(*, session: Session) -> list[Row]:
    columns = select(FactoryPriceRow.id, FactoryPriceRow.alias, FactoryPriceRow.effective_from, FactoryPriceRow.details)
    return list(session.execute(columns.order_by(FactoryPriceRow.id)))


def test_price_history_survives_removal_reintroduction_and_a_return_to_a_previous_rate(db_uri):
    first = price(alias="first")
    old = price(alias="retired")
    second_rate = price(alias="first", rate="0.535")
    original = {"first": first, "retired": old}
    with write_transaction(db_uri=db_uri) as session:
        assert should_seed_snapshot(session=session, snapshot_date=START)
        assert current_prices(session=session) == {}
        assert import_prices(session=session, effective_from=START, entries=original) == 2

    with write_transaction(db_uri=db_uri) as session:
        initial_rows = versions(session=session)
        assert initial_rows[0].details["usd_per_mtok_input"] == "1.00225"
        assert import_prices(session=session, effective_from=START + DAY, entries={"first": second_rate}) == 2
        assert current_prices(session=session) == {"first": second_rate}

    with write_transaction(db_uri=db_uri) as session:
        assert import_prices(session=session, effective_from=START + 2 * DAY, entries=original) == 2

    with read_transaction(db_uri=db_uri) as session:
        assert current_prices(session=session) == original
        history = versions(session=session)
        assert history[:2] == initial_rows
        assert (history[2].alias, history[2].effective_from) == ("first", START + DAY)
        assert {row.alias: row.effective_from for row in history[3:]} == {
            "first": START + 2 * DAY, "retired": START + 2 * DAY,
        }


def test_retry_and_late_reads_cannot_restore_stale_prices_even_after_an_unchanged_refresh(db_uri):
    first = price(alias="first")
    entries = {"first": first}
    stale = {"other": price(alias="other")}
    refreshed = START + 2 * DAY
    with write_transaction(db_uri=db_uri) as session:
        assert import_prices(session=session, effective_from=START, entries=entries) == 1
        assert import_prices(session=session, effective_from=refreshed, entries=entries) == 0
        assert import_prices(session=session, effective_from=refreshed, entries=stale) == 0
        assert import_prices(session=session, effective_from=START + DAY, entries=stale) == 0
    with read_transaction(db_uri=db_uri) as session:
        assert current_prices(session=session) == entries
        assert len(versions(session=session)) == 1
        assert session.get(FactoryPriceCatalog, 1).observed_at == refreshed


def test_first_live_read_protects_the_catalog_from_newer_bundles_even_with_unchanged_rates(db_uri):
    initial = {"first": price(alias="first")}
    changed = {"first": price(alias="first", rate="0.535")}
    with write_transaction(db_uri=db_uri) as session:
        assert should_seed_snapshot(session=session, snapshot_date=START)
        import_prices(session=session, effective_from=START, entries=initial)
        assert not should_seed_snapshot(session=session, snapshot_date=START)
        assert should_seed_snapshot(session=session, snapshot_date=START + DAY)
        assert import_prices(session=session, effective_from=START + DAY, entries=changed) == 1
        assert import_prices(session=session, effective_from=START + 2 * DAY, entries=changed, publication_time=100) == 0
    with write_transaction(db_uri=db_uri) as session:
        assert session.get(FactoryPriceCatalog, 1).publication_time == 100
        assert not should_seed_snapshot(session=session, snapshot_date=START + 3 * DAY)
        assert import_prices(session=session, effective_from=START + 3 * DAY, entries=initial) == 0
        assert current_prices(session=session) == changed
        assert len(versions(session=session)) == 2


def test_publication_time_orders_live_reads_when_the_laptop_clock_moves_in_either_direction(db_uri):
    initial = {"first": price(alias="first")}
    changed = {"first": price(alias="first", rate="0.535")}
    with write_transaction(db_uri=db_uri) as session:
        import_prices(session=session, effective_from=START, entries=initial, publication_time=100)
        # A changed price with an earlier local read time keeps its own version.
        assert import_prices(session=session, effective_from=START - DAY, entries=changed, publication_time=200) == 1
        # A new publication with identical prices must still advance the watermark.
        assert import_prices(session=session, effective_from=START, entries=changed, publication_time=300) == 0
    with write_transaction(db_uri=db_uri) as session:
        for old_publication in (250, 300):
            assert import_prices(
                session=session, effective_from=START + DAY, entries=initial, publication_time=old_publication,
            ) == 0
        history = versions(session=session)
        assert [row.effective_from for row in history] == [START, START + timedelta(microseconds=1)]
        assert current_prices(session=session) == changed
        assert session.get(FactoryPriceCatalog, 1).publication_time == 300


def test_catalog_order_survives_mixed_reused_and_new_rows_and_a_reorder_only_refresh(db_uri):
    initial = {alias: price(alias=alias) for alias in ("first", "second")}
    changed = {"first": price(alias="first", rate="2"), "third": price(alias="third"), "second": initial["second"]}
    with write_transaction(db_uri=db_uri) as session:
        import_prices(session=session, effective_from=START, entries=initial)
        assert import_prices(session=session, effective_from=START + DAY, entries=changed) == 2
    with write_transaction(db_uri=db_uri) as session:
        assert list(current_prices(session=session)) == ["first", "third", "second"]
        reordered = {alias: changed[alias] for alias in ("second", "first", "third")}
        assert import_prices(session=session, effective_from=START + 2 * DAY, entries=reordered) == 0
    with read_transaction(db_uri=db_uri) as session:
        assert list(current_prices(session=session)) == ["second", "first", "third"]
        assert len(versions(session=session)) == 4


def test_replacing_only_an_accepted_spelling_changes_routing_and_preserves_price_rows(db_uri):
    from cowork.factory.prices import PricingRequest, Tokens, price_request

    first = price(alias="first", rate="2").model_copy(update={"accepted_aliases": ("old-name",)})
    renamed = first.model_copy(update={"accepted_aliases": ("new-name",)})
    history_sql = "SELECT id, alias, effective_from, CAST(details AS TEXT) FROM factory_price_entries ORDER BY id"
    request = PricingRequest(
        route="mindshub", requested_model="old-name", model=first.model, tokens=Tokens(input_uncached=1),
    )
    with write_transaction(db_uri=db_uri) as session:
        import_prices(session=session, effective_from=START, entries={first.alias: first})
        assert price_request(session=session, request=request).usd_list == 2
        before = session.connection().exec_driver_sql(history_sql).all()
    with write_transaction(db_uri=db_uri) as session:
        assert import_prices(
            session=session, effective_from=START + DAY, entries={first.alias: renamed}, publication_time=100,
        ) == 0
    with read_transaction(db_uri=db_uri) as session:
        assert session.connection().exec_driver_sql(history_sql).all() == before
        assert price_request(session=session, request=request).unpriced_reason == "no_row"
        new_request = request.model_copy(update={"requested_model": "new-name"})
        assert price_request(session=session, request=new_request).usd_list == 2


def test_import_rolls_back_prices_and_current_catalog_together(db_uri):
    with pytest.raises(RuntimeError, match="stop before commit"):
        with write_transaction(db_uri=db_uri) as session:
            import_prices(session=session, effective_from=START, entries={"first": price(alias="first")})
            assert not should_seed_snapshot(session=session, snapshot_date=START)
            raise RuntimeError("stop before commit")
    with read_transaction(db_uri=db_uri) as session:
        assert should_seed_snapshot(session=session, snapshot_date=START)
        assert versions(session=session) == []


@pytest.mark.parametrize("publication_time", [None, 200], ids=["bundled", "live"])
def test_first_upgrade_recovers_image_rates_from_the_same_catalog_once(db_uri, publication_time):
    from cowork.factory.price_catalog import load_snapshot

    alias = "gpt-image-2.6-flare"
    image = load_snapshot()[alias]
    if publication_time:
        # A live catalog can have different image rates than the bundled copy.
        image = image.model_copy(update={"usd_per_mtok_image_output": Decimal("32")})
    with write_transaction(db_uri=db_uri) as session:
        import_prices(session=session, effective_from=START, entries={alias: image}, publication_time=publication_time)
        row = session.exec(select(FactoryPriceRow)).one()
        row.details = {key: value for key, value in row.details.items() if key not in {
            "usd_per_mtok_image_input", "usd_per_mtok_image_output",
        }}
        session.get(FactoryPriceCatalog, 1).image_rates_loaded = False
    with write_transaction(db_uri=db_uri) as session:
        old_row, = versions(session=session)
        assert current_prices(session=session)[alias].usd_per_mtok_image_output is None
        assert should_seed_snapshot(session=session, snapshot_date=START) == (publication_time is None)
        if publication_time:
            for stale_time in (None, 199):
                assert import_prices(session=session, entries=load_snapshot(), effective_from=START + DAY,
                                     publication_time=stale_time) == 0
        assert import_prices(session=session, entries={alias: image}, effective_from=START, publication_time=publication_time) == 1
        assert current_prices(session=session)[alias] == image
        assert not should_seed_snapshot(session=session, snapshot_date=START)
        assert import_prices(session=session, entries={alias: image}, effective_from=START, publication_time=publication_time) == 0
        before, after = versions(session=session)
        assert before == old_row
        assert after.effective_from > before.effective_from


def test_concurrent_imports_keep_the_newest_complete_catalog(db_uri):
    def refresh(day: int) -> None:
        entry = price(alias=f"model-{day}")
        with write_transaction(db_uri=db_uri) as session:
            import_prices(
                session=session, effective_from=START, entries={entry.alias: entry}, publication_time=day,
            )

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(refresh, [1, 3, 2, 3]))
    with read_transaction(db_uri=db_uri) as session:
        assert current_prices(session=session) == {"model-3": price(alias="model-3")}
        assert sum(row.alias == "model-3" for row in versions(session=session)) == 1


def test_a_restart_uses_existing_prices_while_another_writer_is_active(db_uri, monkeypatch):
    from cowork.factory import price_refresh

    price_refresh.seed_prices(db_uri=db_uri)
    monkeypatch.setattr(price_refresh, "load_snapshot", lambda: pytest.fail("restart reopened the snapshot"))
    with write_transaction(db_uri=db_uri) as session:
        history = versions(session=session)
        assert history
        # Even with a SQLite writer open, a restart needs only the committed catalog.
        price_refresh.seed_prices(db_uri=db_uri)
        assert versions(session=session) == history
