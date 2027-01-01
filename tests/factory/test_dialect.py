"""The Factory's SQL forms read and keep the same values on SQLite and PostgreSQL."""

from datetime import UTC, datetime

import pytest
from sqlmodel import col, select

from cowork.factory.dialect import conflict_target, contains_bytes, is_postgresql_uri, utf8_text
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import FACTORY_METADATA, FactoryHookTimingRow, PageBlobRow
from cowork.factory.organization_schema import SHARED_TABLES
from cowork.factory.write_path import read_transaction, write_transaction


@pytest.fixture
def db_uri(factory_home) -> str:
    run_factory_migrations(db_uri=factory_home.db_uri)
    return factory_home.db_uri


def test_a_text_column_keeps_a_value_with_a_nul_and_finds_it_again(db_uri):
    """PostgreSQL's text refuses a NUL, so its column keeps U+FFFD in its place, as a JSON column there does."""
    given = "split\x00name"
    with write_transaction(db_uri=db_uri) as session:
        session.add(FactoryHookTimingRow(
            received_at=datetime.now(UTC), user_id=given, harness="claude_code", kind="Stop", handling_ms=1.0,
        ))
    with read_transaction(db_uri=db_uri) as session:
        kept = session.exec(select(FactoryHookTimingRow.user_id).where(FactoryHookTimingRow.user_id == given)).all()

    assert kept == (["split\ufffdname"] if is_postgresql_uri(db_uri) else [given])


def test_bytes_are_searched_as_bytes_and_read_as_text(db_uri):
    bodies = {"plain": "Größe 15%_".encode(), "nul": b"a\x00b", "quote": rb"a\000b"}
    with write_transaction(db_uri=db_uri) as session:
        session.add_all(PageBlobRow(sha256=name, body=body) for name, body in bodies.items())
    body = col(PageBlobRow.body)
    with read_transaction(db_uri=db_uri) as session:
        def holding(needle: bytes) -> set[str]:
            return set(session.exec(select(PageBlobRow.sha256).where(contains_bytes(session, body, needle))))

        assert holding("öß".encode()) == {"plain"}
        assert holding(b"%_") == {"plain"}
        assert holding(b"\x00") == {"nul"}
        assert holding(rb"\000") == {"quote"}
        texts = dict(session.exec(select(PageBlobRow.sha256, utf8_text(session, body)).where(PageBlobRow.sha256 != "nul")).all())
        assert texts == {"plain": "Größe 15%_", "quote": r"a\000b"}
        if is_postgresql_uri(db_uri):
            assert session.exec(select(utf8_text(session, body)).where(PageBlobRow.sha256 == "nul")).one() is None


def test_an_upserts_key_is_the_key_its_table_has(db_uri):
    fenced, shared = FACTORY_METADATA.tables["asks"], FACTORY_METADATA.tables["factory_price_catalog"]
    assert shared.name in SHARED_TABLES
    with read_transaction(db_uri=db_uri) as session:
        assert conflict_target(session, fenced, "ask_id") == (["org_id", "ask_id"] if is_postgresql_uri(db_uri) else ["ask_id"])
        assert conflict_target(session, shared, "id") == ["id"]
