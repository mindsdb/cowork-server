"""The factory revision that indexes a work item's events and its tray sends,
which the work item's page reads as its history, and keeps the words each send
carried for each of its notes."""

import pytest
from alembic import command
from sqlalchemy import inspect
from sqlmodel import col, select

from cowork.dev_setup import run_dev_setup
from cowork.factory import lineage
from cowork.factory.connection_rules import migration_engine
from cowork.factory.models import LibraryTraySendRow
from cowork.factory.work_item_events import work_item_events_query
from tests.factory.test_factory_lineage import LIBRARY_FOLDER_ROLLBACK

# These tests run the lineage from a first start.
pytestmark = pytest.mark.usefixtures("empty_factory_database")

REVISION = "a80a39d2dbaf"
#: The revision this one follows. It descends from the send checks' revision
#: ``ef7e5a025404``, which also rewrites ``library_tray_send_notes``, so this
#: revision follows that one rather than standing beside it as a sibling.
PREVIOUS = "46665f173d78"
#: The downgrade target that takes back this revision and every revision that
#: descends from it, such as a join that names it, and leaves its siblings'
#: revisions applied.
TAKE_BACK = f"{REVISION}@{PREVIOUS}"
#: Each table's added index and its columns.
ADDED = {
    "factory_events": ("ix_factory_events_work_item_seq", ["user_id", "work_item_id", "seq"]),
    "library_tray_sends": ("ix_library_tray_sends_work_item", ["owner_user_id", "work_item_id", "created_at"]),
}


def _with_descendants(*, revision: str) -> set[str]:
    """``revision`` and every factory revision that descends from it."""
    script = lineage.factory_script()
    found: set[str] = set()
    todo = [revision]
    while todo:
        current = todo.pop()
        if current not in found:
            found.add(current)
            todo.extend(script.get_revision(current).nextrev)
    return found


def _applied(*, factory_home) -> set[str]:
    """Every factory revision the store holds: its stamped heads and each revision they descend from."""
    stamped = tuple(version for (version,) in factory_home.rows(sql="SELECT version_num FROM alembic_version_factory"))
    return {revision.revision for revision in lineage.factory_script().iterate_revisions(stamped, "base")}


def test_the_revision_follows_the_previous_head():
    assert lineage.factory_script().get_revision(REVISION).down_revision == PREVIOUS


def test_the_upgrade_adds_both_indexes_and_the_downgrade_drops_them_alone(factory_home):
    engine = migration_engine(db_uri=factory_home.db_uri)

    def indexes() -> dict[str, dict[str, list[str]]]:
        with engine.connect() as connection:
            found = inspect(connection)
            return {
                table: {index["name"]: index["column_names"] for index in found.get_indexes(table)}
                for table in ADDED
            }

    try:
        lineage.run_factory_migrations(db_uri=factory_home.db_uri)
        upgraded = indexes()
        assert {table: upgraded[table].get(name) for table, (name, _) in ADDED.items()} == {
            table: columns for table, (_, columns) in ADDED.items()
        }

        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            command.downgrade(config, TAKE_BACK)
        every_revision = {revision.revision for revision in lineage.factory_script().walk_revisions()}
        assert _applied(factory_home=factory_home) == every_revision - _with_descendants(revision=REVISION)
        downgraded = indexes()
        # A later revision rebuilds the turn boundary index on the turn_index
        # column; its earlier expression form is one SQLAlchemy's inspector skips.
        assert {
            table: {name for name in upgraded[table] if name not in downgraded[table]} - {"ix_factory_event_turn_boundary"}
            for table in ADDED
        } == {
            table: {name} for table, (name, _) in ADDED.items()
        }

        lineage.run_factory_migrations(db_uri=factory_home.db_uri)
        assert sorted(factory_home.rows(sql="SELECT version_num FROM alembic_version_factory")) == [
            (head,) for head in sorted(lineage.factory_script().get_heads())
        ]
        assert indexes() == upgraded
    finally:
        engine.dispose()


def test_the_change_turns_rollback_after_this_ones_leaves_one_head_and_keeps_the_comments(factory_home):
    """FACTORY.md's rollback to the sidecar before the change turns revision
    ``ae9d3ce10d61``: a project's own Library folder's rollback first, since
    its joins build on this revision's join, then this revision's take-back,
    and then a downgrade to the work item comments revision ``f64443ec0924``,
    which the change turns revision follows. That leaves ``f64443ec0924`` as
    the only head, drops ``factory_change_turns`` and keeps
    ``factory_work_item_comments``."""
    lineage.run_factory_migrations(db_uri=factory_home.db_uri)
    engine = migration_engine(db_uri=factory_home.db_uri)
    try:
        for target in (LIBRARY_FOLDER_ROLLBACK, TAKE_BACK, "f64443ec0924"):
            with engine.begin() as connection:
                config = lineage.factory_alembic_config()
                config.attributes["connection"] = connection
                command.downgrade(config, target)
        with engine.connect() as connection:
            tables = set(inspect(connection).get_table_names())
    finally:
        engine.dispose()

    assert factory_home.rows(sql="SELECT version_num FROM alembic_version_factory") == [("f64443ec0924",)]
    assert "factory_work_item_comments" in tables
    assert "factory_change_turns" not in tables


def test_the_models_mirror_the_revision_so_the_factory_autogenerate_proposes_nothing(factory_home):
    run_dev_setup()

    command.check(lineage.factory_alembic_config())


def test_a_work_items_sends_are_found_through_their_index(factory_home):
    lineage.run_factory_migrations(db_uri=factory_home.db_uri)
    engine = migration_engine(db_uri=factory_home.db_uri)
    query = select(LibraryTraySendRow).where(
        LibraryTraySendRow.owner_user_id == "owner", LibraryTraySendRow.work_item_id == "item",
    ).order_by(col(LibraryTraySendRow.created_at).desc())
    try:
        with engine.connect() as connection:
            sql = str(query.compile(connection, compile_kwargs={"literal_binds": True}))
            plan = [detail for *_, detail in connection.exec_driver_sql("EXPLAIN QUERY PLAN " + sql).all()]
    finally:
        engine.dispose()

    assert any("ix_library_tray_sends_work_item" in detail for detail in plan), plan


def _plan(*, db_uri: str, query) -> list[str]:
    """SQLite's plan for ``query`` on the migrated store, one line per step."""
    engine = migration_engine(db_uri=db_uri)
    try:
        with engine.connect() as connection:
            sql = str(query.compile(connection, compile_kwargs={"literal_binds": True}))
            return [detail for *_, detail in connection.exec_driver_sql("EXPLAIN QUERY PLAN " + sql).all()]
    finally:
        engine.dispose()


def test_a_work_items_events_are_found_through_their_index_in_each_arm(factory_home):
    """The page's own query reads the events that name the item and its member
    agents' events that name none as two arms, each through the work item
    index from ``after`` on. One query with the two ways joined by OR walks
    every event the owner has above ``after`` through the owner's seq index."""
    lineage.run_factory_migrations(db_uri=factory_home.db_uri)
    query = work_item_events_query(owner_user_id="owner", work_item_id="item", after=10, limit=201)

    plan = _plan(db_uri=factory_home.db_uri, query=query)

    events = [detail for detail in plan if " factory_events " in f" {detail} "]
    assert "MERGE (UNION ALL)" in plan, plan
    assert events == [
        "SEARCH factory_events USING INDEX ix_factory_events_work_item_seq (user_id=? AND work_item_id=? AND seq>?)",
    ] * 2, plan


def test_the_upgrade_keeps_each_links_words_from_its_note_and_the_downgrade_drops_them(factory_home):
    """A link written before the revision takes its note's words as the tray
    holds them, a highlight's None included."""
    lineage.run_factory_migrations(db_uri=factory_home.db_uri)
    engine = migration_engine(db_uri=factory_home.db_uri)

    def columns() -> set[str]:
        with engine.connect() as connection:
            return {column["name"] for column in inspect(connection).get_columns("library_tray_send_notes")}

    try:
        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            command.downgrade(config, TAKE_BACK)
        assert "note" not in columns()
        with engine.begin() as connection:
            connection.exec_driver_sql(
                "INSERT INTO library_pages (page_id, owner_user_id, project_id, kind, title, path, head_version, "
                "open_asks, created_at, updated_at) VALUES ('pg_1', 'owner', 'project', 'findings', 'Findings', "
                "'findings.md', 1, 0, '2026-12-01', '2026-12-01')"
            )
            for note_id, words in (("tn_words", "'Why only on Mondays?'"), ("tn_highlight", "NULL")):
                connection.exec_driver_sql(
                    "INSERT INTO library_tray_notes (note_id, owner_user_id, project_id, page_id, request_id, anchor, "
                    f"note, created_at) VALUES ('{note_id}', 'owner', 'project', 'pg_1', '{note_id}', '{{}}', "
                    f"{words}, '2026-12-01')"
                )
            connection.exec_driver_sql(
                "INSERT INTO library_tray_sends (send_id, owner_user_id, project_id, page_id, session_id, agent_name, "
                "harness, state, inline, parts, spans, created_at, updated_at) VALUES ('snd_1', 'owner', 'project', "
                "'pg_1', 'writer', 'writer', 'claude_code', 'typed', 1, '[]', '[]', '2026-12-01', '2026-12-01')"
            )
            for position, note_id in enumerate(("tn_words", "tn_highlight")):
                connection.exec_driver_sql(
                    "INSERT INTO library_tray_send_notes (send_id, note_id, position, resolved_version, line) "
                    f"VALUES ('snd_1', '{note_id}', {position}, 1, 3)"
                )

        lineage.run_factory_migrations(db_uri=factory_home.db_uri)

        assert sorted(factory_home.rows(sql="SELECT note_id, note FROM library_tray_send_notes")) == [
            ("tn_highlight", None), ("tn_words", "Why only on Mondays?"),
        ]
    finally:
        engine.dispose()
