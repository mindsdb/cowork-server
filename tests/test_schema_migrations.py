import json
import sqlite3
import uuid
from types import SimpleNamespace

import pytest
from alembic import command
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import IntegrityError
from sqlmodel import SQLModel

# Import models so SQLModel.metadata can create a pre-Alembic legacy schema.
import cowork.models.conversation  # noqa: F401
import cowork.models.file  # noqa: F401
import cowork.models.message  # noqa: F401
import cowork.models.message_event  # noqa: F401
import cowork.models.pin  # noqa: F401
import cowork.models.project  # noqa: F401
import cowork.models.schedule  # noqa: F401
import cowork.models.setting  # noqa: F401
import cowork.models.shared_resource  # noqa: F401
import cowork.models.skill  # noqa: F401
from cowork.common.settings import app_settings
from cowork.common.settings.app_settings import get_app_settings
from cowork.db import migrations
from cowork.db.migrations import (
    INITIAL_REVISION,
    MIGRATION_LOCK_KEY,
    DatabaseSchemaAheadError,
    _alembic_config,
    lock_migrations,
    run_schema_migrations,
)


def _sqlite_uri(path) -> str:
    return f"sqlite:///{path}"


def _message_columns(path) -> set[str]:
    with sqlite3.connect(path) as connection:
        return {row[1] for row in connection.execute("pragma table_info(messages)")}


def _alembic_version(path) -> str:
    with sqlite3.connect(path) as connection:
        return connection.execute("select version_num from alembic_version").fetchone()[0]


def _alembic_versions(path) -> set[str]:
    """Every revision stamped, one per branch applied: a downgrade to a
    revision that is not an ancestor of every head leaves the other branch's
    head stamped beside it."""
    with sqlite3.connect(path) as connection:
        return {row[0] for row in connection.execute("select version_num from alembic_version")}


# main's twin of dce94d4bafc0 (the conversations owner index), on its own
# branch off 2a366c1f4b9f until f93151b5bad1 merges it. A downgrade to a
# staging revision after 2a366c1f4b9f leaves it stamped.
MAINS_OWNER_INDEX = "599bf4bf0370"

# The org_appearance branch head (it drops the table), on its own
# branch off c69488788ac7 until e2a7c4f9b613 merges it with staging's
# f93151b5bad1. A downgrade to a revision on staging's side of that merge
# leaves it stamped.
ORG_APPEARANCE_DROP = "d16c08651013"


def _set_alembic_version(path, revision: str) -> None:
    with sqlite3.connect(path) as connection:
        connection.execute("update alembic_version set version_num = ?", (revision,))
        connection.commit()


def _has_table(path, table_name: str) -> bool:
    with sqlite3.connect(path) as connection:
        row = connection.execute(
            "select name from sqlite_master where type='table' and name=?", (table_name,)
        ).fetchone()
        return row is not None


def _downgrade_to(engine, uri: str, revision: str) -> None:
    config = _alembic_config(uri)
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.downgrade(config, revision)


def _upgrade_to(engine, uri: str, revision: str) -> None:
    config = _alembic_config(uri)
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, revision)


def _insert_setting(connection, *, key, value, scope=None, org_id=None, user_id=None):
    connection.execute(
        text(
            "INSERT INTO settings (id, key, value, scope, org_id, user_id) VALUES "
            "(lower(hex(randomblob(16))), :key, :value, :scope, :org_id, :user_id)"
        ),
        {"key": key, "value": value, "scope": scope, "org_id": org_id, "user_id": user_id},
    )


def expected_head() -> str:
    # Resolve the head from the script directory so new migrations don't
    # require updating a hardcoded revision here.
    return ScriptDirectory.from_config(_alembic_config("sqlite://")).get_current_head()


def test_migration_graph_has_single_head():
    # Two migrations forking off one parent leave `upgrade head` unresolvable,
    # which breaks server startup and the deploy migrate step, not just tests.
    heads = ScriptDirectory.from_config(_alembic_config("sqlite://")).get_heads()
    assert len(heads) == 1, (
        f"migration graph has {len(heads)} heads ({', '.join(sorted(heads))}). "
        "Add a merge revision joining them: alembic merge -m '<why>' "
        + " ".join(sorted(heads))
    )


@pytest.mark.parametrize("path", ["startup", "alembic-command"])
def test_migrations_take_the_migration_lock_in_their_transaction_before_alembic_starts(
    tmp_path, monkeypatch, path,
):
    """Every new pod's db-migrate init container runs `alembic upgrade head`
    (env.py's own engine), and startup migrates on a connection it supplies.
    Both take the lock once, before Alembic has written the revision table.
    On PostgreSQL that is inside the transaction Alembic's begin_transaction
    opens. On a SQLite file, startup takes it inside the one transaction
    run_schema_migrations opens on its own connection, and the alembic command
    opens no transaction around it."""
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()
    uri = _sqlite_uri(tmp_path / "locked.db")
    revision_table_at_lock: list[bool] = []

    def record(connection):
        revision_table_at_lock.append(inspect(connection).has_table("alembic_version"))

    monkeypatch.setattr(migrations, "lock_migrations", record)
    if path == "startup":
        run_schema_migrations(create_engine(uri), uri)
    else:
        settings = get_app_settings().model_copy(deep=True)
        settings.database.uri = uri
        monkeypatch.setattr(app_settings, "get_app_settings", lambda: settings)
        command.upgrade(_alembic_config(uri), INITIAL_REVISION)

    assert revision_table_at_lock == [False]


class _RecordingConnection:
    def __init__(self, dialect: str) -> None:
        self.dialect = SimpleNamespace(name=dialect)
        self.executed: list[tuple[str, dict]] = []

    def execute(self, statement, parameters):
        self.executed.append((str(statement), parameters))


@pytest.mark.parametrize("dialect", ["postgresql", "sqlite"])
def test_only_postgresql_migrations_wait_for_the_migration_lock(dialect):
    """Pods a rollout starts together migrate one at a time on PostgreSQL. The
    desktop's SQLite has one process and no advisory locks."""
    connection = _RecordingConnection(dialect)

    lock_migrations(connection)

    expected = [("SELECT pg_advisory_xact_lock(:key)", {"key": MIGRATION_LOCK_KEY})]
    assert connection.executed == (expected if dialect == "postgresql" else [])


def test_schema_migrations_create_new_database(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    db_path = tmp_path / "new.db"
    uri = _sqlite_uri(db_path)
    engine = create_engine(uri)

    run_schema_migrations(engine, uri)

    assert "harness" in _message_columns(db_path)
    assert _alembic_version(db_path) == expected_head()


def test_push_devices_upgrade_from_staging_head(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()
    db_path = tmp_path / "push-upgrade.db"
    uri = _sqlite_uri(db_path)
    engine = create_engine(uri)

    _upgrade_to(engine, uri, "c1d7e2a94f60")
    assert not _has_table(db_path, "push_devices")
    _upgrade_to(engine, uri, "head")

    schema = inspect(engine)
    assert {"org_id", "user_id", "token", "platform"} <= {
        column["name"] for column in schema.get_columns("push_devices")
    }
    assert any(
        constraint["column_names"] == ["token"]
        for constraint in schema.get_unique_constraints("push_devices")
    )
    assert any(
        index["column_names"] == ["org_id", "user_id"]
        for index in schema.get_indexes("push_devices")
    )
    _upgrade_to(engine, uri, "head")
    assert _alembic_versions(db_path) == {expected_head()}


def test_schema_migrations_rerun_on_up_to_date_database_is_noop(tmp_path, monkeypatch):
    # A database already at head must upgrade cleanly a second time (no raise).
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    db_path = tmp_path / "current.db"
    uri = _sqlite_uri(db_path)
    engine = create_engine(uri)

    run_schema_migrations(engine, uri)
    run_schema_migrations(engine, uri)  # should not raise

    assert _alembic_version(db_path) == expected_head()


def test_code_control_migration_backfills_parent_projection_for_existing_records(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()
    db_path = tmp_path / "code-control-upgrade.db"
    uri = _sqlite_uri(db_path)
    engine = create_engine(uri)
    _upgrade_to(engine, uri, "a4c8e1f6b3d9")

    with engine.begin() as connection:
        connection.execute(text("""
            CREATE TABLE code_control_records (
                namespace_id VARCHAR(128) NOT NULL,
                collection VARCHAR(32) NOT NULL,
                document_id VARCHAR(160) NOT NULL,
                payload JSON NOT NULL,
                assigned_computer_id VARCHAR(128),
                lifecycle_status VARCHAR(32),
                revision INTEGER NOT NULL DEFAULT 1,
                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (namespace_id, collection, document_id)
            )
        """))
        connection.execute(
            text("""
                INSERT INTO code_control_records
                    (namespace_id, collection, document_id, payload)
                VALUES (:namespace_id, 'runs', 'run-one', :payload)
            """),
            {"namespace_id": "org", "payload": '{"id":"run-one","task_id":"task-one"}'},
        )

    _upgrade_to(engine, uri, "head")

    with engine.begin() as connection:
        parent_id = connection.execute(text("""
            SELECT parent_id FROM code_control_records
            WHERE namespace_id = 'org' AND collection = 'runs' AND document_id = 'run-one'
        """)).scalar_one()
    assert parent_id == "task-one"


def test_schema_migrations_rejects_database_from_newer_build(tmp_path, monkeypatch):
    # Simulate ENG-324: a newer app stamped the DB at a revision this build
    # doesn't ship. The guard must raise a legible error instead of letting
    # Alembic fail deep inside upgrade with "Can't locate revision".
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    db_path = tmp_path / "ahead.db"
    uri = _sqlite_uri(db_path)
    engine = create_engine(uri)

    run_schema_migrations(engine, uri)
    _set_alembic_version(db_path, "ffffffffffff_from_the_future")

    with pytest.raises(DatabaseSchemaAheadError) as excinfo:
        run_schema_migrations(engine, uri)

    assert "ffffffffffff_from_the_future" in str(excinfo.value)
    # The DB is left untouched — still stamped at the future revision.
    assert _alembic_version(db_path) == "ffffffffffff_from_the_future"


def test_schema_migrations_upgrade_pre_alembic_database(tmp_path, monkeypatch):
    """A pre-Alembic database holds the first revision's tables and no stamp.
    One with later tables too is refused (tests/test_data_store_refusal.py)."""
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    db_path = tmp_path / "legacy.db"
    uri = _sqlite_uri(db_path)
    engine = create_engine(uri)
    _upgrade_to(engine, uri, INITIAL_REVISION)
    with engine.begin() as connection:
        connection.execute(text("DROP TABLE alembic_version"))
    assert "harness" not in _message_columns(db_path)

    run_schema_migrations(engine, uri)

    assert "harness" in _message_columns(db_path)
    assert _alembic_version(db_path) == expected_head()


def _conversation_indexes(*, path) -> set[str]:
    with sqlite3.connect(path) as connection:
        return {row[1] for row in connection.execute("pragma index_list(conversations)")}


def test_the_conversations_owner_index_is_added_by_its_migration_and_dropped_on_downgrade(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    db_path = tmp_path / "owner-index.db"
    uri = _sqlite_uri(db_path)
    engine = create_engine(uri)
    run_schema_migrations(engine, uri)
    assert "ix_conversations_org_id_created_by" in _conversation_indexes(path=db_path)

    _downgrade_to(engine, uri, "6f1b8d3a5c27")

    assert "ix_conversations_org_id_created_by" not in _conversation_indexes(path=db_path)
    assert "ix_conversations_org_id" in _conversation_indexes(path=db_path)
    assert _alembic_versions(db_path) == {"6f1b8d3a5c27", MAINS_OWNER_INDEX, ORG_APPEARANCE_DROP}


def test_task_objects_downgrade_drops_table(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    db_path = tmp_path / "downgrade.db"
    uri = _sqlite_uri(db_path)
    engine = create_engine(uri)
    run_schema_migrations(engine, uri)
    assert _has_table(db_path, "task_objects")

    _downgrade_to(engine, uri, "c4e7a1b9d2f0")

    assert not _has_table(db_path, "task_objects")
    assert _alembic_version(db_path) == "c4e7a1b9d2f0"


def _conversation_column(path, column_name: str) -> tuple | None:
    """The `pragma table_info(conversations)` row for one column, or None."""
    with sqlite3.connect(path) as connection:
        for row in connection.execute("pragma table_info(conversations)"):
            if row[1] == column_name:
                return row
    return None


def test_conversation_channel_type_is_added_by_its_migration_and_dropped_on_downgrade(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    db_path = tmp_path / "channel-type.db"
    uri = _sqlite_uri(db_path)
    engine = create_engine(uri)
    run_schema_migrations(engine, uri)

    column = _conversation_column(db_path, "channel_type")
    assert column is not None, "the migration must add conversations.channel_type"
    _cid, _name, column_type, not_null, default, _pk = column
    assert (column_type, not_null, default) == ("VARCHAR(64)", 0, None)

    _downgrade_to(engine, uri, "2a366c1f4b9f")

    assert _conversation_column(db_path, "channel_type") is None
    assert _alembic_version(db_path) == "2a366c1f4b9f"


def test_task_objects_downgrade_guards_missing_table(tmp_path, monkeypatch):
    # Mirrors the upgrade guard: downgrade() must not crash if task_objects
    # was already removed out-of-band before the alembic_version pointer is
    # walked back past this revision.
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    db_path = tmp_path / "downgrade_missing.db"
    uri = _sqlite_uri(db_path)
    engine = create_engine(uri)
    run_schema_migrations(engine, uri)

    with engine.begin() as connection:
        connection.execute(text("DROP TABLE task_objects"))

    _downgrade_to(engine, uri, "c4e7a1b9d2f0")  # must not raise

    assert _alembic_version(db_path) == "c4e7a1b9d2f0"


def test_conversation_folders_upgrade_and_downgrade(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    db_path = tmp_path / "conversation-folders.db"
    uri = _sqlite_uri(db_path)
    engine = create_engine(uri)
    run_schema_migrations(engine, uri)
    assert _has_table(db_path, "conversation_folders")

    _downgrade_to(engine, uri, "3e4b5f7586d3")

    assert not _has_table(db_path, "conversation_folders")
    assert _alembic_version(db_path) == "3e4b5f7586d3"


def test_conversation_folders_downgrade_guards_missing_table(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    db_path = tmp_path / "conversation-folders-missing.db"
    uri = _sqlite_uri(db_path)
    engine = create_engine(uri)
    run_schema_migrations(engine, uri)

    with engine.begin() as connection:
        connection.execute(text("DROP TABLE conversation_folders"))

    _downgrade_to(engine, uri, "3e4b5f7586d3")

    assert _alembic_version(db_path) == "3e4b5f7586d3"


def test_shared_resource_audit_upgrade_and_downgrade(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    db_path = tmp_path / "shared-resources.db"
    uri = _sqlite_uri(db_path)
    engine = create_engine(uri)
    run_schema_migrations(engine, uri)

    assert _has_table(db_path, "shared_resource_attributions")
    assert _has_table(db_path, "shared_resource_mutations")

    _downgrade_to(engine, uri, "a4c8e1f6b3d9")
    assert not _has_table(db_path, "shared_resource_attributions")
    assert not _has_table(db_path, "shared_resource_mutations")

    _upgrade_to(engine, uri, "head")
    assert _has_table(db_path, "shared_resource_attributions")
    assert _has_table(db_path, "shared_resource_mutations")


# Org and person ids as SQLite holds a UUID column: 32 hex digits.
_ORG = uuid.UUID(int=1).hex
_OTHER_ORG = uuid.UUID(int=2).hex
_ALICE = uuid.UUID(int=3).hex
_LOCAL_PERSON = uuid.UUID(int=0).hex


def test_skill_sharing_tables_upgrade_and_downgrade(tmp_path, monkeypatch):
    """One revision: skill_access, one row per skill per org, and
    skill_user_setting, one person's own off per skill, one row per (org,
    person, skill), including the desktop's rows, which carry no org and the
    nil UUID for its one person."""
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    db_path = tmp_path / "skill-sharing.db"
    uri = _sqlite_uri(db_path)
    engine = create_engine(uri)
    run_schema_migrations(engine, uri)
    assert _has_table(db_path, "skill_access")
    assert _has_table(db_path, "skill_user_setting")
    with engine.begin() as connection:
        insert = text(
            "INSERT INTO skill_access (id, org_id, skill_slug, org_allowed, always_on) "
            "VALUES (:id, :org, 'notes', 0, 0)"
        )
        connection.execute(insert, {"id": "a" * 32, "org": _ORG})
        row = connection.execute(text("SELECT allowed_team_ids, allowed_user_ids FROM skill_access")).one()
        assert tuple(row) == ("[]", "[]")
        with pytest.raises(IntegrityError):
            with connection.begin_nested():
                connection.execute(insert, {"id": "b" * 32, "org": _ORG})

        setting = text(
            "INSERT INTO skill_user_setting (id, org_id, user_id, skill_slug, enabled) "
            "VALUES (:id, :org, :user, :slug, 0)"
        )
        connection.execute(setting, {"id": "c" * 32, "org": _ORG, "user": _ALICE, "slug": "notes"})
        connection.execute(setting, {"id": "d" * 32, "org": None, "user": _LOCAL_PERSON, "slug": "pdf"})
        # Another org's row, and the same person's no-org row, are distinct.
        connection.execute(setting, {"id": "e" * 32, "org": _OTHER_ORG, "user": _ALICE, "slug": "notes"})
        connection.execute(setting, {"id": "f" * 32, "org": None, "user": _ALICE, "slug": "notes"})
        for duplicate in (
            {"id": "1" * 32, "org": _ORG, "user": _ALICE, "slug": "notes"},
            # NULLs are distinct in the org-keyed constraint; the partial
            # index still refuses a second no-org row.
            {"id": "2" * 32, "org": None, "user": _LOCAL_PERSON, "slug": "pdf"},
        ):
            with pytest.raises(IntegrityError):
                with connection.begin_nested():
                    connection.execute(setting, duplicate)

    _downgrade_to(engine, uri, "a3734c9e5210")
    assert not _has_table(db_path, "skill_access")
    assert not _has_table(db_path, "skill_user_setting")
    _upgrade_to(engine, uri, "head")
    assert _has_table(db_path, "skill_access")
    assert _has_table(db_path, "skill_user_setting")


def test_the_sharing_tables_key_every_org_and_person_by_uuid(tmp_path, monkeypatch):
    """The migrations type each org and person id of the sharing tables as a
    UUID column, as their models do, so a value that isn't a UUID can't be
    stored under them; the audience lists stay JSON."""
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    db_path = tmp_path / "sharing-uuid-columns.db"
    uri = _sqlite_uri(db_path)
    engine = create_engine(uri)
    run_schema_migrations(engine, uri)
    columns = {
        (table, column["name"]): column
        for table in ("skill_access", "skill_user_setting", "artifact_owner_choices")
        for column in inspect(engine).get_columns(table)
    }
    uuid_columns = [
        ("skill_access", "org_id"),
        ("skill_access", "owner_user_id"),
        ("skill_user_setting", "org_id"),
        ("skill_user_setting", "user_id"),
        ("artifact_owner_choices", "org_id"),
        ("artifact_owner_choices", "owner_user_id"),
    ]
    # SQLite holds sa.Uuid as CHAR(32), the 32 hex digits.
    assert {key: str(columns[key]["type"]) for key in uuid_columns} == dict.fromkeys(uuid_columns, "CHAR(32)")
    assert (
        columns[("skill_access", "org_id")]["nullable"],
        columns[("skill_access", "owner_user_id")]["nullable"],
        columns[("skill_user_setting", "org_id")]["nullable"],
        columns[("skill_user_setting", "user_id")]["nullable"],
    ) == (False, True, True, False)
    assert {str(columns[("skill_access", name)]["type"]) for name in ("allowed_team_ids", "allowed_user_ids")} == {
        "JSON"
    }


def test_a_skill_sharing_downgrade_takes_the_backfill_marker_with_the_rows(tmp_path, monkeypatch):
    """The marker that says an org's skills from before sharing got their
    rows lives in settings, not beside the rows. Left behind by a downgrade,
    it would tell a re-upgrade's first read the empty table was backfilled,
    and every legacy skill would read as its creator's alone. The downgrade
    deletes it and leaves other settings as they are."""
    from cowork.services.skill_access import BACKFILL_SETTING_KEY

    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    db_path = tmp_path / "skill-backfill-marker.db"
    uri = _sqlite_uri(db_path)
    engine = create_engine(uri)
    run_schema_migrations(engine, uri)
    with engine.begin() as connection:
        _insert_setting(connection, key=BACKFILL_SETTING_KEY, value="1", scope="org", org_id=_ORG)
        _insert_setting(connection, key="tone", value="balanced", scope="org", org_id=_ORG)

    _downgrade_to(engine, uri, "a3734c9e5210")
    with engine.connect() as connection:
        keys = {row[0] for row in connection.execute(text("SELECT key FROM settings"))}
    assert BACKFILL_SETTING_KEY not in keys
    assert "tone" in keys
    _upgrade_to(engine, uri, "head")
    with engine.connect() as connection:
        marker = connection.execute(
            text("SELECT count(*) FROM settings WHERE key = :key"), {"key": BACKFILL_SETTING_KEY}
        ).scalar_one()
    assert marker == 0


def test_held_artifact_roots_keep_one_row_per_root_and_take_their_sentinel_on_downgrade(tmp_path, monkeypatch):
    """One row per root: a project's shared root (no conversation) and each
    legacy root once. The settings row that says the backfill filled them
    goes with the table on a downgrade: left behind, a re-upgrade's list
    would trust an empty table and show no card. So does the backfill's
    progress, which would let a re-upgrade's backfill skip projects."""
    from cowork.services.held_artifact_roots import PROGRESS_KEY, SENTINEL_KEY

    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()
    db_path = tmp_path / "held-roots.db"
    uri = _sqlite_uri(db_path)
    engine = create_engine(uri)
    run_schema_migrations(engine, uri)
    project, conversation = uuid.uuid4().hex, uuid.uuid4().hex
    insert = text(
        "INSERT INTO held_artifact_roots (id, org_id, project_id, conversation_id) "
        "VALUES (:id, :org, :project, :conversation)"
    )

    def add(conversation_id) -> None:
        with engine.begin() as connection:
            connection.execute(
                insert, {"id": uuid.uuid4().hex, "org": _ORG, "project": project, "conversation": conversation_id}
            )

    add(None)
    add(conversation)
    for again in (None, conversation):
        with pytest.raises(IntegrityError):
            add(again)
    with engine.begin() as connection:
        _insert_setting(connection, key=SENTINEL_KEY, value='{"unread": []}')
        _insert_setting(connection, key=PROGRESS_KEY, value='{"after": null, "unread": []}')
        _insert_setting(connection, key="tone", value="balanced", scope="org", org_id=_ORG)

    _downgrade_to(engine, uri, "f93151b5bad1")
    with engine.connect() as connection:
        keys = {row[0] for row in connection.execute(text("SELECT key FROM settings"))}
    assert "held_artifact_roots" not in inspect(engine).get_table_names()
    assert SENTINEL_KEY not in keys and PROGRESS_KEY not in keys
    assert "tone" in keys

    _upgrade_to(engine, uri, "head")
    with engine.connect() as connection:
        rows = connection.execute(text("SELECT count(*) FROM held_artifact_roots")).scalar_one()
        sentinel = connection.execute(
            text("SELECT count(*) FROM settings WHERE key = :key"), {"key": SENTINEL_KEY}
        ).scalar_one()
    assert (rows, sentinel) == (0, 0)


def test_artifact_sort_times_keep_one_row_per_folder_and_take_their_sentinel_on_downgrade(tmp_path, monkeypatch):
    """One row per folder: a shared root's folder (no conversation) and a
    legacy root's folder each once. The sentinel that says the backfill read
    every held root goes with the table on a downgrade, and so does the
    backfill's progress, which would let a re-upgrade's backfill skip
    projects; the held roots stay with theirs. The revision sits on the
    merge of the held-root and the org appearance heads. The list's newest
    rows come through an index per form of the list: a project's
    (project_id, sort_time) and an organization's (org_id, sort_time), the
    same in the revision as in the model."""
    from cowork.models.artifact_sort_time import ArtifactSortTime
    from cowork.services.artifact_sort_times import PROGRESS_KEY, SENTINEL_KEY
    from cowork.services.held_artifact_roots import PROGRESS_KEY as HELD_PROGRESS_KEY
    from cowork.services.held_artifact_roots import SENTINEL_KEY as HELD_KEY

    script = ScriptDirectory.from_config(_alembic_config("sqlite://"))
    assert script.get_revision("33c9ba9927ad").down_revision == "7a18a01d56a0"
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()
    db_path = tmp_path / "sort-times.db"
    uri = _sqlite_uri(db_path)
    engine = create_engine(uri)
    run_schema_migrations(engine, uri)
    migrated = {index["name"]: index["column_names"] for index in inspect(engine).get_indexes("artifact_sort_times")}
    modeled = {index.name: [column.name for column in index.columns] for index in ArtifactSortTime.__table__.indexes}
    assert migrated["ix_artifact_sort_times_org_time"] == ["org_id", "sort_time"]
    assert migrated["ix_artifact_sort_times_project_time"] == ["project_id", "sort_time"]
    for name in ("ix_artifact_sort_times_org_time", "ix_artifact_sort_times_project_time"):
        assert modeled[name] == migrated[name], name
    project, conversation = uuid.uuid4().hex, uuid.uuid4().hex
    insert = text(
        "INSERT INTO artifact_sort_times (id, org_id, project_id, conversation_id, slug, sort_time) "
        "VALUES (:id, :org, :project, :conversation, :slug, 1.0)"
    )

    def add(conversation_id, slug="report") -> None:
        with engine.begin() as connection:
            connection.execute(
                insert,
                {"id": uuid.uuid4().hex, "org": _ORG, "project": project, "conversation": conversation_id, "slug": slug},
            )

    add(None)
    add(conversation)
    add(None, slug="chart")
    for again in (None, conversation):
        with pytest.raises(IntegrityError):
            add(again)
    with engine.begin() as connection:
        _insert_setting(connection, key=SENTINEL_KEY, value='{"unread": []}')
        _insert_setting(connection, key=PROGRESS_KEY, value='{"after": null, "unread": []}')
        _insert_setting(connection, key=HELD_KEY, value='{"unread": []}')
        _insert_setting(connection, key=HELD_PROGRESS_KEY, value='{"after": null, "unread": []}')

    _downgrade_to(engine, uri, "7a18a01d56a0")
    with engine.connect() as connection:
        keys = {row[0] for row in connection.execute(text("SELECT key FROM settings"))}
    tables = inspect(engine).get_table_names()
    assert "artifact_sort_times" not in tables and "held_artifact_roots" in tables
    assert SENTINEL_KEY not in keys and PROGRESS_KEY not in keys
    assert HELD_KEY in keys and HELD_PROGRESS_KEY in keys

    _upgrade_to(engine, uri, "head")
    with engine.connect() as connection:
        rows = connection.execute(text("SELECT count(*) FROM artifact_sort_times")).scalar_one()
        sentinel = connection.execute(
            text("SELECT count(*) FROM settings WHERE key = :key"), {"key": SENTINEL_KEY}
        ).scalar_one()
    assert (rows, sentinel) == (0, 0)


def test_artifact_owner_choices_upgrade_and_downgrade(tmp_path, monkeypatch):
    """One row per artifact per organization, keyed by its authorization key;
    the downgrade drops the table, so a re-upgrade never judges a re-publish
    against a choice the owner changed on the older version."""
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    db_path = tmp_path / "artifact-owner-choices.db"
    uri = _sqlite_uri(db_path)
    engine = create_engine(uri)
    run_schema_migrations(engine, uri)
    assert _has_table(db_path, "artifact_owner_choices")
    insert = text(
        "INSERT INTO artifact_owner_choices (id, org_id, artifact_key, access_mode, published, owner_user_id) "
        "VALUES (:id, :org, 'artifact/1', 'password', 1, :owner)"
    )
    with engine.begin() as connection:
        connection.execute(insert, {"id": "a" * 32, "org": _ORG, "owner": _ALICE})
        connection.execute(insert, {"id": "b" * 32, "org": _OTHER_ORG, "owner": _ALICE})
        with pytest.raises(IntegrityError):
            with connection.begin_nested():
                connection.execute(insert, {"id": "c" * 32, "org": _ORG, "owner": _ALICE})

    _downgrade_to(engine, uri, "c5a8e2f1d7b3")
    assert not _has_table(db_path, "artifact_owner_choices")
    _upgrade_to(engine, uri, "head")
    assert _has_table(db_path, "artifact_owner_choices")
    with engine.connect() as connection:
        assert connection.execute(text("SELECT count(*) FROM artifact_owner_choices")).scalar_one() == 0


# ── ENG-338: attachment purpose re-keying (f7d2b9e4a1c6) ─────────────────

ATTACH_REKEY_REV = "f7d2b9e4a1c6"
SID = "d6ad2000-915b-4915-baf4-369e2db05f17"
ORPHAN_SID = "e7be3111-026c-5026-cbf5-47af3ec16f28"


def _upgrade_to(engine, uri: str, revision: str) -> None:
    config = _alembic_config(uri)
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, revision)


def _insert_file(path, file_id: str, purpose: str) -> None:
    with sqlite3.connect(path) as connection:
        connection.execute(
            "INSERT INTO files (id, filename, content_type, size, purpose, path,"
            " created_at, modified_at) VALUES (?, 'f.csv', 'text/csv', 1, ?, '',"
            " CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)",
            (file_id, purpose),
        )
        connection.commit()


def _purposes(path) -> dict[str, str]:
    with sqlite3.connect(path) as connection:
        return dict(connection.execute("SELECT id, purpose FROM files"))


def _seed_conversation(path, sid: str, project_name: str) -> None:
    """Project + conversation the downgrade join can resolve. Uuid columns
    store 32-char hex (see the init migration's GENERAL_PROJECT_ID.hex)."""
    project_hex = "aa" * 16
    with sqlite3.connect(path) as connection:
        connection.execute(
            "INSERT INTO projects (id, name, path, is_active) VALUES (?, ?, '', 0)",
            (project_hex, project_name),
        )
        connection.execute(
            "INSERT INTO conversations (id, topic, project_id) VALUES (?, 't', ?)",
            (sid.replace("-", ""), project_hex),
        )
        connection.commit()


def test_attachment_rekey_upgrade_rewrites_old_format_rows(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    db_path = tmp_path / "rekey.db"
    uri = _sqlite_uri(db_path)
    engine = create_engine(uri)
    _upgrade_to(engine, uri, "e8b3c5d7a9f1")  # the revision before the rekey

    _insert_file(db_path, "01" * 16, f"attachment:My Project:{SID}")
    _insert_file(db_path, "02" * 16, f"attachment:odd:name:with:colons:{SID}")
    _insert_file(db_path, "03" * 16, f"attachment:{SID}")  # already new-format
    _insert_file(db_path, "04" * 16, "assistants")  # non-attachment

    _upgrade_to(engine, uri, "head")

    purposes = _purposes(db_path)
    assert purposes["01" * 16] == f"attachment:{SID}"
    assert purposes["02" * 16] == f"attachment:{SID}"
    assert purposes["03" * 16] == f"attachment:{SID}"
    assert purposes["04" * 16] == "assistants"
    # The migration also creates the purpose index the boot-time rekey walks.
    with sqlite3.connect(db_path) as connection:
        indexes = {row[1] for row in connection.execute("pragma index_list(files)")}
    assert "ix_files_purpose" in indexes


def test_attachment_rekey_downgrade_restores_names_best_effort(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    db_path = tmp_path / "rekey-down.db"
    uri = _sqlite_uri(db_path)
    engine = create_engine(uri)
    run_schema_migrations(engine, uri)

    _seed_conversation(db_path, SID, "Campaign-Q3")
    _insert_file(db_path, "01" * 16, f"attachment:{SID}")
    # No conversation row for this one — downgrade can't resolve a project.
    _insert_file(db_path, "02" * 16, f"attachment:{ORPHAN_SID}")

    _downgrade_to(engine, uri, "e8b3c5d7a9f1")

    purposes = _purposes(db_path)
    assert purposes["01" * 16] == f"attachment:Campaign-Q3:{SID}"
    assert purposes["02" * 16] == f"attachment:{ORPHAN_SID}"  # left as-is

    # Round-trip: re-upgrading rewrites the restored row back to new-format.
    _upgrade_to(engine, uri, "head")
    assert _purposes(db_path)["01" * 16] == f"attachment:{SID}"


def test_startup_rekeys_stray_rows_written_by_old_builds(tmp_path, monkeypatch):
    # A rolled-back skip-on-unknown-revision build can write old-format rows
    # AFTER f7d2b9e4a1c6 already ran; `alembic upgrade head` is then a no-op,
    # so run_schema_migrations must heal them itself on every boot.
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    db_path = tmp_path / "stray.db"
    uri = _sqlite_uri(db_path)
    engine = create_engine(uri)
    run_schema_migrations(engine, uri)
    assert _alembic_version(db_path) == expected_head()

    _insert_file(db_path, "05" * 16, f"attachment:Renamed Project:{SID}")

    run_schema_migrations(engine, uri)  # simulated next boot

    assert _purposes(db_path)["05" * 16] == f"attachment:{SID}"


def test_settings_scope_split_removes_global_key_uniqueness(tmp_path, monkeypatch):
    # The REAL migration path (init creates UNIQUE(key), c8e1a4f7b2d9 drops it),
    # driven through alembic — NOT create_all, which never had the constraint.
    import sqlalchemy
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()
    uri = _sqlite_uri(tmp_path / "split.db")
    engine = create_engine(uri)
    _upgrade_to(engine, uri, "head")

    # one key across all three scopes + two orgs + the SAME user in both orgs
    with engine.begin() as c:
        _insert_setting(c, key="k", value="g")
        _insert_setting(c, key="k", value="oA", scope="org", org_id="A")
        _insert_setting(c, key="k", value="oB", scope="org", org_id="B")
        _insert_setting(c, key="k", value="uA", scope="user", org_id="A", user_id="u")
        _insert_setting(c, key="k", value="uB", scope="user", org_id="B", user_id="u")

    # but a duplicate within one scope is still rejected
    with pytest.raises(sqlalchemy.exc.IntegrityError):
        with engine.begin() as c:
            _insert_setting(c, key="k", value="dup", scope="org", org_id="A")


def test_settings_scope_split_downgrade_preflights_duplicates(tmp_path, monkeypatch):
    # A downgrade that can't restore UNIQUE(key) must abort BEFORE touching the
    # schema, leaving the DB intact at head.
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()
    db = tmp_path / "dg.db"
    uri = _sqlite_uri(db)
    engine = create_engine(uri)
    _upgrade_to(engine, uri, "head")
    with engine.begin() as c:
        _insert_setting(c, key="k", value="oA", scope="org", org_id="A")
        _insert_setting(c, key="k", value="oB", scope="org", org_id="B")

    with pytest.raises(Exception, match="cannot downgrade"):
        _downgrade_to(engine, uri, "b3d7f1a9c5e2")

    # schema untouched: still at head with the partial indexes present
    assert _alembic_version(db) == expected_head()
    with sqlite3.connect(db) as conn:
        names = {
            r[0] for r in conn.execute(
                "select name from sqlite_master where type='index' and tbl_name='settings'"
            )
        }
    assert {"uq_settings_key_global", "uq_settings_key_org", "uq_settings_key_user"} <= names


def _insert_channel_installation(connection, *, channel_type, org_id=None):
    connection.execute(
        text(
            "INSERT INTO channel_installations (id, channel_type, display_name, enabled, status, org_id) "
            "VALUES (lower(hex(randomblob(16))), :channel_type, :channel_type, 0, 'disconnected', :org_id)"
        ),
        {"channel_type": channel_type, "org_id": org_id},
    )


def test_channel_installations_per_org_allows_one_per_org(tmp_path, monkeypatch):
    import sqlalchemy

    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()
    db = tmp_path / "channels.db"
    uri = _sqlite_uri(db)
    engine = create_engine(uri)
    _upgrade_to(engine, uri, "head")

    with engine.begin() as c:
        _insert_channel_installation(c, channel_type="slack", org_id="A")
        _insert_channel_installation(c, channel_type="slack", org_id="B")

    # but a duplicate within one org (or within local mode) is still rejected
    with pytest.raises(sqlalchemy.exc.IntegrityError):
        with engine.begin() as c:
            _insert_channel_installation(c, channel_type="slack", org_id="A")
    with pytest.raises(sqlalchemy.exc.IntegrityError):
        with engine.begin() as c:
            _insert_channel_installation(c, channel_type="telegram")
            _insert_channel_installation(c, channel_type="telegram")


def test_channel_installations_per_org_downgrade_preflights_duplicates(tmp_path, monkeypatch):
    # Same shape as the settings scope split: a downgrade that can't restore
    # the single global UniqueConstraint(channel_type) must abort BEFORE
    # touching the schema, leaving the DB intact at head.
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()
    db = tmp_path / "channels-dg.db"
    uri = _sqlite_uri(db)
    engine = create_engine(uri)
    _upgrade_to(engine, uri, "head")
    with engine.begin() as c:
        _insert_channel_installation(c, channel_type="slack", org_id="A")
        _insert_channel_installation(c, channel_type="slack", org_id="B")

    with pytest.raises(Exception, match="cannot downgrade"):
        _downgrade_to(engine, uri, "c3f8a2b6d1e4")

    assert _alembic_version(db) == expected_head()
    with sqlite3.connect(db) as conn:
        names = {
            r[0] for r in conn.execute(
                "select name from sqlite_master where type='index' and tbl_name='channel_installations'"
            )
        }
    assert {"uq_channel_installations_type_global", "uq_channel_installations_type_org"} <= names


def test_migrated_schema_enforces_one_attribution_row_per_resource(
    tmp_path, monkeypatch
):
    """The unique key the whole first-writer race design rests on.

    Two replicas can both pass the pre-check at READ COMMITTED, so the loser is
    supposed to lose on this constraint and adopt the winner's row. Without it
    a resource ends up with two creator rows and the authorization read becomes
    nondeterministic. The suite builds its schema from the models, so only a
    real migration run proves the constraint actually ships.
    """
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    db_path = tmp_path / "attribution.db"
    uri = _sqlite_uri(db_path)
    run_schema_migrations(create_engine(uri), uri)

    with sqlite3.connect(db_path) as connection:
        indexes = connection.execute(
            "select name, \"unique\" from pragma_index_list('shared_resource_attributions')"
        ).fetchall()
        unique_columns = {
            tuple(
                row[2]
                for row in connection.execute(
                    f"select * from pragma_index_info('{name}')"
                ).fetchall()
            )
            for name, is_unique in indexes
            if is_unique
        }

    assert ("org_id", "resource_kind", "resource_key") in unique_columns, (
        "shared_resource_attributions lost its unique key; concurrent creates "
        f"can now record two creators. Unique indexes found: {unique_columns}"
    )


# The revision immediately before projects.display_name. Named rather than
# inlined: this has now moved TWICE while the branch was open (cfbc79856e9e,
# then b7f4d2c9a3e1 when ENG-1911 merged its two heads), and a rebase that
# forgets it forks the graph.
PRIOR_TO_DISPLAY_NAME = "b7f4d2c9a3e1"


def _table_columns(path, table_name: str) -> set[str]:
    with sqlite3.connect(path) as connection:
        rows = connection.execute(f"PRAGMA table_info({table_name})").fetchall()
    return {row[1] for row in rows}


def _has_index(path, index_name: str) -> bool:
    with sqlite3.connect(path) as connection:
        rows = connection.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()
    return index_name in {row[0] for row in rows}


def test_project_display_name_downgrade_keeps_the_projects_indexes(tmp_path, monkeypatch):
    """ENG-1676. The display_name downgrade must not rebuild the projects table.

    `op.batch_alter_table` recreates the table on SQLite, and
    `uq_projects_default_per_org` is expression-based — SQLAlchemy cannot
    reflect it (it warns and skips), so the rebuild drops it silently and every
    *later* downgrade in the chain then dies on `DROP INDEX
    uq_projects_default_per_org`. The failure surfaces in an unrelated
    migration's test, which is what makes it worth pinning here by name.
    """
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    db_path = tmp_path / "display_name.db"
    uri = _sqlite_uri(db_path)
    engine = create_engine(uri)
    run_schema_migrations(engine, uri)

    assert "display_name" in _table_columns(db_path, "projects")
    assert _has_index(db_path, "uq_projects_default_per_org")

    _downgrade_to(engine, uri, PRIOR_TO_DISPLAY_NAME)

    assert "display_name" not in _table_columns(db_path, "projects")
    # The whole point: the index survives the column drop.
    assert _has_index(db_path, "uq_projects_default_per_org")

    # And the chain still runs forward again afterwards.
    _upgrade_to(engine, uri, expected_head())
    assert "display_name" in _table_columns(db_path, "projects")
    assert _has_index(db_path, "uq_projects_default_per_org")


def test_project_display_name_upgrades_a_populated_projects_table(tmp_path, monkeypatch):
    """ENG-1676. The real production shape: rows already exist when it runs.

    Every other test in this file migrates an empty database, so none of them
    would notice a column addition that fails, or silently drops data, on a
    table that already has rows — which is the only state any real install is
    ever in. Adds the rows at the revision *before* this one, then upgrades.
    """
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    db_path = tmp_path / "populated.db"
    uri = _sqlite_uri(db_path)
    engine = create_engine(uri)

    # Stop one short of the display_name revision.
    _upgrade_to(engine, uri, PRIOR_TO_DISPLAY_NAME)
    assert "display_name" not in _table_columns(db_path, "projects")

    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO projects (id, name, path, is_active) VALUES "
                "('11111111-1111-1111-1111-111111111111', 'reports', '/p/reports', 0),"
                "('22222222-2222-2222-2222-222222222222', 'untitled-project', '/p/u', 1)"
            )
        )

    _upgrade_to(engine, uri, expected_head())

    assert "display_name" in _table_columns(db_path, "projects")
    with engine.begin() as connection:
        rows = sorted(connection.execute(text("SELECT name, display_name FROM projects")).all())
    # Both inserted rows survive with a NULL label — which `display_label`
    # resolves to the slug, so they render exactly as they did before. Asserted
    # by membership rather than equality: the chain seeds a `general` row, and
    # pinning the whole set would fail on that rather than on anything real.
    assert ("reports", None) in rows
    assert ("untitled-project", None) in rows
    assert all(label is None for _, label in rows), "the migration must not invent labels"

    # And the downgrade leaves the rows alone too.
    _downgrade_to(engine, uri, PRIOR_TO_DISPLAY_NAME)
    with engine.begin() as connection:
        names = sorted(r[0] for r in connection.execute(text("SELECT name FROM projects")).all())
    assert "reports" in names and "untitled-project" in names


def _insert_custom_connector(connection, *, connector_id, org_id=None, created_by=None):
    connection.execute(
        text(
            "insert into custom_connectors "
            "(id, connector_id, label, description, spec, featured, org_id, created_by) "
            "values (:id, :connector_id, :label, '', '{}', 1, :org_id, :created_by)"
        ),
        {
            "id": uuid.uuid4().hex, "connector_id": connector_id, "label": connector_id,
            "org_id": org_id, "created_by": created_by,
        },
    )


def test_custom_connectors_upgrade_and_downgrade(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    db_path = tmp_path / "custom_connectors.db"
    uri = _sqlite_uri(db_path)
    engine = create_engine(uri)
    run_schema_migrations(engine, uri)
    assert _has_table(db_path, "custom_connectors")

    _downgrade_to(engine, uri, "f3733a102501")
    assert not _has_table(db_path, "custom_connectors")

    _upgrade_to(engine, uri, "a6e3c9f2b4d8")
    assert _has_table(db_path, "custom_connectors")


def test_custom_connector_id_is_unique_per_scope(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    uri = _sqlite_uri(tmp_path / "custom_connectors_unique.db")
    engine = create_engine(uri)
    run_schema_migrations(engine, uri)

    with engine.begin() as connection:
        _insert_custom_connector(connection, connector_id="httpbin")
        _insert_custom_connector(connection, connector_id="httpbin", org_id="org-a", created_by="user-1")
        _insert_custom_connector(connection, connector_id="httpbin", org_id="org-b", created_by="user-1")

    with pytest.raises(IntegrityError):
        with engine.begin() as connection:
            _insert_custom_connector(connection, connector_id="httpbin")
    with pytest.raises(IntegrityError):
        with engine.begin() as connection:
            _insert_custom_connector(connection, connector_id="httpbin", org_id="org-a", created_by="user-1")


#: The revision before org custom connectors became one per builder.
PRIOR_TO_PER_BUILDER = "1d5fe417cc0a"


def test_custom_connector_id_is_unique_per_builder_in_an_org(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    uri = _sqlite_uri(tmp_path / "custom_connectors_builder.db")
    engine = create_engine(uri)
    run_schema_migrations(engine, uri)

    with engine.begin() as connection:
        _insert_custom_connector(connection, connector_id="acme", org_id="org-a", created_by="user-1")
        _insert_custom_connector(connection, connector_id="acme", org_id="org-a", created_by="user-2")

    with pytest.raises(IntegrityError):
        with engine.begin() as connection:
            _insert_custom_connector(connection, connector_id="acme", org_id="org-a", created_by="user-1")


def test_custom_connectors_per_builder_upgrade_and_downgrade(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    db = tmp_path / "custom_connectors_per_builder.db"
    uri = _sqlite_uri(db)
    engine = create_engine(uri)
    _upgrade_to(engine, uri, PRIOR_TO_PER_BUILDER)
    with engine.begin() as connection:
        _insert_custom_connector(connection, connector_id="acme", org_id="org-a", created_by="user-1")
    _upgrade_to(engine, uri, "head")
    with engine.begin() as connection:
        _insert_custom_connector(connection, connector_id="acme", org_id="org-a", created_by="user-2")

    # Two members share the id, which the one-per-org index cannot hold.
    with pytest.raises(Exception, match="cannot downgrade custom connectors per builder"):
        _downgrade_to(engine, uri, PRIOR_TO_PER_BUILDER)
    assert _alembic_version(db) == expected_head()

    with engine.begin() as connection:
        connection.execute(text("delete from custom_connectors where created_by = 'user-2'"))
    _downgrade_to(engine, uri, PRIOR_TO_PER_BUILDER)
    with pytest.raises(IntegrityError):
        with engine.begin() as connection:
            _insert_custom_connector(connection, connector_id="acme", org_id="org-a", created_by="user-2")
def _insert_queued_repair(connection, *, conversation_id: str, org_id=None):
    connection.execute(
        text(
            "INSERT INTO queued_agent_repairs (id, org_id, conversation_id, slug) "
            "VALUES (:id, :org_id, :conversation_id, 'fixme')"
        ),
        {"id": uuid.uuid4().hex, "org_id": org_id, "conversation_id": conversation_id},
    )


def test_queued_agent_repairs_hold_one_row_per_folder_in_each_org(tmp_path, monkeypatch):
    """Two organizations' rows for one conversation and folder never collide,
    and the rows with no org keep one per conversation and folder too."""
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    uri = _sqlite_uri(tmp_path / "queued_agent_repairs.db")
    engine = create_engine(uri)
    run_schema_migrations(engine, uri)
    conversation_id = uuid.uuid4().hex

    with engine.begin() as connection:
        _insert_queued_repair(connection, conversation_id=conversation_id)
        _insert_queued_repair(connection, conversation_id=conversation_id, org_id="org-a")
        _insert_queued_repair(connection, conversation_id=conversation_id, org_id="org-b")

    for org_id in (None, "org-a"):
        with pytest.raises(IntegrityError):
            with engine.begin() as connection:
                _insert_queued_repair(connection, conversation_id=conversation_id, org_id=org_id)


def test_published_page_ownership_upgrade_is_unique_and_survives_rollback(tmp_path):
    from uuid import uuid4
    from sqlalchemy.exc import IntegrityError
    from sqlmodel import Session, select
    from cowork.models.published_page import PublishedPageOwner

    uri = _sqlite_uri(tmp_path / "published-pages.db")
    engine = create_engine(uri)
    _upgrade_to(engine, uri, "3e4b5f7586d3")
    run_schema_migrations(engine, uri)
    values = dict(publisher_key="publisher", report_id="page", artifact_path="/project/page.html", owner_user_id=str(uuid4()))
    with Session(engine) as session:
        session.add(PublishedPageOwner(**values))
        session.commit()
        session.add(PublishedPageOwner(**values))
        with pytest.raises(IntegrityError):
            session.commit()
    _downgrade_to(engine, uri, "3e4b5f7586d3")
    run_schema_migrations(engine, uri)
    with Session(engine) as session:
        rows = session.exec(select(PublishedPageOwner)).all()
        assert len(rows) == 1
        assert rows[0].owner_user_id == values["owner_user_id"]


# ── ENG-3566: live apps' records (f3b9d6a2c8e4) ──────────────────────────────

_LIVE_LAUNCH = (
    "INSERT INTO live_app_launches (id, slot, launcher_user_id, launcher_partition_id, launcher_email,"
    " project_id, slug, artifact_dir, address, boot_id, started_at, state, stop_noticed)"
    " VALUES (?, ?, 'u', 'p', 'a@example.com', 'proj', 'dash', '/d', 'http://app1', 'b', CURRENT_TIMESTAMP, ?, 0)"
)
_LIVE_SHARE = (
    "INSERT INTO live_app_shares (id, owner_partition_id, owner_user_id, owner_email, project_id, slug,"
    " recipient_email) VALUES (?, 'p', 'u', 'a@example.com', 'proj', 'dash', ?)"
)


def test_migrated_schema_holds_the_live_app_uniqueness_rules(tmp_path, monkeypatch):
    """One running record per slot, one share with everyone per app, and one
    share per app and address: rules of the database, not only of the code.
    The downgrade drops the three tables."""
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()
    db_path = tmp_path / "live-apps.db"
    uri = _sqlite_uri(db_path)
    engine = create_engine(uri)
    run_schema_migrations(engine, uri)

    def refused(statement: str, *rows: tuple) -> bool:
        """Whether inserting ``rows`` together breaks a rule; none stays."""
        with sqlite3.connect(db_path) as connection:
            try:
                for row in rows:
                    connection.execute(statement, row)
            except sqlite3.IntegrityError:
                return True
            finally:
                connection.rollback()
            return False

    assert refused(_LIVE_LAUNCH, ("l1", 1, "running"), ("l2", 1, "running"))
    assert not refused(_LIVE_LAUNCH, ("l3", 2, "running"), ("l4", 2, "stopped"), ("l5", 2, "stopped"))
    assert refused(_LIVE_SHARE, ("s1", None), ("s2", None))
    assert refused(_LIVE_SHARE, ("s3", "b@example.com"), ("s4", "b@example.com"))
    assert not refused(_LIVE_SHARE, ("s5", None), ("s6", "c@example.com"))

    _downgrade_to(engine, uri, "3e4b5f7586d3")
    for table in ("live_app_launches", "live_app_shares", "live_app_copies"):
        assert not _has_table(db_path, table)


def test_live_app_availability_migration_upgrades_and_preserves_a_pending_notice(tmp_path):
    from uuid import uuid4

    from sqlmodel import Session, select
    from cowork.models.live_app import LiveAppAvailabilityWait

    uri = _sqlite_uri(tmp_path / "availability.db")
    engine = create_engine(uri)
    _upgrade_to(engine, uri, "a6e3c9f2b4d8")
    assert not _has_table(tmp_path / "availability.db", "live_app_availability_waits")
    _upgrade_to(engine, uri, "head")
    generation = uuid4()
    with Session(engine) as session:
        session.add(LiveAppAvailabilityWait(
            partition_id="partition", user_id="person", generation=generation, notified=True
        ))
        session.commit()
    _upgrade_to(engine, uri, "head")
    with Session(engine) as session:
        row = session.exec(select(LiveAppAvailabilityWait)).one()
        assert row.generation == generation and row.notified
    # The schema enforces one unresolved refusal per person across workers.
    from sqlalchemy.exc import IntegrityError
    with Session(engine) as session:
        session.add(LiveAppAvailabilityWait(partition_id="partition", user_id="person"))
        with pytest.raises(IntegrityError):
            session.commit()
    engine.dispose()


def test_live_app_preview_migration_round_trip_preserves_launches(tmp_path, monkeypatch):
    """Only ephemeral previews disappear on downgrade; launch history survives."""
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()
    db_path = tmp_path / "live-app-previews.db"
    uri = _sqlite_uri(db_path)
    engine = create_engine(uri)
    previous = "e3618a102301"
    previews = "f3733a102501"
    _upgrade_to(engine, uri, previous)
    assert not _has_table(db_path, "live_app_previews")
    assert not _has_table(db_path, "live_app_preview_owners")

    def persistent_schema():
        with sqlite3.connect(db_path) as connection:
            return connection.execute(
                "SELECT type, name, tbl_name, sql FROM sqlite_master "
                "WHERE name NOT LIKE 'sqlite_%' "
                "AND tbl_name NOT IN ('live_app_previews', 'live_app_preview_owners') "
                "ORDER BY type, name"
            ).fetchall()

    with sqlite3.connect(db_path) as connection:
        connection.execute(_LIVE_LAUNCH, ("retained-launch", 1, "running"))
        connection.execute(_LIVE_SHARE, ("retained-share", None))
        launch_before = connection.execute("SELECT * FROM live_app_launches").fetchall()
        shares_before = connection.execute("SELECT * FROM live_app_shares").fetchall()
    schema_before = persistent_schema()

    _upgrade_to(engine, uri, previews)
    assert _alembic_version(db_path) == previews
    expected_columns = {
        "id", "created_at", "modified_at", "owner_partition_id", "owner_user_id",
        "owner_email", "viewer_cookie", "position", "launch_id", "origin",
        "intent_hash", "grant_hash", "session_hash", "state", "expires_at", "revision",
    }
    assert _table_columns(db_path, "live_app_previews") == expected_columns
    assert _table_columns(db_path, "live_app_preview_owners") == {"id", "created_at", "modified_at", "marker", "revision"}
    assert persistent_schema() == schema_before

    insert = """
        INSERT INTO live_app_previews
            (id, owner_partition_id, owner_user_id, owner_email, position, launch_id,
             origin, intent_hash, grant_hash, session_hash, state, expires_at, revision)
        VALUES (:id, :partition, :owner, 'alice@example.com', :position, 'retained-launch',
                'http://cowork.localhost:8080', :intent, :grant, :session, 'active',
                '2026-10-25 12:00:00', 1)
    """
    first = dict(id="preview-one", partition="partition-a", owner="owner-a", position=0,
                 intent="a" * 64, grant="b" * 64, session="c" * 64)
    with sqlite3.connect(db_path) as connection:
        connection.execute(insert, first)
        connection.execute("INSERT INTO live_app_preview_owners (id, marker, revision) VALUES ('owner-gate', 3, 4)")
        owner_columns = {row[1]: row for row in connection.execute("PRAGMA table_info(live_app_preview_owners)")}
        assert owner_columns["revision"][2:4] == ("INTEGER", 1)
        assert owner_columns["marker"][2:4] == ("INTEGER", 1)
        columns = {row[1]: row for row in connection.execute("PRAGMA table_info(live_app_previews)")}
        assert columns["revision"][2:4] == ("INTEGER", 1)
        assert all(columns[name][3] == 1 for name in expected_columns - {
            "created_at", "modified_at", "viewer_cookie", "grant_hash", "session_hash",
        })

    candidate = dict(id="preview-two", partition="partition-a", owner="owner-a", position=1,
                     intent="d" * 64, grant="e" * 64, session="f" * 64)
    for duplicate in ({"position": 0}, {"intent": first["intent"]},
                      {"grant": first["grant"]}, {"session": first["session"]},
                      {"position": -1}, {"position": 8}):
        with pytest.raises(sqlite3.IntegrityError):
            with sqlite3.connect(db_path) as connection:
                connection.execute(insert, {**candidate, **duplicate})
    # Position zero belongs independently to another owner; the bound is per owner.
    with sqlite3.connect(db_path) as connection:
        connection.execute(insert, {**candidate, "owner": "owner-b", "position": 0})
        assert connection.execute("SELECT count(*) FROM live_app_previews").fetchone()[0] == 2

    _downgrade_to(engine, uri, previous)
    assert _alembic_version(db_path) == previous
    assert not _has_table(db_path, "live_app_previews")
    assert not _has_table(db_path, "live_app_preview_owners")
    assert persistent_schema() == schema_before
    with sqlite3.connect(db_path) as connection:
        assert connection.execute("SELECT * FROM live_app_launches").fetchall() == launch_before
        assert connection.execute("SELECT * FROM live_app_shares").fetchall() == shares_before

    _upgrade_to(engine, uri, previews)
    assert _alembic_version(db_path) == previews
    assert _table_columns(db_path, "live_app_previews") == expected_columns
    assert _table_columns(db_path, "live_app_preview_owners") == {"id", "created_at", "modified_at", "marker", "revision"}
    assert persistent_schema() == schema_before
    with sqlite3.connect(db_path) as connection:
        assert connection.execute("SELECT count(*) FROM live_app_previews").fetchone()[0] == 0
        assert connection.execute("SELECT count(*) FROM live_app_preview_owners").fetchone()[0] == 0
        connection.execute(insert, first)
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(insert, {**candidate, "position": 0})
        assert connection.execute("SELECT * FROM live_app_launches").fetchall() == launch_before
        assert connection.execute("SELECT * FROM live_app_shares").fetchall() == shares_before
    engine.dispose()


# The last revision with org_appearance: d16c08651013 drops it (auth owns the
# org look). The revisions that built it are tested up to here.
LAST_ORG_APPEARANCE_REVISION = "71332e7a1839"


def _org_appearance_columns(path) -> list[str]:
    with sqlite3.connect(path) as connection:
        return [row[1] for row in connection.execute("pragma table_info(org_appearance)")]


def test_sidebar_title_is_added_where_the_first_org_appearance_revision_lacked_it(tmp_path, monkeypatch):
    # A deployed environment ran d4b7e2a9c1f3 before it gained sidebar_title,
    # so its org_appearance has no such column; 3e78d31dc845 adds it there.
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    db_path = tmp_path / "sidebar-title-missing.db"
    uri = _sqlite_uri(db_path)
    engine = create_engine(uri)
    _upgrade_to(engine, uri, "d4b7e2a9c1f3")
    with sqlite3.connect(db_path) as connection:
        connection.execute("alter table org_appearance drop column sidebar_title")
        connection.commit()
    assert "sidebar_title" not in _org_appearance_columns(db_path)

    _upgrade_to(engine, uri, LAST_ORG_APPEARANCE_REVISION)

    assert _org_appearance_columns(db_path).count("sidebar_title") == 1
    assert _alembic_version(db_path) == LAST_ORG_APPEARANCE_REVISION


def test_sidebar_title_revision_is_a_no_op_where_the_column_already_exists(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    db_path = tmp_path / "sidebar-title-present.db"
    uri = _sqlite_uri(db_path)
    engine = create_engine(uri)
    _upgrade_to(engine, uri, "d4b7e2a9c1f3")
    assert "sidebar_title" in _org_appearance_columns(db_path)

    _upgrade_to(engine, uri, LAST_ORG_APPEARANCE_REVISION)
    assert _org_appearance_columns(db_path).count("sidebar_title") == 1

    # Downgrade leaves the column to d4b7e2a9c1f3, whose downgrade drops the table.
    _downgrade_to(engine, uri, "d4b7e2a9c1f3")
    assert "sidebar_title" in _org_appearance_columns(db_path)
    _downgrade_to(engine, uri, "c69488788ac7")
    assert not _has_table(db_path, "org_appearance")


def test_sidebar_title_mode_is_added_and_an_existing_title_becomes_custom(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    db_path = tmp_path / "sidebar-title-mode.db"
    uri = _sqlite_uri(db_path)
    engine = create_engine(uri)
    _upgrade_to(engine, uri, "5b9e1c7d3a20")
    assert "sidebar_title_mode" not in _org_appearance_columns(db_path)
    with sqlite3.connect(db_path) as connection:
        for org_id, title in (("a" * 32, "Acme AI"), ("b" * 32, None), ("c" * 32, "")):
            connection.execute(
                "insert into org_appearance (id, org_id, sidebar_title, members_can_choose) "
                "values (?, ?, ?, 1)",
                (uuid.uuid4().hex, org_id, title),
            )
        connection.commit()

    _upgrade_to(engine, uri, LAST_ORG_APPEARANCE_REVISION)

    with sqlite3.connect(db_path) as connection:
        modes = dict(connection.execute("select org_id, sidebar_title_mode from org_appearance"))
    assert modes == {"a" * 32: "custom", "b" * 32: "company", "c" * 32: "company"}

    # Run again on an up-to-date database: nothing to add.
    _upgrade_to(engine, uri, LAST_ORG_APPEARANCE_REVISION)
    assert _org_appearance_columns(db_path).count("sidebar_title_mode") == 1

    _downgrade_to(engine, uri, "5b9e1c7d3a20")
    assert "sidebar_title_mode" not in _org_appearance_columns(db_path)
    assert "sidebar_title" in _org_appearance_columns(db_path)


def test_sidebar_title_mode_revision_is_a_no_op_where_the_column_already_exists(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    db_path = tmp_path / "sidebar-title-mode-present.db"
    uri = _sqlite_uri(db_path)
    engine = create_engine(uri)
    _upgrade_to(engine, uri, "5b9e1c7d3a20")
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            "alter table org_appearance add column sidebar_title_mode varchar(16) not null default 'none'"
        )
        connection.execute(
            "insert into org_appearance (id, org_id, sidebar_title, members_can_choose) values (?, ?, ?, 1)",
            (uuid.uuid4().hex, "d" * 32, "Acme AI"),
        )
        connection.commit()

    _upgrade_to(engine, uri, LAST_ORG_APPEARANCE_REVISION)

    assert _org_appearance_columns(db_path).count("sidebar_title_mode") == 1
    with sqlite3.connect(db_path) as connection:
        # Left as it was: the revision neither re-adds the column nor rewrites rows.
        assert connection.execute("select sidebar_title_mode from org_appearance").fetchone()[0] == "none"


def test_the_backgrounds_are_added_and_the_single_background_copied_into_both(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    db_path = tmp_path / "backgrounds.db"
    uri = _sqlite_uri(db_path)
    engine = create_engine(uri)
    _upgrade_to(engine, uri, "c3d548ba2bdb")
    assert "background_light" not in _org_appearance_columns(db_path)
    with sqlite3.connect(db_path) as connection:
        for org_id, background in (("a" * 32, "#fafafa"), ("b" * 32, None)):
            connection.execute(
                "insert into org_appearance (id, org_id, background, members_can_choose) values (?, ?, ?, 1)",
                (uuid.uuid4().hex, org_id, background),
            )
        connection.commit()

    _upgrade_to(engine, uri, LAST_ORG_APPEARANCE_REVISION)

    with sqlite3.connect(db_path) as connection:
        rows = {
            org_id: (light, dark)
            for org_id, light, dark in connection.execute(
                "select org_id, background_light, background_dark from org_appearance"
            )
        }
    assert rows == {"a" * 32: ("#fafafa", "#fafafa"), "b" * 32: (None, None)}

    _downgrade_to(engine, uri, "c3d548ba2bdb")
    columns = _org_appearance_columns(db_path)
    assert "background_light" not in columns and "background_dark" not in columns
    assert "background" in columns


def test_the_backgrounds_revision_keeps_columns_and_values_already_there(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    db_path = tmp_path / "backgrounds-present.db"
    uri = _sqlite_uri(db_path)
    engine = create_engine(uri)
    _upgrade_to(engine, uri, "c3d548ba2bdb")
    with sqlite3.connect(db_path) as connection:
        connection.execute("alter table org_appearance add column background_light varchar(7)")
        connection.execute(
            "insert into org_appearance (id, org_id, background, background_light, members_can_choose) "
            "values (?, ?, ?, ?, 1)",
            (uuid.uuid4().hex, "c" * 32, "#fafafa", "#eeeeee"),
        )
        connection.commit()

    _upgrade_to(engine, uri, LAST_ORG_APPEARANCE_REVISION)

    columns = _org_appearance_columns(db_path)
    assert columns.count("background_light") == 1 and columns.count("background_dark") == 1
    with sqlite3.connect(db_path) as connection:
        light, dark = connection.execute("select background_light, background_dark from org_appearance").fetchone()
    # A value already there is kept; only the empty side takes the legacy one.
    assert (light, dark) == ("#eeeeee", "#fafafa")


def test_org_appearance_is_dropped_now_that_auth_owns_the_look(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    db_path = tmp_path / "drop-org-appearance.db"
    uri = _sqlite_uri(db_path)
    engine = create_engine(uri)
    # A deployed database that ran every org_appearance revision, with a row.
    _upgrade_to(engine, uri, LAST_ORG_APPEARANCE_REVISION)
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            "insert into org_appearance (id, org_id, accent, members_can_choose) values (?, ?, ?, 1)",
            (uuid.uuid4().hex, "e" * 32, "#0055ff"),
        )
        connection.commit()

    run_schema_migrations(engine, uri)
    assert not _has_table(db_path, "org_appearance")
    assert _alembic_version(db_path) == expected_head()

    # Downgrade brings the table back, empty and as 71332e7a1839 left it.
    _downgrade_to(engine, uri, LAST_ORG_APPEARANCE_REVISION)
    columns = _org_appearance_columns(db_path)
    for column in ("sidebar_title", "sidebar_title_mode", "background_light", "background_dark"):
        assert columns.count(column) == 1, column
    _downgrade_to(engine, uri, "c69488788ac7")
    assert not _has_table(db_path, "org_appearance")


def test_a_fresh_database_never_keeps_org_appearance(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    db_path = tmp_path / "fresh-no-org-appearance.db"
    uri = _sqlite_uri(db_path)
    engine = create_engine(uri)
    run_schema_migrations(engine, uri)
    assert not _has_table(db_path, "org_appearance")
    # Rerunning on an up-to-date database is a no-op.
    run_schema_migrations(engine, uri)
    assert _alembic_version(db_path) == expected_head()


def test_artifact_locations_upgrade_and_downgrade(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    db_path = tmp_path / "artifact_locations.db"
    uri = _sqlite_uri(db_path)
    engine = create_engine(uri)
    run_schema_migrations(engine, uri)

    assert "conflicted" in _table_columns(db_path, "artifact_locations")
    # Indexed for the conversations foreign key's ON DELETE CASCADE.
    assert _has_index(db_path, "ix_artifact_locations_conversation_id")

    _downgrade_to(engine, uri, "dce94d4bafc0")
    assert not _has_table(db_path, "artifact_locations")

    _upgrade_to(engine, uri, "head")
    assert _has_index(db_path, "ix_artifact_locations_conversation_id")


def test_artifact_locations_downgrade_guards_missing_table(tmp_path, monkeypatch):
    # Mirrors the upgrade guard, as task_objects' downgrade does.
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    db_path = tmp_path / "artifact_locations_missing.db"
    uri = _sqlite_uri(db_path)
    engine = create_engine(uri)
    run_schema_migrations(engine, uri)

    with engine.begin() as connection:
        connection.execute(text("DROP TABLE artifact_locations"))

    _downgrade_to(engine, uri, "dce94d4bafc0")  # must not raise

    assert _alembic_versions(db_path) == {"dce94d4bafc0", MAINS_OWNER_INDEX, ORG_APPEARANCE_DROP}


def test_the_custom_connector_check_column_upgrades_and_downgrades(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    db = tmp_path / "custom_connector_check.db"
    uri = _sqlite_uri(db)
    engine = create_engine(uri)
    _upgrade_to(engine, uri, "d4b8e2f6a9c1")
    with engine.begin() as connection:
        _insert_custom_connector(connection, connector_id="acme", org_id="org-a", created_by="user-1")
    _upgrade_to(engine, uri, "head")
    with engine.begin() as connection:
        connection.execute(
            text("update custom_connectors set connection_check = :check where connector_id = 'acme'"),
            {"check": '{"path": "/v1/me", "headers": {"X-Key": "{api_key}"}}'},
        )

    _downgrade_to(engine, uri, "d4b8e2f6a9c1")

    with engine.begin() as connection:
        columns = {row[1] for row in connection.execute(text("pragma table_info(custom_connectors)"))}
        kept = connection.execute(text("select count(*) from custom_connectors")).scalar()
    assert "connection_check" not in columns
    assert kept == 1


def test_the_custom_connector_auth_column_upgrades_and_downgrades(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    db = tmp_path / "custom_connector_auth.db"
    uri = _sqlite_uri(db)
    engine = create_engine(uri)
    _upgrade_to(engine, uri, "e5f1a3c7b9d2")
    with engine.begin() as connection:
        _insert_custom_connector(connection, connector_id="acme", org_id="org-a", created_by="user-1")
        connection.execute(
            text("update custom_connectors set connection_check = :check where connector_id = 'acme'"),
            {"check": '{"path": "/v1/me"}'},
        )
    _upgrade_to(engine, uri, "head")
    with engine.begin() as connection:
        connection.execute(
            text("update custom_connectors set connection_auth = :auth where connector_id = 'acme'"),
            {"auth": '{"type": "header", "headers": {"X-Key": "{api_key}"}}'},
        )
        stored = connection.execute(text("select connection_auth from custom_connectors")).scalar()
    assert json.loads(stored) == {"type": "header", "headers": {"X-Key": "{api_key}"}}

    _downgrade_to(engine, uri, "e5f1a3c7b9d2")

    with engine.begin() as connection:
        columns = {row[1] for row in connection.execute(text("pragma table_info(custom_connectors)"))}
        check = connection.execute(text("select connection_check from custom_connectors")).scalar()
    assert "connection_auth" not in columns
    assert json.loads(check) == {"path": "/v1/me"}


def _conversation_fk_on_bindings(connection) -> bool:
    return any(
        row[2] == "conversations" and row[3] == "anton_conversation_id"
        for row in connection.execute(text("pragma foreign_key_list(channel_bindings)"))
    )


def test_the_channel_archive_keeps_rows_drops_bot_passwords_and_unpins_conversations(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    db = tmp_path / "channel_erase.db"
    uri = _sqlite_uri(db)
    engine = create_engine(uri)
    _upgrade_to(engine, uri, "e5823c4d9a1f")
    project_id, conversation_id, binding_id = uuid.uuid4().hex, uuid.uuid4().hex, uuid.uuid4().hex
    with engine.begin() as connection:
        connection.execute(
            text("INSERT INTO projects (id, name, path, is_active) VALUES (:id, 'chat', '', 0)"), {"id": project_id}
        )
        connection.execute(
            text("INSERT INTO conversations (id, topic, project_id, channel_type) VALUES (:id, 'group', :p, 'telegram')"),
            {"id": conversation_id, "p": project_id},
        )
        connection.execute(
            text(
                "INSERT INTO channel_installations (id, channel_type, display_name, enabled, status) "
                "VALUES (:id, 'telegram', 'Telegram', 1, 'active')"
            ),
            {"id": uuid.uuid4().hex},
        )
        connection.execute(
            text(
                "INSERT INTO channel_bindings (id, channel_type, external_group_id, external_thread_key, "
                "trigger_rule, anton_conversation_id) VALUES (:id, 'telegram', 'g-1', '__default__', 'always', :c)"
            ),
            {"id": binding_id, "c": conversation_id},
        )
        connection.execute(
            text("INSERT INTO channel_sessions (id, binding_id, external_session_key) VALUES (:id, :b, 'g-1')"),
            {"id": uuid.uuid4().hex, "b": binding_id},
        )
        connection.execute(
            text("INSERT INTO channel_events (id, channel_type, direction, status) VALUES (:id, 'telegram', 'inbound', 'routed')"),
            {"id": uuid.uuid4().hex},
        )
        _insert_setting(connection, key="channel.telegram.bot_token", value="not-a-real-token")
        _insert_setting(connection, key="channel.slack.signing_secret", value="not-a-real-secret")
        # A field no plugin of the last release declared is erased too.
        _insert_setting(connection, key="channel.slack.client_secret", value="not-a-real-secret")
        _insert_setting(connection, key="channel.telegram.bot_username", value="a_bot")
        _insert_setting(connection, key="channel.whatsapp.verify_token", value="not-a-real-token")
        _insert_setting(connection, key="Channel.Slack.bot_token", value="not-a-real-token")
        _insert_setting(connection, key="channels_harness", value="anton")
        _insert_setting(connection, key="greeting", value="hello there")

    _upgrade_to(engine, uri, "head")

    with engine.begin() as connection:
        for table in ("channel_events", "channel_sessions", "channel_bindings", "channel_installations"):
            assert connection.execute(text(f"select count(*) from {table}")).scalar() == 1, table
        assert [row[0] for row in connection.execute(text("select key from settings order by key"))] == [
            "channel.telegram.bot_username", "channels_harness", "greeting",
        ]
        assert connection.execute(
            text("select channel_type from conversations where id = :id"), {"id": conversation_id}
        ).scalar() == "telegram"
        assert not _conversation_fk_on_bindings(connection)
        # With the key gone, the conversation goes and its binding stays, pointing at nothing.
        connection.execute(text("delete from conversations where id = :id"), {"id": conversation_id})

    _downgrade_to(engine, uri, "e5823c4d9a1f")

    with engine.begin() as connection:
        assert _conversation_fk_on_bindings(connection)
        assert connection.execute(
            text("select anton_conversation_id from channel_bindings where id = :id"), {"id": binding_id}
        ).one() == (None,)


DATASOURCE_APPROVALS_REVISION = "a8d3f6c1e924"


def test_artifact_datasource_approvals_upgrade_and_downgrade(tmp_path, monkeypatch):
    """One row per artifact folder among rows with no org, and per org; the
    downgrade drops the table."""
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    db_path = tmp_path / "artifact-datasource-approvals.db"
    uri = _sqlite_uri(db_path)
    engine = create_engine(uri)
    run_schema_migrations(engine, uri)
    assert _has_table(db_path, "artifact_datasource_approvals")
    insert = text(
        "INSERT INTO artifact_datasource_approvals (id, org_id, artifact_key, artifact_dir, datasources) "
        "VALUES (:id, :org, 'artifact/1', '/p/.anton/artifacts/app', '[]')"
    )
    with engine.begin() as connection:
        connection.execute(insert, {"id": "a" * 32, "org": None})
        connection.execute(insert, {"id": "b" * 32, "org": _ORG})
        connection.execute(insert, {"id": "c" * 32, "org": _OTHER_ORG})
        for row_id, org in (("d" * 32, None), ("e" * 32, _ORG)):
            with pytest.raises(IntegrityError):
                with connection.begin_nested():
                    connection.execute(insert, {"id": row_id, "org": org})

    down = ScriptDirectory.from_config(_alembic_config(uri)).get_revision(DATASOURCE_APPROVALS_REVISION).down_revision
    _downgrade_to(engine, uri, down)
    assert not _has_table(db_path, "artifact_datasource_approvals")
    _upgrade_to(engine, uri, "head")
    assert _has_table(db_path, "artifact_datasource_approvals")


def test_doc_theme_upgrade_and_downgrade(tmp_path, monkeypatch):
    """A person's saved doc themes: one name per person whatever its case
    (name_key), within an org and, for rows with no org (the desktop, and
    settings left shared), through the partial index."""
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    db_path = tmp_path / "doc-theme.db"
    uri = _sqlite_uri(db_path)
    engine = create_engine(uri)
    run_schema_migrations(engine, uri)
    assert _has_table(db_path, "doc_theme")
    columns = {column["name"]: column for column in inspect(engine).get_columns("doc_theme")}
    # SQLite holds sa.Uuid as CHAR(32), the 32 hex digits.
    assert (str(columns["org_id"]["type"]), str(columns["user_id"]["type"])) == ("CHAR(32)", "CHAR(32)")
    assert (columns["org_id"]["nullable"], columns["user_id"]["nullable"]) == (True, False)
    theme = text(
        "INSERT INTO doc_theme (id, org_id, user_id, name, name_key, font, text, background, page_width, tabs) "
        "VALUES (:id, :org, :user, :name, :key, 'inter', '#e6e6e6', '#1e1f22', 760, 'left')"
    )
    with engine.begin() as connection:
        connection.execute(theme, {"id": "a" * 32, "org": _ORG, "user": _ALICE, "name": "Ocean", "key": "ocean"})
        connection.execute(theme, {"id": "b" * 32, "org": None, "user": _LOCAL_PERSON, "name": "Ocean", "key": "ocean"})
        # Another org's row, the same person's no-org row and another person's row are distinct.
        connection.execute(theme, {"id": "c" * 32, "org": _OTHER_ORG, "user": _ALICE, "name": "Ocean", "key": "ocean"})
        connection.execute(theme, {"id": "d" * 32, "org": None, "user": _ALICE, "name": "Ocean", "key": "ocean"})
        connection.execute(theme, {"id": "e" * 32, "org": _ORG, "user": _LOCAL_PERSON, "name": "Ocean", "key": "ocean"})
        for duplicate in (
            {"id": "1" * 32, "org": _ORG, "user": _ALICE, "name": "OCEAN", "key": "ocean"},
            {"id": "2" * 32, "org": None, "user": _LOCAL_PERSON, "name": "ocean", "key": "ocean"},
        ):
            with pytest.raises(IntegrityError):
                with connection.begin_nested():
                    connection.execute(theme, duplicate)

    down = ScriptDirectory.from_config(_alembic_config(uri)).get_revision("b4e7d1a9c3f2").down_revision
    _downgrade_to(engine, uri, down)
    assert not _has_table(db_path, "doc_theme")
    _upgrade_to(engine, uri, "head")
    assert _has_table(db_path, "doc_theme")


def test_share_roles_backfill_what_each_could_do_before_and_go_on_downgrade(tmp_path, monkeypatch):
    """ENG-5283 (e5283a1b2c3d): every principal a project or a skill was
    shared with before roles keeps what it could do. A project's people,
    teams and everyone are editors. A skill's people and everyone are
    viewers, its teams editors, except beside everyone, where only
    skills.write_org changed it, so they are viewers. The downgrade drops
    the columns; the upgrade puts them back the same way."""
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    db_path = tmp_path / "share-roles.db"
    uri = _sqlite_uri(db_path)
    engine = create_engine(uri)
    run_schema_migrations(engine, uri)
    _downgrade_to(engine, uri, "b4e7d1a9c3f2")
    assert "org_role" not in {c["name"] for c in inspect(engine).get_columns("project_access")}

    team, person = str(uuid.UUID(int=10)), str(uuid.UUID(int=11))
    project = uuid.UUID(int=20).hex
    with engine.begin() as connection:
        connection.execute(
            text("INSERT INTO projects (id, name, path, is_active) VALUES (:id, 'shared', '', 0)"), {"id": project},
        )
        connection.execute(
            text(
                "INSERT INTO project_access (id, project_id, org_id, owner_user_id, org_allowed, allowed_team_ids,"
                " allowed_user_ids, shared_notice, is_default) VALUES (:id, :project, :org, :owner, 1, :teams,"
                " :users, 0, 0)"
            ),
            {"id": "a" * 32, "project": project, "org": _ORG, "owner": _ALICE,
             "teams": json.dumps([team]), "users": json.dumps([person])},
        )
        # A person's own General: private, shared with nobody.
        own = uuid.UUID(int=21).hex
        connection.execute(
            text("INSERT INTO projects (id, name, path, is_active) VALUES (:id, '_general-x', '', 0)"), {"id": own},
        )
        connection.execute(
            text(
                "INSERT INTO project_access (id, project_id, org_id, owner_user_id, org_allowed, allowed_team_ids,"
                " allowed_user_ids, shared_notice, is_default) VALUES (:id, :project, :org, :owner, 0, '[]', '[]',"
                " 0, 1)"
            ),
            {"id": "d" * 32, "project": own, "org": _ORG, "owner": _ALICE},
        )
        skill = text(
            "INSERT INTO skill_access (id, org_id, skill_slug, org_allowed, always_on, allowed_team_ids,"
            " allowed_user_ids) VALUES (:id, :org, :slug, :everyone, 0, :teams, :users)"
        )
        connection.execute(skill, {"id": "b" * 32, "org": _ORG, "slug": "team-skill", "everyone": 0,
                                   "teams": json.dumps([team]), "users": json.dumps([person])})
        connection.execute(skill, {"id": "c" * 32, "org": _ORG, "slug": "org-skill", "everyone": 1,
                                   "teams": json.dumps([team]), "users": "[]"})

    _upgrade_to(engine, uri, "head")

    def roles(table: str, where: str = "1=1") -> tuple:
        with engine.connect() as connection:
            row = connection.execute(
                text(f"SELECT org_role, team_roles, user_roles FROM {table} WHERE {where}")
            ).one()
        return row[0], json.loads(row[1]), json.loads(row[2])

    assert roles("project_access", "is_default = 0") == ("editor", {team: "editor"}, {person: "editor"})
    # Nobody but its owner gets a role on a person's own General: it names no
    # one, and everyone's role applies only with org_allowed, which it never has.
    assert roles("project_access", "is_default = 1") == ("editor", {}, {})
    assert roles("skill_access", "skill_slug = 'team-skill'") == ("viewer", {team: "editor"}, {person: "viewer"})
    assert roles("skill_access", "skill_slug = 'org-skill'") == ("viewer", {team: "viewer"}, {})

    _downgrade_to(engine, uri, "b4e7d1a9c3f2")
    for table in ("project_access", "skill_access"):
        assert not {"org_role", "team_roles", "user_roles"} & {c["name"] for c in inspect(engine).get_columns(table)}
    with engine.connect() as connection:
        assert connection.execute(text("SELECT count(*) FROM skill_access")).scalar_one() == 2


def test_builtin_projects_are_relabelled_my_workspace_and_back_on_downgrade(tmp_path, monkeypatch):
    """ENG-5823 (e5823c4d9a1f): each person's built-in project (slug
    ``_general-<id>``) reads as "My workspace" when it read "General", the
    earlier "Personal", or had no label. One its person renamed keeps its
    name, the slug never changes, and the org's General is left alone. The
    downgrade gives "General" back."""
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()

    db_path = tmp_path / "my-workspace.db"
    uri = _sqlite_uri(db_path)
    engine = create_engine(uri)
    run_schema_migrations(engine, uri)
    _downgrade_to(engine, uri, "a1c9e5766b24")

    rows = {
        "_general-aaa": None,
        "_general-bbb": "General",
        "_general-ccc": "Personal",
        "_general-ddd": "Scratch",
        "general": "General",
        "xgeneral-eee": "General",
    }
    with engine.begin() as connection:
        for index, (name, label) in enumerate(rows.items()):
            connection.execute(
                text(
                    "INSERT INTO projects (id, name, display_name, path, is_active, org_id)"
                    " VALUES (:id, :name, :label, '', 0, :org)"
                ),
                {"id": uuid.UUID(int=100 + index).hex, "name": name, "label": label, "org": _ORG},
            )

    def labels() -> dict:
        with engine.connect() as connection:
            return dict(
                connection.execute(text("SELECT name, display_name FROM projects WHERE org_id = :org"), {"org": _ORG}).all()
            )

    _upgrade_to(engine, uri, "head")
    assert labels() == {
        "_general-aaa": "My workspace",
        "_general-bbb": "My workspace",
        "_general-ccc": "My workspace",
        "_general-ddd": "Scratch",
        "general": "General",
        "xgeneral-eee": "General",
    }

    _downgrade_to(engine, uri, "a1c9e5766b24")
    assert labels() == {
        "_general-aaa": "General",
        "_general-bbb": "General",
        "_general-ccc": "General",
        "_general-ddd": "Scratch",
        "general": "General",
        "xgeneral-eee": "General",
    }
