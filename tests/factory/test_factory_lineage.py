"""The factory lineage migrates after the app's chain at every start, each on
its own version table. The app's chain keeps one head. The factory lineage may
hold several, as when two pull requests that each add a revision on the same
parent merge in either order, and a start upgrades it to every one."""

from __future__ import annotations

import os
import shutil
import sqlite3

import pytest
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine
from sqlmodel import SQLModel

from cowork.app_secret import SERVER_REFUSAL_PREFIX
from cowork.db import migrations
from cowork.db.migrations import _alembic_config, run_schema_migrations
from cowork.dev_setup import run_dev_setup
from cowork.factory import lineage
from cowork.factory.autogenerate import skip_factory_tables
from cowork.factory.backup import backup_path
from cowork.factory.connection_rules import migration_engine
from cowork.factory.contract import factory_newer_refusal_line
from cowork.factory.lineage import FactoryMigrationFailed
from cowork.factory.models import (
    FACTORY_METADATA,
    LIBRARY_TEXT_INDEX_TABLE,
    LIBRARY_TEXT_INDEX_TABLES,
    FactoryModel,
)
from cowork.factory.start import FactoryDataIsNewer, look_at_database, store_schema
from tests.factory.conftest import FactoryHome, LineageCopy

# These tests run the lineages from a first start.
pytestmark = pytest.mark.usefixtures("empty_factory_database")

FINDINGS_TABLES = {"factory_findings_sync", "factory_findings_handoffs"}
HARNESS_MEASUREMENT_TABLES = {
    "factory_anton_gateway_dispatches", "factory_codex_observations", "factory_codex_telemetry_gaps",
}
NEW_APP_REVISION = "9e8d7c6b5a40"
#: Two revisions that each name every head the build ships as their parent,
#: as two pull requests off one base write them. Each creates its own table.
SIBLING_TABLES = {"51b1e0000001": "factory_sibling_one", "51b1e0000002": "factory_sibling_two"}
SIBLINGS = tuple(sorted(SIBLING_TABLES))
#: The next revision after both siblings merged, which names both as its parents.
JOIN = "701e00000003"
NEWER_COMMIT = "c0ffee" + "0" * 34


def _app_head() -> str:
    (head,) = ScriptDirectory.from_config(_alembic_config("sqlite://")).get_heads()
    return head


#: A project's own Library folder's revision, on a branch of its own above the resume preview's ``a6e9c78b1510``.
LIBRARY_FOLDER_REVISION = "bd938e5909bb"
#: FACTORY.md's rollback of a project's own Library folder alone: the branch that holds its revision
#: ``bd938e5909bb``, the joins ``7a86acf07a58``, ``e325783e7cd2`` and ``977e2f33a454`` above it included, down to
#: its parent, the resume preview's ``a6e9c78b1510``. A plain downgrade to ``a6e9c78b1510`` would drop the base's
#: siblings too, and ``bd938e5909bb@-1`` is an ambiguous walk, since the joins above it have two parents.
LIBRARY_FOLDER_ROLLBACK = f"{LIBRARY_FOLDER_REVISION}@a6e9c78b1510"
#: The heads that rollback leaves, sorted: the base's own, the coordinator suggestions join ``33340991466e``, which
#: the preceding sidecar starts on.
LIBRARY_FOLDER_ROLLBACK_HEADS = ("33340991466e",)
#: The Start box's kept Mode picks' revision, on the Library page text index's ``2692017a9f83`` beside two siblings,
#: the work item repository picks' ``5761a1c0e7d2`` and the Library page text's ``9423255bc7fe``, which their own join
#: ``d4b45f5b380d`` closes.
PROJECT_MODES_REVISION = "7d3d4991bc6c"
#: FACTORY.md's rollback of the kept Mode picks alone: the branch that holds ``7d3d4991bc6c``, the joins
#: ``e6a6db0fb956`` and ``0cf4dd3ce92c`` above it included, down to its parent ``2692017a9f83``. A plain downgrade to ``2692017a9f83``
#: would drop the siblings too, and ``7d3d4991bc6c@-1`` is an ambiguous walk, since the join has two parents.
PROJECT_MODES_ROLLBACK = f"{PROJECT_MODES_REVISION}@2692017a9f83"
#: The heads that rollback leaves, sorted: the siblings' join, which the sidecar before the kept picks starts on, and
#: Claude Code folder trust's head ``1904052ee95b``, a branch of its own that the rollback keeps.
PROJECT_MODES_ROLLBACK_HEADS = ("1904052ee95b", "d4b45f5b380d")
#: Claude Code folder trust's head: the go's start line without Cowork's skills, ``1904052ee95b``, on the hosted tabs'
#: trust folders ``f9385735928f``, on the Project's answers ``c41d7e2a9b6f``, a branch of its own on the Library page
#: text index's ``2692017a9f83`` beside factory-m0's revisions on that parent, which the join ``e6a6db0fb956`` closes
#: with factory-m0's join ``0cf4dd3ce92c``.
CLAUDE_TRUST_REVISION = "1904052ee95b"
#: FACTORY.md's rollback of Claude Code folder trust alone: the branch that holds ``1904052ee95b``, the join
#: ``e6a6db0fb956`` above it and the launch failure folder ``b452265957dc`` above that included, down to its root's
#: parent ``2692017a9f83``. A plain downgrade to ``2692017a9f83`` would drop factory-m0's revisions on that parent
#: too, the kept Mode picks and the work item repository picks among them.
CLAUDE_TRUST_ROLLBACK = f"{CLAUDE_TRUST_REVISION}@2692017a9f83"
#: The heads that rollback leaves: factory-m0's, the kept Mode picks' join ``0cf4dd3ce92c``, which the sidecar before
#: Claude Code folder trust starts on.
CLAUDE_TRUST_ROLLBACK_HEADS = ("0cf4dd3ce92c",)
THREAD_TABLES = {"library_threads", "library_thread_replies"}
#: The revision of a Project's list of Claude Code sessions, the allowed sends to them and each mail's delivery, on
#: the coordinator's first start ``c31b48d256a9``. It sits above every branch, so each rollback of a branch first
#: drops what it added.
MESSAGE_SESSIONS_REVISION = "a94e0c6d17b3"
MESSAGE_SESSIONS_PARENT = "c31b48d256a9"
MESSAGE_SESSION_TABLES = {"factory_project_message_sessions", "factory_session_send_decisions"}
MESSAGE_SESSION_MAIL_COLUMNS = {("factory_mail", "peer_msg_id"), ("factory_mail", "delivery")}
#: The word index's tables, which its revision makes: the companion table, and the FTS5 table with the shadow
#: tables a contentless index keeps.
TEXT_INDEX_TABLES = {"library_page_texts", *LIBRARY_TEXT_INDEX_TABLES} - {f"{LIBRARY_TEXT_INDEX_TABLE}_content"}


def _factory_heads() -> tuple[str, ...]:
    """Every head of the factory lineage's script, sorted as ``lineage.factory_heads`` reads a version table."""
    return tuple(sorted(lineage.factory_script().get_heads()))


def _stored_factory_heads(*, store: FactoryHome) -> tuple[str, ...]:
    """The revisions the store's ``alembic_version_factory`` holds, sorted."""
    return tuple(sorted(version for (version,) in store.rows(sql="SELECT version_num FROM alembic_version_factory")))


def _table_names(*, store: FactoryHome) -> set[str]:
    return {name for (name,) in store.rows(sql="SELECT name FROM sqlite_master WHERE type='table'")}


def _factory_revisions() -> list[str]:
    return sorted(revision.revision for revision in lineage.factory_script().walk_revisions())


def _parents(*, script: ScriptDirectory, revision: str) -> tuple[str, ...]:
    """The revisions ``revision``'s file names as its ``down_revision``."""
    down_revision = script.get_revision(revision).down_revision
    if down_revision is None:
        return ()
    return (down_revision,) if isinstance(down_revision, str) else tuple(down_revision)


def _with_ancestors(*, script: ScriptDirectory, revision: str) -> set[str]:
    """``revision`` and every revision it descends from, read from each file's ``down_revision``."""
    found: set[str] = set()
    todo = [revision]
    while todo:
        current = todo.pop()
        if current not in found:
            found.add(current)
            todo.extend(_parents(script=script, revision=current))
    return found


def _heads_without(*revisions: str) -> tuple[str, ...]:
    """The lineage's heads once each of ``revisions`` and every revision that descends from one are gone, sorted, as
    downgrades along their branches below them leave them."""
    script = lineage.factory_script()
    kept = {
        name for name in _factory_revisions() if not set(revisions) & _with_ancestors(script=script, revision=name)
    }
    parents = {parent for name in kept for parent in _parents(script=script, revision=name)}
    return tuple(sorted(kept - parents))


def _upgrade_store(*, store: FactoryHome, revisions: tuple[str, ...]) -> None:
    """Apply the factory lineage up to each of ``revisions`` in turn, on the start's migration engine."""
    engine = migration_engine(db_uri=store.db_uri)
    try:
        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            for revision in revisions:
                command.upgrade(config, revision)
    finally:
        engine.dispose()


def _record_start_configs(*, monkeypatch) -> list[Config]:
    """Keep each config ``run_factory_migrations`` builds from here on, so a test reads
    the revisions ``env.py`` recorded as applied, in the order they applied."""
    original = lineage.factory_alembic_config
    configs: list[Config] = []

    def recorded() -> Config:
        configs.append(original())
        return configs[-1]

    monkeypatch.setattr(lineage, "factory_alembic_config", recorded)
    return configs


def _create_table(table: str) -> str:
    return f'op.create_table("{table}", sa.Column("id", sa.Integer(), primary_key=True))'


def _add_factory_revision(*, lineage_copy: LineageCopy, revision: str, parents: tuple[str, ...], upgrade: str) -> None:
    """Write a revision into the lineage copy whose ``upgrade()`` body is ``upgrade``.

    It names one parent as a string and several as a tuple, as ``alembic merge``
    writes a join. Its file name is the one ``LineageCopy.remove_revision`` removes.
    """
    down_revision = parents[0] if len(parents) == 1 else parents
    body = "\n".join(f"    {line}" for line in upgrade.strip().splitlines())
    (lineage_copy.folder / "versions" / f"{revision}_test.py").write_text(
        f'"""test revision {revision}"""\n'
        "from alembic import op\n"
        "import sqlalchemy as sa\n\n"
        f"revision = {revision!r}\n"
        f"down_revision = {down_revision!r}\n"
        "branch_labels = None\n"
        "depends_on = None\n\n\n"
        "def upgrade() -> None:\n"
        f"{body}\n\n\n"
        "def downgrade() -> None:\n"
        "    pass\n"
    )


def _add_siblings(*, lineage_copy: LineageCopy, failing: str | None = None) -> None:
    """Add both siblings on every head the build ships; ``failing`` raises in its upgrade instead."""
    shipped = _factory_heads()
    for revision, table in SIBLING_TABLES.items():
        upgrade = 'raise RuntimeError("the sibling fails")' if revision == failing else _create_table(table)
        _add_factory_revision(lineage_copy=lineage_copy, revision=revision, parents=shipped, upgrade=upgrade)


def _add_join(*, lineage_copy: LineageCopy) -> None:
    _add_factory_revision(
        lineage_copy=lineage_copy, revision=JOIN, parents=SIBLINGS, upgrade=_create_table("factory_join"),
    )


def _add_an_app_revision(*, tmp_path, monkeypatch) -> None:
    """Point the app's chain at a copy that holds one more revision, as a newer
    checkout that adds an app revision does. The revision creates ``added_probe``."""
    app_copy = tmp_path / "app_alembic"
    shutil.copytree(migrations._script_location(), app_copy, ignore=shutil.ignore_patterns("__pycache__"))
    (app_copy / "versions" / f"{NEW_APP_REVISION}_added.py").write_text(
        '"""a revision a newer checkout brought in"""\n'
        "from alembic import op\n"
        "import sqlalchemy as sa\n\n"
        f"revision = {NEW_APP_REVISION!r}\n"
        f"down_revision = {_app_head()!r}\n"
        "branch_labels = None\n"
        "depends_on = None\n\n\n"
        "def upgrade() -> None:\n"
        '    op.create_table("added_probe", sa.Column("id", sa.Integer(), primary_key=True))\n\n\n'
        "def downgrade() -> None:\n"
        '    op.drop_table("added_probe")\n'
    )
    monkeypatch.setattr(migrations, "_script_location", lambda: app_copy)


def test_the_apps_chain_has_one_head():
    assert len(ScriptDirectory.from_config(_alembic_config("sqlite://")).get_heads()) == 1


def test_the_factory_lineage_has_one_base():
    assert len(lineage.factory_script().get_bases()) == 1


@pytest.mark.parametrize("stored", _factory_revisions())
def test_a_store_at_any_factory_revision_reaches_every_head_applying_only_what_it_lacks(
    factory_home, monkeypatch, stored
):
    """A store at any revision of the script, the published heads among them,
    gets exactly the revisions that are neither ``stored`` nor its ancestors,
    each after its parents. They apply in the order ``run_factory_migrations``
    reads to name the revision that failed."""
    script = lineage.factory_script()
    _upgrade_store(store=factory_home, revisions=(stored,))
    assert _stored_factory_heads(store=factory_home) == (stored,)
    configs = _record_start_configs(monkeypatch=monkeypatch)

    lineage.run_factory_migrations(db_uri=factory_home.db_uri)

    (start,) = configs
    applied = start.attributes[lineage.APPLIED_REVISIONS_KEY]
    assert sorted(applied) == sorted(set(_factory_revisions()) - _with_ancestors(script=script, revision=stored))
    for position, revision in enumerate(applied):
        assert not set(_parents(script=script, revision=revision)) & set(applied[position:]), revision
    assert applied == lineage._pending_revisions(script=script, current=(stored,))
    assert _stored_factory_heads(store=factory_home) == _factory_heads()
    assert set(FACTORY_METADATA.tables) <= _table_names(store=factory_home)


def test_a_fresh_start_applies_both_siblings_and_holds_both_heads(factory_home, lineage_copy):
    _add_siblings(lineage_copy=lineage_copy)
    assert _factory_heads() == SIBLINGS

    run_dev_setup()

    assert _stored_factory_heads(store=factory_home) == SIBLINGS
    assert set(SIBLING_TABLES.values()) <= _table_names(store=factory_home)
    assert factory_home.rows(sql="SELECT factory_head FROM factory_lineage_commits ORDER BY id")[-1] == (
        ",".join(SIBLINGS),
    )


@pytest.mark.parametrize("stored", SIBLINGS)
def test_a_store_at_either_sibling_reaches_both_applying_only_the_other(
    factory_home, lineage_copy, monkeypatch, stored
):
    """A database that ran one pull request's branch meets factory-m0 after
    both merged: the start applies the other sibling alone."""
    _add_siblings(lineage_copy=lineage_copy)
    _upgrade_store(store=factory_home, revisions=(stored,))
    assert look_at_database(database=factory_home.database, db_uri=factory_home.db_uri).factory_pending
    configs = _record_start_configs(monkeypatch=monkeypatch)

    lineage.run_factory_migrations(db_uri=factory_home.db_uri)

    (start,) = configs
    (other,) = set(SIBLINGS) - {stored}
    assert start.attributes[lineage.APPLIED_REVISIONS_KEY] == [other]
    assert _stored_factory_heads(store=factory_home) == SIBLINGS
    assert set(SIBLING_TABLES.values()) <= _table_names(store=factory_home)
    assert not look_at_database(database=factory_home.database, db_uri=factory_home.db_uri).factory_pending


@pytest.mark.parametrize("stored", [SIBLINGS[:1], SIBLINGS[1:], SIBLINGS], ids=["first", "second", "both"])
def test_a_join_brings_a_store_at_either_sibling_or_both_to_the_join(
    factory_home, lineage_copy, monkeypatch, stored
):
    _add_siblings(lineage_copy=lineage_copy)
    _add_join(lineage_copy=lineage_copy)
    assert _factory_heads() == (JOIN,)
    _upgrade_store(store=factory_home, revisions=stored)
    assert _stored_factory_heads(store=factory_home) == stored
    configs = _record_start_configs(monkeypatch=monkeypatch)

    lineage.run_factory_migrations(db_uri=factory_home.db_uri)

    (start,) = configs
    assert start.attributes[lineage.APPLIED_REVISIONS_KEY] == [
        *(sibling for sibling in SIBLINGS if sibling not in stored), JOIN,
    ]
    assert _stored_factory_heads(store=factory_home) == (JOIN,)
    assert {"factory_join", *SIBLING_TABLES.values()} <= _table_names(store=factory_home)


@pytest.mark.parametrize("failing", SIBLINGS)
def test_a_failing_sibling_is_the_revision_the_failure_names(factory_home, lineage_copy, failing):
    """Whichever sibling alembic applies first, the failure names the one that
    raised, so the pending list runs in the upgrade's own order."""
    _add_siblings(lineage_copy=lineage_copy, failing=failing)

    with pytest.raises(FactoryMigrationFailed) as failure:
        lineage.run_factory_migrations(db_uri=factory_home.db_uri)

    assert failure.value.revision == failing


def test_a_failure_after_both_siblings_applied_names_both_heads(factory_home, lineage_copy, monkeypatch):
    """The step's last check fails after every revision applied. The failure
    names every head the step reached, as the lineage row names them, and not
    only the sibling alembic applied last."""
    _add_siblings(lineage_copy=lineage_copy)

    def failing_check(**_) -> None:
        raise RuntimeError("the check fails")

    monkeypatch.setattr(lineage, "check_foreign_keys", failing_check)

    with pytest.raises(FactoryMigrationFailed) as failure:
        lineage.run_factory_migrations(db_uri=factory_home.db_uri)

    assert failure.value.revision == ",".join(SIBLINGS)
    assert failure.value.error_class == "RuntimeError"


@pytest.mark.parametrize(("joined", "removed", "named"), [
    (False, SIBLINGS[1:], SIBLINGS[1]),
    (False, SIBLINGS, ", ".join(SIBLINGS)),
    (True, (JOIN,), JOIN),
], ids=["one-of-two-heads", "both-heads", "the-join"])
def test_a_store_holding_a_revision_the_build_lacks_is_still_refused(
    factory_home, lineage_copy, capsys, joined, removed, named
):
    """A store that ran a build with both siblings, or their join, meets a
    build that lacks some of them, as a branch made before the other merged
    does. The start refuses with the newer-data line, naming every revision
    it doesn't ship, and leaves the store's heads as they were."""
    _add_siblings(lineage_copy=lineage_copy)
    if joined:
        _add_join(lineage_copy=lineage_copy)
    run_dev_setup()
    held = _stored_factory_heads(store=factory_home)
    connection = factory_home.connect()
    try:
        with connection:
            connection.execute('UPDATE factory_lineage_commits SET "commit" = ?', (NEWER_COMMIT,))
    finally:
        connection.close()
    for revision in removed:
        lineage_copy.remove_revision(revision=revision)
    capsys.readouterr()

    with pytest.raises(FactoryDataIsNewer):
        run_dev_setup()

    refusals = [line for line in capsys.readouterr().err.splitlines() if line.startswith(SERVER_REFUSAL_PREFIX)]
    assert refusals == [factory_newer_refusal_line(commit=NEWER_COMMIT, revision=named)]
    assert _stored_factory_heads(store=factory_home) == held
    assert store_schema(database=factory_home.database, db_uri=factory_home.db_uri) == "newer"


@pytest.mark.parametrize(("tip", "insert", "read", "expected"), [
    (
        "bf61e84a20d9",
        "INSERT INTO factory_library_views (owner_user_id, unread_only, kind_tab) VALUES ('prior-user', 1, 'findings')",
        "SELECT owner_user_id, unread_only, kind_tab FROM factory_library_views",
        ("prior-user", 1, "findings"),
    ),
    (
        "863f40b5d671",
        "INSERT INTO factory_library_views (owner_user_id, unread_only, kind_tab) VALUES ('prior-user', 1, 'findings')",
        "SELECT owner_user_id, unread_only, kind_tab FROM factory_library_views",
        ("prior-user", 1, "findings"),
    ),
    (
        "0584b2e637c0",
        "INSERT INTO library_action_receipts (owner_user_id, request_id, project_id, action, fingerprint, created_at, changes) "
        "VALUES ('owner', 'already-applied', 'project', 'trash', 'digest', CURRENT_TIMESTAMP, '[]')",
        "SELECT request_id, fingerprint FROM library_action_receipts",
        ("already-applied", "digest"),
    ),
    (
        "9eb5813cef6f",
        "INSERT INTO library_pages (page_id, owner_user_id, project_id, kind, title, path, "
        "head_version, open_asks, created_at, updated_at, trashed_at) VALUES "
        "('trashed', 'owner', 'project', 'findings', 'Findings', 'findings.md', 1, 0, '2026-06-01', '2026-06-02', "
        "'2026-06-02')",
        "SELECT page_id, trashed_at FROM library_pages",
        ("trashed", "2026-06-02"),
    ),
    (
        "bc5b137184e2",
        "INSERT INTO library_pages (page_id, owner_user_id, project_id, kind, title, path, "
        "head_version, open_asks, created_at, updated_at, trashed_at) VALUES "
        "('trashed', 'owner', 'project', 'findings', 'Findings', 'findings.md', 1, 0, '2026-06-01', '2026-06-02', "
        "'2026-06-02')",
        "SELECT page_id, trashed_at FROM library_pages",
        ("trashed", "2026-06-02"),
    ),
    (
        # A page saved at the head published with the update page, and never trashed, keeps no Trash time.
        "9c3e5f1a2b7d",
        "INSERT INTO library_pages (page_id, owner_user_id, project_id, kind, title, path, "
        "head_version, open_asks, created_at, updated_at) VALUES "
        "('updated', 'owner', 'project', 'findings', 'Findings', 'findings.md', 2, 0, '2026-06-01', '2026-06-02')",
        "SELECT page_id, trashed_at FROM library_pages",
        ("updated", None),
    ),
    (
        "36799acc299a",
        "INSERT INTO factory_user_default_picks (owner_user_id, harness, model, effort, ultracode) "
        "VALUES ('alex', 'codex', 'previous-model', 'high', 0)",
        "SELECT owner_user_id, harness, model, effort, ultracode FROM factory_user_default_picks",
        ("alex", "codex", "previous-model", "high", 0),
    ),
    (
        "bc5b137184e2",
        "INSERT INTO asks (ask_id, user_id, project_id, source, kind, summary, questions, parts, secret, rules, "
        "messages_unchecked, changes, files, answerable_in, state, opened_at, handoff) "
        "VALUES ('sign-off', 'alex', 'alpha', 'sidecar', 'next_agent', 'Review', '[]', '[]', 0, '[]', "
        "0, '[]', '[]', '[]', 'open', CURRENT_TIMESTAMP, "
        """'{"kind":"sign_off","flow_agent":"review","report_written":true}')""",
        "SELECT ask_id, json_extract(handoff, '$.kind'), json_extract(handoff, '$.report_written') FROM asks",
        ("sign-off", "sign_off", 1),
    ),
    (
        "c6f39bddcce9",
        "INSERT INTO library_pages (page_id, owner_user_id, project_id, kind, title, path, "
        "head_version, open_asks, created_at, updated_at, trashed_at) VALUES "
        "('trashed', 'owner', 'project', 'note', 'Note', 'note.md', 1, 0, '2026-06-01', '2026-06-02', '2026-06-02')",
        "SELECT page_id, trashed_at FROM library_pages",
        ("trashed", "2026-06-02"),
    ),
    (
        "9eb5813cef6f",
        "INSERT INTO factory_dropped_rules (user_id, text_hash) VALUES ('saved-owner', 'existing-rule')",
        "SELECT user_id, text_hash FROM factory_dropped_rules",
        ("saved-owner", "existing-rule"),
    ),
    (
        "56817de38c73",
        "INSERT INTO factory_kind_of_work_seeds (owner_user_id) VALUES ('existing-owner')",
        "SELECT owner_user_id FROM factory_kind_of_work_seeds",
        ("existing-owner",),
    ),
    (
        "3c7a9e1d5b20",
        "INSERT INTO factory_kind_of_work_seeds (owner_user_id) VALUES ('seeded-owner')",
        "SELECT owner_user_id, json_array_length(kinds), "
        "EXISTS (SELECT 1 FROM json_each(kinds) WHERE value = 'pr_fix') FROM factory_kind_of_work_seeds",
        ("seeded-owner", 12, 0),
    ),
    (
        "56817de38c73",
        "INSERT INTO factory_kind_of_work_picks "
        "(id, owner_user_id, work_kind, harness, model, effort, ultracode, mode) "
        "VALUES ('saved', 'owner', 'tests', 'codex_engine', 'project-model', 'high', 0, 'manual')",
        "SELECT model, effort FROM factory_kind_of_work_picks WHERE id = 'saved'",
        ("project-model", "high"),
    ),
    (
        "b7f2c8104d96",
        "INSERT INTO engine_adapter_windows (launch_seq, session_id, after_seq, through_seq) "
        "VALUES (7, 'running-session', 2, 9)",
        "SELECT session_id, after_seq, through_seq FROM engine_adapter_windows WHERE launch_seq = 7",
        ("running-session", 2, 9),
    ),
    (
        "40e0b0680bfa",
        "INSERT INTO factory_agents_views (owner_user_id, work_item_id, harness, show_cost) "
        "VALUES ('owner', 'wi_7', 'codex_engine', 1)",
        "SELECT work_item_id, harness, show_cost FROM factory_agents_views WHERE owner_user_id = 'owner'",
        # The store has no work item 7, so the rekey clears a filter that names nothing.
        (None, "codex_engine", 1),
    ),
    (
        "56817de38c73",
        "INSERT INTO factory_kind_of_work_picks "
        "(id, owner_user_id, project_id, work_kind, harness, model, effort, ultracode, mode) "
        "VALUES ('override', 'owner', 'project', 'docs', 'codex_engine', 'gpt', 'none', 0, 'manual')",
        "SELECT project_id, harness, effort FROM factory_kind_of_work_picks WHERE id = 'override'",
        ("project", "codex_engine", "none"),
    ),
    (
        "ac8d2a9f704b",
        "INSERT INTO factory_worktrees (owner_user_id, session_id, position, kind, path, created_at, project_id) "
        "VALUES ('owner', 'coord-1', 0, 'project_folder', '/tmp/project', '2026-12-06 00:00:00', 'project')",
        "SELECT session_id, kind, project_id, work_item_id, root_path FROM factory_worktrees",
        ("coord-1", "project_folder", "project", None, None),
    ),
])
def test_upgrades_preserve_published_data(factory_home, tip, insert, read, expected):
    from alembic import command

    from cowork.factory.connection_rules import migration_engine

    engine = migration_engine(db_uri=factory_home.db_uri)
    try:
        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            command.upgrade(config, tip)
            connection.exec_driver_sql(insert)
        lineage.run_factory_migrations(db_uri=factory_home.db_uri)
        assert factory_home.rows(sql=read) == [expected]
    finally:
        engine.dispose()


def test_the_library_folder_revision_keys_each_page_and_its_rollback_keeps_the_pages_cowork_made(factory_home):
    """An upgrade from the preceding head, the resume preview's, keys each page's path as its
    volume's rule does, which keeps the lowercase ASCII path every earlier page has as it
    is, and marks its file as Cowork's. The rollback drops the folder tables
    and both columns. It keeps each page Cowork made, and deletes each page
    listed from a project's own folder, which the preceding build can't place,
    with its versions, the blobs only they name, and its tray notes and sends.
    A blob a memory slot's version names stays. The next upgrade keys the kept
    page again."""
    from alembic import command
    from sqlalchemy import inspect

    from cowork.factory.connection_rules import migration_engine
    from cowork.factory.library_contracts import NameFolding

    # The path ``initial_path`` makes, the only kind of path a page has before the revision.
    path = "findings/2026-12-04-resume-pg_" + "a" * 32 + ".md"
    added = {"factory_project_library_folders", "library_unlisted_files"}
    engine = migration_engine(db_uri=factory_home.db_uri)

    def page_columns(connection) -> set[str]:
        return {column["name"] for column in inspect(connection).get_columns("library_pages")}

    try:
        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            command.upgrade(config, "a6e9c78b1510")
            connection.exec_driver_sql(
                "INSERT INTO library_pages (page_id, owner_user_id, project_id, kind, title, path, head_version, "
                "open_asks, created_at, updated_at) VALUES ('pg_kept', 'owner', 'project', 'findings', 'Resume', ?, "
                "1, 0, '2026-12-04', '2026-12-04')", (path,),
            )
        lineage.run_factory_migrations(db_uri=factory_home.db_uri)
        keyed = [("pg_kept", path, NameFolding().key(path=path), "cowork")]
        assert factory_home.rows(sql="SELECT page_id, path, path_key, file_origin FROM library_pages") == keyed
        assert NameFolding().key(path=path) == path

        listed = "reports/Q4 review/Notes.md"
        shared, own, slot = "s" * 64, "l" * 64, "m" * 64
        with engine.begin() as connection:
            run = connection.exec_driver_sql
            run("INSERT INTO page_blobs (sha256, body) VALUES (?, 'shared'), (?, 'listed only'), "
                "(?, 'listed and a memory slot')", (shared, own, slot))
            run(
                "INSERT INTO library_pages (page_id, owner_user_id, project_id, kind, title, path, path_key, "
                "file_origin, head_version, open_asks, created_at, updated_at) VALUES ('pg_listed', 'owner', "
                "'project', 'source', 'Notes', ?, ?, 'folder', 3, 0, '2026-12-04', '2026-12-04')",
                (listed, NameFolding().key(path=listed)),
            )
            run(
                "INSERT INTO page_versions (page_id, version, sha256, actor, created_at) VALUES "
                "('pg_kept', 1, ?, '{}', '2026-12-04'), ('pg_listed', 1, ?, '{}', '2026-12-04'), "
                "('pg_listed', 2, ?, '{}', '2026-12-04'), ('pg_listed', 3, ?, '{}', '2026-12-04')",
                (shared, shared, own, slot),
            )
            run(
                "INSERT INTO factory_memory_slot_versions (project_key, slot, version, sha256, actor, created_at) "
                "VALUES ('project', 'rules', 1, ?, '{}', '2026-12-04')", (slot,),
            )
            run(
                "INSERT INTO library_tray_notes (note_id, owner_user_id, project_id, page_id, request_id, anchor, "
                "created_at) VALUES ('tn_kept', 'owner', 'project', 'pg_kept', 'r1', '{}', '2026-12-04'), "
                "('tn_listed', 'owner', 'project', 'pg_listed', 'r2', '{}', '2026-12-04')"
            )
            run(
                "INSERT INTO library_tray_sends (send_id, owner_user_id, project_id, page_id, session_id, agent_name, "
                "harness, state, inline, parts, spans, created_at, updated_at) VALUES ('snd_listed', 'owner', "
                "'project', 'pg_listed', 'start-12', 'Start', 'claude_code', 'sent', 0, '[]', '[]', '2026-12-04', "
                "'2026-12-04')"
            )
            run(
                "INSERT INTO library_tray_send_notes (send_id, note_id, position, resolved_version, line) VALUES "
                "('snd_listed', 'tn_listed', 0, 2, 1)"
            )

        with engine.begin() as connection:
            config.attributes["connection"] = connection
            assert added <= set(inspect(connection).get_table_names())
            command.downgrade(config, LIBRARY_FOLDER_ROLLBACK)
            assert lineage.factory_heads(connection=connection) == LIBRARY_FOLDER_ROLLBACK_HEADS
            # Every other revision stays, the repository facts', the send checks' and the tray reopen's among them,
            # with their tables and columns.
            assert {"factory_memory_sources", "factory_send_records"} <= set(inspect(connection).get_table_names())
            send_columns = {column["name"] for column in inspect(connection).get_columns("library_tray_sends")}
            assert {"check_due_at", "reopen_ask_id"} <= send_columns
            # The tray reopen check's revision builds on the join this rollback drops, so the rollback drops it first.
            assert "reopen_transcript_missing_at" not in send_columns
            assert not added & set(inspect(connection).get_table_names())
            assert not {"path_key", "file_origin"} & page_columns(connection)

            def rows(sql: str) -> list[tuple]:
                return [tuple(row) for row in connection.exec_driver_sql(sql).all()]

            assert rows("SELECT page_id, path FROM library_pages") == [("pg_kept", path)]
            assert rows("SELECT page_id, version FROM page_versions") == [("pg_kept", 1)]
            assert rows("SELECT sha256 FROM page_blobs ORDER BY sha256") == [(slot,), (shared,)]
            assert rows("SELECT note_id FROM library_tray_notes") == [("tn_kept",)]
            assert rows("SELECT send_id FROM library_tray_sends") == []
            assert rows("SELECT send_id FROM library_tray_send_notes") == []

        lineage.run_factory_migrations(db_uri=factory_home.db_uri)
        assert factory_home.rows(sql="SELECT page_id, path, path_key, file_origin FROM library_pages") == keyed
    finally:
        engine.dispose()


def test_the_library_folder_rollback_marks_each_page_cowork_made_in_an_own_folder_for_its_publish(
    factory_home, factory_work_item_project,
):
    """The preceding build places every page's file in the store's Library
    folder. The rollback marks each page Cowork made in a project with its
    own Library folder as waiting for its publish, at its head, so that
    build's start writes the head there rather than keep an older copy as an
    outside edit. A page in a project with no folder of its own is left as
    it is."""
    from uuid import UUID

    from alembic import command

    from cowork.factory.connection_rules import migration_engine

    def page(page_id: str, project_id: str) -> tuple:
        path = f"findings/2026-12-04-f-{page_id}.md"
        return (page_id, "owner", project_id, "findings", "F", path, path, 3)

    engine = migration_engine(db_uri=factory_home.db_uri)
    try:
        lineage.run_factory_migrations(db_uri=factory_home.db_uri)
        with engine.begin() as connection:
            run = connection.exec_driver_sql
            run(
                "INSERT INTO factory_project_library_folders (project_id, owner_user_id, folder, saved_at, "
                "folds_case, folds_normalization) VALUES (?, 'owner', '/notes', '2026-12-04', 1, 1)",
                (UUID(factory_work_item_project).hex,),
            )
            for row in (page("pg_moved", factory_work_item_project), page("pg_store", "another-project")):
                run(
                    "INSERT INTO library_pages (page_id, owner_user_id, project_id, kind, title, path, path_key, "
                    "head_version, open_asks, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, "
                    "'2026-12-04', '2026-12-04')", row,
                )
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            command.downgrade(config, LIBRARY_FOLDER_ROLLBACK)
            assert [tuple(row) for row in run("SELECT page_id, pending_version FROM library_pages ORDER BY page_id")] == [
                ("pg_moved", 3), ("pg_store", None),
            ]
    finally:
        engine.dispose()


@pytest.mark.parametrize("first_writer", ["external", "user"])
def test_the_library_folder_rollback_keeps_a_page_whose_file_the_save_found_as_a_page_of_the_store(
    factory_home, factory_work_item_project, tmp_path, first_writer,
):
    """A page Cowork made before the Save whose file the Save found at its path in the folder, the person's file
    (``file_origin`` ``folder``), is still a page Cowork made. The rollback keeps it with its versions, waiting for
    its publish at its head in the store's Library folder, as it keeps every page Cowork made, while a page a
    listing made goes, whichever writer its version 1 names, since its path is the person's file's own. Both files
    stay in the person's folder as they were."""
    from alembic import command

    from cowork.factory.connection_rules import migration_engine
    from tests.factory.conftest import _set_folder
    from tests.factory.test_library_project_folder import (
        _copy, _list_file, _name_the_person_as_first_writer, _put, _row, _store_page,
    )

    db_uri = factory_home.db_uri
    lineage.run_factory_migrations(db_uri=db_uri)
    found = _store_page(db_uri=db_uri, project_id=factory_work_item_project, body=b"# Finding\n")
    path = _row(db_uri=db_uri, page_id=found).path
    folder = tmp_path / "notes"
    found_file = _put(folder=folder, path=path, body=b"# Finding\n")
    _set_folder(db_uri=db_uri, project_id=factory_work_item_project, folder=folder)
    assert _copy(factory_home=factory_home, project_id=factory_work_item_project, folder=folder) == 0
    listed_file = _put(folder=folder, path="plans/plan.md", body=b"# Plan\n")
    listed = _list_file(db_uri=db_uri, project_id=factory_work_item_project, path="plans/plan.md", body=b"# Plan\n")
    if first_writer == "user":
        _name_the_person_as_first_writer(db_uri=db_uri, page_id=listed)
    assert sorted(factory_home.rows(sql="SELECT path, file_origin FROM library_pages")) == [
        (path, "folder"), ("plans/plan.md", "folder"),
    ]

    engine = migration_engine(db_uri=db_uri)
    try:
        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            command.downgrade(config, LIBRARY_FOLDER_ROLLBACK)

            def rows(sql: str) -> list[tuple]:
                return [tuple(row) for row in connection.exec_driver_sql(sql).all()]

            assert rows("SELECT page_id, path, head_version, pending_version FROM library_pages") == [
                (found, path, 1, 1),
            ]
            assert rows("SELECT page_id, version FROM page_versions") == [(found, 1)]
    finally:
        engine.dispose()
    assert (found_file.read_bytes(), listed_file.read_bytes()) == (b"# Finding\n", b"# Plan\n")


def test_the_library_folder_rollback_of_a_store_with_no_own_folder_never_looks_for_its_library_folder(
    factory_home, monkeypatch,
):
    """A store none of whose projects has a Library folder of its own holds no pasted image to copy back, so its
    rollback never reads the app's settings for the store's Library folder. Every later rollback that passes the
    Library folder's revision runs that copy, so a later build that changes those settings can't fail it. The live
    Library module binds the settings at import, so the test patches both bindings, and it fails whichever one the
    rollback reads."""
    from alembic import command

    from cowork.common.settings import app_settings
    from cowork.factory import library as live_library
    from cowork.factory.connection_rules import migration_engine

    def unread():
        raise AssertionError("the rollback looked for the store's Library folder")

    lineage.run_factory_migrations(db_uri=factory_home.db_uri)
    engine = migration_engine(db_uri=factory_home.db_uri)
    try:
        with engine.begin() as connection, monkeypatch.context() as patch:
            patch.setattr(app_settings, "get_app_settings", unread)
            patch.setattr(live_library, "get_app_settings", unread)
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            command.downgrade(config, LIBRARY_FOLDER_ROLLBACK)
            assert lineage.factory_heads(connection=connection) == LIBRARY_FOLDER_ROLLBACK_HEADS
    finally:
        engine.dispose()


def test_the_library_folder_rollback_keeps_a_listed_page_whose_head_never_reached_its_file(
    factory_home, factory_work_item_project, tmp_path,
):
    """A save from the window of a listed page while its folder was away, as on a drive the person unplugged,
    waits as a pending write and is in no file. The rollback keeps that page, with its versions and its tray note,
    as a page of the store's Library folder at a path the preceding build places there, under its own kind and
    waiting for its publish at its head. A listed page whose file holds its head goes, and its file stays. The
    next upgrade keys the kept page, and a start's recovery writes its head to its file in the store's folder."""
    from datetime import UTC, datetime
    from types import SimpleNamespace

    from alembic import command

    from cowork.factory import library
    from cowork.factory.connection_rules import migration_engine
    from cowork.factory.library_contracts import PageActor
    from cowork.factory.models import LibraryPageRow
    from cowork.factory.write_path import write_transaction
    from tests.factory.test_library_project_folder import OWNER, _list_file, _put, _set_folder

    db_uri = factory_home.db_uri
    lineage.run_factory_migrations(db_uri=db_uri)
    folder = tmp_path / "notes"
    folder.mkdir()
    _set_folder(db_uri=db_uri, project_id=factory_work_item_project, folder=folder)
    plan_file = _put(folder=folder, path="plans/plan.md", body=b"# Plan\n")
    readme_file = _put(folder=folder, path="README.md", body=b"# Team\n")
    plan = _list_file(db_uri=db_uri, project_id=factory_work_item_project, path="plans/plan.md", body=b"# Plan\n")
    readme = _list_file(
        db_uri=db_uri, project_id=factory_work_item_project, path="README.md", body=b"# Team\n", kind="readme",
    )
    typed = b"# Plan\n\nAn hour of the person's work, typed in the window.\n"
    with write_transaction(db_uri=db_uri) as session:
        # The window's save, kept while the folder was away; its publish never ran.
        row = session.get(LibraryPageRow, plan)
        library._save_version(
            session=session, page=row, body=typed, actor=PageActor(kind="user", id=OWNER), base_version=1,
            at=datetime.now(UTC),
        )
    store_path = f"source/2026-12-04-listed-{plan}.md"

    engine = migration_engine(db_uri=db_uri)
    try:
        with engine.begin() as connection:
            connection.exec_driver_sql(
                "INSERT INTO library_tray_notes (note_id, owner_user_id, project_id, page_id, request_id, anchor, "
                "created_at) VALUES ('tn_plan', 'owner', ?, ?, 'r1', '{}', '2026-12-04'), "
                "('tn_readme', 'owner', ?, ?, 'r2', '{}', '2026-12-04')",
                (factory_work_item_project, plan, factory_work_item_project, readme),
            )
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            command.downgrade(config, LIBRARY_FOLDER_ROLLBACK)

            def rows(sql: str) -> list[tuple]:
                return [tuple(row) for row in connection.exec_driver_sql(sql).all()]

            kept = rows("SELECT page_id, project_id, kind, path, head_version, pending_version FROM library_pages")
            assert kept == [(plan, factory_work_item_project, "source", store_path, 2, 2)]
            assert rows("SELECT page_id, version FROM page_versions ORDER BY version") == [(plan, 1), (plan, 2)]
            assert rows("SELECT note_id, page_id FROM library_tray_notes") == [("tn_plan", plan)]
        # The preceding build places a page's file at <kind>/<name> in its project's folder in the store, by the
        # rule this build keeps for a project with no folder of its own.
        store = library.store_library_folder(db_uri=db_uri)
        location = library._store_page_location(
            store=store, page=SimpleNamespace(path=store_path, kind="source", project_id=factory_work_item_project),
        )
        assert location.path() == store / factory_work_item_project / "source" / f"2026-12-04-listed-{plan}.md"
        assert (plan_file.read_bytes(), readme_file.read_bytes()) == (b"# Plan\n", b"# Team\n")

        lineage.run_factory_migrations(db_uri=db_uri)
        assert factory_home.rows(sql="SELECT page_id, path, path_key, file_origin, pending_version FROM library_pages") == [
            (plan, store_path, store_path, "cowork", 2),
        ]
        library.recover_pending_pages(db_uri=db_uri)
        assert location.path().read_bytes() == typed
        assert factory_home.rows(sql="SELECT pending_version FROM library_pages") == [(None,)]
    finally:
        engine.dispose()


@pytest.mark.parametrize(("history", "kept"), [
    # An editor's save, a git pull or a sync lands between the window save's check and its publish.
    ("edit_lands_at_the_publish", True),
    # The folder is away while the window saves, and a sync changes the file there before it comes back.
    ("folder_away_and_edited_elsewhere", True),
    # The person saves again from the window over the outside edit that took the first save's place.
    ("saved_again_over_the_edit", True),
    # A save that reached its file, which the person's editor changed later: kept too, since nothing tells it apart.
    ("saved_then_edited", True),
    ("saved", False),
    ("edited", False),
])
def test_the_library_folder_rollback_keeps_a_listed_page_whose_window_save_an_outside_edit_landed_on(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, history, kept,
):
    """An outside edit that lands before a window save's publish is kept as an ``external`` version on top of the
    save and clears its pending marker, so the typed text lives only in the save's version. The rollback keeps
    every listed page with an outside edit right on top of a version from Cowork, as a page of the store's Library
    folder with all its versions, so the typed text stays in the store and the preceding build's start writes the
    head to the page's file there. A page whose head is its last save from the window, or that holds only outside
    edits, goes, and its file stays as it is."""
    from alembic import command

    from cowork.factory import library
    from cowork.factory.connection_rules import migration_engine
    from tests.factory.test_library_own_folder_files import _edit, _lands_after_the_check, _listed, _own_folder, _save
    from tests.factory.test_library_project_folder import _row

    db_uri = factory_home.db_uri
    project = factory_work_item_project
    lineage.run_factory_migrations(db_uri=db_uri)
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    page_id, file = _listed(db_uri=db_uri, project_id=project, folder=folder, path="plan.md", body=b"# Plan\n")
    typed = "# Plan\n\nAn hour of the person's work, typed in the window.\n"
    pulled = b"# Plan\n\nA teammate's line that a git pull brought in.\n"
    if history in ("edit_lands_at_the_publish", "saved_again_over_the_edit"):
        with monkeypatch.context() as patch:
            _lands_after_the_check(monkeypatch=patch, file=file, body=pulled)
            _save(db_uri=db_uri, page_id=page_id, base_version=1, markdown=typed)
        library.check_page_file(db_uri=db_uri, page_id=page_id)
        if history == "saved_again_over_the_edit":
            _save(db_uri=db_uri, page_id=page_id, base_version=3, markdown=pulled.decode() + "\nA later save.\n")
    elif history == "folder_away_and_edited_elsewhere":
        away = folder.with_name("away")
        folder.rename(away)
        _save(db_uri=db_uri, page_id=page_id, base_version=1, markdown=typed)
        (away / "plan.md").write_bytes(pulled)
        away.rename(folder)
        library.recover_pending_pages(db_uri=db_uri)
    elif history in ("saved_then_edited", "saved"):
        _save(db_uri=db_uri, page_id=page_id, base_version=1, markdown=typed)
        assert file.read_bytes() == typed.encode()
        if history == "saved_then_edited":
            _edit(file=file, body=pulled)
            library.check_page_file(db_uri=db_uri, page_id=page_id)
    else:
        _edit(file=file, body=pulled)
        library.check_page_file(db_uri=db_uri, page_id=page_id)
    row = _row(db_uri=db_uri, page_id=page_id)
    assert row.pending_version is None
    on_disk = file.read_bytes()
    if history != "saved":
        assert b"An hour" not in on_disk
    head = row.head_version

    engine = migration_engine(db_uri=db_uri)
    try:
        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            command.downgrade(config, LIBRARY_FOLDER_ROLLBACK)
            pages = [tuple(r) for r in connection.exec_driver_sql(
                "SELECT page_id, path, head_version, pending_version FROM library_pages",
            ).all()]
            bodies = [bytes(r[0]) for r in connection.exec_driver_sql(
                "SELECT b.body FROM page_versions v JOIN page_blobs b ON b.sha256 = v.sha256 WHERE v.page_id = ? "
                "ORDER BY v.version", (page_id,),
            ).all()]
        assert file.read_bytes() == on_disk
        if not kept:
            assert (pages, bodies) == ([], [])
            return
        store_path = f"source/2026-12-04-listed-{page_id}.md"
        assert pages == [(page_id, store_path, head, head)]
        assert len(bodies) == head and bodies[1] == typed.encode()

        lineage.run_factory_migrations(db_uri=db_uri)
        library.recover_pending_pages(db_uri=db_uri)
        store_file = library.store_library_folder(db_uri=db_uri) / project / store_path
        assert store_file.read_bytes() == bodies[-1]
        assert file.read_bytes() == on_disk
    finally:
        engine.dispose()


def test_upgrade_removes_only_overrides_for_deleted_projects(factory_home, factory_work_item_project):
    from uuid import uuid4

    from alembic import command

    from cowork.factory.connection_rules import migration_engine

    engine = migration_engine(db_uri=factory_home.db_uri)
    try:
        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            command.upgrade(config, "7ef83cb0d260")
            for row_id, project_id in [
                ("personal", None), ("valid", factory_work_item_project), ("deleted", str(uuid4())),
            ]:
                connection.exec_driver_sql(
                    "INSERT INTO factory_kind_of_work_picks (id, owner_user_id, project_id, work_kind, harness, ultracode, mode) "
                    "VALUES (?, 'owner', ?, 'tests', 'codex_engine', 0, 'manual')", (row_id, project_id),
                )
        lineage.run_factory_migrations(db_uri=factory_home.db_uri)
        assert factory_home.rows(sql="SELECT id FROM factory_kind_of_work_picks ORDER BY id") == [("personal",), ("valid",)]
    finally:
        engine.dispose()


def test_upgrade_follows_claude_families_only_for_exact_shipped_picks(factory_home, factory_work_item_project):
    import json

    from cowork.factory.kind_of_work import seed_kind_of_work

    _upgrade_store(store=factory_home, revisions=("feac0d64feaf",))
    opus, sonnet, sol = "claude-opus-5-5", "claude-sonnet-5-5", "gpt-sol-6-1"
    claude = "claude_code", "own_login"
    # An existing owner received all thirteen rows before the upgrade.
    shipped = {
        "feature": (*claude, opus, "high", 0, "manual"),
        "small_fix": (*claude, sonnet, "medium", 0, "manual"),
        "debug": (*claude, opus, "xhigh", 0, "manual"),
        "pr_review": ("codex_engine", None, sol, "high", 0, "manual"),
        "pr_fix": (*claude, opus, "high", 0, "manual"),
        "refactor": (*claude, opus, "high", 0, "manual"),
        "tests": ("codex_engine", None, sol, "medium", 0, "auto"),
        "docs": (*claude, sonnet, "low", 0, "auto"),
        "dependency_update": ("codex_engine", None, sol, "low", 0, "auto"),
        "security": (*claude, opus, "max", 0, "manual"),
        "ops": (*claude, sonnet, "medium", 0, "manual"),
        "architecture": (*claude, opus, "xhigh", 1, "manual"),
        "general": ("anton", None, sonnet, "medium", 0, "manual"),
    }
    rows = [(kind, "alex", None, kind, *pick) for kind, pick in shipped.items()]
    rows.extend([
        ("edited", "alex", factory_work_item_project, "feature", *claude, opus, "max", 0, "manual"),
        ("reset", "alex", factory_work_item_project, "docs", *shipped["docs"]),
        ("other", "blair", None, "debug", *shipped["debug"]),
        # A single differing field must protect a row, even one from an older or unsupported harness.
        ("harness", "blair", None, "feature", "other", "own_login", opus, "high", 0, "manual"),
        ("path", "blair", None, "refactor", "claude_code", "mindshub", opus, "high", 0, "manual"),
        ("model", "blair", None, "pr_fix", *claude, "claude-opus-5-4", "high", 0, "manual"),
        ("family", "blair", None, "security", *claude, sonnet, "max", 0, "manual"),
        ("cleared", "blair", None, "small_fix", *claude, sonnet, None, 0, "manual"),
        ("mode", "blair", None, "docs", *claude, sonnet, "low", 0, "manual"),
        ("ultracode", "blair", None, "architecture", *claude, opus, "xhigh", 0, "manual"),
        ("kind", "blair", None, "tests", *shipped["feature"]),
    ])
    columns = "id, owner_user_id, project_id, work_kind, harness, launch_mode, model, effort, ultracode, mode"
    for row in rows:
        factory_home.execute(sql=f"INSERT INTO factory_kind_of_work_picks ({columns}) VALUES (?,?,?,?,?,?,?,?,?,?)",
                             parameters=row)
    # Blair also removed some rows. The seed prevents them from reappearing.
    kinds = json.dumps(list(shipped))
    for owner in ("alex", "blair"):
        factory_home.execute(sql="INSERT INTO factory_kind_of_work_seeds (owner_user_id, kinds) VALUES (?, ?)",
                             parameters=(owner, kinds))
    factory_home.execute(
        sql="INSERT INTO factory_user_default_picks (owner_user_id, harness, model, effort, ultracode) "
            "VALUES ('alex', 'claude_code', ?, 'high', 0)", parameters=(opus,),
    )

    lineage.run_factory_migrations(db_uri=factory_home.db_uri)

    aliases = {
        "feature": "opus", "debug": "opus", "pr_fix": "opus", "refactor": "opus", "security": "opus",
        "architecture": "opus", "small_fix": "sonnet", "docs": "sonnet", "ops": "sonnet", "reset": "sonnet",
        "other": "opus",
    }
    expected = sorted((key, *scope, aliases.get(key, model), effort, ultra, mode)
                      for key, *scope, model, effort, ultra, mode in rows)
    read = f"SELECT {columns} FROM factory_kind_of_work_picks ORDER BY id"
    assert factory_home.rows(sql=read) == expected
    assert factory_home.rows(sql="SELECT owner_user_id, kinds FROM factory_kind_of_work_seeds ORDER BY owner_user_id") == [
        ("alex", kinds), ("blair", kinds),
    ]
    defaults = "SELECT owner_user_id, harness, model, effort, ultracode FROM factory_user_default_picks"
    assert factory_home.rows(sql=defaults) == [("alex", "claude_code", opus, "high", 0)]

    # A later save that matches the old default exactly must survive the next startup.
    factory_home.execute(sql="UPDATE factory_kind_of_work_picks SET model = ? WHERE id = 'feature'", parameters=(opus,))
    saved = factory_home.rows(sql=read)
    lineage.run_factory_migrations(db_uri=factory_home.db_uri)
    for owner in ("alex", "blair"):
        seed_kind_of_work(db_uri=factory_home.db_uri, owner=owner)
    assert factory_home.rows(sql=read) == saved


def test_notifier_rollback_preserves_start_hook_engine_and_telemetry_state(factory_home, factory_work_item_project):
    from alembic import command
    from sqlalchemy import MetaData, Table, inspect, select

    from cowork.factory.ask_records import Ask, ask_row
    from cowork.factory.connection_rules import migration_engine
    from cowork.factory.event_stream import append_in_transaction
    from cowork.factory.events import HarnessPick, SessionLaunching, SessionLaunchingData
    from cowork.factory.records import launch_pick
    from cowork.factory.write_path import write_transaction

    engine = migration_engine(db_uri=factory_home.db_uri)
    digest = "8" * 64
    pending_restore = (
        '{"harness_session_id":"conversation","at":"2026-12-05T12:00:00Z",'
        '"prompt_id":null,"data":{"cwd":"/repo"}}'
    )
    try:
        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            # Seed through the application at the head published before the notifier.
            command.upgrade(config, "b7f2c8104d96")
            # Only the seed uses current ORM mappings. Restore the original schema before testing
            # the upgrade and rollback with the rows that the published head could actually store.
            seed_columns = (("asks", "update_page_id", "VARCHAR"),
                            ("factory_events", "skill_bundle_digest", "VARCHAR(64)"),
                            ("factory_events", "turn_index", "INTEGER"),
                            ("factory_mail", "manually_delivered_at", "DATETIME"),
                            ("factory_mail", "original_to_session", "VARCHAR"),
                            ("factory_mail", "prior_wake_session", "VARCHAR"),
                            ("factory_session_records", "update_page_id", "VARCHAR"),
                            ("factory_session_records", "parent_session_id", "VARCHAR"),
                            ("factory_session_records", "finished_at", "DATETIME"),
                            ("factory_session_records", "anton_mindshub_used", "BOOLEAN NOT NULL DEFAULT 0"),
                            ("factory_session_records", "anton_usage_after", "DATETIME"),
                            ("factory_session_records", "anton_partial_history", "BOOLEAN NOT NULL DEFAULT 0"),
                            ("factory_session_records", "anton_uncorrelated_dispatch", "BOOLEAN NOT NULL DEFAULT 0"),
                            ("factory_session_records", "verified_launch_item", "BOOLEAN NOT NULL DEFAULT 0"))
            for table, column, type_ in seed_columns:
                connection.exec_driver_sql(f"ALTER TABLE {table} ADD COLUMN {column} {type_}")
        # The historical ask schema cannot serve the current broker's relaunch query.
        # Seed the launch and its session record before adding the historical ask rows below.
        with write_transaction(db_uri=factory_home.db_uri) as session:
            pick = HarnessPick(harness="claude_code", launch_mode="own_login", mode="manual")
            append_in_transaction(session=session, event=SessionLaunching(
                user_id="owner", project_id=factory_work_item_project, session_id="telemetry",
                harness="claude_code", source="launcher", data=SessionLaunchingData(
                    name="Telemetry", flow_agent="start_work", mode="manual", launch=launch_pick(launched=pick),
                    started_by="user",
                ),
            ))
        with engine.begin() as connection:
            config.attributes["connection"] = connection
            for table, column, _ in seed_columns:
                connection.exec_driver_sql(f"ALTER TABLE {table} DROP COLUMN {column}")
            connection.exec_driver_sql(
                "INSERT INTO factory_pending_claude_observations "
                "(session_id, launch_seq, digest, prompt_id, at, observation) "
                "VALUES ('telemetry', 1, 'digest', 'prompt', CURRENT_TIMESTAMP, '{}')"
            )
            connection.exec_driver_sql(
                "INSERT INTO factory_claude_managed_settings (session_id, launch_seq, at, settings) "
                "VALUES ('telemetry', 1, CURRENT_TIMESTAMP, '{}')"
            )
            ask = Ask(ask_id="start-box", kind="next_agent", summary="Start work", answerable_in=["inbox"])
            row = ask_row(ask=ask, source="sidecar", user_id="owner", project_id="project")
            row.start_request_digest = digest
            asks = Table("asks", MetaData(), autoload_with=connection)
            connection.execute(asks.insert(), row.model_dump(include=set(asks.c.keys())))
            launch_seq = connection.exec_driver_sql(
                "SELECT seq FROM factory_events WHERE session_id = 'telemetry' AND kind = 'session.launching'"
            ).scalar_one()
            permission = Ask(ask_id="permission", kind="permission", summary="Read file", answerable_in=["tab"],
                             session_id="telemetry", harness="claude_code")
            permission_row = ask_row(ask=permission, source="hook", user_id="owner", project_id="project")
            hook_match = {"launch": launch_seq, "conversation": "conversation", "reported_tool_id": "tool-call"}
            permission_row.hook_match = hook_match
            connection.execute(asks.insert(), permission_row.model_dump(include=set(asks.c.keys())))
            connection.exec_driver_sql(
                "INSERT INTO factory_claude_hook_receipts (launch_seq, conversation, kind, source_id) "
                "VALUES (?, 'conversation', 'tool', 'tool-call')", (launch_seq,),
            )
            connection.exec_driver_sql(
                "INSERT INTO factory_claude_hook_state "
                "(session_id, launch_seq, turn_index, last_received_at, expected_restore_id) "
                "VALUES ('build', 7, 2, CURRENT_TIMESTAMP, 'conversation')"
            )
            connection.exec_driver_sql(
                "INSERT INTO factory_hosted_exits (session_id, launch_seq, pid, quitting, at, pending_restore_start) "
                "VALUES ('build', 7, 42, 1, CURRENT_TIMESTAMP, ?)",
                (pending_restore,),
            )
            connection.exec_driver_sql(
                "INSERT INTO engine_adapter_cursor "
                "(session_id, last_seq, last_at, turn_index, turn_open, turn_id, cancel_requested) "
                "VALUES ('engine', 13, '2026-12-05 12:00:00', 2, 1, 'turn-2', 1)"
            )
            connection.exec_driver_sql(
                "INSERT INTO engine_adapter_windows (launch_seq, session_id, after_seq, through_seq) "
                "VALUES (7, 'engine', 11, 15)"
            )
            command.upgrade(config, "heads")
            connection.exec_driver_sql(
                "INSERT INTO factory_notifier_cursor (id, epoch, last_notified_seq) "
                "SELECT id, epoch, last_seq FROM factory_stream"
            )

        with engine.begin() as connection:
            config.attributes["connection"] = connection
            assert lineage.factory_heads(connection=connection) == _factory_heads()
            assert connection.exec_driver_sql("SELECT COUNT(*) FROM factory_notifier_cursor").scalar_one() == 1
            # The rollback returns the store to the head published before the notifier,
            # which drops every revision after it in the chain.
            command.downgrade(config, "b7f2c8104d96")
            assert lineage.factory_heads(connection=connection) == ("b7f2c8104d96",)
            assert not inspect(connection).has_table("factory_notifier_cursor")
            assert connection.exec_driver_sql(
                "SELECT start_request_digest FROM asks WHERE ask_id = 'start-box'"
            ).scalar_one() == digest
            assert connection.execute(
                select(asks.c.hook_match).where(asks.c.ask_id == "permission")
            ).scalar_one() == hook_match
            assert connection.exec_driver_sql(
                "SELECT launch_seq, conversation, kind, source_id FROM factory_claude_hook_receipts"
            ).all() == [(launch_seq, "conversation", "tool", "tool-call")]
            assert connection.exec_driver_sql(
                "SELECT session_id, launch_seq, expected_restore_id FROM factory_claude_hook_state"
            ).all() == [("build", 7, "conversation")]
            assert connection.exec_driver_sql(
                "SELECT session_id, launch_seq, pid, pending_restore_start FROM factory_hosted_exits"
            ).all() == [("build", 7, 42, pending_restore)]
            assert connection.exec_driver_sql(
                "SELECT session_id, last_seq, last_at, turn_index, turn_open, turn_id, cancel_requested "
                "FROM engine_adapter_cursor"
            ).all() == [("engine", 13, "2026-12-05 12:00:00", 2, 1, "turn-2", 1)]
            assert connection.exec_driver_sql(
                "SELECT launch_seq, session_id, after_seq, through_seq FROM engine_adapter_windows"
            ).all() == [(7, "engine", 11, 15)]
            assert "base_branch" in {column["name"] for column in inspect(connection).get_columns("factory_worktrees")}
            assert connection.exec_driver_sql(
                "SELECT session_id, launch_seq, digest, prompt_id, observation FROM factory_pending_claude_observations"
            ).all() == [("telemetry", 1, "digest", "prompt", "{}")]
            assert connection.exec_driver_sql(
                "SELECT session_id, launch_seq, settings FROM factory_claude_managed_settings"
            ).all() == [("telemetry", 1, "{}")]
            assert connection.exec_driver_sql("PRAGMA foreign_key_check").all() == []
    finally:
        engine.dispose()


def test_the_start_mode_rollback_drops_the_hosted_tabs_column_alone_and_upgrades_again(factory_home):
    """Rolling back the hosted tab's start mode revision as FACTORY.md says drops
    ``factory_hosted_tabs.start_permission_mode`` and nothing else, and the next upgrade adds it again, empty, so a
    writer that passed no flag and is in plan mode then goes on in ``default`` after Approve plan. A project's own
    Library folder goes first (``LIBRARY_FOLDER_ROLLBACK``), since its joins build on the start mode's join: without
    it, the two steps leave its revision ``bd938e5909bb`` as a head, which the sidecar before the start mode refuses.
    With it, they leave only the heads the base's own revisions leave, and none of the Library folder's."""
    from alembic import command
    from sqlalchemy import inspect

    from cowork.factory.connection_rules import migration_engine

    engine = migration_engine(db_uri=factory_home.db_uri)

    def tab_columns(connection) -> set[str]:
        return {column["name"] for column in inspect(connection).get_columns("factory_hosted_tabs")}

    def all_columns(connection) -> set[tuple[str, str]]:
        schema = inspect(connection)
        return {(table, column["name"]) for table in schema.get_table_names() for column in schema.get_columns(table)}

    try:
        lineage.run_factory_migrations(db_uri=factory_home.db_uri)
        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            head_columns = tab_columns(connection)
            every_column = all_columns(connection)
            assert "start_permission_mode" in head_columns
            command.downgrade(config, LIBRARY_FOLDER_ROLLBACK)
            # Remove later revisions before measuring what this one rollback drops.
            command.downgrade(config, "07f2d2869f47")
            assert "07f2d2869f47" in lineage.factory_heads(connection=connection)
            branch_columns = all_columns(connection)
            command.downgrade(config, "07f2d2869f47@-1")
            assert lineage.factory_heads(connection=connection) == _heads_without("07f2d2869f47", LIBRARY_FOLDER_REVISION)
            assert all_columns(connection) == branch_columns - {("factory_hosted_tabs", "start_permission_mode")}

        lineage.run_factory_migrations(db_uri=factory_home.db_uri)
        with engine.connect() as connection:
            assert lineage.factory_heads(connection=connection) == _factory_heads()
            assert tab_columns(connection) == head_columns
            assert all_columns(connection) == every_column
    finally:
        engine.dispose()


def test_the_send_checks_rollback_after_the_later_revisions_leaves_the_repository_facts_join_and_upgrades_again(
    factory_home,
):
    """Rolling back to the sidecar before the send checks, as FACTORY.md says, goes newest first: a project's own
    Library folder (``LIBRARY_FOLDER_ROLLBACK``), whose revision ``bd938e5909bb`` no later step removes since it is on
    its own branch, then the hosted Claude metering revisions, then the hosted tabs' start mode, then the coordinator
    hand-offs with a downgrade to the repository facts' join ``e97b69664e07``, which
    leaves the send checks' revision ``ef7e5a025404`` in place on its own branch, and last one step down that branch.
    The first step leaves the draft PR asks' revision ``3c9ec1715df6`` as a head of its own, since it sits on
    ``a6e9c78b1510``, and the MindsHub totals rollback's next step, a downgrade to ``3c9ec1715df6@-1``, drops it alone.
    It ends at ``e97b69664e07``, the head of the sidecar before the send checks, without their seven columns, beside
    the Inbox read state's revision ``b4e1d7c2a9f0``, whose join ``f8aac905e9d7`` the downgrade to ``e97b69664e07``
    removes. The next upgrade adds them again."""
    from alembic import command
    from sqlalchemy import inspect

    from cowork.factory.connection_rules import migration_engine

    engine = migration_engine(db_uri=factory_home.db_uri)
    send_checks = {
        ("library_tray_sends", "check_due_at"), ("library_tray_send_notes", "number"),
        ("factory_send_records", "check_due_at"), ("factory_send_records", "reading_turn_index"),
        ("factory_send_records", "read_at"), ("factory_send_records", "answered_at"),
        ("factory_send_records", "resolved_at"),
    }

    def all_columns(connection) -> set[tuple[str, str]]:
        schema = inspect(connection)
        return {(table, column["name"]) for table in schema.get_table_names() for column in schema.get_columns(table)}

    try:
        lineage.run_factory_migrations(db_uri=factory_home.db_uri)
        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            every_column = all_columns(connection)
            assert send_checks <= every_column
            command.downgrade(config, LIBRARY_FOLDER_ROLLBACK)
            command.downgrade(config, "c6835d42ea91@a6e9c78b1510")
            assert lineage.factory_heads(connection=connection) == ("3c9ec1715df6", "f17cfa212d09", "f8aac905e9d7")
            assert ("asks", "draft_pr") in all_columns(connection)
            command.downgrade(config, "3c9ec1715df6@-1")
            assert lineage.factory_heads(connection=connection) == ("f17cfa212d09", "f8aac905e9d7")
            assert ("asks", "draft_pr") not in all_columns(connection)
            command.downgrade(config, "07f2d2869f47")
            command.downgrade(config, "07f2d2869f47@-1")
            command.downgrade(config, "e97b69664e07")
            assert "ef7e5a025404" in lineage.factory_heads(connection=connection)
            assert send_checks <= all_columns(connection)
            command.downgrade(config, "ef7e5a025404@-1")
            assert lineage.factory_heads(connection=connection) == ("b4e1d7c2a9f0", "e97b69664e07")
            assert not send_checks & all_columns(connection)

        lineage.run_factory_migrations(db_uri=factory_home.db_uri)
        with engine.connect() as connection:
            assert lineage.factory_heads(connection=connection) == _factory_heads()
            assert all_columns(connection) == every_column
    finally:
        engine.dispose()


def test_the_send_records_rollback_drops_its_table_and_the_release_attempt_alone_and_upgrades_again(factory_home):
    """Rolling back the send records revision, once the revisions above it
    are rolled back, drops ``factory_send_records`` and
    ``library_tray_sends.release_attempt_id`` and nothing else of its own. The
    UUID revision's downgrade brings back ``factory_work_item_counters``, the
    standards revision's drops ``factory_memory_folders``, the lifecycle's
    drops ``factory_lifecycle_operations``, the repository facts' revision's
    drops their table, the send checks' revision's drops
    ``library_tray_sends.check_due_at``, and the Library folder's drops its two
    tables. The next upgrade adds them again, the record's ``taken_at``
    included, and drops the counters again."""
    from alembic import command
    from sqlalchemy import inspect

    from cowork.factory.connection_rules import migration_engine

    engine = migration_engine(db_uri=factory_home.db_uri)

    def send_columns(connection) -> set[str]:
        return {column["name"] for column in inspect(connection).get_columns("library_tray_sends")}

    try:
        lineage.run_factory_migrations(db_uri=factory_home.db_uri)
        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            head_tables = set(inspect(connection).get_table_names())
            head_send_columns = send_columns(connection)
            assert "release_attempt_id" in head_send_columns
            assert {"taken_at", "typed_at", "text"} <= {
                column["name"] for column in inspect(connection).get_columns("factory_send_records")
            }
            # The UUID, standards', lifecycle's, repository facts', send checks', change turns', Library folder's,
            # Shared context's, project modes' and message sessions' revisions sit above the send records', so the same downgrade drops their tables and columns and brings
            # back the work
            # item counters.
            command.downgrade(config, "63ab4ed912fc")
            assert lineage.factory_heads(connection=connection) == ("63ab4ed912fc",)
            assert set(inspect(connection).get_table_names()) == (
                head_tables - FINDINGS_TABLES - HARNESS_MEASUREMENT_TABLES - THREAD_TABLES - TEXT_INDEX_TABLES - MESSAGE_SESSION_TABLES - {"factory_send_records", "factory_memory_folders", "factory_lifecycle_operations",
                               "factory_memory_sources", "factory_project_library_folders", "library_unlisted_files",
                               "factory_inbox_read_state", "factory_change_turns", "factory_claude_usage_periods",
                               "factory_plan_estimates", "factory_work_item_comments", "factory_hook_timings",
                               "factory_coordinator_suggestions", "factory_linear_writes", "factory_branch_volumes",
                               "factory_project_shared_contexts", "factory_project_modes",
                               "factory_project_claude_trust"} | {"factory_work_item_counters"})
            assert send_columns(connection) == head_send_columns - {
                "release_attempt_id", "check_due_at", "recipient_kind", "recipient_reason", "intent", "summary",
                "writer_context", "engine_instruction_id", "transfer_attempt_id", "reopen_ask_id",
                "reopen_transcript_missing_at", "reply_at",
            }

        lineage.run_factory_migrations(db_uri=factory_home.db_uri)
        with engine.connect() as connection:
            assert lineage.factory_heads(connection=connection) == _factory_heads()
            assert set(inspect(connection).get_table_names()) == head_tables
            assert send_columns(connection) == head_send_columns
    finally:
        engine.dispose()


def test_the_library_update_page_rollback_drops_its_columns_alone_and_upgrades_again(factory_home):
    """Rolling back the Update with agent revision, once the revisions after it are rolled back,
    drops its two columns and no table, and the next upgrade adds them again."""
    from alembic import command
    from sqlalchemy import MetaData, Table, inspect

    from cowork.factory.ask_records import Ask, ask_row
    from cowork.factory.connection_rules import migration_engine

    page_id = "pg_" + "a" * 32
    engine = migration_engine(db_uri=factory_home.db_uri)

    def update_columns(connection) -> set[str]:
        found = inspect(connection)
        return {table for table in ("asks", "factory_session_records")
                if "update_page_id" in {column["name"] for column in found.get_columns(table)}}

    try:
        lineage.run_factory_migrations(db_uri=factory_home.db_uri)
        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            ask = Ask(ask_id="start-box", kind="next_agent", summary="Start work", answerable_in=["inbox"])
            row = ask_row(ask=ask, source="sidecar", user_id="owner", project_id="project")
            row.update_page_id = page_id
            asks = Table("asks", MetaData(), autoload_with=connection)
            connection.execute(asks.insert(), row.model_dump(include=set(asks.c.keys())))
            head_tables = set(inspect(connection).get_table_names())

            command.downgrade(config, "815a491c0012")
            assert lineage.factory_heads(connection=connection) == ("815a491c0012",)
            tables_before_update_rollback = set(inspect(connection).get_table_names())
            assert update_columns(connection) == {"asks", "factory_session_records"}
            command.downgrade(config, "815a491c0012@-1")
            assert lineage.factory_heads(connection=connection) == ("36799acc299a",)
            assert update_columns(connection) == set()
            assert set(inspect(connection).get_table_names()) == tables_before_update_rollback
            assert connection.exec_driver_sql("SELECT ask_id, summary FROM asks").all() == [("start-box", "Start work")]

        lineage.run_factory_migrations(db_uri=factory_home.db_uri)
        with engine.connect() as connection:
            assert lineage.factory_heads(connection=connection) == _factory_heads()
            assert set(inspect(connection).get_table_names()) == head_tables
            assert update_columns(connection) == {"asks", "factory_session_records"}
            assert connection.exec_driver_sql("SELECT ask_id, update_page_id FROM asks").all() == [("start-box", None)]
    finally:
        engine.dispose()


@pytest.mark.parametrize("published_tip", ["d46ae7f16144"])
def test_upgrade_from_the_published_notifier_head_preserves_its_cursor(factory_home, published_tip):
    from alembic import command
    from cowork.factory.connection_rules import migration_engine

    engine = migration_engine(db_uri=factory_home.db_uri)
    try:
        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            command.upgrade(config, published_tip)
            connection.exec_driver_sql(
                "INSERT INTO factory_notifier_cursor (id, epoch, last_notified_seq) VALUES (1, 7, 42)"
            )
        lineage.run_factory_migrations(db_uri=factory_home.db_uri)
        assert factory_home.rows(sql="SELECT epoch, last_notified_seq FROM factory_notifier_cursor") == [(7, 42)]
        assert _stored_factory_heads(store=factory_home) == _factory_heads()
    finally:
        engine.dispose()


@pytest.mark.parametrize("tip", ["b1a61f009c25", "f3231a553462"])
def test_start_and_mail_join_preserves_published_data(factory_home, tip):
    from alembic import command
    from sqlalchemy import MetaData, Table, inspect

    from cowork.factory.ask_records import Ask, ask_row
    from cowork.factory.connection_rules import migration_engine

    engine = migration_engine(db_uri=factory_home.db_uri)
    start_tip = tip == "b1a61f009c25"
    digest = "8" * 64
    try:
        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            command.upgrade(config, tip)
            ask = Ask(ask_id="prior-ask", kind="next_agent", summary="Start work", answerable_in=["inbox"])
            row = ask_row(ask=ask, source="sidecar", user_id="owner", project_id="project")
            stored = row.model_dump(exclude={"start_request_digest", "start_opening", "hook_match"})
            if start_tip:
                stored["start_request_digest"] = digest
            else:
                connection.exec_driver_sql(
                    "INSERT INTO factory_mail (id, user_id, project_id, to_session, subject, body, kind, created_at, read_at) "
                    "VALUES ('prior-mail', 'owner', 'project', 'agent', 'Setup', 'Ready to start', 'notice', "
                    "'2026-01-01', '2026-01-02')"
                )
            connection.execute(Table("asks", MetaData(), autoload_with=connection).insert(), stored)

        lineage.run_factory_migrations(db_uri=factory_home.db_uri)
        lineage.run_factory_migrations(db_uri=factory_home.db_uri)
        with engine.connect() as connection:
            schema = inspect(connection)
            assert lineage.factory_heads(connection=connection) == _factory_heads()
            column = next(col for col in schema.get_columns("asks") if col["name"] == "start_request_digest")
            assert column["nullable"] and column["type"].length == 64
            assert {idx["name"]: idx["column_names"] for idx in schema.get_indexes("factory_mail")} == {
                "ix_factory_mail_inbox": ["to_session", "read_at", "created_at"],
                "ix_factory_mail_sent": ["from_session", "to_session", "created_at"],
                "ix_factory_mail_chain": ["chain_id", "to_session"],
                "ix_factory_mail_history_original": ["user_id", "project_id", "original_to_session", "created_at", "id"],
                "ix_factory_mail_history_incoming": ["user_id", "project_id", "to_session", "created_at", "id"],
                "ix_factory_mail_history_outgoing": ["user_id", "project_id", "from_session", "created_at", "id"],
            }
            assert "ck_factory_mail_kind" in {check["name"] for check in schema.get_check_constraints("factory_mail")}
            assert connection.exec_driver_sql("SELECT ask_id, start_request_digest FROM asks").all() == [
                ("prior-ask", digest if start_tip else None),
            ]
            mail = connection.exec_driver_sql("SELECT id, body, read_at FROM factory_mail").all()
            assert mail == ([] if start_tip else [("prior-mail", "Ready to start", "2026-01-02")])
    finally:
        engine.dispose()


def test_mail_history_and_delivery_upgrade_downgrade_preserve_legacy_rows(factory_home):
    from alembic import command
    from sqlalchemy import inspect

    from cowork.factory.connection_rules import migration_engine

    previous, revision = "94b07d8f1ce2", "d1a76f53be90"
    indexes = {"ix_factory_mail_history_incoming", "ix_factory_mail_history_outgoing"}
    engine = migration_engine(db_uri=factory_home.db_uri)
    try:
        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            command.upgrade(config, previous)
            connection.exec_driver_sql(
                "INSERT INTO factory_mail(id, user_id, project_id, to_session, subject, body, kind, created_at) "
                "VALUES ('prior', 'owner', 'project', 'receiver', 'prior subject', 'prior body', 'mail', '2026-12-01')"
            )
            connection.exec_driver_sql(
                "INSERT INTO factory_send_records(record_id, owner_user_id, project_id, session_id, agent_name, harness, "
                "box, state, launch_seq, created_at, updated_at) VALUES ('prior-send', 'owner', 'project', 'receiver', "
                "'receiver', 'claude_code', 'mail', 'queued', 1, '2026-12-01', '2026-12-01')"
            )
            command.upgrade(config, revision)
            assert connection.exec_driver_sql("SELECT body, manually_delivered_at FROM factory_mail").all() == [("prior body", None)]
            assert connection.exec_driver_sql("SELECT record_id, mail_ids FROM factory_send_records").all() == [("prior-send", None)]
            assert indexes <= {item["name"] for item in inspect(connection).get_indexes("factory_mail")}
            command.downgrade(config, previous)
            assert connection.exec_driver_sql("SELECT body FROM factory_mail").all() == [("prior body",)]
            assert connection.exec_driver_sql("SELECT record_id FROM factory_send_records").all() == [("prior-send",)]
            assert not indexes.intersection(item["name"] for item in inspect(connection).get_indexes("factory_mail"))
            for table, field in (("factory_mail", "manually_delivered_at"), ("factory_send_records", "mail_ids")):
                assert field not in {column["name"] for column in inspect(connection).get_columns(table)}
    finally:
        engine.dispose()


@pytest.mark.parametrize("old_tip", ["b2c94ae75fd1", "94b07d8f1ce2", "d1a76f53be90", "c9df607abc41"])
def test_mail_preview_stores_gain_published_lifecycle_and_work_kinds_once(factory_home, old_tip):
    from alembic import command
    from alembic.operations import Operations
    from alembic.runtime.migration import MigrationContext
    from sqlalchemy import inspect

    from cowork.factory.connection_rules import migration_engine

    engine = migration_engine(db_uri=factory_home.db_uri)
    item = "74a0e78d-d923-4927-99b9-53ea01ded379"
    try:
        with engine.begin() as db:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = db
            # The first three mail previews preceded lifecycle. The fourth had
            # lifecycle, but still predated the published per-kind seed record.
            had_lifecycle = old_tip == "c9df607abc41"
            command.upgrade(config, "ca86e8fbff19" if had_lifecycle else "3c7a9e1d5b20")
            script = lineage.factory_script()
            with Operations.context(MigrationContext.configure(db)):
                for revision in ("b2c94ae75fd1", "94b07d8f1ce2", "d1a76f53be90", "c9df607abc41"):
                    script.get_revision(revision).module.upgrade()
                    if revision == old_tip:
                        break
            command.stamp(config, old_tip)
            db.exec_driver_sql(
                "INSERT INTO factory_work_items(id, owner_user_id, project_id, title, item_type, state, mode, priority, "
                "created_at, updated_at, sources, parts, prs, combined_from, work_kind_fixed) VALUES "
                "(?, 'owner', 'project', 'Existing work', 'work_item', 'in_progress', 'manual', 1, "
                "'2026-12-01', '2026-12-02', '[]', '[]', '[]', '[]', 0)", (item,),
            )
            db.exec_driver_sql(
                "INSERT INTO factory_work_item_rollups(work_item_id, started_at, finished_at, outcome) "
                "VALUES (?, '2026-12-01', '2026-12-02', 'merged')", (item,),
            )
            db.exec_driver_sql(
                "INSERT INTO factory_mail(id, user_id, project_id, to_session, subject, body, kind, created_at) "
                "VALUES ('existing', 'owner', 'project', 'agent', 'Fixture', 'Existing mail', 'mail', '2026-12-01')"
            )
            db.exec_driver_sql("CREATE TABLE alembic_version(version_num TEXT PRIMARY KEY)")
            db.exec_driver_sql("INSERT INTO alembic_version VALUES ('other-lineage')")
            db.exec_driver_sql("INSERT INTO factory_kind_of_work_seeds (owner_user_id) VALUES ('owner')")
            assert inspect(db).has_table("factory_lifecycle_operations") == had_lifecycle

            command.upgrade(config, "heads")
            assert db.exec_driver_sql("SELECT title, merge_check_due FROM factory_work_items").all() == [
                ("Existing work", 0 if had_lifecycle else 1),
            ]
            assert db.exec_driver_sql(
                "SELECT json_array_length(kinds), EXISTS (SELECT 1 FROM json_each(kinds) WHERE value = 'pr_fix') "
                "FROM factory_kind_of_work_seeds WHERE owner_user_id = 'owner'"
            ).one() == (12, 0)
            assert db.exec_driver_sql("SELECT body FROM factory_mail").all() == [("Existing mail",)]
            assert inspect(db).has_table("factory_lifecycle_operations")
            assert "branch_generation" in {col["name"] for col in inspect(db).get_columns("factory_branch_worktrees")}
            # After the application consumes the check, revisiting the repair must preserve that decision.
            db.exec_driver_sql("UPDATE factory_work_items SET merge_check_due = 0")
            db.exec_driver_sql("UPDATE factory_kind_of_work_seeds SET kinds = json_insert(kinds, '$[#]', 'pr_fix')")
            command.downgrade(config, "d1a76f53be90")
            command.upgrade(config, "heads")
            assert db.exec_driver_sql("SELECT merge_check_due FROM factory_work_items").scalar_one() == 0
            assert db.exec_driver_sql("SELECT json_array_length(kinds) FROM factory_kind_of_work_seeds").scalar_one() == 13
            assert db.exec_driver_sql("SELECT version_num FROM alembic_version").scalar_one() == "other-lineage"
            assert lineage.factory_heads(connection=db) == _factory_heads()
    finally:
        engine.dispose()


def test_the_agents_view_revision_adds_the_failover_column_and_request_indexes_and_its_downgrade_drops_them(
    factory_home,
):
    from alembic import command
    from sqlalchemy import inspect

    from cowork.factory.connection_rules import migration_engine

    previous = "5d8c21a073bf"
    added_indexes = {
        "ix_factory_request_session_time": ["session_id", "began_at"],
        "ix_factory_request_served_model": ["session_id", "served_model", "began_at"],
    }
    engine = migration_engine(db_uri=factory_home.db_uri)

    def schema() -> tuple[set[str], dict[str, list[str]], bool]:
        with engine.connect() as connection:
            found = inspect(connection)
            columns = {column["name"] for column in found.get_columns("factory_request_records")}
            indexes = {index["name"]: index["column_names"] for index in found.get_indexes("factory_request_records")}
            return columns, indexes, found.has_table("factory_agents_views")

    try:
        lineage.run_factory_migrations(db_uri=factory_home.db_uri)
        columns, indexes, views = schema()
        assert "served_model" in columns and views
        assert {name: indexes.get(name) for name in added_indexes} == added_indexes

        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            command.downgrade(config, previous)
        columns, indexes, views = schema()
        assert "served_model" not in columns and not views
        assert not added_indexes.keys() & indexes.keys()
        assert indexes["ix_factory_request_turn_time"] == ["session_id", "turn_index", "began_at"]

        lineage.run_factory_migrations(db_uri=factory_home.db_uri)
        assert _stored_factory_heads(store=factory_home) == _factory_heads()
        columns, indexes, views = schema()
        assert "served_model" in columns and views
        assert {name: indexes.get(name) for name in added_indexes} == added_indexes
    finally:
        engine.dispose()


def test_hook_state_upgrade_attributes_only_unambiguous_legacy_process_rows(factory_home):
    from alembic import command
    from cowork.factory.connection_rules import migration_engine

    engine = migration_engine(db_uri=factory_home.db_uri)
    try:
        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            command.upgrade(config, "b1a61f009c25")
            for seq, session_id in ((1, "original"), (2, "relaunched"), (3, "relaunched")):
                connection.exec_driver_sql(
                    """INSERT INTO factory_events
                       (seq, event_id, schema_version, kind, at, received_at, user_id, project_id, session_id, source, data)
                       VALUES (?, ?, 1, 'session.launching', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP,
                               'user', 'project', ?, 'launcher', '{}')""",
                    (seq, str(seq), session_id),
                )
            for session_id in ("original", "relaunched"):
                connection.exec_driver_sql(
                    """INSERT INTO factory_hosted_tabs
                       (tab_id, user_id, project_id, harness, name, flow_agent, cwd, extra_dirs, launch_mode,
                        ultracode, state, opened_at, tab_open)
                       VALUES (?, 'user', 'project', 'claude_code', 'tab', 'start_work', '/repo', '[]',
                               'own_login', 0, 'starting', CURRENT_TIMESTAMP, 1)""",
                    (session_id,),
                )
                connection.exec_driver_sql(
                    "INSERT INTO factory_hosted_exits (session_id, pid, quitting, at) VALUES (?, 42, 1, CURRENT_TIMESTAMP)",
                    (session_id,),
                )
        lineage.run_factory_migrations(db_uri=factory_home.db_uri)
        for table, key in (("factory_hosted_tabs", "tab_id"), ("factory_hosted_exits", "session_id")):
            assert factory_home.rows(sql=f"SELECT {key}, launch_seq FROM {table} ORDER BY {key}") == [
                ("original", 1), ("relaunched", None),
            ]
        assert factory_home.rows(sql="SELECT COUNT(*) FROM factory_claude_hook_state") == [(0,)]
        assert factory_home.rows(sql="SELECT DISTINCT sequence_supplied FROM factory_hosted_exits") == [(0,)]
    finally:
        engine.dispose()


def test_the_trust_folders_revision_gives_each_hosted_tab_an_empty_list_and_each_rollback_drops_its_column_alone(
    factory_home,
):
    """A tab registered before the revision names no folder its Claude Code process asks to trust. Rolling back the
    later revisions drops the ask columns for the skill step, plugin-free start line and launch failure folder.
    Rolling back the trust-folders revision itself then drops only ``factory_hosted_tabs.trust_folders``."""
    from sqlalchemy import inspect

    def all_columns(connection) -> set[tuple[str, str]]:
        schema = inspect(connection)
        return {(table, column["name"]) for table in schema.get_table_names() for column in schema.get_columns(table)}

    engine = migration_engine(db_uri=factory_home.db_uri)
    try:
        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            command.upgrade(config, "c41d7e2a9b6f")
            connection.exec_driver_sql(
                """INSERT INTO factory_hosted_tabs
                   (tab_id, user_id, project_id, harness, name, flow_agent, cwd, extra_dirs, launch_mode,
                    ultracode, state, opened_at, tab_open)
                   VALUES ('waiting', 'user', 'project', 'claude_code', 'tab', 'start_work', '/repo', '[]',
                           'own_login', 0, 'starting', CURRENT_TIMESTAMP, 1)""",
            )
        lineage.run_factory_migrations(db_uri=factory_home.db_uri)
        assert factory_home.rows(sql="SELECT tab_id, trust_folders FROM factory_hosted_tabs") == [("waiting", "[]")]
        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            before = {
                (table, column) for table, column in all_columns(connection)
                if table not in MESSAGE_SESSION_TABLES | FINDINGS_TABLES | {"factory_branch_volumes"}
            } - MESSAGE_SESSION_MAIL_COLUMNS | {("factory_session_rows", "coordinator_first_started_at")}
            command.downgrade(config, f"{CLAUDE_TRUST_REVISION}@f9385735928f")
            assert all_columns(connection) == before - {
                ("asks", "go_start_line_without_plugin"), ("asks", "launch_failure_folder"), ("asks", "skill_step_id"),
                ("factory_events", "turn_index"), ("factory_work_items", "title_from"),
                ("factory_coordinator_suggestions", "notes"), ("page_versions", "agent_state_lines"),
                ("factory_session_records", "parent_session_id"),
            }
            command.downgrade(config, "f9385735928f@-1")
            assert all_columns(connection) == before - {
                ("asks", "go_start_line_without_plugin"), ("asks", "launch_failure_folder"), ("asks", "skill_step_id"),
                ("factory_hosted_tabs", "trust_folders"), ("factory_events", "turn_index"),
                ("factory_work_items", "title_from"), ("factory_coordinator_suggestions", "notes"),
                ("page_versions", "agent_state_lines"),
                ("factory_session_records", "parent_session_id"),
            }
    finally:
        engine.dispose()


def test_the_claude_trust_rollback_drops_its_branch_alone_and_leaves_factory_m0s_head(
    factory_home, factory_work_item_project,
):
    """FACTORY.md's rollback of Claude Code folder trust (``CLAUDE_TRUST_ROLLBACK``) steps down the branch that holds
    ``1904052ee95b`` to ``2692017a9f83``: the join of the skill stops and the message sessions, the skill stops'
    ``4c0e7b82935d`` with ``asks.skill_step_id``, the message sessions' ``a94e0c6d17b3`` with its two tables and its two
    ``factory_mail`` columns, the launch failure folder ``b452265957dc`` with
    ``asks.launch_failure_folder``, the join ``e6a6db0fb956``, then ``1904052ee95b`` with
    ``asks.go_start_line_without_plugin``,
    ``f9385735928f`` with ``factory_hosted_tabs.trust_folders``, and ``c41d7e2a9b6f`` with
    ``factory_project_claude_trust`` and every answer. It leaves factory-m0's join ``0cf4dd3ce92c`` as the only head
    (``CLAUDE_TRUST_ROLLBACK_HEADS``), with every other table, column and row, so the sidecar before folder trust
    starts on it. The next start brings the branch back with no answer."""
    from uuid import UUID

    from sqlalchemy import inspect

    def all_columns(connection) -> set[tuple[str, str]]:
        schema = inspect(connection)
        return {(table, column["name"]) for table in schema.get_table_names() for column in schema.get_columns(table)}

    lineage.run_factory_migrations(db_uri=factory_home.db_uri)
    engine = migration_engine(db_uri=factory_home.db_uri)
    try:
        with engine.begin() as connection:
            connection.exec_driver_sql(
                "INSERT INTO factory_project_claude_trust (project_id, target_kind, target, trusted, answered_at)"
                " VALUES (?, 'repository', 'app', 1, CURRENT_TIMESTAMP)",
                (UUID(factory_work_item_project).hex,),
            )
            connection.exec_driver_sql(
                "INSERT INTO factory_project_modes (project_id, mode) VALUES (?, 'auto')",
                (UUID(factory_work_item_project).hex,),
            )
            connection.exec_driver_sql(_rule_card(ask_id="repository-card", scopes=["project"]))
            connection.exec_driver_sql(
                "UPDATE asks SET repository_add = '{\"name\": \"svc\"}', go_start_line_without_plugin = 'Start'"
                " WHERE ask_id = 'repository-card'",
            )

        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            head_columns = all_columns(connection)

            command.downgrade(config, CLAUDE_TRUST_ROLLBACK)

            assert lineage.factory_heads(connection=connection) == CLAUDE_TRUST_ROLLBACK_HEADS
            assert "factory_project_claude_trust" not in inspect(connection).get_table_names()
            assert all_columns(connection) == {
                (table, column) for table, column in head_columns
                if table not in {"factory_project_claude_trust", "factory_branch_volumes", *MESSAGE_SESSION_TABLES, *FINDINGS_TABLES}
            } - MESSAGE_SESSION_MAIL_COLUMNS - {
                ("factory_hosted_tabs", "trust_folders"), ("asks", "go_start_line_without_plugin"),
                ("asks", "launch_failure_folder"), ("asks", "skill_step_id"), ("factory_events", "turn_index"),
                ("factory_work_items", "title_from"), ("factory_coordinator_suggestions", "notes"),
                ("page_versions", "agent_state_lines"),
                ("factory_session_records", "parent_session_id"),
            } | {("factory_session_rows", "coordinator_first_started_at")}
            assert connection.exec_driver_sql("SELECT mode FROM factory_project_modes").fetchall() == [("auto",)]
            assert connection.exec_driver_sql(
                "SELECT ask_id, repository_add FROM asks",
            ).fetchall() == [("repository-card", '{"name": "svc"}')]

        lineage.run_factory_migrations(db_uri=factory_home.db_uri)
        with engine.connect() as connection:
            assert lineage.factory_heads(connection=connection) == _factory_heads()
            assert all_columns(connection) == head_columns
            assert connection.exec_driver_sql("SELECT COUNT(*) FROM factory_project_claude_trust").scalar() == 0
    finally:
        engine.dispose()


def test_the_message_sessions_rollback_drops_its_tables_and_columns_alone_and_keeps_every_message(
    factory_home, factory_work_item_project,
):
    """A message stored before the revision (``MESSAGE_SESSIONS_REVISION``) reads with no delivery. FACTORY.md's
    rollback drops the revision's two tables and two ``factory_mail`` columns, and keeps every message."""
    from uuid import UUID

    from sqlalchemy import inspect

    def all_columns(connection) -> set[tuple[str, str]]:
        schema = inspect(connection)
        return {(table, column["name"]) for table in schema.get_table_names() for column in schema.get_columns(table)}

    lineage.run_factory_migrations(db_uri=factory_home.db_uri)
    engine = migration_engine(db_uri=factory_home.db_uri)
    try:
        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            rollback = f"{MESSAGE_SESSIONS_REVISION}@{MESSAGE_SESSIONS_PARENT}"
            head_columns = all_columns(connection)
            command.downgrade(config, rollback)
            before = all_columns(connection)
            # The revisions of the turn index, of who a title came from, of the User story pages, of the branch volumes and
            # of a sub-session's parent sit above this one, so what they add goes and comes back with it.
            dropped = MESSAGE_SESSION_MAIL_COLUMNS | {
                ("factory_events", "turn_index"), ("factory_work_items", "title_from"),
                ("factory_coordinator_suggestions", "notes"), ("page_versions", "agent_state_lines"),
                ("factory_session_records", "parent_session_id"),
            }
            assert before == {col for col in head_columns
                              if col[0] not in MESSAGE_SESSION_TABLES | {"factory_branch_volumes"}} - dropped
            connection.exec_driver_sql(
                "INSERT INTO factory_mail (id, user_id, project_id, to_session, kind, chain_id, subject, body,"
                " created_at) VALUES ('mail_1', 'owner', 'project', 'writer', 'notice', 'c', 's', 'b',"
                " CURRENT_TIMESTAMP)",
            )
            command.upgrade(config, "heads")
            assert connection.exec_driver_sql("SELECT id, peer_msg_id, delivery FROM factory_mail").fetchall() == [
                ("mail_1", None, None),
            ]
            assert {(table, column) for table, column in all_columns(connection) - before
                    if table not in MESSAGE_SESSION_TABLES | {"factory_branch_volumes"}} == dropped
            connection.exec_driver_sql(
                "INSERT INTO factory_project_message_sessions (project_id, names) VALUES (?, '[\"lead-*\"]')",
                (UUID(factory_work_item_project).hex,),
            )
            # The older build knows no line for an agent that stopped and then took another session's message.
            for line in ("stopped_then_peer_message", "idle"):
                connection.exec_driver_sql(
                    "INSERT INTO factory_session_rows (session_id, user_id, project_id, projection)"
                    " VALUES (?, 'owner', 'project', json_object('line_code', ?, 'name', 'Build'))", (line, line),
                )

            command.downgrade(config, rollback)
            assert lineage.factory_heads(connection=connection) == _heads_without(MESSAGE_SESSIONS_REVISION)
            assert all_columns(connection) == before
            assert connection.exec_driver_sql(
                "SELECT session_id, json_extract(projection, '$.line_code'), json_extract(projection, '$.name')"
                " FROM factory_session_rows ORDER BY session_id",
            ).fetchall() == [("idle", "idle", "Build"), ("stopped_then_peer_message", "working", "Build")]
            connection.exec_driver_sql("DELETE FROM factory_session_rows")
            assert connection.exec_driver_sql("SELECT id FROM factory_mail").fetchall() == [("mail_1",)]
        lineage.run_factory_migrations(db_uri=factory_home.db_uri)
        with engine.connect() as connection:
            assert connection.exec_driver_sql("SELECT COUNT(*) FROM factory_project_message_sessions").scalar() == 0
    finally:
        engine.dispose()


def test_legacy_restore_migration_preserves_existing_hook_and_exit_receipts(factory_home):
    from alembic import command
    from cowork.factory.connection_rules import migration_engine

    engine = migration_engine(db_uri=factory_home.db_uri)
    try:
        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            command.upgrade(config, "ad83942dbe31")
            connection.exec_driver_sql(
                """INSERT INTO factory_claude_hook_state
                   (session_id, launch_seq, harness_session_id, turn_index, last_received_at)
                   VALUES ('older', 1, 'conversation', 2, CURRENT_TIMESTAMP)"""
            )
            connection.exec_driver_sql(
                """INSERT INTO factory_hosted_exits (session_id, launch_seq, pid, quitting, at)
                   VALUES ('older', 1, 42, 1, CURRENT_TIMESTAMP)"""
            )
            command.upgrade(config, "heads")
            assert connection.exec_driver_sql(
                "SELECT turn_index, expected_restore_id FROM factory_claude_hook_state"
            ).all() == [(2, None)]
            assert connection.exec_driver_sql(
                "SELECT pid, pending_restore_start FROM factory_hosted_exits"
            ).all() == [(42, None)]
            command.downgrade(config, "ad83942dbe31")
            assert connection.exec_driver_sql("SELECT harness_session_id FROM factory_claude_hook_state").all() == [("conversation",)]
            assert connection.exec_driver_sql("SELECT pid FROM factory_hosted_exits").all() == [(42,)]
    finally:
        engine.dispose()


def test_factory_tables_stay_out_of_the_apps_metadata():
    assert set(FACTORY_METADATA.tables) == {
        *HARNESS_MEASUREMENT_TABLES, *FINDINGS_TABLES,
        "factory_prompt_submissions", "factory_rule_turns", "factory_change_turns", "factory_dropped_rules",
        "factory_memory_slot_versions", "factory_memory_rule_quotes", "factory_memory_folders", "factory_memory_sources",
        "factory_kind_of_work_picks", "factory_kind_of_work_seeds", "factory_user_default_picks",
        "factory_lineage_commits", "factory_stream", "factory_events", "factory_notifier_cursor", "factory_code_project_aliases",
        "factory_code_project_import_files", "factory_code_project_import_state",
        "factory_price_entries", "factory_price_catalog", "factory_work_items", "factory_work_item_members",
        "factory_work_item_repositories", "factory_work_item_prompts", "factory_plan_estimates", "factory_work_item_comments",
        "factory_coordinator_suggestions", "factory_pull_requests", "asks",
        "factory_project_linear_teams", "factory_linear_writes",
        "factory_project_worktree_folders", "factory_project_extra_folders", "factory_project_shared_contexts",
        "factory_project_modes", "factory_project_claude_trust", *MESSAGE_SESSION_TABLES,
        "factory_session_records", "factory_conversation_records", "factory_intervention_records",
        "library_pages", "page_versions", "page_blobs", "library_page_texts", "library_source_requests", "library_action_receipts", "library_action_keys", "factory_worktrees",
        *THREAD_TABLES,
        "library_tray_notes", "library_tray_sends", "library_tray_send_notes", "factory_send_records",
        "factory_project_library_folders", "library_unlisted_files",
        "factory_branch_worktrees", "factory_branch_leases", "factory_branch_volumes", "factory_worktree_ports", "factory_lifecycle_operations",
        "factory_inbox_read_state",
        "factory_session_rows", "factory_mail", "engine_adapter_cursor", "engine_adapter_windows",
        "factory_library_views", "factory_library_work_item_filters", "factory_agents_views",
        "factory_hosted_tabs", "factory_launch_cancellations", "factory_hosted_exits",
        "factory_claude_hook_state", "factory_claude_hook_receipts",
        "factory_claude_hook_policies", "factory_claude_hook_windows",
        "factory_turn_rollups", "factory_run_rollups", "factory_work_item_rollups",
        "factory_measurement_slices", "factory_subagent_rollups", "factory_subagent_ids",
        "factory_request_records", "factory_turn_record_facts", "factory_turn_clocks",
        "factory_pending_claude_observations", "factory_claude_managed_settings",
        "factory_claude_tool_receipts", "factory_claude_unkeyed_tool_counts",
        "factory_pending_requests", "factory_mindshub_reads", "factory_claude_usage_periods",
        "factory_unclaimed_work", "factory_measurement_gaps",
        "factory_measurement_ask_windows", "factory_model_first_use", "factory_measurement_tool_observations",
        "factory_hook_timings",
    }
    assert FactoryModel.metadata is FACTORY_METADATA
    assert FACTORY_METADATA is not SQLModel.metadata
    assert not set(FACTORY_METADATA.tables) & set(SQLModel.metadata.tables)


def test_a_fresh_database_starts_with_both_lineages_at_every_head(factory_home):
    run_dev_setup()

    assert factory_home.rows(sql="SELECT version_num FROM alembic_version") == [(_app_head(),)]
    assert _stored_factory_heads(store=factory_home) == _factory_heads()
    (row,) = factory_home.rows(sql='SELECT "commit", public_head, factory_head FROM factory_lineage_commits')
    assert row == (lineage.checkout_commit(), _app_head(), ",".join(_factory_heads()))
    # A fresh database has nothing to back up.
    assert not backup_path(database=factory_home.database).exists()


def test_a_database_at_the_previous_factory_revision_moves_to_the_new_head(factory_home, lineage_copy):
    shipped = _factory_heads()
    run_dev_setup()
    _add_factory_revision(
        lineage_copy=lineage_copy, revision="0a1b2c3d4e5f", parents=shipped, upgrade=_create_table("factory_probe"),
    )

    run_dev_setup()

    assert factory_home.rows(sql="SELECT version_num FROM alembic_version") == [(_app_head(),)]
    assert _stored_factory_heads(store=factory_home) == ("0a1b2c3d4e5f",)
    assert factory_home.rows(sql="SELECT name FROM sqlite_master WHERE name = 'factory_probe'") == [("factory_probe",)]
    assert factory_home.rows(sql="SELECT factory_head FROM factory_lineage_commits ORDER BY id") == [
        (",".join(shipped),),
        ("0a1b2c3d4e5f",),
    ]
    assert lineage.factory_script().get_heads() == ["0a1b2c3d4e5f"]
    # The start had a revision to apply on a database with tables.
    assert backup_path(database=factory_home.database).exists()


def test_observed_tool_reports_upgrade_and_use_an_index_in_a_long_session(factory_home):
    from alembic import command
    from sqlalchemy import MetaData, Table

    from cowork.factory.ask_records import Ask, ask_row
    from cowork.factory.connection_rules import migration_engine
    from cowork.factory.models import FactoryEventRow
    from cowork.factory.write_path import write_transaction

    engine = migration_engine(db_uri=factory_home.db_uri)
    try:
        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            command.upgrade(config, "b69318a2efc4")
        with write_transaction(db_uri=factory_home.db_uri) as db:
            ask = Ask(ask_id="previous", kind="permission", summary="Bash", state="answered_in_tab",
                      answerable_in=["tab"], session_id="session", work_item_id="item", harness="claude_code")
            launch = FactoryEventRow(seq=7, event_id="launch", schema_version=1, kind="session.launching",
                                     at=ask.opened_at, received_at=ask.opened_at, user_id="user", project_id="project",
                                     session_id="session", harness="claude_code", source="launcher", data={})
            historical_events = Table("factory_events", MetaData(), autoload_with=db.connection())
            db.connection().execute(historical_events.insert(), launch.model_dump(include=set(historical_events.c.keys())))
            row = ask_row(ask=ask, user_id="user", project_id="project", source="hook")
            row.hook_match = {"launch": 7, "conversation": "conversation", "reported_tool_id": "previous-tool"}
            historical_asks = Table("asks", MetaData(), autoload_with=db.connection())
            db.connection().execute(historical_asks.insert(), row.model_dump(include=set(historical_asks.c.keys())))

        lineage.run_factory_migrations(db_uri=factory_home.db_uri)
        lookup = ("SELECT source_id FROM factory_claude_hook_receipts WHERE launch_seq = ? AND conversation = ? "
                  "AND kind = ? AND source_id = ?")
        identity = (7, "conversation", "tool", "previous-tool")
        with engine.begin() as connection:
            assert connection.exec_driver_sql(lookup, identity).scalar_one() == "previous-tool"
            connection.exec_driver_sql(
                "INSERT INTO factory_claude_hook_receipts (launch_seq, conversation, kind, source_id) VALUES (?, ?, ?, ?)",
                [(7, "conversation", "tool", str(n)) for n in range(2_000)],
            )
            plan = connection.exec_driver_sql("EXPLAIN QUERY PLAN " + lookup, identity).all()
            assert any("SEARCH" in detail and "INDEX" in detail for _, _, _, detail in plan)
        with write_transaction(db_uri=factory_home.db_uri) as db:
            launch = db.get(FactoryEventRow, 7)
            assert launch is not None
            db.delete(launch)
        assert factory_home.rows(sql="SELECT count(*) FROM factory_claude_hook_receipts") == [(0,)]
    finally:
        engine.dispose()


@pytest.mark.parametrize("was_live", [False, True], ids=["bundled", "live"])
def test_upgrade_preserves_price_history_and_recovers_the_previous_catalog_source(factory_home, was_live):
    import json
    from datetime import UTC, datetime
    from decimal import Decimal
    from importlib.resources import files

    from alembic import command

    from cowork.factory.connection_rules import migration_engine
    from cowork.factory.models import FactoryPriceCatalog
    from cowork.factory.price_store import current_prices, should_seed_snapshot
    from cowork.factory.write_path import read_transaction

    previous = "91bd1ee9a734"
    bundle_date = "2026-12-02 00:00:00.000000"
    next_bundle = datetime(2026, 12, 3, tzinfo=UTC)
    details = {
        "provider": "openai", "model": "gpt-6.1-sol", "usd_per_mtok_input": "2.00", "usd_per_mtok_output": "10.00",
    }
    history_sql = "SELECT id, alias, effective_from, CAST(details AS BLOB) FROM factory_price_entries ORDER BY id"
    engine = migration_engine(db_uri=factory_home.db_uri)
    config = lineage.factory_alembic_config()
    try:
        with engine.begin() as connection:
            config.attributes["connection"] = connection
            command.upgrade(config, previous)
            insert_price = (
                "INSERT INTO factory_price_entries(id, alias, effective_from, details) VALUES (?, 'gpt-sol', ?, ?)"
            )
            connection.exec_driver_sql(insert_price, (1, bundle_date, json.dumps(details)))
            observed_at = bundle_date
            active_ids = [1]
            if was_live:
                observed_at = "2026-12-02 09:30:00.000000"
                active_ids = [2]
                live_details = {**details, "usd_per_mtok_input": "8.25"}
                connection.exec_driver_sql(insert_price, (2, observed_at, json.dumps(live_details)))
            connection.exec_driver_sql(
                "INSERT INTO factory_price_catalog(id, observed_at, active_price_ids) VALUES (1, ?, ?)",
                (observed_at, json.dumps(active_ids)),
            )

        before = factory_home.rows(sql=history_sql)
        lineage.run_factory_migrations(db_uri=factory_home.db_uri)
        assert factory_home.rows(sql=history_sql) == before
        with read_transaction(db_uri=factory_home.db_uri) as session:
            catalog = session.get(FactoryPriceCatalog, 1)
            sol = current_prices(session=session)["gpt-sol"]
            if was_live:
                assert catalog.publication_time == 0
                assert not should_seed_snapshot(session=session, snapshot_date=next_bundle)
                assert sol.accepted_aliases == ()
                assert sol.usd_per_mtok_input == Decimal("8.25")
            else:
                assert catalog.publication_time is None
                assert should_seed_snapshot(session=session, snapshot_date=next_bundle)
                assert sol.usd_per_mtok_input == Decimal("2.00")
                legacy_bundle = files("cowork.factory").joinpath("model-policy-2026-12-02.json")
                assert sol.accepted_aliases == (("gpt-6.1-sol",) if legacy_bundle.is_file() else ())

        with engine.begin() as connection:
            config.attributes["connection"] = connection
            command.downgrade(config, previous)
        assert factory_home.rows(sql=history_sql) == before
    finally:
        engine.dispose()


def test_a_new_app_revision_moves_the_apps_chain_alone(factory_home, tmp_path, monkeypatch):
    """A newer checkout that adds an app revision: the app's chain moves to it
    and keeps one head, and the factory lineage stays at its heads. The backup
    is taken before the app's chain runs, on a start where the factory lineage
    already ran."""
    run_dev_setup()
    old_app_head = _app_head()
    factory_heads = _factory_heads()
    _add_an_app_revision(tmp_path=tmp_path, monkeypatch=monkeypatch)

    run_dev_setup()

    assert ScriptDirectory.from_config(_alembic_config("sqlite://")).get_heads() == [NEW_APP_REVISION]
    assert factory_home.rows(sql="SELECT version_num FROM alembic_version") == [(NEW_APP_REVISION,)]
    assert _stored_factory_heads(store=factory_home) == factory_heads
    assert factory_home.rows(sql="SELECT public_head, factory_head FROM factory_lineage_commits ORDER BY id")[-1] == (
        NEW_APP_REVISION,
        ",".join(factory_heads),
    )
    # The backup holds the database as it was before the app's chain moved.
    backup = sqlite3.connect(backup_path(database=factory_home.database))
    try:
        assert backup.execute("SELECT version_num FROM alembic_version").fetchall() == [(old_app_head,)]
        assert backup.execute("SELECT name FROM sqlite_master WHERE name = 'added_probe'").fetchall() == []
    finally:
        backup.close()


def test_a_move_of_the_apps_chain_keeps_its_row_when_the_factory_revision_fails(
    factory_home, lineage_copy, tmp_path, monkeypatch
):
    """The app's chain commits before the factory step runs. When a factory
    revision then fails, the chain's move still has a row naming the checkout's
    commit, so an older build's refusal names the commit that moved it."""
    run_dev_setup()
    old_app_head = _app_head()
    shipped = _factory_heads()
    _add_an_app_revision(tmp_path=tmp_path, monkeypatch=monkeypatch)
    _add_factory_revision(
        lineage_copy=lineage_copy,
        revision="5f6a7b8c9d0e",
        parents=shipped,
        upgrade='raise RuntimeError("the factory revision fails")',
    )

    with pytest.raises(FactoryMigrationFailed):
        run_dev_setup()

    assert factory_home.rows(sql="SELECT version_num FROM alembic_version") == [(NEW_APP_REVISION,)]
    assert _stored_factory_heads(store=factory_home) == shipped
    assert factory_home.rows(
        sql='SELECT "commit", public_head, factory_head FROM factory_lineage_commits ORDER BY id'
    ) == [
        (lineage.checkout_commit(), old_app_head, ",".join(shipped)),
        (lineage.checkout_commit(), NEW_APP_REVISION, ",".join(shipped)),
    ]


def test_a_restart_with_nothing_to_migrate_takes_no_backup_and_records_nothing(factory_home):
    run_dev_setup()
    run_dev_setup()

    assert not backup_path(database=factory_home.database).exists()
    assert len(factory_home.rows(sql="SELECT id FROM factory_lineage_commits")) == 1


def test_an_app_database_the_factory_never_ran_on_is_backed_up_and_joins_the_lineage(factory_home):
    engine = create_engine(factory_home.db_uri)
    run_schema_migrations(engine, factory_home.db_uri)
    engine.dispose()
    assert factory_home.rows(sql="SELECT name FROM sqlite_master WHERE name = 'alembic_version_factory'") == []

    run_dev_setup()

    assert factory_home.rows(sql="SELECT version_num FROM alembic_version") == [(_app_head(),)]
    assert _stored_factory_heads(store=factory_home) == _factory_heads()
    assert backup_path(database=factory_home.database).exists()


def _write(*, path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


COMMIT_A = "a" * 40
COMMIT_B = "b" * 40


def test_checkout_commit_reads_a_detached_head(tmp_path):
    _write(path=tmp_path / ".git" / "HEAD", text=COMMIT_A + "\n")
    assert lineage.checkout_commit(folder=tmp_path) == COMMIT_A


def test_checkout_commit_reads_a_loose_branch_ref(tmp_path):
    _write(path=tmp_path / ".git" / "HEAD", text="ref: refs/heads/factory-m0\n")
    _write(path=tmp_path / ".git" / "refs" / "heads" / "factory-m0", text=COMMIT_A + "\n")
    assert lineage.checkout_commit(folder=tmp_path) == COMMIT_A


def test_checkout_commit_reads_a_packed_ref(tmp_path):
    _write(path=tmp_path / ".git" / "HEAD", text="ref: refs/heads/factory-m0\n")
    _write(path=tmp_path / ".git" / "packed-refs", text=f"# pack-refs\n{COMMIT_B} refs/heads/other\n{COMMIT_A} refs/heads/factory-m0\n")
    assert lineage.checkout_commit(folder=tmp_path) == COMMIT_A


def test_checkout_commit_reads_a_worktree(tmp_path):
    main = tmp_path / "main" / ".git"
    _write(path=main / "refs" / "heads" / "feature", text=COMMIT_B + "\n")
    _write(path=main / "worktrees" / "wt" / "HEAD", text="ref: refs/heads/feature\n")
    _write(path=main / "worktrees" / "wt" / "commondir", text="../..\n")
    _write(path=tmp_path / "wt" / ".git", text=f"gitdir: {main / 'worktrees' / 'wt'}\n")
    assert lineage.checkout_commit(folder=tmp_path / "wt") == COMMIT_B


def test_checkout_commit_is_unknown_without_a_checkout(tmp_path):
    assert lineage.checkout_commit(folder=tmp_path) == lineage.UNKNOWN_COMMIT
    _write(path=tmp_path / ".git" / "HEAD", text="ref: refs/heads/missing\n")
    assert lineage.checkout_commit(folder=tmp_path) == lineage.UNKNOWN_COMMIT


def test_checkout_commit_accepts_a_sha256_commit(tmp_path):
    _write(path=tmp_path / ".git" / "HEAD", text="c" * 64 + "\n")
    assert lineage.checkout_commit(folder=tmp_path) == "c" * 64


def test_checkout_head_names_the_ref_and_tells_no_checkout_from_an_unreadable_one(tmp_path):
    assert lineage.checkout_head(folder=tmp_path) is None
    _write(path=tmp_path / ".git" / "HEAD", text="ref: refs/heads/factory-m0\n")
    with pytest.raises(lineage.CheckoutUnreadable):
        lineage.checkout_head(folder=tmp_path)
    _write(path=tmp_path / ".git" / "refs" / "heads" / "factory-m0", text="not a commit\n")
    with pytest.raises(lineage.CheckoutUnreadable):
        lineage.checkout_head(folder=tmp_path)
    _write(path=tmp_path / ".git" / "refs" / "heads" / "factory-m0", text=COMMIT_A + "\n")
    assert lineage.checkout_head(folder=tmp_path) == lineage.CheckoutHead(ref="refs/heads/factory-m0", commit=COMMIT_A)
    _write(path=tmp_path / ".git" / "HEAD", text=COMMIT_B + "\n")
    assert lineage.checkout_head(folder=tmp_path) == lineage.CheckoutHead(ref=None, commit=COMMIT_B)


def test_the_running_checkout_commit_is_read():
    commit = lineage.checkout_commit()
    if not (lineage._CHECKOUT / ".git").exists():
        assert commit == lineage.UNKNOWN_COMMIT
        return
    assert lineage._COMMIT_SHAPE.fullmatch(commit), commit
    assert os.path.isdir(lineage._CHECKOUT / "cowork")


def test_the_apps_autogenerate_proposes_nothing_for_the_factory_tables(factory_home):
    """The app's autogenerate compare (``alembic check``, through the app's own
    env.py) against a database a start brought to both heads names no factory
    table. The app's models already differ from its migrations in a few column
    types and an index, so the check can report those; only the factory
    tables must stay out of it."""
    from alembic import command
    from alembic.util.exc import AutogenerateDiffsDetected

    run_dev_setup()
    assert factory_home.rows(sql="SELECT name FROM sqlite_master WHERE name = 'factory_lineage_commits'")
    # The app's own config, without alembic.ini: env.py runs fileConfig on the
    # ini, which disables every logger that already exists in this process.
    config = _alembic_config(factory_home.db_uri)

    try:
        command.check(config)
        proposed = ""
    except AutogenerateDiffsDetected as diffs:
        proposed = str(diffs)

    assert all(table_name not in proposed for table_name in FACTORY_METADATA.tables)
    assert lineage.FACTORY_VERSION_TABLE not in proposed
    # The word index and its shadow tables, which no model holds, are there and stay out of it too.
    made = {name for (name,) in factory_home.rows(sql="SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert TEXT_INDEX_TABLES <= made
    assert all(table_name not in proposed for table_name in LIBRARY_TEXT_INDEX_TABLES)
    assert not any(skip_factory_tables(table_name, "table", {}) for table_name in LIBRARY_TEXT_INDEX_TABLES)


def test_factory_autogenerate_preserves_the_cross_lineage_project_key(factory_home):
    from alembic import command

    run_dev_setup()
    command.check(lineage.factory_alembic_config())


def test_code_project_import_uses_the_factory_backup_and_downgrades_alone(factory_home, tmp_path, monkeypatch):
    import json
    import sqlite3

    from alembic import command
    from sqlalchemy import inspect
    from sqlmodel import Session

    from cowork.coding.project_import import import_code_projects
    from cowork.db.session import get_engine
    from cowork.factory.connection_rules import migration_engine
    from cowork.factory.event_stream import append_event, stream_position
    from cowork.factory.events import TurnStarted, TurnStartedData
    from cowork.models.project import Project

    previous = "34ce8cd63dfd"
    coding = tmp_path / "coding"
    catalogue = coding / "projects"
    catalogue.mkdir(parents=True)
    monkeypatch.setenv("COWORK_CODING_DIR", str(coding))
    from cowork.common.settings.app_settings import get_app_settings
    get_app_settings.cache_clear()
    run_dev_setup()
    checkout = tmp_path / "source"
    checkout.mkdir()
    with Session(get_engine(factory_home.db_uri), expire_on_commit=False) as raw:
        project = Project(name="source", display_name="Source", path=str(checkout))
        raw.add(project)
        raw.commit()
        project_id = project.id
    code_file = catalogue / "old.json"
    code_file.write_text(json.dumps({
        "id": "old", "name": "Source", "folders": [{"id": "src", "name": "Source", "path": str(checkout)}],
    }))
    original = code_file.read_bytes()
    engine = migration_engine(db_uri=factory_home.db_uri)
    config = lineage.factory_alembic_config()

    def downgrade():
        with engine.begin() as conn:
            config.attributes["connection"] = conn
            command.downgrade(config, previous)
            assert lineage.public_heads(connection=conn) == (_app_head(),)
            assert lineage.factory_heads(connection=conn) == (previous,)
            assert not inspect(conn).has_table("factory_code_project_aliases")

    try:
        event = TurnStarted(
            user_id="user-1", project_id=str(project_id), session_id="s-1", harness="claude_code", source="hook",
            data=TurnStartedData(turn_index=0, opened_by="user", prompt="Before the import"),
        )
        saved = append_event(db_uri=factory_home.db_uri, event=event).row
        before = stream_position(db_uri=factory_home.db_uri)
        downgrade()
        # The work item UUID revision sits above ``previous`` and moves the epoch each way. The code project
        # revision and the import keep the stream's events and its last seq.
        position = stream_position(db_uri=factory_home.db_uri)
        assert position.last_seq == before.last_seq and position.epoch > before.epoch
        run_dev_setup()
        assert import_code_projects() == 1
        assert factory_home.rows(sql="SELECT legacy_id FROM factory_code_project_aliases") == [("old",)]
        assert factory_home.rows(sql="PRAGMA foreign_key_check") == []
        with sqlite3.connect(backup_path(database=factory_home.database)) as backup:
            assert backup.execute("SELECT version_num FROM alembic_version_factory").fetchall() == [(previous,)]
            assert backup.execute("SELECT COUNT(*) FROM projects WHERE name='source'").fetchone() == (1,)
            assert backup.execute("SELECT event_id, seq FROM factory_events").fetchall() == [(saved.event_id, saved.seq)]
            assert backup.execute("SELECT epoch, last_seq FROM factory_stream").fetchone() == position
            assert not backup.execute("SELECT name FROM sqlite_master WHERE name='factory_code_project_aliases'").fetchall()

        # The app's parent table and its factory-owned aliases share a physical FK.
        with engine.connect() as conn:
            assert inspect(conn).get_foreign_keys("factory_code_project_aliases")[0]["options"]["ondelete"] == "CASCADE"
        with Session(get_engine(factory_home.db_uri)) as raw:
            raw.delete(raw.get(Project, project_id))
            raw.commit()
        assert factory_home.rows(sql="SELECT legacy_id FROM factory_code_project_aliases") == []
        assert factory_home.rows(sql="PRAGMA foreign_key_check") == []
        assert stream_position(db_uri=factory_home.db_uri).last_seq == position.last_seq
        downgrade()
        assert stream_position(db_uri=factory_home.db_uri).last_seq == position.last_seq
        assert factory_home.rows(sql="SELECT event_id FROM factory_events ORDER BY seq") == [(saved.event_id,)]
    finally:
        engine.dispose()
    assert code_file.read_bytes() == original


def test_claude_proxy_receipt_round_trip_preserves_pending_reads(factory_home):
    """Upgrade an existing due mark, and roll back only the fields that identify Claude's proxy visit."""
    receipt_revision = "c6835d42ea91"
    parent = lineage.factory_script().get_revision(receipt_revision).down_revision
    _upgrade_store(store=factory_home, revisions=(parent,))
    engine = migration_engine(db_uri=factory_home.db_uri)
    try:
        with engine.begin() as db:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = db
            # The read mark names an existing session even in a store that predates Claude metering.
            db.exec_driver_sql("""
                INSERT INTO factory_session_records
                    (session_id, schema_version, record_version, started_by, user_id, project_id,
                     flow_agent, prs, attempt, launch, agent, models, working_seconds, elapsed_seconds,
                     usd_unpriced_requests, interventions, outcome, outcome_source, started_at, last_activity_at)
                VALUES ('hosted', 1, 1, 'user', 'user', 'project', 'build', '[]', 1, '{}',
                        'claude_code', '[]', 0, 0, 0, '{}', 'open', 'none', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
            """)
            mark = "SELECT mark_seq, attempts FROM factory_mindshub_reads WHERE session_id = 'hosted'"
            db.exec_driver_sql("INSERT INTO factory_mindshub_reads (session_id, mark_seq, attempts) VALUES ('hosted', 5, 2)")
            command.upgrade(config, receipt_revision)
            receipt = ("SELECT claude_proxy_launch_seq, claude_proxy_account, claude_proxy_org, claude_proxy_origin, "
                       "claude_proxy_key_digest FROM factory_mindshub_reads WHERE session_id = 'hosted'")
            assert tuple(db.exec_driver_sql(receipt).one()) == (None,) * 5
            db.exec_driver_sql("UPDATE factory_mindshub_reads SET claude_proxy_account = 'owner' WHERE session_id = 'hosted'")
            command.downgrade(config, parent)
            assert tuple(db.exec_driver_sql(mark).one()) == (5, 2)
            assert all(not col[1].startswith("claude_proxy_") for col in db.exec_driver_sql("PRAGMA table_info(factory_mindshub_reads)"))
            command.upgrade(config, receipt_revision)
            assert tuple(db.exec_driver_sql(receipt).one()) == (None,) * 5
            assert tuple(db.exec_driver_sql(mark).one()) == (5, 2)
    finally:
        engine.dispose()


def test_the_rollback_before_mindshub_reads_drops_its_table_and_the_upgrade_creates_it_empty(factory_home):
    """FACTORY.md's rollback: downgrading the lineage to ``3f6c2a9d8e14`` and then to
    ``3f6c2a9d8e14@-1`` leaves ``825d18dd80a9`` as the one head, drops
    ``factory_mindshub_reads`` and keeps every other table. The Library tray's revision
    ``e3005ebe55c5``, the Project extra folders' revision ``af65798f277f``, the send records'
    ``b4e7d2a91c06``, the Library folder's ``bd938e5909bb``, Shared context's ``e7c4b1a95d32`` and the project
    modes' ``7d3d4991bc6c`` come after ``3f6c2a9d8e14`` in the chain, so the first downgrade also drops the tray's
    three tables, ``factory_project_extra_folders``, ``factory_send_records``, the Library folder's two,
    ``factory_project_shared_contexts``, ``factory_project_modes`` and the message sessions' two
    (``MESSAGE_SESSION_TABLES``). The work item UUID revision ``38b1a02451e9``,
    the standards' revision ``3c7a9e1d5b20`` and the repository facts' revision ``9137e8a10e7d`` come
    after ``3f6c2a9d8e14`` too, so the downgrade brings back ``factory_work_item_counters`` and drops
    ``factory_memory_folders`` and ``factory_memory_sources``. The next upgrade creates each dropped table
    again with no row and drops the counters again."""
    from alembic import command
    from sqlalchemy import inspect

    from cowork.factory.connection_rules import migration_engine

    later_tables = {
        "library_tray_notes", "library_tray_sends", "library_tray_send_notes", "factory_project_extra_folders",
        "factory_send_records", "factory_project_library_folders", "library_unlisted_files",
        "factory_project_shared_contexts", "factory_project_modes", "factory_project_claude_trust",
        *MESSAGE_SESSION_TABLES,
    }
    engine = migration_engine(db_uri=factory_home.db_uri)
    try:
        lineage.run_factory_migrations(db_uri=factory_home.db_uri)
        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            head_tables = set(inspect(connection).get_table_names())
            assert "factory_mindshub_reads" in head_tables
            assert later_tables <= head_tables

            command.downgrade(config, "3f6c2a9d8e14")
            assert lineage.factory_heads(connection=connection) == ("3f6c2a9d8e14",)
            command.downgrade(config, "3f6c2a9d8e14@-1")

            assert lineage.factory_heads(connection=connection) == ("825d18dd80a9",)
            assert set(inspect(connection).get_table_names()) == head_tables - FINDINGS_TABLES - HARNESS_MEASUREMENT_TABLES - THREAD_TABLES - TEXT_INDEX_TABLES - {
                "factory_claude_usage_periods",
                "factory_mindshub_reads", "factory_project_worktree_folders", "factory_memory_folders", "factory_lifecycle_operations",
                "factory_memory_sources", "factory_inbox_read_state", "factory_change_turns", "factory_plan_estimates", "factory_work_item_comments",
                "factory_hook_timings", "factory_coordinator_suggestions", "factory_linear_writes", "factory_branch_volumes",
            } - later_tables | {"factory_work_item_counters"}

        lineage.run_factory_migrations(db_uri=factory_home.db_uri)
        with engine.connect() as connection:
            assert lineage.factory_heads(connection=connection) == _factory_heads()
            assert set(inspect(connection).get_table_names()) == head_tables
            assert connection.exec_driver_sql("SELECT COUNT(*) FROM factory_mindshub_reads").scalar() == 0
            for table in sorted(later_tables):
                assert connection.exec_driver_sql(f"SELECT COUNT(*) FROM {table}").scalar() == 0
    finally:
        engine.dispose()


def test_the_rollback_before_the_cost_lines_drops_its_column_and_the_tray_tables(factory_home):
    """FACTORY.md's rollback of the cost lines: downgrading the lineage to ``91ce472d89ce``, the
    revision below them, leaves it as the one head and drops ``factory_work_item_rollups.cost_line``.
    The Library tray's revisions, the Project extra folders' revision, the send records', the Library
    folder's ``bd938e5909bb``, Shared context's ``e7c4b1a95d32`` and the project modes' ``7d3d4991bc6c`` sit
    above the cost lines, so the same downgrade drops the tray's three tables, ``factory_project_extra_folders``,
    ``factory_send_records``, the repository facts' table, the Library folder's two,
    ``factory_project_shared_contexts``, ``factory_project_modes`` and the message sessions' two
    (``MESSAGE_SESSION_TABLES``), the standards' revision's downgrade drops ``factory_memory_folders``, and the work item
    UUID revision's downgrade brings back ``factory_work_item_counters``. The next upgrade adds the column,
    creates each dropped table again with no row and drops the counters again."""
    from alembic import command
    from sqlalchemy import inspect

    from cowork.factory.connection_rules import migration_engine

    tray_tables = {
        "library_tray_notes", "library_tray_sends", "library_tray_send_notes", "factory_project_extra_folders",
        "factory_send_records", "factory_project_library_folders", "library_unlisted_files",
        "factory_project_shared_contexts", "factory_project_modes", "factory_project_claude_trust",
        *MESSAGE_SESSION_TABLES,
    }
    engine = migration_engine(db_uri=factory_home.db_uri)

    def rollup_columns(connection) -> set[str]:
        return {column["name"] for column in inspect(connection).get_columns("factory_work_item_rollups")}

    try:
        lineage.run_factory_migrations(db_uri=factory_home.db_uri)
        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            head_tables = set(inspect(connection).get_table_names())
            assert tray_tables <= head_tables
            assert "cost_line" in rollup_columns(connection)

            command.downgrade(config, "91ce472d89ce")

            assert lineage.factory_heads(connection=connection) == ("91ce472d89ce",)
            assert "cost_line" not in rollup_columns(connection)
            assert set(inspect(connection).get_table_names()) == (
                head_tables - FINDINGS_TABLES - HARNESS_MEASUREMENT_TABLES - THREAD_TABLES - TEXT_INDEX_TABLES - {"factory_project_worktree_folders", "factory_memory_folders", "factory_lifecycle_operations",
                               "factory_memory_sources", "factory_inbox_read_state", "factory_change_turns", "factory_claude_usage_periods",
                               "factory_plan_estimates", "factory_work_item_comments", "factory_hook_timings",
                               "factory_coordinator_suggestions", "factory_linear_writes", "factory_branch_volumes"} - tray_tables
                | {"factory_work_item_counters"}
            )

        lineage.run_factory_migrations(db_uri=factory_home.db_uri)
        with engine.connect() as connection:
            assert lineage.factory_heads(connection=connection) == _factory_heads()
            assert set(inspect(connection).get_table_names()) == head_tables
            assert "cost_line" in rollup_columns(connection)
            for table in sorted(tray_tables):
                assert connection.exec_driver_sql(f"SELECT COUNT(*) FROM {table}").scalar() == 0
    finally:
        engine.dispose()


def test_the_tray_send_note_count_revision_counts_each_stored_send_s_notes(factory_home):
    """A send stored at the published tray head gets the number of notes it carries, and the
    downgrade drops the column, and the tables of the revisions above it."""
    from alembic import command
    from sqlalchemy import inspect

    from cowork.factory.connection_rules import migration_engine

    engine = migration_engine(db_uri=factory_home.db_uri)
    try:
        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            command.upgrade(config, "e3005ebe55c5")
            connection.exec_driver_sql(
                "INSERT INTO library_pages (page_id, owner_user_id, project_id, kind, title, path, head_version, "
                "open_asks, created_at, updated_at) VALUES ('pg_1', 'owner', 'project', 'findings', 'Findings', "
                "'findings.md', 1, 0, '2026-12-01', '2026-12-01')"
            )
            for note_id in ("tn_1", "tn_2", "tn_3"):
                connection.exec_driver_sql(
                    "INSERT INTO library_tray_notes (note_id, owner_user_id, project_id, page_id, request_id, anchor, "
                    f"created_at) VALUES ('{note_id}', 'owner', 'project', 'pg_1', '{note_id}', '{{}}', '2026-12-01')"
                )
            for send_id in ("snd_two", "snd_one", "snd_held"):
                connection.exec_driver_sql(
                    "INSERT INTO library_tray_sends (send_id, owner_user_id, project_id, page_id, session_id, "
                    "agent_name, harness, state, inline, parts, spans, created_at, updated_at) VALUES "
                    f"('{send_id}', 'owner', 'project', 'pg_1', 'writer', 'writer', 'claude_code', 'typed', 1, "
                    "'[]', '[]', '2026-12-01', '2026-12-01')"
                )
            for position, (send_id, note_id) in enumerate(
                [("snd_two", "tn_1"), ("snd_two", "tn_2"), ("snd_one", "tn_3")],
            ):
                connection.exec_driver_sql(
                    "INSERT INTO library_tray_send_notes (send_id, note_id, position, resolved_version, line) "
                    f"VALUES ('{send_id}', '{note_id}', {position}, 1, 3)"
                )
        lineage.run_factory_migrations(db_uri=factory_home.db_uri)
        assert sorted(factory_home.rows(sql="SELECT send_id, note_count FROM library_tray_sends")) == [
            ("snd_held", 0), ("snd_one", 1), ("snd_two", 2),
        ]
        assert factory_home.rows(sql=(
            "SELECT DISTINCT session_id, recipient_kind, recipient_reason, intent, summary, writer_context, "
            "engine_instruction_id, transfer_attempt_id FROM library_tray_sends"
        )) == [("writer", "writer", "wrote_page", "discuss", None, None, None, None)]

        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            # The Library folder's revision and its joins sit at the head; drop them first, so
            # the next downgrade drops only the worktree folders', the Project
            # extra folders', the send records', the standards' and the work
            # item lifecycle's tables and the note count, and brings back the
            # work item counters.
            command.downgrade(config, LIBRARY_FOLDER_ROLLBACK)
            tables = set(inspect(connection).get_table_names())
            command.downgrade(config, "e3005ebe55c5")
            assert lineage.factory_heads(connection=connection) == ("e3005ebe55c5",)
            assert {"note_count", "recipient_kind", "recipient_reason", "intent", "summary", "writer_context",
                    "engine_instruction_id", "transfer_attempt_id"}.isdisjoint(
                column["name"] for column in inspect(connection).get_columns("library_tray_sends")
            )
            # The worktree folders', Project extra folders', send records', work item UUID, standards', repository
            # facts' and change turns' revisions sit above the tray's, so the same downgrade drops the tables of all
            # but the UUID revision and brings back the work item counters.
            assert set(inspect(connection).get_table_names()) == tables - HARNESS_MEASUREMENT_TABLES - {
                "factory_project_worktree_folders", "factory_project_extra_folders", "factory_send_records",
                "factory_project_claude_trust",
                "factory_memory_folders", "factory_lifecycle_operations", "factory_memory_sources", "factory_inbox_read_state", "factory_change_turns", "factory_claude_usage_periods",
                "factory_plan_estimates", "factory_work_item_comments", "factory_hook_timings", "factory_coordinator_suggestions",
            } | {"factory_work_item_counters"}
            assert connection.exec_driver_sql("SELECT COUNT(*) FROM library_tray_sends").scalar() == 3
    finally:
        engine.dispose()


def _memory_change_card(*, ask_id: str, scope: str, slot: str) -> str:
    """An open outside-edit card on ``slot`` in ``scope``, as the head stores it."""
    change = f'{{"scope": "{scope}", "slot": "{slot}", "external_version_id": "2", "diff": "+x"}}'
    return (
        "INSERT INTO asks (ask_id, user_id, project_id, source, kind, summary, questions, parts, secret, rules, "
        "messages_unchecked, changes, files, answerable_in, state, opened_at, memory_change) "
        f"VALUES ('{ask_id}', 'owner', 'alpha', 'sidecar', 'memory_change', 'Changed outside Cowork', '[]', '[]', 0, "
        f"'[]', 0, '[]', '[]', '[\"inbox\"]', 'open', CURRENT_TIMESTAMP, '{change}')"
    )


def test_the_standards_revision_adds_the_source_and_the_memory_folders_and_its_downgrade_drops_them(factory_home):
    """A slot version stored before the revision has no source, and the downgrade drops the column and the table.
    It first deletes the standards' versions and their outside-edit cards, which the code before it can't parse, and
    keeps every memory slot's version and card."""
    from alembic import command
    from sqlalchemy import inspect

    from cowork.factory.connection_rules import migration_engine

    engine = migration_engine(db_uri=factory_home.db_uri)
    try:
        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            command.upgrade(config, "38b1a02451e9")
            connection.exec_driver_sql("INSERT INTO page_blobs (sha256, body) VALUES ('digest', x'')")
            connection.exec_driver_sql(
                "INSERT INTO factory_memory_slot_versions (project_key, slot, version, sha256, actor, created_at) "
                "VALUES ('', 'rules', 1, 'digest', '{\"kind\": \"external\"}', '2026-12-01')"
            )
        lineage.run_factory_migrations(db_uri=factory_home.db_uri)
        assert factory_home.rows(sql="SELECT slot, source_name FROM factory_memory_slot_versions") == [("rules", None)]
        assert factory_home.rows(sql="SELECT * FROM factory_memory_folders") == []

        with engine.begin() as connection:
            connection.exec_driver_sql(
                "INSERT INTO factory_memory_slot_versions (project_key, slot, version, sha256, actor, created_at, "
                "source_name) VALUES "
                "('standards', 'coding', 1, 'digest', '{\"kind\": \"external\"}', '2026-12-01', NULL), "
                "('standards', 'coding', 2, 'digest', '{\"kind\": \"user\", \"id\": \"owner\"}', '2026-12-01', "
                "'coding.md')"
            )
            connection.exec_driver_sql(_memory_change_card(ask_id="standard-card", scope="standards", slot="coding"))
            connection.exec_driver_sql(_memory_change_card(ask_id="rules-card", scope="global", slot="rules"))

        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            command.downgrade(config, "38b1a02451e9")
            assert "factory_memory_folders" not in inspect(connection).get_table_names()
            assert "source_name" not in {
                column["name"] for column in inspect(connection).get_columns("factory_memory_slot_versions")
            }
            assert connection.exec_driver_sql(
                "SELECT project_key, slot, version FROM factory_memory_slot_versions",
            ).fetchall() == [("", "rules", 1)]
            assert connection.exec_driver_sql(
                "SELECT ask_id FROM asks WHERE kind = 'memory_change'",
            ).fetchall() == [("rules-card",)]
    finally:
        engine.dispose()


def _rule_card(*, ask_id: str, scopes: list[str]) -> str:
    """An open rule card holding one item in each of ``scopes``, as the head stores it."""
    items = ", ".join(f'{{"slot": "lessons", "text": "Run make test.", "scope": "{scope}"}}' for scope in scopes)
    return (
        "INSERT INTO asks (ask_id, user_id, project_id, source, kind, summary, questions, parts, secret, rules, "
        "messages_unchecked, changes, files, answerable_in, state, opened_at) "
        f"VALUES ('{ask_id}', 'owner', 'alpha', 'sidecar', 'rule_proposal', 'Save what it learned', '[]', '[]', 0, "
        f"'[{items}]', 0, '[]', '[]', '[\"inbox\"]', 'open', CURRENT_TIMESTAMP)"
    )


def test_the_repository_facts_downgrade_deletes_what_the_code_before_it_cant_parse(factory_home):
    """The downgrade drops the sources table. It first deletes a repository's outside-edit cards, every rule card that
    holds a repository fact and the repository tiers' slot versions, and keeps every other card and version."""
    from alembic import command
    from sqlalchemy import inspect

    from cowork.factory.connection_rules import migration_engine

    lineage.run_factory_migrations(db_uri=factory_home.db_uri)
    engine = migration_engine(db_uri=factory_home.db_uri)
    try:
        with engine.begin() as connection:
            connection.exec_driver_sql("INSERT INTO page_blobs (sha256, body) VALUES ('digest', x'')")
            connection.exec_driver_sql(
                "INSERT INTO factory_memory_slot_versions (project_key, slot, version, sha256, actor, created_at) VALUES "
                "('', 'rules', 1, 'digest', '{\"kind\": \"external\"}', '2026-12-01'), "
                "('repo:github.com/example-org/svc', 'lessons', 1, 'digest', '{\"kind\": \"external\"}', '2026-12-01')"
            )
            connection.exec_driver_sql(_memory_change_card(ask_id="facts-card", scope="repository", slot="lessons"))
            connection.exec_driver_sql(_memory_change_card(ask_id="rules-card", scope="global", slot="rules"))
            connection.exec_driver_sql(_rule_card(ask_id="fact-rule-card", scopes=["project", "repository"]))
            connection.exec_driver_sql(_rule_card(ask_id="lesson-rule-card", scopes=["project"]))

        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            # The facts' revision is a sibling on the standards' revision, and the join e97b69664e07 names it and the
            # base's head as its parents, so a downgrade along the facts' branch to the standards' revision drops both,
            # with any join above them, such as a75b245539e9, and leaves the other heads.
            command.downgrade(config, "9137e8a10e7d@3c7a9e1d5b20")
            assert lineage.factory_heads(connection=connection) == _heads_without("9137e8a10e7d")
            assert "factory_memory_sources" not in inspect(connection).get_table_names()
            assert connection.exec_driver_sql(
                "SELECT project_key, slot FROM factory_memory_slot_versions",
            ).fetchall() == [("", "rules")]
            assert connection.exec_driver_sql("SELECT ask_id FROM asks ORDER BY ask_id").fetchall() == [
                ("lesson-rule-card",), ("rules-card",),
            ]
    finally:
        engine.dispose()


def test_the_project_modes_rollback_drops_only_the_kept_picks_and_leaves_the_siblings_as_heads(
    factory_home, factory_work_item_project,
):
    """FACTORY.md's rollback of the Start box's kept Mode picks (``PROJECT_MODES_ROLLBACK``) steps down the branch
    that holds ``7d3d4991bc6c``: the message sessions' ``a94e0c6d17b3`` with its two tables, the joins ``e6a6db0fb956`` and ``0cf4dd3ce92c``, then ``7d3d4991bc6c`` with
    ``factory_project_modes`` and
    every project's pick. It leaves the siblings' join ``d4b45f5b380d`` as the head (``PROJECT_MODES_ROLLBACK_HEADS``)
    with every other table, column and row: the work item repository picks' ``asks.repository_add`` and the
    coordinator suggestions' ``repositories`` and ``repositories_from``, and the Library page text index. A plain
    downgrade to ``2692017a9f83`` would drop those columns too. The next start creates the table again with no row."""
    from uuid import UUID

    from alembic import command
    from sqlalchemy import inspect

    from cowork.factory.connection_rules import migration_engine

    def columns(connection, table: str) -> set[str]:
        return {column["name"] for column in inspect(connection).get_columns(table)}

    lineage.run_factory_migrations(db_uri=factory_home.db_uri)
    engine = migration_engine(db_uri=factory_home.db_uri)
    try:
        with engine.begin() as connection:
            connection.exec_driver_sql(
                "INSERT INTO factory_project_modes (project_id, mode) VALUES (?, 'auto')",
                (UUID(factory_work_item_project).hex,),
            )
            connection.exec_driver_sql(_rule_card(ask_id="repository-card", scopes=["project"]))
            connection.exec_driver_sql(
                "UPDATE asks SET repository_add = '{\"name\": \"svc\"}' WHERE ask_id = 'repository-card'",
            )

        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            head_tables = set(inspect(connection).get_table_names())
            assert {"factory_project_modes", *TEXT_INDEX_TABLES} <= head_tables

            command.downgrade(config, PROJECT_MODES_ROLLBACK)

            assert lineage.factory_heads(connection=connection) == PROJECT_MODES_ROLLBACK_HEADS
            assert set(inspect(connection).get_table_names()) == (
                head_tables - {"factory_project_modes", "factory_branch_volumes"} - MESSAGE_SESSION_TABLES - FINDINGS_TABLES
            )
            assert "repository_add" in columns(connection, "asks")
            assert {"repositories", "repositories_from"} <= columns(connection, "factory_coordinator_suggestions")
            assert connection.exec_driver_sql(
                "SELECT ask_id, repository_add FROM asks",
            ).fetchall() == [("repository-card", '{"name": "svc"}')]

        lineage.run_factory_migrations(db_uri=factory_home.db_uri)
        with engine.connect() as connection:
            assert lineage.factory_heads(connection=connection) == _factory_heads()
            assert set(inspect(connection).get_table_names()) == head_tables
            assert connection.exec_driver_sql("SELECT COUNT(*) FROM factory_project_modes").scalar() == 0
    finally:
        engine.dispose()


@pytest.mark.parametrize("removed", [False, True])
def test_downgrade_preserves_a_worktrees_chosen_root(factory_home, removed):
    """The chosen root must stay even after removal, since a restart can restore that folder."""
    from alembic import command

    from cowork.factory.connection_rules import migration_engine

    lineage.run_factory_migrations(db_uri=factory_home.db_uri)
    engine = migration_engine(db_uri=factory_home.db_uri)
    root = "/chosen/_cowork-factory"
    try:
        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            connection.exec_driver_sql(
                "INSERT INTO factory_worktrees (owner_user_id, session_id, position, kind, path, created_at, "
                "project_id, root_path, removed_at) VALUES ('owner', 'coord', 0, 'private_folder', ?, "
                "CURRENT_TIMESTAMP, 'project', ?, ?)",
                (root + "/workspaces/coord", root, "2026-12-10" if removed else None),
            )
            # The Library folder's revision and its joins sit at the head, above the
            # resume preview's; drop them first, so the refused downgrade is the
            # worktree folders' own.
            command.downgrade(config, LIBRARY_FOLDER_ROLLBACK)
            with pytest.raises(RuntimeError, match="worktrees in a chosen folder"):
                command.downgrade(config, "9983229dba77")
            # The Project extra folders', hosted Codex plan approval's, send records', work item UUID, standards' and
            # repository facts' revisions sit above the worktree folders', so they downgrade before the refusal, and
            # the chosen-root revision stays applied.
            assert lineage.factory_heads(connection=connection) == ("275d68f0a48c",)
            assert connection.exec_driver_sql("SELECT root_path FROM factory_worktrees").scalar_one() == root
    finally:
        engine.dispose()


@pytest.mark.parametrize("previous_base", ["3c7a9e1d5b20", "ca86e8fbff19"])
@pytest.mark.parametrize("preview_head", ["b96fb76fa81a", "2c6ada978541"])
def test_resume_preview_store_keeps_notes_and_gains_integrated_schema(factory_home, previous_base, preview_head):
    from alembic import command
    from alembic.operations import Operations
    from alembic.runtime.migration import MigrationContext
    from sqlalchemy import inspect

    from cowork.factory.connection_rules import migration_engine

    engine = migration_engine(db_uri=factory_home.db_uri)
    try:
        with engine.begin() as db:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = db
            command.upgrade(config, previous_base)
            with Operations.context(MigrationContext.configure(db)):
                lineage.factory_script().get_revision("b96fb76fa81a").module.upgrade()
            command.stamp(config, "b96fb76fa81a")
            db.exec_driver_sql("INSERT INTO factory_kind_of_work_seeds (owner_user_id) VALUES ('resume-owner')")
            command.upgrade(config, preview_head)
            command.upgrade(config, "heads")
            assert set(lineage.factory_heads(connection=db)) == set(lineage.factory_script().get_heads())
            inspector = inspect(db)
            assert "ix_asks_work_item_history" in {index["name"] for index in inspector.get_indexes("asks")}
            assert inspector.has_table("factory_lifecycle_operations")
            for table, expected in (
                ("asks", {"note_continuation", "closed_at"}),
                ("factory_hosted_tabs", {"bypass_available", "claude_config_dir"}),
                ("factory_send_records", {"mail_ids"}),
                ("factory_mail", {"manually_delivered_at"}),
            ):
                assert expected <= {column["name"] for column in inspector.get_columns(table)}
            assert "feature" in db.exec_driver_sql(
                "SELECT kinds FROM factory_kind_of_work_seeds WHERE owner_user_id='resume-owner'"
            ).scalar_one()
            assert not db.exec_driver_sql("PRAGMA foreign_key_check").all()
    finally:
        engine.dispose()


def test_migration_backfills_a_mixed_legacy_conversation(factory_home, factory_work_item_project):
    from cowork.factory.measurement_contracts import Tokens
    from cowork.factory.measurement_writer import flush_due_requests
    from cowork.factory.price_catalog import SNAPSHOT_DATE, load_snapshot
    from cowork.factory.price_store import import_prices
    from cowork.factory.write_path import write_transaction
    from tests.factory.test_measurement_usage import _at, _end, _item, _launch, _submit

    store = factory_home
    lineage.run_factory_migrations(db_uri=store.db_uri)
    with write_transaction(db_uri=store.db_uri) as db:
        import_prices(session=db, entries=load_snapshot(), effective_from=SNAPSHOT_DATE)
    item = _item(store=store, project=factory_work_item_project)
    turn = _launch(store=store, item=item, session_id="legacy", agent="build", harness="codex_engine", first=True)
    for model in ("gpt-6.1-sol", "missing-price"):
        _submit(store=store, turn=turn, request_id=model, seconds=0, model=model,
                tokens=Tokens(input_uncached=100, output=10), route="mindshub")
    _end(store=store, turn=turn)
    flush_due_requests(db_uri=store.db_uri, now=_at(60))

    engine = migration_engine(db_uri=store.db_uri)
    try:
        with engine.begin() as db:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = db
            revision = lineage.factory_script().get_revision("14dc156a87b0")
            command.downgrade(config, revision.down_revision[0])
            # A real legacy store has the published request rows but no priced subtotal.
            before = db.exec_driver_sql("SELECT request_id, usd_list FROM factory_request_records ORDER BY request_id").all()
            assert before == [("gpt-6.1-sol", 300), ("missing-price", None)]
            command.upgrade(config, "heads")
            assert db.exec_driver_sql("SELECT usd_priced, unpriced_requests, unattributed_requests, has_codex_measurements "
                                      "FROM factory_conversation_records WHERE session_id='legacy'").one() == (300, 1, 0, 0)
            assert db.exec_driver_sql("SELECT request_id, usd_list FROM factory_request_records ORDER BY request_id").all() == before
            assert not db.exec_driver_sql("PRAGMA foreign_key_check").all()
    finally:
        engine.dispose()


@pytest.mark.parametrize("pending", ["request", "due_hook", "completion", "vendor", "compaction"])
def test_codex_downgrade_preserves_unsettled_measurements(factory_home, factory_work_item_project, pending):
    from cowork.factory.measurement_contracts import Tokens
    from cowork.factory.measurement_timing import open_compaction_clock
    from cowork.factory.models import FactoryCodexObservation
    from cowork.factory.write_path import write_transaction
    from tests.factory.test_measurement_usage import _at, _item, _launch, _submit

    store = factory_home
    lineage.run_factory_migrations(db_uri=store.db_uri)
    item = _item(store=store, project=factory_work_item_project)
    turn = _launch(store=store, item=item, session_id="tab", agent="build", harness="codex_tab", first=True)
    if pending == "request":
        _submit(store=store, turn=turn, request_id="queued", seconds=1, model="gpt-6.1-sol",
                tokens=Tokens(input_uncached=10), route="codex_own_sign_in")
    else:
        with write_transaction(db_uri=store.db_uri) as db:
            if pending == "compaction":
                open_compaction_clock(db, session_id="tab", conversation="h-tab", conversation_index=1,
                                      turn_index=1, at=_at(1))
            else:
                # Older completions that followed a hook could be left without a deadline.
                db.add(FactoryCodexObservation(
                    session_id="tab", launch_seq=1, observation_id="pending", thread_id="h-tab", at=_at(1),
                    source="hook" if pending == "due_hook" else pending,
                    due_at=_at(31) if pending == "due_hook" else None, payload={},
                ))

    engine = migration_engine(db_uri=store.db_uri)
    try:
        with engine.begin() as db:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = db
            revision = lineage.factory_script().get_revision("14dc156a87b0")
            with pytest.raises(RuntimeError, match="cannot settle pending Codex measurements"):
                command.downgrade(config, revision.down_revision[0])
            assert revision.revision in lineage.factory_heads(connection=db)
            assert db.exec_driver_sql("SELECT count(*) FROM factory_request_records").scalar_one() == 0
            assert db.exec_driver_sql("SELECT count(*) FROM factory_pending_requests").scalar_one() == int(pending == "request")
            assert db.exec_driver_sql("SELECT count(*) FROM factory_codex_observations").scalar_one() == int(
                pending in {"due_hook", "completion", "vendor"},
            )
            assert db.exec_driver_sql(
                "SELECT count(*) FROM factory_turn_clocks WHERE opened_by='compaction' AND ended_at IS NULL"
            ).scalar_one() == int(pending == "compaction")
    finally:
        engine.dispose()


@pytest.mark.parametrize("revisions", [
    pytest.param(("79ea341bc602",), id="plan-estimates"),
    pytest.param(("4ccb5fc1da80",), id="tray-recipients"),
    pytest.param(("1eba17b9e5f5",), id="codex-accounting"),
    pytest.param(("6a83ec5d4192",), id="codex-reconciliation"),
    pytest.param(("d6b9ae850cab",), id="hosted-skills"),
    pytest.param(("6a83ec5d4192", "d6b9ae850cab"), id="both-heads"),
])
def test_start_joins_plan_estimates_and_accounting_from_published_revisions(factory_home, revisions):
    join = lineage.factory_script().get_revision("8e2d9c5a714b")
    assert set(join.down_revision) == {"79ea341bc602", "1eba17b9e5f5"}
    assert set(_parents(script=lineage.factory_script(), revision="5aa32511ba41")) == {"6a83ec5d4192", "d6b9ae850cab"}
    _upgrade_store(store=factory_home, revisions=revisions)
    assert _stored_factory_heads(store=factory_home) == tuple(sorted(revisions))

    if "79ea341bc602" in revisions:
        seed = """INSERT INTO factory_plan_estimates(session_id, value) VALUES ('build', '{"high_hours":4}')"""
        read = """SELECT json_extract(value, '$.high_hours') FROM factory_plan_estimates WHERE session_id='build'"""
        expected = 4
    else:
        # The usage summary's revision 9bf248d8e84c, which follows the join 5aa32511ba41,
        # deletes the hook times written before it, since they name no owner.
        seed = "INSERT INTO factory_hook_timings(received_at, kind, handling_ms) VALUES ('2026-12-15', 'Stop', 3.5)"
        read = "SELECT count(*) FROM factory_hook_timings WHERE kind='Stop'"
        expected = 0
    connection = factory_home.connect()
    try:
        connection.execute(seed)
        connection.commit()
    finally:
        connection.close()

    lineage.run_factory_migrations(db_uri=factory_home.db_uri)

    assert _stored_factory_heads(store=factory_home) == _factory_heads()
    assert factory_home.rows(sql=read) == [(expected,)]
    tables = {name for (name,) in factory_home.rows(sql="SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"factory_plan_estimates", "factory_hook_timings"} | HARNESS_MEASUREMENT_TABLES <= tables
    assert "recipient_kind" in {row[1] for row in factory_home.rows(sql="PRAGMA table_info(library_tray_sends)")}
    assert "codex_usage_only" in {row[1] for row in factory_home.rows(sql="PRAGMA table_info(factory_conversation_records)")}
    assert "project_skills_off" in {row[1] for row in factory_home.rows(sql="PRAGMA table_info(factory_hosted_tabs)")}
