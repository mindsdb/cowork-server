"""Read the last managed settings received even when one Claude clock runs behind the other."""

import json

import pytest
from alembic import command
from sqlmodel import select

from cowork.factory.connection_rules import migration_engine
from cowork.factory.lineage import factory_alembic_config, factory_script, run_factory_migrations
from cowork.factory.models import ClaudeManagedSettings
from cowork.factory.otlp_observations import Observation
from cowork.factory.otlp_store import ingest_logs, last_received_managed_settings, sideload_locked, skill_switches
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_measurement_timing import when
from tests.factory.test_otlp_store import launch, tab as claude_tab

tab = claude_tab


def report(*, capability, second, sequence, switches, truncated=False):
    ingest_logs(capability=capability, observations=[Observation(
        kind="managed_settings_resolved", at=when(second), attributes=switches,
        settings_sequence=sequence, settings_truncated=truncated,
    )])


def last(*, store, user_id="owner"):
    with read_transaction(db_uri=store.db_uri) as db:
        row = last_received_managed_settings(session=db, user_id=user_id)
        if row is None:
            return None
        return row.session_id, row.settings, row.settings_truncated


def locked(*, store, user_id="owner"):
    with read_transaction(db_uri=store.db_uri) as db:
        return sideload_locked(session=db, user_id=user_id)


@pytest.mark.parametrize("enabled", [True, False])
def test_factory_plugin_switch_uses_the_owners_last_whole_report(tab, enabled):
    store, capability = tab
    report(capability=capability, second=1, sequence=1, switches={"cowork-factory@inline": enabled})
    with read_transaction(db_uri=store.db_uri) as db:
        assert skill_switches(session=db, user_id="owner") == (False, enabled)
        assert skill_switches(session=db, user_id="other-owner") == (False, None)


@pytest.mark.parametrize(("switches", "truncated", "expected"), [
    ({"disableSideloadFlags": True}, False, True),
    ({"disableSideloadFlags": True, "disableAllHooks": False}, False, True),
    ({"disableSideloadFlags": False}, False, False),
    ({"allowManagedHooksOnly": True}, False, False),
    # A truncated update leaves every switch unknown, even one it still names.
    ({"disableSideloadFlags": True}, True, False),
])
def test_the_sideload_lock_is_the_last_snapshots_explicit_switch(tab, switches, truncated, expected):
    store, capability = tab
    assert locked(store=store) is False
    report(capability=capability, second=1, sequence=1, switches=switches, truncated=truncated)
    assert locked(store=store) is expected
    # Another user's store rows say nothing about this user.
    assert locked(store=store, user_id="other-owner") is False


def test_the_sideload_lock_follows_the_last_received_snapshot_across_launches(tab):
    store, first = tab
    other = launch(store, first.scope.project_id, session_id="other-tab")
    report(capability=first, second=30, sequence=1, switches={"disableSideloadFlags": True})
    assert locked(store=store) is True
    # A later launch's snapshot wins even when its Claude clock runs behind.
    report(capability=other, second=1, sequence=1, switches={"disableSideloadFlags": False})
    assert locked(store=store) is False
    report(capability=first, second=31, sequence=2, switches={"disableSideloadFlags": True})
    assert locked(store=store) is True


def test_a_later_launchs_truncated_snapshot_keeps_the_lock(tab):
    store, first = tab
    other = launch(store, first.scope.project_id, session_id="other-tab")
    third = launch(store, first.scope.project_id, session_id="third-tab")
    report(capability=first, second=1, sequence=1, switches={"disableSideloadFlags": True})
    # Settings over Claude Code's size cap arrive truncated, so they say nothing about the switch.
    report(capability=other, second=2, sequence=1, switches={}, truncated=True)
    assert last(store=store) == (other.session_id, {}, True)
    assert locked(store=store) is True
    # The next snapshot that arrives whole decides again.
    report(capability=third, second=3, sequence=1, switches={"disableSideloadFlags": False})
    assert locked(store=store) is False


def test_last_received_follows_admission_order_across_launches_but_ignores_replays(tab):
    store, first = tab
    other = launch(store, first.scope.project_id, session_id="other-tab")
    report(capability=first, second=30, sequence=1, switches={"allowManagedHooksOnly": True})
    assert last(store=store) == (first.session_id, {"allowManagedHooksOnly": True}, False)
    report(capability=other, second=1, sequence=7, switches={"disableAllHooks": False})
    report(capability=first, second=30, sequence=1, switches={"allowManagedHooksOnly": True})
    report(capability=first, second=1, sequence=8, switches={"allowManagedModsOnly": True})
    assert last(store=store) == (other.session_id, {"disableAllHooks": False}, False)
    assert last(store=store, user_id="other-owner") is None
    report(capability=first, second=30, sequence=2, switches={}, truncated=True)
    assert last(store=store) == (first.session_id, {}, True)


def test_a_snapshot_kept_before_the_receipt_order_never_outranks_a_later_one(tab):
    """SQLite sorts a NULL last in a descending order, and PostgreSQL first."""
    store, first = tab
    second, third = (launch(store, first.scope.project_id, session_id=f"later-{number}") for number in (1, 2))
    for number, capability in enumerate((first, second), start=1):
        report(capability=capability, second=number, sequence=1, switches={"disableAllHooks": True})
    with write_transaction(db_uri=store.db_uri) as db:
        for row in db.exec(select(ClaudeManagedSettings)):
            row.receipt_order = None
            db.add(row)
    assert last(store=store) is None
    report(capability=third, second=3, sequence=1, switches={"disableAllHooks": False})
    assert last(store=store) == (third.session_id, {"disableAllHooks": False}, False)


def test_tied_settings_keep_the_same_first_observation_in_both_readers(tab):
    store, capability = tab
    observations = [
        Observation(kind="managed_settings_resolved", at=when(1), attributes={"disableAllHooks": blocked})
        for blocked in (True, False)
    ]
    ingest_logs(capability=capability, observations=observations)
    ingest_logs(capability=capability, observations=list(reversed(observations)))
    assert last(store=store) == (capability.session_id, {"disableAllHooks": True}, False)
    assert store.rows(sql="SELECT cause FROM factory_claude_hook_policies") == [("all_hooks_off",)]


@pytest.mark.sqlite_only  # It runs the SQLite lineage.
@pytest.mark.parametrize("second_snapshot", [False, True])
def test_upgrade_keeps_legacy_settings_without_inventing_receipt_order(tab, second_snapshot):
    store, first = tab
    report(capability=first, second=1, sequence=1, switches={"disableAllHooks": True})
    expected = {first.session_id: ({"disableAllHooks": True}, None)}
    if second_snapshot:
        other = launch(store, first.scope.project_id, session_id="other-tab")
        report(capability=other, second=1, sequence=1, switches={"disableAllHooks": False})
        expected[other.session_id] = ({"disableAllHooks": False}, None)

    engine = migration_engine(db_uri=store.db_uri)
    try:
        with engine.begin() as connection:
            config = factory_alembic_config()
            config.attributes["connection"] = connection
            command.downgrade(config, factory_script().get_revision("1fe29c6f08ab").down_revision)
    finally:
        engine.dispose()
    run_factory_migrations(db_uri=store.db_uri)
    legacy = store.rows(sql="SELECT session_id, settings, receipt_order FROM factory_claude_managed_settings")
    assert {sid: (json.loads(settings), receipt) for sid, settings, receipt in legacy} == expected
    assert last(store=store) == (None if second_snapshot else (first.session_id, {"disableAllHooks": True}, False))
    # Even when receipt order is unknown across launches, each has its own dated policy.
    policies = dict(store.rows(sql="SELECT session_id, cause FROM factory_claude_hook_policies"))
    assert policies == {sid: "all_hooks_off" if switches["disableAllHooks"] else None
                        for sid, (switches, _) in expected.items()}

    report(capability=first, second=1, sequence=2, switches={"disableAllHooks": False})
    assert last(store=store) == (first.session_id, {"disableAllHooks": False}, False)
