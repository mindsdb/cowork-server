"""Read the last managed settings received even when one Claude clock runs behind the other."""

import json

import pytest
from alembic import command
from sqlalchemy import event
from sqlmodel import select

from cowork.factory.connection_rules import migration_engine
from cowork.factory.launches import read_sideload
from cowork.factory.lineage import factory_alembic_config, factory_script, run_factory_migrations
from cowork.factory.models import ClaudeManagedSettings
from cowork.factory.notifier import StreamNotifier
from cowork.factory.otlp_observations import Observation
from cowork.factory.otlp_store import (
    LaunchSwitches, ingest_logs, last_received_managed_settings, sideload_locked, skill_switches,
)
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


def switches_of(db, *, user_id="owner", launch_mode="own_login"):
    return skill_switches(session=db, user_id=user_id, launch_mode=launch_mode)


@pytest.mark.parametrize("enabled", [True, False])
def test_factory_plugin_switch_uses_the_owners_last_whole_report(tab, enabled):
    store, capability = tab
    report(capability=capability, second=1, sequence=1, switches={"cowork-factory@inline": enabled})
    with read_transaction(db_uri=store.db_uri) as db:
        assert switches_of(db) == LaunchSwitches(False, enabled, False)
        assert switches_of(db, user_id="other-owner") == LaunchSwitches(False, None, False)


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


@pytest.mark.parametrize(("switches", "expected"), [
    ({"disableAllHooks": True}, True),
    ({"allowManagedHooksOnly": True}, True),
    # Claude Code reads a present value it can't take as the lock turned on.
    ({"allowManagedHooksOnly": "true"}, True), ({"allowManagedHooksOnly": 1}, True), ({"allowManagedHooksOnly": 0}, True),
    ({"allowManagedHooksOnly": ""}, True), ({"allowManagedHooksOnly": []}, True),
    ({"strictPluginOnlyCustomization": True}, True), ({"strictPluginOnlyCustomization": ["skills", "hooks"]}, True),
    ({"strictPluginOnlyCustomization": "true"}, True), ({"strictPluginOnlyCustomization": "false"}, True),
    ({"strictPluginOnlyCustomization": {"hooks": False}}, True), ({"strictPluginOnlyCustomization": 0}, True),
    ({"allowManagedHooksOnly": False, "strictPluginOnlyCustomization": ["hooks"]}, True),
    # The launch's hooks run under these.
    ({}, False), ({"disableAllHooks": False}, False),
    # Claude Code drops a disableAllHooks that isn't a Boolean.
    ({"disableAllHooks": "true"}, False), ({"disableAllHooks": 1}, False),
    ({"allowManagedHooksOnly": False}, False), ({"allowManagedHooksOnly": "false"}, False),
    ({"allowManagedHooksOnly": None}, False),
    ({"strictPluginOnlyCustomization": False}, False), ({"strictPluginOnlyCustomization": None}, False),
    ({"strictPluginOnlyCustomization": []}, False), ({"strictPluginOnlyCustomization": ["skills", "agents"]}, False),
    ({"disableSideloadFlags": True, "allowManagedPermissionRulesOnly": True}, False),
])
def test_the_hooks_lock_is_whether_the_last_snapshot_stops_a_launchs_hooks(tab, switches, expected):
    store, capability = tab
    report(capability=capability, second=1, sequence=1, switches=switches)
    with read_transaction(db_uri=store.db_uri) as db:
        assert switches_of(db).hooks_locked is expected
        # Another user's store rows say nothing about this user.
        assert switches_of(db, user_id="other-owner").hooks_locked is False


def from_sources(*sources, locked=True):
    """The switches of a report whose settings come from ``sources``."""
    locks = {"allowManagedHooksOnly": True, "disableSideloadFlags": True} if locked else {}
    return {**locks, **({"managed_settings.sources": list(sources)} if sources else {})}


#: The last report of the own-login launches and of the MindsHub ones, in the order they came, and whether the next
#: launch of each kind counts as locked.
REPORTS_BY_MODE = {
    "claude.ai's lock, then no settings": ([("own_login", from_sources("remote")), ("mindshub", {})], (True, False)),
    "no settings, then claude.ai's lock": ([("mindshub", {}), ("own_login", from_sources("remote"))], (True, False)),
    "claude.ai's lock alone": ([("own_login", from_sources("remote"))], (True, True)),
    "claude.ai's lock lifted": ([("own_login", from_sources("remote")), ("mindshub", {}), ("own_login", {})], (False, False)),
    "no settings, then a profile's lock": ([("own_login", {}), ("mindshub", from_sources("plist"))], (True, True)),
    "no settings, then a managed file's lock": ([("mindshub", {}), ("own_login", from_sources("file"))], (True, True)),
    "a profile's lock, then no settings": ([("own_login", from_sources("plist")), ("mindshub", {})], (False, False)),
    "a profile's lock, then claude.ai over it": (
        [("mindshub", from_sources("plist")), ("own_login", from_sources("remote", "plist", locked=False))], (False, True)),
    "claude.ai's lock, then a profile without one": (
        [("own_login", from_sources("remote", "plist")), ("mindshub", from_sources("plist", locked=False))], (True, False)),
    "a lock with no source kept, then no settings": ([("own_login", from_sources()), ("mindshub", {})], (True, False)),
}


@pytest.mark.parametrize(("reports", "expected"), REPORTS_BY_MODE.values(), ids=REPORTS_BY_MODE)
def test_a_lock_on_the_computer_binds_both_launch_modes_and_one_from_claude_ai_only_the_own_login(tab, reports, expected):
    """Claude Code takes the settings claude.ai serves only on the user's own login, and a policy on the computer in
    every session."""
    store, own = tab
    launches = {"own_login": own, "mindshub": launch(
        store, own.scope.project_id, session_id="hosted-tab", launch_mode="mindshub",
    )}
    for second, (mode, switches) in enumerate(reports, start=1):
        report(capability=launches[mode], second=second, sequence=second, switches=switches)
    with read_transaction(db_uri=store.db_uri) as db:
        found = [switches_of(db, launch_mode=mode) for mode in ("own_login", "mindshub")]
    assert tuple(switches.hooks_locked for switches in found) == expected
    assert tuple(switches.sideload_locked for switches in found) == expected
    # The check before a launch doesn't know the mode, so a lock on either one counts.
    assert read_sideload(db_uri=store.db_uri, user_id="owner", project_id=None).sideload_locked is any(expected)


def test_an_own_login_report_from_before_reports_had_an_order_keeps_its_lock_beside_a_mindshub_one(tab):
    store, own = tab
    report(capability=own, second=1, sequence=1, switches=from_sources())
    with write_transaction(db_uri=store.db_uri) as db:
        db.exec(select(ClaudeManagedSettings)).one().receipt_order = None
    hosted = launch(store, own.scope.project_id, session_id="hosted-tab", launch_mode="mindshub")
    report(capability=hosted, second=2, sequence=1, switches={})
    with read_transaction(db_uri=store.db_uri) as db:
        assert [switches_of(db, launch_mode=mode).hooks_locked for mode in ("own_login", "mindshub")] == [True, False]


def test_a_first_report_asks_no_window_to_reload(tab, monkeypatch):
    """Each launch reports its settings, and only a launch whose hooks Cowork already watches for has a view to correct."""
    _, capability = tab
    reloads = []
    monkeypatch.setattr(StreamNotifier, "publish_state_change", lambda self: reloads.append("reload"))
    report(capability=capability, second=1, sequence=1, switches={})
    report(capability=capability, second=2, sequence=2, switches=from_sources("file"))
    assert reloads == []


def test_every_switch_comes_from_the_last_whole_snapshot(tab):
    store, first = tab
    other = launch(store, first.scope.project_id, session_id="other-tab")

    def switches() -> LaunchSwitches:
        with read_transaction(db_uri=store.db_uri) as db:
            reads = []
            event.listen(db.connection(), "before_cursor_execute", lambda *call: reads.append(call[2]))
            found = switches_of(db)
        # One read for each launch mode's last whole report.
        assert len(reads) == 2
        return found

    assert switches() == LaunchSwitches(False, None, False)
    report(capability=first, second=1, sequence=1, switches={"disableSideloadFlags": True, "allowManagedHooksOnly": "true"})
    # A truncated snapshot says nothing of either lock.
    report(capability=other, second=2, sequence=1, switches={}, truncated=True)
    assert switches() == LaunchSwitches(True, None, True)
    report(capability=other, second=3, sequence=2, switches={"disableSideloadFlags": True})
    assert switches() == LaunchSwitches(True, None, False)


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
