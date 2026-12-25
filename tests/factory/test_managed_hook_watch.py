"""Managed settings, live hook receipts, and the agent-list fallback in the same desktop sidecar."""

import json
import sys
from datetime import datetime
from unittest.mock import Mock

import pytest
from alembic import command

from cowork.factory import otlp_store
from cowork.factory.claude_agent_view import record_sidecar_restart
from cowork.factory.connection_rules import migration_engine
from cowork.factory.contract import AGENT_VIEW_PATH, HostedTabExit, HostedTabSpawned
from cowork.factory.event_stream import append_event
from cowork.factory.events import AdapterDegraded, AdapterDegradedData
from cowork.factory.hosted_tabs import record_exit, record_spawned
from cowork.factory.lineage import factory_alembic_config
from cowork.factory.notifier import notifier_for
from cowork.factory.session_end import end_session
from cowork.factory.session_launches import last_launch_state
from tests.factory.test_claude_agent_view import BEARER, CONVERSATION, PID, SESSION, asks, at, body, launch, projection, stored
from tests.factory.test_claude_agent_view_both_ways import Tab
from tests.factory.test_otlp_receiver import (
    _batch, _export, _hook, _log, _register, _request, _settle, sidecar as desktop_sidecar,
)
from tests.factory.test_session_records import _launch

pytestmark = pytest.mark.skipif(sys.platform not in {"darwin", "linux"}, reason="Unix desktop hook socket")


@pytest.fixture
def sidecar(desktop_sidecar, factory_home):
    # The simulated turns and polls follow a desktop that was already running.
    record_sidecar_restart(db_uri=factory_home.db_uri, now=at(-60))
    return desktop_sidecar


@pytest.fixture
async def registered_tab(sidecar, factory_home):
    async with sidecar() as server:
        tab = Tab(home=factory_home, client=server.api)
        await _register(server=server, session=SESSION)
        yield tab, server


def _settings_log(*, switches, seconds, truncated=False):
    return _log(name="managed_settings_resolved", at=at(seconds), **{
        "managed_settings.settings": json.dumps(switches), "managed_settings.settings_truncated": truncated,
    })


def _report(*, switches, seconds=1, truncated=False):
    return _batch(_settings_log(switches=switches, seconds=seconds, truncated=truncated))


def _reasons(home):
    return [data["reason"] for kind, _, data in stored(home) if kind == "adapter.degraded"]


def _turns(home):
    return home.rows(sql="SELECT turn_index, complete FROM factory_turn_records WHERE session_id=? ORDER BY turn_index",
                     parameters=(SESSION,))


@pytest.mark.parametrize(("switches", "reason"), [
    ({"disableAllHooks": True}, "all_hooks_off"),
    ({"allowManagedHooksOnly": True}, "managed_hooks_only"),
    ({"disableAllHooks": True, "allowManagedHooksOnly": True}, "all_hooks_off"),
    # The launch answer's hooks lock counts these too (otlp_observations.hook_lock_cause).
    ({"allowManagedHooksOnly": "true"}, "managed_hooks_only"),
    ({"strictPluginOnlyCustomization": ["hooks"]}, "managed_hooks_only"),
])
async def test_hookless_agent_follows_the_list_and_its_telemetry_still_prices_the_turn(sidecar, factory_home, switches, reason):
    async with sidecar() as server:
        tab = Tab(home=factory_home, client=server.api)
        await _register(server=server, session=SESSION)
        report = _report(switches=switches)
        await _export(server=server, session=SESSION, batch=report)
        await tab.poll(5, "busy")
        assert _reasons(factory_home) == []
        await tab.poll(15, "busy")
        row = projection(factory_home)
        assert (row.state, row.watch_level, row.watch_cause) == ("working", "agent_list", reason)
        assert (row.watch_codes, row.watch_action_code) == (["asks_in_terminal", "chat_unavailable"], "open_terminal")
        await _export(server=server, session=SESSION, batch=report)
        await tab.poll(20, "waiting", "permission prompt")
        ask, = asks(factory_home)
        assert (ask.session_id, ask.work_item_id, ask.answerable_in) == (SESSION, "item", ["tab"])
        await _export(server=server, session=SESSION,
                      batch=_batch(_request(identifier="measured", at=at(18))))
        await tab.poll(25, "idle")
        await tab.poll(30, "busy")
        await tab.poll(35, "idle")
        _settle(home=factory_home)
    assert _reasons(factory_home) == [reason]
    assert _turns(factory_home) == [(1, False), (2, False)]
    assert factory_home.rows(sql="SELECT request_id, turn_index, price_source, usd_list FROM factory_request_records") == [
        ("measured", 1, "vendor_estimate", 21),
    ]
    assert factory_home.rows(sql="SELECT usd_priced FROM factory_run_rollups WHERE session_id=?",
                             parameters=(SESSION,)) == [(21,)]


async def test_late_settings_refine_the_confirmed_fallback_until_the_first_good_hook(sidecar, factory_home):
    async with sidecar() as server:
        tab = Tab(home=factory_home, client=server.api)
        await _register(server=server, session=SESSION)
        await tab.poll(5, "busy")
        await tab.poll(15, "busy")
        await tab.poll(20, "idle")
        assert _turns(factory_home) == [(1, True)]
        lock = _report(switches={"disableAllHooks": True}, seconds=1)
        await _export(server=server, session=SESSION, batch=lock)
        assert _reasons(factory_home) == ["no_hooks", "all_hooks_off"]
        assert _turns(factory_home) == [(1, False)]
        await _hook(server=server, session=SESSION, kind="UserPromptSubmit", prompt="Test recovery")
        row = projection(factory_home)
        assert (row.watch_level, row.watch_cause, row.managed_hook_gap_since) == ("full", None, None)
        await _hook(server=server, session=SESSION, kind="Stop")
        await _export(server=server, session=SESSION, batch=lock)
    assert _reasons(factory_home) == ["no_hooks", "all_hooks_off"]
    assert _turns(factory_home) == [(1, False), (2, True)]


async def test_a_later_lock_does_not_backdate_the_gap_into_an_explicitly_unlocked_turn(sidecar, factory_home):
    async with sidecar() as server:
        tab = Tab(home=factory_home, client=server.api)
        await _register(server=server, session=SESSION)
        await _export(server=server, session=SESSION, batch=_report(switches={"disableAllHooks": False}))
        await tab.poll(5, "busy")
        await tab.poll(15, "busy")
        await tab.poll(20, "idle")
        await _export(server=server, session=SESSION, batch=_report(switches={"disableAllHooks": True}, seconds=23))
        await tab.poll(25, "busy")
        await tab.poll(30, "idle")
        await _export(server=server, session=SESSION, batch=_report(switches={"disableAllHooks": True}, seconds=35, truncated=True))
        assert projection(factory_home).watch_cause == "no_hooks"
        await _export(server=server, session=SESSION, batch=_report(switches={"disableAllHooks": True}, seconds=23))
        assert projection(factory_home).watch_cause == "no_hooks"
        await tab.poll(40, "busy")
        await tab.poll(45, "idle")
        assert _reasons(factory_home) == ["no_hooks", "all_hooks_off", "no_hooks"]
    assert _turns(factory_home) == [(1, True), (2, False), (3, True)]


async def test_settings_in_a_healthy_agent_never_change_its_watch_or_a_different_launch(sidecar, factory_home):
    async with sidecar() as server:
        tab = Tab(home=factory_home, client=server.api)
        await _register(server=server, session=SESSION)
        await _hook(server=server, session=SESSION, kind="SessionStart", source="startup")
        await _export(server=server, session=SESSION, batch=_report(switches={"allowManagedHooksOnly": True}))
        await tab.poll(10, "busy")
        await tab.poll(15, "busy")
        assert projection(factory_home).watch_level == "full"
        assert _reasons(factory_home) == []
        # Reusing the tab id after relaunch still needs a report from the new launch.
        tab.seq = launch(factory_home, launched_at=at(50))
        await tab.poll(55, "busy")
        await tab.poll(65, "busy")
    assert _reasons(factory_home) == ["no_hooks"]


async def test_exit_closes_the_managed_gap_even_when_the_idle_exit_emits_no_event(sidecar, factory_home):
    async with sidecar() as server:
        tab = Tab(home=factory_home, client=server.api)
        await _register(server=server, session=SESSION)
        await _export(server=server, session=SESSION, batch=_report(switches={"allowManagedHooksOnly": True}))
        await tab.poll(5, "idle")
        await tab.poll(15, "idle")
        query = "SELECT ended_at FROM factory_claude_hook_windows WHERE session_id=?"
        gap_ends = factory_home.rows(sql="SELECT ended_at FROM factory_measurement_gaps WHERE session_id=?",
                                     parameters=(SESSION,))
        assert factory_home.rows(sql=query, parameters=(SESSION,)) == [(None,)]
        for second in (20, 25):
            await tab.poll(second, "idle")
        assert factory_home.rows(sql="SELECT ended_at FROM factory_measurement_gaps WHERE session_id=?",
                                 parameters=(SESSION,)) == gap_ends
        record_exit(db_uri=factory_home.db_uri, session_id=SESSION, expected_seq=tab.seq,
                    exited=HostedTabExit(quitting=True, pid=PID))
        assert projection(factory_home).managed_hook_gap_since is None
        assert factory_home.rows(sql=query, parameters=(SESSION,)) == factory_home.rows(
            sql="SELECT at FROM factory_hosted_exits WHERE session_id=?", parameters=(SESSION,),
        )


async def test_restart_and_another_tabs_report_do_not_establish_hook_loss(sidecar, factory_home):
    async with sidecar() as server:
        tab = Tab(home=factory_home, client=server.api)
        other_id = "another-claude-agent"
        other_seq = launch(factory_home, session_id=other_id)
        await _register(server=server, session=SESSION)
        record_sidecar_restart(db_uri=factory_home.db_uri, now=at(4))
        await tab.poll(10, "busy")
        await _export(server=server, session=SESSION, batch=_report(switches={"disableAllHooks": True}))
        assert _reasons(factory_home) == ["sidecar_restarted"]
        for seconds in (10, 15):
            res = await server.api.post(AGENT_VIEW_PATH, headers=BEARER, json=body(
                other_seq, session_id=other_id, seconds=seconds, row={"status": "busy", "waiting_for": None},
            ))
            assert res.status_code == 200, res.text
        assert projection(factory_home, session_id=other_id).watch_cause == "no_hooks"
        await tab.poll(15, "busy")
        assert _reasons(factory_home) == ["sidecar_restarted", "all_hooks_off"]


@pytest.mark.parametrize("known_cause", [True, False], ids=["managed-gap", "generic-fallback"])
async def test_a_receipt_without_an_event_refreshes_the_open_window(sidecar, factory_home, known_cause):
    async with sidecar() as server:
        tab = Tab(home=factory_home, client=server.api)
        await _register(server=server, session=SESSION)
        if known_cause:
            await _export(server=server, session=SESSION, batch=_report(switches={"disableAllHooks": True}))
        await tab.poll(5, "idle")
        await tab.poll(15, "idle")
        before = stored(factory_home)
        async with notifier_for(db_uri=factory_home.db_uri).subscribe() as wake:
            assert wake.take_state_change()  # the subscribe-time invalidation
            await _hook(server=server, session=SESSION, kind="SessionStart", source="compact")
            await wake.wait(timeout=1)
            assert wake.take_state_change()
        assert stored(factory_home) == before
        if not known_cause:
            await _export(server=server, session=SESSION, batch=_report(switches={"disableAllHooks": True}))
        assert projection(factory_home).watch_level == "full"


async def test_a_hook_delivered_out_of_order_keeps_its_new_turn_complete(sidecar, factory_home):
    async with sidecar() as server:
        tab = Tab(home=factory_home, client=server.api)
        await _register(server=server, session=SESSION)
        await tab.poll(5, "idle")
        await tab.poll(15, "idle")
        await _export(server=server, session=SESSION, batch=_report(switches={"disableAllHooks": True}))
        tab.prompt(18, "overlapping-delivery")
        tab.stop(24, "overlapping-delivery")
        assert _turns(factory_home) == [(1, True)]
        assert projection(factory_home).watch_level == "full"


@pytest.mark.parametrize("ending", ["quit", "exit", "end_agent"])
async def test_exit_before_the_last_export_journals_the_gap_and_preserves_the_closed_row(sidecar, factory_home, ending):
    async with sidecar() as server:
        tab = Tab(home=factory_home, client=server.api)
        await _register(server=server, session=SESSION)
        await tab.poll(5, "busy")
        await tab.poll(15, "busy")
        await tab.poll(20, "idle")
        if ending == "end_agent":
            end_session(db_uri=factory_home.db_uri, session_id=SESSION)
        else:
            record_exit(db_uri=factory_home.db_uri, session_id=SESSION, expected_seq=tab.seq,
                        exited=HostedTabExit(quitting=ending == "quit", pid=PID, exit_code=0))
            if ending == "quit":
                # A rejected hook for the exited process cannot restore its coverage.
                tab.stop(21, "delayed-stop")
        before = projection(factory_home)
        assert _turns(factory_home) == [(1, True)]
        report = _report(switches={"disableAllHooks": True})
        await _export(server=server, session=SESSION, batch=report)
        await _export(server=server, session=SESSION, batch=report)
        assert _turns(factory_home) == [(1, False)]
        assert projection(factory_home) == before
        assert _reasons(factory_home) == ["no_hooks", "all_hooks_off"]
        historical, = [data for kind, source, data in stored(factory_home) if kind == "adapter.degraded" and source == "otel"]
        assert historical["historical"] is True


async def test_a_managed_report_beside_a_healthy_escape_keeps_the_turn_complete(sidecar, factory_home):
    async with sidecar() as server:
        tab = Tab(home=factory_home, client=server.api)
        await _register(server=server, session=SESSION)
        await _export(server=server, session=SESSION, batch=_report(switches={"disableAllHooks": True}))
        tab.hook(2, "SessionStart", source="startup")
        tab.prompt(3, "esc")
        await tab.poll(6, "idle")
        await tab.poll(11, "idle")
        assert _turns(factory_home) == [(1, True)]
        assert projection(factory_home).watch_level == "full"
        assert _reasons(factory_home) == []


async def test_relaunch_ends_the_gap_at_the_new_launch_boundary(sidecar, factory_home):
    async with sidecar() as server:
        tab = Tab(home=factory_home, client=server.api)
        await _register(server=server, session=SESSION)
        await _export(server=server, session=SESSION, batch=_report(switches={"disableAllHooks": True}))
        await tab.poll(5, "busy")
        await tab.poll(15, "busy")
        await tab.poll(20, "idle")
        tab.seq = launch(factory_home, launched_at=at(30))
        tab.prompt(30, "new-launch")
        tab.stop(35, "new-launch")
        assert _turns(factory_home) == [(1, False), (2, True)]
        assert projection(factory_home).watch_level == "full"


async def test_a_users_exporter_leaves_the_agent_on_generic_fallback(sidecar, factory_home):
    other = "user-exporter-agent"
    _launch(store=factory_home, project="project", session_id=other, work_item_id=None,
            at=at(0), launch_mode="own_login", telemetry="user_exporter")
    seq = last_launch_state(db_uri=factory_home.db_uri, session_id=other)[0].seq
    record_spawned(db_uri=factory_home.db_uri, session_id=other, expected_seq=seq, spawned=HostedTabSpawned(
        harness_session_id=CONVERSATION, pid=PID, cwd="/test/project", worktree=None, extra_dirs=[],
        resume_effort=None, permission_pick=None, cowork_tools="flags",
    ))
    async with sidecar() as server:
        await _register(server=server, session=other)
        await _export(server=server, session=other, batch=_report(switches={"disableAllHooks": True}))
        for seconds in (5, 15):
            response = await server.api.post(AGENT_VIEW_PATH, headers=BEARER, json=body(
                seq, session_id=other, seconds=seconds, row={"status": "busy", "waiting_for": None},
            ))
            assert response.status_code == 200, response.text
    row = projection(factory_home, session_id=other)
    assert (row.watch_level, row.watch_cause) == ("agent_list", "no_hooks")


async def test_policy_enabled_after_a_healthy_start_falls_back_on_new_activity(registered_tab, factory_home):
    tab, server = registered_tab
    tab.hook(1, "SessionStart", source="startup")
    await _export(server=server, session=SESSION, batch=_report(switches={"disableAllHooks": True}, seconds=5))
    assert projection(factory_home).watch_level == "full"
    await tab.poll(10, "busy")
    await tab.poll(15, "busy")
    row = projection(factory_home)
    assert (row.state, row.watch_level, row.watch_cause) == ("working", "agent_list", "all_hooks_off")
    await tab.poll(20, "idle")
    tab.prompt(30, "healthy-again")
    tab.stop(35, "healthy-again")
    assert _turns(factory_home) == [(1, False), (2, True)]
    assert projection(factory_home).watch_level == "full"


async def test_policy_during_a_hooked_turn_keeps_full_watch_while_the_list_agrees(registered_tab, factory_home):
    tab, server = registered_tab
    tab.hook(1, "SessionStart", source="startup")
    tab.prompt(2, "already-working")
    await _export(server=server, session=SESSION, batch=_report(switches={"disableAllHooks": True}, seconds=5))
    await tab.poll(10, "busy")
    await tab.poll(15, "busy")
    assert projection(factory_home).watch_level == "full"
    tab.stop(24, "already-working")
    assert _reasons(factory_home) == []
    assert _turns(factory_home) == [(1, True)]


async def test_delayed_lock_only_marks_turns_before_recovery(registered_tab, factory_home):
    tab, server = registered_tab
    await tab.poll(5, "busy")
    await tab.poll(15, "busy")
    await tab.poll(20, "idle")
    tab.prompt(30, "healthy")
    tab.stop(35, "healthy")
    await _export(server=server, session=SESSION, batch=_report(switches={"allowManagedHooksOnly": True}))
    row = projection(factory_home)
    assert (row.watch_level, row.watch_cause) == ("full", None)
    assert _turns(factory_home) == [(1, False), (2, True)]


@pytest.mark.parametrize("delivery", ["after-exit", "batched"])
async def test_unlock_between_two_poll_only_turns_preserves_the_later_turn(registered_tab, factory_home, delivery):
    tab, server = registered_tab
    lock = _settings_log(switches={"disableAllHooks": True}, seconds=1)
    unlock = _settings_log(switches={"disableAllHooks": False}, seconds=25)
    if delivery == "after-exit":
        await _export(server=server, session=SESSION, batch=_batch(lock))
    await tab.poll(5, "busy")
    await tab.poll(15, "busy")
    await tab.poll(20, "idle")
    await tab.poll(30, "busy")
    await tab.poll(35, "idle")
    if delivery == "after-exit":
        record_exit(db_uri=factory_home.db_uri, session_id=SESSION, expected_seq=tab.seq,
                    exited=HostedTabExit(quitting=True, pid=PID))
        closed = projection(factory_home)
        await _export(server=server, session=SESSION, batch=_batch(unlock))
        assert projection(factory_home) == closed
    else:
        # The export order need not match the settings' timestamps. A retry adds no new transition.
        batch = _batch(unlock, lock)
        await _export(server=server, session=SESSION, batch=batch)
        assert projection(factory_home).watch_cause == "no_hooks"
        events = stored(factory_home)
        await _export(server=server, session=SESSION, batch=batch)
        assert stored(factory_home) == events
    assert _turns(factory_home) == [(1, False), (2, True)]


async def test_delayed_polls_only_mark_turns_after_the_lock_took_effect(registered_tab, factory_home):
    tab, server = registered_tab
    await _export(server=server, session=SESSION, batch=_report(switches={"disableAllHooks": False}))
    await tab.poll(5, "busy")
    await _export(server=server, session=SESSION, batch=_report(switches={"disableAllHooks": True}, seconds=25))
    await tab.poll(15, "busy")
    await tab.poll(20, "idle")
    await tab.poll(30, "busy")
    await tab.poll(35, "idle")
    assert _turns(factory_home) == [(1, True), (2, False)]
    assert projection(factory_home).watch_cause == "all_hooks_off"


@pytest.mark.parametrize("receive_settings", [False, True], ids=["quiet-control", "late-settings"])
async def test_settings_delivery_preserves_idle_time(registered_tab, factory_home, monkeypatch, receive_settings):
    tab, server = registered_tab
    await tab.poll(5, "busy")
    await tab.poll(15, "busy")
    if receive_settings:
        clock = Mock(wraps=datetime)
        clock.now.return_value = at(615)
        monkeypatch.setattr(otlp_store, "datetime", clock)
        await _export(server=server, session=SESSION, batch=_report(switches={"disableAllHooks": True}))
    await tab.poll(1215, "idle")
    assert _turns(factory_home) == [(1, not receive_settings)]
    for table in ("factory_turn_records", "factory_run_rollups"):
        assert factory_home.rows(sql=f"SELECT working_seconds, idle_gap_seconds FROM {table} WHERE session_id=?",
                                 parameters=(SESSION,)) == [(0, 1200)]


@pytest.mark.sqlite_only  # It runs the SQLite lineage.
async def test_upgrade_corrects_a_legacy_managed_gap_and_keeps_an_independent_outage(registered_tab, factory_home):
    tab, server = registered_tab
    await _export(server=server, session=SESSION, batch=_report(switches={"disableAllHooks": True}))
    await tab.poll(5, "busy")
    for begin, end in ((15, 20), (30, 35), (40, 45)):
        await tab.poll(begin, "busy")
        await tab.poll(end, "idle")
    append_event(db_uri=factory_home.db_uri, event=AdapterDegraded(
        user_id="owner", project_id="project", session_id=SESSION, work_item_id="item", harness="claude_code",
        source="sidecar", at=at(44), data=AdapterDegradedData(reason="sidecar_restarted", gap=(at(42), at(44))),
    ))
    record_exit(db_uri=factory_home.db_uri, session_id=SESSION, expected_seq=tab.seq,
                exited=HostedTabExit(quitting=True, pid=PID))
    engine = migration_engine(db_uri=factory_home.db_uri)
    try:
        with engine.begin() as db:
            config = factory_alembic_config()
            config.attributes["connection"] = db
            # The previous schema stores the whole managed interval as a single measurement gap.
            command.downgrade(config, "1fe29c6f08ab")
            turns = "SELECT complete FROM factory_turn_records WHERE session_id=? ORDER BY turn_index"
            assert db.exec_driver_sql(turns, (SESSION,)).all() == [(0,), (0,), (0,)]
            command.upgrade(config, "heads")
    finally:
        engine.dispose()
    assert _turns(factory_home) == [(1, False), (2, False), (3, False)]
    await _export(server=server, session=SESSION, batch=_report(switches={"disableAllHooks": False}, seconds=25))
    assert _turns(factory_home) == [(1, False), (2, True), (3, False)]
