"""The lifespan's background work: the self-hosted router probe runs after
bootstrap without delaying readiness, the loop watchdog runs while the
server serves, the shared root is resolved before the server serves, and a
start with a factory store reads the checkout once and follows Anton agents
until the turns drain."""

import asyncio
import functools
import os
import signal
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from pydantic import SecretStr

from cowork import server
from cowork.services import router_probe
from cowork.streaming import registry

from _turn_hooks import isolated_hooks
from tests.support.waits import HANG_SECONDS


async def test_factory_desktop_read_is_ready_while_turns_wait_for_shared_imports(boot, monkeypatch, factory_store):
    from cowork import app_secret, scheduler
    from cowork.api.v1.endpoints import responses

    _, order, _ = boot(kind=None)
    handoff = app_secret.LaunchHandoff(app_secret="a" * 64, auth_token="b" * 64, window_proof="c" * 64)
    monkeypatch.setattr(app_secret, "_handoff", handoff)
    monkeypatch.setenv("COWORK_FACTORY_OWNER_USER_ID", "owner")
    app = server.create_app()
    monkeypatch.setattr(server, "run_dev_setup", lambda: factory_store)
    scheduled_task = []
    monkeypatch.setattr(server, "start_scheduler", lambda *, agent_warmup: scheduled_task.append(agent_warmup))
    started, release = threading.Event(), threading.Event()
    requests = []

    def warm():
        assert "credentials" in order
        started.set()
        assert release.wait(12)

    def turn_handler(**kwargs):
        requests.append("constructed")
        return SimpleNamespace(handle=AsyncMock(return_value={"answer": "ready"}))

    monkeypatch.setattr(server, "_warm_agent_runtime", warm)
    monkeypatch.setattr("cowork.handlers.responses.ResponsesHandler", turn_handler)
    reached = asyncio.Event()
    monkeypatch.setattr(responses, "_refuse_while_answering", AsyncMock(side_effect=lambda **kw: reached.set()))
    channel = app.state.channel_runtime
    monkeypatch.setattr(channel, "_handle_locked", AsyncMock())
    monkeypatch.setattr(scheduler, "execute_schedule", AsyncMock())
    monkeypatch.setattr(scheduler._admission, "release", lambda: None)
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 44000))
    headers = {"Authorization": f"Bearer {handoff.auth_token}", app_secret.WINDOW_PROOF_HEADER: handoff.window_proof}
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8769", headers=headers) as client:
        async with server.lifespan(app):
            try:
                assert await asyncio.to_thread(started.wait, 2)
                assert scheduled_task == [app.state.agent_warmup]
                def post():
                    return asyncio.create_task(client.post("/api/v1/responses/", json={"input": "hello"}))

                cancelled = post()
                await asyncio.wait_for(reached.wait(), 1)
                cancelled.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await cancelled
                reached.clear()
                waiting = post()
                scheduled = asyncio.create_task(scheduler.run_admitted(None, agent_warmup=scheduled_task[0]))
                event = SimpleNamespace(address=SimpleNamespace(platform_id="fixture", thread_id="test"))
                inbound = asyncio.create_task(channel.handle("fixture", event))
                await asyncio.wait_for(reached.wait(), 1)
                version = await client.get("/api/v1/factory/version")
                assert version.status_code == 200 and version.json()["rule_cards"]
                assert not waiting.done() and not requests
                scheduler.execute_schedule.assert_not_awaited()
                channel._handle_locked.assert_not_awaited()
            finally:
                release.set()
            assert (await waiting).json() == {"answer": "ready"}
            await asyncio.gather(scheduled, inbound)
            assert requests == ["constructed"]
            scheduler.execute_schedule.assert_awaited_once()
            channel._handle_locked.assert_awaited_once()
    assert app.state.agent_warmup is None


@pytest.mark.parametrize("tenancy, enabled", [("local", True), ("local", False), ("org", True)])
async def test_factory_hook_listener_and_configured_price_refresh_lifespan(boot, monkeypatch, tenancy, enabled):
    app, _, _ = boot(tenancy=tenancy)
    key = SecretStr("fixture") if enabled else None
    settings = server.get_app_settings().model_copy(update={"factory_statsig_client_key": key})
    monkeypatch.setattr(server, "get_app_settings", lambda: settings)
    listener = AsyncMock()
    receiver = AsyncMock()

    async def start(api, *, factory_store):
        if tenancy != "local":
            return None
        api.state.hook_receiver = receiver
        return listener

    start_listener = AsyncMock(side_effect=start)
    monkeypatch.setattr(server, "start_hook_listener", start_listener)
    started = asyncio.Event()
    stopped = asyncio.Event()

    async def refresh(*, db_uri, key):
        assert db_uri == settings.database.uri
        assert key == settings.factory_statsig_client_key
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    monkeypatch.setattr("cowork.factory.price_refresh.refresh_prices_daily", refresh)
    async with server.lifespan(app):
        start_listener.assert_awaited_once_with(app, factory_store=None)
        listener.stop.assert_not_awaited()
        if tenancy == "local" and enabled:
            await asyncio.wait_for(started.wait(), 1)
            assert not stopped.is_set()
    if tenancy == "local":
        listener.stop.assert_awaited_once_with()
        # The shutdown writes the receiver's queued hook times before the store closes.
        receiver.stop_timings.assert_awaited_once_with()
    assert stopped.is_set() == (tenancy == "local" and enabled)


async def test_a_start_with_a_factory_store_reads_the_checkout_once(boot, monkeypatch, tmp_path, factory_store):
    """The start reads the checkout before a pull can move it away from the
    code this process loaded."""
    from cowork.factory import ask_broker, checkout, lineage

    app, _order, _probe = boot()
    monkeypatch.setattr(server, "run_dev_setup", lambda: factory_store)
    monkeypatch.setattr(ask_broker, "get_ask_broker", lambda *, db_uri: SimpleNamespace(recover=lambda: None))
    monkeypatch.setattr(checkout, "checkout_head", functools.partial(lineage.checkout_head, folder=tmp_path))
    checkout.read_checkout_revision.cache_clear()
    try:
        async with server.lifespan(app):
            assert checkout.read_checkout_revision.cache_info().currsize == 1
    finally:
        checkout.read_checkout_revision.cache_clear()


async def test_a_start_with_a_factory_store_follows_anton_agents_until_the_turns_drain(
    boot, monkeypatch, factory_store,
):
    """The start registers the Anton adapter before any turn runs. The
    shutdown closes it only after the turn drain, whose endings queue each
    Anton agent's turn end for the adapter to write."""
    from cowork.factory import anton_events, ask_broker
    from cowork.streaming import turn_observers

    app, _order, _probe = boot()
    monkeypatch.setattr(server, "run_dev_setup", lambda: factory_store)
    monkeypatch.setattr(ask_broker, "get_ask_broker", lambda *, db_uri: SimpleNamespace(recover=lambda: None))
    monkeypatch.setattr(anton_events, "_registered", None)
    order: list[str] = []
    drain = registry.shutdown

    async def shutdown(**kwargs):
        order.append("turns drained")
        return await drain(**kwargs)

    close = anton_events.AntonEvents.close

    def closing(self, *, timeout):
        order.append("adapter closed")
        close(self, timeout=timeout)

    monkeypatch.setattr(registry, "shutdown", shutdown)
    monkeypatch.setattr(anton_events.AntonEvents, "close", closing)
    with isolated_hooks():
        async with server.lifespan(app):
            adapter = anton_events._registered
            assert adapter is not None and adapter.db_uri == factory_store
            assert adapter.observe in turn_observers._factories
        assert order == ["turns drained", "adapter closed"]
        assert adapter.observe not in turn_observers._factories
        assert anton_events._registered is None


@pytest.mark.parametrize("signed_in", [True, False])
async def test_factory_pr_worker_runs_on_start_and_drains_on_shutdown(boot, monkeypatch, signed_in, factory_store):
    from cowork.factory import ask_broker, environment, pr_worker

    app, _, _ = boot()
    uri = factory_store
    monkeypatch.setattr(server, "run_dev_setup", lambda: uri)
    monkeypatch.setattr(ask_broker, "get_ask_broker", lambda *, db_uri: SimpleNamespace(recover=lambda: None))
    monkeypatch.setattr(environment, "factory_owner_user_id", lambda: "owner" if signed_in else None)
    entered = asyncio.Event()
    drained = threading.Event()
    loop = asyncio.get_running_loop()

    def poll(*, db_uri, stop):
        assert db_uri == uri
        loop.call_soon_threadsafe(entered.set)
        if stop.wait(timeout=5):
            drained.set()

    monkeypatch.setattr(pr_worker, "poll_prs_once", poll)
    async with server.lifespan(app):
        if signed_in:
            await asyncio.wait_for(entered.wait(), 3)
    assert entered.is_set() is signed_in
    assert drained.is_set() is signed_in


@pytest.fixture
def factory_store(tmp_path):
    """A migrated Factory store, as run_dev_setup prepares one: the start reads
    Factory tables, which the suite's shared database doesn't hold."""
    from sqlmodel import SQLModel

    from cowork.db import session as db_session
    from cowork.factory import lineage, write_path

    uri = f"sqlite:///{tmp_path / 'factory.db'}"
    cached = set(db_session._engines)
    SQLModel.metadata.create_all(db_session.get_engine(uri))
    lineage.run_factory_migrations(db_uri=uri)
    yield uri
    write_path.dispose_engines()
    for engine_uri in set(db_session._engines) - cached:
        db_session._engines.pop(engine_uri).dispose()


@pytest.fixture
def boot(monkeypatch):
    # Keep the real lifespan and its isolated DB recovery/shutdown; skip the
    # migrations and unrelated background work, which have their own tests.
    app = server.create_app()
    order = []
    monkeypatch.setattr(server, "run_dev_setup", lambda: order.append("bootstrap"))
    monkeypatch.setattr(
        server, "consume_pending_credential_clear", lambda *args: order.append("credentials")
    )
    monkeypatch.setattr(server, "_warm_agent_runtime", lambda: None)
    monkeypatch.setattr(server, "_warm_model_map_on_boot", AsyncMock(return_value=False))
    monkeypatch.setattr(server, "start_scheduler", lambda: None)
    monkeypatch.setattr(server, "_start_channels", AsyncMock())
    monkeypatch.setattr(server, "_run_artifact_owner_backfill", AsyncMock())
    monkeypatch.setattr("cowork.channels.ingress.start_reconciler", lambda *args: None)
    # The sweep walks every project left in the shared test DB by earlier tests;
    # on a slow runner that alone outran the probe test's 2 s budget.
    monkeypatch.setattr(
        "cowork.services.scratchpad_sessions.sweep_orphan_sessions", lambda session: 0
    )

    monkeypatch.setattr(router_probe, "run_router_startup_probe", AsyncMock())

    settings = server.get_app_settings()

    def configure(*, kind="self-hosted", tenancy="local", backend="inprocess", channel=""):
        monkeypatch.setattr(
            server,
            "get_app_settings",
            lambda: settings.model_copy(
                update={
                    "deployment_kind": kind,
                    "tenancy_mode": tenancy,
                    "install_channel_override": channel,
                }
            ),
        )
        monkeypatch.setenv("COWORK_TURN_BACKEND", backend)
        return app, order, router_probe

    original = signal.getsignal(signal.SIGTERM)
    yield configure
    # A remote-mode lifespan closes the process-wide registry at shutdown and
    # may install its SIGTERM handler; later tests need neither.
    signal.signal(signal.SIGTERM, original)
    registry.reset()


async def test_probe_starts_after_bootstrap_without_blocking_and_is_drained_at_shutdown(
    boot, monkeypatch
):
    app, order, probe_module = boot()
    started = asyncio.Event()
    stopped = asyncio.Event()

    async def waiting_probe():
        order.append("probe")
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            # A cancellation alone is insufficient: shutdown must await cleanup.
            await asyncio.sleep(0)
            stopped.set()

    async def stop_ingress():
        assert stopped.is_set()

    monkeypatch.setattr(app.state.channel_ingress, "stop_all", stop_ingress)
    probe_module.run_router_startup_probe.side_effect = waiting_probe
    # The limit only catches a hang: startup also starts and awaits Factory's
    # hook listener, which takes more than 2 s on a loaded runner.
    async with asyncio.timeout(HANG_SECONDS):
        async with server.lifespan(app):
            task = app.state.router_startup_probe
            await started.wait()
            assert order == ["bootstrap", "credentials", "probe"]
            assert not task.done()
            assert not stopped.is_set()
        assert task.cancelled()
        assert stopped.is_set()
    probe_module.run_router_startup_probe.assert_awaited_once_with()


@pytest.mark.parametrize(
    "kind,tenancy,backend,channel",
    [
        (None, "local", "inprocess", ""),
        (None, "local", "inprocess", "desktop"),
        (None, "local", "inprocess", "hosted"),
        ("self-hosted", "org", "inprocess", ""),
        ("self-hosted", "local", "remote", ""),
    ],
    ids=["default", "desktop", "hosted-local", "org", "remote"],
)
async def test_probe_is_absent_outside_local_self_hosted(boot, kind, tenancy, backend, channel):
    app, _, probe_module = boot(kind=kind, tenancy=tenancy, backend=backend, channel=channel)
    async with server.lifespan(app):
        await asyncio.sleep(0)
        assert getattr(app.state, "router_startup_probe", None) is None
    probe_module.run_router_startup_probe.assert_not_called()


async def test_the_lifespan_runs_the_watchdog_thread_and_stops_it(boot):
    """The watchdog is the lifespan's: started once startup is done, and
    stopped when the server shuts down."""
    from cowork.common import loop_watchdog

    app, _order, _probe = boot()

    def watchdogs() -> set[threading.Thread]:
        return {thread for thread in threading.enumerate() if thread.name == "cowork-loop-watchdog"}

    # An earlier test's watchdog may still be ending.
    earlier = watchdogs()
    async with server.lifespan(app):
        [running] = watchdogs() - earlier
        assert running.daemon and running.is_alive()
    await asyncio.to_thread(running.join, loop_watchdog.STALL_AFTER_S * 2)
    assert not running.is_alive()


async def test_the_lifespan_resolves_the_shared_root_on_a_file_store_thread_before_serving(
    boot, monkeypatch
):
    """Startup resolves the shared root on the file store's threads before
    the server serves, so a database unit's partition check
    (projects.resolved_shared_root) reads the kept answer instead of
    resolving the root on the file store while it holds a pooled connection.
    The session fixture already fills the cache, so this test empties it."""
    from cowork.common.settings.app_settings import get_app_settings
    from cowork.db.units import on_efs_thread
    from cowork.services import projects

    app, _order, _probe = boot()
    monkeypatch.setattr(projects, "_RESOLVED_SHARED_ROOTS", {})
    real_resolve = projects.resolve_shared_root
    on_file_store_thread = []

    def recording_resolve():
        on_file_store_thread.append(on_efs_thread())
        return real_resolve()

    monkeypatch.setattr(projects, "resolve_shared_root", recording_resolve)
    async with server.lifespan(app):
        assert on_file_store_thread == [True]
        configured = get_app_settings().storage.shared_root
        resolved = Path(os.path.realpath(configured))
        assert projects._RESOLVED_SHARED_ROOTS == {configured: resolved}


@pytest.mark.parametrize("backend", ["file", "redis"])
async def test_the_lifespan_runs_the_doc_relay_only_on_the_redis_backend(boot, monkeypatch, backend):
    """Replicas that share Redis relay doc events to each other; every other
    server keeps the doc hub in-process."""
    import fakeredis.aioredis as fakeaioredis

    from types import SimpleNamespace

    from cowork.docs import relay as relay_mod
    from cowork.docs.hub import hub

    app, _order, _probe = boot()
    monkeypatch.setattr(relay_mod, "get_backend", lambda: backend)
    monkeypatch.setattr(relay_mod, "get_redis", lambda: fakeaioredis.FakeRedis(decode_responses=True))
    monkeypatch.setattr(relay_mod, "get_app_settings", lambda: SimpleNamespace(remote_docs_available=lambda: True))
    async with server.lifespan(app):
        relay = app.state.doc_relay
        if backend == "redis":
            assert relay is not None and hub._relay == relay.offer
            tasks = list(relay._tasks)
            assert tasks and not any(task.done() for task in tasks)
        else:
            assert relay is None and hub._relay is None
    assert hub._relay is None
    if backend == "redis":
        assert all(task.done() for task in tasks)
