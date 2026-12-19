"""_turn_stream: the one place a channel turn picks in-process vs remote
execution. Real Session, not a fake: org_mode ScopedSession needs session.info and a listener only a real Session gives."""
from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest

import cowork.channels.runtime as runtime_mod
import cowork.handlers.responses as responses_mod
from cowork.channels.runtime import AntonChannelRuntime
from cowork.common.settings.user_settings import UserSettings
from cowork.db.scoped import ScopedSession, TenantScope
from cowork.db.session import get_open_session
from _fakes import inline_run_db


class _FakeHarnessLocal:
    def stream_response(self, **kwargs):
        async def gen():
            yield "local-sentinel"
        return gen()


def test_turn_stream_uses_the_harness_when_backend_is_not_remote(monkeypatch):
    monkeypatch.delenv("COWORK_TURN_BACKEND", raising=False)
    runtime = AntonChannelRuntime(runtime_mod.LiveAdapterRegistry())
    harness = _FakeHarnessLocal()

    called_remote = []
    monkeypatch.setattr(
        "cowork.turnqueue.remote_turn.remote_turn_events",
        lambda **kwargs: called_remote.append(kwargs) or _empty_async_gen(),
    )

    async def scenario():
        session = get_open_session()
        try:
            scoped = ScopedSession(session, TenantScope(org_mode=False))
            conversation = type("C", (), {"id": uuid4()})()
            stream = await runtime._turn_stream(
                harness, "anton", scoped, conversation, [{"type": "text", "text": "hi"}],
                "hi", None, [], UserSettings(_env_file=None),
            )
            chunk = await stream.__anext__()
            assert chunk == "local-sentinel"
        finally:
            session.close()

    asyncio.run(scenario())
    assert called_remote == []


async def _empty_async_gen():
    return
    yield  # pragma: no cover — unreachable, makes this an async generator


def test_turn_stream_uses_the_remote_worker_when_backend_is_remote(monkeypatch):
    monkeypatch.setenv("COWORK_TURN_BACKEND", "remote")
    runtime = AntonChannelRuntime(runtime_mod.LiveAdapterRegistry())
    harness = _FakeHarnessLocal()

    # _turn_stream stages through stage_remote_workspace, which calls
    # ResponsesHandler._stage_remote_workspace_files: stub the class
    # attribute, not a name in runtime_mod.
    staged = []
    from cowork.handlers.responses import ResponsesHandler
    monkeypatch.setattr(
        ResponsesHandler, "_stage_remote_workspace_files",
        staticmethod(lambda session, conv_id: staged.append(conv_id)),
    )

    captured = {}

    async def fake_remote_turn_events(**kwargs):
        captured.update(kwargs)
        return
        yield  # pragma: no cover

    monkeypatch.setattr("cowork.turnqueue.remote_turn.remote_turn_events", fake_remote_turn_events)

    # Declared outside scenario() so the post-await assertions below can see
    # them too — a nested function's locals don't leak to its enclosing scope.
    conv_id = uuid4()
    turn_rows = []

    # Staging is a unit on the file store's threads, run by
    # cowork.handlers.responses; it runs inline here, on a session nothing
    # reads.
    monkeypatch.setattr(responses_mod, "run_efs_unit", inline_run_db(None))
    scope = TenantScope(org_mode=True, org_id="org-a")

    async def scenario():
        conversation = type("C", (), {"id": conv_id})()
        stream = await runtime._turn_stream(
            harness, "anton", scope, conversation, [{"type": "text", "text": "hi"}],
            "hi", None, turn_rows, UserSettings(_env_file=None, memory_enabled=True, memory_mode="off"),
        )
        with pytest.raises(StopAsyncIteration):
            await stream.__anext__()

    asyncio.run(scenario())

    assert staged == [conv_id]
    assert captured["scope"] == scope
    assert captured["conv_id"] == conv_id
    assert captured["org_id"] == "org-a"
    assert captured["input_text"] == "hi"
    assert captured["turn_rows"] is turn_rows
    # memory_mode "off" alone (settings above), read through to the job flag.
    assert captured["memory_off"] is True


def _remote_turn_whose_staging_unit(monkeypatch, *, unit_session) -> list:
    """A remote channel turn whose staging unit opens its session through
    ``unit_session``, with the staging itself a no-op. Returns the ids of the
    conversations whose remote turn started."""
    from cowork.db import units
    from cowork.handlers.responses import ResponsesHandler

    monkeypatch.setenv("COWORK_TURN_BACKEND", "remote")
    monkeypatch.setattr(
        ResponsesHandler, "_stage_remote_workspace_files", staticmethod(lambda session, conv_id: None),
    )
    monkeypatch.setattr(units, "unit_session", unit_session)
    started: list = []

    async def fake_remote_turn_events(**kwargs):
        started.append(kwargs["conv_id"])
        return
        yield  # pragma: no cover

    monkeypatch.setattr("cowork.turnqueue.remote_turn.remote_turn_events", fake_remote_turn_events)
    return started


async def _stream_one_turn(conv_id) -> None:
    runtime = AntonChannelRuntime(runtime_mod.LiveAdapterRegistry())
    stream = await runtime._turn_stream(
        _FakeHarnessLocal(), "anton", TenantScope(org_mode=True, org_id="org-a"),
        type("C", (), {"id": conv_id})(), [{"type": "text", "text": "hi"}], "hi", None, [],
        UserSettings(_env_file=None),
    )
    with pytest.raises(StopAsyncIteration):
        await stream.__anext__()


def test_a_channel_turn_whose_staging_unit_fails_to_commit_still_runs(monkeypatch, caplog):
    """Staging degrades on its own (_stage_remote_workspace_files), so a
    staging unit that fails to commit runs the turn without the staged
    files, as a browser turn does, and logs the failure."""
    import contextlib
    import logging
    from types import SimpleNamespace

    @contextlib.contextmanager
    def unit_whose_commit_fails(*, scope):
        yield SimpleNamespace(scope=scope)
        raise RuntimeError("the unit's commit failed")

    started = _remote_turn_whose_staging_unit(monkeypatch, unit_session=unit_whose_commit_fails)
    conv_id = uuid4()

    with caplog.at_level(logging.ERROR, logger=responses_mod.logger.name):
        asyncio.run(_stream_one_turn(conv_id))

    assert started == [conv_id]
    [record] = [r for r in caplog.records if r.name == responses_mod.logger.name]
    assert (record.levelname, record.getMessage()) == ("ERROR", "[responses] failed to stage workspace files")
    assert record.conversation_id == str(conv_id)


def _delete_binding_and_its_rows(channel_type: str, external_group_id: str) -> None:
    """The test database is shared, and other tests count its bindings."""
    from sqlmodel import select

    from cowork.db.scoped import LOCAL_SCOPE
    from cowork.models.channel import ChannelBinding, ChannelSession
    from cowork.services.conversations import ConversationService

    session = get_open_session()
    try:
        binding = session.exec(
            select(ChannelBinding).where(
                ChannelBinding.channel_type == channel_type,
                ChannelBinding.external_group_id == external_group_id,
            )
        ).first()
        if binding is None:
            return
        if binding.anton_conversation_id is not None:
            ConversationService(ScopedSession(session, LOCAL_SCOPE)).delete_conversation(binding.anton_conversation_id)
        for row in session.exec(select(ChannelSession).where(ChannelSession.binding_id == binding.id)).all():
            session.delete(row)
        session.delete(binding)
        session.commit()
    finally:
        session.close()


class _Adapter:
    def __init__(self):
        self.delivered: list[tuple[str, str]] = []

    async def deliver(self, message):
        self.delivered.append((message.address.platform_id, message.text))

    async def shutdown(self):
        pass


def test_a_channel_turn_whose_staging_unit_finds_no_connection_is_refused(monkeypatch):
    """A full pool is not a missing file: the turn is refused rather than
    run without what the user sent. The sender hears the busy notice rather
    than nothing, and the refusal still propagates, so the event records
    `failed`."""
    import json

    import cowork.channels.plugins.telegram as telegram_plugin
    from cowork.channels.registry import PluginRegistry, load_first_party_plugins
    from cowork.channels.runtime import BUSY_NOTICE
    from cowork.db import units
    from cowork.db.units import DatabaseBusy

    real_unit_session = units.unit_session

    def refuse(*, scope):
        raise DatabaseBusy("no database connection freed within POOL_TIMEOUT")

    started = _remote_turn_whose_staging_unit(monkeypatch, unit_session=refuse)

    with pytest.raises(DatabaseBusy):
        asyncio.run(_stream_one_turn(uuid4()))

    assert started == []

    # The whole turn, with only the staging unit refused.
    monkeypatch.setattr(units, "unit_session", real_unit_session)

    async def staging_refused(fn, *, scope):
        raise DatabaseBusy("no database connection freed within POOL_TIMEOUT")

    monkeypatch.setattr(responses_mod, "run_efs_unit", staging_refused)
    registry = PluginRegistry()
    load_first_party_plugins(registry)
    adapters = runtime_mod.LiveAdapterRegistry(registry)
    adapter = _Adapter()
    adapters._cache[("telegram", None)] = adapter
    bridge = telegram_plugin.TelegramBridge({"bot_token": "x", "secret_token": "s"})
    update = json.dumps({"update_id": 700, "message": {
        "message_id": 1, "from": {"id": 42, "is_bot": False}, "chat": {"id": 701, "type": "private"},
        "date": 1700000000, "text": "chart my sales",
    }}).encode()
    event = asyncio.run(bridge.parse_inbound(body=update, headers={}, route_name=None))[0]

    try:
        with pytest.raises(DatabaseBusy):
            asyncio.run(AntonChannelRuntime(adapters).handle("telegram", event))
    finally:
        _delete_binding_and_its_rows("telegram", "701")

    assert adapter.delivered == [("701", BUSY_NOTICE)]
    assert started == []
