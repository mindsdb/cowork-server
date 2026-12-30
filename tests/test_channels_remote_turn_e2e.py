"""A real Slack message, in org mode, with COWORK_TURN_BACKEND=remote — the
exact combination staging runs — gets a reply, proving Tasks 1-3 compose.
Stubs only stream_remote_replies (the actual remote-worker call); every
other piece (webhook, dedupe, binding, AntonChannelRuntime, _turn_stream,
remote_turn_events, ChannelConfigService) is the real production code."""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import time

import httpx
import pytest
from sqlmodel import select

import cowork.turnqueue.remote_turn as remote_turn_mod
from cowork.channels.webhooks import drain_background_tasks
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import ScopedSession, TenantScope
from cowork.db.session import get_open_session
from cowork.handlers.turn_errors import PROJECT_FILES_REFUSED_MESSAGE
from cowork.models.channel import ChannelBinding, ChannelEvent, ChannelSession
from cowork.models.message import Message
from cowork.services.project_file_copy import ProjectFilesRefusal, ProjectFilesRefused
from cowork.services.channels import ChannelConfigService

from _fakes import QueuedPipeline

ORG_A = "3fa85f64-5717-4562-b3fc-2c963f66afa6"
SIGNING_SECRET = "test-signing-secret-remote-turn"


def _signed_slack_headers(body: bytes, signing_secret: str) -> dict:
    ts = str(int(time.time()))
    base = f"v0:{ts}:".encode() + body
    sig = "v0=" + hmac.new(signing_secret.encode(), base, hashlib.sha256).hexdigest()
    return {"x-slack-request-timestamp": ts, "x-slack-signature": sig}


def _slack_event_body(team_id: str, event_id: str) -> bytes:
    # "D"-prefixed channel = DM, so a fresh binding defaults to
    # trigger_rule="always" — the turn runs without needing a mention.
    return json.dumps({
        "type": "event_callback", "team_id": team_id, "event_id": event_id,
        "event": {"type": "message", "channel": "D1", "user": "U1", "text": "hello bot",
                  "ts": "1700000000.000000"},
    }).encode()


def _delete_channel_events(*dedupe_keys: str) -> None:
    session = get_open_session()
    try:
        for row in session.exec(select(ChannelEvent).where(ChannelEvent.dedupe_key.in_(dedupe_keys))).all():
            session.delete(row)
        session.commit()
    finally:
        session.close()


def _delete_binding_and_its_rows(channel_type: str, external_group_id: str, org_id: str) -> None:
    from cowork.services.conversations import ConversationService

    session = get_open_session()
    try:
        scoped = ScopedSession(session, TenantScope(org_mode=True, org_id=org_id))
        binding = session.exec(
            select(ChannelBinding).where(
                ChannelBinding.channel_type == channel_type,
                ChannelBinding.external_group_id == external_group_id,
            )
        ).first()
        if binding is None:
            return
        if binding.anton_conversation_id is not None:
            ConversationService(scoped).delete_conversation(binding.anton_conversation_id)
        for row in session.exec(select(ChannelSession).where(ChannelSession.binding_id == binding.id)).all():
            session.delete(row)
        session.delete(binding)
        session.commit()
    finally:
        session.close()


@pytest.fixture()
def org_mode_remote_backend(monkeypatch):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    monkeypatch.setenv("COWORK_IDENTITY_ENFORCE", "enforce")
    monkeypatch.setenv("COWORK_TURN_BACKEND", "remote")
    get_app_settings.cache_clear()
    yield
    get_app_settings.cache_clear()


def test_slack_message_gets_a_reply_via_the_remote_worker(monkeypatch, org_mode_remote_backend):
    # Sync, not async: asyncio.to_thread expects a plain callable — an async
    # def here would hand back an unawaited coroutine that silently no-ops.
    def fake_stage(session, conv_id):
        pass

    monkeypatch.setattr(
        "cowork.handlers.responses.ResponsesHandler._stage_remote_workspace_files",
        staticmethod(fake_stage),
    )
    monkeypatch.setattr(
        "cowork.handlers.responses.ResponsesHandler._remote_artifacts_context",
        staticmethod(lambda session, conv_id: None),
    )
    monkeypatch.setattr(
        "cowork.handlers.responses.ResponsesHandler._remote_seed_history",
        staticmethod(lambda session, conv_id: ([], None)),
    )
    monkeypatch.setattr(
        "cowork.handlers.responses.ResponsesHandler._remote_workspace",
        staticmethod(lambda session, conv_id: None),
    )
    monkeypatch.setattr(
        "cowork.handlers.responses.ResponsesHandler._persist_turn_memory",
        staticmethod(lambda session, conv_id, entries, principal, dispatch_project_id: None),
    )

    async def fake_replies(**kwargs):
        yield "turn_delta", {"text": "pong from the remote worker"}
        yield "turn_completed", {}

    monkeypatch.setattr(remote_turn_mod, "stream_remote_replies", fake_replies)

    posted: list[dict] = []
    real_post = httpx.AsyncClient.post

    async def fake_post(self, url, json=None, **kw):
        if not str(url).startswith("https://slack.com/api"):
            return await real_post(self, url, json=json, **kw)
        method = str(url).rsplit("/", 1)[-1]
        posted.append((method, json))

        class R:
            def json(self):
                return {"ok": True, "ts": "1700000001.000000"}
        return R()

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)

    from cowork.server import create_app
    app = create_app()
    adapters = app.state.channel_adapters

    session = get_open_session()
    try:
        svc = ChannelConfigService(ScopedSession(session, TenantScope(org_mode=True, org_id=ORG_A)))
        svc.set_config("slack", {"bot_token": "xoxb-org-a-remote", "signing_secret": SIGNING_SECRET})
        svc.set_external_account_id("slack", "T-ORG-A-REMOTE")
    finally:
        session.close()

    try:
        async def flow():
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                assert await adapters.get_or_refresh("slack", ORG_A) is not None
                body = _slack_event_body("T-ORG-A-REMOTE", "Ev-remote-1")
                r = await client.post(
                    "/api/v1/channels/slack/events", content=body,
                    headers=_signed_slack_headers(body, SIGNING_SECRET),
                )
                assert r.status_code == 200
                await drain_background_tasks()

        asyncio.run(flow())

        sends = [p for (m, p) in posted if m == "chat.postMessage"]
        assert len(sends) == 1
        assert "pong from the remote worker" in sends[0]["text"]

        s = get_open_session()
        try:
            row = s.exec(
                select(ChannelEvent).where(ChannelEvent.dedupe_key == "slack:event:Ev-remote-1")
            ).one()
            assert row.status == "routed", row.status
        finally:
            s.close()
    finally:
        session = get_open_session()
        try:
            ChannelConfigService(ScopedSession(session, TenantScope(org_mode=True, org_id=ORG_A))).delete_config("slack")
        finally:
            session.close()
        _delete_channel_events("slack:event:Ev-remote-1")
        _delete_binding_and_its_rows("slack", "D1", ORG_A)


@pytest.mark.parametrize(("code", "refreshes"), [("refused", False), ("unreadable", False), ("anton_error", False), ("zdr_restricted", True)])
def test_a_remote_turn_failure_delivers_an_error_message_not_silence(
    monkeypatch, org_mode_remote_backend, code, refreshes,
):
    import cowork.channels.runtime as runtime_mod

    # A ZDR refusal also refreshes the org's saved list, so the next message picks an allowed model.
    scheduled: list = []
    monkeypatch.setattr(
        runtime_mod.model_list_refresh, "schedule_refresh_after_zdr_refusal",
        lambda scope: scheduled.append((scope.org_id, scope.user_id)),
    )
    staging_refused = code in {"refused", "unreadable"}
    monkeypatch.setattr(
        "cowork.handlers.responses.ResponsesHandler._stage_remote_workspace_files",
        staticmethod(lambda session, conv_id: None),
    )
    monkeypatch.setattr(
        "cowork.handlers.responses.ResponsesHandler._remote_artifacts_context",
        staticmethod(lambda session, conv_id: None),
    )
    monkeypatch.setattr(
        "cowork.handlers.responses.ResponsesHandler._remote_seed_history",
        staticmethod(lambda session, conv_id: ([], None)),
    )
    monkeypatch.setattr(
        "cowork.handlers.responses.ResponsesHandler._remote_workspace",
        staticmethod(lambda session, conv_id: None),
    )
    monkeypatch.setattr(
        "cowork.handlers.responses.ResponsesHandler._persist_turn_memory",
        staticmethod(lambda session, conv_id, entries, principal, dispatch_project_id: None),
    )

    if staging_refused:
        async def refuse_files(*, conv_id, scope):
            if code == "unreadable":
                raise RuntimeError("lookup failed")
            raise ProjectFilesRefused(conv_id, ProjectFilesRefusal.NOT_EMPTIED)

        monkeypatch.setattr("cowork.channels.runtime.stage_remote_workspace", refuse_files)

    async def fake_replies(**kwargs):
        assert not staging_refused, "a refused workspace must never dispatch the worker"
        yield "turn_failed", {"code": code, "message": "the worker is down"}

    monkeypatch.setattr(remote_turn_mod, "stream_remote_replies", fake_replies)

    posted: list[dict] = []
    real_post = httpx.AsyncClient.post

    async def fake_post(self, url, json=None, **kw):
        if not str(url).startswith("https://slack.com/api"):
            return await real_post(self, url, json=json, **kw)
        method = str(url).rsplit("/", 1)[-1]
        posted.append((method, json))

        class R:
            def json(self):
                return {"ok": True, "ts": "1700000002.000000"}
        return R()

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)

    from cowork.server import create_app
    app = create_app()
    adapters = app.state.channel_adapters

    session = get_open_session()
    try:
        svc = ChannelConfigService(ScopedSession(session, TenantScope(org_mode=True, org_id=ORG_A)))
        svc.set_config("slack", {"bot_token": "xoxb-org-a-remote-fail", "signing_secret": SIGNING_SECRET})
        svc.set_external_account_id("slack", "T-ORG-A-REMOTE-FAIL")
    finally:
        session.close()

    try:
        async def flow():
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                assert await adapters.get_or_refresh("slack", ORG_A) is not None
                body = _slack_event_body("T-ORG-A-REMOTE-FAIL", "Ev-remote-fail-1")
                r = await client.post(
                    "/api/v1/channels/slack/events", content=body,
                    headers=_signed_slack_headers(body, SIGNING_SECRET),
                )
                assert r.status_code == 200
                await drain_background_tasks()

        asyncio.run(flow())

        sends = [p for (m, p) in posted if m == "chat.postMessage"]
        assert len(sends) == 1
        expected = PROJECT_FILES_REFUSED_MESSAGE if staging_refused else "the worker is down"
        assert sends[0]["text"] == expected
        assert scheduled == ([(ORG_A, None)] if refreshes else [])

        s = get_open_session()
        try:
            row = s.exec(
                select(ChannelEvent).where(ChannelEvent.dedupe_key == "slack:event:Ev-remote-fail-1")
            ).one()
            # The turn ran and produced a result (an error message) — this is
            # not the same "failed" as an unresolved org or an unhandled bug.
            assert row.status == "routed", row.status
            binding = s.exec(select(ChannelBinding).where(
                ChannelBinding.channel_type == "slack", ChannelBinding.external_group_id == "D1",
                ChannelBinding.org_id == ORG_A,
            )).one()
            rows = s.exec(select(Message).where(
                Message.conversation_id == binding.anton_conversation_id,
            ).order_by(Message.seq)).all()
            assert [(message.role.value, message.content) for message in rows] == [
                ("user", "hello bot"), ("assistant", expected),
            ]
        finally:
            s.close()
    finally:
        session = get_open_session()
        try:
            ChannelConfigService(ScopedSession(session, TenantScope(org_mode=True, org_id=ORG_A))).delete_config("slack")
        finally:
            session.close()
        _delete_channel_events("slack:event:Ev-remote-fail-1")
        _delete_binding_and_its_rows("slack", "D1", ORG_A)


class _ReplyOnlyRedis:
    """The Redis calls stream_remote_replies makes, answering with fixed replies.

    Stubs the transport only, so the producer's own turn_failed classification
    runs on the pod's raw error string.
    """

    def __init__(self, replies: list[tuple[str, dict]]):
        self._replies = [
            {"payload": json.dumps({"correlation_id": "corr-billing", "kind": kind, "data": data})}
            for kind, data in replies
        ]

    async def delete(self, *keys): return len(keys)
    async def exists(self, *keys): return 0
    async def sadd(self, key, member): return 1
    async def hset(self, key, mapping=None): return 1
    async def expire(self, key, seconds): return 1
    async def xrevrange(self, key, count=None): return []
    async def xadd(self, stream, fields): return "1-0"
    def pipeline(self, transaction=True): return QueuedPipeline(self)

    async def xread(self, streams, count=None, block=None):
        if not self._replies:
            return None
        stream = next(iter(streams))
        return [[stream, [["9-0", self._replies.pop(0)]]]]


def test_a_remote_allowance_stop_posts_the_allowance_message_not_out_of_credits(
    monkeypatch, org_mode_remote_backend, granted_product_permissions,
):
    # The pod raises anton's AllowanceExhaustedError and sends it as the scrubbed
    # "TypeName: message" string. The channel reply is the classified message,
    # so without a mapping for that name the user reads a generic error, and
    # with the old parent-type mapping they read "You're out of credits".
    from cowork.handlers import turn_errors as te
    from cowork.turnqueue import producer

    monkeypatch.setattr(
        "cowork.handlers.responses.ResponsesHandler._stage_remote_workspace_files",
        staticmethod(lambda session, conv_id: None),
    )
    monkeypatch.setattr(
        "cowork.handlers.responses.ResponsesHandler._remote_artifacts_context",
        staticmethod(lambda session, conv_id: None),
    )
    monkeypatch.setattr(
        "cowork.handlers.responses.ResponsesHandler._remote_seed_history",
        staticmethod(lambda session, conv_id: ([], None)),
    )
    monkeypatch.setattr(
        "cowork.handlers.responses.ResponsesHandler._remote_workspace",
        staticmethod(lambda session, conv_id: None),
    )

    async def fake_llm_block(**kwargs):
        return producer.TurnLlm(block={"api_key": "mdb_turnkey"}, turn_key_id=None, ttl_seconds=1200)

    async def no_oauth_block(**kwargs):
        return None

    fake_redis = _ReplyOnlyRedis([
        ("progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}),
        ("turn_failed", {
            "error": "AllowanceExhaustedError: Your included allowance for "
                     "'mindshub_air' is exhausted.",
        }),
    ])
    monkeypatch.setattr(producer, "get_redis", lambda: fake_redis)
    monkeypatch.setattr(producer, "_new_correlation_id", lambda: "corr-billing")
    monkeypatch.setattr(producer, "mint_turn_llm", fake_llm_block)
    monkeypatch.setattr(producer, "_mint_oauth_block", no_oauth_block)

    posted: list[tuple[str, dict]] = []
    real_post = httpx.AsyncClient.post

    async def fake_post(self, url, json=None, **kw):
        if not str(url).startswith("https://slack.com/api"):
            return await real_post(self, url, json=json, **kw)
        posted.append((str(url).rsplit("/", 1)[-1], json))

        class R:
            def json(self):
                return {"ok": True, "ts": "1700000003.000000"}
        return R()

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)

    from cowork.server import create_app
    app = create_app()
    adapters = app.state.channel_adapters

    session = get_open_session()
    try:
        svc = ChannelConfigService(ScopedSession(session, TenantScope(org_mode=True, org_id=ORG_A)))
        svc.set_config("slack", {"bot_token": "xoxb-org-a-billing", "signing_secret": SIGNING_SECRET})
        svc.set_external_account_id("slack", "T-ORG-A-BILLING")
    finally:
        session.close()

    try:
        async def flow():
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                assert await adapters.get_or_refresh("slack", ORG_A) is not None
                body = _slack_event_body("T-ORG-A-BILLING", "Ev-remote-billing-1")
                r = await client.post(
                    "/api/v1/channels/slack/events", content=body,
                    headers=_signed_slack_headers(body, SIGNING_SECRET),
                )
                assert r.status_code == 200
                await drain_background_tasks()

        asyncio.run(flow())

        sends = [p for (m, p) in posted if m == "chat.postMessage"]
        assert len(sends) == 1
        assert sends[0]["text"] == te.ALLOWANCE_EXHAUSTED_USER_MESSAGE
        assert te.TOKEN_LIMIT_USER_MESSAGE not in sends[0]["text"]
        assert "out of credits" not in sends[0]["text"].lower()
    finally:
        session = get_open_session()
        try:
            ChannelConfigService(ScopedSession(session, TenantScope(org_mode=True, org_id=ORG_A))).delete_config("slack")
        finally:
            session.close()
        _delete_channel_events("slack:event:Ev-remote-billing-1")
        _delete_binding_and_its_rows("slack", "D1", ORG_A)


def test_a_turn_sends_only_its_own_artifacts_from_the_shared_project_base(monkeypatch, org_mode_remote_backend):
    """In org mode the pod writes into the project-level artifacts base, which
    every conversation of the project shares. The turn sends the file of the
    artifact it made, and not the one another conversation made in the same
    project while it ran."""
    import shutil
    from uuid import uuid4

    from cowork.channels.plugins.slack import SlackBridge
    from cowork.handlers.responses import ResponsesHandler
    from test_artifact_ownership import write_artifact

    monkeypatch.setattr(
        ResponsesHandler, "_stage_remote_workspace_files", staticmethod(lambda session, conv_id: None),
    )
    monkeypatch.setattr(ResponsesHandler, "_remote_seed_history", staticmethod(lambda session, conv_id: ([], None)))
    monkeypatch.setattr(ResponsesHandler, "_remote_workspace", staticmethod(lambda session, conv_id: None))
    real_context = ResponsesHandler._remote_artifacts_context
    contexts: list = []

    def context(session, conv_id):
        found = real_context(session, conv_id)
        contexts.append(found)
        return found

    monkeypatch.setattr(ResponsesHandler, "_remote_artifacts_context", staticmethod(context))
    folders: list = []

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        base = contexts[0].base
        folders.append(write_artifact(base, f"chart-this-turn-{uuid4().hex[:6]}", conversation=kwargs["conversation_id"]))
        theirs = write_artifact(base, f"chart-another-chat-{uuid4().hex[:6]}", conversation=uuid4())
        (theirs / "index.html").write_text("<html>another chat's chart</html>")
        folders.append(theirs)
        yield "turn_delta", {"text": "here is your chart"}
        yield "turn_completed", {}

    monkeypatch.setattr(remote_turn_mod, "stream_remote_replies", fake_replies)

    sent: list[tuple] = []

    async def send_attachment(self, *, address, data, filename):
        sent.append((address.platform_id, data, filename))
        return "F1"

    monkeypatch.setattr(SlackBridge, "send_attachment", send_attachment)
    posted: list = []
    real_post = httpx.AsyncClient.post

    async def fake_post(self, url, json=None, **kw):
        if not str(url).startswith("https://slack.com/api"):
            return await real_post(self, url, json=json, **kw)
        posted.append((str(url).rsplit("/", 1)[-1], json))

        class R:
            def json(self):
                return {"ok": True, "ts": "1700000004.000000"}
        return R()

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)

    from cowork.server import create_app
    app = create_app()
    adapters = app.state.channel_adapters

    session = get_open_session()
    try:
        svc = ChannelConfigService(ScopedSession(session, TenantScope(org_mode=True, org_id=ORG_A)))
        svc.set_config("slack", {"bot_token": "xoxb-org-a-artifacts", "signing_secret": SIGNING_SECRET})
        svc.set_external_account_id("slack", "T-ORG-A-ARTIFACTS")
    finally:
        session.close()

    try:
        async def flow():
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                assert await adapters.get_or_refresh("slack", ORG_A) is not None
                body = _slack_event_body("T-ORG-A-ARTIFACTS", "Ev-remote-artifacts-1")
                r = await client.post(
                    "/api/v1/channels/slack/events", content=body,
                    headers=_signed_slack_headers(body, SIGNING_SECRET),
                )
                assert r.status_code == 200
                await drain_background_tasks()

        asyncio.run(flow())

        assert [m for m, _payload in posted] == ["chat.postMessage"]
        assert sent == [("D1", b"<html></html>", "index.html")]
        assert len(folders) == 2
    finally:
        for folder in folders:
            shutil.rmtree(folder, ignore_errors=True)
        session = get_open_session()
        try:
            ChannelConfigService(ScopedSession(session, TenantScope(org_mode=True, org_id=ORG_A))).delete_config("slack")
        finally:
            session.close()
        _delete_channel_events("slack:event:Ev-remote-artifacts-1")
        _delete_binding_and_its_rows("slack", "D1", ORG_A)
