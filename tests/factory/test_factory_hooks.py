"""The private hook app, from HTTP input through the adapter's queue."""

import asyncio
import json
import logging
import time
from uuid import uuid4

import httpx
import pytest

from cowork import capability_tokens
from cowork.factory import codex_hook_adapter, hooks
from cowork.factory.credentials import HOOKS_PATH, HOOK_TOKEN_HEADER
from cowork.factory.hook_inputs import HOOK_INPUT
from cowork.factory.hook_timings import HookTimingWriter
from cowork.factory.hooks import HookTiming


class RecordedTimings(HookTimingWriter):
    """A timing writer that keeps each sample in a list for the test to read, and writes none."""

    def __init__(self) -> None:
        super().__init__(db_uri="sqlite://")
        self.timings: list[HookTiming] = []

    def record(self, timing: HookTiming) -> None:
        self.timings.append(timing)


@pytest.fixture
def store(tmp_path):
    # A valid hook never opens the database: attribution comes from the token.
    return f"sqlite:///{tmp_path}/unused.db"


@pytest.fixture
def tokens(store):
    scope = capability_tokens.SessionScope(
        db_uri=store, user_id="user", project_id="project", work_item_id="work",
        harness="claude_code", flow_agent="build", launch_mode="own_login",
    )
    issued = [
        capability_tokens.mint(purpose="hooks", session_id=session, scope=scope)
        for session in ("first", "second")
    ]
    yield issued
    for token in issued:
        capability_tokens.revoke(token=token)


@pytest.fixture
def recorded():
    return RecordedTimings()


@pytest.fixture
def receiver(recorded):
    return hooks.HookReceiver(timing_writer=recorded)


@pytest.fixture
async def client(store, tokens, receiver):
    transport = httpx.ASGITransport(app=hooks.create_hook_app(db_uri=store, receiver=receiver))
    async with httpx.AsyncClient(
        base_url="http://local", transport=transport, headers={HOOK_TOKEN_HEADER: tokens[0]},
    ) as http:
        yield http


def payload(name, **fields):
    return {"session_id": "claude-conversation", "hook_event_name": name, **fields}


@pytest.mark.parametrize(("kind", "fields"), [
    ("SessionStart", {"source": "startup", "model": "my-model"}),
    ("SessionEnd", {"reason": "clear"}),
    ("UserPromptSubmit", {"prompt": "hello"}),
    ("PermissionRequest", {"tool_name": "Read", "tool_input": {"file_path": "file"}}),
    ("PostToolUse", {"tool_name": "Read", "tool_input": {}, "tool_response": {"text": "done"}, "tool_use_id": "t"}),
    ("PostToolUseFailure", {"tool_name": "Read", "tool_input": {}, "tool_use_id": "t", "error": "missing"}),
    ("Notification", {"message": "waiting", "notification_type": "idle_prompt"}),
    ("SubagentStart", {"agent_id": "child", "agent_type": "Explore"}),
    ("SubagentStop", {"agent_id": "child", "agent_type": "Explore", "stop_hook_active": False}),
    ("Stop", {"background_tasks": [{"type": "local_bash"}], "session_crons": [], "last_assistant_message": "done"}),
    ("StopFailure", {"error": "rate_limit"}),
    ("PreCompact", {"trigger": "auto", "custom_instructions": None}),
    ("PostCompact", {"trigger": "manual", "compact_summary": "summary"}),
    ("Elicitation", {"mcp_server_name": "tool", "message": "choose", "requested_schema": {"type": "object"}}),
    ("PostModelSwitch", {"source": "auto", "from_model": "old", "to_model": "new", "requested_model": None}),
])
def test_hook_inputs_keep_declared_fields_and_ignore_harness_additions(kind, fields):
    parsed = HOOK_INPUT.validate_python(payload(kind, **fields, new_in_next_release="unknown"))
    assert parsed.hook_event_name == kind
    assert all(getattr(parsed, key) == value for key, value in fields.items())
    assert "new_in_next_release" not in parsed.model_dump()


async def test_hook_identity_comes_from_the_credential_and_validation_keeps_input_private(client, receiver, recorded):
    bad = await client.post(HOOKS_PATH, json=payload("UserPromptSubmit", prompt={"private": "secret prompt"}))
    assert bad.status_code == 422
    assert "secret prompt" not in bad.text
    assert not recorded.timings

    response = await client.post(HOOKS_PATH, json=payload("UserPromptSubmit", prompt="hello", project_id="other"))
    assert (response.status_code, response.json()) == (200, {})
    hook = await receiver.next_hook()
    assert hook.capability.session_id == "first"
    assert hook.capability.scope.project_id == "project"
    assert hook.payload.session_id == "claude-conversation"
    assert hook.payload.prompt == "hello"
    timing, = recorded.timings
    assert (timing.user_id, timing.harness, timing.kind) == ("user", "claude_code", "UserPromptSubmit")
    assert timing.received_at == hook.received_at
    assert timing.handling_ms >= 0


async def test_chunked_and_known_lengths_enforce_the_limit_before_queueing(client, receiver, recorded):
    raw = json.dumps(payload("UserPromptSubmit", prompt="boundary")).encode()
    exactly_full = raw.ljust(hooks.MAX_HOOK_BYTES, b" ")

    async def chunks():
        yield exactly_full
        yield b" "

    assert (await client.post(HOOKS_PATH, content=chunks())).status_code == 413
    assert (await client.post(HOOKS_PATH, content=exactly_full + b" ")).status_code == 413
    assert not recorded.timings
    assert (await client.post(HOOKS_PATH, content=exactly_full)).status_code == 200
    assert (await receiver.next_hook()).payload.prompt == "boundary"


async def test_retry_ids_apply_only_to_a_given_session(client, receiver, recorded, tokens):
    shared = {"tool_name": "Read", "tool_input": {}, "tool_use_id": "same-tool-id"}
    tool = payload("PostToolUse", **shared)
    failed = payload("PostToolUseFailure", **shared, error="duplicate")
    elicitation = payload("Elicitation", mcp_server_name="docs", message="question", elicitation_id="ask-1")
    for body, token in [(tool, tokens[0]), (failed, tokens[0]), (tool, tokens[1]),
                        (elicitation, tokens[0]), (elicitation, tokens[0])]:
        response = await client.post(HOOKS_PATH, json=body, headers={HOOK_TOKEN_HEADER: token})
        assert (response.status_code, response.json()) == (200, {})
    # An unkeyed event gives the drain an explicit end.
    await client.post(HOOKS_PATH, json=payload("Stop"))
    drained = [await receiver.next_hook() for _ in range(4)]
    assert [(hook.capability.session_id, hook.payload.hook_event_name) for hook in drained] == [
        ("first", "PostToolUse"), ("second", "PostToolUse"), ("first", "Elicitation"), ("first", "Stop"),
    ]
    assert len(recorded.timings) == 6


async def test_slow_body_keeps_per_session_fifo_without_stalling_another_session(client, receiver, tokens):
    entered = asyncio.Event()
    finish = asyncio.Event()

    async def slow_body():
        entered.set()
        yield b"{"
        await finish.wait()
        yield json.dumps(payload("UserPromptSubmit", prompt="first"))[1:].encode()

    async with asyncio.timeout(5):
        async with asyncio.TaskGroup() as group:
            first = group.create_task(client.post(HOOKS_PATH, content=slow_body()))
            await entered.wait()
            second = group.create_task(client.post(HOOKS_PATH, json=payload("UserPromptSubmit", prompt="second")))
            other = await client.post(
                HOOKS_PATH, json=payload("UserPromptSubmit", prompt="other"),
                headers={HOOK_TOKEN_HEADER: tokens[1]},
            )
            assert other.status_code == 200
            assert (await receiver.next_hook()).capability.session_id == "second"
            finish.set()
        assert [first.result().status_code, second.result().status_code] == [200, 200]
        assert [(await receiver.next_hook()).payload.prompt for _ in range(2)] == ["first", "second"]


async def test_identical_permissions_wait_independently_and_other_hooks_keep_flowing(client, receiver):
    pending = asyncio.Queue()

    async def handler(hook):
        answer = asyncio.get_running_loop().create_future()
        pending.put_nowait((hook, answer))
        return await answer

    permission = payload("PermissionRequest", tool_name="Read", tool_input={"file_path": "file"})
    assert (await client.post(HOOKS_PATH, json=permission)).json() == {}
    receiver.permission_handler = handler
    async with asyncio.timeout(5):
        async with asyncio.TaskGroup() as group:
            one = group.create_task(client.post(HOOKS_PATH, json=permission))
            first_hook, first_answer = await pending.get()
            two = group.create_task(client.post(HOOKS_PATH, json=permission))
            second_hook, second_answer = await pending.get()
            assert first_hook is not second_hook
            observed = await client.post(HOOKS_PATH, json=payload("Stop"))
            assert (observed.status_code, observed.json()) == (200, {})
            second_answer.set_result({"decision": "second"})
            assert (await two).json() == {"decision": "second"}
            assert not one.done()
            first_answer.set_result({"decision": "first"})
        assert one.result().json() == {"decision": "first"}
        assert [(await receiver.next_hook()).payload.hook_event_name for _ in range(4)] == [
            "PermissionRequest", "PermissionRequest", "PermissionRequest", "Stop",
        ]


async def test_client_disconnect_releases_just_its_permission_wait(store, tokens, receiver):
    # ASGITransport buffers responses and cannot signal a disconnect while an
    # endpoint waits. Give this request the two messages a closing socket sends.
    app = hooks.create_hook_app(db_uri=store, receiver=receiver)
    client_messages = asyncio.Queue()
    started = asyncio.Event()
    stopped = asyncio.Event()
    body = json.dumps(payload("PermissionRequest", tool_name="Read", tool_input={})).encode()
    client_messages.put_nowait({"type": "http.request", "body": body, "more_body": False})
    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
        "method": "POST", "scheme": "http", "path": HOOKS_PATH, "query_string": b"",
        "headers": [(HOOK_TOKEN_HEADER.lower().encode(), tokens[0].encode())],
        "server": ("local", 80), "client": None,
    }

    async def handler(hook):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    async def send(message):
        pass

    receiver.permission_handler = handler
    async with asyncio.timeout(5):
        async with asyncio.TaskGroup() as group:
            group.create_task(app(scope, client_messages.get, send))
            await started.wait()
            client_messages.put_nowait({"type": "http.disconnect"})
        assert stopped.is_set()


async def test_overload_refuses_a_hook_before_claiming_its_retry_id(client, receiver, recorded, monkeypatch):
    tool = payload("PostToolUse", tool_name="Read", tool_input={}, tool_use_id="retry")
    monkeypatch.setattr(hooks, "_MAX_QUEUED_BYTES", 1)
    assert (await client.post(HOOKS_PATH, json=tool)).status_code == 503
    # A hook refused before it was queued is answered at once, and keeps no time.
    assert not recorded.timings
    monkeypatch.setattr(hooks, "_MAX_QUEUED_BYTES", 1000)
    assert (await client.post(HOOKS_PATH, json=tool)).status_code == 200
    assert (await receiver.next_hook()).payload.tool_use_id == "retry"


async def test_two_cancellations_during_observer_admission_release_the_opened_hold(client, receiver):
    from threading import Event
    from unittest.mock import AsyncMock

    started = Event()
    finish = Event()
    hold = AsyncMock()

    def consumer(hook):
        assert hook.payload.hook_event_name == "PermissionRequest"
        started.set()
        assert finish.wait(5)
        return True, hold

    receiver._consumer = consumer
    permission = payload("PermissionRequest", tool_name="Bash", tool_input={"command": "make test"})
    request = asyncio.create_task(client.post(HOOKS_PATH, json=permission))
    try:
        assert await asyncio.to_thread(started.wait, 5)
        request.cancel()
        await asyncio.sleep(0)
        request.cancel()
        await asyncio.sleep(0)
    finally:
        finish.set()
    with pytest.raises(asyncio.CancelledError):
        await request
    hold.disconnect.assert_awaited_once()
    assert receiver._queue.empty()


async def test_a_store_that_fails_after_a_wait_keeps_the_hooks_time(client, receiver, recorded, caplog):
    """A store that fails, as one does after SQLite's busy timeout, answers 503, and the hook's time counts with
    its wait, so the slow day's p95 holds it. The failure is logged with its session."""

    def failing(hook):
        time.sleep(0.2)
        raise RuntimeError("database is locked")

    receiver._consumer = failing
    with caplog.at_level(logging.ERROR, logger="cowork.factory.hooks"):
        response = await client.post(HOOKS_PATH, json=payload("Stop"))

    assert (response.status_code, response.json()) == (503, {"detail": "Hook storage unavailable"})
    logged, = [record for record in caplog.records if record.name == "cowork.factory.hooks"]
    assert (logged.levelno, logged.event, logged.operation, logged.session_id, logged.exc_info[0]) == (
        logging.ERROR, "operation_failed", "store_hook", "first", RuntimeError,
    )
    timing, = recorded.timings
    assert (timing.user_id, timing.harness, timing.kind) == ("user", "claude_code", "Stop")
    assert timing.handling_ms >= 200


async def test_a_codex_session_starts_time_holds_the_memory_build_codex_waits_for(
    store, receiver, recorded, monkeypatch, tmp_path,
):
    scope = capability_tokens.SessionScope(
        db_uri=store, user_id="user", project_id="project", work_item_id="work", harness="codex_tab",
        flow_agent="build", launch_mode=None, launch_seq=1,
    )
    token = capability_tokens.mint(purpose="hooks", session_id="codex", scope=scope)

    def slow_memory(*, hook, account_home, limit):
        time.sleep(0.2)
        return "the project's memory"

    monkeypatch.setattr(codex_hook_adapter, "session_start_memory", slow_memory)
    transport = httpx.ASGITransport(app=hooks.create_hook_app(db_uri=store, receiver=receiver, account_home=tmp_path))
    try:
        async with httpx.AsyncClient(base_url="http://local", transport=transport,
                                     headers={HOOK_TOKEN_HEADER: token}) as client:
            response = await client.post(HOOKS_PATH, json={
                "session_id": str(uuid4()), "hook_event_name": "SessionStart", "source": "startup",
            })
    finally:
        capability_tokens.revoke(token=token)

    assert response.json() == {
        "hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": "the project's memory"},
    }
    timing, = recorded.timings
    assert (timing.user_id, timing.harness, timing.kind) == ("user", "codex_tab", "SessionStart")
    assert timing.handling_ms >= 200
