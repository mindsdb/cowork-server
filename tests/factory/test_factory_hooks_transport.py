"""The desktop registers through the TCP API and the helper sends hooks over Unix."""

import asyncio
import os
import hashlib
import json
import socket
import sys
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Thread
from types import SimpleNamespace

import httpx
import pytest
from sqlmodel import SQLModel

from cowork import app_secret, capability_tokens
from cowork.common.settings.app_settings import get_app_settings
from cowork.db import session as db_session
from cowork.factory import events
from cowork.factory.contract import DIALOG_PROMPT_GRACE_SECONDS
from cowork.factory.credentials import HOOKS_PATH, HOOK_TOKEN_HEADER
from cowork.factory.event_stream import append_event
from cowork.factory.hook_listener import SOCKET_NAME, SOCKET_POINTER, serve_hook_app, start_hook_listener
from cowork.factory.hooks import MAX_HOOK_BYTES, HookReceiver, create_hook_app
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.go_records import GoPick
from cowork.factory.models import AskRow, FactoryHostedTab, FactoryWorktree
from cowork.factory.records import launch_pick
from cowork.factory.write_path import write_transaction, writer_lock
from cowork.models.setting import Setting
from cowork.server import create_app

pytestmark = pytest.mark.skipif(sys.platform not in {"darwin", "linux"}, reason="Unix desktop socket")

SESSION = "transport-test-session"
REGISTER = f"/api/v1/factory/sessions/{SESSION}/tokens"
BEARER = {"Authorization": "Bearer " + "b" * 64}
HOOK_TOKEN = "synthetic-session-hook-token"
MCP_TOKEN = "synthetic-session-mcp-token"
HASHES = {name: hashlib.sha256(token.encode()).hexdigest() for name, token in (("hooks", HOOK_TOKEN), ("mcp", MCP_TOKEN))}
STOP = {"session_id": "harness-id", "hook_event_name": "Stop"}
# On a loaded CI runner one of these tests can take 9 s that takes under 1 s locally, so the
# waits leave it room. Each still fails on a real hang, only later.
TEST_LIMIT = 60
POLL_LIMIT = 30


@dataclass
class Sidecar:
    api: httpx.AsyncClient
    hooks: httpx.AsyncClient
    receiver: HookReceiver
    socket_path: Path


def _socket_client(path: Path) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        base_url="http://localhost", transport=httpx.AsyncHTTPTransport(uds=str(path)),
        # A hook that asks stays open until the test answers; each test's TEST_LIMIT bounds a hang.
        headers={HOOK_TOKEN_HEADER: HOOK_TOKEN}, timeout=POLL_LIMIT,
    )


@pytest.fixture
def sidecar(factory_home, monkeypatch, loopback_server, request):
    """The sidecar of a launched Build, or of the flow agent an indirect parameter names."""
    flow_agent = getattr(request, "param", "build")
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setattr(app_secret, "_handoff", app_secret.LaunchHandoff(
        app_secret="a" * 64, auth_token="b" * 64, window_proof="c" * 64,
    ))
    monkeypatch.setattr(capability_tokens, "_records", {})
    get_app_settings.cache_clear()
    run_factory_migrations(db_uri=factory_home.db_uri)
    # A sidecar's database holds the app's settings table beside the Factory's own. The snapshot reads the
    # person's "Suggest each agent's picks" setting there for each open plan of a Claude Code agent.
    SQLModel.metadata.create_all(db_session.get_engine(factory_home.db_uri), tables=[Setting.__table__])
    pick = events.HarnessPick(harness="claude_code", mode="manual", launch_mode="own_login")
    append_event(db_uri=factory_home.db_uri, event=events.SessionLaunching(
        user_id="owner", project_id="project", session_id=SESSION, work_item_id="item",
        harness="claude_code", source="launcher", data=events.SessionLaunchingData(
            name="Hooks integration", mode="manual", flow_agent=flow_agent, launch_mode=pick.launch_mode, harness_version="2.1.322",
            launch=launch_pick(launched=pick), started_by="user",
        ),
    ))

    @asynccontextmanager
    async def running():
        app = create_app()
        # The lifespan starts the listener on its factory store, where the receiver keeps each hook's time.
        listener = await start_hook_listener(app, factory_store=factory_home.db_uri)
        assert listener is not None
        try:
            # Discover the endpoint just as a helper does, including long home paths.
            folder = factory_home.home / "factory"
            pointer = folder / SOCKET_POINTER
            path = Path(pointer.read_text().strip()) if pointer.exists() else folder / SOCKET_NAME
            async with loopback_server(app) as url:
                async with httpx.AsyncClient(base_url=url, trust_env=False, timeout=POLL_LIMIT) as api, _socket_client(path) as hooks:
                    yield Sidecar(api, hooks, app.state.hook_receiver, path)
        finally:
            await listener.stop()
            await app.state.hook_receiver.stop_timings()

    return running


async def test_registration_authentication_denials_and_delete_grace(sidecar, factory_home, tmp_path, monkeypatch):
    now = 100.0
    monkeypatch.setattr(capability_tokens, "time", SimpleNamespace(monotonic=lambda: now))
    async with sidecar() as server:
        assert (await server.api.put(REGISTER, json=HASHES)).status_code == 401
        assert (await server.api.delete(REGISTER)).status_code == 401
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        assert (await server.api.post(HOOKS_PATH, headers={HOOK_TOKEN_HEADER: HOOK_TOKEN}, json=STOP)).status_code == 404
        assert (await server.hooks.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 404
        assert (await server.hooks.post(HOOKS_PATH, headers={HOOK_TOKEN_HEADER: "unknown"}, json=STOP)).status_code == 401

        wrong = await server.hooks.post(HOOKS_PATH, headers={HOOK_TOKEN_HEADER: MCP_TOKEN}, json=STOP)
        assert wrong.status_code == 403
        assert wrong.headers["X-Cowork-Reason"] == "wrong_purpose"

        other = tmp_path / "other-store"
        other.mkdir()
        alternate = await serve_hook_app(create_hook_app(db_uri=f"sqlite:///{other}/cowork.db"), home=other)
        try:
            async with _socket_client(alternate.path) as wrong_store:
                assert (await wrong_store.post(HOOKS_PATH, json=STOP)).status_code == 401
        finally:
            await alternate.stop()

        assert (await server.api.delete(REGISTER, headers=BEARER)).status_code == 204
        now += 9.99
        accepted = await server.hooks.post(HOOKS_PATH, json=STOP)
        assert (accepted.status_code, accepted.json()) == (200, {})
        assert factory_home.rows(sql=(
            "SELECT harness_session_id, session_id, user_id, work_item_id FROM factory_events WHERE kind='turn.ended'"
        )) == [("harness-id", SESSION, "owner", "item")]
        now = 110.0
        assert (await server.hooks.post(HOOKS_PATH, json=STOP)).status_code == 401

    [(session, data)] = factory_home.rows(sql="SELECT session_id, data FROM factory_events WHERE kind = 'security.denied'")
    assert session == SESSION
    assert json.loads(data) == {"route": HOOKS_PATH, "reason": "wrong_purpose"}


async def test_retries_body_limit_and_independent_permission_responses(sidecar, factory_home):
    tool = {**STOP, "hook_event_name": "PostToolUse", "tool_name": "Read", "tool_input": {}, "tool_use_id": "call"}
    permission = {**STOP, "hook_event_name": "PermissionRequest", "tool_name": "Read", "tool_input": {}}
    answers = asyncio.Queue()

    async def decide(hook):
        answer = asyncio.get_running_loop().create_future()
        answers.put_nowait(answer)
        return await answer

    async def oversized():
        yield b" " * MAX_HOOK_BYTES
        yield b" "

    async with sidecar() as server, asyncio.timeout(TEST_LIMIT):
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        too_large = await server.hooks.post(HOOKS_PATH, content=oversized())
        assert too_large.request.headers["Transfer-Encoding"] == "chunked"
        assert too_large.status_code == 413
        for _ in range(2):
            assert (await server.hooks.post(HOOKS_PATH, json=tool)).status_code == 200
        no_handler = await server.hooks.post(HOOKS_PATH, json=permission)
        assert (no_handler.status_code, no_handler.json()) == (200, {})

        server.receiver.permission_handler = decide
        async with asyncio.TaskGroup() as group:
            first = group.create_task(server.hooks.post(HOOKS_PATH, json=permission))
            first_answer = await answers.get()
            second = group.create_task(server.hooks.post(HOOKS_PATH, json=permission))
            second_answer = await answers.get()
            assert (await server.hooks.post(HOOKS_PATH, json=STOP)).status_code == 200
            second_answer.set_result({"decision": "second"})
            assert (await second).json() == {"decision": "second"}
            assert not first.done()
            first_answer.set_result({"decision": "first"})
            assert (await first).json() == {"decision": "first"}

        assert factory_home.rows(sql="SELECT kind FROM factory_events WHERE source='hook' ORDER BY seq") == [
            ("tool.used",), *[("ask.opened",)] * 3, ("turn.ended",), *[("ask.answered",)] * 3,
        ]
        # Each PermissionRequest keeps its time, the two held ones' included.
        await server.receiver.stop_timings()
        assert factory_home.rows(
            sql="SELECT user_id, harness, count(*) FROM factory_hook_timings WHERE kind = 'PermissionRequest'"
                " GROUP BY user_id, harness",
        ) == [("owner", "claude_code", 3)]


async def test_restart_reclaims_a_stale_socket_and_requires_reregistration(sidecar, monkeypatch):
    async with sidecar() as server:
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        assert (await server.hooks.post(HOOKS_PATH, json=STOP)).status_code == 200
        path = server.socket_path

    # A new process has empty memory. A process that died without cleaning up
    # leaves a bound socket inode on disk, with no listener behind it.
    monkeypatch.setattr(capability_tokens, "_records", {})
    path.parent.mkdir(mode=0o700, exist_ok=True)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as stale:
        stale.bind(str(path))
    async with sidecar() as restarted:
        assert restarted.socket_path == path
        assert (await restarted.hooks.post(HOOKS_PATH, json=STOP)).status_code == 401
        assert (await restarted.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        assert (await restarted.hooks.post(HOOKS_PATH, json=STOP)).status_code == 200
    assert not path.exists()


async def _open_asks(server, count):
    async with asyncio.timeout(POLL_LIMIT):
        while True:
            snapshot = await server.api.get("/api/v1/factory/state", headers=BEARER)
            snapshot.raise_for_status()
            asks = snapshot.json()["open_asks"]
            if len(asks) == count:
                return asks
            await asyncio.sleep(0.01)


def _tool_hook(kind, **fields):
    return {**STOP, "hook_event_name": kind, "tool_name": "Bash", "prompt_id": "prompt",
            "tool_input": {"command": "make test"}, **fields}


#: The rule Claude Code 2.1.348's PermissionRequest suggests for ``make test``. Its prompt keeps ``make test *``
#: (claude_bash_rules), which the card offers too.
MAKE_TEST_RULE = [{"type": "addRules", "rules": [{"toolName": "Bash", "ruleContent": "make test"}], "behavior": "allow",
                   "destination": "localSettings"}]


WINDOW = {**BEARER, app_secret.WINDOW_PROOF_HEADER: "c" * 64}


def _opened_earlier(*, factory_home, seconds: float) -> None:
    """Move every ask's opening back by ``seconds``, as if its dialog had been on screen that long."""
    connection = factory_home.connect()
    try:
        with connection:
            for ask_id, opened_at in connection.execute("SELECT ask_id, opened_at FROM asks").fetchall():
                earlier = datetime.fromisoformat(opened_at) - timedelta(seconds=seconds)
                connection.execute("UPDATE asks SET opened_at=? WHERE ask_id=?",
                                   (earlier.strftime("%Y-%m-%d %H:%M:%S.%f"), ask_id))
    finally:
        connection.close()


def _stamp(at):
    return at.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _transcript_lines(*, decision, source, at, attachment_at=None, prompt="prompt", denial=None, sidechain=False,
                      tool_id="tool-use", command="make test", used_at=None):
    """Claude Code 2.1.337's lines for one Bash call, as a session transcript records them.

    The model's call is written before its dialog opens: by default a minute before ``at``, the result's time."""
    common = {"isSidechain": sidechain, "session_id": "harness-id", "sessionId": "harness-id", "version": "2.1.337"}
    stamp = _stamp(at)
    used = _stamp(used_at or at - timedelta(minutes=1))
    lines = [{**common, "type": "assistant", "timestamp": used, "message": {"role": "assistant", "content": [
        {"type": "tool_use", "id": tool_id, "name": "Bash", "input": {"command": command}},
    ]}}]
    if attachment_at is not None:
        lines.append({**common, "type": "attachment", "timestamp": attachment_at.isoformat(timespec="milliseconds"),
                      "attachment": {"type": "hook_permission_decision", "decision": decision,
                                     "toolUseID": tool_id, "hookEvent": "PermissionRequest"}})
    result = {**common, "type": "user", "timestamp": stamp, "promptId": prompt, "message": {"role": "user", "content": [
        {"tool_use_id": tool_id, "type": "tool_result", "content": "done", "is_error": decision == "deny"},
    ]}}
    if source is not None:
        result["permissionDecision"] = {"decision": "reject" if decision == "deny" else "accept", "source": source}
    if denial is not None:
        result["toolDenialKind"] = denial
    return [*lines, result]


# What Claude Code's transcript holds once the tool's result is written. "hook" and "terminal" are
# the two winners; the rest are transcripts that must never credit the Inbox.
TRANSCRIPTS = {
    "hook": lambda decision, sent: _transcript_lines(decision=decision, source="hook", at=sent,
                                                    attachment_at=sent + timedelta(milliseconds=40)),
    "terminal": lambda decision, sent: _transcript_lines(decision=decision, source="user_temporary", at=sent),
    "terminal_no": lambda decision, sent: _transcript_lines(decision="deny", source=None, at=sent, denial="user-rejected"),
    "earlier_hook": lambda decision, sent: _transcript_lines(decision=decision, source="hook", at=sent,
                                                            attachment_at=sent - timedelta(seconds=1)),
    "other_decision": lambda decision, sent: _transcript_lines(
        decision="allow" if decision == "deny" else "deny", source="hook", at=sent, attachment_at=sent + timedelta(milliseconds=40)),
    "other_prompt": lambda decision, sent: _transcript_lines(decision=decision, source="hook", at=sent, prompt="later",
                                                            attachment_at=sent + timedelta(milliseconds=40)),
    "sidechain": lambda decision, sent: _transcript_lines(decision=decision, source="hook", at=sent, sidechain=True,
                                                         attachment_at=sent + timedelta(milliseconds=40)),
    "empty": lambda decision, sent: [],
}


@pytest.mark.parametrize(("first", "transcript", "report", "expected"), [
    # Claude Code applied the Inbox answer: the card ends as the user's answer.
    ("allow_once", "hook", "PostToolUse", ("answered", "inbox", "allow_once")),
    ("allow_once", "hook", "PostToolUseFailure", ("answered", "inbox", "allow_once")),
    ("allow_rule", "hook", "PostToolUse", ("answered", "inbox", "allow_rule")),
    ("deny", "hook", "Stop", ("answered", "inbox", "deny")),
    ("deny", "hook", "PreCompact", ("answered", "inbox", "deny")),
    # The person answered the terminal's dialog first, and Claude Code dropped the hook's late answer.
    ("allow_once", "terminal", "PostToolUse", ("answered_in_tab", "tab", None)),
    ("allow_once", "hook", "Stop", ("answered", "inbox", "allow_once")),
    ("allow_once", "hook", "SessionEnd", ("answered", "inbox", "allow_once")),
    ("deny", "hook", "SessionEnd", ("answered", "inbox", "deny")),
    ("deny", "terminal", "PostToolUse", ("answered_in_tab", "tab", None)),
    ("allow_once", "terminal", "Stop", ("answered_in_tab", "tab", None)),
    ("deny", "terminal_no", "Stop", ("answered_in_tab", "tab", None)),
    ("tab", None, "PostToolUse", ("answered_in_tab", "tab", None)),
    ("tab", None, "Stop", ("answered_in_tab", "tab", None)),
    # The user's next prompt closes the dialog: its transcript settles a sent answer, and an unsent one was the tab's.
    ("allow_once", "hook", "UserPromptSubmit", ("answered", "inbox", "allow_once")),
    ("allow_once", None, "UserPromptSubmit", ("withdrawn", None, None)),
    ("tab", None, "UserPromptSubmit", ("answered_in_tab", "tab", None)),
    # With no transcript, a report of the denied command is the only witness: the terminal answered.
    ("deny", None, "PostToolUse", ("answered_in_tab", "tab", None)),
    ("deny", None, "PostToolUseFailure", ("answered_in_tab", "tab", None)),
    # No transcript says which answer won.
    ("allow_once", None, "PostToolUse", ("withdrawn", None, None)),
    ("allow_once", None, "PostToolUseFailure", ("withdrawn", None, None)),
    ("allow_rule", None, "PostToolUse", ("withdrawn", None, None)),
    ("deny", None, "Stop", ("withdrawn", None, None)),
    ("deny", None, "PreCompact", ("withdrawn", None, None)),
    ("allow_once", "empty", "PostToolUse", ("withdrawn", None, None)),
    ("deny", "empty", "Stop", ("withdrawn", None, None)),
    ("allow_once", "earlier_hook", "PostToolUse", ("withdrawn", None, None)),
    ("deny", "earlier_hook", "Stop", ("withdrawn", None, None)),
    ("allow_once", "other_decision", "PostToolUse", ("withdrawn", None, None)),
    ("deny", "other_decision", "Stop", ("withdrawn", None, None)),
    ("deny", "other_prompt", "Stop", ("withdrawn", None, None)),
    ("allow_once", "sidechain", "PostToolUse", ("withdrawn", None, None)),
    # The session ends before the file shows which answer won.
    ("allow_once", None, "SessionEnd", ("withdrawn", None, None)),
    ("deny", "empty", "SessionEnd", ("withdrawn", None, None)),
])
async def test_permission_hook_through_window_and_native_dialog(
    sidecar, factory_home, tmp_path, monkeypatch, first, transcript, report, expected,
):
    from cowork.factory import claude_permission_asks

    # Models a release with independently verified native command-hook behavior.
    monkeypatch.setattr(claude_permission_asks, "CLAUDE_CODE_INBOX_ANSWERS_VERSION", "2.1.322")
    path = tmp_path / "claude" / "projects" / "-work" / "harness-id.jsonl"
    path.parent.mkdir(parents=True)
    located = {"transcript_path": str(path)} if transcript is not None else {}
    async with sidecar() as server, asyncio.timeout(TEST_LIMIT):
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        async with asyncio.TaskGroup() as group:
            request = group.create_task(server.hooks.post(HOOKS_PATH, json=_tool_hook(
                "PermissionRequest", permission_suggestions=MAKE_TEST_RULE, **located)))
            ask, = await _open_asks(server, 1)
            assert ask["answerable_in"] == ["inbox", "tab"]
            assert ask["grant"]["command"] == "make test"
            assert [choice["keeps"] for choice in ask["grant"]["choices"]] == [["make test *"]]
            answer_url = f"/api/v1/factory/asks/{ask['ask_id']}/answer"
            sent = datetime.now(UTC)
            if first != "tab":
                answer = await server.api.post(answer_url, headers=WINDOW, json={"decision": first})
                assert answer.status_code == 200 and answer.json()["sent_at"]
                sent = datetime.fromisoformat(answer.json()["sent_at"])
                response = (await request).json()["hookSpecificOutput"]
                assert response["hookEventName"] == "PermissionRequest"
                assert response["decision"]["behavior"] == ("deny" if first == "deny" else "allow")
                if first == "allow_rule":
                    rule, = response["decision"]["updatedPermissions"]
                    assert (rule["destination"], rule["rules"]) == ("session", [{"toolName": "Bash", "ruleContent": "make test *"}])
            if report == "PreCompact":
                completion = {**STOP, **located, "hook_event_name": report, "trigger": "auto"}
            elif report == "SessionEnd":
                completion = {**STOP, **located, "hook_event_name": report, "reason": "other"}
            elif report == "Stop":
                completion = {**STOP, **located, "prompt_id": "prompt"}
            elif report == "UserPromptSubmit":
                # The user's prompt closes only a dialog that was on screen before the prompt's grace.
                _opened_earlier(factory_home=factory_home, seconds=DIALOG_PROMPT_GRACE_SECONDS)
                completion = {**STOP, **located, "hook_event_name": report, "prompt": "Next step.", "prompt_id": "next"}
            else:
                completion = _tool_hook(report, tool_use_id="tool-use", error="failed", **located)
            if transcript is not None and report in ("PostToolUse", "PostToolUseFailure") and first != "tab":
                # Claude Code writes the tool's result only after this hook returns, so the card waits.
                path.write_text("")
                assert (await server.hooks.post(HOOKS_PATH, json=completion)).json() == {}
                waiting, = await _open_asks(server, 1)
                assert waiting["sent_at"]
                completion = {**STOP, **located, "prompt_id": "prompt"}
            if transcript is not None:
                path.write_text("".join(json.dumps(line) + "\n" for line in TRANSCRIPTS[transcript](
                    "deny" if first == "deny" else "allow", sent)))
            assert (await server.hooks.post(HOOKS_PATH, json=completion)).json() == {}
            if first == "tab":
                assert (await request).json() == {}
            assert await _open_asks(server, 0) == []
            late = await server.api.post(answer_url, headers=WINDOW, json={"decision": "allow_once"})
            assert late.status_code == 409
    state, answered_in, decision = expected
    assert factory_home.rows(sql="SELECT state, answered_in, decision FROM asks") == [expected]
    reasons = factory_home.rows(sql="SELECT json_extract(data, '$.reason') FROM factory_events WHERE kind='ask.withdrawn'")
    assert reasons == ([("Answer source unconfirmed",)] if state == "withdrawn" else [])
    if state == "answered":
        assert factory_home.rows(sql="""SELECT json_extract(data, '$.decision'), json_extract(data, '$.answered_in'), source
                                      FROM factory_events WHERE kind='ask.answered'""") == [(decision, answered_in, "hook")]
    assert factory_home.rows(sql="SELECT count(*) FROM factory_intervention_records WHERE ask_id IS NOT NULL") == [
        (1 if state == "answered" else 0,),
    ]


def _write_transcript(path, *calls):
    path.write_text("".join(json.dumps(line) + "\n" for call in calls for line in call))


def _asks(factory_home):
    return factory_home.rows(sql="SELECT json_extract(asks.grant, '$.command'), state, decision FROM asks ORDER BY opened_seq")


async def _answer(server, ask, decision="allow_once"):
    response = await server.api.post(f"/api/v1/factory/asks/{ask['ask_id']}/answer", headers=WINDOW, json={"decision": decision})
    assert response.status_code == 200, response.text
    return datetime.fromisoformat(response.json()["sent_at"])


@pytest.fixture
def transcript_path(tmp_path, monkeypatch):
    from cowork.factory import claude_permission_asks

    # Models a release with independently verified native command-hook behavior.
    monkeypatch.setattr(claude_permission_asks, "CLAUDE_CODE_INBOX_ANSWERS_VERSION", "2.1.322")
    path = tmp_path / "claude" / "projects" / "-work" / "harness-id.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("")
    return path


async def test_a_sent_answer_waiting_for_its_transcript_holds_no_queue_and_settles_at_the_next_hook(
    sidecar, factory_home, transcript_path,
):
    """A delivered answer no longer holds its agent, and the next hook of any kind reads the transcript again."""
    located = {"transcript_path": str(transcript_path)}
    async with sidecar() as server, asyncio.timeout(TEST_LIMIT):
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        async with asyncio.TaskGroup() as group:
            first_request = group.create_task(server.hooks.post(HOOKS_PATH, json=_tool_hook("PermissionRequest", **located)))
            first, = await _open_asks(server, 1)
            first_sent = await _answer(server, first)
            await first_request
            report = _tool_hook("PostToolUse", tool_use_id="tool-use", **located)
            assert (await server.hooks.post(HOOKS_PATH, json=report)).json() == {}
            second_request = group.create_task(server.hooks.post(HOOKS_PATH, json=_tool_hook(
                "PermissionRequest", tool_input={"command": "make lint"}, **located)))
            asks = await _open_asks(server, 2)
            second = next(ask for ask in asks if ask["ask_id"] != first["ask_id"])
            assert not second.get("queue_blocked")
            second_sent = await _answer(server, second, "deny")
            await second_request
            # The first call's result is written now. The second's denial is not yet.
            _write_transcript(transcript_path, _transcript_lines(
                decision="allow", source="hook", at=first_sent, attachment_at=first_sent + timedelta(milliseconds=40)))
            notice = {**STOP, **located, "hook_event_name": "Notification", "notification_type": "idle_prompt",
                      "message": "Waiting", "prompt_id": "prompt"}
            assert (await server.hooks.post(HOOKS_PATH, json=notice)).json() == {}
            await _open_asks(server, 1)
            assert _asks(factory_home) == [("make test", "answered", "allow_once"), ("make lint", "open", "deny")]
            _write_transcript(transcript_path, _transcript_lines(
                decision="allow", source="hook", at=first_sent, attachment_at=first_sent + timedelta(milliseconds=40),
            ), _transcript_lines(decision="deny", source="hook", at=second_sent, tool_id="tool-lint", command="make lint",
                                 attachment_at=second_sent + timedelta(milliseconds=40)))
            assert (await server.hooks.post(HOOKS_PATH, json={**STOP, **located, "prompt_id": "prompt"})).json() == {}
            assert await _open_asks(server, 0) == []
    assert _asks(factory_home) == [("make test", "answered", "allow_once"), ("make lint", "answered", "deny")]


async def test_a_later_run_allowed_by_the_saved_rule_cannot_take_over_the_answered_call(
    sidecar, factory_home, transcript_path,
):
    located = {"transcript_path": str(transcript_path)}
    async with sidecar() as server, asyncio.timeout(TEST_LIMIT):
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        async with asyncio.TaskGroup() as group:
            request = group.create_task(server.hooks.post(HOOKS_PATH, json=_tool_hook(
                "PermissionRequest", permission_suggestions=MAKE_TEST_RULE, **located)))
            ask, = await _open_asks(server, 1)
            response = await server.api.post(f"/api/v1/factory/asks/{ask['ask_id']}/answer", headers=WINDOW,
                                             json={"decision": "allow_rule"})
            assert response.status_code == 200
            sent = datetime.fromisoformat(response.json()["sent_at"])
            await request
        assert (await server.hooks.post(HOOKS_PATH, json=_tool_hook("PostToolUse", tool_use_id="tool-use", **located))).json() == {}
        await _open_asks(server, 1)
        # The session rule runs the same command again with no dialog. Its result names the rule.
        _write_transcript(transcript_path, _transcript_lines(
            decision="allow", source="hook", at=sent, attachment_at=sent + timedelta(milliseconds=40),
        ), _transcript_lines(decision="allow", source="config", at=sent, tool_id="tool-rerun"))
        rerun = _tool_hook("PostToolUse", tool_use_id="tool-rerun", **located)
        assert (await server.hooks.post(HOOKS_PATH, json=rerun)).json() == {}
        assert await _open_asks(server, 0) == []
    assert _asks(factory_home) == [("make test", "answered", "allow_rule")]


@pytest.mark.parametrize(("written", "expected"), [
    (False, ("make test", "withdrawn", None)),
    (True, ("make test", "answered", "allow_once")),
])
async def test_the_next_prompt_settles_an_answer_its_turn_left_waiting(
    sidecar, factory_home, transcript_path, written, expected,
):
    """Escape ends a turn with no Stop. The next prompt means every result of the last one is written."""
    located = {"transcript_path": str(transcript_path)}
    async with sidecar() as server, asyncio.timeout(TEST_LIMIT):
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        async with asyncio.TaskGroup() as group:
            request = group.create_task(server.hooks.post(HOOKS_PATH, json=_tool_hook("PermissionRequest", **located)))
            ask, = await _open_asks(server, 1)
            sent = await _answer(server, ask)
            await request
        assert (await server.hooks.post(HOOKS_PATH, json=_tool_hook("PostToolUse", tool_use_id="tool-use", **located))).json() == {}
        # A subagent's hook from the old prompt proves nothing about the main thread's results.
        helper = {**STOP, **located, "hook_event_name": "PreCompact", "trigger": "auto", "prompt_id": "next", "agent_id": "helper"}
        assert (await server.hooks.post(HOOKS_PATH, json=helper)).json() == {}
        await _open_asks(server, 1)
        if written:
            _write_transcript(transcript_path, _transcript_lines(
                decision="allow", source="hook", at=sent, attachment_at=sent + timedelta(milliseconds=40)))
        prompt = {**STOP, **located, "hook_event_name": "UserPromptSubmit", "prompt": "go on", "prompt_id": "next"}
        assert (await server.hooks.post(HOOKS_PATH, json=prompt)).json() == {}
        assert await _open_asks(server, 0) == []
    assert _asks(factory_home) == [expected]


async def test_a_subagents_report_cannot_take_a_main_thread_answer(sidecar, factory_home, transcript_path):
    located = {"transcript_path": str(transcript_path)}
    async with sidecar() as server, asyncio.timeout(TEST_LIMIT):
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        async with asyncio.TaskGroup() as group:
            request = group.create_task(server.hooks.post(HOOKS_PATH, json=_tool_hook("PermissionRequest", **located)))
            ask, = await _open_asks(server, 1)
            sent = await _answer(server, ask)
            await request
        helper = _tool_hook("PostToolUse", tool_use_id="tool-helper", agent_id="helper", **located)
        assert (await server.hooks.post(HOOKS_PATH, json=helper)).json() == {}
        await _open_asks(server, 1)
        assert (await server.hooks.post(HOOKS_PATH, json=_tool_hook("PostToolUse", tool_use_id="tool-use", **located))).json() == {}
        _write_transcript(transcript_path, _transcript_lines(
            decision="allow", source="hook", at=sent, attachment_at=sent + timedelta(milliseconds=40)))
        assert (await server.hooks.post(HOOKS_PATH, json={**STOP, **located, "prompt_id": "prompt"})).json() == {}
        assert await _open_asks(server, 0) == []
    assert _asks(factory_home) == [("make test", "answered", "allow_once")]


async def test_a_subagents_inbox_answer_stays_unconfirmed(sidecar, factory_home, tmp_path, monkeypatch):
    """A subagent's decision lands in its own transcript, so the conversation's file can't confirm it."""
    from cowork.factory import claude_permission_asks

    monkeypatch.setattr(claude_permission_asks, "CLAUDE_CODE_INBOX_ANSWERS_VERSION", "2.1.322")
    path = tmp_path / "claude" / "projects" / "-work" / "harness-id.jsonl"
    path.parent.mkdir(parents=True)
    located = {"transcript_path": str(path), "agent_id": "helper"}
    async with sidecar() as server, asyncio.timeout(TEST_LIMIT):
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        async with asyncio.TaskGroup() as group:
            request = group.create_task(server.hooks.post(HOOKS_PATH, json=_tool_hook("PermissionRequest", **located)))
            ask, = await _open_asks(server, 1)
            answer = await server.api.post(f"/api/v1/factory/asks/{ask['ask_id']}/answer", headers=WINDOW,
                                           json={"decision": "allow_once"})
            assert answer.status_code == 200
            await request
        lines = TRANSCRIPTS["hook"]("allow", datetime.fromisoformat(answer.json()["sent_at"]))
        path.write_text("".join(json.dumps(line) + "\n" for line in lines))
        completion = _tool_hook("PostToolUse", tool_use_id="tool-use", **located)
        assert (await server.hooks.post(HOOKS_PATH, json=completion)).json() == {}
        assert await _open_asks(server, 0) == []
    assert factory_home.rows(sql="SELECT state, decision FROM asks") == [("withdrawn", None)]


async def test_a_teammates_sent_answer_outlives_the_leads_next_prompt(sidecar, factory_home, transcript_path):
    """An in-process teammate's dialog outlives the lead's turns, so only the teammate's own hooks settle its answer."""
    located = {"transcript_path": str(transcript_path)}
    teammate = {"agent_id": "aworker-1", "agent_type": "worker"}
    async with sidecar() as server, asyncio.timeout(TEST_LIMIT):
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        async with asyncio.TaskGroup() as group:
            request = group.create_task(server.hooks.post(HOOKS_PATH, json=_tool_hook("PermissionRequest", **located, **teammate)))
            ask, = await _open_asks(server, 1)
            await _answer(server, ask)
            await request
        prompt = {**STOP, **located, "hook_event_name": "UserPromptSubmit", "prompt": "go on", "prompt_id": "next"}
        assert (await server.hooks.post(HOOKS_PATH, json=prompt)).json() == {}
        await _open_asks(server, 1)
        done = {**STOP, **located, **teammate, "hook_event_name": "SubagentStop", "prompt_id": "next"}
        assert (await server.hooks.post(HOOKS_PATH, json=done)).json() == {}
        assert await _open_asks(server, 0) == []
    assert factory_home.rows(sql="SELECT state, decision FROM asks") == [("withdrawn", None)]


def _opened(ask):
    return datetime.fromisoformat(ask["opened_at"])


async def test_an_earlier_run_of_a_denied_command_cannot_settle_its_card(sidecar, factory_home, transcript_path):
    """The terminal answered the command's first dialog, and the Inbox denies its second. Another tool reports while
    Claude Code still holds the denial's lines, so the card waits for them and then ends as the user's denial."""
    located = {"transcript_path": str(transcript_path)}
    async with sidecar() as server, asyncio.timeout(TEST_LIMIT):
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        async with asyncio.TaskGroup() as group:
            first_request = group.create_task(server.hooks.post(HOOKS_PATH, json=_tool_hook("PermissionRequest", **located)))
            first, = await _open_asks(server, 1)
            ran = _tool_hook("PostToolUse", tool_use_id="tool-first", **located)
            assert (await server.hooks.post(HOOKS_PATH, json=ran)).json() == {}
            assert (await first_request).json() == {}
            await _open_asks(server, 0)
            between = datetime.now(UTC)
            second_request = group.create_task(server.hooks.post(HOOKS_PATH, json=_tool_hook("PermissionRequest", **located)))
            second, = await _open_asks(server, 1)
            sent = await _answer(server, second, "deny")
            await second_request
        earlier = _transcript_lines(decision="allow", source="user_temporary", tool_id="tool-first",
                                    used_at=_opened(first) - timedelta(milliseconds=300), at=between - timedelta(milliseconds=1))
        denied = _transcript_lines(decision="deny", source="hook", at=sent, attachment_at=sent + timedelta(milliseconds=40),
                                   used_at=between)
        _write_transcript(transcript_path, earlier, denied[:1])
        other = _tool_hook("PostToolUse", tool_use_id="tool-lint", tool_input={"command": "make lint"}, **located)
        assert (await server.hooks.post(HOOKS_PATH, json=other)).json() == {}
        waiting, = await _open_asks(server, 1)
        assert waiting["ask_id"] == second["ask_id"]
        _write_transcript(transcript_path, earlier, denied)
        assert (await server.hooks.post(HOOKS_PATH, json={**STOP, **located, "prompt_id": "prompt"})).json() == {}
        assert await _open_asks(server, 0) == []
    assert _asks(factory_home) == [("make test", "answered_in_tab", None), ("make test", "answered", "deny")]


async def test_a_later_run_of_a_denied_command_cannot_take_its_card(sidecar, factory_home, transcript_path):
    """After the Inbox denial applied, the agent runs the same command again with no dialog, because a rule or
    the mode now allows it. That run's report isn't the denied call's."""
    located = {"transcript_path": str(transcript_path)}
    async with sidecar() as server, asyncio.timeout(TEST_LIMIT):
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        async with asyncio.TaskGroup() as group:
            request = group.create_task(server.hooks.post(HOOKS_PATH, json=_tool_hook("PermissionRequest", **located)))
            ask, = await _open_asks(server, 1)
            sent = await _answer(server, ask, "deny")
            await request
        rerun_at = sent + timedelta(milliseconds=500)
        _write_transcript(transcript_path, _transcript_lines(
            decision="deny", source="hook", at=sent, attachment_at=sent + timedelta(milliseconds=40),
        ), _transcript_lines(decision="allow", source="config", tool_id="tool-rerun", used_at=rerun_at,
                             at=rerun_at + timedelta(seconds=1)))
        rerun = _tool_hook("PostToolUse", tool_use_id="tool-rerun", **located)
        assert (await server.hooks.post(HOOKS_PATH, json=rerun)).json() == {}
        assert await _open_asks(server, 0) == []
    assert _asks(factory_home) == [("make test", "answered", "deny")]


async def test_a_subagents_answer_closing_first_leaves_the_main_threads_answer_watched(
    sidecar, factory_home, transcript_path,
):
    """Two answers wait in one conversation. The subagent's closes first, and the main thread's still settles
    at a later hook that changes no ask, which comes in only while the conversation has an answer to watch."""
    located = {"transcript_path": str(transcript_path)}
    async with sidecar() as server, asyncio.timeout(TEST_LIMIT):
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        async with asyncio.TaskGroup() as group:
            main_request = group.create_task(server.hooks.post(HOOKS_PATH, json=_tool_hook("PermissionRequest", **located)))
            main, = await _open_asks(server, 1)
            sent = await _answer(server, main)
            await main_request
        assert (await server.hooks.post(HOOKS_PATH, json=_tool_hook("PostToolUse", tool_use_id="tool-use", **located))).json() == {}
        await _open_asks(server, 1)
        helper_fields = {**located, "tool_input": {"command": "make lint"}, "agent_id": "helper"}
        async with asyncio.TaskGroup() as group:
            helper_request = group.create_task(server.hooks.post(HOOKS_PATH, json=_tool_hook("PermissionRequest", **helper_fields)))
            asks = await _open_asks(server, 2)
            helper = next(ask for ask in asks if ask["ask_id"] != main["ask_id"])
            await _answer(server, helper)
            await helper_request
        helper_ran = _tool_hook("PostToolUse", tool_use_id="tool-helper", **helper_fields)
        assert (await server.hooks.post(HOOKS_PATH, json=helper_ran)).json() == {}
        await _open_asks(server, 1)
        _write_transcript(transcript_path, _transcript_lines(
            decision="allow", source="hook", at=sent, attachment_at=sent + timedelta(milliseconds=40)))
        compact = {**STOP, **located, "hook_event_name": "PreCompact", "trigger": "auto", "prompt_id": "prompt"}
        assert (await server.hooks.post(HOOKS_PATH, json=compact)).json() == {}
        assert await _open_asks(server, 0) == []
    assert _asks(factory_home) == [("make test", "answered", "allow_once"), ("make lint", "withdrawn", None)]


@pytest.mark.parametrize(("decision", "lines"), [("allow_once", "allow"), ("deny", "deny")])
async def test_a_prompt_typed_while_the_turn_runs_leaves_a_sent_answer_waiting(
    sidecar, factory_home, transcript_path, decision, lines,
):
    """A prompt typed while the turn runs carries the turn's prompt ID, and Claude Code hasn't written the
    tool's result yet, so the card waits for the transcript."""
    located = {"transcript_path": str(transcript_path)}
    async with sidecar() as server, asyncio.timeout(TEST_LIMIT):
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        async with asyncio.TaskGroup() as group:
            request = group.create_task(server.hooks.post(HOOKS_PATH, json=_tool_hook("PermissionRequest", **located)))
            ask, = await _open_asks(server, 1)
            sent = await _answer(server, ask, decision)
            await request
        _opened_earlier(factory_home=factory_home, seconds=DIALOG_PROMPT_GRACE_SECONDS)
        typed = {**STOP, **located, "hook_event_name": "UserPromptSubmit", "prompt": "also run lint", "prompt_id": "prompt"}
        assert (await server.hooks.post(HOOKS_PATH, json=typed)).json() == {}
        waiting, = await _open_asks(server, 1)
        assert waiting["sent_at"]
        if decision != "deny":
            ran = _tool_hook("PostToolUse", tool_use_id="tool-use", **located)
            assert (await server.hooks.post(HOOKS_PATH, json=ran)).json() == {}
        _write_transcript(transcript_path, _transcript_lines(
            decision=lines, source="hook", at=sent, attachment_at=sent + timedelta(milliseconds=40)))
        assert (await server.hooks.post(HOOKS_PATH, json={**STOP, **located, "prompt_id": "prompt"})).json() == {}
        assert await _open_asks(server, 0) == []
    assert _asks(factory_home) == [("make test", "answered", decision)]


async def test_an_esc_on_a_sent_denials_dialog_marks_it_interrupted(sidecar, factory_home, transcript_path):
    """The user's Esc rejects the dialog beside a sent deny. The card is the tab's, and no key in the tab answered it."""
    located = {"transcript_path": str(transcript_path)}
    async with sidecar() as server, asyncio.timeout(TEST_LIMIT):
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        async with asyncio.TaskGroup() as group:
            request = group.create_task(server.hooks.post(HOOKS_PATH, json=_tool_hook("PermissionRequest", **located)))
            ask, = await _open_asks(server, 1)
            sent = await _answer(server, ask, "deny")
            await request
        _write_transcript(transcript_path, _transcript_lines(decision="deny", source=None, at=sent, denial="user-rejected"))
        interrupt = {**STOP, **located, "hook_event_name": "Interrupt", "reason": "permission_denied", "source": "user",
                     "via": "terminal", "prompt_id": "prompt"}
        assert (await server.hooks.post(HOOKS_PATH, json=interrupt)).json() == {}
        assert await _open_asks(server, 0) == []
    assert factory_home.rows(sql="SELECT state, json_extract(hook_match, '$.interrupted') FROM asks") == [
        ("answered_in_tab", 1),
    ]


@pytest.mark.parametrize(("source", "settled"), [("system", ("answered", "deny")), ("user", ("answered_in_tab", None))])
async def test_a_sent_plain_deny_stops_the_agent_and_its_own_interrupt_settles_the_card(
    sidecar, factory_home, transcript_path, source, settled,
):
    """A Deny with no note stops the agent, as the terminal's No does. Claude Code 2.1.348 then writes the same lines
    as for its own No, with no hook decision, and pins the Interrupt on ``system`` where the tab's Esc pins ``user``."""
    located = {"transcript_path": str(transcript_path)}
    async with sidecar() as server, asyncio.timeout(TEST_LIMIT):
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        async with asyncio.TaskGroup() as group:
            request = group.create_task(server.hooks.post(HOOKS_PATH, json=_tool_hook("PermissionRequest", **located)))
            ask, = await _open_asks(server, 1)
            sent = await _answer(server, ask, "deny")
            answered = await request
        assert answered.json()["hookSpecificOutput"]["decision"] == {"behavior": "deny", "interrupt": True}
        _write_transcript(transcript_path, _transcript_lines(decision="deny", source=None, at=sent, denial="user-rejected"))
        interrupt = {**STOP, **located, "hook_event_name": "Interrupt", "reason": "permission_denied", "source": source,
                     "prompt_id": "prompt", **({"via": "terminal"} if source == "user" else {})}
        assert (await server.hooks.post(HOOKS_PATH, json=interrupt)).json() == {}
        assert await _open_asks(server, 0) == []
    assert factory_home.rows(sql="SELECT state, decision FROM asks") == [settled]


@pytest.mark.parametrize(("answer", "fields"), [
    ({"decision": "deny", "note": "Run the unit tests only."}, {}),
    ({"decision": "deny"}, {"agent_id": "a1"}),
])
async def test_a_stop_pinned_on_system_is_not_the_stop_of_a_deny_that_lets_the_agent_go_on(
    sidecar, factory_home, transcript_path, answer, fields,
):
    """A Deny with a note, and a subagent's Deny, let the agent go on, so neither stops it. A stop that Claude Code
    pins on ``system`` after one is not that Deny's own, so it doesn't confirm the card's answer."""
    located = {"transcript_path": str(transcript_path)}
    async with sidecar() as server, asyncio.timeout(TEST_LIMIT):
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        async with asyncio.TaskGroup() as group:
            request = group.create_task(server.hooks.post(HOOKS_PATH, json=_tool_hook("PermissionRequest", **located, **fields)))
            ask, = await _open_asks(server, 1)
            response = await server.api.post(f"/api/v1/factory/asks/{ask['ask_id']}/answer", headers=WINDOW, json=answer)
            assert response.status_code == 200, response.text
            sent = datetime.fromisoformat(response.json()["sent_at"])
            answered = await request
        assert "interrupt" not in answered.json()["hookSpecificOutput"]["decision"]
        written = transcript_path
        if fields:
            # A subagent's calls are in its own file (claude_transcript.subagent_transcript).
            written = transcript_path.with_suffix("") / "subagents" / f"agent-{fields['agent_id']}.jsonl"
            written.parent.mkdir(parents=True)
        _write_transcript(written, _transcript_lines(decision="deny", source=None, at=sent, denial="user-rejected",
                                                     sidechain=bool(fields)))
        interrupt = {**STOP, **located, **fields, "hook_event_name": "Interrupt", "reason": "permission_denied",
                     "source": "system", "prompt_id": "prompt"}
        assert (await server.hooks.post(HOOKS_PATH, json=interrupt)).json() == {}
    assert factory_home.rows(sql="SELECT state, decision FROM asks") == [("answered_in_tab", None)]


async def test_a_delivered_answer_ends_the_agents_wait_before_its_card_settles(sidecar, factory_home, transcript_path):
    """The agent works again once Claude Code has the answer, while its card waits for the transcript (Agents §2.2)."""
    located = {"transcript_path": str(transcript_path)}
    redirects = f"/api/v1/factory/sessions/{SESSION}/redirects"

    def state():
        (projected,), = factory_home.rows(sql="SELECT json_extract(projection, '$.state') FROM factory_session_rows")
        return projected

    async def counts(at):
        response = await server.api.post(redirects, headers=WINDOW, json={"at": _stamp(at)})
        assert response.status_code == 200, response.text
        return response.json()["recorded"]

    async with sidecar() as server, asyncio.timeout(TEST_LIMIT):
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        prompt = {**STOP, **located, "hook_event_name": "UserPromptSubmit", "prompt": "run it", "prompt_id": "prompt"}
        assert (await server.hooks.post(HOOKS_PATH, json=prompt)).json() == {}
        async with asyncio.TaskGroup() as group:
            request = group.create_task(server.hooks.post(HOOKS_PATH, json=_tool_hook("PermissionRequest", **located)))
            ask, = await _open_asks(server, 1)
            assert state() == "needs_you"
            assert not await counts(datetime.now(UTC))
            sent = await _answer(server, ask)
            await request
        assert state() == "working"
        assert (await server.hooks.post(HOOKS_PATH, json=_tool_hook("PostToolUse", tool_use_id="tool-use", **located))).json() == {}
        await _open_asks(server, 1)
        assert state() == "working"
        assert await counts(sent + timedelta(milliseconds=1))
    assert factory_home.rows(sql="""SELECT json_extract(data, '$.decision') FROM factory_events
                                    WHERE kind = 'ask.sent'""") == [("allow_once",)]
    # The turn's timing stops counting the wait at the send, too.
    (resolved,), = factory_home.rows(sql="SELECT resolved_at FROM factory_measurement_ask_windows")
    assert datetime.fromisoformat(resolved).replace(tzinfo=UTC) == sent


@pytest.mark.parametrize("settle", ["Stop", "UserPromptSubmit"])
async def test_an_answer_settled_at_a_later_hook_counts_in_the_turn_it_was_sent(
    sidecar, factory_home, transcript_path, settle,
):
    """Stop stores the turn's end, and the next prompt the next turn's start, before either settles the answer."""
    located = {"transcript_path": str(transcript_path)}
    async with sidecar() as server, asyncio.timeout(TEST_LIMIT):
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        prompt = {**STOP, **located, "hook_event_name": "UserPromptSubmit", "prompt": "run it", "prompt_id": "prompt"}
        assert (await server.hooks.post(HOOKS_PATH, json=prompt)).json() == {}
        async with asyncio.TaskGroup() as group:
            request = group.create_task(server.hooks.post(HOOKS_PATH, json=_tool_hook("PermissionRequest", **located)))
            ask, = await _open_asks(server, 1)
            sent = await _answer(server, ask)
            await request
        assert (await server.hooks.post(HOOKS_PATH, json=_tool_hook("PostToolUse", tool_use_id="tool-use", **located))).json() == {}
        await _open_asks(server, 1)
        _write_transcript(transcript_path, _transcript_lines(
            decision="allow", source="hook", at=sent, attachment_at=sent + timedelta(milliseconds=40)))
        if settle == "Stop":
            last = {**STOP, **located, "prompt_id": "prompt"}
        else:
            last = {**STOP, **located, "hook_event_name": "UserPromptSubmit", "prompt": "go on", "prompt_id": "next"}
        assert (await server.hooks.post(HOOKS_PATH, json=last)).json() == {}
        assert await _open_asks(server, 0) == []
    turn, = factory_home.rows(sql="SELECT json_extract(data, '$.turn_index') FROM factory_events WHERE kind = 'turn.started' LIMIT 1")
    (answered_at,), = factory_home.rows(sql="SELECT answered_at FROM asks")
    assert datetime.fromisoformat(answered_at).replace(tzinfo=UTC) == sent
    assert factory_home.rows(sql="SELECT kind, turn_index FROM factory_intervention_records") == [("approval", turn[0])]
    assert factory_home.rows(sql="""SELECT count(*) FROM factory_intervention_records
                                    WHERE at = (SELECT answered_at FROM asks)""") == [(1,)]


@pytest.mark.parametrize(("decision", "report"), [("deny", "Stop"), ("allow_once", "PostToolUse")])
async def test_a_restart_leaves_a_sent_answer_for_its_transcript(sidecar, factory_home, transcript_path, decision, report):
    """Cowork restarts after Claude Code took the Inbox answer and before the conversation's next hook."""
    from cowork.factory.ask_broker import get_ask_broker

    located = {"transcript_path": str(transcript_path)}
    async with sidecar() as server, asyncio.timeout(TEST_LIMIT):
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        async with asyncio.TaskGroup() as group:
            request = group.create_task(server.hooks.post(HOOKS_PATH, json=_tool_hook("PermissionRequest", **located)))
            ask, = await _open_asks(server, 1)
            sent = await _answer(server, ask, decision)
            await request
        await asyncio.to_thread(get_ask_broker(db_uri=factory_home.db_uri).recover)
        waiting, = await _open_asks(server, 1)
        assert waiting["sent_at"]
        _write_transcript(transcript_path, _transcript_lines(
            decision="deny" if decision == "deny" else "allow", source="hook", at=sent,
            attachment_at=sent + timedelta(milliseconds=40)))
        completion = ({**STOP, **located, "prompt_id": "prompt"} if report == "Stop"
                      else _tool_hook(report, tool_use_id="tool-use", **located))
        assert (await server.hooks.post(HOOKS_PATH, json=completion)).json() == {}
        assert await _open_asks(server, 0) == []
    assert _asks(factory_home) == [("make test", "answered", decision)]


@pytest.mark.parametrize(("payload", "kind"), [
    (_tool_hook("PermissionRequest"), "permission"),
    (_tool_hook("PermissionRequest", tool_name="AskUserQuestion", tool_input={}), "question"),
    (_tool_hook("PermissionRequest", tool_name="ExitPlanMode", tool_input={}), "plan_review"),
    *[(_tool_hook("PermissionRequest", tool_name=tool, tool_input={field: "/net/server"}),
       "permission") for tool, field in (("Read", "file_path"), ("Glob", "path"), ("Grep", "path"))],
    ({**STOP, "hook_event_name": "Notification", "notification_type": "permission_prompt",
      "message": "Native network prompt"}, "permission"),
    ({**STOP, "hook_event_name": "Elicitation", "mcp_server_name": "calendar",
      "message": "provide details", "mode": "url", "url": "https://example.test/private"}, "question"),
])
async def test_unverified_release_and_terminal_only_tools(sidecar, monkeypatch, payload, kind):
    from cowork.factory import claude_permission_asks

    if payload.get("tool_name") != "Bash":
        monkeypatch.setattr(claude_permission_asks, "CLAUDE_CODE_INBOX_ANSWERS_VERSION", "2.1.322")
    async with sidecar() as server, asyncio.timeout(TEST_LIMIT):
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        assert (await server.hooks.post(HOOKS_PATH, json=payload)).json() == {}
        ask, = await _open_asks(server, 1)
        assert (ask["kind"], ask["answerable_in"]) == (kind, ["tab"])
        if payload["hook_event_name"] == "Elicitation":
            assert "example.test" in ask["summary"] and "/private" not in ask["summary"]
        notice_kind = "elicitation_url_dialog" if payload["hook_event_name"] == "Elicitation" else "permission_prompt"
        notice = {**STOP, "hook_event_name": "Notification", "notification_type": notice_kind, "message": "wait"}
        assert (await server.hooks.post(HOOKS_PATH, json=notice)).json() == {}
        assert [item["ask_id"] for item in await _open_asks(server, 1)] == [ask["ask_id"]]
        assert (await server.hooks.post(HOOKS_PATH, json=STOP)).json() == {}
        assert await _open_asks(server, 0) == []


async def test_tool_report_settles_only_oldest_matching_ask_in_its_conversation(sidecar, factory_home):
    async with sidecar() as server, asyncio.timeout(TEST_LIMIT):
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        for _ in range(2):
            assert (await server.hooks.post(HOOKS_PATH, json=_tool_hook("PermissionRequest"))).json() == {}
        first, second = factory_home.rows(sql="SELECT ask_id FROM asks ORDER BY opened_seq")
        post = _tool_hook("PostToolUse", tool_use_id="completed")
        for changes in ({"session_id": "other"}, {"prompt_id": "other"}, {"tool_input": {"command": "make lint"}}):
            assert (await server.hooks.post(HOOKS_PATH, json={**post, "tool_use_id": str(changes), **changes})).json() == {}
            assert len(await _open_asks(server, 2)) == 2
        assert (await server.hooks.post(HOOKS_PATH, json=post)).json() == {}
        assert [row["ask_id"] for row in await _open_asks(server, 1)] == [second[0]]
    # A new receiver sees the previous tool-use id again after a restart.
    async with sidecar() as server, asyncio.timeout(TEST_LIMIT):
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        assert (await server.hooks.post(HOOKS_PATH, json=post)).json() == {}
        assert [row["ask_id"] for row in await _open_asks(server, 1)] == [second[0]]
        assert (await server.hooks.post(HOOKS_PATH, json={**post, "tool_use_id": "another"})).json() == {}
        assert await _open_asks(server, 0) == []
    assert factory_home.rows(sql="SELECT ask_id, state FROM asks ORDER BY opened_seq") == [
        (first[0], "answered_in_tab"), (second[0], "answered_in_tab"),
    ]


async def test_session_exit_withdraws_live_hold_without_recording_a_user_answer(sidecar, factory_home, monkeypatch):
    from cowork.factory import claude_permission_asks

    monkeypatch.setattr(claude_permission_asks, "CLAUDE_CODE_INBOX_ANSWERS_VERSION", "2.1.322")
    async with sidecar() as server, asyncio.timeout(TEST_LIMIT):
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        async with asyncio.TaskGroup() as group:
            request = group.create_task(server.hooks.post(HOOKS_PATH, json=_tool_hook("PermissionRequest")))
            await _open_asks(server, 1)
            end = {**STOP, "hook_event_name": "SessionEnd", "reason": "prompt_input_exit"}
            assert (await server.hooks.post(HOOKS_PATH, json=end)).json() == {}
            assert (await request).json() == {}
    assert factory_home.rows(sql="SELECT state, answered_in, decision FROM asks") == [("withdrawn", None, None)]
    assert factory_home.rows(sql="SELECT count(*) FROM factory_intervention_records WHERE ask_id IS NOT NULL") == [(0,)]


async def test_network_notification_stays_open_during_an_unrelated_tool(sidecar, factory_home):
    notice = {**STOP, "hook_event_name": "Notification", "notification_type": "permission_prompt", "message": "wait"}
    report = _tool_hook("PostToolUse", tool_use_id="unrelated", tool_name="Read", tool_input={"file_path": "/tmp/doc"})
    async with sidecar() as server:
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        assert (await server.hooks.post(HOOKS_PATH, json=notice)).json() == {}
        waiting, = await _open_asks(server, 1)
        assert (await server.hooks.post(HOOKS_PATH, json=report)).json() == {}
        assert [ask["ask_id"] for ask in await _open_asks(server, 1)] == [waiting["ask_id"]]
        assert (await server.hooks.post(HOOKS_PATH, json=STOP)).json() == {}
        await _open_asks(server, 0)
    assert factory_home.rows(sql="SELECT count(*) FROM factory_intervention_records WHERE ask_id IS NOT NULL") == [(0,)]


async def test_unmatched_report_stays_consumed_across_restart(sidecar, factory_home):
    report = _tool_hook("PostToolUse", tool_use_id="earlier-in-turn")
    async with sidecar() as server:
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        assert (await server.hooks.post(HOOKS_PATH, json=report)).json() == {}
        assert (await server.hooks.post(HOOKS_PATH, json=_tool_hook("PermissionRequest"))).json() == {}
        waiting, = await _open_asks(server, 1)
    async with sidecar() as server:
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        assert (await server.hooks.post(HOOKS_PATH, json=report)).json() == {}
        assert factory_home.rows(sql="SELECT count(*) FROM factory_events WHERE kind='tool.used'") == [(1,)]
        assert [ask["ask_id"] for ask in await _open_asks(server, 1)] == [waiting["ask_id"]]
        assert factory_home.rows(sql="SELECT count(*) FROM factory_intervention_records WHERE ask_id IS NOT NULL") == [(0,)]
        assert (await server.hooks.post(HOOKS_PATH, json={**report, "tool_use_id": "current"})).json() == {}
        await _open_asks(server, 0)


@pytest.mark.parametrize(("notice_kind", "detail", "summary"), [
    ("permission_prompt", _tool_hook("PermissionRequest"), "Bash"),
    ("elicitation_dialog", {**STOP, "prompt_id": "prompt", "hook_event_name": "Elicitation",
                            "mcp_server_name": "calendar", "message": "Choose", "elicitation_id": "form"}, "calendar"),
])
async def test_detail_enriches_one_notification_in_place(sidecar, factory_home, notice_kind, detail, summary):
    notice = {**STOP, "hook_event_name": "Notification", "notification_type": notice_kind, "message": "wait"}
    async with sidecar() as server:
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        assert (await server.hooks.post(HOOKS_PATH, json=notice)).json() == {}
        placeholder, = await _open_asks(server, 1)
        assert (await server.hooks.post(HOOKS_PATH, json=detail)).json() == {}
        enriched, = await _open_asks(server, 1)
        assert enriched["ask_id"] == placeholder["ask_id"]
        assert enriched["summary"] == summary
        assert factory_home.rows(sql="SELECT count(*) FROM factory_events WHERE kind='ask.opened'") == [(1,)]
        if notice_kind == "permission_prompt":
            assert enriched["grant"]["command"] == "make test"
            assert (await server.hooks.post(HOOKS_PATH, json=detail)).json() == {}
            await _open_asks(server, 2)
        else:
            assert (await server.hooks.post(HOOKS_PATH, json={**notice, "notification_type": "elicitation_response",
                                                              "elicitation_id": "form"})).json() == {}
            await _open_asks(server, 0)
    if notice_kind == "elicitation_dialog":
        async with sidecar() as server:
            assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
            assert (await server.hooks.post(HOOKS_PATH, json=detail)).json() == {}
            await _open_asks(server, 0)


@pytest.mark.parametrize("notice_first", [True, False])
async def test_network_permission_and_elicitation_keep_separate_cards(sidecar, notice_first):
    notice = {**STOP, "hook_event_name": "Notification", "notification_type": "permission_prompt", "message": "wait"}
    form = {**STOP, "hook_event_name": "Elicitation", "mcp_server_name": "calendar", "message": "Choose"}
    async with sidecar() as server:
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        for payload in ((notice, form) if notice_first else (form, notice)):
            assert (await server.hooks.post(HOOKS_PATH, json=payload)).json() == {}
        assert {ask["kind"] for ask in await _open_asks(server, 2)} == {"permission", "question"}


async def test_ambiguous_elicitation_response_leaves_both_forms_open(sidecar):
    form = {**STOP, "hook_event_name": "Elicitation", "message": "Choose"}
    answer = {**STOP, "hook_event_name": "Notification", "notification_type": "elicitation_response", "message": "done"}
    async with sidecar() as server:
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        for name in ("first", "second"):
            assert (await server.hooks.post(HOOKS_PATH, json={**form, "mcp_server_name": name, "prompt_id": name})).json() == {}
        assert (await server.hooks.post(HOOKS_PATH, json=answer)).json() == {}
        await _open_asks(server, 2)
        assert (await server.hooks.post(HOOKS_PATH, json={**answer, "prompt_id": "second"})).json() == {}
        remaining, = await _open_asks(server, 1)
        assert remaining["summary"] == "first"


async def test_elicitation_response_prefers_form_id_then_unique_unidentified_form_in_prompt(sidecar):
    form = {**STOP, "hook_event_name": "Elicitation", "message": "Choose", "prompt_id": "same"}
    answer = {**STOP, "hook_event_name": "Notification", "notification_type": "elicitation_response", "message": "done"}
    async with sidecar() as server:
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        for details in (
            {"mcp_server_name": "missing-id"},
            {"mcp_server_name": "exact", "elicitation_id": "known"},
            {"mcp_server_name": "elsewhere", "elicitation_id": "another", "prompt_id": "other"},
        ):
            assert (await server.hooks.post(HOOKS_PATH, json={**form, **details})).json() == {}
        assert (await server.hooks.post(HOOKS_PATH, json={**answer, "elicitation_id": "known", "prompt_id": "same"})).json() == {}
        assert {ask["summary"] for ask in await _open_asks(server, 2)} == {"missing-id", "elsewhere"}
        for details in ({"elicitation_id": "unmatched"}, {"elicitation_id": "another", "prompt_id": "same"}):
            assert (await server.hooks.post(HOOKS_PATH, json={**answer, **details})).json() == {}
            await _open_asks(server, 2)
        assert (await server.hooks.post(HOOKS_PATH, json={**answer, "elicitation_id": "late-id", "prompt_id": "same"})).json() == {}
        remaining, = await _open_asks(server, 1)
        assert remaining["summary"] == "elsewhere"
        assert (await server.hooks.post(HOOKS_PATH, json={**answer, "elicitation_id": "late-id", "prompt_id": "other"})).json() == {}
        assert [ask["ask_id"] for ask in await _open_asks(server, 1)] == [remaining["ask_id"]]


async def test_same_tool_input_without_a_prompt_id_stays_pending_until_turn_end(sidecar, factory_home):
    async with sidecar() as server:
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        permission = _tool_hook("PermissionRequest")
        del permission["prompt_id"]
        assert (await server.hooks.post(HOOKS_PATH, json=permission)).json() == {}
        waiting, = await _open_asks(server, 1)
        report = {**permission, "hook_event_name": "PostToolUse", "tool_use_id": "independent"}
        assert (await server.hooks.post(HOOKS_PATH, json=report)).json() == {}
        assert [ask["ask_id"] for ask in await _open_asks(server, 1)] == [waiting["ask_id"]]
        assert (await server.hooks.post(HOOKS_PATH, json=STOP)).json() == {}
        await _open_asks(server, 0)
    assert factory_home.rows(sql="SELECT count(*) FROM factory_intervention_records WHERE ask_id IS NOT NULL") == [(0,)]


async def test_same_form_response_cannot_settle_a_later_form_in_its_prompt(sidecar):
    form = {**STOP, "hook_event_name": "Elicitation", "message": "Choose", "prompt_id": "shared"}
    response = {**STOP, "hook_event_name": "Notification", "message": "done", "notification_type": "elicitation_response",
                "prompt_id": "shared", "elicitation_id": "first-response"}
    async with sidecar() as server:
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        assert (await server.hooks.post(HOOKS_PATH, json={**form, "mcp_server_name": "one"})).json() == {}
        assert (await server.hooks.post(HOOKS_PATH, json=response)).json() == {}
        await _open_asks(server, 0)
        assert (await server.hooks.post(HOOKS_PATH, json={**form, "mcp_server_name": "two"})).json() == {}
        assert (await server.hooks.post(HOOKS_PATH, json=response)).json() == {}
        waiting, = await _open_asks(server, 1)
    async with sidecar() as server:
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        assert (await server.hooks.post(HOOKS_PATH, json=response)).json() == {}
        assert [ask["ask_id"] for ask in await _open_asks(server, 1)] == [waiting["ask_id"]]
        assert (await server.hooks.post(HOOKS_PATH, json={**response, "elicitation_id": "second-response"})).json() == {}
        await _open_asks(server, 0)


@pytest.mark.parametrize("command", [
    "cli --access-token {value}",
    "redis-cli -a {value} PING",
    "redis-cli AUTH {value}",
    "curl --user demo:{value} https://example.test",
    "curl -u demo:{value} https://example.test",
    "git fetch https://demo:{value}@example.test/repo",
])
async def test_credential_argument_is_absent_from_permission_storage(sidecar, factory_home, monkeypatch, command):
    from cowork.factory import claude_permission_asks

    monkeypatch.setattr(claude_permission_asks, "CLAUDE_CODE_INBOX_ANSWERS_VERSION", "2.1.322")
    fixture_value = "example-test-value-4520"
    request = _tool_hook("PermissionRequest", tool_input={"command": command.format(value=fixture_value)})
    async with sidecar() as server, asyncio.timeout(TEST_LIMIT):
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        assert (await server.hooks.post(HOOKS_PATH, json=request)).json() == {}
        ask, = await _open_asks(server, 1)
        assert ask["answerable_in"] == ["tab"]
        snapshot = await server.api.get("/api/v1/factory/state", headers=BEARER)
        assert fixture_value not in snapshot.text
    assert fixture_value not in str(factory_home.rows(sql="SELECT grant FROM asks"))
    assert fixture_value not in str(factory_home.rows(sql="SELECT data FROM factory_events WHERE kind='ask.opened'"))


async def test_normal_observational_hook_commits_without_ask_queries(sidecar, factory_home, monkeypatch):
    from cowork.factory import claude_permission_asks

    def unexpected_database_access(*_, **__):
        pytest.fail("A hook with no outstanding denial reached the permission database")

    async with sidecar() as server:
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        monkeypatch.setattr(claude_permission_asks, "_observe_hook", unexpected_database_access)
        # A prompt and Claude Code's idle reminder both settle dialogs before them, so a compaction stands in here.
        hook = {**STOP, "hook_event_name": "PreCompact", "trigger": "auto"}
        assert (await server.hooks.post(HOOKS_PATH, json=hook)).json() == {}
        assert factory_home.rows(sql="SELECT count(*) FROM factory_events WHERE kind='compacted'") == [(1,)]


TEAMMATE = {"agent_id": "aworker-1", "agent_type": "worker"}


#: A prompt whose relay started the moment its dialog opened: inside the grace however slowly the test runs.
AT_OPENING = "at_opening"


def _relayed_at_opening(body: dict, *, factory_home) -> dict:
    """``body`` relayed with its shim started when the one open ask's dialog opened.

    Without a start the sidecar counts the grace to the hook's receipt, so on a slow runner the prompt could
    land past the grace and close the dialog the case means to leave open."""
    (opened_at,), = factory_home.rows(sql="SELECT opened_at FROM asks WHERE state='open'")
    # SQLite gives back the stored text; Postgres a datetime. Both are UTC.
    started = opened_at if isinstance(opened_at, datetime) else datetime.fromisoformat(opened_at)
    if started.tzinfo is None:
        started = started.replace(tzinfo=UTC)
    return {**body, "started_at": started.isoformat()}


def _relayed(body: dict, *, lead: float | None) -> dict:
    """``body`` as desktop main's relay posts it, its shim started ``lead``
    seconds before the sidecar receives it; with no ``lead``, no start."""
    if lead is None:
        return body
    return {**body, "started_at": (datetime.now(UTC) - timedelta(seconds=lead)).isoformat()}


@pytest.mark.parametrize(("dialog_agent", "prompt_agent", "on_screen", "relay_lead", "closes"), [
    (False, False, DIALOG_PROMPT_GRACE_SECONDS, None, True),
    (False, False, 0, AT_OPENING, False),
    (True, False, DIALOG_PROMPT_GRACE_SECONDS, None, False),
    (False, True, DIALOG_PROMPT_GRACE_SECONDS, None, False),
    (False, False, DIALOG_PROMPT_GRACE_SECONDS + 1, DIALOG_PROMPT_GRACE_SECONDS + 2, False),
], ids=["own", "own-within-grace", "teammate", "agents-prompt", "relayed-late"])
async def test_a_later_prompt_closes_a_permission_dialog_of_the_writers_own_no_hook_closed(
    sidecar, factory_home, dialog_agent, prompt_agent, on_screen, relay_lead, closes,
):
    """No prompt can be submitted while the writer's own dialog has focus,
    so its next prompt closes the dialog's ask as answered in the tab. A
    prompt that came within the grace after the dialog opened leaves it
    open. So does any prompt for a teammate's dialog, whose
    PermissionRequest names its agent: a task notification's prompt, which
    UserPromptSubmit can't tell from the user's, can start the writer's turn
    while that dialog has focus. A prompt that names an agent starts that
    agent's turn, not the writer's, so it leaves the writer's dialog open.
    The grace counts from the prompt's relay start, which Claude Code runs
    at the Enter, so a prompt entered before the dialog opened leaves it
    open even when its hook arrives well after the dialog's."""
    agent = TEAMMATE if dialog_agent else {}
    async with sidecar() as server:
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        assert (await server.hooks.post(HOOKS_PATH, json=_tool_hook("PermissionRequest", **agent))).json() == {}
        await _open_asks(server, 1)
        _opened_earlier(factory_home=factory_home, seconds=on_screen)
        prompt = {**STOP, "hook_event_name": "UserPromptSubmit", "prompt": "Never mind.", "prompt_id": "next",
                  **(TEAMMATE if prompt_agent else {})}
        relayed = _relayed_at_opening(prompt, factory_home=factory_home) if relay_lead == AT_OPENING else _relayed(
            prompt, lead=relay_lead)
        assert (await server.hooks.post(HOOKS_PATH, json=relayed)).json() == {}
        await _open_asks(server, 0 if closes else 1)
    assert factory_home.rows(sql="SELECT state, answered_in FROM asks") == [
        ("answered_in_tab", "tab") if closes else ("open", None),
    ]


@pytest.mark.parametrize(("relay_lead", "closes"), [
    (None, True), (DIALOG_PROMPT_GRACE_SECONDS + 2, False),
], ids=["on-time", "relayed-late"])
async def test_the_idle_reminder_closes_a_pane_teammates_dialog_opened_the_grace_before_its_relay_started(
    sidecar, factory_home, relay_lead, closes,
):
    """Claude Code sends its idle reminder only while no dialog is on
    screen, so a reminder whose relay started the grace after a pane
    teammate's dialog opened closes it. One whose relay started before the
    dialog opened says nothing about it, though its hook arrives well after
    the dialog's."""
    worker = {**STOP, "hook_event_name": "Notification", "notification_type": "worker_permission_prompt",
              "message": "tester needs permission for Bash", "prompt_id": "prompt"}
    idle = {**STOP, "hook_event_name": "Notification", "notification_type": "idle_prompt",
            "message": "Claude is waiting for your input"}
    async with sidecar() as server:
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        assert (await server.hooks.post(HOOKS_PATH, json=worker)).json() == {}
        await _open_asks(server, 1)
        _opened_earlier(factory_home=factory_home, seconds=DIALOG_PROMPT_GRACE_SECONDS + 1)
        assert (await server.hooks.post(HOOKS_PATH, json=_relayed(idle, lead=relay_lead))).json() == {}
        await _open_asks(server, 0 if closes else 1)
    assert factory_home.rows(sql="SELECT state, answered_in FROM asks") == [
        ("answered_in_tab", "tab") if closes else ("open", None),
    ]


@pytest.mark.parametrize("reason", ["permission_denied", "stop"])
async def test_an_interrupt_ends_the_turn_and_closes_its_permission_dialog(sidecar, factory_home, reason):
    """Claude Code fires Interrupt, and no Stop, when the user's Esc or
    Ctrl+C stops the turn, as when Esc rejects a dialog's tool."""
    async with sidecar() as server:
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        prompt = {**STOP, "hook_event_name": "UserPromptSubmit", "prompt": "Run the tests.", "prompt_id": "prompt"}
        assert (await server.hooks.post(HOOKS_PATH, json=prompt)).json() == {}
        assert (await server.hooks.post(HOOKS_PATH, json=_tool_hook("PermissionRequest"))).json() == {}
        await _open_asks(server, 1)
        interrupt = {**STOP, "hook_event_name": "Interrupt", "reason": reason, "source": "user", "via": "terminal",
                     "prompt_id": "prompt"}
        assert (await server.hooks.post(HOOKS_PATH, json=interrupt)).json() == {}
        await _open_asks(server, 0)
    assert factory_home.rows(sql="SELECT state, answered_in FROM asks") == [("answered_in_tab", "tab")]
    ended = factory_home.rows(sql="SELECT source, data FROM factory_events WHERE kind='turn.ended'")
    assert [(source, json.loads(data)["reason"]) for source, data in ended] == [("hook", "interrupt")]


@pytest.mark.parametrize("end", ["Stop", "SessionEnd"])
async def test_enriched_question_receipt_replays_its_final_label(sidecar, factory_home, end):
    notice = {**STOP, "hook_event_name": "Notification", "notification_type": "permission_prompt", "message": "wait"}
    async with sidecar() as server:
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        for body in (notice, _tool_hook("PermissionRequest", tool_name="AskUserQuestion", tool_input={}),
                     {**STOP, "hook_event_name": end, "reason": "clear"}):
            assert (await server.hooks.post(HOOKS_PATH, json=body)).json() == {}
    opened, closed = factory_home.rows(
        sql="SELECT seq, data FROM factory_events WHERE kind LIKE 'ask.%' ORDER BY seq"
    )
    opening, closure = json.loads(opened[1]), json.loads(closed[1])
    assert opening["kind"] == "permission" and closure["opened_seq"] == opened[0]
    assert (closure["display_kind"], closure["display_summary"]) == ("question", "AskUserQuestion")
    assert "grant" not in closure and "questions" not in closure


async def test_a_notification_that_opened_its_card_first_keeps_a_terminal_card_after_the_tool_finishes(sidecar):
    """A generic notification that finds no card open may stand for a dialog
    no hook reports, as a sandbox network prompt. The PermissionRequest after
    it takes its card over, so one Terminal card survives that tool's report."""
    notice = {**STOP, "hook_event_name": "Notification", "notification_type": "permission_prompt", "message": "Waiting"}
    permission = _tool_hook("PermissionRequest")
    async with sidecar() as server:
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        for body in (notice, permission):
            assert (await server.hooks.post(HOOKS_PATH, json=body)).json() == {}
        detailed, = await _open_asks(server, 1)
        assert detailed["grant"]["command"] == "make test"
        assert (await server.hooks.post(HOOKS_PATH, json=_tool_hook("PostToolUse", tool_use_id="completed"))).json() == {}
        pending, = await _open_asks(server, 1)
        assert pending["ask_id"] != detailed["ask_id"] and pending["answerable_in"] == ["tab"] and pending["grant"] is None
        assert (await server.hooks.post(HOOKS_PATH, json=STOP)).json() == {}
        await _open_asks(server, 0)


# Build's hooks in a live Claude Code 2.1.337 run (ENG-4809's first AC1 sample, factory_events 110 to 119): a Bash
# PermissionRequest, Claude Code's permission_prompt reminder about 6 s after its dialog opened, the Terminal's
# "1. Yes" 95 s after the request, the tool's report, and the Stop 1 s later.
_LIVE_TURN = {"session_id": "c186bafe-15d2-4caf-9bd2-db4063be188f", "prompt_id": "641c4500-4128-45c1-8ca4-332568ab6c4d"}
_LIVE_CALL = {**_LIVE_TURN, "tool_name": "Bash", "tool_input": {"command": "touch probe.txt"}}


def _writer_answer(factory_home):
    """What the writer's Agents row answers a queued send, as the send queue's release reads it."""
    from cowork.factory.session_state import SessionProjection
    from cowork.factory.tray import writer_answer

    (projection,), = factory_home.rows(sql=f"SELECT projection FROM factory_session_rows WHERE session_id = '{SESSION}'")
    return writer_answer(
        projection=SessionProjection.model_validate_json(projection), terminal_running=True, now=datetime.now(UTC),
    )


@pytest.mark.parametrize("inbox_answers", [True, False], ids=["inbox-answerable", "terminal-only"])
async def test_a_dialogs_own_reminder_leaves_no_card_once_its_tool_reports(
    sidecar, factory_home, monkeypatch, inbox_answers,
):
    """Claude Code reminds the user of the permission dialog on screen with a
    ``permission_prompt`` notification about 6 s after it opens, so a
    reminder that finds the writer's own dialog open is that dialog's, as
    desktop main reads it. Once the Terminal's answer lets the tool run, its
    report closes the card and opens no generic one, which would hold a
    queued send as ``needs_you`` until the turn ends."""
    from cowork.factory import claude_permission_asks

    if inbox_answers:
        monkeypatch.setattr(claude_permission_asks, "CLAUDE_CODE_INBOX_ANSWERS_VERSION", "2.1.322")
    prompt = {**_LIVE_TURN, "hook_event_name": "UserPromptSubmit", "prompt": "Run touch probe.txt with Bash. Reply in one line."}
    reminder = {**_LIVE_TURN, "hook_event_name": "Notification", "notification_type": "permission_prompt",
                "message": "Claude needs your permission to use Bash"}
    report = {**_LIVE_CALL, "hook_event_name": "PostToolUse", "tool_use_id": "toolu_01NL4g2mmPTePHfrgGiCQDSS",
              "tool_response": {"stdout": "", "stderr": "", "interrupted": False, "isImage": False, "noOutputExpected": True}}
    stop = {**_LIVE_TURN, "hook_event_name": "Stop", "last_assistant_message": "Ran `touch probe.txt` and it succeeded with no output."}
    async with sidecar() as server, asyncio.timeout(TEST_LIMIT):
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        assert (await server.hooks.post(HOOKS_PATH, json=prompt)).json() == {}
        async with asyncio.TaskGroup() as group:
            request = group.create_task(server.hooks.post(HOOKS_PATH, json={**_LIVE_CALL, "hook_event_name": "PermissionRequest"}))
            answerable = ["inbox", "tab"] if inbox_answers else ["tab"]
            while not (await _open_asks(server, 1))[0]["answerable_in"] == answerable:
                await asyncio.sleep(0.01)
            assert (await server.hooks.post(HOOKS_PATH, json=reminder)).json() == {}
            assert _writer_answer(factory_home) == "needs_you"
            # The Terminal's answer let the tool run. Its report ends a held request with no decision.
            assert (await server.hooks.post(HOOKS_PATH, json=report)).json() == {}
            assert (await request).json() == {}
        assert factory_home.rows(sql="SELECT summary, state FROM asks ORDER BY opened_seq") == [("Bash", "answered_in_tab")]
        assert await _open_asks(server, 0) == []
        # Working: the send queue types a held send at once rather than at the turn's end.
        assert _writer_answer(factory_home) == "working"
        assert (await server.hooks.post(HOOKS_PATH, json=stop)).json() == {}
    assert factory_home.rows(sql="SELECT kind FROM factory_events WHERE kind LIKE 'ask.%' ORDER BY seq") == [
        ("ask.opened",), ("ask.answered",),
    ]


@pytest.mark.parametrize("notice_first", [False, True])
async def test_an_inbox_allow_leaves_no_terminal_card_for_its_permission_notification(
    sidecar, factory_home, monkeypatch, notice_first,
):
    from cowork.factory import claude_permission_asks

    # Models a release whose asks the Inbox answers. Claude Code's agent list opens a card for any dialog that still waits.
    monkeypatch.setattr(claude_permission_asks, "CLAUDE_CODE_INBOX_ANSWERS_VERSION", "2.1.322")
    notice = {**STOP, "hook_event_name": "Notification", "notification_type": "permission_prompt", "message": "Waiting"}
    async with sidecar() as server, asyncio.timeout(TEST_LIMIT):
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        if notice_first:
            assert (await server.hooks.post(HOOKS_PATH, json=notice)).json() == {}
            await _open_asks(server, 1)
        async with asyncio.TaskGroup() as group:
            request = group.create_task(server.hooks.post(HOOKS_PATH, json=_tool_hook("PermissionRequest")))
            while not (held := await _open_asks(server, 1))[0]["answerable_in"] == ["inbox", "tab"]:
                await asyncio.sleep(0.01)
            if not notice_first:
                assert (await server.hooks.post(HOOKS_PATH, json=notice)).json() == {}
            answer = await server.api.post(f"/api/v1/factory/asks/{held[0]['ask_id']}/answer", headers=WINDOW,
                                           json={"decision": "allow_once"})
            assert answer.status_code == 200
            assert (await request).json()["hookSpecificOutput"]["decision"]["behavior"] == "allow"
        assert (await server.hooks.post(HOOKS_PATH, json=_tool_hook("PostToolUse", tool_use_id="completed"))).json() == {}
        assert await _open_asks(server, 0) == []
    # Only a notification that opened the card first marks it. One that came while the dialog was open was its reminder.
    assert factory_home.rows(sql="""SELECT state, json_extract(hook_match, '$.permission_notice') FROM asks""") == [
        ("withdrawn", int(notice_first)),
    ]


async def test_old_conversation_cannot_open_or_settle_current_asks(sidecar):
    def event(kind, conversation, **fields):
        return {"hook_event_name": kind, "session_id": conversation, **fields}

    async with sidecar() as server:
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        for body in (event("SessionStart", "previous", source="startup"), event("SessionEnd", "previous", reason="clear"),
                     event("SessionStart", "current", source="clear"), {**_tool_hook("PermissionRequest"), "session_id": "current"}):
            assert (await server.hooks.post(HOOKS_PATH, json=body)).json() == {}
        pending, = await _open_asks(server, 1)
        for body in ({**_tool_hook("PermissionRequest"), "session_id": "previous"}, event("SessionEnd", "previous", reason="other")):
            assert (await server.hooks.post(HOOKS_PATH, json=body)).json() == {}
            assert [item["ask_id"] for item in await _open_asks(server, 1)] == [pending["ask_id"]]


async def test_returned_answers_settle_the_matching_question_before_stop(sidecar, factory_home):
    questions = [{"question": "Which?", "options": [{"label": "First"}]}]
    opening = _tool_hook("PermissionRequest", tool_name="AskUserQuestion", tool_input={"questions": questions})
    answer = "private example answer"
    completion = {**opening, "hook_event_name": "PostToolUse", "tool_use_id": "question-1",
                  "tool_input": {"questions": questions, "answers": {"Which?": answer}}}
    async with sidecar() as server:
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        for body in (opening, completion):
            assert (await server.hooks.post(HOOKS_PATH, json=body)).json() == {}
        await _open_asks(server, 0)
    assert factory_home.rows(sql="SELECT state FROM asks") == [("answered_in_tab",)]
    assert answer not in str(factory_home.rows(sql="SELECT hook_match FROM asks"))
    assert answer not in str(factory_home.rows(sql="SELECT data FROM factory_events"))


@pytest.mark.parametrize("restart", [False, True])
async def test_unidentified_form_response_replay_preserves_a_later_form(sidecar, restart):
    form = {**STOP, "hook_event_name": "Elicitation", "prompt_id": "shared", "mcp_server_name": "test", "message": "Choose"}
    response = {**STOP, "hook_event_name": "Notification", "prompt_id": "shared",
                "notification_type": "elicitation_response", "message": "done"}

    async def replay(server):
        assert (await server.hooks.post(HOOKS_PATH, json=response)).json() == {}
        assert [row["ask_id"] for row in await _open_asks(server, 1)] == [second["ask_id"]]
        assert (await server.hooks.post(HOOKS_PATH, json=STOP)).json() == {}
        await _open_asks(server, 0)

    async with sidecar() as server:
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        assert (await server.hooks.post(HOOKS_PATH, json=form)).json() == {}
        assert (await server.hooks.post(HOOKS_PATH, json=response)).json() == {}
        await _open_asks(server, 0)
        assert (await server.hooks.post(HOOKS_PATH, json=form)).json() == {}
        second, = await _open_asks(server, 1)
        if not restart:
            await replay(server)
    if restart:
        async with sidecar() as server:
            assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
            await replay(server)


async def test_completion_and_permission_receipt_retry_as_one_write(sidecar, factory_home):
    from contextlib import closing

    report = _tool_hook("PostToolUse", tool_use_id="same-report")
    async with sidecar() as server:
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        assert (await server.hooks.post(HOOKS_PATH, json=_tool_hook("PermissionRequest"))).json() == {}
        ask, = await _open_asks(server, 1)
        with closing(factory_home.connect()) as db:
            db.execute("""CREATE TRIGGER reject_closure BEFORE INSERT ON factory_events WHEN NEW.kind='ask.answered'
                          BEGIN SELECT RAISE(ABORT, 'temporary storage failure'); END""")
            assert (await server.hooks.post(HOOKS_PATH, json=report)).status_code == 503
            assert factory_home.rows(sql="SELECT count(*) FROM factory_events WHERE kind='tool.used'") == [(0,)]
            assert [row["ask_id"] for row in await _open_asks(server, 1)] == [ask["ask_id"]]
            db.execute("DROP TRIGGER reject_closure")
        for _ in range(2):
            assert (await server.hooks.post(HOOKS_PATH, json=report)).json() == {}
        await _open_asks(server, 0)
    assert factory_home.rows(sql="SELECT kind FROM factory_events WHERE kind IN ('tool.used','ask.answered') ORDER BY seq") == [
        ("tool.used",), ("ask.answered",),
    ]
    # A tool can also have been approved by another configured hook.
    assert factory_home.rows(sql="SELECT count(*) FROM factory_intervention_records WHERE ask_id IS NOT NULL") == [(0,)]


@pytest.mark.parametrize("known_opener", [True, False])
async def test_stop_releases_its_own_prompt_when_the_adapters_opener_was_missed(sidecar, known_opener):
    async with sidecar() as server:
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        if known_opener:
            opener = {**STOP, "hook_event_name": "UserPromptSubmit", "prompt_id": "tracked", "prompt": "Start"}
            assert (await server.hooks.post(HOOKS_PATH, json=opener)).json() == {}
        for prompt in ("first", "second"):
            permission = _tool_hook("PermissionRequest", prompt_id=prompt)
            assert (await server.hooks.post(HOOKS_PATH, json=permission)).json() == {}
            await _open_asks(server, 1)
            assert (await server.hooks.post(HOOKS_PATH, json={**STOP, "prompt_id": prompt})).json() == {}
            await _open_asks(server, 0)


async def test_a_plans_keep_planning_goes_to_its_hook_not_to_a_hand_off(sidecar, factory_home, monkeypatch):
    """``send_back`` also names a hand-off's answer. The route reads the stored ask first, so a Claude Code
    plan's Keep planning reaches the held hook, and a plan body on a question is refused."""
    from cowork.factory import claude_permission_asks

    monkeypatch.setattr(claude_permission_asks, "CLAUDE_CODE_INBOX_ANSWERS_VERSION", "2.1.322")
    plan = {"plan": "# Plan\n\n1. Split the parser."}
    async with sidecar() as server, asyncio.timeout(TEST_LIMIT):
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        async with asyncio.TaskGroup() as group:
            request = group.create_task(server.hooks.post(HOOKS_PATH, json=_tool_hook(
                "PermissionRequest", tool_name="ExitPlanMode", tool_input=plan)))
            ask, = await _open_asks(server, 1)
            assert (ask["kind"], ask["plan"], ask["answerable_in"]) == ("plan_review", plan["plan"], ["inbox", "tab"])
            answer_url = f"/api/v1/factory/asks/{ask['ask_id']}/answer"
            assert (await server.api.post(answer_url, headers=WINDOW, json={"decision": "send_back", "opened_seq": 1})).status_code == 422
            answer = await server.api.post(answer_url, headers=WINDOW, json={"decision": "send_back", "note": "Split it out."})
            assert answer.status_code == 200 and answer.json()["sent_at"]
            assert (await request).json()["hookSpecificOutput"]["decision"] == {"behavior": "deny", "message": "Split it out."}
            question = group.create_task(server.hooks.post(HOOKS_PATH, json=_tool_hook(
                "PermissionRequest", tool_name="AskUserQuestion", prompt_id="second",
                tool_input={"questions": [{"question": "Which parser?", "options": [{"label": "streaming"}]}]})))
            # The next prompt's hook ends the plan's dialog. With no transcript to read, its sent answer is unconfirmed.
            asked, = await _open_asks(server, 1)
            while asked["kind"] != "question":
                await asyncio.sleep(0.01)
                asked, = await _open_asks(server, 1)
            refused = await server.api.post(f"/api/v1/factory/asks/{asked['ask_id']}/answer", headers=WINDOW,
                                            json={"decision": "plan_accepted"})
            assert refused.status_code == 422
            await server.api.post(f"/api/v1/factory/asks/{asked['ask_id']}/answer", headers=WINDOW,
                                  json={"answers": [{"index": 0, "values": ["streaming"]}]})
            assert (await question).json()["hookSpecificOutput"]["decision"]["updatedInput"]["answers"] == {
                "Which parser?": "streaming"}
    # With no transcript to read, the later prompt closes the plan's sent answer as unconfirmed, as it does a
    # permission's sent deny. The question's answer waits for a hook that reads it.
    rows = factory_home.rows(sql="SELECT kind, state, decision FROM asks ORDER BY opened_seq")
    assert rows == [("plan_review", "withdrawn", None), ("question", "open", "streaming")]


def _spawned_tab(factory_home, *, permission_pick: str | None) -> None:
    """The hosted tab row desktop main's spawn registers for the fixture's launch, with the flag its go passed."""
    (seq, flow_agent), = factory_home.rows(
        sql="SELECT seq, json_extract(data, '$.flow_agent') FROM factory_events WHERE kind = 'session.launching'")
    with write_transaction(db_uri=factory_home.db_uri) as db:
        db.add(FactoryHostedTab(
            tab_id=SESSION, launch_seq=seq, user_id="owner", project_id="project", harness="claude_code",
            name="Hooks integration", flow_agent=flow_agent, work_item_id="item", cwd="/test/project", extra_dirs=[],
            launch_mode="own_login", ultracode=False, permission_pick=permission_pick, state="running",
            opened_at=datetime.now(UTC), tab_open=True,
        ))


@pytest.mark.parametrize(("sidecar", "ask_first", "started", "mode"), [
    pytest.param("build", False, "acceptEdits", "acceptEdits", id="writer-started-in-acceptEdits"),
    pytest.param("build", True, "default", "default", id="writer-asks-first"),
    pytest.param("start_work", False, "acceptEdits", "default", id="no-code-agent"),
], indirect=["sidecar"])
async def test_approve_plan_reaches_its_hook_with_the_plan_and_the_mode_after_the_go(
    sidecar, factory_home, monkeypatch, ask_first, started, mode,
):
    """Approve plan's allow reaches the held ExitPlanMode hook with the plan as ``updatedInput`` and a ``setMode``.
    A writer that started in ``acceptEdits`` goes on in it. A writer whose go asks first in the Inbox, and an agent
    that writes no code, go on in ``default``."""
    from cowork.factory import claude_permission_asks

    monkeypatch.setattr(claude_permission_asks, "CLAUDE_CODE_INBOX_ANSWERS_VERSION", "2.1.322")
    plan = {"plan": "# Plan\n\n1. Split the parser."}
    async with sidecar() as server, asyncio.timeout(TEST_LIMIT):
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        # A go that asks first in the Inbox launches with --permission-mode default, which the spawn stores as the
        # tab's permission_pick. That stored flag alone sets the writer's mode after the go.
        _spawned_tab(factory_home, permission_pick="default" if ask_first else None)
        # Claude Code 2.1.337's SessionStart carries no mode, and the launch prompt's hook reports the start mode.
        for hook in ({**STOP, "hook_event_name": "SessionStart", "source": "startup"},
                     {**STOP, "hook_event_name": "UserPromptSubmit", "prompt_id": "prompt", "prompt": "Plan it",
                      "permission_mode": started}):
            assert (await server.hooks.post(HOOKS_PATH, json=hook)).json() == {}
        async with asyncio.TaskGroup() as group:
            request = group.create_task(server.hooks.post(HOOKS_PATH, json=_tool_hook(
                "PermissionRequest", tool_name="ExitPlanMode", tool_input=plan, permission_mode="plan")))
            ask, = await _open_asks(server, 1)
            assert (ask["kind"], ask["answerable_in"]) == ("plan_review", ["inbox", "tab"])
            answer = await server.api.post(f"/api/v1/factory/asks/{ask['ask_id']}/answer", headers=WINDOW,
                                           json={"decision": "plan_accepted"})
            assert answer.status_code == 200 and answer.json()["sent_at"]
            assert (await request).json()["hookSpecificOutput"]["decision"] == {
                "behavior": "allow", "updatedInput": plan,
                "updatedPermissions": [{"type": "setMode", "mode": mode, "destination": "session"}],
            }
    assert factory_home.rows(sql="SELECT start_permission_mode FROM factory_hosted_tabs") == [(started,)]


def _ask_first_go(factory_home, *, ask_first: bool) -> None:
    """The go that launched the fixture's session, with or without Ask in the Inbox."""
    pick = GoPick(flow_agent="build", harness="claude_code", launch_mode="own_login", mode="manual",
                  permission_mode="default" if ask_first else None, ask_first=ask_first)
    with write_transaction(db_uri=factory_home.db_uri) as db:
        db.add(AskRow(
            ask_id="go", user_id="owner", project_id="project", source="sidecar", kind="next_agent", summary="Build",
            questions=[], parts=[], secret=False, rules=[], messages_unchecked=False, changes=[], files=[],
            answerable_in=["inbox"], state="answered", decision="start", opened_at=datetime.now(UTC),
            work_item_id="item", go_pick=pick.model_dump(mode="json"), go_by="click", launch_session_id=SESSION,
        ))


def _worktree_tab(factory_home, *, cwd: Path, extra: Path, worktree: str | None, earlier_launch: bool = False) -> None:
    (seq,), = factory_home.rows(sql="SELECT seq FROM factory_events WHERE kind = 'session.launching'")
    with write_transaction(db_uri=factory_home.db_uri) as db:
        db.add(FactoryHostedTab(
            tab_id=SESSION, launch_seq=seq - 1 if earlier_launch else seq, user_id="owner", project_id="project",
            harness="claude_code", name="Hooks integration", flow_agent="build", work_item_id="item", cwd=str(cwd),
            worktree=worktree, extra_dirs=[str(extra)], launch_mode="own_login", ultracode=False, permission_pick="default",
            harness_session_id="harness-id", state="running", opened_at=datetime.now(UTC), tab_open=True,
        ))


def _edit_rules(*folders: Path) -> list[dict]:
    """The two ``addRules`` updates for ``folders``, at their real paths."""
    reals = [os.path.realpath(folder) for folder in folders]
    return [
        {"type": "addRules", "behavior": "allow", "destination": "session",
         "rules": [{"toolName": "Edit", "ruleContent": f"/{real}/**"} for real in reals]},
        {"type": "addRules", "behavior": "ask", "destination": "session",
         "rules": [{"toolName": "Edit", "ruleContent": f"/{real}/{path}"}
                   for real in reals for path in (".git", ".codex/**", ".agents/**", ".mcp.json")]},
    ]


@pytest.mark.parametrize(("ask_first", "worktree", "by_auto", "adds"), [
    pytest.param(True, "wt-1", False, ("wt", "other"), id="users-approval-under-ask-first"),
    pytest.param(True, "wt-1", True, (), id="autos-approval"),
    pytest.param(False, "wt-1", False, (), id="ask-first-off"),
    pytest.param(True, None, False, ("other",), id="project-folder-keeps-asking"),
])
async def test_the_users_plan_approval_adds_the_writers_worktree_rules_and_records_them(
    sidecar, factory_home, monkeypatch, tmp_path, ask_first, worktree, by_auto, adds,
):
    """Approve plan from the user, on a writer whose go asked first in the Inbox, adds an Edit allow and the four
    ask rules for each of its worktrees, and records the approval on the tab for a relaunch to carry. Auto's
    approval and a go without Ask in the Inbox add none and record none, and a Project's own folder gets none."""
    from cowork.factory import auto_mode, claude_permission_asks

    monkeypatch.setattr(claude_permission_asks, "CLAUDE_CODE_INBOX_ANSWERS_VERSION", "2.1.322")
    if by_auto:
        monkeypatch.setattr(auto_mode, "require_auto_answer", lambda **_: None)
        monkeypatch.setattr(auto_mode, "claimed_answer", lambda *, body: body)
        monkeypatch.setattr(auto_mode, "log_auto_answer_in_transaction", lambda **_: None)
    cwd, extra = tmp_path / "wt", tmp_path / "other"
    cwd.mkdir()
    extra.mkdir()
    plan = {"plan": "# Plan\n\n1. Fix slugify."}
    async with sidecar() as server, asyncio.timeout(TEST_LIMIT):
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        _ask_first_go(factory_home, ask_first=ask_first)
        _worktree_tab(factory_home, cwd=cwd, extra=extra, worktree=worktree)
        for hook in ({**STOP, "hook_event_name": "SessionStart", "source": "startup"},
                     {**STOP, "hook_event_name": "UserPromptSubmit", "prompt_id": "prompt", "prompt": "Plan it",
                      "permission_mode": "default"}):
            assert (await server.hooks.post(HOOKS_PATH, json=hook)).json() == {}
        async with asyncio.TaskGroup() as group:
            request = group.create_task(server.hooks.post(HOOKS_PATH, json=_tool_hook(
                "PermissionRequest", tool_name="ExitPlanMode", tool_input=plan, permission_mode="plan")))
            ask, = await _open_asks(server, 1)
            body = {"decision": "plan_accepted", **({"by_auto": True} if by_auto else {})}
            answer = await server.api.post(f"/api/v1/factory/asks/{ask['ask_id']}/answer", headers=WINDOW, json=body)
            assert answer.status_code == 200, answer.text
            updates = (await request).json()["hookSpecificOutput"]["decision"]["updatedPermissions"]
    expected = _edit_rules(*(tmp_path / name for name in adds)) if adds else []
    assert updates == [{"type": "setMode", "mode": "default", "destination": "session"}, *expected]
    (recorded,), = factory_home.rows(sql="SELECT approved_plan_seq FROM factory_hosted_tabs")
    (opened,), = factory_home.rows(sql="SELECT opened_seq FROM asks WHERE kind = 'plan_review'")
    assert recorded == (opened if adds else None)


@pytest.mark.parametrize("worktree", [pytest.param(None, id="in-place"), pytest.param("wt-1", id="in-a-worktree")])
async def test_a_switch_to_auto_mode_reaches_its_hook_after_the_asks_for_the_agents_folders(
    sidecar, factory_home, monkeypatch, tmp_path, worktree,
):
    """The Inbox's switch to auto mode on a Bash card adds the ask rules of the agent's folders before its ``setMode``:
    every edit inside each folder an agent works in in place, and the four paths inside each folder Cowork made, one
    that ``repository_add`` gave it since its spawn included. The folders' real paths, which can sit on a slow disk,
    are read while another thread can take the writer."""
    from cowork.factory import claude_permission_asks

    monkeypatch.setattr(claude_permission_asks, "CLAUDE_CODE_INBOX_ANSWERS_VERSION", "2.1.322")
    resolve = claude_permission_asks.auto_mode_edit_asks
    writer_free: list[bool] = []

    def resolved(**folders) -> tuple[str, ...]:
        def take_writer() -> None:
            with writer_lock(db_uri=factory_home.db_uri):
                pass

        taker = Thread(target=take_writer, daemon=True)
        taker.start()
        taker.join(timeout=5)
        writer_free.append(not taker.is_alive())
        return resolve(**folders)

    monkeypatch.setattr(claude_permission_asks, "auto_mode_edit_asks", resolved)
    cwd, extra, added = folders = [tmp_path / name for name in ("wt", "other", "added")]
    for folder in folders:
        folder.mkdir()
    async with sidecar() as server, asyncio.timeout(TEST_LIMIT):
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        _worktree_tab(factory_home, cwd=cwd, extra=extra, worktree=worktree)
        if worktree is not None:
            with write_transaction(db_uri=factory_home.db_uri) as db:
                db.add(FactoryWorktree(
                    public_id="wt-2", owner_user_id="owner", session_id=SESSION, project_id="project", position=2,
                    kind="worktree", resource_id="added", source_path=str(added), path=str(added), commit="0" * 40,
                    created_at=datetime.now(UTC),
                ))
        for hook in ({**STOP, "hook_event_name": "SessionStart", "source": "startup"},
                     {**STOP, "hook_event_name": "UserPromptSubmit", "prompt_id": "prompt", "prompt": "Build it",
                      "permission_mode": "default"}):
            assert (await server.hooks.post(HOOKS_PATH, json=hook)).json() == {}
        assert writer_free == []
        async with asyncio.TaskGroup() as group:
            request = group.create_task(server.hooks.post(HOOKS_PATH, json=_tool_hook(
                "PermissionRequest", permission_suggestions=MAKE_TEST_RULE, permission_mode="default",
                model="claude-opus-5-5")))
            ask, = await _open_asks(server, 1)
            assert writer_free == [True]
            assert [choice["decision"] for choice in ask["grant"]["choices"]] == ["allow_rule", "allow_auto"]
            await _answer(server, ask, "allow_auto")
            decision = (await request).json()["hookSpecificOutput"]["decision"]
    _, carve_outs = _edit_rules(cwd, extra, added)
    every_edit = {**carve_outs, "rules": [
        {"toolName": "Edit", "ruleContent": f"/{os.path.realpath(folder)}/**"} for folder in (cwd, extra)]}
    assert decision == {"behavior": "allow", "updatedPermissions": [
        every_edit if worktree is None else carve_outs,
        {"type": "setMode", "mode": "auto", "destination": "session"},
    ]}


@pytest.mark.parametrize("earlier_launch", [pytest.param(False, id="no-tab"), pytest.param(True, id="earlier-launch")])
async def test_a_card_offers_no_auto_mode_until_the_agents_process_registers_its_tab(
    sidecar, factory_home, monkeypatch, tmp_path, earlier_launch,
):
    """Until then no row, or only an earlier launch's, holds the agent's folders, so a switch could add no asks for
    them."""
    from cowork.factory import claude_permission_asks

    monkeypatch.setattr(claude_permission_asks, "CLAUDE_CODE_INBOX_ANSWERS_VERSION", "2.1.322")
    async with sidecar() as server, asyncio.timeout(TEST_LIMIT):
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        if earlier_launch:
            _worktree_tab(factory_home, cwd=tmp_path, extra=tmp_path, worktree="wt-1", earlier_launch=True)
        async with asyncio.TaskGroup() as group:
            request = group.create_task(server.hooks.post(HOOKS_PATH, json=_tool_hook(
                "PermissionRequest", permission_suggestions=MAKE_TEST_RULE, permission_mode="default",
                model="claude-opus-5-5")))
            ask, = await _open_asks(server, 1)
            assert [choice["decision"] for choice in ask["grant"]["choices"]] == ["allow_rule"]
            await _answer(server, ask)
            assert (await request).json()["hookSpecificOutput"]["decision"] == {"behavior": "allow"}
