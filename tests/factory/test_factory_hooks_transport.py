"""The desktop registers through the TCP API and the helper sends hooks over Unix."""

import asyncio
import hashlib
import json
import socket
import sys
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from cowork import app_secret, capability_tokens
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory import events
from cowork.factory.contract import DIALOG_PROMPT_GRACE_SECONDS
from cowork.factory.credentials import HOOKS_PATH, HOOK_TOKEN_HEADER
from cowork.factory.event_stream import append_event
from cowork.factory.hook_listener import SOCKET_NAME, SOCKET_POINTER, serve_hook_app, start_hook_listener
from cowork.factory.hooks import MAX_HOOK_BYTES, HookReceiver, create_hook_app
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.records import launch_pick
from cowork.server import create_app

pytestmark = pytest.mark.skipif(sys.platform not in {"darwin", "linux"}, reason="Unix desktop socket")

SESSION = "transport-test-session"
REGISTER = f"/api/v1/factory/sessions/{SESSION}/tokens"
BEARER = {"Authorization": "Bearer " + "b" * 64}
HOOK_TOKEN = "synthetic-session-hook-token"
MCP_TOKEN = "synthetic-session-mcp-token"
HASHES = {name: hashlib.sha256(token.encode()).hexdigest() for name, token in (("hooks", HOOK_TOKEN), ("mcp", MCP_TOKEN))}
STOP = {"session_id": "harness-id", "hook_event_name": "Stop"}


@dataclass
class Sidecar:
    api: httpx.AsyncClient
    hooks: httpx.AsyncClient
    receiver: HookReceiver
    socket_path: Path


def _socket_client(path: Path) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        base_url="http://localhost", transport=httpx.AsyncHTTPTransport(uds=str(path)),
        headers={HOOK_TOKEN_HEADER: HOOK_TOKEN}, timeout=5,
    )


@pytest.fixture
def sidecar(factory_home, monkeypatch, loopback_server):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setattr(app_secret, "_handoff", app_secret.LaunchHandoff(
        app_secret="a" * 64, auth_token="b" * 64, window_proof="c" * 64,
    ))
    monkeypatch.setattr(capability_tokens, "_records", {})
    get_app_settings.cache_clear()
    run_factory_migrations(db_uri=factory_home.db_uri)
    pick = events.HarnessPick(harness="claude_code", mode="manual", launch_mode="own_login")
    append_event(db_uri=factory_home.db_uri, event=events.SessionLaunching(
        user_id="owner", project_id="project", session_id=SESSION, work_item_id="item",
        harness="claude_code", source="launcher", data=events.SessionLaunchingData(
            name="Hooks integration", mode="manual", flow_agent="build", launch_mode=pick.launch_mode, harness_version="2.1.322",
            launch=launch_pick(launched=pick), started_by="user",
        ),
    ))

    @asynccontextmanager
    async def running():
        app = create_app()
        listener = await start_hook_listener(app)
        assert listener is not None
        try:
            # Discover the endpoint just as a helper does, including long home paths.
            folder = factory_home.home / "factory"
            pointer = folder / SOCKET_POINTER
            path = Path(pointer.read_text().strip()) if pointer.exists() else folder / SOCKET_NAME
            async with loopback_server(app) as url:
                async with httpx.AsyncClient(base_url=url, trust_env=False) as api, _socket_client(path) as hooks:
                    yield Sidecar(api, hooks, app.state.hook_receiver, path)
        finally:
            await listener.stop()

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


async def test_a_tool_batch_reaches_the_store_as_its_arrival_only(sidecar, factory_home):
    """The body Claude Code 2.1.337 sends once a parallel batch of two calls
    has its results. Only its arrival is stored, none of the calls' input or
    output. Cowork's launches register no PostToolBatch hook, and the tray
    folds a queued prompt only at a main-agent tool step's PostToolUse."""
    batch = {
        **STOP, "hook_event_name": "PostToolBatch", "transcript_path": "/tmp/transcript.jsonl", "cwd": "/tmp",
        "prompt_id": "prompt-1", "permission_mode": "default", "effort": {"level": "medium"},
        "tool_calls": [
            {"tool_name": "Bash", "tool_input": {"command": "sleep 1", "description": "Sleep for one second"},
             "tool_use_id": "toolu_1", "tool_response": "(Bash completed with no output)"},
            {"tool_name": "Bash", "tool_input": {"command": "echo PARA", "description": "Print PARA"},
             "tool_use_id": "toolu_2", "tool_response": "PARA"},
        ],
    }
    async with sidecar() as server:
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        answer = await server.hooks.post(HOOKS_PATH, json=batch)
        assert (answer.status_code, answer.json()) == (200, {})
    [(prompt_id, data)] = factory_home.rows(sql="SELECT prompt_id, data FROM factory_events WHERE kind = 'tool.batch'")
    assert prompt_id == "prompt-1"
    assert "PARA" not in data and "sleep" not in data
    assert not json.loads(data).get("from_agent")


@pytest.mark.parametrize("agent", [{}, {"agent_id": "aworker2-abf942eec50562f7", "agent_type": "worker2"}])
async def test_a_tool_batch_with_only_the_fields_the_sidecar_reads_is_stored(sidecar, factory_home, agent):
    """A batch that carries only the fields the sidecar reads is stored,
    marked as an agent's when its hook names one."""
    batch = {"session_id": STOP["session_id"], "hook_event_name": "PostToolBatch", "prompt_id": "prompt-1", **agent}
    async with sidecar() as server:
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        answer = await server.hooks.post(HOOKS_PATH, json=batch)
        assert (answer.status_code, answer.json()) == (200, {})
    [(prompt_id, data)] = factory_home.rows(sql="SELECT prompt_id, data FROM factory_events WHERE kind = 'tool.batch'")
    assert (prompt_id, json.loads(data).get("from_agent", False)) == ("prompt-1", bool(agent))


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

    async with sidecar() as server, asyncio.timeout(10):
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
        assert [sample.kind for sample in server.receiver.timings].count("PermissionRequest") == 3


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
    async with asyncio.timeout(5):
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


@pytest.mark.parametrize(("first", "report", "expected"), [
    ("allow_once", "PostToolUse", None),
    ("allow_once", "PostToolUseFailure", None),
    ("allow_rule", "PostToolUse", None),
    ("deny", "Stop", None),
    ("deny", "PreCompact", None),
    ("deny", "PostToolUse", "tab"),
    ("tab", "PostToolUse", "tab"),
    ("tab", "Stop", "tab"),
    ("allow_once", "UserPromptSubmit", None),
    ("tab", "UserPromptSubmit", "tab"),
])
async def test_permission_hook_through_window_and_native_dialog(sidecar, factory_home, monkeypatch, first, report, expected):
    from cowork.factory import claude_permission_asks

    # Models a release with independently verified native command-hook behavior.
    monkeypatch.setattr(claude_permission_asks, "CLAUDE_CODE_INBOX_ANSWERS_VERSION", "2.1.322")
    async with sidecar() as server, asyncio.timeout(10):
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        async with asyncio.TaskGroup() as group:
            request = group.create_task(server.hooks.post(HOOKS_PATH, json=_tool_hook("PermissionRequest")))
            ask, = await _open_asks(server, 1)
            assert ask["answerable_in"] == ["inbox", "tab"]
            assert ask["grant"]["command"] == "make test"
            answer_url = f"/api/v1/factory/asks/{ask['ask_id']}/answer"
            if first != "tab":
                body = {"decision": first}
                if first == "allow_rule":
                    body["rule"] = ask["grant"]["remember"]
                answer = await server.api.post(answer_url, headers=WINDOW, json=body)
                assert answer.status_code == 200 and answer.json()["sent_at"]
                response = (await request).json()["hookSpecificOutput"]
                assert response["hookEventName"] == "PermissionRequest"
                assert response["decision"]["behavior"] == ("deny" if first == "deny" else "allow")
                if first == "allow_rule":
                    rule, = response["decision"]["updatedPermissions"]
                    assert (rule["destination"], rule["rules"]) == ("session", [{"toolName": "Bash", "ruleContent": "make test"}])
            if report == "PreCompact":
                completion = {**STOP, "hook_event_name": report, "trigger": "auto"}
            elif report == "Stop":
                completion = {**STOP, "prompt_id": "prompt"}
            elif report == "UserPromptSubmit":
                # The user's prompt closes only a dialog that was on screen before the prompt's grace.
                _opened_earlier(factory_home=factory_home, seconds=DIALOG_PROMPT_GRACE_SECONDS)
                completion = {**STOP, "hook_event_name": report, "prompt": "Next step.", "prompt_id": "next"}
            else:
                completion = _tool_hook(report, tool_use_id="tool-use", error="failed")
            assert (await server.hooks.post(HOOKS_PATH, json=completion)).json() == {}
            if first == "tab":
                assert (await request).json() == {}
            assert await _open_asks(server, 0) == []
            late = await server.api.post(answer_url, headers=WINDOW, json={"decision": "allow_once"})
            assert late.status_code == 409
    assert factory_home.rows(sql="SELECT answered_in, decision FROM asks") == [(expected, None)]
    if expected is None:
        assert factory_home.rows(sql="SELECT state FROM asks") == [("withdrawn",)]
        assert factory_home.rows(sql="""SELECT json_extract(data, '$.reason') FROM factory_events
                                      WHERE kind='ask.withdrawn'""") == [("Answer source unconfirmed",)]
        assert factory_home.rows(sql="SELECT count(*) FROM factory_intervention_records WHERE ask_id IS NOT NULL") == [(0,)]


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
    async with sidecar() as server, asyncio.timeout(10):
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
    async with sidecar() as server, asyncio.timeout(10):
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
    async with sidecar() as server, asyncio.timeout(10):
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
    async with sidecar() as server, asyncio.timeout(10):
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
    async with sidecar() as server, asyncio.timeout(10):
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


def _relayed(body: dict, *, lead: float | None) -> dict:
    """``body`` as desktop main's relay posts it, its shim started ``lead``
    seconds before the sidecar receives it; with no ``lead``, no start."""
    if lead is None:
        return body
    return {**body, "started_at": (datetime.now(UTC) - timedelta(seconds=lead)).isoformat()}


@pytest.mark.parametrize(("dialog_agent", "prompt_agent", "on_screen", "relay_lead", "closes"), [
    (False, False, DIALOG_PROMPT_GRACE_SECONDS, None, True),
    (False, False, 0, None, False),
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
        assert (await server.hooks.post(HOOKS_PATH, json=_relayed(prompt, lead=relay_lead))).json() == {}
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


@pytest.mark.parametrize("notice_first", [False, True])
async def test_overlapping_permission_notification_keeps_a_terminal_card_after_the_tool_finishes(sidecar, notice_first):
    notice = {**STOP, "hook_event_name": "Notification", "notification_type": "permission_prompt", "message": "Waiting"}
    permission = _tool_hook("PermissionRequest")
    async with sidecar() as server:
        assert (await server.api.put(REGISTER, headers=BEARER, json=HASHES)).status_code == 204
        for body in (notice, permission) if notice_first else (permission, notice):
            assert (await server.hooks.post(HOOKS_PATH, json=body)).json() == {}
        detailed, = await _open_asks(server, 1)
        assert detailed["grant"]["command"] == "make test"
        assert (await server.hooks.post(HOOKS_PATH, json=_tool_hook("PostToolUse", tool_use_id="completed"))).json() == {}
        pending, = await _open_asks(server, 1)
        assert pending["ask_id"] != detailed["ask_id"] and pending["answerable_in"] == ["tab"] and pending["grant"] is None
        assert (await server.hooks.post(HOOKS_PATH, json=STOP)).json() == {}
        await _open_asks(server, 0)


@pytest.mark.parametrize("notice_first", [False, True])
async def test_an_inbox_allow_leaves_no_terminal_card_for_its_permission_notification(
    sidecar, factory_home, monkeypatch, notice_first,
):
    from cowork.factory import claude_permission_asks

    # Models a release whose asks the Inbox answers. Claude Code's agent list opens a card for any dialog that still waits.
    monkeypatch.setattr(claude_permission_asks, "CLAUDE_CODE_INBOX_ANSWERS_VERSION", "2.1.322")
    notice = {**STOP, "hook_event_name": "Notification", "notification_type": "permission_prompt", "message": "Waiting"}
    async with sidecar() as server, asyncio.timeout(10):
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
    assert factory_home.rows(sql="""SELECT state, json_extract(hook_match, '$.permission_notice') FROM asks""") == [
        ("withdrawn", 1),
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
