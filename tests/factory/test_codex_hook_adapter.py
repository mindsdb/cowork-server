"""Replay Codex 0.173 command-hook and conversation-start wire shapes through the private receivers."""

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from cowork.factory import events
from cowork.factory.codex_rollout import reset_time
from cowork.factory.contract import HostedTabSpawned
from cowork.factory.credentials import HOOKS_PATH, HOOK_TOKEN_HEADER
from cowork.factory.event_stream import append_event
from cowork.factory.hosted_tabs import record_spawned
from cowork.factory.records import launch_pick
from tests.factory.test_claude_hook_integration import rows
from tests.factory.test_codex_tab import CODEX_CONVERSATION, codex_spawn
from tests.factory.test_factory_hooks_transport import sidecar as desktop_sidecar
from tests.factory.test_otlp_receiver import _attribute, _export, _register, _token

sidecar = desktop_sidecar
pytestmark = pytest.mark.skipif(sys.platform not in {"linux", "darwin"}, reason="Unix desktop hook socket")

SESSION = "codex-hook-replay"
NEXT = "019a1111-1111-7111-a111-111111111111"
TURN = "019a2222-2222-7222-a222-222222222222"


def launch(home, *, trust_step=False):
    pick = events.HarnessPick(harness="codex_tab", mode="manual")
    return append_event(db_uri=home.db_uri, event=events.SessionLaunching(
        user_id="owner", project_id="project", session_id=SESSION, work_item_id="item",
        harness="codex_tab", source="launcher", data=events.SessionLaunchingData(
            name="Codex replay", mode="manual", flow_agent="build", telemetry="cowork", trust_step=trust_step,
            harness_version="0.173.0", launch=launch_pick(launched=pick), started_by="user",
        ),
    )).row.seq


def batch(conversation, *, name="codex.conversation_starts"):
    return {"resourceLogs": [{"scopeLogs": [{"logRecords": [{
        "body": {"stringValue": "not-for-the-journal"},
        "attributes": [_attribute(key="event.name", value=name), _attribute(key="conversation.id", value=conversation),
                       _attribute(key="workspace", value="not-for-the-journal")],
    }]}]}]}


async def hook(server, name, *, conversation=CODEX_CONVERSATION, **fields):
    response = await server.hooks.post(
        HOOKS_PATH, headers={HOOK_TOKEN_HEADER: _token(session=SESSION, purpose="hooks")},
        json={"session_id": conversation, "hook_event_name": name, **fields},
    )
    assert (response.status_code, response.json()) == (200, {}), response.text


def tab_id(home):
    return home.rows(sql="SELECT harness_session_id FROM factory_hosted_tabs WHERE tab_id=?", parameters=(SESSION,))


def recorded(home):
    return rows(home=home, session_id=SESSION)


async def test_conversation_start_before_registration_hooks_new_compact_and_stale_export(sidecar, factory_home):
    seq = launch(factory_home)
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        for export in (batch("malformed"), batch(NEXT, name="codex.api_request")):
            await _export(server=server, session=SESSION, batch=export)
        assert not recorded(factory_home)
        await _export(server=server, session=SESSION, batch=batch(CODEX_CONVERSATION))
        record_spawned(db_uri=factory_home.db_uri, session_id=SESSION, expected_seq=seq,
                       spawned=HostedTabSpawned.model_validate(codex_spawn()))
        assert tab_id(factory_home) == [(CODEX_CONVERSATION,)]
        await hook(server, "SessionStart", source="startup", model="gpt-5.5")
        await hook(server, "SessionStart", source="startup", model="gpt-5.5")
        await hook(server, "PreCompact", turn_id=TURN, trigger="manual")
        await hook(server, "SessionStart", source="compact")
        await hook(server, "SessionEnd", reason="new")
        await hook(server, "SessionStart", source="startup", conversation=NEXT)
        await _export(server=server, session=SESSION, batch=batch(CODEX_CONVERSATION))
        await hook(server, "Stop", turn_id=TURN)
        assert tab_id(factory_home) == [(NEXT,)]
    journal = recorded(factory_home)
    assert [kind for kind, _, _ in journal] == [
        "session.started", "session.started", "compacted", "conversation.ended", "conversation.started",
    ]
    assert journal[-1][2] == {"opened_by": "startup", "previous_harness_session_id": CODEX_CONVERSATION}
    assert "not-for-the-journal" not in str(journal)


async def test_tools_model_retries_turns_and_interrupt(sidecar, factory_home):
    launch(factory_home)
    model = dict(turn_id=TURN, request_id="request", thread_id=CODEX_CONVERSATION, model="gpt-5.5",
                 kind="sampling", attempt_number=1)
    answer = "use the staging bucket"
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await hook(server, "SessionStart", source="startup")
        await hook(server, "UserPromptSubmit", turn_id=TURN, prompt="List the directory")
        await hook(server, "UserPromptSubmit", turn_id=TURN, prompt="List the directory")
        await hook(server, "PreModelRequest", **model)
        await hook(server, "PostModelRequest", **model, status="failed", error="private connection error")
        await hook(server, "PostModelRequest", **{**model, "attempt_number": 2}, status="completed")
        await hook(server, "PreToolUse", turn_id=TURN, tool_name="request_user_input", tool_use_id="question",
                   tool_input={"questions": [{"question": answer}]})
        # The native MCP PostToolUse capture's shape, with example IDs, paths and ask text.
        fixture = Path(__file__).with_name("fixtures") / "codex_tab_mcp_result.json"
        reply = await server.hooks.post(HOOKS_PATH, headers={HOOK_TOKEN_HEADER: _token(session=SESSION, purpose="hooks")},
                                        content=fixture.read_bytes())
        assert (reply.status_code, reply.json()) == (200, {})
        await hook(server, "PostToolUse", turn_id=TURN, tool_name="exec_command", tool_use_id="ls",
                   tool_input={"cmd": "ls"}, tool_response="界" * 3500)
        await hook(server, "SubagentStart", turn_id=TURN, agent_id=NEXT, agent_type="explorer")
        await hook(server, "Interrupt", turn_id=TURN)
        await hook(server, "UserPromptSubmit", turn_id=NEXT, prompt="continue")
        await hook(server, "Stop", turn_id=NEXT, last_assistant_message="done")
        await hook(server, "PostToolUse", turn_id=NEXT, tool_name="exec_command", tool_use_id="sensitive",
                   tool_input={"cmd": "sample --password fixture-value"}, tool_response="fixture-value")
    journal = recorded(factory_home)
    assert [kind for kind, _, _ in journal] == [
        "session.started", "turn.started", "model_request.observed", "model_request.observed", "model_request.observed",
        "tool.requested", "tool.used", "tool.used", "subagent.started", "turn.ended", "turn.started", "turn.ended", "tool.used",
    ]
    assert [journal[i][2]["phase"] for i in (2, 3, 4)] == ["started", "failed", "completed"]
    assert answer not in str(journal) and "private connection error" not in str(journal)
    assert journal[6][2]["input"] == {"answer_chars": []}
    assert json.loads(journal[6][2]["output"]) == {"answer_chars": [22]}
    assert journal[7][2]["output"] == "界" * (8192 // 3)
    assert journal[-1][2]["input"] == {"cmd": "[redacted]"} and journal[-1][2]["output"] == "[redacted]"
    assert [(journal[i][2]["turn_index"], journal[i][2]["reason"]) for i in (9, 11)] == [(1, "interrupt"), (2, "stop")]


async def test_trust_setup_and_displaced_capability_do_not_observe_an_agent(sidecar, factory_home):
    launch(factory_home, trust_step=True)
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await hook(server, "SessionStart", source="startup")
        await _export(server=server, session=SESSION, batch=batch(CODEX_CONVERSATION))
        assert not recorded(factory_home)
        launch(factory_home)
        await hook(server, "SessionStart", source="startup")
        await _export(server=server, session=SESSION, batch=batch(CODEX_CONVERSATION))
        assert not recorded(factory_home)
        invalid = await server.hooks.post(
            HOOKS_PATH, headers={HOOK_TOKEN_HEADER: _token(session=SESSION, purpose="hooks")},
            json={"hook_event_name": "PermissionRequest", "session_id": CODEX_CONVERSATION, "tool_input": {}, "tool_name": "Read"},
        )
        assert invalid.status_code == 422


def rollout(tmp_path):
    folder = tmp_path / "sessions" / "2026" / "12" / "01"
    folder.mkdir(parents=True)
    return folder / f"rollout-2026-12-01T16-05-00-{CODEX_CONVERSATION}.jsonl"


def token_count(primary, secondary=None):
    return json.dumps({"type": "event_msg", "payload": {"type": "token_count", "rate_limits": {
        "primary": primary, "secondary": secondary,
    }}})


def test_only_the_latest_token_count_and_scoped_owned_regular_file_can_supply_the_reset(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    path = rollout(tmp_path)
    old = token_count({"used_percent": 100, "resets_at": 400})
    new = token_count({"used_percent": 100, "resets_at": 330}, {"used_percent": 102, "resets_at": 360})
    path.write_text(old + "\n" + new)
    assert reset_time(transcript_path=str(path), conversation=CODEX_CONVERSATION) == datetime.fromtimestamp(360, UTC)
    assert reset_time(transcript_path=str(path), conversation=NEXT) is None
    path.write_text(old + "\n" + token_count({"used_percent": 90, "resets_at": 330}, "malformed") + "\n")
    assert reset_time(transcript_path=str(path), conversation=CODEX_CONVERSATION) is None
    other = tmp_path / "other"
    path.rename(other)
    path.symlink_to(other)
    assert reset_time(transcript_path=str(path), conversation=CODEX_CONVERSATION) is None
    path.unlink()
    path.write_text(old)
    actual = tmp_path / "elsewhere"
    path.parent.rename(actual)
    path.parent.symlink_to(actual, target_is_directory=True)
    assert reset_time(transcript_path=str(path), conversation=CODEX_CONVERSATION) is None


async def test_quota_and_late_reset_same_turn_and_terminal_credit_failures(sidecar, factory_home, tmp_path, monkeypatch):
    launch(factory_home)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    path = rollout(tmp_path)
    request = dict(turn_id=TURN, request_id="request", thread_id=CODEX_CONVERSATION, model="gpt-5.5",
                   kind="sampling", attempt_number=1, transcript_path=str(path))
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await hook(server, "SessionStart", source="startup")
        await hook(server, "UserPromptSubmit", turn_id=TURN, prompt="continue")
        await hook(server, "PostModelRequest", **request, status="failed", error="You’ve hit your usage limit. More details")
        assert recorded(factory_home)[-1][2].get("resets_at") is None
        path.write_text(token_count({"used_percent": 100, "resets_at": 330}) + "\n")
        await hook(server, "Stop", turn_id=TURN, transcript_path=str(path))
        for n, error in enumerate(("You hit your spend cap set by your workspace.", "Your workspace is out of credits."), 2):
            await hook(server, "PostModelRequest", **{**request, "attempt_number": n}, status="failed", error=error)
    journal = recorded(factory_home)
    limits = [data.get("resets_at") for kind, _, data in journal if kind == "limit.reached"]
    assert len(limits) == 2 and limits[0] is None
    assert datetime.fromisoformat(limits[1]) == datetime.fromtimestamp(330, UTC)
    assert [data["reason"] for kind, _, data in journal if kind == "failed"] == ["spend_cap", "out_of_credit"]
