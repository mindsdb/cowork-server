"""Replay Codex 0.173.0 command hooks and conversation-start telemetry through the private receivers.

The ``codex_0_173_*.jsonl`` fixtures hold hook inputs from Codex 0.173.0, one
per line in arrival order. The memory_session_starts pair came through Cowork's
cold hook shim on a fresh session's first turn and its next turn after /compact,
with a loopback Responses provider. Its conversation id and paths are examples.
The other captures replace folders with example paths and omit the encrypted
fork a subagent spawn carries. A test may adapt a recorded input for another
conversation or for a case no run produced.

The tab_asks and sandbox_retries runs also record Codex's ``permission_request``
calls to Cowork's MCP server, so each of their lines holds one record, in the
order of the run's own clock: ``{"hook": ...}`` for a hook input,
``{"permission_request": ...}`` for the call's arguments, and ``{"reply": ...}``
for what the stand-in server answered it: ``null`` for no decision, which left
Codex's own prompt to the tab, or ``"allow"`` or ``"deny"``. The tab_asks run
is the run of the ``codex_0_173_permission_shell.jsonl`` calls, and its prompts
and its calls' ``description`` carry the same replaced wording ("probe test").
The sandbox_retries run keeps the model's own descriptions.
"""

import asyncio
import hashlib
import json
import re
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import NamedTuple
from unittest.mock import Mock

import httpx
import pytest
from pydantic import ValidationError

from cowork.capability_tokens import CapabilityRecord, SessionScope
from cowork.coding.engines.codex_history import REPLACES_EARLIER, developer_texts
from cowork.factory import codex_hook_adapter, codex_permission_asks, codex_rollout, events, hosted_tabs, stop_commands
from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.ask_records import Ask, AskQuestion
from cowork.factory.codex_hook_adapter import request_failure
from cowork.factory.codex_hook_adapter import store_hook as store_codex_hook
from cowork.factory.codex_hook_inputs import CODEX_HOOK_INPUT, permission_match_key
from cowork.factory.codex_permission_asks import codex_permissions, permission_ask_id
from cowork.factory.codex_rollout import reset_time
from cowork.factory.contract import CODEX_PERMISSION_HOLD_SECONDS, WRAP_UP_TEXT, HostedTabExit, HostedTabSpawned
from cowork.factory.coordinator_notes import with_coordinator_notes
from cowork.factory.credentials import HOOK_TOKEN_HEADER, HOOKS_PATH, MCP_HOOKS_PATH, MCP_TOKEN_HEADER
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event
from cowork.factory.hooks import ReceivedHook
from cowork.factory.launch_frame import FACTORY_SAFETY_RULES
from cowork.factory.mcp_bridge import QUESTION_DELIVERED, QUESTION_RECEIPT_HEADER
from cowork.factory.models import AskRow
from cowork.factory.records import launch_pick
from cowork.factory.write_path import write_transaction
from tests.factory.both_ways_standards import CASES, _fit_kind, _go, case_id
from tests.factory.test_claude_hook_integration import rows
from tests.factory.test_codex_permission_asks import ALLOW, DENY, recorded_calls
from tests.factory.test_codex_tab import CODEX_CONVERSATION, PID, codex_spawn
from tests.factory.test_factory_hooks_transport import BEARER
from tests.factory.test_factory_hooks_transport import sidecar as desktop_sidecar
from tests.factory.test_launch_go import OWNER, store  # noqa: F401 - pytest fixture
from tests.factory.test_otlp_receiver import _attribute, _export, _register, _token

sidecar = desktop_sidecar
pytestmark = pytest.mark.skipif(sys.platform not in {"linux", "darwin"}, reason="Unix desktop hook socket")

SESSION = "codex-hook-replay"
NEXT = "019a1111-1111-7111-a111-111111111111"
TURN = "019a2222-2222-7222-a222-222222222222"
FIXTURES = Path(__file__).with_name("fixtures")
USAGE_LIMIT = "You’ve hit your usage limit. Upgrade to Pro (https://chatgpt.com/explore/pro)"
MCP_CLIENT = "c" * 32
SUBAGENT = "019a3333-3333-7333-a333-333333333333"


def launch(home, *, trust_step=False, model=None, telemetry="cowork"):
    pick = events.HarnessPick(harness="codex_tab", mode="manual", model=model)
    return append_event(db_uri=home.db_uri, event=events.SessionLaunching(
        user_id="owner", project_id="project", session_id=SESSION, work_item_id="item",
        harness="codex_tab", source="launcher", data=events.SessionLaunchingData(
            name="Codex replay", mode="manual", flow_agent="build", telemetry=telemetry, trust_step=trust_step,
            model=model, harness_version="0.173.0", launch=launch_pick(launched=pick), started_by="user",
        ),
    )).row.seq


def capture(name):
    """The records of one recorded Codex 0.173.0 run, in the order Codex sent them."""
    return [json.loads(line) for line in (FIXTURES / f"codex_0_173_{name}.jsonl").read_text().splitlines()]


def recorded_hooks(name):
    """The hook inputs of a recorded run of asks, in the order Codex sent them."""
    return [record["hook"] for record in capture(name) if "hook" in record]


def recorded_requests(name):
    """The arguments of a recorded run's ``permission_request`` calls, in the order Codex made them."""
    return [record["permission_request"] for record in capture(name) if "permission_request" in record]


class Call(NamedTuple):
    """A ``permission_request`` call Codex made through the hooks bridge, and the ask it opened."""

    request_id: int
    ask_id: str
    reply: asyncio.Task[httpx.Response]


async def register_bridge(server):
    """Register the session's hooks and telemetry tokens, and the ``mcp`` token its hooks bridge sends."""
    await _register(server=server, session=SESSION)
    digest = hashlib.sha256(_token(session=SESSION, purpose="mcp").encode()).hexdigest()
    response = await server.api.put(f"/api/v1/factory/sessions/{SESSION}/tokens", headers=BEARER, json={"mcp": digest})
    assert response.status_code == 204, response.text


async def bridge_post(server, message):
    """Relay one message to the hooks bridge's private route, as ``cowork-mcp hooks`` does."""
    return await server.hooks.post(MCP_HOOKS_PATH, json=message, headers={
        MCP_TOKEN_HEADER: _token(session=SESSION, purpose="mcp"), "X-Cowork-MCP-Client": MCP_CLIENT,
    })


async def call_permission(server, home, seq, request, *, request_id, thread=None):
    """Make Codex's ``permission_request`` call through the hooks bridge's route, as ``Tab.call`` does in
    test_codex_permission_asks, and return it once its card opened. Codex names the calling thread in
    ``_meta.threadId``: the conversation itself for the writer's own call (``codex_0_173_permission_*``)."""
    reply = asyncio.create_task(bridge_post(server, {
        "jsonrpc": "2.0", "id": request_id, "method": "tools/call", "params": {
            "_meta": {"threadId": thread or request["session_id"]}, "name": "permission_request", "arguments": request,
        },
    }))
    scope = SessionScope(db_uri=home.db_uri, user_id="owner", project_id="project", work_item_id="item",
                         harness="codex_tab", flow_agent="build", launch_mode=None, launch_seq=seq)
    ask_id = permission_ask_id(scope=scope, session_id=SESSION, client=MCP_CLIENT, request_id=request_id)
    for _ in range(500):
        if home.rows(sql="SELECT 1 FROM asks WHERE ask_id=?", parameters=(ask_id,)):
            return Call(request_id, ask_id, reply)
        await asyncio.sleep(0.01)
    raise AssertionError("the call opened no ask")


def hook_output(response):
    """The call's text result, which is the hook output Codex reads: empty for no decision."""
    assert response.status_code == 200, response.text
    return response.json()["result"]["content"][0]["text"]


async def run_out(home, call):
    """The call's hold runs out, as ``CodexPermissions.ask`` settles it at its deadline: the card turns to the tab, and
    the call returns no decision, so Codex shows its own prompt. Return the call's hook output."""
    later = datetime.now(UTC) + timedelta(seconds=CODEX_PERMISSION_HOLD_SECONDS + 1)
    await asyncio.to_thread(get_ask_broker(db_uri=home.db_uri).settle_deadlines, ask_ids=[call.ask_id], now=later)
    return hook_output(await asyncio.wait_for(call.reply, 5))


async def confirm_receipt(server, call):
    """The bridge's receipt that it wrote the call's hook output to Codex."""
    response = call.reply.result()
    accepted = await bridge_post(server, {"jsonrpc": "2.0", "method": QUESTION_DELIVERED, "params": {
        "requestId": call.request_id, "receipt": response.headers[QUESTION_RECEIPT_HEADER],
    }})
    assert accepted.status_code == 202


async def answer(server, home, call, decision, *, receipt=True):
    """Answer the call's card in the Inbox, and return the hook output the call returns. The bridge sends its receipt
    once it wrote the output to Codex, unless the receipt is lost."""
    await asyncio.to_thread(get_ask_broker(db_uri=home.db_uri).answer, ask_id=call.ask_id, body={"decision": decision})
    output = hook_output(await asyncio.wait_for(call.reply, 5))
    if receipt:
        await confirm_receipt(server, call)
    return output


def relayed(hook):
    """The hook as Cowork's relay posts it, which adds its shim's start to every hook body."""
    return {**hook, "started_at": datetime.now(UTC).isoformat()}


async def replay_asks(server, home, seq, name):
    """Replay a recorded run of asks: each hook through the socket as Cowork's relay posts it, and each
    ``permission_request`` call through the hooks bridge's route. A ``null`` reply is the call's hold running out,
    and an allow or a deny is the Inbox's answer. Return the calls and their hook outputs."""
    calls, outputs = [], []
    for record in capture(name):
        if "hook" in record:
            await post(server, relayed(record["hook"]))
        elif "permission_request" in record:
            calls.append(await call_permission(server, home, seq, record["permission_request"],
                                               request_id=len(calls) + 1))
        elif record["reply"] is None:
            outputs.append(await run_out(home, calls[-1]))
        else:
            decision = "allow_once" if record["reply"] == "allow" else "deny"
            outputs.append(await answer(server, home, calls[-1], decision))
    return calls, outputs


def named(home, calls, names):
    """``stored_asks``, each named by the call that opened it."""
    by_id = dict(zip([call.ask_id for call in calls], names, strict=True))
    return [(by_id[ask[0]], *ask[1:]) for ask in stored_asks(home)]


def stored_asks(home):
    """Each ask of the session, in the order they opened: its id, kind, state, where it was answered, the decision,
    the answer's length, whether an answer was sent, and its hook mark."""
    return [(*row[:-1], home.stored_json(row[-1])) for row in home.rows(
        sql="SELECT ask_id, kind, state, answered_in, decision, answer_chars, sent_at IS NOT NULL, hook_match "
            "FROM asks WHERE session_id=? ORDER BY opened_seq",
        parameters=(SESSION,),
    )]


def batch(conversation, *, name="codex.conversation_starts"):
    return {"resourceLogs": [{"scopeLogs": [{"logRecords": [{
        "body": {"stringValue": "not-for-the-journal"},
        "attributes": [_attribute(key="event.name", value=name), _attribute(key="conversation.id", value=conversation),
                       _attribute(key="workspace", value="not-for-the-journal")],
    }]}]}]}


async def post(server, payload, *, context=None, session=SESSION):
    response = await server.hooks.post(
        HOOKS_PATH, headers={HOOK_TOKEN_HEADER: _token(session=session, purpose="hooks")}, json=payload,
    )
    expected = {"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": context}} if context else {}
    assert (response.status_code, response.json()) == (200, expected), response.text


async def replay(server, payloads):
    for payload in payloads:
        await post(server, payload)


async def hook(server, name, *, conversation=CODEX_CONVERSATION, **fields):
    await post(server, {"session_id": conversation, "hook_event_name": name, **fields})


def tab_id(home):
    return home.rows(sql="SELECT harness_session_id FROM factory_hosted_tabs WHERE tab_id=?", parameters=(SESSION,))


def recorded(home):
    # The shared measurement writer can append a usage.request between two hook events.
    return [row for row in rows(home=home, session_id=SESSION) if row[0] != "usage.request"]


def kinds(home):
    return [kind for kind, _, _ in recorded(home)]


def projection(home):
    (stored,), = home.rows(sql="SELECT projection FROM factory_session_rows WHERE session_id=?", parameters=(SESSION,))
    return home.stored_json(stored)


def register_tab(home, seq, **spawned):
    hosted_tabs.record_spawned(db_uri=home.db_uri, session_id=SESSION, expected_seq=seq,
                               spawned=HostedTabSpawned.model_validate({**codex_spawn(), **spawned}))


def write_launch_memory(home, session_id, text):
    path = home / "factory" / "sessions" / session_id / "memory.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(0o600)
    return path


@pytest.mark.parametrize("case", [case for case in CASES if case.harness == "codex_tab" and not case.memory_enabled],
                         ids=case_id)
async def test_session_start_delivers_the_factory_rules_from_each_go(sidecar, store, stored_memory_enabled, monkeypatch, case):
    """Ship the actual go's memory.md through the authenticated hook, with no standards or team skills installed."""
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    stored_memory_enabled("false")
    _fit_kind(store, case.flow_agent)
    start, _ = capture("memory_session_starts")
    async with sidecar() as server:
        launched, session_id = await _go(client=server.api, store=store, case=case)
        assert FACTORY_SAFETY_RULES in launched.memory_md
        write_launch_memory(store.home, session_id, launched.memory_md)
        await _register(server=server, session=session_id)
        await post(server, start, context=launched.memory_md, session=session_id)


async def test_session_start_and_compaction_return_the_authenticated_launch_snapshot(sidecar, factory_home):
    start, compact = capture("memory_session_starts")
    markdown = "Global profile\n" + "- Use the project’s naming rules.\n" * 800 + "Project’s final rule.\n"
    launch(factory_home)
    # The Codex conversation id in the payload is independent of the Cowork session id on the credential.
    write_launch_memory(factory_home.home, start["session_id"], "Another session’s memory")
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await post(server, start)
        file = write_launch_memory(factory_home.home, SESSION, "")
        await post(server, start)
        file.write_text(markdown, encoding="utf-8")
        await post(server, start, context=markdown)
        await post(server, start, context=markdown)
        assert kinds(factory_home) == ["session.started"]
        precompact = next(row for row in capture("subagent_and_compact") if row["hook_event_name"] == "PreCompact")
        await post(server, {**precompact, "session_id": start["session_id"], "model": start["model"]})
        # The recorded rollout isn't on this machine, so the answer says that it replaces any copy still there.
        await post(server, compact, context=REPLACES_EARLIER + markdown)
        # The relaunched session uses the same folder. An earlier process may retry while its token still exists.
        launch(factory_home)
        file.write_text("Private to the next launch.", encoding="utf-8")
        await post(server, start)
    assert kinds(factory_home) == ["session.started", "compacted"]
    assert "Project’s final rule" not in str(recorded(factory_home))


async def test_a_resumed_conversation_gets_its_memory_only_when_it_holds_no_current_copy(
    sidecar, factory_home, tmp_path, monkeypatch,
):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    path = rollout(tmp_path)
    launch(factory_home)
    file = write_launch_memory(factory_home.home, SESSION, "Rules “one”.\n")

    def write(*texts):
        with path.open("a", encoding="utf-8") as stream:
            stream.writelines(developer_line(text) for text in texts)

    async with sidecar() as server:
        await _register(server=server, session=SESSION)

        async def start(source, context):
            await post(server, {"session_id": CODEX_CONVERSATION, "hook_event_name": "SessionStart", "source": source,
                                "transcript_path": str(path)}, context=context)

        await start("startup", "Rules “one”.\n")
        write("<permissions instructions>", "Rules “one”.\n")
        await start("resume", None)
        file.write_text("Rules two.", encoding="utf-8")
        await start("resume", REPLACES_EARLIER + "Rules two.")
        write(REPLACES_EARLIER + "Rules two.")
        await start("resume", None)
        # The first text again: its old copy is there, and the newest copy says something else.
        file.write_text("Rules “one”.\n", encoding="utf-8")
        await start("resume", REPLACES_EARLIER + "Rules “one”.\n")
        with path.open("a", encoding="utf-8") as stream:
            stream.write(compacted_line())
        await start("compact", "Rules “one”.\n")
        write("Rules “one”.\n")
        await start("compact", None)
        path.unlink()
        await start("resume", REPLACES_EARLIER + "Rules “one”.\n")


async def test_session_start_retry_after_new_only_returns_memory_to_the_current_conversation(sidecar, factory_home):
    first, _ = capture("memory_session_starts")
    next_start = capture("plan_and_tools")[0]
    launch(factory_home)
    memory = "Private launch rules"
    write_launch_memory(factory_home.home, SESSION, memory)
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await post(server, first, context=memory)
        await post(server, next_start, context=memory)
        await post(server, first)
        await post(server, next_start, context=memory)
    assert projection(factory_home)["harness_session_id"] == next_start["session_id"]


@pytest.mark.parametrize("bad_file", ["symlink", "hardlink", "linked_folder", "public", "wrong_owner", "oversize", "invalid_utf8"])
async def test_session_start_ignores_unreadable_or_nonprivate_memory(sidecar, factory_home, bad_file, monkeypatch):
    from cowork.factory.hooks import MAX_HOOK_BYTES

    launch(factory_home)
    root = factory_home.home
    other = write_launch_memory(root, NEXT, "Only for the other session")
    memory = other.parent.parent / SESSION / "memory.md"
    if bad_file == "linked_folder":
        memory.parent.symlink_to(other.parent, target_is_directory=True)
    else:
        memory.parent.mkdir()
        if bad_file == "symlink":
            memory.symlink_to(other)
        elif bad_file == "hardlink":
            memory.hardlink_to(other)
        else:
            memory.write_bytes(b"\xff" if bad_file == "invalid_utf8" else b"Memory")
            memory.chmod(0o644 if bad_file == "public" else 0o600)
            if bad_file == "wrong_owner":
                # Only the snapshot reader sees a different uid. The private listener still verifies its real peer.
                reader_os = Mock(wraps=codex_hook_adapter.os)
                reader_os.name = codex_hook_adapter.os.name
                reader_os.geteuid.return_value = memory.stat().st_uid + 1
                monkeypatch.setattr(codex_hook_adapter, "os", reader_os)
            if bad_file == "oversize":
                with memory.open("ab") as stream:
                    stream.truncate(MAX_HOOK_BYTES + 1)
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await post(server, capture("plan_and_tools")[0])
    assert kinds(factory_home) == ["session.started"]


async def test_conversation_start_before_registration_hooks_new_compact_and_stale_export(sidecar, factory_home):
    seq = launch(factory_home)
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        for export in (batch("malformed"), batch(NEXT, name="codex.api_request")):
            await _export(server=server, session=SESSION, batch=export)
        assert not recorded(factory_home)
        await _export(server=server, session=SESSION, batch=batch(CODEX_CONVERSATION))
        register_tab(factory_home, seq)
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


async def test_recorded_plan_session_maps_every_hook_and_keeps_question_answers_as_lengths(sidecar, factory_home):
    session = capture("plan_and_tools")
    conversation = session[0]["session_id"]
    launch(factory_home, model="gpt-6.1-terra")
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await replay(server, session)
    journal = recorded(factory_home)
    requests = ["model_request.observed"] * 2
    assert [kind for kind, _, _ in journal] == [
        "session.started", "turn.started", *requests, "turn.ended",
        "turn.started", *requests, "turn.ended",
        # The recorded run switched to gpt-6-luna with /model before this prompt. Its Plan mode question opens a
        # card only the tab answers, which the question's PostToolUse closes.
        "turn.started", "model.changed", "model_request.observed", "tool.requested", "ask.opened",
        "model_request.observed", "tool.used", "ask.answered", *requests, "turn.ended",
        "turn.started", *requests, "tool.used", *requests, "turn.ended",
    ]
    # An ask's events name no conversation.
    assert {conversation_id for kind, conversation_id, _ in journal if not kind.startswith("ask.")} == {conversation}
    assert [data["turn_index"] for kind, _, data in journal if kind == "turn.ended"] == [1, 2, 3, 4]
    changed, = [data for kind, _, data in journal if kind == "model.changed"]
    assert changed == {"from_model": "gpt-6.1-terra", "to_model": "gpt-6-luna", "by": "tab"}
    question, shell = [data for kind, _, data in journal if kind == "tool.used"]
    assert question["tool_name"] == "request_user_input"
    assert question["input"] == {"answer_chars": []}
    assert json.loads(question["output"]) == {"answer_chars": [len("Adds two numbers.")]}
    assert "Which wording" not in str(journal) and "Names the returned expression" not in str(journal)
    assert (shell["tool_name"], shell["input"], shell["output"]) == ("Bash", {"command": "echo v >> probe-v.txt"}, "")
    opened, = [data for kind, _, data in journal if kind == "ask.opened"]
    assert (opened["kind"], opened["summary"], opened["harness"], opened["answerable_in"], opened["questions"]) == (
        "question", "request_user_input", "codex_tab", ["tab"], [],
    )
    assert (opened["tool_name"], opened["tool_use_id"]) == ("request_user_input", session[11]["tool_use_id"])
    # A plain id, which the desktop sends in the ask's URL as it is.
    assert re.fullmatch(r"codex-question-[0-9a-f]{64}", opened["ask_id"])
    answered, = [data for kind, _, data in journal if kind == "ask.answered"]
    assert (answered["ask_id"], answered["answered_in"], answered["answer_chars"]) == (
        opened["ask_id"], "tab", len("Adds two numbers."),
    )
    assert [ask[:6] for ask in stored_asks(factory_home)] == [
        (opened["ask_id"], "question", "answered_in_tab", "tab", None, len("Adds two numbers.")),
    ]
    row = projection(factory_home)
    assert (row["state"], row["watch_level"], row["pick"]["model"]) == ("idle", "full", "gpt-6-luna")


async def test_recorded_subagent_network_failures_and_compaction_open_no_limit_and_no_writer_turn(sidecar, factory_home):
    session = capture("subagent_and_compact")
    launch(factory_home, model="gpt-6-luna")
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await replay(server, session)
    journal = recorded(factory_home)
    # Must stay free: a dropped proxy or connection is a failure Codex retries, not a limit or a spend cap.
    assert not {"limit.reached", "failed", "model.changed"} & {kind for kind, _, _ in journal}
    failed = [data for kind, _, data in journal if kind == "model_request.observed" and data["phase"] == "failed"]
    assert len(failed) == 12 and "Proxy connection" not in str(journal)
    assert [data["turn_index"] for kind, _, data in journal if kind == "turn.started"] == [1, 2]
    subagent = [data for kind, _, data in journal if kind == "subagent.started"]
    assert subagent == [{"agent_id": "01a23654-889b-72f2-835a-3b267769964a", "agent_type": "default"}]
    assert [data.get("from_agent", False) for kind, _, data in journal if kind == "tool.used"] == [False, True, False]
    assert kinds(factory_home)[-3:] == ["compacted", "model_request.observed", "model_request.observed"]
    assert [data["kind"] for kind, _, data in journal[-2:]] == ["foreground_compaction"] * 2


async def test_recorded_interrupt_ends_the_turn_and_session_end_waits_for_the_exit(sidecar, factory_home):
    launch(factory_home, model="gpt-6-luna")
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await replay(server, capture("interrupt"))
    journal = recorded(factory_home)
    assert [kind for kind, _, _ in journal] == [
        "session.started", "turn.started", "model_request.observed", "model_request.observed", "turn.ended",
    ]
    assert (journal[-1][2]["turn_index"], journal[-1][2]["reason"]) == (1, "interrupt")


def tool_marks(home):
    """Each stored tool step's id and its ``partial_fields`` column as Python, in ``seq`` order."""
    return [(tool_use_id, home.stored_json(marks)) for tool_use_id, marks in home.rows(sql="""
        SELECT data ->> 'tool_use_id', partial_fields FROM factory_events
        WHERE session_id=? AND kind='tool.used' ORDER BY seq
    """, parameters=(SESSION,))]


async def test_a_tool_output_the_mapping_or_the_append_cuts_is_marked(sidecar, factory_home):
    """The mapping keeps 100 of 150 file names in a structured response, whose JSON the append then stores
    whole, so only the mapping's cut can mark it."""
    launch(factory_home)
    names = [f"file-{index}.txt" for index in range(150)]
    shell = next(payload for payload in capture("plan_and_tools") if payload.get("tool_name") == "Bash")
    shell = {**shell, "session_id": CODEX_CONVERSATION, "turn_id": TURN, "model": "gpt-5.5"}
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await hook(server, "SessionStart", source="startup")
        await hook(server, "UserPromptSubmit", turn_id=TURN, prompt="List the files")
        await post(server, {**shell, "tool_use_id": "listed", "tool_name": "mcp__files__list",
                            "tool_input": {"pattern": "*.txt"}, "tool_response": {"files": names}})
        await post(server, {**shell, "tool_use_id": "short", "tool_name": "mcp__files__list",
                            "tool_input": {"pattern": "*.md"}, "tool_response": {"files": names[:3]}})
        await post(server, {**shell, "tool_use_id": "long", "tool_response": "界" * 3500})
    assert tool_marks(factory_home) == [("listed", ["output"]), ("short", []), ("long", ["output"])]
    listed = next(data for kind, _, data in recorded(factory_home) if kind == "tool.used")
    assert json.loads(listed["output"]) == {"files": names[:100]}


def go_start_line(home, line):
    """A go whose launch is this tab, with the line it starts the agent on."""
    with write_transaction(db_uri=home.db_uri) as db:
        db.add(AskRow(ask_id="go", kind="next_agent", harness="codex_tab", source="window", user_id="owner",
                      project_id="project", work_item_id="item", summary="Plan", questions=[], parts=[], secret=False,
                      rules=[], messages_unchecked=False, changes=[], files=[], answerable_in=[], state="closed",
                      opened_at=datetime.now(UTC), launch_session_id=SESSION, go_start_line=line))


#: Plan's first start line on a work item the coordinator prepared. Its notes are an agent's words.
WITH_NOTES = with_coordinator_notes(
    start_line="Plan on work item 3f2a1c (feature).", notes="Keep the old API.", harness="codex_tab",
)


@pytest.mark.parametrize(("line", "spans"), [
    ("Plan on work item 3f2a1c (feature).", [{"start": 0, "end": 35, "origin": "start_line"}]),
    ("Plan on work item 3f2a1c (feature).\nKeep the old API.",
     [{"start": 0, "end": 35, "origin": "start_line"}, {"start": 36, "end": 53, "origin": "typed"}]),
    (WITH_NOTES, [{"start": 0, "end": len(WITH_NOTES), "origin": "start_line"}]),
])
async def test_the_go_start_line_opens_a_codex_tabs_first_turn(sidecar, factory_home, line, spans):
    """As in a Claude Code tab, the go's line opens the first turn, its note typed, and a later turn is the person's. The
    coordinator's notes in the line are never the person's."""
    launch(factory_home)
    go_start_line(factory_home, line)
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await hook(server, "SessionStart", source="startup")
        await hook(server, "UserPromptSubmit", turn_id=TURN, prompt=line)
        await hook(server, "Stop", turn_id=TURN, last_assistant_message="done")
        await hook(server, "UserPromptSubmit", turn_id=NEXT, prompt=line)
    turns = [data for kind, _, data in recorded(factory_home) if kind == "turn.started"]
    assert [(turn["opened_by"], turn["spans"]) for turn in turns] == [("start_line", spans), ("user", [])]


async def test_tools_model_retries_turns_and_interrupt(sidecar, factory_home):
    launch(factory_home)
    model = dict(turn_id=TURN, request_id="request", thread_id=CODEX_CONVERSATION, model="gpt-5.5",
                 kind="sampling", attempt_number=1)
    answer = "use the staging bucket"
    shell = next(payload for payload in capture("plan_and_tools") if payload.get("tool_name") == "Bash")
    shell = {**shell, "session_id": CODEX_CONVERSATION, "model": "gpt-5.5"}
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
        fixture = FIXTURES / "codex_tab_mcp_result.json"
        reply = await server.hooks.post(HOOKS_PATH, headers={HOOK_TOKEN_HEADER: _token(session=SESSION, purpose="hooks")},
                                        content=fixture.read_bytes())
        assert (reply.status_code, reply.json()) == (200, {})
        # Codex reports every shell call as Bash with a string command: a long output keeps its first 8 KiB.
        await post(server, {**shell, "turn_id": TURN, "tool_use_id": "ls", "tool_response": "界" * 3500})
        await hook(server, "SubagentStart", turn_id=TURN, agent_id=NEXT, agent_type="explorer")
        await hook(server, "Interrupt", turn_id=TURN)
        await hook(server, "UserPromptSubmit", turn_id=NEXT, prompt="continue")
        await hook(server, "Stop", turn_id=NEXT, last_assistant_message="done")
        await post(server, {**shell, "turn_id": NEXT, "tool_use_id": "sensitive",
                            "tool_input": {"command": "sample --password fixture-value"}, "tool_response": "fixture-value"})
    journal = recorded(factory_home)
    # The question's card waits until the Interrupt, since the PostToolUse calls that follow it belong to other
    # tools.
    assert [kind for kind, _, _ in journal] == [
        "session.started", "turn.started", "model_request.observed", "model_request.observed", "model_request.observed",
        "tool.requested", "ask.opened", "tool.used", "tool.used", "subagent.started", "turn.ended", "ask.answered",
        "turn.started", "turn.ended", "tool.used",
    ]
    assert [journal[i][2]["phase"] for i in (2, 3, 4)] == ["started", "failed", "completed"]
    assert answer not in str(journal) and "private connection error" not in str(journal)
    assert journal[7][2]["input"] == {"answer_chars": []}
    assert json.loads(journal[7][2]["output"]) == {"answer_chars": [22]}
    assert journal[8][2]["input"] == {"command": "echo v >> probe-v.txt"}
    assert journal[8][2]["output"] == "界" * (8192 // 3)
    assert journal[-1][2]["input"] == {"command": "[redacted]"} and journal[-1][2]["output"] == "[redacted]"
    assert "fixture-value" not in str(journal)
    assert [(journal[i][2]["turn_index"], journal[i][2]["reason"]) for i in (10, 13)] == [(1, "interrupt"), (2, "stop")]
    assert (journal[11][2]["answered_in"], journal[11][2]["answer_chars"]) == ("tab", None)


async def test_unexpected_tool_input_and_request_status_cost_only_their_own_field(sidecar, factory_home):
    launch(factory_home)
    request = {"turn_id": TURN, "request_id": "request", "thread_id": CODEX_CONVERSATION, "kind": "sampling",
               "attempt_number": 1}
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await hook(server, "SessionStart", source="startup")
        await hook(server, "PostToolUse", turn_id=TURN, tool_name="apply_patch", tool_use_id="patch",
                   tool_input="*** Begin Patch", tool_response="Done")
        for status in ("cancelled", "incomplete"):
            await hook(server, "PostModelRequest", **request, status=status)
    journal = recorded(factory_home)
    assert [kind for kind, _, _ in journal] == ["session.started", "tool.used"]
    assert journal[-1][2]["input"] == {"input": "*** Begin Patch"}


async def test_a_plan_questions_pre_tool_use_without_its_input_still_opens_the_card(sidecar, factory_home):
    """No reader takes a PreToolUse's input, so a body without it keeps its event and its question card."""
    launch(factory_home)
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await hook(server, "SessionStart", source="startup")
        await hook(server, "UserPromptSubmit", turn_id=TURN, prompt="Plan the change")
        await hook(server, "PreToolUse", turn_id=TURN, tool_name="request_user_input", tool_use_id="question")
    assert kinds(factory_home)[-2:] == ["tool.requested", "ask.opened"]
    assert [ask[1:3] for ask in stored_asks(factory_home)] == [("question", "open")]


def test_a_post_tool_use_without_its_input_is_refused():
    """The close rule keys a permission card on the input of the call's PostToolUse, so a PostToolUse needs it."""
    with pytest.raises(ValidationError):
        CODEX_HOOK_INPUT.validate_python({
            "session_id": CODEX_CONVERSATION, "hook_event_name": "PostToolUse", "turn_id": TURN, "tool_name": "Bash",
            "tool_use_id": "run",
        })


def test_a_shell_calls_permission_key_leaves_out_the_models_description():
    """Codex's PermissionRequest for a shell call adds the model's description, which the call's PostToolUse lacks.
    Any other tool sends both hooks the same input, so all of it counts."""
    request, used = recorded_requests("tab_asks")[1], recorded_hooks("tab_asks")[9]
    assert ("description" in request["tool_input"], "description" in used["tool_input"]) == (True, False)
    assert permission_match_key("Bash", request["tool_input"]) == permission_match_key("Bash", used["tool_input"])
    assert permission_match_key("Bash", recorded_requests("tab_asks")[0]["tool_input"]) != permission_match_key(
        "Bash", used["tool_input"],
    )
    issue = {"id": "ISSUE-1"}
    assert permission_match_key("mcp__tracker__get_issue", issue) == permission_match_key(
        "mcp__tracker__get_issue", {"id": "ISSUE-1"},
    )
    for other_tool, other_input in [("mcp__tracker__get_issue", {**issue, "fields": "title"}),
                                    ("mcp__tracker__get_issue", {"id": "ISSUE-2"}),
                                    ("mcp__notes__get_issue", issue)]:
        assert permission_match_key(other_tool, other_input) != permission_match_key("mcp__tracker__get_issue", issue)


async def test_recorded_tab_asks_close_where_and_when_the_agent_moved_past_them(sidecar, factory_home):
    """The recorded run's four escalations: no decision for p1, whose prompt the user's Esc rejected, nor for p2,
    which the Terminal's yes ran, then an allow for o-allow and a deny for o-deny. p2's run reported its PostToolUse
    only after the thread's next sampling request, which closed the card, so that PostToolUse closes nothing."""
    seq = launch(factory_home, model="gpt-6-luna")
    async with sidecar() as server:
        await register_bridge(server)
        calls, outputs = await replay_asks(server, factory_home, seq, "tab_asks")
    names = ["ask-1", "ask-2", "ask-3", "ask-4"]
    asks = named(factory_home, calls, names)
    assert [ask[:7] for ask in asks] == [
        ("ask-1", "permission", "answered_in_tab", "tab", None, None, False),
        ("ask-2", "permission", "answered_in_tab", "tab", None, None, False),
        ("ask-3", "permission", "answered", "inbox", "allow_once", None, True),
        ("ask-4", "permission", "answered", "inbox", "deny", None, True),
    ]
    # Only the Esc's close says that no key in the tab answered.
    assert [ask[7]["interrupted"] for ask in asks] == [True, False, False, False]
    # Permission waits measured on the Codex turns run from the open call to its answer, including Terminal answers.
    waits = factory_home.rows(sql="SELECT waiting_on_person_seconds FROM factory_turn_records ORDER BY turn_index")
    assert sum(seconds for seconds, in waits) > 0
    assert factory_home.rows(sql="SELECT COUNT(*) FROM factory_measurement_ask_windows WHERE resolved_at > began_at") == [(4,)]
    # A call whose hold ran out decides nothing, so Codex shows its own prompt.
    assert outputs == ["", "", ALLOW, DENY]
    # The late PostToolUse paired with the card the request closed.
    assert [ask[7]["run_unreported"] for ask in asks] == [False, False, False, False]
    by_id = dict(zip([call.ask_id for call in calls], names, strict=True))
    flow = [(kind, by_id.get(data.get("ask_id"))) for kind, _, data in recorded(factory_home)
            if kind.startswith("ask.") or kind in {"tool.used", "turn.ended"}
            or (kind == "model_request.observed" and data["phase"] == "started")]
    assert flow == [
        ("model_request.observed", None), ("ask.opened", "ask-1"), ("turn.ended", None), ("ask.answered", "ask-1"),
        ("model_request.observed", None), ("ask.opened", "ask-2"),
        ("model_request.observed", None), ("ask.answered", "ask-2"), ("tool.used", None),
        ("model_request.observed", None), ("turn.ended", None),
        ("model_request.observed", None), ("ask.opened", "ask-3"), ("ask.sent", "ask-3"), ("ask.answered", "ask-3"),
        ("tool.used", None), ("model_request.observed", None), ("turn.ended", None),
        ("model_request.observed", None), ("ask.opened", "ask-4"), ("ask.sent", "ask-4"), ("ask.answered", "ask-4"),
        ("model_request.observed", None), ("turn.ended", None),
    ]
    assert projection(factory_home)["state"] == "idle"


async def test_recorded_sandbox_retries_close_each_ask_once_its_escalated_run_returned(sidecar, factory_home):
    """In the recorded run each git command first failed in the sandbox, whose PostToolUse came before Codex asked to
    run the command outside it. The Terminal's yes then ran it. That run's PostToolUse closes the card, but for the
    first command, whose run reported only after the thread's next sampling request: that request closes the card,
    and the late PostToolUse pairs with it and closes nothing."""
    seq = launch(factory_home, model="gpt-6-luna")
    async with sidecar() as server:
        await register_bridge(server)
        calls, outputs = await replay_asks(server, factory_home, seq, "sandbox_retries")
    assert outputs == ["", "", "", ""]
    journal = recorded(factory_home)
    closes = [(journal[i - 1][0], journal[i - 1][2].get("input"), data["ask_id"])
              for i, (kind, _, data) in enumerate(journal) if kind == "ask.answered"]
    commands = [{"command": request["tool_input"]["command"]} for request in recorded_requests("sandbox_retries")]
    assert closes == [
        ("model_request.observed", None, calls[0].ask_id),
        *[("tool.used", command, call.ask_id) for call, command in zip(calls[1:], commands[1:], strict=True)],
    ]
    first_close = next(i for i, (kind, _, _) in enumerate(journal) if kind == "ask.answered")
    assert (journal[first_close + 1][0], journal[first_close + 1][2]["input"]) == ("tool.used", commands[0])
    asks = stored_asks(factory_home)
    assert {ask[2:4] for ask in asks} == {("answered_in_tab", "tab")}
    assert [ask[7]["run_unreported"] for ask in asks] == [False, False, False, False]
    assert projection(factory_home)["state"] == "idle"


async def test_a_runs_late_post_tool_use_leaves_a_newer_card_for_the_same_command_open(sidecar, factory_home):
    """The recorded p2 turn, whose run reported its PostToolUse only after the thread's next sampling request, which
    closed the card. A command that outlasts its call reports its run in the PostToolUse of a later ``write_stdin``
    poll, so a newer card for the same command can open before that PostToolUse lands. The late PostToolUse pairs
    with the card the request closed, and the newer card, which Codex still prompts for, waits for its own run."""
    hooks = recorded_hooks("tab_asks")
    prompt, own_request, next_request, used = hooks[5], hooks[6], hooks[8], hooks[9]
    assert [hook["hook_event_name"] for hook in (prompt, own_request, next_request, used)] == [
        "UserPromptSubmit", "PreModelRequest", "PreModelRequest", "PostToolUse",
    ]
    request = recorded_requests("tab_asks")[1]
    seq = launch(factory_home, model="gpt-6-luna")
    async with sidecar() as server:
        await register_bridge(server)
        await replay(server, [relayed(hook) for hook in (hooks[0], prompt, own_request)])
        first = await call_permission(server, factory_home, seq, request, request_id=1)
        assert await run_out(factory_home, first) == ""
        await post(server, relayed(next_request))
        second = await call_permission(server, factory_home, seq, request, request_id=2)
        assert await run_out(factory_home, second) == ""
        await post(server, relayed(used))
        asks = named(factory_home, [first, second], ["first", "second"])
        assert [ask[:3] for ask in asks] == [("first", "permission", "answered_in_tab"),
                                            ("second", "permission", "open")]
        assert asks[0][7]["run_unreported"] is False
        assert projection(factory_home)["state"] == "needs_you"
        await post(server, relayed({**used, "tool_use_id": "second-run"}))
    assert [ask[:3] for ask in named(factory_home, [first, second], ["first", "second"])] == [
        ("first", "permission", "answered_in_tab"), ("second", "permission", "answered_in_tab"),
    ]


async def test_only_the_escalated_runs_post_tool_use_closes_the_card(sidecar, factory_home):
    """The sandboxed try's PostToolUse fires about 4 seconds before Codex asks to run the same command outside the
    sandbox. When it reaches Cowork only after the card turned to the tab, its relay's start shows that it came first.
    The PostToolUse of another command, ``git checkout part-1`` from later in the run, leaves the card too."""
    hooks = recorded_hooks("sandbox_retries")
    request = recorded_requests("sandbox_retries")[0]
    command = {"command": request["tool_input"]["command"]}
    sandboxed, escalated = [hook for hook in hooks if hook.get("tool_input") == command]
    other = next(hook for hook in hooks if hook.get("tool_input") == {"command": "git checkout part-1"})
    seq = launch(factory_home, model="gpt-6-luna")
    async with sidecar() as server:
        await register_bridge(server)
        await replay(server, hooks[:2])
        started = datetime.now(UTC) - timedelta(seconds=4)
        call = await call_permission(server, factory_home, seq, request, request_id=1)
        assert await run_out(factory_home, call) == ""
        await replay(server, [{**sandboxed, "started_at": started.isoformat()}, other])
        assert [ask[1:4] for ask in stored_asks(factory_home)] == [("permission", "open", None)]
        await post(server, escalated)
    assert [ask[1:4] for ask in stored_asks(factory_home)] == [("permission", "answered_in_tab", "tab")]


async def test_a_turn_end_closes_only_the_cards_that_opened_before_its_hook_started(sidecar, factory_home):
    """A Stop that reaches Cowork after a card opened, from a relay that started before the card, ended the agent's
    turn before the card's call, so the card waits for that call."""
    hooks = recorded_hooks("tab_asks")
    prompt, used, stop = hooks[5], hooks[9], hooks[13]
    assert [hook["hook_event_name"] for hook in (prompt, used, stop)] == ["UserPromptSubmit", "PostToolUse", "Stop"]
    seq = launch(factory_home, model="gpt-6-luna")
    async with sidecar() as server:
        await register_bridge(server)
        await replay(server, [hooks[0], prompt])
        started = datetime.now(UTC) - timedelta(seconds=1)
        call = await call_permission(server, factory_home, seq, recorded_requests("tab_asks")[1], request_id=1)
        await post(server, {**stop, "started_at": started.isoformat()})
        assert [ask[1:3] for ask in stored_asks(factory_home)] == [("permission", "open")]
        # The hold ran out, and the Terminal's yes ran the command.
        assert await run_out(factory_home, call) == ""
        await post(server, used)
    assert [ask[1:4] for ask in stored_asks(factory_home)] == [("permission", "answered_in_tab", "tab")]


async def test_after_a_restart_the_calls_post_tool_use_closes_its_card(sidecar, factory_home):
    """The recorded p2 turn, with a sidecar restart while Codex holds the call for the Inbox. The call ended with the
    previous process, so Codex shows its own prompt, and only the tab answers the card. The Terminal's yes then runs
    the command, and the call's PostToolUse closes the card."""
    hooks = recorded_hooks("tab_asks")
    prompt, used = hooks[5], hooks[9]
    assert [hook["hook_event_name"] for hook in (prompt, used)] == ["UserPromptSubmit", "PostToolUse"]
    seq = launch(factory_home, model="gpt-6-luna")
    async with sidecar() as server:
        await register_bridge(server)
        await replay(server, [hooks[0], prompt])
        call = await call_permission(server, factory_home, seq, recorded_requests("tab_asks")[1], request_id=1)
        await asyncio.to_thread(get_ask_broker(db_uri=factory_home.db_uri).recover)
        assert hook_output(await asyncio.wait_for(call.reply, 5)) == ""
        assert [(state, factory_home.stored_json(where)) for state, where in factory_home.rows(
            sql="SELECT state, answerable_in FROM asks WHERE ask_id=?", parameters=(call.ask_id,),
        )] == [("open", ["tab"])]
        await post(server, used)
    assert [ask[1:4] for ask in stored_asks(factory_home)] == [("permission", "answered_in_tab", "tab")]


async def test_an_esc_while_the_inbox_holds_the_call_closes_the_card_and_returns_the_call(sidecar, factory_home):
    """The recorded p1 escalation's Esc, while the Inbox still holds its ``permission_request`` call: the Interrupt
    closes the card in the tab and releases the hold, so the call returns with no decision."""
    hooks = recorded_hooks("tab_asks")
    interrupt = next(hook for hook in hooks if hook["hook_event_name"] == "Interrupt")
    seq = launch(factory_home, model="gpt-6-luna")
    async with sidecar() as server:
        await register_bridge(server)
        await replay(server, hooks[:2])
        call = await call_permission(server, factory_home, seq, recorded_requests("tab_asks")[0], request_id=1)
        assert projection(factory_home)["state"] == "needs_you"
        await post(server, interrupt)
        assert hook_output(await asyncio.wait_for(call.reply, 5)) == ""
    asks = stored_asks(factory_home)
    assert [ask[1:7] for ask in asks] == [("permission", "answered_in_tab", "tab", None, None, False)]
    assert asks[0][7]["interrupted"] is True
    assert [kind for kind, _, _ in recorded(factory_home)][-2:] == ["turn.ended", "ask.answered"]
    assert projection(factory_home)["state"] == "idle"


@pytest.mark.parametrize("receipt", ["late", "lost"])
async def test_a_sent_answer_waits_for_its_receipt_through_the_calls_post_tool_use_and_the_turns_end(
    sidecar, factory_home, monkeypatch, receipt,
):
    """The recorded o-allow turn, with the bridge's receipt late or lost: the Inbox's allow reached the call, so
    neither the call's PostToolUse nor the Stop is an answer in the tab. A late receipt closes the card as answered.
    Those hooks showed that the agent moved past the card, so a lost receipt closes it in the tab, where Codex shows
    no prompt, rather than returning it there."""
    # The test decides when the receipt is lost.
    monkeypatch.setattr(codex_permission_asks, "RECEIPT_TIMEOUT_SECONDS", 600)
    hooks = recorded_hooks("tab_asks")
    prompt, used, stop = hooks[14], hooks[17], hooks[20]
    assert [hook["hook_event_name"] for hook in (prompt, used, stop)] == ["UserPromptSubmit", "PostToolUse", "Stop"]
    seq = launch(factory_home, model="gpt-6-luna")
    async with sidecar() as server:
        await register_bridge(server)
        await replay(server, [hooks[0], prompt])
        call = await call_permission(server, factory_home, seq, recorded_requests("tab_asks")[2], request_id=1)
        assert await answer(server, factory_home, call, "allow_once", receipt=False) == ALLOW
        await replay(server, [used, stop])
        asks = stored_asks(factory_home)
        assert [ask[1:7] for ask in asks] == [("permission", "open", None, "allow_once", None, True)]
        assert asks[0][7]["moved_past"] is True
        if receipt == "late":
            await confirm_receipt(server, call)
        else:
            # What the receipt timer runs once RECEIPT_TIMEOUT_SECONDS pass with no receipt.
            await asyncio.to_thread(codex_permissions(db_uri=factory_home.db_uri)._unconfirmed, call.ask_id)
    closed = {"late": ("answered", "inbox", "allow_once"), "lost": ("answered_in_tab", "tab", None)}[receipt]
    assert [ask[2:5] for ask in stored_asks(factory_home)] == [closed]
    assert "ask.returned" not in kinds(factory_home)
    assert projection(factory_home)["state"] == "idle"


async def test_two_cards_for_the_same_command_close_oldest_first(sidecar, factory_home):
    """Each PostToolUse of the command closes one card, the one that opened first."""
    hooks = recorded_hooks("tab_asks")
    prompt, used = hooks[5], hooks[9]
    seq = launch(factory_home, model="gpt-6-luna")
    async with sidecar() as server:
        await register_bridge(server)
        await replay(server, [hooks[0], prompt])
        calls = [await call_permission(server, factory_home, seq, recorded_requests("tab_asks")[1], request_id=n)
                 for n in (1, 2)]
        for call in calls:
            assert await run_out(factory_home, call) == ""
        # The relay's retry of the same PostToolUse stores nothing twice.
        await replay(server, [used, used])
        assert [ask[:3] for ask in named(factory_home, calls, ["first", "second"])] == [
            ("first", "permission", "answered_in_tab"), ("second", "permission", "open"),
        ]
        # The same command's next run.
        await post(server, {**used, "tool_use_id": f"{used['tool_use_id']}-again"})
    assert [ask[:3] for ask in named(factory_home, calls, ["first", "second"])] == [
        ("first", "permission", "answered_in_tab"), ("second", "permission", "answered_in_tab"),
    ]


async def test_a_card_closes_only_at_its_own_agents_run_of_the_command(sidecar, factory_home):
    """In the recorded subagent run, a subagent of the tab ran ``head -n 1 README.md``, and its PostToolUse names its
    agent. While Codex holds a call for the same command, no PostToolUse closes its card, since Codex can't run that
    call yet, and its hold stays. Once only the tab answers the cards, each run of the command closes the card of the
    agent that ran it, though the other agent's card opened first."""
    hooks = capture("subagent_and_compact")
    spawned = next(n for n, hook in enumerate(hooks) if hook["hook_event_name"] == "SubagentStart")
    writer_prompt = [hook for hook in hooks[:spawned] if hook["hook_event_name"] == "UserPromptSubmit"][-1]
    subagent_run = next(hook for hook in hooks if hook["hook_event_name"] == "PostToolUse" and "agent_id" in hook)
    writer_run = {**{field: value for field, value in subagent_run.items() if field != "agent_id"},
                  "turn_id": writer_prompt["turn_id"], "tool_use_id": "writer-run"}
    request = {"session_id": writer_prompt["session_id"], "tool_name": "Bash",
               "tool_input": {**subagent_run["tool_input"], "description": "May I read the README?"}}
    seq = launch(factory_home, model="gpt-6-luna")
    async with sidecar() as server:
        await register_bridge(server)
        await replay(server, hooks[:spawned + 1])
        calls = [await call_permission(server, factory_home, seq, request, request_id=1,
                                       thread=subagent_run["agent_id"]),
                 await call_permission(server, factory_home, seq, request, request_id=2)]
        await post(server, subagent_run)
        await asyncio.sleep(0.05)
        assert [ask[:3] for ask in named(factory_home, calls, ["subagent", "writer"])] == [
            ("subagent", "permission", "open"), ("writer", "permission", "open"),
        ]
        assert not any(call.reply.done() for call in calls)
        for call in calls:
            assert await run_out(factory_home, call) == ""
        await post(server, writer_run)
        assert [ask[:3] for ask in named(factory_home, calls, ["subagent", "writer"])] == [
            ("subagent", "permission", "open"), ("writer", "permission", "answered_in_tab"),
        ]
        await post(server, {**subagent_run, "tool_use_id": "subagent-run-again"})
    assert [ask[:3] for ask in named(factory_home, calls, ["subagent", "writer"])] == [
        ("subagent", "permission", "answered_in_tab"), ("writer", "permission", "answered_in_tab"),
    ]


async def test_the_writers_next_turn_closes_a_card_whose_post_tool_use_and_stop_were_lost(
    sidecar, factory_home, monkeypatch,
):
    """The recorded p2 turn, whose hold ran out before the Terminal's yes ran the command, with the call's PostToolUse
    and the turn's Stop lost in a sidecar gap. Codex runs one turn at a time, so the writer's next prompt closes the
    card. A subagent's prompt starts no turn of the writer's and leaves it open. The same turn's o-allow call, whose
    Inbox allow waits on the bridge's receipt, lost its hooks too. The next prompt shows that the agent moved past
    that card, so a receipt lost after the prompt closes it in the tab rather than returning it there."""
    # The test decides when the receipt is lost.
    monkeypatch.setattr(codex_permission_asks, "RECEIPT_TIMEOUT_SECONDS", 600)
    hooks = recorded_hooks("tab_asks")
    prompt, next_prompt = hooks[5], hooks[14]
    assert [hook["hook_event_name"] for hook in (prompt, next_prompt)] == ["UserPromptSubmit", "UserPromptSubmit"]
    seq = launch(factory_home, model="gpt-6-luna")
    async with sidecar() as server:
        await register_bridge(server)
        await replay(server, [hooks[0], prompt])
        tab, sent = [await call_permission(server, factory_home, seq, recorded_requests("tab_asks")[n], request_id=n)
                     for n in (1, 2)]
        assert await run_out(factory_home, tab) == ""
        assert await answer(server, factory_home, sent, "allow_once", receipt=False) == ALLOW
        await post(server, {**next_prompt, "agent_id": SUBAGENT, "turn_id": SUBAGENT})
        assert [ask[:3] for ask in named(factory_home, [tab, sent], ["tab", "sent"])] == [
            ("tab", "permission", "open"), ("sent", "permission", "open"),
        ]
        assert projection(factory_home)["state"] == "needs_you"
        await post(server, next_prompt)
        # What the receipt timer runs once RECEIPT_TIMEOUT_SECONDS pass with no receipt.
        await asyncio.to_thread(codex_permissions(db_uri=factory_home.db_uri)._unconfirmed, sent.ask_id)
    assert [ask[:4] for ask in named(factory_home, [tab, sent], ["tab", "sent"])] == [
        ("tab", "permission", "answered_in_tab", "tab"), ("sent", "permission", "answered_in_tab", "tab"),
    ]
    assert "ask.returned" not in kinds(factory_home)
    assert projection(factory_home)["state"] == "working"


async def test_a_tab_card_closes_when_its_own_thread_starts_its_next_request(sidecar, factory_home):
    """A Cancel at Codex's own prompt for an MCP tool returns the call an error, which fires no PostToolUse, and the
    turn goes on. Codex returns every call of a sampling request before its thread starts the next one, so that
    request closes the card. The request the card's own call came from, whose relay started before the card opened,
    and a subagent's request leave it open. A network-access ask can come from a process in the background while its
    thread samples, so no sampling request closes its card."""
    arguments = recorded_calls("mcp_tools")[0]["params"]["arguments"]
    # An argument whose name may hold a credential hides the call, so its card is the tab's alone.
    mcp_tool = {**arguments, "session_id": CODEX_CONVERSATION, "tool_input": {**arguments["tool_input"], "api_key": "EX-KEY"}}
    network = {"session_id": CODEX_CONVERSATION, "tool_name": "Bash", "tool_input": {
        "command": "npm run dev", "description": "network-access https://registry.npmjs.org:443",
    }}
    sampling = {"turn_id": TURN, "attempt_number": 1, "kind": "sampling", "thread_id": CODEX_CONVERSATION}
    seq = launch(factory_home, model="gpt-6-luna")
    async with sidecar() as server:
        await register_bridge(server)
        await hook(server, "SessionStart", source="startup", model="gpt-6-luna")
        await hook(server, "UserPromptSubmit", turn_id=TURN, prompt="Read the issue", model="gpt-6-luna")
        own_request = datetime.now(UTC) - timedelta(seconds=1)
        calls = [await call_permission(server, factory_home, seq, request, request_id=n)
                 for n, request in enumerate((mcp_tool, network), start=1)]
        # The card can state neither ask, so Codex asks in its tab at once.
        assert [hook_output(await call.reply) for call in calls] == ["", ""]
        await hook(server, "PreModelRequest", **sampling, request_id="own", started_at=own_request.isoformat())
        await hook(server, "PreModelRequest", **{**sampling, "thread_id": SUBAGENT}, agent_id=SUBAGENT,
                   request_id="subagent", started_at=datetime.now(UTC).isoformat())
        assert [ask[:3] for ask in named(factory_home, calls, ["mcp", "network"])] == [
            ("mcp", "permission", "open"), ("network", "permission", "open"),
        ]
        await hook(server, "PreModelRequest", **sampling, request_id="next", started_at=datetime.now(UTC).isoformat())
    asks = named(factory_home, calls, ["mcp", "network"])
    assert [ask[:3] for ask in asks] == [("mcp", "permission", "answered_in_tab"), ("network", "permission", "open")]
    # An MCP tool's PostToolUse fires within its call, so no later one pairs with the card.
    assert asks[0][7]["run_unreported"] is False


async def test_a_turn_end_leaves_the_cards_the_tabs_hooks_did_not_open(sidecar, factory_home):
    """A question from Cowork's own ``ask_user`` tool waits for its answer in the Inbox past the turn's end."""
    hooks = recorded_hooks("tab_asks")
    interrupt = next(hook for hook in hooks if hook["hook_event_name"] == "Interrupt")
    seq = launch(factory_home, model="gpt-6-luna")
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await replay(server, hooks[:2])
        opened = await asyncio.to_thread(
            get_ask_broker(db_uri=factory_home.db_uri).open,
            ask=Ask(ask_id="ask", kind="question", summary="Which bucket?", session_id=SESSION, work_item_id="item",
                    harness="codex_tab", questions=[AskQuestion(text="Which bucket?")], answerable_in=["inbox"]),
            user_id="owner", project_id="project", source="mcp", launch_seq=seq,
        )
        assert opened is not None
        await post(server, interrupt)
    assert [ask[:3] for ask in stored_asks(factory_home)] == [("ask", "question", "open")]


async def test_first_hook_names_the_conversation_and_a_later_new_moves_the_row(sidecar, factory_home):
    """Hooks trusted mid-session in /hooks send no SessionStart: the recorded run's first hook is its prompt."""
    session = capture("trusted_mid_session")
    first = session[0]["session_id"]
    seq = launch(factory_home, model="gpt-6-luna", telemetry="user_exporter")
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        register_tab(factory_home, seq)
        await replay(server, session)
        assert tab_id(factory_home) == [(first,)]
        await hook(server, "SessionEnd", conversation=first, reason="other")
        await hook(server, "SessionStart", conversation=NEXT, source="startup", model="gpt-6-luna")
        await hook(server, "UserPromptSubmit", conversation=NEXT, turn_id=TURN, prompt="go on", model="gpt-6-luna")
        # Must stay free: the earlier conversation's late hook belongs to no row any more.
        await hook(server, "Stop", conversation=first, turn_id=session[0]["turn_id"], model="gpt-6-luna")
        assert tab_id(factory_home) == [(NEXT,)]
    journal = recorded(factory_home)
    assert [kind for kind, _, _ in journal][-4:] == [
        "turn.ended", "conversation.ended", "conversation.started", "turn.started",
    ]
    assert journal[-2][2] == {"opened_by": "startup", "previous_harness_session_id": first}
    row = projection(factory_home)
    assert (row["harness_session_id"], row["conversation_count"], row["state"]) == (NEXT, 2, "working")


async def test_the_first_hook_of_an_unseen_conversation_moves_the_row_after_a_lost_new(sidecar, factory_home):
    """A /new whose SessionStart never reached Cowork, as in a sidecar restart, followed by the hooks Codex 0.173.0
    sends in the new conversation: a prompt, then a /compact, which sends PreCompact and its compaction requests
    and no SessionStart (ENG-4503's a06 and a07 recordings). The new conversation's first hook moves the row."""
    seq = launch(factory_home, model="gpt-5.5")
    compaction = {"thread_id": NEXT, "kind": "foreground_compaction", "attempt_number": 1, "model": "gpt-5.5"}
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        register_tab(factory_home, seq)
        await hook(server, "SessionStart", source="startup", model="gpt-5.5")
        await hook(server, "UserPromptSubmit", turn_id=TURN, prompt="first", model="gpt-5.5")
        await hook(server, "Stop", turn_id=TURN, model="gpt-5.5")
        await hook(server, "SessionEnd", reason="other")
        # The /new's SessionStart never reached Cowork.
        await hook(server, "UserPromptSubmit", conversation=NEXT, turn_id=NEXT, prompt="second", model="gpt-5.5")
        await hook(server, "Stop", conversation=NEXT, turn_id=NEXT, model="gpt-5.5")
        await hook(server, "PreCompact", conversation=NEXT, turn_id="compact-turn", trigger="manual", model="gpt-5.5")
        await hook(server, "PreModelRequest", conversation=NEXT, turn_id="compact-turn", request_id="compact",
                   **compaction)
        await hook(server, "PostModelRequest", conversation=NEXT, turn_id="compact-turn", request_id="compact",
                   status="completed", **compaction)
        # Must stay free: a late hook of the conversation the tab left belongs to no row any more, and a retry
        # of the new conversation's first hook opens it only once.
        await hook(server, "Stop", turn_id=TURN, model="gpt-5.5")
        await hook(server, "UserPromptSubmit", conversation=NEXT, turn_id=NEXT, prompt="second", model="gpt-5.5")
        assert tab_id(factory_home) == [(NEXT,)]
    journal = recorded(factory_home)
    assert [kind for kind, _, _ in journal] == [
        "session.started", "turn.started", "turn.ended", "conversation.ended", "conversation.started",
        "turn.started", "turn.ended", "compacted", "model_request.observed", "model_request.observed",
    ]
    assert journal[4][2] == {"opened_by": "startup", "previous_harness_session_id": CODEX_CONVERSATION}
    assert [conversation for _, conversation, _ in journal[3:]] == [CODEX_CONVERSATION, *[NEXT] * 6]
    row = projection(factory_home)
    assert (row["harness_session_id"], row["conversation_count"], row["state"]) == (NEXT, 2, "idle")


async def test_coverage_start_names_the_hooks_own_conversation_once(sidecar, factory_home):
    launch(factory_home)
    stamp = datetime(2026, 12, 11, 9, 0, tzinfo=UTC).isoformat()
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        # A sidecar gap lost the start, so the tab's first hook to land is its end.
        await hook(server, "SessionEnd", reason="other", started_at=stamp)
        await hook(server, "SessionEnd", reason="other", started_at=stamp)
    starts = factory_home.rows(
        sql="SELECT harness_session_id, source_event_id FROM factory_events WHERE session_id=? AND kind='session.started'",
        parameters=(SESSION,),
    )
    assert len(starts) == 1 and starts[0][0] == CODEX_CONVERSATION and starts[0][1].endswith(":coverage")
    assert projection(factory_home)["watch_level"] == "full"


@pytest.mark.parametrize(("exit_code", "state", "released"), [
    # Must hold: the hooks show the process reached Codex, so its exit 0 is the agent's end, which gives up its
    # folders as the Done row says.
    (0, "done", True),
    # Must stay free: a failed exit keeps them for Resume.
    (1, "failed", False),
])
async def test_an_exit_after_hooks_with_no_start_reads_and_releases_as_one(
    sidecar, factory_home, monkeypatch, exit_code, state, released,
):
    """A sidecar gap lost SessionStart and the prompt, so the first hooks to land are a request and a tool, then
    the conversation's SessionEnd, and Codex exits with no Stop. The row's end and the folders' release agree."""
    releases = []
    monkeypatch.setattr(hosted_tabs.branch_worktrees, "release_in_transaction",
                        lambda *, session, session_id, owner: releases.append(session_id))
    seq = launch(factory_home)
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        register_tab(factory_home, seq)
        await hook(server, "PreModelRequest", turn_id=TURN, request_id="request", thread_id=CODEX_CONVERSATION,
                   kind="sampling", attempt_number=1)
        await hook(server, "PostToolUse", turn_id=TURN, tool_name="Bash", tool_use_id="ls",
                   tool_input={"command": "ls"}, tool_response="")
        await hook(server, "SessionEnd", reason="other")
    assert not {"session.started", "turn.started"} & set(kinds(factory_home))
    hosted_tabs.record_exit(db_uri=factory_home.db_uri, session_id=SESSION, expected_seq=seq,
                            exited=HostedTabExit(quitting=False, exit_code=exit_code, pid=PID))
    assert projection(factory_home)["state"] == state
    assert releases == ([SESSION] if released else [])


async def test_a_blocked_stop_continues_the_turn_and_its_second_stop_ends_it(sidecar, factory_home):
    launch(factory_home)
    first, second = (datetime(2026, 12, 11, 9, 0, second, tzinfo=UTC).isoformat() for second in (1, 9))
    shell = next(payload for payload in capture("plan_and_tools") if payload.get("tool_name") == "Bash")
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await hook(server, "SessionStart", source="startup")
        await hook(server, "UserPromptSubmit", turn_id=TURN, prompt="go")
        await hook(server, "Stop", turn_id=TURN, stop_hook_active=False, started_at=first)
        # The user's own Stop hook blocked, so Codex went on in the same turn.
        await post(server, {**shell, "session_id": CODEX_CONVERSATION, "turn_id": TURN, "model": None})
        assert projection(factory_home)["state"] == "working"
        await hook(server, "Stop", turn_id=TURN, stop_hook_active=True, started_at=second)
        # Must stay free: a retry of the same invocation stores nothing new.
        await hook(server, "Stop", turn_id=TURN, stop_hook_active=True, started_at=second)
        # A body without the relay's mark still tells the two Stops of a turn apart.
        await hook(server, "UserPromptSubmit", turn_id=NEXT, prompt="again")
        await hook(server, "Stop", turn_id=NEXT, stop_hook_active=False)
        await hook(server, "Stop", turn_id=NEXT, stop_hook_active=True)
        await hook(server, "Stop", turn_id=NEXT, stop_hook_active=True)
    ends = [data["turn_index"] for kind, _, data in recorded(factory_home) if kind == "turn.ended"]
    assert ends == [1, 1, 2, 2]
    assert projection(factory_home)["state"] == "idle"


async def test_a_message_entered_while_a_turn_runs_joins_that_turn(sidecar, factory_home):
    """Codex fires UserPromptSubmit under the running turn's id for a message entered while the turn runs. The
    relay's mark tells that prompt from a retry of the first, and the prompt keeps the running turn's index."""
    launch(factory_home)
    first, steer, stop = (datetime(2026, 12, 11, 9, 0, second, tzinfo=UTC).isoformat() for second in (1, 5, 9))
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await hook(server, "SessionStart", source="startup")
        await hook(server, "UserPromptSubmit", turn_id=TURN, prompt="go", started_at=first)
        await hook(server, "UserPromptSubmit", turn_id=TURN, prompt="also check the tests", started_at=steer)
        # Must stay free: a retry of the same invocation stores nothing new.
        await hook(server, "UserPromptSubmit", turn_id=TURN, prompt="also check the tests", started_at=steer)
        assert (projection(factory_home)["state"], projection(factory_home)["turn_index"]) == ("working", 1)
        await hook(server, "Stop", turn_id=TURN, last_assistant_message="done", started_at=stop)
        await hook(server, "UserPromptSubmit", turn_id=NEXT, prompt="again")
    turns = [(kind, data["turn_index"]) for kind, _, data in recorded(factory_home)
             if kind in ("turn.started", "turn.ended")]
    assert turns == [("turn.started", 1), ("turn.started", 1), ("turn.ended", 1), ("turn.started", 2)]


async def test_a_subagents_prompt_and_compaction_open_no_writer_turn(sidecar, factory_home):
    launch(factory_home)
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await hook(server, "SessionStart", source="startup")
        await hook(server, "UserPromptSubmit", turn_id=TURN, prompt="spawn a helper")
        await hook(server, "UserPromptSubmit", turn_id=NEXT, prompt="helper task", agent_id="helper", agent_type="default")
        await hook(server, "PreCompact", turn_id=NEXT, trigger="auto", agent_id="helper")
        await hook(server, "Stop", turn_id=TURN, last_assistant_message="done")
    journal = recorded(factory_home)
    assert [kind for kind, _, _ in journal] == ["session.started", "turn.started", "turn.ended"]
    assert [data["turn_index"] for _, _, data in journal[1:]] == [1, 1]
    assert projection(factory_home)["state"] == "idle"


async def test_model_changed_follows_the_conversations_own_model(sidecar, factory_home):
    launch(factory_home)
    request = {"turn_id": TURN, "request_id": "request", "thread_id": CODEX_CONVERSATION, "attempt_number": 1}
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        # The go left the model to Codex, so the first model a hook names is no change.
        await hook(server, "SessionStart", source="startup", model="gpt-6-luna")
        await hook(server, "UserPromptSubmit", turn_id=TURN, prompt="go", model="gpt-6-luna")
        # Must stay free: a subagent and a compaction request can run another model.
        await hook(server, "PreModelRequest", **{**request, "thread_id": NEXT}, kind="sampling", model="gpt-5.6-luna",
                   agent_id=NEXT, agent_type="default")
        await hook(server, "PostToolUse", turn_id=TURN, tool_name="Bash", tool_use_id="helper-ls",
                   tool_input={"command": "ls"}, tool_response="", model="gpt-5.6-luna", agent_id=NEXT)
        await hook(server, "PreModelRequest", **{**request, "request_id": "compact"}, kind="foreground_compaction",
                   model="gpt-5.6-terra")
        await hook(server, "Stop", turn_id=TURN, model="gpt-6-luna")
        # Must hold: the user's /model shows on the next hook, and only once.
        await hook(server, "UserPromptSubmit", turn_id=NEXT, prompt="go on", model="gpt-6.1-terra")
        await hook(server, "PreModelRequest", **{**request, "turn_id": NEXT}, kind="sampling", model="gpt-6.1-terra")
        await hook(server, "Stop", turn_id=NEXT, model="gpt-6.1-terra")
    changes = [data for kind, _, data in recorded(factory_home) if kind == "model.changed"]
    assert changes == [{"from_model": "gpt-6-luna", "to_model": "gpt-6.1-terra", "by": "tab"}]
    assert projection(factory_home)["pick"]["model"] == "gpt-6.1-terra"


@pytest.mark.parametrize(("next_model", "changes"), [
    # Must stay free: Codex switches back by itself "because ordinary usage is available again".
    ("gpt-6.1-terra", []),
    # Must hold: the user's /model while the fallback runs.
    ("gpt-5.6-sol", [{"from_model": "gpt-6.1-terra", "to_model": "gpt-5.6-sol", "by": "tab"}]),
])
async def test_codexs_own_switch_at_a_usage_limit_is_no_model_change(sidecar, factory_home, next_model, changes):
    """Codex 0.173.0 switches the model by itself at a usage limit ("Automatically switched to <model> due to usage
    limits.") and retries on it. That retry arrives while the row reads LimitReached, so neither it nor the
    fallback's later hooks move the pick, which Start again and a resume through Codex's picker pass as ``-m``."""
    launch(factory_home, model="gpt-6.1-terra")
    request = {"thread_id": CODEX_CONVERSATION, "kind": "sampling"}
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await hook(server, "SessionStart", source="startup", model="gpt-6.1-terra")
        await hook(server, "UserPromptSubmit", turn_id=TURN, prompt="go", model="gpt-6.1-terra")
        await hook(server, "PreModelRequest", **request, turn_id=TURN, request_id="first", attempt_number=1,
                   model="gpt-6.1-terra")
        await hook(server, "PostModelRequest", **request, turn_id=TURN, request_id="first", attempt_number=1,
                   model="gpt-6.1-terra", status="failed", error=USAGE_LIMIT)
        assert projection(factory_home)["state"] == "limit_reached"
        for name, fields in (("PreModelRequest", {}), ("PostModelRequest", {"status": "completed"})):
            await hook(server, name, **request, turn_id=TURN, request_id="fallback", attempt_number=1,
                       model="gpt-6-luna", **fields)
        await hook(server, "Stop", turn_id=TURN, model="gpt-6-luna")
        assert projection(factory_home)["state"] == "idle"
        await hook(server, "UserPromptSubmit", turn_id=NEXT, prompt="go on", model=next_model)
        await hook(server, "PreModelRequest", **request, turn_id=NEXT, request_id="next", attempt_number=1,
                   model=next_model)
    assert [data for kind, _, data in recorded(factory_home) if kind == "model.changed"] == changes
    assert projection(factory_home)["pick"]["model"] == next_model


@pytest.mark.parametrize(("error", "failure"), [
    # Must hold: Codex's own texts, with either apostrophe.
    (USAGE_LIMIT, "limit"),
    ("You've hit your usage limit. Visit https://chatgpt.com/settings/usage to purchase more credits", "limit"),
    ("You hit your spend cap set by the owner of your workspace. Ask an owner to increase it.", "spend_cap"),
    ("Your API key has reached its spend limit.", "spend_cap"),
    ("Your API project has reached its spend limit.", "spend_cap"),
    ("Your API organization has reached its spend limit.", "spend_cap"),
    ("Your workspace is out of credits. Add credits to continue.", "out_of_credit"),
    # Must stay free: a network failure, a text that only carries a prefix inside it, and near misses.
    ("stream disconnected before completion: URL error: Proxy connection failed", None),
    ("Connection failed: error sending request", None),
    ("Error: You’ve hit your usage limit.", None),
    ("You've reached your usage limit. Increase your limits to continue using codex.", None),
    ("Your API usage has reached its spend limit.", None),
    ("", None),
    (None, None),
])
def test_request_failure_reads_only_the_start_of_codexs_own_texts(error, failure):
    assert request_failure(error) == failure


async def test_a_subagents_limit_and_spend_cap_leave_the_writer_working(sidecar, factory_home):
    launch(factory_home)
    request = {"turn_id": TURN, "thread_id": NEXT, "kind": "sampling", "agent_id": NEXT, "agent_type": "default"}
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await hook(server, "SessionStart", source="startup")
        await hook(server, "UserPromptSubmit", turn_id=TURN, prompt="go")
        for attempt, error in enumerate((USAGE_LIMIT, "Your API key has reached its spend limit."), 1):
            await hook(server, "PostModelRequest", **request, request_id=f"helper-{attempt}", attempt_number=attempt,
                       status="failed", error=error)
    assert not {"limit.reached", "failed"} & set(kinds(factory_home))
    assert projection(factory_home)["state"] == "working"


def rollout(home):
    folder = home / "sessions" / "2026" / "12" / "01"
    folder.mkdir(parents=True)
    return folder / f"rollout-2026-12-01T16-05-00-{CODEX_CONVERSATION}.jsonl"


def developer_line(*texts):
    """One developer message as Codex 0.154.0 and 0.180.0 write it to a rollout."""
    return json.dumps({"timestamp": "2026-12-23T14:28:05.000Z", "type": "response_item", "payload": {
        "type": "message", "role": "developer", "content": [{"type": "input_text", "text": text} for text in texts],
    }}, ensure_ascii=False, separators=(",", ":")) + "\n"


def compacted_line(*kept):
    """A compaction, whose replacement history holds ``kept`` as developer messages."""
    history = [json.loads(developer_line(text))["payload"] for text in kept]
    return json.dumps({"timestamp": "2026-12-23T14:28:06.000Z", "type": "compacted", "payload": {
        "message": "Summary", "replacement_history": [{"type": "message", "role": "user", "content": []}, *history],
    }}, separators=(",", ":")) + "\n"


def test_the_texts_a_conversation_holds_follow_its_compactions():
    quoted = json.dumps({"type": "response_item", "payload": {"type": "function_call_output", "output": developer_line("Quoted")}},
                        separators=(",", ":")) + "\n"
    lines = [developer_line("One", "Two"), quoted, developer_line("Three")]
    assert developer_texts(line.encode() for line in lines) == ["One", "Two", "Three"]
    lines += [compacted_line("Kept"), developer_line("Four")]
    assert developer_texts(line.encode() for line in lines) == ["Kept", "Four"]
    with pytest.raises(ValueError):
        developer_texts([developer_line("Torn").encode()[:-20]])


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


def test_the_tabs_own_codex_home_and_its_real_path_are_trusted(tmp_path, monkeypatch):
    real = tmp_path / "dotfiles" / "codex"
    path = rollout(real)
    path.write_text(token_count({"used_percent": 100, "resets_at": 330}) + "\n")
    linked = tmp_path / ".codex"
    linked.symlink_to(real, target_is_directory=True)
    reset = datetime.fromtimestamp(330, UTC)
    # The sidecar's environment names another home than the tab's login shell does.
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "sidecar-home"))
    # Codex can name the rollout under the linked home or under its real path.
    through_link = str(linked / path.relative_to(real))
    for home, transcript in ((linked, through_link), (linked, str(path)), (real, str(path))):
        assert reset_time(transcript_path=transcript, conversation=CODEX_CONVERSATION, codex_home=str(home)) == reset
    # Must stay free: the sidecar's own home, a relative home, and a file outside the home.
    assert reset_time(transcript_path=str(path), conversation=CODEX_CONVERSATION) is None
    assert reset_time(transcript_path=str(path), conversation=CODEX_CONVERSATION, codex_home="dotfiles/codex") is None
    assert reset_time(transcript_path=str(path), conversation=CODEX_CONVERSATION,
                      codex_home=str(tmp_path / "sidecar-home")) is None
    # Below the trusted home, a link still refuses the read.
    actual = tmp_path / "moved-day"
    path.parent.rename(actual)
    path.parent.symlink_to(actual, target_is_directory=True)
    assert reset_time(transcript_path=str(path), conversation=CODEX_CONVERSATION, codex_home=str(linked)) is None


def test_the_backward_scan_finds_the_newest_line_across_chunks_within_its_bound(tmp_path, monkeypatch):
    monkeypatch.setattr(codex_rollout, "_CHUNK_BYTES", 64)
    monkeypatch.setattr(codex_rollout, "_TAIL_BYTES", 4096)
    path = rollout(tmp_path)
    filler = "\n".join(json.dumps({"type": "response_item", "n": n}) for n in range(40))
    newest = token_count({"used_percent": 100, "resets_at": 330})
    path.write_text(token_count({"used_percent": 100, "resets_at": 400}) + "\n" + newest + "\n" + filler + "\n")
    assert len(newest) > 64 and path.stat().st_size < 4096
    reset = reset_time(transcript_path=str(path), conversation=CODEX_CONVERSATION, codex_home=str(tmp_path))
    assert reset == datetime.fromtimestamp(330, UTC)
    # Must stay free: a line before the bound, and a newest line still being written, give no older reset.
    path.write_text(newest + "\n" + filler * 4 + "\n")
    assert path.stat().st_size > 4096
    assert reset_time(transcript_path=str(path), conversation=CODEX_CONVERSATION, codex_home=str(tmp_path)) is None
    path.write_text(newest + "\n" + newest[:-20])
    assert reset_time(transcript_path=str(path), conversation=CODEX_CONVERSATION, codex_home=str(tmp_path)) is None


async def test_quota_late_reset_on_the_next_hook_and_terminal_credit_failures(sidecar, factory_home, tmp_path, monkeypatch):
    """Codex runs no Stop after a failed turn, so the user's next prompt is the next hook."""
    launch(factory_home)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    path = rollout(tmp_path)
    request = dict(turn_id=TURN, request_id="request", thread_id=CODEX_CONVERSATION, model="gpt-5.5",
                   kind="sampling", attempt_number=1, transcript_path=str(path))
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await hook(server, "SessionStart", source="startup", transcript_path=str(path))
        await hook(server, "UserPromptSubmit", turn_id=TURN, prompt="continue", transcript_path=str(path))
        await hook(server, "PostModelRequest", **request, status="failed", error=USAGE_LIMIT)
        assert recorded(factory_home)[-1][2].get("resets_at") is None
        assert projection(factory_home)["state"] == "limit_reached"
        path.write_text(token_count({"used_percent": 100, "resets_at": 330}) + "\n")
        await hook(server, "UserPromptSubmit", turn_id=NEXT, prompt="try again", transcript_path=str(path))
        # Must stay free: with the time known and the row Working, a later hook reads nothing again.
        path.write_text(token_count({"used_percent": 100, "resets_at": 990}) + "\n")
        await hook(server, "PreModelRequest", **{**request, "turn_id": NEXT, "request_id": "next"})
        for n, error in enumerate(("You hit your spend cap set by your workspace.", "Your workspace is out of credits."), 2):
            await hook(server, "PostModelRequest", **{**request, "turn_id": NEXT, "request_id": "next", "attempt_number": n},
                       status="failed", error=error)
    journal = recorded(factory_home)
    limits = [data.get("resets_at") for kind, _, data in journal if kind == "limit.reached"]
    assert len(limits) == 2 and limits[0] is None
    assert datetime.fromisoformat(limits[1]) == datetime.fromtimestamp(330, UTC)
    _, filled = [index for index, (kind, _, _) in enumerate(journal) if kind == "limit.reached"]
    assert [kind for kind, _, _ in journal][filled:filled + 2] == ["limit.reached", "turn.started"]
    assert [data["reason"] for kind, _, data in journal if kind == "failed"] == ["spend_cap", "out_of_credit"]


@pytest.mark.parametrize(("spawn_home", "rollout_home", "until"), [
    # The tab's login shell sets its own CODEX_HOME, and its spawn record names it.
    ("tab", "tab", datetime.fromtimestamp(330, UTC)),
    # Must stay free: a tab registered without a home reads only under the sidecar's own home.
    (None, "tab", None),
    # Must stay free: the sidecar's own home is no base for a tab whose spawn named another.
    ("tab", "sidecar", None),
])
async def test_a_limit_reads_its_reset_under_the_codex_home_the_tabs_spawn_named(
    sidecar, factory_home, tmp_path, monkeypatch, spawn_home, rollout_home, until,
):
    homes = {"tab": tmp_path / "tab-home", "sidecar": tmp_path / "sidecar-home"}
    monkeypatch.setenv("CODEX_HOME", str(homes["sidecar"]))
    path = rollout(homes[rollout_home])
    path.write_text(token_count({"used_percent": 100, "resets_at": 330}) + "\n")
    seq = launch(factory_home)
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        register_tab(factory_home, seq, codex_home=str(homes[spawn_home]) if spawn_home else None)
        await hook(server, "SessionStart", source="startup", transcript_path=str(path))
        await hook(server, "UserPromptSubmit", turn_id=TURN, prompt="continue", transcript_path=str(path))
        await hook(server, "PostModelRequest", turn_id=TURN, request_id="request", thread_id=CODEX_CONVERSATION,
                   kind="sampling", attempt_number=1, transcript_path=str(path), status="failed", error=USAGE_LIMIT)
    row = projection(factory_home)
    assert row["state"] == "limit_reached"
    assert (datetime.fromisoformat(row["line_args"]["until"]) if row["line_args"].get("until") else None) == until


async def test_a_late_reset_never_puts_a_tab_that_went_on_back_at_its_limit(
    sidecar, factory_home, tmp_path, monkeypatch,
):
    """A hook's rollout read decides on a late fill before the writer lock. When Codex's completed retry lands in
    between, it ends the limit, so the fill must not reach a row that reads Working by the time the hook writes."""
    seq = launch(factory_home)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    path = rollout(tmp_path)
    request = {"turn_id": TURN, "thread_id": CODEX_CONVERSATION, "kind": "sampling", "transcript_path": str(path)}
    scope = SessionScope(db_uri=factory_home.db_uri, user_id="owner", project_id="project", work_item_id="item",
                         harness="codex_tab", flow_agent="build", launch_mode=None, launch_seq=seq)
    retry = ReceivedHook(
        capability=CapabilityRecord(purpose="hooks", session_id=SESSION, scope=scope),
        payload=CODEX_HOOK_INPUT.validate_python({
            "session_id": CODEX_CONVERSATION, "hook_event_name": "PostModelRequest", **request,
            "request_id": "retry", "attempt_number": 2, "status": "completed",
        }),
        received_at=datetime.now(UTC),
    )
    reads = []

    def retry_lands_during_the_read(**kwargs):
        reads.append(kwargs)
        if len(reads) > 1:
            # The retry's own read, before Codex writes the token count.
            return None
        assert store_codex_hook(hook=retry)
        return reset_time(**kwargs)

    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await hook(server, "SessionStart", source="startup", transcript_path=str(path))
        await hook(server, "UserPromptSubmit", turn_id=TURN, prompt="continue", transcript_path=str(path))
        await hook(server, "PostModelRequest", **request, request_id="first", attempt_number=1, status="failed",
                   error=USAGE_LIMIT)
        assert projection(factory_home)["state"] == "limit_reached"
        path.write_text(token_count({"used_percent": 100, "resets_at": 330}) + "\n")
        monkeypatch.setattr(codex_hook_adapter, "reset_time", retry_lands_during_the_read)
        question = capture("plan_and_tools")[11]["tool_input"]
        await hook(server, "PreToolUse", turn_id=TURN, tool_name="request_user_input", tool_use_id="call",
                   tool_input=question, transcript_path=str(path))
    assert len(reads) == 2
    # The completed retry ended the limit, and the question's card then waits on the tab.
    assert projection(factory_home)["state"] == "needs_you"
    assert [data.get("resets_at") for kind, _, data in recorded(factory_home) if kind == "limit.reached"] == [None]


@pytest.mark.parametrize(("written", "until"), [
    # Must hold: Codex wrote the token count line before the tab ended, so its SessionEnd fills the reset.
    (True, datetime.fromtimestamp(330, UTC)),
    # Must stay free: no line yet when the tab ended, so nothing fills.
    (False, None),
])
async def test_the_tabs_session_end_fills_a_limit_still_waiting_on_its_reset(
    sidecar, factory_home, tmp_path, monkeypatch, written, until,
):
    """Codex runs no Stop after a failed turn, so when the user quits at the limit, the conversation's one
    SessionEnd is its next hook."""
    launch(factory_home)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    path = rollout(tmp_path)
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await hook(server, "SessionStart", source="startup", transcript_path=str(path))
        await hook(server, "UserPromptSubmit", turn_id=TURN, prompt="continue", transcript_path=str(path))
        await hook(server, "PostModelRequest", turn_id=TURN, request_id="request", thread_id=CODEX_CONVERSATION,
                   kind="sampling", attempt_number=1, transcript_path=str(path), status="failed", error=USAGE_LIMIT)
        if written:
            path.write_text(token_count({"used_percent": 100, "resets_at": 330}) + "\n")
        await hook(server, "SessionEnd", reason="other", transcript_path=str(path),
                   started_at=datetime(2026, 12, 11, 9, 0, tzinfo=UTC).isoformat())
    row = projection(factory_home)
    assert row["state"] == "limit_reached"
    assert (datetime.fromisoformat(row["line_args"]["until"]) if row["line_args"].get("until") else None) == until
    assert [data.get("resets_at") is not None for kind, _, data in recorded(factory_home)
            if kind == "limit.reached"] == [False, *([True] if written else [])]


async def test_trust_setup_and_displaced_capability_do_not_observe_an_agent(sidecar, factory_home):
    launch(factory_home, trust_step=True)
    write_launch_memory(factory_home.home, SESSION, "Private launch memory")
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


def _stop(home) -> None:
    """Stop on the working tab: its text waits for the running turn's end."""
    stop_commands.request_stops(db_uri=home.db_uri, owner="owner",
                                request=stop_commands.StopRequest(session_id=SESSION, how="wrap_up"))


def _claims(home) -> list[stop_commands.StopCommand]:
    """Desktop main's stop-ready poll."""
    return stop_commands.request_stops(db_uri=home.db_uri, owner="owner", ready_only=True).commands


def _receipt(home, command, outcome) -> None:
    stop_commands.observe_stop(db_uri=home.db_uri, owner="owner", observation=stop_commands.StopObservation(
        session_id=SESSION, attempt_id=command.attempt_id, outcome=outcome, at=datetime.now(UTC),
    ))


async def test_the_text_desktop_main_types_opens_the_wrap_ups_turn_though_its_enter_got_no_receipt(sidecar, factory_home):
    launch(factory_home)
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await hook(server, "SessionStart", source="startup")
        await hook(server, "UserPromptSubmit", turn_id=TURN, prompt="go")
        _stop(factory_home)
        assert _claims(factory_home) == []
        await hook(server, "Stop", turn_id=TURN, stop_hook_active=False)
        command, = _claims(factory_home)
        # Desktop main took the grant and typed, and the receipt of its Enter was lost.
        _receipt(factory_home, command, "authorized")
        await hook(server, "UserPromptSubmit", turn_id=NEXT, prompt=WRAP_UP_TEXT)
        row = projection(factory_home)
        assert (row["state"], row["stop_attempt"]["phase"]) == ("stopping", "wrap_up_running")
        await hook(server, "Stop", turn_id=NEXT, stop_hook_active=False)
    opened = [data["opened_by"] for kind, _, data in recorded(factory_home) if kind == "turn.started"]
    assert opened == ["user", "wrap_up"]
    row = projection(factory_home)
    assert (row["state"], row["line_code"]) == ("stopped", "stopped_no_note")


async def test_the_same_text_from_the_user_opens_their_own_turn(sidecar, factory_home):
    launch(factory_home)
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await hook(server, "SessionStart", source="startup")
        # No Stop runs: the user typed the words themselves.
        await hook(server, "UserPromptSubmit", turn_id=TURN, prompt=WRAP_UP_TEXT)
        await hook(server, "Stop", turn_id=TURN, stop_hook_active=False)
        await hook(server, "UserPromptSubmit", turn_id=NEXT, prompt="go")
        _stop(factory_home)
        assert _claims(factory_home) == []
        await hook(server, "Stop", turn_id=NEXT, stop_hook_active=False)
        # The text is ready and no grant was claimed yet, so desktop main typed nothing: these words are the user's.
        await hook(server, "UserPromptSubmit", turn_id=SUBAGENT, prompt=WRAP_UP_TEXT)
        row = projection(factory_home)
        assert (row["state"], row["stop_attempt"]["phase"]) == ("stopping", "awaiting_turn_end")
    opened = [data["opened_by"] for kind, _, data in recorded(factory_home) if kind == "turn.started"]
    assert opened == ["user", "user", "user"]


async def test_the_users_own_words_under_the_grant_open_their_own_turn(sidecar, factory_home):
    launch(factory_home)
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await hook(server, "SessionStart", source="startup")
        await hook(server, "UserPromptSubmit", turn_id=TURN, prompt="go")
        _stop(factory_home)
        await hook(server, "Stop", turn_id=TURN, stop_hook_active=False)
        command, = _claims(factory_home)
        assert projection(factory_home)["stop_attempt"]["phase"] == "claimed"
        # Desktop main holds the grant and has typed nothing yet when the user sends words of their own.
        await hook(server, "UserPromptSubmit", turn_id=NEXT, prompt="one more thing")
    opened = [data["opened_by"] for kind, _, data in recorded(factory_home) if kind == "turn.started"]
    assert opened == ["user", "user"]
