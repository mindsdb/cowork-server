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
Codex's own prompt to the tab, or ``"allow"`` or ``"deny"``.
"""

import asyncio
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock

import pytest

from cowork.capability_tokens import CapabilityRecord, SessionScope
from cowork.factory import codex_hook_adapter, codex_rollout, events, hosted_tabs
from cowork.factory.ask_broker import AskHold, get_ask_broker
from cowork.factory.ask_records import Ask, AskQuestion, Grant, HookMatch
from cowork.factory.codex_hook_adapter import request_failure
from cowork.factory.codex_hook_adapter import store_hook as store_codex_hook
from cowork.factory.codex_hook_inputs import CODEX_HOOK_INPUT, permission_match_key
from cowork.factory.codex_rollout import reset_time
from cowork.factory.contract import HostedTabExit, HostedTabSpawned
from cowork.factory.credentials import HOOK_TOKEN_HEADER, HOOKS_PATH
from cowork.factory.event_stream import append_event
from cowork.factory.hooks import ReceivedHook
from cowork.factory.records import launch_pick
from tests.factory.test_claude_hook_integration import rows
from tests.factory.test_codex_tab import CODEX_CONVERSATION, PID, codex_spawn
from tests.factory.test_factory_hooks_transport import sidecar as desktop_sidecar
from tests.factory.test_otlp_receiver import _attribute, _export, _register, _token

sidecar = desktop_sidecar
pytestmark = pytest.mark.skipif(sys.platform not in {"linux", "darwin"}, reason="Unix desktop hook socket")

SESSION = "codex-hook-replay"
NEXT = "019a1111-1111-7111-a111-111111111111"
TURN = "019a2222-2222-7222-a222-222222222222"
FIXTURES = Path(__file__).with_name("fixtures")
USAGE_LIMIT = "You’ve hit your usage limit. Upgrade to Pro (https://chatgpt.com/explore/pro)"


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


class Hold(AskHold):
    """Stands in for the MCP bridge's hold on a ``permission_request`` call while its card waits."""

    def __init__(self):
        self.deliveries = []
        self.releases = 0

    def deliver(self, *, answer):
        self.deliveries.append(answer)

    def release(self):
        self.releases += 1


async def open_permission(home, seq, request, *, ask_id):
    """Open the card a ``permission_request`` call opens, with the hook mark that names its call, as the MCP bridge
    does, and return the call's hold."""
    tool_name, tool_input = request["tool_name"], request["tool_input"]
    hold = Hold()
    mark = HookMatch(launch=seq, input=permission_match_key(tool_name, tool_input), origin="PermissionRequest",
                     tool=tool_name)
    opened = await asyncio.to_thread(
        get_ask_broker(db_uri=home.db_uri).open,
        ask=Ask(ask_id=ask_id, kind="permission", summary=tool_name, session_id=SESSION, work_item_id="item",
                harness="codex_tab", grant=Grant(type="command", command=tool_input["command"]),
                answerable_in=["inbox"]),
        user_id="owner", project_id="project", source="hook", hold=hold, tool_name=tool_name, launch_seq=seq,
        hook_match=mark.model_dump(mode="json"),
    )
    assert opened is not None
    return hold


async def replay_asks(server, home, seq, name):
    """Replay a recorded run of asks: each hook through the socket, and each ``permission_request`` call and the
    stand-in server's reply through the broker, as the MCP bridge takes them. Return the calls' holds."""
    broker = get_ask_broker(db_uri=home.db_uri)
    holds = []
    for record in capture(name):
        if "hook" in record:
            await post(server, record["hook"])
        elif "permission_request" in record:
            ask_id = f"ask-{len(holds) + 1}"
            holds.append(await open_permission(home, seq, record["permission_request"], ask_id=ask_id))
        elif record["reply"] is None:
            # No decision: Codex shows its own prompt, and only the tab can answer the latest call's card.
            await asyncio.to_thread(broker.release, ask_id=f"ask-{len(holds)}")
        else:
            decision = "allow_once" if record["reply"] == "allow" else "deny"
            await asyncio.to_thread(broker.answer, ask_id=f"ask-{len(holds)}", body={"decision": decision})
            # The bridge's receipt that the call returned the decision.
            await asyncio.to_thread(broker.confirm, ask_id=f"ask-{len(holds)}")
    return holds


def stored_asks(home):
    """Each ask of the session, in the order they opened: its id, kind, state, where it was answered, the decision,
    the answer's length, whether an answer was sent, and its hook mark."""
    return [(*row[:-1], json.loads(row[-1]) if row[-1] else None) for row in home.rows(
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


async def post(server, payload, *, context=None):
    response = await server.hooks.post(
        HOOKS_PATH, headers={HOOK_TOKEN_HEADER: _token(session=SESSION, purpose="hooks")}, json=payload,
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
    return rows(home=home, session_id=SESSION)


def kinds(home):
    return [kind for kind, _, _ in recorded(home)]


def projection(home):
    (stored,), = home.rows(sql="SELECT projection FROM factory_session_rows WHERE session_id=?", parameters=(SESSION,))
    return json.loads(stored)


def register_tab(home, seq, **spawned):
    hosted_tabs.record_spawned(db_uri=home.db_uri, session_id=SESSION, expected_seq=seq,
                               spawned=HostedTabSpawned.model_validate({**codex_spawn(), **spawned}))


def write_launch_memory(home, session_id, text):
    path = home / "factory" / "sessions" / session_id / "memory.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(0o600)
    return path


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
        await post(server, compact, context=markdown)
        # The relaunched session uses the same folder. An earlier process may retry while its token still exists.
        launch(factory_home)
        file.write_text("Private to the next launch.", encoding="utf-8")
        await post(server, start)
    assert kinds(factory_home) == ["session.started", "compacted"]
    assert "Project’s final rule" not in str(recorded(factory_home))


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
    """The recorded run's four escalations, which a stand-in server answered: no decision for p1, whose prompt the
    user's Esc rejected, nor for p2, which the Terminal's yes ran, then an allow for o-allow and a deny for o-deny."""
    seq = launch(factory_home, model="gpt-6-luna")
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        holds = await replay_asks(server, factory_home, seq, "tab_asks")
    asks = stored_asks(factory_home)
    assert [ask[:7] for ask in asks] == [
        ("ask-1", "permission", "answered_in_tab", "tab", None, None, False),
        ("ask-2", "permission", "answered_in_tab", "tab", None, None, False),
        ("ask-3", "permission", "answered", "inbox", "allow_once", None, True),
        ("ask-4", "permission", "answered", "inbox", "deny", None, True),
    ]
    # Only the Esc's close says that no key in the tab answered.
    assert [ask[7]["interrupted"] for ask in asks] == [True, False, False, False]
    assert [len(hold.deliveries) for hold in holds] == [0, 0, 1, 1]
    flow = [(kind, data.get("ask_id")) for kind, _, data in recorded(factory_home)
            if kind.startswith("ask.") or kind in {"tool.used", "turn.ended"}]
    assert flow == [
        ("ask.opened", "ask-1"), ("turn.ended", None), ("ask.answered", "ask-1"),
        # The PermissionRequest adds the model's description, which the call's PostToolUse lacks.
        ("ask.opened", "ask-2"), ("tool.used", None), ("ask.answered", "ask-2"), ("turn.ended", None),
        ("ask.opened", "ask-3"), ("ask.sent", "ask-3"), ("ask.answered", "ask-3"), ("tool.used", None),
        ("turn.ended", None),
        ("ask.opened", "ask-4"), ("ask.sent", "ask-4"), ("ask.answered", "ask-4"), ("turn.ended", None),
    ]
    assert projection(factory_home)["state"] == "idle"


async def test_recorded_sandbox_retries_close_each_ask_at_the_escalated_runs_post_tool_use(sidecar, factory_home):
    """In the recorded run each git command first failed in the sandbox, whose PostToolUse came before Codex asked to
    run the command outside it. The Terminal's yes then ran it, and that run's PostToolUse closes the card."""
    seq = launch(factory_home, model="gpt-6-luna")
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await replay_asks(server, factory_home, seq, "sandbox_retries")
    journal = recorded(factory_home)
    closes = [(journal[i - 1][0], journal[i - 1][2].get("input"), data["ask_id"])
              for i, (kind, _, data) in enumerate(journal) if kind == "ask.answered"]
    assert closes == [
        ("tool.used", {"command": request["tool_input"]["command"]}, f"ask-{n}")
        for n, request in enumerate(recorded_requests("sandbox_retries"), start=1)
    ]
    assert {ask[2:4] for ask in stored_asks(factory_home)} == {("answered_in_tab", "tab")}
    assert projection(factory_home)["state"] == "idle"


async def test_only_the_escalated_runs_post_tool_use_closes_the_card(sidecar, factory_home):
    """The sandboxed try's PostToolUse fires about 4 seconds before Codex asks to run the same command outside the
    sandbox. When it reaches Cowork only after the card opened, its relay's start shows that it came first. The
    PostToolUse of another command, ``git checkout part-1`` from later in the run, leaves the card too."""
    hooks = recorded_hooks("sandbox_retries")
    request = recorded_requests("sandbox_retries")[0]
    command = {"command": request["tool_input"]["command"]}
    sandboxed, escalated = [hook for hook in hooks if hook.get("tool_input") == command]
    other = next(hook for hook in hooks if hook.get("tool_input") == {"command": "git checkout part-1"})
    seq = launch(factory_home, model="gpt-6-luna")
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await replay(server, hooks[:2])
        started = datetime.now(UTC) - timedelta(seconds=4)
        await open_permission(factory_home, seq, request, ask_id="ask")
        await replay(server, [{**sandboxed, "started_at": started.isoformat()}, other])
        assert [ask[:3] for ask in stored_asks(factory_home)] == [("ask", "permission", "open")]
        await post(server, escalated)
    assert [ask[:4] for ask in stored_asks(factory_home)] == [("ask", "permission", "answered_in_tab", "tab")]


async def test_a_turn_end_closes_only_the_cards_that_opened_before_its_hook_started(sidecar, factory_home):
    """A Stop that reaches Cowork after a card opened, from a relay that started before the card, ended the agent's
    turn before the card's call, so the card waits for that call."""
    hooks = recorded_hooks("tab_asks")
    prompt, used, stop = hooks[5], hooks[9], hooks[13]
    assert [hook["hook_event_name"] for hook in (prompt, used, stop)] == ["UserPromptSubmit", "PostToolUse", "Stop"]
    seq = launch(factory_home, model="gpt-6-luna")
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await replay(server, [hooks[0], prompt])
        started = datetime.now(UTC) - timedelta(seconds=1)
        await open_permission(factory_home, seq, recorded_requests("tab_asks")[1], ask_id="ask")
        await post(server, {**stop, "started_at": started.isoformat()})
        assert [ask[:3] for ask in stored_asks(factory_home)] == [("ask", "permission", "open")]
        await post(server, used)
    assert [ask[:4] for ask in stored_asks(factory_home)] == [("ask", "permission", "answered_in_tab", "tab")]


async def test_an_esc_while_the_inbox_holds_the_call_closes_the_card_and_returns_the_call(sidecar, factory_home):
    """The recorded p1 escalation's Esc, while the Inbox still holds its ``permission_request`` call: the Interrupt
    closes the card in the tab and releases the hold, so the call returns with no decision."""
    hooks = recorded_hooks("tab_asks")
    interrupt = next(hook for hook in hooks if hook["hook_event_name"] == "Interrupt")
    seq = launch(factory_home, model="gpt-6-luna")
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await replay(server, hooks[:2])
        hold = await open_permission(factory_home, seq, recorded_requests("tab_asks")[0], ask_id="ask")
        assert projection(factory_home)["state"] == "needs_you"
        await post(server, interrupt)
    asks = stored_asks(factory_home)
    assert [ask[:7] for ask in asks] == [("ask", "permission", "answered_in_tab", "tab", None, None, False)]
    assert asks[0][7]["interrupted"] is True
    assert (hold.deliveries, hold.releases) == ([], 1)
    assert [kind for kind, _, _ in recorded(factory_home)][-2:] == ["turn.ended", "ask.answered"]
    assert projection(factory_home)["state"] == "idle"


async def test_a_sent_answer_waits_for_its_receipt_through_the_calls_post_tool_use_and_the_turns_end(
    sidecar, factory_home,
):
    """The recorded o-allow turn, with the bridge's receipt late: the Inbox's allow reached the call, so neither the
    call's PostToolUse nor the Stop is an answer in the tab, and the receipt closes the card."""
    hooks = recorded_hooks("tab_asks")
    prompt, used, stop = hooks[14], hooks[17], hooks[20]
    assert [hook["hook_event_name"] for hook in (prompt, used, stop)] == ["UserPromptSubmit", "PostToolUse", "Stop"]
    seq = launch(factory_home, model="gpt-6-luna")
    broker = get_ask_broker(db_uri=factory_home.db_uri)
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await replay(server, [hooks[0], prompt])
        await open_permission(factory_home, seq, recorded_requests("tab_asks")[2], ask_id="ask")
        await asyncio.to_thread(broker.answer, ask_id="ask", body={"decision": "allow_once"})
        await replay(server, [used, stop])
        assert [ask[:7] for ask in stored_asks(factory_home)] == [
            ("ask", "permission", "open", None, "allow_once", None, True),
        ]
        await asyncio.to_thread(broker.confirm, ask_id="ask")
    assert [ask[:7] for ask in stored_asks(factory_home)] == [
        ("ask", "permission", "answered", "inbox", "allow_once", None, True),
    ]
    assert projection(factory_home)["state"] == "idle"


async def test_two_cards_for_the_same_command_close_oldest_first(sidecar, factory_home):
    """Each PostToolUse of the command closes one card, the one that opened first."""
    hooks = recorded_hooks("tab_asks")
    prompt, used = hooks[5], hooks[9]
    seq = launch(factory_home, model="gpt-6-luna")
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await replay(server, [hooks[0], prompt])
        for ask_id in ("first", "second"):
            await open_permission(factory_home, seq, recorded_requests("tab_asks")[1], ask_id=ask_id)
        # The relay's retry of the same PostToolUse stores nothing twice.
        await replay(server, [used, used])
        assert [ask[:3] for ask in stored_asks(factory_home)] == [
            ("first", "permission", "answered_in_tab"), ("second", "permission", "open"),
        ]
        # The same command's next run.
        await post(server, {**used, "tool_use_id": f"{used['tool_use_id']}-again"})
    assert [ask[:3] for ask in stored_asks(factory_home)] == [
        ("first", "permission", "answered_in_tab"), ("second", "permission", "answered_in_tab"),
    ]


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
