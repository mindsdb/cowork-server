"""A hosted Codex tab's permission asks, through the private hooks route the ``cowork-mcp hooks`` bridge relays to.

The ``codex_0_173_permission_*.jsonl`` fixtures hold the messages Codex 0.173.0 sent ``cowork-mcp hooks``, one
per line in arrival order, with the progress tokens left out and the test's own wording replaced: a Bash call per
probe (``shell``), sandbox escalations whose ``description`` restates the command (``sandbox_escalation``), two
MCP tool calls (``mcp_tools``), and a call that Codex canceled at its own tool timeout (``cancelled``).
"""

import asyncio
import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest

from cowork import capability_tokens
from cowork.capability_tokens import SessionScope
from cowork.factory import codex_permission_asks, events
from cowork.factory.ask_answers import PermissionAnswer, remember_rule
from cowork.factory.ask_broker import AskError, get_ask_broker
from cowork.factory.ask_records import HookMatch, ask_from_row
from cowork.factory.claude_permission_asks import _digest
from cowork.factory.codex_hook_inputs import permission_match_key
from cowork.factory.codex_permission_asks import DENIED_MESSAGE, permission_ask_id
from cowork.factory.contract import CODEX_PERMISSION_HOLD_SECONDS, CODEX_TAB_INBOX_ANSWERS_VERSION
from cowork.factory.credentials import MCP_HOOKS_PATH, MCP_TOKEN_HEADER
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.hooks import create_hook_app
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.mcp_bridge import NO_DECISION, QUESTION_DELIVERED, QUESTION_DISCONNECTED, QUESTION_RECEIPT_HEADER
from cowork.factory.models import AskRow
from cowork.factory.records import launch_pick
from cowork.factory.write_path import read_transaction

SESSION = "codex-permission-tab"
CLIENT = "a" * 32
FIXTURES = Path(__file__).with_name("fixtures")


def decision_text(decision: dict) -> str:
    return json.dumps({"hookSpecificOutput": {"hookEventName": "PermissionRequest", "decision": decision}})


ALLOW = decision_text({"behavior": "allow"})
DENY = decision_text({"behavior": "deny", "message": "Denied in Cowork"})


def recorded_calls(name: str) -> list[dict]:
    """The ``permission_request`` calls of one recorded run, in order."""
    messages = [json.loads(line) for line in (FIXTURES / f"codex_0_173_permission_{name}.jsonl").read_text().splitlines()]
    return [message for message in messages if message["method"] == "tools/call"]


@dataclass
class Tab:
    scope: SessionScope
    token: str
    client: httpx.AsyncClient

    def ask_id(self, request_id: int | str, *, client: str = CLIENT) -> str:
        return permission_ask_id(scope=self.scope, session_id=SESSION, client=client, request_id=request_id)

    async def call(self, message: dict, *, client: str = CLIENT) -> httpx.Response:
        return await self.client.post(MCP_HOOKS_PATH, json=message, headers={
            MCP_TOKEN_HEADER: self.token, "X-Cowork-MCP-Client": client,
        })

    async def notify(self, method: str, request_id: int | str, **params: str) -> None:
        response = await self.client.post(MCP_HOOKS_PATH, json={
            "jsonrpc": "2.0", "method": method, "params": {"requestId": request_id, **params},
        }, headers={MCP_TOKEN_HEADER: self.token, "X-Cowork-MCP-Client": CLIENT})
        assert response.status_code == 202

    def row(self, ask_id: str) -> AskRow | None:
        with read_transaction(db_uri=self.scope.db_uri) as db:
            return db.get(AskRow, ask_id)

    async def opened(self, ask_id: str) -> AskRow:
        """The ask once its call opened it. The call holds the broker's writer lock until its hold is attached."""
        for _ in range(500):
            row = self.row(ask_id)
            if row is not None:
                return row
            await asyncio.sleep(0.01)
        raise AssertionError("the call opened no ask")

    async def decided(self, request_id: int, response: httpx.Response) -> str:
        """The call's hook output, once the bridge confirmed it wrote it to Codex, as it does after each write."""
        text = result(response)["content"][0]["text"]
        await self.notify(QUESTION_DELIVERED, request_id, receipt=response.headers[QUESTION_RECEIPT_HEADER])
        assert self.row(self.ask_id(request_id)).state == "answered"
        return text

    async def answer(self, ask_id: str, decision: str) -> None:
        broker = get_ask_broker(db_uri=self.scope.db_uri)
        await asyncio.to_thread(broker.answer, ask_id=ask_id, body={"decision": decision})


def launch(home, *, harness_version: str | None = CODEX_TAB_INBOX_ANSWERS_VERSION, trust_step: bool = False) -> int:
    pick = events.HarnessPick(harness="codex_tab", mode="manual")
    return append_event(db_uri=home.db_uri, event=events.SessionLaunching(
        user_id="owner", project_id="project", session_id=SESSION, work_item_id="item",
        harness="codex_tab", source="launcher", data=events.SessionLaunchingData(
            name="Codex permissions", mode="manual", flow_agent="build", telemetry="cowork", trust_step=trust_step,
            harness_version=harness_version, launch=launch_pick(launched=pick), started_by="user",
        ),
    )).row.seq


@pytest.fixture
async def tab_at(factory_home, monkeypatch):
    """A Codex tab launched on ``harness_version``, with the mcp token its bridge reads."""
    monkeypatch.setattr(capability_tokens, "_records", {})
    run_factory_migrations(db_uri=factory_home.db_uri)
    clients = []

    def at(harness_version: str | None = CODEX_TAB_INBOX_ANSWERS_VERSION, *, trust_step: bool = False) -> Tab:
        seq = launch(factory_home, harness_version=harness_version, trust_step=trust_step)
        scope = SessionScope(db_uri=factory_home.db_uri, user_id="owner", project_id="project", work_item_id="item",
                             harness="codex_tab", flow_agent="build", launch_mode=None, launch_seq=seq)
        token = capability_tokens.mint(purpose="mcp", session_id=SESSION, scope=scope)
        transport = httpx.ASGITransport(app=create_hook_app(db_uri=factory_home.db_uri))
        clients.append(httpx.AsyncClient(transport=transport, base_url="http://cowork"))
        return Tab(scope=scope, token=token, client=clients[-1])

    yield at
    for client in clients:
        await client.aclose()


@pytest.fixture
def tab(tab_at) -> Tab:
    return tab_at()


def session_row(home) -> dict:
    (stored,), = home.rows(sql="SELECT projection FROM factory_session_rows WHERE session_id=?", parameters=(SESSION,))
    return json.loads(stored)


def result(response: httpx.Response) -> dict:
    assert response.status_code == 200, response.text
    return response.json()["result"]


@pytest.mark.parametrize(("decision", "text"), [("allow_once", ALLOW), ("deny", DENY)])
async def test_the_inbox_answer_goes_back_as_codexs_hook_output_and_the_receipt_confirms_it(tab, decision, text):
    call = recorded_calls("shell")[0]
    pending = asyncio.create_task(tab.call(call))
    ask_id = tab.ask_id(3)
    row = await tab.opened(ask_id)
    assert (row.kind, row.harness, row.source, row.summary, row.answerable_in) == (
        "permission", "codex_tab", "hook", "Bash", ["inbox"],
    )
    assert row.grant["command"] == "echo p1 >> probe-p1.txt"
    assert (row.expiry_effect, row.expires_at - row.opened_at) == ("tab_dialog", timedelta(seconds=30))
    await tab.answer(ask_id, decision)
    response = await pending
    assert result(response) == {"content": [{"type": "text", "text": text}], "isError": False}
    receipt = response.headers[QUESTION_RECEIPT_HEADER]
    sent = tab.row(ask_id)
    assert (sent.state, sent.decision) == ("open", decision) and sent.sent_at is not None
    assert "ask.sent" in [event.kind for event in events_after(db_uri=tab.scope.db_uri, after=0)]
    await tab.notify(QUESTION_DELIVERED, 3, receipt="another-receipt")
    assert tab.row(ask_id).state == "open"
    await tab.notify(QUESTION_DELIVERED, 3, receipt=receipt)
    answered = tab.row(ask_id)
    assert (answered.state, answered.answered_in, answered.decision) == ("answered", "inbox", decision)


def test_the_deny_names_cowork():
    assert DENIED_MESSAGE == "Denied in Cowork"
    assert codex_permission_asks.codex_decision(answer=PermissionAnswer(decision="deny")) == DENY
    assert codex_permission_asks.codex_decision(answer=PermissionAnswer(decision="allow_once")) == ALLOW


async def test_a_bash_card_states_the_command_never_codexs_description(tab):
    """A sandbox escalation's ``description`` restates the command in the model's words. The card shows only the
    command, and the ask keys on the command alone, as the call's PostToolUse does."""
    call = recorded_calls("sandbox_escalation")[0]
    arguments = call["params"]["arguments"]
    pending = asyncio.create_task(tab.call(call))
    row = await tab.opened(tab.ask_id(3))
    assert (row.summary, row.grant["type"], row.grant["command"]) == ("Bash", "command", "git checkout -b part-1")
    assert "elevated access" not in json.dumps([row.summary, row.grant])
    # Codex keeps no rule from a hook's allow, so the card offers no rule to remember.
    assert remember_rule(ask=ask_from_row(row=row)) is None
    assert HookMatch.model_validate(row.hook_match) == HookMatch(
        launch=tab.scope.launch_seq, conversation=_digest(arguments["session_id"]),
        input=permission_match_key(tool_name="Bash", tool_input=arguments["tool_input"]),
        origin="PermissionRequest", tool="Bash",
    )
    await tab.answer(tab.ask_id(3), "allow_once")
    assert await tab.decided(3, await pending) == ALLOW


@pytest.mark.parametrize("clock", ["the window's", "the call's own"])
async def test_an_unanswered_call_returns_no_decision_at_its_deadline_and_the_card_turns_to_the_tab(
    tab_at, monkeypatch, clock,
):
    """At ``CODEX_PERMISSION_HOLD_SECONDS`` the call decides nothing, so Codex shows its own prompt, and only the tab
    answers the card. The deadline is injected: the snapshot's settle runs at a later time, or the hold is zero."""
    if clock == "the call's own":
        monkeypatch.setattr(codex_permission_asks, "CODEX_PERMISSION_HOLD_SECONDS", 0)
    tab = tab_at()
    pending = asyncio.create_task(tab.call(recorded_calls("shell")[0]))
    ask_id = tab.ask_id(3)
    await tab.opened(ask_id)
    if clock == "the window's":
        later = datetime.now(UTC) + timedelta(seconds=CODEX_PERMISSION_HOLD_SECONDS + 1)
        await asyncio.to_thread(get_ask_broker(db_uri=tab.scope.db_uri).settle_deadlines, ask_ids=[ask_id], now=later)
    response = await asyncio.wait_for(pending, 5)
    assert result(response) == NO_DECISION and QUESTION_RECEIPT_HEADER not in response.headers
    row = tab.row(ask_id)
    assert (row.state, row.answerable_in) == ("open", ["tab"])
    with pytest.raises(AskError) as refused:
        await tab.answer(ask_id, "allow_once")
    assert refused.value.status_code == 409


@pytest.mark.parametrize("method", ["notifications/cancelled", QUESTION_DISCONNECTED])
async def test_a_cancelled_or_abandoned_call_returns_no_decision_and_leaves_the_card_to_the_tab(tab, method):
    """Codex's own tool timeout cancels the call (``codex_0_173_permission_cancelled.jsonl``), and a bridge whose
    stdin closed abandons it."""
    [call] = recorded_calls("cancelled")
    pending = asyncio.create_task(tab.call(call))
    ask_id = tab.ask_id(3)
    await tab.opened(ask_id)
    await tab.notify(method, 3)
    assert result(await asyncio.wait_for(pending, 5)) == NO_DECISION
    row = tab.row(ask_id)
    assert (row.state, row.answerable_in, row.sent_at) == ("open", ["tab"], None)


async def test_a_sent_answer_the_bridge_never_wrote_goes_back_to_the_tab_and_the_agent_waits_again(tab, factory_home):
    """The bridge got the Inbox's answer, but Codex's stdin closed before the bridge wrote it, so Codex shows its
    own prompt."""
    pending = asyncio.create_task(tab.call(recorded_calls("shell")[0]))
    ask_id = tab.ask_id(3)
    await tab.opened(ask_id)
    await tab.answer(ask_id, "allow_once")
    assert result(await pending)["content"][0]["text"] == ALLOW
    assert session_row(factory_home)["state"] != "needs_you"
    await tab.notify(QUESTION_DISCONNECTED, 3)
    row = tab.row(ask_id)
    assert (row.state, row.answerable_in, row.sent_at, row.decision) == ("open", ["tab"], None, None)
    kinds = [event.kind for event in events_after(db_uri=tab.scope.db_uri, after=0)]
    assert kinds[-2:] == ["ask.sent", "ask.returned"]
    assert session_row(factory_home)["state"] == "needs_you"


async def test_a_cancellation_that_arrives_before_its_call_opens_no_card(tab):
    await tab.notify("notifications/cancelled", 3)
    assert result(await tab.call(recorded_calls("shell")[0])) == NO_DECISION
    assert tab.row(tab.ask_id(3)) is None


@pytest.mark.parametrize("harness_version", ["0.172.9", None, "codex-cli 0.173.0"])
async def test_below_the_floor_the_card_is_for_the_tab_and_the_call_returns_at_once(tab_at, harness_version):
    tab = tab_at(harness_version)
    assert result(await tab.call(recorded_calls("shell")[0])) == NO_DECISION
    row = tab.row(tab.ask_id(3))
    assert (row.state, row.answerable_in, row.expires_at, row.grant["command"]) == (
        "open", ["tab"], None, "echo p1 >> probe-p1.txt",
    )


async def test_an_mcp_tool_whose_input_the_card_cant_state_goes_to_the_tab_at_once(tab):
    for request_id, call in zip((3, 4), recorded_calls("mcp_tools"), strict=True):
        assert result(await tab.call(call)) == NO_DECISION
        row = tab.row(tab.ask_id(request_id))
        assert (row.answerable_in, row.summary, row.grant) == (["tab"], call["params"]["arguments"]["tool_name"], None)


async def test_a_tool_name_the_card_cant_show_goes_to_the_tab_at_once(tab):
    call = recorded_calls("mcp_tools")[0]
    # The grant reads a line break in the name as text, but the card's title is one line.
    call["params"]["arguments"].update(tool_name="mcp__probe__run\nAllowed by Cowork", tool_input={"command": "ls"})
    assert result(await tab.call(call)) == NO_DECISION
    row = tab.row(tab.ask_id(3))
    assert (row.answerable_in, row.summary) == (["tab"], "Permission")


async def test_a_repeated_call_id_decides_nothing_and_leaves_the_first_call_waiting(tab):
    call = recorded_calls("shell")[0]
    pending = asyncio.create_task(tab.call(call))
    await tab.opened(tab.ask_id(3))
    assert result(await tab.call(call)) == NO_DECISION
    assert not pending.done()
    await tab.answer(tab.ask_id(3), "allow_once")
    assert await tab.decided(3, await pending) == ALLOW


async def test_a_tool_input_sent_as_json_text_reads_as_its_object(tab):
    call = recorded_calls("shell")[0]
    arguments = call["params"]["arguments"]
    arguments["tool_input"] = json.dumps(arguments["tool_input"])
    pending = asyncio.create_task(tab.call(call))
    row = await tab.opened(tab.ask_id(3))
    assert (row.answerable_in, row.grant["command"]) == (["inbox"], "echo p1 >> probe-p1.txt")
    await tab.answer(tab.ask_id(3), "deny")
    assert await tab.decided(3, await pending) == DENY


@pytest.mark.parametrize("change", [
    {"tool_input": "[1, 2]"}, {"tool_input": "{not json"}, {"tool_input": 7}, {"session_id": "not-a-conversation"},
    {"tool_name": ""}, {"_meta": "thread"},
])
async def test_a_call_cowork_cant_read_returns_no_decision_and_opens_no_card(tab, change):
    call = recorded_calls("shell")[0]
    if "_meta" in change:
        call["params"]["_meta"] = change["_meta"]
    else:
        call["params"]["arguments"].update(change)
    assert result(await tab.call(call)) == NO_DECISION
    assert tab.row(tab.ask_id(3)) is None


async def test_a_call_without_the_bridges_client_id_opens_no_card(tab):
    response = await tab.client.post(MCP_HOOKS_PATH, json=recorded_calls("shell")[0], headers={
        MCP_TOKEN_HEADER: tab.token,
    })
    assert result(response) == NO_DECISION
    assert tab.row(tab.ask_id(3)) is None


async def test_the_route_serves_only_the_permission_call(tab):
    call = recorded_calls("shell")[0]
    for method, code in (("tools/list", -32601), ("initialize", -32601), ("server/discover", -32601)):
        response = await tab.call({"jsonrpc": "2.0", "id": 1, "method": method, "params": {}})
        assert response.json()["error"]["code"] == code
    other = {**call, "params": {**call["params"], "name": "ask_user"}}
    assert (await tab.call(other)).json()["error"] == {"code": -32602, "message": "Unknown tool"}


@pytest.mark.parametrize("launched", ["relaunched", "trust step"])
async def test_a_call_from_a_stale_launch_or_the_trust_step_returns_no_decision(tab_at, factory_home, launched):
    tab = tab_at(trust_step=launched == "trust step")
    if launched == "relaunched":
        launch(factory_home)
    assert result(await tab.call(recorded_calls("shell")[0])) == NO_DECISION
    assert tab.row(tab.ask_id(3)) is None


async def test_a_second_call_queues_behind_the_first_until_its_answer_is_sent(tab):
    first, second = recorded_calls("shell")[:2]
    calls = [asyncio.create_task(tab.call(first))]
    await tab.opened(tab.ask_id(3))
    calls.append(asyncio.create_task(tab.call(second)))
    await tab.opened(tab.ask_id(4))
    with pytest.raises(AskError) as queued:
        await tab.answer(tab.ask_id(4), "allow_once")
    assert (queued.value.status_code, queued.value.body) == (409, {"reason": "older_ask_open"})
    await tab.answer(tab.ask_id(3), "allow_once")
    # The first answer is sent and waits on its receipt; the second card answers now.
    await tab.answer(tab.ask_id(4), "deny")
    first_reply, second_reply = await asyncio.gather(*calls)
    assert [await tab.decided(3, first_reply), await tab.decided(4, second_reply)] == [ALLOW, DENY]


async def test_a_permission_request_shows_the_agents_hooks_arrive(tab, factory_home):
    assert session_row(factory_home)["watch_level"] == "none"
    pending = asyncio.create_task(tab.call(recorded_calls("shell")[0]))
    await tab.opened(tab.ask_id(3))
    row = session_row(factory_home)
    assert (row["state"], row["watch_level"], row["seen_hook"]) == ("needs_you", "full", True)
    await tab.notify("notifications/cancelled", 3)
    await pending
