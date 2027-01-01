"""One authenticated call owns its question, its private answer, and its single restart retry."""

import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from sqlmodel import select

from cowork import app_secret
from cowork.capability_tokens import SessionScope
from cowork.factory import ask_broker, engine_events, mcp_questions
from cowork.factory.ask_answers import AskError
from cowork.factory.ask_broker import finish_in_transaction, get_ask_broker
from cowork.factory.contract import COWORK_TOOL_TIMEOUT_SECONDS, FACTORY_SIGNED_IN_HEADER
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.mcp_bridge import QUESTION_DELIVERED, QUESTION_RECEIPT_HEADER, QUESTION_RECEIPTS_SUPPORTED, TOOL_TIMEOUT_HEADER
from cowork.factory.credentials import MCP_PATH, MCP_TOKEN_HEADER
from cowork.factory.event_stream import events_after
from cowork.factory.kept_asks import keep_withdrawn_in_transaction
from cowork.factory.models import AskRow
from cowork.factory.snapshot import read_factory_state
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.server import create_app
from tests._launch_handoff import PROOF, TOKEN
from tests.factory import test_factory_mcp as mcp_fixture
from tests.support.waits import HANG_SECONDS


caller = mcp_fixture.caller


BRIDGE = "1" * 32
QUESTION = {"question": "Which side wins?", "options": ["part a", "part b"], "files": ["src/auth.py"]}


async def raw_call(client, token, *, request_id=7, bridge=BRIDGE, retry=False, arguments=QUESTION, tool_timeout=None):
    headers = {MCP_TOKEN_HEADER: token, "X-Cowork-MCP-Client": bridge, QUESTION_RECEIPTS_SUPPORTED: "1"}
    if tool_timeout is not None:
        headers[TOOL_TIMEOUT_HEADER] = tool_timeout
    if retry:
        headers["X-Cowork-MCP-Retry"] = "1"
    response = await client.post(MCP_PATH, headers=headers, json={
        "jsonrpc": "2.0", "id": request_id, "method": "tools/call", "params": {"name": "ask_user", "arguments": arguments},
    })
    response.raise_for_status()
    return response


async def confirm(client, token, receipt, *, request_id=7, bridge=BRIDGE):
    response = await client.post(MCP_PATH, headers={MCP_TOKEN_HEADER: token, "X-Cowork-MCP-Client": bridge}, json={
        "jsonrpc": "2.0", "method": QUESTION_DELIVERED, "params": {"requestId": request_id, "receipt": receipt},
    })
    assert response.status_code == 202


async def call(client, token, *, request_id=7, bridge=BRIDGE, retry=False, arguments=QUESTION, tool_timeout=None):
    response = await raw_call(client, token, request_id=request_id, bridge=bridge, retry=retry, arguments=arguments,
                              tool_timeout=tool_timeout)
    if receipt := response.headers.get(QUESTION_RECEIPT_HEADER):
        await confirm(client, token, receipt, request_id=request_id, bridge=bridge)
    result = response.json()["result"]
    text = result["content"][0]["text"]
    return text if result["isError"] else json.loads(text)


async def cancel(client, token, *, request_id=7, bridge=BRIDGE):
    response = await client.post(MCP_PATH, headers={MCP_TOKEN_HEADER: token, "X-Cowork-MCP-Client": bridge}, json={
        "jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": request_id},
    })
    assert (response.status_code, response.content) == (202, b"")


def rows(scope):
    with read_transaction(db_uri=scope.db_uri) as db:
        return list(db.exec(select(AskRow).order_by(AskRow.opened_seq)))


async def wait_for_open(scope, *, count=1):
    async with asyncio.timeout(HANG_SECONDS):
        while True:
            opened = [row for row in await asyncio.to_thread(rows, scope) if row.state == "open"]
            if len(opened) == count:
                return opened
            await asyncio.sleep(0.01)


@pytest.mark.parametrize("harness", ["claude_code", "codex_tab", "codex_engine"])
async def test_first_proved_answer_settles_the_call_and_only_its_length_is_stored(caller, handoff_held, harness, monkeypatch):
    scope, _, private = caller
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, scope.user_id)
    token = mcp_fixture.agent_token(scope, "asking", harness=harness)
    task = asyncio.create_task(call(private, token, arguments={"question": "How should I merge these?"}))
    ask, = await wait_for_open(scope)
    assert (ask.work_item_id, ask.session_id, ask.harness, ask.source) == ("work", "asking", harness, "mcp")
    answer = " Bóth, keep 🦉  "
    path = f"/api/v1/factory/asks/{ask.ask_id}/answer"
    body = {"answers": [{"index": 0, "text": answer}]}
    bearer = {"Authorization": f"Bearer {TOKEN}"}
    window = {**bearer, app_secret.WINDOW_PROOF_HEADER: PROOF}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://127.0.0.1:26866") as public:
        unproved = await public.post(path, json=body, headers=bearer)
        assert unproved.status_code == 403 and not task.done()
        signed_out = await public.post(path, json=body, headers=window)
        assert signed_out.status_code == 401 and rows(scope)[0].sent_at is None
        window[FACTORY_SIGNED_IN_HEADER] = "1"
        monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "different-account")
        wrong_owner = await public.post(path, json=body, headers=window)
        assert wrong_owner.status_code == 404 and rows(scope)[0].sent_at is None
        monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, scope.user_id)
        clicks = await asyncio.gather(*(public.post(path, json=body, headers=window) for _ in range(2)))
        assert sorted(click.status_code for click in clicks) == [200, 409]
        assert next(click.json() for click in clicks if click.status_code == 200)["state"] == "open"
    assert await task == {"answer": answer, "answered_in": "inbox"}
    closed, = rows(scope)
    assert (closed.state, closed.answer_chars, closed.answer_text, closed.decision) == ("answered", len(answer), None, None)
    events = [event for event in events_after(db_uri=scope.db_uri, after=0) if event.kind.startswith("ask.")]
    assert [event.kind for event in events] == ["ask.opened", "ask.answered"]
    assert answer not in json.dumps([event.data for event in events], ensure_ascii=False)
    assert await call(private, token, retry=True, arguments={"question": "How should I merge these?"}) == "question_already_closed"


async def test_cancel_and_restart_retry_are_bound_to_the_session_client_and_typed_request_id(caller):
    scope, _, client = caller
    token = mcp_fixture.agent_token(scope, "tab", harness="codex_tab")
    other = mcp_fixture.agent_token(scope, "coordinator", flow_agent="coordinator", work_item_id=None)
    first = asyncio.create_task(call(client, token))
    second = asyncio.create_task(call(client, other))
    opened = await wait_for_open(scope, count=2)
    original = next(row for row in opened if row.session_id == "tab")
    coordinator = next(row for row in opened if row.session_id == "coordinator")
    assert coordinator.work_item_id is None and original.ask_id != coordinator.ask_id
    await cancel(client, token, request_id="7")
    await cancel(client, token, bridge="2" * 32)
    assert all(row.state == "open" for row in rows(scope))
    await cancel(client, other)
    assert await second == "no_answer"
    broker = get_ask_broker(db_uri=scope.db_uri)
    with pytest.raises(AskError) as late:
        broker.answer(ask_id=coordinator.ask_id, owner_for_mcp=lambda: scope.user_id, body={"answers": [{"index": 0, "values": ["part a"]}]})
    assert late.value.status_code == 409
    assert not first.done()
    await asyncio.to_thread(broker.recover)
    assert await first == "no_answer"
    reconnected = asyncio.create_task(call(client, token, retry=True))
    fresh, = await wait_for_open(scope)
    assert fresh.ask_id != original.ask_id
    assert fresh.files == QUESTION["files"] and fresh.expires_at == original.expires_at
    assert await call(client, token) == "question_in_progress"
    duplicate = asyncio.create_task(call(client, token, retry=True))
    assert await asyncio.wait_for(reconnected, timeout=5) == "no_answer"
    await asyncio.to_thread(broker.answer, ask_id=fresh.ask_id, owner_for_mcp=lambda: scope.user_id, body={"answers": [{"index": 0, "values": ["part b"]}]})
    assert await duplicate == {"answer": "part b", "answered_in": "inbox"}
    assert {row.ask_id: row.state for row in rows(scope)} == {
        original.ask_id: "withdrawn", coordinator.ask_id: "answered_in_tab", fresh.ask_id: "answered",
    }
    assert await call(client, other, retry=True) == "question_already_closed"
    assert await call(client, token, retry=True) == "question_already_closed"
    assert await call(client, token, retry=True, request_id=9) == "question_retry_unknown"
    withdraw, = [e for e in events_after(db_uri=scope.db_uri, after=0) if e.kind == "ask.withdrawn"]
    assert withdraw.data["reason"] == "Cowork restarted"


async def test_expiry_closes_the_hosted_call_even_without_a_snapshot(caller, monkeypatch):
    scope, _, client = caller
    token = mcp_fixture.agent_token(scope, "tab", harness="codex_tab")
    monkeypatch.setattr(mcp_questions, "ASK_USER_TIMEOUT_SECONDS", 0.03)
    # The question stays in the Inbox as a kept card, and the agent reads that it should not ask it again.
    assert await asyncio.wait_for(call(client, token), timeout=2) == mcp_questions.ASK_USER_TIMEOUT_TEXT
    row, kept = rows(scope)
    assert (row.state, row.expiry_effect, row.answer_chars) == ("expired", "no_answer", None)
    assert (kept.kind, kept.state, kept.kept_from, kept.kept["cut"]) == ("kept_ask", "open", row.ask_id, "timeout")
    # The agent asked through the tool, so the card's answer can reach it as a line.
    assert kept.kept["actions"] == ["answer", "ask_again", "dismiss"]
    events = [e for e in events_after(db_uri=scope.db_uri, after=0) if e.kind.startswith("ask.")]
    assert [event.kind for event in events] == ["ask.opened", "ask.expired", "ask.opened"]


async def test_a_snapshot_that_expires_the_question_first_still_says_it_stays_in_the_inbox(caller):
    """A window's snapshot expires the question on the wall clock before the call's own timer fires, as after the
    machine slept. The deadline kept the question as a card all the same, so the agent reads the timeout text."""
    scope, _, client = caller
    token = mcp_fixture.agent_token(scope, "claude", harness="claude_code")
    waiting = asyncio.create_task(call(client, token))
    question, = await wait_for_open(scope)
    await asyncio.to_thread(get_ask_broker(db_uri=scope.db_uri).settle_deadlines, ask_ids=[question.ask_id],
                            now=datetime.now(UTC) + timedelta(minutes=11))
    assert await asyncio.wait_for(waiting, timeout=2) == mcp_questions.ASK_USER_TIMEOUT_TEXT
    row, kept = rows(scope)
    assert (row.state, kept.kept_from, kept.kept["cut"]) == ("expired", row.ask_id, "timeout")


async def test_an_engine_agents_expired_question_stays_in_the_inbox_as_a_card(caller, monkeypatch):
    scope, token, client = caller
    monkeypatch.setattr(mcp_questions, "ASK_USER_TIMEOUT_SECONDS", 0.03)
    assert await asyncio.wait_for(call(client, token), timeout=2) == mcp_questions.ASK_USER_TIMEOUT_TEXT
    row, kept = rows(scope)
    assert (row.state, kept.kind, kept.state, kept.kept_from) == ("expired", "kept_ask", "open", row.ask_id)
    assert kept.kept["actions"] == ["answer", "ask_again", "dismiss"]


async def test_a_restart_keeps_an_engine_agents_question_and_its_old_bridge_opens_no_second_one(caller):
    scope, token, client = caller
    waiting = asyncio.create_task(call(client, token))
    question, = await wait_for_open(scope)
    broker = get_ask_broker(db_uri=scope.db_uri)
    await asyncio.to_thread(broker.recover)
    assert await waiting == "no_answer"
    kept, = await wait_for_open(scope)
    assert (kept.kind, kept.kept_from, kept.kept["cut"]) == ("kept_ask", question.ask_id, "quit")
    assert await call(client, token, retry=True) == "question_already_closed"

    def mark_sent():
        with write_transaction(db_uri=scope.db_uri) as db:
            card = db.get(AskRow, kept.ask_id)
            card.sent_at, card.decision, card.answer_chars = datetime.now(UTC), "answer", 4

    # The next start leaves the card open, and one that a crash left Sent takes a new click.
    await asyncio.to_thread(mark_sent)
    await asyncio.to_thread(broker.recover)
    assert [(row.ask_id, row.state, row.sent_at, row.decision, row.answer_chars) for row in rows(scope)][1:] == [
        (kept.ask_id, "open", None, None, None)]


HOUR = timedelta(hours=1)
DECLARED = str(COWORK_TOOL_TIMEOUT_SECONDS)


def settle(scope, *asks, now=None):
    return asyncio.to_thread(get_ask_broker(db_uri=scope.db_uri).settle_deadlines,
                             ask_ids=[ask.ask_id for ask in asks], now=now or datetime.now(UTC))


async def answer_open(scope, ask):
    await asyncio.to_thread(get_ask_broker(db_uri=scope.db_uri).answer, ask_id=ask.ask_id,
                            owner_for_mcp=lambda: scope.user_id, body={"answers": [{"index": 0, "values": ["part a"]}]})


async def queue_of(scope, client, token, *, count, tool_timeout=None):
    """``count`` questions of one agent, asked one after another, and the call that waits on each."""
    calls = []
    for number in range(count):
        calls.append(asyncio.create_task(call(client, token, request_id=number, tool_timeout=tool_timeout)))
        await wait_for_open(scope, count=number + 1)
    return calls, rows(scope)


@pytest.mark.parametrize(("harness", "tool_timeout"), [
    ("codex_engine", None), ("codex_tab", DECLARED), ("claude_code", DECLARED),
])
async def test_a_held_questions_ten_minutes_start_when_the_last_ask_before_it_closes(caller, harness, tool_timeout):
    scope, _, client = caller
    token = mcp_fixture.agent_token(scope, "agent", harness=harness)
    calls, (first, second, third) = await queue_of(scope, client, token, count=3, tool_timeout=tool_timeout)
    assert first.expires_at is not None and (second.expires_at, third.expires_at) == (None, None)
    # Hours go by, and neither held question expires.
    await settle(scope, second, third, now=datetime.now(UTC) + 5 * HOUR)
    assert [row.state for row in rows(scope)] == ["open"] * 3
    before = datetime.now(UTC)
    await answer_open(scope, first)
    assert (await calls[0])["answer"] == "part a"
    _, second, third = rows(scope)
    # Only the question that is now first gets its clock, with the full ten minutes.
    assert before + timedelta(seconds=600) <= second.expires_at <= datetime.now(UTC) + timedelta(seconds=600)
    assert third.expires_at is None
    # Another close, or another check, never restarts a clock that runs.
    await settle(scope, second, third)
    assert rows(scope)[1].expires_at == second.expires_at
    await answer_open(scope, second)
    assert (await calls[1])["answer"] == "part a"
    third = rows(scope)[2]
    assert third.expires_at is not None
    await answer_open(scope, third)
    assert (await calls[2])["answer"] == "part a"
    assert [row.state for row in rows(scope)] == ["answered"] * 3


@pytest.mark.parametrize("tool_timeout", [None, "600", "soon", str(COWORK_TOOL_TIMEOUT_SECONDS - 1)])
async def test_a_tab_whose_harness_gives_up_earlier_keeps_the_ten_minutes_of_a_held_question(caller, tool_timeout):
    """An older Cowork launched the tab, so its harness still ends the call at its earlier limit."""
    scope, _, client = caller
    token = mcp_fixture.agent_token(scope, "tab", harness="codex_tab")
    calls, (first, second) = await queue_of(scope, client, token, count=2, tool_timeout=tool_timeout)
    assert second.expires_at - second.opened_at <= timedelta(seconds=599)
    await settle(scope, second, now=second.expires_at)
    assert await calls[1] == mcp_questions.ASK_USER_TIMEOUT_TEXT
    await cancel(client, token, request_id=0)
    await calls[0]


async def test_a_question_still_held_at_the_calls_limit_becomes_a_kept_card(caller, monkeypatch):
    scope, token, client = caller
    monkeypatch.setattr(ask_broker, "COWORK_TOOL_TIMEOUT_SECONDS", 61)
    calls, (first, second) = await queue_of(scope, client, token, count=2)
    # The call's own timer ends it, with no window open, a minute before its harness gives up.
    assert await asyncio.wait_for(calls[1], timeout=5) == mcp_questions.ASK_USER_TIMEOUT_TEXT
    first, second, kept = rows(scope)
    assert (first.state, second.state, kept.kept_from, kept.kept["cut"]) == ("open", "expired", second.ask_id, "timeout")
    await cancel(client, token, request_id=0)
    await calls[0]


async def test_a_held_question_waits_past_its_ten_minutes_with_no_window_open(caller, monkeypatch):
    """The call wakes while an older ask holds its question, waits on, and expires the question its ten minutes after
    the older ask closed."""
    scope, token, client = caller
    calls, (first, second) = await queue_of(scope, client, token, count=2)
    for module in (ask_broker, mcp_questions):
        monkeypatch.setattr(module, "ASK_USER_TIMEOUT_SECONDS", 0.4)
    third = asyncio.create_task(call(client, token, request_id=2))
    await wait_for_open(scope, count=3)
    await asyncio.sleep(1)
    assert not third.done() and rows(scope)[2].expires_at is None
    for number in range(2):
        await cancel(client, token, request_id=number)
        await calls[number]
    assert await asyncio.wait_for(third, timeout=5) == mcp_questions.ASK_USER_TIMEOUT_TEXT
    closed = rows(scope)[2]
    assert (closed.closed_at - closed.expires_at).total_seconds() < 0.4
    assert closed.expires_at > rows(scope)[1].closed_at


async def test_an_older_ask_that_stops_holding_while_open_starts_the_clock_at_the_next_state_read(caller):
    scope, token, client = caller
    calls, (first, second) = await queue_of(scope, client, token, count=2)

    def leave_it_to_the_tab():
        with write_transaction(db_uri=scope.db_uri) as db:
            db.get(AskRow, first.ask_id).answerable_in = ["tab"]

    await asyncio.to_thread(leave_it_to_the_tab)
    assert rows(scope)[1].expires_at is None
    state = await asyncio.to_thread(read_factory_state, db_uri=scope.db_uri)
    shown = next(ask for ask in state.open_asks if ask.ask_id == second.ask_id)
    assert shown.expires_at is not None and shown.expires_at == rows(scope)[1].expires_at
    for number, waiting in enumerate(calls):
        await cancel(client, token, request_id=number)
        await waiting


async def test_a_restart_retry_of_a_held_question_is_held_again(caller):
    scope, _, client = caller
    token = mcp_fixture.agent_token(scope, "tab", harness="codex_tab")
    calls, originals = await queue_of(scope, client, token, count=2, tool_timeout=DECLARED)
    broker = get_ask_broker(db_uri=scope.db_uri)
    await asyncio.to_thread(broker.recover)
    assert [await waiting for waiting in calls] == ["no_answer"] * 2
    retries = []
    for number in range(2):
        retries.append(asyncio.create_task(call(client, token, request_id=number, retry=True, tool_timeout=DECLARED)))
        opened = await wait_for_open(scope, count=number + 1)
    first, second = opened
    assert first.expires_at == originals[0].expires_at and second.expires_at is None
    await answer_open(scope, first)
    assert (await retries[0])["answer"] == "part a"
    assert rows(scope)[-1].expires_at >= datetime.now(UTC) + timedelta(seconds=590)
    await answer_open(scope, second)
    assert (await retries[1])["answer"] == "part a"


async def test_a_running_clock_survives_restart_retries_that_land_out_of_order(caller):
    scope, _, client = caller
    token = mcp_fixture.agent_token(scope, "tab", harness="codex_tab")
    calls, (running, held) = await queue_of(scope, client, token, count=2, tool_timeout=DECLARED)
    await asyncio.to_thread(get_ask_broker(db_uri=scope.db_uri).recover)
    assert [await waiting for waiting in calls] == ["no_answer"] * 2
    # The restart closes both, and starts no clock on the held one in between.
    assert [row.expires_at for row in rows(scope)] == [running.expires_at, None]
    retries = {}
    for count, number in enumerate((1, 0), start=1):
        retries[number] = asyncio.create_task(call(client, token, request_id=number, retry=True, tool_timeout=DECLARED))
        opened = await wait_for_open(scope, count=count)
    newer, older = opened
    assert older.expires_at == running.expires_at and newer.expires_at is not None
    for ask, number in ((newer, 1), (older, 0)):
        await answer_open(scope, ask)
        assert (await retries[number])["answer"] == "part a"


async def test_an_approval_code_recorded_first_holds_the_engines_question(caller, monkeypatch):
    """The Factory may not have stored the approval yet as the question's call arrives, so the open stores it."""
    scope, _, client = caller
    token = mcp_fixture.agent_token(scope, "engine", harness="codex_engine")
    drained = []
    monkeypatch.setattr(engine_events, "drain_engine_events", lambda **task: drained.append(task["session_id"]))
    waiting = asyncio.create_task(call(client, token))
    opened, = await wait_for_open(scope)
    assert drained == [opened.session_id]
    await answer_open(scope, opened)
    assert (await waiting)["answer"] == "part a"


async def test_a_cancelled_call_returns_plain_no_answer_and_keeps_no_card(caller):
    scope, _, client = caller
    token = mcp_fixture.agent_token(scope, "claude", harness="claude_code")
    waiting = asyncio.create_task(call(client, token))
    await wait_for_open(scope)
    await cancel(client, token)
    assert await waiting == "no_answer"
    row, = rows(scope)
    assert row.state != "open"


@pytest.mark.parametrize(("budget", "remaining"), [(0.25, 0.075), (3, 1.95), (600, 598.95)])
def test_codex_charges_wire_time_while_claude_gets_the_full_hold(monkeypatch, budget, remaining):
    scope = SessionScope(db_uri="sqlite://", user_id="owner", project_id="project", work_item_id="work",
                         harness="codex_engine", flow_agent="build", launch_mode=None)
    now = datetime.now(UTC)
    monkeypatch.setattr(mcp_questions, "ASK_USER_TIMEOUT_SECONDS", budget)
    request = mcp_questions.QuestionRequest("bridge", 4, False, now.timestamp() - 0.05)
    for harness in ("codex_tab", "codex_engine", "claude_code"):
        seconds = (request.deadline(now=now, scope=replace(scope, harness=harness)) - now).total_seconds()
        assert seconds == pytest.approx(budget if harness == "claude_code" else remaining, abs=0.000002)
    assert replace(request, started_at=now.timestamp() + 600).deadline(now=now, scope=scope) == (
        replace(request, started_at=None).deadline(now=now, scope=scope)
    )
    assert replace(request, started_at=now.timestamp() - budget).deadline(now=now, scope=scope) == now


async def test_reconnect_uses_the_original_deadline_and_rejects_a_second_recovery(caller, monkeypatch):
    scope, _, private = caller
    token = mcp_fixture.agent_token(scope, "tab", harness="codex_tab")
    waiting = asyncio.create_task(call(private, token))
    original, = await wait_for_open(scope)
    broker = get_ask_broker(db_uri=scope.db_uri)
    await asyncio.to_thread(broker.recover)
    assert await waiting == "no_answer"

    class NearOriginalDeadline(datetime):
        @classmethod
        def now(cls, tz=None):
            return original.expires_at - timedelta(milliseconds=20)

    monkeypatch.setattr(mcp_questions, "datetime", NearOriginalDeadline)
    assert await asyncio.wait_for(call(private, token, retry=True), timeout=2) == mcp_questions.ASK_USER_TIMEOUT_TEXT
    withdrawn, expired, kept = rows(scope)
    assert kept.kept_from == expired.ask_id
    assert (withdrawn.state, expired.state, expired.expires_at) == ("withdrawn", "expired", original.expires_at)
    await asyncio.to_thread(broker.recover)
    assert await call(private, token, retry=True) == "question_already_closed"
    assert len(rows(scope)) == 3


async def test_preopening_cancellation_unauthenticated_and_native_agent_never_leave_a_card(caller):
    scope, token, client = caller
    await cancel(client, token)
    assert await call(client, token) == "no_answer"
    anton = mcp_fixture.agent_token(scope, "anton-agent", harness="anton")
    names = {tool["name"] for tool in (await mcp_fixture.rpc(client, anton, "tools/list"))["result"]["tools"]}
    assert "ask_user" not in names
    assert await call(client, anton) == "wrong_agent"
    unassigned = mcp_fixture.agent_token(scope, "unassigned", work_item_id=None)
    assert await call(client, unassigned) == "not_your_work_item"
    unauthenticated = await client.post(MCP_PATH, json={
        "jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "ask_user", "arguments": QUESTION},
    })
    assert unauthenticated.status_code == 401
    assert not rows(scope)

@pytest.mark.parametrize("restart", [False, True])
async def test_lost_answer_response_replays_in_memory_or_reopens_after_restart(caller, restart):
    scope, _, client = caller
    token = mcp_fixture.agent_token(scope, "tab", harness="codex_tab")
    task = asyncio.create_task(raw_call(client, token))
    original, = await wait_for_open(scope)
    broker = get_ask_broker(db_uri=scope.db_uri)

    def answer(ask, text):
        return broker.answer(ask_id=ask.ask_id, owner_for_mcp=lambda: scope.user_id,
                             body={"answers": [{"index": 0, "text": text}]})

    sent = await asyncio.to_thread(answer, original, "first choice")
    assert sent.state == "open" and sent.sent_at is not None
    response = await task
    first_receipt = response.headers[QUESTION_RECEIPT_HEADER]
    await confirm(client, token, "incorrect receipt")
    assert rows(scope)[0].state == "open"
    if restart:
        await asyncio.to_thread(broker.recover)
        retry = asyncio.create_task(raw_call(client, token, retry=True))
        fresh, = await wait_for_open(scope)
        assert fresh.ask_id != original.ask_id and fresh.expires_at == original.expires_at
        await asyncio.to_thread(answer, fresh, "second choice")
        response = await retry
        await confirm(client, token, first_receipt)
    else:
        fresh = original
        response = await raw_call(client, token, retry=True)
    text = response.json()["result"]["content"][0]["text"]
    assert json.loads(text)["answer"] == ("second choice" if restart else "first choice")
    assert rows(scope)[-1].state == "open"
    await confirm(client, token, response.headers[QUESTION_RECEIPT_HEADER])
    await confirm(client, token, response.headers[QUESTION_RECEIPT_HEADER])
    closed = rows(scope)
    assert [(row.ask_id, row.state) for row in closed][-1] == (fresh.ask_id, "answered")
    assert [(event.kind, event.data["ask_id"]) for event in events_after(db_uri=scope.db_uri, after=0)
            if event.kind == "ask.answered"] == [("ask.answered", fresh.ask_id)]
    if restart:
        assert closed[0].state == "withdrawn" and closed[0].answer_chars is None


async def test_a_restart_retry_matches_a_stored_question_that_leaves_a_default_out(caller):
    scope, _, client = caller
    token = mcp_fixture.agent_token(scope, "tab", harness="codex_tab")
    first = asyncio.create_task(raw_call(client, token))
    original, = await wait_for_open(scope)

    def leave_is_other_out():
        with write_transaction(db_uri=scope.db_uri) as db:
            row = db.get(AskRow, original.ask_id)
            row.questions = [{key: value for key, value in item.items() if key != "is_other"} for item in row.questions]
            db.add(row)

    await asyncio.to_thread(leave_is_other_out)
    broker = get_ask_broker(db_uri=scope.db_uri)
    await asyncio.to_thread(broker.recover)
    await first
    retry = asyncio.create_task(raw_call(client, token, retry=True))
    fresh, = await wait_for_open(scope)
    assert (fresh.ask_id, fresh.expires_at) == (original.ask_id + "-retry", original.expires_at)
    await asyncio.to_thread(broker.answer, ask_id=fresh.ask_id, owner_for_mcp=lambda: scope.user_id,
                            body={"answers": [{"index": 0, "values": ["part a"]}]})
    response = await retry
    assert json.loads(response.json()["result"]["content"][0]["text"])["answer"] == "part a"


async def test_escaped_answer_must_fit_before_reservation(caller, monkeypatch):
    scope, token, client = caller
    waiting = asyncio.create_task(call(client, token))
    original, = await wait_for_open(scope)
    broker = get_ask_broker(db_uri=scope.db_uri)
    monkeypatch.setattr(mcp_questions, "MAX_MESSAGE_BYTES", 512)
    with pytest.raises(AskError) as too_large:
        broker.answer(ask_id=original.ask_id, owner_for_mcp=lambda: scope.user_id,
                      body={"answers": [{"index": 0, "text": "🦉" * 50}]})
    assert too_large.value.status_code == 413
    ask, = rows(scope)
    assert ask.state == "open" and ask.sent_at is None and not waiting.done()
    broker.answer(ask_id=original.ask_id, owner_for_mcp=lambda: scope.user_id,
                  body={"answers": [{"index": 0, "text": "🦉"}]})
    assert await waiting == {"answer": "🦉", "answered_in": "inbox"}

async def test_unconfirmed_receipt_releases_the_reserved_question(caller, monkeypatch):
    scope, token, client = caller
    monkeypatch.setattr(mcp_questions, "RECEIPT_TIMEOUT_SECONDS", 0.1)
    waiting = asyncio.create_task(raw_call(client, token))
    original, = await wait_for_open(scope)
    get_ask_broker(db_uri=scope.db_uri).answer(ask_id=original.ask_id, owner_for_mcp=lambda: scope.user_id,
                                              body={"answers": [{"index": 0, "text": "first choice"}]})
    response = await waiting
    assert response.headers[QUESTION_RECEIPT_HEADER]
    await wait_for_open(scope, count=0)
    closed, = rows(scope)
    assert closed.state == "withdrawn" and closed.answer_chars is None
    assert events_after(db_uri=scope.db_uri, after=0)[-1].data["reason"] == "Answer delivery was not confirmed"


async def test_older_bridges_keep_their_tools_without_opening_an_unconfirmable_question(caller):
    scope, token, client = caller
    headers = {MCP_TOKEN_HEADER: token}
    request = {"jsonrpc": "2.0", "id": 7, "method": "tools/list"}
    tools = (await client.post(MCP_PATH, headers=headers, json=request)).json()["result"]["tools"]
    assert {tool["name"] for tool in tools} == set(mcp_fixture.BUILD_TOOL_FIELDS) - {"ask_user"}
    request.update(method="tools/call", params={"name": "ask_user", "arguments": QUESTION})
    result = (await client.post(MCP_PATH, headers=headers, json=request)).json()
    assert result["error"]["code"] == -32602 and not rows(scope)


async def test_a_call_a_quit_cut_off_returns_plain_no_answer_though_its_question_is_kept(caller):
    """Only the ten-minute limit tells the agent that its question stays in the Inbox: a call that a quit or a
    restart ended returns before its card's line can reach the agent."""
    scope, _, client = caller
    token = mcp_fixture.agent_token(scope, "claude", harness="claude_code")
    waiting = asyncio.create_task(call(client, token))
    question, = await wait_for_open(scope)
    with write_transaction(db_uri=scope.db_uri) as db:
        row = db.get(AskRow, question.ask_id)
        finish_in_transaction(session=db, row=row, state="withdrawn", source="sidecar", reason="Agent interrupted")
        assert keep_withdrawn_in_transaction(session=db, ask_ids=[row.ask_id], cut="quit", reason="Agent interrupted")
    get_ask_broker(db_uri=scope.db_uri).release_closed(ask_ids=[question.ask_id])
    assert await waiting == "no_answer"
