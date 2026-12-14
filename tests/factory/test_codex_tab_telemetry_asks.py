"""A Codex tab at watch level ``telemetry`` raises no hook ask, and its ``ask_user`` still reaches the Inbox.

Codex runs no hook of a tab whose hooks it doesn't trust, so such a tab's permission prompts and Plan mode questions
stay in its Terminal, and its Agents row says so ("Asks show in its terminal", with Open Terminal). A launched tab
can't reach this level, since desktop runs the trust step in place of an untrusted launch, so these tests replay a
row's events. ``ask_user`` arrives through the ``cowork`` entry, which needs no hook, so it opens an Inbox question.
"""

import asyncio
import sys
from dataclasses import replace

import httpx
import pytest

from cowork import app_secret
from cowork.capability_tokens import mint
from cowork.factory.contract import FACTORY_SIGNED_IN_HEADER
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.events import SessionStarted
from cowork.factory.session_rows import read_session_row_in_transaction
from cowork.factory.session_state import SessionProjection
from cowork.factory.write_path import read_transaction
from cowork.server import create_app
from tests._launch_handoff import PROOF, TOKEN
from tests.factory import test_factory_mcp as mcp_fixture
from tests.factory.test_codex_hook_adapter import SESSION, batch, launch, projection, register_tab
from tests.factory.test_codex_tab import CODEX_CONVERSATION
from tests.factory.test_factory_hooks_transport import sidecar as desktop_sidecar
from tests.factory.test_mcp_questions import call, wait_for_open
from tests.factory.test_otlp_receiver import _attribute, _export, _register

sidecar = desktop_sidecar
caller = mcp_fixture.caller


def own_approval(conversation):
    """What a telemetry-only Codex tab exports when the user approves a command in its Terminal: the decision, then
    the command's result. The records are hand-built from Codex's event names, not recorded. Cowork's receiver
    drops both events today, so the check that they open no ask guards against a later reader that would."""
    common = [_attribute(key="conversation.id", value=conversation), _attribute(key="tool_name", value="shell"),
              _attribute(key="call_id", value="call-1")]
    return {"resourceLogs": [{"scopeLogs": [{"logRecords": [
        {"attributes": [_attribute(key="event.name", value="codex.tool_decision"), *common,
                        _attribute(key="decision", value="approved"), _attribute(key="source", value="user")]},
        {"attributes": [_attribute(key="event.name", value="codex.tool_result"), *common,
                        _attribute(key="arguments", value='{"command":["curl","api.github.com"]}'),
                        _attribute(key="success", value="true")]},
    ]}]}]}


def ask_events(db_uri):
    return [event.kind for event in events_after(db_uri=db_uri, after=0) if event.kind.startswith("ask.")]


@pytest.mark.skipif(sys.platform not in {"linux", "darwin"}, reason="Unix desktop hook socket")
async def test_a_telemetry_row_points_to_its_terminal_and_its_own_approvals_open_no_ask(sidecar, factory_home):
    seq = launch(factory_home)
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        register_tab(factory_home, seq)
        await _export(server=server, session=SESSION, batch=batch(CODEX_CONVERSATION))
        await _export(server=server, session=SESSION, batch=own_approval(CODEX_CONVERSATION))
    row = SessionProjection.model_validate(projection(factory_home))
    assert (row.watch_level, row.watch_cause) == ("telemetry", "no_hooks")
    # The Agents row's line "Asks show in its terminal", with Open Terminal.
    assert "asks_in_terminal" in row.watch_codes and row.watch_action_code == "open_terminal"
    assert factory_home.rows(sql="SELECT ask_id FROM asks", parameters=()) == []
    assert ask_events(factory_home.db_uri) == []


async def test_ask_user_from_a_telemetry_tab_opens_an_inbox_question(caller, handoff_held, monkeypatch):
    scope, _, private = caller
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, scope.user_id)
    tab = replace(scope, harness="codex_tab")
    seq = mcp_fixture.launch(tab, "telemetry-tab", "Start work").row.seq
    token = mint(purpose="mcp", session_id="telemetry-tab", scope=replace(tab, launch_seq=seq))
    append_event(db_uri=scope.db_uri, event=SessionStarted(
        user_id=scope.user_id, project_id=scope.project_id, work_item_id=scope.work_item_id,
        session_id="telemetry-tab", harness="codex_tab", harness_session_id=CODEX_CONVERSATION, source="otel",
        source_event_id=f"codex:telemetry:{seq}", data={"cwd": ""},
    ))
    with read_transaction(db_uri=scope.db_uri) as db:
        row = read_session_row_in_transaction(session=db, user_id=scope.user_id, project_id=scope.project_id,
                                              session_id="telemetry-tab")
    assert (row.watch_level, row.watch_action_code) == ("telemetry", "open_terminal")
    task = asyncio.create_task(call(private, token, arguments={"question": "Which file first?"}))
    ask, = await wait_for_open(scope)
    assert (ask.session_id, ask.harness, ask.kind, ask.source) == ("telemetry-tab", "codex_tab", "question", "mcp")
    assert "inbox" in ask.answerable_in
    window = {"Authorization": f"Bearer {TOKEN}", app_secret.WINDOW_PROOF_HEADER: PROOF, FACTORY_SIGNED_IN_HEADER: "1"}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()),
                                 base_url="http://127.0.0.1:26866") as public:
        answered = await public.post(f"/api/v1/factory/asks/{ask.ask_id}/answer", headers=window,
                                     json={"answers": [{"index": 0, "text": "src/sync.py"}]})
        assert answered.status_code == 200, answered.text
    assert await task == {"answer": "src/sync.py", "answered_in": "inbox"}
    assert ask_events(scope.db_uri) == ["ask.opened", "ask.answered"]
