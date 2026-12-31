"""A proposal is inert until both its turn and the user's review complete."""

import asyncio
import json
import sys
from dataclasses import replace
from uuid import uuid4

import httpx
import pytest

from cowork import app_secret
from cowork.common.settings.app_settings import get_app_settings
from cowork.common.settings.user_settings import UserSettings
from cowork.factory import events, hook_listener, rule_proposals
from cowork.factory.contract import FACTORY_SIGNED_IN_HEADER, HostedTabExit
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.hooks import create_hook_app
from cowork.factory.hosted_tabs import record_exit
from cowork.factory.memory_instructions import MEMORY_PROPOSAL_INSTRUCTION
from cowork.factory.session_launches import LaunchSequenceError, active_launch
from cowork.factory.snapshot import read_factory_state
from cowork.server import create_app
from tests._launch_handoff import PROOF, SECRET, TOKEN
from tests.factory import test_factory_mcp as mcp

caller = mcp.caller
QUOTE = "prefer 🦉 purple"
RULE = {"slot": "rules", "scope": "global", "kind": "always", "text": "Use purple.", "quote": QUOTE}


def boundary(scope, *, start, index=1, text=QUOTE, origin="typed", session_id="caller", harness=None, opener="user"):
    harness = harness or scope.harness
    common = dict(user_id=scope.user_id, project_id=scope.project_id, work_item_id=scope.work_item_id,
                  session_id=session_id, harness=harness, source="hook" if harness == "claude_code" else "engine")
    if start:
        spans = [] if origin is None else [events.PromptSpan(start=0, end=len(text), origin=origin)]
        event = events.TurnStarted(**common, data=events.TurnStartedData(
            turn_index=index, opened_by=opener, prompt=text, spans=spans,
        ))
    else:
        event = events.TurnEnded(**common, data=events.TurnEndedData(turn_index=index, reason="stop"))
    return append_event(db_uri=scope.db_uri, event=event).row


async def call(private, token, **args):
    return await mcp.library_call(private, token, "memory_propose", **(RULE | args))


def state(scope):
    return read_factory_state(db_uri=scope.db_uri, owner_user_id=scope.user_id)


@pytest.fixture
def enabled(monkeypatch, factory_home):
    monkeypatch.setenv("COWORK_MEMORY_DIR", str(factory_home.home / "memory"))
    get_app_settings.cache_clear()
    monkeypatch.setattr(rule_proposals, "get_user_settings", lambda scope: UserSettings(memory_mode="copilot"))


@pytest.fixture
async def socket_caller(caller, factory_home):
    scope, token, _ = caller
    if sys.platform == "win32":
        yield caller
        return
    listener = await hook_listener.serve_hook_app(create_hook_app(db_uri=scope.db_uri), home=factory_home.home)
    try:
        async with httpx.AsyncClient(transport=httpx.AsyncHTTPTransport(uds=str(listener.path)),
                                     base_url="http://localhost") as client:
            yield scope, token, client
    finally:
        await listener.stop()


async def test_rule_click_is_owned_atomic_batched_and_undoable(socket_caller, enabled, handoff_held, monkeypatch, factory_home):
    scope, token, private = socket_caller
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, scope.user_id)
    hello = (await mcp.rpc(private, token, "initialize"))["result"]
    assert MEMORY_PROPOSAL_INSTRUCTION == hello["instructions"]
    original = boundary(scope, start=True)
    body = await call(private, token)
    assert isinstance(body, dict), body
    ask_id = body["ask_id"]
    assert body == {"state": "pending", "ask_id": ask_id}
    assert await call(private, token) == body
    assert await call(private, token, text="Use green.") == body
    assert not state(scope).open_asks
    target = factory_home.home / "memory" / "rules.md"
    assert not target.exists()
    boundary(scope, start=False)
    card, = state(scope).open_asks
    assert [item.text for item in card.rules] == ["Use purple.", "Use green."]
    assert card.rules[0].quote_turn_id == original.event_id
    assert card.rules[0].quote_at == original.at
    assert card.session_id == "caller" and card.queue_blocked is False and not card.messages_unchecked
    mcp.end(scope, "caller", source="engine")
    assert [ask.ask_id for ask in state(scope).open_asks] == [ask_id]
    path = f"/api/v1/factory/asks/{ask_id}"
    bearer = {"Authorization": "Bearer " + TOKEN}
    window = {**bearer, "X-Cowork-Window-Proof": PROOF, FACTORY_SIGNED_IN_HEADER: "1"}
    choices = {"items": [{"index": 0, "decision": "save", "text": "Use violet."}, {"index": 1, "decision": "drop"}]}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://127.0.0.1:8769") as public:
        source = await public.get(path + "/rules/0/source", headers=window)
        assert source.status_code == 200 and source.json()["prompt"] == QUOTE
        assert (source.json()["quote_start"], source.json()["quote_end"]) == (0, len(QUOTE))
        assert source.json()["turn_id"] == original.event_id and source.headers["Cache-Control"] == "no-store"
        for route in ("/answer", "/undo"):
            denied = await public.post(path + route, json=choices if route == "/answer" else {}, headers=bearer)
            assert denied.status_code == 403 and denied.headers["X-Cowork-Reason"] == "window_proof_required"
        assert not target.exists()
        monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "another-user")
        assert (await public.post(path + "/answer", headers=window, json=choices)).status_code == 404
        assert (await public.get(path + "/rules/0/source", headers=window)).status_code == 404
        assert (await public.get("/api/v1/factory/state", headers=window)).json()["open_asks"] == []
        monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, scope.user_id)
        for bad in ({"answers": []}, {"items": [choices["items"][0]]}, {"items": [choices["items"][0]] * 2}):
            assert (await public.post(path + "/answer", headers=window, json=bad)).status_code == 422
        assert not target.exists()
        clicks = await asyncio.gather(*(public.post(path + "/answer", headers=window, json=choices) for _ in range(2)))
        assert sorted(click.status_code for click in clicks) == [200, 409]
        assert target.read_text() == "## Always\n- Use violet.\n"
        recent, = state(scope).recent_rule_saves
        assert recent.answered_at and recent.rules[0].decision == "edit" and recent.rules[0].quote == QUOTE
        other = mcp.agent_token(scope, "another")
        boundary(scope, start=True, session_id="another")
        assert await call(private, other, text="Use green.") == "dropped_before"
        duplicate = await call(private, other, text="Use violet.")
        assert duplicate["state"] == "duplicate" and duplicate["date"]
        assert (await public.post(path + "/undo", headers=window)).status_code == 200
        assert target.read_text() == ""
        assert (await public.post(path + "/undo", headers=window)).status_code == 409
        assert not state(scope).recent_rule_saves
    journal = events_after(db_uri=scope.db_uri, after=0)
    assert [r.data["decision"] for r in journal if r.kind == "memory.decision"] == ["edit", "drop", "undo"]
    assert len([r for r in journal if r.kind == "ask.opened"]) == 1


@pytest.mark.parametrize("steer", [False, True])
async def test_source_points_to_the_typed_occurrence_in_the_last_supported_span(caller, enabled, steer):
    from cowork.factory.input_contracts import EngineSubmission
    from cowork.factory.prompt_origins import save_engine_input
    from cowork.factory.rule_decisions import source

    scope, token, private = caller
    prompt = "🦉" + "x" * 126 + "🦉"
    spans = [{"start": i, "end": i + 1, "origin": "typed" if i % 2 else "pasted"} for i in range(len(prompt))]
    append_event(db_uri=scope.db_uri, event=events.TurnStarted(
        session_id="caller", user_id=scope.user_id, project_id=scope.project_id, work_item_id=scope.work_item_id,
        harness=scope.harness, source="engine", data=events.TurnStartedData(
            turn_index=1, engine_turn_id="turn-1", opened_by="user",
            prompt="Start" if steer else prompt, spans=[] if steer else spans,
        ),
    ))
    if steer:
        save_engine_input(db_uri=scope.db_uri, submission=EngineSubmission(launch_seq=scope.launch_seq, spans=spans),
                          session_id="caller", turn_id="turn-1", prompt=prompt, steer=True)
    proposal = await call(private, token, quote="🦉")
    assert proposal["state"] == "pending"
    boundary(scope, start=False)
    result = source(db_uri=scope.db_uri, owner=scope.user_id, ask_id=proposal["ask_id"], index=0)
    assert result.prompt == prompt and (result.quote_start, result.quote_end) == (127, 128)
    assert result.prompt[result.quote_start:result.quote_end] == "🦉"


async def test_refused_origins_and_capacity(socket_caller, enabled, monkeypatch):
    scope, token, private = socket_caller
    assert await call(private, token, scope="managed") == "read_only_scope"
    assert await call(private, token, quote="") == "missing_quote"
    for index, origin in enumerate(("pasted", "tray_fence", "start_line", "mail", "subagent", None), start=1):
        boundary(scope, start=True, index=index, origin=origin)
        assert await call(private, token) == "quote_not_typed"
        boundary(scope, start=False, index=index)
    boundary(scope, start=True, index=7, opener="start_line")
    assert await call(private, token) == "quote_not_typed"
    boundary(scope, start=False, index=7)
    assert not state(scope).open_asks
    monkeypatch.setattr(rule_proposals, "memory_mode", lambda: None)
    assert await call(private, token) == "memory_off"
    monkeypatch.setattr(rule_proposals, "memory_mode", lambda: "copilot")
    for index in range(8, 11):
        boundary(scope, start=True, index=index)
        assert (await call(private, token, text=f"Rule {index}"))["state"] == "pending"
        boundary(scope, start=False, index=index)
    boundary(scope, start=True, index=11)
    assert await call(private, token) == "too_many_proposals"
    assert len(state(scope).open_asks) == 3
    outcomes = [r.data["result"] for r in events_after(db_uri=scope.db_uri, after=0) if r.kind == "memory.proposed"]
    assert outcomes.count("quote_not_typed") == 7 and outcomes[-1] == "too_many_proposals"


def test_a_proposal_result_has_either_a_state_or_an_error():
    from pydantic import ValidationError

    pending = rule_proposals.ProposalResult(state="pending", ask_id="rule-1")
    assert pending.model_dump(exclude_none=True) == {"state": "pending", "ask_id": "rule-1"}
    assert rule_proposals.ProposalResult(state="saved").model_dump(exclude_none=True) == {"state": "saved"}
    for neither_both_or_unknown in ({}, {"state": "pending", "error": "memory_off"}, {"state": "kept"}):
        with pytest.raises(ValidationError):
            rule_proposals.ProposalResult(**neither_both_or_unknown)


async def test_late_turn_end_and_replay_settle_only_their_own_card(caller, enabled):
    scope, token, private = caller
    boundary(scope, start=True, index=1)
    first = await call(private, token)
    boundary(scope, start=True, index=2, text="choose green")
    boundary(scope, start=False, index=1)
    second = await call(private, token, quote="choose green", text="Choose green.")
    assert first["ask_id"] != second["ask_id"]
    boundary(scope, start=False, index=1)
    assert [card.ask_id for card in state(scope).open_asks] == [first["ask_id"]]
    boundary(scope, start=False, index=2)
    assert [card.ask_id for card in state(scope).open_asks] == [first["ask_id"], second["ask_id"]]
    assert await call(private, token, quote="choose green", text="Choose green.") == "quote_not_typed"


async def test_pending_turns_reserve_the_three_available_cards(caller, enabled):
    scope, token, private = caller
    for index in range(1, 4):
        boundary(scope, start=True, index=index)
        assert (await call(private, token))["state"] == "pending"
    boundary(scope, start=True, index=4)
    assert await call(private, token) == "too_many_proposals"
    for index in (4, 2, 1, 3):
        boundary(scope, start=False, index=index)
    assert len(state(scope).open_asks) == 3


async def test_end_agent_opens_the_pending_card_without_blocking_close(caller, enabled, handoff_held, monkeypatch):
    scope, _, private = caller
    scope = replace(scope, harness="claude_code", launch_mode="own_login")
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, scope.user_id)
    session_id = str(uuid4())
    token = mcp.agent_token(scope, session_id)
    boundary(scope, start=True, session_id=session_id)
    proposal = await call(private, token)
    assert proposal["state"] == "pending" and not state(scope).open_asks
    path = f"/api/v1/factory/sessions/{session_id}"
    headers = {"Authorization": "Bearer " + TOKEN}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://127.0.0.1:8769") as public:
        check = await public.get(path + "/close-check", headers=headers)
        assert check.status_code == 200 and check.json()["open_asks"] == []
        ended = await public.post(path + "/end", headers={**headers, app_secret.HEADER: SECRET}, json={"ask_ids": []})
        assert ended.status_code == 204
        card, = state(scope).open_asks
        assert card.ask_id == proposal["ask_id"] and card.work_item_id == scope.work_item_id and not card.queue_blocked
        boundary(scope, start=False, session_id=session_id)
        assert [ask.ask_id for ask in state(scope).open_asks] == [card.ask_id]
        saved = await public.post(f"/api/v1/factory/asks/{card.ask_id}/answer", json={"items": [{"index": 0, "decision": "save"}]},
                                  headers={**headers, app_secret.WINDOW_PROOF_HEADER: PROOF, FACTORY_SIGNED_IN_HEADER: "1"})
        assert saved.status_code == 200


async def test_hosted_process_exit_opens_only_the_current_launch_card(caller, enabled):
    scope, _, private = caller
    scope = replace(scope, harness="claude_code", launch_mode="own_login")
    session_id = str(uuid4())
    launches, proposals = [], []
    for text in ("Start with green.", "Start with purple."):
        token = mcp.agent_token(scope, session_id)
        launches.append(active_launch(db_uri=scope.db_uri, session_id=session_id).seq)
        boundary(scope, start=True, session_id=session_id)
        proposals.append((await call(private, token, text=text))["ask_id"])
    receipt = HostedTabExit(quitting=False, exit_code=0)
    with pytest.raises(LaunchSequenceError) as stale:
        record_exit(db_uri=scope.db_uri, session_id=session_id, exited=receipt, expected_seq=launches[0])
    assert stale.value.status_code == 412 and not state(scope).open_asks
    record_exit(db_uri=scope.db_uri, session_id=session_id, exited=receipt, expected_seq=launches[1])
    record_exit(db_uri=scope.db_uri, session_id=session_id, exited=receipt, expected_seq=launches[1])
    assert [ask.ask_id for ask in state(scope).open_asks] == [proposals[1]]


async def test_only_work_items_and_coordinators_receive_the_tool(caller, enabled):
    scope, _, private = caller
    for session_id, agent, expected in (("ordinary", "build", False), ("coordinator", "coordinator", True)):
        token = mcp.agent_token(scope, session_id, work_item_id=None, flow_agent=agent)
        hello = (await mcp.rpc(private, token, "initialize"))["result"]
        tools = (await mcp.rpc(private, token, "tools/list"))["result"]["tools"]
        assert ("instructions" in hello) == expected
        assert any(tool["name"] == "memory_propose" for tool in tools) == expected
        boundary(replace(scope, work_item_id=None), session_id=session_id, start=True)
        result = await call(private, token)
        assert (result["state"] if expected else result) == ("pending" if expected else "wrong_agent")


async def test_replacement_names_the_exact_existing_rule(caller, enabled, factory_home, handoff_held, monkeypatch):
    scope, token, private = caller
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, scope.user_id)
    target = factory_home.home / "memory" / "rules.md"
    target.parent.mkdir(exist_ok=True)
    target.write_text("## Always\n- Use green.\n")
    boundary(scope, start=True)
    assert await call(private, token, replaces="Use gray.") == "invalid_argument"
    pending = await call(private, token, replaces="Use green.")
    boundary(scope, start=False)
    card, = state(scope).open_asks
    assert card.rules[0].replaces == "Use green."
    assert target.read_text() == "## Always\n- Use green.\n"
    headers = {"Authorization": "Bearer " + TOKEN, "X-Cowork-Window-Proof": PROOF, FACTORY_SIGNED_IN_HEADER: "1"}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://127.0.0.1:8769") as public:
        response = await public.post(f"/api/v1/factory/asks/{pending['ask_id']}/answer", headers=headers,
                                     json={"items": [{"index": 0, "decision": "save"}]})
    assert response.status_code == 200 and target.read_text() == "## Always\n- Use purple.\n"


@pytest.mark.skipif(sys.platform == "win32", reason="The installed POSIX bridge runs over a Unix socket")
@pytest.mark.parametrize("harness", ["claude_code", "codex_engine"])
async def test_installed_socket_returns_the_card_without_waiting(caller, enabled, harness, factory_home):
    scope, _, _ = caller
    token = mcp.agent_token(scope, "real-bridge", harness=harness)
    boundary(scope, start=True, session_id="real-bridge", harness=harness)
    response = await mcp._call_installed_bridge(
        home=factory_home.home, scope=replace(scope, harness=harness), token=token, session_id="real-bridge",
        name="memory_propose", arguments=RULE,
    )
    result = json.loads(response["content"][0]["text"])
    assert result["state"] == "pending" and not state(scope).open_asks
    boundary(scope, start=False, session_id="real-bridge", harness=harness)
    card, = state(scope).open_asks
    assert card.ask_id == result["ask_id"] and card.messages_unchecked == (harness == "claude_code")


@pytest.fixture
async def signed_window(caller, handoff_held, monkeypatch):
    scope, _, _ = caller
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, scope.user_id)
    headers = {"Authorization": "Bearer " + TOKEN, app_secret.WINDOW_PROOF_HEADER: PROOF, FACTORY_SIGNED_IN_HEADER: "1"}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()),
                                 base_url="http://127.0.0.1:8769", headers=headers) as client:
        yield client


def _save_choices(count):
    return {"items": [{"index": i, "decision": "save"} for i in range(count)]}


async def test_failed_publication_is_retryable_and_recovered_as_one_card(
    caller, enabled, signed_window, factory_home, factory_work_item_project, monkeypatch,
):
    from cowork.factory.launch_memory import FactoryLaunchMemory
    from cowork.factory.memory_versions import recover_pending_rule_slots
    from cowork.harnesses.memory.store import MemoryStore

    scope, token, private = caller
    boundary(scope, start=True)
    pending = await call(private, token)
    assert await call(private, token, slot="profile", kind=None, text="Likes purple.") == pending
    boundary(scope, start=False)
    path = f"/api/v1/factory/asks/{pending['ask_id']}"
    folder = factory_home.home / "memory"
    writes = []
    publish = MemoryStore.publish_version_bytes

    def fail_after_first(store, *, slot, body, create_only=False):
        if writes:
            raise OSError("simulated unavailable slot")
        publish(store, slot=slot, body=body, create_only=create_only)
        writes.append(slot)

    def decisions():
        return [event.data["decision"] for event in events_after(db_uri=scope.db_uri, after=0) if event.kind == "memory.decision"]

    with monkeypatch.context() as unavailable:
        unavailable.setattr(MemoryStore, "publish_version_bytes", fail_after_first)
        failed = await signed_window.post(path + "/answer", json=_save_choices(2))
        assert failed.status_code == 503 and failed.json()["detail"] == "memory_publication_failed"
        card, = state(scope).open_asks
        assert card.rule_publication_pending and not state(scope).recent_rule_saves and not decisions()
        assert len(writes) == 1
    # A separate writer changes one slot after the authorized Save was staged.
    (folder / "rules.md").write_text("## Always\n- Keep the outside change.\n")
    # The retry commits the newer outside head and stages a replacement for the unpublished Save.
    with monkeypatch.context() as unavailable:
        unavailable.setattr(MemoryStore, "publish_version_bytes", fail_after_first)
        assert (await signed_window.post(path + "/answer", json={"retry": True})).status_code == 503
    outside, = (card for card in state(scope).open_asks if card.kind == "memory_change")
    assert outside.memory_change.initial_snapshot
    full = await signed_window.get(f"/api/v1/factory/asks/{outside.ask_id}/memory-change/diff",
                                   params={"external_version_id": outside.memory_change.external_version_id})
    assert full.status_code == 200 and full.json()["diff"] == outside.memory_change.diff
    assert "Use purple" not in full.json()["diff"]
    assert (await signed_window.post(path + "/answer", json={"retry": True})).status_code == 200
    assert (folder / "rules.md").read_text() == "## Always\n- Use purple.\n- Keep the outside change.\n"
    assert (folder / "profile.md").read_text() == "- Likes purple.\n"
    fresh = FactoryLaunchMemory().compose(project_path=None)
    assert "Use purple." in fresh and "Likes purple." in fresh
    assert decisions() == ["save", "save"]
    writes.clear()
    with monkeypatch.context() as unavailable:
        unavailable.setattr(MemoryStore, "publish_version_bytes", fail_after_first)
        failed = await signed_window.post(path + "/undo")
        assert failed.status_code == 503 and [r.ask_id for r in state(scope).recent_rule_saves] == [pending["ask_id"]]
        assert decisions() == ["save", "save"]
    recover_pending_rule_slots(db_uri=scope.db_uri)
    recover_pending_rule_slots(db_uri=scope.db_uri)
    assert decisions() == ["save", "save", "undo", "undo"]
    assert (folder / "rules.md").read_text() == "## Always\n- Keep the outside change.\n"
    assert (folder / "profile.md").read_text() == ""
    fresh = FactoryLaunchMemory().compose(project_path=None)
    assert "Use purple." not in fresh and "Likes purple." not in fresh and "Keep the outside change." in fresh
    assert not state(scope).recent_rule_saves


async def test_only_current_same_day_undo_receipt_is_returned(caller, enabled, signed_window, factory_home):
    scope, token, private = caller
    paths = []
    for index in (1, 2):
        boundary(scope, start=True, index=index)
        proposal = await call(private, token, text=f"Rule {index}.")
        boundary(scope, start=False, index=index)
        path = f"/api/v1/factory/asks/{proposal['ask_id']}"
        paths.append(path)
        assert (await signed_window.post(path + "/answer", json=_save_choices(1))).status_code == 200
        assert [card.ask_id for card in state(scope).recent_rule_saves] == [proposal["ask_id"]]
    assert (await signed_window.post(paths[0] + "/undo")).status_code == 409
    assert (await signed_window.post(paths[1] + "/undo")).status_code == 200
    assert [card.ask_id for card in state(scope).recent_rule_saves] == [paths[0].split("/")[-1]]
    assert (await signed_window.post(paths[0] + "/undo")).status_code == 200
    assert not state(scope).recent_rule_saves and (factory_home.home / "memory" / "rules.md").read_text() == ""


async def test_validates_rule_text_and_scope_on_proposal_and_edit(caller, enabled, signed_window):
    scope, token, private = caller
    boundary(scope, start=True)
    assert await call(private, token, slot="lessons", kind=None) == "read_only_scope"
    invalid = ["Use purple. <!-- note -->", "Use\u202epurple.", "Use\u200b purple.", "Use\x07purple."]
    for text in invalid:
        assert await call(private, token, text=text) == "invalid_argument: A memory item must be safe to display in full"
    proposal = await call(private, token)
    boundary(scope, start=False)
    path = f"/api/v1/factory/asks/{proposal['ask_id']}/answer"
    for text in invalid:
        response = await signed_window.post(path, json={"items": [{"index": 0, "decision": "save", "text": text}]})
        assert response.status_code == 422
    assert (await signed_window.post(path, json=_save_choices(1))).status_code == 200


async def test_proposing_a_changed_heading_is_not_a_duplicate(caller, enabled, signed_window, factory_home):
    scope, token, private = caller
    target = factory_home.home / "memory" / "rules.md"
    target.parent.mkdir(exist_ok=True)
    target.write_text("## Always\n- Use purple.\n- Use green.\n")
    for index, replacement in enumerate(({}, {"replaces": "Use green."}), 1):
        boundary(scope, start=True, index=index)
        pending = await call(private, token, kind="never", **replacement)
        assert pending["state"] == "pending"
        boundary(scope, start=False, index=index)
        card, = state(scope).open_asks
        assert card.rules[0].replaces == replacement.get("replaces", "Use purple.")
        response = await signed_window.post(f"/api/v1/factory/asks/{pending['ask_id']}/answer", json=_save_choices(1))
        assert response.status_code == 200
    assert target.read_text() == "## Always\n## Never\n- Use purple.\n"


async def test_card_budget_includes_opening_fields(caller, enabled, monkeypatch):
    from sqlmodel import select

    from cowork.coding import redaction
    from cowork.factory.models import FactoryRuleTurn
    from cowork.factory.write_path import read_transaction

    scope, token, private = caller
    boundary(scope, start=True)
    first = await call(private, token)
    with read_transaction(db_uri=scope.db_uri) as db:
        item, = db.exec(select(FactoryRuleTurn)).one().items
    items = [item, {**item, "text": "Use green."}]
    _, remaining = redaction.sanitize_with_remaining_budget(items)
    with monkeypatch.context() as limited:
        limited.setattr(redaction, "MAX_SANITIZED_CHARS", redaction.MAX_SANITIZED_CHARS - remaining + 16)
        assert redaction.sanitize(items) == items
        assert await call(private, token, text="Use green.") == "too_many_proposals"
    boundary(scope, start=False)
    card, = state(scope).open_asks
    assert card.ask_id == first["ask_id"] and card.answerable_in == ["inbox"]
    assert [rule.text for rule in card.rules] == ["Use purple."]


@pytest.mark.parametrize("tier", ["global", "project"])
@pytest.mark.parametrize("existing_card", [False, True])
async def test_changed_replacement_returns_partially_published_card_to_review(
    caller, enabled, signed_window, factory_home, factory_work_item_project, monkeypatch, tier, existing_card,
):
    from cowork.harnesses.memory.registry import MemorySlot
    from cowork.harnesses.memory.store import MemoryStore

    scope, token, private = caller
    # A global card takes the first active desktop project. Org mode's migrations seed a General project, which the
    # Factory-only SQLite database lacks, so alpha is left the only active project on either database.
    factory_home.execute(sql="UPDATE projects SET is_active = ? WHERE name != ?", parameters=(False, "alpha"))
    directory = factory_home.home / "memory"
    session_id, first_slot = "caller", "profile"
    if tier == "project":
        scope = replace(scope, project_id=factory_work_item_project)
        session_id, first_slot = "project-caller", "lessons"
        token = mcp.agent_token(scope, session_id)
        directory = factory_home.home / "projects" / "alpha" / ".anton" / "memory"
    directory.mkdir(parents=True, exist_ok=True)
    first = directory / f"{first_slot}.md"
    original = "- Keep the original.\n" if tier == "project" else ""
    if existing_card:
        from cowork.factory.memory_watch import check_memory_slot

        key = scope.project_id if tier == "project" else ""
        first.write_text("Before the first edit.\n")
        check_memory_slot(db_uri=scope.db_uri, project_key=key, slot=first_slot)
        original = "- Outside edit to review.\n"
        first.write_text(original)
        check_memory_slot(db_uri=scope.db_uri, project_key=key, slot=first_slot)
        first_card, = state(scope).open_asks
    elif original:
        first.write_text(original)
    rules = directory / "rules.md"
    rules.write_text("## Always\n- Use green.\n")
    boundary(scope, start=True, session_id=session_id)
    pending = await call(private, token, scope=tier, replaces="Use green.")
    assert await call(private, token, scope=tier, slot=first_slot, kind=None, text="Likes purple.") == pending
    boundary(scope, start=False, session_id=session_id)
    if tier == "project":
        mcp.agent_token(scope, "working-agent")
        boundary(scope, start=True, session_id="working-agent")
    path = f"/api/v1/factory/asks/{pending['ask_id']}/answer"
    publish = MemoryStore.publish_version_bytes

    def fail_rules(store, *, slot, body, create_only=False):
        if slot == MemorySlot.RULES:
            raise OSError("simulated unavailable slot")
        publish(store, slot=slot, body=body, create_only=create_only)

    with monkeypatch.context() as broken:
        broken.setattr(MemoryStore, "publish_version_bytes", fail_rules)
        assert (await signed_window.post(path, json=_save_choices(2))).status_code == 503
    assert first.read_text() == original + "- Likes purple.\n"
    changed_bytes = b"## Never\n- Retain this change.\n"
    rules.write_bytes(changed_bytes)
    conflict = await signed_window.post(path, json={"retry": True})
    assert conflict.status_code == 409 and conflict.json()["detail"] == "replaced_rule_changed"
    if existing_card:
        recovered, = (ask for ask in state(scope).open_asks if ask.ask_id == first_card.ask_id)
        assert recovered.memory_change.external_version_id != first_card.memory_change.external_version_id
        assert recovered.memory_change.suspected_writer == first_card.memory_change.suspected_writer
        kept = await signed_window.post(f"/api/v1/factory/asks/{recovered.ask_id}/answer", json={
            "decision": "keep", "external_version_id": recovered.memory_change.external_version_id,
        })
        assert kept.status_code == 200 and first.read_text() == original
    card, outside = sorted(state(scope).open_asks, key=lambda ask: ask.opened_seq)
    assert (card.kind, card.ask_id) == ("rule_proposal", pending["ask_id"])
    assert (outside.kind, outside.project_id) == ("memory_change", factory_work_item_project)
    change = outside.memory_change
    assert (change.scope, change.slot, change.external_version_id) == (tier, "rules", "3")
    assert factory_home.rows(sql="""
        SELECT b.body FROM factory_memory_slot_versions v JOIN page_blobs b ON b.sha256 = v.sha256
        WHERE v.project_key = ? AND v.slot = ? AND v.version = ? AND v.actor ->> 'kind' = 'external'
    """, parameters=(scope.project_id if tier == "project" else "", change.slot, int(change.external_version_id))) == [
        (changed_bytes,)
    ]
    assert not card.rule_publication_pending and card.rules[0].replaces is None
    assert not state(scope).recent_rule_saves
    if tier == "project":
        assert first.read_text() == original
        rows = factory_home.rows(sql="""
            SELECT slot, actor ->> 'id' FROM factory_memory_slot_versions
            WHERE project_key = ? AND ((slot = 'rules' AND version = 3) OR (slot = 'lessons' AND version = ?))
            ORDER BY slot
        """, parameters=(scope.project_id, int(recovered.memory_change.external_version_id) if existing_card else 3))
        assert rows == [("lessons", None), ("rules", "working-agent")]
    elif existing_card:
        assert first.read_text() == original
    else:
        assert not first.exists()
    assert rules.read_bytes() == changed_bytes
    revised = {"items": [{"index": 0, "decision": "drop"}, {"index": 1, "decision": "save"}]}
    assert (await signed_window.post(path, json=revised)).status_code == 200
    assert rules.read_bytes() == changed_bytes
    assert first.read_text() == original + "- Likes purple.\n"
    assert [ask.ask_id for ask in state(scope).open_asks] == [outside.ask_id]
    # Compensating the partial write on the other slot never opened an outside-edit card.
    expected_cards = {outside.ask_id}
    if existing_card:
        expected_cards.add(first_card.ask_id)
    assert {row[0] for row in factory_home.rows(sql="SELECT ask_id FROM asks WHERE kind = 'memory_change'")} == expected_cards


@pytest.mark.parametrize("restart", [False, True], ids=["signed-retry", "startup-recovery"])
async def test_first_save_preserves_an_intervening_create(caller, enabled, signed_window, factory_home, monkeypatch, restart):
    from cowork.common import paths
    from cowork.factory.memory_versions import recover_pending_rule_slots

    scope, token, private = caller
    boundary(scope, start=True)
    pending = await call(private, token)
    assert await call(private, token, slot="profile", kind=None, text="Likes purple.") == pending
    boundary(scope, start=False)
    path = f"/api/v1/factory/asks/{pending['ask_id']}"
    directory = factory_home.home / "memory"
    rules = directory / "rules.md"
    outside = b"## Always\n- Keep the outside rule.\n"
    publish = paths.dir_publish_exclusively

    def occupy_rules(*, root, stage, name):
        if name == "rules.md":
            with rules.open("xb") as editor:
                editor.write(outside)
        publish(root=root, stage=stage, name=name)

    with monkeypatch.context() as competing_create:
        competing_create.setattr(paths, "dir_publish_exclusively", occupy_rules)
        response = await signed_window.post(path + "/answer", json=_save_choices(2))
    assert response.status_code == 409 and response.json()["detail"] == "memory_slot_changed"
    assert rules.read_bytes() == outside and (directory / "profile.md").read_text() == "- Likes purple.\n"
    snapshot = state(scope)
    assert snapshot.open_asks[0].rule_publication_pending and not snapshot.recent_rule_saves
    assert not [e for e in events_after(db_uri=scope.db_uri, after=0) if e.kind == "memory.decision"]
    if restart:
        recover_pending_rule_slots(db_uri=scope.db_uri)
    else:
        assert (await signed_window.post(path + "/answer", json={"retry": True})).status_code == 200
    recover_pending_rule_slots(db_uri=scope.db_uri)
    assert rules.read_text() == "## Always\n- Use purple.\n- Keep the outside rule.\n"
    assert [e.data["decision"] for e in events_after(db_uri=scope.db_uri, after=0) if e.kind == "memory.decision"] == ["save", "save"]
    assert [card.ask_id for card in state(scope).recent_rule_saves] == [pending["ask_id"]]
    assert (await signed_window.post(path + "/undo")).status_code == 200
    assert rules.read_bytes() == outside

async def test_keep_blocks_a_previous_same_day_rule_undo(caller, enabled, signed_window, factory_home, factory_work_item_project):
    from cowork.factory.memory_watch import check_memory_slot

    scope, token, private = caller
    boundary(scope, start=True)
    proposal = await call(private, token)
    boundary(scope, start=False)
    path = f"/api/v1/factory/asks/{proposal['ask_id']}"
    assert (await signed_window.post(path + "/answer", json=_save_choices(1))).status_code == 200
    assert [ask.ask_id for ask in state(scope).recent_rule_saves] == [proposal["ask_id"]]
    slot = factory_home.home / "memory" / "rules.md"
    kept = slot.read_bytes() + b"- Reviewed independently.\n"
    slot.write_bytes(kept)
    check_memory_slot(db_uri=scope.db_uri, project_key="", slot="rules")
    card, = state(scope).open_asks
    assert (await signed_window.post(f"/api/v1/factory/asks/{card.ask_id}/answer", json={
        "decision": "keep", "external_version_id": card.memory_change.external_version_id,
    })).status_code == 200
    assert not state(scope).recent_rule_saves
    assert (await signed_window.post(path + "/undo")).status_code == 409
    assert slot.read_bytes() == kept


async def test_a_message_that_joins_the_turn_leaves_its_rule_card_and_supplies_no_quote(caller, enabled):
    scope, token, private = caller
    boundary(scope, start=True)
    pending = await call(private, token)
    boundary(scope, start=True, text="prefer green", origin=None, opener="peer_message")
    assert await call(private, token, text="Use green.", quote="prefer green") != pending
    boundary(scope, start=False)
    card, = state(scope).open_asks
    assert [rule.text for rule in card.rules] == ["Use purple."]
