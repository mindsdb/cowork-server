"""Read saved project rules through the MCP capability each Factory harness receives."""

from hashlib import sha256
from uuid import uuid4

import httpx
import pytest
from sqlmodel import select

from cowork.factory.contract import HOSTED_TAB_PATH
from cowork.factory.engine_mcp import engine_mcp_server
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import events_after
from cowork.factory.hooks import create_hook_app
from cowork.factory.memory_versions import publish_rule_slots
from cowork.factory.models import MemorySlotVersion
from cowork.factory.write_path import read_transaction
from tests.factory import test_codex_tab as codex
from tests.factory import test_factory_engine_mcp as engine
from tests.factory import test_factory_mcp as mcp
from tests.factory import test_launch_go as go
from tests.factory import test_memory_versions as versions
from tests.factory.test_codex_hook_adapter import batch
from tests.factory.test_hosted_tab_relaunch import seq_headers
from tests.factory.test_otlp_receiver import LOGS

store = go.store


def _slot_versions(db_uri):
    with read_transaction(db_uri=db_uri) as db:
        return sorted(db.exec(select(MemorySlotVersion.project_key, MemorySlotVersion.slot,
                                     MemorySlotVersion.version, MemorySlotVersion.sha256)).all())


@pytest.fixture
def saved_rules(store, add_factory_project):
    other = add_factory_project(name="billing")
    slots = []
    for project_id, name, rule in (
        (store.project_id, "alpha", "Open a draft pull request."),
        (other, "billing", "Deploy on weekdays."),
    ):
        path = store.home / "projects" / name / ".anton" / "memory" / "rules.md"
        path.parent.mkdir(parents=True)
        ask = versions._ask(project=project_id, ask_id=f"rule-{name}")
        versions._save(store.db_uri, ask, [versions._item(text=rule, quote=rule)])
        publish_rule_slots(db_uri=store.db_uri, ask_id=ask.ask_id)
        assert rule in path.read_text(encoding="utf-8")
        slots.append(path)
    before = _slot_versions(store.db_uri)
    heads = [version for project, slot, version, _digest in before if (project, slot) == (store.project_id, "rules")]
    files = [(path.read_bytes(), path.stat().st_mtime_ns) for path in slots]
    yield {"markdown": files[0][0].decode("utf-8"), "version": max(heads)}, other
    assert _slot_versions(store.db_uri) == before
    assert [(path.read_bytes(), path.stat().st_mtime_ns) for path in slots] == files


async def _check_reads(store, token, saved_rules):
    expected, other_project = saved_rules
    app = create_hook_app(db_uri=store.db_uri)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://cowork") as client:
        listing = (await mcp.rpc(client, token, "tools/list"))["result"]["tools"]
        tools = {tool["name"]: tool for tool in listing}
        assert "memory_read" in tools, "the running agent must be able to read its project's memory"
        assert tools["memory_read"]["annotations"]["readOnlyHint"] is True
        assert await mcp.library_call(client, token, "memory_read", slot="rules", scope="project") == expected
        for arguments in ({"slot": "profile", "scope": "project"},
                          {"slot": "rules", "scope": "project", "project": other_project}):
            reply = (await mcp.rpc(client, token, "tools/call", name="memory_read", arguments=arguments))["result"]
            assert reply["isError"] is True
            assert [part["text"] for part in reply["content"]] == ["invalid_argument"]


@pytest.mark.parametrize("harness", ["claude_code", "codex_tab"])
async def test_hosted_agent_reads_its_project_rule_with_its_registered_token(store, saved_rules, harness, monkeypatch):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, go.OWNER)
    session_id = str(uuid4())
    go.recorded_go(store, pick=go.PICK if harness == "claude_code" else codex.CODEX_PICK)
    async with go._client() as client:
        if harness == "claude_code":
            response = await go.check(client, session_id=session_id)
        else:
            response = await codex.codex_check(client, session_id=session_id)
        assert response.status_code == 200, response.text
        seq = response.json()["launch_seq"]
        tokens = {purpose: f"{purpose}-{session_id}" for purpose in ("hooks", "telemetry", "mcp")}
        hashes = {purpose: sha256(raw.encode()).hexdigest() for purpose, raw in tokens.items()}
        registered = await client.put(f"/api/v1/factory/sessions/{session_id}/tokens", headers=seq_headers(seq=seq),
                                      json=hashes)
        assert registered.status_code == 204, registered.text
        spawn = codex.codex_spawn()
        if harness == "claude_code":
            spawn["harness_session_id"] = str(uuid4())
        tab = await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=seq_headers(seq=seq), json=spawn)
        assert tab.status_code == 204, tab.text
        if harness == "codex_tab":
            # This agent accepted the task and reports its session start through telemetry alone.
            result = await client.post(LOGS, headers={"Authorization": f"Bearer {tokens['telemetry']}"},
                                       json=batch(codex.CODEX_CONVERSATION))
            assert (result.status_code, result.json()) == (200, {})
            row = codex.agent_row(store, session_id)
            assert (row.state, row.watch_level, row.watch_cause) == ("working", "telemetry", "no_hooks")
            sources = [(event.source, event.kind) for event in events_after(db_uri=store.db_uri, after=seq)
                       if event.session_id == session_id]
            assert ("otel", "session.started") in sources
            assert all(source != "hook" for source, _kind in sources)
    await _check_reads(store, tokens["mcp"], saved_rules)


async def test_engine_reads_its_project_rule_from_a_worktree_with_different_rules(store, saved_rules, tmp_path):
    worktree = tmp_path / "worktree"
    rules = worktree / ".anton" / "memory" / "rules.md"
    rules.parent.mkdir(parents=True)
    rules.write_text("## Never\n- Use the worktree to select project memory.\n", encoding="utf-8")
    task = engine._task(project_id=store.project_id).model_copy(update={"workspace_path": str(worktree)})
    engine._launch(db_uri=store.db_uri, session_id=task.id, project_id=store.project_id, user_id=go.OWNER,
                   work_item_id=store.work_item_id)
    with engine_mcp_server(db_uri=store.db_uri, session=task) as server:
        assert server is not None
        token = engine._read_bundle(store.home / "factory" / "sessions" / task.id / "tokens.json")["mcp"]
        await _check_reads(store, token, saved_rules)
