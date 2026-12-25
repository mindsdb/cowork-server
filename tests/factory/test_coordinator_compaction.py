"""The lifecycle observes compaction from each harness, scoped to the current project coordinator."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from cowork.capability_tokens import CapabilityRecord, SessionScope
from cowork.factory import claude_hook_adapter, codex_hook_adapter
from cowork.factory.codex_hook_inputs import CODEX_HOOK_INPUT
from cowork.factory.coordinator_lifecycle import LifecycleAction, act
from cowork.factory.engine_events import EngineEventAdapter
from cowork.factory.hook_inputs import HOOK_INPUT
from cowork.factory.hooks import ReceivedHook
from cowork.factory.snapshot import read_factory_state
from anton.core.llm.provider import StreamContextCompacted
from tests.factory.test_anton_events import AntonTurnDriver, adapter, launch_anton, store  # noqa: F401
from tests.factory.test_codex_hook_adapter import capture
from tests.factory.test_engine_events import code, db, launch as launch_engine, sdk, task  # noqa: F401
from tests.factory.test_factory_mcp import end, launch


def replacements(db_uri, owner):
    return [ask for ask in read_factory_state(db_uri=db_uri, owner_user_id=owner).open_asks if ask.kind == "coordinator_replace"]


@pytest.mark.parametrize("harness", ["claude_code", "codex_tab"])
def test_hosted_compaction_reaches_only_its_current_coordinator(store, factory_work_item_project, harness):
    scope = SessionScope(db_uri=store.db_uri, user_id="owner", project_id=factory_work_item_project,
                         work_item_id=None, harness=harness, flow_agent="coordinator",
                         launch_mode="own_login" if harness == "claude_code" else None)
    old = "coordinator-before"
    new = "coordinator-now"
    seq = launch(scope, old, "coord-alpha").row.seq
    end(scope, old)
    current_seq = launch(scope, new, "coord-alpha").row.seq

    stamp = datetime.now(UTC) - timedelta(seconds=2)

    def compact(target, target_scope, launch_seq, invocation=stamp):
        caller = CapabilityRecord(purpose="hooks", session_id=target, scope=replace(target_scope, launch_seq=launch_seq))
        at = datetime.now(UTC)
        if harness == "codex_tab":
            payload = next(row for row in capture("subagent_and_compact") if row["hook_event_name"] == "PreCompact")
            return codex_hook_adapter.store_hook(hook=ReceivedHook(
                capability=caller, payload=CODEX_HOOK_INPUT.validate_python({**payload, "started_at": invocation.isoformat()}), received_at=at,
            ))
        return claude_hook_adapter.store_hook(ReceivedHook(capability=caller, payload=HOOK_INPUT.validate_python({
            "session_id": "claude-conversation", "hook_event_name": "PreCompact", "trigger": "manual", "started_at": invocation.isoformat(),
        }), received_at=at))

    peer_scope = replace(scope, flow_agent="build", work_item_id="work")
    peer_seq = launch(peer_scope, "peer", "build-12").row.seq
    compact("peer", peer_scope, peer_seq)
    compact(old, scope, seq)
    compact(new, replace(scope, user_id="another-owner"), current_seq)
    compact(new, replace(scope, project_id="previous-project"), current_seq)
    assert replacements(store.db_uri, "owner") == []
    assert replacements(store.db_uri, "another-owner") == []

    compact(new, scope, current_seq)
    compact(new, scope, current_seq)
    [card] = replacements(store.db_uri, "owner")
    assert (card.session_id, card.proposal.replaces) == (new, new)

    act(db_uri=store.db_uri, owner="owner", request=LifecycleAction(
        project_id=factory_work_item_project, session_id=new, ask_id=card.ask_id, action="cancel",
    ))
    compact(new, scope, current_seq)
    assert replacements(store.db_uri, "owner") == []
    compact(new, scope, current_seq, invocation=stamp + timedelta(seconds=1))
    [next_card] = replacements(store.db_uri, "owner")
    assert next_card.ask_id != card.ask_id


def test_engine_compaction_item_opens_one_replace_card(db, code, factory_work_item_project):
    agent = task(code=code, project=factory_work_item_project)
    launch_engine(db=db, task=agent, coordinator=True)
    engine = EngineEventAdapter(db_uri=db.db_uri, store=code)
    sdk(code=code, session=agent, method="turn/started", turnId="turn")
    sdk(code=code, session=agent, method="item/completed", turnId="turn", item={"id": "item", "type": "contextCompaction"})
    engine.drain(session_id=agent.id)
    [card] = replacements(db.db_uri, "user")
    assert card.proposal.replaces == agent.id


async def test_anton_context_compacted_opens_one_replace_card(store, adapter, factory_work_item_project):
    agent = launch_anton(store=store, project=factory_work_item_project, coordinator=True)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    turn.feed(frames=await turn.frames(StreamContextCompacted(message="Context compacted")))
    [card] = replacements(store.db_uri, "user")
    assert card.proposal.replaces == agent
    turn.end()
