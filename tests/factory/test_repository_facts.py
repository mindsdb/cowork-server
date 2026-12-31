"""An agent proposes a fact about one of its work item's repositories, citing the foreground command that
established it, and the user's Save keeps it in that repository's tier with where it came from."""

import json
import logging
import shlex
from dataclasses import replace
from datetime import datetime

import httpx
import pytest
from sqlmodel import select

from cowork import capability_tokens
from cowork.capability_tokens import SessionScope
from cowork.coding.contracts import CodingSession, WorkspaceKind
from cowork.coding.engines.codex_events import map_codex_notification
from cowork.coding.project_models import RepositoryResource
from cowork.coding.redaction import REDACTED
from cowork.common.settings.app_settings import get_app_settings
from cowork.common.settings.user_settings import UserSettings
from cowork.factory import events, memory_reads, memory_versions, rule_proposals
from cowork.factory.claude_hook_mapping import tool_used_data
from cowork.factory.contract import FACTORY_SIGNED_IN_HEADER
from cowork.factory.engine_capture import compact_ranges
from cowork.factory.engine_event_map import project_engine_event
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.hooks import create_hook_app
from cowork.factory.launch_memory import FactoryLaunchMemory
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.memory_instructions import MEMORY_PROPOSAL_INSTRUCTION
from cowork.factory.memory_watch import check_memory_slot, memory_watch_targets
from cowork.factory.models import EngineAdapterCursor, FactoryEventRow, FactorySessionRow, MemorySource, MemorySlotVersion
from cowork.factory.records_delete import delete_agent_records
from cowork.factory import repository_facts as hints
from cowork.factory.repository_facts import fact_id
from cowork.factory.repository_memory import (
    matching_tier, repository_hint, repository_key, repository_store, tier_of, work_item_repository_tiers,
)
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_item_contracts import RepositorySelection, WorkItemCreate, WorkItemPatch
from cowork.factory.work_items import create_work_item, get_work_item, patch_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.managed import ManagedFolder
from cowork.server import create_app
from tests._launch_handoff import PROOF, TOKEN
from tests.factory import test_factory_mcp as mcp
from tests.factory.test_rule_cards import RULE, boundary
from tests.factory.test_shell_commands import NESTED_CREDENTIALS

SERVER = "github.com/mindsdb/cowork-server"
AUTH = "gitlab.example.com/platform/identity/auth"
#: The refusal for a repository the work item doesn't hold, naming the ones it does as an agent cites them.
WRONG_REPO = ("invalid_argument: name one of your work item's repositories as repo: mindsdb/cowork-server, "
              "gitlab.example.com/platform/identity/auth")
FACT = "Run uv sync --locked before pytest."
WINDOW = {"Authorization": "Bearer " + TOKEN, "X-Cowork-Window-Proof": PROOF, FACTORY_SIGNED_IN_HEADER: "1"}


def _resources(*, server_url: str = "https://GitHub.com/MindsDB/cowork-server.git") -> list[RepositoryResource]:
    return [
        RepositoryResource(id="server", name="server", source_url=server_url, default_branch="main"),
        # A GitLab project under two subgroups.
        RepositoryResource(id="auth", name="auth", source_url="git@gitlab.example.com:platform/identity/auth.git",
                           default_branch="main"),
        RepositoryResource(id="other", name="other", source_url="https://github.com/mindsdb/other.git",
                           default_branch="main"),
    ]


def _work_item(*, db_uri: str, project_id: str) -> str:
    return create_work_item(db_uri=db_uri, owner_user_id="owner", project_id=project_id, item=WorkItemCreate(
        title="Teach the facts", repositories=[RepositorySelection(resource_id=name) for name in ("server", "auth")],
    )).id


@pytest.fixture
def memory_on(monkeypatch, factory_home):
    monkeypatch.setenv("COWORK_MEMORY_DIR", str(factory_home.home / "memory"))
    get_app_settings.cache_clear()
    monkeypatch.setattr(rule_proposals, "get_user_settings", lambda scope: UserSettings(memory_mode="copilot"))
    return factory_home.home / "memory"


@pytest.fixture(params=["copilot", "autopilot"])
def either_mode(request, monkeypatch, memory_on):
    """Each enabled Memory mode, for checks that refuse a proposal before it could be saved. Under Autopilot a
    refusal is the only check before the save."""
    monkeypatch.setattr(rule_proposals, "get_user_settings", lambda scope: UserSettings(memory_mode=request.param))
    return request.param


@pytest.fixture
def work(factory_home, factory_work_item_project, add_work_item_project_resources, monkeypatch, memory_on):
    monkeypatch.setattr(capability_tokens, "_records", {})
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "owner")
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    get_app_settings.cache_clear()
    run_factory_migrations(db_uri=factory_home.db_uri)
    add_work_item_project_resources(*_resources())
    return _work_item(db_uri=factory_home.db_uri, project_id=factory_work_item_project)


def _agent(*, db_uri: str, project_id: str, work_item_id: str, harness: str, session_id: str = "caller"):
    scope = SessionScope(db_uri=db_uri, user_id="owner", project_id=project_id, work_item_id=work_item_id,
                         harness=harness, flow_agent="build", launch_mode=None)
    scope = replace(scope, launch_seq=mcp.launch(scope, session_id, f"build-{session_id}").row.seq)
    return scope, capability_tokens.mint(purpose="mcp", session_id=session_id, scope=scope)


@pytest.fixture(params=["claude_code"])
async def agent(request, work, factory_home, factory_work_item_project):
    scope, token = _agent(db_uri=factory_home.db_uri, project_id=factory_work_item_project, work_item_id=work,
                          harness=request.param)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_hook_app(db_uri=scope.db_uri)),
                                 base_url="http://cowork") as client:
        yield scope, token, client


def bash(scope, tool_use_id, *, command="uv sync --locked", session_id="caller", source="hook", tool_name="Bash",
         success=True, extra_input=None, output=None, **flags):
    return append_event(db_uri=scope.db_uri, event=events.ToolUsed(
        user_id=scope.user_id, project_id=scope.project_id, work_item_id=scope.work_item_id, session_id=session_id,
        harness=scope.harness, source=source, source_event_id=tool_use_id if source == "hook" else None,
        data=events.ToolUsedData(tool_name=tool_name, tool_use_id=tool_use_id, success=success,
                                 input={"command": command, **(extra_input or {})}, output=output, **flags),
    )).row


def hook_bash(scope, tool_use_id, *, command, response):
    """A Bash call whose PostToolUse response the hook maps (``tool_used_data``), such as one Claude Code reads as
    no error."""
    return append_event(db_uri=scope.db_uri, event=events.ToolUsed(
        user_id=scope.user_id, project_id=scope.project_id, work_item_id=scope.work_item_id, session_id="caller",
        harness=scope.harness, source="hook", source_event_id=tool_use_id,
        data=tool_used_data(tool_name="Bash", tool_use_id=tool_use_id, tool_input={"command": command},
                            response=response, success=True, from_agent=False).data,
    )).row


#: A PostToolUse response for exit 1 of test or [, which Claude Code reports as no error.
CONDITION_FALSE = {"stdout": "", "stderr": "", "interrupted": False, "returnCodeInterpretation": "Condition is false"}


def engine_command(scope, item_id, *, command="/bin/zsh -lc 'uv sync --locked'", exit_code=0, success=True,
                   cwd=None, turn_ended=False):
    """A Codex command item, kept the way capture keeps it and stored the way the engine projection stores it. With
    ``turn_ended``, the item names a turn that ended before Codex completed it."""
    with read_transaction(db_uri=scope.db_uri) as db:
        launch = db.get_one(FactoryEventRow, scope.launch_seq)
    task = CodingSession(id="caller", project_id=scope.project_id, title="Build", model="m", engine_id="codex",
                         engine_adapter_version="1", permission_mode="read_only", source_path="/test/source",
                         workspace_path="/test/tree", workspace_kind=WorkspaceKind.git_worktree, skill_roots=[])
    item = {"id": item_id, "type": "commandExecution", "command": command, "exitCode": exit_code,
            "status": "completed" if success else "failed", **({"cwd": cwd} if cwd is not None else {})}
    fields = {"item": item, **({"turnId": "t1"} if turn_ended else {})}
    raw = map_codex_notification("item/completed", fields).model_copy(
        update={"seq": len(events_after(db_uri=scope.db_uri, after=0)) + 1})
    (_, (kept,)), = compact_ranges([raw])
    ended = {"turn_index": 1, "turn_open": False, "turn_id": "t1"} if turn_ended else {}
    cursor = EngineAdapterCursor(session_id="caller", last_seq=kept.seq, last_at=kept.timestamp, **ended)
    event, = project_engine_event(task=task, launch=launch, cursor=cursor, raw=kept, gap=False)
    return append_event(db_uri=scope.db_uri, event=event).row


async def propose(client, token, **arguments):
    return await mcp.library_call(client, token, "memory_propose",
                                  **({"scope": "repository", "repo": "mindsdb/cowork-server", "text": FACT} | arguments))


def _outcomes(scope) -> list[str]:
    return [row.data["result"] for row in events_after(db_uri=scope.db_uri, after=0) if row.kind == "memory.proposed"]


def _card(scope):
    card, = read_factory_state(db_uri=scope.db_uri, owner_user_id=scope.user_id).open_asks
    return card


async def _answer(ask_id: str, decision: str) -> httpx.Response:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://127.0.0.1:8769") as api:
        return await api.post(f"/api/v1/factory/asks/{ask_id}/answer", headers=WINDOW,
                              json={"items": [{"index": 0, "decision": decision}]})


def _lessons(memory_root) -> str:
    return (memory_root / "repositories" / SERVER / "lessons.md").read_text()


async def _saved(scope, token, client, *, index: int = 1, **arguments) -> str:
    """Propose a fact in turn ``index``, citing that turn's call, and save its card. The card's id."""
    boundary(scope, start=True, index=index)
    bash(scope, f"toolu_{index}")
    pending = await propose(client, token, evidence=f"toolu_{index}", **arguments)
    boundary(scope, start=False, index=index)
    assert (await _answer(pending["ask_id"], "save")).status_code == 200
    return pending["ask_id"]


async def _window_post(path: str, **request) -> httpx.Response:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()),
                                 base_url="http://127.0.0.1:8769") as api:
        return await api.post("/api/v1/factory" + path, headers=WINDOW, **request)


async def _remove(text: str) -> httpx.Response:
    return await _window_post("/memory/repositories/remove", json={"key": SERVER, "fact_id": fact_id(text)})


async def _undo(ask_id: str) -> httpx.Response:
    return await _window_post(f"/asks/{ask_id}/undo")


def _sources(scope) -> set[str]:
    with read_transaction(db_uri=scope.db_uri) as db:
        return {row.text_hash for row in db.exec(select(MemorySource))}


def test_repositories_key_by_host_and_path_across_projects(work, factory_home, factory_work_item_project,
                                                          add_factory_project, memory_on):
    from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
    from cowork.services.project_repositories import ProjectRepositoryService
    from cowork.services.projects import ProjectService
    from sqlmodel import Session
    from uuid import UUID
    from cowork.db import session as db_session

    second = add_factory_project(name="beta")
    with Session(db_session.get_engine(factory_home.db_uri)) as session:
        scoped = ScopedSession(session, LOCAL_SCOPE)
        project = ProjectService(scoped).get_project(UUID(second))
        # The same repository over SSH, and the same GitLab project, from a second Cowork project.
        for resource in _resources(server_url="git@github.com:mindsdb/Cowork-Server.git"):
            ProjectRepositoryService(scoped).add_resource(project, resource)
    other_item = _work_item(db_uri=factory_home.db_uri, project_id=second)
    with read_transaction(db_uri=factory_home.db_uri) as db:
        first = work_item_repository_tiers(session=db, owner_user_id="owner", project_id=factory_work_item_project,
                                           work_item_id=work)
        again = work_item_repository_tiers(session=db, owner_user_id="owner", project_id=second,
                                           work_item_id=other_item)
        # A work item read under another project has no tiers.
        assert work_item_repository_tiers(session=db, owner_user_id="owner", project_id=second, work_item_id=work) == []
    assert [(tier.key, tier.name) for tier in first] == [("repo:" + SERVER, "cowork-server"), ("repo:" + AUTH, "auth")]
    assert first == again
    assert {repository_store(key=tier.key).root for tier in first} == {
        memory_on / "repositories" / SERVER, memory_on / "repositories" / AUTH,
    }


def test_each_work_item_repository_carries_its_facts_tier_key(work, factory_home, factory_work_item_project,
                                                              add_work_item_project_resources):
    # The Inbox finds an outside edit's work items by comparing memory_change.repo with each row's tier_key, so
    # each key is the tier's lowercased host and path, however the remote spells them.
    add_work_item_project_resources(
        RepositoryResource(id="mirror", name="mirror", source_url="https://gitlab.com/MindsDB/Cowork-Server.git",
                           default_branch="main"),
        RepositoryResource(id="www", name="www", source_url="https://www.github.com/Acme/App.GIT",
                           default_branch="main"),
        RepositoryResource(id="azure", name="azure", source_url="https://dev.azure.com/acme/My%20Project/_git/app",
                           default_branch="main"),
    )
    selected = ("server", "auth", "mirror", "www", "azure")
    patch_work_item(db_uri=factory_home.db_uri, owner_user_id="owner", work_item_id=work, patch=WorkItemPatch(
        repositories=[RepositorySelection(resource_id=name) for name in selected]))
    keys = [SERVER, AUTH, "gitlab.com/mindsdb/cowork-server", "github.com/acme/app", None]
    item = get_work_item(db_uri=factory_home.db_uri, owner_user_id="owner", work_item_id=work)
    assert [(row.resource_id, row.tier_key) for row in item.repositories] == list(zip(selected, keys, strict=True))
    snapshot_item, = read_factory_state(db_uri=factory_home.db_uri, owner_user_id="owner").work_items
    assert [row["tier_key"] for row in snapshot_item.model_dump(mode="json")["repositories"]] == keys
    # Memory reads and writes use the same keys, so a fact's card and the row agree.
    with read_transaction(db_uri=factory_home.db_uri) as db:
        tiers = work_item_repository_tiers(session=db, owner_user_id="owner", project_id=factory_work_item_project,
                                           work_item_id=work)
    assert [tier.path for tier in tiers] == keys[:-1]


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_an_accepted_fact_joins_its_turn_card_and_save_keeps_its_source(agent, memory_on, handoff_held):
    scope, token, client = agent
    boundary(scope, start=True)
    call = bash(scope, "toolu_1", output=json.dumps({"stdout": "ok", "stderr": "", "interrupted": False}))
    pending = await propose(client, token, evidence="toolu_1")
    assert pending == {"state": "pending", "ask_id": pending["ask_id"]}
    assert not (memory_on / "repositories").exists()
    boundary(scope, start=False)
    assert _card(scope).summary == "build-caller wants to remember 1 fact"
    item, = _card(scope).rules
    assert (item.scope, item.slot, item.repo, item.repo_name, item.command) == (
        "repository", "lessons", SERVER, "cowork-server", "uv sync --locked")
    assert (item.quote, item.quote_turn_id, item.evidence_seq) == (None, None, call.seq)

    saved = await _answer(pending["ask_id"], "save")
    assert saved.status_code == 200, saved.text
    assert _lessons(memory_on) == f"- {FACT}\n"
    with read_transaction(db_uri=scope.db_uri) as db:
        source = db.get_one(MemorySource, ("repo:" + SERVER, fact_id(FACT)))
        head = db.exec(select(MemorySlotVersion).where(MemorySlotVersion.project_key == "repo:" + SERVER)
                       .order_by(MemorySlotVersion.version.desc())).first()
    assert (source.saved_by, source.session_id, source.work_item_id, source.command, source.tool_use_id,
            source.source) == ("card", "caller", scope.work_item_id, "uv sync --locked", "toolu_1", "hook")
    # The copy keeps what proves the run, not the output Memories never shows.
    assert "output" in call.data
    assert source.evidence == {key: value for key, value in call.data.items() if key != "output"}
    assert head.ask_id == pending["ask_id"] and head.publish_from is None

    # The same fact, spaced differently, is a duplicate that moves the saved fact's date forward.
    boundary(scope, start=True, index=2)
    bash(scope, "toolu_2")
    duplicate = await propose(client, token, evidence="toolu_2", text=FACT.replace(" ", "  "))
    assert duplicate["state"] == "duplicate"
    with read_transaction(db_uri=scope.db_uri) as db:
        refreshed = db.get_one(MemorySource, ("repo:" + SERVER, fact_id(FACT)))
    assert refreshed.at == datetime.fromisoformat(duplicate["date"]) > source.at
    assert refreshed.tool_use_id == "toolu_1"


@pytest.mark.parametrize(("rules", "lessons", "facts", "summary"), [
    (1, 0, 0, "Build wants to remember 1 rule"),
    (2, 0, 0, "Build wants to remember 2 rules"),
    (0, 1, 0, "Build wants to remember 1 lesson"),
    (0, 0, 1, "Build wants to remember 1 fact"),
    (0, 0, 3, "Build wants to remember 3 facts"),
    (2, 0, 1, "Build wants to remember 2 rules and 1 fact"),
    (1, 0, 2, "Build wants to remember 1 rule and 2 facts"),
    (0, 2, 1, "Build wants to remember 2 lessons and 1 fact"),
    (2, 1, 1, "Build wants to remember 2 rules, 1 lesson, and 1 fact"),
])
def test_the_card_summary_counts_rules_lessons_and_facts_apart(rules, lessons, facts, summary):
    from cowork.factory.ask_records import RuleItem

    items = [RuleItem(slot="rules", scope="project", text=f"Rule {n}.", rule_kind="always") for n in range(rules)]
    items += [RuleItem(slot="lessons", scope="project", text=f"Lesson {n}.", quote="typed") for n in range(lessons)]
    items += [RuleItem(slot="lessons", scope="repository", text=f"Fact {n}.", repo=SERVER, repo_name="cowork-server",
                       command="make test", evidence_seq=1) for n in range(facts)]
    assert rule_proposals._card_summary(agent="Build", rules=items) == summary


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_drop_writes_nothing(agent, memory_on, handoff_held):
    scope, token, client = agent
    boundary(scope, start=True)
    bash(scope, "toolu_1")
    pending = await propose(client, token, evidence="toolu_1")
    boundary(scope, start=False)
    assert (await _answer(pending["ask_id"], "drop")).status_code == 200
    assert not (memory_on / "repositories").exists()
    with read_transaction(db_uri=scope.db_uri) as db:
        assert db.exec(select(MemorySource)).all() == []
        assert db.exec(select(MemorySlotVersion)).all() == []


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_a_fact_logs_a_command_origin_and_a_typed_rule_a_quoted_one(agent, memory_on, handoff_held):
    # A fact cites a command, so neither its proposal nor the user's decision on it reads as a quote.
    scope, token, client = agent
    boundary(scope, start=True)
    bash(scope, "toolu_1")
    card = await propose(client, token, evidence="toolu_1")
    assert (await propose(client, token, evidence="toolu_1", repo=AUTH))["state"] == "pending"
    assert await propose(client, token, evidence="uv sync") == f"evidence_not_found: {hints.COMMAND_TEXT_HINT}"
    assert (await mcp.library_call(client, token, "memory_propose", **RULE))["ask_id"] == card["ask_id"]
    boundary(scope, start=False)
    assert [(item.scope, item.text) for item in _card(scope).rules] == [
        ("repository", FACT), ("repository", FACT), ("global", RULE["text"])]
    answered = await _window_post(f"/asks/{card['ask_id']}/answer", json={"items": [
        {"index": 0, "decision": "save"}, {"index": 1, "decision": "drop"}, {"index": 2, "decision": "save"}]})
    assert answered.status_code == 200, answered.text
    rows = events_after(db_uri=scope.db_uri, after=0)
    assert [(row.data["result"], row.data["origin"]) for row in rows if row.kind == "memory.proposed"] == [
        ("pending", "command"), ("pending", "command"), ("evidence_not_found", "command"), ("pending", "quoted")]
    assert [(row.data["index"], row.data["decision"], row.data["origin"])
            for row in rows if row.kind == "memory.decision"] == [
        (0, "save", "command"), (1, "drop", "command"), (2, "save", "quoted")]


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_a_fact_that_replaces_another_stays_pending_and_names_it(agent, memory_on, handoff_held):
    scope, token, client = agent
    tier = memory_on / "repositories" / SERVER
    tier.mkdir(parents=True)
    (tier / "lessons.md").write_text("- Run make test.\n")
    boundary(scope, start=True)
    bash(scope, "toolu_1")
    # The replaced fact is named as the file holds it, whatever its spacing in the call.
    first = await propose(client, token, evidence="toolu_1", replaces="Run  make test.")
    assert first["state"] == "pending"
    assert await propose(client, token, evidence="toolu_1", replaces="Run make test.") == first
    assert await propose(client, token, evidence="toolu_1", replaces="Gone.", text="Other.") == "invalid_argument"
    boundary(scope, start=False)
    item, = _card(scope).rules
    assert item.replaces == "Run make test."
    assert (await _answer(_card(scope).ask_id, "save")).status_code == 200
    assert _lessons(memory_on) == f"- {FACT}\n"


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_an_undo_brings_a_replaced_fact_back_with_its_source(agent, memory_on, handoff_held):
    scope, token, client = agent
    await _saved(scope, token, client, text="Run make test.")
    # A replacing Save takes the old fact's line out and keeps its source, for an Undo to bring back.
    replacing = await _saved(scope, token, client, index=2, replaces="Run make test.")
    assert _lessons(memory_on) == f"- {FACT}\n" and _sources(scope) == {fact_id("Run make test."), fact_id(FACT)}
    # The Undo takes out the fact its card saved, and that fact's source with it.
    assert (await _undo(replacing)).status_code == 200
    assert _lessons(memory_on) == "- Run make test.\n" and _sources(scope) == {fact_id("Run make test.")}
    listed, = hints.list_repository_facts(db_uri=scope.db_uri, owner="owner").repositories
    assert [(fact.text, fact.source.saved_by) for fact in listed.facts] == [("Run make test.", "card")]


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_a_line_added_by_hand_never_takes_an_old_agents_source(agent, memory_on, handoff_held):
    scope, token, client = agent
    await _saved(scope, token, client, text="Run make test.")
    await _saved(scope, token, client, index=2, replaces="Run make test.")
    # Someone adds the replaced fact back by hand, and the watcher records the outside edit.
    (memory_on / "repositories" / SERVER / "lessons.md").write_text(f"- {FACT}\n- Run make test.\n")
    check_memory_slot(db_uri=scope.db_uri, project_key="repo:" + SERVER, slot="lessons")
    assert _sources(scope) == {fact_id(FACT)}
    listed, = hints.list_repository_facts(db_uri=scope.db_uri, owner="owner").repositories
    assert [(fact.text, fact.source.saved_by) for fact in listed.facts] == [(FACT, "card"), ("Run make test.", "outside")]


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_a_line_added_by_hand_reads_as_outside_before_the_watcher_records_it(agent, memory_on, handoff_held):
    scope, token, client = agent
    await _saved(scope, token, client, text="Run make test.")
    await _saved(scope, token, client, index=2, replaces="Run make test.")
    # Someone adds the replaced fact back by hand, and the watcher hasn't recorded the edit yet. The replaced fact
    # keeps its source for an Undo, but the line holds no version Cowork wrote, so it lists as added outside Cowork.
    (memory_on / "repositories" / SERVER / "lessons.md").write_text(f"- {FACT}\n- Run make test.\n")
    listed, = hints.list_repository_facts(db_uri=scope.db_uri, owner="owner").repositories
    assert [(fact.text, fact.source.saved_by) for fact in listed.facts] == [(FACT, "card"), ("Run make test.", "outside")]


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_a_save_returned_to_review_leaves_no_source_on_its_line_written_by_hand(agent, memory_on, monkeypatch,
                                                                                    handoff_held):
    """A Save that an outside edit returns to review never reached the file, so the fact it added keeps no source,
    even when the edit wrote the same words by hand."""
    scope, token, client = agent
    await _saved(scope, token, client, text="Run make test.")
    boundary(scope, start=True, index=2)
    bash(scope, "toolu_2")
    pending = await propose(client, token, evidence="toolu_2", replaces="Run make test.")
    boundary(scope, start=False, index=2)
    path = memory_on / "repositories" / SERVER / "lessons.md"
    publish = memory_versions.publish_rule_slots

    def edit_first(*, db_uri, ask_id):
        # Someone replaces the fact by hand with the card's words, and adds a line of their own, before the write.
        path.write_text(f"- {FACT}\n- Deploys need no review.\n")
        return publish(db_uri=db_uri, ask_id=ask_id)

    monkeypatch.setattr(memory_versions, "publish_rule_slots", edit_first)
    answered = await _answer(pending["ask_id"], "save")
    assert answered.status_code == 409, answered.text
    # The card waits for review again, beside the edit's Keep or Revert card.
    open_asks = read_factory_state(db_uri=scope.db_uri, owner_user_id=scope.user_id).open_asks
    assert sorted((ask.kind, ask.ask_id == pending["ask_id"]) for ask in open_asks) == [
        ("memory_change", False), ("rule_proposal", True)]
    assert path.read_text() == f"- {FACT}\n- Deploys need no review.\n"
    listed, = hints.list_repository_facts(db_uri=scope.db_uri, owner="owner").repositories
    assert [(fact.text, fact.source.saved_by) for fact in listed.facts] == [
        (FACT, "outside"), ("Deploys need no review.", "outside")]


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_a_new_fact_past_what_memory_read_returns_is_refused(agent, memory_on):
    scope, token, client = agent
    path = memory_on / "repositories" / SERVER / "lessons.md"
    path.parent.mkdir(parents=True)
    full = f"repository_facts_full: {rule_proposals.FACTS_FULL_HINT}"
    boundary(scope, start=True)
    bash(scope, "toolu_1")
    # The last line memory_read returns still takes a new fact, and the line after it doesn't, even while the fact on
    # the last line waits on the turn's card.
    path.write_text("".join(f"- Fact {index}.\n" for index in range(memory_reads.REPOSITORY_READ_LINES - 1)))
    assert (await propose(client, token, evidence="toolu_1"))["state"] == "pending"
    assert await propose(client, token, evidence="toolu_1", text="Run make lint.") == full
    # A fact that replaces another adds no line.
    assert (await propose(client, token, evidence="toolu_1", text="Run make lint.",
                          replaces="Fact 0."))["state"] == "pending"
    # The byte cap counts the same way: a new line that ends on the cap fits, and one byte more doesn't.
    auth = memory_on / "repositories" / AUTH / "lessons.md"
    auth.parent.mkdir(parents=True)
    line = f"- {'x' * 294}\n"
    filler = line * (memory_reads.REPOSITORY_READ_BYTES // len(line) - 1)
    auth.write_text(filler)
    room = memory_reads.REPOSITORY_READ_BYTES - len(filler.encode())
    assert (await propose(client, token, evidence="toolu_1", repo=AUTH,
                          text="a" * (room - 4) + "."))["state"] == "pending"
    assert await propose(client, token, evidence="toolu_1", repo=AUTH, text="a" * (room - 3) + ".") == full
    assert _outcomes(scope) == ["pending", "repository_facts_full", "pending", "pending", "repository_facts_full"]


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_refusals_are_logged_and_save_nothing(agent, memory_on, either_mode, monkeypatch):
    scope, token, client = agent
    boundary(scope, start=True)
    bash(scope, "toolu_1")
    assert await propose(client, token) == "missing_evidence"
    assert await propose(client, token, evidence=" ") == "missing_evidence"
    assert await propose(client, token, evidence="toolu_1", repo="mindsdb/other") == WRONG_REPO
    # With two repositories, a fact must say which one it's about.
    assert await mcp.library_call(client, token, "memory_propose", scope="repository", text=FACT,
                                  evidence="toolu_1") == WRONG_REPO
    # A quote, a slot other than lessons, or a repository on another scope is refused before it's read.
    # Each says why, in the model's own words.
    assert await propose(client, token, evidence="toolu_1", quote="typed") == (
        "invalid_argument: A repository fact is a lesson that cites evidence, not a quote")
    assert await propose(client, token, evidence="toolu_1", slot="rules", kind="always") == (
        "invalid_argument: A repository fact is a lesson that cites evidence, not a quote")
    assert await mcp.library_call(client, token, "memory_propose", scope="project", slot="rules", kind="always",
                                  text="Use purple.", quote="purple", repo="mindsdb/cowork-server") == (
        "invalid_argument: Only a repository fact names a repository and evidence")
    assert await mcp.library_call(client, token, "memory_propose", scope="project", slot="lessons", kind="always",
                                  text="Use purple.", quote="purple") == "invalid_argument: Only a rule takes a kind"
    # A type mismatch is the bare code: only the model's own checks write a hint.
    assert await propose(client, token, evidence=7) == "invalid_argument"
    monkeypatch.setattr(rule_proposals, "memory_mode", lambda: None)
    assert await propose(client, token, evidence="toolu_1") == "memory_off"
    assert _outcomes(scope) == ["missing_evidence", "missing_evidence", "invalid_argument", "invalid_argument",
                                "memory_off"]
    assert not (memory_on / "repositories").exists()
    boundary(scope, start=False)
    assert read_factory_state(db_uri=scope.db_uri, owner_user_id=scope.user_id).open_asks == []


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_a_repository_is_named_by_its_path_or_host_and_path(agent):
    scope, token, client = agent
    boundary(scope, start=True)
    bash(scope, "toolu_1")
    names = ("MindsDB/cowork-server", "github.com/mindsdb/cowork-server.git", "GitHub.com/MindsDB/Cowork-Server.GIT",
             "platform/identity/auth")
    # Each name proposes its own text, so a card that drops a repeated item still shows where each one went.
    for index, repo in enumerate(names):
        proposed = await propose(client, token, evidence="toolu_1", repo=repo, text=f"Fact {index}.")
        assert proposed["state"] == "pending", repo
    boundary(scope, start=False)
    assert [(item.text, item.repo) for item in _card(scope).rules] == [
        ("Fact 0.", SERVER), ("Fact 1.", SERVER), ("Fact 2.", SERVER), ("Fact 3.", AUTH),
    ]


def test_a_name_resolves_to_the_tier_memory_md_lists_under_it():
    gitlab, github = tier_of(key="repo:gitlab.com/acme/api"), tier_of(key="repo:github.com/acme/api")
    # memory.md lists a GitHub mirror as acme/api and its GitLab project as gitlab.com/acme/api, in either order.
    for tiers in ([gitlab, github], [github, gitlab]):
        assert matching_tier(tiers=tiers, repo="acme/api") == github
        assert matching_tier(tiers=tiers, repo="Acme/API.GIT") == github
        assert matching_tier(tiers=tiers, repo="gitlab.com/acme/api") == gitlab
    # A host-less name reaches another host's tier only when no other tier has that path.
    other = tier_of(key="repo:gitlab.example.com/acme/api")
    assert matching_tier(tiers=[gitlab], repo="acme/api") == gitlab
    assert matching_tier(tiers=[gitlab, other], repo="acme/api") is None
    assert repository_key(host="github.com", repo="Acme/App.GIT") == "repo:github.com/acme/app"
    for host in ("www.github.com", "WWW.GitHub.com"):
        assert repository_key(host=host, repo="acme/app") == "repo:github.com/acme/app"
    assert repository_key(host="www.gitlab.com", repo="acme/app") == "repo:gitlab.com/acme/app"
    assert repository_key(host="www.example.com", repo="acme/app") == "repo:www.example.com/acme/app"
    # A remote path that can't name a folder, such as an Azure DevOps project with a space, has no tier, and the
    # hint says so rather than that the remote is missing.
    assert repository_key(host="dev.azure.com", repo="acme/My%20Project/_git/app") is None
    assert repository_hint(tiers=[]) == (
        "your work item has no repository whose remote can name a facts folder, so it has no repository facts")


#: Each Claude Code call, cited by its tool use id, that can't stand as evidence, with the hint its refusal carries.
CLAUDE_REFUSALS = {
    "unknown_id": hints.COMMAND_TEXT_HINT,
    "another_session": hints.COMMAND_TEXT_HINT,
    "earlier_launch": hints.COMMAND_TEXT_HINT,
    "otel_only": hints.COMMAND_TEXT_HINT,
    "not_a_tool_call": hints.COMMAND_TEXT_HINT,
    "edit_tool": hints.COMMAND_TEXT_HINT,
    "file_read": hints.FILE_READ_HINT,
    "grep_tool": hints.FILE_READ_HINT,
    "cat_through_bash": hints.FILE_READ_HINT,
    "failed": hints.FINISHED_CALL_HINT,
    "condition_false": hints.FINISHED_CALL_HINT,
    "interrupted": hints.FINISHED_CALL_HINT,
    "after_turn_end": hints.LATE_CALL_HINT,
    "after_conversation_end": hints.LATE_CALL_HINT,
    "after_process_exit": hints.LATE_CALL_HINT,
    "a_later_run_failed": hints.LAST_RUN_FAILED_HINT,
    "a_later_run_failed_in_another_folder": hints.other_folder_failed_hint("/repo/packages/b"),
    # The newest run in another folder must meet the cited run's rule, not only pass.
    "background_in_another_folder": hints.other_folder_failed_hint("/repo/packages/b"),
    "interrupted_in_another_folder": hints.other_folder_failed_hint("/repo/packages/b"),
    "after_turn_end_in_another_folder": hints.other_folder_failed_hint("/repo/packages/b"),
    # A later run in the cited call's own folder that went to the background gets its own refusal.
    "a_later_run_went_to_the_background": hints.FOREGROUND_HINT,
    "run_in_background": hints.FOREGROUND_HINT,
    "background_task_output": hints.FOREGROUND_HINT,
    "background_mark": hints.FOREGROUND_HINT,
    "redacted": hints.REDACTED_HINT,
}


@pytest.mark.parametrize("case", CLAUDE_REFUSALS)
@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_claude_evidence_refusals(agent, case, memory_on, either_mode):
    scope, token, client = agent
    boundary(scope, start=True)
    evidence = "toolu_x"
    match case:
        case "another_session":
            bash(scope, "toolu_x", session_id="another")
        case "earlier_launch":
            bash(scope, "toolu_x")
            scope, token = _agent(db_uri=scope.db_uri, project_id=scope.project_id, work_item_id=scope.work_item_id,
                                  harness=scope.harness)
            boundary(scope, start=True, index=2)
        case "failed":
            bash(scope, "toolu_x", success=False)
        case "interrupted":
            # The hook marked it; the stored output was cut before it could say so.
            bash(scope, "toolu_x", interrupted=True, output='{"stdout": "' + "x" * 100)
        case "otel_only":
            # Even an OpenTelemetry record that carries the same id is no hook's report of the call.
            row = bash(scope, "toolu_x", source="otel")
            with write_transaction(db_uri=scope.db_uri) as db:
                db.get_one(FactoryEventRow, row.seq).source_event_id = "toolu_x"
        case "not_a_tool_call":
            row = bash(scope, "toolu_x")
            with write_transaction(db_uri=scope.db_uri) as db:
                db.get_one(FactoryEventRow, row.seq).kind = "ask.returned"
        case "edit_tool":
            bash(scope, "toolu_x", tool_name="Edit")
        case "file_read":
            bash(scope, "toolu_x", tool_name="Read")
        case "grep_tool":
            bash(scope, "toolu_x", tool_name="Grep")
        case "cat_through_bash":
            bash(scope, "toolu_x", command="cat README.md")
        case "condition_false":
            # Claude Code reports exit 1 of test as a success, and only its response says otherwise.
            hook_bash(scope, "toolu_x", command="test -f uv.lock", response=CONDITION_FALSE)
        case "after_turn_end" | "after_conversation_end" | "after_process_exit":
            bash(scope, "toolu_x", **{case: True})
        case "a_later_run_failed":
            # The cited call passed, and a later run of its command failed.
            bash(scope, "toolu_x")
            bash(scope, "toolu_y", success=False)
        case "a_later_run_failed_in_another_folder":
            bash(scope, "toolu_x", cwd="/repo/packages/a")
            bash(scope, "toolu_y", cwd="/repo/packages/b", success=False)
        case "background_in_another_folder" | "interrupted_in_another_folder" | "after_turn_end_in_another_folder":
            # A background call reports success as soon as it starts, and an interrupted one can too.
            bash(scope, "toolu_x", cwd="/repo/packages/a")
            bash(scope, "toolu_y", cwd="/repo/packages/b", **{case.removesuffix("_in_another_folder"): True})
        case "a_later_run_went_to_the_background":
            bash(scope, "toolu_x")
            bash(scope, "toolu_y", extra_input={"run_in_background": True})
        case "run_in_background":
            bash(scope, "toolu_x", extra_input={"run_in_background": True})
        case "background_task_output":
            bash(scope, "toolu_x", output=json.dumps({"stdout": "", "backgroundTaskId": "bash_1"}))
        case "background_mark":
            # The hook marked it; the stored output was cut before it could say so.
            bash(scope, "toolu_x", background=True, output='{"stdout": "' + "x" * 100)
        case "redacted":
            bash(scope, "toolu_x", command=REDACTED)
    assert await propose(client, token, evidence=evidence) == f"evidence_not_found: {CLAUDE_REFUSALS[case]}"
    assert _outcomes(scope) == ["evidence_not_found"]
    boundary(scope, start=False, index=2 if case == "earlier_launch" else 1)
    assert read_factory_state(db_uri=scope.db_uri, owner_user_id=scope.user_id).open_asks == []


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_claude_code_cites_the_command_its_newest_run_passed(agent, memory_on, handoff_held):
    # Claude Code's model never sees a tool use id, so it cites the command it ran.
    scope, token, client = agent
    boundary(scope, start=True)
    bash(scope, "toolu_1", success=False)
    newest = bash(scope, "toolu_2", command="cd web && uv sync --locked")
    bash(scope, "toolu_3")
    pending = await propose(client, token, evidence="  cd web && uv sync --locked\n")
    assert pending["state"] == "pending"
    boundary(scope, start=False)
    item, = _card(scope).rules
    assert (item.command, item.evidence_seq) == ("cd web && uv sync --locked", newest.seq)
    assert (await _answer(pending["ask_id"], "save")).status_code == 200
    with read_transaction(db_uri=scope.db_uri) as db:
        source = db.get_one(MemorySource, ("repo:" + SERVER, fact_id(FACT)))
    assert (source.tool_use_id, source.source, source.command) == ("toolu_2", "hook", "cd web && uv sync --locked")


@pytest.mark.parametrize("earlier", [{"success": False}, {"background": True}, {"interrupted": True},
                                     {"extra_input": {"run_in_background": True}}],
                         ids=["failed", "background", "interrupted", "run_in_background"])
@pytest.mark.parametrize("folders", [False, True], ids=["one_folder", "two_folders"])
@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_claude_code_cites_a_command_that_passed_after_a_run_that_didnt(agent, folders, earlier, memory_on):
    # The newest run in each folder passed, and the newest of them is the evidence.
    scope, token, client = agent
    boundary(scope, start=True)
    first, second = ("/repo/packages/a", "/repo/packages/b") if folders else (None, None)
    bash(scope, "toolu_1", cwd=first, **earlier)
    bash(scope, "toolu_2", cwd=first)
    passing = bash(scope, "toolu_3", cwd=second)
    assert (await propose(client, token, evidence="uv sync --locked"))["state"] == "pending"
    boundary(scope, start=False)
    item, = _card(scope).rules
    assert item.evidence_seq == passing.seq


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_a_cited_call_stands_when_the_newest_run_of_its_command_passed(agent, memory_on):
    scope, token, client = agent
    boundary(scope, start=True)
    bash(scope, "toolu_1", success=False)
    cited = bash(scope, "toolu_2")
    bash(scope, "toolu_3")
    assert (await propose(client, token, evidence="toolu_2"))["state"] == "pending"
    boundary(scope, start=False)
    item, = _card(scope).rules
    assert item.evidence_seq == cited.seq


@pytest.mark.parametrize("cite", ["command", "tool_use_id"])
@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_a_call_whose_long_output_was_cut_still_stands(agent, cite, memory_on):
    scope, token, client = agent
    boundary(scope, start=True)
    call = bash(scope, "toolu_1", output='{"stdout": "' + "x" * 9000 + '"}')
    # The append keeps the output's first 8 KiB, which no longer parse as JSON.
    assert len(call.data["output"].encode()) <= 8192
    with pytest.raises(ValueError):
        json.loads(call.data["output"])
    evidence = "toolu_1" if cite == "tool_use_id" else "uv sync --locked"
    assert (await propose(client, token, evidence=evidence))["state"] == "pending"


#: Commands that only print a file's text. A file can hold text nobody typed, so neither harness may cite one.
FILE_READS = {
    "cat": "cat README.md", "sed": "sed -n 1,40p Makefile", "cat_after_cd": "cd web && cat package.json",
    "cat_after_ls": "ls -la && cat package.json", "cat_after_assignment": "X=a:b cat README.md",
    "git_show": "git show HEAD:README.md", "git_grep": "git grep -n DATABASE_URL -- '*.py'",
    "cat_behind_uv_run": "uv run cat README.md",
    "node_require": "node -p \"require('./package.json').engines\"",
}

def test_the_evidence_text_says_a_file_read_doesnt_count_and_when_to_read_facts():
    # An agent learns the rule from the tool's own text before a refusal teaches it. Every harness reads the facts
    # before the checks, a Codex tab included, unless a skill such as Review's, or the start line of a Review in a
    # Codex tab, which gets no skill, says when.
    rule = "A command that only prints a file's text doesn't count, and neither does a Read or Grep call."
    assert rule in rule_proposals.RuleProposalInput.model_fields["evidence"].description
    assert rule in MEMORY_PROPOSAL_INSTRUCTION
    assert ("Before you run a repository's checks, read its facts with memory_read (scope \"repository\"), unless "
            "your skill or start line says when to read them.") in MEMORY_PROPOSAL_INSTRUCTION


#: Each Claude Code command, cited by its text, that can't stand as evidence, with the hint its refusal carries.
CLAUDE_COMMAND_REFUSALS = {
    "never_ran": hints.COMMAND_TEXT_HINT,
    "without_its_cd_prefix": hints.COMMAND_TEXT_HINT,
    "another_session": hints.COMMAND_TEXT_HINT,
    "earlier_launch": hints.COMMAND_TEXT_HINT,
    "otel_only": hints.COMMAND_TEXT_HINT,
    "passed_then_failed": hints.LAST_RUN_FAILED_HINT,
    "failed_in_another_folder": hints.other_folder_failed_hint("/repo/packages/a"),
    "failed_with_no_folder": hints.other_folder_failed_hint(None),
    "background_in_another_folder": hints.other_folder_failed_hint("/repo/packages/b"),
    "interrupted_in_another_folder": hints.other_folder_failed_hint("/repo/packages/b"),
    "test_condition_false": hints.LAST_RUN_FAILED_HINT,
    "bracket_condition_false": hints.LAST_RUN_FAILED_HINT,
    "interrupted": hints.FINISHED_CALL_HINT,
    "after_turn_end": hints.LATE_CALL_HINT,
    "after_conversation_end": hints.LATE_CALL_HINT,
    "run_in_background": hints.FOREGROUND_HINT,
    "redacted_evidence": hints.REDACTED_HINT,
    "redacted_marker": hints.REDACTED_HINT,
    **{f"redacted_{name}": hints.REDACTED_HINT for name in NESTED_CREDENTIALS},
    **dict.fromkeys(FILE_READS, hints.FILE_READ_HINT),
}


@pytest.mark.parametrize("case", CLAUDE_COMMAND_REFUSALS)
@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_claude_command_refusals(agent, case, memory_on, either_mode):
    scope, token, client = agent
    boundary(scope, start=True)
    evidence = "uv sync --locked"
    match case:
        case "never_ran":
            bash(scope, "toolu_x", command="uv sync")
        case "without_its_cd_prefix":
            bash(scope, "toolu_x", command="cd web && uv sync --locked")
        case "another_session":
            bash(scope, "toolu_x", session_id="another")
        case "earlier_launch":
            bash(scope, "toolu_x")
            scope, token = _agent(db_uri=scope.db_uri, project_id=scope.project_id, work_item_id=scope.work_item_id,
                                  harness=scope.harness)
            boundary(scope, start=True, index=2)
        case "otel_only":
            bash(scope, "toolu_x", source="otel")
        case "passed_then_failed":
            bash(scope, "toolu_x")
            bash(scope, "toolu_y", success=False)
        case "failed_in_another_folder":
            # The newest run in packages/a failed, though a later run in packages/b passed.
            bash(scope, "toolu_x", cwd="/repo/packages/a", success=False)
            bash(scope, "toolu_y", cwd="/repo/packages/b")
        case "failed_with_no_folder":
            # Runs with no recorded folder count as one folder.
            bash(scope, "toolu_x", success=False)
            bash(scope, "toolu_y", cwd="/repo")
        case "background_in_another_folder" | "interrupted_in_another_folder":
            # In a monorepo, the run in packages/b passed once, and its newest run there never finished in the
            # foreground. The newest run of all, in packages/a, passed.
            bash(scope, "toolu_x", cwd="/repo/packages/b")
            bash(scope, "toolu_y", cwd="/repo/packages/b", **{case.removesuffix("_in_another_folder"): True})
            bash(scope, "toolu_z", cwd="/repo/packages/a")
        case "test_condition_false" | "bracket_condition_false":
            evidence = "test -f uv.lock" if case == "test_condition_false" else "[ -d web/node_modules ]"
            hook_bash(scope, "toolu_x", command=evidence, response=CONDITION_FALSE)
        case "interrupted":
            bash(scope, "toolu_x", interrupted=True)
        case "after_turn_end" | "after_conversation_end":
            bash(scope, "toolu_x", **{case: True})
        case "run_in_background":
            bash(scope, "toolu_x")
            bash(scope, "toolu_y", extra_input={"run_in_background": True})
        case "redacted_evidence":
            # The hook stored the call redacted; citing it in full is refused before any lookup.
            evidence = "curl -u admin:hunter2 https://example.test"
            bash(scope, "toolu_x", command=REDACTED)
        case "redacted_marker":
            evidence = REDACTED
            bash(scope, "toolu_x", command=REDACTED)
        case nested if nested.removeprefix("redacted_") in NESTED_CREDENTIALS:
            # A nested script that quotes or escapes curl's or mysql's name hides its credential from a plain read.
            evidence = NESTED_CREDENTIALS[nested.removeprefix("redacted_")]
            bash(scope, "toolu_x", command=REDACTED)
        case read if read in FILE_READS:
            # A file can hold text nobody typed, such as a planted install line.
            evidence = FILE_READS[read]
            bash(scope, "toolu_x", command=evidence)
    assert await propose(client, token, evidence=evidence) == f"evidence_not_found: {CLAUDE_COMMAND_REFUSALS[case]}"
    assert _outcomes(scope) == ["evidence_not_found"]


#: Text shlex can't split: an apostrophe that opens a quote nothing closes. It holds no credential.
UNSPLITTABLE = "echo it's done && uv sync --locked"
#: The hint for a chain a run on its own fixes, and for a form a rerun doesn't.
CHAIN, FORM = hints.ON_ITS_OWN_HINT, hints.PLAIN_COMMAND_HINT


@pytest.mark.parametrize(("command", "hint"), [
    ("uv sync --locked", None),
    ("cd web && uv sync --locked", None),
    ("uv sync --locked 2>&1", None),
    ("uv run pytest -k 'a or b' -q -p 'x|y'", None),
    ("uv sync --locked || true", CHAIN),
    ("uv sync --locked; true", CHAIN),
    ("uv sync --locked | tee sync.log", CHAIN),
    ("uv sync --locked &", CHAIN),
    ("uv sync --locked\ntrue", CHAIN),
    ("uv run python - <<'EOF'\n# Check the parser's output\nimport app\nEOF", CHAIN),
    (UNSPLITTABLE, FORM),
    # A shell's -c script is checked as the command is, wherever the shell sits.
    ("timeout 600 bash -c \"npm test 2>&1 | tail -50\"", CHAIN),
    ("bash -c 'make test || true'", CHAIN),
    ("bash -l -c 'make test | tail'", CHAIN),
    ("sh -c 'make test; true'", CHAIN),
    ("timeout 600 bash -c $'npm test | tail'", CHAIN),
    ("bash -c $'make test\\ntrue'", FORM),
    ("bash -euo pipefail -c 'make test || true'", CHAIN),
    ("bash +o pipefail -c 'make test || true'", CHAIN),
    ("bash +e -c 'make test || true'", CHAIN),
    # A script from an expansion, or from a shell named by one, can't be read.
    ("CMD='make test || true' && bash -c \"$CMD\"", FORM),
    ("$0 -c 'make test || true'", FORM),
    ("bash /dev/stdin <<< 'make test || true'", CHAIN),
    # zsh's compound forms hide a failure without an operator.
    ("if ( make test ) { true } else { true }", FORM),
    ("{ make test } always { exit 0 }", FORM),
    ("true =(make test)", FORM),
    ("timeout 600 bash -c 'make test'", None),
    ("bash \"$PWD/scripts/test.sh\"", None),
    ("bash -c 'cd web && make test'", None),
    # eval, trap, a leading !, a command substitution and find's -exec ended by ; hide a failure however often the
    # command runs.
    ("eval 'make test || true'", FORM),
    ("make -j$(nproc) test", FORM),
    ("find . -name '*.sh' -exec shellcheck {} \\;", FORM),
    ("trap 'exit 0' EXIT && make test", FORM),
    ("cd web && ! npm test", FORM),
    ("echo \"$(make test)\"", FORM),
    # A line continuation is one command, but a comment that ends in a backslash ends at its newline.
    ("uv run pytest \\\n  tests/factory -q", None),
    ("cd web &&\n  npm test", None),
    ("make test # note \\\ntrue", CHAIN),
    # Quoted or escaped operator characters, a comment and a subshell after time keep the exit code.
    ("find . \\( -name '*.sh' -o -name '*.bash' \\) -exec shellcheck {} +", None),
    ("npm test -- --run # vitest (no watch)", None),
    ("time (cd web && npm test)", None),
    # A check that also prints a file, and a listing, still count.
    ("make test && cat out.log", None),
    ("ls web", None),
    # A file read through a pipe asks for a check at once, since a run on its own would read a file too.
    ("nl -ba README.md | sed -n 1,80p", hints.FILE_READ_HINT),
])
@pytest.mark.parametrize("cite", ["command", "tool_use_id"])
@pytest.mark.parametrize("agent", ["claude_code", "codex_engine"], indirect=True)
async def test_evidence_must_keep_its_own_exit_code(agent, cite, command, hint, memory_on, either_mode):
    scope, token, client = agent
    if scope.harness == "codex_engine" and cite == "tool_use_id":
        pytest.skip("Codex cites only the command")
    boundary(scope, start=True)
    if scope.harness == "claude_code":
        bash(scope, "toolu_x", command=command)
        evidence = "toolu_x" if cite == "tool_use_id" else command
    else:
        # Codex runs the command in its login shell, and the engine stores the command without that wrapper.
        engine_command(scope, "x", command=f"/bin/zsh -lc {shlex.quote(command)}")
        evidence = command
    result = await propose(client, token, evidence=evidence)
    if hint is None:
        assert result["state"] == ("saved" if either_mode == "autopilot" else "pending")
    else:
        # A command that only failed to split carries no credential, so its hint names none.
        assert result == f"evidence_not_found: {hint}"


#: Each engine citation that can't stand as evidence, with the hint its refusal carries.
ENGINE_REFUSALS = {
    "mismatch": hints.COMMAND_TEXT_HINT,
    "item_id": hints.ITEM_ID_HINT,
    "file_change": hints.COMMAND_TEXT_HINT,
    "exit_code_none": hints.LAST_RUN_FAILED_HINT,
    "nonzero_exit": hints.LAST_RUN_FAILED_HINT,
    "failed": hints.LAST_RUN_FAILED_HINT,
    "passed_then_failed": hints.LAST_RUN_FAILED_HINT,
    "failed_in_another_folder": hints.other_folder_failed_hint("/repo/packages/a"),
    "failed_with_no_folder": hints.other_folder_failed_hint(None),
    "redacted_evidence": hints.REDACTED_HINT,
    "redacted_command": hints.REDACTED_HINT,
    "finished_after_its_turn_ended": hints.LATE_CALL_HINT,
    "late_in_another_folder": hints.other_folder_failed_hint("/repo/packages/a"),
    **dict.fromkeys(FILE_READS, hints.FILE_READ_HINT),
}


@pytest.mark.parametrize("agent", ["codex_engine"], indirect=True)
async def test_engine_evidence_is_the_newest_run_of_the_command(agent, memory_on, handoff_held):
    scope, token, client = agent
    boundary(scope, start=True)
    engine_command(scope, "first", exit_code=1)
    newest = engine_command(scope, "second", command="bash -lc 'uv sync --locked'")
    pending = await propose(client, token, evidence="/bin/zsh -lc 'uv sync --locked'")
    assert pending["state"] == "pending"
    boundary(scope, start=False)
    item, = _card(scope).rules
    assert (item.command, item.evidence_seq) == ("uv sync --locked", newest.seq)
    assert (await _answer(pending["ask_id"], "save")).status_code == 200
    with read_transaction(db_uri=scope.db_uri) as db:
        source = db.get_one(MemorySource, ("repo:" + SERVER, fact_id(FACT)))
    assert (source.tool_use_id, source.source, source.command) == ("second", "engine", "uv sync --locked")


@pytest.mark.parametrize("agent", ["codex_engine"], indirect=True)
async def test_engine_evidence_stands_when_each_folders_newest_run_passed(agent, memory_on):
    scope, token, client = agent
    boundary(scope, start=True)
    engine_command(scope, "a1", exit_code=1, cwd="/repo/packages/a")
    engine_command(scope, "a2", cwd="/repo/packages/a")
    newest = engine_command(scope, "b1", cwd="/repo/packages/b")
    assert (await propose(client, token, evidence="uv sync --locked"))["state"] == "pending"
    boundary(scope, start=False)
    item, = _card(scope).rules
    assert item.evidence_seq == newest.seq


@pytest.mark.parametrize("agent", ["codex_engine"], indirect=True)
async def test_a_codex_command_that_starts_with_its_own_shell_is_cited_as_written(agent, memory_on):
    # Codex wraps the model's own bash -lc in its login shell, and the engine stores the model's text.
    scope, token, client = agent
    boundary(scope, start=True)
    hidden = engine_command(scope, "x", command="/bin/zsh -lc \"bash -lc 'uv sync --locked || true'\"")
    assert hidden.data["input"] == {"command": "bash -lc 'uv sync --locked || true'"}
    assert await propose(client, token, evidence="bash -lc 'uv sync --locked || true'") == (
        f"evidence_not_found: {hints.ON_ITS_OWN_HINT}")
    run = engine_command(scope, "y", command="/bin/zsh -lc \"bash -lc 'uv sync --locked'\"")
    assert (await propose(client, token, evidence="bash -lc 'uv sync --locked'"))["state"] == "pending"
    boundary(scope, start=False)
    item, = _card(scope).rules
    assert (item.command, item.evidence_seq) == ("bash -lc 'uv sync --locked'", run.seq)


@pytest.mark.parametrize("agent", ["codex_engine"], indirect=True)
async def test_a_codex_citation_with_its_own_shell_counts_the_runs_without_it(agent, memory_on):
    # The model's bash -lc runs the same script as the bare command, so a later failed run of the bare command
    # refuses the wrapped citation, and the wrapped text's own run stays the evidence once the bare one passes.
    scope, token, client = agent
    boundary(scope, start=True)
    wrapped = engine_command(scope, "x", command="/bin/zsh -lc \"bash -lc 'uv sync --locked'\"")
    engine_command(scope, "y", command="/bin/zsh -lc 'uv sync --locked'", exit_code=1)
    assert await propose(client, token, evidence="bash -lc 'uv sync --locked'") == (
        f"evidence_not_found: {hints.LAST_RUN_FAILED_HINT}")
    engine_command(scope, "z", command="/bin/zsh -lc 'uv sync --locked'")
    assert (await propose(client, token, evidence="bash -lc 'uv sync --locked'"))["state"] == "pending"
    boundary(scope, start=False)
    item, = _card(scope).rules
    assert (item.command, item.evidence_seq) == ("bash -lc 'uv sync --locked'", wrapped.seq)


def _double_quoted(text: str) -> str:
    """``text`` in double quotes, as a model writes its own ``bash -lc "..."``, with each character the shell reads
    there escaped."""
    for character in '\\"$`':
        text = text.replace(character, "\\" + character)
    return f'"{text}"'


@pytest.mark.parametrize(("script", "quote"), [
    ("uv sync --locked", shlex.quote),
    ('uv run pytest -k "a or b"', shlex.quote),
    # A double-quoted wrapper escapes the script's own quotes, so its stored text doesn't hold the script.
    ('uv run pytest -k "a or b"', _double_quoted),
], ids=["plain", "quoted_script", "escaped_in_double_quotes"])
@pytest.mark.parametrize("agent", ["codex_engine"], indirect=True)
async def test_a_bare_codex_citation_counts_the_runs_of_the_models_own_shell(agent, script, quote, memory_on):
    # The reverse of the case above: a later failed run of the script under the model's own bash -lc refuses the
    # bare citation, and the bare run stays the evidence once a wrapped run passes.
    scope, token, client = agent
    boundary(scope, start=True)

    def run(item_id: str, text: str, exit_code: int = 0):
        # Codex wraps the model's text in its login shell, and the engine stores the model's text.
        row = engine_command(scope, item_id, command=f"/bin/zsh -lc {shlex.quote(text)}", exit_code=exit_code)
        assert row.data["input"] == {"command": text}
        return row

    bare = run("x", script)
    # A failed command that holds the citation's text, in either letter case, but runs another script doesn't count.
    run("w1", f"bash -lc {quote(f'cd web && {script}')}", exit_code=1)
    run("w2", f"bash -lc {quote(script.upper())}", exit_code=1)
    assert (await propose(client, token, evidence=script, text="Run the tests first."))["state"] == "pending"
    run("y", f"sh -c {quote(script)}", exit_code=1)
    assert await propose(client, token, evidence=script) == f"evidence_not_found: {hints.LAST_RUN_FAILED_HINT}"
    run("z", f"bash -lc {quote(script)}")
    assert (await propose(client, token, evidence=script))["state"] == "pending"
    boundary(scope, start=False)
    assert [(item.command, item.evidence_seq) for item in _card(scope).rules] == [(script, bare.seq)] * 2


@pytest.mark.parametrize("agent", ["codex_engine"], indirect=True)
async def test_a_codex_citation_whose_shell_escapes_its_script_finds_its_own_run(agent, memory_on):
    # The model's double-quoted bash -lc escapes the script's own quotes, so its stored text doesn't hold the
    # script as it reads without the wrapper. The citation as written still finds its run.
    scope, token, client = agent
    boundary(scope, start=True)
    command = 'bash -lc "uv run pytest -k \\"a or b\\""'
    run = engine_command(scope, "x", command=f"/bin/zsh -lc {shlex.quote(command)}")
    assert run.data["input"] == {"command": command}
    assert (await propose(client, token, evidence=command))["state"] == "pending"
    boundary(scope, start=False)
    item, = _card(scope).rules
    assert (item.command, item.evidence_seq) == (command, run.seq)


@pytest.mark.parametrize("case", ENGINE_REFUSALS)
@pytest.mark.parametrize("agent", ["codex_engine"], indirect=True)
async def test_engine_evidence_refusals(agent, case, memory_on, either_mode):
    scope, token, client = agent
    boundary(scope, start=True)
    evidence = "uv sync --locked"
    match case:
        case "mismatch":
            # The agent cites the command without the cd prefix it ran with.
            engine_command(scope, "x", command="/bin/zsh -lc 'cd web && uv sync --locked'")
        case "item_id":
            engine_command(scope, "item_42")
            evidence = "item_42"
        case "exit_code_none":
            # Codex reports no exit code for a command it could not finish; the stream counts it a success.
            engine_command(scope, "x", exit_code=None)
        case "nonzero_exit":
            engine_command(scope, "x", exit_code=2)
        case "failed":
            engine_command(scope, "x", success=False)
        case "passed_then_failed":
            engine_command(scope, "x")
            engine_command(scope, "y", exit_code=1)
        case "failed_in_another_folder":
            engine_command(scope, "x", exit_code=1, cwd="/repo/packages/a")
            engine_command(scope, "y", cwd="/repo/packages/b")
        case "failed_with_no_folder":
            engine_command(scope, "x", exit_code=1)
            engine_command(scope, "y", cwd="/repo")
        case "finished_after_its_turn_ended":
            # Codex completed the item, exit 0, after its turn ended, and the agent cites it in its next turn.
            engine_command(scope, "x", turn_ended=True)
        case "late_in_another_folder":
            engine_command(scope, "x", cwd="/repo/packages/a", turn_ended=True)
            engine_command(scope, "y", cwd="/repo/packages/b")
        case read if read in FILE_READS:
            evidence = FILE_READS[read]
            engine_command(scope, "x", command=f"/bin/zsh -lc {shlex.quote(evidence)}")
        case "file_change":
            append_event(db_uri=scope.db_uri, event=events.ToolUsed(
                user_id=scope.user_id, project_id=scope.project_id, work_item_id=scope.work_item_id,
                session_id="caller", harness=scope.harness, source="engine", source_event_id="task:x",
                data=events.ToolUsedData(tool_name="fileChange", tool_use_id="x", success=True,
                                         input={"command": evidence}, exit_code=0),
            ))
        case "redacted_evidence":
            evidence = "curl -u admin:hunter2 https://example.test"
            engine_command(scope, "x", command=evidence)
        case "redacted_command":
            evidence = "curl -u admin:hunter2 https://example.test"
            append_event(db_uri=scope.db_uri, event=events.ToolUsed(
                user_id=scope.user_id, project_id=scope.project_id, work_item_id=scope.work_item_id,
                session_id="caller", harness=scope.harness, source="engine", source_event_id="task:x",
                data=events.ToolUsedData(tool_name="command", tool_use_id="x", success=True,
                                         input={"command": evidence}, exit_code=0),
            ))
    assert await propose(client, token, evidence=evidence) == f"evidence_not_found: {ENGINE_REFUSALS[case]}"
    assert _outcomes(scope) == ["evidence_not_found"]


@pytest.mark.parametrize("agent", ["claude_code", "codex_tab", "codex_engine"], indirect=True)
async def test_memory_read_reads_each_tier_without_recording_a_version(agent, memory_on, monkeypatch, factory_home,
                                                                     factory_work_item_project, tmp_path):
    scope, token, client = agent
    tools = {tool["name"]: tool for tool in (await mcp.rpc(client, token, "tools/list"))["result"]["tools"]}
    assert tools["memory_read"]["annotations"] == {"readOnlyHint": True}

    async def read(**arguments):
        return await mcp.library_call(client, token, "memory_read", **arguments)

    memory_on.mkdir(exist_ok=True)
    (memory_on / "rules.md").write_text("## Always\n- Use purple.\n")
    project_tier = factory_home.home / "projects" / "alpha" / ".anton" / "memory"
    project_tier.mkdir(parents=True)
    (project_tier / "rules.md").write_text("## Always\n- Name the repository.\n")
    tier = memory_on / "repositories" / SERVER
    tier.mkdir(parents=True)
    (tier / "lessons.md").write_text("".join(f"- Fact {index}.\n" for index in range(250)))
    assert await read(scope="global", slot="rules") == {"markdown": "## Always\n- Use purple.\n", "version": None}
    assert await read(scope="project", slot="rules") == {"markdown": "## Always\n- Name the repository.\n",
                                                         "version": None}
    assert await read(scope="project", slot="lessons") == {"markdown": "", "version": None}
    # The organization's tier reads from the managed folder, which a computer may not have.
    assert await read(scope="managed", slot="rules") == "memory_slot_unavailable"
    managed = ManagedFolder.at(tmp_path / "managed")
    managed.memory_dir.mkdir(parents=True)
    (managed.memory_dir / "rules.md").write_text("## Always\n- Keep secrets out of commits.\n")
    monkeypatch.setattr(memory_versions, "managed_folder", lambda: managed)
    assert await read(scope="managed", slot="rules") == {"markdown": "## Always\n- Keep secrets out of commits.\n",
                                                         "version": None}
    capped = await read(scope="repository", repo="mindsdb/cowork-server")
    assert capped["truncated"] is True and capped["version"] is None
    assert capped["markdown"].splitlines() == [f"- Fact {index}." for index in range(200)]
    (tier / "lessons.md").write_text("".join(f"- {index:03} {'x' * 290}\n" for index in range(100)))
    by_size = await read(scope="repository", repo="github.com/mindsdb/cowork-server", slot="lessons")
    # 25 KB is 25,000 bytes: 84 of these 296-byte lines fit, where 25 KiB would keep 86.
    assert by_size["truncated"] is True and len(by_size["markdown"].encode()) <= 25_000
    assert len(by_size["markdown"].splitlines()) == 84
    # The cap counts bytes, not characters: each of these lines holds 97 characters in 277 bytes.
    wide = "".join(f"- {index:03} {'語' * 90}\n" for index in range(100))
    (tier / "lessons.md").write_text(wide, encoding="utf-8")
    by_bytes = await read(scope="repository", repo="mindsdb/cowork-server")
    assert by_bytes["truncated"] is True and len(by_bytes["markdown"].encode()) <= 25_000
    assert by_bytes["markdown"].splitlines() == wide.splitlines()[:90]
    (tier / "lessons.md").write_text(f"- {FACT}\n")
    assert await read(scope="repository", repo="mindsdb/cowork-server") == {"markdown": f"- {FACT}\n", "version": None}

    # A pair the scope doesn't take, or an argument it doesn't take, gets the bare code, as for every slot scope.
    for refused in (
        {"scope": "project", "slot": "profile"},
        {"scope": "repository", "repo": "mindsdb/cowork-server", "slot": "rules"},
        {"scope": "global"},
        {"scope": "global", "slot": "rules", "repo": "mindsdb/cowork-server"},
        {"scope": "repository", "repo": SERVER, "project": scope.project_id},
    ):
        assert await read(**refused) == "invalid_argument", refused
    # A repository the work item doesn't hold, or none of its two, names the ones it holds.
    for refused in ({"scope": "repository", "repo": "mindsdb/other"}, {"scope": "repository"}):
        assert await read(**refused) == WRONG_REPO, refused
    with read_transaction(db_uri=scope.db_uri) as db:
        assert db.exec(select(MemorySlotVersion)).all() == []

    # Memory mode Off still reads; only memory switched off refuses.
    monkeypatch.setattr(memory_reads, "get_user_settings", lambda scope: UserSettings(memory_mode="off"))
    assert (await read(scope="repository", repo="mindsdb/cowork-server"))["markdown"] == f"- {FACT}\n"
    monkeypatch.setattr(memory_reads, "get_user_settings",
                        lambda scope: UserSettings(memory_enabled=False, memory_mode="copilot"))
    assert await read(scope="repository", repo="mindsdb/cowork-server") == "memory_off"


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_a_repository_read_cuts_at_newlines_and_whole_characters(agent, memory_on):
    scope, token, client = agent
    lessons = memory_on / "repositories" / SERVER / "lessons.md"
    lessons.parent.mkdir(parents=True)

    async def read():
        return await mcp.library_call(client, token, "memory_read", scope="repository", repo="mindsdb/cowork-server")

    # A line separator inside a fact ends no line, so these 150 lines stay under the 200-line cap.
    separated = "".join(f"- Fact {index}\u2028continued.\n" for index in range(150))
    lessons.write_text(separated, encoding="utf-8")
    assert await read() == {"markdown": separated, "version": None}
    # A first line past the byte cap keeps the whole characters that fit, rather than nothing.
    lessons.write_text(f"- {'語' * 9000}\n- Next.\n", encoding="utf-8")
    cut = await read()
    assert cut == {"markdown": f"- {'語' * ((memory_reads.REPOSITORY_READ_BYTES - 2) // 3)}", "version": None,
                   "truncated": True}


@pytest.mark.sqlite_only
@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_an_outside_edit_to_a_repository_tier_opens_a_keep_or_revert_card(agent, memory_on, handoff_held):
    scope, token, client = agent
    boundary(scope, start=True)
    bash(scope, "toolu_1")
    pending = await propose(client, token, evidence="toolu_1")
    boundary(scope, start=False)
    assert (await _answer(pending["ask_id"], "save")).status_code == 200
    path = memory_on / "repositories" / SERVER / "lessons.md"
    assert memory_watch_targets(db_uri=scope.db_uri)[path] == ("repo:" + SERVER, "lessons")
    path.write_text(f"- {FACT}\n- Added by hand.\n")
    check_memory_slot(db_uri=scope.db_uri, project_key="repo:" + SERVER, slot="lessons")
    card, = read_factory_state(db_uri=scope.db_uri, owner_user_id=scope.user_id).open_asks
    assert card.kind == "memory_change" and card.summary == "Facts about cowork-server changed outside Cowork"
    assert (card.memory_change.scope, card.memory_change.repo) == ("repository", SERVER)
    assert "+- Added by hand." in card.memory_change.diff
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://127.0.0.1:8769") as api:
        reverted = await api.post(f"/api/v1/factory/asks/{card.ask_id}/answer", headers=WINDOW, json={
            "decision": "revert", "external_version_id": card.memory_change.external_version_id})
    assert reverted.status_code == 200, reverted.text
    assert path.read_text() == f"- {FACT}\n"


@pytest.mark.sqlite_only
@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_the_running_watcher_sees_a_tier_its_first_saved_fact_created(agent, memory_on, factory_home,
                                                                           handoff_held):
    from tests.factory.test_library_watcher import _running, _until

    scope, token, client = agent
    memory_on.mkdir()
    async with _running(home=factory_home):
        boundary(scope, start=True)
        bash(scope, "toolu_1")
        pending = await propose(client, token, evidence="toolu_1")
        boundary(scope, start=False)
        assert (await _answer(pending["ask_id"], "save")).status_code == 200
        path = memory_on / "repositories" / SERVER / "lessons.md"
        path.write_text(f"- {FACT}\n- Added by hand.\n")
        await _until(lambda: any(ask.kind == "memory_change" for ask in read_factory_state(
            db_uri=scope.db_uri, owner_user_id=scope.user_id).open_asks))


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_a_records_delete_before_the_save_keeps_the_source_memories_shows(agent, memory_on, handoff_held):
    """Every field of a fact's source that Memories shows comes from the card or the agent's row, which a records
    delete keeps, so a Save after the agent's events are gone still names the agent, work item and command."""
    scope, token, client = agent
    boundary(scope, start=True)
    bash(scope, "toolu_1")
    pending = await propose(client, token, evidence="toolu_1")
    boundary(scope, start=False)
    # Delete records acts on a stopped agent.
    with write_transaction(db_uri=scope.db_uri) as db:
        stored = db.get_one(FactorySessionRow, "caller")
        stored.projection = {**stored.projection, "state": "stopped", "line_code": "stopped"}
        db.add(stored)
    delete_agent_records(db_uri=scope.db_uri, user_id=scope.user_id, session_id="caller")
    assert (await _answer(pending["ask_id"], "save")).status_code == 200
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://127.0.0.1:8769") as api:
        listed = await api.get("/api/v1/factory/memory/repositories", headers=WINDOW)
    saved, = listed.json()["repositories"][0]["facts"]
    assert {key: value for key, value in saved["source"].items() if key != "at"} == {
        "agent": "build-caller", "work_item_id": scope.work_item_id, "work_item_title": "Teach the facts",
        "session_id": "caller", "command": "uv sync --locked", "saved_by": "card",
    }


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_memories_list_and_remove_repository_facts(agent, memory_on, handoff_held):
    scope, token, client = agent
    boundary(scope, start=True)
    bash(scope, "toolu_1")
    pending = await propose(client, token, evidence="toolu_1")
    boundary(scope, start=False)
    assert (await _answer(pending["ask_id"], "save")).status_code == 200
    path = memory_on / "repositories" / SERVER / "lessons.md"
    path.write_text(f"- {FACT}\n- Added by hand.\n")
    # The watcher records the outside edit as a version, as it does within seconds in the app.
    check_memory_slot(db_uri=scope.db_uri, project_key="repo:" + SERVER, slot="lessons")
    auth = memory_on / "repositories" / AUTH
    auth.mkdir(parents=True)
    (auth / "lessons.md").write_text("")
    # A folder with no facts file, and a link, list nothing.
    (memory_on / "repositories" / "github.com" / "mindsdb" / "empty").mkdir()
    (memory_on / "repositories" / "github.com" / "linked").symlink_to(memory_on / "repositories" / "github.com")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://127.0.0.1:8769") as api:
        assert (await api.get("/api/v1/factory/memory/repositories", headers={"Authorization": "Bearer " + TOKEN})
                ).status_code == 403
        listed = await api.get("/api/v1/factory/memory/repositories", headers=WINDOW)
        assert listed.status_code == 200 and listed.headers["Cache-Control"] == "no-store"
        body = listed.json()
        assert [(repo["key"], repo["name"], repo["version"]) for repo in body["repositories"]] == [
            (SERVER, "cowork-server", 3), (AUTH, "auth", None),
        ]
        saved, outside = body["repositories"][0]["facts"]
        assert saved["id"] == fact_id(FACT) and saved["text"] == FACT
        assert {key: value for key, value in saved["source"].items() if key != "at"} == {
            "agent": "build-caller", "work_item_id": scope.work_item_id, "work_item_title": "Teach the facts",
            "session_id": "caller", "command": "uv sync --locked", "saved_by": "card",
        }
        # An outside line takes the time of the first recorded version that held it.
        added_at = outside["source"].pop("at")
        assert outside == {"id": fact_id("Added by hand."), "text": "Added by hand.", "source": {
            "agent": None, "work_item_id": None, "work_item_title": None, "session_id": None,
            "command": None, "saved_by": "outside"}}

        removal = {"key": SERVER, "fact_id": fact_id(FACT)}
        assert (await api.post("/api/v1/factory/memory/repositories/remove", json=removal,
                               headers={"Authorization": "Bearer " + TOKEN})).status_code == 403
        removed = await api.post("/api/v1/factory/memory/repositories/remove", json=removal, headers=WINDOW)
        assert removed.status_code == 200 and removed.json() == {"version": 4}
        assert path.read_text() == "- Added by hand.\n"
        for unknown in (removal, {"key": "github.com/mindsdb/missing", "fact_id": fact_id(FACT)},
                        {"key": "../etc", "fact_id": fact_id(FACT)}):
            assert (await api.post("/api/v1/factory/memory/repositories/remove", json=unknown,
                                   headers=WINDOW)).status_code == 404
        assert (await api.post("/api/v1/factory/memory/repositories/remove", headers=WINDOW,
                               json={"key": SERVER, "fact_id": "nope"})).status_code == 422
    with read_transaction(db_uri=scope.db_uri) as db:
        assert db.get(MemorySource, ("repo:" + SERVER, fact_id(FACT))) is None
        versions = db.exec(select(MemorySlotVersion).where(MemorySlotVersion.project_key == "repo:" + SERVER)
                           .order_by(MemorySlotVersion.version)).all()
    assert [(v.version, v.actor["kind"], v.publish_from) for v in versions] == [
        (1, "external", None), (2, "user", None), (3, "external", None), (4, "user", None)]
    assert datetime.fromisoformat(added_at) == versions[2].created_at


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_a_removed_fact_stays_out_of_its_own_repository(agent, memory_on, handoff_held):
    scope, token, client = agent
    await _saved(scope, token, client)
    assert (await _remove(FACT)).status_code == 200
    boundary(scope, start=True, index=2)
    bash(scope, "toolu_2")
    # Remove is the user's word against the fact, as a card's Drop is, however the text is spaced.
    assert await propose(client, token, evidence="toolu_2") == "dropped_before"
    assert await propose(client, token, evidence="toolu_2", text=FACT.replace(" ", "  ")) == "dropped_before"
    assert _lessons(memory_on) == ""
    # The same command can teach another repository something true there.
    assert (await propose(client, token, evidence="toolu_2", repo=AUTH))["state"] == "pending"


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_a_failed_remove_never_applies_and_leaves_the_tier_open(agent, memory_on, handoff_held, monkeypatch):
    import errno

    from cowork.factory.memory_versions import recover_pending_rule_slots
    from cowork.harnesses.memory.store import MemoryStore

    scope, token, client = agent
    await _saved(scope, token, client)
    publish = MemoryStore.publish_version_bytes

    def full_disk(store, *, slot, body, create_only=False):
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as failing:
        failing.setattr(MemoryStore, "publish_version_bytes", full_disk)
        failed = await _remove(FACT)
    assert failed.status_code == 503 and failed.json() == {"detail": "memory_publication_failed"}
    assert _lessons(memory_on) == f"- {FACT}\n" and _sources(scope) == {fact_id(FACT)}
    # The Remove the user saw fail doesn't apply at the next start, and leaves no change waiting on the tier.
    recover_pending_rule_slots(db_uri=scope.db_uri)
    assert _lessons(memory_on) == f"- {FACT}\n"
    with read_transaction(db_uri=scope.db_uri) as db:
        versions = db.exec(select(MemorySlotVersion).where(MemorySlotVersion.project_key == "repo:" + SERVER)
                           .order_by(MemorySlotVersion.version)).all()
    assert [(v.actor["kind"], v.ask_id is not None, v.publish_from) for v in versions] == [
        ("external", False, None), ("user", True, None), ("user", False, None), ("external", False, None)]
    assert versions[2].summary.startswith("Superseded") and versions[3].sha256 == versions[1].sha256
    # The tier takes a card's Save and the next Remove, and nothing opens an outside-edit card.
    await _saved(scope, token, client, index=2, text="Run make test.")
    assert (await _remove(FACT)).status_code == 200
    assert _lessons(memory_on) == "- Run make test.\n" and _sources(scope) == {fact_id("Run make test.")}

    # A write that lands before its publication fails stands, so the Remove finishes.
    def lands_then_fails(store, *, slot, body, create_only=False):
        publish(store, slot=slot, body=body, create_only=create_only)
        raise OSError(errno.EIO, "Input/output error")

    with monkeypatch.context() as failing:
        failing.setattr(MemoryStore, "publish_version_bytes", lands_then_fails)
        assert (await _remove("Run make test.")).status_code == 200
    assert _lessons(memory_on) == "" and _sources(scope) == set()
    assert read_factory_state(db_uri=scope.db_uri, owner_user_id=scope.user_id).open_asks == []


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_a_remove_that_loses_to_an_outside_edit_leaves_the_cards_undo(agent, memory_on, handoff_held,
                                                                             monkeypatch):
    scope, token, client = agent
    saved = await _saved(scope, token, client)
    path = memory_on / "repositories" / SERVER / "lessons.md"
    publish = hints.publish_rule_slots

    def edited_first(**arguments):
        path.write_text(f"- {FACT}\n- Added by hand.\n")
        return publish(**arguments)

    monkeypatch.setattr(hints, "publish_rule_slots", edited_first)
    lost = await _remove(FACT)
    assert lost.status_code == 409 and lost.json() == {"detail": "memory_slot_changed"}
    assert path.read_text() == f"- {FACT}\n- Added by hand.\n"
    # The Remove never reached the file, so it isn't a later save that blocks the card's Undo.
    undone = await _undo(saved)
    assert undone.status_code == 200, undone.text
    assert path.read_text() == ""


@pytest.mark.parametrize(("edited", "status"), [("before_the_write", 409), ("as_the_write_fails", 503)])
@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_a_remove_that_loses_to_an_outside_edit_keeps_the_facts_source(agent, edited, status, memory_on,
                                                                             handoff_held, monkeypatch):
    import errno

    from cowork.harnesses.memory.store import MemoryStore

    scope, token, client = agent
    await _saved(scope, token, client)
    path = memory_on / "repositories" / SERVER / "lessons.md"
    publish = hints.publish_rule_slots

    def edited_first(**arguments):
        path.write_text(f"- {FACT}\n- Added by hand.\n")
        return publish(**arguments)

    def edited_then_failed(store, *, slot, body, create_only=False):
        path.write_text(f"- {FACT}\n- Added by hand.\n")
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as racing:
        if edited == "before_the_write":
            racing.setattr(hints, "publish_rule_slots", edited_first)
        else:
            racing.setattr(MemoryStore, "publish_version_bytes", edited_then_failed)
        assert (await _remove(FACT)).status_code == status
    # The edit added only its own line to the bytes the file held, so the fact the Remove never took out keeps its
    # source.
    assert path.read_text() == f"- {FACT}\n- Added by hand.\n" and _sources(scope) == {fact_id(FACT)}
    listed, = hints.list_repository_facts(db_uri=scope.db_uri, owner="owner").repositories
    assert [(fact.text, fact.source.saved_by) for fact in listed.facts] == [
        (FACT, "card"), ("Added by hand.", "outside")]


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_a_replacing_save_that_races_an_outside_edit_keeps_both_sources(agent, memory_on, handoff_held,
                                                                              monkeypatch):
    scope, token, client = agent
    await _saved(scope, token, client, text="Run make test.")
    path = memory_on / "repositories" / SERVER / "lessons.md"
    publish = memory_versions.publish_rule_slots

    def edited_first(**arguments):
        path.write_text("- Run make test.\n- Added by hand.\n")
        return publish(**arguments)

    with monkeypatch.context() as racing:
        racing.setattr(memory_versions, "publish_rule_slots", edited_first)
        replacing = await _saved(scope, token, client, index=2, replaces="Run make test.")
    # The Save replaces the fact over the outside edit, and the replaced fact keeps its source for an Undo.
    assert _lessons(memory_on) == f"- Added by hand.\n- {FACT}\n"
    assert _sources(scope) == {fact_id("Run make test."), fact_id(FACT)}
    assert (await _undo(replacing)).status_code == 200
    assert _lessons(memory_on) == "- Run make test.\n- Added by hand.\n"
    listed, = hints.list_repository_facts(db_uri=scope.db_uri, owner="owner").repositories
    assert [(fact.text, fact.source.saved_by) for fact in listed.facts] == [
        ("Run make test.", "card"), ("Added by hand.", "outside")]


@pytest.mark.parametrize(("failure", "status"), [("full_disk", 503), ("outside_edit", 409)])
@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_a_failed_remove_leaves_a_hand_added_facts_date(agent, failure, status, memory_on, handoff_held,
                                                              monkeypatch):
    import errno

    from cowork.harnesses.memory.store import MemoryStore

    scope, token, client = agent
    path = memory_on / "repositories" / SERVER / "lessons.md"
    path.parent.mkdir(parents=True)
    for markdown in ("- Old.\n", "- Old.\n- A.\n"):
        path.write_text(markdown)
        check_memory_slot(db_uri=scope.db_uri, project_key="repo:" + SERVER, slot="lessons")
    publish = hints.publish_rule_slots

    def dates() -> dict[str, datetime | None]:
        listed, = hints.list_repository_facts(db_uri=scope.db_uri, owner="owner").repositories
        return {fact.text: fact.source.at for fact in listed.facts}

    def full_disk(store, *, slot, body, create_only=False):
        raise OSError(errno.ENOSPC, "No space left on device")

    def edited_first(**arguments):
        path.write_text("- Old.\n- A.\n- Z.\n")
        return publish(**arguments)

    added = dates()
    with monkeypatch.context() as failing:
        if failure == "full_disk":
            failing.setattr(MemoryStore, "publish_version_bytes", full_disk)
        else:
            failing.setattr(hints, "publish_rule_slots", edited_first)
        assert (await _remove("A.")).status_code == status
    with read_transaction(db_uri=scope.db_uri) as db:
        versions = db.exec(select(MemorySlotVersion).where(MemorySlotVersion.project_key == "repo:" + SERVER)
                           .order_by(MemorySlotVersion.version)).all()
    assert added == {"Old.": versions[0].created_at, "A.": versions[1].created_at}
    # The Remove's version never reached the file, so the file held A. the whole time.
    assert memory_versions.superseded(versions[2]) and "- A." in path.read_text()
    assert {text: at for text, at in dates().items() if text in added} == added


@pytest.mark.parametrize("landed", [False, True], ids=["file_kept_the_fact", "remove_reached_the_file"])
@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_a_remove_cowork_couldnt_settle_is_settled_at_the_next_start(agent, landed, memory_on, handoff_held,
                                                                          monkeypatch):
    from sqlmodel import col

    from cowork.factory.memory_versions import recover_pending_rule_slots
    from cowork.factory.models import FactoryDroppedRule
    from cowork.harnesses.memory.store import MemoryStore

    scope, token, client = agent
    await _saved(scope, token, client)
    read, publish, write = memory_versions._disk, hints.publish_rule_slots, MemoryStore.publish_version_bytes
    unreadable = False

    def disk(*, store, slot):
        if unreadable:
            # A brief EACCES, as while someone changes the folder's permissions.
            raise memory_versions._conflict("memory_slot_unreadable") from PermissionError(13, "Permission denied")
        return read(store=store, slot=slot)

    def unreadable_before_the_write(**arguments):
        nonlocal unreadable
        unreadable = True
        return publish(**arguments)

    def unreadable_after_the_write(store, *, slot, body, create_only=False):
        nonlocal unreadable
        write(store, slot=slot, body=body, create_only=create_only)
        unreadable = True

    with monkeypatch.context() as failing:
        failing.setattr(memory_versions, "_disk", disk)
        if landed:
            failing.setattr(MemoryStore, "publish_version_bytes", unreadable_after_the_write)
        else:
            failing.setattr(hints, "publish_rule_slots", unreadable_before_the_write)
        failed = await _remove(FACT)
    assert failed.status_code == 409 and failed.json() == {"detail": "memory_slot_unreadable"}
    # The file reads again, and the next start settles the Remove without writing the file.
    recover_pending_rule_slots(db_uri=scope.db_uri)
    with read_transaction(db_uri=scope.db_uri) as db:
        drops = len(db.exec(select(FactoryDroppedRule)).all())
        waiting = db.exec(select(MemorySlotVersion).where(col(MemorySlotVersion.publish_from).is_not(None))).all()
    assert waiting == []
    boundary(scope, start=True, index=2)
    bash(scope, "toolu_2")
    if landed:
        # The Remove's bytes reached the file, so it finishes as a live Remove does.
        assert _lessons(memory_on) == "" and _sources(scope) == set() and drops == 1
        assert await propose(client, token, evidence="toolu_2") == "dropped_before"
    else:
        # The user saw the Remove fail, so the fact stays in the file with its source.
        assert _lessons(memory_on) == f"- {FACT}\n" and _sources(scope) == {fact_id(FACT)} and drops == 0
        assert (await propose(client, token, evidence="toolu_2"))["state"] == "duplicate"


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_an_undo_whose_write_landed_before_an_edit_keeps_its_facts_source(agent, memory_on, handoff_held,
                                                                                monkeypatch):
    from cowork.harnesses.memory.store import MemoryStore

    scope, token, client = agent
    await _saved(scope, token, client, text="Run make test.")
    replacing = await _saved(scope, token, client, index=2, replaces="Run make test.")
    path = memory_on / "repositories" / SERVER / "lessons.md"
    write = MemoryStore.publish_version_bytes

    def landed_then_edited(store, *, slot, body, create_only=False):
        write(store, slot=slot, body=body, create_only=create_only)
        # An editor that reloaded the file appends a line before Cowork reads the file again.
        path.write_text(path.read_text() + "- Added by hand.\n")

    with monkeypatch.context() as racing:
        racing.setattr(MemoryStore, "publish_version_bytes", landed_then_edited)
        raced = await _undo(replacing)
    assert raced.status_code == 409 and raced.json() == {"detail": "memory_slot_changed"}
    # The retry records the edit against the bytes the Undo wrote as well, so the fact it brought back keeps its
    # source.
    assert (await _undo(replacing)).status_code == 200
    assert _lessons(memory_on) == "- Run make test.\n" and _sources(scope) == {fact_id("Run make test.")}
    listed, = hints.list_repository_facts(db_uri=scope.db_uri, owner="owner").repositories
    assert [(fact.text, fact.source.saved_by) for fact in listed.facts] == [("Run make test.", "card")]


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_facts_on_another_sessions_cards_count_toward_what_memory_read_returns(
        agent, memory_on, factory_home, factory_work_item_project, work):
    scope, token, client = agent
    other, other_token = _agent(db_uri=factory_home.db_uri, project_id=factory_work_item_project, work_item_id=work,
                                harness="claude_code", session_id="other")
    path = memory_on / "repositories" / SERVER / "lessons.md"
    path.parent.mkdir(parents=True)
    path.write_text("".join(f"- Fact {index}.\n" for index in range(memory_reads.REPOSITORY_READ_LINES - 2)))
    full = f"repository_facts_full: {rule_proposals.FACTS_FULL_HINT}"
    boundary(scope, start=True)
    bash(scope, "toolu_1")
    assert (await propose(client, token, evidence="toolu_1", text="New A."))["state"] == "pending"
    boundary(scope, start=False)
    boundary(other, start=True, session_id="other")
    bash(other, "toolu_2", session_id="other")
    assert (await propose(client, other_token, evidence="toolu_2", text="New B."))["state"] == "pending"
    # A waits on the caller's open card and B on the other session's turn card. Both sessions' agents read the same
    # facts, so a third fact from either would run past the last line memory_read returns.
    assert await propose(client, other_token, evidence="toolu_2", text="New C.") == full
    boundary(scope, start=True, index=2)
    bash(scope, "toolu_3")
    assert await propose(client, token, evidence="toolu_3", text="New C.") == full


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_a_save_whose_edit_runs_the_facts_past_what_memory_read_returns_is_refused(agent, memory_on,
                                                                                        handoff_held):
    scope, token, client = agent
    path = memory_on / "repositories" / SERVER / "lessons.md"
    path.parent.mkdir(parents=True)
    line = f"- {'x' * 294}\n"
    filler = line * (memory_reads.REPOSITORY_READ_BYTES // len(line) - 1)
    path.write_text(filler)
    boundary(scope, start=True)
    bash(scope, "toolu_1")
    pending = await propose(client, token, evidence="toolu_1", text="Short.")
    boundary(scope, start=False)
    # The fact fit when the agent proposed it, and the user's longer edit doesn't.
    longer = {"items": [{"index": 0, "decision": "save", "text": "Long " + "y" * 1000 + "."}]}
    refused = await _window_post(f"/asks/{pending['ask_id']}/answer", json=longer)
    assert refused.status_code == 409 and refused.json() == {"detail": "repository_facts_full"}
    assert path.read_text() == filler and _card(scope).rules[0].decision is None
    # The card stays open, and the fact as proposed still fits.
    assert (await _answer(pending["ask_id"], "save")).status_code == 200
    assert path.read_text() == filler + "- Short.\n"


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_one_card_saving_a_fact_in_two_spacings_writes_it_once(agent, memory_on, handoff_held):
    """Memories lists a fact once however it is spaced and Remove takes it out by its id, so Save writes one line
    for two spellings, and a Remove can never take out two lines the user saved apart."""
    scope, token, client = agent
    boundary(scope, start=True)
    bash(scope, "toolu_1")
    pending = await propose(client, token, evidence="toolu_1")
    respaced = await propose(client, token, evidence="toolu_1", text=FACT.replace(" ", "  "))
    boundary(scope, start=False)
    assert respaced["state"] == "pending" and respaced["ask_id"] == pending["ask_id"]
    saved = await _window_post(f"/asks/{pending['ask_id']}/answer", json={"items": [
        {"index": 0, "decision": "save"}, {"index": 1, "decision": "save"}]})
    assert saved.status_code == 200
    assert _lessons(memory_on) == f"- {FACT}\n"


@pytest.mark.parametrize("past", [0, 5], ids=["edit_fills_the_cap", "edit_already_past_the_cap"])
@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_a_save_an_outside_edit_leaves_no_room_for_returns_to_review(agent, memory_on, handoff_held,
                                                                          monkeypatch, past):
    """A Save whose fact would land past what memory_read returns goes back to review, also when a hand edit has
    already run the file past the cap, where the fact would land further out."""
    from sqlmodel import col

    scope, token, client = agent
    path = memory_on / "repositories" / SERVER / "lessons.md"
    path.parent.mkdir(parents=True)
    filler = "".join(f"- Fact {index}.\n" for index in range(memory_reads.REPOSITORY_READ_LINES - 2))
    edited = filler + "- Added by hand.\n- And by hand again.\n" + "".join(f"- Extra {n}.\n" for n in range(past))
    path.write_text(filler)
    boundary(scope, start=True)
    bash(scope, "toolu_1")
    pending = await propose(client, token, evidence="toolu_1")
    boundary(scope, start=False)
    publish = memory_versions.publish_rule_slots

    def edited_first(**arguments):
        path.write_text(edited)
        return publish(**arguments)

    with monkeypatch.context() as racing:
        racing.setattr(memory_versions, "publish_rule_slots", edited_first)
        refused = await _answer(pending["ask_id"], "save")
    assert refused.status_code == 409 and refused.json() == {"detail": "repository_facts_full"}
    # The edit stays, and the card returns to review instead of waiting on a write that would hide a fact.
    assert path.read_text() == edited
    with read_transaction(db_uri=scope.db_uri) as db:
        waiting = db.exec(select(MemorySlotVersion).where(col(MemorySlotVersion.publish_from).is_not(None))).all()
    card, = [ask for ask in read_factory_state(db_uri=scope.db_uri, owner_user_id=scope.user_id).open_asks
             if ask.kind == "rule_proposal"]
    assert waiting == [] and card.rules[0].decision is None
    assert (await _answer(pending["ask_id"], "save")).json() == {"detail": "repository_facts_full"}
    assert (await _answer(pending["ask_id"], "drop")).status_code == 200
    assert path.read_text() == edited


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_facts_that_wait_on_a_card_count_toward_what_memory_read_returns(agent, memory_on):
    scope, token, client = agent
    path = memory_on / "repositories" / SERVER / "lessons.md"
    path.parent.mkdir(parents=True)
    path.write_text("".join(f"- Fact {index}.\n" for index in range(memory_reads.REPOSITORY_READ_LINES - 2)))
    boundary(scope, start=True)
    bash(scope, "toolu_1")
    assert (await propose(client, token, evidence="toolu_1", text="New A."))["state"] == "pending"
    boundary(scope, start=False)
    # A waits on its open card and B on this turn's card, so C would run past the last line memory_read returns.
    boundary(scope, start=True, index=2)
    bash(scope, "toolu_2")
    assert (await propose(client, token, evidence="toolu_2", text="New B."))["state"] == "pending"
    assert await propose(client, token, evidence="toolu_2", text="New C.") == (
        f"repository_facts_full: {rule_proposals.FACTS_FULL_HINT}")
    # A fact that replaces another adds no line, and another repository's facts count apart.
    assert (await propose(client, token, evidence="toolu_2", text="New C.", replaces="Fact 0."))["state"] == "pending"
    assert (await propose(client, token, evidence="toolu_2", text="New D.", repo=AUTH))["state"] == "pending"


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_a_line_separator_inside_a_fact_ends_no_line_for_the_cap(agent, memory_on):
    scope, token, client = agent
    path = memory_on / "repositories" / SERVER / "lessons.md"
    path.parent.mkdir(parents=True)
    # memory_read returns these 150 lines whole, so a new fact still fits.
    path.write_text("".join(f"- Fact {index} continued.\n" for index in range(150)), encoding="utf-8")
    boundary(scope, start=True)
    bash(scope, "toolu_1")
    assert (await propose(client, token, evidence="toolu_1"))["state"] == "pending"


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_a_full_refusal_says_what_can_make_room(agent, memory_on):
    scope, token, client = agent
    path = memory_on / "repositories" / SERVER / "lessons.md"
    path.parent.mkdir(parents=True)
    boundary(scope, start=True)
    bash(scope, "toolu_1")
    # A file already past the cap needs the user's Remove, which no replaces stands in for.
    path.write_text("".join(f"- Fact {index}.\n" for index in range(memory_reads.REPOSITORY_READ_LINES + 1)))
    past = f"repository_facts_full: {rule_proposals.FACTS_PAST_CAP_HINT}"
    assert await propose(client, token, evidence="toolu_1") == past
    assert await propose(client, token, evidence="toolu_1", replaces="Fact 0.") == past
    # A replacement longer than the fact it replaces runs a file that ends on the byte cap past it.
    filler = "- Fact 0.\n" + f"- {'x' * 294}\n" * 84
    path.write_text(filler + f"- {'y' * (memory_reads.REPOSITORY_READ_BYTES - len(filler) - 3)}\n")
    assert len(path.read_bytes()) == memory_reads.REPOSITORY_READ_BYTES
    assert await propose(client, token, evidence="toolu_1", replaces="Fact 0.") == (
        f"repository_facts_full: {rule_proposals.REPLACEMENT_FULL_HINT}")


def test_only_a_fact_added_outside_cowork_reads_versions_for_its_time(work, factory_home, memory_on, monkeypatch):
    from cowork.factory.memory_versions import entry_texts

    path = memory_on / "repositories" / SERVER / "lessons.md"
    path.parent.mkdir(parents=True)
    for markdown in ("- Old.\n", "- Other.\n", "- A.\n", "- A.\n- B.\n"):
        path.write_text(markdown)
        check_memory_slot(db_uri=factory_home.db_uri, project_key="repo:" + SERVER, slot="lessons")
    with read_transaction(db_uri=factory_home.db_uri) as db:
        versions = db.exec(select(MemorySlotVersion).order_by(MemorySlotVersion.version)).all()
    read = []

    def reading(*, markdown, slot):
        read.append(markdown)
        return entry_texts(markdown=markdown, slot=slot)

    monkeypatch.setattr(hints, "entry_texts", reading)
    listed, = hints.list_repository_facts(db_uri=factory_home.db_uri, owner="owner").repositories
    # Each fact dates from the run of versions that still holds it.
    assert [(fact.text, fact.source.at) for fact in listed.facts] == [
        ("A.", versions[2].created_at), ("B.", versions[3].created_at)]
    # The list reads the file, then the newest versions until both runs began, and never the oldest.
    assert read == ["- A.\n- B.\n", "- A.\n- B.\n", "- A.\n", "- Other.\n"]
    # A fact with a source takes its time from the source, so no version is read.
    with write_transaction(db_uri=factory_home.db_uri) as db:
        for text in ("A.", "B."):
            db.add(MemorySource(project_key="repo:" + SERVER, text_hash=fact_id(text), saved_by="card",
                                        at=versions[0].created_at))
    read.clear()
    hints.list_repository_facts(db_uri=factory_home.db_uri, owner="owner")
    assert read == ["- A.\n- B.\n"]


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_a_change_waiting_to_reach_the_file_is_not_its_version(agent, memory_on, handoff_held):
    """memory_read refuses while a change waits to reach the file, as for every slot scope, and Memories still lists
    the version the file holds."""
    from datetime import UTC

    from cowork.factory.memory_versions import stage_removal

    scope, token, client = agent
    await _saved(scope, token, client)
    with write_transaction(db_uri=scope.db_uri) as db:
        staged = stage_removal(session=db, key="repo:" + SERVER, slot="lessons", user_id="owner",
                               change_id="memory-remove-waiting", at=datetime.now(UTC), removed=lambda text: True)
    assert staged.version == 3 and staged.publish_from is not None
    assert await mcp.library_call(client, token, "memory_read", scope="repository",
                                  repo="mindsdb/cowork-server") == "memory_publication_pending"
    # The file still holds the fact at version 2, so Memories lists it there.
    listed, = hints.list_repository_facts(db_uri=scope.db_uri, owner="owner").repositories
    assert listed.version == 2 and [fact.text for fact in listed.facts] == [FACT]


def test_memory_md_names_the_work_items_repositories_and_their_fact_counts(work, factory_home, memory_on,
                                                                         factory_work_item_project, monkeypatch):
    from cowork.factory import launch_memory

    tier = memory_on / "repositories" / SERVER
    tier.mkdir(parents=True)
    # A fact written twice with other spacing counts once, as Memories lists it once.
    (tier / "lessons.md").write_text("# Facts\n- One.\n- Two.\n\n- Three.\n-  Two.\n")
    with read_transaction(db_uri=factory_home.db_uri) as db:
        tiers = work_item_repository_tiers(session=db, owner_user_id="owner", project_id=factory_work_item_project,
                                           work_item_id=work)
    # The line names no time to read the facts: a Review's skill reads them only after its findings.
    line = ('Repository facts: mindsdb/cowork-server (3), gitlab.example.com/platform/identity/auth (0). memory_read '
            'reads them (scope "repository", repo as listed here).')
    assert FactoryLaunchMemory().compose(project_path=None, repositories=tiers) == line
    assert FactoryLaunchMemory().compose(project_path=None) == ""
    monkeypatch.setattr(launch_memory, "get_user_settings", lambda scope: UserSettings(memory_enabled=False))
    assert FactoryLaunchMemory().compose(project_path=None, repositories=tiers) == ""


def test_a_facts_file_that_is_not_utf8_counts_no_facts_and_the_launch_still_starts(
        work, factory_home, memory_on, factory_work_item_project, caplog):
    tier = memory_on / "repositories" / SERVER
    tier.mkdir(parents=True)
    # An editor that saved "café" in Latin-1 wrote the byte 0xE9.
    (tier / "lessons.md").write_bytes(b"- ok fact\n- caf\xe9 fact\n")
    with read_transaction(db_uri=factory_home.db_uri) as db:
        tiers = work_item_repository_tiers(session=db, owner_user_id="owner", project_id=factory_work_item_project,
                                           work_item_id=work)
    with caplog.at_level(logging.WARNING):
        line = FactoryLaunchMemory().compose(project_path=None, repositories=tiers)
    assert line.startswith(
        "Repository facts: mindsdb/cowork-server (0), gitlab.example.com/platform/identity/auth (0). ")
    warned = [record for record in caplog.records
              if record.name == "cowork.factory.repository_memory" and record.levelno == logging.WARNING]
    assert [(record.getMessage(), record.key) for record in warned] == [
        ("Skipping repository facts with invalid UTF-8", "repo:" + SERVER)]


def test_memories_lists_a_repository_whose_facts_it_cant_read_as_unreadable(work, factory_home, memory_on, caplog):
    # Memories draws such a repository as unread, never as one with no facts, beside any open change to its file.
    for tier, body in ((SERVER, b"- ok fact\n- caf\xe9 fact\n"), (AUTH, b"- Readable.\n")):
        (memory_on / "repositories" / tier).mkdir(parents=True)
        (memory_on / "repositories" / tier / "lessons.md").write_bytes(body)
    with caplog.at_level(logging.WARNING):
        listed = hints.list_repository_facts(db_uri=factory_home.db_uri, owner="owner").repositories
    assert [(repo.key, repo.version, [fact.text for fact in repo.facts], repo.unreadable) for repo in listed] == [
        (SERVER, None, [], True), (AUTH, None, ["Readable."], False)]
    assert [record.reason for record in caplog.records if record.name == "cowork.factory.repository_facts"] == [
        "memory_slot_unreadable"]


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_each_repository_the_memory_line_names_reads_as_named(agent, memory_on):
    # Agents copy the name from memory.md, so every name there must be one memory_read accepts.
    scope, token, client = agent
    with read_transaction(db_uri=scope.db_uri) as db:
        tiers = work_item_repository_tiers(session=db, owner_user_id="owner", project_id=scope.project_id,
                                           work_item_id=scope.work_item_id)
    line = FactoryLaunchMemory().compose(project_path=None, repositories=tiers)
    named = line.removeprefix("Repository facts: ").split(". memory_read reads them")[0].split(", ")
    repos = [name.rsplit(" (", 1)[0] for name in named]
    assert repos == ["mindsdb/cowork-server", AUTH]
    for repo in repos:
        result = await mcp.library_call(client, token, "memory_read", scope="repository", repo=repo)
        assert result == {"markdown": "", "version": None}, repo


async def test_a_work_item_with_one_repository_may_leave_repo_out(work, factory_home, factory_work_item_project,
                                                                memory_on, handoff_held):
    only = create_work_item(db_uri=factory_home.db_uri, owner_user_id="owner", project_id=factory_work_item_project,
                            item=WorkItemCreate(title="One repository",
                                                repositories=[RepositorySelection(resource_id="server")])).id
    scope, token = _agent(db_uri=factory_home.db_uri, project_id=factory_work_item_project, work_item_id=only,
                          harness="claude_code")
    tier = memory_on / "repositories" / SERVER
    tier.mkdir(parents=True)
    (tier / "lessons.md").write_text("- One.\n")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_hook_app(db_uri=scope.db_uri)),
                                 base_url="http://cowork") as client:
        assert await mcp.library_call(client, token, "memory_read", scope="repository") == {
            "markdown": "- One.\n", "version": None}
        boundary(scope, start=True)
        bash(scope, "toolu_1")
        pending = await mcp.library_call(client, token, "memory_propose", scope="repository", text=FACT,
                                         evidence="uv sync --locked")
        assert pending["state"] == "pending"
    boundary(scope, start=False)
    item, = _card(scope).rules
    assert item.repo == SERVER


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_a_dropped_fact_stays_dropped_and_facts_have_their_own_three_cards(agent, handoff_held):
    scope, token, client = agent
    boundary(scope, start=True)
    bash(scope, "toolu_1")
    pending = await propose(client, token, evidence="toolu_1")
    boundary(scope, start=False)
    assert (await _answer(pending["ask_id"], "drop")).status_code == 200
    boundary(scope, start=True, index=2)
    bash(scope, "toolu_2")
    assert await propose(client, token, evidence="toolu_2") == "dropped_before"

    for index in range(3, 6):
        boundary(scope, start=True, index=index)
        bash(scope, f"toolu_{index}")
        assert (await propose(client, token, evidence=f"toolu_{index}", text=f"Fact {index}."))["state"] == "pending"
        boundary(scope, start=False, index=index)
    boundary(scope, start=True, index=6)
    bash(scope, "toolu_6")
    assert await propose(client, token, evidence="toolu_6", text="Fact 6.") == "too_many_proposals"
    # Three open fact cards leave a typed rule its own card.
    assert (await mcp.library_call(client, token, "memory_propose", **RULE))["state"] == "pending"
    # That card holds no fact yet, so a fact joining it would be a fourth fact card.
    assert await propose(client, token, evidence="toolu_6", text="Fact 6.") == "too_many_proposals"
    boundary(scope, start=False, index=6)
    assert len(read_factory_state(db_uri=scope.db_uri, owner_user_id=scope.user_id).open_asks) == 4


@pytest.mark.parametrize("then", ["copilot", "autopilot"])
@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_a_dropped_fact_blocks_its_text_in_its_own_repository_only(agent, handoff_held, monkeypatch, then):
    scope, token, client = agent
    boundary(scope, start=True)
    bash(scope, "toolu_1")
    pending = await propose(client, token, evidence="toolu_1")
    boundary(scope, start=False)
    assert (await _answer(pending["ask_id"], "drop")).status_code == 200
    # The drop holds in either mode, and Autopilot saves the same text for another repository at once.
    monkeypatch.setattr(rule_proposals, "get_user_settings", lambda scope: UserSettings(memory_mode=then))
    boundary(scope, start=True, index=2)
    bash(scope, "toolu_2")
    assert await propose(client, token, evidence="toolu_2", text=FACT.replace(" ", "  ")) == "dropped_before"
    assert (await propose(client, token, evidence="toolu_2", repo=AUTH))["state"] == (
        "saved" if then == "autopilot" else "pending")
    # A rule keeps its own drop, so the dropped fact's text is still a new rule.
    assert (await mcp.library_call(client, token, "memory_propose", **(RULE | {"text": FACT})))["state"] == "pending"


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_a_card_with_a_rule_and_a_fact_counts_for_both(agent):
    scope, token, client = agent
    for index in range(1, 4):
        boundary(scope, start=True, index=index)
        bash(scope, f"toolu_{index}")
        rule = await mcp.library_call(client, token, "memory_propose", **(RULE | {"text": f"Rule {index}."}))
        fact = await propose(client, token, evidence=f"toolu_{index}", text=f"Fact {index}.")
        assert rule["state"] == fact["state"] == "pending" and rule["ask_id"] == fact["ask_id"]
        boundary(scope, start=False, index=index)
    boundary(scope, start=True, index=4)
    bash(scope, "toolu_4")
    assert await mcp.library_call(client, token, "memory_propose", **RULE) == "too_many_proposals"
    assert await propose(client, token, evidence="toolu_4", text="Fact 4.") == "too_many_proposals"


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_a_rule_joining_a_card_a_fact_opened_still_counts_the_rule_cards(agent):
    scope, token, client = agent
    for index in range(1, 4):
        boundary(scope, start=True, index=index)
        rule = await mcp.library_call(client, token, "memory_propose", **(RULE | {"text": f"Rule {index}."}))
        assert rule["state"] == "pending"
        boundary(scope, start=False, index=index)
    boundary(scope, start=True, index=4)
    bash(scope, "toolu_4")
    # A fact opens this turn's card, which holds no rule yet, so a rule joining it would be a fourth rule card.
    assert (await propose(client, token, evidence="toolu_4"))["state"] == "pending"
    assert await mcp.library_call(client, token, "memory_propose", **RULE) == "too_many_proposals"


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_a_fact_outside_an_open_turn_has_no_card_to_join(agent, memory_on, either_mode):
    scope, token, client = agent
    bash(scope, "toolu_1")
    refusal = f"evidence_not_found: {hints.OPEN_TURN_HINT}"
    assert await propose(client, token, evidence="toolu_1") == refusal
    boundary(scope, start=True)
    boundary(scope, start=False)
    assert await propose(client, token, evidence="toolu_1") == refusal
    assert _outcomes(scope) == ["evidence_not_found"] * 2
