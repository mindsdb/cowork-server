"""An agent proposes a fact about one of its work item's repositories, citing the foreground command that
established it, and the user's Save keeps it in that repository's tier with where it came from."""

import json
from dataclasses import replace
from datetime import datetime

import httpx
import pytest
from sqlmodel import select

from cowork import capability_tokens
from cowork.capability_tokens import SessionScope
from cowork.coding.project_models import RepositoryResource
from cowork.coding.redaction import REDACTED
from cowork.common.settings.app_settings import get_app_settings
from cowork.common.settings.user_settings import UserSettings
from cowork.factory import events, memory_reads, rule_proposals
from cowork.factory.contract import FACTORY_SIGNED_IN_HEADER
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.hooks import create_hook_app
from cowork.factory.launch_memory import FactoryLaunchMemory
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.memory_watch import check_memory_slot, memory_watch_targets
from cowork.factory.models import FactoryEventRow, MemoryRepositoryFact, MemorySlotVersion
from cowork.factory import repository_facts as hints
from cowork.factory.repository_facts import fact_id
from cowork.factory.repository_memory import repository_store, work_item_repository_tiers
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_item_contracts import RepositorySelection, WorkItemCreate
from cowork.factory.work_items import create_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.server import create_app
from tests._launch_handoff import PROOF, TOKEN
from tests.factory import test_factory_mcp as mcp
from tests.factory.test_rule_cards import RULE, boundary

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
    monkeypatch.setattr(rule_proposals, "get_user_settings", lambda scope: UserSettings(memory_mode="copilot"))
    return factory_home.home / "memory"


@pytest.fixture(params=["copilot", "autopilot"])
def either_mode(request, monkeypatch, memory_on):
    """Each enabled Memory mode, for checks that refuse a proposal before it could be saved."""
    monkeypatch.setattr(rule_proposals, "get_user_settings", lambda scope: UserSettings(memory_mode=request.param))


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


def engine_command(scope, item_id, *, command="/bin/zsh -lc 'uv sync --locked'", exit_code=0, success=True):
    from cowork.factory.shell_commands import shown_command

    return append_event(db_uri=scope.db_uri, event=events.ToolUsed(
        user_id=scope.user_id, project_id=scope.project_id, work_item_id=scope.work_item_id, session_id="caller",
        harness=scope.harness, source="engine", source_event_id=f"task:{item_id}",
        data=events.ToolUsedData(tool_name="command", tool_use_id=item_id, success=success,
                                 input={"command": shown_command(command)}, exit_code=exit_code),
    )).row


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
        source = db.get_one(MemoryRepositoryFact, ("repo:" + SERVER, fact_id(FACT)))
        head = db.exec(select(MemorySlotVersion).where(MemorySlotVersion.project_key == "repo:" + SERVER)
                       .order_by(MemorySlotVersion.version.desc())).first()
    assert (source.saved_by, source.session_id, source.work_item_id, source.command, source.tool_use_id,
            source.source) == ("card", "caller", scope.work_item_id, "uv sync --locked", "toolu_1", "hook")
    assert source.evidence == call.data and head.ask_id == pending["ask_id"] and head.publish_from is None

    # The same fact, spaced differently, is a duplicate that moves the saved fact's date forward.
    boundary(scope, start=True, index=2)
    bash(scope, "toolu_2")
    duplicate = await propose(client, token, evidence="toolu_2", text=FACT.replace(" ", "  "))
    assert duplicate["state"] == "duplicate"
    with read_transaction(db_uri=scope.db_uri) as db:
        refreshed = db.get_one(MemoryRepositoryFact, ("repo:" + SERVER, fact_id(FACT)))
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
        assert db.exec(select(MemoryRepositoryFact)).all() == []
        assert db.exec(select(MemorySlotVersion)).all() == []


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
    for repo in ("MindsDB/cowork-server", "github.com/mindsdb/cowork-server.git", "platform/identity/auth"):
        assert (await propose(client, token, evidence="toolu_1", repo=repo))["state"] == "pending"


#: Each Claude Code call, cited by its tool use id, that can't stand as evidence, with the hint its refusal carries.
CLAUDE_REFUSALS = {
    "unknown_id": hints.COMMAND_TEXT_HINT,
    "another_session": hints.COMMAND_TEXT_HINT,
    "earlier_launch": hints.COMMAND_TEXT_HINT,
    "otel_only": hints.COMMAND_TEXT_HINT,
    "not_a_tool_call": hints.COMMAND_TEXT_HINT,
    "file_read": hints.COMMAND_TEXT_HINT,
    "failed": hints.FINISHED_CALL_HINT,
    "interrupted": hints.FINISHED_CALL_HINT,
    "after_turn_end": hints.LATE_CALL_HINT,
    "after_process_exit": hints.LATE_CALL_HINT,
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
        case "file_read":
            bash(scope, "toolu_x", tool_name="Read")
        case "after_turn_end" | "after_process_exit":
            bash(scope, "toolu_x", **{case: True})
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
        source = db.get_one(MemoryRepositoryFact, ("repo:" + SERVER, fact_id(FACT)))
    assert (source.tool_use_id, source.source, source.command) == ("toolu_2", "hook", "cd web && uv sync --locked")


#: Each Claude Code command, cited by its text, that can't stand as evidence, with the hint its refusal carries.
CLAUDE_COMMAND_REFUSALS = {
    "never_ran": hints.COMMAND_TEXT_HINT,
    "without_its_cd_prefix": hints.COMMAND_TEXT_HINT,
    "another_session": hints.COMMAND_TEXT_HINT,
    "earlier_launch": hints.COMMAND_TEXT_HINT,
    "otel_only": hints.COMMAND_TEXT_HINT,
    "passed_then_failed": hints.LAST_RUN_FAILED_HINT,
    "interrupted": hints.FINISHED_CALL_HINT,
    "after_turn_end": hints.LATE_CALL_HINT,
    "run_in_background": hints.FOREGROUND_HINT,
    "redacted_evidence": hints.REDACTED_HINT,
    "redacted_marker": hints.REDACTED_HINT,
}


@pytest.mark.parametrize("case", CLAUDE_COMMAND_REFUSALS)
@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_claude_command_refusals(agent, case, memory_on):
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
        case "interrupted":
            bash(scope, "toolu_x", interrupted=True)
        case "after_turn_end":
            bash(scope, "toolu_x", after_turn_end=True)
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
    assert await propose(client, token, evidence=evidence) == f"evidence_not_found: {CLAUDE_COMMAND_REFUSALS[case]}"
    assert _outcomes(scope) == ["evidence_not_found"]


#: Text shlex can't split: a heredoc with an apostrophe in a comment. It holds no credential.
UNSPLITTABLE = "uv run python - <<'EOF'\n# Check the parser's output\nimport app\nEOF"


@pytest.mark.parametrize(("command", "passes"), [
    ("uv sync --locked", True),
    ("cd web && uv sync --locked", True),
    ("uv sync --locked 2>&1", True),
    ("uv run pytest -k 'a or b' -q -p 'x|y'", True),
    ("uv sync --locked || true", False),
    ("uv sync --locked; true", False),
    ("uv sync --locked | tee sync.log", False),
    ("uv sync --locked &", False),
    ("uv sync --locked\ntrue", False),
    (UNSPLITTABLE, False),
])
@pytest.mark.parametrize("cite", ["command", "tool_use_id"])
@pytest.mark.parametrize("agent", ["claude_code", "codex_engine"], indirect=True)
async def test_evidence_must_keep_its_own_exit_code(agent, cite, command, passes, memory_on):
    scope, token, client = agent
    if scope.harness == "codex_engine" and cite == "tool_use_id":
        pytest.skip("Codex cites only the command")
    boundary(scope, start=True)
    if scope.harness == "claude_code":
        bash(scope, "toolu_x", command=command)
        evidence = "toolu_x" if cite == "tool_use_id" else command
    else:
        engine_command(scope, "x", command=command)
        evidence = command
    result = await propose(client, token, evidence=evidence)
    if passes:
        assert result["state"] == "pending"
    else:
        # A command that only failed to split carries no credential, so its hint names none.
        assert result == f"evidence_not_found: {hints.ON_ITS_OWN_HINT}"


#: Each engine citation that can't stand as evidence, with the hint its refusal carries.
ENGINE_REFUSALS = {
    "mismatch": hints.COMMAND_TEXT_HINT,
    "item_id": hints.ITEM_ID_HINT,
    "file_change": hints.COMMAND_TEXT_HINT,
    "exit_code_none": hints.LAST_RUN_FAILED_HINT,
    "nonzero_exit": hints.LAST_RUN_FAILED_HINT,
    "failed": hints.LAST_RUN_FAILED_HINT,
    "passed_then_failed": hints.LAST_RUN_FAILED_HINT,
    "redacted_evidence": hints.REDACTED_HINT,
    "redacted_command": hints.REDACTED_HINT,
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
        source = db.get_one(MemoryRepositoryFact, ("repo:" + SERVER, fact_id(FACT)))
    assert (source.tool_use_id, source.source, source.command) == ("second", "engine", "uv sync --locked")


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


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_memory_read_reads_each_tier_without_recording_a_version(agent, memory_on, monkeypatch,
                                                                     factory_work_item_project):
    scope, token, client = agent
    tools = {tool["name"]: tool for tool in (await mcp.rpc(client, token, "tools/list"))["result"]["tools"]}
    assert tools["memory_read"]["annotations"] == {"readOnlyHint": True}

    async def read(**arguments):
        return await mcp.library_call(client, token, "memory_read", **arguments)

    memory_on.mkdir(exist_ok=True)
    (memory_on / "rules.md").write_text("## Always\n- Use purple.\n")
    tier = memory_on / "repositories" / SERVER
    tier.mkdir(parents=True)
    (tier / "lessons.md").write_text("".join(f"- Fact {index}.\n" for index in range(250)))
    assert await read(scope="global", slot="rules") == {"markdown": "## Always\n- Use purple.\n", "version": None}
    assert await read(scope="project", slot="lessons") == {"markdown": "", "version": None}
    capped = await read(scope="repository", repo="mindsdb/cowork-server")
    assert capped["truncated"] is True and capped["version"] is None
    assert capped["markdown"].splitlines() == [f"- Fact {index}." for index in range(200)]
    (tier / "lessons.md").write_text("".join(f"- {index:03} {'x' * 290}\n" for index in range(100)))
    by_size = await read(scope="repository", repo="github.com/mindsdb/cowork-server", slot="lessons")
    assert by_size["truncated"] is True and len(by_size["markdown"].encode()) <= 25 * 1024
    assert len(by_size["markdown"].splitlines()) == (25 * 1024) // len(f"- 000 {'x' * 290}\n")
    (tier / "lessons.md").write_text(f"- {FACT}\n")
    assert await read(scope="repository", repo="mindsdb/cowork-server") == {"markdown": f"- {FACT}\n", "version": None}

    for refused in ({"scope": "project", "slot": "profile"},
                    {"scope": "repository", "repo": "mindsdb/cowork-server", "slot": "rules"},
                    {"scope": "global"}, {"scope": "global", "slot": "rules", "repo": "mindsdb/cowork-server"},
                    {"scope": "repository", "repo": SERVER, "project": scope.project_id}):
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
        assert db.get(MemoryRepositoryFact, ("repo:" + SERVER, fact_id(FACT))) is None
        versions = db.exec(select(MemorySlotVersion).where(MemorySlotVersion.project_key == "repo:" + SERVER)
                           .order_by(MemorySlotVersion.version)).all()
    assert [(v.version, v.actor["kind"], v.publish_from) for v in versions] == [
        (1, "external", None), (2, "user", None), (3, "external", None), (4, "user", None)]
    assert datetime.fromisoformat(added_at) == versions[2].created_at


def test_memory_md_names_the_work_items_repositories_and_their_fact_counts(work, factory_home, memory_on,
                                                                         factory_work_item_project, monkeypatch):
    from cowork.factory import launch_memory

    tier = memory_on / "repositories" / SERVER
    tier.mkdir(parents=True)
    (tier / "lessons.md").write_text("# Facts\n- One.\n- Two.\n\n- Three.\n")
    with read_transaction(db_uri=factory_home.db_uri) as db:
        tiers = work_item_repository_tiers(session=db, owner_user_id="owner", project_id=factory_work_item_project,
                                           work_item_id=work)
    line = ('Repository facts: mindsdb/cowork-server (3), gitlab.example.com/platform/identity/auth (0). Read them '
            'with memory_read (scope "repository", repo as listed here) before you run checks.')
    assert FactoryLaunchMemory().compose(project_path=None, repositories=tiers) == line
    assert FactoryLaunchMemory().compose(project_path=None) == ""
    monkeypatch.setattr(launch_memory, "get_user_settings", lambda scope: UserSettings(memory_enabled=False))
    assert FactoryLaunchMemory().compose(project_path=None, repositories=tiers) == ""


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_each_repository_the_memory_line_names_reads_as_named(agent, memory_on):
    # Agents copy the name from memory.md, so every name there must be one memory_read accepts.
    scope, token, client = agent
    with read_transaction(db_uri=scope.db_uri) as db:
        tiers = work_item_repository_tiers(session=db, owner_user_id="owner", project_id=scope.project_id,
                                           work_item_id=scope.work_item_id)
    line = FactoryLaunchMemory().compose(project_path=None, repositories=tiers)
    named = line.removeprefix("Repository facts: ").split(". Read them")[0].split(", ")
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
    boundary(scope, start=False, index=6)
    assert len(read_factory_state(db_uri=scope.db_uri, owner_user_id=scope.user_id).open_asks) == 4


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
async def test_a_fact_outside_an_open_turn_has_no_card_to_join(agent):
    scope, token, client = agent
    bash(scope, "toolu_1")
    refusal = f"evidence_not_found: {hints.OPEN_TURN_HINT}"
    assert await propose(client, token, evidence="toolu_1") == refusal
    boundary(scope, start=True)
    boundary(scope, start=False)
    assert await propose(client, token, evidence="toolu_1") == refusal
    assert _outcomes(scope) == ["evidence_not_found"] * 2
