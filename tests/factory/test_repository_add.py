"""``repository_add``: a running agent asks to add one of the Project's repositories to its work item, and the
window's Allow once adds it and gives the agent a folder there.

Each test runs a real Git checkout of each repository and a Start work agent, which writes no code, whose folders
``prepare_worktrees`` made from the work item's one repository."""

import asyncio
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import httpx
import pytest
from sqlmodel import select

from cowork import capability_tokens
from cowork.capability_tokens import SessionScope
from cowork.coding.project_models import RepositoryResource
from cowork.coding.workspace import GitRunner
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory import claude_agent_view, mcp_questions, repository_asks, worktrees
from cowork.factory.ask_answers import AskError
from cowork.factory.branch_runs import last_branch_run
from cowork.factory.claude_agent_view import record_sidecar_restart
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.hooks import create_hook_app
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import (
    FactoryBranchLease, FactoryBranchWorktree, FactoryWorkItemRepositoryRow, FactoryWorkItemRow, FactoryWorktree,
)
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_item_contracts import RepositorySelection, WorkItemCreate, WorkItemPatch
from cowork.factory.work_items import RepositoriesFixed, create_work_item, get_work_item, patch_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.draft_pr_world import (
    BRANCH, REPOS, START, answer, asks, launch, make_pr_fix, opened, token, tool_call,
)

SESSION = "reader-1"
ALLOW = {"decision": "allow_once"}
DENY = {"decision": "deny"}
REASON = "The sync job's client reads the retry setting."


def git(*args: str, cwd: Path) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.com", *args],
        cwd=cwd, check=True, capture_output=True, text=True,
    ).stdout.strip()


@dataclass
class World:
    """The fields ``draft_pr_world``'s ``launch``, ``tool_call``, ``opened`` and ``answer`` read."""

    db_uri: str
    project_id: str
    item_id: str
    client: httpx.AsyncClient
    launched: int = 0

    def scope(self, *, flow_agent="start_work", harness="codex_engine", launch_seq=None) -> SessionScope:
        return SessionScope(db_uri=self.db_uri, user_id="owner", project_id=self.project_id,
                            work_item_id=self.item_id, harness=harness, flow_agent=flow_agent,
                            launch_mode="own_login" if harness == "claude_code" else None, launch_seq=launch_seq)


@dataclass(frozen=True)
class Reply:
    """A ``repository_add`` call's answer: its text, and whether it's a refusal."""

    text: str
    refused: bool

    def result(self) -> dict:
        assert not self.refused, self.text
        return json.loads(self.text)


@pytest.fixture
async def world(factory_home, factory_work_item_project, add_work_item_project_resources, monkeypatch, tmp_path):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "owner")
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.setattr(capability_tokens, "_records", {})
    monkeypatch.setattr(claude_agent_view, "_trackers", {})
    monkeypatch.setattr(worktrees, "_managers", {})
    get_app_settings.cache_clear()
    run_factory_migrations(db_uri=factory_home.db_uri)
    for name in ("server", "client"):
        checkout = tmp_path / "checkouts" / name
        checkout.mkdir(parents=True)
        git("init", "--quiet", "--initial-branch=main", cwd=checkout)
        (checkout / "README.md").write_text(f"{name}\n")
        git("add", ".", cwd=checkout)
        git("commit", "--quiet", "-m", "base", cwd=checkout)
        add_work_item_project_resources(RepositoryResource(
            id=name, name=name, source_url=f"https://github.com/acme/{name}.git", local_path=str(checkout),
            default_branch="main",
        ))
    item = create_work_item(
        db_uri=factory_home.db_uri, owner_user_id="owner", project_id=factory_work_item_project,
        item=WorkItemCreate(title="Add retry to the sync job", repositories=[RepositorySelection(resource_id="server")]),
    )
    transport = httpx.ASGITransport(app=create_hook_app(db_uri=factory_home.db_uri))
    async with httpx.AsyncClient(transport=transport, base_url="http://cowork") as client:
        yield World(db_uri=factory_home.db_uri, project_id=factory_work_item_project, item_id=item.id, client=client)


def start_reader(world: World) -> str:
    """Launch the Start work agent and make its folders, as desktop main does. Answers its MCP token."""
    scope = launch(world, SESSION, flow_agent="start_work", hold=False)
    world.reader_seq = scope.launch_seq
    worktrees.prepare_worktrees(
        db_uri=world.db_uri, owner_user_id="owner", session_id=SESSION, work_item_id=world.item_id,
        flow_agent="start_work", environment={"PATH": os.environ["PATH"]},
    )
    return token(scope, SESSION)


@dataclass
class WriterWorld:
    """``draft_pr_world``'s work item, on its branch in acme/alpha and acme/beta, and the Project's third repository
    acme/gamma, whose checkout has only its main branch."""

    db_uri: str
    project_id: str
    item_id: str
    client: httpx.AsyncClient
    checkouts: dict[str, Path]
    launched: int = 0

    def scope(self, *, flow_agent="build", harness="codex_engine", launch_seq=None) -> SessionScope:
        return SessionScope(db_uri=self.db_uri, user_id="owner", project_id=self.project_id,
                            work_item_id=self.item_id, harness=harness, flow_agent=flow_agent,
                            launch_mode="own_login" if harness == "claude_code" else None, launch_seq=launch_seq)


WRITER = "builder-1"


@pytest.fixture
async def writer_world(factory_home, factory_work_item_project, add_work_item_project_resources, monkeypatch,
                       tmp_path):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "owner")
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.setattr(capability_tokens, "_records", {})
    monkeypatch.setattr(claude_agent_view, "_trackers", {})
    monkeypatch.setattr(worktrees, "_managers", {})
    get_app_settings.cache_clear()
    run_factory_migrations(db_uri=factory_home.db_uri)
    record_sidecar_restart(db_uri=factory_home.db_uri, now=START)
    checkouts = {}
    for name in (*REPOS, "gamma"):
        checkout = tmp_path / "checkouts" / name
        checkout.mkdir(parents=True)
        git("init", "--quiet", "--initial-branch=main", cwd=checkout)
        (checkout / "README.md").write_text(f"{name}\n")
        git("add", ".", cwd=checkout)
        git("commit", "--quiet", "-m", "base", cwd=checkout)
        if name in REPOS:
            git("checkout", "--quiet", "-b", BRANCH, cwd=checkout)
        checkouts[name] = checkout
        add_work_item_project_resources(RepositoryResource(
            id=name, name=name, source_url=f"https://github.com/acme/{name}.git", default_branch="main",
            local_path=str(checkout) if name == "gamma" else None,
        ))
    item = create_work_item(
        db_uri=factory_home.db_uri, owner_user_id="owner", project_id=factory_work_item_project,
        item=WorkItemCreate(title="Add retry to the sync job",
                            repositories=[RepositorySelection(resource_id=name) for name in REPOS]),
    )
    with write_transaction(db_uri=factory_home.db_uri) as session:
        session.get(FactoryWorkItemRow, item.id).branch = BRANCH
        for row in session.exec(select(FactoryWorkItemRepositoryRow).where(
            FactoryWorkItemRepositoryRow.work_item_id == item.id,
        )):
            row.branch_created_at = START
    transport = httpx.ASGITransport(app=create_hook_app(db_uri=factory_home.db_uri))
    async with httpx.AsyncClient(transport=transport, base_url="http://cowork") as client:
        yield WriterWorld(db_uri=factory_home.db_uri, project_id=factory_work_item_project, item_id=item.id,
                          client=client, checkouts=checkouts)


def start_writer(world: WriterWorld) -> str:
    """Launch a Build agent that holds the work item's branch in acme/alpha and acme/beta. Answers its MCP token."""
    return token(launch(world, WRITER, flow_agent="build", hold=True), WRITER)


async def add(world: World | WriterWorld, mcp_token: str, repository: str, reason: str = REASON) -> Reply:
    reply = await tool_call(world, mcp_token, "repository_add", {"repository": repository, "reason": reason})
    assert "error" not in reply, reply
    result = reply["result"]
    return Reply(text=result["content"][0]["text"], refused=result["isError"])


async def refused_without_ask(world: World | WriterWorld, mcp_token: str, repository: str,
                              reason: str = REASON) -> Reply:
    """A call that must be refused before any ask opens. A call that opens one fails the test, not waits for it."""
    call = asyncio.create_task(add(world, mcp_token, repository, reason))
    row = await opened(world, call=call)
    if row is not None:
        call.cancel()
        pytest.fail(f"the call opened ask {row.ask_id}")
    reply = await call
    assert reply.refused, reply.text
    assert asks(world) == []
    return reply


def repositories(world: World | WriterWorld) -> list[str]:
    item = get_work_item(db_uri=world.db_uri, owner_user_id="owner", work_item_id=world.item_id)
    return [repo.repo for repo in item.repositories]


def folders(world: World) -> dict[str, FactoryWorktree]:
    """The reader's folders by repository, those removed included."""
    with read_transaction(db_uri=world.db_uri) as session:
        rows = session.exec(select(FactoryWorktree).where(FactoryWorktree.session_id == SESSION)).all()
        return {row.resource_id: row for row in rows}


async def test_an_unknown_name_is_refused_with_the_projects_names_and_opens_no_ask(world):
    mcp_token = start_reader(world)

    reply = await add(world, mcp_token, "clinet")

    assert reply.refused and reply.text.startswith("invalid_argument"), reply.text
    assert "client" in reply.text and "server" in reply.text
    assert asks(world) == []
    assert repositories(world) == ["acme/server"]


async def test_a_repository_the_work_item_has_is_already_added_with_the_callers_folder(world):
    mcp_token = start_reader(world)

    reply = await add(world, mcp_token, "acme/server")

    assert reply.refused and reply.text.startswith("already_added"), reply.text
    assert folders(world)["server"].path in reply.text
    assert asks(world) == []


async def test_allow_once_adds_the_repository_and_a_reader_folder_that_the_agents_release_removes(world):
    mcp_token = start_reader(world)

    call = asyncio.create_task(add(world, mcp_token, "client"))
    row = await opened(world, call=call)
    assert row is not None and row.kind == "repository_add" and row.answerable_in == ["inbox"]
    await answer(world, row, ALLOW)
    result = (await call).result()

    assert repositories(world) == ["acme/server", "acme/client"]
    added = folders(world)["client"]
    assert result == {"added": True, "repository": "acme/client", "path": added.path, "ref": "main"}
    assert Path(added.path).is_dir() and (Path(added.path) / "README.md").read_text() == "client\n"
    assert git("rev-parse", "HEAD", cwd=Path(added.path)) == git(
        "rev-parse", "main", cwd=Path(added.source_path),
    )
    assert [one.state for one in asks(world)] == ["answered"]

    removed = worktrees.release_worktrees(
        db_uri=world.db_uri, owner_user_id="owner", session_id=SESSION, expected_seq=world.reader_seq,
    )

    assert added.public_id in removed
    assert not Path(added.path).exists()
    assert all(row.removed_at is not None for row in folders(world).values())


async def test_deny_changes_nothing(world):
    mcp_token = start_reader(world)

    call = asyncio.create_task(add(world, mcp_token, "client"))
    row = await opened(world, call=call)
    assert row is not None
    await answer(world, row, DENY)
    reply = await call

    assert reply.refused and reply.text.startswith("ask_denied"), reply.text
    assert repositories(world) == ["acme/server"]
    assert list(folders(world)) == ["server"]


async def test_the_ask_shows_in_the_windows_open_asks_and_takes_only_allow_once_or_deny(world):
    mcp_token = start_reader(world)

    call = asyncio.create_task(add(world, mcp_token, "client"))
    row = await opened(world, call=call)
    assert row is not None

    shown, = [ask for ask in read_factory_state(db_uri=world.db_uri, owner_user_id="owner").open_asks
              if ask.ask_id == row.ask_id]
    assert shown.kind == "repository_add" and shown.answerable_in == ["inbox"]
    assert shown.repository_add is not None
    assert shown.repository_add.model_dump() == {
        "resource_id": "client", "name": "client", "repo": "acme/client", "reason": REASON,
    }
    for body in ({"decision": "allow_once", "note": "Use the v2 client"}, {"decision": "send_back"},
                 {"decision": "deny", "note": "Not this one"}, {"decision": "allow_always"}):
        with pytest.raises(AskError):
            await answer(world, row, body)
        assert [one.state for one in asks(world)] == ["open"]

    await answer(world, row, DENY)
    assert (await call).text.startswith("ask_denied")


async def test_a_writers_allow_once_makes_the_branch_in_the_added_repository_and_holds_its_folder(writer_world):
    world = writer_world
    mcp_token = start_writer(world)

    call = asyncio.create_task(add(world, mcp_token, "gamma"))
    row = await opened(world, call=call)
    assert row is not None and row.kind == "repository_add"
    await answer(world, row, ALLOW)
    result = (await call).result()

    assert repositories(world) == ["acme/alpha", "acme/beta", "acme/gamma"]
    assert result["added"] is True and result["repository"] == "acme/gamma" and result["ref"] == BRANCH
    gamma = world.checkouts["gamma"]
    assert git("branch", "--list", BRANCH, "--format=%(refname:short)", cwd=gamma) == BRANCH
    folder = Path(result["path"])
    assert folder.is_dir() and folder != gamma and (folder / "README.md").read_text() == "gamma\n"
    assert git("symbolic-ref", "--short", "HEAD", cwd=folder) == BRANCH
    assert git("rev-parse", "HEAD", cwd=folder) == git("rev-parse", "main", cwd=gamma)
    with read_transaction(db_uri=world.db_uri) as session:
        row = session.exec(select(FactoryWorktree).where(FactoryWorktree.resource_id == "gamma")).one()
        assert row.path == result["path"] and row.removed_at is None
        tree = session.get(FactoryBranchWorktree, row.id)
        assert tree is not None
        assert (tree.work_item_id, tree.branch, tree.holder_session_id) == (world.item_id, BRANCH, WRITER)
        leases = session.exec(select(FactoryBranchLease).where(FactoryBranchLease.session_id == WRITER)).all()
    gamma_lease, = [lease for lease in leases if lease.worktree_id == row.id]
    assert gamma_lease.position == max(lease.position for lease in leases)
    assert {lease.ask_id for lease in leases} == {f"go-{WRITER}"}
    item = get_work_item(db_uri=world.db_uri, owner_user_id="owner", work_item_id=world.item_id)
    assert all(repo.branch_created_at is not None for repo in item.repositories)


async def test_a_repository_stays_while_its_allow_once_makes_the_branch_there(writer_world, monkeypatch):
    """The person's change in another window can't take it off before the branch is recorded."""
    world = writer_world
    mcp_token = start_writer(world)
    run_git = GitRunner.run
    runs = []

    def watched(self, cwd, *args, **options):
        if args[0] == "update-ref" and not runs:
            runs.append(last_branch_run(work_item_id=world.item_id))
            with pytest.raises(RepositoriesFixed):
                patch_work_item(db_uri=world.db_uri, owner_user_id="owner", work_item_id=world.item_id, patch=(
                    WorkItemPatch(repositories=[RepositorySelection(resource_id=name) for name in REPOS])
                ))
        return run_git(self, cwd, *args, **options)

    monkeypatch.setattr(GitRunner, "run", watched)
    call = asyncio.create_task(add(world, mcp_token, "gamma"))
    row = await opened(world, call=call)
    assert row is not None
    await answer(world, row, ALLOW)

    assert (await call).result()["added"] is True
    assert repositories(world) == ["acme/alpha", "acme/beta", "acme/gamma"]
    run, = runs
    assert run is not None and run.running and run.ask_id == row.ask_id
    assert [(entry.resource_id, entry.phase) for entry in run.repositories] == [("gamma", "making")]
    ended = last_branch_run(work_item_id=world.item_id)
    assert ended is not None and not ended.running and [entry.phase for entry in ended.repositories] == ["done"]


async def test_a_closed_work_item_is_refused_and_opens_no_ask(world):
    mcp_token = start_reader(world)
    with write_transaction(db_uri=world.db_uri) as session:
        session.get(FactoryWorkItemRow, world.item_id).state = "done"

    reply = await refused_without_ask(world, mcp_token, "client")

    assert reply.text.startswith("work_item_closed"), reply.text
    assert repositories(world) == ["acme/server"]


async def test_a_writer_on_a_fix_my_pr_work_item_is_not_allowed_and_opens_no_ask(writer_world):
    world = writer_world
    make_pr_fix(world)
    mcp_token = start_writer(world)

    reply = await refused_without_ask(world, mcp_token, "gamma")

    assert reply.text.startswith("not_allowed: a Fix my PR"), reply.text
    assert repositories(world) == ["acme/alpha", "acme/beta"]


async def test_no_answer_before_the_ask_expires_gives_no_answer_and_adds_nothing(world, monkeypatch):
    # The harness's tool timeout leaves the ask half a second on Codex once the folder's allowance is kept back.
    monkeypatch.setattr(mcp_questions, "ASK_USER_TIMEOUT_SECONDS", repository_asks.FOLDER_ALLOWANCE_SECONDS + 1.5)
    mcp_token = start_reader(world)

    call = asyncio.create_task(add(world, mcp_token, "client"))
    row = await opened(world, call=call)
    assert row is not None
    async with asyncio.timeout(5):
        reply = await call

    assert reply.refused and reply.text.startswith("no_answer"), reply.text
    assert [one.state for one in asks(world)] == ["expired"]
    assert repositories(world) == ["acme/server"]
    assert list(folders(world)) == ["server"]


async def test_a_reason_that_cowork_would_hide_is_an_invalid_argument_and_opens_no_ask(world):
    mcp_token = start_reader(world)

    reply = await refused_without_ask(world, mcp_token, "client", reason="The client logs in with password=hunter2hunter2.")

    assert reply.text.startswith("invalid_argument: the reason"), reply.text
    assert "hunter2" not in reply.text
    assert repositories(world) == ["acme/server"]


async def test_a_build_part_that_holds_no_folder_on_the_work_items_own_branch_is_not_allowed_and_opens_no_ask(
    writer_world,
):
    world = writer_world
    mcp_token = start_writer(world)
    # A Build part holds its part's branch, not the work item's own.
    with write_transaction(db_uri=world.db_uri) as session:
        for tree in session.exec(select(FactoryBranchWorktree).where(FactoryBranchWorktree.holder_session_id == WRITER)):
            tree.branch = f"{BRANCH}-part-1"

    reply = await refused_without_ask(world, mcp_token, "gamma")

    assert reply.text.startswith("not_allowed: you hold no folder on the work item's own branch"), reply.text
    assert repositories(world) == ["acme/alpha", "acme/beta"]
    assert git("branch", "--list", "--format=%(refname:short)", cwd=world.checkouts["gamma"]) == "main"


async def test_a_deadline_already_past_when_the_ask_would_open_gives_no_answer_and_adds_nothing(world, monkeypatch):
    # The harness's tool timeout is no longer than the folder's allowance, so the ask's deadline has passed already.
    monkeypatch.setattr(mcp_questions, "ASK_USER_TIMEOUT_SECONDS", repository_asks.FOLDER_ALLOWANCE_SECONDS)
    mcp_token = start_reader(world)

    reply = await refused_without_ask(world, mcp_token, "client")

    assert reply.text.startswith("no_answer"), reply.text
    assert repositories(world) == ["acme/server"]
    assert list(folders(world)) == ["server"]
