"""The world the ``pr_create_draft`` tests and its both-ways run share: a work item with two repositories on a fake
GitHub, a real Git checkout and bare remote for each, agents that hold its branch, and the MCP and hook routes.

The module imports only what the base commit 09303061e had, where the tool doesn't exist, so both_ways_draft_prs.py
runs it there too. ``tool_module`` finds the tool's module only where it exists.
"""

import asyncio
import importlib
import importlib.util
import json
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType
from uuid import UUID

import httpx
import pytest
from sqlmodel import Session, select

from cowork import capability_tokens
from cowork.capability_tokens import CapabilityRecord, SessionScope
from cowork.coding.integrations import DeveloperIntegrationService, GitPushCredentials
from cowork.coding.project_models import RepositoryResource
from cowork.common.settings.app_settings import get_app_settings
from cowork.db import session as db_session
from cowork.factory import claude_agent_view, events
from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.claude_agent_view import observe_agent_view, record_sidecar_restart
from cowork.factory.claude_hook_adapter import store_hook_with_permissions
from cowork.factory.claude_permission_asks import ClaudePermissions
from cowork.factory.contract import AgentViewPoll, AgentViewRow, AgentViewSession, HostedTabSpawned
from cowork.factory.credentials import MCP_PATH, MCP_TOKEN_HEADER
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event
from cowork.factory.hook_inputs import HOOK_INPUT
from cowork.factory.hooks import ReceivedHook, create_hook_app
from cowork.factory.hosted_tabs import record_spawned
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.mcp_bridge import QUESTION_RECEIPTS_SUPPORTED
from cowork.factory.models import (
    AskRow, FactoryBranchLease, FactoryBranchWorktree, FactoryWorkItemRepositoryRow, FactoryWorkItemRow,
    FactoryWorktree,
)
from cowork.factory.records import confirm_session_worktrees, launch_pick
from cowork.factory.work_item_contracts import ConfirmedWorktree, RepositorySelection, WorkItemCreate
from cowork.factory.work_items import create_work_item, get_work_item, join_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.models.project import Project


def tool_module() -> ModuleType | None:
    """``cowork.factory.draft_prs``, or None at a commit that doesn't have it."""
    if importlib.util.find_spec("cowork.factory.draft_prs") is None:
        return None
    return importlib.import_module("cowork.factory.draft_prs")


FIXTURES = Path(__file__).parent / "fixtures"
#: Claude Code 2.1.337's PermissionRequest for this tool, recorded from a real run with its paths replaced.
RECORDED = json.loads((FIXTURES / "claude_2_1_337_mcp_permission_request.json").read_text())
BRANCH = RECORDED["tool_input"]["head"]
REPOS = ("alpha", "beta")
#: The recorded call's arguments, which every test's call starts from.
CALL = RECORDED["tool_input"]
ALLOW = {"decision": "allow_once", "note": None}
DENY = {"decision": "deny", "note": None}
START = datetime.now(UTC).replace(microsecond=0) - timedelta(hours=1)
BRIDGE = "1" * 32


def git(*args: str, cwd: Path) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


class GitHub:
    """GitHub's repository, PR list and PR create endpoints for ``acme``'s repositories, and a bare remote for each."""

    def __init__(self, root: Path) -> None:
        self.private = {name: False for name in REPOS}
        self.unreadable: set[str] = set()
        self.refused: set[str] = set()
        self.pulls: list[dict] = []
        self.posted: list[tuple[str, dict]] = []
        self.requests: list[tuple[str, str, tuple[str, ...]]] = []
        self.pushes: list[tuple[str, str | None]] = []
        self.remotes = {name: root / f"{name}.git" for name in REPOS}
        for remote in self.remotes.values():
            remote.mkdir(parents=True)
            git("init", "--quiet", "--bare", cwd=remote)

    def integrations(self, scope):
        service = DeveloperIntegrationService(scope, transport=httpx.MockTransport(self.respond))
        service.connections.runtime_fields = lambda provider, name: {"access_token": f"{name}-fixture"}
        service.connections.list = lambda: pytest.fail("pr_create_draft must use the repository's own connection")

        def credentials(project, repository_url, connection_name=None):
            self.pushes.append((repository_url, connection_name))
            return GitPushCredentials(remote_url=str(self.remotes[repository_url.rsplit("/", 1)[-1]]), environment={})

        service.git_push_credentials = credentials
        return service

    def respond(self, request: httpx.Request) -> httpx.Response:
        assert request.url.host == "api.github.com"
        assert request.headers["Authorization"] == "Bearer work-fixture"
        prefix, owner, repo, *path = request.url.path.strip("/").split("/")
        assert (prefix, owner) == ("repos", "acme")
        self.requests.append((request.method, repo, tuple(path)))
        if not path:
            if repo in self.unreadable:
                return httpx.Response(503)
            private = self.private[repo]
            return httpx.Response(200, json={"full_name": f"acme/{repo}", "private": private,
                                             "visibility": "private" if private else "public"})
        assert path == ["pulls"]
        if request.method == "GET":
            assert request.url.params["head"] == f"acme:{BRANCH}"
            state = request.url.params["state"]
            return httpx.Response(200, json=[
                self.payload(pr) for pr in self.pulls if pr["repo"] == repo and (state == "all" or not pr["closed"])
            ])
        body = json.loads(request.content)
        self.posted.append((repo, body))
        if repo in self.refused:
            return httpx.Response(422, json={"message": "Validation Failed"})
        return httpx.Response(201, json=self.payload(self.open(repo=repo, draft=body["draft"])))

    def open(self, *, repo: str, draft: bool = True, closed: bool = False, at: datetime | None = None) -> dict:
        pr = {"repo": repo, "number": 100 + len(self.pulls), "draft": draft, "closed": closed,
              "at": at or datetime.now(UTC)}
        self.pulls.append(pr)
        return pr

    @staticmethod
    def payload(pr: dict) -> dict:
        at = pr["at"].isoformat()
        return {
            "number": pr["number"], "html_url": f"https://github.com/acme/{pr['repo']}/pull/{pr['number']}",
            "head": {"repo": {"full_name": f"acme/{pr['repo']}"}, "ref": BRANCH, "sha": "a" * 40},
            "state": "closed" if pr["closed"] else "open", "draft": pr["draft"], "created_at": at, "updated_at": at,
            "closed_at": at if pr["closed"] else None, "merged_at": None,
        }

    def tip(self, repo: str) -> str | None:
        found = subprocess.run(["git", "rev-parse", "--verify", "--quiet", f"refs/heads/{BRANCH}"],
                               cwd=self.remotes[repo], capture_output=True, text=True)
        return found.stdout.strip() or None


@dataclass
class World:
    db_uri: str
    project_id: str
    item_id: str
    github: GitHub
    checkouts: dict[str, Path]
    client: httpx.AsyncClient

    def scope(self, *, flow_agent="build", harness="codex_engine", launch_seq=None) -> SessionScope:
        return SessionScope(db_uri=self.db_uri, user_id="owner", project_id=self.project_id,
                            work_item_id=self.item_id, harness=harness, flow_agent=flow_agent,
                            launch_mode="own_login" if harness == "claude_code" else None, launch_seq=launch_seq)


@pytest.fixture
async def world(factory_home, factory_work_item_project, add_work_item_project_resources, monkeypatch, tmp_path):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "owner")
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.setattr(capability_tokens, "_records", {})
    monkeypatch.setattr(claude_agent_view, "_trackers", {})
    get_app_settings.cache_clear()
    run_factory_migrations(db_uri=factory_home.db_uri)
    record_sidecar_restart(db_uri=factory_home.db_uri, now=START - timedelta(hours=1))
    for name in REPOS:
        add_work_item_project_resources(RepositoryResource(
            id=name, name=name, source_url=f"https://github.com/acme/{name}.git", default_branch="main",
            connector_name="work",
        ))
    with Session(db_session.get_engine(factory_home.db_uri)) as session:
        project = session.get(Project, UUID(factory_work_item_project))
        project.code_connections = [{"provider": "github", "name": "work"}]
        session.commit()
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
    checkouts = {}
    for name in REPOS:
        checkout = tmp_path / "checkouts" / name
        checkout.mkdir(parents=True)
        git("init", "--quiet", "--initial-branch=main", cwd=checkout)
        git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.com", "commit", "--quiet",
            "--allow-empty", "-m", "base", cwd=checkout)
        git("checkout", "--quiet", "-b", BRANCH, cwd=checkout)
        git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.com", "commit", "--quiet",
            "--allow-empty", "-m", f"Retry the sync job in {name}", cwd=checkout)
        checkouts[name] = checkout
    github = GitHub(tmp_path / "remotes")
    if (module := tool_module()) is not None:
        monkeypatch.setattr(module, "DeveloperIntegrationService", github.integrations)
    transport = httpx.ASGITransport(app=create_hook_app(db_uri=factory_home.db_uri))
    async with httpx.AsyncClient(transport=transport, base_url="http://cowork") as client:
        yield World(db_uri=factory_home.db_uri, project_id=factory_work_item_project, item_id=item.id,
                    github=github, checkouts=checkouts, client=client)


def launch(world: World, session_id: str, *, flow_agent="build", harness="codex_engine", hold=True) -> SessionScope:
    """Start ``session_id`` on the work item, holding its branch in both repositories unless ``hold`` is false."""
    join_work_item(db_uri=world.db_uri, owner_user_id="owner", work_item_id=world.item_id, session_id=session_id)
    pick = events.HarnessPick(harness=harness, mode="manual",
                              launch_mode="own_login" if harness == "claude_code" else None)
    seq = append_event(db_uri=world.db_uri, event=events.SessionLaunching(
        user_id="owner", project_id=world.project_id, session_id=session_id, work_item_id=world.item_id,
        harness=harness, source="launcher", at=START, data=events.SessionLaunchingData(
            name=session_id, mode="manual", flow_agent=flow_agent, started_by="user",
            launch_mode="own_login" if harness == "claude_code" else None,
            harness_version="2.1.337" if harness == "claude_code" else None, launch=launch_pick(launched=pick),
        ),
    )).row.seq
    if harness == "claude_code":
        record_spawned(db_uri=world.db_uri, session_id=session_id, expected_seq=seq, spawned=HostedTabSpawned(
            harness_session_id=RECORDED["session_id"], pid=4242, cwd="/project", worktree=None, extra_dirs=[],
            resume_effort=None, permission_pick=None, cowork_tools="flags",
        ))
    if hold:
        hold_branch(world, session_id)
    return world.scope(flow_agent=flow_agent, harness=harness, launch_seq=seq)


def hold_branch(world: World, session_id: str) -> None:
    """Give ``session_id`` the branch's folder in each repository, as a go's handover does."""
    with write_transaction(db_uri=world.db_uri) as db:
        for position, name in enumerate(REPOS):
            tree = db.exec(select(FactoryBranchWorktree).where(
                FactoryBranchWorktree.work_item_id == world.item_id, FactoryBranchWorktree.resource_id == name,
            )).first()
            if tree is None:
                folder = FactoryWorktree(
                    owner_user_id="owner", session_id=session_id, work_item_id=world.item_id, position=position,
                    kind="worktree", resource_id=name, source_path=str(world.checkouts[name]),
                    path=str(world.checkouts[name]), commit=None, created_at=START,
                )
                db.add(folder)
                db.flush()
                tree = FactoryBranchWorktree(worktree_id=folder.id, work_item_id=world.item_id, resource_id=name,
                                             branch=BRANCH)
            tree.holder_session_id = session_id
            db.add(tree)
            db.flush()
            db.add(FactoryBranchLease(session_id=session_id, worktree_id=tree.worktree_id, ask_id=f"go-{session_id}",
                                      opened_seq=1, position=position, acquired_at=START))
        confirm_session_worktrees(
            session=db, owner_user_id="owner", project_id=world.project_id, work_item_id=world.item_id,
            session_id=session_id, assignments=[
                ConfirmedWorktree(repo=f"acme/{name}", branch=BRANCH, confirmed_at=START) for name in REPOS
            ],
        )


def token(scope: SessionScope, session_id: str) -> str:
    return capability_tokens.mint(purpose="mcp", session_id=session_id, scope=scope)


async def call(world: World, mcp_token: str, *, request_id: int | None = None, **arguments):
    headers = {MCP_TOKEN_HEADER: mcp_token, QUESTION_RECEIPTS_SUPPORTED: "1"}
    if request_id is not None:
        headers["X-Cowork-MCP-Client"] = BRIDGE
    response = await world.client.post(MCP_PATH, headers=headers, json={
        "jsonrpc": "2.0", "id": request_id or 1, "method": "tools/call",
        "params": {"name": "pr_create_draft", "arguments": {**CALL, **arguments}},
    })
    response.raise_for_status()
    reply = response.json()
    if "error" in reply:
        # A commit without the tool answers a JSON-RPC error.
        return f"error: {reply['error']['message']}"
    result = reply["result"]
    text = result["content"][0]["text"]
    return text if result["isError"] else json.loads(text)


def asks(world: World) -> list[AskRow]:
    with read_transaction(db_uri=world.db_uri) as db:
        return list(db.exec(select(AskRow).order_by(AskRow.opened_seq)).all())


async def opened(world: World, *, count: int = 1, call: asyncio.Task | None = None) -> AskRow | None:
    """The newest open ask, once ``count`` asks are open, or None when ``call`` ends first."""
    async with asyncio.timeout(5):
        while True:
            rows = [row for row in await asyncio.to_thread(asks, world) if row.state == "open"]
            if len(rows) == count:
                return rows[-1]
            if call is not None and call.done():
                return None
            await asyncio.sleep(0.01)


async def answer(world: World, row: AskRow, body: dict):
    broker = get_ask_broker(db_uri=world.db_uri)
    return await asyncio.to_thread(broker.answer, ask_id=row.ask_id, body=body, owner_for_mcp=lambda: "owner")


def prs(world: World) -> list[tuple[str, int, str]]:
    item = get_work_item(db_uri=world.db_uri, owner_user_id="owner", work_item_id=world.item_id)
    return [(pr.repo, pr.number, pr.state) for pr in item.prs]


def posts(world: World) -> list[str]:
    return [repo for repo, _ in world.github.posted]


def short_deadline(monkeypatch) -> None:
    """The call's ask closes unanswered about half a second after it opens."""
    if (module := tool_module()) is not None:
        monkeypatch.setattr(module, "ASK_USER_TIMEOUT_SECONDS", 1.5)



def hook(world: World, scope: SessionScope, session_id: str, seconds: float, payload: dict):
    capability = CapabilityRecord(purpose="hooks", session_id=session_id, scope=scope)
    return store_hook_with_permissions(ReceivedHook(
        capability=capability, received_at=START + timedelta(seconds=seconds), payload=HOOK_INPUT.validate_python(payload),
    ), permissions=ClaudePermissions(world.db_uri))


def permission_request(world: World, scope: SessionScope, session_id: str, seconds: float, **fields):
    return hook(world, scope, session_id, seconds, {**RECORDED, **fields})


def agent_list(world: World, scope: SessionScope, session_id: str, seconds: float, status: str) -> None:
    at = START + timedelta(seconds=seconds)
    row = AgentViewRow(status=status, waiting_for="permission prompt" if status == "waiting" else None)
    observe_agent_view(db_uri=world.db_uri, now=at, poll=AgentViewPoll(polled_at=at, sessions=[
        AgentViewSession(session_id=session_id, launch_seq=scope.launch_seq, pid=4242, spawned_at=START, row=row),
    ]))
