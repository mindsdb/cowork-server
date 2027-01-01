"""The world the ``pr_create_draft`` tests and its both-ways run share: a work item with two repositories on a fake
GitHub, a real Git checkout and bare remote for each, agents that hold its branch, and the MCP and hook routes.

The module imports only what the base commit 4bc96d13e had, where the tool doesn't exist, so both_ways_draft_prs.py
runs it there too. ``tool_module`` finds the tool's module only where it exists, and the tool's types are imported
for annotations alone.
"""

import asyncio
import importlib
import importlib.util
import itertools
import json
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING
from uuid import UUID

import httpx
import pytest
from pydantic import BaseModel, JsonValue
from sqlmodel import Session, select

from cowork import capability_tokens
from cowork.capability_tokens import CapabilityRecord, SessionScope
from cowork.coding.integrations import DeveloperIntegrationService, GitPushCredentials
from cowork.coding.project_models import RepositoryResource
from cowork.common.settings.app_settings import get_app_settings
from cowork.db import session as db_session
from cowork.factory import claude_agent_view, events, mcp_questions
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
    AskRow, ClaudeManagedSettings, FactoryBranchLease, FactoryBranchWorktree, FactoryWorkItemRepositoryRow,
    FactoryWorkItemRow, FactoryWorktree,
)
from cowork.factory.records import confirm_session_worktrees, launch_pick
from cowork.factory.work_item_contracts import ConfirmedWorktree, RepositorySelection, SourceLink, WorkItemCreate
from cowork.factory.work_items import create_work_item, get_work_item, join_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.models.project import Project
from cowork.models.project_repository import ProjectRepository as ProjectRepositoryRow
from cowork.schemas.connectors import ConnectionSummaryResponse

if TYPE_CHECKING:
    from cowork.factory.draft_prs import DraftPrResult


def tool_module() -> ModuleType | None:
    """``cowork.factory.draft_prs``, or None at a commit that doesn't have it."""
    if importlib.util.find_spec("cowork.factory.draft_prs") is None:
        return None
    return importlib.import_module("cowork.factory.draft_prs")


FIXTURES = Path(__file__).parent / "fixtures"
#: Claude Code 2.1.337's PermissionRequest for this tool. Its fields are the ones that version sends. Its paths
#: (transcript_path and cwd) and every tool_input value (repo, head, base, title, body and merge_after) replace the
#: recorded run's, so the hook names this world's repository and branch.
RECORDED = json.loads((FIXTURES / "claude_2_1_337_mcp_permission_request.json").read_text())
BRANCH = RECORDED["tool_input"]["head"]
REPOS = ("alpha", "beta")
#: The recorded call's arguments, which every test's call starts from.
CALL = RECORDED["tool_input"]
#: The fields every invalid-input refusal lists, whether the hook or the tool refuses the call.
TAKES = " pr_create_draft takes repo, head, base, title, body, merge_after (optional) and test_result (optional)."
START = datetime.now(UTC).replace(microsecond=0) - timedelta(hours=1)
#: The MCP bridge's identity, which it sends with every request.
BRIDGE = "1" * 32
#: A request id for each call that names none, as the bridge's client numbers its requests.
_REQUEST_IDS = itertools.count(1000)


def git(*args: str, cwd: Path) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


@dataclass(frozen=True)
class FakePr:
    """A PR on the fake GitHub, from ``BRANCH`` in its own repository into ``base``."""

    repo: str
    number: int
    draft: bool
    closed: bool
    at: datetime
    base: str = "main"


@dataclass(frozen=True)
class GitHubRequest:
    """One call to the fake GitHub's API: its method, the repository and the path inside it."""

    method: str
    repo: str
    path: tuple[str, ...]


@dataclass(frozen=True)
class Posted:
    """One draft PR the tool asked GitHub to open: the repository and the POST's fields as GitHub got them. A field
    the POST adds or leaves out fails the fake GitHub's call."""

    repo: str
    title: str
    body: str
    head: str
    base: str
    draft: bool


@dataclass(frozen=True)
class Push:
    """One Git push attempt, excluding the reads before an ask: the repository's URL and the connection it named."""

    url: str
    connection: str | None


@dataclass(frozen=True, order=True)
class LinkedPr:
    """One of the work item's PRs as the work item lists it: how it joined, the session it joined under, and the
    PRs that merge before it."""

    repo: str
    number: int
    state: str
    linked_by: str
    session_id: str
    merge_after: tuple[str, ...] = ()


@dataclass(frozen=True)
class Refused:
    """A call's answer when it returns no PR: the tool's refusal, or ``error: <message>`` for the JSON-RPC error that
    a commit without the tool answers."""

    text: str


class GitHub:
    """GitHub's repository, PR list and PR create endpoints for ``acme``'s repositories, and a bare remote for each."""

    def __init__(self, root: Path) -> None:
        self.private = {name: False for name in REPOS}
        self.api_token = "work-fixture"
        self.api_base = "https://api.github.com"
        self.unreadable: set[str] = set()
        #: GitHub's reason for refusing a new PR, by repository.
        self.refused: dict[str, str] = {}
        #: The status and message GitHub refuses a new PR's credential with, by repository.
        self.denied: dict[str, tuple[int, str]] = {}
        #: The status and message GitHub refuses the branch's PR list with, by repository.
        self.denied_reads: dict[str, tuple[int, str]] = {}
        #: The status and message GitHub answers a repository's own read with, by repository.
        self.repository_refused: dict[str, tuple[int, str]] = {}
        #: GitHub's ``permissions.push`` in a repository's read, by repository; a repository not here answers none.
        self.can_push: dict[str, bool] = {}
        #: The saved fields of each named connection, or None for one gone from Connect Apps and Data. A name not here
        #: holds a fixture token for github.com.
        self.stored: dict[str, dict[str, JsonValue] | None] = {}
        #: The user's GitHub connections in Connect Apps and Data, which only a repository on another host reads. None
        #: fails the read.
        self.accounts: list[str] | None = None
        #: The time GitHub gives the PRs it opens, when its clock runs behind the sidecar's; None for now.
        self.opens_at: datetime | None = None
        #: Runs once when the next PR create call arrives, as another caller's work that lands first.
        self.before_post: Callable[[], object] | None = None
        self.pulls: list[FakePr] = []
        self.posted: list[Posted] = []
        self.requests: list[GitHubRequest] = []
        self.pushes: list[Push] = []
        self.destinations: dict[str, Push] = {}
        self.remotes = {name: root / f"{name}.git" for name in REPOS}
        for remote in self.remotes.values():
            remote.mkdir(parents=True)
            git("init", "--quiet", "--bare", cwd=remote)
        #: Where each repository's push goes: its bare remote, unless a test points it at a remote of its own.
        self.push_urls = {name: str(remote) for name, remote in self.remotes.items()}

    def integrations(self, scope):
        service = DeveloperIntegrationService(scope, transport=httpx.MockTransport(self.respond))
        service.connections.runtime_fields = lambda provider, name: self.stored.get(
            name, {"access_token": f"{name}-fixture"},
        )

        def accounts() -> list[ConnectionSummaryResponse]:
            if self.accounts is None:
                pytest.fail("pr_create_draft must use the repository's own connection")
            return [ConnectionSummaryResponse(engine="github", name=name) for name in self.accounts]

        service.connections.list = accounts
        connection_credentials = service.git_push_credentials

        def credentials(project, repository_url, connection_name=None):
            remote = self.push_urls[repository_url.rsplit("/", 1)[-1]]
            self.destinations[remote] = Push(url=repository_url, connection=connection_name)
            # The connection's own Git environment, which holds its fixture token, on a push to the test's remote.
            environment = connection_credentials(project, repository_url, connection_name).environment
            return GitPushCredentials(remote_url=remote, environment=environment)

        service.git_push_credentials = credentials
        return service

    def respond(self, request: httpx.Request) -> httpx.Response:
        assert str(request.url).startswith(f"{self.api_base}/repos/")
        assert request.headers["Authorization"] == f"Bearer {self.api_token}"
        prefix, owner, repo, *path = request.url.path.removeprefix(httpx.URL(self.api_base).path).strip("/").split("/")
        assert (prefix, owner) == ("repos", "acme")
        self.requests.append(GitHubRequest(method=request.method, repo=repo, path=tuple(path)))
        if not path:
            if repo in self.unreadable:
                return httpx.Response(503)
            if repo in self.repository_refused:
                status, message = self.repository_refused[repo]
                return httpx.Response(status, json={"message": message, "status": str(status)})
            private = self.private[repo]
            payload: dict[str, JsonValue] = {"full_name": f"acme/{repo}", "private": private,
                                             "visibility": "private" if private else "public"}
            if repo in self.can_push:
                payload["permissions"] = {"admin": False, "push": self.can_push[repo], "pull": True}
            return httpx.Response(200, json=payload)
        assert path == ["pulls"]
        if request.method == "GET":
            assert request.url.params["head"] == f"acme:{BRANCH}"
            if repo in self.denied_reads:
                status, message = self.denied_reads[repo]
                return httpx.Response(status, json={"message": message, "status": str(status)})
            state = request.url.params["state"]
            return httpx.Response(200, json=[
                self.payload(pr) for pr in self.pulls if pr.repo == repo and (state == "all" or not pr.closed)
            ])
        if repo in self.denied:
            status, message = self.denied[repo]
            return httpx.Response(status, json={"message": message, "status": str(status)})
        posted = Posted(repo=repo, **json.loads(request.content))
        self.posted.append(posted)
        if self.before_post is not None:
            landed, self.before_post = self.before_post, None
            landed()
        reason = self.refused.get(repo)
        if any(pr.repo == repo and pr.base == posted.base and not pr.closed for pr in self.pulls):
            # GitHub allows one open PR per head and base.
            reason = f"A pull request already exists for acme:{posted.head}."
        if reason is not None:
            return httpx.Response(422, json={
                "message": "Validation Failed",
                "errors": [{"resource": "PullRequest", "code": "custom", "message": reason}],
                "documentation_url": "https://docs.github.com/rest/pulls/pulls#create-a-pull-request", "status": "422",
            })
        return httpx.Response(201, json=self.payload(self.open(repo=repo, draft=posted.draft, at=self.opens_at)))

    def open(self, *, repo: str, draft: bool = True, closed: bool = False, at: datetime | None = None) -> FakePr:
        pr = FakePr(repo=repo, number=100 + len(self.pulls), draft=draft, closed=closed, at=at or datetime.now(UTC))
        self.pulls.append(pr)
        return pr

    def close(self, repo: str, number: int) -> None:
        """Close the PR, as its author does on GitHub."""
        index, = (index for index, pr in enumerate(self.pulls) if (pr.repo, pr.number) == (repo, number))
        self.pulls[index] = replace(self.pulls[index], closed=True)

    def refs(self, repo: str) -> list[str]:
        """Every ref on the repository's remote."""
        return git("for-each-ref", "--format=%(refname)", cwd=self.remotes[repo]).splitlines()

    @staticmethod
    def payload(pr: FakePr) -> dict[str, JsonValue]:
        """The PR as GitHub's REST API answers it."""
        at = pr.at.isoformat()
        return {
            "number": pr.number, "html_url": f"https://github.com/acme/{pr.repo}/pull/{pr.number}",
            "head": {"repo": {"full_name": f"acme/{pr.repo}"}, "ref": BRANCH, "sha": "a" * 40},
            "state": "closed" if pr.closed else "open", "draft": pr.draft, "created_at": at, "updated_at": at,
            "closed_at": at if pr.closed else None, "merged_at": None,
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
    #: How many sessions ``launch`` started, so each starts a moment after the one before, as agents do.
    launched: int = 0
    #: How many ``pr_create_draft`` calls ``call`` sent.
    calls: int = 0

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

        class RecordingGit(module.GitRunner):
            def run(self, folder, *args, **kwargs):
                if "push" in args:
                    github.pushes.append(github.destinations[args[-2]])
                return super().run(folder, *args, **kwargs)

        monkeypatch.setattr(module, "GitRunner", RecordingGit)
    transport = httpx.ASGITransport(app=create_hook_app(db_uri=factory_home.db_uri))
    async with httpx.AsyncClient(transport=transport, base_url="http://cowork") as client:
        yield World(db_uri=factory_home.db_uri, project_id=factory_work_item_project, item_id=item.id,
                    github=github, checkouts=checkouts, client=client)


def set_connections(world: World, *names: str, alpha: str | None = None) -> None:
    """Give the Project these GitHub connections, and bind its repository ``alpha`` to ``alpha``, or to none."""
    with Session(db_session.get_engine(world.db_uri)) as session:
        project = session.get(Project, UUID(world.project_id))
        project.code_connections = [{"provider": "github", "name": name} for name in names]
        row = session.exec(select(ProjectRepositoryRow).where(
            ProjectRepositoryRow.project_id == project.id, ProjectRepositoryRow.resource_id == "alpha",
        )).one()
        row.resource = {**row.resource, "connector_name": alpha}
        session.commit()


def move_repository(world: World, name: str, source_url: str) -> None:
    """Point the Project's repository ``name`` at ``source_url``, such as a host that isn't GitHub."""
    with Session(db_session.get_engine(world.db_uri)) as session:
        row = session.exec(select(ProjectRepositoryRow).where(
            ProjectRepositoryRow.project_id == UUID(world.project_id), ProjectRepositoryRow.resource_id == name,
        )).one()
        row.resource = {**row.resource, "source_url": source_url}
        session.commit()


def make_pr_fix(world: World) -> None:
    """Turn the work item into Fix my PR on acme/alpha#100, the user's own PR."""
    source = SourceLink(provider="github", ref="acme/alpha#100", url="https://github.com/acme/alpha/pull/100",
                        kind="pull_request")
    with write_transaction(db_uri=world.db_uri) as db:
        row = db.get(FactoryWorkItemRow, world.item_id)
        row.work_kind, row.sources = "pr_fix", [source.model_dump(mode="json")]


def managed_settings(world: World, scope: SessionScope, session_id: str, *, settings: dict[str, bool],
                     truncated: bool = False) -> None:
    """Record the managed settings report of ``session_id``'s launch, as Claude Code's telemetry sends it."""
    with write_transaction(db_uri=world.db_uri) as db:
        db.add(ClaudeManagedSettings(session_id=session_id, launch_seq=scope.launch_seq, at=START, settings=settings,
                                     settings_truncated=truncated))


def launch(world: World, session_id: str, *, flow_agent="build", harness="codex_engine", hold=True,
           harness_version: str | None = None) -> SessionScope:
    """Start ``session_id`` on the work item, holding its branch in both repositories unless ``hold`` is false. Each
    launch starts a millisecond after the one before, all within a second of ``START``. A Claude Code launch records
    version 2.1.337 unless ``harness_version`` names another, and a Codex one records ``harness_version`` alone."""
    join_work_item(db_uri=world.db_uri, owner_user_id="owner", work_item_id=world.item_id, session_id=session_id)
    pick = events.HarnessPick(harness=harness, mode="manual",
                              launch_mode="own_login" if harness == "claude_code" else None)
    started = START + timedelta(milliseconds=world.launched)
    world.launched += 1
    seq = append_event(db_uri=world.db_uri, event=events.SessionLaunching(
        user_id="owner", project_id=world.project_id, session_id=session_id, work_item_id=world.item_id,
        harness=harness, source="launcher", at=started, data=events.SessionLaunchingData(
            name=session_id, mode="manual", flow_agent=flow_agent, started_by="user",
            launch_mode="own_login" if harness == "claude_code" else None,
            harness_version=harness_version or ("2.1.337" if harness == "claude_code" else None),
            launch=launch_pick(launched=pick),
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


async def tool_call(
    world: World, mcp_token: str, name: str, arguments: dict[str, JsonValue], *, request_id: int | None = None,
    started_at: float | None = None,
) -> dict[str, JsonValue]:
    """One tool call through the MCP route, as the bridge sends it: with its identity, and with ``started_at`` as the
    time the bridge took the call when it's given. Returns the JSON-RPC reply."""
    headers = {MCP_TOKEN_HEADER: mcp_token, QUESTION_RECEIPTS_SUPPORTED: "1", "X-Cowork-MCP-Client": BRIDGE}
    if started_at is not None:
        headers["X-Cowork-MCP-Started-At"] = f"{started_at:.6f}"
    response = await world.client.post(MCP_PATH, headers=headers, json={
        "jsonrpc": "2.0", "id": request_id if request_id is not None else next(_REQUEST_IDS), "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    })
    response.raise_for_status()
    return response.json()


async def call(
    world: World, mcp_token: str, *, request_id: int | None = None, started_at: float | None = None,
    leave_out: tuple[str, ...] = (), **arguments,
) -> "DraftPrResult | Refused":
    """One ``pr_create_draft`` call through the MCP route (``tool_call``). ``leave_out`` names the arguments the model
    left out of its call."""
    world.calls += 1
    sent = {name: value for name, value in {**CALL, **arguments}.items() if name not in leave_out}
    reply = await tool_call(world, mcp_token, "pr_create_draft", sent, request_id=request_id, started_at=started_at)
    if "error" in reply:
        # A commit without the tool answers a JSON-RPC error.
        return Refused(f"error: {reply['error']['message']}")
    result = reply["result"]
    text = result["content"][0]["text"]
    if result["isError"]:
        return Refused(text)
    module = tool_module()
    assert module is not None, f"a commit without the tool answered {text!r}"
    return module.DraftPrResult.model_validate_json(text)


def asks(world: World) -> list[AskRow]:
    with read_transaction(db_uri=world.db_uri) as db:
        return list(db.exec(select(AskRow).order_by(AskRow.opened_seq)).all())


async def opened(world: World, *, count: int = 1, call: asyncio.Task | None = None) -> AskRow | None:
    """The newest open ask, once ``count`` asks are open, or None when ``call`` ends first. It returns as soon as the
    ask opens; the 30 s cap only bounds a failure, since a call's checks can pass 5 s on a loaded runner."""
    async with asyncio.timeout(30):
        while True:
            rows = [row for row in await asyncio.to_thread(asks, world) if row.state == "open"]
            if len(rows) == count:
                return rows[-1]
            if call is not None and call.done():
                return None
            await asyncio.sleep(0.01)


async def answer(world: World, row: AskRow, body: BaseModel | dict[str, JsonValue]):
    """The window's answer to ``row``: a model the card sends, or raw JSON for a body the route must refuse."""
    sent = body.model_dump(mode="json") if isinstance(body, BaseModel) else body
    broker = get_ask_broker(db_uri=world.db_uri)
    return await asyncio.to_thread(broker.answer, ask_id=row.ask_id, body=sent, owner_for_mcp=lambda: "owner")


def prs(world: World) -> list[LinkedPr]:
    item = get_work_item(db_uri=world.db_uri, owner_user_id="owner", work_item_id=world.item_id)
    return [LinkedPr(repo=pr.repo, number=pr.number, state=pr.state, linked_by=pr.linked_by, session_id=pr.session_id,
                     merge_after=tuple(pr.merge_after)) for pr in item.prs]


def posts(world: World) -> list[str]:
    return [post.repo for post in world.github.posted]


def short_deadline(monkeypatch) -> None:
    """The harness's tool timeout is the push allowance and a second and a half, so the call's ask closes unanswered
    about a second after it opens: half a second on Codex, which keeps one more second back, and a second and a half
    on Claude Code."""
    if (module := tool_module()) is not None:
        monkeypatch.setattr(mcp_questions, "ASK_USER_TIMEOUT_SECONDS", module.PUSH_ALLOWANCE_SECONDS + 1.5)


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
