"""Real runs of the Start that makes a work item's branch, both ways, through the routes desktop and an agent call.

A cell (``CELLS``) is one work item in a Project of its own, and the clicks, tool calls and remote failures it meets in
order. Each request is a ``Step``: what it answered, the repositories Git ran in and fetched, how often it asked each
remote, the repositories that hold the work item's branch, the work item's own list, and whether the next agent's go is
recorded and its ask still open. The groups cross the ways to reach a Start on an empty repository list (Plan's
sign-off, a to-do's Start, Build's start by hand and Auto's offer) with the repositories the Project has, and then take
the first agent of a to-do of each kind, the remotes that fail, a repository taken off, the repositories Plan and the
coordinator pick, one that a running agent asks for, two repositories on one checkout, a retired or taken branch, Fix
my PR and a General work item.

A repository is a clone of a bare remote on disk (``Repository``). A remote fails as a real one does: its folder is
gone, its base branch is gone, or its ``upload-pack`` waits, hangs or refuses a call, or stands for one host that every
repository shares. Nothing here uses a network, and only Fix my PR's read of GitHub is replaced. The Git runner is
wrapped to list the commands it ran, and to end the one that hangs after a second rather than the branch step's own
timeout.

The module imports only what 22c9d7560 had. test_branch_start_both_ways.py runs it at the head and compares each cell
with fixtures/branch_start_both_ways_22c9d7560.json, which the same module captured in an export of 22c9d7560: run
there as a test file, with BRANCH_START_BOTH_WAYS_CAPTURE naming the fixture's path and BRANCH_START_BOTH_WAYS_COMMIT
the full commit, ``test_capture_cells`` runs every batch of cells, each in a store of its own, and writes the fixture
once all of them ran. With BRANCH_START_BOTH_WAYS_TIMES naming a file, ``test_time_the_branch_step`` adds a line there
for each count of repositories: the seconds one Start took while every remote waited a second at each call.
``test_time_a_dead_remote`` adds the seconds of a check and a Start with one dead remote among three. No fixture holds a
time.
"""

import asyncio
import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from itertools import batched
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, NamedTuple
from uuid import UUID, uuid4

import httpx
import pytest
from pydantic import BaseModel, ConfigDict
from sqlmodel import Session, select

import cowork
from cowork import capability_tokens
from cowork.coding.project_models import RepositoryResource
from cowork.coding.workspace import GitRunner
from cowork.db import session as db_session
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.factory import start_box
from cowork.factory.contract import (
    FACTORY_COORDINATOR_PATH, FACTORY_WORK_ITEMS_PATH, HOSTED_TAB_PATH, LAUNCH_SEQ_HEADER, SESSION_END_PATH,
)
from cowork.factory.hooks import create_hook_app
from cowork.factory.kind_pick_contract import FACTORY_KIND_OF_WORK_PATH
from cowork.factory.models import AskRow
from cowork.factory.pr_fix_start import PrFixTarget
from cowork.factory.work_item_contracts import FLOW_AGENT_LABELS, FlowAgent, WorkItem, WorkItemMode, WorkKind
from cowork.factory.work_items import get_work_item
from cowork.factory.write_path import read_transaction
from cowork.models.project import Project
from cowork.services.project_repositories import ProjectRepositoryService
from cowork.services.projects import ProjectService
from tests.factory import test_start_box
from tests.factory.draft_pr_world import tool_call
from tests.factory.test_factory_mcp import library_call
from tests.factory.test_launch_go import BEARER, DESKTOP, OWNER, WINDOW, check
from tests.factory.test_start_box import PICK, START
from tests.factory.test_work_item_lifecycle import sweep_after_the_toast

api = test_start_box.api

#: The capture's settings: the fixture's path, and the commit the run is at.
CAPTURE_PATH_VAR = "BRANCH_START_BOTH_WAYS_CAPTURE"
CAPTURE_COMMIT_VAR = "BRANCH_START_BOTH_WAYS_COMMIT"
#: The file ``test_time_the_branch_step`` adds its lines to.
TIMES_PATH_VAR = "BRANCH_START_BOTH_WAYS_TIMES"

STATE_PATH = "/api/v1/factory/state"
WORKTREES_PATH = "/api/v1/factory/worktrees"
#: The name every Start sends, as the card's name field does.
BRANCH = "jdoe/retry-the-sync-job"
OTHER_BRANCH = "jdoe/retry-the-sync-job-2"
#: Fix my PR's branch: the PR's head.
PR_BRANCH = "fix/login"
PR_URL = "https://github.com/example/alpha/pull/4"
BASE_BRANCH = "staging"
#: The environment desktop main sends: Git answers in English, and reads no settings of this computer's user.
ENVIRONMENT = {"LC_ALL": "C", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
DRAFT = "Add retries to the sync job, with a test for each failure"
#: Plan runs on Claude through MindsHub. Build can carry that pick even with a Codex engine row.
MINDSHUB_PICK = {**PICK, "launch_mode": "mindshub"}
ENGINE_ROW = {"harness": "codex_engine", "model": None, "effort": None, "ultracode": False, "mode": "manual"}
#: How long a remote that hangs holds a call, and when the wrapped runner ends that call.
HANG_SECONDS = 5
HANG_TIMEOUT_SECONDS = 1
#: How long one host that serves every repository holds each call, which outlasts the wait before the branch step's
#: second ask of a remote that refused.
HOST_SECONDS = 3
#: What a remote that refuses says: a dropped connection, a single sign-on refusal with the link that lifts it, and
#: Git's own words for a remote whose URL holds an access token.
DROPPED = "Connection closed by remote host"
SIGN_ON = (
    "ERROR: The 'example' organization has enabled or enforced SAML SSO.\nTo access this repository, visit "
    "https://github.com/orgs/example/sso?authorization_request=AB12CD34EF56 and try again."
)
URL_TOKEN = "hunter2-secret"
TOKEN_IN_URL = f"fatal: could not read Password for 'https://{URL_TOKEN}@github.com': terminal prompts disabled"

#: The Project's repositories a cell names, in order. The sixteen are the most any cell uses.
NAMES = ("alpha", "beta", "gamma", "delta", *(f"repo-{number:02d}" for number in range(5, 17)))

#: Where a branch stands: at the remote's newest base, at the base as the checkout last saw it, at the PR's head, at
#: the commits the work item's own branch had, or somewhere else.
Tip = Literal["base", "stale base", "pr head", "its own commits", "elsewhere"]


def git(repo: Path, *args: str) -> str:
    env = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}
    return subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false", *args],
        cwd=repo, check=True, capture_output=True, text=True, env={**env, **ENVIRONMENT},
    ).stdout.strip()


class Step(BaseModel):
    """One request of a cell, what it answered, and where the work item stands after it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    does: str
    #: The route's status and the body's code, or a tool's ``ok`` or its refusal's code.
    answer: str
    #: The state the answer gives each repository it names. ``failed`` for one that Git failed in.
    repositories: dict[str, str] = {}
    #: A refusal's words, whole and on one line each, with this run's paths and Git's command line left out.
    words: list[str] = []
    #: The repositories Git ran in during the request, and the ones it fetched from their remote.
    git_in: list[str] = []
    fetched: list[str] = []
    #: How often Git asked each repository's remote, with ``ls-remote`` or ``fetch``.
    remote_calls: dict[str, int] = {}
    #: The repositories that hold the work item's branch after the request, and where it stands in each.
    branches: dict[str, Tip] = {}
    #: The work item's own list.
    held: list[str] = []
    #: Whether the go of the agent the Start is for is recorded, and whether its ask is open. None before it opened.
    go: bool | None = None
    ask_open: bool | None = None

    @property
    def passed(self) -> bool:
        """Whether the request did what was asked: a 200 or 201 that names no reason, a tool that took the call, or
        Auto offering a Start."""
        return self.answer in ("200", "201", "ok", "ok applied", "offers a start")

    @property
    def line(self) -> str:
        """The step in one line, with everything it records."""
        parts = [f"{self.does}: {self.answer}"]
        parts += [f"{_short(names)} {state}" for state, names in _by_value(self.repositories).items()]
        parts += [f"git in {_short(self.git_in)}"] if self.git_in else []
        parts += [f"fetched {_short(self.fetched)}"] if self.fetched else []
        parts += [f"asked {_short(names)} {_times(calls)}"
                  for calls, names in sorted(_by_value(self.remote_calls).items())]
        parts += [f"branch in {_short(names)} at {tip}" for tip, names in _by_value(self.branches).items()]
        parts += [f"holds {_short(self.held)}"]
        parts += {None: [], True: ["go recorded"], False: ["no go"]}[self.go]
        parts += {None: [], True: ["ask open"], False: ["ask closed"]}[self.ask_open]
        parts += [f"says {words!r}" + (f" {_times(count)}" if count > 1 else "")
                  for words, count in Counter(self.words).items()]
        return "; ".join(parts)


def _by_value[T](names: dict[str, T]) -> dict[T, list[str]]:
    """The names each value has, in order."""
    grouped: dict[T, list[str]] = {}
    for name, value in names.items():
        grouped.setdefault(value, []).append(name)
    return grouped


def _times(count: int) -> str:
    return {1: "once", 2: "twice"}.get(count, f"{count} times")


def _short(names: Iterable[str]) -> str:
    listed = list(names)
    return f"all {len(listed)}" if len(listed) > 4 else ", ".join(listed) or "none"


class CellRun(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    cell: str
    steps: list[Step]


class CellRuns(BaseModel):
    """A fixture: every cell's run in ``CELLS`` order, with the commit it ran at."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    commit: str
    runs: list[CellRun]


@dataclass(frozen=True)
class Template:
    """One bare remote and one clone of it, which every repository of a cell is a copy of. The remote's base moved on
    after the clone, so a branch at the newest base shows that Git fetched it."""

    remote: Path
    checkout: Path
    base: str
    stale_base: str


def _template(root: Path) -> Template:
    remote, seed, checkout = root / "remote.git", root / "seed", root / "checkout"
    git(root, "init", "-q", "--bare", "-b", "main", str(remote))
    git(root, "init", "-q", "-b", "main", str(seed))
    (seed / "README.md").write_text("one\n")
    git(seed, "add", ".")
    git(seed, "commit", "-q", "-m", "one")
    git(seed, "branch", BASE_BRANCH)
    git(seed, "remote", "add", "origin", str(remote))
    git(seed, "push", "-q", "origin", "main", BASE_BRANCH)
    git(root, "clone", "-q", str(remote), str(checkout))
    stale = git(seed, "rev-parse", BASE_BRANCH)
    git(seed, "checkout", "-q", BASE_BRANCH)
    (seed / "README.md").write_text("two\n")
    git(seed, "commit", "-q", "-am", "two")
    git(seed, "push", "-q", "origin", BASE_BRANCH)
    return Template(remote=remote, checkout=checkout, base=git(seed, "rev-parse", BASE_BRANCH), stale_base=stale)


#: ``upload-pack`` for a remote that waits or refuses: it counts its calls, refuses the ones ``refuse`` lists with the
#: text of ``words``, holds the rest while ``held`` is there, and waits ``wait`` seconds before it answers them.
UPLOAD_PACK = """#!/bin/sh
state={state}
echo call >> "$state/calls"
call=$(wc -l < "$state/calls" | tr -d ' ')
if grep -qx "$call" "$state/refuse"; then
  cat "$state/words" >&2
  exit 1
fi
while [ -e "$state/held" ]; do sleep 0.05; done
sleep "$(cat "$state/wait")"
exec git upload-pack "$@"
"""
#: ``upload-pack`` of one host that every repository shares. A call takes one of the host's places and holds it for
#: ``HOST_SECONDS``, and a call that finds none free is refused. ``mkdir`` gives a place to one call only.
SHARED_UPLOAD_PACK = """#!/bin/sh
places={places}
place=1
while [ "$place" -le {limit} ]; do
  if mkdir "$places/$place" 2>/dev/null; then
    sleep {seconds}
    git upload-pack "$@"
    status=$?
    rmdir "$places/$place"
    exit $status
  fi
  place=$((place + 1))
done
echo "{words}" >&2
exit 1
"""


class Repository:
    """A repository of the Project: the user's checkout, a clone of a bare remote on disk whose failures a cell sets."""

    def __init__(self, *, root: Path, name: str, template: Template) -> None:
        self.name = name
        self.template = template
        self.remote = root / f"{name}.git"
        self.checkout = root / name
        self.hangs = False
        #: The tips a branch can stand at besides the base's, by name.
        self.tips: dict[str, Tip] = {template.stale_base: "stale base", template.base: "base"}
        shutil.copytree(template.remote, self.remote)
        shutil.copytree(template.checkout, self.checkout)
        self._state = root / f"{name}-serve"
        self._state.mkdir()
        self.answer()

    def answer(self) -> None:
        """The remote answers every call."""
        git(self.checkout, "config", "remote.origin.url", str(self.remote))
        self.serve()

    def serve(self, *, wait: float = 0, refuse: Iterable[int] = (), words: str = DROPPED, held: bool = False) -> None:
        """The remote waits ``wait`` seconds at each call, and refuses the calls ``refuse`` counts from now with
        ``words``. While it is ``held``, each call it takes waits for ``release``."""
        self.hangs = False
        refused = list(refuse)
        if not wait and not refused and not held:
            subprocess.run(["git", "config", "--unset-all", "remote.origin.uploadpack"], cwd=self.checkout, check=False)
            return
        (self._state / "calls").write_text("")
        (self._state / "refuse").write_text("".join(f"{call}\n" for call in refused))
        (self._state / "words").write_text(f"{words}\n")
        (self._state / "wait").write_text(str(wait))
        if held:
            (self._state / "held").touch()
        script = self._state / "upload-pack"
        script.write_text(UPLOAD_PACK.format(state=f"'{self._state}'"))
        script.chmod(0o755)
        self.serve_with(script)

    def serve_with(self, script: Path) -> None:
        """The remote answers each call with ``script``."""
        git(self.checkout, "config", "remote.origin.uploadpack", f"'{script}'")

    @property
    def called(self) -> bool:
        """Whether the remote got a call since ``serve``."""
        return bool((self._state / "calls").read_text())

    def release(self) -> None:
        (self._state / "held").unlink()

    def hang(self) -> None:
        """The remote takes each call and answers none in time."""
        self.serve(wait=HANG_SECONDS)
        self.hangs = True

    def die(self) -> None:
        """The remote's folder is gone."""
        git(self.checkout, "config", "remote.origin.url", str(self.remote.parent / "absent.git"))

    def lose_base(self) -> None:
        git(self.remote, "update-ref", "-d", f"refs/heads/{BASE_BRANCH}")

    def restore_base(self) -> None:
        git(self.remote, "update-ref", f"refs/heads/{BASE_BRANCH}", self.template.base)

    def lock(self, branch: str) -> Path:
        """Hold ``branch``'s ref, as another Git process does while it writes it."""
        lock = self.checkout / ".git" / "refs" / "heads" / f"{branch}.lock"
        lock.parent.mkdir(parents=True, exist_ok=True)
        lock.touch()
        return lock

    def take(self, branch: str, *, on: Literal["remote", "checkout"]) -> None:
        """Someone else's ``branch``, on the remote or in the checkout."""
        where = self.remote if on == "remote" else self.checkout
        git(where, "update-ref", f"refs/heads/{branch}", self.template.stale_base)

    def commit_on(self, branch: str, *, text: str, parent: str, tip: Tip) -> str:
        """A commit on ``parent`` that the remote holds at ``branch`` and the checkout lacks."""
        tree = git(self.remote, "rev-parse", f"{parent}^{{tree}}")
        commit = git(self.remote, "commit-tree", tree, "-p", parent, "-m", text)
        git(self.remote, "update-ref", f"refs/heads/{branch}", commit)
        self.tips[commit] = tip
        return commit

    def push_own_commit(self, *, folder: Path, branch: str) -> None:
        """A commit of the work item's own, made in its agent's ``folder`` and pushed."""
        git(folder, "commit", "-q", "--allow-empty", "-m", "retry the sync job")
        git(folder, "push", "-q", "origin", f"HEAD:{branch}")
        self.tips[git(folder, "rev-parse", "HEAD")] = "its own commits"

    def forget_commits(self) -> None:
        """Drop every commit no ref of the checkout reaches, as Git's own upkeep does in time."""
        git(self.checkout, "update-ref", "-d", f"refs/remotes/origin/{BRANCH}")
        git(self.checkout, "reflog", "expire", "--expire=now", "--expire-unreachable=now", "--all")
        git(self.checkout, "gc", "-q", "--prune=now")

    def open_pr(self) -> None:
        """The person's PR: two commits on its head branch, which only the remote has."""
        self.older_pr = self.commit_on(PR_BRANCH, text="fix one", parent=self.template.stale_base, tip="elsewhere")
        self.commit_on(PR_BRANCH, text="fix two", parent=self.older_pr, tip="pr head")

    def hold_older_pr(self) -> None:
        """The checkout has the PR's branch, one commit behind."""
        git(self.checkout, "fetch", "-q", str(self.remote), PR_BRANCH)
        git(self.checkout, "update-ref", f"refs/heads/{PR_BRANCH}", self.older_pr)

    def check_out_pr(self) -> None:
        self.hold_older_pr()
        git(self.checkout, "checkout", "-q", PR_BRANCH)

    def diverge_from_pr(self) -> None:
        """The checkout's PR branch has a commit the PR lacks."""
        self.hold_older_pr()
        tree = git(self.checkout, "rev-parse", f"{PR_BRANCH}^{{tree}}")
        own = git(self.checkout, "commit-tree", tree, "-p", self.older_pr, "-m", "unpushed")
        git(self.checkout, "update-ref", f"refs/heads/{PR_BRANCH}", own)

    def branch(self, name: str) -> Tip | None:
        if not self.checkout.exists():
            return None
        found = git(self.checkout, "for-each-ref", "--format=%(objectname)", f"refs/heads/{name}")
        return self.tips.get(found, "elsewhere") if found else None


#: The Git commands that ask a remote.
REMOTE_COMMANDS = ("ls-remote", "fetch")


class Command(NamedTuple):
    folder: Path
    name: str


@dataclass
class GitLog:
    """The Git commands Cowork ran, and the checkouts whose remote hangs."""

    commands: list[Command] = field(default_factory=list)
    hanging: set[Path] = field(default_factory=set)


@pytest.fixture
def git_log(monkeypatch) -> GitLog:
    log = GitLog()
    run = GitRunner.run

    def logged(self, cwd, *args, **options):
        folder = Path(cwd)
        log.commands.append(Command(folder, args[0]))
        if folder in log.hanging and args[0] in REMOTE_COMMANDS:
            options["timeout"] = HANG_TIMEOUT_SECONDS
        return run(self, cwd, *args, **options)

    monkeypatch.setattr(GitRunner, "run", logged)
    return log


@pytest.fixture(scope="session")
def repository_template(tmp_path_factory) -> Template:
    return _template(tmp_path_factory.mktemp("branch-start-template"))


@dataclass(frozen=True)
class Desk:
    """One store: the app as the window and desktop main call it, the hook app an agent's tools reach, and the folder
    the cells' repositories go in."""

    client: httpx.AsyncClient
    hooks: httpx.AsyncClient
    db_uri: str
    home: Path
    root: Path
    template: Template
    log: GitLog


@pytest.fixture
async def desk(*, api, factory_home, tmp_path, repository_template, git_log, monkeypatch):
    monkeypatch.setattr(capability_tokens, "_records", {})
    monkeypatch.setattr(capability_tokens, "_hosted_launches", {})
    # The one read that needs a network: whether GitHub says the PR is the person's own and open.
    monkeypatch.setattr(start_box, "check_own_pr", lambda **_: PrFixTarget(
        resource_id="alpha", repo="example/alpha", number=4, head=PR_BRANCH, base="main",
        title="Fix the login redirect",
    ))
    # A tool that fails answers the server's own 500, as an agent meets it, rather than raising here.
    transport = httpx.ASGITransport(app=create_hook_app(db_uri=factory_home.db_uri), raise_app_exceptions=False)
    hooks = httpx.AsyncClient(transport=transport, base_url="http://cowork")
    async with api as client, hooks:
        yield Desk(client=client, hooks=hooks, db_uri=factory_home.db_uri, home=factory_home.home,
                   root=tmp_path / "cells", template=repository_template, log=git_log)


#: ``library_call``'s shape: a refusal's text, or the tool's answer.
ToolCall = Callable[..., Awaitable[str | dict]]


async def _held_call(client: httpx.AsyncClient, token: str, tool: str, **arguments) -> str | dict:
    """``library_call`` with the identity an agent's MCP bridge sends, which a tool that waits for the person needs."""
    result = (await tool_call(SimpleNamespace(client=client), token, tool, arguments))["result"]
    text = result["content"][0]["text"]
    return text if result["isError"] else json.loads(text)


@dataclass(frozen=True)
class Agent:
    session_id: str
    token: str


class Launched(NamedTuple):
    """An agent past its go check: its session, its launch and the folders it works in."""

    session_id: str
    seq: int
    folders: list[dict]


class World:
    """One cell's Project, repositories and work item, and the steps it took."""

    def __init__(self, *, desk: Desk, cell: str, number: int) -> None:
        self.desk = desk
        self.cell = cell
        self.root = desk.root / f"{number:03d}"
        self.root.mkdir(parents=True)
        self.repositories: dict[str, Repository] = {}
        self.steps: list[Step] = []
        self.item_id = ""
        self.ask_id: str | None = None
        self.branch_name = BRANCH
        self.agent: Agent | None = None
        self.coordinator: Agent | None = None
        with Session(db_session.get_engine(desk.db_uri)) as session:
            name = f"cell-{number:03d}"
            project = Project(name=name, path=str(desk.home / "projects" / name))
            session.add(project)
            session.commit()
            self.project_id = str(project.id)

    # The Project

    def add(
        self, *names: str, remote: bool = True, base: str | None = BASE_BRANCH, checkout_of: str | None = None,
    ) -> None:
        """Give the Project a repository for each name. With no ``remote`` it is a folder of the Project, with no
        ``base`` one that no work item can take, and with ``checkout_of`` one on another repository's checkout."""
        with Session(db_session.get_engine(self.desk.db_uri)) as session:
            scoped = ScopedSession(session, LOCAL_SCOPE)
            project = ProjectService(scoped).get_project(UUID(self.project_id))
            for name in names:
                if checkout_of is None:
                    self.repositories[name] = Repository(root=self.root, name=name, template=self.desk.template)
                folder = self.repositories[checkout_of or name].checkout
                ProjectRepositoryService(scoped).add_resource(project, RepositoryResource(
                    id=name, name=name, local_path=str(folder), default_branch=base,
                    source_url=f"https://github.com/example/{name}" if remote else None,
                    computer_id=None if remote else "this-computer",
                ))

    def __getitem__(self, name: str) -> Repository:
        return self.repositories[name]

    # What a step records

    def item(self) -> WorkItem:
        return get_work_item(db_uri=self.desk.db_uri, owner_user_id=OWNER, work_item_id=self.item_id)

    def _ask(self) -> AskRow | None:
        if self.ask_id is None:
            return None
        with read_transaction(db_uri=self.desk.db_uri) as session:
            return session.get(AskRow, self.ask_id)

    def _in(self, commands: Iterable[Command]) -> dict[str, int]:
        """The repositories the commands ran in, with how many did."""
        folders = Counter(command.folder for command in commands)
        return {name: folders[repository.checkout] for name, repository in self.repositories.items()
                if repository.checkout in folders}

    def _words(self, text: str) -> str:
        """Git's or Cowork's words on one line, with this run's paths and Git's command line left out."""
        timed_out = r"Command '?\[.*?\]'? timed out after [\d.]+ seconds"
        text = re.sub(timed_out, "Command [Git's command line] timed out", text)
        line = " / ".join(part.strip() for part in text.splitlines() if part.strip())
        line = line.replace(str(self.root), "<folder>").replace(self.item_id, "<work item>")
        # Git's versions word the rest of a held lock differently.
        return re.sub(r"(cannot lock ref '[^']*').*", r"\1", line)

    def record(
        self, does: str, answer: str, *, commands: Iterable[Command] = (), repositories: dict[str, str] | None = None,
        words: Iterable[str] = (),
    ) -> Step:
        ran = list(commands)
        ask = self._ask()
        branches = {name: tip for name, repository in self.repositories.items()
                    if (tip := repository.branch(self.branch_name)) is not None}
        step = Step(
            does=does, answer=answer, repositories=repositories or {}, words=[self._words(text) for text in words],
            git_in=list(self._in(ran)), fetched=list(self._in(command for command in ran if command.name == "fetch")),
            remote_calls=self._in(command for command in ran if command.name in REMOTE_COMMANDS),
            branches=branches, held=[repo.resource_id for repo in self.item().repositories],
            go=None if ask is None else ask.go_recorded_at is not None,
            ask_open=None if ask is None else ask.state == "open",
        )
        self.steps.append(step)
        return step

    async def _send(
        self, does: str, method: str, path: str, *, headers: dict[str, str] = START, **body,
    ) -> tuple[Step, dict]:
        """Send one request as the window or desktop main does, and record it."""
        log = self.desk.log
        log.hanging = {repository.checkout for repository in self.repositories.values() if repository.hangs}
        before = len(log.commands)
        response = await self.desk.client.request(method, path, headers=headers, json=body)
        ran = log.commands[before:]
        answer = response.json()
        code = next((answer[key] for key in ("error", "refusal", "reason", "detail")
                     if isinstance(answer.get(key), str)), "")
        named, words = _named(answer)
        status = f"{response.status_code} {code}".strip()
        return self.record(does, status, commands=ran, repositories=named, words=words), answer

    async def _set_up(
        self, method: str, path: str, *, status: int = 200, headers: dict[str, str] = START, **body,
    ) -> dict:
        """A request that only sets the cell up, which must pass."""
        response = await self.desk.client.request(method, path, headers=headers, json=body)
        assert response.status_code == status, (self.cell, path, response.text)
        return response.json() if response.content else {}

    @property
    def item_path(self) -> str:
        return f"{FACTORY_WORK_ITEMS_PATH}/{self.item_id}"

    # Plan

    async def create(self, *, kind: WorkKind | None = "feature", mode: WorkItemMode | None = None,
                     pick: dict[str, object] = PICK) -> None:
        """The Start box's Create: a Draft with its first agent's card open."""
        receipt = await self._set_up("POST", FACTORY_WORK_ITEMS_PATH, status=201, **_create_body(
            project_id=self.project_id, kind=kind, pick=pick, text=PR_URL if kind == "pr_fix" else DRAFT,
        ), **({"mode": mode} if mode else {}))
        self.item_id, self.first_ask_id = receipt["id"], receipt["proposal_ask_id"]

    async def capture_todo(self) -> None:
        self.item_id = (await self._set_up("POST", f"{FACTORY_WORK_ITEMS_PATH}/todos", status=201,
                                           title="Add retries to the sync job", project_id=self.project_id))["id"]

    async def start_todo(self, *, kind: WorkKind | None = "feature") -> Step:
        """The to-do's Start, which makes it a work item in place with its first agent's card open."""
        step, receipt = await self._send("start the to-do", "POST", FACTORY_WORK_ITEMS_PATH, **_create_body(
            project_id=self.project_id, kind=kind, pick=PICK, text=DRAFT,
        ), work_item_id=self.item_id)
        self.first_ask_id = receipt.get("proposal_ask_id", "")
        return step

    async def _go(self, *, ask_id: str) -> tuple[str, int]:
        session_id = str(uuid4())
        answered = await check(self.desk.client, session_id=session_id, ask_id=ask_id)
        assert answered.status_code == 200, (self.cell, answered.text)
        return session_id, answered.json()["launch_seq"]

    async def _spawn(self, *, session_id: str, seq: int, folders: list[dict]) -> Agent:
        """Desktop main's spawn of a Claude Code tab in ``folders``, and its registration of the agent's token."""
        cwd, others = (folders[0]["path"], folders[1:]) if folders else ("/work", [])
        await self._set_up("PUT", HOSTED_TAB_PATH.format(session_id=session_id), status=204,
                           headers={**DESKTOP, LAUNCH_SEQ_HEADER: str(seq)}, harness_session_id=str(uuid4()), pid=4242,
                           cwd=cwd, worktree=folders[0]["worktree_id"] if folders else None,
                           extra_dirs=[entry["path"] for entry in others], resume_effort=None, permission_pick=None,
                           cowork_tools="flags")
        token = secrets.token_urlsafe(32)
        await self._set_up("PUT", f"/api/v1/factory/sessions/{session_id}/tokens", status=204,
                           headers={**BEARER, LAUNCH_SEQ_HEADER: str(seq)},
                           mcp=hashlib.sha256(token.encode()).hexdigest())
        return Agent(session_id=session_id, token=token)

    async def _first_start(self, *, pick: dict[str, object]) -> None:
        """The person's Start on the first agent's card."""
        await self._set_up("POST", f"/api/v1/factory/asks/{self.first_ask_id}/answer", decision="start",
                           opened_seq=self._opened_seq(self.first_ask_id), pick=pick, memory_level=None)

    def _opened_seq(self, ask_id: str) -> int:
        with read_transaction(db_uri=self.desk.db_uri) as session:
            return session.get(AskRow, ask_id).opened_seq

    async def plan_starts(self, *, pick: dict[str, object] = PICK) -> None:
        """Plan's Start and its tab, in the Project's folder."""
        await self._first_start(pick=pick)
        session_id, seq = await self._go(ask_id=self.first_ask_id)
        self.agent = await self._spawn(session_id=session_id, seq=seq, folders=[])

    async def _folders(
        self, does: str, *, session_id: str, flow_agent: FlowAgent, **opening,
    ) -> tuple[Step, list[dict]]:
        """Desktop main's request for an agent's folders after its go check, and the repository each one is in."""
        step, answer = await self._send(does, "POST", WORKTREES_PATH, headers=WINDOW, session_id=session_id,
                                        work_item_id=self.item_id, flow_agent=flow_agent, env=ENVIRONMENT, **opening)
        folders = answer.get("worktrees", [])
        named = {entry["resource_id"]: "in a worktree" if entry["worktree_id"] else "in its own folder"
                 for entry in folders if entry["resource_id"]}
        if folders and not named:
            named = {"a private folder": "with no repository"}
        self.steps[-1] = step = step.model_copy(update={"repositories": named or step.repositories})
        return step, folders

    async def first_starts_in_its_folders(self) -> Step:
        """The Start of the work item's first agent, Plan for every kind but PR review, and its tab, in the folders
        Cowork makes for it."""
        await self._first_start(pick=PICK)
        session_id, seq = await self._go(ask_id=self.first_ask_id)
        flow_agent = self.item().flow_step
        step, folders = await self._folders(f"make {FLOW_AGENT_LABELS[flow_agent]}'s folders", session_id=session_id,
                                            flow_agent=flow_agent)
        if step.passed:
            self.agent = await self._spawn(session_id=session_id, seq=seq, folders=folders)
        return step

    async def _tool(self, does: str, agent: Agent | None, tool: str, *, call: ToolCall = library_call,
                    **arguments) -> tuple[Step, dict]:
        """An agent's tool call over MCP. A refusal is its code and its words."""
        assert agent is not None
        before = len(self.desk.log.commands)
        try:
            answer = await call(self.desk.hooks, agent.token, tool, **arguments)
        except httpx.HTTPStatusError as error:
            return self.record(does, f"the tool fails with a {error.response.status_code}"), {}
        ran = self.desk.log.commands[before:]
        if isinstance(answer, str):
            code, _, words = answer.partition(": ")
            return self.record(does, f"refused {code}", commands=ran, words=[words] if words else []), {}
        if "error" in answer:
            return self.record(does, f"refused {answer['error']}", commands=ran), {}
        outcome = f"ok {answer['repositories']}" if "repositories" in answer else "ok"
        return self.record(does, outcome, commands=ran), answer

    async def sign_off(self, *, names: list[str] | None = None, work_kind: WorkKind | None = None) -> Step:
        """Plan's ``step_done`` at its sign-off, with the repositories its plan names and the kind it picks."""
        does = "Plan signs off" + (f", naming {', '.join(names)}" if names is not None else "")
        does += f", as {work_kind}" if work_kind else ""
        step, receipt = await self._tool(
            does, self.agent, "step_done", agent_step="sign_off", summary=DRAFT,
            **({"repositories": names} if names is not None else {}), **({"work_kind": work_kind} if work_kind else {}),
        )
        self.sign_off_id = receipt.get("gate_ask_id", "")
        return step

    async def accept(self) -> None:
        """The person's Sign off on Plan's draft, which opens the next agent's ask."""
        await self._answer(self.sign_off_id, "sign_off")
        self.ask_id = self._next_ask()

    async def _answer(self, ask_id: str, decision: str, **fields) -> None:
        await self._set_up("POST", f"/api/v1/factory/asks/{ask_id}/answer", decision=decision,
                           opened_seq=self._opened_seq(ask_id), **fields)

    def _open_asks(self, kind: str) -> list[AskRow]:
        with read_transaction(db_uri=self.desk.db_uri) as session:
            return list(session.exec(select(AskRow).where(
                AskRow.work_item_id == self.item_id, AskRow.state == "open", AskRow.kind == kind,
            )).all())

    def _next_ask(self) -> str:
        found, = (row.ask_id for row in self._open_asks("next_agent") if row.handoff and row.handoff["kind"] == "next")
        return found

    async def at_next(self, *, kind: WorkKind = "feature", mode: WorkItemMode | None = None,
                      pick: dict[str, object] = PICK) -> None:
        """A work item whose Plan is signed off and whose next agent's ask is open."""
        await self.create(kind=kind, mode=mode, pick=pick)
        await self.plan_starts(pick=pick)
        assert (await self.sign_off()).passed, self.steps
        self.steps.clear()
        await self.accept()

    # The work item page and the next agent's card

    async def pick(self, *names: str | tuple[str, str]) -> Step:
        """The person's change of the work item's repositories: each name, with its base branch when it isn't the
        repository's own."""
        shown = ", ".join(name if isinstance(name, str) else f"{name[0]} on {name[1]}" for name in names) or "none"
        step, _ = await self._send(f"pick {shown}", "PATCH", self.item_path, repositories=[
            {"resource_id": name} if isinstance(name, str) else {"resource_id": name[0], "base_branch": name[1]}
            for name in names
        ])
        return step

    async def pick_while_it_starts(self, *names: str, held: str) -> None:
        """The person's change of the list, sent while a Start waits for the remote of ``held``, and then the Start's
        own answer."""
        self[held].serve(held=True)
        await self._pick_during(asyncio.create_task(self.start()), *names, held=held)

    async def pick_while_it_is_added(self, *names: str, added: str) -> None:
        """The running agent's ``repository_add`` of ``added``, which the person allows once, their change of the list
        while Cowork waits for that repository's remote, and then the tool's own answer."""
        self[added].serve(held=True)
        adding = asyncio.create_task(self._tool(
            f"the agent asks for {added}", self.agent, "repository_add", call=_held_call, repository=added,
            reason="The sync job's client lives there.",
        ))
        while not (asked := self._open_asks("repository_add")) and not adding.done():
            await asyncio.sleep(0.02)
        assert asked, await adding
        await self._set_up("POST", f"/api/v1/factory/asks/{asked[0].ask_id}/answer", decision="allow_once")
        await self._pick_during(adding, *names, held=added)

    async def _pick_during(self, running: asyncio.Task, *names: str, held: str) -> None:
        """The change of the list, sent once ``running`` waits for the remote of ``held``, and then the end of
        ``running``."""
        remote = self[held]
        try:
            while not remote.called and not running.done():
                await asyncio.sleep(0.02)
            step = await self.pick(*names)
            # The Git that runs meanwhile is the other request's.
            self.steps[-1] = step.model_copy(update={"git_in": [], "fetched": [], "remote_calls": {}})
        finally:
            remote.release()
            await running

    async def not_now(self) -> None:
        assert self.ask_id is not None
        await self._answer(self.ask_id, "not_now", memory_level=None)

    async def open_by_hand(self, *, flow_agent: FlowAgent = "build") -> Step:
        """The page's Start of the next agent, which opens its ask again."""
        step, answer = await self._send("Start on the page", "POST", f"{self.item_path}/next-agent",
                                        flow_agent=flow_agent)
        if step.passed:
            self.ask_id = answer["ask_id"]
            self.steps[-1] = step = self._again(step)
        return step

    def _again(self, step: Step) -> Step:
        """``step`` with the ask the request opened."""
        ask = self._ask()
        assert ask is not None
        return step.model_copy(update={"go": ask.go_recorded_at is not None, "ask_open": ask.state == "open"})

    def _flow_agent(self) -> FlowAgent:
        ask = self._ask()
        assert ask is not None and ask.proposal is not None
        return ask.proposal["flow_agent"]

    async def check(self) -> Step:
        """The card's check of the branch's name, which it asks for while it shows."""
        step, _ = await self._send("check", "POST", f"{self.item_path}/branch-check", flow_agent=self._flow_agent(),
                                   name=self.branch_name, environment=ENVIRONMENT)
        return step

    async def start(self, *, name: str | None = None, pick: dict[str, object] = PICK, by_auto: bool = False) -> Step:
        """Start on the next agent's card: the branch route, which makes the branch and records the go."""
        assert self.ask_id is not None
        if name is not None:
            self.branch_name = name
        approval = {"decision": "start", "opened_seq": self._opened_seq(self.ask_id), "pick": pick}
        step, _ = await self._send(
            "Auto starts" if by_auto else "Start", "POST", f"{self.item_path}/branch", ask_id=self.ask_id,
            flow_agent=self._flow_agent(), name=self.branch_name, environment=ENVIRONMENT,
            approval={**approval, **({"by_auto": True} if by_auto else {})},
        )
        return step

    async def auto_offer(self) -> tuple[Step, dict[str, object]]:
        """What the window reads of Auto on the open ask, and the pick it would send."""
        state = await self.desk.client.get(STATE_PATH, headers=BEARER)
        assert state.status_code == 200, state.text
        card, = (ask for ask in state.json()["open_asks"] if ask["ask_id"] == self.ask_id)
        offered = card.get("auto")
        step = self.record("read Auto's offer",
                           "offers a start" if offered == {"decision": "start"} else "offers no start")
        proposal = card["proposal"]
        pick = {name: proposal[name] for name in ("harness", "launch_mode", "model", "effort", "ultracode")}
        if pick["harness"] == "codex_engine" and card["permission"]:
            pick["engine_permission_mode"] = card["permission"]["engine_mode"]
        return step, pick

    async def start_with_no_branch(self) -> Step:
        """Start on the card of an agent that makes no branch: the ask's own answer."""
        assert self.ask_id is not None
        step, _ = await self._send("Start", "POST", f"/api/v1/factory/asks/{self.ask_id}/answer", decision="start",
                                   opened_seq=self._opened_seq(self.ask_id), pick=PICK)
        return step

    async def next_folders(self) -> Launched:
        """The go check of the agent the Start recorded, and the folders Cowork makes for it."""
        assert self.ask_id is not None
        flow_agent, opened_seq = self._flow_agent(), self._opened_seq(self.ask_id)
        session_id, seq = await self._go(ask_id=self.ask_id)
        writes = {"ask_id": self.ask_id, "opened_seq": opened_seq, "expected_holder_session_id": None}
        _, folders = await self._folders("make its folders", session_id=session_id, flow_agent=flow_agent,
                                         **(writes if flow_agent != "answer" else {}))
        return Launched(session_id, seq, folders)

    async def next_works(self) -> None:
        """The agent the Start recorded, at work in its folders."""
        launched = await self.next_folders()
        self.agent = await self._spawn(session_id=launched.session_id, seq=launched.seq, folders=launched.folders)

    async def build_and_close(self) -> None:
        """Build works on the branch: it commits, pushes and ends, as Plan does. The person's Done then deletes the
        branch here, and Reopen brings the work item back with its commits only on the remote."""
        assert self.agent is not None
        launched = await self.next_folders()
        await self._spawn(session_id=launched.session_id, seq=launched.seq, folders=launched.folders)
        for entry in launched.folders:
            self.repositories[entry["resource_id"]].push_own_commit(folder=Path(entry["path"]), branch=self.branch_name)
        for session_id in (self.agent.session_id, launched.session_id):
            await self._set_up("POST", SESSION_END_PATH.format(session_id=session_id), status=204, headers=DESKTOP)
        # Desktop main gives the folders back once the agent's process is gone.
        await self._set_up("POST", f"{WORKTREES_PATH}/release", headers=WINDOW, session_id=launched.session_id)
        closed = await self._set_up("POST", f"{self.item_path}/done")
        assert closed["closed"], closed
        sweep_after_the_toast(self.desk.db_uri, owner=OWNER)
        await self._set_up("POST", f"{self.item_path}/reopen")
        for entry in launched.folders:
            repository = self.repositories[entry["resource_id"]]
            assert repository.branch(self.branch_name) is None, "the close kept the branch"
            repository.forget_commits()
        self.steps.clear()

    # The person's picks for a kind of work, which Auto starts the next agent on

    async def engine_builds(self) -> None:
        await self._set_up("PUT", f"{FACTORY_KIND_OF_WORK_PATH}/feature", **ENGINE_ROW)

    async def claude_answers(self) -> None:
        await self._set_up("PUT", f"{FACTORY_KIND_OF_WORK_PATH}/general", **{
            **ENGINE_ROW, "harness": "claude_code", "launch_mode": "mindshub",
        })

    # Fix my PR

    async def fix_my_pr(self) -> None:
        """A Fix my PR work item with its Review's card open. Its branch is the PR's head."""
        self.branch_name = PR_BRANCH
        await self.create(kind="pr_fix")
        self.ask_id = self.first_ask_id

    async def start_review(self) -> Step:
        """The first Review's Start: the branch route takes the PR's branch, and then the card's answer records the
        go."""
        step, _ = await self._send("Start", "POST", f"{self.item_path}/branch", ask_id=self.ask_id, flow_agent="review",
                                   name=None, environment=ENVIRONMENT)
        if step.passed:
            await self._first_start(pick=PICK)
            self.steps[-1] = step = self._again(step)
        return step

    # The coordinator

    async def coordinate(self) -> None:
        """Start the Project's coordinator."""
        opened = await self._set_up("POST", FACTORY_COORDINATOR_PATH, status=201, request_id=str(uuid4()),
                                    project_id=self.project_id, pick=PICK, memory_level=None)
        session_id, seq = await self._go(ask_id=opened["proposal_ask_id"])
        self.coordinator = await self._spawn(session_id=session_id, seq=seq, folders=[])

    async def suggest(self, *names: str) -> Step:
        """The coordinator's pick of the work item's repositories."""
        step, _ = await self._tool(f"the coordinator picks {', '.join(names)}", self.coordinator, "work_item_suggest",
                                   work_item_id=self.item_id, reason="The sync job lives there.",
                                   repositories=list(names), repositories_from="ticket")
        return step


def _create_body(*, project_id: str, kind: WorkKind | None, pick: dict[str, object], text: str) -> dict[str, object]:
    return {"request_id": str(uuid4()), "project_id": project_id, "work_kind": kind, "text": text, "pick": pick,
            "memory_level": None, "coordinator_prepares": True}


def _named(answer: dict) -> tuple[dict[str, str], list[str]]:
    """The repositories an answer names with a state, and Git's words for each. 22c9d7560's ``git_failed`` names one
    repository in fields of its own, and the head's lists each in ``failures``."""
    if answer.get("error") == "git_failed":
        failures = answer["failures"] if "failures" in answer else [answer]
        return {failure["resource_id"]: "failed" for failure in failures}, [failure["git"] for failure in failures]
    entries = [entry for entry in answer.get("repositories") or [] if isinstance(entry, dict) and "state" in entry]
    words = [entry["git"] for entry in entries if entry.get("git")]
    return {entry["resource_id"]: entry["state"] for entry in entries}, words


Scenario = Callable[[World], Awaitable[None]]
#: What must hold in a cell. ``pick``: no branch and no go before someone picked a repository. ``failures``: a Start
#: that Git fails names exactly the repositories it failed in, records no go and leaves the ask open. ``taken``: a
#: Start on a name, a branch or a checkout it can't use is refused before Git makes anything. ``fixed``: the work
#: item's list stays as it was. ``commits``: the branch comes back at the work item's own commits, never at the base.
#: ``words``: the agent reads why its call was refused. ``secret``: a refusal's words never show the access token that a
#: remote's URL holds.
Hold = Literal["pick", "failures", "taken", "fixed", "commits", "words", "secret"]


class Cell(NamedTuple):
    group: str
    name: str
    run: Scenario
    #: What must hold in the cell, or None for one that must stay free.
    hold: Hold | None = None
    #: The cell that must stay free beside one that must hold.
    beside: str | None = None
    #: The repositories Git fails in at the cell's first Start, and the ones that have the branch by then.
    broken: tuple[str, ...] = ()
    made: tuple[str, ...] = ()

    @property
    def id(self) -> str:
        return f"{self.group}: {self.name}"

    @property
    def free_id(self) -> str | None:
        """The id of ``beside``, which names a cell of the same group unless it is an id itself."""
        return self.beside if self.beside is None or ": " in self.beside else f"{self.group}: {self.beside}"


# An empty repository list, by each way to reach a Start and what the Project has.


@dataclass(frozen=True)
class Listed:
    """What a Project lists: its repositories, and beside them its folders with no remote and the repositories no work
    item can take."""

    repositories: tuple[str, ...] = ()
    folders: tuple[str, ...] = ()
    unusable: tuple[str, ...] = ()

    def give(self, world: World) -> None:
        world.add(*self.repositories)
        world.add(*self.folders, remote=False)
        world.add(*self.unusable, base=None)

    @property
    def hold(self) -> Hold | None:
        """A pick must hold unless the Project has exactly one repository to take."""
        return None if (len(self.repositories), self.unusable) == (1, ()) else "pick"


LISTED: dict[str, Listed] = {
    "no repository": Listed(),
    "one repository": Listed(("alpha",)),
    "two repositories": Listed(("alpha", "beta")),
    "sixteen repositories": Listed(NAMES),
    "two folders with no remote": Listed(folders=("docs", "notes")),
    "one repository and a folder": Listed(("alpha",), folders=("docs",)),
}
#: Projects with a repository no work item can take, which a work item can only meet once it exists.
LISTED_UNUSABLE: dict[str, Listed] = {
    "one repository with no default branch": Listed(unusable=("alpha",)),
    "two repositories, one with no default branch": Listed(("alpha",), unusable=("beta",)),
}


def _sign_off_on(listed: Listed, *, kind: WorkKind = "feature") -> Scenario:
    async def run(world: World) -> None:
        """The Project gets its repositories while Plan runs, so the work item has none at Plan's sign-off."""
        await world.create(kind=kind)
        await world.plan_starts()
        listed.give(world)
        if not (await world.sign_off()).passed:
            await world.sign_off(names=[listed.repositories[0]])
        await world.accept()
        await world.check()
        await _starts_or_picks(world, listed)
    return run


async def _starts_or_picks(world: World, listed: Listed) -> None:
    """Start on the card, and once more after the person picks a repository when the first one is refused."""
    if not (await world.start()).passed and listed.repositories:
        await world.pick(listed.repositories[0])
        await world.start()


async def _todo_in_its_folders(world: World, listed: Listed, *, kind: WorkKind | None) -> bool:
    """A to-do captured before the Project had its repositories, up to its first agent's folders. A Start that asks for
    a repository is sent once more after the person picks one. False for a Start refused for another reason."""
    await world.capture_todo()
    listed.give(world)
    step = await world.start_todo(kind=kind)
    if step.answer.endswith("no_repository_selected") and listed.repositories:
        await world.pick(listed.repositories[0])
        step = await world.start_todo(kind=kind)
    if step.passed:
        await world.first_starts_in_its_folders()
    return step.passed


def _todo_on(listed: Listed, *, kind: WorkKind | None = "feature", picks: WorkKind | None = None) -> Scenario:
    async def run(world: World) -> None:
        """A to-do captured before the Project had its repositories, started after."""
        if not await _todo_in_its_folders(world, listed, kind=kind):
            return
        await world.sign_off(work_kind=picks)
        await world.accept()
        if kind == "general":
            await world.start_with_no_branch()
            await world.next_folders()
        else:
            await world.start()
    return run


def _by_hand_on(listed: Listed) -> Scenario:
    async def run(world: World) -> None:
        """The person's Not now on Build's ask, every repository taken off, and then the page's Start."""
        listed.give(world)
        await world.at_next()
        await world.not_now()
        if listed.repositories:
            await world.pick()
        await world.open_by_hand()
        await world.check()
        await _starts_or_picks(world, listed)
    return run


def _auto_on(listed: Listed) -> Scenario:
    async def run(world: World) -> None:
        """A work item in Auto whose repositories the person took off while Build's ask waited."""
        await world.engine_builds()
        listed.give(world)
        await world.at_next(mode="auto", pick=MINDSHUB_PICK)
        if listed.repositories:
            await world.pick()
        offer, pick = await world.auto_offer()
        if not offer.passed:
            await world.pick(listed.repositories[0])
            offer, pick = await world.auto_offer()
        if offer.passed:
            await world.start(pick=pick, by_auto=True)
    return run


def _empty_cells() -> list[Cell]:
    cells = []
    for group, door, projects in (
        ("empty list, Plan's sign-off", _sign_off_on, {**LISTED, **LISTED_UNUSABLE}),
        ("empty list, a to-do's start", _todo_on, {**LISTED, **LISTED_UNUSABLE}),
        ("empty list, Build's start by hand", _by_hand_on, LISTED),
        ("empty list, Auto", _auto_on, LISTED),
    ):
        for name, listed in projects.items():
            free = "one repository and a folder" if listed.folders else "one repository"
            cells.append(Cell(group, name, door(listed), listed.hold, free if listed.hold else None))
    two, one = LISTED["two repositories"], LISTED["one repository"]
    return [
        *cells,
        Cell("empty list, Plan's sign-off", "two repositories, Debug next", _sign_off_on(two, kind="debug"), "pick",
             "one repository"),
        Cell("empty list, a to-do's start", "one repository, no kind yet", _todo_on(one, kind=None, picks="feature")),
        Cell("empty list, a to-do's start", "two repositories, no kind yet", _todo_on(two, kind=None, picks="feature"),
             "pick", "one repository, no kind yet"),
        Cell("empty list, a to-do's start", "two repositories the to-do was captured with", _todo_with_its_own),
        Cell("empty list, a to-do's start", "two repositories, neither with a default branch",
             _todo_on(Listed(unusable=("alpha", "beta"))), "pick", "one repository"),
    ]


def _todo_folders(listed: Listed, *, kind: WorkKind | None) -> Scenario:
    async def run(world: World) -> None:
        await _todo_in_its_folders(world, listed, kind=kind)
    return run


async def _todo_with_its_own(world: World) -> None:
    world.add("alpha", "beta")
    await world.capture_todo()
    await world.start_todo()
    await world.first_starts_in_its_folders()
    await world.sign_off()
    await world.accept()
    await world.start()


# The first agent of a to-do captured before the Project had its repositories. It makes no branch, whatever the kind.


FIRST_AGENT = "a to-do's first agent"
#: One kind that changes code, PR review, whose only agent it is, the three kinds beside General that change no code,
#: and no kind yet. A General to-do has cells of its own.
FIRST_AGENT_KINDS: dict[str, WorkKind | None] = {
    "Plan of a feature": "feature", "a PR review": "pr_review", "Plan of docs": "docs", "Plan of ops": "ops",
    "Plan of an architecture change": "architecture", "Plan with no kind yet": None,
}
FIRST_AGENT_CELLS: list[Cell] = [
    Cell(FIRST_AGENT, f"{name}, {project}", _todo_folders(LISTED[project], kind=kind))
    for project in ("one repository", "two repositories") for name, kind in FIRST_AGENT_KINDS.items()
    if project == "two repositories" or kind in ("feature", "docs")
]


# Repositories picked, and the remotes that answer or fail.


class Failure(NamedTuple):
    """What a cell breaks before each request, how it mends, and the repositories Git then fails in."""

    strike: Callable[[World], None]
    mend: Callable[[World], None]
    broken: tuple[str, ...]


def _each(names: tuple[str, ...], act: Callable[[Repository], None]) -> Callable[[World], None]:
    def run(world: World) -> None:
        for name in names:
            act(world[name])
    return run


#: The calls a remote refuses at a Start after the one that asks it for the name: its fetch, however often it is asked.
FETCHES = range(2, 9)
EVERY_CALL = range(1, 9)

FAILURES: dict[str, Failure] = {
    "one dead remote": Failure(_each(("beta",), Repository.die), _each(("beta",), Repository.answer), ("beta",)),
    "two dead remotes": Failure(_each(("beta", "gamma"), Repository.die), _each(("beta", "gamma"), Repository.answer),
                                ("beta", "gamma")),
    "a remote that hangs": Failure(_each(("beta",), Repository.hang), _each(("beta",), Repository.answer), ("beta",)),
    "a remote that refuses the fetch": Failure(_each(("beta",), lambda repository: repository.serve(refuse=FETCHES)),
                                               _each(("beta",), Repository.answer), ("beta",)),
    "a base branch gone from its remote": Failure(_each(("beta",), Repository.lose_base),
                                                  _each(("beta",), Repository.restore_base), ("beta",)),
    "two base branches gone": Failure(_each(("alpha", "gamma"), Repository.lose_base),
                                      _each(("alpha", "gamma"), Repository.restore_base), ("alpha", "gamma")),
}
THREE = ("alpha", "beta", "gamma")


def _fails(failure: Failure, *, taken_off: bool) -> Scenario:
    async def run(world: World) -> None:
        world.add(*THREE)
        await world.at_next()
        failure.strike(world)
        await world.check()
        failure.strike(world)
        await world.start()
        if taken_off:
            await world.pick(*(name for name in THREE if name not in failure.broken))
        else:
            failure.mend(world)
        await world.start()
    return run


def _refuses_once(call: int) -> Scenario:
    async def run(world: World) -> None:
        """The first call is the check's, and the second one is the fetch's."""
        world.add(*THREE)
        await world.at_next()
        world["beta"].serve(refuse=[call])
        await world.check()
        world["beta"].serve(refuse=[call])
        if not (await world.start()).passed:
            await world.start()
    return run


async def _all_alive(world: World) -> None:
    world.add(*THREE)
    await world.at_next()
    await world.check()
    await world.start()
    await world.next_folders()


async def _sixteen_alive(world: World) -> None:
    world.add(*NAMES)
    await world.at_next()
    await world.start()


def _on_one_host(*names: str, calls: int) -> Scenario:
    async def run(world: World) -> None:
        """One host serves all of ``names`` and refuses a call while it has ``calls`` open."""
        world.add(*names)
        await world.at_next()
        places, script = world.root / "places", world.root / "shared-upload-pack"
        places.mkdir()
        script.write_text(SHARED_UPLOAD_PACK.format(places=f"'{places}'", limit=calls, seconds=HOST_SECONDS,
                                                    words=DROPPED))
        script.chmod(0o755)
        for name in names:
            world[name].serve_with(script)
        if not (await world.start()).passed:
            await world.start()
    return run


async def _on_a_smaller_host(world: World) -> None:
    """One host takes fewer calls than the branch step makes at once."""
    await _on_one_host(*NAMES[:6], calls=4)(world)
    # Which calls the host refuses differs from run to run, so how often it was asked says nothing.
    world.steps[:] = [step.model_copy(update={"remote_calls": {}}) for step in world.steps]


def _refuses_with(words: str) -> Scenario:
    async def run(world: World) -> None:
        """beta's remote refuses every call with ``words``, until it answers."""
        world.add(*THREE)
        await world.at_next()
        world["beta"].serve(refuse=EVERY_CALL, words=words)
        await world.check()
        await world.start()
        world["beta"].answer()
        await world.start()
    return run


async def _one_slow(world: World) -> None:
    world.add(*THREE)
    await world.at_next()
    world["beta"].serve(wait=1)
    await world.check()
    await world.start()


async def _dead_and_not_held(world: World) -> None:
    world.add(*THREE)
    await world.at_next()
    world["gamma"].die()
    await world.pick("alpha", "beta")
    await world.check()
    await world.start()


async def _a_dead_remote_and_a_gone_base(world: World) -> None:
    world.add(*THREE)
    await world.at_next()
    world["beta"].die()
    world["gamma"].lose_base()
    await world.check()
    await world.start()
    await world.pick("alpha", "gamma")
    await world.start()
    await world.pick("alpha")
    await world.start()


REMOTES = "remotes"
ALL_ALIVE = f"{REMOTES}: all alive"
REMOTE_CELLS: list[Cell] = [
    Cell(REMOTES, "all alive", _all_alive),
    Cell(REMOTES, "sixteen, all alive", _sixteen_alive),
    Cell(REMOTES, "sixteen on one host that takes ten calls at once", _on_one_host(*NAMES, calls=10)),
    Cell(REMOTES, "six on one host that takes four calls at once", _on_a_smaller_host),
    Cell(REMOTES, "one slow", _one_slow),
    Cell(REMOTES, "a dead one the work item doesn't hold", _dead_and_not_held),
    Cell(REMOTES, "one that refuses the check once", _refuses_once(1)),
    Cell(REMOTES, "one that refuses the fetch once", _refuses_once(2)),
    *(Cell(REMOTES, f"{name}, then {'taken off' if taken_off else 'back'}", _fails(failure, taken_off=taken_off),
           "failures", "all alive", failure.broken)
      for name, failure in FAILURES.items() for taken_off in (False, True)),
    Cell(REMOTES, "a dead remote and a base branch gone, each taken off", _a_dead_remote_and_a_gone_base, "failures",
         "a dead one the work item doesn't hold", ("beta",)),
    Cell(REMOTES, "one that refuses with a link to open, then back", _refuses_with(SIGN_ON), "failures", "all alive",
         ("beta",)),
    Cell(REMOTES, "one whose words hold its URL's token, then back", _refuses_with(TOKEN_IN_URL), "secret",
         "all alive"),
]


# A repository taken off, and the other changes of the list, before and after a branch exists.


Picked = tuple[str | tuple[str, str], ...]


def _changes_before(*picked: str | tuple[str, str]) -> Scenario:
    async def run(world: World) -> None:
        world.add(*THREE)
        await world.at_next()
        world.add("delta")
        await world.pick(*picked)
        await world.start()
    return run


async def _partly_made(world: World) -> None:
    """A Start that made the branch in alpha and stopped at beta, whose ref another Git process holds, and that
    process gone. Its step is read in one cell, ``stops after one branch``."""
    world.add(*THREE)
    await world.at_next()
    world.add("delta")
    lock = world["beta"].lock(BRANCH)
    await world.start()
    lock.unlink()


async def _stops_after_one_branch(world: World) -> None:
    await _partly_made(world)
    await world.start()


def _changes_after(*picked: str | tuple[str, str]) -> Scenario:
    async def run(world: World) -> None:
        await _partly_made(world)
        world.steps.clear()
        await world.pick(*picked)
        await world.start()
    return run


async def _taken_off_while_the_first_start_runs(world: World) -> None:
    world.add(*THREE)
    await world.at_next()
    await world.pick_while_it_starts("alpha", "beta", held="gamma")
    if not world.steps[-1].passed:
        await world.start()


async def _taken_off_while_a_later_start_runs(world: World) -> None:
    """The person takes gamma, which has no branch, off while a second Start waits for gamma's remote."""
    await _partly_made(world)
    world.steps.clear()
    await world.pick_while_it_starts("alpha", "beta", held="gamma")
    if not world.steps[-1].passed:
        await world.start()


async def _taken_off_while_it_is_added(world: World) -> None:
    """Build asks for gamma, the person allows it once, and another window takes gamma off before it has the
    branch."""
    world.add("alpha", "beta")
    await world.at_next()
    await world.start()
    await world.next_works()
    world.steps.clear()
    world.add("gamma")
    await world.pick_while_it_is_added("alpha", "beta", added="gamma")


async def _taken_off_and_started(world: World) -> None:
    await _changes_after("alpha", "gamma")(world)
    if world.steps[-1].passed:
        await world.next_folders()


async def _the_last_one_before(world: World) -> None:
    world.add("alpha")
    await world.at_next()
    await world.pick()
    await world.start()


async def _taken_off_after_every_branch(world: World) -> None:
    world.add("alpha", "beta")
    await world.at_next()
    await world.start()
    await world.pick("alpha")


async def _the_same_list_after_every_branch(world: World) -> None:
    world.add("alpha", "beta")
    await world.at_next()
    await world.start()
    await world.pick("alpha", "beta")


CHANGES = "a changed list"
CHANGE_CELLS: list[Cell] = [
    Cell(CHANGES, "one taken off before any branch", _changes_before("alpha", "gamma")),
    Cell(CHANGES, "the last one taken off before any branch", _the_last_one_before),
    Cell(CHANGES, "one added before any branch", _changes_before(*THREE, "delta")),
    Cell(CHANGES, "a new order before any branch", _changes_before("gamma", "beta", "alpha")),
    Cell(CHANGES, "another base before any branch", _changes_before("alpha", "beta", ("gamma", "main"))),
    Cell(CHANGES, "none, and the Start stops after one branch", _stops_after_one_branch, "failures",
         "the same list after a branch exists", ("beta",), ("alpha",)),
    Cell(CHANGES, "one without the branch taken off after another has it", _taken_off_and_started),
    Cell(CHANGES, "both without the branch taken off after another has it", _changes_after("alpha")),
    Cell(CHANGES, "one taken off while the first Start runs", _taken_off_while_the_first_start_runs),
    Cell(CHANGES, "one taken off while a Start runs after another has the branch", _taken_off_while_a_later_start_runs,
         "fixed", "one without the branch taken off after another has it"),
    Cell(CHANGES, "one taken off while an Allow once makes its branch", _taken_off_while_it_is_added, "fixed",
         "one without the branch taken off after another has it"),
    Cell(CHANGES, "the same list after a branch exists", _changes_after(*THREE)),
    Cell(CHANGES, "the same list after every branch exists", _the_same_list_after_every_branch),
    Cell(CHANGES, "the one with the branch taken off", _changes_after("beta", "gamma"), "fixed",
         "one without the branch taken off after another has it"),
    Cell(CHANGES, "one taken off after every branch exists", _taken_off_after_every_branch, "fixed",
         "the same list after every branch exists"),
    Cell(CHANGES, "every one taken off after a branch exists", _changes_after(), "fixed",
         "the last one taken off before any branch"),
    Cell(CHANGES, "one added after a branch exists", _changes_after(*THREE, "delta"), "fixed",
         "one added before any branch"),
    Cell(CHANGES, "one swapped after a branch exists", _changes_after("alpha", "delta"), "fixed",
         "one without the branch taken off after another has it"),
    Cell(CHANGES, "a new order after a branch exists", _changes_after("gamma", "beta", "alpha"), "fixed",
         "a new order before any branch"),
    Cell(CHANGES, "one taken off in a new order after a branch exists", _changes_after("gamma", "alpha"), "fixed",
         "one without the branch taken off after another has it"),
    Cell(CHANGES, "another base after a branch exists", _changes_after("alpha", "beta", ("gamma", "main")), "fixed",
         "another base before any branch"),
    Cell(CHANGES, "one taken off with another base after a branch exists", _changes_after("alpha", ("gamma", "main")),
         "fixed", "one without the branch taken off after another has it"),
]


# Plan's sign-off, with and without repositories named.


def _plan_signs(*signs: dict[str, object], kind: WorkKind | None = "feature", held: tuple[str, ...] = (),
                unusable: bool = False) -> Scenario:
    async def run(world: World) -> None:
        """Plan's sign-offs in order, until the person signs the last one off and starts the next agent."""
        await world.create(kind=kind)
        await world.plan_starts()
        world.add("alpha")
        world.add("beta", base=None if unusable else BASE_BRANCH)
        if held:
            await world.pick(*held)
            world.steps.clear()
        for sign in signs:
            step = await world.sign_off(**sign)
        if step.passed:
            await world.accept()
            await (world.start_with_no_branch() if world.item().work_kind == "general" else world.start())
    return run


PLAN = "Plan's sign-off"
PLAN_CELLS: list[Cell] = [
    Cell(PLAN, "one named for an empty list", _plan_signs({"names": ["beta"]})),
    Cell(PLAN, "one named beside the list's own", _plan_signs({"names": ["beta"]}, held=("alpha",))),
    Cell(PLAN, "none named, the list has one", _plan_signs({}, held=("alpha",))),
    Cell(PLAN, "none named, a General work item", _plan_signs({}, kind="general")),
    Cell(PLAN, "none named, General picked at the sign-off", _plan_signs({"work_kind": "general"}, kind=None)),
    Cell(PLAN, "none named, then one", _plan_signs({}, {"names": ["beta"]}), "pick", "one named for an empty list"),
    Cell(PLAN, "none named, Debug picked at the sign-off", _plan_signs({"work_kind": "debug"}, kind=None), "pick",
         "none named, General picked at the sign-off"),
    Cell(PLAN, "an unusable one named, then a usable one",
         _plan_signs({"names": ["beta"]}, {"names": ["alpha"]}, unusable=True), "words", "one named for an empty list"),
    Cell(PLAN, "an unknown one named, then a known one", _plan_signs({"names": ["omega"]}, {"names": ["alpha"]}),
         "words", "one named for an empty list"),
]


# The coordinator's pick.


def _coordinator_on(prepare: Scenario, *picks: str) -> Scenario:
    async def run(world: World) -> None:
        await prepare(world)
        await world.coordinate()
        for name in picks:
            await world.suggest(name)
    return run


async def _untouched(world: World) -> None:
    world.add(*THREE)
    await world.create()


async def _never_filled(world: World) -> None:
    """The Project gets its repositories after the work item, so the list is empty and nobody emptied it."""
    await world.create()
    world.add(*THREE)


async def _never_filled_todo(world: World) -> None:
    await world.capture_todo()
    world.add(*THREE)


async def _emptied(world: World) -> None:
    await _untouched(world)
    await world.pick()


async def _emptied_after_its_start(world: World) -> None:
    await _untouched(world)
    await world.plan_starts()
    await world.pick()


async def _changed_by_the_person(world: World) -> None:
    await _untouched(world)
    await world.pick("alpha")


async def _with_its_branch(world: World) -> None:
    world.add(*THREE)
    await world.at_next()
    await world.start()


async def _a_pr_to_fix(world: World) -> None:
    world.add("alpha", "beta")
    await world.fix_my_pr()


COORDINATOR = "the coordinator's pick"
COORDINATOR_CELLS: list[Cell] = [
    Cell(COORDINATOR, "an untouched list", _coordinator_on(_untouched, "beta")),
    Cell(COORDINATOR, "its own earlier pick", _coordinator_on(_untouched, "beta", "gamma")),
    Cell(COORDINATOR, "a list nobody filled", _coordinator_on(_never_filled, "beta")),
    Cell(COORDINATOR, "a to-do's list nobody filled", _coordinator_on(_never_filled_todo, "beta")),
    Cell(COORDINATOR, "a list the person changed", _coordinator_on(_changed_by_the_person, "beta"), "fixed",
         "an untouched list"),
    Cell(COORDINATOR, "a list the person emptied", _coordinator_on(_emptied, "beta"), "fixed", "a list nobody filled"),
    Cell(COORDINATOR, "a list the person emptied after Plan's Start", _coordinator_on(_emptied_after_its_start, "beta"),
         "fixed", "a list nobody filled"),
    Cell(COORDINATOR, "a list with its branch", _coordinator_on(_with_its_branch, "beta"), "fixed",
         "an untouched list"),
    Cell(COORDINATOR, "Fix my PR", _coordinator_on(_a_pr_to_fix, "beta"), "fixed", "an untouched list"),
]


# Checkouts: two repositories on one, a retired branch, a name already taken and a checkout that is gone.


async def _one_checkout_twice(world: World) -> None:
    world.add("alpha")
    world.add("mirror", checkout_of="alpha")
    await world.at_next()
    await world.check()
    if not (await world.start()).passed:
        await world.start()


def _taken(*, on: Literal["remote", "checkout"], dead: bool = False) -> Scenario:
    async def run(world: World) -> None:
        world.add(*THREE)
        await world.at_next()
        world["beta"].take(BRANCH, on=on)
        if dead:
            world["gamma"].die()
        await world.check()
        await world.start()
        if dead:
            world["gamma"].answer()
        await world.start(name=OTHER_BRANCH)
    return run


async def _checkout_gone(world: World) -> None:
    world.add("alpha", "beta")
    await world.at_next()
    checkout = world["beta"].checkout
    checkout.rename(checkout.with_name("moved"))
    await world.check()
    await world.start()
    checkout.with_name("moved").rename(checkout)
    await world.start()


async def _retired(world: World, *names: str) -> None:
    """A work item whose branch the person's Done deleted here, opened again, with Build's card open once more. The
    branch's commit is only on the remote."""
    world.add(*names)
    await world.at_next()
    await world.start()
    await world.build_and_close()
    await world.open_by_hand()


async def _retired_goes_on(world: World) -> None:
    await _retired(world, "alpha")
    await world.check()
    await world.start()


def _retired_and_refused(*calls: int) -> Scenario:
    async def run(world: World) -> None:
        """The remote answers the check, and refuses the calls after it, which ask for the retired branch."""
        await _retired(world, "alpha")
        world["alpha"].serve(refuse=calls)
        if not (await world.start()).passed:
            await world.start()
    return run


async def _retired_and_taken_off(world: World) -> None:
    await _retired(world, "alpha", "beta")
    await world.pick("alpha")


async def _retired_same_list(world: World) -> None:
    await _retired(world, "alpha", "beta")
    await world.pick("alpha", "beta")
    await world.start()


CHECKOUTS = "checkouts and names"
CHECKOUT_CELLS: list[Cell] = [
    Cell(CHECKOUTS, "a retired branch", _retired_goes_on),
    Cell(CHECKOUTS, "two retired branches, the same list", _retired_same_list),
    Cell(CHECKOUTS, "a retired branch whose remote refuses once", _retired_and_refused(2), "commits",
         "a retired branch"),
    Cell(CHECKOUTS, "a retired branch whose remote refuses twice", _retired_and_refused(2, 3), "commits",
         "a retired branch"),
    Cell(CHECKOUTS, "one with a retired branch taken off", _retired_and_taken_off, "fixed",
         "two retired branches, the same list"),
    Cell(CHECKOUTS, "two repositories on one checkout", _one_checkout_twice),
    Cell(CHECKOUTS, "a name the remote holds, then another", _taken(on="remote"), "taken", ALL_ALIVE),
    Cell(CHECKOUTS, "a name the checkout holds, then another", _taken(on="checkout"), "taken", ALL_ALIVE),
    Cell(CHECKOUTS, "a name the remote holds beside a dead remote", _taken(on="remote", dead=True), "taken", ALL_ALIVE),
    Cell(CHECKOUTS, "a checkout that is gone, then back", _checkout_gone, "taken", ALL_ALIVE),
]


# Fix my PR's first Review.


def _review(*prepare: Callable[[Repository], None], mend: Callable[[Repository], None] | None = None) -> Scenario:
    async def run(world: World) -> None:
        world.add("alpha", "beta")
        world["alpha"].open_pr()
        await world.fix_my_pr()
        for act in prepare:
            act(world["alpha"])
        await world.check()
        await world.start_review()
        if mend is not None:
            mend(world["alpha"])
            await world.start_review()
    return run


async def _review_refused_once(world: World) -> None:
    """The remote refuses the first call of the check, and then the first one of the Start."""
    world.add("alpha", "beta")
    world["alpha"].open_pr()
    await world.fix_my_pr()
    world["alpha"].serve(refuse=[1])
    await world.check()
    world["alpha"].serve(refuse=[1])
    if not (await world.start_review()).passed:
        await world.start_review()


async def _review_of_another_list(world: World) -> None:
    world.add("alpha", "beta")
    world["alpha"].open_pr()
    await world.fix_my_pr()
    await world.pick("beta")
    await world.pick()
    await world.start_review()


FIX = "Fix my PR"
FIX_CELLS: list[Cell] = [
    Cell(FIX, "a PR branch the checkout lacks", _review()),
    Cell(FIX, "a PR branch behind the PR", _review(Repository.hold_older_pr)),
    Cell(FIX, "a PR branch checked out", _review(Repository.check_out_pr), "taken", "a PR branch behind the PR"),
    Cell(FIX, "a PR branch with commits of its own", _review(Repository.diverge_from_pr), "taken",
         "a PR branch behind the PR"),
    Cell(FIX, "a dead remote, then back", _review(Repository.die, mend=Repository.answer), "failures",
         "a PR branch the checkout lacks", ("alpha",)),
    Cell(FIX, "a remote that refuses once", _review_refused_once),
    Cell(FIX, "another list", _review_of_another_list, "fixed", "a PR branch the checkout lacks"),
]


# A General work item.


def _general(*, held: tuple[str, ...] | None = None, dead: bool = False) -> Scenario:
    async def run(world: World) -> None:
        world.add("alpha", "beta")
        await world.at_next(kind="general")
        if held is not None:
            await world.pick(*held)
        if dead:
            world["beta"].die()
        await world.check()
        await world.start_with_no_branch()
        await world.next_folders()
    return run


async def _general_in_auto(world: World) -> None:
    await world.claude_answers()
    world.add("alpha", "beta")
    await world.at_next(kind="general", mode="auto", pick=MINDSHUB_PICK)
    await world.pick()
    await world.auto_offer()


async def _general_changed_while_it_starts(world: World) -> None:
    world.add("alpha", "beta")
    await world.at_next(kind="general")
    await world.start_with_no_branch()
    await world.next_folders()
    await world.pick("alpha")


async def _general_emptied_then_picked(world: World) -> None:
    """The person takes every repository off, so that Plan works in none, and then the coordinator picks one."""
    world.add("alpha", "beta")
    await world.create(kind="general")
    await world.pick()
    await world.coordinate()
    await world.suggest("beta")
    await world.first_starts_in_its_folders()


GENERAL = "a General work item"
GENERAL_CELLS: list[Cell] = [
    Cell(GENERAL, "two repositories", _general()),
    Cell(GENERAL, "one taken off", _general(held=("alpha",))),
    Cell(GENERAL, "an empty list", _general(held=())),
    Cell(GENERAL, "an empty list in Auto", _general_in_auto),
    Cell(GENERAL, "a dead remote", _general(dead=True)),
    Cell(GENERAL, "a to-do in a project with one repository", _todo_on(LISTED["one repository"], kind="general")),
    Cell(GENERAL, "a to-do in a project with two repositories", _todo_on(LISTED["two repositories"], kind="general")),
    Cell(GENERAL, "one taken off while its agent starts", _general_changed_while_it_starts, "fixed", "one taken off"),
    Cell(GENERAL, "the coordinator's pick on a list the person emptied", _general_emptied_then_picked, "fixed",
         f"{COORDINATOR}: an untouched list"),
]


CELLS: list[Cell] = [
    *_empty_cells(), *FIRST_AGENT_CELLS, *REMOTE_CELLS, *CHANGE_CELLS, *PLAN_CELLS, *COORDINATOR_CELLS,
    *CHECKOUT_CELLS, *FIX_CELLS, *GENERAL_CELLS,
]
#: The most cells one test runs, so that several test workers share a long group.
BATCH_CELLS = 6


def _batches() -> dict[str, list[Cell]]:
    """Each group's cells in order, at most ``BATCH_CELLS`` to a batch, by the group and the batch's number."""
    groups: dict[str, list[Cell]] = {}
    for cell in CELLS:
        groups.setdefault(cell.group, []).append(cell)
    return {
        f"{group}, batch {number}": list(batch)
        for group, cells in groups.items() for number, batch in enumerate(batched(cells, BATCH_CELLS), start=1)
    }


#: Each test runs one batch's cells in a store of its own.
BATCHES: dict[str, list[Cell]] = _batches()


async def run_batch(*, desk: Desk, batch: str) -> list[CellRun]:
    """Every cell of ``batch``, in order, each on a Project and a work item of its own."""
    runs = []
    for number, cell in enumerate(BATCHES[batch]):
        world = World(desk=desk, cell=cell.id, number=number)
        await cell.run(world)
        runs.append(CellRun(cell=cell.id, steps=world.steps))
    return runs


def cell_runs_fixture(*, commit: str, runs: list[CellRun]) -> CellRuns:
    """``runs`` as a fixture, in ``CELLS`` order."""
    order = {cell.id: index for index, cell in enumerate(CELLS)}
    return CellRuns(commit=commit, runs=sorted(runs, key=lambda run: order[run.cell]))


_captured: list[CellRun] = []


@pytest.fixture(scope="module")
def _capture_file():
    """Write the fixture once every batch ran, and nothing when one failed or was left out. The run's own tree must be
    the code that answered."""
    yield
    if len(_captured) == len(CELLS):
        assert Path(cowork.__file__).is_relative_to(Path(__file__).resolve().parents[2]), cowork.__file__
        fixture = cell_runs_fixture(commit=os.environ[CAPTURE_COMMIT_VAR], runs=_captured)
        Path(os.environ[CAPTURE_PATH_VAR]).write_text(fixture.model_dump_json(indent=1, exclude_defaults=True) + "\n",
                                                      encoding="utf-8")
        print(f"\ncaptured {len(_captured)} cells from {cowork.__file__}")


@pytest.mark.timeout(600)
@pytest.mark.skipif(CAPTURE_PATH_VAR not in os.environ, reason=f"captures the fixture only with {CAPTURE_PATH_VAR} set")
@pytest.mark.parametrize("batch", BATCHES)
async def test_capture_cells(*, desk, _capture_file, batch):
    _captured.extend(await run_batch(desk=desk, batch=batch))


@pytest.mark.timeout(600)
@pytest.mark.skipif(TIMES_PATH_VAR not in os.environ, reason=f"times the branch step only with {TIMES_PATH_VAR} set")
@pytest.mark.parametrize("count", [1, 4, 16])
async def test_time_the_branch_step(*, desk, count):
    """The seconds one Start takes while each remote waits a second at every call it gets."""
    world = World(desk=desk, cell=f"{count} slow remotes", number=count)
    world.add(*NAMES[:count])
    await world.at_next()
    for name in NAMES[:count]:
        world[name].serve(wait=1)
    step, seconds = await _timed(world.start)
    assert step.passed and list(step.branches) == list(NAMES[:count]), step.line
    _write_times(repositories=count, start=seconds)


@pytest.mark.skipif(TIMES_PATH_VAR not in os.environ, reason=f"times the branch step only with {TIMES_PATH_VAR} set")
async def test_time_a_dead_remote(*, desk):
    """The seconds a check and a Start take when one of three remotes is gone and the others answer at once."""
    world = World(desk=desk, cell="one dead remote", number=0)
    world.add(*THREE)
    await world.at_next()
    world["beta"].die()
    checked, check_seconds = await _timed(world.check)
    started, start_seconds = await _timed(world.start)
    assert checked.repositories["beta"] == "unreachable" and started.repositories == {"beta": "failed"}, started.line
    _write_times(repositories=len(THREE), dead=1, check=check_seconds, start=start_seconds)


async def _timed(act: Callable[[], Awaitable[Step]]) -> tuple[Step, float]:
    begun = time.perf_counter()
    step = await act()
    return step, round(time.perf_counter() - begun, 2)


def _write_times(**figures: float) -> None:
    with Path(os.environ[TIMES_PATH_VAR]).open("a", encoding="utf-8") as times:
        times.write(json.dumps({**figures, "cowork": cowork.__file__}) + "\n")
