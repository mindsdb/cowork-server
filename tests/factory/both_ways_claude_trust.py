"""Claude Code folder trust, both ways: a Build agent of a Project with seventeen repositories and two extra folders,
through the routes the window and desktop main call, at one commit's code.

``CELLS`` names every cell by its inputs (``TrustCell``), and ``capture`` runs each cell through the routes of the
commit whose ``cowork`` package it imports. test_claude_trust_both_ways.py holds the head's run to the base's, which it
reads from a fixture this module wrote in an export of the base commit (git archive, with this module and its test
copied in). Each cell gets a Project of its own, since a save replaces only the answers it names.

The Project's repositories (``repo_01`` to ``repo_17``, the working repository ``repo_01``), its two extra folders and
the six answer sets are the desktop run's (cowork's tests/helpers/claudeTrustBothWays.ts), each in a Claude Code tab
and in a Codex tab, and one more Claude Code cell declines ``repo_05`` after the go. A cell, in order:

- saves its answers through the claude-trust PUT the window calls, and records the status, which is 404 at a commit
  with no such route;
- records the go check's extra folders and its ``claude_trust``, which is None at a commit whose answer has none;
- prepares the Build's worktrees, one branch folder per repository, the working repository's first;
- records the spawn check's verdict, the PUT's status and refusal, for five spawn lists (``SpawnList``): the exact
  list, one that leaves out only the worktrees whose repository the Project declines, one that leaves out a worktree
  it doesn't decline, one that names a folder the session holds no lease on, and one that names a folder twice. A
  refused spawn writes nothing, so a go tries the next list, and a list after an accepted one takes a fresh go of its
  own. The exact list comes last, and its registration is the one the rest of the cell follows;
- restores the agent after Cowork quit, and records the relaunch's extra folders for the agent's ``--add-dir`` list
  (``extra_dirs``) and its ``claude_trust``;
- in a Claude Code tab, registers the restored process, which then waits on Claude Code's folder-trust prompt until
  desktop main stops it, and records Start again's answer the same way.

Every folder a cell records is a label (``Labels``), not a path: a worktree's or a checkout's repository id, and
``extra:<last part>`` for an extra folder, so the desktop run can map each to its own paths. ``relaunch_dirs`` gives,
per answer set, the restore's ``extra_dirs`` for a Claude Code tab, which the fixture also holds under
``relaunch_dirs``. ``python -m tests.factory.both_ways_claude_trust relaunch-dirs`` prints that map for the code of
this checkout as JSON on stdout (``relaunch_dirs_by_set``).

The module imports only what aaecf5661 already has, and writes out the claude-trust route's path, which it lacks.
"""

import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePath
from typing import Literal, get_args
from uuid import uuid4

import cowork
import httpx
from pydantic import BaseModel, ConfigDict, computed_field
from sqlmodel import Session

from cowork.coding.project_models import RepositoryResource
from cowork.db import session as db_session
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.factory.claude_agent_view import HOOK_TIMEOUT, observe_agent_view
from cowork.factory.contract import (
    FACTORY_PROJECT_EXTRA_FOLDERS_PATH, GO_CHECK_PATH, HOSTED_TAB_PATH, AgentViewPoll, AgentViewSession,
)
from cowork.factory.snapshot import read_factory_state
from cowork.models.project import Project
from cowork.services.project_repositories import ProjectRepositoryService
from cowork.services.projects import ProjectService
from tests.factory.test_codex_tab_handoffs import CODEX
from tests.factory.test_handoff_answers import _branch_start, _gate, _start_item
from tests.factory.test_hosted_tab_relaunch import Agent, exited, relaunch, seq_headers
from tests.factory.test_launch_go import DESKTOP, HARNESS_VERSION, WINDOW
from tests.factory.test_start_box import PICK, START
from tests.factory.test_worktrees import make_repository

#: The claude-trust route the window saves a Project's answers through, written out, since the base has none.
CLAUDE_TRUST_PATH = "/api/v1/factory/projects/{project_id}/claude-trust"
#: The desktop run's repositories, ``repo_01`` to ``repo_17``. A go works in ``repo_01``'s worktree.
REPOSITORIES = tuple(f"repo_{at:02d}" for at in range(1, 18))
WORKING_REPOSITORY = REPOSITORIES[0]
#: The desktop run's two extra folders, by their last part.
EXTRA_FOLDER_NAMES = ("factory-notes", "Prompts Folder")
NOTES, PROMPTS = (f"extra:{name}" for name in EXTRA_FOLDER_NAMES)
#: The folder no session holds a lease on, which one spawn list names.
ELSEWHERE = "elsewhere"
#: The pid of the go's process, and of the restored process after it.
PID = 7474
RESTORED_PID = 7475

Harness = Literal["claude_code", "codex_tab"]
#: What the person answered, as the desktop run's ``answersFor`` names it (``ANSWERS``).
AnswerSet = Literal["unanswered", "all_yes", "one_no", "folder_no", "working_no", "mixed"]
ANSWER_SETS: tuple[AnswerSet, ...] = get_args(AnswerSet)
#: The spawn lists a cell tries, as ``_spawn_lists`` builds them.
SpawnList = Literal["exact", "declined_left_out", "undeclined_left_out", "not_leased", "twice"]
SPAWN_LISTS: tuple[SpawnList, ...] = get_args(SpawnList)
#: The order a cell tries them in: the lists every commit refuses first, and the exact list last.
SPAWN_ORDER: tuple[SpawnList, ...] = ("not_leased", "twice", "undeclined_left_out", "declined_left_out", "exact")

#: The pick a hand-off's card sends for each harness.
PICKS: dict[Harness, dict] = {"claude_code": PICK, "codex_tab": CODEX}
#: The version desktop main sends with each harness's go check and relaunch.
GO_VERSIONS: dict[Harness, str] = {"claude_code": HARNESS_VERSION, "codex_tab": "0.175.0"}

#: The variables test_claude_trust_both_ways.py reads: the file a capture writes, the commit it names, and
#: ``relaunch_dirs`` to run only the cells ``relaunch_dirs`` reads.
OUT_VAR = "CLAUDE_TRUST_BOTH_WAYS_OUT"
COMMIT_VAR = "CLAUDE_TRUST_BOTH_WAYS_COMMIT"
CELLS_VAR = "CLAUDE_TRUST_BOTH_WAYS_CELLS"
TEST_FILE = Path(__file__).with_name("test_claude_trust_both_ways.py")


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)


class TrustAnswers(_Frozen):
    """One answer set: repositories by id and extra folders by label."""

    trusted_resources: tuple[str, ...] = ()
    declined_resources: tuple[str, ...] = ()
    trusted_folders: tuple[str, ...] = ()
    declined_folders: tuple[str, ...] = ()

    def declined_resources_now(self, *, declined_after_go: str | None) -> tuple[str, ...]:
        """The repositories the Project declines once the cell's decline after the go, if any, is saved."""
        return self.declined_resources + ((declined_after_go,) if declined_after_go else ())


def _except(*declined: str) -> tuple[str, ...]:
    return tuple(repository for repository in REPOSITORIES if repository not in declined)


#: The desktop run's answer sets:
#: - unanswered: nothing yet;
#: - all_yes: Trust for every repository and both folders;
#: - one_no: Don't trust for repo_05, Trust for the rest;
#: - folder_no: Don't trust for the Prompts Folder, the rest unanswered;
#: - working_no: Don't trust for repo_01, which the go works in;
#: - mixed: Don't trust for repo_02, repo_09, repo_17 and the notes folder, Trust for the rest.
ANSWERS: dict[AnswerSet, TrustAnswers] = {
    "unanswered": TrustAnswers(),
    "all_yes": TrustAnswers(trusted_resources=REPOSITORIES, trusted_folders=(NOTES, PROMPTS)),
    "one_no": TrustAnswers(trusted_resources=_except("repo_05"), declined_resources=("repo_05",),
                           trusted_folders=(NOTES, PROMPTS)),
    "folder_no": TrustAnswers(declined_folders=(PROMPTS,)),
    "working_no": TrustAnswers(declined_resources=(WORKING_REPOSITORY,)),
    "mixed": TrustAnswers(trusted_resources=_except("repo_02", "repo_09", "repo_17"),
                          declined_resources=("repo_02", "repo_09", "repo_17"), trusted_folders=(PROMPTS,),
                          declined_folders=(NOTES,)),
}


class TrustCell(_Frozen):
    """A Build agent of a Project answered with ``answers``, in a ``harness`` tab, and with ``declined_after_go``
    declined after the go check, before the spawn."""

    harness: Harness
    answers: AnswerSet
    declined_after_go: str | None = None

    @computed_field
    @property
    def id(self) -> str:
        late = f"/declined_after_go={self.declined_after_go}" if self.declined_after_go else ""
        return f"{self.harness}/{self.answers}{late}"


#: Every cell, in the order ``capture`` writes them.
CELLS: tuple[TrustCell, ...] = (
    *(TrustCell(harness="claude_code", answers=answers) for answers in ANSWER_SETS),
    *(TrustCell(harness="codex_tab", answers=answers) for answers in ANSWER_SETS),
    TrustCell(harness="claude_code", answers="all_yes", declined_after_go="repo_05"),
)
#: The cells ``relaunch_dirs`` reads: a Claude Code tab per answer set, with no decline after the go.
RELAUNCH_DIRS_CELLS: tuple[TrustCell, ...] = tuple(
    cell for cell in CELLS if cell.harness == "claude_code" and cell.declined_after_go is None
)


class TrustLabels(_Frozen):
    """A ``claude_trust`` answer with each folder as a label: repositories by id, extra folders as ``extra:<last
    part>``, and each declined repository's checkout by its repository's id."""

    trusted_resources: list[str]
    declined_resources: list[str]
    trusted_folders: list[str]
    declined_folders: list[str]
    declined_checkouts: list[str] = []


class GoSeen(_Frozen):
    """The go check's answer: its extra folders, and its ``claude_trust`` or None where it has none."""

    extra_folders: list[str]
    claude_trust: TrustLabels | None = None


class SpawnVerdict(_Frozen):
    """One spawn list: the spawn's working folder then each other folder it names, and the PUT's status and
    refusal."""

    folders: list[str]
    status: int
    refusal: str | None = None


class RelaunchSeen(_Frozen):
    """A relaunch's answer: its status and refusal, and when it relaunches, the working folder, the ``--add-dir``
    folders (``extra_dirs``) and ``claude_trust``, or None where it has none."""

    status: int
    refusal: str | None = None
    cwd: str | None = None
    extra_dirs: list[str] | None = None
    claude_trust: TrustLabels | None = None


class TrustOutcome(_Frozen):
    """One cell's outcome at one commit."""

    cell: TrustCell
    #: The claude-trust PUT's status for the cell's answers, or None for a set with no answer to save.
    answers_saved: int | None = None
    go: GoSeen
    #: The claude-trust PUT's status for the decline after the go, only in a cell with one.
    declined_after_go: int | None = None
    spawns: dict[SpawnList, SpawnVerdict]
    restore: RelaunchSeen
    #: Start again on the restored process at its trust prompt, only in a Claude Code tab.
    start_again: RelaunchSeen | None = None


def relaunch_dirs(outcomes: Sequence[TrustOutcome]) -> dict[str, list[str]]:
    """Per answer set, the restore's ``extra_dirs`` for a Claude Code tab with no decline after the go."""
    return {outcome.cell.answers: list(outcome.restore.extra_dirs or [])
            for outcome in outcomes if outcome.cell in RELAUNCH_DIRS_CELLS}


class TrustCapture(BaseModel):
    """Every cell's outcome at ``commit``, and the restore's ``extra_dirs`` per answer set (``relaunch_dirs``).
    ``tree`` names the folder that holds the ``cowork`` package, so a run can show it read the export it names."""

    commit: str
    tree: str
    relaunch_dirs: dict[str, list[str]]
    outcomes: list[TrustOutcome]

    def dump(self) -> str:
        return self.model_dump_json(indent=2, exclude_none=True) + "\n"


@dataclass
class Labels:
    """Each folder a cell records, by path, as the label it records: a repository's checkout and each worktree by
    the repository's id, and an extra folder as ``extra:<last part>``. A path it doesn't know is ``other:<last
    part>``."""

    by_path: dict[str, str] = field(default_factory=dict)

    def add(self, path: str | Path, label: str) -> None:
        self.by_path[str(path)] = label
        self.by_path[os.path.realpath(path)] = label

    def of(self, path: str) -> str:
        return self.by_path.get(path) or self.by_path.get(os.path.realpath(path)) or f"other:{PurePath(path).name}"

    def each(self, paths: Sequence[str]) -> list[str]:
        return [self.of(path) for path in paths]

    def trust(self, answer: dict | None) -> TrustLabels | None:
        """An answer's ``claude_trust`` as labels, or None for an answer with none."""
        if answer is None:
            return None
        return TrustLabels(
            trusted_resources=answer["trusted_resources"], declined_resources=answer["declined_resources"],
            trusted_folders=self.each(answer["trusted_folders"]),
            declined_folders=self.each(answer["declined_folders"]),
            declined_checkouts=self.each(answer.get("declined_checkouts", [])),
        )


@dataclass(frozen=True)
class World:
    """What every cell's Project is made of, made once: each repository's checkout by id, the extra folders, and
    the folder no session holds a lease on."""

    checkouts: dict[str, Path]
    extra_folders: tuple[Path, ...]
    elsewhere: Path

    def labels(self) -> Labels:
        labels = Labels()
        for repository, checkout in self.checkouts.items():
            labels.add(checkout, repository)
        for folder in self.extra_folders:
            labels.add(folder, f"extra:{folder.name}")
        return labels


def make_world(root: Path) -> World:
    (root / "checkouts").mkdir(parents=True)
    checkouts = {repository: make_repository(root / "checkouts", repository) for repository in REPOSITORIES}
    extra_folders = tuple(root / "user" / name for name in EXTRA_FOLDER_NAMES)
    for folder in (*extra_folders, root / ELSEWHERE):
        folder.mkdir(parents=True)
    return World(checkouts=checkouts, extra_folders=extra_folders, elsewhere=root / ELSEWHERE)


def _add_project(*, db_uri: str, home: Path, name: str, world: World) -> str:
    """A Project with the world's repositories in their order, and its ID."""
    folder = home / "projects" / name
    folder.mkdir(parents=True)
    with Session(db_session.get_engine(db_uri)) as session:
        project = Project(name=name, path=str(folder))
        session.add(project)
        session.commit()
        project_id = project.id
    with Session(db_session.get_engine(db_uri)) as session:
        scoped = ScopedSession(session, LOCAL_SCOPE)
        project = ProjectService(scoped).get_project(project_id)
        for repository, checkout in world.checkouts.items():
            ProjectRepositoryService(scoped).add_resource(project, RepositoryResource(
                id=repository, name=repository, source_url=f"https://github.com/example/{repository}",
                local_path=str(checkout), default_branch="staging",
            ))
    return str(project_id)


def _answer_body(answers: Sequence[tuple[str, str, bool]]) -> dict:
    return {"answers": [{"kind": kind, "target": target, "trusted": trusted} for kind, target, trusted in answers]}


def _answers(answers: TrustAnswers, *, stored: dict[str, str]) -> list[tuple[str, str, bool]]:
    """The answer set as the claude-trust PUT names its targets: a repository by id, an extra folder by the path the
    Project stored (``stored``, by label)."""
    return [
        *(("repository", repository, True) for repository in answers.trusted_resources),
        *(("repository", repository, False) for repository in answers.declined_resources),
        *(("extra_folder", stored[label], True) for label in answers.trusted_folders),
        *(("extra_folder", stored[label], False) for label in answers.declined_folders),
    ]


@dataclass(frozen=True)
class Go:
    """A Build agent's go: its session, launch seq and conversation, the go check's answer, and its worktrees."""

    session_id: str
    seq: int
    conversation: str
    answer: dict
    worktrees: list[dict]

    @property
    def agent(self) -> Agent:
        return Agent(session_id=self.session_id, launch_seq=self.seq, conversation=self.conversation)


async def _go(client: httpx.AsyncClient, *, db_uri: str, project_id: str, harness: Harness, name: str,
              labels: Labels) -> Go:
    """A Build agent's go on a new work item of the Project, through its hand-off card, the go check and the worktrees
    route, before its spawn. Each worktree gets its repository's label."""
    request = {"request_id": str(uuid4()), "project_id": project_id, "text": "Add retry to the sync job",
               "pick": PICK, "memory_level": None}
    item_id, _ = await _start_item(client, request, "feature")
    await _gate(client, item_id)
    (card,) = [ask for ask in read_factory_state(db_uri=db_uri).open_asks if ask.work_item_id == item_id]
    started = await _branch_start(client, card, pick=PICKS[harness], name=name)
    assert started.status_code == 200, started.text
    session_id = str(uuid4())
    checked = await client.post(GO_CHECK_PATH, headers=DESKTOP, json={
        "ask_id": card.ask_id, "session_id": session_id, "telemetry": "cowork",
        "harness_version": GO_VERSIONS[harness], **({"harness": harness} if harness == "codex_tab" else {}),
    })
    assert checked.status_code == 200, checked.text
    prepared = await client.post("/api/v1/factory/worktrees", headers=WINDOW, json={
        "work_item_id": card.work_item_id, "flow_agent": card.proposal.flow_agent, "ask_id": card.ask_id,
        "opened_seq": card.opened_seq, "session_id": session_id, "expected_holder_session_id": None, "env": {},
    })
    assert prepared.status_code == 200, prepared.text
    worktrees = prepared.json()["worktrees"]
    assert [entry["resource_id"] for entry in worktrees] == list(REPOSITORIES)
    for entry in worktrees:
        labels.add(entry["path"], entry["resource_id"])
    return Go(session_id=session_id, seq=checked.json()["launch_seq"], conversation=str(uuid4()),
              answer=checked.json(), worktrees=worktrees)


def _spawn_lists(go: Go, *, declined: Collection[str], elsewhere: Path) -> dict[SpawnList, list[str]]:
    """The ``extra_dirs`` of each spawn list for ``go``, whose working folder is its first worktree. ``declined`` are
    the repositories the Project declines now. The worktree ``undeclined_left_out`` leaves out is the first other
    worktree whose repository the Project doesn't decline."""
    others = go.worktrees[1:]
    exact = [entry["path"] for entry in others]
    undeclined = next(entry["path"] for entry in others if entry["resource_id"] not in declined)
    return {
        "exact": exact,
        "declined_left_out": [entry["path"] for entry in others if entry["resource_id"] not in declined],
        "undeclined_left_out": [path for path in exact if path != undeclined],
        "not_leased": [*exact, str(elsewhere)],
        "twice": [exact[0], *exact],
    }


async def _spawn(client: httpx.AsyncClient, go: Go, *, harness: Harness, cwd: str, extra_dirs: list[str], pid: int,
                 conversation: str | None = None) -> httpx.Response:
    """Desktop main's spawn receipt for ``go``'s newest launch. A Codex tab's first conversation id hasn't reached
    Cowork yet."""
    return await client.put(HOSTED_TAB_PATH.format(session_id=go.session_id), headers=seq_headers(seq=go.seq), json={
        "harness_session_id": (conversation or go.conversation) if harness == "claude_code" else None,
        "pid": pid, "cwd": cwd, "worktree": go.worktrees[0]["worktree_id"], "extra_dirs": extra_dirs,
        "resume_effort": None, "permission_pick": None, "cowork_tools": "flags",
    })


def _refusal(response: httpx.Response) -> str | None:
    if response.is_success:
        return None
    detail = response.json().get("detail")
    return detail if isinstance(detail, str) else json.dumps(detail, sort_keys=True)


def _relaunch_seen(response: httpx.Response, *, labels: Labels) -> RelaunchSeen:
    if not response.is_success:
        return RelaunchSeen(status=response.status_code, refusal=_refusal(response))
    answer = response.json()
    return RelaunchSeen(
        status=response.status_code, cwd=labels.of(answer["cwd"]), extra_dirs=labels.each(answer["extra_dirs"]),
        claude_trust=labels.trust(answer.get("claude_trust")),
    )


def _waits_on_trust(*, db_uri: str, session_id: str, seq: int, pid: int) -> None:
    """Claude Code's agent list leaves the process off for longer than the hook timeout, as at its folder-trust
    prompt."""
    now = datetime.now(UTC) + HOOK_TIMEOUT * 2
    observe_agent_view(db_uri=db_uri, now=now, poll=AgentViewPoll(polled_at=now, sessions=[
        AgentViewSession(session_id=session_id, launch_seq=seq, pid=pid, spawned_at=now - HOOK_TIMEOUT * 2, row=None),
    ]))


async def _cell(client: httpx.AsyncClient, *, db_uri: str, home: Path, world: World, cell: TrustCell,
                at: int) -> TrustOutcome:
    labels = world.labels()
    project_id = _add_project(db_uri=db_uri, home=home, name=f"trust-{at}", world=world)
    saved = await client.put(FACTORY_PROJECT_EXTRA_FOLDERS_PATH.format(project_id=project_id), headers=START,
                             json={"folders": [str(folder) for folder in world.extra_folders]})
    assert saved.status_code == 200, saved.text
    stored = {f"extra:{PurePath(folder).name}": folder for folder in saved.json()["folders"]}
    for label, folder in stored.items():
        labels.add(folder, label)
    trust_path = CLAUDE_TRUST_PATH.format(project_id=project_id)
    answers = ANSWERS[cell.answers]
    named = _answers(answers, stored=stored)
    answers_saved = None
    if named:
        answers_saved = (await client.put(trust_path, headers=START, json=_answer_body(named))).status_code
    gos = iter(range(len(SPAWN_ORDER)))

    async def go() -> Go:
        return await _go(client, db_uri=db_uri, project_id=project_id, harness=cell.harness,
                         name=f"trust-{at}-{next(gos)}", labels=labels)

    current = await go()
    seen = GoSeen(extra_folders=labels.each(current.answer["extra_folders"]),
                  claude_trust=labels.trust(current.answer.get("claude_trust")))
    declined_after_go = None
    if cell.declined_after_go is not None:
        declined_after_go = (await client.put(trust_path, headers=START, json=_answer_body(
            [("repository", cell.declined_after_go, False)],
        ))).status_code
    declined = answers.declined_resources_now(declined_after_go=cell.declined_after_go)
    working = current.worktrees[0]["path"]
    verdicts: dict[SpawnList, SpawnVerdict] = {}
    registered = False
    for name in SPAWN_ORDER:
        if registered:
            # The go's process registered, so the next list takes a fresh go.
            current = await go()
            working = current.worktrees[0]["path"]
        extra_dirs = _spawn_lists(current, declined=declined, elsewhere=world.elsewhere)[name]
        put = await _spawn(client, current, harness=cell.harness, cwd=working, extra_dirs=extra_dirs, pid=PID)
        verdicts[name] = SpawnVerdict(folders=labels.each([working, *extra_dirs]), status=put.status_code,
                                      refusal=_refusal(put))
        registered = put.is_success
    assert verdicts["exact"].status == 204, verdicts["exact"]

    # Cowork quits with the agent's process running, and its next start restores the agent.
    await exited(client=client, agent=current.agent, quitting=True, exit_code=None, pid=PID)
    restored = await relaunch(client=client, session_id=current.session_id, intent="restore", seq=current.seq)
    restore = _relaunch_seen(restored, labels=labels)
    start_again = None
    if cell.harness == "claude_code" and restored.is_success:
        answer = restored.json()
        back = Go(session_id=current.session_id, seq=answer["launch_seq"], conversation=answer["harness_session_id"],
                  answer=answer, worktrees=current.worktrees)
        put = await _spawn(client, back, harness=cell.harness, cwd=answer["cwd"], extra_dirs=answer["extra_dirs"],
                           pid=RESTORED_PID)
        assert put.status_code == 204, put.text
        # The restored process waits on Claude Code's folder-trust prompt, and desktop main stops it, keeping its
        # folders, once the person answered the question.
        _waits_on_trust(db_uri=db_uri, session_id=back.session_id, seq=back.seq, pid=RESTORED_PID)
        await exited(client=client, agent=back.agent, quitting=True, exit_code=None, pid=RESTORED_PID)
        again = await relaunch(client=client, session_id=back.session_id, intent="start_again", seq=back.seq)
        start_again = _relaunch_seen(again, labels=labels)
    return TrustOutcome(
        cell=cell, answers_saved=answers_saved, go=seen, declined_after_go=declined_after_go,
        spawns={name: verdicts[name] for name in SPAWN_LISTS}, restore=restore, start_again=start_again,
    )


async def capture(*, client: httpx.AsyncClient, home: Path, db_uri: str, root: Path, commit: str,
                  cells: Sequence[TrustCell] = CELLS) -> TrustCapture:
    """The outcome of each of ``cells`` at the code this process imports, under ``commit``'s name. ``root`` is an
    empty folder the run makes its checkouts and folders in."""
    world = make_world(root)
    async with client:
        outcomes = [await _cell(client, db_uri=db_uri, home=home, world=world, cell=cell, at=at)
                    for at, cell in enumerate(cells)]
    return TrustCapture(commit=commit, tree=Path(cowork.__path__[0]).parent.name,
                        relaunch_dirs=relaunch_dirs(outcomes), outcomes=outcomes)


def capture_cells() -> tuple[TrustCell, ...]:
    """The cells a capture runs: ``RELAUNCH_DIRS_CELLS`` when ``CELLS_VAR`` says ``relaunch_dirs``, else every cell."""
    return RELAUNCH_DIRS_CELLS if os.environ.get(CELLS_VAR) == "relaunch_dirs" else CELLS


def relaunch_dirs_by_set() -> dict[str, list[str]]:
    """Per answer set, the restore relaunch's ``extra_dirs`` labels for a Claude Code tab at the code this checkout
    holds. The capture runs in a pytest process of its own, whose test fixtures give it a store, and whose output goes
    to stderr."""
    root = TEST_FILE.parents[2]
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "capture.json"
        env = {**os.environ, OUT_VAR: str(out), COMMIT_VAR: "relaunch-dirs", CELLS_VAR: "relaunch_dirs"}
        subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
             f"{TEST_FILE.relative_to(root)}::test_the_capture_writes_this_commits_outcomes"],
            cwd=root, env=env, stdout=sys.stderr, check=True,
        )
        return TrustCapture.model_validate_json(out.read_text(encoding="utf-8")).relaunch_dirs


if __name__ == "__main__":
    if sys.argv[1:] != ["relaunch-dirs"]:
        sys.exit("usage: python -m tests.factory.both_ways_claude_trust relaunch-dirs")
    print(json.dumps(relaunch_dirs_by_set()))
