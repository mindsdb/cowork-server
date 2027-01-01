"""Real launches of every Factory agent for the user's standards, both ways, through the routes desktop calls.

A case is one harness (Claude Code, a Codex tab or a Codex · MindsHub engine session), one of the seven flow agents,
and Memory on or off (``CASES``). Cowork starts the coordinator only in a hosted tab, so the engine has no coordinator
case. Each case runs in a Cowork home of its own, with the user's profile and rules and the Project's rules and lessons
planted, and records the text its agent gets at its go and at its relaunch (``StandardsLaunch``):

- A hosted tab's go is the go check's ``memory_md`` for a go on the store's work item, or on none for the
  coordinator. Its relaunch is the ``memory_md`` the relaunch route answers when Cowork restores the agent after a
  quit, its process registered and its exit sent as desktop main sends them. A writer that a go launched starts only
  in the branch folders its go prepared, which need a repository, so the case relaunches a second launch, recorded
  as the go check records one with no go.
- An engine session's go is the go's ``memory_md``, which stays empty, and the instructions its runtime composes when
  it opens (``launch_memory.engine_memory_instructions``). Cowork never relaunches an engine session: its runtime
  composes those instructions again each time it opens, after a restart too, so its relaunch is that second open.

A team source adds to either side: ``add_team_source`` commits files to a real repository, adds it to the desktop's
Code store as the Skills Library does, and switches some of them on for the Project. A base from before a team source
could supply standards lists only instruction files, so only those can be switched on there.

``run_anton_case`` records the same for Anton, whose agents get the user's standards at each turn rather than at a go
or a relaunch (``AntonTurn``): a Start work agent and the Build its hand-off starts, each at its go's first turn and at
its next one, with every standard saved or none.

Nothing a case records names a session id, a path or a time. The work item's id, a new UUID in each store, and its
short form stand as placeholders, so a capture holds each text as the agent got it otherwise.

test_standards_both_ways.py runs it at the head, after it saves all three standards through the route desktop calls,
or saves none. The same module ran in an export of the tree that adds the fixture
fixtures/standards_launches_4ce9ed78f.json, with no standard saved, to capture it: run there as a test file, with
STANDARDS_BOTH_WAYS_CAPTURE naming the fixture's path and STANDARDS_BOTH_WAYS_COMMIT the factory-m0 commit the tree
merged in last, ``test_capture_launches`` runs every case and writes the fixture once all of them ran. That commit
names the fixture but doesn't produce it: an export of 4ce9ed78f gives the Claude Code texts without this tree's plan
mode lines.

Anton's turns have a fixture of their own, so the one above keeps its cases. Run the module the same way in an export
of the base, with ANTON_STANDARDS_BOTH_WAYS_CAPTURE naming the fixture's path and STANDARDS_BOTH_WAYS_COMMIT the
base's commit, and ``test_capture_anton_turns`` writes it once every case ran. Either capture also takes
STANDARDS_BOTH_WAYS_TEAM_SOURCE=1, which switches a team source's AGENTS.md on before each case, to show what the
base does with one.
"""

import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Literal, NamedTuple, get_args
from uuid import uuid4

import httpx
import pytest
from pydantic import BaseModel, ConfigDict
from sqlmodel import select

from cowork.coding.project_models import CodeProject
from cowork.coding.project_store import CodeProjectStore
from cowork.coding.skill_library import SkillLibraryService
from cowork.coding.skill_models import ProjectSkillSource
from cowork.common.paths import desktop_coding_root, rejoined_path
from cowork.db import session as db_session
from cowork.dev_setup import run_dev_setup
from cowork.factory import launch_routes
from cowork.factory.anton_launch import anton_turn_workspace
from cowork.factory.contract import GO_CHECK_PATH, HOSTED_TAB_PATH, GoCheckAnswer, GoCheckRequest, StartHarness
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event
from cowork.factory.events import SessionLaunching, SessionLaunchingData
from cowork.factory.go_records import GoPick
from cowork.factory.launch_memory import engine_memory_instructions
from cowork.factory.launches import use_go_in_transaction
from cowork.factory.models import FactoryWorkItemRow
from cowork.factory.work_item_contracts import FlowAgent, WorkKind, short_work_item_id
from cowork.factory.write_path import write_transaction, writer_lock
from tests.factory.test_anton_launch import _go as anton_go
from tests.factory.test_anton_launch import _opening, starts  # noqa: F401 - starts is the Anton capture's fixture
from tests.factory.test_codex_tab import CODEX_PICK, codex_check, codex_spawn, exit_tab
from tests.factory.test_engine_launch import _prepare
from tests.factory.test_handoff_answers import _branch_start, _gate, _only_card
from tests.factory.test_handoff_engine_roles import prepare
from tests.factory.test_hosted_tab_relaunch import Agent, exited, relaunch, seq_headers, spawned, started
from tests.factory.test_launch_go import (  # noqa: F401 - store is the capture's fixture
    ASK,
    DESKTOP,
    OWNER,
    PICK,
    Store,
    _client,
    _session,
    check,
    plant_memory,
    store,
    store_go_directly,
)
from tests.factory.test_standards import _save_all
from tests.factory.test_start_box import api, body  # noqa: F401 - the Anton capture's fixtures
from tests.factory.test_writer_relaunch import repository  # noqa: F401 - the Anton capture's fixture
from tests.test_coding_skill_library import git
from tests.test_coding_skill_library import repository as make_team_repository

#: The harnesses a case runs its agent on, in ``CASES`` order.
HARNESSES: tuple[StartHarness, ...] = ("claude_code", "codex_tab", "codex_engine")
#: The engine session's own developer instructions, which its runtime composes after the frame.
ENGINE_INSTRUCTIONS = "Keep each commit to one change, and run the tests before it."
#: The kind the store's work item, which has none, takes before each agent's go: one whose flow holds the agent. The
#: frame of Start work on a work item with no kind has its own test (test_launch_frame.py).
_KINDS: dict[FlowAgent, WorkKind] = {
    "start_work": "feature", "build": "feature", "review": "feature", "debug": "debug", "answer": "general",
    "pr_review": "pr_review",
}
#: The capture's settings: the fixture's path, and the commit the run is at.
CAPTURE_PATH_VAR = "STANDARDS_BOTH_WAYS_CAPTURE"
CAPTURE_COMMIT_VAR = "STANDARDS_BOTH_WAYS_COMMIT"
ANTON_CAPTURE_PATH_VAR = "ANTON_STANDARDS_BOTH_WAYS_CAPTURE"
#: Set, it switches a team source's instruction file on before each captured case.
CAPTURE_TEAM_SOURCE_VAR = "STANDARDS_BOTH_WAYS_TEAM_SOURCE"
#: The name a case's team source has in the Skills Library.
TEAM_SOURCE_NAME = "Team standards"


class StandardsCase(BaseModel):
    """One flow agent on one harness, with Memory on or off."""

    model_config = ConfigDict(frozen=True)

    harness: StartHarness
    flow_agent: FlowAgent
    memory_enabled: bool


class StandardsLaunch(BaseModel):
    """The text a case's agent got at one step."""

    case: StandardsCase
    step: Literal["go", "relaunch"]
    #: The go check's or the relaunch's ``memory_md``. None at an engine session's relaunch, which answers none.
    memory_md: str | None
    #: The instructions an engine session's runtime composed when it opened; None in a hosted tab.
    engine_instructions: str | None


class StandardsLaunches(BaseModel):
    """A fixture: every case's go and relaunch in ``CASES`` order, with the factory-m0 commit their tree merged in
    last."""

    commit: str
    launches: list[StandardsLaunch]


CASES = [
    StandardsCase(harness=harness, flow_agent=flow_agent, memory_enabled=enabled)
    for harness in HARNESSES for flow_agent in get_args(FlowAgent) for enabled in (True, False)
    # A sub-session's go needs its parent (tests/factory/test_sub_sessions.py).
    if flow_agent != "sub_session" and (harness != "codex_engine" or flow_agent != "coordinator")
]


def case_id(case: StandardsCase) -> str:
    return f"{case.harness}-{case.flow_agent}-memory-{'on' if case.memory_enabled else 'off'}"


def standards_fixture(*, commit: str, launches: list[StandardsLaunch]) -> StandardsLaunches:
    """``launches`` as a fixture, in ``CASES`` order, each case's go before its relaunch."""
    order = {case: index for index, case in enumerate(CASES)}
    return StandardsLaunches(
        commit=commit, launches=sorted(launches, key=lambda launch: (order[launch.case], launch.step)),
    )


def _pick(case: StandardsCase) -> GoPick:
    """The pick the user clicked Start on for ``case``'s agent."""
    if case.harness == "claude_code":
        return PICK.model_copy(update={"flow_agent": case.flow_agent})
    if case.harness == "codex_tab":
        return CODEX_PICK.model_copy(update={"flow_agent": case.flow_agent})
    return GoPick(flow_agent=case.flow_agent, harness="codex_engine", mode="manual")


def _fit_kind(store: Store, flow_agent: FlowAgent) -> None:
    """Give the store's work item, the only one in its project, a kind whose flow holds ``flow_agent``, as the agent's
    frame requires."""
    kind = _KINDS.get(flow_agent)
    if kind is not None:
        with write_transaction(db_uri=store.db_uri) as db:
            db.exec(select(FactoryWorkItemRow).where(
                FactoryWorkItemRow.owner_user_id == OWNER, FactoryWorkItemRow.project_id == store.project_id,
            )).one().work_kind = kind


def _engine_instructions(store: Store, *, session_id: str) -> str:
    """The instructions the engine session's runtime composes when it opens (``coding.runtime``)."""
    return engine_memory_instructions(
        db_uri=store.db_uri, session_id=session_id, project_id=store.project_id, instructions=ENGINE_INSTRUCTIONS,
    )


async def _go(*, client: httpx.AsyncClient, store: Store, case: StandardsCase) -> tuple[StandardsLaunch, str]:
    """The text ``case``'s agent gets at its go, and the session the go launched."""
    store_go_directly(store, pick=_pick(case), go_by="click", on_work_item=case.flow_agent != "coordinator")
    session_id = _session()
    if case.harness == "codex_engine":
        request = GoCheckRequest(
            ask_id=ASK, session_id=session_id, telemetry="cowork", harness_version=None, harness="codex_engine",
        )
        # As engine_launch.launch_engine binds the go before the engine's task starts.
        with writer_lock(db_uri=store.db_uri), write_transaction(db_uri=store.db_uri) as db:
            answer = use_go_in_transaction(
                session=db, request=request, memory_md="", extra_folders=[], library_folders=[],
            )
        assert isinstance(answer, GoCheckAnswer), answer
        instructions = _engine_instructions(store, session_id=session_id)
        return StandardsLaunch(
            case=case, step="go", memory_md=answer.memory_md, engine_instructions=instructions,
        ), session_id
    sent = check if case.harness == "claude_code" else codex_check
    response = await sent(client, session_id=session_id)
    assert response.status_code == 200, response.text
    return StandardsLaunch(
        case=case, step="go", memory_md=response.json()["memory_md"], engine_instructions=None,
    ), session_id


async def _restored(*, client: httpx.AsyncClient, store: Store, case: StandardsCase) -> StandardsLaunch:
    """The text the relaunch route answers when Cowork restores ``case``'s hosted agent after a quit."""
    pick = _pick(case)
    work_item_id = None if case.flow_agent == "coordinator" else store.work_item_id
    agent = Agent(session_id=_session(), launch_seq=0, conversation=str(uuid4()))
    seq = append_event(db_uri=store.db_uri, event=SessionLaunching(
        user_id=OWNER, project_id=store.project_id, session_id=agent.session_id, work_item_id=work_item_id,
        harness=case.harness, source="launcher", data=SessionLaunchingData(
            name=f"{case.flow_agent}-restored", flow_agent=case.flow_agent, launch_mode=pick.launch_mode,
            model=pick.model, effort=pick.effort, ultracode=pick.ultracode, mode=pick.mode,
        ),
    )).row.seq
    if case.harness == "claude_code":
        await spawned(client=client, agent=agent, seq=seq)
        started(store=store, agent=agent, work_item_id=work_item_id)
        await exited(client=client, agent=agent, quitting=True, seq=seq)
    else:
        put = await client.put(
            HOSTED_TAB_PATH.format(session_id=agent.session_id), headers=seq_headers(seq=seq), json=codex_spawn(),
        )
        assert put.status_code == 204, put.text
        await exit_tab(client, session_id=agent.session_id, seq=seq, quitting=True, exit_code=None)
    response = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=seq)
    assert response.status_code == 200, response.text
    return StandardsLaunch(case=case, step="relaunch", memory_md=response.json()["memory_md"], engine_instructions=None)


async def run_standards_case(
    *, client: httpx.AsyncClient, store: Store, case: StandardsCase, stored_memory_enabled: Callable[[str], None],
) -> list[StandardsLaunch]:
    """Plant the user's memory, turn Memory on or off as ``case`` says, and record its agent's go and relaunch."""
    plant_memory(store)
    stored_memory_enabled("true" if case.memory_enabled else "false")
    _fit_kind(store, case.flow_agent)
    go, session_id = await _go(client=client, store=store, case=case)
    if case.harness == "codex_engine":
        # Its runtime opening again, as after Cowork restarts.
        again = StandardsLaunch(
            case=case, step="relaunch", memory_md=None,
            engine_instructions=_engine_instructions(store, session_id=session_id),
        )
    else:
        again = await _restored(client=client, store=store, case=case)
    return [_without_work_item_id(launch, work_item_id=store.work_item_id) for launch in (go, again)]


def _without_work_item_id(launch: StandardsLaunch, *, work_item_id: str) -> StandardsLaunch:
    """``launch`` with its work item's id, a new UUID in each store, and that id's short form named by placeholders."""

    def named(text: str | None) -> str | None:
        if text is None:
            return None
        return text.replace(work_item_id, "<work item id>").replace(short_work_item_id(work_item_id), "<short id>")

    return launch.model_copy(update={
        "memory_md": named(launch.memory_md), "engine_instructions": named(launch.engine_instructions),
    })


class TeamSource(NamedTuple):
    """A team's repository, added to the desktop's Code store as a source."""

    library: SkillLibraryService
    source_id: str
    repo: Path
    project_id: str

    def revision(self) -> str:
        return self.library.store.get(self.source_id).applied_revision

    def switch_on(self, paths: Sequence[str]) -> None:
        """Switch exactly ``paths`` on for the Project, as Project settings saves them."""
        self.library.set_project_items(self.project_id, self.source_id, list(paths))

    def leave_on(self, paths: Sequence[str]) -> None:
        """Have ``paths`` on for the Project without the checks a save makes, as an older Cowork saved them."""

        def bind(project: CodeProject) -> None:
            project.skill_sources = [ProjectSkillSource(source_id=self.source_id, enabled_paths=list(paths))]

        self.library.projects.update(self.project_id, bind)

    def fetch(self, files: Mapping[str, bytes]) -> None:
        """Commit ``files`` and fetch the commit, which stays unapplied."""
        commit_files(self.repo, files)
        self.library.refresh(self.source_id)

    def apply(self, files: Mapping[str, bytes]) -> None:
        """Commit ``files``, fetch the commit and Apply it."""
        self.fetch(files)
        self.library.apply_update(self.source_id)


def commit_files(repo: Path, files: Mapping[str, bytes]) -> None:
    for path, content in files.items():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_bytes(content)
    git(repo, "add", ".")
    git(repo, "commit", "-m", "The team's files")


def add_team_source(
    *, root: Path, db_uri: str, project_id: str, files: Mapping[str, bytes], monkeypatch: pytest.MonkeyPatch,
    name: str = TEAM_SOURCE_NAME,
) -> TeamSource:
    """A repository under ``root`` that holds ``files``, added as the source ``name``, with nothing switched on."""
    # The Code store's Projects are the desktop store's, where the case's Project lives.
    monkeypatch.setattr(db_session.settings.database, "uri", db_uri)
    repo = make_team_repository(root, name.lower().replace(" ", "-"))
    commit_files(repo, files)
    coding = desktop_coding_root()
    library = SkillLibraryService(coding, CodeProjectStore(coding))
    source = library.add(str(repo), git(repo, "branch", "--show-current"), name)
    return TeamSource(library=library, source_id=source.id, repo=repo, project_id=project_id)


class AntonTurn(BaseModel):
    """The standards one of an Anton agent's turns adds to its system prompt (``AntonTurnWorkspace.standards``)."""

    flow_agent: FlowAgent
    #: Whether the user has every standard saved, or none.
    standards_saved: bool
    turn: Literal["first", "next"]
    standards: str


class AntonTurns(BaseModel):
    """Anton's fixture: every case's turns in the order they ran, with the commit they ran at."""

    commit: str
    turns: list[AntonTurn]


#: The agents an Anton case starts, in order: a first agent, and the writer its hand-off starts.
ANTON_AGENTS: tuple[FlowAgent, ...] = ("start_work", "build")


@pytest.fixture
def anton_store(factory_home, empty_factory_database) -> str:
    """The desktop's one store, which holds the chats and the Factory. Ask for it before ``api``."""
    db_uri = run_dev_setup()
    assert db_uri == factory_home.db_uri
    return db_uri


async def run_anton_case(
    *, client: httpx.AsyncClient, factory_home, body: dict, pick: dict, monkeypatch: pytest.MonkeyPatch,
    standards_saved: bool, between_turns: Callable[[], None] = lambda: None,
) -> list[AntonTurn]:
    """Start a Start work agent on Anton and then Build through its hand-off, and record what each gets at its go's
    first turn and at its next one. ``between_turns`` runs before each next turn."""
    db_uri = factory_home.db_uri
    if standards_saved:
        _save_all(db_uri)
    texts: dict[str, str] = {}

    def standards_of(session_id: str) -> str:
        with anton_turn_workspace(db_uri=db_uri, conversation_id=session_id, project_id=body["project_id"]) as workspace:
            assert workspace is not None
            return workspace.standards

    async def send(*, turn, ui_locale):
        texts[turn.conversation] = standards_of(turn.conversation)

    async def turns(*, flow_agent: FlowAgent, receipt: dict, session_id: str) -> list[AntonTurn]:
        launched = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=anton_go(receipt, session_id))
        assert launched.status_code == 200, launched.text
        between_turns()
        return [
            AntonTurn(flow_agent=flow_agent, standards_saved=standards_saved, turn="first", standards=texts[session_id]),
            AntonTurn(flow_agent=flow_agent, standards_saved=standards_saved, turn="next",
                      standards=standards_of(session_id)),
        ]

    monkeypatch.setattr(launch_routes, "start_anton_turn", send)
    reader, build = _session(), _session()
    receipt = await _opening(client, {**body, "work_kind": "feature"}, pick)
    await _prepare(client=client, receipt=receipt, session_id=reader)
    recorded = await turns(flow_agent="start_work", receipt=receipt, session_id=reader)
    await _gate(client, receipt["id"])
    card = _only_card(factory_home)
    assert (await _branch_start(client, card, pick=pick)).status_code == 200
    assert (await prepare(client, card, build)).status_code == 200
    return recorded + await turns(
        flow_agent="build", receipt={"proposal_ask_id": card.ask_id}, session_id=build,
    )


_captured: list[StandardsLaunch] = []
_captured_anton: list[AntonTurn] = []


def _capture_team_source(*, root: Path, db_uri: str, project_id: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Switch a team source's AGENTS.md on for the case's Project, when the capture asks for one."""
    if CAPTURE_TEAM_SOURCE_VAR in os.environ:
        add_team_source(
            root=root, db_uri=db_uri, project_id=project_id, files={"AGENTS.md": b"Ask before you add a dependency.\n"},
            monkeypatch=monkeypatch,
        ).switch_on(["AGENTS.md"])


@pytest.fixture(scope="module")
def _capture_file():
    """Write the fixture once every case ran, and nothing when one failed or was left out."""
    yield
    if len(_captured) == 2 * len(CASES):
        fixture = standards_fixture(commit=os.environ[CAPTURE_COMMIT_VAR], launches=_captured)
        rejoined_path(os.environ[CAPTURE_PATH_VAR]).write_text(fixture.model_dump_json(indent=2) + "\n", encoding="utf-8")


@pytest.mark.skipif(CAPTURE_PATH_VAR not in os.environ, reason=f"captures the fixture only with {CAPTURE_PATH_VAR} set")
@pytest.mark.parametrize("case", CASES, ids=case_id)
async def test_capture_launches(store, stored_memory_enabled, monkeypatch, tmp_path, _capture_file, case):  # noqa: F811
    # The relaunch route and the engine's go act for the signed-in account.
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    _capture_team_source(root=tmp_path, db_uri=store.db_uri, project_id=store.project_id, monkeypatch=monkeypatch)
    async with _client() as client:
        _captured.extend(await run_standards_case(
            client=client, store=store, case=case, stored_memory_enabled=stored_memory_enabled,
        ))


@pytest.fixture(scope="module")
def _anton_capture_file():
    """Write Anton's fixture once both of its cases ran, and nothing when one failed or was left out."""
    yield
    if len(_captured_anton) == 2 * 2 * len(ANTON_AGENTS):
        fixture = AntonTurns(commit=os.environ[CAPTURE_COMMIT_VAR], turns=_captured_anton)
        rejoined_path(os.environ[ANTON_CAPTURE_PATH_VAR]).write_text(
            fixture.model_dump_json(indent=2) + "\n", encoding="utf-8",
        )


@pytest.mark.skipif(
    ANTON_CAPTURE_PATH_VAR not in os.environ, reason=f"captures Anton's fixture only with {ANTON_CAPTURE_PATH_VAR} set",
)
@pytest.mark.parametrize("standards_saved", [False, True], ids=["no-standards", "standards"])
async def test_capture_anton_turns(
    anton_store, api, body, starts, repository, factory_home, monkeypatch, tmp_path,  # noqa: F811
    _anton_capture_file, standards_saved,
):
    _capture_team_source(root=tmp_path, db_uri=anton_store, project_id=body["project_id"], monkeypatch=monkeypatch)
    async with api as client:
        _captured_anton.extend(await run_anton_case(
            client=client, factory_home=factory_home, body=body, pick=starts, monkeypatch=monkeypatch,
            standards_saved=standards_saved,
        ))
