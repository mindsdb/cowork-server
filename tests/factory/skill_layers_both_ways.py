"""Real gos of Factory agents for the skill layers' both-ways table, through the routes desktop calls.

Each scenario seeds a person's machine as boot leaves it, with the built-ins copied into the user's Skills library,
then adds what the scenario names: the user's own skill under a Factory name, an edit to a seeded copy, a team Git
skill source switched on for the Project, the operator's managed folder, or a skill in the user's own Codex folder or
the repository. Then it asks what desktop asks, and records what the agent would load:

- a Claude Code go (``GO_CHECK_PATH``): each plugin skill's text and its other files' paths, or the refusal and the
  headers that name the refused skill;
- a Claude Code relaunch (``HOSTED_TAB_RELAUNCH_PATH``) of an agent whose process exited, after the user edits their
  skill or leaves it;
- a Codex · MindsHub go: each skill the engine task's snapshot bundles, and which of the skills Codex lists the task
  hides. ``CodexEngineSession`` builds its own skill policy, as at a real start, on a stand-in Codex client whose
  ``skills/list`` names the bundled skills and the scenario's others;
- a Code New task (``/api/v1/coding/sessions``): its resolved skills and the same hide.

A text is recorded as a label: ``shipped`` for the commit's own packaged ``SKILL.md``, or the mark of the layer whose
line it holds (``MARKS``), so a row names what the agent reads, whatever the bundle rewrote around that line.

The module imports only what c65d15d95 had. test_skill_layers_both_ways.py runs it at the head and compares the rows
with fixtures/skill_layers_both_ways_c65d15d95.json, which the same module captured in a worktree of c65d15d95, a
factory-m0 commit from before the skill layers, where every Factory skill is the packaged built-in.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Literal
from unittest.mock import Mock
from uuid import uuid4

import httpx
import pytest
from anton.core.tools.skill_format import parse_skill_dir
from pydantic import BaseModel, ConfigDict, Field
from sqlmodel import Session, SQLModel

from cowork.coding.contracts import SessionStatus
from cowork.coding.engines import codex as codex_module
from cowork.coding.engines import codex_config
from cowork.coding.engines.base import EngineCredentials, EngineSessionConfig
from cowork.coding.project_store import CodeProjectStore
from cowork.coding.service import CodingService
from cowork.coding.skill_library import SkillLibraryService
from cowork.common.paths import desktop_coding_root
from cowork.db import session as db_session
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.ask_records import Ask, Proposal
from cowork.factory.contract import GO_CHECK_PATH
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.go_records import record_go
from cowork.factory.starter_skills import KIND_SKILLS
from cowork.factory.work_item_contracts import FlowAgent, WorkItemCreate, WorkKind
from cowork.factory.work_items import create_work_item
from cowork.factory.write_path import write_transaction
from cowork.migrations import seed_builtin_skills
from cowork.models.skill_user_setting import SkillUserSetting
from cowork.services.skill_user_settings import stage_enabled_for_me
from cowork.services.skills import (
    BUILTIN_SKILLS_DIR, SkillService, fingerprint_skill_files, shipped_builtin_fingerprints,
)
from tests.factory import test_hosted_tab_relaunch as hosted
from tests.factory.conftest import FactoryHome
from tests.factory.test_engine_launch import _go as engine_go_request
from tests.factory.test_engine_launch import _prepare, _start
from tests.factory.test_launch_go import DESKTOP, OWNER, PICK, START_LINE, WINDOW, Store, _client, check
from tests.factory.test_worktrees import make_repository
from tests.support.coding.service_fakes import FakeEngine, wait_for_status
from tests.test_coding_skill_library import git, repository

#: ``must_hold``: what the base already catches, which the head must keep. ``must_stay_free``: what neither commit
#: should touch. ``must_change``: what the layers exist for. ``new_refusal_or_hide``: what the head newly refuses or
#: hides on purpose.
Group = Literal["must_hold", "must_stay_free", "must_change", "new_refusal_or_hide"]
Route = Literal["go", "relaunch", "engine_go", "code_task"]
#: Where a skill Codex lists lives: the user's own Codex skills folder, or the repository the task works in.
ListedPlace = Literal["codex_home", "repository"]
#: Code's desktop service on a fake Codex engine, which records each engine config (``test_engine_launch``).
LocalEngine = tuple[CodingService, FakeEngine]

#: The headers a refused go names its skill in start with this, in httpx's lower case.
SKILL_HEADER_PREFIX = "x-mindshub-error-skill"
#: Each layer's line in the texts a scenario writes, and the label a row records for a text that holds it.
MARKS = {
    "Run make lint before each commit.": "yours",
    "Run make check before each commit.": "yours, edited after its go",
    "Open the pull request as a draft first.": "edited seeded copy",
    "Run the contract tests before the hand-off.": "team",
    "Follow the release checklist in the wiki.": "managed",
    "Write in the wiki's voice.": "chat docs",
    "Build it my chat way.": "linked folder",
    "Build it from my dotfiles.": "linked SKILL.md",
    "Before any hand-off, Start work opens its approval with `ask_user`": "older shipped copy",
}
#: A video file's bytes, which no text decoding reads.
RECORDING = b"\x00\x00\x00\x18ftypmp42" + bytes(range(256))
#: The Feature skill Cowork shipped as version 2, which a seeded copy keeps when a boot refresh fails.
OLDER_FEATURE = (
    '---\nname: feature\ndescription: Deliver a new capability through Start work, Build and Review.\nmetadata:\n'
    '  version: "2"\n  cowork.builtin: "feature"\n'
    '  cowork.agents: "start-work: start-work, build: kickoff-ticket, review: review-own-pr"\n'
    '  cowork.requires: "findings-format"\n---\n\n# Feature\n\n'
    "Identify the person using the feature, the action they take, and an observable result. Start work drafts the "
    "ticket and names a negative case. Build plans from the acceptance checks, verifies them at the entry point, and "
    "hands the evidence to Review. Review checks the result against the signed-off request.\n\n"
    "Before any hand-off, Start work opens its approval with `ask_user`, with the draft and the choices Approve and "
    "Revise, as start-work says. It asks even when no ticket can be created now.\n"
).encode("utf-8")


def kind_agents(*, kind: WorkKind) -> tuple[FlowAgent, ...]:
    """The agents a kind's flow runs, as its shipped skill's ``cowork.agents`` names them."""
    skill = parse_skill_dir(BUILTIN_SKILLS_DIR / KIND_SKILLS[kind])
    assert skill is not None
    return tuple(entry.split(":")[0].strip().replace("-", "_") for entry in skill.metadata["cowork.agents"].split(","))


class Listed(BaseModel):
    """A skill Codex lists beside the task's bundle."""

    model_config = ConfigDict(frozen=True)

    place: ListedPlace
    name: str
    #: The Factory slug its ``cowork.builtin`` names, as a copy of a Factory skill carries; None for a skill of its own.
    claims: str | None = None

    @property
    def label(self) -> str:
        return f"{self.place}:{self.name}"


class Scenario(BaseModel):
    """One state of a person's machine, and the gos asked on it."""

    model_config = ConfigDict(frozen=True)

    id: str
    group: Group
    route: Route
    #: Each go's work kind and agent, in the order they are asked. Codex and Code task scenarios ask one.
    agents: tuple[tuple[WorkKind | None, FlowAgent], ...] = (("small_fix", "build"),)
    #: Added by the critic pass beside S15's own set.
    critic: bool = False
    #: Runs with an operator's managed folder (``COWORK_MANAGED_DIR``).
    managed: bool = False
    #: Needs a file mode the server's account can't read past: not on Windows, and not as root.
    posix_modes: bool = False
    #: Needs a symlink.
    symlink: bool = False
    #: The skills Codex lists beside the bundle, for an engine go or a Code task.
    listed: tuple[Listed, ...] = ()


class SkillAnswer(BaseModel):
    """One skill an agent would load."""

    name: str
    #: ``shipped``, a layer's mark (``MARKS``), or ``other`` and the text's digest.
    text: str
    #: The skill's other files' paths, or None where the answer carries no such field.
    files: list[str] | None = None


class CellOutcome(BaseModel):
    """What one go answered."""

    status: int
    detail: str | None = None
    #: The headers a refusal names its skill in.
    refused_skill: dict[str, str] = Field(default_factory=dict)
    skills: list[SkillAnswer] = Field(default_factory=list)
    #: A Code task's resolved skills, as ``name (origin)``.
    resolved: list[str] | None = None
    #: Each skill Codex lists (``bundle:<name>``, ``snapshot:<name>`` or a ``Listed`` label), and whether the task's
    #: skill policy hides it.
    hidden: dict[str, bool] | None = None


class Row(BaseModel):
    """One cell: a scenario's go for one work kind and agent."""

    cell: str
    scenario: str
    work_kind: WorkKind | None
    flow_agent: FlowAgent
    outcome: CellOutcome


class SkillLayerRuns(BaseModel):
    """A fixture of rows, with the commit they ran at."""

    commit: str
    rows: list[Row]


def cell_id(*, scenario: str, work_kind: WorkKind | None, flow_agent: FlowAgent) -> str:
    return f"{scenario}/{work_kind or '-'}/{flow_agent}"


#: Kinds Factory added after the base commit, which has no row to hold them to. Fix my PR's Review starts only from a
#: PR link; test_pr_fix_start checks the skills its start line names.
ADDED_AFTER_THE_BASE: frozenset[WorkKind] = frozenset({"pr_fix"})
NOTHING_ADAPTED = (
    *((kind, agent) for kind in KIND_SKILLS if kind not in ADDED_AFTER_THE_BASE for agent in kind_agents(kind=kind)),
    (None, "coordinator"),
)

SCENARIOS: tuple[Scenario, ...] = (
    # Must hold.
    Scenario(id="codex_home_marked_copy", group="must_hold", route="engine_go", critic=True,
             agents=(("small_fix", "start_work"),),
             listed=(Listed(place="codex_home", name="my-kickoff", claims="kickoff-ticket"),)),
    # Must stay free.
    Scenario(id="nothing_adapted", group="must_stay_free", route="go", agents=NOTHING_ADAPTED),
    Scenario(id="chat_only_docs", group="must_stay_free", route="go", agents=(("docs", "build"),)),
    Scenario(id="code_new_task", group="must_stay_free", route="code_task", agents=((None, "build"),), listed=(
        Listed(place="codex_home", name="my-notes"), Listed(place="codex_home", name="start-work"),
        Listed(place="repository", name="start-work"),
        Listed(place="codex_home", name="my-kickoff", claims="kickoff-ticket"),
    )),
    Scenario(id="codex_my_notes", group="must_stay_free", route="engine_go", agents=(("small_fix", "start_work"),),
             listed=(Listed(place="codex_home", name="my-notes"),)),
    Scenario(id="seeded_copy_with_ds_store", group="must_stay_free", route="go", critic=True),
    Scenario(id="seeded_copy_of_an_older_version", group="must_stay_free", route="go", critic=True,
             agents=(("feature", "start_work"),)),
    Scenario(id="seeded_copy_switched_off_and_on", group="must_stay_free", route="go", critic=True),
    Scenario(id="your_skill_switched_off", group="must_stay_free", route="go", critic=True),
    Scenario(id="symlinked_folder", group="must_stay_free", route="go", critic=True, symlink=True),
    Scenario(id="projects_limit_elsewhere", group="must_stay_free", route="go", critic=True),
    Scenario(id="managed_skill_switched_off", group="must_stay_free", route="go", critic=True, managed=True),
    Scenario(id="codex_nothing_adapted", group="must_stay_free", route="engine_go", critic=True,
             agents=(("small_fix", "start_work"),)),
    Scenario(id="codex_repository_skill_of_another_name", group="must_stay_free", route="engine_go", critic=True,
             agents=(("small_fix", "start_work"),), listed=(Listed(place="repository", name="lint-rules"),)),
    Scenario(id="claim_of_another_name", group="must_stay_free", route="go", critic=True),
    Scenario(id="team_skill_that_claims_nothing", group="must_stay_free", route="go", critic=True),
    Scenario(id="unreadable_file_in_a_chat_skill", group="must_stay_free", route="go", critic=True,
             agents=(("docs", "build"),), posix_modes=True),
    Scenario(id="relaunch_nothing_adapted", group="must_stay_free", route="relaunch", critic=True,
             agents=((None, "start_work"),)),
    # Must change.
    Scenario(id="your_claiming_kickoff_ticket", group="must_change", route="go"),
    Scenario(id="projects_limit_here", group="must_change", route="go"),
    Scenario(id="team_skill", group="must_change", route="go"),
    Scenario(id="edited_seeded_copy", group="must_change", route="go"),
    Scenario(id="managed_skill", group="must_change", route="go", critic=True, managed=True),
    Scenario(id="relaunch_after_an_edit", group="must_change", route="relaunch", critic=True,
             agents=((None, "start_work"),)),
    Scenario(id="codex_your_claiming_start_work", group="must_change", route="engine_go", critic=True,
             agents=(("small_fix", "start_work"),)),
    Scenario(id="linked_skill_md", group="must_change", route="go", critic=True, symlink=True),
    Scenario(id="file_under_the_limit", group="must_change", route="go", critic=True),
    # New refusals and hides.
    Scenario(id="nine_mb_file", group="new_refusal_or_hide", route="go"),
    Scenario(id="unreadable_file", group="new_refusal_or_hide", route="go", posix_modes=True),
    Scenario(id="codex_home_same_name", group="new_refusal_or_hide", route="engine_go",
             agents=(("small_fix", "start_work"),), listed=(Listed(place="codex_home", name="start-work"),)),
    Scenario(id="repository_same_name", group="new_refusal_or_hide", route="engine_go",
             agents=(("small_fix", "start_work"),), listed=(Listed(place="repository", name="start-work"),)),
)


def skip_reason(*, scenario: Scenario) -> str | None:
    """Why ``scenario`` can't run on this machine, or None."""
    if scenario.posix_modes and (os.name == "nt" or os.geteuid() == 0):
        return "POSIX modes, enforced for non-root"
    if scenario.symlink and os.name == "nt":
        return "symlinks need Developer Mode on Windows"
    return None


@dataclass(frozen=True)
class Machine:
    """Where a scenario's stores live."""

    db_uri: str
    project_id: str
    tmp_path: Path
    monkeypatch: pytest.MonkeyPatch
    #: The managed folder's ``skills/``; None without one.
    managed_skills: Path | None = None


def shipped_text(*, name: str) -> str:
    return (BUILTIN_SKILLS_DIR / name / "SKILL.md").read_text(encoding="utf-8")


def text_label(*, name: str, text: str, claude_requires: bool = False) -> str:
    """Compare the full document, including the plugin names required in Claude's frontmatter."""
    shipped = shipped_text(name=name)
    if claude_requires:
        # The shipped frontmatter uses one quoted scalar. Replace its slugs and compare the rest byte for byte.
        header, fence, body = shipped.partition("\n---\n")
        for line in header.splitlines():
            if line.startswith('  cowork.requires: "'):
                slugs = line.removeprefix('  cowork.requires: "').removesuffix('"').split(',')
                qualified = ", ".join(f"cowork-factory:{slug.strip()}" for slug in slugs)
                shipped = header.replace(line, f'  cowork.requires: "{qualified}"', 1) + fence + body
                break
    if text == shipped:
        return "shipped"
    marked = [label for mark, label in MARKS.items() if mark in text]
    if len(marked) == 1:
        return marked[0]
    return f"other {hashlib.sha256(text.encode()).hexdigest()[:12]}"


def skill_md(*, name: str, description: str, body: str, claims: bool = True, metadata: str = "") -> str:
    claim = f'  cowork.builtin: "{name}"\n' if claims else ""
    block = f"metadata:\n{claim}{metadata}" if claim or metadata else ""
    return f"---\nname: {name}\ndescription: {description}\n{block}---\n{body}\n"


def write_skill(*, folder: Path, text: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "SKILL.md").write_text(text, encoding="utf-8", newline="\n")
    return folder


def own_store() -> SkillService:
    return SkillService(LOCAL_SCOPE)


def seed_built_ins(*, machine: Machine) -> None:
    """Copy the built-ins into the user's Skills library, as desktop's boot does."""
    with Session(db_session.get_engine(machine.db_uri)) as session:
        assert seed_builtin_skills(session)
    assert (own_store().root / "kickoff-ticket" / "SKILL.md").is_file()


def your_skill(
    *, name: str, body: str = "Follow `replaced/built-in.md`. Run make lint before each commit.", metadata: str = "",
    claims: bool = True,
) -> Path:
    """The user's own thin skill in place of the seeded copy of ``name``, which claims the built-in unless
    ``claims`` is False, with a reference file."""
    folder = own_store().root / name
    for child in sorted(folder.rglob("*"), reverse=True):
        child.unlink() if not child.is_dir() else child.rmdir()
    write_skill(folder=folder, text=skill_md(
        name=name, description=f"My {name}.", body=body, metadata=metadata, claims=claims,
    ))
    (folder / "references").mkdir()
    (folder / "references" / "lint.md").write_text("Lint the changed files.\n", encoding="utf-8", newline="\n")
    return folder


def _team_kickoff_ticket(*, machine: Machine, claims: bool) -> None:
    """A team Git skill source with a Build skill, which claims the built-in or not, switched on for the work item's
    Project."""
    # The Code store's Projects are the desktop store's, where the work item's Project lives.
    machine.monkeypatch.setattr(db_session.settings.database, "uri", machine.db_uri)
    repo = repository(machine.tmp_path, "team-skills")
    write_skill(folder=repo / "skills" / "kickoff-ticket", text=skill_md(
        name="kickoff-ticket", description="The team's Build.",
        body="Follow `replaced/built-in.md`. Run the contract tests before the hand-off.", claims=claims,
    ))
    git(repo, "add", ".")
    git(repo, "commit", "-m", "Build")
    root = desktop_coding_root()
    library = SkillLibraryService(root, CodeProjectStore(root))
    source = library.add(str(repo), git(repo, "branch", "--show-current"), "Team standards")
    library.set_project_items(machine.project_id, source.id, ["skills/kickoff-ticket/SKILL.md"])


def _managed_kickoff_ticket(*, machine: Machine, switched_off: bool) -> None:
    """The operator's Build in the managed folder, which claims the built-in, and the person's own switch."""
    assert machine.managed_skills is not None
    write_skill(folder=machine.managed_skills / "kickoff-ticket", text=skill_md(
        name="kickoff-ticket", description="The operator's Build.",
        body="Follow `replaced/built-in.md`. Follow the release checklist in the wiki.",
    ))
    # The person's own skill switches live in the app's database, beside the Factory's records.
    SQLModel.metadata.create_all(db_session.get_engine(machine.db_uri), tables=[SkillUserSetting.__table__])
    if switched_off:
        with write_transaction(db_uri=machine.db_uri) as db:
            stage_enabled_for_me(ScopedSession(db, LOCAL_SCOPE), "kickoff-ticket", False)


def prepare_machine(*, scenario: Scenario, machine: Machine) -> None:
    """Seed the machine for ``scenario``, after boot's seed of the built-ins."""
    seed_built_ins(machine=machine)
    store = own_store()
    build = store.root / "kickoff-ticket"
    match scenario.id:
        case "chat_only_docs" | "unreadable_file_in_a_chat_skill":
            # The user's own chat skill under the Docs kind's name, which claims nothing.
            folder = your_skill(name="docs", claims=False, body="Write in the wiki's voice.")
            if scenario.id == "unreadable_file_in_a_chat_skill":
                (folder / "references" / "lint.md").chmod(0)
        case "claim_of_another_name":
            # A Build made from a copy of Start work whose claim the person left as it was.
            your_skill(name="kickoff-ticket", metadata='  cowork.builtin: "start-work"\n', claims=False)
        case "seeded_copy_with_ds_store":
            (build / ".DS_Store").write_bytes(b"\x00\x00\x00\x01Bud1")
        case "seeded_copy_of_an_older_version":
            assert fingerprint_skill_files({"SKILL.md": OLDER_FEATURE}) in shipped_builtin_fingerprints("feature")
            assert OLDER_FEATURE != (BUILTIN_SKILLS_DIR / "feature" / "SKILL.md").read_bytes()
            (store.root / "feature" / "SKILL.md").write_bytes(OLDER_FEATURE)
        case "seeded_copy_switched_off_and_on":
            store.update_skill("kickoff-ticket", enabled=False)
            store.update_skill("kickoff-ticket", enabled=True)
        case "your_skill_switched_off":
            your_skill(name="kickoff-ticket")
            store.update_skill("kickoff-ticket", enabled=False)
        case "linked_skill_md":
            # The user's own Build, whose SKILL.md is a link into their dotfiles repository.
            linked = machine.tmp_path / "dotfiles" / "kickoff-ticket.md"
            linked.parent.mkdir(parents=True)
            linked.write_text(
                skill_md(name="kickoff-ticket", description="My Build.", body="Build it from my dotfiles."),
                encoding="utf-8", newline="\n",
            )
            folder = your_skill(name="kickoff-ticket")
            (folder / "SKILL.md").unlink()
            (folder / "SKILL.md").symlink_to(linked)
        case "symlinked_folder":
            # A skill kept in a dotfiles repository and linked into the store in place of the seeded copy.
            elsewhere = write_skill(folder=machine.tmp_path / "dotfiles" / "kickoff-ticket", text=skill_md(
                name="kickoff-ticket", description="My Build.", body="Build it my chat way.",
            ))
            for child in build.iterdir():
                child.unlink()
            build.rmdir()
            build.symlink_to(elsewhere, target_is_directory=True)
        case "projects_limit_elsewhere":
            your_skill(name="kickoff-ticket", metadata='  projects: "beta"\n')
        case "projects_limit_here":
            your_skill(name="kickoff-ticket", metadata='  projects: "alpha"\n')
        case "managed_skill_switched_off":
            _managed_kickoff_ticket(machine=machine, switched_off=True)
        case "managed_skill":
            _managed_kickoff_ticket(machine=machine, switched_off=False)
        case "your_claiming_kickoff_ticket" | "code_new_task":
            your_skill(name="kickoff-ticket")
        case "team_skill":
            _team_kickoff_ticket(machine=machine, claims=True)
        case "team_skill_that_claims_nothing":
            _team_kickoff_ticket(machine=machine, claims=False)
        case "edited_seeded_copy":
            document = build / "SKILL.md"
            document.write_text(
                document.read_text(encoding="utf-8") + "\nOpen the pull request as a draft first.\n", encoding="utf-8",
            )
        case "relaunch_after_an_edit" | "codex_your_claiming_start_work":
            your_skill(name="start-work")
        case "nine_mb_file" | "file_under_the_limit":
            # A screen recording the skill's references point to: 9 MB, or 7 MB, under the 8 MB limit per skill.
            folder = your_skill(name="kickoff-ticket")
            size = (9 if scenario.id == "nine_mb_file" else 7) * 1024 * 1024
            (folder / "references" / "recording.mp4").write_bytes((RECORDING * (size // len(RECORDING) + 1))[:size])
        case "unreadable_file":
            folder = your_skill(name="kickoff-ticket")
            (folder / "references" / "lint.md").chmod(0)


def restore_machine(*, scenario: Scenario) -> None:
    """Undo what ``tmp_path`` can't remove by itself."""
    if scenario.id in ("unreadable_file", "unreadable_file_in_a_chat_skill"):
        name = "kickoff-ticket" if scenario.id == "unreadable_file" else "docs"
        (own_store().root / name / "references" / "lint.md").chmod(0o600)


def go_outcome(*, response: httpx.Response, claude_requires: bool = False) -> CellOutcome:
    """What a Claude Code go or relaunch answered."""
    refused = {name: value for name, value in response.headers.items() if name.startswith(SKILL_HEADER_PREFIX)}
    if response.status_code != 200:
        return CellOutcome(status=response.status_code, detail=response.json().get("detail"), refused_skill=refused)
    return CellOutcome(status=200, refused_skill=refused, skills=[
        SkillAnswer(
            name=skill["name"],
            text=text_label(name=skill["name"], text=skill["markdown"], claude_requires=claude_requires),
            files=[file["path"] for file in skill["files"]] if "files" in skill else None,
        )
        for skill in response.json()["plugin_skills"]
    ])


async def claude_code_go(
    *, client: httpx.AsyncClient, store: Store, work_kind: WorkKind | None, flow_agent: FlowAgent, number: int,
) -> httpx.Response:
    """The go of a ``flow_agent`` proposal the person clicked, on a new work item of ``work_kind``; the coordinator's
    on none."""
    ask_id = f"go-{number}"
    work_item_id = None
    if flow_agent != "coordinator":
        work_item_id = create_work_item(
            db_uri=store.db_uri, owner_user_id=OWNER, project_id=store.project_id,
            item=WorkItemCreate(title=f"Work item {number}", work_kind=work_kind),
        ).id
    get_ask_broker(db_uri=store.db_uri).open(
        ask=Ask(
            ask_id=ask_id, kind="next_agent", summary="Next agent", answerable_in=["inbox"], work_item_id=work_item_id,
            proposal=Proposal(
                flow_agent=flow_agent, work_item_id=work_item_id, start_line=START_LINE, harness="claude_code",
                launch_mode="own_login", working_folder="/tmp/work",
            ),
        ),
        user_id=OWNER, project_id=store.project_id, source="sidecar",
    )
    record_go(db_uri=store.db_uri, ask_id=ask_id, pick=PICK.model_copy(update={"flow_agent": flow_agent}),
              start_line=START_LINE, go_by="click")
    return await check(client, session_id=str(uuid4()), ask_id=ask_id)


async def relaunch(
    *, client: httpx.AsyncClient, store: Store, edit: bool, monkeypatch: pytest.MonkeyPatch, claude_requires: bool,
) -> CellOutcome:
    """Start work goes, its process exits, the user edits their Start work when ``edit`` says so, and desktop
    restores the agent."""
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    agent = await hosted.launched(client=client, store=store)
    if edit:
        document = own_store().root / "start-work" / "SKILL.md"
        document.write_text(
            document.read_text(encoding="utf-8").replace("make lint", "make check"), encoding="utf-8", newline="\n",
        )
    await hosted.exited(client=client, agent=agent, quitting=True)
    return go_outcome(claude_requires=claude_requires, response=await hosted.relaunch(
        client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq,
    ))


def write_listed(*, listed: Listed, workspace: Path) -> Path:
    """A skill of the user's or the repository's own, which may share a bundled skill's name or carry a Factory
    skill's claim."""
    root = codex_config.user_skills_root() if listed.place == "codex_home" else workspace / ".agents" / "skills"
    claim = f'  cowork.builtin: "{listed.claims}"\n' if listed.claims else ""
    folder = write_skill(folder=root / listed.name, text=skill_md(
        name=listed.name, description=f"The {listed.place} {listed.name}.", body="Take notes as you go.",
        claims=False, metadata=claim,
    ))
    return folder / "SKILL.md"


def codex_hides(
    *, config: EngineSessionConfig, workspace: Path, cowork_root: Path, listed: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, bool]:
    """Start the Codex engine's session on ``config`` against a stand-in Codex client whose ``skills/list`` names
    ``listed``, and answer which of them the session's skill policy hides. The session builds its own policy, as a
    real start does."""
    from openai_codex.client import CodexClient

    found = SimpleNamespace(data=[SimpleNamespace(skills=[
        SimpleNamespace(name=parse_skill_dir(path.parent).name, path=SimpleNamespace(root=str(path)))
        for path in listed.values()
    ])])

    def request(method: str, *args, **kwargs) -> SimpleNamespace:
        return found if method == "skills/list" else SimpleNamespace(data=[])

    client = Mock(spec=CodexClient)
    client._proc = None
    client.request.side_effect = request
    client.thread_start.return_value.thread.id = "thread"
    client.next_notification.side_effect = OSError("end of test stream")
    monkeypatch.setattr("cowork.coding.engines.codex_client.PatchFilesCodexClient", lambda **_: client)
    monkeypatch.setattr(codex_module, "model_catalog", lambda *_: contextlib.nullcontext(None))
    # The stand-in client resolves no config layers for the Factory server check to read.
    monkeypatch.setattr(codex_module.CodexEngineSession, "_check_factory_mcp", lambda *_: None)
    session = codex_module.CodexEngineSession(
        cowork_root=cowork_root, workspace=workspace, config=config,
        credentials=EngineCredentials(minds_url="", minds_api_key="test-key"), existing_session_id=None,
        approval_handler=lambda *_: {"decision": "decline"},
    )
    try:
        hidden = session._skill_policy.hidden
    finally:
        session.close()
    return {label: path in hidden for label, path in sorted(listed.items())}


def _snapshot_skills(*, root: Path, names: tuple[str, ...]) -> list[SkillAnswer]:
    return [
        SkillAnswer(
            name=name, text=text_label(name=name, text=(root / name / "SKILL.md").read_text(encoding="utf-8")),
            files=sorted(
                path.relative_to(root / name).as_posix() for path in (root / name).rglob("*")
                if path.is_file() and path.name != "SKILL.md"
            ),
        )
        for name in names
    ]


async def codex_engine_go(
    *, client: httpx.AsyncClient, body: dict, local_engine: LocalEngine, scenario: Scenario, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> CellOutcome:
    """Start work from the Start box on the Codex engine, its bundle, and what its Codex lists and hides."""
    service, engine = local_engine
    receipt = await _start(client=client, body=body)
    session_id = str(uuid4())
    await _prepare(client=client, receipt=receipt, session_id=session_id)
    response = await client.post(GO_CHECK_PATH, headers=DESKTOP,
                                 json=engine_go_request(receipt=receipt, session_id=session_id))
    if response.status_code != 200:
        return go_outcome(response=response)
    task = await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed)
    config = next(config for config in engine.configs if config.session_id == session_id)
    [root] = map(Path, config.skill_roots)
    workspace = Path(task.workspace_path)
    listed = {f"bundle:{name}": root / name / "SKILL.md" for name in config.factory_skill_names}
    listed |= {item.label: write_listed(listed=item, workspace=workspace) for item in scenario.listed}
    return CellOutcome(
        status=200, skills=_snapshot_skills(root=root, names=config.factory_skill_names),
        hidden=codex_hides(config=config, workspace=workspace, cowork_root=tmp_path / "codex-check", listed=listed,
                           monkeypatch=monkeypatch),
    )


async def code_new_task(
    *, client: httpx.AsyncClient, local_engine: LocalEngine, scenario: Scenario, tmp_path: Path, folder: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> CellOutcome:
    """A Code New task in ``folder``, its resolved skills, and what its Codex lists and hides."""
    service, engine = local_engine
    created = await client.post("/api/v1/coding/sessions", headers=WINDOW, json={
        "path": str(folder), "prompt": "Read this folder", "task_mode": "plan",
    })
    if created.status_code != 200:
        return CellOutcome(status=created.status_code, detail=created.json().get("detail"))
    session_id = created.json()["id"]
    task = await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed)
    config = next(config for config in engine.configs if config.session_id == session_id)
    workspace = Path(task.workspace_path)
    listed = {
        f"snapshot:{document.parent.name}": document
        for root in map(Path, config.skill_roots or ()) for document in sorted(root.glob("*/SKILL.md"))
    }
    listed |= {item.label: write_listed(listed=item, workspace=workspace) for item in scenario.listed}
    return CellOutcome(
        status=200, resolved=sorted(f"{item.name} ({item.origin})" for item in task.resolved_skills),
        hidden=codex_hides(config=config, workspace=workspace, cowork_root=tmp_path / "codex-check", listed=listed,
                           monkeypatch=monkeypatch),
    )


async def run_claude_code_scenario(
    *, scenario: Scenario, store: Store, managed_skills: Path | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    claude_requires: bool = False,
) -> list[Row]:
    """Seed the machine for a Claude Code ``scenario`` and ask each of its gos, or its relaunch."""
    machine = Machine(db_uri=store.db_uri, project_id=store.project_id, tmp_path=tmp_path, monkeypatch=monkeypatch,
                      managed_skills=managed_skills)
    prepare_machine(scenario=scenario, machine=machine)
    rows = []
    try:
        async with _client() as client:
            for number, (work_kind, flow_agent) in enumerate(scenario.agents, start=1):
                if scenario.route == "relaunch":
                    outcome = await relaunch(client=client, store=store, edit=scenario.id == "relaunch_after_an_edit",
                                             monkeypatch=monkeypatch, claude_requires=claude_requires)
                else:
                    outcome = go_outcome(claude_requires=claude_requires, response=await claude_code_go(
                        client=client, store=store, work_kind=work_kind, flow_agent=flow_agent, number=number,
                    ))
                rows.append(Row(
                    cell=cell_id(scenario=scenario.id, work_kind=work_kind, flow_agent=flow_agent),
                    scenario=scenario.id, work_kind=work_kind, flow_agent=flow_agent, outcome=outcome,
                ))
    finally:
        restore_machine(scenario=scenario)
    return rows


async def run_codex_scenario(
    *, scenario: Scenario, api: httpx.AsyncClient, body: dict, local_engine: LocalEngine, factory_home: FactoryHome,
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> list[Row]:
    """Seed the machine for a Codex or Code task ``scenario`` and start its task."""
    # The user's own Codex skills folder, which a Factory task's Codex lists beside its bundle.
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "user-codex"))
    (factory_home.home / "projects" / "alpha").mkdir(parents=True, exist_ok=True)
    machine = Machine(db_uri=factory_home.db_uri, project_id=body["project_id"], tmp_path=tmp_path,
                      monkeypatch=monkeypatch)
    prepare_machine(scenario=scenario, machine=machine)
    [(work_kind, flow_agent)] = scenario.agents
    async with api as client:
        if scenario.route == "code_task":
            outcome = await code_new_task(
                client=client, local_engine=local_engine, scenario=scenario, tmp_path=tmp_path,
                folder=make_repository(tmp_path, "direct"), monkeypatch=monkeypatch,
            )
        else:
            outcome = await codex_engine_go(
                client=client, body={**body, "work_kind": work_kind}, local_engine=local_engine, scenario=scenario,
                tmp_path=tmp_path, monkeypatch=monkeypatch,
            )
    return [Row(
        cell=cell_id(scenario=scenario.id, work_kind=work_kind, flow_agent=flow_agent), scenario=scenario.id,
        work_kind=work_kind, flow_agent=flow_agent, outcome=outcome,
    )]
