"""The Factory's skill layer reads: which layer each Factory skill comes from, for a new Project and for each Project
(``GET FACTORY_SKILL_LAYERS_PATH``), and what a team Git skill source's fetched update changes
(``GET FACTORY_SKILL_SOURCE_UPDATE_PATH``)."""

import errno
from pathlib import Path
from typing import NamedTuple
from uuid import uuid4

import pytest
from sqlmodel import Session, SQLModel

from cowork.coding.project_store import CodeProjectStore
from cowork.coding.skill_layers import ManagedLayer, shipped_candidate
from cowork.coding.skill_library import DIFF_MAX_CHARS, SkillLibraryService
from cowork.coding.skill_models import TeamSkillSource
from cowork.coding.skill_source_store import SkillSourceStore
from cowork.coding.workspace import GitRunner
from cowork.common.paths import desktop_coding_root
from cowork.db import scoped
from cowork.db import session as db_session
from cowork.db.scoped import LOCAL_SCOPE
from cowork.factory import launches, team_guidance
from cowork.factory.skill_layer_contract import (
    FACTORY_SKILL_LAYERS_PATH,
    FACTORY_SKILL_SOURCE_UPDATE_PATH,
)
from cowork.factory.starter_skills import AGENT_SKILLS, FACTORY_SKILL_SLUGS, KIND_SKILLS
from cowork.migrations import seed_builtin_skills
from cowork.models.skill_user_setting import SkillUserSetting
from cowork.services.projects import COMPARISON_SANDBOX_PREFIX
from cowork.services.skill_user_settings import off_for_me
from cowork.services.skills import BUILTIN_SKILLS_DIR, SkillService
from tests.factory.test_launch_go import BEARER, _client, store  # noqa: F401 - the fixture
from tests.test_coding_skill_library import git, repository

NAME = "kickoff-ticket"
TEAM_PATH = f"skills/{NAME}/SKILL.md"
#: The user's own skill's last save, which its layer answers as its version.
SAVED_AT = "2026-12-01T10:00:00+00:00"


def shipped_version(slug: str) -> str:
    return shipped_candidate(name=slug, folder=BUILTIN_SKILLS_DIR / slug).version


def skill_md(*, name: str = NAME, body: str, metadata: str = "") -> str:
    return (
        f"---\nname: {name}\ndescription: Their {name}.\nmetadata:\n  cowork.builtin: \"{name}\"\n{metadata}---\n"
        f"{body}\n"
    )


def write_skill(folder: Path, *, text: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    document = folder / "SKILL.md"
    document.write_text(text, encoding="utf-8", newline="\n")
    return document


def your_kickoff_ticket(*, projects: str | None = None) -> Path:
    """The user's own Build skill, which claims the built-in, limited to ``projects`` when given."""
    limit = f'  projects: "{projects}"\n' if projects is not None else ""
    return write_skill(SkillService(LOCAL_SCOPE).root / NAME, text=skill_md(
        body="My Build.", metadata=f'  updated_at: "{SAVED_AT}"\n{limit}',
    ))


class Projects(NamedTuple):
    auth: str
    billing: str


@pytest.fixture
def projects(store, add_factory_project) -> Projects:  # noqa: F811
    """Two Projects beside the work item's ``alpha``."""
    return Projects(auth=add_factory_project(name="auth"), billing=add_factory_project(name="billing"))


class Team(NamedTuple):
    library: SkillLibraryService
    source_id: str
    repo: Path

    def record(self) -> TeamSkillSource:
        return self.library.store.get(self.source_id)


def commit_kickoff_ticket(repo: Path, *, body: str) -> None:
    write_skill(repo / "skills" / NAME, text=skill_md(body=body))
    git(repo, "add", ".")
    git(repo, "commit", "-m", body)


@pytest.fixture
def team(store, projects, tmp_path, monkeypatch) -> Team:  # noqa: F811
    """A team Git skill source in the desktop Code store whose Build claims the built-in, switched on for auth."""
    # The Code store's Projects are the desktop store's, where the Factory's Projects live.
    monkeypatch.setattr(db_session.settings.database, "uri", store.db_uri)
    repo = repository(tmp_path, "team-skills")
    commit_kickoff_ticket(repo, body="The team's way, one.")
    root = desktop_coding_root()
    library = SkillLibraryService(root, CodeProjectStore(root))
    source = library.add(str(repo), git(repo, "branch", "--show-current"), "Team standards")
    library.set_project_items(projects.auth, source.id, [TEAM_PATH])
    return Team(library=library, source_id=source.id, repo=repo)


async def read_layers(**params: str) -> dict:
    async with _client() as client:
        response = await client.get(FACTORY_SKILL_LAYERS_PATH, headers=BEARER, params=params)
    assert response.status_code == 200, response.text
    return response.json()


def by_name(answer: dict) -> dict[str, dict]:
    return {project["project_name"]: project for project in answer["projects"]}


def built_in(slug: str) -> dict:
    return {"state": "resolved", "layer": "built_in", "source_id": None, "source_name": None,
            "version": shipped_version(slug), "replaced": []}


def yours(*, replaced: list[str]) -> dict:
    return {"state": "resolved", "layer": "yours", "source_id": None, "source_name": None, "version": SAVED_AT,
            "replaced": replaced}


async def test_with_nothing_adapted_every_skill_is_the_built_in_for_a_new_project_and_each_project(
    store, projects,  # noqa: F811
):
    """Boot seeds a copy of each built-in into the user's Skills library, and a copy that still says what Cowork
    shipped stays the built-in."""
    with Session(db_session.get_engine(store.db_uri)) as session:
        assert seed_builtin_skills(session)
    answer = await read_layers()
    assert answer["kinds"] == KIND_SKILLS
    assert answer["agents"] == AGENT_SKILLS
    expected = {slug: built_in(slug) for slug in FACTORY_SKILL_SLUGS}
    assert answer["default"] == {"project_id": None, "project_name": None, "error": None, "skills": expected}
    assert sorted((project["project_id"], project["project_name"]) for project in answer["projects"]) == sorted([
        (store.project_id, "alpha"), (projects.auth, "auth"), (projects.billing, "billing"),
    ])
    for project in answer["projects"]:
        assert (project["error"], project["skills"]) == (None, expected)


async def test_your_skill_with_no_projects_limit_wins_for_a_new_project_and_every_project(store, projects):  # noqa: F811
    your_kickoff_ticket()
    answer = await read_layers()
    for project in [answer["default"], *answer["projects"]]:
        assert project["skills"][NAME] == yours(replaced=["built_in"])
        assert project["skills"]["start-work"] == built_in("start-work")


async def test_your_skill_limited_to_a_project_wins_only_there(store, projects):  # noqa: F811
    your_kickoff_ticket(projects="billing")
    answer = await read_layers()
    projects_by_name = by_name(answer)
    assert projects_by_name["billing"]["skills"][NAME] == yours(replaced=["built_in"])
    for project in (answer["default"], projects_by_name["auth"], projects_by_name["alpha"]):
        assert project["skills"][NAME] == built_in(NAME)


async def test_a_team_skill_wins_only_in_the_project_that_switches_its_source_on(store, projects, team):  # noqa: F811
    answer = await read_layers()
    projects_by_name = by_name(answer)
    assert projects_by_name["auth"]["skills"][NAME] == {
        "state": "resolved", "layer": "team", "source_id": team.source_id, "source_name": "Team standards",
        "version": team.record().applied_revision, "replaced": ["built_in"],
    }
    for project in (answer["default"], projects_by_name["billing"], projects_by_name["alpha"]):
        assert project["skills"][NAME] == built_in(NAME)

    your_kickoff_ticket()
    answer = await read_layers()
    assert by_name(answer)["auth"]["skills"][NAME] == yours(replaced=["team", "built_in"])
    assert by_name(answer)["billing"]["skills"][NAME] == yours(replaced=["built_in"])


async def test_every_projects_team_layer_reads_through_one_library(store, projects, team, monkeypatch):  # noqa: F811
    """The read builds Code's Skills Library once and hands it to each Project's team layer, rather than build one
    for each Project, as a launch does."""
    team.library.set_project_items(projects.billing, team.source_id, [TEAM_PATH])
    built = []
    # The team layer builds its own library in team_guidance, and a launch builds one in launches.
    for module in (launches, team_guidance):
        monkeypatch.setattr(module, "desktop_skill_library", lambda: built.append("library"))
    projects_by_name = by_name(await read_layers())
    assert [projects_by_name[name]["skills"][NAME]["layer"] for name in ("auth", "billing")] == ["team", "team"]
    assert built == []


async def test_a_managed_skill_wins_over_yours(store, projects, managed_dir):  # noqa: F811
    # The person's own switches for managed skills live in the app's database, beside the Factory's records.
    SQLModel.metadata.create_all(db_session.get_engine(store.db_uri), tables=[SkillUserSetting.__table__])
    write_skill(managed_dir.skills_dir / NAME, text=skill_md(body="The operator's Build.", metadata='  version: "3"\n'))
    your_kickoff_ticket()
    answer = await read_layers()
    for project in [answer["default"], *answer["projects"]]:
        assert project["skills"][NAME] == {
            "state": "resolved", "layer": "managed", "source_id": None, "source_name": None, "version": "3",
            "replaced": ["built_in"],
        }


async def test_the_managed_skills_and_your_switches_are_read_once_for_every_project(
    store, projects, team, managed_dir, monkeypatch,  # noqa: F811
):
    """A new Project's layers are the same for every Project, so the read builds them once
    (``launches.new_project_skill_layers``), and each Project's answer adds its name and team sources to them."""
    SQLModel.metadata.create_all(db_session.get_engine(store.db_uri), tables=[SkillUserSetting.__table__])
    write_skill(managed_dir.skills_dir / NAME, text=skill_md(body="The operator's Build.", metadata='  version: "3"\n'))
    reads: list[Path] = []
    switches: list[object] = []
    read = ManagedLayer.read

    def counted_read(*, root: Path, off: frozenset[str] = frozenset()) -> ManagedLayer:
        reads.append(root)
        return read(root=root, off=off)

    def counted_off_for_me(session) -> frozenset[str]:
        switches.append(session)
        return off_for_me(session)

    monkeypatch.setattr(ManagedLayer, "read", staticmethod(counted_read))
    monkeypatch.setattr(launches, "off_for_me", counted_off_for_me)
    answer = await read_layers()
    assert len(answer["projects"]) == 3
    for project in [answer["default"], *answer["projects"]]:
        assert project["skills"][NAME]["layer"] == "managed"
    assert by_name(answer)["auth"]["skills"][NAME]["replaced"] == ["team", "built_in"]
    assert (len(reads), len(switches)) == (1, 1)


async def test_a_skill_that_cant_be_read_answers_its_layer_as_unavailable(store, projects, team):  # noqa: F811
    """Its layer holds the name but can't be read, so a go there is refused rather than fall to a lower layer."""
    clone = Path(team.record().cache_path)
    (clone / TEAM_PATH).write_bytes(b"---\nname: \xff\n---\n")
    answer = await read_layers()
    projects_by_name = by_name(answer)
    assert projects_by_name["auth"]["skills"][NAME] == {
        "state": "unavailable", "layer": "team", "source_name": "Team standards",
    }
    assert projects_by_name["billing"]["skills"][NAME] == built_in(NAME)

    your_kickoff_ticket().write_bytes(b"---\nname: \xff\n---\n")
    answer = await read_layers()
    for project in [answer["default"], *answer["projects"]]:
        assert project["skills"][NAME] == {"state": "unavailable", "layer": "yours", "source_name": None}
        assert project["skills"]["start-work"] == built_in("start-work")


async def test_a_catalog_of_team_sources_that_cant_be_read_fails_only_the_projects_that_switch_one_on(
    store, projects, team,  # noqa: F811
):
    team.library.store.path.write_text('{"schema_version": 2, "items": []}\n', encoding="utf-8")
    answer = await read_layers()
    projects_by_name = by_name(answer)
    assert projects_by_name["auth"] == {
        "project_id": projects.auth, "project_name": "auth", "error": "team_sources_unreadable", "skills": {},
    }
    for project in (answer["default"], projects_by_name["billing"], projects_by_name["alpha"]):
        assert project["error"] is None
        assert project["skills"][NAME] == built_in(NAME)


async def test_a_project_id_reads_only_that_project(store, projects):  # noqa: F811
    your_kickoff_ticket(projects="billing")
    answer = await read_layers(project_id=projects.billing)
    assert [(project["project_id"], project["skills"][NAME]["layer"]) for project in answer["projects"]] == [
        (projects.billing, "yours"),
    ]
    assert answer["default"]["skills"][NAME] == built_in(NAME)
    async with _client() as client:
        unknown = await client.get(FACTORY_SKILL_LAYERS_PATH, headers=BEARER, params={"project_id": str(uuid4())})
        malformed = await client.get(FACTORY_SKILL_LAYERS_PATH, headers=BEARER, params={"project_id": "billing"})
    assert (unknown.status_code, unknown.json()) == (404, {"detail": "project_not_found"})
    assert malformed.status_code == 422


async def test_a_comparison_sandbox_is_neither_listed_nor_read(store, projects, add_factory_project):  # noqa: F811
    sandbox = add_factory_project(name=f"{COMPARISON_SANDBOX_PREFIX}{'0' * 24}")
    answer = await read_layers()
    assert sandbox not in {project["project_id"] for project in answer["projects"]}
    async with _client() as client:
        response = await client.get(FACTORY_SKILL_LAYERS_PATH, headers=BEARER, params={"project_id": sandbox})
    assert (response.status_code, response.json()) == (404, {"detail": "project_not_found"})


async def test_a_shared_deployment_refuses_both_reads(store, monkeypatch):  # noqa: F811
    """Org mode and a deployment that trusts identity headers serve many people (``tenant_scope_required``), where
    these reads would answer the deployment's own stores rather than one person's."""
    monkeypatch.setattr(scoped, "tenant_scope_required", lambda: True)
    async with _client() as client:
        for path in (FACTORY_SKILL_LAYERS_PATH, FACTORY_SKILL_SOURCE_UPDATE_PATH.format(source_id="source")):
            response = await client.get(path, headers=BEARER)
            assert (response.status_code, response.json()) == (
                403, {"detail": "not available on shared deployments yet"},
            ), path


async def read_update(source_id: str) -> tuple[int, dict]:
    async with _client() as client:
        response = await client.get(FACTORY_SKILL_SOURCE_UPDATE_PATH.format(source_id=source_id), headers=BEARER)
    return response.status_code, response.json()


async def test_the_update_read_answers_the_patch_between_the_applied_and_fetched_revisions(team):
    applied = team.record().applied_revision
    assert await read_update(team.source_id) == (200, {
        "source_id": team.source_id, "name": "Team standards", "applied_revision": applied,
        "available_revision": applied, "patch": "", "truncated": False,
    })

    commit_kickoff_ticket(team.repo, body="The team's way, two.")
    team.library.refresh(team.source_id)
    status, update = await read_update(team.source_id)
    fetched = git(team.repo, "rev-parse", "HEAD")
    assert status == 200
    assert (update["applied_revision"], update["available_revision"], update["truncated"]) == (applied, fetched, False)
    assert f"--- a/{TEAM_PATH}" in update["patch"]
    assert "-The team's way, one.\n" in update["patch"]
    assert "+The team's way, two.\n" in update["patch"]
    # The read applies nothing: the Projects still read the applied revision, and the clone stays there.
    assert team.record().applied_revision == applied
    assert git(Path(team.record().cache_path), "rev-parse", "HEAD") == applied


async def test_the_update_read_cuts_a_long_patch(team):
    (team.repo / "skills" / NAME / "notes.md").write_text("A long line of notes.\n" * 2_000, encoding="utf-8")
    commit_kickoff_ticket(team.repo, body="The team's way, two.")
    team.library.refresh(team.source_id)
    status, update = await read_update(team.source_id)
    assert (status, len(update["patch"]), update["truncated"]) == (200, DIFF_MAX_CHARS, True)


async def test_the_update_read_of_an_unknown_or_unavailable_source(team):
    assert await read_update(str(uuid4())) == (404, {"detail": "skill_source_not_found"})

    commit_kickoff_ticket(team.repo, body="The team's way, two.")
    team.library.refresh(team.source_id)
    cache = Path(team.record().cache_path)
    cache.rename(cache.with_name(f"{cache.name}-missing"))
    assert await read_update(team.source_id) == (409, {"detail": "skill_source_unavailable"})

    team.library.store.path.write_text('{"schema_version": 2, "items": []}\n', encoding="utf-8")
    assert await read_update(team.source_id) == (409, {"detail": "team_sources_unreadable"})


async def test_the_update_read_of_a_catalog_the_server_cant_open_answers_it_unreadable(team, caplog):
    """As a go reads it (``launches.team_layer_sources``). A folder where the catalog should be can't be opened:
    POSIX raises ``IsADirectoryError`` and Windows ``PermissionError``, each an ``OSError``."""
    catalog = team.library.store.path
    catalog.unlink()
    catalog.mkdir()
    assert await read_update(team.source_id) == (409, {"detail": "team_sources_unreadable"})
    [logged] = [record for record in caplog.records if getattr(record, "event", None) == "factory_team_sources_unreadable"]
    assert logged.source_id == team.source_id
    assert logged.error_class in {"IsADirectoryError", "PermissionError"}


async def test_the_update_read_leaves_the_servers_own_exhaustion_its_error(team, monkeypatch):
    def exhausted(self) -> list[TeamSkillSource]:
        raise OSError(errno.EMFILE, "Too many open files")

    monkeypatch.setattr(SkillSourceStore, "_read", exhausted)
    with pytest.raises(OSError) as raised:
        await read_update(team.source_id)
    assert raised.value.errno == errno.EMFILE


async def test_a_recorded_revision_that_reads_as_an_option_is_refused_and_writes_nothing(team, tmp_path, monkeypatch):
    """The revisions come from the catalogue file, so one that starts with ``-`` must never reach git as an option,
    such as ``--output``, which writes a file. The runner's sandboxed ``diff`` also reads ``--output=`` as its own
    output file, wherever the argument sits, so the read refuses the revision before git runs at all."""
    written = tmp_path / "written.diff"
    team.library.store.update(
        team.source_id, lambda source: setattr(source, "available_revision", f"--output={written}"),
    )
    diffs: list[tuple[str, ...]] = []
    run = GitRunner.run

    def recorded(self, cwd, *args, **kwargs):
        if args[:1] == ("diff",):
            diffs.append(args)
        return run(self, cwd, *args, **kwargs)

    monkeypatch.setattr(GitRunner, "run", recorded)
    assert await read_update(team.source_id) == (409, {"detail": "skill_source_unavailable"})
    assert diffs == []
    assert not written.exists()

    for revision in ("a" * 39, "A" * 40, "a" * 40 + "\n", "a" * 41):
        team.library.store.update(team.source_id, lambda source, revision=revision: setattr(source, "available_revision", revision))
        assert await read_update(team.source_id) == (409, {"detail": "skill_source_unavailable"}), revision
    assert diffs == []
