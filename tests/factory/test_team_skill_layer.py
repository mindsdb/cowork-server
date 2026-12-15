"""A Factory agent's skill comes from a team's Git skill source switched on for the work item's Project, at the
source's applied revision: on the hosted go, on a relaunch and on the Codex engine
(``launches.factory_skill_layers``)."""

import json
import re
import subprocess
from pathlib import Path
from typing import NamedTuple
from urllib.parse import quote
from uuid import uuid4

import pytest

from cowork.coding.project_store import CodeProjectStore
from cowork.coding.skill_layers import REPLACED_BUILT_IN, REPLACED_TEAM, REPLACED_TEAM_FOLDER, read_bundle
from cowork.coding.skill_library import SkillLibraryService
from cowork.coding.skill_runtime import _remove_folder
from cowork.common.paths import desktop_coding_root
from cowork.common.structured_logging import make_formatter
from cowork.db import session as db_session
from cowork.db.scoped import LOCAL_SCOPE
from cowork.factory.lineage import checkout_head
from cowork.factory import launches
from cowork.factory.contract import (
    ERROR_SKILL_HEADER, ERROR_SKILL_LAYER_HEADER, ERROR_SKILL_SOURCE_HEADER, PluginSkill,
)
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.write_path import read_transaction
from cowork.services.skills import BUILTIN_SKILLS_DIR, SkillService
from tests.factory import test_hosted_tab_relaunch as hosted
from tests.factory.test_launch_go import (  # noqa: F401 - the fixture
    OWNER, Store, _client, assert_nothing_used, check, recorded_go, refused_skill, store,
)
from tests.test_coding_skill_library import git, repository

START_WORK = "skills/start-work/SKILL.md"
NOTES = "skills/notes/SKILL.md"
SHIPPED = (BUILTIN_SKILLS_DIR / "start-work" / "SKILL.md").read_bytes().decode("utf-8")


def commit_start_work(repo: Path, *, body: str) -> None:
    """The team's Start work, which claims the built-in."""
    folder = repo / "skills" / "start-work"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "SKILL.md").write_text(
        "---\nname: start-work\ndescription: The team's Start work.\nmetadata:\n"
        f'  cowork.builtin: "start-work"\n---\n{body}\n', encoding="utf-8", newline="\n",
    )
    git(repo, "add", ".")
    git(repo, "commit", "-m", body)


class Team(NamedTuple):
    library: SkillLibraryService
    source_id: str
    repo: Path

    def applied_revision(self) -> str:
        return self.library.store.get(self.source_id).applied_revision

    def apply(self, *, body: str) -> None:
        """Commit a new Start work, fetch it and Apply it, as the Skills Library's Update does."""
        commit_start_work(self.repo, body=body)
        self.library.refresh(self.source_id)
        self.library.apply_update(self.source_id)


@pytest.fixture
def team(store, tmp_path, monkeypatch, native_windows_factory_listener) -> Team:
    """A team source in the desktop Code store with a claiming Start work and an ordinary skill, both switched on
    for the work item's Project. On Windows the go checks the MCP listener the engine starts, so one runs here."""
    # The Code store's Projects are the desktop store's, where the work item's Project lives.
    monkeypatch.setattr(db_session.settings.database, "uri", store.db_uri)
    repo = repository(tmp_path, "team-skills")
    commit_start_work(repo, body="The team's way, one.")
    notes = repo / "skills" / "notes"
    notes.mkdir()
    (notes / "SKILL.md").write_text(
        "---\nname: notes\ndescription: Notes.\n---\nTake notes.\n", encoding="utf-8", newline="\n",
    )
    git(repo, "add", ".")
    git(repo, "commit", "-m", "notes")
    root = desktop_coding_root()
    library = SkillLibraryService(root, CodeProjectStore(root))
    source = library.add(str(repo), git(repo, "branch", "--show-current"), "Team standards")
    library.set_project_items(store.project_id, source.id, [START_WORK, NOTES])
    return Team(library=library, source_id=source.id, repo=repo)


def launched(store: Store, *, session_id: str, relaunch: bool = False) -> dict[str, PluginSkill]:
    with read_transaction(db_uri=store.db_uri) as db:
        arguments = dict(
            session=db, session_id=session_id, project_id=store.project_id, work_kind=None, flow_agent="start_work",
        )
        skills = launches.relaunch_plugin_skills(**arguments).skills if relaunch else launches.launch_plugin_skills(
            **arguments,
        )
    return {skill.name: skill for skill in skills}


def test_the_hosted_go_bundles_the_teams_skill_at_its_applied_revision(store, team):
    first = launched(store, session_id="first")
    assert "The team's way, one." in first["start-work"].markdown
    assert [file.path for file in first["start-work"].files] == [REPLACED_BUILT_IN]
    assert set(first) == {"start-work", "findings-format"}
    [entry, _] = read_bundle(snapshot=launches.hosted_skill_runtime().snapshots / "first").skills
    assert (entry.layer, entry.source_id, entry.source_name, entry.version, entry.replaced) == (
        "team", team.source_id, "Team standards", team.applied_revision(), ["built_in"],
    )

    # A fetched commit is only available until the Project applies it.
    commit_start_work(team.repo, body="The team's way, two.")
    team.library.refresh(team.source_id)
    assert "The team's way, one." in launched(store, session_id="fetched")["start-work"].markdown

    team.library.apply_update(team.source_id)
    assert "The team's way, two." in launched(store, session_id="applied")["start-work"].markdown
    [entry, _] = read_bundle(snapshot=launches.hosted_skill_runtime().snapshots / "applied").skills
    assert entry.version == team.applied_revision() == git(team.repo, "rev-parse", "HEAD")


def test_a_relaunch_keeps_the_team_skill_it_launched_with(store, team):
    launched(store, session_id="session")
    team.apply(body="The team's way, two.")
    assert "The team's way, one." in launched(store, session_id="session", relaunch=True)["start-work"].markdown


def test_your_skill_above_the_team_carries_the_teams_as_replaced(store, team):
    folder = SkillService(LOCAL_SCOPE).root / "start-work"
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text(
        "---\nname: start-work\ndescription: My Start work.\nmetadata:\n  cowork.builtin: \"start-work\"\n---\n"
        "Follow `replaced/team.md`, with these changes: none.\n", encoding="utf-8", newline="\n",
    )
    skill = launched(store, session_id="session")["start-work"]
    files = {file.path: file.text for file in skill.files}
    assert set(files) == {REPLACED_BUILT_IN, REPLACED_TEAM}
    assert "The team's way, one." in files[REPLACED_TEAM]
    assert files[REPLACED_BUILT_IN] == SHIPPED
    [entry, _] = read_bundle(snapshot=launches.hosted_skill_runtime().snapshots / "session").skills
    assert (entry.layer, entry.replaced) == ("yours", ["team", "built_in"])


def test_your_thin_skill_over_the_team_carries_the_teams_references(store, team):
    """The team's Start work runs the checks its references hold, so a thin override that follows
    ``replaced/team.md`` gets them under ``replaced/team/``."""
    references = team.repo / "skills" / "start-work" / "references"
    references.mkdir()
    (references / "lint.md").write_text("Lint first.\n", encoding="utf-8", newline="\n")
    team.apply(body="Run the checks in references/lint.md.")
    folder = SkillService(LOCAL_SCOPE).root / "start-work"
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text(
        "---\nname: start-work\ndescription: My Start work.\nmetadata:\n  cowork.builtin: \"start-work\"\n---\n"
        "Follow `replaced/team.md`, with these changes: none.\n", encoding="utf-8", newline="\n",
    )
    files = {file.path: file.text for file in launched(store, session_id="session")["start-work"].files}
    assert set(files) == {REPLACED_BUILT_IN, REPLACED_TEAM, f"{REPLACED_TEAM_FOLDER}/references/lint.md"}
    assert "Run the checks in references/lint.md." in files[REPLACED_TEAM]
    assert files[f"{REPLACED_TEAM_FOLDER}/references/lint.md"] == "Lint first.\n"


def test_a_source_whose_clone_is_gone_falls_to_the_built_in_with_a_warning(store, team, caplog):
    # Git leaves its objects read-only, which Windows refuses to delete until the bit is cleared.
    _remove_folder(path=Path(team.library.store.get(team.source_id).cache_path), strict=True)
    assert launched(store, session_id="session")["start-work"].markdown == SHIPPED
    [logged] = [
        record for record in caplog.records if getattr(record, "event", None) == "factory_team_source_unavailable"
    ]
    assert (logged.project_id, logged.source_id, logged.error_class) == (
        store.project_id, team.source_id, "WorkspaceError",
    )


def test_a_clone_apply_moved_before_it_recorded_the_revision_leaves_the_go_the_built_in(store, team, caplog):
    """Apply switches the clone first and records the revision last, so a go in between never bundles the new
    revision's files under the old revision's name."""
    commit_start_work(team.repo, body="The team's way, two.")
    team.library.refresh(team.source_id)
    record = team.library.store.get(team.source_id)
    git(Path(record.cache_path), "switch", "--detach", record.available_revision)
    assert launched(store, session_id="session")["start-work"].markdown == SHIPPED
    [logged] = [
        record for record in caplog.records if getattr(record, "event", None) == "factory_team_source_unavailable"
    ]
    # The JSON log line keeps only the fields ``EVENT_FIELDS`` names, so the source id must be one of them.
    line = json.loads(make_formatter().format(logged))
    assert (line["source_id"], line["error_class"]) == (team.source_id, "RevisionMoved")


def _git_version() -> tuple[int, int]:
    printed = subprocess.run(["git", "--version"], check=True, capture_output=True, text=True).stdout
    found = re.search(r"(\d+)\.(\d+)", printed)
    assert found is not None, printed
    return int(found[1]), int(found[2])


#: Git learned the reftable format in 2.45 and ``git refs migrate`` in 2.46.
REFTABLE = pytest.mark.skipif(_git_version() < (2, 46), reason="This git can't make a reftable clone")


@REFTABLE
def test_a_clone_in_the_reftable_format_bundles_the_teams_skill(store, team):
    """A clone a user's git made in the reftable format names its HEAD in no file, so git reads it, and the go
    bundles the team's skill rather than refuse it."""
    cache = Path(team.library.store.get(team.source_id).cache_path)
    git(cache, "refs", "migrate", "--ref-format=reftable")
    assert (cache / ".git" / "HEAD").read_text(encoding="utf-8").strip() == "ref: refs/heads/.invalid"
    assert "The team's way, one." in launched(store, session_id="session")["start-work"].markdown
    [entry, _] = read_bundle(snapshot=launches.hosted_skill_runtime().snapshots / "session").skills
    assert (entry.layer, entry.version) == ("team", team.applied_revision())


@REFTABLE
def test_the_skills_library_clones_a_source_in_the_files_format_whatever_the_users_git_makes(
    store, tmp_path, monkeypatch,
):
    """A launch reads the clone's HEAD from its files, so the user's own default, in its config or its environment,
    doesn't choose the clone's format."""
    repo = repository(tmp_path, "team-skills")
    commit_start_work(repo, body="The team's way, one.")
    monkeypatch.setenv("GIT_DEFAULT_REF_FORMAT", "reftable")
    root = desktop_coding_root()
    library = SkillLibraryService(root, CodeProjectStore(root))
    source = library.add(str(repo), git(repo, "branch", "--show-current"), "Team standards")
    record = library.store.get(source.id)
    cache = Path(record.cache_path)
    assert git(cache, "rev-parse", "--show-ref-format") == "files"
    head = checkout_head(folder=cache)
    assert head is not None and head.commit == record.applied_revision


async def test_a_team_skill_that_cant_go_in_refuses_the_go_naming_it_and_its_source(store, team, caplog):
    """The card names the skill and the team source to fix or switch off in Code's Skills Library, in whatever
    script the source's name is written."""
    name = "Équipe 標準"
    team.library.store.update(team.source_id, lambda source: setattr(source, "name", name))
    clone = Path(team.library.store.get(team.source_id).cache_path)
    with (clone / "skills" / "start-work" / "diagram.png").open("wb") as stream:
        stream.truncate(9_000_000)
    recorded_go(store)
    async with _client() as client:
        response = await check(client, session_id=str(uuid4()))
    assert (response.status_code, response.json()) == (409, {"detail": "skill_unavailable"})
    assert refused_skill(response=response) == {
        ERROR_SKILL_HEADER: "start-work", ERROR_SKILL_LAYER_HEADER: "team", ERROR_SKILL_SOURCE_HEADER: quote(name, safe=""),
    }
    assert_nothing_used(store)
    [logged] = [record for record in caplog.records if getattr(record, "event", None) == "factory_skill_unavailable"]
    assert (logged.skill, logged.layer, logged.error_class) == ("start-work", "team", "SnapshotTooLarge")


#: A catalog of team skill sources the server can't parse: one a newer build wrote, one cut short, and one of
#: another shape.
UNREADABLE_CATALOGS = [
    pytest.param('{"schema_version": 2, "items": []}\n', id="newer"),
    pytest.param('{"schema_version": 1, "items": [', id="truncated"),
    pytest.param("[]\n", id="not_an_object"),
]


def _unreadable_catalog(*, library: SkillLibraryService, text: str) -> None:
    library.store.path.write_text(text, encoding="utf-8")


def test_an_unbound_build_loads_its_builtins_when_the_team_catalog_is_unreadable(store, team):
    team.library.set_project_items(store.project_id, team.source_id, [])
    _unreadable_catalog(library=team.library, text='{"schema_version": 1, "items": [')
    with read_transaction(db_uri=store.db_uri) as db:
        skills = launches.launch_plugin_skills(session=db, session_id=str(uuid4()), project_id=store.project_id,
                                              work_kind="feature", flow_agent="build")
    assert {"feature", "kickoff-ticket", "findings-format"}.issubset(skill.name for skill in skills)


@pytest.mark.parametrize("catalog", UNREADABLE_CATALOGS)
async def test_a_catalog_of_team_sources_that_cant_be_read_refuses_the_go_and_leaves_it_unused(
    store, team, caplog, catalog,
):
    """Leaving every source out would answer a Project with no team skill for could-not-read, and a retry of the
    go fails the same way, so the go refuses with a code of its own, whose card points to Code's Skills Library."""
    _unreadable_catalog(library=team.library, text=catalog)
    recorded_go(store)
    session_id = str(uuid4())
    async with _client() as client:
        response = await check(client, session_id=session_id)
    assert (response.status_code, response.json()) == (409, {"detail": "team_sources_unreadable"})
    assert_nothing_used(store)
    assert not (launches.hosted_skill_runtime().snapshots / session_id).exists()
    [logged] = [record for record in caplog.records if getattr(record, "event", None) == "factory_team_sources_unreadable"]
    assert logged.project_id == store.project_id


async def test_a_relaunch_that_resolves_afresh_refuses_a_catalog_it_cant_read(store, team, monkeypatch):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    async with _client() as client:
        agent = await hosted.launched(client=client, store=store)
        hosted._legacy_launch_without_receipt(store, agent)
        _remove_folder(path=launches.hosted_skill_runtime().snapshots / agent.session_id, strict=True)
        await hosted.exited(client=client, agent=agent, quitting=True)
        _unreadable_catalog(library=team.library, text='{"schema_version": 2, "items": []}\n')
        before = hosted.launches_of(store)
        response = await hosted.relaunch(
            client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq,
        )
    assert (response.status_code, response.json()) == (409, {"detail": "team_sources_unreadable"})
    assert hosted.launches_of(store) == before


def test_org_mode_and_another_project_read_no_team_source(store, team, add_factory_project, monkeypatch):
    other = add_factory_project(name="beta")
    with read_transaction(db_uri=store.db_uri) as db:
        [source] = launches.factory_skill_layers(session=db, project_id=store.project_id).team
        assert (source.source_id, source.name, source.enabled_paths) == (
            team.source_id, "Team standards", frozenset({START_WORK, NOTES}),
        )
        assert launches.factory_skill_layers(session=db, project_id=other).team == ()
        monkeypatch.setattr(launches, "tenant_scope_required", lambda: True)
        assert launches.factory_skill_layers(session=db, project_id=store.project_id).team == ()
