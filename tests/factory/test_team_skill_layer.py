"""A Factory agent's skill comes from a team's Git skill source switched on for the work item's Project, at the
source's applied revision: on the hosted go, on a relaunch and on the Codex engine
(``launches.factory_skill_layers``)."""

import shutil
from pathlib import Path
from typing import NamedTuple

import pytest

from cowork.coding.project_store import CodeProjectStore
from cowork.coding.skill_layers import REPLACED_BUILT_IN, REPLACED_TEAM, read_bundle
from cowork.coding.skill_library import SkillLibraryService
from cowork.common.paths import desktop_coding_root
from cowork.db import session as db_session
from cowork.db.scoped import LOCAL_SCOPE
from cowork.factory import launches
from cowork.factory.contract import PluginSkill
from cowork.factory.write_path import read_transaction
from cowork.services.skills import BUILTIN_SKILLS_DIR, SkillService
from tests.factory.test_launch_go import Store, store  # noqa: F401 - the fixture
from tests.test_coding_skill_library import git, repository

START_WORK = "skills/start-work/SKILL.md"
NOTES = "skills/notes/SKILL.md"
SHIPPED = (BUILTIN_SKILLS_DIR / "start-work" / "SKILL.md").read_bytes().decode("utf-8")


def commit_start_work(repo: Path, body: str) -> None:
    """The team's Start work, which claims the built-in."""
    folder = repo / "skills" / "start-work"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "SKILL.md").write_text(
        "---\nname: start-work\ndescription: The team's Start work.\nmetadata:\n"
        f'  cowork.builtin: "start-work"\n---\n{body}\n', encoding="utf-8",
    )
    git(repo, "add", ".")
    git(repo, "commit", "-m", body)


class Team(NamedTuple):
    library: SkillLibraryService
    source_id: str
    repo: Path

    def applied_revision(self) -> str:
        return self.library.store.get(self.source_id).applied_revision

    def apply(self, body: str) -> None:
        """Commit a new Start work, fetch it and Apply it, as the Skills Library's Update does."""
        commit_start_work(self.repo, body)
        self.library.refresh(self.source_id)
        self.library.apply_update(self.source_id)


@pytest.fixture
def team(store, tmp_path, monkeypatch) -> Team:
    """A team source in the desktop Code store with a claiming Start work and an ordinary skill, both switched on
    for the work item's Project."""
    # The Code store's Projects are the desktop store's, where the work item's Project lives.
    monkeypatch.setattr(db_session.settings.database, "uri", store.db_uri)
    repo = repository(tmp_path, "team-skills")
    commit_start_work(repo, "The team's way, one.")
    notes = repo / "skills" / "notes"
    notes.mkdir()
    (notes / "SKILL.md").write_text("---\nname: notes\ndescription: Notes.\n---\nTake notes.\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "notes")
    root = desktop_coding_root()
    library = SkillLibraryService(root, CodeProjectStore(root))
    source = library.add(str(repo), git(repo, "branch", "--show-current"), "Team standards")
    library.set_project_items(store.project_id, source.id, [START_WORK, NOTES])
    return Team(library=library, source_id=source.id, repo=repo)


def launched(store: Store, session_id: str, *, relaunch: bool = False) -> dict[str, PluginSkill]:
    plugin_skills = launches.relaunch_plugin_skills if relaunch else launches.launch_plugin_skills
    with read_transaction(db_uri=store.db_uri) as db:
        skills = plugin_skills(
            session=db, session_id=session_id, project_id=store.project_id, work_kind=None, flow_agent="start_work",
        )
    return {skill.name: skill for skill in skills}


def test_the_hosted_go_bundles_the_teams_skill_at_its_applied_revision(store, team):
    first = launched(store, "first")
    assert "The team's way, one." in first["start-work"].markdown
    assert [file.path for file in first["start-work"].files] == [REPLACED_BUILT_IN]
    assert set(first) == {"start-work", "findings-format"}
    [entry, _] = read_bundle(launches.hosted_skill_runtime().snapshots / "first").skills
    assert (entry.layer, entry.source_name, entry.version, entry.replaced) == (
        "team", "Team standards", team.applied_revision(), ["built_in"],
    )

    # A fetched commit is only available until the Project applies it.
    commit_start_work(team.repo, "The team's way, two.")
    team.library.refresh(team.source_id)
    assert "The team's way, one." in launched(store, "fetched")["start-work"].markdown

    team.library.apply_update(team.source_id)
    assert "The team's way, two." in launched(store, "applied")["start-work"].markdown
    [entry, _] = read_bundle(launches.hosted_skill_runtime().snapshots / "applied").skills
    assert entry.version == team.applied_revision() == git(team.repo, "rev-parse", "HEAD")


def test_a_relaunch_keeps_the_team_skill_it_launched_with(store, team):
    launched(store, "session")
    team.apply("The team's way, two.")
    assert "The team's way, one." in launched(store, "session", relaunch=True)["start-work"].markdown


def test_your_skill_above_the_team_carries_the_teams_as_replaced(store, team):
    folder = SkillService(LOCAL_SCOPE).root / "start-work"
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text(
        "---\nname: start-work\ndescription: My Start work.\nmetadata:\n  cowork.builtin: \"start-work\"\n---\n"
        "Follow `replaced/team.md`, with these changes: none.\n", encoding="utf-8",
    )
    skill = launched(store, "session")["start-work"]
    files = {file.path: file.text for file in skill.files}
    assert set(files) == {REPLACED_BUILT_IN, REPLACED_TEAM}
    assert "The team's way, one." in files[REPLACED_TEAM]
    assert files[REPLACED_BUILT_IN] == SHIPPED
    [entry, _] = read_bundle(launches.hosted_skill_runtime().snapshots / "session").skills
    assert (entry.layer, entry.replaced) == ("yours", ["team", "built_in"])


def test_a_source_whose_clone_is_gone_falls_to_the_built_in_with_a_warning(store, team, caplog):
    shutil.rmtree(team.library.store.get(team.source_id).cache_path)
    assert launched(store, "session")["start-work"].markdown == SHIPPED
    [logged] = [
        record for record in caplog.records if getattr(record, "event", None) == "factory_team_source_unavailable"
    ]
    assert (logged.project_id, logged.source_id, logged.error_class) == (
        store.project_id, team.source_id, "WorkspaceError",
    )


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
