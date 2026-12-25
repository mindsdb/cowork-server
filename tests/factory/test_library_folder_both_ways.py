"""Both ways for a project's own Library folder.

The refusals and the walk's filters decide for the person, so this table
builds realistic folders in ``tmp_path`` and runs each one through the real
routes: PATCH library-folder and POST its listing with the window's proof,
POST and DELETE on the Library's pages, and Delete of an archived page. Each row that
must be refused sits beside a row that must be taken, and each entry the walk
must skip sits beside one it must list. One run counts the wrong refusals and
the missed ones together, and the bar is zero of each.

Each row records what the code did as the ``outcome`` property, which
``--junitxml`` keeps, so a table of the rows reads its outcomes from a run.
A build without the library-folder routes answers 404 to them. Its
worktrees-folder and memory-folder pick routes and its store delete answer,
though: there the worktrees-folder and memory-folder rows that refuse a
Library folder are refusals this code adds, and ``delete-a-cowork-page-in-the-store``
removes the file as it does here.

A row named "scaled" monkeypatches its limit small. It keeps the same
boundary, limit + 1 beside exactly the limit, at a size a unit test builds.
"""

import errno
import hashlib
import os
import shutil
import sys
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NamedTuple, get_args
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from httpx import Response
from sqlmodel import Session

from cowork.coding.project_models import LocalFolderResource, ProjectResource, RepositoryResource
from cowork.common import paths
from cowork.common.paths import rejoined_path
from cowork.common.settings.app_settings import get_app_settings
from cowork.db import session as db_session
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.factory import library_folder
from cowork.factory.contract import (
    FACTORY_LIBRARY_PAGES_PATH,
    LIBRARY_MAX_BODY_BYTES,
    LIBRARY_WATCH_ENTRY_LIMIT,
    ExtraFoldersWrite,
    LibraryFolderClashKind,
    LibraryFolderRefusal,
    WorktreesFolderRefusal,
)
from cowork.factory.library_contracts import path_key
from cowork.factory.library_folder import LIBRARY_FOLDER_REFUSED
from cowork.factory.project_extra_folders import save_extra_folders
from cowork.factory.standards_contract import FACTORY_MEMORY_FOLDER_PATH, MemoryFolderRefusal
from cowork.managed import ManagedFolder
from cowork.models.project import Project
from cowork.services.artifact_files import MAX_PATH_PARTS
from cowork.services.project_repositories import ProjectRepositoryService
from cowork.services.projects import ProjectService
from tests.factory.conftest import FactoryHome
from tests.factory.test_library_folder import (
    NFD_NAME,
    PERMISSION_BITS,
    POSIX_ONLY,
    _add_project,
    _an_agents_worktree_in,
    _cowork_named,
    _look,
    _pages,
    _path,
    _plan,
    _real,
    _save,
    _save_handing_over,
    _set_folder,
    _store_file,
    _the_persons_home,
    folder_api,  # noqa: F401  (a fixture)
)
from tests.factory.test_library_memory_folder import other_store  # noqa: F401  (a fixture)
from tests.factory.test_library_project_folder import _put, _row, _save as _save_page
from tests.factory.test_library_watcher import _configured

#: What a row may end in: a Library folder refusal's code, a worktrees folder pick refusal's code, a memory folder
#: pick refusal's code, or what the head did instead.
Outcome = LibraryFolderRefusal | WorktreesFolderRefusal | MemoryFolderRefusal | Literal[
    # A Save or a listing that took the folder.
    "allow",
    # A listing that found the folder over a limit and listed nothing.
    "over_limit",
    # An entry the walk listed as a page, skipped, or left as the project's own page.
    "list", "skip", "own",
    # A delete that kept the page's file, or removed it.
    "keep", "remove",
    # A watcher that watches every page folder, or stopped exactly the one past its limit.
    "watched", "stop_one_folder", "stop_more",
]

DROPBOX = Path("Library", "CloudStorage", "Dropbox")
ICLOUD_DRIVE = Path("Library", "Mobile Documents", "com~apple~CloudDocs")
#: A repository of notes a person keeps in ~/Projects, which no project uses.
NOTES = {
    "README.md": b"# Pat's notes\n",
    "areas/eng/2026/Q4 review/Login flake.md": b"# Login flake\n\nRetry the token refresh.\n",
    "people/Sam.md": b"# Sam\n\n1:1 notes.\n",
}
#: The note a team committed, in the same bytes as the base's delete row.
COMMITTED = b"# Q4 planning\n\nWhat the team committed to.\n"
#: The entry limit the "scaled" rows run.
SCALED_ENTRY_LIMIT = 50
#: The Markdown file limit the full-size rows run: a boundary as large as a
#: person's notes repository, at a size one test run builds in seconds.
FULL_SIZE_FILE_LIMIT = 10_000
#: A writable folder on a volume other than the one that holds ``tmp_path``,
#: such as a mounted disk image, for the row that saves a folder there.
OTHER_VOLUME_VAR = "COWORK_TEST_OTHER_VOLUME"
#: Where the person picks the folder for new worktrees, in Settings › Factory › Work.
WORKTREES_FOLDER_PATH = "/api/v1/factory/worktrees-folder"


@dataclass(frozen=True)
class Scene:
    """One row's world. ``user`` is the person's home folder, which holds
    Cowork's data folder (``store.home``) as ~ holds ~/.cowork. In
    ~/Projects are alpha's own folder ``app`` and the project ``work``'s,
    each a repository with a remote, and ``notes``, a repository of notes no
    project uses. The project ``team`` keeps its Library in a Dropbox folder."""

    api: TestClient
    store: FactoryHome
    project_id: str
    user: Path
    monkeypatch: pytest.MonkeyPatch
    request: pytest.FixtureRequest
    #: Makes another store of this build in a folder and answers its URI, as ``other_store`` does.
    other_store: Callable[[Path], str]

    @property
    def projects(self) -> Path:
        return self.user / "Projects"

    @property
    def notes(self) -> Path:
        return self.projects / "notes"

    @property
    def team_notes(self) -> Path:
        return self.user / DROPBOX / "Team Notes"


class Seen(NamedTuple):
    """What a row's run saw: the outcome, and beside it what it found with what it must find."""

    outcome: Outcome
    got: object = None
    want: object = None


@dataclass(frozen=True)
class Row:
    """One case: its id, what it must end in, and how it runs."""

    case: str
    must: Outcome
    run: Callable[[Scene], Seen]


class Clash(NamedTuple):
    """The folder an overlap refusal names: as stored, its kind, and whether it is the saving project's own."""

    folder: Path | str
    kind: LibraryFolderClashKind
    this_project: bool = False


@dataclass(frozen=True)
class Pick:
    """One Save: the folder the person picked and the project it is for, with
    the fields a refusal must carry beside its code and the files a taken
    folder's listing must add."""

    folder: Path | str
    project_id: str | None = None
    project_name: str | None = None
    clash: Clash | None = None
    limit: int | None = None
    path: str | None = None
    listed: tuple[str, ...] = ()


# --- Building a person's folders ---------------------------------------------


def _repository(folder: Path, *, remote: str, files: dict[str, bytes]) -> Path:
    """A git repository as a person keeps one: ``.git`` with a remote, and ``files``."""
    _put(folder=folder, path=".git/HEAD", body=b"ref: refs/heads/main\n")
    _put(folder=folder, path=".git/config", body=(
        f'[core]\n\trepositoryformatversion = 0\n[remote "origin"]\n\turl = git@example.test:{remote}.git\n'
    ).encode())
    for path, body in files.items():
        _put(folder=folder, path=path, body=body)
    return folder


def _move_project(*, db_uri: str, project_id: str, path: Path) -> None:
    with Session(db_session.get_engine(db_uri)) as session:
        project = session.get(Project, UUID(project_id))
        project.path = str(path)
        session.add(project)
        session.commit()


def _lock(scene: Scene, folder: Path, mode: int) -> None:
    """Set ``folder``'s permission bits until the row ends."""
    folder.chmod(mode)
    scene.request.addfinalizer(lambda: folder.chmod(0o755))


def _case_insensitive(scene: Scene) -> None:
    probe = scene.user / "Case Probe"
    probe.mkdir()
    try:
        if not (scene.user / "case probe").exists():
            pytest.skip("needs a case-insensitive volume, as APFS is by default")
    finally:
        probe.rmdir()


def _normalization_insensitive(scene: Scene) -> None:
    probe = scene.user / unicodedata.normalize("NFC", "Probe é")
    probe.mkdir()
    try:
        if not (scene.user / unicodedata.normalize("NFD", "Probe é")).exists():
            pytest.skip("needs a volume that opens a name in NFC and in NFD as one, as APFS does")
    finally:
        probe.rmdir()


@pytest.fixture
def scene(  # noqa: F811
    folder_api, factory_home, factory_work_item_project, other_store, tmp_path, monkeypatch, request,
) -> Scene:
    db_uri = factory_home.db_uri
    projects = tmp_path / "Projects"
    app = _repository(projects / "app", remote="team/app", files={
        "README.md": b"# App\n", "docs/architecture.md": b"# Architecture\n", "src/main.py": b"print('app')\n",
    })
    _move_project(db_uri=db_uri, project_id=factory_work_item_project, path=app)
    work = _repository(projects / "work", remote="team/work", files={"docs/onboarding.md": b"# Onboarding\n"})
    _add_project(db_uri=db_uri, name="work", path=work)
    _repository(projects / "notes", remote="pat/notes", files=NOTES)
    team_notes = tmp_path / DROPBOX / "Team Notes"
    _put(folder=team_notes, path="standups/2026-12-08.md", body=b"# Standup\n")
    team = _add_project(db_uri=db_uri, name="team", path=factory_home.home / "projects" / "team")
    assert _save(folder_api, project_id=team, folder=team_notes).status_code == 200
    return Scene(
        api=folder_api, store=factory_home, project_id=factory_work_item_project, user=tmp_path,
        monkeypatch=monkeypatch, request=request, other_store=other_store,
    )


# --- Running a Save or a listing ---------------------------------------------


def _setting(scene: Scene, *, project_id: str) -> str | None:
    return scene.api.get(_path(project_id=project_id)).json()["folder"]


def _listed_keys(scene: Scene, *, project_id: str) -> frozenset[str]:
    """The ``path_key`` of each page a listing added for the project."""
    pages = _pages(db_uri=scene.store.db_uri, project_id=project_id)
    return frozenset(path_key(path=path) for path, page in pages.items() if page.file_origin == "folder")


def _answered(scene: Scene, *, response: Response, project_id: str, before: str | None, pick: Pick) -> Seen:
    if response.status_code == 409:
        detail = response.json()["detail"]
        refused = LIBRARY_FOLDER_REFUSED.validate_python(detail)
        # Every refusal leaves the setting as it was.
        assert _setting(scene, project_id=project_id) == before
        extras = {"project_name": pick.project_name, "limit": pick.limit, "path": pick.path}
        if pick.clash is not None:
            extras |= {
                "folder": str(pick.clash.folder), "folder_kind": pick.clash.kind, "this_project": pick.clash.this_project,
            }
        want = {"error": refused.error, **{name: value for name, value in extras.items() if value is not None}}
        return Seen(refused.error, got=detail, want=want)
    assert response.status_code == 200, response.text
    answer = response.json()
    if answer["over_limit"] is not None:
        return Seen("over_limit", got=(answer["over_limit"], answer["listed"]), want=("markdown_files", 0))
    got = (answer["folder"], _listed_keys(scene, project_id=project_id))
    return Seen("allow", got=got, want=(_real(Path(pick.folder)), frozenset(path_key(path=p) for p in pick.listed)))


def _saved(scene: Scene, pick: Pick) -> Seen:
    project_id = pick.project_id or scene.project_id
    before = _setting(scene, project_id=project_id)
    response = _save(scene.api, project_id=project_id, folder=pick.folder)
    return _answered(scene, response=response, project_id=project_id, before=before, pick=pick)


def _save_row(build: Callable[[Scene], Pick]) -> Callable[[Scene], Seen]:
    return lambda scene: _saved(scene, build(scene))


def _handed_over(change: Callable[[Scene], None]) -> Callable[[Scene], Seen]:
    """Plan the notes repository with a log.md of the person's, let ``change`` happen while the dialog is open, then
    save it, handing the log.md over as the plan offered it."""
    def run(scene: Scene) -> Seen:
        _put(folder=scene.notes, path="log.md", body=b"# Log\n\nOurs.\n")
        planned = _plan(scene.api, project_id=scene.project_id, folder=scene.notes)
        offers = [offer for offer in planned.json()["project_page_files"] if offer["path"] == "log.md"]
        assert [offer["may_take"] for offer in offers] == [True]
        change(scene)
        before = _setting(scene, project_id=scene.project_id)
        response = _save_handing_over(scene.api, project_id=scene.project_id, folder=scene.notes, offers=offers)
        pick = Pick(folder=scene.notes, path="log.md" if response.status_code == 409 else None,
                    listed=(*NOTES, "log.md"))
        return _answered(scene, response=response, project_id=scene.project_id, before=before, pick=pick)
    return run


def _the_person_edits_that_log(scene: Scene) -> None:
    (scene.notes / "log.md").write_bytes(b"# Log\n\nOurs.\n\nOne more line.\n")


def _the_person_edits_another_note(scene: Scene) -> None:
    (scene.notes / "people/Sam.md").write_bytes(b"# Sam\n\nMoved to Tuesdays.\n")


def _looked(change: Callable[[Scene], Pick]) -> Callable[[Scene], Seen]:
    """Save the notes repository, let the person ``change`` it, then "Look for new files"."""
    def run(scene: Scene) -> Seen:
        assert _save(scene.api, project_id=scene.project_id, folder=scene.notes).status_code == 200
        pick = change(scene)
        before = _setting(scene, project_id=scene.project_id)
        response = _look(scene.api, project_id=scene.project_id)
        return _answered(scene, response=response, project_id=scene.project_id, before=before, pick=pick)
    return run


def _source_page(scene: Scene, *, project_id: str, title: str, markdown: str) -> tuple[str, str]:
    """Add a source page through the Library's route, as the window does, and answer its id and path."""
    response = scene.api.post(FACTORY_LIBRARY_PAGES_PATH, json={
        "project_id": project_id, "title": title, "source": {"type": "text", "markdown": markdown},
    })
    assert response.status_code == 201, response.text
    page_id = response.json()["page_id"]
    return page_id, _row(db_uri=scene.store.db_uri, page_id=page_id).path


# --- The Save's refusals, each beside the folder next to it -------------------


def _a_link_to_the_notes(scene: Scene) -> Pick:
    link = scene.user / "Desktop" / "Notes"
    link.parent.mkdir()
    link.symlink_to(scene.notes)
    return Pick(folder=link)


def _a_folder_under_a_linked_parent(scene: Scene) -> Pick:
    # As /tmp is a link to /private/tmp on macOS.
    real = scene.user / "private" / "tmp"
    _put(folder=real / "meeting notes", path="standup.md", body=b"# Standup\n")
    (scene.user / "tmp").symlink_to(real)
    return Pick(folder=scene.user / "tmp" / "meeting notes", listed=("standup.md",))


def _the_notes_by_macos_var_spelling(scene: Scene) -> Pick:
    real = str(scene.notes)
    if sys.platform != "darwin" or not real.startswith("/private/var/"):
        pytest.skip("macOS's /var, a link to /private/var")
    return Pick(folder=real.removeprefix("/private"), listed=tuple(NOTES))


def _the_stores_library_folder(scene: Scene) -> Pick:
    # Where the store keeps the pages of a project with no folder of its own.
    library = scene.store.home / "library"
    library.mkdir(exist_ok=True)
    return Pick(folder=library)


def _an_agents_worktree(scene: Scene) -> Pick:
    # A worktree in the original root, in Cowork's data folder.
    worktree = scene.store.home / "factory" / "worktrees" / "s1"
    worktree.mkdir(parents=True)
    return Pick(folder=worktree)


def _the_worktrees_folder(scene: Scene) -> Path:
    """~/Developer, which the person picked for new worktrees, with an agent's worktree of the app in its
    ``_cowork-factory`` folder and a repository of their own beside it."""
    developer = scene.user / "Developer"
    _put(folder=developer / "_cowork-factory" / "workspaces" / "s1" / "app", path="docs/architecture.md",
         body=b"# Architecture\n")
    response = scene.api.put(WORKTREES_FOLDER_PATH, json={"folder": str(developer)})
    assert response.status_code == 200, response.text
    _repository(developer / "handbook", remote="team/handbook", files={
        "docs/index.md": b"# Handbook\n", "docs/how we work.md": b"# How we work\n",
    })
    return developer


def _docs_in_an_agents_worktree(scene: Scene) -> Pick:
    return Pick(folder=_the_worktrees_folder(scene) / "_cowork-factory" / "workspaces" / "s1" / "app" / "docs")


def _a_sibling_of_the_worktrees_folder(scene: Scene) -> Pick:
    notes = _the_worktrees_folder(scene) / "notes"
    _put(folder=notes, path="ideas.md", body=b"# Ideas\n")
    return Pick(folder=notes, listed=("ideas.md",))


def _docs_of_a_repository_next_to_the_worktrees_folder(scene: Scene) -> Pick:
    return Pick(folder=_the_worktrees_folder(scene) / "handbook" / "docs", listed=("index.md", "how we work.md"))


def _docs_in_another_stores_worktree(scene: Scene) -> Pick:
    # Another organization's store, signed in on this Mac, keeps its worktrees in ~/Work.
    docs = scene.user / "Work" / "_cowork-factory" / "workspaces" / "s2" / "api" / "docs"
    _put(folder=docs, path="api.md", body=b"# API\n")
    return Pick(folder=docs)


def _a_folder_named_cowork_factory_notes(scene: Scene) -> Pick:
    notes = scene.user / "_cowork-factory-notes"
    _put(folder=notes, path="plan.md", body=b"# Plan\n")
    return Pick(folder=notes, listed=("plan.md",))


def _the_data_folder_through_a_linked_parent(scene: Scene) -> Pick:
    (scene.user / "Links").mkdir()
    (scene.user / "Links" / "me").symlink_to(scene.user)
    return Pick(folder=scene.user / "Links" / "me" / scene.store.home.name)


def _a_folder_named_like_the_data_folder(scene: Scene) -> Pick:
    beside = scene.user / f"{scene.store.home.name} notes"
    _put(folder=beside, path="a.md", body=b"# A\n")
    return Pick(folder=beside, listed=("a.md",))


def _the_data_folder_in_another_case(scene: Scene) -> Pick:
    _case_insensitive(scene)
    return Pick(folder=scene.user / scene.store.home.name.upper())


def _the_shared_home(scene: Scene) -> Path:
    """A second account's sidecar. Desktop main runs it on that account's own root, ``accounts/<id>`` in the
    shared home, and names the shared home in ``COWORK_SHARED_HOME``. The shared home holds the first account's
    stores and its original worktrees root, with an agent's worktree of the app. Here ~/.cowork stands for the
    shared home and the store for the second account's root."""
    shared = scene.user / ".cowork"
    worktree = shared / "factory" / "worktrees" / "workspaces" / "s1" / "app"
    _put(folder=worktree, path=".git", body=b"gitdir: /elsewhere/.git/worktrees/app\n")
    _put(folder=worktree, path="README.md", body=b"# App\n")
    _put(folder=worktree, path="docs/architecture.md", body=b"# Architecture\n")
    _put(folder=shared / "accounts" / "other" / "library", path="plan.md", body=b"# Plan\n")
    scene.monkeypatch.setenv("COWORK_SHARED_HOME", str(shared))
    return shared


def _a_sibling_of_the_shared_home(scene: Scene) -> Pick:
    notes = _the_shared_home(scene).parent / "notes"
    _put(folder=notes, path="ideas.md", body=b"# Ideas\n")
    return Pick(folder=notes, listed=("ideas.md",))


def _cowork_s_data_by_name(scene: Scene) -> Path:
    """Every build's data on disk at the names it gives it (``cowork_data_locations``), with the Preview build's
    agent worktree of the app in its home. The person's home folder is ``scene.user``, as ~, and
    ``scene.user / "root"`` stands for the disk's root, whose /Library holds the installer's system provision
    folder. Answers the app-data folder of the platform the row runs on: ~/Library/Application Support on
    macOS."""
    app_data = _the_persons_home(user=scene.user, root=scene.user / "root", monkeypatch=scene.monkeypatch)
    for location in paths.cowork_data_locations(platform=sys.platform):
        location.mkdir(parents=True, exist_ok=True)
    _an_agents_worktree_in(home=scene.user / ".cowork-preview")
    _put(folder=app_data / "anton", path="notes.md", body=b"# Notes\n")
    return app_data


def _another_builds_home(scene: Scene) -> Pick:
    _cowork_s_data_by_name(scene)
    return Pick(folder=scene.user / ".cowork-preview")


def _the_installers_provision_folder(scene: Scene) -> Pick:
    _cowork_s_data_by_name(scene)
    return Pick(folder=scene.user / ".cowork-provision")


def _the_system_library(scene: Scene) -> Pick:
    # /Library, which holds the installer's system provision folder.
    _cowork_s_data_by_name(scene)
    return Pick(folder=scene.user / "root" / "Library")


def _prods_electron_profile(scene: Scene) -> Pick:
    return Pick(folder=_cowork_s_data_by_name(scene) / "anton")


def _docs_in_another_builds_agent_worktree(scene: Scene) -> Pick:
    # A prod sidecar beside the Preview build's agent worktree.
    _cowork_s_data_by_name(scene)
    return Pick(folder=scene.user / ".cowork-preview" / "factory" / "worktrees" / "workspaces" / "s1" / "app" / "docs")


def _a_folder_named_like_a_build_home(scene: Scene) -> Pick:
    _cowork_s_data_by_name(scene)
    notes = scene.user / ".cowork-notes"
    _put(folder=notes, path="plan.md", body=b"# Plan\n")
    return Pick(folder=notes, listed=("plan.md",))


def _the_notes_beside_every_builds_data(scene: Scene) -> Pick:
    _cowork_s_data_by_name(scene)
    return Pick(folder=scene.notes, listed=tuple(NOTES))


def _an_icloud_vault_beside_the_app_data_folder(scene: Scene) -> Pick:
    _cowork_s_data_by_name(scene)
    vault = scene.user / "Library" / "Mobile Documents" / "iCloud~md~obsidian" / "Documents" / "Vault"
    _put(folder=vault, path="Daily/2026-12-11.md", body=b"# Today\n")
    return Pick(folder=vault, listed=("Daily/2026-12-11.md",))


def _a_sibling_of_another_projects_folder(scene: Scene) -> Pick:
    sibling = scene.projects / "work notes"
    _put(folder=sibling, path="retro.md", body=b"# Retro\n")
    return Pick(folder=sibling, listed=("retro.md",))


def _another_projects_folder_in_another_case(scene: Scene) -> Pick:
    _case_insensitive(scene)
    return Pick(folder=scene.projects / "WORK", project_name="work", clash=Clash(scene.projects / "work", "location"))


def _named_by_work(scene: Scene, resource: ProjectResource) -> None:
    """Add ``resource`` to the project ``work``, as its Code settings do."""
    with Session(db_session.get_engine(scene.store.db_uri)) as session:
        scoped = ScopedSession(session, LOCAL_SCOPE)
        project = ProjectService(scoped).get_project_by_name("work")
        ProjectRepositoryService(scoped).add_resource(project, resource)


def _a_folder_work_lists(scene: Scene) -> Path:
    """~/Documents/Work drafts, a folder the project ``work`` lists, where Factory's agents work in place."""
    drafts = scene.user / "Documents" / "Work drafts"
    _put(folder=drafts, path="pitch/outline.md", body=b"# Outline\n")
    _named_by_work(scene, LocalFolderResource(
        id="drafts", name="Work drafts", path=str(drafts), computer_id="this-mac",
    ))
    return drafts


def _work_lists_pick(scene: Scene, *, pick: Callable[[Path], Path]) -> Pick:
    """A Save of ``pick`` of the folder the project ``work`` lists, refused for that folder."""
    drafts = _a_folder_work_lists(scene)
    return Pick(folder=pick(drafts), project_name="work", clash=Clash(drafts, "listed"))


def _a_sibling_of_a_folder_work_lists(scene: Scene) -> Pick:
    sibling = _a_folder_work_lists(scene).parent / "Personal drafts"
    _put(folder=sibling, path="letter.md", body=b"# Letter\n")
    return Pick(folder=sibling, listed=("letter.md",))


def _a_checkout_with_no_remote_work_names(scene: Scene) -> Pick:
    """~/Projects/scratch, a repository with no remote the project ``work`` names: Factory's agents work in it in
    place, with no branch or PR."""
    scratch = scene.projects / "scratch"
    _put(folder=scratch, path=".git/HEAD", body=b"ref: refs/heads/main\n")
    _put(folder=scratch, path="plan.md", body=b"# Plan\n")
    _named_by_work(scene, RepositoryResource(
        id="scratch", name="scratch", local_path=str(scratch), computer_id="this-mac",
    ))
    return Pick(folder=scratch, project_name="work", clash=Clash(scratch, "repository"))


def _the_notes_repository_work_names_with_its_remote(scene: Scene) -> Pick:
    """The notes repository, which the project ``work`` names with its remote: Factory's agents work in worktrees
    of it, so it may be a Library folder too."""
    _named_by_work(scene, RepositoryResource(
        id="notes", name="notes", source_url="https://github.com/pat/notes.git", local_path=str(scene.notes),
    ))
    return Pick(folder=scene.notes, listed=tuple(NOTES))


def _shared_prompts(scene: Scene, *, project_id: str) -> Path:
    """~/Documents/Shared prompts, which ``project_id`` lists as an extra folder its agents read and write."""
    shared = scene.user / "Documents" / "Shared prompts"
    _put(folder=shared, path="review.md", body=b"# Review prompt\n")
    save_extra_folders(
        db_uri=scene.store.db_uri, project_id=UUID(project_id), write=ExtraFoldersWrite(folders=[str(shared)]),
    )
    return shared


def _a_folder_on_the_desk_that_holds_this_projects_own_folder(scene: Scene) -> Pick:
    """~/Desk, which holds only this project's own folder, chosen when the project was made."""
    app = scene.user / "Desk" / "app"
    _put(folder=app, path="README.md", body=b"# App\n")
    _move_project(db_uri=scene.store.db_uri, project_id=scene.project_id, path=app)
    return Pick(folder=app.parent, listed=("app/README.md",))


def _this_projects_own_folder_cowork_made(scene: Scene) -> Pick:
    """This project's own folder when Cowork made it in the projects root, which deleting the project removes. The
    projects root is one of Cowork's data folders wherever ``COWORK_PROJECTS_DIR`` moves it (``private_stores``)."""
    made = Path(get_app_settings().project.root_dir) / "alpha"
    _put(folder=made, path="notes.md", body=b"# Notes\n")
    _move_project(db_uri=scene.store.db_uri, project_id=scene.project_id, path=made)
    return Pick(folder=made)


def _this_projects_own_folder_another_project_lists_as_an_extra_folder(scene: Scene) -> Pick:
    """~/Documents/Shared prompts, which ``work`` lists as an extra folder, chosen afterwards as this project's own
    folder: ``work``'s agents still write there unasked."""
    with Session(db_session.get_engine(scene.store.db_uri)) as session:
        work = ProjectService(ScopedSession(session, LOCAL_SCOPE)).get_project_by_name("work")
    shared = _shared_prompts(scene, project_id=str(work.id))
    _move_project(db_uri=scene.store.db_uri, project_id=scene.project_id, path=shared)
    return Pick(folder=shared, project_name="work", clash=Clash(shared, "extra"))


def _this_projects_own_folder_inside_another_projects_folder(scene: Scene) -> Pick:
    """~/Projects, the folder of a project ``monorepo``, which holds this project's own folder: ``monorepo``'s chats
    and agents still write there unasked."""
    _add_project(db_uri=scene.store.db_uri, name="monorepo", path=scene.projects)
    return Pick(folder=scene.projects / "app", project_name="monorepo", clash=Clash(scene.projects, "location"))


def _this_projects_own_folder_another_stores_project_uses(scene: Scene) -> Pick:
    """This project's own folder, which a project ``clients`` in another organization's store of this build also
    keeps as its own."""
    db_uri = scene.other_store(scene.store.home / "orgs" / "agency")
    _add_project(db_uri=db_uri, name="clients", path=scene.projects / "app")
    return Pick(folder=scene.projects / "app", project_name="clients", clash=Clash(scene.projects / "app", "location"))


def _this_projects_own_folder_another_project_lists(scene: Scene) -> Pick:
    """This project's own folder, which ``work`` lists, so its agents work there in place."""
    app = scene.projects / "app"
    _named_by_work(scene, LocalFolderResource(id="app", name="App", path=str(app), computer_id="this-mac"))
    return Pick(folder=app, project_name="work", clash=Clash(app, "listed"))


def _this_projects_own_folder_a_link_to_another_projects_folder(scene: Scene) -> Pick:
    """``work``'s folder, picked where this project's own folder is a link to it: the link leaves this project's
    folder out, never ``work``'s."""
    link = scene.user / "Desk" / "app"
    link.parent.mkdir()
    link.symlink_to(scene.projects / "work", target_is_directory=True)
    _move_project(db_uri=scene.store.db_uri, project_id=scene.project_id, path=link)
    return Pick(folder=scene.projects / "work", project_name="work", clash=Clash(scene.projects / "work", "location"))


def _this_projects_own_folder_another_projects_folder_in_another_case(scene: Scene) -> Pick:
    """``work``'s folder, picked where this project's own folder names it in another case."""
    _case_insensitive(scene)
    _move_project(db_uri=scene.store.db_uri, project_id=scene.project_id, path=scene.projects / "WORK")
    return Pick(folder=scene.projects / "work", project_name="work", clash=Clash(scene.projects / "work", "location"))


def _a_folder_this_project_lists(scene: Scene) -> Pick:
    """~/Documents/Alpha drafts, a folder this project lists, where Factory's agents work in place."""
    drafts = scene.user / "Documents" / "Alpha drafts"
    _put(folder=drafts, path="draft.md", body=b"# Draft\n")
    with Session(db_session.get_engine(scene.store.db_uri)) as session:
        scoped = ScopedSession(session, LOCAL_SCOPE)
        project = ProjectService(scoped).get_project(UUID(scene.project_id))
        ProjectRepositoryService(scoped).add_resource(project, LocalFolderResource(
            id="alpha-drafts", name="Alpha drafts", path=str(drafts), computer_id="this-mac",
        ))
    return Pick(folder=drafts, project_name="alpha", clash=Clash(drafts, "listed", True))


def _a_folder_another_project_lists_as_an_extra_folder(scene: Scene) -> Pick:
    with Session(db_session.get_engine(scene.store.db_uri)) as session:
        work = ProjectService(ScopedSession(session, LOCAL_SCOPE)).get_project_by_name("work")
    shared = _shared_prompts(scene, project_id=str(work.id))
    return Pick(folder=shared, project_name="work", clash=Clash(shared, "extra"))


def _a_folder_this_project_lists_as_an_extra_folder(scene: Scene) -> Pick:
    """The person's own grant of write access to this project's agents, so its Library may hold the same files."""
    return Pick(folder=_shared_prompts(scene, project_id=scene.project_id), listed=("review.md",))


def _clients_store(scene: Scene) -> str:
    """Another organization's store on this Mac, whose project ``clients`` keeps its folder in ~/Clients."""
    db_uri = scene.other_store(scene.store.home / "orgs" / "agency")
    _add_project(db_uri=db_uri, name="clients", path=scene.user / "Clients")
    return db_uri


def _a_folder_another_stores_project_lists(scene: Scene) -> Pick:
    db_uri = _clients_store(scene)
    briefs = scene.user / "Documents" / "Client briefs"
    _put(folder=briefs, path="acme.md", body=b"# Acme\n")
    with Session(db_session.get_engine(db_uri)) as session:
        scoped = ScopedSession(session, LOCAL_SCOPE)
        ProjectRepositoryService(scoped).add_resource(
            ProjectService(scoped).get_project_by_name("clients"),
            LocalFolderResource(id="briefs", name="Client briefs", path=str(briefs), computer_id="this-mac"),
        )
    return Pick(folder=briefs, project_name="clients", clash=Clash(briefs, "listed"))


def _another_stores_library_folder(scene: Scene) -> Pick:
    db_uri = _clients_store(scene)
    shared = scene.user / DROPBOX / "Agency notes"
    _put(folder=shared, path="rates.md", body=b"# Rates\n")
    with Session(db_session.get_engine(db_uri)) as session:
        clients = ProjectService(ScopedSession(session, LOCAL_SCOPE)).get_project_by_name("clients")
    _set_folder(db_uri=db_uri, project_id=str(clients.id), folder=shared)
    return Pick(folder=shared, project_name="clients", clash=Clash(shared, "library"))


def _a_sibling_of_another_stores_library_folder(scene: Scene) -> Pick:
    _another_stores_library_folder(scene)
    sibling = scene.user / DROPBOX / "Agency notes archive"
    _put(folder=sibling, path="2025.md", body=b"# 2025\n")
    return Pick(folder=sibling, listed=("2025.md",))


def _docs_of_a_repository_with_a_remote(scene: Scene) -> Pick:
    handbook = _repository(scene.projects / "handbook", remote="team/handbook", files={
        "docs/index.md": b"# Handbook\n", "docs/how we work.md": b"# How we work\n", "src/build.py": b"",
    })
    return Pick(folder=handbook / "docs", listed=("index.md", "how we work.md"))


def _journal(scene: Scene, *, entries: int) -> tuple[Path, tuple[str, ...]]:
    """A journal of ``entries`` notes, one folder a month."""
    journal = scene.projects / "journal"
    paths = tuple(f"{index % 12 + 1:02}/{index:05} entry.md" for index in range(entries))
    for month in {path.split("/")[0] for path in paths}:
        (journal / month).mkdir(parents=True)
    for index, path in enumerate(paths):
        (journal / path).write_bytes(b"# Entry %d\n" % index)
    return journal, paths


def _exactly_the_file_limit(scene: Scene) -> Pick:
    scene.monkeypatch.setattr(library_folder, "LIBRARY_FOLDER_FILE_LIMIT", FULL_SIZE_FILE_LIMIT)
    journal, paths = _journal(scene, entries=FULL_SIZE_FILE_LIMIT)
    return Pick(folder=journal, listed=paths)


def _one_file_past_the_limit(scene: Scene) -> Pick:
    scene.monkeypatch.setattr(library_folder, "LIBRARY_FOLDER_FILE_LIMIT", FULL_SIZE_FILE_LIMIT)
    journal, _ = _journal(scene, entries=FULL_SIZE_FILE_LIMIT + 1)
    return Pick(folder=journal, limit=FULL_SIZE_FILE_LIMIT)


def _site(scene: Scene, *, vendor_files: int) -> Path:
    """A docs site's repository: ``.git``, ``README.md`` and ``vendor/`` count
    three entries, and ``vendor/`` holds the rest, at the scaled limit."""
    scene.monkeypatch.setattr(library_folder, "LIBRARY_FOLDER_WALK_ENTRY_LIMIT", SCALED_ENTRY_LIMIT)
    site = _repository(scene.projects / "site", remote="team/site", files={"README.md": b"# Site\n"})
    for index in range(vendor_files):
        _put(folder=site, path=f"vendor/{index}.js", body=b"")
    return site


def _exactly_the_entry_limit(scene: Scene) -> Pick:
    return Pick(folder=_site(scene, vendor_files=SCALED_ENTRY_LIMIT - 3), listed=("README.md",))


def _one_entry_past_the_limit(scene: Scene) -> Pick:
    return Pick(folder=_site(scene, vendor_files=SCALED_ENTRY_LIMIT - 2), limit=SCALED_ENTRY_LIMIT)


def _a_repository_heavy_in_skipped_folders(scene: Scene) -> Pick:
    site = _site(scene, vendor_files=0)
    for index in range(4 * SCALED_ENTRY_LIMIT):
        _put(folder=site, path=f"node_modules/pkg{index}/index.js", body=b"")
        _put(folder=site, path=f".venv/lib/m{index}.py", body=b"")
    return Pick(folder=site, listed=("README.md",))


def _a_folder_no_one_may_read(scene: Scene) -> Pick:
    locked = scene.projects / "locked notes"
    _put(folder=locked, path="a.md", body=b"# A\n")
    _lock(scene, locked, 0o000)
    return Pick(folder=locked)


def _a_readable_folder_beside_an_unreadable_one(scene: Scene) -> Pick:
    _a_folder_no_one_may_read(scene)
    beside = scene.projects / "open notes"
    _put(folder=beside, path="a.md", body=b"# A\n")
    return Pick(folder=beside, listed=("a.md",))


def _a_folder_whose_parent_may_not_be_searched(scene: Scene) -> Pick:
    shared = scene.user / "Shared"
    _put(folder=shared / "notes", path="a.md", body=b"# A\n")
    _lock(scene, shared, 0o600)
    return Pick(folder=shared / "notes")


def _a_folder_with_an_unreadable_subfolder(scene: Scene) -> Pick:
    mixed = scene.projects / "mixed notes"
    _put(folder=mixed, path="a.md", body=b"# A\n")
    _put(folder=mixed, path="private/b.md", body=b"# B\n")
    _lock(scene, mixed / "private", 0o000)
    return Pick(folder=mixed, listed=("a.md",))


def _a_read_only_folder(scene: Scene) -> Pick:
    archive = scene.projects / "archive"
    _put(folder=archive, path="2019.md", body=b"# 2019\n")
    _lock(scene, archive, 0o555)
    return Pick(folder=archive)


def _a_writable_folder_of_read_only_notes(scene: Scene) -> Pick:
    kept = scene.projects / "kept notes"
    for name in ("a.md", "b.md"):
        _put(folder=kept, path=name, body=b"# kept\n").chmod(0o444)
    return Pick(folder=kept, listed=("a.md", "b.md"))


def _an_earlier_pages_file_saved_as_latin_1(scene: Scene) -> Pick:
    page_id, path = _source_page(scene, project_id=scene.project_id, title="Vendor call", markdown="# Vendor call\n")
    store_file = _store_file(factory_home=scene.store, project_id=scene.project_id, page_id=page_id)
    # An editor that saves in Latin-1 writes the file's é as one byte.
    store_file.write_bytes(b"# Vendor call\n\nCaf\xe9 at 10.\n")
    return Pick(folder=scene.notes, path=path)


def _an_earlier_pages_file_that_is_fine(scene: Scene) -> Pick:
    _source_page(scene, project_id=scene.project_id, title="Vendor call", markdown="# Vendor call\n")
    return Pick(folder=scene.notes, listed=tuple(NOTES))


def _a_different_file_at_an_earlier_pages_path(scene: Scene) -> Pick:
    _, path = _source_page(scene, project_id=scene.project_id, title="Vendor call", markdown="# Vendor call\n")
    _put(folder=scene.notes, path=path, body=b"# Vendor call\n\nMy own rewrite.\n")
    return Pick(folder=scene.notes, path=path)


def _the_same_name_at_another_path(scene: Scene) -> Pick:
    _, path = _source_page(scene, project_id=scene.project_id, title="Vendor call", markdown="# Vendor call\n")
    _put(folder=scene.notes, path=f"archive/{path}", body=b"# Vendor call, an old export\n")
    return Pick(folder=scene.notes, listed=(*NOTES, f"archive/{path}"))


def _a_different_file_at_that_path_in_another_case(scene: Scene) -> Pick:
    _case_insensitive(scene)
    _, path = _source_page(scene, project_id=scene.project_id, title="Vendor call", markdown="# Vendor call\n")
    _put(folder=scene.notes, path=path.replace("source/", "Source/", 1), body=b"# Vendor call\n\nMine.\n")
    return Pick(folder=scene.notes, path=path)


#: A screenshot a person pastes into a page, a PNG by its first bytes.
SCREENSHOT = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 4


def _a_pasted_screenshot(scene: Scene) -> str:
    """Paste a screenshot into a source page through the window's route, and save the page with its link, as the
    window does. Answer the image's path, ``images/<name>``."""
    page_id, _ = _source_page(scene, project_id=scene.project_id, title="Login flow", markdown="# Login flow\n")
    response = scene.api.post(
        f"{FACTORY_LIBRARY_PAGES_PATH}/{page_id}/images", files={"file": ("shot.png", SCREENSHOT, "image/png")},
    )
    assert response.status_code == 201, response.text
    pasted = response.json()
    _save_page(db_uri=scene.store.db_uri, page_id=page_id, body=f"# Login flow\n\n![Login]({pasted['link']})\n".encode())
    return pasted["path"]


def _images_held(scene: Scene, *, held: Literal["file", "link", "read-only"], pasted: bool) -> Pick:
    """The notes repository with ``images`` in it as a file, as a link, or as a folder the sidecar may not write in
    that holds the person's own image, picked for the project with a pasted screenshot or with none."""
    if pasted:
        _a_pasted_screenshot(scene)
    images = scene.notes / "images"
    listed = tuple(NOTES)
    if held == "file":
        _put(folder=scene.notes, path="images", body=b"A file named images.")
    elif held == "link":
        images.symlink_to(scene.user / DROPBOX)
    else:
        _put(folder=scene.notes, path="images/team-logo.png", body=b"The team's logo.")
        _lock(scene, images, 0o555)
        # The person's own image lists as a page too.
        listed = (*listed, "images/team-logo.png")
    return Pick(folder=scene.notes, listed=listed)


def _another_file_at_a_pasted_images_name(scene: Scene) -> Pick:
    path = _a_pasted_screenshot(scene)
    _put(folder=scene.notes, path=path, body=b"The person's own edit of the screenshot.")
    return Pick(folder=scene.notes, path=path)


def _the_same_image_at_its_name(scene: Scene) -> Pick:
    path = _a_pasted_screenshot(scene)
    _put(folder=scene.notes, path=path, body=SCREENSHOT)
    return Pick(folder=scene.notes, listed=(*NOTES, path))


def _a_pasted_screenshot_in_the_store(scene: Scene, *, readable: bool) -> Pick:
    """A pasted screenshot that Cowork's own data folder keeps, readable or locked so the sidecar may not read it, as
    when someone changed the store's files. The notes repository is picked for the project either way."""
    path = _a_pasted_screenshot(scene)
    if not readable:
        _lock(scene, scene.store.home / "library" / scene.project_id / path, 0o000)
    # The Save copies the screenshot into the repository, where its listing finds it.
    return Pick(folder=scene.notes, listed=(*NOTES, path)) if readable else Pick(folder=scene.notes)


def _handbook_docs(scene: Scene) -> Path:
    return _docs_of_a_repository_with_a_remote(scene).folder


def _a_second_folder_for_a_project_that_has_one(scene: Scene) -> Pick:
    assert _save(scene.api, project_id=scene.project_id, folder=scene.notes).status_code == 200
    return Pick(folder=_handbook_docs(scene))


def _the_same_folder_saved_twice(scene: Scene) -> Seen:
    """The window sends the Save of the notes again, as a second click does,
    after the person added a note. The second Save answers the setting as GET
    answers it, with ``listed`` 0, and lists nothing: only the first Save's
    notes are pages."""
    assert _save(scene.api, project_id=scene.project_id, folder=scene.notes).status_code == 200
    _put(folder=scene.notes, path="inbox/New idea.md", body=b"# New idea\n")
    setting = scene.api.get(_path(project_id=scene.project_id)).json()
    pick = Pick(folder=scene.notes, listed=tuple(NOTES))
    response = _save(scene.api, project_id=scene.project_id, folder=pick.folder)
    if response.status_code != 200:
        return _answered(scene, response=response, project_id=scene.project_id, before=setting["folder"], pick=pick)
    got = (response.json(), _listed_keys(scene, project_id=scene.project_id))
    answer = {**setting, "listed": 0, "unlisted_files": 0, "unread_folders": 0, "skipped_files": []}
    return Seen("allow", got=got, want=(answer, frozenset(path_key(path=path) for path in NOTES)))


def _that_folder_for_a_second_project(scene: Scene) -> Pick:
    assert _save(scene.api, project_id=scene.project_id, folder=scene.notes).status_code == 200
    beta = _add_project(db_uri=scene.store.db_uri, name="beta", path=scene.store.home / "projects" / "beta")
    return Pick(folder=_handbook_docs(scene), project_id=beta, listed=("index.md", "how we work.md"))


def _a_sibling_of_another_projects_library_folder(scene: Scene) -> Pick:
    sibling = scene.user / DROPBOX / "Team Notes archive"
    _put(folder=sibling, path="2025.md", body=b"# 2025\n")
    return Pick(folder=sibling, listed=("2025.md",))


def _a_relative_path(scene: Scene) -> Pick:
    # The folder exists from the sidecar's working folder, so only the check that the path is absolute refuses it.
    scene.monkeypatch.chdir(scene.user)
    return Pick(folder="Projects/notes")


def _an_icloud_drive_folder(scene: Scene) -> Pick:
    notes = scene.user / ICLOUD_DRIVE / "Notes"
    _put(folder=notes, path="Ideas.md", body=b"# Ideas\n")
    # A note iCloud evicted from this Mac: a hidden placeholder until it is downloaded.
    _put(folder=notes, path=".Plan.md.icloud", body=b"bplist00")
    return Pick(folder=notes, listed=("Ideas.md",))


def _a_dropbox_folder_named_with_an_apostrophe(scene: Scene) -> Pick:
    notes = scene.user / DROPBOX / "Pat's Notes"
    _put(folder=notes, path="Reading list.md", body=b"# Reading list\n")
    return Pick(folder=notes, listed=("Reading list.md",))


def _a_volumes_shaped_path(scene: Scene) -> Pick:
    notes = scene.user / "Volumes" / "Work SSD" / "Notes"
    _put(folder=notes, path="Field trip.md", body=b"# Field trip\n")
    return Pick(folder=notes, listed=("Field trip.md",))


def _a_folder_on_another_volume(scene: Scene) -> Seen:
    """Notes on an external drive while the store stays on the start-up
    disk. A Save copies nothing across, and an edit in Cowork's editor then
    checks the room on both disks before it writes the note."""
    volume = os.environ.get(OTHER_VOLUME_VAR)
    if not volume:
        pytest.skip(f"set {OTHER_VOLUME_VAR} to a writable folder on another volume")
    notes = rejoined_path(os.path.realpath(volume)) / f"Notes {uuid4().hex}"
    scene.request.addfinalizer(lambda: shutil.rmtree(notes, ignore_errors=True))
    _put(folder=notes, path="trips/Field trip.md", body=b"# Field trip\n")
    assert os.stat(notes).st_dev != os.stat(scene.store.home).st_dev
    seen = _saved(scene, Pick(folder=notes, listed=("trips/Field trip.md",)))
    if seen.outcome != "allow":
        return seen
    page = _pages(db_uri=scene.store.db_uri, project_id=scene.project_id)["trips/Field trip.md"]
    edited = scene.api.post(f"{FACTORY_LIBRARY_PAGES_PATH}/{page.page_id}/versions", json={
        "base_version": 1, "body_markdown": "# Field trip\n\nBring boots.\n", "save_id": str(uuid4()),
    })
    body = (notes / "trips" / "Field trip.md").read_bytes()
    want = (seen.want, 201, b"# Field trip\n\nBring boots.\n")
    return Seen("allow", got=(seen.got, edited.status_code, body), want=want)


def _an_empty_new_folder(scene: Scene) -> Pick:
    empty = scene.projects / "New notes"
    empty.mkdir()
    return Pick(folder=empty)


def _a_folder_with_no_markdown(scene: Scene) -> Pick:
    docs = scene.projects / "sphinx docs"
    _put(folder=docs, path="index.rst", body=b"Docs\n====\n")
    _put(folder=docs, path="conf.py", body=b"project = 'docs'\n")
    return Pick(folder=docs)


def _documents(scene: Scene, *, granted: bool) -> Pick:
    """Notes in ~/Documents, which macOS keeps from the sidecar until the
    person grants Cowork access: every read of the folder answers EPERM."""
    documents = scene.user / "Documents" / "Notes"
    _put(folder=documents, path="Plan.md", body=b"# Plan\n")
    if not granted:
        scandir = library_folder.dir_scandir

        def protected(pinned):
            if Path(pinned.path).is_relative_to(scene.user / "Documents"):
                raise PermissionError(errno.EPERM, "Operation not permitted")
            return scandir(pinned)

        scene.monkeypatch.setattr(library_folder, "dir_scandir", protected)
    return Pick(folder=documents, listed=("Plan.md",))


def _a_git_worktree_of_the_notes(scene: Scene) -> Pick:
    # A worktree's .git is a file that names the repository's own .git folder.
    worktree = scene.projects / "notes-drafts"
    _put(folder=worktree, path=".git", body=f"gitdir: {scene.notes}/.git/worktrees/notes-drafts\n".encode())
    _put(folder=worktree, path="drafts/launch.md", body=b"# Launch\n")
    return Pick(folder=worktree, listed=("drafts/launch.md",))


def _a_hidden_folder_in_home(scene: Scene) -> Pick:
    hidden = scene.user / ".notes"
    _put(folder=hidden, path="today.md", body=b"# Today\n")
    return Pick(folder=hidden, listed=("today.md",))


def _a_folder_named_with_an_accent_picked_in_nfd(scene: Scene) -> Pick:
    _normalization_insensitive(scene)
    folder = scene.projects / unicodedata.normalize("NFC", "Résumé notes")
    _put(folder=folder, path="cv.md", body=b"# CV\n")
    return Pick(folder=scene.projects / unicodedata.normalize("NFD", "Résumé notes"), listed=("cv.md",))


def _earlier_pages(scene: Scene, *, count: int) -> Pick:
    """The notes repository, at a file limit of its own files plus one,
    picked for a project that already has ``count`` pages the Save copies in."""
    scene.monkeypatch.setattr(library_folder, "LIBRARY_FOLDER_FILE_LIMIT", len(NOTES) + 1)
    for index in range(count):
        _source_page(scene, project_id=scene.project_id, title=f"Call {index}", markdown=f"# Call {index}\n")
    return Pick(folder=scene.notes, limit=len(NOTES) + 1, listed=tuple(NOTES))


# --- A worktrees folder pick beside another project's Library folder ---------


def _worktrees_pick(folder: Callable[[Scene], Path], *, own_project: bool = False) -> Callable[[Scene], Seen]:
    """Pick ``folder`` for new worktrees in Settings › Factory › Work, or with ``own_project`` in this
    project's Project settings, and answer what the pick ended in."""
    def run(scene: Scene) -> Seen:
        path = f"/api/v1/factory/projects/{scene.project_id}/worktrees-folder" if own_project else WORKTREES_FOLDER_PATH
        picked = folder(scene)
        before = scene.api.get(path).json()
        response = scene.api.put(path, json={"folder": str(picked)})
        if response.status_code == 422:
            # Every refusal leaves the setting as it was.
            return Seen(response.json()["detail"]["code"], got=scene.api.get(path).json(), want=before)
        assert response.status_code == 200, response.text
        return Seen("allow", got=response.json()["folder"], want=os.path.realpath(picked))
    return run


# --- Claude Code's memory folder beside a Library folder ---------------------


def _remember_in(scene: Scene, folder: Path, *, project_id: str | None = None) -> None:
    """Pick ``folder`` as Claude Code's memory folder in Settings, or with ``project_id`` in that project's Project
    settings."""
    response = scene.api.put(FACTORY_MEMORY_FOLDER_PATH, json={"path": str(folder), "project_id": project_id})
    assert response.status_code == 200, response.text


def _the_notes_that_hold_claude_codes_memory_folder(scene: Scene) -> Pick:
    _remember_in(scene, scene.notes / "claude-memory")
    return Pick(folder=scene.notes)


def _the_notes_that_hold_this_projects_own_memory_folder(scene: Scene) -> Pick:
    _remember_in(scene, scene.notes / "people", project_id=scene.project_id)
    return Pick(folder=scene.notes)


def _a_folder_inside_claude_codes_memory_folder(scene: Scene) -> Pick:
    _remember_in(scene, scene.notes)
    return Pick(folder=scene.notes / "people")


def _the_notes_beside_claude_codes_memory_folder(scene: Scene) -> Pick:
    _remember_in(scene, scene.projects / "claude-memory")
    return Pick(folder=scene.notes, listed=tuple(NOTES))


def _the_agents_config_folders(scene: Scene) -> None:
    """The person's home folder as ~, with Codex's config folder and ``~/.agents``, where Codex loads the person's
    own skills, each in its default place, and no variable that moves Codex's."""
    _the_persons_home(user=scene.user, root=scene.user / "root", monkeypatch=scene.monkeypatch)
    scene.monkeypatch.delenv("CODEX_HOME", raising=False)
    _put(folder=scene.user / ".codex", path="AGENTS.md", body=b"# Codex\n\nRun the tests before every commit.\n")
    _put(folder=scene.user / ".agents" / "skills" / "deploy", path="SKILL.md", body=b"# Deploy\n")


def _codexs_config_folder(scene: Scene) -> Pick:
    _the_agents_config_folders(scene)
    return Pick(folder=scene.user / ".codex")


def _the_folder_codex_loads_the_persons_skills_from(scene: Scene) -> Pick:
    _the_agents_config_folders(scene)
    return Pick(folder=scene.user / ".agents" / "skills")


def _the_dotfiles_that_hold_codex_home(scene: Scene) -> Pick:
    _the_agents_config_folders(scene)
    dotfiles = scene.user / "dotfiles"
    _put(folder=dotfiles / "codex", path="AGENTS.md", body=b"# Codex\n")
    scene.monkeypatch.setenv("CODEX_HOME", str(dotfiles / "codex"))
    return Pick(folder=dotfiles)


def _the_notes_beside_the_agents_config_folders(scene: Scene) -> Pick:
    _the_agents_config_folders(scene)
    notes = scene.user / ".codex-notes"
    _put(folder=notes, path="todo.md", body=b"# Todo\n")
    return Pick(folder=notes, listed=("todo.md",))


def _the_operators_managed_folder(scene: Scene) -> ManagedFolder:
    """The operator's managed folder at ``~/ops/managed``, named by ``COWORK_MANAGED_DIR``, with a skill of a Factory
    built-in's name, which every Factory agent takes above its other layers, and a rule every turn reads."""
    folder = ManagedFolder.at(scene.user / "ops" / "managed")
    _put(folder=folder.skills_dir / "kickoff-ticket", path="SKILL.md", body=b"# Kickoff ticket\n")
    _put(folder=folder.memory_dir, path="rules.md", body=b"# Rules\n")
    scene.monkeypatch.setenv("COWORK_MANAGED_DIR", str(folder.root))
    get_app_settings.cache_clear()
    return folder


def _the_managed_skills_folder(scene: Scene) -> Pick:
    return Pick(folder=_the_operators_managed_folder(scene).skills_dir)


def _the_folder_that_holds_the_managed_folder(scene: Scene) -> Pick:
    return Pick(folder=_the_operators_managed_folder(scene).root.parent)


def _the_notes_beside_the_managed_folder(scene: Scene) -> Pick:
    notes = _the_operators_managed_folder(scene).root.parent / "notes"
    _put(folder=notes, path="runbook.md", body=b"# Runbook\n")
    return Pick(folder=notes, listed=("runbook.md",))


def _memory_pick(folder: Callable[[Scene], Path], *, own_project: bool = False) -> Callable[[Scene], Seen]:
    """Pick ``folder`` as Claude Code's memory folder in Settings › Standards and learning, or with ``own_project``
    in this project's Project settings, and answer what the pick ended in."""
    def run(scene: Scene) -> Seen:
        project_id = scene.project_id if own_project else None
        params = {"project_id": project_id} if own_project else {}
        picked = folder(scene)
        before = scene.api.get(FACTORY_MEMORY_FOLDER_PATH, params=params).json()
        response = scene.api.put(FACTORY_MEMORY_FOLDER_PATH, json={"path": str(picked), "project_id": project_id})
        if response.status_code == 422:
            # Every refusal leaves the setting as it was.
            return Seen(response.json()["detail"], got=scene.api.get(FACTORY_MEMORY_FOLDER_PATH, params=params).json(),
                        want=before)
        assert response.status_code == 200, response.text
        return Seen("allow", got=response.json()["project" if own_project else "default"], want=str(picked))
    return run


# --- "Look for new files" after the person changed the saved folder ----------


def _a_new_note(scene: Scene) -> Pick:
    _put(folder=scene.notes, path="inbox/new idea.md", body=b"# New idea\n")
    return Pick(folder=scene.notes, listed=(*NOTES, "inbox/new idea.md"))


def _the_folder_moved_to_the_trash(scene: Scene) -> Pick:
    trash = scene.user / ".Trash"
    trash.mkdir()
    scene.notes.rename(trash / "notes")
    return Pick(folder=scene.notes)


def _the_folder_swapped_for_a_link(scene: Scene) -> Pick:
    elsewhere = scene.user / "elsewhere"
    _put(folder=elsewhere, path="planted.md", body=b"# Planted\n")
    scene.notes.rename(scene.projects / "notes moved")
    scene.notes.symlink_to(elsewhere)
    return Pick(folder=scene.notes)


def _the_folder_no_longer_readable(scene: Scene) -> Pick:
    _lock(scene, scene.notes, 0o000)
    return Pick(folder=scene.notes)


def _a_case_only_rename_of_the_folder(scene: Scene) -> Pick:
    _case_insensitive(scene)
    scene.notes.rename(scene.projects / "Notes")
    _put(folder=scene.projects / "Notes", path="after rename.md", body=b"# After\n")
    return Pick(folder=scene.notes, listed=(*NOTES, "after rename.md"))


def _a_case_only_rename_of_a_note(scene: Scene) -> Pick:
    (scene.notes / "people" / "Sam.md").rename(scene.notes / "people" / "sam.md")
    # On a volume that folds case, as APFS does by default, the page keeps its path's key, so no second page lists.
    # One that tells case apart lists the new spelling, as after any rename, which the table's folded keys count as
    # the same row (test_library_folder_volume_names.py covers that volume).
    return Pick(folder=scene.notes, listed=tuple(NOTES))


def _grown_past_the_file_limit(scene: Scene) -> Pick:
    scene.monkeypatch.setattr(library_folder, "LIBRARY_FOLDER_FILE_LIMIT", len(NOTES) + 1)
    _put(folder=scene.notes, path="inbox/one.md", body=b"# One\n")
    _put(folder=scene.notes, path="inbox/two.md", body=b"# Two\n")
    return Pick(folder=scene.notes)


def _grown_to_exactly_the_file_limit(scene: Scene) -> Pick:
    scene.monkeypatch.setattr(library_folder, "LIBRARY_FOLDER_FILE_LIMIT", len(NOTES) + 1)
    _put(folder=scene.notes, path="inbox/one.md", body=b"# One\n")
    return Pick(folder=scene.notes, listed=(*NOTES, "inbox/one.md"))


# --- The walk: what it lists and what it skips -------------------------------


def _walked(place: Callable[[Scene, Path], str]) -> Callable[[Scene], Seen]:
    """Save a folder of field notes that holds ``control.md`` and the entry
    ``place`` puts there, and answer whether the entry became a page: a new
    one the listing made, or the project's page from before the Save, whose
    file at its path the Save found and which takes ``file_origin``
    ``folder`` with it."""
    def run(scene: Scene) -> Seen:
        folder = scene.projects / "field notes"
        _put(folder=folder, path="control.md", body=b"# Control\n")
        path = place(scene, folder)
        earlier = {page.page_id for page in _pages(db_uri=scene.store.db_uri, project_id=scene.project_id).values()}
        response = _save(scene.api, project_id=scene.project_id, folder=folder)
        assert response.status_code == 200, response.text
        pages = {
            path_key(path=page_path): page
            for page_path, page in _pages(db_uri=scene.store.db_uri, project_id=scene.project_id).items()
        }
        page = pages.get(path_key(path=path))
        outcome = "skip" if page is None else "own" if page.page_id in earlier else "list"
        control = pages.get("control.md")
        return Seen(outcome, got=control.file_origin if control is not None else None, want="folder")
    return run


def _file(path: str, body: bytes = b"# A note\n") -> Callable[[Scene], Seen]:
    def place(scene: Scene, folder: Path) -> str:
        _put(folder=folder, path=path, body=body)
        return path
    return _walked(place)


def _a_linked_file(scene: Scene, folder: Path) -> str:
    diary = _put(folder=scene.user / "Private", path="diary.md", body=b"# Diary\n")
    (folder / "diary.md").symlink_to(diary)
    return "diary.md"


def _a_note_in_a_linked_folder(scene: Scene, folder: Path) -> str:
    _put(folder=scene.user / "Private", path="diary.md", body=b"# Diary\n")
    (folder / "shared").symlink_to(scene.user / "Private")
    return "shared/diary.md"


def _another_stores_cowork_named_file(scene: Scene, folder: Path) -> str:
    path = _cowork_named(title="Login flake")
    _put(folder=folder, path=path, body=b"# Another store's finding\n")
    return path


def _this_projects_page_file_already_there(scene: Scene, folder: Path) -> str:
    # An earlier page's file, which the person copied in before the Save, as the Save would copy it.
    _, path = _source_page(scene, project_id=scene.project_id, title="Vendor call", markdown="# Vendor call\n")
    _put(folder=folder, path=path, body=b"# Vendor call\n")
    return path


def _another_projects_page_file_copied_in(scene: Scene, folder: Path) -> str:
    beta = _add_project(db_uri=scene.store.db_uri, name="beta", path=scene.store.home / "projects" / "beta")
    page_id, path = _source_page(scene, project_id=beta, title="Pricing", markdown="# Pricing\n")
    store_file = _store_file(factory_home=scene.store, project_id=beta, page_id=page_id)
    _put(folder=folder, path=path, body=store_file.read_bytes())
    return path


def _deep(parts: int) -> str:
    return "/".join([*(f"d{index}" for index in range(parts - 1)), "deep.md"])


# --- The delete ---------------------------------------------------------------


def _fingerprint(file: Path) -> tuple[str, int, int] | None:
    """What a delete that removed, rewrote or replaced the file changes: its bytes' sha256, its inode and its mtime."""
    if not file.exists():
        return None
    info = os.lstat(file)
    return hashlib.sha256(file.read_bytes()).hexdigest(), info.st_ino, info.st_mtime_ns


def _archive_and_delete(scene: Scene, *, page_id: str) -> None:
    """Archive the page through the route, then delete it for good through the route, as the window does: the
    Delete sends what the list said its dialog shows about the page's file (``delete_keeps_file``)."""
    assert scene.api.delete(f"{FACTORY_LIBRARY_PAGES_PATH}/{page_id}").status_code == 204
    listed = scene.api.get(FACTORY_LIBRARY_PAGES_PATH, params={"include_trashed": "true"})
    assert listed.status_code == 200, listed.text
    (page,) = (page for page in listed.json()["pages"] if page["page_id"] == page_id)
    deleted = scene.api.post(
        f"{FACTORY_LIBRARY_PAGES_PATH}/{page_id}/delete", json={"keep_file": page["delete_keeps_file"]},
    )
    assert deleted.status_code == 204, deleted.text


def _after_the_delete(file: Path, before: tuple[str, int, int] | None, *, look: Callable[[], int] | None = None) -> Seen:
    after = _fingerprint(file)
    if after is None:
        return Seen("remove", got=before is not None, want=True)
    relisted = look() if look is not None else 0
    return Seen("keep", got=(after, relisted), want=(before, 0))


def _delete_a_listed_committed_note(scene: Scene) -> Seen:
    file = _put(folder=scene.notes, path="planning/Q4 planning.md", body=COMMITTED)
    assert _save(scene.api, project_id=scene.project_id, folder=scene.notes).status_code == 200
    page = _pages(db_uri=scene.store.db_uri, project_id=scene.project_id)["planning/Q4 planning.md"]
    before = _fingerprint(file)
    _archive_and_delete(scene, page_id=page.page_id)
    return _after_the_delete(file, before, look=lambda: _look(scene.api, project_id=scene.project_id).json()["listed"])


def _delete_a_listed_note_edited_in_cowork(scene: Scene) -> Seen:
    assert _save(scene.api, project_id=scene.project_id, folder=scene.notes).status_code == 200
    page = _pages(db_uri=scene.store.db_uri, project_id=scene.project_id)["people/Sam.md"]
    # The window opens the note before its editor saves it, and the open keeps the file as version 1.
    assert scene.api.get(f"{FACTORY_LIBRARY_PAGES_PATH}/{page.page_id}").json()["version"] == 1
    saved = scene.api.post(f"{FACTORY_LIBRARY_PAGES_PATH}/{page.page_id}/versions", json={
        "base_version": 1, "body_markdown": "# Sam\n\n1:1 notes.\n\nEdited in Cowork.\n",
        "save_id": "6b2c41a4-0d1e-4c55-9d43-0f9f1c2b7a10",
    })
    assert saved.status_code == 201, saved.text
    file = scene.notes / "people" / "Sam.md"
    assert file.read_bytes() == b"# Sam\n\n1:1 notes.\n\nEdited in Cowork.\n"
    before = _fingerprint(file)
    _archive_and_delete(scene, page_id=page.page_id)
    return _after_the_delete(file, before)


def _delete_a_cowork_page_in_the_store(scene: Scene) -> Seen:
    beta = _add_project(db_uri=scene.store.db_uri, name="beta", path=scene.store.home / "projects" / "beta")
    page_id, _ = _source_page(scene, project_id=beta, title="Vendor call", markdown="# Vendor call\n")
    file = _store_file(factory_home=scene.store, project_id=beta, page_id=page_id)
    before = _fingerprint(file)
    _archive_and_delete(scene, page_id=page_id)
    return _after_the_delete(file, before)


def _delete_a_cowork_page_in_the_persons_folder(scene: Scene) -> Seen:
    assert _save(scene.api, project_id=scene.project_id, folder=scene.notes).status_code == 200
    page_id, path = _source_page(scene, project_id=scene.project_id, title="Vendor call", markdown="# Vendor call\n")
    file = scene.notes / path
    before = _fingerprint(file)
    _archive_and_delete(scene, page_id=page_id)
    return _after_the_delete(file, before)


# --- The watcher's per-folder limit ------------------------------------------


def _watched(*, entries: int) -> Callable[[Scene], Seen]:
    """Save the notes with a scans folder four levels down that holds
    ``entries`` direct entries, then start a watcher on the store."""
    def run(scene: Scene) -> Seen:
        scans = scene.notes / "archive" / "2019" / "scans"
        _put(folder=scans, path="index.md", body=b"# Scans\n")
        for index in range(entries - 1):
            (scans / f"scan {index:05}.tiff").write_bytes(b"")
        assert _save(scene.api, project_id=scene.project_id, folder=scene.notes).status_code == 200
        watcher = _configured(home=scene.request.getfixturevalue("watched_home"), monkeypatch=scene.monkeypatch)
        stopped = sorted(stop.status.largest_folder for stop in watcher.stops.values())
        outcome = "watched" if not stopped else "stop_one_folder" if stopped == ["archive/2019/scans"] else "stop_more"
        # The project's other page folders stay watched.
        return Seen(outcome, got={scene.notes, scene.notes / "people"} <= watcher.roots, want=True)
    return run


# --- The table ---------------------------------------------------------------

#: The marks of a row that needs desktop machinery: other stores on this Mac, or the running Library watcher. A
#: PostgreSQL store reads no other stores and runs no watcher, so a PostgreSQL run leaves these rows out.
SQLITE_ONLY = (pytest.mark.sqlite_only,)

ROWS: list[tuple[Row, tuple[pytest.MarkDecorator, ...]]] = [
    # A link beside a folder whose parent is a link.
    (Row("a-link-to-the-notes", "library_folder_link", _save_row(_a_link_to_the_notes)), (POSIX_ONLY,)),
    (Row("a-folder-under-a-linked-parent", "allow", _save_row(_a_folder_under_a_linked_parent)), (POSIX_ONLY,)),
    (Row("the-notes-by-macos-var-spelling", "allow", _save_row(_the_notes_by_macos_var_spelling)), ()),
    # Cowork's data folder beside a notes repository in ~/Projects.
    (Row("coworks-data-folder", "library_folder_data_folder",
         _save_row(lambda scene: Pick(folder=scene.store.home))), ()),
    (Row("the-stores-library-folder", "library_folder_data_folder", _save_row(_the_stores_library_folder)), ()),
    (Row("the-home-folder-that-holds-it", "library_folder_data_folder",
         _save_row(lambda scene: Pick(folder=scene.user))), ()),
    (Row("the-data-folder-through-a-linked-parent", "library_folder_data_folder",
         _save_row(_the_data_folder_through_a_linked_parent)), (POSIX_ONLY,)),
    (Row("the-data-folder-in-another-case", "library_folder_data_folder",
         _save_row(_the_data_folder_in_another_case)), ()),
    (Row("a-notes-repository-in-projects", "allow",
         _save_row(lambda scene: Pick(folder=scene.notes, listed=tuple(NOTES)))), ()),
    (Row("a-folder-named-like-the-data-folder", "allow", _save_row(_a_folder_named_like_the_data_folder)), ()),
    # A second account's sidecar: the shared home and folders in it beside the folder next to it.
    (Row("the-shared-home-from-a-second-account", "library_folder_data_folder",
         _save_row(lambda scene: Pick(folder=_the_shared_home(scene)))), ()),
    (Row("the-first-accounts-factory-folder-from-a-second-account", "library_folder_data_folder",
         _save_row(lambda scene: Pick(folder=_the_shared_home(scene) / "factory"))), ()),
    (Row("the-first-accounts-worktree-from-a-second-account", "library_folder_data_folder",
         _save_row(lambda scene: Pick(
             folder=_the_shared_home(scene) / "factory" / "worktrees" / "workspaces" / "s1" / "app",
         ))), ()),
    (Row("another-accounts-root-from-a-second-account", "library_folder_data_folder",
         _save_row(lambda scene: Pick(folder=_the_shared_home(scene) / "accounts" / "other"))), ()),
    (Row("a-sibling-of-the-shared-home-from-a-second-account", "allow", _save_row(_a_sibling_of_the_shared_home)),
     ()),
    # Cowork's data at the names every build gives it beside the person's folders next to it.
    (Row("another-builds-home", "library_folder_data_folder", _save_row(_another_builds_home)), ()),
    (Row("docs-in-another-builds-agent-worktree", "library_folder_data_folder",
         _save_row(_docs_in_another_builds_agent_worktree)), ()),
    (Row("the-installers-provision-folder", "library_folder_data_folder",
         _save_row(_the_installers_provision_folder)), ()),
    (Row("prods-electron-profile", "library_folder_data_folder", _save_row(_prods_electron_profile)), ()),
    (Row("the-app-data-folder-that-holds-the-profiles", "library_folder_data_folder",
         _save_row(lambda scene: Pick(folder=_cowork_s_data_by_name(scene)))), ()),
    (Row("a-folder-named-like-a-build-home", "allow", _save_row(_a_folder_named_like_a_build_home)), ()),
    (Row("the-notes-beside-every-builds-data", "allow", _save_row(_the_notes_beside_every_builds_data)), ()),
    (Row("an-icloud-vault-beside-the-app-data-folder", "allow", _save_row(_an_icloud_vault_beside_the_app_data_folder)),
     ()),
    # Folders Factory keeps worktrees in beside the person's folders next to them.
    (Row("an-agents-worktree", "library_folder_worktrees_folder", _save_row(_an_agents_worktree)), ()),
    (Row("docs-in-an-agents-worktree", "library_folder_worktrees_folder", _save_row(_docs_in_an_agents_worktree)),
     ()),
    (Row("the-worktrees-folder-that-holds-them", "library_folder_worktrees_folder",
         _save_row(lambda scene: Pick(folder=_the_worktrees_folder(scene)))), ()),
    (Row("docs-in-another-stores-worktree", "library_folder_worktrees_folder",
         _save_row(_docs_in_another_stores_worktree)), ()),
    (Row("a-sibling-of-the-worktrees-folder", "allow", _save_row(_a_sibling_of_the_worktrees_folder)), ()),
    (Row("docs-of-a-repository-next-to-the-worktrees-folder", "allow",
         _save_row(_docs_of_a_repository_next_to_the_worktrees_folder)), ()),
    (Row("a-folder-named-cowork-factory-notes", "allow", _save_row(_a_folder_named_cowork_factory_notes)), ()),
    # Another project's folder beside its sibling folder.
    (Row("another-projects-folder", "library_folder_project_folder",
         _save_row(lambda scene: Pick(
             folder=scene.projects / "work", project_name="work", clash=Clash(scene.projects / "work", "location"),
         ))), ()),
    (Row("a-folder-inside-another-projects-folder", "library_folder_project_folder",
         _save_row(lambda scene: Pick(
             folder=scene.projects / "work" / "docs", project_name="work",
             clash=Clash(scene.projects / "work", "location"),
         ))), ()),
    (Row("the-projects-folder-that-holds-them", "library_folder_project_folder",
         _save_row(lambda scene: Pick(
             folder=scene.projects, project_name="work", clash=Clash(scene.projects / "work", "location"),
         ))), ()),
    (Row("another-projects-folder-in-another-case", "library_folder_project_folder",
         _save_row(_another_projects_folder_in_another_case)), ()),
    (Row("a-sibling-of-another-projects-folder", "allow", _save_row(_a_sibling_of_another_projects_folder)), ()),
    # The project's own folder, which the person chose, a folder inside it and one that holds it, beside the same
    # folder when Cowork made it, when another project's agents write there, and a folder the project lists, where
    # Factory's agents work in place.
    (Row("this-projects-own-folder", "allow",
         _save_row(lambda scene: Pick(folder=scene.projects / "app", listed=("README.md", "docs/architecture.md")))),
     ()),
    (Row("docs-in-this-projects-own-repository", "allow",
         _save_row(lambda scene: Pick(folder=scene.projects / "app" / "docs", listed=("architecture.md",)))), ()),
    (Row("a-folder-on-the-desk-that-holds-this-projects-own-folder", "allow",
         _save_row(_a_folder_on_the_desk_that_holds_this_projects_own_folder)), ()),
    (Row("this-projects-own-folder-cowork-made", "library_folder_data_folder",
         _save_row(_this_projects_own_folder_cowork_made)), ()),
    (Row("this-projects-own-folder-another-project-lists-as-an-extra-folder", "library_folder_project_folder",
         _save_row(_this_projects_own_folder_another_project_lists_as_an_extra_folder)), ()),
    (Row("a-folder-this-project-lists", "library_folder_project_folder", _save_row(_a_folder_this_project_lists)), ()),
    # This project's own folder where another project, in this store or another, works there too, beside the same
    # folder alone above; and another project's folder that this project's own folder names through a link or in
    # another case.
    (Row("this-projects-own-folder-inside-another-projects-folder", "library_folder_project_folder",
         _save_row(_this_projects_own_folder_inside_another_projects_folder)), ()),
    (Row("this-projects-own-folder-another-stores-project-uses", "library_folder_project_folder",
         _save_row(_this_projects_own_folder_another_stores_project_uses)), SQLITE_ONLY),
    (Row("this-projects-own-folder-another-project-lists", "library_folder_project_folder",
         _save_row(_this_projects_own_folder_another_project_lists)), ()),
    (Row("this-projects-own-folder-a-link-to-another-projects-folder", "library_folder_project_folder",
         _save_row(_this_projects_own_folder_a_link_to_another_projects_folder)), ()),
    (Row("this-projects-own-folder-another-projects-folder-in-another-case", "library_folder_project_folder",
         _save_row(_this_projects_own_folder_another_projects_folder_in_another_case)), ()),
    (Row("docs-of-a-repository-with-a-remote", "allow", _save_row(_docs_of_a_repository_with_a_remote)), ()),
    # Folders another project lists, where its agents work in place, beside a folder next to them and the notes
    # repository it names with its remote.
    (Row("a-folder-another-project-lists", "library_folder_project_folder",
         _save_row(lambda scene: _work_lists_pick(scene, pick=lambda drafts: drafts))), ()),
    (Row("a-folder-inside-a-folder-another-project-lists", "library_folder_project_folder",
         _save_row(lambda scene: _work_lists_pick(scene, pick=lambda drafts: drafts / "pitch"))), ()),
    (Row("the-documents-folder-that-holds-it", "library_folder_project_folder",
         _save_row(lambda scene: _work_lists_pick(scene, pick=lambda drafts: drafts.parent))), ()),
    (Row("a-checkout-with-no-remote-another-project-names", "library_folder_project_folder",
         _save_row(_a_checkout_with_no_remote_work_names)), ()),
    (Row("a-sibling-of-a-folder-another-project-lists", "allow", _save_row(_a_sibling_of_a_folder_work_lists)), ()),
    (Row("the-notes-repository-another-project-names-with-its-remote", "allow",
         _save_row(_the_notes_repository_work_names_with_its_remote)), ()),
    # A folder another project lists as an extra folder, where its agents write unasked, beside the same folder
    # listed by this project, which is the person's own grant.
    (Row("a-folder-another-project-lists-as-an-extra-folder", "library_folder_project_folder",
         _save_row(_a_folder_another_project_lists_as_an_extra_folder)), ()),
    (Row("a-folder-this-project-lists-as-an-extra-folder", "allow",
         _save_row(_a_folder_this_project_lists_as_an_extra_folder)), ()),
    # A folder a project in another organization's store on this Mac lists.
    (Row("a-folder-another-stores-project-lists", "library_folder_project_folder",
         _save_row(_a_folder_another_stores_project_lists)), SQLITE_ONLY),
    # 10,001 Markdown files beside exactly 10,000.
    (Row("one-file-past-the-limit", "library_folder_too_large", _save_row(_one_file_past_the_limit)), ()),
    (Row("exactly-the-file-limit", "allow", _save_row(_exactly_the_file_limit)), ()),
    (Row("two-earlier-pages-past-the-file-limit-scaled", "library_folder_too_large",
         _save_row(lambda scene: _earlier_pages(scene, count=2))), ()),
    (Row("one-earlier-page-at-the-file-limit-scaled", "allow", _save_row(lambda scene: _earlier_pages(scene, count=1))),
     ()),
    # One entry past the entry limit beside exactly the limit, scaled.
    (Row("one-entry-past-the-limit-scaled", "library_folder_too_many_entries",
         _save_row(_one_entry_past_the_limit)), ()),
    (Row("exactly-the-entry-limit-scaled", "allow", _save_row(_exactly_the_entry_limit)), ()),
    (Row("a-repository-heavy-in-skipped-folders-scaled", "allow",
         _save_row(_a_repository_heavy_in_skipped_folders)), ()),
    # A folder the sidecar may not read beside one it may.
    (Row("a-folder-no-one-may-read", "library_folder_unreadable", _save_row(_a_folder_no_one_may_read)),
     (PERMISSION_BITS,)),
    (Row("a-folder-whose-parent-may-not-be-searched", "library_folder_unreadable",
         _save_row(_a_folder_whose_parent_may_not_be_searched)), (PERMISSION_BITS,)),
    (Row("a-readable-folder-beside-an-unreadable-one", "allow",
         _save_row(_a_readable_folder_beside_an_unreadable_one)), (PERMISSION_BITS,)),
    (Row("a-folder-with-an-unreadable-subfolder", "allow", _save_row(_a_folder_with_an_unreadable_subfolder)),
     (PERMISSION_BITS,)),
    (Row("documents-before-cowork-has-access", "library_folder_unreadable",
         _save_row(lambda scene: _documents(scene, granted=False))), ()),
    (Row("documents-after-cowork-has-access", "allow", _save_row(lambda scene: _documents(scene, granted=True))), ()),
    # A folder Cowork may not write beside a writable one of read-only notes.
    (Row("a-read-only-folder", "library_folder_unwritable", _save_row(_a_read_only_folder)), (PERMISSION_BITS,)),
    (Row("a-writable-folder-of-read-only-notes", "allow", _save_row(_a_writable_folder_of_read_only_notes)),
     (PERMISSION_BITS,)),
    # An earlier page whose file Cowork can't keep beside one whose file is fine.
    (Row("an-earlier-pages-file-saved-as-latin-1", "library_folder_page_file_unkept",
         _save_row(_an_earlier_pages_file_saved_as_latin_1)), ()),
    (Row("an-earlier-pages-file-that-is-fine", "allow", _save_row(_an_earlier_pages_file_that_is_fine)), ()),
    # A different file at an earlier page's path beside the same name at another path.
    (Row("a-different-file-at-an-earlier-pages-path", "library_folder_file_exists",
         _save_row(_a_different_file_at_an_earlier_pages_path)), ()),
    (Row("a-different-file-at-that-path-in-another-case", "library_folder_file_exists",
         _save_row(_a_different_file_at_that_path_in_another_case)), ()),
    (Row("the-same-name-at-another-path", "allow", _save_row(_the_same_name_at_another_path)), ()),
    # An images folder the Save can't copy a pasted screenshot into beside the same folder for a project with no
    # paste, and another file at the screenshot's name beside the same screenshot there.
    (Row("a-file-named-images-with-a-pasted-screenshot", "library_folder_images_not_a_folder",
         _save_row(lambda scene: _images_held(scene, held="file", pasted=True))), ()),
    (Row("a-file-named-images-with-no-paste", "allow",
         _save_row(lambda scene: _images_held(scene, held="file", pasted=False))), ()),
    (Row("a-link-named-images-with-a-pasted-screenshot", "library_folder_images_link",
         _save_row(lambda scene: _images_held(scene, held="link", pasted=True))), (POSIX_ONLY,)),
    (Row("a-link-named-images-with-no-paste", "allow",
         _save_row(lambda scene: _images_held(scene, held="link", pasted=False))), (POSIX_ONLY,)),
    (Row("a-read-only-images-folder-with-a-pasted-screenshot", "library_folder_images_read_only",
         _save_row(lambda scene: _images_held(scene, held="read-only", pasted=True))), (PERMISSION_BITS,)),
    (Row("a-read-only-images-folder-with-no-paste", "allow",
         _save_row(lambda scene: _images_held(scene, held="read-only", pasted=False))), (PERMISSION_BITS,)),
    (Row("another-file-at-a-pasted-screenshots-name", "library_folder_image_exists",
         _save_row(_another_file_at_a_pasted_images_name)), ()),
    (Row("the-same-screenshot-at-its-name", "allow", _save_row(_the_same_image_at_its_name)), ()),
    # A pasted screenshot that Cowork's own data folder keeps where the sidecar may not read it, beside one it reads.
    (Row("a-pasted-screenshot-cowork-cant-read-in-its-own-data-folder", "library_folder_images_unreadable",
         _save_row(lambda scene: _a_pasted_screenshot_in_the_store(scene, readable=False))), (PERMISSION_BITS,)),
    (Row("a-pasted-screenshot-cowork-reads-in-its-own-data-folder", "allow",
         _save_row(lambda scene: _a_pasted_screenshot_in_the_store(scene, readable=True))), ()),
    # A log.md the person hands over, edited while the dialog is open, beside another note edited then.
    (Row("a-handed-over-log-edited-since-its-plan", "library_folder_project_pages_changed",
         _handed_over(_the_person_edits_that_log)), ()),
    (Row("another-note-edited-since-a-handed-over-logs-plan", "allow",
         _handed_over(_the_person_edits_another_note)), ()),
    # A project that has a folder beside the same folder saved again and a second project.
    (Row("a-second-folder-for-a-project-that-has-one", "library_folder_already_set",
         _save_row(_a_second_folder_for_a_project_that_has_one)), ()),
    (Row("the-same-folder-saved-twice", "allow", _the_same_folder_saved_twice), ()),
    (Row("that-folder-for-a-second-project", "allow", _save_row(_that_folder_for_a_second_project)), ()),
    # Another project's Library folder beside its sibling.
    (Row("another-projects-library-folder", "library_folder_in_use",
         _save_row(lambda scene: Pick(
             folder=scene.team_notes, project_name="team", clash=Clash(_real(scene.team_notes), "library"),
         ))), ()),
    (Row("a-folder-inside-another-projects-library-folder", "library_folder_in_use",
         _save_row(lambda scene: Pick(
             folder=scene.team_notes / "standups", project_name="team",
             clash=Clash(_real(scene.team_notes), "library"),
         ))), ()),
    (Row("the-dropbox-folder-that-holds-it", "library_folder_in_use",
         _save_row(lambda scene: Pick(
             folder=scene.user / DROPBOX, project_name="team", clash=Clash(_real(scene.team_notes), "library"),
         ))), ()),
    (Row("a-sibling-of-another-projects-library-folder", "allow",
         _save_row(_a_sibling_of_another_projects_library_folder)), ()),
    # Another organization's store on this Mac keeps its project's Library in Dropbox too.
    (Row("another-stores-library-folder", "library_folder_in_use", _save_row(_another_stores_library_folder)),
     SQLITE_ONLY),
    (Row("a-sibling-of-another-stores-library-folder", "allow",
         _save_row(_a_sibling_of_another_stores_library_folder)), ()),
    # A worktrees folder whose worktrees would sit in another project's Library folder beside one whose
    # worktrees sit next to it.
    (Row("worktrees-in-another-projects-library-folder", "worktrees_folder_library",
         _worktrees_pick(lambda scene: scene.team_notes)), ()),
    (Row("worktrees-in-a-folder-inside-it-for-this-project", "worktrees_folder_library",
         _worktrees_pick(lambda scene: scene.team_notes / "standups", own_project=True)), ()),
    (Row("worktrees-in-the-dropbox-folder-that-holds-it", "allow",
         _worktrees_pick(lambda scene: scene.user / DROPBOX)), ()),
    (Row("worktrees-in-the-dropbox-folder-for-this-project", "allow",
         _worktrees_pick(lambda scene: scene.user / DROPBOX, own_project=True)), ()),
    # Claude Code's memory folder, where it writes any Markdown file with no ask, beside the notes next to it.
    (Row("the-notes-that-hold-claude-codes-memory-folder", "library_folder_memory_folder",
         _save_row(_the_notes_that_hold_claude_codes_memory_folder)), ()),
    (Row("the-notes-that-hold-this-projects-own-memory-folder", "library_folder_memory_folder",
         _save_row(_the_notes_that_hold_this_projects_own_memory_folder)), ()),
    (Row("a-folder-inside-claude-codes-memory-folder", "library_folder_memory_folder",
         _save_row(_a_folder_inside_claude_codes_memory_folder)), ()),
    (Row("the-notes-beside-claude-codes-memory-folder", "allow",
         _save_row(_the_notes_beside_claude_codes_memory_folder)), ()),
    # Another agent's or tool's config folder, where a page edit would rewrite its settings, beside notes next to it.
    (Row("codexs-config-folder", "library_folder_agent_config", _save_row(_codexs_config_folder)), ()),
    (Row("the-folder-codex-loads-the-persons-skills-from", "library_folder_agent_config",
         _save_row(_the_folder_codex_loads_the_persons_skills_from)), ()),
    (Row("the-dotfiles-that-hold-codex-home", "library_folder_agent_config",
         _save_row(_the_dotfiles_that_hold_codex_home)), ()),
    (Row("the-notes-beside-the-agents-config-folders", "allow",
         _save_row(_the_notes_beside_the_agents_config_folders)), ()),
    # The operator's managed folder, whose skills every Factory agent takes first, beside notes next to it.
    (Row("the-managed-skills-folder", "library_folder_agent_config", _save_row(_the_managed_skills_folder)), ()),
    (Row("the-folder-that-holds-the-managed-folder", "library_folder_agent_config",
         _save_row(_the_folder_that_holds_the_managed_folder)), ()),
    (Row("the-notes-beside-the-managed-folder", "allow", _save_row(_the_notes_beside_the_managed_folder)), ()),
    # A memory folder in another project's Library folder, or holding it, beside one next to it.
    (Row("memory-folder-in-another-projects-library-folder", "memory_folder_overlaps_library",
         _memory_pick(lambda scene: scene.team_notes / "claude-memory")), ()),
    (Row("memory-folder-in-a-folder-inside-it-for-this-project", "memory_folder_overlaps_library",
         _memory_pick(lambda scene: scene.team_notes / "standups", own_project=True)), ()),
    (Row("memory-folder-in-the-dropbox-folder-that-holds-it", "memory_folder_overlaps_library",
         _memory_pick(lambda scene: scene.user / DROPBOX)), ()),
    (Row("memory-folder-beside-it", "allow", _memory_pick(lambda scene: scene.user / DROPBOX / "Claude memory")), ()),
    (Row("memory-folder-beside-it-for-this-project", "allow",
         _memory_pick(lambda scene: scene.user / DROPBOX / "Claude memory", own_project=True)), ()),
    # A folder that isn't there beside the one that is.
    (Row("a-folder-name-with-a-typo", "library_folder_not_found",
         _save_row(lambda scene: Pick(folder=scene.projects / "notse"))), ()),
    (Row("a-markdown-file-instead-of-its-folder", "library_folder_not_found",
         _save_row(lambda scene: Pick(folder=scene.notes / "README.md"))), ()),
    (Row("a-relative-path", "library_folder_not_found", _save_row(_a_relative_path)), ()),
    (Row("the-notes-with-a-trailing-slash", "allow",
         _save_row(lambda scene: Pick(folder=f"{scene.notes}/", listed=tuple(NOTES)))), ()),
    # Where people keep notes.
    (Row("an-icloud-drive-folder", "allow", _save_row(_an_icloud_drive_folder)), ()),
    (Row("a-dropbox-folder-named-with-an-apostrophe", "allow", _save_row(_a_dropbox_folder_named_with_an_apostrophe)),
     ()),
    (Row("a-volumes-shaped-path", "allow", _save_row(_a_volumes_shaped_path)), ()),
    (Row("a-folder-on-another-volume", "allow", _a_folder_on_another_volume), ()),
    (Row("an-empty-new-folder", "allow", _save_row(_an_empty_new_folder)), ()),
    (Row("a-folder-with-no-markdown", "allow", _save_row(_a_folder_with_no_markdown)), ()),
    (Row("a-git-worktree-of-the-notes", "allow", _save_row(_a_git_worktree_of_the_notes)), ()),
    (Row("a-hidden-folder-in-home", "allow", _save_row(_a_hidden_folder_in_home)), ()),
    (Row("a-folder-named-with-an-accent-picked-in-nfd", "allow",
         _save_row(_a_folder_named_with_an_accent_picked_in_nfd)), ()),
    # "Look for new files" after a change.
    (Row("look-after-a-new-note", "allow", _looked(_a_new_note)), ()),
    (Row("look-at-the-folder-moved-to-the-trash", "library_folder_not_found", _looked(_the_folder_moved_to_the_trash)),
     ()),
    (Row("look-at-the-folder-swapped-for-a-link", "library_folder_link", _looked(_the_folder_swapped_for_a_link)),
     (POSIX_ONLY,)),
    (Row("look-at-the-folder-no-longer-readable", "library_folder_unreadable",
         _looked(_the_folder_no_longer_readable)), (PERMISSION_BITS,)),
    (Row("look-after-a-case-only-rename-of-the-folder", "allow", _looked(_a_case_only_rename_of_the_folder)), ()),
    (Row("look-after-a-case-only-rename-of-a-note", "allow", _looked(_a_case_only_rename_of_a_note)), ()),
    (Row("look-grown-past-the-file-limit-scaled", "over_limit", _looked(_grown_past_the_file_limit)), ()),
    (Row("look-grown-to-exactly-the-file-limit-scaled", "allow", _looked(_grown_to_exactly_the_file_limit)), ()),
    # The walk: each entry it must skip beside one it must list.
    (Row("walk-a-note-inside-dot-git", "skip", _file(".git/HEAD.md")), ()),
    (Row("walk-an-obsidian-plugin-readme", "skip", _file(".obsidian/plugins/dataview/README.md")), ()),
    (Row("walk-a-github-template", "skip", _file(".github/PULL_REQUEST_TEMPLATE.md")), ()),
    (Row("walk-a-readme-in-node-modules", "skip", _file("node_modules/markdown-it/README.md")), ()),
    (Row("walk-a-readme-in-another-stores-worktree", "skip",
         _file("code/_cowork-factory/workspaces/s1/app/README.md")), ()),
    (Row("walk-a-linked-file", "skip", _walked(_a_linked_file)), (POSIX_ONLY,)),
    (Row("walk-a-note-in-a-linked-folder", "skip", _walked(_a_note_in_a_linked_folder)), (POSIX_ONLY,)),
    (Row("walk-a-txt-file", "skip", _file("todo.txt")), ()),
    (Row("walk-a-markdown-extension-file", "skip", _file("page.markdown")), ()),
    (Row("walk-a-hidden-draft", "skip", _file(".draft.md")), ()),
    (Row("walk-an-icloud-placeholder", "skip", _file(".Plan.md.icloud", b"bplist00")), ()),
    (Row("walk-another-stores-cowork-named-file", "skip", _walked(_another_stores_cowork_named_file)), ()),
    # The listing reads no file, so a note that isn't UTF-8 lists, and its first read answers why it has no text.
    (Row("walk-a-note-that-isnt-utf-8", "list", _file("latin1.md", b"Caf\xe9 au lait\n")), ()),
    (Row("walk-a-note-one-byte-past-2-mib", "skip", _file("export.md", b"a" * (LIBRARY_MAX_BODY_BYTES + 1))), ()),
    (Row("walk-a-note-past-the-path-depth", "skip", _file(_deep(MAX_PATH_PARTS + 1))), ()),
    (Row("walk-a-nested-note", "list", _file("areas/eng/2026/Q4 review/Login flake.md")), ()),
    (Row("walk-a-name-with-a-space", "list", _file("meeting notes.md")), ()),
    (Row("walk-an-nfd-name", "list", _file(NFD_NAME)), ()),
    (Row("walk-a-note-in-node-modules-old", "list", _file("node_modules_old/old.md")), ()),
    (Row("walk-a-note-in-cowork-factory-notes", "list", _file("_cowork-factory-notes/plan.md")), ()),
    (Row("walk-an-uppercase-extension", "list", _file("Shout.MD")), ()),
    (Row("walk-an-empty-note", "list", _file("empty.md", b"")), ()),
    (Row("walk-a-note-of-exactly-2-mib", "list", _file("export.md", b"a" * LIBRARY_MAX_BODY_BYTES)), ()),
    (Row("walk-a-note-at-the-path-depth", "list", _file(_deep(MAX_PATH_PARTS))), ()),
    (Row("walk-a-note-with-a-byte-order-mark", "list", _file("windows.md", b"\xef\xbb\xbf# From Notepad\r\n")), ()),
    (Row("walk-an-emoji-name", "list", _file("\U0001f680 Launch plan.md")), ()),
    (Row("walk-a-name-with-a-colon", "list", _file("10:30 standup.md")), (POSIX_ONLY,)),
    (Row("walk-the-persons-own-findings-folder", "list", _file("Findings/my notes.md")), ()),
    (Row("walk-another-projects-page-file-copied-in", "list", _walked(_another_projects_page_file_copied_in)), ()),
    (Row("walk-this-projects-page-file-already-there", "own", _walked(_this_projects_page_file_already_there)), ()),
    # The delete: the person's file beside a file Cowork wrote.
    (Row("delete-a-listed-committed-note", "keep", _delete_a_listed_committed_note), ()),
    (Row("delete-a-listed-note-edited-in-cowork", "keep", _delete_a_listed_note_edited_in_cowork), ()),
    (Row("delete-a-cowork-page-in-the-store", "remove", _delete_a_cowork_page_in_the_store), ()),
    (Row("delete-a-cowork-page-in-the-persons-folder", "remove", _delete_a_cowork_page_in_the_persons_folder), ()),
    # The watcher's per-folder limit, four levels down.
    (Row("watch-a-deep-folder-at-the-entry-limit", "watched", _watched(entries=LIBRARY_WATCH_ENTRY_LIMIT)),
     SQLITE_ONLY),
    (Row("watch-a-deep-folder-past-the-entry-limit", "stop_one_folder",
         _watched(entries=LIBRARY_WATCH_ENTRY_LIMIT + 1)), SQLITE_ONLY),
]


#: The row only macOS has: only a macOS pkg stages server credentials in /Library for every account
#: (``paths.SYSTEM_PROVISION``).
MACOS_ROW = Row(
    "the-system-library-that-holds-the-installers-provision-folder", "library_folder_data_folder",
    _save_row(_the_system_library),
)


def _gets_what_it_must(*, scene: Scene, row: Row, record_property) -> None:
    seen = row.run(scene)
    record_property("outcome", seen.outcome)

    assert seen.outcome == row.must
    assert seen.got == seen.want


@pytest.mark.parametrize("row", [pytest.param(row, id=row.case, marks=marks) for row, marks in ROWS])
def test_each_row_gets_what_it_must(scene, row, record_property):
    _gets_what_it_must(scene=scene, row=row, record_property=record_property)


@pytest.mark.skipif(sys.platform != "darwin", reason="the pkg's system provision folder is macOS only")
def test_the_macos_row_gets_what_it_must(scene, record_property):
    _gets_what_it_must(scene=scene, row=MACOS_ROW, record_property=record_property)


def test_every_refusal_has_a_row_and_a_row_that_must_be_taken():
    musts = {row.must for row, _ in ROWS}
    assert {*get_args(LibraryFolderRefusal), "worktrees_folder_library", "memory_folder_overlaps_library"} <= musts
    assert {"allow", "list", "skip", "keep", "remove"} <= musts
