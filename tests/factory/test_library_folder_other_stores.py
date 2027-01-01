"""A project's own Library folder against the folders projects' agents work in, in this store and the other stores of
this build.

A Library folder's listing adds each Markdown file in the folder as a page every agent in the project reads, and a
page edit rewrites the file. So the Library folder's Save refuses a folder that another project's agents write in
unasked: a project's own folder, a folder it lists and a checkout with no remote, of any project in any store of this
build (``library_folder_project_folder``), and another project's extra folders; and a folder that is, holds or sits
inside another project's Library folder in any store of this build (``library_folder_in_use``). The other side refuses
the same overlap: a project's folder or checkout in another store, and another project's extra folder. A project's own
extra folder is the person's own grant to its agents, so either side takes it.
"""

import sqlite3
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from sqlmodel import Session

from cowork.coding.control_errors import StateConflict
from cowork.coding.project_models import CodeProject, LocalFolderResource
from cowork.coding.project_store import CodeProjectStore
from cowork.db import session as db_session
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.factory import library_folder, other_stores, write_path
from cowork.factory.contract import ExtraFoldersWrite, LibraryFolderClashKind
from cowork.factory.other_stores import OTHER_STORE_PROJECT
from cowork.factory.project_extra_folders import ExtraFolderRefused, save_extra_folders
from cowork.models.project import Project
from cowork.schemas.project_repositories import ProjectResourcePatch
from cowork.services import project_repositories, projects
from cowork.services.project_repositories import ProjectResourceConflictError, ProjectRepositoryService
from cowork.services.projects import ProjectPathNotAllowedError, ProjectService
from tests.factory.test_library_folder import (  # noqa: F401  (folder_api is a fixture)
    _add_project,
    _checkout,
    _list_in,
    _plain,
    _save,
    _set_folder,
    folder_api,
)
from tests.factory.test_library_memory_folder import other_store, user  # noqa: F401  (fixtures)
from tests.factory.test_library_project_folder import _put


def _refusal(
    code: str, project_name: str, *, folder: Path | str, kind: LibraryFolderClashKind, this_project: bool = False,
) -> dict:
    return {"detail": {
        "error": code, "project_name": project_name, "folder": str(folder), "folder_kind": kind,
        "this_project": this_project,
    }}


def _notes(user: Path) -> Path:
    """The person's notes, a folder no project here uses."""
    notes = user / "notes"
    _put(folder=notes, path="plan.md", body=b"# Plan\n")
    return notes


def _save_extra_folders(*, db_uri: str, project_id: str, folders: list[Path]) -> list[str]:
    write = ExtraFoldersWrite(folders=[str(folder) for folder in folders])
    return save_extra_folders(db_uri=db_uri, project_id=UUID(project_id), write=write).folders


# --- Another store's projects ------------------------------------------------


@pytest.mark.sqlite_only
@pytest.mark.parametrize("works_in", ["its-own-folder", "a-folder-it-lists", "a-checkout-with-no-remote"])
@pytest.mark.parametrize("picked", ["the-folder-that-holds-it", "the-folder-itself", "a-folder-inside-it"])
def test_a_save_refuses_a_folder_where_another_stores_agents_work_in_place_and_names_that_project(
    folder_api, factory_home, factory_work_item_project, other_store, user, works_in, picked,
):
    """That store's agents edit the files there unasked, so a listing here would add each one as a page every agent
    in this project reads, and a page edit here would rewrite a file in their work."""
    notes = _notes(user)
    app = notes / "app"
    _put(folder=app, path="docs/plan.md", body=b"# App plan\n")
    there = other_store(factory_home.home / "orgs" / "work")
    if works_in == "its-own-folder":
        _add_project(db_uri=there, name="app", path=app)
    else:
        project = _add_project(db_uri=there, name="app", path=user / "elsewhere" / "app")
        resource = _plain(id="app", path=app) if works_in == "a-folder-it-lists" else _checkout(id="app", path=app)
        _list_in(db_uri=there, project_id=project, resources=[resource])
    folder = {"the-folder-that-holds-it": notes, "the-folder-itself": app, "a-folder-inside-it": app / "docs"}[picked]

    refused = _save(folder_api, project_id=factory_work_item_project, folder=folder)

    kind = {"its-own-folder": "location", "a-folder-it-lists": "listed", "a-checkout-with-no-remote": "repository"}
    assert (refused.status_code, refused.json()) == (
        409, _refusal("library_folder_project_folder", "app", folder=app, kind=kind[works_in]),
    )


@pytest.mark.sqlite_only
@pytest.mark.parametrize("works_in", ["its-own-folder", "a-folder-it-lists", "a-checkout-with-no-remote"])
def test_another_stores_project_with_this_projects_id_is_never_this_project(
    folder_api, factory_home, factory_work_item_project, other_store, user, works_in,
):
    """A project id means nothing outside its store, so another store's project that shares this project's id is
    still another project's folder."""
    app = _put(folder=user / "app", path="plan.md", body=b"# App plan\n").parent
    there = other_store(factory_home.home / "orgs" / "work")
    with Session(db_session.get_engine(there)) as session:
        twin = Project(id=UUID(factory_work_item_project), name="app", path=str(
            app if works_in == "its-own-folder" else user / "elsewhere" / "app"
        ))
        session.add(twin)
        session.commit()
    if works_in != "its-own-folder":
        resource = _plain(id="app", path=app) if works_in == "a-folder-it-lists" else _checkout(id="app", path=app)
        _list_in(db_uri=there, project_id=factory_work_item_project, resources=[resource])
    kind = {"its-own-folder": "location", "a-folder-it-lists": "listed", "a-checkout-with-no-remote": "repository"}

    refused = _save(folder_api, project_id=factory_work_item_project, folder=app)

    assert (refused.status_code, refused.json()) == (
        409, _refusal("library_folder_project_folder", "app", folder=app, kind=kind[works_in]),
    )


def test_a_save_takes_a_folder_beside_another_stores_project_and_one_that_holds_its_checkout_with_a_remote(
    folder_api, factory_home, factory_work_item_project, other_store, user,
):
    """Factory's agents work in worktrees of a checkout with a remote, so a notes repository may be both."""
    notes = _notes(user)
    there = other_store(factory_home.home / "orgs" / "work")
    project = _add_project(db_uri=there, name="app", path=user / "app")
    _list_in(db_uri=there, project_id=project, resources=[
        _checkout(id="notes", path=notes, remote="https://github.com/example/notes"),
    ])
    (user / "app").mkdir()

    assert _save(folder_api, project_id=factory_work_item_project, folder=notes).status_code == 200


@pytest.mark.sqlite_only
@pytest.mark.parametrize("change", ["lists-a-folder", "adds-a-checkout-with-no-remote", "adopts-its-own-folder"])
def test_another_store_refuses_a_folder_over_a_library_folder_here_and_names_this_project(
    folder_api, factory_home, factory_work_item_project, other_store, user, change,
):
    """The same overlap, from the other store's side: its agents would edit this project's pages unasked."""
    notes = _notes(user)
    assert _save(folder_api, project_id=factory_work_item_project, folder=notes).status_code == 200
    inside = notes / "app"
    inside.mkdir()
    there = other_store(factory_home.home / "orgs" / "work")
    with Session(db_session.get_engine(factory_home.db_uri)) as session:
        here = ProjectService(ScopedSession(session, LOCAL_SCOPE)).get_project(UUID(factory_work_item_project))
        name = here.display_name or here.name

    if change == "adopts-its-own-folder":
        with Session(db_session.get_engine(there)) as session, pytest.raises(ValueError, match=name):
            ProjectService(ScopedSession(session, LOCAL_SCOPE)).create_project("app", path=inside)
        return
    project = _add_project(db_uri=there, name="app", path=user / "app")
    resource = _plain(id="app", path=inside) if change == "lists-a-folder" else _checkout(id="app", path=inside)
    with pytest.raises(ProjectResourceConflictError, match=name):
        _list_in(db_uri=there, project_id=project, resources=[resource])


# --- Another store's Library folders -----------------------------------------


@pytest.mark.sqlite_only
@pytest.mark.parametrize("picked", ["its-library-folder", "a-folder-inside-it", "the-folder-that-holds-it"])
def test_a_save_refuses_another_stores_library_folder_and_names_its_project(
    folder_api, factory_home, factory_work_item_project, other_store, user, picked,
):
    """Two projects on one folder would each list a shared file and keep its versions apart, so a write by one
    organization's coordinator would land in the other as a version its agents read."""
    team_notes = user / "Dropbox" / "Team notes"
    _put(folder=team_notes, path="context.md", body=b"# Context\n")
    there = other_store(factory_home.home / "accounts" / "second")
    _set_folder(db_uri=there, project_id=_add_project(db_uri=there, name="team", path=user / "team"), folder=team_notes)
    folder = {"its-library-folder": team_notes, "a-folder-inside-it": team_notes / "standups",
              "the-folder-that-holds-it": team_notes.parent}[picked]
    folder.mkdir(exist_ok=True)

    refused = _save(folder_api, project_id=factory_work_item_project, folder=folder)

    assert (refused.status_code, refused.json()) == (
        409, _refusal("library_folder_in_use", "team", folder=team_notes, kind="library"),
    )
    beside = user / "Dropbox" / "My notes"
    beside.mkdir()
    assert _save(folder_api, project_id=factory_work_item_project, folder=beside).status_code == 200


@pytest.mark.sqlite_only
def test_a_store_that_holds_no_project_name_names_its_project_with_a_fixed_label(
    folder_api, factory_home, factory_work_item_project, user,
):
    """A store whose lineage hasn't made the projects table's name columns still refuses its Library folder."""
    team_notes = user / "team-notes"
    team_notes.mkdir()
    store = factory_home.home / "orgs" / "older"
    store.mkdir(parents=True)
    with sqlite3.connect(store / "cowork.db") as connection:
        connection.execute("CREATE TABLE projects (id CHAR(32) PRIMARY KEY)")
        # A partial resource table lacks the position needed for ordering. Skip only that query.
        connection.execute("CREATE TABLE project_repositories (project_id CHAR(32), resource TEXT)")
        connection.execute("CREATE TABLE factory_project_library_folders (project_id CHAR(32), folder TEXT)")
        connection.execute("INSERT INTO factory_project_library_folders VALUES (?, ?)", ("0" * 32, str(team_notes)))
    connection.close()

    refused = _save(folder_api, project_id=factory_work_item_project, folder=team_notes)

    assert (refused.status_code, refused.json()) == (
        409, _refusal("library_folder_in_use", OTHER_STORE_PROJECT, folder=team_notes, kind="library"),
    )


# --- Extra folders -----------------------------------------------------------


@pytest.mark.parametrize("store", ["this-store", pytest.param("another-store", marks=pytest.mark.sqlite_only)])
@pytest.mark.parametrize("picked", ["the-folder-that-holds-it", "the-extra-folder", "a-folder-inside-it"])
def test_a_save_refuses_another_projects_extra_folder_and_names_that_project(
    folder_api, factory_home, factory_work_item_project, other_store, user, store, picked,
):
    """That project's agents read and write its extra folders unasked, through ``--add-dir``."""
    notes = _notes(user)
    shared = notes / "shared"
    _put(folder=shared, path="draft.md", body=b"# Draft\n")
    db_uri = factory_home.db_uri if store == "this-store" else other_store(factory_home.home / "orgs" / "work")
    beta = _add_project(db_uri=db_uri, name="beta", path=user / "beta")
    (user / "beta").mkdir()
    (stored,) = _save_extra_folders(db_uri=db_uri, project_id=beta, folders=[shared])
    folder = {"the-folder-that-holds-it": notes, "the-extra-folder": shared, "a-folder-inside-it": shared}[picked]
    if picked == "a-folder-inside-it":
        folder = shared / "drafts"
        folder.mkdir()

    refused = _save(folder_api, project_id=factory_work_item_project, folder=folder)

    assert (refused.status_code, refused.json()) == (
        409, _refusal("library_folder_project_folder", "beta", folder=stored, kind="extra"),
    )


@pytest.mark.parametrize("picked", ["the-folder-that-holds-it", "the-extra-folder", "a-folder-inside-it"])
def test_a_save_takes_a_folder_this_project_lists_as_an_extra_folder(
    folder_api, factory_home, factory_work_item_project, user, picked,
):
    """The project's own extra folder is the person's grant of write access to its agents, so its Library folder may
    be, hold or sit inside one."""
    notes = _notes(user)
    shared = notes / "shared"
    _put(folder=shared, path="draft.md", body=b"# Draft\n")
    _save_extra_folders(db_uri=factory_home.db_uri, project_id=factory_work_item_project, folders=[shared])
    folder = {"the-folder-that-holds-it": notes, "the-extra-folder": shared, "a-folder-inside-it": shared / "drafts"}[
        picked
    ]
    folder.mkdir(exist_ok=True)

    saved = _save(folder_api, project_id=factory_work_item_project, folder=folder)

    assert saved.status_code == 200, saved.text


@pytest.mark.parametrize("store", ["this-store", pytest.param("another-store", marks=pytest.mark.sqlite_only)])
@pytest.mark.parametrize("listed", ["the-folder-that-holds-it", "the-library-folder", "a-folder-inside-it"])
def test_the_extra_folders_save_refuses_another_projects_library_folder_in_any_store(
    factory_home, factory_work_item_project, other_store, user, store, listed,
):
    """Each Markdown file this project's agents wrote there would list as that project's page."""
    team_notes = user / "notes" / "team"
    _put(folder=team_notes, path="context.md", body=b"# Context\n")
    db_uri = factory_home.db_uri if store == "this-store" else other_store(factory_home.home / "orgs" / "work")
    _set_folder(db_uri=db_uri, project_id=_add_project(db_uri=db_uri, name="team", path=user / "team"), folder=team_notes)
    folder = {"the-folder-that-holds-it": team_notes.parent, "the-library-folder": team_notes,
              "a-folder-inside-it": team_notes / "standups"}[listed]
    folder.mkdir(exist_ok=True)

    with pytest.raises(ExtraFolderRefused) as refused:
        _save_extra_folders(db_uri=factory_home.db_uri, project_id=factory_work_item_project, folders=[folder])

    assert (refused.value.detail.code, refused.value.detail.folder) == ("overlaps_library_folder", str(folder))
    beside = _put(folder=user / "notes" / "scratch", path="a.md", body=b"# A\n").parent
    assert _save_extra_folders(
        db_uri=factory_home.db_uri, project_id=factory_work_item_project, folders=[beside],
    ) == [str(beside.resolve())]



# --- Reading the other stores ------------------------------------------------


@pytest.mark.sqlite_only
def test_a_save_reads_each_other_store_once_and_never_under_the_writer_lock(
    folder_api, factory_home, factory_work_item_project, other_store, user, monkeypatch,
):
    """Every agent write in this store waits on the writer lock, so the Save reads the other stores before its
    first transaction, each in one pass, and both of its checks use that read."""
    for name in ("work", "personal"):
        there = other_store(factory_home.home / "orgs" / name)
        _set_folder(db_uri=there, project_id=_add_project(db_uri=there, name=name, path=user / name), folder=user / name)
    lock = write_path._engines_for(db_uri=factory_home.db_uri).write_lock
    read = other_stores._read
    reads: list[tuple[str, bool]] = []

    def reading(*, database: Path, queries):
        reads.append((database.parent.name, lock._is_owned()))
        return read(database=database, queries=queries)

    monkeypatch.setattr(other_stores, "_read", reading)

    assert _save(folder_api, project_id=factory_work_item_project, folder=_notes(user)).status_code == 200
    assert sorted(reads) == [("personal", False), ("work", False)]


# --- A project's resource under its lock -------------------------------------


@pytest.mark.parametrize("change", ["add", "update"])
def test_a_resource_change_reads_the_disk_under_the_projects_lock_only_for_a_library_folder_saved_since(
    factory_home, factory_work_item_project, user, monkeypatch, change,
):
    """The project's lock holds the store's write lock, and a saved Library folder may sit on a slow share, so the
    folders are compared before the lock. Under the lock only a Library folder saved since is read, which keeps the
    check that closes the race with a Library folder's Save."""
    beta = _add_project(db_uri=factory_home.db_uri, name="beta", path=user / "beta")
    gamma = _add_project(db_uri=factory_home.db_uri, name="gamma", path=user / "gamma")
    team, later = user / "team-notes", user / "later-notes"
    team.mkdir()
    later.mkdir()
    _set_folder(db_uri=factory_home.db_uri, project_id=beta, folder=team)
    drafts = user / "drafts"
    drafts.mkdir()
    if change == "update":
        _list_in(db_uri=factory_home.db_uri, project_id=factory_work_item_project, resources=[
            _plain(id="drafts", path=user / "old-drafts"),
        ])
    events: list[str] = []
    resolve, lock = library_folder.real_folder, ProjectRepositoryService._lock

    def resolving(*, folder: Path):
        events.append(f"resolve {folder.name}")
        return resolve(folder=folder)

    def locking(self, project):
        events.append("lock")
        if saved_since:
            _set_folder(db_uri=factory_home.db_uri, project_id=gamma, folder=later)
        return lock(self, project)

    monkeypatch.setattr(library_folder, "real_folder", resolving)
    monkeypatch.setattr(ProjectRepositoryService, "_lock", locking)

    def changed(folder: Path) -> None:
        with Session(db_session.get_engine(factory_home.db_uri)) as session:
            scoped = ScopedSession(session, LOCAL_SCOPE)
            project = ProjectService(scoped).get_project(UUID(factory_work_item_project))
            if change == "add":
                ProjectRepositoryService(scoped).add_resource(project, _plain(id=folder.name, path=folder))
            else:
                ProjectRepositoryService(scoped).update_resource(
                    project, resource_id="drafts", patch=ProjectResourcePatch(path=str(folder)), from_this_machine=True,
                )

    saved_since = False
    changed(drafts)
    assert events[events.index("lock"):] == ["lock"]

    events.clear()
    saved_since = True
    inbox = later / "inbox"
    inbox.mkdir()
    with pytest.raises(ProjectResourceConflictError, match="gamma"):
        changed(inbox)
    assert events[events.index("lock"):] == ["lock", "resolve inbox", "resolve later-notes"]


def _write_lock_held(database: Path) -> bool:
    """Whether a connection holds ``database``'s write lock, so another writer can't begin."""
    probe = sqlite3.connect(database, timeout=0, isolation_level=None)
    try:
        probe.execute("BEGIN IMMEDIATE")
    except sqlite3.OperationalError:
        return True
    finally:
        probe.close()
    return False


@pytest.mark.sqlite_only
@pytest.mark.parametrize("change", ["create", "create-from-its-own-folder", "code-save", "code-update", "code-create-remote"])
def test_a_project_change_reads_the_other_stores_once_before_its_locks(
    factory_home, factory_work_item_project, other_store, user, tmp_path, monkeypatch, change,
):
    """Every agent write in this store waits on its write lock, and this store's locks don't guard the other stores,
    so a change that lists a new folder reads the other stores' Library folders once, before the name lock and before
    the write lock."""
    for name in ("work", "personal"):
        there = other_store(factory_home.home / "orgs" / name)
        _set_folder(
            db_uri=there, project_id=_add_project(db_uri=there, name=name, path=user / name),
            folder=user / f"{name}-notes",
        )
    drafts, own = user / "drafts", user / "app"
    drafts.mkdir()
    own.mkdir()
    listed = _plain(id="drafts", path=drafts)
    read = other_stores._read
    reads: list[tuple[str, bool, bool]] = []

    def reading(*, database: Path, queries):
        held = (_write_lock_held(factory_home.database), projects._LOCAL_NAME_LOCK.locked())
        reads.append((database.parent.name, *held))
        return read(database=database, queries=queries)

    resolve = library_folder.real_folder
    resolutions: list[tuple[Path, bool]] = []

    def resolving(*, folder: Path):
        resolutions.append((folder, _write_lock_held(factory_home.database)))
        return resolve(folder=folder)

    monkeypatch.setattr(other_stores, "_read", reading)
    monkeypatch.setattr(library_folder, "real_folder", resolving)

    if change == "create":
        with Session(db_session.get_engine(factory_home.db_uri)) as session:
            ProjectService(ScopedSession(session, LOCAL_SCOPE)).create_project("app", repositories=[listed])
    elif change == "create-from-its-own-folder":
        # No folder it lists, so only the project's own folder makes it read the other stores.
        with Session(db_session.get_engine(factory_home.db_uri)) as session:
            ProjectService(ScopedSession(session, LOCAL_SCOPE)).create_project("app", path=own)
    else:
        monkeypatch.setattr(db_session.settings.database, "uri", factory_home.db_uri)
        store = CodeProjectStore(tmp_path)
        project_id = factory_work_item_project
        if change == "code-create-remote":
            # A checkout with a remote can become the project's own folder on create.
            project_id = str(uuid4())
            repo = _checkout(id="drafts", path=drafts, remote="https://github.com/example/drafts.git")
            store.create(CodeProject(id=project_id, name="app", resources=[repo]))
        elif change == "code-save":
            code = store.get(factory_work_item_project)
            store.save(code.model_copy(update={"resources": [*code.resources, listed]}))
        else:
            store.update(factory_work_item_project, lambda code: code.resources.append(listed))
        assert [resource.id for resource in store.get(project_id).resources] == ["drafts"]

    assert sorted(reads) == [("personal", False, False), ("work", False, False)]
    if change in {"create", "code-save"}:
        expected = {drafts, user / "work-notes", user / "personal-notes"}
        assert expected <= {folder for folder, _ in resolutions}
        assert not any(held for folder, held in resolutions if folder in expected)


def test_a_resource_a_shared_deployment_refuses_reads_nothing_before_its_refusal(
    factory_home, factory_work_item_project, other_store, user, monkeypatch,
):
    """A deployment where a scope can be one of many people refuses a folder of this machine before it reads the
    disk, since the folder is the server's, so the Library folder comparison before the lock leaves it to that
    refusal."""
    there = other_store(factory_home.home / "orgs" / "work")
    work = _add_project(db_uri=there, name="work", path=user / "work")
    _set_folder(db_uri=there, project_id=work, folder=user / "work")
    drafts = user / "drafts"
    drafts.mkdir()
    monkeypatch.setattr(project_repositories, "tenant_scope_required", lambda: True)
    monkeypatch.setattr(projects, "tenant_scope_required", lambda: True)
    events: list[str] = []
    read, resolve = other_stores._read, library_folder.real_folder

    def reading(*, database: Path, queries):
        events.append("read")
        return read(database=database, queries=queries)

    def resolving(*, folder: Path):
        events.append(f"resolve {folder.name}")
        return resolve(folder=folder)

    monkeypatch.setattr(other_stores, "_read", reading)
    monkeypatch.setattr(library_folder, "real_folder", resolving)

    with Session(db_session.get_engine(factory_home.db_uri)) as session:
        service = ProjectService(ScopedSession(session, LOCAL_SCOPE))
        with pytest.raises(ProjectPathNotAllowedError):
            service.create_project("app", repositories=[_plain(id="drafts", path=drafts)])
        with pytest.raises(ProjectPathNotAllowedError):
            service.create_project("notes", path=drafts)
    assert events == []


def test_a_code_project_save_refuses_in_the_order_it_did_before_its_folders_are_compared(
    factory_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """The comparison before the lock leaves a folder whose path a check of its own refuses to that check, so a
    create of a Code project that exists still answers that it exists."""
    monkeypatch.setattr(db_session.settings.database, "uri", factory_home.db_uri)
    store = CodeProjectStore(tmp_path)
    code = store.get(factory_work_item_project)
    relative = LocalFolderResource(id="drafts", name="drafts", path="drafts", computer_id="this-mac")
    with pytest.raises(StateConflict, match="already exists"):
        store.create(code.model_copy(update={"resources": [relative]}))


@pytest.mark.sqlite_only
def test_another_stores_library_folders_read_as_library_folders_of_no_project_here(
    factory_home, factory_work_item_project, other_store, user,
):
    """Another store's Library folder is another project's whatever its id, since an id means nothing outside its
    store."""
    team_notes = user / "team notes"
    team_notes.mkdir()
    there = other_store(factory_home.home / "orgs" / "work")
    _set_folder(db_uri=there, project_id=_add_project(db_uri=there, name="team", path=user / "team"), folder=team_notes)

    assert other_stores.other_stores_library_folders(db_uri=factory_home.db_uri) == [
        other_stores.ProjectFolder(folder=team_notes, project_name="team", kind="library", project_id=None),
    ]
