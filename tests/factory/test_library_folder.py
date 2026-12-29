"""A project's own Library folder through the app: the setting, each refusal
of a Save, the walk of the folder and the listing that adds its Markdown
files as pages, at a Save, at "Look for new files" and at a sidecar start."""

import asyncio
import errno
import hashlib
import logging
import os
import signal
import sqlite3
import stat
import subprocess
import sys
import threading
import time
import unicodedata
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace
from typing import NamedTuple
from uuid import UUID, uuid4

import pytest
import yaml
from fastapi.testclient import TestClient
from sqlalchemy import event
from sqlalchemy.exc import OperationalError
from sqlmodel import Session, select

from cowork import app_secret, server
from cowork.coding.project_models import LocalFolderResource, ProjectResource, RepositoryResource
from cowork.common import paths
from cowork.common.paths import BUILD_HOME_NAMES, electron_app_data
from cowork.common.settings.app_settings import get_app_settings
from cowork.db import session as db_session
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.factory import (
    connection_rules,
    library,
    library_folder,
    library_purge,
    start,
    worktree_folder_settings,
    write_path,
)
from cowork.factory.contract import (
    ACCOUNTS_FOLDER,
    FACTORY_LIBRARY_PAGES_PATH,
    FACTORY_PROJECT_LIBRARY_FOLDER_LISTING_PATH,
    FACTORY_PROJECT_LIBRARY_FOLDER_PATH,
    FACTORY_PROJECT_LIBRARY_FOLDER_PLAN_PATH,
    FACTORY_SIGNED_IN_HEADER,
    LIBRARY_FOLDER_FILE_LIMIT,
    LIBRARY_FOLDER_WALK_ENTRY_LIMIT,
    LIBRARY_MAX_BODY_BYTES,
    ORGS_FOLDER,
    STORE_DATABASE,
    ExtraFoldersWrite,
    LibraryFolderClashKind,
)
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.library import LibraryError
from cowork.factory.library_contracts import NameFolding, PageActor, initial_path
from cowork.factory.library_folder import markdown_title, real_folder, real_folders_overlap
from cowork.factory.models import (
    AskRow,
    FactoryProjectLibraryFolder,
    LibraryPageRow,
    LibraryThreadRow,
    LibraryTrayNoteRow,
    LibraryTraySendRow,
    PageVersionRow,
)
from cowork.factory.project_extra_folders import save_extra_folders
from cowork.factory.watch_inventory import FileStamp
from cowork.factory.windows_hunk_file import HeldFolder, held_folders
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.models.project import Project
from cowork.schemas.project_repositories import ProjectResourcePatch
from cowork.server import create_app
from cowork.services.project_repositories import ProjectResourceConflictError, ProjectRepositoryService
from cowork.services.projects import ProjectService
from tests._launch_handoff import PROOF, TOKEN
from tests.factory.conftest import FactoryHome, _git, _set_folder, _tree
from tests.factory.library_folder_saves import listed_response, run_id
from tests.factory.test_library_project_folder import (
    OWNER, _delete_archived, _identity, _put, _row, _save as _save_page, _store_page, _versions, save_handing_over,
)
from tests.test_router_probe_lifespan import boot  # noqa: F401  (a fixture)

POSIX_ONLY = pytest.mark.skipif(sys.platform == "win32", reason="links and permission bits on POSIX")
#: Permission bits stop only a sidecar that doesn't run as root.
PERMISSION_BITS = pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0, reason="permission bits on POSIX, as a user other than root",
)
#: A name as git on macOS can write it, in NFD.
NFD_NAME = unicodedata.normalize("NFD", "Résumé notes.md")
#: What a Save or a listing that lists nothing and leaves nothing out answers beside the setting.
NOTHING_LISTED = {"listed": 0, "unlisted_files": 0, "unread_folders": 0, "skipped_files": []}


def _real(path: Path) -> str:
    """The folder a Save keeps for ``path``: its parent's real path and its own name."""
    return str(Path(os.path.realpath(path.parent)) / path.name)


@pytest.fixture
def folder_api(factory_home, factory_work_item_project, monkeypatch, handoff_held) -> TestClient:
    """The signed-in owner's window, with the window's proof, on a desktop launch."""
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setenv("COWORK_AUTH_TOKEN", TOKEN)
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    get_app_settings.cache_clear()
    client = TestClient(create_app(), base_url="http://127.0.0.1", client=("127.0.0.1", 12345))
    client.headers["Authorization"] = f"Bearer {TOKEN}"
    client.headers[FACTORY_SIGNED_IN_HEADER] = "1"
    client.headers[app_secret.WINDOW_PROOF_HEADER] = PROOF
    try:
        yield client
    finally:
        client.close()


@pytest.fixture
def notes(tmp_path) -> Path:
    """A folder of notes the user keeps beside Cowork's data folder."""
    folder = tmp_path / "notes"
    folder.mkdir()
    return folder


def _path(*, project_id: str, listing: bool = False) -> str:
    path = FACTORY_PROJECT_LIBRARY_FOLDER_LISTING_PATH if listing else FACTORY_PROJECT_LIBRARY_FOLDER_PATH
    return path.format(project_id=project_id)


def _save(client: TestClient, *, project_id: str, folder: Path | str):
    """Save the folder, and answer what its run listed once it ended (``listed_response``)."""
    db_uri = get_app_settings().database.uri
    before = run_id(db_uri=db_uri, project_id=project_id)
    response = client.patch(_path(project_id=project_id), json={"folder": str(folder)})
    return listed_response(response=response, db_uri=db_uri, project_id=project_id, before=before)


def _plan(client: TestClient, *, project_id: str, folder: Path | str):
    path = FACTORY_PROJECT_LIBRARY_FOLDER_PLAN_PATH.format(project_id=project_id)
    return client.post(path, json={"folder": str(folder)})


def _save_handing_over(client: TestClient, *, project_id: str, folder: Path | str, offers: list[dict]):
    """Save the folder, handing over each offer of its plan's."""
    hand_over = [{"path": offer["path"], "sha256": offer["sha256"]} for offer in offers]
    db_uri = get_app_settings().database.uri
    before = run_id(db_uri=db_uri, project_id=project_id)
    response = client.patch(_path(project_id=project_id), json={"folder": str(folder), "hand_over": hand_over})
    return listed_response(response=response, db_uri=db_uri, project_id=project_id, before=before)


def _look(client: TestClient, *, project_id: str):
    return client.post(_path(project_id=project_id, listing=True))


def _pages(*, db_uri: str, project_id: str) -> dict[str, LibraryPageRow]:
    with read_transaction(db_uri=db_uri) as session:
        rows = session.exec(select(LibraryPageRow).where(LibraryPageRow.project_id == project_id)).all()
        return {row.path: row for row in rows}


def _add_project(*, db_uri: str, name: str, path: Path) -> str:
    with Session(db_session.get_engine(db_uri)) as session:
        project = Project(name=name, path=str(path))
        session.add(project)
        session.commit()
        return str(project.id)


def _list_in(*, db_uri: str, project_id: str, resources: list[ProjectResource]) -> None:
    """Add ``resources`` to the project, as its Code settings do."""
    with Session(db_session.get_engine(db_uri)) as session:
        scoped = ScopedSession(session, LOCAL_SCOPE)
        project = ProjectService(scoped).get_project(UUID(project_id))
        for resource in resources:
            ProjectRepositoryService(scoped).add_resource(project, resource)


def _plain(*, id: str, path: Path) -> LocalFolderResource:
    """A folder a project lists."""
    return LocalFolderResource(id=id, name=id, path=str(path), computer_id="this-mac")


def _checkout(*, id: str, path: Path, remote: str | None = None) -> RepositoryResource:
    """A project's repository checked out at ``path``, with a remote when ``remote`` names one."""
    if remote is None:
        return RepositoryResource(id=id, name=id, local_path=str(path), computer_id="this-mac")
    return RepositoryResource(id=id, name=id, source_url=remote, local_path=str(path))


# --- The setting -------------------------------------------------------------


def test_a_project_starts_with_cowork_s_data_folder(folder_api, factory_work_item_project):
    response = folder_api.get(_path(project_id=factory_work_item_project))

    assert response.status_code == 200
    assert response.json() == {
        "project_id": factory_work_item_project, "folder": None, "saved_at": None, "listed_at": None,
        "over_limit_at": None, "over_limit": None, "file_limit": LIBRARY_FOLDER_FILE_LIMIT, "run": None,
        "entry_limit": LIBRARY_FOLDER_WALK_ENTRY_LIMIT, "project_page_files": [],
    }


def test_an_unknown_project_and_a_signed_out_window_are_refused(folder_api, factory_work_item_project, notes):
    for project_id in (str(uuid4()), "alpha"):
        assert folder_api.get(_path(project_id=project_id)).json() == {"detail": "not_found"}
        assert _save(folder_api, project_id=project_id, folder=notes).status_code == 404
        assert _look(folder_api, project_id=project_id).status_code == 404
    # "Look for new files" on a project that keeps its pages in Cowork's data folder.
    assert _look(folder_api, project_id=factory_work_item_project).json() == {"detail": "not_found"}

    # The sidecar holds an owner, so a request without desktop main's signed-in header gets its own refusal.
    del folder_api.headers[FACTORY_SIGNED_IN_HEADER]
    unmarked = _save(folder_api, project_id=factory_work_item_project, folder=notes)
    assert (unmarked.status_code, unmarked.json()) == (401, {"detail": "factory_assertion_required"})
    assert _look(folder_api, project_id=factory_work_item_project).status_code == 401


def test_a_write_without_the_windows_proof_changes_nothing(folder_api, factory_home, factory_work_item_project, notes):
    _put(folder=notes, path="plan.md", body=b"# Plan\n")
    del folder_api.headers[app_secret.WINDOW_PROOF_HEADER]

    for response in (
        _save(folder_api, project_id=factory_work_item_project, folder=notes),
        _look(folder_api, project_id=factory_work_item_project),
    ):
        assert (response.status_code, response.json()) == (403, {"detail": "window_proof_required"})
        assert response.headers["X-Cowork-Reason"] == "window_proof_required"
    assert factory_home.rows(sql="SELECT COUNT(*) FROM factory_project_library_folders") == [(0,)]
    assert _pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project) == {}


def test_a_save_lists_a_nested_tree_as_sources_with_its_titles_and_dates(folder_api, factory_home, factory_work_item_project, notes):
    files = {
        "README.md": b"# Team notes\n\nHow we keep notes.\n",
        "Context.md": b"# Context\n",
        "STATE.MD": b"# State\n",
        "log.md": b"No heading here.\n",
        "areas/eng/2026/Q4 review/Login flake.md": b"---\ntitle: ignored\n---\n# Login flake ##\n",
        f"people/{NFD_NAME}": b"```\n# not a title\n```\n# R\xc3\xa9sum\xc3\xa9\n",
        "docs/README.md": b"# Docs readme\n",
    }
    for path, body in files.items():
        _put(folder=notes, path=path, body=body)
    stamp = datetime(2026, 12, 4, 9, 30, tzinfo=UTC).timestamp()
    os.utime(notes / "log.md", (stamp, stamp))

    response = _save(folder_api, project_id=factory_work_item_project, folder=notes)

    assert response.status_code == 200, response.text
    answer = response.json()
    assert (answer["folder"], answer["listed"], answer["over_limit_at"]) == (_real(notes), len(files), None)
    assert answer["saved_at"] is not None and answer["listed_at"] is not None
    pages = _pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project)
    # The listing reads no file, so each title is its file's name until the page's first read.
    assert {path: (page.kind, page.title) for path, page in pages.items()} == {
        "README.md": ("source", "README"),
        "Context.md": ("source", "Context"),
        "STATE.MD": ("source", "STATE"),
        "log.md": ("source", "log"),
        "areas/eng/2026/Q4 review/Login flake.md": ("source", "Login flake"),
        f"people/{NFD_NAME}": ("source", Path(NFD_NAME).stem),
        "docs/README.md": ("source", "README"),
    }
    assert {page.file_origin for page in pages.values()} == {"folder"}
    assert pages["log.md"].created_at == pages["log.md"].updated_at == datetime(2026, 12, 4, 9, 30, tzinfo=UTC)
    assert all(page.read_at is not None and page.pending_version is None for page in pages.values())
    assert all(page.writer_session_id is None and page.head_version == 0 for page in pages.values())
    assert factory_home.rows(sql="SELECT COUNT(*) FROM page_versions") == [(0,)]
    assert _tree(folder=notes) == {**{path: None for path in _folders(files)}, **files}
    listed = folder_api.get(FACTORY_LIBRARY_PAGES_PATH, params={"project_id": factory_work_item_project})
    assert {page["path"]: page["file_origin"] for page in listed.json()["pages"]} == dict.fromkeys(files, "folder")

    # Each page's first open keeps its file as version 1, and the title becomes the file's first heading.
    for page in pages.values():
        opened = folder_api.get(f"{FACTORY_LIBRARY_PAGES_PATH}/{page.page_id}")
        assert opened.status_code == 200, opened.text
        assert (opened.json()["version"], opened.json()["body_markdown"]) == (1, files[page.path].decode())
    pages = _pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project)
    assert {path: page.title for path, page in pages.items()} == {
        "README.md": "Team notes",
        "Context.md": "Context",
        "STATE.MD": "State",
        "log.md": "log",
        "areas/eng/2026/Q4 review/Login flake.md": "Login flake",
        f"people/{NFD_NAME}": "Résumé",
        "docs/README.md": "Docs readme",
    }
    assert pages["log.md"].created_at == pages["log.md"].updated_at == datetime(2026, 12, 4, 9, 30, tzinfo=UTC)
    assert all(page.read_at is not None and page.head_version == 1 for page in pages.values())
    assert _tree(folder=notes) == {**{path: None for path in _folders(files)}, **files}


def _folders(files: dict[str, bytes]) -> set[str]:
    return {str(parent) for path in files for parent in Path(path).parents if str(parent) != "."}


def test_a_project_page_kind_it_already_has_lists_as_a_source(folder_api, factory_home, factory_work_item_project, notes):
    _store_page(db_uri=factory_home.db_uri, project_id=factory_work_item_project, kind="context")
    _put(folder=notes, path="context.md", body=b"# Our context\n")

    assert _save(folder_api, project_id=factory_work_item_project, folder=notes).json()["listed"] == 1

    assert _pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project)["context.md"].kind == "source"


@pytest.mark.parametrize(("markdown", "title"), [
    pytest.param("# Plain\n", "Plain", id="plain"),
    pytest.param("﻿# After a BOM\r\nbody", "After a BOM", id="bom-crlf"),
    pytest.param("# Closed ###  \n", "Closed", id="closing-hashes"),
    pytest.param("# C#\n", "C#", id="hash-in-a-word"),
    pytest.param("intro\n## Second level\n# First level\n", "First level", id="first-level-only"),
    pytest.param("---\ntitle: x\n# not this\n---\n# Real\n", "Real", id="front-matter"),
    pytest.param("---\n# Unclosed front matter\n", "Unclosed front matter", id="unclosed-front-matter"),
    pytest.param("~~~\n# fenced\n~~~\n```python\n# comment\n```\n# Outside\n", "Outside", id="fences"),
    pytest.param("````\n```\n# still fenced\n````\n# After\n", "After", id="longer-fence"),
    pytest.param("#NoSpace\n    # four spaces is code\n\t# a tab is code\n", "My file", id="no-heading"),
    pytest.param("   # Indented three\n# Later\n", "Indented three", id="indented-up-to-three-spaces"),
    pytest.param("#\tAfter a tab\n", "After a tab", id="a-tab-after-the-hash"),
    pytest.param("intro\n ## Second level\n  #\tTitle #\n", "Title", id="indented-with-a-tab-and-closing-hash"),
    pytest.param("# \t#\n# Later\n", "My file", id="empty-heading"),
    pytest.param("# Tab\tand  spaces \u202e\n", "Tab and spaces", id="whitespace-and-hidden"),
    pytest.param("# " + "x" * 600 + "\n", "x" * 512, id="long"),
])
def test_a_listed_files_title(markdown, title):
    assert markdown_title(markdown=markdown, name="My file.MD") == title


def test_a_listing_after_a_save_lists_nothing_new_and_never_rewrites_a_file(
    folder_api, factory_home, factory_work_item_project, notes,
):
    """The pending mark stays clear, and every listed file keeps its inode,
    mode and modification time across a Save, a listing, a restart's start
    check and a file check."""
    files = [
        _put(folder=notes, path="plan.md", body=b"# Plan\n"),
        _put(folder=notes, path="a/b/deep note.md", body="# Deep é\n".encode()),
    ]
    files[0].chmod(0o640)
    before = {file: _identity(file=file) for file in files}

    assert _save(folder_api, project_id=factory_work_item_project, folder=notes).json()["listed"] == 2
    assert _look(folder_api, project_id=factory_work_item_project).json()["listed"] == 0
    # What a restart runs: the pending pages' recovery, the leftovers' sweep, the outside edits' capture and the
    # start listing.
    library.recover_pending_pages(db_uri=factory_home.db_uri)
    library_folder.remove_leftover_files_at_start(db_uri=factory_home.db_uri)
    library.capture_outside_edits(db_uri=factory_home.db_uri)
    library_folder.list_library_folders_at_start(db_uri=factory_home.db_uri)
    pages = _pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project)
    for page in pages.values():
        # The first read keeps the file as version 1, and the next finds it unchanged.
        assert library.check_page_file(db_uri=factory_home.db_uri, page_id=page.page_id) == "kept"
        assert library.check_page_file(db_uri=factory_home.db_uri, page_id=page.page_id) == "unchanged"
        detail = folder_api.get(f"{FACTORY_LIBRARY_PAGES_PATH}/{page.page_id}").json()
        assert (detail["file_origin"], detail["version"], detail["body_markdown"]) == (
            "folder", 1, (notes / page.path).read_text(),
        )

    assert {file: _identity(file=file) for file in files} == before
    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_pages WHERE pending_version IS NOT NULL") == [(0,)]
    assert factory_home.rows(sql="SELECT COUNT(*) FROM page_versions") == [(2,)]


def test_the_notes_repository_ignores_git_variables_from_a_hook(notes, monkeypatch):
    """A test started by a Git hook must never stage files in the hook's index or commit in its repository."""
    for name in ("GIT_DIR", "GIT_COMMON_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.setenv(name, "from-the-hook")

    def inspect_git(args, *, env, **options):
        assert {name: value for name, value in env.items() if name.startswith("GIT_")} == {
            "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
        }
        return subprocess.CompletedProcess(args, 0, stdout="fixture")

    monkeypatch.setattr(subprocess, "run", inspect_git)
    assert _git(notes, "status") == "fixture"


def test_cowork_runs_no_git_and_git_sees_only_the_files_of_the_pages_cowork_made(
    folder_api, factory_home, factory_work_item_project, notes, monkeypatch,
):
    """A notes repository with one commit of the person's. A Save that copies an earlier note into it, a Look for
    new files, an agent's new finding, a delete of a listed page and a restart's start steps run no git, leave
    ``.git`` byte for byte as it was, and leave the person's history alone: ``git log`` shows their one commit, and
    ``git status`` lists only the folders of the two pages Cowork made."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    _put(folder=notes, path="ideas.md", body=b"# Ideas\n")
    _put(folder=notes, path="journal/2026-12-01.md", body=b"# Monday\n")
    _git(notes, "init", "-q", "-b", "main")
    _git(notes, "add", "-A")
    _git(notes, "commit", "-q", "-m", "My notes")
    git_before = _tree(folder=notes / ".git")
    _store_page(db_uri=db_uri, project_id=project, kind="user_story", body=b"# A note from before the Save\n")
    execute_child = subprocess.Popen._execute_child
    # Each git run the guard stopped. A start step that logs any error and goes on would swallow the guard's
    # AssertionError, so the test reads this list too.
    ran_git: list[list[str]] = []

    def no_git(self, args, *rest, **options):
        argv = [args] if isinstance(args, (str, bytes, os.PathLike)) else list(args)
        if Path(os.fsdecode(argv[0])).stem.lower() == "git":
            ran_git.append([os.fsdecode(arg) for arg in argv])
            raise AssertionError(f"Cowork ran git: {argv}")
        return execute_child(self, args, *rest, **options)

    with monkeypatch.context() as patch:
        patch.setattr(subprocess.Popen, "_execute_child", no_git)
        with pytest.raises(AssertionError, match="Cowork ran git"):
            subprocess.run(["git", "--version"], capture_output=True)
        assert ran_git == [["git", "--version"]]
        ran_git.clear()
        assert _save(folder_api, project_id=project, folder=notes).json()["listed"] == 2
        assert _look(folder_api, project_id=project).json()["listed"] == 0
        library.write_page(
            db_uri=db_uri, owner_user_id=OWNER, project_id=project, session_id="plan-1", flow_agent="start_work",
            harness="claude_code", work_item_id=None, kind="findings", title="What I found",
            markdown="# What I found\n",
        )
        ideas = _pages(db_uri=db_uri, project_id=project)["ideas.md"]
        library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=ideas.page_id)
        assert _delete_archived(db_uri=db_uri) == 1
        library.recover_pending_pages(db_uri=db_uri)
        library_folder.remove_leftover_files_at_start(db_uri=db_uri)
        library.capture_outside_edits(db_uri=db_uri)
        library_folder.list_library_folders_at_start(db_uri=db_uri)

    assert ran_git == []
    assert _tree(folder=notes / ".git") == git_before
    assert len(_git(notes, "log", "--oneline").splitlines()) == 1
    assert sorted(_git(notes, "status", "--short").splitlines()) == ["?? findings/", "?? note/"]
    assert (notes / "ideas.md").read_bytes() == b"# Ideas\n"


def test_look_for_new_files_lists_only_the_new_ones(folder_api, factory_home, factory_work_item_project, notes):
    _put(folder=notes, path="one.md", body=b"# One\n")
    assert _save(folder_api, project_id=factory_work_item_project, folder=notes).json()["listed"] == 1
    _put(folder=notes, path="later/two.md", body=b"# Two\n")
    # Another spelling of a listed file is the same file on a volume that folds case, as APFS does by default. A
    # volume that tells case apart, as ext4 does, opens it as another file, as after any rename.
    (notes / "one.md").rename(notes / "ONE.md")
    folds_case = (notes / "one.md").exists()

    response = _look(folder_api, project_id=factory_work_item_project)

    assert (response.status_code, response.json()["listed"]) == (200, 1 if folds_case else 2)
    assert sorted(_pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project)) == (
        ["later/two.md", "one.md"] if folds_case else ["ONE.md", "later/two.md", "one.md"]
    )


@PERMISSION_BITS
def test_a_save_and_a_look_answer_the_files_they_left_unlisted_and_the_folders_they_could_not_read(
    folder_api, factory_home, factory_work_item_project, notes, monkeypatch,
):
    """The window shows why the folder holds more files than pages: each
    answer counts the Markdown files the listing found but made no page
    for (``unlisted_files``), a name a page can't hold and a file over the
    size limit among them, and the folders below it the sidecar could not
    open (``unread_folders``). A file that isn't UTF-8 text lists, since
    the listing reads no file, and answers its reason at its first open. A file that
    is already a page counts in neither. A folder over a limit lists
    nothing, so it answers each count as 0, though its walk met the same
    files and folders before it passed the limit."""
    monkeypatch.setattr(library, "LIBRARY_MAX_BODY_BYTES", 64)
    project = factory_work_item_project
    _put(folder=notes, path="kept.md", body=b"# Kept\n")
    _put(folder=notes, path="huge.md", body=b"# Huge\n" + b"x" * 64)
    _put(folder=notes, path="notepad.md", body="# Notepad\n".encode("utf-16"))
    _put(folder=notes, path="a\\b.md", body=b"# A name no page holds\n")
    _put(folder=notes, path="locked/hidden.md", body=b"# Hidden\n")
    (notes / "locked").chmod(0)
    try:
        saved = _save(folder_api, project_id=project, folder=notes).json()
        _put(folder=notes, path="later.md", body=b"# Later\n")
        look = _look(folder_api, project_id=project).json()
        # The walk counts the five top-level files, then meets ``locked`` and passes the limit in ``more``.
        _put(folder=notes, path="more/over.md", body=b"# Over\n")
        monkeypatch.setattr(library_folder, "LIBRARY_FOLDER_FILE_LIMIT", 5)
        over = _look(folder_api, project_id=project).json()
    finally:
        (notes / "locked").chmod(0o755)

    skipped = [
        {"path": "a\\b.md", "reason": "name"},
        {"path": "huge.md", "reason": "too_large"},
    ]
    assert {name: saved[name] for name in NOTHING_LISTED} == {
        "listed": 2, "unlisted_files": 2, "unread_folders": 1, "skipped_files": skipped,
    }
    assert {name: look[name] for name in NOTHING_LISTED} == {
        "listed": 1, "unlisted_files": 2, "unread_folders": 1, "skipped_files": skipped,
    }
    assert ({name: over[name] for name in NOTHING_LISTED}, over["over_limit"]) == (NOTHING_LISTED, "markdown_files")
    assert sorted(_pages(db_uri=factory_home.db_uri, project_id=project)) == ["kept.md", "later.md", "notepad.md"]


@PERMISSION_BITS
def test_a_save_and_a_look_name_each_file_they_left_unlisted_with_its_reason_sorted_by_path(
    folder_api, factory_home, factory_work_item_project, notes,
):
    """Each answer names the files ``unlisted_files`` counts, sorted by path:
    a name no page holds (``name``) and a file the walk found over the size
    limit (``too_large``). The listing opens no file, so a file that isn't
    UTF-8 text and one the sidecar may not read list, and their first open
    answers why the page has no text."""
    project = factory_work_item_project
    _put(folder=notes, path="kept.md", body=b"# Kept\n")
    _put(folder=notes, path="huge.md", body=b"# Huge\n" + b"x" * LIBRARY_MAX_BODY_BYTES)
    _put(folder=notes, path="latin1.md", body=b"# Caf\xe9\n")
    _put(folder=notes, path="a\\b.md", body=b"# A name no page holds\n")
    locked = _put(folder=notes, path="locked.md", body=b"# Locked\n")
    locked.chmod(0)
    try:
        saved = _save(folder_api, project_id=project, folder=notes).json()
        look = _look(folder_api, project_id=project).json()
    finally:
        locked.chmod(0o644)

    skipped = [
        {"path": "a\\b.md", "reason": "name"},
        {"path": "huge.md", "reason": "too_large"},
    ]
    assert (saved["listed"], saved["unlisted_files"], saved["skipped_files"]) == (3, 2, skipped)
    assert (look["listed"], look["unlisted_files"], look["skipped_files"]) == (0, 2, skipped)
    pages = _pages(db_uri=factory_home.db_uri, project_id=project)
    assert sorted(pages) == ["kept.md", "latin1.md", "locked.md"]
    locked.chmod(0)
    try:
        opened = {
            path: folder_api.get(f"{FACTORY_LIBRARY_PAGES_PATH}/{pages[path].page_id}")
            for path in ("latin1.md", "locked.md")
        }
    finally:
        locked.chmod(0o644)
    assert {path: (answer.status_code, answer.json()) for path, answer in opened.items()} == {
        "latin1.md": (409, {"detail": {"error": "page_file_not_text"}}),
        "locked.md": (409, {"detail": {"error": "page_file_unreadable"}}),
    }
    assert factory_home.rows(sql="SELECT COUNT(*) FROM page_versions") == [(0,)]


def test_a_folder_whose_files_all_list_names_no_skipped_file(folder_api, factory_work_item_project, notes):
    _put(folder=notes, path="one.md", body=b"# One\n")
    _put(folder=notes, path="sub/two.md", body=b"# Two\n")

    saved = _save(folder_api, project_id=factory_work_item_project, folder=notes).json()

    assert (saved["listed"], saved["unlisted_files"], saved["skipped_files"]) == (2, 0, [])
    assert _look(folder_api, project_id=factory_work_item_project).json()["skipped_files"] == []


@POSIX_ONLY
def test_a_file_gone_or_taken_after_the_walk_lists_and_its_first_read_answers_what_replaced_it(
    factory_home, factory_work_item_project, notes, tmp_path, monkeypatch,
):
    """The listing opens no file, so a file deleted, replaced by a folder
    or by a link after the walk lists as the walk found it, and a file
    another listing added first is a page: none is a skip. The first read
    of each changed one keeps no version and answers what the file is now."""
    project = factory_work_item_project
    _put(folder=notes, path="listed.md", body=b"# Listed\n")
    _set_folder(db_uri=factory_home.db_uri, project_id=project, folder=notes)
    first = library_folder.list_library_folder(db_uri=factory_home.db_uri, project_id=UUID(project), owner_user_id=OWNER)
    assert (first.listed, first.unlisted_files, first.skipped_files) == (1, 0, ())
    gone = _put(folder=notes, path="gone.md", body=b"# Gone\n")
    foldered = _put(folder=notes, path="foldered.md", body=b"# Now a folder\n")
    linked = _put(folder=notes, path="linked.md", body=b"# Now a link\n")
    _put(folder=notes, path="fresh.md", body=b"# Fresh\n")
    elsewhere = _put(folder=tmp_path / "elsewhere", path="target.md", body=b"# Target\n")

    def changed_after_the_walk(*, walk, **options):
        gone.unlink()
        foldered.unlink()
        foldered.mkdir()
        linked.unlink()
        linked.symlink_to(elsewhere)
        # Every file the walk found, the listed one too, as a listing that read the store before another listed it.
        return library_folder._NewFiles(files=list(walk.files), images_left_out=[])

    monkeypatch.setattr(library_folder, "_new_files", changed_after_the_walk)

    listed = library_folder.list_library_folder(
        db_uri=factory_home.db_uri, project_id=UUID(project), owner_user_id=OWNER,
    )

    assert (listed.listed, listed.unlisted_files, listed.skipped_files) == (4, 0, ())
    pages = _pages(db_uri=factory_home.db_uri, project_id=project)
    assert sorted(pages) == ["foldered.md", "fresh.md", "gone.md", "linked.md", "listed.md"]
    refusals = {}
    for path in ("foldered.md", "gone.md", "linked.md"):
        with pytest.raises(LibraryError) as refused:
            library.get_page(db_uri=factory_home.db_uri, owner_user_id=OWNER, page_id=pages[path].page_id)
        refusals[path] = refused.value.code
    assert refusals == {
        "foldered.md": "page_file_missing", "gone.md": "page_file_missing", "linked.md": "page_file_link",
    }
    assert library.get_page(db_uri=factory_home.db_uri, owner_user_id=OWNER, page_id=pages["fresh.md"].page_id).version == 1
    assert factory_home.rows(sql="SELECT COUNT(*) FROM page_versions") == [(1,)]


def test_a_write_that_refuses_a_file_names_it_by_the_refusal_s_reason(
    factory_home, factory_work_item_project, notes, monkeypatch,
):
    """The write's own checks refuse a path or title a page can't hold
    (``name``). The walk keeps such files from the write, so here the write
    refuses one itself; any other refusal still stops the listing."""
    project = factory_work_item_project
    for name in ("named.md", "fine.md"):
        _put(folder=notes, path=name, body=b"# Text\n")
    _set_folder(db_uri=factory_home.db_uri, project_id=project, folder=notes)
    list_file = library_folder.list_folder_file_in_transaction
    refusals = {"named.md": "invalid_argument"}

    def refusing(*, path, **options):
        if path in refusals:
            raise LibraryError(refusals[path])
        return list_file(path=path, **options)

    monkeypatch.setattr(library_folder, "list_folder_file_in_transaction", refusing)

    listed = library_folder.list_library_folder(db_uri=factory_home.db_uri, project_id=UUID(project), owner_user_id=OWNER)

    assert (listed.listed, listed.unlisted_files) == (1, 1)
    assert listed.skipped_files == (library_folder.SkippedFile(path="named.md", reason="name"),)
    _put(folder=notes, path="other.md", body=b"# Text\n")
    refusals["other.md"] = "not_your_page"
    with pytest.raises(LibraryError):
        library_folder.list_library_folder(db_uri=factory_home.db_uri, project_id=UUID(project), owner_user_id=OWNER)


def test_the_walk_names_a_path_no_page_holds_and_a_file_it_could_not_stat(notes, monkeypatch):
    for name in ("refused.md", "unstattable.md", "kept.md"):
        _put(folder=notes, path=name, body=b"# Text\n")
    lstat, page_location = library_folder.dir_lstat, library_folder.folder_page_location

    def unstattable(pinned, name):
        # A stat that fails, as a network volume's can.
        if name == "unstattable.md":
            raise OSError(errno.EIO, "I/O error")
        return lstat(pinned, name)

    def refusing(*, folder, path):
        if path == "refused.md":
            raise library.PageLocationError("a path no page holds")
        return page_location(folder=folder, path=path)

    monkeypatch.setattr(library_folder, "dir_lstat", unstattable)
    monkeypatch.setattr(library_folder, "folder_page_location", refusing)

    walk = library_folder.walk_library_folder(folder=notes)

    assert [file.path for file in walk.files] == ["kept.md"]
    kept = notes / "kept.md"
    assert walk.files[0].stamp == FileStamp.from_stat(info=kept.lstat())
    assert sorted(walk.skipped, key=lambda file: file.path) == [
        library_folder.SkippedFile(path="refused.md", reason="name"),
        library_folder.SkippedFile(path="unstattable.md", reason="unreadable"),
    ]


def test_an_answer_names_the_first_skipped_files_by_path_up_to_the_limit_and_counts_them_all(
    folder_api, factory_work_item_project, notes, monkeypatch,
):
    monkeypatch.setattr(library_folder, "LIBRARY_SKIPPED_FILES_LIMIT", 3)
    monkeypatch.setattr(library, "LIBRARY_MAX_BODY_BYTES", 16)
    for name in ("e.md", "b.md", "sub/a.md", "d.md", "c.md"):
        _put(folder=notes, path=name, body=b"# Over the limit\n")
    _put(folder=notes, path="kept.md", body=b"# Kept\n")

    saved = _save(folder_api, project_id=factory_work_item_project, folder=notes).json()

    assert (saved["listed"], saved["unlisted_files"]) == (1, 5)
    assert saved["skipped_files"] == [
        {"path": path, "reason": "too_large"} for path in ("b.md", "c.md", "d.md")
    ]


def test_a_skipped_name_that_is_not_utf8_on_disk_is_shown_with_replacement_characters():
    """A POSIX name that isn't valid UTF-8 comes from the folder's listing
    with lone surrogates, which no JSON answer can encode."""
    path = os.fsdecode(b"sub/caf\xe9.md")

    skipped = library_folder._skipped(path=path, reason="name")

    assert skipped.model_dump_json() == '{"path":"sub/caf\ufffd.md","reason":"name"}'


def test_a_saved_folder_that_is_gone_refuses_a_listing(folder_api, factory_home, factory_work_item_project, notes):
    assert _save(folder_api, project_id=factory_work_item_project, folder=notes).status_code == 200
    notes.rename(notes.with_name("moved"))

    response = _look(folder_api, project_id=factory_work_item_project)

    assert (response.status_code, response.json()) == (409, {"detail": {"error": "library_folder_not_found"}})
    assert folder_api.get(_path(project_id=factory_work_item_project)).json()["folder"] == _real(notes)


def test_look_for_new_files_on_a_folder_another_owner_saved_answers_not_found(
    folder_api, factory_home, factory_work_item_project, notes,
):
    _put(folder=notes, path="a.md", body=b"# A\n")
    _set_folder(db_uri=factory_home.db_uri, project_id=factory_work_item_project, folder=notes, owner="someone else")

    response = _look(folder_api, project_id=factory_work_item_project)

    assert (response.status_code, response.json()) == (404, {"detail": "not_found"})
    assert _pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project) == {}


# --- The refusals ------------------------------------------------------------


@pytest.fixture
def other_project(factory_home, tmp_path) -> SimpleNamespace:
    """A project the user made from a folder of their own, and one whose Library folder is their team's notes.
    The first lists a folder of drafts on a shelf, a checkout with no remote and a notes repository with its
    remote. Factory's agents work in the first two in place, and in worktrees of the third."""
    work = tmp_path / "work"
    (work / "docs").mkdir(parents=True)
    team = tmp_path / "team notes"
    (team / "sub").mkdir(parents=True)
    drafts = tmp_path / "shelf" / "drafts"
    (drafts / "inside").mkdir(parents=True)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    notes_repository = tmp_path / "notes repository"
    notes_repository.mkdir()
    worker = _add_project(db_uri=factory_home.db_uri, name="work", path=work)
    _list_in(db_uri=factory_home.db_uri, project_id=worker, resources=[
        _plain(id="drafts", path=drafts), _checkout(id="scratch", path=scratch),
        _checkout(id="notes", path=notes_repository, remote="https://github.com/example/notes.git"),
    ])
    library_owner = _add_project(db_uri=factory_home.db_uri, name="team", path=factory_home.home / "projects" / "team")
    _set_folder(db_uri=factory_home.db_uri, project_id=library_owner, folder=team)
    return SimpleNamespace(
        work=work, team=team, drafts=drafts, shelf=drafts.parent, scratch=scratch, notes_repository=notes_repository,
    )


def _clash(
    *, project_name: str, kind: LibraryFolderClashKind, this_project: bool = False, code: str = "library_folder_project_folder",
) -> dict[str, object]:
    """An overlap refusal's detail, less the folder it names, which each case's ``tmp_path`` sets
    (``_clash_folder``)."""
    return {"error": code, "project_name": project_name, "folder_kind": kind, "this_project": this_project}


REFUSALS = [
    ("missing", {"error": "library_folder_not_found"}),
    ("a-file", {"error": "library_folder_not_found"}),
    ("relative", {"error": "library_folder_not_found"}),
    ("empty", {"error": "library_folder_not_found"}),
    ("dot-dot", {"error": "library_folder_not_found"}),
    pytest.param("link", {"error": "library_folder_link"}, marks=POSIX_ONLY),
    ("cowork-home", {"error": "library_folder_data_folder"}),
    ("inside-cowork-home", {"error": "library_folder_data_folder"}),
    ("holds-cowork-home", {"error": "library_folder_data_folder"}),
    ("store-library", {"error": "library_folder_data_folder"}),
    ("worktrees", {"error": "library_folder_worktrees_folder"}),
    ("chosen-worktrees", {"error": "library_folder_worktrees_folder"}),
    ("holds-chosen-worktrees", {"error": "library_folder_worktrees_folder"}),
    ("project-chosen-worktrees", {"error": "library_folder_worktrees_folder"}),
    ("recorded-worktrees", {"error": "library_folder_worktrees_folder"}),
    ("another-stores-worktrees", {"error": "library_folder_worktrees_folder"}),
    ("another-stores-worktrees-folder", {"error": "library_folder_worktrees_folder"}),
    ("project-folder", _clash(project_name="work", kind="location")),
    ("inside-project-folder", _clash(project_name="work", kind="location")),
    ("holds-project-folder", _clash(project_name="work", kind="location")),
    ("listed-folder", _clash(project_name="work", kind="listed")),
    ("inside-listed-folder", _clash(project_name="work", kind="listed")),
    ("holds-listed-folder", _clash(project_name="work", kind="listed")),
    ("this-projects-listed-folder", _clash(project_name="alpha", kind="listed", this_project=True)),
    ("checkout-with-no-remote", _clash(project_name="work", kind="repository")),
    ("this-projects-checkout-with-no-remote", _clash(project_name="alpha", kind="repository", this_project=True)),
    ("another-projects-extra-folder", _clash(project_name="work", kind="extra")),
    ("library-folder", _clash(project_name="team", kind="library", code="library_folder_in_use")),
    ("inside-library-folder", _clash(project_name="team", kind="library", code="library_folder_in_use")),
    ("holds-library-folder", _clash(project_name="team", kind="library", code="library_folder_in_use")),
]


def _clash_folder(*, case: str, other: SimpleNamespace, tmp_path: Path) -> str:
    """The folder, as stored, that each overlap refusal case names."""
    folders = {
        "project-folder": other.work, "inside-project-folder": other.work,
        "holds-project-folder": tmp_path / "all" / "w" / "work", "this-projects-folder": tmp_path / "alpha work",
        "listed-folder": other.drafts, "inside-listed-folder": other.drafts, "holds-listed-folder": other.drafts,
        "this-projects-listed-folder": tmp_path / "alpha drafts", "checkout-with-no-remote": other.scratch,
        "this-projects-checkout-with-no-remote": tmp_path / "alpha scratch",
        "another-projects-extra-folder": tmp_path / "work prompts", "library-folder": other.team,
        "inside-library-folder": other.team, "holds-library-folder": tmp_path / "shared" / "x",
    }
    return str(folders[case])


def _picked(
    *, case: str, factory_home, project_id: str, other: SimpleNamespace, tmp_path: Path, monkeypatch,
) -> str:
    """The folder each refusal case picks."""
    home = factory_home.home
    if case == "missing":
        return str(tmp_path / "nowhere")
    if case == "a-file":
        return str(_put(folder=tmp_path, path="file.md", body=b"x"))
    if case == "relative":
        # A folder named so exists from the sidecar's working folder, so only
        # the check that the path is absolute refuses it.
        _put(folder=tmp_path / "cwd" / "notes", path="a.md", body=b"# A\n")
        monkeypatch.chdir(tmp_path / "cwd")
        return "notes"
    if case == "empty":
        return ""
    if case == "dot-dot":
        return str(other.work / ".." / "team notes")
    if case == "link":
        (tmp_path / "linked").symlink_to(other.work / "docs")
        return str(tmp_path / "linked")
    if case == "cowork-home":
        return str(home)
    if case == "inside-cowork-home":
        (home / "mine").mkdir()
        return str(home / "mine")
    if case == "holds-cowork-home":
        return str(tmp_path)
    if case == "store-library":
        (home / "library").mkdir(exist_ok=True)
        return str(home / "library")
    if case == "worktrees":
        (home / "factory" / "worktrees" / "s1").mkdir(parents=True)
        return str(home / "factory" / "worktrees" / "s1")
    if case in ("chosen-worktrees", "holds-chosen-worktrees", "project-chosen-worktrees"):
        # The folder chosen for new worktrees, by default or for this project.
        chosen = tmp_path / "chosen"
        (chosen / "_cowork-factory" / "workspaces" / "s1").mkdir(parents=True)
        project = UUID(project_id) if case == "project-chosen-worktrees" else None
        worktree_folder_settings.save_setting(db_uri=factory_home.db_uri, owner=OWNER, project=project, folder=str(chosen))
        return str(chosen if case == "holds-chosen-worktrees" else chosen / "_cowork-factory" / "workspaces" / "s1")
    if case == "recorded-worktrees":
        # A worktree an earlier setting placed, which no setting names now.
        earlier = tmp_path / "earlier" / "_cowork-factory"
        (earlier / "workspaces" / "s2").mkdir(parents=True)
        factory_home.execute(
            sql="INSERT INTO factory_worktrees (owner_user_id, session_id, position, kind, path, created_at, "
            "project_id, root_path) VALUES (?, 's2', 0, 'private_folder', ?, CURRENT_TIMESTAMP, ?, ?)",
            parameters=(OWNER, str(earlier / "workspaces" / "s2"), project_id, str(earlier)),
        )
        return str(earlier / "workspaces" / "s2")
    if case == "another-stores-worktrees":
        # A worktree another organization's store placed, which no row of this store names.
        (tmp_path / "org b" / "_Cowork-Factory" / "workspaces" / "s3").mkdir(parents=True)
        return str(tmp_path / "org b" / "_Cowork-Factory" / "workspaces" / "s3")
    if case == "another-stores-worktrees-folder":
        (tmp_path / "org b" / "_cowork-factory").mkdir(parents=True)
        return str(tmp_path / "org b" / "_cowork-factory")
    if case == "project-folder":
        return str(other.work)
    if case == "inside-project-folder":
        return str(other.work / "docs")
    if case == "holds-project-folder":
        (tmp_path / "all" / "w").mkdir(parents=True)
        with Session(db_session.get_engine(factory_home.db_uri)) as session:
            project = session.get(Project, UUID(_project_id_named(factory_home=factory_home, name="work")))
            project.path = str(tmp_path / "all" / "w" / "work")
            session.add(project)
            session.commit()
        return str(tmp_path / "all")
    if case in ("this-projects-listed-folder", "this-projects-checkout-with-no-remote"):
        mine = tmp_path / ("alpha drafts" if case == "this-projects-listed-folder" else "alpha scratch")
        mine.mkdir()
        resource = _plain(id="mine", path=mine) if case == "this-projects-listed-folder" else _checkout(id="mine", path=mine)
        _list_in(db_uri=factory_home.db_uri, project_id=project_id, resources=[resource])
        return str(mine)
    if case == "another-projects-extra-folder":
        prompts = tmp_path / "work prompts"
        prompts.mkdir()
        save_extra_folders(
            db_uri=factory_home.db_uri, project_id=UUID(_project_id_named(factory_home=factory_home, name="work")),
            write=ExtraFoldersWrite(folders=[str(prompts)]),
        )
        return str(prompts)
    if case == "listed-folder":
        return str(other.drafts)
    if case == "inside-listed-folder":
        return str(other.drafts / "inside")
    if case == "holds-listed-folder":
        return str(other.shelf)
    if case == "checkout-with-no-remote":
        return str(other.scratch)
    if case == "library-folder":
        return str(other.team)
    if case == "inside-library-folder":
        return str(other.team / "sub")
    assert case == "holds-library-folder"
    (tmp_path / "shared").mkdir()
    (tmp_path / "shared" / "x").mkdir()
    with write_transaction(db_uri=factory_home.db_uri) as session:
        row = session.exec(select(FactoryProjectLibraryFolder)).one()
        row.folder = str(tmp_path / "shared" / "x")
        session.add(row)
    return str(tmp_path / "shared")


def _project_id_named(*, factory_home, name: str) -> str:
    ((project_id,),) = factory_home.rows(sql="SELECT id FROM projects WHERE name = ?", parameters=(name,))
    # SQLite returns the ID as hex text, and PostgreSQL's uuid column returns a UUID.
    return str(UUID(str(project_id)))


@pytest.mark.parametrize(("case", "detail"), REFUSALS)
def test_each_refusal_names_itself_and_leaves_the_setting_as_it_was(
    folder_api, factory_home, factory_work_item_project, other_project, tmp_path, monkeypatch, case, detail,
):
    _store_page(db_uri=factory_home.db_uri, project_id=factory_work_item_project)
    picked = _picked(
        case=case, factory_home=factory_home, project_id=factory_work_item_project, other=other_project, tmp_path=tmp_path,
        monkeypatch=monkeypatch,
    )
    before = _tree(folder=tmp_path)

    response = _save(folder_api, project_id=factory_work_item_project, folder=picked)

    if "folder_kind" in detail:
        detail = {**detail, "folder": _clash_folder(case=case, other=other_project, tmp_path=tmp_path)}
    assert (response.status_code, response.json()) == (409, {"detail": detail})
    assert folder_api.get(_path(project_id=factory_work_item_project)).json()["folder"] is None
    assert _tree(folder=tmp_path) == before
    assert {page.file_origin for page in _pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project).values()} == {"cowork"}


def test_the_folder_that_held_only_removed_worktrees_is_saved(
    folder_api, factory_home, factory_work_item_project, tmp_path,
):
    """The worktrees default was once ~/Documents, so a worktree recorded ~/Documents/_cowork-factory as its root.
    Every such worktree is removed and the folder is gone, so Factory keeps no worktrees in ~/Documents now."""
    documents = tmp_path / "Documents"
    _put(folder=documents, path="plan.md", body=b"# Plan\n")
    factory_home.execute(
        sql="INSERT INTO factory_worktrees (owner_user_id, session_id, position, kind, path, created_at, removed_at, "
        "project_id, root_path) VALUES (?, 's1', 0, 'private_folder', ?, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP, ?, ?)",
        parameters=(OWNER, str(documents / "_cowork-factory" / "workspaces" / "s1"), factory_work_item_project,
                    str(documents / "_cowork-factory")),
    )

    response = _save(folder_api, project_id=factory_work_item_project, folder=documents)

    assert (response.status_code, response.json()["listed"]) == (200, 1)


@pytest.mark.parametrize("case", [
    "beside-project-folder", "beside-library-folder", "repository-docs", "beside-listed-folder",
    "checkout-with-a-remote",
])
def test_a_folder_beside_each_refused_one_is_saved_and_listed(
    folder_api, factory_home, factory_work_item_project, other_project, tmp_path, case,
):
    """The accepted half of the refusal table: a sibling of another project's
    folder, a sibling of another project's Library folder, the ``docs``
    folder of a git repository no project uses, a sibling of a folder
    another project lists, and a checkout another project names with its
    remote, since Factory's agents work in worktrees of it."""
    if case == "beside-project-folder":
        picked = tmp_path / "work notes"
    elif case == "beside-library-folder":
        picked = tmp_path / "team notes 2"
    elif case == "beside-listed-folder":
        picked = other_project.shelf / "drafts 2026"
    elif case == "checkout-with-a-remote":
        picked = other_project.notes_repository
    else:
        (tmp_path / "repo" / ".git").mkdir(parents=True)
        _put(folder=tmp_path / "repo" / ".git", path="HEAD.md", body=b"# Not a note\n")
        picked = tmp_path / "repo" / "docs"
    _put(folder=picked, path="plan.md", body=b"# Plan\n")

    response = _save(folder_api, project_id=factory_work_item_project, folder=picked)

    assert (response.status_code, response.json()["folder"], response.json()["listed"]) == (200, _real(picked), 1)
    pages = _pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project)
    assert {path: page.file_origin for path, page in pages.items()} == {"plan.md": "folder"}


# A second account's sidecar. Desktop main runs it on that account's own root,
# ``accounts/<id>`` in the shared home, and names the shared home, which holds
# the first account's stores and its original worktrees root, in
# ``COWORK_SHARED_HOME``.


def _an_agents_worktree_in(*, home: Path) -> Path:
    """An agent's worktree of a repository in the original worktrees root of the Cowork home ``home``."""
    worktree = home / "factory" / "worktrees" / "workspaces" / "s1" / "app"
    _put(folder=worktree, path="README.md", body=b"# App\n")
    _put(folder=worktree, path="docs/architecture.md", body=b"# Architecture\n")
    _put(folder=worktree, path=".git", body=b"gitdir: /elsewhere/.git/worktrees/app\n")
    return worktree


def _the_first_accounts_worktree(*, shared: Path) -> Path:
    """An agent's worktree of a repository in the first account's original worktrees root."""
    return _an_agents_worktree_in(home=shared)


def test_a_second_account_s_save_of_the_first_account_s_worktrees_root_lists_and_copies_nothing(
    folder_api, factory_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """Desktop main's layout: ``tmp_path`` stands for the shared home, ~/.cowork, and the store's home,
    ``tmp_path / "home"``, for the second account's root, ~/.cowork/accounts/<id>."""
    monkeypatch.setenv("COWORK_SHARED_HOME", str(tmp_path))
    _the_first_accounts_worktree(shared=tmp_path)
    page_id = _store_page(db_uri=factory_home.db_uri, project_id=factory_work_item_project)
    before = _tree(folder=tmp_path / "factory")

    response = _save(folder_api, project_id=factory_work_item_project, folder=tmp_path / "factory")

    assert (response.status_code, response.json()) == (409, {"detail": {"error": "library_folder_data_folder"}})
    assert folder_api.get(_path(project_id=factory_work_item_project)).json()["folder"] is None
    pages = _pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project)
    assert [(page.page_id, page.file_origin) for page in pages.values()] == [(page_id, "cowork")]
    assert _tree(folder=tmp_path / "factory") == before


@pytest.mark.parametrize("case", ["the-shared-home", "its-factory-folder", "a-worktree-in-it", "another-accounts-root"])
def test_a_second_account_s_save_of_a_folder_in_the_shared_home_is_refused_and_leaves_it_as_it_was(
    folder_api, factory_home, factory_work_item_project, tmp_path, monkeypatch, case,
):
    """``tmp_path / ".cowork"`` stands for the shared home, beside the store's home, so that only the shared
    home's own refusal can refuse the shared home itself."""
    shared = tmp_path / ".cowork"
    monkeypatch.setenv("COWORK_SHARED_HOME", str(shared))
    worktree = _the_first_accounts_worktree(shared=shared)
    _put(folder=shared / "accounts" / "other" / "library", path="plan.md", body=b"# Plan\n")
    picked = {
        "the-shared-home": shared,
        "its-factory-folder": shared / "factory",
        "a-worktree-in-it": worktree,
        "another-accounts-root": shared / "accounts" / "other",
    }[case]
    _store_page(db_uri=factory_home.db_uri, project_id=factory_work_item_project)
    before = _tree(folder=tmp_path)

    response = _save(folder_api, project_id=factory_work_item_project, folder=picked)

    assert (response.status_code, response.json()) == (409, {"detail": {"error": "library_folder_data_folder"}})
    assert folder_api.get(_path(project_id=factory_work_item_project)).json()["folder"] is None
    assert _tree(folder=tmp_path) == before
    assert {page.file_origin for page in _pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project).values()} == {"cowork"}


def test_a_second_account_s_save_of_a_folder_beside_the_shared_home_is_saved_and_listed(
    folder_api, factory_home, factory_work_item_project, notes, tmp_path, monkeypatch,
):
    """~/notes next to ~/.cowork."""
    monkeypatch.setenv("COWORK_SHARED_HOME", str(tmp_path / ".cowork"))
    _the_first_accounts_worktree(shared=tmp_path / ".cowork")
    _put(folder=notes, path="plan.md", body=b"# Plan\n")

    response = _save(folder_api, project_id=factory_work_item_project, folder=notes)

    assert (response.status_code, response.json()["folder"], response.json()["listed"]) == (200, _real(notes), 1)


# Cowork's data at the names every build gives it (``cowork_data_locations``),
# wherever this sidecar's own home is: each build's home in the person's home
# folder, the installers' provision folders and each build's Electron profile.


def _the_persons_home(*, user: Path, root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Make ``user`` the person's home folder, with the app-data folder of the platform the test runs on in it,
    and let ``root`` stand for the disk's root, whose /Library holds the installer's system provision folder.
    Answers the app-data folder."""
    user.mkdir(exist_ok=True)
    monkeypatch.setenv("HOME", str(user))
    monkeypatch.setenv("USERPROFILE", str(user))
    monkeypatch.setenv("APPDATA", str(user / "AppData" / "Roaming"))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.setattr(
        paths, "SYSTEM_PROVISION", root / "Library" / "Application Support" / "MindsHub Cowork" / ".provision",
    )
    get_app_settings.cache_clear()
    return electron_app_data(platform=sys.platform)


@pytest.mark.parametrize("build_home", BUILD_HOME_NAMES)
@pytest.mark.parametrize("account", ["default-account", "second-account"])
def test_a_save_of_another_build_s_agent_worktree_is_refused_and_changes_nothing(
    folder_api, factory_home, factory_work_item_project, tmp_path, monkeypatch, build_home, account,
):
    """A prod sidecar's Save of ~/.cowork-preview/factory/worktrees/workspaces/s1/app, the Preview build's agent
    worktree, and the same for each build's home. The store's home, ``tmp_path / "home"``, stands for this
    sidecar's own home, so ~/.cowork is another build's home here too. A second account's sidecar, whose shared
    home is ~/.cowork, refuses them as well."""
    user = tmp_path / "user"
    _the_persons_home(user=user, root=tmp_path / "root", monkeypatch=monkeypatch)
    if account == "second-account":
        monkeypatch.setenv("COWORK_SHARED_HOME", str(user / ".cowork"))
    worktree = _an_agents_worktree_in(home=user / build_home)
    page_id = _store_page(db_uri=factory_home.db_uri, project_id=factory_work_item_project)
    before = _tree(folder=tmp_path)

    response = _save(folder_api, project_id=factory_work_item_project, folder=worktree)

    assert (response.status_code, response.json()) == (409, {"detail": {"error": "library_folder_data_folder"}})
    assert folder_api.get(_path(project_id=factory_work_item_project)).json()["folder"] is None
    pages = _pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project)
    assert [(page.page_id, page.file_origin) for page in pages.values()] == [(page_id, "cowork")]
    assert _tree(folder=tmp_path) == before


@pytest.mark.parametrize("case", [
    "a-builds-home",
    "a-builds-worktrees-root",
    "the-installers-provision-folder",
    "prods-electron-profile",
    "a-builds-electron-profile",
    "the-app-data-folder-that-holds-them",
])
def test_a_save_of_cowork_s_data_at_a_build_s_name_is_refused_and_changes_nothing(
    folder_api, factory_home, factory_work_item_project, tmp_path, monkeypatch, case,
):
    """Each holds a Markdown file the Save would otherwise list. The app-data folder is the platform's:
    ~/Library/Application Support on macOS."""
    user = tmp_path / "user"
    app_data = _the_persons_home(user=user, root=tmp_path / "root", monkeypatch=monkeypatch)
    picked = {
        "a-builds-home": user / ".cowork-stable",
        "a-builds-worktrees-root": user / ".cowork-preview" / "factory" / "worktrees",
        "the-installers-provision-folder": user / ".cowork-provision",
        "prods-electron-profile": app_data / "anton",
        "a-builds-electron-profile": app_data / "MindsHub Cowork (Preview)",
        "the-app-data-folder-that-holds-them": app_data,
    }[case]
    _a_save_of_cowork_s_data_is_refused_and_changes_nothing(
        folder_api, factory_home=factory_home, project_id=factory_work_item_project, tmp_path=tmp_path, picked=picked,
    )


@pytest.mark.skipif(sys.platform != "darwin", reason="the pkg's system provision folder is macOS only")
@pytest.mark.parametrize("case", ["the-installers-system-provision-folder", "the-system-library-that-holds-it"])
def test_a_save_of_the_pkg_s_system_provision_folder_is_refused_and_changes_nothing(
    folder_api, factory_home, factory_work_item_project, tmp_path, monkeypatch, case,
):
    """Only a macOS pkg stages server credentials in /Library for every account (``paths.SYSTEM_PROVISION``).
    ``tmp_path / "root" / "Library"`` stands for /Library, which holds that folder."""
    root = tmp_path / "root"
    _the_persons_home(user=tmp_path / "user", root=root, monkeypatch=monkeypatch)
    picked = {
        "the-installers-system-provision-folder": paths.SYSTEM_PROVISION,
        "the-system-library-that-holds-it": root / "Library",
    }[case]
    _a_save_of_cowork_s_data_is_refused_and_changes_nothing(
        folder_api, factory_home=factory_home, project_id=factory_work_item_project, tmp_path=tmp_path, picked=picked,
    )


@pytest.mark.parametrize("holds", [STORE_DATABASE, ORGS_FOLDER, ACCOUNTS_FOLDER])
@pytest.mark.parametrize("picked", ["the-dev-home", "notes-inside-it"])
def test_a_save_of_a_build_from_sources_home_is_refused_by_what_it_holds(
    folder_api, factory_home, factory_work_item_project, tmp_path, monkeypatch, holds, picked,
):
    """``make dev`` runs the factory from source with ``COWORK_DEV_HOME=~/.cowork-factory``, a name no build gives
    its home, beside the installed app. Once a sidecar ran there it holds a store, the folder of its organizations'
    stores or the folder of the other accounts' roots, and that makes it Cowork's data."""
    user = tmp_path / "user"
    _the_persons_home(user=user, root=tmp_path / "root", monkeypatch=monkeypatch)
    dev_home = user / ".cowork-factory"
    dev_home.mkdir()
    if holds == STORE_DATABASE:
        (dev_home / holds).write_bytes(b"")
    else:
        (dev_home / holds).mkdir()
    _a_save_of_cowork_s_data_is_refused_and_changes_nothing(
        folder_api, factory_home=factory_home, project_id=factory_work_item_project, tmp_path=tmp_path,
        picked=dev_home if picked == "the-dev-home" else dev_home / "notes",
    )


def _a_save_of_cowork_s_data_is_refused_and_changes_nothing(
    folder_api: TestClient, *, factory_home: FactoryHome, project_id: str, tmp_path: Path, picked: Path,
) -> None:
    """A Save of ``picked``, which holds a Markdown file the Save would otherwise list, answers
    ``library_folder_data_folder`` and changes no setting, page or file."""
    _put(folder=picked, path="notes.md", body=b"# Notes\n")
    page_id = _store_page(db_uri=factory_home.db_uri, project_id=project_id)
    before = _tree(folder=tmp_path)

    response = _save(folder_api, project_id=project_id, folder=picked)

    assert (response.status_code, response.json()) == (409, {"detail": {"error": "library_folder_data_folder"}})
    assert folder_api.get(_path(project_id=project_id)).json()["folder"] is None
    pages = _pages(db_uri=factory_home.db_uri, project_id=project_id)
    assert [(page.page_id, page.file_origin) for page in pages.values()] == [(page_id, "cowork")]
    assert _tree(folder=tmp_path) == before


@pytest.mark.parametrize("case", ["a-folder-named-like-a-build-home", "a-notes-repository-in-projects", "an-icloud-vault"])
def test_a_save_of_a_person_s_folder_beside_cowork_s_data_is_saved_and_listed(
    folder_api, factory_home, factory_work_item_project, tmp_path, monkeypatch, case,
):
    """~/.cowork-notes, ~/Projects/notes and an Obsidian vault in iCloud Drive, beside ~/Library/Application
    Support on macOS, with every build's data on disk next to them. Only Cowork's data by its exact name counts, or a
    ``.cowork*`` folder that holds a store, and ~/.cowork-notes holds only the person's notes."""
    user = tmp_path / "user"
    _the_persons_home(user=user, root=tmp_path / "root", monkeypatch=monkeypatch)
    for location in paths.cowork_data_locations(platform=sys.platform):
        location.mkdir(parents=True, exist_ok=True)
    _an_agents_worktree_in(home=user / ".cowork-preview")
    picked = {
        "a-folder-named-like-a-build-home": user / ".cowork-notes",
        "a-notes-repository-in-projects": user / "Projects" / "notes",
        "an-icloud-vault": user / "Library" / "Mobile Documents" / "iCloud~md~obsidian" / "Documents" / "Vault",
    }[case]
    _put(folder=picked, path="plan.md", body=b"# Plan\n")

    response = _save(folder_api, project_id=factory_work_item_project, folder=picked)

    assert (response.status_code, response.json()["folder"], response.json()["listed"]) == (200, _real(picked), 1)


@POSIX_ONLY
def test_a_saved_folder_now_a_link_refuses_a_listing_and_lists_nothing_from_its_target(
    folder_api, factory_home, factory_work_item_project, notes, tmp_path,
):
    assert _save(folder_api, project_id=factory_work_item_project, folder=notes).status_code == 200
    elsewhere = tmp_path / "elsewhere"
    _put(folder=elsewhere, path="planted.md", body=b"# Planted\n")
    notes.rename(tmp_path / "moved")
    notes.symlink_to(elsewhere)

    response = _look(folder_api, project_id=factory_work_item_project)

    assert (response.status_code, response.json()) == (409, {"detail": {"error": "library_folder_link"}})
    assert _pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project) == {}


def test_a_project_with_a_folder_refuses_another(folder_api, factory_home, factory_work_item_project, notes, tmp_path):
    """Another folder, one inside the saved folder too, is refused: the
    saved folder is compared for equality, not for overlap."""
    assert _save(folder_api, project_id=factory_work_item_project, folder=notes).status_code == 200
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (notes / "inside").mkdir()

    for folder in (elsewhere, notes / "inside"):
        response = _save(folder_api, project_id=factory_work_item_project, folder=folder)
        assert (response.status_code, response.json()) == (409, {"detail": {"error": "library_folder_already_set"}})
    assert folder_api.get(_path(project_id=factory_work_item_project)).json()["folder"] == _real(notes)


@pytest.mark.parametrize("pick", [
    "a-folder-that-is-gone", "an-empty-path", "a-relative-path", "a-path-with-a-nul", "a-path-through-dot-dot",
    "a-file", pytest.param("a-link-to-another-folder", marks=POSIX_ONLY),
])
def test_a_project_with_a_folder_refuses_any_other_pick_before_it_checks_the_pick(
    folder_api, factory_home, factory_work_item_project, notes, tmp_path, monkeypatch, pick,
):
    """The window offers a pick only while no folder is saved, so only a stale window or a direct call sends one
    to a project that has its folder. Whatever the pick is, the Save answers ``library_folder_already_set``, which
    the window answers by reading the setting again, rather than a refusal of the pick that tells the person to
    pick another folder, whose next pick would answer ``library_folder_already_set`` anyway."""
    project = factory_work_item_project
    assert _save(folder_api, project_id=project, folder=notes).status_code == 200
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    if pick == "a-folder-that-is-gone":
        picked = str(tmp_path / "gone")
    elif pick == "an-empty-path":
        picked = ""
    elif pick == "a-relative-path":
        # The relative path opens the saved folder from the sidecar's working folder.
        monkeypatch.chdir(tmp_path)
        picked = notes.name
    elif pick == "a-path-with-a-nul":
        picked = f"{notes}\0"
    elif pick == "a-path-through-dot-dot":
        # The path opens the saved folder, but a pick never names a folder through ``..``.
        picked = str(notes / ".." / notes.name)
    elif pick == "a-file":
        picked = str(_put(folder=tmp_path, path="a note.md", body=b"# A note\n"))
    else:
        (tmp_path / "linked").symlink_to(elsewhere, target_is_directory=True)
        picked = str(tmp_path / "linked")

    response = _save(folder_api, project_id=project, folder=picked)

    assert (response.status_code, response.json()) == (409, {"detail": {"error": "library_folder_already_set"}})
    assert folder_api.get(_path(project_id=project)).json()["folder"] == _real(notes)


def _saved_once(
    *, folder_api, factory_home, project_id: str, notes: Path,
) -> tuple[dict, dict[str, bytes | None], set[str]]:
    """Save ``notes`` with an earlier page to copy and a note to list, then
    add a note only a listing would list. Answers the setting as GET reads
    it, the folder's tree and the project's page paths after the Save."""
    _store_page(db_uri=factory_home.db_uri, project_id=project_id, body=b"# Finding\n")
    _put(folder=notes, path="mine.md", body=b"# Mine\n")
    first = _save(folder_api, project_id=project_id, folder=notes)
    assert (first.status_code, first.json()["listed"]) == (200, 1)
    _put(folder=notes, path="inbox/new idea.md", body=b"# New idea\n")
    setting = folder_api.get(_path(project_id=project_id)).json()
    return setting, _tree(folder=notes), set(_pages(db_uri=factory_home.db_uri, project_id=project_id))


#: The events a Save that copies or lists logs, which a Save of the saved folder never does.
_SAVE_WORK_EVENTS = ("factory_library_folder_saved", "factory_library_folder_listed")


@pytest.mark.parametrize("spelling", [
    "as-saved", "with-a-trailing-slash", pytest.param("through-a-linked-parent", marks=POSIX_ONLY),
    pytest.param("through-a-link-to-it", marks=POSIX_ONLY),
])
def test_a_save_of_the_folder_the_project_has_answers_the_setting_and_does_nothing_else(
    folder_api, factory_home, factory_work_item_project, notes, tmp_path, caplog, spelling,
):
    """The window sends the Save of the project's own folder again, as a
    second click does. The Save answers 200 with the setting, as GET reads
    it, and ``listed`` 0: it copies no earlier page, lists no new note,
    and keeps ``saved_at`` and ``listed_at``."""
    project = factory_work_item_project
    setting, tree, pages = _saved_once(folder_api=folder_api, factory_home=factory_home, project_id=project, notes=notes)
    if spelling == "with-a-trailing-slash":
        picked: Path | str = f"{notes}/"
    elif spelling == "through-a-linked-parent":
        (tmp_path / "linked").symlink_to(tmp_path, target_is_directory=True)
        picked = tmp_path / "linked" / notes.name
    elif spelling == "through-a-link-to-it":
        # The Save compares the pick with the saved folder before it checks the pick, so a link to the saved
        # folder names it, and the Save changes nothing.
        (tmp_path / "linked").symlink_to(notes, target_is_directory=True)
        picked = tmp_path / "linked"
    else:
        picked = notes

    with caplog.at_level(logging.INFO, logger=library_folder.__name__):
        response = _save(folder_api, project_id=project, folder=picked)

    assert (response.status_code, response.json()) == (200, {**setting, **NOTHING_LISTED})
    assert folder_api.get(_path(project_id=project)).json() == setting
    assert _tree(folder=notes) == tree
    assert set(_pages(db_uri=factory_home.db_uri, project_id=project)) == pages
    assert [record for record in caplog.records if getattr(record, "event", None) in _SAVE_WORK_EVENTS] == []


@pytest.mark.skipif(sys.platform != "darwin", reason="APFS opens a name in another case or Unicode normalization")
def test_a_save_of_the_folder_the_project_has_spelled_another_way_on_apfs_answers_the_setting(
    folder_api, factory_home, factory_work_item_project, tmp_path,
):
    """The Save keeps the picked folder's own name as the user spelled it,
    so the saved folder and a Save of it in another case, or in NFD, differ
    as strings. APFS opens them as one folder (``same_folder``), as the
    overlaps compare folders, so the Save answers the setting."""
    project = factory_work_item_project
    notes = tmp_path / unicodedata.normalize("NFC", "Équipe notes")
    notes.mkdir()
    setting, tree, pages = _saved_once(folder_api=folder_api, factory_home=factory_home, project_id=project, notes=notes)

    for name in ("ÉQUIPE NOTES", unicodedata.normalize("NFD", "Équipe notes")):
        picked = tmp_path / name
        assert str(picked) != setting["folder"] and picked.is_dir()
        response = _save(folder_api, project_id=project, folder=picked)
        assert (response.status_code, response.json()) == (200, {**setting, **NOTHING_LISTED})
    assert folder_api.get(_path(project_id=project)).json() == setting
    assert _tree(folder=notes) == tree
    assert set(_pages(db_uri=factory_home.db_uri, project_id=project)) == pages


def test_a_save_that_finds_the_same_folder_saved_meanwhile_answers_that_setting(
    folder_api, factory_home, factory_work_item_project, notes, monkeypatch,
):
    """Two Saves of one folder, as a double click sends them: the first
    one's write lands while the second walks the folder with no lock held.
    Under the writer lock the second finds the same folder saved and answers
    that setting, rather than ``library_folder_already_set``."""
    project = factory_work_item_project
    _put(folder=notes, path="mine.md", body=b"# Mine\n")
    walk = library_folder.walk_library_folder

    def first_save_lands(*, folder: Path, found=None):
        found = walk(folder=folder, found=found)
        _set_folder(db_uri=factory_home.db_uri, project_id=project, folder=Path(_real(notes)))
        return found

    monkeypatch.setattr(library_folder, "walk_library_folder", first_save_lands)

    response = _save(folder_api, project_id=project, folder=notes)

    setting = folder_api.get(_path(project_id=project)).json()
    assert setting["folder"] == _real(notes)
    assert (response.status_code, response.json()) == (200, {**setting, **NOTHING_LISTED})
    assert _pages(db_uri=factory_home.db_uri, project_id=project) == {}


def test_a_folder_that_holds_a_different_file_at_an_earlier_pages_path_is_refused(
    folder_api, factory_home, factory_work_item_project, notes,
):
    page_id = _store_page(db_uri=factory_home.db_uri, project_id=factory_work_item_project, body=b"# Cowork's\n")
    path = _row(db_uri=factory_home.db_uri, page_id=page_id).path
    _put(folder=notes, path=path, body=b"the user's own words")
    _put(folder=notes, path="mine.md", body=b"# Mine\n")
    before = _tree(folder=notes)

    response = _save(folder_api, project_id=factory_work_item_project, folder=notes)

    assert (response.status_code, response.json()) == (
        409, {"detail": {"error": "library_folder_file_exists", "path": path}},
    )
    assert _tree(folder=notes) == before
    assert folder_api.get(_path(project_id=factory_work_item_project)).json()["folder"] is None
    assert sorted(_pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project)) == [path]


def test_the_same_save_again_after_its_copy_was_cut_short_and_the_page_changed_saves_the_head(
    folder_api, factory_home, factory_work_item_project, notes,
):
    """A Save whose copy wrote a page's file and then stopped before its commit, by a crash, a quit or a failed
    commit, left the page's head of its day in the folder. The page then gets a new version, and the person tries
    the same Save again: it saves the folder, and the page's file holds the head."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    page_id = _store_page(db_uri=db_uri, project_id=project, body=b"# v1\n")
    path = _row(db_uri=db_uri, page_id=page_id).path
    _put(folder=notes, path=path, body=b"# v1\n")
    _save_page(db_uri=db_uri, page_id=page_id, body=b"# v2\n")

    response = _save(folder_api, project_id=project, folder=notes)

    assert (response.status_code, response.json()["folder"]) == (200, _real(notes))
    assert (notes / path).read_bytes() == b"# v2\n"
    assert sorted(_pages(db_uri=db_uri, project_id=project)) == [path]


def test_a_save_copies_the_earlier_pages_and_does_not_list_them_again(
    folder_api, factory_home, factory_work_item_project, notes,
):
    page_id = _store_page(db_uri=factory_home.db_uri, project_id=factory_work_item_project, body=b"# Finding\n")
    path = _row(db_uri=factory_home.db_uri, page_id=page_id).path
    _put(folder=notes, path="mine.md", body=b"# Mine\n")

    answer = _save(folder_api, project_id=factory_work_item_project, folder=notes).json()

    assert answer["listed"] == 1
    assert (notes / path).read_bytes() == b"# Finding\n"
    pages = _pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project)
    assert {path: page.file_origin for path, page in pages.items()} == {path: "cowork", "mine.md": "folder"}


@POSIX_ONLY
def test_a_folder_whose_parent_is_a_link_is_saved_by_its_real_parent(
    folder_api, factory_home, factory_work_item_project, tmp_path,
):
    real = tmp_path / "real parent"
    _put(folder=real / "notes", path="a.md", body=b"# A\n")
    (tmp_path / "linked parent").symlink_to(real)

    response = _save(folder_api, project_id=factory_work_item_project, folder=tmp_path / "linked parent" / "notes")

    assert (response.status_code, response.json()["listed"]) == (200, 1)
    assert response.json()["folder"] == str(Path(os.path.realpath(real)) / "notes")


def test_folder_keys_compare_case_and_normalization_as_apfs_does(tmp_path):
    """Folders that don't exist yet compare by their keys alone, as APFS opens names by default."""
    base = tmp_path / "keys"
    nfc, nfd = unicodedata.normalize("NFC", "Résumé"), unicodedata.normalize("NFD", "Résumé")
    assert real_folder(folder=base / "Notes" / nfc).key == real_folder(folder=base / "notes" / nfd).key
    assert real_folders_overlap(left=real_folder(folder=base / "Notes"), right=real_folder(folder=base / "NOTES" / "x"))
    assert real_folders_overlap(left=real_folder(folder=base / "notes" / "x"), right=real_folder(folder=base / "Notes"))
    assert not real_folders_overlap(left=real_folder(folder=base / "notes"), right=real_folder(folder=base / "notes2"))
    assert not real_folders_overlap(left=real_folder(folder=base / "a" / "notes"), right=real_folder(folder=base / "b" / "notes"))


@pytest.mark.parametrize(("case", "refused"), [
    pytest.param("another-organizations-store", True, id="another-organizations-store"),
    pytest.param("database-folder", True, id="database-folder"),
    pytest.param("store-library", True, id="store-library"),
    pytest.param("coding-store", True, id="coding-store"),
    pytest.param("anton", True, id="anton"),
    pytest.param("own-notes", False, id="own-notes"),
])
def test_each_part_of_cowork_s_data_folder_refuses_on_its_own(tmp_path, monkeypatch, case, refused):
    """Each case sets the stores apart so that exactly one part of Cowork's
    data folder overlaps the picked folder. In desktop main's organization
    layout, every store but the account root's sits at ``orgs/<id>`` in the
    Cowork home, and only the home covers another organization's store."""
    home = tmp_path / "home"
    database = home / "orgs" / "A" / "cowork.db"
    monkeypatch.setenv("COWORK_HOME", str(home))
    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    monkeypatch.setenv("COWORK_LIBRARY_DIR", str(home / "orgs" / "A" / "library"))
    picked = {
        "another-organizations-store": home / "orgs" / "B",
        "database-folder": tmp_path / "data" / "notes",
        "store-library": tmp_path / "library" / "notes",
        "coding-store": tmp_path / "code" / "notes",
        "anton": tmp_path / "user" / ".anton" / "notes",
        "own-notes": tmp_path / "notes",
    }[case]
    if case == "database-folder":
        database = tmp_path / "data" / "cowork.db"
    if case == "store-library":
        monkeypatch.setenv("COWORK_LIBRARY_DIR", str(tmp_path / "library"))
    if case == "coding-store":
        monkeypatch.setenv("COWORK_CODING_DIR", str(tmp_path / "code"))
    db_uri = f"sqlite:///{database}"
    monkeypatch.setenv("DATABASE_URI", db_uri)
    get_app_settings.cache_clear()
    try:
        data = library_folder._data_folders(db_uri=db_uri)
    finally:
        get_app_settings.cache_clear()

    overlapping = [folder for folder in data if real_folders_overlap(
        left=real_folder(folder=picked), right=real_folder(folder=folder),
    )]
    assert len(overlapping) == (1 if refused else 0), overlapping


@pytest.mark.parametrize(("shared", "refused"), [
    pytest.param(None, False, id="unset"),
    pytest.param("", False, id="empty"),
    pytest.param("Clients", True, id="named"),
])
def test_only_desktop_main_s_variable_makes_the_shared_home_cowork_s_data(tmp_path, monkeypatch, shared, refused):
    """A ``COWORK_HOME`` set by hand inside a folder named ``accounts`` leaves
    the folder above it the person's own until ``COWORK_SHARED_HOME`` names
    it, so the shared home is never taken from the path's shape."""
    clients = tmp_path / "Clients"
    home = clients / "accounts" / "a1"
    database = home / "cowork.db"
    monkeypatch.setenv("COWORK_HOME", str(home))
    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    monkeypatch.setenv("COWORK_LIBRARY_DIR", str(home / "library"))
    if shared is None:
        monkeypatch.delenv("COWORK_SHARED_HOME", raising=False)
    else:
        monkeypatch.setenv("COWORK_SHARED_HOME", str(tmp_path / shared) if shared else "")
    db_uri = f"sqlite:///{database}"
    monkeypatch.setenv("DATABASE_URI", db_uri)
    get_app_settings.cache_clear()
    try:
        data = library_folder._data_folders(db_uri=db_uri)
    finally:
        get_app_settings.cache_clear()

    overlapping = [folder for folder in data if real_folders_overlap(
        left=real_folder(folder=clients / "notes"), right=real_folder(folder=folder),
    )]
    assert overlapping == ([clients] if refused else []), overlapping


@POSIX_ONLY
def test_a_save_checks_the_overlaps_again_under_the_writer_lock(
    folder_api, factory_home, factory_work_item_project, notes, monkeypatch,
):
    """Another project's Save of the same folder that lands between this
    Save's walk and its write refuses this one."""
    beta = _add_project(db_uri=factory_home.db_uri, name="beta", path=factory_home.home / "projects" / "beta")
    walk = library_folder.walk_library_folder

    def saved_meanwhile(*, folder, found=None):
        found = walk(folder=folder, found=found)
        _set_folder(db_uri=factory_home.db_uri, project_id=beta, folder=Path(_real(notes)))
        return found

    monkeypatch.setattr(library_folder, "walk_library_folder", saved_meanwhile)

    response = _save(folder_api, project_id=factory_work_item_project, folder=notes)

    assert (response.status_code, response.json()) == (
        409, {"detail": {
            "error": "library_folder_in_use", "project_name": "beta", "folder": _real(notes), "folder_kind": "library",
            "this_project": False,
        }},
    )
    assert folder_api.get(_path(project_id=factory_work_item_project)).json()["folder"] is None


@POSIX_ONLY
def test_a_parent_swapped_for_a_link_after_the_walk_is_refused_and_the_link_s_folder_gets_nothing(
    folder_api, factory_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """The copy opens the folder's parent following links, so a parent swapped
    for a link between the walk and the write would send the earlier pages'
    copies, and the write check's file, wherever the link points."""
    _store_page(db_uri=factory_home.db_uri, project_id=factory_work_item_project, body=b"# Earlier\n")
    parent = tmp_path / "parent"
    (parent / "notes").mkdir(parents=True)
    other = tmp_path / "other parent"
    _put(folder=other / "notes", path="theirs.md", body=b"# Theirs\n")
    before = _tree(folder=other)
    walk = library_folder.walk_library_folder

    def swapped_after_the_walk(*, folder, found=None):
        found = walk(folder=folder, found=found)
        parent.rename(tmp_path / "moved parent")
        parent.symlink_to(other)
        return found

    monkeypatch.setattr(library_folder, "walk_library_folder", swapped_after_the_walk)

    response = _save(folder_api, project_id=factory_work_item_project, folder=parent / "notes")

    assert (response.status_code, response.json()) == (409, {"detail": {"error": "library_folder_not_found"}})
    assert _tree(folder=other) == before
    assert folder_api.get(_path(project_id=factory_work_item_project)).json()["folder"] is None


# --- What Cowork may read and write ------------------------------------------


@PERMISSION_BITS
@pytest.mark.parametrize("locked", ["folder", "parent"])
def test_a_folder_the_sidecar_may_not_read_is_refused_and_leaves_the_setting_as_it_was(
    folder_api, factory_home, factory_work_item_project, tmp_path, locked,
):
    folder = tmp_path / "locked parent" / "notes"
    _put(folder=folder, path="a.md", body=b"# A\n")
    # A folder no one may open, or a parent no one may search for the folder.
    target, mode = (folder, 0o000) if locked == "folder" else (folder.parent, 0o600)
    target.chmod(mode)
    try:
        response = _save(folder_api, project_id=factory_work_item_project, folder=folder)
    finally:
        target.chmod(0o755)

    assert (response.status_code, response.json()) == (409, {"detail": {"error": "library_folder_unreadable"}})
    assert folder_api.get(_path(project_id=factory_work_item_project)).json()["folder"] is None
    assert _pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project) == {}


def test_a_folder_macos_privacy_protection_keeps_from_the_sidecar_is_refused_on_save_and_on_look(
    folder_api, factory_home, factory_work_item_project, notes, monkeypatch,
):
    """macOS answers EPERM for a folder such as ~/Documents until the user
    grants Cowork access, on any read of it."""
    _put(folder=notes, path="a.md", body=b"# A\n")
    other = _add_project(db_uri=factory_home.db_uri, name="beta", path=factory_home.home / "projects" / "beta")
    assert _save(folder_api, project_id=other, folder=notes).status_code == 200

    def not_permitted(_pinned):
        raise PermissionError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(library_folder, "dir_scandir", not_permitted)
    look = _look(folder_api, project_id=other)
    elsewhere = notes.with_name("elsewhere")
    elsewhere.mkdir()
    save = _save(folder_api, project_id=factory_work_item_project, folder=elsewhere)

    for response in (look, save):
        assert (response.status_code, response.json()) == (409, {"detail": {"error": "library_folder_unreadable"}})
    assert folder_api.get(_path(project_id=factory_work_item_project)).json()["folder"] is None
    assert folder_api.get(_path(project_id=other)).json()["folder"] == _real(notes)
    assert sorted(_pages(db_uri=factory_home.db_uri, project_id=other)) == ["a.md"]


@PERMISSION_BITS
def test_a_saved_folder_the_sidecar_may_no_longer_read_refuses_a_listing(
    folder_api, factory_home, factory_work_item_project, notes,
):
    _put(folder=notes, path="a.md", body=b"# A\n")
    assert _save(folder_api, project_id=factory_work_item_project, folder=notes).status_code == 200
    _put(folder=notes, path="b.md", body=b"# B\n")
    notes.chmod(0o000)
    try:
        response = _look(folder_api, project_id=factory_work_item_project)
    finally:
        notes.chmod(0o755)

    assert (response.status_code, response.json()) == (409, {"detail": {"error": "library_folder_unreadable"}})
    assert sorted(_pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project)) == ["a.md"]


@pytest.mark.parametrize(("failure", "reason", "error_class"), [
    pytest.param(
        library_folder.LibraryFolderError(code="library_folder_unreadable"), "library_folder_unreadable",
        "LibraryFolderError", id="a-refusal",
    ),
    pytest.param(OSError(errno.EIO, os.strerror(errno.EIO)), None, "OSError", id="an-error-no-refusal-names"),
])
def test_a_save_whose_listing_fails_still_answers_the_saved_folder(
    folder_api, factory_home, factory_work_item_project, notes, monkeypatch, caplog, failure, reason, error_class,
):
    """The Save's write committed before its listing, so a listing that fails,
    with a refusal or with an error no refusal names, leaves the folder saved
    and ends the Save's run failed with its refusal and nothing listed, and
    "Look for new files" lists it again. The Save's
    listing takes the Save's own walk, so the failure comes after it, where
    the listing reads what the store holds."""
    _put(folder=notes, path="a.md", body=b"# A\n")
    known = library_folder._known
    calls = []

    def failing_in_the_saves_listing(**options):
        calls.append(options)
        if len(calls) == 1:
            raise failure
        return known(**options)

    monkeypatch.setattr(library_folder, "_known", failing_in_the_saves_listing)

    with caplog.at_level(logging.WARNING, logger=library_folder.__name__):
        response = _save(folder_api, project_id=factory_work_item_project, folder=notes)

    assert response.status_code == 200, response.text
    assert (response.json()["folder"], response.json()["listed_at"]) == (_real(notes), None)
    assert {name: response.json()[name] for name in NOTHING_LISTED} == NOTHING_LISTED
    assert _pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project) == {}
    [record] = [r for r in caplog.records if getattr(r, "event", None) == "factory_library_folder_list_after_save"]
    assert (record.reason, record.error_class) == (reason, error_class)
    run = folder_api.get(_path(project_id=factory_work_item_project)).json()["run"]
    assert (run["kind"], run["phase"], run["failed_in"], run["reason"], run["listed"]) == (
        "save", "failed", "listing", reason, 0,
    )
    look = _look(folder_api, project_id=factory_work_item_project)
    assert (look.status_code, look.json()["listed"]) == (200, 1)
    assert sorted(_pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project)) == ["a.md"]


class _FailingNotifier:
    """A notifier whose wake of the windows fails."""

    def publish_state_change(self) -> None:
        raise RuntimeError("the windows' stream is gone")


@pytest.mark.parametrize("failing", [
    "a-batch-on-a-full-disk", "a-batch-past-the-busy-timeout", "the-watch-s-refresh", "the-windows-wake",
])
def test_a_save_whose_work_after_its_commit_fails_still_answers_the_saved_folder(
    folder_api, factory_home, factory_work_item_project, notes, monkeypatch, caplog, failing,
):
    """The Save's write commits before its listing, and the listing writes its pages in writes of their own. A
    batch's commit that SQLite refuses, on a full disk or while another process holds the writer past the busy
    timeout, or a refresh of the watch or a wake of the windows that fails, leaves the folder saved, ends the Save's
    run failed with no refusal and nothing listed, rather than a 500 that the window reads as a failed Save, and
    "Look for new files" lists it again."""
    _put(folder=notes, path="a.md", body=b"# A\n")
    batch = library_folder._list_batch

    def then_its_commit_fails(*, session, **options):
        batch(session=session, **options)

        def refused(_session):
            reason = "database or disk is full" if failing == "a-batch-on-a-full-disk" else "database is locked"
            raise OperationalError("COMMIT", {}, sqlite3.OperationalError(reason))

        event.listen(session, "before_commit", refused)

    def the_refresh_fails(*, db_uri, path=None):
        raise RuntimeError("the watcher's registry is gone")

    with monkeypatch.context() as patch:
        if failing == "the-watch-s-refresh":
            patch.setattr(library_folder, "refresh_watch_targets", the_refresh_fails)
        elif failing == "the-windows-wake":
            patch.setattr(library_folder, "notifier_for", lambda *, db_uri: _FailingNotifier())
        else:
            patch.setattr(library_folder, "_list_batch", then_its_commit_fails)
        with caplog.at_level(logging.WARNING, logger=library_folder.__name__):
            response = _save(folder_api, project_id=factory_work_item_project, folder=notes)

    assert response.status_code == 200, response.text
    assert (response.json()["folder"], response.json()["listed"], response.json()["listed_at"]) == (
        _real(notes), 0, None,
    )
    assert _pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project) == {}
    [record] = [r for r in caplog.records if getattr(r, "event", None) == "factory_library_folder_list_after_save"]
    assert (record.reason, record.error_class) == (
        None, "OperationalError" if failing.startswith("a-batch-") else "RuntimeError",
    )
    run = folder_api.get(_path(project_id=factory_work_item_project)).json()["run"]
    assert (run["kind"], run["phase"], run["failed_in"], run["reason"], run["listed"]) == (
        "save", "failed", "listing", None, 0,
    )
    look = _look(folder_api, project_id=factory_work_item_project)
    assert (look.status_code, look.json()["listed"]) == (200, 1)
    assert sorted(_pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project)) == ["a.md"]


@PERMISSION_BITS
@pytest.mark.parametrize("earlier_page", [False, True], ids=["no-earlier-page", "an-earlier-page"])
def test_a_read_only_folder_is_refused_before_anything_is_saved(
    folder_api, factory_home, factory_work_item_project, notes, earlier_page,
):
    """Every page Cowork makes for the project is written to its Library
    folder, so a folder Cowork can't write is refused even with nothing to
    copy."""
    if earlier_page:
        _store_page(db_uri=factory_home.db_uri, project_id=factory_work_item_project)
    _put(folder=notes, path="a.md", body=b"# A\n")
    before = _tree(folder=notes)
    notes.chmod(0o555)
    try:
        response = _save(folder_api, project_id=factory_work_item_project, folder=notes)
    finally:
        notes.chmod(0o755)

    assert (response.status_code, response.json()) == (409, {"detail": {"error": "library_folder_unwritable"}})
    assert _tree(folder=notes) == before
    assert folder_api.get(_path(project_id=factory_work_item_project)).json()["folder"] is None
    assert {page.file_origin for page in _pages(
        db_uri=factory_home.db_uri, project_id=factory_work_item_project,
    ).values()} == ({"cowork"} if earlier_page else set())


@pytest.mark.parametrize("error", [
    pytest.param(errno.EROFS, id="a-read-only-volume"),
    pytest.param(errno.ENOSPC, id="a-full-volume"),
    pytest.param(errno.EDQUOT, id="a-volume-over-the-quota"),
])
@pytest.mark.parametrize("failing", ["write-check", "copy"])
def test_a_folder_on_a_read_only_or_full_volume_is_refused(
    folder_api, factory_home, factory_work_item_project, notes, monkeypatch, failing, error,
):
    """A folder Cowork can't write a file in, on a read-only volume or on one that is full or over the user's
    quota, is refused with a code the window names, whether the write check or the copy meets it."""
    _store_page(db_uri=factory_home.db_uri, project_id=factory_work_item_project)

    def read_only(*_args, **_kwargs):
        raise OSError(error, os.strerror(error))

    if failing == "write-check":
        monkeypatch.setattr(library_folder, "dir_open", read_only)
    else:
        monkeypatch.setattr(library, "dir_atomic_write", read_only)

    response = _save(folder_api, project_id=factory_work_item_project, folder=notes)

    assert (response.status_code, response.json()) == (409, {"detail": {"error": "library_folder_unwritable"}})
    assert folder_api.get(_path(project_id=factory_work_item_project)).json()["folder"] is None
    # A refused copy removes every file it wrote, and the folder it made for it.
    assert _tree(folder=notes) == {}


@pytest.mark.parametrize("error", [
    pytest.param(errno.ENOSPC, id="a-full-volume"),
    pytest.param(errno.EDQUOT, id="a-volume-over-the-quota"),
])
def test_a_write_check_whose_accented_file_finds_the_volume_full_is_refused(
    folder_api, factory_home, factory_work_item_project, notes, monkeypatch, error,
):
    """A full volume, or one over the user's quota, can let the write check's first empty file in and refuse its
    accented second one for want of room. That is no refusal of the name, so the Save refuses the folder rather than
    save a guessed rule for how its volume compares names, and leaves no file of the check behind."""
    real = library_folder.dir_open

    def full_at_the_accented_file(pinned, name, *args, **kwargs):
        if name.endswith("é"):
            raise OSError(error, os.strerror(error))
        return real(pinned, name, *args, **kwargs)

    monkeypatch.setattr(library_folder, "dir_open", full_at_the_accented_file)

    response = _save(folder_api, project_id=factory_work_item_project, folder=notes)

    assert (response.status_code, response.json()) == (409, {"detail": {"error": "library_folder_unwritable"}})
    with read_transaction(db_uri=factory_home.db_uri) as session:
        assert session.get(FactoryProjectLibraryFolder, UUID(factory_work_item_project)) is None
    assert _tree(folder=notes) == {}


# --- The earlier pages' files in the store -----------------------------------


def _store_file(*, factory_home, project_id: str, page_id: str) -> Path:
    """A page's file in the store's Library folder."""
    return factory_home.home / "library" / project_id / _row(db_uri=factory_home.db_uri, page_id=page_id).path


def test_a_save_keeps_an_edit_no_check_has_kept_yet_and_copies_it(
    folder_api, factory_home, factory_work_item_project, notes,
):
    """An editor's save inside the watcher's debounce, or one an event
    missed, is in the page's file in the store and in no version yet. The
    Save keeps it as a version before the copy, since nothing reads that file
    once the page's file lives in the new folder."""
    db_uri = factory_home.db_uri
    page_id = _store_page(db_uri=db_uri, project_id=factory_work_item_project, body=b"# Clock test\n")
    path = _row(db_uri=db_uri, page_id=page_id).path
    edited = b"# Clock test\n\nThe user's line.\n"
    _store_file(factory_home=factory_home, project_id=factory_work_item_project, page_id=page_id).write_bytes(edited)

    response = _save(folder_api, project_id=factory_work_item_project, folder=notes)

    assert response.status_code == 200, response.text
    assert (notes / path).read_bytes() == edited
    assert _versions(factory_home=factory_home, page_id=page_id) == [(1, "user", OWNER), (2, "external", None)]
    detail = library.get_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    assert (detail.body_markdown, detail.file_state) == (edited.decode(), "ok")


def test_a_save_logs_an_edit_it_keeps_from_the_store_once_its_write_commits_and_a_refused_save_logs_none(
    folder_api, factory_home, factory_work_item_project, notes, caplog,
):
    """A Save keeps an edit in a page's file in the store as a version inside its own write. A Save refused after
    that, as by the person's own file at another page's path, rolls the version back, so it logs no kept edit. The
    next Save keeps the same edit again under the same version number, and the log shows that one edit once."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    edited_id = _store_page(db_uri=db_uri, project_id=project, kind="findings", body=b"# Finding\n")
    plan_id = _store_page(db_uri=db_uri, project_id=project, kind="plan", body=b"# Plan\n")
    edited = b"# Finding\n\nThe person's edit in the store's file.\n"
    _store_file(factory_home=factory_home, project_id=project, page_id=edited_id).write_bytes(edited)
    plan_path = _row(db_uri=db_uri, page_id=plan_id).path
    theirs = _put(folder=notes, path=plan_path, body=b"# The person's own plan\n")

    def kept_edits() -> list[tuple[str, int]]:
        return [
            (record.page_id, record.version) for record in caplog.records
            if record.name == library.__name__ and getattr(record, "event", None) == "factory_library_outside_edit"
        ]

    with caplog.at_level(logging.INFO, logger=library.__name__):
        refused = _save(folder_api, project_id=project, folder=notes)
        assert (refused.status_code, refused.json()) == (
            409, {"detail": {"error": "library_folder_file_exists", "path": plan_path}},
        )
        assert kept_edits() == []
        theirs.unlink()
        saved = _save(folder_api, project_id=project, folder=notes)

    assert saved.status_code == 200, saved.text
    assert kept_edits() == [(edited_id, 2)]
    assert _versions(factory_home=factory_home, page_id=edited_id) == [(1, "user", OWNER), (2, "external", None)]


class _EarlierCopy(NamedTuple):
    """A page whose earlier copy sits in the folder at version 1 while its head is version 2, and whose file in
    the store holds an edit no check has kept yet; a page the Save copies next, whose file it makes; and a last
    page it copies after both."""

    first: str
    first_path: str
    made_path: str
    second_path: str
    store_edit: bytes


def _an_earlier_copy_and_a_store_edit(*, factory_home, project_id: str, notes: Path) -> _EarlierCopy:
    db_uri = factory_home.db_uri
    first = _store_page(db_uri=db_uri, project_id=project_id, kind="findings", body=b"# Finding\n")
    made = _store_page(db_uri=db_uri, project_id=project_id, kind="user_story", body=b"# Note\n")
    second = _store_page(db_uri=db_uri, project_id=project_id, kind="plan", body=b"# Plan\n")
    first_path = _row(db_uri=db_uri, page_id=first).path
    # A Save from before a rollback left the finding's version 1 in the folder, and the page changed since.
    _put(folder=notes, path=first_path, body=b"# Finding\n")
    _save_page(db_uri=db_uri, page_id=first, body=b"# Finding\n\nVersion 2.\n")
    store_edit = b"# Finding\n\nThe person's edit in the store's file.\n"
    _store_file(factory_home=factory_home, project_id=project_id, page_id=first).write_bytes(store_edit)
    return _EarlierCopy(
        first=first, first_path=first_path, made_path=_row(db_uri=db_uri, page_id=made).path,
        second_path=_row(db_uri=db_uri, page_id=second).path, store_edit=store_edit,
    )


@pytest.mark.parametrize("meanwhile", ["nothing", "the-person-edits-the-replaced-copy"])
def test_a_refused_save_puts_back_the_earlier_copy_it_replaced_with_an_edit_it_kept_from_the_store(
    folder_api, factory_home, factory_work_item_project, notes, monkeypatch, meanwhile,
):
    """A Save keeps an edit in a page's store file as a version in its own write, and the copy replaces the
    page's earlier copy in the folder with that head. When the Save then refuses, the rollback drops the version,
    so the copy puts the earlier copy's version 1 back and removes the file it made, each read again right
    before, and the folder it made for that file, and the folder holds only what it held: the person edits the
    store's file again, and the next Save replaces the earlier copy once more rather than refusing on it. A file
    the person changed after the copy wrote it stays as they left it, with its folder."""
    project_id = factory_work_item_project
    scene = _an_earlier_copy_and_a_store_edit(factory_home=factory_home, project_id=project_id, notes=notes)
    write = library.dir_atomic_write
    theirs = b"# Finding\n\nThe person's own line in the folder.\n"

    def raced(pinned, name, **options):
        if name == Path(scene.second_path).name:
            # The person's editor saves a file at the plan's path while the Save copies, after the finding's copy.
            _put(folder=notes, path=scene.second_path, body=b"# My plan\n")
            if meanwhile != "nothing":
                (notes / scene.first_path).write_bytes(theirs)
                (notes / scene.made_path).write_bytes(theirs)
        write(pinned, name, **options)

    with monkeypatch.context() as patch:
        patch.setattr(library, "dir_atomic_write", raced)
        refused = _save(folder_api, project_id=project_id, folder=notes)

    assert (refused.status_code, refused.json()) == (
        409, {"detail": {"error": "library_folder_file_exists", "path": scene.second_path}},
    )
    files = (
        {scene.first_path: b"# Finding\n", scene.second_path: b"# My plan\n"} if meanwhile == "nothing" else
        {scene.first_path: theirs, scene.made_path: theirs, scene.second_path: b"# My plan\n"}
    )
    assert _tree(folder=notes) == {**{path: None for path in _folders(files)}, **files}
    assert [version for version, *_ in _versions(factory_home=factory_home, page_id=scene.first)] == [1, 2]
    assert folder_api.get(_path(project_id=project_id)).json()["folder"] is None
    if meanwhile != "nothing":
        return

    edited_again = b"# Finding\n\nThe person's second edit in the store's file.\n"
    _store_file(factory_home=factory_home, project_id=project_id, page_id=scene.first).write_bytes(edited_again)
    (notes / scene.second_path).rename(notes / "my-plan.md")
    saved = _save(folder_api, project_id=project_id, folder=notes)

    assert saved.status_code == 200, saved.text
    assert (notes / scene.first_path).read_bytes() == edited_again
    assert [version for version, *_ in _versions(factory_home=factory_home, page_id=scene.first)] == [1, 2, 3]


def test_a_save_whose_write_fails_after_the_copy_leaves_the_folder_as_it_found_it(
    folder_api, factory_home, factory_work_item_project, notes, monkeypatch,
):
    """The copy writes the folder inside the Save's write, and a commit that fails, as on a full disk, rolls the
    write back: each file the copy made goes with the folder it made for it, the person's own empty folder that
    it wrote a file in stays, and the earlier copy it replaced gets its version 1 back."""
    project_id = factory_work_item_project
    scene = _an_earlier_copy_and_a_store_edit(factory_home=factory_home, project_id=project_id, notes=notes)
    theirs = notes / Path(scene.second_path).parent
    theirs.mkdir()
    real = library_folder.copy_pages_into_folder_in_transaction

    def then_the_commit_fails(*, session, **options):
        copied = real(session=session, **options)

        def full(_session):
            raise OperationalError("COMMIT", {}, sqlite3.OperationalError("database or disk is full"))

        event.listen(session, "before_commit", full)
        return copied

    monkeypatch.setattr(library_folder, "copy_pages_into_folder_in_transaction", then_the_commit_fails)
    with pytest.raises(OperationalError):
        _save(folder_api, project_id=project_id, folder=notes)

    files = {scene.first_path: b"# Finding\n"}
    assert _tree(folder=notes) == {**{path: None for path in _folders(files)}, theirs.name: None, **files}
    assert [version for version, *_ in _versions(factory_home=factory_home, page_id=scene.first)] == [1, 2]
    assert folder_api.get(_path(project_id=project_id)).json()["folder"] is None


#: Images a person pastes, each a PNG by its first bytes.
SHOT = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 8
DIAGRAM = b"\x89PNG\r\n\x1a\n" + bytes(reversed(range(256))) * 8
UNSAVED = b"\x89PNG\r\n\x1a\n" + b"pasted, its link never saved" * 8
SECRET = b"\x89PNG\r\n\x1a\n" + b"on a page deleted for good" * 8


def _paste(client: TestClient, *, page_id: str, data: bytes, linked: bool = True) -> dict[str, str]:
    """Paste an image into the page's editor through the route the window calls, and return what it stored. Then,
    unless ``linked`` is False, save the page's next version with the link the window inserts, as the page's next
    save keeps it."""
    response = client.post(
        f"{FACTORY_LIBRARY_PAGES_PATH}/{page_id}/images", files={"file": ("shot.png", data, "image/png")},
    )
    assert response.status_code == 201, response.text
    pasted = response.json()
    if linked:
        page = client.get(f"{FACTORY_LIBRARY_PAGES_PATH}/{page_id}").json()
        saved = client.post(f"{FACTORY_LIBRARY_PAGES_PATH}/{page_id}/versions", json={
            "base_version": page["version"], "body_markdown": f"{page['body_markdown']}\n![Pasted]({pasted['link']})\n",
            "save_id": str(uuid4()),
        })
        assert saved.status_code == 201, saved.text
    return pasted


def _umask() -> int:
    mask = os.umask(0o077)
    os.umask(mask)
    return mask


def _shown(client: TestClient, *, page_id: str, image: dict[str, str]):
    """The image route's answer for a pasted image, as the page's reader loads its link."""
    return client.get(f"{FACTORY_LIBRARY_PAGES_PATH}/{page_id}/files/{image['path']}")


def _save_text(client: TestClient, *, page_id: str, markdown: str):
    """Save the page's next version from the window's editor."""
    page = client.get(f"{FACTORY_LIBRARY_PAGES_PATH}/{page_id}").json()
    return client.post(f"{FACTORY_LIBRARY_PAGES_PATH}/{page_id}/versions", json={
        "base_version": page["version"], "body_markdown": markdown, "save_id": str(uuid4()),
    })


def test_a_save_copies_the_images_pasted_before_it_so_its_pages_still_show_them(
    folder_api, factory_home, factory_work_item_project, notes,
):
    """A page links a pasted image relative to its own folder, so once the Save copies the page into the project's
    own Library folder, its link reads the image there, in the window's reader and in the person's own editor. The
    Save copies each image a page's head links to ``images/`` in the folder, with the bits a new file there gets, and
    the store keeps its copies. An archived page's file goes into the folder too, with its link, so its image goes
    with it, and the person's own editor shows it there; the page's Restore later shows it in the reader. A file the
    person keeps in ``images/`` stays as it is, and a file in the store's ``images/`` that no paste made is not
    copied."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    shown_page = _store_page(db_uri=db_uri, project_id=project, kind="findings")
    archived_page = _store_page(db_uri=db_uri, project_id=project, kind="source")
    shot = _paste(folder_api, page_id=shown_page, data=SHOT)
    diagram = _paste(folder_api, page_id=archived_page, data=DIAGRAM)
    library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=archived_page)
    store_images = factory_home.home / "library" / project / "images"
    (store_images / "notes.txt").write_bytes(b"No paste made this file.\n")
    _put(folder=notes, path="images/mine.png", body=b"The person's own image.")
    before = _shown(folder_api, page_id=shown_page, image=shot)

    response = _save(folder_api, project_id=project, folder=notes)

    assert response.status_code == 200, response.text
    after = _shown(folder_api, page_id=shown_page, image=shot)
    assert (before.status_code, after.status_code, after.content) == (200, 200, SHOT)
    page_file = notes / _row(db_uri=db_uri, page_id=shown_page).path
    assert os.path.normpath(page_file.parent / shot["link"]) == str(notes / shot["path"])
    archived_file = notes / _row(db_uri=db_uri, page_id=archived_page).path
    assert diagram["link"] in archived_file.read_text()
    assert os.path.normpath(archived_file.parent / diagram["link"]) == str(notes / diagram["path"])
    assert _tree(folder=notes / "images") == {
        "mine.png": b"The person's own image.", Path(shot["path"]).name: SHOT, Path(diagram["path"]).name: DIAGRAM,
    }
    restored = folder_api.post(f"{FACTORY_LIBRARY_PAGES_PATH}/{archived_page}/restore")
    assert restored.status_code == 204, restored.text
    assert (_shown(folder_api, page_id=archived_page, image=diagram).content, (notes / diagram["path"]).read_bytes()) == (
        DIAGRAM, DIAGRAM,
    )
    if sys.platform != "win32":
        modes = {stat.S_IMODE((notes / image["path"]).stat().st_mode) for image in (shot, diagram)}
        assert modes == {0o666 & ~_umask()}
    assert sorted(entry.name for entry in store_images.iterdir()) == sorted(
        [Path(shot["path"]).name, Path(diagram["path"]).name, "notes.txt"],
    )


def test_a_save_copies_only_the_images_the_head_of_a_page_it_writes_links_and_a_write_that_links_one_copies_it(
    folder_api, factory_home, factory_work_item_project, notes,
):
    """The store keeps every image a paste stored, so that a redo or a later draft can link it again, but those images
    are private there, and the folder the person picks may be shared. So the Save copies only the images the head of
    a page it writes into the folder links, an archived page's among them, since the archived page's file and its
    link go there too. A screenshot the person removed from its page before the Save, one whose link was never saved
    and a deleted page's stay in the store, and nothing of theirs lands in the folder. A write that links one again
    copies it: the Restore of the version that linked the removed screenshot puts it in the folder, and the page shows
    it."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    shown_page = _store_page(db_uri=db_uri, project_id=project, kind="findings")
    archived_page = _store_page(db_uri=db_uri, project_id=project, kind="source")
    deleted_page = _store_page(db_uri=db_uri, project_id=project, kind="plan")
    removed = _paste(folder_api, page_id=shown_page, data=SECRET)
    linked_version = folder_api.get(f"{FACTORY_LIBRARY_PAGES_PATH}/{shown_page}").json()["version"]
    assert _save_text(folder_api, page_id=shown_page, markdown="# findings\n").status_code == 201
    shot = _paste(folder_api, page_id=shown_page, data=SHOT)
    unsaved = _paste(folder_api, page_id=shown_page, data=UNSAVED, linked=False)
    diagram = _paste(folder_api, page_id=archived_page, data=DIAGRAM)
    gone = _paste(folder_api, page_id=deleted_page, data=LARGE_SHOT)
    library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=archived_page)
    library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=deleted_page)
    deleted = folder_api.post(f"{FACTORY_LIBRARY_PAGES_PATH}/{deleted_page}/delete", json={"keep_file": False})

    saved = _save(folder_api, project_id=project, folder=notes)

    assert (deleted.status_code, saved.status_code) == (204, 200), saved.text
    assert _tree(folder=notes / "images") == {Path(shot["path"]).name: SHOT, Path(diagram["path"]).name: DIAGRAM}
    assert _tree(folder=factory_home.home / "library" / project / "images") == {
        Path(image["path"]).name: data
        for image, data in ((removed, SECRET), (shot, SHOT), (unsaved, UNSAVED), (diagram, DIAGRAM), (gone, LARGE_SHOT))
    }
    head = folder_api.get(f"{FACTORY_LIBRARY_PAGES_PATH}/{shown_page}").json()["version"]
    restored = folder_api.post(f"{FACTORY_LIBRARY_PAGES_PATH}/{shown_page}/versions/{linked_version}/restore", json={
        "base_version": head, "restore_id": str(uuid4()),
    })
    assert restored.status_code == 201, restored.text
    assert (_shown(folder_api, page_id=shown_page, image=removed).content, (notes / removed["path"]).read_bytes()) == (
        SECRET, SECRET,
    )
    assert _tree(folder=notes / "images") == {
        Path(shot["path"]).name: SHOT, Path(diagram["path"]).name: DIAGRAM, Path(removed["path"]).name: SECRET,
    }


def test_a_draft_saved_after_the_save_gets_the_image_it_links_copied_so_its_link_shows_it(
    folder_api, factory_home, factory_work_item_project, notes,
):
    """The person pastes a screenshot into a page's draft, and saves a notes folder as the project's Library folder in
    another tab before the draft saves itself. The Save copies only what a saved head links, so the screenshot stays
    in the store. The draft's save then writes the page's file into the folder with the screenshot's link, and copies
    the screenshot there with it, so the link shows it in the reader and in the person's own editor."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    page_id = _store_page(db_uri=db_uri, project_id=project)
    shot = _paste(folder_api, page_id=page_id, data=SHOT, linked=False)
    saved = _save(folder_api, project_id=project, folder=notes)
    assert saved.status_code == 200, saved.text
    assert not (notes / shot["path"]).exists()

    draft = _save_text(folder_api, page_id=page_id, markdown=f"# findings\n\n![Pasted]({shot['link']})\n")

    assert draft.status_code == 201, draft.text
    shown = _shown(folder_api, page_id=page_id, image=shot)
    assert (shown.status_code, shown.content) == (200, SHOT)
    page_file = notes / _row(db_uri=db_uri, page_id=page_id).path
    assert (notes / shot["path"]).read_bytes() == SHOT
    assert os.path.normpath(page_file.parent / shot["link"]) == str(notes / shot["path"])
    if sys.platform != "win32":
        assert stat.S_IMODE((notes / shot["path"]).stat().st_mode) == 0o666 & ~_umask()


def test_a_page_back_from_archived_by_its_undo_or_its_restore_gets_an_image_the_folder_lost_copied_again(
    folder_api, factory_home, factory_work_item_project, notes,
):
    """A page's pasted screenshot went into the project's own Library folder with the Save. The person archives the
    page from a Library selection, and the folder loses the screenshot meanwhile, as a ``git clean`` of untracked
    files does. The Archive toast's Undo lists the page again and copies the screenshot from the store, as the page's
    Restore does, so both ways back out of Archived show it."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    page_id = _store_page(db_uri=db_uri, project_id=project, kind="findings")
    shot = _paste(folder_api, page_id=page_id, data=SHOT)
    assert _save(folder_api, project_id=project, folder=notes).status_code == 200
    request_id = str(uuid4())
    head = folder_api.get(f"{FACTORY_LIBRARY_PAGES_PATH}/{page_id}").json()["version"]
    archived = folder_api.post(f"{FACTORY_LIBRARY_PAGES_PATH}/actions", json={
        "request_id": request_id, "project_id": project, "action": "trash",
        "pages": [{"page_id": page_id, "head_version": head}],
    })
    assert archived.status_code == 200, archived.text
    (notes / shot["path"]).unlink()

    undone = folder_api.post(f"{FACTORY_LIBRARY_PAGES_PATH}/actions/{request_id}/undo", json={"project_id": project})

    assert undone.status_code == 200, undone.text
    assert undone.json()["changed_page_ids"] == [page_id]
    assert _row(db_uri=db_uri, page_id=page_id).trashed_at is None
    shown = _shown(folder_api, page_id=page_id, image=shot)
    assert (shown.status_code, shown.content, (notes / shot["path"]).read_bytes()) == (200, SHOT, SHOT)
    library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    (notes / shot["path"]).unlink()
    restored = folder_api.post(f"{FACTORY_LIBRARY_PAGES_PATH}/{page_id}/restore")
    assert restored.status_code == 204, restored.text
    shown = _shown(folder_api, page_id=page_id, image=shot)
    assert (shown.status_code, shown.content, (notes / shot["path"]).read_bytes()) == (200, SHOT, SHOT)


def test_restore_file_writes_the_page_back_with_the_image_its_head_links(
    folder_api, factory_home, factory_work_item_project, notes,
):
    """A page's pasted screenshot went into the project's own Library folder with the Save. The folder then loses both
    the page's file and the screenshot, as a ``git clean`` of untracked files does. Restore file writes the page's
    head back and copies the screenshot it links from the store, as a save's publish does, so the page shows it
    again."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    page_id = _store_page(db_uri=db_uri, project_id=project, kind="findings")
    shot = _paste(folder_api, page_id=page_id, data=SHOT)
    assert _save(folder_api, project_id=project, folder=notes).status_code == 200
    page_file = notes / _row(db_uri=db_uri, page_id=page_id).path
    page_file.unlink()
    (notes / shot["path"]).unlink()

    restored = folder_api.post(f"{FACTORY_LIBRARY_PAGES_PATH}/{page_id}/file")

    assert restored.status_code == 204, restored.text
    assert shot["link"] in page_file.read_text()
    shown = _shown(folder_api, page_id=page_id, image=shot)
    assert (shown.status_code, shown.content, (notes / shot["path"]).read_bytes()) == (200, SHOT, SHOT)


def test_a_save_that_links_an_image_whose_name_holds_another_file_stands_and_leaves_that_file(
    folder_api, factory_home, factory_work_item_project, notes, caplog,
):
    """A draft saved after the Save links a screenshot only the store holds, and the folder's ``images/`` already
    gives its name another file. The copy never replaces it: the save stands, its file holds the person's text, the
    other file stays byte for byte, and the sidecar logs ``factory_library_image_copy_refused`` with the reason
    ``library_folder_image_exists``. A file elsewhere in the text that only looks like a pasted image's link, in
    another folder, is not copied."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    page_id = _store_page(db_uri=db_uri, project_id=project)
    shot = _paste(folder_api, page_id=page_id, data=SHOT, linked=False)
    other = _paste(folder_api, page_id=page_id, data=DIAGRAM, linked=False)
    assert _save(folder_api, project_id=project, folder=notes).status_code == 200
    _put(folder=notes, path=shot["path"], body=b"The person's own file under that name.")
    markdown = f"# findings\n\n![Pasted]({shot['link']})\n\n![Elsewhere](../elsewhere/{other['link']})\n"

    with caplog.at_level(logging.WARNING, logger="cowork.factory.library"):
        draft = _save_text(folder_api, page_id=page_id, markdown=markdown)

    assert draft.status_code == 201, draft.text
    assert (notes / _row(db_uri=db_uri, page_id=page_id).path).read_text() == markdown
    assert (notes / shot["path"]).read_bytes() == b"The person's own file under that name."
    assert not (notes / other["path"]).exists()
    refused = [record for record in caplog.records if getattr(record, "event", None) == "factory_library_image_copy_refused"]
    assert [(record.page_id, record.reason) for record in refused] == [(page_id, "library_folder_image_exists")]


def test_a_save_counts_an_image_with_the_same_bytes_at_its_name_as_copied_and_makes_no_images_folder_without_a_paste(
    folder_api, factory_home, factory_work_item_project, tmp_path,
):
    """A file in the folder's ``images/`` that holds a pasted image's very bytes under its name, as an earlier Save's
    copy or one from before a rollback leaves it, counts as copied: it stays the very file it was, and the Save copies
    the rest. A project with no paste gets no ``images/`` in its folder."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    page_id = _store_page(db_uri=db_uri, project_id=project)
    shot, diagram = (_paste(folder_api, page_id=page_id, data=data) for data in (SHOT, DIAGRAM))
    notes = tmp_path / "notes"
    earlier = _put(folder=notes, path=shot["path"], body=SHOT)
    before = _identity(file=earlier)
    other = _add_project(db_uri=db_uri, name="beta", path=factory_home.home / "projects" / "beta")
    _store_page(db_uri=db_uri, project_id=other)
    plain = tmp_path / "plain"
    plain.mkdir()

    saved = _save(folder_api, project_id=project, folder=notes)
    no_paste = _save(folder_api, project_id=other, folder=plain)

    assert (saved.status_code, no_paste.status_code) == (200, 200)
    assert _tree(folder=notes / "images") == {Path(shot["path"]).name: SHOT, Path(diagram["path"]).name: DIAGRAM}
    assert _identity(file=earlier) == before
    assert not (plain / "images").exists()


@pytest.mark.parametrize("held", [
    pytest.param("the-persons-edit", id="the-persons-edit"),
    pytest.param("part-written", id="part-written"),
    pytest.param("folder", id="folder"),
    pytest.param("link", id="link", marks=POSIX_ONLY),
    pytest.param("unreadable", id="unreadable", marks=PERMISSION_BITS),
])
def test_a_save_refuses_another_entry_at_a_pasted_images_name_and_changes_nothing(
    folder_api, factory_home, factory_work_item_project, notes, tmp_path, held,
):
    """Any other entry under a pasted image's name in the folder's ``images/`` refuses the Save with
    ``library_folder_image_exists`` and the path ``images/<name>``, as a different file or a part-written one at a
    page's path refuses: the person's own edit of the image, a copy cut short in place on a volume with no exclusive
    publish, a folder, a link, or a file the sidecar may not read, even one that holds the image's very bytes.
    Nothing on disk tells a part-written copy from the person's file, so the Save replaces neither, and the setting
    and the folder stay as they were."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    page_id = _store_page(db_uri=db_uri, project_id=project)
    shot, diagram = (_paste(folder_api, page_id=page_id, data=data) for data in (SHOT, DIAGRAM))
    at_the_name = notes / diagram["path"]
    if held == "the-persons-edit":
        _put(folder=notes, path=diagram["path"], body=b"The person's own edit of the diagram.")
    elif held == "part-written":
        _put(folder=notes, path=diagram["path"], body=DIAGRAM[: len(DIAGRAM) // 2])
    elif held == "folder":
        (at_the_name / "kept").mkdir(parents=True)
    elif held == "link":
        at_the_name.parent.mkdir()
        at_the_name.symlink_to(tmp_path / "elsewhere.png")
    else:
        _put(folder=notes, path=diagram["path"], body=DIAGRAM)
    before = _tree(folder=notes)
    if held == "unreadable":
        at_the_name.chmod(0o000)
    try:
        response = _save(folder_api, project_id=project, folder=notes)
    finally:
        if held == "unreadable":
            at_the_name.chmod(0o644)

    assert (response.status_code, response.json()) == (
        409, {"detail": {"error": "library_folder_image_exists", "path": diagram["path"]}},
    )
    assert _tree(folder=notes) == before
    assert not (notes / shot["path"]).exists()
    assert folder_api.get(_path(project_id=project)).json()["folder"] is None


#: A pasted screenshot of about 256 KiB, a PNG by its first bytes, whose copy a test cuts short.
LARGE_SHOT = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 1024

#: The Save, run as the sidecar runs it, killed (SIGKILL, as the desktop's quit does once its grace runs out, or a
#: crash) once it has written half of a pasted image it copies: the sync of a file of the image's size cuts the
#: file to half its bytes, syncs that, and kills the process.
SAVE_KILLED_MID_IMAGE_COPY = """
import os, signal, stat, sys
from uuid import UUID

import cowork.server  # every model, as the sidecar has them
from cowork.factory.library_folder import save_library_folder
from tests.factory import postgres_databases

postgres_databases.use_test_organization()
size, real_fsync = int(sys.argv[5]), os.fsync


def cut_then_killed(fd):
    info = os.fstat(fd)
    if stat.S_ISREG(info.st_mode) and info.st_size == size:
        os.ftruncate(fd, size // 2)
        real_fsync(fd)
        os.kill(os.getpid(), signal.SIGKILL)
    real_fsync(fd)


os.fsync = cut_then_killed
save_library_folder(db_uri=sys.argv[1], owner_user_id=sys.argv[2], project_id=UUID(sys.argv[3]), picked=sys.argv[4])
"""


@pytest.mark.skipif(os.name != "posix", reason="SIGKILL is a POSIX process exit")
def test_a_save_killed_while_it_copies_an_image_leaves_no_part_of_it_and_the_next_save_copies_it_whole(
    folder_api, factory_home, factory_work_item_project, notes,
):
    """A Save killed while it writes a pasted image's copy, as the desktop's quit kills a sidecar whose Save outlasts
    its grace, or a crash, commits nothing, and leaves no part of the image under the image's name: the copy is
    published whole through a staged file. The person saves the same folder again, and its page shows the whole
    image."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    page_id = _store_page(db_uri=db_uri, project_id=project)
    shot = _paste(folder_api, page_id=page_id, data=LARGE_SHOT)
    write_path.dispose_engines()

    killed = subprocess.run(
        [sys.executable, "-c", SAVE_KILLED_MID_IMAGE_COPY, db_uri, OWNER, project, str(notes), str(len(LARGE_SHOT))],
        cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, timeout=120, check=False,
    )

    assert killed.returncode == -signal.SIGKILL, killed.stderr
    assert folder_api.get(_path(project_id=project)).json()["folder"] is None
    assert not (notes / shot["path"]).exists()
    again = _save(folder_api, project_id=project, folder=notes)
    assert again.status_code == 200, again.text
    assert (notes / shot["path"]).read_bytes() == LARGE_SHOT
    shown = folder_api.get(f"{FACTORY_LIBRARY_PAGES_PATH}/{page_id}/files/{shot['path']}")
    assert (shown.status_code, shown.content) == (200, LARGE_SHOT)
    assert (factory_home.home / "library" / project / shot["path"]).read_bytes() == LARGE_SHOT


#: The Save, run as the sidecar runs it, killed (SIGKILL) right after it published a pasted image's copy by a hard
#: link to its staged copy, before it unlinked the staged name: the image then has two names in ``images/``.
SAVE_KILLED_BETWEEN_AN_IMAGES_LINK_AND_ITS_UNLINK = """
import os, signal, sys
from uuid import UUID

import cowork.server  # every model, as the sidecar has them
from cowork.common import paths
from cowork.factory.library_folder import save_library_folder
from tests.factory import postgres_databases

postgres_databases.use_test_organization()
real_unlink = paths.dir_unlink


def killed_before_the_staged_name_goes(d, name):
    if d.path.name == "images" and name.startswith(".cowork-"):
        os.kill(os.getpid(), signal.SIGKILL)
    real_unlink(d, name)


paths.dir_unlink = killed_before_the_staged_name_goes
save_library_folder(db_uri=sys.argv[1], owner_user_id=sys.argv[2], project_id=UUID(sys.argv[3]), picked=sys.argv[4])
"""


@pytest.mark.skipif(os.name != "posix", reason="SIGKILL and hard links on a POSIX volume")
def test_a_save_killed_between_an_images_link_and_the_unlink_of_its_staged_name_leaves_the_next_save_one_name(
    folder_api, factory_home, factory_work_item_project, notes,
):
    """A Save killed right after it published a pasted image by a hard link to its staged copy, and before it
    unlinked the staged name, leaves the whole image with a second, hidden name, which the image route refuses as a
    hard link. The person saves the same folder again: the Save unlinks Cowork's own staged name, so the image has one
    name, and its page shows it."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    page_id = _store_page(db_uri=db_uri, project_id=project)
    shot = _paste(folder_api, page_id=page_id, data=LARGE_SHOT)
    write_path.dispose_engines()

    killed = subprocess.run(
        [sys.executable, "-c", SAVE_KILLED_BETWEEN_AN_IMAGES_LINK_AND_ITS_UNLINK, db_uri, OWNER, project, str(notes)],
        cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, timeout=120, check=False,
    )

    assert killed.returncode == -signal.SIGKILL, killed.stderr
    image = notes / shot["path"]
    assert (image.read_bytes(), image.stat().st_nlink) == (LARGE_SHOT, 2)
    again = _save(folder_api, project_id=project, folder=notes)
    assert again.status_code == 200, again.text
    assert sorted(entry.name for entry in image.parent.iterdir()) == [image.name]
    assert image.stat().st_nlink == 1
    shown = folder_api.get(f"{FACTORY_LIBRARY_PAGES_PATH}/{page_id}/files/{shot['path']}")
    assert (shown.status_code, shown.content) == (200, LARGE_SHOT)


@pytest.mark.skipif(os.name != "posix", reason="hard links on a POSIX volume")
def test_a_save_refuses_a_pasted_images_very_bytes_with_a_second_name_of_someone_elses(
    folder_api, factory_home, factory_work_item_project, notes,
):
    """A file under a pasted image's name that holds its very bytes but has a second name Cowork didn't make, such as
    a hard link the person keeps elsewhere in the folder, refuses the Save with ``library_folder_image_exists`` and
    its path, since the image route refuses a file with a second name, and the Save unlinks neither name."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    page_id = _store_page(db_uri=db_uri, project_id=project)
    shot = _paste(folder_api, page_id=page_id, data=SHOT)
    # The pasted image's name, as its leaf, which Snyk counts as a sanitizer; the path is images/<that name>.
    image = _put(folder=notes, path=f"images/{os.path.basename(shot['path'])}", body=SHOT)
    os.link(image, notes / "kept.png")
    before = _tree(folder=notes)

    response = _save(folder_api, project_id=project, folder=notes)

    assert (response.status_code, response.json()) == (
        409, {"detail": {"error": "library_folder_image_exists", "path": shot["path"]}},
    )
    assert _tree(folder=notes) == before
    assert image.stat().st_nlink == 2


@pytest.mark.parametrize("held", [
    pytest.param("file", id="file"),
    pytest.param("link", id="link", marks=POSIX_ONLY),
    pytest.param("read-only", id="read-only", marks=PERMISSION_BITS),
])
def test_a_save_refuses_an_images_folder_it_cant_copy_pasted_images_into_by_what_is_wrong_with_it(
    folder_api, factory_home, factory_work_item_project, notes, tmp_path, held,
):
    """The Save copies pasted images to ``images/`` in the folder, following no link. So a file or a link that has
    that name, or an ``images/`` the sidecar may not write in, refuses the Save with a refusal of its own that names
    what is wrong with ``images/``: ``library_folder_images_not_a_folder``, ``library_folder_images_link`` or
    ``library_folder_images_read_only``. The window then words exactly that, and never blames an earlier page or the
    whole folder, whose pages could be saved. The setting stays, and so does the folder as the Save found it, the
    pages' files included. The same folder saves for a project with no paste."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    page_id = _store_page(db_uri=db_uri, project_id=project)
    _paste(folder_api, page_id=page_id, data=SHOT)
    other = _add_project(db_uri=db_uri, name="beta", path=factory_home.home / "projects" / "beta")
    _store_page(db_uri=db_uri, project_id=other)
    plain = tmp_path / "plain"
    plain.mkdir()
    for folder in (notes, plain):
        if held == "file":
            _put(folder=folder, path="images", body=b"A file named images.")
        elif held == "link":
            (folder / "images").symlink_to(tmp_path)
        else:
            _put(folder=folder, path="images/team-logo.png", body=b"The person's own image.")
            (folder / "images").chmod(0o555)
    before = _tree(folder=notes)

    try:
        response = _save(folder_api, project_id=project, folder=notes)
        no_paste = _save(folder_api, project_id=other, folder=plain)
    finally:
        for folder in (notes, plain):
            if held == "read-only":
                (folder / "images").chmod(0o755)

    refusal = {
        "file": "library_folder_images_not_a_folder", "link": "library_folder_images_link",
        "read-only": "library_folder_images_read_only",
    }[held]
    assert (response.status_code, response.json()) == (409, {"detail": {"error": refusal}})
    assert _tree(folder=notes) == before
    assert folder_api.get(_path(project_id=project)).json()["folder"] is None
    assert no_paste.status_code == 200, no_paste.text


@PERMISSION_BITS
@pytest.mark.parametrize("locked", ["image", "images-folder"])
def test_a_save_refuses_a_pasted_image_it_cant_read_in_cowork_s_own_data_folder_with_a_refusal_of_its_own(
    folder_api, factory_home, factory_work_item_project, notes, locked,
):
    """A pasted image the Save copies, or the project's ``images/`` that holds it in Cowork's own data folder, is one
    the sidecar may not read, as when someone changed the store's files. The picked folder is fine, and another folder
    would fail the same way, so the Save refuses with ``library_folder_images_unreadable``, whose words name Cowork's
    own data folder, never with a refusal that blames the folder the person picked. The setting stays, and so does the
    folder as the Save found it."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    page_id = _store_page(db_uri=db_uri, project_id=project)
    shot = _paste(folder_api, page_id=page_id, data=SHOT)
    image = factory_home.home / "library" / project / shot["path"]
    held = image if locked == "image" else image.parent
    before = _tree(folder=notes)
    held.chmod(0o000)

    try:
        response = _save(folder_api, project_id=project, folder=notes)
    finally:
        held.chmod(0o644 if locked == "image" else 0o755)

    assert (response.status_code, response.json()) == (409, {"detail": {"error": "library_folder_images_unreadable"}})
    assert _tree(folder=notes) == before
    assert folder_api.get(_path(project_id=project)).json()["folder"] is None


def test_a_save_never_claims_an_image_a_sync_replaced_immediately_after_publish(
    folder_api, factory_home, factory_work_item_project, notes, monkeypatch,
):
    project = factory_work_item_project
    page = _store_page(db_uri=factory_home.db_uri, project_id=project)
    image = _paste(folder_api, page_id=page, data=SHOT)
    target = notes / image["path"]
    publish = library.dir_atomic_write

    def publish_then_sync(folder, name, **options):
        publish(folder, name, **options)
        if name == target.name:
            replacement = notes / "replacement.png"
            replacement.write_bytes(DIAGRAM)
            replacement.replace(target)

    monkeypatch.setattr(library, "dir_atomic_write", publish_then_sync)
    refused = _save(folder_api, project_id=project, folder=notes)

    assert refused.status_code == 409
    assert "library_folder_image_exists" in refused.text
    assert target.read_bytes() == DIAGRAM


def test_a_save_whose_write_fails_after_the_copy_removes_the_images_it_copied(
    folder_api, factory_home, factory_work_item_project, notes, monkeypatch,
):
    """A commit that fails after the copy leaves the folder as the Save found it: each pasted image the copy made
    goes, with ``images/`` when the copy made it, and the person's own ``images/`` stays with only their file."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    page_id = _store_page(db_uri=db_uri, project_id=project)
    _paste(folder_api, page_id=page_id, data=SHOT)
    other = _add_project(db_uri=db_uri, name="beta", path=factory_home.home / "projects" / "beta")
    other_page = _store_page(db_uri=db_uri, project_id=other)
    _paste(folder_api, page_id=other_page, data=DIAGRAM)
    theirs = notes.with_name("theirs")
    _put(folder=theirs, path="images/mine.png", body=b"The person's own image.")
    real = library_folder.copy_pages_into_folder_in_transaction

    def then_the_commit_fails(*, session, **options):
        copied = real(session=session, **options)
        assert len(copied.images) == 1

        def full(_session):
            raise OperationalError("COMMIT", {}, sqlite3.OperationalError("database or disk is full"))

        event.listen(session, "before_commit", full)
        return copied

    monkeypatch.setattr(library_folder, "copy_pages_into_folder_in_transaction", then_the_commit_fails)
    for project_id, folder in ((project, notes), (other, theirs)):
        with pytest.raises(OperationalError):
            _save(folder_api, project_id=project_id, folder=folder)

    assert "images" not in _tree(folder=notes)
    assert _tree(folder=theirs / "images") == {"mine.png": b"The person's own image."}


@pytest.mark.parametrize("held", [
    pytest.param("not-text", id="not-text"),
    pytest.param("too-large", id="too-large"),
    pytest.param("link", id="link", marks=POSIX_ONLY),
    pytest.param("unreadable", id="unreadable", marks=PERMISSION_BITS),
])
def test_a_save_refuses_while_an_earlier_pages_store_file_holds_what_cowork_cant_keep(
    folder_api, factory_home, factory_work_item_project, notes, tmp_path, held,
):
    """The store's file would be left behind with bytes no version holds, so
    the Save names the page and changes nothing."""
    db_uri = factory_home.db_uri
    page_id = _store_page(db_uri=db_uri, project_id=factory_work_item_project, body=b"# Cowork's\n")
    path = _row(db_uri=db_uri, page_id=page_id).path
    store_file = _store_file(factory_home=factory_home, project_id=factory_work_item_project, page_id=page_id)
    if held == "not-text":
        store_file.write_bytes(b"caf\xe9\n")
    elif held == "too-large":
        store_file.write_bytes(b"a" * (LIBRARY_MAX_BODY_BYTES + 1))
    elif held == "link":
        store_file.unlink()
        store_file.symlink_to(_put(folder=tmp_path / "elsewhere", path="theirs.md", body=b"# Theirs\n"))
    before = _tree(folder=store_file.parent)
    if held == "unreadable":
        store_file.chmod(0o000)
    try:
        response = _save(folder_api, project_id=factory_work_item_project, folder=notes)
    finally:
        if held == "unreadable":
            store_file.chmod(0o600)

    assert (response.status_code, response.json()) == (
        409, {"detail": {"error": "library_folder_page_file_unkept", "path": path}},
    )
    assert _tree(folder=store_file.parent) == before
    assert _tree(folder=notes) == {}
    assert folder_api.get(_path(project_id=factory_work_item_project)).json()["folder"] is None
    assert _versions(factory_home=factory_home, page_id=page_id) == [(1, "user", OWNER)]


# --- The limits --------------------------------------------------------------


def _cowork_named(*, title: str) -> str:
    """A path in Cowork's own file name pattern, naming a page no store holds."""
    return initial_path(title=title, kind="findings", day=datetime(2026, 12, 4).date(), page_id=f"pg_{uuid4().hex}")


def _fill(*, folder: Path, count: int) -> None:
    """``count`` empty Markdown files in Cowork's own file name pattern that
    no page of this store names: each counts toward the limit, and none is
    read or listed, so the boundary costs no page writes."""
    (folder / "findings").mkdir(parents=True)
    for index in range(count):
        (folder / _cowork_named(title=f"n {index}")).write_bytes(b"")


#: The file limit the boundary test below runs; the both-ways table builds a 10,000-file boundary.
SCALED_FILE_LIMIT = 20


def test_exactly_the_limit_is_saved_and_one_more_is_refused(
    folder_api, factory_home, factory_work_item_project, tmp_path, monkeypatch,
):
    monkeypatch.setattr(library_folder, "LIBRARY_FOLDER_FILE_LIMIT", SCALED_FILE_LIMIT)
    at_limit = tmp_path / "at limit"
    _fill(folder=at_limit, count=SCALED_FILE_LIMIT - 1)
    _put(folder=at_limit, path="mine.md", body=b"# Mine\n")
    over = tmp_path / "over"
    _fill(folder=over, count=SCALED_FILE_LIMIT)
    _put(folder=over, path="mine.md", body=b"# Mine\n")
    other = _add_project(db_uri=factory_home.db_uri, name="beta", path=factory_home.home / "projects" / "beta")

    refused = _save(folder_api, project_id=other, folder=over)
    saved = _save(folder_api, project_id=factory_work_item_project, folder=at_limit)

    assert (refused.status_code, refused.json()) == (
        409, {"detail": {"error": "library_folder_too_large", "limit": SCALED_FILE_LIMIT}},
    )
    assert folder_api.get(_path(project_id=other)).json()["folder"] is None
    assert (saved.status_code, saved.json()["listed"], saved.json()["over_limit_at"]) == (200, 1, None)


def test_a_save_counts_the_earlier_pages_it_copies(
    folder_api, factory_home, factory_work_item_project, notes, monkeypatch,
):
    monkeypatch.setattr(library_folder, "LIBRARY_FOLDER_FILE_LIMIT", 2)
    _store_page(db_uri=factory_home.db_uri, project_id=factory_work_item_project)
    _put(folder=notes, path="a.md", body=b"a")
    _put(folder=notes, path="b.md", body=b"b")

    response = _save(folder_api, project_id=factory_work_item_project, folder=notes)

    assert response.json() == {"detail": {"error": "library_folder_too_large", "limit": 2}}


def test_a_folder_the_earlier_pages_take_exactly_to_the_limit_is_saved_and_one_more_file_is_refused(
    folder_api, factory_home, factory_work_item_project, notes, monkeypatch,
):
    """The Save counts each earlier page it copies into the folder, so a
    folder that the copy takes exactly to the limit is saved, and its own
    listing and every one after it find the folder at the limit, not over
    it. A file that already holds an earlier page's head, as a copy cut
    short leaves it, counts once."""
    monkeypatch.setattr(library_folder, "LIBRARY_FOLDER_FILE_LIMIT", 4)
    project = factory_work_item_project
    first = _store_page(db_uri=factory_home.db_uri, project_id=project, body=b"# First\n")
    _store_page(db_uri=factory_home.db_uri, project_id=project, body=b"# Second\n")
    _put(folder=notes, path=_row(db_uri=factory_home.db_uri, page_id=first).path, body=b"# First\n")
    for name in ("a.md", "b.md", "c.md"):
        _put(folder=notes, path=name, body=f"# {name}\n".encode())

    refused = _save(folder_api, project_id=project, folder=notes)
    (notes / "c.md").unlink()
    saved = _save(folder_api, project_id=project, folder=notes)
    look = _look(folder_api, project_id=project)

    assert refused.json() == {"detail": {"error": "library_folder_too_large", "limit": 4}}
    assert (saved.status_code, saved.json()["listed"], saved.json()["over_limit"]) == (200, 2, None)
    assert (look.json()["listed"], look.json()["over_limit"]) == (0, None)
    assert len(_pages(db_uri=factory_home.db_uri, project_id=project)) == 4


@pytest.mark.parametrize(("images_folder", "files_at_the_limit"), [
    # The copy adds ``findings/``, the page's file, ``images/`` and the image.
    pytest.param(False, 6, id="no-images-folder"),
    # ``images/`` and the person's image there are two entries, and the copy adds the other three.
    pytest.param(True, 5, id="the-persons-images-folder"),
])
def test_the_entry_limit_counts_the_files_and_folders_the_save_adds(
    folder_api, factory_home, factory_work_item_project, notes, monkeypatch, images_folder, files_at_the_limit,
):
    """The copy adds each earlier page's file, each folder on the way to one
    that isn't there, and for a pasted image a page links, ``images/`` when
    it isn't there and the image. So a folder the copy would take past the
    entry limit is refused for it, and one it takes exactly to the limit is
    saved and stays under it."""
    monkeypatch.setattr(library_folder, "LIBRARY_FOLDER_WALK_ENTRY_LIMIT", 10)
    project = factory_work_item_project
    _paste(folder_api, page_id=_store_page(db_uri=factory_home.db_uri, project_id=project), data=SHOT)
    if images_folder:
        _put(folder=notes, path="images/mine.png", body=b"The person's own image.")
    for index in range(files_at_the_limit + 1):
        _put(folder=notes, path=f"{index}.txt", body=b"")

    refused = _save(folder_api, project_id=project, folder=notes)
    (notes / "0.txt").unlink()
    saved = _save(folder_api, project_id=project, folder=notes)
    look = _look(folder_api, project_id=project)

    assert refused.json() == {"detail": {"error": "library_folder_too_many_entries", "limit": 10}}
    assert (saved.status_code, saved.json()["over_limit"]) == (200, None), saved.text
    assert (look.json()["over_limit"], look.json()["over_limit_at"]) == (None, None)
    assert sum(1 for _ in notes.rglob("*")) == 10


def test_a_walk_stopped_at_the_markdown_limit_is_refused_for_that_limit_whatever_the_copy_adds(
    folder_api, factory_home, factory_work_item_project, notes, monkeypatch,
):
    """A walk that passed the Markdown file limit stopped there and counted
    only part of the folder's entries, so the Save refuses it for that limit,
    though those entries with the copy's would pass the entry limit too."""
    monkeypatch.setattr(library_folder, "LIBRARY_FOLDER_FILE_LIMIT", 2)
    monkeypatch.setattr(library_folder, "LIBRARY_FOLDER_WALK_ENTRY_LIMIT", 5)
    for kind in ("findings", "source"):
        _store_page(db_uri=factory_home.db_uri, project_id=factory_work_item_project, kind=kind)
    for name in ("a.md", "b.md", "c.md"):
        _put(folder=notes, path=name, body=f"# {name}\n".encode())

    response = _save(folder_api, project_id=factory_work_item_project, folder=notes)

    assert response.json() == {"detail": {"error": "library_folder_too_large", "limit": 2}}


def test_a_walk_stops_at_its_entry_limit(notes, tmp_path, monkeypatch):
    monkeypatch.setattr(library_folder, "LIBRARY_FOLDER_WALK_ENTRY_LIMIT", 50)
    for index in range(51):
        _put(folder=notes, path=f"src/{index}.py", body=b"")
    # Exactly the limit: ``a.md``, ``src`` and 48 files in it.
    at_limit = tmp_path / "at limit"
    _put(folder=at_limit, path="a.md", body=b"# A\n")
    for index in range(48):
        _put(folder=at_limit, path=f"src/{index}.py", body=b"")

    walk = library_folder.walk_library_folder(folder=notes)
    under = library_folder.walk_library_folder(folder=at_limit)

    assert walk.over_limit == "entries" and walk.over_entry_limit and walk.files == [] and walk.entries == 51
    assert under.over_limit is None and [file.path for file in under.files] == ["a.md"] and under.entries == 50


def test_a_folder_past_the_entry_limit_is_refused_by_that_limit_and_one_at_it_is_saved(
    folder_api, factory_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """A folder with a few notes beside a large build tree is refused for its
    entries, never as one with too many Markdown files."""
    monkeypatch.setattr(library_folder, "LIBRARY_FOLDER_WALK_ENTRY_LIMIT", 50)
    at_limit, over = tmp_path / "at limit", tmp_path / "over"
    # Three notes and ``build`` count four entries, and ``build`` holds the rest.
    for folder, build_files in ((at_limit, 46), (over, 47)):
        for name in ("a.md", "b.md", "c.md"):
            _put(folder=folder, path=name, body=f"# {name}\n".encode())
        for index in range(build_files):
            _put(folder=folder, path=f"build/{index}.o", body=b"")
    other = _add_project(db_uri=factory_home.db_uri, name="beta", path=factory_home.home / "projects" / "beta")

    refused = _save(folder_api, project_id=other, folder=over)
    saved = _save(folder_api, project_id=factory_work_item_project, folder=at_limit)

    assert (refused.status_code, refused.json()) == (
        409, {"detail": {"error": "library_folder_too_many_entries", "limit": 50}},
    )
    assert folder_api.get(_path(project_id=other)).json()["folder"] is None
    assert (saved.status_code, saved.json()["listed"], saved.json()["over_limit_at"]) == (200, 3, None)


def test_a_folder_grown_past_the_limit_lists_nothing_until_it_is_back_under(
    folder_api, factory_home, factory_work_item_project, notes, monkeypatch,
):
    _put(folder=notes, path="a.md", body=b"# A\n")
    assert _save(folder_api, project_id=factory_work_item_project, folder=notes).json()["listed"] == 1
    monkeypatch.setattr(library_folder, "LIBRARY_FOLDER_FILE_LIMIT", 2)
    _put(folder=notes, path="b.md", body=b"# B\n")
    _put(folder=notes, path="c.md", body=b"# C\n")

    over = _look(folder_api, project_id=factory_work_item_project).json()

    assert (over["listed"], over["over_limit"], over["over_limit_at"] is not None) == (0, "markdown_files", True)
    assert factory_home.rows(sql="SELECT over_limit FROM factory_project_library_folders") == [("markdown_files",)]
    read = folder_api.get(_path(project_id=factory_work_item_project)).json()
    assert (read["over_limit"], read["over_limit_at"]) == ("markdown_files", over["over_limit_at"])
    assert sorted(_pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project)) == ["a.md"]
    (notes / "c.md").unlink()
    under = _look(folder_api, project_id=factory_work_item_project).json()
    assert (under["listed"], under["over_limit"], under["over_limit_at"]) == (1, None, None)
    assert factory_home.rows(sql="SELECT over_limit, over_limit_at FROM factory_project_library_folders") == [
        (None, None),
    ]
    read = folder_api.get(_path(project_id=factory_work_item_project)).json()
    assert (read["over_limit"], read["over_limit_at"]) == (None, None)
    assert sorted(_pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project)) == ["a.md", "b.md"]


def test_a_folder_grown_past_the_entry_limit_names_that_limit_until_it_is_back_under(
    folder_api, factory_home, factory_work_item_project, notes, monkeypatch,
):
    """A folder that grew a build tree beside a few notes is over the entry
    limit, not the Markdown one, and a listing back under both limits clears
    the limit with its time."""
    _put(folder=notes, path="a.md", body=b"# A\n")
    assert _save(folder_api, project_id=factory_work_item_project, folder=notes).json()["listed"] == 1
    monkeypatch.setattr(library_folder, "LIBRARY_FOLDER_WALK_ENTRY_LIMIT", 10)
    _put(folder=notes, path="b.md", body=b"# B\n")
    # ``a.md``, ``b.md`` and ``build`` count three entries, and ``build`` holds eight more.
    for index in range(8):
        _put(folder=notes, path=f"build/{index}.o", body=b"")

    over = _look(folder_api, project_id=factory_work_item_project).json()

    assert (over["listed"], over["over_limit"], over["over_limit_at"] is not None) == (0, "entries", True)
    assert (over["file_limit"], over["entry_limit"]) == (LIBRARY_FOLDER_FILE_LIMIT, LIBRARY_FOLDER_WALK_ENTRY_LIMIT)
    assert factory_home.rows(sql="SELECT over_limit FROM factory_project_library_folders") == [("entries",)]
    read = folder_api.get(_path(project_id=factory_work_item_project)).json()
    assert (read["over_limit"], read["over_limit_at"]) == ("entries", over["over_limit_at"])
    assert sorted(_pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project)) == ["a.md"]
    # Ten entries: exactly the limit.
    (notes / "build" / "0.o").unlink()
    under = _look(folder_api, project_id=factory_work_item_project).json()
    assert (under["listed"], under["over_limit"], under["over_limit_at"]) == (1, None, None)
    assert factory_home.rows(sql="SELECT over_limit, over_limit_at FROM factory_project_library_folders") == [
        (None, None),
    ]
    read = folder_api.get(_path(project_id=factory_work_item_project)).json()
    assert (read["over_limit"], read["over_limit_at"]) == (None, None)
    assert sorted(_pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project)) == ["a.md", "b.md"]


# --- The walk ----------------------------------------------------------------


@POSIX_ONLY
def test_the_walk_skips_what_no_page_holds_and_never_opens_it(
    folder_api, factory_home, factory_work_item_project, notes, tmp_path, monkeypatch,
):
    """The Save walks the folder once and lists from that walk: it opens
    the folders it walks and no Markdown file, the ones it lists included."""
    kept = {
        "keep.md": b"# Keep\n", "node_modules_old/old.md": b"# Old\n", "sub/Shout.MD": b"# Shout\n",
        "sub/with space.md": b"# Space\n", f"sub/{NFD_NAME}": b"# NFD\n",
    }
    for path, body in kept.items():
        _put(folder=notes, path=path, body=body)
    for path in (".git/HEAD.md", ".obsidian/workspace.md", "node_modules/pkg/README.md", "sub/.draft.md",
                 "notes.txt", "sub/page.markdown", "a\\b.md", "$RECYCLE.BIN/S-1-5-21-1001/$RA1B2C3.md",
                 "$Recycle.Bin/S-1-5-18/$RD4E5F6.md", "System Volume Information/IndexerVolumeGuid.md"):
        _put(folder=notes, path=path, body=b"# skipped\n")
    elsewhere = _put(folder=tmp_path / "elsewhere", path="secret.md", body=b"# secret\n")
    (notes / "linked.md").symlink_to(elsewhere)
    (notes / "linked folder").symlink_to(elsewhere.parent)
    # Another store's page's file, which that store deletes at its own purge.
    _put(folder=notes, path=_cowork_named(title="Login"), body=b"# Another store's finding\n")
    read, opened = [], []
    os_open, open_pinned_child = os.open, library_folder.open_pinned_child

    def reading(path, flags, *args, **options):
        if os.fspath(path).lower().endswith(".md"):
            read.append(os.fspath(path))
        return os_open(path, flags, *args, **options)

    def opening(pinned, name, **options):
        opened.append(name)
        return open_pinned_child(pinned, name, **options)

    monkeypatch.setattr(os, "open", reading)
    monkeypatch.setattr(library_folder, "open_pinned_child", opening)

    response = _save(folder_api, project_id=factory_work_item_project, folder=notes)

    # A name with a backslash is the one Markdown file the walk counts that no page can hold.
    assert (response.json()["listed"], response.json()["unlisted_files"]) == (len(kept), 1)
    assert sorted(_pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project)) == sorted(kept)
    assert read == []
    # The Save walks the folder once, and its listing takes that walk.
    assert sorted(opened) == ["findings", "node_modules_old", "sub"]
    assert elsewhere.read_bytes() == b"# secret\n"


def test_the_walk_never_opens_a_folder_factory_keeps_worktrees_in(
    folder_api, factory_home, factory_work_item_project, notes, monkeypatch,
):
    """Each organization's store chooses its own worktrees folder, so another
    store's ``_cowork-factory`` folder can sit in this Library folder. The
    walk never opens one, in any case, so no repository's Markdown file in
    it lists; a folder whose name only starts so lists."""
    _put(folder=notes, path="code/_cowork-factory/workspaces/s1/app/README.md", body=b"# App\n")
    _put(folder=notes, path="older/_Cowork-Factory/workspaces/s2/api/README.md", body=b"# API\n")
    _put(folder=notes, path="_cowork-factory-notes/plan.md", body=b"# Plan\n")
    opened = []
    open_pinned_child = library_folder.open_pinned_child

    def opening(pinned, name, **options):
        opened.append(name)
        return open_pinned_child(pinned, name, **options)

    monkeypatch.setattr(library_folder, "open_pinned_child", opening)

    response = _save(folder_api, project_id=factory_work_item_project, folder=notes)

    assert (response.status_code, response.json()["listed"]) == (200, 1)
    assert sorted(_pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project)) == [
        "_cowork-factory-notes/plan.md",
    ]
    # The Save walks the folder once, and its listing takes that walk.
    assert sorted(opened) == ["_cowork-factory-notes", "code", "older"]


def test_the_walk_leaves_out_a_folder_on_another_volume(
    folder_api, factory_home, factory_work_item_project, notes, monkeypatch, caplog,
):
    """A share or a disk image mounted below the Library folder is another
    volume, whose names can compare by another rule than the one the Save
    learned, so the walk never enters it and the rest lists. The test stands
    in for the mount by the device number that an lstat of the folder
    answers."""
    for path in ("mine.md", "mounted/theirs.md", "kept/also.md"):
        _put(folder=notes, path=path, body=b"# Note\n")
    lstat = library_folder.dir_lstat

    def mounted_elsewhere(pinned, name):
        info = lstat(pinned, name)
        if name != "mounted":
            return info
        values = list(info)
        values[stat.ST_DEV] = info.st_dev + 1
        return os.stat_result(values)

    monkeypatch.setattr(library_folder, "dir_lstat", mounted_elsewhere)

    with caplog.at_level(logging.INFO, logger=library_folder.__name__):
        response = _save(folder_api, project_id=factory_work_item_project, folder=notes)

    assert (response.status_code, response.json()["listed"], response.json()["unread_folders"]) == (200, 2, 0)
    assert sorted(_pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project)) == ["kept/also.md", "mine.md"]
    [listed] = [record for record in caplog.records if getattr(record, "event", None) == "factory_library_folder_listed"]
    assert listed.other_volume_folders == 1


#: A modification time past year 9999, which btrfs, ZFS, tmpfs and ntfs3 keep and APFS clamps.
FAR_FUTURE_NS = 300_000_000_000 * 10**9


@pytest.mark.parametrize(("ns", "at"), [
    pytest.param(0, datetime(1970, 1, 1, tzinfo=UTC), id="the-epoch"),
    pytest.param(1_796_376_600_123_456_789, datetime(2026, 12, 4, 9, 30, 0, 123456, tzinfo=UTC), id="a-time-this-year"),
    pytest.param(-1_500_000_000, datetime(1969, 12, 31, 23, 59, 58, 500000, tzinfo=UTC), id="before-1970"),
    pytest.param(FAR_FUTURE_NS, datetime.max.replace(tzinfo=UTC), id="past-year-9999"),
    pytest.param(-(10**20), datetime.min.replace(tzinfo=UTC), id="before-year-1"),
    pytest.param(10**40, datetime.max.replace(tzinfo=UTC), id="past-what-a-timedelta-holds"),
])
def test_a_files_modification_time_converts_without_the_platform_and_clamps_to_what_a_datetime_holds(ns, at):
    """Windows' own conversion refuses a time before 1970, and a time past
    year 9999 fits no ``datetime``."""
    assert library_folder._file_time(ns=ns) == at


def _far_future(info: os.stat_result) -> SimpleNamespace:
    """``info`` with a modification time past year 9999."""
    return SimpleNamespace(
        st_dev=info.st_dev, st_ino=info.st_ino, st_nlink=info.st_nlink, st_mode=info.st_mode, st_size=info.st_size,
        st_mtime_ns=FAR_FUTURE_NS, st_ctime_ns=info.st_ctime_ns,
    )


def test_a_file_dated_past_year_9999_lists_at_the_latest_time_and_the_rest_of_the_folder_lists(
    folder_api, factory_home, factory_work_item_project, notes, monkeypatch,
):
    """A time no ``datetime`` holds, from the walk's lstat or from the first
    read, dates the page at the latest time one holds, so the Save, "Look
    for new files" and the first open answer, and the folder's other files
    list."""
    _put(folder=notes, path="future.md", body=b"# Future\n")
    _put(folder=notes, path="now.md", body=b"# Now\n")
    lstat, page_snapshot = library_folder.dir_lstat, library._page_snapshot

    def far_future_lstat(pinned, name):
        info = lstat(pinned, name)
        return _far_future(info) if name == "future.md" else info

    def far_future_read(*, location, **options):
        snapshot = page_snapshot(location=location, **options)
        return snapshot._replace(modified_ns=FAR_FUTURE_NS) if location.name == "future.md" else snapshot

    monkeypatch.setattr(library_folder, "dir_lstat", far_future_lstat)
    walk = library_folder.walk_library_folder(folder=notes)

    response = _save(folder_api, project_id=factory_work_item_project, folder=notes)

    latest = datetime.max.replace(tzinfo=UTC)
    assert [(file.path, file.changed_at == latest) for file in walk.files] == [("future.md", True), ("now.md", False)]
    assert (response.status_code, response.json()["listed"]) == (200, 2)
    pages = _pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project)
    assert (pages["future.md"].created_at, pages["future.md"].updated_at) == (latest, latest)
    # No SQLite column holds the time in nanoseconds, so the page keeps no stamp and its file's next look reads it.
    assert library.stored_file_stamp(page=pages["future.md"]) is None
    assert library.stored_file_stamp(page=pages["now.md"]) is not None
    assert _look(folder_api, project_id=factory_work_item_project).status_code == 200
    monkeypatch.setattr(library, "_page_snapshot", far_future_read)
    opened = folder_api.get(f"{FACTORY_LIBRARY_PAGES_PATH}/{pages['future.md'].page_id}")
    assert (opened.status_code, opened.json()["version"]) == (200, 1), opened.text
    assert factory_home.rows(
        sql="SELECT created_at FROM page_versions WHERE page_id = ?", parameters=(pages["future.md"].page_id,),
    ) == factory_home.rows(sql="SELECT updated_at FROM library_pages WHERE page_id = ?", parameters=(pages["future.md"].page_id,))
    listed = folder_api.get(FACTORY_LIBRARY_PAGES_PATH, params={"project_id": factory_work_item_project})
    assert listed.status_code == 200 and len(listed.json()["pages"]) == 2


def test_a_file_edited_between_the_walk_and_its_first_read_is_dated_by_the_bytes_read(
    factory_home, factory_work_item_project, notes, monkeypatch,
):
    """The listing dates a page by the walk, and the page's first read
    keeps version 1 with the bytes it found and their time, not the time
    the walk saw."""
    file = _put(folder=notes, path="plan.md", body=b"# Plan\n")
    walked, edited = (datetime(2026, 12, day, 9, 30, tzinfo=UTC) for day in (1, 4))
    os.utime(file, (walked.timestamp(), walked.timestamp()))
    _set_folder(db_uri=factory_home.db_uri, project_id=factory_work_item_project, folder=notes)
    new_files = library_folder._new_files

    def edited_after_the_walk(**options):
        found = new_files(**options)
        file.write_bytes(b"# Plan\n\nEdited after the walk.\n")
        os.utime(file, (edited.timestamp(), edited.timestamp()))
        return found

    monkeypatch.setattr(library_folder, "_new_files", edited_after_the_walk)

    listed = library_folder.list_library_folder(
        db_uri=factory_home.db_uri, project_id=UUID(factory_work_item_project), owner_user_id=OWNER,
    )

    assert listed.listed == 1
    page = _pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project)["plan.md"]
    assert (page.created_at, page.updated_at, page.head_version) == (walked, walked, 0)
    detail = library.get_page(db_uri=factory_home.db_uri, owner_user_id=OWNER, page_id=page.page_id)
    assert (detail.version, detail.body_markdown) == (1, "# Plan\n\nEdited after the walk.\n")
    page = _pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project)["plan.md"]
    assert (page.created_at, page.updated_at) == (walked, edited)
    assert factory_home.rows(
        sql="SELECT created_at FROM page_versions WHERE page_id = ?", parameters=(page.page_id,),
    ) == factory_home.rows(sql="SELECT updated_at FROM library_pages WHERE page_id = ?", parameters=(page.page_id,))


def test_a_plan_offers_a_project_page_files_name_in_any_ascii_case_and_no_other_spelling(
    folder_api, factory_work_item_project, notes,
):
    """``ſtate.md`` folds to ``state.md`` by Python's full case folding, and
    APFS opens the two as one file, but HFS+ keeps them apart, and the name
    isn't ``state.md`` in any ASCII case, so the plan doesn't offer it. Nor
    does it offer a README.md below the top of the folder."""
    _put(folder=notes, path="ſtate.md", body=b"# Not the State\n")
    _put(folder=notes, path="LOG.md", body=b"# Log\n")
    _put(folder=notes, path="docs/README.md", body=b"# Docs\n")

    response = _plan(folder_api, project_id=factory_work_item_project, folder=notes)

    assert response.status_code == 200, response.text
    assert response.json() == {"project_page_files": [{
        "path": "LOG.md", "kind": "log", "holds_text": True, "sha256": hashlib.sha256(b"# Log\n").hexdigest(),
        "may_take": True, "project_page_path": None,
    }]}


def test_two_names_are_one_file_only_where_the_volume_gives_them_one_file_id(notes, monkeypatch):
    """``_one_file`` compares the two names' device and inode numbers, and a
    volume that answers 0 for every inode tells nothing, so two such names
    count as two files, and a name that isn't there is no file. A second
    name linked to a file stands in for a spelling the volume opens as
    that file."""
    _put(folder=notes, path="one.md", body=b"# One\n")
    _put(folder=notes, path="other.md", body=b"# Other\n")
    os.link(notes / "one.md", notes / "linked.md")

    assert library_folder._one_file(folder=notes, path="linked.md", others=["gone.md", "one.md"]) is True
    assert library_folder._one_file(folder=notes, path="other.md", others=["one.md"]) is False
    assert library_folder._one_file(folder=notes, path="gone.md", others=["one.md"]) is False
    lstat = library_folder.dir_lstat

    def no_inode(pinned, name):
        values = list(lstat(pinned, name))
        values[stat.ST_INO], values[stat.ST_DEV] = 0, 0
        return os.stat_result(values)

    monkeypatch.setattr(library_folder, "dir_lstat", no_inode)
    assert library_folder._one_file(folder=notes, path="other.md", others=["one.md"]) is False


def test_a_held_path_follows_a_link_or_junction_only_at_or_above_its_base():
    """On Windows, a Library page's read takes the Library folder's parent as
    its base (``_own_folder``), so that parent and each folder above it may
    be a junction, such as ``C:\\Users\\me\\work`` leading to another drive,
    as POSIX's ``named_folder`` opens its base following links. The Library
    folder and each folder below it can't be a link
    (``test_a_held_folder_below_its_base_is_refused_only_as_a_reparse_point_that_stands_for_another_path``)."""
    base = PureWindowsPath("C:/Users/me/work")
    path = base / "notes" / "Reports"

    assert held_folders(path=path, base=base) == [
        HeldFolder(path=PureWindowsPath("C:/Users"), follows=True),
        HeldFolder(path=PureWindowsPath("C:/Users/me"), follows=True),
        HeldFolder(path=base, follows=True),
        HeldFolder(path=base / "notes", follows=False),
        HeldFolder(path=path, follows=False),
    ]
    assert held_folders(path=base, base=base)[-1] == HeldFolder(path=base, follows=True)
    assert [folder.follows for folder in held_folders(path=path)] == [False] * 5
    with pytest.raises(ValueError, match="at or below its base"):
        held_folders(path=PureWindowsPath("C:/Users/me/Elsewhere"), base=base)


#: The artifact reads' reparse tags, each with whether it stands for another path and is refused as a link.
REPARSE_POINTS = yaml.safe_load(
    (Path(__file__).parents[1] / "fixtures" / "artifact_files" / "reparse_points.yaml").read_text(encoding="utf-8"),
)


@pytest.mark.parametrize("case", REPARSE_POINTS, ids=[case["id"] for case in REPARSE_POINTS])
def test_a_held_folder_below_its_base_is_refused_only_as_a_reparse_point_that_stands_for_another_path(case):
    """On Windows, a folder below the base is refused as a link only when it
    is a reparse point whose tag stands for another path, such as a junction
    or a symlink. Reads of conflict hunks have no base, so this check
    applies to every folder. A folder at or above a supplied base follows
    any link. The file itself has a separate reparse check."""
    reparse_point = stat.FILE_ATTRIBUTE_DIRECTORY | stat.FILE_ATTRIBUTE_REPARSE_POINT
    below = HeldFolder(path=PureWindowsPath("C:/Users/me/work/notes"), follows=False)
    at_the_base = HeldFolder(path=PureWindowsPath("C:/Users/me/work"), follows=True)

    assert below.refuses(attributes=reparse_point, reparse_tag=case["reparse_tag"]) is case["refused"]
    assert below.refuses(attributes=stat.FILE_ATTRIBUTE_DIRECTORY, reparse_tag=case["reparse_tag"]) is False
    assert at_the_base.refuses(attributes=reparse_point, reparse_tag=case["reparse_tag"]) is False
    for folder in held_folders(path=below.path):
        assert folder.refuses(attributes=reparse_point, reparse_tag=case["reparse_tag"]) is case["refused"]


def test_a_plan_offers_the_exact_spelling_before_its_other_spellings():
    """On a volume that tells case apart, ``context.md`` and ``Context.md``
    are two files, and a project has one Context. The ticket names
    ``context.md``, so it is the one the plan offers."""
    at = datetime(2026, 12, 4, tzinfo=UTC)
    stamp = FileStamp(1, 1, 1, stat.S_IFREG | 0o644, 8, 0, 0)
    walk = library_folder.FolderWalk(files=[
        library_folder.FolderFile(path=path, changed_at=at, stamp=stamp)
        for path in ("Context.md", "LOG.md", "README.md", "Readme.md", "a.md", "context.md", "docs/context.md", "log.MD")
    ])

    offered = library_folder._project_page_candidates(walk=walk)

    assert [file.path for file in offered] == ["README.md", "context.md", "LOG.md"]


def test_a_cowork_named_file_this_store_has_a_page_for_is_listed_once(
    folder_api, factory_home, factory_work_item_project, add_factory_project, notes,
):
    """The project's own page's file, copied in by the Save, stays that page;
    another project's page's file a person copied here lists as a source."""
    own = _store_page(db_uri=factory_home.db_uri, project_id=factory_work_item_project, body=b"# Own\n")
    beta = add_factory_project(name="beta")
    theirs = _store_page(db_uri=factory_home.db_uri, project_id=beta, body=b"# Theirs\n")
    theirs_path = _row(db_uri=factory_home.db_uri, page_id=theirs).path
    _put(folder=notes, path=theirs_path, body=b"# Theirs\n")

    assert _save(folder_api, project_id=factory_work_item_project, folder=notes).json()["listed"] == 1
    assert _look(folder_api, project_id=factory_work_item_project).json()["listed"] == 0

    pages = _pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project)
    own_path = _row(db_uri=factory_home.db_uri, page_id=own).path
    assert {path: (page.page_id == own, page.file_origin) for path, page in pages.items()} == {
        own_path: (True, "cowork"), theirs_path: (False, "folder"),
    }


def test_a_cowork_named_file_in_another_case_that_no_page_here_holds_is_skipped(
    folder_api, factory_home, factory_work_item_project, notes,
):
    """APFS puts another store's ``findings/`` page file in the user's own
    ``Findings/`` folder, and the walk reports it there. The pattern is
    matched on the path's key, so that file is skipped as its lowercase
    spelling is, and a person's own file beside it still lists."""
    another_store = _cowork_named(title="Login").split("/", 1)[1]
    _put(folder=notes, path=f"Findings/{another_store}", body=b"# Another store's finding\n")
    shouted = _cowork_named(title="Shout").split("/", 1)[1].upper().replace("PG_", "pg_")
    _put(folder=notes, path=f"PLAN/{shouted}", body=b"# Another store's plan\n")
    _put(folder=notes, path="Findings/my notes.md", body=b"# Mine\n")

    assert _save(folder_api, project_id=factory_work_item_project, folder=notes).json()["listed"] == 1

    assert sorted(_pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project)) == ["Findings/my notes.md"]


def test_a_file_no_page_keeps_is_skipped_and_the_rest_list(folder_api, factory_home, factory_work_item_project, notes):
    """A file over the size limit is skipped by its size alone. A file that
    isn't UTF-8 text lists, since the listing reads no file."""
    _put(folder=notes, path="latin1.md", body=b"caf\xe9\n")
    _put(folder=notes, path="huge.md", body=b"a" * (2 * 1024 * 1024 + 1))
    _put(folder=notes, path="fine.md", body=b"# Fine\n")

    assert _save(folder_api, project_id=factory_work_item_project, folder=notes).json()["listed"] == 2

    assert sorted(_pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project)) == ["fine.md", "latin1.md"]


# --- The ignore files ----------------------------------------------------------


class IgnoreCase(NamedTuple):
    """A Library folder's ignore files and Markdown files, the files a walk
    lists, and the folders it opens."""

    ignore_files: dict[str, str]
    files: tuple[str, ...]
    listed: tuple[str, ...]
    opened: tuple[str, ...]
    ignored_files: tuple[str, ...] = ()
    ignored_folders: tuple[str, ...] = ()


IGNORE_CASES = {
    "a-root-gitignore": IgnoreCase(
        ignore_files={".gitignore": "drafts/\n*.tmp.md\n"},
        files=("keep.md", "drafts/a.md", "plan.tmp.md", "notes/b.tmp.md"),
        listed=("keep.md",), opened=("notes",),
        ignored_files=("notes/b.tmp.md", "plan.tmp.md"), ignored_folders=("drafts",),
    ),
    "a-nested-gitignore-matches-from-its-own-folder": IgnoreCase(
        ignore_files={"projects/.gitignore": "/old.md\nanalysis/\n"},
        files=("old.md", "projects/old.md", "projects/a/old.md", "projects/analysis/x.md",
               "projects/b/analysis/y.md"),
        listed=("old.md", "projects/a/old.md"), opened=("a", "b", "projects"),
        ignored_files=("projects/old.md",), ignored_folders=("projects/analysis", "projects/b/analysis"),
    ),
    "a-coworkignore": IgnoreCase(
        ignore_files={".coworkignore": "**/analysis/*/\n"},
        files=("projects/p/analysis/r1/e.md", "projects/p/analysis/top.md", "analysis/r2/f.md"),
        listed=("projects/p/analysis/top.md",), opened=("analysis", "analysis", "p", "projects"),
        ignored_folders=("analysis/r2", "projects/p/analysis/r1"),
    ),
    "a-pattern-with-a-slash-before-its-end-matches-from-its-own-folder": IgnoreCase(
        ignore_files={".coworkignore": "analysis/*/\n"},
        files=("projects/p/analysis/r1/e.md", "analysis/r2/f.md"),
        listed=("projects/p/analysis/r1/e.md",), opened=("analysis", "analysis", "p", "projects", "r1"),
        ignored_folders=("analysis/r2",),
    ),
    "a-coworkignore-overrides-the-gitignore-beside-it": IgnoreCase(
        ignore_files={".gitignore": "*.md\n", ".coworkignore": "!keep.md\n"},
        files=("keep.md", "other.md"), listed=("keep.md",), opened=(), ignored_files=("other.md",),
    ),
    "a-deeper-file-brings-back-what-a-shallower-one-names": IgnoreCase(
        ignore_files={".gitignore": "*.md\n", "docs/.gitignore": "!*.md\n"},
        files=("a.md", "docs/b.md"), listed=("docs/b.md",), opened=("docs",), ignored_files=("a.md",),
    ),
    "nothing-below-an-ignored-folder-comes-back": IgnoreCase(
        ignore_files={".gitignore": "build/\n!build/keep.md\n", "build/.gitignore": "!keep.md\n"},
        files=("a.md", "build/keep.md"), listed=("a.md",), opened=(), ignored_folders=("build",),
    ),
    "a-pattern-ending-in-a-slash-names-only-folders": IgnoreCase(
        ignore_files={".gitignore": "secrets*/\n"},
        files=("secrets.md", "team/secrets/keys.md"), listed=("secrets.md",), opened=("team",),
        ignored_folders=("team/secrets",),
    ),
    "a-pattern-with-a-leading-slash-names-only-its-own-folders-entry": IgnoreCase(
        ignore_files={".gitignore": "/README.md\n/docs/draft.md\n"},
        files=("README.md", "sub/README.md", "docs/draft.md", "x/docs/draft.md"),
        listed=("sub/README.md", "x/docs/draft.md"), opened=("docs", "docs", "sub", "x"),
        ignored_files=("README.md", "docs/draft.md"),
    ),
    "everything-inside-a-folder-but-what-a-later-pattern-brings-back": IgnoreCase(
        ignore_files={".gitignore": "docs/**\n!docs/keep.md\n"},
        files=("docs/keep.md", "docs/other.md", "docs/sub/a.md"), listed=("docs/keep.md",), opened=("docs",),
        ignored_files=("docs/other.md",), ignored_folders=("docs/sub",),
    ),
    "a-folder-brought-back-keeps-its-files-out-under-a-double-star": IgnoreCase(
        ignore_files={".gitignore": "docs/**\n!docs/sub/\n"},
        files=("docs/sub/a.md",), listed=(), opened=("docs", "sub"), ignored_files=("docs/sub/a.md",),
    ),
    "a-line-git-cant-read-is-left-out-and-the-rest-count": IgnoreCase(
        ignore_files={".gitignore": "!\n# a comment\n\nb.md\n"},
        files=("a.md", "b.md"), listed=("a.md",), opened=(), ignored_files=("b.md",),
    ),
    "a-reversed-character-range-is-left-out-and-the-rest-count": IgnoreCase(
        ignore_files={"sub/.gitignore": "[z-a].md\nc.md\n"},
        files=("a.md", "sub/b.md", "sub/c.md"), listed=("a.md", "sub/b.md"), opened=("sub",),
        ignored_files=("sub/c.md",),
    ),
    "a-pattern-ending-in-a-double-star-and-a-slash-names-only-the-folders-below": IgnoreCase(
        ignore_files={".gitignore": "a/**/  \n"},
        files=("a/x.md", "a/b/y.md"), listed=("a/x.md",), opened=("a",), ignored_folders=("a/b",),
    ),
    "a-folder-brought-back-under-a-double-star-and-a-slash-keeps-its-folders-out": IgnoreCase(
        ignore_files={".gitignore": "a/**/\n!a/b/\n"},
        files=("a/x.md", "a/b/y.md", "a/b/c/z.md"), listed=("a/b/y.md", "a/x.md"), opened=("a", "b"),
        ignored_folders=("a/b/c",),
    ),
    "every-folder-but-one-brought-back-and-the-folders-below-it": IgnoreCase(
        ignore_files={".gitignore": "**/\n!a/\n"},
        files=("e.md", "a/d.md", "a/b/c.md"), listed=("a/d.md", "e.md"), opened=("a",),
        ignored_folders=("a/b",),
    ),
    "a-line-with-as-many-wildcards-as-the-walk-takes-counts": IgnoreCase(
        ignore_files={".gitignore": "**/x/**/*.md\n"},
        files=("a.md", "x/y/z.md"), listed=("a.md",), opened=("x", "y"), ignored_files=("x/y/z.md",),
    ),
}


def _opened_folders(monkeypatch) -> list[str]:
    """The name of each folder the walk opens from here on."""
    opened: list[str] = []
    open_pinned_child = library_folder.open_pinned_child

    def opening(pinned, name, **options):
        opened.append(name)
        return open_pinned_child(pinned, name, **options)

    monkeypatch.setattr(library_folder, "open_pinned_child", opening)
    return opened


@pytest.mark.parametrize("case", list(IGNORE_CASES.values()), ids=list(IGNORE_CASES))
def test_the_walk_follows_the_folders_ignore_files_and_never_opens_a_folder_they_name(notes, monkeypatch, case):
    """The ``.gitignore`` and ``.coworkignore`` files of the Library folder
    and of each folder below it name files and folders by git's rules. A
    file they name neither counts nor lists, and the walk never opens a
    folder they name. Each case lists what ``git ls-files --others
    --exclude-standard`` lists for the same tree, with a ``.coworkignore``
    read as the end of the ``.gitignore`` beside it."""
    for path in case.files:
        _put(folder=notes, path=path, body=b"# Note\n")
    for path, patterns in case.ignore_files.items():
        _put(folder=notes, path=path, body=patterns.encode())
    opened = _opened_folders(monkeypatch)

    walk = library_folder.walk_library_folder(folder=notes)

    assert [file.path for file in walk.files] == sorted(case.listed)
    assert walk.markdown_files == len(case.listed)
    assert sorted(opened) == sorted(case.opened)
    assert (sorted(walk.ignored_files), sorted(walk.ignored_folders)) == (
        sorted(case.ignored_files), sorted(case.ignored_folders),
    )


def test_an_ignored_folder_counts_as_one_entry(notes, monkeypatch):
    """The walk never enters an ignored folder, so its entries cost nothing
    toward the entry limit, and a folder whose build tree would pass the
    limit is under it once its ignore files name that tree."""
    monkeypatch.setattr(library_folder, "LIBRARY_FOLDER_WALK_ENTRY_LIMIT", 10)
    _put(folder=notes, path="a.md", body=b"# A\n")
    for index in range(20):
        _put(folder=notes, path=f"build/{index}.o", body=b"")
    assert library_folder.walk_library_folder(folder=notes).over_limit == "entries"
    _put(folder=notes, path=".coworkignore", body=b"build/\n")

    walk = library_folder.walk_library_folder(folder=notes)

    # ``.coworkignore``, ``a.md`` and ``build``.
    assert (walk.over_limit, walk.entries, [file.path for file in walk.files]) == (None, 3, ["a.md"])


def test_a_save_the_ignore_files_bring_under_the_file_limit_is_saved(
    folder_api, factory_home, factory_work_item_project, notes, monkeypatch,
):
    monkeypatch.setattr(library_folder, "LIBRARY_FOLDER_FILE_LIMIT", 2)
    for name in ("a.md", "b.md", "evidence/c.md", "evidence/d.md"):
        _put(folder=notes, path=name, body=f"# {name}\n".encode())

    refused = _save(folder_api, project_id=factory_work_item_project, folder=notes)
    _put(folder=notes, path=".coworkignore", body=b"evidence/\n")
    saved = _save(folder_api, project_id=factory_work_item_project, folder=notes)

    assert refused.json() == {"detail": {"error": "library_folder_too_large", "limit": 2}}
    assert (saved.status_code, saved.json()["listed"], saved.json()["over_limit"]) == (200, 2, None)
    assert sorted(_pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project)) == ["a.md", "b.md"]


@pytest.mark.parametrize("kind", [
    pytest.param("link", id="a-link", marks=POSIX_ONLY),
    pytest.param("folder", id="a-folder"),
    pytest.param("oversized", id="one-byte-over-the-bound"),
    pytest.param("unreadable", id="unreadable", marks=PERMISSION_BITS),
])
def test_an_ignore_file_the_walk_cant_take_counts_as_empty(notes, tmp_path, kind):
    """An ignore file that is a link, not a regular file, larger than the
    walk reads or one the sidecar may not read names nothing, so the walk
    leaves nothing out for it. The link's target is never read."""
    _put(folder=notes, path="a.md", body=b"# A\n")
    patterns = b"a.md\n"
    ignore = notes / ".gitignore"
    if kind == "link":
        ignore.symlink_to(_put(folder=tmp_path / "elsewhere", path="patterns", body=patterns))
    elif kind == "folder":
        _put(folder=ignore, path="a.md", body=patterns)
    elif kind == "oversized":
        ignore.write_bytes(patterns + b"#" * (library_folder._IGNORE_FILE_MAX_BYTES + 1 - len(patterns)))
    else:
        ignore.write_bytes(patterns)
        ignore.chmod(0o000)

    walk = library_folder.walk_library_folder(folder=notes)

    assert ([file.path for file in walk.files], walk.ignored_files) == (["a.md"], [])


def test_an_ignore_file_at_the_bound_is_read(notes):
    """A file of exactly ``_IGNORE_FILE_MAX_BYTES`` bytes is read whole, and
    a UTF-8 byte order mark at its start is dropped, as git drops it."""
    _put(folder=notes, path="a.md", body=b"# A\n")
    patterns = b"\xef\xbb\xbfa.md\n"
    (notes / ".gitignore").write_bytes(patterns + b"#" * (library_folder._IGNORE_FILE_MAX_BYTES - len(patterns)))

    walk = library_folder.walk_library_folder(folder=notes)

    assert (walk.files, walk.ignored_files) == ([], ["a.md"])


def test_a_line_with_more_wildcards_than_the_walk_takes_is_left_out_and_the_rest_count(notes):
    """A line with more wildcards than ``_IGNORE_PATTERN_MAX_WILDCARDS``
    names nothing, though git would read it, since its match of a long name
    could take minutes. A ``**`` part counts as one wildcard, and every
    other ``*`` counts as one each, so ``a**b`` holds two. The walk of a
    name that would make such a line backtrack ends within seconds."""
    long_name = f"{'a' * 60}.md"
    for name in ("banana.md", "b.md", "cab.md", long_name):
        _put(folder=notes, path=name, body=b"# Note\n")
    _put(folder=notes, path=".gitignore", body="\n".join((
        "*a*a*a*.md", "c**a**b.md", "*a" * 8 + "*b", "b.md",
    )).encode())

    started = time.monotonic()
    walk = library_folder.walk_library_folder(folder=notes)

    assert time.monotonic() - started < 5
    assert ([file.path for file in walk.files], walk.ignored_files) == (
        [long_name, "banana.md", "cab.md"], ["b.md"],
    )


@pytest.mark.parametrize("code", [errno.EMFILE, errno.EIO])
def test_an_ignore_file_the_sidecar_fails_to_read_keeps_its_folder_out(notes, monkeypatch, code):
    """An ignore file whose read fails for a reason other than one that says
    the file names nothing, such as EMFILE, never counts as empty: below the
    Library folder its folder is left out and counted as one the walk
    couldn't read, and in the Library folder itself the walk raises, so no
    listing ever lists what the file names."""
    _put(folder=notes, path="a.md", body=b"# A\n")
    _put(folder=notes, path="sub/b.md", body=b"# B\n")
    _put(folder=notes, path="sub/.coworkignore", body=b"b.md\n")
    _put(folder=notes, path=".coworkignore", body=b"c.md\n")
    dir_open = library_folder.dir_open
    failing = {"everywhere": False}

    def failing_open(pinned, name, flags, *options):
        if name in library_folder.IGNORE_FILE_NAMES and (failing["everywhere"] or pinned.path.name == "sub"):
            raise OSError(code, os.strerror(code))
        return dir_open(pinned, name, flags, *options)

    monkeypatch.setattr(library_folder, "dir_open", failing_open)

    walk = library_folder.walk_library_folder(folder=notes)

    assert ([file.path for file in walk.files], walk.ignored_files, walk.unread_folders) == (["a.md"], [], 1)
    failing["everywhere"] = True
    with pytest.raises(OSError) as raised:
        library_folder.walk_library_folder(folder=notes)
    assert raised.value.errno == code


@POSIX_ONLY
def test_an_ignore_file_swapped_for_a_folder_after_its_lstat_counts_as_empty(notes, monkeypatch):
    """The read checks what it opened again, so an ignore file swapped for a
    folder between the lstat and the open names nothing."""
    _put(folder=notes, path="a.md", body=b"# A\n")
    _put(folder=notes, path=".gitignore/a.md", body=b"a.md\n")
    regular = os.lstat(notes / "a.md")
    dir_lstat = library_folder.dir_lstat

    def lstat_before_the_swap(pinned, name):
        return regular if name == ".gitignore" else dir_lstat(pinned, name)

    monkeypatch.setattr(library_folder, "dir_lstat", lstat_before_the_swap)

    walk = library_folder.walk_library_folder(folder=notes)

    assert ([file.path for file in walk.files], walk.ignored_files, walk.unread_folders) == (["a.md"], [], 0)


@POSIX_ONLY
def test_the_ignore_files_hold_where_a_folder_has_no_descriptor_as_on_windows(notes, tmp_path, monkeypatch):
    """On Windows a pinned folder has no descriptor and each read joins the
    name onto its path, where an open follows a link, since Windows has no
    ``O_NOFOLLOW``. The ignore files still count there, an ignored folder is
    still never opened, and a link in an ignore file's place still counts as
    empty."""
    monkeypatch.setattr(library_folder, "O_NOFOLLOW", 0)
    for path in ("keep.md", "evidence/e.md", "sub/x.md", "sub/y.md"):
        _put(folder=notes, path=path, body=b"# Note\n")
    _put(folder=notes, path=".coworkignore", body=b"evidence/\n")
    (notes / "sub" / ".gitignore").symlink_to(_put(folder=tmp_path / "elsewhere", path="patterns", body=b"*.md\n"))
    opened = _opened_folders(monkeypatch)

    @contextmanager
    def pinned_by_path(*, folder, create):
        yield paths.PinnedDir(None, folder.path())

    monkeypatch.setattr(library_folder, "_page_folder", pinned_by_path)

    walk = library_folder.walk_library_folder(folder=notes)

    assert [file.path for file in walk.files] == ["keep.md", "sub/x.md", "sub/y.md"]
    assert (sorted(opened), walk.ignored_folders) == (["sub"], ["evidence"])


# --- Listed pages whose files the ignore files name --------------------------


def _listed_page(*, db_uri: str, project_id: str, path: str) -> LibraryPageRow:
    return _pages(db_uri=db_uri, project_id=project_id)[path]


def _watched_page_ids(*, db_uri: str) -> set[str]:
    return {page.page_id for page in library.page_watch_targets(db_uri=db_uri).pages.values()}


def test_a_listed_page_whose_file_the_ignore_files_now_name_goes_and_its_file_stays(
    folder_api, factory_home, factory_work_item_project, notes, monkeypatch,
):
    """A listed page with nothing of Cowork's own goes once the folder's
    ignore files name its file or a folder above it. Its file stays byte
    for byte, the watcher's targets are refreshed without it, and the file
    lists again as a new page once it stops being ignored."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    evidence = _put(folder=notes, path="projects/p/analysis/r1/e.md", body=b"# Evidence\n\nRaw output.\n")
    named = _put(folder=notes, path="scratch.md", body=b"# Scratch\n")
    _put(folder=notes, path="projects/p/analysis/top.md", body=b"# Top\n")
    assert _save(folder_api, project_id=project, folder=notes).json()["listed"] == 3
    before = {file: _identity(file=file) for file in (evidence, named)}
    gone = {_listed_page(db_uri=db_uri, project_id=project, path=path).page_id
            for path in ("projects/p/analysis/r1/e.md", "scratch.md")}
    assert gone <= _watched_page_ids(db_uri=db_uri)
    refreshed = []
    refresh = library_folder.refresh_watch_targets

    def recorded_refresh(**options):
        refreshed.append(options)
        refresh(**options)

    monkeypatch.setattr(library_folder, "refresh_watch_targets", recorded_refresh)
    _put(folder=notes, path=".coworkignore", body=b"**/analysis/*/\n/scratch.md\n")

    look = _look(folder_api, project_id=project)

    assert (look.status_code, look.json()["listed"]) == (200, 0)
    assert sorted(_pages(db_uri=db_uri, project_id=project)) == ["projects/p/analysis/top.md"]
    assert {file: _identity(file=file) for file in (evidence, named)} == before
    assert factory_home.rows(sql="SELECT path FROM library_unlisted_files") == []
    assert factory_home.rows(
        sql=f"SELECT COUNT(*) FROM page_versions WHERE page_id IN ({', '.join('?' * len(gone))})",
        parameters=tuple(gone),
    ) == [(0,)]
    assert refreshed == [{"db_uri": db_uri}]
    assert not gone & _watched_page_ids(db_uri=db_uri)

    (notes / ".coworkignore").unlink()
    again = _look(folder_api, project_id=project)

    assert again.json()["listed"] == 2
    pages = _pages(db_uri=db_uri, project_id=project)
    assert sorted(pages) == ["projects/p/analysis/r1/e.md", "projects/p/analysis/top.md", "scratch.md"]
    assert not gone & {page.page_id for page in pages.values()}


def _user_save(*, db_uri: str, page: LibraryPageRow) -> None:
    _save_page(db_uri=db_uri, page_id=page.page_id, body=b"# Evidence\n\nThe person's own words.\n")


def _agent_write(*, db_uri: str, page: LibraryPageRow) -> None:
    with write_transaction(db_uri=db_uri) as session:
        row = session.get(LibraryPageRow, page.page_id)
        library._save_version(
            session=session, page=row, body=b"# Evidence\n\nAn agent's words.\n",
            actor=PageActor(kind="session", id="start-12"), base_version=row.head_version, at=datetime.now(UTC),
        )


def _tray_note(*, db_uri: str, page: LibraryPageRow, note: str | None = "Why only on Mondays?") -> None:
    with write_transaction(db_uri=db_uri) as session:
        session.add(LibraryTrayNoteRow(
            note_id=str(uuid4()), owner_user_id=OWNER, project_id=page.project_id, page_id=page.page_id,
            request_id=str(uuid4()), anchor={"page_id": page.page_id, "version": 1, "quote": "Raw output."},
            note=note, created_at=datetime.now(UTC),
        ))


def _send(*, db_uri: str, page: LibraryPageRow) -> None:
    at = datetime.now(UTC)
    with write_transaction(db_uri=db_uri) as session:
        session.add(LibraryTraySendRow(
            send_id=str(uuid4()), owner_user_id=OWNER, project_id=page.project_id, page_id=page.page_id,
            session_id="start-12", agent_name="start-12", harness="claude_code", state="delivered", inline=False,
            note_count=1, parts=[], spans=[], created_at=at, updated_at=at,
        ))


def _comment(*, db_uri: str, page: LibraryPageRow) -> None:
    with write_transaction(db_uri=db_uri) as session:
        session.add(LibraryThreadRow(
            thread_id=str(uuid4()), page_id=page.page_id, owner_user_id=OWNER,
            anchor={"page_id": page.page_id, "version": 1, "quote": "Raw output."}, state="open", revision=1,
            created_at=datetime.now(UTC), comment="Check this run again.",
        ))


def _open_ask(*, db_uri: str, page: LibraryPageRow) -> None:
    with write_transaction(db_uri=db_uri) as session:
        session.add(AskRow(
            ask_id=str(uuid4()), user_id=OWNER, project_id=page.project_id, source="sidecar", kind="question",
            summary="Which run?", questions=[], parts=[], secret=False, rules=[], messages_unchecked=False,
            changes=[], files=[], answerable_in=["inbox"], state="open", opened_at=datetime.now(UTC),
            page_id=page.page_id,
        ))


def _archive(*, db_uri: str, page: LibraryPageRow) -> None:
    with write_transaction(db_uri=db_uri) as session:
        row = session.get(LibraryPageRow, page.page_id)
        row.trashed_at = datetime.now(UTC)
        session.add(row)


def _ask_to_update(*, db_uri: str, page: LibraryPageRow) -> None:
    """An open Start whose agent may update the page. Only an analysis page
    takes one, but the listing keeps a page with one whatever its kind."""
    with write_transaction(db_uri=db_uri) as session:
        session.add(AskRow(
            ask_id=str(uuid4()), user_id=OWNER, project_id=page.project_id, source="sidecar", kind="question",
            summary="Update the run", questions=[], parts=[], secret=False, rules=[], messages_unchecked=False,
            changes=[], files=[], answerable_in=["inbox"], state="open", opened_at=datetime.now(UTC),
            update_page_id=page.page_id,
        ))


def _page_fields(**fields):
    """Set each of ``fields`` on the page's row, as the write that owns it does."""

    def set_fields(*, db_uri: str, page: LibraryPageRow) -> None:
        with write_transaction(db_uri=db_uri) as session:
            row = session.get(LibraryPageRow, page.page_id)
            for name, value in fields.items():
                setattr(row, name, value)
            session.add(row)

    return set_fields


@pytest.mark.parametrize("history", [
    pytest.param(_user_save, id="a-save-by-the-person"),
    pytest.param(_agent_write, id="an-agents-write"),
    pytest.param(_tray_note, id="a-tray-note"),
    pytest.param(lambda **page: _tray_note(**page, note=None), id="a-highlight"),
    pytest.param(_send, id="a-send"),
    pytest.param(_comment, id="a-comment"),
    pytest.param(_open_ask, id="an-open-ask"),
    pytest.param(_ask_to_update, id="an-open-ask-to-update-it"),
    pytest.param(_page_fields(open_asks=1), id="an-open-ask-count"),
    pytest.param(_page_fields(writer_session_id="start-12"), id="a-writer"),
    pytest.param(_page_fields(work_item_id=str(uuid4())), id="a-work-item"),
    pytest.param(_page_fields(remind_later={"until": "2026-12-20T09:00:00+00:00"}), id="a-reminder"),
    pytest.param(_page_fields(docs_artifact_id="docs-1"), id="a-docs-copy"),
    pytest.param(_page_fields(set_aside_root="/nowhere", set_aside_path=".x.md"), id="a-set-aside-file"),
    pytest.param(_archive, id="archived"),
])
def test_a_listed_page_with_something_of_cowork_on_it_stays_when_its_file_is_ignored(
    folder_api, factory_home, factory_work_item_project, notes, caplog, history,
):
    """Only a page that holds nothing of Cowork's own goes. One the person
    or an agent saved, one with a note, a highlight, a send, a comment, an
    open ask of its own or one to update it, a writer, a work item, a
    reminder, a Docs copy or a set-aside file, and one in the Trash, which
    waits for the person's Restore or Delete for good, stays as it was. The
    listing never tries to delete it, so it stays by that check and not by a
    delete that failed."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    _put(folder=notes, path="analysis/r1/e.md", body=b"# Evidence\n\nRaw output.\n")
    assert _save(folder_api, project_id=project, folder=notes).json()["listed"] == 1
    page = _listed_page(db_uri=db_uri, project_id=project, path="analysis/r1/e.md")
    history(db_uri=db_uri, page=page)
    _put(folder=notes, path=".coworkignore", body=b"analysis/\n")

    with caplog.at_level(logging.WARNING, logger=library_folder.__name__):
        assert _look(folder_api, project_id=project).status_code == 200

    assert _row(db_uri=db_uri, page_id=page.page_id) is not None
    assert [record for record in caplog.records
            if getattr(record, "event", None) == "factory_library_folder_ignored_page_kept"] == []


def test_the_plan_offers_no_project_note_the_ignore_files_name(
    folder_api, factory_work_item_project, notes,
):
    """A top-level state.md that the folder's ignore files name is neither
    walked nor offered for hand-over; the README beside it still is."""
    _put(folder=notes, path="README.md", body=b"# Notes\n")
    _put(folder=notes, path="state.md", body=b"# State\n")
    _put(folder=notes, path=".gitignore", body=b"/state.md\n")

    offers = _plan(folder_api, project_id=factory_work_item_project, folder=notes).json()["project_page_files"]

    assert [offer["path"] for offer in offers] == ["README.md"]


def test_a_project_note_stays_when_its_file_is_ignored(folder_api, factory_home, factory_work_item_project, notes):
    """A top-level README.md the Save hands over is the project's README,
    which stays whatever the ignore files name; a ``source`` page beside it
    goes. The README's versions are rewritten as an outside writer's, so
    only its kind keeps it, not the hand-over's version by the user."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    _put(folder=notes, path="README.md", body=b"# Notes\n")
    _put(folder=notes, path="draft.md", body=b"# Draft\n")
    offers = _plan(folder_api, project_id=project, folder=notes).json()["project_page_files"]
    assert [offer["path"] for offer in offers] == ["README.md"]
    assert _save_handing_over(folder_api, project_id=project, folder=notes, offers=offers).status_code == 200
    listed = _pages(db_uri=db_uri, project_id=project)
    assert {path: page.kind for path, page in listed.items()} == {"README.md": "readme", "draft.md": "source"}
    with write_transaction(db_uri=db_uri) as session:
        for version in session.exec(select(PageVersionRow).where(PageVersionRow.page_id == listed["README.md"].page_id)):
            version.actor = PageActor(kind="external", id=None).model_dump()
            session.add(version)
    _put(folder=notes, path=".coworkignore", body=b"*.md\n")

    assert _look(folder_api, project_id=project).status_code == 200

    pages = _pages(db_uri=db_uri, project_id=project)
    assert {path: page.kind for path, page in pages.items()} == {"README.md": "readme"}


def test_a_page_a_save_found_at_its_own_path_stays_when_its_file_is_ignored(
    folder_api, factory_home, factory_work_item_project, notes,
):
    """A page Cowork made whose file the Save found in place has the
    person's file, but its path names its own page id, so no listing made
    it, and it stays, even when each of its versions is an outside
    writer's."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    page_id = _store_page(db_uri=db_uri, project_id=project, kind="source", body=b"# Mine\n")
    path = _row(db_uri=db_uri, page_id=page_id).path
    _put(folder=notes, path=path, body=b"# Mine\n")
    assert _save(folder_api, project_id=project, folder=notes).status_code == 200
    with write_transaction(db_uri=db_uri) as session:
        for version in session.exec(select(PageVersionRow).where(PageVersionRow.page_id == page_id)):
            version.actor = PageActor(kind="external", id=None).model_dump()
            session.add(version)
    _put(folder=notes, path=".coworkignore", body=b"*.md\n")

    assert _look(folder_api, project_id=project).status_code == 200

    assert (_row(db_uri=db_uri, page_id=page_id).file_origin, (notes / path).read_bytes()) == ("folder", b"# Mine\n")


def _two_ignored_listed_pages(*, client: TestClient, db_uri: str, project_id: str, notes: Path) -> set[str]:
    """Save the folder with two evidence files listed as pages, open each so
    it keeps its file as version 1, then name their folder in its
    ``.coworkignore``, and answer the two pages' ids."""
    for path in ("analysis/r1/a.md", "analysis/r1/b.md"):
        _put(folder=notes, path=path, body=b"# Evidence\n\nRaw output.\n")
    assert _save(client, project_id=project_id, folder=notes).json()["listed"] == 2
    ids = {page.page_id for page in _pages(db_uri=db_uri, project_id=project_id).values()}
    for page_id in ids:
        assert client.get(f"{FACTORY_LIBRARY_PAGES_PATH}/{page_id}").json()["version"] == 1
    _put(folder=notes, path=".coworkignore", body=b"analysis/\n")
    return ids


def _list(*, db_uri: str, project_id: str, **options) -> None:
    library_folder.list_library_folder(db_uri=db_uri, project_id=UUID(project_id), owner_user_id=OWNER, **options)


def test_an_ignored_path_matches_a_page_by_its_key_under_the_folders_rule(
    folder_api, factory_home, factory_work_item_project, notes,
):
    """The walk records an ignored path in the spelling it has on disk, and
    it matches a page's ``path_key`` once keyed under the folder's rule, so
    on a volume that folds case a page goes whatever case the name has."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    _put(folder=notes, path="analysis/r1/e.md", body=b"# Evidence\n")
    _put(folder=notes, path="notes/f.md", body=b"# F\n")
    assert _save(folder_api, project_id=project, folder=notes).json()["listed"] == 2
    walk = library_folder.FolderWalk(ignored_files=["NOTES/F.MD"], ignored_folders=["ANALYSIS"])

    def ignored(*, names: NameFolding) -> list[str]:
        return library_folder._ignored_page_ids(db_uri=db_uri, project_id=UUID(project), walk=walk, names=names)

    pages = _pages(db_uri=db_uri, project_id=project)
    assert sorted(ignored(names=NameFolding(case=True))) == sorted(page.page_id for page in pages.values())
    assert ignored(names=NameFolding(case=False)) == []


@pytest.mark.parametrize("stopped", [True, False])
def test_a_listing_whose_walk_a_stop_ended_removes_no_page(
    folder_api, factory_home, factory_work_item_project, notes, stopped,
):
    """A walk a stop ended may have missed a ``!`` pattern deeper down, so
    its listing removes nothing; the same walk run to its end removes the
    page."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    ids = _two_ignored_listed_pages(client=folder_api, db_uri=db_uri, project_id=project, notes=notes)

    _list(db_uri=db_uri, project_id=project,
          walk=library_folder.FolderWalk(ignored_folders=["analysis"], stopped=stopped))

    left = {page.page_id for page in _pages(db_uri=db_uri, project_id=project).values()}
    assert left == (ids if stopped else set())


@pytest.mark.parametrize("limit", ["markdown_files", "entries"])
def test_a_listing_whose_walk_is_over_a_limit_still_removes_the_ignored_page(
    folder_api, factory_home, factory_work_item_project, notes, limit,
):
    """A walk over a limit still recorded every ignored path it passed, so
    its listing removes the ignored listed-only pages as a full walk would."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    _two_ignored_listed_pages(client=folder_api, db_uri=db_uri, project_id=project, notes=notes)
    counts = {"markdown_files": library_folder.LIBRARY_FOLDER_FILE_LIMIT + 1} if limit == "markdown_files" else {
        "entries": library_folder.LIBRARY_FOLDER_WALK_ENTRY_LIMIT + 1}
    walk = library_folder.FolderWalk(ignored_folders=["analysis"], **counts)
    assert walk.over_limit == ("markdown_files" if limit == "markdown_files" else "entries")

    _list(db_uri=db_uri, project_id=project, walk=walk)

    assert _pages(db_uri=db_uri, project_id=project) == {}


def test_the_start_listing_removes_an_ignored_listed_page_and_its_file_stays(
    folder_api, factory_home, factory_work_item_project, notes,
):
    """The sidecar's start listing removes an ignored listed-only page as
    Look for new files does, and leaves its file byte for byte."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    _two_ignored_listed_pages(client=folder_api, db_uri=db_uri, project_id=project, notes=notes)
    files = [notes / "analysis/r1/a.md", notes / "analysis/r1/b.md"]
    before = {file: _identity(file=file) for file in files}

    library_folder.list_library_folders_at_start(db_uri=db_uri)

    assert _pages(db_uri=db_uri, project_id=project) == {}
    assert {file: _identity(file=file) for file in files} == before


def test_a_stop_ends_the_removals_before_their_next_batch(
    folder_api, factory_home, factory_work_item_project, notes, monkeypatch,
):
    db_uri, project = factory_home.db_uri, factory_work_item_project
    ids = _two_ignored_listed_pages(client=folder_api, db_uri=db_uri, project_id=project, notes=notes)
    monkeypatch.setattr(library_folder, "LISTING_BATCH_PAGES", 1)
    stop = threading.Event()
    delete_page = library_purge.delete_page

    def delete_then_stop(**options):
        delete_page(**options)
        stop.set()

    monkeypatch.setattr(library_purge, "delete_page", delete_then_stop)

    _list(db_uri=db_uri, project_id=project, stop=stop)

    left = {page.page_id for page in _pages(db_uri=db_uri, project_id=project).values()}
    assert len(left) == 1 and left < ids


def test_a_folder_saved_again_since_the_walk_keeps_every_page(
    folder_api, factory_home, factory_work_item_project, notes, tmp_path, monkeypatch,
):
    """The removals read the folder's row again in their write, and a
    folder row that names another folder since the walk removes nothing,
    since its ignore files may name other paths."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    ids = _two_ignored_listed_pages(client=folder_api, db_uri=db_uri, project_id=project, notes=notes)
    ignored_page_ids = library_folder._ignored_page_ids

    def saved_again_after_the_read(**options):
        found = ignored_page_ids(**options)
        with write_transaction(db_uri=db_uri) as session:
            row = session.get(FactoryProjectLibraryFolder, UUID(project))
            row.folder = str(tmp_path / "elsewhere")
            session.add(row)
        return found

    monkeypatch.setattr(library_folder, "_ignored_page_ids", saved_again_after_the_read)

    _list(db_uri=db_uri, project_id=project)

    assert {page.page_id for page in _pages(db_uri=db_uri, project_id=project).values()} == ids


def test_a_page_whose_removal_fails_stays_whole_and_the_others_go(
    folder_api, factory_home, factory_work_item_project, notes, monkeypatch, caplog,
):
    """A delete that fails part way is undone to its savepoint, so its page
    keeps its row and its versions, the failure is logged, and the next
    page still goes."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    _two_ignored_listed_pages(client=folder_api, db_uri=db_uri, project_id=project, notes=notes)
    delete_page = library_purge.delete_page
    failed: list[str] = []

    def delete_then_fail_once(*, session, page, **options):
        delete_page(session=session, page=page, **options)
        if not failed:
            failed.append(page.page_id)
            raise OSError(errno.EIO, "the disk failed")

    monkeypatch.setattr(library_purge, "delete_page", delete_then_fail_once)

    with caplog.at_level(logging.WARNING, logger=library_folder.__name__):
        _list(db_uri=db_uri, project_id=project)

    assert [page.page_id for page in _pages(db_uri=db_uri, project_id=project).values()] == failed
    assert factory_home.rows(sql="SELECT COUNT(*) FROM page_versions WHERE page_id = ?", parameters=tuple(failed)) == [
        (1,),
    ]
    assert [(record.page_id, record.error_class) for record in caplog.records
            if getattr(record, "event", None) == "factory_library_folder_ignored_page_kept"] == [(failed[0], "OSError")]


# --- Concurrency and timing --------------------------------------------------


def test_concurrent_listings_never_make_two_pages_for_one_file(factory_home, factory_work_item_project, notes, monkeypatch):
    for index in range(40):
        _put(folder=notes, path=f"n/{index}.md", body=f"# {index}\n".encode())
    _set_folder(db_uri=factory_home.db_uri, project_id=factory_work_item_project, folder=notes)
    both_read = threading.Barrier(2, timeout=10)
    known = library_folder._known

    def read_together(**options):
        found = known(**options)
        # Each listing has read what the store holds before either writes.
        both_read.wait()
        return found

    monkeypatch.setattr(library_folder, "_known", read_together)
    results: list[int] = []
    errors: list[BaseException] = []

    def listing() -> None:
        try:
            results.append(library_folder.list_library_folder(
                db_uri=factory_home.db_uri, project_id=UUID(factory_work_item_project), owner_user_id=OWNER,
            ).listed)
        except BaseException as error:
            # Raised in the thread, it would reach pytest only as a warning.
            errors.append(error)

    threads = [threading.Thread(target=listing, daemon=True) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
        assert not thread.is_alive(), "a listing still runs after 30 seconds"

    assert errors == []
    assert sorted(results) == [0, 40]
    assert factory_home.rows(sql="SELECT COUNT(*), COUNT(DISTINCT path_key) FROM library_pages") == [(40, 40)]


def test_a_listing_commits_each_batch_of_pages_in_a_write_of_its_own(
    factory_home, factory_work_item_project, notes, monkeypatch,
):
    """A listing writes its pages a batch of at most ``LISTING_BATCH_PAGES`` at a time, each batch in a write of
    its own. A write that fails keeps the batches before it, and the next listing adds only the rest, each file
    once."""
    monkeypatch.setattr(library_folder, "LISTING_BATCH_PAGES", 4)
    for index in range(9):
        _put(folder=notes, path=f"area {index % 3}/note {index}.md", body=f"# Note {index}\n".encode())
    _set_folder(db_uri=factory_home.db_uri, project_id=factory_work_item_project, folder=notes)
    batch = library_folder._list_batch
    sizes: list[int] = []

    def the_second_fails(**options):
        sizes.append(len(options["batch"]))
        if len(sizes) == 2:
            raise OperationalError("INSERT", {}, sqlite3.OperationalError("database or disk is full"))
        batch(**options)

    def listing() -> library_folder.LibraryFolderListed:
        return library_folder.list_library_folder(
            db_uri=factory_home.db_uri, project_id=UUID(factory_work_item_project), owner_user_id=OWNER,
        )

    with monkeypatch.context() as patch:
        patch.setattr(library_folder, "_list_batch", the_second_fails)
        with pytest.raises(OperationalError):
            listing()

    assert sizes == [4, 4]
    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_pages") == [(4,)]
    assert listing().listed == 5
    assert factory_home.rows(sql="SELECT COUNT(*), COUNT(DISTINCT path_key) FROM library_pages") == [(9, 9)]


#: About as many notes as the folder the listing's time is bounded for.
_NOTES_TO_LIST = 4500
#: The longest a Save or a listing of ``_NOTES_TO_LIST`` notes may take.
_LISTING_SECONDS = 30


def test_a_folder_of_about_4500_notes_lists_within_30_seconds_and_lists_none_again(
    folder_api, factory_home, factory_work_item_project, notes,
):
    """A notes folder of about 4,500 notes, in folders of a hundred, lists each note as a page within 30
    seconds of the Save, and a Look for new files right after it lists none, as fast."""
    for index in range(_NOTES_TO_LIST):
        _put(folder=notes, path=f"{index // 100:02}/note {index}.md", body=f"# Note {index}\n\nA line.\n".encode())
    project = factory_work_item_project

    started = time.perf_counter()
    saved = _save(folder_api, project_id=project, folder=notes)
    save_seconds = time.perf_counter() - started
    started = time.perf_counter()
    looked = _look(folder_api, project_id=project)
    look_seconds = time.perf_counter() - started

    assert (saved.status_code, saved.json()["listed"]) == (200, _NOTES_TO_LIST)
    assert (looked.status_code, looked.json()["listed"]) == (200, 0)
    assert save_seconds < _LISTING_SECONDS, f"the Save took {save_seconds:.1f} s"
    assert look_seconds < _LISTING_SECONDS, f"the Look took {look_seconds:.1f} s"
    assert factory_home.rows(sql="SELECT COUNT(*), COUNT(DISTINCT path_key) FROM library_pages") == [
        (_NOTES_TO_LIST, _NOTES_TO_LIST),
    ]


def _listed_at(*, factory_home) -> str | None:
    [(listed_at,)] = factory_home.rows(sql="SELECT listed_at FROM factory_project_library_folders")
    return listed_at


@pytest.mark.parametrize(("stop_at", "pages", "taken"), [
    # The batches stop before the fifth file.
    pytest.param("after-the-first-write", 4, 4, id="after-the-first-write"),
    # Taking up the last file closes the third batch, whose write doesn't run.
    pytest.param("while-the-last-file-is-taken", 8, 9, id="while-the-last-file-is-taken"),
])
def test_a_stop_ends_the_listing_before_its_next_file_or_write_and_the_next_listing_lists_the_rest(
    factory_home, factory_work_item_project, notes, monkeypatch, stop_at, pages, taken,
):
    """A shutdown sets the start listing's stop, which the listing checks
    before it takes up each file and before each batch's write. The batches
    written stay, ``listed_at`` stays as it was, since files are left
    unlisted, and the next listing lists the rest."""
    monkeypatch.setattr(library_folder, "LISTING_BATCH_PAGES", 4)
    for index in range(9):
        _put(folder=notes, path=f"note {index}.md", body=f"# Note {index}\n".encode())
    _set_folder(db_uri=factory_home.db_uri, project_id=factory_work_item_project, folder=notes)
    stop = threading.Event()
    read = []
    file_state, list_batch = library_folder._unread_file_state, library_folder._list_batch

    def taking(*, stamp):
        read.append(stamp)
        if stop_at == "while-the-last-file-is-taken" and len(read) == 9:
            stop.set()
        return file_state(stamp=stamp)

    def writing(**options):
        list_batch(**options)
        if stop_at == "after-the-first-write":
            stop.set()

    monkeypatch.setattr(library_folder, "_unread_file_state", taking)
    monkeypatch.setattr(library_folder, "_list_batch", writing)

    stopped = library_folder.list_library_folder(
        db_uri=factory_home.db_uri, project_id=UUID(factory_work_item_project), owner_user_id=OWNER, stop=stop,
    )

    assert (stopped.listed, len(read)) == (pages, taken)
    assert len(_pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project)) == pages
    assert _listed_at(factory_home=factory_home) is None
    monkeypatch.setattr(library_folder, "_list_batch", list_batch)
    rest = library_folder.list_library_folder(
        db_uri=factory_home.db_uri, project_id=UUID(factory_work_item_project), owner_user_id=OWNER,
    )
    assert rest.listed == 9 - pages
    assert len(_pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project)) == 9
    assert _listed_at(factory_home=factory_home) is not None


@pytest.mark.parametrize("stopped_folder_holds_a_file", [True, False])
def test_a_stop_ends_the_walk_before_its_next_entry_or_folder(notes, monkeypatch, stopped_folder_holds_a_file):
    """The walk checks the stop before each entry it counts and before each
    folder it opens, so it enters no folder after the stop and counts no
    file there."""
    for path in ("top.md", "a/one.md", "c/three.md"):
        _put(folder=notes, path=path, body=b"# Note\n")
    (notes / "b").mkdir()
    if stopped_folder_holds_a_file:
        _put(folder=notes, path="b/two.md", body=b"# Note\n")
    stop = threading.Event()
    opened = []
    open_pinned_child = library_folder.open_pinned_child

    def opening(pinned, name, **options):
        opened.append(name)
        if name == "b":
            stop.set()
        return open_pinned_child(pinned, name, **options)

    monkeypatch.setattr(library_folder, "open_pinned_child", opening)

    walk = library_folder.walk_library_folder(folder=notes, stop=stop)

    assert (walk.stopped, opened) == (True, ["a", "b"])
    assert [file.path for file in walk.files] == ["a/one.md", "top.md"]


def test_a_listing_whose_walk_a_stop_ends_writes_nothing(factory_home, factory_work_item_project, notes, monkeypatch):
    """A walk the stop ended can't tell whether the folder is over a limit,
    so its listing writes no page and leaves the setting's limit and
    ``listed_at`` as they were. It never reads what the store holds or asks
    the volume about a file the walk found before the stop, since it lists
    none of them."""
    for path in ("top.md", "a/one.md", "b/two.md"):
        _put(folder=notes, path=path, body=b"# Note\n")
    _set_folder(db_uri=factory_home.db_uri, project_id=factory_work_item_project, folder=notes)
    with write_transaction(db_uri=factory_home.db_uri) as session:
        row = session.get(FactoryProjectLibraryFolder, UUID(factory_work_item_project))
        row.over_limit, row.over_limit_at = "markdown_files", datetime(2026, 12, 4, tzinfo=UTC)
        session.add(row)
    before = factory_home.rows(sql="SELECT over_limit, over_limit_at, listed_at FROM factory_project_library_folders")
    stop = threading.Event()
    open_pinned_child, walk_library_folder = library_folder.open_pinned_child, library_folder.walk_library_folder
    read_known = library_folder._known
    published, walks, known = [], [], []

    def opening(pinned, name, **options):
        stop.set()
        return open_pinned_child(pinned, name, **options)

    def walking(**options):
        walks.append(walk_library_folder(**options))
        return walks[-1]

    def knowing(**options):
        known.append(options)
        return read_known(**options)

    monkeypatch.setattr(library_folder, "open_pinned_child", opening)
    monkeypatch.setattr(library_folder, "walk_library_folder", walking)
    monkeypatch.setattr(library_folder, "_known", knowing)
    monkeypatch.setattr(
        library_folder, "notifier_for",
        lambda *, db_uri: SimpleNamespace(publish_state_change=lambda: published.append(db_uri)),
    )

    listed = library_folder.list_library_folder(
        db_uri=factory_home.db_uri, project_id=UUID(factory_work_item_project), owner_user_id=OWNER, stop=stop,
    )

    assert listed == library_folder.LibraryFolderListed()
    # The walk counted ``top.md`` before it opened ``a``, where the stop came.
    assert [(walk.stopped, [file.path for file in walk.files]) for walk in walks] == [(True, ["top.md"])]
    assert known == []
    assert _pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project) == {}
    assert factory_home.rows(
        sql="SELECT over_limit, over_limit_at, listed_at FROM factory_project_library_folders",
    ) == before
    assert published == []


# --- The start listing -------------------------------------------------------


def test_the_start_lists_only_the_folders_the_sidecars_owner_saved(
    factory_home, factory_work_item_project, add_factory_project, tmp_path, monkeypatch, caplog,
):
    mine, theirs, gone = (tmp_path / name for name in ("mine", "theirs", "gone"))
    _put(folder=mine, path="a.md", body=b"# A\n")
    _put(folder=theirs, path="b.md", body=b"# B\n")
    beta, gamma = add_factory_project(name="beta"), add_factory_project(name="gamma")
    _set_folder(db_uri=factory_home.db_uri, project_id=factory_work_item_project, folder=mine)
    _set_folder(db_uri=factory_home.db_uri, project_id=beta, folder=theirs, owner="someone else")
    # A folder the user moved away: its listing fails, and the others still list.
    _set_folder(db_uri=factory_home.db_uri, project_id=gamma, folder=gone)

    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "")
    get_app_settings.cache_clear()
    # A signed-out sidecar, and a store other than the one it serves, list nothing.
    library_folder.list_library_folders_at_start(db_uri=factory_home.db_uri)
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    library_folder.list_library_folders_at_start(db_uri=f"sqlite:///{tmp_path / 'another.db'}")
    assert factory_home.rows(sql="SELECT COUNT(*) FROM library_pages") == [(0,)]

    with caplog.at_level("WARNING", logger=library_folder.__name__):
        library_folder.list_library_folders_at_start(db_uri=factory_home.db_uri)

    assert factory_home.rows(sql="SELECT project_id, path FROM library_pages") == [(factory_work_item_project, "a.md")]
    assert [
        (record.event, record.project_id, record.reason) for record in caplog.records
        if record.name == library_folder.__name__
    ] == [("factory_library_folder_start_failed", gamma, "library_folder_not_found")]


@pytest.mark.sqlite_only
async def test_the_lifespan_lists_the_owners_folders_beside_the_port(boot, factory_home, monkeypatch):  # noqa: F811
    from cowork.factory import ask_broker, environment, lineage, pr_worker

    app, _order, _probe = boot()
    store = factory_home.db_uri
    lineage.run_factory_migrations(db_uri=store)
    monkeypatch.setattr(server, "run_dev_setup", lambda: store)
    monkeypatch.setattr(ask_broker, "get_ask_broker", lambda *, db_uri: SimpleNamespace(recover=lambda: None))
    loop = asyncio.get_running_loop()
    listed = asyncio.Event()
    runs = []

    def listing(*, db_uri, stop):
        runs.append(db_uri)
        loop.call_soon_threadsafe(listed.set)

    monkeypatch.setattr(library_folder, "list_library_folders_at_start", listing)
    monkeypatch.setattr(pr_worker, "follow_work_item_prs", lambda *, db_uri: asyncio.sleep(0))
    monkeypatch.setattr(environment, "factory_owner_user_id", lambda: None)
    async with server.lifespan(app):
        await asyncio.sleep(0.05)
    assert runs == []

    monkeypatch.setattr(environment, "factory_owner_user_id", lambda: OWNER)
    async with server.lifespan(app):
        await asyncio.wait_for(listed.wait(), 3)
    assert runs == [store]


# --- What a killed write leaves ----------------------------------------------


def _staged(*, of: str) -> str:
    """A name ``dir_atomic_write`` gives its staged copy of the file ``of``."""
    return f"{paths._staged_copy_prefix(of)}{uuid4().hex[:16]}.tmp"


def _write_check_file(*, accented: bool = False, form: str = "NFC") -> str:
    """A name a write check gives a file it makes, or its accented twin's in ``form``."""
    name = f".cowork-write-check-{uuid4().hex}"
    return unicodedata.normalize(form, f"{name}-\u00e9") if accented else name


class _Killed(NamedTuple):
    """A saved notes folder with a finding Cowork copied there, a note of the person's that a listing listed, and
    a pasted image the store holds for the project."""

    finding: Path
    image: str


def _killed_scene(*, folder_api, factory_home, project_id: str, notes: Path) -> _Killed:
    page_id = _store_page(db_uri=factory_home.db_uri, project_id=project_id, kind="findings")
    _put(folder=notes, path="journal/monday.md", body=b"# Monday\n")
    assert _save(folder_api, project_id=project_id, folder=notes).status_code == 200
    image = f"{uuid4().hex}.png"
    _put(folder=factory_home.home / "library" / project_id / "images", path=image, body=SHOT)
    return _Killed(finding=Path(_row(db_uri=factory_home.db_uri, page_id=page_id).path), image=image)


@pytest.mark.sqlite_only
def test_the_start_removes_what_a_killed_write_left_in_a_library_folder_and_nothing_else(
    folder_api, factory_home, factory_work_item_project, notes,
):
    """A sidecar killed inside a publish leaves a staged copy beside the page's file, one killed inside an image's
    copy leaves one in ``images/``, and a Save killed inside its write check leaves its files at the top of a
    folder that a later Save saves. The listing and the watcher skip hidden names, but git lists each one as a new
    file, so the next start removes them. It removes only names Cowork alone makes, each while it is a regular
    file with one name, and leaves alone a name shaped like a staged copy of a file no page holds there, a write
    check's name below the folder's top or as a folder, and a name no write check gives."""
    scene = _killed_scene(
        folder_api=folder_api, factory_home=factory_home, project_id=factory_work_item_project, notes=notes,
    )
    monday = _pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project)["journal/monday.md"]
    assert folder_api.get(f"{FACTORY_LIBRARY_PAGES_PATH}/{monday.page_id}").json()["version"] == 1
    _save_page(db_uri=factory_home.db_uri, page_id=monday.page_id, body=b"# A new Monday entry\n")
    pages = {
        scene.finding.parent / _staged(of=scene.finding.name): scene.finding,
        Path("journal") / _staged(of="monday.md"): Path(monday.path),
    }
    left = {
        *pages,
        Path("images") / _staged(of=scene.image),
        Path(_write_check_file()),
        Path(_write_check_file(accented=True)),
        Path(_write_check_file(accented=True, form="NFD")),
    }
    kept = {
        Path(_staged(of="draft.md")),
        Path("journal") / _staged(of=scene.finding.name),
        Path("journal") / _write_check_file(),
        Path(f".cowork-write-check-{uuid4().hex.upper()}"),
        Path(f".cowork-write-check-{uuid4().hex[:31]}"),
    }
    for path in (*left, *kept):
        body = (notes / pages[path]).read_bytes() if path in pages else b"left by a killed write"
        _put(folder=notes, path=str(path), body=body)
    (notes / _write_check_file()).mkdir()
    before = _tree(folder=notes)

    start.after_public_migrations(db_uri=factory_home.db_uri)

    assert _tree(folder=notes) == {path: body for path, body in before.items() if Path(path) not in left}


@pytest.mark.sqlite_only
def test_the_start_removes_the_staged_copy_of_a_pasted_image_that_is_listed_as_a_page(
    folder_api, factory_home, factory_work_item_project, notes,
):
    """A Save killed inside a pasted image's copy leaves a staged copy cut short, and a later Save copies the image,
    which then lists as a page. The start still removes the staged copy, and never gives it a visible name as it
    does a copy of a page's file that may hold the person's edit."""
    scene = _killed_scene(
        folder_api=folder_api, factory_home=factory_home, project_id=factory_work_item_project, notes=notes,
    )
    _put(folder=notes, path=f"images/{scene.image}", body=SHOT)
    assert _look(folder_api, project_id=factory_work_item_project).json()["listed"] == 1
    _put(folder=notes, path=f"images/{_staged(of=scene.image)}", body=SHOT[:100])

    start.after_public_migrations(db_uri=factory_home.db_uri)

    assert _tree(folder=notes / "images") == {scene.image: SHOT}


@POSIX_ONLY
def test_the_start_removes_a_staged_name_left_as_a_second_name_of_the_page_s_file_and_no_link_or_other_name(
    folder_api, factory_home, factory_work_item_project, notes, tmp_path,
):
    """A publish that makes a new file links its staged copy at the page's name and then unlinks the staged name,
    so a kill between the two leaves the staged name as the file's second name. The start removes it and keeps the
    page's file. A staged name that is a second name of any other file stays, as the person's own hard link does,
    and so does a symbolic link at a staged copy's or a write check's name."""
    scene = _killed_scene(
        folder_api=folder_api, factory_home=factory_home, project_id=factory_work_item_project, notes=notes,
    )
    finding = notes / scene.finding
    second = finding.with_name(_staged(of=finding.name))
    os.link(finding, second)
    elsewhere = _put(folder=tmp_path, path="elsewhere.md", body=b"# Elsewhere\n")
    theirs = finding.with_name(_staged(of=finding.name))
    os.link(elsewhere, theirs)
    links = [finding.with_name(_staged(of=finding.name)), notes / _write_check_file()]
    for link in links:
        link.symlink_to(elsewhere)
    body = finding.read_bytes()

    library_folder.remove_leftover_files_at_start(db_uri=factory_home.db_uri)

    assert not second.exists()
    assert (finding.read_bytes(), os.lstat(finding).st_nlink) == (body, 1)
    assert theirs.read_bytes() == b"# Elsewhere\n"
    assert all(link.is_symlink() for link in links)


@pytest.mark.sqlite_only
def test_the_start_removes_a_leftover_only_while_it_holds_the_writer_lock(
    folder_api, factory_home, factory_work_item_project, notes, monkeypatch,
):
    """Every publish and every write check runs under SQLite's writer lock, so the sweep takes that lock before
    it removes a file, and never removes another sidecar's staged copy in the middle of its write."""
    assert _save(folder_api, project_id=factory_work_item_project, folder=notes).status_code == 200
    leftover = _put(folder=notes, path=_write_check_file(), body=b"")
    database = db_session.sqlite_database_file(db_uri=factory_home.db_uri)
    unlink = library_folder.dir_unlink
    writer_free: list[bool] = []

    def while_the_writer_is_held(pinned, name):
        probe = sqlite3.connect(database, timeout=0)
        try:
            probe.execute("BEGIN IMMEDIATE")
            writer_free.append(True)
            probe.rollback()
        except sqlite3.OperationalError:
            writer_free.append(False)
        finally:
            probe.close()
        unlink(pinned, name)

    monkeypatch.setattr(library_folder, "dir_unlink", while_the_writer_is_held)

    library_folder.remove_leftover_files_at_start(db_uri=factory_home.db_uri)

    assert writer_free == [False]
    assert not leftover.exists()


def _sweep_records(caplog) -> list[tuple[str, str, str | int]]:
    """Each warning the sweep logged: its event, its project and its error's class or count of unread folders."""
    return [
        (record.event, record.project_id, getattr(record, "error_class", getattr(record, "unread_folders", None)))
        for record in caplog.records if record.name == library_folder.__name__
    ]


@pytest.mark.sqlite_only
def test_the_start_keeps_an_edit_displaced_by_a_swap_beside_the_log(
    folder_api, factory_home, factory_work_item_project, notes,
):
    """The publish swapped the new Log into place but died before checking the displaced file. Its hidden
    name holds the editor's only copy. The Log has no Delete, so startup must give the edit a visible name.
    A second copy holds only an external version. Only the copy of the coordinator's save may go."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    original = b"# Log\n\nOriginal entry.\n"
    log = _put(folder=notes, path="log.md", body=original)
    save_handing_over(db_uri=db_uri, project_id=project, folder=notes)
    page_id = _pages(db_uri=db_uri, project_id=project)[log.name].page_id
    head = b"# Log\n\nCoordinator entry.\n"
    edit = b"# Log\n\nSaved while the coordinator published.\n"
    # The hand-over keeps the original as the person's version too, so an outside edit Cowork kept stands in for a
    # text only an outside writer wrote.
    outside = b"# Log\n\nA teammate's entry.\n"
    with write_transaction(db_uri=db_uri) as session:
        page = session.get(LibraryPageRow, page_id)
        assert page is not None and page.kind == "log"
        for body, actor in ((outside, PageActor(kind="external", id=None)), (head, PageActor(kind="session", id="coordinator"))):
            library._save_version(
                session=session, page=page, body=body, actor=actor, base_version=page.head_version,
                at=datetime.now(UTC),
            )
    log.write_bytes(head)
    for body in (edit, outside, head):
        log.with_name(_staged(of=log.name)).write_bytes(body)

    start.after_public_migrations(db_uri=db_uri)

    assert _row(db_uri=db_uri, page_id=page_id).pending_version is None
    assert log.read_bytes() == head
    beside = [entry for entry in notes.iterdir() if entry != log]
    assert len(beside) == 2
    assert all(paths.is_kept_name(entry.name, of=log.name) for entry in beside)
    assert {entry.read_bytes() for entry in beside} == {edit, outside}


def test_the_start_checks_the_next_copy_after_a_staged_file_disappears(
    folder_api, factory_home, factory_work_item_project, notes, monkeypatch,
):
    """An editor removed the first staged copy after the scan. The next one still needs checking."""
    scene = _killed_scene(
        folder_api=folder_api, factory_home=factory_home, project_id=factory_work_item_project, notes=notes,
    )
    finding = notes / scene.finding
    for _ in range(2):
        finding.with_name(_staged(of=finding.name)).write_bytes(finding.read_bytes())
    scan = library_folder.staged_copies

    def remove_first(entries, *, of):
        copies = scan(entries, of=of)
        if copies:
            finding.with_name(next(iter(copies))).unlink()
        return copies

    monkeypatch.setattr(library_folder, "staged_copies", remove_first)
    library_folder.remove_leftover_files_at_start(db_uri=factory_home.db_uri)

    assert list(finding.parent.iterdir()) == [finding]


def test_the_start_sweeps_other_pages_after_an_invalid_stored_path(
    folder_api, factory_home, factory_work_item_project, notes, caplog,
):
    """An unplaceable page must not block cleanup of a valid page in the same project."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    scene = _killed_scene(folder_api=folder_api, factory_home=factory_home, project_id=project, notes=notes)
    monday = _pages(db_uri=db_uri, project_id=project)["journal/monday.md"]
    with write_transaction(db_uri=db_uri) as session:
        page = session.get(LibraryPageRow, monday.page_id)
        assert page is not None
        page.path = "area/.hidden.md"
    finding = notes / scene.finding
    staged = finding.with_name(_staged(of=finding.name))
    staged.write_bytes(finding.read_bytes())

    with caplog.at_level("WARNING", logger=library_folder.__name__):
        library_folder.remove_leftover_files_at_start(db_uri=db_uri)

    assert not staged.exists()
    assert _sweep_records(caplog) == []


def test_the_start_skips_a_project_whose_folder_row_disappeared(factory_home):
    """The folder row can go between the startup query and the project's write."""
    store = library.store_library_folder(db_uri=factory_home.db_uri)
    with write_transaction(db_uri=factory_home.db_uri) as session:
        assert library_folder._remove_leftover_files_in_transaction(
            session=session, store=store, project_id=uuid4(),
        ) == 0


@PERMISSION_BITS
def test_a_folder_the_start_can_t_read_keeps_its_leftover_and_the_projects_other_folders_are_swept(
    folder_api, factory_home, factory_work_item_project, notes, caplog,
):
    """A folder of the project that the sidecar may not read is counted and logged, the next start tries it again,
    and the sweep goes on to the project's other folders."""
    scene = _killed_scene(
        folder_api=folder_api, factory_home=factory_home, project_id=factory_work_item_project, notes=notes,
    )
    swept = _put(
        folder=notes, path=str(scene.finding.parent / _staged(of=scene.finding.name)),
        body=(notes / scene.finding).read_bytes(),
    )
    unread = _put(folder=notes, path=f"journal/{_staged(of='monday.md')}", body=b"")
    (notes / "journal").chmod(0)
    try:
        with caplog.at_level("WARNING", logger=library_folder.__name__):
            library_folder.remove_leftover_files_at_start(db_uri=factory_home.db_uri)
    finally:
        (notes / "journal").chmod(0o755)

    assert _sweep_records(caplog) == [("factory_library_folder_leftovers_unread", factory_work_item_project, 1)]
    assert not swept.exists()
    assert unread.exists()


def _leftover_per_project(*, db_uri: str, folders: dict[str, Path]) -> dict[str, Path]:
    """Save each project's folder, and leave a write check's file at its top, as a Save killed inside its write
    check leaves it. Answers each project's leftover."""
    leftovers = {}
    for project_id, folder in folders.items():
        leftovers[project_id] = _put(folder=folder, path=_write_check_file(), body=b"")
        _set_folder(db_uri=db_uri, project_id=project_id, folder=folder)
    return leftovers


@pytest.mark.sqlite_only
def test_a_failed_sweep_of_one_project_is_logged_and_the_start_and_the_other_projects_sweeps_go_on(
    factory_home, factory_work_item_project, add_factory_project, tmp_path, monkeypatch, caplog,
):
    """An error of one project's sweep that nothing names, such as a bug, logs its class, and neither stops the
    start nor the sweep of the next project."""
    leftovers = _leftover_per_project(db_uri=factory_home.db_uri, folders={
        factory_work_item_project: tmp_path / "mine", add_factory_project(name="beta"): tmp_path / "theirs",
    })
    sweep, swept = library_folder._remove_leftover_files_in_transaction, []

    def fails_for_the_first(*, session, store, project_id):
        swept.append(str(project_id))
        if len(swept) == 1:
            raise RuntimeError("an error of the sweep")
        return sweep(session=session, store=store, project_id=project_id)

    monkeypatch.setattr(library_folder, "_remove_leftover_files_in_transaction", fails_for_the_first)

    with caplog.at_level("WARNING", logger=library_folder.__name__):
        start.after_public_migrations(db_uri=factory_home.db_uri)

    failed, other = swept
    assert _sweep_records(caplog) == [("factory_library_folder_leftovers_failed", failed, "RuntimeError")]
    assert leftovers[failed].exists()
    assert not leftovers[other].exists()


@pytest.mark.sqlite_only
def test_a_writer_another_process_holds_stops_the_sweep_until_the_next_start(
    factory_home, factory_work_item_project, add_factory_project, tmp_path, monkeypatch, caplog,
):
    """While another process holds SQLite's writer past the busy timeout, the sweep logs it once and stops, since
    each other project's sweep would wait for the same writer. The next start removes what is left."""
    leftovers = _leftover_per_project(db_uri=factory_home.db_uri, folders={
        factory_work_item_project: tmp_path / "mine", add_factory_project(name="beta"): tmp_path / "theirs",
    })
    # Limit the wait of every engine made from here on, so the sweep reaches the real SQLite lock.
    write_path.dispose_engines()
    monkeypatch.setattr(write_path, "APP_RULES", connection_rules.ConnectionRules(foreign_keys=True, busy_timeout_ms=10))

    with closing(factory_home.connect()) as other, caplog.at_level("WARNING", logger=library_folder.__name__):
        other.execute("BEGIN IMMEDIATE")
        library_folder.remove_leftover_files_at_start(db_uri=factory_home.db_uri)
        other.rollback()

    [(event, _project_id, error_class)] = _sweep_records(caplog)
    assert (event, error_class) == ("factory_library_folder_leftovers_failed", "OperationalError")
    assert all(leftover.exists() for leftover in leftovers.values())
    library_folder.remove_leftover_files_at_start(db_uri=factory_home.db_uri)
    assert not any(leftover.exists() for leftover in leftovers.values())


# --- Adopting a project folder -----------------------------------------------


def _adopt(*, factory_home, project_id: str, tmp_path: Path, picked: str, refused: bool) -> None:
    """Adopt ``picked`` beside a project's Library folder ``shared/notes``, and check the adoption is ``refused``,
    with the text that names the folder and the project ``alpha``, or made."""
    shared = tmp_path / "shared"
    (shared / "notes" / "inside").mkdir(parents=True)
    (shared / "beside").mkdir()
    _set_folder(db_uri=factory_home.db_uri, project_id=project_id, folder=shared / "notes")
    with Session(db_session.get_engine(factory_home.db_uri)) as session:
        service = ProjectService(ScopedSession(session, LOCAL_SCOPE))
        if refused:
            with pytest.raises(ValueError) as refusal:
                service.create_project("adopted", path=shared / picked)
            assert str(refusal.value) == (
                f"'{(shared / picked).resolve()}' is the Library folder of the project 'alpha', sits inside it, or"
                " holds it. Choose another folder."
            )
        else:
            assert Path(service.create_project("adopted", path=shared / picked).path) == (shared / picked).resolve()
    assert factory_home.rows(sql="SELECT COUNT(*) FROM projects WHERE name = 'adopted'") == [(0 if refused else 1,)]


@pytest.mark.parametrize(("picked", "refused"), [
    pytest.param("notes", True, id="the-library-folder"),
    pytest.param("notes/inside", True, id="inside-it"),
    pytest.param(".", True, id="holding-it"),
    pytest.param("beside", False, id="a-sibling"),
])
def test_a_project_never_adopts_a_folder_that_overlaps_a_library_folder(
    factory_home, factory_work_item_project, tmp_path, picked, refused,
):
    _adopt(factory_home=factory_home, project_id=factory_work_item_project, tmp_path=tmp_path, picked=picked, refused=refused)


@pytest.mark.skipif(sys.platform != "darwin", reason="APFS opens a name in another case")
def test_a_project_never_adopts_a_folder_inside_a_library_folder_spelled_in_another_case(
    factory_home, factory_work_item_project, tmp_path,
):
    _adopt(
        factory_home=factory_home, project_id=factory_work_item_project, tmp_path=tmp_path, picked="NOTES/inside",
        refused=True,
    )


# --- Listing a folder in a project ---------------------------------------------


def _stored_resources(*, db_uri: str, project_id: str) -> list[ProjectResource]:
    with Session(db_session.get_engine(db_uri)) as session:
        scoped = ScopedSession(session, LOCAL_SCOPE)
        return ProjectRepositoryService(scoped).list_resources(ProjectService(scoped).get_project(UUID(project_id)))


@pytest.mark.parametrize(("case", "refused"), [
    pytest.param("the-library-folder", True, id="the-library-folder-listed"),
    pytest.param("inside", True, id="a-folder-inside-it-listed"),
    pytest.param("holder", True, id="the-folder-that-holds-it-listed"),
    pytest.param("no-remote", True, id="the-library-folder-as-a-checkout-with-no-remote"),
    pytest.param("remote", False, id="the-library-folder-as-a-checkout-with-its-remote"),
    pytest.param("beside", False, id="a-sibling-listed"),
])
def test_a_project_never_lists_a_folder_agents_work_in_in_place_over_a_library_folder(
    factory_home, factory_work_item_project, tmp_path, case, refused,
):
    """The reverse of a Save's ``library_folder_project_folder``: Factory's agents work in place in a folder a
    project lists and in a checkout with no remote, so neither may equal, sit inside or hold a project's Library
    folder. The refusal's text names the folder and the project whose Library folder it overlaps, and the routes
    answer it, which the window shows. A checkout with its remote is added: agents work in worktrees of it."""
    notes = tmp_path / "shared" / "notes"
    (notes / "inside").mkdir(parents=True)
    (tmp_path / "shared" / "beside").mkdir()
    _set_folder(db_uri=factory_home.db_uri, project_id=factory_work_item_project, folder=notes)
    resource = {
        "the-library-folder": _plain(id="notes", path=notes),
        "inside": _plain(id="notes", path=notes / "inside"),
        "holder": _plain(id="notes", path=notes.parent),
        "no-remote": _checkout(id="notes", path=notes),
        "remote": _checkout(id="notes", path=notes, remote="https://github.com/example/notes.git"),
        "beside": _plain(id="notes", path=tmp_path / "shared" / "beside"),
    }[case]

    if refused:
        with pytest.raises(ProjectResourceConflictError) as refusal:
            _list_in(db_uri=factory_home.db_uri, project_id=factory_work_item_project, resources=[resource])
        folder = resource.path if isinstance(resource, LocalFolderResource) else resource.local_path
        assert str(refusal.value) == (
            f"'{folder}' is the Library folder of the project 'alpha', sits inside it, or holds it."
            " Choose another folder."
        )
    else:
        _list_in(db_uri=factory_home.db_uri, project_id=factory_work_item_project, resources=[resource])
    stored = _stored_resources(db_uri=factory_home.db_uri, project_id=factory_work_item_project)
    assert stored == ([] if refused else [resource])


def test_a_change_that_puts_agents_in_place_in_a_library_folder_is_refused_and_any_other_saves(
    factory_home, factory_work_item_project, tmp_path,
):
    """A notes repository with its remote may be both a project's repository and a Library folder. Removing its
    remote would put Factory's agents in it in place, so a change of the row and a save of the project's whole list
    that does so are refused, and the row keeps its remote. Their text says that a checkout with no remote is where
    agents work in place, so the remote must stay. A change that moves a listed folder into the Library folder hears
    only to choose another folder. A save that leaves the row as it was saves, and an import keeps what it brings."""
    notes = tmp_path / "notes"
    notes.mkdir()
    _set_folder(db_uri=factory_home.db_uri, project_id=factory_work_item_project, folder=notes)
    with_remote = _checkout(id="notes", path=notes, remote="https://github.com/example/notes.git")
    no_remote = _checkout(id="notes", path=notes)
    beside = _plain(id="beside", path=tmp_path / "beside")
    _list_in(db_uri=factory_home.db_uri, project_id=factory_work_item_project, resources=[with_remote])

    def stored() -> list[ProjectResource]:
        return _stored_resources(db_uri=factory_home.db_uri, project_id=factory_work_item_project)

    remote_removed = (
        f"'{notes}' is the Library folder of the project 'alpha', sits inside it, or holds it. A checkout with no"
        " remote is where agents work in place, so keep its remote."
    )
    project_id = UUID(factory_work_item_project)
    with Session(db_session.get_engine(factory_home.db_uri)) as session:
        scoped = ScopedSession(session, LOCAL_SCOPE)
        service = ProjectRepositoryService(scoped)
        project = ProjectService(scoped).get_project(project_id)
        with pytest.raises(ProjectResourceConflictError) as refusal:
            service.update_resource(
                project, resource_id="notes", patch=ProjectResourcePatch(source_url=None, computer_id="this-mac"),
                from_this_machine=True,
            )
        assert str(refusal.value) == remote_removed
        session.rollback()
        with pytest.raises(ProjectResourceConflictError) as refusal:
            service.stage_resources(project, [no_remote, beside])
        assert str(refusal.value) == remote_removed
        session.rollback()
    assert stored() == [with_remote]

    with Session(db_session.get_engine(factory_home.db_uri)) as session:
        scoped = ScopedSession(session, LOCAL_SCOPE)
        project = ProjectService(scoped).get_project(project_id)
        ProjectRepositoryService(scoped).stage_resources(project, [with_remote, beside])
        session.commit()
    assert stored() == [with_remote, beside]

    with Session(db_session.get_engine(factory_home.db_uri)) as session:
        scoped = ScopedSession(session, LOCAL_SCOPE)
        with pytest.raises(ProjectResourceConflictError) as refusal:
            ProjectRepositoryService(scoped).update_resource(
                ProjectService(scoped).get_project(project_id), resource_id="beside",
                patch=ProjectResourcePatch(path=str(notes / "inside")), from_this_machine=True,
            )
        assert str(refusal.value) == (
            f"'{notes / 'inside'}' is the Library folder of the project 'alpha', sits inside it, or holds it."
            " Choose another folder."
        )
        session.rollback()
    assert stored() == [with_remote, beside]

    with Session(db_session.get_engine(factory_home.db_uri)) as session:
        scoped = ScopedSession(session, LOCAL_SCOPE)
        ProjectRepositoryService(scoped).stage_resources(
            ProjectService(scoped).get_project(project_id), [no_remote], importing=True,
        )
        session.commit()
    assert stored() == [no_remote]


# --- Who a listed file names -------------------------------------------------


def test_a_listed_file_s_first_version_is_an_outside_writer_s_at_every_listing_and_cowork_s_window_is_the_person(
    folder_api, factory_home, factory_work_item_project, tmp_path,
):
    """A listing can't know who wrote a file it finds on disk, the person, their editor, a sync or an agent; it
    knows only that Cowork didn't. So a file a Save, Look for new files or the sidecar's start lists has no
    version until its first read, which keeps it as version 1 by an outside writer no session is named for. A
    save and a restore of the page through Cowork's window are the person's."""
    notes = tmp_path / "notes"
    _put(folder=notes, path="saved.md", body=b"# Saved\n")
    project_id = factory_work_item_project
    assert _save(folder_api, project_id=project_id, folder=notes).json()["listed"] == 1
    _put(folder=notes, path="looked.md", body=b"# Looked\n")
    assert _look(folder_api, project_id=project_id).json()["listed"] == 1
    _put(folder=notes, path="started.md", body=b"# Started\n")
    library_folder.list_library_folders_at_start(db_uri=factory_home.db_uri)

    pages = _pages(db_uri=factory_home.db_uri, project_id=project_id)
    assert {path: _versions(factory_home=factory_home, page_id=page.page_id) for path, page in pages.items()} == {
        "saved.md": [], "looked.md": [], "started.md": [],
    }
    for page in pages.values():
        assert folder_api.get(f"{FACTORY_LIBRARY_PAGES_PATH}/{page.page_id}").json()["version"] == 1
    assert {path: _versions(factory_home=factory_home, page_id=page.page_id) for path, page in pages.items()} == {
        "saved.md": [(1, "external", None)], "looked.md": [(1, "external", None)],
        "started.md": [(1, "external", None)],
    }

    page_id = pages["saved.md"].page_id
    saved = folder_api.post(f"{FACTORY_LIBRARY_PAGES_PATH}/{page_id}/versions", json={
        "base_version": 1, "body_markdown": "# Saved\n\nA line from Cowork's editor.\n", "save_id": str(uuid4()),
    })
    assert saved.status_code == 201, saved.text
    restored = folder_api.post(f"{FACTORY_LIBRARY_PAGES_PATH}/{page_id}/versions/1/restore", json={
        "base_version": 2, "restore_id": str(uuid4()),
    })
    assert restored.status_code == 201, restored.text
    assert _versions(factory_home=factory_home, page_id=page_id) == [
        (1, "external", None), (2, "user", OWNER), (3, "user", OWNER),
    ]
    assert (notes / "saved.md").read_bytes() == b"# Saved\n"


# --- Names at the volume's limit ---------------------------------------------


@pytest.mark.parametrize("name", [
    pytest.param("n" * 247 + ".md", id="250-bytes"),
    # 255 bytes, the most ext4 takes, in CJK characters of 3 bytes each; APFS counts 255 characters.
    pytest.param("議" * 84 + ".md", id="cjk-255-bytes"),
])
def test_a_save_a_restore_and_a_file_restore_from_the_window_land_in_a_listed_file_whose_name_is_at_the_limit(
    folder_api, factory_home, factory_work_item_project, notes, name,
):
    """The listing takes any name the volume does. A save, a restore of a version and a restore of the file
    through the window each write the file through a staged copy beside it, whose name never grows with the
    file's, so each lands in the file and nothing waits."""
    project_id = factory_work_item_project
    file = _put(folder=notes, path=name, body=b"# Notes\n")
    assert _save(folder_api, project_id=project_id, folder=notes).json()["listed"] == 1
    page_id = _pages(db_uri=factory_home.db_uri, project_id=project_id)[name].page_id
    # The window saves a page it opened, and the open keeps the file as version 1.
    assert folder_api.get(f"{FACTORY_LIBRARY_PAGES_PATH}/{page_id}").json()["version"] == 1

    saved = folder_api.post(f"{FACTORY_LIBRARY_PAGES_PATH}/{page_id}/versions", json={
        "base_version": 1, "body_markdown": "# Notes\n\nA line from Cowork's editor.\n", "save_id": str(uuid4()),
    })
    assert saved.status_code == 201, saved.text
    assert file.read_bytes() == b"# Notes\n\nA line from Cowork's editor.\n"

    restored = folder_api.post(f"{FACTORY_LIBRARY_PAGES_PATH}/{page_id}/versions/1/restore", json={
        "base_version": 2, "restore_id": str(uuid4()),
    })
    assert restored.status_code == 201, restored.text
    assert file.read_bytes() == b"# Notes\n"

    file.unlink()
    file_restore = folder_api.post(f"{FACTORY_LIBRARY_PAGES_PATH}/{page_id}/file")
    assert file_restore.status_code == 204, file_restore.text
    assert file.read_bytes() == b"# Notes\n"
    assert _row(db_uri=factory_home.db_uri, page_id=page_id).pending_version is None
    assert folder_api.get(f"{FACTORY_LIBRARY_PAGES_PATH}/{page_id}").json()["file_state"] == "ok"
    assert [entry.name for entry in notes.iterdir()] == [name]


def test_a_copy_refusal_that_names_no_path_raises_rather_than_naming_a_file_none():
    """The desktop names the file in the way from the refusal's ``path``, so a copy's refusal must carry one."""
    assert library_folder._refused_path(LibraryError("conflict", path="notes/plan.md")) == "notes/plan.md"
    with pytest.raises(TypeError, match="conflict names no path"):
        library_folder._refused_path(LibraryError("conflict"))
