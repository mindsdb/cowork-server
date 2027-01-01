"""Claude Code's memory folder: the folders Cowork refuses and why, and a stored folder that a later change makes
Cowork refuse.

Claude Code writes any Markdown file anywhere under its memory folder with no permission ask, so the folder may not
reach Cowork's private storage, a Project's code, Factory's worktrees, another agent's or tool's config or Claude
Code's own config."""

import logging
import ntpath
import sys
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from sqlmodel import Session

from cowork.coding.project_models import LocalFolderResource, RepositoryResource
from cowork.db.session import get_engine
from cowork.factory import standards, worktree_folder_settings
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.standards import (
    MemoryFolderRefused,
    effective_memory_folder,
    memory_folders,
    normalized_memory_folder,
    set_memory_folder,
)
from cowork.factory.standards_contract import FACTORY_MEMORY_FOLDER_PATH, MemoryFolders
from cowork.factory.worktree_roots import FACTORY_FOLDER
from cowork.models.project import Project
from tests.factory.test_launch_go import OWNER
from tests.factory.test_standards import BEARER, WINDOW, settings_client, standards_home  # noqa: F401

posix_paths = pytest.mark.skipif(sys.platform == "win32", reason="these folders are POSIX paths")
#: Python 3.12's ``Path.resolve`` raises ``RuntimeError`` on a link loop. Python 3.13's leaves the loop unresolved, so a
#: folder below one counts by name there, as a folder not yet made does.
link_loops_raise = pytest.mark.skipif(
    sys.version_info >= (3, 13), reason="Path.resolve raises on a link loop only up to Python 3.12",
)


@pytest.fixture(autouse=True)
def user(tmp_path, monkeypatch) -> Path:
    """The user's home folder, under ``tmp_path``, with every agent's and tool's config folder in its default place."""
    home = tmp_path / "user"
    home.mkdir()
    home = home.resolve()
    monkeypatch.setenv("HOME", str(home))
    for name in ("CLAUDE_CONFIG_DIR", "CODEX_HOME", "XDG_CONFIG_HOME", "GNUPGHOME"):
        monkeypatch.delenv(name, raising=False)
    return home


def _folder(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _checkout(user: Path, add_resources) -> Path:
    checkout = _folder(user / "code" / "app")
    add_resources(RepositoryResource(
        id="app", name="app", source_url="https://github.com/example/app", local_path=str(checkout),
    ))
    return checkout


def _listed(user: Path, add_resources) -> Path:
    listed = _folder(user / "work" / "scripts")
    add_resources(LocalFolderResource(id="scripts", name="scripts", path=str(listed), computer_id="this-mac"))
    return listed


def _project_folder(user: Path, factory_home, add_project) -> Path:
    """A second Project whose own folder is a plain folder outside Cowork's storage."""
    project_id = add_project(name="beta")
    folder = _folder(user / "beta")
    with Session(get_engine(factory_home.db_uri)) as session:
        session.get(Project, UUID(project_id)).path = str(folder)
        session.commit()
    return folder


def _chosen_worktrees(user: Path, factory_home) -> Path:
    """The folder saved as the default worktrees folder, whose ``FACTORY_FOLDER`` holds the worktrees."""
    chosen = _folder(user / "trees")
    worktree_folder_settings.save_setting(db_uri=factory_home.db_uri, owner=OWNER, project=None, folder=str(chosen))
    return chosen


def _moved_claude_config(user: Path, monkeypatch) -> Path:
    config = _folder(user / "tools" / "claude")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(config))
    return config


def _claude_config_inside_dot_config(user: Path, monkeypatch) -> Path:
    config = _folder(user / ".config" / "claude")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(config))
    return config


def _moved_codex_home(user: Path, monkeypatch) -> Path:
    codex = _folder(user / "tools" / "codex")
    monkeypatch.setenv("CODEX_HOME", str(codex))
    return codex


def _linked_codex_config(user: Path) -> Path:
    """A dotfiles folder that holds Codex's config folder, since ``~/.codex`` links into it."""
    dotfiles = _folder(user / "dotfiles")
    (user / ".codex").symlink_to(_folder(dotfiles / "codex"), target_is_directory=True)
    return dotfiles


def below_a_link_loop(folder: Path) -> Path:
    """A folder ``memory`` inside ``folder``, which this makes a link to itself."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    folder.symlink_to(folder)
    return folder / "memory"


def _file(user: Path) -> Path:
    (user / "notes.txt").write_text("notes\n")
    return user / "notes.txt"


REFUSALS = {
    "beside_claude_config_inside_dot_config": ("memory_folder_overlaps_code", lambda user, monkeypatch, **_: str(
        _folder(_claude_config_inside_dot_config(user, monkeypatch).parent / "gh"),
    )),
    "claude_projects_inside_dot_config": ("memory_folder_overlaps_code", lambda user, monkeypatch, **_: str(
        _claude_config_inside_dot_config(user, monkeypatch) / "projects",
    )),
    "root": ("invalid_argument", lambda **_: "/"),
    "short": ("invalid_argument", lambda **_: "/a"),
    "dot_dot_to_root": ("invalid_argument", lambda **_: "/a/.."),
    "network": ("invalid_argument", lambda **_: "//server/memory"),
    "too_long": ("invalid_argument", lambda **_: "/" + "a" * 1024),
    "file": ("invalid_argument", lambda user, **_: str(_file(user))),
    "cowork_home": ("memory_folder_private", lambda factory_home, **_: str(factory_home.home)),
    "standards_folder": ("memory_folder_private", lambda factory_home, **_: str(factory_home.home / "standards")),
    "memory_slots": ("memory_folder_private", lambda factory_home, **_: str(factory_home.home / "memory")),
    "holds_cowork_home": ("memory_folder_private", lambda factory_home, **_: str(factory_home.home.parent)),
    "user_home": ("memory_folder_private", lambda user, **_: str(user)),
    "checkout": ("memory_folder_overlaps_code", lambda user, add_resources, **_: str(_checkout(user, add_resources))),
    "inside_checkout": (
        "memory_folder_overlaps_code",
        lambda user, add_resources, **_: str(_folder(_checkout(user, add_resources) / "docs")),
    ),
    "holds_checkout": (
        "memory_folder_overlaps_code", lambda user, add_resources, **_: str(_checkout(user, add_resources).parent),
    ),
    "listed_folder": ("memory_folder_overlaps_code", lambda user, add_resources, **_: str(_listed(user, add_resources))),
    "project_folder": (
        "memory_folder_overlaps_code",
        lambda user, factory_home, add_project, **_: str(_project_folder(user, factory_home, add_project)),
    ),
    "holds_chosen_worktrees": (
        "memory_folder_overlaps_code", lambda user, factory_home, **_: str(_chosen_worktrees(user, factory_home)),
    ),
    "inside_chosen_worktrees": (
        "memory_folder_overlaps_code",
        lambda user, factory_home, **_: str(_folder(_chosen_worktrees(user, factory_home) / FACTORY_FOLDER / "wt_1")),
    ),
    "claude_config": ("memory_folder_overlaps_code", lambda user, **_: str(_folder(user / ".claude"))),
    "claude_agents": ("memory_folder_overlaps_code", lambda user, **_: str(_folder(user / ".claude" / "agents"))),
    # The projects folder itself would reach every repository's memory.
    "claude_projects_root": (
        "memory_folder_overlaps_code", lambda user, **_: str(_folder(user / ".claude" / "projects")),
    ),
    "moved_claude_config": (
        "memory_folder_overlaps_code", lambda user, monkeypatch, **_: str(_moved_claude_config(user, monkeypatch)),
    ),
    "holds_moved_claude_config": (
        "memory_folder_overlaps_code",
        lambda user, monkeypatch, **_: str(_moved_claude_config(user, monkeypatch).parent),
    ),
    "moved_claude_projects_root": (
        "memory_folder_overlaps_code",
        lambda user, monkeypatch, **_: str(_folder(_moved_claude_config(user, monkeypatch) / "projects")),
    ),
    # Codex reads ~/.codex/AGENTS.md, the prompts in ~/.codex/prompts and the skills in ~/.agents/skills.
    "codex_config": ("memory_folder_overlaps_code", lambda user, **_: str(_folder(user / ".codex"))),
    "codex_prompts": ("memory_folder_overlaps_code", lambda user, **_: str(_folder(user / ".codex" / "prompts"))),
    "agents_skills": ("memory_folder_overlaps_code", lambda user, **_: str(_folder(user / ".agents" / "skills"))),
    "holds_codex_config": ("memory_folder_overlaps_code", lambda user, **_: str(_linked_codex_config(user))),
    "moved_codex_home": (
        "memory_folder_overlaps_code", lambda user, monkeypatch, **_: str(_moved_codex_home(user, monkeypatch)),
    ),
    "holds_moved_codex_home": (
        "memory_folder_overlaps_code", lambda user, monkeypatch, **_: str(_moved_codex_home(user, monkeypatch).parent),
    ),
    "ssh": ("memory_folder_overlaps_code", lambda user, **_: str(_folder(user / ".ssh"))),
}


@posix_paths
@pytest.mark.parametrize("case", list(REFUSALS))
def test_each_refused_folder_names_its_reason_and_stores_nothing(
    settings_client, user, factory_home, add_work_item_project_resources, add_factory_project, monkeypatch, case,
):
    code, make = REFUSALS[case]
    refused = make(user=user, factory_home=factory_home, add_resources=add_work_item_project_resources,
                   add_project=add_factory_project, monkeypatch=monkeypatch)
    answer = settings_client.put(FACTORY_MEMORY_FOLDER_PATH, headers=WINDOW, json={"path": refused})
    assert (answer.status_code, answer.json()) == (422, {"detail": code})
    assert settings_client.get(FACTORY_MEMORY_FOLDER_PATH, headers=BEARER).json()["default"] is None


ACCEPTED = {
    "notes": lambda user, **_: _folder(user / "notes" / "claude-memory"),
    # A repository no Project registers, such as the user's notes, stays the user's to choose.
    "unregistered_repository": lambda user, **_: _folder(user / "notes-repo" / ".git").parent,
    "not_yet_made": lambda user, **_: user / "memory" / "not-yet",
    "claude_projects": lambda user, **_: _folder(user / ".claude" / "projects" / "-Users-me-app" / "memory"),
    "moved_claude_projects": lambda user, monkeypatch, **_: _folder(
        _moved_claude_config(user, monkeypatch) / "projects" / "-Users-me-app" / "memory",
    ),
    "beside_chosen_worktrees": lambda user, factory_home, **_: _folder(_chosen_worktrees(user, factory_home) / "memory"),
    # ~/.config holds the moved config folder, and ~/.config still refuses every other folder inside it.
    "claude_projects_inside_dot_config": lambda user, monkeypatch, **_: _folder(
        _claude_config_inside_dot_config(user, monkeypatch) / "projects" / "-Users-me-app" / "memory",
    ),
}


@posix_paths
@pytest.mark.parametrize("case", list(ACCEPTED))
def test_a_folder_outside_cowork_and_the_code_is_stored(settings_client, user, factory_home, monkeypatch, case):
    folder = ACCEPTED[case](user=user, factory_home=factory_home, monkeypatch=monkeypatch)
    answer = settings_client.put(FACTORY_MEMORY_FOLDER_PATH, headers=WINDOW, json={"path": str(folder)})
    assert answer.status_code == 200, answer.text
    assert answer.json() == {"default": str(folder), "project": None, "effective": str(folder)}


@posix_paths
@link_loops_raise
def test_a_folder_below_a_link_loop_is_an_invalid_argument(settings_client, user):
    """The loop keeps the folder's links from resolving, so the check can't tell what the folder reaches."""
    answer = settings_client.put(
        FACTORY_MEMORY_FOLDER_PATH, headers=WINDOW, json={"path": str(below_a_link_loop(user / "notes" / "loop"))},
    )
    assert (answer.status_code, answer.json()) == (422, {"detail": "invalid_argument"})
    assert settings_client.get(FACTORY_MEMORY_FOLDER_PATH, headers=BEARER).json()["default"] is None


def test_clearing_an_unknown_projects_folder_answers_not_found(settings_client):
    answer = settings_client.delete(FACTORY_MEMORY_FOLDER_PATH, headers=WINDOW, params={"project_id": str(uuid4())})
    assert (answer.status_code, answer.json()) == (404, {"detail": "project_not_found"})


def test_reading_the_folder_needs_a_signed_in_account(settings_client, monkeypatch):
    monkeypatch.delenv(FACTORY_OWNER_USER_ID_VAR)
    answer = settings_client.get(FACTORY_MEMORY_FOLDER_PATH, headers=BEARER)
    assert (answer.status_code, answer.json()) == (401, {"detail": "signed_in_account_required"})


@posix_paths
def test_a_stored_folder_that_a_project_later_registers_code_in_is_ignored_at_launch_and_in_effect(
    settings_client, standards_home, factory_work_item_project, add_work_item_project_resources, user, caplog,
):
    """A launch then leaves Claude Code its own memory folder. Settings still shows the stored folder as the default,
    and no folder in effect, as the launch takes none."""
    folder = _folder(user / "code")

    def launch_folder() -> str | None:
        return effective_memory_folder(
            db_uri=standards_home, owner=OWNER, project_id=factory_work_item_project,
            library_folders=standards.desktop_library_folders(db_uri=standards_home),
        )

    set_memory_folder(db_uri=standards_home, owner=OWNER, project_id=None, path=str(folder))
    assert launch_folder() == str(folder)
    # A repository inside the stored folder.
    _checkout(user, add_work_item_project_resources)
    with caplog.at_level(logging.WARNING, logger=standards.__name__):
        assert launch_folder() is None
    (record,) = [record for record in caplog.records
                 if record.name == standards.__name__ and record.levelno == logging.WARNING]
    assert record.reason == "memory_folder_overlaps_code"
    stored = memory_folders(db_uri=standards_home, owner=OWNER, project_id=factory_work_item_project)
    assert stored == MemoryFolders(default=str(folder), project=None, effective=None)
    answer = settings_client.get(FACTORY_MEMORY_FOLDER_PATH, headers=BEARER,
                                 params={"project_id": factory_work_item_project})
    assert answer.json() == {"default": str(folder), "project": None, "effective": None}


# The same rules on Windows paths, through the module's path functions.


@pytest.mark.parametrize(("path", "folder"), [
    ("C:\\Users\\me\\memory", "C:\\Users\\me\\memory"),
    ("C:\\Users\\me\\memory\\", "C:\\Users\\me\\memory"),
    ("D:/notes/./memory", "D:\\notes\\memory"),
])
def test_a_windows_folder_with_its_drive_is_stored_normalized(monkeypatch, path, folder):
    monkeypatch.setattr(standards, "_paths", ntpath)
    assert normalized_memory_folder(path=path) == folder


@pytest.mark.parametrize("path", [
    "C:\\", "C:", "C:memory", "\\memory", "/memory", "C:\\a\\..",
    "\\\\server\\share\\memory", "//server/share/memory", "\\\\?\\C:\\memory", "\\/server/share",
    # Relative paths that normalizing would turn into a drive path.
    "./C:/Users/me/memory", "x\\..\\C:\\memory",
])
def test_a_windows_root_drive_share_or_path_with_no_drive_is_refused(monkeypatch, path):
    monkeypatch.setattr(standards, "_paths", ntpath)
    with pytest.raises(MemoryFolderRefused) as refused:
        normalized_memory_folder(path=path)
    assert refused.value.code == "invalid_argument"
