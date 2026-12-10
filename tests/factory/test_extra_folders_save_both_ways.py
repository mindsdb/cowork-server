"""Save's both-ways set: realistic folders a user lists as a Project's extra folders, each sent through the Save route
that the window calls. Each folder Save must store sits beside the refusal it is closest to, so a check that grows too
wide fails a row that must stay free, and a check that grows too narrow fails a row that must hold.

Every test starts from the same disk (``disk``), which holds everything Save refuses, so each folder that must stay
free is checked beside all of it."""

import os
import subprocess
import unicodedata
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple
from urllib.parse import quote
from uuid import UUID

import pytest
from sqlmodel import Session

from cowork.coding.project_models import LocalFolderResource, RepositoryResource
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.session import get_engine
from cowork.factory import library
from cowork.factory.contract import EXTRA_FOLDER_MAX_CHARS, ExtraFolderRefusalCode as Code
from cowork.factory.worktrees import worktrees_folder
from cowork.models.project import Project
from tests.factory.conftest import FactoryHome
from tests.factory.test_project_extra_folders import (  # noqa: F401
    ERROR_CODE, ERROR_FOLDER, _another_project_folder, _file, _folder, _home_link, _path, _stored, needs_links, user,
)
from tests.factory.test_start_box import START, api  # noqa: F401

pytestmark = needs_links


class Disk(NamedTuple):
    """The user's disk, as ``disk`` builds it for one test."""

    #: The user's home folder.
    home: Path
    #: The folder that holds the home and Cowork's data folder. It stands in for the disk's root, so a folder in it
    #: outside the home stands in for an external volume under ``/Volumes``.
    root: Path
    #: Cowork's data folder (``COWORK_HOME``), which holds the database.
    cowork: Path
    factory_home: FactoryHome
    project_id: str
    monkeypatch: pytest.MonkeyPatch


Sent = Callable[[Disk], str]


class Row(NamedTuple):
    """One folder the user sends to Save. Save refuses it with ``code``, or stores it as ``stored`` names it, which is
    the sent path itself when ``stored`` is None."""

    sent: Sent
    code: Code | None = None
    stored: Callable[[Disk], Path] | None = None


def accept(case: str, sent: Sent, *, stored: Callable[[Disk], Path] | None = None, finding: str = ""):
    """A folder Save must store. A row with a ``finding`` is one Save refuses today."""
    return _param(case=case, row=Row(sent=sent, stored=stored), finding=finding)


def refuse(case: str, code: Code, sent: Sent, *, finding: str = ""):
    """A folder Save must refuse with ``code``. A row with a ``finding`` is one Save answers otherwise today."""
    return _param(case=case, row=Row(sent=sent, code=code), finding=finding)


def _param(*, case: str, row: Row, finding: str):
    marks = [pytest.mark.xfail(strict=True, raises=AssertionError, reason=finding)] if finding else []
    return pytest.param(row, id=case, marks=marks)


def _in_home(*names: str) -> Sent:
    """A plain folder under the home, made when the row runs."""
    return lambda disk: str(_folder(disk.home.joinpath(*names)))


def _at_home(*names: str) -> Callable[[Disk], Path]:
    return lambda disk: disk.home.joinpath(*names)


def _repository(*, path: Path) -> Path:
    """A folder that holds its own git repository, as ``git init`` makes it."""
    subprocess.run(["git", "init", "-q", str(_folder(path))], check=True)
    return path


def _link(*, link: Path, target: Path) -> Path:
    """``link``, made a link to ``target``, which need not exist."""
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target, target_is_directory=True)
    return link


def _in_capitals(*, path: Path) -> Path:
    """``path`` with its last name in capitals, which names the same folder only on a case-insensitive disk."""
    variant = path.with_name(path.name.upper())
    if not variant.exists():
        pytest.skip("this disk is case-sensitive")
    return variant


def _decomposed(*, path: Path) -> str:
    """``path`` with each accent written as its own mark (NFD), which names the same folder only on a disk that
    ignores Unicode normalization, as APFS does."""
    variant = unicodedata.normalize("NFD", str(path))
    if not os.path.exists(variant):
        pytest.skip("this disk tells the two spellings apart")
    return variant


@pytest.fixture
def disk(
    user, tmp_path, factory_home, factory_work_item_project, add_work_item_project_resources, add_factory_project,
    monkeypatch,
) -> Disk:
    """The disk of a user who runs Claude Code, Codex and the Cowork desktop. The home holds Claude Code's settings and
    skills, the user's keys, the desktop's data folder and app profile, and the Anton CLI's folder. Codex's settings
    are a link into a dotfiles folder, and ``CLAUDE_CONFIG_DIR`` moves Claude Code's settings to a folder of the
    user's own. The Project lists a repository checkout at ``~/Projects/cowork`` and a plain folder at ``~/Sites/blog``,
    and a second Project's own folder is ``~/beta``."""
    for names in (
        (".claude", "skills"), (".ssh",), (".aws",), (".gnupg",), (".kube",), (".config", "gh"),
        ("Library", "Keychains"), (".cowork",), (".anton",), ("Library", "Application Support", "MindsHub Cowork"),
    ):
        _folder(user.joinpath(*names))
    _link(link=user / ".codex", target=_folder(user / "dotfiles" / "codex"))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(_folder(user / "agents" / "claude-work")))
    checkout = _repository(path=user / "Projects" / "cowork")
    add_work_item_project_resources(
        RepositoryResource(
            id="cowork", name="cowork", source_url="https://github.com/example/cowork", local_path=str(checkout),
        ),
        LocalFolderResource(id="blog", name="blog", path=str(_folder(user / "Sites" / "blog")), computer_id="this-mac"),
    )
    _another_project_folder(factory_home, add_factory_project, user)
    # The folders each refusal check saves first, to show that a refused Save replaces nothing.
    _folder(user / "factory-notes")
    _folder(user / "Documents" / "Prompts")
    return Disk(
        home=user, root=tmp_path, cowork=factory_home.home, factory_home=factory_home,
        project_id=factory_work_item_project, monkeypatch=monkeypatch,
    )


async def _check(*, api, disk: Disk, row: Row) -> None:
    """Send the row's folder to Save and check the answer and the stored list. A refused folder goes after a folder
    Save accepts, over a list saved before, and Save must keep that list as it was."""
    sent = row.sent(disk)
    path = _path(disk.project_id)
    async with api as client:
        if row.code is None:
            answer = await client.put(path, headers=START, json={"folders": [sent]})
            assert answer.status_code == 200, answer.text
            stored = [str(row.stored(disk)) if row.stored else sent]
            assert answer.json()["folders"] == stored
        else:
            stored = [str(disk.home / "factory-notes")]
            assert (await client.put(path, headers=START, json={"folders": stored})).status_code == 200
            answer = await client.put(
                path, headers=START, json={"folders": [str(disk.home / "Documents" / "Prompts"), sent]},
            )
            assert answer.status_code == 422, answer.text
            assert answer.json()["detail"] == {"code": row.code, "folder": sent}
            assert (answer.headers[ERROR_CODE], answer.headers[ERROR_FOLDER]) == (row.code, quote(sent, safe=""))
    assert _stored(disk.factory_home, disk.project_id) == stored


HOME = [
    accept("factory_notes", _in_home("factory-notes")),
    refuse("home", Code.contains_private_storage, lambda disk: str(disk.home)),
    accept("documents_prompts", _in_home("Documents", "Prompts")),
    refuse("home_with_a_trailing_slash", Code.contains_private_storage, lambda disk: f"{disk.home}/"),
    accept("desktop_folder_with_spaces", _in_home("Desktop", "meeting notes")),
    refuse("home_in_capitals", Code.contains_private_storage, lambda disk: str(_in_capitals(path=disk.home))),
    accept("accented_name", _in_home("Notas de reunião")),
    accept("japanese_name", _in_home("メモ")),
    # The link holds ~/.ssh too, but the home's Cowork data folders come first in Save's order.
    refuse("link_to_home_which_holds_ssh", Code.contains_private_storage, lambda disk: _home_link(disk.home)),
    accept("dropbox_notes", _in_home("Dropbox", "Notes")),
    refuse("folder_above_home", Code.contains_private_storage, lambda disk: str(disk.root)),
]


@pytest.mark.parametrize("row", HOME)
async def test_save_refuses_the_home_folder_however_it_is_spelled_and_keeps_its_folders_free(api, disk, row):
    """The home folder holds Cowork's data folders and the user's keys, so Save refuses it by any spelling, as it does
    the folder above it. The folders a user keeps in it stay free."""
    await _check(api=api, disk=disk, row=row)


def _library_folder(disk: Disk) -> str:
    """The Project's Library folder: where the Library keeps the Project's pages."""
    return str(_folder(library._library_directory(db_uri=disk.factory_home.db_uri) / disk.project_id))


def _library_root(disk: Disk) -> str:
    """The Library folder itself, which holds every Project's pages."""
    return str(_folder(library._library_directory(db_uri=disk.factory_home.db_uri)))


def _another_projects_library_folder(disk: Disk) -> str:
    """Another Project's folder in the Library."""
    return str(_folder(library._library_directory(db_uri=disk.factory_home.db_uri) / "another-project"))


def _store_inside_a_library_that_holds_it(disk: Disk) -> str:
    """Cowork's uploaded files, once ``COWORK_LIBRARY_DIR`` puts the Library at the folder that holds that store, so
    the store sits inside the Library."""
    store = _folder(Path(get_app_settings().file.root_dir).expanduser())
    disk.monkeypatch.setenv("COWORK_LIBRARY_DIR", str(store.parent))
    get_app_settings.cache_clear()
    return str(store)


def _moved_library_folder(disk: Disk) -> str:
    """The Project's Library folder once ``COWORK_LIBRARY_DIR`` moves the Library outside Cowork's data folder."""
    disk.monkeypatch.setenv("COWORK_LIBRARY_DIR", str(disk.root / "library"))
    get_app_settings.cache_clear()
    return _library_folder(disk)


COWORK = [
    accept("cowork_notes_beside_the_data_folder", _in_home("cowork-notes")),
    refuse("cowork_data_folder", Code.inside_private_storage, lambda disk: str(disk.cowork)),
    # The desktop keeps the Library beside the database, in Cowork's data folder, for every organization.
    accept("library_folder_where_the_desktop_keeps_it", _library_folder),
    accept("library_itself", _library_root),
    accept("another_projects_library_folder", _another_projects_library_folder),
    refuse("inside_cowork_data_folder", Code.inside_private_storage, lambda disk: str(_folder(disk.cowork / "files"))),
    refuse("store_inside_a_library_that_holds_it", Code.inside_private_storage, _store_inside_a_library_that_holds_it),
    accept("library_folder_moved_outside_the_data_folder", _moved_library_folder),
    # Cowork counts every hidden folder in the home whose name starts with .cowork as a data folder a developer made
    # by hand (cowork.coding.private_state.private_roots), and Code's sandbox denies the same folders, so a notes
    # folder named that way is refused too. ~/cowork-notes above stays free.
    refuse("hidden_name_that_starts_like_a_data_folder", Code.inside_private_storage, _in_home(".cowork-notes")),
    refuse("desktop_data_folder_by_name", Code.inside_private_storage, _in_home(".cowork")),
    refuse("inside_desktop_data_folder", Code.inside_private_storage, _in_home(".cowork", "notes")),
    refuse("anton_cli_folder", Code.inside_private_storage, _in_home(".anton")),
    refuse(
        "desktop_app_profile", Code.inside_private_storage,
        _in_home("Library", "Application Support", "MindsHub Cowork"),
    ),
]


@pytest.mark.parametrize("row", COWORK)
async def test_save_refuses_cowork_storage_and_keeps_the_library_and_lookalikes_free(api, disk, row):
    """Cowork's data folders hold the database, keys and tokens, so Save refuses each one and every folder inside it,
    apart from the Library, whose folders stay free unless one is also a private store. A folder whose name only looks
    like a data folder's stays free, unless it is hidden and starts with .cowork, as a data folder made by hand
    would."""
    await _check(api=api, disk=disk, row=row)


def _moved_codex_settings(disk: Disk) -> str:
    """A folder ``CODEX_HOME`` moves Codex's settings to."""
    disk.monkeypatch.setenv("CODEX_HOME", str(_folder(disk.home / "agents" / "codex-work")))
    return os.environ["CODEX_HOME"]


CONFIG = [
    accept("claude_notes", _in_home(".claude-notes")),
    refuse("claude_settings", Code.user_config_folder, _in_home(".claude")),
    accept(
        "folder_holding_its_own_claude_skills",
        lambda disk: str(_folder(disk.home / "prompt-kit" / ".claude" / "skills").parent.parent),
    ),
    refuse("claude_skills", Code.user_config_folder, _in_home(".claude", "skills")),
    accept("beside_moved_claude_settings", _in_home("agents", "claude-notes")),
    refuse("moved_claude_settings", Code.user_config_folder, lambda disk: os.environ["CLAUDE_CONFIG_DIR"]),
    refuse("holds_moved_claude_settings", Code.user_config_folder, _in_home("agents")),
    refuse("moved_codex_settings", Code.user_config_folder, _moved_codex_settings),
    accept("prompts_in_dotfiles", _in_home("dotfiles", "prompts")),
    refuse("codex_settings_through_their_link", Code.user_config_folder, lambda disk: str(disk.home / ".codex")),
    refuse("dotfiles_holding_codex_settings", Code.user_config_folder, _in_home("dotfiles")),
    accept("sshfs_mounts", _in_home(".sshfs-mounts")),
    refuse("ssh", Code.user_config_folder, _in_home(".ssh")),
    refuse("ssh_in_capitals", Code.user_config_folder, lambda disk: str(_in_capitals(path=disk.home / ".ssh"))),
    refuse(
        "link_to_ssh", Code.user_config_folder,
        lambda disk: str(_link(link=disk.home / "keys", target=disk.home / ".ssh")),
    ),
    refuse("aws", Code.user_config_folder, _in_home(".aws")),
    refuse("gnupg", Code.user_config_folder, _in_home(".gnupg")),
    refuse("kube", Code.user_config_folder, _in_home(".kube")),
    refuse("config", Code.user_config_folder, _in_home(".config")),
    refuse("prompts_under_config", Code.user_config_folder, _in_home(".config", "fabric", "patterns")),
    accept("icloud_drive_notes", _in_home("Library", "Mobile Documents", "com~apple~CloudDocs", "Notes")),
    refuse("keychains", Code.user_config_folder, _in_home("Library", "Keychains")),
    accept(
        "obsidian_vault_in_icloud", _in_home("Library", "Mobile Documents", "iCloud~md~obsidian", "Documents", "Vault"),
    ),
    accept(
        "google_drive_notes",
        _in_home("Library", "CloudStorage", "GoogleDrive-someone@example.com", "My Drive", "Notes"),
    ),
]


@pytest.mark.parametrize("row", CONFIG)
async def test_save_refuses_agent_settings_and_keys_and_keeps_folders_beside_them_free(api, disk, row):
    """Save refuses the user's agent settings and keys wherever a link or a variable puts them, a folder inside one, and
    a folder that holds one. A folder beside one, or whose name only starts like one, stays free, and so do the cloud
    folders under ``~/Library`` beside the keychains."""
    await _check(api=api, disk=disk, row=row)


def _this_projects_own_folder(disk: Disk) -> str:
    with Session(get_engine(disk.factory_home.db_uri)) as session:
        return str(_folder(Path(session.get(Project, UUID(disk.project_id)).path)))


PROJECTS = [
    accept(
        "sibling_repository_of_the_checkout",
        lambda disk: str(_repository(path=disk.home / "Projects" / "other-repo")),
    ),
    refuse("checkout", Code.overlaps_project_folder, _in_home("Projects", "cowork")),
    accept("name_that_starts_like_the_checkout", _in_home("Projects", "cowork-notes")),
    refuse("inside_the_checkout", Code.overlaps_project_folder, _in_home("Projects", "cowork", "docs")),
    accept(
        "notes_repository_no_project_names",
        lambda disk: str(_repository(path=disk.home / "Projects" / "mindsdb" / "notes")),
    ),
    refuse("parent_of_the_checkout", Code.overlaps_project_folder, _in_home("Projects")),
    accept(
        "prompts_inside_another_repository",
        lambda disk: str(_folder(_repository(path=disk.home / "Projects" / "personal" / "tidbits") / "prompts")),
    ),
    refuse(
        "checkout_in_capitals", Code.overlaps_project_folder,
        lambda disk: str(_in_capitals(path=disk.home / "Projects" / "cowork")),
    ),
    accept(
        "vault_holding_its_own_git",
        lambda disk: str(_folder(_repository(path=disk.home / "Obsidian Vault") / ".obsidian").parent),
    ),
    refuse(
        "link_to_the_checkout", Code.overlaps_project_folder,
        lambda disk: str(_link(link=disk.home / "cowork", target=disk.home / "Projects" / "cowork")),
    ),
    accept("beside_the_listed_plain_folder", _in_home("Sites", "blog-drafts")),
    refuse("listed_plain_folder", Code.overlaps_project_folder, _in_home("Sites", "blog")),
    refuse("holds_the_listed_plain_folder", Code.overlaps_project_folder, _in_home("Sites")),
    accept("beside_another_projects_folder", _in_home("beta-notes")),
    refuse("another_projects_own_folder", Code.overlaps_project_folder, _in_home("beta")),
    # Cowork makes a Project's own folder and the worktrees folder inside its data folder, and that check runs first.
    refuse("this_projects_own_folder", Code.inside_private_storage, _this_projects_own_folder),
    refuse("worktrees_folder", Code.inside_private_storage, lambda disk: str(_folder(worktrees_folder()))),
    refuse(
        "inside_the_worktrees_folder", Code.inside_private_storage,
        lambda disk: str(_folder(worktrees_folder() / "wt_1")),
    ),
]


@pytest.mark.parametrize("row", PROJECTS)
async def test_save_refuses_project_folders_and_keeps_their_neighbors_free(api, disk, row):
    """Save refuses a Project's repository checkout, a plain folder it lists, another Project's own folder and the
    worktrees folder, by any spelling, with a folder inside one and a folder that holds one. A sibling, a folder whose
    name only starts like one, and a repository no Project names stay free."""
    await _check(api=api, disk=disk, row=row)


def _under_a_linked_parent(disk: Disk) -> str:
    """``~/Sync/prompts``, where ``~/Sync`` is a link to a folder on an external volume."""
    _folder(disk.root / "Volumes" / "Sync" / "prompts")
    return str(_link(link=disk.home / "Sync", target=disk.root / "Volumes" / "Sync") / "prompts")


ELSEWHERE = [
    accept("external_volume", lambda disk: str(_folder(disk.root / "Volumes" / "Team Drive" / "prompts"))),
    refuse(
        "link_to_an_unplugged_volume", Code.folder_missing,
        lambda disk: str(_link(link=disk.home / "Team Drive", target=disk.root / "Volumes" / "Unplugged" / "Notes")),
    ),
    accept(
        "link_to_a_notes_folder",
        lambda disk: str(_link(link=disk.home / "notes-link", target=_folder(disk.home / "Dropbox" / "Notes"))),
        stored=_at_home("Dropbox", "Notes"),
    ),
    refuse("missing_folder", Code.folder_missing, lambda disk: str(disk.home / "Notes (old)")),
    accept(
        "under_a_linked_parent", _under_a_linked_parent,
        stored=lambda disk: disk.root / "Volumes" / "Sync" / "prompts",
    ),
    refuse("file", Code.not_a_folder, lambda disk: _file(disk.home)),
    refuse(
        "link_to_a_file", Code.not_a_folder,
        lambda disk: str(_link(link=disk.home / "todo", target=Path(_file(disk.home)))),
    ),
]


@pytest.mark.parametrize("row", ELSEWHERE)
async def test_save_follows_links_and_takes_folders_outside_the_home(api, disk, row):
    """Save resolves links before it checks a folder and stores the folder a link names. A folder on an external volume
    is stored like any other. A link to a volume that isn't plugged in, a missing folder and a file are refused."""
    await _check(api=api, disk=disk, row=row)


def _literal_tilde(disk: Disk) -> str:
    """``~/notes`` as typed. ``~/notes`` exists, so only the ``~`` can refuse it."""
    _folder(disk.home / "notes")
    return "~/notes"


TEXT = [
    accept(
        "trailing_slash", lambda disk: f"{_folder(disk.home / 'factory-notes')}/", stored=_at_home("factory-notes"),
    ),
    refuse("empty", Code.folder_not_absolute, lambda disk: ""),
    accept(
        "dot_segments", lambda disk: f"{disk.home}/Projects/../factory-notes", stored=_at_home("factory-notes"),
    ),
    refuse("relative", Code.folder_not_absolute, lambda disk: "notes"),
    refuse("dot_relative", Code.folder_not_absolute, lambda disk: "./notes"),
    refuse("literal_tilde", Code.folder_not_absolute, _literal_tilde),
    refuse("nul", Code.folder_not_absolute, lambda disk: f"{disk.home / 'factory-notes'}\x00/../.ssh"),
    refuse("too_long", Code.folder_not_absolute, lambda disk: "/" + "a" * EXTRA_FOLDER_MAX_CHARS),
]


@pytest.mark.parametrize("row", TEXT)
async def test_save_takes_only_a_whole_absolute_path(api, disk, row):
    """Save takes an absolute path and stores it without a trailing slash or dot segments. It refuses an empty path, a
    relative one, a path that starts with a literal ``~`` (which Save reads as relative and never expands), a path
    with a NUL in it and one past ``EXTRA_FOLDER_MAX_CHARS``."""
    await _check(api=api, disk=disk, row=row)


class Spellings(NamedTuple):
    """Folders sent in one Save, some of which name the same folder, and the list Save must store."""

    sent: Callable[[Disk], list[str]]
    stored: Callable[[Disk], list[Path | str]]


def _notes(disk: Disk) -> Path:
    return disk.home / "factory-notes"


def _accented(disk: Disk) -> Path:
    return _folder(disk.home / unicodedata.normalize("NFC", "Notas de reunião"))


SPELLINGS = [
    pytest.param(
        Spellings(sent=lambda disk: [str(_notes(disk))] * 2, stored=lambda disk: [_notes(disk)]),
        id="listed_twice",
    ),
    pytest.param(
        Spellings(
            sent=lambda disk: [str(_notes(disk)), str(disk.home / "Documents" / "Prompts"), str(_notes(disk))],
            stored=lambda disk: [_notes(disk), disk.home / "Documents" / "Prompts"],
        ),
        id="a_repeat_after_another_folder",
    ),
    pytest.param(
        Spellings(sent=lambda disk: [str(_notes(disk)), f"{_notes(disk)}/"], stored=lambda disk: [_notes(disk)]),
        id="with_a_trailing_slash",
    ),
    pytest.param(
        Spellings(
            sent=lambda disk: [str(_notes(disk)), f"{disk.home}/Projects/../factory-notes"],
            stored=lambda disk: [_notes(disk)],
        ),
        id="with_dot_segments",
    ),
    pytest.param(
        Spellings(
            sent=lambda disk: [str(_link(link=disk.home / "notes-link", target=_notes(disk))), str(_notes(disk))],
            stored=lambda disk: [_notes(disk)],
        ),
        id="a_link_then_its_folder",
    ),
    pytest.param(
        Spellings(
            sent=lambda disk: [str(_notes(disk)), str(_in_capitals(path=_notes(disk)))],
            stored=lambda disk: [_notes(disk)],
        ),
        id="in_capitals_after",
    ),
    # A capitalized spelling sent first is stored as typed, not as the disk spells the folder.
    pytest.param(
        Spellings(
            sent=lambda disk: [str(_in_capitals(path=_notes(disk))), str(_notes(disk))],
            stored=lambda disk: [disk.home / "FACTORY-NOTES"],
        ),
        id="in_capitals_first",
    ),
    pytest.param(
        Spellings(
            sent=lambda disk: [str(_accented(disk)), _decomposed(path=_accented(disk))],
            stored=lambda disk: [_accented(disk)],
        ),
        id="decomposed_accents_after",
    ),
    pytest.param(
        Spellings(
            sent=lambda disk: [_decomposed(path=_accented(disk)), str(_accented(disk))],
            stored=lambda disk: [_decomposed(path=_accented(disk))],
        ),
        id="decomposed_accents_first",
    ),
]


@pytest.mark.parametrize("spellings", SPELLINGS)
async def test_save_stores_a_folder_listed_twice_or_spelled_two_ways_once_as_first_listed(api, disk, spellings):
    """Save keeps each folder once, at its first place in the list, and drops every later entry that names the same
    folder by file identity. It stores the first entry's spelling with links, dot segments and a trailing slash
    resolved, but keeps its letter case and its Unicode form as the user typed them."""
    sent = spellings.sent(disk)
    async with api as client:
        answer = await client.put(_path(disk.project_id), headers=START, json={"folders": sent})
    assert answer.status_code == 200, answer.text
    stored = [str(path) for path in spellings.stored(disk)]
    assert answer.json()["folders"] == stored
    assert _stored(disk.factory_home, disk.project_id) == stored
