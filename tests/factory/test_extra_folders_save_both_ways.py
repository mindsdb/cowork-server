"""Save's both-ways set: realistic folders a user lists as a Project's extra folders, each sent through the Save route
that the window calls. Each folder Save must store sits beside the refusal it is closest to, so a check that grows too
wide fails a row that must stay free, and a check that grows too narrow fails a row that must hold.

Every test starts from the same disk (``disk``), which holds everything Save refuses, so each folder that must stay
free is checked beside all of it."""

import os
import sys
import unicodedata
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple
from urllib.parse import quote
from uuid import UUID

import pytest
from sqlmodel import Session, select

from cowork.coding.engines.codex_config import persistent_home
from cowork.coding.project_models import LocalFolderResource, RepositoryResource
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.session import get_engine
from cowork.factory import library
from cowork.factory.contract import EXTRA_FOLDER_MAX_CHARS, ExtraFolderRefusalCode as Code
from cowork.factory.project_extra_folders import ExtraFolderUnavailable, launch_extra_folders
from cowork.factory.worktree_roots import legacy_root
from cowork.models.project import Project
from tests.factory.conftest import FactoryHome, _git, _set_folder
from tests.factory.test_project_extra_folders import (  # noqa: F401
    ERROR_CODE, ERROR_FOLDER, _another_project_folder, _file, _folder, _home_link, _missing_link_loop, _path, _stored,
    needs_links, user,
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
    #: Adds resources to the Project, as ``add_work_item_project_resources`` does.
    add_resources: Callable[..., None]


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
    _git(_folder(path), "init", "-q")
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
    skills, the user's keys, the desktop's data folder and its app profile where macOS keeps it, and the Anton CLI's
    folder. Codex's settings are a link into a dotfiles folder, and ``CLAUDE_CONFIG_DIR`` moves Claude Code's settings
    to a folder of the user's own. The Project lists a repository checkout at ``~/Projects/cowork`` and a plain folder
    at ``~/Sites/blog``, and a second Project's own folder is ``~/beta``. No variable moves ``~/.config``, which holds
    the desktop's app profile on Linux, so a runner's own ``XDG_CONFIG_HOME`` changes no answer."""
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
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
        project_id=factory_work_item_project, monkeypatch=monkeypatch, add_resources=add_work_item_project_resources,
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


def _deep_folder(disk: Disk) -> str:
    """A yearly archive nested until its path is about a thousand characters long, near the 1,023 macOS allows."""
    path = disk.home / "Archive"
    while len(str(path / "2026")) <= 1000:
        path /= "2026"
    return str(_folder(path))


HOME = [
    accept("factory_notes", _in_home("factory-notes")),
    refuse("home", Code.contains_private_storage, lambda disk: str(disk.home)),
    accept("documents_prompts", _in_home("Documents", "Prompts")),
    refuse("home_with_a_trailing_slash", Code.contains_private_storage, lambda disk: f"{disk.home}/"),
    accept("desktop_folder_with_spaces", _in_home("Desktop", "meeting notes")),
    # Save runs no shell and reads no pattern, so characters a shell, a glob or a URL treats as special stay plain.
    # A Codex engine's profile reads them as a pattern, though: see the profile test at the end of this module.
    accept("name_with_shell_characters", _in_home("Desktop", "R&D notes (v2) - team's $budget; draft")),
    # Codex reads *, ?, [ and ] in a profile key as a pattern and can't write a path that holds ", so Save refuses
    # those five (cowork.factory.project_extra_folders._UNSUPPORTED_CHARACTERS). Every other character stays free.
    accept("name_with_braces_and_marks", _in_home("Notes {draft} - what's next! ^v2")),
    refuse("name_with_brackets", Code.unsupported_characters, _in_home("Notes [2026]")),
    refuse("name_with_a_star", Code.unsupported_characters, _in_home("Drafts*")),
    refuse("name_with_a_question_mark", Code.unsupported_characters, _in_home("What next?")),
    refuse("name_with_a_quote", Code.unsupported_characters, _in_home('The "good" prompts')),
    refuse("made_up_name_that_reads_as_ssh", Code.unsupported_characters, _in_home("[.]ssh")),
    refuse(
        "link_to_a_folder_with_brackets", Code.unsupported_characters,
        lambda disk: str(_link(link=disk.home / "notes-2026", target=_folder(disk.home / "Notes [2026]"))),
    ),
    accept("name_with_url_characters", _in_home("Q3 #roadmap 100% done & more")),
    accept("very_deep_folder", _deep_folder),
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


def _link_to_the_library_folder(disk: Disk) -> str:
    """``~/Library notes``, a link the user made to the Project's Library folder."""
    return str(_link(link=disk.home / "Library notes", target=Path(_library_folder(disk))))


def _link_in_the_library_to_the_vault(disk: Disk) -> str:
    """A link in the Project's Library folder to the vault that holds Cowork's saved connector credentials."""
    vault = _folder(Path(get_app_settings().connector.vault_dir))
    return str(_link(link=Path(_library_folder(disk)) / "connections", target=vault))


def _code_store_inside_a_library_that_holds_it(disk: Disk) -> str:
    """The Factory engine's Codex home in Code's store, once ``COWORK_LIBRARY_DIR`` puts the Library at Cowork's data
    folder, as ``store_inside_a_library_that_holds_it`` does. Code's store is one of Cowork's private homes but not
    one of the private stores, so the Library's exception reaches it."""
    disk.monkeypatch.setenv("COWORK_LIBRARY_DIR", str(disk.cowork))
    get_app_settings.cache_clear()
    return str(_folder(persistent_home(Path(get_app_settings().coding.root_dir), factory=True)))


def _inside_a_moved_code_store(disk: Disk) -> str:
    """The Codex home in Code's store once ``COWORK_CODING_DIR`` moves that store into the home."""
    disk.monkeypatch.setenv("COWORK_CODING_DIR", str(disk.home / "Cowork Code"))
    get_app_settings.cache_clear()
    return str(_folder(persistent_home(disk.home / "Cowork Code")))


COWORK = [
    accept("cowork_notes_beside_the_data_folder", _in_home("cowork-notes")),
    refuse("cowork_data_folder", Code.inside_private_storage, lambda disk: str(disk.cowork)),
    # The desktop keeps the Library beside the database, in Cowork's data folder, for every organization.
    accept("library_folder_where_the_desktop_keeps_it", _library_folder),
    accept("library_itself", _library_root),
    accept("another_projects_library_folder", _another_projects_library_folder),
    accept("link_to_the_library_folder", _link_to_the_library_folder, stored=lambda disk: Path(_library_folder(disk))),
    refuse("link_in_the_library_to_the_vault", Code.inside_private_storage, _link_in_the_library_to_the_vault),
    refuse("inside_cowork_data_folder", Code.inside_private_storage, lambda disk: str(_folder(disk.cowork / "files"))),
    refuse(
        "under_a_link_to_the_data_folder", Code.inside_private_storage,
        lambda disk: f"{_link(link=disk.home / 'Cowork', target=disk.cowork)}/{_folder(disk.cowork / 'memory').name}",
    ),
    refuse("store_inside_a_library_that_holds_it", Code.inside_private_storage, _store_inside_a_library_that_holds_it),
    refuse(
        "code_store_inside_a_library_that_holds_it", Code.inside_private_storage,
        _code_store_inside_a_library_that_holds_it,
    ),
    refuse("inside_a_moved_code_store", Code.inside_private_storage, _inside_a_moved_code_store),
    accept("library_folder_moved_outside_the_data_folder", _moved_library_folder),
    # Cowork counts every hidden folder in the home whose name starts with .cowork as a data folder a developer made
    # by hand (cowork.coding.private_state.private_roots), and Code's sandbox denies the same folders, so a notes
    # folder named that way is refused too. ~/cowork-notes above stays free.
    refuse("hidden_name_that_starts_like_a_data_folder", Code.inside_private_storage, _in_home(".cowork-notes")),
    refuse("desktop_data_folder_by_name", Code.inside_private_storage, _in_home(".cowork")),
    refuse("inside_desktop_data_folder", Code.inside_private_storage, _in_home(".cowork", "notes")),
    refuse("anton_cli_folder", Code.inside_private_storage, _in_home(".anton")),
]


@pytest.mark.parametrize("row", COWORK)
async def test_save_refuses_cowork_storage_and_keeps_the_library_and_lookalikes_free(api, disk, row):
    """Cowork's data folders hold the database, keys and tokens, so Save refuses each one and every folder inside it,
    apart from the Library, whose folders stay free unless one is also a private store. A folder whose name only looks
    like a data folder's stays free, unless it is hidden and starts with .cowork, as a data folder made by hand
    would."""
    await _check(api=api, disk=disk, row=row)


def _moved_by(variable: str, *names: str) -> Sent:
    """A folder under the home that ``variable`` moves a settings folder to."""

    def sent(disk: Disk) -> str:
        disk.monkeypatch.setenv(variable, str(_folder(disk.home.joinpath(*names))))
        return os.environ[variable]

    return sent


CONFIG = [
    accept("claude_notes", _in_home(".claude-notes")),
    refuse("claude_settings", Code.user_config_folder, _in_home(".claude")),
    accept(
        "folder_holding_its_own_claude_skills",
        lambda disk: str(_folder(disk.home / "prompt-kit" / ".claude" / "skills").parent.parent),
    ),
    refuse("claude_skills", Code.user_config_folder, _in_home(".claude", "skills")),
    # Codex reads .agents/skills only in the folders from its working folder up to the repository root, and in the
    # home, so a folder that holds its own .agents/skills is a prompt kit like the one above.
    accept(
        "folder_holding_its_own_codex_skills",
        lambda disk: str(_folder(disk.home / "skill-kit" / ".agents" / "skills").parent.parent),
    ),
    refuse(
        "codex_user_skills", Code.user_config_folder, _in_home(".agents", "skills"),
    ),
    accept("beside_moved_claude_settings", _in_home("agents", "claude-notes")),
    refuse("moved_claude_settings", Code.user_config_folder, lambda disk: os.environ["CLAUDE_CONFIG_DIR"]),
    refuse("holds_moved_claude_settings", Code.user_config_folder, _in_home("agents")),
    refuse("moved_codex_settings", Code.user_config_folder, _moved_by("CODEX_HOME", "agents", "codex-work")),
    refuse(
        "moved_gnupg", Code.user_config_folder, _moved_by("GNUPGHOME", "dotfiles", "gnupg"),
    ),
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
    refuse("prompts_under_config", Code.user_config_folder, _in_home(".config", "fabric", "patterns")),
    accept("icloud_drive_notes", _in_home("Library", "Mobile Documents", "com~apple~CloudDocs", "Notes")),
    refuse("keychains", Code.user_config_folder, _in_home("Library", "Keychains")),
    # A sandboxed writing app keeps its local documents in its container.
    accept("ia_writer_local_documents", _in_home("Library", "Containers", "pro.writer.mac", "Data", "Documents")),
    # launchd runs what a user puts in ~/Library/LaunchAgents at the next login. Listing it is a choice to let agents
    # write login jobs, the same act as the use, and it holds no agent settings or keys, so Save stores it.
    accept("launch_agents", _in_home("Library", "LaunchAgents")),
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
    a folder that holds one, such as ``~/dotfiles``. A folder beside one, or whose name only starts like one, stays
    free, and so do the cloud folders and app containers under ``~/Library`` beside the keychains."""
    await _check(api=api, disk=disk, row=row)


# The desktop's Electron profile sits in the platform's app-data folder (``cowork.common.paths.electron_app_data``):
# ~/Library/Application Support on macOS, and ~/.config, or the folder ``XDG_CONFIG_HOME`` names, on Linux.
MACOS_APP_DATA = [
    refuse(
        "desktop_app_profile", Code.inside_private_storage,
        _in_home("Library", "Application Support", "MindsHub Cowork"),
    ),
    # The released desktop's Electron profile keeps its first name, anton.
    refuse(
        "released_desktop_app_profile", Code.inside_private_storage,
        _in_home("Library", "Application Support", "anton"),
    ),
    refuse("application_support", Code.contains_private_storage, _in_home("Library", "Application Support")),
    # ~/Library holds the keychains and the desktop's app profile, and the profile's check comes first.
    refuse("library_of_the_home", Code.contains_private_storage, _in_home("Library")),
    refuse("config", Code.user_config_folder, _in_home(".config")),
    refuse("moved_xdg_config", Code.user_config_folder, _moved_by("XDG_CONFIG_HOME", "dotfiles", "config")),
]


@pytest.mark.skipif(sys.platform != "darwin", reason="the desktop keeps its app profile in ~/Library on macOS only")
@pytest.mark.parametrize("row", MACOS_APP_DATA)
async def test_save_refuses_the_desktop_s_app_profile_where_macos_keeps_it(api, disk, row):
    """On macOS the desktop's app profile is in ~/Library/Application Support, so Save refuses it and each folder
    that holds it as Cowork's storage, and ~/.config, wherever ``XDG_CONFIG_HOME`` moves it, as the user's settings."""
    await _check(api=api, disk=disk, row=row)


def _profile_in_moved_xdg_config(disk: Disk) -> str:
    """The desktop's app profile in the folder ``XDG_CONFIG_HOME`` moves ~/.config to."""
    return str(_folder(Path(_moved_by("XDG_CONFIG_HOME", "dotfiles", "config")(disk)) / "MindsHub Cowork"))


LINUX_APP_DATA = [
    refuse("desktop_app_profile", Code.inside_private_storage, _in_home(".config", "MindsHub Cowork")),
    # The released desktop's Electron profile keeps its first name, anton.
    refuse("released_desktop_app_profile", Code.inside_private_storage, _in_home(".config", "anton")),
    # ~/.config holds the desktop's app profile, and the profile's check comes before the settings check.
    refuse("config", Code.contains_private_storage, _in_home(".config")),
    refuse("moved_xdg_config", Code.contains_private_storage, _moved_by("XDG_CONFIG_HOME", "dotfiles", "config")),
    refuse("profile_in_moved_xdg_config", Code.inside_private_storage, _profile_in_moved_xdg_config),
    # Linux keeps no app profile in ~/Library/Application Support, so a folder of that name is the user's own.
    accept("application_support", _in_home("Library", "Application Support")),
    # ~/Library still holds ~/Library/Keychains, which Save refuses on every platform.
    refuse("library_of_the_home", Code.user_config_folder, _in_home("Library")),
]


@pytest.mark.skipif(sys.platform != "linux", reason="the desktop keeps its app profile in ~/.config on Linux")
@pytest.mark.parametrize("row", LINUX_APP_DATA)
async def test_save_refuses_the_desktop_s_app_profile_where_linux_keeps_it(api, disk, row):
    """On Linux the desktop's app profile is in ~/.config, or the folder ``XDG_CONFIG_HOME`` names, so Save refuses it
    and each folder that holds it as Cowork's storage. A folder named as macOS's app-data folder is the user's own."""
    await _check(api=api, disk=disk, row=row)


def _this_projects_own_folder(disk: Disk) -> str:
    with Session(get_engine(disk.factory_home.db_uri)) as session:
        return str(_folder(Path(session.get(Project, UUID(disk.project_id)).path)))


def _in_a_worktree_of_another_repository(disk: Disk) -> str:
    """``prompts`` in a Git worktree the user added for a repository no Project names."""
    repository = _repository(path=disk.home / "Projects" / "tools")
    _git(repository, "commit", "-q", "--allow-empty", "-m", "start")
    worktree = disk.home / "Projects" / "tools-review"
    _git(repository, "worktree", "add", "-q", str(worktree))
    return str(_folder(worktree / "prompts"))


def _library_folder_for(disk: Disk, *, project_name: str, folder: Path) -> Path:
    """Save ``folder`` as the named Project's own Library folder, as its Save keeps it."""
    with Session(get_engine(disk.factory_home.db_uri)) as session:
        project = session.exec(select(Project).where(Project.name == project_name)).one()
    _set_folder(db_uri=disk.factory_home.db_uri, project_id=str(project.id), folder=_folder(folder))
    return folder


def _betas_library_folder(disk: Disk) -> Path:
    """The second Project keeps its Library in ~/Dropbox/Team notes."""
    return _library_folder_for(disk, project_name="beta", folder=disk.home / "Dropbox" / "Team notes")


def _this_projects_library_folder(disk: Disk) -> Path:
    with Session(get_engine(disk.factory_home.db_uri)) as session:
        name = session.get(Project, UUID(disk.project_id)).name
    return _library_folder_for(disk, project_name=name, folder=disk.home / "Documents" / "Notes")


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
    accept("folder_in_a_worktree_of_another_repository", _in_a_worktree_of_another_repository),
    refuse(
        "link_to_the_checkout", Code.overlaps_project_folder,
        lambda disk: str(_link(link=disk.home / "cowork", target=disk.home / "Projects" / "cowork")),
    ),
    accept("beside_the_listed_plain_folder", _in_home("Sites", "blog-drafts")),
    refuse("listed_plain_folder", Code.overlaps_project_folder, _in_home("Sites", "blog")),
    refuse("holds_the_listed_plain_folder", Code.overlaps_project_folder, _in_home("Sites")),
    accept("beside_another_projects_folder", _in_home("beta-notes")),
    refuse("another_projects_own_folder", Code.overlaps_project_folder, _in_home("beta")),
    # Each Markdown file this Project's agents wrote in another Project's Library folder would list as its page.
    refuse("another_projects_library_folder", Code.overlaps_library_folder, lambda disk: str(_betas_library_folder(disk))),
    refuse(
        "inside_another_projects_library_folder", Code.overlaps_library_folder,
        lambda disk: str(_folder(_betas_library_folder(disk) / "standups")),
    ),
    refuse(
        "holds_another_projects_library_folder", Code.overlaps_library_folder,
        lambda disk: str(_betas_library_folder(disk).parent),
    ),
    accept(
        "beside_another_projects_library_folder",
        lambda disk: str(_folder(_betas_library_folder(disk).parent / "My notes")),
    ),
    # The Project's own Library folder: listing it grants its agents write access to its own pages.
    accept("this_projects_library_folder", lambda disk: str(_this_projects_library_folder(disk))),
    accept("holds_this_projects_library_folder", lambda disk: str(_this_projects_library_folder(disk).parent)),
    # Cowork makes a Project's own folder and the worktrees folder inside its data folder, and that check runs first.
    refuse("this_projects_own_folder", Code.inside_private_storage, _this_projects_own_folder),
    refuse("worktrees_folder", Code.inside_private_storage, lambda disk: str(_folder(legacy_root()))),
    refuse(
        "inside_the_worktrees_folder", Code.inside_private_storage,
        lambda disk: str(_folder(legacy_root() / "wt_1")),
    ),
    refuse(
        "link_to_the_worktrees_folder", Code.inside_private_storage,
        lambda disk: str(_link(link=disk.home / "worktrees", target=_folder(legacy_root()))),
    ),
]


@pytest.mark.parametrize("row", PROJECTS)
async def test_save_refuses_project_folders_and_keeps_their_neighbors_free(api, disk, row):
    """Save refuses a Project's repository checkout, a plain folder it lists, another Project's own folder and Library
    folder, and the worktrees folder, by any spelling, with a folder inside one and a folder that holds one. A
    sibling, a folder whose name only starts like one, a repository no Project names, or a worktree of one, and the
    Project's own Library folder stay free."""
    await _check(api=api, disk=disk, row=row)


def _under_a_linked_parent(disk: Disk) -> str:
    """``~/Sync/prompts``, where ``~/Sync`` is a link to a folder on an external volume."""
    _folder(disk.root / "Volumes" / "Sync" / "prompts")
    return str(_link(link=disk.home / "Sync", target=disk.root / "Volumes" / "Sync") / "prompts")


def _read_only_folder(disk: Disk) -> str:
    """A team's reference folder the user can read but not write, as a share mounted read only is."""
    folder = _folder(disk.home / "Reference" / "Team prompts")
    folder.chmod(0o555)
    return str(folder)


ELSEWHERE = [
    # The agents read it and can't write in it, which is all the user asks of a reference folder.
    accept("read_only_reference_folder", _read_only_folder),
    refuse("link_loop", Code.folder_missing, lambda disk: _missing_link_loop(disk.home)),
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
    # The refusal header carries the folder percent-encoded, so a % or # in its name must come back as sent.
    refuse("missing_folder_with_url_characters", Code.folder_missing, lambda disk: str(disk.home / "Q3 #roadmap 100%")),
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
    is stored like any other, and so is a folder the user can read but not write. A link to a volume that isn't
    plugged in, a link loop, a missing folder and a file are refused."""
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
    accept("double_slash", lambda disk: f"{disk.home}//factory-notes", stored=_at_home("factory-notes")),
    refuse("relative", Code.folder_not_absolute, lambda disk: "notes"),
    # A file URL, as some apps copy a folder, is not a path.
    refuse("file_url", Code.folder_not_absolute, lambda disk: (disk.home / "factory-notes").as_uri()),
    refuse("dot_relative", Code.folder_not_absolute, lambda disk: "./notes"),
    refuse("literal_tilde", Code.folder_not_absolute, _literal_tilde),
    refuse("nul", Code.folder_not_absolute, lambda disk: f"{disk.home / 'factory-notes'}\x00/../.ssh"),
    refuse("too_long", Code.folder_not_absolute, lambda disk: "/" + "a" * EXTRA_FOLDER_MAX_CHARS),
]


@pytest.mark.parametrize("row", TEXT)
async def test_save_takes_only_a_whole_absolute_path(api, disk, row):
    """Save takes an absolute path and stores it without a trailing slash, a doubled slash or dot segments. It refuses
    an empty path, a relative one (a file URL is one), a path that starts with a literal ``~`` (which Save reads as
    relative and never expands), a path with a NUL in it and one past ``EXTRA_FOLDER_MAX_CHARS``."""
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


class Relaunch(NamedTuple):
    """A folder Save stores, and a change to the disk after Save. The next launch checks the list again, and it must
    refuse the folder when ``refused`` is true and answer it as stored when it is false."""

    saved: Sent
    change: Callable[[Disk, Path], None]
    refused: bool = True


def _now_a_link_to(target: Callable[[Disk], Path]) -> Callable[[Disk, Path], None]:
    """Replace the saved folder with a link to ``target``, as anything that can write the folder's parent can."""

    def change(disk: Disk, saved: Path) -> None:
        saved.rmdir()
        _link(link=saved, target=target(disk))

    return change


def _parent_now_a_link_into_claude_settings(disk: Disk, saved: Path) -> None:
    """Replace the saved folder's parent with a link to ``~/.claude``, which holds a folder of the same name."""
    saved.rmdir()
    saved.parent.rmdir()
    _folder(disk.home / ".claude" / saved.name)
    _link(link=saved.parent, target=disk.home / ".claude")


def _checked_out_by(*names: str) -> Callable[[Disk, Path], None]:
    """Add a repository checkout to the Project at ``names`` under the saved folder, or at the folder itself."""

    def change(disk: Disk, saved: Path) -> None:
        checkout = _repository(path=saved.joinpath(*names))
        disk.add_resources(RepositoryResource(
            id=checkout.name, name=checkout.name, source_url=f"https://github.com/example/{checkout.name}",
            local_path=str(checkout),
        ))

    return change


def _sibling_checked_out(disk: Disk, saved: Path) -> None:
    """Add a repository checkout to the Project beside the saved folder."""
    _checked_out_by("tools")(disk, saved.parent)


def _codex_settings_moved_here(disk: Disk, saved: Path) -> None:
    """Point ``CODEX_HOME`` at the saved folder, as a user who reorganizes their agent settings might."""
    disk.monkeypatch.setenv("CODEX_HOME", str(saved))


def _made_a_repository_with_its_own_claude_skills(disk: Disk, saved: Path) -> None:
    """Make the saved folder a Git repository that holds its own Claude Code skills."""
    _folder(_repository(path=saved) / ".claude" / "skills")


RELAUNCH = [
    pytest.param(
        Relaunch(_in_home("factory-notes"), _now_a_link_to(lambda disk: disk.home / ".ssh")), id="now_a_link_to_ssh",
    ),
    pytest.param(
        Relaunch(_in_home("Notes", "prompts"), _parent_now_a_link_into_claude_settings),
        id="parent_now_a_link_into_claude_settings",
    ),
    pytest.param(
        Relaunch(_in_home("factory-notes"), _now_a_link_to(lambda disk: _folder(legacy_root()))),
        id="now_a_link_to_the_worktrees_folder",
    ),
    pytest.param(
        Relaunch(_in_home("factory-notes"), _now_a_link_to(lambda disk: disk.home / "Projects" / "cowork")),
        id="now_a_link_to_the_checkout",
    ),
    # An agent the Library folder itself is listed for can replace a Project's folder in it.
    pytest.param(
        Relaunch(_library_folder, _now_a_link_to(lambda disk: _folder(Path(get_app_settings().connector.vault_dir)))),
        id="library_folder_now_a_link_to_the_vault",
    ),
    pytest.param(
        Relaunch(_in_home("Projects", "tools"), _checked_out_by()),
        id="the_project_checks_out_into_the_folder_after_save",
    ),
    pytest.param(
        Relaunch(_in_home("code"), _checked_out_by("app")), id="the_project_checks_out_inside_the_folder_after_save",
    ),
    pytest.param(
        Relaunch(_in_home("agents", "codex-work"), _codex_settings_moved_here), id="codex_home_moved_to_the_folder",
    ),
    pytest.param(
        Relaunch(_in_home("Projects", "notes"), _sibling_checked_out, refused=False),
        id="the_project_checks_out_a_sibling_after_save",
    ),
    pytest.param(
        Relaunch(_in_home("factory-notes"), _made_a_repository_with_its_own_claude_skills, refused=False),
        id="the_folder_becomes_a_repository_with_its_own_skills",
    ),
]


@pytest.mark.parametrize("relaunch", RELAUNCH)
async def test_a_launch_checks_a_saved_folder_again_after_the_disk_changes(api, disk, relaunch):
    """Save stores the folder through the route, and the disk then changes. The next launch checks the list as Save
    checks it, refusing a folder that now fails a check and naming it as Save stored it, and still answering a folder
    a change beside it leaves free."""
    async with api as client:
        answer = await client.put(_path(disk.project_id), headers=START, json={"folders": [relaunch.saved(disk)]})
    assert answer.status_code == 200, answer.text
    [stored] = answer.json()["folders"]
    assert launch_extra_folders(db_uri=disk.factory_home.db_uri, project_id=disk.project_id) == [stored]
    relaunch.change(disk, Path(stored))
    if not relaunch.refused:
        assert launch_extra_folders(db_uri=disk.factory_home.db_uri, project_id=disk.project_id) == [stored]
        return
    with pytest.raises(ExtraFolderUnavailable) as raised:
        launch_extra_folders(db_uri=disk.factory_home.db_uri, project_id=disk.project_id)
    assert raised.value.folder == stored
