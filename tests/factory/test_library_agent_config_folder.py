"""A project's own Library folder is never another agent's or tool's config folder.

Cowork writes each page's file into the project's Library folder, and every
sidecar start lists each new Markdown file there as a source page. So a
Library folder's Save refuses a folder that is, sits inside or holds a folder
the Project's extra folders refuse as the user's agent settings or keys
(``user_config_folder``): ``~/.codex`` or ``$CODEX_HOME``, ``~/.agents``,
where Codex loads the person's own skills, ``~/.ssh``, ``~/.config`` and the
rest (``library_folder_agent_config``). A page edit there would rewrite
Codex's ``AGENTS.md`` or a skill. Claude Code's config folder answers
``library_folder_memory_folder``, which comes first. The Save compares the
folders as it compares its other overlaps, by real path, keyed as APFS opens
names and confirmed by the volume, so a link and another path to a folder
count as that folder (``library_folder.RealFolder``). A notes folder beside
them saves.
"""

from pathlib import Path

import pytest

from cowork.factory.library_folder import list_library_folders_at_start
from tests.factory.test_library_folder import (  # noqa: F401  (folder_api is a fixture)
    POSIX_ONLY,
    _save,
    folder_api,
)
from tests.factory.test_library_folder_volume_names import data_volume_path
from tests.factory.test_library_memory_folder import (  # noqa: F401  (user is a fixture)
    LIBRARY_REFUSAL as MEMORY_FOLDER_REFUSAL,
    _library_folder,
    _listed,
    user,
)
from tests.factory.test_library_project_folder import _put

AGENT_CONFIG_REFUSAL = {"detail": {"error": "library_folder_agent_config"}}
#: What Codex keeps in its config folder and loads into every session.
AGENTS_MD = b"# Codex\n\nRun the tests before every commit.\n"


def _agents_config(user: Path) -> None:
    """Codex's config folder with its ``AGENTS.md`` and a prompt, a skill in ``~/.agents/skills``, ``~/.ssh``,
    ``~/.config`` and the keychains folder, each where the person's home folder keeps it by default."""
    _put(folder=user / ".codex", path="AGENTS.md", body=AGENTS_MD)
    _put(folder=user / ".codex" / "prompts", path="review.md", body=b"# Review\n")
    _put(folder=user / ".agents" / "skills" / "deploy", path="SKILL.md", body=b"# Deploy\n")
    for folder in (".ssh", ".config/notes", "Library/Keychains"):
        (user / folder).mkdir(parents=True)


def _refused_and_listed_nothing(api, *, db_uri: str, project_id: str, picked: Path, refusal: dict) -> None:
    response = _save(api, project_id=project_id, folder=picked)
    assert (response.status_code, response.json()) == (409, refusal), picked
    assert _library_folder(api, project_id=project_id) is None
    list_library_folders_at_start(db_uri=db_uri)
    assert _listed(db_uri=db_uri, project_id=project_id) == set()


@pytest.mark.parametrize("picked", [
    pytest.param(".codex", id="codexs-config-folder"),
    pytest.param(".codex/prompts", id="a-folder-inside-it"),
    pytest.param(".agents/skills", id="the-folder-codex-loads-the-persons-skills-from"),
    pytest.param(".agents/skills/deploy", id="one-skills-folder"),
    pytest.param(".ssh", id="the-ssh-keys"),
    pytest.param(".config/notes", id="a-folder-inside-dot-config"),
    pytest.param("Library/Keychains", id="the-keychains"),
])
def test_a_save_refuses_another_agents_or_tools_config_folder_and_lists_nothing(
    folder_api, factory_home, factory_work_item_project, user, picked,
):
    """A Library folder there would list Codex's ``AGENTS.md`` and its prompts as pages every agent reads, and a page
    edit would write into them."""
    _agents_config(user)

    _refused_and_listed_nothing(
        folder_api, db_uri=factory_home.db_uri, project_id=factory_work_item_project, picked=user / picked,
        refusal=AGENT_CONFIG_REFUSAL,
    )


@pytest.mark.parametrize(("variable", "moved_to", "picked", "refused"), [
    pytest.param("CODEX_HOME", "dotfiles/codex", "dotfiles/codex", True, id="codex-home"),
    pytest.param("CODEX_HOME", "dotfiles/codex", "dotfiles", True, id="a-folder-that-holds-codex-home"),
    pytest.param("XDG_CONFIG_HOME", "dotfiles/config", "dotfiles/config/notes", True, id="a-folder-inside-xdg-config"),
    pytest.param("GNUPGHOME", "dotfiles/gnupg", "dotfiles", True, id="a-folder-that-holds-gnupghome"),
    pytest.param("CODEX_HOME", "dotfiles/codex", "dotfiles/notes", False, id="notes-beside-codex-home"),
])
def test_a_save_refuses_the_config_folder_a_variable_moves_and_saves_notes_beside_it(
    folder_api, factory_work_item_project, user, monkeypatch, variable, moved_to, picked, refused,
):
    """``CODEX_HOME``, ``XDG_CONFIG_HOME`` and ``GNUPGHOME`` in the sidecar's own environment move the folder, as the
    extra folders read them."""
    _put(folder=user / moved_to, path="AGENTS.md", body=AGENTS_MD)
    (user / moved_to / "notes").mkdir()
    _put(folder=user / "dotfiles" / "notes", path="plan.md", body=b"# Plan\n")
    monkeypatch.setenv(variable, str(user / moved_to))

    response = _save(folder_api, project_id=factory_work_item_project, folder=user / picked)

    if refused:
        assert (response.status_code, response.json()) == (409, AGENT_CONFIG_REFUSAL)
    else:
        assert (response.status_code, response.json()["listed"]) == (200, 1)


@pytest.mark.parametrize("picked", [
    pytest.param("notes", id="notes-in-the-home-folder"),
    pytest.param(".notes", id="a-hidden-notes-folder"),
    pytest.param(".codex-notes", id="a-name-that-starts-with-codexs"),
    pytest.param(".agents notes", id="a-name-that-starts-with-the-skills-folders"),
    pytest.param("Library/Mobile Documents/com~apple~CloudDocs/Notes", id="icloud-drive-beside-the-keychains"),
    pytest.param("Projects/notes", id="a-notes-repository"),
])
def test_a_notes_folder_beside_the_agents_config_folders_saves_and_lists_its_notes(
    folder_api, factory_home, factory_work_item_project, user, picked,
):
    """A folder whose name only starts with a config folder's, such as ``.codex-notes`` beside ``.codex``, is neither
    that folder nor inside it."""
    _agents_config(user)
    _put(folder=user / picked, path="plan.md", body=b"# Plan\n")

    response = _save(folder_api, project_id=factory_work_item_project, folder=user / picked)

    assert (response.status_code, response.json()["listed"]) == (200, 1), response.text
    assert _library_folder(folder_api, project_id=factory_work_item_project) == str(user / picked)
    assert _listed(db_uri=factory_home.db_uri, project_id=factory_work_item_project) == {"plan.md"}


@pytest.mark.parametrize("picked", [
    pytest.param(".claude", id="claude-codes-config-folder"),
    pytest.param("dotfiles", id="a-folder-that-holds-both"),
])
def test_claude_codes_config_folder_keeps_the_memory_folders_refusal(
    folder_api, factory_home, factory_work_item_project, user, monkeypatch, picked,
):
    """Claude Code keeps each repository's own memory in its config folder, so that refusal comes first, also for a
    folder that holds Claude Code's config folder and Codex's."""
    _agents_config(user)
    (user / ".claude" / "projects").mkdir(parents=True)
    for name, variable in (("claude", "CLAUDE_CONFIG_DIR"), ("codex", "CODEX_HOME")):
        (user / "dotfiles" / name).mkdir(parents=True)
        monkeypatch.setenv(variable, str(user / "dotfiles" / name))

    _refused_and_listed_nothing(
        folder_api, db_uri=factory_home.db_uri, project_id=factory_work_item_project, picked=user / picked,
        refusal=MEMORY_FOLDER_REFUSAL,
    )


def test_a_save_of_the_data_volumes_path_to_an_agents_config_folder_is_refused(
    folder_api, factory_home, factory_work_item_project, user, monkeypatch,
):
    """macOS opens ``~/.codex`` by ``/System/Volumes/Data/Users/<me>/.codex`` too, a path that resolving links leaves
    as it is."""
    _agents_config(user)
    (user / "dotfiles" / "codex").mkdir(parents=True)
    monkeypatch.setenv("CODEX_HOME", str(user / "dotfiles" / "codex"))

    for picked in (user / ".codex", user / ".codex" / "prompts", user / ".agents" / "skills", user / "dotfiles"):
        _refused_and_listed_nothing(
            folder_api, db_uri=factory_home.db_uri, project_id=factory_work_item_project,
            picked=data_volume_path(picked), refusal=AGENT_CONFIG_REFUSAL,
        )


@POSIX_ONLY
def test_a_link_counts_as_the_folder_it_points_to_both_ways(
    folder_api, factory_home, factory_work_item_project, user, monkeypatch,
):
    """A folder picked through a link to Codex's config folder, and a folder that holds the folder ``CODEX_HOME`` names
    by a link, each count as the real folder. Notes picked through a link beside them save."""
    db, project = factory_home.db_uri, factory_work_item_project
    _agents_config(user)
    dotfiles = user / "dotfiles"
    _put(folder=dotfiles / "codex", path="AGENTS.md", body=AGENTS_MD)
    desktop = user / "Desktop"
    desktop.mkdir()
    (desktop / "codex").symlink_to(user / ".codex", target_is_directory=True)
    (desktop / "codex-home").symlink_to(dotfiles / "codex", target_is_directory=True)
    (desktop / "home").symlink_to(user, target_is_directory=True)
    monkeypatch.setenv("CODEX_HOME", str(desktop / "codex-home"))

    for picked in (desktop / "codex" / "prompts", desktop / "home" / ".agents" / "skills", dotfiles):
        _refused_and_listed_nothing(
            folder_api, db_uri=db, project_id=project, picked=picked, refusal=AGENT_CONFIG_REFUSAL,
        )
    _put(folder=user / "notes", path="plan.md", body=b"# Plan\n")
    saved = _save(folder_api, project_id=project, folder=desktop / "home" / "notes")
    assert (saved.status_code, saved.json()["listed"]) == (200, 1), saved.text
    assert _library_folder(folder_api, project_id=project) == str(user / "notes")
