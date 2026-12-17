"""The agent hears what the desktop sandbox refuses, and only on a desktop with it on.

Without this the agent read Cowork's sandbox refusing a file as a macOS
privacy block and sent people to system settings that can't help. The rule
must not reach so far that a real system block is blamed on Cowork.
"""

from __future__ import annotations

import re
import sys

import pytest

from cowork.harnesses.anton_harness import harness
from cowork.harnesses.anton_harness.harness import (
    _desktop_sandbox_platform,
    _desktop_sandbox_rule,
    _working_folders_context,
)
from tests.test_harness_connector_usage_notes import _drive_vault, _session_config

_FOLDERS = ["/Users/x/docs"]


@pytest.mark.parametrize("on", [True, False])
def test_the_platform_is_named_only_with_the_desktop_sandbox_on(monkeypatch, on):
    monkeypatch.setattr(harness, "desktop_sandbox_on", lambda: on)
    assert _desktop_sandbox_platform() == (sys.platform if on else None)


@pytest.mark.parametrize("platform", [None, "linux", ""])
def test_without_the_desktop_sandbox_nothing_is_added(platform):
    assert _desktop_sandbox_rule(platform) == ""


def test_without_the_desktop_sandbox_working_folders_read_as_today():
    assert _working_folders_context(_FOLDERS) == _working_folders_context(_FOLDERS, platform=None)
    assert "You may read and write files in them" in _working_folders_context(_FOLDERS)


def test_on_a_mac_the_rule_names_what_the_sandbox_refuses():
    rule = _desktop_sandbox_rule("darwin")
    for refused in ("Cowork's own folders", "other Cowork projects", "login keychain", "`~/.anton`",
                    "writing anywhere outside this project"):
        assert refused in rule


def test_on_windows_the_rule_names_what_the_container_reads():
    rule = _desktop_sandbox_rule("win32")
    assert "read only this project, the conversation's attachments and skills" in rule
    assert "write only in this project" in rule
    assert "login keychain" not in rule


@pytest.mark.parametrize("platform", ["darwin", "win32"])
def test_the_rule_passes_the_note_on_with_the_advice(platform):
    rule = _desktop_sandbox_rule(platform)
    assert "`Cowork sandbox:` note" in rule
    assert "with or without a note" in rule


@pytest.mark.parametrize(("platform", "project_folders"), [("darwin", False), ("darwin", True), ("win32", False)])
def test_another_project_s_file_gets_the_move_first_then_a_new_chat(platform, project_folders):
    rule = _desktop_sandbox_rule(platform, project_folders=project_folders)
    move = rule.index("moving this chat to that project with \"Move to project\u2026\"")
    assert move < rule.index("starting a new chat in that project")
    if project_folders:
        assert rule.index("starting a new chat in that project") < rule.index(
            "adding that project's folder to this chat as a working folder")
    else:
        assert "adding that project's folder" not in rule
    assert "open a chat in that project" not in rule


@pytest.mark.parametrize(("platform", "project_folders"), [("darwin", False), ("darwin", True), ("win32", False)])
def test_private_data_is_never_asked_for(platform, project_folders):
    """A prompt injection can steer a cell to ``~/.anton/.env``: the agent must not ask for it."""
    rule = _desktop_sandbox_rule(platform, project_folders=project_folders)
    assert "A file the note calls private Cowork data is private: say so, and never ask them to attach or send it" in rule
    assert "When the note can't tell another Cowork project from private data" in rule
    attach = [s for s in rule.split(". ") if re.search(r"\battach\b", s) and "never ask" not in s]
    if platform == "win32":
        assert attach == [(
            "Any other refused read outside Cowork's own folders and `~/.anton` is a file outside what "
            "this chat can reach: they can attach it to this chat"
        )]
    else:
        assert attach == []


@pytest.mark.parametrize("platform", ["darwin", "win32"])
def test_the_agent_says_cowork_blocked_it_never_the_word_sandbox(platform):
    rule = _desktop_sandbox_rule(platform)
    assert "tell the user Cowork blocked it and name the file; never use the word \"sandbox\" with them" in rule
    assert "Cowork's sandbox blocked it" not in rule


def test_on_a_mac_another_project_made_from_the_person_s_folder_reads():
    """Only another adopted project: the chat's own may be one, and it is written as usual."""
    plain = _desktop_sandbox_rule("darwin")
    assert "Another Cowork project the person made from a folder of their own is not in Cowork's folders: " \
        "your code can read it but not write in it." in plain
    assert "A Cowork project the person made" not in plain
    with_folders = _desktop_sandbox_rule("darwin", project_folders=True)
    assert "can read it but not write in it unless it is added below as a working folder." in with_folders
    assert "folder of their own" not in _desktop_sandbox_rule("win32")


def test_on_windows_cowork_s_private_data_is_named_and_never_offered_for_attaching():
    """A refusal without a note must not fall back to attaching ``~/.anton/.env``."""
    rule = _desktop_sandbox_rule("win32")
    assert "Cowork's own folders and `~/.anton` hold Cowork's private data" in rule
    assert "Any other refused read outside Cowork's own folders and `~/.anton` is a file" in rule


@pytest.mark.parametrize(("platform", "project_folders"), [("darwin", False), ("darwin", True), ("win32", False)])
def test_the_combined_note_is_passed_on_without_asking_for_the_file(platform, project_folders):
    rule = _desktop_sandbox_rule(platform, project_folders=project_folders)
    combined = next(s for s in rule.split(". ") if s.startswith("When the note can't tell another Cowork project"))
    assert combined.endswith("never ask them to attach it")


@pytest.mark.parametrize("platform", ["darwin", "win32"])
def test_the_ban_on_privacy_settings_covers_only_the_sandbox_s_refusals(platform):
    rule = _desktop_sandbox_rule(platform)
    sentences = [s.strip() for s in rule.split(". ")]
    banned = [s for s in sentences if s.startswith("Never") and "privacy settings" in s]
    assert banned == ["Never send them to system privacy settings for it"]
    before = sentences[sentences.index(banned[0]) - 1]
    assert before.startswith("When the sandbox refuses one of those files")
    assert "name the file; never use the word" in before


@pytest.mark.parametrize("platform", ["darwin", "win32"])
def test_a_real_system_block_can_still_be_named(platform):
    rule = _desktop_sandbox_rule(platform)
    assert "A failed read is a real system block only when a note says that read comes from the operating system" in rule
    assert "you may name the privacy setting that fixes it" in rule


@pytest.mark.parametrize("platform", ["darwin", "win32"])
def test_a_refused_write_is_saved_in_the_project_never_sent_to_settings(platform):
    """anton's write note also says a failed read there comes from the operating system;
    that sentence must not open the door to settings advice for the write itself."""
    rule = _desktop_sandbox_rule(platform)
    assert "For a refused write: save the file in this project instead and tell them where" in rule
    assert "A refused write is never fixed by a privacy setting" in rule
    system_block = next(s for s in rule.split(". ") if "real system block" in s)
    assert "read" in system_block and "write" not in system_block
    assert "A note that says the failure comes from the operating system" not in rule


def test_on_a_mac_working_folders_are_read_but_not_written():
    context = _working_folders_context(_FOLDERS, platform="darwin")
    assert "You may read files in them" in context
    assert "refuses your code writing in them" in context
    assert "read and write files in them" not in context
    # Nothing to ask permission for where nothing can be written.
    assert "ask the user for permission" not in context
    assert "list, search and read it in the scratchpad" in context


def test_on_windows_working_folders_are_neither_read_nor_written():
    context = _working_folders_context(_FOLDERS, platform="win32")
    assert "refuses your code reading or writing them" in context
    assert "You may read" not in context
    assert "ask the user for permission" not in context
    assert "list, search and read it in the scratchpad" not in context
    assert "search the project and every working folder" not in context
    assert "for a file in a working folder, ask them to attach it" in context


def test_without_the_desktop_sandbox_changes_in_working_folders_still_need_permission():
    context = _working_folders_context(_FOLDERS)
    assert "Before you change, move or delete any file in a working folder, ask the user for permission first." in context
    assert "search the project and every working folder" in context


@pytest.mark.parametrize("platform", ["darwin", "win32"])
async def test_a_desktop_turn_with_the_sandbox_on_tells_the_agent(monkeypatch, tmp_path, platform):
    folder = tmp_path / "docs"
    folder.mkdir()

    async def working_folders(*_args, **_kwargs):
        return harness._TurnFolders(paths=[str(folder)], project_folders={})

    monkeypatch.setattr(harness, "_desktop_sandbox_platform", lambda: platform)
    monkeypatch.setattr(harness, "_working_folder_paths", working_folders)
    async with _session_config(monkeypatch, _drive_vault(tmp_path)) as config:
        suffix = config.system_prompt_context.suffix
    assert _desktop_sandbox_rule(platform) in suffix
    assert _working_folders_context([str(folder)], platform=platform) in suffix
    assert suffix.index("strictly forbidden") < suffix.index("Your code runs in Cowork's sandbox")


async def test_a_turn_without_the_desktop_sandbox_hears_nothing_of_it(monkeypatch, tmp_path):
    monkeypatch.setattr(harness, "_desktop_sandbox_platform", lambda: None)
    async with _session_config(monkeypatch, _drive_vault(tmp_path)) as config:
        suffix = config.system_prompt_context.suffix
    assert "Cowork's sandbox" not in suffix
    assert "strictly forbidden" in suffix
