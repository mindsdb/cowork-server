"""Another project's working folder reaches the Mac sandbox as a grant, and the prompt says so."""

from __future__ import annotations

import dataclasses
import logging
import os
import sys
from pathlib import Path

import pytest

from cowork.common.settings.app_settings import get_app_settings
from cowork.harnesses.anton_harness import harness
from cowork.harnesses.anton_harness.harness import (
    _desktop_sandbox_rule,
    _TurnFolders,
    _usable_folders,
    _working_folders_context,
)
from cowork.services import conversation_folders
from tests.test_harness_connector_usage_notes import _drive_vault, _session_config


def _anton_grants_project_folders() -> bool:
    """Whether the installed anton's Mac sandbox takes ``project_grants``; the locked one may not yet."""
    try:
        from anton.core.backends import seatbelt
    except ImportError:
        return False
    return "project_grants" in {field.name for field in dataclasses.fields(seatbelt.SeatbeltSandbox)}


_GRANTS_IN_ANTON = _anton_grants_project_folders()


_ORDINARY = "/Users/x/docs"
_PROJECT = "/Users/x/.cowork/projects/B"


# ── the prompt ───────────────────────────────────────────────────────────────


def test_on_a_mac_a_project_folder_is_read_and_write_and_an_ordinary_one_read_only():
    context = _working_folders_context([_ORDINARY, _PROJECT], platform="darwin", project_folders=[_PROJECT])
    ordinary, projects = context.split("folders of other Cowork projects")
    assert _ORDINARY in ordinary and _PROJECT not in ordinary
    assert "You may read files in them" in ordinary and "refuses your code writing in them" in ordinary
    assert _PROJECT in projects
    assert "You may read and write files in them" in projects
    assert "`.anton`, `conversations` and `skills` folders closed to your code" in projects


def test_on_a_mac_with_only_ordinary_folders_the_text_is_unchanged():
    assert _working_folders_context([_ORDINARY], platform="darwin", project_folders=[]) == _working_folders_context(
        [_ORDINARY], platform="darwin"
    )
    assert "other Cowork projects" not in _working_folders_context([_ORDINARY], platform="darwin")


@pytest.mark.parametrize("platform", ["win32", None])
def test_on_windows_and_without_the_sandbox_a_project_folder_changes_nothing(platform):
    paths = [_ORDINARY, _PROJECT]
    assert _working_folders_context(paths, platform=platform, project_folders=[_PROJECT]) == _working_folders_context(
        paths, platform=platform
    )
    assert _desktop_sandbox_rule(platform, project_folders=True) == _desktop_sandbox_rule(platform)


def test_the_mac_rule_tells_how_to_reach_another_projects_file():
    rule = _desktop_sandbox_rule("darwin", project_folders=True)
    assert "adding that project's folder to this chat as a working folder" in rule
    assert "Inside an added project folder it refuses the `.anton`, `conversations` and `skills` folders." in rule
    assert "adding that project's folder" not in _desktop_sandbox_rule("darwin")


def test_changes_in_an_added_project_folder_still_need_permission():
    context = _working_folders_context([_ORDINARY, _PROJECT], platform="darwin", project_folders=[_PROJECT])
    assert "Before you change, move or delete any file in an added project folder, ask the user for permission first." in context
    assert "any file in a working folder, ask" not in context


# ── each turn's folders ──────────────────────────────────────────────────────


@pytest.fixture()
def mac_sandbox_on(monkeypatch):
    monkeypatch.setattr(conversation_folders.sys, "platform", "darwin")
    monkeypatch.setattr(conversation_folders, "takes_project_grants", lambda: True, raising=False)


@pytest.fixture()
def folders(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("COWORK_HOME", str(home))
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.delenv("COWORK_TURN_BACKEND", raising=False)
    get_app_settings.cache_clear()
    a, b = home / "projects" / "A", home / "projects" / "B"
    documents, plain = tmp_path / "user" / "Documents", tmp_path / "user" / "plain"
    for folder in (a, b, documents / "Campaign", plain):
        folder.mkdir(parents=True)
    yield a, b, documents, plain
    get_app_settings.cache_clear()


def test_only_another_projects_folder_is_a_project_folder(folders, mac_sandbox_on):
    a, b, _documents, plain = folders
    turn = _usable_folders([str(b), str(plain)], str(a), [str(a), str(b)])
    assert turn == _TurnFolders(paths=[str(b), str(plain)], project_folders={str(b): str(b.resolve())})


@pytest.mark.skipif(sys.platform == "win32", reason="Windows follows links")
def test_a_project_folder_is_granted_by_the_path_that_was_checked(folders, mac_sandbox_on, tmp_path):
    """A link swapped between the check and the sandbox build must not move the grant."""
    a, b, _documents, _plain = folders
    link = tmp_path / "b-link"
    link.symlink_to(b)
    turn = _usable_folders([str(link)], str(a), [str(a), str(b)])
    assert turn.project_folders == {str(link): str(b.resolve())}


def test_a_project_folder_that_came_to_hold_a_project_is_dropped_on_the_next_turn(folders, mac_sandbox_on, caplog):
    a, _b, documents, _plain = folders
    assert list(_usable_folders([str(documents)], str(a), [str(a), str(documents)]).project_folders) == [str(documents)]
    # Campaign, inside it, was adopted as a project after Documents was added.
    with caplog.at_level(logging.INFO, logger=harness.logger.name):
        turn = _usable_folders([str(documents)], str(a), [str(a), str(documents), str(documents / "Campaign")])
    assert turn == _TurnFolders(paths=[], project_folders={})
    assert f"Working folder {documents} is not offered this turn" in caplog.text


# ── the sandbox the turn builds ──────────────────────────────────────────────


@pytest.fixture()
def desktop_sandbox(monkeypatch):
    monkeypatch.setenv("COWORK_DESKTOP_SANDBOX", "on")
    monkeypatch.setenv("COWORK_CODE_SANDBOX", "off")
    get_app_settings.cache_clear()
    monkeypatch.setattr(harness, "_desktop_sandbox_platform", lambda: "darwin")
    yield
    get_app_settings.cache_clear()


async def _built(monkeypatch, tmp_path, turn: _TurnFolders):
    async def working_folders(*_args, **_kwargs):
        return turn

    monkeypatch.setattr(harness, "_working_folder_paths", working_folders)
    async with _session_config(monkeypatch, _drive_vault(tmp_path)) as config:
        return config.seatbelt_sandbox, config.system_prompt_context.suffix


@pytest.mark.skipif(sys.platform != "darwin", reason="the project grant is the Mac sandbox's")
@pytest.mark.skipif(not _GRANTS_IN_ANTON, reason="the locked anton has no project_grants until the lock commit")
async def test_the_sandbox_holds_exactly_the_chats_project_folders(monkeypatch, tmp_path, desktop_sandbox):
    project_b, plain = tmp_path / "scratch" / "B", tmp_path / "scratch" / "plain"
    for folder in (project_b, plain):
        folder.mkdir(parents=True)
    turn = _TurnFolders(paths=[str(plain), str(project_b)], project_folders={str(project_b): str(project_b)})
    sandbox, suffix = await _built(monkeypatch, tmp_path, turn)
    assert sandbox.project_grants == (Path(os.path.realpath(project_b)),)
    assert _working_folders_context(turn.paths, platform="darwin", project_folders=[str(project_b)]) in suffix
    assert _desktop_sandbox_rule("darwin", project_folders=True) in suffix


@pytest.mark.skipif(sys.platform != "darwin", reason="the project grant is the Mac sandbox's")
@pytest.mark.skipif(not _GRANTS_IN_ANTON, reason="the locked anton has no project_grants until the lock commit")
async def test_a_grant_the_sandbox_refuses_is_dropped_and_the_turn_runs(monkeypatch, tmp_path, desktop_sandbox, caplog):
    from cowork.common.paths import cowork_home

    project_b = tmp_path / "scratch" / "B"
    project_b.mkdir(parents=True)
    holds_home = cowork_home().parent
    turn = _TurnFolders(
        paths=[str(holds_home), str(project_b)],
        project_folders={str(holds_home): str(holds_home), str(project_b): str(project_b)},
    )
    with caplog.at_level(logging.WARNING, logger="cowork.desktop_sandbox"):
        sandbox, suffix = await _built(monkeypatch, tmp_path, turn)
    assert sandbox.project_grants == (Path(os.path.realpath(project_b)),)
    assert f"Working folder {holds_home} is not granted to the sandbox this turn" in caplog.text
    # Not offered as readable either: under Cowork's home its reads would all be refused.
    assert _working_folders_context([str(project_b)], platform="darwin", project_folders=[str(project_b)]) in suffix
    assert f"  - {holds_home}\n" not in suffix


@pytest.mark.skipif(sys.platform != "darwin", reason="the project grant is the Mac sandbox's")
@pytest.mark.skipif(not _GRANTS_IN_ANTON, reason="the locked anton has no project_grants until the lock commit")
def test_a_grant_that_resolves_elsewhere_when_the_sandbox_is_built_is_not_given(tmp_path, desktop_sandbox, caplog):
    from cowork.desktop_sandbox import build_seatbelt_sandbox

    project, target = tmp_path / "a", tmp_path / "scratch" / "B"
    for folder in (project, target):
        folder.mkdir(parents=True)
    link = tmp_path / "scratch" / "now-a-link"
    link.symlink_to(target)
    with caplog.at_level(logging.WARNING, logger="cowork.desktop_sandbox"):
        sandbox = build_seatbelt_sandbox(project_dir=project, project_grants=[str(link), str(target.resolve())])
    assert sandbox.project_grants == ()
    assert "resolve elsewhere than checked" in caplog.text
