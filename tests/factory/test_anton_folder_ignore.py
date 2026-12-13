"""A Factory Anton turn writes the Project's .anton/.gitignore, so the folder Anton fills stays out of git status."""

import logging
import subprocess

from cowork.factory import anton_launch
from cowork.factory.anton_launch import ANTON_FOLDER_IGNORE, AntonTurnWorkspace, ignore_anton_folder
from tests.factory.test_anton_factory_prompt import build_suffix, worktrees  # noqa: F401


def git(project, *args: str) -> str:
    return subprocess.run(["git", "-C", str(project), *args], check=True, capture_output=True, text=True).stdout


def test_a_project_with_no_ignore_file_gets_one_and_git_status_stays_clean(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    git(project, "init", "--quiet")
    exclude = project / ".git" / "info" / "exclude"
    before = exclude.read_bytes()

    ignore_anton_folder(project=project)
    (project / ".anton" / "memory.md").write_text("a turn's notes")

    assert (project / ".anton" / ".gitignore").read_text() == ANTON_FOLDER_IGNORE == "*\n"
    assert git(project, "status", "--porcelain", "--untracked-files=all") == ""
    assert exclude.read_bytes() == before


def test_an_existing_ignore_file_stays_as_it_is(tmp_path):
    folder = tmp_path / "project" / ".anton"
    folder.mkdir(parents=True)
    ignore = folder / ".gitignore"
    ignore.write_text("memory/\n")
    written = ignore.stat()

    ignore_anton_folder(project=tmp_path / "project")

    assert ignore.read_text() == "memory/\n"
    assert ignore.stat().st_mtime_ns == written.st_mtime_ns


def test_a_project_that_cant_be_written_only_logs(tmp_path, caplog):
    missing = tmp_path / "gone"

    with caplog.at_level(logging.WARNING, logger=anton_launch.__name__):
        ignore_anton_folder(project=missing)

    assert not missing.exists()
    records = [record for record in caplog.records if record.name == anton_launch.__name__]
    assert [(record.levelno, record.getMessage()) for record in records] == [
        (logging.WARNING, "Factory couldn't write the Project's .anton/.gitignore"),
    ]
    assert records[0].project_path == str(missing)


def test_a_linked_anton_folder_is_never_written_through(tmp_path, caplog):
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (project / ".anton").symlink_to(outside, target_is_directory=True)

    with caplog.at_level(logging.WARNING, logger=anton_launch.__name__):
        ignore_anton_folder(project=project)

    assert list(outside.iterdir()) == []
    assert [record.getMessage() for record in caplog.records if record.name == anton_launch.__name__] == [
        "Factory couldn't write the Project's .anton/.gitignore",
    ]


def test_a_linked_ignore_file_stays_as_it_is(tmp_path):
    folder = tmp_path / "project" / ".anton"
    folder.mkdir(parents=True)
    target = tmp_path / "elsewhere"
    (folder / ".gitignore").symlink_to(target)

    ignore_anton_folder(project=tmp_path / "project")

    assert not target.exists()
    assert (folder / ".gitignore").is_symlink()


async def test_only_a_factory_turn_writes_the_ignore_file(factory_home, build_suffix):
    project = (await build_suffix(None)).project
    ignore = project / ".anton" / ".gitignore"
    assert not ignore.exists()

    await build_suffix(AntonTurnWorkspace(folders=worktrees(factory_home, "first"), ports={}))

    assert ignore.read_text() == "*\n"
