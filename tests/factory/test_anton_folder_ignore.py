"""A Factory Anton turn writes .anton/.gitignore in the Project and in each of the agent's working folders, so the
folder Anton fills stays out of git status and out of the agent's commits."""

import logging
import subprocess
from uuid import uuid4

from PIL import Image

from cowork.db.scoped import LOCAL_SCOPE
from cowork.factory import anton_launch
from cowork.factory.anton_launch import (
    ANTON_FOLDER_IGNORE, AntonTurnWorkspace, conversation_folder, ignore_anton_folder, ignore_conversation_folder,
)
from cowork.services.files import _files_root
from tests.factory.test_anton_factory_prompt import build_suffix, worktrees  # noqa: F401


def git(project, *args: str) -> str:
    return subprocess.run(["git", "-C", str(project), *args], check=True, capture_output=True, text=True).stdout


def test_a_project_with_no_ignore_file_gets_one_and_git_status_stays_clean(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    git(project, "init", "--quiet")
    exclude = project / ".git" / "info" / "exclude"
    before = exclude.read_bytes()

    ignore_anton_folder(root=project)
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

    ignore_anton_folder(root=tmp_path / "project")

    assert ignore.read_text() == "memory/\n"
    assert ignore.stat().st_mtime_ns == written.st_mtime_ns


def test_a_project_that_cant_be_written_only_logs(tmp_path, caplog):
    missing = tmp_path / "gone"

    with caplog.at_level(logging.WARNING, logger=anton_launch.__name__):
        ignore_anton_folder(root=missing)

    assert not missing.exists()
    records = [record for record in caplog.records if record.name == anton_launch.__name__]
    assert [(record.levelno, record.getMessage()) for record in records] == [
        (logging.WARNING, "Factory couldn't write .anton/.gitignore"),
    ]
    assert records[0].folder_path == str(missing)


def test_a_linked_anton_folder_is_never_written_through(tmp_path, caplog):
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (project / ".anton").symlink_to(outside, target_is_directory=True)

    with caplog.at_level(logging.WARNING, logger=anton_launch.__name__):
        ignore_anton_folder(root=project)

    assert list(outside.iterdir()) == []
    assert [record.getMessage() for record in caplog.records if record.name == anton_launch.__name__] == [
        "Factory couldn't write .anton/.gitignore",
    ]


def test_a_linked_ignore_file_stays_as_it_is(tmp_path):
    folder = tmp_path / "project" / ".anton"
    folder.mkdir(parents=True)
    target = tmp_path / "elsewhere"
    (folder / ".gitignore").symlink_to(target)

    ignore_anton_folder(root=tmp_path / "project")

    assert not target.exists()
    assert (folder / ".gitignore").is_symlink()


def test_the_conversation_folder_is_ignored_and_the_users_own_conversations_files_are_not(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    git(project, "init", "--quiet")
    conversation_id = uuid4()
    (project / "conversations").mkdir()
    (project / "conversations" / "notes.md").write_text("the user's own file")

    ignore_conversation_folder(root=project, conversation_id=conversation_id)
    copy = conversation_folder(root=project, conversation_id=conversation_id) / "attachments" / "1" / "image.png"
    copy.parent.mkdir(parents=True)
    copy.write_bytes(b"an attachment's copy")

    assert (project / "conversations" / str(conversation_id) / ".gitignore").read_text() == ANTON_FOLDER_IGNORE
    assert git(project, "status", "--porcelain", "--untracked-files=all") == "?? conversations/notes.md\n"


async def test_a_factory_turn_with_an_attachment_leaves_the_projects_git_status_clean(factory_home, build_suffix):
    """Every local Anton turn copies the chat's attachments into its Project (ENG-5493), and a Factory agent's Project
    is the user's own checkout. The copy is the path the agent's prompt lists, and the prompt lets it read that."""
    project = factory_home.home / "projects" / "alpha"
    project.mkdir(parents=True)
    git(project, "init", "--quiet")
    stored = _files_root(LOCAL_SCOPE) / str(uuid4()) / "screenshot.png"
    stored.parent.mkdir(parents=True)
    Image.new("RGB", (4, 4), "white").save(stored)

    built = await build_suffix(AntonTurnWorkspace(folders=worktrees(factory_home, "first"), ports={}),
                               attachment=stored)

    (copy,) = project.glob("conversations/*/attachments/*/screenshot.png")
    (web_copy,) = project.glob("conversations/*/attachments-web/*/screenshot-*.png")
    assert git(project, "status", "--porcelain", "--untracked-files=all") == ""
    assert str(web_copy) in built.suffix
    assert f"You may also read the copies of the files attached to this conversation under `{copy.parents[2]}`." in (
        built.suffix)


async def test_only_a_factory_turn_writes_the_ignore_file(factory_home, build_suffix):
    project = (await build_suffix(None)).project
    ignore = project / ".anton" / ".gitignore"
    assert not ignore.exists()
    assert list(project.glob("conversations/*/.gitignore")) == []

    await build_suffix(AntonTurnWorkspace(folders=worktrees(factory_home, "first"), ports={}))

    assert ignore.read_text() == "*\n"
    assert [path.read_text() for path in project.glob("conversations/*/.gitignore")] == ["*\n"]


async def test_a_factory_turn_writes_the_ignore_file_in_each_of_the_agents_checkouts(factory_home, build_suffix):
    """A relative ``.anton/output`` write lands in the agent's checkout, the scratchpad's working directory, and the
    agent's ``git add -A`` there commits none of it."""
    first, second = worktrees(factory_home, "first", "second")
    for checkout in (first, second):
        git(checkout, "init", "--quiet")
    (second / ".anton").mkdir()
    (second / ".anton" / ".gitignore").write_text("memory/\n")

    await build_suffix(AntonTurnWorkspace(folders=(first, second), ports={}))
    (first / ".anton" / "output").mkdir(parents=True)
    (first / ".anton" / "output" / "notes.txt").write_text("a relative write")
    git(first, "add", "-A")

    assert (first / ".anton" / ".gitignore").read_text() == ANTON_FOLDER_IGNORE
    assert git(first, "diff", "--cached", "--name-only") == ""
    assert git(first, "status", "--porcelain", "--untracked-files=all") == ""
    assert (second / ".anton" / ".gitignore").read_text() == "memory/\n"


async def test_a_checkout_that_cant_take_the_ignore_file_only_logs_and_the_turn_goes_on(
    factory_home, build_suffix, caplog,
):
    """A file named ``.anton`` stands where the folder would go, so the write fails; the turn is still built, and the
    agent's other checkout still gets its file."""
    (factory_home.home / "projects" / "alpha").mkdir(parents=True)
    blocked, first = worktrees(factory_home, "blocked", "first")
    (blocked / ".anton").write_text("not a folder")

    with caplog.at_level(logging.WARNING, logger=anton_launch.__name__):
        built = await build_suffix(AntonTurnWorkspace(folders=(blocked, first), ports={}))

    assert built.suffix
    assert (blocked / ".anton").read_text() == "not a folder"
    assert (first / ".anton" / ".gitignore").read_text() == ANTON_FOLDER_IGNORE
    records = [record for record in caplog.records if record.name == anton_launch.__name__]
    assert [(record.getMessage(), record.folder_path) for record in records] == [
        ("Factory couldn't write .anton/.gitignore", str(blocked)),
    ]
