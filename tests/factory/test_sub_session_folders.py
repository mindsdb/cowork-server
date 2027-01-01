"""What a sub-session's folder holds once it goes: the commits and files that are kept, and the ones a confirm names."""

import shutil
from pathlib import Path, PurePosixPath, PureWindowsPath
from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlmodel import select

from cowork.coding.project_models import RepositoryResource
from cowork.coding.workspace import WorkspaceError
from cowork.factory import events, worktrees
from cowork.factory.contract import FACTORY_WORK_ITEMS_PATH
from cowork.factory.models import AskRow, FactoryWorktree
from cowork.factory.records_delete import delete_agent_records
from cowork.factory.session_end import close_check
from cowork.factory.worktrees import WorktreeRefused, _listed_head, release_worktrees
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory import test_sub_sessions
from tests.factory.test_branch_worktrees import ROUTE, api, body  # noqa: F401
from tests.factory.test_handoff_answers import _spawn
from tests.factory.test_launch_go import OWNER, WINDOW, check
from tests.factory.test_start_box import START
from tests.factory.test_sub_sessions import _event, _launch, _start
from tests.factory.test_worktrees import git, make_repository

build = test_sub_sessions.build
SHA = "a" * 40


@pytest.fixture
async def session(build):  # noqa: F811
    """A running sub-session of the Build, and its folder."""
    session_id, _, (entry,) = await _launch(build, (await _start(build, build.session_id)).json())
    return SimpleNamespace(id=session_id, folder=Path(entry["path"]))


def _edit(folder: Path) -> None:
    """One staged change with a later one on top, one changed file and one untracked file."""
    (folder / "README.md").write_text("staged\n")
    git(folder, "add", "README.md")
    (folder / "README.md").write_text("on top\n")
    (folder / "retry.py").write_text("attempts = 1\n")
    (folder / "new file.py").write_text("x\n")


def _ends(world, session_id: str, *, reason: str) -> None:
    source = "launcher" if reason == "end_agent" else "hook"
    _event(world, session_id, events.SessionEnded, events.ReasonData(reason=reason), source=source)


def _refs(world, kind: str) -> list[str]:
    return git(world.source, "for-each-ref", "--format=%(objectname)", f"refs/cowork/{kind}").splitlines()


def _release(world, session_id: str) -> None:
    release_worktrees(db_uri=world.db_uri, owner_user_id=OWNER, session_id=session_id)


async def _restore(world, session_id: str):
    return await world.client.post(f"{ROUTE}/restore", headers=WINDOW, json={"session_id": session_id, "env": {}})


@pytest.mark.parametrize(("listed", "folder", "head"), [
    ("C:/Users/me/work trees/s/parser", PureWindowsPath(r"C:\Users\me\work trees\s\parser"), SHA),
    ("c:/users/me/work trees/s/parser", PureWindowsPath(r"C:\Users\me\work trees\s\parser"), SHA),
    ("/w/s/parser", PurePosixPath("/w/s/parser"), SHA),
    ("/w/s/Parser", PurePosixPath("/w/s/parser"), None),
])
def test_a_listed_folder_is_matched_as_a_path(listed, folder, head):
    listing = f"worktree /elsewhere\0HEAD {'b' * 40}\0detached\0\0worktree {listed}\0HEAD {SHA}\0detached\0\0"
    assert _listed_head(listing=listing, folder=folder) == head


async def test_a_folder_whose_commit_git_cannot_read_stays(build, session, monkeypatch):  # noqa: F811
    monkeypatch.setattr(worktrees, "_worktree_head", lambda *_, **__: None)
    with pytest.raises(WorktreeRefused):
        _release(build, session.id)
    assert session.folder.is_dir() and _refs(build, "sub-sessions") == []


async def test_a_sub_session_that_exits_keeps_its_uncommitted_files_and_a_restore_puts_them_back(build, session):  # noqa: F811
    _edit(session.folder)
    before = git(session.folder, "status", "--porcelain")
    _ends(build, session.id, reason="prompt_input_exit")
    _release(build, session.id)
    assert not session.folder.exists()
    saved, = _refs(build, "sub-session-files")
    assert git(build.source, "show", f"{saved}:new file.py") == "x"
    assert git(build.source, "show", f"{saved}:retry.py") == "attempts = 1"

    restored = await _restore(build, session.id)
    assert restored.status_code == 200, restored.text
    assert git(session.folder, "status", "--porcelain") == before
    assert (session.folder / "README.md").read_text() == "on top\n"
    assert git(session.folder, "show", ":README.md") == "staged"
    assert git(session.folder, "rev-parse", "HEAD") == build.tip
    assert _refs(build, "sub-session-files") == []


async def test_a_restore_that_fails_keeps_the_files_for_the_next_one(build, session, monkeypatch):  # noqa: F811
    _edit(session.folder)
    _ends(build, session.id, reason="prompt_input_exit")
    _release(build, session.id)
    saved = _refs(build, "sub-session-files")

    def fail(**_):
        raise WorkspaceError("the store is busy")

    with monkeypatch.context() as patch:
        patch.setattr(worktrees, "_mark_present", fail)
        assert (await _restore(build, session.id)).status_code == 422
    assert not session.folder.exists() and _refs(build, "sub-session-files") == saved
    assert (await _restore(build, session.id)).status_code == 200
    assert (session.folder / "new file.py").read_text() == "x\n"


async def test_files_the_person_was_shown_go_with_end(build, session):  # noqa: F811
    _edit(session.folder)
    _ends(build, session.id, reason="end_agent")
    _release(build, session.id)
    assert not session.folder.exists() and _refs(build, "sub-session-files") == []
    assert _refs(build, "sub-sessions") == [build.tip]


async def test_deleting_its_records_drops_what_git_kept_for_it_alone(build, session):  # noqa: F811
    other, _, (entry,) = await _launch(build, (await _start(build, build.session_id)).json())
    for session_id, folder in ((session.id, session.folder), (other, Path(entry["path"]))):
        _edit(folder)
        git(folder, "commit", "-q", "-m", session_id)
        _ends(build, session_id, reason="prompt_input_exit")
        _release(build, session_id)
    assert (len(_refs(build, "sub-sessions")), len(_refs(build, "sub-session-files"))) == (2, 2)
    delete_agent_records(db_uri=build.db_uri, user_id=OWNER, session_id=session.id)
    kept, = _refs(build, "sub-sessions")
    assert git(build.source, "log", "-1", "--format=%s", kept) == other
    assert len(_refs(build, "sub-session-files")) == 1


async def test_a_folder_deleted_by_hand_keeps_its_commit_before_it_reads_removed(build, session, monkeypatch):  # noqa: F811
    git(session.folder, "commit", "-q", "--allow-empty", "-m", "fix")
    commit = git(session.folder, "rev-parse", "HEAD")
    shutil.rmtree(session.folder)

    def stop(**_):
        raise WorkspaceError("stopped here")

    with monkeypatch.context() as patch:
        patch.setattr(worktrees, "_mark_removed", stop)
        assert (await _restore(build, session.id)).status_code == 422
    assert _refs(build, "sub-sessions") == [commit]


async def test_end_says_which_folder_it_could_not_read(build, session):  # noqa: F811
    (session.folder / ".git").write_text("gitdir: /nowhere\n")
    answer = close_check(db_uri=build.db_uri, session_id=session.id)
    assert (answer.uncommitted_files, answer.uncommitted_count, answer.unread_folders) == ([], 0, ["parser"])


async def test_with_several_folders_each_file_names_its_repository(
    build, session, tmp_path, add_work_item_project_resources,  # noqa: F811
):
    web = make_repository(tmp_path, "web")
    add_work_item_project_resources(RepositoryResource(
        id="web", name="web", source_url="https://github.com/example/web", local_path=str(web), default_branch="staging",
    ))
    second = session.folder.parent / "web"
    git(web, "worktree", "add", "-q", "--detach", str(second), "staging")
    with write_transaction(db_uri=build.db_uri) as db:
        first = db.exec(select(FactoryWorktree).where(FactoryWorktree.session_id == session.id)).one()
        fields = {name: getattr(first, name) for name in FactoryWorktree.model_fields if name not in ("id", "public_id")}
        db.add(FactoryWorktree(**{**fields, "public_id": f"wt_{uuid4().hex}", "resource_id": "web", "path": str(second),
                                  "source_path": str(web), "position": first.position + 1}))
    (session.folder / "retry.py").write_text("attempts = 1\n")
    (second / "README.md").write_text("changed\n")
    answer = close_check(db_uri=build.db_uri, session_id=session.id)
    assert (answer.uncommitted_files, answer.uncommitted_count) == (["parser · retry.py", "web · README.md"], 2)


async def test_end_names_the_files_of_a_private_folder(api, body, factory_home):  # noqa: F811
    async with api as client:
        created = (await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={**body, "work_kind": "general"})).json()
        world = SimpleNamespace(client=client, db_uri=factory_home.db_uri, item_id=created["id"])
        parent = str(uuid4())
        assert (await check(client, session_id=parent, ask_id=created["proposal_ask_id"])).status_code == 200
        with read_transaction(db_uri=world.db_uri) as db:
            ask = db.get(AskRow, created["proposal_ask_id"])
            opening = {"ask_id": ask.ask_id, "opened_seq": ask.opened_seq, "work_item_id": created["id"]}
        made = await client.post(ROUTE, headers=WINDOW, json={
            **opening, "flow_agent": "start_work", "env": {}, "session_id": parent})
        assert made.status_code == 200, made.text
        await _spawn(client, parent, folders=made.json()["worktrees"])
        session_id, _, (entry,) = await _launch(world, (await _start(world, parent)).json())
        (Path(entry["path"]) / "notes").mkdir()
        (Path(entry["path"]) / "notes" / "retries.md").write_text("x\n")
        answer = close_check(db_uri=world.db_uri, session_id=session_id)
        assert (answer.uncommitted_files, answer.uncommitted_count) == (["notes/retries.md"], 1)


@pytest.mark.parametrize("action", ["done", "drop"])
async def test_closing_the_work_item_names_each_sub_sessions_uncommitted_files_first(build, session, action):  # noqa: F811
    _edit(session.folder)
    url = f"{FACTORY_WORK_ITEMS_PATH}/{build.item_id}/{action}"
    shown = (await build.client.post(url, headers=START)).json()
    assert shown["needs_confirm"]
    assert shown["session_files"] == [{
        "work_item_id": build.item_id, "session_id": session.id, "number": 1,
        "files": ["README.md", "new file.py", "retry.py"], "count": 3, "unread_folders": [],
    }]
    # A file it writes after the confirm opened isn't in the list the person read, so the close asks again.
    (session.folder / "later.py").write_text("y\n")
    again = (await build.client.post(url, headers=START, json={
        "confirm": True, "confirmation_token": shown["confirmation_token"]})).json()
    assert again["needs_confirm"] and "later.py" in again["session_files"][0]["files"]
    closed = (await build.client.post(url, headers=START, json={
        "confirm": True, "confirmation_token": again["confirmation_token"]})).json()
    assert closed["closed" if action == "done" else "dropped"], closed


async def test_a_close_with_nothing_to_lose_names_no_session_files(build, session):  # noqa: F811
    shown = (await build.client.post(f"{FACTORY_WORK_ITEMS_PATH}/{build.item_id}/done", headers=START)).json()
    assert shown["session_files"] == []
