"""The agent tab reads a file in an agent's working folders, and nothing else, for the signed-in account."""

import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest
from anton.core.llm.provider import StreamToolResult
from fastapi.testclient import TestClient

from cowork import app_secret
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.contract import SESSION_WORKTREE_FILE_PATH, WORKTREE_FILE_NOT_FOUND
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event
from cowork.factory.events import ReasonData, SessionEnded, SessionLaunching, SessionLaunchingData
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import FactoryBranchLease, FactoryBranchWorktree, FactoryWorktree
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_items import create_work_item
from cowork.factory.worktree_file_routes import (
    SessionWorkingFolders, WorktreeFile, WorktreeFileNotFound, session_worktree_file,
)
from cowork.factory.write_path import write_transaction
from cowork.harnesses.anton_harness.agent_files import AgentFiles
from cowork.harnesses.anton_harness.stream_formatter import TurnContext, format_responses_stream, generated_images
from cowork.server import create_app
from tests._launch_handoff import PROOF, TOKEN

OWNER = "owner"
WINDOW = {app_secret.WINDOW_PROOF_HEADER: PROOF}
PNG = b"\x89PNG\r\n\x1a\nimage bytes"


@pytest.fixture
def api(factory_home, handoff_held, monkeypatch):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setenv("COWORK_AUTH_TOKEN", TOKEN)
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    get_app_settings.cache_clear()
    run_factory_migrations(db_uri=factory_home.db_uri)
    client = TestClient(create_app(), base_url="http://127.0.0.1:26866", client=("127.0.0.1", 12345))
    client.headers.update({"Authorization": f"Bearer {TOKEN}"})
    try:
        yield client
    finally:
        client.close()


@pytest.fixture
def item_id(factory_home, factory_work_item_project) -> str:
    return create_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=factory_work_item_project,
                            item=WorkItemCreate(title="Draw the diagram")).id


def _agent(store, *, project_id: str, item_id: str, owner: str = OWNER) -> str:
    session_id = str(uuid4())
    append_event(db_uri=store.db_uri, event=SessionLaunching(
        user_id=owner, project_id=project_id, work_item_id=item_id, session_id=session_id, harness="anton",
        source="launcher", data=SessionLaunchingData(name="Agent", flow_agent="start_work", mode="manual"),
    ))
    return session_id


def _folder(store, tmp_path: Path, *, session_id: str, item_id: str, owner: str = OWNER, removed: bool = False,
            name: str | None = None, position: int = 0) -> tuple[Path, int]:
    """A working folder of the session's, holding ``chart.png``, and its row's id."""
    folder = tmp_path / (name or session_id)
    folder.mkdir()
    (folder / "chart.png").write_bytes(PNG)
    now = datetime.now(UTC)
    with write_transaction(db_uri=store.db_uri) as db:
        row = FactoryWorktree(
            owner_user_id=owner, session_id=session_id, work_item_id=item_id, position=position, kind="worktree",
            path=str(folder), resource_id="app", source_path=str(tmp_path / "source"), commit="0" * 40,
            created_at=now, removed_at=now if removed else None, prepared_at=now,
        )
        db.add(row)
        db.flush()
        return folder, row.id


def _remove(store, worktree_id: int) -> None:
    """Mark the folder removed, as Cowork does when it gives the folder back, while its files stay on disk."""
    with write_transaction(db_uri=store.db_uri) as db:
        db.get(FactoryWorktree, worktree_id).removed_at = datetime.now(UTC)


def _read(api, session_id: str, path: Path | str, *, headers=WINDOW):
    return api.get(SESSION_WORKTREE_FILE_PATH.format(session_id=session_id), params={"path": str(path)}, headers=headers)


def _refused(response) -> bool:
    return (response.status_code, response.json().get("detail")) == (404, WORKTREE_FILE_NOT_FOUND)


def test_a_file_in_the_agents_checkout_is_served_as_files_raw_serves_a_project_file(
    api, factory_home, factory_work_item_project, item_id, tmp_path,
):
    session_id = _agent(factory_home, project_id=factory_work_item_project, item_id=item_id)
    folder, _ = _folder(factory_home, tmp_path, session_id=session_id, item_id=item_id)
    (folder / "docs").mkdir()
    (folder / "docs" / "arch.png").write_bytes(PNG)

    for path in (folder / "chart.png", folder / "docs" / "arch.png"):
        response = _read(api, session_id, path)
        assert response.status_code == 200, response.text
        assert response.content == PNG
        assert response.headers["content-type"] == "image/png"
        assert response.headers["content-disposition"].startswith("attachment;")
    # A link inside the checkout to another of its files resolves inside it.
    (folder / "latest.png").symlink_to(folder / "chart.png")
    assert _read(api, session_id, folder / "latest.png").content == PNG


def test_the_route_takes_the_window_proof(api, factory_home, factory_work_item_project, item_id, tmp_path):
    session_id = _agent(factory_home, project_id=factory_work_item_project, item_id=item_id)
    folder, _ = _folder(factory_home, tmp_path, session_id=session_id, item_id=item_id)

    assert _read(api, session_id, folder / "chart.png", headers={}).status_code == 403


def test_a_sidecar_without_a_launch_hand_off_serves_no_file(
    api, factory_home, factory_work_item_project, item_id, tmp_path, monkeypatch,
):
    """Where no hand-off is held, as for a sidecar started from a terminal, the proof check passes everything, so a
    caller with the bearer token alone, such as agent code, would read any agent's checkout."""
    session_id = _agent(factory_home, project_id=factory_work_item_project, item_id=item_id)
    folder, _ = _folder(factory_home, tmp_path, session_id=session_id, item_id=item_id)
    monkeypatch.setattr(app_secret, "_handoff", None)

    for headers in ({}, WINDOW):
        response = _read(api, session_id, folder / "chart.png", headers=headers)
        assert (response.status_code, response.json()["detail"]) == (403, "window_proof_required")


def test_a_file_outside_the_sessions_folders_is_refused(api, factory_home, factory_work_item_project, item_id, tmp_path):
    """Another agent's checkout, the Project, a link out of the checkout, a ``..`` path, a relative path and a
    folder the session gave back all read as not found."""
    session_id = _agent(factory_home, project_id=factory_work_item_project, item_id=item_id)
    sibling = _agent(factory_home, project_id=factory_work_item_project, item_id=item_id)
    folder, _ = _folder(factory_home, tmp_path, session_id=session_id, item_id=item_id)
    sibling_folder, _ = _folder(factory_home, tmp_path, session_id=sibling, item_id=item_id)
    removed, _ = _folder(factory_home, tmp_path, session_id=session_id, item_id=item_id, removed=True, name="old",
                         position=1)
    project = factory_home.home / "projects" / "alpha"
    project.mkdir(parents=True, exist_ok=True)
    (project / "secret.png").write_bytes(PNG)
    (folder / "escape.png").symlink_to(project / "secret.png")
    (folder / "sub").mkdir()

    assert _read(api, sibling, sibling_folder / "chart.png").status_code == 200
    for path in (
        sibling_folder / "chart.png", project / "secret.png", folder / "escape.png",
        f"{folder}/sub/../chart.png", "chart.png", removed / "chart.png", folder / "missing.png", folder / "sub",
    ):
        assert _refused(_read(api, session_id, path)), path


def test_a_path_outside_every_folder_is_refused_before_anything_on_disk_is_asked_about_it(
    factory_home, factory_work_item_project, item_id, tmp_path, monkeypatch,
):
    """The route and the stream formatter both ask ``session_worktree_file``, which reads the path's spelling against
    the session's folders before any call on disk names it."""
    session_id = _agent(factory_home, project_id=factory_work_item_project, item_id=item_id)
    folder, _ = _folder(factory_home, tmp_path, session_id=session_id, item_id=item_id)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.png").write_bytes(PNG)
    (folder / "escape.png").symlink_to(outside / "secret.png")
    asked: list[str] = []
    for name in ("stat", "lstat"):
        original = getattr(os, name)

        def recording(path, *args, original=original, **kwargs):
            if isinstance(path, (str, os.PathLike)):
                asked.append(os.fspath(path))
            return original(path, *args, **kwargs)

        monkeypatch.setattr(os, name, recording)

    def read(path: Path):
        return session_worktree_file(db_uri=factory_home.db_uri, owner=OWNER, session_id=session_id, path=str(path))

    for path in (outside / "secret.png", outside / "missing.png", Path(f"{folder}-sibling") / "chart.png"):
        with pytest.raises(WorktreeFileNotFound):
            read(path)
        assert not [seen for seen in asked if seen.startswith((str(outside), f"{folder}-sibling"))], path
    # A link inside the folder is resolved, and refused where it leads out of every folder.
    with pytest.raises(WorktreeFileNotFound):
        read(folder / "escape.png")
    assert read(folder / "chart.png") == WorktreeFile(target=folder / "chart.png", folder=folder)


def test_a_folder_is_served_by_its_recorded_and_its_resolved_spelling(
    api, factory_home, factory_work_item_project, item_id, tmp_path,
):
    """A folder recorded through a linked parent, as ``/var`` is on macOS, serves a path spelled as recorded or with
    the links resolved, as the stream formatter names it. A spelling through a link that neither one holds is refused,
    since the spelling is checked before anything on disk is asked about the path."""
    resolved_parent = tmp_path / "private"
    resolved_parent.mkdir()
    linked_parent = tmp_path / "var"
    linked_parent.symlink_to(resolved_parent, target_is_directory=True)
    through_link = _agent(factory_home, project_id=factory_work_item_project, item_id=item_id)
    resolved = _agent(factory_home, project_id=factory_work_item_project, item_id=item_id)
    _folder(factory_home, linked_parent, session_id=through_link, item_id=item_id)
    _folder(factory_home, resolved_parent, session_id=resolved, item_id=item_id)

    for session_id, parents in ((through_link, (linked_parent, resolved_parent)), (resolved, (resolved_parent,))):
        for parent in parents:
            response = _read(api, session_id, parent / session_id / "chart.png")
            assert response.status_code == 200, (parent, response.text)
            assert response.content == PNG
    assert _refused(_read(api, resolved, linked_parent / resolved / "chart.png"))


def test_an_ended_agents_folder_is_served_until_it_is_removed_and_another_accounts_agent_is_refused(
    api, factory_home, factory_work_item_project, item_id, tmp_path, monkeypatch,
):
    """The ended agent's tab keeps showing the charts it drew while its folder exists."""
    session_id = _agent(factory_home, project_id=factory_work_item_project, item_id=item_id)
    folder, _ = _folder(factory_home, tmp_path, session_id=session_id, item_id=item_id)
    assert _read(api, session_id, folder / "chart.png").status_code == 200

    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "another-account")
    assert _refused(_read(api, session_id, folder / "chart.png"))
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)

    append_event(db_uri=factory_home.db_uri, event=SessionEnded(
        user_id=OWNER, project_id=factory_work_item_project, work_item_id=item_id, session_id=session_id,
        harness="anton", source="launcher", data=ReasonData(reason="end_agent"),
    ))
    assert _read(api, session_id, folder / "chart.png").content == PNG

    # A folder of the agent's that is gone from disk leaves its other folders served.
    second, second_id = _folder(factory_home, tmp_path, session_id=session_id, item_id=item_id, name="second",
                                position=1)
    shutil.rmtree(folder)
    assert _read(api, session_id, second / "chart.png").content == PNG

    _remove(factory_home, second_id)
    assert (second / "chart.png").is_file()
    assert _refused(_read(api, session_id, second / "chart.png"))


def test_a_branch_folder_is_served_to_each_agent_that_leased_it_until_it_is_removed(
    api, factory_home, factory_work_item_project, item_id, tmp_path,
):
    """Build's tab keeps showing its charts after Review takes Build's branch folder."""
    writer = _agent(factory_home, project_id=factory_work_item_project, item_id=item_id)
    successor = _agent(factory_home, project_id=factory_work_item_project, item_id=item_id)
    stranger = _agent(factory_home, project_id=factory_work_item_project, item_id=item_id)
    # A branch folder's row carries the folder's key, not the writer's session.
    folder, worktree_id = _folder(factory_home, tmp_path, session_id="branch-folder", item_id=item_id)
    with write_transaction(db_uri=factory_home.db_uri) as db:
        db.add(FactoryBranchWorktree(worktree_id=worktree_id, work_item_id=item_id, resource_id="app",
                                     branch="eng-1-diagram", holder_session_id=writer))
        db.flush()
        for session_id in (writer, successor):
            db.add(FactoryBranchLease(session_id=session_id, worktree_id=worktree_id, ask_id="ask", opened_seq=1,
                                      position=0, acquired_at=datetime.now(UTC)))

    with write_transaction(db_uri=factory_home.db_uri) as db:
        db.get(FactoryBranchWorktree, worktree_id).holder_session_id = successor
    for session_id in (writer, successor):
        assert _read(api, session_id, folder / "chart.png").content == PNG
    assert _refused(_read(api, stranger, folder / "chart.png"))

    _remove(factory_home, worktree_id)
    for session_id in (writer, successor):
        assert _refused(_read(api, session_id, folder / "chart.png"))


def _generated(path: str) -> str:
    """generate_image's result for an image saved at the absolute ``path`` outside the Project, which anton names by
    that path under both keys."""
    return json.dumps({"status": "generated", "path": path, "absolute_path": path, "mime_type": "image/png"})


async def _image_event(context: TurnContext, content: str) -> dict:
    """The ``generate_image`` result's event, as the formatter streams it after the turn's context."""
    async def source():
        yield context
        yield StreamToolResult(name="generate_image", content=content, id="t1")

    events = []
    async for chunk in format_responses_stream(source(), model="m"):
        events += [json.loads(line[len("data:"):]) for line in chunk.splitlines() if line.startswith("data:")]
    (event,) = [event for event in events if event.get("tool_name") == "generate_image"]
    return event


async def test_a_factory_turns_image_event_names_a_checkout_image_by_the_path_this_route_serves(
    api, factory_home, factory_work_item_project, item_id, tmp_path,
):
    """An image the agent saves in its checkout is listed by its absolute path, which the agent tab reads here. An
    image in the Project keeps its Project path, and one in another agent's checkout is not listed."""
    session_id = _agent(factory_home, project_id=factory_work_item_project, item_id=item_id)
    sibling = _agent(factory_home, project_id=factory_work_item_project, item_id=item_id)
    folder, _ = _folder(factory_home, tmp_path, session_id=session_id, item_id=item_id)
    sibling_folder, _ = _folder(factory_home, tmp_path, session_id=sibling, item_id=item_id)
    project = factory_home.home / "projects" / "alpha"
    artifact = project / ".anton" / "artifacts" / "cat" / "cat.png"
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(PNG)
    files = AgentFiles.on_this_server(project)
    folders = SessionWorkingFolders(db_uri=factory_home.db_uri, owner=OWNER, session_id=session_id)
    context = TurnContext(question="Draw the diagram", files=files, working_folders=folders)

    event = await _image_event(context, _generated(str(folder / "chart.png")))

    (image,) = event["generated_images"]
    assert image == {"path": str((folder / "chart.png").resolve())}
    assert _read(api, session_id, image["path"]).content == PNG
    in_project = json.dumps({"path": ".anton/artifacts/cat/cat.png", "absolute_path": str(artifact)})
    assert (await _image_event(context, in_project))["generated_images"] == [{"path": ".anton/artifacts/cat/cat.png"}]
    (tmp_path / "loose.png").write_bytes(PNG)
    for outside in (sibling_folder / "chart.png", folder / "missing.png", tmp_path / "loose.png"):
        assert generated_images(_generated(str(outside)), files, working_folders=folders) == [], outside


async def test_an_ordinary_chat_lists_no_image_outside_its_project(
    factory_home, factory_work_item_project, item_id, tmp_path,
):
    """Without a Factory agent's working folders, the formatter answers as it always has: only Project files, so an
    agent's checkout image is not listed for a chat that isn't that agent's turn."""
    session_id = _agent(factory_home, project_id=factory_work_item_project, item_id=item_id)
    folder, _ = _folder(factory_home, tmp_path, session_id=session_id, item_id=item_id)
    project = factory_home.home / "projects" / "alpha"
    project.mkdir(parents=True, exist_ok=True)

    event = await _image_event(TurnContext(question="Draw", files=AgentFiles.on_this_server(project)),
                               _generated(str(folder / "chart.png")))

    assert event["generated_images"] == []
