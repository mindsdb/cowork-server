"""Reservations shown in Factory stay unique across asks, Code and sidecar restarts."""

import socket
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import UUID, uuid4

import httpx
import pytest
from alembic import command

from cowork.coding.contracts import CodingSession, WorkspaceKind
from cowork.coding.project_models import CodeProject, ProjectCommand, ProjectEnvironment, RepositoryResource
from cowork.coding.store import CodingStore
from cowork.coding.workspace import WorkspaceError
from cowork.factory import worktree_ports as ports
from cowork.factory.connection_rules import migration_engine
from cowork.factory.lineage import factory_alembic_config, run_factory_migrations
from cowork.factory.write_path import dispose_engines, write_transaction
from cowork.models.project import Project
from cowork.server import create_app
from tests.factory import test_start_box
from tests.factory.test_handoff_answers import _branch_start, _gate, _launch_writer, _only_card, _start_item
from tests.factory.test_launch_go import WINDOW
from tests.factory.test_start_box import PICK
from tests.factory.test_worktrees import git, make_repository

api = test_start_box.api
body = test_start_box.body


async def test_a_restarted_sidecar_previews_and_starts_another_writer_while_the_first_keeps_its_ports(
    api, body, factory_home, tmp_path, add_work_item_project_resources,
):
    repo = make_repository(tmp_path, "app")
    setup = ProjectCommand(id="save-ports", label="Record the development ports", phase="setup", argv=[
        sys.executable, "-c", "import os, pathlib; pathlib.Path('setup-env.txt').write_text(os.environ['PORT'] + ',' + os.environ['API_PORT'])",
    ])
    add_work_item_project_resources(RepositoryResource(
        id="app", name="app", local_path=str(repo), source_url="https://github.com/example/app", default_branch="staging",
        commands=[setup],
    ))
    with write_transaction(db_uri=factory_home.db_uri) as db:
        db.get(Project, UUID(body["project_id"])).code_environment = {"port_names": ["PORT", "API_PORT"]}
    route = "/api/v1/factory/worktrees"

    async def start_writer(client, name):
        item, _ = await _start_item(client, {**body, "request_id": str(uuid4())}, "feature")
        ask = await _gate(client, item)
        card = _only_card(factory_home)
        preview = await client.post(f"{route}/preview", headers=WINDOW, json={
            "work_item_id": item, "flow_agent": "build", "ask_id": ask, "opened_seq": card.opened_seq,
        })
        assert preview.status_code == 200, preview.text
        numbers = preview.json()["ports"]
        assert set(numbers) == {"PORT", "API_PORT"}
        approved = await _branch_start(client, card, pick=PICK, name=name)
        assert approved.status_code == 200, approved.text
        writer = await _launch_writer(client, card)
        return writer, numbers

    async with api as client:
        first, first_ports = await start_writer(client, "first-branch")
    dispose_engines()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url=str(api.base_url)) as restarted:
        second, second_ports = await start_writer(restarted, "second-branch")
        assert set(first_ports.values()).isdisjoint(second_ports.values())
        for writer, shown, branch in ((first, first_ports, "first-branch"), (second, second_ports, "second-branch")):
            response = await restarted.post(f"{route}/restore", headers=WINDOW, json={"session_id": writer, "env": {}})
            assert response.status_code == 200, response.text
            assert response.json()["ports"] == shown
            folder, = response.json()["worktrees"]
            path = Path(folder["path"])
            assert git(path, "branch", "--show-current") == branch
            assert (path / "setup-env.txt").read_text() == f"{shown['PORT']},{shown['API_PORT']}"


@pytest.fixture
def project(factory_home):
    run_factory_migrations(db_uri=factory_home.db_uri)
    return CodeProject(id="project", name="Project", environment=ProjectEnvironment(port_names=["PORT", "API_PORT"]))


def test_simultaneous_previews_promote_their_ports_and_share_codes_pool_after_restart(factory_home, project):
    uri = factory_home.db_uri

    def preview(ask):
        with write_transaction(db_uri=uri) as db:
            return ports.preview_ports(session=db, code=project, ask_id=ask, opened_seq=1)

    with ThreadPoolExecutor(2) as executor:
        build, review = executor.map(preview, ["a", "b"])
    assert set(build) == set(review) == {"PORT", "API_PORT"}
    assert len(set((*build.values(), *review.values()))) == 4
    assert all(41000 <= number <= 49999 for number in (*build.values(), *review.values()))
    assert preview("a") == build

    with write_transaction(db_uri=uri) as db:
        assert ports.acquire_ports(session=db, code=project, ask_id="a", opened_seq=1, session_id="build") == build
        ports.close_port_previews(session=db, ask_id="a", opened_seq=1)
        assert ports.acquire_ports(session=db, code=project, ask_id="b", opened_seq=1, session_id="review") == review
    dispose_engines()
    allocator = ports.code_port_allocator(db_uri=uri)
    code = allocator.allocate("code-task", ["PORT", "API_PORT"])
    assert len(set((*code.values(), *build.values(), *review.values()))) == 6
    assert dict(ports.engine_ports(db_uri=uri, session_id="build")) == build
    assert dict(ports.engine_ports(db_uri=uri, session_id="review")) == review
    with write_transaction(db_uri=uri) as db:
        ports.release_ports(session=db, session_id="build")
        ports.release_ports(session=db, session_id="build")
    assert preview("next") == build
    assert dict(ports.engine_ports(db_uri=uri, session_id="review")) == review


def test_cancelled_opening_rollback_and_stale_port_settings(factory_home, project):
    uri = factory_home.db_uri
    with write_transaction(db_uri=uri) as db:
        first = ports.preview_ports(session=db, code=project, ask_id="old", opened_seq=10)
        ports.close_port_previews(session=db, ask_id="old", opened_seq=10)
    with pytest.raises(RuntimeError, match="checkout failed"):
        with write_transaction(db_uri=uri) as db:
            assert ports.acquire_ports(session=db, code=project, session_id="failed", ask_id=None, opened_seq=None) == first
            raise RuntimeError("checkout failed")
    assert not ports.engine_ports(db_uri=uri, session_id="failed")
    with write_transaction(db_uri=uri) as db:
        assert ports.preview_ports(session=db, code=project, ask_id="new", opened_seq=12) == first
    project.environment.port_names = ["WEB_PORT"]
    with pytest.raises(WorkspaceError, match="port names changed"):
        with write_transaction(db_uri=uri) as db:
            ports.acquire_ports(session=db, code=project, session_id="new", ask_id="new", opened_seq=12)
    with write_transaction(db_uri=uri) as db:
        refreshed = ports.preview_ports(session=db, code=project, ask_id="new", opened_seq=12)
        assert refreshed.keys() == {"WEB_PORT"}
        assert ports.acquire_ports(session=db, code=project, session_id="new", ask_id="new", opened_seq=12) == refreshed


def test_recovery_reserves_pre_upgrade_code_ports_before_the_first_hosted_start(factory_home, project):
    uri = factory_home.db_uri
    store = CodingStore(factory_home.home / "coding")
    old = CodingSession(id="already-running", title="server", model="m", engine_id="codex", engine_adapter_version="1",
                        source_path="/code", workspace_path="/code", workspace_kind=WorkspaceKind.direct_folder,
                        allocated_ports={"PORT": 41000, "API_PORT": 41001})
    store.save_session(old)
    ports.recover_code_ports(db_uri=uri, root=store.root)
    with write_transaction(db_uri=uri) as db:
        selected = ports.preview_ports(session=db, code=project, ask_id="hosted", opened_seq=9)
    assert set(selected.values()).isdisjoint(old.allocated_ports.values())
    ports.code_port_allocator(db_uri=uri).release(old.id)
    with write_transaction(db_uri=uri) as db:
        again = ports.preview_ports(session=db, code=project, ask_id="next", opened_seq=10)
        assert again == old.allocated_ports


def test_parallel_parts_from_one_opening_get_separate_ports_and_cancel_independently(factory_home, project):
    scope = {"ask_id": "approve-plan", "opened_seq": 19, "code": project}
    with write_transaction(db_uri=factory_home.db_uri) as db:
        a = ports.preview_ports(session=db, part_label="a", **scope)
        b = ports.preview_ports(session=db, part_label="b", **scope)
        assert set(a.values()).isdisjoint(b.values())
        assert ports.acquire_ports(session=db, session_id="part-b", part_label="b", **scope) == b
        ports.close_port_previews(session=db, ask_id="approve-plan", opened_seq=19)
    with write_transaction(db_uri=factory_home.db_uri) as db:
        assert ports.session_ports(session=db, session_id="part-b") == b
        assert ports.preview_ports(session=db, part_label="c", **scope) == a


def test_other_program_taking_a_previewed_port_requires_a_new_preview(factory_home, project):
    scope = {"ask_id": "opening", "opened_seq": 4, "code": project}
    with write_transaction(db_uri=factory_home.db_uri) as db:
        first = ports.preview_ports(session=db, **scope)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", first["PORT"]))
        with pytest.raises(WorkspaceError, match="now in use"):
            with write_transaction(db_uri=factory_home.db_uri) as db:
                ports.acquire_ports(session=db, session_id="writer", **scope)
        with write_transaction(db_uri=factory_home.db_uri) as db:
            replacement = ports.preview_ports(session=db, **scope)
            assert first["PORT"] not in replacement.values()
            assert ports.acquire_ports(session=db, session_id="writer", **scope) == replacement


@pytest.mark.parametrize("name", ["mindshub_codex_api_key", "CODEX_HOME", "home", "Path", "CLAUDE_CONFIG_DIR"])
def test_the_engines_own_environment_names_cannot_be_requested_as_ports(factory_home, project, name):
    project.environment.port_names = [name]
    with write_transaction(db_uri=factory_home.db_uri) as db:
        with pytest.raises(WorkspaceError, match="reserved for the agent.s environment"):
            ports.preview_ports(session=db, code=project, ask_id="opening", opened_seq=1)


def test_downgrade_preserves_a_live_factory_port_reservation(factory_home, project):
    uri = factory_home.db_uri
    with write_transaction(db_uri=uri) as db:
        held = ports.acquire_ports(session=db, code=project, session_id="writer", ask_id="launch", opened_seq=14)
    engine = migration_engine(db_uri=uri)
    config = factory_alembic_config()
    try:
        with pytest.raises(RuntimeError, match="Release Factory port reservations"), engine.begin() as connection:
            config.attributes["connection"] = connection
            command.downgrade(config, "b3a911077a01")
        assert dict(ports.engine_ports(db_uri=uri, session_id="writer")) == held
        with write_transaction(db_uri=uri) as db:
            ports.release_ports(session=db, session_id="writer")
        with engine.begin() as connection:
            config.attributes["connection"] = connection
            command.downgrade(config, "b3a911077a01")
        # The managed hooks and the proposal go come before the branch worktrees in the chain, so they stay applied.
        assert factory_home.rows(sql="SELECT version_num FROM alembic_version_factory") == [("b3a911077a01",)]
    finally:
        engine.dispose()
