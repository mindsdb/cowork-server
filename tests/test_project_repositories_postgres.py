"""A project's repository rows on PostgreSQL, the database every hosted server runs.

The revision's downgrade and upgrade keep every project row, a project delete
takes its rows with foreign keys on, and two writers to one project count its
rows one after the other, so the project never passes MAX_PROJECT_RESOURCES.
SQLite ignores FOR UPDATE, and run_db gives it one unit slot
(cowork.db.units._slots), so the SQLite suite (tests/test_project_repositories.py)
can't show the last one. These run when
COWORK_TEST_POSTGRES_URI points at a disposable database, as CI's service
tests do.
"""

from __future__ import annotations

import threading
import time
from uuid import UUID, uuid4

import pytest
from alembic import command
from alembic.config import Config
from pydantic import TypeAdapter
from sqlalchemy import inspect, text
from sqlmodel import Session, select

from cowork.coding.project_models import MAX_PROJECT_RESOURCES, ProjectResource
from cowork.db import session as db_session
from cowork.db.scoped import ScopedSession, TenantScope
from cowork.models.project import Project
from cowork.models.project_repository import ProjectRepository
from cowork.services.project_repositories import (
    ProjectRepositoryService,
    ProjectResourceConflictError,
    location_key,
)
from cowork.services.projects import ProjectService
from tests.test_channel_binding_delete import postgres_engine  # noqa: F401  (fixture)

pytestmark = pytest.mark.postgres_service

ORG_ID = "44444444-4444-4444-8444-444444444444"
OWNER = "55555555-5555-4555-8555-555555555555"
PREVIOUS_HEAD = "c33e840ac409"
RESOURCE = TypeAdapter(ProjectResource)


def _remote(index: int) -> ProjectResource:
    return RESOURCE.validate_python(
        {"kind": "repository", "id": f"r{index}", "name": f"r{index}", "source_url": f"https://github.com/example/r{index}"}
    )


def _scoped(engine) -> ScopedSession:
    """A writer's session, built as a database unit builds its own: its own
    connection, keeping its rows across commits."""
    return ScopedSession(
        db_session.get_session_factory(engine)(), TenantScope(org_mode=True, org_id=ORG_ID, user_id=OWNER)
    )


def _project(engine, *, name: str = "alpha") -> Project:
    project = Project(id=uuid4(), name=name, display_name=name.title(), path=f"/projects/{name}", org_id=ORG_ID)
    with Session(engine, expire_on_commit=False) as raw:
        raw.add(project)
        raw.commit()
    return project


def _row(project_id: UUID, index: int) -> ProjectRepository:
    resource = _remote(index)
    return ProjectRepository(
        project_id=project_id,
        resource_id=resource.id,
        kind=resource.kind,
        position=index,
        resource=resource.model_dump(mode="json"),
        location_key=location_key(resource),
        org_id=ORG_ID,
    )


def _count(engine, project_id: UUID) -> int:
    with Session(engine) as raw:
        return len(raw.exec(select(ProjectRepository).where(ProjectRepository.project_id == project_id)).all())


def _project_fields(engine) -> list[tuple]:
    with engine.connect() as connection:
        return connection.execute(text("SELECT id, name, display_name, path FROM projects ORDER BY name")).all()


def _wait_for_a_lock_wait(engine) -> None:
    """Return once a backend of this database waits on a lock."""
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        with engine.connect() as connection:
            waiting = connection.execute(
                text(
                    "SELECT count(*) FROM pg_stat_activity "
                    "WHERE datname = current_database() AND wait_event_type = 'Lock'"
                )
            ).scalar_one()
        if waiting:
            return
        time.sleep(0.05)
    raise AssertionError("no writer waited on the project's lock")


def test_the_revision_keeps_every_project_and_goes_both_ways(postgres_engine):
    _project(postgres_engine, name="alpha")
    _project(postgres_engine, name="beta")
    before = _project_fields(postgres_engine)

    command.downgrade(Config("alembic.ini"), PREVIOUS_HEAD)
    inspect(postgres_engine).clear_cache()
    assert _project_fields(postgres_engine) == before
    assert "project_repositories" not in inspect(postgres_engine).get_table_names()
    assert not any(c["name"].startswith("code_") for c in inspect(postgres_engine).get_columns("projects"))

    command.upgrade(Config("alembic.ini"), "head")
    assert _project_fields(postgres_engine) == before
    assert "project_repositories" in inspect(postgres_engine).get_table_names()


def test_deleting_a_project_deletes_its_rows(postgres_engine, tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_HOME", str(tmp_path))
    monkeypatch.setenv("COWORK_SHARED_DIR", str(tmp_path))
    from cowork.common.settings.app_settings import get_app_settings

    get_app_settings.cache_clear()
    project = _project(postgres_engine)
    keep = _project(postgres_engine, name="keep")
    with Session(postgres_engine) as raw:
        raw.add(_row(project.id, 0))
        raw.add(_row(project.id, 1))
        raw.add(_row(keep.id, 0))
        raw.commit()

    assert ProjectService(_scoped(postgres_engine)).delete_project(project.id) is True

    assert _count(postgres_engine, project.id) == 0
    assert _count(postgres_engine, keep.id) == 1


def test_two_writers_never_take_a_project_past_its_limit(postgres_engine):
    project = _project(postgres_engine)
    with Session(postgres_engine) as raw:
        for index in range(MAX_PROJECT_RESOURCES - 1):
            raw.add(_row(project.id, index))
        raw.commit()

    # The first writer holds the project's row, as add_resource does, and adds
    # the last row the project has room for.
    first = Session(postgres_engine)
    first.exec(select(Project).where(Project.id == project.id).with_for_update()).one()
    outcome: dict[str, object] = {}

    def second_writer() -> None:
        # Closed after, as a database unit closes its session.
        session = _scoped(postgres_engine)
        try:
            outcome["added"] = ProjectRepositoryService(session).add_resource(
                project, _remote(MAX_PROJECT_RESOURCES)
            )
        except ProjectResourceConflictError as exc:
            outcome["refused"] = exc
        finally:
            session.close()

    thread = threading.Thread(target=second_writer)
    thread.start()
    try:
        _wait_for_a_lock_wait(postgres_engine)
        first.add(_row(project.id, MAX_PROJECT_RESOURCES - 1))
        first.commit()
    finally:
        thread.join(timeout=30)
        first.close()

    assert "refused" in outcome, outcome
    assert _count(postgres_engine, project.id) == MAX_PROJECT_RESOURCES


def test_import_revision_preserves_long_identifiers_and_refuses_a_lossy_downgrade(postgres_engine):
    config = Config("alembic.ini")
    previous = "520cc442e726"
    identifier = _project(postgres_engine).id
    with postgres_engine.begin() as connection:
        connection.execute(text("UPDATE projects SET code_default_engine_id = :value WHERE id = :id"),
                           {"value": "e" * 384, "id": identifier})
    with pytest.raises(RuntimeError, match="exceed 255"):
        command.downgrade(config, previous)
    with postgres_engine.begin() as connection:
        assert connection.execute(text("SELECT code_default_engine_id FROM projects WHERE id = :id"),
                                  {"id": identifier}).scalar_one() == "e" * 384
        assert inspect(connection).has_table("code_project_aliases")
        connection.execute(text("UPDATE projects SET code_default_engine_id = 'codex' WHERE id = :id"), {"id": identifier})
    command.downgrade(config, previous)
    columns = {column["name"]: column["type"] for column in inspect(postgres_engine).get_columns("projects")}
    assert columns["code_default_engine_id"].length == columns["code_default_model"].length == 255
    assert not inspect(postgres_engine).has_table("code_project_aliases")
    command.upgrade(config, "head")
    columns = {column["name"]: column["type"] for column in inspect(postgres_engine).get_columns("projects")}
    assert columns["code_default_engine_id"].length is columns["code_default_model"].length is None
