"""A give-back's personal-project lock on PostgreSQL, the database every hosted server runs.

Two give-backs on one replica already wait on the keyed process lock, so the
SQLite suite (tests/test_private_projects.py) can't show the other replicas'
half: the session advisory lock. Here another connection holds that lock, as
a give-back on another replica would. These run when COWORK_TEST_POSTGRES_URI
points at a disposable database, as CI's service tests do.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from uuid import UUID

import pytest
from fastapi import HTTPException
from sqlalchemy import text
from sqlmodel import Session, select

from cowork.common.settings.app_settings import get_app_settings
from cowork.db import session as db_session
from cowork.db.scoped import ScopedSession, TenantScope
from cowork.models.project import Project
from cowork.models.shared_resource import SharedResourceAttribution
from cowork.principal import Principal
from cowork.services import shared_resources
from cowork.services.artifact_ownership import artifact_resource_key
from cowork.services.project_give_back import give_back_artifact, personal_label
from cowork.services.projects import ProjectService
from cowork.services.shared_resources import (
    ARTIFACT,
    PERSONAL_PROJECT,
    SharedResourceAccess,
    advisory_lock_key,
)
from cowork.services.task_objects import TaskObjectService
from tests.test_channel_binding_delete import postgres_engine  # noqa: F401  (fixture)

pytestmark = pytest.mark.postgres_service

ORG = "6ba7b810-9dad-11d1-80b4-00c04fd430c8"
ALICE = "a1111111-1111-4111-8111-111111111111"
BOB = "b2222222-2222-4222-8222-222222222222"


@pytest.fixture()
def hosted(postgres_engine, tmp_path, monkeypatch):  # noqa: F811
    """An org-mode server's settings over the disposable database."""
    monkeypatch.setenv("COWORK_HOME", str(tmp_path))
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    monkeypatch.setenv("COWORK_SHARED_DIR", str(tmp_path / "shared"))
    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    get_app_settings.cache_clear()
    yield postgres_engine
    get_app_settings.cache_clear()


def _service(engine, user: str) -> ProjectService:
    return ProjectService(
        ScopedSession(
            db_session.get_session_factory(engine)(),
            TenantScope(org_mode=True, org_id=ORG, user_id=user),
        )
    )


def _alices_project_holding_bobs_chart(engine) -> Project:
    alice = _service(engine, ALICE)
    try:
        project = alice.create_project("team-work")
    finally:
        alice.session.close()
    folder = Path(project.path) / ".anton" / "artifacts" / "bobs-chart"
    folder.mkdir(parents=True)
    (folder / "index.html").write_text("<html></html>")
    (folder / "metadata.json").write_text(
        json.dumps({"slug": "bobs-chart", "name": "bobs-chart", "type": "html-app"})
    )
    with Session(engine) as raw:
        raw.add(
            SharedResourceAttribution(
                org_id=ORG,
                resource_kind=ARTIFACT,
                resource_key=artifact_resource_key(project.id, "bobs-chart"),
                created_by_id=BOB,
                updated_by_id=BOB,
            )
        )
        raw.commit()
    return project


def _give_back(engine, project_id: UUID) -> Project:
    alice = _service(engine, ALICE)
    try:
        source = alice.get_project(project_id)
        access = SharedResourceAccess(
            alice.session, Principal(user_id=ALICE, org_id=ORG)
        )
        return give_back_artifact(alice, source, "bobs-chart", BOB, access=access)
    finally:
        alice.session.close()


def _bobs_personal_projects(engine, source: Project) -> list[Project]:
    with Session(engine) as raw:
        return list(
            raw.exec(
                select(Project).where(
                    Project.org_id == ORG,
                    Project.created_by == BOB,
                    Project.display_name == personal_label(source),
                )
            ).all()
        )


def _lock_key(source: Project) -> int:
    return advisory_lock_key(
        f"{ORG}\0{PERSONAL_PROJECT}\0{BOB}:{personal_label(source)}".encode()
    )


def test_a_give_back_waits_for_another_replicas_lock_and_makes_nothing_when_it_gives_up(
    hosted, monkeypatch
):
    """Another replica holds Bob's personal-project lock. The give-back here
    waits for it, answers the busy 503 when it runs out of time, and makes no
    project; once the lock is free, it makes one and moves the chart."""
    source = _alices_project_holding_bobs_chart(hosted)
    chart = Path(source.path) / ".anton" / "artifacts" / "bobs-chart"
    monkeypatch.setattr(shared_resources, "RESOURCE_LOCK_TIMEOUT_SECONDS", 0.5)
    with hosted.connect() as other_replica:
        assert other_replica.execute(
            text("SELECT pg_try_advisory_lock(:k)"), {"k": _lock_key(source)}
        ).scalar()
        with pytest.raises(HTTPException) as busy:
            _give_back(hosted, source.id)
        assert busy.value.status_code == 503
        assert _bobs_personal_projects(hosted, source) == []
        assert (chart / "index.html").is_file()
        other_replica.execute(
            text("SELECT pg_advisory_unlock(:k)"), {"k": _lock_key(source)}
        )

    dest = _give_back(hosted, source.id)

    assert [p.id for p in _bobs_personal_projects(hosted, source)] == [dest.id]
    assert (
        Path(dest.path) / ".anton" / "artifacts" / "bobs-chart" / "index.html"
    ).is_file()
    assert not chart.exists()


def test_a_give_back_holds_the_lock_on_postgres_until_its_move_ends(
    hosted, monkeypatch
):
    """The lock covers the move, not only the project's making: another
    replica can't take it while the chart is moving, so a project this
    give-back made and may remove is one no other give-back found."""
    source = _alices_project_holding_bobs_chart(hosted)
    moving, finish = threading.Event(), threading.Event()
    real_move = TaskObjectService.give_back_artifact

    def slow_move(self, *args, **kwargs):
        moving.set()
        assert finish.wait(timeout=10)
        return real_move(self, *args, **kwargs)

    monkeypatch.setattr(TaskObjectService, "give_back_artifact", slow_move)
    result: list[Project] = []
    giving_back = threading.Thread(
        target=lambda: result.append(_give_back(hosted, source.id))
    )
    giving_back.start()
    try:
        assert moving.wait(timeout=10)
        with hosted.connect() as other_replica:
            assert (
                other_replica.execute(
                    text("SELECT pg_try_advisory_lock(:k)"), {"k": _lock_key(source)}
                ).scalar()
                is False
            )
    finally:
        finish.set()
        giving_back.join(timeout=30)

    assert len(result) == 1
    with hosted.connect() as other_replica:
        assert (
            other_replica.execute(
                text("SELECT pg_try_advisory_lock(:k)"), {"k": _lock_key(source)}
            ).scalar()
            is True
        )
        other_replica.execute(
            text("SELECT pg_advisory_unlock(:k)"), {"k": _lock_key(source)}
        )
