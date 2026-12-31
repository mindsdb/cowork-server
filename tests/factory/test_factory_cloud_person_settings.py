"""The settings that are one person's, though their key names nobody (``organization_schema.PERSON_TABLES``), for two
people of one organization on a real PostgreSQL."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID

import pytest
import sqlalchemy as sa
from sqlmodel import select

from cowork.db.scoped import TenantScope
from cowork.factory.caller import working_as
from cowork.factory.models import (
    FactoryNotifierCursorRow, FactoryProjectClaudeTrust, FactoryProjectExtraFolders, FactoryProjectMessageSessions,
    FactoryProjectMode,
)
from cowork.factory.organization_schema import PERSON_TABLES
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory import test_factory_cloud_audience as audience
from tests.factory import test_factory_cloud_organizations as organizations
from tests.factory.test_factory_cloud_audience import Crew
from tests.factory.test_factory_cloud_organizations import ACME, ANA, BEN, CAM

pytestmark = pytest.mark.postgres_service
factory_cloud = organizations.factory_cloud
crew = audience.crew

MODELS = (
    FactoryNotifierCursorRow, FactoryProjectClaudeTrust, FactoryProjectExtraFolders, FactoryProjectMessageSessions,
    FactoryProjectMode,
)


def _save(crew: Crew, person: UUID, project: str, *, seq: int, name: str, mode: str) -> None:
    """Save each setting as its own code does: one merge on the key its model names."""
    project_id, now = UUID(project), datetime.now(UTC)
    with crew.acts(person), write_transaction(db_uri=crew.cloud.db_uri) as session:
        session.merge(FactoryNotifierCursorRow(id=1, epoch=1, last_notified_seq=seq))
        session.merge(FactoryProjectClaudeTrust(
            project_id=project_id, target_kind="folder", target="/work", trusted=name == "ana", answered_at=now))
        session.merge(FactoryProjectExtraFolders(project_id=project_id, folders=[f"/{name}"], updated_at=now))
        session.merge(FactoryProjectMessageSessions(project_id=project_id, names=[name]))
        session.merge(FactoryProjectMode(project_id=project_id, mode=mode))


def _saved(crew: Crew, person: UUID) -> tuple:
    with crew.acts(person), read_transaction(db_uri=crew.cloud.db_uri) as session:
        cursor, trust, folders, names, mode = (session.exec(select(model)).one() for model in MODELS)
        return cursor.last_notified_seq, trust.trusted, folders.folders, names.names, mode.mode


def test_each_person_keeps_their_own(crew):
    assert {model.__tablename__ for model in MODELS} == PERSON_TABLES
    project = crew.project()
    _save(crew, ANA, project, seq=7, name="ana", mode="auto")
    _save(crew, BEN, project, seq=3, name="ben", mode="manual")

    assert _saved(crew, ANA) == (7, True, ["/ana"], ["ana"], "auto")
    assert _saved(crew, BEN) == (3, False, ["/ben"], ["ben"], "manual")
    _save(crew, BEN, project, seq=4, name="ben", mode="auto")
    assert (_saved(crew, ANA)[0], _saved(crew, BEN)[0]) == (7, 4)


def test_a_deleted_project_takes_everyones_with_it(crew):
    project = crew.project()
    for person in (ANA, BEN):
        _save(crew, person, project, seq=1, name="x", mode="auto")
    assert crew.cloud.ask("DELETE", f"/api/v1/projects/{project}", organization=ACME, person=CAM).status_code == 204

    # The cursor belongs to no project.
    assert crew.cloud.count(*PERSON_TABLES) == {
        table: 2 if table == "factory_notifier_cursor" else 0 for table in PERSON_TABLES}


def test_the_servers_own_task_reads_nobodys_and_saves_none(crew):
    project = crew.project()
    _save(crew, ANA, project, seq=1, name="ana", mode="auto")

    with working_as(TenantScope(org_mode=True, org_id=str(ACME))):
        with read_transaction(db_uri=crew.cloud.db_uri) as session:
            assert [session.exec(select(model)).all() for model in MODELS] == [[]] * len(MODELS)
        with pytest.raises(sa.exc.DBAPIError), write_transaction(db_uri=crew.cloud.db_uri) as session:
            session.add(FactoryProjectMode(project_id=UUID(project), mode="auto"))
