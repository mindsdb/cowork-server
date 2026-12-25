"""The Start box's kept Mode picks, one row per Project in ``factory_project_modes`` (``cowork.factory.project_modes``),
go with their Project."""

from uuid import UUID

from sqlmodel import Session, SQLModel

from cowork.db import session as db_session
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.factory.project_modes import remember_mode, remembered_mode
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.services.projects import ProjectService


def _remembered(home, project_id: str) -> str | None:
    with read_transaction(db_uri=home.db_uri) as db:
        return remembered_mode(session=db, project_id=UUID(project_id))


def test_a_delete_of_the_project_deletes_its_kept_mode(factory_home, factory_work_item_project, add_factory_project):
    """The row's key names the Project's row with ``ON DELETE CASCADE``, so the window's delete of a Project takes
    its kept pick, and another Project's pick stays. SQLite runs the cascade only on a connection with foreign keys
    on, which the app's engine turns on for every connection (``cowork.db.connection_rules.APP_RULES``)."""
    project, other = factory_work_item_project, add_factory_project(name="beta")
    with write_transaction(db_uri=factory_home.db_uri) as session:
        remember_mode(session=session, project_id=UUID(project), mode="auto")
        remember_mode(session=session, project_id=UUID(other), mode="manual")
    assert [(table, on_delete) for _, _, table, _, _, _, on_delete, _ in factory_home.rows(
        sql="PRAGMA foreign_key_list(factory_project_modes)",
    )] == [("projects", "CASCADE")]

    engine = db_session.get_engine(factory_home.db_uri)
    # The tables of the app's rows a delete of a project reads, such as its conversations.
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        assert session.connection().exec_driver_sql("PRAGMA foreign_keys").scalar() == 1
        assert ProjectService(ScopedSession(session, LOCAL_SCOPE)).delete_project(UUID(project))

    assert (_remembered(factory_home, project), _remembered(factory_home, other)) == (None, "manual")
