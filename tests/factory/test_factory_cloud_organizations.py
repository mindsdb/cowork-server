"""Two organizations in one Factory, over the hosted API on a real PostgreSQL.

Each test's database is what org mode's ``db-migrate`` step makes, and the server connects to it as a role that owns
the tables and is no superuser, as every hosted database's does. Both organizations are served, so only the
policies, the keys and the caller's scope keep one from the other. ``everything`` counts rows as a superuser, whom no
policy hides anything from.
"""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from uuid import UUID, uuid4

import httpx
import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from sqlmodel import Session

from cowork.coding.project_models import ProjectConnection
from cowork.common.settings.app_settings import get_app_settings
from cowork.common.settings.user_settings import use_settings_scope
from cowork.common.structured_logging import make_formatter
from cowork.db import session as db_session
from cowork.db.scoped import LOCAL_SCOPE, MissingTenantScopeError, ScopedSession, TenantScope
from cowork.factory import caller, cloud, todos, tray_turns, write_path
from cowork.factory.event_stream import read_stream_position
from cowork.factory.library import check_page_file
from cowork.factory.models import FactoryEventRow
from cowork.factory.write_path import delete_transaction, organization_of, read_transaction, write_transaction
from cowork.models.project import Project
from cowork.models.project_access import ProjectAccess
from cowork.models.project_repository import ProjectRepository
from cowork.server import create_app
from cowork.services import mindshub_teams, scratchpad_sessions
from cowork.services.mindshub_teams import MindsHubTeam, MindsHubTeamListing
from cowork.services.project_repositories import ProjectRepositoryService
from cowork.services.projects import LibraryFolderOwners
from cowork.streaming import recovery
from tests.factory import postgres_databases

pytestmark = pytest.mark.postgres_service

ACME, GLOBEX = UUID("0a000000-0000-4000-8000-00000000000a"), UUID("0b000000-0000-4000-8000-00000000000b")
ANA, BEN, CAM = (UUID(f"0c000000-0000-4000-8000-00000000000{number}") for number in (1, 2, 3))
TODOS, STATE = "/api/v1/factory/work-items/todos", "/api/v1/factory/state?include=repositories"


class Cloud:
    """The hosted server over one test's database."""

    def __init__(self, *, db_uri: str, admin_uri: str) -> None:
        self.db_uri, self.admin_uri = db_uri, admin_uri
        self.app = create_app()
        self.client = TestClient(self.app, raise_server_exceptions=False)

    def project(
        self, *, organization: UUID, owner: UUID, name: str, viewers: tuple[UUID, ...] = (), editors: tuple[UUID, ...] = (),
        team: str | None = None,
    ) -> str:
        """``owner``'s private project with one repository, shared with ``viewers``, ``editors`` or an editors' ``team``."""
        with Session(db_session.get_engine(self.db_uri)) as session:
            project = Project(name=name, path=f"/projects/{name}", org_id=str(organization), created_by=str(owner))
            session.add(project)
            session.flush()
            session.add(ProjectAccess(
                project_id=project.id, org_id=str(organization), owner_user_id=str(owner),
                allowed_user_ids=[str(person) for person in (*viewers, *editors)],
                user_roles={**dict.fromkeys(map(str, viewers), "viewer"), **dict.fromkeys(map(str, editors), "editor")},
                allowed_team_ids=[team] if team else [], team_roles={team: "editor"} if team else {},
            ))
            session.add(ProjectRepository(
                project_id=project.id, org_id=str(organization), created_by=str(owner), resource_id="r1",
                kind="repository", position=0, location_key=f"github.com/{name}/code",
                resource={"kind": "repository", "id": "r1", "name": f"{name}-code", "repository": f"{name}/code",
                          "source_url": f"https://github.com/{name}/code.git", "default_branch": "main"},
            ))
            session.commit()
            return str(project.id)

    def ask(
        self, method: str, path: str, *, organization: UUID, person: UUID, bearer: str = "", roles: str = "", **body,
    ) -> httpx.Response:
        headers = {"X-User-Id": str(person), "X-Organization-Id": str(organization), "X-User-Roles": roles}
        if bearer:
            headers["Authorization"] = f"Bearer {bearer}"
        return self.client.request(method, path, headers=headers, **({"json": body} if body else {}))

    def capture(self, *, organization: UUID, person: UUID, project: str, title: str = "Fix the login", **fields):
        return self.ask("POST", TODOS, organization=organization, person=person, title=title, project_id=project, **fields)

    def titles(self, *, organization: UUID, person: UUID, bearer: str = "") -> list[str]:
        state = self.ask("GET", STATE, organization=organization, person=person, bearer=bearer)
        assert state.status_code == 200, state.text
        return [item["title"] for item in state.json()["work_items"]]

    def everything(self, sql: str) -> list[tuple]:
        engine = sa.create_engine(self.admin_uri, poolclass=sa.pool.NullPool)
        try:
            with engine.begin() as connection:
                result = connection.exec_driver_sql(sql)
                return [tuple(row) for row in result] if result.returns_rows else []
        finally:
            engine.dispose()

    def count(self, *tables: str) -> dict[str, int]:
        return {table: self.everything(f"SELECT count(*) FROM {table}")[0][0] for table in tables}


@pytest.fixture
def factory_cloud(postgres_factory_template, monkeypatch, tmp_path):
    server_uri = postgres_databases.postgres_server_uri()
    db_uri = postgres_databases.create_database(server_uri=server_uri, template=postgres_factory_template)
    monkeypatch.setenv("DATABASE_URI", db_uri)
    monkeypatch.setattr(db_session.settings.database, "uri", db_uri)
    monkeypatch.setenv("COWORK_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    monkeypatch.setenv("COWORK_IDENTITY_ENFORCE", "enforce")
    monkeypatch.setenv("COWORK_FACTORY_CLOUD_ORG_IDS", f"{ACME},{GLOBEX}")
    get_app_settings.cache_clear()
    admin_uri = sa.engine.make_url(server_uri).set(database=sa.engine.make_url(db_uri).database)
    yield Cloud(db_uri=db_uri, admin_uri=admin_uri.render_as_string(hide_password=False))
    write_path.dispose_engines()
    engine = db_session._engines.pop(db_uri, None)
    if engine is not None:
        engine.dispose()
    get_app_settings.cache_clear()
    postgres_databases.drop_database(server_uri=server_uri, database_uri=db_uri)


def _scope(organization: UUID, person: UUID = ANA) -> TenantScope:
    return TenantScope(org_mode=True, org_id=str(organization), user_id=str(person))


@contextmanager
def _calling(organization: UUID) -> Iterator[None]:
    """Work for ``organization``'s Ana, as a request the gate let in does (``caller.bind_caller``)."""
    with use_settings_scope(_scope(organization)):
        token = caller._caller.set(_scope(organization))
        try:
            yield
        finally:
            caller._caller.reset(token)


def test_the_server_connects_as_a_role_the_policies_hold(factory_cloud):
    with db_session.get_engine(factory_cloud.db_uri).connect() as connection:
        role = connection.exec_driver_sql(
            "SELECT rolsuper, rolbypassrls, row_security_active('factory_events') FROM pg_roles WHERE rolname = current_user"
        ).one()

    assert tuple(role) == (False, False, True)
    assert cloud.unfenced_tables(db_uri=factory_cloud.db_uri) == []
    # A superuser skips every policy, so the same tables hold nothing for one.
    assert "asks" in cloud.unfenced_tables(db_uri=factory_cloud.admin_uri)
    db_session._engines.pop(factory_cloud.admin_uri).dispose()


def test_one_person_in_two_organizations_keeps_two_factories(factory_cloud):
    acme = factory_cloud.project(organization=ACME, owner=ANA, name="acme")
    globex = factory_cloud.project(organization=GLOBEX, owner=ANA, name="globex")

    # The same words in both: the note's text is stored under its hash, and each organization counts its events from 1.
    assert factory_cloud.capture(organization=ACME, person=ANA, project=acme).status_code == 201
    second = factory_cloud.capture(organization=GLOBEX, person=ANA, project=globex)
    assert (second.status_code, second.json()["repositories"][0]["repo"]) == (201, "globex/code")
    assert factory_cloud.capture(organization=ACME, person=ANA, project=acme, title="Only Acme").status_code == 201

    assert sorted(factory_cloud.titles(organization=ACME, person=ANA)) == ["Fix the login", "Only Acme"]
    assert factory_cloud.titles(organization=GLOBEX, person=ANA) == ["Fix the login"]
    assert factory_cloud.everything("SELECT org_id::text, last_seq FROM factory_stream ORDER BY 1") == [
        (str(ACME), 2), (str(GLOBEX), 1),
    ]


def test_one_organization_cannot_name_the_others_project_or_to_do(factory_cloud):
    acme = factory_cloud.project(organization=ACME, owner=ANA, name="acme")
    made = factory_cloud.capture(organization=ACME, person=ANA, project=acme).json()
    before = factory_cloud.count("factory_work_items", "library_pages", "factory_events", "factory_stream")

    # Ana belongs to both, so only the organization differs.
    refused = factory_cloud.capture(organization=GLOBEX, person=ANA, project=acme)
    gone = factory_cloud.ask("DELETE", f"/api/v1/factory/work-items/{made['id']}", organization=GLOBEX, person=ANA)

    assert (refused.status_code, refused.json()) == (404, {"detail": "project_not_found"})
    assert (gone.status_code, gone.json()) == (404, {"detail": "work_item_not_found"})
    assert factory_cloud.titles(organization=GLOBEX, person=ANA) == []
    assert factory_cloud.count(*before) == before


def test_a_project_admits_the_people_cowork_lets_run_tasks_in_it(factory_cloud):
    acme = factory_cloud.project(organization=ACME, owner=ANA, name="acme", viewers=(BEN,))
    shared = factory_cloud.project(organization=ACME, owner=ANA, name="shared", editors=(BEN,))

    assert factory_cloud.capture(organization=ACME, person=CAM, project=acme).status_code == 404
    viewer = factory_cloud.capture(organization=ACME, person=BEN, project=acme)
    assert (viewer.status_code, "only view" in viewer.text or "but not add work" in viewer.text) == (403, True)
    assert factory_cloud.count("factory_work_items") == {"factory_work_items": 0}

    editor = factory_cloud.capture(organization=ACME, person=BEN, project=shared, title="Ben's")
    assert editor.status_code == 201
    # A to-do is its maker's to change, whoever owns the project, and the owner's own list doesn't hold it.
    assert factory_cloud.titles(organization=ACME, person=ANA) == []
    path = f"/api/v1/factory/work-items/{editor.json()['id']}"
    refused = factory_cloud.ask("DELETE", path, organization=ACME, person=ANA)
    assert (refused.status_code, refused.json()) == (403, {"detail": "not_author"})
    assert factory_cloud.titles(organization=ACME, person=BEN) == ["Ben's"]


def test_a_to_do_is_made_listed_and_deleted_with_no_file_and_no_connector(factory_cloud, tmp_path, monkeypatch):
    def no_lookup(**_):
        raise AssertionError("org mode looked up a ticket")

    scopes: list[TenantScope] = []
    started = ScopedSession.__init__

    def record(self, session, scope):
        scopes.append(scope)
        started(self, session, scope)

    writes: list[str] = []

    def counted(*, db_uri: str):
        writes.append(db_uri)
        return write_transaction(db_uri=db_uri)

    monkeypatch.setattr(todos, "ticket_source", no_lookup)
    acme = factory_cloud.project(organization=ACME, owner=ANA, name="acme")
    monkeypatch.setattr(ScopedSession, "__init__", record)
    monkeypatch.setattr(todos, "write_transaction", counted)
    made = factory_cloud.capture(
        organization=ACME, person=ANA, project=acme, title="ENG-12 is slow", note="Look here.", ticket_refs=["ENG-12"],
    )
    assert (made.status_code, made.json()["sources"], made.json()["mode"]) == (201, [], "manual")
    assert factory_cloud.titles(organization=ACME, person=ANA) == ["ENG-12 is slow"]
    page_tables = ("library_pages", "page_versions", "page_blobs", "factory_work_items", "factory_work_item_repositories")
    assert set(factory_cloud.count(*page_tables).values()) == {1}
    # No publish follows, so the note doesn't wait for one, and a check of its file reads no disk.
    assert factory_cloud.everything("SELECT head_version, pending_version FROM library_pages") == [(1, None)]
    with _calling(ACME):
        assert check_page_file(db_uri=factory_cloud.db_uri, page_id=made.json()["notes_page_id"]) == "unchanged"
        assert check_page_file(db_uri=factory_cloud.db_uri, page_id="pg_none") == "missing"

    path = f"/api/v1/factory/work-items/{made.json()['id']}"
    assert factory_cloud.ask("DELETE", path, organization=ACME, person=ANA).status_code == 204
    assert factory_cloud.titles(organization=ACME, person=ANA) == []
    assert set(factory_cloud.count(*page_tables).values()) == {0}
    # One write for the capture and one for the delete, which has no file's move to record.
    assert len(writes) == 2
    # Every read of cowork's own tables named the caller, and nothing reached the server's disk.
    assert scopes and set(scopes) == {_scope(ACME)}
    assert [found for found in (tmp_path / "home").rglob("*") if "library" in str(found).lower()] == []


def test_a_repository_a_work_item_cannot_take_is_left_off_a_to_do(factory_cloud):
    """Only the project's owner or an admin can give it a branch, and Ben is neither."""
    acme = factory_cloud.project(organization=ACME, owner=ANA, name="acme", editors=(BEN,))
    with Session(db_session.get_engine(factory_cloud.db_uri)) as session:
        session.add(ProjectRepository(
            project_id=UUID(acme), org_id=str(ACME), created_by=str(ANA), resource_id="r2", kind="repository", position=1,
            location_key="github.com/acme/new",
            resource={"kind": "repository", "id": "r2", "name": "new", "repository": "acme/new",
                      "source_url": "https://github.com/acme/new.git"},
        ))
        session.commit()

    made = factory_cloud.capture(organization=ACME, person=BEN, project=acme)

    assert (made.status_code, [repository["repo"] for repository in made.json()["repositories"]]) == (201, ["acme/code"])


class Teams:
    """MindsHub's answer about the caller's teams, and what the database held while it was asked."""

    def __init__(self, *, cloud_: Cloud) -> None:
        self.cloud, self.listing, self.held = cloud_, MindsHubTeamListing(), []

    async def fetch(self, *, bearer_token: str, org_id: str, user_id: str) -> MindsHubTeamListing:
        self.held.append(self.cloud.everything(
            "SELECT state FROM pg_stat_activity WHERE datname = current_database() AND state LIKE 'idle in transaction%%'"
            " UNION ALL SELECT locktype FROM pg_locks WHERE locktype = 'advisory'"
            " AND database = (SELECT oid FROM pg_database WHERE datname = current_database())"
        ))
        return self.listing


@pytest.fixture
def teams(factory_cloud, monkeypatch) -> Teams:
    answers = Teams(cloud_=factory_cloud)
    monkeypatch.setattr(mindshub_teams, "fetch_mindshub_teams", answers.fetch)
    return answers


def test_a_team_admits_its_people_and_mindshub_is_asked_before_any_transaction(factory_cloud, teams):
    team = str(uuid4())
    shared = factory_cloud.project(organization=ACME, owner=ANA, name="shared", team=team)
    teams.listing = MindsHubTeamListing(teams=[MindsHubTeam(id=team)], reachable=True)

    made = factory_cloud.capture(organization=ACME, person=BEN, project=shared, bearer="b")
    assert made.status_code == 201, made.text
    assert factory_cloud.titles(organization=ACME, person=BEN, bearer="b") == ["Fix the login"]
    # Once for each request, with no transaction open and the store's write lock free.
    assert teams.held == [[], []]

    teams.listing = MindsHubTeamListing(reachable=True)
    assert factory_cloud.capture(organization=ACME, person=BEN, project=shared, bearer="b").status_code == 404


def test_while_mindshub_cannot_name_the_teams_a_capture_is_asked_again_later(factory_cloud, teams):
    shared = factory_cloud.project(organization=ACME, owner=ANA, name="shared", team=str(uuid4()))
    own = factory_cloud.project(organization=ACME, owner=BEN, name="own")

    # The same answer for a project that isn't there, so it tells nobody that one is.
    for project in (shared, str(uuid4())):
        refused = factory_cloud.capture(organization=ACME, person=BEN, project=project, bearer="b")
        assert (refused.status_code, refused.json()["detail"]["code"]) == (503, "mindshub_unreachable")
        assert int(refused.headers["retry-after"]) > 0
        # A caller with no credential to ask with gains nothing from a retry.
        assert factory_cloud.capture(organization=ACME, person=BEN, project=project).status_code == 404
    assert factory_cloud.capture(organization=ACME, person=BEN, project=own, bearer="b").status_code == 201
    assert factory_cloud.capture(organization=ACME, person=BEN, project="no-id", bearer="b").status_code == 404


@pytest.mark.parametrize(("team_role", "status"), [(None, 403), ("viewer", 403), ("editor", 503)])
def test_a_viewer_waits_for_mindshub_only_when_a_team_could_make_them_an_editor(factory_cloud, teams, team_role, status):
    shared = factory_cloud.project(organization=ACME, owner=ANA, name="shared", viewers=(BEN,))
    if team_role:
        team = uuid4()
        factory_cloud.everything(
            f"UPDATE project_access SET allowed_team_ids = '[\"{team}\"]', team_roles = '{{\"{team}\": \"{team_role}\"}}'")

    assert factory_cloud.capture(organization=ACME, person=BEN, project=shared, bearer="b").status_code == status


def test_an_editor_made_a_viewer_while_the_capture_waits_makes_nothing(factory_cloud, monkeypatch):
    shared = factory_cloud.project(organization=ACME, owner=ANA, name="shared", editors=(BEN,))
    origin_link = todos._origin_link

    def then_share_again(**asked):
        factory_cloud.everything(f"UPDATE project_access SET user_roles = '{{\"{BEN}\": \"viewer\"}}'")
        return origin_link(**asked)

    # The capture reads the origin after it checked the role, and before it takes the write lock.
    monkeypatch.setattr(todos, "_origin_link", then_share_again)

    assert factory_cloud.capture(organization=ACME, person=BEN, project=shared).status_code == 403
    assert factory_cloud.count("factory_work_items", "library_pages") == {"factory_work_items": 0, "library_pages": 0}


def test_a_query_outside_the_helpers_reads_nothing_and_writes_nothing(factory_cloud):
    acme = factory_cloud.project(organization=ACME, owner=ANA, name="acme")
    assert factory_cloud.capture(organization=ACME, person=ANA, project=acme).status_code == 201
    engine = sa.create_engine(factory_cloud.db_uri, pool_size=1, max_overflow=0)
    count = sa.text("SELECT count(*) FROM factory_work_items")
    columns = "factory_stream (id, last_seq, epoch, epoch_set_at"
    try:
        with engine.begin() as connection:
            assert connection.execute(count).scalar_one() == 0
        with engine.begin() as connection:
            postgres_databases.set_organization(connection=connection, organization=str(ACME))
            assert connection.execute(count).scalar_one() == 1
        # The same connection, used: its setting is now an empty string and not unset.
        with engine.begin() as connection:
            assert connection.exec_driver_sql("SELECT current_setting('cowork.org_id', true)").scalar_one() == ""
            assert connection.execute(count).scalar_one() == 0
            assert connection.exec_driver_sql("DELETE FROM factory_work_items").rowcount == 0
        with engine.connect() as connection, pytest.raises(sa.exc.ProgrammingError, match="row-level security"):
            connection.exec_driver_sql(f"INSERT INTO {columns}) VALUES (9, 0, 0, now())")
        # Naming another organization's rows from inside one is refused too.
        with engine.connect() as connection, pytest.raises(sa.exc.ProgrammingError, match="row-level security"):
            postgres_databases.set_organization(connection=connection, organization=str(GLOBEX))
            connection.exec_driver_sql(f"INSERT INTO {columns}, org_id) VALUES (9, 0, 0, now(), '{ACME}')")
    finally:
        engine.dispose()
    assert factory_cloud.count("factory_work_items") == {"factory_work_items": 1}


@pytest.mark.parametrize("transaction", [read_transaction, write_transaction, delete_transaction])
def test_a_helper_with_no_organization_raises_and_logs_before_it_waits(factory_cloud, transaction, caplog):
    release, held = threading.Event(), threading.Event()

    def hold() -> None:
        with write_path.writer_lock(db_uri=factory_cloud.db_uri):
            held.set()
            release.wait(30)

    holder = threading.Thread(target=hold)
    holder.start()
    try:
        assert held.wait(10)
        # A chat's turn has a scope with an organization, and it isn't the gate's caller.
        for scope in (None, LOCAL_SCOPE, _scope(ACME)):
            caplog.clear()
            with use_settings_scope(scope), pytest.raises(MissingTenantScopeError):
                with transaction(db_uri=factory_cloud.db_uri):
                    pytest.fail("the transaction opened")
            assert "factory_organization_missing" in [getattr(record, "event", None) for record in caplog.records]
    finally:
        release.set()
        holder.join()


def test_a_session_of_coworks_with_no_organization_cannot_reach_the_factorys_rows(factory_cloud):
    """The policies would hide every row, so a delete would leave them behind and report success."""
    with Session(db_session.get_engine(factory_cloud.db_uri)) as session, pytest.raises(MissingTenantScopeError):
        ScopedSession(session, LOCAL_SCOPE).reach_factory_rows()


def test_a_foreign_key_and_a_cascade_stay_in_one_organization(factory_cloud):
    acme = factory_cloud.project(organization=ACME, owner=ANA, name="acme")
    made = factory_cloud.capture(organization=ACME, person=ANA, project=acme).json()

    with pytest.raises(sa.exc.IntegrityError, match="foreign key"):
        with _calling(GLOBEX), write_transaction(db_uri=factory_cloud.db_uri) as session:
            session.connection().execute(sa.text(
                "INSERT INTO factory_work_item_repositories (work_item_id, position, resource_id, repo, base_branch)"
                " VALUES (:item, 5, 'r9', 'globex/code', 'main')"
            ), {"item": made["id"]})


def test_deleting_a_project_clears_its_factory_settings_and_no_other_organizations(factory_cloud):
    projects = {
        ACME: factory_cloud.project(organization=ACME, owner=ANA, name="acme"),
        GLOBEX: factory_cloud.project(organization=GLOBEX, owner=ANA, name="globex"),
    }
    # One table project_id has a foreign key in, and three the delete clears by hand.
    for organization, project in projects.items():
        factory_cloud.everything(f"""
            INSERT INTO factory_project_modes (org_id, person_id, project_id, mode) VALUES ('{organization}', '{ANA}', '{project}', 'auto');
            INSERT INTO factory_memory_folders (org_id, owner_user_id, project_key, path)
                VALUES ('{organization}', '{ANA}', '{project}', 'm');
            INSERT INTO library_unlisted_files (org_id, project_id, path_key, path, unlisted_at)
                VALUES ('{organization}', '{project}', 'a.md', 'a.md', now());
            INSERT INTO factory_kind_of_work_picks (org_id, id, owner_user_id, project_id, work_kind, harness, mode, ultracode)
                VALUES ('{organization}', 'pick', '{ANA}', '{project}', 'build', 'claude', 'auto', false)""")

    answer = factory_cloud.ask("DELETE", f"/api/v1/projects/{projects[ACME]}", organization=ACME, person=ANA)

    assert answer.status_code == 204, answer.text
    for table in ("factory_project_modes", "factory_memory_folders", "library_unlisted_files", "factory_kind_of_work_picks"):
        assert factory_cloud.everything(f"SELECT org_id::text FROM {table}") == [(str(GLOBEX),)], table


def test_a_to_do_outlives_the_shared_project_it_was_made_in(factory_cloud):
    shared = factory_cloud.project(organization=ACME, owner=ANA, name="shared", editors=(BEN,))
    made = factory_cloud.capture(organization=ACME, person=BEN, project=shared, title="Ben's").json()

    assert factory_cloud.ask("DELETE", f"/api/v1/projects/{shared}", organization=ACME, person=ANA).status_code == 204

    assert factory_cloud.titles(organization=ACME, person=BEN) == ["Ben's"]
    path = f"/api/v1/factory/work-items/{made['id']}"
    assert factory_cloud.ask("DELETE", path, organization=ACME, person=BEN).status_code == 204
    assert factory_cloud.count("factory_work_items", "library_pages") == {"factory_work_items": 0, "library_pages": 0}


def test_changing_a_projects_linear_account_clears_its_own_team_and_no_other(factory_cloud):
    projects = {
        ACME: factory_cloud.project(organization=ACME, owner=ANA, name="acme"),
        GLOBEX: factory_cloud.project(organization=GLOBEX, owner=ANA, name="globex"),
    }
    for organization, project in projects.items():
        factory_cloud.everything(f"""
            INSERT INTO factory_project_linear_teams (org_id, project_id, connection_name, team_key)
                VALUES ('{organization}', '{project}', 'linear', 'ENG')""")

    with Session(db_session.get_engine(factory_cloud.db_uri)) as session:
        ProjectRepositoryService(ScopedSession(session, _scope(ACME))).discard_changed_linear_team(
            session.get(Project, UUID(projects[ACME])), [ProjectConnection(provider="linear", name="another")],
        )
        session.commit()

    assert factory_cloud.everything("SELECT org_id::text FROM factory_project_linear_teams") == [(str(GLOBEX),)]


def test_a_chosen_folder_is_checked_against_its_own_organizations_library_folders(factory_cloud, tmp_path):
    folders = {ACME: tmp_path / "acme-notes", GLOBEX: tmp_path / "globex-notes"}
    for organization, name in ((ACME, "acme"), (GLOBEX, "globex")):
        project = factory_cloud.project(organization=organization, owner=ANA, name=name)
        factory_cloud.everything(f"""
            INSERT INTO factory_project_library_folders
                (org_id, project_id, owner_user_id, folder, saved_at, folds_case, folds_normalization)
                VALUES ('{organization}', '{project}', '{ANA}', '{folders[organization]}', now(), true, true)""")

    with Session(db_session.get_engine(factory_cloud.db_uri)) as session:
        owners = LibraryFolderOwners(ScopedSession(session, _scope(ACME)))
        found = {organization: owners.owner(path=folder / "inside") for organization, folder in folders.items()}

    assert found == {ACME: "acme", GLOBEX: None}


def test_each_organization_counts_its_own_events(factory_cloud):
    """So a process-wide map keyed by a ``seq`` holds the organization too, as the kept replay of a launch does."""
    seqs = {}
    for organization, name in ((ACME, "acme"), (GLOBEX, "globex")):
        with _calling(organization), read_transaction(db_uri=factory_cloud.db_uri) as session:
            # Before its first write an organization has no stream, and no stream's epoch is 0.
            assert read_stream_position(session=session) == (0, 0)
        project = factory_cloud.project(organization=organization, owner=ANA, name=name)
        assert factory_cloud.capture(organization=organization, person=ANA, project=project).status_code == 201
        with _calling(organization), read_transaction(db_uri=factory_cloud.db_uri) as session:
            assert organization_of(session=session) == str(organization)
            position = read_stream_position(session=session)
            assert position.epoch > 0
            seqs[organization] = position.last_seq
            launch = session.execute(sa.select(FactoryEventRow).order_by(FactoryEventRow.seq)).scalars().first()
            tray_turns.LaunchTurns(session=session, launch=launch)

    assert seqs[ACME] == seqs[GLOBEX] > 0
    kept = {key.organization: key.seq for key in tray_turns._REPLAYS if key.db_uri == factory_cloud.db_uri}
    assert kept == {str(ACME): 1, str(GLOBEX): 1}


def test_the_factorys_connections_keep_the_operators_limits(factory_cloud, monkeypatch):
    monkeypatch.setattr(get_app_settings().database, "statement_timeout_ms", 4321)

    for transaction in (read_transaction, write_transaction):
        with _calling(ACME), transaction(db_uri=factory_cloud.db_uri) as session:
            assert session.connection().exec_driver_sql("SHOW statement_timeout").scalar_one() == "4321ms"


def test_the_server_starts_and_stops_with_no_factory_work_that_names_no_organization(factory_cloud, monkeypatch, caplog):
    """What the desktop does for its Factory at the start, such as its price refresh, has no caller here."""
    # The start's sweeps of turn buffers and scratchpads read the file store and no Factory table.
    for sweep in ("seal_orphan_turns_in_history", "seal_orphan_buffers", "gc_old_buffers"):
        monkeypatch.setattr(recovery, sweep, lambda *_, **__: None)
    monkeypatch.setattr(scratchpad_sessions, "sweep_orphan_sessions", lambda *_: 0)
    acme = factory_cloud.project(organization=ACME, owner=ANA, name="acme")
    with caplog.at_level(logging.ERROR), factory_cloud.client:
        assert factory_cloud.capture(organization=ACME, person=ANA, project=acme).status_code == 201
        assert factory_cloud.titles(organization=ACME, person=ANA) == ["Fix the login"]

    assert [record.getMessage() for record in caplog.records if "actory" in record.getMessage()] == []


def test_a_held_write_lock_stops_neither_a_read_nor_the_rest_of_cowork_nor_the_server(factory_cloud, monkeypatch, caplog):
    """Creates wait for the store's one write lock. They wait on the Factory's few threads for writes, not on the ones
    its reads and every other route use, and give up with the 503 a busy database answers."""
    acme = factory_cloud.project(organization=ACME, owner=ANA, name="acme")
    assert factory_cloud.capture(organization=ACME, person=ANA, project=acme).status_code == 201
    monkeypatch.setattr(get_app_settings().database, "pool_timeout", 2)
    release, held = threading.Event(), threading.Event()

    def hold() -> None:
        engine = sa.create_engine(factory_cloud.admin_uri, poolclass=sa.pool.NullPool)
        with engine.begin() as connection:
            connection.exec_driver_sql(f"SELECT pg_advisory_xact_lock({write_path.FACTORY_WRITE_LOCK_KEY})")
            held.set()
            release.wait(60)
        engine.dispose()

    async def storm() -> tuple[list[httpx.Response], dict[str, float]]:
        transport = httpx.ASGITransport(app=factory_cloud.app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://cloud") as client:
            def ask(method: str, path: str, organization: UUID, **options):
                headers = {"X-User-Id": str(ANA), "X-Organization-Id": str(organization)}
                return client.request(method, path, headers=headers, timeout=60, **options)

            creates = [asyncio.create_task(ask("POST", TODOS, ACME, json={"title": f"t{n}", "project_id": acme}))
                       for n in range(45)]
            await asyncio.sleep(0.5)
            took = {}
            for path in ("/api/v1/settings/", STATE):
                began = time.monotonic()
                other = await ask("GET", path, GLOBEX)
                took[path] = time.monotonic() - began
                assert other.status_code == 200, other.text
            return await asyncio.gather(*creates), took

    holder = threading.Thread(target=hold)
    # With the whole suite loaded, a full garbage collection can stop this process for seconds. That is no create's wait.
    gc.collect()
    gc.disable()
    holder.start()
    try:
        assert held.wait(10)
        began = time.monotonic()
        creates, took = asyncio.run(storm())
        gave_up = time.monotonic() - began
    finally:
        gc.enable()
        release.set()
        holder.join()

    assert {response.status_code for response in creates} == {503}
    assert all(int(response.headers["retry-after"]) > 0 for response in creates)
    assert max(took.values()) < 1.5, took
    # No create waits behind another one's wait: each has its place, then the lock, for a bounded time.
    assert gave_up < 2 + 2 * write_path.BUSY_TIMEOUT_MS / 1000
    # The hosted log keeps a record's fields and drops its message's arguments.
    refusals = [json.loads(make_formatter().format(record)) for record in caplog.records
                if getattr(record, "event", None) == "database_busy"]
    assert {(line["route"], line["reason"]) for line in refusals} == {
        (TODOS, "no place freed on factory_writes within POOL_TIMEOUT"),
        (TODOS, "PostgreSQL ended a Factory statement that waited or ran too long, sqlstate=55P03"),
        (TODOS, "a Factory write waited too long for this server's other Factory writes"),
    }
    # Nothing a refused create started was kept, and the Factory answers again.
    assert factory_cloud.titles(organization=ACME, person=ANA) == ["Fix the login"]
