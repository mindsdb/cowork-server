"""Fixtures for the factory's storage tests.

Every test here runs with the factory's connection rules on, for the
engines it creates, although the suite's pytest plugin
(tests/factory_connection_rules_off.py) turns them off for the tests outside
tests/factory/. Each test gets its own database file and its own
COWORK_HOME, never the suite's shared database. That file starts as a copy
of one the factory lineage has already run on, made once per test process,
so ``run_factory_migrations`` finds nothing pending. A test of the
migrations themselves, or of a start that runs the app's chain, asks for
``empty_factory_database`` and starts from a file no migration has touched.
"""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import json
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

import pytest
import uvicorn
from alembic.script import ScriptDirectory
from sqlmodel import Session, SQLModel

from cowork.common.settings.app_settings import get_app_settings
from cowork.db import session as db_session
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.factory import caller, connection_rules, launches, lineage, relaunch, write_path
from cowork.factory.library_contracts import NameFolding
from cowork.factory.models import FactoryWorkItemRow
from cowork.factory.shared_context import SharedContextWrite, save_shared_context
from cowork.models.project import Project
from cowork.models.project_repository import ProjectRepository
from cowork.models.setting import Setting
from cowork.services.project_repositories import ProjectRepositoryService
from cowork.services.projects import ProjectService
from tests.factory import postgres_databases


@pytest.fixture
def loopback_server():
    """Serve the supplied API on a real loopback port with test-owned startup."""
    @asynccontextmanager
    async def serve(app):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            server = uvicorn.Server(uvicorn.Config(
                app, host="127.0.0.1", port=port, lifespan="off", log_config=None,
                access_log=False, timeout_graceful_shutdown=1,
            ))
            task = asyncio.create_task(server.serve(sockets=[sock]))
            try:
                async with asyncio.timeout(5):
                    while not server.started:
                        if task.done():
                            await task
                            raise RuntimeError("test HTTP server stopped during startup")
                        await asyncio.sleep(0.005)
                yield f"http://127.0.0.1:{port}"
            finally:
                server.should_exit = True
                await asyncio.wait_for(task, timeout=5)

    return serve


@pytest.fixture(autouse=True)
def rules_on(monkeypatch):
    monkeypatch.setattr(connection_rules, "rules_enabled", True)


_organization_id = caller.organization_id
_person_id = caller.person_id
_work_for_organization = write_path.work_for_organization


@pytest.fixture(autouse=True)
def test_organization(monkeypatch):
    """Outside org mode, give the Factory's transactions on PostgreSQL ``TEST_ORGANIZATION`` and ``TEST_PERSON``, in
    the test's own threads too, and give the first to a session of cowork's own that reaches the Factory's rows. In org mode a test gets
    no default, as the server doesn't, since one would hide product code that lost its caller."""
    def organization_or_default() -> str:
        return _organization_id() if caller.in_org_mode() else postgres_databases.TEST_ORGANIZATION

    def person_or_default() -> str | None:
        return _person_id() if caller.in_org_mode() else postgres_databases.TEST_PERSON

    def work_for_organization_or_default(*, session: Session, org_id: str | None) -> None:
        default = None if caller.in_org_mode() else postgres_databases.TEST_ORGANIZATION
        _work_for_organization(session=session, org_id=org_id or default)

    monkeypatch.setattr(caller, "organization_id", organization_or_default)
    monkeypatch.setattr(caller, "person_id", person_or_default)
    monkeypatch.setattr(write_path, "work_for_organization", work_for_organization_or_default)


#: The go check's budget in these tests, in seconds, for a go (``launches.use_go``) and a relaunch
#: (``relaunch.relaunch``). Each times its reads, the writer lock's wait and its write against the wall clock, and a
#: CI runner with four workers and coverage on can stall one past the contract's 10 seconds. The budget stays under
#: pytest's 180-second timeout. A test of the late answer sets its own budget below zero. An Anton or engine go
#: through ``launch_routes`` keeps the contract's deadline.
GO_CHECK_TEST_BUDGET_SECONDS = 120.0


@pytest.fixture(autouse=True)
def roomy_go_check_budget(monkeypatch):
    monkeypatch.setattr(launches, "GO_CHECK_BUDGET_SECONDS", GO_CHECK_TEST_BUDGET_SECONDS)
    monkeypatch.setattr(relaunch, "GO_CHECK_BUDGET_SECONDS", GO_CHECK_TEST_BUDGET_SECONDS)


@dataclass(frozen=True)
class FactoryHome:
    """One test's database, its URI, and its COWORK_HOME. ``database`` is the
    SQLite file, and None when the run gives the test a PostgreSQL database
    (tests/factory/postgres_databases.py)."""

    home: Path
    database: Path | None
    db_uri: str

    def _database_file(self) -> Path:
        if self.database is None:
            raise RuntimeError("this test reads the SQLite file, and its database is PostgreSQL")
        return self.database

    def connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._database_file())

    def sha256(self) -> str:
        return hashlib.sha256(self._database_file().read_bytes()).hexdigest()

    def rows(self, *, sql: str, parameters: tuple = ()) -> list[tuple]:
        if self.database is None:
            return postgres_databases.rows(db_uri=self.db_uri, sql=sql, parameters=parameters)
        connection = self.connect()
        try:
            return connection.execute(sql, parameters).fetchall()
        finally:
            connection.close()

    def execute(self, *, sql: str, parameters: tuple = ()) -> None:
        """Run and commit one statement, written with ``?`` placeholders, on either database."""
        if self.database is None:
            postgres_databases.execute(db_uri=self.db_uri, sql=sql, parameters=parameters)
            return
        connection = self.connect()
        try:
            with connection:
                connection.execute(sql, parameters)
        finally:
            connection.close()

    def stored_json(self, value: str | None) -> object:
        """A JSON column's value, as ``rows`` returns it, as Python: SQLite
        returns the JSON text, and PostgreSQL's JSONB arrives decoded."""
        if self.database is None or value is None:
            return value
        return json.loads(value)


@pytest.fixture(scope="session")
def migrated_factory_database(tmp_path_factory) -> Path:
    """A database file the factory lineage ran on, once per test process.

    It is built as a test's own ``run_factory_migrations`` call would build it
    on an empty file, with the factory's connection rules on, and every
    connection is closed, so the file alone holds the whole database.
    """
    database = tmp_path_factory.mktemp("factory-template") / "cowork.db"
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(connection_rules, "rules_enabled", True)
        lineage.run_factory_migrations(db_uri=f"sqlite:///{database}")
    leftovers = [path.name for path in database.parent.iterdir() if path != database]
    assert not leftovers, f"the template database left {leftovers} beside it"
    return database


@pytest.fixture
def empty_factory_database() -> None:
    """Ask for this to start ``factory_home``'s database empty, as a first start finds it."""


@pytest.fixture
def factory_database_template(request, migrated_factory_database) -> Path | None:
    """The file each test's database starts as; None, for a test that asked
    for ``empty_factory_database``, starts it empty."""
    if "empty_factory_database" in request.fixturenames:
        return None
    return migrated_factory_database


def _sqlite_only(item: pytest.Item) -> bool:
    """Whether ``item`` runs only on SQLite: it is marked ``sqlite_only``, or it
    starts from an empty SQLite file (``empty_factory_database``)."""
    return item.get_closest_marker("sqlite_only") is not None or "empty_factory_database" in getattr(
        item, "fixturenames", (),
    )


def pytest_collection_modifyitems(config, items):
    """On a PostgreSQL run, leave out each test that runs only on SQLite, as
    ``-m "not sqlite_only"`` would, so a run that requires its services
    (tests/skip_guard.py) counts no skip for it."""
    if not postgres_databases.factory_tests_on_postgresql():
        return
    left_out = [item for item in items if _sqlite_only(item)]
    if left_out:
        config.hook.pytest_deselected(items=left_out)
        items[:] = [item for item in items if not _sqlite_only(item)]


@pytest.fixture(scope="session")
def postgres_factory_template() -> str:
    """A PostgreSQL database org mode's ``db-migrate`` ran on, once per test process."""
    server_uri = postgres_databases.postgres_server_uri()
    with postgres_databases.migrated_template(server_uri=server_uri) as template:
        yield template


@pytest.fixture
def factory_db_uri(request, tmp_path) -> str:
    """The database this test's ``factory_home`` uses: a SQLite file under
    ``tmp_path``, or, with ``COWORK_FACTORY_TEST_DATABASE=postgres``, a copy of
    the migrated PostgreSQL template."""
    if not postgres_databases.factory_tests_on_postgresql():
        yield f"sqlite:///{tmp_path / 'home' / 'cowork.db'}"
        return
    server_uri = postgres_databases.postgres_server_uri()
    template = request.getfixturevalue("postgres_factory_template")
    database_uri = postgres_databases.create_database(server_uri=server_uri, template=template)
    yield database_uri
    write_path.dispose_engines()
    app_engine = db_session._engines.pop(database_uri, None)
    if app_engine is not None:
        app_engine.dispose()
    postgres_databases.drop_database(server_uri=server_uri, database_uri=database_uri)


@pytest.fixture
def factory_home(tmp_path, monkeypatch, factory_db_uri, request) -> FactoryHome:
    """Point the app's settings at a database under ``tmp_path`` that starts as
    a copy of ``factory_database_template``, or empty when that is None. With
    ``COWORK_FACTORY_TEST_DATABASE=postgres``, the database is a fresh copy of
    the migrated PostgreSQL template instead (``factory_db_uri``).

    The app engine and the factory engines made for it are closed afterwards,
    and the engine cache is put back as it was.
    """
    home = tmp_path / "home"
    home.mkdir()
    db_uri = factory_db_uri
    database: Path | None = None
    if postgres_databases.factory_tests_on_postgresql():
        # The Library's folder sits beside the SQLite file; a PostgreSQL store names it.
        monkeypatch.setenv("COWORK_LIBRARY_DIR", str(home / "library"))
    else:
        database = home / "cowork.db"
        factory_database_template = request.getfixturevalue("factory_database_template")
        if factory_database_template is not None:
            shutil.copyfile(factory_database_template, database)
    monkeypatch.setenv("COWORK_HOME", str(home))
    monkeypatch.setenv("DATABASE_URI", db_uri)
    get_app_settings.cache_clear()
    cached = set(db_session._engines)
    yield FactoryHome(home=home, database=database, db_uri=db_uri)
    write_path.dispose_engines()
    for uri in set(db_session._engines) - cached:
        db_session._engines.pop(uri).dispose()
    get_app_settings.cache_clear()


@pytest.fixture
async def native_windows_factory_listener(factory_home):
    if sys.platform != "win32":
        yield
        return
    from cowork.factory.hooks import create_hook_app
    from cowork.factory.windows_mcp import WindowsMcpListener

    listener = WindowsMcpListener(create_hook_app(db_uri=factory_home.db_uri))
    try:
        yield
    finally:
        await listener.stop()


@pytest.fixture
def factory_work_item_project(factory_home) -> str:
    engine = db_session.get_engine(factory_home.db_uri)
    SQLModel.metadata.create_all(engine, tables=[Project.__table__, ProjectRepository.__table__, Setting.__table__])
    with Session(engine) as session:
        project = Project(name="alpha", path=str(factory_home.home / "projects" / "alpha"))
        session.add(project)
        session.commit()
        return str(project.id)


@pytest.fixture
def shared_context_off(store) -> None:
    """Save the store's project with Shared context off, for a test that pins a launch text without the
    shared-context line. A project that never saved the setting reads as on."""
    save_shared_context(db_uri=store.db_uri, project_id=UUID(store.project_id), write=SharedContextWrite(enabled=False))


@pytest.fixture
def add_factory_project(factory_home, factory_work_item_project):
    """Add another Project beside the work-item project, and answer its ID."""
    def add(*, name: str, display_name: str | None = None) -> str:
        with Session(db_session.get_engine(factory_home.db_uri)) as session:
            project = Project(name=name, display_name=display_name, path=str(factory_home.home / "projects" / name))
            session.add(project)
            session.commit()
            return str(project.id)

    return add


@pytest.fixture
def add_work_item_project_resources(factory_home, factory_work_item_project):
    def add(*resources):
        with Session(db_session.get_engine(factory_home.db_uri)) as session:
            scoped = ScopedSession(session, LOCAL_SCOPE)
            project = ProjectService(scoped).get_project(UUID(factory_work_item_project))
            service = ProjectRepositoryService(scoped)
            for resource in resources:
                service.add_resource(project, resource)

    return add


@pytest.fixture
def drop_work_item_project_resources(factory_home, factory_work_item_project):
    def drop(*resource_ids: str) -> None:
        with Session(db_session.get_engine(factory_home.db_uri)) as session:
            scoped = ScopedSession(session, LOCAL_SCOPE)
            project = ProjectService(scoped).get_project(UUID(factory_work_item_project))
            for resource_id in resource_ids:
                ProjectRepositoryService(scoped).remove_resource(project, resource_id=resource_id)

    return drop


@pytest.fixture
def work_item_ids_against_creation_order(monkeypatch) -> None:
    """Give each work item the test creates an ID that sorts before the IDs of the items made before it, where
    creation draws a random one. A read that orders by ID alone then reads the items in the opposite order to a read
    by creation time, so a test of that order fails on every run, not by chance, when the read loses ``created_at``."""
    ids = (f"{number:08x}-0000-4000-8000-000000000000" for number in itertools.count(0xFFFFFFFF, -1))
    monkeypatch.setattr(FactoryWorkItemRow.model_fields["id"], "default_factory", lambda: next(ids))


class LineageCopy:
    """A copy of the factory lineage's script folder that tests add
    revisions to; the factory steps read this copy while the fixture lasts."""

    def __init__(self, *, folder: Path) -> None:
        self.folder = folder
        #: The heads the build ships, sorted. The lineage can hold sibling
        #: revisions, so there can be more than one.
        self.shipped_heads: tuple[str, ...] = tuple(sorted(ScriptDirectory(str(folder)).get_heads()))
        #: The parent a test's own revision names: the one shipped head, or a
        #: tuple of them, which joins them as a new factory revision does.
        self.shipped_head: str | tuple[str, ...] = (
            self.shipped_heads[0] if len(self.shipped_heads) == 1 else self.shipped_heads
        )

    def add_revision(self, *, revision: str, down_revision: str | tuple[str, ...], upgrade: str) -> None:
        """Write a revision file whose ``upgrade()`` body is ``upgrade``."""
        body = "\n".join(f"    {line}" for line in upgrade.strip().splitlines())
        (self.folder / "versions" / f"{revision}_test.py").write_text(
            f'"""test revision {revision}"""\n'
            "from alembic import op\n"
            "import sqlalchemy as sa\n\n"
            f"revision = {revision!r}\n"
            f"down_revision = {down_revision!r}\n"
            "branch_labels = None\n"
            "depends_on = None\n\n\n"
            "def upgrade() -> None:\n"
            f"{body}\n\n\n"
            "def downgrade() -> None:\n"
            "    pass\n"
        )

    def remove_revision(self, *, revision: str) -> None:
        (self.folder / "versions" / f"{revision}_test.py").unlink()


@pytest.fixture
def lineage_copy(tmp_path, monkeypatch) -> LineageCopy:
    folder = tmp_path / "factory_alembic"
    shutil.copytree(lineage.FACTORY_SCRIPT_LOCATION, folder, ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.setattr(lineage, "FACTORY_SCRIPT_LOCATION", folder)
    return LineageCopy(folder=folder)


@pytest.fixture
def measurement_store(factory_home, factory_work_item_project) -> FactoryHome:
    """A migrated store with one launched Claude Code session."""
    from tests.factory.test_measurement_timing import START
    from tests.factory.test_session_records import _launch

    lineage.run_factory_migrations(db_uri=factory_home.db_uri)
    _launch(store=factory_home, project=factory_work_item_project, session_id="tab", work_item_id=None, at=START)
    return factory_home


@pytest.fixture
def pr_work(factory_home, factory_work_item_project, add_work_item_project_resources, monkeypatch):
    from cowork.coding.project_models import RepositoryResource
    from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
    from cowork.factory import pr_worker
    from cowork.factory.work_item_contracts import RepositorySelection, WorkItemCreate
    from cowork.factory.work_items import create_work_item
    from tests.factory.recorded_pr_work import RecordedWork

    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "owner")
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    get_app_settings.cache_clear()
    lineage.run_factory_migrations(db_uri=factory_home.db_uri)
    for name, account in RecordedWork.accounts.items():
        add_work_item_project_resources(RepositoryResource(
            id=name, name=name, source_url=f"https://github.com/acme/{name}.git",
            default_branch="main", connector_name=account,
        ))
    with Session(db_session.get_engine(factory_home.db_uri)) as session:
        project = session.get(Project, UUID(factory_work_item_project))
        project.code_connections = [{"provider": "github", "name": name} for name in ("work", "personal")]
        session.commit()
    item = create_work_item(
        db_uri=factory_home.db_uri, owner_user_id="owner", project_id=factory_work_item_project,
        item=WorkItemCreate(title="Across two repositories", repositories=[
            RepositorySelection(resource_id=name) for name in ("alpha", "beta")
        ]),
    )
    work = RecordedWork(db_uri=factory_home.db_uri, project=factory_work_item_project, item_id=item.id)
    work.start_build()
    monkeypatch.setattr(pr_worker, "DeveloperIntegrationService", work.integrations)
    return work


@pytest.fixture
def watched_home(factory_home, monkeypatch):
    """A store whose Library watcher can run: its own memory folder and a signed-in owner, ``owner``."""
    memory = factory_home.home / "memory"
    memory.mkdir()
    monkeypatch.setenv("COWORK_MEMORY_DIR", str(memory))
    monkeypatch.setenv("COWORK_FACTORY_OWNER_USER_ID", "owner")
    get_app_settings.cache_clear()
    lineage.run_factory_migrations(db_uri=factory_home.db_uri)
    return factory_home


@pytest.fixture
def write_report(factory_home):
    """Save a Library report as the agent ``start-12`` through ``write_page``."""
    from cowork.factory import library

    lineage.run_factory_migrations(db_uri=factory_home.db_uri)

    def write(title="Clock test", markdown="First version", *, owner="owner", project="alpha",
              work_item_id="wi_12", kind="findings", **version):
        return library.write_page(
            db_uri=factory_home.db_uri, owner_user_id=owner, project_id=project, session_id="start-12",
            flow_agent="start_work", harness="claude_code", work_item_id=work_item_id, kind=kind,
            title=title, markdown=markdown, **version,
        )

    return write


@pytest.fixture
def page_of_kind(factory_home):
    """Store a page of any kind with the user's version 1 and its file, as the
    sidecar writes the kinds no agent may. The test runs the factory
    migrations first, through ``write_report`` or its own fixture."""
    from datetime import UTC, datetime

    from cowork.factory import library
    from cowork.factory.library_contracts import PageActor
    from cowork.factory.write_path import write_transaction

    def store(*, kind: str, owner: str = "owner", project_id: str = "alpha", work_item_id: str | None = "wi_12") -> str:
        at = datetime.now(UTC)
        with write_transaction(db_uri=factory_home.db_uri) as session:
            page = library._new_page(
                owner_user_id=owner, project_id=project_id, work_item_id=work_item_id, title=f"A {kind} page",
                kind=kind, at=at,
            )
            library._save_version(
                session=session, page=page, body=f"# {kind}\n".encode(), actor=PageActor(kind="user", id=owner),
                base_version=None, at=at,
            )
            page_id = page.page_id
        library.publish_pending_page(db_uri=factory_home.db_uri, page_id=page_id)
        return page_id

    return store


@pytest.fixture
def library_api(factory_home, monkeypatch):
    """A client of the Library page routes as the window of the store's owner."""
    from fastapi.testclient import TestClient

    from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
    from cowork.server import create_app
    from tests._launch_handoff import TOKEN

    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "owner")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setenv("COWORK_AUTH_TOKEN", TOKEN)
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    get_app_settings.cache_clear()
    client = TestClient(create_app(), base_url="http://127.0.0.1", client=("127.0.0.1", 12345))
    client.headers["Authorization"] = f"Bearer {TOKEN}"
    try:
        yield client
    finally:
        client.close()


def _git(repository: Path, *args: str) -> str:
    """Run git in ``repository`` with no global or system config. Drop inherited Git variables so a hook
    can't direct the fixture's writes to the developer's repository or index. Turn off automatic
    maintenance: after a commit, git can start it in the background, and its ``objects/maintenance.lock``
    then shows up in a test's later read of the ``.git`` folder."""
    environment = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}
    return subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.test", "-c", "commit.gpgsign=false",
         "-c", "maintenance.auto=false", "-c", "gc.auto=0", *args],
        cwd=repository, check=True, capture_output=True, text=True,
        env={**environment, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"},
    ).stdout


def _set_folder(
    *, db_uri: str, project_id: str, folder: Path, owner: str = "owner", names: NameFolding = NameFolding(),
) -> None:
    """Save ``folder`` as the project's own Library folder row, as the Save's write does, with no copy and no
    listing. ``names`` is the rule the Save would learn from the folder's volume, APFS's by default."""
    from datetime import UTC, datetime

    from cowork.factory.models import FactoryProjectLibraryFolder

    with write_path.write_transaction(db_uri=db_uri) as session:
        session.add(FactoryProjectLibraryFolder(
            project_id=UUID(project_id), owner_user_id=owner, folder=str(folder), saved_at=datetime.now(UTC),
            folds_case=names.case, folds_normalization=names.normalization,
        ))


def _tree(*, folder: Path) -> dict[str, bytes | None]:
    """Every entry below ``folder``, following no link, with each regular
    file's bytes and None for a folder or a link. The database's own files
    change on every write, so they are left out."""
    tree: dict[str, bytes | None] = {}
    for parent, folders, files in os.walk(folder):
        for name in (*folders, *files):
            path = Path(parent) / name
            if not name.startswith("cowork.db"):
                regular = path.is_file() and not path.is_symlink()
                tree[str(path.relative_to(folder))] = path.read_bytes() if regular else None
    return tree
