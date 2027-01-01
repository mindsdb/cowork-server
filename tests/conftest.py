"""Test bootstrap for the channel tests.

Isolates the app onto a throwaway SQLite DB + master key BEFORE any cowork
module is imported (settings/engine are read at import time), then builds the
schema directly and seeds the ``general`` project the runtime depends on.
"""
import copy
import gc
import importlib
import io
import logging
import os
import pkgutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Literal
from unittest.mock import AsyncMock

# Before the environment below is set: a cowork module that already read the
# settings keeps the database this process started with
# (tests/_isolation_guard.py).
import _isolation_guard

_isolation_guard.refuse_settings_loaded_before_isolation()

# Resolved: macOS links /var to /private/var, and a COWORK_HOME under that
# link takes branches a Linux run doesn't, so the blocking guard
# (tests/_blocking_guard.py) would find different sites on each.
TMP = Path(tempfile.mkdtemp(prefix="cowork-chan-test-")).resolve()
# Force isolation (assignment, not setdefault, never touch a real DB).
os.environ["DATABASE_URI"] = f"sqlite:///{TMP / 'test.db'}"
# Outside COWORK_HOME: the blocking guard (tests/_blocking_guard.py) counts
# file work under COWORK_HOME, and the key's first read would be blamed on
# whichever test decrypts first after get_fernet's cache clears. Hosted pods
# take the key from COWORK_MASTER_KEY and read no file.
os.environ["MASTER_KEY_PATH"] = str(Path(tempfile.mkdtemp(prefix="cowork-test-key-")) / "master.key")
# The key exists before any test, as on a deployment that has encrypted
# before. Making it on first use checks the database and the vaults for sealed
# data (cowork.services.sealing.refuse_sealed_state_without_key_file), which an
# async route would then run on the event loop. The tests that make one point
# MASTER_KEY_PATH at a path of their own (the legacy_key fixture in
# tests/test_sealing_start.py).
if not Path(os.environ["MASTER_KEY_PATH"]).exists():
    from cryptography.fernet import Fernet

    Path(os.environ["MASTER_KEY_PATH"]).write_bytes(Fernet.generate_key())
# Org mode's pod-local stores (publish state.json, probe env files, the
# harness's temporary vault) default to <system temp>/cowork, which every test
# process shares; per process, and outside COWORK_HOME for the same reason as the key.
os.environ["COWORK_POD_SCRATCH_DIR"] = str(Path(tempfile.mkdtemp(prefix="cowork-test-pod-scratch-")).resolve())
os.environ["COWORK_PUBLIC_BASE_URL"] = "https://hooks.example.com"
# Org mode roots every filesystem store at cowork_home() (see
# scoped_storage_root), not just at the per-store COWORK_*_DIR override below,
# so this has to be set too, or any test that runs in org mode writes into
# the developer's real ~/.cowork/<org_id>/ and orphans dirs there.
os.environ["COWORK_HOME"] = str(TMP)
os.environ["COWORK_PROJECTS_DIR"] = str(TMP / "projects")
# File bytes too - without this, any test using FileService writes into the
# developer's real ~/.cowork/files/ and orphans dirs there.
os.environ["COWORK_FILES_DIR"] = str(TMP / "files")
# Without this, org-scoped tests write into the developer's real ~/.cowork/.
os.environ["COWORK_SHARED_DIR"] = str(TMP / "shared")
os.environ["ENV"] = "test"
# require_auth now defaults on in local mode. Every test in this suite drives
# create_app() through TestClient/ASGITransport with no bearer token, so
# leaving the default on would 401 nearly everything. A test that means to
# exercise the auth-on behavior sets this back explicitly.
os.environ["COWORK_REQUIRE_AUTH"] = "false"

import pytest
from sqlmodel import Session, SQLModel

# Lists every skipped test in CI and fails a run that requires every
# prerequisite when one is left out without a reason (tests/skip_guard.py).
from tests.skip_guard import pytest_addoption, pytest_configure  # noqa: E402,F401

# The blocking guard (tests/_blocking_guard.py) wraps its calls before
# collection imports the test modules and the rest of cowork, so a module
# loaded after this that binds one by name, as ``from asyncio import
# to_thread`` or ``from os import scandir`` does, holds the wrapper. The
# modules the guard imports itself load before it wraps anything:
# cowork.common.paths, cowork.db.units, the settings and their imports. Those
# must call os, io and asyncio by attribute, or they keep the real function.
# The wrappers pass straight through while no watch is open.
import _blocking_guard  # noqa: E402

_blocking_guard.install()


@pytest.fixture(scope="session", autouse=True)
def db_schema():
    # Import every model module so the mapper + metadata are complete.
    import cowork.models as models_pkg
    for _, name, _ in pkgutil.iter_modules(models_pkg.__path__):
        importlib.import_module(f"cowork.models.{name}")

    from cowork.common.settings.app_settings import get_app_settings
    from cowork.db.session import get_engine
    from cowork.models.project import Project
    from cowork.services.projects import GENERAL_PROJECT, GENERAL_PROJECT_ID

    # No table is created in a database outside this run's temp folder.
    _isolation_guard.refuse_a_database_outside(test_folder=TMP)
    engine = get_engine(get_app_settings().database.uri)
    SQLModel.metadata.create_all(engine)

    # Under the projects root so the artifacts scanner treats it as registered.
    general_dir = TMP / "projects" / "general"
    general_dir.mkdir(parents=True, exist_ok=True)
    with Session(engine) as session:
        if session.get(Project, GENERAL_PROJECT_ID) is None:
            session.add(Project(id=GENERAL_PROJECT_ID, name=GENERAL_PROJECT, path=str(general_dir)))
            session.commit()
    yield


@pytest.fixture
def desktop_project_catalogue(tmp_path, monkeypatch):
    """A fresh desktop for tests that previously owned only a JSON store."""
    from cowork.common.settings.app_settings import get_app_settings
    from cowork.db import session as db_session
    from cowork.models.project import Project
    from cowork.services.projects import GENERAL_PROJECT, GENERAL_PROJECT_ID

    settings = get_app_settings()
    uri = f"sqlite:///{tmp_path / 'cowork.db'}"
    monkeypatch.setenv("DATABASE_URI", uri)
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "managed-projects"))
    monkeypatch.setenv("COWORK_CODING_DIR", str(tmp_path / "coding"))
    monkeypatch.setattr(settings.database, "uri", uri)
    monkeypatch.setattr(db_session.settings.database, "uri", uri)
    monkeypatch.setattr(settings.coding, "root_dir", str(tmp_path / "coding"))
    projects = tmp_path / "managed-projects"
    monkeypatch.setattr(settings.project, "root_dir", str(projects))
    general = projects / GENERAL_PROJECT
    general.mkdir(parents=True)
    engine = db_session.get_engine(uri)
    from cowork.factory.models import FACTORY_METADATA

    SQLModel.metadata.create_all(engine)
    FACTORY_METADATA.create_all(engine)
    with Session(engine) as session:
        session.add(Project(id=GENERAL_PROJECT_ID, name=GENERAL_PROJECT, path=str(general)))
        session.commit()
    yield settings
    engine.dispose()


@pytest.fixture(autouse=True)
def keep_seeded_general_path():
    """Put the seeded ``general`` row's path back after each test.

    The default-project resolver writes on a read path: it re-points this row
    onto whatever ``COWORK_PROJECTS_DIR`` currently names, so a test that moves
    the root and then reaches a route leaves the row inside its own
    ``tmp_path``, which pytest deletes. Later tests that resolve ``general``
    from settings rather than from the row then disagree with it.

    This repairs leakage only, at teardown. The write itself is asserted in
    tests/test_general_project_root_change.py, so hiding it here costs no
    coverage.
    """
    from cowork.common.settings.app_settings import get_app_settings
    from cowork.db.session import get_engine
    from cowork.models.project import Project
    from cowork.services.projects import GENERAL_PROJECT_ID

    engine = get_engine(get_app_settings().database.uri)
    with Session(engine) as read:
        seeded = read.get(Project, GENERAL_PROJECT_ID)
        original = seeded.path if seeded is not None else None
    yield
    if original is None:
        return
    with Session(engine) as write:
        row = write.get(Project, GENERAL_PROJECT_ID)
        if row is not None and row.path != original:
            row.path = original
            write.add(row)
            write.commit()


@pytest.fixture(autouse=True)
def app_settings_rebuilt_after_a_test_replaced_them():
    """Clear the cached app settings when a test left a different object there.

    A fixture that sets an env var and clears ``get_app_settings`` leaves the
    env to monkeypatch, which restores it last; a teardown in between that
    reads settings caches the test's env for the next test. Autouse fixtures
    set up before ``monkeypatch``, so this tears down after it, and the next
    read uses the restored env. A test that never replaced the cached object
    costs no rebuild.
    """
    from cowork.common.settings.app_settings import get_app_settings

    before = get_app_settings()
    yield
    if get_app_settings.cache_info().currsize and get_app_settings() is not before:
        get_app_settings.cache_clear()


@pytest.fixture(autouse=True)
def anton_env_files_put_back():
    """Put anton's ``.env`` chain back after each test, and the files the server reads checked for it.

    A desktop create_app edits the chain in place and moves its files
    outside the working folder to a source that reads them checked
    (keep_anton_settings_to_the_users_files), and a test that makes a file
    report another owner would otherwise leave it out for every later test.
    """
    from anton.config.settings import AntonSettings

    from cowork.harnesses.anton_harness import settings

    files = AntonSettings.model_config["env_file"]
    before = list(files) if isinstance(files, list) else None
    checked_before = list(settings._ANTON_FILES_READ_CHECKED)
    yield
    if before is not None:
        files[:] = before
    settings._ANTON_FILES_READ_CHECKED[:] = checked_before


@pytest.fixture(autouse=True)
def account_directory_unknown():
    """Give every test an account directory that can't be read, so the host's own groups decide nothing.

    Only uid 0 then counts as an administrator, and every group-writable
    entry counts as exposed (cowork.common.account_directory). A test of the
    rule sets the directory it needs, and tests/test_account_directory.py
    reads this host's own. It patches by hand, not with ``monkeypatch``, for
    the reason pinned_responses_released gives.
    """
    from cowork.common import account_directory

    real = account_directory.process_account_directory
    account_directory.process_account_directory = lambda: None
    try:
        yield
    finally:
        account_directory.process_account_directory = real


@pytest.fixture(autouse=True)
def owner_probe_answers_forgotten():
    """Forget the folders an owner probe found to record owners, before and after each test.

    private_project keeps them for the whole process
    (_FOLDERS_THAT_RECORD_OWNERS), and a later test's folder may get the
    device and number of one a test before it removed.
    """
    from cowork.common import private_project

    private_project._FOLDERS_THAT_RECORD_OWNERS.clear()
    yield
    private_project._FOLDERS_THAT_RECORD_OWNERS.clear()


@pytest.fixture(autouse=True)
def anton_private_home_put_back():
    """Put anton's private-home state back after each test.

    A desktop create_app asks anton for a private ~/.anton
    (make_anton_home_private), which anton records for the whole process, as
    it records a ~/.anton it refused. Left set, every later test's anton
    writer would check ~/.anton as the desktop does. The anton uv.lock pins
    has neither yet, so this does nothing there.
    """
    try:
        from anton.utils import private_dir
    except ImportError:
        yield
        return
    if not hasattr(private_dir, "set_private_home"):
        yield
        return
    requested = private_dir._private_home_requested
    refused = set(private_dir._REFUSED_ANTON_DIRS)
    yield
    private_dir.set_private_home(enabled=requested)
    private_dir._REFUSED_ANTON_DIRS.clear()
    private_dir._REFUSED_ANTON_DIRS.update(refused)


@pytest.fixture(autouse=True)
def anton_datasources_file_put_back():
    """Put back where anton's registry reads the user's engines after each test, and the reasons named for that file.

    A desktop create_app points DatasourceRegistry._USER_PATH at a checked
    read of that test's ``~/.anton/datasources.md``, or at os.devnull, for
    the whole process (keep_anton_datasources_to_the_users_file), and names
    a file it leaves out once per process. Left set, a later test on the
    same worker would read the earlier test's home, or miss a warning.
    """
    from anton.core.datasources.datasource_registry import DatasourceRegistry

    from cowork.harnesses.anton_harness import settings

    path = DatasourceRegistry._USER_PATH
    warned = set(settings._DATASOURCES_FILE_WARNED)
    yield
    DatasourceRegistry._USER_PATH = path
    settings._DATASOURCES_FILE_WARNED.clear()
    settings._DATASOURCES_FILE_WARNED.update(warned)


@pytest.fixture(autouse=True)
def fresh_env_line_record():
    """Each test starts with no recorded .env lines: the settings filter
    records each auth-base line it drops for the rest of the process
    (cowork.common.env_lines).

    Not through monkeypatch: an autouse fixture here that takes it sets
    monkeypatch up before a test module's own autouse fixtures, so its undo
    would run after their teardown, while a test's patches still stand
    (tests/test_build_info.py clears caches on functions a test replaces)."""
    from cowork.common import env_lines

    env_lines._record = env_lines._Record()


@pytest.fixture(autouse=True)
def forget_org_zdr_answers():
    """Read ZDR answers stand in for failed reads, so one test's answer must not reach the next."""
    from cowork.services.mindshub_teams import _org_zdr_seen

    _org_zdr_seen.clear()
    yield
    _org_zdr_seen.clear()


@pytest.fixture(autouse=True)
def forget_push_tasks():
    """A push a test spawned is a task on that test's event loop. Left pending when the loop closes, it stays in the
    dispatch set, and the next lifespan's shutdown drain would gather it on another loop and fail."""
    from cowork.services.push import dispatch

    dispatch._background_tasks.clear()
    yield
    dispatch._background_tasks.clear()


@pytest.fixture(autouse=True)
def close_coding_services():
    yield
    from tests.support.coding.service_fakes import close_services

    close_services()


@pytest.fixture(scope="session", autouse=True)
def trust_test_client_host():
    """Starlette's TestClient sends ``Host: testserver``; only tests trust it.

    ``guards.require_local`` and ``host_middleware.RebindingHostMiddleware``
    both read this one set (cowork.common.trusted_hosts), so patching it here
    covers both.
    """
    from cowork.common import trusted_hosts

    production = trusted_hosts.TRUSTED_HOSTS
    trusted_hosts.TRUSTED_HOSTS = production | {"testserver"}
    yield
    trusted_hosts.TRUSTED_HOSTS = production


@pytest.fixture(scope="session", autouse=True)
def shared_root_resolved_at_startup():
    """The lifespan's step before the port binds (cowork.server.lifespan),
    which tests that drive the app without it skip: resolve the shared root,
    so a database unit's partition check reads that answer and makes no file
    store call (cowork.services.projects.resolved_shared_root). A test that
    points COWORK_SHARED_DIR under COWORK_HOME elsewhere resolves it again."""
    from cowork.services.projects import resolve_shared_root

    resolve_shared_root()


@pytest.fixture(scope="session")
def child_runs_this_checkout():
    """Fail at once when a conversion process would import another checkout's cowork.

    The process starts with ``-I``, which drops ``PYTHONPATH`` and the current
    folder, so it imports cowork from the interpreter's own site-packages. A
    venv whose editable install points at another checkout would test that
    checkout's conversion.
    """
    import subprocess

    import cowork
    from cowork.schemas.export_child import ChildLimits
    from cowork.services import export_runner

    command = export_runner.child_command(limits=ChildLimits(wall_seconds=30.0, memory_bytes=1))
    interpreter = command.argv[: command.argv.index("-m")]
    finished = subprocess.run(
        [*interpreter, "-c", "import cowork; print(cowork.__file__)"],
        env=command.environment, capture_output=True, text=True, timeout=60,
    )
    found = finished.stdout.strip()
    if finished.returncode != 0 or Path(found).resolve() != Path(cowork.__file__).resolve():
        pytest.fail(
            f"a conversion process imports cowork from {found or finished.stderr!r}, "
            f"not {cowork.__file__}: reinstall this checkout into the venv (uv sync)"
        )


@pytest.fixture
def cleanup_tmp_projects(tmp_path):
    """Delete Project rows created under this test's `tmp_path`, plus their
    dependent rows: their conversations with everything that points at one,
    their task objects, and their SharedResourceAttribution rows. The rows
    whose key cascades follow the project (tests/support/db_rows.py).

    Several artifact-ownership test modules create real Project rows against
    the session-scoped test DB; a leaked row (especially one with a real
    `.anton/artifacts` dir) pollutes other modules that scan or query all
    projects. Not autouse: opt in per module with
    `pytestmark = pytest.mark.usefixtures("cleanup_tmp_projects")`.
    """
    from sqlalchemy import delete, or_
    from sqlmodel import select

    from cowork.common.settings.app_settings import get_app_settings
    from cowork.db.session import get_engine
    from cowork.models.project import Project
    from cowork.models.shared_resource import SharedResourceAttribution
    from cowork.services.projects import GENERAL_PROJECT_ID
    from tests.support.db_rows import delete_projects

    yield

    engine = get_engine(get_app_settings().database.uri)
    with Session(engine) as session:
        # Never the seeded general row. A project listing re-points it under
        # this test's root (keep_seeded_general_path puts it back after), and
        # deleting it would leave every later test in the worker with no
        # default project.
        leaked_ids = list(
            session.exec(
                select(Project.id).where(
                    Project.path.startswith(tmp_path.as_posix()),
                    Project.id != GENERAL_PROJECT_ID,
                )
            ).all()
        )
        if not leaked_ids:
            return
        # `artifact_resource_key` always starts with "<project_id>/".
        session.exec(
            delete(SharedResourceAttribution).where(
                or_(
                    *(
                        SharedResourceAttribution.resource_key.startswith(f"{pid}/")
                        for pid in leaked_ids
                    )
                )
            )
        )
        delete_projects(session, project_ids=leaked_ids)
        session.commit()


@pytest.fixture
def org_deployment(monkeypatch):
    """Hosted org tenancy for one test, through the real AppSettings."""
    from cowork.common.settings.app_settings import get_app_settings

    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    get_app_settings.cache_clear()
    yield
    get_app_settings.cache_clear()


def _empty_public_schema(uri: str) -> None:
    """Drop everything the migrations built. A downgrade to base leaves tables
    behind on PostgreSQL (see test_skill_access_backfill_postgres.py); the lock
    timeout turns a session left open into an error, not a hung teardown."""
    from sqlalchemy import text
    from sqlalchemy.pool import NullPool
    from sqlmodel import create_engine

    engine = create_engine(uri, poolclass=NullPool)
    try:
        with engine.begin() as connection:
            connection.execute(text("SET LOCAL lock_timeout = '15s'"))
            connection.execute(text("DROP SCHEMA public CASCADE"))
            connection.execute(text("CREATE SCHEMA public"))
    finally:
        engine.dispose()


@pytest.fixture()
def postgres_engine(monkeypatch: pytest.MonkeyPatch):
    """A disposable PostgreSQL migrated to head from an empty schema, emptied again after."""
    from alembic import command
    from alembic.config import Config
    from sqlmodel import create_engine

    from cowork.common.settings.app_settings import get_app_settings
    from tests.integration.prereq import missing_prerequisite

    uri = os.environ.get("COWORK_TEST_POSTGRES_URI")
    if not uri:
        missing_prerequisite(
            "set COWORK_TEST_POSTGRES_URI to a disposable database", required_by="COWORK_REQUIRE_SERVICES",
        )
    monkeypatch.setenv("DATABASE_URI", uri)
    get_app_settings.cache_clear()
    _empty_public_schema(uri)
    command.upgrade(Config("alembic.ini"), "head")
    engine = create_engine(uri)
    try:
        yield engine
    finally:
        engine.dispose()
        _empty_public_schema(uri)
        get_app_settings.cache_clear()


def stub_landlock_kernel(monkeypatch, *, abi: int = 6) -> None:
    """Answer the code sandbox's kernel checks without a kernel: the ABI probe
    reports ``abi`` and the launcher's self-test passes. The one seam
    cowork.code_sandbox leaves for tests, since neither macOS nor every CI
    kernel has Landlock."""
    from cowork import code_sandbox

    monkeypatch.setattr(code_sandbox, "_probe_abi", lambda: abi)
    monkeypatch.setattr(code_sandbox, "_run_self_test", lambda: None)


@pytest.fixture
def launch_environment_restored(monkeypatch):
    """For a test that runs cowork.cli.main in this process. The launch moves
    every COWORK_* and MINDSHUB_* variable out of os.environ into
    cowork.common.launch_environment; afterwards this puts the variables and
    the captured values back, so later tests in this worker see the
    environment conftest built. Restore the worker's uv and Python environment,
    ignored lines and dropped names, and the TLS contexts used before launch.
    Run the CLI with the same bare argv as the desktop instead of pytest's
    arguments."""
    import ssl

    from cowork import launch_switches
    from cowork.common import launch_environment

    monkeypatch.setattr(sys, "argv", ["cowork-server"])
    monkeypatch.setattr(ssl, "SSLContext", ssl.SSLContext)
    for module_name, attribute in (
        ("urllib3.util.ssl_", "SSLContext"),
        ("requests.adapters", "_preloaded_ssl_context"),
    ):
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        if hasattr(module, attribute):
            monkeypatch.setattr(module, attribute, getattr(module, attribute))
    monkeypatch.setattr(launch_environment, "_captured", launch_environment._captured)
    monkeypatch.setattr(launch_switches, "_ignored", launch_switches._ignored)
    monkeypatch.setattr(launch_switches, "_launch_only", launch_switches._launch_only)
    monkeypatch.setattr(launch_switches, "_dropped", launch_switches._dropped)
    python_launch_names = ("PATH", "VIRTUAL_ENV", "UV_NO_SYNC", "UV_RUN_RECURSION_DEPTH")
    saved = {
        name: value
        for name, value in os.environ.items()
        if name in python_launch_names or name.startswith(launch_environment.SCRUBBED_PREFIXES)
    }
    yield
    for name in tuple(os.environ):
        if name in python_launch_names or name.startswith(launch_environment.SCRUBBED_PREFIXES):
            del os.environ[name]
    os.environ.update(saved)


@pytest.fixture
def uvicorn_stubbed(monkeypatch):
    """For a test that runs cowork.cli.main in this process: the uvicorn
    Config it builds leaves this process's logging alone, and Server.run
    serves nothing and reports the server started. Returns each Config
    cli.main built, in order."""
    import uvicorn

    configs: list[uvicorn.Config] = []
    real_config = uvicorn.Config

    def build(app, **kwargs):
        config = real_config(app, **{**kwargs, "log_config": None})
        configs.append(config)
        return config

    def run(self, sockets=None):
        self.started = True

    monkeypatch.setattr(uvicorn, "Config", build)
    monkeypatch.setattr(uvicorn.Server, "run", run)
    return configs


@pytest.fixture
def nothing_held(monkeypatch):
    """Neither a launch hand-off nor an app secret, as in a server started
    from a terminal. monkeypatch puts back what the worker held before."""
    from cowork import app_secret

    monkeypatch.setattr(app_secret, "_secret", None)
    monkeypatch.setattr(app_secret, "_handoff", None)


@pytest.fixture
def handoff_held(monkeypatch):
    """The launch hand-off of a server the desktop app started with
    COWORK_APP_SECRET_STDIN=2, holding tests/_launch_handoff.py's values.
    monkeypatch puts back what the worker held before."""
    from cowork import app_secret
    from tests._launch_handoff import GOOD

    handoff = app_secret.LaunchHandoff.model_validate(GOOD)
    monkeypatch.setattr(app_secret, "_handoff", handoff)
    monkeypatch.setattr(app_secret, "_secret", handoff.app_secret)
    return handoff


@pytest.fixture
def offline_publisher_transport(monkeypatch):
    """Supply Anton's same-origin capability to tests that mock its network calls."""
    from anton import minds_client

    def unexpected_request(*args, **kwargs):
        pytest.fail("Mock the publisher request before it reaches the HTTP opener")

    monkeypatch.setattr(minds_client, "open_same_origin_request", unexpected_request, raising=False)


@pytest.fixture
def private_inference_launch(monkeypatch):
    """A desktop launch against a private MindsHub gateway on a non-default port."""
    from cowork import app_secret
    from tests._launch_handoff import GOOD

    origin = "https://inference.example.test:8443"
    handoff = app_secret.LaunchHandoff.model_validate({**GOOD, "minds_api_origin": origin})
    monkeypatch.setattr(app_secret, "_handoff", handoff)
    return origin


@pytest.fixture
def landlock_kernel(monkeypatch):
    """stub_landlock_kernel for one test: a kernel at Landlock ABI 6 whose
    self-test passes."""
    stub_landlock_kernel(monkeypatch)


@pytest.fixture
def personal_deployment(monkeypatch):
    """A local deployment that trusts identity headers, for one test.

    Local tenancy with COWORK_TRUST_IDENTITY_HEADERS and COWORK_REQUIRE_AUTH
    on, every resource personal (the setting's default), and
    COWORK_CODE_SANDBOX=landlock, which identity headers require, with its
    kernel checks stubbed (stub_landlock_kernel). COWORK_AUTH_TOKEN is set,
    since identity headers take the token from the environment alone. A test
    that leaves a resource shared sets COWORK_PERSONAL_RESOURCES and clears
    the settings cache itself.
    """
    from cowork.common.settings.app_settings import get_app_settings

    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.setenv("COWORK_TRUST_IDENTITY_HEADERS", "true")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setenv("COWORK_AUTH_TOKEN", "personal-deployment-test-token")
    monkeypatch.setenv("COWORK_CODE_SANDBOX", "landlock")
    monkeypatch.delenv("COWORK_PERSONAL_RESOURCES", raising=False)
    stub_landlock_kernel(monkeypatch)
    get_app_settings.cache_clear()
    yield
    get_app_settings.cache_clear()


@pytest.fixture
def self_hosted_minds_url(monkeypatch):
    """User settings whose minds_url is self-hosted's https://minds.invalid.

    The stack sets MINDS_URL to a host that never resolves while its model
    calls go to MindsHub. Returns the settings object, so a test can point
    minds_url elsewhere.
    """
    from types import SimpleNamespace

    from cowork.common.settings import user_settings

    settings = SimpleNamespace(minds_url="https://minds.invalid")
    monkeypatch.setattr(user_settings, "get_user_settings", lambda: settings)
    return settings


@pytest.fixture
def managed_dir(monkeypatch, tmp_path):
    """An operator's managed folder (COWORK_MANAGED_DIR) for one test.

    ``memory/`` holds one rule and one lesson and an empty profile, as the
    image bakes them; ``skills/`` and ``data-vault/`` start empty. Turns read
    it through the installed anton's Cortex and its read-only ``managed_hc``
    layer. Yields the cowork.managed.ManagedFolder.
    """
    from anton.core.memory.hippocampus import Hippocampus

    from cowork.common.settings.app_settings import get_app_settings
    from cowork.managed import ManagedFolder
    from tests._fakes import MANAGED_LESSON, MANAGED_RULE

    folder = ManagedFolder.at(tmp_path / "managed")
    for path in (folder.memory_dir, folder.skills_dir, folder.vault_dir):
        path.mkdir(parents=True)
    managed_hc = Hippocampus(folder.memory_dir)
    managed_hc.encode_rule(MANAGED_RULE, kind="always", confidence="high", source="user")
    managed_hc.encode_lesson(MANAGED_LESSON, topic="data", source="user")
    (folder.memory_dir / "profile.md").write_text("", encoding="utf-8")

    monkeypatch.setenv("COWORK_MANAGED_DIR", str(folder.root))
    get_app_settings.cache_clear()
    yield folder
    get_app_settings.cache_clear()


@pytest.fixture
def sharepoint_stores(monkeypatch, tmp_path):
    """Fresh home, shared, vault, skills and memory folders and an empty SharePoint token cache, for one test.

    Yields ``tmp_path``, the folders' root.
    """
    from cowork.common.settings.app_settings import get_app_settings
    from cowork.services.connectors import sharepoint as sharepoint_service

    monkeypatch.setenv("COWORK_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("COWORK_SHARED_DIR", str(tmp_path / "shared"))
    monkeypatch.setenv("COWORK_VAULT_DIR", str(tmp_path / "home" / "data-vault"))
    monkeypatch.setenv("COWORK_SKILLS_DIR", str(tmp_path / "home" / "skills"))
    monkeypatch.setenv("COWORK_MEMORY_DIR", str(tmp_path / "home" / "memory"))
    get_app_settings.cache_clear()
    sharepoint_service._TOKENS.clear()
    yield tmp_path
    sharepoint_service._TOKENS.clear()
    get_app_settings.cache_clear()


@pytest.fixture
def stored_memory_enabled():
    """Store ``memory_enabled`` for one test as the operator's Settings write
    does (SettingService), and remove the row afterwards.

    The key is operator-pinned, so the row is the deployment's global one,
    which every scope resolves ahead of MEMORY_ENABLED. Call the yielded
    function with ``"true"`` or ``"false"``.
    """
    from cowork.db.scoped import LOCAL_SCOPE
    from cowork.db.session import get_open_session
    from cowork.services.settings import SettingService

    def store(value: str) -> None:
        with get_open_session() as db:
            SettingService(db, LOCAL_SCOPE).upsert_setting("memory_enabled", value)

    yield store
    with get_open_session() as db:
        SettingService(db, LOCAL_SCOPE).delete_setting("memory_enabled")


@pytest.fixture
def granted_product_permissions(monkeypatch):
    """Model built-in Member grants only for suites testing resource ownership.

    Tests of live role decisions opt out and exercise the internal HTTP boundary.
    This fixture does not override artifact ownership or tenancy resolution.
    """
    from cowork.services import artifact_permissions, product_permissions
    from cowork.api.v1.endpoints import artifact_workspace

    async def allowed(scope, permission):
        assert permission in {"product.execute", "artifact.manage"}
        return True

    monkeypatch.setattr(product_permissions, "has_product_permission", allowed)
    monkeypatch.setattr(artifact_workspace, "has_product_permission", allowed)
    monkeypatch.setattr(artifact_permissions, "has_product_permission", allowed)


def _set_datasource_adapter_flag(available: bool):
    """Set `cloud.available` on the database and managed service specs, restoring it afterwards.

    Mutates the registry's cached spec data, because that is what a release
    flipping the flag looks like from the policy's side.
    """
    from cowork.services.connectors.specs._registry import registry

    raw = registry.get_connectors()
    restore: list[tuple[dict, bool]] = []
    for connector_id, spec in raw.items():
        for method in spec.get("form", {}).get("methods", []):
            cloud = method.get("cloud")
            if cloud is None:
                continue
            # The engines, and every managed service that runs as one of them.
            if connector_id in ("postgres", "mysql") or cloud.get("engine"):
                restore.append((cloud, cloud.get("available", False)))
                cloud["available"] = available
    yield
    for cloud, previous in restore:
        cloud["available"] = previous


@pytest.fixture
def adapter_verified_datasources():
    """The database methods report that the hosted path can execute them.

    The capability policy's first gate; a test about the deployment's own
    enable list has to lift it.
    """
    yield from _set_datasource_adapter_flag(True)


@pytest.fixture
def adapter_unverified_datasources():
    """The database methods report that the hosted path cannot execute them.

    Set rather than assumed, so a test of that gate keeps its meaning on a
    branch that ships the flag the other way round.
    """
    yield from _set_datasource_adapter_flag(False)


@pytest.fixture
def managed_postgres_service():
    """A managed service spec, ``managed_pg``, that runs as postgres:host-port.

    Its one cloud method copies postgres's cloud fields and is adapter-verified.
    Added to the registry's cached spec data and removed afterwards.
    """
    from cowork.services.connectors.specs._registry import registry

    raw = registry.get_connectors()
    postgres_cloud = next(
        m["cloud"] for m in raw["postgres"]["form"]["methods"] if m.get("cloud") is not None
    )
    raw["managed_pg"] = {
        "id": "managed_pg",
        "label": "Managed PostgreSQL",
        "category": "database",
        "form": {
            "form_id": "managed-pg-connector",
            "title": "Connect Managed PostgreSQL",
            "methods": [{
                "id": "direct",
                "label": "Direct",
                "fields": [{"name": "host", "label": "Host", "type": "text"}],
                "cloud": {
                    **copy.deepcopy(postgres_cloud),
                    "available": True,
                    "engine": "postgres:host-port",
                },
            }],
        },
    }
    yield "managed_pg", "direct"
    raw.pop("managed_pg", None)


@pytest.fixture
def empty_decisions_proxy_records(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Return an empty-record lookup and patch the Redis factory for one test."""
    # Application imports must follow bootstrap's blocking-guard installation.
    from cowork.turnqueue import redis_client

    client = SimpleNamespace(get=AsyncMock(return_value=None))
    monkeypatch.setattr(redis_client, "get_redis", lambda: client)
    return client


@pytest.fixture
def router_wire_budget(monkeypatch) -> None:
    """Give real SDK wire checks setup headroom; deadline tests override their own bounds."""
    monkeypatch.setattr("cowork.handlers.response_routing._GATE_FIRST_EVENT_SECONDS", 10.0)
    monkeypatch.setattr("cowork.handlers.response_routing._GATE_TOTAL_SECONDS", 15.0)


@pytest.fixture
def openai_compatible_api(monkeypatch):
    """Set COWORK_OPENAI_COMPATIBLE_API for one test, or unset it with None.

    Read through the real AppSettings. get_app_settings() is cached for the
    process, so the cache is cleared on both sides of the test.
    """
    from cowork.common.settings.app_settings import get_app_settings

    def _set(value: str | None) -> None:
        if value is None:
            monkeypatch.delenv("COWORK_OPENAI_COMPATIBLE_API", raising=False)
        else:
            monkeypatch.setenv("COWORK_OPENAI_COMPATIBLE_API", value)
        get_app_settings.cache_clear()

    yield _set
    get_app_settings.cache_clear()


@pytest.fixture
def anton_responses_ready(monkeypatch):
    """Set whether the installed anton reports its Responses path ready.

    Call it with True, the default, or with False for an anton that predates
    RESPONSES_TRANSPORT_READY. Either way the test pins the flag itself, so it
    holds whichever anton the lock installs. The name is resolved when the
    returned callable runs, so a test that has swapped anton's OpenAIProvider
    for a stand-in sets the flag on the stand-in.
    """

    def _set(ready: bool = True) -> None:
        monkeypatch.setattr(
            "anton.core.llm.openai.OpenAIProvider.RESPONSES_TRANSPORT_READY",
            ready,
            raising=False,
        )

    return _set


@pytest.fixture
def isolated_settings_database(monkeypatch, tmp_path):
    """Give mounted settings routes a fresh database for their global and tenant rows."""
    import cowork.db.session as db_session
    from cowork.common.settings.user_settings import invalidate_user_settings_cache

    engine = db_session._create_engine(db_uri=f"sqlite:///{tmp_path / 'settings.db'}")
    SQLModel.metadata.create_all(engine)
    monkeypatch.setitem(db_session._engines, db_session.settings.database.uri, engine)
    invalidate_user_settings_cache()
    yield
    invalidate_user_settings_cache()
    db_session._session_factories.pop(id(engine), None)
    engine.dispose()


@pytest.fixture
def one_connection_pool(monkeypatch):
    """Point the app at a pool of one connection, and make POOL_TIMEOUT 2 s.

    The test database is a SQLite file, so SQLAlchemy gives it a QueuePool with
    the same wait-then-TimeoutError checkout Postgres gets. SQLite engines are
    built with no pool settings (cowork.db.session), hence the engine built
    here. POOL_TIMEOUT is set to the engine's own wait, so the refusal's
    sentence, its Retry-After and the unit-slot wait all match it.
    """
    from sqlalchemy import create_engine

    import cowork.db.session as db_session

    uri = db_session.settings.database.uri
    engine = create_engine(
        uri, connect_args={"check_same_thread": False},
        pool_size=1, max_overflow=0, pool_timeout=2,
    )
    monkeypatch.setitem(db_session._engines, uri, engine)
    monkeypatch.setattr(db_session.settings.database, "pool_timeout", 2)
    yield engine
    # The cached sessionmaker would keep the disposed engine alive.
    db_session._session_factories.pop(id(engine), None)
    engine.dispose()


OwnedHandlerKind = Literal["console", "all_file", "error_file"]


@dataclass(frozen=True)
class OwnedLog:
    """A logger whose records pass through one production handler, then caplog."""

    logger: logging.Logger
    handler: logging.Handler
    stream: io.StringIO

    def output(self) -> str:
        """What the production handler wrote: its stream, or its log file."""
        self.handler.flush()
        if isinstance(self.handler, logging.FileHandler):
            return Path(self.handler.baseFilename).read_text()
        return self.stream.getvalue()


@pytest.fixture
def duplicates(caplog):
    """The duplicate artifact folders cowork.services.artifact_locations
    logged, each as the name of the folder the id's location row names and
    the name of the other folder holding the id."""
    name = "cowork.services.artifact_locations"
    caplog.set_level(logging.WARNING, logger=name)

    def logged() -> list[tuple[str, ...]]:
        return [
            tuple(record.artifact_slugs) for record in caplog.records
            if record.name == name and hasattr(record, "artifact_slugs")
        ]

    return logged


@pytest.fixture
def owned_logger(monkeypatch, caplog, tmp_path):
    """Route a logger through one production handler, then caplog.

    The handler's filters rewrite a record before caplog sees it, as the root
    console handler does in a running server. The logger does not propagate,
    so a test proves the selected handler owns the filter instead of
    borrowing the root console's, and its level is set here, so a test does
    not depend on the level LOG_LEVEL gave root.
    """
    from cowork.common import logger as app_logger

    handlers: list[logging.Handler] = []
    levels: list[tuple[logging.Logger, int]] = []

    def install(name: str, *, kind: OwnedHandlerKind = "console", level: int = logging.ERROR) -> OwnedLog:
        stream = io.StringIO()
        if kind == "console":
            monkeypatch.setenv("RICH_LOGGING", "false")
            handler = app_logger.setup_console_handler()
            handler.setStream(stream)
            handlers.append(handler)
        else:
            files = app_logger.setup_file_logging(str(tmp_path / "owned-logs"))
            handlers.extend(files)
            handler = files[0 if kind == "all_file" else 1]
        logger = logging.getLogger(name)
        monkeypatch.setattr(logger, "handlers", [handler, caplog.handler])
        monkeypatch.setattr(logger, "propagate", False)
        # setLevel, not an attribute patch: it also clears the cached
        # isEnabledFor answers, which would otherwise keep the old level.
        levels.append((logger, logger.level))
        logger.setLevel(level)
        return OwnedLog(logger=logger, handler=handler, stream=stream)

    yield install
    for logger, level in reversed(levels):
        logger.setLevel(level)
    for handler in handlers:
        handler.close()


# ── Blocking work where it stops other requests (tests/_blocking_guard.py) ──

_GUARD_REACHED: set[_blocking_guard.Site] = set()


@pytest.fixture(autouse=True)
def blocking_work_guard():
    """Fail a test that reaches a blocking site the guard's allowlist lacks."""
    with _blocking_guard.watching() as found:
        yield
    _GUARD_REACHED.update(found)
    unlisted = _blocking_guard.unlisted(found)
    if unlisted:
        lines = "\n".join(_blocking_guard.site_line(site) for site in unlisted)
        pytest.fail(
            "blocking work where it stops other requests, not on "
            f"tests/_blocking_guard.py's ALLOWLIST:\n{lines}",
            pytrace=False,
        )


@pytest.fixture(autouse=True)
def pinned_responses_released():
    """Fail a test that leaves a PinnedStreamingResponse's descriptors open.

    Only the response's ASGI call releases them. A test that reads
    ``body_iterator`` or only the headers leaves the artifact folder's
    descriptors to the garbage collector, and a later collection can close
    them on the event loop of whichever test is running then, which the
    blocking guard pins on that innocent test. The leak is closed here, off
    the loop, so it fails only the test that made it.

    It patches by hand, not with ``monkeypatch``: an autouse fixture that asks
    for ``monkeypatch`` sets it up first, so a test's own patches would then
    be undone after every other fixture's teardown has run against them.
    """
    from cowork.api.v1.pinned_response import PinnedStreamingResponse

    made: list[PinnedStreamingResponse] = []
    init = PinnedStreamingResponse.__init__

    def recording_init(self, *args, **kwargs):
        init(self, *args, **kwargs)
        made.append(self)

    PinnedStreamingResponse.__init__ = recording_init
    try:
        yield
    finally:
        PinnedStreamingResponse.__init__ = init
    open_ones = [response for response in made if response._resources._exit_callbacks]
    for response in open_ones:
        response._resources.close()
    if open_ones:
        pytest.fail(
            f"{len(open_ones)} PinnedStreamingResponse(s) never released their descriptors: "
            "send the response through its ASGI call (tests/support/pinned_responses.py "
            "served_body) instead of reading body_iterator",
            pytrace=False,
        )


def pytest_sessionstart(session):
    session.config.pluginmanager.register(
        _blocking_guard.StaleEntryCheck(tests_dir=Path(__file__).parent, reached=_GUARD_REACHED),
        "cowork-blocking-guard-stale-entries",
    )


@pytest.fixture()
def self_hosted_probe(monkeypatch):
    """The probe handler as self-hosted runs it: a custom connector still goes
    to the model probe there, until self-hosted gets its own test requests."""
    monkeypatch.setattr("cowork.handlers.probe.tenant_scope_required", lambda: True)


@pytest.fixture
def without_gc_pauses():
    """Collect now, then hold the cyclic garbage collector off for the test.

    Late in a full run the heap is large, and one full collection stops the
    process for over a second on a CI runner. A test that times the event loop
    or a request would then blame the code under test for the collector's
    pause.
    """
    gc.collect()
    gc.disable()
    try:
        yield
    finally:
        gc.enable()


@pytest.fixture
def websites_setting(monkeypatch):
    """Sets COWORK_ARTIFACT_WEBSITES; the settings cache is cleared after each
    change and at teardown, even when the test fails."""
    from cowork.common.settings.app_settings import get_app_settings

    def set_to(value: str) -> None:
        monkeypatch.setenv("COWORK_ARTIFACT_WEBSITES", value)
        get_app_settings.cache_clear()

    yield set_to
    get_app_settings.cache_clear()


@pytest.fixture
def key_file(monkeypatch, tmp_path):
    """COWORK_KEY_FILE naming a new one-key file, as the host's key unit
    writes it, with the server's cached keys read again on each side."""
    from cryptography.fernet import Fernet

    from cowork.common.encryption import get_fernet, sealing_keys

    path = tmp_path / "run" / "key"
    path.parent.mkdir()
    path.write_bytes(Fernet.generate_key() + b"\n")
    monkeypatch.setenv("COWORK_KEY_FILE", str(path))
    sealing_keys.cache_clear()
    get_fernet.cache_clear()
    yield path
    sealing_keys.cache_clear()
    get_fernet.cache_clear()


@pytest.fixture(params=["no key file", "key file"])
def with_and_without_key_file(request, monkeypatch):
    """Runs a test twice: once on a deployment without COWORK_KEY_FILE, whose
    vaults are anton's plain ones, and once with a key file (key_file), whose
    vaults seal every value. A test that uses it saves through the server's
    own vault builder (cowork.services.connectors.persist.data_vault_at)."""
    from cowork.common.encryption import get_fernet, sealing_keys

    if request.param == "key file":
        request.getfixturevalue("key_file")
    else:
        monkeypatch.delenv("COWORK_KEY_FILE", raising=False)
        sealing_keys.cache_clear()
        get_fernet.cache_clear()
    yield request.param
    sealing_keys.cache_clear()
    get_fernet.cache_clear()


@pytest.fixture(autouse=True)
def _no_link_title_sync(request):
    """Turn-end tests don't reach the publisher for link titles; tests of the
    sync itself opt out with the `link_title_sync` marker.

    Uses its own MonkeyPatch: requesting the shared `monkeypatch` fixture here
    would set it up before every other fixture and undo it last, after their
    teardowns."""
    if request.node.get_closest_marker("link_title_sync"):
        yield
        return

    async def _noop(*_args, **_kwargs):
        return None

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("cowork.services.artifact_rename.sync_turn_link_titles", _noop)
        yield
