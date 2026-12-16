"""Give a local Codex engine the MCP bridge for its active Factory launch."""

import json
import os
import stat
import sys
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass, field

from sqlalchemy import inspect
from sqlmodel import col, select

from cowork import capability_tokens
from cowork.capability_tokens import SessionScope
from cowork.coding.contracts import CodingSession
from cowork.coding.engines.base import EngineMcpServer
from cowork.common.paths import (
    PinnedDir, cowork_home, dir_atomic_write, dir_lstat, dir_unlink, is_child_name, opened_subdir_nofollow,
)
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import tenant_scope_required
from cowork.db.session import get_engine, sqlite_database_file
from cowork.factory.contract import COWORK_MCP_SERVER, MCP_TOKEN_KEY, SESSION_TOKENS_FILE
from cowork.factory.models import FactoryEventRow
from cowork.factory.session_launches import last_launch_state, launch_scope
from cowork.factory.write_path import read_transaction, writer_lock


@dataclass(frozen=True)
class FactoryEngineMcpServer(EngineMcpServer):
    """The launcher event that owns this runtime's authenticated MCP bridge."""

    scope: SessionScope = field(repr=False)


def desktop_engine_store() -> str | None:
    """Resolve the store once when the local coding service starts."""
    if sys.platform not in {"darwin", "linux", "win32"} or tenant_scope_required():
        return None
    db_uri = get_app_settings().database.uri
    path = sqlite_database_file(db_uri=db_uri)
    if path is None:
        return None
    try:
        path.stat()
    except FileNotFoundError:
        return None
    return db_uri if inspect(get_engine(db_uri)).has_table(FactoryEventRow.__tablename__) else None


def with_factory_ownership(*, db_uri: str | None, tasks: list[CodingSession]) -> list[CodingSession]:
    """Fill the list/detail marker for engine sessions recorded before it was saved with the task."""
    candidates = {task.id: task.project_id for task in tasks if task.engine_id == "codex" and not task.factory_owned}
    if db_uri is None or not candidates:
        return tasks
    from cowork.factory.engine_events import owns_engine_launch

    with read_transaction(db_uri=db_uri) as db:
        launches = db.exec(select(FactoryEventRow).where(
            FactoryEventRow.source == "launcher", FactoryEventRow.kind == "session.launching",
            FactoryEventRow.harness == "codex_engine", col(FactoryEventRow.session_id).in_(candidates),
        )).all()
        owned = {launch.session_id for launch in launches
                 if candidates[launch.session_id] in (None, launch.project_id) and owns_engine_launch(db=db, launch=launch)}
    return [task.model_copy(update={"factory_owned": True}) if task.id in owned else task for task in tasks]


def engine_scope(*, db_uri: str | None, session: CodingSession) -> SessionScope | None:
    if db_uri is None or session.engine_id != "codex":
        return None
    result = last_launch_state(db_uri=db_uri, session_id=session.id)
    if result is None:
        if session.factory_owned:
            raise RuntimeError("This Factory session has no committed engine launch")
        return None
    row, active = result
    if not active or row.harness != "codex_engine":
        raise RuntimeError("This Factory session has no active Codex engine launch")
    if session.project_id is not None and session.project_id != row.project_id:
        raise RuntimeError("This Factory launch belongs to another Project")
    scope = launch_scope(db_uri=db_uri, launch=row)
    if not scope.work_item_id and scope.flow_agent != "coordinator":
        raise RuntimeError("This Factory launch requires a work item")
    return scope


def _write_engine_token(*, directory: PinnedDir, session_id: str, scope: SessionScope, lifetime: ExitStack) -> str:
    token = capability_tokens.mint(purpose="mcp", session_id=session_id, scope=scope, lifetime=lifetime)
    bundle = {MCP_TOKEN_KEY: token, "runtime_owned": True}
    if sys.platform == "win32":
        from cowork.factory.windows_mcp import protect

        content = protect(json.dumps({**bundle, "sidecar_pid": os.getpid()}).encode())
    else:
        content = json.dumps(bundle).encode()
    dir_atomic_write(directory, SESSION_TOKENS_FILE, content=content, mode=0o600)
    return capability_tokens.token_digest(token=token).hex()


@contextmanager
def engine_mcp_server(*, db_uri: str | None, session: CodingSession) -> Iterator[FactoryEngineMcpServer | None]:
    with ExitStack() as resources:
        server = None
        if session.factory_owned and (db_uri is None or session.engine_id != "codex"):
            raise RuntimeError("This Factory session requires the local Factory store and Codex engine")
        if db_uri is not None and session.engine_id == "codex":
            # The launcher holds this lock across create_session and its launch
            # commit, even when the first engine turn starts before it returns.
            with writer_lock(db_uri=db_uri):
                scope = engine_scope(db_uri=db_uri, session=session)
                if scope is not None:
                    server = resources.enter_context(_mcp_file(scope=scope, session_id=session.id))
        yield server


@contextmanager
def _mcp_file(*, scope: SessionScope, session_id: str) -> Iterator[FactoryEngineMcpServer]:
    if not is_child_name(session_id):
        raise ValueError("invalid Factory session ID")
    home = cowork_home()
    if sys.platform == "win32":
        from cowork.factory.windows_mcp import session_directory

        location = session_directory(home, session_id)
    else:
        location = opened_subdir_nofollow(home, "factory", "sessions", session_id, create=True)
    with location as directory:
        if sys.platform != "win32":
            if directory.fd is None or os.fstat(directory.fd).st_uid != os.geteuid():
                raise PermissionError("expected an owned Factory session directory")
            os.fchmod(directory.fd, 0o700)
        with ExitStack() as lifetime:
            fingerprint = _write_engine_token(directory=directory, session_id=session_id, scope=scope, lifetime=lifetime)
            installed = dir_lstat(directory, SESSION_TOKENS_FILE)
            try:
                if sys.platform == "win32":
                    yield FactoryEngineMcpServer(
                        name=COWORK_MCP_SERVER, command=sys.executable, scope=scope,
                        args=("-I", "-m", "cowork.factory.windows_mcp", str(directory.path), fingerprint),
                    )
                    return
                if stat.S_IMODE(installed.st_mode) != 0o600:
                    raise PermissionError("the Factory MCP token requires a private file")
                yield FactoryEngineMcpServer(
                    name=COWORK_MCP_SERVER, command=str(home / "bin" / "cowork-mcp"),
                    args=(str(directory.path), fingerprint), scope=scope,
                )
            finally:
                with writer_lock(db_uri=scope.db_uri), suppress(FileNotFoundError):
                    if os.path.samestat(installed, dir_lstat(directory, SESSION_TOKENS_FILE)):
                        dir_unlink(directory, SESSION_TOKENS_FILE)
