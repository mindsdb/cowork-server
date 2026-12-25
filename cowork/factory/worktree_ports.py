"""Keep the ports shown on a next-agent ask until its writer gives them back.

The desktop Code service and Factory choose from the same durable pool. The
Factory writer serializes choosing and saving, including during a sidecar
restart. An opening and its successor keep the same row when Start succeeds.
"""

import logging
import sys
from collections.abc import Iterable
from pathlib import Path

from sqlmodel import Session, col, select

from cowork.coding.engines.codex_config import INFERENCE_KEY_ENV
from cowork.coding.project_models import CodeProject
from cowork.coding.project_workspaces import PortAllocator
from cowork.coding.store import CodingStore
from cowork.coding.workspace import WorkspaceError
from cowork.factory.models import FactoryWorktreePorts
from cowork.factory.write_path import read_transaction, startup_sessions, write_transaction

logger = logging.getLogger(__name__)


def _available(*, session: Session, names: list[str]) -> dict[str, int]:
    pool = PortAllocator()
    for saved in session.exec(select(FactoryWorktreePorts)):
        pool.restore(saved.key, saved.ports)
    return pool.allocate("new", names)


def _occupied(*, ports: dict[str, int]) -> bool:
    # Another local application can start listening between preview and Start.
    return any(not PortAllocator._bindable(number) for number in ports.values())


#: Names an agent's own environment needs. A port under one of them would replace it, so a writer
#: refuses the name. Mirrored as RESERVED_PORT_NAMES in cowork's src/shared/factory-worktree.ts.
RESERVED_PORT_NAMES = frozenset(name.casefold() for name in (
    INFERENCE_KEY_ENV, "CODEX_HOME", "CLAUDE_CONFIG_DIR", "PATH", "HOME", "TERM", "SHELL", "USER",
    "COWORK_HOOK_TOKEN", "COWORK_SESSION_TOKEN", "COWORK_TELEMETRY_TOKEN",
))


class AntonPortNameUnsupported(WorkspaceError):
    def __init__(self, name: str) -> None:
        self.name = name
        super().__init__(f"Anton cannot pass the port named {name} to its cells. Rename it in the Project settings and retry.")


def validate_anton_ports(names: Iterable[str]) -> None:
    from anton.core.backends.sandbox import agent_env

    # Match the cell environment, including DS_* names reserved for datasources.
    for name in names:
        key = name.upper() if sys.platform == "win32" else name
        delivered = agent_env({key: "1"}, overlay_keys=(key,), ds_env={})
        if key not in delivered:
            raise AntonPortNameUnsupported(name)


def _port_names(*, code: CodeProject) -> list[str]:
    names = code.environment.port_names
    for name in names:
        if name.casefold() in RESERVED_PORT_NAMES:
            raise WorkspaceError(f"{name} is reserved for the agent's environment. Choose another port name")
    return names


def _opening_key(*, ask_id: str, opened_seq: int, part_label: str | None) -> str:
    # Ask ids are opaque and can contain separators; the label has its own segment.
    return f"opening/{opened_seq}/{len(ask_id)}:{ask_id}/{part_label or ''}"


def saved_preview_ports(
    *, session: Session, code: CodeProject, ask_id: str, opened_seq: int, part_label: str | None = None,
) -> dict[str, int] | None:
    """The opening's ports when they still hold, or None when ``preview_ports`` must choose them again."""
    row = session.get(FactoryWorktreePorts, _opening_key(ask_id=ask_id, opened_seq=opened_seq, part_label=part_label))
    if row is None:
        return None
    if row.session_id is None and (list(row.ports) != _port_names(code=code) or _occupied(ports=row.ports)):
        return None
    return row.ports


def preview_ports(
    *, session: Session, code: CodeProject, ask_id: str, opened_seq: int, part_label: str | None = None,
) -> dict[str, int]:
    key = _opening_key(ask_id=ask_id, opened_seq=opened_seq, part_label=part_label)
    row = session.get(FactoryWorktreePorts, key)
    names = _port_names(code=code)
    if row is None:
        row = FactoryWorktreePorts(
            key=key, ask_id=ask_id, opened_seq=opened_seq, ports=_available(session=session, names=names),
        )
        session.add(row)
    elif row.session_id is None and (list(row.ports) != names or _occupied(ports=row.ports)):
        # This live preview publishes the new names and numbers together.
        row.ports = _available(session=session, names=names)
    return row.ports


def acquire_ports(
    *, session: Session, code: CodeProject, session_id: str, ask_id: str | None, opened_seq: int | None,
    part_label: str | None = None,
) -> dict[str, int]:
    if (ask_id is None) != (opened_seq is None):
        raise WorkspaceError("The port reservation needs its ask and opening")
    names = _port_names(code=code)
    key = (_opening_key(ask_id=ask_id, opened_seq=opened_seq, part_label=part_label)
           if ask_id is not None and opened_seq is not None else f"session/{session_id}")
    row = session.get(FactoryWorktreePorts, key)
    if row is None:
        row = FactoryWorktreePorts(
            key=key, ask_id=ask_id, opened_seq=opened_seq, ports=_available(session=session, names=names),
        )
        session.add(row)
    if row.session_id not in (None, session_id):
        raise WorkspaceError("Another agent took the ports on this opening")
    if row.session_id is None and list(row.ports) != names:
        raise WorkspaceError("The project's port names changed. Check the ports again")
    if row.session_id is None and _occupied(ports=row.ports):
        raise WorkspaceError("A port on this opening is now in use. Check the ports again")
    row.session_id = session_id
    return row.ports


def close_port_previews(*, session: Session, ask_id: str, opened_seq: int) -> None:
    for row in session.exec(select(FactoryWorktreePorts).where(
        FactoryWorktreePorts.ask_id == ask_id, FactoryWorktreePorts.opened_seq == opened_seq,
        col(FactoryWorktreePorts.session_id).is_(None),
    )):
        session.delete(row)


def release_ports(*, session: Session, session_id: str, opening: tuple[str, int] | None = None) -> None:
    query = select(FactoryWorktreePorts).where(FactoryWorktreePorts.session_id == session_id)
    if opening is not None:
        query = query.where(FactoryWorktreePorts.ask_id == opening[0], FactoryWorktreePorts.opened_seq == opening[1])
    row = session.exec(query).one_or_none()
    if row is not None:
        session.delete(row)


def session_ports(*, session: Session, session_id: str) -> dict[str, int]:
    row = session.exec(select(FactoryWorktreePorts).where(FactoryWorktreePorts.session_id == session_id)).one_or_none()
    return row.ports if row else {}


def engine_ports(*, db_uri: str | None, session_id: str) -> tuple[tuple[str, int], ...]:
    if db_uri is None:
        return ()
    with read_transaction(db_uri=db_uri) as session:
        return tuple(session_ports(session=session, session_id=session_id).items())


def recover_code_ports(*, db_uri: str, root: Path) -> None:
    """Import existing Code reservations before a hosted tab can reserve any port.

    Code can be initialized lazily after a hosted launch. Its own store also
    tells us which preparations were interrupted before their task was saved.
    The Factory rows already in SQLite survive a sidecar-only restart.
    """
    saved = {}
    complete = True
    if (root / "sessions").is_dir():
        store = CodingStore(root)
        try:
            tasks = store.list_sessions(strict=True)
        except (OSError, ValueError, TypeError, AttributeError):
            # Code already skips unreadable tasks. Recover the readable ones
            # but keep every last-known reservation until a complete scan.
            logger.warning("Could not reconcile all Code task ports; retaining existing reservations")
            complete = False
            tasks = store.list_sessions()
        saved = {f"code/{task.id}": task.allocated_ports for task in tasks
                 if task.allocated_ports and not task.factory_owned}
    code_rows = select(FactoryWorktreePorts).where(col(FactoryWorktreePorts.key).startswith("code/"))
    with startup_sessions(db_uri=db_uri) as (reader, writer):
        with reader.begin():
            existing = {row.key: row.ports for row in reader.exec(code_rows)}
        if existing == saved:
            return
        with writer.begin():
            for row in writer.exec(code_rows):
                ports = saved.pop(row.key, None)
                if ports is None and complete:
                    writer.delete(row)
                elif ports is not None and ports != row.ports:
                    row.ports = ports
            for key, ports in saved.items():
                writer.add(FactoryWorktreePorts(key=key, ports=ports))


class DesktopPortAllocator(PortAllocator):
    """Ordinary Code tasks use the same store as Factory writers in this desktop."""

    def __init__(self, *, db_uri: str) -> None:
        super().__init__()
        self._db_uri = db_uri

    def allocate(self, session_id: str, names: list[str]) -> dict[str, int]:
        with write_transaction(db_uri=self._db_uri) as session:
            key = f"code/{session_id}"
            row = session.get(FactoryWorktreePorts, key)
            if row is None:
                row = FactoryWorktreePorts(key=key, ports=_available(session=session, names=names))
                session.add(row)
            return row.ports

    def restore(self, session_id: str, ports: dict[str, int]) -> None:
        if ports:
            with write_transaction(db_uri=self._db_uri) as session:
                key = f"code/{session_id}"
                if session.get(FactoryWorktreePorts, key) is None:
                    session.add(FactoryWorktreePorts(key=key, ports=ports))

    def release(self, session_id: str) -> None:
        with write_transaction(db_uri=self._db_uri) as session:
            row = session.get(FactoryWorktreePorts, f"code/{session_id}")
            if row is not None:
                session.delete(row)


def code_port_allocator(*, db_uri: str | None) -> PortAllocator:
    return DesktopPortAllocator(db_uri=db_uri) if db_uri else PortAllocator()
