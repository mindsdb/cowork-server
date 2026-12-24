"""The Factory's gate in cowork-server's org mode, where one server holds many organizations.

The Factory is built for one person's own computer, so in the cloud a Factory route is closed until someone opens
it by name in ``CLOUD_ROUTES``. ``FactoryCaller`` guards every Factory route. In org mode it answers 404 unless:

- ``COWORK_FACTORY_CLOUD_ORG_IDS`` names the caller's organization;
- ``CLOUD_ROUTES`` names the route; and
- the database holds each query to the organization it works for (``fence_is_active``).

It then binds the caller for the rest of the request (``cowork.factory.caller``). ``serves_factory`` is the first
and third of these, which ``GET /api/v1/capabilities`` reports.

A route added to ``CLOUD_ROUTES`` must read cowork's own tables, such as ``projects``, under
``caller.caller_scope``, since the policies cover only the Factory's. It must keep its hands off the server's disk
and its process-wide state, which every organization shares, and do its blocking work through ``run_factory_work``.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Callable
from uuid import UUID

import anyio
import sqlalchemy as sa
from anyio.lowlevel import RunVar
from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.exc import OperationalError
from starlette.concurrency import run_in_threadpool

from cowork.api.v1.endpoints.guards import require_local_in_desktop_mode
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import scope_from_principal
from cowork.db.session import get_engine
from cowork.db.units import DatabaseBusy, run_on_unit_threads
from cowork.factory.caller import bind_caller, in_org_mode
from cowork.factory.dialect import is_postgresql_uri, sqlite_code
from cowork.factory.models import FACTORY_METADATA
from cowork.factory.organization_schema import SHARED_TABLES
from cowork.principal import Principal, get_principal

logger = logging.getLogger(__name__)

#: The Factory routes org mode answers, each by method and full path.
CLOUD_ROUTES: frozenset[tuple[str, str]] = frozenset({
    ("GET", "/api/v1/factory/state"),
    ("POST", "/api/v1/factory/work-items/todos"),
    ("DELETE", "/api/v1/factory/work-items/{work_item_id}"),
})

#: How many Factory requests one server process works on at a time in org mode. A write can wait on the store's one
#: write lock, and the threads of cowork's other routes must not wait with it.
CLOUD_REQUESTS_AT_ONCE = 4

_REQUESTS: RunVar[anyio.CapacityLimiter] = RunVar("cowork_factory_cloud_requests")

#: The databases whose fence was found active, and those whose inactive fence was logged.
_fenced: set[str] = set()
_logged_unfenced: set[str] = set()


def unfenced_tables(*, db_uri: str) -> list[str]:
    """The Factory's tables that don't hold this server's own role to one organization: a table that isn't there, one
    whose row-level security isn't enabled and forced, or every one of them, for a role that skips policies."""
    expected = sorted(set(FACTORY_METADATA.tables) - SHARED_TABLES)
    if not is_postgresql_uri(db_uri):
        return expected
    with get_engine(db_uri).connect() as connection:
        return list(connection.execute(
            sa.text(
                "SELECT name FROM unnest(CAST(:names AS text[])) AS name"
                " WHERE row_security_active(to_regclass(name)::oid) IS NOT TRUE ORDER BY name"
            ),
            {"names": expected},
        ).scalars())


async def fence_is_active(*, log: bool = True) -> bool:
    """Whether the database holds every query on the Factory's tables to one organization. A database that does is
    asked once in this process. One that doesn't is asked each time, and logged once, unless ``log`` is False: a
    deployment that serves the Factory to nobody needs no fence."""
    db_uri = get_app_settings().database.uri
    if db_uri in _fenced:
        return True
    unfenced = await run_on_unit_threads(lambda: unfenced_tables(db_uri=db_uri))
    if not unfenced:
        _fenced.add(db_uri)
        return True
    if log and db_uri not in _logged_unfenced:
        _logged_unfenced.add(db_uri)
        logger.error(
            "The Factory stays closed: the database doesn't hold its tables to one organization",
            extra={"event": "factory_fence_inactive", "count": len(unfenced), "table": unfenced[0]},
        )
    return False


async def serves_factory(*, principal: Principal) -> bool:
    """Whether org mode serves the Factory to ``principal``'s organization."""
    served = get_app_settings().factory_cloud_org_ids
    return bool(served) and UUID(principal.org_id) in served and await fence_is_active()


class FactoryCaller:
    """The caller of a Factory route: this computer on the desktop, and in org mode a member of an organization the
    Factory serves, on a route ``CLOUD_ROUTES`` opens.

    A refusal in org mode is the 404 an unknown path answers, so an organization the Factory doesn't serve sees no
    Factory. Only a missing identity answers 401, as it does on every route.

    Declare it before a route's other checks. Every other Factory check, such as ``require_single_user``, assumes the
    desktop and answers 403 in org mode, which would tell the two apart.
    """

    async def check(
        self,
        request: Request,
        _local: None = Depends(require_local_in_desktop_mode),
        principal: Principal | None = Depends(get_principal),
    ) -> None:
        if not in_org_mode():
            return
        if principal is None:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Unauthorized")
        route = getattr(request.scope.get("route"), "path", None)
        if (request.method, route) not in CLOUD_ROUTES or not await serves_factory(principal=principal):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not Found")
        bind_caller(scope_from_principal(principal))


def _requests() -> anyio.CapacityLimiter:
    try:
        return _REQUESTS.get()
    except LookupError:
        limiter = anyio.CapacityLimiter(CLOUD_REQUESTS_AT_ONCE)
        _REQUESTS.set(limiter)
        return limiter


async def run_factory_work[T](work: Callable[[], T]) -> T:
    """Run a Factory route's blocking ``work`` on a worker thread.

    On the desktop that is the thread a plain ``def`` route runs on. In org mode at most ``CLOUD_REQUESTS_AT_ONCE``
    run, on threads of their own. A request that waits POOL_TIMEOUT for its turn, and one whose lock wait ran out,
    raise ``DatabaseBusy``, which the server answers with 503 and Retry-After."""
    if not in_org_mode():
        return await run_in_threadpool(work)
    requests = _requests()
    with anyio.move_on_after(get_app_settings().database.pool_timeout) as turn:
        await requests.acquire()
    if turn.cancelled_caught:
        raise DatabaseBusy("no Factory request finished within POOL_TIMEOUT")
    try:
        return await run_on_unit_threads(work)
    except OperationalError as error:
        if sqlite_code(error) == sqlite3.SQLITE_BUSY:
            raise DatabaseBusy("a Factory write waited too long for the store's lock") from error
        raise
    finally:
        requests.release()
