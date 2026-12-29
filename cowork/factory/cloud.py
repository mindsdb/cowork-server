"""The Factory's gate in cowork-server's org mode, where one server holds many organizations.

The Factory is built for one person's own computer, so in the cloud a Factory route is closed until someone opens
it by name in ``CLOUD_ROUTES``. ``FactoryCaller`` guards every Factory route. In org mode it answers 404 unless:

- ``COWORK_FACTORY_CLOUD_ORG_IDS`` names the caller's organization;
- ``CLOUD_ROUTES`` names the route; and
- the database holds each query to the organization it works for (``fence_is_active``).

It then binds the caller for the rest of the request (``cowork.factory.caller``). ``serves_factory`` is the first
and third of these, which ``GET /api/v1/capabilities`` reports.

``CLOUD_ROUTES`` also names who each route answers inside the organization (``cowork.factory.access``). The gate
checks the rule that a record's author alone changes it. A route with another rule makes that check in its own
transaction.

The gate runs once FastAPI has matched the route and parsed the body. So a wrong method (405), a trailing slash (307)
and a body that isn't JSON (400 or 422) get FastAPI's own answer, the same for every organization. It shows that this
build has the route, and nothing else.

A route added to ``CLOUD_ROUTES`` must keep the rule it names there, read cowork's own tables, such as ``projects``, under
``caller.caller_scope``, since the policies cover only the Factory's. It must keep its hands off the server's disk
and its process-wide state, which every organization shares, and do its blocking work through ``run_factory_read`` or
``run_factory_write``.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from collections.abc import Callable, Mapping
from types import MappingProxyType
from uuid import UUID

import anyio
import sqlalchemy as sa
from anyio.lowlevel import RunVar
from fastapi import Depends, HTTPException, Request, status
from pydantic import JsonValue
from sqlalchemy.exc import OperationalError
from starlette.concurrency import run_in_threadpool

from cowork.api.v1.endpoints.guards import require_local_in_desktop_mode
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import scope_from_principal
from cowork.db.session import get_engine
from cowork.db.units import DatabaseBusy, run_on_unit_threads
from cowork.factory.access import (
    ANSWERS_ASK,
    EDITS_WORK_ITEM,
    NOT_AUTHOR,
    SENDS_TEXT,
    AudienceReads,
    AuthorWrites,
    CheckedInItsWrite,
    RecordAsk,
    RecordOwner,
    RouteRule,
    readable_owner,
)
from cowork.factory.caller import bind_caller, caller_scope, in_org_mode
from cowork.factory.dialect import is_postgresql_uri, sqlite_code
from cowork.factory.models import FACTORY_METADATA
from cowork.factory.organization_schema import SHARED_TABLES
from cowork.factory.write_path import READER_POOL_SIZE, read_transaction
from cowork.principal import Principal, get_principal
from cowork.services.project_access import learn_teams

logger = logging.getLogger(__name__)

#: The Factory routes org mode opens, each by method and full path, with who it answers in the caller's organization.
CLOUD_ROUTES: Mapping[tuple[str, str], RouteRule] = MappingProxyType({
    ("GET", "/api/v1/factory/state"): AudienceReads(),
    ("POST", "/api/v1/factory/work-items/todos"): CheckedInItsWrite(by="todos._require_editor"),
    ("DELETE", "/api/v1/factory/work-items/{work_item_id}"): EDITS_WORK_ITEM,
    ("PATCH", "/api/v1/factory/work-items/{work_item_id}"): EDITS_WORK_ITEM,
    ("GET", "/api/v1/factory/work-items/{work_item_id}/events"): AudienceReads(),
    ("GET", "/api/v1/factory/sessions/{session_id}/events"): AudienceReads(),
    ("POST", "/api/v1/factory/sessions/{session_id}/stop"): CheckedInItsWrite(by="cloud_stops._stoppable"),
    ("GET", "/api/v1/search/factory"): AudienceReads(),
    ("POST", "/api/v1/factory/asks/{ask_id}/answer"): ANSWERS_ASK,
    ("PUT", "/api/v1/factory/send-records/{record_id}"): SENDS_TEXT,
})

#: How many Factory reads, and how many Factory writes, one server process works on at a time in org mode. A write can
#: wait on the store's one write lock, and neither the reads nor cowork's other routes must wait with it. A read takes
#: one of the store's reader connections.
CLOUD_READS_AT_ONCE = READER_POOL_SIZE
CLOUD_WRITES_AT_ONCE = 4

_READS: RunVar[anyio.CapacityLimiter] = RunVar("cowork_factory_cloud_reads")
_WRITES: RunVar[anyio.CapacityLimiter] = RunVar("cowork_factory_cloud_writes")

#: How long a good answer about the fence holds. An operator can change the role or a table while the server runs.
FENCE_HOLDS_SECONDS = 60.0

#: When each database's fence was last found active, on the monotonic clock, and the databases whose inactive fence was
#: logged since.
_fenced: dict[str, float] = {}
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
    """Whether the database holds every query on the Factory's tables to one organization. A good answer holds for
    ``FENCE_HOLDS_SECONDS``, and requests that arrive together without one each ask. A database whose fence isn't
    active is asked each time, and logged once until it is, unless ``log`` is False: a deployment that serves the
    Factory to nobody needs no fence."""
    db_uri = get_app_settings().database.uri
    found_active = _fenced.get(db_uri)
    if found_active is not None and time.monotonic() - found_active < FENCE_HOLDS_SECONDS:
        return True
    asked = time.monotonic()
    unfenced = await run_on_unit_threads(lambda: unfenced_tables(db_uri=db_uri))
    if not unfenced:
        _fenced[db_uri] = asked
        _logged_unfenced.discard(db_uri)
        return True
    _fenced.pop(db_uri, None)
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

    A refusal in org mode is the 404 an unknown path answers, and the log alone says why (``factory_route_closed`` or
    ``factory_not_served``). A missing identity answers 401, as it does on every route, and a record the caller isn't
    the author of has answers of its own (``_require_author``). The module's docstring names the malformed requests
    FastAPI answers first.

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
        rule = CLOUD_ROUTES.get((request.method, route))
        if rule is None:
            raise _not_found(request=request, reason="factory_route_closed")
        if not await serves_factory(principal=principal):
            raise _not_found(request=request, reason="factory_not_served")
        bind_caller(scope_from_principal(principal))
        if isinstance(rule, AuthorWrites):
            await _require_author(request=request, rule=rule)


async def _require_author(*, request: Request, rule: AuthorWrites) -> None:
    """Refuse a caller who isn't the author of the record ``request`` names, as ``rule`` says."""
    asked = RecordAsk(
        path=request.path_params, query=request.query_params, body=await _json(request) if rule.by_body else None,
    )
    db_uri, reader = get_app_settings().database.uri, str(caller_scope().user_id)

    def look() -> RecordOwner | None:
        with read_transaction(db_uri=db_uri) as session:
            return readable_owner(session=session, owner=rule.record(session, asked), reader=reader)

    await learn_callers_teams()
    owner = await run_factory_read(look)
    if owner is not None and owner.author != reader:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=NOT_AUTHOR)
    if not rule.served:
        raise _not_found(request=request, reason="factory_route_closed")
    if owner is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=rule.missing)


async def _json(request: Request) -> JsonValue:
    """The request's JSON, or None when it isn't JSON, which the route's own check refuses after the gate."""
    try:
        return await request.json()
    except (ValueError, RecursionError):
        return None


def _not_found(*, request: Request, reason: str) -> HTTPException:
    """The answer of an unknown path, with ``reason`` for the request's log line alone."""
    request.state._request_log_reason = reason
    return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not Found")


async def learn_callers_teams() -> None:
    """Read the caller's MindsHub teams now, in org mode. A route that looks a Project up awaits this first, so the
    lookup never waits for MindsHub while it holds a request's place, a transaction or the store's write lock. The
    answer is kept for a minute (``mindshub_client``), and without one the caller alone waits for it, up to MindsHub's
    own timeout, even when no team shares the Project."""
    if in_org_mode():
        await learn_teams(caller_scope())


def _limiter(places: RunVar[anyio.CapacityLimiter], *, at_once: int) -> anyio.CapacityLimiter:
    try:
        return places.get()
    except LookupError:
        limiter = anyio.CapacityLimiter(at_once)
        places.set(limiter)
        return limiter


def request_limiters() -> dict[str, anyio.CapacityLimiter]:
    """The limiters org mode's Factory requests queue on, by name, for this event loop (``units.loop_limiters``)."""
    return {
        "factory_reads": _limiter(_READS, at_once=CLOUD_READS_AT_ONCE),
        "factory_writes": _limiter(_WRITES, at_once=CLOUD_WRITES_AT_ONCE),
    }


async def run_factory_read[T](work: Callable[[], T]) -> T:
    """Run a Factory route's blocking ``work``, which takes no write lock, on a worker thread (``_run``)."""
    return await _run(work, limiter="factory_reads")


async def run_factory_write[T](work: Callable[[], T]) -> T:
    """Run a Factory route's blocking ``work``, which writes to the store, on a worker thread (``_run``)."""
    return await _run(work, limiter="factory_writes")


async def _run[T](work: Callable[[], T], *, limiter: str) -> T:
    """Run ``work`` on a worker thread.

    On the desktop that is the thread a plain ``def`` route runs on. In org mode it takes a place on ``limiter``
    (``request_limiters``) and runs on a thread cowork's other routes don't share. A request that waits POOL_TIMEOUT
    for its place, one whose wait for a lock ran out (sqlstate 55P03), and one whose statement ran past
    STATEMENT_TIMEOUT_MS (57014), raise ``DatabaseBusy``, which the server answers with 503 and Retry-After."""
    if not in_org_mode():
        return await run_in_threadpool(work)
    places = request_limiters()[limiter]
    with anyio.move_on_after(get_app_settings().database.pool_timeout) as turn:
        await places.acquire()
    if turn.cancelled_caught:
        raise DatabaseBusy(f"no place freed on {limiter} within POOL_TIMEOUT")
    try:
        return await run_on_unit_threads(work)
    except OperationalError as error:
        if sqlite_code(error) == sqlite3.SQLITE_BUSY:
            sqlstate = getattr(error.orig, "sqlstate", None)
            raise DatabaseBusy(
                f"PostgreSQL ended a Factory statement that waited or ran too long, sqlstate={sqlstate}"
            ) from error
        raise
    finally:
        places.release()
