"""ENG-2094: enumerate routes whose declared Permission is missing or
self-contradictory.

``require()`` (permissions.py) stamps ``permission_cls`` onto the dependency
it returns specifically so this can tell "this route called require(...)"
apart from an ordinary data dependency like ``Depends(get_principal)``.

Two walks, because a declaration fails in two ways. ``undeclared_routes``
finds the route nobody declared. ``contradictory_routes`` finds the route
declared twice in opposite directions, which reads as covered and is not.

Used both at boot (``create_app()`` refuses to start on either) and in CI
(``tests/test_route_walker.py``).

Covers ``APIRoute`` (HTTP) and ``APIWebSocketRoute`` (websocket) — both carry
a ``.dependant.dependencies`` built the same way, router-level
``dependencies=[...]`` included. Does NOT cover a ``Mount``-ed sub-app: it
delegates to an entirely different ASGI app with no uniform way to inspect
its own auth. Nothing in this codebase uses either today (FastAPI's own
``/docs``/``/openapi.json`` are plain ``starlette.routing.Route``, not
``APIRoute``, so they're excluded here without special-casing), so this is a
ceiling to know about if one is ever added, not a gap that bites today.

ENG-3364: from FastAPI 0.137, ``app.routes`` holds one entry per included
router, so the walks here go through ``checked_routes``, never ``app.routes``.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any, Protocol

import fastapi.routing
from fastapi import FastAPI
from fastapi.routing import APIRoute, APIWebSocketRoute

RouteKey = tuple[str, tuple[str, ...]]

_CHECKED_ROUTE_TYPES = (APIRoute, APIWebSocketRoute)

# Public from FastAPI 0.137.2; expands included routers, nested ones too.
_iter_route_contexts = getattr(fastapi.routing, "iter_route_contexts", None)

_UNREADABLE = "cannot read the dependencies of {route}: FastAPI's routing changed (ENG-3364)"


class CheckedRoute(Protocol):
    """An HTTP or websocket route with its full path and every dependency."""

    path: str
    dependant: Any


def checked_routes(app: FastAPI) -> list[CheckedRoute]:
    """Every HTTP and websocket route on ``app``, routers expanded."""
    return list(_walk(app.routes))


def _walk(routes: Iterable[Any]) -> Iterator[CheckedRoute]:
    if _iter_route_contexts is None:
        # FastAPI before 0.137 flattens included routers into these.
        for entry in routes:
            if isinstance(entry, _CHECKED_ROUTE_TYPES):
                yield entry
            elif hasattr(entry, "effective_route_contexts"):
                # 0.137.0-0.137.1: routers nest, but there's no public way to expand them.
                raise RuntimeError(_UNREADABLE.format(route=type(entry).__name__))
        return
    for context in _iter_route_contexts(routes):
        route = _route_of(context)
        if route is not None:
            yield route


def _route_of(context: Any) -> CheckedRoute | None:
    # RouteContext reads path, methods and dependant off the built route, websockets included.
    if not isinstance(context.original_route, _CHECKED_ROUTE_TYPES):
        return None
    if getattr(context, "dependant", None) is not None:
        return context
    # FastAPI 0.137.2-0.143.0 leave a nested websocket's context blank; its built route has everything.
    built = getattr(getattr(context, "_route_context", None), "starlette_route", None)
    if getattr(built, "dependant", None) is not None:
        return built
    # Fail closed: a route whose guards can't be read must not pass as checked.
    raise RuntimeError(_UNREADABLE.format(route=repr(context.original_route.path)))


def undeclared_routes(app: FastAPI) -> list[CheckedRoute]:
    """Every route on ``app`` with no ``require(...)``-declared Permission.

    Checks ``route.dependant.dependencies`` rather than the endpoint
    function's own signature: a router-level ``dependencies=[...]`` (the
    common case in this codebase) lands there too, never in the function's
    parameters.
    """
    return [route for route in checked_routes(app) if not declared_permissions(route)]


def declared_permissions(route: CheckedRoute) -> list[type]:
    """Every ``Permission`` class declared on ``route``, router-level first.

    A route can carry more than one: FastAPI ADDS a route-level
    ``dependencies=[...]`` to its router's rather than substituting for it, so
    both run.
    """
    return [
        cls
        for dep in route.dependant.dependencies
        if (cls := getattr(dep.call, "permission_cls", None)) is not None
    ]


def contradictory_routes(app: FastAPI) -> list[CheckedRoute]:
    """Every route declaring ``OpenByDesign`` next to a Permission that denies.

    A route-level ``dependencies=[Depends(require(OpenByDesign))]`` does not
    override the router's ``AuthenticatedInOrgMode``; both dependencies
    resolve and the stricter one still refuses. So the pair always means the
    author believed they were opening a route that stayed closed, and
    ``undeclared_routes`` cannot see it — the route is declared, twice.
    Whichever answer is wanted, saying both is never it.
    """
    from cowork.api.v1.permissions import OpenByDesign

    return [
        route
        for route in checked_routes(app)
        if OpenByDesign in (declared := declared_permissions(route))
        and len(set(declared)) > 1
    ]


def route_key(route: CheckedRoute) -> RouteKey:
    methods = getattr(route, "methods", None) or ("WEBSOCKET",)
    return (route.path, tuple(sorted(methods)))
