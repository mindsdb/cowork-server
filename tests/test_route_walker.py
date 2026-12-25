"""ENG-2094: every route declares a Permission via require(...), exactly once.

This is the CI walker the permission front door was built for (see
require()'s docstring in cowork/api/v1/permissions.py) — create_app() runs
the same checks at boot and refuses to start on either failure.
"""
from types import SimpleNamespace

import pytest
from fastapi import APIRouter, Depends, FastAPI
from fastapi.routing import APIRoute, APIWebSocketRoute

from cowork.api.v1.permissions import AuthenticatedInOrgMode, OpenByDesign, require
from cowork.api.v1 import route_walker
from cowork.api.v1.route_walker import (
    checked_routes,
    contradictory_routes,
    declared_permissions,
    route_key,
    undeclared_routes,
)
from cowork import server as cowork_server
from cowork.server import create_app


def test_the_app_boots_with_every_route_declared():
    """create_app() itself is the assertion.

    It raises RuntimeError naming the offending routes before it can return,
    so there is no app object to walk when something is wrong — building one
    is the whole test. Walking the result too would only re-check what
    create_app() already refused to let past.
    """
    assert create_app() is not None


def test_direct_v1_routes_match_the_standalone_router():
    """server.py mounts each V1_ROUTERS entry on the app itself; the standalone
    api_router mounts the same list under one router. Both walks must find the
    same routes, in order, with the same endpoint and the same guards, on the
    locked FastAPI and on 0.137+, where included routers nest."""
    from cowork.api.v1.router import api_router
    from cowork.server import app

    standalone = FastAPI()
    standalone.include_router(api_router)
    expected = checked_routes(standalone)
    keys = {route_key(route) for route in expected}
    mounted = [route for route in checked_routes(app) if route_key(route) in keys]
    assert len(mounted) == len(expected)
    for actual, alone in zip(mounted, expected, strict=True):
        assert route_key(actual) == route_key(alone)
        assert _endpoint(actual) is _endpoint(alone)
        assert _guards(actual) == _guards(alone)


def _endpoint(route):
    return getattr(route, "original_route", route).endpoint


def _guards(route) -> list:
    return [dependency.call for dependency in route.dependant.dependencies]


def test_undeclared_routes_flags_a_route_with_no_permission():
    """undeclared_routes itself has no test proving it catches a real gap —
    everything else only asserts the current, fully-wired app has zero. A
    regression here (e.g. a typo'd attribute name) would otherwise go
    unnoticed until a real route slipped through undeclared."""
    app = FastAPI()

    @app.get("/no-permission")
    def _unguarded():
        return {"ok": True}

    @app.get("/declared", dependencies=[Depends(require(OpenByDesign))])
    def _guarded():
        return {"ok": True}

    gaps = {route_key(route) for route in undeclared_routes(app)}

    assert ("/no-permission", ("GET",)) in gaps
    assert ("/declared", ("GET",)) not in gaps


def test_undeclared_routes_covers_websocket_routes_too():
    app = FastAPI()

    @app.websocket("/no-permission-ws")
    async def _unguarded_ws(websocket):
        await websocket.accept()

    @app.websocket("/declared-ws", dependencies=[Depends(require(OpenByDesign))])
    async def _guarded_ws(websocket):
        await websocket.accept()

    gaps = {route_key(route) for route in undeclared_routes(app)}

    assert ("/no-permission-ws", ("WEBSOCKET",)) in gaps
    assert ("/declared-ws", ("WEBSOCKET",)) not in gaps


def test_contradictory_routes_flags_open_declared_next_to_a_closed_one():
    """A route-level dependency is ADDED to its router's, never substituted.

    So OpenByDesign on a route whose router declares AuthenticatedInOrgMode
    leaves the route closed while reading as open — the state
    `OPTIONS /api/v1/responses/` shipped in, answering 401 in org mode under a
    comment saying it carried "its own OpenByDesign instead".
    """
    app = FastAPI()
    router_deps = [Depends(require(AuthenticatedInOrgMode))]

    @app.get("/contradicted", dependencies=router_deps + [Depends(require(OpenByDesign))])
    def _contradicted():
        return {"ok": True}

    @app.get("/open", dependencies=[Depends(require(OpenByDesign))])
    def _open():
        return {"ok": True}

    @app.get("/closed", dependencies=router_deps)
    def _closed():
        return {"ok": True}

    flagged = {route_key(route) for route in contradictory_routes(app)}

    assert ("/contradicted", ("GET",)) in flagged
    assert ("/open", ("GET",)) not in flagged
    assert ("/closed", ("GET",)) not in flagged


def test_the_gap_message_names_a_websocket_route_instead_of_raising():
    """The boot message used route.methods, which APIWebSocketRoute lacks.

    An undeclared websocket route answered with `AttributeError:
    'APIWebSocketRoute' object has no attribute 'methods'` over the top of the
    message that was supposed to name it — losing the diagnostic for exactly
    the route type the walker was extended to cover.
    """
    app = FastAPI()

    @app.websocket("/undeclared-ws")
    async def _undeclared_ws(websocket):
        await websocket.accept()

    gaps = undeclared_routes(app)
    assert gaps

    # The formatting create_app() does with the walk's output.
    rendered = ", ".join(f"{list(methods)} {path}" for path, methods in map(route_key, gaps))
    assert "/undeclared-ws" in rendered
    assert "WEBSOCKET" in rendered


def test_create_app_names_an_undeclared_websocket_route_inside_a_router(monkeypatch):
    """The ticket's partial-fix trap: websocket routes take a different path through the walk."""
    router = APIRouter()

    @router.websocket("/smuggled-ws")
    async def _smuggled_ws(websocket):
        await websocket.accept()

    real_install = cowork_server._install_channels

    def _install_with_smuggled_route(app, paths):
        real_install(app, paths)
        app.include_router(router, prefix="/api/v1/smuggled")

    monkeypatch.setattr(cowork_server, "_install_channels", _install_with_smuggled_route)
    with pytest.raises(RuntimeError, match=r"no declared Permission.*\['WEBSOCKET'\] /api/v1/smuggled/smuggled-ws"):
        create_app()


def test_create_app_refuses_to_boot_on_a_gap(monkeypatch):
    """AC2 is a boot property, not just a CI one. Prove the raise fires."""
    from cowork.api.v1 import route_walker

    sentinel = FastAPI()

    @sentinel.get("/smuggled")
    def _smuggled():
        return {"ok": True}

    monkeypatch.setattr(
        "cowork.server.undeclared_routes", lambda app: list(sentinel.routes)
    )
    with pytest.raises(RuntimeError, match="no declared Permission"):
        create_app()
    assert route_walker.undeclared_routes  # the real one is untouched


# ENG-3364: from FastAPI 0.137, app.routes holds one entry per included router,
# so these go through routers the way the real app does.


def _nested_app(*, inner_deps=(), include_deps=(), route_deps=()):
    """/outer/inner/http and /outer/inner/ws, two routers deep."""
    inner = APIRouter(dependencies=list(inner_deps))

    @inner.get("/http", dependencies=list(route_deps))
    def _http():
        return {"ok": True}

    @inner.websocket("/ws", dependencies=list(route_deps))
    async def _ws(websocket):
        await websocket.accept()

    outer = APIRouter()
    outer.include_router(inner, prefix="/inner", dependencies=list(include_deps))
    app = FastAPI()
    app.include_router(outer, prefix="/outer")
    return app


_HTTP = ("/outer/inner/http", ("GET",))
_WS = ("/outer/inner/ws", ("WEBSOCKET",))


def test_checked_routes_sees_routes_inside_nested_routers():
    assert {route_key(route) for route in checked_routes(_nested_app())} == {_HTTP, _WS}


def test_undeclared_routes_flags_routes_inside_nested_routers():
    assert {route_key(route) for route in undeclared_routes(_nested_app())} == {_HTTP, _WS}


@pytest.mark.parametrize("where", ["inner_deps", "include_deps", "route_deps"])
def test_a_permission_declared_anywhere_in_the_router_chain_counts(where):
    app = _nested_app(**{where: [Depends(require(OpenByDesign))]})

    assert undeclared_routes(app) == []
    assert {
        route_key(route): declared_permissions(route) for route in checked_routes(app)
    } == {_HTTP: [OpenByDesign], _WS: [OpenByDesign]}


def test_contradictory_routes_flags_a_contradiction_split_across_routers():
    app = _nested_app(
        include_deps=[Depends(require(AuthenticatedInOrgMode))],
        route_deps=[Depends(require(OpenByDesign))],
    )

    assert {route_key(route) for route in contradictory_routes(app)} == {_HTTP, _WS}


def test_the_real_app_walk_reaches_routes_behind_routers():
    keys = {route_key(route) for route in checked_routes(create_app())}

    assert ("/api/v1/health/", ("GET",)) in keys


@pytest.mark.parametrize(
    "route", [APIWebSocketRoute("/ws", lambda websocket: None), APIRoute("/http", lambda: None)], ids=["ws", "http"]
)
def test_a_route_whose_dependencies_cannot_be_read_fails_the_walk(monkeypatch, route):
    """If FastAPI moves a route's dependencies again, the walk must not skip it."""
    context = SimpleNamespace(original_route=route, dependant=None)
    monkeypatch.setattr(route_walker, "_iter_route_contexts", lambda routes: [context])

    with pytest.raises(RuntimeError, match="cannot read the dependencies"):
        checked_routes(FastAPI())


def test_a_nested_router_without_the_public_expansion_fails_the_walk(monkeypatch):
    """FastAPI 0.137.0-0.137.1 nest routers but can't expand them publicly."""
    monkeypatch.setattr(route_walker, "_iter_route_contexts", None)
    app = FastAPI()
    app.router.routes.append(SimpleNamespace(effective_route_contexts=lambda: []))

    with pytest.raises(RuntimeError, match="cannot read the dependencies"):
        checked_routes(app)


def test_create_app_refuses_to_boot_when_the_walk_finds_no_routes(monkeypatch):
    """An empty walk passes every other check, which is how ENG-3364 hid."""
    monkeypatch.setattr("cowork.server.checked_routes", lambda app: [])

    with pytest.raises(RuntimeError, match="found no routes"):
        create_app()
