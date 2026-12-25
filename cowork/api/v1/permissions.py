"""The permission front door: every cowork-server route declares who may
call it here (ENG-2094).

Ported from mindshub_inference's front door (ENG-1564, minds/api/v1/permissions.py).

**Each class names the credential the route actually takes.** That is the one
rule the vocabulary is built on, and it is why there are this many classes rather
than "open" and "closed":

===========================  =====================================================
``OpenByDesign``             no credential at all. Pinned route by route in
                             tests/test_open_by_design_pin.py.
``DesktopOnly``              refused in org mode (``require_local_tenancy``)
``LoopbackDesktopOnly``      the caller's network position (``require_local``),
                             and refused in org mode
``FactoryCaller``            the caller's network position on the desktop, and in
                             org mode a verified ``Principal`` whose organization
                             the Factory serves, on a route it opens by name;
                             any other org-mode call answers 404
                             (cowork/factory/cloud.py)
``SingleUserOnly``           refused wherever a scope can be one of many people
                             (``require_single_user``)
``PlatformSignature``        the calling platform's HMAC over the body
``TeamsProxySignature``      the recording proxy's HMAC over method, target,
                             timestamp and body (services/connectors/teams/bot.py)
``Authenticated``            a verified ``Principal``
``AuthenticatedInOrgMode``   a verified ``Principal``, in org mode only
``AuthenticatedOrgAdmin``    ... and org-admin standing
``TurnKey``                  a live web turn's key this server recorded
``WindowProof``              the launch hand-off's window proof in
                             ``X-Cowork-Window-Proof``, beside a route's own
                             class; a no-op without a hand-off. Pinned route
                             by route in tests/test_window_proof_pin.py.
``WebSocketTicket``          a single-use ticket from POST /api/v1/ws/tickets, on
                             the realtime WebSocket only; accepts, then refuses
                             with close code 4403
===========================  =====================================================

An earlier draft had one open marker covering all five non-identity cases, and
152 of 284 method-routes carried it. Nothing that does this for real collapses
them: Istio splits ``ipBlocks`` from ``requestPrincipals`` from ``principals``,
Envoy splits an empty ``requires`` from ``allow_missing``, OpenAPI gives mTLS
its own scheme type, and inference's own port has ``HeaderIdentity`` and
``SignedTokenIdentity`` beside its open marker. The name is the thing a reader
checks the code against, so a name that says "open" for a route guarded by
loopback cannot be checked at all.

**Inheritance is safe for every class except ``OpenByDesign``.** A route added
to a router that declares one of the restrictive classes inherits a check that
refuses. A route added to a router that declares ``OpenByDesign`` inherits a
marker that permits, and the walker cannot tell that apart from a deliberate
declaration — which is the hazard ASP.NET Core publishes a warning about for
controller-level ``[AllowAnonymous]``. The pin is what covers it.

ENG-2094's AC1 wants each route's declaration to be a capability, an FGA
relation, or an explicit public marker with a reason. Bare identity is none of
those three; it is what a route gets before its real capability check exists,
not a resting place. A capability check against auth's now-live entitlements
(``GET /v1/entitlements/me/``, ENG-2088) is what those 132 routes need next.

``require(permission)`` turns a ``Permission`` class into a FastAPI dependency
a route declares directly, e.g. ``principal: Principal = Depends(require(Authenticated))``,
instead of a route registering into a separate path-keyed table. Pass the
class itself, not an instance: neither check takes any config, and a class is
already a stable, hashable object (the same one on every import), so
``require`` can be plain ``lru_cache``d and every ``require(Authenticated)``
call anywhere returns the identical dependency function — that's what lets
FastAPI's own per-request dependency cache collapse repeats.
"""

from __future__ import annotations

import inspect
import logging
from functools import cache
from typing import Protocol

from fastapi import Depends, HTTPException, Query, Request, WebSocket, WebSocketException, status

from cowork import app_secret
from cowork.api.v1.endpoints.guards import require_local, require_local_tenancy, require_single_user
from cowork.common.settings.app_settings import get_app_settings
from cowork.principal import Principal, can_manage_org, get_principal
from cowork.realtime.availability import websocket_available
from cowork.realtime.origins import origin_allowed
from cowork.realtime.tickets import TicketClaims, TicketStoreUnavailable, get_ticket_store

_log = logging.getLogger(__name__)


class Permission(Protocol):
    """Something a route can pass to ``require(...)``."""

    async def check(self, request: Request) -> object:
        """Raise ``HTTPException`` to deny. Return the resolved identity to
        allow, or ``None`` where the credential is not an identity."""
        ...


class OpenByDesign:
    """No identity required — and that has to be true on its own, not
    because some other layer in front of the route happens to check it.

    The odd name in this file, on purpose. Every other class here is named
    after the credential the route takes: ``LoopbackDesktopOnly`` is a
    network position, and desktop only; ``PlatformSignature`` is an HMAC;
    ``Authenticated`` is a ``Principal``. The absence of a credential has
    no name, so this one is named after the assertion instead: that the
    route is open because someone decided it, not because a line went
    missing. That is also the whole job: this class checks nothing and
    refuses nobody, it exists only to be distinguishable from a route
    nobody declared.

    Keep the name in step with auth, which exported it first (ENG-1563) and
    pins its own open set under it. ENG-2094's premise is one vocabulary
    across the four services, and a fourth service renaming it unilaterally
    is how that stops being true.

    Each use site needs a one-line reason that stands without reference to
    ``TrustedHeaderMiddleware`` (cowork/principal.py) or any other layer: a
    health probe infra must reach with zero auth, a webhook verified by its
    own signature, a route whose real credential is a token in the URL
    rather than a principal. "the middleware already checks this" is not a
    valid reason. That was this class's original criterion, and it
    misclassified routes that merely lacked their own check yet: the
    middleware only guarantees identity when ``identity_enforce ==
    "enforce"``, so justifying ``OpenByDesign`` that way describes a fact
    about a *different component's* current configuration, not anything
    true about the route itself. If the route would be a problem the moment
    the middleware were removed or misconfigured, it is not
    ``OpenByDesign`` — it needs ``Authenticated``/``AuthenticatedInOrgMode``
    or a capability check instead.

    Declaring this — rather than leaving a route with no permission
    dependency at all — is what lets the route walker tell "open on purpose"
    apart from "open because someone forgot the line"; both look identical at
    runtime without it.

    If the answer is "loopback", "desktop-only" or "the platform signed it",
    the class for that is ``LoopbackDesktopOnly`` / ``DesktopOnly`` /
    ``PlatformSignature``, not this. This one means no credential at all, and
    every route that carries it is pinned with its reason in
    tests/test_open_by_design_pin.py — declare it here and the build stays red
    until the reason is written down.

    Never declare it on a router. Route-level dependencies are ADDED to
    router-level ones rather than replacing them, so a router carrying this
    hands the marker to every route added later, and the author never chose
    it.
    """

    async def check(self, request: Request) -> None:
        return None


class DesktopOnly:
    """Refused outright in org mode; desktop is the only place it runs.

    ``require_local_tenancy`` 403s the route whenever
    ``tenancy_mode == "org"``, so there is no multi-tenant identity concept to
    check — not because the route is public, but because the deployment it
    would be public in cannot reach it.
    """

    async def check(self, request: Request, _desktop: None = Depends(require_local_tenancy)) -> None:
        return None


class SingleUserOnly:
    """Refused in org mode and on a deployment that trusts identity headers.

    ``require_single_user`` 403s the route wherever ``tenant_scope_required()``
    holds, so it runs only on one person's own install, where the caller is
    that person.
    """

    async def check(self, request: Request, _single: None = Depends(require_single_user)) -> None:
        return None


class LoopbackDesktopOnly:
    """The credential is the caller's network position, and only on desktop.

    ``require_local`` (endpoints/guards.py) is the first check: a loopback
    peer that landed on a loopback socket, a loopback ``Host`` (DNS
    rebinding), and an ``Origin`` in ``allowed_origins`` (CSRF). For a route
    only the desktop sidecar, its renderer, or the Electron main process ever
    calls. ``require_local_tenancy`` then refuses the route in org mode,
    because loopback inside a hosted pod says nothing about which member is
    calling: a ``kubectl port-forward`` or any process in the pod lands there.
    There is deliberately no loopback-only class without the org refusal.

    Loopback first: a non-loopback caller is told "local requests only"
    whatever the tenancy mode, and only a loopback caller reaches the
    org-mode refusal.

    Takes both guards as declared ``Depends(...)`` rather than calling them,
    for the same reason ``Authenticated`` declares ``get_principal``: a bare
    call inside ``check`` is invisible to FastAPI, so a test's
    ``app.dependency_overrides[require_local]`` would stop reaching it.

    Not a subclass of ``DesktopOnly``: ``require()`` copies one class's
    ``check`` signature, so composing by inheritance would mean re-declaring
    both sub-dependencies here anyway, and a flat signature is what a reader
    can check the order against.

    Safe to declare on a router, which is the point. A route added to a router
    carrying this inherits a check that REFUSES; a route added to one carrying
    ``OpenByDesign`` inherits a marker that permits. Inheriting a restrictive
    default is deny-by-default; inheriting a permissive one is the hazard
    ASP.NET Core publishes a warning about, where a controller-level
    ``[AllowAnonymous]`` silently beats an action-level ``[Authorize]``.
    """

    async def check(
        self,
        request: Request,
        _local: None = Depends(require_local),
        _desktop: None = Depends(require_local_tenancy),
    ) -> None:
        return None


class PlatformSignature:
    """The credential is the calling platform's own signature over the body.

    Slack, Discord, Telegram and WhatsApp sign their webhooks with a secret
    this deployment stored when the channel was configured, and
    ``bridge.verify_signature`` (cowork/channels/webhooks.py) rejects an
    unsigned or mis-signed request with 401. There is no Cowork principal in
    the flow by construction: the caller is a platform, not a person.

    A marker, not a check — the verification is in the handler, because it
    needs the raw body and the org the payload routes to, neither of which a
    dependency has. What the name buys over ``OpenByDesign`` is the reader
    knowing a credential exists at all, which is the distinction Envoy draws
    between an empty ``requires`` and ``allow_missing``, and the one
    mindshub_inference draws with ``SignedTokenIdentity``.
    """

    async def check(self, request: Request) -> None:
        return None


class Authenticated:
    """A verified ``Principal`` is required; no further check.

    401s when the caller has no principal — no identity headers in org
    enforce mode, or audit/local mode where none was ever built. Use this
    for a route that is inherently a multi-tenant concept (e.g. the
    organization-switch capability) rather than one shared with desktop's
    single-user local mode, which never has a principal to check.

    Takes ``principal`` as a declared ``Depends(get_principal)`` rather than
    calling that function directly on ``request``: a subclass overriding
    ``check`` for its own reason (see ``NoStoreAuthenticated``) still gets
    ``principal`` resolved through FastAPI's own dependency graph, which is
    what lets a test's ``app.dependency_overrides[get_principal]`` reach it —
    a bare function call bypasses that entirely.
    """

    async def check(self, request: Request, principal: Principal | None = Depends(get_principal)) -> Principal:
        if principal is None:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Unauthorized")
        return principal


class AuthenticatedInOrgMode(Authenticated):
    """``Authenticated`` in org mode; a no-op in local mode.

    Reads ``get_app_settings().tenancy_mode`` directly rather than depending
    on ``get_tenant_scope``: several tests build a minimal app around one
    router and override ``get_tenant_scope`` to ``None`` for concerns that
    have nothing to do with tenancy (e.g. ``tests/test_coding_service.py``),
    which would crash this check on ``None.org_mode`` if it shared that
    dependency.

    Enforces on ``tenancy_mode`` alone and deliberately does NOT read
    ``identity_enforce``. That flag is ``TrustedHeaderMiddleware``'s rollout
    lever, and an authorization layer that softens because the identity layer
    below it is in audit mode has no lever of its own. Every system that ships
    both keeps them separate: Istio's ``PeerAuthentication: PERMISSIVE`` does
    not soften an ``AuthorizationPolicy``, and Envoy's ext_authz
    ``failure_mode_allow`` is a different switch from the RBAC filter's
    ``shadow_rules``.

    The consequence is real and worth stating: in org mode with
    ``identity_enforce=audit`` this is STRICTER than the middleware, so the
    audit rollback lever does not cover anything the front door refuses. No
    deployment runs that state (values-dev, values-staging and values-prod all
    pin ``enforce``), and ``create_app()`` warns at boot if one ever does. If a
    real cutover needs a shadow phase, the answer is a shadow mode on this
    layer — evaluate, record the denial it would have made, allow — not a
    second layer quietly reading the first one's flag.

    A floor, not a finish line: ENG-2094's AC1 wants a capability, an FGA
    relation, or a public marker — bare identity is none of those. Now that
    ENG-2088's entitlements are live (``GET /v1/entitlements/me/``), a route
    declared with this should eventually move to a real capability check;
    this is what a route gets before that check exists.
    """

    async def check(
        self, request: Request, principal: Principal | None = Depends(get_principal)
    ) -> Principal | None:
        if get_app_settings().tenancy_mode != "org":
            return None
        return await super().check(request, principal=principal)


class AuthenticatedOrgAdmin(AuthenticatedInOrgMode):
    """``AuthenticatedInOrgMode``, plus org-admin standing in org mode.

    Configuring a shared resource on behalf of the whole org (channels,
    org-scoped settings) is admin-owned; a no-op in local mode, same split as
    ``AuthenticatedInOrgMode``.

    Reads the forwarded roles, and that is the thing to fix next.
    ``can_manage_org`` asks whether ``"manage-organization"`` is in
    ``principal.roles``, which ``TrustedHeaderMiddleware`` parsed out of the
    ``X-User-Roles`` header. ENG-2094's AC3 names that header as the source a
    declared capability must never be checked against; auth's resolved answer
    (``org_role`` and ``permissions[]`` from ``GET /v1/entitlements/me/``) is.
    So this is a floor in the same sense ``AuthenticatedInOrgMode`` is, not a
    capability check. It is written this way because it replaces
    ``channels.py``'s own ``_require_org_admin``, which asked the same
    question of the same header on the same six routes — moving that into the
    vocabulary changes nothing about who is admitted, and swapping the source
    is its own slice.
    """

    async def check(
        self, request: Request, principal: Principal | None = Depends(get_principal)
    ) -> Principal | None:
        principal = await super().check(request, principal=principal)
        if get_app_settings().tenancy_mode == "org" and not can_manage_org(principal):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="requires an org admin")
        return principal


class TurnKey:
    """The credential is a web turn's key: one this server minted for a turn
    it queued, and recorded because that turn's browser asks the
    organization's own decision model through this server
    (cowork.services.decisions_proxy). The check returns whom the key was
    minted for (``TurnHolder``): the route acts for that organization and
    person, never for anyone the request names.

    401 for no bearer, or one that is not a recorded key that still lives (a
    person's API key or sign-in, another turn's key, a key whose turn ended).
    403 when the request also carries a verified identity (behind the MindsHub
    gateway) that names another organization or person than the key. 404 off
    the remote turn queue, where no turn runs in a pod and nothing is ever
    recorded; 503 when the record can't be read.
    """

    async def check(
        self, request: Request, principal: Principal | None = Depends(get_principal)
    ) -> object:
        from cowork.common.settings.app_settings import TurnQueueSettings
        from cowork.principal import caller_bearer
        from cowork.services import decisions_proxy
        from cowork.turnqueue.redis_client import get_redis

        if not TurnQueueSettings().is_remote:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not Found")
        bearer = caller_bearer(request)
        if not bearer:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Unauthorized")
        try:
            holder = await decisions_proxy.holder(get_redis(), bearer)
        except Exception as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Unavailable") from exc
        if holder is None:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Unauthorized")
        if principal is not None and (principal.org_id, principal.user_id) != (holder.org_id, holder.user_id):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Forbidden")
        return holder


class WindowProof:
    """The credential is the launch hand-off's window proof, which the caller
    sends in ``X-Cowork-Window-Proof`` (``app_secret.WINDOW_PROOF_HEADER``).

    The desktop app hands the server it starts a new window proof on stdin at
    every launch (``app_secret.read_handoff_from_stdin``). Two callers send
    it: Cowork's main window, on its main-frame ``fetch`` requests, and the
    desktop app's main process. The bearer token says a caller may use this
    server; the proof says the caller is the app itself. A route that
    approves an agent's action, reveals or writes a credential, or changes a
    gate on what the agent may do declares this, so a caller that holds the
    bearer token and nothing else, such as agent code on the same machine,
    can't call it. So does every Code mode route that takes a method other
    than GET, except the routes whose callers hold a credential of their own
    and never the proof (the inference proxies and the remote runtime's
    routes), which CODE_MODE_WRITES_WITHOUT_THE_PROOF in
    tests/test_window_proof_pin.py names. Every other route that takes a
    method other than GET and doesn't declare this says why there, in
    WRITES_WITHOUT_THE_PROOF, or is open by design.

    A route that creates, changes, deletes or stops the person's own work
    declares it too. These routes were exempt while agent code on this
    computer was the only bearer-only caller considered; a page in a desktop
    preview frame is the caller they now keep out.

    The check runs only while the server holds a launch hand-off
    (``app_secret.held_handoff()``), which only ``cowork-server`` started with
    ``COWORK_APP_SECRET_STDIN=2`` reads (``cowork.cli.main``). A server started
    from a terminal, one an older desktop app started with ``1``, and one
    ``uvicorn`` starts, as the MindsHub and self-hosted images do, hold none,
    and ``create_app`` refuses to start org tenancy with one. There the check
    is a no-op, and it has to be: the hosted web build sends no proof at all.

    A missing, empty or wrong value answers 403 with ``window_proof_required``
    as the body's ``detail`` and in the ``X-Cowork-Reason`` header, so a
    client can tell this refusal from the route's own 403s.
    ``app_secret.window_proof_matches`` compares the value in constant time.

    Declare it at the route, with ``Depends(require(WindowProof))`` in the
    route's ``dependencies``, after the class the route or its router
    declares. That class keeps saying who the route admits where no hand-off
    is held. A check the route adds beside it, such as the app secret, comes
    after it, so a caller holding the bearer token alone is told the proof is
    what it lacks. A route that is open by design where no hand-off is held, such
    as ``POST /settings/logout``, declares WindowProof alone, because
    ``route_walker.contradictory_routes`` refuses ``OpenByDesign`` beside
    another class, and tests/test_open_by_design_pin.py pins it with the open
    routes. WindowProof refuses, so a route that inherits it from a router
    inherits a closed door, but that door is closed to every caller except
    the app: a route added later for anyone else would stop working. Declare
    it on a router only when every route on that router needs the proof.
    Every route that declares it is pinned with its reason in
    tests/test_window_proof_pin.py.
    """

    REFUSAL = "window_proof_required"

    @classmethod
    def refusal(cls, *, request: Request) -> HTTPException:
        """Use the same response and log reason when a scoped credential is refused before routing."""
        request.state._request_log_reason = cls.REFUSAL
        return HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail=cls.REFUSAL, headers={"X-Cowork-Reason": cls.REFUSAL},
        )

    async def check(self, request: Request) -> None:
        if app_secret.held_handoff() is None:
            return None
        if not app_secret.window_proof_matches(given=request.headers.get(app_secret.WINDOW_PROOF_HEADER)):
            raise self.refusal(request=request)
        return None


class WebSocketTicket:
    """A single-use ticket from ``POST /api/v1/ws/tickets``, on the realtime
    WebSocket.

    Unlike every other class here, ``check`` accepts the connection before it
    checks anything. A refusal before ``accept()`` reaches the browser as an
    anonymous network failure (close 1006), so the client could not tell
    "stop" from "try again"; after ``accept()`` close code 4403 says stop. A
    refusal is still an exception, so a route cannot let a refused connection
    through by forgetting to look at a result. The route that declares this
    class must not call ``accept()`` itself.

    The ticket is the only identity here. The cloud ingress lets this path
    through without auth-url, so identity headers on the handshake can come
    from anyone and are never read.
    """

    async def check(self, websocket: WebSocket, ticket: str | None = Query(None)) -> TicketClaims:
        await websocket.accept()
        if not websocket_available():
            raise _refuse("websocket_off")
        if not origin_allowed(websocket.headers.get("origin"), websocket.headers.get("host")):
            # Both are public; they show which hop changed Host or Origin.
            raise _refuse(
                "origin_not_allowed",
                origin=(websocket.headers.get("origin") or "")[:200],
                host=(websocket.headers.get("host") or "")[:200],
            )
        if not ticket:
            raise _refuse("ticket_missing")
        try:
            claims = await get_ticket_store().take(ticket)
        except TicketStoreUnavailable:
            _log.warning(
                "realtime ticket store unavailable",
                extra={"event": "ws_refused", "reason": "ticket_store_unavailable"},
            )
            raise WebSocketException(code=status.WS_1011_INTERNAL_ERROR, reason="ticket_store_unavailable") from None
        if claims is None:
            raise _refuse("ticket_unknown")
        return claims


def _refuse(reason: str, **fields: str) -> WebSocketException:
    # request_logging does not see websocket scopes, and the route body does not run.
    # WARNING: every deployment runs LOG_LEVEL=WARNING.
    _log.warning("realtime connection refused", extra={"event": "ws_refused", "reason": reason, **fields})
    return WebSocketException(code=4403, reason=reason)


@cache
def require(permission_cls: type[Permission]):
    """Turn a ``Permission`` class into a FastAPI dependency.

    Stamps ``permission_cls`` onto the returned dependency so a route's
    declaration is visible by inspecting ``route.dependant.dependencies``
    directly — the CI walker needs a way to tell "this route called
    ``require(...)``" apart from an ordinary data dependency like
    ``Depends(get_principal)``, and this is the one place that can mark that
    without a second, hand-maintained table that could drift from what's
    actually wired.

    ``dependency``'s own ``__signature__`` is replaced with ``check``'s
    (minus ``self``): FastAPI decides what to resolve for a dependency by
    inspecting *that callable's* signature, not the ``Permission`` class
    behind it. Copying it now — even though ``OpenByDesign``/``Authenticated``
    only ever need ``request`` — is what lets a later ``Permission`` (a typed
    body model, a nested ``Depends(...)``) be resolved by FastAPI without
    this function changing.

    ``eval_str=True`` resolves those annotations against the class's OWN
    defining module. Without it the copied parameters carry bare strings
    under ``from __future__ import annotations``, and FastAPI then resolves
    them against ``dependency.__globals__`` — this module — so a
    ``Permission`` subclass living in an endpoint module gets a silent
    ``ForwardRef`` for any name this module does not import: the route
    registers, valid requests answer 422, and ``/openapi.json`` raises. An
    undefined name is now a ``NameError`` at import, which is the failure
    worth having.

    ``__qualname__`` is rewritten because it is the only handle tooling has
    on a closure: ``scripts/dump_routes.py`` reads it to build auth's
    endpoint-authorization map, and every declaration would otherwise
    read ``require.<locals>.dependency``.
    """
    permission = permission_cls()
    check_params = [
        p
        for name, p in inspect.signature(permission_cls.check, eval_str=True).parameters.items()
        if name != "self"
    ]

    async def dependency(**resolved):
        return await permission.check(**resolved)

    dependency.__signature__ = inspect.Signature(check_params)
    dependency.__name__ = dependency.__qualname__ = f"require({permission_cls.__name__})"
    dependency.permission_cls = permission_cls
    return dependency
