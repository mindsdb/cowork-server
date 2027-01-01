import hashlib
import hmac
import os
import re
from importlib.metadata import version, PackageNotFoundError

from fastapi import APIRouter, Depends, Request

from cowork import app_secret
from cowork.api.v1.permissions import OpenByDesign, require
from cowork.code_sandbox import live_apps_on
from cowork.common.settings.app_settings import get_app_settings
from cowork.preview_host.listener import current_preview_listener
from cowork.common.settings.user_settings import (
    Provider,
    UserSettings,
    get_user_settings,
)
from cowork.realtime.availability import websocket_available

router = APIRouter()


def _preview_port() -> int | None:
    listener = current_preview_listener()
    return listener.port if listener is not None else None


def package_version(name: str) -> str | None:
    """The installed distribution ``name``'s version, or None when it isn't
    installed. ``/health`` reports cowork-server's and anton-agent's with it,
    and the Factory usage summary reads both the same way."""
    try:
        return version(name)
    except PackageNotFoundError:
        return None


# What anton returns when it cannot fingerprint the machine at all. Not a valid
# id: every such machine reports the same string, so it would join them together.
_AID_SENTINEL = "unknown"


def _anton_install_id() -> str:
    """anton's own analytics install id, so the desktop app can join its
    anonymous per-turn cost events to an identified user (ENG-1689).

    The app cannot compute this itself, which is the whole reason it is served
    here. It is a truncated SHA-256 of the machine's MAC, produced inside
    anton's Python process and — on desktop — never written to disk. ENG-440's
    `installation-id.ts` says so explicitly, and mints its own unrelated random
    id instead: *"that fingerprint is MAC-derived on desktop and only writes a
    file in the Docker fallback, so there's nothing for the Electron process to
    read."*

    Re-deriving it in Node was rejected: `uuid.getnode()` picks a MAC by
    Python's own platform probe order, which `os.networkInterfaces()` does not
    reproduce on a multi-NIC machine. That failure mode is silent — the join
    key looks present and matches nothing — so the value is read from the one
    process that already has it.

    Returns "" rather than raising. This is the readiness probe the desktop app
    polls before mounting the renderer; it must not fail because an analytics
    identifier could not be resolved.

    **The sentinel must not escape.** ``get_installation_id`` returns the
    literal string ``"unknown"`` when it cannot fingerprint the machine at all
    — a container with stripped networking whose fallback file is unwritable,
    or any exception from ``uuid.getnode()``. anton stamps that same
    ``"unknown"`` on its own events, so passing it through would produce a join
    key that *matches* across every unfingerprintable machine and silently
    merges them into one identity. That is ENG-713's over-merge outcome reached
    without an alias, and it is worse than no key at all because the value looks
    valid. Absent beats colliding.
    """
    try:
        from anton.analytics import get_installation_id

        aid = get_installation_id() or ""
        return "" if aid == _AID_SENTINEL else aid
    except Exception:  # pragma: no cover - defensive
        return ""


def _minds_runtime_credential_required(
    settings: UserSettings, *, org_mode: bool
) -> bool:
    """Whether a required desktop role can consume the runtime Minds JWT.

    Router-only MindsHub use stays out of the wake-up barrier because it is an
    optional fail-open probe. Org deployments mint per-turn credentials and do
    not consume the desktop's in-memory hand-over.
    """
    if org_mode:
        return False
    return Provider.MINDS_CLOUD in (
        settings.resolved_planning_provider,
        settings.resolved_coding_provider,
    )


#: A nonce the app may send: hex, 16 to 64 bytes. Anything else gets no
#: proof rather than an error, since every client polls this before it can
#: do anything else.
_NONCE = re.compile(r"[0-9a-f]{32,128}")


def health_proof(*, key: str, nonce: str | None, port: int | None) -> str | None:
    """The proof /health gives the desktop app that it is the server the app
    spawned: HMAC-SHA256, keyed by the per-install proof key the app passed at
    spawn, of the app's nonce and the port the request arrived on, in hex.

    The owner token /health echoes says only whose server this claims to be,
    and any local caller can read it and replay it from a listener of its own.
    That listener can't compute this without the key. Naming the port binds
    the proof to the listener the app asked: a listener on the app's port that
    relays the nonce to the app's real server on another port gets a proof
    for that other port. None without a key, a nonce or a port."""
    if not key or nonce is None or port is None or not _NONCE.fullmatch(nonce):
        return None
    return hmac.new(key.encode(), f"cowork-health-proof:{port}:{nonce}".encode(), hashlib.sha256).hexdigest()


# Health endpoint — the Electron app and dev-web.mjs probe this
# to know when the server is ready before mounting the renderer.
# The cowork frontend also reads config_ready / config_error from
# this response to gate the home view input box.
#
# `owner` echoes the per-install token the desktop app passed via
# COWORK_SERVER_OWNER. The app adopts an already-running server only when
# this matches its own token, so one OS user's app can't drive another
# user's sidecar on a shared loopback port (ENG-439). Empty when unset.
#
# `proof` (health_proof) answers a `nonce` the app sends, so the app can
# check the server it spawned is the one answering. The owner echo stays for
# apps that predate the proof.
#
# `app_secret_proof` (cowork.app_secret.proof) answers the
# X-Cowork-App-Challenge header while this server holds the app secret the
# launch handed it. `server_pid` and `app_secret_pid_proof`
# (cowork.app_secret.pid_proof) come with it, so the app can require that the
# only listener on its port is the process that proved the secret.
#
# OpenByDesign, standalone reason: this is the pre-auth readiness probe every
# client polls before it can authenticate at all, so it has to answer with no
# credential of any kind. Not "the middleware exempts it" — that the middleware
# also lists it in _EXEMPT_PATHS follows from this, rather than justifying it.
@router.get("/", response_model=dict, dependencies=[Depends(require(OpenByDesign))])
def health_probe(request: Request, nonce: str | None = None) -> dict:
    server = request.scope.get("server")
    proof = health_proof(
        key=get_app_settings().health_proof_key.get_secret_value(),
        nonce=nonce,
        port=server[1] if server else None,
    )
    body = {**health(), "proof": proof}
    challenge = request.headers.get(app_secret.CHALLENGE_HEADER)
    secret_proof = app_secret.proof(challenge)
    if secret_proof is not None:
        body["app_secret_proof"] = secret_proof
        body["server_pid"] = os.getpid()
        body["app_secret_pid_proof"] = app_secret.pid_proof(challenge)
        # Beside the proof, so the app believes it only from the server that
        # holds its secret: only that server keeps custom MCP settings in memory.
        body["custom_mcp"] = 1
    return body


def _computer_tool_available() -> bool:
    """Whether the installed anton has the computer tool (ENG-5748)."""
    from cowork.services.computer import computer_config_class

    return computer_config_class() is not None


def health() -> dict:
    """/health's body, apart from the proof."""
    settings = get_user_settings()
    # Read once: `org_mode` and the `aid` gate are the same decision, and two
    # separate reads could in principle disagree within one response.
    app_settings = get_app_settings()
    _org_mode = app_settings.tenancy_mode == "org"
    # Present only while this server holds the desktop app's secret: the app
    # then sends it on the routes that need it and pushes MCP tokens to memory.
    # 2 while it holds the whole launch hand-off (cowork.app_secret), 1 for
    # the app secret alone.
    held = app_secret.held_protocol()
    protocol = {"app_secret_protocol": held} if held is not None else {}
    return {
        "status": "ok",
        # Runtime feature handshake for desktop clients. A healthy HTTP server
        # is not necessarily the server this UI was built for: during feature
        # development an older published sidecar can still answer /health while
        # returning 404 for every Code Mode route. Keep this list additive so a
        # client can require the capability it needs before adopting a sidecar.
        # STDIN_WATCH_CAPABILITY: the launch hand-off's pipe leaves
        # descriptor 0 and is watched (cowork.app_secret), so a desktop can
        # keep it open without the server's children inheriting it.
        # computer_control: PUT/DELETE /runtime-credential/computer,
        # GET /computer/status, `computer: true` on /responses and voice
        # mode "computer" (ENG-5748); listed only with an anton that has
        # the computer tool.
        # websocket: the realtime WebSocket at /api/v1/ws and its ticket
        # route; off with COWORK_WS_ENABLED=false or a launch without the
        # hand-off.
        "capabilities": [
            "coding", "pending-credential-clear", "health-proof",
            app_secret.STDIN_WATCH_CAPABILITY, app_secret.CONNECTOR_SECRETS_CAPABILITY,
            *(["computer_control"] if _computer_tool_available() else []),
            *(["websocket"] if websocket_available() else []),
        ],
        # The desktop preview listener's port while it runs, else None: the
        # app frames artifact previews there (cowork/preview_host).
        "preview_port": _preview_port(),
        "anton_available": True,
        "mode": "anton",
        "server_version": package_version("cowork-server"),
        "anton_version": package_version("anton-agent"),
        "owner": get_app_settings().owner,
        # Provider config is org-owned (admin-only writes) in org mode, so the
        # client must not finalize onboarding by writing it. `config_ready` can't
        # express this: it says the deployment can run, not who may configure it.
        "org_mode": _org_mode,
        # Whether full-stack apps run as live apps in app slots outside this
        # server (cowork.code_sandbox.live_apps_on): the client then offers
        # sharing and duplicating them.
        "live_apps": live_apps_on(),
        # Whether this deployment serves draft previews on the draft host
        # through signed links (cowork/draft_host). The web client reads it at
        # boot and then opens an HTML draft by link instead of through srcdoc.
        "draft_links": get_app_settings().draft_links_enabled(),
        # Whether the Share panel offers "Public website" (MindsHub mode only).
        "artifact_websites": get_app_settings().artifact_websites_offered(),
        # Whether the agent works on docs here: always on the desktop; in org
        # mode only with remote docs and ask_user both on, because doc tools
        # answer the pod on the stdin only an interactive turn keeps open.
        "docs_enabled": (not _org_mode) or app_settings.remote_docs_available(),
        "minds_runtime_credential_required": _minds_runtime_credential_required(
            settings, org_mode=_org_mode
        ),
        # anton's analytics install id, desktop only (ENG-1689). Empty in org
        # mode deliberately: there the id fingerprints the SERVER, identical for
        # every user of the deployment, so publishing it would answer no
        # question and would expose one host's fingerprint to all of them. It is
        # also useless for the join it exists for — web turns execute in a
        # scratchpad pod, so the machine that ran the turn is not this one.
        "aid": "" if _org_mode else _anton_install_id(),
        **settings.config_status,
        **protocol,
    }


# OpenByDesign, standalone reason: the kubelet sends this one with no identity
# headers and has nowhere to get any, so a route that demanded a credential
# would answer 401 to every probe and get the pod killed.
@router.get("/live", response_model=dict, dependencies=[Depends(require(OpenByDesign))])
async def live() -> dict:
    """Liveness only: the process answers. No database, no filesystem, no settings —
    a probe that can fail for an external reason turns a dependency outage into a pod kill.

    `async def`, not `def`: a sync endpoint runs through Starlette's threadpool,
    the same pool `run_in_threadpool` feeds artifact scans into, so a sync
    `live()` would queue behind a saturated pool instead of answering directly.
    """
    return {"status": "ok"}


# OpenByDesign, standalone reason: the kubelet's readiness probe sends no
# identity headers either, like the liveness probe above.
@router.get("/ready", response_model=dict, dependencies=[Depends(require(OpenByDesign))])
async def ready() -> dict:
    """Readiness for the kubelet: the event loop answers, so this pod can take
    requests. No database, no file store, no settings, for the reason `live`
    has none: a full pool or a slow file store would fail readiness on every
    replica at once, and nginx would then answer 503 for the whole service.
    A request that needs the database or the file store is refused on its own
    (DatabaseBusy, FilesystemBusy) instead.

    `/api/v1/health/` stays what the desktop and the web client poll for the
    server's configuration.
    """
    return {"status": "ok"}
