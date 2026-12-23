"""Which pages may open the realtime WebSocket.

CORS does not apply to WebSockets, so the server checks Origin itself. The
check stops cross-site pages in a browser: a page cannot change Origin or
Host, and "Origin names the Host" covers hosts no setting names (PR
environments). It is not a defence against DNS rebinding or a sandboxed page
(which sends "null"): on the desktop the guard is the ticket, which needs the
bearer and the window proof.
"""
from __future__ import annotations

from urllib.parse import urlsplit

from cowork import app_secret
from cowork.common.settings.app_settings import get_app_settings

# What Chromium may send from the desktop shell, which loads from file://.
# Only while a desktop hand-off is held: there the ticket needs the window
# proof, which preview frames never get.
DESKTOP_PAGE_ORIGINS = frozenset({"file://", "null"})


def _origin_of(url: str) -> str:
    parts = urlsplit(url.strip())
    if parts.scheme not in ("http", "https") or not parts.netloc:
        return ""
    return f"{parts.scheme}://{parts.netloc}".lower()


def _named_origins() -> set[str]:
    settings = get_app_settings()
    named = {_origin_of(origin) for origin in settings.allowed_origins}
    # COWORK_WEB_ORIGIN: the page the web SPA is served from in the cloud.
    named |= {_origin_of(settings.web_origin), _origin_of(settings.public_base_url)}
    named.discard("")
    if app_secret.held_handoff() is not None:
        named |= DESKTOP_PAGE_ORIGINS
    return named


def origin_allowed(origin: str | None, host: str | None) -> bool:
    if not origin:
        return False
    given = origin.strip().lower()
    # "file://" ends in a slash that is part of it; other origins may carry a stray one.
    if given not in DESKTOP_PAGE_ORIGINS:
        given = given.rstrip("/")
    if given in _named_origins():
        return True
    parts = urlsplit(given)
    return bool(host) and parts.scheme in ("http", "https") and parts.netloc == host.strip().lower()
