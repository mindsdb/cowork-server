"""Bearer-token auth middleware for the Cowork server.

When COWORK_REQUIRE_AUTH is true the server validates every request (except
OPTIONS preflight and the /health endpoint) against a shared secret token
stored in ~/.cowork/.env as COWORK_AUTH_TOKEN.  If no token is set, one is
auto-generated at startup and written back to that file so a client started
from a terminal, or a desktop app that predates the launch hand-off, can read
it. A desktop app that hands the server its launch hand-off
(cowork.app_secret, ``COWORK_APP_SECRET_STDIN=2``) gives the token on stdin
instead: it stays in memory for that launch, the check is on whatever the
settings say, and create_app removes any copy from that file
(remove_auth_token). With COWORK_TRUST_IDENTITY_HEADERS on, or
COWORK_AUTH_TOKEN_FILE set, the token comes from the process environment or
the file COWORK_AUTH_TOKEN_FILE names alone, and create_app removes any copy
from that file too.

Defaults on in local/desktop tenancy (see AppSettings.require_auth) and stays
off in org mode, where it isn't supported at all — see create_app()'s
RuntimeError for why.
"""

from __future__ import annotations

import hmac
import logging
import os
import re
import secrets
import stat
import tempfile
from collections.abc import Collection
from pathlib import Path

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import JSONResponse
from starlette.types import ASGIApp

from cowork.common.private_project import PrivateFolderRefused, shown_from_home
from cowork.common.settings.app_settings import (
    get_app_settings,
    read_settings_text,
    settings_file_may_be_read,
    write_settings_file,
)

logger = logging.getLogger(__name__)

# Paths that are always accessible without a token (health probe + CORS preflight).
_EXEMPT_PATHS = frozenset({
    "/api/v1/health", "/api/v1/health/",
    "/api/v1/health/live",
    "/api/v1/health/ready",
})


class BearerTokenMiddleware(BaseHTTPMiddleware):
    """Reject requests that don't carry the correct bearer token.

    Registered in create_app() only when COWORK_REQUIRE_AUTH=true.
    """

    def __init__(self, app: ASGIApp, token: str, exempt_paths: Collection[str] = ()) -> None:
        super().__init__(app)
        self._token = token
        # Routes reachable without a bearer token in addition to /health — e.g.
        # external channel webhooks, which carry their own signature. create_app
        # passes a set it keeps filling while mounting routes; it finishes
        # before the first request, so a reference is enough.
        self._exempt_paths = exempt_paths

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint):
        # Let a CORS preflight through: the browser sends OPTIONS before the
        # real request and never includes an Authorization header. Only a
        # genuine one, carrying Origin and Access-Control-Request-Method
        # together, as TrustedHeaderMiddleware requires: an OPTIONS without
        # them is an ordinary request, and passing it here would let it name
        # a person in the identity headers with no token.
        if (
            request.method == "OPTIONS"
            and request.headers.get("origin")
            and request.headers.get("access-control-request-method")
        ):
            return await call_next(request)

        if request.url.path in _EXEMPT_PATHS or request.url.path in self._exempt_paths:
            return await call_next(request)

        auth = request.headers.get("Authorization", "")
        token = auth[7:] if auth.startswith("Bearer ") else ""
        # Constant-time compare so response timing can't leak the token.
        if not hmac.compare_digest(token, self._token):
            return JSONResponse({"detail": "Unauthorized"}, status_code=401)

        return await call_next(request)


def ensure_auth_token(env_path: Path) -> str:
    """Return the COWORK_AUTH_TOKEN from env_path, generating one if absent.

    If a new token is generated it is appended to env_path so both the server
    and the desktop app can read it from disk on the next cold start. A file
    the server may not read or change (_read_token) keeps the token out:
    it stays in memory for this start.
    """
    token = _read_token(env_path)
    if token:
        return token

    token = secrets.token_urlsafe(32)
    if _write_token(env_path, token):
        logger.info("auth: generated COWORK_AUTH_TOKEN and wrote to %s", env_path)
    return token


def sync_auth_token(env_path: Path, token: str) -> None:
    """Mirror the effective token into env_path when it isn't already there.

    The server may resolve COWORK_AUTH_TOKEN from a real environment variable
    or ~/.anton/.env, but the desktop app only reads ~/.cowork/.env — write the
    resolved value there so both sides validate against the same secret. A
    file the server may not read or change is left as it is, unread
    (_read_token, _write_token).
    """
    if token and _read_token(env_path) != token:
        _write_token(env_path, token)


def remove_auth_token(env_path: Path) -> bool:
    """Remove every COWORK_AUTH_TOKEN line from env_path, keeping the other
    lines as they are. Returns whether one was there.

    For a deployment whose token must not sit in cowork-home's .env, where an
    earlier start mirrored it (sync_auth_token). The kept lines go to a
    temporary file beside it, with the file's mode, flushed to disk and moved
    over it: a kill midway never leaves a torn .env, and a link or second
    name at env_path is replaced rather than written through.

    A file the server may not read or change (read_settings_text), such as
    one another account planted in the desktop's Cowork home while an older
    build left it open, is left as it is, unread, with the settings chain's
    warning. Rewriting it would make it the user's own file, which the chain
    would then read from the next start on. On the desktop the kept lines
    are written as every desktop write of the file is (write_settings_file):
    a new 0600 file renamed over the name, and none in a folder on a FUSE
    mount another account made, or one whose mount can't be checked, where
    the file is left as it is, with a warning (_warn_settings_not_written).
    """
    existing = read_settings_text(env_path)
    if existing is None:
        return False
    kept = _TOKEN_LINE_RE.sub("", existing)
    if kept == existing:
        return False
    if get_app_settings().protect_desktop_project_dirs:
        try:
            write_settings_file(env_path, text=kept)
        except PrivateFolderRefused as refused:
            _warn_settings_not_written(env_path, refused)
            return False
        logger.info("auth: removed COWORK_AUTH_TOKEN from %s", env_path)
        return True
    mode = stat.S_IMODE(env_path.stat().st_mode)
    handle = tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=env_path.parent, prefix=".env-", delete=False
    )
    temporary = Path(handle.name)
    try:
        with handle:
            handle.write(kept)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.chmod(mode)
        os.replace(temporary, env_path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    logger.info("auth: removed COWORK_AUTH_TOKEN from %s", env_path)
    return True


# ── private helpers ────────────────────────────────────────────────────────

# `[ \t]*`, not `\s*`, which crosses a line break: an empty value would read
# the next line as the token, and a write would replace that line with it.
_TOKEN_RE = re.compile(r"^COWORK_AUTH_TOKEN[ \t]*=[ \t]*(.+)$", re.MULTILINE)
# The whole line, as python-dotenv reads it: optional indent and `export`, and
# the key bare or quoted, in any case. python-dotenv reads a single-quoted key,
# and the settings read the name in any case. The desktop app's filter of the
# same file (envForRenderer in cowork's src/main/server-auth.ts) drops the same
# spellings, a double-quoted key included.
_TOKEN_LINE_RE = re.compile(
    r"""^[ \t]*(?:export[ \t]+)?(['"]?)COWORK_AUTH_TOKEN\1[ \t]*=.*(?:\r?\n|\Z)""",
    re.MULTILINE | re.IGNORECASE,
)


def _read_token(env_path: Path) -> str:
    """Extract COWORK_AUTH_TOKEN from env_path; return '' if not found.

    Also '' for a file the server may not read (read_settings_text), as
    remove_auth_token leaves one.
    """
    text = read_settings_text(env_path)
    if text is None:
        return ""
    m = _TOKEN_RE.search(text)
    return m.group(1).strip().strip('"').strip("'") if m else ""


def _write_token(env_path: Path, token: str) -> bool:
    """Append COWORK_AUTH_TOKEN=<token> to env_path (creating the file if needed). Returns whether it did.

    A file the server may not read or change (settings_file_may_be_read) is
    left as it is, with the settings chain's warning, and the token isn't
    written: another account could read it there. Nor is it written in a
    folder on a FUSE mount another account made, or one whose mount can't
    be checked, whatever that account's program answers for the file
    (write_settings_file): the file is left as it is, with a warning
    (_warn_settings_not_written).
    """
    if not settings_file_may_be_read(env_path):
        return False
    env_path.parent.mkdir(parents=True, exist_ok=True)
    existing = read_settings_text(env_path) or ""

    if _TOKEN_RE.search(existing):
        # Replace the existing line instead of duplicating it.
        new_text = _TOKEN_RE.sub(f"COWORK_AUTH_TOKEN={token}", existing)
    else:
        sep = "\n" if existing and not existing.endswith("\n") else ""
        new_text = existing + sep + f"COWORK_AUTH_TOKEN={token}\n"

    # A 0600 file. On the desktop a new one is renamed over the name, so a
    # link or a second name at .env is replaced, never written through; a
    # managed server's file is written in place, as before
    # (write_settings_file).
    try:
        write_settings_file(env_path, text=new_text)
    except PrivateFolderRefused as refused:
        _warn_settings_not_written(env_path, refused)
        return False
    return True


def _warn_settings_not_written(env_path: Path, refused: PrivateFolderRefused) -> None:
    """Log that the desktop left the settings file at ``env_path`` unwritten, with why (write_settings_file)."""
    logger.warning(
        "auth: left %s unwritten: %s",
        shown_from_home(env_path),
        refused,
        extra={"event": "settings_file_not_written", "reason": refused.reason},
    )
