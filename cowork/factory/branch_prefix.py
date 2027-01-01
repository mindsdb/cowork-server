"""The person's branch prefix, kept in the sidecar's user settings.

``None`` means the prefix was never filled, and ``""`` means the person
cleared it, so it is never filled again. The first read that finds ``None``
fills it once with the ``login`` GitHub's ``GET /user`` answers through the
person's first GitHub connection, never with the connection's stored
identity, which can be an email. A missing connection or a failed call leaves
it ``None`` for a later read to try again.
"""

import asyncio
import logging
import threading
from contextlib import closing

import httpx

from cowork.coding.integrations import DeveloperIntegrationService
from cowork.coding.workspace import WorkspaceError
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.db.units import run_db
from cowork.factory.branch_names import is_valid_prefix
from cowork.schemas.connectors import ConnectionSummaryResponse
from cowork.services.settings import unit_setting_service

logger = logging.getLogger(__name__)

PREFIX_SETTING = "factory_branch_prefix"
#: How long the fill waits for GitHub's answer.
GITHUB_TIMEOUT_SECONDS = 5.0

# Makes the fill's check and write one step against the prefix route's write.
_prefix_lock = threading.Lock()


def _read(session: ScopedSession) -> str | None:
    return unit_setting_service(session).get_setting(PREFIX_SETTING).value


def _write(session: ScopedSession, *, prefix: str) -> str:
    with _prefix_lock:
        unit_setting_service(session).upsert_setting(PREFIX_SETTING, prefix)
    return prefix


def _fill(session: ScopedSession, *, login: str) -> str | None:
    """Store ``login`` only while nothing is stored. Answers what is stored then."""
    service = unit_setting_service(session)
    with _prefix_lock:
        stored = service.get_setting(PREFIX_SETTING)
        if stored.is_set:
            return stored.value
        service.upsert_setting(PREFIX_SETTING, login)
    return login


def first_github_connection(connections: list[ConnectionSummaryResponse]) -> ConnectionSummaryResponse | None:
    """The earliest created GitHub connection, then by name, skipping one that needs a reconnect."""
    usable = [item for item in connections if item.engine == "github" and item.status != "needs_reconnect"]
    usable.sort(key=lambda item: (not item.created_at, item.created_at or "", item.name))
    return usable[0] if usable else None


def login_through(integrations: DeveloperIntegrationService, connection_name: str) -> str:
    """The ``login`` GitHub's ``GET /user`` answers through one account connection."""
    _, fields = integrations._account_connection("github", connection_name)
    api, token, _ = integrations._github_credentials(fields)
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
    payload = integrations._request("GET", f"{api}/user", headers=headers, timeout=GITHUB_TIMEOUT_SECONDS).json()
    login = payload.get("login") if isinstance(payload, dict) else None
    if not isinstance(login, str) or not login:
        raise WorkspaceError("GitHub answered no login for this connection")
    return login


def github_login() -> str | None:
    """The first GitHub connection's login, or None with no connection or no answer."""
    try:
        with closing(DeveloperIntegrationService(LOCAL_SCOPE)) as integrations:
            connection = first_github_connection(integrations.connections.list())
            if connection is None:
                return None
            login = login_through(integrations, connection.name)
    except (WorkspaceError, httpx.HTTPError, ValueError) as error:
        # No usable connection, no network, or an answer that isn't JSON: the
        # prefix stays unfilled and the next read tries again.
        logger.warning("Could not read the GitHub login for the branch prefix", extra={"error": type(error).__name__})
        return None
    return login if is_valid_prefix(login) else None


async def read_branch_prefix() -> str | None:
    """The stored prefix, filled once from GitHub when it was never filled."""
    stored = await run_db(_read, scope=LOCAL_SCOPE)
    if stored is not None:
        return stored
    login = await asyncio.to_thread(github_login)
    if login is None:
        return None
    return await run_db(lambda session: _fill(session, login=login), scope=LOCAL_SCOPE)


async def stored_branch_prefix() -> str | None:
    """The stored prefix, with no fill: a Start never waits on GitHub."""
    return await run_db(_read, scope=LOCAL_SCOPE)


async def save_branch_prefix(prefix: str) -> str:
    """Store a normalized prefix the caller has checked."""
    return await run_db(lambda session: _write(session, prefix=prefix), scope=LOCAL_SCOPE)
