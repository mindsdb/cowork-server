"""Who a Factory request acts for, in cowork-server's org mode.

The desktop's Factory has one person and one organization per database, so its
code asks nobody. In org mode one database holds every organization, and the
gate (``cowork.factory.cloud.FactoryCaller``) binds the caller for the rest of
the request (``bind_caller``), in context variables. A thread started with
``asyncio.to_thread`` or by FastAPI carries it. A bare ``threading.Thread``, a
``ThreadPoolExecutor`` and ``loop.run_in_executor`` don't, so work on one of
those runs through ``contextvars.copy_context().run``.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from cowork.common.settings.app_settings import get_app_settings
from cowork.common.settings.user_settings import bind_settings_scope, use_settings_scope
from cowork.db.scoped import LOCAL_SCOPE, MissingTenantScopeError, TenantScope

logger = logging.getLogger(__name__)

#: The caller of an org-mode request the gate let into the Factory. A chat's turn binds a settings scope too, and it
#: isn't the Factory's.
_caller: ContextVar[TenantScope | None] = ContextVar("factory_caller", default=None)


def in_org_mode() -> bool:
    return get_app_settings().tenancy_mode == "org"


def bind_caller(scope: TenantScope) -> None:
    """Let the rest of the request work in the Factory for ``scope``'s person and organization, whose settings it
    reads too. Call it from a coroutine dependency, since a plain one's context is lost."""
    _caller.set(scope)
    bind_settings_scope(scope)


@contextmanager
def working_as(scope: TenantScope) -> Iterator[None]:
    """``bind_caller`` for the block alone, for a task of the server's own that no request started."""
    token = _caller.set(scope)
    try:
        with use_settings_scope(scope):
            yield
    finally:
        _caller.reset(token)


def bound_caller() -> TenantScope | None:
    """The caller the gate let into the Factory in org mode, or the one a task of the server's own works as. None on
    the desktop, and in org mode anywhere else, such as in a chat's turn."""
    return _caller.get()


def caller_scope() -> TenantScope:
    """The scope Factory code reads cowork's own tables under, such as
    ``projects`` and ``settings``: the caller's in org mode, and LOCAL_SCOPE on
    the desktop. The policies on the Factory's tables don't cover cowork's."""
    if not in_org_mode():
        return LOCAL_SCOPE
    scope = bound_caller()
    if scope is None or not scope.org_id or not scope.user_id:
        raise MissingTenantScopeError("the Factory ran in org mode with no caller")
    return scope


def organization_id() -> str:
    """The organization a transaction on PostgreSQL works for: the caller's
    that the gate let into the Factory (``bound_caller``). A chat's turn has
    an organization too, but nobody asked there whether the Factory serves it.

    With none it raises, since the policies would answer a read with no rows
    and a delete with success."""
    scope = bound_caller()
    if scope is None or not scope.org_mode or not scope.org_id:
        raise no_organization()
    return scope.org_id


def person_id() -> str | None:
    """The person a transaction on PostgreSQL works for, whose own settings it reads and writes
    (``organization_schema.PERSON_TABLES``). None for a task of the server's own, which works for an organization
    alone."""
    scope = bound_caller()
    return scope.user_id if scope is not None else None


def no_organization() -> MissingTenantScopeError:
    """The error for work on the Factory's rows that names no organization.
    It is logged here, since many callers catch every exception to keep a side
    task from failing its request."""
    logger.error(
        "A Factory transaction has no organization",
        extra={"event": "factory_organization_missing"},
        stack_info=True,
    )
    return MissingTenantScopeError("a Factory transaction on PostgreSQL has no organization")
