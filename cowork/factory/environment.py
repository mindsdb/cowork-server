"""The Factory desktop's launch variables the sidecar reads, and the route dependency that needs its signed-in
owner."""

from __future__ import annotations

import os

from fastapi import HTTPException, Request

from cowork.common.launch_environment import launch_value
from cowork.factory.contract import (
    FACTORY_ASSERTION_REQUIRED, PROCESS_QUARANTINE_BUCKET_ENV, SIGNED_IN_ACCOUNT_REQUIRED,
)

# Desktop main sets this from the account whose organization store it opens.
FACTORY_OWNER_USER_ID_VAR = "COWORK_FACTORY_OWNER_USER_ID"


def factory_owner_user_id() -> str | None:
    """The person the Factory works for: the account desktop main opened the window for, or in org mode the caller of
    a Factory request. None with neither, as in a hosted chat's turn."""
    # Here, not at the top: cowork.cli imports this module before it installs the system's certificates, and this
    # import reads the settings, which must come after.
    from cowork.factory.caller import bound_caller, in_org_mode

    if in_org_mode():
        caller = bound_caller()
        return caller.user_id if caller is not None else None
    return factory_desktop_owner() or None


def require_factory_owner() -> str:
    """A route dependency for a read that acts for the signed-in account: its user id. Answers 401
    ``signed_in_account_required`` when the window has no signed-in account or the sidecar runs outside the Factory
    desktop. A write takes ``cowork.factory.start_routes.start_owner``, which also checks the window. The Library's
    ``signed_in_owner`` is another check, which reads the window's signed-in header."""
    owner = factory_owner_user_id()
    if owner is None:
        raise HTTPException(status_code=401, detail="signed_in_account_required")
    return owner


def require_signed_in_owner(*, request: Request, signed_in: str | None) -> str:
    """The owner for a route in ``FACTORY_SIGNED_IN_ROUTES``, where ``signed_in`` is the request's
    ``FACTORY_SIGNED_IN_HEADER``. Answers 401 ``SIGNED_IN_ACCOUNT_REQUIRED`` when the sidecar holds no owner, whatever
    the header says, and 401 ``FACTORY_ASSERTION_REQUIRED`` when it holds one and the header isn't 1: desktop main
    didn't mark the request as the owner's. The request log names each reason, so a request desktop main didn't mark
    never reads as a signed-out window."""
    owner = factory_owner_user_id()
    if owner is None:
        request.state._request_log_reason = SIGNED_IN_ACCOUNT_REQUIRED
        raise HTTPException(status_code=401, detail=SIGNED_IN_ACCOUNT_REQUIRED)
    if signed_in != "1":
        request.state._request_log_reason = FACTORY_ASSERTION_REQUIRED
        raise HTTPException(status_code=401, detail=FACTORY_ASSERTION_REQUIRED)
    return owner


def factory_desktop_owner() -> str | None:
    """None outside the Factory desktop, an empty string when its window is signed out."""
    owner = launch_value(FACTORY_OWNER_USER_ID_VAR)
    return owner.strip() if owner is not None else None


def process_quarantine_bucket() -> str | None:
    """The folder name of the quarantine bucket the desktop process that spawned this sidecar makes, which that
    process can serve again (``PROCESS_QUARANTINE_BUCKET_ENV``). None when the variable is unset or empty, or holds
    anything but one folder name. ``.`` and ``..`` pass, since ``basename`` leaves them as they are; that is harmless,
    since each caller compares the value with the name of a folder ``iterdir`` listed, and ``iterdir`` never lists
    ``.`` or ``..``."""
    value = launch_value(PROCESS_QUARANTINE_BUCKET_ENV) or None
    # A bucket's folder name is one name, which ``basename`` never changes, and each caller compares the value with a
    # folder's name, which a value it would change never equals, so None answers the same. It is here because Snyk
    # counts a returned path leaf as a sanitizer.
    name = os.path.basename(value) if value else None
    return name if name == value else None
