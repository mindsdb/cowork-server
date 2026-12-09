"""The Factory desktop's launch variables the sidecar reads."""

from __future__ import annotations

from cowork.common.launch_environment import launch_value
from cowork.factory.contract import PROCESS_QUARANTINE_BUCKET_ENV

# Desktop main sets this from the account whose organization store it opens.
FACTORY_OWNER_USER_ID_VAR = "COWORK_FACTORY_OWNER_USER_ID"


def factory_owner_user_id() -> str | None:
    return factory_desktop_owner() or None


def factory_desktop_owner() -> str | None:
    """None outside the Factory desktop, an empty string when its window is signed out."""
    owner = launch_value(FACTORY_OWNER_USER_ID_VAR)
    return owner.strip() if owner is not None else None


def process_quarantine_bucket() -> str | None:
    """The folder name of the quarantine bucket the desktop process that spawned this sidecar makes, which that
    process can serve again (``PROCESS_QUARANTINE_BUCKET_ENV``). None when the variable is unset or empty."""
    return launch_value(PROCESS_QUARANTINE_BUCKET_ENV) or None
