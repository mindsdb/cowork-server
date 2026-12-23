"""The hosts an artifact's pages may load from: anton builds and checks pages against them, and the draft host allows them."""

from __future__ import annotations

import copy
import inspect
import logging
from collections.abc import Callable

logger = logging.getLogger(__name__)

JSDELIVR = "cdn.jsdelivr.net"

# anton's wire shape (anton.core.artifacts.preview_policy). Widening it also needs the
# Cloudflare worker's CONNECT_SRC changed in the same release: on the web its CSP replaces ours.
_PREVIEW_POLICY = {
    "version": 1,
    "static": {"script_hosts": [JSDELIVR], "connect_hosts": [JSDELIVR]},
    "live_app": {"script_hosts": [JSDELIVR], "style_hosts": [JSDELIVR], "connect_hosts": [JSDELIVR]},
}


def preview_policy() -> dict:
    """The policy as anton reads it, a fresh copy per turn."""
    return copy.deepcopy(_PREVIEW_POLICY)


def connect_hosts() -> list[str]:
    """Every host a page of either kind may fetch from, in order."""
    hosts = [host for page in ("static", "live_app") for host in _PREVIEW_POLICY[page].get("connect_hosts", [])]
    return list(dict.fromkeys(hosts))


def preview_policy_kwargs(target: Callable) -> dict:
    """``{"preview_policy": ...}`` for an anton class or function that takes it, or ``{}`` for one that does not."""
    try:
        from anton.core.artifacts.preview_policy import parse_preview_policy
    except ImportError:
        return {}
    try:
        if "preview_policy" not in inspect.signature(target).parameters:
            return {}
        return {"preview_policy": parse_preview_policy(preview_policy())}
    except Exception:  # never fail a turn or an edit over this; anton then uses its default
        logger.warning("could not build the preview policy for anton", exc_info=True)
        return {}
