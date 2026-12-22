"""The hosts an artifact's pages may load from: anton builds and checks pages against them, and the draft host allows them."""

from __future__ import annotations

import copy
import logging

from cowork.build_info import supported_kwargs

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


def preview_policy_kwargs(config_cls) -> dict:
    """``{"preview_policy": ...}`` for an in-process ``ChatSessionConfig``, or ``{}`` on an anton without it."""
    try:
        from anton.core.artifacts.preview_policy import parse_preview_policy
    except ImportError:
        return {}
    try:
        policy = parse_preview_policy(preview_policy())
    except Exception:  # never fail a turn over this; anton then uses its default
        logger.warning("could not parse the preview policy for anton", exc_info=True)
        return {}
    return supported_kwargs(config_cls, preview_policy=policy)
