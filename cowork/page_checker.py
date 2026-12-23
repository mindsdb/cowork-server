"""The desktop's page checker, passed to an anton that takes one."""

from __future__ import annotations

import inspect
import logging
import os
from collections.abc import Callable

logger = logging.getLogger(__name__)

# The desktop app sets it to its own binary.
BROWSER_ENV_VAR = "ANTON_HTML_LINT_BROWSER"
# The desktop app sets it when it runs from source: the app a bare Electron loads.
# It becomes the browser's first argument, so no .env line sets it (cowork.launch_switches).
APP_ENV_VAR = "ANTON_HTML_LINT_APP"


def page_checker_kwargs(target: Callable) -> dict:
    """``{"page_checker": ...}`` for an anton class or function that takes it, or ``{}``.

    ``{}`` leaves anton to its environment: a render-check service, or no browser at all."""
    browser = os.environ.get(BROWSER_ENV_VAR)
    if not browser:
        return {}
    try:
        if "page_checker" not in inspect.signature(target).parameters:
            return {}
        from anton.core.artifacts import render_check

        from cowork.services.artifacts import _org_mode
        from cowork.services.desktop_page_checker import DesktopPageChecker

        if _org_mode() or render_check.configured_url() is not None:
            return {}
        return {"page_checker": DesktopPageChecker(browser)}
    except Exception:  # never fail a turn or an edit over this; anton then checks pages itself
        logger.warning("could not build the page checker for anton", exc_info=True)
        return {}
