"""The server's own ``COWORK_*`` and ``MINDSHUB_*`` variables, held out of its environment.

Every process the server starts inherits ``os.environ``: git, project
commands, terminals, the Codex app-server and anton's cells. The Codex SDK
and anton copy the whole environment and can only add to it, so a variable
that configures this server would reach code the agent runs. A local launch
(``cowork.cli.main``) therefore moves each ``COWORK_*`` and ``MINDSHUB_*``
variable out of ``os.environ`` into this module once the cached settings have
loaded (``scrub_launch_environment``), and the server reads them from here
afterwards. A desktop protocol-2 launch also captures its connector secrets
so that launching tools never forwards those values.

``launch_value`` reads the live environment first, so a test that sets a
variable still wins, and then the value captured at launch. Every settings
class reads the captured values too, ranked just under the live environment
(``cowork.common.settings.app_settings.LaunchEnvironmentSource``), so a
settings object built after the scrub sees what it saw before.

A server started by ``uvicorn cowork.server:app`` (the hosted image) never
scrubs, and this module then holds nothing.
"""

from __future__ import annotations

import os
import sys
import sysconfig
from collections.abc import Mapping
from types import MappingProxyType

#: The variable prefixes the scrub moves out of the server's environment.
SCRUBBED_PREFIXES = ("COWORK_", "MINDSHUB_")

# These desktop connector credentials are consumed by OAuthSettings. Its
# LaunchEnvironmentSource can read them after the server removes them from
# the environment inherited by Codex, terminals and other child processes.
DESKTOP_CONNECTOR_SECRETS = frozenset({
    "GITHUB_CLIENT_SECRET",
    "GMAIL_CLIENT_SECRET",
    "GOOGLE_ADS_CLIENT_SECRET",
    "GOOGLE_ANALYTICS_CLIENT_SECRET",
    "GOOGLE_CALENDAR_CLIENT_SECRET",
    "GOOGLE_DRIVE_CLIENT_SECRET",
    "GOOGLE_PICKER_API_KEY",
    "HUBSPOT_CLIENT_SECRET",
    "LINEAR_CLIENT_SECRET",
    "SLACK_CLIENT_SECRET",
    "SUPABASE_CLIENT_SECRET",
})

_captured: Mapping[str, str] = MappingProxyType({})


def scrub_launch_environment(*, desktop_handoff: bool = False) -> None:
    """Move every ``COWORK_*`` and ``MINDSHUB_*`` variable out of ``os.environ``
    into this module. On desktop, also capture connector secrets supplied by
    older launchers or dotenv. Repeated calls retain prior captures."""
    global _captured
    moved = {
        name: value
        for name, value in os.environ.items()
        if name.startswith(SCRUBBED_PREFIXES)
        or (desktop_handoff and name.upper() in DESKTOP_CONNECTOR_SECRETS)
    }
    _captured = MappingProxyType({**_captured, **moved})
    for name in moved:
        os.environ.pop(name, None)


def scrub_python_launch_environment() -> None:
    """Keep the server's uv launch settings and virtualenv out of its children."""
    os.environ.pop("UV_NO_SYNC", None)
    os.environ.pop("UV_RUN_RECURSION_DEPTH", None)

    virtual_env = os.environ.get("VIRTUAL_ENV")
    if not virtual_env or sys.prefix == sys.base_prefix:
        return
    if _resolved_path(path=virtual_env) != _resolved_path(path=sys.prefix):
        return

    del os.environ["VIRTUAL_ENV"]
    path = os.environ.get("PATH")
    if path is None:
        return

    scripts = _resolved_path(path=sysconfig.get_path("scripts"))
    # Match aliases of the scripts directory while keeping the spelling and
    # order of every other entry, including entries that are empty.
    entries = [
        entry for entry in path.split(os.pathsep) if not entry or _resolved_path(path=entry) != scripts
    ]
    if entries:
        os.environ["PATH"] = os.pathsep.join(entries)
    else:
        # A blank PATH would tell POSIX executable lookups to use the current directory.
        del os.environ["PATH"]


def _resolved_path(*, path: str) -> str:
    return os.path.normcase(os.path.realpath(path))


def launch_value(name: str) -> str | None:
    """The variable's value in the live environment, else the one captured at
    launch, else None."""
    value = os.environ.get(name)
    return value if value is not None else _captured.get(name)


def captured_environment() -> Mapping[str, str]:
    """The variables the scrub moved out of the environment, read-only."""
    return _captured
