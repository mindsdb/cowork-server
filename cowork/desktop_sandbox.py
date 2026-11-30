"""Runs the agent's code under macOS Seatbelt on a desktop: COWORK_DESKTOP_SANDBOX.

With ``on``, on macOS, in local tenancy and without the Landlock sandbox, every
turn, connection probe and app-backend pool gets a ``SeatbeltSandbox`` (anton's
``anton.core.backends.seatbelt``). anton then starts each cell, install, health
check, app backend and verifier check through ``sandbox-exec``, and its own
helpers read a file for a cell only where the cell could.

What the agent's code reaches under it (measured for ENG-4907):

- read everything on disk except the denied roots: every Cowork data home
  (``~/.cowork`` and its per-build siblings), Electron's user data for each
  build, the login keychains, and ``~/.anton``, whose ``.env`` holds the CLI's
  provider keys;
- read and write the session's project, and a private folder in Cowork's home
  for its temp files and package caches;
- read the turn's skills and attachments, and on a non-prod build the ``uv``
  folder inside the data home that holds this server.

Unlike COWORK_CODE_SANDBOX=landlock it turns no feature off: Code Mode, app
backends and the browser checks keep working.
"""

from __future__ import annotations

import sys
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

from cowork.common.paths import cowork_home
from cowork.common.settings.app_settings import get_app_settings

if TYPE_CHECKING:
    from anton.core.backends.seatbelt import SeatbeltSandbox

#: The folder under Cowork's home that holds the sandboxed code's temp files
#: and package caches.
PRIVATE_DIR_NAME = "desktop-sandbox"


def desktop_sandbox_on() -> bool:
    """Whether the agent's code runs under Seatbelt on this server."""
    settings = get_app_settings()
    return (
        settings.desktop_sandbox == "on"
        and sys.platform == "darwin"
        and settings.code_sandbox == "off"
        and settings.tenancy_mode == "local"
    )


def _denied_roots(home: Path) -> list[Path]:
    user = Path.home()
    support = user / "Library" / "Application Support"
    roots = [home, user / "Library" / "Keychains", user / ".anton"]
    roots += sorted(user.glob(".cowork*"))
    roots += sorted(support.glob("MindsHub Cowork*")) if support.is_dir() else []
    return [root for root in dict.fromkeys(roots) if root.exists()]


def build_seatbelt_sandbox(
    *, project_dir: Path, read_only_dirs: Iterable[Path] = ()
) -> SeatbeltSandbox | None:
    """The Seatbelt sandbox one session's agent code runs under, or None when it is off.

    ``project_dir`` is the session's working folder: the conversation's
    project, or a probe's own folder. ``read_only_dirs`` are the turn's skills
    and attachments. Raises ValueError when a grant would hold a denied root,
    such as a project at the home folder itself.
    """
    if not desktop_sandbox_on():
        return None
    from anton.core.backends.seatbelt import SeatbeltSandbox

    home = cowork_home()
    private = home / PRIVATE_DIR_NAME
    private.mkdir(parents=True, exist_ok=True)
    read_only = [Path(path) for path in read_only_dirs if Path(path).is_dir()]
    server_tools = home / "uv"
    if server_tools.is_dir():
        read_only.append(server_tools)
    return SeatbeltSandbox(
        project_dir=project_dir,
        private_dir=private,
        denied_roots=tuple(_denied_roots(home)),
        read_only_dirs=tuple(read_only),
    )


def check_startup() -> None:
    """Refuse to start where COWORK_DESKTOP_SANDBOX=on would hold nothing.

    An anton without the Seatbelt sandbox would run the agent's code unconfined,
    so the server stops instead.
    """
    if not desktop_sandbox_on():
        return
    try:
        from anton.core.backends.seatbelt import SeatbeltSandbox  # noqa: F401
        from anton.core.session import ChatSessionConfig
    except ImportError as error:
        raise RuntimeError(
            "COWORK_DESKTOP_SANDBOX=on needs an anton with the Seatbelt sandbox "
            f"(anton.core.backends.seatbelt): {error}"
        ) from error
    if "seatbelt_sandbox" not in ChatSessionConfig.__dataclass_fields__:
        raise RuntimeError(
            "COWORK_DESKTOP_SANDBOX=on needs an anton whose ChatSessionConfig takes "
            "seatbelt_sandbox; the installed one would run the agent's code unconfined."
        )
