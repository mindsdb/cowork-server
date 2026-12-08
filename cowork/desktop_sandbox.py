"""Runs the agent's code under macOS Seatbelt on a desktop: COWORK_DESKTOP_SANDBOX.

With ``on``, on macOS, in local tenancy and without the Landlock sandbox, every
turn, connection probe and app-backend pool gets a ``SeatbeltSandbox`` (anton's
``anton.core.backends.seatbelt``). anton then starts each cell, install, health
check, app backend and verifier check through ``sandbox-exec``, and its own
helpers read a file for a cell only where the cell could.

What the agent's code reaches under it (measured for ENG-4907):

- read everything on disk except the denied roots (``_denied_roots``): every
  Cowork data home, Electron's user data for every build (prod's is still
  named ``anton``), the installers' credential staging folders, the login
  keychains, and ``~/.anton``, whose ``.env`` holds the CLI's provider keys.
  Each is denied whether it exists yet or not, so a cell that outlives a
  build's first launch can't read the home that build then creates;
- read and write the session's project, and a private folder in Cowork's home
  for its temp files and package caches;
- read the turn's skills and attachments, and this server's own runtime: its
  interpreter's prefix and base, and the uv anton installs with. On a non-prod
  build that runtime sits in the build's home, which an account switch moves
  ``COWORK_HOME`` away from, so it is granted where it actually runs. Only
  the attachment folders let anton's own tools take a file in from them.

Unlike COWORK_CODE_SANDBOX=landlock it turns no feature off: Code Mode, app
backends and the browser checks keep working.
"""

from __future__ import annotations

import os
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


#: Every build kind's data home (cowork's channels.ts), and the folder the
#: installer stages server credentials in for one account.
_DATA_HOMES = (".cowork", ".cowork-dev", ".cowork-preview", ".cowork-stable", ".cowork-provision")
#: Electron's user data for every build kind. prod's is frozen to `anton`.
_ELECTRON_PROFILES = (
    "anton", "cowork", "MindsHub Cowork", "MindsHub Cowork (Dev)",
    "MindsHub Cowork (Preview)", "MindsHub Cowork (Staging)",
)
#: Where a pkg installed with nobody signed in stages server credentials for every account.
_SYSTEM_PROVISION = Path("/Library/Application Support/MindsHub Cowork/.provision")


def _denied_roots(home: Path) -> list[Path]:
    """Every place Cowork keeps private state, present or not.

    Seatbelt denies a path that does not exist yet, so a home or profile that
    another build creates while a cell runs is denied from the start. Folders
    found on disk with the same prefixes are added too, for homes a developer
    made by hand.
    """
    user = Path.home()
    support = user / "Library" / "Application Support"
    roots = [home, user / "Library" / "Keychains", user / ".anton", _SYSTEM_PROVISION]
    roots += [user / name for name in _DATA_HOMES]
    roots += [support / name for name in _ELECTRON_PROFILES]
    roots += sorted(user.glob(".cowork*"))
    roots += sorted(support.glob("MindsHub Cowork*")) if support.is_dir() else []
    return list(dict.fromkeys(roots))


def _runtime_dirs() -> list[Path]:
    """The folders this server's own runtime lives in, which a cell reads.

    The pad's venv lists the server's site-packages (``--system-site-packages``)
    and anton installs with uv. Taken from the running process, not from
    COWORK_HOME, which an account switch points at another folder.
    """
    from anton.core.backends.local import LocalScratchpadRuntime

    dirs = [Path(sys.prefix), Path(sys.base_prefix)]
    uv = LocalScratchpadRuntime._find_uv()
    if uv:
        dirs.append(Path(os.path.realpath(uv)).parent)
    return [path for path in dict.fromkeys(Path(os.path.realpath(d)) for d in dirs) if path.is_dir()]


def build_seatbelt_sandbox(
    *, project_dir: Path, read_only_dirs: Iterable[Path] = (), attachment_dirs: Iterable[Path] = ()
) -> SeatbeltSandbox | None:
    """The Seatbelt sandbox one session's agent code runs under, or None when it is off.

    ``project_dir`` is the session's working folder: the conversation's
    project, or a probe's own folder. ``read_only_dirs`` are the turn's
    skills; ``attachment_dirs`` the folders of its attachments, the only grant
    anton's tools may take a file in from (``admits_attachment``). Raises ValueError when a grant would hold a denied root,
    such as a project at the home folder itself.
    """
    if not desktop_sandbox_on():
        return None
    from anton.core.backends.seatbelt import SeatbeltSandbox

    home = cowork_home()
    private = home / PRIVATE_DIR_NAME
    private.mkdir(parents=True, exist_ok=True)
    read_only = [Path(path) for path in read_only_dirs if Path(path).is_dir()]
    read_only += _runtime_dirs()
    attachments = [Path(path) for path in attachment_dirs if Path(path).is_dir()]
    return SeatbeltSandbox(
        project_dir=project_dir,
        private_dir=private,
        denied_roots=tuple(_denied_roots(home)),
        read_only_dirs=tuple(read_only),
        attachment_dirs=tuple(attachments),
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
