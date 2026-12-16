"""Runs the agent's code under macOS Seatbelt or a Windows AppContainer on a desktop: COWORK_DESKTOP_SANDBOX.

With ``on``, on macOS or Windows, in local tenancy and without the Landlock sandbox, every
turn, connection probe and app-backend pool gets a ``SeatbeltSandbox`` (anton's
``anton.core.backends.seatbelt``). anton then starts each cell, install, health
check, app backend and verifier check through ``sandbox-exec``, and its own
helpers read a file for a cell only where the cell could. On Windows the
sandbox is anton's ``AppContainerSandbox`` (``anton.core.backends.appcontainer``),
a drop-in that starts the same spawns in an AppContainer and job object. It
reads only what is granted, so the denied roots there only guide anton's own
helpers. App backends start but can't be previewed yet: a host can't connect
into an AppContainer over loopback.

What the agent's code reaches under it (measured for ENG-4907):

- read everything on disk except the denied roots (``_denied_roots``): every
  Cowork data home, Electron's user data for every build (prod's is still
  named ``anton``), the installers' credential staging folders, the login
  keychains, and ``~/.anton``, whose ``.env`` holds the CLI's provider keys.
  Each is denied whether it exists yet or not, so a cell that outlives a
  build's first launch can't read the home that build then creates;
- read and write the session's project, and a private folder in Cowork's home
  for its temp files and package caches;
- on macOS, read and write the folders of other projects the person added
  to the chat as working folders, except the ``.anton``, ``conversations``
  and ``skills`` folders inside them (``usable_project_grants``);
- read the turn's skills and attachments, and this server's own runtime: its
  interpreter's prefix and base, and the uv anton installs with. On a non-prod
  build that runtime sits in the build's home, which an account switch moves
  ``COWORK_HOME`` away from, so it is granted where it actually runs. Only
  the attachment folders let anton's own tools take a file in from them.

Unlike COWORK_CODE_SANDBOX=landlock it turns no feature off: Code Mode, app
backends and the browser checks keep working.
"""

from __future__ import annotations

import dataclasses
import os
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

from cowork.common.logger import get_logger
from cowork.common.paths import cowork_home
from cowork.common.settings.app_settings import get_app_settings

if TYPE_CHECKING:
    from anton.core.backends.seatbelt import SeatbeltSandbox

logger = get_logger(__name__)

#: The folder under Cowork's home that holds the sandboxed code's temp files
#: and package caches.
PRIVATE_DIR_NAME = "desktop-sandbox"


def desktop_sandbox_on() -> bool:
    """Whether the agent's code runs under Seatbelt on this server."""
    settings = get_app_settings()
    return (
        settings.desktop_sandbox == "on"
        and sys.platform in ("darwin", "win32")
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


def _windows_denied_roots(home: Path) -> list[Path]:
    """Every place Cowork keeps private state on Windows, present or not.

    Electron's user data sits in the roaming AppData; the OAuth tokens sit in
    the Credential Manager, which an AppContainer can't open at all.
    """
    user = Path.home()
    appdata = Path(os.environ.get("APPDATA") or user / "AppData" / "Roaming")
    roots = [home, user / ".anton"]
    roots += [user / name for name in _DATA_HOMES]
    roots += [appdata / name for name in _ELECTRON_PROFILES]
    roots += sorted(user.glob(".cowork*"))
    roots += sorted(appdata.glob("MindsHub Cowork*")) if appdata.is_dir() else []
    return list(dict.fromkeys(roots))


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


def takes_project_grants() -> bool:
    """Whether this server's sandbox can grant another project's folder.

    Only the macOS sandbox does, and only in an anton whose ``SeatbeltSandbox``
    takes ``project_grants``.
    """
    if sys.platform != "darwin" or not desktop_sandbox_on():
        return False
    from anton.core.backends.seatbelt import SeatbeltSandbox

    return "project_grants" in {field.name for field in dataclasses.fields(SeatbeltSandbox)}


def usable_project_grants(*, project_dir: Path, grants: Iterable[str]) -> list[str]:
    """The ``grants`` the macOS sandbox accepts for a session in ``project_dir``, as given.

    Each one it refuses (one that holds a denied root, the project or the
    private folder) is left out with a log line, so the turn still runs.
    Empty where ``takes_project_grants`` is False.
    """
    grants = list(grants)
    if not grants or not takes_project_grants():
        return []
    from anton.core.backends.seatbelt import SeatbeltSandbox

    home = cowork_home()
    denied = tuple(_denied_roots(home))
    kept = []
    for grant in grants:
        try:
            SeatbeltSandbox(
                project_dir=project_dir, private_dir=home / PRIVATE_DIR_NAME, denied_roots=denied,
                project_grants=(Path(grant),),
            )
        except ValueError as error:
            logger.warning("Working folder %s is not granted to the sandbox this turn: %s", grant, error)
            continue
        kept.append(grant)
    return kept


def build_seatbelt_sandbox(
    *, project_dir: Path, read_only_dirs: Iterable[Path] = (), attachment_dirs: Iterable[Path] = (),
    project_grants: Iterable[str] = (),
) -> SeatbeltSandbox | None:
    """The sandbox one session's agent code runs under, or None when it is off.

    A ``SeatbeltSandbox`` on macOS, its ``AppContainerSandbox`` subclass on Windows.

    ``project_dir`` is the session's working folder: the conversation's
    project, or a probe's own folder. ``read_only_dirs`` are the turn's
    skills; ``attachment_dirs`` the folders of its attachments, the only grant
    anton's tools may take a file in from (``admits_attachment``).
    ``project_grants`` are other projects' folders as the folder rules
    resolved them, already passed through ``usable_project_grants``; given to
    the sandbox only when there are some, and only when each still resolves to
    itself.
    Raises ValueError when a grant would hold a denied root, such as a project
    at the home folder itself.
    """
    if not desktop_sandbox_on():
        return None
    home = cowork_home()
    if sys.platform == "win32":
        from anton.core.backends.appcontainer import AppContainerSandbox as Sandbox

        denied = _windows_denied_roots(home)
    else:
        from anton.core.backends.seatbelt import SeatbeltSandbox as Sandbox

        denied = _denied_roots(home)

    private = home / PRIVATE_DIR_NAME
    private.mkdir(parents=True, exist_ok=True)
    read_only = [Path(path) for path in read_only_dirs if Path(path).is_dir()]
    read_only += _runtime_dirs()
    attachments = [Path(path) for path in attachment_dirs if Path(path).is_dir()]
    grants = tuple(Path(path) for path in project_grants)
    sandbox = Sandbox(
        project_dir=project_dir,
        private_dir=private,
        denied_roots=tuple(denied),
        read_only_dirs=tuple(read_only),
        attachment_dirs=tuple(attachments),
        **({"project_grants": grants} if grants else {}),
    )
    # The grants were checked as resolved paths; one that resolves elsewhere
    # now (a link swapped in since) was never checked, so none is given.
    if grants and sandbox.project_grants != grants:
        logger.warning("Project folders resolve elsewhere than checked; none is granted this turn: %s", grants)
        sandbox = dataclasses.replace(sandbox, project_grants=())
    return sandbox


def check_startup() -> None:
    """Refuse to start where COWORK_DESKTOP_SANDBOX=on would hold nothing.

    An anton without the Seatbelt sandbox would run the agent's code unconfined,
    so the server stops instead.
    """
    if not desktop_sandbox_on():
        return
    try:
        if sys.platform == "win32":
            from anton.core.backends.appcontainer import AppContainerSandbox  # noqa: F401
        else:
            from anton.core.backends.seatbelt import SeatbeltSandbox  # noqa: F401
        from anton.core.session import ChatSessionConfig
    except ImportError as error:
        raise RuntimeError(f"COWORK_DESKTOP_SANDBOX=on needs an anton with the desktop sandbox: {error}") from error
    if "seatbelt_sandbox" not in ChatSessionConfig.__dataclass_fields__:
        raise RuntimeError(
            "COWORK_DESKTOP_SANDBOX=on needs an anton whose ChatSessionConfig takes "
            "seatbelt_sandbox; the installed one would run the agent's code unconfined."
        )
