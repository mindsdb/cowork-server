"""The per-launch secrets the desktop app hands the server it starts.

The app sets ``COWORK_APP_SECRET_STDIN`` in the spawn environment and writes
one JSON line to the server's stdin. The flag's value names what the line
carries:

- ``1`` (``SECRET_PROTOCOL``): ``{"app_secret": "<hex>"}``. A line that is
  missing, late or malformed leaves the server in legacy mode, where nothing
  checks the ``X-Cowork-App-Secret`` header. Org tenancy skips the read.
- ``2`` (``HANDOFF_PROTOCOL``): the launch hand-off,
  ``{"app_secret": "<hex>", "auth_token": "<hex>", "window_proof": "<hex>"}``
  (``LaunchHandoff``). The server reads it whatever its settings say about
  tenancy, takes its bearer token from it alone (cowork.server.create_app),
  and refuses to start when the line is missing, late, malformed or
  incomplete (``read_handoff_from_stdin``). The window proof is what the
  app's own window sends as ``X-Cowork-Window-Proof``
  (``window_proof_matches``).

  The read moves the pipe off descriptor 0 first (``_take_stdin``): the
  server keeps it on a descriptor no child process inherits, and points
  descriptor 0 at the null device, so git, terminals, the Codex app-server
  and anton's cells never read from the app's pipe. Every later read of the
  pipe goes through the one reader the hand-off was read with.

  A hand-off that carries ``"stdin_held_open": true`` says the app keeps the
  pipe open until it stops the server. The server then watches the pipe
  (``watch_pipe``) and shuts down when it reaches its end, as when the app
  quits or crashes without stopping it. Without the key, as from an app that
  closes stdin after the line, nothing watches the pipe. /health lists
  ``STDIN_WATCH_CAPABILITY`` in ``capabilities``, so an app can tell a
  server that does this from an older one, whose children would inherit the
  open pipe.

With a held secret, /health answers a well-formed ``X-Cowork-App-Challenge``
header with ``app_secret_proof`` (``proof``), and with ``server_pid`` and
``app_secret_pid_proof`` (``pid_proof``), which bind the proof to the
process that answered.

No value, as in a server started from a terminal, reads nothing and leaves
stdin alone.

These secrets live only in this module: never in ``os.environ`` (the local
Scratchpad inherits the server's environment), never on disk, never in a
log.
"""
from __future__ import annotations

import hashlib
import hmac
import io
import json
import logging
import os
import re
import sys
import threading
from collections.abc import Callable
from typing import Annotated, TextIO

from pydantic import AfterValidator, AnyHttpUrl, BaseModel, ConfigDict, Field, SecretStr, ValidationError, field_validator

from cowork.common.paths import open_fd

# The desktop app (cowork repository) mirrors the names and numbers below,
# under the same names: STDIN_FLAG, HANDOFF_PROTOCOL, WINDOW_PROOF_HEADER and
# SERVER_REFUSAL_PREFIX in src/shared/server-launch.ts, and HEADER and
# CHALLENGE_HEADER in src/main/app-secret.ts. It also builds the hand-off line
# with LaunchHandoff's keys (app_secret, auth_token, window_proof,
# stdin_held_open and minds_api_origin), in launchStdinLine (src/shared/server-launch.ts) and in
# scripts/start-server.mjs.
# Its installer builds (.github/workflows/build-macos-pkg.yml,
# build-linux-deb.yml and build-windows-installer.yml) read the
# HANDOFF_PROTOCOL line below from the server wheel they bake as the install
# floor, and fail when it is missing.
# Change both sides together.
STDIN_FLAG = "COWORK_APP_SECRET_STDIN"
HEADER = "X-Cowork-App-Secret"
CHALLENGE_HEADER = "X-Cowork-App-Challenge"
#: The header the app's own window sends the launch hand-off's window proof in.
WINDOW_PROOF_HEADER = "X-Cowork-Window-Proof"
#: STDIN_FLAG's value, and /health's app_secret_protocol, for the app secret alone.
SECRET_PROTOCOL = 1
#: STDIN_FLAG's value, and /health's app_secret_protocol, for the launch hand-off.
HANDOFF_PROTOCOL = 2
#: Listed in /health's capabilities by a server that moves the hand-off's
#: pipe off descriptor 0 and watches it when the hand-off carries
#: ``"stdin_held_open": true`` (``_take_stdin``, ``watch_pipe``).
STDIN_WATCH_CAPABILITY = "stdin-watch"
CONNECTOR_SECRETS_CAPABILITY = "connector-secrets-stdin"
#: What starts the one line the server prints when it refuses to start
#: (cowork.cli.main, and cowork.db.migration_backup.back_up_before_migrating
#: when the copy a migration takes first fails). The desktop finds that line
#: in the server's output by this prefix and shows it.
SERVER_REFUSAL_PREFIX = "cowork-server: "

READ_TIMEOUT_SECONDS = 10.0

_SECRET_SHAPE = re.compile(r"[0-9a-f]{32,128}")
_CHALLENGE_SHAPE = re.compile(r"[0-9a-fA-F]{32,128}")
_MAX_LINE = 64 * 1024
_NO_STDIN = "no launch hand-off can arrive: the server has no stdin"
_NOT_UTF8 = "the launch hand-off on stdin is not valid UTF-8"

_log = logging.getLogger(__name__)
_secret: str | None = None
#: The one reader the launch hand-off was read through, held beside it so
#: that later reads of the app's pipe lose nothing to its read-ahead.
_pipe: TextIO | None = None


def _secret_shape(value: str) -> str:
    if not _SECRET_SHAPE.fullmatch(value):
        raise ValueError("expected 32 to 128 lowercase hex characters")
    return value


_HandoffSecret = Annotated[str, AfterValidator(_secret_shape), Field(repr=False)]


def _minds_api_origin(value: str) -> str:
    """A bare HTTP(S) origin, including a private deployment's optional port."""
    if not re.fullmatch(r"https?://(?:[\w.-]+|\[[0-9a-f:.]+\])(?::[0-9]+)?/?", value, re.IGNORECASE | re.ASCII):
        raise ValueError("expected an HTTP(S) origin")
    return str(AnyHttpUrl(value)).removesuffix("/")


def _legacy_minds_api_origin() -> str:
    # cli.main reads the hand-off before load_dotenv. Capture an older app's
    # channel now so later environment changes cannot change this server's pin.
    from cowork.common.settings.app_settings import default_minds_api_host

    return default_minds_api_host()


class LaunchHandoff(BaseModel):
    """The launch hand-off's line. Keys this server does not know are
    ignored, so a newer app can add keys for a newer server."""

    model_config = ConfigDict(extra="ignore", frozen=True, strict=True, hide_input_in_errors=True)

    app_secret: _HandoffSecret
    auth_token: _HandoffSecret
    window_proof: _HandoffSecret
    #: The app keeps stdin open until it stops this server, so the pipe's end
    #: means the app stopped this server, quit or crashed (watch_pipe).
    #: Opt-in: an app that writes the line and then closes stdin leaves it out.
    stdin_held_open: bool = False
    minds_api_origin: Annotated[str, AfterValidator(_minds_api_origin)] = Field(default_factory=_legacy_minds_api_origin)

    connector_secrets: dict[str, SecretStr] = Field(default_factory=dict, repr=False, exclude=True)

    @field_validator("connector_secrets", mode="before")
    @classmethod
    def validate_connector_secrets(cls, values: object) -> object:
        from cowork.common.launch_environment import DESKTOP_CONNECTOR_SECRETS

        if not isinstance(values, dict) or not all(isinstance(value, str) for value in values.values()):
            raise ValueError("expected desktop connector credentials")
        # A newer desktop may send a connector this server predates. Drop it
        # rather than refuse the hand-off, which would stop the server starting.
        return {name: value for name, value in values.items() if name in DESKTOP_CONNECTOR_SECRETS}


class LaunchHandoffError(Exception):
    """The launch hand-off did not arrive whole. The message is one line
    that names the problem and never a value."""


_handoff: LaunchHandoff | None = None

# COWORK_APP_SECRET_STDIN as the spawn environment set it. Read once by cli.py before
# load_dotenv, because .env is writable by agent code.
_launch_protocol: str | None = None


def get_app_secret() -> str | None:
    return _secret


def held_handoff() -> LaunchHandoff | None:
    """The launch hand-off this server holds, or None outside a value-2 launch."""
    return _handoff


def desktop_minds_api_origin() -> str | None:
    """The immutable API origin from desktop launch, or None for a standalone server."""
    return _handoff.minds_api_origin if _handoff is not None else None


def held_protocol() -> int | None:
    """Which hand-off this server holds: HANDOFF_PROTOCOL, SECRET_PROTOCOL
    for the app secret alone, or None."""
    if _handoff is not None:
        return HANDOFF_PROTOCOL
    if _secret is not None:
        return SECRET_PROTOCOL
    return None


def record_launch_protocol(value: str | None) -> None:
    global _launch_protocol
    _launch_protocol = value.strip() if value else None


def launched_without_handoff() -> bool:
    """Whether a desktop shell started this server with the app secret alone.

    True even when that secret never arrived: such a server holds no window
    proof either, which is what the callers care about.
    """
    return _launch_protocol == str(SECRET_PROTOCOL)


def matches(given: str | None) -> bool:
    """Whether ``given`` is the held secret. False when none is held."""
    if _secret is None or not given:
        return False
    return hmac.compare_digest(given.encode(), _secret.encode())


def window_proof_matches(*, given: str | None) -> bool:
    """Whether ``given`` is the held launch hand-off's window proof, compared
    in constant time. False without a hand-off or a value."""
    if _handoff is None or not given:
        return False
    return hmac.compare_digest(given.encode(), _handoff.window_proof.encode())


def proof(challenge: str | None) -> str | None:
    """HMAC-SHA256 of the app's ``challenge`` keyed by the held secret, in
    lowercase hex: lets the app tell the server it handed the secret to from
    a stand-in on its port. None without a secret or a well-formed challenge."""
    return _signed(challenge=challenge, pid=None)


def pid_proof(challenge: str | None) -> str | None:
    """HMAC-SHA256, keyed by the held secret, of ``<challenge>:<pid>`` with
    this process's id, in lowercase hex. /health returns it beside that id as
    ``server_pid``, so the app can require that the only listener on its port
    is the process that proved the secret, without looking up the process
    tree it spawned. None in the cases ``proof`` returns None."""
    return _signed(challenge=challenge, pid=os.getpid())


def _signed(*, challenge: str | None, pid: int | None) -> str | None:
    if _secret is None or challenge is None or not _CHALLENGE_SHAPE.fullmatch(challenge):
        return None
    message = challenge if pid is None else f"{challenge}:{pid}"
    return hmac.new(_secret.encode(), message.encode(), hashlib.sha256).hexdigest()


def _read_line(*, stream: TextIO | None, timeout: float) -> str | None:
    """One line of at most ``_MAX_LINE`` characters from ``stream`` (stdin by
    default), or None when none arrived within ``timeout``.

    Raises LaunchHandoffError when there is no stdin, as when the parent
    started this process with fd 0 closed, or when stdin's bytes are not
    UTF-8.

    The read runs on a daemon thread so a parent that never writes the line
    costs at most ``timeout`` at startup instead of hanging the server.
    """
    stream = sys.stdin if stream is None else stream
    if stream is None:
        raise LaunchHandoffError(_NO_STDIN)
    read: list[str | Exception] = []

    def read_one() -> None:
        try:
            read.append(stream.readline(_MAX_LINE))
        except (OSError, ValueError) as error:
            read.append(error)

    reader = threading.Thread(target=read_one, name="app-secret-stdin", daemon=True)
    reader.start()
    reader.join(timeout)
    if not read:
        return None
    if isinstance(read[0], UnicodeDecodeError):
        raise LaunchHandoffError(_NOT_UTF8)
    if isinstance(read[0], Exception):
        return ""
    return read[0]


def read_from_stdin(stream: TextIO | None = None, *, timeout: float = READ_TIMEOUT_SECONDS) -> bool:
    """Read the app's ``SECRET_PROTOCOL`` line from ``stream`` (stdin by
    default) and hold the secret it carries. Returns whether a secret is now
    held; on any failure the server runs in legacy mode."""
    global _secret
    try:
        line = _read_line(stream=stream, timeout=timeout)
    except LaunchHandoffError:
        # No stdin, or bytes that are not UTF-8: no secret, as for a bad line.
        line = ""
    if line is None:
        _log.warning("%s is set but no app secret arrived on stdin; running without it", STDIN_FLAG)
        return False
    try:
        value = json.loads(line).get("app_secret")
    except (ValueError, AttributeError):
        value = None
    if not isinstance(value, str) or not _SECRET_SHAPE.fullmatch(value):
        _log.warning("%s is set but stdin carried no valid app secret; running without it", STDIN_FLAG)
        return False
    _secret = value
    return True


def read_handoff_from_stdin(
    *, stream: TextIO | None = None, timeout: float = READ_TIMEOUT_SECONDS
) -> LaunchHandoff:
    """Read the app's ``HANDOFF_PROTOCOL`` line from ``stream`` (stdin by
    default) and hold the hand-off it carries, its app secret included.

    Without ``stream`` the read first moves the pipe off descriptor 0
    (``_take_stdin``). The reader it reads through is held for later reads of
    the pipe (``watch_pipe``).

    Raises LaunchHandoffError, and holds nothing, when the line is missing,
    late, malformed or incomplete: the caller stops the start, and nothing
    falls back to a token from ``.env``.
    """
    global _secret, _handoff, _pipe
    if stream is None:
        stream = _take_stdin()
    line = _read_line(stream=stream, timeout=timeout)
    if line is None:
        raise LaunchHandoffError(f"no launch hand-off arrived on stdin within {timeout:g} s")
    if len(line) == _MAX_LINE and not line.endswith("\n"):
        # The read stopped at its bound before the line ended.
        raise LaunchHandoffError(f"the launch hand-off on stdin is {_MAX_LINE} characters or longer")
    if not line.strip():
        raise LaunchHandoffError("the launch hand-off on stdin is empty")
    try:
        handoff = LaunchHandoff.model_validate_json(line)
    except ValidationError as error:
        raise LaunchHandoffError(_describe(error=error)) from None
    _handoff = handoff
    _secret = handoff.app_secret
    _pipe = stream
    return handoff


def _take_stdin() -> TextIO:
    """Move the app's pipe off descriptor 0 and return the one reader this
    module reads it through.

    Every process the server starts later (git, terminals, the Codex
    app-server, anton's cells, any ``subprocess`` call that leaves ``stdin``
    unset) inherits descriptor 0. ``os.dup`` copies the pipe to a descriptor
    no child inherits (PEP 446: close-on-exec on POSIX, a handle that is not
    inheritable on Windows), and descriptor 0 then points at the null device,
    so a child reads an empty stdin and never the app's pipe.

    Raises LaunchHandoffError when there is no stdin, as when the parent
    started this process with fd 0 closed, or when the move fails.
    """
    if sys.stdin is None:
        raise LaunchHandoffError(_NO_STDIN)
    try:
        private = os.dup(0)
    except OSError:
        raise LaunchHandoffError(_NO_STDIN) from None
    try:
        null = open_fd(os.devnull, os.O_RDONLY)
        try:
            os.dup2(null, 0)
        finally:
            os.close(null)
        if sys.platform == "win32":
            _point_std_input_at_fd_0()
    except OSError:
        os.close(private)
        raise LaunchHandoffError("the server could not move the launch hand-off's pipe off stdin") from None
    # Strict UTF-8 whatever the locale, so bytes that are not UTF-8 raise
    # UnicodeDecodeError, which _read_line names.
    return io.TextIOWrapper(io.open(private, "rb"), encoding="utf-8", errors="strict")


def _point_std_input_at_fd_0() -> None:
    """Make the process's standard input handle the one descriptor 0 holds.

    ``subprocess`` on Windows hands a child ``GetStdHandle(STD_INPUT_HANDLE)``
    when its ``stdin`` is unset and another stream is redirected. The C
    runtime's ``_dup2`` updates that handle only in a console program, so a
    server run by ``pythonw.exe`` would still hand children the app's pipe.
    """
    import _winapi
    import ctypes
    import msvcrt
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.SetStdHandle.argtypes = (wintypes.DWORD, wintypes.HANDLE)
    kernel32.SetStdHandle.restype = wintypes.BOOL
    if not kernel32.SetStdHandle(_winapi.STD_INPUT_HANDLE, msvcrt.get_osfhandle(0)):
        raise ctypes.WinError(ctypes.get_last_error())


def watch_pipe(*, on_closed: Callable[[], None]) -> threading.Thread | None:
    """Call ``on_closed`` once the app's pipe reaches its end, when the held
    hand-off says the app keeps it open (``stdin_held_open``).

    A daemon thread reads the pipe through the reader the hand-off was read
    with, and ignores any line it carries: none is defined yet. The end of
    the pipe, or a failed read, means the app stopped this server, quit or
    crashed. ``on_closed`` runs on that thread. Returns the thread, or None
    when nothing is watched: no hand-off, or one without the key.
    """
    if _handoff is None or not _handoff.stdin_held_open:
        return None
    if _pipe is None:
        raise RuntimeError("a launch hand-off is held without the pipe it was read from")
    watcher = threading.Thread(
        target=_read_to_end, kwargs={"pipe": _pipe, "on_closed": on_closed}, name="app-stdin-watch", daemon=True
    )
    watcher.start()
    return watcher


def _read_to_end(*, pipe: TextIO, on_closed: Callable[[], None]) -> None:
    reason = "eof"
    try:
        while pipe.readline(_MAX_LINE):
            pass
    except (OSError, ValueError):
        reason = "read_error"
    _log.warning(
        "The desktop app closed the server's stdin; shutting down",
        extra={"event": "desktop_stdin_closed", "reason": reason},
    )
    on_closed()


def _describe(*, error: ValidationError) -> str:
    """One line naming the first problem in a hand-off line, without its value."""
    first = error.errors(include_input=False)[0]
    if first["type"] == "json_invalid":
        return "the launch hand-off on stdin is not valid JSON"
    if first["type"] in ("model_type", "model_attributes_type"):
        return "the launch hand-off on stdin is not a JSON object"
    if first["type"] == "string_unicode":
        # Under the surrogateescape handler stdin reads bytes that are not
        # UTF-8 as lone surrogates, which pydantic refuses for the whole line.
        return _NOT_UTF8
    key = ".".join(str(part) for part in first["loc"])
    if not key:
        return "the launch hand-off on stdin is invalid"
    if first["type"] == "missing":
        return f"the launch hand-off on stdin has no {key}"
    return f"the launch hand-off on stdin has an invalid {key}"
