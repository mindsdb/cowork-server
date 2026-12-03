"""The security switches the desktop app sets in the server's launch environment.

The desktop app starts this server (``cowork.cli.main``) with
``COWORK_REQUIRE_AUTH``, ``COWORK_TENANCY_MODE``,
``COWORK_TRUST_IDENTITY_HEADERS`` and ``COWORK_ALLOWED_ORIGINS`` in its
environment. Settings read the environment above every ``.env`` file, so a
``.env`` line that names one of these switches has no effect on that server.
Agent code can write those files, so such a line is worth seeing:
``cowork.cli.main`` finds each one (``find_ignored_lines``) and holds them
here for the rest of the process. The lifespan (``cowork.server.lifespan``)
logs a warning for each, and ``GET /api/v1/security/events``
(``cowork.api.v1.endpoints.security``) returns them.

The server takes other names from its launch environment alone
(``LAUNCH_ONLY_NAMES``), because each one picks where the account's MindsHub
credential goes, or who can read its calls. Agent code can write the ``.env``
file ``cowork.cli.main`` loads at startup, so the start drops each such name
that file added, and on local tenancy no settings ``.env`` file sets the auth
base (``cowork.common.settings.app_settings._without_auth_base_lines``).
``find_launch_only_lines`` names each line the server ignores for that
reason. That includes a startup line outside the settings chain that names a
tenancy the launch environment leaves unset, which the start drops for the
same filter. The lifespan logs the lines the start found, and
``GET /api/v1/security/events`` lists them with the switch lines, along with
each auth-base line a settings file holds when it answers that the start
didn't find.

Every ``cowork-server`` start runs these checks, from the desktop app or a
terminal alike. A server that ``uvicorn cowork.server:app`` starts holds
nothing here.
"""
from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, get_origin

from dotenv.main import DotEnv, resolve_variables
from dotenv.variables import Variable, parse_variables
from pydantic import BaseModel, ConfigDict, TypeAdapter
from pydantic.fields import FieldInfo

from cowork.common.settings.app_settings import (
    AUTH_BASE_NAMES,
    EXPORT_PDF_ENGINE_VAR,
    EXPORT_RENDER_URL_VAR,
    AppSettings,
    dotenv_sets_auth_base,
)
from cowork.common.urls import url_origin

# The desktop app sets these four names in the server's launch environment,
# in serverSecuritySwitches (src/shared/server-launch.ts in the cowork
# repository). Change both sides together.
SECURITY_SWITCHES = (
    "COWORK_REQUIRE_AUTH",
    "COWORK_TENANCY_MODE",
    "COWORK_TRUST_IDENTITY_HEADERS",
    "COWORK_ALLOWED_ORIGINS",
)
_SWITCHES_BY_FOLDED_NAME = {switch.lower(): switch for switch in SECURITY_SWITCHES}

# The names the server takes from the environment it was launched with, and
# never from a .env file. cowork.cli.main drops each one its startup .env load
# added. The desktop app drops the auth-base, ENV and namespace names a
# packaged build inherited (SCRUBBED_LAUNCH_ENV, src/main/launch-guard.ts in
# the cowork repository), so the server gets the build's own.
LAUNCH_ONLY_NAMES = (
    # PDF export: the render service gets the artifact's content.
    EXPORT_PDF_ENGINE_VAR,
    EXPORT_RENDER_URL_VAR,
    # The MindsHub auth base, where every MindsHub read made for a caller goes
    # with the caller's credential (cowork.services.mindshub_client.mindshub_v1).
    *AUTH_BASE_NAMES,
    # The environment slug and the per-PR namespace, which pick every MindsHub
    # host the server builds (cowork.common.settings.app_settings).
    "ENV",
    "POD_NAMESPACE",
    "NAMESPACE",
    # The publish host, which gets the saved MindsHub key, and the TLS check
    # on the calls that carry it (cowork.services.publish).
    "ANTON_PUBLISH_URL",
    "ANTON_MINDS_SSL_VERIFY",
    # httpx and requests read these from the environment for every client, so
    # a proxy and a CA bundle of the agent's would see each credential.
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    # Python's ssl module writes each TLS session's keys to this file, which
    # would let the agent read every call's traffic.
    "SSLKEYLOGFILE",
)
LAUNCH_ONLY_FOLDED_NAMES = frozenset(name.lower() for name in LAUNCH_ONLY_NAMES)
_LAUNCH_ONLY_BY_FOLDED_NAME = {name.lower(): name for name in LAUNCH_ONLY_NAMES}
_AUTH_BASE_FOLDED_NAMES = frozenset(name.lower() for name in AUTH_BASE_NAMES)
# Only the launch environment names org tenancy for the auth-base filter
# (cowork.common.settings.app_settings.dotenv_sets_auth_base), so
# cowork.cli.main drops a tenancy its startup .env load added, in any spelling.
TENANCY_FOLDED_NAME = "cowork_tenancy_mode"
# On Windows, os.environ upper-cases each name it stores (os._createenviron),
# so a startup line spelled with U+017F LATIN SMALL LETTER LONG S or U+0131
# LATIN SMALL LETTER DOTLESS I reaches the environment with a plain S or I.
_ENVIRON_UPPER_CASES_NAMES = os.name == "nt"


def _environ_fold(name: str) -> str:
    """``name`` as the drop in ``cowork.cli.main`` folds it, once
    ``load_dotenv`` has put it in ``os.environ``."""
    return (name.upper() if _ENVIRON_UPPER_CASES_NAMES else name).lower()


# A URL can carry a password or a token, so a line for one of these names
# shows the URL's origin alone.
_URL_FOLDED_NAMES = frozenset(
    name.lower()
    for name in (EXPORT_RENDER_URL_VAR, *AUTH_BASE_NAMES, "ANTON_PUBLISH_URL", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")
)


def switch_field(switch: str) -> FieldInfo:
    """The ``AppSettings`` field that reads ``switch``."""
    for field in AppSettings.model_fields.values():
        if switch in getattr(field.validation_alias, "choices", ()):
            return field
    raise LookupError(f"no AppSettings field reads {switch}")


def _settings_value(*, switch: str, value: str) -> object:
    """``value`` as settings read it for ``switch``: through the field's type,
    and as JSON for a list. Raises ``ValueError`` for a value settings refuse."""
    field = switch_field(switch)
    text = value.strip()
    parsed = json.loads(text) if get_origin(field.annotation) is list else text
    return TypeAdapter(field.annotation).validate_python(parsed)


def _same_setting(*, switch: str, launched: str, value: str) -> bool:
    """Whether settings read ``value`` as ``launched``, so a hand-edited
    ``True`` matches ``true``. A value settings refuse never matches."""
    try:
        return _settings_value(switch=switch, value=launched) == _settings_value(switch=switch, value=value)
    # pydantic's ValidationError and json's JSONDecodeError are both ValueErrors.
    except ValueError:
        return False


def _launched_value(*, environ: Mapping[str, str], name: str) -> str | None:
    """The value ``environ`` gives ``name``. Settings match names with
    ``str.lower()`` and keep the last spelling, so this does too."""
    folded = name.lower()
    values = [value for name, value in environ.items() if name.lower() == folded]
    return values[-1] if values else None


class EnvLineIgnored(BaseModel):
    """A ``.env`` line the server ignores: one that sets a security switch to
    another value than the launch environment does, one for a launch-only
    name (``LAUNCH_ONLY_NAMES``), or a tenancy the start drops from a startup
    file outside the settings chain."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["env_line_ignored"] = "env_line_ignored"
    #: The ``.env`` file's absolute path, links resolved.
    file: str
    #: The name as the line spells it.
    name: str
    #: The value as the line writes it, before ``${VAR}`` expansion. For a
    #: URL, the ``scheme://host[:port]`` alone of its value expanded from the
    #: file's own lines, or empty when that names no host or the file alone
    #: doesn't decide the value (``_shown``).
    value: str
    #: When the server found the line, in UTC: at the start, or for an
    #: auth-base line the start didn't find, at the read that lists it.
    at: datetime


class _LaunchOnlyStart(BaseModel):
    """What a ``cowork-server`` start recorded for its launch-only lines."""

    model_config = ConfigDict(frozen=True)

    #: The lines the start found.
    lines: tuple[EnvLineIgnored, ...] = ()
    #: The settings ``.env`` chain, read again for an auth-base line written
    #: after the start.
    chain: tuple[str, ...] = ()
    #: The launch environment's auth-base values, by name.
    launched: dict[str, str] = {}


_ignored: tuple[EnvLineIgnored, ...] = ()
_launch_only = _LaunchOnlyStart()
_dropped: tuple[str, ...] = ()


def _real_path(file: str | Path) -> Path:
    # os.path.realpath, not Path.resolve: a link loop at a .env path is
    # skipped, as settings skip it, rather than stopping the start.
    return Path(os.path.realpath(Path(file).expanduser()))


def _file_key(path: Path) -> tuple[int, int] | Path:
    """A key two paths to one file share: its device and inode. Two spellings
    of one path on a case-insensitive volume, or two hard links, are two
    strings even after ``_real_path``. A path with nothing there keys by
    itself, and is skipped anyway."""
    try:
        stat = path.stat()
    except OSError:
        return path
    return (stat.st_dev, stat.st_ino)


def _unique_files(paths: Sequence[Path]) -> dict[tuple[int, int] | Path, Path]:
    """``paths`` keyed by the file each names (``_file_key``), with the first
    path for each file."""
    unique: dict[tuple[int, int] | Path, Path] = {}
    for path in paths:
        unique.setdefault(_file_key(path), path)
    return unique


class _DotenvLine(BaseModel):
    """One name of a ``.env`` file, the last line for it."""

    model_config = ConfigDict(frozen=True)

    name: str
    #: The value settings read (``dotenv_values``): ``${VAR}`` expanded from
    #: the file's earlier lines, then the environment. None for a line
    #: without ``=``.
    value: str | None
    #: The value as the file writes it, before any expansion.
    text: str | None
    #: The value with ``${VAR}`` expanded from the file's earlier lines and
    #: ``:-`` defaults alone, never from the environment.
    local: str | None
    #: Whether the file alone decides the value: every ``${VAR}`` in it names
    #: an earlier line of the file that the file alone decides too. Then
    #: ``local`` is the value, whatever the environment holds.
    file_decides: bool


def _dotenv_lines(path: Path) -> list[_DotenvLine]:
    """Each name ``path`` sets, from one read and one parse, so the values
    come from the same content."""
    pairs = list(DotEnv(path, encoding="utf-8", interpolate=False).parse())
    values = resolve_variables(pairs, override=True)
    texts = dict(pairs)
    local: dict[str, str | None] = {}
    file_decides: dict[str, bool] = {}
    for name, text in pairs:
        atoms = list(parse_variables(text)) if text is not None else []
        local[name] = None if text is None else "".join(atom.resolve(local) for atom in atoms)
        file_decides[name] = all(file_decides.get(atom.name, False) for atom in atoms if isinstance(atom, Variable))
    return [
        _DotenvLine(name=name, value=value, text=texts[name], local=local[name], file_decides=file_decides[name])
        for name, value in values.items()
    ]


def _shown(*, folded: str, line: _DotenvLine) -> str:
    """What a listed line shows for its value: the file's own text, and for a
    URL the origin of its value expanded from the file alone. Nothing from
    the server's environment, which can hold a credential, reaches the log or
    the route.

    A URL shows a host only when the file alone decides its value
    (``_DotenvLine.file_decides``). Otherwise the environment could point the
    line elsewhere than the file reads, as ``${EVIL:-https://auth.mindshub.ai}``
    does with ``EVIL`` set, so it shows none. That choice rests on the file
    alone, so the shown value tells nothing about the environment, and a
    line shows the same value before and after the start's scrub
    (``launch_only_lines``)."""
    if folded in _URL_FOLDED_NAMES:
        return url_origin(line.local) if line.file_decides else ""
    return line.text or ""


def find_ignored_lines(
    *, environ: Mapping[str, str], files: Sequence[str | Path], startup: str | Path | None = None
) -> list[EnvLineIgnored]:
    """The lines in ``files``, and in ``startup``, the file
    ``cowork.cli.main`` loads into the environment, that set a security
    switch ``environ`` sets, to another value.

    A file named twice, or by two paths, counts once, and a missing file is
    skipped, as settings skip it. Anything else that is not a regular file is
    skipped too, though settings read a FIFO: a second read of a pipe could
    block the start or get other content. Any other read error raises, as it
    does when settings load. A listed line shows its value as the file writes
    it (``_shown``). Settings fold names with ``str.lower()``, so a line
    spelled ``cowork_require_auth``, or with U+212A KELVIN SIGN for the K,
    counts too, and a ``startup`` line also counts in a spelling the
    environment stores as the switch (``_environ_fold``). A switch ``environ`` leaves unset is
    no line here: the ``.env`` files decide it. ``cowork.cli.main`` drops a
    ``COWORK_TENANCY_MODE`` the ``startup`` file added, though, and
    ``find_launch_only_lines`` lists that line when the file is outside the
    chain. A value that settings read as the launched one, such as ``True``
    for ``true``, is no line.
    """
    at = datetime.now(UTC)
    startup_path = _real_path(startup) if startup else None
    startup_key = _file_key(startup_path) if startup_path is not None else None
    paths = [_real_path(file) for file in files]
    if startup_path is not None:
        paths.append(startup_path)
    lines: list[EnvLineIgnored] = []
    for key, path in _unique_files(paths).items():
        if not path.is_file():
            continue
        for line in _dotenv_lines(path):
            switch = _SWITCHES_BY_FOLDED_NAME.get(line.name.lower())
            if switch is None and key == startup_key:
                switch = _SWITCHES_BY_FOLDED_NAME.get(_environ_fold(line.name))
            if switch is None or line.value is None:
                continue
            launched = _launched_value(environ=environ, name=switch)
            if launched is None or _same_setting(switch=switch, launched=launched, value=line.value):
                continue
            lines.append(
                EnvLineIgnored(file=str(path), name=line.name, value=_shown(folded=switch.lower(), line=line), at=at)
            )
    return lines


def find_launch_only_lines(
    *, environ: Mapping[str, str], chain: Sequence[str | Path], startup: str | Path | None
) -> list[EnvLineIgnored]:
    """The lines for a launch-only name the server ignores.

    ``chain`` is the settings ``.env`` chain, from which settings would read
    the auth base, and ``startup`` the file ``cowork.cli.main`` loads into
    the environment, which could set any launch-only name. On org tenancy
    settings do read the auth base from the chain (``dotenv_sets_auth_base``),
    so no line settings read for it counts. A line whose value is the one ``environ``
    gives the name changes nothing and is no line. A line for a name
    ``environ`` leaves unset is one: the server reads that name from no file.
    A chain line's name folds with ``str.lower()``, as settings fold it, and a
    startup line's name folds as the startup drop sees it (``_environ_fold``).
    A ``startup`` line for ``COWORK_TENANCY_MODE`` counts too when ``environ``
    leaves tenancy unset and the file is outside the chain: ``cowork.cli.main``
    drops the tenancy that file added, and settings don't read the file, so
    the line sets nothing. With tenancy in ``environ`` the line is a switch
    line (``find_ignored_lines``). A file named twice, or by two paths,
    counts once, and a missing file, or anything else that is not a regular
    file, is skipped (``find_ignored_lines``). A listed line shows its value
    as the file writes it, and a URL its origin alone (``_shown``).
    """
    at = datetime.now(UTC)
    org = dotenv_sets_auth_base()
    chain_paths = [_real_path(file) for file in chain]
    startup_path = _real_path(startup) if startup else None
    chain_keys = {_file_key(path) for path in chain_paths}
    startup_key = _file_key(startup_path) if startup_path is not None else None
    lines: list[EnvLineIgnored] = []
    for key, path in _unique_files([*chain_paths, *([startup_path] if startup_path else [])]).items():
        if not path.is_file():
            continue
        for line in _dotenv_lines(path):
            if line.value is None:
                continue
            if key in chain_keys and line.name.lower() in _AUTH_BASE_FOLDED_NAMES:
                # A line settings read: on org tenancy it takes effect.
                if org:
                    continue
                folded = line.name.lower()
            elif key == startup_key and _environ_fold(line.name) in LAUNCH_ONLY_FOLDED_NAMES:
                folded = _environ_fold(line.name)
            elif (
                key == startup_key
                and key not in chain_keys
                and _environ_fold(line.name) == TENANCY_FOLDED_NAME
                and _launched_value(environ=environ, name=TENANCY_FOLDED_NAME) is None
            ):
                lines.append(EnvLineIgnored(file=str(path), name=line.name, value=line.text or "", at=at))
                continue
            else:
                continue
            if line.value == _launched_value(environ=environ, name=_LAUNCH_ONLY_BY_FOLDED_NAME[folded]):
                continue
            lines.append(EnvLineIgnored(file=str(path), name=line.name, value=_shown(folded=folded, line=line), at=at))
    return lines


def record_ignored_lines(*, lines: Sequence[EnvLineIgnored]) -> None:
    """Hold ``lines`` as this process's ignored ``.env`` lines
    (``cowork.cli.main``)."""
    global _ignored
    _ignored = tuple(lines)


def ignored_env_lines() -> tuple[EnvLineIgnored, ...]:
    """The ignored ``.env`` lines this start found, or none outside a
    ``cowork-server`` launch."""
    return _ignored


def record_launch_only_lines(
    *, lines: Sequence[EnvLineIgnored], chain: Sequence[str | Path], environ: Mapping[str, str]
) -> None:
    """Hold ``lines`` as this process's ignored launch-only lines, with the
    settings ``.env`` chain and the auth-base values ``environ`` launched it
    with (``cowork.cli.main``)."""
    global _launch_only
    launched = {name: _launched_value(environ=environ, name=name) for name in AUTH_BASE_NAMES}
    _launch_only = _LaunchOnlyStart(
        lines=tuple(lines),
        chain=tuple(str(file) for file in chain),
        launched={name: value for name, value in launched.items() if value is not None},
    )


def launch_only_lines() -> tuple[EnvLineIgnored, ...]:
    """The ignored launch-only lines this start found, then each auth-base
    line the settings chain holds now that the start didn't find, or none
    outside a ``cowork-server`` launch.

    Settings read the chain on every construction, so agent code can add an
    auth-base line at any time, and ``_without_auth_base_lines`` drops it
    then.
    """
    # The shown value rests on the file alone (_shown), so a line the start
    # found matches here though the scrub has changed the environment since.
    found = {(line.file, line.name, line.value) for line in _launch_only.lines}
    later = [
        line
        for line in find_launch_only_lines(environ=_launch_only.launched, chain=_launch_only.chain, startup=None)
        if (line.file, line.name, line.value) not in found
    ]
    return (*_launch_only.lines, *later)


def record_dropped_names(*, names: Sequence[str]) -> None:
    """Hold ``names`` as the names ``load_dotenv`` added under another spelling
    of a launch-environment name, which ``cowork.cli.main`` dropped."""
    global _dropped
    _dropped = tuple(names)


def dropped_env_names() -> tuple[str, ...]:
    """The ``.env`` names this start dropped, or none outside a
    ``cowork-server`` launch."""
    return _dropped
