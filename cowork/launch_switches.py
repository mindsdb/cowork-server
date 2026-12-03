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
credential goes, or whether the TLS check on its calls runs. Agent code can
write the ``.env`` file ``cowork.cli.main`` loads at startup, so the start
drops each such name that file added, and on local tenancy no settings
``.env`` file sets the auth base
(``cowork.common.settings.app_settings._without_auth_base_lines``).
``find_launch_only_lines`` names each line the server ignores for that
reason, and the lifespan and ``GET /api/v1/security/events`` report them with
the switch lines.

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

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, TypeAdapter
from pydantic.fields import FieldInfo

from cowork.common.settings.app_settings import (
    AUTH_BASE_NAMES,
    EXPORT_PDF_ENGINE_VAR,
    EXPORT_RENDER_URL_VAR,
    AppSettings,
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
)
LAUNCH_ONLY_FOLDED_NAMES = frozenset(name.lower() for name in LAUNCH_ONLY_NAMES)
_AUTH_BASE_FOLDED_NAMES = frozenset(name.lower() for name in AUTH_BASE_NAMES)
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
    another value than the launch environment does, or one for a launch-only
    name (``LAUNCH_ONLY_NAMES``)."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["env_line_ignored"] = "env_line_ignored"
    #: The ``.env`` file's absolute path, links resolved.
    file: str
    #: The name as the line spells it.
    name: str
    #: The value the line sets. For a URL, its ``scheme://host[:port]`` alone,
    #: or empty when it names no host.
    value: str
    #: When this start found the line, in UTC.
    at: datetime


_ignored: tuple[EnvLineIgnored, ...] = ()
_launch_only: tuple[EnvLineIgnored, ...] = ()
_dropped: tuple[str, ...] = ()


def _real_path(file: str | Path) -> Path:
    # os.path.realpath, not Path.resolve: a link loop at a .env path is
    # skipped, as settings skip it, rather than stopping the start.
    return Path(os.path.realpath(Path(file).expanduser()))


def find_ignored_lines(*, environ: Mapping[str, str], files: Sequence[str | Path]) -> list[EnvLineIgnored]:
    """The lines in ``files`` that set a security switch ``environ`` sets,
    to another value.

    A file read twice in ``files`` counts once, and a missing file is
    skipped, as settings skip it. Anything else that is not a regular file is
    skipped too, though settings read a FIFO: a second read of a pipe could
    block the start or get other content. Any other read error raises, as it
    does when settings load. Settings fold names with ``str.lower()``, so a
    line spelled ``cowork_require_auth``, or with U+212A KELVIN SIGN for the
    K, counts too. A switch ``environ`` leaves unset is never ignored: the
    ``.env`` file decides it. A value that settings read as the launched one,
    such as ``True`` for ``true``, is no line.
    """
    at = datetime.now(UTC)
    seen: set[Path] = set()
    lines: list[EnvLineIgnored] = []
    for file in files:
        path = _real_path(file)
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        for name, value in dotenv_values(path, encoding="utf-8").items():
            switch = _SWITCHES_BY_FOLDED_NAME.get(name.lower())
            if switch is None or value is None:
                continue
            launched = _launched_value(environ=environ, name=switch)
            if launched is None or _same_setting(switch=switch, launched=launched, value=value):
                continue
            lines.append(EnvLineIgnored(file=str(path), name=name, value=value, at=at))
    return lines


def find_launch_only_lines(
    *, environ: Mapping[str, str], chain: Sequence[str | Path], startup: str | Path | None
) -> list[EnvLineIgnored]:
    """The lines for a launch-only name the server ignores.

    ``chain`` is the settings ``.env`` chain, from which settings would read
    the auth base, and ``startup`` the file ``cowork.cli.main`` loads into
    the environment, which could set any launch-only name. A line whose value
    is the one ``environ`` gives the name changes nothing and is no line. A
    line for a name ``environ`` leaves unset is one: the server reads that
    name from no file. Names fold with ``str.lower()``, as settings fold them.
    A file named twice counts once, and a missing file, or anything else that
    is not a regular file, is skipped (``find_ignored_lines``).
    """
    at = datetime.now(UTC)
    checked: dict[Path, frozenset[str]] = {}
    for file in chain:
        path = _real_path(file)
        checked[path] = checked.get(path, frozenset()) | _AUTH_BASE_FOLDED_NAMES
    if startup:
        path = _real_path(startup)
        checked[path] = checked.get(path, frozenset()) | LAUNCH_ONLY_FOLDED_NAMES
    lines: list[EnvLineIgnored] = []
    for path, names in checked.items():
        if not path.is_file():
            continue
        for name, value in dotenv_values(path, encoding="utf-8").items():
            folded = name.lower()
            if folded not in names or value is None or value == _launched_value(environ=environ, name=name):
                continue
            shown = url_origin(value) if folded in _URL_FOLDED_NAMES else value
            lines.append(EnvLineIgnored(file=str(path), name=name, value=shown, at=at))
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


def record_launch_only_lines(*, lines: Sequence[EnvLineIgnored]) -> None:
    """Hold ``lines`` as this process's ignored launch-only lines
    (``cowork.cli.main``)."""
    global _launch_only
    _launch_only = tuple(lines)


def launch_only_lines() -> tuple[EnvLineIgnored, ...]:
    """The ignored launch-only lines this start found, or none outside a
    ``cowork-server`` launch."""
    return _launch_only


def record_dropped_names(*, names: Sequence[str]) -> None:
    """Hold ``names`` as the names ``load_dotenv`` added under another spelling
    of a launch-environment name, which ``cowork.cli.main`` dropped."""
    global _dropped
    _dropped = tuple(names)


def dropped_env_names() -> tuple[str, ...]:
    """The ``.env`` names this start dropped, or none outside a
    ``cowork-server`` launch."""
    return _dropped
