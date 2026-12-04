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

Every ``cowork-server`` start runs that check, from the desktop app or a
terminal alike. A server that ``uvicorn cowork.server:app`` starts holds
nothing here.
"""
from __future__ import annotations

import io
import json
import os
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, get_origin

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, TypeAdapter
from pydantic.fields import FieldInfo

from cowork.common.settings.app_settings import AppSettings, read_settings_text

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


def _launched_value(*, environ: Mapping[str, str], switch: str) -> str | None:
    """The value ``environ`` gives ``switch``. Settings match names with
    ``str.lower()`` and keep the last spelling, so this does too."""
    folded = switch.lower()
    values = [value for name, value in environ.items() if name.lower() == folded]
    return values[-1] if values else None


class EnvLineIgnored(BaseModel):
    """A ``.env`` line that sets a security switch to another value than the
    launch environment does, which the server therefore ignores."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["env_line_ignored"] = "env_line_ignored"
    #: The ``.env`` file's absolute path, links resolved.
    file: str
    #: The name as the line spells it.
    name: str
    #: The value the line sets.
    value: str
    #: When this start found the line, in UTC.
    at: datetime


_ignored: tuple[EnvLineIgnored, ...] = ()
_dropped: tuple[str, ...] = ()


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

    Each file is read as every other reader of the home's ``.env`` reads it
    (read_settings_text): on the desktop it is read checked, so a file
    another account planted, or a link to one, which the settings leave out
    too, is never read, and none of its lines or values reaches the log.
    Elsewhere each file is read by name, as before.
    """
    at = datetime.now(UTC)
    seen: set[Path] = set()
    lines: list[EnvLineIgnored] = []
    for file in files:
        # os.path.realpath, not Path.resolve: a link loop at a .env path is
        # skipped, as settings skip it, rather than stopping the start.
        named = Path(file).expanduser()
        path = Path(os.path.realpath(named))
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        text = read_settings_text(named)
        if text is None:
            continue
        for name, value in dotenv_values(stream=io.StringIO(text)).items():
            switch = _SWITCHES_BY_FOLDED_NAME.get(name.lower())
            if switch is None or value is None:
                continue
            launched = _launched_value(environ=environ, switch=switch)
            if launched is None or _same_setting(switch=switch, launched=launched, value=value):
                continue
            lines.append(EnvLineIgnored(file=str(path), name=name, value=value, at=at))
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


def record_dropped_names(*, names: Sequence[str]) -> None:
    """Hold ``names`` as the names ``load_dotenv`` added under another spelling
    of a launch-environment name, which ``cowork.cli.main`` dropped."""
    global _dropped
    _dropped = tuple(names)


def dropped_env_names() -> tuple[str, ...]:
    """The ``.env`` names this start dropped, or none outside a
    ``cowork-server`` launch."""
    return _dropped
