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

A server started any other way, as by ``uvicorn cowork.server:app``, holds
nothing here.
"""
from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict

# The desktop app (cowork repository) sets these four names in the server's
# launch environment. Change both sides together.
SECURITY_SWITCHES = (
    "COWORK_REQUIRE_AUTH",
    "COWORK_TENANCY_MODE",
    "COWORK_TRUST_IDENTITY_HEADERS",
    "COWORK_ALLOWED_ORIGINS",
)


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


def find_ignored_lines(*, environ: Mapping[str, str], files: Sequence[str | Path]) -> list[EnvLineIgnored]:
    """The lines in ``files`` that set a security switch ``environ`` sets,
    to another value.

    A file read twice in ``files`` counts once, and a file that is missing or
    is not a regular file is skipped, as settings skip it. Any other read
    error raises, as it does when settings load. Settings match names in any
    case, so a line spelled ``cowork_require_auth`` counts too. A switch
    ``environ`` leaves unset is never ignored: the ``.env`` file decides it.
    """
    at = datetime.now(UTC)
    seen: set[Path] = set()
    lines: list[EnvLineIgnored] = []
    for file in files:
        # os.path.realpath, not Path.resolve: a link loop at a .env path is
        # skipped, as settings skip it, rather than stopping the start.
        path = Path(os.path.realpath(Path(file).expanduser()))
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        for name, value in dotenv_values(path, encoding="utf-8").items():
            switch = name.upper()
            if switch not in SECURITY_SWITCHES or value is None:
                continue
            launched = environ.get(switch)
            if launched is None or launched.strip() == value.strip():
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
