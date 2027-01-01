""".env lines a ``cowork-server`` start ignores: security switches the launch
sets, and names the server takes from its launch environment alone.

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
credential goes, who can read its calls, or a program the server runs. Agent code can write the ``.env``
file ``cowork.cli.main`` loads at startup, so the start drops each such name
that file added, and on local tenancy no settings ``.env`` file sets the auth
base (``cowork.common.settings.app_settings.without_auth_base_lines``).
``find_launch_only_lines`` names each line the server ignores for that
reason. That includes a startup line outside the settings chain that names
org tenancy the launch environment leaves unset, which the start drops for
the same filter. The start records those lines in ``cowork.common.env_lines``,
where the settings filter records each auth-base line it drops later. The
record logs each line once logging has a handler, which on a ``cowork-server``
start is already the case when the start records them; the lifespan logs any
line found before that.

Every ``cowork-server`` start runs these checks, from the desktop app or a
terminal alike. A server that ``uvicorn cowork.server:app`` starts lists only
the auth-base lines the settings filter drops.
"""
from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple, get_origin

from pydantic import BaseModel, ConfigDict, TypeAdapter
from pydantic.fields import FieldInfo

from cowork.common import env_lines
from cowork.common.env_lines import (
    AUTH_BASE_FOLDED_NAMES,
    AUTH_BASE_NAMES,
    DotenvLine,
    EnvFileUnread,
    EnvLineIgnored,
    FileIdentity,
    StartupFile,
    file_identity,
    launched_value,
    real_path,
    shown_value,
)
from cowork.common.settings.app_settings import (
    DESKTOP_AUTH_ORIGIN_VAR,
    EXPORT_PDF_ENGINE_VAR,
    EXPORT_RENDER_URL_VAR,
    AppSettings,
    _launcher_keeps_folders_private,
    dotenv_may_set_auth_base,
    read_settings_text,
)
from cowork.page_checker import APP_ENV_VAR, BROWSER_ENV_VAR

__all__ = [
    "LAUNCH_ONLY_FOLDED_NAMES",
    "LAUNCH_ONLY_NAMES",
    "SECURITY_SWITCHES",
    "TENANCY_FOLDED_NAME",
    "EnvFileUnread",
    "EnvLineIgnored",
    "StartupFile",
    "dropped_env_names",
    "find_ignored_lines",
    "find_launch_only_lines",
    "ignored_env_lines",
    "launch_only_lines",
    "record_dropped_names",
    "record_ignored_lines",
    "record_launch_only_lines",
    "switch_field",
]

TENANCY_SWITCH = "COWORK_TENANCY_MODE"
# The desktop app sets these four names in the server's launch environment,
# in serverSecuritySwitches (src/shared/server-launch.ts in the cowork
# repository). Change both sides together.
SECURITY_SWITCHES = (
    "COWORK_REQUIRE_AUTH",
    TENANCY_SWITCH,
    "COWORK_TRUST_IDENTITY_HEADERS",
    "COWORK_ALLOWED_ORIGINS",
)
_SWITCHES_BY_FOLDED_NAME = {switch.lower(): switch for switch in SECURITY_SWITCHES}

# The names the server's environment holds only as it was launched with them:
# cowork.cli.main drops each one the .env file it loads at startup added.
# Settings still read ENV and ANTON_PUBLISH_URL from the files in their chain,
# that file included when it is one of them (_SETTINGS_CHAIN_READS), and no
# request that carries the credential takes its host from those. A packaged
# desktop that carries the scrub
# (SCRUBBED_LAUNCH_ENV, src/main/launch-guard.ts in the cowork repository)
# drops each name below that it inherited, apart from the PDF export
# settings, COWORK_MINDS_AUTH_ORIGIN and the page check's browser and app,
# which it sets itself, the proxy names, and the connection test's private
# allowlist, which it passes on.
LAUNCH_ONLY_NAMES = (
    # PDF export: the render service gets the artifact's content.
    EXPORT_PDF_ENGINE_VAR,
    EXPORT_RENDER_URL_VAR,
    # The MindsHub auth base, where every MindsHub read made for a caller goes
    # with the caller's credential (cowork.services.mindshub_client.mindshub_v1),
    # and the auth origin the desktop app signed in against, which picks the
    # same host when no auth base is set (default_minds_auth_host).
    *AUTH_BASE_NAMES,
    DESKTOP_AUTH_ORIGIN_VAR,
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
    # The private addresses a connector's connection test may reach
    # (cowork.services.connectors.connector_test_run.ALLOWLIST_ENV).
    "COWORK_CONNECTOR_TEST_PRIVATE_ALLOWLIST",
    # OpenSSL reads its config file, which can load a module of the agent's,
    # when it first starts. psycopg's own OpenSSL starts at the first TLS
    # connection to Postgres, after the startup load.
    "OPENSSL_CONF",
    "OPENSSL_MODULES",
    # The program a page check runs, outside the agent's sandbox.
    BROWSER_ENV_VAR,
    # The first argument of the desktop app's browser when it checks a page,
    # so a name of the agent's would be a script or a switch.
    APP_ENV_VAR,
)
LAUNCH_ONLY_FOLDED_NAMES = frozenset(name.lower() for name in LAUNCH_ONLY_NAMES)
_LAUNCH_ONLY_BY_FOLDED_NAME = {name.lower(): name for name in LAUNCH_ONLY_NAMES}
# Only the launch environment names org tenancy for the auth-base filter
# (cowork.common.settings.app_settings.dotenv_may_set_auth_base), so
# cowork.cli.main drops a tenancy its startup .env load added, in any spelling.
TENANCY_FOLDED_NAME = TENANCY_SWITCH.lower()
# On Windows, os.environ upper-cases each name it stores (os._createenviron),
# so a startup line spelled with a character that upper-cases to ASCII, such
# as U+017F LATIN SMALL LETTER LONG S, U+0131 LATIN SMALL LETTER DOTLESS I,
# U+00DF LATIN SMALL LETTER SHARP S or a ligature such as U+FB01 LATIN SMALL
# LIGATURE FI (as in SSL_CERT_FILE), reaches the environment with plain ASCII
# letters.
_ENVIRON_UPPER_CASES_NAMES = os.name == "nt"


def _environ_fold(name: str) -> str:
    """``name`` as the drop in ``cowork.cli.main`` folds it, once
    ``load_dotenv`` has put it in ``os.environ``."""
    return (name.upper() if _ENVIRON_UPPER_CASES_NAMES else name).lower()


_PROXY_FOLDED_NAMES = frozenset(name.lower() for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"))
# A URL can carry a password or a token, so a line for one of these names
# shows the URL's origin alone.
_URL_FOLDED_NAMES = frozenset(
    {name.lower() for name in (EXPORT_RENDER_URL_VAR, *AUTH_BASE_NAMES, DESKTOP_AUTH_ORIGIN_VAR, "ANTON_PUBLISH_URL")}
    | _PROXY_FOLDED_NAMES
)
# The names every reader takes as unset when their value is empty, so an
# empty line for one changes nothing. An empty ANTON_PUBLISH_URL, SSL_CERT_FILE
# or OPENSSL_CONF is not unset to every reader, so an empty line for it is
# listed. A value of blanks is listed for every name: python-dotenv keeps the
# blanks of a quoted value, and Python's ssl, for one, takes SSLKEYLOGFILE="  "
# as a file name.
_BLANK_IS_UNSET_FOLDED_NAMES = frozenset(
    name.lower()
    for name in (
        EXPORT_PDF_ENGINE_VAR,
        EXPORT_RENDER_URL_VAR,
        *AUTH_BASE_NAMES,
        DESKTOP_AUTH_ORIGIN_VAR,
        "ENV",
        "POD_NAMESPACE",
        "NAMESPACE",
        "ANTON_MINDS_SSL_VERIFY",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "SSLKEYLOGFILE",
        "COWORK_CONNECTOR_TEST_PRIVATE_ALLOWLIST",
    )
)
# The launch-only names a settings class reads from its own .env files, so a
# line for one in a startup file that is also one of those files is read
# there when the launch leaves the name unset, and is no line the server
# ignores: AppSettings.env reads ENV and
# AntonHarnessSettings.publish_url reads ANTON_PUBLISH_URL from the settings
# chain, and anton's AntonSettings reads ANTON_PUBLISH_URL and
# ANTON_MINDS_SSL_VERIFY from its own chain. The auth-base names are read from
# the settings chain on org tenancy alone, and auth_base_events lists them on
# local tenancy.
_SETTINGS_CHAIN_READS = frozenset({"env", "anton_publish_url"})
_ANTON_CHAIN_READS = frozenset({"anton_publish_url", "anton_minds_ssl_verify"})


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
    # No strip: settings refuse a value padded with whitespace, such as a
    # quoted " local", so it must not match the launched one.
    parsed = json.loads(value) if get_origin(field.annotation) is list else value
    return TypeAdapter(field.annotation).validate_python(parsed)


def _same_setting(*, switch: str, launched: str, value: str) -> bool:
    """Whether settings read ``value`` as ``launched``, so a hand-edited
    ``True`` matches ``true``. A value settings refuse never matches."""
    try:
        return _settings_value(switch=switch, value=launched) == _settings_value(switch=switch, value=value)
    # pydantic's ValidationError and json's JSONDecodeError are both
    # ValueErrors. json raises RecursionError for a list nested deeper than
    # the interpreter's stack, which a .env line can hold.
    except (ValueError, RecursionError):
        return False


class _FoundFile(NamedTuple):
    """A ``.env`` file a finder reads, with the lines it holds."""

    path: Path
    #: None for a startup file that was gone once its read ended.
    identity: FileIdentity | None
    lines: Sequence[DotenvLine]


def _checked_reader() -> Callable[[Path], str | None] | None:
    return read_settings_text if _launcher_keeps_folders_private() else None


def _found_files(*, files: Sequence[str | Path], startup: StartupFile | None) -> Iterator[_FoundFile]:
    """Each regular file in ``files`` once, by the first path that names it,
    read now, and the ``startup`` file, from the read ``load_dotenv`` used:
    in the place of the first path in ``files`` that names it, else last.

    A missing file is skipped, as settings skip it. Anything else that is not
    a regular file is skipped too, though settings read a pipe: a second read
    could block the start or get other content (``env_lines.auth_base_events``
    lists a pipe in the settings chain). Any other read error raises, as it
    does when settings load.
    """
    seen: set[FileIdentity] = set()
    startup_found = False
    read_checked = _checked_reader()
    for file in files:
        entry = env_lines.absolute_path(file)
        if entry is None:
            continue
        # Check the original name before resolving links. Do not reopen
        # the startup file to inspect lines it may no longer contain.
        checked_text = None
        if read_checked is not None and (startup is None or entry != startup.path):
            checked_text = read_checked(entry)
            if checked_text is None:
                continue
        path = real_path(entry)
        identity = file_identity(path) if path is not None else None
        if path is None or identity is None or identity in seen:
            continue
        seen.add(identity)
        if startup is not None and identity == startup.identity:
            startup_found = True
            yield _FoundFile(path=path, identity=identity, lines=startup.lines)
        elif checked_text is not None:
            yield _FoundFile(path=path, identity=identity, lines=env_lines.parse_dotenv(checked_text))
        elif read_checked is not None:
            continue  # A replacement at the startup name has not been checked.
        elif path.is_file():
            yield _FoundFile(path=path, identity=identity, lines=env_lines.parse_dotenv(path.read_text(encoding="utf-8")))
    if startup is not None and not startup_found:
        yield _FoundFile(path=startup.path, identity=startup.identity, lines=startup.lines)


def _chain_path(*, chain: Sequence[str | Path], startup: StartupFile) -> Path | None:
    """The first configured entry naming the startup file, preserving links."""
    if startup.identity is None:
        return None
    for file in chain:
        path = real_path(file)
        if path is not None and file_identity(path) == startup.identity:
            return env_lines.absolute_path(file)
    return None


def find_ignored_lines(
    *, environ: Mapping[str, str], files: Sequence[str | Path], startup: StartupFile | None = None
) -> list[EnvLineIgnored]:
    """The lines in ``files``, and in ``startup``, the file
    ``cowork.cli.main`` loads into the environment, that set a security
    switch ``environ`` sets, to another value.

    The files are read as ``_found_files`` says. A listed line shows its value
    as the file writes it (``env_lines.shown_value``). Settings fold names
    with ``str.lower()``, so a line spelled ``cowork_require_auth``, or with
    U+212A KELVIN SIGN for the K, counts too, and a ``startup`` line also
    counts in a spelling the environment stores as the switch
    (``_environ_fold``). A switch ``environ`` leaves unset is no line here:
    the ``.env`` files decide it. ``cowork.cli.main`` drops a
    ``COWORK_TENANCY_MODE`` the ``startup`` file added, though, and
    ``find_launch_only_lines`` lists that line when the file is outside the
    chain. A literal value that settings read as the launched one, such as
    ``True`` for ``true``, is no line. A value that names a ``${VAR}`` is
    always one, because only the environment decides what it expands to
    (``env_lines.DotenvLine``).
    """
    at = datetime.now(UTC)
    startup_identity = startup.identity if startup is not None else None
    lines: list[EnvLineIgnored] = []
    for found in _found_files(files=files, startup=startup):
        for line in found.lines:
            switch = _SWITCHES_BY_FOLDED_NAME.get(line.name.lower())
            if switch is None and found.identity == startup_identity:
                switch = _SWITCHES_BY_FOLDED_NAME.get(_environ_fold(line.name))
            if switch is None or line.text is None:
                continue
            launched = launched_value(environ=environ, name=switch)
            if launched is None or (line.literal and _same_setting(switch=switch, launched=launched, value=line.text)):
                continue
            lines.append(EnvLineIgnored.of(file=str(found.path), line=line, value=shown_value(line=line, url=False), at=at))
    return lines


def _changes_nothing(*, folded: str, line: DotenvLine, environ: Mapping[str, str]) -> bool:
    """Whether a literal startup line for the launch-only name ``folded`` sets
    what the server reads without it: the launched value, or an empty one for
    a name every reader takes as unset when empty."""
    if not line.literal or line.text is None:
        return False
    launched = launched_value(environ=environ, name=_LAUNCH_ONLY_BY_FOLDED_NAME[folded])
    if line.text == launched:
        return True
    return launched is None and folded in _BLANK_IS_UNSET_FOLDED_NAMES and line.text == ""


def find_launch_only_lines(
    *,
    environ: Mapping[str, str],
    chain: Sequence[str | Path],
    startup: StartupFile | None,
    anton_chain: Sequence[str | Path] = (),
) -> list[EnvLineIgnored | EnvFileUnread]:
    """The lines for a launch-only name the server ignores.

    ``startup`` is the file ``cowork.cli.main`` loads into the environment,
    which could set any launch-only name, and ``chain`` the settings ``.env``
    chain, from which settings would read the auth base. On local tenancy
    (``dotenv_may_set_auth_base``) each auth-base line in the chain counts, and
    each pipe in it (``env_lines.auth_base_events``). On org tenancy settings
    read the auth base from the chain, so no line there counts.

    A ``startup`` line counts when its name folds, as the startup drop folds
    it (``_environ_fold``), to a launch-only name, unless a settings class
    reads it from the same file, which it does when the launch leaves the
    name unset: ``anton_chain`` is anton's own chain (``AntonSettings``), and
    each chain reads some names (``_SETTINGS_CHAIN_READS``,
    ``_ANTON_CHAIN_READS``). A literal line
    whose value is the one ``environ`` gives the name changes nothing and is
    no line, and neither is an empty line, when ``environ`` leaves the name
    unset, for a name every reader takes as unset when empty
    (``_BLANK_IS_UNSET_FOLDED_NAMES``). A line that names a ``${VAR}`` is one
    unless a settings class reads it from that file (``env_lines.DotenvLine``).
    A line for a name ``environ`` leaves unset is one: the server reads that
    name from no file.

    A ``startup`` line that names org tenancy counts too, when ``environ``
    leaves tenancy unset and the file is outside the chain:
    ``cowork.cli.main`` drops the tenancy that file added, and settings don't
    read the file, so the line sets nothing. Only a literal ``org`` would
    change what the server reads (``dotenv_may_set_auth_base``), so any other
    literal value is no line. With tenancy in ``environ`` the line is a
    switch line (``find_ignored_lines``).

    The files are read as ``_found_files`` says, and a listed line shows its
    value as the file writes it, and a URL its origin alone
    (``env_lines.shown_value``).
    """
    at = datetime.now(UTC)
    events: list[EnvLineIgnored | EnvFileUnread] = []
    if not dotenv_may_set_auth_base():
        launched = {
            name: value for name in AUTH_BASE_NAMES if (value := launched_value(environ=environ, name=name)) is not None
        }
        events.extend(
            env_lines.auth_base_events(chain=chain, startup=startup, launched=launched, read_checked=_checked_reader())
        )
    if startup is not None:
        chain_path = _chain_path(chain=chain, startup=startup)
        in_chain = chain_path is not None
        in_anton_chain = _chain_path(chain=anton_chain, startup=startup) is not None
        # A file named by two paths shows the chain's, as find_ignored_lines does.
        shown_path = (real_path(chain_path) if chain_path is not None else None) or startup.path
        for line in startup.lines:
            if line.text is None:
                continue
            name = line.name.lower()
            # auth_base_events lists a chain file's auth-base lines.
            if in_chain and name in AUTH_BASE_FOLDED_NAMES:
                continue
            # A settings class reads the line from its file, unless the launch
            # sets the name, which outranks every file.
            read_by_settings = (in_chain and name in _SETTINGS_CHAIN_READS) or (
                in_anton_chain and name in _ANTON_CHAIN_READS
            )
            if read_by_settings and launched_value(environ=environ, name=name) is None:
                continue
            folded = _environ_fold(line.name)
            if folded in LAUNCH_ONLY_FOLDED_NAMES:
                if _changes_nothing(folded=folded, line=line, environ=environ):
                    continue
                value = shown_value(line=line, url=folded in _URL_FOLDED_NAMES, proxy=folded in _PROXY_FOLDED_NAMES)
            elif (
                folded == TENANCY_FOLDED_NAME
                and not in_chain
                and launched_value(environ=environ, name=TENANCY_SWITCH) is None
                and (not line.literal or line.text == "org")
            ):
                value = line.text
            else:
                continue
            events.append(
                EnvLineIgnored.of(
                    file=str(shown_path), entry=chain_path, line=line, value=value, at=at, folded_name=folded
                )
            )
    return events


def record_ignored_lines(*, lines: Sequence[EnvLineIgnored]) -> None:
    """Hold ``lines`` as this process's ignored ``.env`` lines
    (``cowork.cli.main``)."""
    global _ignored
    _ignored = tuple(lines)


def ignored_env_lines() -> tuple[EnvLineIgnored, ...]:
    """The ignored ``.env`` lines this start found, or none outside a
    ``cowork-server`` launch."""
    return _ignored


class _LaunchOnlyStart(BaseModel):
    """The settings ``.env`` chain a ``cowork-server`` start read, as
    absolute paths, read again for an auth-base line written after the
    start."""

    model_config = ConfigDict(frozen=True)

    chain: tuple[Path, ...]


_ignored: tuple[EnvLineIgnored, ...] = ()
# None until a cowork-server start records its chain.
_launch_only: _LaunchOnlyStart | None = None
_dropped: tuple[str, ...] = ()


def record_launch_only_lines(
    *, lines: Sequence[EnvLineIgnored | EnvFileUnread], chain: Sequence[str | Path]
) -> None:
    """Record ``lines``, the ignored launch-only lines this start found, and
    anchor the settings chain to the startup folder. Resolve its links on
    each scan so a rotated link picks up its current target."""
    global _launch_only
    env_lines.note(lines)
    entries = tuple(path for file in chain if (path := env_lines.absolute_path(file)) is not None)
    _launch_only = _LaunchOnlyStart(chain=entries)


def launch_only_lines() -> tuple[EnvLineIgnored | EnvFileUnread, ...]:
    """Every ignored launch-only line this process found: the start's, then
    each auth-base line the settings filter dropped since, in the order they
    were found, each with the time it was first found.

    On a ``cowork-server`` start on local tenancy, this reads the settings
    chain again first, so an auth-base line written since the last settings
    read is listed too. Each line found for the first time is logged once,
    and so is any line recorded before logging had a handler, as on a
    ``uvicorn`` start (``env_lines.note``). A line stays listed after its file
    changes again.
    """
    found: Sequence[EnvLineIgnored | EnvFileUnread] = ()
    if _launch_only is not None and not dotenv_may_set_auth_base():
        found = env_lines.auth_base_events(chain=_launch_only.chain, read_checked=_checked_reader())
    env_lines.note(found)
    return env_lines.noted()


def record_dropped_names(*, names: Sequence[str]) -> None:
    """Hold ``names`` as the names ``load_dotenv`` added under another spelling
    of a launch-environment name, which ``cowork.cli.main`` dropped."""
    global _dropped
    _dropped = tuple(names)


def dropped_env_names() -> tuple[str, ...]:
    """The ``.env`` names this start dropped, or none outside a
    ``cowork-server`` launch."""
    return _dropped
