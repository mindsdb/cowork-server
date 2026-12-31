""".env lines the server ignores, and this process's record of them.

``cowork.launch_switches`` finds the lines a ``cowork-server`` start ignores,
and the settings' auth-base filter
(``cowork.common.settings.app_settings.without_auth_base_lines``) finds each
auth-base line it drops, at any read. Both record what they find here, so a
line stays listed after the file changes again, and each one is logged once,
with its file and a value that tells nothing about the server's environment.
``GET /api/v1/security/events`` returns the record.

This module imports no settings, so the settings filter can use it.
"""
from __future__ import annotations

import hashlib
import io
import logging
import os
import stat
import threading
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal, NamedTuple
from urllib.parse import urlsplit

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from cowork.common.launch_environment import captured_environment
from cowork.common.urls import url_origin

#: The names that set the MindsHub auth base: ``OAuthSettings.auth_service_base_url``
#: reads both, and ``TurnQueueSettings.auth_internal_base_url`` reads the second.
AUTH_BASE_NAMES = ("AUTH_SERVICE_BASE_URL", "COWORK_TURN_AUTH_INTERNAL_BASE_URL")
AUTH_BASE_FOLDED_NAMES = frozenset(name.lower() for name in AUTH_BASE_NAMES)

_log = logging.getLogger(__name__)


class EnvLineIgnored(BaseModel):
    """A ``.env`` line the server ignores: one that sets a security switch to
    another value than the launch environment does, one for a name the server
    takes from its launch environment alone, or an auth-base line in a
    settings file on local tenancy."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["env_line_ignored"] = "env_line_ignored"
    #: The ``.env`` file's absolute path, links resolved.
    file: str
    #: The name as the line spells it.
    name: str
    #: The value as the line writes it, before ``${VAR}`` expansion. For a
    #: URL, its ``scheme://host[:port]`` alone, or empty when the value names
    #: a ``${VAR}`` or reads as no single host (``shown_value``).
    value: str
    #: When this process first found the line, in UTC.
    at: datetime
    # A digest of the line's own text, which tells apart two lines that show
    # the same value, such as two URLs that both show nothing. Never shown or
    # logged.
    _line: str = PrivateAttr(default="")
    # Count a configured path across link rotations and a startup name across
    # all spellings the operating system treats as the same name.
    _entry: str = PrivateAttr(default="")
    _folded_name: str = PrivateAttr(default="")

    @classmethod
    def of(
        cls,
        *,
        file: str,
        line: DotenvLine,
        value: str,
        at: datetime,
        entry: Path | None = None,
        folded_name: str | None = None,
    ) -> EnvLineIgnored:
        """The event for ``line`` in ``file``, showing ``value``."""
        event = cls(file=file, name=line.name, value=value, at=at)
        event._line = hashlib.sha256((line.text or "").encode()).hexdigest()
        event._entry = str(entry) if entry is not None else file
        event._folded_name = folded_name or line.name.lower()
        return event


class EnvFileUnread(BaseModel):
    """A pipe in the settings chain. Only settings consume it, since another
    read could block or get other content. Report the pipe once and still
    filter its auth-base lines on local tenancy."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["env_file_unread"] = "env_file_unread"
    #: The file's absolute path, links resolved.
    file: str
    #: When this process first found the file, in UTC.
    at: datetime
    _entry: str = PrivateAttr(default="")


SecurityEvent = Annotated[EnvLineIgnored | EnvFileUnread, Field(discriminator="kind")]


class FileIdentity(NamedTuple):
    """The device and inode two paths to one file share: two spellings of a
    path on a case-insensitive volume, or two hard links, are two strings even
    with links resolved."""

    device: int
    inode: int


class DotenvLine(BaseModel):
    """One name of a ``.env`` file, the last line for it, as the file writes it.

    Settings and ``load_dotenv`` expand a ``${VAR}`` in the value from the
    environment, and they do it in different orders. Nothing here expands
    one. What a line shows rests on the file's text alone. Whether it is
    listed rests on that text and on the launch: the names it sets, its
    tenancy, and, for a literal line, whether the line equals the launched
    value of its own name. So the log and the route tell nothing else about
    the server's environment, which can hold a credential, and a line shows
    the same value before and after the start's scrub.
    """

    model_config = ConfigDict(frozen=True)

    name: str
    #: None for a line without ``=``.
    text: str | None

    @property
    def literal(self) -> bool:
        """Whether the value names no ``${VAR}``, so every reader gets the
        text itself."""
        return self.text is not None and "${" not in self.text


def parse_dotenv(text: str) -> tuple[DotenvLine, ...]:
    """The last assignment for each exact spelling in one read, as in python-dotenv."""
    values = dotenv_values(stream=io.StringIO(text), interpolate=False)
    return tuple(DotenvLine(name=name, text=value) for name, value in values.items())


class StartupFile(BaseModel):
    """The ``.env`` file ``cowork.cli.main`` loads into the environment, from
    the one read that load used. A second read could see other lines: the file
    can change in between, and a pipe gives its content once."""

    model_config = ConfigDict(frozen=True)

    #: The file's absolute path, links resolved.
    path: Path
    #: None when nothing is there to stat any more.
    identity: FileIdentity | None
    lines: tuple[DotenvLine, ...]

    @classmethod
    def parse(cls, *, path: str | Path, text: str) -> StartupFile:
        resolved = real_path(path) or Path(path)
        return cls(path=resolved, identity=file_identity(resolved), lines=parse_dotenv(text))

    @classmethod
    def read(cls, path: str | Path) -> StartupFile:
        """``path`` read once, as ``load_dotenv`` reads it."""
        return cls.parse(path=path, text=read_dotenv_text(path))


def read_dotenv_text(path: str | Path) -> str:
    """The text of the ``.env`` file at ``path``, as ``load_dotenv`` reads
    it: a regular file or a pipe, in UTF-8, or "" when neither is there. Any
    other read error raises, as it does in ``load_dotenv``."""
    if not path:
        return ""
    try:
        mode = os.stat(path).st_mode
    except OSError:
        return ""
    if not (stat.S_ISREG(mode) or stat.S_ISFIFO(mode)):
        return ""
    with open(path, encoding="utf-8") as file:
        return file.read()


def absolute_path(file: str | Path) -> Path | None:
    """Anchor an entry to the current directory while preserving symlinks."""
    try:
        return Path(file).expanduser().absolute()
    except OSError:
        return None


def real_path(file: str | Path) -> Path | None:
    """``file`` absolute, with links resolved, or None when a relative path
    has no working folder left to resolve against.

    ``os.path.realpath``, not ``Path.resolve``: a link loop is left as it is,
    and the file is then skipped, as settings skip it."""
    try:
        return Path(os.path.realpath(Path(file).expanduser()))
    except OSError:
        return None


def file_identity(path: Path) -> FileIdentity | None:
    """The file ``path`` names, or None when nothing is there to stat."""
    try:
        found = path.stat()
    except OSError:
        return None
    return FileIdentity(device=found.st_dev, inode=found.st_ino)


def shown_value(*, line: DotenvLine, url: bool, proxy: bool = False) -> str:
    """What a listed line shows for its value: the file's own text, and for a
    URL its origin alone.

    A URL that names a ``${VAR}`` shows nothing: the environment could point
    it elsewhere than its text reads, as ``${EVIL:-https://auth.mindshub.ai}``
    does with ``EVIL`` set. A proxy without a scheme reads as ``http://``, as
    httpx reads it (``httpx._utils.get_environment_proxies``). A URL shows
    nothing, too, when readers could take its host from other text than
    ``urlsplit`` does, or when ``urlsplit`` would show part of a password as
    the host:

    - a backslash, which a WHATWG parser, as Node and pydantic's ``AnyHttpUrl``
      use, reads as a ``/``: ``https://evil.test\\@render.example`` reaches
      ``evil.test``;
    - an ``@`` in the URL but none in the authority, where userinfo holds
      an unencoded ``/``, ``?`` or ``#``: ``https://admin:12/34@evil.test``
      would show ``https://admin:12``;
    - no scheme, as in ``//evil.test``.
    """
    if not url:
        return line.text or ""
    if not line.literal or line.text is None:
        return ""
    text = line.text.strip()
    if proxy and "://" not in text:
        text = f"http://{text}"
    if "\\" in text:
        return ""
    try:
        parts = urlsplit(text)
    except ValueError:
        return ""
    if not parts.scheme or ("@" in text and "@" not in parts.netloc):
        return ""
    return url_origin(text)


def launched_value(*, environ: Mapping[str, str], name: str) -> str | None:
    """The value ``environ`` gives ``name``. Settings match names with
    ``str.lower()`` and keep the last spelling, so this does too."""
    folded = name.lower()
    values = [value for key, value in environ.items() if key.lower() == folded]
    return values[-1] if values else None


def launched_auth_base() -> dict[str, str]:
    """The auth-base values this process was launched with, by name: from the
    environment, or from the copy ``cowork-server`` moved out of it
    (``cowork.common.launch_environment``). A ``cowork-server`` start drops
    each one its startup ``.env`` load added before that copy is taken."""
    environ = {**captured_environment(), **os.environ}
    found = {name: launched_value(environ=environ, name=name) for name in AUTH_BASE_NAMES}
    return {name: value for name, value in found.items() if value is not None}


def _auth_base_lines(
    *, entry: Path, path: Path, lines: Iterable[DotenvLine], at: datetime, launched: Mapping[str, str]
) -> Iterator[EnvLineIgnored]:
    for line in lines:
        name = line.name.lower()
        if name not in AUTH_BASE_FOLDED_NAMES or line.text is None:
            continue
        canonical = next(base for base in AUTH_BASE_NAMES if base.lower() == name)
        if line.literal and line.text in ("", launched.get(canonical)):
            continue
        yield EnvLineIgnored.of(
            file=str(path), entry=entry, line=line, value=shown_value(line=line, url=True), at=at
        )


def _unread_pipe(*, entry: Path, path: Path, at: datetime) -> EnvFileUnread:
    event = EnvFileUnread(file=str(path), at=at)
    event._entry = str(entry)
    return event


def note_auth_base_text(*, entry: Path, path: Path, text: str) -> None:
    """Record literal auth lines from the same snapshot used by settings."""
    note(
        _auth_base_lines(
            entry=entry,
            path=path,
            lines=parse_dotenv(text),
            at=datetime.now(UTC),
            launched=launched_auth_base(),
        )
    )


def read_settings_files(*, chain: Iterable[str | Path], encoding: str) -> Iterator[dict[str, str | None]]:
    """Yield python-dotenv's expanded values in chain order for local settings.

    The snapshot used for expansion also supplies the unexpanded diagnostics.
    Keep the parser's per-file precedence even if two entries are hard links.
    Only the diagnostics count the same file once.
    """
    seen: set[FileIdentity] = set()
    for file in chain:
        entry = absolute_path(file)
        if entry is None or not (entry.is_file() or entry.is_fifo()):
            continue
        # Open the entry itself. A rotation can retire a resolved target
        # between lookup and open. Never attribute its bytes to a new target.
        with entry.open(encoding=encoding) as stream:
            metadata = os.fstat(stream.fileno())
            identity = FileIdentity(metadata.st_dev, metadata.st_ino)
            path = real_path(entry) or entry
            if path != entry and file_identity(path) != identity:
                path = entry
            text = stream.read()
        values = dotenv_values(stream=io.StringIO(text))
        if identity not in seen:
            seen.add(identity)
            if stat.S_ISFIFO(metadata.st_mode):
                note([_unread_pipe(entry=entry, path=path, at=datetime.now(UTC))])
            elif any(name.lower() in AUTH_BASE_FOLDED_NAMES for name in values):
                note_auth_base_text(entry=entry, path=path, text=text)
        yield values


def auth_base_events(
    *,
    chain: Iterable[str | Path],
    startup: StartupFile | None = None,
    launched: Mapping[str, str] | None = None,
    read_checked: Callable[[Path], str | None] | None = None,
) -> list[EnvLineIgnored | EnvFileUnread]:
    """Each auth-base line the settings ``.env`` files in ``chain`` hold now,
    which settings drop on local tenancy, and each of those files that is a
    pipe (``EnvFileUnread``).

    Settings fold names with ``str.lower()``, so a lowercase spelling, or one
    with U+212A KELVIN SIGN for the K, counts too. A literal line equal to the
    launched value of its name changes nothing and is no line, and neither is
    an empty one, which settings read as unset. A value of blanks is a line:
    python-dotenv keeps the blanks of a quoted value, and settings don't strip
    them. ``launched`` holds the launched values by name, this process's own
    (``launched_auth_base``) by default. A file named twice, or by two paths,
    counts once, and the file ``startup`` names counts from its one read. A
    file that can't be read is skipped: listing must never stop a settings
    read.
    """
    at = datetime.now(UTC)
    if launched is None:
        launched = launched_auth_base()
    events: list[EnvLineIgnored | EnvFileUnread] = []
    seen: set[FileIdentity] = set()
    for file in chain:
        entry = absolute_path(file)
        if entry is None:
            continue
        checked_text = None
        if read_checked is not None and (startup is None or entry != startup.path):
            # Inspect the original name, not an unchecked symlink target.
            try:
                checked_text = read_checked(entry)
            except (OSError, ValueError):
                continue
            if checked_text is None:
                continue
        path = real_path(entry)
        identity = file_identity(path) if path is not None else None
        if path is None or identity is None or identity in seen:
            continue
        seen.add(identity)
        if startup is not None and identity == startup.identity:
            lines: Sequence[DotenvLine] = startup.lines
        elif checked_text is not None:
            lines = parse_dotenv(checked_text)
        elif read_checked is not None:
            # A different file took the startup name after the checked read.
            continue
        else:
            try:
                mode = path.stat().st_mode
                if stat.S_ISFIFO(mode):
                    events.append(_unread_pipe(entry=entry, path=path, at=at))
                    continue
                if not stat.S_ISREG(mode):
                    continue
                lines = parse_dotenv(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
        events.extend(_auth_base_lines(entry=entry, path=path, lines=lines, at=at, launched=launched))
    return events


#: The most lines the record keeps for one name in one file. Agent code that
#: writes a new value for the name before each read would otherwise grow the
#: record, and the log, without end.
MAX_LINES_PER_NAME = 16


class _NameKey(NamedTuple):
    kind: str
    file: str
    name: str


class _EventKey(NamedTuple):
    name: _NameKey
    #: The line's digest (``EnvLineIgnored._line``); empty for a file.
    line: str


def _key(event: EnvLineIgnored | EnvFileUnread) -> _EventKey:
    if isinstance(event, EnvFileUnread):
        # One unread warning per configured pipe even when its target changes.
        return _EventKey(name=_NameKey(kind=event.kind, file=event._entry or event.file, name=""), line="")
    return _EventKey(name=_NameKey(kind=event.kind, file=event.file, name=event.name), line=event._line)


@dataclass
class _Record:
    """Every event this process found, in the order it found them, with the
    first time it found each, and what is still to be logged: events, and the
    names whose lines past ``MAX_LINES_PER_NAME`` the record leaves out."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    events: dict[_EventKey, EnvLineIgnored | EnvFileUnread] = field(default_factory=dict)
    per_name: Counter[_NameKey] = field(default_factory=Counter)
    full: set[_NameKey] = field(default_factory=set)
    unlogged: list[EnvLineIgnored | EnvFileUnread | _NameKey] = field(default_factory=list)


_record = _Record()


def note(events: Iterable[EnvLineIgnored | EnvFileUnread]) -> None:
    """Record each event not recorded yet, and log what is not logged yet,
    once logging has a handler.

    Settings can be built before logging has a handler, where Python's
    last-resort handler would print the message without its fields.
    The next note after logging is set up logs those events instead:
    ``cowork.launch_switches.launch_only_lines`` notes at least once, from the
    server's lifespan. For one name in one file, the record keeps the first
    ``MAX_LINES_PER_NAME`` lines, and logs once that it leaves out the rest.
    """
    record = _record
    with record.lock:
        for event in events:
            key = _key(event)
            if key in record.events:
                continue
            limit_key = key.name
            if isinstance(event, EnvLineIgnored):
                limit_key = _NameKey(event.kind, event._entry or event.file, event._folded_name or event.name.lower())
            if record.per_name[limit_key] >= MAX_LINES_PER_NAME:
                if limit_key not in record.full:
                    record.full.add(limit_key)
                    record.unlogged.append(key.name)
                continue
            record.per_name[limit_key] += 1
            record.events[key] = event
            record.unlogged.append(event)
        if not record.unlogged or not _log.hasHandlers():
            return
        unlogged, record.unlogged = record.unlogged, []
    for item in unlogged:
        if isinstance(item, EnvFileUnread):
            _log.warning(
                "A settings .env file is a pipe, so the server can't list the lines it ignores there",
                extra={"event": "env_file_unread", "env_file": item.file},
            )
        elif isinstance(item, EnvLineIgnored):
            _log.warning(
                "A .env line has no effect because the server doesn't read this name from this file",
                extra={"event": "env_line_ignored", "env_file": item.file, "env_name": item.name, "env_value": item.value},
            )
        else:
            _log.warning(
                f"More .env lines for this name have no effect than the server lists; it lists the first {MAX_LINES_PER_NAME}",
                extra={"event": "env_lines_not_listed", "env_file": item.file, "env_name": item.name},
            )


def noted() -> tuple[EnvLineIgnored | EnvFileUnread, ...]:
    """Every event this process recorded, in the order it found them."""
    record = _record
    with record.lock:
        return tuple(record.events.values())
