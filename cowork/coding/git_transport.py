from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import NamedTuple
from urllib.parse import urlparse

_WINDOWS_ABSOLUTE = re.compile(r"^[A-Za-z]:[\\/]")
SCP_REMOTE = re.compile(r"^[A-Za-z0-9._-]+@([A-Za-z0-9.-]+):([^\s]+)$")
_INVALID_REF = re.compile(r"[\x00-\x20\x7f~^:?*\[\\]|\.\.|@\{")
ALLOWED_GIT_PROTOCOLS = "file:https:ssh"


class GitConfigEntry(NamedTuple):
    """One Git setting passed in the environment. Git reads it at the command line's scope, after every config file,
    so it overrides them."""

    key: str
    value: str


def with_git_config(*, environment: Mapping[str, str], entries: Sequence[GitConfigEntry]) -> dict[str, str]:
    """``environment`` with ``entries`` added after the ``GIT_CONFIG_KEY_<n>`` and ``GIT_CONFIG_VALUE_<n>`` pairs it
    already holds."""
    count = int(environment.get("GIT_CONFIG_COUNT", "0"))
    added: dict[str, str] = {"GIT_CONFIG_COUNT": str(count + len(entries))}
    for index, entry in enumerate(entries, start=count):
        added[f"GIT_CONFIG_KEY_{index}"] = entry.key
        added[f"GIT_CONFIG_VALUE_{index}"] = entry.value
    return {**environment, **added}


def validate_git_source(value: str) -> str:
    """Accept only inert, explicitly supported Git transports.

    Git's ``ext::`` remote helper executes an arbitrary command.  Repository
    metadata crosses the control/execution-plane boundary, so validation must
    happen both while modelling a project and immediately before cloning it.
    """

    source = value.strip()
    if not source or source.startswith("-") or "\x00" in source or "\n" in source or "\r" in source:
        raise ValueError("repository URL is invalid")
    # Remote helpers use a transport:: prefix. Colons inside an IPv6 HTTPS/SSH
    # authority are not a helper invocation.
    if re.match(r"^[A-Za-z0-9+.-]+::", source):
        raise ValueError("repository URL uses an unsupported Git transport")

    if is_absolute_machine_path(source):
        return source
    if source.startswith("\\\\"):
        raise ValueError("network filesystem repository URLs are not supported")
    if SCP_REMOTE.fullmatch(source):
        return source

    parsed = urlparse(source)
    if parsed.scheme not in {"https", "ssh"} or not parsed.hostname:
        raise ValueError("repository URL must use HTTPS or SSH")
    if parsed.scheme == "https" and (parsed.username or parsed.password):
        raise ValueError("repository credentials must come from a connector, not the URL")
    return source


def is_absolute_machine_path(value: str) -> bool:
    """Whether ``value`` is an absolute path on some computer: rooted at ``/``,
    or a Windows drive path such as ``C:\\work``."""
    return value.startswith("/") or bool(_WINDOWS_ABSOLUTE.match(value))


def is_local_git_source(value: str) -> bool:
    return is_absolute_machine_path(value.strip())


def is_valid_branch_name(name: str) -> bool:
    """Apply Git's check-ref-format --branch rules for literal names without starting Git under the store's write lock."""
    return (
        name != "HEAD"
        and not name.startswith("-")
        and not name.endswith(".")
        and not _INVALID_REF.search(name)
        and all(part and not part.startswith(".") and not part.endswith(".lock") for part in name.split("/"))
    )


#: The options of ``git`` before its command that read the next word as their value, as Git 2.54 parses them.
GIT_OPTIONS_WITH_A_VALUE = frozenset({
    "-C", "-c", "--git-dir", "--work-tree", "--namespace", "--config-env", "--attr-source", "--shallow-file",
})


class GitCommandLine(NamedTuple):
    """A ``git`` command line, split where Git's command starts."""

    #: The options Git reads before its command, with their values, such as ``--no-replace-objects`` and
    #: ``-c core.fsmonitor=false``.
    options: tuple[str, ...]
    #: The command and its own arguments, such as ``("status", "--porcelain")``. Empty when only options follow
    #: ``git``, as in ``git --version``.
    command: tuple[str, ...]


def split_git_command(arguments: Sequence[str]) -> GitCommandLine:
    """``arguments``, the words after ``git``, split into the options before Git's command and the command."""
    position = 0
    while position < len(arguments) and arguments[position].startswith("-"):
        position += 2 if arguments[position] in GIT_OPTIONS_WITH_A_VALUE else 1
    return GitCommandLine(options=tuple(arguments[:position]), command=tuple(arguments[position:]))
