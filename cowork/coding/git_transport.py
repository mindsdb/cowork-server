from __future__ import annotations

import re
from urllib.parse import urlparse

_WINDOWS_ABSOLUTE = re.compile(r"^[A-Za-z]:[\\/]")
SCP_REMOTE = re.compile(r"^[A-Za-z0-9._-]+@([A-Za-z0-9.-]+):([^\s]+)$")
_INVALID_REF = re.compile(r"[\x00-\x20\x7f~^:?*\[\\]|\.\.|@\{")
ALLOWED_GIT_PROTOCOLS = "file:https:ssh"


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
