"""A shell command as the agent wrote it, without the login-shell wrapper Codex runs it in."""

import posixpath
import re
import shlex

from cowork.coding.redaction import REDACTED
from cowork.factory.claude_permission_grants import displayable_command

_SHELLS = frozenset({"sh", "bash", "zsh", "dash", "ksh"})
#: ``-c`` with any other single-letter options beside it, such as ``-lc``.
_COMMAND_OPTION = re.compile(r"-[a-z]*c[a-z]*")


def unwrapped_command(command: str) -> str:
    """``/bin/zsh -lc 'make test'`` as ``make test``.

    Only a known shell, one option word holding ``c`` and one command
    argument count as the wrapper. Any other command, or one ``shlex`` can't
    split, comes back with its surrounding space removed.
    """
    text = command.strip()
    try:
        words = shlex.split(text)
    except ValueError:
        return text
    if len(words) == 3 and posixpath.basename(words[0]) in _SHELLS and _COMMAND_OPTION.fullmatch(words[1]):
        return words[2].strip()
    return text


def shown_command(command: str) -> str:
    """The unwrapped command, or ``REDACTED`` when ``displayable_command`` refuses to show it."""
    unwrapped = unwrapped_command(command)
    return unwrapped if displayable_command(unwrapped) is not None else REDACTED
