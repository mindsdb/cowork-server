"""A shell command as the agent wrote it, without the login-shell wrapper Codex runs it in."""

import posixpath
import re
import shlex

from cowork.coding.redaction import REDACTED
from cowork.factory.claude_permission_grants import displayable_tool_command

_SHELLS = frozenset({"sh", "bash", "zsh", "dash", "ksh"})
#: ``-c`` with any other single-letter options beside it, such as ``-lc``.
_COMMAND_OPTION = re.compile(r"-[a-z]*c[a-z]*")
#: The characters ``shlex`` reads as operators. A newline is one too: it ends a command.
_OPERATOR_CHARACTERS = "();<>|&\n"
#: The operators that keep a failure's exit code: ``&&`` and the redirections that hold ``&`` or ``|``.
_CHAIN_OPERATORS = frozenset({"&&", ">&", "<&", "&>", "&>>", ">|"})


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
    """The unwrapped command, or ``REDACTED`` when ``displayable_tool_command`` refuses to show it."""
    unwrapped = unwrapped_command(command)
    return unwrapped if displayable_tool_command(unwrapped) is not None else REDACTED


def can_hide_a_failure(command: str) -> bool:
    """Whether the command's exit code could be 0 although a part of it failed.

    Only a simple command, or a chain joined by ``&&`` such as
    ``cd web && npm test``, passes. An operator inside a quoted word doesn't
    count; a word that is only quoted operators, such as the ``'|'`` of
    ``grep '|'``, reads as an operator. Text ``shlex`` can't split can't be
    checked, so it counts.
    """
    lexer = shlex.shlex(command.strip(), posix=True, punctuation_chars=_OPERATOR_CHARACTERS)
    lexer.whitespace = " \t\r"
    # A comment would swallow the newline after it.
    lexer.commenters = ""
    try:
        tokens = list(lexer)
    except ValueError:
        return True
    operators = [token for token in tokens if set(token) <= set(_OPERATOR_CHARACTERS)]
    return any(token not in _CHAIN_OPERATORS and any(character in token for character in "|;&\n")
               for token in operators)
