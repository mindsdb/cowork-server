"""The rule Claude Code's own Bash prompt offers to keep, which its PermissionRequest payload doesn't carry.

Claude Code 2.1.348 hands the hook ``permission_suggestions``, but its prompt builds its "don't ask again" row from
the command's own text. For one command the prompt keeps a prefix of it: ``python3 -c 'print(1)'`` offers
``python3 *``, where the payload suggests the exact command. For a compound command the prompt lists the payload's
rules, within two caps, and past them a prefix of the first command. A command with a line longer than 4096
characters offers only Yes and No.

Every list and cap here was read off 2.1.348's prompts, 438 of them, and none comes in the payload. They belong to
that release: recheck them on each release Cowork moves to
(tests/factory/fixtures/claude_2_1_348_bash_prompts.json).
"""

from __future__ import annotations

import json
import re
import shlex
from typing import Final

#: Programs whose prompt keeps the whole command, never a prefix.
_EXACT: Final = frozenset({
    "bash", "sh", "zsh", "fish", "dash", "ksh", "csh", "tcsh", "mksh", "busybox", "pwsh", "powershell", "cmd",
    "env", "sudo", "doas", "su", "pkexec", "runuser", "nohup", "time", "timeout", "nice", "stdbuf", "noglob",
    "command", "xargs",
})
#: How many words a prefix keeps, by its program and first argument, then by its program. Any other keeps 2.
_DEPTH: Final = {"docker": 3, "kubectl": 3, "dotnet": 3, "aws": 4, "az": 4, "gcloud": 4, "gcloud compute": 6,
                 "gcloud beta": 6}
_DEFAULT_DEPTH = 2
#: The longest rule a compound command's prompt lists, as the prompt shows it (``_shown``).
RULE_CAP: Final = 216
#: The longest list of rules a compound command's prompt shows, joined as the prompt joins them.
LIST_CAP: Final = 160
#: A command with a longer line offers only Yes and No: no rule, no folder and no auto mode.
LINE_CAP: Final = 4096
#: An assignment before the program, kept as typed, quotes and all.
_ENV_WORD = re.compile(r"""\s*([A-Za-z_][A-Za-z0-9_]*=(?:'[^']*'|"(?:\\.|[^"\\])*"|[^\s'"])*)""")
_URL = re.compile(r"[a-z][a-z0-9+.-]*://")


def offers_choices(command: str) -> bool:
    """Whether the prompt offers anything beyond Yes and No for ``command``."""
    return all(len(line) <= LINE_CAP for line in command.split("\n"))


def _first_split(command: str) -> int | None:
    """Where the first unquoted ``&&``, ``||``, ``;``, ``|``, ``&`` or line break splits ``command``, or None for
    one command. A heredoc's body, after the first ``<<``, splits nothing."""
    text = command.split("<<", 1)[0]
    quote: str | None = None
    index = 0
    while index < len(text):
        char = text[index]
        if quote is not None:
            if char == "\\" and quote == '"':
                index += 1
            elif char == quote:
                quote = None
        elif char in "'\"":
            quote = char
        elif char == "\\":
            index += 1
        elif char in ";|\n":
            return index
        elif char == "&" and text[index - 1:index] not in (">", "<") and text[index + 1:index + 2] != ">":
            # ``2>&1`` and ``&>`` redirect output, and split nothing.
            return index
        index += 1
    return None


def command_parts(command: str) -> list[str]:
    """``command``'s commands in order, split where ``_first_split`` splits it."""
    parts = []
    rest = command
    while (split := _first_split(rest)) is not None:
        parts.append(rest[:split])
        rest = rest[split:].lstrip("&|;\n")
    parts.append(rest)
    return [part.strip() for part in parts if part.strip()]


def _ends_prefix(word: str) -> bool:
    """A flag, a path, a URL or a file name ends a prefix: a dot after the first character and before the last,
    with no colon after it."""
    if word.startswith("-") or "/" in word or _URL.match(word):
        return True
    dot = word.rfind(".")
    return 0 < dot < len(word) - 1 and ":" not in word[dot + 1:]


def prompt_prefix(command: str) -> str | None:
    """The rule the prompt keeps for one command: the whole command for a program in ``_EXACT``, else its
    assignments, its program and its first plain arguments, then `` *``. None when its words don't parse."""
    head = command.split("<<", 1)[0]
    assignments = []
    start = 0
    while match := _ENV_WORD.match(head, start):
        assignments.append(match[1])
        start = match.end()
    try:
        words = shlex.split(head[start:], posix=True)
    except ValueError:
        return None
    if not words:
        return None
    program, arguments = words[0], words[1:]
    if program in _EXACT:
        return command
    depth = _DEPTH.get(f"{program} {arguments[0]}" if arguments else "", _DEPTH.get(program, _DEFAULT_DEPTH))
    kept = [program]
    for word in arguments:
        if len(kept) >= depth or _ends_prefix(word):
            break
        kept.append(word)
    return " ".join([*assignments, *kept]) + " *"


def _shown(rule: str) -> str:
    """A rule as the prompt lists it: JSON-quoted when it holds a comma, a semicolon or " and ", or starts or ends
    with a double quote."""
    if "," in rule or ";" in rule or " and " in rule or rule.startswith('"') or rule.endswith('"'):
        return json.dumps(rule)
    return rule


def _joined(items: list[str]) -> str:
    if len(items) <= 2:
        return " and ".join(items)
    return ", ".join(items[:-1]) + ", and " + items[-1]


def prompt_rules(command: str, suggested: list[str]) -> list[str]:
    """The Bash rules the prompt's "don't ask again" row keeps for ``command``, given the payload's suggested Bash
    rules, in order. Empty when the payload suggests none, as for ``eval`` or a ``$VAR``."""
    if not suggested:
        return []
    split = _first_split(command)
    if split is None:
        prefix = prompt_prefix(command)
        if prefix is None:
            return []
        # A whole command over several lines, such as ``bash <<'EOF'``, lists the payload's rules instead.
        return suggested if "\n" in prefix else [prefix]
    kept = [rule for rule in suggested if len(_shown(rule)) <= RULE_CAP]
    if kept and len(_joined([_shown(rule) for rule in kept])) <= LIST_CAP:
        return kept
    prefix = prompt_prefix(command[:split].rstrip("&|").strip())
    return [prefix] if prefix is not None else []
