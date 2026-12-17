"""Conservative, task-local matching for remembered command approvals.

This is deliberately not a shell interpreter. Only literal, single POSIX
commands qualify; shell expressions and other shells still require approval.
Never send an execpolicy amendment to Codex: it writes to the shared home.
"""
from __future__ import annotations

import hashlib
import json
import posixpath
import re
import shlex
from dataclasses import dataclass
from typing import Literal


_LITERAL_COMMAND = re.compile(r"[A-Za-z0-9_./:=@%+,\- '\"]+")
_SHELLS = {"bash", "zsh", "/bin/bash", "/bin/zsh", "/usr/bin/bash", "/usr/bin/zsh"}
#: The longest command an approval card shows in full, and the longest a remembered rule matches.
APPROVAL_DETAIL_CHARS = 8_192

#: Why allowing every command that starts with a rule allows more than its words suggest. A card that offers the rule
#: shows the warning and asks a second click for it.
CommandWarning = Literal[
    # A program that runs whatever code it is given, such as ``python3 *``.
    "any_code",
    # Scripts the agent can edit before it runs them, such as ``npm run *``.
    "editable_scripts",
]
#: Programs that run whatever code or program they are handed.
_ANY_CODE = re.compile(
    r"(?:sh|bash|dash|ash|zsh|fish|ksh|csh|tcsh|python(?:w|[0-9.]+)?|pypy[0-9.]*|node(?:js)?|deno|bun|bunx|ruby|"
    r"perl|php|lua[0-9.]*|pwsh|powershell|cmd|osascript|env|exec|sudo|doas|command|xargs|nohup|time|timeout|nice|"
    r"npx|pnpx|uvx|pipx|uv|poetry|pipenv|eval|source)(?:\.exe)?",
    re.IGNORECASE,
)
_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")
#: Programs that run scripts named in a file the agent can edit, such as package.json's scripts or a Makefile.
_EDITABLE_SCRIPTS = re.compile(
    r"(?:npm|pnpm|yarn|make|gmake|just|rake|gradle|gradlew|mvn|mvnw|cargo|go|tox|nox|task)(?:\.exe)?", re.IGNORECASE,
)
#: Their subcommands that only read and run no script, so a rule such as ``npm view *`` warns of nothing. A rule
#: with any other subcommand, a flag before it, or none keeps the warning.
_READS_ONLY = {
    "npm": frozenset({"view", "info", "show", "ls", "list", "outdated", "search", "help", "whoami", "ping", "explain", "why"}),
    "pnpm": frozenset({"view", "info", "ls", "list", "outdated", "help", "why"}),
    "yarn": frozenset({"info", "list", "outdated", "help", "why"}),
    "cargo": frozenset({"tree", "metadata", "search", "help", "pkgid", "locate-project", "version"}),
    "go": frozenset({"version", "env", "doc", "help"}),
}


def command_warning(prefix: str) -> CommandWarning | None:
    """The warning for allowing every command that starts with ``prefix``: one whose program runs code it is
    handed, or scripts the agent can edit. Assignments before the program, as in ``NODE_ENV=test npm test``, don't
    change the program."""
    words = [word for word in prefix.split() if not _ASSIGNMENT.match(word)]
    program = posixpath.basename(words[0]) if words else ""
    if _ANY_CODE.fullmatch(program):
        return "any_code"
    if not _EDITABLE_SCRIPTS.fullmatch(program):
        return None
    reads_only = _READS_ONLY.get(program.lower().removesuffix(".exe"), frozenset())
    return None if len(words) > 1 and words[1] in reads_only else "editable_scripts"


@dataclass(frozen=True)
class CommandRule:
    context: tuple[str, ...]
    command: tuple[str, ...]
    prefix: tuple[str, ...]

    def _key(self, prefix: tuple[str, ...]) -> str:
        # Rules may contain credentials. Persist only their fingerprints, not
        # raw command arguments, and bind them to their execution context.
        payload = json.dumps(["command-approval-v1", self.context, prefix])
        return hashlib.sha256(payload.encode()).hexdigest()

    @property
    def grant(self) -> str:
        return self._key(self.prefix)

    def matches(self, grants: list[str]) -> bool:
        known = set(grants)
        return any(self._key(self.command[:size]) in known for size in range(1, len(self.command) + 1))


def command_rule(method: str, params: dict) -> CommandRule | None:
    """Accept an engine-proposed prefix only for an unambiguous literal command.

    A proposal alone is not proof that the whole command matches: the engine
    can suggest a rule for just one segment of a compound shell expression.
    Refuse expressions, redirects, expansions, env assignments and extra
    permission requests instead of trying to reproduce the engine's parser.
    """
    if method != "item/commandExecution/requestApproval":
        return None
    if any(params.get(key) for key in (
        "additionalPermissions", "networkApprovalContext", "proposedNetworkPolicyAmendments", "approvalId",
    )):
        return None
    command, cwd = params.get("command"), params.get("cwd")
    environment = params.get("environmentId", "local")
    prefix = params.get("proposedExecpolicyAmendment", params.get("proposedExecPolicyAmendment"))
    if not isinstance(command, str) or len(command) > 8192 or not isinstance(cwd, str) or not cwd:
        return None
    if environment != "local" or not isinstance(prefix, list) or not 0 < len(prefix) <= 32:
        return None
    if any(not isinstance(word, str) or not word for word in prefix):
        return None
    try:
        outer = shlex.split(command)
        # Codex renders commandExecution requests as the actual shell argv.
        # Do not guess PowerShell/cmd quoting or accept arbitrary shell flags.
        if len(outer) != 3 or outer[0] not in _SHELLS or outer[1] not in {"-c", "-lc"}:
            return None
        if not _LITERAL_COMMAND.fullmatch(outer[2]):
            return None
        words = tuple(shlex.split(outer[2]))
    except ValueError:
        return None
    if not words or len(words) > 128 or "=" in words[0] or words[:len(prefix)] != tuple(prefix):
        return None
    return CommandRule((cwd, environment, *outer[:2]), words, tuple(prefix))
