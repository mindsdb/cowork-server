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
from typing import Literal, NamedTuple


_LITERAL_COMMAND = re.compile(r"[A-Za-z0-9_./:=@%+,\- '\"]+")
_SHELLS = {"bash", "zsh", "/bin/bash", "/bin/zsh", "/usr/bin/bash", "/usr/bin/zsh"}
#: The longest command an approval card shows in full, and the longest a remembered rule matches.
APPROVAL_DETAIL_CHARS = 8_192
#: Request fields that ask for more than running the command: extra
#: permissions, network access, a network policy change or a nested approval.
_BEYOND_THE_COMMAND = ("additionalPermissions", "networkApprovalContext", "proposedNetworkPolicyAmendments", "approvalId")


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
#: Programs that run scripts named in a file the agent can edit, such as package.json's scripts or a Makefile, and
#: test runners, which run the test files and their setup, such as ``conftest.py``.
_EDITABLE_SCRIPTS = re.compile(
    r"(?:npm|pnpm|yarn|make|gmake|just|rake|gradle|gradlew|mvn|mvnw|cargo|go|tox|nox|task|"
    r"pytest|py\.test|jest|vitest|mocha|rspec|phpunit|ctest)(?:\.exe)?",
    re.IGNORECASE,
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


class ShellArgv(NamedTuple):
    shell: str
    flag: str
    script: str


def shell_argv(command: str) -> ShellArgv | None:
    """Split Codex's ``<shell> -c|-lc '<script>'`` wrapper, or None for any other form.

    Codex renders commandExecution requests as the actual shell argv. Do not
    guess PowerShell/cmd quoting or accept arbitrary shell flags.
    """
    try:
        outer = shlex.split(command)
    except ValueError:
        return None
    if len(outer) != 3 or outer[0] not in _SHELLS or outer[1] not in {"-c", "-lc"}:
        return None
    return ShellArgv(*outer)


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


def asks_beyond_the_command(params: dict) -> bool:
    """Whether a command approval also asks for permissions, network access or another approval."""
    return any(params.get(key) for key in _BEYOND_THE_COMMAND)


def runs_only_the_command(method: str, params: dict) -> bool:
    """Whether approving this request runs its ``command`` string, all of it on the card, and nothing else.

    The command fits on the card, the request asks for nothing beyond it, and
    it runs in the local environment.
    """
    command = params.get("command")
    return ("commandExecution" in method and isinstance(command, str) and 0 < len(command) <= APPROVAL_DETAIL_CHARS
            and not asks_beyond_the_command(params) and params.get("environmentId", "local") == "local")


def literal_command_prefix(command: str, prefix: list[str]) -> tuple[str, ...] | None:
    """Match literal arguments to a command, declining ambiguous shell forms."""
    if not 0 < len(command) <= APPROVAL_DETAIL_CHARS or not _LITERAL_COMMAND.fullmatch(command):
        return None
    if not 0 < len(prefix) <= 32 or any(not isinstance(word, str) or not word for word in prefix):
        return None
    try:
        words = tuple(shlex.split(command))
    except ValueError:
        return None
    if not words or len(words) > 128 or "=" in words[0] or words[:len(prefix)] != tuple(prefix):
        return None
    return words


def command_rule(method: str, params: dict) -> CommandRule | None:
    """Accept an engine-proposed prefix only for an unambiguous literal command.

    A proposal alone is not proof that the whole command matches: the engine
    can suggest a rule for just one segment of a compound shell expression.
    Refuse expressions, redirects, expansions, env assignments and extra
    permission requests instead of trying to reproduce the engine's parser.
    """
    if method != "item/commandExecution/requestApproval":
        return None
    if asks_beyond_the_command(params):
        return None
    command, cwd = params.get("command"), params.get("cwd")
    environment = params.get("environmentId", "local")
    prefix = params.get("proposedExecpolicyAmendment", params.get("proposedExecPolicyAmendment"))
    if not isinstance(command, str) or len(command) > APPROVAL_DETAIL_CHARS or not isinstance(cwd, str) or not cwd:
        return None
    if environment != "local" or not isinstance(prefix, list):
        return None
    outer = shell_argv(command)
    if outer is None:
        return None
    words = literal_command_prefix(outer.script, prefix)
    if words is None:
        return None
    return CommandRule((cwd, environment, outer.shell, outer.flag), words, tuple(prefix))
