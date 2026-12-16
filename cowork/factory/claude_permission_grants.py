"""Describe a Claude Code permission request and translate a confirmed window answer."""

from __future__ import annotations

import posixpath
import re
import shlex
from urllib.parse import urlsplit

from cowork.coding.command_approvals import literal_command_prefix
from cowork.coding.redaction import REDACTED, sanitize
from cowork.factory.ask_answers import _INTERPRETER, PermissionAnswer, actionable_grant
from cowork.factory.ask_records import Grant
from cowork.factory.claude_hook_decisions import DIALOG_TOOLS, AddRules, AllowedRule, HookAnswer, PermissionDecision
from cowork.factory.contract import ASKED_COMMANDS
from cowork.factory.hook_inputs import PermissionRequest


def _text(value: object) -> str | None:
    if not isinstance(value, str) or not value.strip() or sanitize(value) != value:
        return None
    if REDACTED in value or "[truncated]" in value:
        return None
    if any(not char.isprintable() and char not in "\n\t" for char in value):
        return None
    return value


_CREDENTIAL_OPTION = re.compile(
    r"(?<![\w-])--?(?:[a-z0-9]+[-_])*"
    r"(?:pass(?:word|wd|phrase)?|token|secret|api[-_]?key|credentials?|cookie|authorization|bearer)"
    r"(?![\w-])",
    re.IGNORECASE,
)
_URL_USERINFO = re.compile(r"[a-z][a-z0-9+.\-]*://[^/\s?#@]*@", re.IGNORECASE)
_CURL_COMMAND = re.compile(r"(?:^|[\s/;&|()])curl(?:\.exe)?(?=\s|$)", re.IGNORECASE)
# These clients accept passwords as positional arguments or short switches.
# Their arguments cannot be screened by looking for credential field names.
_PASSWORD_CLIENT = re.compile(
    r"(?<![\w.-])(?:redis-cli|valkey-cli|mysql(?:admin)?|mariadb(?:-admin)?|sshpass)(?:\.exe)?(?![\w.-])",
    re.IGNORECASE,
)
_CURL_CREDENTIAL_OPTIONS = {
    "--user", "--proxy-user", "--cert", "--proxy-cert", "--tlsuser", "--tlspassword",
    "--proxy-tlsuser", "--proxy-tlspassword", "--ftp-account", "--login-options",
}
# Handle common short switches explicitly. Unknown switches keep the grant
# in the terminal, including when they appear in a curl short-option group.
_CURL_NO_VALUE = frozenset("046fgGiIkLOqsSvV")
_CURL_WITH_VALUE = frozenset("AdDFHmorTwxX")


def _curl_displayable(argument: str) -> bool:
    if argument.startswith("--"):
        return argument.partition("=")[0] not in _CURL_CREDENTIAL_OPTIONS
    if argument.startswith("-"):
        for option in argument[1:]:
            if option in _CURL_WITH_VALUE:
                # The rest of this argument, if present, is the option's value.
                return True
            if option not in _CURL_NO_VALUE:
                return False
    return True


def displayable_command(value: object) -> str | None:
    command = _text(value)
    if command is None:
        return None
    # The text redactor handles labelled assignments. A separate shell argument
    # has no label of its own, so omit the entire grant before making a rule.
    try:
        shlex.split(command)
    except ValueError:
        return None
    return displayable_tool_command(command)


def displayable_tool_command(value: object) -> str | None:
    """A command a tool ran, as tool history may keep it, or None when it may carry a credential.

    Unlike a grant, it needs no separate arguments. Text ``shlex`` can't
    split, such as a heredoc with an apostrophe in a comment, gets the same
    checks with its whole text as one argument. That text, and each argument
    that holds white space, such as the script of ``bash -c``, is a script a
    shell reads again, so each is checked again without its quotes and
    backslashes. A quoted ``"curl"``, an escaped ``c\\url`` or a split
    ``my"sql"`` then still reaches its check.
    """
    command = _text(value)
    if command is None:
        return None
    try:
        arguments = shlex.split(command)
        scripts = [argument for argument in arguments if any(character.isspace() for character in argument)]
    except ValueError:
        arguments = scripts = [command]
    arguments = [*arguments, *(re.sub(r"[\"'\\]", "", script) for script in scripts)]
    # An argument may itself be a shell command, for example the body of sh -c.
    if any(_CREDENTIAL_OPTION.search(arg) for arg in arguments):
        return None
    if any(_URL_USERINFO.search(arg) for arg in arguments):
        return None
    if any(_PASSWORD_CLIENT.search(arg) for arg in arguments):
        # Preserve the common health check when it has no extra arguments.
        redis_ping = (
            len(arguments) == 2
            and posixpath.basename(arguments[0]).lower() in {"redis-cli", "valkey-cli"}
            and arguments[1].upper() == "PING"
        )
        if not redis_ping:
            return None
    curl_invocations = [arg for arg in arguments if _CURL_COMMAND.search(arg)]
    # A shell can interpret a nested curl invocation a second time. Its
    # credential options are not separate arguments at this boundary.
    if any(re.search(r"[\s;&|()]", arg) for arg in curl_invocations):
        return None
    if curl_invocations and not all(_curl_displayable(arg) for arg in arguments):
        return None
    return command


def _exact_rule(command: str) -> str | None:
    # Claude's rule content is a separate language from shell quoting. Only
    # offer the whole command when every token is literal in both languages.
    if not re.fullmatch(r"[A-Za-z0-9._/+@%:,=\-]+(?: [A-Za-z0-9._/+@%:,=\-]+)*", command):
        return None
    words = command.split(" ")
    if _INTERPRETER.fullmatch(posixpath.basename(words[0])) or literal_command_prefix(command, words) is None:
        return None
    # Each Factory launch asks before ``git push`` and gh's writes, and an ask rule wins over an allow rule, so a
    # remembered allow there would never take effect. gh's reads keep it.
    if any(_asked(command, words=asked) for asked in ASKED_COMMANDS):
        return None
    return f"Bash({command})"


def _asked(command: str, *, words: tuple[str, ...]) -> bool:
    """Whether the launch's ask rules for ``words`` match ``command``, in the forms cowork's
    src/main/factory/ask-rules.ts writes them: the words in order, any of them after a global option, which starts
    with ``-`` and may run on to the next word, and then anything."""
    gaps = "".join(rf"(?: -.*)? {re.escape(word)}" for word in words[1:])
    return re.fullmatch(rf"{re.escape(words[0])}{gaps}(?: .*)?", command) is not None


def _host(value: object) -> str | None:
    url = _text(value)
    if not url or any(char.isspace() or char == "\\" for char in url):
        return None
    try:
        parsed = urlsplit(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username is not None:
            return None
        # Accessing port validates its syntax and range. Keep brackets and
        # any explicit port in the displayed authority.
        _ = parsed.port
    except ValueError:
        return None
    return parsed.netloc


def permission_grant(payload: PermissionRequest) -> Grant | None:
    """Return the concrete scope the card can display, or leave the ask to the terminal."""
    tool, fields = payload.tool_name, payload.tool_input
    if tool == "Bash":
        command = displayable_command(fields.get("command"))
        if not command or fields.get("dangerouslyDisableSandbox"):
            return None
        return Grant(type="command", command=command, remember=_exact_rule(command))
    if tool in {"Write", "Edit", "MultiEdit", "NotebookEdit"}:
        path = _text(fields.get("notebook_path" if tool == "NotebookEdit" else "file_path"))
        return Grant(type="file_write", paths=[path]) if path else None
    if tool == "WebFetch":
        host = _host(fields.get("url"))
        return Grant(type="network", hosts=[host]) if host else None
    if tool in {"Read", "Grep", "Glob"}:
        path = _text(fields.get("file_path") if tool == "Read" else fields.get("path", payload.cwd))
        if not path or not (posixpath.isabs(path) or posixpath.isabs(payload.cwd or "")):
            return None
        absolute = posixpath.normpath(posixpath.join(payload.cwd or "", path))
        if absolute == "/net" or absolute.startswith(("/net/", "//")):
            return None
        return Grant(type="other", tool_name=tool, paths=[path])
    if tool in DIALOG_TOOLS or not _text(tool):
        return None
    # An unfamiliar schema can carry a destination or operation in any
    # field. Only recognize inputs whose complete scope fits the Grant.
    if fields.keys() - {"command", "file_path", "path", "url"}:
        return None
    readers = {"url": _host, "command": displayable_command}
    detail = {key: readers.get(key, _text)(value) for key, value in fields.items()}
    if not detail or any(value is None for value in detail.values()):
        return None
    return Grant(
        type="mcp_tool" if tool.startswith("mcp__") else "other",
        tool_name=tool,
        command=detail.get("command"),
        paths=[item for key in ("file_path", "path") if (item := detail.get(key))],
        hosts=[host] if (host := detail.get("url")) else [],
    )


def hook_decision(grant: Grant, answer: PermissionAnswer) -> HookAnswer | None:
    """Only a decision the displayed grant supports, or None, which leaves the dialog to the terminal."""
    if not actionable_grant(grant):
        return None
    rules = None
    if answer.decision == "allow_rule":
        if (
            grant.type != "command" or not grant.command or not grant.remember
            or grant.remember != answer.rule or grant.remember != _exact_rule(grant.command)
        ):
            return None
        rules = [AddRules(rules=[AllowedRule(tool_name="Bash", rule_content=grant.remember[5:-1])])]
    elif answer.rule is not None:
        return None
    if answer.decision == "deny":
        return HookAnswer.of(PermissionDecision(behavior="deny"))
    return HookAnswer.of(PermissionDecision(behavior="allow", updated_permissions=rules))
