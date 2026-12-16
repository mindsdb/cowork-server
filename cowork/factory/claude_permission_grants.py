"""Describe a permission request as the card shows it. An Allow on the card lets only this run."""

from __future__ import annotations

import json
import posixpath
import re
import shlex
from urllib.parse import urlsplit

from pydantic import JsonValue

from cowork.coding.redaction import REDACTED, redact_text, sanitize
from cowork.factory.ask_answers import GRANT_MAX_CHARS, withheld_grant
from cowork.factory.ask_records import Grant, GrantArgument
from cowork.factory.claude_hook_decisions import DIALOG_TOOLS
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


def displayable_tool_command(value: object) -> str | None:
    """A command a tool ran, as tool history may keep it, or None when it is too long or may carry a credential."""
    command = _text(value)
    return None if command is None or may_carry_credential(command) else command


def may_carry_credential(command: str) -> bool:
    """Whether a command names a credential option, a URL with a user name, or a client that takes a password.

    Text ``shlex`` can't split, such as a heredoc with an apostrophe in a
    comment, gets the same checks with its whole text as one argument. That
    text, and each argument that holds white space, such as the script of
    ``bash -c``, is a script a shell reads again, so each is checked again
    without its quotes and backslashes. A quoted ``"curl"``, an escaped
    ``c\\url`` or a split ``my"sql"`` then still reaches its check.
    """
    if redact_text(command) != command or REDACTED in command:
        return True
    try:
        arguments = shlex.split(command)
        scripts = [argument for argument in arguments if any(character.isspace() for character in argument)]
    except ValueError:
        arguments = scripts = [command]
    arguments = [*arguments, *(re.sub(r"[\"'\\]", "", script) for script in scripts)]
    # An argument may itself be a shell command, for example the body of sh -c.
    if any(_CREDENTIAL_OPTION.search(arg) for arg in arguments):
        return True
    if any(_URL_USERINFO.search(arg) for arg in arguments):
        return True
    if any(_PASSWORD_CLIENT.search(arg) for arg in arguments):
        # Preserve the common health check when it has no extra arguments.
        redis_ping = (
            len(arguments) == 2
            and posixpath.basename(arguments[0]).lower() in {"redis-cli", "valkey-cli"}
            and arguments[1].upper() == "PING"
        )
        if not redis_ping:
            return True
    curl_invocations = [arg for arg in arguments if _CURL_COMMAND.search(arg)]
    # A shell can interpret a nested curl invocation a second time. Its
    # credential options are not separate arguments at this boundary.
    if any(re.search(r"[\s;&|()]", arg) for arg in curl_invocations):
        return True
    return bool(curl_invocations) and not all(_curl_displayable(arg) for arg in arguments)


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


def command_grant(*, command: object, arguments: list[GrantArgument] | None = None) -> Grant | None:
    """The grant of a shell command: its whole text, or why the card can't show it. None for an input with no command."""
    if not isinstance(command, str) or not command.strip():
        return None
    grant = Grant(type="command", command=command, arguments=arguments or [])
    if len(command) > GRANT_MAX_CHARS or "[truncated]" in command:
        return withheld_grant(grant=grant, why="too_long")
    if _unprintable(command):
        return withheld_grant(grant=grant, why="unprintable")
    return withheld_grant(grant=grant, why="credential") if may_carry_credential(command) else grant


#: The lines of a Codex patch that name a file it adds, changes, deletes or moves a file to.
_PATCH_FILE = re.compile(r"^\*\*\* (?:Add File|Update File|Delete File|Move to): (.+)$", re.MULTILINE)


def patch_grant(patch: object) -> Grant | None:
    """The grant of a Codex ``apply_patch``: every file it touches and the whole patch, or why the card can't show
    it. None for an input that isn't a patch."""
    if not isinstance(patch, str) or not patch.startswith("*** Begin Patch"):
        return None
    paths = list(dict.fromkeys(match.strip() for match in _PATCH_FILE.findall(patch)))
    if not paths:
        return None
    grant = Grant(type="file_write", paths=paths, patch=patch)
    if len(patch) > GRANT_MAX_CHARS:
        return withheld_grant(grant=grant, why="too_long")
    if _unprintable(patch):
        return withheld_grant(grant=grant, why="unprintable")
    return withheld_grant(grant=grant, why="credential") if redact_text(patch) != patch else grant


def _unprintable(text: str) -> bool:
    """Whether the text holds a character the card can't show, such as an escape that could redraw a line."""
    return any(not character.isprintable() and character not in "\n\t" for character in text)


def _tool_grant(*, tool: str, fields: dict[str, JsonValue]) -> Grant:
    """A tool call with every argument by its name, since any field can carry a destination or an operation."""
    values = {name: value if isinstance(value, str) else json.dumps(value, ensure_ascii=False) for name, value in fields.items()}
    grant = Grant(type="mcp_tool" if tool.startswith("mcp__") else "other", tool_name=tool,
                  arguments=[GrantArgument(name=name, value=value) for name, value in values.items()])
    if any(_unprintable(text) for pair in values.items() for text in pair):
        return withheld_grant(grant=grant, why="unprintable")
    if may_carry_credential(values.get("command", "")) or any(_URL_USERINFO.search(value) for value in values.values()):
        return withheld_grant(grant=grant, why="credential")
    return grant


def permission_grant(payload: PermissionRequest) -> Grant | None:
    """What an Allow lets run, as the card shows it, or None for a request the card can't describe."""
    tool, fields = payload.tool_name, payload.tool_input
    if tool == "Bash":
        unsandboxed = bool(fields.get("dangerouslyDisableSandbox"))
        return command_grant(command=fields.get("command"), arguments=[
            GrantArgument(name="dangerouslyDisableSandbox", value="true")] if unsandboxed else None)
    if tool in {"Write", "Edit", "MultiEdit", "NotebookEdit"}:
        path = _text(fields.get("notebook_path" if tool == "NotebookEdit" else "file_path"))
        return Grant(type="file_write", paths=[path]) if path else None
    if tool == "WebFetch":
        host, url = _host(fields.get("url")), _text(fields.get("url"))
        return Grant(type="network", hosts=[host], arguments=[GrantArgument(name="url", value=url)]) if host and url else None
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
    return _tool_grant(tool=tool, fields=fields)
