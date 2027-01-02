"""How code and commands name a variable where a secret would stand, such as
``os.environ["TOKEN"]``, ``$TOKEN`` or ``settings.api_key``.

The redactor (``cowork.coding.redaction``) keeps such a reference, since it
holds no secret, and an ask whose text the redactor leaves whole can be
answered in the Inbox. Each pattern takes only a shape no secret has. A value
that could be either, such as ``password=$ecret`` or ``token=slack_token``,
isn't one, so the redactor still removes it.

The patterns are parts of a regular expression that ignores case.
"""
from __future__ import annotations

import re

#: A quote, or the backtick JavaScript quotes with, and the backslashes JSON
#: text escapes it with.
_QUOTE = r"""\\{0,3}["'`]"""
#: The quotes before a value. A shell word may close one string and open the
#: next right before its variable, as in ``'Bearer '"$TOKEN"``.
_OPENING = rf"(?:{_QUOTE}){{0,2}}+"
_EMPTY_STRING = r"""(?:\\{0,3}"\\{0,3}"|\\{0,3}'\\{0,3}'|``)"""
#: The JSON escapes of the whitespace an unquoted value ends at: a line break,
#: a tab, a form feed, a vertical tab or a separator.
ESCAPED_SPACE = r"(?-i:\\(?:[nrtf]|u00(?:0b|1[c-f])))"

#: A run of 16 letters and digits or more may be a key pasted where a name
#: belongs, so no name here holds one.
_NO_KEY = r"(?!\w*[^\W_]{16})"
_NAME = rf"{_NO_KEY}[a-z_]\w*+"
_PATH = rf"{_NAME}(?:\.{_NAME})*+"
_ENV_NAME = rf"{_NO_KEY}(?-i:[A-Z_][A-Z0-9_]*+)(?!\w)"
#: A name that says it holds a credential, such as ``github_token``.
_CREDENTIAL_WORD = r"(?:key|token|secret|password|passwd|pass|pwd|pat|credentials?|cookie|auth)"
_CREDENTIAL_NAME = rf"{_NO_KEY}(?:[a-z_]\w*?)?{_CREDENTIAL_WORD}(?!\w)"
_CREDENTIAL_ENV_NAME = rf"(?=(?-i:[A-Z0-9_]+)(?!\w)){_CREDENTIAL_NAME}"

#: A value read by its name: ``os.environ["X"]``, ``os.getenv("X")``,
#: ``process.env["X"]`` or ``config["api_key"]``. A default is part of it only
#: when it is empty or a name itself.
_READ_CALL = rf"(?:(?:os\.)?getenv|{_NAME}(?:\.{_NAME})*?\.(?:get|fetch))\("
_READ_NAME = rf"{_QUOTE}(?:{_ENV_NAME}|{_CREDENTIAL_NAME}){_QUOTE}"
_LOOKUP = (
    rf"(?:\$?{_PATH}\[{_READ_NAME}\]"
    rf"|{_READ_CALL}{_READ_NAME}(?:,\s*(?:{_EMPTY_STRING}|{_PATH}))?\))"
)
#: A setting read off the object that holds it, as in ``settings.api_key``.
#: Two joined words could be a password, so the object is one that usually
#: holds settings, and the last name says that it holds a credential.
_ATTRIBUTE = (
    rf"(?:(?:process|import\.meta)\.env\.{_ENV_NAME}"
    rf"|(?:self|this|cls|settings|config|cfg|conf|args|opts|options|env|secrets|creds|credentials)"
    rf"(?:\.{_NAME})*?\.{_CREDENTIAL_NAME})"
)
#: Calls on the value that take no argument, such as ``.strip()``.
_CALLS_ON_IT = rf"(?:\.{_NAME}\(\)){{0,4}}+"
_IN_CODE = rf"(?:{_LOOKUP}|{_ATTRIBUTE}){_CALLS_ON_IT}"

#: GitHub Actions' ``${{ secrets.TOKEN }}``.
_ACTIONS = (
    r"\$\{\{[ \t]*(?:secrets|vars|env|inputs|github|steps|needs|matrix)"
    r"(?:\.(?![\w-]*[^\W_]{16})[a-z_][\w-]*+)+[ \t]*\}\}"
)


def _braced(name: str) -> str:
    """``name`` in braces, as in ``{name}``, ``${name}`` or ``{{ name }}``."""
    return rf"\$?\{{{{1,2}}[ \t]*{name}[ \t]*\}}{{1,2}}"


#: A variable written into text: ``$API_KEY``, ``${API_KEY}``, ``{api_key}``,
#: PowerShell's ``$env:API_KEY`` or cmd's ``%API_KEY%``. A password may start
#: with ``$``, so a bare name is in capitals and says it holds a credential.
_IN_TEXT = (
    rf"(?:{_ACTIONS}|\$env:{_ENV_NAME}|\${_CREDENTIAL_ENV_NAME}|%{_CREDENTIAL_ENV_NAME}%"
    rf"|{_braced(rf'(?:{_IN_CODE}|(?:{_NAME}[.])*?{_CREDENTIAL_NAME})')})"
)
#: The same after ``Bearer``. A bearer token holds no ``$``, ``{`` or ``%``
#: (RFC 6750's b64token), so any name will do.
_AFTER_BEARER = rf"(?:{_IN_TEXT}|\${_NAME}|%{_ENV_NAME}%|{_braced(_PATH)})"
_CREDENTIALS = rf"(?:{_IN_TEXT}|bearer\s+{_OPENING}{_AFTER_BEARER}|(?:basic|token)\s+{_OPENING}{_IN_TEXT})"

#: What stands between a reference and a string that may be the secret itself:
#: the start of a lookup with a default, as in ``os.environ.get("TOKEN", "sk-1")``,
#: or a word or sign that joins the two, as in ``os.environ["TOKEN"] or "sk-1"``.
_DEFAULT_OF = rf"(?:{_READ_CALL}{_QUOTE}[^\s\"'`\\]*+{_QUOTE},\s*(?:default\s*=\s*)?)"
_SPACE = r"(?:\s|\\[\r\n])*+"
_JOIN = (
    rf"{_SPACE}(?:or\b|\|\||\?\?|\+|if\b[^\r\n]{{1,120}}?\belse\b|\?[^\r\n\"'`]{{0,120}}?:)"
    rf"(?:{_SPACE}[(\[]){{0,3}}+{_SPACE}"
)
#: The bound keeps a long run from being read again in full from each label in it.
_JOINED_TO = rf"(?:{_JOIN}{_IN_CODE}[)\]]{{0,3}}+){{0,8}}+{_JOIN}{_DEFAULT_OF}*+"
#: A backtick after ``or`` opens Markdown's inline code, not a string.
_STRING_START = rf"[rbfu]{{0,2}}(?!{_EMPTY_STRING}|(?<=\bor\s)`){_QUOTE}"
#: What may follow a reference up to the next space, comma, semicolon or
#: ampersand, where a value ends: closing quotes and brackets, then the calls
#: of the client the value went to, as in ``).chat_postMessage(channel="#eng"``.
#: Anything else there could be a secret, such as an argument with another name
#: or none, and so could a string joined to the reference.
_CLOSED = rf"(?:[)\]}}>]|\.(?!\w)|{_QUOTE})*+"
#: The names of the arguments that say where a call goes and what it says. A
#: string under such a name may still hold a secret, as a URL's query can, so
#: only a plain name, or a first word with no digit, is ordinary. Neither holds
#: ``:`` or ``=``, so no label stands in a call read here, and no run of calls
#: is read again from a label inside it. A variable is ordinary under each name.
_WHERE = r"(?:channel|repo|owner|project|team|database|table|method)"
_WHAT = r"(?:to|subject|text|title)"
_NO_KEY_IN_STRING = r"""(?![^\s,;&"'`\\]*[^\W_]{16})"""
_ORDINARY_ARGUMENT = (
    rf"(?:{_WHERE}={_QUOTE}{_NO_KEY_IN_STRING}[\w#./-]*+"
    rf"|{_WHAT}={_QUOTE}{_NO_KEY_IN_STRING}[^\s,;&\"'`\\?=:/\d]*+"
    rf"|(?:{_WHERE}|{_WHAT}|name|json)={_PATH}(?!\w))"
)
_AFTER = (
    rf"{_CLOSED}(?:(?<=\))(?:\.{_NAME})++\((?:{_ORDINARY_ARGUMENT})?{_CLOSED})*+(?:(?<=\)):)?"
    rf"(?=[\s,;&]|\Z|\\[\r\n]|{ESCAPED_SPACE})(?!\s*+[:=])(?!{_JOINED_TO}{_STRING_START})"
)

#: The end of a string that holds no more than the label, and the variable that
#: code joins to it, as in ``"Authorization: Bearer " + token``.
_JOINED_NAME = rf"{_QUOTE}\s+\+\s+(?:{_LOOKUP}|{_PATH})(?![\w\"'\\])"

#: The start of a line that is code or a key of its own, so its first word is no
#: scheme's token. A base64 token may end with ``=``, so an assignment is one
#: only with its value on the line.
_LINE_GAP = rf"(?:\s|{ESCAPED_SPACE})*+"
_ASSIGNMENT = (
    r"[\w.]++(?:,[ \t]*+[\w.]++)*+"
    rf"(?:[ \t]++[-+*/%|&]?=[ \t]*+[^\s=]|=(?:{_QUOTE})?+[\w(\[{{$/-])"
)
_STATEMENT = (
    r"(?-i:return|yield|raise|await|async|def|class|if|elif|for|while|with|except|import|from|del|assert|break|continue"
    r"|const|let|var|function|throw)(?![\w./+=~-])"
)
_LINE_OF_CODE = (
    rf"(?:[)\]}}]{_AFTER}|[\w.]++(?:[ \t]*+\(|\[)|{_ASSIGNMENT}|{_STATEMENT}"
    rf"|@[\w.]++(?:\(|{_LINE_GAP}(?:async|def|class)\b)|(?:\#|//)[ \t]"
    # A key, such as YAML's ``name:``, and the end of a Markdown code block.
    rf"|(?:{_NO_KEY}[\w.-]++:|```)(?=\s|\Z|{ESCAPED_SPACE}))"
)
#: The variable in ``access_token = token``, which is no scheme when the next
#: line is code.
NAME_BEFORE_CODE = rf"token(?=[ \t]*+(?:[\r\n]|(?-i:\\[nr])){_LINE_GAP}{_LINE_OF_CODE})"

#: A reference as a value, in code or written into text, with nothing after it
#: that could be a secret. The other two are for a value after ``Bearer`` and
#: after another scheme.
REFERENCE = rf"(?:(?:{_IN_CODE}|f?{_OPENING}{_CREDENTIALS}|{_JOINED_NAME})(?={_AFTER})|{NAME_BEFORE_CODE})"
REFERENCE_AFTER_BEARER = rf"(?:{_OPENING}{_AFTER_BEARER}|{_JOINED_NAME})(?={_AFTER})"
REFERENCE_AFTER_SCHEME = rf"(?:{_OPENING}{_IN_TEXT}|{_JOINED_NAME})(?={_AFTER})"

#: A name with the label's own at its end, as in ``Client(api_key=api_key)``.
#: The redactor's pattern captures the label's name as ``name``, and the
#: redactor keeps ``own_name`` only when the text before the ``=`` ends with
#: it, so ``token=slack_token`` is still removed. ``password`` and a bare
#: ``secret`` are also weak passwords, so they aren't one. It takes the text
#: after the name too, to the end of the value, since the redactor may remove it.
OWN_NAME = rf"(?P<own_name>(?!\w*pass|secret(?!\w))\w*?(?P=name)){_CALLS_ON_IT}{_AFTER}"

#: A reference and the string beside it, to the end of the text that touches
#: the string.
REFERENCE_WITH_STRING = (
    rf"(?:{_DEFAULT_OF}++|{_IN_CODE}{_JOINED_TO})(?={_STRING_START})[rbfu]{{0,2}}"
    rf"(?P<string_quote>{_QUOTE})(?:(?!(?P=string_quote))(?:\\.|[^\r\n]))*+(?:(?P=string_quote))?[^\s,;&]*"
)

_CREDENTIALS_ONLY = re.compile(rf"{_OPENING}{_CREDENTIALS}(?:{_QUOTE}){{0,2}}", re.IGNORECASE)
_JOINED_TO_A_NAME = re.compile(
    rf"(?:bearer|basic|token)\s+{_JOINED_NAME}{_AFTER}|{_OPENING}{_CREDENTIALS}(?:{_QUOTE}){{2}}\"", re.IGNORECASE,
)
_PASSWORD_NAME = re.compile(rf"{_OPENING}:{_OPENING}{_IN_TEXT}{_AFTER}", re.IGNORECASE)


def is_reference(text: str) -> bool:
    """Whether ``text``, such as a JSON string or a URL's password, is only a
    variable written into text, with or without a scheme before it."""
    return _CREDENTIALS_ONLY.fullmatch(text) is not None


def is_joined_to_a_name(*, text: str, start: int) -> bool:
    """Whether the string that opens before ``start`` in ``text`` holds no more
    than a scheme or a quote, with a variable joined to it: in code, as in
    ``"Bearer " + token``, or in a shell word, as in ``"'"$TOKEN"'"``."""
    return _JOINED_TO_A_NAME.match(text, start) is not None


def is_password_name(*, text: str, start: int) -> bool:
    """Whether the password after ``start``, where curl's user ends, is a
    variable in quotes of its own, as in ``"$MAIL":"$TOKEN"``."""
    return _PASSWORD_NAME.match(text, start) is not None
