from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, NamedTuple

from cowork.coding.variable_references import (
    ESCAPED_SPACE, NAME_BEFORE_CODE, OWN_NAME, REFERENCE, REFERENCE_AFTER_BEARER, REFERENCE_AFTER_SCHEME,
    REFERENCE_WITH_STRING, is_joined_to_a_name, is_password_name, is_reference,
)

REDACTED = "[redacted]"
MAX_SANITIZED_CHARS = 128 * 1024
MAX_SANITIZED_ITEMS = 100
MAX_SANITIZED_STRING_CHARS = 8_192
MAX_REDACTION_INPUT_CHARS = 256 * 1024
_SENSITIVE_KEY_WORDS = (
    r"(?:authorization|api.?key|private.?key|token|password|secret|credential|cookie"
    r"|dockerconfigjson|dockercfg|client.?key.?data|tls\.key|smtppass)"
)
#: Docker's ``config.json`` and ``.npmrc`` keep a base64 ``user:password``
#: under a key named ``auth`` or ending in ``_auth``, which no sensitive word
#: names. ``_SENSITIVE_JSON_TEXT`` reads the same keys in JSON text.
_SENSITIVE_KEY = re.compile(rf"{_SENSITIVE_KEY_WORDS}|(?:^|[:_])auth$", re.IGNORECASE)
#: Each closer that may end the text around a credential, such as the quote
#: that ends a JSON string or the backtick and full stop after inline code,
#: with the opener that must stand before the credential's label on its line
#: for the redactor to keep the closer. A full stop needs no opener.
_OPENER_OF: Mapping[str, str | None] = MappingProxyType({
    '"': '"', "'": "'", "`": "`", ")": "(", "]": "[", "}": "{", ">": "<", ".": None,
})
_CLOSERS = "".join(_OPENER_OF)
#: What may open a quoted or bracketed credential, which is redacted whole.
_OPENERS = frozenset(opener for opener in _OPENER_OF.values() if opener is not None)
#: The closers kept after a value this redactor already replaced, where a
#: quote after an odd run of backslashes, as JSON escapes it, is one closer.
_KEPT_TAIL = rf'(?:[{re.escape(_CLOSERS)}]|\\(?:\\\\)*")*'
_KEPT_TAIL_ONLY = re.compile(_KEPT_TAIL)
#: The space between a label and its value. Past the end of the label's line
#: it reaches the next line that holds text, unless that line starts with a
#: key of its own, such as YAML's ``name:`` or an env file's ``NAME=value``,
#: so a key with no value never takes the next key's line.
_VALUE_GAP = r"[ \t]*(?:[\r\n]\s*(?![\w.-]+:(?:\s|\Z)|[\w.-]+=[^\s=]))?"
#: The parameter of GitHub's single sign-on link, ``https://github.com/orgs/example/sso?authorization_request=...``. A
#: person must open that link to lift the refusal it comes with, so the parameter stays. The host isn't checked, so the
#: same link of a GitHub Enterprise host stays too. The scan goes on after the parameter's name, so a credential beside
#: it is still removed.
_SIGN_ON_REQUEST = r"(?<=/sso\?)authorization_request=(?!(?:bearer|basic|token)\s)\w"
_SENSITIVE_TEXT = re.compile(
    # Every label starts with one of these letters, so the scan passes any
    # other position without trying each word. A new word's first letter
    # goes here too.
    rf"(?i)(?=[acdpst_])(?!{_SIGN_ON_REQUEST})"
    r"(?P<label>(?P<name>(?:authorization|api[_-]?key|(?:access[_-]?)?token|password"
    r"|secret[_-]?(?:access[_-]?)?key|secret|private[_-]?key|cookie|dockerconfigjson|dockercfg"
    r"|client[_-]key[_-]data|tls\.key|smtppass)"
    # More words may follow the sensitive one, each after a ``_`` or ``-``, as
    # in ``PRIVATE_KEY_PASSPHRASE``. The bound, with no backtracking into the
    # words, keeps a long run such as ``token_token_...`` from being read
    # again in full from each sensitive word in it.
    r"(?P<suffix>(?:[_-][a-z0-9]++){0,8}+)"
    # ``.npmrc`` keeps a base64 ``user:password`` under ``_auth``.
    r"|_auth)"
    rf"\s*[:=]{_VALUE_GAP}"
    rf"(?:(?!{NAME_BEFORE_CODE})(?P<scheme>(?P<bearer>bearer)|basic|token)\s+)?)"
    # A variable's name is no secret. With a string beside it, both are a value.
    rf"(?:(?P<reference>(?(bearer){REFERENCE_AFTER_BEARER}|(?(scheme){REFERENCE_AFTER_SCHEME}|{REFERENCE})))"
    # A marker this redactor wrote ends, with its closers, before escaped
    # whitespace, so the scan reads the text after it on its own. So does a
    # number, which ``_redact_value`` may keep. A scheme's token (RFC 6750's
    # b64token, or base64) holds no backslash, so it ends at one, as before
    # a shell string's ``\n``; any other value may hold one, as a password can.
    rf"|(?P<value>{OWN_NAME}|{REFERENCE_WITH_STRING}|(?-i:{re.escape(REDACTED)}){_KEPT_TAIL}(?={ESCAPED_SPACE})|\d+(?={ESCAPED_SPACE})"
    r"|(?(scheme)[^\s,;&\\]+|[^\s,;&]+)))"
)
# Usage reports count tokens (inputTokens, total_tokens, token_count or
# token-count). A count is a number, never a credential, so it is kept even
# though "token" matches.
_TOKEN_COUNT_KEY = re.compile(r"(?:tokens|token[_-]?count)$", re.IGNORECASE)
_SENSITIVE_JSON_TEXT = re.compile(
    rf'("(?:[^"\\]*{_SENSITIVE_KEY_WORDS}[^"\\]*|(?:[^"\\]*[:_])?auth)"\s*:\s*")((?:[^"\\]|\\.)*)(")',
    re.IGNORECASE,
)
#: The password in a URL's user info, as in ``postgres://app:p4ss@db/x``: the
#: text after the user's colon, up to the last ``@`` before the host. The
#: host's end (a slash, a backslash, ``?`` or ``#``), whitespace, a quote, a
#: backtick or an angle bracket ends the URL. Backslashes count as slashes
#: after the scheme, as a browser reads them.
_URL_PASSWORD = re.compile(r"""(:[/\\]{2,}[^\s/\\?#:"'`<>]*:)([^\s/\\?#"'`<>]+)(?=@)""")
#: A character of an unquoted shell word: anything but whitespace, a quote or
#: a backtick. A backslash takes the character after it, so ``CORP\jdoe`` is
#: one word, unless that is a quote, which JSON text escapes with a backslash.
_WORD_CHAR = r"""(?:[^\s"'`\\]|\\[^\s"'`])"""
#: What separates an option from its value, with the quote that may open it.
_OPTION_GAP = r"""(?:\s+|=)\\?["']?"""
#: curl's ``-u`` or ``--user`` option and its ``user:password`` value. The
#: user is a shell word up to its first colon.
_CURL_USER = re.compile(
    rf"""(\s(?:-u|--user){_OPTION_GAP})((?:[^\s"'`\\:]|\\[^\s"'`])+)(?::({_WORD_CHAR}*))?"""
)
#: A login command's ``-p`` or ``--password`` option, as ``docker login`` takes it.
_LOGIN_PASSWORD = re.compile(rf"(\s(?:-p|--password){_OPTION_GAP})({_WORD_CHAR}+)")
#: A ``.netrc`` entry's password: ``machine`` and its host, any ``login`` or
#: ``account`` pairs, then ``password`` and its value, on one line or several.
#: The value ends at whitespace, a quote, a backtick or a backslash, which
#: starts an escaped line break in JSON text.
_NETRC_PASSWORD = re.compile(
    r"""(\bmachine\s+\S+(?:\s+(?:login|account)\s+\S+)*\s+password\s+\\?["']?)([^\s"'`\\]+)"""
)
#: An XML element that holds text and no other element, such as
#: ``<password>p4ss</password>``. ``_SENSITIVE_KEY`` reads its name.
_XML_ELEMENT = re.compile(r"(<([A-Za-z_][\w.:-]*)(?:\s[^<>]*)?>)([^<]+)(</\2\s*>)")


def _command(word: str) -> re.Pattern[str]:
    """``word`` as a command, with the rest of its line. A backslash before a
    line break carries the command on to the next line, and a JSON-escaped
    line break (a backslash and ``n`` or ``r``) ends it as a real one does. A
    ``|``, ``;`` or ``&`` before whitespace ends it too, since the next
    command starts there, as in ``curl -s x | sort -u``."""
    return re.compile(rf"\b{word}\b(?:[^\\\r\n|;&]|[|;&](?!\s)|\\(?:\r\n|[^nr]))*")


# ``-u`` and ``-p`` name other things in other commands (``git push -u``,
# ``docker run -p``), so each is read only inside the command that takes it.
_CURL_COMMAND = _command("curl")
_LOGIN_COMMAND = _command("login")


def redact_text(value: str, secrets: tuple[str, ...] = ()) -> str:
    safe = value[:MAX_REDACTION_INPUT_CHARS]
    for secret in secrets:
        safe = safe.replace(secret, REDACTED)
    safe = _SENSITIVE_JSON_TEXT.sub(_redact_json_string, safe)
    safe = _XML_ELEMENT.sub(_redact_xml_element, safe)
    safe = _URL_PASSWORD.sub(_redact_password, safe)
    safe = _NETRC_PASSWORD.sub(_redact_password, safe)
    safe = _CURL_COMMAND.sub(lambda command: _CURL_USER.sub(_redact_curl_user, command.group()), safe)
    safe = _LOGIN_COMMAND.sub(lambda command: _LOGIN_PASSWORD.sub(_redact_password, command.group()), safe)
    openers = _LineOpeners(text=safe)
    return _SENSITIVE_TEXT.sub(lambda match: _redact_value(match=match, openers=openers), safe)


def _redact_json_string(match: re.Match[str]) -> str:
    """``_SENSITIVE_JSON_TEXT`` with its string redacted, unless the string
    only names a variable or has one joined to it."""
    before, text, quote = match.group(1, 2, 3)
    if is_reference(text) or is_joined_to_a_name(text=match.string, start=match.start(2)):
        return match.group()
    return before + REDACTED + quote


def _redact_password(match: re.Match[str]) -> str:
    """The match's label with the password after it redacted, unless that only
    names a variable, as in ``docker login -p $TOKEN``."""
    before, password = match.group(1, 2)
    return match.group() if is_reference(password) else before + REDACTED


def _redact_xml_element(match: re.Match[str]) -> str:
    """``_XML_ELEMENT`` with its text redacted when its name holds a sensitive
    word. A token count, such as ``<token-count>1200</token-count>``, is kept
    as ``sanitize`` keeps one, and so is an element that holds only
    whitespace or names a variable."""
    open_tag, name, text, close_tag = match.group(1, 2, 3, 4)
    body = text.strip()
    count = _TOKEN_COUNT_KEY.search(name) is not None and body.isdigit()
    if not body or count or is_reference(body) or not _SENSITIVE_KEY.search(name):
        return match.group()
    return open_tag + REDACTED + close_tag


def _redact_curl_user(match: re.Match[str]) -> str:
    """``_CURL_USER`` with its password redacted. With no password, curl asks
    for one, and the user may be the credential itself, such as an API key
    sent as ``-u sk_test_123:``, so the user is redacted instead. A variable's
    name in that place, as in ``-u "$API_KEY:"``, is kept, and so is a user
    whose password is a variable in quotes of its own."""
    option, user, password = match.group(1, 2, 3)
    if is_reference(password or user) or is_password_name(text=match.string, start=match.end(2)):
        return match.group()
    if password:
        return f"{option}{user}:{REDACTED}"
    return option + REDACTED + ("" if password is None else ":")


class _LineOpeners:
    """The openers that stand before each label on its line, in one text.

    ``re.sub`` visits the labels from left to right, so each call reads only
    the text since the last one, and the whole text is read once."""

    def __init__(self, *, text: str) -> None:
        self._text = text
        self._read = 0
        self._seen: set[str] = set()

    def before(self, *, start: int) -> set[str]:
        """The openers between the start of the line and ``start``."""
        segment = self._text[self._read:start]
        line_break = max(segment.rfind("\n"), segment.rfind("\r"))
        if line_break >= 0:
            self._seen = set()
            segment = segment[line_break + 1:]
        self._seen |= _OPENERS.intersection(segment)
        self._read = start
        return self._seen


def _closers_at_end(value: str) -> Iterator[tuple[int, str]]:
    """The closers ``value`` ends with, from the last one back: where each
    starts, and which closer it is. A quote after an odd run of backslashes,
    as JSON escapes a quote, is one closer with its backslashes."""
    end = len(value)
    while end and value[end - 1] in _OPENER_OF:
        closer = value[end - 1]
        start = end - 1
        if closer == '"':
            run = start
            while run and value[run - 1] == "\\":
                run -= 1
            if (start - run) % 2:
                start = run
        yield start, closer
        end = start


def _redact_value(*, match: re.Match[str], openers: _LineOpeners) -> str:
    """``_SENSITIVE_TEXT``'s label with its value redacted.

    An unquoted value keeps the closers it ran into after its last other
    character when each closer's opener stands before the label on the same
    line, so ``"Bearer sk-1",`` keeps its closing quote while
    ``password=MyP@ss.)`` keeps nothing. A full stop needs no opener. A value
    that starts quoted or bracketed, or holds nothing but closers, is redacted
    whole.

    A value that only names a variable, such as ``os.environ["TOKEN"]`` or
    ``$TOKEN``, is kept (``cowork.coding.variable_references``), and so is one
    that repeats the label's name or the end of it, as in
    ``Client(api_key=api_key)``. A lookup or a setting joined to a string, such
    as its default, is redacted with it.

    The stream redacts a tool's output again as the JSON text it is stored
    as, so a marker this redactor wrote keeps the closers after it, and the
    scan reads the text after the escaped whitespace that follows, such as
    an escaped line break, on its own. Any other text after the marker is
    redacted whole with it.

    A number after a label with more words than its sensitive one, such as
    ``TOKEN_TTL=3600`` or ``token_count: 812``, is a setting or a count and
    is kept."""
    if match.group("reference") is not None:
        return match.group()
    label, value, own_name = match.group("label", "value", "own_name")
    if own_name is not None and match.string.endswith(own_name, 0, match.end("name")):
        return match.group()
    if match.group("suffix") and value.isdigit():
        return match.group()
    if value.startswith(REDACTED):
        rest = value[len(REDACTED):]
        return label + REDACTED + (rest if _KEPT_TAIL_ONLY.fullmatch(rest) else "")
    closers = list(_closers_at_end(value))
    if not closers or closers[-1][0] == 0 or value[0] in _OPENERS:
        return label + REDACTED
    before = openers.before(start=match.start())
    kept_from = len(value)
    for start, closer in closers:
        opener = _OPENER_OF[closer]
        if opener is not None and opener not in before:
            break
        kept_from = start
    return label + REDACTED + value[kept_from:]


class SanitizedValue(NamedTuple):
    """What ``sanitize`` returns for a value, and where its bounds cut it."""

    value: Any
    #: Whether a bound cut the value anywhere: a string past 8,192 characters
    #: or past the redactor's input limit, a list or dict past 100 items, a
    #: key past 256 characters, a value nested too deep, or the payload
    #: budget. Redaction alone never sets it.
    cut: bool
    #: For a dict, its keys whose values a bound cut, and the keys the item
    #: cap or the budget dropped. Empty for any other value.
    cut_keys: frozenset[str]


@dataclass
class _Cuts:
    """Where ``_sanitize``'s bounds cut the value it walks."""

    cut: bool = False
    keys: set[str] = field(default_factory=set)

    def note(self, *, under: str | None) -> None:
        self.cut = True
        if under is not None:
            self.keys.add(under)


def sanitize(value: object) -> Any:
    """Bound and redact untrusted engine payloads before persistence or UI."""
    sanitized, _ = sanitize_with_remaining_budget(value)
    return sanitized


def sanitize_with_remaining_budget(value: object) -> tuple[Any, int]:
    """Return the normal redacted payload and its unused aggregate budget."""
    budget = [MAX_SANITIZED_CHARS]
    result = _sanitize(value=value, depth=0, budget=budget)
    return result, budget[0]


def sanitize_reporting_cuts(*, value: object) -> SanitizedValue:
    """``sanitize``'s payload, with whether and where its bounds cut it."""
    budget = [MAX_SANITIZED_CHARS]
    cuts = _Cuts()
    result = _sanitize(value=value, depth=0, budget=budget, cuts=cuts)
    return SanitizedValue(value=result, cut=cuts.cut, cut_keys=frozenset(cuts.keys))


def _sanitize(
    *, value: object, depth: int, budget: list[int], cuts: _Cuts | None = None, under: str | None = None,
) -> Any:
    """``value`` bounded and redacted. ``cuts``, when given, records each bound
    that cut it, under the top-level key it sits beneath (``under``)."""
    if budget[0] <= 0:
        if cuts is not None:
            cuts.note(under=under)
        return "[truncated]"
    # Charge every node, not only leaf text. This keeps deeply nested arrays of
    # empty containers from bypassing the shared payload budget.
    budget[0] -= 16
    if depth > 5:
        if cuts is not None:
            cuts.note(under=under)
        return "[truncated]"
    if isinstance(value, dict):
        output: dict[str, Any] = {}
        entries = list(value.items())
        kept = 0
        for key, item in entries[:MAX_SANITIZED_ITEMS]:
            if budget[0] <= 0:
                break
            kept += 1
            safe_key = str(key)[:256]
            # A top-level key names every cut below it.
            child = under if depth else str(key)
            if cuts is not None and len(safe_key) < len(str(key)):
                cuts.note(under=child)
            budget[0] -= len(safe_key)
            sensitive = _SENSITIVE_KEY.search(safe_key) and not _is_token_count(safe_key, item)
            output[safe_key] = REDACTED if sensitive else _sanitize(
                value=item, depth=depth + 1, budget=budget, cuts=cuts, under=child,
            )
        if cuts is not None:
            for key, _ in entries[kept:]:
                cuts.note(under=under if depth else str(key))
        return output
    if isinstance(value, list):
        output = []
        for item in value[:MAX_SANITIZED_ITEMS]:
            if budget[0] <= 0:
                break
            output.append(_sanitize(value=item, depth=depth + 1, budget=budget, cuts=cuts, under=under))
        if cuts is not None and len(output) < len(value):
            cuts.note(under=under)
        return output
    if isinstance(value, str):
        redacted = redact_text(value)
        safe = redacted[: min(MAX_SANITIZED_STRING_CHARS, budget[0])]
        # redact_text reads only the input's start, so a longer input is cut
        # even when the text it kept fits.
        if cuts is not None and (len(safe) < len(redacted) or len(value) > MAX_REDACTION_INPUT_CHARS):
            cuts.note(under=under)
        budget[0] -= len(safe)
        return safe
    if isinstance(value, (int, float, bool)) or value is None:
        budget[0] -= 8
        return value
    text = str(value)
    safe = text[: min(MAX_SANITIZED_STRING_CHARS, budget[0])]
    if cuts is not None and len(safe) < len(text):
        cuts.note(under=under)
    budget[0] -= len(safe)
    return safe


def _is_token_count(key: str, value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and _TOKEN_COUNT_KEY.search(key) is not None
    )


def redact_secrets(value: object, secrets: tuple[str, ...]) -> Any:
    sanitized = sanitize(value)

    def replace(item: Any) -> Any:
        if isinstance(item, dict):
            return {key: replace(child) for key, child in item.items()}
        if isinstance(item, list):
            return [replace(child) for child in item]
        return redact_text(item, secrets) if isinstance(item, str) else item

    return replace(sanitized)
