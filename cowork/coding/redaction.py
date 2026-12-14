from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, NamedTuple

REDACTED = "[redacted]"
MAX_SANITIZED_CHARS = 128 * 1024
MAX_SANITIZED_ITEMS = 100
MAX_SANITIZED_STRING_CHARS = 8_192
MAX_REDACTION_INPUT_CHARS = 256 * 1024
_SENSITIVE_KEY_WORDS = r"(?:authorization|api.?key|token|password|secret|credential|cookie)"
_SENSITIVE_KEY = re.compile(_SENSITIVE_KEY_WORDS, re.IGNORECASE)
_SENSITIVE_TEXT = re.compile(
    r"(?i)((?:authorization|api[_-]?key|(?:access[_-]?)?token|password|secret|cookie)\s*[:=]\s*(?:bearer\s+)?)([^\s,;&]+)"
)
# Usage reports count tokens (inputTokens, total_tokens, token_count). A count
# is a number, never a credential, so it is kept even though "token" matches.
_TOKEN_COUNT_KEY = re.compile(r"(?:tokens|token_?count)$", re.IGNORECASE)
_SENSITIVE_JSON_TEXT = re.compile(
    rf'("[^"\\]*{_SENSITIVE_KEY_WORDS}[^"\\]*"\s*:\s*")(?:[^"\\]|\\.)*(")',
    re.IGNORECASE,
)


def redact_text(value: str, secrets: tuple[str, ...] = ()) -> str:
    safe = value[:MAX_REDACTION_INPUT_CHARS]
    for secret in secrets:
        safe = safe.replace(secret, REDACTED)
    safe = _SENSITIVE_JSON_TEXT.sub(lambda match: match.group(1) + REDACTED + match.group(2), safe)
    return _SENSITIVE_TEXT.sub(_redact_value, safe)


#: What may close the text around a credential, such as the quote that ends a
#: JSON string or the backtick and full stop after inline code.
_CLOSERS = "\"'`)]}>."
#: What may open a quoted or bracketed credential, which is redacted whole.
_OPENERS = "\"'`([{<"
#: What may follow a value this redactor already replaced, once its text is
#: JSON-encoded: the closers it kept (a quote escaped or not), then a line
#: break, escaped, and the text of the next line.
_AFTER_REDACTED = re.compile(rf'((?:[{re.escape(_CLOSERS)}]|\\")*)(?:(\\[nrt])(.*))?', re.DOTALL)


def _redact_value(match: re.Match[str]) -> str:
    """``_SENSITIVE_TEXT``'s label with its value redacted. An unquoted value
    keeps the closers it ran into after its last other character, so
    ``"Bearer sk-1",`` keeps its closing quote. A value that starts quoted or
    bracketed is redacted whole, closers included.

    The stream redacts a tool's output again as the JSON text it is stored
    as, so ``Bearer [redacted]\\n"`` keeps the closers and the escaped line
    break after the marker, and the next line is redacted on its own. Any
    other text after the marker is redacted whole with it."""
    label, value = match.group(1), match.group(2)
    if value.startswith(REDACTED):
        after = _AFTER_REDACTED.fullmatch(value, len(REDACTED))
        if after is None:
            return label + REDACTED
        closers, line_break, next_line = after.group(1), after.group(2) or "", after.group(3) or ""
        return label + REDACTED + closers + line_break + _SENSITIVE_TEXT.sub(_redact_value, next_line)
    kept = value.rstrip(_CLOSERS)
    if not kept or value[0] in _OPENERS:
        return label + REDACTED
    return label + REDACTED + value[len(kept):]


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
