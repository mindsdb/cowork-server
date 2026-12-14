from __future__ import annotations

import json

import pytest

from cowork.coding.redaction import redact_text


def test_redact_text_covers_json_quoted_keys_in_flat_strings() -> None:
    payload = '{"model": "fable", "api_key": "sk-live-123", "Client_Secret": "s3cret", "count": 2}'

    assert redact_text(payload) == (
        '{"model": "fable", "api_key": "[redacted]", "Client_Secret": "[redacted]", "count": 2}'
    )
    assert redact_text('token=abc api_key: "sk-1"') == "token=[redacted] api_key: [redacted]"


def test_usage_token_counts_survive_sanitizing() -> None:
    from cowork.coding.redaction import sanitize

    usage = {"total": {"inputTokens": 1200, "cachedInputTokens": 800, "outputTokens": 90,
                       "reasoningOutputTokens": 40, "totalTokens": 1290},
             "max_tokens": 4096, "token_count": 7, "modelContextWindow": 258400}

    assert sanitize(usage) == usage


def test_credentials_named_like_token_counts_are_still_redacted() -> None:
    from cowork.coding.redaction import sanitize

    payload = {"accessTokens": "ghp_live_secret", "refresh_tokens": ["r1"], "token": 12345,
               "apiKeyTokens": True}

    assert sanitize(payload) == {"accessTokens": "[redacted]", "refresh_tokens": "[redacted]",
                                 "token": "[redacted]", "apiKeyTokens": "[redacted]"}


class _LongText:
    """A value that is no JSON type, whose text runs past the string cut."""

    def __str__(self) -> str:
        return "z" * 9_000


def _cut_cases() -> dict[str, tuple[object, bool, frozenset[str]]]:
    """Each case's value, whether a bound cuts it, and the top-level keys it names."""
    from cowork.coding.redaction import MAX_REDACTION_INPUT_CHARS, MAX_SANITIZED_ITEMS, MAX_SANITIZED_STRING_CHARS

    nested = {"level": 0}
    for level in range(1, 8):
        nested = {"level": level, "inner": nested}
    return {
        "redaction-alone": ({"output": "Authorization: Bearer sk-test-123", "token": "ghp_live"}, False, frozenset()),
        "string-at-the-cut": ({"prompt": "x" * MAX_SANITIZED_STRING_CHARS}, False, frozenset()),
        "string-past-the-cut": ({"prompt": "x" * (MAX_SANITIZED_STRING_CHARS + 1), "kept": "y"}, True,
                                frozenset({"prompt"})),
        # Redaction shrinks the text the redactor read to a few characters,
        # but it never read the tail past its input limit.
        "past-the-redactor-input": ({"reply": "password=" + "x" * MAX_REDACTION_INPUT_CHARS + " tail"}, True,
                                    frozenset({"reply"})),
        "list-past-the-cap": ({"input": {"files": [f"f{index}" for index in range(MAX_SANITIZED_ITEMS + 1)]}}, True,
                              frozenset({"input"})),
        "top-level-keys-past-the-cap": ({f"k{index:03}": index for index in range(MAX_SANITIZED_ITEMS + 2)}, True,
                                        frozenset({"k100", "k101"})),
        "nested-keys-past-the-cap": ({"input": {f"k{index}": index for index in range(MAX_SANITIZED_ITEMS + 1)}},
                                     True, frozenset({"input"})),
        "long-key": ({"input": {"k" * 300: 1}}, True, frozenset({"input"})),
        "too-deep": ({"input": nested}, True, frozenset({"input"})),
        # Twenty full strings spend the budget, so the key after them is dropped.
        "budget": ({"output": ["x" * MAX_SANITIZED_STRING_CHARS] * 20, "after": "y"}, True,
                   frozenset({"output", "after"})),
        # The fill keeps every string whole and leaves 100 characters, which
        # the key's own charge spends, so its value starts with none left.
        "key-spends-the-budget": ({"fill": ["x" * MAX_SANITIZED_STRING_CHARS] * 15 + ["x" * 7_800], "k" * 200: "v"},
                                  True, frozenset({"k" * 200})),
        "no-json-type": ({"input": _LongText()}, True, frozenset({"input"})),
        "top-level-list": ([str(index) for index in range(MAX_SANITIZED_ITEMS + 1)], True, frozenset()),
    }


@pytest.mark.parametrize("name", list(_cut_cases()))
def test_the_reporting_form_returns_what_sanitize_returns_and_names_each_cut(name: str) -> None:
    from cowork.coding.redaction import sanitize, sanitize_reporting_cuts

    value, cut, keys = _cut_cases()[name]
    report = sanitize_reporting_cuts(value=value)

    assert report.value == sanitize(value)
    assert (report.cut, report.cut_keys) == (cut, keys)


def test_redaction_alone_is_no_cut() -> None:
    from cowork.coding.redaction import sanitize_reporting_cuts

    report = sanitize_reporting_cuts(value={"output": "Authorization: Bearer sk-test-123", "api_key": "sk-live"})

    assert report.value == {"output": "Authorization: Bearer [redacted]", "api_key": "[redacted]"}
    assert (report.cut, report.cut_keys) == (False, frozenset())


@pytest.mark.parametrize(("text", "redacted"), [
    ('{"content": "Authorization: Bearer sk-test-123", "n": 1}', '{"content": "Authorization: Bearer [redacted]", "n": 1}'),
    ("the line `Authorization: Bearer sk-test-123`.", "the line `Authorization: Bearer [redacted]`."),
    ("(token=abc123)", "(token=[redacted])"),
    ("api_key=abc.def.ghi", "api_key=[redacted]"),
])
def test_an_unquoted_value_keeps_the_closers_it_ran_into(text: str, redacted: str) -> None:
    assert redact_text(text) == redacted


@pytest.mark.parametrize("text", ['password="hunter2"', "password='hunter2'", "secret=`hunter2`", "token=(hunter2)", 'password="hunter2".'])
def test_a_quoted_or_bracketed_value_is_redacted_whole(text: str) -> None:
    assert redact_text(text) == text.split("=")[0] + "=[redacted]"
    assert "hunter2" not in redact_text(text)


@pytest.mark.parametrize("output", [
    {"stdout": "Authorization: Bearer sk-test-123", "stderr": ""},
    {"content": "Authorization: Bearer sk-test-123\n"},
    {"stdout": "Authorization: Bearer sk-test-123\nthe next line", "stderr": ""},
    {"stdout": "API_KEY=sk-1\nTOKEN=sk-2\n"},
    {"stdout": 'curl -H "Authorization: Bearer sk-test-123" example.test'},
    {"text": "the line `Authorization: Bearer sk-test-123`.\r\n\tdone"},
])
def test_a_second_redaction_of_an_outputs_stored_json_text_changes_nothing(output: dict[str, str]) -> None:
    # The hook mapping stores a tool's sanitized output as JSON text, and the stream sanitizes that text again.
    from cowork.coding.redaction import sanitize

    stored = json.dumps(sanitize(output), ensure_ascii=False)

    assert redact_text(stored) == stored
    assert "sk-" not in stored


@pytest.mark.parametrize(("text", "redacted"), [
    ("Authorization: Bearer [redacted]sk-live-1", "Authorization: Bearer [redacted]"),
    ('token=[redacted]"sk-live-1', "token=[redacted]"),
    ("token=[redacted]\\nTOKEN=sk-live-1", "token=[redacted]\\nTOKEN=[redacted]"),
    ("token=[redacted]\\\\nsk-live-1", "token=[redacted]"),
])
def test_text_after_a_redacted_marker_that_is_not_a_closer_or_line_break_is_redacted(text: str, redacted: str) -> None:
    assert redact_text(text) == redacted
