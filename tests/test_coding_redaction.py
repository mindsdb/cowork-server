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


def test_a_private_key_field_is_redacted_as_a_key_and_in_flat_json() -> None:
    from cowork.coding.redaction import sanitize

    # A service account's JSON key file, as an agent might print it.
    key_file = {"type": "service_account", "private_key_id": "0123abcd",
                "private_key": "-----BEGIN PRIVATE KEY-----\nMIIEfake\n-----END PRIVATE KEY-----\n"}

    assert sanitize(key_file) == {"type": "service_account", "private_key_id": "[redacted]",
                                  "private_key": "[redacted]"}
    assert redact_text('{"type": "service_account", "private_key": "-----BEGIN PRIVATE KEY-----"}') == (
        '{"type": "service_account", "private_key": "[redacted]"}'
    )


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
    ('("password=abc")', '("password=[redacted]")'),
    ("[token=abc] {secret=abc} <api_key=abc> 'token=abc'", "[token=[redacted]] {secret=[redacted]} <api_key=[redacted]> 'token=[redacted]'"),
    # A JSON-escaped quote is one closer, with its backslash, and counts as a quote.
    ('{"cmd": "curl -H \\"Authorization: Bearer sk-1\\" x"}', '{"cmd": "curl -H \\"Authorization: Bearer [redacted]\\" x"}'),
    ('{"cmd": "echo \\\\\\"password=abc\\\\\\""}', '{"cmd": "echo \\\\\\"password=[redacted]\\\\\\""}'),
    # A full stop needs no opener.
    ("Set password=hunter2.", "Set password=[redacted]."),
    ("api_key=abc.def.ghi", "api_key=[redacted]"),
])
def test_an_unquoted_value_keeps_the_closers_whose_openers_stand_before_its_label(text: str, redacted: str) -> None:
    assert redact_text(text) == redacted


@pytest.mark.parametrize(("text", "redacted"), [
    ("password=MyP@ss.)", "password=[redacted]"),
    ("password=MyP@ss)", "password=[redacted]"),
    ("token=abc'", "token=[redacted]"),
    ('secret=abc"}', "secret=[redacted]"),
    ("api_key=abc]>", "api_key=[redacted]"),
    # The opener on an earlier line, or after the label, belongs to other text.
    ("(see below)\npassword=MyP@ss)", "(see below)\npassword=[redacted]"),
    ("(see below)\r\npassword=MyP@ss)", "(see below)\r\npassword=[redacted]"),
    ("password=MyP@ss) (note)", "password=[redacted] (note)"),
    # A closer with no opener ends the kept closers, so the full stop before it goes too.
    ('"password=MyP@ss.)"', '"password=[redacted]"'),
])
def test_a_closer_whose_opener_is_not_before_its_label_on_the_line_is_redacted_with_the_value(
    text: str, redacted: str,
) -> None:
    assert redact_text(text) == redacted
    assert "MyP@ss" not in redact_text(text)


@pytest.mark.parametrize("text", ['password="hunter2"', "password='hunter2'", "secret=`hunter2`", "token=(hunter2)", 'password="hunter2".'])
def test_a_quoted_or_bracketed_value_is_redacted_whole(text: str) -> None:
    assert redact_text(text) == text.split("=")[0] + "=[redacted]"
    assert "hunter2" not in redact_text(text)


@pytest.mark.parametrize(("text", "redacted"), [
    ("Authorization: Basic dXNlcjpwYXNz", "Authorization: Basic [redacted]"),
    ("authorization: basic dXNlcjpwYXNz", "authorization: basic [redacted]"),
    ("SECRET_KEY=abc123", "SECRET_KEY=[redacted]"),
    ("export AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI", "export AWS_SECRET_ACCESS_KEY=[redacted]"),
    ("secret-access-key: wJalrXUtnFEMI", "secret-access-key: [redacted]"),
    ("PRIVATE_KEY=abc123", "PRIVATE_KEY=[redacted]"),
    ("privatekey: abc123", "privatekey: [redacted]"),
])
def test_basic_credentials_secret_keys_and_private_keys_are_redacted(text: str, redacted: str) -> None:
    assert redact_text(text) == redacted


@pytest.mark.parametrize("text", [
    "db:\n  password:\n    value: hunter2\n",
    "DB_PASSWORD=\nDB_HOST=localhost\n",
    "token:\r\n  name: build\n",
])
def test_a_label_with_no_value_never_takes_the_next_lines_text(text: str) -> None:
    assert redact_text(text) == text


@pytest.mark.parametrize("output", [
    {"stdout": "Authorization: Bearer sk-test-123", "stderr": ""},
    {"content": "Authorization: Bearer sk-test-123\n"},
    {"stdout": "Authorization: Bearer sk-test-123\nthe next line", "stderr": ""},
    {"stdout": "API_KEY=sk-1\nTOKEN=sk-2\n"},
    {"stdout": 'curl -H "Authorization: Bearer sk-test-123" example.test'},
    {"text": "the line `Authorization: Bearer sk-test-123`.\r\n\tdone"},
    {"stdout": '("password=sk-1")\nnext'},
    {"cmd": 'echo "password=sk-1\\" done'},
    # Each whitespace the value ends at, which JSON escapes.
    *({"stdout": f"password=sk-1{space}next", "stderr": ""} for space in "\n\r\t\f\v\x1c\x1d\x1e\x1f"),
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
    ("token=[redacted]\\fTOKEN=sk-live-1", "token=[redacted]\\fTOKEN=[redacted]"),
    ("token=[redacted]\\\\nsk-live-1", "token=[redacted]"),
])
def test_text_after_a_redacted_marker_that_is_not_a_closer_or_line_break_is_redacted(text: str, redacted: str) -> None:
    assert redact_text(text) == redacted


def test_a_long_run_of_redacted_lines_comes_back_unchanged() -> None:
    """Each marker ends before its escaped line break, so the scan reads the
    next line itself and never nests a call per line."""
    from cowork.coding.redaction import sanitize

    text = "token=[redacted]\\n" * 2_000

    assert redact_text(text) == text
    assert sanitize({"prompt": text})["prompt"] == text[:8_192]
