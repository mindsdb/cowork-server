from __future__ import annotations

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


@pytest.mark.parametrize(("text", "redacted"), [
    ("https://user:p4ss@host/path", "https://user:[redacted]@host/path"),
    ("postgres://app:p4ss@db:5432/x", "postgres://app:[redacted]@db:5432/x"),
    ("redis://:p4ss@localhost:6379/0", "redis://:[redacted]@localhost:6379/0"),
    ("https://__token__:p4ss@pypi.example.test/simple", "https://__token__:[redacted]@pypi.example.test/simple"),
    ("(postgresql://app:p4ss@db/app)", "(postgresql://app:[redacted]@db/app)"),
    # The host follows the last @ before it, as a URL parser reads the URL.
    ("postgres://app:p@ss@db/x", "postgres://app:[redacted]@db/x"),
    # A backslash counts as a slash, and JSON text may escape a slash.
    ("https:\\\\u:p4ss@host/x", "https:\\\\u:[redacted]@host/x"),
    ('{"url": "https:\\/\\/u:p4ss@host\\/x"}', '{"url": "https:\\/\\/u:[redacted]@host\\/x"}'),
])
def test_a_urls_password_is_redacted_and_its_scheme_user_and_host_are_kept(text: str, redacted: str) -> None:
    assert redact_text(text) == redacted
