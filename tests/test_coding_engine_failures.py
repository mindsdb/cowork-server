from __future__ import annotations

import json

import pytest

from cowork.coding.context import EngineFailure, classify_engine_failure
from cowork.coding.engines.base import EngineCredentials

CREDS = EngineCredentials(minds_url="https://api.mindshub.ai", minds_api_key="mdb_secret_key_value")

# The exact text Codex surfaces for a terminal 400 from the loopback proxy: the body, verbatim.
REWRITTEN_402 = (
    '{"error": {"message": "Your wallet has no balance to cover the model \'gpt\'.", '
    '"type": "invalid_request_error", "code": "insufficient_credits", "upstream_status": 402}}'
)


def test_a_rewritten_credit_rejection_is_classified_from_its_error_code() -> None:
    failure = classify_engine_failure(REWRITTEN_402, CREDS, model="gpt")

    assert failure == EngineFailure(
        message="This model needs credits. Add credits or choose another model.",
        code="insufficient_credits",
        detail=REWRITTEN_402,
        model="gpt",
    )
    assert failure.event_data() == {"code": "insufficient_credits", "detail": REWRITTEN_402, "model": "gpt"}


@pytest.mark.parametrize(
    ("code", "message"),
    [
        (
            "included_allowance_exhausted",
            "You have no free allowance left. Add credits to continue now.",
        ),
        (
            "free_air_daily_spend_fuse_exceeded",
            "Free models are paused until the daily budget resets. Add credits to continue now.",
        ),
    ],
)
def test_the_free_stops_speak_of_free_models_and_name_none(code: str, message: str) -> None:
    # The free allowance and the free-serving fuse can cover more than one model,
    # so neither message names a model, and each keeps credits as the way forward.
    raw = f'unexpected status 400 Bad Request: {{"error": {{"code": "{code}", "message": "x"}}}}'
    failure = classify_engine_failure(raw, CREDS, model="gpt")

    assert failure.code == code
    assert failure.message == message
    assert "mindshub" not in failure.message.lower()


@pytest.mark.parametrize(
    ("message", "code"),
    [
        ("unexpected status 402 Payment Required: Your wallet has no balance to cover the model 'gpt'., url: http://x", "insufficient_credits"),
        ("unexpected status 401 Unauthorized: Invalid API key, url: http://x", "model_authentication_failed"),
        ("unexpected status 403 Forbidden: denied, url: http://x", "model_authentication_failed"),
        ("unexpected status 404 Not Found: The model 'gpt-5.6-sol' does not exist or you do not have access to it., url: http://x", "model_unavailable"),
        ('unexpected status 400 Bad Request: {"error": {"code": "model_authentication_failed", "message": "Invalid API key"}}', "model_authentication_failed"),
        ("exceeded retry limit, last status: 429 Too Many Requests", "rate_limited"),
        ('unexpected status 400 Bad Request: {"error": {"code": "rate_limited", "message": "Rate limit exceeded"}}', "rate_limited"),
        ('unexpected status 400 Bad Request: {"error": {"code": "included_allowance_exhausted", "message": "x"}}', "included_allowance_exhausted"),
        ('unexpected status 400 Bad Request: {"error": {"code": "free_air_daily_spend_fuse_exceeded", "message": "x"}}', "free_air_daily_spend_fuse_exceeded"),
        ('unexpected status 400 Bad Request: {"error": {"code": "budget_exceeded", "message": "x"}}', "budget_exceeded"),
        ('unexpected status 400 Bad Request: {"error": {"code": "zdr_restricted", "message": "x"}}', "zdr_restricted"),
        ('unexpected status 400 Bad Request: {"error": {"code": "window_allowance_exhausted", "message": "x"}}', "window_allowance_exhausted"),
        ('unexpected status 400 Bad Request: {"error": {"code": "model_not_in_tier", "message": "x"}}', "model_not_in_tier"),
    ],
)
def test_status_line_and_embedded_json_shapes_are_classified(message: str, code: str) -> None:
    failure = classify_engine_failure(message, CREDS)

    assert failure.code == code
    assert failure.detail == message
    assert failure.message != message


@pytest.mark.parametrize(
    ("scope", "message", "event_scope"),
    [
        ("workspace", "This workspace's spending budget is used up.", "workspace"),
        ("api_key", "This API key's spending budget is used up.", "api_key"),
        ("org", "Your organization's spending budget is used up.", "org"),
        ("team", "Your team's spending budget is used up.", "team"),
        ("user", "Your spending budget is used up.", "user"),
        ("guild", "A spending budget is used up.", "guild"),
        ("Bad Scope", "A spending budget is used up.", None),
    ],
)
def test_a_spent_budget_names_its_scope(scope: str, message: str, event_scope: str | None) -> None:
    raw = f'unexpected status 400 Bad Request: {{"error": {{"code": "budget_exceeded", "budget_scope": "{scope}"}}}}'
    failure = classify_engine_failure(raw, CREDS)

    assert failure.code == "budget_exceeded"
    assert failure.message.startswith(message)
    assert failure.event_data().get("budget_scope") == event_scope
    # Only an org budget names owners; workspace and key budgets may be managed below the org.
    who = "An owner or admin" if scope == "org" else "An administrator"
    assert f"{who} can raise it in Budgets, or choose a model that is still available." in failure.message


@pytest.mark.parametrize(
    ("period", "message", "event_period"),
    [
        ("day", "This workspace's daily spending budget is used up.", "day"),
        ("year", "This workspace's yearly spending budget is used up.", "year"),
        ("week", "This workspace's spending budget is used up.", None),
    ],
)
def test_a_spent_budget_names_its_period(period: str, message: str, event_period: str | None) -> None:
    raw = (
        'unexpected status 400 Bad Request: {"error": {"code": "budget_exceeded", '
        f'"budget_scope": "workspace", "budget_period": "{period}"}}}}'
    )
    failure = classify_engine_failure(raw, CREDS)

    assert failure.message.startswith(message)
    assert failure.event_data().get("budget_period") == event_period


def test_unrelated_failures_keep_their_redacted_text_and_no_code() -> None:
    failure = classify_engine_failure("adapter stream disconnected mdb_secret_key_value", CREDS, model="gpt")

    assert failure == EngineFailure(message="adapter stream disconnected [redacted]")
    assert failure.event_data() == {}


def test_unknown_embedded_codes_are_not_promoted_to_a_contract() -> None:
    failure = classify_engine_failure('{"error": {"code": "something_new", "message": "x"}}', None)

    assert failure.code == ""
    assert failure.message == '{"error": {"code": "something_new", "message": "x"}}'


@pytest.mark.parametrize(
    "message",
    [
        "unexpected status 503 Service Unavailable: fake, url: http://127.0.0.1:27968/api/v1/coding/inference/responses",
        "unexpected status 502 Bad Gateway: <html>upstream error</html>, url: http://127.0.0.1:27966/api/v1/coding/inference/responses",
        "unexpected status 504 Gateway Timeout, url: http://x",
    ],
)
def test_transient_upstream_failures_get_plain_copy_without_the_proxy_url(message: str) -> None:
    failure = classify_engine_failure(message, CREDS, model="gpt")

    assert failure.code == "model_upstream_unavailable"
    assert failure.message == "The model service is temporarily unavailable. Try again in a moment."
    assert "url:" not in failure.detail
    assert "127.0.0.1" not in failure.detail
    assert failure.detail.startswith("unexpected status 50")
    assert failure.model == "gpt"


def test_a_per_model_budget_names_the_model_by_label(monkeypatch) -> None:
    import cowork.services.providers as providers

    monkeypatch.setattr(providers, "cached_minds_model_label", lambda m: {"haiku-4-5": "Claude Haiku"}.get(m))
    raw = (
        'unexpected status 400 Bad Request: {"error": {"code": "budget_exceeded", '
        '"budget_scope": "workspace", "budget_period": "day", "budget_model": "haiku-4-5"}}'
    )
    failure = classify_engine_failure(raw, CREDS)

    assert failure.message == (
        "This workspace's daily spending budget for Claude Haiku is used up. Other models still work. "
        "An administrator can raise it in Budgets, or choose a model that is still available."
    )
    assert failure.event_data()["budget_model"] == "haiku-4-5"


def test_a_malformed_budget_model_is_dropped() -> None:
    raw = (
        'unexpected status 400 Bad Request: {"error": {"code": "budget_exceeded", '
        '"budget_scope": "org", "budget_model": "bad model"}}'
    )
    failure = classify_engine_failure(raw, CREDS)

    assert "budget_model" not in failure.event_data()
    assert "Other models still work" not in failure.message


def test_a_zdr_refusal_says_so_and_does_not_ask_to_sign_in() -> None:
    raw = 'unexpected status 400 Bad Request: {"error": {"code": "zdr_restricted", "message": "x"}}'
    failure = classify_engine_failure(raw, CREDS, model="gpt")
    assert failure.code == "zdr_restricted"
    assert "Zero data retention" in failure.message and "sign in" not in failure.message.lower()


def _rewritten(code: str, **fields: str) -> str:
    error = {"message": "x", "type": "invalid_request_error", "code": code, **fields}
    return "unexpected status 400 Bad Request: " + json.dumps({"error": error})


def test_a_spent_window_with_balance_use_off_points_at_the_setting() -> None:
    failure = classify_engine_failure(
        _rewritten("window_allowance_exhausted", balance_use="off", window="5h", reset_at="2026-09-26T19:00:00Z"),
        CREDS,
    )

    assert failure.code == "window_allowance_exhausted"
    assert failure.message == (
        "You've used your 5-hour allowance. Paused until 26 Sep 19:00 UTC. "
        "Turn on balance use in Billing, and add funds if your balance is empty, to keep going at API rates."
    )
    assert failure.event_data()["balance_use"] == "off"
    assert failure.event_data()["window"] == "5h"
    assert failure.event_data()["reset_at"] == "2026-09-26T19:00:00Z"


def test_a_spent_window_without_balance_use_off_still_forwards_its_window_and_reset() -> None:
    failure = classify_engine_failure(
        _rewritten("window_allowance_exhausted", window="7d", reset_at="2026-09-26T19:00:00Z"), CREDS,
    )

    assert failure.message.startswith("You've used your plan's allowance for now. Add credits")
    assert failure.event_data()["window"] == "7d"
    assert failure.event_data()["reset_at"] == "2026-09-26T19:00:00Z"
    assert "balance_use" not in failure.event_data()


def test_a_model_outside_the_tier_with_balance_use_off_points_at_the_setting() -> None:
    failure = classify_engine_failure(_rewritten("model_not_in_tier", balance_use="off"), CREDS)

    assert failure.message == (
        "Your plan doesn't include this model. Upgrade, or turn on balance use in Billing "
        "(and add funds if your balance is empty) to use it at API rates."
    )
    assert failure.event_data()["balance_use"] == "off"


@pytest.mark.parametrize("code", ["window_allowance_exhausted", "model_not_in_tier"])
def test_a_plan_stop_without_balance_use_off_keeps_the_credits_copy(code: str) -> None:
    failure = classify_engine_failure(_rewritten(code), CREDS)

    assert "Add credits" in failure.message or "add credits" in failure.message
    assert "balance_use" not in failure.event_data()
