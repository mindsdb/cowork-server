import json
from decimal import Decimal
from importlib.resources import files

import pytest

from cowork.factory.price_catalog import (
    CATALOG_NAME,
    SNAPSHOT_DATE,
    load_snapshot,
    parse_policy,
    parse_specs,
)


def test_shipped_catalog_converts_each_token_and_search_lane():
    prices = load_snapshot()
    sol = prices["gpt-sol-6-1"]
    assert sol.model == "gpt-6.1-sol"
    assert sol.provider == "openai"
    assert sol.fallbacks == ("opus", "gemini")
    assert sol.usd_per_mtok_input == Decimal("2")
    assert sol.usd_per_mtok_output == Decimal("10")
    assert sol.usd_per_mtok_cache_read == Decimal("0.10")
    assert sol.usd_per_mtok_cache_write_5m == Decimal("2.50")
    assert sol.usd_per_mtok_cache_write_1h is None
    assert sol.usd_per_1k_search_calls == Decimal("10")
    assert sol.long_context_from_tokens == 272_000
    assert sol.usd_per_mtok_input_long == Decimal("4")
    assert sol.usd_per_mtok_output_long == Decimal("15")
    assert sol.usd_per_mtok_cache_read_long == Decimal("0.20")
    assert sol.usd_per_mtok_cache_write_long == Decimal("5")
    assert prices["haiku"].model == "claude-haiku-5-5"


def test_shipped_catalog_distinguishes_missing_rates_from_zero_and_fractional_cents():
    prices = load_snapshot()
    assert prices["embed-large"].usd_per_mtok_output is None
    assert prices["gpt-image-2.6-flare"].usd_per_mtok_output is None
    assert prices["jev"].usd_per_mtok_output == Decimal("0")
    assert prices["jev"].usd_per_mtok_input == Decimal("0.042")
    assert prices["mindshub_air"].usd_per_mtok_cache_write_5m == Decimal("0.125")
    assert prices["gemini"].usd_per_mtok_cache_write_5m == Decimal("0")
    assert prices["gemini"].usd_per_mtok_cache_write_long == Decimal("0")


@pytest.mark.parametrize("tier", ["mindshub_air", "mindshub_blaze"])
def test_shipped_catalog_names_a_concealed_tier_by_its_own_alias(tier):
    entry = load_snapshot()[tier]
    assert (entry.model, entry.provider) == (tier, "mindshub")


#: The failover that MindsHub's pricing page publishes for each concealed
#: tier. The page also publishes Air's long-prompt rates, so the snapshot keeps
#: those and names nothing else about the model behind either tier.
PUBLISHED_FALLBACKS = {"mindshub_air": ["gemini-flash"], "mindshub_blaze": []}


@pytest.mark.parametrize("tier", ["mindshub_air", "mindshub_blaze"])
def test_shipped_catalog_ties_no_model_to_a_concealed_tier(tier):
    snapshot = files("cowork.factory").joinpath(f"model-policy-{SNAPSHOT_DATE.date().isoformat()}.json")
    models = json.loads(snapshot.read_text())["models"]
    # A family, a copied window or parameter, or a fallback the pricing page
    # doesn't publish would tell a reader which model serves the tier.
    assert not {"params", "context"} & models[tier].keys()
    assert models[tier].get("fallbacks", []) == PUBLISHED_FALLBACKS[tier]
    assert [alias for alias, row in models.items() if row.get("family") == tier] == []


def test_shipped_catalog_prices_an_air_prompt_over_272k_tokens_at_the_long_rates():
    air = load_snapshot()["mindshub_air"]
    assert air.fallbacks == ("gemini-flash",)
    assert air.long_context_from_tokens == 272_000
    assert (air.usd_per_mtok_input_long, air.usd_per_mtok_output_long) == (Decimal("0.20"), Decimal("0.75"))
    assert (air.usd_per_mtok_cache_read_long, air.usd_per_mtok_cache_write_long) == (Decimal("0.02"), Decimal("0.25"))


@pytest.fixture
def decision_row():
    return {
        "name": "test-decision",
        "provider": "test",
        "kind": "decision",
        "pricing": {
            "input": {"placeholder_unit_price_cents": Decimal("4.2")},
            "output": {"placeholder_unit_price_cents": 0},
        },
    }


@pytest.fixture
def specs(decision_row):
    return {
        "dynamic_configs": [
            {
                "name": CATALOG_NAME,
                "enabled": True,
                "rules": [],
                "defaultValue": {"models": {"gate": decision_row}},
            }
        ],
        "feature_gates": [],
        "layer_configs": [],
    }


def test_scoped_specs_use_the_shared_default(specs):
    assert parse_specs(payload=specs)["gate"].usd_per_mtok_input == Decimal("0.042")


@pytest.mark.parametrize(
    "changes",
    [
        {"dynamic_configs": []},
        {"feature_gates": [{"name": "other"}]},
        {"layer_configs": [{"name": "other"}]},
    ],
)
def test_rejects_specs_outside_the_catalog_scope(specs, changes):
    with pytest.raises(ValueError):
        parse_specs(payload={**specs, **changes})


def test_one_extra_config_refuses_the_whole_response(specs):
    specs["dynamic_configs"].append({"name": "another_config"})
    with pytest.raises(ValueError, match="exactly one"):
        parse_specs(payload=specs)


@pytest.mark.parametrize(
    "changes",
    [
        {"name": "some_other_config"},
        {"enabled": False},
        {"rules": [{"returnValue": {}}]},
        {"defaultValue": {"models": {}}},
    ],
)
def test_wrong_name_disabled_targeted_or_empty_policy_is_unusable(specs, changes):
    specs["dynamic_configs"][0].update(changes)
    with pytest.raises(ValueError):
        parse_specs(payload=specs)


@pytest.mark.parametrize("cents", [None, True, -1, "4.2", float("inf")])
def test_invalid_lane_refuses_the_whole_policy(decision_row, cents):
    broken = {
        **decision_row,
        "pricing": {
            **decision_row["pricing"],
            "input": {"placeholder_unit_price_cents": cents},
        },
    }
    with pytest.raises(ValueError):
        parse_policy(payload={"models": {"good": decision_row, "broken": broken}})


def test_missing_output_on_a_text_model_is_a_malformed_row(decision_row):
    del decision_row["pricing"]["output"]
    with pytest.raises(ValueError, match="output price"):
        parse_policy(payload={"models": {"gate": decision_row}})


def test_declared_long_threshold_needs_long_prices(decision_row):
    decision_row["long_context"] = {"threshold_tokens": 272_000}
    with pytest.raises(ValueError, match="threshold"):
        parse_policy(payload={"models": {"gate": decision_row}})
