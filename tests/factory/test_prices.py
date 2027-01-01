"""Request prices through the same catalog and SQLite session a record writer uses."""

from datetime import timedelta
from decimal import Decimal

import pytest

from cowork.factory.lineage import run_factory_migrations
from cowork.factory.price_catalog import SNAPSHOT_DATE, load_snapshot
from cowork.factory.price_store import import_prices
from cowork.factory.prices import PricingRequest, RequestPrice, Tokens, failover_model, price_request
from cowork.factory.write_path import write_transaction


@pytest.fixture
def catalog(factory_home):
    run_factory_migrations(db_uri=factory_home.db_uri)
    with write_transaction(db_uri=factory_home.db_uri) as session:
        import_prices(
            session=session, entries=load_snapshot(), effective_from=SNAPSHOT_DATE
        )
        yield session


@pytest.mark.parametrize(
    ("tokens", "expected"),
    [
        (Tokens(input_uncached=100_000, output=10_000), 300_000),
        (Tokens(input_uncached=272_000), 544_000),
        (Tokens(input_uncached=272_001), 1_088_004),
        (Tokens(input_uncached=1, cache_read=271_999), 27_202),
        (Tokens(input_uncached=1, cache_read=272_000), 54_404),
        (
            Tokens(
                input_uncached=100_000,
                cache_read=171_998,
                cache_write_5m=1,
                cache_write_1h=1,
                cache_write_unsplit=1,
            ),
            434_415,
        ),
    ],
)
def test_sol_snapshot_prices_the_whole_prompt(catalog, tokens, expected):
    request = PricingRequest(
        route="mindshub",
        requested_model="gpt-sol-6-1",
        model="gpt-6.1-sol",
        tokens=tokens,
    )
    assert price_request(session=catalog, request=request) == RequestPrice(
        usd_list=expected,
        price_source="mindshub_catalog",
    )


def test_anton_failover_uses_reply_model_and_unsplit_cache_writes(catalog):
    # Anton's input count is already uncached. Its usage sink reports cache
    # creation without a lifetime, and its output includes reasoning.
    request = PricingRequest(
        route="mindshub",
        requested_model="gpt-sol-6-1",
        model="claude-opus-5-5",
        tokens=Tokens(
            input_uncached=100_000,
            output=10_000,
            reasoning_output=5_000,
            cache_read=8_000,
            cache_write_unsplit=4_000,
        ),
        effort="high",
        search_calls=2,
        cost_usd=Decimal("99.00"),
    )
    # 100k × $4 + 10k × $20 + 8k × $0.20 + 4k × $5 per million.
    assert price_request(session=catalog, request=request) == RequestPrice(
        usd_list=621_600,
        price_source="mindshub_catalog",
    )


@pytest.mark.parametrize(("provider", "model", "searches", "expected"), [
    # 100 uncached input + 10 output at the matching provider's rates, plus billed native searches.
    ("anthropic", "claude-opus-5-5", 2, 20_600),
    ("openai", "gpt-6.1-sol", 0, 300),
    ("gemini", "gemini-3.1-pro-preview", 0, 320),
    ("openai_compatible", "gpt-6.1-sol", 0, None),
    ("anthropic", "gpt-6.1-sol", 0, None),
])
def test_anton_key_prices_the_serving_model_only_with_its_paying_provider(catalog, provider, model, searches, expected):
    request = PricingRequest(route="provider_key", provider=provider, model=model, requested_model="other",
                             search_calls=searches, tokens=Tokens(input_uncached=100, output=10))
    price = price_request(session=catalog, request=request)
    assert price.usd_list == expected
    assert price.unpriced_reason == ("no_row" if expected is None else None)


def test_an_image_uses_its_text_and_two_image_prices_and_requires_every_used_lane(catalog):
    request = PricingRequest(route="mindshub", model="gpt-image-2.6-flare",
                             tokens=Tokens(input_uncached=3, image_input=2, image_output=4))
    # Flare's text input costs $5, image input $8, and image output $30 per million.
    assert price_request(session=catalog, request=request).usd_list == 3 * 5 + 2 * 8 + 4 * 30
    without_image_rate = request.model_copy(update={"model": "gpt-6.1-sol"})
    assert price_request(session=catalog, request=without_image_rate).unpriced_reason == "no_row"


@pytest.mark.parametrize(
    ("requested", "served", "expected"),
    [
        ("gpt-sol-6-1", "gpt-6.1-sol", 300_000),
        ("gpt-sol-6-1", "claude-opus-5-5", 600_000),
        ("gpt-6.1-sol", "gpt-6.1-sol", 300_000),
        (" GPT-6.1-SoL ", "claude-opus-5-5", 600_000),
        ("opus-5.5", "claude-opus-5-5", 600_000),
    ],
)
def test_anton_charges_the_same_usage_at_the_model_that_answered(
    catalog, requested, served, expected
):
    request = PricingRequest(
        route="mindshub",
        requested_model=requested,
        model=served,
        tokens=Tokens(input_uncached=100_000, output=10_000),
    )
    assert price_request(session=catalog, request=request).usd_list == expected


@pytest.mark.parametrize(
    ("requested", "served", "tokens", "expected"),
    [
        ("mindshub_air", "mindshub_air", Tokens(input_uncached=100_000), 10_000),
        ("mindshub_blaze", "mindshub_blaze", Tokens(input_uncached=1_000_000), 990_000),
        ("mindshub_blaze", "mindshub_blaze", Tokens(cache_write_unsplit=1_000_000), 0),
        (None, "jev", Tokens(input_uncached=1_000_000, output=500_000), 42_000),
    ],
)
def test_router_and_jev_price_their_own_reported_alias(
    catalog, requested, served, tokens, expected
):
    request = PricingRequest(
        route="mindshub", requested_model=requested, model=served, tokens=tokens
    )
    assert price_request(session=catalog, request=request) == RequestPrice(
        usd_list=expected,
        price_source="mindshub_catalog",
    )


def test_fractional_lanes_round_only_after_they_are_added(catalog):
    request = PricingRequest(
        route="mindshub",
        model="mindshub_air",
        tokens=Tokens(input_uncached=3, cache_write_5m=2),
    )
    # 3 × 0.10 + 2 × 0.125 = 0.55 micro-USD.
    assert price_request(session=catalog, request=request).usd_list == 1


@pytest.mark.parametrize(
    ("dollars", "micros"), [("0.000000", 0), ("1.2345675", 1_234_568)]
)
def test_own_sign_in_takes_claude_estimate_even_when_fast(catalog, dollars, micros):
    request = PricingRequest(
        route="claude_own_sign_in",
        model=None,
        cost_usd=Decimal(dollars),
        speed="fast",
        tokens=Tokens(input_uncached=1000),
    )
    assert price_request(session=catalog, request=request) == RequestPrice(
        usd_list=micros,
        price_source="vendor_estimate",
    )


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        (
            "claude-opus-5-5",
            RequestPrice(usd_list=4_000, price_source="mindshub_catalog"),
        ),
        (
            "gpt-6.1-sol",
            RequestPrice(
                usd_list=None, price_source="unpriced", unpriced_reason="no_row"
            ),
        ),
    ],
)
def test_claude_without_an_estimate_requires_its_providers_model(
    catalog, model, expected
):
    request = PricingRequest(
        route="claude_own_sign_in", model=model, tokens=Tokens(input_uncached=1_000)
    )
    assert price_request(session=catalog, request=request) == expected


@pytest.mark.parametrize(
    ("requested", "served", "speed", "reason"),
    [
        (None, "unknown", None, "no_row"),
        ("gpt-sol-6-1", None, None, "no_row"),
        ("unknown", "claude-opus-5-5", None, "no_row"),
        ("gpt-sol-6-1", "jev", None, "no_row"),
        ("gpt-6.1-sol", "jev", None, "no_row"),
        ("gpt-sol-6-1", "mindshub_blaze", None, "no_row"),
        ("gpt-sol-6-1", "gpt-6.1-sol", "fast", "fast_tier"),
    ],
)
def test_unpriceable_requests_keep_their_reason(
    catalog, requested, served, speed, reason
):
    request = PricingRequest(
        route="mindshub",
        requested_model=requested,
        model=served,
        speed=speed,
        tokens=Tokens(input_uncached=1),
    )
    assert price_request(session=catalog, request=request) == RequestPrice(
        usd_list=None,
        price_source="unpriced",
        unpriced_reason=reason,
    )


def test_catalog_order_breaks_spelling_ties_but_an_exact_key_wins(catalog):
    entries = load_snapshot()
    # A live policy can give Jev a spelling already claimed by a later row.
    jev = entries["jev"].model_copy(
        update={"accepted_aliases": ("gpt-sol", " GPT-6.1-Sol ")}
    )
    import_prices(
        session=catalog,
        entries={"jev": jev, "gpt-sol": entries["gpt-sol"]},
        effective_from=SNAPSHOT_DATE + timedelta(days=1),
    )
    for requested, served, expected in (
        ("gpt-sol", "gpt-6.1-sol", 2_000),
        ("gpt-6.1-sol", "jev-1.13.0", 42),
    ):
        request = PricingRequest(
            route="mindshub",
            requested_model=requested,
            model=served,
            tokens=Tokens(input_uncached=1_000),
        )
        assert price_request(session=catalog, request=request).usd_list == expected


@pytest.mark.parametrize("requested", [None, "gpt-sol-6-1", "gpt-sol", "gpt-6.1-sol"])
def test_same_name_at_different_prices_is_ambiguous_even_with_a_matching_alias(
    catalog, requested
):
    entries = load_snapshot()
    entries["gpt-sol"] = entries["gpt-sol"].model_copy(
        update={"usd_per_mtok_input": Decimal("50")}
    )
    import_prices(
        session=catalog,
        entries=entries,
        effective_from=SNAPSHOT_DATE + timedelta(days=1),
    )
    request = PricingRequest(
        route="mindshub",
        requested_model=requested,
        model="gpt-6.1-sol",
        tokens=Tokens(input_uncached=1_000),
    )
    assert price_request(session=catalog, request=request) == RequestPrice(
        usd_list=None,
        price_source="unpriced",
        unpriced_reason="price_ambiguous",
    )


def test_a_used_lane_without_a_price_leaves_the_whole_call_unpriced(catalog):
    request = PricingRequest(
        route="mindshub",
        model="jev",
        tokens=Tokens(input_uncached=100_000, cache_read=1),
    )
    assert price_request(session=catalog, request=request) == RequestPrice(
        usd_list=None,
        price_source="unpriced",
        unpriced_reason="no_row",
    )


@pytest.mark.parametrize(
    ("route", "requested", "served", "expected"),
    [
        # Each alias's own model answers, under the alias or another spelling.
        ("mindshub", "sonnet", "claude-sonnet-5-5", None),
        ("mindshub", "opus-5.5", "claude-opus-5-5", None),
        ("mindshub", "mindshub_air", "mindshub_air", None),
        # Another model answers in the alias's place.
        ("mindshub", "sonnet", "gpt-6-astra", "gpt-6-astra"),
        ("mindshub", "gpt-sol-6-1", "claude-opus-5-5", "claude-opus-5-5"),
        # Nothing names the model the request asked for.
        ("mindshub", None, "claude-sonnet-5-5", None),
        ("mindshub", "sonnet-3", "claude-3-sonnet", None),
        # MindsHub never served a request on the user's own sign-in.
        ("claude_own_sign_in", "opus-5.5", "claude-sonnet-5-5", None),
    ],
)
def test_a_failover_is_a_mindshub_request_that_another_model_answered(
    catalog, route, requested, served, expected
):
    request = PricingRequest(
        route=route,
        requested_model=requested,
        model=served,
        tokens=Tokens(output=1),
    )
    assert failover_model(session=catalog, request=request) == expected
