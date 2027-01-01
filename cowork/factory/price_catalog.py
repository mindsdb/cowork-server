"""Read the Factory's dated price snapshot and the shared MindsHub catalog."""

import json
from datetime import UTC, date, datetime
from decimal import Decimal
from importlib.resources import files
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, StrictBool

SNAPSHOT_DATE = datetime(2026, 12, 2, tzinfo=UTC)
CATALOG_NAME = "mindshub_model_policy_v1"

Name = Annotated[str, Field(min_length=1)]
Rate = Annotated[Decimal, Field(ge=0, allow_inf_nan=False)]
Threshold = Annotated[int, Field(strict=True, gt=0)]


class PriceEntry(BaseModel):
    """One alias's prices in USD per million tokens, with search per thousand calls."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    alias: Name
    provider: Name
    model: Name
    accepted_aliases: tuple[Name, ...] = ()
    fallbacks: tuple[Name, ...] = ()
    usd_per_mtok_input: Rate
    usd_per_mtok_output: Rate | None = None
    usd_per_mtok_cache_read: Rate | None = None
    usd_per_mtok_cache_write_5m: Rate | None = None
    usd_per_mtok_cache_write_1h: Rate | None = None
    usd_per_1k_search_calls: Rate | None = None
    usd_per_mtok_image_input: Rate | None = None
    usd_per_mtok_image_output: Rate | None = None
    long_context_from_tokens: Threshold | None = None
    usd_per_mtok_input_long: Rate | None = None
    usd_per_mtok_output_long: Rate | None = None
    usd_per_mtok_cache_read_long: Rate | None = None
    usd_per_mtok_cache_write_long: Rate | None = None
    source: Literal["mindshub_catalog", "provider_page"] = "mindshub_catalog"
    source_url: str = "https://mindshub.ai/pricing"


class ProviderPagePrice(PriceEntry):
    """A bundled OpenAI price for a model missing from the live catalog."""

    provider: Literal["openai"] = "openai"
    source: Literal["provider_page"] = "provider_page"
    source_url: str = Field(pattern=r"^https://")
    effective_from: date


# Every publicly priced model in the recorded Codex picker is in the bundled catalog.
# A model without a published price stays unpriced.
CODEX_PROVIDER_PRICES: dict[str, ProviderPagePrice] = {}


def _usd_from_price_point(value: object) -> Decimal:
    cents = (
        value.get("placeholder_unit_price_cents") if isinstance(value, dict) else None
    )
    if isinstance(cents, bool) or not isinstance(cents, (int, float, Decimal)):
        raise ValueError("Expected a numeric price in cents")
    cents = Decimal(str(cents))
    if not cents.is_finite():
        raise ValueError("Expected a finite price in cents")
    return cents / 100


_CatalogRate = Annotated[Rate, BeforeValidator(_usd_from_price_point)]


class _TokenRates(BaseModel):
    input: _CatalogRate
    output: _CatalogRate | None = None
    cached_input: _CatalogRate | None = None
    cache_write: _CatalogRate | None = None


class _Pricing(_TokenRates):
    search: _CatalogRate | None = None
    image_input: _CatalogRate | None = None
    image_output: _CatalogRate | None = None
    long_context: _TokenRates | None = None


class _LongContext(BaseModel):
    threshold_tokens: Threshold


class _Caching(BaseModel):
    write_billable: StrictBool


class _CatalogRow(BaseModel):
    name: Name
    provider: Name
    accepted_aliases: tuple[Name, ...] = ()
    fallbacks: tuple[Name, ...] = ()
    kind: str | None = None
    embedding: StrictBool = False
    pricing: _Pricing
    caching: _Caching | None = None
    long_context: _LongContext | None = None

    def _write_rate(self, *, rates: _TokenRates) -> Decimal | None:
        if self.caching is None:
            return rates.cache_write
        if self.caching.write_billable != (rates.cache_write is not None):
            raise ValueError(
                "Cache write price disagrees with the model's billing declaration"
            )
        # A separately counted creation on a model with nonbillable writes is free.
        # The creation still counts towards the long-context threshold.
        return rates.cache_write if self.caching.write_billable else Decimal(0)

    def entry(self, *, alias: str) -> PriceEntry:
        base = self.pricing
        long = base.long_context
        if (long is None) != (self.long_context is None):
            raise ValueError(
                "Long-context pricing and threshold must be supplied together"
            )
        if base.output is None and not (self.embedding or self.kind == "image"):
            raise ValueError("Missing output price for a model that produces text")
        if self.caching is not None and base.cached_input is None:
            raise ValueError("Missing cached input price")
        if long is not None and (long.output is None or long.cached_input is None):
            raise ValueError("Missing long-context output or cached input price")

        return PriceEntry(
            alias=alias,
            provider=self.provider,
            model=self.name,
            accepted_aliases=self.accepted_aliases,
            fallbacks=self.fallbacks,
            usd_per_mtok_input=base.input,
            usd_per_mtok_output=base.output,
            usd_per_mtok_cache_read=base.cached_input,
            usd_per_mtok_cache_write_5m=self._write_rate(rates=base),
            usd_per_1k_search_calls=base.search,
            usd_per_mtok_image_input=base.image_input,
            usd_per_mtok_image_output=base.image_output,
            long_context_from_tokens=self.long_context.threshold_tokens
            if self.long_context
            else None,
            usd_per_mtok_input_long=long.input if long else None,
            usd_per_mtok_output_long=long.output if long else None,
            usd_per_mtok_cache_read_long=long.cached_input if long else None,
            usd_per_mtok_cache_write_long=self._write_rate(rates=long)
            if long
            else None,
        )


class _Policy(BaseModel):
    models: Annotated[dict[Name, _CatalogRow], Field(min_length=1)]


def parse_policy(*, payload: object) -> dict[str, PriceEntry]:
    """Validate the complete catalog before making any of its prices available."""
    policy = _Policy.model_validate(payload)
    return {alias: row.entry(alias=alias) for alias, row in policy.models.items()}


def parse_specs(*, payload: object) -> dict[str, PriceEntry]:
    """Read the single shared default that Cowork's Statsig Target App exposes."""
    if not isinstance(payload, dict):
        raise ValueError("Expected a Statsig specs object")
    configs = payload.get("dynamic_configs")
    if not isinstance(configs, list) or len(configs) != 1:
        raise ValueError("Expected exactly one dynamic config")
    if payload.get("feature_gates", []) != [] or payload.get("layer_configs", []) != []:
        raise ValueError("Unexpected features in the catalog Target App")
    config = configs[0]
    if not isinstance(config, dict) or config.get("name") != CATALOG_NAME:
        raise ValueError("Missing the model policy config")
    if config.get("enabled", True) is not True or config.get("rules", []) != []:
        raise ValueError(
            "Expected the shared, enabled model policy without targeting rules"
        )
    return parse_policy(payload=config.get("defaultValue"))


def load_snapshot() -> dict[str, PriceEntry]:
    filename = f"model-policy-{SNAPSHOT_DATE.date().isoformat()}.json"
    with files("cowork.factory").joinpath(filename).open("rb") as snapshot:
        return parse_policy(payload=json.load(snapshot, parse_float=Decimal))
