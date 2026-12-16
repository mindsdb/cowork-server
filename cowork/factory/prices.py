"""Price a settled model request, and name the model that answered it in a
failover, in the transaction that first records it."""

import re
from collections.abc import Iterable
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt
from sqlmodel import Session

from cowork.factory.measurement_contracts import (
    SQLITE_MAX, ClaudeProxyOutcome, Effort, PriceRoute, RequestSpeed, RequestStatus, Tokens, UnpricedReason,
)
from cowork.factory.price_catalog import CODEX_PROVIDER_PRICES, PriceEntry, ProviderPagePrice
from cowork.factory.price_store import current_prices

CONCEALED_TIERS = frozenset({"mindshub_air", "mindshub_blaze", "jev"})


class PricingRequest(BaseModel):
    """Observed usage with the payment route and the model reported by the reply."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    route: PriceRoute
    provider: str | None = None
    model: str | None
    requested_model: str | None = None
    tokens: Tokens
    cost_usd: Annotated[Decimal, Field(ge=0, allow_inf_nan=False)] | None = None
    speed: RequestSpeed | None = None
    status: RequestStatus = "ok"
    effort: Effort | None = None
    search_calls: NonNegativeInt = 0
    usage_known: bool = True
    claude_proxy: ClaudeProxyOutcome | None = None


class RequestPrice(BaseModel):
    """The price and its provenance at settlement, or why it was unpriced."""

    model_config = ConfigDict(frozen=True)

    usd_list: int | None
    price_source: Literal["mindshub_catalog", "provider_page", "vendor_estimate", "unpriced"]
    unpriced_reason: UnpricedReason | None = None
    price_source_url: str | None = Field(default=None, exclude_if=lambda v: v is None)
    price_effective_from: date | None = Field(default=None, exclude_if=lambda v: v is None)


def _unpriced(*, reason: UnpricedReason) -> RequestPrice:
    return RequestPrice(usd_list=None, price_source="unpriced", unpriced_reason=reason)


def _catalog_cost(*, tokens: Tokens, entry: PriceEntry, native_search_calls: int = 0) -> RequestPrice:
    long = (
        entry.long_context_from_tokens is not None
        and tokens.input_total > entry.long_context_from_tokens
    )
    lanes = (
        (
            tokens.input_uncached,
            entry.usd_per_mtok_input_long if long else entry.usd_per_mtok_input,
        ),
        (
            tokens.output,
            entry.usd_per_mtok_output_long if long else entry.usd_per_mtok_output,
        ),
        (
            tokens.cache_read,
            entry.usd_per_mtok_cache_read_long
            if long
            else entry.usd_per_mtok_cache_read,
        ),
        (
            tokens.cache_writes,
            entry.usd_per_mtok_cache_write_long
            if long
            else entry.usd_per_mtok_cache_write_5m,
        ),
        (tokens.image_input, entry.usd_per_mtok_image_input),
        (tokens.image_output, entry.usd_per_mtok_image_output),
        # A search price is USD per thousand calls, or 1,000 micro-USD per call per dollar.
        (native_search_calls * 1_000, entry.usd_per_1k_search_calls),
    )
    # One USD per million tokens equals one micro-USD per token. Catalog rows use
    # the five-minute rate for every cache write and exclude the inference
    # service's search.
    micros = Decimal(0)
    for count, rate in lanes:
        if count:
            if rate is None:
                return _unpriced(reason="no_row")
            micros += count * rate
    rounded = micros.to_integral_value(rounding=ROUND_HALF_UP)
    if rounded > SQLITE_MAX:
        return _unpriced(reason="cost_out_of_range")
    return RequestPrice(
        usd_list=int(rounded),
        price_source=entry.source,
        price_source_url=entry.source_url if isinstance(entry, ProviderPagePrice) else None,
        price_effective_from=entry.effective_from if isinstance(entry, ProviderPagePrice) else None,
    )


def requested_entry(*, entries: dict[str, PriceEntry], requested: str) -> PriceEntry | None:
    """The entry a request's ``requested_model`` names: the exact key first, then
    the first entry, in auth's catalog order, that accepts the spelling."""
    if requested in entries:
        return entries[requested]
    wanted = requested.strip().casefold()
    for entry in entries.values():
        if any(alias.strip().casefold() == wanted for alias in entry.accepted_aliases):
            return entry
    return None


def _requested_row(entries: dict[str, PriceEntry], request: PricingRequest) -> PriceEntry | None:
    wire = request.requested_model
    if wire is None:
        return None
    if request.claude_proxy == "served":
        # Messages maps Claude Code's discovery namespace directly onto catalog aliases.
        # Real Claude IDs use the published pin when present, then their family head.
        undecorated = re.sub(r"\[[^\]]*\]\s*$", "", wire).strip()
        if undecorated.startswith("anthropic-"):
            wire = undecorated.removeprefix("anthropic-")
        elif undecorated.lower().startswith("claude"):
            pinned = requested_entry(entries=entries, requested=undecorated)
            if pinned is not None:
                return pinned
            for family in ("opus", "sonnet", "haiku", "fable"):
                if family in undecorated.lower():
                    return entries.get(family)
        # Once Messages has mapped the model ID, the inference gate removes these
        # optional spellings before consulting its catalog. Other suffixes stay literal.
        wire = wire.removeprefix("latest:")
        base, separator, profile = wire.rpartition(":")
        if separator and profile in {"lite", "crush"}:
            wire = base
    return requested_entry(entries=entries, requested=wire)


def _failover(request: PricingRequest, entry: PriceEntry | None) -> str | None:
    if request.route != "mindshub" or entry is None or request.model in (request.requested_model, entry.model, entry.alias):
        return None
    return request.model


def failover_model(*, session: Session, request: PricingRequest) -> str | None:
    """The model that answered a MindsHub request in place of the model its
    requested alias names in the current catalog, or None.

    The request writer calls this once, as the request settles, and stores the
    answer: a later catalog can map the alias to another model, which says
    nothing about this request. A request on the user's own Claude sign-in,
    which MindsHub never served, names none, and so does an alias the catalog
    doesn't hold, which can't say which model it names.
    """
    requested, served = request.requested_model, request.model
    if request.route != "mindshub" or requested is None or served is None or served == requested:
        return None
    # A request names an alias, which its own model answers: "sonnet" by
    # claude-sonnet-5-5. Any other model is a failover.
    return _failover(request, _requested_row(current_prices(session=session), request))


def _eligible_entry(
    *, entries: dict[str, PriceEntry], request: PricingRequest, requested: PriceEntry | None
) -> PriceEntry | None:
    """Match only the requested alias and the fallbacks the inference service may try for it."""
    if request.model is None:
        return None
    candidates: Iterable[PriceEntry]
    if request.route == "claude_own_sign_in":
        candidates = (row for row in entries.values() if row.provider == "anthropic")
    elif request.route in {"codex_own_sign_in", "provider_key"}:
        candidates = entries.values()
    elif request.requested_model is None:
        if request.model in CONCEALED_TIERS:
            return entries.get(request.model)
        candidates = entries.values()
    else:
        if requested is None:
            return None
        candidates = (
            entries[alias]
            for alias in (requested.alias, *requested.fallbacks)
            if alias in entries
        )

    for row in candidates:
        if row.model == request.model or (
            request.route == "mindshub"
            and row.alias in CONCEALED_TIERS
            and row.alias == request.model
        ):
            return row
    return None


def price_request(*, session: Session, request: PricingRequest) -> RequestPrice:
    """Call on first insert, with the request writer's session and its current prices."""
    price, _, _ = price_at_settlement(session=session, request=request)
    return price


def price_at_settlement(*, session: Session, request: PricingRequest) -> tuple[RequestPrice, str | None, str | None]:
    """Resolve the price, provider and failover model from a single catalog snapshot."""
    if not request.usage_known:
        return _unpriced(reason="usage_unknown"), request.provider, None
    if request.route == "codex_own_sign_in":
        if request.status == "error" and request.tokens.input_total == request.tokens.output == 0:
            return RequestPrice(usd_list=0, price_source="mindshub_catalog"), "openai", None
        if request.speed != "normal":
            reason = "fast_tier" if request.speed == "fast" else "tier_unknown"
            return _unpriced(reason=reason), "openai", None
    if request.claude_proxy == "error":
        # No upstream reply or billable tokens. Even a missing catalog must leave the rollup priced.
        return RequestPrice(usd_list=0, price_source="mindshub_catalog"), None, None
    if request.claude_proxy in ("not_proxied", "served_unknown"):
        return _unpriced(reason=request.claude_proxy), None, None
    if request.route == "claude_own_sign_in" and request.cost_usd is not None:
        micros = request.cost_usd * 1_000_000
        return RequestPrice(
            usd_list=int(micros.to_integral_value(rounding=ROUND_HALF_UP)),
            price_source="vendor_estimate",
        ), None, None
    if request.speed == "fast" and request.claude_proxy != "served":
        return _unpriced(reason="fast_tier"), None, failover_model(session=session, request=request)

    entries = current_prices(session=session)
    if request.route == "provider_key":
        # A custom OpenAI-compatible endpoint can report a public vendor's model id at any rate.
        if request.provider not in {"anthropic", "openai", "gemini"}:
            return _unpriced(reason="no_row"), request.provider, None
        entries = {key: row for key, row in entries.items() if row.provider == request.provider}
    if request.route == "codex_own_sign_in":
        entries = {key: row for key, row in entries.items() if row.provider == "openai"}
        # A tab reports the API's model ID. A matching catalog schedule takes precedence over the bundled fallback.
        if request.model and not any(row.model == request.model for row in entries.values()):
            fallback = CODEX_PROVIDER_PRICES.get(request.model)
            if fallback is not None:
                return _catalog_cost(tokens=request.tokens, entry=fallback), "openai", None
    requested = _requested_row(entries, request)
    failover = _failover(request, requested)
    entry = _eligible_entry(entries=entries, request=request, requested=requested)
    provider = entry.provider if entry is not None else None
    if request.speed == "fast":
        return _unpriced(reason="fast_tier"), provider, failover
    if entry is None and request.route == "provider_key":
        return _unpriced(reason="no_row"), request.provider, None
    if entry is None:
        return _unpriced(reason="no_row"), "openai" if request.route == "codex_own_sign_in" else None, failover
    # A concealed tier's reported alias identifies the exact price row, even
    # when its hidden backing model shares a name with a differently priced row.
    if entry.alias in CONCEALED_TIERS and entry.alias == request.model:
        return _catalog_cost(tokens=request.tokens, entry=entry), provider, failover
    # A reply identifies a model by name. Even a matching alias cannot
    # disambiguate two different price schedules published under that name.
    metadata = {"alias", "model", "provider", "accepted_aliases", "fallbacks", "source", "source_url"}
    schedule = entry.model_dump(exclude=metadata)
    for row in entries.values():
        if row.model == entry.model and row.model_dump(exclude=metadata) != schedule:
            if request.route == "codex_own_sign_in" and entry.model in CODEX_PROVIDER_PRICES:
                return _catalog_cost(tokens=request.tokens, entry=CODEX_PROVIDER_PRICES[entry.model]), provider, None
            return _unpriced(reason="price_ambiguous"), provider, failover
    search_calls = request.search_calls if request.route == "provider_key" else 0
    return _catalog_cost(tokens=request.tokens, entry=entry, native_search_calls=search_calls), provider, failover
