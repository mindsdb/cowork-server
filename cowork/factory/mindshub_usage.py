"""What MindsHub billed for an agent's requests.

Every request a harness sends through MindsHub carries a ``Langfuse-Session-Id``.
MindsHub answers ``GET /v1/usage/sessions/{id}`` with the caller's own requests
in that session and their list-price estimate. This module reads every id an
agent used, sums the answers and stores the sum on the agent's run rollup
(``usd_mindshub_total``, ``mindshub_unpriced_requests``, ``mindshub_truncated``).

The worker uses the inference origin and credential for the paying harness. A redirect is never
followed, so the key never reaches a host the harness does not already call.

A 404 means MindsHub holds no request of the caller's in that session. Any other
failure means the figure could not be read, and nothing is written, so an
earlier total stays in place rather than turning into a smaller or empty one.
A read with no priced request doesn't empty a priced total, and a read that
counts more unpriced requests, or that MindsHub truncated, doesn't lower one
(``store_mindshub_total``).

``cowork.factory.mindshub_reads`` decides when a read runs; its module
docstring lists the triggers.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal
from typing import Annotated, Literal, Self
from urllib.parse import quote

import httpx
import sqlalchemy as sa
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, ValidationError
from sqlmodel import Session, select

from cowork.coding.inference_proxy import inference_url
from cowork.factory import measurement_rollup_tables as tables
from cowork.factory.dialect import on_postgresql
from cowork.factory.measurement_contracts import RequestInput
from cowork.factory.measurement_rollups import measurement_work_item_id
from cowork.factory.models import FactoryRequestRecordRow, PendingMeasurement
from cowork.factory.work_item_cost import save_cost_line

#: Timeout for each step of one usage read: connecting, sending, and each read of the answer.
_TIMEOUT_S = 5.0

_MICROS_PER_USD = Decimal(1_000_000)

UsdEstimate = Annotated[float, Field(ge=0, allow_inf_nan=False)]
#: What the run rollup's integer columns hold, so a figure too large to store
#: fails the read that made it rather than the write that stores it.
StoredCount = Annotated[int, Field(ge=0, le=2**63 - 1)]


class MindshubUsageRequest(BaseModel):
    """One request in MindsHub's answer for a session."""

    model_config = ConfigDict(extra="ignore")

    id: str
    timestamp: datetime | None = None
    model: str | None = None
    input_tokens: NonNegativeInt = 0
    output_tokens: NonNegativeInt = 0
    cached_input_tokens: NonNegativeInt = 0
    cache_write_tokens: NonNegativeInt = 0
    estimated_cost_usd: UsdEstimate | None = None
    included: bool = False


class MindshubSessionUsage(BaseModel):
    """MindsHub's answer for one session.

    ``estimated_cost_usd`` sums the priced requests and is None when none could
    be priced; ``unpriced_requests`` counts the requests it leaves out.
    ``truncated`` is set when the session had more requests than MindsHub
    returns, and then the figures cover the returned requests only.
    """

    model_config = ConfigDict(extra="ignore")

    session_id: str
    requests: list[MindshubUsageRequest]
    estimated_cost_usd: UsdEstimate | None
    unpriced_requests: NonNegativeInt = 0
    included_requests: NonNegativeInt = 0
    truncated: bool = False


@dataclass
class AntonUsageCounts:
    """Only the four disjoint lanes the gateway exposes. Image and reasoning splits stay local."""

    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    cache_write_tokens: int = 0
    unknown_requests: int = 0

    @property
    def token_counts(self) -> tuple[int, int, int, int]:
        return self.input_tokens, self.output_tokens, self.cached_input_tokens, self.cache_write_tokens


#: The chat's gateway-comparable calls, settled and pending, and their four
#: token lanes, as the aggregate below reads them on SQLite.
_ANTON_CALLS = """
        WITH calls(tokens, known) AS (
            SELECT tokens, usage_known FROM factory_request_records
            WHERE session_id = :sid AND source = 'anton' AND payer = 'mindshub'
              AND gateway_session_id = :sid AND model != 'jev'
            UNION ALL
            SELECT json_extract(payload, '$.tokens'), coalesce(json_extract(payload, '$.usage_known'), 1)
            FROM factory_pending_requests
            WHERE session_id = :sid AND source = 'anton_stream' AND json_extract(payload, '$.route') = 'mindshub'
              AND json_extract(payload, '$.gateway_session_id') = :sid AND json_extract(payload, '$.model') != 'jev'
        ), lanes AS (
            SELECT known, coalesce(json_extract(tokens, '$.input_uncached'), 0) AS input_tokens,
                   coalesce(json_extract(tokens, '$.output'), 0) AS output_tokens,
                   coalesce(json_extract(tokens, '$.cache_read'), 0) AS cached_input_tokens,
                   coalesce(json_extract(tokens, '$.cache_write_5m'), 0)
                   + coalesce(json_extract(tokens, '$.cache_write_1h'), 0)
                   + coalesce(json_extract(tokens, '$.cache_write_unsplit'), 0) AS cache_write_tokens
            FROM calls
        )
    """
#: The same calls and lanes on PostgreSQL. ``usage_known`` is a boolean there,
#: and each lane is ``numeric``, so the sums never overflow and stay exact.
_ANTON_CALLS_POSTGRESQL = """
        WITH calls(tokens, known) AS (
            SELECT tokens, usage_known FROM factory_request_records
            WHERE session_id = :sid AND source = 'anton' AND payer = 'mindshub'
              AND gateway_session_id = :sid AND model != 'jev'
            UNION ALL
            SELECT payload -> 'tokens', coalesce((payload ->> 'usage_known')::boolean, true)
            FROM factory_pending_requests
            WHERE session_id = :sid AND source = 'anton_stream' AND payload ->> 'route' = 'mindshub'
              AND payload ->> 'gateway_session_id' = :sid AND payload ->> 'model' != 'jev'
        ), lanes AS (
            SELECT known, coalesce((tokens ->> 'input_uncached')::numeric, 0) AS input_tokens,
                   coalesce((tokens ->> 'output')::numeric, 0) AS output_tokens,
                   coalesce((tokens ->> 'cache_read')::numeric, 0) AS cached_input_tokens,
                   coalesce((tokens ->> 'cache_write_5m')::numeric, 0)
                   + coalesce((tokens ->> 'cache_write_1h')::numeric, 0)
                   + coalesce((tokens ->> 'cache_write_unsplit')::numeric, 0) AS cache_write_tokens
            FROM calls
        )
    """


def anton_local_counts(*, session: Session, session_id: str) -> AntonUsageCounts:
    """Count pending and settled observations in a single snapshot.

    The worker and the request writer can wake on the same 30-second deadline.
    An untagged background call, a key-paid call, and Jev each have a local
    price but cannot contribute to the chat's gateway comparison.
    """
    calls = _ANTON_CALLS_POSTGRESQL if on_postgresql(session) else _ANTON_CALLS
    aggregate = """
        SELECT count(*), coalesce(sum(input_tokens) FILTER (WHERE known), 0),
               coalesce(sum(output_tokens) FILTER (WHERE known), 0),
               coalesce(sum(cached_input_tokens) FILTER (WHERE known), 0),
               coalesce(sum(cache_write_tokens) FILTER (WHERE known), 0), count(*) FILTER (WHERE NOT known)
        FROM lanes
    """
    parameters = {"sid": session_id}
    try:
        # PostgreSQL sums ``numeric``, which its driver reads as Decimal.
        return AntonUsageCounts(*(int(value) for value in session.execute(sa.text(calls + aggregate), parameters).one()))
    except sa.exc.OperationalError as error:
        if str(error.orig) != "integer overflow":
            raise
    # Each receipt fits SQLite, but the lifetime sum of several valid receipts need not.
    # This exceptional reader-only path retains exact integer precision and streams the same filtered rows.
    result = AntonUsageCounts()
    for row in session.execute(sa.text(calls + "SELECT * FROM lanes"), parameters):
        result.requests += 1
        if row.known:
            result.input_tokens += row.input_tokens
            result.output_tokens += row.output_tokens
            result.cached_input_tokens += row.cached_input_tokens
            result.cache_write_tokens += row.cache_write_tokens
        else:
            result.unknown_requests += 1
    return result


class MindshubTotal(BaseModel):
    """The sum of an agent's session reads, in the run rollup's units."""

    usd_micros: StoredCount | None
    unpriced_requests: StoredCount
    included_requests: StoredCount | None = None
    truncated: bool

    @classmethod
    def from_reads(cls, *, reads: list[MindshubSessionUsage], retain_included: bool = False) -> Self:
        """Sum the reads. ``usd_micros`` is None only when no read carries a price."""
        priced = [
            int((Decimal(str(read.estimated_cost_usd)) * _MICROS_PER_USD).quantize(Decimal(1), rounding=ROUND_HALF_UP))
            for read in reads
            if read.estimated_cost_usd is not None
        ]
        return cls(
            usd_micros=sum(priced) if priced else None,
            unpriced_requests=sum(read.unpriced_requests for read in reads),
            included_requests=(sum(max(read.included_requests, sum(row.included for row in read.requests))
                                   for read in reads) if retain_included else None),
            truncated=any(read.truncated for read in reads),
        )


class MindshubUsageUnavailable(Exception):
    """MindsHub's usage for a session could not be read."""


def _usage_url(*, minds_url: str, langfuse_id: str) -> str:
    return inference_url(minds_url, f"usage/sessions/{quote(langfuse_id, safe='')}")


def _client() -> httpx.Client:
    # No redirects: the bearer must not follow a redirect to another host.
    return httpx.Client(timeout=_TIMEOUT_S, follow_redirects=False)


def fetch_session_usage(
    *, client: httpx.Client, minds_url: str, langfuse_id: str, api_key: str,
) -> MindshubSessionUsage | None:
    """MindsHub's usage for one session, or None when it holds no request of the caller's there.

    Raises ``MindshubUsageUnavailable`` for a network error, any status other
    than 200 or 404, a body that does not validate, or an answer for another
    session.
    """
    try:
        response = client.get(_usage_url(minds_url=minds_url, langfuse_id=langfuse_id), headers={"Authorization": f"Bearer {api_key}"})
    except httpx.HTTPError as error:
        raise MindshubUsageUnavailable("usage read failed") from error
    if response.status_code == 404:
        return None
    if response.status_code != 200:
        raise MindshubUsageUnavailable(f"usage read answered HTTP {response.status_code}")
    try:
        usage = MindshubSessionUsage.model_validate_json(response.content)
    except ValidationError as error:
        raise MindshubUsageUnavailable("usage read answered a body that does not validate") from error
    if usage.session_id != langfuse_id:
        raise MindshubUsageUnavailable("usage read answered for another session")
    return usage


def engine_langfuse_ids(*, session: Session, session_id: str) -> list[str]:
    """The distinct Langfuse ids an engine session's requests carried, sorted.

    The main thread's id is each request's ``harness_session_id``; a subagent
    thread's id is its request's ``agent_id``. Requests still waiting to settle
    count too, since an agent often ends within a request's settle delay.
    """
    rows = list(session.exec(
        select(FactoryRequestRecordRow.harness_session_id, FactoryRequestRecordRow.maker,
               FactoryRequestRecordRow.agent_id)
        .where(FactoryRequestRecordRow.session_id == session_id, FactoryRequestRecordRow.source == "engine")
        .distinct()
    ).all())
    for payload in session.exec(select(PendingMeasurement.payload).where(
        PendingMeasurement.session_id == session_id, PendingMeasurement.source == "engine",
    )):
        pending = RequestInput.model_validate(payload)
        rows.append((pending.harness_session_id, pending.maker, pending.agent_id))
    ids: set[str] = set()
    for harness_session_id, maker, agent_id in rows:
        if harness_session_id:
            ids.add(harness_session_id)
        if maker == "subagent" and agent_id:
            ids.add(agent_id)
    return sorted(ids)


#: What ``store_mindshub_total`` did: wrote newer figures, found them equal to
#: the stored ones, kept a priced total that the read would have emptied or
#: lowered, or found no run rollup.
StoreOutcome = Literal["stored", "unchanged", "kept", "no_rollup"]


def _stored_figures(*, session: Session, session_id: str) -> sa.Row | None:
    return session.execute(
        sa.select(
            tables.runs.c.usd_mindshub_total, tables.runs.c.mindshub_unpriced_requests, tables.runs.c.mindshub_truncated,
            tables.runs.c.mindshub_included_requests,
        ).where(tables.runs.c.session_id == session_id)
    ).first()


def mindshub_total_missing(*, session: Session, session_id: str) -> bool:
    """True when the session has a run rollup and no read has stored MindsHub figures on it yet."""
    stored = _stored_figures(session=session, session_id=session_id)
    return stored is not None and stored.mindshub_unpriced_requests is None


def clear_incomplete_mindshub_total(*, session: Session, session_id: str) -> None:
    updated = session.execute(sa.update(tables.runs).where(
        tables.runs.c.session_id == session_id, tables.runs.c.mindshub_unpriced_requests.is_not(None),
    ).values(usd_mindshub_total=None, mindshub_unpriced_requests=None, mindshub_truncated=False,
             mindshub_included_requests=None))
    if updated.rowcount:
        save_cost_line(session=session, work_item_id=measurement_work_item_id(session=session, session_id=session_id))


def keep_previous_total(usd_micros: int | None, unpriced_requests: int | None, total: MindshubTotal) -> bool:
    return usd_micros is not None and (
        total.usd_micros is None or (total.usd_micros < usd_micros
                                     and (total.unpriced_requests > (unpriced_requests or 0) or total.truncated))
    )


def store_mindshub_total(*, session: Session, session_id: str, total: MindshubTotal,
                         from_payer_subtotals: bool = False, short_read: bool = False) -> StoreOutcome:
    """Overwrite the run rollup's MindsHub figures with a newer read.

    A read never lowers a priced total while it counts more unpriced requests
    than the stored one, or while MindsHub truncated it, and a read with no
    priced request never empties it. MindsHub answers with fewer priced
    requests while it can't price yet or while its price lookup fails, and a
    truncated answer sums only part of the session, so the stored figure is
    the better one. ``cowork.factory.mindshub_reads._settle`` reads a kept
    answer again. For an aggregate of separately metered payers, each subtotal
    already applied this check against its own former figures.
    """
    stored = _stored_figures(session=session, session_id=session_id)
    if stored is None:
        return "no_rollup"
    if (stored.usd_mindshub_total, stored.mindshub_unpriced_requests, stored.mindshub_truncated,
        stored.mindshub_included_requests) == (
        total.usd_micros, total.unpriced_requests, total.truncated, total.included_requests,
    ):
        return "unchanged"
    if (short_read and stored.usd_mindshub_total is not None and total.usd_micros is not None
            and total.usd_micros < stored.usd_mindshub_total):
        return "kept"
    if not from_payer_subtotals and keep_previous_total(
        stored.usd_mindshub_total, stored.mindshub_unpriced_requests, total,
    ):
        return "kept"
    session.execute(
        sa.update(tables.runs)
        .where(tables.runs.c.session_id == session_id)
        .values(
            usd_mindshub_total=total.usd_micros,
            mindshub_unpriced_requests=total.unpriced_requests,
            mindshub_included_requests=total.included_requests,
            mindshub_truncated=total.truncated,
        )
    )
    save_cost_line(session=session, work_item_id=measurement_work_item_id(session=session, session_id=session_id))
    return "stored"


def read_mindshub_sessions(*, minds_url: str, langfuse_ids: Sequence[str], api_key: str) -> list[MindshubSessionUsage]:
    """Read each id once. A failed request prevents a partial result."""
    reads: list[MindshubSessionUsage] = []
    try:
        with _client() as client:
            for langfuse_id in langfuse_ids:
                usage = fetch_session_usage(client=client, minds_url=minds_url, langfuse_id=langfuse_id, api_key=api_key)
                if usage is not None:
                    reads.append(usage)
    except httpx.HTTPError as error:
        raise MindshubUsageUnavailable("usage read failed") from error
    return reads


def read_mindshub_total(*, minds_url: str, langfuse_ids: Sequence[str], api_key: str) -> MindshubTotal | None:
    """The sum of every id an agent used, or None when every id answered 404."""
    reads = read_mindshub_sessions(minds_url=minds_url, langfuse_ids=langfuse_ids, api_key=api_key)
    return MindshubTotal.from_reads(reads=reads) if reads else None


def anton_usage_for_dispatches(*, usage: MindshubSessionUsage, trace_ids: frozenset[str]) -> MindshubSessionUsage:
    """Keep only this record generation's positively identified paid rows; clocks cannot establish ownership."""
    rows = [row for row in usage.requests if row.id in trace_ids]
    if (not trace_ids or usage.truncated or len(rows) != len(trace_ids)
            or {row.id for row in rows} != trace_ids):
        raise MindshubUsageUnavailable("gateway did not identify every post-deletion dispatch exactly once")
    priced = [Decimal(str(row.estimated_cost_usd)) for row in rows if row.estimated_cost_usd is not None]
    return usage.model_copy(update={
        "requests": rows,
        "estimated_cost_usd": float(sum(priced)) if priced else None,
        "included_requests": sum(row.included for row in rows),
        "unpriced_requests": sum(row.estimated_cost_usd is None and not row.included for row in rows),
    })


@dataclass(frozen=True)
class InferenceCredential:
    """The host and billing credential used for a harness’s MindsHub calls."""

    minds_url: str
    api_key: str = field(repr=False)


def engine_inference_credential() -> InferenceCredential | None:
    """The read's host and key, or None while ``inference_api_key_str`` gives no MindsHub key.

    On a desktop that holds a MindsHub credential, the key is the mounted
    organization's turn key, so there is none while that key isn't minted yet
    or has expired. With no organization mounted, it is the held credential
    itself, which may be a key the user entered and the settings don't store.
    Otherwise it is the MindsHub key the settings store, so there is none when
    no key is stored.
    """
    from cowork.common.settings.user_settings import Provider, get_user_settings, inference_api_key_str

    settings = get_user_settings()
    api_key = inference_api_key_str(settings, Provider.MINDS_CLOUD)
    return InferenceCredential(minds_url=settings.minds_url, api_key=api_key) if api_key else None
