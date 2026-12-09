"""MindsHub's per-session usage: the read, its sum, the stored total, and the engine agent's read."""

import json
import logging
from datetime import UTC, datetime
from types import SimpleNamespace
from urllib.parse import unquote
from uuid import uuid4

import httpx
import pytest
from sqlmodel import select

from cowork import app_secret
from cowork import capability_tokens as caps
from cowork.common.settings import user_settings
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory import mindshub_reads, mindshub_usage, session_end
from cowork.factory.contract import SESSION_END_PATH
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.measurement_contracts import Tokens
from cowork.factory.measurement_rollups import get_run_rollup
from cowork.factory.measurement_writer import flush_due_requests
from cowork.factory.mindshub_reads import IDLE_WAIT_S, READ_DELAY, RETRY_DELAY, NextRead, mark_read_due, read_next_due
from cowork.factory.mindshub_usage import (
    EngineInferenceCredential,
    MindshubSessionUsage,
    MindshubTotal,
    MindshubUsageUnavailable,
    engine_inference_credential,
    engine_langfuse_ids,
    fetch_session_usage,
    read_mindshub_total,
    store_mindshub_total,
)
from cowork.factory.models import FactoryMindshubRead, PendingMeasurement
from cowork.factory.price_catalog import SNAPSHOT_DATE, load_snapshot
from cowork.factory.price_store import import_prices
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_items import create_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory import test_session_end as end_tests
from tests.factory.test_measurement_usage import _at, _end, _item, _launch, _submit

MINDS_URL = "https://api.usage-test.example/v1"
KEY = "mdb_usage_test_key"

# An answer to GET /v1/usage/sessions/{id}. The producer is the inference
# service's session cost schema, which this repository cannot import, so this
# literal follows that schema by hand.
SESSION_USAGE = {
    "session_id": "thread-main",
    "requests": [
        {
            "id": "req_01JD7Q2K9", "timestamp": "2026-11-22T00:00:01.250000Z", "model": "gpt-6.1-sol",
            "input_tokens": 1_200, "output_tokens": 80, "cached_input_tokens": 0, "cache_write_tokens": 0,
            "estimated_cost_usd": 0.012345,
        },
        {
            "id": "req_01JD7Q3M4", "timestamp": "2026-11-22T00:00:09.004000Z", "model": "claude-opus-5-5",
            "input_tokens": 40_000, "output_tokens": 2_000, "cached_input_tokens": 30_000,
            "cache_write_tokens": 4_000, "estimated_cost_usd": 0.5,
        },
        {
            "id": "req_01JD7Q4X1", "timestamp": "2026-11-22T00:00:15.500000Z", "model": "unlisted-model",
            "input_tokens": 300, "output_tokens": 20, "cached_input_tokens": 0, "cache_write_tokens": 0,
            "estimated_cost_usd": None,
        },
        # A plan window covered this request whole: no price, and not unpriced either.
        {
            "id": "req_01JD7Q5B8", "timestamp": None, "model": None,
            "input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0, "cache_write_tokens": 0,
            "estimated_cost_usd": None, "included": True,
        },
    ],
    "input_tokens": 41_500,
    "output_tokens": 2_100,
    "cached_input_tokens": 30_000,
    "cache_write_tokens": 4_000,
    "estimated_cost_usd": 0.512345,
    "unpriced_requests": 1,
    "truncated": False,
}


def _answer(*, session_id: str, estimated_cost_usd: float | None, unpriced_requests: int = 0,
            truncated: bool = False, requests: list[dict] | None = None) -> dict:
    """A valid usage answer for ``session_id`` with the given totals."""
    if requests is None:
        requests = [{"id": f"{session_id}-1", "model": "gpt-6.1-sol", "input_tokens": 10, "output_tokens": 1,
                     "estimated_cost_usd": estimated_cost_usd}]
    return {
        "session_id": session_id, "requests": requests,
        "input_tokens": 10, "output_tokens": 1, "cached_input_tokens": 0, "cache_write_tokens": 0,
        "estimated_cost_usd": estimated_cost_usd, "unpriced_requests": unpriced_requests, "truncated": truncated,
    }


class FakeMindshub:
    """MindsHub's usage route: one answer per Langfuse id, and every request it saw."""

    def __init__(self) -> None:
        self.answers: dict[str, tuple[int, bytes]] = {}
        self.seen: list[httpx.Request] = []

    def answer(self, langfuse_id: str, *, status: int = 200, body: dict | bytes = b"") -> None:
        self.answers[langfuse_id] = (status, body if isinstance(body, bytes) else json.dumps(body).encode())

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.seen.append(request)
        path = request.url.raw_path.decode()
        assert path.startswith("/v1/usage/sessions/")
        status, body = self.answers.get(unquote(path.removeprefix("/v1/usage/sessions/")), (404, b""))
        headers = {"location": "https://elsewhere.example/"} if 300 <= status < 400 else {}
        return httpx.Response(status, content=body, headers=headers)

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handle), timeout=5.0, follow_redirects=False)

    def paths(self) -> list[bytes]:
        """The usage path of every request seen, in order."""
        return [request.url.raw_path for request in self.seen]


@pytest.fixture
def mindshub(monkeypatch) -> FakeMindshub:
    fake = FakeMindshub()
    monkeypatch.setattr(mindshub_usage, "_client", fake.client)
    return fake


def _mindshub_columns(*, store, session_id: str = "tab") -> tuple:
    with read_transaction(db_uri=store.db_uri) as session:
        run = get_run_rollup(session=session, session_id=session_id)
    return run.usd_mindshub_total, run.mindshub_unpriced_requests, run.mindshub_truncated


def _store(*, store, total: MindshubTotal, session_id: str = "tab") -> str:
    with write_transaction(db_uri=store.db_uri) as session:
        return store_mindshub_total(session=session, session_id=session_id, total=total)


def _mark(*, store, session_id: str) -> FactoryMindshubRead | None:
    """The session's pending-read row, or None when nothing ever marked it."""
    with read_transaction(db_uri=store.db_uri) as session:
        return session.get(FactoryMindshubRead, session_id)


def _marks(*, store) -> list[FactoryMindshubRead]:
    with read_transaction(db_uri=store.db_uri) as session:
        return list(session.exec(select(FactoryMindshubRead).order_by(FactoryMindshubRead.session_id)))


def _mark_due(*, store, session_id: str, now: datetime) -> bool:
    """Mark one session due in its own write, as a trigger's write does."""
    with write_transaction(db_uri=store.db_uri) as session:
        return mark_read_due(session=session, session_id=session_id, now=now)


# Parsing and summing


def test_a_session_usage_answer_parses_and_sums_to_hand_counted_micros():
    usage = MindshubSessionUsage.model_validate(SESSION_USAGE)
    assert [request.estimated_cost_usd for request in usage.requests] == [0.012345, 0.5, None, None]
    assert (usage.unpriced_requests, usage.truncated) == (1, False)

    total = MindshubTotal.from_reads(reads=[usage])
    # 0.012345 + 0.5 = 0.512345 USD, and the unpriced request adds nothing.
    assert total == MindshubTotal(usd_micros=12_345 + 500_000, unpriced_requests=1, truncated=False)
    assert total.usd_micros == 512_345


def test_reads_sum_rounding_each_half_micro_up_and_stay_none_without_a_price():
    priced = MindshubSessionUsage.model_validate(SESSION_USAGE)
    half_micro = MindshubSessionUsage.model_validate(_answer(session_id="b", estimated_cost_usd=0.0000005))
    unpriced = MindshubSessionUsage.model_validate(
        _answer(session_id="c", estimated_cost_usd=None, unpriced_requests=2, truncated=True),
    )
    # 512_345 micros plus half a micro, rounded up to 1.
    assert MindshubTotal.from_reads(reads=[priced, half_micro, unpriced]) == MindshubTotal(
        usd_micros=512_346, unpriced_requests=3, truncated=True,
    )
    assert MindshubTotal.from_reads(reads=[unpriced]).usd_micros is None


@pytest.mark.parametrize("estimated_cost_usd", ["abc", [0.5], -0.01])
def test_a_figure_that_does_not_validate_is_rejected(estimated_cost_usd):
    with pytest.raises(ValueError):
        MindshubSessionUsage.model_validate({**SESSION_USAGE, "estimated_cost_usd": estimated_cost_usd})


# One session's read


def test_the_read_sends_the_engines_bearer_to_the_engines_host(mindshub):
    mindshub.answer("thread/main", body={**SESSION_USAGE, "session_id": "thread/main"})
    with mindshub.client() as client:
        usage = fetch_session_usage(client=client, minds_url=MINDS_URL, langfuse_id="thread/main", api_key=KEY)
    assert usage.estimated_cost_usd == 0.512345
    (request,) = mindshub.seen
    assert (request.method, request.url.scheme, request.url.host) == ("GET", "https", "api.usage-test.example")
    assert request.url.raw_path == b"/v1/usage/sessions/thread%2Fmain"
    assert request.headers["Authorization"] == f"Bearer {KEY}"


def test_the_usage_client_follows_no_redirect():
    """The bearer must never follow a redirect to a host the engine doesn't call."""
    with mindshub_usage._client() as client:
        assert client.follow_redirects is False


def test_a_404_is_no_requests_in_that_session(mindshub):
    with mindshub.client() as client:
        assert fetch_session_usage(client=client, minds_url=MINDS_URL, langfuse_id="never-used", api_key=KEY) is None


@pytest.mark.parametrize(("status", "body"), [
    (500, b'{"detail": "internal"}'),
    (401, b'{"detail": "unauthorized"}'),
    (302, b""),
    (200, b"not json"),
    (200, json.dumps({**SESSION_USAGE, "estimated_cost_usd": "abc"}).encode()),
    (200, json.dumps({**SESSION_USAGE, "estimated_cost_usd": [0.5]}).encode()),
    (200, json.dumps({**SESSION_USAGE, "estimated_cost_usd": float("nan")}).encode()),
    (200, json.dumps({**SESSION_USAGE, "requests": {"id": "req"}}).encode()),
    (200, json.dumps({**SESSION_USAGE, "session_id": "another-thread"}).encode()),
])
def test_any_other_answer_is_unavailable_not_empty(mindshub, status, body):
    mindshub.answer("thread-main", status=status, body=body)
    with mindshub.client() as client, pytest.raises(MindshubUsageUnavailable):
        fetch_session_usage(client=client, minds_url=MINDS_URL, langfuse_id="thread-main", api_key=KEY)


def test_a_network_error_is_unavailable():
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with httpx.Client(transport=httpx.MockTransport(refuse)) as client, pytest.raises(MindshubUsageUnavailable):
        fetch_session_usage(client=client, minds_url=MINDS_URL, langfuse_id="thread-main", api_key=KEY)


# The summed read and the stored total


def test_two_ids_are_summed_and_a_404_id_adds_nothing(measurement_store, mindshub):
    assert _mindshub_columns(store=measurement_store) == (None, None, False)
    mindshub.answer("thread-main", body=SESSION_USAGE)
    mindshub.answer("thread-sub", body=_answer(session_id="thread-sub", estimated_cost_usd=0.25, unpriced_requests=2))

    total = read_mindshub_total(minds_url=MINDS_URL, langfuse_ids=["thread-main", "thread-sub", "never-used"],
                                api_key=KEY)

    # 0.512345 + 0.25 = 0.762345 USD; the 404 id adds nothing.
    assert total == MindshubTotal(usd_micros=762_345, unpriced_requests=3, truncated=False)
    assert [request.headers["Authorization"] for request in mindshub.seen] == [f"Bearer {KEY}"] * 3
    assert _store(store=measurement_store, total=total) == "stored"
    assert _mindshub_columns(store=measurement_store) == (762_345, 3, False)


def test_every_id_answering_404_reads_no_total(measurement_store, mindshub):
    assert read_mindshub_total(minds_url=MINDS_URL, langfuse_ids=["never-used", "also-unused"], api_key=KEY) is None
    assert mindshub.paths() == [b"/v1/usage/sessions/never-used", b"/v1/usage/sessions/also-unused"]
    assert _mindshub_columns(store=measurement_store) == (None, None, False)


def test_a_truncated_session_marks_the_run_truncated(measurement_store, mindshub):
    requests = [
        {"id": f"req_{index:04d}", "timestamp": "2026-11-22T00:00:00Z", "model": "gpt-6.1-sol",
         "input_tokens": 10, "output_tokens": 1, "cached_input_tokens": 0, "cache_write_tokens": 0,
         "estimated_cost_usd": 0.001}
        for index in range(2_000)
    ]
    mindshub.answer("thread-main", body=_answer(
        session_id="thread-main", estimated_cost_usd=2.0, truncated=True, requests=requests,
    ))

    total = read_mindshub_total(minds_url=MINDS_URL, langfuse_ids=["thread-main"], api_key=KEY)
    assert _store(store=measurement_store, total=total) == "stored"

    # 2,000 requests at 0.001 USD each: 2.0 USD.
    assert _mindshub_columns(store=measurement_store) == (2_000_000, 0, True)


def test_a_failed_read_raises_and_keeps_the_earlier_total(measurement_store, mindshub):
    mindshub.answer("thread-main", body=SESSION_USAGE)
    total = read_mindshub_total(minds_url=MINDS_URL, langfuse_ids=["thread-main"], api_key=KEY)
    _store(store=measurement_store, total=total)
    assert _mindshub_columns(store=measurement_store) == (512_345, 1, False)

    # The first id reads 9 USD, but the second fails, so no partial sum comes back.
    mindshub.answer("thread-main", body=_answer(session_id="thread-main", estimated_cost_usd=9.0))
    mindshub.answer("thread-sub", status=500, body=b'{"detail": "internal"}')
    with pytest.raises(MindshubUsageUnavailable):
        read_mindshub_total(minds_url=MINDS_URL, langfuse_ids=["thread-main", "thread-sub"], api_key=KEY)

    assert _mindshub_columns(store=measurement_store) == (512_345, 1, False)


@pytest.mark.parametrize("estimated_cost_usd", ["abc", [0.5]])
def test_a_body_that_does_not_validate_is_unavailable_not_zero(measurement_store, mindshub, estimated_cost_usd):
    mindshub.answer("thread-main", body={**SESSION_USAGE, "estimated_cost_usd": estimated_cost_usd})
    with pytest.raises(MindshubUsageUnavailable):
        read_mindshub_total(minds_url=MINDS_URL, langfuse_ids=["thread-main"], api_key=KEY)
    assert _mindshub_columns(store=measurement_store) == (None, None, False)


def test_a_session_without_a_run_rollup_stores_nothing(measurement_store):
    total = MindshubTotal.from_reads(reads=[MindshubSessionUsage.model_validate(SESSION_USAGE)])
    assert _store(store=measurement_store, total=total, session_id="no-such-session") == "no_rollup"
    assert _mindshub_columns(store=measurement_store) == (None, None, False)


def test_storing_the_same_figures_again_writes_no_row(measurement_store):
    """``store_mindshub_total`` answers "unchanged" for figures equal to the stored ones and
    changes no row, which the SQLite connection's change count shows."""
    total = MindshubTotal(usd_micros=512_345, unpriced_requests=1, truncated=False)
    assert _store(store=measurement_store, total=total) == "stored"

    with write_transaction(db_uri=measurement_store.db_uri) as session:
        connection = session.connection().connection.driver_connection
        before = connection.total_changes
        assert store_mindshub_total(session=session, session_id="tab", total=total) == "unchanged"
        assert connection.total_changes == before

    assert _mindshub_columns(store=measurement_store) == (512_345, 1, False)


#: A stored total of 0.5 USD with no unpriced request.
PRICED = (500_000, 0, False)
#: A stored read that MindsHub couldn't price at all.
UNPRICED = (None, 3, False)

#: The stored figures, a later read, and what that read does to them.
KEPT_RULE = [
    # A lower priced sum that counts more unpriced requests: MindsHub can't price yet.
    (PRICED, (300_000, 2, False), "kept", PRICED),
    # No priced request at all: MindsHub's price lookup failed.
    (PRICED, (None, 3, False), "kept", PRICED),
    # A lower truncated sum covers only part of the session.
    (PRICED, (300_000, 0, True), "kept", PRICED),
    # A lower priced sum with no more unpriced requests is a correction.
    (PRICED, (300_000, 0, False), "stored", (300_000, 0, False)),
    # A higher priced sum is stored even while it counts more unpriced requests.
    (PRICED, (700_000, 2, False), "stored", (700_000, 2, False)),
    # A higher truncated sum is stored.
    (PRICED, (700_000, 0, True), "stored", (700_000, 0, True)),
    (PRICED, (500_000, 0, True), "stored", (500_000, 0, True)),
    (PRICED, (500_000, 0, False), "unchanged", PRICED),
    # With no priced total stored there is nothing to keep: a priced read is stored,
    # and so is one that counts more unpriced requests.
    (UNPRICED, (250_000, 1, False), "stored", (250_000, 1, False)),
    (UNPRICED, (None, 4, False), "stored", (None, 4, False)),
]


@pytest.mark.parametrize(("stored", "read", "outcome", "columns"), KEPT_RULE)
def test_a_read_never_lowers_or_empties_a_priced_total_it_cannot_replace(measurement_store, stored, read, outcome,
                                                                          columns):
    usd_micros, unpriced_requests, truncated = stored
    assert _store(store=measurement_store, total=MindshubTotal(
        usd_micros=usd_micros, unpriced_requests=unpriced_requests, truncated=truncated,
    )) == "stored"
    usd_micros, unpriced_requests, truncated = read

    assert _store(store=measurement_store, total=MindshubTotal(
        usd_micros=usd_micros, unpriced_requests=unpriced_requests, truncated=truncated,
    )) == outcome

    assert _mindshub_columns(store=measurement_store) == columns


# The host and key


@pytest.fixture
def minds_key(monkeypatch):
    """The MindsHub key the engine's proxy bills with, as the settings answer it."""
    settings = SimpleNamespace(minds_url=MINDS_URL)
    key = {"value": KEY}

    def inference_key(given, provider):
        assert given is settings and provider == user_settings.Provider.MINDS_CLOUD
        return key["value"]

    monkeypatch.setattr(user_settings, "get_user_settings", lambda *args, **kwargs: settings)
    monkeypatch.setattr(user_settings, "inference_api_key_str", inference_key)
    return key


def test_the_credential_is_the_engines_host_and_key_or_none_without_a_key(minds_key):
    assert engine_inference_credential() == EngineInferenceCredential(minds_url=MINDS_URL, api_key=KEY)
    minds_key["value"] = ""
    assert engine_inference_credential() is None


def test_the_credentials_repr_leaves_out_the_key(minds_key):
    """A log line or traceback that prints the credential shows the host, never the key."""
    credential = engine_inference_credential()
    assert KEY not in repr(credential) and KEY not in str(credential)
    assert MINDS_URL in repr(credential)


# An engine agent's read


@pytest.fixture
def priced_store(factory_home, factory_work_item_project):
    run_factory_migrations(db_uri=factory_home.db_uri)
    with write_transaction(db_uri=factory_home.db_uri) as session:
        import_prices(session=session, entries=load_snapshot(), effective_from=SNAPSHOT_DATE)
    return factory_home


def _engine_session(*, store, project: str, session_id: str = "engine", settle: bool = True):
    """A Codex engine agent, idle after one turn of two main-thread requests and one subagent request.

    Answers the turn's envelope, which later events of this agent carry."""
    item = _item(store=store, project=project)
    turn = _launch(store=store, item=item, session_id=session_id, agent="start_work", harness="codex_engine", first=True)
    for request_id, seconds, fields in (
        ("main-1", 0, {}),
        ("main-2", 2, {}),
        ("child-1", 4, {"maker": "subagent", "agent_id": "thread-sub", "agent_type": "worker"}),
    ):
        _submit(store=store, turn=turn, request_id=request_id, seconds=seconds, model="gpt-6.1-sol",
                tokens=Tokens(input_uncached=10, output=1), route="mindshub", **fields)
    _end(store=store, turn=turn)
    if settle:
        flush_due_requests(db_uri=store.db_uri, now=_at(50))
    return turn


@pytest.mark.parametrize("settle", [True, False], ids=["settled", "still-pending"])
def test_an_engine_agents_read_stores_its_mindshub_total(priced_store, factory_work_item_project, mindshub, minds_key,
                                                         settle):
    _engine_session(store=priced_store, project=factory_work_item_project, settle=settle)
    with read_transaction(db_uri=priced_store.db_uri) as session:
        pending = session.exec(select(PendingMeasurement).where(PendingMeasurement.session_id == "engine")).all()
        # The first request settles when the next one starts; the subagent's still waits when unsettled.
        assert sorted(row.request_id for row in pending) == ([] if settle else ["child-1", "main-2"])
        assert engine_langfuse_ids(session=session, session_id="engine") == ["h-engine", "thread-sub"]
    mindshub.answer("h-engine", body=_answer(session_id="h-engine", estimated_cost_usd=0.25))
    mindshub.answer("thread-sub", body=_answer(session_id="thread-sub", estimated_cost_usd=0.000125,
                                               unpriced_requests=1))
    at = datetime.now(UTC)
    assert _mark_due(store=priced_store, session_id="engine", now=at)

    assert read_next_due(db_uri=priced_store.db_uri, now=at + READ_DELAY) == NextRead(0.0)

    # 0.25 + 0.000125 = 0.250125 USD.
    assert _mindshub_columns(store=priced_store, session_id="engine") == (250_125, 1, False)
    assert [(request.url.host, request.url.raw_path, request.headers["Authorization"]) for request in mindshub.seen] == [
        ("api.usage-test.example", b"/v1/usage/sessions/h-engine", f"Bearer {KEY}"),
        ("api.usage-test.example", b"/v1/usage/sessions/thread-sub", f"Bearer {KEY}"),
    ]
    # The turn end marked it, then the test's mark. The subagent's unpriced
    # request makes the stored read try again after RETRY_DELAY.
    retry = _mark(store=priced_store, session_id="engine")
    assert (retry.mark_seq, retry.attempts, retry.due_at) == (2, 1, at + READ_DELAY + RETRY_DELAY)


def test_another_sources_pending_request_is_never_parsed(priced_store, factory_work_item_project):
    """Only the engine's pending requests are read, so another source's payload can't fail the read."""
    _engine_session(store=priced_store, project=factory_work_item_project, settle=False)
    with write_transaction(db_uri=priced_store.db_uri) as session:
        session.add(PendingMeasurement(
            session_id="engine", request_id="hook-1", attempt_key=0, turn_index=0, agent_key="session",
            source="hook", began_at=_at(6), payload={"source": "hook"},
        ))
    with read_transaction(db_uri=priced_store.db_uri) as session:
        assert engine_langfuse_ids(session=session, session_id="engine") == ["h-engine", "thread-sub"]


def test_an_engine_agents_read_waits_for_a_minds_key(priced_store, factory_work_item_project, mindshub, minds_key):
    minds_key["value"] = ""
    _engine_session(store=priced_store, project=factory_work_item_project)
    mindshub.answer("h-engine", body=_answer(session_id="h-engine", estimated_cost_usd=0.25))
    at = datetime.now(UTC)
    _mark_due(store=priced_store, session_id="engine", now=at)

    # No Factory commit brings the key, so the worker sleeps the whole wait.
    assert read_next_due(db_uri=priced_store.db_uri, now=at + READ_DELAY) == NextRead(IDLE_WAIT_S, wake_on_commit=False)

    assert mindshub.seen == []
    assert _mindshub_columns(store=priced_store, session_id="engine") == (None, None, False)
    waiting = _mark(store=priced_store, session_id="engine")
    assert (waiting.due_at, waiting.attempts) == (at + READ_DELAY, 0)

    minds_key["value"] = KEY
    assert read_next_due(db_uri=priced_store.db_uri, now=at + READ_DELAY) == NextRead(0.0)
    assert _mindshub_columns(store=priced_store, session_id="engine") == (250_000, 0, False)


@pytest.mark.parametrize(("launch_mode", "marked"), [("mindshub", True), ("own_login", False)])
def test_a_claude_code_agents_read_sends_nothing(priced_store, factory_work_item_project, mindshub, minds_key,
                                                 launch_mode, marked):
    """A Claude · MindsHub tab is marked, but its read finds no recorded id, so
    it sends nothing and clears its mark. A Claude own-login tab is never marked."""
    item = _item(store=priced_store, project=factory_work_item_project)
    turn = _launch(store=priced_store, item=item, session_id="build", agent="start_work", harness="claude_code",
                   launch_mode=launch_mode, first=True)
    _submit(store=priced_store, turn=turn, request_id="first", seconds=0, model="claude-opus-5-5",
            tokens=Tokens(input_uncached=10, output=1), route="mindshub")
    _end(store=priced_store, turn=turn)
    flush_due_requests(db_uri=priced_store.db_uri, now=_at(50))
    mindshub.answer("h-build", body=_answer(session_id="h-build", estimated_cost_usd=1.0))
    at = datetime.now(UTC)

    assert _mark_due(store=priced_store, session_id="build", now=at) is marked
    assert read_next_due(db_uri=priced_store.db_uri, now=at + READ_DELAY) == NextRead(0.0 if marked else IDLE_WAIT_S)

    assert mindshub.seen == []
    assert _mindshub_columns(store=priced_store, session_id="build") == (None, None, False)
    mark = _mark(store=priced_store, session_id="build")
    if marked:
        # The turn end marked it, then the test's mark.
        assert (mark.due_at, mark.attempts, mark.mark_seq) == (None, 0, 2)
    else:
        assert mark is None


def test_a_failure_inside_the_engine_read_is_logged_and_retried(priced_store, factory_work_item_project, mindshub,
                                                                minds_key, monkeypatch, caplog):
    _engine_session(store=priced_store, project=factory_work_item_project)

    def broken(**kwargs):
        raise RuntimeError("store unreadable")

    monkeypatch.setattr(mindshub_reads, "engine_langfuse_ids", broken)
    at = datetime.now(UTC)
    _mark_due(store=priced_store, session_id="engine", now=at)
    with caplog.at_level(logging.WARNING, logger=mindshub_reads.__name__):
        assert read_next_due(db_uri=priced_store.db_uri, now=at + READ_DELAY) == NextRead(0.0)

    logged = [(record.levelno, record.message) for record in caplog.records if record.name == mindshub_reads.__name__]
    assert logged == [(logging.ERROR, "factory_mindshub_ids_failed")]
    assert mindshub.seen == []
    assert _mindshub_columns(store=priced_store, session_id="engine") == (None, None, False)
    retry = _mark(store=priced_store, session_id="engine")
    assert (retry.attempts, retry.due_at) == (1, at + READ_DELAY + RETRY_DELAY)


# End agent through the route


@pytest.fixture
def desktop_store(factory_home, factory_work_item_project, monkeypatch) -> end_tests.Store:
    """The store and desktop hand-off that ``tests.factory.test_session_end`` ends agents through."""
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setattr(app_secret, "_handoff", end_tests.HANDOFF)
    monkeypatch.setattr(caps, "_records", {})
    get_app_settings.cache_clear()
    run_factory_migrations(db_uri=factory_home.db_uri)
    item = create_work_item(
        db_uri=factory_home.db_uri, owner_user_id=end_tests.OWNER, project_id=factory_work_item_project,
        item=WorkItemCreate(title="Add retry to the sync job"),
    )
    return end_tests.Store(db_uri=factory_home.db_uri, project_id=factory_work_item_project, work_item_id=item.id)


async def test_end_agent_leaves_the_agents_mindshub_read_due_after_its_204(desktop_store, mindshub, monkeypatch):
    """The end's own write marks the read, and a 404 end marks nothing."""
    monkeypatch.setattr(session_end, "get_coding_service", lambda: end_tests.FakeCoding())
    session_id, _ = end_tests.launch(desktop_store, harness="codex_engine")

    async with end_tests._client() as client:
        missing = await client.post(SESSION_END_PATH.format(session_id=str(uuid4())), headers=end_tests.DESKTOP)
        assert missing.status_code == 404
        assert _marks(store=desktop_store) == []
        before = datetime.now(UTC)
        end = await client.post(SESSION_END_PATH.format(session_id=session_id), headers=end_tests.DESKTOP)
        after = datetime.now(UTC)
        assert end.status_code == 204
        # An agent already ended answers 204 and writes nothing, so its mark stays as the first end left it.
        again = await client.post(SESSION_END_PATH.format(session_id=session_id), headers=end_tests.DESKTOP)
        assert again.status_code == 204

    (mark,) = _marks(store=desktop_store)
    assert (mark.session_id, mark.mark_seq, mark.attempts, mark.read_activity_at) == (session_id, 1, 0, None)
    assert before + READ_DELAY <= mark.due_at <= after + READ_DELAY
