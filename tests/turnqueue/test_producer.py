import asyncio
import json
import logging
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from cowork.turnqueue.redis_client import cancel_flag_key

from cowork.handlers import turn_errors as te
from cowork.services import providers as pv
from cowork.common.settings.user_settings import Provider
from cowork.services.mindshub_teams import ZdrState
from cowork.turnqueue import producer as prod
from cowork.turnqueue.auth_keys import DATASOURCE_CONNECTIONS_ROUTE, DATASOURCE_GRANTS_ROUTE, MintedTurnKey

from _fakes import QueuedPipeline


@pytest.fixture(autouse=True)
def _stub_llm_mint(monkeypatch):
    """Every stream_remote_replies call now mints a turn key before enqueuing.
    Stub it by default so the pre-existing tests (which only exercise the
    reply-loop behavior) don't need to know about the llm block; tests
    that care override this explicitly."""

    async def _fake_mint(**kw):
        return "mdb_turnkey"

    async def _fake_mint_details(**kw):
        return MintedTurnKey(key="mdb_turnkey", prefix="turnkey", ttl_seconds=kw["ttl_seconds"])

    monkeypatch.setattr(prod, "mint_turn_key", _fake_mint)
    # Every turn key mints here (mint_turn_llm); the connector key through mint_turn_key.
    monkeypatch.setattr(prod, "mint_turn_key_details", _fake_mint_details)


def turn_key_details_from(mint):
    """The turn-key mint as mint_turn_llm calls it, answered by a fake of
    mint_turn_key: the turn key now comes from mint_turn_key_details, the
    connector key still from mint_turn_key."""

    async def details(**kw):
        return MintedTurnKey(key=await mint(**kw), prefix="turnkey", ttl_seconds=kw["ttl_seconds"])

    return details


class FakeRedis:
    def __init__(self, replies, *, workspace_mode="persistent"):
        self.added = []
        self.registered = []
        self._replies = list(replies)
        if workspace_mode is not None:
            self._replies.insert(0, ("scratchpad:reply:conv-1", _reply(
                "progress", {"phase": "workspace_authorized", "workspace_mode": workspace_mode}
            )))

    async def sadd(self, key, member):
        self.registered.append((key, member))
        return 1

    async def hset(self, key, mapping=None): return 1
    async def expire(self, key, seconds): return 1
    async def delete(self, *keys): return len(keys)
    async def exists(self, *keys): return 0
    async def xrevrange(self, key, count=None): return []
    def pipeline(self, transaction=True): return QueuedPipeline(self)

    async def xadd(self, stream, fields):
        self.added.append((stream, fields))
        return "1-0"

    async def xread(self, streams, count=None, block=None):
        if self._replies:
            stream, fields = self._replies.pop(0)
            return [[stream, [["9-0", fields]]]]
        return None


def _reply(kind, data):
    return {"payload": json.dumps({"correlation_id": "r", "kind": kind, "data": data})}


async def test_default_model_uses_the_verified_hosted_scope(monkeypatch, org_deployment):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from cowork.common.settings import user_settings

    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    monkeypatch.setattr(prod, "_mint_oauth_block", AsyncMock(return_value=None))

    def current_settings(scope):
        assert scope.org_mode is True
        assert scope.org_id == "org-verified"
        assert scope.user_id == "user-verified"
        return SimpleNamespace(limits_enabled=False, resolved_planning_model="minds-default")

    monkeypatch.setattr(user_settings, "get_user_settings", current_settings)
    await _drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id="org-verified", user_id="user-verified",
        input_text="hi", model=None, memory_writable=True,
    ))
    job = json.loads(fake.added[0][1]["payload"])
    assert job["params"]["model"] == "minds-default"


async def _scope_reaching_settings(monkeypatch, *, org_id, user_id):
    """The scope stream_remote_replies resolves the default model under."""
    from cowork.common.settings import user_settings

    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    monkeypatch.setattr(prod, "_mint_oauth_block", AsyncMock(return_value=None))
    seen = []

    def current_settings(scope):
        seen.append(scope)
        return SimpleNamespace(limits_enabled=False, resolved_planning_model="m-default", hub_workspace_id="")

    monkeypatch.setattr(user_settings, "get_user_settings", current_settings)
    await _drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id=org_id, user_id=user_id, input_text="hi", model=None, memory_writable=True,
    ))
    return seen[0]


PARTITION = "44e92829-e701-599b-88f9-69f5bf1165eb"
SUB = "9a8b7c6d-5e4f-4a3b-8c2d-1e0f9a8b7c6d"


async def test_an_org_id_alone_is_not_org_mode_on_a_desktop(monkeypatch):
    from cowork.common.settings.app_settings import get_app_settings
    from cowork.db.scoped import LOCAL_SCOPE

    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.delenv("COWORK_TRUST_IDENTITY_HEADERS", raising=False)
    get_app_settings.cache_clear()
    try:
        scope = await _scope_reaching_settings(monkeypatch, org_id=PARTITION, user_id=SUB)
    finally:
        get_app_settings.cache_clear()
    assert scope == LOCAL_SCOPE


async def test_an_org_id_is_a_partition_with_trusted_identity(monkeypatch, personal_deployment):
    scope = await _scope_reaching_settings(monkeypatch, org_id=PARTITION, user_id=SUB)
    assert scope.org_mode is False
    assert scope.partitioned is True
    assert (scope.org_id, scope.user_id) == (PARTITION, SUB)


async def _drain(gen, *, include_policy=False):
    """Exhaust the reply generator, returning its (kind, data) yields.
    Nothing happens (no mint, no XADD) before the first __anext__."""
    return [item async for item in gen if include_policy or item[0] != "progress"]


@pytest.mark.asyncio
async def test_job_goes_to_the_conversations_own_stream(monkeypatch):
    """One stream per conversation, listed in the registry set. The controller locks a
    conversation before reading its stream, so a busy pod's next job stays undelivered
    instead of blocking every other conversation on one shared stream."""
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    await _drain(prod.stream_remote_replies(conversation_id="conv-1", org_id=None,
                                            user_id=None, input_text="hi", model="m", memory_writable=True))
    assert fake.added[0][0] == "scratchpad:requests:conv-1"
    # Registered in the controller's queue registry, and in cowork's own turn
    # index so another replica can find this turn.
    assert ("scratchpad:requests:queues", "conv-1") in fake.registered
    assert ("cowork:turns", "conv-1") in fake.registered


@pytest.mark.asyncio
async def test_stream_remote_replies_yields_deltas_in_order(monkeypatch):
    replies = [("scratchpad:reply:conv-1", _reply("turn_delta", {"text": "he"})),
               ("scratchpad:reply:conv-1", _reply("turn_delta", {"text": "llo"})),
               ("scratchpad:reply:conv-1", _reply("turn_completed", {}))]
    fake = FakeRedis(replies=replies)
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    items = await _drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id=None, user_id=None, input_text="hi",
        model="m", memory_writable=True, history=[{"role": "user", "content": "prev"}]))
    job = json.loads(fake.added[0][1]["payload"])
    assert job["op"] == "anton_turn_v2"
    assert job["params"]["workspace_mode"] == "persistent"
    assert job["params"]["history"] == [{"role": "user", "content": "prev"}]
    assert items == [("turn_delta", {"text": "he"}),
                     ("turn_delta", {"text": "llo"}),
                     ("turn_completed", {})]


@pytest.mark.asyncio
async def test_turn_failed_yields_classified_code_and_message(monkeypatch):
    # A failed turn must end with a turn_failed carrying the same friendly
    # (code, message) the caller streams as response.failed and persists,
    # with the pod's typed error string mapped to it.
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply(
        "turn_failed", {"error": "ProviderOverloadedError: Anthropic is momentarily overloaded."}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    items = await _drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id=None, user_id=None, input_text="hi", model="m", memory_writable=True))
    kind, data = items[-1]
    assert kind == "turn_failed"
    assert data["code"] == "provider_overloaded"
    assert "momentarily overloaded" in data["message"]
    assert items == [items[-1]]  # terminal is the only yield, then the generator ends


@pytest.mark.asyncio
async def test_a_pod_model_call_timeout_keeps_its_own_code(monkeypatch):
    # The pod's _scrub keeps only "TypeName: message", so the name is what
    # carries anton's model-call deadline across the hop.
    failed = await _failed_turn(monkeypatch, {
        "error": "ModelCallTimeoutError: The model sent no output for 10 minutes, so the call was stopped.",
    })
    assert failed["code"] == "model_timeout"
    assert failed["message"] == "The model sent no output for 10 minutes, so the call was stopped."


@pytest.mark.asyncio
async def test_a_stale_cancel_cause_is_cleared_with_the_stale_flag(monkeypatch):
    # A cause left by an earlier turn that reused the id would turn this
    # turn's own Stop into a stall.
    class RecordingRedis(FakeRedis):
        def __init__(self, replies):
            super().__init__(replies)
            self.deleted: list[str] = []

        async def delete(self, *keys):
            self.deleted.extend(keys)
            return len(keys)

    fake = RecordingRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    await _drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id=None, user_id=None, input_text="hi", model="m", memory_writable=True))
    assert "cowork:cancel:r" in fake.deleted
    assert "cowork:cancel_cause:r" in fake.deleted


async def test_an_admitted_runs_early_cancel_survives_dispatch(monkeypatch):
    """An early created frame makes this run cancellable before job setup starts."""
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    deleted = []

    async def delete(*keys):
        deleted.extend(keys)
        return len(keys)

    monkeypatch.setattr(fake, "delete", delete)
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    await _drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id=None, user_id=None, input_text="hi", model="m", memory_writable=True,
        correlation_id="r", run_id="b4bef70a-5ea4-47ae-be86-5d49ca45e154",
    ))
    assert "cowork:cancel:r" not in deleted
    assert "cowork:cancel_cause:r" not in deleted
    assert ("cowork:turns", "conv-1") not in fake.registered
    assert json.loads(fake.added[0][1]["payload"])["correlation_id"] == "r"


# What anton's worker sends, via scratchpad-controller, for a billing stop the
# gate timed: `reset_at` beside `error` on the turn_failed reply.
_FUSE_STOP = "FreeServingPausedError: Free serving for 'x' is paused until the daily budget resets."
_ALLOWANCE_STOP = "AllowanceExhaustedError: Your included allowance for 'x' is exhausted."
_WALLET_STOP = "WalletEmptyError: Your wallet has no balance to cover the model 'x'."
_RESET_AT = "2026-09-26T00:00:00+00:00"


async def _failed_turn(monkeypatch, data):
    """The turn_failed data the producer yields for one worker reply."""
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_failed", data))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    items = await _drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id=None, user_id=None, input_text="hi", model="m", memory_writable=True))
    kind, failed = items[-1]
    assert kind == "turn_failed"
    return failed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "expected_code"),
    [(_FUSE_STOP, te.FREE_SERVING_PAUSED_CODE), (_ALLOWANCE_STOP, te.ALLOWANCE_EXHAUSTED_CODE)],
)
async def test_turn_failed_keeps_the_workers_reset_at_for_a_timed_stop(
    monkeypatch, error, expected_code
):
    # The hosted card needs the instant to say when the free way forward comes
    # back, as the desktop card does from the gate's header.
    data = await _failed_turn(monkeypatch, {"error": error, "reset_at": _RESET_AT})
    assert data["code"] == expected_code
    assert data["reset_at"] == _RESET_AT


_BUDGET_STOP = "BudgetExceededError: Server returned 402: budget used up."


@pytest.mark.asyncio
async def test_turn_failed_keeps_the_workers_budget_scope_and_names_it(monkeypatch):
    data = await _failed_turn(monkeypatch, {"error": _BUDGET_STOP, "budget_scope": "workspace"})
    assert data["code"] == te.BUDGET_EXCEEDED_CODE
    assert data["budget_scope"] == "workspace"
    assert data["message"].startswith("This workspace's spending budget is used up.")


@pytest.mark.asyncio
async def test_turn_failed_keeps_the_workers_budget_period_and_names_it(monkeypatch):
    data = await _failed_turn(monkeypatch, {"error": _BUDGET_STOP, "budget_scope": "team", "budget_period": "month"})
    assert data["budget_period"] == "month"
    assert data["message"].startswith("Your team's monthly spending budget is used up.")


@pytest.mark.asyncio
async def test_turn_failed_keeps_the_workers_budget_model_and_names_it(monkeypatch):
    import cowork.services.providers as providers

    monkeypatch.setattr(providers, "cached_minds_model_label", lambda m: "Claude Haiku")
    data = await _failed_turn(
        monkeypatch,
        {"error": _BUDGET_STOP, "budget_scope": "team", "budget_period": "day", "budget_model": "haiku-4-5"},
    )
    assert data["budget_model"] == "haiku-4-5"
    assert data["message"].startswith("Your team's daily spending budget for Claude Haiku is used up.")


@pytest.mark.asyncio
@pytest.mark.parametrize(("error", "model"), [(_BUDGET_STOP, "bad model"), (_WALLET_STOP, "haiku-4-5")])
async def test_turn_failed_drops_a_budget_model_it_cannot_use(monkeypatch, error, model):
    data = await _failed_turn(monkeypatch, {"error": error, "budget_model": model})
    assert "budget_model" not in data


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "period"),
    [(_BUDGET_STOP, "week"), (_WALLET_STOP, "day"), (_BUDGET_STOP, None)],
)
async def test_turn_failed_drops_a_budget_period_it_cannot_use(monkeypatch, error, period):
    reply = {"error": error} if period is None else {"error": error, "budget_period": period}
    data = await _failed_turn(monkeypatch, reply)
    assert "budget_period" not in data


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "scope"),
    [(_BUDGET_STOP, "Not A Scope!"), (_WALLET_STOP, "workspace"), (_BUDGET_STOP, None)],
)
async def test_turn_failed_drops_a_budget_scope_it_cannot_use(monkeypatch, error, scope):
    # A malformed scope, a scope on another code, and an older worker that sends none.
    reply = {"error": error} if scope is None else {"error": error, "budget_scope": scope}
    data = await _failed_turn(monkeypatch, reply)
    assert "budget_scope" not in data


@pytest.mark.asyncio
async def test_turn_failed_sends_reset_at_in_the_extended_iso_form(monkeypatch):
    # Python parses compact and `Z` forms that a browser's Date may not, so the
    # instant leaves in isoformat()'s extended form, offset unchanged.
    data = await _failed_turn(
        monkeypatch, {"error": _FUSE_STOP, "reset_at": "20260926T020000+0200"}
    )
    assert data["reset_at"] == "2026-09-26T02:00:00+02:00"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reset_at",
    [
        pytest.param("2026-09-26T00:00:00", id="naive"),
        pytest.param("tomorrow", id="junk"),
        pytest.param("", id="empty"),
        pytest.param(1790380800, id="epoch-number"),
        pytest.param({"at": _RESET_AT}, id="object"),
        pytest.param(None, id="null"),
    ],
)
async def test_turn_failed_drops_a_reset_at_that_is_not_an_offset_aware_instant(
    monkeypatch, reset_at
):
    # A naive time names a different moment in every timezone, and anything
    # that is not an ISO instant would make every consumer re-validate it.
    data = await _failed_turn(monkeypatch, {"error": _FUSE_STOP, "reset_at": reset_at})
    assert data["code"] == te.FREE_SERVING_PAUSED_CODE
    assert "reset_at" not in data


@pytest.mark.asyncio
async def test_turn_failed_never_carries_reset_at_outside_the_reset_codes(monkeypatch):
    # The out-of-credits card offers no wait, so a reset instant on an empty
    # wallet stop must not reach it.
    assert te.TOKEN_LIMIT_CODE not in te.RESET_AT_CODES
    data = await _failed_turn(monkeypatch, {"error": _WALLET_STOP, "reset_at": _RESET_AT})
    assert data["code"] == te.TOKEN_LIMIT_CODE
    assert "reset_at" not in data


# ENG-4186's plan stops, under the type names the worker will send them as.
_WINDOW_STOP = "WindowAllowanceExhaustedError: You have used your plan's 5-hour allowance for 'x'."
_TIER_STOP = "ModelNotInTierError: Your plan's included allowance does not cover the model 'x'."


@pytest.mark.asyncio
async def test_turn_failed_keeps_a_spent_windows_reset_at_and_window(monkeypatch):
    data = await _failed_turn(monkeypatch, {"error": _WINDOW_STOP, "reset_at": _RESET_AT, "window": "5h"})
    assert data["code"] == te.WINDOW_ALLOWANCE_EXHAUSTED_CODE
    assert data["message"] == te.WINDOW_ALLOWANCE_EXHAUSTED_USER_MESSAGE
    assert data["reset_at"] == _RESET_AT
    assert data["window"] == "5h"


@pytest.mark.asyncio
async def test_turn_failed_keeps_a_model_outside_the_tiers_required_tier(monkeypatch):
    data = await _failed_turn(monkeypatch, {"error": _TIER_STOP, "required_tier": "pro", "reset_at": _RESET_AT})
    assert data["code"] == te.MODEL_NOT_IN_TIER_CODE
    assert data["required_tier"] == "pro"
    # No wait lifts it, so no reset instant rides it.
    assert "reset_at" not in data


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "field", "value"),
    [
        (_WINDOW_STOP, "window", "1d"),
        (_WINDOW_STOP, "window", 5),
        (_ALLOWANCE_STOP, "window", "5h"),
        (_TIER_STOP, "required_tier", "enterprise"),
        (_TIER_STOP, "required_tier", "free"),
        (_WALLET_STOP, "required_tier", "pro"),
    ],
)
async def test_turn_failed_drops_a_plan_field_it_cannot_use(monkeypatch, error, field, value):
    # A malformed value, and a value on another code.
    data = await _failed_turn(monkeypatch, {"error": error, field: value})
    assert field not in data


@pytest.mark.asyncio
async def test_turn_failed_with_balance_use_off_points_at_the_setting(monkeypatch):
    # ENG-4707: a worker that names balance use as off gets the Billing-setting copy and the flag.
    data = await _failed_turn(
        monkeypatch, {"error": _WINDOW_STOP, "reset_at": _RESET_AT, "window": "7d", "balance_use": "off"},
    )
    assert data["code"] == te.WINDOW_ALLOWANCE_EXHAUSTED_CODE
    assert data["balance_use"] == "off"
    assert data["message"].startswith("You've used your weekly allowance. Paused until ")
    assert data["message"].endswith("Turn on balance use in Billing, and add funds if your balance is empty, to keep going at API rates.")

    data = await _failed_turn(monkeypatch, {"error": _TIER_STOP, "balance_use": "off"})
    assert data["balance_use"] == "off"
    assert data["message"].startswith("Your plan doesn't include this model. Upgrade, or turn on balance use")


@pytest.mark.asyncio
@pytest.mark.parametrize(("error", "value"), [(_WINDOW_STOP, "on"), (_WINDOW_STOP, None), (_WALLET_STOP, "off")])
async def test_turn_failed_drops_a_balance_use_it_cannot_use(monkeypatch, error, value):
    reply = {"error": error} if value is None else {"error": error, "balance_use": value}
    data = await _failed_turn(monkeypatch, reply)
    assert "balance_use" not in data
    assert "balance use" not in data["message"]


@pytest.mark.asyncio
async def test_turn_failed_from_an_older_worker_is_unchanged(monkeypatch):
    # An older worker sends no reset_at, and the reply keeps exactly the shape
    # it had before the worker could send one.
    data = await _failed_turn(monkeypatch, {"error": _FUSE_STOP})
    assert data == {
        "error": _FUSE_STOP,
        "code": te.FREE_SERVING_PAUSED_CODE,
        "message": te.FREE_SERVING_PAUSED_USER_MESSAGE,
    }


@pytest.mark.asyncio
async def test_unmapped_turn_failure_is_redacted(monkeypatch):
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply(
        "turn_failed", {"error": "RuntimeError: secret-internal-detail"}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    items = await _drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id=None, user_id=None, input_text="hi", model="m", memory_writable=True))
    kind, data = items[-1]
    assert kind == "turn_failed"
    assert data["code"] == "anton_error"
    # The client-facing message never carries the raw text.
    assert "secret-internal-detail" not in data["message"]


@pytest.mark.asyncio
async def test_stream_remote_replies_history_defaults_empty(monkeypatch):
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    await _drain(prod.stream_remote_replies(conversation_id="conv-1", org_id=None,
                                            user_id=None, input_text="hi", model="m", memory_writable=True))
    assert json.loads(fake.added[0][1]["payload"])["params"]["history"] == []


@pytest.mark.asyncio
async def test_oversized_required_request_warns_without_shedding_history(monkeypatch):
    # Once optional project memory is absent, input/model/llm/history cannot be
    # silently dropped without changing the turn's meaning.
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    monkeypatch.setattr(prod, "_MAX_REQUEST_BYTES", 4096)
    monkeypatch.setattr(prod, "_REQUEST_BYTES_MARGIN", 0)

    # The logger is captured directly rather than via caplog: another test in
    # the suite reconfigures logging, and caplog then silently records nothing,
    # which would make this pass for the wrong reason.
    warnings: list[str] = []
    monkeypatch.setattr(prod.logger, "warning",
                        lambda msg, *args, **kw: warnings.append(msg % args if args else msg))

    huge_history = [{"role": "user", "content": "x" * 5000}]
    await _drain(prod.stream_remote_replies(conversation_id="conv-1", org_id=None,
                                            user_id=None, input_text="hi", model="m", memory_writable=True,
                                            history=huge_history))

    assert any("over the 4096-byte cap" in w for w in warnings), warnings
    params = json.loads(fake.added[0][1]["payload"])["params"]
    assert params["history"] == huge_history, "history must not be silently dropped"


@pytest.mark.asyncio
async def test_oversized_request_sheds_whole_project_memory_first(monkeypatch):
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    monkeypatch.setattr(prod, "_MAX_REQUEST_BYTES", 4096)
    monkeypatch.setattr(prod, "_REQUEST_BYTES_MARGIN", 0)
    warnings: list[str] = []
    monkeypatch.setattr(
        prod.logger,
        "warning",
        lambda msg, *args, **kw: warnings.append(msg % args if args else msg),
    )

    history = [{"role": "user", "content": "required history"}]
    await _drain(
        prod.stream_remote_replies(
            conversation_id="conv-1",
            org_id="org-1",
            user_id="user-1",
            input_text="hi",
            model="m",
            memory_writable=True,
            history=history,
            memory={
                "project": {
                    "rules": "r" * 5000,
                    "lessons": "l" * 5000,
                }
            },
        )
    )

    params = json.loads(fake.added[0][1]["payload"])["params"]
    assert "memory" not in params
    assert params["history"] == history
    shedding = [warning for warning in warnings if "project memory" in warning]
    assert len(shedding) == 1
    assert "dropped project memory" in shedding[0]


@pytest.mark.asyncio
async def test_memory_off_reaches_the_job_params_with_no_memory_block(monkeypatch):
    """A turn whose settings say memory reads are off carries no memory
    block (nothing to send either way) and an explicit memory_off flag, so
    the controller mounts no global memory tier for it."""
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")

    await _drain(
        prod.stream_remote_replies(
            memory_writable=False,
            conversation_id="conv-1", org_id="org-1", user_id="user-1", input_text="hi", model="m",
            memory_off=True,
        )
    )

    params = json.loads(fake.added[0][1]["payload"])["params"]
    assert "memory" not in params
    assert params["memory_off"] is True


@pytest.mark.asyncio
async def test_memory_on_reaches_the_job_params_with_no_memory_off_flag(monkeypatch):
    """The same job with memory_off left at its default sends the project
    memory block and no memory_off key at all, not a false one: an older
    controller reading only for the key's presence must see nothing."""
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")

    await _drain(
        prod.stream_remote_replies(
            memory_writable=True,
            conversation_id="conv-1", org_id="org-1", user_id="user-1", input_text="hi", model="m",
            memory={"project": {"rules": "r"}},
        )
    )

    params = json.loads(fake.added[0][1]["payload"])["params"]
    assert params["memory"] == {"project": {"rules": "r"}}
    assert "memory_off" not in params


@pytest.mark.asyncio
async def test_stream_remote_replies_forwards_started_at_only_when_known(monkeypatch):
    # The pod renders this as the fixed "conversation started" date. Absent
    # entirely when unknown so an older controller sees no new key.
    fake = FakeRedis(replies=[
        ("scratchpad:reply:conv-1", _reply("turn_completed", {})),
        ("scratchpad:reply:conv-1", _reply("turn_completed", {})),
    ])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")

    async def fake_mint(**kw):
        return "mdb_turnkey"

    monkeypatch.setattr(prod, "mint_turn_key", fake_mint)
    monkeypatch.setattr(prod, "mint_turn_key_details", turn_key_details_from(fake_mint))

    async def fake_list_active_connections(**kw):
        return []

    monkeypatch.setattr(prod, "list_active_connections", fake_list_active_connections)

    await _drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id="o1", user_id="u1", input_text="hi", model="m", memory_writable=True,
        started_at="2026-09-01T08:15:00",
    ))
    await _drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id="o1", user_id="u1", input_text="hi", model="m", memory_writable=True,
    ))

    with_it = json.loads(fake.added[0][1]["payload"])["params"]
    without = json.loads(fake.added[1][1]["payload"])["params"]
    assert with_it["started_at"] == "2026-09-01T08:15:00"
    assert "started_at" not in without


_LIMIT_ENV = (
    "MAX_TOOL_ROUNDS", "MAX_CONTINUATIONS", "MAX_TURN_TOKENS",
    "COWORK_DEFAULT_MAX_TOOL_ROUNDS", "COWORK_DEFAULT_MAX_CONTINUATIONS", "COWORK_DEFAULT_MAX_TURN_TOKENS",
)


async def _enqueued_params(monkeypatch, org_id, **kwargs):
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    monkeypatch.setattr(prod, "_mint_oauth_block", AsyncMock(return_value=None))
    await _drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id=org_id, user_id="u1", input_text="hi", model="m",
        memory_writable=True, **kwargs,
    ))
    return json.loads(fake.added[0][1]["payload"])["params"]


_STORED_LIMITS = {"max_tool_rounds": 120, "max_continuations": 7, "max_turn_tokens": 3_000_000}


def _deployment_defaults():
    from cowork.common.settings.app_settings import get_app_settings

    app = get_app_settings()
    return {
        "max_turn_tokens": app.default_max_turn_tokens,
        "max_tool_rounds": app.default_max_tool_rounds,
        "max_continuations": app.default_max_continuations,
    }


@pytest.fixture
def org_settings(monkeypatch, org_deployment):
    """Writes settings rows for an org in the real store; removes them after.
    Org tenancy: only there does the producer resolve a turn's org scope."""
    from cowork.common.settings import user_settings as us
    from cowork.common.settings.app_settings import get_app_settings
    from cowork.db.scoped import TenantScope
    from cowork.db.session import get_open_session
    from cowork.services.settings import SettingService

    for key in _LIMIT_ENV:
        monkeypatch.delenv(key, raising=False)
    get_app_settings.cache_clear()
    written = []

    def write(org_id, rows):
        scope = TenantScope(org_mode=True, org_id=org_id, user_id="u1")
        s = get_open_session()
        try:
            for key, value in rows:
                SettingService(s, scope).upsert_setting(key, value)
        finally:
            s.close()
        written.append(scope)
        return scope

    yield write
    s = get_open_session()
    try:
        for scope in written:
            svc = SettingService(s, scope)
            for key in (*_STORED_LIMITS, "limits_enabled"):
                svc.delete_setting(key)
    finally:
        s.close()
    us.invalidate_user_settings_cache()


@pytest.mark.asyncio
async def test_an_org_that_opted_in_sends_its_own_limits(monkeypatch, org_settings):
    # Saving a budget turns the switch on at that scope.
    org_settings("limits-chose", _STORED_LIMITS.items())
    params = await _enqueued_params(monkeypatch, "limits-chose")
    assert params["limits"] == _STORED_LIMITS


@pytest.mark.asyncio
async def test_an_org_with_the_switch_off_sends_the_defaults_over_its_stored_values(
    monkeypatch, org_settings,
):
    """Stored values stay for when the switch goes back on, but don't apply."""
    org_settings("limits-off", [("limits_enabled", "false"), *_STORED_LIMITS.items()])
    params = await _enqueued_params(monkeypatch, "limits-off")
    assert params["limits"] == _deployment_defaults()


@pytest.mark.asyncio
async def test_an_org_that_stored_nothing_sends_the_defaults(monkeypatch, org_settings):
    params = await _enqueued_params(monkeypatch, "limits-none")
    assert params["limits"] == _deployment_defaults()


@pytest.mark.asyncio
async def test_a_web_turn_sends_the_limits_of_its_settings_snapshot(monkeypatch, org_settings):
    """The web path loads settings once per turn and binds them with
    use_turn_settings; the producer reads the snapshot, not the database."""
    from cowork.common.settings.user_settings import UserSettings, use_turn_settings
    from cowork.db.scoped import TenantScope

    scope = TenantScope(org_mode=True, org_id="limits-snapshot", user_id="u1")
    snapshot = UserSettings(limits_enabled=True, **_STORED_LIMITS)
    with use_turn_settings(scope, snapshot):
        params = await _enqueued_params(monkeypatch, "limits-snapshot")
    assert params["limits"] == _STORED_LIMITS


@pytest.mark.asyncio
async def test_stream_remote_replies_forwards_reasoning_effort_only_when_selected(monkeypatch):
    """Absent when unset, so a legacy job is unchanged for an older controller."""
    fake = FakeRedis(replies=[
        ("scratchpad:reply:conv-1", _reply("turn_completed", {})),
        ("scratchpad:reply:conv-1", _reply("turn_completed", {})),
    ])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")

    async def fake_list_active_connections(**kw):
        return []

    monkeypatch.setattr(prod, "list_active_connections", fake_list_active_connections)

    await _drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id="o1", user_id="u1", input_text="hi", model="m",
        memory_writable=True, reasoning_effort="some-future-level",
    ))
    await _drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id="o1", user_id="u1", input_text="hi", model="m",
        memory_writable=True,
    ))

    with_it = json.loads(fake.added[0][1]["payload"])["params"]
    without = json.loads(fake.added[1][1]["payload"])["params"]
    assert with_it["reasoning_effort"] == "some-future-level"
    assert "reasoning_effort" not in without


@pytest.mark.asyncio
@pytest.mark.parametrize(("saved_model", "saved_effort", "selected", "queued"), [
    ("m", "low", None, "low"),
    ("m", "low", "high", "high"),
    ("other", "low", None, "absent"),
    ("m", None, None, "absent"),
])
async def test_a_turn_that_names_no_effort_takes_the_one_saved_for_its_model(
    monkeypatch, org_settings, saved_model, saved_effort, selected, queued,
):
    """As on desktop: the saved planning effort applies only while the saved
    planning model is the one the turn runs, and the composer's pick wins."""
    from cowork.common.settings.user_settings import UserSettings, use_turn_settings
    from cowork.db.scoped import TenantScope

    scope = TenantScope(org_mode=True, org_id="effort-saved", user_id="u1")
    snapshot = UserSettings(planning_model=saved_model, planning_reasoning_effort=saved_effort)
    with use_turn_settings(scope, snapshot):
        params = await _enqueued_params(monkeypatch, "effort-saved", reasoning_effort=selected)
    assert params.get("reasoning_effort", "absent") == queued


@pytest.mark.asyncio
@pytest.mark.parametrize(("saved", "queued"), [("low", "low"), (None, "absent")])
async def test_a_stale_pick_the_model_no_longer_offers_falls_to_the_saved_effort(
    monkeypatch, org_settings, saved, queued,
):
    """A task can still carry Max after its model dropped it. The pill then
    names the saved effort, so the turn runs at it, not at the model's default."""
    from cowork.common.settings.user_settings import UserSettings, use_turn_settings
    from cowork.db.scoped import TenantScope

    await _seed_org_catalog(monkeypatch, [{"id": "m", "reasoning_efforts": ["low", "high"]}])
    scope = TenantScope(org_mode=True, org_id="o1", user_id="u1")
    snapshot = UserSettings(planning_model="m", planning_reasoning_effort=saved)
    with use_turn_settings(scope, snapshot):
        params = await _enqueued_params(monkeypatch, "o1", reasoning_effort="max")
    assert params.get("reasoning_effort", "absent") == queued


@pytest.mark.asyncio
async def test_a_model_swapped_in_for_the_saved_one_does_not_take_its_effort(monkeypatch, org_settings):
    """When the balance can't pay for the saved planning model, resolution
    answers with another one; the effort chosen for the saved model stays behind."""
    from cowork.common.settings.user_settings import UserSettings, use_turn_settings
    from cowork.db.scoped import TenantScope

    class _Swapped(UserSettings):
        @property
        def resolved_planning_model(self):
            return "mindshub_air"

    scope = TenantScope(org_mode=True, org_id="effort-swap", user_id="u1")
    snapshot = _Swapped(planning_model="astra", planning_reasoning_effort="low")
    with use_turn_settings(scope, snapshot):
        fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
        monkeypatch.setattr(prod, "get_redis", lambda: fake)
        monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
        monkeypatch.setattr(prod, "_mint_oauth_block", AsyncMock(return_value=None))
        await _drain(prod.stream_remote_replies(
            memory_writable=True,
            conversation_id="conv-1", org_id="effort-swap", user_id="u1", input_text="hi", model=None,
        ))
    params = json.loads(fake.added[0][1]["payload"])["params"]
    assert params["model"] == "mindshub_air"
    assert "reasoning_effort" not in params


@pytest.mark.asyncio
async def test_a_saved_effort_the_model_no_longer_offers_is_left_out_of_the_job(
    monkeypatch, org_settings,
):
    from cowork.common.settings.user_settings import UserSettings, use_turn_settings
    from cowork.db.scoped import TenantScope

    await _seed_org_catalog(monkeypatch, [{"id": "m", "reasoning_efforts": ["low", "high"]}])
    scope = TenantScope(org_mode=True, org_id="o1", user_id="u1")
    snapshot = UserSettings(planning_model="m", planning_reasoning_effort="max")
    with use_turn_settings(scope, snapshot):
        params = await _enqueued_params(monkeypatch, "o1")
    assert "reasoning_effort" not in params


def _seed_org_catalog(monkeypatch, rows):
    """Fill the real org catalog cache for o1/u1 from a faked gateway answer."""

    class _Response:
        status_code = 200

        def json(self):
            return {"data": rows}

    class _Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url, headers=None, **kw):
            return _Response()

    monkeypatch.setattr(pv.httpx, "AsyncClient", lambda *a, **k: _Client())
    monkeypatch.setattr(pv, "_minds_models_cache", OrderedDict())
    return pv.fetch_org_model_catalog(org_id="o1", user_id="u1", bearer_token="jwt")


@pytest.mark.asyncio
@pytest.mark.parametrize(("model", "selected", "queued"), [
    ("gemini", "max", "absent"),
    ("gemini", "high", "high"),
    ("no-levels", "low", "absent"),
    ("unlisted", "max", "max"),
])
async def test_an_effort_the_model_does_not_offer_is_left_out_of_the_job(
    monkeypatch, model, selected, queued,
):
    """The pod would send it on and the provider would refuse the turn, so the
    job runs at the default. A model missing from the listing leaves the
    gateway to judge."""
    await _seed_org_catalog(monkeypatch, [
        {"id": "gemini", "reasoning_efforts": ["low", "medium", "high"]},
        {"id": "no-levels"},
    ])
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")

    async def fake_list_active_connections(**kw):
        return []

    monkeypatch.setattr(prod, "list_active_connections", fake_list_active_connections)

    await _drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id="o1", user_id="u1", input_text="hi", model=model,
        memory_writable=True, reasoning_effort=selected,
    ))

    params = json.loads(fake.added[0][1]["payload"])["params"]
    assert params.get("reasoning_effort", "absent") == queued


class _PerStreamRedis(FakeRedis):
    """Answers each conversation's reply stream from its own queue."""

    def __init__(self, replies_by_stream):
        super().__init__(replies=[], workspace_mode=None)
        self._by_stream = replies_by_stream

    async def xread(self, streams, count=None, block=None):
        for stream in streams:
            if self._by_stream.get(stream):
                return [[stream, [["9-0", self._by_stream[stream].pop(0)]]]]
        await asyncio.sleep(0)
        return None


def _reply_for(corr, kind, data):
    return {"payload": json.dumps({"correlation_id": corr, "kind": kind, "data": data})}


@pytest.mark.asyncio
async def test_concurrent_turns_keep_their_own_reasoning_effort(monkeypatch):
    authorized = {"phase": "workspace_authorized", "workspace_mode": "persistent"}
    fake = _PerStreamRedis({
        f"scratchpad:reply:conv-{c}": [
            _reply_for(f"r-{c}", "progress", authorized),
            _reply_for(f"r-{c}", "turn_completed", {}),
        ]
        for c in ("a", "b")
    })
    monkeypatch.setattr(prod, "get_redis", lambda: fake)

    async def fake_list_active_connections(**kw):
        return []

    monkeypatch.setattr(prod, "list_active_connections", fake_list_active_connections)

    await asyncio.gather(*(
        _drain(prod.stream_remote_replies(
            conversation_id=f"conv-{c}", org_id=f"org-{c}", user_id=f"u-{c}", input_text=c,
            model="m", memory_writable=True, correlation_id=f"r-{c}", reasoning_effort=effort,
        ))
        for c, effort in (("a", "low"), ("b", "high"))
    ))
    by_input = {
        job["params"]["input"]: job["params"].get("reasoning_effort")
        for job in (json.loads(fields["payload"]) for _, fields in fake.added)
    }
    assert by_input == {"a": "low", "b": "high"}


@pytest.mark.asyncio
async def test_stream_remote_replies_attaches_oauth_block_with_the_llm_turn_key(monkeypatch):
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")

    async def fake_mint(**kw):
        return "mdb_turnkey"

    monkeypatch.setattr(prod, "mint_turn_key", fake_mint)
    monkeypatch.setattr(prod, "mint_turn_key_details", turn_key_details_from(fake_mint))

    async def fake_list_active_connections(**kw):
        assert kw["org_id"] == "o1" and kw["user_id"] == "u1"
        return [{"engine": "google_drive", "name": "work"}]

    monkeypatch.setattr(prod, "list_active_connections", fake_list_active_connections)

    await _drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id="o1", user_id="u1", input_text="hi", model="mindshub_air",
        memory_writable=True,
    ))

    params = json.loads(fake.added[0][1]["payload"])["params"]
    # Reuses the same turn key minted for the llm block — never a second mint.
    # No base_url (ENG-2128): anton's TurnKeyDataVault only ever resolves the
    # auth host from its own ANTON_CLOUD_AUTH_BASE_URL env var, so a wire
    # value here was dead — see _mint_oauth_block.
    assert params["oauth"] == {
        "turn_key": "mdb_turnkey",
        "connections": [{"engine": "google_drive", "name": "work"}],
    }


def _purpose_keyed_mint(calls, *, connector="mdb_connector"):
    async def fake_mint(**kw):
        calls.append(kw)
        if kw.get("purpose") == "connector_token":
            if isinstance(connector, Exception):
                raise connector
            return connector
        return "mdb_turnkey"

    return fake_mint


@pytest.mark.asyncio
async def test_a_turn_with_datasources_off_builds_its_params(monkeypatch):
    monkeypatch.setenv("COWORK_TURN_DATASOURCE_ENABLED", "false")
    calls = []
    params = await _turn_params(monkeypatch, [{"engine": "gmail", "name": "me"}], _purpose_keyed_mint(calls))
    assert params["llm"]["api_key"] == "mdb_turnkey"
    assert params["oauth"]["turn_key"] == "mdb_turnkey"


@pytest.mark.asyncio
@pytest.mark.parametrize("time_limit", ["0", "3600"])
async def test_the_connector_key_lives_as_long_as_the_turn_key(monkeypatch, time_limit):
    # With a time limit the turn key lives one window (limit + margin) and is
    # extended on each Keep going; a connector key on the old 20-minute TTL
    # would die before the first extension.
    monkeypatch.setenv("COWORK_TURN_DATASOURCE_ENABLED", "false")
    monkeypatch.setenv("COWORK_TURN_TIME_LIMIT_SECONDS", time_limit)
    calls = []
    await _turn_params(monkeypatch, [{"engine": "notion", "name": "acme"}], _purpose_keyed_mint(calls))
    by_purpose = {c.get("purpose", "execution"): c["ttl_seconds"] for c in calls}
    assert by_purpose["connector_token"] == by_purpose["execution"]
    assert by_purpose["execution"] == prod.TurnQueueSettings().turn_key_lifetime_seconds


async def _turn_params(monkeypatch, connections, mint, *, details=None):
    """The job of one turn; ``mint`` answers both mints unless ``details`` answers the turn key's."""
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    monkeypatch.setattr(prod, "mint_turn_key", mint)
    monkeypatch.setattr(prod, "mint_turn_key_details", details or turn_key_details_from(mint))

    async def fake_list_active_connections(**kw):
        return connections

    monkeypatch.setattr(prod, "list_active_connections", fake_list_active_connections)
    await _drain(prod.stream_remote_replies(
        memory_writable=True,
        conversation_id="conv-1", org_id="o1", user_id="u1", input_text="hi", model="mindshub_air",
    ))
    return json.loads(fake.added[0][1]["payload"])["params"]


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["notion", "hubspot"])
async def test_an_mcp_connection_gets_anton_a_connector_key_and_the_scratchpad_keeps_the_turn_key(
    monkeypatch, engine,
):
    # The auth service hands MCP tokens only to the connector key; the
    # scratchpad's env comes from the llm block, so cell code can't fetch them.
    calls = []
    params = await _turn_params(
        monkeypatch,
        [{"engine": engine, "name": "acme"}, {"engine": "gmail", "name": "me"}],
        _purpose_keyed_mint(calls),
    )
    assert params["oauth"]["turn_key"] == "mdb_connector"
    assert params["llm"]["api_key"] == "mdb_turnkey"
    assert "mdb_connector" not in json.dumps({k: v for k, v in params.items() if k != "oauth"})
    connector_calls = [c for c in calls if c.get("purpose") == "connector_token"]
    assert len(connector_calls) == 1 and connector_calls[0]["correlation_id"] == "r"


@pytest.mark.asyncio
async def test_with_datasource_grants_on_an_mcp_connection_still_gets_a_connector_key(monkeypatch):
    monkeypatch.setenv("COWORK_TURN_DATASOURCE_ENABLED", "true")
    details = AsyncMock(return_value=SimpleNamespace(key="mdb_prefix.secret", prefix="mdb_prefix", ttl_seconds=1200))
    monkeypatch.setattr(prod, "list_verified_datasource_connections", AsyncMock(return_value=[]))
    calls = []
    params = await _turn_params(
        monkeypatch, [{"engine": "notion", "name": "acme"}], _purpose_keyed_mint(calls), details=details,
    )
    assert params["oauth"]["turn_key"] == "mdb_connector"
    assert params["llm"]["api_key"] == "mdb_prefix.secret"


@pytest.mark.asyncio
async def test_a_turn_without_mcp_connections_mints_no_connector_key(monkeypatch):
    calls = []
    params = await _turn_params(monkeypatch, [{"engine": "gmail", "name": "me"}], _purpose_keyed_mint(calls))
    assert params["oauth"]["turn_key"] == "mdb_turnkey"
    assert not [c for c in calls if c.get("purpose") == "connector_token"]


def _connector_mint_answered_by(monkeypatch, handler):
    """Turn keys come back at once; the connector-key mint goes through the
    real auth_keys.mint_turn_key against ``handler``, so its failure carries
    the same exception chain a real auth answer does."""
    from cowork.turnqueue import auth_keys

    real_client = httpx.AsyncClient

    class _AuthClient(real_client):
        def __init__(self, **kw):
            super().__init__(transport=httpx.MockTransport(handler), **kw)

    monkeypatch.setattr(auth_keys.httpx, "AsyncClient", _AuthClient)
    settings = SimpleNamespace(auth_internal_base_url="http://auth", auth_internal_secret="s")

    async def mint(**kw):
        if kw.get("purpose") != "connector_token":
            return "mdb_turnkey"
        return await auth_keys.mint_turn_key(**{**kw, "settings": settings})

    return mint


_MIXED_CONNECTIONS = [
    {"engine": "notion", "name": "acme", "picked_files": []},
    {"engine": "hubspot", "name": "crm"},
    {"engine": "google_drive", "name": "work"},
]


@pytest.mark.asyncio
async def test_an_auth_without_the_connector_purpose_falls_back_to_the_turn_key(monkeypatch):
    # Such an auth still hands MCP tokens to the turn key, so the turn keeps them.
    mint = _connector_mint_answered_by(
        monkeypatch, lambda request: httpx.Response(400, json={"purpose": ['"connector_token" is not a valid choice.']}),
    )
    params = await _turn_params(monkeypatch, _MIXED_CONNECTIONS, mint)
    assert params["oauth"]["turn_key"] == "mdb_turnkey"
    assert params["llm"]["api_key"] == "mdb_turnkey"
    assert {c["engine"] for c in params["oauth"]["connections"]} == {"notion", "hubspot", "google_drive"}


def _timeout(request):
    raise httpx.ReadTimeout("timed out", request=request)


@pytest.mark.asyncio
@pytest.mark.parametrize("handler", [
    lambda request: httpx.Response(403, json={"detail": "forbidden"}),
    lambda request: httpx.Response(400, json={"user_id": ["unknown"]}),
    lambda request: httpx.Response(503, text="unavailable"),
    lambda request: httpx.Response(400, content=b'{"purpose":' + b"[" * 10_000 + b"]" * 10_000 + b"}"),
    _timeout,
], ids=["403", "400-other-field", "503", "400-nested-too-deep", "timeout"])
async def test_any_other_connector_key_failure_leaves_mcp_connections_out(monkeypatch, handler):
    mint = _connector_mint_answered_by(monkeypatch, handler)
    # The module logger rather than caplog: another test in the suite
    # reconfigures logging, and caplog then records nothing.
    warnings: list[str] = []
    monkeypatch.setattr(prod.logger, "warning", lambda msg, *args, **kw: warnings.append(msg % args))
    params = await _turn_params(monkeypatch, _MIXED_CONNECTIONS, mint)

    assert params["oauth"]["connections"] == [{"engine": "google_drive", "name": "work"}]
    assert params["oauth"]["turn_key"] == "mdb_turnkey"
    assert "notion" not in params.get("connectors", {}) and "hubspot" not in params.get("connectors", {})
    assert any("correlation_id=r" in w for w in warnings)


@pytest.mark.asyncio
async def test_a_turn_with_only_mcp_connections_and_no_connector_key_has_no_oauth_block(monkeypatch):
    mint = _connector_mint_answered_by(monkeypatch, lambda request: httpx.Response(503))
    params = await _turn_params(monkeypatch, [{"engine": "notion", "name": "acme"}], mint)
    assert "oauth" not in params
    assert "notion" not in params.get("connectors", {})


@pytest.mark.asyncio
async def test_a_failed_turn_key_mint_revokes_the_connector_key(monkeypatch):
    fake = FakeRedis(replies=[])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    minted, revoked = [], []

    async def mint(**kw):
        if kw.get("purpose") == "connector_token":
            await asyncio.sleep(0.01)  # finishes after the turn-key mint has failed
            minted.append(kw["correlation_id"])
            return "mdb_connector"
        raise prod.product_permissions.ProductPermissionUnavailable()

    async def revoke(*, instance_id, settings):
        revoked.append((instance_id, list(minted)))

    monkeypatch.setattr(prod, "mint_turn_key", mint)
    monkeypatch.setattr(prod, "mint_turn_key_details", turn_key_details_from(mint))
    monkeypatch.setattr(prod, "revoke_turn_key", revoke)
    monkeypatch.setenv("COWORK_TURN_AUTH_INTERNAL_BASE_URL", "http://auth")
    monkeypatch.setenv("COWORK_TURN_AUTH_INTERNAL_SECRET", "s")

    async def fake_list_active_connections(**kw):
        return [{"engine": "notion", "name": "acme"}]

    monkeypatch.setattr(prod, "list_active_connections", fake_list_active_connections)
    events = [kind async for kind, _ in prod.stream_remote_replies(
        memory_writable=True,
        conversation_id="conv-1", org_id="o1", user_id="u1", input_text="hi", model="mindshub_air",
    )]

    assert events == ["turn_failed"]
    assert revoked == [("r", ["r"])]
    assert fake.added == []


@pytest.mark.asyncio
async def test_the_mcp_engines_come_from_the_specs(monkeypatch):
    from cowork.services.connectors.specs._registry import registry

    monkeypatch.setattr(registry, "mcp_engines", lambda: frozenset({"gmail"}))
    calls = []
    params = await _turn_params(monkeypatch, [{"engine": "gmail", "name": "me"}], _purpose_keyed_mint(calls))
    assert params["oauth"]["turn_key"] == "mdb_connector"


@pytest.mark.asyncio
async def test_the_connector_key_mint_overlaps_the_turn_key_mint(monkeypatch):
    started = asyncio.Event()
    order = []

    async def mint(**kw):
        if kw.get("purpose") == "connector_token":
            order.append("connector")
            started.set()
            return "mdb_connector"
        # The turn-key mint finishes only once the connector mint has started.
        await asyncio.wait_for(started.wait(), timeout=2)
        order.append("turn")
        return "mdb_turnkey"

    params = await _turn_params(monkeypatch, [{"engine": "notion", "name": "acme"}], mint)
    assert order == ["connector", "turn"]
    assert params["oauth"]["turn_key"] == "mdb_connector"


@pytest.mark.asyncio
async def test_stream_remote_replies_omits_oauth_block_when_no_connections(monkeypatch):
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")

    async def fake_mint(**kw):
        return "mdb_turnkey"

    async def fake_list_active_connections(**kw):
        return []

    monkeypatch.setattr(prod, "mint_turn_key", fake_mint)
    monkeypatch.setattr(prod, "mint_turn_key_details", turn_key_details_from(fake_mint))
    monkeypatch.setattr(prod, "list_active_connections", fake_list_active_connections)

    await _drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id="o1", user_id="u1", input_text="hi", model="mindshub_air",
        memory_writable=True,
    ))

    params = json.loads(fake.added[0][1]["payload"])["params"]
    assert "oauth" not in params
    assert "connectors" not in params


@pytest.mark.asyncio
async def test_stream_remote_replies_attaches_connector_usage_notes(monkeypatch):
    from cowork.services.connectors.specs._registry import registry

    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")

    async def fake_list_active_connections(**kw):
        return [{"engine": "google_drive", "name": "work"}, {"engine": "gmail", "name": "me"}]

    monkeypatch.setattr(prod, "list_active_connections", fake_list_active_connections)
    monkeypatch.setattr(
        registry, "usage_notes_for",
        lambda engines: {e: f"NOTE-{e}" for e in engines if e == "google_drive"},
    )

    await _drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id="o1", user_id="u1", input_text="hi", model="mindshub_air",
        memory_writable=True,
    ))

    params = json.loads(fake.added[0][1]["payload"])["params"]
    assert params["connectors"] == {"google_drive": {"usage_notes": "NOTE-google_drive"}}


_NOTION_PAGES = [
    {"id": "p1", "name": "Roadmap", "url": "https://www.notion.so/p1", "projects": ["alpha"]},
    {"id": "p2", "name": "Budget", "url": "https://www.notion.so/p2", "projects": ["beta"]},
]


async def _notion_turn_params(monkeypatch, workspace):
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")

    async def fake_list_active_connections(**kw):
        return [{"engine": "notion", "name": "ws-a", "picked_files": _NOTION_PAGES}]

    monkeypatch.setattr(prod, "list_active_connections", fake_list_active_connections)
    await _drain(prod.stream_remote_replies(
        memory_writable=True,
        conversation_id="conv-1", org_id="o1", user_id="u1", input_text="hi", model="mindshub_air",
        workspace=workspace,
    ))
    return json.loads(fake.added[0][1]["payload"])["params"]


@pytest.mark.asyncio
async def test_a_web_turn_names_the_notion_pages_added_to_its_project(monkeypatch):
    workspace = prod.RemoteWorkspace(project_id="1", workspace_rel_path="projects/alpha", project_name="alpha")
    params = await _notion_turn_params(monkeypatch, workspace)

    notes = params["connectors"]["notion"]["usage_notes"]
    assert "notion__notion-fetch" in notes  # the spec's own notes stay first
    assert "- Roadmap (url: https://www.notion.so/p1, connection: ws-a)" in notes
    assert "Budget" not in notes
    # The pod's vault gets engine and name only.
    assert params["oauth"]["connections"] == [{"engine": "notion", "name": "ws-a"}]


@pytest.mark.asyncio
async def test_a_web_turn_in_another_project_names_none_of_them(monkeypatch):
    workspace = prod.RemoteWorkspace(project_id="3", workspace_rel_path="projects/gamma", project_name="gamma")
    params = await _notion_turn_params(monkeypatch, workspace)

    notes = params["connectors"]["notion"]["usage_notes"]
    assert "Roadmap" not in notes and "Budget" not in notes


@pytest.mark.asyncio
async def test_a_web_turn_names_no_untagged_notion_page(monkeypatch):
    workspace = prod.RemoteWorkspace(project_id="1", workspace_rel_path="projects/alpha", project_name="alpha")
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")

    async def fake_list_active_connections(**kw):
        return [{"engine": "notion", "name": "ws-a", "picked_files": [
            {"id": "p9", "name": "Untagged", "url": "https://www.notion.so/p9", "projects": []},
            {"id": "p8", "name": "NoProjectsKey", "url": "https://www.notion.so/p8"},
        ]}]

    monkeypatch.setattr(prod, "list_active_connections", fake_list_active_connections)
    await _drain(prod.stream_remote_replies(
        memory_writable=True,
        conversation_id="conv-1", org_id="o1", user_id="u1", input_text="hi", model="mindshub_air",
        workspace=workspace,
    ))
    notes = json.loads(fake.added[0][1]["payload"])["params"]["connectors"]["notion"]["usage_notes"]
    assert "Untagged" not in notes and "NoProjectsKey" not in notes


def test_connectors_block_is_none_when_nothing_has_notes(monkeypatch):
    from cowork.services.connectors.specs._registry import registry

    assert prod._connectors_block(None) is None
    assert prod._connectors_block({"connections": []}) is None
    monkeypatch.setattr(registry, "usage_notes_for", lambda engines: {})
    assert prod._connectors_block({"connections": [{"engine": "gmail", "name": "me"}]}) is None


@pytest.mark.asyncio
async def test_datasource_grants_are_registered_before_refs_are_enqueued(monkeypatch):
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    monkeypatch.setenv("COWORK_TURN_DATASOURCE_ENABLED", "true")
    events = []

    async def fake_mint_details(**_kw):
        events.append("mint")
        return SimpleNamespace(key="mdb_prefix.secret", prefix="mdb_prefix", ttl_seconds=1200)

    async def fake_list(**kw):
        events.append("list")
        assert kw["org_id"] == "o1" and kw["user_id"] == "u1"
        return [{
            "id": 7,
            "connector_id": "postgres",
            "name": "events",
            "status": "verified",
            "credential_version": 3,
        }]

    async def fake_register(**kw):
        events.append("register")
        assert not fake.added
        assert kw["turn_key_id"] == "mdb_prefix"
        assert kw["connection_ids"] == [7]
        return {
            "user_id": "u1",
            "organization_id": "o1",
            "turn_key_id": "mdb_prefix",
            "correlation_id": "r",
            "audience": "datasource-gateway",
            "purpose": "execute",
            "grants": [{
                "connection_id": 7,
                "credential_version": 3,
                "token": "must-not-cross-the-queue",
            }],
        }

    original_xadd = fake.xadd

    async def tracking_xadd(*args, **kwargs):
        events.append("enqueue")
        return await original_xadd(*args, **kwargs)

    monkeypatch.setattr(prod, "mint_turn_key_details", fake_mint_details)
    monkeypatch.setattr(prod, "list_verified_datasource_connections", fake_list)
    monkeypatch.setattr(prod, "register_datasource_grants", fake_register)
    monkeypatch.setattr(fake, "xadd", tracking_xadd)

    await _drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id="o1", user_id="u1", input_text="hi", model="m", memory_writable=True,
    ))

    params = json.loads(fake.added[0][1]["payload"])["params"]
    assert events.index("register") < events.index("enqueue")
    assert params["datasource"] == {
        "protocol_version": 1,
        "connections": [{"connection_id": 7, "credential_version": 3}],
    }
    assert "must-not-cross-the-queue" not in json.dumps(params)
    assert set(params["datasource"]) == {"protocol_version", "connections"}


@pytest.mark.asyncio
async def test_datasource_grant_mismatch_fails_before_enqueue(monkeypatch):
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    monkeypatch.setenv("COWORK_TURN_DATASOURCE_ENABLED", "true")
    monkeypatch.setattr(
        prod,
        "mint_turn_key_details",
        AsyncMock(return_value=SimpleNamespace(key="mdb_prefix.secret", prefix="mdb_prefix", ttl_seconds=1200)),
    )
    monkeypatch.setattr(
        prod,
        "list_verified_datasource_connections",
        AsyncMock(return_value=[{
            "id": 7,
            "connector_id": "postgres",
            "name": "events",
            "status": "verified",
            "credential_version": 3,
        }]),
    )
    monkeypatch.setattr(
        prod,
        "register_datasource_grants",
        AsyncMock(return_value={
            "user_id": "u1",
            "organization_id": "o1",
            "turn_key_id": "mdb_prefix",
            "correlation_id": "r",
            "audience": "datasource-gateway",
            "purpose": "execute",
            "grants": [{"connection_id": 7, "credential_version": 2}],
        }),
    )

    items = await _drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id="o1", user_id="u1", input_text="hi", model="m", memory_writable=True,
    ))
    assert [(kind, data["code"]) for kind, data in items] == [("turn_failed", "permission_unavailable")]
    assert not fake.added


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field",
    ["user_id", "organization_id", "turn_key_id", "correlation_id", "audience", "purpose"],
)
async def test_datasource_grant_binding_mismatch_fails_before_enqueue(monkeypatch, field):
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    monkeypatch.setenv("COWORK_TURN_DATASOURCE_ENABLED", "true")
    monkeypatch.setattr(
        prod,
        "mint_turn_key_details",
        AsyncMock(return_value=SimpleNamespace(key="mdb_prefix.secret", prefix="mdb_prefix", ttl_seconds=1200)),
    )
    monkeypatch.setattr(
        prod,
        "list_verified_datasource_connections",
        AsyncMock(return_value=[{
            "id": 7,
            "connector_id": "postgres",
            "name": "events",
            "status": "verified",
            "credential_version": 3,
        }]),
    )
    binding = {
        "user_id": "u1",
        "organization_id": "o1",
        "turn_key_id": "mdb_prefix",
        "correlation_id": "r",
        "audience": "datasource-gateway",
        "purpose": "execute",
    }
    binding[field] = "wrong"
    monkeypatch.setattr(
        prod,
        "register_datasource_grants",
        AsyncMock(return_value={
            **binding,
            "grants": [{"connection_id": 7, "credential_version": 3}],
        }),
    )

    items = await _drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id="o1", user_id="u1", input_text="hi", model="m", memory_writable=True,
    ))
    assert [(kind, data["code"]) for kind, data in items] == [("turn_failed", "permission_unavailable")]
    assert not fake.added


@pytest.mark.asyncio
@pytest.mark.parametrize("failing", ["mint_turn_key_details", "register_datasource_grants"])
async def test_an_auth_outage_during_turn_setup_ends_the_turn_as_permission_unavailable(monkeypatch, failing):
    """Setup runs before anything is queued, so an outage there must still reach the
    client as permission_unavailable, which the responses producer only keeps when it
    arrives as a turn_failed; a raised exception becomes a generic error. A listing
    outage is the exception: the turn runs without databases, tested separately."""
    from cowork.services.product_permissions import ProductPermissionUnavailable

    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    monkeypatch.setenv("COWORK_TURN_DATASOURCE_ENABLED", "true")
    calls = {
        "mint_turn_key_details": AsyncMock(return_value=SimpleNamespace(key="mdb_prefix.secret", prefix="mdb_prefix", ttl_seconds=1200)),
        "list_verified_datasource_connections": AsyncMock(return_value=[{
            "id": 7, "connector_id": "postgres", "name": "events", "status": "verified", "credential_version": 3,
        }]),
        "register_datasource_grants": AsyncMock(return_value={}),
    }
    calls[failing] = AsyncMock(side_effect=ProductPermissionUnavailable())
    for name, mock in calls.items():
        monkeypatch.setattr(prod, name, mock)

    items = await _drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id="o1", user_id="u1", input_text="hi", model="m", memory_writable=True,
    ))

    assert items == [("turn_failed", {
        "error": "ProductPermissionUnavailable: turn setup could not be authorized",
        **ProductPermissionUnavailable().detail,
    })]
    assert not fake.added


@pytest.mark.asyncio
async def test_llm_mint_and_oauth_connections_fetch_run_concurrently(monkeypatch):
    """Both are independent network round trips (turn-key mint, active-
    connections list) — sequencing them costs an extra full round trip on
    every turn's hot path. Wired so a regression to sequential execution
    deadlocks (caught via wait_for) rather than silently passing: the llm
    mint can't return until the oauth fetch has already started."""
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")

    oauth_started = asyncio.Event()

    async def slow_mint(**kw):
        await oauth_started.wait()
        return "mdb_turnkey"

    async def tracking_list_active_connections(**kw):
        oauth_started.set()
        return []

    monkeypatch.setattr(prod, "mint_turn_key", slow_mint)
    monkeypatch.setattr(prod, "mint_turn_key_details", turn_key_details_from(slow_mint))
    monkeypatch.setattr(prod, "list_active_connections", tracking_list_active_connections)

    try:
        await asyncio.wait_for(_drain(prod.stream_remote_replies(
            conversation_id="conv-1", org_id="o1", user_id="u1", input_text="hi", model="m", memory_writable=True,
        )), timeout=2.0)
    except asyncio.TimeoutError:
        pytest.fail("deadlocked: the oauth connections fetch never started before the llm mint awaited it")


@pytest.mark.asyncio
async def test_a_turns_mint_passes_the_zdr_blocked_set_through(monkeypatch):
    # The set is computed once per turn and reaches both the coding-model pick and the llm block.
    monkeypatch.setenv("COWORK_TURN_MINDS_CODING_MODEL", "sonnet")
    monkeypatch.setattr(prod, "turn_zdr_blocked", lambda user_settings, org_id: frozenset({"sonnet"}))
    seen = []

    def coding_model(user_settings, org_id=None, blocked=None):
        seen.append(blocked)
        return "kimi"

    monkeypatch.setattr(prod, "turn_coding_model", coding_model)
    params = await _turn_params(monkeypatch, [], _purpose_keyed_mint([]))
    assert seen == [frozenset({"sonnet"})]
    assert params["llm"]["coding_model"] == "kimi"


@pytest.mark.asyncio
async def test_stream_remote_replies_mints_and_attaches_llm_block(monkeypatch):
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    # _reply() hardcodes correlation_id="r" on the reply envelope, so the
    # minted correlation id must match it or the reply loop never sees a
    # terminal reply and spins forever.
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")

    captured = {}

    async def _fake_mint(**kw):
        captured.update(kw)
        assert kw["correlation_id"]
        return "mdb_turnkey"

    monkeypatch.setattr(prod, "mint_turn_key", _fake_mint)
    monkeypatch.setattr(prod, "mint_turn_key_details", turn_key_details_from(_fake_mint))

    await _drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id="o1", user_id="u1", input_text="hi",
        model="mindshub_air",
        memory_writable=True,
    ))

    payload = json.loads(fake.added[0][1]["payload"])
    llm = payload["params"]["llm"]
    assert llm["provider"] == "minds-cloud"
    assert llm["api_key"] == "mdb_turnkey"
    assert llm["base_url"]
    assert llm["coding_model"]  # rides along so the pod's coding calls stay payable
    # No image model rides along: nothing is picked and no cached catalog lists
    # an image model yet (test_the_users_image_model_reaches_the_pod_... covers
    # the block carrying one).
    assert "image_model" not in llm
    # Only the internal shared secret authenticates the mint call; no
    # per-tenant credential is looked up or passed.
    assert "credential" not in captured
    assert captured["correlation_id"] == "r"
    assert captured["user_id"] == "u1"
    assert captured["org_id"] == "o1"


@pytest.mark.asyncio
async def test_stream_remote_replies_forwards_the_active_hub_workspace(monkeypatch):
    """cowork's own workspace selector (mindshub_workspaces.py) stores the caller's
    pick as UserSettings.hub_workspace_id; the mint must forward it so the
    key's spend lands in that workspace instead of always the org Default."""
    from types import SimpleNamespace
    from cowork.common.settings import user_settings

    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    monkeypatch.setattr(
        user_settings, "get_user_settings",
        lambda scope: SimpleNamespace(limits_enabled=False, resolved_planning_model="m", hub_workspace_id="ws-1"),
    )

    captured = {}

    async def _fake_mint(**kw):
        captured.update(kw)
        return "mdb_turnkey"

    monkeypatch.setattr(prod, "mint_turn_key", _fake_mint)
    monkeypatch.setattr(prod, "mint_turn_key_details", turn_key_details_from(_fake_mint))

    await _drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id="o1", user_id="u1", input_text="hi",
        model="mindshub_air",
        memory_writable=True,
    ))

    assert captured["workspace_id"] == "ws-1"


@pytest.mark.asyncio
async def test_the_active_hub_workspace_binds_the_key_with_datasources_on_too(monkeypatch):
    """The datasource path mints through mint_turn_key_details, not mint_turn_key;
    the picked workspace must reach it as well, or turning datasources on would
    move every hosted turn's spend back to the org Default."""
    from types import SimpleNamespace
    from cowork.common.settings import user_settings

    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    monkeypatch.setenv("COWORK_TURN_DATASOURCE_ENABLED", "true")
    monkeypatch.setattr(
        user_settings, "get_user_settings",
        lambda scope: SimpleNamespace(limits_enabled=False, resolved_planning_model="m", hub_workspace_id="ws-1"),
    )
    captured = {}

    async def _fake_mint(**kw):
        captured.update(kw)
        return SimpleNamespace(key="mdb_prefix.secret", prefix="mdb_prefix", ttl_seconds=1200)

    monkeypatch.setattr(prod, "mint_turn_key_details", _fake_mint)
    monkeypatch.setattr(prod, "list_verified_datasource_connections", AsyncMock(return_value=[]))

    await _drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id="o1", user_id="u1", input_text="hi",
        model="mindshub_air",
        memory_writable=True,
    ))

    assert captured["workspace_id"] == "ws-1"


@pytest.mark.asyncio
async def test_stream_remote_replies_omits_workspace_id_when_none_picked(monkeypatch):
    from types import SimpleNamespace
    from cowork.common.settings import user_settings

    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    monkeypatch.setattr(
        user_settings, "get_user_settings",
        lambda scope: SimpleNamespace(limits_enabled=False, resolved_planning_model="m", hub_workspace_id=""),
    )

    captured = {}

    async def _fake_mint(**kw):
        captured.update(kw)
        return "mdb_turnkey"

    monkeypatch.setattr(prod, "mint_turn_key", _fake_mint)
    monkeypatch.setattr(prod, "mint_turn_key_details", turn_key_details_from(_fake_mint))

    await _drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id="o1", user_id="u1", input_text="hi",
        model="mindshub_air",
        memory_writable=True,
    ))

    assert captured["workspace_id"] is None


@pytest.mark.asyncio
async def test_mint_llm_block_uses_minds_coding_default():
    # The pod runs on minds-cloud, so the coding model must be a minds alias.
    # Default = the free-bucket model (mindshub_air): a fresh org has no wallet
    # balance, so any premium alias 402s on the first turn.
    from cowork.common.settings.app_settings import TurnQueueSettings, MINDS_FREE_MODEL

    settings = TurnQueueSettings(minds_base_url="https://api.example.dev/v1")
    block = await prod.mint_llm_block(org_id="o", user_id="u", correlation_id="c", settings=settings)
    assert block["coding_model"] == MINDS_FREE_MODEL


@pytest.mark.asyncio
async def test_mint_llm_block_coding_model_override():
    from cowork.common.settings.app_settings import TurnQueueSettings

    settings = TurnQueueSettings(minds_base_url="https://x/v1", minds_coding_model="sonnet")
    block = await prod.mint_llm_block(org_id="o", user_id="u", correlation_id="c", settings=settings)
    assert block["coding_model"] == "sonnet"


@pytest.mark.asyncio
async def test_mint_llm_block_uses_the_callers_coding_model():
    # The pod's coding calls and its summaries run on the caller's resolved coding model.
    from cowork.common.settings.app_settings import TurnQueueSettings

    settings = TurnQueueSettings(minds_base_url="https://x/v1", minds_coding_model="")
    block = await prod.mint_llm_block(
        org_id="o", user_id="u", correlation_id="c", settings=settings, coding_model="kimi",
    )
    assert block["coding_model"] == "kimi"


@pytest.mark.asyncio
async def test_the_deployment_override_beats_the_callers_coding_model():
    from cowork.common.settings.app_settings import TurnQueueSettings

    settings = TurnQueueSettings(minds_base_url="https://x/v1", minds_coding_model="sonnet")
    block = await prod.mint_llm_block(
        org_id="o", user_id="u", correlation_id="c", settings=settings, coding_model="kimi",
    )
    assert block["coding_model"] == "sonnet"


@pytest.mark.parametrize(
    ("provider", "zdr", "expected"),
    [
        # Without ZDR the pod keeps the free model, whatever the caller picked.
        (Provider.MINDS_CLOUD, False, None),
        (Provider.ANTHROPIC, False, None),
        # ZDR blocks the free model: the caller's MindsHub coding model, else the first allowed one.
        (Provider.MINDS_CLOUD, True, "glm"),
        (Provider.ANTHROPIC, True, "kimi"),
    ],
)
def test_the_pod_keeps_the_free_model_unless_zdr_blocks_it(provider, zdr, expected):
    import json

    from cowork.common.settings.app_settings import MINDS_FREE_MODEL
    from cowork.common.settings.user_settings import UserSettings

    user_settings = UserSettings(
        coding_provider=provider,
        coding_model="glm" if provider is Provider.MINDS_CLOUD else "claude-haiku-4-5-20251001",
        minds_model_enabled=json.dumps({MINDS_FREE_MODEL: not zdr, "kimi": True, "glm": True}),
        minds_model_zdr_blocked=json.dumps([MINDS_FREE_MODEL] if zdr else []),
    )
    assert prod.turn_coding_model(user_settings) == expected
    assert prod.turn_coding_model(None) is None


@pytest.mark.parametrize(
    ("provider", "expected"),
    [(Provider.MINDS_CLOUD, "glm"), (Provider.ANTHROPIC, "kimi")],
)
def test_the_orgs_zdr_answer_covers_a_saved_list_that_predates_it(provider, expected):
    # ZDR was just turned on and the saved list still allows the free model.
    import json
    import time

    from cowork.common.settings.app_settings import MINDS_FREE_MODEL
    from cowork.common.settings.user_settings import UserSettings
    from cowork.services import mindshub_teams

    user_settings = UserSettings(
        coding_provider=provider,
        coding_model="glm" if provider is Provider.MINDS_CLOUD else "claude-haiku-4-5-20251001",
        minds_model_enabled=json.dumps({MINDS_FREE_MODEL: True, "kimi": True, "glm": True}),
        minds_model_zdr_blocked=json.dumps([]),
    )
    mindshub_teams._org_zdr_seen["org-zdr"] = (ZdrState.ON, time.monotonic())
    try:
        assert prod.turn_coding_model(user_settings, "org-zdr") == expected
        assert prod.turn_coding_model(user_settings, "org-other") is None
    finally:
        mindshub_teams._org_zdr_seen.pop("org-zdr", None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("zdr_blocked", "coding_model", "expected"),
    [
        # ZDR blocks the override: the caller's ZDR-allowed model, else the free model when ZDR allows it.
        (frozenset({"sonnet"}), "kimi", "kimi"),
        (frozenset({"sonnet"}), None, "mindshub_air"),
        # The override is allowed, or ZDR blocks other models only: the override still wins.
        (frozenset(), "kimi", "sonnet"),
        (frozenset({"mindshub_air"}), "kimi", "sonnet"),
    ],
)
async def test_the_deployment_override_yields_to_zdr(monkeypatch, zdr_blocked, coding_model, expected):
    from cowork.common.settings.app_settings import TurnQueueSettings

    monkeypatch.setattr(prod, "mint_turn_key_details", AsyncMock(
        return_value=MintedTurnKey(key="k", prefix="p", ttl_seconds=60),
    ))
    settings = TurnQueueSettings(minds_base_url="https://x/v1", minds_coding_model="sonnet")
    llm = await prod.mint_turn_llm(
        org_id="o", user_id="u", correlation_id="c", settings=settings,
        coding_model=coding_model, zdr_blocked=zdr_blocked,
    )
    assert llm.block["coding_model"] == expected


def test_a_stale_list_under_zdr_skips_a_resolved_free_model_and_a_blocked_override(caplog):
    # ZDR just turned on: the saved list still allows the free model, which the caller resolves onto.
    import time

    from cowork.common.settings.app_settings import MINDS_FREE_MODEL, TurnQueueSettings
    from cowork.common.settings.user_settings import UserSettings
    from cowork.services import mindshub_teams

    user_settings = UserSettings(
        coding_provider=Provider.MINDS_CLOUD, coding_model=MINDS_FREE_MODEL,
        minds_model_enabled=json.dumps({MINDS_FREE_MODEL: True, "kimi": True}),
        minds_model_zdr_blocked=json.dumps([]),
    )
    mindshub_teams._org_zdr_seen["org-zdr"] = (ZdrState.ON, time.monotonic())
    try:
        blocked = prod.turn_zdr_blocked(user_settings, "org-zdr")
        coding_model = prod.turn_coding_model(user_settings, "org-zdr", blocked)
    finally:
        mindshub_teams._org_zdr_seen.pop("org-zdr", None)
    assert coding_model == "kimi"
    settings = TurnQueueSettings(minds_base_url="https://x/v1", minds_coding_model=MINDS_FREE_MODEL)
    with caplog.at_level(logging.INFO, logger=prod.logger.name):
        block = prod._build_llm_block("k", settings, coding_model, blocked, org_id="org-zdr")
    assert block["coding_model"] == "kimi"
    assert "org-zdr" in caplog.text


def test_a_zdr_org_with_no_allowed_model_warns_and_mints_on_the_free_model(caplog):
    from cowork.common.settings.app_settings import MINDS_FREE_MODEL, TurnQueueSettings
    from cowork.common.settings.user_settings import UserSettings

    # Every listed model is blocked, so there is no ZDR-allowed pick.
    user_settings = UserSettings(
        coding_provider=Provider.ANTHROPIC, coding_model="claude-haiku-4-5-20251001",
        minds_model_enabled=json.dumps({MINDS_FREE_MODEL: True, "kimi": True}),
        minds_model_zdr_blocked=json.dumps([MINDS_FREE_MODEL, "kimi"]),
    )
    blocked = prod.turn_zdr_blocked(user_settings, "org-zdr")
    coding_model = prod.turn_coding_model(user_settings, "org-zdr", blocked)
    settings = TurnQueueSettings(minds_base_url="https://x/v1", minds_coding_model="")
    with caplog.at_level(logging.WARNING, logger=prod.logger.name):
        block = prod._build_llm_block("k", settings, coding_model, blocked, org_id="org-zdr")
    assert coding_model is None
    assert block["coding_model"] == MINDS_FREE_MODEL
    assert "no ZDR-allowed coding model for org org-zdr" in caplog.text


def test_turn_zdr_blocked_adds_the_free_model_when_the_orgs_zdr_is_on():
    import time

    from cowork.common.settings.app_settings import MINDS_FREE_MODEL
    from cowork.common.settings.user_settings import UserSettings
    from cowork.services import mindshub_teams

    user_settings = UserSettings(minds_model_zdr_blocked=json.dumps(["sonnet"]))
    assert prod.turn_zdr_blocked(None, "org-zdr") == frozenset()
    mindshub_teams._org_zdr_seen["org-zdr"] = (ZdrState.ON, time.monotonic())
    try:
        assert prod.turn_zdr_blocked(user_settings, "org-zdr") == {"sonnet", MINDS_FREE_MODEL}
        assert prod.turn_zdr_blocked(user_settings, "org-other") == {"sonnet"}
    finally:
        mindshub_teams._org_zdr_seen.pop("org-zdr", None)


@pytest.mark.asyncio
async def test_mint_llm_block_uses_base_url_override():
    """An explicit minds_base_url (per-PR / non-standard env) overrides the
    env-slug derivation, so the pod calls the right environment's inference."""
    from cowork.common.settings.app_settings import TurnQueueSettings

    settings = TurnQueueSettings(minds_base_url="https://api-pr-cowork-server-243.dev.mindshub.ai/v1")
    block = await prod.mint_llm_block(org_id="o", user_id="u", correlation_id="c", settings=settings)
    assert block["base_url"] == "https://api-pr-cowork-server-243.dev.mindshub.ai/v1"
    assert block["provider"] == "minds-cloud" and block["api_key"] == "mdb_turnkey"


@pytest.mark.asyncio
async def test_mint_llm_block_derives_base_url_when_override_empty():
    from cowork.common.settings.app_settings import TurnQueueSettings

    settings = TurnQueueSettings(minds_base_url="")
    block = await prod.mint_llm_block(org_id="o", user_id="u", correlation_id="c", settings=settings)
    assert "mindshub.ai" in block["base_url"] and block["base_url"].endswith("/v1")


class SilentRedis:
    """A worker that never answers: xread always times out empty."""

    def __init__(self, delay=0.02):
        self.added = []
        self.registered = []
        self.reads = 0
        self._delay = delay

    async def sadd(self, key, member):
        self.registered.append((key, member))
        return 1

    async def hset(self, key, mapping=None):
        return 1

    async def expire(self, key, seconds):
        return 1

    async def delete(self, *keys):
        return len(keys)

    async def exists(self, *keys):
        return 0

    async def xrevrange(self, key, count=None):
        return []

    def pipeline(self, transaction=True):
        return QueuedPipeline(self)

    async def xadd(self, stream, fields):
        self.added.append((stream, fields))
        return "1-0"

    async def xread(self, streams, count=None, block=None):
        self.reads += 1
        await asyncio.sleep(self._delay)
        return None


@pytest.mark.asyncio
async def test_unresponsive_worker_fails_the_turn_instead_of_spinning(monkeypatch):
    """With the worker down the reply loop used to `continue` forever: no
    terminal was ever yielded, so the caller's SSE response never ended. The
    loop must give up and yield the same classified turn_failed a pod failure
    yields."""
    fake = SilentRedis()
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    monkeypatch.setenv("COWORK_TURN_REPLY_IDLE_TIMEOUT_SECONDS", "0.01")

    items = await asyncio.wait_for(_drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id=None, user_id=None, input_text="hi",
        model="m",
        memory_writable=True,
    )), timeout=5)

    # Terminal yielded, so the generator (and the SSE response with it) ends,
    # and the caller persists a failure so a reload shows the error card.
    kind, data = items[-1]
    assert kind == "turn_failed"
    # Its own code, not the generic one (ENG-2126): nothing ran, so the card
    # has to say the turn never started rather than blame the agent.
    assert data["code"] == te.WORKER_UNRESPONSIVE_CODE
    assert data["error"] == prod.UNRESPONSIVE_WORKER_ERROR


@pytest.mark.asyncio
async def test_replies_refresh_the_idle_deadline(monkeypatch):
    """The bound is on silence, not on turn duration: a turn that keeps
    streaming must never be cut off by it."""

    class TrickleRedis(SilentRedis):
        """A live turn as the real client sees it: the blocking read times out
        empty between the replies that do arrive."""

        def __init__(self):
            super().__init__(delay=0.02)
            self._deltas_left = 9
            self._quiet = False

        async def xread(self, streams, count=None, block=None):
            self.reads += 1
            await asyncio.sleep(self._delay)
            if self.reads == 1:
                return [["scratchpad:reply:conv-1", [["1-0", _reply(
                    "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
                )]]]]
            self._quiet = not self._quiet
            if self._quiet:
                return None
            if self._deltas_left:
                self._deltas_left -= 1
                return [["scratchpad:reply:conv-1", [[f"{self.reads}-0",
                                                      _reply("turn_delta", {"text": "x"})]]]]
            return [["scratchpad:reply:conv-1", [[f"{self.reads}-0",
                                                  _reply("turn_completed", {})]]]]

    fake = TrickleRedis()
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    # Shorter than the whole turn (20 reads x 20ms = ~0.4s), several times
    # longer than any single quiet gap (~0.04s) — so this can only pass if each
    # reply pushes the deadline out, with enough slack for a loaded CI box.
    monkeypatch.setenv("COWORK_TURN_REPLY_IDLE_TIMEOUT_SECONDS", "0.15")

    items = await asyncio.wait_for(_drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id=None, user_id=None, input_text="hi",
        model="m",
        memory_writable=True,
    )), timeout=5)

    assert items[-1] == ("turn_completed", {})
    assert all(kind != "turn_failed" for kind, _ in items)


@pytest.mark.asyncio
async def test_the_controllers_liveness_replies_keep_a_quiet_turn_alive_and_reach_the_caller(monkeypatch):
    """scratchpad-controller relays a busy pod's heartbeat as a `worker_alive`
    progress reply, so a single step longer than the idle bound doesn't fail a
    live turn. Each one reaches the caller too, which turns it into the frame
    that keeps the UI's and the registry's idle bounds open."""

    class QuietStepRedis(SilentRedis):
        """A long tool step: nothing but liveness replies, then the answer.
        The blocking read times out empty between them, which is when the
        loop checks the idle bound."""

        def __init__(self):
            super().__init__(delay=0.02)
            self._alive_left = 12
            self._quiet = False

        async def xread(self, streams, count=None, block=None):
            self.reads += 1
            await asyncio.sleep(self._delay)
            if self.reads == 1:
                return [["scratchpad:reply:conv-1", [["1-0", _reply(
                    "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
                )]]]]
            self._quiet = not self._quiet
            if self._quiet:
                return None
            if self._alive_left:
                self._alive_left -= 1
                return [["scratchpad:reply:conv-1", [[f"{self.reads}-0",
                                                      _reply("progress", {"phase": "worker_alive"})]]]]
            return [["scratchpad:reply:conv-1", [[f"{self.reads}-0", _reply("turn_completed", {})]]]]

    fake = QuietStepRedis()
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    # The quiet step (~24 reads x 20ms, ~0.5s) runs well past the bound, and
    # each gap between liveness replies (~0.04s) is well inside it.
    monkeypatch.setenv("COWORK_TURN_REPLY_IDLE_TIMEOUT_SECONDS", "0.15")

    items = await asyncio.wait_for(_drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id=None, user_id=None, input_text="hi",
        model="m", memory_writable=True,
    ), include_policy=True), timeout=5)

    assert items == [
        ("progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}),
        *[("progress", {"phase": "worker_alive"})] * 12,
        ("turn_completed", {}),
    ]


@pytest.mark.asyncio
async def test_idle_bound_can_be_disabled(monkeypatch):
    """<= 0 keeps the old unbounded behavior for an operator who needs it."""
    fake = SilentRedis(delay=0.005)
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    monkeypatch.setenv("COWORK_TURN_REPLY_IDLE_TIMEOUT_SECONDS", "0")

    items = []

    async def consume():
        async for item in prod.stream_remote_replies(
                conversation_id="conv-1", org_id=None, user_id=None,
                input_text="hi", model="m", memory_writable=True):
            items.append(item)

    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(consume(), timeout=0.2)

    assert items == []  # no synthesized terminal — the loop just keeps waiting


def test_step_stream_events_tool_end_replays_args():
    from anton.core.llm.provider import StreamToolUseDelta, StreamToolUseEnd

    events = prod.step_stream_events(
        {"step": "tool_end", "id": "t1", "args": '{"code": "1+1"}'})
    assert isinstance(events[0], StreamToolUseDelta)
    assert events[0].json_delta == '{"code": "1+1"}'
    assert events[0].id == "t1"
    assert isinstance(events[1], StreamToolUseEnd)
    assert events[1].id == "t1"


def test_step_stream_events_tool_end_without_args_skips_delta():
    from anton.core.llm.provider import StreamToolUseEnd

    events = prod.step_stream_events({"step": "tool_end", "id": "t1"})
    assert len(events) == 1 and isinstance(events[0], StreamToolUseEnd)


def test_step_stream_events_round_end_carries_tool_call_truthiness():
    from anton.core.llm.provider import StreamComplete

    with_calls = prod.step_stream_events(
        {"step": "round_end", "had_tool_calls": True, "stop_reason": "tool_use"})
    assert len(with_calls) == 1 and isinstance(with_calls[0], StreamComplete)
    assert with_calls[0].response.tool_calls
    assert with_calls[0].response.stop_reason == "tool_use"

    without = prod.step_stream_events({"step": "round_end", "had_tool_calls": False})
    assert not without[0].response.tool_calls


def test_step_stream_events_unknown_step_yields_nothing():
    assert prod.step_stream_events({"step": "mystery"}) == []


def test_step_stream_events_turn_ended_carries_the_reason():
    from anton.core.llm.provider import StreamTurnEnded

    events = prod.step_stream_events({"step": "turn_ended", "ended_by": "round_cap"})
    assert events == [StreamTurnEnded(ended_by="round_cap")]
    assert prod.step_stream_events({"step": "turn_ended"}) == []


def test_step_stream_events_ask_user_becomes_a_question():
    from anton.core.llm.provider import StreamAskUser

    [event] = prod.step_stream_events({
        "step": "ask_user", "id": "ask:1", "prompt": "Which database?",
        "options": [{"value": "pg", "label": "postgres", "detail": "local"},
                    {"value": "my"}],
        "select": "many", "allow_custom": False, "timeout_s": 300,
    })
    assert isinstance(event, StreamAskUser)
    assert event.id == "ask:1"
    request = event.request
    assert request.prompt == "Which database?"
    assert request.kind == "choice"
    assert [(o.value, o.label, o.detail) for o in request.options] == [
        ("pg", "postgres", "local"), ("my", "my", "")]
    assert (request.select, request.allow_custom, request.timeout_s) == ("many", False, 300)


def test_step_stream_events_ask_user_defaults():
    [event] = prod.step_stream_events({"step": "ask_user", "id": "ask:1", "prompt": "Q",
                                       "options": [{"value": "a"}, {"value": "b"}],
                                       "timeout_s": "soon"})
    assert event.request.select == "one"
    assert event.request.allow_custom is True
    assert event.request.timeout_s is None


def test_step_stream_events_ask_user_answered_retires_the_question():
    from anton.core.llm.provider import StreamAskUserAnswered

    [event] = prod.step_stream_events({
        "step": "ask_user_answered", "id": "ask:1", "status": "answered",
        "values": ["pg"], "text": "", "answer_id": "a1",
    })
    assert isinstance(event, StreamAskUserAnswered)
    assert event.id == "ask:1"
    assert (event.answer.status, event.answer.values, event.answer.text) == ("answered", ("pg",), "")


def test_step_stream_events_rejection_is_not_rendered():
    assert prod.step_stream_events({"step": "ask_user_answer_rejected", "id": "ask:1",
                                    "answer_id": "a1", "reason": "invalid_option"}) == []


def test_step_stream_events_question_without_an_id_is_dropped():
    assert prod.step_stream_events({"step": "ask_user", "prompt": "Q", "options": []}) == []
    assert prod.step_stream_events({"step": "ask_user_answered", "status": "answered"}) == []


@pytest.mark.asyncio
async def test_turn_skill_reaches_the_caller(monkeypatch):
    """The kind filter is a whitelist: a kind missing from it is dropped
    silently, so a skill draft would vanish between the pod and the card."""
    draft = {"slug": "my-skill", "files": {"SKILL.md": "body"}}
    fake = FakeRedis(replies=[
        ("scratchpad:reply:conv-1", _reply("turn_skill", {"entries": [draft]})),
        ("scratchpad:reply:conv-1", _reply("turn_completed", {})),
    ])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    items = await _drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id=None, user_id=None, input_text="hi", model="m", memory_writable=True))
    assert items == [("turn_skill", {"entries": [draft]}), ("turn_completed", {})]


@pytest.mark.asyncio
async def test_turn_history_reaches_the_caller(monkeypatch):
    """The kind filter is a whitelist, so this is the one place a frame that
    already passed TurnReply validation can still be dropped — silently, with
    no log line. It needs its own test because the behavioural _produce_remote
    tests patch stream_remote_replies out and never exercise the filter."""
    rows = [
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "t1", "name": "scratchpad", "input": {"code": "1"}}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": "1"}]},
    ]
    fake = FakeRedis(replies=[
        ("scratchpad:reply:conv-1", _reply("turn_history", {"rows": rows})),
        ("scratchpad:reply:conv-1", _reply("turn_completed", {})),
    ])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    items = await _drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id=None, user_id=None, input_text="hi", model="m", memory_writable=True))
    assert items == [("turn_history", {"rows": rows}), ("turn_completed", {})]


@pytest.mark.asyncio
async def test_turn_compaction_reaches_the_caller(monkeypatch):
    """Dropped by the same whitelist, the summary never reaches the handler
    that saves it and every turn goes back to resending the whole conversation
    for the pod to summarize again — invisible to the behavioural tests,
    because the turn itself still succeeds."""
    payload = {"summary": "## Goal\nship it", "covered_through": 12}
    fake = FakeRedis(replies=[
        ("scratchpad:reply:conv-1", _reply("turn_compaction", payload)),
        ("scratchpad:reply:conv-1", _reply("turn_completed", {})),
    ])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    items = await _drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id=None, user_id=None, input_text="hi", model="m", memory_writable=True))
    assert items == [("turn_compaction", payload), ("turn_completed", {})]


@pytest.mark.asyncio
async def test_turn_memory_forget_reaches_the_caller(monkeypatch):
    """Dropped by the same whitelist, the pod's forget request never reaches
    the handler that removes the entries, while the pod already told the
    person the line goes when the turn ends."""
    payload = {"entries": [{"text": "Reply in Spanish", "scope": "global"}]}
    fake = FakeRedis(replies=[
        ("scratchpad:reply:conv-1", _reply("turn_memory_forget", payload)),
        ("scratchpad:reply:conv-1", _reply("turn_completed", {})),
    ])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    items = await _drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id=None, user_id=None, input_text="hi", model="m", memory_writable=True))
    assert items == [("turn_memory_forget", payload), ("turn_completed", {})]


@pytest.mark.asyncio
async def test_a_connector_draft_is_forwarded_and_the_turn_goes_on(monkeypatch):
    fake = FakeRedis(replies=[
        ("scratchpad:reply:conv-1", _reply("turn_connector", {"entries": [{"name": "crm"}]})),
        ("scratchpad:reply:conv-1", _reply("turn_completed", {})),
    ])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    items = await _drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id=None, user_id=None, input_text="hi", model="m", memory_writable=True))
    assert items == [("turn_connector", {"entries": [{"name": "crm"}]}), ("turn_completed", {})]


pytestmark = pytest.mark.usefixtures("granted_product_permissions")


@pytest.mark.parametrize("can_manage,resolved_mode", [(True, "persistent"), (True, "ephemeral"), (False, "ephemeral")])
async def test_workspace_authority_is_sent_and_acknowledged_before_turn_events(monkeypatch, can_manage, resolved_mode):
    async def allowed(scope, permission):
        return permission == "product.execute" or can_manage

    monkeypatch.setattr(prod.product_permissions, "has_product_permission", allowed)
    fake = FakeRedis([
        ("scratchpad:reply:conv-1", _reply("turn_delta", {"text": "answer"})),
        ("scratchpad:reply:conv-1", _reply("turn_completed", {})),
    ], workspace_mode=resolved_mode)
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    items = await _drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id=None, user_id=None, input_text="hi", model="m", memory_writable=True
    ), include_policy=True)
    job = json.loads(fake.added[0][1]["payload"])
    assert job["op"] == "anton_turn_v2"
    assert job["params"]["workspace_mode"] == ("persistent" if can_manage else "ephemeral")
    assert items == [
        ("progress", {"phase": "workspace_authorized", "workspace_mode": resolved_mode}),
        ("turn_delta", {"text": "answer"}),
        ("turn_completed", {}),
    ]


@pytest.mark.parametrize("reply", [
    ("error", {"error": "unsupported op 'anton_turn_v2'"}),
    ("turn_delta", {"text": "must not be shown"}),
    ("turn_connector", {"entries": [{"connector_id": "acme", "label": "Acme", "fields": []}]}),
    ("turn_completed", {}),
    ("turn_failed", {"code": "permission_unavailable", "error": "private authority detail"}),
])
async def test_worker_without_verified_storage_policy_fails_terminally(monkeypatch, reply):
    fake = FakeRedis([("scratchpad:reply:conv-1", _reply(*reply))], workspace_mode=None)
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    items = await _drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id=None, user_id=None, input_text="hi", model="m", memory_writable=True
    ), include_policy=True)
    assert len(items) == 1
    assert items[0][0] == "turn_failed"
    assert items[0][1]["code"] == "permission_unavailable"
    assert "private authority detail" not in items[0][1]["message"]


@pytest.mark.parametrize("resolved_mode", [None, True, "unknown", "persistent"])
async def test_worker_cannot_upgrade_or_malform_execution_only_policy(monkeypatch, resolved_mode):
    async def allowed(scope, permission):
        return permission == "product.execute"

    monkeypatch.setattr(prod.product_permissions, "has_product_permission", allowed)
    fake = FakeRedis([("scratchpad:reply:conv-1", _reply(
        "progress", {"phase": "workspace_authorized", "workspace_mode": resolved_mode}
    ))], workspace_mode=None)
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    items = await _drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id=None, user_id=None, input_text="hi", model="m", memory_writable=True
    ), include_policy=True)
    assert len(items) == 1
    assert items[0][0] == "turn_failed"
    assert items[0][1]["code"] == "permission_unavailable"


async def test_worker_cannot_change_an_acknowledged_mount_policy(monkeypatch):
    fake = FakeRedis([("scratchpad:reply:conv-1", _reply(
        "progress", {"phase": "workspace_authorized", "workspace_mode": "ephemeral"}
    ))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    items = await _drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id=None, user_id=None, input_text="hi", model="m", memory_writable=True
    ), include_policy=True)
    assert items[0] == ("progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"})
    assert items[1][0] == "turn_failed"
    assert items[1][1]["code"] == "permission_unavailable"


@pytest.mark.parametrize(("mount", "passed"), [("ro", "ro"), ("rw", "rw"), (None, None), ("other", None)])
async def test_the_acknowledgement_passes_on_the_artifacts_mount(monkeypatch, mount, passed):
    authorized = {"phase": "workspace_authorized", "workspace_mode": "persistent"}
    if mount is not None:
        authorized["artifacts_mount"] = mount
    fake = FakeRedis([
        ("scratchpad:reply:conv-1", _reply("progress", authorized)),
        ("scratchpad:reply:conv-1", _reply("turn_completed", {})),
    ], workspace_mode=None)
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    items = await _drain(prod.stream_remote_replies(
        memory_writable=True,
        conversation_id="conv-1", org_id=None, user_id=None, input_text="hi", model="m"
    ), include_policy=True)
    expected = {"phase": "workspace_authorized", "workspace_mode": "persistent"}
    if passed is not None:
        expected["artifacts_mount"] = passed
    assert items[0] == ("progress", expected)


async def test_artifact_authority_outage_stops_before_queue_side_effects(monkeypatch):
    from unittest.mock import Mock

    permissions = []

    async def allowed(scope, permission):
        permissions.append(permission)
        if permission == "artifact.manage":
            raise prod.product_permissions.ProductPermissionUnavailable()
        return True

    redis = Mock(side_effect=AssertionError("Authority outage must not reach Redis"))
    monkeypatch.setattr(prod.product_permissions, "has_product_permission", allowed)
    monkeypatch.setattr(prod, "get_redis", redis)
    with pytest.raises(prod.product_permissions.ProductPermissionUnavailable):
        await _drain(prod.stream_remote_replies(
            conversation_id="conv-1", org_id="org", user_id="user", input_text="run",
            memory_writable=True,
            model="m", llm=prod.TurnLlm(block={"api_key": "already-minted-key"}, turn_key_id=None, ttl_seconds=1200),
        ))
    assert permissions == ["product.execute", "artifact.manage"]
    redis.assert_not_called()


def _verified(connection_id, connector_id="postgres", name="events", version=3):
    return {"id": connection_id, "connector_id": connector_id, "name": name, "status": "verified",
            "credential_version": version}


def _echo(refs, **overrides):
    response = {
        "user_id": "u1", "organization_id": "o1", "turn_key_id": "mdb_prefix", "correlation_id": "r",
        "audience": "datasource-gateway", "purpose": "execute",
        "grants": [{"connection_id": c, "credential_version": v} for c, v in refs],
    }
    response.update(overrides)
    return response


@pytest.mark.asyncio
async def test_a_datasource_listing_auth_cannot_answer_logs_no_permission_unavailable(monkeypatch, caplog, owned_logger):
    """The turn runs without its databases, and no permission_unavailable is
    logged for an answer nobody got: the producer's own line says what was left out."""
    from cowork.services.product_permissions import permission_unavailable

    owned_logger("cowork.services.product_permissions", level=logging.WARNING)
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    monkeypatch.setenv("COWORK_TURN_DATASOURCE_ENABLED", "true")
    monkeypatch.setattr(prod, "mint_turn_key_details", AsyncMock(
        return_value=MintedTurnKey(key="mdb_prefix.secret", prefix="mdb_prefix", ttl_seconds=1200)))
    monkeypatch.setattr(prod, "list_verified_datasource_connections", AsyncMock(
        side_effect=permission_unavailable(route=DATASOURCE_CONNECTIONS_ROUTE, cause=httpx.ReadTimeout("slow"))))

    items = await _drain(prod.stream_remote_replies(
        memory_writable=True,
        conversation_id="conv-1", org_id="o1", user_id="u1", input_text="hi", model="m",
    ))

    assert [kind for kind, _ in items] == ["turn_completed"]
    assert "datasource" not in json.loads(fake.added[0][1]["payload"])["params"]
    assert not [
        r for r in caplog.records
        if r.name == "cowork.services.product_permissions" and getattr(r, "event", None) == "permission_unavailable"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("listing", "grants", "route", "reason"),
    [
        (["not an object"], None, DATASOURCE_CONNECTIONS_ROUTE, "listing carries a connection that is not an object"),
        ([_verified(7)], _echo([(7, 3)], turn_key_id="other"), DATASOURCE_GRANTS_ROUTE,
         "grant response binding does not match this turn"),
    ],
    ids=["listing", "grant-answer"],
)
async def test_a_refused_datasource_grant_logs_its_route_and_reason(
    monkeypatch, caplog, owned_logger, listing, grants, route, reason
):
    """The line the console prints for a grant check that fails the turn, not only the 503."""
    logged = owned_logger("cowork.services.product_permissions", level=logging.WARNING)
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    monkeypatch.setenv("COWORK_TURN_DATASOURCE_ENABLED", "true")
    monkeypatch.setattr(prod, "mint_turn_key_details", AsyncMock(
        return_value=MintedTurnKey(key="mdb_prefix.secret", prefix="mdb_prefix", ttl_seconds=1200)))
    monkeypatch.setattr(prod, "list_verified_datasource_connections", AsyncMock(return_value=listing))
    monkeypatch.setattr(prod, "register_datasource_grants", AsyncMock(return_value=grants))

    items = await _drain(prod.stream_remote_replies(
        memory_writable=True,
        conversation_id="conv-1", org_id="o1", user_id="u1", input_text="hi", model="m",
    ))

    assert [(kind, data["code"]) for kind, data in items] == [("turn_failed", "permission_unavailable")]
    [record] = [
        r for r in caplog.records
        if r.name == "cowork.services.product_permissions" and getattr(r, "event", None) == "permission_unavailable"
    ]
    assert (record.route, record.reason) == (route, reason)
    line = json.loads(logged.output().strip())
    assert (line["event"], line["route"], line["reason"]) == ("permission_unavailable", route, reason)
    assert "mdb_prefix.secret" not in logged.output()


@pytest.mark.asyncio
async def test_a_hosted_turn_registers_grants_against_the_gate_minted_key(monkeypatch):
    """The path a hosted org runs: the routing gate minted the turn key and hands
    its prefix through; the producer registers grants against that key and mints
    no second one."""
    from cowork.common.settings.app_settings import TurnQueueSettings

    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setenv("COWORK_TURN_DATASOURCE_ENABLED", "true")
    assert TurnQueueSettings().datasource_enabled is True
    for name in ("mint_turn_key", "mint_turn_key_details", "mint_llm_block", "mint_turn_llm"):
        monkeypatch.setattr(prod, name, AsyncMock(side_effect=AssertionError(f"{name} minted a second key")))
    monkeypatch.setattr(prod, "list_verified_datasource_connections", AsyncMock(return_value=[_verified(7)]))
    register = AsyncMock(return_value=_echo([(7, 3)], turn_key_id="mdb_gate"))
    monkeypatch.setattr(prod, "register_datasource_grants", register)
    block = {"provider": "minds-cloud", "api_key": "mdb_gate.secret", "base_url": "https://minds.internal/v1"}

    await _drain(prod.stream_remote_replies(
        memory_writable=True,
        conversation_id="conv-1", org_id="o1", user_id="u1", input_text="hi", model="m",
        correlation_id="r", llm=prod.TurnLlm(block=block, turn_key_id="mdb_gate", ttl_seconds=1200),
    ))

    assert register.await_args.kwargs["turn_key_id"] == "mdb_gate"
    assert register.await_args.kwargs["correlation_id"] == "r"
    params = json.loads(fake.added[0][1]["payload"])["params"]
    assert params["llm"] == block
    assert params["datasource"] == {"protocol_version": 1, "connections": [{"connection_id": 7, "credential_version": 3}]}


@pytest.mark.asyncio
async def test_a_listing_auth_cannot_answer_costs_the_turn_its_databases_not_the_turn(monkeypatch):
    """Auth being unreachable must not fail the turn. With the flag on every
    hosted turn goes through this call, including the ones that never mention
    a database, so a raise here took the whole deployment down with it."""
    from cowork.services.product_permissions import ProductPermissionUnavailable

    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setenv("COWORK_TURN_DATASOURCE_ENABLED", "true")
    monkeypatch.setattr(
        prod, "list_verified_datasource_connections",
        AsyncMock(side_effect=ProductPermissionUnavailable()),
    )
    monkeypatch.setattr(prod, "register_datasource_grants", AsyncMock(side_effect=AssertionError("registered")))
    # The module logger rather than caplog: this suite's caplog capture is
    # order dependent, and the point of the branch is that it keeps the cause.
    warnings: list[tuple] = []
    monkeypatch.setattr(prod.logger, "warning", lambda *a, **k: warnings.append((a, k)))
    block = {"provider": "minds-cloud", "api_key": "mdb_gate.secret", "base_url": "https://minds.internal/v1"}

    await _drain(prod.stream_remote_replies(
        memory_writable=True,
        conversation_id="conv-1", org_id="o1", user_id="u1", input_text="hi", model="m",
        correlation_id="r", llm=prod.TurnLlm(block=block, turn_key_id="mdb_gate", ttl_seconds=1200),
    ))

    params = json.loads(fake.added[0][1]["payload"])["params"]
    assert "datasource" not in params
    assert params["llm"] == block
    omitted = [(a, k) for a, k in warnings if "datasource" in str(a[0])]
    assert omitted and omitted[-1][1].get("exc_info") is True


@pytest.mark.asyncio
async def test_with_the_flag_off_nothing_datasource_related_runs_or_is_queued(monkeypatch):
    """The rollout's old behaviour, pinned: no listing, no registration, no block."""
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    monkeypatch.delenv("COWORK_TURN_DATASOURCE_ENABLED", raising=False)
    listing = AsyncMock(side_effect=AssertionError("listed with the flag off"))
    monkeypatch.setattr(prod, "list_verified_datasource_connections", listing)
    monkeypatch.setattr(prod, "register_datasource_grants", AsyncMock(side_effect=AssertionError("registered")))

    await _drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id="o1", user_id="u1", input_text="hi", model="m", memory_writable=True,
    ))

    params = json.loads(fake.added[0][1]["payload"])["params"]
    assert "datasource" not in params
    listing.assert_not_awaited()


async def _queued_datasource(monkeypatch, listing, *, labels: bool) -> dict | None:
    """The datasource block a hosted turn queues for ``listing``, through the real producer and queue check."""
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setenv("COWORK_TURN_DATASOURCE_ENABLED", "true")
    monkeypatch.setenv("COWORK_TURN_DATASOURCE_LABELS_ENABLED", "true" if labels else "false")
    monkeypatch.setattr(prod, "list_active_connections", AsyncMock(return_value=[]))
    monkeypatch.setattr(prod, "list_verified_datasource_connections", AsyncMock(return_value=listing))
    refs = [(c["id"], c["credential_version"]) for c in listing]
    monkeypatch.setattr(prod, "register_datasource_grants", AsyncMock(return_value=_echo(refs, turn_key_id="mdb_gate")))
    block = {"provider": "minds-cloud", "api_key": "mdb_gate.secret", "base_url": "https://minds.internal/v1"}
    await _drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id="o1", user_id="u1", input_text="hi", model="m",
        memory_writable=True,
        correlation_id="r", llm=prod.TurnLlm(block=block, turn_key_id="mdb_gate", ttl_seconds=1200),
    ))
    return json.loads(fake.added[0][1]["payload"])["params"].get("datasource")


@pytest.mark.asyncio
async def test_with_labels_off_the_queued_block_is_ids_and_versions_only(monkeypatch):
    queued = await _queued_datasource(monkeypatch, [_verified(93, "postgres", "qadb", version=2)], labels=False)
    assert queued == {"protocol_version": 1, "connections": [{"connection_id": 93, "credential_version": 2}]}


@pytest.mark.asyncio
async def test_with_labels_on_each_connection_carries_its_label_and_engine(monkeypatch):
    listing = [_verified(93, "postgres", "qadb", version=2), _verified(80, "mysql", "données", version=1)]
    queued = await _queued_datasource(monkeypatch, listing, labels=True)
    assert queued == {"protocol_version": 1, "connections": [
        {"connection_id": 93, "credential_version": 2, "label": "qadb", "engine": "postgres"},
        {"connection_id": 80, "credential_version": 1, "label": "données", "engine": "mysql"},
    ]}


@pytest.mark.asyncio
async def test_a_label_or_engine_the_queue_would_refuse_is_left_out_and_the_turn_still_queues(monkeypatch):
    """Auth caps names at 128 characters today; a listing that ever sends a
    longer one, or an odd connector id, loses that key rather than the turn."""
    listing = [_verified(93, "postgres", "x" * 129, version=2), _verified(80, "Postgres-X", "ops", version=1)]
    queued = await _queued_datasource(monkeypatch, listing, labels=True)
    assert queued == {"protocol_version": 1, "connections": [
        {"connection_id": 93, "credential_version": 2, "engine": "postgres"},
        {"connection_id": 80, "credential_version": 1, "label": "ops"},
    ]}


@pytest.mark.asyncio
async def test_a_label_the_queue_accepts_is_sent_as_the_user_typed_it(monkeypatch):
    """Cleaning for the prompt is anton's, which drops or fixes these itself."""
    names = ["\u200b", "ops\n- 99", "qa\u00a0db"]
    listing = [_verified(90 + i, "postgres", name, version=1) for i, name in enumerate(names)]
    queued = await _queued_datasource(monkeypatch, listing, labels=True)
    assert [ref["label"] for ref in queued["connections"]] == names


@pytest.mark.asyncio
async def test_with_labels_on_a_grant_mismatch_still_refuses(monkeypatch):
    from cowork.common.settings.app_settings import TurnQueueSettings
    from cowork.services.product_permissions import ProductPermissionUnavailable

    monkeypatch.setattr(prod, "list_verified_datasource_connections", AsyncMock(return_value=[_verified(7)]))
    monkeypatch.setattr(prod, "register_datasource_grants", AsyncMock(return_value=_echo([(7, 4)])))
    settings = TurnQueueSettings(
        datasource_enabled=True, datasource_labels_enabled=True,
        datasource_producer_key_id="producer-v1", datasource_producer_key="producer-secret",
    )
    with pytest.raises(ProductPermissionUnavailable):
        await prod._mint_datasource_block(
            org_id="o1", user_id="u1", correlation_id="r", turn_key_id="mdb_prefix", disabled=None, settings=settings
        )


def test_disabled_connections_are_matched_on_the_connector_id_auth_emits():
    """A conversation's disabled entries carry `engine`; auth's `connector_id` is
    the same value (`postgres`, `mysql`), and the join is exact."""
    connections = [_verified(7, "postgres", "events"), _verified(8, "mysql", "orders", version=1)]
    refs = prod._datasource_connection_refs(connections, [{"engine": "postgres", "name": "events"}])
    assert refs == [{"connection_id": 8, "credential_version": 1}]
    untouched = prod._datasource_connection_refs(connections, [{"engine": "postgresql", "name": "events"}])
    assert [ref["connection_id"] for ref in untouched] == [7, 8]


def test_the_connection_cap_applies_to_the_grant_set_not_the_listing():
    """Auth caps what is registered; a user over the cap only through connections
    this conversation disabled is still served."""
    from cowork.services.product_permissions import ProductPermissionUnavailable

    listing = [_verified(i, name=f"c{i}", version=1) for i in range(1, 102)]
    refs = prod._datasource_connection_refs(listing, [{"engine": "postgres", "name": "c1"}])
    assert len(refs) == 100
    with pytest.raises(ProductPermissionUnavailable):
        prod._datasource_connection_refs(listing, None)


@pytest.mark.asyncio
async def test_a_refused_grant_names_the_failed_check_and_never_a_secret(monkeypatch):
    """Carried on the exception for the place that answers it to log
    (product_permissions.report_permission_unavailable)."""
    from cowork.common.settings.app_settings import TurnQueueSettings
    from cowork.services.product_permissions import ProductPermissionUnavailable

    monkeypatch.setattr(prod, "list_verified_datasource_connections", AsyncMock(return_value=[_verified(7)]))
    monkeypatch.setattr(prod, "register_datasource_grants", AsyncMock(return_value=_echo([(7, 3)], turn_key_id="mdb_other")))
    settings = TurnQueueSettings(
        datasource_enabled=True, datasource_producer_key_id="producer-v1", datasource_producer_key="producer-secret"
    )
    with pytest.raises(ProductPermissionUnavailable) as raised:
        await prod._mint_datasource_block(
            org_id="o1", user_id="u1", correlation_id="r", turn_key_id="mdb_prefix", disabled=None, settings=settings
        )
    cause = raised.value.auth_cause
    assert "binding" in cause.reason and cause.route == DATASOURCE_GRANTS_ROUTE
    assert "producer-secret" not in repr(cause) and "mdb_" not in repr(cause)


@pytest.mark.asyncio
async def test_a_datasource_dispatch_without_a_turn_key_prefix_fails_before_any_auth_call(monkeypatch):
    """A pre-minted llm block without a prefix while the flag is on is a producer
    misconfiguration; it fails loudly and never reaches auth."""
    from cowork.common.settings.app_settings import TurnQueueSettings
    from cowork.services.product_permissions import ProductPermissionUnavailable

    monkeypatch.setattr(
        prod, "list_verified_datasource_connections", AsyncMock(side_effect=AssertionError("listed without a turn key"))
    )
    settings = TurnQueueSettings(
        datasource_enabled=True, datasource_producer_key_id="producer-v1", datasource_producer_key="producer-secret"
    )
    with pytest.raises(ProductPermissionUnavailable):
        await prod._mint_datasource_block(
            org_id="o1", user_id="u1", correlation_id="r", turn_key_id=None, disabled=None, settings=settings
        )


@pytest.mark.asyncio
async def test_the_grant_binding_compares_identifiers_in_canonical_form(monkeypatch):
    """Auth serialises the echoed ids through UUID fields, lowercase and hyphenated;
    our own spelling must not fail the compare."""
    from cowork.common.settings.app_settings import TurnQueueSettings

    org_id = "0F3C2B9A-8D7E-4F6A-9B5C-1D2E3F4A5B6C"
    user_id = "1A2B3C4D-5E6F-4A7B-8C9D-0E1F2A3B4C5D"
    monkeypatch.setattr(
        prod,
        "list_verified_datasource_connections",
        AsyncMock(return_value=[{"id": 7, "connector_id": "postgres", "name": "events", "status": "verified",
                                 "credential_version": 3}]),
    )
    monkeypatch.setattr(
        prod,
        "register_datasource_grants",
        AsyncMock(return_value={
            "user_id": user_id.lower(),
            "organization_id": org_id.lower(),
            "turn_key_id": "mdb_prefix",
            "correlation_id": "r",
            "audience": "datasource-gateway",
            "purpose": "execute",
            "grants": [{"connection_id": 7, "credential_version": 3}],
        }),
    )
    settings = TurnQueueSettings(
        datasource_enabled=True, datasource_producer_key_id="producer-v1", datasource_producer_key="producer-secret"
    )
    block = await prod._mint_datasource_block(
        org_id=org_id, user_id=user_id, correlation_id="r", turn_key_id="mdb_prefix", disabled=None, settings=settings
    )
    assert block == {"protocol_version": 1, "connections": [{"connection_id": 7, "credential_version": 3}]}


@pytest.mark.asyncio
@pytest.mark.parametrize("interactive", [True, False])
async def test_interactive_reaches_the_job_params(monkeypatch, interactive):
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    await _drain(prod.stream_remote_replies(conversation_id="conv-1", org_id=None, user_id=None,
                                            input_text="hi", model="m", memory_writable=True, interactive=interactive))
    job = json.loads(fake.added[0][1]["payload"])
    assert job["params"]["interactive"] is interactive


@pytest.mark.asyncio
async def test_interactive_defaults_to_false(monkeypatch):
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    await _drain(prod.stream_remote_replies(conversation_id="conv-1", org_id=None, user_id=None,
                                            input_text="hi", model="m", memory_writable=True))
    assert json.loads(fake.added[0][1]["payload"])["params"]["interactive"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_messages", [True, False])
async def test_tool_messages_reaches_the_job_params(monkeypatch, tool_messages):
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    await _drain(prod.stream_remote_replies(conversation_id="conv-1", org_id=None, user_id=None,
                                            input_text="hi", model="m", memory_writable=True,
                                            tool_messages=tool_messages))
    job = json.loads(fake.added[0][1]["payload"])
    assert job["params"]["tool_messages"] is tool_messages


@pytest.mark.asyncio
async def test_tool_messages_defaults_to_false(monkeypatch):
    """Channel turns (turnqueue/remote_turn.py) never pass it: a bot cannot
    render a tool's message, so the tool hands the content to the agent."""
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    await _drain(prod.stream_remote_replies(conversation_id="conv-1", org_id=None, user_id=None,
                                            input_text="hi", model="m", memory_writable=True))
    assert json.loads(fake.added[0][1]["payload"])["params"]["tool_messages"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("memory_writable", [True, False])
async def test_memory_writable_reaches_the_job_params(monkeypatch, memory_writable):
    """Every remote turn's job says whether this server applies the memory
    changes its pod sends (tests/test_turn_memory_writable.py pins what each
    caller passes), so the pod's memory tools answer read-only when not."""
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    await _drain(prod.stream_remote_replies(conversation_id="conv-1", org_id=None, user_id=None,
                                            input_text="hi", model="m", memory_writable=memory_writable))
    assert json.loads(fake.added[0][1]["payload"])["params"]["memory_writable"] is memory_writable


def test_memory_writable_is_required():
    """No default for a caller to fall into: a wrong False makes the pod
    refuse a save this server would apply, and a wrong True makes it report
    one that is dropped, so every caller says which."""
    with pytest.raises(TypeError, match="memory_writable"):
        prod.stream_remote_replies(conversation_id="conv-1", org_id=None, user_id=None,
                                   input_text="hi", model="m")


@pytest.mark.asyncio
@pytest.mark.parametrize("ui_locale", ["es", "pt-BR"])
async def test_ui_locale_reaches_the_job_params(monkeypatch, ui_locale):
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    await _drain(prod.stream_remote_replies(conversation_id="conv-1", org_id=None, user_id=None,
                                            input_text="hi", model="m", memory_writable=True,
                                            ui_locale=ui_locale))
    assert json.loads(fake.added[0][1]["payload"])["params"]["ui_locale"] == ui_locale


@pytest.mark.asyncio
async def test_no_ui_locale_leaves_the_job_params_without_the_key(monkeypatch):
    """Channel and scheduled turns have no request, so no locale."""
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    await _drain(prod.stream_remote_replies(conversation_id="conv-1", org_id=None, user_id=None,
                                            input_text="hi", model="m", memory_writable=True))
    assert "ui_locale" not in json.loads(fake.added[0][1]["payload"])["params"]


_REPLY_STREAM = "scratchpad:reply:conv-1"
_AUTHORIZED = ("progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"})


def _foreign_reply(kind):
    """A reply to an earlier turn of the same conversation."""
    return {"payload": json.dumps({"correlation_id": "an-earlier-turn", "kind": kind, "data": {}})}


async def _controller_redis(monkeypatch, *, earlier, answer, before_each_read=None):
    """A real stream store holding `earlier` replies, whose job XADD has the
    controller answer this turn ("r") with `answer`. Records each XREAD's
    start ids, with the block cut short so a quiet read returns quickly."""
    import fakeredis.aioredis

    client = fakeredis.aioredis.FakeRedis(decode_responses=True)
    for fields in earlier:
        await client.xadd(_REPLY_STREAM, fields)
    xadd, xread = client.xadd, client.xread

    async def answering_xadd(name, fields, *args, **kwargs):
        entry_id = await xadd(name, fields, *args, **kwargs)
        if name == "scratchpad:requests:conv-1":
            for kind, data in answer:
                await xadd(_REPLY_STREAM, _reply(kind, data))
        return entry_id

    reads = []

    async def recorded_xread(streams, count=None, block=None):
        reads.append(dict(streams))
        if before_each_read is not None:
            await before_each_read(xadd)
        return await xread(streams, count=count, block=20)

    monkeypatch.setattr(client, "xadd", answering_xadd)
    monkeypatch.setattr(client, "xread", recorded_xread)
    monkeypatch.setattr(prod, "get_redis", lambda: client)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    return client, reads


@pytest.mark.asyncio
async def test_a_turn_reads_only_the_replies_written_after_its_job(monkeypatch):
    """The reply stream keeps a conversation's earlier turns' replies for an
    hour. A turn starts reading after the newest one, so it neither re-reads
    them nor fails on a kind this build does not know."""
    client, reads = await _controller_redis(
        monkeypatch,
        earlier=[_foreign_reply("turn_delta"), _foreign_reply("turn_future"), _foreign_reply("turn_completed")],
        answer=[_AUTHORIZED, ("turn_delta", {"text": "hi"}), ("turn_completed", {})],
    )
    (newest_earlier_id, _fields), = await client.xrevrange(_REPLY_STREAM, count=1)

    items = await asyncio.wait_for(_drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id=None, user_id=None, input_text="hi", model="m", memory_writable=True,
    ), include_policy=True), timeout=5)

    assert items == [_AUTHORIZED, ("turn_delta", {"text": "hi"}), ("turn_completed", {})]
    assert reads[0] == {_REPLY_STREAM: newest_earlier_id}


@pytest.mark.asyncio
async def test_a_conversations_first_turn_reads_its_reply_stream_from_the_start(monkeypatch):
    _client, reads = await _controller_redis(
        monkeypatch, earlier=[], answer=[_AUTHORIZED, ("turn_completed", {})],
    )

    items = await asyncio.wait_for(_drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id=None, user_id=None, input_text="hi", model="m", memory_writable=True,
    )), timeout=5)

    assert items == [("turn_completed", {})]
    assert reads[0] == {_REPLY_STREAM: "0-0"}


@pytest.mark.asyncio
async def test_an_earlier_turns_late_replies_are_skipped_and_keep_no_turn_alive(monkeypatch):
    """A previous turn still finishing can write after this turn's start id.
    Its replies are skipped by correlation id and are not this turn's
    progress: once they stop, the first quiet read past the idle bound,
    counted from this turn's start, ends the turn."""
    monkeypatch.setenv("COWORK_TURN_REPLY_IDLE_TIMEOUT_SECONDS", "0.3")
    late_replies = 8

    async def an_earlier_turn_writes(xadd):
        nonlocal late_replies
        if late_replies:
            late_replies -= 1
            await asyncio.sleep(0.05)
            await xadd(_REPLY_STREAM, _foreign_reply("turn_delta"))

    _client, reads = await _controller_redis(
        monkeypatch, earlier=[_foreign_reply("turn_delta")], answer=[],
        before_each_read=an_earlier_turn_writes,
    )

    items = await asyncio.wait_for(_drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id=None, user_id=None, input_text="hi", model="m", memory_writable=True,
    )), timeout=5)

    (kind, data), = items
    assert kind == "turn_failed"
    assert data["error"] == prod.UNRESPONSIVE_WORKER_ERROR
    # Eight reads each returned a late reply, and the first quiet one ended it.
    assert len(reads) == 9


@pytest.mark.asyncio
async def test_an_earlier_turns_reply_of_an_unknown_kind_after_the_start_id_is_skipped(monkeypatch):
    """An earlier turn still finishing after Stop can write a kind this build
    does not know after this turn's start id. It is another turn's reply, so
    it is skipped before its kind is validated, and this turn completes."""
    replied = False

    async def an_earlier_turn_then_this_one_replies(xadd):
        nonlocal replied
        if not replied:
            replied = True
            await xadd(_REPLY_STREAM, _foreign_reply("turn_future"))
            for kind, data in (_AUTHORIZED, ("turn_completed", {})):
                await xadd(_REPLY_STREAM, _reply(kind, data))

    _client, _reads = await _controller_redis(
        monkeypatch, earlier=[], answer=[], before_each_read=an_earlier_turn_then_this_one_replies,
    )

    items = await asyncio.wait_for(_drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id=None, user_id=None, input_text="hi", model="m", memory_writable=True,
    )), timeout=5)

    assert items == [("turn_completed", {})]


@pytest.mark.asyncio
async def test_this_turns_own_reply_of_an_unknown_kind_still_fails_it(monkeypatch):
    """Only another turn's reply is skipped unread. A kind this build does not
    know on this turn's own reply means the controller and this build
    disagree, and it fails the turn rather than being ignored."""
    from pydantic import ValidationError

    await _controller_redis(monkeypatch, earlier=[], answer=[_AUTHORIZED, ("turn_future", {})])

    with pytest.raises(ValidationError, match="kind"):
        await asyncio.wait_for(_drain(prod.stream_remote_replies(
            conversation_id="conv-1", org_id=None, user_id=None, input_text="hi", model="m", memory_writable=True,
        )), timeout=5)


async def _connector_drafts_param(monkeypatch, *, enabled, org_id="org-1", user_id="user-1",
                                  tenancy="org", **kwargs):
    """The job's `connector_drafts` param, or None when the job leaves it out."""
    from cowork.common.settings import user_settings
    from cowork.common.settings.app_settings import get_app_settings

    monkeypatch.setenv("COWORK_TENANCY_MODE", tenancy)
    monkeypatch.setenv("COWORK_TURN_CONNECTOR_DRAFTS_ENABLED", "true" if enabled else "false")
    get_app_settings.cache_clear()
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    monkeypatch.setattr(prod, "_mint_oauth_block", AsyncMock(return_value=None))
    monkeypatch.setattr(user_settings, "get_user_settings",
                        lambda scope: SimpleNamespace(limits_enabled=False, resolved_planning_model="m", hub_workspace_id=""))
    try:
        await _drain(prod.stream_remote_replies(
            memory_writable=True,
            conversation_id="conv-1", org_id=org_id, user_id=user_id, input_text="hi", model="m", **kwargs,
        ))
    finally:
        get_app_settings.cache_clear()
    return json.loads(fake.added[0][1]["payload"])["params"].get("connector_drafts")


async def test_connector_drafts_reach_a_members_org_turn_with_the_setting_on(monkeypatch):
    assert await _connector_drafts_param(monkeypatch, enabled=True, connector_drafts=True) is True


@pytest.mark.parametrize("case", ["setting off", "no user", "local tenancy", "caller did not ask"])
async def test_connector_drafts_stay_off_otherwise(monkeypatch, case):
    kwargs = {"enabled": True, "connector_drafts": True}
    if case == "setting off":
        kwargs["enabled"] = False
    elif case == "no user":
        kwargs["user_id"] = None
    elif case == "local tenancy":
        # A user and an org id, but local tenancy without trusted identity
        # headers is not org mode.
        kwargs["tenancy"] = "local"
        monkeypatch.delenv("COWORK_TRUST_IDENTITY_HEADERS", raising=False)
    else:
        kwargs.pop("connector_drafts")
    assert await _connector_drafts_param(monkeypatch, **kwargs) is None


async def test_a_turn_connector_reply_is_passed_on(monkeypatch):
    """The reply kind is accepted and relayed, so a draft does not fail the turn."""
    reply = json.loads((Path(__file__).parents[1] / "fixtures" / "turn_connector_reply.json").read_text())
    fake = FakeRedis(replies=[
        ("scratchpad:reply:conv-1", _reply(reply["kind"], reply["data"])),
        ("scratchpad:reply:conv-1", _reply("turn_completed", {})),
    ])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    out = await _drain(prod.stream_remote_replies(memory_writable=True, conversation_id="conv-1", org_id=None, user_id=None,
                                                  input_text="hi", model="m"))
    assert ("turn_connector", reply["data"]) in out
    assert out[-1][0] == "turn_completed"


@pytest.mark.asyncio
async def test_the_users_image_model_reaches_the_pod_and_an_upstream_pick_is_kept(monkeypatch):
    """Anton reads `llm["image_model"]` on a cloud turn; the producer adds the user's resolved pick."""
    from cowork.common.settings import user_settings

    def replying_redis() -> FakeRedis:
        # FakeRedis pops the replies it serves, so each turn gets its own: a turn
        # that finds none waits out reply_idle_timeout_seconds.
        fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
        monkeypatch.setattr(prod, "get_redis", lambda: fake)
        return fake

    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    mint = AsyncMock(return_value="mdb_turnkey")
    monkeypatch.setattr(prod, "mint_turn_key", mint)
    monkeypatch.setattr(prod, "mint_turn_key_details", turn_key_details_from(mint))
    monkeypatch.setattr(
        user_settings.UserSettings,
        "image_model_for_agent",
        property(lambda self: "gpt-image-2.6-sunburst"),
    )

    fake = replying_redis()
    await asyncio.wait_for(_drain(prod.stream_remote_replies(
        memory_writable=True,
        conversation_id="conv-1", org_id="o1", user_id="u1", input_text="hi", model="mindshub_air",
    )), timeout=5)
    assert json.loads(fake.added[0][1]["payload"])["params"]["llm"]["image_model"] == "gpt-image-2.6-sunburst"

    fake = replying_redis()
    block = {"provider": "minds-cloud", "api_key": "k", "base_url": "https://minds.internal/v1", "image_model": "x"}
    await asyncio.wait_for(_drain(prod.stream_remote_replies(
        memory_writable=True,
        conversation_id="conv-1", org_id="o1", user_id="u1", input_text="hi", model="m",
        correlation_id="r", llm=prod.TurnLlm(block=block, turn_key_id=None, ttl_seconds=1200),
    )), timeout=5)
    assert json.loads(fake.added[0][1]["payload"])["params"]["llm"]["image_model"] == "x"


@pytest.mark.asyncio
async def test_no_image_model_reaches_the_pod_before_mindshub_lists_one(monkeypatch):
    """image_model_for_agent is None until the cached catalog lists an image model
    (MindsHub can publish them after this release), and then the block has none."""
    from cowork.common.settings import user_settings

    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    mint = AsyncMock(return_value="mdb_turnkey")
    monkeypatch.setattr(prod, "mint_turn_key", mint)
    monkeypatch.setattr(prod, "mint_turn_key_details", turn_key_details_from(mint))
    monkeypatch.setattr(user_settings.UserSettings, "image_model_for_agent", property(lambda self: None))

    await asyncio.wait_for(_drain(prod.stream_remote_replies(
        memory_writable=True,
        conversation_id="conv-1", org_id="o1", user_id="u1", input_text="hi", model="mindshub_air",
    )), timeout=5)

    assert "image_model" not in json.loads(fake.added[0][1]["payload"])["params"]["llm"]


ROUTER = "https://app.example.test/browser"


@pytest.fixture
def browser_router(monkeypatch, org_deployment):
    """A web deployment with the browser router, and a person whose browser is
    on. ``scoped`` records each _scope call with how many jobs were queued
    when it was made; ``refuse`` makes the next one fail."""
    from cowork.common.settings import user_settings
    from cowork.common.settings.app_settings import get_app_settings
    from cowork.services import browser, mindshub_zdr

    async def _zdr_off(**kwargs):
        return False

    monkeypatch.setattr(mindshub_zdr, "browser_zdr_on", _zdr_off)

    monkeypatch.setenv("COWORK_BROWSER_ROUTER_URL", ROUTER)
    get_app_settings.cache_clear()
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    monkeypatch.setattr(prod, "_mint_oauth_block", AsyncMock(return_value=None))
    # On MindsHub with Jev on: the browser has a decisions model.
    settings = SimpleNamespace(
        limits_enabled=False, browser_enabled=True, resolved_planning_model="m", hub_workspace_id="",
        resolved_planning_provider=user_settings.Provider.MINDS_CLOUD, jev_decisions_enabled=True,
        decision_model_url="", decision_model_api_key=None,
    )
    monkeypatch.setattr(user_settings, "get_user_settings", lambda scope=None: settings)
    state = SimpleNamespace(fake=fake, settings=settings, scoped=[], refuse=None)

    async def scope_turn(*, turn_key, router, config):
        assert router == ROUTER
        state.scoped.append((turn_key, config, len(fake.added)))
        if state.refuse is not None:
            raise state.refuse

    monkeypatch.setattr(browser, "scope_turn", scope_turn)
    yield state
    get_app_settings.cache_clear()


async def _web_turn(*, user_id="u1", project_id="proj-1"):
    workspace = prod.RemoteWorkspace(project_id=project_id, workspace_rel_path="projects/p") if project_id else None
    await _drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id="o1", user_id=user_id, input_text="hi", model="mindshub_air",
        memory_writable=True,
        workspace=workspace,
    ))


@pytest.mark.asyncio
async def test_under_zdr_a_web_turn_gets_no_browser_jev_would_drive(browser_router, monkeypatch):
    """MindsHub refuses Jev under ZDR: the key is still scoped, to no session, and the job has no browser."""
    from cowork.services import mindshub_zdr

    asked = []

    async def _zdr_on(**kwargs):
        asked.append(kwargs["turn_key"])
        return True

    monkeypatch.setattr(mindshub_zdr, "browser_zdr_on", _zdr_on)
    await _web_turn()

    [(turn_key, config, _queued)] = browser_router.scoped
    assert (turn_key, config) == ("mdb_turnkey", None)
    assert "browser" not in json.loads(browser_router.fake.added[0][1]["payload"])["params"]
    assert asked == ["mdb_turnkey"]


@pytest.mark.asyncio
async def test_a_web_turn_scopes_its_key_before_it_queues(browser_router):
    """The router refuses a turn key it hasn't scoped, so the producer awaits
    the scope, with the turn's own key, before the job is queued. The job's
    block is the router, the task's session and the project, with no
    credential, and anton reads it back as the config that was scoped."""
    from anton.core.browser.config import BrowserConfig

    from cowork.services import browser

    await _web_turn()

    [(turn_key, config, queued_before)] = browser_router.scoped
    assert (turn_key, queued_before) == ("mdb_turnkey", 0)
    params = json.loads(browser_router.fake.added[0][1]["payload"])["params"]
    assert params["browser"] == {
        "base_url": ROUTER,
        "profile": browser.task_session("u1", "conv-1"),
        "project": browser.project_key("u1", "proj-1"),
    }
    assert BrowserConfig.from_dict(params["browser"]) == config


@pytest.fixture
def own_decision_model(browser_router, monkeypatch):
    """The organization set up its own decision model, and this deployment
    serves the decisions proxy. ``admitted`` and ``forgotten`` record the
    turn keys the proxy is told about; ``refuse`` makes recording fail."""
    from pydantic import SecretStr

    from cowork.common.settings.app_settings import get_app_settings
    from cowork.services import decisions_proxy

    monkeypatch.setenv("COWORK_BROWSER_DECISIONS_URL", "https://app.example.test/api/v1/browse/decisions")
    get_app_settings.cache_clear()
    browser_router.settings.decision_model_url = "https://decide.example.test/v1/systemone"
    browser_router.settings.decision_model_api_key = SecretStr("org-own-key")
    browser_router.settings.decision_model = "jev-own"
    state = SimpleNamespace(admitted=[], forgotten=[], refuse=None)

    async def admit(r, **kwargs):
        if state.refuse is not None:
            raise state.refuse
        state.admitted.append(kwargs)

    async def forget(r, **kwargs):
        state.forgotten.append(kwargs)

    monkeypatch.setattr(decisions_proxy, "admit", admit)
    monkeypatch.setattr(decisions_proxy, "forget", forget)
    return state


@pytest.mark.asyncio
async def test_the_organizations_key_never_reaches_the_pod(browser_router, own_decision_model):
    """A web turn's browser asks the organization's own decision model
    through this server: the job names the proxy and the model, never the key
    or the endpoint, and the turn's key is recorded for the proxy until the
    turn ends."""
    from anton.core.browser import config as anton_config

    if "decisions_proxy" not in anton_config.BrowserConfig.model_fields:
        pytest.skip("the installed anton predates the decisions proxy")
    await _web_turn()
    payload = browser_router.fake.added[0][1]["payload"]
    assert "org-own-key" not in payload and "decide.example.test" not in payload
    params = json.loads(payload)["params"]
    assert params["browser"]["decisions_proxy"] == {
        "url": "https://app.example.test/api/v1/browse/decisions", "model": "jev-own",
    }
    [admitted] = own_decision_model.admitted
    assert (admitted["turn_key"], admitted["org_id"], admitted["user_id"], admitted["correlation_id"]) == (
        "mdb_turnkey", "o1", "u1", "r",
    )
    assert own_decision_model.forgotten == [{"correlation_id": "r"}]


@pytest.mark.asyncio
async def test_a_turn_the_proxy_cant_record_asks_jev_on_mindshub(browser_router, own_decision_model):
    from anton.core.browser import config as anton_config

    if "decisions_proxy" not in anton_config.BrowserConfig.model_fields:
        pytest.skip("the installed anton predates the decisions proxy")
    own_decision_model.refuse = ConnectionError("redis down")
    await _web_turn()
    params = json.loads(browser_router.fake.added[0][1]["payload"])["params"]
    assert "decisions_proxy" not in params["browser"] and params["browser"]["base_url"] == ROUTER


@pytest.mark.asyncio
async def test_a_refused_scope_queues_the_turn_without_a_browser(browser_router):
    from cowork.services import browser

    browser_router.refuse = browser.BrowserServiceError(403, "scope_key_invalid", "This server can't scope a turn's key.")
    await _web_turn()

    assert len(browser_router.scoped) == 1
    params = json.loads(browser_router.fake.added[0][1]["payload"])["params"]
    assert "browser" not in params


@pytest.mark.asyncio
@pytest.mark.parametrize(("refusal", "event", "level"), [
    (("scope_key_invalid", 403), "browser_scope_failed", "warning"),
    (("not_entitled", 403), "browser_scope_not_entitled", "info"),
])
async def test_a_refused_scope_logs_a_failure_or_a_policy_refusal_apart(browser_router, monkeypatch, refusal, event, level):
    """An organization that switched the browser off is refused on every one
    of its members' turns: expected, so it isn't logged as a failure."""
    from cowork.services import browser

    code, status = refusal
    browser_router.refuse = browser.BrowserServiceError(status, code, "refused")
    logged: list[tuple[str, dict]] = []
    for name in ("info", "warning"):
        monkeypatch.setattr(prod.logger, name, lambda msg, *a, _n=name, **kw: logged.append((_n, kw.get("extra", {}))))
    await _web_turn()
    scope_lines = [(lvl, extra) for lvl, extra in logged if str(extra.get("event", "")).startswith("browser_scope")]
    assert [(lvl, extra["event"]) for lvl, extra in scope_lines] == [(level, event)]
    assert isinstance(scope_lines[0][1]["elapsed_ms"], int)


@pytest.mark.asyncio
async def test_an_unexpected_scope_error_still_queues_the_turn_without_a_browser(browser_router):
    """A turn must not fail over the browser, whatever the scope raises."""
    browser_router.refuse = UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")
    await _web_turn()
    params = json.loads(browser_router.fake.added[0][1]["payload"])["params"]
    assert "browser" not in params


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["no person", "browser off", "no decisions model", "not on MindsHub"])
async def test_a_turn_without_a_browser_scopes_its_key_to_nothing(browser_router, case):
    """A channel turn has no person behind it, a person can turn the browser
    off, and with Jev turned off and no decision model of the organization's
    own, or an LLM other than MindsHub, it can't run: none carries a block,
    and each still binds its key to no session first, so code in the turn
    holding the key can't scope it to a session of its own."""
    from cowork.common.settings.user_settings import Provider

    if case == "browser off":
        browser_router.settings.browser_enabled = False
    elif case == "no decisions model":
        browser_router.settings.jev_decisions_enabled = False
    elif case == "not on MindsHub":
        browser_router.settings.resolved_planning_provider = Provider.ANTHROPIC
    await _web_turn(user_id=None if case == "no person" else "u1")

    assert browser_router.scoped == [("mdb_turnkey", None, 0)]
    params = json.loads(browser_router.fake.added[0][1]["payload"])["params"]
    assert "browser" not in params


@pytest.mark.asyncio
async def test_a_web_deployment_with_no_router_scopes_nothing(browser_router, monkeypatch):
    from cowork.common.settings.app_settings import get_app_settings

    monkeypatch.setenv("COWORK_BROWSER_ROUTER_URL", "")
    get_app_settings.cache_clear()
    await _web_turn()

    assert browser_router.scoped == []
    params = json.loads(browser_router.fake.added[0][1]["payload"])["params"]
    assert "browser" not in params


@pytest.mark.parametrize("enabled", [True, False])
async def test_the_job_carries_the_organizations_jev_opt_out(monkeypatch, enabled):
    """Every remote turn carries the switch, so the pod's completion check
    honors the opt-out whichever caller queued the turn."""
    from cowork.common.settings import user_settings

    monkeypatch.setattr(
        user_settings, "get_user_settings",
        lambda scope: SimpleNamespace(limits_enabled=False, resolved_planning_model="m", hub_workspace_id="", jev_decisions_enabled=enabled),
    )
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    await _drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id=None, user_id=None, input_text="hi", model="m", zdr=ZdrState.OFF, memory_writable=True))

    assert json.loads(fake.added[0][1]["payload"])["params"]["jev_decisions"] is enabled


@pytest.mark.parametrize("on", [True, False])
async def test_the_job_carries_the_multi_file_switch(monkeypatch, on):
    """COWORK_MULTI_FILE_ARTIFACTS (ENG-5509) reaches the pod's anton with the
    turn: sent only while on, so an older controller or pod sees nothing new."""
    from cowork.common.settings import user_settings
    from cowork.common.settings.app_settings import get_app_settings

    monkeypatch.setattr(
        user_settings, "get_user_settings",
        lambda scope: SimpleNamespace(limits_enabled=False, resolved_planning_model="m", hub_workspace_id=""),
    )
    monkeypatch.setenv("COWORK_MULTI_FILE_ARTIFACTS", "true" if on else "false")
    get_app_settings.cache_clear()
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    try:
        await _drain(prod.stream_remote_replies(
            memory_writable=True,
            conversation_id="conv-1", org_id=None, user_id=None, input_text="hi", model="m", zdr=ZdrState.OFF))
    finally:
        get_app_settings.cache_clear()

    params = json.loads(fake.added[0][1]["payload"])["params"]
    assert params.get("multi_file_artifacts") is (True if on else None)


@pytest.mark.parametrize(("handed", "read", "sent"), [
    (ZdrState.ON, None, False),
    (ZdrState.OFF, None, True),
    (None, ZdrState.ON, False),
    (None, ZdrState.OFF, True),
])
@pytest.mark.asyncio
async def test_zdr_keeps_the_pods_completion_check_and_classify_off_jev(monkeypatch, handed, read, sent):
    # Under ZDR MindsHub refuses Jev, so neither asks it; the handler's answer is used, else it's read with the turn key.
    from cowork.common.settings import user_settings
    from cowork.services import mindshub_zdr

    monkeypatch.setattr(
        user_settings, "get_user_settings",
        lambda scope: SimpleNamespace(limits_enabled=False, resolved_planning_model="m", hub_workspace_id="", jev_decisions_enabled=True,
                                      jev_classify_enabled=True),
    )
    asked = []

    async def zdr_state_for(**kwargs):
        asked.append(kwargs["turn_key"])
        return read

    monkeypatch.setattr(mindshub_zdr, "zdr_state_for", zdr_state_for)
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    noted = []
    await _drain(prod.stream_remote_replies(
        memory_writable=True,
        conversation_id="conv-1", org_id=None, user_id=None, input_text="hi", model="m", zdr=handed,
        note_zdr=noted.append))

    params = json.loads(fake.added[0][1]["payload"])["params"]
    assert params["jev_decisions"] is sent
    assert params["jev_classify"] is sent
    assert params["web_search"] is sent
    assert asked == ([] if handed is not None else ["mdb_turnkey"])
    # The state the turn ran with is handed back for its push.
    assert noted == [handed or read]


@pytest.mark.parametrize(("read", "sent"), [
    (ZdrState.ON, False), (ZdrState.OFF, True), (ZdrState.UNKNOWN, True), (RuntimeError("down"), True),
])
@pytest.mark.asyncio
async def test_zdr_turns_off_the_pods_web_search_even_with_jev_opted_out(monkeypatch, read, sent):
    # web_search() follows ZDR alone, so ZDR is read even when Jev is already off; only a known on turns it off.
    from cowork.common.settings import user_settings
    from cowork.services import mindshub_zdr

    monkeypatch.setattr(
        user_settings, "get_user_settings",
        lambda scope: SimpleNamespace(limits_enabled=False, resolved_planning_model="m", hub_workspace_id="",
                                      jev_decisions_enabled=False, jev_classify_enabled=False),
    )

    async def zdr_state_for(**kwargs):
        if isinstance(read, Exception):
            raise read
        return read

    monkeypatch.setattr(mindshub_zdr, "zdr_state_for", zdr_state_for)
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    await _drain(prod.stream_remote_replies(
        memory_writable=True,
        conversation_id="conv-1", org_id=None, user_id=None, input_text="hi", model="m"))

    params = json.loads(fake.added[0][1]["payload"])["params"]
    assert params["web_search"] is sent
    assert params["jev_classify"] is False and params["jev_decisions"] is False


@pytest.mark.asyncio
async def test_an_unknown_zdr_keeps_jev_off_but_web_search_on(monkeypatch):
    from cowork.common.settings import user_settings

    monkeypatch.setattr(
        user_settings, "get_user_settings",
        lambda scope: SimpleNamespace(limits_enabled=False, resolved_planning_model="m", hub_workspace_id="",
                                      jev_decisions_enabled=True, jev_classify_enabled=True),
    )
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    await _drain(prod.stream_remote_replies(
        memory_writable=True,
        conversation_id="conv-1", org_id=None, user_id=None, input_text="hi", model="m", zdr=ZdrState.UNKNOWN))

    params = json.loads(fake.added[0][1]["payload"])["params"]
    assert (params["jev_decisions"], params["jev_classify"], params["web_search"]) == (False, False, True)


@pytest.mark.parametrize("enabled", [True, False])
async def test_the_job_carries_the_organizations_classify_switch(monkeypatch, enabled):
    from cowork.common.settings import user_settings

    monkeypatch.setattr(
        user_settings, "get_user_settings",
        lambda scope: SimpleNamespace(limits_enabled=False, resolved_planning_model="m", hub_workspace_id="",
                                      jev_decisions_enabled=True, jev_classify_enabled=enabled),
    )
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    await _drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id=None, user_id=None, input_text="hi", model="m", zdr=ZdrState.OFF, memory_writable=True))

    params = json.loads(fake.added[0][1]["payload"])["params"]
    assert params["jev_classify"] is enabled
    assert params["jev_decisions"] is True


@pytest.fixture
def revokes(monkeypatch):
    """Internal auth configured, as in every hosted deployment; records each
    turn-key revoke the producer asks for."""
    monkeypatch.setenv("COWORK_TURN_AUTH_INTERNAL_BASE_URL", "http://auth:80")
    monkeypatch.setenv("COWORK_TURN_AUTH_INTERNAL_SECRET", "internal-secret")
    revoked: list[str] = []

    async def revoke_turn_key(*, instance_id, settings):
        revoked.append(instance_id)

    monkeypatch.setattr(prod, "revoke_turn_key", revoke_turn_key)
    return revoked


def _turn_with_key(monkeypatch, replies):
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", reply) for reply in replies])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    return prod.stream_remote_replies(
        memory_writable=True,
        conversation_id="conv-1", org_id=None, user_id=None, input_text="hi", model="m",
        llm=prod.TurnLlm(
            block={"provider": "minds-cloud", "api_key": "mdb_turnkey", "base_url": "https://gateway.example.test/v1"},
            turn_key_id=None, ttl_seconds=1200,
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["turn_completed", "turn_failed"])
async def test_the_turn_key_is_revoked_once_when_the_turn_ends(monkeypatch, revokes, kind):
    """Code that ran in the turn holds its key; once the turn is over the key
    opens nothing, at the browser router or anywhere else."""
    items = await _drain(_turn_with_key(monkeypatch, [_reply(kind, {})]))
    assert items[-1][0] == kind
    assert revokes == ["r"]


@pytest.mark.asyncio
async def test_a_turn_left_before_it_ends_keeps_its_key(monkeypatch, revokes):
    """A client that goes away mid-turn leaves the turn running on the worker,
    so its key must keep working."""
    gen = _turn_with_key(monkeypatch, [_reply("turn_delta", {"text": "hi"}), _reply("turn_completed", {})])
    async for kind, _ in gen:
        if kind == "turn_delta":
            break
    await gen.aclose()
    assert revokes == []


class _ReadingRedis(FakeRedis):
    """A Redis whose reply stream waits once its replies run out, as a turn
    still running does, and that holds the cancel flags a Stop writes."""

    def __init__(self, replies):
        super().__init__(replies)
        self.flags: set[str] = set()
        self.waiting = asyncio.Event()

    async def exists(self, *keys):
        return sum(key in self.flags for key in keys)

    async def xread(self, streams, count=None, block=None):
        if self._replies:
            return await super().xread(streams, count=count, block=block)
        self.waiting.set()
        await asyncio.Event().wait()


async def _cancel_mid_turn(monkeypatch, *, stopped: bool) -> None:
    fake = _ReadingRedis([("scratchpad:reply:conv-1", _reply("turn_delta", {"text": "hi"}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    task = asyncio.create_task(_drain(prod.stream_remote_replies(
        memory_writable=True,
        conversation_id="conv-1", org_id=None, user_id=None, input_text="hi", model="m",
        llm=prod.TurnLlm(
            block={"provider": "minds-cloud", "api_key": "mdb_turnkey", "base_url": "https://gateway.example.test/v1"},
            turn_key_id=None, ttl_seconds=1200,
        ),
    )))
    await fake.waiting.wait()
    if stopped:
        # The cancel route writes the flag, then cancels the run.
        fake.flags.add(cancel_flag_key("r"))
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_a_stop_revokes_the_turn_key(monkeypatch, revokes):
    """A Stop ends the turn before any reply says so, and the key goes with it."""
    await _cancel_mid_turn(monkeypatch, stopped=True)
    assert revokes == ["r"]


@pytest.mark.asyncio
async def test_a_cancel_with_no_stop_keeps_the_turn_key(monkeypatch, revokes):
    """A relay cancelled for another reason (a replica shutting down) leaves
    the turn running on the worker, so its key keeps working."""
    await _cancel_mid_turn(monkeypatch, stopped=False)
    assert revokes == []


@pytest.mark.asyncio
async def test_a_failed_revoke_is_logged_and_the_turn_still_ends(monkeypatch, revokes):
    async def refuse(*, instance_id, settings):
        raise httpx.ConnectError("auth is down")

    monkeypatch.setattr(prod, "revoke_turn_key", refuse)
    # Captured at the module logger, not through caplog: another test in the
    # suite reconfigures logging, and caplog then records nothing.
    warnings: list[tuple[str, dict]] = []
    monkeypatch.setattr(prod.logger, "warning", lambda msg, *args, **kw: warnings.append((msg, kw.get("extra", {}))))
    items = await _drain(_turn_with_key(monkeypatch, [_reply("turn_completed", {})]))
    assert items[-1][0] == "turn_completed"
    assert [extra.get("event") for _, extra in warnings] == ["turn_key_revoke_failed"]
    assert "mdb_turnkey" not in repr(warnings)


@pytest.mark.asyncio
async def test_a_second_run_that_fails_the_turn_revokes_its_key(monkeypatch, revokes):
    """A second run of the turn's job fails the turn, which ends it, so its key
    goes with it as with any other failure."""
    def numbered(kind, data, n):
        return {"payload": json.dumps({"correlation_id": "r", "kind": kind, "data": data, "n": n})}

    authorized = {"phase": "workspace_authorized", "workspace_mode": "persistent"}
    items = await _drain(_turn_with_key(monkeypatch, [
        numbered("progress", authorized, 1),
        numbered("turn_delta", {"text": "first"}, 2),
        numbered("progress", authorized, 1),
    ]))
    assert (items[-1][0], items[-1][1]["error"]) == ("turn_failed", prod.SECOND_RUN_ERROR)
    assert revokes == ["r"]


async def test_a_channel_turn_leaves_the_index_entry_of_a_claimed_turn_alone(monkeypatch):
    """A channel turn has no registry handle, so the producer records its
    index entry itself. While a run holds the conversation's turn claim,
    that run's entry stays: cancel and answer resolve through it."""
    import fakeredis.aioredis

    from cowork.streaming import turn_index
    from cowork.streaming.turn_claim import claim_key

    r = fakeredis.aioredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr(prod, "get_redis", lambda: r)
    monkeypatch.setattr(turn_index, "get_redis", lambda: r)
    await turn_index.record_turn(
        "conv-1", turn_id=4, correlation_id="corr-web", run_id="run-web", org_id=None, user_id=None,
    )
    await r.set(claim_key("conv-1"), "held")

    replies = asyncio.create_task(_drain(prod.stream_remote_replies(
        conversation_id="conv-1", org_id=None, user_id=None, input_text="hi", model="m", memory_writable=True,
        correlation_id="r",
    )))
    for _ in range(500):
        if await r.exists("scratchpad:requests:conv-1"):
            break
        await asyncio.sleep(0.01)
    for kind, data in (
        ("progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}),
        ("turn_completed", {}),
    ):
        await r.xadd("scratchpad:reply:conv-1", _reply(kind, data))
    await asyncio.wait_for(replies, timeout=10)

    entry = await turn_index.get_turn("conv-1")
    assert (entry.run_id, entry.correlation_id) == ("run-web", "corr-web")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "interactive,preview_checks,expected",
    [(True, True, True), (False, True, None), (True, False, None), (False, False, None)],
)
async def test_preview_checks_reaches_the_job_only_for_an_interactive_turn(
    monkeypatch, interactive, preview_checks, expected,
):
    """ENG-4227: the pod asks the app's preview only with a real true, and its
    answer comes back on the stdin only an interactive turn keeps open."""
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    await _drain(prod.stream_remote_replies(conversation_id="conv-1", org_id=None, user_id=None,
                                            input_text="hi", model="m", memory_writable=True,
                                            interactive=interactive, preview_checks=preview_checks))
    params = json.loads(fake.added[0][1]["payload"])["params"]
    assert params.get("preview_checks") is expected


@pytest.mark.asyncio
@pytest.mark.parametrize(("scheduled", "interactive", "expected"), [
    (True, False, [{"engine": "gmail", "name": "Work mail"}]),
    (False, False, None),
    (True, True, None),
])
async def test_only_a_scheduled_job_carries_excluded_labels(monkeypatch, scheduled, interactive, expected):
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    await _drain(prod.stream_remote_replies(
        memory_writable=True,
        conversation_id="conv-1", org_id=None, user_id=None, input_text="hi", model="m",
        disabled=[{"engine": "gmail", "name": "Work mail", "extra": "never forwarded"}],
        scheduled=scheduled, interactive=interactive,
    ))
    params = json.loads(fake.added[0][1]["payload"])["params"]
    assert params.get("scheduled", False) is (scheduled and not interactive)
    assert params.get("scheduled_excluded_connectors") == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("interactive,host_tools,expected", [
    (True, [{"name": "read_doc", "description": "Read a doc.", "input_schema": {"type": "object"}}], True),
    (False, [{"name": "read_doc", "description": "Read a doc.", "input_schema": {"type": "object"}}], False),
    (True, [], False),
    (True, None, False),
])
async def test_host_tools_reach_the_job_only_for_an_interactive_turn(monkeypatch, interactive, host_tools, expected):
    """Their answers reach the pod on the stdin only an interactive turn keeps open."""
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    await _drain(prod.stream_remote_replies(memory_writable=True, conversation_id="conv-1", org_id=None, user_id=None,
                                            input_text="hi", model="m", interactive=interactive,
                                            host_tools=host_tools))
    params = json.loads(fake.added[0][1]["payload"])["params"]
    assert params.get("host_tools") == (host_tools if expected else None)


@pytest.mark.asyncio
@pytest.mark.parametrize("interactive", [True, False])
async def test_a_skill_only_dropped_host_tools_wait_for_is_dropped_with_them(monkeypatch, interactive):
    """It would unlock nothing in the pod; the caller's other skills stay."""
    from cowork.schemas.turn_skills import TurnSkillEntry

    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    host_tools = [{"name": "edit_doc", "description": "Edit a doc.", "input_schema": {"type": "object"},
                   "unlock_skill": "doc-tools"}]
    skills = {"doc-tools": TurnSkillEntry(files={"SKILL.md": "guide"}),
              "notes": TurnSkillEntry(files={"SKILL.md": "n"})}
    await _drain(prod.stream_remote_replies(memory_writable=True, conversation_id="conv-1", org_id=None, user_id=None,
                                            input_text="hi", model="m", interactive=interactive,
                                            host_tools=host_tools, skills=skills))
    params = json.loads(fake.added[0][1]["payload"])["params"]
    assert sorted(params["skills"]) == (["doc-tools", "notes"] if interactive else ["notes"])


@pytest.mark.asyncio
@pytest.mark.parametrize("can_manage,expected", [(True, True), (False, False)])
async def test_host_tools_reach_the_job_only_for_a_persistent_workspace(monkeypatch, can_manage, expected):
    """Without artifact.manage the caller may not change artifacts, and the turn end
    records nothing for a workspace that is not persistent: no doc tools then."""
    async def allowed(scope, permission):
        return permission == "product.execute" or can_manage

    monkeypatch.setattr(prod.product_permissions, "has_product_permission", allowed)
    host_tools = [{"name": "read_doc", "description": "Read a doc.", "input_schema": {"type": "object"}}]
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))],
                     workspace_mode="persistent" if can_manage else "ephemeral")
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    await _drain(prod.stream_remote_replies(memory_writable=True, conversation_id="conv-1", org_id=None, user_id=None,
                                            input_text="hi", model="m", interactive=True,
                                            host_tools=host_tools))
    params = json.loads(fake.added[0][1]["payload"])["params"]
    assert params.get("host_tools") == (host_tools if expected else None)


@pytest.mark.asyncio
@pytest.mark.parametrize("writable,expected", [
    (["new-mine", "old-mine"], ["new-mine", "old-mine"]),
    ([], []),
    (None, []),
])
async def test_writable_artifacts_always_reach_the_job(monkeypatch, writable, expected):
    """scratchpad-controller decides whether to use the list; an absent list
    would leave every artifact read-only, so the field is always sent."""
    params = await _enqueued_params(monkeypatch, None, writable_artifacts=writable)

    assert params["writable_artifacts"] == expected


@pytest.mark.asyncio
async def test_a_turn_without_a_writable_workspace_gets_no_writable_artifacts(monkeypatch):
    monkeypatch.setattr(prod, "require_product_permission", AsyncMock())
    monkeypatch.setattr(prod.product_permissions, "has_product_permission", AsyncMock(return_value=False))

    params = await _enqueued_params(monkeypatch, None, writable_artifacts=["mine-1"])

    assert params["workspace_mode"] == "ephemeral"
    assert params["writable_artifacts"] == []


@pytest.mark.parametrize("enabled, expected", [(True, True), (False, False), (None, True)])
async def test_the_job_carries_the_inline_visuals_setting(monkeypatch, enabled, expected):
    """ENG-4904: the pod teaches inline charts and widgets only when the agent
    setting is on (the default; a settings object without it reads as on)."""
    from cowork.common.settings import user_settings

    extra = {} if enabled is None else {"inline_visuals": enabled}
    monkeypatch.setattr(
        user_settings, "get_user_settings",
        lambda scope: SimpleNamespace(limits_enabled=False, resolved_planning_model="m", hub_workspace_id="", **extra),
    )
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    await _drain(prod.stream_remote_replies(
        memory_writable=True,
        conversation_id="conv-1", org_id=None, user_id=None, input_text="hi", model="m"))

    assert json.loads(fake.added[0][1]["payload"])["params"]["inline_visuals"] is expected


@pytest.mark.parametrize("enabled, expected", [(True, True), (False, False), (None, True)])
async def test_the_job_carries_the_suggest_next_steps_setting(monkeypatch, enabled, expected):
    """ENG-5349: proactive mode rides every turn, on unless the setting is off."""
    from cowork.common.settings import user_settings

    extra = {} if enabled is None else {"proactive_mode": enabled}
    monkeypatch.setattr(
        user_settings, "get_user_settings",
        lambda scope: SimpleNamespace(limits_enabled=False, resolved_planning_model="m", hub_workspace_id="", **extra),
    )
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    await _drain(prod.stream_remote_replies(
        memory_writable=True,
        conversation_id="conv-1", org_id=None, user_id=None, input_text="hi", model="m"))

    assert json.loads(fake.added[0][1]["payload"])["params"]["proactive_mode"] is expected


@pytest.mark.parametrize("enabled", [True, False])
async def test_the_job_carries_where_the_person_is_only_with_suggestions_on(monkeypatch, enabled):
    """ENG-5349: with "Suggest next steps" on, the pod hears what the person has
    done so far; off, nothing is read or sent."""
    from cowork.common.settings import user_settings

    monkeypatch.setattr(
        user_settings, "get_user_settings",
        lambda scope: SimpleNamespace(limits_enabled=False, resolved_planning_model="m", hub_workspace_id="",
                                      proactive_mode=enabled),
    )
    calls = []

    async def fake_progress(scope, conversation_id, *, connectors_total=None, plan=None):
        calls.append((conversation_id, connectors_total, plan))
        return {"artifacts_total": 0, "schedules_total": 0, "connectors_total": connectors_total}

    monkeypatch.setattr(prod, "user_progress", fake_progress)
    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    await _drain(prod.stream_remote_replies(
        memory_writable=True,
        conversation_id="conv-1", org_id=None, user_id=None, input_text="hi", model="m"))

    params = json.loads(fake.added[0][1]["payload"])["params"]
    if enabled:
        assert calls == [("conv-1", 0, None)]
        assert params["user_progress"] == {"artifacts_total": 0, "schedules_total": 0, "connectors_total": 0}
    else:
        assert calls == [] and "user_progress" not in params


def test_a_connection_block_counts_its_connections():
    assert prod._connection_count({"connections": [{}, {}]}) == 2
    for empty in (None, {}, {"connections": None}, {"connections": "x"}, []):
        assert prod._connection_count(empty) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("zdr,carried", [("off", True), ("unknown", True), ("on", False)])
async def test_the_audio_models_and_voice_reach_the_pod_unless_zdr_is_known_on(monkeypatch, zdr, carried):
    """ENG-6108: anton reads `llm["audio_models"]` and `llm["voiceover_voice"]` on a cloud turn."""
    from cowork.common.settings import user_settings
    from cowork.services import mindshub_teams
    from cowork.services.mindshub_zdr import ZdrState

    fake = FakeRedis(replies=[("scratchpad:reply:conv-1", _reply("turn_completed", {}))])
    monkeypatch.setattr(prod, "get_redis", lambda: fake)
    monkeypatch.setattr(prod, "_new_correlation_id", lambda: "r")
    mint = AsyncMock(return_value="mdb_turnkey")
    monkeypatch.setattr(prod, "mint_turn_key", mint)
    monkeypatch.setattr(prod, "mint_turn_key_details", turn_key_details_from(mint))
    models = {"music": "tune-1", "sound_effects": "bang-1", "voiceover": "say-1"}
    monkeypatch.setattr(user_settings.UserSettings, "audio_models_for_agent", property(lambda self: models))
    monkeypatch.setattr(
        user_settings.UserSettings, "voiceover_voice", property(lambda self: {"id": "voiceA", "name": "Ava"}),
    )
    state = {"off": ZdrState.OFF, "unknown": ZdrState.UNKNOWN, "on": ZdrState.ON}[zdr]
    monkeypatch.setattr(mindshub_teams, "recent_org_zdr_state", lambda org_id, max_age_s: state)

    await asyncio.wait_for(_drain(prod.stream_remote_replies(
        memory_writable=True,
        conversation_id="conv-1", org_id="o1", user_id="u1", input_text="hi", model="mindshub_air",
    )), timeout=5)

    llm = json.loads(fake.added[0][1]["payload"])["params"]["llm"]
    assert ("audio_models" in llm) is carried
    if carried:
        assert llm["audio_models"] == models and llm["voiceover_voice"] == {"id": "voiceA", "name": "Ava"}
