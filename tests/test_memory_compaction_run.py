"""A cloud memory tier compacted on the server: the key, the model call, the
write, and what each failure leaves behind."""
from __future__ import annotations

import asyncio
import logging
import threading
from contextlib import asynccontextmanager
from types import SimpleNamespace

import fakeredis.aioredis as fakeaioredis
import pytest
from anton.core.memory.hippocampus import Hippocampus
from redis.exceptions import ConnectionError as RedisConnectionError

from cowork.common.settings.app_settings import TurnQueueSettings
from cowork.harnesses.memory.registry import MemorySlot
from cowork.services import memory_compaction
from cowork.services.memory_compaction import MemoryTier, record_attempt
from cowork.services.product_permissions import ProductPermissionUnavailable

SCOPE = SimpleNamespace(org_id="org-1", user_id="user-1", partitioned=True)
PERSON = MemoryTier(org_id="org-1", kind="person", owner_id="user-1")
SLOTS = [MemorySlot.LESSONS, MemorySlot.RULES]
COUNT_KEY = "cowork:memory-compaction:count:org-1:person:user-1"
LOCK_KEY = "cowork:memory-compaction:lock:org-1:person:user-1"
TURN = "6f1c2a9e-0000-4000-8000-000000000001"


class _Model:
    """Stands in for the coding model: keeps entry 1, or does what `answer` says."""

    def __init__(self, answer=None) -> None:
        self.calls = 0
        self.closed = False
        self._answer = answer

    async def generate_object_code(self, schema, *, system, messages, max_tokens):
        self.calls += 1
        if self._answer is not None:
            await self._answer()
        return schema(keep=[1])

    async def aclose(self) -> None:
        self.closed = True


class _RedisDown:
    def __getattr__(self, name):
        async def fail(*args, **kwargs):
            raise RedisConnectionError("down")

        return fail


@pytest.fixture()
def redis_client(monkeypatch):
    client = fakeaioredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr(memory_compaction, "get_redis", lambda: client)
    return client


@pytest.fixture()
def world(monkeypatch, redis_client, tmp_path):
    """Memory on, a mint that records its calls, and a model the test can swap."""
    state = SimpleNamespace(
        settings=SimpleNamespace(memory_enabled=True, memory_mode="autopilot", hub_workspace_id="ws-1"),
        mints=[],
        revokes=[],
        model=_Model(),
        root=tmp_path / "memory",
        redis=redis_client,
    )

    async def mint(**kwargs):
        state.mints.append(kwargs)
        return {"provider": "minds-cloud", "api_key": "turn-key", "base_url": "http://minds", "coding_model": "m"}

    async def revoke(correlation_id):
        state.revokes.append(correlation_id)

    monkeypatch.setattr(memory_compaction, "get_user_settings", lambda scope: state.settings)
    monkeypatch.setattr(memory_compaction, "mint_llm_block", mint)
    monkeypatch.setattr(memory_compaction, "revoke_turn_key_quietly", revoke)
    monkeypatch.setattr(memory_compaction, "LLMClient", lambda **kwargs: state.model)
    return state


def _lessons(root, count: int) -> Hippocampus:
    hc = Hippocampus(root)
    for i in range(count):
        hc.encode_lesson(f"Fact number {i}", topic=f"t{i}")
    return hc


async def _compact(world) -> None:
    await memory_compaction._compact_tier(
        PERSON, scope=SCOPE, turn_correlation_id=TURN, target=(world.root, SLOTS)
    )


async def test_a_due_tier_is_compacted_and_its_count_stored(world):
    hc = _lessons(world.root, 25)

    await _compact(world)

    assert len(hc.get_lessons()) == 1
    assert world.mints[0]["user_id"] == "user-1"
    assert world.mints[0]["org_id"] == "org-1"
    assert world.mints[0]["workspace_id"] == "ws-1"
    assert world.mints[0]["correlation_id"].startswith(f"{TURN}:compact-")
    assert world.mints[0]["ttl_seconds"] == TurnQueueSettings().turn_key_ttl_seconds
    assert len(world.mints[0]["correlation_id"]) <= 59
    assert await world.redis.get(COUNT_KEY) == "1"
    assert await world.redis.get(LOCK_KEY) is None
    assert world.model.closed is True
    assert world.revokes == [world.mints[0]["correlation_id"]]


async def test_a_zdr_orgs_compaction_runs_on_a_model_zdr_allows(world):
    import json

    from cowork.common.settings.app_settings import MINDS_FREE_MODEL
    from cowork.common.settings.user_settings import Provider, UserSettings

    world.settings = UserSettings(
        memory_enabled=True, memory_mode="autopilot", hub_workspace_id="ws-1",
        coding_provider=Provider.ANTHROPIC, coding_model="claude-haiku-4-5-20251001",
        minds_model_enabled=json.dumps({MINDS_FREE_MODEL: False, "kimi": True}),
        minds_model_zdr_blocked=json.dumps([MINDS_FREE_MODEL]),
    )
    _lessons(world.root, 25)

    await _compact(world)

    assert world.mints[0]["coding_model"] == "kimi"
    assert world.mints[0]["zdr_blocked"] == {MINDS_FREE_MODEL}


async def test_a_compaction_that_writes_logs_the_tier_and_kept_counts(world, caplog):
    """So a lost entry can be traced back to the compaction that did it."""
    _lessons(world.root, 25)

    with caplog.at_level(logging.INFO, logger="cowork.services.memory_compaction"):
        await _compact(world)

    assert "person org=org-1 owner=user-1" in caplog.text
    assert f"turn {TURN}" in caplog.text
    assert "lessons kept 1/25" in caplog.text


async def test_a_tier_that_is_not_due_mints_nothing(world):
    hc = _lessons(world.root, 20)

    await _compact(world)

    assert world.mints == []
    assert len(hc.get_lessons()) == 20


async def test_memory_off_mints_nothing(world):
    _lessons(world.root, 25)
    world.settings.memory_mode = "off"

    await _compact(world)

    assert world.mints == []
    assert await world.redis.get(COUNT_KEY) is None


async def test_a_failed_model_call_keeps_the_file_and_counts_the_attempt(world, caplog):
    hc = _lessons(world.root, 25)
    before = hc._lessons_path.read_bytes()

    async def fail():
        raise RuntimeError("Fact number 3 echoed back by the provider")

    world.model = _Model(answer=fail)
    with caplog.at_level(logging.INFO):
        await _compact(world)

    assert hc._lessons_path.read_bytes() == before
    assert await world.redis.get(COUNT_KEY) == "25"
    assert not any("Fact number" in record.getMessage() for record in caplog.records)
    assert world.revokes == [world.mints[0]["correlation_id"]]


async def test_a_failed_mint_keeps_the_file_and_counts_the_attempt(world, monkeypatch, caplog):
    hc = _lessons(world.root, 25)
    before = hc._lessons_path.read_bytes()

    async def refuse(**kwargs):
        raise ProductPermissionUnavailable()

    monkeypatch.setattr(memory_compaction, "mint_llm_block", refuse)
    with caplog.at_level(logging.WARNING, logger="cowork.services.memory_compaction"):
        await _compact(world)

    assert hc._lessons_path.read_bytes() == before
    assert await world.redis.get(COUNT_KEY) == "25"
    assert "ProductPermissionUnavailable" in caplog.text


async def test_the_deadline_stops_a_slow_model(world, monkeypatch):
    hc = _lessons(world.root, 25)
    before = hc._lessons_path.read_bytes()
    monkeypatch.setattr(memory_compaction, "compaction_deadline_seconds", lambda settings: 0.05)

    async def hang():
        await asyncio.sleep(5)

    world.model = _Model(answer=hang)
    await _compact(world)

    assert hc._lessons_path.read_bytes() == before
    assert await world.redis.get(COUNT_KEY) == "25"


async def test_a_cancel_mid_call_keeps_the_file_and_the_attempt(world):
    """A shutdown during the model call must not use up the attempt."""
    hc = _lessons(world.root, 25)
    before = hc._lessons_path.read_bytes()
    reached = asyncio.Event()

    async def wait_forever():
        reached.set()
        await asyncio.Event().wait()

    world.model = _Model(answer=wait_forever)
    task = asyncio.create_task(_compact(world))
    await reached.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert hc._lessons_path.read_bytes() == before
    assert await world.redis.get(COUNT_KEY) is None
    assert await world.redis.get(LOCK_KEY) is None


async def test_two_triggers_at_once_make_one_model_call(world):
    _lessons(world.root, 25)
    reached = asyncio.Event()
    release = asyncio.Event()

    async def held():
        reached.set()
        await release.wait()

    world.model = _Model(answer=held)
    first = asyncio.create_task(_compact(world))
    await reached.wait()
    await _compact(world)
    release.set()
    await first

    assert len(world.mints) == 1
    assert world.model.calls == 1


async def test_a_folder_removed_during_the_model_call_stays_removed(world):
    """A reset during the call wins; writing now would bring the folder back."""
    _lessons(world.root, 25)

    async def reset():
        for path in world.root.iterdir():
            path.unlink()
        world.root.rmdir()

    world.model = _Model(answer=reset)
    await _compact(world)

    assert not world.root.exists()


async def test_the_profile_is_left_alone(world):
    hc = _lessons(world.root, 25)
    hc.rewrite_identity(["Name: Ada"])
    before = hc._profile_path.read_bytes()

    await _compact(world)

    assert hc._profile_path.read_bytes() == before


async def test_start_compaction_returns_before_the_model_answers(world, monkeypatch):
    _lessons(world.root, 25)
    reached = asyncio.Event()
    release = asyncio.Event()

    async def held():
        reached.set()
        await release.wait()

    world.model = _Model(answer=held)
    monkeypatch.setattr(memory_compaction, "GlobalMemoryStore", lambda scope: SimpleNamespace(root=world.root))
    memory_compaction.start_compaction(
        scope=SCOPE,
        principal=None,
        turn_correlation_id=TURN,
        project_id=None,
        personal_entries=1,
        project_entries=0,
    )
    await reached.wait()
    assert len(memory_compaction._compaction_tasks) == 1

    await memory_compaction.cancel_compactions()

    assert memory_compaction._compaction_tasks == set()


async def test_a_shared_personal_tier_is_never_compacted(world, monkeypatch):
    """A deployment where memory_shared() is true gives every person the same
    store; compacting it as one person's would rewrite what others wrote."""
    _lessons(world.root, 25)
    monkeypatch.setattr(memory_compaction, "GlobalMemoryStore", lambda scope: SimpleNamespace(root=world.root))
    monkeypatch.setattr(memory_compaction, "memory_shared", lambda: True)

    await memory_compaction._compact_after_turn(
        scope=SCOPE,
        principal=None,
        turn_correlation_id=TURN,
        project_id=None,
        personal_entries=1,
        project_entries=0,
    )

    assert world.mints == []


async def test_a_stored_count_from_an_earlier_attempt_is_respected(world):
    _lessons(world.root, 25)
    await record_attempt(PERSON, 20)

    await _compact(world)

    assert world.mints == []


def test_a_slot_name_squatted_by_a_link_is_never_read(tmp_path):
    """A link at rules.md/lessons.md, planted by agent-run code, must not have
    its target read and sent to the model."""
    root = tmp_path / "memory"
    root.mkdir()
    victim = tmp_path / "another-orgs-tier"
    victim.mkdir()
    (victim / "rules.md").write_text("# Rules\n" + "\n".join(f"- secret {i}" for i in range(25)) + "\n")
    (root / "rules.md").symlink_to(victim / "rules.md")

    sources = memory_compaction._read_sources(root, [MemorySlot.RULES, MemorySlot.LESSONS])

    assert sources == []


async def test_files_too_short_to_compact_mint_nothing(world):
    _lessons(world.root, 5)

    plans = await memory_compaction._plan_files(
        SCOPE, world.settings, TurnQueueSettings(), TURN, world.root, SLOTS
    )

    assert plans == []
    assert world.mints == []


async def test_an_attempt_finished_elsewhere_before_the_lock_is_not_repeated(world, monkeypatch):
    """Another replica recorded its attempt between this one's check and its lock."""
    _lessons(world.root, 25)
    real_lock = memory_compaction.tier_lock

    @asynccontextmanager
    async def lock_after_the_other_replica(tier):
        await record_attempt(tier, 25)
        async with real_lock(tier) as held:
            yield held

    monkeypatch.setattr(memory_compaction, "tier_lock", lock_after_the_other_replica)
    await _compact(world)

    assert world.mints == []


async def test_a_cancel_during_the_write_waits_for_it(world, monkeypatch):
    """Shutdown must not return, nor free the lock, while the file is being replaced."""
    hc = _lessons(world.root, 25)
    started = threading.Event()
    release = threading.Event()
    real_apply = memory_compaction._apply_personal

    def slow_apply(root, plans):
        started.set()
        release.wait(5)
        real_apply(root, plans)

    monkeypatch.setattr(memory_compaction, "_apply_personal", slow_apply)
    task = asyncio.create_task(_compact(world))
    await asyncio.to_thread(started.wait, 5)
    task.cancel()
    await asyncio.sleep(0.05)

    assert not task.done()
    assert await world.redis.get(LOCK_KEY) is not None

    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(hc.get_lessons()) == 1
    assert await world.redis.get(LOCK_KEY) is None


async def test_redis_down_leaves_memory_alone(world, monkeypatch, caplog):
    hc = _lessons(world.root, 25)
    before = hc._lessons_path.read_bytes()
    monkeypatch.setattr(memory_compaction, "get_redis", lambda: _RedisDown())
    monkeypatch.setattr(memory_compaction, "GlobalMemoryStore", lambda scope: SimpleNamespace(root=world.root))

    with caplog.at_level(logging.WARNING, logger="cowork.services.memory_compaction"):
        await memory_compaction._compact_after_turn(
            scope=SCOPE,
            principal=None,
            turn_correlation_id=TURN,
            project_id=None,
            personal_entries=1,
            project_entries=0,
        )

    assert world.mints == []
    assert hc._lessons_path.read_bytes() == before
    assert "ConnectionError" in caplog.text
    assert "org=org-1 owner=user-1" in caplog.text
    assert TURN in caplog.text


async def test_a_lesson_saved_during_the_model_call_does_not_use_up_the_attempt(world):
    """Nothing was written, so the next save tries again instead of waiting for ten more."""
    hc = _lessons(world.root, 25)

    async def save():
        hc.encode_lesson("Saved by another conversation", topic="late")

    world.model = _Model(answer=save)
    await _compact(world)

    assert len(hc.get_lessons()) == 26
    assert await world.redis.get(COUNT_KEY) is None
