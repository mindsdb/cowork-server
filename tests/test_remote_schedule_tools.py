"""The scheduled-task tools of a remote (pod) turn: the pod's call runs on this
server, and nothing is created until the card this server shows is confirmed
through /answer's own path."""
from __future__ import annotations

import asyncio
import json

import fakeredis.aioredis
import pytest

import test_schedule_tools as desktop
from cowork.db.scoped import LOCAL_SCOPE
from cowork.harnesses.anton_harness.schedule_tools import LIST_TOOL_NAME, MANAGE_TOOL_NAME
from cowork.services.projects import GENERAL_PROJECT_ID
from cowork.turnqueue.host_cards import submit_card_answer
from cowork.turnqueue.redis_client import answer_queue_key, reply_stream_key
from cowork.turnqueue.schedule_tools import start_remote_schedule_tools

CORR = "corr-1"
CONV = "conv-1"

_only_this_tests_schedules = desktop._only_this_tests_schedules


@pytest.fixture
def redis():
    return fakeredis.aioredis.FakeRedis(decode_responses=True)


@pytest.fixture
def tools(redis):
    return start_remote_schedule_tools(
        scope=LOCAL_SCOPE, correlation_id=CORR, conversation_id=CONV, project_id=GENERAL_PROJECT_ID, r=redis,
    )


def _call(tools, tool: str, tc_input: dict, call_id: str = "htool:" + "ab" * 16) -> None:
    tools.runner.start({"step": "host_tool_call", "call_id": call_id, "tool": tool, "input": tc_input})


async def _card(redis) -> dict:
    for _ in range(500):
        for _id, fields in await redis.xrange(reply_stream_key(CONV)):
            step = json.loads(fields["payload"])["data"]
            if step["step"] == "ask_user":
                return step
        await asyncio.sleep(0.01)
    raise AssertionError("no card was shown")


async def _answer_to_the_pod(tools, redis) -> dict:
    await asyncio.gather(*tools.runner.pending_tasks())
    lines = [json.loads(entry) for entry in await redis.lrange(answer_queue_key(CORR), 0, -1)]
    assert [line["kind"] for line in lines] == ["host_tool_result"] and lines[0]["ok"] is True
    return json.loads(lines[0]["text"])


def test_a_remote_turn_is_offered_both_tools_within_the_pods_limits():
    from anton.cloud_turn.contract import parse_host_tools

    specs = start_remote_schedule_tools(
        scope=LOCAL_SCOPE, correlation_id=CORR, conversation_id=CONV, project_id=None,
    ).specs
    assert [spec.name for spec in parse_host_tools(specs, CONV)] == [LIST_TOOL_NAME, MANAGE_TOOL_NAME]
    prompt = specs[1]["prompt"]
    # This server's clock is not the user's.
    assert "The user's timezone isn't known here" in prompt and "This device's timezone" not in prompt
    assert "brand-new conversation with none of this chat's history" in prompt


async def test_a_task_is_created_once_the_user_confirms_the_card(tools, redis):
    _call(tools, MANAGE_TOOL_NAME, desktop._create_input())
    card = await _card(redis)
    assert "Schedule “Daily sales”?" in card["prompt"]
    assert [option["value"] for option in card["options"]] == ["confirm", "cancel"]
    assert await desktop._page_schedules() == []

    await submit_card_answer(correlation_id=CORR, question_id=card["id"], payload={"values": ["confirm"]}, r=redis)
    result = await _answer_to_the_pod(tools, redis)

    (page_task,) = await desktop._page_schedules()
    assert page_task["id"] == result["task"]["schedule_id"]
    assert page_task["projectId"] == str(GENERAL_PROJECT_ID)


@pytest.mark.parametrize("payload", [{"values": ["cancel"]}, {"skipped": True}], ids=["cancel", "skipped"])
async def test_nothing_is_created_unless_the_user_confirms(tools, redis, payload):
    _call(tools, MANAGE_TOOL_NAME, desktop._create_input())
    card = await _card(redis)
    await submit_card_answer(correlation_id=CORR, question_id=card["id"], payload=payload, r=redis)
    result = await _answer_to_the_pod(tools, redis)

    assert "nothing was created or changed" in result["result"]
    assert await desktop._page_schedules() == []


async def test_a_turn_that_ends_with_its_card_open_creates_nothing(tools, redis):
    _call(tools, MANAGE_TOOL_NAME, desktop._create_input())
    await _card(redis)
    tools.close()
    await asyncio.wait_for(asyncio.gather(*tools.runner.pending_tasks()), 5)

    assert await desktop._page_schedules() == []
    assert await redis.llen(answer_queue_key(CORR)) == 0


async def test_list_answers_without_a_card(tools, redis):
    _call(tools, LIST_TOOL_NAME, {})
    assert (await _answer_to_the_pod(tools, redis))["tasks"] == []
    assert await redis.xlen(reply_stream_key(CONV)) == 0


# --- the web turn's relay -----------------------------------------------------


async def _offered(monkeypatch, tmp_path, *, schedule_id=None, ask_user=True) -> list[str]:
    import test_remote_doc_relay as relay
    from cowork.common.settings.app_settings import get_app_settings
    from cowork.handlers import responses as responses_mod

    monkeypatch.setenv("COWORK_ASK_USER_ENABLED", "true" if ask_user else "false")
    get_app_settings.cache_clear()
    handler, _base = relay._doc_turn(monkeypatch, tmp_path)
    handler.schedule_id = schedule_id
    sent: dict = {}

    async def pod(**kwargs):
        sent.update(kwargs)
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", pod)
    try:
        await relay._produce(handler, desktop.uuid4(), remote_docs=False)
    finally:
        get_app_settings.cache_clear()
    return [spec["name"] for spec in sent.get("host_tools") or []]


async def test_a_web_chat_turn_is_offered_the_scheduled_task_tools(monkeypatch, tmp_path):
    assert await _offered(monkeypatch, tmp_path) == [LIST_TOOL_NAME, MANAGE_TOOL_NAME]


async def test_a_scheduled_run_cannot_change_scheduled_tasks(monkeypatch, tmp_path):
    assert await _offered(monkeypatch, tmp_path, schedule_id=desktop.uuid4()) == []


async def test_with_questions_off_no_card_can_be_shown_so_the_tools_are_not_offered(monkeypatch, tmp_path):
    assert await _offered(monkeypatch, tmp_path, ask_user=False) == []


@pytest.mark.parametrize("other_replica", [False, True], ids=["local-stop", "remote-stop"])
async def test_stop_after_answer_delivery_prevents_the_write(tools, redis, monkeypatch, other_replica):
    from cowork.turnqueue.redis_client import cancel_flag_key

    delivered = asyncio.Event()
    release = asyncio.Event()
    original = redis.blpop

    async def hold_answer(*args, **kwargs):
        answer = await original(*args, **kwargs)
        if answer:
            delivered.set()
            await release.wait()
        return answer

    monkeypatch.setattr(redis, "blpop", hold_answer)
    _call(tools, MANAGE_TOOL_NAME, desktop._create_input())
    card = await _card(redis)
    await submit_card_answer(correlation_id=CORR, question_id=card["id"], payload={"values": ["confirm"]}, r=redis)
    await asyncio.wait_for(delivered.wait(), 5)
    if other_replica:
        await redis.set(cancel_flag_key(CORR), "1")
    else:
        tools.close()
    release.set()
    await asyncio.wait_for(asyncio.gather(*tools.runner.pending_tasks()), 5)

    assert await desktop._page_schedules() == []
