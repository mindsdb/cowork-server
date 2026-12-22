"""`recall_history` on a remote (pod) turn: offered once the conversation has a
summary, and a pod's call searches the archive on this server."""
from __future__ import annotations

import asyncio
import json
from uuid import uuid4

import fakeredis.aioredis
import pytest
from sqlmodel import Session

from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.db.session import get_engine
from cowork.handlers import responses as responses_mod
from cowork.handlers.responses import ResponsesHandler
from cowork.services.conversations import ConversationService
from cowork.services.projects import GENERAL_PROJECT_ID
from cowork.turnqueue.recall_tools import start_remote_recall_tool
from cowork.turnqueue.redis_client import answer_queue_key

CORR = "corr-recall"
CALL = "htool:" + "cd" * 16


@pytest.fixture
def redis():
    return fakeredis.aioredis.FakeRedis(decode_responses=True)


@pytest.fixture
def svc():
    engine = get_engine(get_app_settings().database.uri)
    with Session(engine) as s:
        yield ConversationService(ScopedSession(s, LOCAL_SCOPE))


def _compacted(svc, turns: list[tuple[str, str]], *, archived: int):
    """A saved conversation whose first `archived` messages the summary replaced."""
    conv = svc.create_conversation("topic", project_id=GENERAL_PROJECT_ID)
    for question, answer in turns:
        svc.save_user_message(conv.id, question)
        svc.save_assistant_turn(conv.id, answer, [], harness="anton")
    svc.update_history_compaction(conv.id, "SUMMARY", svc.get_ordered_messages(conv.id)[archived - 1].id)
    return conv


async def _answer(tool, redis, tc_input: dict) -> dict:
    tool.runner.start({"step": "host_tool_call", "call_id": CALL, "tool": "recall_history", "input": tc_input})
    await asyncio.gather(*tool.runner.pending_tasks())
    (line,) = [json.loads(e) for e in await redis.lrange(answer_queue_key(CORR), 0, -1)]
    return line


async def test_a_pods_call_finds_a_detail_only_the_archive_still_has(svc, redis):
    conv = _compacted(svc, [
        ("Which bucket holds the invoices?", "They go to s3://acme-billing-archive/2026."),
        ("Make the chart blue", "Done."),
    ], archived=2)
    tool = start_remote_recall_tool(scope=LOCAL_SCOPE, correlation_id=CORR, conversation_id=conv.id, r=redis)

    line = await _answer(tool, redis, {"query": "invoic bucket"})

    assert line["kind"] == "host_tool_result" and line["ok"] is True
    assert "s3://acme-billing-archive/2026" in line["text"]
    # Turns still in the pod's context are not part of the archive.
    assert "Make the chart blue" not in line["text"]


async def test_a_query_with_no_match_says_so(svc, redis):
    conv = _compacted(svc, [("Which bucket?", "The billing one.")], archived=2)
    tool = start_remote_recall_tool(scope=LOCAL_SCOPE, correlation_id=CORR, conversation_id=conv.id, r=redis)

    line = await _answer(tool, redis, {"query": "kubernetes"})

    assert "no earlier turn matches" in line["text"]


def test_the_pod_can_take_the_spec():
    from anton.cloud_turn.contract import parse_host_tools

    tool = start_remote_recall_tool(scope=LOCAL_SCOPE, correlation_id=CORR, conversation_id=uuid4())
    assert [spec.name for spec in parse_host_tools(tool.specs, "conv")] == ["recall_history"]


# --- when the web turn's relay offers it ---------------------------------------


async def _offered(monkeypatch, tmp_path, seed_info) -> list[str]:
    import test_remote_doc_relay as relay

    handler, _base = relay._doc_turn(monkeypatch, tmp_path)
    monkeypatch.setattr(ResponsesHandler, "_remote_seed_history",
                        staticmethod(lambda session, conv_id: ([], seed_info)))
    sent: dict = {}

    async def pod(**kwargs):
        sent.update(kwargs)
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", pod)
    await relay._produce(handler, uuid4(), remote_docs=False)
    return [spec["name"] for spec in sent.get("host_tools") or []]


async def test_a_compacted_conversation_is_offered_recall_history(monkeypatch, tmp_path):
    seed_info = {"message_ids": [], "tail_start": 2, "synthetic_prefix_len": 1}
    assert "recall_history" in await _offered(monkeypatch, tmp_path, seed_info)


@pytest.mark.parametrize("seed_info", [None, {"message_ids": [], "tail_start": 0, "synthetic_prefix_len": 0}],
                         ids=["compaction-off", "no-summary-yet"])
async def test_without_a_summary_there_is_nothing_to_search(monkeypatch, tmp_path, seed_info):
    assert "recall_history" not in await _offered(monkeypatch, tmp_path, seed_info)
