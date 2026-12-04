"""Exercise the pinned SDK's reader, requests, and writer over a stdio pipe."""
from __future__ import annotations

import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from queue import Queue
from unittest.mock import Mock

import pytest
from openai_codex.client import CodexClient, CodexConfig
from openai_codex.errors import TransportClosedError

from cowork.coding.approvals import ApprovalBroker
from cowork.coding.contracts import ApprovalDecision
from cowork.coding.engines.codex_client import LocalCodexClient
from cowork.coding.questions import QuestionBroker, QuestionResponse
from cowork.coding.service_questions import LocalEngineRequests


# The peer answers a fork of the parent regardless of its open approval.
# Echo each input reply as a notification to check its ID and wire payload.
PEER = """
import json
import sys

def send(message):
    print(json.dumps(message), flush=True)

for line in sys.stdin:
    msg = json.loads(line)
    method = msg.get("method")
    if method == "approval":
        send({"id": msg["params"]["id"], "method": "item/commandExecution/requestApproval",
              "params": {"command": "git status", "threadId": "parent"}})
    elif method == "question":
        send({"id": msg["params"]["id"], "method": "item/tool/requestUserInput",
              "params": {"threadId": "parent", "questions": [{"id": "name", "question": "Which name?"}]}})
    elif method == "withdraw":
        send({"method": "serverRequest/resolved", "params": msg["params"]})
    elif method == "thread/fork":
        assert msg["params"]["threadId"] == "parent"
        send({"id": msg["id"], "result": {"thread": {"id": "child"}}})
    elif method == "exit":
        break
    elif "result" in msg:
        send({"method": "test/inputReceived", "params": msg})
"""


@contextmanager
def connection(tmp_path):
    opened = Queue()
    closed = Queue()
    approvals = ApprovalBroker(lambda _, item: opened.put(item), lambda *args: closed.put(args), lambda _: [])
    questions = QuestionBroker(lambda _, item: opened.put(item), lambda *args: closed.put(args))
    requests = LocalEngineRequests("parent", approvals, questions)
    config = CodexConfig(cwd=str(tmp_path), launch_args_override=(sys.executable, "-u", "-c", PEER))
    client = LocalCodexClient(config=config, requests=requests)
    with ThreadPoolExecutor(max_workers=1) as executor:
        client.start()
        try:
            yield client, requests, opened, closed, executor
        finally:
            client.close()


def fork_and_wait(client, executor):
    fork = executor.submit(client._request_raw, "thread/fork", {"threadId": "parent"})
    assert fork.result(timeout=3) == {"thread": {"id": "child"}}


def received(client, executor):
    notification = executor.submit(client.next_notification).result(timeout=3)
    assert notification.method == "test/inputReceived"
    return notification.payload.params


def test_fork_response_arrives_while_same_thread_approval_is_open(tmp_path):
    with connection(tmp_path) as (client, requests, opened, _, executor):
        fork_and_wait(client, executor)
        client.notify("approval", {"id": 0})
        approval = opened.get(timeout=5)
        client.notify("question", {"id": 1})
        client.notify("approval", {"id": 2})
        fork_and_wait(client, executor)
        assert received(client, executor) == {"id": 2, "result": {"decision": "decline"}}
        assert opened.empty()
        requests.approvals.resolve("parent", approval.id, ApprovalDecision.approve_once)
        assert received(client, executor) == {"id": 0, "result": {"decision": "accept"}}
        question = opened.get(timeout=3)
        requests.questions.resolve("parent", question.id, QuestionResponse(answers={"name": ["Ada"]}))
        assert received(client, executor) == {"id": 1, "result": {"answers": {"name": {"answers": ["Ada"]}}}}


@pytest.mark.parametrize("exit_method", ["eof", "close"])
def test_disconnect_releases_only_the_open_prompt(tmp_path, exit_method):
    with connection(tmp_path) as (client, requests, opened, closed, executor):
        client.notify("approval", {"id": 0})
        approval = opened.get(timeout=5)
        client.notify("question", {"id": 1})
        fork_and_wait(client, executor)
        if exit_method == "eof":
            client.notify("exit")
        else:
            client.close()
        assert closed.get(timeout=3)[1] == approval
        with pytest.raises(KeyError):
            requests.approvals.resolve("parent", approval.id, ApprovalDecision.approve_session)
        assert opened.empty()
        assert closed.empty()


def test_failed_sdk_stdin_close_reaps_the_app_server_it_started():
    client = LocalCodexClient(config=CodexConfig(), requests=Mock(spec=LocalEngineRequests))
    process = client._proc = Mock()
    process.poll.return_value = None
    process.stdin.close.side_effect = BrokenPipeError("peer closed its pipe")
    with pytest.raises(BrokenPipeError):
        client.close()
    assert client._proc is None
    process.kill.assert_called_once_with()
    process.wait.assert_called_once_with(timeout=2)


def test_failed_approval_reply_releases_rpc_waiters_and_refuses_later_writes(tmp_path, monkeypatch):
    with connection(tmp_path) as (client, requests, opened, _, executor):
        client.notify("approval", {"id": 0})
        approval = opened.get(timeout=5)
        waiting = threading.Event()
        sdk_write = CodexClient._write_message

        def fail_reply(self, payload):
            if "result" in payload:
                raise BrokenPipeError("peer stopped reading")
            sdk_write(self, payload)
            waiting.set()

        monkeypatch.setattr(CodexClient, "_write_message", fail_reply)
        rpc = executor.submit(client._request_raw, "no-reply", {})
        assert waiting.wait(3)
        requests.approvals.resolve("parent", approval.id, ApprovalDecision.deny)
        with pytest.raises(BrokenPipeError):
            rpc.result(timeout=3)
        with pytest.raises(TransportClosedError):
            executor.submit(client._request_raw, "later", {}).result(timeout=3)


def test_peer_withdrawal_releases_only_the_matching_wire_input(tmp_path):
    with connection(tmp_path) as (client, requests, opened, closed, executor):
        client.notify("approval", {"id": 0})
        first = opened.get(timeout=5)
        client.notify("question", {"id": 1})
        client.notify("withdraw", {"threadId": "other", "requestId": 0})
        client.notify("withdraw", {"threadId": "parent", "requestId": 1})
        fork_and_wait(client, executor)
        assert closed.empty() and opened.empty()
        client.notify("withdraw", {"threadId": "parent", "requestId": 0})
        assert closed.get(timeout=3)[1] == first
        with pytest.raises(KeyError):
            requests.approvals.resolve("parent", first.id, ApprovalDecision.approve_session)
        client.notify("approval", {"id": 2})
        second = opened.get(timeout=3)
        requests.approvals.resolve("parent", second.id, ApprovalDecision.deny)
        for _ in range(3):
            assert executor.submit(client.next_notification).result(timeout=3).method == "serverRequest/resolved"
        # Only the second approval was answered on the wire.
        assert received(client, executor) == {"id": 2, "result": {"decision": "decline"}}
