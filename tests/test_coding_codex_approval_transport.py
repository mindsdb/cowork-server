"""Exercise the pinned SDK's reader, requests, and writer over a stdio pipe."""
from __future__ import annotations

import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from queue import Queue
from subprocess import TimeoutExpired
from unittest.mock import Mock

import pytest
from openai_codex.client import CodexClient, CodexConfig
from openai_codex.errors import TransportClosedError

from cowork.coding.approvals import SITE_METHOD, ApprovalBroker
from cowork.coding.contracts import ApprovalDecision, ChangedFile
from cowork.coding.engines import codex_client
from cowork.coding.engines.codex_client import LocalCodexClient, PatchFilesCodexClient, patch_files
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
              "params": {"command": msg["params"].get("command", "git status"), "threadId": "parent",
                         **msg["params"].get("approvalParams", {})}})
    elif method == "question":
        send({"id": msg["params"]["id"], "method": "item/tool/requestUserInput",
              "params": {"threadId": "parent", "questions": [{"id": "name", "question": msg["params"].get("question", "Which name?")}]}})
    elif method == "patch":
        for item in msg["params"]["items"]:
            send({"method": "item/started",
                  "params": {"threadId": "parent", "turnId": "t1", "item": item}})
        send({"id": msg["params"]["id"], "method": "item/fileChange/requestApproval",
              "params": {"threadId": "parent", "turnId": "t1", "itemId": msg["params"]["itemId"]}})
    elif method == "withdraw":
        send({"method": "serverRequest/resolved", "params": msg["params"]})
    elif method == "thread/fork":
        assert msg["params"]["threadId"] == "parent"
        send({"id": msg["id"], "result": {"thread": {"id": "child"}}})
    elif method == "exit":
        break
    elif "result" in msg or "error" in msg:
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


def _patch_item(item_id: str) -> dict:
    return {"type": "fileChange", "id": item_id, "status": "inProgress", "changes": [
        {"path": "/outside/new.txt", "kind": {"type": "add"}, "diff": "stream\n"},
        {"path": "/repo/notes.py", "kind": {"type": "update", "move_path": "/repo/lib/notes.py"}, "diff": "@@\n-a\n+b\n"},
        {"path": "/repo/a.py", "kind": {"type": "update", "move_path": None}, "diff": "@@\n-a\n+b\n"},
        {"path": "/repo/old.txt", "kind": {"type": "delete"}, "diff": "old\n"},
    ]}


def test_fork_response_arrives_while_same_thread_approval_is_open(tmp_path):
    with connection(tmp_path) as (client, requests, opened, _, executor):
        fork_and_wait(client, executor)
        client.notify("approval", {"id": 0})
        approval = opened.get(timeout=5)
        client.notify("question", {"id": 1})
        client.notify("approval", {"id": 2, "command": "git diff"})
        client.notify("question", {"id": 3, "question": "Which color?"})
        # Retransmissions of active and queued IDs still get one answer each.
        client.notify("approval", {"id": 0})
        client.notify("question", {"id": 3, "question": "Which color?"})
        fork_and_wait(client, executor)
        assert opened.empty()
        requests.approvals.resolve("parent", approval.id, ApprovalDecision.approve_once)
        assert received(client, executor) == {"id": 0, "result": {"decision": "accept"}}
        question = opened.get(timeout=3)
        requests.questions.resolve("parent", question.id, QuestionResponse(answers={"name": ["Ada"]}))
        assert received(client, executor) == {"id": 1, "result": {"answers": {"name": {"answers": ["Ada"]}}}}
        second_approval = opened.get(timeout=3)
        assert "git diff" in second_approval.detail
        requests.approvals.resolve("parent", second_approval.id, ApprovalDecision.deny)
        assert received(client, executor) == {"id": 2, "result": {"decision": "decline"}}
        second_question = opened.get(timeout=3)
        assert second_question.questions[0].question == "Which color?"
        requests.questions.resolve("parent", second_question.id, QuestionResponse(answers={"name": ["blue"]}))
        assert received(client, executor) == {"id": 3, "result": {"answers": {"name": {"answers": ["blue"]}}}}
        assert opened.empty()


def test_a_command_behind_a_site_card_leaves_the_reader_free_and_is_answered_in_turn(tmp_path):
    with connection(tmp_path) as (client, requests, opened, _, executor), ThreadPoolExecutor(1) as gateway:
        # The gateway asks from its own connection's thread, and waits there.
        site = gateway.submit(requests.ask, SITE_METHOD, {"site": "example.net"})
        site_card = opened.get(timeout=3)
        client.notify("approval", {"id": 0})
        fork_and_wait(client, executor)
        assert opened.empty() and not site.done()
        requests.approvals.resolve("parent", site_card.id, ApprovalDecision.approve_once)
        assert site.result(timeout=3) == {"decision": "accept"}
        command_card = opened.get(timeout=3)
        assert command_card.kind == "command"
        requests.approvals.resolve("parent", command_card.id, ApprovalDecision.deny)
        assert received(client, executor) == {"id": 0, "result": {"decision": "decline"}}


def test_codex_can_withdraw_a_command_that_waits_behind_a_site_card(tmp_path):
    with connection(tmp_path) as (client, requests, opened, closed, executor), ThreadPoolExecutor(1) as gateway:
        site = gateway.submit(requests.ask, SITE_METHOD, {"site": "example.net"})
        site_card = opened.get(timeout=3)
        client.notify("approval", {"id": 0})
        fork_and_wait(client, executor)
        client.notify("withdraw", {"threadId": "parent", "requestId": 0})
        # The next request gets through only once the withdrawn one has let go of the client.
        client.notify("question", {"id": 1})
        question = opened.get(timeout=3)
        requests.questions.resolve("parent", question.id, QuestionResponse(answers={"name": ["Ada"]}))
        requests.approvals.resolve("parent", site_card.id, ApprovalDecision.approve_once)
        assert site.result(timeout=3) == {"decision": "accept"}
        assert opened.empty()


def test_a_command_whose_card_cannot_open_in_its_turn_gets_an_error_reply(tmp_path, monkeypatch):
    with connection(tmp_path) as (client, requests, opened, _, executor), ThreadPoolExecutor(1) as gateway:
        gateway.submit(requests.ask, SITE_METHOD, {"site": "example.net"})
        site_card = opened.get(timeout=3)
        client.notify("approval", {"id": 0})
        fork_and_wait(client, executor)
        deadline = time.monotonic() + 3
        while not requests.approvals._lines and time.monotonic() < deadline:
            time.sleep(0.005)

        def refuse(*_):
            raise OSError("disk unavailable")

        monkeypatch.setattr(requests.approvals, "_on_open", refuse)
        requests.approvals.resolve("parent", site_card.id, ApprovalDecision.approve_once)
        reply = received(client, executor)
        assert reply["id"] == 0 and "could not open" in reply["error"]["message"]


def test_queue_overflow_reports_a_retryable_error_and_preserves_the_queued_card(tmp_path, monkeypatch):
    monkeypatch.setattr(codex_client, "MAX_QUEUED_INPUTS", 1)
    with connection(tmp_path) as (client, requests, opened, _, executor):
        client.notify("question", {"id": 0})
        first = opened.get(timeout=3)
        client.notify("question", {"id": 1, "question": "Which color?"})
        client.notify("approval", {"id": 2})
        overflow = received(client, executor)
        assert overflow["id"] == 2
        assert "queue is full" in overflow["error"]["message"]
        fork_and_wait(client, executor)
        requests.questions.resolve("parent", first.id, QuestionResponse(answers={"name": ["Ada"]}))
        assert received(client, executor)["id"] == 0
        second = opened.get(timeout=3)
        assert second.questions[0].question == "Which color?"
        requests.questions.resolve("parent", second.id, QuestionResponse(answers={"name": ["blue"]}))
        assert received(client, executor)["id"] == 1
        assert opened.empty()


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
        assert closed.get(timeout=3) == ("parent", approval, "withdrawn", None)
        with pytest.raises(KeyError):
            requests.approvals.resolve("parent", approval.id, ApprovalDecision.approve_session)
        assert opened.empty()
        assert closed.empty()


def test_failed_sdk_stdin_close_reaps_the_app_server_it_started():
    client = LocalCodexClient(config=CodexConfig(), requests=Mock(spec=LocalEngineRequests))
    process = client._proc = Mock()
    process.poll.return_value = None
    process.wait.side_effect = [TimeoutExpired("app-server", 2), 0]
    process.stdin.close.side_effect = BrokenPipeError("peer closed its pipe")
    with pytest.raises(BrokenPipeError):
        client.close()
    assert client._proc is None
    process.kill.assert_called_once_with()
    assert process.wait.call_count == 2


def test_a_parked_reply_does_not_hold_the_approval_api_or_transport_close(tmp_path, monkeypatch):
    with connection(tmp_path) as (client, requests, opened, _, executor):
        client.notify("approval", {"id": 0})
        approval = opened.get(timeout=3)
        started, release = threading.Event(), threading.Event()
        sdk_write = CodexClient._write_message
        process = client._proc

        def park_reply(self, payload):
            if "result" in payload:
                started.set()
                release.wait(5)
            return sdk_write(self, payload)

        monkeypatch.setattr(CodexClient, "_write_message", park_reply)
        try:
            decision = executor.submit(requests.approvals.resolve, "parent", approval.id, ApprovalDecision.deny)
            assert started.wait(3)
            assert decision.result(timeout=1) == approval
            executor.submit(client.close).result(timeout=2)
            assert process.poll() is not None
        finally:
            release.set()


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


@pytest.mark.parametrize("delay", ["open", "withdrawal"])
def test_peer_withdrawal_rejects_a_late_grant_while_the_reader_routes_rpc(tmp_path, monkeypatch, delay):
    with connection(tmp_path) as (client, requests, opened, closed, executor):
        entered, release = threading.Event(), threading.Event()
        if delay == "open":
            begin = LocalEngineRequests.begin

            def hold_open(self, *args, **kwargs):
                handle = begin(self, *args, **kwargs)
                entered.set()
                assert release.wait(10)
                return handle

            # The card is already visible, but the worker has no handle yet.
            monkeypatch.setattr(LocalEngineRequests, "begin", hold_open)
        else:
            save = requests.approvals._on_close

            def hold_save(*args):
                entered.set()
                assert release.wait(10)
                save(*args)

            monkeypatch.setattr(requests.approvals, "_on_close", hold_save)

        try:
            client.notify("approval", {
                "id": 0, "command": "bash -lc 'git status'",
                "approvalParams": {"cwd": str(tmp_path), "proposedExecpolicyAmendment": ["git", "status"]},
            })
            approval = opened.get(timeout=3)
            assert approval.allow_session
            if delay == "open":
                assert entered.wait(3)
            client.notify("withdraw", {"threadId": "parent", "requestId": 0})
            if delay == "withdrawal":
                assert entered.wait(3)
            fork_and_wait(client, executor)
            with pytest.raises(KeyError):
                requests.approvals.resolve("parent", approval.id, ApprovalDecision.approve_session)
        finally:
            release.set()
        assert closed.get(timeout=3) == ("parent", approval, "withdrawn", None)


def test_failed_withdrawal_save_still_presents_and_answers_the_next_request(tmp_path, monkeypatch, caplog):
    with connection(tmp_path) as (client, requests, opened, _, executor):
        def fail_save(*_):
            raise ValueError("invalid stored history")

        monkeypatch.setattr(requests.approvals, "_on_close", fail_save)
        client.notify("approval", {"id": 0})
        first = opened.get(timeout=3)
        client.notify("question", {"id": 1})
        client.notify("withdraw", {"threadId": "parent", "requestId": 0})

        second = opened.get(timeout=3)
        with pytest.raises(KeyError):
            requests.approvals.resolve("parent", first.id, ApprovalDecision.approve_once)
        requests.questions.resolve("parent", second.id, QuestionResponse(answers={"name": ["Ada"]}))
        assert executor.submit(client.next_notification).result(timeout=3).method == "serverRequest/resolved"
        assert received(client, executor) == {"id": 1, "result": {"answers": {"name": {"answers": ["Ada"]}}}}
        assert "Could not save Codex input withdrawal (ValueError)" in caplog.text


def test_peer_withdrawal_releases_only_the_matching_wire_input(tmp_path):
    with connection(tmp_path) as (client, requests, opened, closed, executor):
        client.notify("approval", {"id": 0})
        first = opened.get(timeout=5)
        client.notify("question", {"id": 1})
        client.notify("approval", {"id": "next", "command": "git diff"})
        client.notify("withdraw", {"threadId": "other", "requestId": 0})
        client.notify("withdraw", {"threadId": "parent", "requestId": 1})
        fork_and_wait(client, executor)
        assert closed.empty() and opened.empty()
        client.notify("withdraw", {"threadId": "parent", "requestId": 0})
        assert closed.get(timeout=3)[1] == first
        with pytest.raises(KeyError):
            requests.approvals.resolve("parent", first.id, ApprovalDecision.approve_session)
        second = opened.get(timeout=3)
        assert "git diff" in second.detail
        requests.approvals.resolve("parent", second.id, ApprovalDecision.deny)
        for _ in range(3):
            assert executor.submit(client.next_notification).result(timeout=3).method == "serverRequest/resolved"
        # Only the second approval was answered on the wire.
        assert received(client, executor) == {"id": "next", "result": {"decision": "decline"}}


def test_a_patch_approval_names_the_files_of_the_item_started_before_it(tmp_path):
    command = {"type": "commandExecution", "id": "call-0", "command": "make"}
    with connection(tmp_path) as (client, requests, opened, _, _):
        client.notify("patch", {"id": 0, "itemId": "call-1", "items": [command, _patch_item("call-1")]})
        approval = opened.get(timeout=5)
        assert approval.grant.files == [
            ChangedFile(path="/outside/new.txt", kind="add"), ChangedFile(path="/repo/notes.py", kind="delete"),
            ChangedFile(path="/repo/lib/notes.py", kind="add"), ChangedFile(path="/repo/a.py", kind="update"),
            ChangedFile(path="/repo/old.txt", kind="delete"),
        ]
        requests.approvals.resolve("parent", approval.id, ApprovalDecision.deny)
        client.notify("patch", {"id": 1, "itemId": "call-1", "items": []})
        assert opened.get(timeout=5).grant is None


def test_the_client_keeps_only_the_latest_patches(tmp_path, monkeypatch):
    monkeypatch.setattr(codex_client, "KEPT_PATCHES", 1)
    with connection(tmp_path) as (client, _, opened, _, _):
        client.notify("patch", {"id": 0, "itemId": "call-1", "items": [_patch_item("call-1"), _patch_item("call-2")]})
        assert opened.get(timeout=5).grant is None


@pytest.mark.parametrize("item", [
    {"type": "commandExecution", "id": "c", "changes": [{"path": "/a", "kind": {"type": "add"}}]},
    {"type": "fileChange", "id": "c", "changes": [None, {"path": "/a"}, {"kind": {"type": "add"}}]},
    {"type": "fileChange", "id": "c"},
    None,
])
def test_an_item_without_file_changes_names_no_files(item):
    assert patch_files(item) == []


# Answers an interrupt only once nothing holds the reader.
STOP_PEER = """
import json
import sys

def send(message):
    print(json.dumps(message), flush=True)

for line in sys.stdin:
    msg = json.loads(line)
    if msg.get("method") == "ask":
        send({"id": "late", "method": "item/commandExecution/requestApproval",
              "params": {"threadId": "parent", "turnId": "t1", "itemId": "i1", "command": "make", "cwd": "/tmp"}})
    elif msg.get("method") == "turn/interrupt":
        send({"id": msg["id"], "result": {}})
"""


def test_an_approval_sent_after_stop_does_not_hold_the_interrupt(tmp_path):
    stopping = False
    opened = Queue()
    approvals = ApprovalBroker(
        lambda _, item: opened.put(item), lambda *_: None, lambda _: [], is_stopping=lambda _: stopping,
    )
    config = CodexConfig(cwd=str(tmp_path), launch_args_override=(sys.executable, "-u", "-c", STOP_PEER))
    client = PatchFilesCodexClient(
        config=config, approval_handler=lambda method, params: approvals.request("parent", method, params),
    )
    with ThreadPoolExecutor(max_workers=1) as executor:
        client.start()
        try:
            # Stop marks the task and clears open cards; Codex had already sent one more.
            stopping = True
            approvals.cancel_session("parent")
            client._write_message({"method": "ask"})
            interrupt = executor.submit(client._request_raw, "turn/interrupt", {"threadId": "parent", "turnId": "t1"})
            assert interrupt.result(timeout=5) == {}
            assert opened.empty()
        finally:
            approvals.cancel_session("parent")
            client.close()
