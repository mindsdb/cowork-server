"""Exercise the pinned SDK's reader, requests, and writer over a stdio pipe."""
from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from queue import Queue

import pytest
from openai_codex.client import CodexConfig

from cowork.coding.approvals import ApprovalBroker
from cowork.coding.contracts import ApprovalDecision, ChangedFile
from cowork.coding.engines import codex_client
from cowork.coding.engines.codex_client import PatchFilesCodexClient, patch_files


# Echo each input reply as a notification to check its ID and wire payload.
PEER = """
import json
import sys

def send(message):
    print(json.dumps(message), flush=True)

for line in sys.stdin:
    msg = json.loads(line)
    method = msg.get("method")
    if method == "patch":
        for item in msg["params"]["items"]:
            send({"method": "rawResponseItem/completed",
                  "params": {"threadId": "parent", "turnId": "t1", "item": item}})
        send({"id": msg["params"]["id"], "method": "item/fileChange/requestApproval",
              "params": {"threadId": "parent", "turnId": "t1", "itemId": msg["params"]["itemId"]}})
    elif method == "exit":
        break
    elif "result" in msg or "error" in msg:
        send({"method": "test/inputReceived", "params": msg})
"""


@contextmanager
def connection(tmp_path):
    opened = Queue()
    approvals = ApprovalBroker(lambda _, item: opened.put(item), lambda *_: None, lambda _: [])
    config = CodexConfig(cwd=str(tmp_path), launch_args_override=(sys.executable, "-u", "-c", PEER))
    client = PatchFilesCodexClient(
        config=config, approval_handler=lambda method, params: approvals.request("parent", method, params),
    )
    with ThreadPoolExecutor(max_workers=1) as executor:
        client.start()
        try:
            yield client, approvals, opened, executor
        finally:
            # The SDK's reader waits in the broker while a card is open.
            approvals.cancel_session("parent")
            client.close()


def received(client, executor):
    notification = executor.submit(client.next_notification).result(timeout=3)
    assert notification.method == "test/inputReceived"
    return notification.payload.params


PATCH = """*** Begin Patch
*** Add File: /outside/new.txt
+stream
*** Update File: notes.py
*** Move to: lib/notes.py
@@
-a
+b
*** Delete File: old.txt
*** End Patch
"""


def _patch_call(call_id: str) -> dict:
    return {"type": "custom_tool_call", "name": "apply_patch", "call_id": call_id, "input": PATCH}


def test_a_patch_approval_names_the_files_of_the_call_the_model_sent_before_it(tmp_path):
    shell = {"type": "function_call", "name": "shell", "call_id": "call-0", "arguments": "{}"}
    with connection(tmp_path) as (client, approvals, opened, executor):
        client.notify("patch", {"id": 0, "itemId": "call-1", "items": [shell, _patch_call("call-1")]})
        approval = opened.get(timeout=5)
        assert approval.grant.files == [
            ChangedFile(path="/outside/new.txt", kind="add"), ChangedFile(path="notes.py", kind="delete"),
            ChangedFile(path="lib/notes.py", kind="add"), ChangedFile(path="old.txt", kind="delete"),
        ]
        approvals.resolve("parent", approval.id, ApprovalDecision.deny)
        # The client passes no raw item on: the next notification is the reply's echo.
        assert received(client, executor) == {"id": 0, "result": {"decision": "decline"}}
        client.notify("patch", {"id": 1, "itemId": "call-1", "items": []})
        assert opened.get(timeout=5).grant is None


def test_the_client_keeps_only_the_latest_patches(tmp_path, monkeypatch):
    monkeypatch.setattr(codex_client, "KEPT_PATCHES", 1)
    with connection(tmp_path) as (client, _, opened, _):
        client.notify("patch", {"id": 0, "itemId": "call-1", "items": [_patch_call("call-1"), _patch_call("call-2")]})
        assert opened.get(timeout=5).grant is None


@pytest.mark.parametrize(("item", "files"), [
    ({"type": "function_call", "name": "apply_patch", "call_id": "c",
      "arguments": '{"input": "*** Begin Patch\\n*** Delete File: a.txt\\n*** End Patch"}'},
     [{"path": "a.txt", "kind": "delete"}]),
    ({"type": "function_call", "name": "apply_patch", "call_id": "c", "arguments": "not json"}, []),
    ({"type": "function_call", "name": "apply_patch", "call_id": "c", "arguments": '["*** Add File: a.txt"]'}, []),
    ({"type": "custom_tool_call", "name": "exec", "call_id": "c", "input": "*** Add File: a.txt"}, []),
    ({"type": "custom_tool_call", "name": "apply_patch", "call_id": "c", "input": "*** Add File:   \n"}, []),
    ({"type": "message", "role": "assistant", "content": []}, []),
    (None, []),
])
def test_a_patch_call_names_the_files_it_writes(item, files):
    assert patch_files(item) == files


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
