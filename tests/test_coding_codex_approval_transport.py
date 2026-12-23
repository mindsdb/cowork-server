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
            send({"method": "item/started",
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


def _patch_item(item_id: str) -> dict:
    return {"type": "fileChange", "id": item_id, "status": "inProgress", "changes": [
        {"path": "/outside/new.txt", "kind": {"type": "add"}, "diff": "stream\n"},
        {"path": "/repo/notes.py", "kind": {"type": "update", "move_path": "/repo/lib/notes.py"}, "diff": "@@\n-a\n+b\n"},
        {"path": "/repo/a.py", "kind": {"type": "update", "move_path": None}, "diff": "@@\n-a\n+b\n"},
        {"path": "/repo/old.txt", "kind": {"type": "delete"}, "diff": "old\n"},
    ]}


def test_a_patch_approval_names_the_files_of_the_item_started_before_it(tmp_path):
    command = {"type": "commandExecution", "id": "call-0", "command": "make"}
    with connection(tmp_path) as (client, approvals, opened, _):
        client.notify("patch", {"id": 0, "itemId": "call-1", "items": [command, _patch_item("call-1")]})
        approval = opened.get(timeout=5)
        assert approval.grant.files == [
            ChangedFile(path="/outside/new.txt", kind="add"), ChangedFile(path="/repo/notes.py", kind="delete"),
            ChangedFile(path="/repo/lib/notes.py", kind="add"), ChangedFile(path="/repo/a.py", kind="update"),
            ChangedFile(path="/repo/old.txt", kind="delete"),
        ]
        approvals.resolve("parent", approval.id, ApprovalDecision.deny)
        client.notify("patch", {"id": 1, "itemId": "call-1", "items": []})
        assert opened.get(timeout=5).grant is None


def test_the_client_keeps_only_the_latest_patches(tmp_path, monkeypatch):
    monkeypatch.setattr(codex_client, "KEPT_PATCHES", 1)
    with connection(tmp_path) as (client, _, opened, _):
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
