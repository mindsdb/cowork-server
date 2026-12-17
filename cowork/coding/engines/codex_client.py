"""Name a patch's files on the request to approve it."""
from __future__ import annotations

import json

from openai_codex.client import ApprovalHandler, CodexClient, CodexConfig
from openai_codex.models import JsonObject

from cowork.coding.approvals import FILE_CHANGE_METHOD, PATCH_FILES

#: Most patches need no approval, so the client keeps the files of only the latest few.
KEPT_PATCHES = 16
RAW_ITEM_METHOD = "rawResponseItem/completed"
_PATCH_HEADERS = {"*** Add File: ": "add", "*** Update File: ": "update", "*** Delete File: ": "delete"}
_MOVE_TO = "*** Move to: "


def patch_files(item: object) -> list[dict[str, str]]:
    """The files the model's ``apply_patch`` call writes, each with how the patch changes it, as Codex's raw item
    holds the call: freeform input, or JSON arguments with an ``input``. A move deletes its source and creates its
    destination. Any other item writes none."""
    if not isinstance(item, dict) or item.get("name") != "apply_patch":
        return []
    patch: object = None
    if item.get("type") == "custom_tool_call":
        patch = item.get("input")
    elif item.get("type") == "function_call":
        try:
            arguments = json.loads(item.get("arguments") or "")
        except (TypeError, ValueError):
            return []
        patch = arguments.get("input") if isinstance(arguments, dict) else None
    if not isinstance(patch, str):
        return []
    files: list[dict[str, str]] = []
    for line in patch.splitlines():
        if line.startswith(_MOVE_TO) and files and files[-1]["kind"] == "update":
            files[-1]["kind"] = "delete"
            files.append({"path": line.removeprefix(_MOVE_TO).strip(), "kind": "add"})
            continue
        for header, kind in _PATCH_HEADERS.items():
            if line.startswith(header):
                files.append({"path": line.removeprefix(header).strip(), "kind": kind})
    return [file for file in files if file["path"]]


class PatchFilesCodexClient(CodexClient):
    """A client that names a patch's files on the request to approve it. Codex asks to approve a patch outside the
    task's folder before it sends the patch's item, and its request names no files. A thread started with raw events
    (``CodexEngine``) sends the model's ``apply_patch`` call first, so this client keeps each call's files until its
    request arrives (``PATCH_FILES``). It passes no raw item on."""

    def __init__(self, *, config: CodexConfig, approval_handler: ApprovalHandler | None = None) -> None:
        super().__init__(config=config, approval_handler=approval_handler)
        self._patches: dict[str, list[dict[str, str]]] = {}

    def _read_message(self) -> JsonObject:
        # The SDK's one reader thread reads every message in order, so a call's raw item comes before its request.
        while True:
            message = super()._read_message()
            params = message.get("params")
            if message.get("method") == RAW_ITEM_METHOD:
                self._keep_patch(params.get("item") if isinstance(params, dict) else None)
                continue
            if message.get("method") == FILE_CHANGE_METHOD and "id" in message and isinstance(params, dict):
                files = self._patches.pop(params.get("itemId"), None) if isinstance(params.get("itemId"), str) else None
                if files:
                    params[PATCH_FILES] = files
            return message

    def _keep_patch(self, item: object) -> None:
        files = patch_files(item)
        call_id = item.get("call_id") if isinstance(item, dict) else None
        if not files or not isinstance(call_id, str):
            return
        self._patches[call_id] = files
        while len(self._patches) > KEPT_PATCHES:
            del self._patches[next(iter(self._patches))]
