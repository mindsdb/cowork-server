"""Name a patch's files on the request to approve it."""
from __future__ import annotations

from openai_codex.client import ApprovalHandler, CodexClient, CodexConfig
from openai_codex.models import JsonObject

from cowork.coding.approvals import FILE_CHANGE_METHOD, PATCH_FILES

#: Most patches need no approval, so the client keeps the files of only the latest few.
KEPT_PATCHES = 16
ITEM_STARTED_METHOD = "item/started"


def patch_files(item: object) -> list[dict[str, str]]:
    """The files a ``fileChange`` item writes, each with how the patch changes it. A move deletes its source and
    creates its destination. Any other item writes none."""
    if not isinstance(item, dict) or item.get("type") != "fileChange":
        return []
    files: list[dict[str, str]] = []
    for change in item.get("changes") or []:
        kind = change.get("kind") if isinstance(change, dict) else None
        if not isinstance(kind, dict) or not isinstance(change.get("path"), str):
            continue
        moved_to = kind.get("move_path")
        if isinstance(moved_to, str) and moved_to:
            files += [{"path": change["path"], "kind": "delete"}, {"path": moved_to, "kind": "add"}]
        else:
            files.append({"path": change["path"], "kind": kind.get("type")})
    return files


class PatchFilesCodexClient(CodexClient):
    """A client that names a patch's files on the request to approve it. Codex's request names no files, but it starts
    the patch's item, which does, before it asks. This client keeps each item's files until its request arrives
    (``PATCH_FILES``)."""

    def __init__(self, *, config: CodexConfig, approval_handler: ApprovalHandler | None = None) -> None:
        super().__init__(config=config, approval_handler=approval_handler)
        self._patches: dict[str, list[dict[str, str]]] = {}

    def _read_message(self) -> JsonObject:
        # The SDK's one reader thread reads every message in order, so a patch's item comes before its request.
        message = super()._read_message()
        params = message.get("params")
        if not isinstance(params, dict):
            return message
        if message.get("method") == ITEM_STARTED_METHOD:
            self._keep_patch(params.get("item"))
        elif message.get("method") == FILE_CHANGE_METHOD and "id" in message and isinstance(params.get("itemId"), str):
            files = self._patches.pop(params["itemId"], None)
            if files:
                params[PATCH_FILES] = files
        return message

    def _keep_patch(self, item: object) -> None:
        files = patch_files(item)
        item_id = item.get("id") if isinstance(item, dict) else None
        if not files or not isinstance(item_id, str):
            return
        self._patches[item_id] = files
        while len(self._patches) > KEPT_PATCHES:
            del self._patches[next(iter(self._patches))]
