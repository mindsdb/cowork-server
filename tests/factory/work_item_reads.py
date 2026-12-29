"""Read ``work_item_get`` whole, as an agent does: the first answer, then one call with each ``next`` cursor until
``next`` is null, with each field's parts joined in order.

A read takes ``call``, which sends one call with its arguments and answers the text of a result that is no error, so
the same read runs over MCP (``mcp_call``) and through a tool's own ``respond``.
"""

import json
from collections.abc import Awaitable, Callable
from copy import deepcopy

from tests.factory import test_factory_mcp as mcp

#: The fields whose text ``work_item_get`` sends in parts, each with the key that holds its text, in the order the
#: agent joins them.
PARTED = {"user_story": "markdown", "sent_back_draft": "draft", "signed_draft": "draft", "request": "markdown"}

Call = Callable[[dict], Awaitable[str]]


def mcp_call(client, token) -> Call:
    """One ``work_item_get`` call over MCP as the agent ``token`` names, answering the text it receives, before any
    JSON is read from it."""

    async def call(arguments: dict) -> str:
        result = (await mcp.rpc(client, token, "tools/call", name="work_item_get", arguments=arguments))["result"]
        assert not result["isError"], result
        return result["content"][0]["text"]

    return call


async def answer_texts(call: Call, work_item_id: str, *, cursor: str | None = None) -> list[str]:
    """The text of each answer of one read, from its first part, or from ``cursor`` on."""
    texts = []
    while True:
        texts.append(await call({"work_item_id": work_item_id, **({} if cursor is None else {"cursor": cursor})}))
        cursor = json.loads(texts[-1])["next"]
        if cursor is None:
            return texts
        assert len(texts) < 200, "the read never ends"


def joined(answers: list[dict]) -> dict:
    """The first answer of one read with the parts of the User story's Markdown and of each draft joined in order, as the
    agent joins them, and next null. Each later answer holds work_item_id, next and only the fields it continues, and
    its User story carries the first answer's version and any trust mark."""
    whole = deepcopy(answers[0])
    for part in answers[1:]:
        assert part.keys() <= {"work_item_id", "next", *PARTED}, part.keys()
        assert part["work_item_id"] == whole["id"]
        assert list(part) == [key for key in ("work_item_id", "next", *PARTED) if key in part]
        for field, key in PARTED.items():
            if field not in part:
                continue
            if field == "user_story":
                assert part[field].keys() == whole[field].keys()
            kept = {name: value for name, value in part[field].items() if name != key}
            assert kept == {name: whole[field][name] for name in kept}, field
            whole[field][key] += part[field][key]
    whole["next"] = None
    return whole


async def read_whole(call: Call, work_item_id: str) -> dict:
    """``work_item_get``'s answer with every part read and joined (``joined``). A test that compares a User story or a draft
    past one part's budget reads it here."""
    return joined([json.loads(text) for text in await answer_texts(call, work_item_id)])
