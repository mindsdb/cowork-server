"""The private route ``cowork-mcp hooks`` relays a hosted Codex tab's ``permission_request`` calls to."""

import asyncio
from typing import Literal

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, ValidationError
from starlette.requests import ClientDisconnect
from starlette.responses import JSONResponse

from cowork.capability_tokens import CapabilityRecord
from cowork.factory.codex_permission_asks import PermissionCall, codex_permissions, permission_ask_id
from cowork.factory.credentials import MCP_HOOKS_PATH
from cowork.factory.event_stream import append_event
from cowork.factory.events import SecurityDenied, SecurityDeniedData
from cowork.factory.mcp import parse_question_request, read_rpc_message, rpc_error
from cowork.factory.mcp_bridge import (
    HOOKS_PERMISSION_TOOL, QUESTION_DELIVERED, QUESTION_DISCONNECTED, QUESTION_RECEIPT_HEADER,
)
from cowork.streaming.disconnect import DisconnectWatch

router = APIRouter()

#: The refusal a call gets when its token is another harness's.
WRONG_AGENT = "wrong_agent"


class TextContent(BaseModel):
    type: Literal["text"] = "text"
    text: str


class CallToolResult(BaseModel):
    """A ``permission_request`` call's result: the hook output Codex reads, as one text, or the refusal."""

    content: list[TextContent]
    isError: bool = False


#: The result that decides nothing, so Codex asks in its own tab: the bridge's ``NO_DECISION``.
NO_DECISION_RESULT = CallToolResult(content=[TextContent(text="")])


def _result(request_id: int | str, result: CallToolResult, headers: dict[str, str] | None = None) -> JSONResponse:
    return JSONResponse({"jsonrpc": "2.0", "id": request_id, "result": result.model_dump()}, headers=headers)


async def refuse_wrong_agent(request: Request, capability: CapabilityRecord) -> None:
    """Record that an agent of another harness called this private route, as one ``security.denied`` event."""
    scope = capability.scope
    assert scope is not None
    await asyncio.to_thread(
        append_event,
        db_uri=scope.db_uri,
        event=SecurityDenied(
            user_id=scope.user_id, project_id=scope.project_id, session_id=capability.session_id,
            work_item_id=scope.work_item_id, harness=scope.harness, source="sidecar",
            data=SecurityDeniedData(route=request.url.path, reason=WRONG_AGENT),
        ),
    )


@router.post(MCP_HOOKS_PATH)
async def receive_permission_call(request: Request) -> Response:
    # SocketCapabilityMiddleware resolves the session's mcp token before any body is read.
    capability: CapabilityRecord = request.state.capability
    scope = capability.scope
    assert scope is not None
    message = await read_rpc_message(request)
    if isinstance(message, JSONResponse):
        return message

    permissions = codex_permissions(db_uri=scope.db_uri)
    if message.id is None:
        if message.method in {"notifications/cancelled", QUESTION_DISCONNECTED, QUESTION_DELIVERED} and scope.harness == "codex_tab":
            original = parse_question_request(request, message.params.get("requestId"))
            if original is not None:
                ask_id = permission_ask_id(scope=scope, session_id=capability.session_id, client=original.client,
                                           request_id=original.request_id)
                if message.method == QUESTION_DELIVERED:
                    receipt = message.params.get("receipt")
                    if isinstance(receipt, str):
                        await asyncio.to_thread(permissions.confirm, ask_id=ask_id, receipt=receipt)
                else:
                    await asyncio.to_thread(permissions.release, ask_id=ask_id)
        return Response(status_code=202)

    if message.method != "tools/call":
        return rpc_error(message.id, -32601, "Method not found")
    if message.params.get("name") != HOOKS_PERMISSION_TOOL["name"]:
        return rpc_error(message.id, -32602, "Unknown tool")
    if scope.harness != "codex_tab":
        await refuse_wrong_agent(request, capability)
        return _result(message.id, CallToolResult(content=[TextContent(text=WRONG_AGENT)], isError=True))
    original = parse_question_request(request, message.id)
    try:
        call = PermissionCall.model_validate(message.params)
    except ValidationError:
        call = None
    if original is None or call is None:
        # Codex asks in its tab, and no card opens.
        return _result(message.id, NO_DECISION_RESULT)

    ask_id = permission_ask_id(scope=scope, session_id=capability.session_id, client=original.client,
                               request_id=original.request_id)
    watch = DisconnectWatch(request.receive)
    try:
        outcome = await watch.prepare(permissions.ask(capability=capability, call=call, ask_id=ask_id))
    except ClientDisconnect:
        # The bridge went away mid-call, so Codex shows its own prompt.
        await asyncio.to_thread(permissions.release, ask_id=ask_id)
        return _result(message.id, NO_DECISION_RESULT)
    except asyncio.CancelledError:
        # The private listener cancels ongoing requests during graceful shutdown.
        await asyncio.to_thread(permissions.release, ask_id=ask_id)
        raise
    finally:
        await watch.close()
    headers = {QUESTION_RECEIPT_HEADER: outcome.receipt} if outcome.receipt is not None else None
    return _result(message.id, CallToolResult(content=[TextContent(text=outcome.text)]), headers)
