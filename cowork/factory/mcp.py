"""JSON-RPC requests for the private Factory MCP endpoint."""

import asyncio
import math
import re
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.requests import ClientDisconnect
from starlette.responses import JSONResponse

from cowork.factory.credentials import MAIL_WAIT_PATH, MCP_PATH, MCP_TOKEN_HEADER
from cowork.factory.contract import LINEAR_WRITE_TOOLS
from cowork.factory.mail_wake import MailWaitAnswer, confirm_wake_receipt, wait_for_idle_mail
from cowork.factory.mcp_bridge import (
    MAIL_RECEIPT_HEADER, MAX_MESSAGE_BYTES, QUESTION_DELIVERED, QUESTION_DISCONNECTED, QUESTION_RECEIPT_HEADER, QUESTION_RECEIPTS_SUPPORTED,
    TOOL_TIMEOUT_HEADER, initialize_result,
)
from cowork.factory.draft_prs import draft_pr_calls
from cowork.factory.mcp_questions import QuestionRequest, question_calls
from cowork.factory.mcp_tools import ASK_USER, MEMORY_PROPOSE, PR_CREATE_DRAFT, REPOSITORY_ADD, TOOLS
from cowork.factory.repository_asks import repository_add_calls
from cowork.factory.memory_instructions import MEMORY_PROPOSAL_INSTRUCTION
from cowork.streaming.disconnect import DisconnectWatch

router = APIRouter()


class RpcMessage(BaseModel):
    model_config = ConfigDict(strict=True)

    jsonrpc: Literal["2.0"]
    id: int | str | None = None
    method: str
    params: dict[str, Any] = Field(default_factory=dict)


class ToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    meta: dict[str, Any] | None = Field(default=None, alias="_meta")


def rpc_error(request_id: int | str | None, code: int, message: str) -> JSONResponse:
    return JSONResponse({"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}})


async def read_rpc_message(request: Request) -> RpcMessage | JSONResponse:
    """The request's JSON-RPC message, read up to ``MAX_MESSAGE_BYTES`` (413 above it), or the error that answers a
    body that isn't one: a parse error, or an invalid request such as one whose ``id`` is null."""
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_MESSAGE_BYTES:
            raise HTTPException(status_code=413, detail="MCP message is too large")
        body.extend(chunk)
    try:
        message = RpcMessage.model_validate_json(body)
    except ValidationError as exc:
        if exc.errors(include_input=False)[0]["type"] == "json_invalid":
            return rpc_error(None, -32700, "Parse error")
        return rpc_error(None, -32600, "Invalid request")
    if message.id is None and "id" in message.model_fields_set:
        return rpc_error(None, -32600, "Invalid request")
    return message


def parse_question_request(request: Request, request_id: object) -> QuestionRequest | None:
    client = request.headers.get("X-Cowork-MCP-Client")
    retry = request.headers.get("X-Cowork-MCP-Retry")
    if isinstance(request_id, bool) or not isinstance(request_id, (int, str)):
        return None
    if client is None or not re.fullmatch(r"[0-9a-f]{32}", client):
        return None
    if retry is not None and retry != "1":
        return None
    stamp = request.headers.get("X-Cowork-MCP-Started-At")
    try:
        started_at = float(stamp) if stamp is not None else None
    except ValueError:
        return None
    if started_at is not None and (not math.isfinite(started_at) or started_at <= 0):
        return None
    declared = request.headers.get(TOOL_TIMEOUT_HEADER, "")
    # An unreadable declaration reads as none, so the question keeps its ten minutes.
    tool_timeout = int(declared) if re.fullmatch(r"[0-9]{1,9}", declared) else None
    return QuestionRequest(client=client, request_id=request_id, retry=retry is not None, started_at=started_at,
                           tool_timeout=tool_timeout)


@router.post(MAIL_WAIT_PATH, response_model_exclude_none=True)
async def receive_mail_wait(request: Request) -> MailWaitAnswer:
    # The socket middleware bound the caller to its own session before dispatch.
    if (receipt := request.headers.get(MAIL_RECEIPT_HEADER)) is not None:
        if not re.fullmatch("[0-9a-f]{32}", receipt):
            raise HTTPException(status_code=422, detail="Invalid mail receipt")
        await asyncio.to_thread(confirm_wake_receipt, capability=request.state.capability,
                                token=request.headers[MCP_TOKEN_HEADER], receipt=receipt)
        return MailWaitAnswer()
    watch = DisconnectWatch(request.receive)
    try:
        return await watch.prepare(wait_for_idle_mail(capability=request.state.capability, token=request.headers[MCP_TOKEN_HEADER]))
    except (ClientDisconnect, asyncio.CancelledError):
        return MailWaitAnswer()
    finally:
        await watch.close()


@router.post(MCP_PATH)
async def receive_mcp(request: Request) -> Response:
    # SocketCapabilityMiddleware resolves this before any body is read.
    capability = request.state.capability
    message = await read_rpc_message(request)
    if isinstance(message, JSONResponse):
        return message

    if message.id is None:
        if message.method in {"notifications/cancelled", QUESTION_DISCONNECTED, QUESTION_DELIVERED} and ASK_USER.allows(capability.scope):
            original = parse_question_request(request, message.params.get("requestId"))
            if original is not None:
                calls = question_calls(db_uri=capability.scope.db_uri)
                call_id = original.ask_id(scope=capability.scope, session_id=capability.session_id)
                if message.method == QUESTION_DELIVERED:
                    receipt = message.params.get("receipt")
                    if isinstance(receipt, str):
                        await asyncio.to_thread(calls.confirm, call_id=call_id, receipt=receipt)
                else:
                    await asyncio.to_thread(calls.cancel, call_id=call_id, disconnected=message.method == QUESTION_DISCONNECTED)
        if message.method in {"notifications/cancelled", QUESTION_DISCONNECTED} and PR_CREATE_DRAFT.allows(capability.scope):
            original = parse_question_request(request, message.params.get("requestId"))
            if original is not None:
                call_id = original.ask_id(scope=capability.scope, session_id=capability.session_id)
                await asyncio.to_thread(draft_pr_calls(db_uri=capability.scope.db_uri).cancel, call_id=call_id,
                                        disconnected=message.method == QUESTION_DISCONNECTED)
        if message.method in {"notifications/cancelled", QUESTION_DISCONNECTED} and REPOSITORY_ADD.allows(capability.scope):
            original = parse_question_request(request, message.params.get("requestId"))
            if original is not None:
                call_id = original.ask_id(scope=capability.scope, session_id=capability.session_id)
                await asyncio.to_thread(repository_add_calls(db_uri=capability.scope.db_uri).cancel, call_id=call_id,
                                        disconnected=message.method == QUESTION_DISCONNECTED)
        if message.method in {"notifications/cancelled", QUESTION_DISCONNECTED} and any(
            tool.allows(capability.scope) for name in LINEAR_WRITE_TOOLS if (tool := TOOLS.get(name)) is not None
        ):
            from cowork.factory.linear_writes import cancel

            original = parse_question_request(request, message.params.get("requestId"))
            if original is not None:
                call_id = original.ask_id(scope=capability.scope, session_id=capability.session_id)
                await asyncio.to_thread(cancel, db_uri=capability.scope.db_uri, call_id=call_id,
                                        disconnected=message.method == QUESTION_DISCONNECTED)
        return Response(status_code=202)

    headers = {}
    supports_receipts = request.headers.get(QUESTION_RECEIPTS_SUPPORTED) == "1"
    match message.method:
        case "initialize":
            result = initialize_result(requested=message.params.get("protocolVersion"))
            if MEMORY_PROPOSE.allows(capability.scope):
                result["instructions"] = MEMORY_PROPOSAL_INSTRUCTION
        case "ping":
            result = {}
        case "tools/list":
            result = {"tools": [tool.definition() for tool in TOOLS.values()
                                if tool.allows(capability.scope) and (tool is not ASK_USER or supports_receipts)]}
        case "tools/call":
            try:
                call = ToolCall.model_validate(message.params)
            except ValidationError:
                return rpc_error(message.id, -32602, "Invalid params")
            tool = TOOLS.get(call.name)
            if tool is None:
                return rpc_error(message.id, -32602, "Unknown tool")
            question_request = None
            if tool is PR_CREATE_DRAFT or tool is REPOSITORY_ADD or tool.name in LINEAR_WRITE_TOOLS:
                # The request's identity lets a cancel withdraw the call's ask, and its start stamp bounds the wait.
                question_request = parse_question_request(request, message.id)
                if question_request is None:
                    detail = ("Invalid draft PR request" if tool is PR_CREATE_DRAFT
                              else "Invalid repository request" if tool is REPOSITORY_ADD else "Invalid Linear request")
                    return rpc_error(message.id, -32602, detail)
            elif tool is ASK_USER:
                if not supports_receipts:
                    return rpc_error(message.id, -32602, "Restart the Cowork MCP bridge to ask a question")
                question_request = parse_question_request(request, message.id)
                if question_request is None:
                    return rpc_error(message.id, -32602, "Invalid question request")
            try:
                result = await tool.respond(capability=capability, arguments=call.arguments, request=question_request)
                if question_request is not None and question_request.receipt is not None:
                    headers[QUESTION_RECEIPT_HEADER] = question_request.receipt
            except asyncio.CancelledError:
                if question_request is None or tool is not ASK_USER:
                    raise
                # The private listener cancels ongoing requests during graceful shutdown. Let the
                # bridge reconnect and check whether recovery withdrew this particular question.
                return Response(status_code=503)
        case _:
            return rpc_error(message.id, -32601, "Method not found")
    return JSONResponse({"jsonrpc": "2.0", "id": message.id, "result": result}, headers=headers)
