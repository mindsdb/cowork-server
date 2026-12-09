"""Accept the desktop window's decision for a Factory ask."""

import asyncio
from functools import partial
from typing import Literal

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import AwareDatetime, BaseModel

from cowork.api.v1.permissions import WindowProof, require
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.ask_answers import AnswerItem, AskError, PermissionAnswer, QuestionAnswer
from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.ask_hunks import QuestionHunks, read_question_hunks
from cowork.factory.ask_ids import decode_ask_id
from cowork.factory.engine_plan_go import reconcile_writer_now
from cowork.factory.first_start import FactoryStartPick
from cowork.factory.handoff_answers import (
    HANDOFF_DECISIONS, CoordinatorProposalLink, FactoryPlanAnswer, HandoffAnswer, HandoffStart, answer_gate,
)
from cowork.factory.memory_change_asks import MemoryChangeAnswer, MemoryChangeDiff, read_diff
from cowork.factory.rule_decisions import RuleAnswer, RuleChoice, RuleSource, source, undo
from cowork.factory.start_box import FactoryProposalNotNow, FactoryProposalStart
from cowork.factory.start_routes import start_owner

router = APIRouter()


class AnswerReceipt(BaseModel):
    ask_id: str
    state: Literal["open", "answered"]
    sent_at: AwareDatetime | None = None


@router.get("/asks/{ask_id}/hunks", dependencies=[Depends(require(WindowProof))], response_model=QuestionHunks)
def get_question_hunks(
    ask_id: str, request: Request, response: Response, id_encoding: Literal["base64url"] | None = None,
) -> QuestionHunks | JSONResponse:
    owner = start_owner(request=request)
    target = decode_ask_id(ask_id, id_encoding)
    if target is None:
        raise HTTPException(status_code=422, detail="Invalid encoded ask ID")
    response.headers["Cache-Control"] = "no-store"
    try:
        return read_question_hunks(db_uri=get_app_settings().database.uri, owner=owner, ask_id=target)
    except AskError as error:
        return JSONResponse(error.body, status_code=error.status_code, headers={"Cache-Control": "no-store"})


@router.get("/asks/{ask_id}/memory-change/diff", dependencies=[Depends(require(WindowProof))], response_model=MemoryChangeDiff)
def get_memory_change_diff(
    ask_id: str, external_version_id: str, request: Request, response: Response,
    id_encoding: Literal["base64url"] | None = None,
) -> MemoryChangeDiff | JSONResponse:
    owner = start_owner(request=request)
    target = decode_ask_id(ask_id, id_encoding)
    if target is None:
        raise HTTPException(status_code=422, detail="Invalid encoded ask ID")
    response.headers["Cache-Control"] = "no-store"
    try:
        return read_diff(db_uri=get_app_settings().database.uri, owner=owner, ask_id=target,
                         external_version_id=external_version_id)
    except AskError as error:
        return JSONResponse(error.body, status_code=error.status_code, headers={"Cache-Control": "no-store"})


def _answer_schema() -> dict:
    # Embed the nested item so it resolves inside the complete OpenAPI document.
    question = QuestionAnswer.model_json_schema()
    question.pop("$defs")
    question["properties"]["answers"]["items"] = AnswerItem.model_json_schema()
    first = FactoryProposalStart.model_json_schema()
    handoff_start = HandoffStart.model_json_schema()
    for proposal in (first, handoff_start):
        proposal.pop("$defs")
        proposal["properties"]["pick"] = FactoryStartPick.model_json_schema()
    handoff_start["properties"]["coordinator_proposal"]["anyOf"][0] = CoordinatorProposalLink.model_json_schema()
    # A Start specifying the memory level can match both proposal shapes, and
    # a coordinator's proposal's Not now matches a hand-off's. The stored
    # opening selects which contract applies.
    rules = RuleAnswer.model_json_schema()
    rules.pop("$defs")
    rules["properties"]["items"]["items"] = RuleChoice.model_json_schema()
    retry = {"type": "object", "properties": {"retry": {"const": True, "type": "boolean"}},
             "required": ["retry"], "additionalProperties": False}
    return {"anyOf": [
        PermissionAnswer.model_json_schema(), question, HandoffAnswer.model_json_schema(),
        FactoryPlanAnswer.model_json_schema(), first, FactoryProposalNotNow.model_json_schema(), handoff_start,
        rules, retry, MemoryChangeAnswer.model_json_schema(),
    ]}


@router.post(
    "/asks/{ask_id}/answer", dependencies=[Depends(require(WindowProof))],
    response_model=AnswerReceipt, response_model_exclude_none=True,
    openapi_extra={"requestBody": {"required": True, "content": {
        "application/json": {"schema": _answer_schema(), "examples": {
            "first_start": {"summary": "Start a first-agent proposal", "value": {
                "decision": "start", "opened_seq": 1, "memory_level": "normal",
                "pick": {"harness": "claude_code", "model": "sonnet", "effort": "high", "ultracode": False},
            }},
            "handoff_start": {"summary": "Start an edited next-agent proposal", "value": {
                "decision": "start", "opened_seq": 2, "start_line": "Read the revised work item.",
                "pick": {"harness": "codex_engine", "model": "gpt", "effort": "medium", "ultracode": False},
            }},
            "handoff_start_from_a_coordinator_proposal": {
                "summary": "Start a next agent from a coordinator proposal's card, with the line that card shows",
                "value": {
                    "decision": "start", "opened_seq": 2, "start_line": "Answer the question in the work item.",
                    "pick": {"harness": "claude_code", "model": "sonnet", "effort": "high", "ultracode": False},
                    "coordinator_proposal": {"ask_id": "ask-proposal", "opened_seq": 5},
                },
            },
            "factory_plan": {"value": {"decision": "approve_review_edits", "opened_seq": 3}},
            "permission": {"value": {"decision": "allow_once"}},
            "question": {"value": {"answers": [{"index": 0, "values": ["Continue"]}]}},
            "not_now": {"value": {"decision": "not_now", "opened_seq": 12}},
        }},
    }}},
)
async def answer_ask(
    ask_id: str, request: Request, background: BackgroundTasks, id_encoding: Literal["base64url"] | None = None,
) -> AnswerReceipt | JSONResponse:
    """The broker validates the answer against the stored ask, after the window proof check."""
    target = decode_ask_id(ask_id, id_encoding)
    if target is None:
        raise HTTPException(status_code=422, detail="Invalid encoded ask ID")
    try:
        body = await request.json()
    except (ValueError, RecursionError):
        raise HTTPException(status_code=422, detail="Invalid answer for this ask") from None
    db_uri = get_app_settings().database.uri
    try:
        if isinstance(body, dict) and body.get("decision") in HANDOFF_DECISIONS:
            owner = start_owner(request=request)
            ask = await asyncio.to_thread(answer_gate, db_uri=db_uri, owner=owner, ask_id=target, body=body)
            if ask.kind == "plan_review" and ask.harness == "codex_engine" and ask.session_id:
                # After the response: the go is recorded, and starting the turn closes and reopens the engine.
                background.add_task(reconcile_writer_now, db_uri=db_uri, session_id=ask.session_id)
        else:
            broker = get_ask_broker(db_uri=db_uri)
            ask = await asyncio.to_thread(broker.answer, ask_id=target, body=body, owner_for_mcp=partial(start_owner, request=request))
    except AskError as error:
        return JSONResponse(error.body, status_code=error.status_code)
    return AnswerReceipt(ask_id=ask.ask_id, state=ask.state, sent_at=ask.sent_at)


@router.post("/asks/{ask_id}/undo", dependencies=[Depends(require(WindowProof))], response_model=AnswerReceipt,
             response_model_exclude_none=True)
def undo_rule_card(ask_id: str, request: Request, id_encoding: Literal["base64url"] | None = None):
    owner = start_owner(request=request)
    target = decode_ask_id(ask_id, id_encoding)
    if target is None:
        raise HTTPException(status_code=422, detail="Invalid encoded ask ID")
    try:
        ask = undo(db_uri=get_app_settings().database.uri, owner=owner, ask_id=target)
    except AskError as error:
        return JSONResponse(error.body, status_code=error.status_code)
    return AnswerReceipt(ask_id=ask.ask_id, state=ask.state)


@router.get("/asks/{ask_id}/rules/{index}/source", dependencies=[Depends(require(WindowProof))], response_model=RuleSource)
def rule_quote_source(ask_id: str, index: int, request: Request, response: Response,
                      id_encoding: Literal["base64url"] | None = None):
    owner = start_owner(request=request)
    target = decode_ask_id(ask_id, id_encoding)
    if target is None:
        raise HTTPException(status_code=422, detail="Invalid encoded ask ID")
    response.headers["Cache-Control"] = "no-store"
    try:
        return source(db_uri=get_app_settings().database.uri, owner=owner, ask_id=target, index=index)
    except AskError as error:
        return JSONResponse(error.body, status_code=error.status_code, headers={"Cache-Control": "no-store"})
