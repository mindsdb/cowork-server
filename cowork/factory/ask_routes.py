"""Accept the desktop window's decision for a Factory ask."""

import asyncio
import logging
from functools import partial
from typing import Annotated, Literal

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse
from pydantic import AwareDatetime, BaseModel, Field

from cowork.api.v1.permissions import WindowProof, require
from cowork.common.logger import log_context
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.anton_asks import MORE_TIME_SECONDS, more_time_target, record_more_time, seconds_left
from cowork.factory.anton_ticket_line import send_anton_ticket_lines
from cowork.agent_warmup import request_agent_warmup
from cowork.factory.ask_answers import (
    AnswerItem, AskError, KeptDismiss, LinearNoTicketAnswer, LinearTicketAnswer, PermissionAnswer, PlanAnswer,
    QuestionAnswer, ReachesPeopleAnswer,
)
from cowork.factory.ask_broker import AnswerConflict, get_ask_broker, hook_plan_ask, refuse_chat_answers
from cowork.factory.tray_reopen import record_reopen_go, writer_reopen_ask
from cowork.factory.ask_hunks import QuestionHunks, read_question_hunks
from cowork.factory.ask_ids import decode_ask_id
from cowork.factory.change_decisions import ChangeAnswer, ChangeChoice
from cowork.factory.contract import ASK_MORE_TIME_PATH, FACTORY_ANSWERS_PATH
from cowork.factory.engine_kept_line import send_engine_kept_line, sends_kept_line
from cowork.factory.engine_plan_go import reconcile_writer_now
from cowork.factory.environment import factory_owner_user_id
from cowork.factory.first_start import FactoryStartPick
from cowork.factory.handoff_answers import (
    HANDOFF_DECISIONS, CoordinatorProposalLink, FactoryPlanAnswer, HandoffAnswer, HandoffStart, SkillStopAnswer, answer_gate,
)
from cowork.factory.launch_routes import factory_route
from cowork.factory.memory_change_asks import MemoryChangeAnswer, MemoryChangeDiff, read_diff
from cowork.factory.notifier import notifier_for
from cowork.factory.plan_picks import approval_restarts
from cowork.factory.rule_decisions import RuleAnswer, RuleChoice, RuleSource, source, undo
from cowork.factory.schemas import AnswerHistory, AnswerHistoryQuery
from cowork.factory.send_record_contracts import KeptAnswerLine, KeptAskAgain
from cowork.factory.sign_off_line import continues, send_engine_sign_off_line_now
from cowork.factory.snapshot import read_answer_history
from cowork.factory.start_box import FactoryProposalNotNow, FactoryProposalStart
from cowork.factory.start_routes import start_owner
from cowork.streaming.answers import broker as anton_answers
from cowork.streaming.turn_observers import extend_live_frame

logger = logging.getLogger(__name__)

router = APIRouter()


class AnswerReceipt(BaseModel):
    ask_id: str
    #: ``withdrawn`` only for a kept card's Dismiss after its Ask again or Answer queued the line.
    state: Literal["open", "answered", "withdrawn"]
    sent_at: AwareDatetime | None = None
    #: True when the answer signed off an agent whose own work goes on after its sign-off, or approved or sent back a
    #: Codex tab writer's plan (``Handoff.continue_line``): the window then types ``SIGN_OFF_LINE``, or the plan
    #: answer's line from ``send_record_contracts.PLAN_LINES``, into a hosted tab, and the sidecar starts a Codex
    #: engine agent's turn. Left out when false, so every other answer's receipt reads as before.
    continue_line: bool = Field(default=False, exclude_if=lambda value: not value)
    #: True when the answer approved a Claude Code agent's plan with an Effort or Ultracode row its process
    #: doesn't run at. The plan's PostToolUse stops the agent, and once this ask closes as answered the window ends
    #: the agent's process and starts it again (``cowork.factory.plan_picks``). Left out when false.
    restart: bool = Field(default=False, exclude_if=lambda value: not value)


class MoreTimeReceipt(BaseModel):
    ask_id: str
    #: The question's new deadline, the one Anton now waits until.
    expires_at: AwareDatetime


@router.get(factory_route(FACTORY_ANSWERS_PATH), response_model=AnswerHistory)
async def answer_history(query: Annotated[AnswerHistoryQuery, Query()]) -> AnswerHistory:
    """The closed asks of one work item or one agent, a read like the snapshot's: the bearer token, no window
    proof."""
    return await asyncio.to_thread(
        read_answer_history, db_uri=get_app_settings().database.uri, owner_user_id=factory_owner_user_id(), query=query,
    )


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
    changes = ChangeAnswer.model_json_schema()
    changes.pop("$defs")
    changes["properties"]["items"]["items"] = ChangeChoice.model_json_schema()
    kept_answer = KeptAnswerLine.model_json_schema()
    kept_answer.pop("$defs")
    kept_answer["properties"]["answers"]["items"] = AnswerItem.model_json_schema()
    retry = {"type": "object", "properties": {"retry": {"const": True, "type": "boolean"}},
             "required": ["retry"], "additionalProperties": False}
    return {"anyOf": [
        PermissionAnswer.model_json_schema(), question, ReachesPeopleAnswer.model_json_schema(),
        LinearTicketAnswer.model_json_schema(),
        PlanAnswer.model_json_schema(), HandoffAnswer.model_json_schema(),
        FactoryPlanAnswer.model_json_schema(), SkillStopAnswer.model_json_schema(), first, FactoryProposalNotNow.model_json_schema(), handoff_start,
        rules, retry, MemoryChangeAnswer.model_json_schema(), changes, KeptDismiss.model_json_schema(),
        KeptAskAgain.model_json_schema(), kept_answer, LinearNoTicketAnswer.model_json_schema(),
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
            "permission_choice": {"summary": "Allow a permission with a choice its card offers, until the session ends",
                                  "value": {"decision": "allow_rule"}},
            "permission_deny_note": {"summary": "Deny a permission and tell the agent what to do instead",
                                     "value": {"decision": "deny", "note": "Run the unit tests only."}},
            "draft_pr": {"summary": "Allow a draft PR ask's push once", "value": {"decision": "allow_once"}},
            "repository_add": {"summary": "Deny a running agent's ask to add a repository to its work item",
                               "value": {"decision": "deny"}},
            "no_ticket": {"summary": "Continue without creating Plan's Linear ticket",
                          "value": {"decision": "no_ticket"}},
            "linear_ticket": {
                "summary": "Create a Linear ticket with the text its card shows, edits included",
                "value": {"decision": "allow_once", "title": "Keep a file's BOM", "description": "Uploads drop it."},
            },
            "question": {"value": {"answers": [{"index": 0, "values": ["Continue"]}]}},
            "plan_accepted": {
                "summary": "Approve a Claude Code agent's own plan",
                "value": {"decision": "plan_accepted"},
            },
            "plan_send_back": {
                "summary": "Keep a Claude Code agent planning, with the person's input",
                "value": {"decision": "send_back", "note": "Split the parser change out."},
            },
            "not_now": {"summary": "Close a next-agent ask with no go, at the memory pressure its card showed",
                        "value": {"decision": "not_now", "opened_seq": 12, "memory_level": "warning"}},
            "work_item_change": {"summary": "Apply the first row of a change card and leave the second",
                                 "value": {"items": [{"index": 0, "apply": True}, {"index": 1, "apply": False}]}},
            "kept_answer": {"summary": "Answer the kept question of a Codex engine agent",
                            "value": {"decision": "answer", "answers": [{"index": 0, "values": ["Continue"]}]}},
            "kept_ask_again": {"summary": "Have a Codex engine agent ask its kept question again",
                               "value": {"decision": "ask_again"}},
            "kept_dismiss": {"summary": "Dismiss a kept card", "value": {"decision": "dismiss"}},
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
    restart = False
    try:
        # An Anton question takes its answer in the chat's own route, so neither branch below may write for it.
        await asyncio.to_thread(refuse_chat_answers, db_uri=db_uri, ask_id=target)
        if await asyncio.to_thread(writer_reopen_ask, db_uri=db_uri, ask_id=target):
            # A tray send's Reopen records its go, which desktop main's reopen of the ended writer then uses.
            ask = await asyncio.to_thread(record_reopen_go, db_uri=db_uri, owner=start_owner(request=request),
                                          ask_id=target, body=body)
            return AnswerReceipt(ask_id=ask.ask_id, state=ask.state, sent_at=ask.sent_at, continue_line=False)
        if await asyncio.to_thread(sends_kept_line, db_uri=db_uri, ask_id=target, body=body):
            ask = await asyncio.to_thread(send_engine_kept_line, db_uri=db_uri, owner=start_owner(request=request),
                                          ask_id=target, body=body)
            return AnswerReceipt(ask_id=ask.ask_id, state=ask.state, sent_at=ask.sent_at)
        # ``send_back`` also names a Claude Code agent's Keep planning, which the ask of its own plan takes through
        # the broker. Every other hand-off decision, and ``send_back`` on any other ask, reaches the hand-off gate,
        # which refuses it on a Claude Code agent's own dialog.
        if (isinstance(body, dict) and body.get("decision") in HANDOFF_DECISIONS
                and not (body.get("decision") == "send_back"
                         and await asyncio.to_thread(hook_plan_ask, db_uri=db_uri, ask_id=target))):
            owner = start_owner(request=request)
            ask = await asyncio.to_thread(answer_gate, db_uri=db_uri, owner=owner, ask_id=target, body=body)
            if ask.kind == "plan_review" and ask.harness == "codex_engine" and ask.session_id:
                # After the response: the go is recorded, and starting the turn closes and reopens the engine.
                background.add_task(reconcile_writer_now, db_uri=db_uri, session_id=ask.session_id)
            continue_line = await asyncio.to_thread(continues, db_uri=db_uri, ask_id=ask.ask_id)
            if continue_line and ask.harness == "codex_engine":
                background.add_task(send_engine_sign_off_line_now, db_uri=db_uri, ask_id=ask.ask_id)
            if ask.harness == "anton" and (ask.kind == "skill_stop" or ask.handoff and ask.handoff.linear_ticket_due):
                background.add_task(send_anton_ticket_lines, db_uri=db_uri, owner=owner, ask_id=ask.ask_id,
                                    agent_warmup=request_agent_warmup(request=request))
        else:
            broker = get_ask_broker(db_uri=db_uri)
            ask = await asyncio.to_thread(broker.answer, ask_id=target, body=body, owner_for_mcp=partial(start_owner, request=request))
            continue_line = False
            # The broker took the body of a plan's answer as a ``PlanAnswer`` (``ask_answers.validate_answer``). Rows
            # equal to what the process runs at restart nothing, so the ask's held mark says whether they do.
            restart = ask.kind == "plan_review" and PlanAnswer.model_validate(body).restart is not None and (
                await asyncio.to_thread(approval_restarts, db_uri=db_uri, ask_id=ask.ask_id)
            )
    except AskError as error:
        return JSONResponse(error.body, status_code=error.status_code)
    return AnswerReceipt(ask_id=ask.ask_id, state=ask.state, sent_at=ask.sent_at, continue_line=continue_line,
                         restart=restart)


@router.post(factory_route(ASK_MORE_TIME_PATH), dependencies=[Depends(require(WindowProof))],
             response_model=MoreTimeReceipt)
async def more_time(
    *, ask_id: str, request: Request, id_encoding: Literal["base64url"] | None = None,
) -> MoreTimeReceipt | JSONResponse:
    """Give an Anton question five more minutes: Anton's wait first, then the ask's ``expires_at``."""
    owner = start_owner(request=request)
    target = decode_ask_id(ask_id, id_encoding)
    if target is None:
        raise HTTPException(status_code=422, detail="Invalid encoded ask ID")
    db_uri = get_app_settings().database.uri
    try:
        question = await asyncio.to_thread(more_time_target, db_uri=db_uri, owner=owner, ask_id=target)
    except AskError as error:
        return JSONResponse(error.body, status_code=error.status_code)
    # Anton's broker lives on the event loop, so the extension runs here. It refuses a question Anton no
    # longer waits on: one it never opened or already closed, one answered, and one whose deadline passed.
    extended = anton_answers.extend(
        conversation_id=question.conversation_id, question_id=question.question_id, seconds=MORE_TIME_SECONDS,
    )
    if extended.status != "accepted" or extended.deadline_wall is None:
        return JSONResponse(AnswerConflict(reason="moved_on").model_dump(), status_code=409)
    try:
        # The stored deadline, which a concurrent More time that committed first may have moved further.
        deadline = await asyncio.to_thread(
            record_more_time, db_uri=db_uri, ask_id=question.ask_id, expires_at=extended.deadline_wall,
        )
    except AskError as error:
        return JSONResponse(error.body, status_code=error.status_code)
    except Exception:
        # Anton already waits until the broker's deadline, and the chat counts down to it, so the
        # receipt names it. The ask keeps its old expires_at until the question closes.
        logger.exception("Could not store an Anton question's new deadline", extra={
            "event": "operation_failed", "operation": "record_more_time", "ask_id": question.ask_id,
            **log_context(conversation_id=question.conversation_id),
        })
        deadline = extended.deadline_wall
    else:
        notifier_for(db_uri=db_uri).publish_state_change()
    await extend_live_frame(
        conversation_id=question.conversation_id, question_id=question.question_id,
        seconds_left=seconds_left(expires_at=deadline), expires_at=deadline,
    )
    return MoreTimeReceipt(ask_id=question.ask_id, expires_at=deadline)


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
