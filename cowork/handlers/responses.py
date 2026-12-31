from __future__ import annotations

import asyncio
import base64
import json
import re
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from contextlib import aclosing
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from functools import cache, partial
from pathlib import Path
from typing import Literal
from uuid import UUID, uuid4

from fastapi import HTTPException
from sqlalchemy.exc import IntegrityError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError

from cowork.build_info import build_trace_metadata
from cowork.common.chat_session import in_process_agent_allowed
from cowork.common.event_clock import event_at_ms
from cowork.common.history_scrub import scrub_credentials, scrubbed_openai_dump
from cowork.common.logger import log_context
from cowork.common.settings.app_settings import MINDS_FREE_MODEL, TurnQueueSettings, get_app_settings
from cowork.common.settings.user_settings import (
    Provider,
    UserSettings,
    WebSearchProvider,
    get_user_settings,
    inference_api_key_str,
    provider_api_key,
    use_settings_scope,
    use_turn_settings,
)
from cowork.db.foreign_keys import refused_by_foreign_key
from cowork.db.units import (
    FilesystemBusy,
    TurnEndRecord,
    busy_retry_seconds,
    conversation_writes,
    note_turn_end_slugs,
    run_db,
    run_efs,
    run_efs_copy,
    run_efs_unit,
    run_on_unit_threads,
    run_to_completion,
    run_turn_end_record,
)
from cowork.harnesses.base import available_harness_ids, get_harness, prompt_text
from cowork.handlers import direct_answer, fast_search, jev_route
from cowork.services.providers import build_llm_client, minds_chat_base_url
from cowork.handlers.first_take import FirstTake, clears_take as first_take_clears
from cowork.handlers.response_routing import (
    DOC_OPEN_MARKER,
    DELEGATED_AGENTIC,
    DIRECT_CONTEXT,
    ANSWER_HISTORY_MESSAGES,
    DIRECT_HARNESS,
    _settings_binding,
    RouteDecision,
    CONTEXT_FILES,
    RouterBinding,
    context_note,
    decide_route,
    fit_jev_history,
    ineligible_reason,
    names_memory_request,
)
from cowork.harnesses.anton_harness.agent_files import AgentFiles
from cowork.harnesses.anton_harness.figure_sources import has_figures
from cowork.harnesses.memory.policy import memory_reads_off
from cowork.schemas.figure_sources import EarlierAnswer, FigureSources
from cowork.harnesses.anton_harness.stream_formatter import (
    ConnectorDrafted,
    PreviewCheckRequest,
    SkillCreated,
    TurnContext,
    TurnEvidence,
    TurnMemoryRead,
    find_answer_sources,
    format_responses_stream,
)
from cowork.models.conversation import Conversation
from cowork.models.message import Message
from cowork.host_skills import with_host_skills
from cowork.streaming import StreamBuffer, TurnLifecycle, new_buffer, registry, sse_frame
from cowork.streaming.answer_text import accumulate_answer_text
from cowork.streaming.sse import sse_from_buffer
from cowork.streaming import liveness
from cowork.streaming.liveness import MODEL_WAIT_PHASE, WORKER_ALIVE_PHASE, ModelWaitTicker
from cowork.streaming.records import TerminalReason
from cowork.streaming.registry import RunHandle, RunIdentity, mark_question_saved, observe_collected_turn
from cowork.factory.input_contracts import TrayInput
from cowork.streaming.turn_observers import TurnContext as ObservedTurnContext
from cowork.streaming.turn_observers import TurnObservation, TurnPicks
from cowork.turnqueue.addons import ADDON_STEP, relay_addon_step
from cowork.turnqueue.host_tools import HOST_TOOL_CALL_STEP
from cowork.turnqueue.preview_checks import ARTIFACT_CHECK_STEP, register_remote_check
from cowork.turnqueue.producer import (
    RemoteWorkspace,
    TurnLlm,
    revoke_turn_key_quietly,
    step_stream_events,
    stream_remote_replies,
)
from cowork.turnqueue.redis_client import (
    DISCARDED_CANCEL_REASON,
    STALLED_CANCEL_REASON,
    cancel_cause_key,
    cancel_flag_key,
    get_redis,
)
from cowork.docs.prompt import CONTEXT_PREFIXES, DOC_OUTPUT_NOTE, doc_context_block
from cowork.schedule_timing import RUN_CLOCK_TAG, run_clock_block
from anton.core.artifacts.models import ARTIFACT_ID_SLUG_PREFIX_LEN
from cowork.services.artifact_adopt import adopt_before_turn, adopt_staged_artifacts
from cowork.services.artifact_writable import writable_artifacts_for_turn
from cowork.docs.remote import RemoteDocTools, start_remote_doc_tools, with_docs_skill
from cowork.turnqueue.recall_tools import RemoteRecallTool, start_remote_recall_tool
from cowork.turnqueue.schedule_tools import RemoteScheduleTools, start_remote_schedule_tools
from cowork.turnqueue.share_tools import RemoteShareTools, start_remote_share_tools
from cowork.docs.tools import DOC_WRITE_TOOL_NAMES
from cowork.schemas.responses import (
    Content,
    ContentType,
    Response,
    ResponseOutput,
    ResponseOutputContent,
    ResponseStatus,
    ResponsesRequest,
    Role,
)
from cowork.handlers._turn_history import (
    reject_unreplayable_tool_rows,
    remote_turn_history,
)
from cowork.handlers.turn_errors import (
    AUTH_ERROR_CODE,
    BALANCE_USE_CODES,
    BUDGET_EXCEEDED_CODE,
    CONTENT_REPAIR_CODES,
    GENERIC_TURN_ERROR_CODE,
    GENERIC_TURN_ERROR_MESSAGE,
    INTERRUPTED_TURN_MESSAGE,
    MODEL_NOT_IN_TIER_CODE,
    MODEL_UNAVAILABLE_CODES,
    PROJECT_FILES_REFUSED_MESSAGE,
    PROVIDER_OVERLOADED_CODE,
    RATE_LIMITED_CODE,
    REMOTE_CANCEL_LITERAL,
    REMOTE_CANCEL_VIA_FAIL_JOB,
    RESET_AT_CODES,
    SERVER_BUSY_CODE,
    STALLED_CODE,
    STALLED_TURN_MESSAGE,
    TURN_LOST_CODE,
    TURN_LOST_MESSAGE,
    WINDOW_ALLOWANCE_EXHAUSTED_CODE,
    ZDR_RESTRICTED_CODE,
    auth_error_detail,
    friendly_turn_error,
    gate_budget_model,
    gate_budget_period,
    gate_balance_use,
    gate_budget_scope,
    gate_required_tier,
    gate_reset_at,
    gate_window,
    model_unavailable_info,
    provider_overloaded_info,
    remote_error_label,
    response_failed_payload,
    retry_after_seconds,
    retry_at_instant,
    response_failed_sse,
    server_busy_message,
)
from cowork.db.scoped import (
    MissingTenantScopeError,
    ScopedSession,
    TenantScope,
    scope_from_principal,
    unsafe_unscoped_session,
)
from cowork.principal import Principal, identity_trace_metadata, select_hub_credential
from cowork.services.connectors.custom_connectors import turn_connector_cards
from cowork.schemas.connectors import DisabledConnection
from cowork.services.comparisons import (
    COMPARISON_HARNESS,
    ComparisonService,
    blocked_connections,
    listed_connections,
)
from cowork.services.connectors.vault_secrets import register_vault_secrets
from cowork.services.conversations import ConversationService, read_earlier_answers
from cowork.services.files import (
    FileService,
    attachment_purpose,
    project_file_names,
    ProjectContext,
    read_project_context,
    project_instructions_line,
)
from cowork.services.live_apps import use_live_app_launcher
from cowork.services import product_permissions
from cowork.services.product_permissions import (
    ProductPermissionDenied, ProductPermissionUnavailable, require_product_permission,
)
from cowork.services import mindshub_zdr
from cowork.services import model_list_refresh
from cowork.services.mindshub_teams import ZdrState
from cowork.services.memory import TurnMemoryWrite, apply_turn_forget, apply_turn_memory, build_turn_memory, turn_memory_write
from cowork.services.memory_compaction import start_compaction
from cowork.services.org_branding import fetch_turn_brand
from cowork.services.projects import ProjectNotFoundError, ProjectService, is_comparison_sandbox
from cowork.services.queued_repairs import QueuedRepairs
from cowork.services.settings import SettingService
from cowork.schemas.turn_skills import TurnSkills
from cowork.services.skill_sharing import SkillViewer, sharing_applies
from cowork.services.skills import SkillService, has_always_on_rows, has_always_on_skills
from cowork.services.task_objects import ArtifactChanges, remote_skill_draft_result, tracked_artifacts_from_reply


import logging

logger = logging.getLogger(__name__)


# The label right before each image a turn carries (ENG-5498): the app puts
# `[image 1]`, `[image 2]` in the text where the person pasted them, numbered
# by the images' order in `attachment_ids`; this line tells the model which
# image is which, and which attached file (by id, which is in its path in the
# prompt's attachment list: pasted screenshots all arrive as `image.png`).
# Context, never part of what the person typed or a title.
ATTACHED_IMAGE_TAG = "attached-image"


def attached_image_label(n: int, filename: str, file_id: str) -> dict:
    """The text block that goes right before the turn's ``n``th image."""
    return {
        "type": "text",
        "text": f"<{ATTACHED_IMAGE_TAG}>[image {n}] is the image right after this line: "
        f"the attached file {filename!r} (file id {file_id}).</{ATTACHED_IMAGE_TAG}>",
    }


# Every block the server puts ahead of what the person typed: the doc ones,
# a scheduled run's clock, an image's label and the web search the turn
# already made (ENG-6076).
_TURN_CONTEXT_PREFIXES = (
    *CONTEXT_PREFIXES, f"<{RUN_CLOCK_TAG}>", f"<{ATTACHED_IMAGE_TAG}>", f"<{fast_search.RESULTS_TAG} ",
)


def _with_web_results(blocks: list[dict], web: fast_search.WebHandoff | None) -> list[dict]:
    """The agent's input with the turn's screened search results
    (``web.agent_search``) ahead of what the person typed, as a turn context
    block: never saved with the question."""
    found = web.agent_search if web is not None else None
    return blocks if found is None else [fast_search.agent_block(found), *blocks]


def _own_search_target(settings) -> fast_search.SearchTarget | None:
    """The organization's own search provider (``web_search_provider`` exa
    or brave, with its key) as the server's search target; None otherwise.
    Brave has no endpoint of its own to choose."""
    provider = settings.resolved_web_search_provider
    key = settings.web_search_api_key
    if provider not in (WebSearchProvider.EXA, WebSearchProvider.BRAVE) or key is None:
        return None
    base_url = (settings.web_search_base_url or "").strip() if provider is WebSearchProvider.EXA else ""
    return fast_search.SearchTarget(base_url=base_url, api_key=key.get_secret_value(), kind=provider.value)


# Strong references: asyncio keeps only a weak one to a task nothing else holds.
_resend_tasks: set[asyncio.Task] = set()

#: The frames that end a turn's stream: nothing may follow them.
_TERMINAL_FRAMES = ("event: response.completed\n", "event: response.failed\n", "event: response.cancelled\n")


class _FrameGate:
    """A streamed turn's buffer, as its producer and the late frames beside it
    (the sources' icons, `_resend_with_icons`) write to it: it notes when the
    turn's terminal frame goes out, and a late frame never follows it. Its
    appends take one lock, so a late frame's check and write can't straddle
    the terminal frame. Everything else is the buffer's own."""

    def __init__(self, buffer) -> None:
        self._buffer = buffer
        self._lock = asyncio.Lock()
        self.ended = False

    def __getattr__(self, name):
        return getattr(self._buffer, name)

    async def append(self, kind, record):
        async with self._lock:
            sse = record.get("sse") if isinstance(record, dict) else None
            if isinstance(sse, str) and sse.startswith(_TERMINAL_FRAMES):
                self.ended = True
            return await self._buffer.append(kind, record)

    async def append_late(self, kind, record) -> bool:
        """Append ``record`` unless the turn's stream has ended; whether it did."""
        async with self._lock:
            if self.ended or self._buffer.is_closed:
                return False
            await self._buffer.append(kind, record)
            return True


async def _resend_with_icons(pending: fast_search.PendingSearch, web: fast_search.WebHandoff, buffer) -> None:
    """Once the results' icon fetch has finished, within its budget, send each
    ``response.web_sources`` already sent again with the icons that arrived
    after it, when any did (`WebHandoff.add_icons`); the app replaces the
    earlier one, and the turn saves the last. Never delays the first event,
    never raises."""
    try:
        icons = await pending.icons_done(timeout=fast_search.ICONS_SECONDS + 0.2)
        if getattr(buffer, "ended", False) or buffer.is_closed:
            return
        for event in web.add_icons(icons):
            frame = {"sse": sse_frame(fast_search.SOURCES_EVENT, event)}
            # Never after the turn's terminal frame (`_FrameGate`).
            if not (await buffer.append_late("sse", frame) if isinstance(buffer, _FrameGate) else False):
                return
    except Exception:
        logger.info("[responses] could not send the sources' icons", exc_info=True)


def _strips_citations(web: fast_search.WebHandoff | None, *, grounded: bool) -> bool:
    """Whether a direct answer's [n] markers for the turn's card numbers are
    taken out. A grounded answer (given the numbered sources) keeps them only
    for a client that shows the cards, which link them. An answer that fell
    back to the model's own web search (the screening wasn't done) was given
    no numbers: a client that shows the cards has them taken out, so none of
    the model's own brackets reads as a link to a card it never saw; any
    other client gets the text as the model wrote it."""
    if web is None:
        return False
    return not web.citations if grounded else web.citations


def _web_lead_events(web: fast_search.WebHandoff | None) -> list[dict]:
    """An agent turn's saved events start with its search's
    ``response.web_sources``, when the client shows sources, so a reload
    shows them as the stream did."""
    event = web.event(route="agent") if web is not None else None
    return [event] if event is not None else []


def _web_rows(found: fast_search.WebSearch | None, text: str, other_rows) -> list[dict]:
    """The screened search's tool rows for a turn that saves an answer (text
    or tool rows of its own), so a later turn sees what was found. None for a
    turn that saves nothing else: the rows alone would save an empty answer.
    Only screened results (`WebHandoff.screened`): later agent turns replay them."""
    return fast_search.tool_rows(found) if found is not None and (text or other_rows) else []


#: How long a turn waits for its search's screening (`WebHandoff.screened`)
#: before the agent gets the results or the turn saves them. It started when
#: the results landed, beside the route decision, so it is usually done.
_SCREEN_WAIT_SECONDS = 0.8
#: How long a grounded direct answer whose opening is ready waits for the
#: screening before it is shown; past it the answer starts again on the
#: model's own web search, as before the early search. The screening started
#: when the results landed, so by then it has usually finished.
_GROUNDED_SCREEN_WAIT_SECONDS = 0.5


async def _for_agent(web: fast_search.WebHandoff | None) -> fast_search.WebHandoff | None:
    """``web`` with the screened sources the agent may read (``agent_search``)."""
    if web is None:
        return None
    return replace(web, agent_search=await web.screened(wait=_SCREEN_WAIT_SECONDS))


def _typed_text(blocks: list[dict]) -> str:
    """What the person typed, without the blocks the client puts ahead of it:
    the doc open beside the chat and the Output: Doc choice. Empty when they
    typed nothing ("Edit with agent")."""
    own = [b for b in blocks if b.get("type") == "text" and not str(b.get("text", "")).startswith(_TURN_CONTEXT_PREFIXES)]
    return prompt_text(own)


def _pod_input_text(blocks: list[dict]) -> str:
    """A remote turn's input for the pod. With the doc blocks ahead of the
    typed text, each text block is its own paragraph, as the in-process
    harness sees them; otherwise the same text prompt_text gives."""
    texts = [b for b in blocks if b.get("type") == "text"]
    if any(str(b.get("text", "")).startswith(_TURN_CONTEXT_PREFIXES) for b in texts):
        return "\n\n".join(b["text"] for b in texts)
    return prompt_text(blocks)


def _title_text(blocks: list[dict]) -> str:
    """What the person typed, for a new conversation's title; titled from the
    doc blocks, the sidebar showed "<doc-view-context>{"artifactId"…" instead
    of the question. With nothing typed, the blocks, rather than an empty row,
    but never an image's label: a message of only pictures keeps its empty
    title, as before the labels (ENG-5498)."""
    labels = f"<{ATTACHED_IMAGE_TAG}>"
    return _typed_text(blocks) or prompt_text(
        b for b in blocks if not str(b.get("text", "")).startswith(labels)
    )


_DOC_REF_FOR_LOG = re.compile(
    r"[0-9a-f]{32}|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
    rf"|[a-z0-9]+(?:-[a-z0-9]+)*-[0-9a-f]{{{ARTIFACT_ID_SLUG_PREFIX_LEN}}}",
    re.IGNORECASE,
)


def _doc_ref_for_log(call_input: dict) -> str | None:
    """The doc a doc tool call names, when it names it by an artifact id or a
    slug; a title is the person's text and stays out of the logs."""
    ref = call_input.get("doc")
    if isinstance(ref, str) and len(ref) <= 100 and _DOC_REF_FOR_LOG.fullmatch(ref.strip()):
        return ref.strip()
    return None


def _runs_remotely(request: ResponsesRequest) -> bool:
    """A streaming turn on the remote backend runs on a worker pod (see _select_producer)."""
    return bool(request.stream) and TurnQueueSettings().is_remote


def _turn_has_doc(request: ResponsesRequest, *, remote_docs: bool = False) -> bool:
    """Sent with a doc open, or asking for the answer as a doc (see ineligible_reason).

    A remote turn has it only when the request's one decision gives its pod
    the doc tools (ResponsesHandler._remote_docs); otherwise the open doc and
    Output: Doc are dropped there and the turn is answered like any other.
    """
    if _runs_remotely(request) and not remote_docs:
        return False
    return request.doc_context is not None or request.output == "doc"


def _turn_needs_doc_agent(request: ResponsesRequest, *, remote_docs: bool = False) -> bool:
    """A doc turn only the agent can answer: Output: Doc, "Edit with agent", or a selection.

    With the doc merely open, the gate still decides: a "thanks" needs no
    agent turn, and the gate is told to delegate anything about the doc.
    """
    if not _turn_has_doc(request, remote_docs=remote_docs):
        return False
    if request.output == "doc":
        return True
    ctx = request.doc_context
    if ctx is None:
        return False
    picked = ctx.selection is not None and (bool(ctx.selection.blockIds) or bool(ctx.selection.quote))
    return bool(ctx.request) or picked


def _client_shows_docs(request: ResponsesRequest) -> bool:
    """Whether the turn's agent gets the doc tools (see ResponsesRequest.docs)."""
    return request.docs or request.doc_context is not None or request.output == "doc"


class _RemoteTurnFailed(Exception):
    """Terminal turn_failed reply; payload rides the enclosing scope."""

# Statuses of the `response.ask_user_answered` event, as the harness emits them
# (cowork/harnesses/anton_harness/stream_formatter.py). "cancelled" is the one
# this module synthesizes when a turn is stopped while a question is on screen.
ASK_USER_EVENT = "response.ask_user"
ASK_USER_ANSWERED_EVENT = "response.ask_user_answered"

def _direct_delegated_metadata(why: str) -> dict[str, str]:
    """Trace metadata for a turn Jev routed direct that went to the agent after
    all: the user's model delegated, or could not be reached. Counting these
    is how a wrong direct route shows up in traces, and `why`
    (`direct_answer.Delegated.why`, or "no_answer_model") tells a denial or
    a foreign-product drop from a timeout or a tool call."""
    return {
        "response_route": DELEGATED_AGENTIC,
        "response_route_reason": "direct_answer_delegated",
        "direct_answer_why": why,
    }

#: How long the caller's connections are kept for Jev's context note.
_CONNECTIONS_CACHE_SECONDS = 60.0
_CONNECTIONS_CACHE_ENTRIES = 1024
_connections_cache: dict[tuple, tuple[float, list[dict]]] = {}

#: How long Jev waits for its context note. Past this Jev decides without it,
#: and the files rule the note replaced applies (`ResponsesHandler._jev_note`).
_CONTEXT_NOTE_SECONDS = 0.3

#: On a turn the agent takes, how long after Jev decided it waits for a search
#: still running: the agent can search itself, so it never waits long.
_AGENT_SEARCH_WAIT_SECONDS = 0.5

#: A direct answer from the routing gate runs no agent, so it reads no learned
#: memory. It sends and saves the record an agent turn does, in the same shape
#: (TurnMemoryRead.payload).
_DIRECT_MEMORY_READ = TurnMemoryRead(read=False, entries=0)

#: Budget for a pod-reported history summary. Well above what the summarizer's
#: own output cap can produce, and the summary is sticky: it is replayed on
#: every later turn, so an oversized one wedges the conversation for good.
_MAX_COMPACTION_SUMMARY_BYTES = 64 * 1024


def cancelled_ask_user_retirements(events: list[dict]) -> list[dict]:
    """Retirement events for every question in *events* that nothing retires.

    Why the server has to do this: anton's ``elicit()`` emits
    ``StreamAskUserAnswered`` from an ``except Exception`` branch, and
    ``CancelledError`` is a ``BaseException`` — so pressing Stop while a
    question is open skips the retirement. Emitting it from anton on that path
    would not help either: once the turn is cancelled ``session.emit`` only
    puts the event on a queue nobody drains any more. The server, by contrast,
    knows the turn is over and knows exactly which questions it published.

    Without this, ``_run_turn``'s cancellation path persists a ``response.ask_user``
    with nothing that retires it, i.e. an internally inconsistent event log:
    every consumer that replays it has to infer the missing half. Note the
    shape carries no ``sequence_number`` — there is no live counter left to
    draw one from, and the client keys purely on ``type`` + ``question_id``
    (same as the synthesized ``response.failed`` payload next to it).
    """
    retired = {
        e.get("question_id")
        for e in events
        if e.get("type") == ASK_USER_ANSWERED_EVENT
    }
    synthesized: list[dict] = []
    for event in events:
        if event.get("type") != ASK_USER_EVENT:
            continue
        question_id = event.get("question_id")
        if question_id in retired:
            continue
        # Guard against a duplicated publish of the same id producing two
        # retirements for one card.
        retired.add(question_id)
        synthesized.append({
            "type": ASK_USER_ANSWERED_EVENT,
            "question_id": question_id,
            "status": "cancelled",
            "values": [],
            "text": "",
        })
    return synthesized


#: The terminal a Stop saves with the turn's events. The live stream ends a
#: stopped turn with this frame too, but the stream is not saved, so without it
#: a reload could not tell a stopped turn from one still running (ENG-4345).
STOPPED_EVENT = "response.cancelled"


def stopped_turn_events(events: list[dict]) -> list[dict]:
    """What a Stop adds to the turn's saved *events*: a retirement for each
    question it left open, then the ``response.cancelled`` terminal. Its
    ``at_ms`` is when the turn stopped, so a reload ends the turn's time there.

    Nothing when the turn produced no events: a Stop that came before any
    output saves no answer row, and the terminal alone must not create one.
    """
    if not events:
        return []
    return [*cancelled_ask_user_retirements(events), {"type": STOPPED_EVENT, "at_ms": event_at_ms()}]


async def _remote_cancel_confirmed(error: str | None, correlation_id: str) -> bool:
    """Whether a remote ``turn_failed`` is the user's own Stop, not a failure.

    ``REMOTE_CANCEL_LITERAL`` is proof on its own. ``REMOTE_CANCEL_VIA_FAIL_JOB``
    is not: a controller replica without a shutdown drain sends it too when its
    whole process is cancelled mid-turn, as SIGINT in a local run does, through
    the same handler that a keepalive-driven cancel uses. So the string cannot
    tell a Stop from the process ending the turn. A hosted SIGTERM never takes
    that path: such a controller runs as PID 1 and ignores it.

    The cancel flag separates them. ``/cancel`` writes it, the producer clears
    a stale one before each turn, and the keepalive-driven path never clears
    it — so its presence means a user asked for this turn to stop. A shutdown
    abort leaves no flag and stays a failure, which is the outcome that earns
    an error frame and a lookup id.
    """
    if error == REMOTE_CANCEL_LITERAL:
        return True
    if error != REMOTE_CANCEL_VIA_FAIL_JOB:
        return False
    try:
        return bool(await get_redis().exists(cancel_flag_key(correlation_id)))
    except Exception:
        # Redis is how the reply being classified arrived, so this is close to
        # unreachable. Read as a failure rather than a cancel: a visible error
        # carrying an id is the recoverable way to be wrong here.
        logger.exception(
            "[responses] could not read the cancel flag for correlation_id=%s; "
            "treating the turn as failed", correlation_id,
        )
        return False


async def _remote_cancel_cause(correlation_id: str) -> str | None:
    """Why a confirmed remote cancel was asked for: ``STALLED_CANCEL_REASON``
    when the UI gave up on a stall, ``DISCARDED_CANCEL_REASON`` when another
    replica deleted the conversation, else None (a Stop).

    A ``/cancel`` that lands on a replica which does not own the turn can only
    leave Redis keys behind, and scratchpad-controller's ``_clear_cancel`` may
    already have deleted the flag when this replica hears of the cancel. The
    cause key outlives it, so it is what tells a stall or a delete from a Stop
    here.
    """
    try:
        return await get_redis().get(cancel_cause_key(correlation_id))
    except Exception:
        # Read as a Stop, the outcome of any cancel with no cause: reading it
        # as a stall would put a failure row under a real Stop, the more
        # common cancel. The partial answer is kept either way; only the
        # stall card is lost. ERROR, like _remote_cancel_confirmed's fallback.
        logger.exception(
            "[responses] could not read the cancel cause for correlation_id=%s; "
            "saving the turn as a Stop", correlation_id,
        )
        return None


async def _seal_unterminated_buffer(
    buffer, lifecycle: "TurnLifecycle", conv_id, *, request_id: str | None = None,
) -> None:
    """Guarantee a terminal record so a producer that ended WITHOUT closing its
    buffer can't leave the client's tail (and its shared stream slot) hanging
    forever.

    Every producer branch closes the buffer on its own path, but the terminal is
    not guaranteed: an exception escaping the ``except Exception`` handler (e.g.
    the error-classification helpers raising), or a ``BaseException`` that
    matches no ``except`` clause, skips ``buffer.close()`` — the buffer stays
    open with no terminal, the desktop's in-process tail blocks forever, and
    every later message strands at "Queued". Unlike the duration bound, this
    covers a turn that FAILS FAST, well before any timeout.

    ``close()`` is idempotent, so this is a no-op on every normal path. The
    ``discarded`` path is skipped: its buffer file was already deleted and
    closing would recreate it. Both awaits are guarded so a seal failure can't
    mask the original exception propagating out of ``finally``. ``is_closed`` is
    abstract on ``StreamBuffer`` but a minimal test double may lack it — treat an
    absent flag as already-terminated so a stub can't trigger a spurious second
    terminal.

    ``request_id`` is the producing turn's own correlation id — the remote one
    for ``_produce_remote``, the locally minted one for ``_run_turn``, the
    caller's ``direct-`` id for ``_produce_direct``. This is the hardest-failing
    turn (one that escaped every named ``except``), so it's exactly the one a
    user is most likely to report. Every producer that reaches this now has one;
    the parameter stays optional only so a test double can omit it.
    """
    if lifecycle.discarded or getattr(buffer, "is_closed", True):
        return
    logger.error(
        "[responses] turn for conversation %s (correlation_id=%s) ended without a "
        "terminal record; sealing the buffer so the client releases its stream slot",
        conv_id, request_id, extra={"request_id": request_id},
    )
    try:
        await buffer.append("sse", {"sse": response_failed_sse(
            GENERIC_TURN_ERROR_MESSAGE, GENERIC_TURN_ERROR_CODE, request_id=request_id)})
    except Exception:
        logger.exception("[responses] could not emit terminal error frame while sealing")
    try:
        await buffer.close("error")
    except Exception:
        logger.exception("[responses] could not seal unterminated turn buffer")


def _auth_failure_provider(settings, role: str | None) -> Provider | None:
    """Whose credential the failing call was using, or None if unattributable.

    Anton's `LLMClient` stamps the role on every confirmed refusal that leaves
    it, so the three named roles cover normal operation. An unstamped auth error
    can still arrive from a version-skewed anton, whose 401 is an untyped
    `ConnectionError` that `turn_errors.is_auth_error` still recognizes. Guessing
    "planning" there would name the wrong provider and offer the wrong remedy in
    a mixed configuration — a MindsHub "Reconnect" card for a failing BYOK
    Anthropic key, or the reverse.

    When the required roles resolve to the same provider there is nothing to get
    wrong, so answer. When they disagree, decline and let the caller fall back to
    the generic auth copy.
    """
    if role == "coding":
        return settings.resolved_coding_provider
    if role == "router":
        # Defensive, and not reachable today: anton's `summarize()` is the only
        # router-role call that stamps a refusal, and it swallows a confirmed one
        # rather than propagating (pinned by its
        # `test_failed_summarize_reports_no_compaction`). `decide_route` below
        # streams the provider directly, outside anton's client, so it never
        # stamps a role at all. Kept so a future propagating router path
        # attributes the card to the provider that failed rather than to planning.
        return settings.resolved_router_provider
    if role == "planning":
        return settings.resolved_planning_provider
    planning = settings.resolved_planning_provider
    return planning if planning == settings.resolved_coding_provider else None

def _turn_anchor_id(user_message: Message, assistant_message: Message | None) -> UUID:
    """The id a non-streaming caller can hand back to DELETE .../turns/{id}.

    The output item carries the assistant's text, so its id is the assistant
    row's — which is also the anchor delete_turn expects for an answered turn.
    When nothing was persisted for the assistant (an empty turn), the user row
    is the whole turn and is itself a valid orphan anchor, so it stands in.
    Previously this was always the user row's id, which named the wrong message
    for the content and 404s as an anchor once the turn has a reply.
    """
    return assistant_message.id if assistant_message is not None else user_message.id


@dataclass(frozen=True)
class _TurnStart:
    """What a request reads, as one unit, before its gate runs."""

    settings: UserSettings
    harness_name: str
    harness_input: list[dict]
    conversation_id: UUID
    turn_id: int
    # The gate's history: user and assistant rows, oldest first, at most
    # ANSWER_HISTORY_MESSAGES. Empty when the turn's shape skips the gate or
    # an always-on turn shows no first take, and None when the history or
    # always-on read failed, which sends the turn to the agent.
    gate_rows: list[Message] | None
    # Whether an always-on skill reaches the turn (has_always_on_skills),
    # which sends it to the agent: the gate's answer would not follow it.
    # Its history is still read when it shows a first take.
    always_on_skills: bool = False
    # An always-on row exists and the gate could run: whether one reaches the
    # turn takes its SKILL.md, read after this unit on the file store's
    # threads, and the gate's history after that
    # (ResponsesHandler._settle_always_on). gate_rows is unread until then.
    always_on_unread: bool = False
    # Set when the gate could run: the names of the files attached on any
    # turn (None when that read failed), and the project's folder, whose
    # files are listed after this unit, both for Jev's context note.
    attached_files: tuple[str, ...] | None = ()
    project_path: str | None = None
    # Set when the conversation is a contained model-comparison side: what it
    # was set up with, read here because the side row stays in the unit.
    comparison_pin: "_ComparisonPin | None" = None
    factory_anton: bool = False
    # The model and effort the turn runs on as the chat saved them, which an
    # Anton agent's observer compares with the agent's recorded pick.
    picks: TurnPicks | None = None


@dataclass(frozen=True)
class _ContextNote:
    """Jev's context note, and whether it may relax the files rule."""

    text: str
    # Every part was read, in time: only such a note lets Jev route a turn in a
    # project with files to a direct answer that searches the web.
    complete: bool
    # When it is not complete: whether the turn may have files, an unread
    # part counting as yes (the rule the note replaced).
    may_have_files: bool


@dataclass(frozen=True)
class _ComparisonPin:
    model: str
    reasoning_effort: str | None


@dataclass(frozen=True)
class _StartedTurn:
    """What a turn's first unit read and wrote: the conversation, detached with
    the project the harness reads, and the id of the question it saved."""

    conversation: Conversation
    question_id: UUID


@dataclass(frozen=True)
class _SavedAnswer:
    """What the turn-end unit did with the answer.

    ``message_id`` names the assistant row it wrote, and ``failure`` is why the
    save failed. Neither means there was nothing to save: an empty turn, a turn
    whose question was never saved, or an answer this turn already saved.
    """

    message_id: UUID | None = None
    failure: Exception | None = None

    @property
    def assistant_message_id(self) -> str | None:
        """The row's id as the terminal frames carry it, or None."""
        return str(self.message_id) if self.message_id is not None else None


# Saves that outlived the wait in _saved_by. Held here because the event loop
# keeps only a weak reference to a task.
_saves_past_their_deadline: set[asyncio.Task] = set()


async def _saved_by(save: Awaitable[_SavedAnswer], *, deadline: float) -> _SavedAnswer:
    """Run ``save`` in its own task and wait for it until the loop time
    ``deadline``. One still running then goes on in the background and this
    returns an empty _SavedAnswer, which names no row and no failure."""
    task = asyncio.ensure_future(save)
    loop = asyncio.get_running_loop()
    await asyncio.wait([task], timeout=max(0.0, deadline - loop.time()))
    if task.done():
        return task.result()
    _saves_past_their_deadline.add(task)
    task.add_done_callback(_saves_past_their_deadline.discard)
    return _SavedAnswer()


@dataclass(frozen=True)
class _DirectTurn:
    """The rows a direct answer saved."""

    user_message_id: UUID
    assistant_message_id: UUID | None


def _routing_history(gate_rows: list[Message], harness_input: list[dict]) -> list[dict]:
    """The gate's and the direct answer's history: the read rows, then the
    turn's own prompt.

    Scrubbed of credentials: this history bypasses the normal turn's
    _scrub_user_input/_stamp_message pass. Its DS_* values were registered by
    handle(), not _build_chat_session. Scrubbed on the loop, after that
    registration, never inside the unit."""
    history = [scrubbed_openai_dump(m) for m in gate_rows]
    history.append({"role": "user", "content": scrub_credentials(prompt_text(_doc_blocks_as_marker(harness_input)))})
    return history


def _doc_blocks_as_marker(blocks: list[dict]) -> list[dict]:
    """The doc view block as one short line the gate prompt knows: the gate
    never needs the doc's ids, only that a doc is open."""
    out = []
    for block in blocks:
        text = str(block.get("text", "")) if block.get("type") == "text" else ""
        if text.startswith(CONTEXT_PREFIXES):
            block = {"type": "text", "text": DOC_OPEN_MARKER}
        out.append(block)
    return out


def _conversation_for_harness(session: ScopedSession, *, conversation_id: UUID) -> Conversation:
    """The conversation, with the project the harness reads loaded, so both
    stay readable after the unit's session closes. The harness reads the
    conversation's history and attachments in units of its own."""
    conversation = ConversationService(session).get_conversation(conversation_id)
    _ = conversation.project
    return conversation


def _factory_anton_turn(session: ScopedSession, conversation_id: UUID, conversation: Conversation | None) -> bool:
    """Route a local Factory chat only while its agent still owns it. A missing one cannot be adopted."""
    from cowork.factory.anton_events import registered_anton_store
    from cowork.factory.dialect import bound_db_uri

    store = registered_anton_store()
    if store is None or store != bound_db_uri(session.get_bind()):
        return False
    session.reach_factory_rows()
    from cowork.factory.anton_launch import AntonTooOld, AntonWorkspaceUnavailable, requires_anton_turn

    try:
        return requires_anton_turn(session=unsafe_unscoped_session(session), conversation_id=str(conversation_id),
                                   project_id=str(conversation.project_id) if conversation is not None else None)
    except AntonWorkspaceUnavailable as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except AntonTooOld as error:
        raise HTTPException(status_code=error.status_code, detail=error.detail, headers=error.headers) from None


def _origin_kw(origin: str | None) -> dict[str, str]:
    """``save_user_message``'s ``origin`` keyword, only when the message has
    one: a typed message saves as it always did."""
    return {"origin": origin} if origin else {}


def _start_turn(
    session: ScopedSession, *, lifecycle: TurnLifecycle, conversation_id: UUID, content, sent_at: datetime,
    origin: str | None = None,
) -> _StartedTurn | None:
    """A streamed turn's first unit: load the conversation, then save the
    question as pending (ENG-1231), so a refresh mid-turn shows it while
    replayed history (get_ordered_messages) leaves it out. A turn handed over
    by a direct answer reuses the question that producer already saved."""
    if lifecycle.discarded:
        return None
    conversation = _conversation_for_harness(session, conversation_id=conversation_id)
    if lifecycle.question_id is not None:
        return _StartedTurn(conversation=conversation, question_id=lifecycle.question_id)
    question = ConversationService(session).save_user_message(
        conversation_id, content, created_at=sent_at, pending=True, **_origin_kw(origin),
    )
    lifecycle.question_id = question.id
    return _StartedTurn(conversation=conversation, question_id=question.id)


def _save_answer(
    session: ScopedSession,
    *,
    lifecycle: TurnLifecycle,
    conversation_id: UUID,
    question_id: UUID,
    text: str,
    events: tuple[dict, ...],
    tool_rows: tuple[dict, ...],
    harness: str | None,
) -> UUID | None:
    """A streamed turn's last unit: the saved assistant row's id, or None when
    it saved no answer (an empty turn, or a deleted one)."""
    if lifecycle.discarded:
        # The turn was deleted while this save waited for a connection. Its
        # rows would land in the history the delete cut.
        return None
    service = ConversationService(session)
    # Re-anchor before ANY write: the conversation may be gone (deleted
    # mid-turn) or out of scope.
    service.get_conversation(conversation_id)
    # The question's pending flag is cleared in the commit that saves the
    # answer, so the two land together or not at all: a failed save leaves the
    # question pending and out of replayed history, never an answer whose
    # question stays pending. Scoped to THIS turn's row, so a completing turn
    # can't absorb into history a pending row stranded by an earlier crashed
    # turn. An empty turn saves no row and commits nothing itself; the unit's
    # own commit lands the flag, so the question rejoins replayed history.
    service.clear_pending(conversation_id, message_id=question_id)
    message = service.save_assistant_turn(
        conversation_id, text, list(events), harness=harness, tool_rows=list(tool_rows),
    )
    return message.id if message is not None else None


@dataclass(frozen=True)
class _RemoteArtifactsDir:
    """The project artifacts directory a remote turn's pod writes into."""

    base: Path
    project_id: str | None
    project_name: str
    # The conversation's creator, recorded in org mode as the owner of each
    # artifact the turn creates.
    creator: str | None
    # The project's folder, below which the conversation's staging folder lies.
    project_path: Path | None = None


@dataclass(frozen=True)
class _TurnMemoryTarget:
    """The project seeded into this turn and its dispatch-time write policy."""

    project_id: str | None
    project_path: str | None
    writable: bool


@dataclass(frozen=True)
class StagedWorkspace:
    """The exact project and folder that supplied one conversation's files."""

    project_id: str
    path: str

    def check(self, conv_id: UUID, workspace: RemoteWorkspace | None) -> None:
        from cowork.services.project_file_copy import ProjectFilesRefusal, ProjectFilesRefused

        # Only copies under the organization's projects directory reach this
        # check. The job addresses that directory relative to the org root.
        expected = Path(self.path).parts[-2:]
        if (workspace is None or workspace.project_id != self.project_id
                or workspace.workspace_rel_path != "/".join(expected)):
            raise ProjectFilesRefused(conv_id, ProjectFilesRefusal.WORKSPACE_CHANGED)


@dataclass(frozen=True)
class _RemoteTurnInputs:
    """What a remote turn's pod is seeded with, read in one unit
    (ResponsesHandler._read_remote_turn_inputs)."""

    history: list[dict]
    # Maps the pod's compaction count back onto our message ids
    # (_remote_seed_history); None when compaction is off.
    seed_info: dict | None
    artifacts: _RemoteArtifactsDir | None
    # The project's memory slots (_remote_memory); None for a channel turn,
    # which has never sent them.
    memory: dict | None
    # The project the turn runs in, or None when it could not be resolved
    # (_remote_workspace).
    workspace: RemoteWorkspace | None
    started_at: str | None
    # Where the pod's scratchpad works, as this server finds it in the
    # project, or None when it could not be resolved (_remote_agent_files).
    files: AgentFiles | None
    memory_target: _TurnMemoryTarget


def turn_memory_writable(settings: UserSettings, *, project_name: str | None) -> bool:
    """Whether a remote turn's memory saves and removals are applied: memory
    is enabled, its mode is not "off", and the project is not a
    model-comparison side, which reads memory but never writes it, as the
    in-process harness's Cortex runs in mode "off" there.

    The one check both ends use: ResponsesHandler._change_turn_memory drops
    every change the pod sends when this is False, and the producer sends it
    to the pod as the job's memory_writable (_remote_memory_target)."""
    if memory_reads_off(memory_enabled=settings.memory_enabled, memory_mode=settings.memory_mode):
        return False
    return not is_comparison_sandbox(project_name)


def remote_turn_skills(
    session: ScopedSession, conv_id: UUID, *, viewer: SkillViewer | None = None
) -> TurnSkills:
    """The skills block for a cloud turn's request: every skill the pod's
    agent may recall in it, and the always-on ones flagged
    (cowork.services.skills.build_turn_skills). In MindsHub mode only the
    skills ``viewer`` sees; without one (a scheduled or channel turn, or one
    whose teams couldn't be read) the fail-closed viewer's. Always with
    Cowork's own skills, first (with_host_skills).

    Never None: the pod's anton recalls only what a block names, and falls
    back to whatever org skills tree its pod mounts for a request without
    one, which can hold every member's skills, so every turn path sends one.
    A failure sends only Cowork's own, rather than failing the turn or
    leaving the pod to fall back.
    """
    from cowork.services.skills import build_turn_skills

    try:
        conversation = ConversationService(session).get_conversation(conv_id)
        skills = build_turn_skills(
            session.scope,
            project_name=conversation.project.name,
            viewer=viewer,
            session=session,
        )
    except Exception:
        logger.exception(
            "[responses] failed to build the turn's skills; sending none of them",
            extra=log_context(conversation_id=conv_id),
        )
        skills = {}
    return with_host_skills(skills)


@dataclass
class _RemoteTurnArtifacts:
    """A remote turn's view of its project's artifacts directory: how it stood
    before the pod ran, whether the pod's workspace may keep what it writes
    there (persistent), and whether the turn has recorded what changed."""

    directory: _RemoteArtifactsDir
    before_slugs: set[str]
    before_mtimes: dict[str, int]
    # The rows of the folders holding an agent repair queued to the
    # conversation (queued_agent_repairs), read before the pod runs: the
    # repair is queued before its turn starts. None when they couldn't be read.
    repairs: QueuedRepairs | None = None
    writes_allowed: bool = False
    # The controller mounted the project's artifacts root read-only for this
    # turn's pod; False when it said "rw" or (an older controller) nothing.
    root_read_only: bool = False
    recorded: bool = False
    # What the adoption before the turn moved into the shared root: this
    # turn's end records it as new (index row, card, publish).
    adopted_before: frozenset[str] = frozenset()
    # False when the pod's workspace is not this directory's project: its
    # staging folder lies in another project, so nothing is adopted from here.
    pod_in_project: bool = True
    # The writable list the job carried, when it carried one (org mode, the
    # pod in this project); None otherwise. With the controller's read-only
    # root the pod can change only these and what is adopted.
    writable: frozenset[str] | None = None
    # Staging folders of the adoptions, by project path: the saved answer's
    # image and figure-source events name where each one is or will be
    # (_with_moved_paths).
    moved_folders: dict[str, str] = field(default_factory=dict)


def _with_moved_paths(events: Sequence[dict], moved: dict[str, str]) -> list[dict]:
    """``events`` with each generated image and figure-source step under a
    moved staging folder named at its new place, so a reload fetches a file
    that exists. Events that change are copied; the streamed ones are left
    as they were."""
    if not moved:
        return list(events)

    def moved_path(path: object) -> object:
        if isinstance(path, str):
            for folder, target in moved.items():
                if path.startswith(f"{folder}/"):
                    return target + path[len(folder):]
        return path

    result: list[dict] = []
    for event in events:
        images = event.get("generated_images")
        if isinstance(images, list) and images:
            event = {**event, "generated_images": [
                {**image, "path": moved_path(image.get("path"))} if isinstance(image, dict) else image
                for image in images
            ]}
        steps = event.get("steps") if event.get("type") == "response.figure_sources" else None
        if isinstance(steps, list) and steps:
            event = {**event, "steps": [
                {**step, "path": moved_path(step.get("path"))} if isinstance(step, dict) else step
                for step in steps
            ]}
        result.append(event)
    return result


def _save_remote_question(
    session: ScopedSession, *, lifecycle: TurnLifecycle, conversation_id: UUID, content,
    origin: str | None = None,
) -> UUID | None:
    """A remote turn's first write: the question, saved as pending
    so a refresh mid-turn shows it while replayed history
    (get_ordered_messages) leaves it out. None when the turn was deleted
    while this unit waited for a connection: its row would land in the
    history the delete cut. None too when the whole conversation was deleted
    by then, which the messages table's foreign key refuses: the question has
    nowhere to go. A turn handed over by a direct answer reuses the question
    that producer already saved."""
    if lifecycle.discarded:
        return None
    if lifecycle.question_id is not None:
        return lifecycle.question_id
    try:
        saved = ConversationService(session).save_user_message(conversation_id, content, pending=True, **_origin_kw(origin))
    except IntegrityError as exc:
        if not refused_by_foreign_key(exc):
            raise
        session.rollback()
        logger.warning(
            "[responses] the conversation was deleted before the question was saved; the question is dropped",
            extra={"event": "turn_row_dropped", "step": "save_question", **log_context(conversation_id=conversation_id)},
        )
        return None
    lifecycle.question_id = saved.id
    return lifecycle.question_id


def _failed_frame_for(exc: Exception, *, request_id: str | None = None) -> str:
    """The response.failed frame for a turn failure that is the server's own:
    no database connection freed in time (server_busy, carrying the wait as
    rate_limited does, so a card can time its Retry), or anything else (the
    generic error, which leaks no internals)."""
    if isinstance(exc, PoolTimeoutError):
        retry_after = busy_retry_seconds()
        return response_failed_sse(
            server_busy_message(retry_after), SERVER_BUSY_CODE,
            retry_after=retry_after, retry_at=retry_at_instant(retry_after), request_id=request_id,
        )
    return response_failed_sse(GENERIC_TURN_ERROR_MESSAGE, GENERIC_TURN_ERROR_CODE, request_id=request_id)


def _allowed_web_tools(provider_kind: Provider, *, zdr_on: bool = False) -> frozenset[str]:
    """The native web tools a direct answer may use: the same switches the
    agent's turns honor (`web_tool_switches`: the server's ANTON_WEB_* env,
    openai_compatible on the Responses flavor, where hosted search would
    bypass the egress gateway, and MindsHub under ZDR, which drops them)."""
    from cowork.services.providers import web_tool_switches

    switches = web_tool_switches(provider_kind, zdr_on=zdr_on)
    if switches.get("internet_research_enabled") is False:
        return frozenset()
    return frozenset(
        tool for tool, key in (("web_search", "web_search_enabled"), ("web_fetch", "web_fetch_enabled"))
        if switches.get(key) is not False
    )


def _last_answer_harness(rows: list[Message]) -> str | None:
    """The harness of the newest assistant row in `rows`, oldest first; None without one."""
    answer = next((row for row in reversed(rows) if row.role == Role.assistant), None)
    return None if answer is None else answer.harness


def _first_take_binding(
    minted: RouterBinding | None,
    *,
    binding_factory: Callable[[], RouterBinding | None] | None = None,
) -> RouterBinding | None:
    """The gate's own binding: the take only helps if it lands within a second
    or two, which a chat model is routinely too slow for. `minted` is the
    gate's per-turn MindsHub binding on hosted orgs. None when there is no
    gate model, and then there is no take; the turn is unaffected."""
    if minted is not None:
        return minted
    try:
        return (binding_factory or _settings_binding)()
    except Exception:
        return None


def _first_take_enabled() -> bool:
    try:
        return bool(get_user_settings().first_take_enabled)
    except Exception:
        return False


def _start_first_take(
    minted: RouterBinding | None,
    *,
    history: list[dict],
    conversation_id: UUID,
    harness: str | None,
    metadata: dict[str, str],
    binding_factory: Callable[[], RouterBinding | None] | None = None,
    ui_locale: str | None = None,
) -> FirstTake | None:
    """Start the turn's first take on the gate's model, or None when it is
    switched off or there is no model to run it on.

    Its trace is its own (tag ``cowork-first-take``), joined to the gate's by
    the correlation id, so its cost is countable apart from the gate's.
    """
    from cowork.services.content_safety import ContentSafetySettings
    if ContentSafetySettings().required or not _first_take_enabled():
        return None
    binding = _first_take_binding(minted, binding_factory=binding_factory)
    if binding is None:
        return None
    from anton.core.llm.tracing import TraceContext, reset_trace_context, set_trace_context

    token = set_trace_context(TraceContext(
        session_id=str(conversation_id),
        harness=harness,
        tags=("cowork-first-take",),
        metadata=metadata,
    ))
    try:
        # The task copies the context here, trace included.
        return FirstTake(binding, history, ui_locale=ui_locale).start()
    finally:
        reset_trace_context(token)


def _carries_attachments(request: ResponsesRequest) -> bool:
    """Whether the turn names an uploaded file, which its start reads from the
    file store."""
    if request.attachment_ids:
        return True
    if not isinstance(request.input, list):
        return False
    return any(
        isinstance(item, Content) and item.type == ContentType.file and item.file_id
        for message in request.input
        if isinstance(message.content, list)
        for item in message.content
    )


async def _drop_gate_key(turn_llm: dict | None) -> None:
    """Revoke the turn key the routing gate minted, for a turn that won't run."""
    if turn_llm and turn_llm.get("correlation_id"):
        await revoke_turn_key_quietly(turn_llm["correlation_id"])


def _gate_block(turn_llm: dict | None) -> dict:
    """The llm block of the turn key the routing gate minted; empty when it minted none."""
    gate: TurnLlm | None = (turn_llm or {}).get("llm")
    return gate.block if gate is not None else {}


class ResponsesHandler:
    # Also the class default, so a producer reached without __init__ reads
    # the common case: a person watching who can answer a card.
    interactive: bool = True
    # The turn's web search (fast_search): started beside Jev's decision by
    # `_start_search`, on the MindsHub target `_jev_gate` set, and kept for
    # handle() by `_keep_search_for`. Same reason for the class defaults.
    pending_search: fast_search.PendingSearch | None = None
    _search_target: fast_search.SearchTarget | None = None
    # Jev on MindsHub, which screens the results before an agent reads them.
    _screen_with: jev_route.JevTarget | None = None
    _search_text: str = ""
    # The client shows web sources (client_features): the search fetches their
    # site icons, and the agent's own search results reach it (_formatter_sources).
    _shows_sources: bool = False
    # Jev's context note being read once Jev decides the turn (_jev_note), what
    # it is read from, and whether the files rule it replaced still applies
    # because it couldn't be read whole.
    _jev_note_task: asyncio.Task | None = None
    _note_inputs: tuple[str | None, tuple[str, ...] | None] = (None, ())
    _note_started: float = 0.0
    _files_fallback: bool = False
    # Same reason: no language line unless a request named one.
    ui_locale: str | None = None
    # Same reason: a typed message unless the request said otherwise.
    origin: str | None = None
    schedule_id: str | None = None
    schedule_timezone: str | None = None
    wrap_up_attempt_id: str | None = None
    before_start: Callable[[], Awaitable[None]] | None = None
    tray_input: TrayInput | None = None
    adopt_missing_conversation: bool = True

    def __init__(
        self,
        *,
        principal: Principal | None = None,
        interactive: bool = True,
        mindshub_bearer: str = "",
        ui_locale: str | None = None,
        schedule_id: str | None = None,
        schedule_timezone: str | None = None,
        wrap_up_attempt_id: str | None = None,
        adopt_missing_conversation: bool = True,
    ) -> None:
        self.principal = principal
        # The app's language, normalized from X-Cowork-UI-Locale
        # (cowork.common.ui_locale), for every model call that writes to the
        # user. None for a turn with no request behind it (a scheduled run),
        # which leaves every prompt as it was.
        self.ui_locale = ui_locale
        self.scope = scope_from_principal(principal)
        # The Authorization the gateway validated (cowork.principal.caller_bearer),
        # used only to read the caller's teams and permissions for skill
        # sharing. Empty for a turn with no caller present, such as a
        # scheduled one: that turn gets the fail-closed set, without skills
        # shared only with a team.
        self.mindshub_bearer = mindshub_bearer
        # Skill sharing's view of the caller in MindsHub mode, resolved once
        # per remote turn before its inputs are read (remote_turn_skills).
        self._skill_viewer: SkillViewer | None = None
        # The harness this turn runs: the request's own pick or the stored
        # setting, resolved by handle() from the settings its first unit reads.
        # Anton itself is built lazily, only after Cowork delegates a turn:
        # direct context responses must never build the Anton harness.
        self.harness_name: str | None = None
        self.harness = None
        # Where the request's message came from when not typed ("voice"),
        # saved on its user message (ResponsesRequest.origin). Set by handle().
        self.origin = None
        self.last_conversation_id: str | None = None
        self.last_run_handle: RunHandle | None = None
        # Whether a person is watching this turn and can answer ask_user cards.
        self.interactive = interactive
        # The schedule whose run this turn is. Set by the scheduler only, not
        # read from the request or the conversation: a person chatting in a
        # run's conversation makes ordinary edits.
        self.schedule_id = schedule_id
        # The run's schedule's time zone, so the turn is told the task's
        # local date and time. Set by the scheduler only, like schedule_id.
        self.schedule_timezone = schedule_timezone
        # The Factory Stop wrap-up whose turn this is. Set by the sidecar's
        # own wrap-up start only (cowork.factory.anton_wrap_up), never read
        # from the request: the turn's observers mark the turn the wrap-up's
        # from it (TurnLifecycle.wrap_up_attempt_id), and it goes straight
        # to the agent, whose tools write the note.
        self.wrap_up_attempt_id = wrap_up_attempt_id
        # Whether a request that names a conversation id no conversation has
        # creates the conversation under that id (_read_turn_start), as the
        # composer's first send needs. The sidecar's wrap-up start
        # (cowork.factory.anton_wrap_up) turns it off, so a chat the person
        # deleted refuses the start with 404 and doesn't come back.
        self.adopt_missing_conversation = adopt_missing_conversation
        # The instant first take, started beside the gate by
        # _route_request and handed to the turn's producer if it delegates.
        self.first_take: FirstTake | None = None
        # The gate's scrubbed history, set by _route_request for a direct answer.
        self.routing_history: list[dict] | None = None
        # The org's ZDR state read once the turn is routed, recorded on its lifecycle for the push.
        self.turn_zdr: ZdrState | None = None
        # The org's brand for the turn's artifact builders (_turn_brand), read
        # beside routing so the turn rarely waits for it; None until started.
        self.turn_brand: asyncio.Task[dict | None] | None = None

    def _get_harness(self):
        if self.harness is None:
            self.harness = get_harness(self.harness_name)
        return self.harness

    async def _remote_docs(self, request: ResponsesRequest) -> bool:
        """Whether this remote turn's pod gets the doc tools. Decided once per
        request, before its first unit (the artifact.manage check is async and
        the unit is not), and passed to every place that decides about docs: the
        pod's input, the gate and the host tools never disagree."""
        settings = get_app_settings()
        if not (
            settings.remote_docs_available()
            and _runs_remotely(request)
            and _client_shows_docs(request)
            # A doc tool's answer reaches the pod on the stdin only an
            # interactive turn keeps open.
            and self.interactive
            and self.schedule_id is None
        ):
            return False
        try:
            return await product_permissions.has_product_permission(self.scope, "artifact.manage")
        except Exception:
            logger.warning("[responses] could not check artifact.manage; the turn runs without doc tools",
                           exc_info=True)
            return False

    async def handle(self, request: ResponsesRequest) -> AsyncGenerator[str, None] | Response:
        logger.info("[responses] handle() called — conversation=%s, stream=%s", request.conversation, request.stream)

        await require_product_permission(self.scope, "product.execute")
        from cowork.services.content_safety import check_request
        await check_request(request, scope=self.scope)

        # Identity + the running build into the run's trace metadata;
        # server-derived keys win. The build stamp (ENG-1279) is what lets a
        # metric be attributed to a release instead of to a date on which
        # several changes happened to ship together.
        trace_metadata = build_trace_metadata(identity_trace_metadata(self.principal, request.trace_metadata))
        if self.ui_locale:
            # Server-derived, so it wins over a client key, like the build stamp.
            trace_metadata["ui_locale"] = self.ui_locale
        original_content = self._extract_original_content(request)
        self.origin = request.origin
        disabled = (
            [dc.model_dump() for dc in request.disabled_connections]
            if request.disabled_connections else None
        )

        # Before the reads: the gate and the producer task both scrub history
        # in this request's context, so the vault's secrets are registered
        # first. It needs only the scope.
        await register_vault_secrets(self.scope)
        # The unit reads which always-on skills reach the caller, so their
        # teams are read first (cached per caller). A no-op outside MindsHub mode.
        await self._resolve_skill_viewer(self.scope)
        remote_docs = await self._remote_docs(request)

        # The request's reads run as one unit in a worker thread, which holds a
        # connection only while it reads: none is held across the gate's model
        # call, and a wait for one never stalls the event loop. Attachments are
        # read from the file store, and a turn that names no project by id may
        # start its conversation in the general project, whose folder is
        # checked there, so either waits for a file store slot, as a
        # conversation create without a project id does.
        read_unit = run_efs_unit if _carries_attachments(request) or request.project_id is None else run_db
        from cowork.services.project_access import ProjectRoleRefused

        try:
            start = await read_unit(
                partial(
                    self._read_turn_start, request=request, has_disabled_connections=bool(disabled),
                    remote_docs=remote_docs,
                ),
                scope=self.scope,
            )
        except ProjectRoleRefused as exc:
            # A viewer of the project (ENG-5283): its owner and editors run tasks there.
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        first_take = bool(request.stream) and self.interactive and start.settings.first_take_enabled
        if start.always_on_unread:
            start = await self._settle_always_on(start, read_history=first_take)
        files_known = start.attached_files is None or bool(start.attached_files)
        project = ProjectContext(has_files=files_known, has_instructions=False)
        if start.project_path and start.gate_rows is not None and (first_take or not start.always_on_skills):
            project = await self._read_project_context(start.project_path, files_known=files_known)
        self.harness_name = start.harness_name
        self.last_conversation_id = str(start.conversation_id)

        # A model-comparison side runs on what it was set up with, whatever
        # the client sent: a stale composer pick or a second tab must not
        # change what is being compared. Its messaging connectors are off, so
        # two agents doing the same task don't each send the message.
        if start.comparison_pin is not None:
            self.harness_name = COMPARISON_HARNESS
            try:
                blocked = await blocked_connections(self.scope)
            except Exception:
                # Fail closed: running without the list could reach a
                # messaging app the side must not use.
                logger.exception(
                    "[responses] could not list connections for comparison side %s", start.conversation_id
                )
                raise HTTPException(
                    status_code=503,
                    detail="Couldn't check this comparison's connections. Try again in a moment.",
                )
            request = request.model_copy(update={
                "model": start.comparison_pin.model,
                "reasoning_effort": start.comparison_pin.reasoning_effort,
                "disabled_connections": [
                    *(request.disabled_connections or []),
                    *(DisabledConnection(**entry) for entry in blocked),
                ] or None,
            })
            disabled = [dc.model_dump() for dc in request.disabled_connections] if request.disabled_connections else None

        # Every settings read for this turn, in the gate and in the producer
        # task created below (create_task copies this context), is served from
        # the snapshot the unit loaded. A question with "memory": "off" gets a
        # copy with memory off, so AntonHarness._build_chat_session gives it
        # two empty tiers in its scratch folder and no background passes.
        # A task with its browser switched off gets a copy with it off, so the
        # turn neither offers anton the browser nor scopes the router for it.
        # A turn that didn't ask for the computer gets a copy with it off.
        off: dict = {}
        if request.memory == "off":
            off["memory_enabled"] = False
        if request.browser == "off":
            off["browser_enabled"] = False
        # The computer is the other way round: only a turn that asks for it
        # (`computer: true`, the floating widget's) may get it, so every other
        # turn runs with the switch off.
        if not request.computer and getattr(start.settings, "computer_control_enabled", False):
            off["computer_control_enabled"] = False
        turn_settings = start.settings.model_copy(update=off) if off else start.settings
        # Read once, here, and threaded through: a direct call to the
        # remote producer (tests included) has no ambient settings to read.
        memory_off = memory_reads_off(
            memory_enabled=turn_settings.memory_enabled, memory_mode=turn_settings.memory_mode,
        )
        # Only a client that shows the sources gets their icons.
        self._shows_sources = fast_search.CLIENT_FEATURE in request.client_features
        with use_turn_settings(self.scope, turn_settings):
            # Never raises, and its read is bounded (fetch_turn_brand).
            self.turn_brand = asyncio.create_task(self._turn_brand())
            try:
                route, turn_llm = await self._route_request(
                    conversation_id=start.conversation_id,
                    harness_input=start.harness_input,
                    gate_rows=start.gate_rows,
                    has_attachments=bool(request.attachment_ids),
                    has_disabled_connections=bool(disabled),
                    has_always_on_skills=start.always_on_skills,
                    has_files=project.has_files,
                    has_instructions=project.has_instructions,
                    project_unread=project.unread,
                    project_path=start.project_path,
                    attached_files=start.attached_files,
                    disabled=disabled,
                    is_comparison_side=start.comparison_pin is not None,
                    is_factory_anton=start.factory_anton,
                    is_pinned_schedule=self.schedule_id is not None and request.model is not None,
                    is_wrap_up=self.wrap_up_attempt_id is not None,
                    trace_metadata=trace_metadata,
                    first_take=first_take,
                    has_doc=_turn_needs_doc_agent(request, remote_docs=remote_docs),
                    doc_open=_turn_has_doc(request, remote_docs=remote_docs),
                    is_computer=request.computer,
                    scheduled_prompt=(
                        request.input if self.schedule_id is not None and isinstance(request.input, str) else None
                    ),
                )
                self.turn_zdr = await self._zdr_state_quietly(turn_llm)
            except BaseException:
                # A refused or cancelled request must not leave the take's model call running.
                if getattr(self, "first_take", None) is not None:
                    self.first_take.cancel()
                    self.first_take = None
                self._drop_pending_search()
                raise
            first_take, self.first_take = getattr(self, "first_take", None), None
            # The search Jev kept for the turn (_route_request), if any: the
            # direct answer writes from it, the agent reads it as context.
            pending_search, self.pending_search = self.pending_search, None
            citations = self._shows_sources
            trace_metadata = {
                **trace_metadata,
                "response_route": route.route,
                "response_route_reason": route.reason,
                **({"response_router_provider": route.provider} if route.provider else {}),
                **({"response_router_model": route.model} if route.model else {}),
                **({"response_route_fallback": "true"} if route.fallback else {}),
            }
            # Fields, not template values: the log formatter drops those. A
            # fallback is WARNING so the default level keeps it.
            logger.log(
                logging.WARNING if route.fallback else logging.INFO,
                "Router fell back to the agent" if route.fallback else "Router chose the turn's route",
                extra={
                    "event": "router_fallback" if route.fallback else "router_route",
                    "outcome": route.route,
                    "reason": route.reason,
                    "provider": route.provider,
                    **log_context(conversation_id=start.conversation_id),
                },
            )

            if route.text and first_take is not None:
                # The gate answered: there is nothing to fill the wait for. A
                # Jev direct route keeps the take: its frames wait for the
                # agent to attach them, and the answer cancels it once shown.
                first_take.cancel()
                first_take = None

            if route.route == DIRECT_CONTEXT and route.text:
                # The LLM gate decided and answered in one call.
                try:
                    return await self._handle_direct_response(
                        request=request,
                        conversation_id=start.conversation_id,
                        turn_id=start.turn_id,
                        original_content=original_content,
                        question=prompt_text(start.harness_input),
                        route=route,
                        picks=start.picks,
                    )
                finally:
                    # The gate minted this key for a turn that now never runs.
                    await _drop_gate_key(turn_llm)

            # Jev decided the turn goes direct: the user's own model writes the
            # answer, and can still hand the turn to the agent, so the agent's
            # path below stays ready. None when it routes to the agent.
            answer_binding: RouterBinding | None = None
            answer_history: list[dict] = []
            # A turn that doesn't stream waits for its search here; a streamed
            # one waits in its producer, where the wait can show a step.
            web: fast_search.WebHandoff | None = None
            if not request.stream and pending_search is not None:
                web = await self._settle_search(
                    pending_search, citations=citations,
                    route="direct" if route.route == DIRECT_CONTEXT else "agent",
                )
                pending_search = None
            if route.route == DIRECT_CONTEXT:
                # A context note that couldn't be read whole keeps the old rule:
                # with files, the answer never comes from the web.
                web_allowed = not self._files_fallback
                answer_binding = self._answer_binding(
                    model=request.model, reasoning_effort=request.reasoning_effort, turn_llm=turn_llm,
                    web=web_allowed,
                    # Under ZDR MindsHub drops native web tools; only a known answer turns them off.
                    zdr_on=web_allowed and await self._direct_answer_zdr() is ZdrState.ON,
                )
                answer_history = self.routing_history or _routing_history(
                    start.gate_rows or [], start.harness_input,
                )
                if answer_binding is not None and not request.stream:
                    from anton.core.llm.tracing import TraceContext, reset_trace_context, set_trace_context

                    # Attributes the answer's model call, as the streamed one's is.
                    token = set_trace_context(TraceContext(
                        session_id=str(start.conversation_id),
                        harness=self.harness_name,
                        tags=("cowork-direct",),
                        metadata={**trace_metadata, **({"correlation_id": cid} if (cid := (turn_llm or {}).get("correlation_id")) else {})},
                    ))
                    try:
                        grounded = (
                            await web.screened(wait=_GROUNDED_SCREEN_WAIT_SECONDS) if web is not None else None
                        )
                        completed = await direct_answer.complete_answer(
                            self._grounded_binding(answer_binding) if grounded is not None else answer_binding,
                            history=answer_history, needs_search=route.needs_search, sources=grounded,
                            has_files=route.has_files, unattended=self.schedule_id is not None,
                        )
                    finally:
                        reset_trace_context(token)
                    if isinstance(completed, direct_answer.CompletedAnswer):
                        text = completed.text
                        if _strips_citations(web, grounded=grounded is not None):
                            text = fast_search.strip_citations(text, len(web.search.results))
                        try:
                            return await self._handle_direct_response(
                                request=request,
                                conversation_id=start.conversation_id,
                                turn_id=start.turn_id,
                                original_content=original_content,
                                question=prompt_text(start.harness_input),
                                route=replace(
                                    route, text=text, model=answer_binding.model,
                                    served_model=completed.served_model,
                                ),
                                picks=start.picks,
                                web=web,
                            )
                        finally:
                            # Answered without the agent: no turn runs on the gate's key.
                            await _drop_gate_key(turn_llm)
                    answer_binding = None
                    trace_metadata = {**trace_metadata, **_direct_delegated_metadata(completed.why)}
                elif answer_binding is None:
                    trace_metadata = {**trace_metadata, **_direct_delegated_metadata("no_answer_model")}

            # Built lazily on a direct answer: it may never need the agent.
            harness = None if answer_binding is not None else self._get_harness()

            if request.stream:
                # Detached + resumable. The agent run executes in a background
                # task that writes events to a per-turn buffer; this request just
                # tails the buffer. Closing the connection never reaches the
                # producer — only an explicit /cancel does.
                #
                # The user message is persisted (pending) as the producer's FIRST
                # action, not here (ENG-1231). registry.start() refuses a second
                # turn for a conversation before it builds this turn's buffer or
                # producer, so persisting here, before that check, would commit a
                # pending row whose producer never runs and never finalizes,
                # stranding it out of LLM history. Persisting inside the producer
                # ties the write to the one coroutine that actually runs, so there
                # is at most one pending row per conversation.
                #
                # Created here, before the coroutine, and handed to BOTH: it is
                # the only channel by which a turn delete can tell this producer
                # that the history it is writing into no longer exists (the handle
                # it will be registered under does not exist yet).
                lifecycle = TurnLifecycle(
                    identity=RunIdentity(
                        correlation_id=(turn_llm or {}).get("correlation_id") or str(uuid4()),
                        remote=TurnQueueSettings().is_remote,
                    ),
                    interactive=self.interactive,
                    harness=self.harness_name,
                    picks=start.picks,
                    tray_input=self.tray_input, before_start=self.before_start,
                    zdr=self.turn_zdr,
                    wrap_up_attempt_id=self.wrap_up_attempt_id,
                )

                async def delegated(buffer: StreamBuffer, metadata: dict[str, str], web: fast_search.WebHandoff | None):
                    # Only screened results reach the agent.
                    web = await _for_agent(web)
                    return await self._select_producer(
                        lifecycle=lifecycle,
                        conv_id=start.conversation_id,
                        harness_input=_with_web_results(start.harness_input, web),
                        original_content=original_content,
                        model=request.model,
                        reasoning_effort=request.reasoning_effort,
                        disabled=disabled,
                        harness_name=self.harness_name,
                        harness_id=getattr(harness or self._get_harness(), "id", None),
                        buffer=buffer,
                        turn_id=start.turn_id,
                        trace_tags=request.trace_tags,
                        trace_metadata=metadata,
                        turn_llm=turn_llm,
                        first_take=first_take,
                        memory_off=memory_off,
                        docs=_client_shows_docs(request),
                        remote_docs=remote_docs,
                        web=web,
                    )

                async def produce(buffer: StreamBuffer):
                    # Late frames (the sources' icons) never follow the turn's end.
                    buffer = _FrameGate(buffer) if pending_search is not None else buffer
                    # The search first: its sources are the first thing the
                    # turn shows, and the answer or the agent starts with them.
                    web = await self._wait_for_search(
                        pending_search, citations=citations,
                        route="agent" if answer_binding is None else "direct", buffer=buffer,
                        lifecycle=lifecycle, conv_id=start.conversation_id, original_content=original_content,
                        first_take=first_take, gate_key=turn_llm,
                    )
                    if answer_binding is None:
                        return await delegated(buffer, trace_metadata, web)
                    return await self._produce_answer(
                        lifecycle=lifecycle,
                        conv_id=start.conversation_id,
                        original_content=original_content,
                        question=prompt_text(start.harness_input),
                        route=route,
                        binding=answer_binding,
                        history=answer_history,
                        trace_metadata=trace_metadata,
                        buffer=buffer,
                        delegate=lambda why: delegated(buffer, {**trace_metadata, **_direct_delegated_metadata(why)}, web),
                        first_take=first_take,
                        gate_key=turn_llm,
                        web=web,
                    )

                try:
                    handle = await registry.start(
                        conversation_id=str(start.conversation_id),
                        turn_id=start.turn_id,
                        open_buffer=partial(new_buffer, str(start.conversation_id), start.turn_id),
                        produce=produce,
                        org_id=self.scope.org_id,
                        user_id=self.scope.user_id,
                        lifecycle=lifecycle,
                    )
                except BaseException:
                    if first_take is not None:
                        first_take.cancel()
                    if pending_search is not None:
                        pending_search.cancel()
                    # A refused or cancelled start never runs the turn that would
                    # revoke the gate's key: start() launches the producer after
                    # its last await, so none is running on the key either way.
                    # Shielded, so a dropped connection doesn't cancel the revoke.
                    await asyncio.shield(_drop_gate_key(turn_llm))
                    raise
                self.last_run_handle = handle
                return sse_from_buffer(
                    handle.buffer, 0, watching=(str(start.conversation_id), start.turn_id),
                )

            if first_take is not None:
                first_take.cancel()

            # Non-streaming (legacy/rare): run synchronously within the request.
            # There is nowhere to run it in org mode. Only the streaming branch
            # above has a remote producer (_select_producer dispatches the turn to
            # a worker); this branch drives the harness in this process, and
            # AntonHarness.stream_response refuses in org mode because doing so
            # would execute agent-written code here. Without this check that
            # refusal surfaces as an unhandled RuntimeError from _collect and the
            # client sees an opaque 500. 501 with a concrete instruction instead:
            # this deployment really does not implement a non-streaming turn, which
            # is a statement about what the server can do. The org-mode tenancy
            # guards answer 403 because they refuse a caller rather than admit a
            # missing capability. `stream` defaults to False in ResponsesRequest, so
            # a client can land here by simply omitting the field.
            if not in_process_agent_allowed():
                await _drop_gate_key(turn_llm)
                raise HTTPException(
                    status_code=501,
                    detail=(
                        "This deployment only serves streaming turns. "
                        'Retry the request with "stream": true.'
                    ),
                )
            # The user message is persisted by _collect after the turn (deferred),
            # so the harness reads history WITHOUT the current turn — otherwise the
            # fresh-query history would replay it AND resend it as the live input.
            #
            # The harness gets the conversation detached, and reads its history
            # in units of its own.
            conversation = await run_db(
                partial(_conversation_for_harness, conversation_id=start.conversation_id),
                scope=self.scope,
            )
            web = await _for_agent(web)
            with use_settings_scope(self.scope), use_live_app_launcher(self.principal):
                stream = harness.stream_response(
                    conversation=conversation,
                    input=_with_web_results(start.harness_input, web),
                    model=request.model,
                    reasoning_effort=request.reasoning_effort,
                    disabled_connections=disabled,
                    trace_tags=request.trace_tags,
                    trace_metadata=trace_metadata,
                    ui_locale=self.ui_locale,
                    schedule_id=self.schedule_id,
                    docs=_client_shows_docs(request),
                    zdr=self.turn_zdr,
                    brand=await self._started_turn_brand(),
                )
                if start.factory_anton and self.interactive and self.schedule_id is None and self.harness_name == "anton":
                    context = ObservedTurnContext(
                        conversation_id=str(start.conversation_id), turn_id=start.turn_id, run_id=str(uuid4()),
                        interactive=True, harness=self.harness_name, user_id=self.scope.user_id,
                        org_id=self.scope.org_id, picks=start.picks, wrap_up_attempt_id=self.wrap_up_attempt_id,
                        tray_input=self.tray_input,
                    )
                    async with observe_collected_turn(context=context) as observation:
                        return await self._collect(stream, start.conversation_id, request.model, original_content,
                                                   web=web, observation=observation)
                return await self._collect(
                    stream, start.conversation_id, request.model, original_content, web=web,
                )

    def _read_turn_start(
        self, session: ScopedSession, *, request: ResponsesRequest, has_disabled_connections: bool,
        remote_docs: bool = False,
    ) -> _TurnStart:
        """The request's database work, run as one unit: the turn's settings,
        its attachments, the conversation (read, adopted or created), the turn
        number and the gate's history."""
        # SettingService routes each key to its global, org or user row itself,
        # so it reads through the raw session with the scope passed explicitly.
        settings = SettingService(unsafe_unscoped_session(session), session.scope).load()
        # A per-conversation harness pick (Coding Mode's composer pill)
        # overrides the account default for THIS call only — mirrors the
        # per-conversation model override. Ignored (not raised) when it
        # doesn't name a currently-registered/available harness: a stale
        # client cache (a harness removed since the picker last loaded)
        # must never fail the turn, it just falls back to the
        # account default.
        harness_name = settings.harness
        if request.harness and request.harness in available_harness_ids():
            harness_name = request.harness

        harness_input = self._build_harness_input(request, session=session, remote_docs=remote_docs)
        conversation_service = ConversationService(session)

        if request.conversation:
            try:
                conv_id = UUID(request.conversation)
            except ValueError:
                conv_id = None
            if conv_id is not None:
                try:
                    conversation = conversation_service.get_conversation(conv_id)
                except ValueError as missing:
                    if not self.adopt_missing_conversation:
                        raise HTTPException(status_code=404, detail="Conversation not found") from missing
                    _factory_anton_turn(session, conv_id, None)
                    # Unknown UUID — the composer allocates a conversation id
                    # up front so attachments can be uploaded against it before
                    # the first stream. Adopt it, otherwise those uploads strand
                    # under an id no conversation ever gets (ENG-264).
                    try:
                        conversation = conversation_service.create_conversation(
                            topic=_title_text(harness_input)[:80],
                            project_id=self._resolve_project_id(request, session=session),
                            conversation_id=conv_id,
                            harness=harness_name,
                            model=request.model,
                            reasoning_effort=request.reasoning_effort,
                        )
                    except IntegrityError:
                        # A second first send for this new conversation (a
                        # double click, a client retry) inserted it between
                        # the read above and this insert. Go on with that row:
                        # both requests compute the same turn number, and the
                        # registry refuses whichever reaches it second, while
                        # the first turn answers or after it has ended, since
                        # that turn saved its question.
                        #
                        # Or the id is a conversation outside the caller's
                        # scope, which the read above could not see either:
                        # another person's or another org's. That reads as
                        # absent, a 404, never the IntegrityError's 500.
                        session.rollback()
                        try:
                            conversation = conversation_service.get_conversation(conv_id)
                        except ValueError as exc:
                            raise HTTPException(status_code=404, detail="Conversation not found") from exc
            else:
                # Client sent a non-UUID id (e.g. the legacy timestamp
                # allocator, or a name-based format) — it can't become the
                # row id, so create a fresh conversation and re-link any
                # attachments uploaded against the client's id (ENG-264).
                conversation = conversation_service.create_conversation(
                    topic=_title_text(harness_input)[:80],
                    project_id=self._resolve_project_id(request, session=session),
                    harness=harness_name,
                    model=request.model,
                    reasoning_effort=request.reasoning_effort,
                )
                self._relink_attachments(request.conversation, conversation, session=session)
        else:
            conversation = conversation_service.create_conversation(
                topic=_title_text(harness_input)[:80],
                project_id=self._resolve_project_id(request, session=session),
                harness=harness_name,
                model=request.model,
                reasoning_effort=request.reasoning_effort,
            )

        # MindsHub mode (ENG-4943): a conversation in a project its owner
        # stopped sharing with this person takes no more turns there. Their
        # next project listing gives it back to their own personal-<project>.
        from cowork.services.project_access import (
            VIEWER_RUN_REFUSAL,
            has_lost_access,
            require_project_editor,
            visibility_applies,
        )

        if visibility_applies(session.scope):
            if has_lost_access(session, conversation.project_id):
                raise HTTPException(
                    status_code=404,
                    detail="This conversation's project is no longer shared with you",
                )
            # ENG-5283: a viewer of the project takes no turns in it, in a
            # conversation from before their role changed included.
            # create_conversation refuses a new one the same way.
            require_project_editor(session, conversation.project_id, refusal=VIEWER_RUN_REFUSAL)

        conversation_id = conversation.id
        factory_anton = _factory_anton_turn(session, conversation_id, conversation)
        if self.tray_input is not None and (
            not factory_anton or conversation.harness != "anton" or conversation.project_id != request.project_id
        ):
            raise HTTPException(status_code=409, detail="tray_handoff_changed")
        if factory_anton:
            harness_name = "anton"
        side = ComparisonService(session).contained_side(conversation)
        comparison_pin = _ComparisonPin(side.model, side.reasoning_effort) if side is not None else None
        if comparison_pin is None:
            # A side runs on its own pin, so the request's picks never ran there.
            conversation_service.record_turn_picks(
                conversation=conversation, model=request.model, reasoning_effort=request.reasoning_effort,
                reset=request.reset_picks,
            )
            # The harness runs on the send's own picks: one it leaves out runs on the default,
            # whatever the conversation saved.
            picks = TurnPicks(model=request.model, effort=request.reasoning_effort, carried=frozenset(
                pick for pick, value in (("model", request.model), ("reasoning_effort", request.reasoning_effort))
                if value is not None or pick in request.reset_picks
            ))
        else:
            picks = TurnPicks(model=comparison_pin.model, effort=comparison_pin.reasoning_effort)
        # turn_id: prior message count. The current user message is NOT
        # persisted yet (deferred to the producer for the streaming path), so
        # this is a stable per-conversation index for the buffer file.
        turn_id = conversation_service.message_count(conversation)

        # Shape checks first, then the always-on skills: a turn whose shape the
        # gate cannot route skips the history read, as _route_request skips the gate.
        has_non_text_input = any(block.get("type") != "text" for block in harness_input)
        gate_rows: list[Message] | None = []
        always_on_unread = False
        gate_eligible = ineligible_reason(
            has_non_text_input=has_non_text_input,
            has_attachments=bool(request.attachment_ids),
            # As _route_request: only where no decision model decides the turn.
            has_disabled_connections=has_disabled_connections and jev_route.gate_mode(settings) not in ("jev", "own"),
            is_comparison_side=comparison_pin is not None,
            is_factory_anton=factory_anton,
            is_pinned_schedule=self.schedule_id is not None and request.model is not None,
            is_wrap_up=self.wrap_up_attempt_id is not None,
            has_doc=_turn_needs_doc_agent(request, remote_docs=remote_docs),
            is_computer=request.computer,
        ) is None
        attached_files: tuple[str, ...] = ()
        project_path = None
        if gate_eligible:
            attached_files = self._reads_attached_files(session, conversation_id=conversation_id)
            project_path = conversation.project.path
            rows = self._reads_always_on_rows(session, conversation_id=conversation_id)
            if rows is None:
                # The read failed: the turn goes to the agent as when the
                # history read fails.
                gate_rows = None
            elif rows:
                # Whether one reaches this turn takes its SKILL.md, which this
                # unit does not read (_settle_always_on).
                always_on_unread = True
            else:
                gate_rows = self._read_gate_rows(session, conversation_id=conversation_id)

        return _TurnStart(
            settings=settings,
            harness_name=harness_name,
            harness_input=harness_input,
            conversation_id=conversation_id,
            turn_id=turn_id,
            gate_rows=gate_rows,
            always_on_unread=always_on_unread,
            attached_files=attached_files,
            project_path=project_path,
            comparison_pin=comparison_pin,
            factory_anton=factory_anton,
            picks=picks,
        )

    async def _settle_always_on(self, start: _TurnStart, *, read_history: bool) -> _TurnStart:
        """``start`` once its always-on read is done: whether an always-on
        skill reaches the turn, which parses SKILL.md and so runs as a unit on
        the file store's threads (run_efs_unit), then the gate's history in a
        database unit, as _read_turn_start reads it. A turn an always-on skill
        reaches reads its history only for the first take (`read_history`)."""
        reaches = await run_efs_unit(
            partial(self._reads_always_on_skills, conversation_id=start.conversation_id), scope=self.scope
        )
        if reaches is None:
            # The read failed: the turn goes to the agent as when the history
            # read fails.
            return replace(start, gate_rows=None, always_on_unread=False)
        if reaches and not read_history:
            return replace(start, gate_rows=[], always_on_skills=True, always_on_unread=False)
        gate_rows = await run_db(
            partial(self._read_gate_rows, conversation_id=start.conversation_id), scope=self.scope
        )
        return replace(start, gate_rows=gate_rows, always_on_skills=reaches, always_on_unread=False)

    def _reads_always_on_rows(self, session: ScopedSession, *, conversation_id: UUID) -> bool | None:
        """Whether any skill_access row of the org is always on in MindsHub
        mode (has_always_on_rows): the database half of the always-on read,
        which parses no SKILL.md and lists no skill store. None when the read
        fails, as _reads_always_on_skills."""
        if not sharing_applies(session.scope):
            return False
        try:
            return has_always_on_rows(session=session)
        except PoolTimeoutError:
            raise
        except Exception:
            logger.exception(
                "[responses] could not read the turn's always-on skills; delegating",
                extra=log_context(conversation_id=conversation_id),
            )
            # Rolling back loses nothing: creating or relinking above committed already.
            session.rollback()
            return None

    def _reads_always_on_skills(self, session: ScopedSession, *, conversation_id: UUID) -> bool | None:
        """Whether an always-on skill reaches this turn in MindsHub mode, for
        the viewer handle() resolved (has_always_on_skills). None when the
        read fails: like a failed history read, that sends the turn to the
        agent as a fallback, so the gate never answers past a skill it could
        not check, and the route names no skill that may not exist."""
        if not sharing_applies(session.scope):
            return False
        try:
            conversation = ConversationService(session).get_conversation(conversation_id)
            return has_always_on_skills(
                session.scope,
                project_name=conversation.project.name,
                viewer=self._skill_viewer,
                session=session,
            )
        except PoolTimeoutError:
            raise
        except Exception:
            logger.exception(
                "[responses] could not read the turn's always-on skills; delegating",
                extra=log_context(conversation_id=conversation_id),
            )
            session.rollback()
            return None

    @staticmethod
    def _reads_attached_files(session: ScopedSession, *, conversation_id: UUID) -> tuple[str, ...] | None:
        """The names of the files attached to the conversation on any turn,
        for Jev's context note (at most CONTEXT_FILES of them reach it). None
        when the read fails: the note is then incomplete (`_ContextNote`)."""
        try:
            rows = FileService(session).list_file_rows(attachment_purpose(str(conversation_id)))
            return tuple(str(row.filename) for row in rows if getattr(row, "filename", None))
        except PoolTimeoutError:
            raise
        except Exception:
            logger.warning(
                "[responses] could not read the conversation's attachments", exc_info=True,
                extra=log_context(conversation_id=conversation_id),
            )
            # Rolling back loses nothing: creating or relinking above committed already.
            session.rollback()
            return None

    async def _turn_connections(self) -> list[dict]:
        """The caller's connections for Jev's context note (`listed_connections`),
        kept for `_CONNECTIONS_CACHE_SECONDS` per organization and person: every
        routed turn reads them. On the web the read reuses the route gate's
        long-lived client instead of opening one per turn."""
        key = (self.scope.org_id, self.scope.user_id)
        cached = _connections_cache.get(key)
        if cached is not None and time.monotonic() - cached[0] < _CONNECTIONS_CACHE_SECONDS:
            return cached[1]
        listed = await listed_connections(self.scope, client=jev_route._http_client() if self.scope.org_mode else None)
        _connections_cache[key] = (time.monotonic(), listed)
        while len(_connections_cache) > _CONNECTIONS_CACHE_ENTRIES:
            _connections_cache.pop(next(iter(_connections_cache)))
        return listed

    async def _read_project_context(self, project_path: str, *, files_known: bool) -> ProjectContext:
        """read_project_context on the file store's threads, with no database
        session held. When the read fails, the project is ``unread``: it
        counts as having files, and _route_request sends the turn to the
        agent as a router fallback, since routing failures fail open to the
        agent."""
        try:
            return await run_efs(
                partial(
                    read_project_context, project_path, files_known=files_known,
                    cloud=TurnQueueSettings().is_remote,
                ),
                scope=self.scope,
            )
        except Exception:
            logger.warning("[responses] could not read the project's files and instructions", exc_info=True)
            return ProjectContext(has_files=True, has_instructions=False, unread=True)

    async def _jev_context_note(
        self, *, project_path: str | None, attached_files: tuple[str, ...] | None, disabled: list[dict] | None,
    ) -> _ContextNote:
        """The turn's context note for Jev (`response_routing.context_note`):
        the connected connectors the turn may use, the project's files and the
        first line of its instructions, read on the file store's threads with
        no database session held, and the files attached earlier. A part that
        can't be read is left out and makes the note incomplete; the note
        never fails a turn."""

        def read_project() -> tuple[list[str], str]:
            if not project_path:
                return [], ""
            return project_file_names(project_path, limit=CONTEXT_FILES), project_instructions_line(project_path)

        async def project() -> tuple[list[str], str, bool]:
            try:
                files, instructions = await run_efs(read_project, scope=self.scope)
                return files, instructions, True
            except Exception:
                logger.warning("[responses] could not list the project's files for Jev", exc_info=True)
                return [], "", False

        async def connectors() -> tuple[list[str], bool]:
            off = {(d.get("engine"), d.get("name")) for d in (disabled or [])}
            try:
                listed = await self._turn_connections()
            except Exception:
                logger.info("[responses] could not list the connections for Jev", exc_info=True)
                return [], False
            names = []
            for item in listed:
                engine, name = item.get("engine"), item.get("name")
                if (engine, name) in off or not (name or engine):
                    continue
                names.append(f"{name} ({engine})" if name and engine and engine != name else str(name or engine))
            return names, True

        (files, instructions, project_read), (names, connections_read) = await asyncio.gather(
            project(), connectors(),
        )
        text = context_note(
            connectors=names, project_files=files, attached_files=list(attached_files or ()),
            instructions=instructions,
        )
        return _ContextNote(
            text=text,
            complete=project_read and connections_read and attached_files is not None,
            may_have_files=bool(files) or not project_read or attached_files is None or bool(attached_files),
        )

    @staticmethod
    def _read_gate_rows(session: ScopedSession, *, conversation_id: UUID) -> list[Message] | None:
        """The rows decide_route and the direct answer can use: user and
        assistant messages, at most the direct answer's window (the gate reads
        the newest _MAX_HISTORY_MESSAGES of its text), so neither the read nor
        scrubbing pays for the whole conversation. None when the read fails:
        routing failures send the turn to the agent rather than failing it."""
        try:
            return ConversationService(session).get_recent_messages(
                conversation_id, roles=(Role.user, Role.assistant),
                limit=ANSWER_HISTORY_MESSAGES,
            )
        except PoolTimeoutError:
            raise
        except Exception:
            logger.exception("[responses] could not read the gate's history; delegating")
            # The failed read left its transaction unusable. Rolling it back
            # loses nothing: creating or relinking above committed already.
            session.rollback()
            return None

    async def _route_request(
        self,
        *,
        conversation_id: UUID,
        harness_input: list[dict],
        gate_rows: list[Message] | None,
        has_attachments: bool,
        has_disabled_connections: bool = False,
        has_always_on_skills: bool = False,
        has_files: bool = False,
        has_instructions: bool = False,
        project_unread: bool = False,
        project_path: str | None = None,
        attached_files: tuple[str, ...] | None = (),
        disabled: list[dict] | None = None,
        is_comparison_side: bool = False,
        is_factory_anton: bool = False,
        is_pinned_schedule: bool = False,
        is_wrap_up: bool = False,
        trace_metadata: dict[str, str] | None = None,
        first_take: bool = False,
        has_doc: bool = False,
        doc_open: bool = False,
        is_computer: bool = False,
        scheduled_prompt: str | None = None,
    ) -> tuple[RouteDecision, dict | None]:
        """Run Cowork's narrow pre-Anton gate with only safe text context.

        With `first_take`, the instant first take starts beside the gate on the
        same history and model, left on `self.first_take` for handle() to keep
        or cancel once the route is known.

        `gate_rows` is the history handle()'s first unit read for the gate
        (see _TurnStart). `has_always_on_skills` delegates the turn without a
        gate call: an always-on skill applies to every answer, and only the
        agent's prompt carries it, and `has_instructions` does the same for
        the project's instructions. `project_unread` (ProjectContext.unread)
        does the same as a router fallback, since the project may hold
        instructions nobody could read. `has_files` (read_project_context)
        goes to decide_route.

        `project_path`, `attached_files` and `disabled` make Jev's context
        note (`_jev_context_note`): the project's files and instructions, the
        files attached earlier and the connections the turn may use, read
        when Jev decides the turn and handed to it with its question. A note
        that can't be read whole keeps the old files rule (`_jev_note`).

        When Jev decides, the turn's web search runs beside it
        (`_start_search`). It stays on `self.pending_search` for handle()
        only when Jev says the reply needs the web; otherwise it is dropped.

        The composer's per-conversation model pick (`request.model`) is
        deliberately not passed down: it drives Anton's turn, not the gate
        (see `UserSettings.resolved_gate_model`).

        Returns the decision plus pre-minted turn credentials
        (`{"correlation_id", "llm"}`) for a delegated remote turn to reuse."""
        has_non_text_input = any(block.get("type") != "text" for block in harness_input)
        # Shape checks first: ineligible turns were never given history.
        reason = ineligible_reason(
            has_non_text_input=has_non_text_input,
            has_attachments=has_attachments,
            # Turned-off connections send the turn to the agent where no
            # decision model decides it, as they always have there.
            has_disabled_connections=has_disabled_connections and not await self._decision_model_may_decide(),
            is_comparison_side=is_comparison_side,
            is_factory_anton=is_factory_anton,
            is_pinned_schedule=is_pinned_schedule,
            is_wrap_up=is_wrap_up,
            has_doc=has_doc,
            is_computer=is_computer,
        )
        if reason:
            return RouteDecision(route=DELEGATED_AGENTIC, reason=reason), None
        if has_always_on_skills and not first_take:
            return RouteDecision(route=DELEGATED_AGENTIC, reason="always_on_skills"), None
        if project_unread:
            # The project's files and instructions could not be read. As with
            # instructions, no gate key is minted and no first take written,
            # and the turn counts as a router fallback, as a failed history
            # read does.
            return RouteDecision(route=DELEGATED_AGENTIC, reason="router_unavailable", fallback=True), None
        if has_instructions:
            # Like an always-on skill: the instructions apply to every answer
            # and only the agent's prompt carries them, so no gate key is
            # minted and no first take is written without them.
            return RouteDecision(route=DELEGATED_AGENTIC, reason="project_instructions"), None
        if gate_rows is None:
            # The history read failed. Like any other gate failure, the turn
            # goes to the agent rather than failing.
            return RouteDecision(
                route=DELEGATED_AGENTIC, reason="router_unavailable", fallback=True
            ), None
        # Set once the gate mints a key; a failure after that must revoke it,
        # since no turn will run to do so.
        turn_llm = None
        try:
            history = _routing_history(gate_rows, harness_input)
            # Kept for a direct answer, which reads the same scrubbed rows.
            self.routing_history = history
            # Search and memory routing use the prompt without the clock
            # note that precedes it in a scheduled run's history.
            self._search_text = (
                str(history[-1]["content"]) if scheduled_prompt is None else scrub_credentials(scheduled_prompt)
            )
            if names_memory_request(self._search_text):
                return RouteDecision(route=DELEGATED_AGENTIC, reason="memory_request"), None
            # The gate's LLM call is the only one a direct turn makes, and it
            # is made outside any ChatSession — so without a trace context it
            # reaches MindsHub anonymous, and a direct turn leaves no trace to
            # count (ENG-1851 Done-when #1). Installing one attributes the call
            # to the conversation and stamps the build (ENG-1279), which is what
            # makes the direct/delegated share answerable from traces.
            from anton.core.llm.tracing import (
                TraceContext,
                reset_trace_context,
                set_trace_context,
            )

            trace_token = None
            try:
                # The gate resolves the router role + key ambiently; bind the org scope.
                with use_settings_scope(self.scope):
                    # Minted before the context goes in (it is an auth call, not
                    # an LLM call), so the context can carry the turn's
                    # correlation_id: the gate's trace and Jev's decision
                    # (which inherits this context) share it, making the
                    # decision <-> turn an exact join. Never
                    # turn_id: the gateway renames harness+turn_id traces to
                    # "{harness}:turn-N", which would count these as user turns.
                    # Jev's context note is read beside the mint when a
                    # decision model may decide; dropped below when none does.
                    self._files_fallback = has_files
                    if not has_always_on_skills and not doc_open and await self._decision_model_may_decide():
                        self._start_jev_note(project_path=project_path, attached_files=attached_files, disabled=disabled)
                    binding, turn_llm = await self._router_binding()

                    @cache
                    def binding_for_turn() -> RouterBinding | None:
                        # Share successful resolution (including no model) only
                        # in this request. Exceptions remain retryable by the gate,
                        # which must still propagate a database pool timeout.
                        return binding if binding is not None else _settings_binding()

                    correlation_id = (turn_llm or {}).get("correlation_id")
                    if first_take and await self._first_take_allowed(turn_llm):
                        self.first_take = _start_first_take(
                            binding,
                            binding_factory=binding_for_turn,
                            history=history,
                            conversation_id=conversation_id,
                            harness=self.harness_name,
                            metadata={
                                **(trace_metadata or {}),
                                **({"correlation_id": correlation_id} if correlation_id else {}),
                            },
                            ui_locale=self.ui_locale,
                        )
                    if has_always_on_skills:
                        # The take is a placeholder, never saved, so it may
                        # ignore the skill; the gate's answer may not.
                        return RouteDecision(route=DELEGATED_AGENTIC, reason="always_on_skills"), turn_llm
                    trace_token = set_trace_context(TraceContext(
                        session_id=str(conversation_id),
                        harness=self.harness_name,
                        tags=("cowork-gate",),
                        metadata={
                            **(trace_metadata or {}),
                            **({"correlation_id": correlation_id} if correlation_id else {}),
                        },
                    ))
                    gate_started = time.monotonic()
                    jev, jev_may_fall_back = await self._turn_gate(turn_llm)
                    if callable(jev) and not doc_open:
                        # Only a decision model reads the note; it awaits it (_jev_note).
                        if self._jev_note_task is None:
                            self._start_jev_note(
                                project_path=project_path, attached_files=attached_files, disabled=disabled,
                            )
                    elif self._jev_note_task is not None:
                        self._jev_note_task.cancel()
                        self._jev_note_task = None
                    if jev == "off":
                        # The organization opted out of Jev: no fast path on
                        # MindsHub, and no LLM gate in its place, so every
                        # turn runs the agent.
                        decision = RouteDecision(route=DELEGATED_AGENTIC, reason="jev_disabled")
                    elif jev == "zdr_on" or (
                        # A doc-open turn skips Jev for the LLM gate, whose MindsHub model ZDR refuses.
                        doc_open and callable(jev) and jev_may_fall_back is not None and not await jev_may_fall_back()
                    ):
                        # ZDR: MindsHub refuses Jev and the LLM gate's model, so the agent decides.
                        decision = RouteDecision(route=DELEGATED_AGENTIC, reason="zdr_on")
                    else:
                        decision = await decide_route(
                            history=history,
                            has_non_text_input=has_non_text_input,
                            has_attachments=has_attachments,
                            has_disabled_connections=has_disabled_connections,
                            has_files=has_files,
                            after_router_answer=_last_answer_harness(gate_rows) == DIRECT_HARNESS,
                            binding=binding,
                            binding_factory=binding_for_turn,
                            # Jev cannot be told a doc is open; the LLM gate is.
                            jev=None if doc_open else jev,
                            jev_may_fall_back=jev_may_fall_back,
                            ui_locale=self.ui_locale,
                            scheduled_prompt=scheduled_prompt,
                            unattended=self.schedule_id is not None,
                        )
                    if self._files_fallback and decision.reason == "jev_direct" and decision.needs_search:
                        # The note couldn't be read whole: the rule it replaced.
                        decision = RouteDecision(
                            route=DELEGATED_AGENTIC, reason="files_present", provider="jev",
                            model=decision.model, p_direct=decision.p_direct,
                        )
                    gate_ms = round((time.monotonic() - gate_started) * 1000)
                    search_fields = self._keep_search_for(decision)
                    # warning, not info: this deployment's LOG_LEVEL defaults to
                    # WARNING (app_settings.py's own default too), so an info-level
                    # line here is silently dropped everywhere it would actually
                    # be read from — found live on staging, zero [gate] lines
                    # across 8 real requests until this was bumped. Fields, not
                    # template values: the log formatter drops those.
                    logger.warning(
                        "Router gate decided the turn's route",
                        extra={
                            "event": "router_gate_decided",
                            "outcome": decision.route,
                            "reason": decision.reason,
                            "provider": decision.provider,
                            "duration_ms": gate_ms,
                            # Jev's probability of a direct answer, when Jev decided.
                            "p_direct": decision.p_direct,
                            # The turn's web search, when one was started (fast_search).
                            **search_fields,
                            **log_context(conversation_id=conversation_id),
                        },
                    )
            finally:
                if trace_token is not None:
                    reset_trace_context(trace_token)
                if self._jev_note_task is not None:
                    self._jev_note_task.cancel()
                    self._jev_note_task = None
            return decision, turn_llm
        except (ProductPermissionDenied, ProductPermissionUnavailable):
            self._drop_pending_search()
            await self._drop_gate_key_and_take(turn_llm)
            raise
        except PoolTimeoutError:
            # No database connection freed in time. The agent would meet the
            # same full pool, so the request is refused (503), not delegated.
            self._drop_pending_search()
            await self._drop_gate_key_and_take(turn_llm)
            raise
        except Exception:
            # Non-authorization routing failures may delegate to the agent,
            # which mints its own key.
            logger.exception("[responses] routing gate failed — delegating")
            self._drop_pending_search()
            await self._drop_gate_key_and_take(turn_llm)
            return RouteDecision(
                route=DELEGATED_AGENTIC, reason="router_unavailable", fallback=True
            ), None
        except BaseException:
            # Cancelled (the client went away) after the mint: no turn runs on
            # the key. Shielded, so the same cancellation can't stop the revoke.
            self._drop_pending_search()
            await asyncio.shield(self._drop_gate_key_and_take(turn_llm))
            raise

    async def _drop_gate_key_and_take(self, turn_llm: dict | None) -> None:
        """Revoke the gate's key after a gate failure, cancelling the first take
        first: it runs on that key, and handle() would otherwise hand it to the
        agent to fail on a revoked key."""
        if turn_llm and getattr(self, "first_take", None) is not None:
            self.first_take.cancel()
            self.first_take = None
        await _drop_gate_key(turn_llm)

    async def _turn_gate(self, turn_llm: dict | None):
        """`_jev_gate` with the organization's ZDR applied, plus whether a failed
        decision may fall back to the LLM gate (None: it may). Jev, or the LLM gate on
        MindsHub, under ZDR is "zdr_on"; the org's own model keeps deciding."""
        settings = await run_on_unit_threads(partial(get_user_settings, self.scope))
        jev = self._jev_gate(turn_llm, settings)
        mode = jev_route.gate_mode(settings)
        if not callable(jev):
            # The LLM gate on MindsHub: ZDR refuses its model, as in "own" mode's fallback.
            if (
                mode == "llm" and settings.resolved_router_provider is Provider.MINDS_CLOUD
                and await self.zdr_on(turn_llm, settings)
            ):
                return "zdr_on", None
            return jev, None
        if mode == "jev":
            return ("zdr_on" if await self.zdr_on(turn_llm, settings) else jev), None
        if mode == "own" and settings.resolved_router_provider is Provider.MINDS_CLOUD:

            async def may_fall_back() -> bool:
                return not await self.zdr_on(turn_llm, settings)

            return jev, may_fall_back
        return jev, None

    async def _first_take_allowed(self, turn_llm: dict | None) -> bool:
        """The take runs on the gate's model, so under ZDR it is skipped when that model is on MindsHub."""
        settings = await run_on_unit_threads(partial(get_user_settings, self.scope))
        if settings.resolved_router_provider is not Provider.MINDS_CLOUD:
            return True
        return not await self.zdr_on(turn_llm, settings)

    async def _turn_brand(self) -> dict | None:
        """The org's brand for this turn's artifact builders (ENG-5738,
        cowork.services.org_branding.fetch_turn_brand), read as the caller:
        in hosted org mode with the Authorization the gateway validated, on
        the desktop with the MindsHub credential the app handed over. None
        without one (a scheduled run in org mode, a signed-out desktop), on a
        self-hosted server, which asks MindsHub nothing, and whenever it
        can't be read: the turn runs without a brand, never fails for it."""
        scope = getattr(self, "scope", None)
        if scope is None:
            return None
        from cowork.common.settings import runtime_credential

        # The desktop app sends no MindsHub credential with /responses (it is
        # no hub call, and Electron overwrites its Authorization), so a
        # desktop turn reads with the one the app handed over at sign-in
        # (runtime_credential), as its in-process MindsHub calls do.
        bearer = select_hub_credential(
            org_mode=scope.org_mode,
            org_id=scope.org_id,
            org_bearer=getattr(self, "mindshub_bearer", "") or "",
            local_credential=runtime_credential.get_minds_credential() or "",
        )
        if not bearer:
            return None
        return await fetch_turn_brand(
            bearer_token=bearer, org_id=scope.org_id or "", user_id=scope.user_id or "",
        )

    async def _started_turn_brand(self) -> dict | None:
        """The brand handle() started reading at the turn's start, or None
        for a turn that didn't come through it."""
        task = getattr(self, "turn_brand", None)
        return await task if task is not None else None

    async def _zdr_state_quietly(self, turn_llm: dict | None) -> ZdrState | None:
        """``zdr_state`` for a path that must not fail the turn: None when it can't be asked
        without a settings read, which the producer then makes from the turn's snapshot."""
        try:
            has_credential = (
                (self.scope.org_mode and getattr(self, "mindshub_bearer", None))
                or _gate_block(turn_llm).get("api_key")
            )
            if not has_credential:
                return None
            return await self.zdr_state(turn_llm)
        except PoolTimeoutError:
            raise
        except Exception:
            logger.warning("Could not read ZDR for the turn", exc_info=True)
            return None

    async def _direct_answer_zdr(self) -> ZdrState | None:
        """ZDR for a direct answer's web tools: the turn's read, else, on the desktop, one on the
        stored MindsHub key when the answer runs there. None when it can't be read."""
        if self.turn_zdr is not None:
            return self.turn_zdr
        settings = await run_on_unit_threads(partial(get_user_settings, self.scope))
        if settings.resolved_planning_provider is not Provider.MINDS_CLOUD:
            return None
        try:
            self.turn_zdr = await self.zdr_state(None, settings)
        except PoolTimeoutError:
            raise
        except Exception:
            logger.warning("Could not read ZDR for the direct answer", exc_info=True)
        return self.turn_zdr

    async def zdr_on(self, turn_llm: dict | None = None, settings: UserSettings | None = None) -> bool:
        """Whether ZDR is on for this turn's organization (unknown counts as on)."""
        return await self.zdr_state(turn_llm, settings) is not ZdrState.OFF

    async def zdr_state(self, turn_llm: dict | None = None, settings: UserSettings | None = None) -> ZdrState:
        """ZDR for this turn's organization.
        Asks as the caller on the web, else on the MindsHub key the turn uses."""
        if self.scope.org_mode and self.mindshub_bearer:
            bearer = self.mindshub_bearer
        else:
            # A remote turn's minted key, else the stored key (on the desktop, the held credential).
            bearer = _gate_block(turn_llm).get("api_key")
            if not bearer:
                if settings is None:
                    settings = await run_on_unit_threads(partial(get_user_settings, self.scope))
                if mindshub_zdr.self_hosted_skips_zdr(settings):
                    return ZdrState.UNKNOWN
                bearer = inference_api_key_str(settings, Provider.MINDS_CLOUD)
        return await mindshub_zdr.zdr_state(
            bearer_token=bearer or "", org_id=self.scope.org_id or "", user_id=self.scope.user_id or "",
        )

    def _jev_gate(self, turn_llm: dict | None, settings: UserSettings | None = None):
        """How this turn is gated: a decision callable, "off" when the turn
        answers on MindsHub and the organization opted out of Jev there, or
        None for the LLM gate. A decision MindsHub refuses falls back to the
        LLM gate (`decide_route`).

        The organization's own decision model, when configured, decides for
        every provider: configuring it is the opt-in, so the Jev opt-out does
        not apply to it. Otherwise Jev on MindsHub decides turns that answer
        on MindsHub, on the turn's minted key when the gate minted one, else
        on the stored MindsHub key. Turns on other providers, or on MindsHub
        with no key to ask Jev with, keep the LLM gate."""
        settings = settings or get_user_settings(self.scope)
        queue_settings = TurnQueueSettings()
        mode = jev_route.gate_mode(settings)
        self._search_target = None
        self._screen_with = None
        if mode == "llm":
            return None
        if mode == "off":
            return "off"
        if mode == "own":
            target = jev_route.own_decision_target(settings)
            model = jev_route.decision_model_for(settings, queue_settings)
        else:
            block = _gate_block(turn_llm)
            if block.get("base_url") and block.get("api_key"):
                base_url, key = block["base_url"], block["api_key"]
            else:
                # The key turns bill with, so a desktop's decision bills its pinned organization.
                key = inference_api_key_str(settings, Provider.MINDS_CLOUD)
                if not key:
                    return None
                base_url = minds_chat_base_url(settings.minds_url)
            target = jev_route.JevTarget.mindshub(base_url, key)
            # Jev on MindsHub screens the results before an agent reads them.
            self._screen_with = target
            if settings.resolved_web_search_provider is WebSearchProvider.MINDSHUB:
                # The turn answers on MindsHub: so does its search.
                self._search_target = fast_search.SearchTarget(base_url=base_url, api_key=key)
            # The decisions model chosen in Settings, while MindsHub lists it; else Jev.
            model = jev_route.decision_model_for(settings, queue_settings)
        own_search = _own_search_target(settings)
        if own_search is not None:
            # The organization's own provider: the server searches with it.
            self._search_target = own_search

        async def ask(messages: list[dict]) -> jev_route.JevRoute:
            # Only now has the turn passed the code checks: the search starts
            # beside the decision, and Jev reads the context note with it.
            self._start_search(speculative=True)
            note = await self._jev_note()
            return await jev_route.decide(
                target=target,
                messages=fit_jev_history(messages, reserve=len(note)) if note else messages,
                model=model,
                timeout_seconds=queue_settings.jev_route_timeout_seconds,
                min_p_direct=queue_settings.jev_route_min_p_direct,
                context=note,
            )

        return ask

    def _start_jev_note(
        self, *, project_path: str | None, attached_files: tuple[str, ...] | None, disabled: list[dict] | None,
    ) -> None:
        """Start reading Jev's context note (`_jev_context_note`)."""
        self._note_inputs = (project_path, attached_files)
        self._note_started = time.monotonic()
        self._jev_note_task = asyncio.create_task(self._jev_context_note(
            project_path=project_path, attached_files=attached_files, disabled=disabled,
        ))

    async def _decision_model_may_decide(self) -> bool:
        """Whether a decision model (Jev, or the organization's own) gates
        this turn by its settings, so its context note is worth starting
        before the gate's key mint. Never raises: on doubt it says no, and
        the note starts once the gate is known."""
        try:
            settings = await run_on_unit_threads(partial(get_user_settings, self.scope))
            return jev_route.gate_mode(settings) in ("jev", "own")
        except PoolTimeoutError:
            raise
        except Exception:
            return False

    async def _jev_note(self) -> str:
        """The context note `_route_request` started reading, or "" when there
        is none or it isn't read within `_CONTEXT_NOTE_SECONDS`. A note that
        isn't complete keeps the rule it replaced (`_files_fallback`): a
        direct route that would search the web goes to the agent when the
        turn may have files, and a direct answer gets no web tools there."""
        task, self._jev_note_task = self._jev_note_task, None
        if task is None:
            return ""
        try:
            # The cap runs from the read's own start, beside the key mint.
            budget = max(0.0, self._note_started + _CONTEXT_NOTE_SECONDS - time.monotonic())
            note = task.result() if task.done() else await asyncio.wait_for(task, budget)
        except Exception:
            logger.info("[responses] Jev's context note was not read in time", exc_info=True)
            project_path, attached = self._note_inputs
            # The read the note replaced, as before it: does the project hold a file?
            has_files = attached is None or bool(attached) or (
                bool(project_path) and (await self._read_project_context(project_path, files_known=False)).has_files
            )
            note = _ContextNote(text="", complete=False, may_have_files=has_files)
        self._files_fallback |= not note.complete and note.may_have_files
        return note.text

    def _start_search(self, *, speculative: bool) -> None:
        """Start the turn's web search on MindsHub, once: on a turn Jev decides
        on MindsHub (`_jev_gate` set the target), with web search allowed for
        the turn (the deployment's switches; ZDR keeps Jev from deciding at
        all), for a message short enough to be a search, and with the search
        settings on. ``speculative``: started before Jev answered."""
        if self._files_fallback or self.pending_search is not None or self._search_target is None:
            return
        queue_settings = TurnQueueSettings()
        if not queue_settings.fast_search_enabled or (
            speculative and not queue_settings.speculative_search_enabled
        ):
            return
        query = fast_search.search_query(self._search_text)
        # The deployment's switches (ANTON_INTERNET_RESEARCH_ENABLED,
        # ANTON_WEB_SEARCH_ENABLED); ZDR keeps Jev on MindsHub from deciding at all.
        if query is None or "web_search" not in _allowed_web_tools(Provider.MINDS_CLOUD):
            return
        target, mode = self._search_target, fast_search.mode_for(query)
        timeout = queue_settings.fast_search_timeout_seconds
        # Jev screens the results for instructions aimed at the agent as soon
        # as they land; without Jev on MindsHub no agent reads them.
        screen = partial(
            fast_search.screen, target=self._screen_with, model=queue_settings.jev_route_model,
            timeout_seconds=queue_settings.jev_route_timeout_seconds,
        ) if self._screen_with is not None else None
        self.pending_search = fast_search.PendingSearch(
            lambda: fast_search.search(target, query=query, mode=mode, timeout_seconds=timeout),
            query=query, mode=mode, speculative=speculative, budget_seconds=timeout, icons=self._shows_sources,
            screen=screen,
        )

    def _keep_search_for(self, decision: RouteDecision) -> dict:
        """Keep the turn's web search only when Jev decided and says the reply
        needs the web, starting it now when it wasn't started beside Jev;
        otherwise drop it. The log fields that say what happened."""
        jev_decided = decision.provider == "jev" and decision.reason in ("jev_direct", "jev_needs_agent")
        search = self.pending_search
        if jev_decided and decision.needs_search:
            if search is None:
                self._start_search(speculative=False)
                search = self.pending_search
            if search is None:
                return {}
            found = search.result_now()
            return {
                "search_mode": search.mode,
                "speculative_search": "used" if search.speculative else None,
                "search_ms": found.search_ms if found is not None else None,
            }
        self._drop_pending_search()
        if search is None:
            return {}
        return {"search_mode": search.mode, "speculative_search": "dropped"}

    def _drop_pending_search(self) -> None:
        search, self.pending_search = self.pending_search, None
        if search is not None:
            search.cancel()

    async def _settle_search(
        self, pending: fast_search.PendingSearch | None, *, citations: bool,
        route: Literal["direct", "agent"], buffer=None,
    ) -> fast_search.WebHandoff | None:
        """Wait for the turn's search, within its budget, and say what it found.

        On a streamed turn (`buffer`) whose client shows sources, a search
        still running puts up the "Searching the web" step first, and results
        go out as one ``response.web_sources`` event: after Jev decided, so a
        turn that needs no web never flashes sources. None when there is no
        search or it found nothing in time; the turn then runs as before."""
        if pending is None:
            return None
        started = time.monotonic()
        waited = not pending.done()
        if waited and buffer is not None and citations:
            await buffer.append("sse", {"sse": sse_frame("response.in_progress", fast_search.searching_step(pending.query))})
        found = await pending.result(max_wait=_AGENT_SEARCH_WAIT_SECONDS if route == "agent" else None)
        # warning, not info: deployments log at WARNING, and this line is how
        # the search's speed and use are measured. Fields, not template values.
        logger.warning(
            "Web search settled for the turn",
            extra={
                "event": "fast_search_settled",
                "outcome": "results" if found is not None else "none",
                "route": route,
                "search_mode": pending.mode,
                "speculative_search": "used" if pending.speculative else None,
                "search_ms": found.search_ms if found is not None else None,
                "wait_ms": round((time.monotonic() - started) * 1000) if waited else 0,
                "results": len(found.results) if found is not None else 0,
            },
        )
        if found is None:
            return None
        # The icons in by now; the sources never wait for the rest.
        web = fast_search.WebHandoff(
            search=found, citations=citations, icons=pending.take_icons(), screening=pending.screening(),
        )
        event = web.event(route=route)
        if buffer is not None and event is not None:
            await buffer.append("sse", {"sse": sse_frame(fast_search.SOURCES_EVENT, event)})
            # Icons still on their way go out again with the same sources, once.
            task = asyncio.create_task(_resend_with_icons(pending, web, buffer), name="cowork-fast-search-icons-resend")
            _resend_tasks.add(task)
            task.add_done_callback(_resend_tasks.discard)
        return web

    async def _wait_for_search(
        self, pending: fast_search.PendingSearch | None, *, citations: bool, route: Literal["direct", "agent"],
        buffer, lifecycle: TurnLifecycle, conv_id: UUID, original_content, first_take: FirstTake | None,
        gate_key: dict | None,
    ) -> fast_search.WebHandoff | None:
        """A streamed turn's wait for its search (`_settle_search`), before its
        producer runs. The question is saved (pending) first, so a Stop while
        the turn waits keeps it, as a Stop before an agent turn's first output
        does; the producer then reuses it (``lifecycle.question_id``). A Stop
        or a failure here ends the turn: the search, the first take and the
        gate's key go, and the question's pending flag is cleared."""
        if pending is None:
            return None
        scope = scope_from_principal(self.principal)
        try:
            async def save_question() -> None:
                async with conversation_writes(conv_id):
                    saved = await run_db(
                        partial(
                            _save_remote_question, lifecycle=lifecycle, conversation_id=conv_id,
                            content=original_content, origin=self.origin,
                        ),
                        scope=scope,
                    )
                if saved is not None:
                    await mark_question_saved(lifecycle=lifecycle, conversation_id=str(conv_id))

            await run_to_completion(save_question())
            return await self._settle_search(pending, citations=citations, route=route, buffer=buffer)
        except BaseException as exc:
            pending.cancel()
            if first_take is not None:
                first_take.cancel()
            await asyncio.shield(_drop_gate_key(gate_key))
            if lifecycle.question_id is not None and not lifecycle.discarded:
                # No answer to save: the unit only clears the question's pending flag.
                try:
                    async with conversation_writes(conv_id):
                        await run_to_completion(run_db(partial(
                            _save_answer, lifecycle=lifecycle, conversation_id=conv_id,
                            question_id=lifecycle.question_id, text="", events=(), tool_rows=(), harness=None,
                        ), scope=scope))
                except Exception:
                    logger.exception(
                        "[responses] could not finish the question of a turn stopped during its search",
                        extra=log_context(conversation_id=conv_id),
                    )
            if not lifecycle.discarded and not buffer.is_closed:
                await buffer.close("cancelled" if isinstance(exc, asyncio.CancelledError) else "error")
            await _seal_unterminated_buffer(buffer, lifecycle, conv_id)
            raise

    def _search_offered(self) -> bool:
        """Whether this turn's search is one Cowork offers, so the agent's own
        searches are shown: the organization's ``web_search_provider`` (unset:
        MindsHub on MindsHub, else none) is MindsHub on a turn that answers
        there, or its own provider with a key. With "none", or own keys and no
        provider, nothing new is shown: the turn runs as before these existed.
        Read from the turn's settings snapshot; False when it can't be read."""
        try:
            settings = get_user_settings(self.scope)
        except Exception:
            return False
        provider = settings.resolved_web_search_provider
        if provider is WebSearchProvider.MINDSHUB:
            return settings.resolved_planning_provider is Provider.MINDS_CLOUD
        return provider is not WebSearchProvider.NONE and settings.web_search_api_key is not None

    def _formatter_sources(self, web: fast_search.WebHandoff | None) -> dict:
        """The formatter's ``web_sources`` keyword for an agent turn whose
        client shows sources and whose search Cowork offers (`_search_offered`):
        the agent's own search results, numbered after the server's search's
        (`web_sources.TurnSources`). Nothing otherwise, so a formatter without
        the keyword keeps working and a turn with no offered search sends no
        new event."""
        if not self._shows_sources or not self._search_offered():
            return {}
        from cowork.harnesses.anton_harness.web_sources import TurnSources

        return {"web_sources": TurnSources(web.search if web is not None else None)}

    def _grounded_binding(self, binding: RouterBinding) -> RouterBinding:
        """`binding` at the least reasoning effort its model offers, for the
        grounded direct answer: its sources are in the prompt, so the call is
        a short write-up, and the time to its first word is the point."""
        from cowork.turnqueue.producer import lowest_offered_effort

        try:
            effort = lowest_offered_effort(
                binding.model, get_user_settings(self.scope),
                org_id=self.scope.org_id, user_id=self.scope.user_id, current=binding.reasoning_effort,
            )
        except Exception:
            logger.info("[direct] could not read the model's efforts; keeping the turn's", exc_info=True)
            return binding
        return replace(binding, reasoning_effort=effort)

    async def _direct_served_events(
        self, model: str | None, served: str | None, **fields,
    ) -> list[dict]:
        """A direct answer's ``response.served_models`` event, when a router wrote it."""
        from cowork.harnesses.anton_harness.served_models import served_models_event, served_models_payload

        if not model or not served:
            return []
        payload = served_models_payload((("planning", model, served),), await self._router_ids())
        return [] if payload is None else [served_models_event(payload, **fields)]

    async def _router_ids(self, *, bound_scope: bool = False) -> frozenset[str]:
        """The router ids (`auto`) whose replies get a served-model label (ENG-5543).

        ``bound_scope`` reads the scope the remote producer binds, so its turn snapshot answers.
        """
        try:
            # A thread: outside a turn's snapshot this reads the database.
            settings = await asyncio.to_thread(get_user_settings, None if bound_scope else self.scope)
            return settings._minds_router_ids()
        except Exception:
            logger.info("Could not read the router ids; no served-model label", exc_info=True)
            return frozenset()

    def _answer_binding(
        self, *, model: str | None, reasoning_effort: str | None = None, turn_llm: dict | None,
        web: bool = True, zdr_on: bool = False,
    ) -> RouterBinding | None:
        """The model that writes a direct answer the gate routed: the
        composer's pick, else the planning model, on the planning provider,
        which is the user's own keys when they brought them, at the reasoning
        effort the composer picked when the model offers it, else the one saved
        for the planning model while that model answers. A MindsHub turn uses the key the gate
        minted for it when there is one. None when no model resolves, which
        delegates. Without `web`, it has no web tools and delegates what
        needs them."""
        settings = get_user_settings(self.scope)
        answer_model = model or settings.resolved_planning_model
        if not answer_model:
            return None
        provider_kind = settings.resolved_planning_provider
        block = _gate_block(turn_llm)
        try:
            if provider_kind is Provider.MINDS_CLOUD and block.get("base_url") and block.get("api_key"):
                from anton.core.llm.openai import OpenAIProvider

                from cowork.turnqueue.producer import _turn_effort

                provider = OpenAIProvider(
                    api_key=block["api_key"],
                    base_url=block["base_url"],
                    flavor=OpenAIProvider.FLAVOR_MINDS_PASSTHROUGH,
                )
                # The minted provider carries no effort of its own, unlike the
                # stored-settings one below, so the effort is chosen here as a
                # web turn chooses it.
                reasoning_effort = _turn_effort(
                    answer_model, reasoning_effort, settings,
                    org_id=self.scope.org_id, user_id=self.scope.user_id,
                )
            else:
                provider = build_llm_client(model_override=model, settings=settings).planning_provider
        except Exception:
            logger.warning("[direct] could not build the answer's provider; delegating", exc_info=True)
            return None
        return RouterBinding(
            provider=provider, model=answer_model, label=provider_kind.value,
            reasoning_effort=reasoning_effort, web_tools=_allowed_web_tools(provider_kind, zdr_on=zdr_on) if web else frozenset(),
        )

    async def _router_binding(self) -> tuple[RouterBinding | None, dict | None]:
        """Hosted orgs keep no stored Minds key (remote turns mint one), so the
        gate mints its own per-turn key here and hands it back for the
        delegated turn to reuse. Everywhere else the stored settings apply."""
        if not TurnQueueSettings().is_remote:
            return None, None
        settings = get_user_settings(self.scope)
        if (settings.resolved_router_provider is not Provider.MINDS_CLOUD
                or provider_api_key(settings, Provider.MINDS_CLOUD) is not None):
            return None, None
        from anton.core.llm.openai import OpenAIProvider
        from cowork.turnqueue.producer import mint_turn_llm, turn_coding_model, turn_zdr_blocked

        corr = str(uuid4())
        zdr_blocked = turn_zdr_blocked(settings, self.scope.org_id)
        gate = await mint_turn_llm(
            org_id=self.scope.org_id,
            user_id=self.scope.user_id,
            correlation_id=corr,
            settings=TurnQueueSettings(),
            workspace_id=getattr(settings, "hub_workspace_id", "") or None,
            coding_model=turn_coding_model(settings, self.scope.org_id, zdr_blocked),
            zdr_blocked=zdr_blocked,
        )
        provider = OpenAIProvider(
            api_key=gate.block["api_key"],
            base_url=gate.block["base_url"],
            flavor=OpenAIProvider.FLAVOR_MINDS_PASSTHROUGH,
        )
        # Built outside LLMClient, so nothing else names this call's role.
        provider.trace_role = "router"
        binding = RouterBinding(
            provider=provider,
            model=settings.resolved_gate_model or MINDS_FREE_MODEL,
            label=Provider.MINDS_CLOUD.value,
        )
        # The producer reuses this key, with its prefix and the lifetime auth gave it.
        return binding, {"correlation_id": corr, "llm": gate}

    async def _handle_direct_response(
        self,
        *,
        request: ResponsesRequest,
        conversation_id: UUID,
        turn_id: int,
        original_content,
        question: str,
        route: RouteDecision,
        picks: TurnPicks | None = None,
        web: fast_search.WebHandoff | None = None,
    ) -> AsyncGenerator[str, None] | Response:
        """Return the router model's direct answer without initializing Anton.

        `question` is the text the turn was sent with (prompt_text), which a
        figure in the answer may repeat. `picks` goes to the turn's observers
        (TurnLifecycle.picks). `web` is the search a grounded answer (one that
        doesn't stream) was written from, saved with it."""
        # One id for the turn, not one per consumer: both halves quote it on a
        # failure. The streaming half also carries it on the turn's identity,
        # which registry.start records in the turn index on the Redis backend,
        # so there the Reference a user reports resolves in the index too; the
        # non-streaming half leaves only the log line.
        from cowork.services.content_safety import check_content
        await check_content(route.text, purpose="output", scope=self.scope)
        corr = f"direct-{uuid4()}"
        if not request.stream:
            text = route.text
            sources = await self._direct_figure_sources(
                conversation_id=conversation_id, answer=text, question=question,
            )
            web_event = web.event(route="direct") if web is not None else None
            events = [*([web_event] if web_event else []), {
                "type": "response.output_text.delta",
                "delta": text,
                "response_route": route.route,
                "response_route_reason": route.reason,
            }, _DIRECT_MEMORY_READ.payload(), *await self._direct_served_events(route.model, route.served_model), *(
                [] if sources is None else [{
                    "type": "response.figure_sources",
                    **sources.model_dump(mode="json"),
                }]
            ), {"type": "response.completed"}]
            # Only screened results are saved: later agent turns replay them.
            screened = await web.screened(wait=_SCREEN_WAIT_SECONDS) if web is not None else None

            def save_turn(session: ScopedSession) -> UUID:
                service = ConversationService(session)
                user_message = service.save_user_message(conversation_id, original_content, **_origin_kw(self.origin))
                assistant_message = service.save_assistant_turn(
                    conversation_id, text, events, harness=DIRECT_HARNESS, tool_rows=_web_rows(screened, text, ()),
                )
                return _turn_anchor_id(user_message, assistant_message)

            try:
                async with conversation_writes(conversation_id):
                    anchor_id = await run_db(save_turn, scope=self.scope)
            except (MissingTenantScopeError, PoolTimeoutError):
                # server.py classifies both on purpose: a missing org scope is a
                # 401, and a database with no free connection (DatabaseBusy
                # included) is a 503 with Retry-After. The blanket clause below
                # would answer either as a 500.
                raise
            except Exception:
                # Without this the escape reaches the client as Starlette's bare
                # 500: no body, no code, no id. Same shape the delegated
                # non-streaming path raises, so a caller reads one body whichever
                # producer answered.
                logger.exception(
                    "[responses] direct turn failed",
                    extra=log_context(request_id=corr, conversation_id=conversation_id),
                )
                raise HTTPException(
                    status_code=500,
                    detail=response_failed_payload(
                        GENERIC_TURN_ERROR_MESSAGE, GENERIC_TURN_ERROR_CODE, request_id=corr,
                    ),
                )
            return Response(
                status=ResponseStatus.completed,
                model=route.model,
                output=[self._build_output(str(anchor_id), text, figure_sources=sources)],
            )

        # turn_id comes from handle(): same numbering as the delegated path.
        lifecycle = TurnLifecycle(
            identity=RunIdentity(correlation_id=corr), interactive=self.interactive,
            harness=self.harness_name, picks=picks, zdr=self.turn_zdr, wrap_up_attempt_id=self.wrap_up_attempt_id,
            tray_input=self.tray_input, before_start=self.before_start,
        )
        handle = await registry.start(
            conversation_id=str(conversation_id),
            turn_id=turn_id,
            open_buffer=partial(new_buffer, str(conversation_id), turn_id),
            produce=lambda buffer: self._produce_direct(
                lifecycle=lifecycle,
                conv_id=conversation_id,
                original_content=original_content,
                question=question,
                route=route,
                buffer=buffer,
                request_id=corr,
            ),
            org_id=self.scope.org_id,
            user_id=self.scope.user_id,
            lifecycle=lifecycle,
        )
        self.last_run_handle = handle
        return sse_from_buffer(handle.buffer, 0, watching=(str(conversation_id), turn_id))

    async def _direct_figure_sources(
        self, *, conversation_id: UUID, answer: str, question: str,
    ) -> FigureSources | None:
        """A direct answer's figures, or None when it has none. The router
        answers from what it knows and runs no step, so each figure is the
        question's, an earlier answer's, or has no source. The earlier
        answers are read only for an answer with figures, before this one
        is saved. The figure check parses the whole answer, so it runs in a
        worker thread, as the matching does: every other request waits on
        the loop."""
        earlier: tuple[EarlierAnswer, ...] = ()
        if await asyncio.to_thread(has_figures, answer):
            earlier = await read_earlier_answers(conversation_id=conversation_id, scope=self.scope)
        sources = await find_answer_sources(TurnEvidence(answer=answer, question=question, earlier_answers=earlier))
        return sources if sources.figures else None

    async def _produce_direct(
        self,
        *,
        lifecycle: TurnLifecycle,
        conv_id: UUID,
        original_content,
        question: str,
        route: RouteDecision,
        buffer,
        request_id: str,
    ) -> None:
        """Persist and emit a direct answer using the normal detached lifecycle.

        The full answer exists up front — the gate does not return until its
        stream ends — so persistence happens before any frame is emitted: the
        client can never see a completed turn the DB does not have, and no
        pending row is needed. Both rows are saved in one unit, under the
        conversation's write lock.

        The save, the frames that report it and the terminal record are one
        step a Stop cannot split: a Stop that lands during the save waits for
        it, so the stream ends with what the database holds.

        ``request_id`` is the turn's correlation id, minted by the caller and
        carried on the turn's identity, so that on the Redis backend the same
        value reaches the turn index through ``registry.start``."""
        item_id = f"msg-{conv_id.hex[:12]}"
        delta = {
            "type": "response.output_text.delta",
            "sequence_number": 2,
            "item_id": item_id,
            "delta": route.text,
            "response_route": route.route,
            "response_route_reason": route.reason,
        }

        def save_turn(session: ScopedSession, *, events: list[dict]) -> _DirectTurn | None:
            if lifecycle.discarded:
                # The turn was deleted while this save waited for a
                # connection. Its rows would land in the history the delete
                # cut.
                return None
            service = ConversationService(session)
            user_message = service.save_user_message(conv_id, original_content, **_origin_kw(self.origin))
            assistant_message = service.save_assistant_turn(
                conv_id, route.text, events, harness=DIRECT_HARNESS,
            )
            return _DirectTurn(
                user_message_id=user_message.id,
                assistant_message_id=assistant_message.id if assistant_message is not None else None,
            )

        async def answer() -> None:
            # Found before the save, which keeps them with the answer.
            sources = await self._direct_figure_sources(conversation_id=conv_id, answer=route.text, question=question)
            memory_frame = _DIRECT_MEMORY_READ.payload(sequence_number=3)
            sources_frame = None if sources is None else {
                "type": "response.figure_sources",
                "sequence_number": 4,
                "item_id": item_id,
                **sources.model_dump(mode="json"),
            }
            saved_events = [
                delta, memory_frame, *([] if sources_frame is None else [sources_frame]), {"type": "response.completed"},
            ]
            async with conversation_writes(conv_id):
                saved = await run_db(
                    partial(save_turn, events=saved_events), scope=scope_from_principal(self.principal),
                )
            if saved is not None:
                await mark_question_saved(lifecycle=lifecycle, conversation_id=str(conv_id))
            if saved is None or lifecycle.discarded:
                # Deleted while it saved: its buffer is gone, and writing a
                # terminal record would recreate it for the next turn to tail.
                return
            response = Response(status=ResponseStatus.created, model=route.model)
            # conversation_id/harness sit at the event root, like both
            # delegated paths — the GUI reads them there.
            await buffer.append("sse", {"sse": sse_frame("response.created", {
                "type": "response.created",
                "sequence_number": 1,
                "conversation_id": str(conv_id),
                "run_id": lifecycle.identity.run_id,
                "harness": DIRECT_HARNESS,
                "user_message_id": str(saved.user_message_id),
                "response": response.model_dump(),
            })})
            await buffer.append("sse", {"sse": sse_frame("response.output_text.delta", delta)})
            await buffer.append("sse", {"sse": sse_frame("response.memory_read", memory_frame)})
            if sources_frame is not None:
                await buffer.append("sse", {"sse": sse_frame("response.figure_sources", sources_frame)})
            completed_response = Response(
                id=response.id,
                created_at=response.created_at,
                status=ResponseStatus.completed,
                model=route.model,
                output=[self._build_output(item_id, route.text)],
            ).model_dump()
            completed_frame = {
                "type": "response.completed",
                "sequence_number": 4 if sources_frame is None else 5,
                "response": completed_response,
            }
            # The persisted row's real id, at the frame root (not
            # inside `response`) — lets the client delete/rekey this turn
            # without ever having only a positional index for it. Both rows
            # are already persisted above, before this frame is built, so no
            # reordering is needed on this path. Omitted, not null, when
            # nothing was persisted — same convention every other producer
            # uses for this field.
            if saved.assistant_message_id is not None:
                completed_frame["assistant_message_id"] = str(saved.assistant_message_id)
            await buffer.append("sse", {"sse": sse_frame("response.completed", completed_frame)})
            await buffer.close("completed")

        try:
            await run_to_completion(answer())
        except asyncio.CancelledError:
            if lifecycle.discarded:
                # Same reasoning as _produce_remote's discarded branch.
                logger.info("[responses] discarded direct turn %s — not persisting", conv_id)
                return
            await buffer.close("cancelled")
        except Exception as exc:
            if isinstance(exc, PoolTimeoutError):
                # No database connection freed in time to save the answer. The
                # frame says so with the wait, as a refused request's 503 does.
                logger.warning(
                    "[responses] direct turn for conversation %s found no free database connection",
                    conv_id, extra=log_context(request_id=request_id, conversation_id=conv_id),
                )
            else:
                logger.exception(
                    "[responses] direct turn failed",
                    extra=log_context(request_id=request_id, conversation_id=conv_id),
                )
            await buffer.append("sse", {"sse": _failed_frame_for(exc, request_id=request_id)})
            await buffer.close("error")
        finally:
            await _seal_unterminated_buffer(buffer, lifecycle, conv_id, request_id=request_id)

    async def _produce_answer(
        self,
        *,
        lifecycle: TurnLifecycle,
        conv_id: UUID,
        original_content,
        question: str,
        route: RouteDecision,
        binding: RouterBinding,
        history: list[dict],
        trace_metadata: dict[str, str],
        buffer,
        delegate: Callable[[str], Awaitable[None]],
        first_take: FirstTake | None = None,
        gate_key: dict | None = None,
        web: fast_search.WebHandoff | None = None,
    ) -> None:
        """Stream the direct answer Jev routed, on the user's own model, or
        hand the turn to the agent on this same buffer, passing `delegate`
        the reason (`direct_answer.Delegated.why`).

        With `web` (the turn's search results) the answer is grounded
        (`direct_answer.start_answer(sources=)`) at the least effort its model
        offers, and saves the search as tool rows ahead of the answer so later
        turns see it, with the ``response.web_sources`` event when the client
        shows sources. A client that doesn't gets the answer without its [n]
        citations, streamed and saved.

        `gate_key` is the turn key the gate minted. A delegated turn runs on
        it; otherwise it is revoked when this answer ends, however it ends.

        `first_take` runs while the answer starts and goes to the agent on a
        delegation, whose producer shows it; the answer cancels it once its
        own text is shown, and on any other ending.

        The question is saved pending first (`_start_turn`, ENG-1231), as on
        the agent's producers, so a crash while the answer starts cannot lose
        it. The complete candidate must pass validation before the server
        replays any text. A scheduled answer must also finish the task
        without asking a question. A delegation, timeout or failure
        before release runs `delegate`, whose producer reuses that question
        (`TurnLifecycle.question_id`). The server saves the answer and clears
        the pending flag in one commit
        (`_save_answer`), before the completed frame reports it. A Stop saves
        the answer as it stands; a failure saves it and reports the error.
        A Stop before the answer starts leaves the question with no answer,
        as an agent turn stopped before its first output does.
        A turn the server ended (shutdown, duration bound) is saved and
        reported as interrupted, as the agent's are, and waits for its save
        only until ``lifecycle.shutdown_frame_deadline``.

        The turn's correlation id is its request id: on its failure frames,
        its log lines and the buffer seal, as on the other producers."""
        from anton.core.llm.tracing import TraceContext, reset_trace_context, set_trace_context

        corr = lifecycle.identity.correlation_id

        scope = scope_from_principal(self.principal)
        item_id = f"msg-{conv_id.hex[:12]}"
        answer: direct_answer.DirectAnswer | None = None
        parts: list[str] = []
        question_id: UUID | None = None
        persisted = False
        delegated = False
        sequence = 1
        # Saved ahead of the answer's own events and rows, when the turn has a search.
        web_event = web.event(route="direct") if web is not None else None
        lead_events = [web_event] if web_event is not None else []
        # The saved search's rows: only screened results (later agent turns
        # replay them), read once the answer is written (`screened_rows`).
        web_rows: tuple[dict, ...] | None = None

        async def screened_rows() -> tuple[dict, ...]:
            nonlocal web_rows
            if web_rows is None:
                found = await web.screened(wait=_SCREEN_WAIT_SECONDS) if web is not None else None
                web_rows = tuple(fast_search.tool_rows(found)) if found is not None else ()
            return web_rows
        # Set once the answer knows whether it is grounded (`_citation_stripper`).
        stripper: fast_search.CitationStripper | None = None

        async def without_citations(chunks):
            """The answer's chunks with their [n] markers taken out, for a
            client that doesn't show sources."""
            async for chunk in chunks:
                text = stripper.feed(chunk)
                if text:
                    yield text
            tail = stripper.flush()
            if tail:
                yield tail

        def text_delta(text: str, *, sequence_number: int | None = None) -> dict:
            nonlocal sequence
            if sequence_number is None:
                sequence += 1
                sequence_number = sequence
            return {
                "type": "response.output_text.delta",
                "sequence_number": sequence_number,
                "item_id": item_id,
                "delta": text,
                "response_route": route.route,
                "response_route_reason": route.reason,
            }

        async def start() -> UUID | None:
            """Save the question, pending, under the conversation's write lock."""
            nonlocal question_id
            async with conversation_writes(conv_id):
                started = await run_db(
                    partial(
                        _start_turn, lifecycle=lifecycle, conversation_id=conv_id,
                        content=original_content, sent_at=datetime.now(timezone.utc), origin=self.origin,
                    ),
                    scope=scope,
                )
            if started is None:
                return None
            question_id = started.question_id
            await mark_question_saved(lifecycle=lifecycle, conversation_id=str(conv_id))
            return question_id

        async def persist(events: list[dict]) -> _SavedAnswer:
            """Save the answer as it stands, once, clearing the question's
            pending flag in the same commit."""
            nonlocal persisted
            if persisted or question_id is None:
                return _SavedAnswer()
            persisted = True
            save = partial(
                _save_answer,
                lifecycle=lifecycle,
                conversation_id=conv_id,
                question_id=question_id,
                text="".join(parts),
                events=tuple(events),
                # Only with an answer: the rows alone would save an empty one.
                tool_rows=await screened_rows() if parts else (),
                harness=DIRECT_HARNESS,
            )
            try:
                async with conversation_writes(conv_id):
                    return _SavedAnswer(message_id=await run_db(save, scope=scope))
            except Exception as exc:
                logger.exception(
                    "[direct] failed to save the answer",
                    extra=log_context(request_id=corr, conversation_id=conv_id),
                )
                return _SavedAnswer(failure=exc)

        async def end_turn(
            reason: TerminalReason,
            exc: Exception | None = None,
            failed_frame: Callable[[str | None], str] | None = None,
        ) -> None:
            """Save the partial answer, then the failure frame if any, then
            the terminal record. A turn a shutdown ended waits for its save
            only until ``lifecycle.shutdown_frame_deadline``, so its frame
            reaches the open stream before Uvicorn's request drain cuts it."""
            # A turn stopped before its answer started saves no answer row.
            events = [
                *lead_events, text_delta("".join(parts), sequence_number=2), _DIRECT_MEMORY_READ.payload(),
            ] if parts else []
            if reason == "cancelled":
                events.extend(stopped_turn_events(events))
            if lifecycle.shutdown_frame_deadline is None:
                saved = await persist(events)
            else:
                saved = await _saved_by(persist(events), deadline=lifecycle.shutdown_frame_deadline)
            if lifecycle.discarded:
                return
            if failed_frame is not None:
                await buffer.append("sse", {"sse": failed_frame(saved.assistant_message_id)})
            elif (failure := exc or saved.failure) is not None:
                await buffer.append("sse", {"sse": _failed_frame_for(failure, request_id=corr)})
                reason = "error"
            await buffer.close(reason)

        try:
            if await run_to_completion(start()) is None:
                return
            async def begin(sources: fast_search.WebSearch | None):
                # Attributes the answer's model call to the conversation, as
                # the gate's is; without it the call reaches MindsHub anonymous.
                token = set_trace_context(TraceContext(
                    session_id=str(conv_id),
                    harness=self.harness_name,
                    tags=("cowork-direct",),
                    metadata={**trace_metadata, "correlation_id": corr},
                ))
                answer_with = self._grounded_binding(binding) if sources is not None else binding
                try:
                    return await direct_answer.start_answer(
                        answer_with, history=history, needs_search=route.needs_search,
                        ui_locale=self.ui_locale, sources=sources, has_files=route.has_files,
                        unattended=self.schedule_id is not None,
                    )
                finally:
                    reset_trace_context(token)

            # The grounded answer starts at once, beside the results' screening,
            # and nothing of it is shown until the screening passed what it
            # read: its text is saved and later turns replay it to the agent.
            # A source flagged: the answer starts again on the sources that
            # passed. No screening in time (or none at all): it starts again as
            # before the early search, on the model's own web search.
            grounded = web.search if web is not None and web.screening is not None else None
            opening = await begin(grounded)
            if isinstance(opening, direct_answer.Delegated):
                # Delegated before anything was shown: nothing grounded reached the person.
                grounded = None
            elif grounded is not None:
                screened = await web.screened(wait=_GROUNDED_SCREEN_WAIT_SECONDS)
                if screened is None or len(screened.results) < len(grounded.results):
                    await opening.close()
                    grounded = screened
                    opening = await begin(grounded)
            if isinstance(opening, direct_answer.Delegated):
                # Fields, not template values: the log formatter drops those. A
                # delegation here is Jev's wrong direct route, or a failure before
                # the answer started; `why` tells them apart.
                logger.warning(
                    "Direct answer handed the turn to the agent",
                    extra={
                        "event": "direct_answer_delegated",
                        "why": opening.why,
                        "model": binding.model,
                        "grounded": grounded is not None,
                        **log_context(request_id=corr, conversation_id=conv_id),
                    },
                )
                # The agent's producer ends this turn, a Stop during it included.
                delegated = True
                if web_event is not None:
                    # The sources went out for a direct answer: the app gets
                    # them again for the agent, and replaces the first ones.
                    await buffer.append("sse", {"sse": sse_frame(fast_search.SOURCES_EVENT, web.event(route="agent"))})
                await delegate(opening.why)
                return
            answer = opening

            if first_take is not None:
                first_take.cancel()
            from cowork.services.content_safety import ContentSafetySettings, MAX_CONTENT_CHARS, check_content
            first_text = answer.first_text
            remaining_text = answer.rest()
            if _strips_citations(web, grounded=grounded is not None):
                stripper = fast_search.CitationStripper(len(web.search.results))
            if stripper is not None:
                first_text = stripper.feed(first_text)
                remaining_text = without_citations(remaining_text)
            if ContentSafetySettings().required:
                held = [first_text]
                size = len(first_text)
                async for chunk in remaining_text:
                    size += len(chunk)
                    if size > MAX_CONTENT_CHARS:
                        raise HTTPException(413, "This content is too large for a safety check.")
                    held.append(chunk)
                first_text = "".join(held)
                await check_content(first_text, purpose="output", scope=scope)
            parts.append(first_text)
            response = Response(status=ResponseStatus.created, model=binding.model)
            await buffer.append("sse", {"sse": sse_frame("response.created", {
                "type": "response.created",
                "sequence_number": 1,
                "conversation_id": str(conv_id),
                "run_id": lifecycle.identity.run_id,
                "harness": DIRECT_HARNESS,
                "user_message_id": str(question_id),
                "response": response.model_dump(),
            })})
            await buffer.append("sse", {"sse": sse_frame("response.output_text.delta", text_delta(first_text))})
            async for text in remaining_text:
                parts.append(text)
                await buffer.append("sse", {"sse": sse_frame("response.output_text.delta", text_delta(text))})

            text = "".join(parts)
            sources = await self._direct_figure_sources(conversation_id=conv_id, answer=text, question=question)
            memory_frame = _DIRECT_MEMORY_READ.payload(sequence_number=sequence + 1)
            served_frames = await self._direct_served_events(
                binding.model, answer.served_model, sequence_number=sequence + 2, item_id=item_id,
            )
            sources_frame = None if sources is None else {
                "type": "response.figure_sources",
                "sequence_number": sequence + 2 + len(served_frames),
                "item_id": item_id,
                **sources.model_dump(mode="json"),
            }
            # Saved as one delta holding the whole answer, as the gate's direct
            # answers are: a reload replays the text, not its chunking.
            saved_events = [
                *lead_events,
                text_delta(text, sequence_number=2),
                memory_frame,
                *served_frames,
                *([] if sources_frame is None else [sources_frame]),
                {"type": "response.completed"},
            ]

            async def finish() -> None:
                saved = await persist(saved_events)
                if lifecycle.discarded:
                    return
                if saved.failure is not None:
                    await buffer.append("sse", {"sse": _failed_frame_for(saved.failure, request_id=corr)})
                    await buffer.close("error")
                    return
                await buffer.append("sse", {"sse": sse_frame("response.memory_read", memory_frame)})
                for served_frame in served_frames:
                    await buffer.append("sse", {"sse": sse_frame("response.served_models", served_frame)})
                if sources_frame is not None:
                    await buffer.append("sse", {"sse": sse_frame("response.figure_sources", sources_frame)})
                completed_frame = {
                    "type": "response.completed",
                    "sequence_number": sequence + (3 if sources_frame is not None else 2) + len(served_frames),
                    "response": Response(
                        id=response.id,
                        created_at=response.created_at,
                        status=ResponseStatus.completed,
                        model=binding.model,
                        output=[self._build_output(item_id, text, figure_sources=sources)],
                    ).model_dump(),
                }
                if saved.assistant_message_id is not None:
                    completed_frame["assistant_message_id"] = saved.assistant_message_id
                await buffer.append("sse", {"sse": sse_frame("response.completed", completed_frame)})
                await buffer.close("completed")

            # A Stop that lands here waits for the save and its frames.
            await run_to_completion(finish())
        except asyncio.CancelledError:
            if lifecycle.discarded:
                # Deleted mid-answer: its rows and buffer are gone (see _produce_direct).
                logger.info(
                    "[direct] discarded turn — not persisting",
                    extra=log_context(request_id=corr, conversation_id=conv_id),
                )
                return
            if buffer.is_closed:
                return
            if delegated:
                # The agent's producer ended the turn and saved the question.
                return
            if question_id is None:
                # Cancelled while the question was being saved, and the turn
                # was deleted: nothing to finalize.
                return
            if lifecycle.shutting_down or lifecycle.timed_out:
                # The server ended the turn, not the user: say so, as the
                # agent's producers do, rather than reading as a Stop.
                await run_to_completion(end_turn("interrupted", failed_frame=lambda message_id: response_failed_sse(
                    INTERRUPTED_TURN_MESSAGE, GENERIC_TURN_ERROR_CODE,
                    request_id=corr, assistant_message_id=message_id,
                )))
                return
            await run_to_completion(end_turn("cancelled"))
        except Exception as exc:
            if delegated and buffer.is_closed:
                # The agent's producer ended the turn, then raised.
                raise
            if delegated:
                # The hand-off failed before the agent's producer ended the
                # turn, for example on a harness that no longer resolves:
                # close it here, clearing the question's pending flag.
                logger.exception(
                    "[direct] hand-off to the agent failed",
                    extra=log_context(request_id=corr, conversation_id=conv_id),
                )
                if first_take is not None:
                    first_take.cancel()
                # No agent turn runs on the gate's key, so revoke it below.
                delegated = False
            elif isinstance(exc, PoolTimeoutError):
                logger.warning(
                    "[direct] turn found no free database connection",
                    extra=log_context(request_id=corr, conversation_id=conv_id),
                )
            else:
                logger.exception(
                    "[direct] answer failed", extra=log_context(request_id=corr, conversation_id=conv_id),
                )
            if not buffer.is_closed:
                await run_to_completion(end_turn("error", exc))
        finally:
            if answer is not None:
                await answer.close()
            if first_take is not None and not delegated:
                first_take.cancel()
            # A no-op when a producer closed the buffer, a delegated one included.
            await _seal_unterminated_buffer(buffer, lifecycle, conv_id, request_id=corr)
            if not delegated:
                await _drop_gate_key(gate_key)

    def _select_producer(
        self,
        *,
        conv_id: UUID,
        harness_input: list[dict],
        original_content,
        model: str,
        reasoning_effort: str | None = None,
        disabled: list[dict] | None,
        harness_name: str,
        harness_id: str | None,
        buffer,
        turn_id: int = 0,
        trace_tags: list[str] | None = None,
        trace_metadata: dict[str, str] | None = None,
        lifecycle: TurnLifecycle | None = None,
        turn_llm: dict | None = None,
        first_take: FirstTake | None = None,
        memory_off: bool = False,
        docs: bool = False,
        remote_docs: bool = False,
        web: fast_search.WebHandoff | None = None,
    ):
        """Choose the streaming producer coroutine.

        `COWORK_TURN_BACKEND=remote` (`TurnQueueSettings().backend`) routes
        the turn through the Redis-backed remote producer. Otherwise (the
        default, "inprocess"), this runs in-process: the `self._produce(...)`
        call below is unchanged from before this branch existed.

        `lifecycle` is shared with the RunHandle so a turn delete can stop
        either producer from persisting into truncated history; it defaults to
        a fresh one so a directly-called producer (tests) still has a flag to
        read.

        `memory_off` is handle()'s own read of this turn's settings
        (memory_reads_off), not re-read inside the remote producer: a direct
        call to it, in tests among others, carries no ambient settings.

        `docs` reaches only the in-process turn. A remote turn's pod gets the
        doc tools when `remote_docs` says so (ResponsesHandler._remote_docs).

        `web` is the turn's search, whose results the caller already put in
        `harness_input`: either producer saves it with the turn (its event,
        and its tool rows ahead of the agent's own).
        """
        lifecycle = lifecycle if lifecycle is not None else TurnLifecycle(identity=RunIdentity(
            correlation_id=(turn_llm or {}).get("correlation_id") or str(uuid4()),
            remote=TurnQueueSettings().is_remote,
        ))
        if TurnQueueSettings().is_remote:
            return self._produce_remote(
                lifecycle=lifecycle,
                conv_id=conv_id,
                input_text=_pod_input_text(harness_input),
                original_content=original_content,
                model=model,
                reasoning_effort=reasoning_effort,
                harness_id=harness_id,
                buffer=buffer,
                turn_id=turn_id,
                turn_llm=turn_llm,
                disabled=disabled,
                first_take=first_take,
                memory_off=memory_off,
                # What the person typed, without the doc blocks ahead of it:
                # the turn's question and its revision labels read this.
                question_text=_typed_text(harness_input),
                remote_docs=remote_docs,
                web=web,
            )
        return self._produce(
            lifecycle=lifecycle,
            conv_id=conv_id,
            harness_input=harness_input,
            original_content=original_content,
            model=model,
            reasoning_effort=reasoning_effort,
            disabled=disabled,
            harness_name=harness_name,
            harness_id=harness_id,
            buffer=buffer,
            trace_tags=trace_tags,
            trace_metadata=trace_metadata,
            first_take=first_take,
            docs=docs,
            web=web,
        )

    async def _resolve_skill_viewer(self, scope) -> None:
        """Skill sharing's view of the caller in MindsHub mode, for this
        turn's skills. Never fails the turn: a failure leaves the fail-closed
        view (build_turn_skills)."""
        from cowork.services.skill_sharing import resolve_skill_viewer

        try:
            self._skill_viewer = await resolve_skill_viewer(
                scope=scope, principal=self.principal, bearer_token=self.mindshub_bearer
            )
        except Exception:
            logger.warning("[responses] could not resolve the caller's teams for skills", exc_info=True)
            self._skill_viewer = None

    @staticmethod
    def _stage_remote_workspace_files(session: ScopedSession, conv_id: UUID) -> StagedWorkspace | None:
        """Stage the project-level files the pod can't otherwise see (the
        conversation's attachments and the project's anton.md instructions)
        into the conversation workspace on the shared mount, and seed this
        org's skill store with the packaged builtins if it hasn't been yet.

        The seeding call belongs here, not just behind ``GET /skills``: this
        runs before every remote turn, web or channel, and catches an org that
        chats before it ever opens the skills menu, as the turn's skills block
        (remote_turn_skills) seeds again. A staging error degrades to a turn
        without the missing piece.

        Returns the project's folder, whose files stage_remote_workspace
        copies next with no database session held (stage_project_files), or
        None for a conversation in no project. A conversation that can't be
        read raises: without its project, the copy an earlier turn left can't
        be checked or emptied."""
        from cowork.common.paths import makedirs_below_nofollow
        from cowork.services.artifact_roots import project_artifacts_base
        from cowork.services.files import stage_project_instructions

        conversation = ConversationService(session).get_conversation(conv_id)
        if conversation.project is None:
            return None
        project_path: str = conversation.project.path
        staged = StagedWorkspace(str(conversation.project.id), project_path)
        try:
            stage_project_instructions(project_path, conv_id, strict=True)
        except OSError as exc:
            from cowork.services.project_file_copy import ProjectFilesRefusal, ProjectFilesRefused

            raise ProjectFilesRefused(conv_id, ProjectFilesRefusal.INSTRUCTIONS) from exc
        try:
            # ENG-2056: the pod mounts the PROJECT-level artifacts base (subPath
            # `.anton/artifacts`) at /project-artifacts, and a subPath mount needs
            # the directory to exist before the pod starts. Project creation does
            # not make it, so make it here — this is the one place that runs
            # before every remote turn. First in the block: the pod needs it even
            # when a later staging step degrades. A link at either component
            # must not redirect creation outside this project.
            makedirs_below_nofollow(Path(project_path), target=project_artifacts_base(project_path))
            FileService(session).stage_conversation_attachments(conv_id, project_path)
            SkillService(session.scope).ensure_builtin_skills()
        except Exception:
            logger.exception("[responses] failed to stage workspace files", extra=log_context(conversation_id=conv_id))
        return staged

    @staticmethod
    def _remote_started_at(session: ScopedSession, conv_id: UUID) -> str | None:
        """The conversation's creation time as ISO 8601, for the pod's fixed
        "conversation started" prompt line. Mirrors what the in-process path
        passes as `started_at`. A lookup failure degrades to None (today's
        date in the pod) rather than failing the turn."""
        try:
            created_at = getattr(
                ConversationService(session).get_conversation(conv_id), "created_at", None
            )
            return created_at.isoformat() if created_at is not None else None
        except Exception:
            logger.exception("[responses] failed to resolve started_at", extra=log_context(conversation_id=conv_id))
            return None

    @staticmethod
    def _remote_workspace(session: ScopedSession, conv_id: UUID) -> RemoteWorkspace | None:
        """The conversation's project, with its path relative to the org root.

        Absolute paths must not cross the wire: cowork-server sees the shared
        tree at ``<root>/<org_id>`` and the pod mounts its own org's access
        point at ``<root>``, so an absolute path built here names nothing
        inside the pod. Both sides join their own root to this.

        None on a lookup failure, which runs the turn in the org's default
        project (stream_remote_replies) rather than failing it.
        """
        from pathlib import Path

        from cowork.services.projects import projects_root

        try:
            conversation = ConversationService(session).get_conversation(conv_id)
            org_root = projects_root(scope=session.scope).parent
            rel = Path(conversation.project.path).relative_to(org_root).as_posix()
            return RemoteWorkspace(
                project_id=str(conversation.project.id),
                workspace_rel_path=rel,
                project_name=getattr(conversation.project, "name", None),
            )
        except Exception:
            logger.exception("[responses] failed to resolve workspace", extra=log_context(conversation_id=conv_id))
            return None

    @staticmethod
    def _remote_agent_files(
        session: ScopedSession, conv_id: UUID, *, workspace: RemoteWorkspace | None,
    ) -> AgentFiles | None:
        """What the pod's scratchpad reads, as this server finds it: the
        conversation's folder in its project on the shared mount, placed in
        the pod by ``workspace``, the same project path the turn's job carries
        (_remote_workspace), the project the turn runs in, and the files
        attached to the conversation, which the pod reads from that folder.
        ``workspace`` is None when the project could not be resolved, and the
        project's path is then unknown (AgentFiles.in_cloud_pod).

        None on a lookup failure, so the turn's figure sources name no files
        rather than the turn failing.
        """
        from cowork.harnesses.anton_harness.agent_files import conversation_attachments

        try:
            conversation = ConversationService(session).get_conversation(conv_id)
            return AgentFiles.in_cloud_pod(
                conversation.project.path,
                conversation_id=conv_id,
                workspace_rel_path=workspace.workspace_rel_path if workspace is not None else None,
                project_id=conversation.project_id,
                attachments=conversation_attachments(session, conversation_id=conv_id),
            )
        except Exception:
            logger.exception("[responses] failed to resolve the agent's files", extra=log_context(conversation_id=conv_id))
            return None

    @staticmethod
    def _remote_artifacts_context(session: ScopedSession, conv_id: UUID) -> _RemoteArtifactsDir | None:
        """Where the remote turn's end-of-turn artifact bookkeeping reads, or
        None if unavailable.

        The pod writes artifacts into `<project>/.anton/artifacts/` on the shared
        mount, so cowork-server reads the same directory the worker just wrote —
        this is the whole reason the in-process flow transplants onto the remote
        path unchanged. The project's id and name, and the conversation's
        creator (`created_by`), which the turn's end records as the owner of the
        artifacts the turn created, are read here, while the row is attached,
        rather than after the turn. The turn's tenant scope comes from its
        caller, not from this row.

        None on any failure: no artifact card and no autopublish is better than
        a failed turn. Outside org mode the next turn in this project
        reconciles them; in org mode nothing does.
        """
        from cowork.services.artifact_roots import project_artifacts_base

        try:
            conversation = ConversationService(session).get_conversation(conv_id)
            # Project-scoped in BOTH modes. The pod mounts the PROJECT-level
            # base at /project-artifacts and anton writes there
            # (ANTON_CLOUD_ARTIFACTS_ROOT), so that is where the worker's
            # artifacts land — no longer under conversations/<id>/. Resolved
            # through artifact_roots so this and the artifacts list agree on
            # the layout.
            #
            # The base is shared by every task in the project, so a raw
            # before/after diff could attribute a concurrent sibling turn's
            # artifact to this turn. A pod that sends its artifacts_touched
            # list on turn_completed bounds the turn end's diff to those
            # folders, as the in-process path's session list does. An older
            # pod, or any exit other than turn_completed, still diffs the
            # whole folder, with provenance deciding what the turn created.
            return _RemoteArtifactsDir(
                base=project_artifacts_base(conversation.project.path),
                project_id=str(conversation.project_id) if conversation.project_id else None,
                project_name=conversation.project.name,
                creator=conversation.created_by,
                project_path=Path(conversation.project.path),
            )
        except Exception:
            logger.exception(
                "[responses] failed to resolve artifacts context", extra=log_context(conversation_id=conv_id))
            return None

    @staticmethod
    def _remote_memory(session: ScopedSession, conv_id: UUID, project_path: str | None) -> dict:
        """This project's shared memory slots for the pod.

        Personal/global memory is already mounted read-only per (org, user).
        The pod's writable mount starts at the conversation workspace, so it
        cannot see the project-level ``.anton/memory`` sibling unless these two
        slots travel on the wire. A read error degrades to a turn without
        project memory rather than failing the turn.
        """
        try:
            if project_path is None:
                return {}
            resolved = build_turn_memory(session.scope, project_path)
            project = resolved.get("project")
            return {"project": project} if project else {}
        except Exception:
            logger.exception("[responses] failed to read memory", extra=log_context(conversation_id=conv_id))
            return {}

    @staticmethod
    def _persist_turn_memory(
        session: ScopedSession,
        conv_id: UUID,
        entries: list,
        principal: Principal | None,
        dispatch_project_id: str | None,
    ) -> TurnMemoryWrite | None:
        """Apply what the pod asked to remember, re-anchoring the conversation
        first (like persist(): one deleted mid-turn must not write memory).
        Returns where the entries went, None when nothing was written.

        Honours the user's memory settings the way the desktop harness does:
        memory disabled, or the mode "off", writes nothing. A settings read that
        fails writes nothing either, like every other error on this path.
        Each turn uses the settings it started with. Turning memory off
        takes effect on the next turn.

        Never fails the turn — a lost memory is recoverable, a lost reply isn't.
        """
        applied = ResponsesHandler._change_turn_memory(
            session, conv_id, entries, principal, dispatch_project_id, apply=apply_turn_memory,
        )
        if applied is None:
            return None
        project_id, count = applied
        logger.info(
            "[responses] applied the memory entries a remote turn sent",
            extra={"count": count, **log_context(conversation_id=conv_id)},
        )
        return turn_memory_write(entries, project_id, applied=count)

    @staticmethod
    def _persist_turn_memory_forget(
        session: ScopedSession,
        conv_id: UUID,
        entries: list,
        principal: Principal | None,
        dispatch_project_id: str | None,
    ) -> None:
        """Remove the saved memory entries the pod asked to forget
        (apply_turn_forget). A removal is a memory write, so it passes every
        check _persist_turn_memory's write passes: the re-anchored
        conversation, the memory settings, and the comparison side that never
        writes. It never fails the turn either."""
        removed = ResponsesHandler._change_turn_memory(
            session, conv_id, entries, principal, dispatch_project_id, apply=apply_turn_forget,
        )
        if removed is not None:
            _, count = removed
            logger.info(
                "[responses] removed the memory entries a remote turn asked to forget",
                extra={"count": count, **log_context(conversation_id=conv_id)},
            )

    @staticmethod
    def _change_turn_memory(
        session: ScopedSession,
        conv_id: UUID,
        entries: list,
        principal: Principal | None,
        dispatch_project_id: str | None,
        *,
        apply: Callable[..., int],
    ) -> tuple[UUID, int] | None:
        """The body _persist_turn_memory and _persist_turn_memory_forget share:
        Project entries require the same project at dispatch and at writeback.
        Returns the current project and number of changes, or None for
        no entries, memory off or a comparison side (turn_memory_writable), or
        a failure, which this logs."""
        if not entries:
            return None
        try:
            settings = get_user_settings(session.scope)
            conversation = ConversationService(session).get_conversation(conv_id)
            from cowork.models.project import Project
            from cowork.services.shared_resources import (
                PROJECT,
                SharedResourceAccess,
                project_resource_key,
            )

            access = SharedResourceAccess(session, principal)
            with access.coordination_lock(
                PROJECT,
                project_resource_key(dispatch_project_id or conversation.project_id),
            ):
                # Serialize project memory with rename/delete on its dispatch
                # project. Read the conversation again after any wait so a
                # move can only leave the personal tier available.
                conversation = ConversationService(session).get_conversation(conv_id)
                session.refresh(conversation)
                project = session.get(Project, conversation.project_id)
                if project is None:
                    raise ValueError("Project not found")
                session.refresh(project)
                if not turn_memory_writable(settings, project_name=getattr(project, "name", None)):
                    # Fields, not template values: the log formatter drops those.
                    logger.info(
                        "[responses] memory is read-only in this conversation; "
                        "dropped what a remote turn asked to save or remove",
                        extra={"count": len(entries), **log_context(conversation_id=conv_id)},
                    )
                    return None
                # A moved conversation keeps its owner's personal memory. Its
                # old pod cannot write into either project's shared store.
                same_project = str(project.id) == dispatch_project_id
                count = apply(
                    session.scope,
                    project.path if same_project else None,
                    entries,
                    access=access,
                    project_id=project.id if same_project else None,
                )
                return (project.id, count) if count else None
        except Exception:
            logger.exception("[responses] failed to apply memory", extra=log_context(conversation_id=conv_id))
            return None

    @staticmethod
    def _read_remote_turn_inputs(
        session: ScopedSession, *, conv_id: UUID, with_memory: bool,
    ) -> _RemoteTurnInputs:
        """What a remote turn's pod is seeded with, read as one unit once the
        question is saved: the scrubbed history, where the project's artifacts
        live and who created the conversation, the project's memory when
        ``with_memory``, its workspace, when the conversation started, and
        whether this server applies the memory changes the pod sends. A
        browser turn reads memory, which lives on the file store, so it reads
        this on the file store's threads (run_efs_unit); a channel turn never
        sends memory, and reads only rows here. Its skills block reads skill
        folders, so each turn reads it in a unit of its own on the file
        store's threads (_produce_remote, remote_turn_events)."""
        history, seed_info = ResponsesHandler._remote_seed_history(session, conv_id)
        workspace = ResponsesHandler._remote_workspace(session, conv_id)
        target = ResponsesHandler._remote_memory_target(session, conv_id, workspace)
        return _RemoteTurnInputs(
            history=history,
            seed_info=seed_info,
            artifacts=ResponsesHandler._remote_artifacts_context(session, conv_id),
            memory=ResponsesHandler._remote_memory(session, conv_id, target.project_path) if with_memory else None,
            workspace=workspace,
            started_at=ResponsesHandler._remote_started_at(session, conv_id),
            files=ResponsesHandler._remote_agent_files(session, conv_id, workspace=workspace),
            memory_target=target,
        )

    @staticmethod
    def _remote_memory_target(
        session: ScopedSession, conv_id: UUID, workspace: RemoteWorkspace | None,
    ) -> _TurnMemoryTarget:
        """Pin the project that supplied memory and whether this turn may change it."""
        try:
            project = ConversationService(session).get_conversation(conv_id).project
            project_id = str(project.id)
            if workspace is not None and workspace.project_id != project_id:
                # A move between the workspace and policy reads leaves the
                # actual dispatch project without a verified write policy.
                return _TurnMemoryTarget(None, None, False)
            writable = turn_memory_writable(get_user_settings(session.scope), project_name=project.name)
            if workspace is not None and is_comparison_sandbox(workspace.project_name):
                writable = False
            if workspace is None and session.scope.org_mode:
                # The pod uses the organization's default workspace. Its
                # personal tier can still be addressed by the authenticated caller.
                return _TurnMemoryTarget(None, None, writable)
            return _TurnMemoryTarget(project_id, project.path, writable)
        except Exception:
            logger.exception("[responses] failed to resolve the remote turn's memory policy; memory is read-only",
                             extra=log_context(conversation_id=conv_id))
            return _TurnMemoryTarget(None, None, False)

    @staticmethod
    def _remote_seed_history(session, conv_id) -> tuple[list[dict], dict | None]:
        """History to seed the pod with, and what's needed to map its compaction
        result back onto our messages.

        Messages are OpenAI-shaped, scrubbed dicts (mode="json": the payload
        gets json.dumps'd into the Redis job). The pod's harness only scrubs the
        current turn's input, never this replayed history, so it must arrive
        already clean.

        With compaction on, this is `[summary] + [messages after the cutoff]`
        rather than the whole conversation, exactly as the in-process path
        seeds it — the pod compacts either way, and without the saved summary
        every turn resent the full history and paid to summarize it again.
        `seed_info` carries message *ids*, not ORM rows: the pod's reply lands
        after this session may be closed.

        Unlike in-process, messages are not timestamp-stamped here; that
        divergence is tracked separately.
        """
        from cowork.harnesses.anton_harness.harness import AntonHarness, _without_repeated_narration

        service = ConversationService(session)
        replayable = [
            m for m in service.get_ordered_messages(conv_id)
            if m.role in {"user", "assistant"}
        ]
        fmt = partial(scrubbed_openai_dump, mode="json")
        if not get_user_settings(session.scope).history_compaction_enabled:
            return _without_repeated_narration([fmt(m) for m in replayable]), None

        conversation = service.get_conversation(conv_id)
        history, seed_info = AntonHarness._seed_history(
            replayable,
            conversation.history_summary,
            conversation.history_summary_cutoff_id,
            fmt,
        )
        return history, {
            "message_ids": [m.id for m in seed_info["ordered_messages"]],
            "tail_start": seed_info["tail_start"],
            "synthetic_prefix_len": seed_info["synthetic_prefix_len"],
        }

    @staticmethod
    def _persist_remote_compaction(
        session: ScopedSession, *, conv_id: UUID, data: dict, seed_info: dict | None,
    ) -> None:
        """Save the summary the pod folded this turn's leading history into,
        in the caller's session (a unit's, on the remote producer).

        Everything here is untrusted: the pod reports `covered_through` against
        the history we sent it, so a wrong or malformed count must degrade to
        "no compaction saved" — the next turn then replays in full, which is
        merely the old behaviour — never to a cutoff pointing at the wrong
        message, which would silently drop real turns from every later replay.
        """
        from cowork.harnesses.anton_harness.harness import AntonHarness

        summary = data.get("summary")
        covered_through = data.get("covered_through") or 0
        if not seed_info or not summary:
            return
        # Types, not just presence: the arithmetic below runs outside the
        # try/except, so a string count would raise out of the turn's reply
        # loop and fail the turn it rode in on.
        if (
            not isinstance(summary, str)
            or not isinstance(covered_through, int)
            or isinstance(covered_through, bool)
        ):
            logger.warning(
                "[responses] malformed compaction frame for conversation %s — not saved",
                conv_id,
            )
            return
        # Rejected, not truncated: half a summary is still replayed on every
        # later turn, while dropping the frame costs one full replay.
        summary_bytes = len(summary.encode("utf-8"))
        if summary_bytes > _MAX_COMPACTION_SUMMARY_BYTES:
            logger.warning(
                "[responses] compaction summary for conversation %s is %d bytes, over "
                "the %d-byte cap — not saved",
                conv_id, summary_bytes, _MAX_COMPACTION_SUMMARY_BYTES,
            )
            return
        message_ids = seed_info["message_ids"]
        idx = AntonHarness.compaction_cutoff_index(
            seed_info, covered_through, len(message_ids),
        )
        if idx is None:
            return
        try:
            ConversationService(session).update_history_compaction(
                conv_id, summary, message_ids[idx],
            )
        except Exception:
            # Rolled back so the session stays usable: the unit still commits,
            # and a channel turn goes on in the same session.
            session.rollback()
            logger.exception(
                "[responses] failed to persist history compaction",
                extra=log_context(conversation_id=conv_id),
            )

    async def _produce_remote(self, **kwargs) -> None:
        # Detached task: bind the turn's org scope, as _produce does. Every
        # settings read in the remote turn's subtree then resolves this org,
        # and the turn's settings snapshot, which handle() bound around this
        # task's creation, answers it without a connection (use_turn_settings).
        with use_settings_scope(scope_from_principal(self.principal)):
            try:
                await self._run_remote_turn(**kwargs)
            finally:
                if kwargs.get("first_take") is not None:
                    kwargs["first_take"].cancel()

    async def _run_remote_turn(
        self,
        *,
        conv_id: UUID,
        input_text: str,
        original_content,
        model: str | None,
        harness_id: str | None,
        buffer,
        turn_id: int = 0,
        lifecycle: TurnLifecycle | None = None,
        turn_llm: dict | None = None,
        disabled: list[dict] | None = None,
        reasoning_effort: str | None = None,
        first_take: FirstTake | None = None,
        memory_off: bool = False,
        remote_docs: bool = False,
        question_text: str | None = None,
        web: fast_search.WebHandoff | None = None,
    ) -> None:
        """Remote-backend counterpart of _run_turn: pipe the pod's replies
        through the same SSE formatter as the in-process path (full step /
        thinking parity, live and in the persisted events log).

        Its database work runs as units (cowork.db.units), so it holds no
        pooled connection while the pod answers, and a wait for one never
        stalls the event loop. The first unit saves the question (pending)
        under the conversation's write lock, so a turn that ends while its
        workspace is staged, the next unit, still keeps its question. What
        the pod is seeded with is read in one unit when the
        reply stream starts (get_ordered_messages leaves the pending row out,
        so the current input isn't replayed). Memory and compaction the pod
        reports are saved as they arrive, the artifacts it created are
        recorded once whichever way the turn ends, and the last unit saves the
        assistant turn and clears the question's pending flag in one commit.
        Never reaches the HTTP response: readers tail the buffer.
        """
        lifecycle = lifecycle if lifecycle is not None else TurnLifecycle(identity=RunIdentity(
            correlation_id=(turn_llm or {}).get("correlation_id") or str(uuid4()),
            remote=True,
        ))
        # Scoped from the immutable principal captured at handler
        # construction, never from request state.
        scope = scope_from_principal(self.principal)
        collected_text: list[str] = []
        # The turn's search results event first, as the stream sent it (handle()).
        collected_events: list[dict] = _web_lead_events(web)
        # This turn's tool block-rows, for LLM-history persistence only. Kept
        # out of collected_events: the client rebuilds its UI from those, and
        # tool rows are hidden from the UI (mirrors _run_turn's event_sink).
        turn_rows: list[dict] = []
        persisted = False
        question_id: UUID | None = None
        turn_artifacts: _RemoteTurnArtifacts | None = None
        failure: dict = {}
        # "Not saved" lines for the answer: the model never saw these outcomes.
        not_saved: list[str] = []
        # The pod's doc tools, run here, when the request's remote_docs gives them.
        doc_tools: RemoteDocTools | None = None
        schedule_tools: RemoteScheduleTools | None = None
        share_tools: RemoteShareTools | None = None
        recall_tool: RemoteRecallTool | None = None

        def close_card_tools() -> None:
            # An open confirmation card stops waiting: nothing unconfirmed is saved.
            for card_tools in (schedule_tools, share_tools):
                if card_tools is not None:
                    card_tools.close()

        # Resolved once, up front — not left for stream_remote_replies to mint
        # internally on a None — so every failure branch below (classified or
        # not) can attach the SAME id a support/log lookup would use. Each of
        # those branches logs the id at WARNING or above, which is the floor
        # the deployed environments run at; this INFO line is only the
        # per-turn breadcrumb that ties a successful turn to its id in dev.
        corr = lifecycle.identity.correlation_id
        # The input may open with the doc blocks; the question is what was typed.
        question = question_text if question_text is not None else input_text
        logger.info(
            "[responses] remote turn conversation=%s correlation_id=%s", conv_id, corr,
        )

        def event_sink(event_type: str, data: dict) -> None:
            if event_type == "response.turn_history":
                # Already kept as this turn's tool rows (turn_rows), which
                # are saved as rows, never as an event.
                return
            # Same event log the in-process path records, so the client
            # rebuilds the thinking block + steps identically on reload.
            # at_ms is stamped at receipt (the pod sends no timestamps), so
            # replayed durations are approximate under consumer lag.
            collected_events.append(data)
            accumulate_answer_text(collected_text, event_type, data)

        def take_not_saved() -> str | None:
            """The pending "Not saved" lines as one answer delta, taken once."""
            if not not_saved:
                return None
            text = "\n\n" + "\n".join(not_saved)
            not_saved.clear()
            return text

        def note_not_saved() -> None:
            """Put the "Not saved" lines no stream frame carried into the saved
            answer, ahead of the turn's terminal event."""
            text = take_not_saved()
            if text is None:
                return
            from cowork.schemas.responses import StreamingResponseEvent

            at = len(collected_events)
            if collected_events and collected_events[-1].get("type") in (STOPPED_EVENT, "response.failed"):
                at -= 1
            collected_events.insert(at, {
                "type": StreamingResponseEvent.output_text_delta.value, "delta": text, "at_ms": event_at_ms(),
            })
            collected_text.append(text)

        async def record_artifacts(
            *, completed_cleanly: bool, touched: set[str] | None = None,
        ) -> ArtifactChanges | None:
            """Record what the pod did to the project's artifacts, once per
            turn, whichever way the turn ends, as the in-process harness's
            `finally` does: the folders it created are indexed as this
            conversation's (and, in org mode, its creator's), in a unit. The
            changes, for a clean finish to publish and card; None when the
            turn may not keep what the pod wrote (its workspace was not
            persistent), when it recorded them already, or when the diff
            failed. Outside org mode the next turn in the project reconciles
            them; in org mode nothing does. `touched` is the pod's own list of
            the artifacts its tools touched: with it, the diff claims and
            checks only those, less any whose provenance names another
            conversation; without it, provenance decides what the turn
            created, and every folder is checked for edits. With it, the
            project's self-heal is asked for before the diff starts
            (request_turn_end_self_heal), so a turn end whose diff fails, or
            that a Stop cuts, still asks: neither its diff nor its publish
            lists the project. Without it, the diff's listing is the
            project's location check, so a diff whose listing could not read
            a folder, or the project's folder itself, asks for that check
            again once it returns (request_self_heal_for_unread_folders), and
            a diff or a record that fails asks for the project's self-heal
            (request_turn_end_self_heal). With the list or without it, a
            folder whose sort time the diff could not read has its root held
            by the record and asks for the project's location check
            (request_self_heal_for_untimed_folders), whose listing reads the
            time again. The caller drops the rows of the repair folders the
            diff checked once the turn's cards are out
            (forget_checked_repairs)."""
            from cowork.services.artifact_autopublish import (
                request_self_heal_for_unread_folders,
                request_self_heal_for_untimed_folders,
                request_turn_end_self_heal,
            )
            from cowork.services.revision_summaries import summaries_from_messages
            from cowork.services.task_objects import (
                ListedLocationsUnchecked,
                record_new_artifacts,
                turn_artifact_changes,
            )

            if doc_tools is not None:
                # Never cancelled: a call's worker thread writes on regardless,
                # so the turn end waits for the calls, a bounded time, and
                # claims what they wrote with what the pod's own tools touched.
                # finish() waits once per turn; later passes return [] at once.
                for call in await doc_tools.runner.finish():
                    # The slug is known only once the write landed; a call still
                    # waiting for the doc's lock is named by the id or slug it asked for.
                    logger.warning(
                        "[responses] a doc tool call was still running when the turn ended: the pod got no "
                        "answer, and a doc it writes after this keeps no index or card until the self-heal "
                        "tool=%s call_id=%s doc=%s", call.tool, call.call_id, _doc_ref_for_log(call.input),
                        extra=log_context(request_id=corr, conversation_id=conv_id,
                                          artifact_slug=doc_tools.writes.slug_for(call.call_id)),
                    )
                # On every pass, not only the first: each pass records with its own `touched`.
                if touched is not None:
                    touched = touched | doc_tools.writes.slugs()
            if turn_artifacts is None or turn_artifacts.recorded:
                return None
            # A turn that may not write still records what the adoption before it moved.
            if not turn_artifacts.writes_allowed and not turn_artifacts.adopted_before:
                return None
            turn_artifacts.recorded = True
            directory = turn_artifacts.directory
            # With the pod's list, the folders holding a repair queued to this
            # conversation are all the diff needs besides the touched ones.
            repairs = turn_artifacts.repairs if touched is not None else None

            async def record() -> ArtifactChanges | None:
                adopted = set(turn_artifacts.adopted_before)
                if turn_artifacts.writes_allowed and turn_artifacts.pod_in_project:
                    # First: what it moves into the shared root joins this turn's new artifacts.
                    try:
                        outcome = await adopt_staged_artifacts(
                            scope=scope, project_path=directory.project_path,
                            project_id=directory.project_id, conversation_id=conv_id,
                            creator=directory.creator,
                        )
                    except Exception:
                        logger.warning(
                            "[responses] could not adopt the turn's staged artifacts; they stay staged",
                            exc_info=True, extra=log_context(request_id=corr, conversation_id=conv_id),
                        )
                    else:
                        adopted |= outcome.adopted
                        not_saved.extend(outcome.lines())
                        turn_artifacts.moved_folders.update(outcome.moved_folders(conv_id))
                if not turn_artifacts.writes_allowed:
                    tracked: set[str] | None = adopted
                elif touched is None:
                    # Provenance claims the adopted folders: their metadata names this conversation.
                    tracked = None
                else:
                    tracked = set(touched) | adopted
                tracked_edits = tracked
                if tracked is None and turn_artifacts.root_read_only and turn_artifacts.writable is not None:
                    # Without the pod's list (a Stop), diffing every folder would record
                    # another member's concurrent edit as this conversation's revision.
                    # Only a read-only root limits the pod to the list; a writable root
                    # keeps the full diff, so a member's own edit outside it still counts.
                    doc_writes = doc_tools.writes.slugs() if doc_tools is not None else set()
                    tracked_edits = set(turn_artifacts.writable) | adopted | doc_writes
                try:
                    # It waits on each touched artifact's lock and parses its
                    # journal, so it runs off the event loop the server shares.
                    # Waits for a file store slot rather than failing: in org
                    # mode nothing reconciles a turn whose diff was refused.
                    changes = await run_efs(
                        partial(
                            turn_artifact_changes,
                            conversation_id=conv_id,
                            artifacts_base=directory.base,
                            before=turn_artifacts.before_slugs,
                            before_mtimes=turn_artifacts.before_mtimes,
                            # The project base is shared, so a folder whose
                            # provenance names another conversation is never
                            # this turn's, even one the pod named: anton also
                            # names a sibling's folder that changed during one
                            # of this turn's cells. Without the pod's list, only
                            # a folder whose provenance names this conversation
                            # is its own.
                            attribute_by_provenance=True,
                            tracked_new=tracked,
                            tracked_edits=tracked_edits,
                            completed_cleanly=completed_cleanly,
                            repair_slugs=repairs.slugs if repairs is not None else None,
                            schedule_id=self.schedule_id,
                            scope=scope,
                            # Each revision's label: the editor's summary in
                            # the pod's tool rows, the reply, or the request.
                            summaries=summaries_from_messages(
                                turn_rows, reply="".join(collected_text), request=question,
                            ),
                        ),
                        scope=scope,
                        deadline=False,
                    )
                except Exception:
                    logger.warning(
                        "[responses] could not diff the artifacts of remote turn %s", conv_id,
                        exc_info=True, extra={"request_id": corr},
                    )
                    if touched is None:
                        # This listing was the project's location check, so
                        # its self-heal checks instead. With the pod's list
                        # it was asked for before the diff.
                        request_turn_end_self_heal(
                            artifacts_base=directory.base, scope=scope, project_id=directory.project_id,
                        )
                    return None
                # Even when the listing found no id: the self-heal lists the
                # folders it could not read again, and reads again the times
                # it could not read.
                request_self_heal_for_unread_folders(
                    listing=changes.listed_ids, artifacts_base=directory.base, scope=scope,
                    project_id=directory.project_id,
                )
                request_self_heal_for_untimed_folders(
                    folders=changes.untimed, artifacts_base=directory.base, scope=scope,
                    project_id=directory.project_id,
                )
                if not changes.needs_record:
                    return changes
                note_turn_end_slugs(slugs=changes.created)
                try:
                    await run_db(
                        partial(
                            record_new_artifacts,
                            conversation_id=conv_id,
                            project_id=UUID(directory.project_id) if directory.project_id else None,
                            slugs=changes.created,
                            creator=directory.creator,
                            artifact_ids=changes.created_ids,
                            listed_ids=changes.listed_ids,
                            sort_times=changes.sort_times,
                            untimed=changes.untimed,
                        ),
                        scope=scope,
                    )
                except Exception as exc:
                    # record_new_artifacts logs each write that fails itself;
                    # this covers the unit's own refusal (a busy pool), a
                    # failed commit, or ListedLocationsUnchecked, which it
                    # raises once its other writes have committed when a
                    # write the project's self-heal makes again failed: the
                    # check of the folders the diff listed, the hold of
                    # their root, or their sort times. The self-heal's
                    # listing writes those three again
                    # (artifact_autopublish._record_listing), but nothing
                    # writes a created folder's index row or owner later:
                    # reconcile_conversation skips org roots and the owner
                    # backfill runs once, at startup. So after a failed unit
                    # those folders keep no index row and their owner stays
                    # unknown, which the line then says. Otherwise the turn
                    # lost only what the self-heal writes again, and the
                    # line names it: the location check only when the diff
                    # listed the whole folder, so an edit-only turn never
                    # claims a check it did not make. Without the pod's list
                    # nothing has asked for the project's self-heal yet, so
                    # it is asked for here; with the list, it was asked for
                    # before the diff.
                    if touched is None:
                        request_turn_end_self_heal(
                            artifacts_base=directory.base, scope=scope, project_id=directory.project_id,
                        )
                    if changes.created and not isinstance(exc, ListedLocationsUnchecked):
                        unrecorded = "[responses] could not record the artifacts a remote turn created"
                    elif changes.listed_ids.ids:
                        unrecorded = (
                            "[responses] could not check the locations of the artifacts a remote turn found,"
                            " or record the folder that holds them or their sort times"
                        )
                    else:
                        unrecorded = (
                            "[responses] could not record the sort times of the artifacts a remote turn made"
                            " or changed, or the folder that holds them"
                        )
                    logger.error(
                        unrecorded,
                        exc_info=True,
                        extra=log_context(
                            request_id=corr,
                            project_id=directory.project_id,
                            conversation_id=conv_id,
                            artifact_slugs=changes.created,
                        ),
                    )
                return changes

            # The turn is marked recorded before the diff, so its cancel
            # branches never record again. A Stop that lands while the diff
            # or the record waits for a slot, or while either runs, waits for
            # both and the record's error log, so the rows are written once
            # and a refusal still names the slugs it left unrecorded. A
            # shutdown's last step waits for it too (drain_turn_end_records).
            if touched is not None:
                request_turn_end_self_heal(
                    artifacts_base=directory.base, scope=scope, project_id=directory.project_id,
                )
            return await run_turn_end_record(
                work=record(),
                # The pod's list until the diff returns; record then names
                # the new slugs it found (note_turn_end_slugs).
                record=TurnEndRecord(
                    conversation_id=conv_id, project_id=directory.project_id, touched=tuple(sorted(touched or ())),
                ),
            )

        async def persist(*, clean: bool) -> _SavedAnswer:
            """Save the answer as it stands, once per turn, in one unit.

            The flag is set and the collected parts copied here, on the event
            loop, before the unit starts: the loop goes on appending to the
            lists while the unit's thread reads its copies, and a later call
            must not save the turn again. A turn whose question was never
            saved has nothing to answer, so it saves nothing.

            Tool rows only on a clean finish. They arrive before the terminal
            event, so a turn can carry rows and then fail or be cancelled,
            and this runs on those paths too.
            """
            nonlocal persisted
            if persisted or question_id is None:
                return _SavedAnswer()
            persisted = True
            save = partial(
                _save_answer,
                lifecycle=lifecycle,
                conversation_id=conv_id,
                question_id=question_id,
                text="".join(collected_text),
                events=tuple(_with_moved_paths(
                    collected_events, turn_artifacts.moved_folders if turn_artifacts is not None else {},
                )),
                # The search's rows are whole pairs, so they are kept on any ending.
                tool_rows=(
                    *_web_rows(web.agent_search if web else None, "".join(collected_text), turn_rows if clean else ()),
                    *(tuple(turn_rows) if clean else ()),
                ),
                harness=harness_id,
            )
            try:
                async with conversation_writes(conv_id):
                    return _SavedAnswer(message_id=await run_db(save, scope=scope))
            except PoolTimeoutError as exc:
                logger.warning(
                    "[responses] no database connection freed in time to save the remote turn "
                    "for conversation %s", conv_id, extra={"request_id": corr},
                )
                return _SavedAnswer(failure=exc)
            except Exception as exc:
                logger.exception(
                    "[responses] failed to persist remote turn",
                    extra=log_context(request_id=corr, conversation_id=conv_id),
                )
                return _SavedAnswer(failure=exc)

        async def finish(completed_frame: str | None) -> None:
            """Save the answer, then write the frame that reports it and the
            terminal record: completed with the saved row's id, or failed when
            the save failed, so the stream never says completed for an answer
            the database does not hold."""
            saved = await persist(clean=True)
            if lifecycle.discarded:
                # Deleted while it saved: its buffer is gone, and writing a
                # terminal record would recreate it for the next turn to tail.
                return
            if saved.failure is not None:
                await buffer.append("sse", {"sse": _failed_frame_for(saved.failure, request_id=corr)})
                await buffer.close("error")
                return
            if completed_frame is not None:
                await buffer.append("sse", {"sse": self._inject_completion_id(completed_frame, saved.message_id)})
            await buffer.close("completed")

        async def save_as_it_stands() -> _SavedAnswer:
            """Record the pod's artifacts, then save the answer. The answer is
            saved even when the record is cut: the event loop's close at the
            end of a shutdown cancels a record still waiting for a file store
            slot, and the answer does not depend on it."""
            try:
                await record_artifacts(completed_cleanly=False)
            finally:
                note_not_saved()
                saved = await persist(clean=False)
            return saved

        async def end_turn(
            reason: TerminalReason, failed_frame: Callable[[str | None], str] | None = None,
        ) -> None:
            """Record the pod's artifacts and save the answer as it stands,
            then write the failure frame, if any, carrying the saved row's id,
            and the terminal record. The cancel and error branches below run it
            under run_to_completion, so a second Stop or a shutdown that lands
            during a save waits for it, and the stream still ends the way this
            turn did.

            A turn a shutdown ended waits for its save only until
            ``lifecycle.shutdown_frame_deadline``, so its frame reaches the
            open stream before Uvicorn's request drain cuts it. A save still
            running then goes on in the background, and the frame carries no
            row id, as a failed save's does."""
            if lifecycle.shutdown_frame_deadline is None:
                saved = await save_as_it_stands()
            else:
                saved = await _saved_by(save_as_it_stands(), deadline=lifecycle.shutdown_frame_deadline)
            if lifecycle.discarded:
                # Deleted while it saved: see finish().
                return
            if failed_frame is not None:
                # Interrupted and error endings keep their own frame and
                # terminal even when the save fails: an error keeps its own
                # code and reset_at, and boot recovery seals an `interrupted`
                # turn.
                await buffer.append("sse", {"sse": failed_frame(saved.assistant_message_id)})
            elif saved.failure is not None:
                # A Stop whose save failed says so, as finish() does.
                await buffer.append("sse", {"sse": _failed_frame_for(saved.failure, request_id=corr)})
                reason = "error"
            await buffer.close(reason)

        async def start() -> None:
            """The question's unit, under the conversation's write lock. Run
            under run_to_completion: a cancel that lands while the unit
            writes waits for it, so the branches below know the question it
            saved and finalize it instead of leaving it pending."""
            nonlocal question_id
            async with conversation_writes(conv_id):
                question_id = await run_db(
                    partial(
                        _save_remote_question,
                        lifecycle=lifecycle, conversation_id=conv_id, content=original_content,
                        origin=self.origin,
                    ),
                    scope=scope,
                )
            if question_id is not None:
                await mark_question_saved(lifecycle=lifecycle, conversation_id=str(conv_id))

        async def replies_as_stream_events():
            nonlocal turn_artifacts, doc_tools, schedule_tools, share_tools, recall_tool
            from anton.core.llm.provider import StreamTaskProgress, StreamTextDelta
            from cowork.harnesses.anton_harness.stream_formatter import ArtifactCreated
            from cowork.services.task_objects import (
                publish_and_card_turn_artifacts,
                snapshot_artifact_state,
            )

            # Read once and held for the whole turn: the pod counts its
            # compaction against exactly the history seeded here, so
            # re-reading it when the reply arrives could map the count onto a
            # different list.
            # The caller's teams and permissions, read from MindsHub (cached
            # per caller) before the seed, which selects the skills they see.
            await self._resolve_skill_viewer(scope)
            # The project's memory it reads lives on the file store, so the
            # seed is read in a unit on the file store's threads.
            seed = await run_efs_unit(
                partial(self._read_remote_turn_inputs, conv_id=conv_id, with_memory=not memory_off), scope=scope
            )
            if staged_workspace is not None:
                staged_workspace.check(conv_id, seed.workspace)
            # The skills the caller sees, the pod's whole recallable set
            # (remote_turn_skills). It seeds the built-in skills and reads
            # each selected skill's folder, so it runs on the file store's
            # threads.
            skills: TurnSkills = await run_efs_unit(
                partial(remote_turn_skills, conv_id=conv_id, viewer=self._skill_viewer), scope=scope
            )
            # A unit of its own, so a failed read can't abort the seed's.
            earlier = await read_earlier_answers(conversation_id=conv_id, scope=scope)
            yield TurnContext(question=question, files=seed.files, history=seed.history, earlier_answers=earlier)
            artifacts = seed.artifacts
            if remote_docs and artifacts is None:
                # The pod's input already carries the doc blocks: without a folder
                # it would get no tools for them. Read the project's artifacts
                # folder (project_artifacts_base) again, in a unit of its own.
                try:
                    artifacts = await run_db(partial(self._remote_artifacts_context, conv_id=conv_id), scope=scope)
                except Exception:
                    logger.warning(
                        "[responses] a remote turn whose input carries the open doc could not read the "
                        "artifacts folder; its pod gets no doc tools", exc_info=True,
                        extra=log_context(request_id=corr, conversation_id=conv_id),
                    )
                    artifacts = None
                else:
                    if artifacts is None:
                        logger.warning(
                            "[responses] a remote turn whose input carries the open doc found no artifacts "
                            "folder; its pod gets no doc tools",
                            extra=log_context(request_id=corr, conversation_id=conv_id),
                        )
            # The turn user's own artifacts, which the controller may mount writable.
            writable_artifacts: list[str] = []
            # Without the turn's workspace the job falls back to the default
            # project, so this project's staging folder and writable list
            # would point at a folder the pod does not run in.
            pod_in_project = (
                artifacts is not None and seed.workspace is not None
                and seed.workspace.project_id == artifacts.project_id
            )
            if artifacts is not None:
                # The worker writes artifacts into the shared tree while this
                # turn runs, so cowork-server does the same before/after diff
                # it does for an in-process turn. Snapshotting here rather than
                # in the caller is what makes it a genuine "before":
                # stream_remote_replies below only enqueues the job once this
                # generator is first iterated.
                before_slugs, before_mtimes = await run_efs(
                    partial(snapshot_artifact_state, artifacts.base), scope=scope, deadline=False
                )
                from cowork.services.queued_repairs import queued_repair_folders

                turn_artifacts = _RemoteTurnArtifacts(
                    directory=artifacts, before_slugs=before_slugs, before_mtimes=before_mtimes,
                    repairs=await queued_repair_folders(conversation_id=conv_id, scope=scope),
                    pod_in_project=pod_in_project,
                )
                if artifacts.project_path is not None and pod_in_project:
                    retrying = turn_artifacts

                    async def adopt_left_staged() -> None:
                        try:
                            # Adopting creates artifacts, which only artifact.manage
                            # may do; an unavailable answer (it raises) skips too.
                            if not await product_permissions.has_product_permission(scope, "artifact.manage"):
                                return
                            retried = await adopt_before_turn(
                                scope=scope, project_path=artifacts.project_path,
                                project_id=artifacts.project_id, conversation_id=conv_id,
                                creator=artifacts.creator,
                            )
                        except Exception:
                            logger.warning(
                                "[responses] could not adopt the artifacts an earlier turn left staged",
                                exc_info=True, extra=log_context(request_id=corr, conversation_id=conv_id),
                            )
                        else:
                            retrying.adopted_before = retried.adopted
                            not_saved.extend(retried.lines())
                            retrying.moved_folders.update(retried.moved_folders(conv_id))

                    # Before the pass, so a busy pool ends the turn before anything moves.
                    listed = False
                    try:
                        writable_artifacts = await writable_artifacts_for_turn(
                            scope=scope, project_path=artifacts.project_path,
                            project_id=artifacts.project_id, artifacts_base=artifacts.base,
                        )
                        listed = True
                    except PoolTimeoutError:
                        # The busy frame with its Retry-After, rather than a turn
                        # whose owner finds their own artifacts read-only.
                        raise
                    except Exception:
                        # Fail closed: the pod then writes no existing artifact.
                        logger.warning(
                            "[responses] could not list the artifacts this turn may write; the pod gets none",
                            exc_info=True, extra=log_context(request_id=corr, conversation_id=conv_id),
                        )
                    # After the snapshot: what it moves counts as this turn's new
                    # artifacts. A cancel waits for the pass, so the turn's end
                    # still records what it moved.
                    await run_to_completion(adopt_left_staged())
                    if (
                        listed and scope.org_mode and turn_artifacts.adopted_before and scope.user_id
                        and str(scope.user_id) == str(artifacts.creator)
                    ):
                        # The pass made the creator the owner of what it moved.
                        writable_artifacts = [
                            *sorted(turn_artifacts.adopted_before - set(writable_artifacts)), *writable_artifacts,
                        ]
                    if scope.org_mode:
                        turn_artifacts.writable = frozenset(writable_artifacts)
            if remote_docs and artifacts is not None:
                # On the folder the pod writes, with this turn's owner and provenance.
                doc_tools = start_remote_doc_tools(
                    scope=scope,
                    correlation_id=corr,
                    conversation_id=str(conv_id),
                    # Provenance only: turn_id counts messages, so these indexes
                    # differ from the desktop's turn count; nothing orders by them.
                    turn_index=turn_id + 1,
                    artifacts_base=artifacts.base,
                    project_id=artifacts.project_id,
                    project_name=artifacts.project_name,
                    creator=artifacts.creator,
                    files=seed.files,
                )
            # Every change to a scheduled task waits on a card the user confirms,
            # so the tools exist only where someone can: not in a scheduled run
            # (a task must not rewrite itself unattended) or with questions off.
            # Channel turns never come through this handler.
            if self.interactive and self.schedule_id is None and get_app_settings().ask_user_enabled:
                schedule_tools = start_remote_schedule_tools(
                    scope=scope,
                    correlation_id=corr,
                    conversation_id=str(conv_id),
                    project_id=UUID(seed.workspace.project_id) if seed.workspace is not None else None,
                )
                # Sharing an artifact (ENG-5386) waits on a card too. It is the
                # Share dialog's save, as this member, with the MindsHub token
                # their request carried, on the chat's own project.
                if scope.org_mode and artifacts is not None:
                    share_tools = start_remote_share_tools(
                        scope=scope,
                        correlation_id=corr,
                        conversation_id=str(conv_id),
                        project_id=str(artifacts.project_id),
                        principal=self.principal,
                        bearer_token=getattr(self, "mindshub_bearer", "") or "",
                    )
            # Only once the conversation has a summary: before that the whole
            # history is replayed and there is nothing archived to search.
            if seed.seed_info and seed.seed_info["synthetic_prefix_len"] > 0:
                recall_tool = start_remote_recall_tool(scope=scope, correlation_id=corr, conversation_id=conv_id)
            host_tools = [
                *(doc_tools.specs if doc_tools is not None else ()),
                *(schedule_tools.specs if schedule_tools is not None else ()),
                *(share_tools.specs if share_tools is not None else ()),
                *(recall_tool.specs if recall_tool is not None else ()),
            ]
            # A pod left without its doc tools gets what a turn without docs gets:
            # the typed text, without the doc blocks that tell it to call them.
            pod_input = question if remote_docs and doc_tools is None and question else input_text
            # Set only on turn_completed: any other exit (Stop, cancel, failure)
            # may have cut anton off between writing an artifact's metadata and
            # appending its provenance, see `turn_created_slugs`.
            completed_cleanly = False
            # The artifacts the pod's tools touched, from turn_completed; None
            # for a pod that sends no list, and for every other exit.
            pod_touched: set[str] | None = None
            # Whether the pod compacted or hard-truncated the turn's context:
            # its compacted step comes for both, its compaction reply for a
            # summary. Both arrive before the history frame.
            compacted = False
            # When the pod last sent this turn anything but a liveness relay.
            quiet_since = time.monotonic()
            # Questions the pod asked that are still open. Its heartbeat goes on
            # while one waits, and a "Still working" line over the question card
            # would say the turn is busy when it is waiting on the user.
            open_questions: set[str] = set()

            async for kind, data in stream_remote_replies(
                conversation_id=str(conv_id),
                org_id=self.scope.org_id,
                user_id=self.scope.user_id,
                # Read at the turn's start; None reads it there, recording it for the push.
                zdr=lifecycle.zdr if lifecycle.zdr is not None else await self._zdr_state_quietly(turn_llm),
                note_zdr=lifecycle.note_zdr,
                input_text=pod_input,
                model=model,
                reasoning_effort=reasoning_effort,
                turn_id=turn_id,
                history=seed.history,
                # Global memory uses a read-only mount. Project memory is
                # outside the conversation workspace and therefore travels as
                # a bounded, sheddable wire block. Skills travel as the
                # caller's whole recallable set (remote_turn_skills).
                memory=seed.memory,
                memory_writable=seed.memory_target.writable and not memory_off,
                memory_off=memory_off,
                skills=with_docs_skill(skills) if doc_tools is not None else skills,
                workspace=seed.workspace,
                started_at=seed.started_at,
                correlation_id=corr,
                run_id=lifecycle.identity.run_id,
                llm=(turn_llm or {}).get("llm"),
                disabled=disabled,
                # Questions need someone to answer them: this path serves
                # the web UI, which renders the card and posts /answer.
                interactive=self.interactive and get_app_settings().ask_user_enabled,
                scheduled=self.schedule_id is not None,
                # The web app answers response.artifact_check from the open
                # viewer (ENG-4227); the producer sends it only with
                # interactive, whose stdin the answer comes back on.
                preview_checks=self.interactive and self.schedule_id is None,
                # The tools this server runs for the pod: docs (cowork/docs/remote.py),
                # scheduled tasks (cowork/turnqueue/schedule_tools.py) and the
                # compacted history's search (cowork/turnqueue/recall_tools.py).
                host_tools=host_tools or None,
                # The turn user's own artifacts (artifact_writable).
                writable_artifacts=writable_artifacts,
                # This handler serves the cowork UI (scheduled turns show
                # there too), which renders a tool's message whether or
                # not it can answer questions. Channel turns build their
                # own request in turnqueue/remote_turn.py and leave it off.
                tool_messages=True,
                # A member's turn in the cowork UI, where the card is saved.
                connector_drafts=True,
                # Rides the queued job, so the pod's anton gets it (ENG-4149).
                ui_locale=self.ui_locale,
                # The org's brand for the pod's artifact builders (ENG-5738).
                brand=await self._started_turn_brand(),
            ):
                if kind == "progress" and data.get("phase") == WORKER_ALIVE_PHASE:
                    # The controller relays on a timer, busy or not. Shown
                    # only after a quiet stretch, as the model_wait frame the
                    # UI and the idle watchdog already count as activity, so
                    # it never flashes "Still working" while text streams.
                    if not open_questions and time.monotonic() - quiet_since >= liveness.MODEL_WAIT_TICK_SECONDS:
                        quiet_since = time.monotonic()
                        # The UI shows the message, or "Waiting for the model"
                        # without one, which a long cell is not doing.
                        yield StreamTaskProgress(phase=MODEL_WAIT_PHASE, message=liveness.MODEL_WAIT_LABEL)
                    continue
                quiet_since = time.monotonic()
                if kind == "progress" and data.get("phase") == "workspace_authorized":
                    if turn_artifacts is not None:
                        turn_artifacts.writes_allowed = data.get("workspace_mode") == "persistent"
                        turn_artifacts.root_read_only = data.get("artifacts_mount") == "ro"
                elif kind == "turn_delta":
                    # The pod writes nothing while a question waits, so text
                    # means it's answered, even if that reply was lost.
                    open_questions.clear()
                    yield StreamTextDelta(text=data.get("text", ""))
                elif kind == "turn_step":
                    if data.get("step") == "compacted":
                        compacted = True
                    step = data.get("step")
                    question_id = data.get("id")
                    if step == "ask_user":
                        # Only an id step_stream_events renders as a card counts.
                        if isinstance(question_id, str) and question_id:
                            open_questions.add(question_id)
                    elif step == "ask_user_answered":
                        if isinstance(question_id, str):
                            open_questions.discard(question_id)
                    elif step != "ask_user_answer_rejected":
                        # As for text: the pod writes nothing else while a
                        # question waits, so a cell's start, progress or end
                        # means it is over, even if the answered reply was lost.
                        open_questions.clear()
                    if step == HOST_TOOL_CALL_STEP:
                        # Runs as a task of its own, so this loop goes on reading Stop and liveness.
                        if schedule_tools is not None and data.get("tool") in schedule_tools.names:
                            schedule_tools.runner.start(data)
                        elif share_tools is not None and data.get("tool") in share_tools.names:
                            share_tools.runner.start(data)
                        elif recall_tool is not None and data.get("tool") in recall_tool.names:
                            recall_tool.runner.start(data)
                        elif doc_tools is not None:
                            # The turn end records nothing for a workspace that is not
                            # persistent, so a write would go unclaimed: refuse it at once
                            # rather than let the pod wait out its timeout. Reads still run.
                            may_write = turn_artifacts is not None and turn_artifacts.writes_allowed
                            refused = data.get("tool") in DOC_WRITE_TOOL_NAMES and not may_write
                            doc_tools.runner.start(
                                data,
                                refusal="Refused (not_allowed): this turn cannot change files." if refused else None,
                            )
                        continue
                    if step == ADDON_STEP:
                        # A message added mid-task (ENG-4194): relayed only for
                        # an addon /addon accepted for this turn.
                        for event in await relay_addon_step(correlation_id=corr, data=data):
                            yield event
                    if step == ARTIFACT_CHECK_STEP:
                        # The pod's anton asks the open preview (ENG-4227):
                        # recorded with this turn's owner for the app's
                        # answer, and sent to the app as an in-process turn's.
                        check = await register_remote_check(
                            data, conversation_id=str(conv_id), correlation_id=corr,
                            org_id=self.scope.org_id, user_id=self.scope.user_id,
                        )
                        if check is not None:
                            yield PreviewCheckRequest(
                                check_id=check["check_id"], artifact_slug=check["artifact_slug"],
                                timeout_s=check["timeout_s"],
                            )
                        continue
                    for event in step_stream_events(data):
                        yield event
                elif kind in ("turn_memory", "turn_memory_forget"):
                    if memory_off or not seed.memory_target.writable:
                        continue
                    await save_turn_memory(
                        dispatch_project_id=seed.memory_target.project_id,
                        conv_id=conv_id,
                        entries=data.get("entries") or [],
                        principal=self.principal,
                        scope=scope,
                        request_id=corr,
                        forget=kind == "turn_memory_forget",
                    )
                elif kind == "turn_history":
                    # Sanitized at the boundary (remote_turn_history): the pod
                    # is semi-trusted and these rows reach both the DB and
                    # every later turn's LLM context.
                    history = remote_turn_history(pod_rows=data.get("rows"), compacted=compacted)
                    # Slice-assign, not extend: the pod emits one frame per
                    # turn, so a repeated frame must replace the rows rather
                    # than double them.
                    turn_rows[:] = [] if history is None else history.rows
                    if history is not None:
                        yield history
                elif kind == "turn_compaction":
                    compacted = True
                    await save_turn_compaction(
                        conv_id=conv_id, data=data, seed_info=seed.seed_info, scope=scope, request_id=corr,
                    )
                elif kind == "turn_skill":
                    # Not persisted like memory: a draft is the user's decision.
                    # Yielding SkillCreated puts it through the same formatter the
                    # in-process path uses, so the card renders — and replays off
                    # the events log — identically to a desktop one. A rejected
                    # draft, or a sibling file quietly excluded from an otherwise
                    # saved one, also gets a StreamTaskProgress notice — the
                    # generic "thought_progress" role already rendered inline,
                    # so a loss is visible in the turn instead of only in the
                    # server log.
                    for entry in data.get("entries") or []:
                        payload, reasons = remote_skill_draft_result(entry)
                        if payload is not None:
                            yield SkillCreated(payload)
                        for reason in reasons:
                            yield StreamTaskProgress(phase="skill_draft_dropped", message=reason)
                elif kind == "turn_connector":
                    # Shown as cards, never stored: the member saves one
                    # through POST /connectors/custom, which checks it again.
                    cards, notices = turn_connector_cards(data.get("entries"))
                    for card in cards:
                        yield ConnectorDrafted(card)
                    for notice in notices:
                        yield StreamTaskProgress(phase="connector_draft_dropped", message=notice)
                elif kind == "turn_completed":
                    # `break`, not `return`: the record/publish/card block
                    # below must still run on a clean finish.
                    close_card_tools()
                    completed_cleanly = True
                    pod_touched = tracked_artifacts_from_reply(data)
                    break
                elif kind == "turn_failed":
                    close_card_tools()
                    if await _remote_cancel_confirmed(data.get("error"), corr):
                        cause = await _remote_cancel_cause(corr)
                        if cause == STALLED_CANCEL_REASON:
                            lifecycle.stalled = True
                        elif cause == DISCARDED_CANCEL_REASON:
                            # Another replica deleted the conversation: the
                            # discarded branch below saves nothing.
                            lifecycle.note_discarded_elsewhere()
                        # A /cancel that reached a replica which doesn't
                        # own the producer sets the Redis flag only, so
                        # the controller is what discards the pod and it
                        # reports the stop as a turn_failed. Neither of
                        # its cancel literals reaches remote_turn_error,
                        # which would collapse them to anton_error.
                        # Route them through the same path a locally
                        # aborted turn takes: partial text persists, no
                        # response.failed frame, no error bubble on
                        # reload.
                        raise asyncio.CancelledError()
                    failure.update(data)
                    raise _RemoteTurnFailed()

            # The reply stream ended without a raise. Every other exit records
            # the artifacts in end_turn, with no publish and no cards, matching
            # the in-process path, where Stop/error produce no cards. Outside
            # org mode the next turn in the project reconciles the publish.
            changes = await record_artifacts(completed_cleanly=completed_cleanly, touched=pod_touched)
            not_saved_text = take_not_saved()
            if not_saved_text is not None:
                # One delta, so the saved answer (collected_text) carries the lines too.
                yield StreamTextDelta(text=not_saved_text)
            if changes is not None:
                for card in await publish_and_card_turn_artifacts(
                    turn_artifacts.directory.base,
                    new_slugs=changes.created,
                    touched_slugs=changes.touched,
                    revisions=changes.revisions,
                    scope=scope,
                    project_id=turn_artifacts.directory.project_id,
                    project_name=turn_artifacts.directory.project_name,
                    # With the pod's list the publish opens only this turn's
                    # folders too; record_artifacts asked for the project's
                    # self-heal.
                    only_touched=pod_touched is not None,
                ):
                    yield ArtifactCreated(card)
                from cowork.services.artifact_rename import sync_turn_link_titles

                await sync_turn_link_titles(
                    turn_artifacts.directory.base, scope,
                    project_id=turn_artifacts.directory.project_id, tracked=pod_touched,
                )
                # Last, once the cards are out: the rows only spare the next
                # turn end a folder check, so a full pool delays nothing the
                # person waits for.
                from cowork.services.queued_repairs import forget_checked_repairs

                await forget_checked_repairs(
                    conversation_id=conv_id, repairs=turn_artifacts.repairs, checked=changes.checked_repairs,
                    scope=scope,
                )

        try:
            # Save the question (pending) as this producer's first write
            # (ENG-1231); see the note in handle(). Committed before
            # streaming, so a refresh/reconnect mid-turn shows the question
            # via /items. Before staging too: the first copy of a project's
            # files can take seconds, and a Stop or a refusal during it then
            # ends a turn whose question is saved.
            await run_to_completion(start())
            # Stage attachments, project instructions and the project's files
            # before the pod runs.
            staged_workspace = await stage_remote_workspace(conv_id=conv_id, scope=scope)
            first = True
            completed_frame: str | None = None
            async for sse in format_responses_stream(
                replies_as_stream_events(), model or "", event_sink, routers=await self._router_ids(bound_scope=True),
                **self._formatter_sources(web),
            ):
                event_type = self._sse_event_type(sse)
                if first_take is not None and first_take_clears(event_type, sse):
                    await first_take.clear(buffer)
                if first:
                    # The formatter's created frame lacks conversation_id +
                    # harness; inject them like the in-process path does.
                    sse = self._inject_created(sse, conv_id, harness_id, question_id, run_id=lifecycle.identity.run_id)
                    first = False
                    await buffer.append("sse", {"sse": sse})
                    if first_take is not None:
                        first_take.attach(buffer)
                    continue
                if event_type == "response.completed":
                    # The formatter yields its terminal frame last, once its
                    # source is exhausted, so event_sink has already seen
                    # everything this turn produced. finish() sends it once
                    # the answer is saved, carrying the saved row's id.
                    completed_frame = sse
                    continue
                await buffer.append("sse", {"sse": sse})
            # A Stop that lands here waits for the save and its frame, so the
            # stream's terminal record always matches what the database holds.
            await run_to_completion(finish(completed_frame))
        except _RemoteTurnFailed:
            message = failure.get("message") or GENERIC_TURN_ERROR_MESSAGE
            code = failure.get("code") or GENERIC_TURN_ERROR_CODE
            if code == ZDR_RESTRICTED_CODE:
                # The saved list still offers the refused model; refresh it for the next turn.
                model_list_refresh.schedule_refresh_after_zdr_refusal(scope)
            # At WARNING because that is the floor the deployed environments
            # run at: the id below is what the client shows the user as a
            # Reference, so a line carrying it has to survive prod's log level
            # or support has nothing to search for.
            logger.warning(
                "[responses] remote turn reported a failure for conversation %s "
                "correlation_id=%s error_code=%s", conv_id, corr, code,
                extra={"request_id": corr},
            )
            # The producer keeps `reset_at` only for RESET_AT_CODES and only as
            # an offset-aware instant (`_remote_reset_at` in producer.py), so
            # it rides both the frame and the persisted event as sent.
            reset_at = failure.get("reset_at")
            # Kept by the producer for budget_exceeded only, already validated.
            budget_scope = failure.get("budget_scope")
            budget_period = failure.get("budget_period")
            budget_model = failure.get("budget_model")
            # Kept by the producer for their own ENG-4186 codes only, already validated.
            window = failure.get("window")
            required_tier = failure.get("required_tier")
            balance_use = failure.get("balance_use")
            # The pod never got to retire a question it was blocked on.
            collected_events.extend(cancelled_ask_user_retirements(collected_events))
            collected_events.append(response_failed_payload(
                message, code, reset_at=reset_at, budget_scope=budget_scope, budget_period=budget_period,
                budget_model=budget_model, window=window, required_tier=required_tier, balance_use=balance_use,
                request_id=corr))

            async def fail() -> None:
                if code in CONTENT_REPAIR_CODES:
                    # ENG-1992: the remote/org path's twin of the streaming
                    # handler's repair. producer.py already classified this
                    # via remote_turn_error from the pod's scrubbed error
                    # string, so `code` alone is enough to act on here.
                    # Repaired before the terminal record, so the next
                    # question into this conversation reads the repaired
                    # history. Never lets a repair failure mask the turn's
                    # real outcome.
                    try:
                        async with conversation_writes(conv_id):
                            repaired = await run_db(
                                lambda session: ConversationService(session).repair_image_content(conv_id),
                                scope=scope,
                            )
                        # A fixed label and the code only: the pod's error
                        # text can quote the provider.
                        logger.warning(
                            "[responses] content validation error; "
                            "repaired %d message(s) with image content: error_type=%s error_code=%s",
                            len(repaired), remote_error_label(error=failure.get("error")), code,
                            extra=log_context(request_id=corr, conversation_id=conv_id),
                        )
                    except Exception:
                        logger.exception(
                            "[responses] failed to repair the conversation after a remote content "
                            "validation error", extra=log_context(conversation_id=conv_id),
                        )
                await end_turn("error", lambda message_id: response_failed_sse(
                    message, code, reset_at=reset_at, budget_scope=budget_scope, budget_period=budget_period,
                    budget_model=budget_model, window=window, required_tier=required_tier, balance_use=balance_use,
                    request_id=corr, assistant_message_id=message_id,
                ))

            await run_to_completion(fail())
        except asyncio.CancelledError:
            close_card_tools()
            if lifecycle.discarded:
                # Same reasoning as _run_turn's discarded branch — see there.
                # The artifacts the pod wrote are still recorded, as the
                # in-process harness's `finally` records them.
                logger.info("[responses] discarded remote turn %s — not persisting", conv_id)
                await record_artifacts(completed_cleanly=False)
                return
            if buffer.is_closed:
                # The cancel arrived while finish() saved the answer and wrote
                # the terminal record, and waited for both. The turn is over.
                return
            interrupted = lifecycle.shutting_down or lifecycle.timed_out
            if interrupted or lifecycle.stalled:
                # Same split as _run_turn's branch; see there.
                message, code = (
                    (TURN_LOST_MESSAGE, TURN_LOST_CODE) if lifecycle.shutting_down
                    else (INTERRUPTED_TURN_MESSAGE, GENERIC_TURN_ERROR_CODE) if interrupted
                    else (STALLED_TURN_MESSAGE, STALLED_CODE)
                )
                collected_events.extend(cancelled_ask_user_retirements(collected_events))
                collected_events.append(response_failed_payload(message, code, request_id=corr))
                await run_to_completion(end_turn("interrupted", lambda message_id: response_failed_sse(
                    message, code, request_id=corr, assistant_message_id=message_id,
                )))
                return
            # Partial text generated before cancellation is persisted, with
            # every question the Stop left open retired, and the Stop itself.
            collected_events.extend(stopped_turn_events(collected_events))
            await run_to_completion(end_turn("cancelled"))
        except Exception as exc:
            from cowork.services.project_file_copy import ProjectFilesRefused

            if isinstance(exc, (PoolTimeoutError, FilesystemBusy)):
                # No database connection or file store slot freed in time.
                # The frame says so with the wait, as a refused request's 503
                # does. friendly_turn_error answers either at its first
                # check, from the cached POOL_TIMEOUT alone, so it runs
                # inline.
                code, message = friendly_turn_error(exc)
                retry_after = busy_retry_seconds()
                extra: dict = {"retry_after": retry_after, "retry_at": retry_at_instant(retry_after)}
                logger.warning(
                    "[responses] remote turn found no free database connection or file store slot",
                    extra={
                        "event": "remote_turn_busy",
                        # A file store refusal names the limit and the share
                        # (FilesystemBusy); a pool timeout has neither.
                        "limiter": getattr(exc, "limiter", None),
                        "share": getattr(exc, "share", None),
                        **log_context(request_id=corr, conversation_id=conv_id),
                    },
                )
            elif isinstance(exc, ProjectFilesRefused):
                # The copy logged why at ERROR or WARNING already.
                code, message, extra = GENERIC_TURN_ERROR_CODE, PROJECT_FILES_REFUSED_MESSAGE, {}
                logger.warning(
                    "[responses] remote turn refused: its copy of the project's files was refused",
                    extra={
                        "event": "remote_turn_refused",
                        "refusal": exc.refusal.value,
                        **log_context(request_id=corr, conversation_id=conv_id),
                    },
                )
            else:
                code, message, extra = GENERIC_TURN_ERROR_CODE, GENERIC_TURN_ERROR_MESSAGE, {}
                logger.exception(
                    "[responses] remote turn failed",
                    extra=log_context(request_id=corr, conversation_id=conv_id),
                )
            collected_events.extend(cancelled_ask_user_retirements(collected_events))
            collected_events.append(response_failed_payload(message, code, request_id=corr, **extra))
            # Saved before the frame is built: a client's SSE reader stops
            # at response.failed, so any id has to ride this frame.
            await run_to_completion(end_turn("error", lambda message_id: response_failed_sse(
                message, code, request_id=corr, assistant_message_id=message_id, **extra,
            )))
        finally:
            if doc_tools is not None:
                # Whichever way the turn ended, nothing more goes to its pod.
                doc_tools.runner.close()
            close_card_tools()
            if recall_tool is not None:
                recall_tool.runner.close()
            await _seal_unterminated_buffer(
                buffer, lifecycle, conv_id, request_id=corr
            )

    async def _produce(self, **kwargs) -> None:
        # Detached task: bind the turn's org scope so every settings reader in the
        # harness/provider/publish subtree resolves this org's config.
        with use_settings_scope(scope_from_principal(self.principal)), use_live_app_launcher(self.principal):
            try:
                await self._run_turn(**kwargs)
            finally:
                # However the turn ended, the first take writes nothing more.
                if kwargs.get("first_take") is not None:
                    kwargs["first_take"].cancel()

    async def _run_turn(
        self,
        *,
        conv_id: UUID,
        harness_input: list[dict],
        original_content,
        model: str,
        reasoning_effort: str | None = None,
        disabled: list[dict] | None,
        harness_name: str,
        harness_id: str | None,
        buffer,
        turn_id: int = 0,
        trace_tags: list[str] | None = None,
        trace_metadata: dict[str, str] | None = None,
        lifecycle: TurnLifecycle | None = None,
        first_take: FirstTake | None = None,
        docs: bool = False,
        web: fast_search.WebHandoff | None = None,
    ) -> None:
        """Detached producer: run the turn and write events to the buffer.

        Its database work runs as units (cowork.db.units), so it holds no
        pooled connection while the model answers. The first unit saves the
        question (pending) so a mid-turn refresh shows it, and loads the
        conversation for the harness, which reads history (get_ordered_messages
        leaves the pending row out, so the current input isn't double-fed) in
        units of its own. The last unit saves the assistant turn and clears
        the question's pending flag in one commit (ENG-1231). Both hold the
        conversation's write lock.
        Never reaches the HTTP response: readers tail the buffer.
        """
        lifecycle = lifecycle if lifecycle is not None else TurnLifecycle()
        # Scoped from the immutable principal captured at handler
        # construction, never from request state.
        scope = scope_from_principal(self.principal)
        collected_text: list[str] = []
        # The turn's search results event first, as the stream sent it (handle()).
        collected_events: list[dict] = _web_lead_events(web)
        turn_rows: list[dict] = []
        persisted = False
        # Send time captured before the turn
        sent_at = datetime.now(timezone.utc)
        question_id: UUID | None = None
        # The in-process twin of _produce_remote's correlation id. Minted up
        # front so the failure branch and the seal below attach the SAME id the
        # log line carries. This path has no pod and so no correlation id of its
        # own to reuse — a desktop turn's only trace is the local log, which is
        # exactly the report this id exists to make possible.
        corr = lifecycle.identity.correlation_id

        def event_sink(event_type: str, data: dict) -> None:
            # Tool block-rows are for LLM-history persistence, not UI replay —
            # keep them out of the events log the client rebuilds from.
            if event_type == "response.turn_history":
                # Id-checked even though we produced these ourselves: an
                # unreplayable id here is permanent for the conversation, and
                # the installed anton can be older than this server (ENG-2420).
                turn_rows[:] = reject_unreplayable_tool_rows(data.get("rows") or [])
                return
            collected_events.append(data)
            accumulate_answer_text(collected_text, event_type, data)

        async def persist() -> _SavedAnswer:
            """Save the answer as it stands, once per turn, in one unit.

            The flag is set and the collected parts copied here, on the event
            loop, before the unit starts: the loop goes on appending to the
            lists while the unit's thread reads its copies, and a later call
            must not save the turn again. A turn whose question was never
            saved has nothing to answer, so it saves nothing.
            """
            nonlocal persisted
            if persisted or question_id is None:
                return _SavedAnswer()
            persisted = True
            save = partial(
                _save_answer,
                lifecycle=lifecycle,
                conversation_id=conv_id,
                question_id=question_id,
                text="".join(collected_text),
                events=tuple(collected_events),
                tool_rows=(*_web_rows(web.agent_search if web else None, "".join(collected_text), turn_rows), *turn_rows),
                harness=harness_id,
            )
            try:
                async with conversation_writes(conv_id):
                    return _SavedAnswer(message_id=await run_db(save, scope=scope))
            except PoolTimeoutError as exc:
                logger.warning(
                    "[responses] no database connection freed in time to save the turn for conversation %s",
                    conv_id, extra={"request_id": corr},
                )
                return _SavedAnswer(failure=exc)
            except Exception as exc:
                logger.exception(
                    "[responses] failed to persist turn",
                    extra=log_context(request_id=corr, conversation_id=conv_id),
                )
                return _SavedAnswer(failure=exc)

        async def finish(completed_frame: str | None) -> None:
            """Save the answer, then write the frame that reports it and the
            terminal record: completed with the saved row's id, or failed when
            the save failed, so the stream never says completed for an answer
            the database does not hold."""
            saved = await persist()
            if lifecycle.discarded:
                # Deleted while it saved: its buffer is gone, and writing a
                # terminal record would recreate it for the next turn to tail.
                return
            if saved.failure is not None:
                await buffer.append("sse", {"sse": _failed_frame_for(saved.failure, request_id=corr)})
                await buffer.close("error")
                return
            if completed_frame is not None:
                await buffer.append("sse", {"sse": self._inject_completion_id(completed_frame, saved.message_id)})
            await buffer.close("completed")

        async def end_turn(
            reason: TerminalReason, failed_frame: Callable[[str | None], str] | None = None,
        ) -> None:
            """Save the answer as it stands, then write the failure frame, if
            any, carrying the saved row's id, and the terminal record. The
            cancel and error branches below run it under run_to_completion, so
            a second Stop or a shutdown that lands during the save waits for
            it, and the stream still ends the way this turn did."""
            saved = await persist()
            if lifecycle.discarded:
                # Deleted while it saved: see finish().
                return
            if failed_frame is not None:
                # Interrupted and error endings keep their own frame and
                # terminal even when the save fails: boot recovery seals an
                # `interrupted` turn, and an error keeps its own code.
                await buffer.append("sse", {"sse": failed_frame(saved.assistant_message_id)})
            elif saved.failure is not None:
                # A Stop whose save failed says so, as finish() does.
                await buffer.append("sse", {"sse": _failed_frame_for(saved.failure, request_id=corr)})
                reason = "error"
            await buffer.close(reason)

        async def start() -> Conversation | None:
            """The turn's first unit, under the conversation's write lock.
            Run under run_to_completion: a cancel that lands while the unit
            writes waits for it, so the branches below know the question it
            saved and finalize it instead of leaving it pending."""
            nonlocal question_id
            async with conversation_writes(conv_id):
                started = await run_db(
                    partial(
                        _start_turn, lifecycle=lifecycle, conversation_id=conv_id,
                        content=original_content, sent_at=sent_at, origin=self.origin,
                    ),
                    scope=scope,
                )
            if started is None:
                return None
            question_id = started.question_id
            await mark_question_saved(lifecycle=lifecycle, conversation_id=str(conv_id))
            return started.conversation

        try:
            conversation = await run_to_completion(start())
            if conversation is None:
                return
            harness = get_harness(harness_name)
            # Keeps the turn alive while anton waits on a quiet model call. An
            # installed anton without the tracker gives the ticker nothing to
            # read, so it writes no frames (ModelWaitTicker._snapshot).
            model_wait = ModelWaitTicker()
            stream = harness.stream_response(
                conversation=conversation, input=harness_input, model=model,
                reasoning_effort=reasoning_effort, disabled_connections=disabled,
                trace_tags=trace_tags, trace_metadata=trace_metadata,
                # The cowork UI (scheduled turns show there too) renders a
                # tool's message to the user, as on the remote path.
                tool_messages=True,
                model_wait=model_wait,
                interactive=self.interactive,
                ui_locale=self.ui_locale,
                schedule_id=self.schedule_id,
                docs=docs,
                # Read at the turn's start with the caller's bearer, as the remote producer gets it.
                zdr=lifecycle.zdr if lifecycle is not None else None,
                # The org's brand for anton's artifact builders (ENG-5738).
                brand=await self._started_turn_brand(),
            )
            event_count = 0
            completed_frame: str | None = None
            # The ticker stops before finish() or any branch below closes the
            # buffer, so it can never write after the terminal record.
            async with model_wait.running(buffer=buffer):
                async for sse_string in harness.formatter(
                    stream, model, event_sink, form_blocks=True, routers=await self._router_ids(),
                    **self._formatter_sources(web),
                ):
                    if lifecycle.discarded:
                        # A frame sent after a turn delete's cancel landed, such
                        # as the turn's memory record: the delete removed this
                        # turn's buffer, and a write would recreate it for the
                        # next turn at this number. The stream raises the
                        # cancel on the next read.
                        continue
                    event_count += 1
                    sse_string = self._inject_created(
                        sse_string, conv_id, harness_id, question_id, run_id=lifecycle.identity.run_id,
                    )
                    event_type = self._sse_event_type(sse_string)
                    if first_take is not None and first_take_clears(event_type, sse_string):
                        await first_take.clear(buffer)
                    if event_type == "response.completed":
                        # The formatter yields its terminal frame last, once its
                        # source is exhausted, so event_sink has already seen
                        # everything this turn produced. finish() sends it once
                        # the answer is saved, carrying the saved row's id.
                        completed_frame = sse_string
                        continue
                    await buffer.append("sse", {"sse": sse_string})
                    if event_count == 1 and first_take is not None:
                        # After response.created, so the renderer has a turn
                        # to put the take on.
                        first_take.attach(buffer)
            logger.info("[responses] turn %s finished — %d events", conv_id, event_count)
            # A Stop that lands here waits for the save and its frame, so the
            # stream's terminal record always matches what the database holds.
            await run_to_completion(finish(completed_frame))
        except asyncio.CancelledError:
            if lifecycle.discarded:
                # This cancellation came from a turn delete (registry.discard),
                # not from Stop: the messages this turn belongs to are already
                # gone. Persisting would write rows into truncated history, and
                # closing the buffer would recreate the file that
                # discard_conversation just removed — which the next turn would
                # then tail, since turn_id == message count is reused after a
                # truncation. So drop the turn entirely.
                logger.info("[responses] discarded turn %s — not persisting", conv_id)
                return
            if buffer.is_closed:
                # The cancel arrived while finish() saved the answer and wrote
                # the terminal record, and waited for both. The turn is over.
                return
            # Shutdown and the watchdog win over a stall: the server ended the
            # turn on its own, whatever the UI decided. A stall is saved as a
            # failure with its own code, so a reload shows the stall card
            # rather than a partial answer that reads like a Stop. Both pass
            # their own frame to end_turn, so a failed save keeps that frame.
            interrupted = lifecycle.shutting_down or lifecycle.timed_out
            if interrupted or lifecycle.stalled:
                message, code = (
                    (TURN_LOST_MESSAGE, TURN_LOST_CODE) if lifecycle.shutting_down
                    else (INTERRUPTED_TURN_MESSAGE, GENERIC_TURN_ERROR_CODE) if interrupted
                    else (STALLED_TURN_MESSAGE, STALLED_CODE)
                )
                collected_events.extend(cancelled_ask_user_retirements(collected_events))
                collected_events.append(response_failed_payload(message, code, request_id=corr))
                await run_to_completion(end_turn("interrupted", lambda message_id: response_failed_sse(
                    message, code, request_id=corr, assistant_message_id=message_id,
                )))
                return
            # The partial text and events generated before cancellation are persisted.
            # A question that was on screen when Stop was pressed never got its
            # `response.ask_user_answered` (see cancelled_ask_user_retirements),
            # so retire it here — otherwise the persisted log holds a published
            # question that nothing in it ever closes. The Stop's own terminal
            # follows, so a reload shows the turn as stopped.
            collected_events.extend(stopped_turn_events(collected_events))
            await run_to_completion(end_turn("cancelled"))
            return
        except Exception as exc:
            # Resolve the model-403 info once and hand it to friendly_turn_error
            # so it isn't computed twice on this path (reused by the extras below).
            model_info = model_unavailable_info(exc)
            # Off the loop: the classification reads settings.
            friendly = await run_on_unit_threads(partial(friendly_turn_error, exc, model_info=model_info))
            if friendly is not None:
                code, message = friendly
                logger.info(
                    "[responses] user-facing turn error: %s", exc,
                    extra={"request_id": corr},
                )
            else:
                code, message = GENERIC_TURN_ERROR_CODE, GENERIC_TURN_ERROR_MESSAGE
                # WARNING or above is the floor the deployed environments run
                # at, and this is the branch whose message tells the user
                # nothing — so the id has to survive that level or the
                # Reference they quote resolves to no line.
                logger.exception(
                    "[responses] turn failed",
                    extra=log_context(request_id=corr, conversation_id=conv_id),
                )
            if code == ZDR_RESTRICTED_CODE:
                # The saved list still offers the refused model; refresh it for the next turn.
                model_list_refresh.schedule_refresh_after_zdr_refusal(scope)
            # For an auth failure, tell the client which provider failed so it
            # offers the right action: "Reconnect" only for MindsHub (we can
            # re-provision the key in place), "Open Settings" for a BYOK key the
            # user owns. Without this the renderer would always say "Reconnect
            # MindsHub" — wrong for BYOK users.
            extra: dict = {}
            if code == AUTH_ERROR_CODE:
                # Resolving the provider must never break the error handler —
                # if it raises we just fall back to the generic auth message
                # (no reconnectable flag), so the stream still closes cleanly.
                try:
                    provider = _auth_failure_provider(
                        await run_on_unit_threads(get_user_settings), getattr(exc, "role", None)
                    )
                    # An unattributable failure keeps the generic auth copy with
                    # no provider fields, rather than naming a provider that may
                    # not be the one that failed.
                    if provider is not None:
                        reconnectable = provider == Provider.MINDS_CLOUD
                        message = auth_error_detail(provider.label, reconnectable)
                        extra = {"reconnectable": reconnectable, "provider_label": provider.label}
                except Exception:
                    logger.exception(
                        "[responses] could not resolve provider for auth error",
                        extra={"request_id": corr},
                    )
            elif code in MODEL_UNAVAILABLE_CODES:
                # The model was rejected (legacy 403 gate, or a 404 for a model
                # the provider can't serve): tell the client WHICH model so the
                # card can name it ("Sonnet isn't included in your plan",
                # "deepseek-v4-flash isn't a model on this provider"). Naming it
                # is the whole point for model_not_found — the id is usually one
                # the user typed or pasted, and seeing it is what makes the
                # mistake obvious (ENG-1358). No provider_label — the
                # ModelUnavailableCard doesn't render it, and
                # resolved_planning_provider would name the wrong provider when
                # the *coding* model was the one rejected.
                extra = {"model": model_info[1] if model_info else ""}
            elif code in RESET_AT_CODES:
                # When the free way forward comes back: the spent allowance
                # refills, or the free-Air fuse resets at the end of the UTC
                # day. The gate sends it on these denials and not on a
                # velocity one, so the card can offer waiting as a real
                # alternative to paying instead of only asking for money.
                _reset = gate_reset_at(exc)
                if _reset is not None:
                    extra = {"reset_at": _reset}
                # A spent plan window also says which one (ENG-4186), so the
                # card can tell a five-hour pause from a weekly one.
                if code == WINDOW_ALLOWANCE_EXHAUSTED_CODE:
                    _window = gate_window(exc)
                    if _window is not None:
                        extra["window"] = _window
                    if (_balance_use := gate_balance_use(exc)) is not None:
                        extra["balance_use"] = _balance_use
            elif code == MODEL_NOT_IN_TIER_CODE:
                # The tier that covers the model, so the card can offer that
                # upgrade beside adding credits.
                _tier = gate_required_tier(exc)
                if _tier is not None:
                    extra["required_tier"] = _tier
                # Balance use beyond the plan is off, so the card points at that setting.
                if (_balance_use := gate_balance_use(exc)) is not None:
                    extra["balance_use"] = _balance_use
            elif code == BUDGET_EXCEEDED_CODE:
                # Whose budget is spent and its period, so the card can name them.
                _budget = {
                    "budget_scope": gate_budget_scope(exc),
                    "budget_period": gate_budget_period(exc),
                    "budget_model": gate_budget_model(exc),
                }
                extra = {key: value for key, value in _budget.items() if value is not None}
            elif code == RATE_LIMITED_CODE:
                # Pass the server's own wait interval so the card can time-gate
                # its Retry (ENG-1537). An ungated Retry re-sends a large
                # context into the limiter that just refused it — the same
                # amplification this fix removed, only user-initiated. Absent
                # header → no gate, which is honest rather than invented.
                # Never break the handler — same rule the auth and overloaded
                # branches state below. Anything raised here skips the
                # response.failed frame AND buffer.close(), stranding the
                # client on keepalives with no error (ENG-1537 review round 3).
                try:
                    _after = retry_after_seconds(exc)
                    if _after is not None:
                        # `retry_at` is the absolute anchor the card gates on —
                        # the renderer has no trustworthy one of its own, since
                        # created_at is serialised offset-less and JS reads it
                        # as local time. `retry_after` rides along for
                        # non-desktop consumers; no cowork code reads it.
                        extra = {"retry_after": _after, "retry_at": retry_at_instant(_after)}
                except Exception:
                    logger.exception(
                        "[responses] could not resolve the retry hint",
                        extra={"request_id": corr},
                    )
            elif code == SERVER_BUSY_CODE:
                # No database connection freed in time. The same time-gated
                # Retry as rate_limited, with the pool's wait as the interval.
                retry_after = busy_retry_seconds()
                extra = {"retry_after": retry_after, "retry_at": retry_at_instant(retry_after)}
            elif code == PROVIDER_OVERLOADED_CODE:
                # Transient-incident timeout (ENG-673): give the card the failing
                # model AND the active provider, and flag whether the user is
                # already routed through MindsHub. reconnectable=True → on managed
                # (all upstreams down; just Retry); False → BYOK/direct, so the
                # card can nudge toward MindsHub's cross-provider failover. Never
                # break the handler — fall back to the bare message on any error.
                overloaded_info = provider_overloaded_info(exc)
                failed_model = overloaded_info[1] if overloaded_info else ""
                extra = {"model": failed_model}
                try:
                    s = await run_on_unit_threads(get_user_settings)
                    # The nudge keys on WHICH provider overloaded. anton passes the
                    # actual failing model (planning OR coding); map it back to its
                    # provider so a coding-model incident on a DIFFERENT provider
                    # than planning isn't mislabeled — e.g. planning=MindsHub +
                    # coding=BYOK overloads must NOT read as reconnectable=True and
                    # suppress the failover nudge (Sam's review). Falls back to
                    # planning when the model is unknown or both roles share a
                    # provider (then the two agree anyway).
                    if (
                        failed_model
                        and failed_model == s.resolved_coding_model
                        and failed_model != s.resolved_planning_model
                    ):
                        provider = s.resolved_coding_provider
                    else:
                        provider = s.resolved_planning_provider
                    extra["provider_label"] = provider.label
                    extra["reconnectable"] = provider == Provider.MINDS_CLOUD
                except Exception:
                    logger.exception(
                        "[responses] could not resolve provider for overload error",
                        extra={"request_id": corr},
                    )
            # Set after the branches above, each of which REPLACES `extra`
            # rather than adding to it — seeding it earlier would survive only
            # the unmapped path. Carried on every failure so the payload shape
            # stays uniform. Both branches tag their log line with the id, but
            # only the unmapped one does so above the deployed level floor:
            # the curated line is INFO and staging/prod run at WARNING, so a
            # curated failure's id can reach the log with nothing to match. The
            # client renders it on the generic card alone, so there is nothing
            # to quote for one anyway.
            extra["request_id"] = corr
            failed = response_failed_payload(message, code, **extra)
            # Append to collected_events BEFORE persisting — persist()
            # reads collected_events to build the assistant row, and this failure
            # event must land in it exactly as it did before this frame carried
            # an id; only the append/persist order relative to the SSE frame
            # below actually changed.
            collected_events.append(failed)

            async def fail(*, error: BaseException) -> None:
                """Repair the stored history when the turn's error asks for
                it, then save the answer and write its frame. One step under
                run_to_completion, so a Stop that lands during the repair
                waits for both and the turn still ends with its own error.
                `error` is passed in because Python unbinds `exc` when the
                except block ends."""
                if code in CONTENT_REPAIR_CODES:
                    # ENG-1992: the provider permanently rejected an image block in
                    # this conversation's stored history — repair the DATA once,
                    # here, rather than special-case every future replay. Never
                    # lets a repair failure mask the turn's real outcome; the
                    # terminal frame below goes out either way.
                    try:
                        async with conversation_writes(conv_id):
                            repaired = await run_db(
                                lambda session: ConversationService(session).repair_image_content(conv_id),
                                scope=scope,
                            )
                        # The class only: the provider filter would replace a
                        # line that carries the error itself, count included.
                        logger.warning(
                            "[responses] content validation error; "
                            "repaired %d message(s) with image content: error_type=%s",
                            len(repaired), type(error).__name__,
                            extra=log_context(request_id=corr, conversation_id=conv_id),
                        )
                    except Exception:
                        logger.exception(
                            "[responses] failed to repair the conversation after a content validation error",
                            extra=log_context(request_id=corr, conversation_id=conv_id),
                        )
                await end_turn("error", lambda message_id: response_failed_sse(
                    message, code, **extra, assistant_message_id=message_id,
                ))

            await run_to_completion(fail(error=exc))
        finally:
            await _seal_unterminated_buffer(buffer, lifecycle, conv_id, request_id=corr)

    @staticmethod
    def _sse_event_type(sse_string: str) -> str | None:
        """The frame's own `event:` line, e.g. "response.completed" — every
        frame in this codebase is built by `sse_frame`/this same f-string
        shape, always `event: {type}\\n` as the first line (streaming/sse.py).

        Never substring-search the full SSE text for a frame type: the JSON
        payload can carry untrusted model output (a delta chunk, an error
        message) that happens to contain a frame-type-looking string, which
        would otherwise make a plain delta frame match "response.completed"
        and get rewritten into one — persisting a partial turn early and
        mislabeling the real event to the client."""
        first_line = sse_string.strip().split("\n", 1)[0]
        prefix = "event: "
        return first_line[len(prefix):].strip() if first_line.startswith(prefix) else None

    @classmethod
    def _inject_created(
        cls,
        sse_string: str,
        conversation_id: UUID,
        harness_id: str | None,
        user_message_id: UUID | None = None,
        *,
        run_id: str | None = None,
    ) -> str:
        """Inject conversation_id + harness into the response.created event so
        the client learns the canonical id and which agent generated this.

        `user_message_id` is the persisted user Message's id, carried on the
        same frame. The client appends the user's row optimistically on send,
        so without this it holds a row with no id until a later refetch — and
        every consumer keyed on message id (turn delete, the step sidecar, the
        usage-notice anchor) silently degrades for the live turn. Omitted, not
        null, on a producer that persists no user row (the probe path).
        """
        if cls._sse_event_type(sse_string) != "response.created":
            return sse_string
        try:
            lines = sse_string.strip().split("\n")
            data_line = next(line for line in lines if line.startswith("data:"))
            payload = json.loads(data_line[5:])
            if "conversation_id" in payload and run_id is None:
                return sse_string
            payload.setdefault("conversation_id", str(conversation_id))
            if run_id is not None:
                payload["run_id"] = run_id
            if harness_id:
                payload["harness"] = harness_id
            if user_message_id is not None:
                payload["user_message_id"] = str(user_message_id)
            return f"event: response.created\ndata: {json.dumps(payload)}\n\n"
        except Exception:
            return sse_string

    @classmethod
    def _inject_completion_id(cls, sse_string: str, assistant_message_id: UUID | None) -> str:
        """Inject the persisted assistant message's id into a formatter-built
        response.completed frame, at the frame root (sibling to
        `type`/`response`, not nested inside `response.output`) — the client
        reads it from there the same way `_inject_created` places
        conversation_id/harness. Persistence for this turn must already have
        happened by the time this is called; a formatter never yields
        response.completed before its source is exhausted, so `event_sink`
        has already seen every delta and event this turn produced.

        A turn that persisted nothing (an early-return in save_assistant_turn)
        passes assistant_message_id=None and the field is simply omitted,
        same convention as response_failed_payload's optional fields."""
        if cls._sse_event_type(sse_string) != "response.completed":
            return sse_string
        try:
            lines = sse_string.strip().split("\n")
            data_line = next(line for line in lines if line.startswith("data:"))
            payload = json.loads(data_line[5:])
            if assistant_message_id is not None:
                payload["assistant_message_id"] = str(assistant_message_id)
            return f"event: response.completed\ndata: {json.dumps(payload)}\n\n"
        except Exception:
            return sse_string

    async def _collect(
        self,
        stream,
        conversation_id: UUID,
        model: str,
        original_content,
        web: fast_search.WebHandoff | None = None,
        *, observation: TurnObservation | None = None,
    ) -> Response:
        collected_text: list[str] = []
        # The turn's search results event first, as the streamed producers save it.
        collected_events: list[dict] = _web_lead_events(web)
        turn_rows: list[dict] = []
        # The answer's figure_sources event, which the response carries too.
        figure_sources: FigureSources | None = None
        # Send time captured before the turn
        sent_at = datetime.now(timezone.utc)

        def event_sink(event_type: str, data: dict) -> None:
            nonlocal figure_sources
            if event_type == "response.turn_history":
                # Id-checked even though we produced these ourselves: an
                # unreplayable id here is permanent for the conversation, and
                # the installed anton can be older than this server (ENG-2420).
                turn_rows[:] = reject_unreplayable_tool_rows(data.get("rows") or [])
                return
            collected_events.append(data)
            accumulate_answer_text(collected_text, event_type, data)
            if event_type == "response.figure_sources":
                figure_sources = FigureSources.model_validate(data)

        try:
            routers = await self._router_ids()
            async for frame in self._get_harness().formatter(
                stream, model, event_sink, routers=routers, **self._formatter_sources(web),
            ):
                if observation is not None:
                    frame = self._inject_created(frame, conversation_id, observation.context.harness,
                                                 run_id=observation.context.run_id)
                    observation.record(type_="sse", data={"sse": frame})
        except PoolTimeoutError:
            # No database connection freed in time: the app answers 503 with
            # the wait, not a turn failure.
            raise
        except Exception as exc:
            # Mirror the streaming path: a recognised failure (e.g. an
            # unsupported image) surfaces its curated message with a 400;
            # anything else stays a generic 500 so provider internals never
            # leak. (cowork PR #156.)
            # Minted here rather than up front like the streaming twin: this
            # path has no seal to feed, so a successful turn needs no id.
            corr = str(uuid4())
            # Off the loop: the classification reads settings.
            friendly = await run_on_unit_threads(partial(friendly_turn_error, exc))
            if friendly is not None:
                code, message = friendly
                logger.info(
                    "[responses] user-facing turn error: %s", exc,
                    extra={"request_id": corr},
                )
                if code == ZDR_RESTRICTED_CODE:
                    # The saved list still offers the refused model; refresh it for the next turn.
                    model_list_refresh.schedule_refresh_after_zdr_refusal(self.scope)
                if code in CONTENT_REPAIR_CODES:
                    # ENG-1992: see the streaming path's twin for the full
                    # rationale — repair the conversation's stored history
                    # once here rather than special-case every future replay.
                    try:
                        async with conversation_writes(conversation_id):
                            repaired = await run_db(
                                lambda session: ConversationService(session).repair_image_content(conversation_id),
                                scope=self.scope,
                            )
                        # The class only, as in the streaming twin.
                        logger.warning(
                            "[responses] content validation error; "
                            "repaired %d message(s) with image content: error_type=%s",
                            len(repaired), type(exc).__name__,
                            extra=log_context(request_id=corr, conversation_id=conversation_id),
                        )
                    except Exception:
                        logger.exception(
                            "[responses] failed to repair the conversation after a content validation error",
                            extra=log_context(request_id=corr, conversation_id=conversation_id),
                        )
                # The ladder already produced a code; carry it instead of dropping
                # it here. Same wire shape the streaming twin emits. The reset
                # instant, the plan fields and the budget fields ride along for
                # their own codes, as they do there.
                raise HTTPException(
                    status_code=400,
                    detail=response_failed_payload(
                        message, code, request_id=corr,
                        reset_at=gate_reset_at(exc) if code in RESET_AT_CODES else None,
                        window=gate_window(exc) if code == WINDOW_ALLOWANCE_EXHAUSTED_CODE else None,
                        required_tier=gate_required_tier(exc) if code == MODEL_NOT_IN_TIER_CODE else None,
                        balance_use=gate_balance_use(exc) if code in BALANCE_USE_CODES else None,
                        budget_scope=gate_budget_scope(exc) if code == BUDGET_EXCEEDED_CODE else None,
                        budget_period=gate_budget_period(exc) if code == BUDGET_EXCEEDED_CODE else None,
                        budget_model=gate_budget_model(exc) if code == BUDGET_EXCEEDED_CODE else None,
                    ),
                )
            logger.exception(
                "[responses] turn failed",
                extra=log_context(request_id=corr, conversation_id=conversation_id),
            )
            # Same shape as the 400 above: one body for every turn failure, so a
            # caller never has to branch on status to know how to read `detail`.
            raise HTTPException(
                status_code=500,
                detail=response_failed_payload(
                    GENERIC_TURN_ERROR_MESSAGE, GENERIC_TURN_ERROR_CODE, request_id=corr,
                ),
            )

        assistant_text = "".join(collected_text)
        harness_id = getattr(self._get_harness(), "id", None)

        # Persist the user message now — after the harness has read history for
        # this turn — so it isn't replayed into the turn as duplicate context.
        def save_turn(session: ScopedSession) -> UUID:
            service = ConversationService(session)
            user_message = service.save_user_message(
                conversation_id, original_content, created_at=sent_at, **_origin_kw(self.origin),
            )
            assistant_message = service.save_assistant_turn(
                conversation_id, assistant_text, collected_events,
                harness=harness_id, tool_rows=[
                    *_web_rows(web.agent_search if web else None, assistant_text, turn_rows), *turn_rows,
                ],
            )
            return _turn_anchor_id(user_message, assistant_message)

        async with conversation_writes(conversation_id):
            anchor_id = await run_db(save_turn, scope=self.scope)

        # Same status and reason as the streamed response.completed.
        final = next(
            (e.get("response") for e in reversed(collected_events) if e.get("type") == "response.completed"),
            None,
        ) or {}
        return Response(
            status=final.get("status") or ResponseStatus.completed,
            incomplete_details=final.get("incomplete_details"),
            model=model,
            output=[self._build_output(str(anchor_id), assistant_text, figure_sources=figure_sources)],
        )

    def _build_harness_input(
        self, request: ResponsesRequest, *, session: ScopedSession, remote_docs: bool = False,
    ) -> list[dict]:
        blocks: list[dict] = []

        # Resolve attachment_ids to image/file blocks. Each image is labeled
        # `[image n]`, n counting images only in attachment_ids order, the
        # numbering the app's composer puts in the text (ENG-5498).
        images = 0
        if request.attachment_ids:
            file_svc = FileService(session)
            for aid in request.attachment_ids:
                try:
                    stored = file_svc.get_file_content(UUID(aid))
                except PoolTimeoutError:
                    # A full pool is not a missing attachment: dropping it would
                    # run the turn without the file the user sent.
                    raise
                except Exception:
                    continue
                if stored.content_type and stored.content_type.startswith("image/"):
                    images += 1
                    blocks.append(attached_image_label(images, stored.filename, aid))
                    blocks.append(self._image_block(stored.path, stored.content_type))
                else:
                    blocks.append({"type": "file", "path": str(stored.path), "filename": stored.filename})

        # The doc open beside the chat goes ahead of what the person typed, as
        # data the agent reads ("this section" = their selection), not as part
        # of their message: it is never saved with the user turn. Both blocks
        # tell the agent to use the doc tools, so a remote turn carries them
        # only when its pod gets those tools (remote_docs).
        if _turn_has_doc(request, remote_docs=remote_docs):
            if request.doc_context is not None:
                blocks.append({"type": "text", "text": doc_context_block(request.doc_context.model_dump(exclude_none=True))})
            if request.output == "doc":
                blocks.append({"type": "text", "text": DOC_OUTPUT_NOTE})

        if self.schedule_timezone is not None:
            blocks.append({
                "type": "text",
                "text": run_clock_block(self.schedule_timezone, datetime.now(timezone.utc)),
            })

        # Extract text input
        if isinstance(request.input, str):
            blocks.append({"type": "text", "text": request.input})
        elif isinstance(request.input, list):
            for msg in reversed(request.input):
                if msg.role == Role.user and msg.content:
                    if isinstance(msg.content, str):
                        blocks.append({"type": "text", "text": msg.content})
                    elif isinstance(msg.content, list):
                        for item in msg.content:
                            if isinstance(item, Content):
                                if item.type == ContentType.text and item.text:
                                    blocks.append({"type": "text", "text": item.text})
                                elif item.type == ContentType.file and item.file_id:
                                    try:
                                        stored = FileService(session).get_file_content(UUID(item.file_id))
                                    except ValueError:
                                        raise HTTPException(status_code=404, detail=f"File {item.file_id!r} not found")
                                    if stored.content_type and stored.content_type.startswith("image/"):
                                        images += 1
                                        blocks.append(attached_image_label(images, stored.filename, item.file_id))
                                        blocks.append(self._image_block(stored.path, stored.content_type))
                                    else:
                                        blocks.append({"type": "file", "path": str(stored.path), "filename": stored.filename})
                    break

        return blocks or [{"type": "text", "text": ""}]

    def _relink_attachments(
        self, client_session_id: str, conversation, *, session: ScopedSession,
    ) -> None:
        """Repoint attachments uploaded against a client-side session id to
        the conversation that actually got created, so the Task Uploads
        rail (which queries by the live conversation id) still finds them."""
        from cowork.services.files import attachment_purpose

        moved = FileService(session).relink_purpose(
            attachment_purpose(client_session_id),
            attachment_purpose(str(conversation.id)),
        )
        if moved:
            logger.info(
                "[responses] relinked %d attachment(s) from client session %r to conversation %s",
                moved, client_session_id, conversation.id,
            )

    def _resolve_project_id(self, request: ResponsesRequest, *, session: ScopedSession) -> UUID:
        """Project for a conversation being CREATED this turn.

        Only called on the creation paths: an existing conversation already
        pins its project via conversation.project_id, and the client-held
        name it echoes can be stale after a project rename — resolving it
        eagerly used to 404 every later turn of the task (ENG-1028).
        """
        service = ProjectService(session)
        if request.project_id is not None:
            # An id outside the caller's scope answers like one that never
            # existed. create_conversation anchors the parent too, but its
            # ValueError would surface as a 500.
            try:
                return service.get_project(request.project_id).id
            except ProjectNotFoundError as exc:
                raise HTTPException(status_code=404, detail=f"Project not found: {request.project_id}") from exc
        if request.project:
            try:
                # Provisions the org's default when the name is `general` — a fresh
                # org may not have its row yet on the turn that first names it.
                return service.get_or_provision_by_name(request.project).id
            except ValueError as exc:
                raise HTTPException(status_code=404, detail=f"Project not found: {request.project}") from exc
        # Bootstrap site: a turn can be the org's first request, and each org has
        # its OWN default row — the fixed constant resolves to None in org mode.
        return service.default_project_id()

    @staticmethod
    def _image_block(filepath: Path, media_type: str) -> dict:
        data = filepath.read_bytes()
        return {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": media_type,
                "data": base64.standard_b64encode(data).decode("ascii"),
            },
        }

    @staticmethod
    def _extract_original_content(request: ResponsesRequest) -> str | list:
        if isinstance(request.input, str):
            return request.input
        if isinstance(request.input, list):
            for msg in reversed(request.input):
                if msg.role == Role.user and msg.content:
                    if isinstance(msg.content, str):
                        return msg.content
                    if isinstance(msg.content, list):
                        return [item.model_dump() if isinstance(item, Content) else item for item in msg.content]
        return ""

    @staticmethod
    def _build_output(item_id: str, text: str, *, figure_sources: FigureSources | None = None) -> ResponseOutput:
        return ResponseOutput(
            id=item_id,
            status=ResponseStatus.completed,
            content=[ResponseOutputContent(text=text)],
            figure_sources=figure_sources,
        )


async def stage_remote_workspace(*, conv_id: UUID, scope: TenantScope) -> StagedWorkspace | None:
    """Stage what a remote turn's pod reads from the shared mount
    (ResponsesHandler._stage_remote_workspace_files), in a unit on the file
    store's threads (run_efs_unit), before the pod runs. The browser and the
    channel producers both stage here. Staging stuck on a slow file store
    holds a file store slot from the caller's share, and file units together
    hold at most EFS_UNIT_SLOTS of the database unit slots, so database units
    keep the rest.

    Then it copies the project's files into the conversation's project-files
    folder (stage_project_files) on the file store's threads with no database
    session held, since a first copy can take seconds. The copy first takes
    one of the event loop's copy slots (run_efs_copy), so copies never hold
    every file store slot. The walk and the copying stop at the time budget
    (TurnQueueSettings.project_files_copy_seconds); removing stale copies and
    saving the copy's record run after it. It logs one
    ``project_files_staged`` line per turn, worded by the copy's outcome. A
    project whose folder is outside the organization's projects store copies
    nothing, and its turn runs (ProjectFilesOutcome.SKIPPED).

    Once the copy ends, cancelled or not, it reads the conversation's row
    again, and that check and its removal run to their end even when the turn
    is cancelled meanwhile. A conversation deleted since the staging unit
    read it gets its folder and the copy's record removed, and one moved to
    another project gets its copy removed from the project it left
    (_remove_copy_if_conversation_gone); the line then says
    CONVERSATION_GONE.

    A full pool or a busy file store is not a missing file: PoolTimeoutError
    and FilesystemBusy propagate, so the turn is refused rather than run
    without what the user sent. Staging itself degrades on its own, so any
    other failure is the unit's own connect or commit, or a conversation
    that can't be read. Once the project's folder is known, that is logged
    and the copy still runs. When it is not known, the copy an earlier turn
    left can't be checked or emptied, so the error propagates and the turn is
    refused, as it is when the copy is refused (ProjectFilesRefused).
    """
    from cowork.services.project_file_copy import (
        OUTCOME_LOG_MESSAGES,
        ProjectFilesOutcome,
        ProjectFilesRefused,
        stage_project_files,
    )

    resolved: list[StagedWorkspace | None] = []

    def staging(session: ScopedSession) -> None:
        # Kept outside the unit, so a commit that fails after staging ran
        # still leaves the copy its project's folder.
        resolved.append(ResponsesHandler._stage_remote_workspace_files(session, conv_id))

    try:
        await run_efs_unit(staging, scope=scope)
    except (PoolTimeoutError, FilesystemBusy):
        raise
    except Exception:
        logger.exception(
            "[responses] failed to stage workspace files", extra=log_context(conversation_id=conv_id),
        )
        if not resolved:
            raise
    workspace = resolved[0]
    if workspace is None:
        return None
    project_path = workspace.path
    try:
        staged = await run_efs_copy(partial(stage_project_files, project_path, conv_id, scope=scope), scope=scope)
    except asyncio.CancelledError:
        # A conversation delete cancels its turn (registry.discard), and a
        # copy that started runs to its end first (run_efs_copy), so it may
        # have made the deleted conversation's folder again.
        await run_to_completion(_remove_copy_if_conversation_gone(project_path, conv_id, scope=scope))
        raise
    if (
        # A cancel while the removal waits for its file store slot would
        # otherwise leave the copy for good (run_efs).
        await run_to_completion(_remove_copy_if_conversation_gone(project_path, conv_id, scope=scope))
        # A refused copy still refuses the turn, below.
        and staged.outcome is not ProjectFilesOutcome.REFUSED
    ):
        # What this turn wrote stays its cost; none of it is kept.
        staged = staged._replace(outcome=ProjectFilesOutcome.CONVERSATION_GONE, files=0, bytes=0)
    # WARNING, not INFO: the hosted LOG_LEVEL is WARNING, and this line is
    # the per-turn cost of the copy. Fields, not template values: the log
    # formatter drops those.
    logger.warning(
        OUTCOME_LOG_MESSAGES[staged.outcome],
        extra={
            "event": "project_files_staged",
            "outcome": staged.outcome.value,
            "files": staged.files,
            "bytes": staged.bytes,
            "copied": staged.copied,
            "copied_bytes": staged.copied_bytes,
            "not_copied": staged.not_copied,
            "duration_ms": staged.elapsed_ms,
            **({"refusal": staged.refusal.value} if staged.refusal is not None else {}),
            **log_context(conversation_id=conv_id),
        },
    )
    if staged.outcome is ProjectFilesOutcome.REFUSED:
        raise ProjectFilesRefused(conv_id, staged.refusal)
    return None if staged.outcome is ProjectFilesOutcome.SKIPPED else workspace


@dataclass(frozen=True)
class _ConversationAfterCopy:
    """A conversation's row as its staging reads it again once the copy of
    its project's files ends."""

    exists: bool
    #: The folder of the project it is in now; None when it is in none.
    project_path: str | None


async def _remove_copy_if_conversation_gone(project_path: str, conv_id: UUID, *, scope: TenantScope) -> bool:
    """Remove the copy a turn just made of the project's files at
    ``project_path`` when its conversation is no longer in that project once
    the copy ends, and say whether it did.

    A delete or a move that lands after the staging unit read the
    conversation and before the copy opened its folder removes what is there
    then, and the copy makes the folder, its copies and its record again. A
    conversation deleted since then gets its folder and the copy's record
    removed (remove_deleted_conversations_copy). One moved to another project
    gets its copy removed from the project it left (remove_project_files_copy),
    since the turn's pod mounts the new project's folder, which the turn's
    inputs read after staging (ResponsesHandler._read_remote_turn_inputs). A
    project renamed since then took the copy with its folder, so nothing is
    found to remove.

    The removal waits for its file store slot as long as it takes
    (``run_efs`` with no deadline): nothing else removes them. A read or a
    removal that fails, a busy pool's included, is logged and answers False,
    and the turn goes on, as it does when staging's own unit fails."""
    from cowork.services.project_file_copy import remove_deleted_conversations_copy, remove_project_files_copy

    def read_row(session: ScopedSession) -> _ConversationAfterCopy:
        conversation = ConversationService(session)._owned(conv_id)
        if conversation is None:
            return _ConversationAfterCopy(exists=False, project_path=None)
        project = conversation.project
        return _ConversationAfterCopy(exists=True, project_path=None if project is None else project.path)

    try:
        row = await run_db(read_row, scope=scope)
        if row.exists:
            if row.project_path == project_path:
                return False
            return await run_efs(
                partial(remove_project_files_copy, project_path, conv_id, scope=scope), scope=scope, deadline=False,
            )
        await run_efs(
            partial(remove_deleted_conversations_copy, project_path, conv_id, scope=scope),
            scope=scope, deadline=False,
        )
    except Exception:
        logger.warning(
            "[responses] could not check a conversation is still there after its project files copy",
            exc_info=True,
            extra={"event": "project_files_gone_check_failed", **log_context(conversation_id=conv_id)},
        )
        return False
    return True


async def save_turn_memory(
    *,
    conv_id: UUID,
    entries: list,
    dispatch_project_id: str | None,
    principal: Principal | None,
    scope: TenantScope,
    request_id: str | None,
    forget: bool = False,
) -> None:
    """Apply what a remote turn's pod asked to remember, in a unit on the
    file store's threads (run_efs_unit), as it arrives: the memory store
    lives on the file store. The browser and the channel producers both save
    memory here. The dispatch project ID pins the shared store for this
    pod even if its conversation moves. With ``forget`` the entries are the saved entries the pod
    asked to remove (_persist_turn_memory_forget). Both producers await this
    before they read the next reply, so a removal and a write apply in the
    order the pod sent them: anton sends memory_forget before memory
    (anton/cloud_turn/contract.py), so a removal never takes a line the turn
    saves again.
    A save that wrote starts compaction of the tiers it wrote to,
    when COWORK_TURN_MEMORY_COMPACTION_ENABLED is on.

    Never fails the turn: a lost memory is recoverable, a lost reply isn't.
    A pool that frees no connection, or a file store that frees no slot,
    within POOL_TIMEOUT drops the entries with a WARNING, and any other
    failure with an ERROR.
    """
    if not entries:
        return
    persist = ResponsesHandler._persist_turn_memory_forget if forget else ResponsesHandler._persist_turn_memory
    try:
        written = await run_efs_unit(
            partial(
                persist,
                conv_id=conv_id, entries=entries, principal=principal, dispatch_project_id=dispatch_project_id,
            ),
            scope=scope,
        )
    except (PoolTimeoutError, FilesystemBusy):
        logger.warning(
            "[responses] no database connection or file store slot freed in time to apply a turn's memory",
            extra=log_context(request_id=request_id, conversation_id=conv_id),
        )
        return
    except Exception:
        logger.exception(
            "[responses] failed to apply memory",
            extra=log_context(request_id=request_id, conversation_id=conv_id),
        )
        return
    if written is not None and TurnQueueSettings().memory_compaction_enabled:
        start_compaction(
            scope=scope,
            principal=principal,
            turn_correlation_id=request_id or str(uuid4()),
            project_id=written.project_id,
            personal_entries=written.personal,
            project_entries=written.project,
        )


async def save_turn_compaction(
    *,
    conv_id: UUID,
    data: dict,
    seed_info: dict | None,
    scope: TenantScope,
    request_id: str | None,
) -> None:
    """Save the summary a remote turn's pod folded earlier history into, in a
    unit, as it arrives: the cutoff names a message from an earlier turn, so
    it stays correct even if this turn goes on to fail. The browser and the
    channel producers both save compaction here.

    Never fails the turn: without the summary the next turn replays in full.
    A pool that frees no connection within POOL_TIMEOUT drops it with a
    WARNING, and any other failure with an ERROR.
    """
    try:
        await run_db(
            partial(
                ResponsesHandler._persist_remote_compaction,
                conv_id=conv_id, data=data, seed_info=seed_info,
            ),
            scope=scope,
        )
    except PoolTimeoutError:
        logger.warning(
            "[responses] no database connection freed in time to save a turn's compaction",
            extra=log_context(request_id=request_id, conversation_id=conv_id),
        )
    except Exception:
        logger.exception(
            "[responses] failed to persist history compaction",
            extra=log_context(request_id=request_id, conversation_id=conv_id),
        )
