"""The route gate on MindsHub: Jev (TypeSafe, served via MindsHub's
``/v1/decisions``) decides whether a turn is answered by the fast direct path
or delegated to the agent.

Jev only decides. The direct answer is written by the user's own model
(`direct_answer`), which can still hand the turn to the agent, so the question
leans direct. Its wording and the default threshold were chosen with
``scripts/eval_jev_route`` (results in that folder): rerun it before changing
either.

Jev also decides where a message sent while a turn runs goes
(`ADDON_ROUTE_QUESTION`, `decide_addon`): into that turn, or the queue.

Every failure, a refusal, a bad response, a timeout, a network error, comes
back as an `error` on the decision, never raised. Jev bills like any MindsHub
model, so a refusal (a spent allowance, a restriction on the organization) is
an ordinary failure: the caller falls back to the LLM gate, or to the agent
when Jev ran out the gate's time (`falls_back_to_llm_gate`).
"""
from __future__ import annotations

import asyncio
import json
import math
import socket
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit

import httpx

if TYPE_CHECKING:
    from cowork.factory.anton_events import AntonTurnObserver

_ANSWER_DIRECTLY = "answer_directly"
_VALID_CHOICES = frozenset({_ANSWER_DIRECTLY, "needs_agent"})

# Describes the direct path as built: one call to the user's model that sees
# the conversation's visible text, knows its deployment's identity, can search
# the web, and can delegate. Tool markers are the format `_condense_content`
# writes; Jev is told that omitted output is invisible to the fast responder,
# which is what keeps a follow-up about tool-only numbers on the agent.
ROUTE_QUESTION: dict[str, Any] = {
    "type": "choice",
    "instructions": (
        "Decide who should write the assistant's next reply to the latest user "
        "message. The fast responder is one chat model call that sees the visible "
        "text of this conversation, knows which product, model and provider it is, "
        "and can run a web search; it cannot use the user's data, files, accounts "
        "or code. A line '[ran tool: X]' means the agent did work with tool X; "
        "'[tool output omitted]' means that output is NOT visible to the fast "
        "responder. 'context', when present, names the user's connected connectors, "
        "the files in their project and the start of the project's instructions; the "
        "fast responder cannot open any of them, and they matter only when the latest "
        "message is about them. Choose answer_directly when the fast responder can "
        "write a good reply; otherwise choose needs_agent."
    ),
    "criteria": {
        "answer_directly": (
            "Greetings, thanks and small talk; general knowledge and explanations; "
            "restating, summarizing, rephrasing or translating what the assistant "
            "already wrote in its visible replies, including numbers it stated; "
            "simple reasoning over values stated in visible text; current events, "
            "prices, weather or other public facts one web search can answer; "
            "questions about the assistant's own model, provider or maker, or about "
            "the product's features, installation, updates or pricing."
        ),
        "needs_agent": (
            "The reply needs a value that is not in the visible text, for example "
            "one only in omitted tool output, a file, a dashboard or the user's "
            "data; new or changed analysis, charts, dashboards, files or code; "
            "querying, refreshing or exporting the user's data; questions about "
            "this user's own connections, files or account; research that needs "
            "many searches or a multi-step plan; any request to change, send, "
            "confirm or approve something, and any reply to a question the "
            "assistant asked earlier in the conversation."
        ),
    },
}

# Asked in the same call: whether the reply needs a web search. The direct
# answer waits for its first text far longer when it does (the search runs on
# the gateway before any text), so a slow wrong route costs less when it does
# not. Never decides the route.
_SEARCH = "search_web"
_SEARCH_CHOICES = frozenset({_SEARCH, "no_search"})
SEARCH_QUESTION: dict[str, Any] = {
    "type": "choice",
    "instructions": (
        "Decide whether a good reply to the latest user message needs a web "
        "search for current or public facts that are not in the conversation."
    ),
    "criteria": {
        _SEARCH: (
            "Current events, news, prices, weather, schedules, recent releases, or "
            "any public fact that may have changed or that a careful answer would check."
        ),
        "no_search": (
            "Greetings and small talk; restating or reasoning over what the "
            "conversation already says; stable general knowledge; questions about "
            "the product or the assistant itself; anything the agent must do."
        ),
    },
}

# Asked when the person sends a message while a turn is still running
# (POST /responses/addon): fold it into that turn, or keep it as the next one.
# Queueing is today's behaviour, so the question leans that way: only a clear
# correction or refinement of the running task is added.
_ADD_TO_CURRENT = "add_to_current_task"
_ADDON_CHOICES = frozenset({_ADD_TO_CURRENT, "queue_as_next_task"})
ADDON_ROUTE_QUESTION: dict[str, Any] = {
    "type": "choice",
    "instructions": (
        "The assistant is in the middle of a task when the user sends a new "
        "message. Decide whether the message belongs to the running task, so the "
        "assistant should take it into account before it finishes, or is a request "
        "to handle after the task is done. Each recent_progress line is a step of "
        "the running task: '[done] what it did (tool)' finished, '[in progress] what "
        "it is doing (tool)' is running now. A correction can still change steps in "
        "progress and steps not started yet. Earlier messages the user added to the "
        "task are listed too."
    ),
    "criteria": {
        _ADD_TO_CURRENT: (
            "The message corrects, narrows or adds detail to the running task: use "
            "a different source, table, period or filter; also include or skip "
            "something; change the format, length or style of the result; fix a "
            "wrong assumption; answer something the running task needs; or follow "
            "up on a message already added to it."
        ),
        "queue_as_next_task": (
            "The message is a new, separate request; a question unrelated to the "
            "running task; or something that needs the running task's result first, "
            "such as sending, sharing, emailing, publishing or building on what the "
            "task is producing."
        ),
    },
}


# Separates the gate's Jev traces from user turns in Langfuse; the same tag
# the LLM gate's calls carry, since this is that gate.
JEV_ROUTE_TAG = "cowork-gate"


@dataclass(frozen=True)
class JevTarget:
    """Where to ask: the decision endpoint's full URL and its key.

    Full, not a base URL: hosts serve the same body at different paths
    (MindsHub ``/v1/decisions``, TypeSafe ``/v1/systemone``)."""

    url: str
    # Kept out of repr: a target that reaches a log line or a traceback must
    # not carry the key (often one minted for the decision, ENG-4194).
    api_key: str = field(repr=False)
    # MindsHub's own endpoint: only it reads the Langfuse trace headers, and
    # they carry user, organization and conversation ids, so an organization's
    # own decision endpoint never receives them.
    mindshub_gateway: bool = False

    @classmethod
    def mindshub(cls, base_url: str, api_key: str) -> "JevTarget":
        """MindsHub's endpoint under its inference base URL (incl. /v1)."""
        return cls(url=f"{base_url.rstrip('/')}/decisions", api_key=api_key, mindshub_gateway=True)


@dataclass(frozen=True)
class JevRoute:
    """One decision. Content-free: a verdict, numbers and an error class."""

    direct: bool = False
    p_direct: float | None = None
    # Whether Jev expects the reply to need a web search. True when it did not
    # say, so the direct answer keeps its longer wait.
    needs_search: bool = True
    ms: int = 0
    model: str = ""
    # Empty on a usable answer; otherwise why Jev could not decide.
    error: str = ""

    @property
    def falls_back_to_llm_gate(self) -> bool:
        """Whether a failed decision should ask the LLM gate instead. Every
        failure does, except a timeout: that one already spent the gate's
        time budget, so the turn goes straight to the agent."""
        return bool(self.error) and self.error != "timeout"


GateMode = Literal["own", "jev", "off", "llm"]


def own_decision_target(settings) -> "JevTarget | None":
    """The organization's own decision model, when both its URL and key are set."""
    key = settings.decision_model_api_key
    key = key.get_secret_value() if key is not None else ""
    url = (settings.decision_model_url or "").strip()
    return JevTarget(url=url, api_key=key) if key and url else None


def decision_model_for(settings, queue_settings=None) -> str:
    """The decisions model this caller's decisions ask: the one chosen in
    Settings (``decision_model``), else the deployment's default
    (``jev_route_model``, Jev).

    With the organization's own decision model ("own") the choice is the model
    name its endpoint expects, taken as typed. On MindsHub the choice must be
    one of the decisions models MindsHub last listed and the caller may use
    (``minds_decision_model_enabled``, from /v1/models' ``kind: "decision"``
    rows): one it doesn't list, or locks, falls back to the default, and so
    does any choice before a listing was stored (such as a name typed for an
    own model since removed). Every decision reads it: the chat route gate,
    the add-on route, the browser, the quick-edit bar and voice."""
    if queue_settings is None:
        from cowork.common.settings.app_settings import TurnQueueSettings

        queue_settings = TurnQueueSettings()
    default = queue_settings.jev_route_model
    chosen = (getattr(settings, "decision_model", "") or "").strip()
    if not chosen:
        return default
    if gate_mode(settings) == "own":
        return chosen
    listed = settings._minds_decision_enabled_map() if hasattr(settings, "_minds_decision_enabled_map") else {}
    return chosen if listed.get(chosen) is True else default


def is_web_address(*, url: str) -> bool:
    """An http(s) URL with a host and no user: what a decision model's
    endpoint must be, as anton's ``DecisionsTarget`` takes it. Settings checks
    a saved or tested URL with it, and `decisions_model` a stored one."""
    try:
        parts = urlsplit(url)
    except ValueError:  # an unclosed IPv6 bracket, say
        return False
    return parts.scheme in ("http", "https") and bool(parts.hostname) and "@" not in parts.netloc


def gate_mode(settings) -> GateMode:
    """Which gate decides a turn, from settings alone. One source for the turn
    handler and for the settings response, so the UI shows what turns do.

    - "own": the organization's own decision model, for any provider.
      Configuring it is the opt-in, so the Jev opt-out does not apply.
    - "jev": Jev on MindsHub, for turns that answer on MindsHub.
    - "off": the organization turned Jev on MindsHub off and has no decision
      model of its own: MindsHub turns run the agent.
    - "llm": the LLM gate, for turns that answer on other providers.

    A decision MindsHub refuses (an organization it does not serve Jev to)
    needs no mode of its own: the turn falls back to the LLM gate.
    """
    if own_decision_target(settings) is not None:
        return "own"
    return _mode_without_own_model(settings=settings)


def _mode_without_own_model(*, settings) -> Literal["jev", "off", "llm"]:
    """`gate_mode` for settings with no decision model of the organization's own."""
    from cowork.common.settings.user_settings import Provider

    if settings.resolved_planning_provider is not Provider.MINDS_CLOUD:
        return "llm"
    return "jev" if settings.jev_decisions_enabled else "off"


DecisionsModel = Literal["mindshub", "own"]


def decisions_model(settings, *, zdr_on: bool = False) -> "DecisionsModel | None":
    """What picks the shared browser's steps: the organization's own decision
    model ("own"), Jev on MindsHub for an LLM on MindsHub that the
    organization didn't turn Jev off for ("mindshub"), or None. The same
    precedence as `gate_mode`, except that "own" needs a URL the browser
    takes (`is_web_address`: one stored before Settings checked it may not
    be) and this deployment's browser to reach that model
    (`browser.own_model_reaches_browser`): where it can't, the browser never
    asks it, so this answers what the browser asks instead. Without one every
    browser step goes back to the LLM, which is too slow to offer, so the
    browser is off (`decisions_available`). Under ZDR (*zdr_on*) MindsHub refuses
    Jev, so only the organization's own model counts."""
    from cowork.services.browser import own_model_reaches_browser

    target = own_decision_target(settings)
    if target is not None and is_web_address(url=target.url) and own_model_reaches_browser():
        return "own"
    if zdr_on:
        return None
    return "mindshub" if _mode_without_own_model(settings=settings) == "jev" else None


def decisions_available(settings, *, zdr_on: bool = False) -> bool:
    """Whether the shared browser may run: it needs a decisions model."""
    return decisions_model(settings, zdr_on=zdr_on) is not None


def browser_needs_zdr(settings) -> bool:
    """Whether the browser's decisions model hangs on ZDR: it would be Jev on MindsHub."""
    return decisions_model(settings) == "mindshub"


async def probe(target: JevTarget, *, model: str, timeout_seconds: float) -> JevRoute:
    """One minimal route decision, to check a decision endpoint answers
    before the organization relies on it (Settings' test). Never raises; the
    result's `error` is empty when the endpoint answered a usable decision."""
    return await decide(
        target=target, messages=[{"role": "user", "content": "Hello"}], model=model,
        timeout_seconds=timeout_seconds, min_p_direct=0.5,
    )


def _elapsed_ms(started: float) -> int:
    return round((time.monotonic() - started) * 1000)


def route_state(messages: list[dict], context: str = "") -> dict:
    """The gate's text history as Jev state, the latest message apart, and
    the turn's context note (`response_routing.context_note`) when it has one."""
    state = {"latest_user_message": messages[-1]["content"], "earlier_conversation": messages[:-1]}
    if context:
        state["context"] = context
    return state


def _trace_headers() -> dict[str, str]:
    """Langfuse headers attributing the decision to the turn it routes.

    Without them the gateway stamps the call ``origin:direct-api``: from its
    side a call on the user's key is indistinguishable from that user calling
    Jev directly. The call runs under the gate's anton TraceContext
    (`ResponsesHandler._route_request`), so this reads it rather than
    re-deriving the turn's identity.

    Deliberately narrower than anton's own header builder, which serves LLM
    calls: ``turn_id`` is never sent — the gateway renames any trace carrying
    harness + turn_id to ``{harness}:turn-N``, which would count every decision
    as a user turn. No ``Langfuse-Session-Id`` either: the customer's Traces
    *Sessions* view marks a conversation failed when any row in it fails, and a
    refused decision is one the turn recovers from by delegating. The
    conversation rides in the metadata instead, and ``correlation_id`` joins
    the decision to the rest of the turn.
    """
    from anton.core.llm.tracing import get_trace_context, surface_tag

    ctx = get_trace_context()
    if ctx is None:
        return {}
    headers: dict[str, str] = {}
    tags = [ctx.harness, surface_tag(ctx.surface) if ctx.surface else None, JEV_ROUTE_TAG]
    headers["Langfuse-Tags"] = ",".join(t for t in tags if t)
    metadata: dict[str, object] = dict(ctx.metadata or {})
    metadata.pop("turn_id", None)
    if ctx.harness:
        # What makes the gateway stamp origin:harness rather than direct-api.
        metadata["harness"] = ctx.harness
    if ctx.surface:
        metadata["surface"] = ctx.surface
    if ctx.session_id:
        metadata["conversation_id"] = ctx.session_id
    headers["Langfuse-Metadata"] = json.dumps(metadata)
    return headers


# One client per event loop keeps the connection to the decision endpoint open
# across turns: a client per call paid a TCP and TLS handshake inside the
# gate's budget on every turn. An httpx client is bound to the loop it first
# ran on, so a loop change (tests run one per test) gets a fresh client.
# Timeouts are per request, from the caller's budget.
_client: tuple[asyncio.AbstractEventLoop, httpx.AsyncClient] | None = None


def _http_client() -> httpx.AsyncClient:
    global _client
    loop = asyncio.get_running_loop()
    if _client is None or _client[0] is not loop or _client[1].is_closed:
        _client = (loop, httpx.AsyncClient())
    return _client[1]


# Replaced in tests.
_RESOLVER: Callable[..., list[tuple]] = socket.getaddrinfo
_PINNED_TRANSPORT: httpx.AsyncBaseTransport | None = None


class _EndpointRefused(Exception):
    """An organization's own decision endpoint this server will not dial."""


def _hosted() -> bool:
    from cowork.common.settings.app_settings import get_app_settings

    return get_app_settings().tenancy_mode == "org"


async def _post_pinned(target: "JevTarget", *, headers: dict, payload: dict, timeout_seconds: float) -> httpx.Response:
    """Post to an organization's own endpoint from the hosted server, at an
    address vetted as public (the connectors' pattern, `connectors.egress`).

    An organization admin sets the URL, so without this the server would post
    to any internal address it can reach, every turn. https only, resolved
    once, and the vetted address dialed as a literal, with the hostname kept on
    ``Host`` and SNI so the certificate is still checked against it. A client
    of its own per call: a shared pool keys connections by address, and two
    hostnames behind one address would share a connection whose certificate
    was checked for only one of them. trust_env stays off, since a proxy
    would tunnel to the pinned address and defeat the pin.
    """
    from cowork.services.connectors.egress import (
        EgressHostNotPublic,
        EgressHostUnresolved,
        ascii_host,
        connection_attempts,
        vetted_public_addresses,
    )

    url = httpx.URL(target.url)
    if url.scheme != "https" or not url.host:
        raise _EndpointRefused("not https")
    try:
        addresses = await asyncio.to_thread(vetted_public_addresses, ascii_host(url), _RESOLVER)
    except (EgressHostUnresolved, EgressHostNotPublic) as exc:
        raise _EndpointRefused("not public") from exc
    headers = {**headers, "Host": url.netloc.decode("ascii")}
    extensions = {"sni_hostname": ascii_host(url)}
    attempts = connection_attempts(addresses, total_seconds=timeout_seconds, fallback_seconds=1.0)
    async with httpx.AsyncClient(follow_redirects=False, trust_env=False, transport=_PINNED_TRANSPORT) as client:
        for index, (address, connect_seconds) in enumerate(attempts):
            try:
                return await client.post(
                    url.copy_with(host=str(address)),
                    headers=headers,
                    json=payload,
                    extensions=extensions,
                    timeout=httpx.Timeout(timeout_seconds, connect=connect_seconds),
                )
            except (httpx.ConnectError, httpx.ConnectTimeout):
                # Only a failed connect moves on: the key is sent after it.
                if index == len(attempts) - 1:
                    raise
    raise AssertionError("unreachable")  # connection_attempts never returns []


async def close_client() -> None:
    """Close the shared client during shutdown. Idempotent."""
    global _client
    if _client is None:
        return
    loop, client = _client
    _client = None
    if loop is asyncio.get_running_loop():
        await client.aclose()


def _probability(answer: dict, choice: str) -> float:
    """The probability Jev gives `choice`, validated."""
    value = (answer.get("probabilities") or {}).get(choice)
    if value is None:
        raise ValueError(f"no probability for {choice}")
    # bool is an int subclass; a JSON true must not pass as probability 1.
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"probability is not a finite number: {value!r}")
    if not 0 <= value <= 1:
        raise ValueError(f"probability out of range: {value!r}")
    return float(value)


def _needs_search(body: dict) -> bool:
    """Jev's answer to the search question; True when it is missing or
    malformed, which only costs the direct answer a longer wait."""
    try:
        answer = body["answers"]["search"]
        if answer["choice"] not in _SEARCH_CHOICES:
            return True
        return _probability(answer, _SEARCH) >= 0.5
    except Exception:
        return True


class _Failed(Exception):
    """A decision call that got no usable response, with its error class."""

    def __init__(self, error: str) -> None:
        super().__init__(error)
        self.error = error


async def _post_decision(target: JevTarget, payload: dict, *, timeout_seconds: float) -> dict:
    """POST one `/v1/decisions` request and return its JSON body; raises
    `_Failed` with the error class for every failure.

    Wrapped in `asyncio.timeout`, not just httpx's own timeout kwarg: httpx's
    applies per phase (connect/write/read/pool) and measures inactivity, not
    total elapsed time, so a trickling response could run past the budget
    without tripping it. The route call sits ahead of every turn on MindsHub.
    """
    try:
        async with asyncio.timeout(timeout_seconds):
            headers = {
                **(_trace_headers() if target.mindshub_gateway else {}),
                "Authorization": f"Bearer {target.api_key}",
            }
            if not target.mindshub_gateway and _hosted():
                response = await _post_pinned(
                    target, headers=headers, payload=payload, timeout_seconds=timeout_seconds,
                )
            else:
                response = await _http_client().post(
                    target.url, headers=headers, json=payload, timeout=timeout_seconds,
                )
    except _EndpointRefused:
        # Falls back to the LLM gate, as any failure but a timeout does.
        raise _Failed("endpoint_refused")
    except (TimeoutError, httpx.TimeoutException):
        # httpx's own timeouts fire at the same budget: the gate's time is
        # spent either way, so both read as a timeout (no LLM gate after it).
        raise _Failed("timeout")
    except httpx.HTTPError:
        raise _Failed("transport_error")
    except Exception as exc:  # the gate must never raise into the turn
        raise _Failed(type(exc).__name__)
    if response.status_code != 200:
        raise _Failed(f"http_{response.status_code}")
    try:
        body = response.json()
    except Exception:
        raise _Failed("malformed_response")
    if not isinstance(body, dict):
        raise _Failed("malformed_response")
    return body


class DecisionFailed(Exception):
    """A forwarded decision that got no usable answer, with its error class
    (``http_401``, ``timeout``, ``endpoint_refused``, ...)."""

    def __init__(self, error: str) -> None:
        super().__init__(error)
        self.error = error


async def forward_decision(target: JevTarget, payload: dict, *, timeout_seconds: float) -> dict:
    """POST a decision body as given (model, state, questions) to ``target``
    and return the answer's JSON object, out through the gate's own egress:
    on the hosted server an organization's endpoint is dialed only at a
    vetted public address over https (`_post_pinned`), within
    ``timeout_seconds`` overall. For the browser's decisions proxy
    (cowork.services.decisions_proxy). Raises `DecisionFailed`."""
    try:
        return await _post_decision(target, payload, timeout_seconds=timeout_seconds)
    except _Failed as exc:
        raise DecisionFailed(exc.error) from None


async def decide(
    *,
    target: JevTarget,
    messages: list[dict],
    model: str,
    timeout_seconds: float,
    min_p_direct: float,
    context: str = "",
) -> JevRoute:
    """One `/v1/decisions` call: direct when Jev gives a direct answer at
    least `min_p_direct`, and whether the reply needs a web search. Never
    raises. `context` is the turn's context note, in the state beside the
    conversation.
    """
    payload = {
        "model": model,
        "state": route_state(messages, context),
        "questions": {"route": ROUTE_QUESTION, "search": SEARCH_QUESTION},
    }
    started = time.monotonic()
    try:
        body = await _post_decision(target, payload, timeout_seconds=timeout_seconds)
    except _Failed as failed:
        return JevRoute(ms=_elapsed_ms(started), error=failed.error)
    ms = _elapsed_ms(started)
    try:
        answer = body["answers"]["route"]
        if answer["choice"] not in _VALID_CHOICES:
            raise ValueError(f"unexpected choice {answer['choice']!r}")
        p_direct = _probability(answer, _ANSWER_DIRECTLY)
    except Exception:  # any shape problem is one error class
        return JevRoute(ms=ms, error="malformed_response")
    return JevRoute(
        direct=p_direct >= min_p_direct, p_direct=p_direct, needs_search=_needs_search(body),
        ms=ms, model=str(body.get("model") or ""),
    )


@dataclass(frozen=True)
class AddonRoute:
    """Jev's verdict on a message sent while a turn runs. Content-free, like
    `JevRoute`."""

    add: bool = False
    # Whether Jev chose to add, whatever its confidence: an add below the
    # threshold is queued as low confidence rather than as a new task.
    chose_add: bool = False
    p_add: float | None = None
    ms: int = 0
    model: str = ""
    # Empty on a usable answer; otherwise why Jev could not decide. The
    # message is queued either way.
    error: str = ""


def addon_state(
    *, task: str, progress: list[str], added: list[str], message: str,
) -> dict:
    """What Jev reads for `ADDON_ROUTE_QUESTION`: the running task's request,
    its recent steps as `[done] ...` / `[in progress] ...` lines
    (response_routing.progress_line), the messages already added to it, and
    the new message."""
    return {
        "running_task": task,
        "recent_progress": progress,
        "already_added_to_task": added,
        "new_user_message": message,
    }


async def decide_addon(
    *,
    target: JevTarget,
    state: dict,
    model: str,
    timeout_seconds: float,
    min_p_add: float,
    usage_observer: AntonTurnObserver | None = None,
) -> AddonRoute:
    """One `/v1/decisions` call for `ADDON_ROUTE_QUESTION`: add when Jev
    chooses to add with at least `min_p_add`. Never raises."""
    payload = {"model": model, "state": state, "questions": {"addon_route": ADDON_ROUTE_QUESTION}}
    began_at = datetime.now(UTC)
    started = time.monotonic()
    try:
        body = await _post_decision(target, payload, timeout_seconds=timeout_seconds)
    except _Failed as failed:
        return AddonRoute(ms=_elapsed_ms(started), error=failed.error)
    ms = _elapsed_ms(started)
    try:
        answer = body["answers"]["addon_route"]
        choice = answer["choice"]
        if choice not in _ADDON_CHOICES:
            raise ValueError(f"unexpected choice {choice!r}")
        p_add = _probability(answer, _ADD_TO_CURRENT)
    except Exception:
        return AddonRoute(ms=ms, error="malformed_response")
    if usage_observer is not None:
        from cowork.factory.anton_usage import addon_usage

        addon_usage(observer=usage_observer, body=body, mindshub=target.mindshub_gateway, model=model,
                    began_at=began_at, latency_ms=ms)
    return AddonRoute(
        add=choice == _ADD_TO_CURRENT and p_add >= min_p_add,
        chose_add=choice == _ADD_TO_CURRENT, p_add=p_add,
        ms=ms, model=str(body.get("model") or ""),
    )
