"""The tool router (ENG-5770): every fast decision is "pick a tool".

Callers describe what can happen next as OpenAI tool schemas. ``compile_tools``
turns them into one System One request for a decisions model (Jev today,
Liquid's d1.3 later, both behind MindsHub's ``/v1/decisions``), and
``decode`` turns the answers back into OpenAI ``tool_calls``, each with its
probability:

* ``__tool``: a choice over the tools, each described by its own
  description, plus ``none`` (nothing fits).
* An argument with ``enum`` (or ``oneOf`` / ``anyOf`` of ``const`` values with
  descriptions, or ``x-enum-descriptions``): a choice over its values.
* A boolean: a ``noul`` (yes/no) question.
* A number or integer: a ``number`` question, where the model takes one.
* A free-text string: a ``text`` question (an extracted span), where the
  model takes one. Where it doesn't (Jev), the argument is left out of the
  request and, if the tool is chosen and the argument is required, one fast
  LLM call forced to that tool fills it (``fill_with_llm``).

Gates: ``none``, or the chosen tool below the threshold, makes no call
(``fast_path`` true: the caller decides, with its LLM or by asking). Each call
logs one ``tool_router`` line (the tools, the chosen one, its p, the time, the
model, the fast path, and how many images and their bytes), never a value or
an image.

Images (``images``: data URLs, the gateway's canonical form) pass through only
to a model whose capabilities take them; phase 1 sends none.

``POST /api/v1/decide`` (cowork.api.v1.endpoints.decide) serves it to the app:
the voice call's intent and computer step by purpose (``voice_tools``, which
builds their tools from the state), and any caller's own tools.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from cowork.handlers import jev_route

logger = logging.getLogger(__name__)

TOOL_QUESTION = "__tool"
NO_TOOL = "none"
#: The chosen tool's probability needed to call it, unless the caller says.
DEFAULT_THRESHOLD = 0.85
#: How long the decisions model is waited on, unless the caller says.
DEFAULT_TIMEOUT_S = 3.0
#: Bounds on what one request asks: the gateway's and the providers' limits
#: are far above these; they keep a request a fast one.
MAX_TOOLS = 24
MAX_CHOICES = 64
MAX_QUESTIONS = 64
#: An extracted value (``text``, ``number``) counts only when the model found
#: it at least this surely; Liquid's own docs null the value below it.
FOUND_MIN = 0.5


@dataclass(frozen=True)
class ModelCapabilities:
    """What a decisions model takes: its question types, and images."""

    question_types: frozenset[str]
    images: bool = False
    max_images: int = 0


_SYSTEM_ONE = frozenset({"choice", "noul", "score"})
#: As mindshub_inference's decision model specs list Liquid's (``SPECS``).
_LIQUID = frozenset({"choice", "noul", "score", "text", "number", "date", "spans", "box", "boxes"})

#: Question types and images per model family, until MindsHub's model
#: registry serves its capability flags (ENG-5770's decisions API): which model
#: a caller uses still comes from their providers (``decisions_to_ask``), never
#: from here. Liquid's d1.3 takes up to 8 images (data URLs). Jev stays
#: without until MindsHub forwards them (mindshub_inference#819): production
#: refuses ``images`` today (400, checked 2026-12-18).
_FAMILIES: tuple[tuple[str, ModelCapabilities], ...] = (
    ("d1.3", ModelCapabilities(question_types=_LIQUID, images=True, max_images=8)),
    ("jev", ModelCapabilities(question_types=_SYSTEM_ONE)),
)
_DEFAULT_CAPABILITIES = ModelCapabilities(question_types=_SYSTEM_ONE)


def capabilities_for(model: str) -> ModelCapabilities:
    """The capabilities of *model*, by its family; the System One basics
    (choice, noul, score; no images) for a model this table doesn't know."""
    name = (model or "").lower()
    for prefix, capabilities in _FAMILIES:
        if name.startswith(prefix):
            return capabilities
    return _DEFAULT_CAPABILITIES


class ToolSchemaError(ValueError):
    """A tool list the router can't ask about: the message says what."""


@dataclass(frozen=True)
class ArgPlan:
    """How one argument is answered: by a question (``question``, its
    ``kind``: choice, noul, number or text), or by the LLM fallback
    (``question`` None)."""

    name: str
    kind: str
    required: bool
    question: str | None = None
    #: The one value an argument with a single allowed value takes: no
    #: question (a choice needs two options), no fallback.
    fixed: str | None = None
    #: An optional object of named strings (kind ``named``): its fields,
    #: and the text question for each one the model can answer. Whether it
    #: is given at all is ``question``, a yes/no.
    fields: tuple[str, ...] = ()
    field_questions: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class ToolPlan:
    name: str
    args: tuple[ArgPlan, ...]

    @property
    def needs_llm(self) -> bool:
        """Whether a required argument has no question: the LLM fills it."""
        return any(arg.required and arg.question is None and arg.fixed is None for arg in self.args)


@dataclass(frozen=True)
class Compiled:
    """One request's questions, and how to read the answers back."""

    questions: dict[str, dict]
    tools: dict[str, ToolPlan]


def _function(tool: dict) -> dict:
    fn = tool.get("function") if isinstance(tool, dict) and tool.get("type", "function") == "function" else None
    if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
        raise ToolSchemaError("each tool is {type: function, function: {name, description, parameters}}")
    if fn["name"] in (TOOL_QUESTION, NO_TOOL) or "__" in fn["name"]:
        raise ToolSchemaError(f"a tool can't be called {fn['name']!r}")
    return fn


def _named_strings(schema: dict) -> tuple[str, ...]:
    """The fields of an object whose every property is a string, else ()."""
    properties = schema.get("properties") if schema.get("type") == "object" else None
    if not isinstance(properties, dict) or not properties:
        return ()
    if not all(isinstance(s, dict) and s.get("type") == "string" for s in properties.values()):
        return ()
    return tuple(properties)


def _enum_options(schema: dict) -> dict[str, str] | None:
    """An argument's values and what each means, or None when it has no
    fixed values. ``oneOf`` / ``anyOf`` of ``{const, description}``, or
    ``enum`` with ``x-enum-descriptions`` (a map or a list in its order)."""
    for key in ("oneOf", "anyOf"):
        options = schema.get(key)
        if isinstance(options, list) and options and all(isinstance(o, dict) and "const" in o for o in options):
            return {str(o["const"]): str(o.get("description") or o.get("title") or o["const"]) for o in options}
    values = schema.get("enum")
    if isinstance(values, list) and values:
        described = schema.get("x-enum-descriptions")
        if isinstance(described, list) and len(described) == len(values):
            return {str(v): str(d) for v, d in zip(values, described)}
        described = described if isinstance(described, dict) else {}
        return {str(v): str(described.get(str(v)) or v) for v in values}
    return None


#: What ``__tool`` asks, and what ``none`` means, unless the caller says.
TOOL_INSTRUCTIONS = "Which one of these is the right next step, given the state?"
NONE_DESCRIPTION = "None of these fits what is needed next, or nothing needs doing."


def within_limit(tools: list[dict], *, say: str = "", first: tuple[str, ...] = ()) -> list[dict]:
    """At most ``MAX_TOOLS`` of *tools* for one question, never a reserved name (``none``, ``__…``): every tool when they
    fit; else the ones named in *first* (in their order), then the rest by how many words of *say* their name and
    description share, in their own order on ties."""
    usable = [t for t in tools if isinstance(t, dict) and isinstance(t.get("function"), dict)
              and t["function"].get("name") not in (TOOL_QUESTION, NO_TOOL) and "__" not in str(t["function"].get("name"))]
    if len(usable) <= MAX_TOOLS:
        return usable
    said = {w for w in re.findall(r"[a-z]+", say.casefold()) if len(w) > 2}

    def overlap(tool: dict) -> int:
        fn = tool["function"]
        words = set(re.findall(r"[a-z]+", f"{fn['name'].replace('_', ' ')} {fn.get('description') or ''}".casefold()))
        return len(said & words)

    order = {name: i for i, name in enumerate(first)}
    head = sorted((t for t in usable if t["function"]["name"] in order), key=lambda t: order[t["function"]["name"]])
    rest = sorted((t for t in usable if t["function"]["name"] not in order), key=lambda t: -overlap(t))
    return [*head, *rest][:MAX_TOOLS]


def compile_tools(
    tools: list[dict], *, model: str = "", instructions: str = TOOL_INSTRUCTIONS, none: str = NONE_DESCRIPTION,
) -> Compiled:
    """The System One questions for *tools*, asked of *model* (its
    capabilities decide which arguments get a question); ``__tool`` asks
    *instructions*, and ``none`` means *none*. Raises
    ToolSchemaError on a tool list it can't ask about."""
    if not tools:
        raise ToolSchemaError("at least one tool")
    if len(tools) > MAX_TOOLS:
        raise ToolSchemaError(f"at most {MAX_TOOLS} tools")
    types = capabilities_for(model).question_types
    choices: dict[str, str] = {}
    questions: dict[str, dict] = {}
    plans: dict[str, ToolPlan] = {}
    for tool in tools:
        fn = _function(tool)
        name = fn["name"]
        if name in choices:
            raise ToolSchemaError(f"two tools are called {name!r}")
        choices[name] = str(fn.get("description") or name)
        params = fn.get("parameters") or {}
        properties = params.get("properties") or {}
        required = set(params.get("required") or ())
        args: list[ArgPlan] = []
        for arg, schema in properties.items():
            schema = schema if isinstance(schema, dict) else {}
            about = str(schema.get("description") or arg)
            asked = f"If the next step is {name} ({choices[name]}): {about}"
            qname = f"{name}__{arg}"
            options = _enum_options(schema)
            if options is not None and len(options) == 1:
                args.append(ArgPlan(arg, "choice", arg in required, fixed=next(iter(options))))
            elif options is not None:
                if len(options) > MAX_CHOICES:
                    raise ToolSchemaError(f"{qname} has more than {MAX_CHOICES} values")
                questions[qname] = {"type": "choice", "instructions": asked, "criteria": options}
                args.append(ArgPlan(arg, "choice", arg in required, qname))
            elif schema.get("type") == "boolean":
                questions[qname] = {"type": "noul", "instructions": asked}
                args.append(ArgPlan(arg, "noul", arg in required, qname))
            elif schema.get("type") in ("number", "integer") and "number" in types:
                questions[qname] = {"type": "number", "instructions": asked}
                args.append(ArgPlan(arg, schema["type"], arg in required, qname))
            elif schema.get("type") == "string" and "text" in types:
                questions[qname] = {"type": "text", "instructions": asked}
                args.append(ArgPlan(arg, "text", arg in required, qname))
            elif arg not in required and (fields := _named_strings(schema)):
                # An optional object of named strings: whether it is given
                # (yes/no), and each field as text where the model reads
                # text; a field it can't answer is the fallback's.
                questions[qname] = {"type": "noul", "instructions": f"{asked} Is it given?"}
                field_questions = []
                for name_ in fields:
                    if "text" in types:
                        about_field = str(schema["properties"][name_].get("description") or name_)
                        fq = f"{qname}__{name_}"
                        questions[fq] = {"type": "text", "instructions": f"For {arg} ({asked}): {about_field}"}
                        field_questions.append((name_, fq))
                args.append(ArgPlan(
                    arg, "named", False, qname, fields=fields, field_questions=tuple(field_questions),
                ))
            else:
                args.append(ArgPlan(arg, str(schema.get("type") or "any"), arg in required))
        plans[name] = ToolPlan(name, tuple(args))
    choices[NO_TOOL] = none
    questions = {
        TOOL_QUESTION: {
            "type": "choice",
            "instructions": instructions,
            "criteria": choices,
        },
        **questions,
    }
    if len(questions) > MAX_QUESTIONS:
        raise ToolSchemaError(f"at most {MAX_QUESTIONS} questions in all")
    return Compiled(questions=questions, tools=plans)


def _probability(answer: dict, choice: str) -> float:
    return jev_route._probability(answer, choice)


@dataclass(frozen=True)
class Decoded:
    """The answers read back: the chosen tool (None for none), its p, the
    arguments the model answered, and each one's p where it has one."""

    tool: str | None
    p: float
    arguments: dict[str, Any] = field(default_factory=dict)
    arg_p: dict[str, float] = field(default_factory=dict)
    #: The call's own p: the lowest of the tool's and each picked argument's
    #: (a choice or a yes/no). A sure "click" on an unsure target is unsure.
    sure: float = 0.0


def decode(compiled: Compiled, answers: dict) -> Decoded:
    """The decisions model's *answers* read back. ValueError on a malformed
    answer."""
    answer = answers[TOOL_QUESTION]
    chosen = answer["choice"]
    if chosen not in compiled.questions[TOOL_QUESTION]["criteria"]:
        raise ValueError(f"unexpected tool {chosen!r}")
    p = _probability(answer, chosen)
    if chosen == NO_TOOL:
        return Decoded(tool=None, p=p, sure=p)
    arguments: dict[str, Any] = {}
    arg_p: dict[str, float] = {}
    for arg in compiled.tools[chosen].args:
        if arg.fixed is not None:
            arguments[arg.name] = arg.fixed
            continue
        if arg.question is None or arg.question not in answers:
            continue
        got = answers[arg.question]
        if arg.kind == "choice":
            value = got["choice"]
            if value not in compiled.questions[arg.question]["criteria"]:
                raise ValueError(f"unexpected {arg.question} {value!r}")
            arguments[arg.name] = value
            arg_p[arg.name] = _probability(got, value)
        elif arg.kind in ("noul", "named"):
            # {"type": "noul", "noul": <p of yes>} on Jev and Liquid alike.
            yes = got.get("noul")
            if isinstance(yes, bool) or not isinstance(yes, (int, float)):
                raise ValueError(f"{arg.question} has no probability")
            arg_p[arg.name] = float(yes if yes >= 0.5 else 1 - yes)
            if arg.kind == "noul":
                arguments[arg.name] = yes >= 0.5
            elif yes >= 0.5:
                # Given: the fields the model found; the rest are the fallback's.
                value: dict[str, str] = {}
                for field_name, fq in arg.field_questions:
                    text = (answers.get(fq) or {}).get("text")
                    found = (answers.get(fq) or {}).get("found")
                    if isinstance(text, str) and text.strip() and isinstance(found, (int, float)) \
                            and not isinstance(found, bool) and found >= FOUND_MIN:
                        value[field_name] = text.strip()
                arguments[arg.name] = value
        else:
            # Liquid's extractions: {"type": "number", "number": 3, "found": 0.9, ...}
            # and {"type": "text", "text": "Alejandro", "span": [85, 94],
            # "found": 0.7, "path": "/task"}. Below FOUND_MIN (or null) the
            # value isn't there: left for the fallback.
            value = got.get("text" if arg.kind == "text" else "number")
            found = got.get("found")
            if not isinstance(found, (int, float)) or isinstance(found, bool) or found < FOUND_MIN:
                continue
            if arg.kind == "text":
                if not isinstance(value, str) or not value.strip():
                    continue
                arguments[arg.name] = value.strip()
            else:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    continue
                arguments[arg.name] = int(value) if arg.kind == "integer" else value
            arg_p[arg.name] = float(found)
    picked = [
        arg_p[a.name] for a in compiled.tools[chosen].args if a.kind in ("choice", "noul", "named") and a.name in arg_p
    ]
    return Decoded(tool=chosen, p=p, arguments=arguments, arg_p=arg_p, sure=min([p, *picked]))


def _missing(plan: ToolPlan, arguments: dict) -> list[str]:
    """The required arguments the decisions model didn't answer, and each
    given object of named strings with a field it didn't answer."""
    return [
        arg.name for arg in plan.args
        if (arg.required and arg.name not in arguments)
        or (arg.kind == "named" and isinstance(arguments.get(arg.name), dict)
            and any(not arguments[arg.name].get(f) for f in arg.fields))
    ]


def _filled(plan: ToolPlan, name: str, value: Any) -> Any:
    """The fallback's *value* for argument *name*: an object of named
    strings only with every field a non-empty string, else None."""
    arg = next((a for a in plan.args if a.name == name), None)
    if arg is None or arg.kind != "named":
        return value
    if not isinstance(value, dict) or not all(isinstance(value.get(f), str) and value[f].strip() for f in arg.fields):
        return None
    return {f: value[f].strip() for f in arg.fields}


#: Fills a chosen tool's arguments: ``(tool schema, state) -> arguments``.
Filler = Callable[[dict, dict], Awaitable[dict | None]]


@dataclass
class RouterResult:
    """One routed decision: OpenAI-style ``tool_calls`` (each with ``p``),
    the decisions model, the time, and ``fast_path``: true when the router
    made no call (none, below the threshold, or the model unusable) and the
    caller decides, with its LLM or by asking."""

    tool_calls: list[dict]
    model: str
    ms: int
    fast_path: bool
    chosen: str | None = None
    #: The pick's p: the lowest of the tool's and its picked arguments'.
    p: float | None = None
    #: The tool's own p, before its arguments.
    p_tool: float | None = None
    filled_by_llm: bool = False
    error: str = ""
    #: The arguments the decisions model answered for its pick, called or
    #: not, and the provider's usage: for the eval (evals/voice_agent).
    arguments: dict[str, Any] = field(default_factory=dict)
    usage: dict[str, Any] = field(default_factory=dict)

    def as_response(self) -> dict:
        return {"tool_calls": self.tool_calls, "ms": self.ms, "model": self.model, "fast_path": self.fast_path}


@dataclass(frozen=True)
class Access:
    """Where to ask the caller's decisions model, and which model; or, with
    no target, why it can't be asked (``error``)."""

    target: jev_route.JevTarget | None = None
    model: str = ""
    error: str = ""


def decisions_base_url() -> str:
    """Where decisions are asked: the MindsHub the voice operator's round
    goes to, this deployment's own inference by the turn resolver
    (``default_turn_minds_api_host``: a PR environment's own, from its
    namespace; the desktop's pinned origin on a desktop), never the shared
    ``minds_url`` a stored key was configured with."""
    from cowork.common.settings.app_settings import caller_inference_origin
    from cowork.services.providers import minds_chat_base_url

    return minds_chat_base_url(caller_inference_origin())


async def access_for(scope: Any, *, bearer: str, org_bearer: str = "") -> Access:
    """The caller's decisions model, resolved as the quick-edit bar resolves
    it (``quick_edit.decisions_to_ask``: their settings' model, their
    provider, Jev's opt-out, ZDR); with none, no target and why. A model on
    MindsHub is asked at ``decisions_base_url`` with the caller's own
    credential; an organization's own decision model at its own URL with its
    key. Never raises."""
    from cowork.services import quick_edit

    try:
        _user, decisions, blocked = await quick_edit.decisions_to_ask(
            quick_edit.anton_quick_edit(), scope, org_bearer=org_bearer,
        )
    except Exception:
        logger.warning("tool router: couldn't resolve the decisions model", exc_info=True)
        return Access(error="resolution_failed")
    if blocked is not None:
        return Access(error=blocked)
    if not quick_edit._decisions_on_mindshub(decisions) and decisions.base_url and decisions.api_key:
        # The organization's own decision model, at its own URL with its key.
        return Access(target=jev_route.JevTarget(url=decisions.base_url, api_key=decisions.api_key), model=str(decisions.model))
    if not bearer:
        return Access(error="no_credential")
    return Access(target=jev_route.JevTarget.mindshub(decisions_base_url(), bearer), model=str(decisions.model))


def _call(name: str, arguments: dict, p: float) -> dict:
    return {
        "id": f"router_{uuid.uuid4().hex[:16]}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
        "p": p,
    }


def _image_bytes(images: list[str]) -> int:
    return sum(len(i.split(",", 1)[-1]) * 3 // 4 for i in images)


async def route(
    *,
    target: jev_route.JevTarget,
    model: str,
    tools: list[dict],
    state: Any,
    images: list[str] | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    timeout_seconds: float = DEFAULT_TIMEOUT_S,
    fill: Filler | None = None,
    purpose: str = "",
    instructions: str = TOOL_INSTRUCTIONS,
    none: str = NONE_DESCRIPTION,
    fill_early: str | None = None,
) -> RouterResult:
    """Ask *model* at *target* which of *tools* comes next, over *state*.

    One decisions call; a chosen tool at or above *threshold* comes back as
    one tool call with its arguments. A required argument the model can't
    answer (free text on a model without ``text``) is filled by *fill*, one
    fast LLM call forced to that tool, which supplies only the missing
    required arguments and the missing fields of an optional object the
    model said is given (never anything the model answered, nor another
    optional argument); with no *fill*, or when it fails, no call. The fill
    of the tool named *fill_early*, when it is offered and always needs one
    (``needs_llm``), starts beside the decisions call instead of after it,
    and is cancelled when another tool is picked: the pick no longer waits
    for the decision and then the fill in turn (ENG-5822). *images* go along only when the model takes them. Raises
    ToolSchemaError on tools it can't ask about; never on the model's
    failures, which come back as ``error`` with ``fast_path``."""
    compiled = compile_tools(tools, model=model, instructions=instructions, none=none)
    capabilities = capabilities_for(model)
    sent_images = list(images or ())[: capabilities.max_images] if capabilities.images else []
    payload: dict[str, Any] = {"model": model, "state": state, "questions": compiled.questions}
    if sent_images:
        payload["images"] = sent_images
    started = time.monotonic()
    result = RouterResult(tool_calls=[], model=model, ms=0, fast_path=True)
    early: dict[str, asyncio.Task] = {}
    if fill is not None and fill_early in compiled.tools and compiled.tools[fill_early].needs_llm:
        schema = next(t for t in tools if _function(t)["name"] == fill_early)
        task = early[fill_early] = asyncio.create_task(fill(schema, state))
        # A fill nobody reads still has its failure collected.
        task.add_done_callback(lambda t: t.cancelled() or t.exception())
    try:
        try:
            body = await jev_route.forward_decision(target, payload, timeout_seconds=timeout_seconds)
            result.model = str(body.get("model") or model)
            result.usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
            decoded = decode(compiled, body["answers"])
        except jev_route.DecisionFailed as failed:
            result.error = failed.error
            decoded = None
        except Exception:
            result.error = "malformed_response"
            decoded = None
        if decoded is not None:
            result.chosen, result.p, result.p_tool = decoded.tool, decoded.sure, decoded.p
            result.arguments = dict(decoded.arguments)
            if decoded.tool is not None and decoded.sure >= threshold:
                plan = compiled.tools[decoded.tool]
                arguments = dict(decoded.arguments)
                if missing := _missing(plan, arguments):
                    schema = next(t for t in tools if _function(t)["name"] == decoded.tool)
                    if decoded.tool in early:
                        try:
                            filled = await early.pop(decoded.tool)
                        except Exception:
                            filled = None
                    else:
                        filled = await fill(schema, state) if fill is not None else None
                    if isinstance(filled, dict):
                        # Only what was missing: the fill reads others' text on
                        # screen, so it never sets or overrides anything else.
                        for name in missing:
                            if name in filled and (value := _filled(plan, name, filled[name])) is not None:
                                # A field the model answered stays its own.
                                given = arguments.get(name)
                                arguments[name] = {**value, **given} if isinstance(given, dict) else value
                        result.filled_by_llm = True
                if not _missing(plan, arguments):
                    result.tool_calls = [_call(decoded.tool, arguments, decoded.sure)]
                    result.fast_path = False
    finally:
        for task in early.values():
            task.cancel()
    result.ms = int((time.monotonic() - started) * 1000)
    logger.info(
        "tool router: %s p=%s in %d ms%s", result.chosen or "none", result.p, result.ms,
        " (fast path)" if result.fast_path else "",
        extra={
            "event": "tool_router", "purpose": purpose, "tools": [_function(t)["name"] for t in tools],
            "chosen": result.chosen, "p": result.p, "p_tool": result.p_tool, "called": not result.fast_path, "ms": result.ms,
            "model": result.model, "fast_path": result.fast_path, "filled_by_llm": result.filled_by_llm,
            "images": len(sent_images), "image_bytes": _image_bytes(sent_images), "error": result.error,
        },
    )
    return result


@dataclass(frozen=True)
class Ask:
    """One choice among *tools* inside a request that asks several (route_many)."""

    tools: list[dict]
    instructions: str = TOOL_INSTRUCTIONS
    none: str = NONE_DESCRIPTION
    threshold: float = DEFAULT_THRESHOLD


async def route_many(
    *,
    target: jev_route.JevTarget,
    model: str,
    asks: dict[str, Ask],
    state: Any,
    questions: dict[str, dict] | None = None,
    timeout_seconds: float = DEFAULT_TIMEOUT_S,
    purpose: str = "",
) -> tuple[dict[str, RouterResult], dict]:
    """Several of route()'s choices, and plain *questions* (``noul``, ``text``...),
    in ONE decisions call over one *state*: each ask is compiled as route()
    compiles it (at most MAX_TOOLS tools each) and its questions are sent under
    ``<ask>__`` names, so a request asks more than MAX_TOOLS tools in all
    without any one choice growing past it. Returns each ask's result (no
    fill: an unanswered required argument is no call) and the raw answers to
    *questions*. Raises ToolSchemaError on more than MAX_QUESTIONS questions in
    all, or tools it can't ask about; the model's failures come back as each
    result's ``error``."""
    compiled = {name: compile_tools(ask.tools, model=model, instructions=ask.instructions, none=ask.none)
                for name, ask in asks.items()}
    sent = {f"{name}__{q}": body for name, c in compiled.items() for q, body in c.questions.items()}
    sent.update(questions or {})
    if len(sent) > MAX_QUESTIONS:
        raise ToolSchemaError(f"at most {MAX_QUESTIONS} questions in all")
    started = time.monotonic()
    results = {name: RouterResult(tool_calls=[], model=model, ms=0, fast_path=True) for name in asks}
    raw: dict = {}
    try:
        body = await jev_route.forward_decision(target, {"model": model, "state": state, "questions": sent},
                                                timeout_seconds=timeout_seconds)
        answers = body["answers"]
        raw = {q: answers.get(q) for q in questions or {}}
        for name, c in compiled.items():
            result = results[name]
            result.model = str(body.get("model") or model)
            prefix = f"{name}__"
            try:
                decoded = decode(c, {q[len(prefix):]: a for q, a in answers.items() if q.startswith(prefix)})
            except Exception:
                result.error = "malformed_response"
                continue
            result.chosen, result.p, result.p_tool = decoded.tool, decoded.sure, decoded.p
            result.arguments = dict(decoded.arguments)
            if decoded.tool is not None and decoded.sure >= asks[name].threshold \
                    and not _missing(c.tools[decoded.tool], decoded.arguments):
                result.tool_calls = [_call(decoded.tool, dict(decoded.arguments), decoded.sure)]
                result.fast_path = False
        usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
        next(iter(results.values()), RouterResult([], model, 0, True)).usage = usage
    except jev_route.DecisionFailed as failed:
        for result in results.values():
            result.error = failed.error
    except Exception:
        for result in results.values():
            result.error = "malformed_response"
    ms = int((time.monotonic() - started) * 1000)
    for result in results.values():
        result.ms = ms
    logger.info(
        "tool router: %d asks in one call, %d ms", len(asks), ms,
        extra={"event": "tool_router_many", "purpose": purpose, "asks": {n: r.chosen for n, r in results.items()},
               "questions": len(sent), "ms": ms, "model": model},
    )
    return results, raw
