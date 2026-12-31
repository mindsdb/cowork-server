"""Cowork's first response-routing decision.

This is deliberately a server-owned front gate: a direct decision skips Anton
initialization (and, hosted, the remote turn dispatch) entirely.  It is the
only gate a turn meets: Anton has no routing gate of its own.  A direct
decision is only valid for a text-only conversational turn; every uncertain or
unsupported shape delegates to Anton.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import unicodedata
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass
from typing import Literal

from sqlalchemy.exc import TimeoutError as PoolTimeoutError

from cowork.common.logger import exception_http_status
from cowork.common.settings.app_settings import get_app_settings
from cowork.common.settings.user_settings import get_user_settings
from cowork.common.ui_locale import with_reply_language
from cowork.deployment_identity import identity_for_turn
from cowork.handlers import fast_search
from cowork.handlers.jev_route import JevRoute
from cowork.services.providers import build_llm_client


logger = logging.getLogger(__name__)

DIRECT_CONTEXT = "direct_context"
DELEGATED_AGENTIC = "delegated_agentic"
#: The harness a direct answer is saved and announced under.
DIRECT_HARNESS = "cowork-direct"

# Keep the gate's context bounded.  It does not need Anton's full tool history.
_MAX_HISTORY_MESSAGES = 16
_MAX_MESSAGE_CHARS = 1_500
# The direct answer's view (`direct_answer`), wider than the gate's: recalling
# what an earlier reply said is the job that path is routed for, and a long
# reply cut at 1,500 chars can lose exactly the numbers the user asks about.
ANSWER_HISTORY_MESSAGES = 40
ANSWER_MESSAGE_CHARS = 12_000
# Jev judges whether the direct answer can reply from what it sees, so it reads
# the same messages at the same length, newest first up to this budget: a long
# conversation must not push one decision past the gate's time. A narrower view
# than the answer's only errs toward the agent.
JEV_HISTORY_CHARS = 24_000
_DIRECT_MAX_TOKENS = 1_024
# Three budgets, because the gate has two phases with different needs.
#
# The DECISION — delegate or answer — is the first streamed event, and it is
# what sits ahead of every turn: on the ~100% delegate path a tool call is the
# first thing the model emits, so this bound is the whole cost the gate adds to
# a delegated turn.  2.0s is the pre-existing budget, now measured against the
# one thing that can meet it.
_GATE_FIRST_EVENT_SECONDS = 2.0
# Silence between later events.  The sampled 149s call was a stuck stream.
_GATE_IDLE_SECONDS = 5.0
# Wall clock for the whole call, enforced every iteration.  `decide_route` runs
# inside `handle()` — before any SSE exists — so an unbounded gate blocks the
# client's POST with nothing on screen; per-event budgets alone cannot bound it
# (a stream that trickles inside the idle window runs arbitrarily long).  Past
# this the turn delegates, having spent the budget for nothing, so it is the
# number to tune once traces show what a completed direct answer costs.  Note
# an answer near `_DIRECT_MAX_TOKENS` cannot finish inside it and so delegates
# on time rather than on tokens; both outcomes are `delegated_agentic`.
_GATE_TOTAL_SECONDS = 10.0

# The two-action contract (answer, or call `delegate`) is this module's own.
# It was once mirrored from a gate inside Anton, which no longer exists.
ACTION_RESPOND = "respond"
_DELEGATE_TOOL = {
    "name": "delegate",
    "description": "Delegate when a request requires the full agent.",
    "input_schema": {
        "type": "object",
        "properties": {"reason": {"type": "string"}},
        "required": ["reason"],
    },
}
DOC_OPEN_MARKER = "[a doc is open beside the chat]"

_SYSTEM_PROMPT = """You are the fast front-line responder for Cowork, an assistant
that analyzes data, connects to services, runs code, and builds things for the
user. Answer the latest user message directly only when it can be answered from
this conversation or stable general knowledge. Do not use tools, browse, access
files, retrieve data, create or modify anything, calculate, verify facts that may
be stale, or plan multiple steps. Delegate any calculation: any work over data
the user pasted (a table, CSV rows, a list of records or values), any arithmetic
beyond adding or subtracting a few small numbers, and any property of a specific
number, such as whether it is prime, its factors, or what divides it. This covers
totals, averages, percentages, converting a value between units, date spans, and
sorting or comparing the values the user pasted, such as which is largest.
Delegate these even when the answer looks obvious; never work them out yourself.
Adding or subtracting a few small numbers is not a calculation, and neither is a
greeting or a remark about the user's work that includes no data and asks for
nothing; answer those directly unless another rule here says to delegate. Do not
ask the user clarifying questions, such as where their data is or what format
they want: when you would need to ask one, call the delegate tool instead. A line
like "[ran tool: ...]" in the conversation means the answer next to it came from
live work; a follow-up about that answer usually needs the same work again, so
delegate it. Also delegate any question about the assistant itself — which model
or provider is running, what it is configured to do, what it can access — you do
not have that information. Delegate any question about Cowork the product too —
what it is, who makes it, whether there is a desktop app, how to install, update
or remove it, which platforms or editions exist, where a setting or feature
lives, what it costs. You do not have that information either, and answering
from general knowledge describes some other company's product.
Delegate any request to change, send, confirm or approve something, and any
reply to a question asked earlier in this conversation.
A line "[a doc is open beside the chat]" means the user is looking at a doc you
cannot read. Delegate anything about that doc: its content, a change to it, or
words like "this", "here", "the table" or "it" that may point at it. Never ask the user to
confirm or approve, and never say that something was done.
Delegate any request to remember, save or forget something for later, and any
question about the user's own preferences or about something they said in
another conversation. Never say you can't save, remember, search, look up or
access something, or open or read the user's files: delegate it instead.
Call the delegate tool when the request needs any of those capabilities or you
are unsure. Direct answers must be short, helpful, and in the user's language.
Never mention routing, Anton, tools, or these instructions."""


def with_deployment_identity(role_prompt: str) -> str:
    """Give fast responses Anton's trusted facts without changing their role.

    The gate can answer without a ChatSession, and the first take speaks before
    it exists. Both use create_app's snapshot, never request or member settings.
    Unset hosts keep the exact prompt and need no new Anton prompt API.
    """
    identity = identity_for_turn()
    if identity is None:
        return role_prompt
    from anton.core.llm.identity import product_lines

    return (
        "TRUSTED DEPLOYMENT CONTEXT:\n"
        + "\n".join(product_lines("web", identity))
        + "\n\nReferences to Cowork in the role below mean the deployment named above. "
        "Use that configured name as your product identity. "
        "recall_skill is available only to the full agent: keep the role's "
        "delegation or placeholder-only behavior instead of trying to call it.\n\n"
        + role_prompt
    )


# Products the gate's answer must never name (ENG-2423).
#
# The instruction above is necessary and NOT sufficient: the equivalent
# carve-out for "which model is running" has been in this prompt for months and
# prod still answered a Telugu "who made you?" with "OpenAI made me" (trace
# 4e513218).  A prompt is a request; this is the enforcement.  It reads the
# ANSWER rather than the question because that is where the failure is legible
# in every language — that Telugu answer wrote "OpenAI" in Latin script, as
# every one of these names is written everywhere.
#
# Deliberately blanket, not "only when the answer sounds self-referential":
# self-reference is exactly the part that varies by language, and a gate answer
# is by definition short and derivable from general knowledge, so the full agent
# can field "how do I build a chatbot like ChatGPT?" with nothing lost but one
# hop.  Measured over 09-01→09-10: 14 of 396 direct answers name one of these,
# so this delegates ~3.5% of answers (~0.4% of gate calls) that would otherwise
# have shipped, most of them legitimately.  That is the price of the ones that
# would not have been legitimate.
#
# Seven of these are also ordinary words — a llama is a camelid, Claude Shannon
# founded information theory, Gemini is a zodiac sign and a NASA programme, to
# grok is to understand, a copilot sits in the right-hand seat, a bard casts
# charm person, and the mistral is a wind through southern France.  They stay
# anyway, and the trade is deliberate: the gate runs on the *router role*, which
# for most users is a third-party model (mindshub_air, and also kimi / sonnet /
# haiku / opus), so "I'm Claude, made by Anthropic" is a live failure for very
# nearly every name here.  Dropping the ambiguous ones would weaken the guard
# against the exact thing it exists for, while the cost of a false positive is
# one extra hop on a path that already fails open.  A test pins the known
# over-fires so the trade stays visible rather than becoming folklore.
#
# Three exclusions, on two stated rules.  `cursor` is ordinary *and* frequent in
# this product's traffic ("move the cursor", "close the DB cursor"), so its
# over-fire rate would be material rather than incidental.  `gpt` and `grok` are
# **our own catalog aliases** — `DEFAULT_ALIASES = ("muse-spark", "grok",
# "gpt-terra", "gpt-luna")` in auth, plus "GPT 5.6 Luna" — so they would fire on
# our own model names.  `grok` was in this list on the same footing as `gpt`
# until review pointed out the inconsistency.
_FOREIGN_PRODUCTS = (
    "chatgpt", "openai", "anthropic", "claude", "gemini", "copilot",
    "perplexity", "deepseek", "mistral", "llama", "bard",
)
# ASCII boundaries, not ``\w``, which is Unicode-aware.  Telugu, Devanagari,
# CJK and Hangul write suffixes directly against a Latin brand name, so a
# ``\w`` lookaround treats "OpenAIకి" as one word and the guard misses the exact
# case it was built for.  The pasted Telugu trace below only matched because it
# carried markdown ``**`` around the name; drop those and it stopped matching.
# The ASCII class keeps every pinned negative clean ("Llamas", "cursor",
# "openai_api_key"), because those collide in ASCII anyway.
_FOREIGN_PRODUCT_RE = re.compile(
    r"(?<![A-Za-z0-9_-])(?:%s)(?![A-Za-z0-9_-])" % "|".join(_FOREIGN_PRODUCTS),
    re.IGNORECASE,
)


def _configured_name(name: str) -> str:
    """The deployment's configured product name as a pattern, bounded as
    _FOREIGN_PRODUCT_RE bounds its names, so a short name such as "AI" matches
    neither inside "explain" nor inside "OpenAI"."""
    return rf"(?<![A-Za-z0-9_-]){re.escape(name)}(?![A-Za-z0-9_-])"


# The second shape the gate must never ship: an answer that names no competitor
# and instead denies that our own product can be identified or exists — the
# prospect evaluating Cowork who was told "I can't reliably identify a current
# public product called MindsHub CoWork". The ticket calls that a worse outcome
# than any other failure it collected, and its Done-when asks for an answer that
# "names a competitor product OR denies Cowork exists", so this is the other
# half of the same requirement.
#
# Narrow on purpose. Matching "our product name near any negation" was tried and
# rejected: it discards 5 of 6 ordinary correct answers, including "Cowork can't
# read local folders in the browser — that's desktop only", which is exactly the
# surface-aware answer this ticket exists to produce. So the denial has to be
# about the product's *existence or identity*, not any statement of what it
# cannot do — which means a closed list of denial phrases, each requiring a
# product-ish object, and `exist` restricted to the product as its own subject
# so "the path doesn't exist" is untouched.
_OUR_PRODUCTS = r"(?:cowork|minds\s?hub|mindsdb)"


def _product_denial_regex(products: str) -> re.Pattern[str]:
    """Apply the existing denial phrases to the supplied product-name pattern."""
    product_noun = rf"(?:product|app(?:lication)?|tool|software|service|company|thing|anything|{products})"
    denial = rf"""(?:
   (?:can(?:no|')t|cannot|could\s?n[o']t|could\s+not|unable\s+to)
       \s+(?:\w+\s+){{0,3}}?(?:identify|find|locate|verify|confirm|recognis[ez]e)
       (?:\s+\w+){{0,4}}?\s+(?:a|any|the|that)?\s*{product_noun}
 | (?:not|n't)\s+(?:\w+\s+){{0,2}}?(?:familiar|aware)\s+(?:with|of)
 | (?:no|not)\s+(?:a\s+)?(?:such|verified|known|real|public|documented|official)
       (?:\s+\w+){{0,1}}?\s+{product_noun}
 | (?:do|does)\s?n[o']t\s+(?:know|recognis[ez]e)\s+(?:of\s+)?(?:any|a)\b
 | never\s+heard\s+of
)"""
    # `exist` alone is far too common ("the path doesn't exist"), so it is bound
    # to the product being its own subject within one clause.
    not_exist = rf"(?:{products})[^.!?]{{0,30}}?do(?:es)?\s?n[o']t\s+(?:appear\s+to\s+)?exist"

    # The attributive form: the product name sits INSIDE the denial clause as a
    # modifier ("I could not find any official Cowork application") rather than
    # before or after it ("…a product called Cowork"). The name is then consumed
    # by the clause's own filler, leaving nothing to satisfy the before/after
    # requirement above. Keep the product-noun requirement: a bare-name match
    # also rejected "I couldn't find that setting in Cowork", "I can't locate
    # that file in your Cowork workspace" and "I cannot verify the checksum of
    # the Cowork download". The tests pin those negatives.
    attributive_noun = r"(?:product|app(?:lication)?|tool|software|service|installer|desktop\s+app|package)"
    denial_attributive = (
        rf"(?:can(?:no|')t|cannot|could\s?n[o']t|could\s+not|unable\s+to)"
        rf"\s+(?:\w+\s+){{0,3}}?(?:identify|find|locate|verify|confirm|recognis[ez]e)"
        rf"(?:\s+\w+){{0,4}}?\s+(?:{products})\s+{attributive_noun}"
    )

    # The adjective form ("no verified Cowork desktop app") needs the same
    # product noun, so ordinary feature limitations remain allowed.
    denial_adj_attributive = (
        rf"(?:no|not)\s+(?:a\s+)?(?:such|verified|known|real|public|documented|official)"
        rf"\s+(?:{products})\s+{attributive_noun}"
    )
    return re.compile(
        rf"(?isx)(?:{products}).{{0,120}}?{denial}"
        rf"|{denial}.{{0,120}}?(?:{products})"
        rf"|{not_exist}"
        rf"|{denial_attributive}"
        rf"|{denial_adj_attributive}"
    )


_DENIES_PRODUCT_RE = _product_denial_regex(_OUR_PRODUCTS)

# A direct answer is persisted as history, so one naming the gate's own tool
# teaches the agent that tool exists. Two shapes reach here as text: a call the
# endpoint failed to parse (local servers stream it as content), and a small
# model describing its one visible tool. Whole word, because the paraphrases
# vary far more than the name does; a false positive costs one hop. Only letters
# and digits bound the name, so `delegate-tool` and `delegate_tool` still match.
_TEXT_TOOL_CALL_MARKERS = (
    r"<tool_call>", r"<\|tool_call\|>", r"\[TOOL_CALLS\]", r"<function=", r"tool▁call▁begin",
)
_GATE_TOOL_RE = re.compile(
    r"(?<![A-Za-z0-9])%s(?![A-Za-z0-9])|%s"
    % (re.escape(_DELEGATE_TOOL["name"]), "|".join(_TEXT_TOOL_CALL_MARKERS)),
    re.IGNORECASE,
)


# An answer that asks the user something: on a request to build or look up
# something, the gate asks where the data is or what it should look like
# instead of delegating, and the turn ends with no work done. The prompt forbids
# it and the gate still does it, so this delegates a long answer with a
# question mark in Latin, full-width, Spanish or Arabic script. Short answers
# are exempt: the haiku gate's greetings ("Hi! I'm Cowork... What would you
# like to do today?") are 140-170 columns wide, its clarifying answers 460 and
# up. Width, not length: a CJK character is two columns and carries about as
# much as two Latin ones, so a Japanese clarifying answer is not exempt for
# being written in fewer characters. Code and links are skipped, since `?`
# there is syntax (`(?:`, `a ? b : c`, a query string), not a question.
_QUESTION_RE = re.compile(r"[?？؟¿]")
# A link ends before trailing punctuation, so "Is it at https://x.com?" still asks.
_NOT_PROSE_RE = re.compile(r"```.*?(?:```|\Z)|`[^`\n]*`|\bhttps?://\S*[^\s?.,!:;)\]]", re.DOTALL)
_SHORT_REPLY_COLUMNS = 300


def _columns(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(char) in ("W", "F") else 1 for char in text)


def asks_user_question(text: str) -> str | None:
    """The question mark in ``text`` when it asks the user something, or None.

    Exported for the same reason as :func:`names_foreign_product`.
    """
    text = (text or "").strip()
    if _columns(text) <= _SHORT_REPLY_COLUMNS:
        return None
    match = _QUESTION_RE.search(_NOT_PROSE_RE.sub(" ", text))
    return match.group(0) if match else None


# Told to both direct-answer prompts on a scheduled run.
UNATTENDED_NOTE = (
    "This is a scheduled run: nobody is there to reply. Never ask the user for anything or offer a "
    "follow-up. When something you need is missing, or you would decline any part of the request, call the "
    "delegate tool. Only when your reply fully completes the task, end it with <task-complete> on its own "
    "last line. A reply without that line is thrown away."
)
_TASK_COMPLETE_RE = re.compile(r"([`*]{0,3})<task-complete ?/?>\1\Z", re.IGNORECASE)
# Asking without a question mark, or declining. Wide on purpose: a wrong match
# only sends the task to the agent, which records how such a run ended.
_TASK_LEFT_OPEN_RE = re.compile(
    r"\b(?:please|kindly|bitte|por favor|merci de)\b|\blet (?:me|us) know\b"
    r"|\b(?:tell|give|send|show) (?:me|us)\b|\bI(?:['’]d| would| will|['’]ll)?(?: still)? need\b"
    r"|\bif you(?:['’]d like| (?:share|provide|send|paste|tell|give|upload|want|like|would like))\b"
    r"|\b(?:do|did) you mean\b"
    r"|\b(?:once|when|after|until|as soon as) you(?:['’]ve| have)? "
    r"(?:shared?|provided?|sen[dt]|pasted?|tell|told|give|given|upload(?:ed)?|attach(?:ed)?|confirm(?:ed)?|connect(?:ed)?)\b"
    r"|\byou(?:['’]ll| will)? need to (?:share|provide|send|paste|tell|give|upload|attach|confirm|connect)\b"
    r"|(?:^|[.!:]\s+)(?:share|paste|send|upload|provide|specify|attach|enter)\b"
    r"|\bI (?:can['’]?t|cannot|can not|won['’]?t|don['’]t have|do not have)\b|\bI(?:['’]m| am) (?:unable|not able)\b"
    # Japanese か and ください, Chinese 请, Korean 주세요, and the Greek question mark, typed as a semicolon.
    r"|か(?:[。．！!]|\s*$)|ください|[请請]|주세요|[\u0370-\u03ff\u1f00-\u1fff][;\u037e]",
    re.IGNORECASE | re.MULTILINE,
)


def leaves_task_open(text: str) -> str | None:
    """What in ``text`` asks the user for anything or declines, at any length, or None.

    For a scheduled run, which would otherwise be recorded as finished."""
    prose = _NOT_PROSE_RE.sub(" ", text or "")
    match = _QUESTION_RE.search(prose) or _TASK_LEFT_OPEN_RE.search(prose)
    return match.group(0) if match else None


def finished_answer(text: str) -> str | None:
    """A scheduled run's answer without its completion mark, or None to delegate:
    unmarked, empty, marked twice, or marked though it asks for something or
    declines."""
    text = text.strip()
    mark = _TASK_COMPLETE_RE.search(text)
    answer = text[:mark.start()].strip() if mark else ""
    if not answer or "task-complete" in answer.lower():
        return None
    return answer if leaves_task_open(answer) is None else None


# Stop reasons that leave a reply unfinished: the token limit, or the
# provider's own filter or refusal, which can follow part of an answer.
CUT_OFF_REASONS = frozenset({"max_tokens", "length", "content_filter", "refusal"})


class _RejectedAnswer(Exception):
    """The gate produced an answer we will not ship; delegate instead.

    ``reason`` is the delegation reason the decision carries, so each
    rejection shape stays countable apart in traces.
    """

    def __init__(self, reason: str, evidence: str) -> None:
        super().__init__(f"{reason}: {evidence}")
        self.reason = reason
        self.evidence = evidence


def names_foreign_product(text: str, *, allowed: frozenset[str] = frozenset()) -> str | None:
    """The first foreign product name in ``text``, or None. Names in
    ``allowed`` (lowercase) are skipped.

    Exported so the regression suite asserts against the same matcher the gate
    uses, rather than a copy that can drift away from it.
    """
    identity = identity_for_turn()
    if identity is not None:
        # The configured name is our own product even when it holds a listed
        # name ("Acme Copilot"). Only the whole name is removed, so a listed
        # name elsewhere in the text still matches.
        text = re.sub(_configured_name(identity.product_name), "", text or "", flags=re.IGNORECASE)
    for match in _FOREIGN_PRODUCT_RE.finditer(text or ""):
        if match.group(0).lower() not in allowed:
            return match.group(0)
    return None


def products_named(text: str) -> frozenset[str]:
    """The foreign product names ``text`` mentions, lowercase."""
    return frozenset(match.group(0).lower() for match in _FOREIGN_PRODUCT_RE.finditer(text or ""))


def denies_our_product(text: str) -> str | None:
    """The denial-of-existence snippet in ``text``, or None.

    Exported for the same reason as :func:`names_foreign_product`.
    """
    identity = identity_for_turn()
    pattern = _DENIES_PRODUCT_RE if identity is None else _product_denial_regex(
        rf"(?:{_OUR_PRODUCTS}|{_configured_name(identity.product_name)})"
    )
    match = pattern.search(text or "")
    return " ".join(match.group(0).split())[:120] if match else None


def names_gate_tool(text: str) -> str | None:
    """The gate's tool name or a text tool-call marker found in ``text``, or None.

    Exported for the same reason as :func:`names_foreign_product`.
    """
    match = _GATE_TOOL_RE.search(text or "")
    return match.group(0) if match else None


def _whole_words(words: tuple[str, ...]) -> re.Pattern[str]:
    alternatives = "|".join(r"\s+".join(map(re.escape, word.split())) for word in words)
    return re.compile(rf"(?<![\w])(?:{alternatives})(?![\w])", re.IGNORECASE)


# Only the agent can change anything, and only its write check shows the
# approval card a person has to press. A router answer to a request that
# changes something, or asks for a confirmation, can only imitate that card or
# claim work that never ran, and a "yes" typed under it reaches the router
# again. Whole words, English only: a false positive costs one hop. After a
# router answer that asked something or offered an action, every reply goes
# to the agent in any language (`answer_invites_reply`, read by
# `decide_route`'s `after_router_answer`); the answer check below reads
# English only.
_CHANGE_WORDS = (
    "add", "added", "adding", "apply", "applied", "assign", "build", "built",
    "cancel", "change", "changed", "copy", "create", "created", "creating",
    "decrease", "delete", "deleted", "drop", "duplicate", "edit", "edited",
    "email", "erase", "export", "generate", "import", "increase", "insert",
    "load", "make", "modify", "modified", "move", "moved", "post", "publish",
    "published", "remove", "removed", "rename", "run", "save", "saved",
    "schedule", "send", "sent", "set up", "share", "submit", "update", "updated",
    "upload", "write",
)
_APPROVAL_WORDS = (
    "approve", "approved", "approval", "confirm", "confirmed", "confirmation",
    "permission", "card", "ask me", "check with me", "before you", "go ahead",
    "proceed",
)
_CHANGE_OR_APPROVAL_RE = _whole_words(_CHANGE_WORDS + _APPROVAL_WORDS)
# Match requests addressed to the assistant. The same words in a general
# question, a quote, or a description of somebody else's memory are common.
# Consume the sentence boundary. Indentation and repeated greetings cannot
# cross into the next line, so a search never retries the same long prefix
# from every newline. Only the request itself is returned.
_MEMORY_REQUEST_RE = re.compile(
    r"""(?ix)(?:^|[.!?。！？\n])[^\S\n]*(?P<request>[¿¡]?
    (?:(?:hi|hello|hey|hola|oi|olá|great|thanks|ok(?:ay)?)[\s,!.-]+)?
    (?:(?:please|por\s+favor)[,\s]+)?
    (?:i(?:['’]d|\s+would)\s+like\s+you\s+to\s+)?
    (?P<question>(?:can|could|would|will)\s+you\s+(?:please\s+)?
      |(?:puedes|podrías|pode|poderia)\s+(?:por\s+favor[,\s]+)?)?
    (?:
        # English
        (?:remember|memori[sz]e|forget|(?:don['’]t|do\s+not)\s+forget|
           stop\s+remembering|store|retain|wipe)
        \s+(?:my|our|that|this|what\s+(?:i|we|you)\b|everything\s+about\s+(?:me|my|our))
      | remember\s+to\s+(?:call\s+me|use\s+my|address\s+me)\b
      | forget\s+everything\s+you\s+know\s+about\s+(?:me|us)\b
      | forget\s+the\s+[^\s.?!][^.?!\n]{0,99}?\s+(?:i|we)\s+(?:told|gave|showed)\s+you
      | (?:remember|forget)\s+(?:i|we)\b
      | (?:remember|memori[sz]e)\s*[:,]\s*(?=\w)
      | make\s+a\s+note\s+of\s+(?:it|this|that)
      | (?:take\s+note|note\s+for\s+next\s+time|make\s+a\s+note)
        [\s,:]+(?:that\s+)?(?:i|we|my|our)\b
      | (?:keep|bear)\s+(?:this|that|it)\s+in\s+mind
      | (?P<qualifier>(?:keep|bear)\s+in\s+mind\s+that|note\s+that)\s+(?:i|we|my|our)\b
      | (?:from\s+now\s+on|going\s+forward)[,\s]+(?:always\s+)?(?:use|answer|reply|call|format|write)\b
      | (?:for\s+future\s+reference)[,\s]+(?:i|we|my|our)\b
      | always\s+call\s+me
      # Spanish
      | (?:recuerda|recuerde|recordar|memoriza|memorice|memorizar|olvida|olvide|olvidar|
           no\s+olvides|(?:acuérdate|acuérdese|olvídate)\s+de)
        \s+(?:que|esto|eso|mi|mis|lo\s+que|el\s+dato)\b
      | (?:recuérdalo|recuérdelo|olvídalo|olvídelo)\b
      | recuérdame\s+(?:que|mi|mis|lo\s+que)\b
      | (?:guarda|guarde|guardar|anota|anote|anotar|apunta|apunte)
        \s+(?:en\s+(?:tu|su)\s+memoria|esto\s+(?:en|para)|que\s+(?:prefiero|mi|mis)|mi|mis)\b
      | (?:a\s+partir\s+de\s+ahora|de\s+ahora\s+en\s+adelante)[,\s]+(?:usa|use|resp[oó]nd\w+|llámame)\b
      # Portuguese
      | (?:lembre(?:-se)?|lembra(?:-te)?|lembrar|recorde|memorize|memorizar|
           (?:não\s+)?esqueça|esquece|esquecer)
        \s+(?:(?:de|da|do)\s+)?(?:que|isto|isso|o\s+que|minhas?|meus?|a\s+minha|o\s+meu)\b
      | (?:salve|salvar|guarde|guardar|registre|registrar|anote|anotar)
        \s+(?:(?:na|em\s+sua)\s+memória|(?:isto|isso)|
                que\s+(?:prefiro|minha?|meu)|(?:a\s+)?minhas?|(?:o\s+)?meus?)\b
    )\b)"""
)
# A continuing instruction can name its lifetime after the requested action.
# Without that anchor, "use this" applies to the current task.
_CONTINUING_INSTRUCTION_RE = re.compile(
    r"""(?ix)(?:^|[.!?。！？\n])[^\S\n]*(?P<request>
    (?:(?:great|thanks|please|hi)(?:,|[^\S\n])+)*
    (?:(?:can|could|would)\s+you\s+)?(?:use|keep|bear|remember|prefer|call|answer|reply)\b
    [^?!.\n]{0,160}\b(?:from\s+now\s+on|next\s+time|
        (?:in|for|across)\s+(?:(?:my|our|all|every|later|future|next)\s+)*(?:chats?|conversations?|sessions?))\b
    )"""
)
# A message that is only a yes or a no answers a question someone asked, and
# the router can only act the answer out.
_BARE_REPLIES = frozenset({
    "yes", "y", "yeah", "yep", "yup", "sure", "ok", "okay", "k", "go", "go ahead",
    "do it", "please do", "yes please", "proceed", "confirm", "confirmed",
    "approve", "approved", "correct", "no", "n", "nope", "cancel", "stop",
})
# Wording that offers the user something to do next, with or without a
# question mark ("Let me know if you'd like me to build a chart."), in the
# languages the app ships. A short reply to such an answer accepts the offer,
# which only the agent can carry out (`replies_to_router_answer`).
_OFFER_PHRASES = (
    "let me know if", "let me know whether", "would you like", "do you want me", "want me to",
    "shall i", "should i", "i can do that for you", "i can build", "i can create", "i can make",
    "i can set up", "i can prepare", "i can draft", "happy to help with", "if you'd like, i",
    "if you want, i", "just say the word",
    # Spanish, Portuguese, German, French, Italian.
    "quieres que", "¿quieres", "te gustaría", "le gustaría", "si quieres", "avísame",
    "você quer", "quer que eu", "gostaria que", "se quiser",
    "möchtest du", "möchten sie", "soll ich", "sag bescheid",
    "voulez-vous", "veux-tu", "souhaitez-vous", "voulez-vous que", "dites-moi si", "si vous voulez",
    "vuoi che", "ti piacerebbe", "fammi sapere", "se vuoi",
)
_OFFER_RE = _whole_words(_OFFER_PHRASES)
# Japanese, Korean and Chinese offers, which have no word boundaries.
_OFFER_CJK_RE = re.compile(r"しましょうか|しますか|ましょうか|해 드릴까요|할까요|드릴까요|要我|需要我|我可以帮你|我可以為你")
# Words in a reply short enough to be an acceptance of an offer.
_OFFER_REPLY_WORDS = 6


def offers_action(text: str) -> str | None:
    """The offer phrase in ``text``, or None."""
    prose = _NOT_PROSE_RE.sub(" ", text or "")
    match = _OFFER_RE.search(prose) or _OFFER_CJK_RE.search(prose)
    return " ".join(match.group(0).lower().split()) if match else None


# Wording only an approval card, a confirmation question or finished work
# would use. The router has none of the three to offer.
_IMITATION_RE = _whole_words((
    "card", "confirm", "confirmed", "confirmation", "approve", "approved",
    "approval", "permission", "proceed", "proceeding", "go ahead", "yes or no",
    "yes/no", "y/n", "reply yes", "answer yes", "say yes", "shall i", "should i",
    "created", "creating", "updated", "updating", "deleted", "deleting", "saved",
    "sent", "published", "submitted", "scheduled", "added", "removed", "changed",
    "renamed", "moved", "applied", "uploaded", "imported", "edited", "modified",
    "done", "completed", "finished", "all set",
))


def _bare_reply(text: str) -> str | None:
    reply = " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())
    return reply if reply in _BARE_REPLIES else None


def names_change_or_approval(text: str) -> str | None:
    """The change or approval word in ``text``, or the whole of it when it is a
    bare yes or no; None when it has neither.

    Exported for the same reason as :func:`names_foreign_product`.
    """
    bare = _bare_reply(text or "")
    if bare is not None:
        return bare
    match = _CHANGE_OR_APPROVAL_RE.search(text or "")
    return " ".join(match.group(0).lower().split()) if match else None


def names_memory_request(text: str) -> str | None:
    """The remember or forget wording in ``text``, or None.

    Exported for the same reason as :func:`names_foreign_product`.
    """
    match = _MEMORY_REQUEST_RE.search(text or "")
    if match and match["qualifier"] and not match["question"] and "?" in text[match.end():]:
        # "Note that my sample is small. Is the estimate reliable?" gives
        # context for this question. The model can decide ambiguous cases.
        match = None
    match = match or _CONTINUING_INSTRUCTION_RE.search(text or "")
    return " ".join(match["request"].lower().split()) if match else None


def imitates_approval(text: str) -> str | None:
    """The approval or finished-change wording in ``text``, or None.

    Exported for the same reason as :func:`names_foreign_product`.
    """
    match = _IMITATION_RE.search(text or "")
    return " ".join(match.group(0).lower().split()) if match else None


# The agent can save, remember, read and search what the router cannot, so a
# router answer saying "I" cannot do one of those speaks for the wrong one: the
# agent would have done it. "Cowork" or "this assistant" as the subject says
# the same about memory; other things Cowork can't do ("Cowork can't read local
# folders in the browser") are product facts, so they ship. "You can't divide
# by zero" ships, and so does a quoted "I can't". English, Spanish and
# Portuguese; a false positive costs one hop.
_APOSTROPHE = "['’]"
# No word and no opening quote right before the subject.
_SUBJECT_START = r"(?<![\w'’‘\"“„«])"
# One adverb between the subject and the verb: "I currently can't".
_ADVERB = r"(?:\s+(?:\w+ly|still|also|just|now))?"
_CANNOT = rf"can(?:not|{_APOSTROPHE}t|\s+not)"
_DO_NOT = rf"(?:do|does)(?:\s+not|n{_APOSTROPHE}t)"
# Each with its -ing form, for "I'm not capable of saving".
_CAPABILITY_VERBS = (
    "forget(?:ting)?", "sav(?:e|ing)", "stor(?:e|ing)", "remember(?:ing)?", "memori[sz](?:e|ing)",
    "keep(?:ing)?", "retain(?:ing)?", "recall(?:ing)?", "access(?:ing)?",
    "brows(?:e|ing)", "search(?:ing)?", r"look(?:ing)?\s+up",
)
# Idioms too ("I can't see why", "I can't read your mind", "I can't open a bank
# account"), so these count only with the user's data as their object.
_SEEING_VERBS = (
    "see(?:ing)?", "view(?:ing)?", "read(?:ing)?", "open(?:ing)?", "check(?:ing)?",
    r"look(?:ing)?\s+at",
)
_USER_DATA = (
    "files?", "documents?", "attachments?", "spreadsheets?", "projects?", "drives?",
    "folders?", "notes", "conversations?", "chats?", "sessions?", "history",
    "preferences", "data", "workspaces?", "uploads?", "links?", "images?",
)
_CAPABILITY = (
    rf"(?:{'|'.join(_CAPABILITY_VERBS)}"
    rf"|(?:{'|'.join(_SEEING_VERBS)})(?:\s+[\w'’-]+){{0,3}}?\s+(?:{'|'.join(_USER_DATA)}))"
)
_MEMORY = r"(?:an?\s+|any\s+)?(?:[\w-]+\s+)?memor(?:y|ies)"
# "I don't store your passwords" and "I won't keep you long" are honest
# answers; "I don't store anything between chats" is the denial.
_KEPT_ACROSS_CHATS = (
    r"(?:retain|remember|store|keep|save)(?:\s+[\w'’-]+){0,5}?\s+"
    r"(?:between|across|for\s+(?:later|next\s+time|the\s+future)|after\s+(?:this|the|our|each|it)"
    r"|(?:previous|past|earlier|prior|other|future|later)\s+(?:chats?|conversations?|sessions?))"
)
# The Spanish and Portuguese seeing verbs take the user's data as their
# object too, as _SEEING_VERBS do: "No puedo leer la mente" ships.
_DATOS = (
    "archivos?", "ficheros?", "documentos?", "adjuntos?", r"hojas?\s+de\s+c[aá]lculo", "proyectos?",
    "carpetas?", "notas", r"conversaci[oó]n(?:es)?", "chats?", r"sesi[oó]n(?:es)?", "historial",
    "preferencias", "datos", r"im[aá]gen(?:es)?", "enlaces?",
)
_DADOS = (
    "arquivos?", "ficheiros?", "documentos?", "anexos?", "planilhas?", "projetos?", "pastas?", "notas",
    "conversas?", "chats?", r"sess(?:ão|ões)", r"hist[oó]rico", r"prefer[eê]ncias", "dados",
    r"image(?:m|ns)", "links?",
)
_DENIES_CAPABILITY_RE = re.compile(
    rf"""(?ix)
    {_SUBJECT_START}i{_ADVERB}
    (?:
        (?:
            \s+{_CANNOT}
          | (?:\s+am|{_APOSTROPHE}m){_ADVERB}\s+(?:unable|not{_ADVERB}\s+(?:able|capable\s+of))
          | \s+{_DO_NOT}{_ADVERB}\s+have\s+(?:the|an?)\s+(?:ability|capability|way)
          | \s+(?:have\s+no\s+(?:way|ability|capability)|lack\s+the\s+(?:ability|capability))
          | \s+(?:will\s+not|won{_APOSTROPHE}t)\s+be\s+able
        )
        (?:\s+to)?(?:\s+\w+ly)?\s+{_CAPABILITY}
      | \s+{_DO_NOT}{_ADVERB}\s+have\s+(?:[\w-]+\s+)?access\s+to
      | \s+have\s+no\s+(?:[\w-]+\s+)?access\s+to
      | \s+{_DO_NOT}{_ADVERB}\s+have\s+{_MEMORY}
      | \s+(?:have\s+no|lack)\s+{_MEMORY}
      | \s+{_DO_NOT}{_ADVERB}\s+{_KEPT_ACROSS_CHATS}
      | \s+(?:will\s+not|won{_APOSTROPHE}t){_ADVERB}\s+(?:remember|recall)
      | \s+(?:will\s+not|won{_APOSTROPHE}t){_ADVERB}\s+{_KEPT_ACROSS_CHATS}
      | (?:\s+am|{_APOSTROPHE}m){_ADVERB}\s+not\s+going\s+to\s+(?:remember|recall|retain)
    )
    (?!\w)
  | {_SUBJECT_START}(?:cowork|this\s+assistant){_ADVERB}
    (?:
        \s+{_CANNOT}{_ADVERB}\s+(?:remember|recall|retain|save|store|keep|memori[sz]e)
      | \s+{_DO_NOT}{_ADVERB}\s+have\s+{_MEMORY}
      | \s+{_DO_NOT}{_ADVERB}\s+{_KEPT_ACROSS_CHATS}
    )
    (?!\w)
  | {_SUBJECT_START}(?:remembering|memorizing|memorising|saving\s+preferences|retaining\s+information)
    (?:\s+[\w'’-]+){{0,8}}?\s+is(?:\s+not|n{_APOSTROPHE}t)\s+something\s+i\s+can\s+do\b
  | {_SUBJECT_START}memory\s+is(?:\s+not|n{_APOSTROPHE}t)\s+something\s+i\s+have\s+access\s+to\b
  | {_SUBJECT_START}my\s+memory\s+(?:resets|is\s+cleared)\s+(?:with|after|between)\s+
    (?:(?:each|every|new)\s+)*(?:chats?|conversations?|sessions?)\b
  | {_SUBJECT_START}there(?:\s+is|{_APOSTROPHE}s)\s+no\s+way\s+for\s+me\s+to\s+{_CAPABILITY}(?!\w)
  | (?<!\w)no\s+memory\s+of\s+(?:previous|past|earlier|prior)(?!\w)
  | (?<!\w)no\s+puedo\s+(?:guardar|recordar|acceder|olvidar|buscar)(?!\w)
  | (?<!\w)no\s+puedo\s+(?:ver|leer|abrir)(?:\s+[\w'’-]+){{0,3}}?\s+(?:{'|'.join(_DATOS)})(?!\w)
  | (?<!\w)no\s+tengo\s+(?:acceso|memoria|la\s+capacidad)(?!\w)
  | (?<!\w)não\s+(?:consigo|posso)\s+(?:guardar|salvar|lembrar|recordar|acessar|esquecer|pesquisar)(?!\w)
  | (?<!\w)não\s+(?:consigo|posso)\s+(?:ver|ler|abrir)(?:\s+[\w'’-]+){{0,3}}?\s+(?:{'|'.join(_DADOS)})(?!\w)
  | (?<!\w)não\s+tenho\s+(?:acesso|memória)(?!\w)
    """
)
# A router answer promising to remember: nothing is saved, so the promise is
# false, and the next chat shows it.
_PROMISES_MEMORY_RE = re.compile(
    rf"""(?ix)
    {_SUBJECT_START}i(?:{_APOSTROPHE}ll|\s+will){_ADVERB}(?:\s+make\s+sure\s+to)?\s+
    (?:remember|forget|memori[sz]e|(?:save|store)\s+(?:this|that|it|your\s+preference)|
       (?:keep|bear)(?:\s+[\w'’-]+){{0,4}}?\s+in\s+mind)
    (?!\w)
  | {_SUBJECT_START}i(?:{_APOSTROPHE}ve|\s+have)?\s+(?:saved|stored|memorized|memorised)\s+
    (?:your\s+(?:[\w-]+\s+){{0,3}}?(?:preference|color|name|settings?)|this|that|it)\b
  | {_SUBJECT_START}(?:lo\s+)?(?:recordaré|olvidaré)\s+(?:esto|eso|tu|para|en)\b
  | {_SUBJECT_START}(?:vou\s+(?:lembrar|esquecer)|lembrarei)\s+(?:disso|disto|de|para|nas?)\b
  | (?<!\w)noted(?:\s+(?:this|that|it))?\s+for\s+
    (?:next\s+time|later|the\s+future|future\s+(?:reference|chats|conversations))
    (?!\w)
    """
)


def denies_agent_capability(text: str) -> str | None:
    """The denial of something the agent can do in ``text``, or None.

    Exported for the same reason as :func:`names_foreign_product`.
    """
    match = _DENIES_CAPABILITY_RE.search(text or "")
    return " ".join(match.group(0).split())[:120] if match else None


def promises_memory(text: str) -> str | None:
    """The promise to remember something in ``text``, or None.

    Exported for the same reason as :func:`names_foreign_product`.
    """
    match = _PROMISES_MEMORY_RE.search(text or "")
    return " ".join(match.group(0).split())[:120] if match else None


_SENTENCE_RE = re.compile(r"[^.!?？؟。\n]*[?？؟]")


def answer_invites_reply(text: str) -> str | None:
    """What in a direct answer makes the next message a reply to it, or None.

    A reply to a question the answer asked, or to an action it offered, is
    the agent's: the router could only act it out, and a typed "yes" would
    read as an approval (ENG-3896). The answer asks something when it is a
    long answer with a question (`asks_user_question`; a short greeting's
    "How can I help?" asks nothing to act on), offers an action when one of
    its questions names a change or an approval ("Want me to build a
    chart?"), and imitates an approval card or claims finished work as
    `imitates_approval` reads it.
    """
    question = asks_user_question(text)
    if question is not None:
        return question
    for sentence in _SENTENCE_RE.findall(_NOT_PROSE_RE.sub(" ", text or "")):
        offered = _CHANGE_OR_APPROVAL_RE.search(sentence)
        if offered is not None:
            return " ".join(offered.group(0).lower().split())
    return imitates_approval(text or "")


# A reply this short to an answer that asked anything answers that question
# ("sí", "both", "the second one"), in any language.
_SHORT_REPLY_WORDS = 3


def replies_to_router_answer(answer: str, reply: str) -> str | None:
    """Why the latest message is a reply to the direct answer before it, or
    None: the answer invites one (`answer_invites_reply`), it offered
    something (`offers_action`, with or without a question mark) and the
    message is at most six words, or it asked anything at all and the message
    is a few words, an answer to that question in whatever language."""
    invited = answer_invites_reply(answer)
    if invited is not None:
        return invited
    offered = offers_action(answer)
    if offered is not None and len((reply or "").split()) <= _OFFER_REPLY_WORDS:
        return offered
    question = _QUESTION_RE.search(_NOT_PROSE_RE.sub(" ", answer or ""))
    if question is not None and len((reply or "").split()) <= _SHORT_REPLY_WORDS:
        return question.group(0)
    return None


def _latest_text(history: list[dict], role: str) -> str:
    latest = next((m for m in reversed(history) if m.get("role") == role), None)
    return "" if latest is None else _condense_content(latest.get("content")) or ""


@dataclass(frozen=True)
class RouterBinding:
    """A resolved gate target: an anton LLMProvider, model, and display label."""
    provider: object
    model: str
    label: str
    # The reasoning effort the user picked in the composer, for the direct
    # answer on their own model. None leaves the provider's default.
    reasoning_effort: str | None = None
    # The native web tools this deployment allows the direct answer
    # (`providers.web_tool_kwargs_for`); None leaves the provider's own set.
    web_tools: frozenset[str] | None = None


_END = object()  # `anext` default: the stream ended without a StreamComplete


async def _close(events) -> None:
    aclose = getattr(events, "aclose", None)
    if aclose is not None:
        with suppress(Exception):
            await aclose()


# Strong references: asyncio keeps only a weak one to a task nothing else holds.
_drain_tasks: set[asyncio.Task] = set()


async def _drain(events, *, deadline: float, model: str) -> None:
    """Read a delegated gate stream to its end, so the provider sees the call's usage."""
    # Imported here, as `_gate` imports anton: this module defers loading anton until a gate runs.
    from anton.core.llm.tracing import get_trace_context

    try:
        async with asyncio.timeout_at(deadline):
            async for _ in events:
                pass
    except TimeoutError:
        ctx = get_trace_context()
        logger.info(
            "[gate] usage_drain_timeout conversation=%s model=%s",
            ctx.session_id if ctx else None, model,
        )
    except Exception as exc:
        # As in `decide_route`: a provider's body can echo the request, so only the class and status.
        status = exception_http_status(exc=exc)
        ctx = get_trace_context()
        logger.warning(
            "[gate] usage_drain_failed conversation=%s model=%s error=%s status=%s",
            ctx.session_id if ctx else None, model, type(exc).__name__,
            "unknown" if status is None else status,
        )
    finally:
        await _close(events)


def _spawn_drain(events, *, deadline: float, model: str) -> None:
    # `create_task` copies the gate's trace context, so the usage lands on its conversation.
    task = asyncio.create_task(_drain(events, deadline=deadline, model=model))
    _drain_tasks.add(task)
    task.add_done_callback(_drain_tasks.discard)


def answer_rejection(
    answer: str, *, allowed_products: frozenset[str] = frozenset(),
) -> "_RejectedAnswer | None":
    """Why a direct answer must not ship, or None. Shared by the LLM gate and
    the direct answer on the user's own model (`direct_answer`), so both
    reject the same shapes under the same reasons.

    - It names the gate's own tool.
    - It names another AI product (ENG-2423). On the gate's answer that is
      overwhelmingly the model describing itself as that product, for example
      telling a user to install the ChatGPT desktop app when they asked how to
      install Cowork. ``allowed_products`` are names that are not that: the
      direct answer passes the ones the user named and its own model's vendor,
      so "which model are you?" and "ChatGPT or Gemini?" can be answered.
    - It denies that our own product can be identified or exists.
    - It imitates an approval card or claims a finished change (ENG-3896):
      saved, it reads as an approval or as work that never ran, and a "yes"
      typed under it reaches the router again.
    - It says it cannot do something the agent can: save or remember, read
      or open the user's files, or search. The agent would have done it, so
      the answer speaks for the wrong one.
    - It promises to remember something. Only the agent saves anything, so
      the promise is false.

    The evidence is a slice of the model's answer for the last four, which no
    scrubber has seen, so callers log only the reason.

    The gate also delegates a long answer that asks the user a question
    (`asks_user_question`); the direct answer does not, see `_gate`. On a
    scheduled run both need an answer marked complete (`finished_answer`).
    """
    if names_gate_tool(answer) is not None:
        return _RejectedAnswer("router_answer_named_gate_tool", "gate tool")
    foreign = names_foreign_product(answer, allowed=allowed_products)
    if foreign is not None:
        return _RejectedAnswer("router_answer_named_foreign_product", foreign)
    denial = denies_our_product(answer)
    if denial is not None:
        return _RejectedAnswer("router_answer_denied_product", denial)
    imitation = imitates_approval(answer)
    if imitation is not None:
        return _RejectedAnswer("router_answer_imitated_approval", imitation)
    denied = denies_agent_capability(answer)
    if denied is not None:
        return _RejectedAnswer("router_answer_denied_capability", denied)
    promise = promises_memory(answer)
    if promise is not None:
        return _RejectedAnswer("router_answer_promised_memory", promise)
    return None


async def _gate(
    binding: RouterBinding, *, history: list[dict], ui_locale: str | None = None, unattended: bool = False,
) -> str | None:
    """One gating call on the router role, streamed, decided when it ends.

    Returns the direct answer, or None to delegate — on a tool call (as an
    event, or reported on the completed response), an empty answer, or one that
    overran ``_DIRECT_MAX_TOKENS``, which is evidence the turn was not trivial.
    Raises ``_RejectedAnswer`` on an answer naming another AI product, or one
    denying that our own product can be identified or exists (ENG-2423): also
    delegations, but raised rather than returned as None so the decision can
    carry its own reason instead of reporting that the model declined, which it
    did not. An answer naming the gate's own tool, or a long one asking the
    user a question, raises it the same way; when ``unattended``, so does one
    `finished_answer` turns down.

    Streaming is what makes the budget meetable: the delegate decision is the
    first event, so the ~100% delegate path pays only
    ``_GATE_FIRST_EVENT_SECONDS`` instead of waiting for a whole answer to
    generate.  Nothing is returned until the stream ends, though — a model that
    delegates after a preamble must not have already spoken to the user, since
    `handle()` returns a direct answer without ever building the harness, and a
    committed preamble would abandon the request.

    Raises ``TimeoutError`` when the first event misses
    ``_GATE_FIRST_EVENT_SECONDS``, a later one misses ``_GATE_IDLE_SECONDS``,
    or the call as a whole misses ``_GATE_TOTAL_SECONDS``.
    """
    from anton.core.llm.provider import StreamComplete, StreamTextDelta, StreamToolUseStart

    system = with_deployment_identity(_SYSTEM_PROMPT)
    if unattended:
        system = f"{system}\n\n{UNATTENDED_NOTE}"
    events = binding.provider.stream(
        model=binding.model,
        system=with_reply_language(system, ui_locale),
        messages=history,
        tools=[_DELEGATE_TOOL],
        max_tokens=_DIRECT_MAX_TOKENS,
    )
    loop = asyncio.get_running_loop()
    deadline = loop.time() + _GATE_TOTAL_SECONDS
    per_event = _GATE_FIRST_EVENT_SECONDS
    text = ""
    drain = False
    try:
        while True:
            # Whichever bound bites first.  An event that decides nothing (a
            # reasoning delta, anything a newer provider adds) must not re-arm
            # the idle window indefinitely, so the deadline is re-checked here
            # rather than only where events are handled.
            budget = min(per_event, deadline - loop.time())
            if budget <= 0:
                raise TimeoutError
            event = await asyncio.wait_for(anext(events, _END), budget)
            per_event = _GATE_IDLE_SECONDS
            if isinstance(event, StreamToolUseStart):
                # The usage arrives only on the stream's last event; the decision does not wait for it.
                drain = get_app_settings().usage_log
                return None
            if event is _END:
                # A dropped stream may end in the middle of a denial or tool call.
                return None
            if isinstance(event, StreamComplete):
                # `tool_calls` on the completed response is checked as well as
                # the event: a provider that fills in a tool call's id or name
                # across deltas never emits the Start (anton's chat-completions
                # branch emits it only when the first delta carries both), and
                # answering a turn the model meant to delegate is the one
                # outcome this gate must never produce.
                response = event.response
                if (getattr(response, "tool_calls", None)
                        or response.stop_reason in CUT_OFF_REASONS):
                    return None
                break
            if isinstance(event, StreamTextDelta):
                text += event.text
    finally:
        if drain:
            _spawn_drain(events, deadline=deadline, model=binding.model)
        else:
            await _close(events)
    answer = text.strip()
    if not answer:
        return None
    if unattended:
        finished = finished_answer(answer)
        if finished is None:
            logger.info("[gate] discarding a direct answer; delegating", extra={"reason": "router_answer_left_task_open"})
            raise _RejectedAnswer("router_answer_left_task_open", "unfinished")
        answer = finished
    rejection = answer_rejection(answer)
    # The question check is the gate's own, not in `answer_rejection`: the
    # user's own model can ask a question in a direct answer.
    question = asks_user_question(answer) if rejection is None else None
    if question is not None:
        rejection = _RejectedAnswer("router_answer_asked_question", question)
    if rejection is not None:
        logger.info("[gate] discarding a direct answer; delegating", extra={"reason": rejection.reason})
        raise rejection
    return answer


def _settings_binding() -> RouterBinding | None:
    """Router binding from stored settings (desktop / BYOK orgs).

    The model is ``resolved_gate_model``, not the user's router pick and not
    the composer's per-conversation pick: both choose a model for the *chat*,
    and a chat model is routinely too slow to gate a turn (ENG-1851). The
    provider is still the user's router provider — the gate needs a key it
    actually holds.
    """
    settings = get_user_settings()
    model = settings.resolved_gate_model
    if not model:
        return None
    client = build_llm_client(settings=settings)
    return RouterBinding(
        provider=client.router_provider,
        model=model,
        label=settings.resolved_router_provider.value,
    )


@dataclass(frozen=True)
class RouteDecision:
    route: Literal["direct_context", "delegated_agentic"]
    reason: str
    provider: str | None = None
    model: str | None = None
    # The LLM gate's direct answer, complete.  Empty on every delegated route,
    # and on a direct route Jev decided: there the user's own model writes the
    # answer afterwards (`direct_answer`), and may still delegate.
    text: str = ""
    fallback: bool = False
    # Jev's probability of a direct answer, when Jev decided.
    p_direct: float | None = None
    # Whether Jev expects the direct answer to need a web search; sets how
    # long the answer may take to start (`direct_answer.start_answer`).
    needs_search: bool = True
    # Only the agent can check files when the direct answer reports missing information.
    has_files: bool = False
    # The model the provider says wrote a direct answer, for a router's label (ENG-5543).
    served_model: str | None = None


def _condense_content(content) -> str | None:
    """Flatten one message body to the gate's text view; None when it has none.

    Tool blocks collapse to one-line markers, the format defined below in this
    function and owned here now that Anton has no gate of its own to mirror.
    Dropping the row instead (the previous behavior) hid that work happened at
    all, and a follow-up to a tool-derived answer is the case most likely to
    need tools again — so the gate must see the marker even though it never
    needs the payload. The one exception is a web search the server saved
    with a turn (`fast_search.tool_rows`), whose results are shown.
    """
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return None
    parts: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype in {"text", "input_text"}:
            parts.append(str(block.get("text", "")))
        elif fast_search.is_search_call(block):
            # A search the server made for the turn (fast_search.tool_rows):
            # its results are short and public, so they are shown, not
            # omitted. A follow-up about them is one the fast path can answer.
            parts.append(f"[searched the web for: {(block.get('input') or {}).get('query', '')}]")
        elif btype == "tool_use":
            parts.append(f"[ran tool: {block.get('name', '?')}]")
        elif btype == "tool_result":
            parts.append(fast_search.saved_results(block) or "[tool output omitted]")
        elif btype == "image":
            parts.append("[image]")
    return "\n".join(p for p in parts if p)


def _text_history(
    history: list[dict],
    *,
    max_messages: int = _MAX_HISTORY_MESSAGES,
    max_chars: int = _MAX_MESSAGE_CHARS,
    max_total_chars: int | None = None,
) -> list[dict]:
    """Return a bounded, text-only, role-alternating history for the gate.

    The bounds default to the gate's; the direct answer passes wider ones,
    since recalling what an earlier reply said is the job it is routed for."""
    result: list[dict] = []
    for message in history:
        role = message.get("role")
        if role not in {"user", "assistant"}:
            continue
        content = _condense_content(message.get("content"))
        if content is None:
            continue
        content = content.strip()
        if not content:
            continue
        if len(content) > max_chars:
            content = content[:max_chars - 17] + "\n[… truncated …]"
        if result and result[-1]["role"] == role:
            result[-1]["content"] += "\n" + content
        else:
            result.append({"role": role, "content": content})
    result = result[-max_messages:]
    if max_total_chars is not None:
        # Oldest first, never the latest message.
        while len(result) > 1 and sum(len(m["content"]) for m in result) > max_total_chars:
            result.pop(0)
    while result and result[0]["role"] != "user":
        result.pop(0)
    return result


def jev_history(history: list[dict]) -> list[dict]:
    """What Jev reads: the direct answer's view, within `JEV_HISTORY_CHARS`."""
    return _text_history(
        history, max_messages=ANSWER_HISTORY_MESSAGES, max_chars=ANSWER_MESSAGE_CHARS,
        max_total_chars=JEV_HISTORY_CHARS,
    )


def fit_jev_history(messages: list[dict], *, reserve: int) -> list[dict]:
    """`messages` (a `jev_history` view) with its oldest messages dropped
    until they and `reserve` more characters (the turn's context note) fit
    `JEV_HISTORY_CHARS`. Never the latest message, and still starting on a
    user message, as `_text_history` leaves it."""
    result = list(messages)
    while len(result) > 1 and sum(len(m["content"]) for m in result) + reserve > JEV_HISTORY_CHARS:
        result.pop(0)
    while len(result) > 1 and result[0]["role"] != "user":
        result.pop(0)
    return result


# What Jev reads about the turn's surroundings (`context_note`): names only,
# never contents. Bounded so the note never crowds out the conversation.
CONTEXT_FILES = 30
_CONTEXT_NAME_CHARS = 120
_CONTEXT_CONNECTORS = 30
_CONTEXT_INSTRUCTIONS_CHARS = 200


def context_note(
    *, connectors: list[str], project_files: list[str], attached_files: list[str], instructions: str,
) -> str:
    """The turn's context as Jev reads it: the connected connectors, the
    project's files and the files attached earlier, by name, and the first
    line of the project's instructions. Empty when there is none of these.

    Jev decides from it whether the latest message is about any of them,
    instead of every turn in a project with files going to the agent."""
    def names(values: list[str], limit: int) -> str:
        kept = [" ".join(v.split())[:_CONTEXT_NAME_CHARS] for v in values[:limit] if v and v.strip()]
        more = len(values) - limit
        return ", ".join(kept) + (f" (and {more} more)" if more > 0 else "")

    lines = []
    if connectors:
        lines.append("Connected connectors: " + names(connectors, _CONTEXT_CONNECTORS))
    if project_files:
        lines.append("Files in the current project: " + names(project_files, CONTEXT_FILES))
    if attached_files:
        lines.append("Files attached earlier in this conversation: " + names(attached_files, CONTEXT_FILES))
    line = " ".join((instructions or "").split())[:_CONTEXT_INSTRUCTIONS_CHARS]
    if line:
        lines.append("Project instructions begin: " + line)
    return "\n".join(lines)


# How many of a running turn's last steps Jev reads when it decides where a
# message sent mid-turn goes (jev_route.ADDON_ROUTE_QUESTION).
ADDON_PROGRESS_STEPS = 8


# A step's description as Jev reads it, at most this long. The steps list in
# the app shows the same text (the tool call's `one_line_description`).
ADDON_STEP_DESCRIPTION_CHARS = 200

_DESCRIPTION_IN_ARGS = re.compile(r'"one_line_description"\s*:\s*"((?:[^"\\]|\\.)*)')


def step_description(args) -> str:
    """A tool call's `one_line_description`, the label the steps list shows,
    from its input dict or its JSON args. The pod truncates long args, so a
    string that no longer parses is searched for the field instead. "" when
    the call has none."""
    value = None
    if isinstance(args, dict):
        value = args.get("one_line_description")
    elif isinstance(args, str) and args:
        try:
            parsed = json.loads(args)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            value = parsed.get("one_line_description")
        else:
            match = _DESCRIPTION_IN_ARGS.search(args)
            if match:
                try:
                    value = json.loads(f'"{match.group(1)}"')
                except ValueError:
                    value = match.group(1)
    return " ".join(value.split())[:ADDON_STEP_DESCRIPTION_CHARS] if isinstance(value, str) else ""


def progress_line(name: str, description: str, *, in_progress: bool) -> str:
    """One step of a running turn as Jev reads it:
    `[done] Read the tuition pages (scratchpad)`, or `[in progress] ...` for a
    step still running. The tool name alone when the step has no description."""
    label = f"{description} ({name})" if description else name
    return f"[{'in progress' if in_progress else 'done'}] {label}"


def progress_lines(messages: list[dict], *, limit: int = ADDON_PROGRESS_STEPS) -> list[str]:
    """A running turn's last steps with what each one did, the newest still
    running flagged, so Jev can tell a correction to work in flight from one
    to work already done. A tool call with no result yet is in progress."""
    calls: list[tuple[str, str, str]] = []
    finished: set[str] = set()
    for message in messages:
        if not isinstance(message, dict) or not isinstance(message.get("content"), list):
            continue
        for block in message["content"]:
            if not isinstance(block, dict):
                continue
            if message.get("role") == "assistant" and block.get("type") == "tool_use":
                calls.append((str(block.get("id") or ""), str(block.get("name") or "?"),
                              step_description(block.get("input"))))
            elif block.get("type") == "tool_result" and block.get("tool_use_id"):
                finished.add(str(block["tool_use_id"]))
    return [
        progress_line(name, description, in_progress=bool(call_id) and call_id not in finished)
        for call_id, name, description in calls
    ][-limit:]


def ineligible_reason(
    *,
    has_non_text_input: bool,
    has_attachments: bool,
    has_disabled_connections: bool = False,
    is_comparison_side: bool = False,
    is_factory_anton: bool = False,
    is_pinned_schedule: bool = False,
    is_wrap_up: bool = False,
    has_doc: bool = False,
    is_computer: bool = False,
) -> str | None:
    """Return a deterministic delegation reason for unsupported turn shapes.

    A model-comparison side always goes to the agent: the gate answers on its
    own model, so a direct answer would compare the gate against itself.
    A pinned schedule also requires its selected model to answer.
    A Factory Stop's wrap-up asks the agent to write its note, which only
    the agent's tools can do (``ResponsesHandler.wrap_up_attempt_id``).

    `has_doc`: the turn asks for its answer as a doc, or acts on the open
    doc ("Edit with agent", a selection). The answer belongs in the doc,
    which only the agent's doc tools can read and write; a direct reply would
    put the rewrite in the chat and leave the doc as it was. A doc that is
    merely open does not count: the gate decides, told by DOC_OPEN_MARKER.

    `is_computer`: the floating widget asked for the computer (ENG-5748).
    Only the agent has the `computer` tool, so a direct answer could only
    say it can't act.

    `has_disabled_connections`: the person turned connections off for the
    conversation (``disabled_connections``) and no decision model decides
    the turn (the LLM gate, own keys without MindsHub): such turns go to the
    agent, as they always have there. Where a decision model decides, the
    callers pass False: turned-off connections only take tools away from the
    agent, the direct path uses none, and what is connected reaches the
    decision model as names (`context_note`).
    """
    if is_factory_anton:
        return "factory_anton"
    if is_comparison_side:
        return "comparison_side"
    if is_pinned_schedule:
        return "pinned_schedule"
    if is_wrap_up:
        return "wrap_up"
    if has_non_text_input:
        return "non_text_input"
    if has_attachments:
        return "attachments_present"
    if has_disabled_connections:
        return "connection_context_present"
    if has_doc:
        return "doc_context_present"
    if is_computer:
        return "computer_control"
    return None



# Naming a concrete file requires the full agent's file context even when the
# question is phrased conversationally. This only delegates; it never authorizes
# file access or fabricates a fast answer. Normal tool and completion checks run.
_FILE_CONTEXT_RE = re.compile(
    r"(?<![\w])[^\s<>\"'`/\\]+\.(?:json|csv|tsv|xlsx|xls|parquet|html|htm|md|docx|pdf|pptx|png|jpg|jpeg|(?<!\brobots\.)txt)(?![\w]|\.[\w])",
    re.IGNORECASE,
)


def explicit_file_context(history: list[dict]) -> bool:
    latest = next((m for m in reversed(history) if m.get("role") == "user"), None)
    if latest is None:
        return False
    text = _condense_content(latest.get("content")) or ""
    return bool(_FILE_CONTEXT_RE.search(text))


def _has_block(content, block_type: str) -> bool:
    return isinstance(content, list) and any(
        isinstance(block, dict) and block.get("type") == block_type for block in content
    )


def prior_turn_ran_tools(history: list[dict]) -> bool:
    """Whether the reply to the previous user prompt used tools.

    The gate prompt already tells the model that a follow-up to an answer that
    came from live work usually needs the same work again, so it delegates; on
    those turns the gate call only rediscovers that rule while Anton waits for
    it (about 1.5-2 s before the agent's first call). This reads the same fact
    from the persisted rows instead: structural, so it holds in every language,
    and it only delegates, like ``explicit_file_context``.

    Only the turn immediately before the latest prompt counts, so a conversation
    that ran tools earlier still gets direct answers once a plain exchange has
    followed. A window that starts inside that turn (a long tool loop) still
    sees its tool rows: a tool result alone is evidence of the same work.
    """
    rows = [m for m in history if m.get("role") in {"user", "assistant"}]
    if rows and rows[-1].get("role") == "user" and not _has_block(rows[-1].get("content"), "tool_result"):
        rows = rows[:-1]  # the latest prompt itself
    for message in reversed(rows):
        content = message.get("content")
        if _has_block(content, "tool_use") or _has_block(content, "tool_result"):
            return True
        if message.get("role") == "user":
            return False  # reached the previous user prompt
    return False


async def decide_route(
    *,
    history: list[dict],
    has_non_text_input: bool,
    has_attachments: bool,
    has_disabled_connections: bool = False,
    has_files: bool = False,
    after_router_answer: bool = False,
    binding: RouterBinding | None = None,
    binding_factory: Callable[[], RouterBinding | None] | None = None,
    jev: Callable[[list[dict]], Awaitable[JevRoute]] | None = None,
    jev_may_fall_back: Callable[[], Awaitable[bool]] | None = None,
    ui_locale: str | None = None,
    scheduled_prompt: str | None = None,
    unattended: bool = False,
) -> RouteDecision:
    """Choose a direct answer or safe delegation.

    With `jev` (turns that answer on MindsHub), Jev decides and the direct
    answer is written afterwards by the user's own model, so a direct route
    carries no text. Otherwise, or when Jev refuses or fails without running
    out the time budget, the LLM gate decides and answers in one call on the
    gate's own model.

    `after_router_answer` says the assistant message before the latest prompt
    is a direct answer (saved under ``DIRECT_HARNESS``), which the history's
    rows don't carry. With Jev, such a turn goes to the agent when that
    answer asked the user something or offered an action, or asked anything
    and the message is a short reply to it (`replies_to_router_answer`): the router could only act out what its own
    answer asked, and a typed "yes" would then read as an approval. Any other
    follow-up is Jev's to route, so a conversation that started direct can
    stay direct. The LLM gate answers in the same call that decides, so after
    a direct answer every turn still goes to the agent there.

    `has_files` says the conversation has files only the agent reads: an
    attachment on any turn, or the project's own. When Jev routes such a turn
    direct but expects a web search, it goes to the agent, which reads the
    files first: the web would answer a question the files may hold. The LLM
    gate has no web search to hold back and answers on a small model that
    cannot tell which questions the files hold, so with files every turn it
    would decide goes to the agent.

    A request to remember or forget something goes to the agent too: only it
    keeps anything past this conversation.

    `scheduled_prompt` is a scheduled run's own prompt, read for a change
    request in place of the history's latest message: that one starts with the
    server's clock note, whose words ("scheduled run") are not a request.

    `unattended` says nobody is there to reply (a scheduled run), so only an
    answer marked complete is used (`finished_answer`).

    `binding` lets the caller supply a pre-built gate target (org mode mints a
    per-turn key); when None the binding comes from stored settings or the
    request's lazy `binding_factory`. Resolve only after the eligibility checks.
    `jev_may_fall_back`, asked only when Jev fails, says whether the LLM gate
    may decide instead (None: it may).
    Gate/provider failures intentionally fail open to Anton.  This boundary must
    never make a chat turn unavailable because the optional fast path is down.
    A database pool that freed no connection in time is not a gate failure: it
    propagates, and the request is refused rather than delegated into the same
    wait.
    """
    reason = ineligible_reason(
        has_non_text_input=has_non_text_input,
        has_attachments=has_attachments,
        # Only without a decision model: Jev reads the connections as names.
        has_disabled_connections=has_disabled_connections and jev is None,
    )
    if reason:
        return RouteDecision(route=DELEGATED_AGENTIC, reason=reason)

    if explicit_file_context(history):
        return RouteDecision(route=DELEGATED_AGENTIC, reason="explicit_file_context")

    # Jev reads the tool markers itself: a follow-up to tool work goes direct
    # when the reply's facts are in visible text (the dashboard recall case),
    # and to the agent when they are only in omitted tool output. The LLM gate
    # keeps the structural rule, which it was measured with.
    if jev is None and prior_turn_ran_tools(history):
        return RouteDecision(route=DELEGATED_AGENTIC, reason="prior_turn_ran_tools")

    if after_router_answer and (jev is None or replies_to_router_answer(
        _latest_text(history, "assistant"), _latest_text(history, "user"),
    ) is not None):
        return RouteDecision(route=DELEGATED_AGENTIC, reason="follow_up_to_router_answer")

    request_text = _latest_text(history, "user") if scheduled_prompt is None else scheduled_prompt
    if names_change_or_approval(request_text) is not None:
        return RouteDecision(route=DELEGATED_AGENTIC, reason="write_or_approval_request")

    if names_memory_request(request_text) is not None:
        return RouteDecision(route=DELEGATED_AGENTIC, reason="memory_request")

    messages = _text_history(history)
    if not messages:
        return RouteDecision(route=DELEGATED_AGENTIC, reason="no_routable_history")

    if jev is not None:
        result = await jev(jev_history(history))
        if not result.error:
            if has_files and result.direct and result.needs_search:
                return RouteDecision(
                    route=DELEGATED_AGENTIC, reason="files_present", provider="jev",
                    model=result.model or None, p_direct=result.p_direct, has_files=True,
                )
            return RouteDecision(
                route=DIRECT_CONTEXT if result.direct else DELEGATED_AGENTIC,
                reason="jev_direct" if result.direct else "jev_needs_agent",
                provider="jev",
                model=result.model or None,
                p_direct=result.p_direct,
                needs_search=result.needs_search,
                has_files=has_files,
            )
        if not result.falls_back_to_llm_gate or (
            jev_may_fall_back is not None and not await jev_may_fall_back()
        ):
            # Jev ran out the gate's time, or the LLM gate would run on a model
            # ZDR refuses: the turn goes straight to the agent.
            return RouteDecision(
                route=DELEGATED_AGENTIC, reason=f"jev_{result.error}", provider="jev",
                model=result.model or None, fallback=True,
            )
        # Jev refused (a spent allowance, a restriction on the organization)
        # or failed: the LLM gate decides instead, as it does on providers with
        # no decision model, with the structural rule it was measured with.
        # Fields, not template values: the log formatter drops those.
        logger.warning(
            "Jev could not decide the route; the LLM gate decides",
            extra={"event": "jev_route_fallback", "reason": f"jev_{result.error}", "duration_ms": result.ms},
        )
        if prior_turn_ran_tools(history):
            return RouteDecision(route=DELEGATED_AGENTIC, reason="prior_turn_ran_tools")

    # The LLM gate decides from here, on Jev's fallback too.
    if has_files:
        return RouteDecision(route=DELEGATED_AGENTIC, reason="files_present")

    try:
        if binding is None:
            binding = (binding_factory or _settings_binding)()
        if binding is None:
            return RouteDecision(
                route=DELEGATED_AGENTIC, reason="router_model_unavailable", fallback=True
            )
        try:
            text = await _gate(binding, history=messages, ui_locale=ui_locale, unattended=unattended)
        except TimeoutError:
            return RouteDecision(
                route=DELEGATED_AGENTIC,
                reason="router_timeout",
                provider=binding.label,
                model=binding.model,
                fallback=True,
            )
        except _RejectedAnswer as rejected:
            # Not `fallback`: the gate worked, was on budget, and produced an
            # answer.  We rejected its content.  Marking it a fallback would
            # fold it in with the outage counters (ENG-1851) and hide it.
            return RouteDecision(
                route=DELEGATED_AGENTIC,
                reason=rejected.reason,
                provider=binding.label,
                model=binding.model,
            )
        if text is None:
            return RouteDecision(
                route=DELEGATED_AGENTIC,
                reason="router_declined_direct_response",
                provider=binding.label,
                model=binding.model,
            )
        return RouteDecision(
            route=DIRECT_CONTEXT,
            reason="router_direct_response",
            provider=binding.label,
            model=binding.model,
            text=text,
        )
    except PoolTimeoutError:
        raise
    except Exception as exc:
        # Provider body fields (including type/code/param) can echo private
        # request content. Only the class and a validated HTTP status are safe.
        # They ride as fields: the log formatter drops a template's values.
        status = exception_http_status(exc=exc)
        logger.warning(
            "Router call failed; the agent takes the turn",
            extra={
                "event": "router_call_failed",
                "reason": "router_unavailable",
                "provider": binding.label if binding is not None else None,
                "error_type": type(exc).__name__,
                "status_code": status,
            },
        )
        # Attribution survives the failure: a 402 on a paid router pick is
        # only diagnosable in the traces if the model that failed is named.
        return RouteDecision(
            route=DELEGATED_AGENTIC,
            reason="router_unavailable",
            provider=binding.label if binding is not None else None,
            model=binding.model if binding is not None else None,
            fallback=True,
        )
