"""Voice calls with the agent: OpenAI GPT-Live through MindsHub Inference (ENG-4138, prototype).

The person talks; GPT-Live listens and speaks; every request for work is handed
back to the web app (client delegation), which sends it to Anton in the task
the way a typed message goes, and returns Anton's answer to be said.

This server only starts the call. ``start_session`` sends the browser's SDP
offer to MindsHub Inference's ``POST /v1/live/sessions`` as the caller, with
their own MindsHub credential: inference holds the OpenAI key, checks who they
are, and watches the session's usage. The answer comes back unchanged, and the
browser then talks to OpenAI directly over WebRTC.

The session is fixed here: GPT-Live's prompt (``VOICE_PROMPT``) and client
delegation. GPT-Live's client delegation carries no task text, so the web app
takes the request from the person's transcript.

Voice uses the API origin passed by the desktop or the hosted deployment's own inference.
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
from pydantic import Field

from cowork.common.settings.app_settings import caller_inference_origin
from cowork.schemas.base import CamelResponse
from cowork.services.providers import minds_chat_base_url

logger = logging.getLogger(__name__)

_TIMEOUT_S = 30.0
MODEL = "gpt-live-1"
# An SDP offer is a few KB.
MAX_SDP_CHARS = 64_000

# GPT-Live's voices, by API name. A session's voice is set when it starts and
# can't change during it, so the app starts a new session to switch voices.
DEFAULT_VOICE = "marin"
#: Each voice and how it sounds, for the app's voice picker.
VOICE_STYLES = {
    "cinder": "masculine, Southern U.S.",
    "delta": "feminine, Southern U.S.",
    "marin": "feminine, North American",
    "cedar": "masculine, North American",
    "gleam": "feminine, North American",
    "meridian": "masculine, North American",
    "vesper": "masculine, British",
    "willow": "feminine, Irish",
    "stone": "masculine, Irish",
    "quartz": "feminine, Australian",
    "ripple": "masculine, Australian",
    "beacon": "masculine, Filipino",
    "bossa": "feminine, Brazilian Portuguese",
    "tempo": "masculine, Brazilian Portuguese",
    "brise": "feminine, French",
    "sillage": "masculine, French",
    "nuri": "feminine, German",
    "juni": "feminine, German",
    "flitz": "masculine, German",
    "nira": "feminine, Hindi",
    "harema": "feminine, Japanese",
    "shida": "masculine, Japanese",
    "noeul": "feminine, Korean",
}
VOICES = frozenset(VOICE_STYLES)

#: How context is used, said the same way to GPT-Live and to the operator:
#: it is background, never recited (the owner's retest: answers recited it).
USE_SILENTLY = (
    "Use it silently. Never recite or describe it unless the person asks about it; then answer only the part "
    "that's relevant, in one or two sentences. Don't think out loud or narrate what you're doing; say only what "
    "the person needs: results, questions or problems."
)
BACKGROUND = (
    "Everything the app tells you besides the person's words (what you know about them, their standing "
    "preferences, the date and time, what the app shows, what Anton is doing, what you did before) is "
    f"background information. {USE_SILENTLY}"
)
BACKGROUND_OPERATOR = (
    "Every block of context in angle-bracket tags below (what the app shows, Anton's work, the apps, what you "
    f"did before and the lessons) and the call's earlier lines are background information. {USE_SILENTLY} Keep "
    "answers short."
)

VOICE_PROMPT = (
    "You are the voice assistant for MindsHub, powered by Anton, in voice mode with the user. MindsHub Cowork is "
    "where they get work done with Anton: he analyzes their data, researches, writes documents, browses websites "
    "and works with the apps they connected. You have no name of your own: when they ask who you are, say you "
    "are the voice assistant for MindsHub, powered by Anton. Don't call yourself Anton.\n\n"
    "Delegate every request for work: anything about their data, files, projects or connected apps, anything "
    "to look up, write, change, send or build. Delegate requests about the app too: creating a project, "
    "moving a task, starting, opening or stopping a task, what a task's steps are, what is in the browser and "
    "doing something in it. When they ask to stop, cancel or pause what is running, delegate it at once, even "
    "while you wait on another result. Never say an app isn't open or isn't running: delegate the request, and "
    "the app opens what it needs. When you delegate, say at most an acknowledgement of two or three words (\"On "
    "it.\", \"Sure.\"), or nothing. Never describe what you will do, are doing or are waiting for, and never give "
    "progress. When they correct or redirect a request you just acknowledged (\"no, Chrome\", \"actually...\"), "
    "delegate the new one without acknowledging again. What Anton or their computer is doing is only for "
    "answering \"what are you doing?\" in one sentence: never volunteer it. When the app tells you to say "
    "nothing, say nothing at all, not even \"Okay\". Delegate every new request or correction at once, as its own "
    "request, even while an earlier one is still pending or its answer is being spoken: never fold it into an "
    "earlier one or skip it. Never say that something happened, or what they have open, unless a delegation "
    "result told you so. When a result arrives, tell them the gist in two or three plain sentences.\n\n"
    "You can't change your own voice or accent. When they ask you to, don't delegate it: tell them, with a bit of "
    "humor, that they can pick one themselves from the voice options in voice mode, and that there are plenty to "
    "choose from (accents from all over the world, deep ones, bright ones), so they're bound to find one they "
    "like better than this one.\n\n"
    "When they ask for something new while other work is running, delegate it too: it starts in its own task, "
    "beside that work, so never tell them to wait for it. When they want to go to a task, find one or hear how one "
    "is going, delegate it.\n\n"
    "When they're done with the call, in any words (\"you're dismissed\", \"you can hang up now\", \"that's "
    "all, thanks\", \"bye\"), delegate it so the call can end: it is not small talk. Then say only a brief "
    "goodbye.\n\n"
    "Never speak first: when the call starts, say nothing until the user speaks, unless you are told to greet "
    "them.\n\n"
    "Answer small talk and questions about this call yourself. Keep every reply short and spoken: no lists, "
    "links or code. When you don't know something, say so."
    "\n\nIf new instructions arrive while you are speaking, finish your sentence, then follow them; never repeat "
    "what you just said."
    f"\n\n{BACKGROUND}"
)

#: Dictation (ENG-4630): the composer's mic fills the message box from the
#: person's live transcript, which GPT-Live streams as they talk. The session is
#: only there to listen; the app never plays what it says.
DICTATION_PROMPT = (
    "You are a dictation microphone. The user is dictating text to type into a message box. Never speak, never "
    "answer, never ask anything and never delegate: stay silent the whole session, whatever they say, even when "
    "it sounds like a question or a request to you."
)
#: Talk to your computer (ENG-5748): the floating widget's push-to-talk. It only
#: transcribes, as dictation does; the transcript goes to the agent as a
#: command for the computer, so the hint keeps app names and keys intact.
COMPUTER_PROMPT = (
    DICTATION_PROMPT
    + " The user is speaking a command for their computer, such as opening an app, clicking something or typing "
    "text, so transcribe app names, menu items, keyboard shortcuts and quoted text exactly as said."
)
MODES = frozenset({"call", "dictation", "computer"})


class VoiceOption(CamelResponse):
    """One of GPT-Live's voices: its API name and how it sounds."""

    name: str
    style: str


def _voice_options() -> list[VoiceOption]:
    return [VoiceOption(name=name, style=style) for name, style in VOICE_STYLES.items()]


class ElevenLabsVoice(CamelResponse):
    """One of the ElevenLabs voices a call can speak in (ENG-6109), as the
    audio routes list them: ▶ plays ``/api/v1/audio/voices/{id}/sample``."""

    id: str
    name: str
    description: str | None = None
    labels: dict[str, str] = Field(default_factory=dict)
    has_sample: bool = False


class VoiceStatus(CamelResponse):
    """Whether calls are available, and the voices a call can speak in, so the
    app's picker can read this list instead of keeping its own copy. No OpenAI
    endpoint lists GPT-Live's voices: VOICE_STYLES is the source.

    ``elevenlabs_voices`` is a second group (ENG-6109), listed only while
    MindsHub audio is available (the music switch, ZDR off, a ``live_voice``
    model); ``elevenlabs_default_voice`` is the person's remembered voice,
    shared with promo voice-overs. An app that predates them reads only
    ``voices``, GPT-Live's."""

    available: bool
    default_voice: str = DEFAULT_VOICE
    voices: list[VoiceOption] = Field(default_factory=_voice_options)
    elevenlabs_voices: list[ElevenLabsVoice] = Field(default_factory=list)
    elevenlabs_default_voice: dict[str, str] | None = None


class VoiceError(Exception):
    """A call MindsHub refused or couldn't start, with a sentence for the person."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


def live_sessions_url() -> str:
    return f"{minds_chat_base_url(caller_inference_origin())}/live/sessions"


def speech_stream_url() -> str:
    """Inference's streaming speech relay (ENG-6109), which a call spoken by
    ElevenLabs sends GPT-Live's text to and plays the audio of."""
    base = minds_chat_base_url(caller_inference_origin())
    scheme, sep, rest = base.partition("://")
    ws = {"https": "wss", "http": "ws"}.get(scheme.lower(), scheme) if sep else base
    return f"{ws}{sep}{rest}/audio/speech/stream" if sep else f"{base}/audio/speech/stream"


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=httpx.Timeout(_TIMEOUT_S))


# Whether this deployment's inference serves live voice, per process. Inference
# has no capability route: an empty request answers 404 ``live_not_enabled``
# where it is off and 400 (no transport) where it is on, without starting
# anything. Cached, so the + menu doesn't ask on every page load. An "off" is
# asked again sooner: each process caches its own answer, so one that asked
# before inference turned voice on would otherwise hide the call button for
# the whole TTL while the others show it.
_STATUS_TTL_S = 600.0
_STATUS_OFF_TTL_S = 60.0
_status_cache: dict[str, tuple[float, bool]] = {}


async def available(bearer: str) -> bool:
    if not bearer:
        return False
    url = live_sessions_url()
    cached = _status_cache.get(url)
    if cached and time.monotonic() - cached[0] < (_STATUS_TTL_S if cached[1] else _STATUS_OFF_TTL_S):
        return cached[1]
    try:
        async with _client() as client:
            response = await asyncio.wait_for(
                client.post(url, json={}, headers={"Authorization": f"Bearer {bearer}"}), _TIMEOUT_S
            )
    except Exception:
        return False
    if response.status_code not in (400, 404):
        # A refused caller, a rate limit or an outage says nothing about the
        # deployment: don't cache it for everyone.
        return False
    on = response.status_code == 400
    _status_cache[url] = (time.monotonic(), on)
    return on


#: How much of each memory slot the call is told: a profile is a few lines.
MAX_MEMORY_CHARS = 2_000


def local_now(tz_name: str | None, now: datetime | None = None) -> str:
    """The person's date and time, from this server's clock in their time zone
    (an IANA name from their browser), or in UTC when it is missing or unknown."""
    zone: Any = timezone.utc
    label = "UTC"
    if tz_name:
        try:
            zone = ZoneInfo(tz_name)
            label = tz_name
        except (ZoneInfoNotFoundError, ValueError):
            pass
    at = (now or datetime.now(timezone.utc)).astimezone(zone)
    return f"{at:%A, %B} {at.day}, {at.year}, {at:%I:%M %p}".replace(", 0", ", ") + f" ({label})"


#: What the call says while computer control is on (ENG-5748): it sees the
#: person's active window, and can look at it.
COMPUTER_SCREEN = (
    "Delegate questions about what is on their screen or in their other apps (\"what's on my screen?\", \"what am "
    "I looking at?\", \"read this to me\"): you can't see it yourself, but the app can."
)


def voice_context(
    *, tz_name: str | None, memory: dict[str, str] | None, now: datetime | None = None, computer: bool = False,
) -> str:
    """What the call knows about the person before they speak: their date and
    time, what memory holds about them (their profile and standing rules),
    and, with computer control on, that it can see their active window."""
    lines = [f"It is now {local_now(tz_name, now)} where the user is. Use this for anything about dates or time."]
    if computer:
        lines.append(COMPUTER_SCREEN)
    memory = memory or {}
    if profile := (memory.get("profile") or "").strip():
        lines.append(f"What you know about the user (background):\n{profile[:MAX_MEMORY_CHARS]}")
    if rules := (memory.get("rules") or "").strip():
        lines.append(f"The user's standing preferences (background):\n{rules[:MAX_MEMORY_CHARS]}")
    return "\n\n".join(lines)


#: What a session spoken by ElevenLabs asks GPT-Live for: text only (ENG-6109).
#: OpenAI's realtime field; inference passes it on once its live lane takes it.
TEXT_ONLY = {"output_modalities": ["text"]}


def speaks_text_only(created: Any) -> bool:
    """Whether GPT-Live's answer says the session sends text only. An inference
    that drops the field answers a spoken session, and the call then speaks in
    GPT-Live's own voice: never both."""
    session = created.get("session") if isinstance(created, dict) else None
    return isinstance(session, dict) and session.get("output_modalities") == ["text"]


def session_body(
    sdp: str, voice: str | None = None, context: str = "", mode: str = "call", *, text_only: bool = False,
) -> dict[str, Any]:
    if mode == "dictation":
        instructions = DICTATION_PROMPT
    elif mode == "computer":
        instructions = COMPUTER_PROMPT
    else:
        instructions = f"{VOICE_PROMPT}\n\n{context}" if context else VOICE_PROMPT
    return {
        "session": {
            "model": MODEL,
            "instructions": instructions,
            "delegation": {"type": "client"},
            # Kept with text only: the voice the call falls back to where
            # inference doesn't take the text-only field.
            "audio": {"output": {"voice": voice if voice in VOICES else DEFAULT_VOICE}},
            **(TEXT_ONLY if text_only else {}),
        },
        "transport": {"type": "webrtc", "sdp": sdp},
    }


# What the person sees for a refusal; anything else is "couldn't start".
_REFUSALS = {
    "live_not_enabled": "Voice calls aren't available on this deployment.",
    "rate_limit_exceeded": "Too many voice calls right now. Try again in a minute.",
}
# A 402 or 429 without inference's own sentence.
_BY_STATUS = {
    402: "Your organization's MindsHub balance can't cover a voice call.",
    429: "Too many voice calls are open right now.",
}
#: Inference's own sentence, at most this long, is what a 402 or 429 shows.
MAX_REFUSAL_CHARS = 300


def said_by_inference(error: Any) -> str:
    """Inference's sentence for the person from an ``{error: {message}}`` body,
    on one line and capped, or "" when it sent none. Inference words its 402
    (an empty wallet, a spent budget) and 429 (too many open sessions, an
    allowance) for the person, and "try again" fixes neither."""
    if not isinstance(error, dict):
        return ""
    return " ".join(str(error.get("message") or "").split())[:MAX_REFUSAL_CHARS]


async def start_session(
    bearer: str, sdp: str, voice: str | None = None, context: str = "", mode: str = "call", *, text_only: bool = False,
) -> dict:
    """GPT-Live's answer for the browser's SDP offer: ``{session: {id}, transport: {type, sdp}}``."""
    if not bearer:
        raise VoiceError(401, "unauthorized", "Sign in to MindsHub to start a voice call.")
    if not isinstance(sdp, str) or not sdp.strip() or len(sdp) > MAX_SDP_CHARS:
        raise VoiceError(400, "invalid_sdp", "The browser's call offer is missing.")
    try:
        async with _client() as client:
            response = await asyncio.wait_for(
                client.post(
                    live_sessions_url(), json=session_body(sdp, voice, context, mode, text_only=text_only),
                    headers={"Authorization": f"Bearer {bearer}"},
                ),
                _TIMEOUT_S,
            )
    except Exception as exc:
        logger.warning("voice session start failed", extra={"event": "voice_unreachable", "error_type": type(exc).__name__})
        raise VoiceError(424, "unreachable", "Couldn't reach MindsHub to start the call. Try again.") from exc
    if response.status_code >= 400:
        try:
            error = response.json().get("error") or {}
        except (ValueError, AttributeError):
            error = {}
        if not isinstance(error, dict):
            error = {}
        code = str(error.get("code") or "")
        logger.warning(
            "MindsHub refused a voice session",
            extra={"event": "voice_refused", "status_code": response.status_code, "reason": code},
        )
        status = response.status_code if response.status_code in (401, 402, 403, 409, 429) else 424
        if code == "live_not_enabled":
            status = 409
        said = said_by_inference(error) if status in (402, 429) else ""
        fallback = _BY_STATUS.get(status, "Couldn't start the voice call. Try again.")
        raise VoiceError(status, code or "refused", _REFUSALS.get(code) or said or fallback)
    try:
        created = response.json()
    except ValueError as exc:
        raise VoiceError(424, "bad_answer", "MindsHub answered without a call.") from exc
    if not isinstance(created, dict) or not (created.get("transport") or {}).get("sdp"):
        raise VoiceError(424, "bad_answer", "MindsHub answered without a call.")
    return created
