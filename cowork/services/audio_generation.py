"""Generated audio for videos (ENG-6108): music, sound effects and voice-over
through MindsHub inference (ElevenLabs), gated exactly like video
(``services/video_generation.py``): the organization's music switch, a
MindsHub gateway, a listed audio model the person may use, and zero data
retention off, which audio models aren't covered by.

The voice picker's routes (``api/v1/endpoints/audio.py``) read the voice list,
speak a short line in a voice, and play a voice's free sample clip.
"""
from __future__ import annotations

import logging
import time
from typing import Any
from urllib.parse import urlsplit

from cowork.common.settings.app_settings import AUDIO_ROLES
from cowork.services.video_generation import zdr_reason

logger = logging.getLogger(__name__)

#: Why audio can't be generated, as Settings and the routes say it.
REASON_MESSAGES = {
    "audio_disabled": "Your organization has turned music generation off.",
    "not_on_mindshub": "Generated music and voice-overs need MindsHub as a model provider.",
    "no_audio_model": "No music or voice model is available yet.",
    "zdr_restricted": (
        "Generated music and voice-overs aren't available while zero data retention is on: "
        "audio models aren't covered by it."
    ),
    "zdr_unknown": "Generated music and voice-overs are unavailable right now. Try again shortly.",
}

#: The longest line the picker's ▶ speaks: the first line of a script.
MAX_PREVIEW_CHARS = 200
#: Previews one person may ask for per window, across replicas in org mode.
PREVIEW_LIMIT = 20
PREVIEW_WINDOW_S = 60
#: How long the voice list is kept; it changes when ElevenLabs adds voices.
VOICES_TTL_S = 600
#: The most voices kept from one list.
MAX_VOICES = 500
#: A spoken preview, and a voice's sample clip, are a few seconds of MP3.
MAX_PREVIEW_BYTES = 2 * 1024 * 1024
#: Sample clips kept in memory, by voice.
MAX_CACHED_SAMPLES = 64
#: Where a voice's free sample clip may come from: ElevenLabs' public bucket.
#: The URL is read from the voice list inference answered, never from the
#: request, and is fetched only when it is https on this host and path.
SAMPLE_HOSTS = {"storage.googleapis.com": "/eleven-public-prod/"}


class AudioRequestRefused(ValueError):
    def __init__(self, message: str, *, status_code: int = 422, code: str | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code


def settings_reason(settings) -> str | None:
    """``video_generation.settings_reason`` for audio."""
    if not getattr(settings, "music_generation_enabled", True):
        return "audio_disabled"
    if not settings._images_go_to_mindshub():
        return "not_on_mindshub"
    if not settings.audio_models_for_agent:
        blocked = settings._minds_zdr_blocked_ids()
        listed = settings._minds_audio_enabled_map()
        resolved = {settings.resolved_audio_model(role) for role in AUDIO_ROLES} - {None}
        if (resolved and resolved <= blocked) or (listed and set(listed) <= blocked):
            return "zdr_restricted"
        return "no_audio_model"
    return None


async def audio_reason(settings, *, scope, org_bearer: str = "", zdr_state=None) -> str | None:
    """Why audio can't be generated for this caller now, or None; an
    unreadable zero data retention answer counts as on."""
    reason = settings_reason(settings)
    if reason is not None:
        return reason
    return await zdr_reason(settings, scope=scope, org_bearer=org_bearer, zdr_state=zdr_state)


async def audio_availability(
    settings, *, scope, org_bearer: str = "", listed: bool = True, zdr_state=None,
) -> dict[str, Any]:
    """What Settings shows about audio: whether it can be generated, why not,
    each role's model and the remembered voice."""
    reason = settings_reason(settings) or (None if listed else "no_audio_model")
    if reason is None:
        reason = await audio_reason(settings, scope=scope, org_bearer=org_bearer, zdr_state=zdr_state)
    return {
        "available": reason is None,
        "reason": reason,
        **({"message": REASON_MESSAGES[reason]} if reason else {}),
        "models": settings.audio_models_for_agent if reason is None else {},
        "voice": settings.voiceover_voice,
    }


def check_preview_text(text: str) -> str:
    line = " ".join((text or "").split())
    if not line:
        raise AudioRequestRefused("Give the line to speak.")
    if len(line) > MAX_PREVIEW_CHARS:
        raise AudioRequestRefused(f"A preview speaks at most {MAX_PREVIEW_CHARS} characters.", code="preview_too_long")
    return line


#: The in-process preview window (addon_route._RateWindow), made on first use.
_local_previews = None


async def preview_rate_limited(scope) -> bool:
    """Count one preview for the caller and say whether they are over
    PREVIEW_LIMIT in PREVIEW_WINDOW_S: shared through Redis in org mode, as
    /addon's limit is, else in this process."""
    from cowork.handlers.addon_route import _RateWindow

    key = f"voice-preview:{scope.org_id or '-'}:{scope.user_id or '-'}"
    if getattr(scope, "org_mode", False):
        from redis.exceptions import RedisError

        from cowork.turnqueue.addons import remote_rate_limited

        try:
            return await remote_rate_limited(key, limit=PREVIEW_LIMIT, window_s=PREVIEW_WINDOW_S)
        except RedisError:
            logger.warning("audio: the preview limit couldn't be read from Redis; counting here", exc_info=True)
    global _local_previews
    if _local_previews is None:
        _local_previews = _RateWindow()
    return _local_previews.hit(key, limit=PREVIEW_LIMIT, window_s=PREVIEW_WINDOW_S)



# ── the voice list ─────────────────────────────────────────────────────────

#: inference base -> (when read, the voices, each voice's sample URL).
_voices: dict[str, tuple[float, list[dict], dict[str, str]]] = {}
_samples: dict[str, tuple[bytes, str]] = {}


def _text(value: object, limit: int) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    flat = " ".join(value.split())
    return flat[:limit]


def parse_voices(payload: object) -> tuple[list[dict], dict[str, str]]:
    """The voices inference listed, as the picker shows them, and each one's
    sample URL (kept here, never sent to the client). Accepts
    ``{"voices": [...]}`` or ``{"data": [...]}``, ElevenLabs' ``voice_id`` or
    ``id``; a voice without an id or a name is skipped."""
    from cowork.common.settings.user_settings import _VOICE_ID

    rows = payload.get("voices", payload.get("data")) if isinstance(payload, dict) else None
    voices: list[dict] = []
    samples: dict[str, str] = {}
    for row in rows[:MAX_VOICES] if isinstance(rows, list) else ():
        if not isinstance(row, dict):
            continue
        voice_id = row.get("voice_id", row.get("id"))
        name = _text(row.get("name"), 100)
        if not isinstance(voice_id, str) or not _VOICE_ID.fullmatch(voice_id) or name is None:
            continue
        labels = row.get("labels") if isinstance(row.get("labels"), dict) else {}
        voice = {
            "id": voice_id,
            "name": name,
            **({"description": d} if (d := _text(row.get("description"), 300)) else {}),
            **({"category": c} if (c := _text(row.get("category"), 40)) else {}),
            "labels": {k: v for k, v in ((str(k)[:40], _text(v, 60)) for k, v in list(labels.items())[:12]) if v},
        }
        sample = row.get("preview_url")
        voice["hasSample"] = isinstance(sample, str) and sample_url_allowed(sample)
        if voice["hasSample"]:
            samples[voice_id] = sample
        voices.append(voice)
    return voices, samples


def cached_voices(base: str) -> tuple[list[dict], dict[str, str]] | None:
    cached = _voices.get(base)
    if cached is None or time.monotonic() - cached[0] > VOICES_TTL_S:
        return None
    return cached[1], cached[2]


def remember_voices(base: str, voices: list[dict], samples: dict[str, str]) -> None:
    _voices[base] = (time.monotonic(), voices, samples)


def sample_url_allowed(url: str) -> bool:
    """Whether *url* is a sample clip on ElevenLabs' public bucket (SAMPLE_HOSTS):
    https, the default port, no credentials, and the bucket's path."""
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return False
    prefix = SAMPLE_HOSTS.get(parts.hostname or "")
    return (
        parts.scheme == "https" and prefix is not None and port in (None, 443)
        and not parts.username and not parts.password and parts.path.startswith(prefix) and ".." not in parts.path
    )


def cached_sample(voice_id: str) -> tuple[bytes, str] | None:
    return _samples.get(voice_id)


def remember_sample(voice_id: str, data: bytes, media_type: str) -> None:
    if len(_samples) >= MAX_CACHED_SAMPLES:
        _samples.pop(next(iter(_samples)))
    _samples[voice_id] = (data, media_type)
