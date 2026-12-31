"""Voice picker routes (ENG-6108), mounted at /api/v1/audio.

Generated music, sound effects and voice-overs run in Anton's scratchpad; the
app needs only the voice picker's reads, made through MindsHub inference as
the person (``services/audio_generation.py``):

* ``GET  /availability``             whether audio can be generated now, why
  not, each role's model and the remembered voice (Settings has it under
  ``audio``);
* ``GET  /voices``                   ``{voices: [{id, name, description?,
  labels, hasSample}], voice}``: inference's voice list, kept for
  VOICES_TTL_S, and the person's remembered voice;
* ``POST /voices/{voice_id}/preview`` ``{text}``: that line (at most
  MAX_PREVIEW_CHARS) spoken in that voice, as MP3: the picker's ▶ on the
  first line of the script; rate-limited per person;
* ``GET  /voices/{voice_id}/sample`` the voice's free sample clip, fetched
  from ElevenLabs' public bucket by this server. The app's media and connect
  policies (``media-src 'self' blob:``) don't let a page load it from there,
  and the bucket sends no CORS headers; the URL comes from the voice list
  inference answered, never from the request, and only ElevenLabs' bucket is
  fetched (SAMPLE_HOSTS), with no redirects and a size cap.

The remembered voice is the person's ``voiceover_voice_id`` and
``voiceover_voice_name`` settings, written through the settings routes.

Every route first asks ``audio_reason``: the organization's music switch, an
audio model, and zero data retention off.
"""
from __future__ import annotations

import json
import logging
from typing import NamedTuple

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import Response
from pydantic import BaseModel, Field

from cowork.api.v1 import inference_upstream
from cowork.api.v1.permissions import AuthenticatedInOrgMode, WindowProof, require
from cowork.common.http_client import get_proxy_client
from cowork.common.settings.app_settings import VOICEOVER_ROLE
from cowork.db.scoped import TenantScope, get_tenant_scope
from cowork.principal import caller_bearer
from cowork.services import audio_generation as ag
from cowork.services.product_permissions import require_product_permission

logger = logging.getLogger(__name__)

router = APIRouter(dependencies=[Depends(require(AuthenticatedInOrgMode))])

#: The headers a spoken or sample clip goes out with: its own media type,
#: never sniffed or run, and not kept by a shared cache.
_CLIP_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": "sandbox",
    "Cache-Control": "private, max-age=600",
}
_AUDIO_TYPES = ("audio/mpeg", "audio/mp3", "audio/wav", "audio/mp4", "audio/ogg")


def _refused(exc: ag.AudioRequestRefused) -> HTTPException:
    detail = {"code": exc.code, "message": str(exc)} if exc.code else str(exc)
    return HTTPException(status_code=exc.status_code, detail=detail)


async def _usable(request: Request, scope: TenantScope):
    """The caller's settings when audio can be generated now, else a 403 saying why."""
    settings = await inference_upstream.load_settings(scope)
    reason = await ag.audio_reason(settings, scope=scope, org_bearer=caller_bearer(request))
    if reason is not None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail={"code": reason, "message": ag.REASON_MESSAGES[reason]},
        )
    return settings


def _voice_id(voice_id: str) -> str:
    from cowork.common.settings.user_settings import _VOICE_ID

    if not _VOICE_ID.fullmatch(voice_id or ""):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Unknown voice")
    return voice_id


class _Clip(NamedTuple):
    status_code: int
    media_type: str
    data: bytes | None  # None past MAX_PREVIEW_BYTES
    response: httpx.Response


async def _fetch_clip(method: str, url: str, **kwargs) -> _Clip:
    """A short clip, read up to MAX_PREVIEW_BYTES and no further."""
    async with get_proxy_client().stream(method, url, **kwargs) as response:
        if response.status_code >= 400:
            await response.aread()
            return _Clip(response.status_code, "", b"", response)
        chunks: list[bytes] = []
        size = 0
        async for chunk in response.aiter_bytes():
            size += len(chunk)
            if size > ag.MAX_PREVIEW_BYTES:
                return _Clip(response.status_code, _media_type(response), None, response)
            chunks.append(chunk)
        return _Clip(response.status_code, _media_type(response), b"".join(chunks), response)


def _media_type(response: httpx.Response) -> str:
    media_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    return "audio/mpeg" if media_type == "audio/mp3" else media_type


async def _voice_list(request: Request) -> tuple[list[dict], dict[str, str]]:
    base, credential = inference_upstream.upstream(request)
    cached = ag.cached_voices(base)
    if cached is not None:
        return cached
    try:
        response = await get_proxy_client().get(f"{base}/audio/voices", headers=inference_upstream.headers(credential), timeout=30.0)
    except httpx.RequestError as exc:
        raise inference_upstream.unreachable(exc) from exc
    if response.status_code >= 400:
        raise inference_upstream.upstream_error(response, refused="audio_refused", refused_message="Inference refused the request.")
    try:
        payload = response.json()
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="Inference sent no voice list.") from exc
    voices, samples = ag.parse_voices(payload)
    ag.remember_voices(base, voices, samples)
    return voices, samples


@router.get("/availability")
async def audio_availability(request: Request, scope: TenantScope = Depends(get_tenant_scope)):
    settings = await inference_upstream.load_settings(scope)
    return await ag.audio_availability(settings, scope=scope, org_bearer=caller_bearer(request))


@router.get("/voices")
async def list_voices(request: Request, scope: TenantScope = Depends(get_tenant_scope)):
    settings = await _usable(request, scope)
    voices, _samples = await _voice_list(request)
    return {"voices": voices, "voice": settings.voiceover_voice}


class _PreviewBody(BaseModel):
    text: str = Field(min_length=1, max_length=ag.MAX_PREVIEW_CHARS * 2)


@router.post("/voices/{voice_id}/preview", dependencies=[Depends(require(WindowProof))])
async def preview_voice(
    voice_id: str, body: _PreviewBody, request: Request, scope: TenantScope = Depends(get_tenant_scope),
):
    """The line spoken in the voice with the person's voice-over model, as the person."""
    await require_product_permission(scope, "product.execute")
    voice_id = _voice_id(voice_id)
    settings = await _usable(request, scope)
    model = settings.audio_models_for_agent.get(VOICEOVER_ROLE)
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"code": "no_audio_model", "message": ag.REASON_MESSAGES["no_audio_model"]},
        )
    try:
        text = ag.check_preview_text(body.text)
    except ag.AudioRequestRefused as exc:
        raise _refused(exc) from exc
    if await ag.preview_rate_limited(scope):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail={"code": "rate_limited", "message": "Too many previews. Try again in a minute."},
            headers={"Retry-After": str(ag.PREVIEW_WINDOW_S)},
        )
    base, credential = inference_upstream.upstream(request)
    payload = {"model": model, "input": text, "voice": voice_id, "response_format": "mp3"}
    try:
        clip = await _fetch_clip(
            "POST", f"{base}/audio/speech", headers={**inference_upstream.headers(credential), "Accept": "audio/mpeg"},
            content=json.dumps(payload), timeout=60.0,
        )
    except httpx.RequestError as exc:
        raise inference_upstream.unreachable(exc) from exc
    if clip.status_code >= 400:
        raise inference_upstream.upstream_error(clip.response, refused="audio_refused", refused_message="Inference refused the request.")
    if clip.media_type not in _AUDIO_TYPES or not clip.data:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="Inference sent no audio.")
    return Response(content=clip.data, media_type=clip.media_type, headers=_CLIP_HEADERS)


@router.get("/voices/{voice_id}/sample")
async def voice_sample(voice_id: str, request: Request, scope: TenantScope = Depends(get_tenant_scope)):
    """The voice's free sample clip (no generation, no cost), fetched from
    ElevenLabs' public bucket by the URL inference listed for it."""
    voice_id = _voice_id(voice_id)
    await _usable(request, scope)
    cached = ag.cached_sample(voice_id)
    if cached is None:
        _voices, samples = await _voice_list(request)
        url = samples.get(voice_id)
        if url is None or not ag.sample_url_allowed(url):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="This voice has no sample.")
        try:
            # No redirects: only the allowlisted bucket is ever asked.
            clip = await _fetch_clip("GET", url, headers={"Accept": "audio/*"}, timeout=20.0, follow_redirects=False)
        except httpx.RequestError as exc:
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="Couldn't fetch the sample.") from exc
        if clip.status_code != 200 or clip.media_type not in _AUDIO_TYPES or not clip.data:
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="Couldn't fetch the sample.")
        cached = (clip.data, clip.media_type)
        ag.remember_sample(voice_id, *cached)
    data, media_type = cached
    return Response(content=data, media_type=media_type, headers=_CLIP_HEADERS)
