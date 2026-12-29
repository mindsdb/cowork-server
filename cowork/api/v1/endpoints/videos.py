"""Video generation routes (ENG-6075), mounted at /api/v1/videos.

The app's generate-clip dialog makes a clip with the person's video model
through MindsHub inference, as the person (``services/video_generation.py``):

* ``GET  /availability``       whether video can be made now, why not, the
  model, the profile and its choices (as Settings has them under ``video``);
* ``POST /``                   start a clip: ``{prompt, model?, duration?,
  ratio?, resolution?, moderation?, previousVideo?, references: [{role,
  source}]}``; answers inference's job ``{id, status, ...}``;
* ``GET  /``                   the person's recent clips (``limit``, ``after``,
  ``order``), to check before resending a create that may have started;
* ``GET  /{video_id}``         poll it;
* ``GET  /{video_id}/content`` the MP4, Range passed through;
* ``POST /{video_id}/media-link`` a 10-minute signed link to the MP4 on the
  draft host, for a ``<video>`` that can't send a bearer;
* ``POST /{video_id}/artifact`` keep the finished clip as an artifact
  (``{projectId, title, prompt?, duration?, ratio?}``), with a
  ``.video.json`` sidecar, so it opens in the video preview.

A reference ``source`` is one of:

* ``{"type": "artifact", "projectRef", "artifactId", "path"}``: a file of an
  artifact the person may review (the scratchpad's clips land as artifacts);
* ``{"type": "file", "fileId"}``: a file the person uploaded;
* ``{"type": "frame", "projectRef", "artifactId", "path", "at"}``: one frame
  of a video artifact, as an image reference;
* ``{"type": "range", "projectRef", "artifactId", "path", "start", "end"}``:
  part of a video artifact, cut to 24 fps at the clip's output size.

Every route first asks ``video_reason``: the organization's switch, a video
model, and zero data retention, which video models aren't covered by, off.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from functools import partial
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

import httpx
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field, model_validator

from cowork.api.v1.permissions import AuthenticatedInOrgMode, WindowProof, require
from cowork.common.http_client import get_proxy_client
from cowork.common.settings.app_settings import (
    VIDEO_DURATION_MAX_S,
    VIDEO_DURATION_MIN_S,
    VIDEO_MODERATIONS,
    VIDEO_RATIOS,
    VIDEO_RESOLUTIONS,
)
from cowork.db.scoped import TenantScope, get_tenant_scope
from cowork.db.units import run_db, run_efs
from cowork.principal import caller_bearer
from cowork.services import video_generation as vg
from cowork.services.product_permissions import require_product_permission

logger = logging.getLogger(__name__)

router = APIRouter(dependencies=[Depends(require(AuthenticatedInOrgMode))])

#: What a poll or create answer may carry back to the app: inference's job
#: fields, never anything else it sends.
_JOB_FIELDS = (
    "id", "object", "status", "model", "created_at", "completed_at", "expires_at", "progress",
    "duration", "seconds", "ratio", "resolution", "error",
)
#: Response headers the MP4 passes through.
_CONTENT_HEADERS = ("content-type", "content-length", "content-range", "accept-ranges")


def _refused(exc: vg.VideoRequestRefused) -> HTTPException:
    """The refusal; ``{code, message}`` for one the client acts on."""
    detail = {"code": exc.code, "message": str(exc)} if exc.code else str(exc)
    return HTTPException(status_code=exc.status_code, detail=detail)


async def _settings(scope: TenantScope):
    from cowork.services.settings import unit_setting_service

    return await run_db(lambda session: unit_setting_service(session).load(), scope=scope)


async def _usable(request: Request, scope: TenantScope):
    """The caller's settings when video can be made now, else a 403 saying why."""
    settings = await _settings(scope)
    reason = await vg.video_reason(settings, scope=scope, org_bearer=caller_bearer(request))
    if reason is not None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail={"code": reason, "message": vg.REASON_MESSAGES[reason]},
        )
    return settings


def _upstream(request: Request) -> tuple[str, str]:
    """Inference's base and the caller's credential, as the comments proxy
    resolves them: the person's stored key and endpoint on a desktop, their
    own bearer on this deployment's inference in org mode."""
    from cowork.services.comments_proxy import resolve_comments_upstream

    base, credential = resolve_comments_upstream(request)
    if not base:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Inference isn't configured.")
    if not credential:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Sign in to MindsHub to make videos.")
    return base, credential


def _headers(credential: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {credential}", "Accept": "application/json"}


#: Inference's statuses for a gateway that may have started the job before it
#: failed to answer: a create that ends in one of them is listed, not resent.
_MAY_HAVE_STARTED = frozenset({502, 503, 504})
MAYBE_STARTED_MESSAGE = (
    "The video may have started anyway. List your videos (GET /api/v1/videos) before you send it again."
)


def _job_fields(payload: dict) -> dict:
    return {key: payload[key] for key in _JOB_FIELDS if key in payload}


def _upstream_error(response: httpx.Response, *, creating: bool = False) -> HTTPException:
    """Inference's refusal, as ``{code, message}`` with its own status: its
    codes (``content_policy_violation``, ``service_overloaded``,
    ``rate_limited``, ``zdr_restricted``, ``video_not_ready``,
    ``video_not_found``, ``video_expired``) pass through. A 502/503/504 keeps
    its status; on a create it also says the job may have started
    (``mayHaveStarted``), since a gateway can fail after inference accepted
    it. Any other server error, or an answer that isn't JSON, is a 502."""
    try:
        payload = response.json()
    except ValueError:
        payload = None
    code_status = response.status_code
    error = payload.get("error") if isinstance(payload, dict) and isinstance(payload.get("error"), dict) else payload
    if not isinstance(error, dict):
        error = {}
    if code_status >= 500:
        logger.warning("video: inference answered %s", code_status)
        if code_status not in _MAY_HAVE_STARTED:
            code_status = status.HTTP_502_BAD_GATEWAY
    # deny_detail first: a gateway refusal's specific reason (zdr_restricted)
    # rides there, under a generic code.
    detail = {
        "code": str(error.get("deny_detail") or error.get("code") or error.get("type") or ("inference_unavailable" if code_status >= 500 else "video_refused"))[:100],
        "message": str(error.get("message") or ("Inference couldn't be reached." if code_status >= 500 else "Inference refused the video."))[:500],
    }
    if creating and code_status in _MAY_HAVE_STARTED:
        detail["mayHaveStarted"] = True
        detail["message"] = f"{detail['message']} {MAYBE_STARTED_MESSAGE}"
    return HTTPException(status_code=code_status, detail=detail)


def _unreachable(exc: httpx.RequestError, *, creating: bool = False) -> HTTPException:
    """Inference didn't answer. A create that timed out may still have started."""
    logger.warning("video: couldn't reach inference: %s", type(exc).__name__)
    detail: dict = {"code": "inference_unavailable", "message": "Couldn't reach inference."}
    if creating and not isinstance(exc, httpx.ConnectError):
        detail["mayHaveStarted"] = True
        detail["message"] = f"{detail['message']} {MAYBE_STARTED_MESSAGE}"
    return HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=detail)


def _job(response: httpx.Response, *, creating: bool = False) -> JSONResponse:
    """Inference's job answer, filtered to its job fields, or its refusal (``_upstream_error``)."""
    if response.status_code >= 400:
        raise _upstream_error(response, creating=creating)
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if not isinstance(payload, dict):
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail={
            "code": "inference_unavailable", "message": "Inference answered something that isn't a video job.",
        })
    return JSONResponse(_job_fields(payload), headers={"Cache-Control": "no-store"})


# ── references ───────────────────────────────────────────────────────────


class _Source(BaseModel):
    type: Literal["artifact", "file", "frame", "range"]
    projectRef: str | None = Field(default=None, max_length=100)
    artifactId: UUID | None = None
    path: str | None = Field(default=None, min_length=1, max_length=1000)
    fileId: UUID | None = None
    at: float | None = Field(default=None, ge=0, le=24 * 3600, allow_inf_nan=False)
    start: float | None = Field(default=None, ge=0, le=24 * 3600, allow_inf_nan=False)
    end: float | None = Field(default=None, ge=0, le=24 * 3600, allow_inf_nan=False)

    @model_validator(mode="after")
    def _complete(self) -> _Source:
        if self.type == "file":
            if self.fileId is None:
                raise ValueError("a file reference names its fileId")
            return self
        if not (self.projectRef and self.artifactId and self.path):
            raise ValueError(f"a {self.type} reference names its projectRef, artifactId and path")
        if self.type == "frame" and self.at is None:
            raise ValueError("a frame reference names the moment, at")
        if self.type == "range" and (self.start is None or self.end is None or self.end <= self.start):
            raise ValueError("a range reference names a start and a later end")
        return self


class _Reference(BaseModel):
    role: Literal["image", "video", "audio"]
    source: _Source

    @model_validator(mode="after")
    def _fits(self) -> _Reference:
        if self.source.type == "frame" and self.role != "image":
            raise ValueError("a frame is an image reference")
        if self.source.type == "range" and self.role != "video":
            raise ValueError("a range is a video reference")
        return self


class _CreateBody(BaseModel):
    prompt: str = Field(min_length=1, max_length=vg.MAX_PROMPT_CHARS)
    # None: the person's video model. Anything else must be a model MindsHub lists for video.
    model: str | None = Field(default=None, min_length=1, max_length=200)
    duration: int | None = Field(default=None, ge=VIDEO_DURATION_MIN_S, le=VIDEO_DURATION_MAX_S)
    ratio: Literal[VIDEO_RATIOS] | None = None  # type: ignore[valid-type]
    resolution: Literal[VIDEO_RESOLUTIONS] | None = None  # type: ignore[valid-type]
    moderation: Literal[VIDEO_MODERATIONS] | None = None  # type: ignore[valid-type]
    # What to continue from: an inference video id, or a video of the
    # person's as a source (artifact, file or range), conformed like a video
    # reference and sent as previous_video.
    previousVideo: Annotated[str, Field(max_length=128)] | _Source | None = None
    references: list[_Reference] = Field(default_factory=list, max_length=sum(vg.MAX_REFERENCES.values()))


def _read_artifact_file(artifact, *, rel_path: str, cap: int) -> bytes:
    """The reviewed artifact's file at *rel_path*, refused where the draft
    preview refuses it (400 for a path that is not a plain relative one, 404
    for a private entry)."""
    from cowork.api.v1.endpoints.artifact_workspace import _draft_file_parts

    return vg.read_artifact_file(artifact, _draft_file_parts(rel_path, artifact.metadata), cap)


def _read_artifact_video(artifact, *, rel_path: str, cap: int):
    """``_read_artifact_file`` plus the video's sidecar, which says whether it
    is already as inference takes it."""
    from cowork.services import artifact_video

    data = _read_artifact_file(artifact, rel_path=rel_path, cap=cap)
    return data, artifact_video.read_sidecar(artifact.source, artifact.folder, rel_path)


async def _artifact_bytes(scope: TenantScope, source: _Source, cap: int, *, with_sidecar: bool = False):
    from cowork.api.v1.artifact_scope import review_artifact_and_read
    from cowork.api.v1.endpoints.artifact_workspace import _draft_selectors

    project, artifact = _draft_selectors(source.projectRef or "", str(source.artifactId))
    read = _read_artifact_video if with_sidecar else _read_artifact_file
    _resolved, data = await review_artifact_and_read(
        scope, project, artifact, read=partial(read, rel_path=source.path or "", cap=cap),
    )
    return data


async def _file_bytes(scope: TenantScope, file_id: UUID, cap: int) -> tuple[bytes, str]:
    from cowork.services.files import FileService

    try:
        stored = await run_db(lambda session: FileService(session).stored_file(file_id=file_id), scope=scope)
    except ValueError as exc:
        raise vg.VideoRequestRefused("File not found", status_code=404) from exc
    data = await run_efs(partial(vg.read_stored_file, str(stored.path), cap), scope=scope)
    return data, stored.filename or ""


async def _whole_video(scope: TenantScope, source: _Source, *, ratio: str) -> vg.Reference:
    """A whole video (an artifact's file or an upload) as inference takes it.
    On the desktop it is re-encoded like a range, from 0 to its end (4 to 30
    seconds). The cloud never runs ffmpeg: it sends one whose sidecar says it
    is already 24 fps at the output size, and refuses the rest with
    ``reference_needs_conform``."""
    cloud = vg._org_mode()
    if source.type == "file":
        if cloud:
            raise vg.VideoRequestRefused(vg.NEEDS_CONFORM_MESSAGE, code="reference_needs_conform")
        data, name = await _file_bytes(scope, source.fileId, vg.MAX_SOURCE_VIDEO_BYTES)  # type: ignore[arg-type]
    else:
        name = source.path or ""
        vg.media_type_for("video", name)
        if cloud:
            data, sidecar = await _artifact_bytes(scope, source, vg.MAX_REFERENCE_BYTES["video"], with_sidecar=True)
            if not vg.is_conformed(sidecar, ratio):
                raise vg.VideoRequestRefused(vg.NEEDS_CONFORM_MESSAGE, code="reference_needs_conform")
            return vg.as_reference("video", data, "video/mp4", seconds=sidecar.duration)
        data = await _artifact_bytes(scope, source, vg.MAX_SOURCE_VIDEO_BYTES)
    vg.media_type_for("video", name)
    conformed, seconds = await run_in_threadpool(vg.conform_video, data, ratio=ratio, suffix=Path(name).suffix.lower())
    return vg.as_reference("video", conformed, "video/mp4", seconds=seconds)


async def _video_source(scope: TenantScope, source: _Source, *, ratio: str) -> vg.Reference:
    """A video source (artifact, file or range) as inference takes a video."""
    if source.type == "frame":
        raise vg.VideoRequestRefused("A frame is an image, not a video.")
    if source.type == "range":
        return await _reference(scope, _Reference(role="video", source=source), ratio=ratio)
    return await _whole_video(scope, source, ratio=ratio)


async def _reference(scope: TenantScope, ref: _Reference, *, ratio: str) -> vg.Reference:
    source = ref.source
    if ref.role == "video" and source.type in ("artifact", "file"):
        return await _whole_video(scope, source, ratio=ratio)
    if source.type == "file":
        data, name = await _file_bytes(scope, source.fileId, vg.MAX_REFERENCE_BYTES[ref.role])  # type: ignore[arg-type]
        return vg.as_reference(ref.role, data, vg.media_type_for(ref.role, name))
    if source.type == "artifact":
        media_type = vg.media_type_for(ref.role, source.path or "")
        data = await _artifact_bytes(scope, source, vg.MAX_REFERENCE_BYTES[ref.role])
        return vg.as_reference(ref.role, data, media_type)
    # A frame or a range of a video artifact, cut here.
    vg.media_type_for("video", source.path or "")
    suffix = Path(source.path or "").suffix.lower()
    video = await _artifact_bytes(scope, source, vg.MAX_SOURCE_VIDEO_BYTES)
    if source.type == "frame":
        frame = await run_in_threadpool(vg.cut_frame, video, at=source.at or 0.0, suffix=suffix)
        return vg.as_reference("image", frame, "image/png")
    cut = await run_in_threadpool(
        vg.cut_range, video, start=source.start or 0.0, end=source.end or 0.0, ratio=ratio, suffix=suffix,
    )
    return vg.as_reference("video", cut, "video/mp4", seconds=(source.end or 0.0) - (source.start or 0.0))


# ── routes ───────────────────────────────────────────────────────────────


@router.get("/availability")
async def video_availability(request: Request, scope: TenantScope = Depends(get_tenant_scope)):
    settings = await _settings(scope)
    return await vg.video_availability(settings, scope=scope, org_bearer=caller_bearer(request))


@router.post("/", dependencies=[Depends(require(WindowProof))])
async def create_video(body: _CreateBody, request: Request, scope: TenantScope = Depends(get_tenant_scope)):
    """Start a clip with the person's video model and profile."""
    await require_product_permission(scope, "product.execute")
    settings = await _usable(request, scope)
    model = body.model or settings.video_model_for_agent
    if body.model is not None and body.model != settings.video_model_for_agent:
        # Another listed video model the person may use, never a chat model or
        # one they are restricted from.
        blocked = settings._minds_restricted_ids() | settings._minds_zdr_blocked_ids()
        if settings._minds_video_enabled_map().get(body.model) is not True or body.model in blocked:
            raise HTTPException(status_code=422, detail="That video model isn't available to you.")
    profile = settings.video_profile()
    profile.update({k: v for k, v in {
        "duration": body.duration, "ratio": body.ratio, "resolution": body.resolution, "moderation": body.moderation,
    }.items() if v is not None})
    previous_video: str | None = None
    if isinstance(body.previousVideo, str):
        try:
            previous_video = vg.check_video_id(body.previousVideo)
        except vg.VideoRequestRefused as exc:
            raise HTTPException(status_code=422, detail="previousVideo isn't a video id.") from exc
    try:
        references = [await _reference(scope, ref, ratio=profile["ratio"]) for ref in body.references]
        previous = (
            await _video_source(scope, body.previousVideo, ratio=profile["ratio"])
            if isinstance(body.previousVideo, _Source) else None
        )
        vg.check_references(references, previous=previous)
    except vg.VideoRequestRefused as exc:
        raise _refused(exc) from exc
    if previous is not None:
        previous_video = previous.data_url
    base, credential = _upstream(request)
    payload = vg.create_body(
        model=model or "", prompt=body.prompt, profile=profile, references=references,
        previous_video=previous_video,
    )
    try:
        response = await get_proxy_client().post(
            f"{base}/videos", headers=_headers(credential), content=json.dumps(payload), timeout=120.0,
        )
    except httpx.RequestError as exc:
        raise _unreachable(exc, creating=True) from exc
    return _job(response, creating=True)


@router.get("/")
async def list_videos(
    request: Request,
    scope: TenantScope = Depends(get_tenant_scope),
    limit: int = Query(default=20, ge=1, le=100),
    after: str | None = Query(default=None, max_length=128),
    order: Literal["asc", "desc"] = "desc",
):
    """The person's recent clips, as inference lists them: what to check
    before resending a create that may have started (``mayHaveStarted``)."""
    await _usable(request, scope)
    params: dict[str, str | int] = {"limit": limit, "order": order}
    if after is not None:
        try:
            params["after"] = vg.check_video_id(after)
        except vg.VideoRequestRefused as exc:
            raise HTTPException(status_code=422, detail="after isn't a video id.") from exc
    base, credential = _upstream(request)
    try:
        response = await get_proxy_client().get(f"{base}/videos", headers=_headers(credential), params=params)
    except httpx.RequestError as exc:
        raise _unreachable(exc) from exc
    if response.status_code >= 400:
        raise _upstream_error(response)
    try:
        payload = response.json()
    except ValueError:
        payload = None
    rows = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail={
            "code": "inference_unavailable", "message": "Inference answered something that isn't a video list.",
        })
    return JSONResponse(
        {"data": [_job_fields(row) for row in rows if isinstance(row, dict)], "has_more": bool(payload.get("has_more"))},
        headers={"Cache-Control": "no-store"},
    )


@router.get("/{video_id}")
async def get_video(video_id: str, request: Request, scope: TenantScope = Depends(get_tenant_scope)):
    """A clip's status, asked of inference as the person (whose videos only it answers)."""
    try:
        vg.check_video_id(video_id)
    except vg.VideoRequestRefused as exc:
        raise _refused(exc) from exc
    await _usable(request, scope)
    base, credential = _upstream(request)
    try:
        response = await get_proxy_client().get(f"{base}/videos/{video_id}", headers=_headers(credential))
    except httpx.RequestError as exc:
        raise _unreachable(exc) from exc
    return _job(response)


async def _stream_content(base: str, credential: str, video_id: str, range_header: str, *, head: bool = False):
    """The clip's MP4 from inference, with a Range header passed through and
    only the content headers passed back."""
    client = get_proxy_client()
    headers = {"Authorization": f"Bearer {credential}", **({"Range": range_header} if range_header else {})}
    try:
        upstream = await client.send(
            client.build_request("GET", f"{base}/videos/{video_id}/content", headers=headers), stream=True,
        )
    except httpx.RequestError as exc:
        raise _unreachable(exc) from exc
    if upstream.status_code >= 400:
        await upstream.aread()
        await upstream.aclose()
        raise _upstream_error(upstream)
    passed = {k: v for k, v in upstream.headers.items() if k.lower() in _CONTENT_HEADERS}
    headers = {**passed, "Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"}
    media_type = upstream.headers.get("content-type") or "video/mp4"
    if head:
        await upstream.aclose()
        return Response(status_code=upstream.status_code, headers=headers, media_type=media_type)

    async def body():
        try:
            async for chunk in upstream.aiter_raw():
                yield chunk
        finally:
            await upstream.aclose()

    return StreamingResponse(body(), status_code=upstream.status_code, headers=headers, media_type=media_type)


@router.get("/{video_id}/content")
async def get_video_content(
    video_id: str,
    request: Request,
    scope: TenantScope = Depends(get_tenant_scope),
    range_header: str = Header(default="", alias="range"),
):
    """The finished MP4, streamed from inference; a Range header passes
    through, so the dialog's player can seek. A ``<video>`` on the web, which
    can't send the bearer, plays a media link instead (``/media-link``)."""
    try:
        vg.check_video_id(video_id)
    except vg.VideoRequestRefused as exc:
        raise _refused(exc) from exc
    await _usable(request, scope)
    base, credential = _upstream(request)
    return await _stream_content(base, credential, video_id, range_header)


# ── media links: a <video> on the web can't send a bearer ────────────────

#: The file name a clip's media link ends in (a player reads the type from it too).
CLIP_MEDIA_NAME = "clip.mp4"


@router.post("/{video_id}/media-link", dependencies=[Depends(require(WindowProof))])
async def create_video_media_link(video_id: str, request: Request, scope: TenantScope = Depends(get_tenant_scope)):
    """A 10-minute signed link to a finished clip on the draft host, for a
    ``<video src>``: the draft links' keys and host (``POST
    /artifacts/drafts/{project}/{artifact}/link`` is the same for an artifact's
    files). Issued only to the clip's owner: inference is asked for the job
    with the caller's own credential first, and it must be completed. Every
    request on the link checks the org switch and zero data retention again
    (``stream_clip_for``). Org deployments with draft links only; elsewhere 404."""
    from cowork.common.settings.app_settings import default_draft_env_label, get_app_settings
    from cowork.draft_host.token import CLIP_TTL_SECONDS, issue_clip_token

    try:
        vg.check_video_id(video_id)
    except vg.VideoRequestRefused as exc:
        raise _refused(exc) from exc
    await _usable(request, scope)
    app_settings = get_app_settings()
    if not app_settings.draft_links_enabled():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail={
            "code": "media_links_unavailable",
            "message": "Media links are not available here; play GET /api/v1/videos/{id}/content.",
        })
    if not scope.user_id or not scope.org_id:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Unauthorized")
    base, credential = _upstream(request)
    try:
        response = await get_proxy_client().get(f"{base}/videos/{video_id}", headers=_headers(credential))
    except httpx.RequestError as exc:
        raise _unreachable(exc) from exc
    if response.status_code >= 400:
        raise _upstream_error(response)
    try:
        job = response.json()
    except ValueError:
        job = None
    if not isinstance(job, dict) or job.get("status") != "completed":
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail={
            "code": "video_not_ready", "message": "The clip isn't finished yet.",
        })
    now = int(time.time())
    token = issue_clip_token(
        env=default_draft_env_label(), sub=str(scope.user_id), org=str(scope.org_id), vid=video_id,
        keys=app_settings.draft_link_keyring(), kid=app_settings.draft_link_kid, now=now,
    )
    logger.warning("Clip media link issued", extra={"event": "clip_media_link_issued"})
    return JSONResponse(
        {"url": f"{app_settings.draft_link_origin()}/_v/{token}/{CLIP_MEDIA_NAME}", "expiresAt": now + CLIP_TTL_SECONDS},
        headers={"Cache-Control": "no-store"},
    )


#: The key a clip link's requests reach inference with, per (org, user,
#: workspace): (key, monotonic expiry). A link carries no credential, so the
#: draft host asks auth for a short-lived key for the link's user, as a remote
#: turn does, and reuses it across the player's range requests.
_clip_keys: dict[tuple[str, str, str], tuple[str, float]] = {}
_clip_key_locks: dict[tuple[str, str, str], asyncio.Lock] = {}
#: A cached key is used while it has at least this long left.
_CLIP_KEY_MARGIN_S = 60.0


async def _clip_key(*, org_id: str, user_id: str, workspace_id: str | None) -> str:
    from cowork.common.settings.app_settings import TurnQueueSettings
    from cowork.draft_host.token import CLIP_TTL_SECONDS
    from cowork.turnqueue.auth_keys import mint_turn_key

    cache_key = (org_id, user_id, workspace_id or "")
    async with _clip_key_locks.setdefault(cache_key, asyncio.Lock()):
        cached = _clip_keys.get(cache_key)
        if cached is not None and cached[1] - time.monotonic() > _CLIP_KEY_MARGIN_S:
            return cached[0]
        ttl = CLIP_TTL_SECONDS + 2 * int(_CLIP_KEY_MARGIN_S)
        key = await mint_turn_key(
            user_id=user_id, org_id=org_id, correlation_id=str(uuid.uuid4()), ttl_seconds=ttl,
            settings=TurnQueueSettings(), workspace_id=workspace_id,
        )
        if not key:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="No credential for the clip.")
        _clip_keys[cache_key] = (key, time.monotonic() + ttl)
        return key


async def stream_clip_for(*, org_id: str, user_id: str, video_id: str, range_header: str = "", head: bool = False):
    """A clip link's request (the draft host's ``/_v/{token}/clip.mp4``), as
    the link's user: the org switch, a video model and zero data retention
    (read live with the user's key, unknown counting as on) are checked on
    every request, as the authenticated routes check them, then the MP4
    streams from this deployment's own inference with Range passed through."""
    from cowork.db.scoped import scope_for_identity
    from cowork.services.comments_proxy import _org_inference_base
    from cowork.services.mindshub_zdr import ZdrState, zdr_state

    vg.check_video_id(video_id)
    scope = scope_for_identity(org_id=org_id, user_id=user_id)
    settings = await _settings(scope)
    reason = vg.settings_reason(settings)
    key = None
    if reason is None:
        key = await _clip_key(org_id=org_id, user_id=user_id, workspace_id=getattr(settings, "hub_workspace_id", None))
        state = await zdr_state(bearer_token=key, org_id=org_id, user_id=user_id)
        if state is not ZdrState.OFF:
            reason = "zdr_restricted" if state is ZdrState.ON else "zdr_unknown"
    if reason is not None:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail={"code": reason, "message": vg.REASON_MESSAGES[reason]})
    return await _stream_content(_org_inference_base(), key or "", video_id, range_header, head=head)


class _SaveBody(BaseModel):
    # Required; optional here only so a missing one gets the sentence below
    # rather than pydantic's "Field required".
    projectId: UUID | None = None
    title: str = Field(min_length=1, max_length=300)
    # What the clip was made from and how, for its sidecar.
    prompt: str = Field(default="", max_length=vg.MAX_PROMPT_CHARS)
    duration: float | None = Field(default=None, gt=0, le=VIDEO_DURATION_MAX_S * 4, allow_inf_nan=False)
    ratio: Literal[VIDEO_RATIOS] | None = None  # type: ignore[valid-type]


async def _download(request: Request, video_id: str) -> bytes:
    base, credential = _upstream(request)
    client = get_proxy_client()
    request_ = client.build_request("GET", f"{base}/videos/{video_id}/content", headers={"Authorization": f"Bearer {credential}"})
    try:
        upstream = await client.send(request_, stream=True)
    except httpx.RequestError as exc:
        raise _unreachable(exc) from exc
    try:
        if upstream.status_code >= 400:
            await upstream.aread()
            raise _upstream_error(upstream)
        parts: list[bytes] = []
        size = 0
        async for chunk in upstream.aiter_raw():
            size += len(chunk)
            if size > vg.MAX_CLIP_BYTES:
                raise HTTPException(status_code=status.HTTP_413_CONTENT_TOO_LARGE, detail="The clip is too large to keep.")
            parts.append(chunk)
        return b"".join(parts)
    finally:
        await upstream.aclose()


def _write_clip_artifact(base: Path, *, title: str, prompt: str, clip: bytes, sidecar: dict) -> tuple[str, str, Path]:
    """A new artifact in *base* holding the clip and its sidecar: (slug, id, folder)."""
    from anton.core.artifacts import ArtifactStore

    from cowork.docs.store import _remove_folder, write_child

    store = ArtifactStore(base)
    made = store.create(name=title, description=prompt[:500], type="mixed", primary=CLIP_FILE)
    folder = store.folder_for(made.slug)
    try:
        write_child(folder, CLIP_FILE, clip)
        write_child(folder, SIDECAR_FILE, json.dumps(sidecar, ensure_ascii=False, indent=2).encode("utf-8"))
    except BaseException:
        _remove_folder(base, made.slug)
        raise
    return made.slug, made.id, folder


#: The names a generated clip's files take in its artifact.
CLIP_FILE = "clip.mp4"
SIDECAR_FILE = "clip.video.json"


async def _writable_source(scope: TenantScope, project_id: UUID):
    """The project's artifacts root a new artifact goes into, as a new doc's
    does (``docs.create_blank_doc``): the owner's or an editor's, 403 for a
    viewer, 404 for a project that isn't there."""
    from cowork.api.v1.endpoints.docs import _project_plan
    from cowork.services.artifact_roots import readable_sources

    plan = await run_db(partial(_project_plan, project_ref=str(project_id), to_write=True), scope=scope)
    sources = await run_efs(partial(readable_sources, plan), scope=scope)
    source = next((s for s in sources if not getattr(s, "external", False)), sources[0] if sources else None)
    if source is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Unknown project")
    return source


async def _record_new_artifact(scope: TenantScope, source, slug: str) -> None:
    """Its creator owns it, and the artifacts list learns of it, as for a new doc."""
    from cowork.docs.listing import record_new_doc
    from cowork.services.artifact_ownership import record_artifact_owner

    await run_db(
        lambda unit: record_artifact_owner(unit, source.project_id, slug, scope.user_id, action="create"),
        scope=scope,
    )
    await run_efs(
        partial(
            record_new_doc, scope=scope, project_id=str(source.project_id) if source.project_id else None,
            artifacts_base=Path(source.base), slug=slug,
        ),
        scope=scope, deadline=False,
    )


@router.post("/{video_id}/artifact", dependencies=[Depends(require(WindowProof))])
async def save_video_artifact(
    video_id: str, body: _SaveBody, request: Request, scope: TenantScope = Depends(get_tenant_scope),
):
    """Keep a finished clip as an artifact of the project, owned by the person."""
    try:
        vg.check_video_id(video_id)
    except vg.VideoRequestRefused as exc:
        raise _refused(exc) from exc
    if body.projectId is None:
        raise HTTPException(status_code=422, detail={
            "code": "project_required",
            "message": "Keeping a clip needs projectId: the UUID of the project the artifact goes into.",
        })
    await require_product_permission(scope, "artifact.manage")
    settings = await _usable(request, scope)
    source = await _writable_source(scope, body.projectId)
    clip = await _download(request, video_id)
    sidecar = vg.video_sidecar(
        name=body.title, duration=body.duration, ratio=body.ratio or settings.video_ratio,
        prompt=body.prompt, video_file=CLIP_FILE,
    )
    slug, artifact_id, _folder = await run_efs(
        partial(_write_clip_artifact, Path(source.base), title=body.title, prompt=body.prompt, clip=clip, sidecar=sidecar),
        scope=scope,
    )
    await _record_new_artifact(scope, source, slug)
    return {
        "artifactId": artifact_id, "slug": slug, "path": CLIP_FILE, "sidecar": SIDECAR_FILE,
        "projectId": str(source.project_id) if source.project_id else None,
        # The clip as the agent's scratchpad names it, relative to the project
        # folder it works in (a desktop turn's working folder; a cloud pod
        # mounts the same artifacts folder): what an "insert this clip" message names.
        "agentPath": "/".join((*_artifacts_root_parts(source), slug, CLIP_FILE)),
    }


def _artifacts_root_parts(source) -> tuple[str, ...]:
    """Where the project's artifacts sit in its folder: ``.anton/artifacts``."""
    parts = tuple(getattr(source, "root_parts", None) or ())
    return parts or (".anton", "artifacts")
