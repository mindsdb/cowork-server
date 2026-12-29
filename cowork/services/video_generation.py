"""Video generation through MindsHub inference (ENG-6075).

The person's video model (``UserSettings.video_model_for_agent``) renders a
clip through inference's video API, asked with the person's own credential
(the same upstream and credential the comments proxy uses:
``comments_proxy.resolve_comments_upstream``):

* ``POST {base}/videos`` (JSON) creates a job and answers ``{"id", "status", ...}``;
* ``GET {base}/videos/{id}`` polls it (``queued``, ``in_progress``,
  ``completed`` or ``failed``);
* ``GET {base}/videos/{id}/content`` is the MP4.

Video models bill per generated second and are not covered by zero data
retention, so every route here first asks ``video_refusal``: the
organization's switch, a video model to use, and zero data retention off.

Media the person owns can be references: a file of an artifact they may
review (which is where the scratchpad's clips land), an uploaded file, a
frame of a video artifact, or a range of one. A frame or range is cut with
ffmpeg, a range to 24 fps at the clip's output size, as Muse Video 2 requires.
Every reference reaches inference as a ``data:`` URL. ffmpeg runs on the
desktop only: on a multi-tenant server a frame or range is refused (send the
whole video), since artifact files there are untrusted input.
"""
from __future__ import annotations

import base64
import logging
import os
import re
import shutil
import stat
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cowork.common.settings.app_settings import (
    VIDEO_DURATION_MAX_S,
    VIDEO_DURATION_MIN_S,
    VIDEO_MODERATIONS,
    VIDEO_RATIOS,
    VIDEO_RESOLUTIONS,
)

logger = logging.getLogger(__name__)

#: Why video can't be generated, as Settings and the routes say it.
REASON_MESSAGES = {
    "video_disabled": "Your organization has turned video generation off.",
    "not_on_mindshub": "Video generation needs MindsHub as a model provider.",
    "no_video_model": "No video model is available. Pick one in Settings once MindsHub lists one.",
    "zdr_restricted": "Video generation isn't available while zero data retention is on: video models aren't covered by it.",
    "zdr_unknown": "Video generation is unavailable right now. Try again shortly.",
}

#: Inference's limits for one request (Muse Video 2's), checked here first so
#: a request that can't pass never leaves the server.
MAX_PROMPT_CHARS = 32_000
MAX_REFERENCES = {"image": 20, "video": 5, "audio": 5}
MAX_REFERENCE_BYTES = {"image": 10 * 1024 * 1024, "video": 50 * 1024 * 1024, "audio": 20 * 1024 * 1024}
#: Reference videos together run at most this long, each at least the minimum.
MAX_REFERENCE_VIDEO_TOTAL_S = 30.0
MIN_REFERENCE_VIDEO_S = 4.0
#: The fps inference wants reference videos at, and generated clips come at.
VIDEO_FPS = 24
#: A finished clip is downloaded into an artifact up to this size.
MAX_CLIP_BYTES = 500 * 1024 * 1024
#: The largest video a frame or range is cut from.
MAX_SOURCE_VIDEO_BYTES = 200 * 1024 * 1024
#: How long ffmpeg may take over one frame or range.
FFMPEG_TIMEOUT_S = 120

#: The output size of a 720p clip, per ratio: what a reference range is scaled to.
OUTPUT_SIZES_720P = {
    "16:9": (1280, 720),
    "9:16": (720, 1280),
    "4:3": (960, 720),
    "3:4": (720, 960),
    "1:1": (720, 720),
    "21:9": (1680, 720),
}

#: An inference job id: one URL segment of plain characters.
_VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")

REFERENCE_MEDIA_TYPES = {
    "image": {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"},
    "video": {".mp4": "video/mp4", ".webm": "video/webm", ".mov": "video/quicktime"},
    "audio": {".mp3": "audio/mpeg", ".wav": "audio/wav", ".m4a": "audio/mp4", ".aac": "audio/aac", ".ogg": "audio/ogg"},
}


class VideoRequestRefused(ValueError):
    """A request or reference this server won't send, with the reason to show."""

    def __init__(self, message: str, *, status_code: int = 422) -> None:
        super().__init__(message)
        self.status_code = status_code


def choices() -> dict[str, Any]:
    """The video profile's choices, for Settings and the generate-clip dialog."""
    return {
        "duration": {"min": VIDEO_DURATION_MIN_S, "max": VIDEO_DURATION_MAX_S},
        "ratios": list(VIDEO_RATIOS),
        "resolutions": list(VIDEO_RESOLUTIONS),
        "moderations": list(VIDEO_MODERATIONS),
    }


def settings_reason(settings) -> str | None:
    """Why the settings alone rule video out, or None: everything but zero
    data retention, which needs a MindsHub read (``video_reason``)."""
    if not getattr(settings, "video_generation_enabled", True):
        return "video_disabled"
    if not settings._images_go_to_mindshub():
        return "not_on_mindshub"
    if settings.video_model_for_agent is None:
        return "no_video_model"
    return None


async def video_reason(settings, *, scope, org_bearer: str = "", zdr_state=None) -> str | None:
    """Why video can't be generated for this caller now, or None. An
    unreadable zero data retention answer counts as on, as for voice.
    ``zdr_state``: the answer the caller read already, else it is read here."""
    from cowork.services.mindshub_zdr import ZdrState, zdr_state_for

    reason = settings_reason(settings)
    if reason is not None:
        return reason
    state = zdr_state
    if state is None:
        try:
            state = await zdr_state_for(scope=scope, settings=settings, org_bearer=org_bearer, runs_on_mindshub=True)
        except Exception:
            logger.warning("video: couldn't read zero data retention, so video is off", exc_info=True)
            state = ZdrState.UNKNOWN
    if state is ZdrState.ON:
        return "zdr_restricted"
    if state is not ZdrState.OFF:
        return "zdr_unknown"
    return None


async def video_availability(
    settings, *, scope, org_bearer: str = "", listed: bool = True, zdr_state=None,
) -> dict[str, Any]:
    """What Settings shows about video: whether it can be generated, why not,
    the model, the profile and its choices. ``listed`` False (MindsHub lists
    no video model) answers ``no_video_model`` without asking anything."""
    reason = settings_reason(settings) or (None if listed else "no_video_model")
    if reason is None:
        reason = await video_reason(settings, scope=scope, org_bearer=org_bearer, zdr_state=zdr_state)
    return {
        "available": reason is None,
        "reason": reason,
        **({"message": REASON_MESSAGES[reason]} if reason else {}),
        "model": settings.video_model_for_agent if reason is None else None,
        "profile": settings.video_profile(),
        "choices": choices(),
    }


def check_video_id(video_id: str) -> str:
    if not _VIDEO_ID.fullmatch(video_id or ""):
        raise VideoRequestRefused("Unknown video", status_code=404)
    return video_id


# ── references ───────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Reference:
    """One reference input, ready for inference."""

    role: str  # image | video | audio
    data_url: str
    seconds: float | None = None


def media_type_for(role: str, name: str) -> str:
    """The reference's media type by its name, or a 422 for a file that is
    not one the role takes."""
    suffix = Path(name).suffix.lower()
    found = REFERENCE_MEDIA_TYPES[role].get(suffix)
    if found is None:
        allowed = ", ".join(sorted(REFERENCE_MEDIA_TYPES[role]))
        raise VideoRequestRefused(f"A {role} reference must be one of {allowed}.")
    return found


def as_reference(role: str, data: bytes, media_type: str, *, seconds: float | None = None) -> Reference:
    if not data:
        raise VideoRequestRefused(f"The {role} reference is empty.")
    if len(data) > MAX_REFERENCE_BYTES[role]:
        raise VideoRequestRefused(
            f"A {role} reference can be at most {MAX_REFERENCE_BYTES[role] // (1024 * 1024)} MB.",
            status_code=413,
        )
    return Reference(role, f"data:{media_type};base64,{base64.b64encode(data).decode('ascii')}", seconds)


def check_references(references: list[Reference]) -> None:
    """Inference's counts and the reference videos' total length."""
    for role, most in MAX_REFERENCES.items():
        if sum(1 for ref in references if ref.role == role) > most:
            raise VideoRequestRefused(f"At most {most} {role} references.")
    total = sum(ref.seconds or 0 for ref in references if ref.role == "video")
    if total > MAX_REFERENCE_VIDEO_TOTAL_S:
        raise VideoRequestRefused(
            f"Reference videos can run at most {MAX_REFERENCE_VIDEO_TOTAL_S:g} seconds together."
        )


def _org_mode() -> bool:
    """True when this deployment is multi-tenant (comments_proxy._org_mode's check)."""
    from cowork.common.settings.app_settings import get_app_settings

    return get_app_settings().tenancy_mode == "org"


#: Why a frame or range isn't cut on a multi-tenant server.
CUT_ON_DESKTOP_ONLY = "Frames and ranges of a video are cut in the desktop app; send the whole video as the reference here."


def ffmpeg_path() -> str:
    """ffmpeg, on the desktop only. Artifact files on a multi-tenant server
    come from shared storage any org's agent writes, and ffmpeg parses them,
    so it never runs there (tests/test_no_subprocess_static.py)."""
    if _org_mode():
        raise VideoRequestRefused(CUT_ON_DESKTOP_ONLY, status_code=501)
    found = shutil.which("ffmpeg")
    if not found:
        raise VideoRequestRefused("Cutting frames and ranges needs ffmpeg, which this server doesn't have.", status_code=501)
    return found


def _run_ffmpeg(args: list[str]) -> None:
    if _org_mode():
        raise VideoRequestRefused(CUT_ON_DESKTOP_ONLY, status_code=501)
    try:
        subprocess.run(
            args, check=True, timeout=FFMPEG_TIMEOUT_S,
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )
    except subprocess.TimeoutExpired as exc:
        raise VideoRequestRefused("Cutting the video took too long.") from exc
    except subprocess.CalledProcessError as exc:
        logger.warning("video: ffmpeg failed: %s", (exc.stderr or b"")[-500:].decode("utf-8", "replace"))
        raise VideoRequestRefused("That video couldn't be cut. Is the time inside it?") from exc


#: The demuxer ffmpeg is held to per suffix, so a file named .mp4 that is
#: really a playlist (HLS, concat) is never read as one; with the protocol
#: allowlist it reads the one local file it was given and nothing else.
_DEMUXERS = {".mp4": "mov", ".mov": "mov", ".m4v": "mov", ".webm": "matroska"}


def _input_args(source: Path) -> list[str]:
    demuxer = _DEMUXERS.get(source.suffix.lower())
    if demuxer is None:
        raise VideoRequestRefused("Frames and ranges are cut from .mp4, .mov or .webm videos.")
    return ["-protocol_whitelist", "file", "-f", demuxer, "-i", str(source)]


def cut_frame(video: bytes, *, at: float, suffix: str = ".mp4") -> bytes:
    """One frame of *video* at *at* seconds, as a PNG. The bytes go through a
    private temporary folder: ffmpeg reads a file the server made, never a
    path from the request."""
    ffmpeg = ffmpeg_path()
    with tempfile.TemporaryDirectory(prefix="cowork-video-") as folder:
        source = Path(folder) / f"source{suffix}"
        frame = Path(folder) / "frame.png"
        source.write_bytes(video)
        _run_ffmpeg([
            ffmpeg, "-nostdin", "-loglevel", "error", "-ss", f"{at:.3f}", *_input_args(source),
            "-frames:v", "1", "-f", "image2", "-y", str(frame),
        ])
        if not frame.is_file() or frame.stat().st_size == 0:
            raise VideoRequestRefused("That moment is past the end of the video.")
        return frame.read_bytes()


def cut_range(video: bytes, *, start: float, end: float, ratio: str, suffix: str = ".mp4") -> bytes:
    """*video* from *start* to *end* seconds, re-encoded to 24 fps at the
    clip's output size for *ratio* (letterboxed to keep its shape), with its
    audio, as an MP4."""
    length = end - start
    if length < MIN_REFERENCE_VIDEO_S or length > MAX_REFERENCE_VIDEO_TOTAL_S:
        raise VideoRequestRefused(
            f"A reference range runs {MIN_REFERENCE_VIDEO_S:g} to {MAX_REFERENCE_VIDEO_TOTAL_S:g} seconds."
        )
    width, height = OUTPUT_SIZES_720P[ratio]
    ffmpeg = ffmpeg_path()
    scale = (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={VIDEO_FPS}"
    )
    with tempfile.TemporaryDirectory(prefix="cowork-video-") as folder:
        source = Path(folder) / f"source{suffix}"
        cut = Path(folder) / "range.mp4"
        source.write_bytes(video)
        _run_ffmpeg([
            ffmpeg, "-nostdin", "-loglevel", "error", "-ss", f"{start:.3f}", *_input_args(source),
            "-t", f"{length:.3f}", "-vf", scale, "-r", str(VIDEO_FPS),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart",
            "-y", str(cut),
        ])
        if not cut.is_file() or cut.stat().st_size == 0:
            raise VideoRequestRefused("That range is past the end of the video.")
        return cut.read_bytes()


def read_capped(fd: int, size: int, cap: int) -> bytes:
    """At most *cap* bytes of a pinned descriptor, refused past it."""
    from cowork.common.paths import read_bounded

    if size > cap:
        raise VideoRequestRefused(f"That file is larger than {cap // (1024 * 1024)} MB.", status_code=413)
    data = b"".join(read_bounded(fd, cap + 1))
    if len(data) > cap:
        raise VideoRequestRefused(f"That file is larger than {cap // (1024 * 1024)} MB.", status_code=413)
    return data


def read_artifact_file(artifact, parts: tuple[str, ...], cap: int) -> bytes:
    """A file of an artifact the review lookup resolved, at *parts* (already
    checked as the draft preview checks a path), opened without following any
    link, so a reference reads only what the person could already see. Runs
    on the file store's threads."""
    from cowork.services import artifact_files

    try:
        opened = artifact_files.open_pinned_draft_file(artifact.source, artifact.folder, parts)
    except artifact_files.ArtifactFileRefused as exc:
        raise VideoRequestRefused("Artifact file not found", status_code=404) from exc
    with opened.resources:
        return read_capped(opened.fd, opened.file_stat.st_size, cap)


def read_stored_file(path: str, cap: int) -> bytes:
    """An uploaded file's bytes, at most *cap*. Runs on the file store's threads."""
    from cowork.common.paths import O_NOFOLLOW, O_NONBLOCK, open_fd

    try:
        fd = open_fd(path, os.O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
    except OSError as exc:
        raise VideoRequestRefused("File not found", status_code=404) from exc
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise VideoRequestRefused("File not found", status_code=404)
        return read_capped(fd, info.st_size, cap)
    finally:
        os.close(fd)


# ── inference ────────────────────────────────────────────────────────────


def create_body(
    *,
    model: str,
    prompt: str,
    profile: dict[str, Any],
    references: list[Reference],
    previous_video: str | None = None,
) -> dict[str, Any]:
    """The JSON ``POST /v1/videos`` takes."""
    body: dict[str, Any] = {"model": model, "prompt": prompt, **profile}
    for role in ("image", "video", "audio"):
        urls = [ref.data_url for ref in references if ref.role == role]
        if urls:
            body[f"reference_{role}s"] = urls
    if previous_video:
        body["previous_video"] = previous_video
    return body


def video_sidecar(*, name: str, duration: float | None, ratio: str | None, prompt: str, video_file: str) -> dict:
    """The ``.video.json`` an artifact made from a generated clip carries
    (ENG-6072's contract): one generated scene for the whole clip."""
    sidecar: dict[str, Any] = {
        "version": 1,
        "fps": VIDEO_FPS,
        "aspect": ratio,
        "style": "generated",
        "variants": [{"name": "default", "file": video_file, "aspect": ratio, "language": None}],
        "prompt": prompt[:2000],
    }
    if ratio in OUTPUT_SIZES_720P:
        width, height = OUTPUT_SIZES_720P[ratio]
        sidecar["size"] = {"width": width, "height": height}
    if duration:
        sidecar["duration"] = duration
        sidecar["scenes"] = [{"id": "clip", "start": 0, "end": duration, "label": name[:60], "source": "generated"}]
    return sidecar
