"""Video artifacts (ENG-6072): time anchors, the ``.video.json`` sidecar, and
the scope line a time-scoped change request carries.

A time anchor is the comment ``selector`` JSON the text and doc anchors also
use, kept as a string: ``{"kind":"time","start":12.4,"end":15.0}``. ``end``
is left out for a single moment; ``start >= 0`` and ``end > start``. Other
fields ride along untouched. A selector that is not a JSON object whose
``kind`` is ``"time"`` (a CSS path, a text or doc anchor) is not one, and is
left alone.

Anton writes ``<name>.video.json`` next to ``<name>.mp4``. Only its scenes are
read here, to name the scenes a time range covers; the reader is size-capped,
skips a malformed scene and ignores every field it does not know.
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import NamedTuple

#: The video files the artifact routes stream with range requests, and their
#: Content-Type. Spelled out rather than guessed, as DOCUMENT_CONTENT_TYPES is.
VIDEO_MEDIA_TYPES = {
    ".mp4": "video/mp4",
    ".webm": "video/webm",
}
#: The sidecar's name is the video's stem plus this.
SIDECAR_SUFFIX = ".video.json"

TIME_ANCHOR_KIND = "time"
#: No video artifact runs a day; a time past it is a mistake, not a moment.
MAX_ANCHOR_SECONDS = 24 * 60 * 60

#: The sidecar is a few KB; anything past this is not one Anton wrote.
MAX_SIDECAR_BYTES = 256 * 1024
MAX_SCENES = 500
MAX_SCENE_LABEL = 60
#: The scope line names at most this many scenes, then "+N more".
MAX_SCOPE_SCENES = 3


class TimeAnchorRefused(ValueError):
    """A selector that says it is a time anchor but is not a valid one."""


class TimeAnchor(NamedTuple):
    start: float
    end: float | None = None

    def as_json(self) -> dict:
        anchor: dict = {"kind": TIME_ANCHOR_KIND, "start": self.start}
        if self.end is not None:
            anchor["end"] = self.end
        return anchor


class Scene(NamedTuple):
    id: str
    start: float
    end: float
    label: str

    def as_json(self) -> dict:
        return {"id": self.id, "start": self.start, "end": self.end, "label": self.label}


def is_video(rel_path: str | None) -> bool:
    """Whether *rel_path* names a video the artifact routes stream."""
    return PurePosixPath(rel_path or "").suffix.lower() in VIDEO_MEDIA_TYPES


def video_media_type(rel_path: str) -> str | None:
    return VIDEO_MEDIA_TYPES.get(PurePosixPath(rel_path).suffix.lower())


def _seconds(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TimeAnchorRefused(f"Time anchor '{field}' must be a number of seconds")
    seconds = float(value)
    if not math.isfinite(seconds) or seconds < 0 or seconds > MAX_ANCHOR_SECONDS:
        raise TimeAnchorRefused(
            f"Time anchor '{field}' must be between 0 and {MAX_ANCHOR_SECONDS} seconds"
        )
    return seconds


def time_anchor_from_mapping(value: Mapping) -> TimeAnchor:
    """The anchor in an object whose ``kind`` is ``"time"``; raises
    TimeAnchorRefused for a bad ``start`` or ``end``."""
    if value.get("kind") != TIME_ANCHOR_KIND:
        raise TimeAnchorRefused("Only time anchors are supported here")
    start = _seconds(value.get("start"), "start")
    end = value.get("end")
    if end is None:
        return TimeAnchor(start)
    end_seconds = _seconds(end, "end")
    if end_seconds <= start:
        raise TimeAnchorRefused("Time anchor 'end' must be after 'start'")
    return TimeAnchor(start, end_seconds)


def parse_time_anchor(selector: object) -> TimeAnchor | None:
    """The time anchor a comment selector holds, or None when it holds none.

    Raises TimeAnchorRefused only for a JSON object whose ``kind`` is
    ``"time"`` and whose times are not valid; every other selector is not a
    time anchor and passes as it is.
    """
    if not isinstance(selector, str) or not selector.lstrip().startswith("{"):
        return None
    try:
        value = json.loads(selector)
    except ValueError:
        return None
    if not isinstance(value, dict) or value.get("kind") != TIME_ANCHOR_KIND:
        return None
    return time_anchor_from_mapping(value)


def format_time(seconds: float) -> str:
    """``0:12``, ``12:05``, ``1:02:03``: whole seconds, as a player shows them."""
    whole = int(seconds)
    hours, rest = divmod(whole, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def _flat(value: object, limit: int) -> str:
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def sidecar_path(video_rel: str) -> str:
    """``clips/promo.mp4`` -> ``clips/promo.video.json``."""
    path = PurePosixPath(video_rel)
    return str(path.with_name(path.stem + SIDECAR_SUFFIX))


def parse_sidecar_scenes(data: bytes) -> list[Scene]:
    """The scenes of a sidecar's bytes, in time order; [] for anything that
    is not a sidecar. A scene without a numeric ``start``/``end`` (``0 <=
    start < end``) or a label is skipped; unknown fields are ignored."""
    if len(data) > MAX_SIDECAR_BYTES:
        return []
    try:
        value = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return []
    raw_scenes = value.get("scenes") if isinstance(value, dict) else None
    if not isinstance(raw_scenes, list):
        return []
    scenes: list[Scene] = []
    for index, raw in enumerate(raw_scenes[:MAX_SCENES]):
        if not isinstance(raw, dict):
            continue
        try:
            start = _seconds(raw.get("start"), "start")
            end = _seconds(raw.get("end"), "end")
        except TimeAnchorRefused:
            continue
        label = raw.get("label")
        if end <= start or not isinstance(label, str) or not label.strip():
            continue
        scene_id = raw.get("id")
        scenes.append(Scene(
            id=_flat(scene_id, 64) if isinstance(scene_id, (str, int)) and not isinstance(scene_id, bool)
            else str(index),
            start=start,
            end=end,
            label=_flat(label, MAX_SCENE_LABEL),
        ))
    return sorted(scenes, key=lambda scene: (scene.start, scene.end))


def scenes_at(anchor: TimeAnchor, scenes: list[Scene]) -> list[Scene]:
    """The scenes a moment falls in, or a range overlaps."""
    if anchor.end is None:
        return [s for s in scenes if s.start <= anchor.start < s.end]
    return [s for s in scenes if s.start < anchor.end and anchor.start < s.end]


def scope_line(anchor: TimeAnchor, scenes: list[Scene] | None = None) -> str:
    """``At 0:12–0:15 (scene: Features)``: where a change or comment is, in
    words. One line: every scene label is flattened."""
    start = format_time(anchor.start)
    end = format_time(anchor.end) if anchor.end is not None else start
    line = f"At {start}" if end == start else f"At {start}–{end}"
    covered = scenes_at(anchor, scenes or [])
    if covered:
        labels = [scene.label for scene in covered[:MAX_SCOPE_SCENES]]
        more = len(covered) - len(labels)
        named = ", ".join(labels) + (f" +{more} more" if more else "")
        line += f" (scene{'s' if len(covered) > 1 else ''}: {named})"
    return line


def read_sidecar_scenes(source, folder, video_rel: str) -> list[Scene]:
    """The scenes of *video_rel*'s sidecar in the artifact *folder* that
    *source* authorized, opened without following any link
    (artifact_files.open_pinned_draft_file); [] when it has none or it cannot
    be read. Runs on the file store's threads."""
    from cowork.common.paths import read_bounded
    from cowork.services import artifact_files

    try:
        parts = artifact_files.relative_file_parts(sidecar_path(video_rel))
        opened = artifact_files.open_pinned_draft_file(source, folder, parts)
    except (ValueError, OSError, artifact_files.ArtifactFileRefused):
        return []
    with opened.resources:
        if opened.file_stat.st_size > MAX_SIDECAR_BYTES:
            return []
        try:
            data = b"".join(read_bounded(opened.fd, MAX_SIDECAR_BYTES + 1))
        except OSError:
            return []
    return parse_sidecar_scenes(data)
