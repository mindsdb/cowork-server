"""Video artifacts (ENG-6072): time anchors, the ``.video.json`` sidecar, and
the scope line a time-scoped change request carries.

A time anchor is the comment ``selector`` JSON the text and doc anchors also
use, kept as a string: ``{"kind":"time","start":12.4,"end":15.0}``. ``end``
is left out for a single moment; ``start >= 0`` and ``end > start``. An
optional ``variant`` names the version on screen (a sidecar variant's
``name``, ``aspect`` or ``file``, e.g. ``"9:16"``), and an optional
``track`` (``"music"``, ``"voice"`` or ``"sfx"``, ENG-6108) one of its sound
tracks; a track anchor without ``end`` means the whole track. Other fields ride along
untouched. A selector that is not a JSON object whose
``kind`` is ``"time"`` (a CSS path, a text or doc anchor) is not one, and is
left alone.

Anton writes ``<name>.video.json`` next to ``<name>.mp4``. Only its scenes,
variants and sound tracks (``audio``) are read here, to name the scenes a
time range covers and check the version and track an anchor names; the
reader is size-capped, skips a malformed entry and ignores every field it
does not know.
"""
from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import NamedTuple

#: The video files the artifact routes stream with range requests, and their
#: Content-Type. Spelled out rather than guessed, as DOCUMENT_CONTENT_TYPES is.
VIDEO_MEDIA_TYPES = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".webm": "video/webm",
}
#: A video's sound stems (ENG-6108), streamed the same way.
AUDIO_MEDIA_TYPES = {
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
}
STREAMED_MEDIA_TYPES = {**VIDEO_MEDIA_TYPES, **AUDIO_MEDIA_TYPES}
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
MAX_VARIANTS = 50
#: A variant id an anchor carries, and each field of a sidecar variant.
MAX_VARIANT_CHARS = 64
#: A sound track an anchor names -> the sidecar's ``audio`` key and how the scope line names it.
TRACKS = {"music": ("music", "Music"), "voice": ("voiceover", "Voice-over"), "sfx": ("sfx", "Sound effects")}
MAX_VOICE_LINES = 500
MAX_VOICE_LINE_TEXT = 500
#: The longest scope line: the time, the version and three scene labels fit
#: well inside it, and the line is clipped to it whatever they are, so a
#: scoped message is never more than the message's cap plus this.
MAX_SCOPE_LINE = 400


class TimeAnchorRefused(ValueError):
    """A selector that says it is a time anchor but is not a valid one."""


class TimeAnchor(NamedTuple):
    start: float
    end: float | None = None
    variant: str | None = None
    track: str | None = None

    def as_json(self) -> dict:
        anchor: dict = {"kind": TIME_ANCHOR_KIND, "start": self.start}
        if self.end is not None:
            anchor["end"] = self.end
        if self.variant is not None:
            anchor["variant"] = self.variant
        if self.track is not None:
            anchor["track"] = self.track
        return anchor

    @property
    def whole_track(self) -> bool:
        """A track anchor with no end: the whole track."""
        return self.track is not None and self.end is None


class Scene(NamedTuple):
    id: str
    start: float
    end: float
    label: str

    def as_json(self) -> dict:
        return {"id": self.id, "start": self.start, "end": self.end, "label": self.label}


class Variant(NamedTuple):
    """One version of the video, as the sidecar lists it."""

    name: str
    file: str | None = None
    aspect: str | None = None
    language: str | None = None

    def as_json(self) -> dict:
        return {"name": self.name, "file": self.file, "aspect": self.aspect, "language": self.language}

    @property
    def label(self) -> str:
        """How the scope line names it: its aspect when it has one (``9:16``), else its name."""
        return self.aspect or self.name


class AudioTrack(NamedTuple):
    """One of the video's sound tracks, as the sidecar's ``audio`` lists it."""

    file: str | None = None
    on: bool = True
    volume: float | None = None


class VoiceLine(NamedTuple):
    start: float
    end: float
    text: str
    file: str | None = None


class Voiceover(NamedTuple):
    track: AudioTrack
    voice_id: str | None = None
    voice_name: str | None = None
    lines: tuple[VoiceLine, ...] = ()


class SidecarAudio(NamedTuple):
    music: AudioTrack | None = None
    voiceover: Voiceover | None = None
    sfx: AudioTrack | None = None

    def has(self, track: str) -> bool:
        """Whether the sidecar lists the anchor *track* (``music``, ``voice``, ``sfx``)."""
        return getattr(self, TRACKS[track][0]) is not None

    @property
    def listed(self) -> bool:
        return any(getattr(self, key) is not None for key, _ in TRACKS.values())


class Sidecar(NamedTuple):
    scenes: list[Scene]
    variants: list[Variant]
    # What the video is, when the sidecar says: frames per second, size and length.
    fps: float | None = None
    width: int | None = None
    height: int | None = None
    duration: float | None = None
    audio: SidecarAudio = SidecarAudio()


EMPTY_SIDECAR = Sidecar([], [])


def is_video(rel_path: str | None) -> bool:
    """Whether *rel_path* names a video the artifact routes stream."""
    return PurePosixPath(rel_path or "").suffix.lower() in VIDEO_MEDIA_TYPES


def video_media_type(rel_path: str) -> str | None:
    return VIDEO_MEDIA_TYPES.get(PurePosixPath(rel_path).suffix.lower())


def is_streamed_media(rel_path: str | None) -> bool:
    """Whether *rel_path* names a video or a sound stem the artifact routes
    stream with range requests."""
    return PurePosixPath(rel_path or "").suffix.lower() in STREAMED_MEDIA_TYPES


def streamed_media_type(rel_path: str) -> str | None:
    return STREAMED_MEDIA_TYPES.get(PurePosixPath(rel_path).suffix.lower())


def _seconds(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TimeAnchorRefused(f"Time anchor '{field}' must be a number of seconds")
    seconds = float(value)
    if not math.isfinite(seconds) or seconds < 0 or seconds > MAX_ANCHOR_SECONDS:
        raise TimeAnchorRefused(
            f"Time anchor '{field}' must be between 0 and {MAX_ANCHOR_SECONDS} seconds"
        )
    return seconds


def _variant_id(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise TimeAnchorRefused("Time anchor 'variant' must be a non-empty string")
    if len(value) > MAX_VARIANT_CHARS or any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise TimeAnchorRefused(
            f"Time anchor 'variant' must be at most {MAX_VARIANT_CHARS} characters, on one line"
        )
    return value.strip()


def _track(value: object) -> str | None:
    if value is None:
        return None
    if value not in TRACKS:
        raise TimeAnchorRefused(f"Time anchor 'track' must be one of {', '.join(TRACKS)}")
    return value  # type: ignore[return-value]


def time_anchor_from_mapping(value: Mapping) -> TimeAnchor:
    """The anchor in an object whose ``kind`` is ``"time"``; raises
    TimeAnchorRefused for a bad ``start``, ``end``, ``variant`` or ``track``."""
    if value.get("kind") != TIME_ANCHOR_KIND:
        raise TimeAnchorRefused("Only time anchors are supported here")
    start = _seconds(value.get("start"), "start")
    variant = _variant_id(value.get("variant"))
    track = _track(value.get("track"))
    end = value.get("end")
    if end is None:
        return TimeAnchor(start, None, variant, track)
    end_seconds = _seconds(end, "end")
    if end_seconds <= start:
        raise TimeAnchorRefused("Time anchor 'end' must be after 'start'")
    return TimeAnchor(start, end_seconds, variant, track)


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


def _optional_text(value: object) -> str | None:
    return _flat(value, MAX_VARIANT_CHARS) if isinstance(value, str) and value.strip() else None


def _parse_variants(raw_variants: object) -> list[Variant]:
    """The sidecar's variants; one without a ``name`` or a ``file`` is skipped."""
    if not isinstance(raw_variants, list):
        return []
    variants: list[Variant] = []
    for raw in raw_variants[:MAX_VARIANTS]:
        if not isinstance(raw, dict):
            continue
        file = _optional_text(raw.get("file"))
        name = _optional_text(raw.get("name")) or file
        if name is None:
            continue
        variants.append(Variant(name, file, _optional_text(raw.get("aspect")), _optional_text(raw.get("language"))))
    return variants


def parse_sidecar(data: bytes) -> Sidecar:
    """The scenes (in time order) and variants of a sidecar's bytes; empty for
    anything that is not a sidecar. Unknown fields are ignored."""
    if len(data) > MAX_SIDECAR_BYTES:
        return EMPTY_SIDECAR
    try:
        value = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return EMPTY_SIDECAR
    if not isinstance(value, dict):
        return EMPTY_SIDECAR
    size = value.get("size") if isinstance(value.get("size"), dict) else {}
    return Sidecar(
        _parse_scenes(value.get("scenes")), _parse_variants(value.get("variants")),
        fps=_positive(value.get("fps")), width=_pixels(size.get("width")), height=_pixels(size.get("height")),
        duration=_positive(value.get("duration")),
        audio=_parse_audio(value.get("audio")),
    )


#: A stem beside the video: a plain file name, as the client's videoSidecar.js reads it.
_STEM_FILE = re.compile(r"(?!\.)[^\\/:]{1,200}\.(?:mp3|wav|m4a)", re.IGNORECASE)


def _stem_file(value: object) -> str | None:
    name = _optional_text(value)
    if name is None or not _STEM_FILE.fullmatch(name) or ".." in name or any(ord(c) < 32 or ord(c) == 127 for c in name):
        return None
    return name


def _audio_track(raw: object) -> AudioTrack | None:
    """A track as the client reads it: none without a stem file beside the
    video, and a volume from 0 to 1 (clamped; 1 when missing)."""
    if not isinstance(raw, dict) or (file := _stem_file(raw.get("file"))) is None:
        return None
    volume = raw.get("volume")
    numeric = isinstance(volume, (int, float)) and not isinstance(volume, bool) and math.isfinite(volume)
    return AudioTrack(file=file, on=raw.get("on") is not False, volume=min(1.0, max(0.0, float(volume))) if numeric else 1.0)


def _voice_lines(raw_lines: object) -> tuple[VoiceLine, ...]:
    if not isinstance(raw_lines, list):
        return ()
    lines: list[VoiceLine] = []
    for raw in raw_lines[:MAX_VOICE_LINES]:
        if not isinstance(raw, dict) or not isinstance(raw.get("text"), str):
            continue
        try:
            start = _seconds(raw.get("start"), "start")
            end = _seconds(raw.get("end"), "end")
        except TimeAnchorRefused:
            continue
        if end > start:
            lines.append(VoiceLine(start, end, _flat(raw["text"], MAX_VOICE_LINE_TEXT), _optional_text(raw.get("file"))))
    return tuple(sorted(lines))


def _parse_audio(raw: object) -> SidecarAudio:
    """The sidecar's ``audio``: ``music``, ``voiceover {voice, lines[]}`` and
    ``sfx``, each with ``file``, ``on`` and ``volume``; a malformed track is
    left out and unknown fields are ignored."""
    if not isinstance(raw, dict):
        return SidecarAudio()
    voiceover = None
    track = _audio_track(raw.get("voiceover"))
    if track is not None:
        voice = raw["voiceover"].get("voice")
        voice = voice if isinstance(voice, dict) else {}
        voiceover = Voiceover(
            track, _optional_text(voice.get("id")), _optional_text(voice.get("name")),
            _voice_lines(raw["voiceover"].get("lines")),
        )
    return SidecarAudio(_audio_track(raw.get("music")), voiceover, _audio_track(raw.get("sfx")))


def _positive(value: object) -> float | None:
    try:
        seconds = _seconds(value, "value")
    except TimeAnchorRefused:
        return None
    return seconds if seconds > 0 else None


def _pixels(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and 0 < value <= 16384 else None


def parse_sidecar_scenes(data: bytes) -> list[Scene]:
    """The scenes of a sidecar's bytes, in time order; [] for anything that
    is not a sidecar. A scene without a numeric ``start``/``end`` (``0 <=
    start < end``) or a label is skipped; unknown fields are ignored."""
    return parse_sidecar(data).scenes


def _parse_scenes(raw_scenes: object) -> list[Scene]:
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
    """The scenes a moment falls in, or a range overlaps; none for a whole track."""
    if anchor.whole_track:
        return []
    if anchor.end is None:
        return [s for s in scenes if s.start <= anchor.start < s.end]
    return [s for s in scenes if s.start < anchor.end and anchor.start < s.end]


def match_variant(anchor: TimeAnchor, variants: list[Variant]) -> Variant | None:
    """The sidecar variant the anchor names (by ``name``, then ``aspect``,
    then ``file``); None when it names none. Raises TimeAnchorRefused when the
    sidecar lists variants and none is the one named."""
    if anchor.variant is None or not variants:
        return None
    for field in ("name", "aspect", "file"):
        for variant in variants:
            if getattr(variant, field) == anchor.variant:
                return variant
    known = ", ".join(v.name for v in variants[:10])
    raise TimeAnchorRefused(f"Time anchor 'variant' {anchor.variant!r} is not a version of this video ({known})")


def check_track(anchor: TimeAnchor, audio: SidecarAudio) -> None:
    """Raises TimeAnchorRefused when the anchor names a track the sidecar's
    ``audio`` does not list, as long as it lists any (an older sidecar names
    no tracks, so says nothing either way)."""
    if anchor.track is None or not audio.listed or audio.has(anchor.track):
        return
    raise TimeAnchorRefused(f"This video has no {TRACKS[anchor.track][1].lower()} track")


def scope_line(anchor: TimeAnchor, scenes: list[Scene] | None = None, variant: Variant | None = None) -> str:
    """``At 0:12–0:15 in the 9:16 version (scene: Features)``: where a change
    or comment is, in words. One line, at most MAX_SCOPE_LINE characters:
    every label is flattened. The version is the matched sidecar variant's
    label, else the anchor's own ``variant``."""
    start = format_time(anchor.start)
    end = format_time(anchor.end) if anchor.end is not None else start
    if anchor.track is not None:
        # "Voice-over, 0:12–0:20" or "Music, whole video" (ENG-6108).
        when = "whole video" if anchor.whole_track else (start if end == start else f"{start}–{end}")
        line = f"{TRACKS[anchor.track][1]}, {when}"
    else:
        line = f"At {start}" if end == start else f"At {start}–{end}"
    version = variant.label if variant is not None else anchor.variant
    if version:
        line += f" in the {_flat(version, MAX_VARIANT_CHARS)} version"
    covered = scenes_at(anchor, scenes or [])
    if covered:
        labels = [scene.label for scene in covered[:MAX_SCOPE_SCENES]]
        more = len(covered) - len(labels)
        named = ", ".join(labels) + (f" +{more} more" if more else "")
        line += f" (scene{'s' if len(covered) > 1 else ''}: {named})"
    return _flat(line, MAX_SCOPE_LINE)


def read_sidecar_scenes(source, folder, video_rel: str) -> list[Scene]:
    """The scenes of *video_rel*'s sidecar (``read_sidecar``)."""
    return read_sidecar(source, folder, video_rel).scenes


def read_sidecar(source, folder, video_rel: str) -> Sidecar:
    """*video_rel*'s sidecar in the artifact *folder* that *source*
    authorized, opened without following any link
    (artifact_files.open_pinned_draft_file); empty when it has none or it
    cannot be read. Runs on the file store's threads."""
    from cowork.common.paths import read_bounded
    from cowork.services import artifact_files

    try:
        parts = artifact_files.relative_file_parts(sidecar_path(video_rel))
        opened = artifact_files.open_pinned_draft_file(source, folder, parts)
    except (ValueError, OSError, artifact_files.ArtifactFileRefused):
        return EMPTY_SIDECAR
    with opened.resources:
        if opened.file_stat.st_size > MAX_SIDECAR_BYTES:
            return EMPTY_SIDECAR
        try:
            data = b"".join(read_bounded(opened.fd, MAX_SIDECAR_BYTES + 1))
        except OSError:
            return EMPTY_SIDECAR
    return parse_sidecar(data)
