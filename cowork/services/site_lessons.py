"""Site lessons a cloud turn sends back, checked again before they are stored.

The pod is untrusted. It reads the person's lessons from a read only mount
and reports each changed site file whole, with the hash of the stored text it
was built from. Here every line passes anton's write-time filters again, and
lines the stored file did not have are checked against this turn's values
too, since the stored lines may hold an earlier turn's words on purpose.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Iterable
from pathlib import Path

from anton.core.browser.lesson_filters import (
    drop_reason,
    holds_user_word,
    shown_template_drop_reason,
    task_values,
    template_drop_reason,
    user_words,
)
from anton.core.browser.lesson_store import (
    FileLessonStorage,
    Lesson,
    SiteLessons,
    add_path,
    add_pitfall,
    add_template,
    add_url_shapes,
    filename,
    parse,
    render,
)

logger = logging.getLogger(__name__)

#: The most site files one turn may send; the rest are dropped.
MAX_ENTRIES = 10
#: The longest site file one turn may send, in bytes.
MAX_TEXT_BYTES = 16 * 1024

_PLACEHOLDER = re.compile(r"\{[^{}]*\}")


def _dropped(kind: str, reason: str) -> None:
    logger.info("site lesson dropped", extra={"event": "turn_site_lesson_dropped", "kind": kind, "reason": reason})


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _entry_reason(entry: object) -> str | None:
    if not isinstance(entry, dict):
        return "not_an_object"
    site, text, base = entry.get("site"), entry.get("text"), entry.get("base")
    if not isinstance(site, str) or filename(site) is None:
        return "bad_site"
    if not isinstance(text, str):
        return "bad_text"
    if base is not None and not isinstance(base, str):
        return "bad_base"
    if len(text.encode("utf-8")) > MAX_TEXT_BYTES:
        return "too_large"
    return None


class _Checks:
    """The filters for one site, with this turn's values."""

    def __init__(self, site: str, stored: SiteLessons, values: set[str], words: set[str]) -> None:
        self.site = site
        self.values = values
        self.words = words
        self._stored = {
            "template": {t.text: t for t in stored.templates},
            "path": {p.text: p for p in stored.paths},
            "pitfall": {p.text: p for p in stored.pitfalls},
        }

    def kept(self, lesson: Lesson, kind: str) -> Lesson | None:
        """``lesson`` when it passes, with a place that fails cleared, as the
        writer does. None when it is dropped."""
        before = self._stored[kind].get(lesson.text)
        reason = self._text_reason(lesson.text, kind, new=before is None)
        if reason is None and lesson.goal:
            reason = drop_reason(lesson.goal, self.site, self._new_values(before is None or before.goal != lesson.goal))
        if reason is not None:
            _dropped(kind, reason)
            return None
        if lesson.place and not self._place_ok(lesson.place, new=before is None or before.place != lesson.place):
            _dropped("place", "place")
            lesson.place = ""
        return lesson

    def _new_values(self, new: bool) -> set[str]:
        return self.values if new else set()

    def _text_reason(self, text: str, kind: str, *, new: bool) -> str | None:
        if kind != "template":
            return drop_reason(text, self.site, self._new_values(new))
        reason = shown_template_drop_reason(text, self.site)
        if reason is None and new:
            # No address the site produced reaches the server: the template
            # with its placeholders filled stands in, so its literals are checked.
            reason = template_drop_reason(text, _PLACEHOLDER.sub("x", text), self.site, self.values, self.words)
        return reason

    def _place_ok(self, place: str, *, new: bool) -> bool:
        if drop_reason(place, self.site, self._new_values(new)) is not None:
            return False
        return not (new and holds_user_word(place, self.words, self.site))


def _checked_text(site: str, text: str, current: str | None, values: set[str], words: set[str]) -> str:
    """The file's text with only the lines that pass, its header and caps
    written by ``render``."""
    incoming = parse(site, text)
    checks = _Checks(site, parse(site, current), values, words)
    out = SiteLessons(site=site)
    add_url_shapes(out, incoming.url_shapes)
    for kind, lessons, add in (
        ("template", incoming.templates, add_template),
        ("path", incoming.paths, add_path),
        ("pitfall", incoming.pitfalls, add_pitfall),
    ):
        for lesson in lessons:
            kept = checks.kept(lesson, kind)
            if kept is not None:
                add(out, kept)
    return render(out)


def apply_turn_site_lessons(
    folder: Path, entries: object, user_texts: list[str], typed: Iterable[str] = (),
) -> int:
    """Store the site files of one ``turn_site_lessons`` reply in ``folder``,
    one person's lessons. ``user_texts`` are the person's messages and
    ``typed`` the values the turn typed or picked: no new line may hold one.
    Returns how many files were stored."""
    if not isinstance(entries, list):
        _dropped("entry", "not_a_list")
        return 0
    typed = [value.strip() for value in typed if isinstance(value, str) and value.strip()]
    values = task_values([], user_texts, typed) | set(typed)
    words = user_words(user_texts)
    storage = FileLessonStorage(folder)
    stored = 0
    for index, entry in enumerate(entries):
        if index >= MAX_ENTRIES:
            _dropped("entry", "too_many")
            break
        reason = _entry_reason(entry)
        if reason is not None:
            _dropped("entry", reason)
            continue
        site = entry["site"]
        current = storage.load(site)
        if (None if current is None else _text_hash(current)) != entry["base"]:
            _dropped("entry", "conflict")
            continue
        text = _checked_text(site, entry["text"], current, values, words)
        if text == current:
            continue
        folder.mkdir(parents=True, exist_ok=True)
        if storage.save(site, text, expected=current):
            stored += 1
        else:
            _dropped("entry", "conflict")
    return stored
