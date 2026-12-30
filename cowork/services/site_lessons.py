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
from uuid import UUID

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
from anton.core.browser.step_log import user_texts
# The session's own note prefixes and compacted-summary marker, so these user
# texts are the ones the pod's writer filtered with. anton exports no public names.
from anton.core.session import _COMPACTED_MARKER, _NOTE_PREFIXES

from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import ScopedSession, TenantScope, scoped_user_storage_root
from cowork.services.conversations import ConversationService
from cowork.services.projects import is_comparison_sandbox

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
        # As the desktop writer does: no file for a site with nothing kept.
        if text == current or (current is None and text == render(SiteLessons(site=site))):
            continue
        folder.mkdir(parents=True, exist_ok=True)
        if storage.save(site, text, expected=current):
            stored += 1
        else:
            _dropped("entry", "conflict")
    return stored


def site_lessons_folder(scope: TenantScope) -> Path:
    """The person's own lessons folder, the one the pod mounts read only."""
    base = Path(get_app_settings().site_lessons_dir).expanduser()
    return scoped_user_storage_root(base, scope, store="site_lessons")


def turn_site_lessons_block(session: ScopedSession, *, comparison: bool) -> dict | None:
    """The ``site_lessons`` field of a cloud turn whose person has "Learn from
    sites" on, None without a user. The folder is made here, before the job
    is queued, since a subPath mount needs it. A comparison side reads
    lessons but never writes them."""
    scope = session.scope
    if not scope.user_id:
        return None
    site_lessons_folder(scope).mkdir(parents=True, exist_ok=True)
    return {"write": not comparison}


def turn_user_texts(history: list, input_text: str) -> list[str]:
    """The person's messages the pod's lesson writer reads: the seeded
    history and this turn's input."""
    return user_texts([*history, {"role": "user", "content": input_text}], _NOTE_PREFIXES, _COMPACTED_MARKER)


def typed_values(rows: object) -> list[str]:
    """What the turn's browser calls typed, picked or gave a run, from the
    tool_use blocks of the pod's ``turn_history`` rows. Steps a run took
    itself are not in the rows: only its inputs are."""
    values: list[str] = []
    for row in rows if isinstance(rows, list) else []:
        content = row.get("content") if isinstance(row, dict) and row.get("role") == "assistant" else None
        for block in content if isinstance(content, list) else []:
            if not isinstance(block, dict) or block.get("type") != "tool_use" or block.get("name") != "browser":
                continue
            call = block.get("input")
            if not isinstance(call, dict):
                continue
            values.append(_step_value(_call_step(call)))
            inputs = call.get("inputs")
            if isinstance(inputs, dict):
                values += [str(v) for v in inputs.values() if v is not None]
    return values


def _call_step(call: dict) -> dict:
    """The step a browser call takes: ``act`` with its ``step``, or a step
    action with its fields at the top level or in ``step``, as anton reads it."""
    nested = call.get("step") if isinstance(call.get("step"), dict) else {}
    if call.get("action") == "act":
        return nested
    fields = {key: value for key, value in call.items() if key not in ("action", "step")}
    return {**fields, **nested, "action": call.get("action")}


def _step_value(step: dict) -> str:
    """The value the pod's step log keeps for one step, as anton builds it."""
    if step.get("action") == "type":
        return str(step.get("text", ""))
    if step.get("action") == "select":
        picked = step.get("value", step.get("values"))
        return ", ".join(str(v) for v in (picked if isinstance(picked, list) else [picked]) if v is not None)
    return ""


def store_turn_site_lessons(
    session: ScopedSession, *, conv_id: UUID, entries: object, user_texts: list[str], typed: list[str],
) -> int:
    """Check and store one cloud turn's site lessons for the turn's person,
    never for a comparison side. The caller stores them only for a turn that
    sent the field with ``write`` true, so with "Learn from sites" on."""
    scope = session.scope
    if not scope.user_id:
        logger.info("site lessons not stored: no user", extra={"event": "turn_site_lessons_off"})
        return 0
    project = ConversationService(session).get_conversation(conv_id).project
    if is_comparison_sandbox(getattr(project, "name", None)):
        logger.info("site lessons not stored: comparison side", extra={"event": "turn_site_lessons_off"})
        return 0
    return apply_turn_site_lessons(site_lessons_folder(scope), entries, user_texts, typed)
