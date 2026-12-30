"""Site lessons a cloud turn sends back are checked again before they are stored."""

from __future__ import annotations

import hashlib
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from anton.core.browser.lesson_store import MAX_PITFALLS, Lesson, SiteLessons, parse, render

from cowork.services import site_lessons as service
from cowork.services.site_lessons import MAX_ENTRIES, MAX_TEXT_BYTES, apply_turn_site_lessons

SITE = "shop.example"
_DAY = date(2026, 12, 1)


def _lesson(text: str, **meta) -> Lesson:
    return Lesson(text=text, created=_DAY, last_success=_DAY, **meta)


def _file(*, pitfalls=(), paths=(), templates=(), site=SITE) -> str:
    return render(SiteLessons(
        site=site, pitfalls=[_lesson(t) for t in pitfalls], paths=list(paths), templates=list(templates),
    ))


def _hash(text: str | None) -> str | None:
    return None if text is None else hashlib.sha256(text.encode()).hexdigest()


def _stored(folder: Path) -> SiteLessons:
    return parse(SITE, (folder / f"{SITE}.md").read_text(encoding="utf-8"))


def _reached(*sites: str) -> service.TurnSteps:
    return service.TurnSteps(visited=[f"https://{site}/" for site in sites])


def _apply(folder: Path, text: str, *, base: str | None = None, user_texts=(), typed=(), visited=(), opened=()) -> int:
    visited = [f"https://{SITE}/", *visited]
    steps = service.TurnSteps(typed=list(typed), visited=visited, opened=list(opened))
    return apply_turn_site_lessons(folder, [{"site": SITE, "text": text, "base": base}], list(user_texts), steps)


def test_a_clean_file_is_stored(tmp_path):
    text = _file(pitfalls=["The search box needs a click before typing"])
    assert _apply(tmp_path, text) == 1
    assert [p.text for p in _stored(tmp_path).pitfalls] == ["The search box needs a click before typing"]


def test_a_new_line_with_an_email_is_dropped(tmp_path):
    _apply(tmp_path, _file(pitfalls=["Sign in as ann@example.com first", "Close the cookie banner first"]))
    assert [p.text for p in _stored(tmp_path).pitfalls] == ["Close the cookie banner first"]


def test_a_new_line_with_a_user_value_is_dropped(tmp_path):
    text = _file(pitfalls=["Filter by Lisbon in the sidebar", "Close the cookie banner first"])
    _apply(tmp_path, text, user_texts=["Find a hotel in Lisbon for two"])
    assert [p.text for p in _stored(tmp_path).pitfalls] == ["Close the cookie banner first"]


def test_a_new_line_with_a_typed_value_is_dropped(tmp_path):
    text = _file(pitfalls=["Type pestana palace in the search box", "Close the cookie banner first"])
    _apply(tmp_path, text, typed=["pestana palace"])
    assert [p.text for p in _stored(tmp_path).pitfalls] == ["Close the cookie banner first"]


def test_a_stored_line_that_holds_this_turns_value_is_kept(tmp_path):
    current = _file(pitfalls=["Filter by Lisbon in the sidebar"])
    (tmp_path / f"{SITE}.md").write_text(current, encoding="utf-8")
    text = _file(pitfalls=["Filter by Lisbon in the sidebar", "Close the cookie banner first"])
    assert _apply(tmp_path, text, base=_hash(current), user_texts=["Find a hotel in Lisbon"]) == 1
    assert [p.text for p in _stored(tmp_path).pitfalls] == ["Filter by Lisbon in the sidebar", "Close the cookie banner first"]


def test_a_stored_line_gets_no_new_goal_with_a_user_value(tmp_path):
    path = _lesson("Search, then open the first result", goal="find a hotel")
    current = _file(paths=[path])
    (tmp_path / f"{SITE}.md").write_text(current, encoding="utf-8")
    changed = _lesson("Search, then open the first result", goal="find a hotel in Lisbon")
    _apply(tmp_path, _file(paths=[changed]), base=_hash(current), user_texts=["Find a hotel in Lisbon"])
    assert _stored(tmp_path).paths == []


def test_a_new_place_with_a_user_word_is_cleared(tmp_path):
    pitfall = _lesson("The list loads late", place="/hotels link:ann lee")
    _apply(tmp_path, render(SiteLessons(SITE, pitfalls=[pitfall])), user_texts=["book for ann lee"])
    [kept] = _stored(tmp_path).pitfalls
    assert kept.text == "The list loads late" and kept.place == ""


def test_a_new_template_with_the_users_city_is_dropped(tmp_path):
    in_path = _lesson("https://shop.example/hotels/lisbon?q={query}", goal="hotel search")
    in_query = _lesson("https://shop.example/stays?city=porto&q={query}", goal="stay search")
    ok = _lesson("https://shop.example/search?q={query}", goal="product search")
    _apply(tmp_path, _file(templates=[in_path, in_query, ok]), user_texts=["hotels in Lisbon please, or porto"])
    assert [t.text for t in _stored(tmp_path).templates] == ["https://shop.example/search?q={query}"]


def test_a_template_on_another_site_is_dropped(tmp_path):
    other = _lesson("https://other.example/search?q={query}", goal="search")
    assert _apply(tmp_path, _file(templates=[other], pitfalls=["Close the cookie banner first"])) == 1
    assert _stored(tmp_path).templates == []


def test_a_bad_site_key_is_refused(tmp_path):
    for site in ("../etc", "Shop.Example", "", 5):
        assert apply_turn_site_lessons(tmp_path, [{"site": site, "text": "x", "base": None}], [], _reached(SITE)) == 0
    assert list(tmp_path.iterdir()) == []


def test_a_wrong_header_is_rewritten(tmp_path):
    text = _file(pitfalls=["Close the cookie banner first"], site="evil.example")
    assert _apply(tmp_path, text) == 1
    assert (tmp_path / f"{SITE}.md").read_text(encoding="utf-8").startswith(f"# Site lessons: {SITE}\n")


def test_a_stale_base_is_dropped(tmp_path):
    current = _file(pitfalls=["Close the cookie banner first"])
    (tmp_path / f"{SITE}.md").write_text(current, encoding="utf-8")
    assert _apply(tmp_path, _file(pitfalls=["Scroll to load more"]), base=_hash("older text")) == 0
    assert _apply(tmp_path, _file(pitfalls=["Scroll to load more"]), base=None) == 0
    assert (tmp_path / f"{SITE}.md").read_text(encoding="utf-8") == current


def test_a_base_for_a_file_that_is_gone_is_dropped(tmp_path):
    assert _apply(tmp_path, _file(pitfalls=["Scroll to load more"]), base=_hash("old")) == 0
    assert list(tmp_path.iterdir()) == []


def test_caps_hold(tmp_path):
    many = [f"Pitfall number {word}" for word in ("one two three four five six seven eight nine ten eleven twelve").split()]
    _apply(tmp_path, _file(pitfalls=many))
    assert len(_stored(tmp_path).pitfalls) == MAX_PITFALLS


def test_entries_after_the_tenth_are_dropped(tmp_path):
    sites = [f"site{i}.example" for i in range(MAX_ENTRIES + 2)]
    entries = [{"site": s, "text": _file(site=s, pitfalls=["Close the cookie banner first"]), "base": None} for s in sites]
    assert apply_turn_site_lessons(tmp_path, entries, [], _reached(*sites)) == MAX_ENTRIES
    assert sorted(p.name for p in tmp_path.glob("*.md")) == sorted(f"{s}.md" for s in sites[:MAX_ENTRIES])


def test_bad_entry_types_are_dropped(tmp_path):
    good = {"site": SITE, "text": _file(pitfalls=["Close the cookie banner first"]), "base": None}
    entries = [
        "not a dict",
        {"site": SITE, "text": 5, "base": None},
        {"site": SITE, "text": "x", "base": 5},
        {"site": SITE, "text": "x" * (MAX_TEXT_BYTES + 1), "base": None},
        good,
    ]
    assert apply_turn_site_lessons(tmp_path, entries, [], _reached(SITE)) == 1
    assert apply_turn_site_lessons(tmp_path, "not a list", [], _reached(SITE)) == 0


def test_a_site_the_turn_never_reached_gets_no_lessons(tmp_path):
    entries = [
        {"site": SITE, "text": _file(pitfalls=["Close the cookie banner first"]), "base": None},
        {"site": "bank.example", "text": _file(site="bank.example", pitfalls=["Close the cookie banner first"]), "base": None},
    ]
    assert apply_turn_site_lessons(tmp_path, entries, [], _reached(SITE)) == 1
    assert [p.name for p in tmp_path.glob("*.md")] == [f"{SITE}.md"]


def test_an_unchanged_file_is_not_written_again(tmp_path):
    current = _file(pitfalls=["Close the cookie banner first"])
    (tmp_path / f"{SITE}.md").write_text(current, encoding="utf-8")
    assert _apply(tmp_path, current, base=_hash(current)) == 0


# ── the turn's field, the values and the gates ───────────────────────────────

class _Session:
    def __init__(self, user_id="user-1") -> None:
        self.scope = SimpleNamespace(user_id=user_id)


@pytest.fixture()
def lessons_folder(monkeypatch, tmp_path):
    monkeypatch.setattr(service, "site_lessons_folder", lambda scope: tmp_path / "lessons")
    return tmp_path / "lessons"


def test_the_field_needs_a_user(lessons_folder):
    assert service.turn_site_lessons_block(_Session(user_id=None).scope, comparison=False) is None
    assert not lessons_folder.exists()


def test_the_field_makes_the_folder_and_a_comparison_side_may_not_write(lessons_folder):
    assert service.turn_site_lessons_block(_Session().scope, comparison=False) == {"write": True}
    assert lessons_folder.is_dir()
    assert service.turn_site_lessons_block(_Session().scope, comparison=True) == {"write": False}


def _with_project(monkeypatch, name):
    project = SimpleNamespace(name=name)

    class _Conversations:
        def __init__(self, session):
            pass

        def get_conversation(self, conv_id):
            return SimpleNamespace(project=project)

    monkeypatch.setattr(service, "ConversationService", _Conversations)


def _store(text=None):
    entries = [{"site": SITE, "text": text or _file(pitfalls=["Close the cookie banner first"]), "base": None}]
    return service.store_turn_site_lessons(
        _Session(), conv_id=uuid4(), entries=entries, user_texts=[], steps=_reached(SITE),
    )


def test_lessons_are_stored_for_the_turns_person(lessons_folder, monkeypatch):
    _with_project(monkeypatch, "acme")
    assert _store() == 1
    assert (lessons_folder / f"{SITE}.md").is_file()


def test_nothing_is_stored_for_a_comparison_side(lessons_folder, monkeypatch):
    _with_project(monkeypatch, "_comparison-abc")
    assert _store() == 0
    assert not lessons_folder.exists()


def test_turn_steps_come_from_the_browser_calls_and_their_pages():
    rows = [
        {"role": "assistant", "content": [
            {"type": "text", "text": "Typing"},
            {"type": "tool_use", "id": "a", "name": "browser", "input": {"action": "act", "step": {"action": "type", "text": "Ann Lee"}}},
            {"type": "tool_use", "id": "b", "name": "browser", "input": {"action": "act", "step": {"action": "select", "value": ["2", "3"]}}},
            {"type": "tool_use", "id": "c", "name": "browser", "input": {"action": "run", "url": "https://fly.example/?from=BER", "inputs": {"city": "Porto", "n": 4}}},
            {"type": "tool_use", "id": "d", "name": "browser", "input": {"action": "type", "element": 3, "text": "Bob Ray"}},
            {"type": "tool_use", "id": "e", "name": "browser", "input": {"action": "type", "step": {"element": 3, "text": "Cy Doe"}}},
            {"type": "tool_use", "id": "f", "name": "scratchpad", "input": {"step": {"action": "type", "text": "not a browser"}}},
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "c", "content": "URL: https://fly.example/BER-PAR/2027-03-12\nTitle: Fares"},
            {"type": "tool_result", "tool_use_id": "f", "content": "URL: https://other.example/X1"},
            {"type": "tool_result", "tool_use_id": "d", "content": [{"type": "text", "text": "URL: https://fly.example/seat\nok"}]},
        ]},
        "not a row",
    ]
    steps = service.turn_steps(rows)
    assert [v for v in steps.typed if v] == ["Ann Lee", "2, 3", "Porto", "4", "Bob Ray", "Cy Doe"]
    assert steps.opened == ["https://fly.example/?from=BER"]
    assert steps.visited == ["https://fly.example/BER-PAR/2027-03-12", "https://fly.example/seat"]
    assert service.turn_steps(None) == service.TurnSteps()
    odd = [{"role": "assistant", "content": [
        {"type": "tool_use", "id": "x", "name": "browser", "input": {"action": "open", "url": ["a"], "step": {"url": {"b": 1}}}},
    ]}]
    assert service.turn_steps(odd).opened == []


def test_a_new_line_with_a_code_from_a_page_address_is_dropped(tmp_path):
    text = _file(pitfalls=["The BER-PAR fare row needs a second click", "Close the cookie banner first"])
    _apply(tmp_path, text, user_texts=["flights Berlin to Paris"], visited=["https://fly.example/BER-PAR/2027-03-12"])
    assert [p.text for p in _stored(tmp_path).pitfalls] == ["Close the cookie banner first"]


def test_a_new_template_with_a_value_the_agent_opened_is_dropped(tmp_path):
    opened = _lesson("https://shop.example/search?q={query}&brand=acmeco", goal="brand search")
    ok = _lesson("https://shop.example/search?q={query}", goal="product search")
    _apply(tmp_path, _file(templates=[opened, ok]), opened=["https://shop.example/search?q=lamp&brand=acmeco"])
    assert [t.text for t in _stored(tmp_path).templates] == ["https://shop.example/search?q={query}"]


def test_the_user_texts_are_the_history_and_the_input():
    history = [{"role": "user", "content": "find a hotel"}, {"role": "assistant", "content": "Which city?"}]
    assert service.turn_user_texts(history, "Lisbon") == ["find a hotel", "Lisbon"]


def test_a_message_added_mid_turn_counts_as_the_users_words(tmp_path):
    texts = service.turn_user_texts([], "find a flight to Rome", ["only Lufthansa please"])
    assert texts == ["find a flight to Rome", "only Lufthansa please"]
    text = _file(pitfalls=["Lufthansa fares hide under the Partner tab", "Close the cookie banner first"])
    _apply(tmp_path, text, user_texts=texts)
    assert [p.text for p in _stored(tmp_path).pitfalls] == ["Close the cookie banner first"]


def test_a_compacted_summary_counts_only_its_goal_as_the_users_words(tmp_path):
    from anton.core.session import _COMPACTED_MARKER

    summary = (
        f"{_COMPACTED_MARKER}\n## Goal\nFind a cheap hotel.\n"
        "## Completed\n- Opened www.booking.com and used the Search box; the Filters panel was slow."
    )
    texts = service.turn_user_texts([{"role": "user", "content": summary}], "next please")
    pitfall = "The Filters panel takes a few seconds to load after Search"
    site = "www.booking.com"
    entry = {"site": site, "text": _file(pitfalls=[pitfall], site=site), "base": None}
    assert apply_turn_site_lessons(tmp_path, [entry], texts, _reached(site)) == 1
    stored = parse(site, (tmp_path / f"{site}.md").read_text(encoding="utf-8"))
    assert [p.text for p in stored.pitfalls] == [pitfall]


def test_no_file_is_made_for_a_site_with_nothing_kept(tmp_path):
    assert _apply(tmp_path, _file(pitfalls=["Sign in as ann@example.com first"])) == 0
    assert list(tmp_path.glob("*.md")) == []
