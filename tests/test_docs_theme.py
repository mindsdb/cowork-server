"""A doc's appearance theme: the validator, and the values the editor shares.

``fixtures/doc_themes/doc_themes.json`` pins what the editor (cowork,
docTheme.js) and this server agree on. See the fixture's README.
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import pytest

from cowork.docs.model import SCHEMA, normalize_doc
from cowork.docs.service import apply, create_doc
from cowork.docs.store import load_doc, mutate_doc
from cowork.docs.theme import (
    BUILTIN_THEMES,
    FONTS,
    FULL_PAGE_WIDTH,
    MAX_PAGE_WIDTH,
    MAX_SAVED_THEMES,
    MAX_THEME_NAME,
    MIN_PAGE_WIDTH,
    RESERVED_THEME_NAME_KEYS,
    TAB_POSITIONS,
    ThemeError,
    theme_name_key,
    theme_scheme,
    validate_theme,
)

_FIXTURE_BYTES = (Path(__file__).parent / "fixtures" / "doc_themes" / "doc_themes.json").read_bytes()
# The same digest is pinned in cowork's docTheme.test.js.
_FIXTURE_SHA256 = "1a11eb159975f4a3f0f6b28208213f72dcea4be805413ab264669d44d179171f"
FIXTURE = json.loads(_FIXTURE_BYTES)

DARK = {"name": "Dark", "font": "inter", "text": "#e6e6e6", "background": "#1e1f22", "pageWidth": 760, "tabs": "left"}


def test_the_fixture_is_the_copy_cowork_pins():
    assert hashlib.sha256(_FIXTURE_BYTES).hexdigest() == _FIXTURE_SHA256


def test_the_built_in_themes_and_limits_are_the_fixtures():
    assert list(BUILTIN_THEMES) == FIXTURE["builtins"]
    assert list(FONTS) == FIXTURE["fonts"]
    assert list(TAB_POSITIONS) == FIXTURE["tabs"]
    assert (MIN_PAGE_WIDTH, MAX_PAGE_WIDTH, FULL_PAGE_WIDTH) == (
        FIXTURE["pageWidth"]["min"], FIXTURE["pageWidth"]["max"], FIXTURE["pageWidth"]["full"])
    assert MAX_THEME_NAME == FIXTURE["name"]["maxLength"]
    assert RESERVED_THEME_NAME_KEYS == {theme_name_key(n) for n in FIXTURE["name"]["reserved"]}
    assert MAX_SAVED_THEMES == FIXTURE["savedThemesLimit"]


def test_every_built_in_theme_and_width_preset_is_valid():
    for theme in FIXTURE["builtins"]:
        assert validate_theme(theme) == theme
    for width in FIXTURE["widthPresets"].values():
        assert validate_theme({**DARK, "pageWidth": width})["pageWidth"] == width


@pytest.mark.parametrize("name, key", FIXTURE["nameKey"]["cases"])
def test_names_compare_by_the_shared_key(name, key):
    assert theme_name_key(name) == key


@pytest.mark.parametrize("case", FIXTURE["scheme"]["cases"])
def test_the_scheme_follows_the_lighter_colour(case):
    assert theme_scheme({**DARK, "text": case["text"], "background": case["background"]}) == case["scheme"]


def test_a_theme_is_rebuilt_from_its_known_keys_with_lowercase_colours():
    raw = {**DARK, "text": "#E6E6E6", "background": "#1E1F22", "extra": "x", "name": "  Night\x07 shift\n "}
    assert validate_theme(raw) == {**DARK, "name": "Night shift"}


def test_full_width_is_zero():
    assert validate_theme({**DARK, "pageWidth": 0})["pageWidth"] == 0


@pytest.mark.parametrize("field, value", [
    ("name", ""),
    ("name", "   "),
    ("name", "\x00\x1f"),
    ("name", "x" * 41),
    ("name", 7),
    ("font", "serif"),
    ("font", None),
    ("tabs", "bottom"),
    ("text", "#fff"),
    ("text", "e6e6e6"),
    ("text", "#e6e6e6\n"),
    ("text", "red"),
    ("background", "#1e1f2"),
    ("pageWidth", 479),
    ("pageWidth", 1601),
    ("pageWidth", 760.0),
    ("pageWidth", "760"),
    ("pageWidth", True),
])
def test_each_invalid_field_is_refused(field, value):
    with pytest.raises(ThemeError):
        validate_theme({**DARK, field: value})


def test_one_colour_set_and_one_following_the_app_is_refused():
    with pytest.raises(ThemeError, match="both"):
        validate_theme({**DARK, "background": None})
    with pytest.raises(ThemeError, match="both"):
        validate_theme({**DARK, "text": None})


def test_a_missing_key_or_a_theme_that_is_not_an_object_is_refused():
    with pytest.raises(ThemeError, match="pageWidth"):
        validate_theme({k: v for k, v in DARK.items() if k != "pageWidth"})
    for raw in (None, [], "Dark"):
        with pytest.raises(ThemeError):
            validate_theme(raw)


def test_a_name_of_forty_characters_is_kept():
    assert validate_theme({**DARK, "name": "x" * 40})["name"] == "x" * 40


# ---------------------------------------------------------------- kept through load and save


def _raw(**extra):
    return {"schema": SCHEMA, "title": "T", "rev": 1, "tabs": [{"id": "t_1", "title": "T", "blocks": []}], **extra}


def test_a_loaded_doc_keeps_its_valid_theme_lowercased():
    doc = normalize_doc(_raw(theme={**DARK, "text": "#E6E6E6"}))
    assert doc["theme"] == DARK


def test_a_doc_without_a_theme_or_with_a_null_one_has_no_theme_key():
    assert "theme" not in normalize_doc(_raw())
    assert "theme" not in normalize_doc(_raw(theme=None))


def test_an_invalid_stored_theme_is_dropped_and_the_doc_still_opens(caplog):
    with caplog.at_level(logging.DEBUG, logger="cowork.docs.model"):
        doc = normalize_doc(_raw(theme={**DARK, "background": None}))
    assert "theme" not in doc
    assert [r.levelno for r in caplog.records if "invalid theme" in r.getMessage()] == [logging.DEBUG]


def test_a_theme_survives_load_write_load(tmp_path):
    folder = create_doc(tmp_path, title="Plan", markdown="Lead.", by="user").folder
    mutate_doc(folder, lambda doc: ({**doc, "theme": DARK}, None), by="user")
    assert load_doc(folder)["theme"] == DARK
    lead = load_doc(folder)["tabs"][0]["blocks"][0]
    apply(folder, [{"op": "update", "id": lead["id"], "set": {"text": "Edited."}}], by="user")
    assert load_doc(folder)["theme"] == DARK
