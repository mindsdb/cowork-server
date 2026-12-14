"""The shared page (doc.html) in a doc's theme: its palettes, colours, font, width and tab position."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from cowork.docs.highlight import code_css
from cowork.docs.model import SCHEMA, normalize_doc
from cowork.docs.render import FONT_CSS, PAGE_CSS, PAGE_PALETTES, PAGE_TOKEN_MIX, doc_html, theme_css

from tests.test_docs_page_typography import _parse

# PAGE_CSS's palettes as they were written by hand before PAGE_PALETTES
# generated them: the generated text must stay exactly this.
_PALETTES_AS_WRITTEN = """:root{color-scheme:light dark;--bg:#fafafa;--surface:#fff;--surface-2:#f4f4f4;--line:#e4e4e1;--ink:#0e0f10;--ink-2:#3a3d40;
--ink-3:#6b6f73;--accent:#1f9cb0;--accent-ink:#115562;
--gray-bg:#eeeff0;--gray:#4a4f55;--blue-bg:#e3eefb;--blue:#1c5296;--green-bg:#e1f3e6;--green:#1c6236;
--yellow-bg:#fbf0d5;--yellow:#6e5010;--red-bg:#fbe5e2;--red:#922b20;--purple-bg:#eee7fa;--purple:#553789;
--ink-4:#9b9fa3;--accent-glow:rgba(31,156,176,.3);--hover:color-mix(in srgb,var(--ink) 7%,transparent);
--press:color-mix(in srgb,var(--ink) 11%,transparent);--ease:cubic-bezier(.22,1,.36,1)}
@media (prefers-color-scheme:dark){:root{--bg:#0f1113;--surface:#16191c;--surface-2:#1d2125;--line:#2a2f34;--ink:#f2f4f5;
--ink-2:#c9cdd2;--ink-3:#8f969d;--accent:#22d3ee;--accent-ink:#7fe3f3;
--gray-bg:#2c2f33;--gray:#c9cdd2;--blue-bg:#18304d;--blue:#a9cbf5;--green-bg:#173826;--green:#9fdcb2;
--yellow-bg:#3b3014;--yellow:#f0d08a;--red-bg:#45201c;--red:#f4ada4;--purple-bg:#2e2346;--purple:#cdb8f3;
--ink-4:#6f777f;--accent-glow:rgba(34,211,238,.45);--hover:color-mix(in srgb,var(--ink) 8%,transparent);
--press:color-mix(in srgb,var(--ink) 12%,transparent)}}
"""


def test_the_generated_palettes_are_the_text_page_css_always_had():
    assert PAGE_CSS.startswith(FONT_CSS + "\n" + _PALETTES_AS_WRITTEN + "*{box-sizing:border-box}\n")


def test_both_palettes_name_the_same_tokens_in_the_same_order():
    assert list(PAGE_PALETTES["light"]) == list(PAGE_PALETTES["dark"])
    assert dict(_parse(PAGE_CSS)[":root"]).items() >= PAGE_PALETTES["light"].items()
    assert dict(_parse(PAGE_CSS)["@media (prefers-color-scheme:dark) :root"]).items() >= PAGE_PALETTES["dark"].items()



# ---------------------------------------------------------------- a doc's theme

_TOKENS = json.loads((Path(__file__).parent / "fixtures" / "doc_themes" / "doc_themes.json").read_bytes())["tokens"]
_CODE = json.loads((Path(__file__).parent / "fixtures" / "docs_code_highlight" / "contract.json").read_bytes())

DEFAULT = {"name": "Default", "font": "inter", "text": None, "background": None, "pageWidth": 760, "tabs": "left"}
LIGHT = {"name": "Light", "font": "inter", "text": "#1f2328", "background": "#ffffff", "pageWidth": 760, "tabs": "left"}
DARK = {"name": "Dark", "font": "inter", "text": "#e6e6e6", "background": "#1e1f22", "pageWidth": 760, "tabs": "left"}


def _page(theme=None, *, tabs=2) -> str:
    raw = {"schema": SCHEMA, "title": "T", "rev": 1,
           "tabs": [{"id": f"t_{n}", "title": f"Tab {n}", "blocks": [{"type": "paragraph", "text": "Body"}]}
                    for n in range(1, tabs + 1)]}
    if theme is not None:
        raw["theme"] = theme
    return doc_html(normalize_doc(raw))


def _theme_rules(page: str) -> dict[str, list[tuple[str, str]]]:
    styles = re.findall(r"<style>(.*?)</style>", page, flags=re.S)
    assert styles[0] == PAGE_CSS
    return _parse(styles[1]) if len(styles) > 1 else {}


def test_the_page_tokens_are_the_fixtures():
    expected = {page: _TOKENS["mix"][token] for token, pages in _TOKENS["page"].items() for page in pages}
    assert PAGE_TOKEN_MIX == expected


def test_a_doc_without_a_theme_gets_the_page_it_always_had():
    page = _page()
    assert page.count("<style>") == 1
    assert theme_css(None) == ""
    assert "<body class='tabbed'>" in page


def test_the_default_theme_sets_no_colours_and_keeps_following_the_reader():
    rules = _theme_rules(_page(DEFAULT))
    assert not any(selector.startswith("@media screen") for selector in rules)
    assert ("max-width", "760px") in rules[".page"]


@pytest.mark.parametrize("theme, scheme", [(DARK, "dark"), (LIGHT, "light")])
def test_a_theme_with_colours_sets_its_schemes_palette_and_its_own_tokens_on_screen(theme, scheme):
    rules = _theme_rules(_page(theme))
    root = dict(rules["@media screen :root"])
    assert root["color-scheme"] == scheme
    for name, value in PAGE_PALETTES[scheme].items():
        if name not in PAGE_TOKEN_MIX:
            assert root[name] == value, name
    text, background = theme["text"], theme["background"]
    assert root["--bg"] == root["--surface"] == background
    assert root["--ink"] == text
    assert root["--surface-2"] == f"color-mix(in srgb,{text} 4%,{background})"
    assert root["--line"] == f"color-mix(in srgb,{text} 12%,{background})"
    assert root["--ink-3"] == f"color-mix(in srgb,{text} 62%,{background})"
    assert ":root" not in rules and not any(s.startswith("@media print") for s in rules)


@pytest.mark.parametrize("theme, scheme", [(DARK, "dark"), (LIGHT, "light")])
def test_a_theme_with_colours_colours_code_with_its_schemes_palette(theme, scheme):
    rules = _theme_rules(_page(theme))
    assert code_css(scheme) in theme_css(theme)
    for cls, value in _CODE["colors"][scheme].items():
        prop = "background" if cls.endswith("-bg") else "color"
        decls = [(n, re.sub(r"\s+", "", v)) for n, v in rules["@media screen .hljs-" + cls.removesuffix("-bg")]]
        assert (prop, re.sub(r"\s+", "", value)) in decls, cls


@pytest.mark.parametrize("width, css", [(0, "100%"), (1000, "1000px"), (640, "640px")])
def test_the_page_width(width, css):
    assert ("max-width", css) in _theme_rules(_page({**DARK, "pageWidth": width}))[".page"]


@pytest.mark.parametrize("font, first", [("inter", "Inter"), ("sans", "system-ui"), ("mono", '"JetBrains Mono"')])
def test_the_font(font, first):
    family = dict(_theme_rules(_page({**DARK, "font": font}))["body"])["font-family"]
    assert family.split(",")[0] == first


def test_tabs_on_the_right_move_the_rail_and_mirror_its_icons():
    page = _page({**DARK, "tabs": "right"})
    rules = _theme_rules(page)
    assert "<body class='tabbed tabs-right'><nav class='doc-tabs'" in page
    assert ("flex-direction", "row-reverse") in rules["@media screen body.tabbed.tabs-right"]
    assert ("border-left", "1px solid var(--line)") in rules["@media screen .tabs-right .doc-tabs"]
    assert ("transform", "translateX(12px) scale(.985)") in rules["@media screen .tabs-hidden .tabs-right .doc-tabs"]
    assert ("right", "12px") in rules["@media screen .tabs-right .doc-tabs__show"]
    assert "M15 3v18" in page and "M9 3v18" not in page


def test_tabs_on_top_show_the_strip_at_every_width_and_never_the_show_button():
    page = _page({**DARK, "tabs": "top"})
    rules = _theme_rules(page)
    assert "<body class='tabbed tabs-top'>" in page
    assert ("display", "none") in rules["@media screen .js body.tabs-top .doc-tabs__show"]
    assert ("display", "none") in rules["@media screen body.tabs-top .doc-tabs"]
    assert ("display", "flex") in rules["@media screen body.tabs-top .doc-tabstrip"]


def test_a_doc_of_one_tab_takes_the_theme_but_no_tab_classes():
    page = _page({**DARK, "tabs": "right"}, tabs=1)
    assert "<body>" in page and "tabs-right'" not in page
    assert "@media screen{:root{color-scheme:dark;" in page
