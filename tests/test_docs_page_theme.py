"""The shared page (doc.html) in a doc's theme: its palettes, colours, font, width and tab position."""
from __future__ import annotations

from cowork.docs.render import FONT_CSS, PAGE_CSS, PAGE_PALETTES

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
