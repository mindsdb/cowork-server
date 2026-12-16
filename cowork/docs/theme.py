"""A doc's appearance: the ``theme`` object a doc may carry, and its one validator.

A theme names a font, a text and a background colour, a page width and where
the tabs sit. Its values end up in CSS (``render.doc_html`` and the editor), so
``validate_theme`` rebuilds the object from the known keys and accepts nothing
else. tests/fixtures/doc_themes/doc_themes.json pins the values the editor
shares with this module.

A leaf module: ``model.normalize_doc`` validates a stored theme through it.
"""

from __future__ import annotations

import re
from typing import Any

FONTS = ("inter", "nunito", "sans", "mono")
TAB_POSITIONS = ("left", "right", "top")
THEME_KEYS = ("name", "font", "text", "background", "pageWidth", "tabs")
MAX_THEME_NAME = 40
MIN_PAGE_WIDTH = 480
MAX_PAGE_WIDTH = 1600
FULL_PAGE_WIDTH = 0
MAX_SAVED_THEMES = 50

BUILTIN_THEMES: tuple[dict[str, Any], ...] = (
    {"name": "Default", "font": "inter", "text": None, "background": None, "pageWidth": 760, "tabs": "left"},
    {"name": "Light", "font": "inter", "text": "#1f2328", "background": "#ffffff", "pageWidth": 760, "tabs": "left"},
    {"name": "Dark", "font": "inter", "text": "#e6e6e6", "background": "#1e1f22", "pageWidth": 760, "tabs": "left"},
)

# fullmatch, not a `$` anchor: `$` also matches before a trailing newline.
_HEX = re.compile(r"#[0-9A-Fa-f]{6}")
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")


class ThemeError(ValueError):
    """A theme the validator refuses; the message names the field and what it takes."""


def theme_name_key(name: str) -> str:
    """A theme name as names are compared: trimmed, and case-folded so that
    "Été" and "ÉTÉ" are one name in every database."""
    return name.strip().casefold()


# What the editor names a doc's theme once it leaves a built-in one. No saved
# theme may take it: the editor finds the saved theme a doc's theme came from by name.
CUSTOM_THEME_NAME = "Custom"
RESERVED_THEME_NAME_KEYS = frozenset(theme_name_key(n) for n in (*(t["name"] for t in BUILTIN_THEMES), CUSTOM_THEME_NAME))


def clean_theme_name(value: Any) -> str:
    if not isinstance(value, str):
        raise ThemeError("name is a string.")
    name = _CONTROL.sub("", value).strip()
    if not 1 <= len(name) <= MAX_THEME_NAME:
        raise ThemeError(f"name is 1 to {MAX_THEME_NAME} characters.")
    return name


def _colour(value: Any, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not _HEX.fullmatch(value):
        raise ThemeError(f"{field} is a colour written #rrggbb, or null.")
    return value.lower()


def _page_width(value: Any) -> int:
    # bool is an int in Python: True would pass as 1.
    if isinstance(value, bool) or not isinstance(value, int) or not (
        value == FULL_PAGE_WIDTH or MIN_PAGE_WIDTH <= value <= MAX_PAGE_WIDTH
    ):
        raise ThemeError(
            f"pageWidth is a whole number of pixels from {MIN_PAGE_WIDTH} to {MAX_PAGE_WIDTH}, "
            f"or {FULL_PAGE_WIDTH} for the full width."
        )
    return value


def validate_theme(raw: Any) -> dict[str, Any]:
    """A new theme built from ``raw``'s known keys, or ThemeError."""
    if not isinstance(raw, dict):
        raise ThemeError("theme is an object.")
    missing = [key for key in THEME_KEYS if key not in raw]
    if missing:
        raise ThemeError(f"theme needs {', '.join(missing)}.")
    if raw["font"] not in FONTS:
        raise ThemeError(f"font is one of {', '.join(FONTS)}.")
    if raw["tabs"] not in TAB_POSITIONS:
        raise ThemeError(f"tabs is one of {', '.join(TAB_POSITIONS)}.")
    text = _colour(raw["text"], "text")
    background = _colour(raw["background"], "background")
    # One colour set and one following the app would put dark text on a dark surface.
    if (text is None) != (background is None):
        raise ThemeError("text and background are both colours, or both null to follow the app.")
    return {
        "name": clean_theme_name(raw["name"]),
        "font": raw["font"],
        "text": text,
        "background": background,
        "pageWidth": _page_width(raw["pageWidth"]),
        "tabs": raw["tabs"],
    }


def _linear(channel: int) -> float:
    c = channel / 255
    return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4


def relative_luminance(colour: str) -> float:
    """WCAG relative luminance of ``#rrggbb``, as the editor's ``relativeLuminance`` computes it."""
    r, g, b = (int(colour[i:i + 2], 16) for i in (1, 3, 5))
    return 0.2126 * _linear(r) + 0.7152 * _linear(g) + 0.0722 * _linear(b)


def theme_scheme(theme: dict[str, Any]) -> str | None:
    """``dark`` when the text is lighter than the background, else ``light``;
    None for a theme that follows the app's colours."""
    if theme.get("text") is None or theme.get("background") is None:
        return None
    return "dark" if relative_luminance(theme["text"]) > relative_luminance(theme["background"]) else "light"


__all__ = [
    "BUILTIN_THEMES",
    "CUSTOM_THEME_NAME",
    "FONTS",
    "FULL_PAGE_WIDTH",
    "MAX_PAGE_WIDTH",
    "MAX_SAVED_THEMES",
    "MAX_THEME_NAME",
    "MIN_PAGE_WIDTH",
    "RESERVED_THEME_NAME_KEYS",
    "TAB_POSITIONS",
    "THEME_KEYS",
    "ThemeError",
    "relative_luminance",
    "theme_name_key",
    "theme_scheme",
    "validate_theme",
]
