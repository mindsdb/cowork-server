"""An organization's branding, read from and written to auth.

auth is the source of truth for the whole org look: the images, the
appearance (colors, font, radius, skin, theme, greeting, sidebar title,
whether members may choose their own look, and the admin's guidelines), the
org's name, the resolved sidebar title and whether the caller may edit it
(``GET /v1/organizations/current/branding/``; ``PATCH
/v1/organizations/current/branding/appearance/``, gated by auth's
``organization.branding.manage``). cowork-server stores none of it. Its
routes (cowork.api.v1.endpoints.org_branding) pass the caller's own
credential through, and this module reads auth's answer, caches it per
caller (CallerTtlCache, at most 60 s; the caller's own write replaces their
entry) and keeps the org's Brand guidelines skill in step with it.

The skill (BRAND_GUIDELINES_SLUG) is a folder generated from auth's data,
marked as managed (META_MANAGED_BY) and rewritten only when its text
changes (sync_brand_skill):

- In hosted org mode it sits in the org's store with a skill_access row
  shared with everyone and always on, so it reaches every turn through the
  skills block (cowork.services.skills.build_turn_skills), and each
  member's own off switch (skill_user_setting) still applies.
- On a local server (the desktop) it is an ordinary skill of the local
  store, recalled on demand: the in-process turn has no always-on path.

It exists only while the org has some branding. SkillService refuses every
normal edit, rename, delete or share of it (BRAND_GUIDELINES_REFUSAL). The
skill links the images at their fixed public URLs, auth's URLs without
``?v=``, so a new logo needs no regeneration.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import re
import time
import uuid
import tempfile
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from anton.core.tools.skill_format import SKILL_FILE

from cowork.common.settings.app_settings import default_minds_auth_host
from cowork.db.scoped import ScopedSession, TenantScope
from cowork.models.skill import META_CREATED_AT, META_DISPLAY_NAME, Skill
from cowork.schemas.org_branding import ALLOWED_STYLES_MAX, is_style_slug
from cowork.services.mindshub_client import (
    MINDSHUB_TTL_OK_S,
    CallerCacheKey,
    CallerTtlCache,
    MindsHubAnswer,
    MindsHubReply,
    get_mindshub_reply,
    send_mindshub,
)
from cowork.services.skill_access import access_row, stage_access, stage_delete
from cowork.services.skill_sharing import SkillAccessRule
from cowork.services.skills import (
    BRAND_GUIDELINES_MANAGER,
    BRAND_GUIDELINES_SLUG,
    META_MANAGED_BY,
    SkillService,
    _skill_from_dir,
)

logger = logging.getLogger(__name__)

AUTH_BRANDING_PATH = "/organizations/current/branding/"
AUTH_APPEARANCE_PATH = "/organizations/current/branding/appearance/"

BRAND_SKILL_DISPLAY_NAME = "Brand guidelines"
# The look the generated skill was last written from: auth's
# appearance.updated_at, so an older answer never writes over it.
META_BRAND_LOOK_UPDATED_AT = "brand_look_updated_at"
# The admin's guidelines that don't fit in SKILL.md go here, beside it, for
# the agent to read on demand.
GUIDELINES_FILE = "guidelines.md"
# What SKILL.md's body may use: under the pod's always-on per-skill cap
# (anton's ALWAYS_ON_SKILL_MAX_CHARS, 6000) with room to spare, so the always
# on section never truncates the generated instructions.
BRAND_SKILL_BODY_BUDGET = 5000

# The skill's access in hosted org mode: everyone in the org, always on,
# owned by nobody.
BRAND_SKILL_RULE = SkillAccessRule(org_allowed=True, always_on=True)

# The sidebar title when auth couldn't be asked.
DEFAULT_SIDEBAR_TITLE = "MindsHub"

# CSS stacks for the app's two font keys. Mono is the app's own stack
# (customTheme.ts MONO_STACK); standard is a system sans stack.
_FONT_STACKS = {
    "standard": "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif",
    "mono": "'JetBrains Mono', ui-monospace, 'SF Mono', Menlo, Consolas, monospace",
}


# ── auth's answer ────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class BrandLook:
    """The org's appearance as auth reports it. Every field may be None
    (stock), except the two auth always resolves."""

    accent: str | None = None
    background_light: str | None = None
    background_dark: str | None = None
    font: str | None = None
    radius: int | None = None
    skin: str | None = None
    default_theme: str | None = None
    greeting: str | None = None
    sidebar_title_mode: str = "company"
    sidebar_title: str | None = None
    members_can_choose: bool = True
    guidelines: str | None = None
    # Advanced (ENG-5738): a style slug of anton's catalog, and the only
    # styles the org's pages may use (empty: all).
    house_style: str | None = None
    allowed_styles: tuple[str, ...] = ()


STOCK_LOOK = BrandLook()


@dataclass(frozen=True)
class AuthBranding:
    """auth's answer for the caller's current org.

    ``answer`` is how auth answered: OK; REFUSED, which here means only what
    auth's 403 says, that the caller has no current org (a personal account,
    or no org at all), or that a local server has no credential to ask with;
    or UNREACHABLE, when nothing is known: no answer, a 5xx, a throttle, and
    a 401 or 404 too, which say nothing about the org (an expired desktop
    session, a route missing).

    ``auth_status`` is auth's HTTP status when auth answered with nothing
    usable (any status but its 403, or a body that isn't auth's branding
    body: not a JSON object with an ``appearance`` object), and
    None otherwise, including when nothing answered. ``declined`` tells a
    4xx among those apart from an outage.

    ``fresh``: read from auth in this request (or answered by the caller's
    own write), not served from the cache. Only a fresh answer may change
    the skill (sync_brand_skill), so a member's cached answer, up to 60 s
    old, never writes over a newer admin save. ``stale``: auth couldn't be
    asked and this is the caller's last answer instead. ``look_updated_at``
    is auth's ``appearance.updated_at``: the skill records it and never
    takes an older look."""

    answer: MindsHubAnswer = MindsHubAnswer.UNREACHABLE
    icon_url: str | None = None
    logo_url: str | None = None
    logo_dark_url: str | None = None
    org_name: str | None = None
    sidebar_title: str | None = DEFAULT_SIDEBAR_TITLE
    can_edit: bool = False
    look: BrandLook = STOCK_LOOK
    look_updated_at: str | None = None
    fresh: bool = False
    stale: bool = False
    auth_status: int | None = None

    @property
    def reachable(self) -> bool:
        """auth answered for the org: its branding, or its 403 (no org). The
        cache's TTL choice, and the view's ``reachable``. A declined read
        isn't reachable."""
        return self.answer in (MindsHubAnswer.OK, MindsHubAnswer.REFUSED)

    @property
    def declined(self) -> bool:
        """auth answered the read with a 4xx other than its 403: a 401, a
        429, or a 404 while auth runs a release without the route. Nothing
        is known about the org, but auth is up, so it isn't an outage."""
        return (
            self.answer is MindsHubAnswer.UNREACHABLE
            and self.auth_status is not None
            and 400 <= self.auth_status < 500
        )

    @property
    def known(self) -> bool:
        """auth answered with the org's branding: enough to generate the skill from."""
        return self.answer is MindsHubAnswer.OK

    @property
    def enabled(self) -> bool:
        """Branding applies: auth answered for an org, or nothing is known
        about the org (``reachable`` false, which the app reads as "keep the
        look you show", never as the stock look)."""
        return self.answer is not MindsHubAnswer.REFUSED


def absolute_auth_url(value: Any) -> str | None:
    """An image URL from auth as one a browser can load, or None.

    auth answers root-relative URLs (``/v1/organizations/{id}/branding/icon?v=…``)
    wherever it has no public origin of its own (PR envs) and doesn't trust
    the request's Host, which a read inside the cluster never offers. Those are
    joined to the public auth origin this deployment is configured with
    (cowork.common.settings.app_settings.default_minds_auth_host, derived
    from ENV or the pod's namespace, never from a request). That is the
    origin a browser reaches, not always the one cowork-server reads auth on
    (mindshub_client.mindshub_v1). An absolute ``https`` URL is kept as it is.
    Anything else is refused: another scheme, a protocol-relative ``//host``,
    a backslash (which browsers read as a slash), whitespace or a control
    character."""
    if not isinstance(value, str):
        return None
    value = value.strip()
    if not value or "\\" in value or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in value):
        return None
    if value.startswith("/"):
        if value.startswith("//"):
            return None
        origin = default_minds_auth_host().rstrip("/")
        parts = urlsplit(origin)
        if parts.scheme != "https" or not parts.netloc or parts.path:
            return None
        return f"{origin}{value}"
    parts = urlsplit(value)
    if parts.scheme != "https" or not parts.netloc:
        return None
    return value


def _text(value: Any) -> str | None:
    return value.strip() or None if isinstance(value, str) else None


def _style_slugs(value: Any) -> tuple[str, ...]:
    """auth's ``allowed_styles``: the well-shaped slugs (is_style_slug), each
    once, in order, at most ALLOWED_STYLES_MAX."""
    if not isinstance(value, list):
        return ()
    return tuple(dict.fromkeys(slug for slug in value if is_style_slug(slug)))[:ALLOWED_STYLES_MAX]


def _look(payload: Any) -> BrandLook:
    if not isinstance(payload, dict):
        return STOCK_LOOK
    radius = payload.get("radius")
    mode = payload.get("sidebar_title_mode")
    members = payload.get("members_can_choose")
    return BrandLook(
        accent=_text(payload.get("accent")),
        background_light=_text(payload.get("background_light")),
        background_dark=_text(payload.get("background_dark")),
        font=_text(payload.get("font")),
        radius=radius if isinstance(radius, int) and not isinstance(radius, bool) else None,
        skin=_text(payload.get("skin")),
        default_theme=_text(payload.get("default_theme")),
        greeting=_text(payload.get("greeting")),
        sidebar_title_mode=mode if mode in ("company", "custom", "none") else "company",
        sidebar_title=_text(payload.get("sidebar_title")),
        members_can_choose=members if isinstance(members, bool) else True,
        guidelines=_text(payload.get("guidelines")),
        house_style=payload.get("house_style") if is_style_slug(payload.get("house_style")) else None,
        allowed_styles=_style_slugs(payload.get("allowed_styles")),
    )


def parse_auth_branding(payload: Any) -> AuthBranding:
    """auth's branding body (GET, or the PATCH that answers the same body)."""
    if not isinstance(payload, dict):
        return AuthBranding()
    sidebar_title = payload.get("sidebar_title")
    return AuthBranding(
        answer=MindsHubAnswer.OK,
        icon_url=absolute_auth_url(payload.get("icon_url")),
        logo_url=absolute_auth_url(payload.get("logo_url")),
        logo_dark_url=absolute_auth_url(payload.get("logo_dark_url")),
        org_name=_text(payload.get("org_name")),
        # auth resolves it; null is the 'none' mode (only the logo).
        sidebar_title=sidebar_title if isinstance(sidebar_title, str) and sidebar_title else None,
        can_edit=payload.get("can_edit") is True,
        look=_look(payload.get("appearance")),
        look_updated_at=_text((payload.get("appearance") or {}).get("updated_at"))
        if isinstance(payload.get("appearance"), dict)
        else None,
    )


# How long a caller's last answer is served while auth can't be asked, so an
# outage or an expired desktop session never flips the app to the stock look.
LAST_GOOD_MAX_AGE_S = 600.0

_branding_cache: CallerTtlCache[AuthBranding] = CallerTtlCache(
    ttl_ok_s=MINDSHUB_TTL_OK_S, keep_s=LAST_GOOD_MAX_AGE_S
)


def _cache_key(*, bearer_token: str, org_id: str, user_id: str) -> CallerCacheKey:
    return CallerCacheKey.for_caller(org_id=org_id, user_id=user_id, bearer_token=bearer_token)


# auth's answer for "not a member of an active organization": the only
# refusal that means no org. Any other is unknown (AuthBranding.answer).
_NO_ORG_STATUS = 403


def _is_branding_body(payload: Any) -> bool:
    """auth's branding body, from the GET or a PATCH that answers it whole:
    a JSON object with its ``appearance`` object, which auth always sends.
    Anything else, ``{}`` included, says nothing about the org."""
    return isinstance(payload, dict) and isinstance(payload.get("appearance"), dict)


async def _read_auth_branding(bearer_token: str) -> AuthBranding:
    reply = await get_mindshub_reply(AUTH_BRANDING_PATH, bearer_token)
    if reply.answer is MindsHubAnswer.OK and _is_branding_body(reply.payload):
        return parse_auth_branding(reply.payload)
    if reply.answer is MindsHubAnswer.REFUSED and reply.status_code == _NO_ORG_STATUS:
        return AuthBranding(answer=MindsHubAnswer.REFUSED)
    if reply.status_code is not None:
        logger.warning(
            "auth's branding read answered nothing usable",
            extra={"event": "org_branding_read_unknown", "status_code": reply.status_code},
        )
    return AuthBranding(auth_status=reply.status_code)


async def fetch_auth_branding(*, bearer_token: str, org_id: str, user_id: str) -> AuthBranding:
    """The caller's current org's branding from auth, read with their own
    credential and cached per caller. No credential is no org. When auth
    can't be asked the caller's last answer (at most LAST_GOOD_MAX_AGE_S
    old) comes back ``stale``, else an UNREACHABLE answer; neither is cached,
    so the next read asks again. Never raises."""
    if not bearer_token:
        return AuthBranding(answer=MindsHubAnswer.REFUSED, fresh=True)
    key = _cache_key(bearer_token=bearer_token, org_id=org_id, user_id=user_id)
    cached = _branding_cache.fresh(key)
    if cached is not None:
        return replace(cached, fresh=False, stale=False)
    value = await _read_auth_branding(bearer_token)
    if value.reachable:
        _branding_cache.put(key, value)
        return replace(value, fresh=True)
    last = _branding_cache.answered_within(key, max_age_s=LAST_GOOD_MAX_AGE_S)
    if last is not None:
        return replace(last, fresh=False, stale=True)
    return value


class AuthAppearanceError(Exception):
    """auth refused or couldn't take an appearance change. ``status_code`` is
    what the route answers; ``detail`` is auth's own message, or ours when
    auth gave none."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


APPEARANCE_UNREACHABLE = "Couldn't reach MindsHub to save the organization's branding. Try again."


def _auth_message(payload: Any) -> str | None:
    """auth's own message from a refusal, picked from the keys auth uses and
    only as text: ``detail`` (or ``message``), else DRF's field errors
    (``{"field": ["message", ...]}``) as "field: message; ...". Nothing else
    of auth's body is passed on."""
    if not isinstance(payload, dict):
        return None
    for key in ("detail", "message"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()[:500]
    errors = [
        f"{field}: {message}"
        for field, messages in payload.items()
        if isinstance(field, str) and field in _AUTH_FIELD_NAMES and isinstance(messages, list)
        for message in messages
        if isinstance(message, str)
    ]
    return "; ".join(errors)[:500] or None


# The fields whose errors auth's 422 may name.
_AUTH_FIELD_NAMES = frozenset(
    {
        "accent", "background_light", "background_dark", "font", "radius", "skin", "default_theme",
        "greeting", "sidebar_title_mode", "sidebar_title", "members_can_choose", "guidelines",
        "house_style", "allowed_styles", "non_field_errors",
    }
)


def _refusal(reply: MindsHubReply) -> AuthAppearanceError:
    message = _auth_message(reply.payload)
    code = reply.status_code or 400
    if code in (400, 422):
        return AuthAppearanceError(422, message or "The organization's branding was refused.")
    if code in (401, 403, 404):
        return AuthAppearanceError(code, message or "You can't change the organization's branding.")
    return AuthAppearanceError(code, message or APPEARANCE_UNREACHABLE)


def style_catalog() -> Any | None:
    """anton's style catalog module (``anton.core.artifacts.styles.catalog``),
    or None on an anton that predates it. Imported when asked, not at module
    load, so this server runs on either."""
    try:
        from anton.core.artifacts.styles import catalog
    except ImportError:
        return None
    return catalog


UNKNOWN_STYLE = "{slug!r} is not a style in the catalog."
HOUSE_STYLE_NOT_ALLOWED = "The house style must be one of the allowed styles."


async def check_style_changes(
    changes: dict[str, Any], *, bearer_token: str, org_id: str, user_id: str
) -> None:
    """Refuse (AuthAppearanceError 422) style changes the catalog doesn't
    know, when the installed anton has one, and a house style outside the
    allowed styles as they will be saved: these ``changes`` over the org's
    current look (fetch_auth_branding). With the current look unknown, only
    the changes themselves are checked; auth keeps the shape."""
    if "house_style" not in changes and "allowed_styles" not in changes:
        return
    catalog = style_catalog()
    if catalog is not None:
        for slug in [changes.get("house_style"), *(changes.get("allowed_styles") or ())]:
            if slug is not None and not catalog.is_slug(slug):
                raise AuthAppearanceError(422, UNKNOWN_STYLE.format(slug=slug))
    current = await fetch_auth_branding(bearer_token=bearer_token, org_id=org_id, user_id=user_id)
    look = current.look if current.known else STOCK_LOOK
    house = changes["house_style"] if "house_style" in changes else look.house_style
    allowed = changes["allowed_styles"] if "allowed_styles" in changes else look.allowed_styles
    if house and allowed and house not in allowed:
        raise AuthAppearanceError(422, HOUSE_STYLE_NOT_ALLOWED)


async def update_auth_appearance(
    *, bearer_token: str, org_id: str, user_id: str, changes: dict[str, Any]
) -> AuthBranding:
    """PATCH ``changes`` to auth's org appearance as the caller, and answer
    the branding after it. The caller's cache entry is replaced, so their own
    next read shows the change. AuthAppearanceError on any other answer:
    auth's 403 and 422 (a 400 too) keep their status and auth's message; no
    answer is a 502. Style changes are checked first (check_style_changes)."""
    await check_style_changes(changes, bearer_token=bearer_token, org_id=org_id, user_id=user_id)
    reply = await send_mindshub("PATCH", AUTH_APPEARANCE_PATH, bearer_token, json_body=changes)
    if reply.answer is MindsHubAnswer.REFUSED or reply.answer is MindsHubAnswer.THROTTLED:
        raise _refusal(reply)
    if reply.answer is not MindsHubAnswer.OK:
        raise AuthAppearanceError(502, APPEARANCE_UNREACHABLE)
    if _is_branding_body(reply.payload):
        value = parse_auth_branding(reply.payload)
    else:
        # A PATCH that answers less than the whole body: read it again.
        value = await _read_auth_branding(bearer_token)
    if not value.reachable:
        raise AuthAppearanceError(502, APPEARANCE_UNREACHABLE)
    _branding_cache.put(_cache_key(bearer_token=bearer_token, org_id=org_id, user_id=user_id), value)
    return replace(value, fresh=True)


def fixed_image_url(url: str | None) -> str | None:
    """Auth's image URL without its ``?v=<hash>``: the fixed public URL that
    always serves the org's current image."""
    if not url:
        return None
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


# ── the Brand guidelines skill ───────────────────────────────────────────────


def _rgb(hex_color: str) -> tuple[int, int, int]:
    n = int(hex_color[1:], 16)
    return (n >> 16) & 255, (n >> 8) & 255, n & 255


def _relative_luminance(hex_color: str) -> float:
    def channel(c: int) -> float:
        s = c / 255
        return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4

    r, g, b = (channel(c) for c in _rgb(hex_color))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_ratio(a: str, b: str) -> float:
    """WCAG contrast ratio of two #rrggbb colors."""
    la, lb = sorted((_relative_luminance(a), _relative_luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def _text_on(color: str) -> str:
    """White or near-black, whichever reads better on ``color``."""
    return max(("#ffffff", "#111111"), key=lambda ink: contrast_ratio(color, ink))


def has_brand_content(branding: AuthBranding) -> bool:
    """Whether the org has anything the skill can teach: an image, a color,
    a font, a radius, a light/dark default or the admin's guidelines. The
    app-only fields (skin, greeting, the sidebar title, members_can_choose)
    alone don't make a skill."""
    if branding.icon_url or branding.logo_url or branding.logo_dark_url:
        return True
    look = branding.look
    return any(
        getattr(look, name) is not None
        for name in ("accent", "background_light", "background_dark", "font", "radius", "default_theme", "guidelines")
    )


def _cut(text: str, limit: int) -> str:
    """``text`` cut to ``limit`` chars at a line boundary."""
    if len(text) <= limit:
        return text
    head = text[:limit]
    cut = head.rfind("\n")
    return (head[:cut] if cut > 0 else head).rstrip()


def render_brand_skill(images: AuthBranding) -> tuple[str, str, str | None]:
    """The skill's description, SKILL.md body and, when the admin's
    guidelines don't fit in the body, the full guidelines for GUIDELINES_FILE."""
    # "Acme's", or "the organization's" with no name; capitalized as a heading.
    owner = f"{images.org_name}'s" if images.org_name else "the organization's"
    owner_title = owner[0].upper() + owner[1:]
    logo = fixed_image_url(images.logo_url)
    logo_dark = fixed_image_url(images.logo_dark_url)
    icon = fixed_image_url(images.icon_url)
    row = images.look
    accent = row.accent
    background_light, background_dark = row.background_light, row.background_dark
    font = row.font
    radius = row.radius
    theme = row.default_theme
    guidelines = row.guidelines

    description = (
        f"{owner_title} brand: logo, colors, type and voice. Apply it to every deck, document, "
        "report, page, dashboard and chart you make."
    )
    lines = [
        f"# {images.org_name} brand guidelines" if images.org_name else "# Brand guidelines",
        "",
        f"Use {owner} brand in everything visual or shareable you make. Plain chat answers don't "
        "need it. The user's explicit instructions in the conversation win over these.",
        "",
        "Pages, apps, dashboards and decks you build with generate_artifact or edit_artifact get "
        f"{owner} brand (colors, type, logo, guidelines and styles) automatically: don't restate "
        "it in their requests. The details below are for files you write yourself: a .pptx, a "
        ".docx, a chart image.",
    ]
    # The org's name is used throughout whatever the sidebar shows; an
    # admin's custom title is only named as the assistant's.
    title = row.sidebar_title if row.sidebar_title_mode == "custom" else None
    if title and title != images.org_name:
        lines += [
            "",
            f"In {owner} workspace the assistant appears as **{title}**: use that name when "
            "branded output refers to the assistant or the workspace.",
        ]

    if logo or logo_dark or icon:
        lines += ["", "## Logo and icon", ""]
        if logo:
            lines.append(f"- Logo (for light backgrounds): {logo}")
        if logo_dark:
            lines.append(f"- Logo for dark backgrounds: {logo_dark}")
        if icon:
            lines.append(f"- Square icon: {icon}")
        lines += [
            "",
            "Download the image from these stable public URLs and embed it in the file. "
            "Never redraw, recolor, stretch, crop or re-type the logo, and never invent one. "
            "Keep clear space around it at least half its height.",
        ]
        if logo and logo_dark:
            lines.append("On a dark background use the dark-background logo.")
        elif logo:
            lines.append("On a dark background, place the logo on a light panel rather than recoloring it.")

    if accent or background_light or background_dark or theme:
        lines += ["", "## Colors", ""]
        if accent:
            lines.append(
                f"- Accent `{accent}`: highlights, links, key numbers, the first "
                f"chart series. Text on it: `{_text_on(accent)}`."
            )
        if background_light and background_light == background_dark:
            lines.append(
                f"- Background `{background_light}`: page and slide background. Text on it: "
                f"`{_text_on(background_light)}`."
            )
        else:
            if background_light:
                lines.append(
                    f"- Light background `{background_light}`: page and slide background in a "
                    f"light look. Text on it: `{_text_on(background_light)}`."
                )
            if background_dark:
                lines.append(
                    f"- Dark background `{background_dark}`: page and slide background in a "
                    f"dark look. Text on it: `{_text_on(background_dark)}`."
                )
        if theme:
            lines.append(f"- Default to a {theme} look unless the user asks otherwise.")
        low_contrast = [
            name
            for name, color in (("light", background_light), ("dark", background_dark))
            if accent and color and contrast_ratio(accent, color) < 3
        ]
        if accent and low_contrast:
            where = (
                "the background"
                if background_light == background_dark or len(low_contrast) == 2
                else f"the {low_contrast[0]} background"
            )
            lines.append(
                f"- The accent is low-contrast on {where}: use it there for fills and large "
                "shapes, not for text or thin lines."
            )

    if font or radius is not None:
        lines += ["", "## Type and shape", ""]
        if font:
            lines.append(f"- Font: `font-family: {_FONT_STACKS.get(font, _FONT_STACKS['standard'])}`.")
        if radius is not None:
            lines.append(f"- Corner radius {radius}px on cards, shapes and image frames.")

    lines += [
        "",
        "## How to apply",
        "",
        "- Decks and documents: logo on the cover or title slide and small in the header or "
        "footer; accent for headings' rules, callouts and highlights.",
        "- Charts: the accent for the first or highlighted series, tints and shades of it and "
        "neutral grays for the rest; no rainbow palettes.",
        "- Contrast: body text at least 4.5:1 against its background, large text and chart marks "
        "at least 3:1. If a brand color fails, darken or lighten it for that use.",
    ]

    body = "\n".join(lines)
    extra: str | None = None
    if guidelines:
        heading = f"\n\n## {owner_title} own guidelines\n\n"
        room = BRAND_SKILL_BODY_BUDGET - len(body) - len(heading)
        if len(guidelines) <= room:
            body += heading + guidelines
        else:
            note = f"\n\n(Continued: read {GUIDELINES_FILE} in this skill's folder for the rest.)"
            body += heading + _cut(guidelines, max(room - len(note), 0)) + note
            extra = guidelines
    return description, body + "\n", extra


@dataclass(frozen=True)
class BrandSkillSync:
    """What sync_brand_skill did: ``present`` whether the skill now exists,
    ``changed`` whether anything was written or removed."""

    present: bool
    changed: bool


def _write_beside_skill(service: SkillService, skill_dir: Path, name: str, text: str) -> None:
    """Write ``name`` in the skill's folder atomically, against a pinned
    descriptor, as SkillService writes SKILL.md: a temporary file, then a
    replace that never follows a link."""
    fd, tmp_name = tempfile.mkstemp(prefix=f".{name}.", suffix=".tmp", dir=skill_dir, text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        service._replace_direct_child(skill_dir, Path(tmp_name).name, name)
    except Exception:
        service._unlink_direct_child(skill_dir, Path(tmp_name).name, ignore_errors=True)
        raise


def _current_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


_SLUG_RE = re.compile(r"^[a-z0-9-]{1,64}$")


@dataclass(frozen=True)
class _BrandSkillPlace:
    """Where the generated skill lives, every part checked (_safe_brand_skill_dir)."""

    service: SkillService
    root: Path
    skill_dir: Path


def _canonical_uuid(value: str | None) -> str | None:
    """``value`` when it is exactly a UUID's canonical form (case aside),
    else None: no braces, no URN, nothing a path could be built from."""
    if not isinstance(value, str):
        return None
    try:
        canonical = str(uuid.UUID(value))
    except (ValueError, AttributeError, TypeError):
        return None
    return canonical if canonical == value.lower() else None


def _safe_brand_skill_dir(scope: TenantScope | None) -> _BrandSkillPlace | None:
    """The generated skill's folder for ``scope``, built only from trusted
    parts, or None (logged) when any part fails. Every write, move and
    delete of the generated skill goes through here.

    - The scope's org (its partition of the store) and person, when set,
      must each be a UUID in canonical form. The store root already refuses
      a partition that would leave it (cowork.db.scoped.storage_segment);
      this checks again where the path is used.
    - The slug is the constant BRAND_GUIDELINES_SLUG, checked against
      ``^[a-z0-9-]{1,64}$``.
    - The root and the folder are resolved (realpath), and the folder must
      be exactly ``<resolved root>/<slug>``: a symlinked folder pointing
      outside the store, or anywhere but there, is refused.
    """
    if scope is not None:
        for what, value in (("org", scope.org_id), ("user", scope.user_id)):
            if value is not None and _canonical_uuid(value) is None:
                logger.warning(
                    "Refusing the Brand guidelines skill's folder: the %s id isn't a UUID",
                    what,
                    extra={"event": "org_branding_skill_path_refused", "reason": f"{what}_id"},
                )
                return None
    if not _SLUG_RE.fullmatch(BRAND_GUIDELINES_SLUG):
        return None
    service = SkillService(scope)
    root = os.path.realpath(service.root)
    expected = os.path.join(root, BRAND_GUIDELINES_SLUG)
    target = os.path.realpath(expected)
    if os.path.commonpath([root, target]) != root or target != expected:
        logger.warning(
            "Refusing the Brand guidelines skill's folder: it resolves outside its store",
            extra={"event": "org_branding_skill_path_refused", "reason": "outside_store"},
        )
        return None
    return _BrandSkillPlace(service=service, root=Path(root), skill_dir=Path(target))


def _generated(skill_dir: Path) -> Skill | None:
    """The generated skill in ``skill_dir``, or None when the folder holds
    none, or holds a skill nobody generated: only META_MANAGED_BY, which
    this module writes, marks it, in every mode. A person's own skill named
    BRAND_GUIDELINES_SLUG (it is a natural name, and the name was free
    before branding) is never overwritten, removed or shared."""
    skill = _skill_from_dir(skill_dir) if (skill_dir / SKILL_FILE).exists() else None
    if skill is None or skill.metadata.get(META_MANAGED_BY) != BRAND_GUIDELINES_MANAGER:
        return None
    return skill


def _is_ours(skill_dir: Path) -> bool:
    return _generated(skill_dir) is not None


def _skip_taken_name(service: SkillService) -> BrandSkillSync:
    logger.info(
        "Leaving a skill named %s alone: it isn't the generated one",
        BRAND_GUIDELINES_SLUG,
        extra={"event": "org_branding_skill_name_taken", "hosted": service.org_sharing},
    )
    return BrandSkillSync(present=False, changed=False)


def remove_brand_skill(scope: TenantScope | None, session: ScopedSession | None = None) -> bool:
    """Take the generated skill out of ``scope``'s store, and in hosted org
    mode its skill_access row with it. Returns whether anything was removed.
    A folder that isn't the generated one, and its row, are left alone."""
    place = _safe_brand_skill_dir(scope)
    if place is None or not _is_ours(place.skill_dir):
        return False
    service = place.service
    service._rmtree_direct_child(place.root, place.skill_dir.name, ignore_errors=True)
    if service.org_sharing and session is not None and access_row(session, BRAND_GUIDELINES_SLUG) is not None:
        try:
            stage_delete(session, BRAND_GUIDELINES_SLUG)
            session.commit()
        except Exception:
            session.rollback()
            raise
    return True


def _stamp(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def _older_than_the_skill(branding: AuthBranding, current: Skill | None) -> bool:
    """Whether ``branding``'s look is older than the one the generated skill
    was last written from (META_BRAND_LOOK_UPDATED_AT): a read that started
    before an admin's save and ended after it. An answer with no stamp is
    older than any stamp."""
    if current is None:
        return False
    recorded = _stamp(current.metadata.get(META_BRAND_LOOK_UPDATED_AT))
    if recorded is None:
        return False
    answered = _stamp(branding.look_updated_at)
    return answered is None or answered < recorded


def sync_brand_skill(
    scope: TenantScope | None, branding: AuthBranding, session: ScopedSession | None = None
) -> BrandSkillSync:
    """Make the Brand guidelines skill of ``scope``'s store match the org's
    branding: written when the org has some, removed when it has none, and
    on a local server when the caller has no org. Writes only what changed,
    so calling it on every read is cheap.

    Nothing changes unless ``branding`` is fresh (read now, or the admin's
    own write) and known: a cached answer may be older than an admin's
    save, and unknown images must not take the logo out of the skill. An
    answer whose look is older than the one the skill records
    (META_BRAND_LOOK_UPDATED_AT) changes nothing either. A skill of that
    name that this module didn't generate (no META_MANAGED_BY) is never
    touched, in any mode: generation is skipped and logged.

    In hosted org mode ``session`` stages and commits the skill's
    skill_access row (everyone, always on). On a local server it is an
    ordinary skill, recalled on demand.
    """
    place = _safe_brand_skill_dir(scope)
    if place is None:
        return BrandSkillSync(present=False, changed=False)
    service = place.service
    if not branding.fresh:
        # A cached or last-known answer: up to 60 s old for a member, older
        # still in an outage. Only an answer read now (or the admin's own
        # write) may change what every turn reads.
        return BrandSkillSync(present=False, changed=False)
    skill_dir = place.skill_dir
    if skill_dir.exists() and not _is_ours(skill_dir):
        return _skip_taken_name(service)
    current = _generated(skill_dir)
    if branding.answer is MindsHubAnswer.REFUSED:
        # No org for this caller. On a local server that is the person's own
        # store: signed out, or in a personal account. In hosted org mode one
        # member's refused read must not take the org's skill from everyone.
        if service.org_sharing:
            return BrandSkillSync(present=False, changed=False)
        return BrandSkillSync(present=False, changed=remove_brand_skill(scope, session))
    if not branding.known:
        return BrandSkillSync(present=False, changed=False)
    if _older_than_the_skill(branding, current):
        logger.info(
            "Not writing an older look over the Brand guidelines skill",
            extra={"event": "org_branding_skill_older_answer"},
        )
        return BrandSkillSync(present=current is not None, changed=False)
    if not has_brand_content(branding):
        return BrandSkillSync(present=False, changed=remove_brand_skill(scope, session))

    description, body, extra = render_brand_skill(branding)
    changed = False
    if (
        current is None
        or current.description != description
        or current.instructions.strip() != body.strip()
        or current.display_name != BRAND_SKILL_DISPLAY_NAME
        or current.metadata.get(META_BRAND_LOOK_UPDATED_AT) != (branding.look_updated_at or None)
    ):
        created_at = (
            current.metadata.get(META_CREATED_AT) if current is not None else None
        ) or datetime.now(UTC).isoformat()
        skill = Skill(
            name=BRAND_GUIDELINES_SLUG,
            description=description,
            instructions=body,
            metadata={
                META_DISPLAY_NAME: BRAND_SKILL_DISPLAY_NAME,
                META_CREATED_AT: created_at,
                META_MANAGED_BY: BRAND_GUIDELINES_MANAGER,
                **(
                    {META_BRAND_LOOK_UPDATED_AT: branding.look_updated_at}
                    if branding.look_updated_at
                    else {}
                ),
            },
        )
        service._write(skill, reconcile=False)
        changed = True

    extra_path = skill_dir / GUIDELINES_FILE
    if extra is None:
        if extra_path.exists():
            service._unlink_direct_child(skill_dir, GUIDELINES_FILE, ignore_errors=True)
            changed = True
    elif _current_text(extra_path) != extra:
        _write_beside_skill(service, skill_dir, GUIDELINES_FILE, extra)
        changed = True

    if service.org_sharing and session is not None:
        row_now = access_row(session, BRAND_GUIDELINES_SLUG)
        if row_now is None or SkillAccessRule.from_row(row_now) != BRAND_SKILL_RULE.normalized():
            try:
                stage_access(session, BRAND_GUIDELINES_SLUG, BRAND_SKILL_RULE)
                session.commit()
            except Exception:
                session.rollback()
                raise
            changed = True
    return BrandSkillSync(present=True, changed=changed)


# ── the turn's brand ─────────────────────────────────────────────────────────
#
# The org's look as anton takes it on a turn (ENG-5738): the cloud turn
# request's ``brand`` and the desktop's ``ChatSessionConfig.brand``, the same
# shape. anton hands it to the artifact builders, which never see the Brand
# guidelines skill. The logo travels as a ``data:`` URI, for the style cards,
# which load nothing from the network.

# The data: URI's own length cap, and the image types anton takes.
BRAND_LOGO_MAX_CHARS = 200 * 1024
BRAND_LOGO_TYPES = frozenset({"image/png", "image/jpeg", "image/webp", "image/svg+xml"})
BRAND_GUIDELINES_MAX_CHARS = 2000
# How long a turn waits for its brand, auth's read and the logo together.
TURN_BRAND_READ_S = 1.5
# A logo that couldn't be fetched isn't asked for again for this long. A
# fetched one is cached by the image proxy (image_proxy.CACHE_SECONDS).
BRAND_LOGO_FAILED_TTL_S = 60.0
_BRAND_LOGO_FAILED_ENTRIES = 64

_failed_logos: dict[str, float] = {}
# A turn's own record of auth not answering, so the next turns don't wait
# for it again (CallerTtlCache's ttl_fail_s). The app's read never sees it:
# it asks auth each time and serves the caller's last answer meanwhile.
_turn_unreachable: CallerTtlCache[AuthBranding] = CallerTtlCache()


async def _logo_data_uri(url: str | None, *, timeout_s: float) -> str | None:
    """auth's logo at ``url`` as a ``data:`` URI, or None: no URL, a fetch
    that fails or runs past ``timeout_s``, a type pages don't take
    (BRAND_LOGO_TYPES), or a URI over BRAND_LOGO_MAX_CHARS. Fetched through
    the image proxy's pinned GET, which caches it (cowork.services.image_proxy);
    a failure isn't asked again for BRAND_LOGO_FAILED_TTL_S. A fetch still
    running at ``timeout_s`` goes on, filling the proxy's cache."""
    if not url:
        return None
    failed_at = _failed_logos.get(url)
    if failed_at is not None and time.monotonic() - failed_at <= BRAND_LOGO_FAILED_TTL_S:
        return None
    from cowork.services.image_proxy import fetch_image

    fetch = asyncio.ensure_future(fetch_image(url))
    # A fetch the turn stops waiting for runs on, so the proxy's cache has
    # the logo for the next turn; its failure is read here, never raised.
    fetch.add_done_callback(lambda done: done.cancelled() or done.exception())
    reason: str | None = None
    try:
        image = await asyncio.wait_for(asyncio.shield(fetch), max(timeout_s, 0.0))
    except TimeoutError:
        logger.info("Left the org's logo out of the turn's brand: still fetching", extra={"event": "org_brand_logo_skipped"})
        return None
    except Exception as exc:  # ImageProxyError, or anything else: never the turn's failure
        reason = f"not fetched: {exc}"
    else:
        uri = f"data:{image.media_type};base64,{base64.b64encode(image.body).decode('ascii')}"
        if image.media_type not in BRAND_LOGO_TYPES:
            reason = f"{image.media_type} isn't a type pages take"
        elif len(uri) > BRAND_LOGO_MAX_CHARS:
            reason = f"over {BRAND_LOGO_MAX_CHARS} characters as data:"
        else:
            _failed_logos.pop(url, None)
            return uri
    logger.info("Left the org's logo out of the turn's brand: %s", reason, extra={"event": "org_brand_logo_skipped"})
    _failed_logos.pop(url, None)
    _failed_logos[url] = time.monotonic()
    while len(_failed_logos) > _BRAND_LOGO_FAILED_ENTRIES:
        _failed_logos.pop(next(iter(_failed_logos)))
    return None


async def turn_brand(branding: AuthBranding, *, logo_timeout_s: float = TURN_BRAND_READ_S) -> dict[str, Any] | None:
    """The org's brand for a turn (the module's turn section), or None when
    the org has none: no org, auth not known, or nothing a page can use
    besides its name. Only the keys the org set are present. The logo is the
    light-background one: a dark-only logo is left out, as is one that can't
    be fetched."""
    if not branding.known:
        return None
    look = branding.look
    brand: dict[str, Any] = {
        "name": branding.org_name,
        "accent": look.accent,
        "background_light": look.background_light,
        "background_dark": look.background_dark,
        "font": look.font,
        "radius": look.radius,
        "logo_data_uri": await _logo_data_uri(branding.logo_url, timeout_s=logo_timeout_s),
        "guidelines": _cut(look.guidelines, BRAND_GUIDELINES_MAX_CHARS) if look.guidelines else None,
        "house_style": look.house_style,
        "allowed_styles": list(look.allowed_styles) or None,
    }
    brand = {key: value for key, value in brand.items() if value is not None}
    # The org's name alone is no brand to apply.
    return brand if set(brand) - {"name"} else None


async def _turn_branding(*, bearer_token: str, org_id: str, user_id: str, timeout_s: float) -> AuthBranding:
    """auth's branding for a turn: fetch_auth_branding within ``timeout_s``.
    When auth doesn't answer in time, or at all, that is recorded for the
    turns after (_turn_unreachable) and the caller's last answer, if any,
    serves meanwhile."""
    key = _cache_key(bearer_token=bearer_token, org_id=org_id, user_id=user_id)
    if _turn_unreachable.fresh(key) is None:
        try:
            branding = await asyncio.wait_for(
                fetch_auth_branding(bearer_token=bearer_token, org_id=org_id, user_id=user_id), timeout_s
            )
        except TimeoutError:
            branding = AuthBranding()
        if branding.reachable and not branding.stale:
            return branding
        _turn_unreachable.put(key, AuthBranding())
    return _branding_cache.answered_within(key, max_age_s=LAST_GOOD_MAX_AGE_S) or AuthBranding()


async def fetch_turn_brand(*, bearer_token: str, org_id: str, user_id: str) -> dict[str, Any] | None:
    """The caller's org brand for a turn: auth's branding read with their
    credential (_turn_branding) made into turn_brand's dict, all within
    TURN_BRAND_READ_S. None without a credential, an org or branding. Never
    raises: a turn never fails for it."""
    if not bearer_token:
        return None
    deadline = time.monotonic() + TURN_BRAND_READ_S
    try:
        branding = await _turn_branding(
            bearer_token=bearer_token, org_id=org_id, user_id=user_id, timeout_s=TURN_BRAND_READ_S
        )
        return await turn_brand(branding, logo_timeout_s=deadline - time.monotonic())
    except Exception:
        logger.warning("Could not read the org's brand for the turn", exc_info=True)
        return None
