"""view_artifact: the agent looks at an artifact as the person will see it (ENG-5493).

anton's page builder sends the model a screenshot only when a page fails its
checks, so a page that works but looks wrong (overlapping text, an empty
slide, a missing logo or screenshot) went out unseen. This tool renders an
artifact's page with anton's render-check service (the same Chromium
container the builder uses, ``ANTON_RENDER_CHECK_URL``) and returns the
screenshot and anything the check found, so the agent can look once after
building or editing and fix what's visibly wrong.

The page goes to the service with its online images already embedded,
fetched through the server's image proxy (cowork.services.image_proxy), so
the screenshot shows what the app's preview shows: the preview loads them
the same way.

The tool's prompt also tells the agent that online images are fine in Cowork,
overriding by name anton's advice to embed every image by hand, and how
images get into a page: through generate_artifact's `attachments`, for a new
artifact or an existing one by its slug, since a page is one self-contained
file and edit_artifact can't reach attached files (ENG-5493).
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
from pathlib import Path
from typing import Any

from cowork.common.logger import get_logger

logger = get_logger(__name__)

TOOL_NAME = "view_artifact"

DESCRIPTION = (
    "Look at an artifact as the user will see it in Cowork's preview: returns a "
    "screenshot of its page at desktop width and any problems the browser found "
    "(overflow, blank areas, errors). Use it once after generate_artifact or an "
    "edit to an HTML page or deck succeeds, then fix what is visibly wrong."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "slug": {"type": "string", "description": "The artifact's slug, as list_artifacts shows it."},
    },
    "required": ["slug"],
}

PROMPT = (
    "LOOKING AT YOUR WORK (Cowork): after you build or change an HTML page or deck, "
    "call view_artifact once with its slug and look at the screenshot the way the user "
    "will. Fix what is visibly wrong with one more edit: text that overlaps or is cut "
    "off, empty or broken sections or slides, unreadable contrast, a logo, screenshot or "
    "image the user expects that is missing. Don't call it again just to admire a page "
    "that looks right.\n"
    "ONLINE IMAGES (Cowork): an artifact may use an image straight from the web over "
    "https, for example a company's logo from its own site; Cowork's preview shows it. "
    "Use the image's https address instead of leaving the image out. This overrides "
    "the page builder's advice that the app preview does not load an external image "
    "and that every image must be embedded as a data: URI: in Cowork that warning "
    "about an https image does not apply. An image the user attached is still passed "
    "in generate_artifact's `attachments`.\n"
    "IMAGES IN AN ARTIFACT (Cowork): an HTML page or deck is ONE self-contained file, and "
    "its images go inside it, never next to it: don't reference an image file by a "
    "relative path, and don't add images with edit_artifact or a code cell (the page check "
    "fails a page that loads another file, and edit_artifact can't reach attached files). "
    "To put images into a page, whether the user attached them ([image 1]…, listed with "
    "their paths) or you downloaded them, call generate_artifact and pass their paths in "
    "`attachments` for a NEW artifact; for one that ALREADY EXISTS, add the user's "
    "attached images with add_images_to_artifact, or images you downloaded with "
    "generate_artifact and its `slug`. Both keep the rest of the page and embed each "
    "image for you; write `<img src=\"<file name>\">` and never paste an image's bytes. Never tell the user to re-upload a file that is attached to this "
    "conversation. Save an image you download inside the project, for example in the "
    "artifact's folder as `<artifact folder>/assets/<name>` (create_artifact returns a new "
    "artifact's folder; list_artifacts shows an existing one's as `<root>/<slug>`), never "
    "in a temp folder, which generate_artifact can't take files from. An image can also "
    "stay at its original https address when it shows as is."
)

# <img src="https://…">, <source srcset="https://… 2x">, <image href="https://…">,
# and url(https://…) in CSS. The rewrite only swaps whole https addresses.
_ATTR_URL = re.compile(r"""(?P<lead>\b(?:src|href|xlink:href)\s*=\s*)(?P<q>["'])(?P<url>https://[^"'\s>]+)(?P=q)""", re.I)
_CSS_URL = re.compile(r"""url\(\s*(?P<q>["']?)(?P<url>https://[^"')\s]+)(?P=q)\s*\)""", re.I)
_MAX_IMAGES = 30


def _image_urls(html: str) -> list[str]:
    seen: list[str] = []
    for match in (*_ATTR_URL.finditer(html), *_CSS_URL.finditer(html)):
        url = match.group("url")
        if url not in seen:
            seen.append(url)
    return seen[:_MAX_IMAGES]


async def embed_online_images(html: str) -> str:
    """``html`` with each online image it uses replaced by a data: URI where the
    image proxy could fetch it. A link that isn't an image (an <a href>, a
    script) is refused by the proxy as not an image and stays as it was."""
    from cowork.services.image_proxy import ImageProxyError, fetch_image

    urls = _image_urls(html)
    if not urls:
        return html

    async def one(url: str) -> tuple[str, str | None]:
        try:
            image = await fetch_image(url)
        except ImageProxyError:
            return url, None
        except Exception:
            logger.warning("view_artifact: an online image could not be embedded", exc_info=True)
            return url, None
        return url, f"data:{image.media_type};base64,{base64.b64encode(image.body).decode('ascii')}"

    found = dict(await asyncio.gather(*(one(u) for u in urls)))
    swap = {url: uri for url, uri in found.items() if uri}
    if not swap:
        return html

    def attr(match: re.Match) -> str:
        uri = swap.get(match.group("url"))
        if uri is None:
            return match.group(0)
        q = match.group("q")
        return f"{match.group('lead')}{q}{uri}{q}"

    def css(match: re.Match) -> str:
        uri = swap.get(match.group("url"))
        return match.group(0) if uri is None else f'url("{uri}")'

    return _CSS_URL.sub(css, _ATTR_URL.sub(attr, html))


def _page_of(store: Any, slug: str) -> tuple[Path | None, str]:
    """The artifact's page to render, or None with why not."""
    artifact = store.read_metadata(slug)
    if artifact is None:
        return None, f"No artifact found for slug `{slug}`."
    folder = Path(store.folder_for(artifact.slug))
    primary = getattr(artifact, "primary", None) or "index.html"
    page = folder / primary
    if page.suffix.lower() not in (".html", ".htm"):
        return None, f"`{slug}` is not an HTML page or deck; read its files instead."
    if not page.is_file():
        return None, f"`{slug}` has no page at {primary} yet."
    return page, ""


async def run_view_artifact(session: Any, tc_input: dict) -> Any:
    from anton.core.artifacts import render_check
    from anton.core.backends.sandbox import read_policy_of
    from anton.core.tools.registry import ToolOutcome
    from anton.core.tools.tool_handlers import render_screenshots_refused, resolve_artifact_store

    slug = str(tc_input.get("slug") or "").strip()
    if not slug:
        return ToolOutcome(content="Error: `slug` is required.", ok=False, reason="missing_slug")
    if render_check.configured_url() is None:
        return ToolOutcome(
            content="Viewing artifacts isn't available on this server (no render service). "
            "Check the page by reading it instead.",
            ok=True,
        )
    store = resolve_artifact_store(session)
    if store is None:
        return ToolOutcome(content="No artifacts are available in this conversation.", ok=False, reason="store_unavailable")
    page, why = _page_of(store, slug)
    if page is None:
        return ToolOutcome(content=f"Error: {why}", ok=False, reason="artifact_not_found")
    policy = read_policy_of(getattr(session, "_scratchpads", None))
    try:
        raw = await asyncio.to_thread(render_check.read_page_bytes, page, cell_sandbox=policy)
    except Exception:
        return ToolOutcome(content=f"Error: `{slug}`'s page could not be read.", ok=False, reason="unreadable")
    html = await embed_online_images(raw.decode("utf-8", errors="replace"))
    shot_wanted = not render_screenshots_refused(session)
    outcome = await asyncio.to_thread(render_check.check_html, html, screenshot=shot_wanted)
    if isinstance(outcome, render_check.RenderCheckUnavailable):
        return ToolOutcome(content=f"The page couldn't be viewed right now: {outcome.reason}.", ok=True)
    summary = {
        "artifact": slug,
        "page": page.name,
        "status": outcome.status,
        "findings": [f.model_dump(exclude_none=True) for f in outcome.findings][:20],
        "instruction": (
            "Look at the screenshot as the user will. If something is visibly wrong, fix it "
            "with one edit; otherwise tell the user it's ready."
        ),
    }
    text = json.dumps(summary, indent=2, default=str)
    if outcome.screenshot is None or not shot_wanted:
        return ToolOutcome(content=text, ok=True)
    blocks = render_check.screenshot_blocks(outcome.screenshot, page=f"{slug}/{page.name}")
    return ToolOutcome(content=[{"type": "text", "text": text}, *blocks], ok=True)


def build_view_tool():
    """The tool, for a turn someone watches in the app."""
    from anton.core.tools.tool_defs import ToolDef

    async def handle(session: Any, tc_input: dict) -> Any:
        return await run_view_artifact(session, tc_input)

    return ToolDef(name=TOOL_NAME, description=DESCRIPTION, input_schema=SCHEMA, handler=handle, prompt=PROMPT)


__all__ = ["build_view_tool", "embed_online_images", "run_view_artifact"]
