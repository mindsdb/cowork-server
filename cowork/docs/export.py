"""A doc as a file to download: Markdown, its page as HTML, Word or PDF; and
some of its blocks for the clipboard.

Word and PDF convert the doc's page as an artifact's export converts its
source (``artifact_export.convert_document``), so an image comes from the doc
itself or its folder and a web image is left out, never fetched. A PDF needs
the render service, which only a deployment that configures one offers. While
org export is off, an organization deployment offers neither. Markdown and
HTML need no conversion and are always offered.
"""

from __future__ import annotations

import html
from collections.abc import Callable

from cowork.common.paths import PinnedDir
from cowork.services import artifact_export

from .markdown import blocks_to_markdown, doc_to_markdown
from .model import LIST_TYPES, Doc, DocError, find_tab, normalize_block
from .render import PDF_CSS, blocks_html, chart_rows, doc_html, export_body_html

MEDIA_TYPES = {
    "md": "text/markdown; charset=utf-8",
    "html": "text/html; charset=utf-8",
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}
# The formats that convert, in the conversion process and one at a time (export_slot).
CONVERTED_FORMATS = ("docx", "pdf")
# The order the doc's Export menu lists them in.
_MENU_ORDER = ("docx", "pdf", "md", "html")


def offered_formats(*, org_mode: bool) -> list[str]:
    """The formats a doc exports to on this deployment, in the menu's order."""
    pdf = artifact_export.export_pdf_settings()
    pdf_offered = pdf.engine == "render" and pdf.render_url is not None
    converted = not artifact_export.org_export_refused(org_mode=org_mode)
    return [fmt for fmt in _MENU_ORDER
            if fmt not in CONVERTED_FORMATS or (converted and (fmt != "pdf" or pdf_offered))]


def _document(doc: Doc, fmt: str) -> bytes:
    """The doc as one HTML document for the inliner, its title first when no tab heading carries it.

    A PDF gets the page's font and code colours; Word ignores CSS, so its
    document carries none, and no code spans either.
    """
    title = html.escape(doc["title"])
    # A one-tab doc has no tab heading to carry its name; the export starts with it.
    title_html = f"<h1>{title}</h1>" if len(doc["tabs"]) == 1 else ""
    style = f"<style>{PDF_CSS}</style>" if fmt == "pdf" else ""
    return (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{title}</title>{style}</head>"
            f"<body>{title_html}{export_body_html(doc, highlight=fmt == "pdf")}</body></html>").encode("utf-8")


def export_bytes(doc: Doc, fmt: str, *, folder: PinnedDir | None = None, org_mode: bool = False) -> bytes:
    """``doc`` as ``fmt``. Word and PDF need the doc's pinned ``folder``, which
    an image beside the doc is read from, and run in an anyio worker thread: a
    PDF reaches the event loop from there for the render service. They raise
    what ``convert_document`` raises."""
    if fmt == "md":
        body = doc_to_markdown(doc)
        if not body.lstrip().startswith("# "):
            body = f"# {doc['title']}\n\n{body}"
        return body.encode("utf-8")
    if fmt == "html":
        return doc_html(doc).encode("utf-8")
    if folder is None:
        raise ValueError(f"a {fmt} export reads the doc's folder")
    return artifact_export.convert_document(
        source=_document(doc, fmt),
        parts=("doc.html",),
        title=doc["title"],
        folder=folder,
        export_format=fmt,
        org_mode=org_mode,
    ).data


def export_filename(doc: Doc, fmt: str) -> str:
    """The doc's title as a file name (Unicode kept; the header encodes it)."""
    keep = "".join(ch if ch.isalnum() or ch in " -_" else " " for ch in doc["title"]).strip()
    return ("-".join(keep.split())[:80] or "doc") + f".{fmt}"


def clipboard(tab_id: str, raw_blocks: list, load: Callable[[], Doc]) -> tuple[str, str]:
    """Blocks the editor sends as Markdown and as HTML for a paste elsewhere.

    The editor sends the blocks as it shows them (a selection's edge blocks cut
    to the selected text, text not saved yet), so they are rendered as sent,
    not read from the doc. The copy reads on its own: a chart drawn from a
    table gets the table's data written in (``load`` reads the doc, or the
    version shown, only for that), a list cut mid-way starts at its first
    level, an agent's placeholder is left out, and the HTML keeps web images,
    not paths beside the doc. The HTML is otherwise the Word export's: no
    editor classes, a chart as its table. Raises DocError for a malformed block,
    or for an unknown tab or version when a chart must read its table.
    """
    blocks = []
    for n, raw in enumerate(raw_blocks):
        try:
            blocks.append(normalize_block(raw))
        except (TypeError, AttributeError, ValueError) as exc:
            # A field of the wrong shape is the caller's to fix, not a server error.
            raise DocError("bad_block", f"block {n}: a field has the wrong type or shape ({exc}).") from exc
    blocks = [b for b in blocks if b["type"] != "pending"]
    _start_lists_at_the_top(blocks)
    if any(b["type"] == "chart" and b.get("source") for b in blocks):
        saved = find_tab(load(), tab_id)
        # The sent blocks stand in for their saved selves, so a chart finds a
        # table it was copied with, and its place in the tab, as the page shows them.
        sent = {b["id"]: b for b in blocks}
        tab = {**saved, "blocks": [sent.pop(b["id"], b) for b in saved["blocks"]] + list(sent.values())}
        blocks = [_with_chart_data(tab, b) for b in blocks]
    html_ = blocks_html({"blocks": blocks}, blocks, rich=False, highlight=False, images="web")
    return blocks_to_markdown(blocks).rstrip("\n"), html_


def _start_lists_at_the_top(blocks: list[dict]) -> None:
    """A list item is at most one level below the one before it, and a list's
    first item at the top: Markdown reads a first item indented by four spaces
    as code, and HTML cannot nest a list in an item that is not there."""
    prev = -1
    for b in blocks:
        if b["type"] in LIST_TYPES:
            b["indent"] = min(b.get("indent", 0), prev + 1)
            prev = b["indent"]
        else:
            prev = -1


def _with_chart_data(tab: dict, b: dict) -> dict:
    if b["type"] != "chart" or not b.get("source"):
        return b
    labels, series = chart_rows(tab, b)
    # The table id means nothing outside the doc, even when the table is gone.
    own = {k: v for k, v in b.items() if k != "source"}
    return {**own, "x": labels, "series": series} if series else own
