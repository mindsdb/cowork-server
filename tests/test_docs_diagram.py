"""A ```mermaid block on a doc's page: the figure, the script that draws it, and where neither goes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from cowork.docs.diagram import (
    CONFIG,
    DIAGRAM_JS,
    MERMAID_INTEGRITY,
    MERMAID_URL,
    THEME_TOKENS,
    has_diagram,
    is_diagram,
)
from cowork.docs.export import _document, clipboard, export_bytes
from cowork.docs.markdown import parse_markdown
from cowork.docs.model import SCHEMA, normalize_doc
from cowork.docs.prompt import DOC_PROMPT, DOC_SKILL_MD
from cowork.docs.render import PAGE_CSS, doc_html

# Shared with cowork (components/markdown/drawMermaid.js); see its README. The
# same digest is pinned in cowork's components/markdown/drawMermaid.test.js.
_CONTRACT_BYTES = (Path(__file__).parent / "fixtures" / "docs_diagram" / "contract.json").read_bytes()
_CONTRACT_SHA256 = "94e899e431a72bca69e70a86cb6662a0947781aef5c590a0225b874d2436d992"
_CONTRACT = json.loads(_CONTRACT_BYTES)

SOURCE = "flowchart LR\n  A[Start] --> B[End]"


def _diagram(code: str = SOURCE, language: str = "mermaid", id_: str = "b_d") -> dict:
    return {"id": id_, "type": "code", "language": language, "code": code}


def _doc(*tabs: list[dict]) -> dict:
    return normalize_doc({"schema": SCHEMA, "title": "T", "rev": 1, "tabs": [
        {"id": f"t_{n}", "title": f"Tab {n}", "blocks": blocks} for n, blocks in enumerate(tabs, 1)]})


@pytest.mark.parametrize(("language", "expected"), [
    ("mermaid", True), ("Mermaid", True), (" mermaid ", True), ("mermaidjs", False), ("", False), (None, False)])
def test_the_language_makes_a_code_block_a_diagram(language, expected):
    assert is_diagram({"type": "code", "language": language}) is expected


def test_only_a_code_block_is_a_diagram():
    assert not is_diagram({"type": "paragraph", "language": "mermaid"})


def test_the_page_carries_the_source_in_a_figure_with_the_blocks_id():
    page = doc_html(_doc([_diagram()]))
    assert ("<figure id=\"blk-b_d\" class='diagram'><pre><code>flowchart LR\n  A[Start] --&gt; B[End]"
            "</code></pre></figure>") in page


@pytest.mark.parametrize("tabs", [
    [[_diagram(id_="b_1"), _diagram(id_="b_2")]],
    [[_diagram(id_="b_1")], [_diagram(id_="b_2")]],
    [[{"id": "b_0", "type": "paragraph", "text": "Hi"}], [_diagram(id_="b_1")]],
])
def test_the_page_draws_with_one_script_at_the_end_of_the_body(tabs):
    page = doc_html(_doc(*tabs))
    assert page.count(DIAGRAM_JS) == 1
    assert page.endswith(DIAGRAM_JS + "</body></html>")


@pytest.mark.parametrize("blocks", [
    [{"id": "b_1", "type": "paragraph", "text": "mermaid"}],
    [_diagram("x = 1", "python")],
    [_diagram("")],
    [_diagram("  \n ")],
])
def test_a_page_with_nothing_to_draw_loads_nothing_from_outside(blocks):
    doc = _doc(blocks)
    assert not has_diagram(doc)
    assert "cdn.jsdelivr.net" not in doc_html(doc)


def test_the_script_is_pinned_and_waits_for_the_page():
    assert MERMAID_INTEGRITY.startswith("sha384-")
    assert MERMAID_URL in DIAGRAM_JS and MERMAID_INTEGRITY in DIAGRAM_JS
    # Never a <script src>: one in the page holds its load event until the CDN answers.
    assert "<script src" not in DIAGRAM_JS and DIAGRAM_JS.count("</script>") == 1


def test_the_picture_reads_as_its_source():
    # The page has no other way to the source once the picture takes its place.
    assert "img.alt='Diagram: '+source" in DIAGRAM_JS


def test_a_hostile_source_stays_text():
    page = doc_html(_doc([_diagram("flowchart LR\n A[\"</code></script><img src=x onerror='alert(1)'>\"]")]))
    assert "<img src=x" not in page
    assert "&lt;/code&gt;&lt;/script&gt;&lt;img src=x onerror=&#x27;alert(1)&#x27;&gt;" in page


def test_the_other_outputs_keep_the_source_as_code():
    doc = _doc([_diagram()])
    plain = "<pre><code>flowchart LR\n  A[Start] --&gt; B[End]</code></pre>"
    for fmt in ("docx", "pdf"):
        body = _document(doc, fmt).decode()
        assert plain in body and "<figure" not in body and "cdn.jsdelivr.net" not in body
    fence = f"```mermaid\n{SOURCE}\n```"
    assert fence in export_bytes(doc, "md").decode()
    markdown, markup = clipboard("t_1", [_diagram()], lambda: doc)
    assert markdown == fence and plain in markup and "<figure" not in markup


def test_a_fence_comes_back_as_it_was_written():
    (block,) = parse_markdown(f"```mermaid\n{SOURCE}\n```")
    assert is_diagram(block) and block["code"] == SOURCE


def test_the_agent_is_told_about_diagrams():
    assert "tables, charts, diagrams and tasks" in DOC_PROMPT
    assert "fenced `mermaid` block" in DOC_SKILL_MD
    # Mermaid fails on these without the quotes, and the agent can't see that it did.
    assert '`A ||--o{ B : "places many"`' in DOC_SKILL_MD
    assert '`state "In review" as R`' in DOC_SKILL_MD


def test_the_fixture_is_the_copy_cowork_pins():
    assert hashlib.sha256(_CONTRACT_BYTES).hexdigest() == _CONTRACT_SHA256


def test_the_version_settings_and_colours_are_the_contracts():
    assert MERMAID_URL == f"https://cdn.jsdelivr.net/npm/mermaid@{_CONTRACT['mermaid_version']}/dist/mermaid.min.js"
    assert CONFIG == _CONTRACT["config"]
    assert THEME_TOKENS == _CONTRACT["theme_variables"]


def test_mermaids_scratch_node_stays_out_of_the_layout():
    assert ("body>[id^=ddiagram-]{position:absolute;top:0;left:0;width:100%;"
            "visibility:hidden;pointer-events:none}") in PAGE_CSS
