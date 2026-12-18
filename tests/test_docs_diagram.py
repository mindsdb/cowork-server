"""A ```mermaid block on a doc's page: the figure, the script that draws it, and where neither goes."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from cowork.docs.diagram import (
    CONFIG,
    DIAGRAM_JS,
    FRAME_HTML,
    FRAME_POLICY,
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


# The JSON string literal the page's script holds the frame's page in.
_FRAME_LITERAL = r'(?<=FRAME=)"(?:[^"\\]|\\.)*"'


def _frame_in_page() -> str:
    """FRAME_HTML as the page's script holds it, read back the way a browser reads the literal."""
    (literal,) = re.findall(_FRAME_LITERAL, DIAGRAM_JS)
    return json.loads(literal)


def test_mermaid_loads_only_in_the_frame_pinned_and_after_the_page():
    assert MERMAID_INTEGRITY.startswith("sha384-")
    assert _frame_in_page() == FRAME_HTML
    assert f'<script src="{MERMAID_URL}" integrity="{MERMAID_INTEGRITY}" crossorigin="anonymous">' in FRAME_HTML
    page_code = re.sub(_FRAME_LITERAL, "FRAME", DIAGRAM_JS)
    # The page itself never loads or calls Mermaid, and holds one script: a frame's
    # </script> inside it must not end it early.
    assert "mermaid" not in page_code and "cdn.jsdelivr.net" not in page_code
    assert DIAGRAM_JS.count("</script>") == 1
    assert "addEventListener('load',load)" in DIAGRAM_JS


def test_the_frame_is_sandboxed_without_its_own_origin():
    assert "frame.setAttribute('sandbox','allow-scripts')" in DIAGRAM_JS
    assert "allow-same-origin" not in DIAGRAM_JS
    # Its answers count only from that frame.
    assert "e.source!==frame.contentWindow" in DIAGRAM_JS


def test_the_frame_runs_its_own_script_and_mermaid_and_fetches_nothing():
    (script,) = re.findall(r"<script>(.*?)</script>", FRAME_HTML)
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    assert FRAME_POLICY == (
        f"default-src 'none'; script-src 'sha256-{digest}' {MERMAID_URL}; "
        "style-src 'unsafe-inline'; img-src data:; font-src data:")
    assert f'content="{FRAME_POLICY}"' in FRAME_HTML
    # The frame answers its parent only.
    assert "e.source!==parent" in script


def test_the_page_and_frame_scripts_parse(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    (frame_script,) = re.findall(r"<script>(.*?)</script>", FRAME_HTML)
    for name, code in (("page.js", DIAGRAM_JS.removeprefix("<script>").removesuffix("</script>")), ("frame.js", frame_script)):
        (tmp_path / name).write_text(code)
        subprocess.run([node, "--check", str(tmp_path / name)], check=True)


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


def test_the_frame_takes_no_room_and_never_prints():
    assert "iframe.diagram-frame{position:fixed;left:-10000px" in PAGE_CSS
    assert "@media print{iframe.diagram-frame{display:none}}" in PAGE_CSS


# GHSA-7rqq-prvp-x9jh's proof of concept, its handler set to mark the page. No
# semicolon in it: one ends a sequence diagram's line, and the source would fail
# to parse before Mermaid draws anything.
_ADVISORY_POC = (
    "sequenceDiagram\n"
    '    participant A as Alice<img src="x" onerror="window.top.ran=1">$$\\\\text{Alice}$$\n'
    "    A->>John: Hello John, how are you?\n"
    "    Alice-)John: See you later!"
)
# Script that does run in the frame (a Mermaid hole not yet known) tries to
# reach the page, its storage and the network. Each attempt answers "blocked" or
# what it got.
_BROWSER_CHECK = r"""
const pw = require(process.env.COWORK_TEST_PLAYWRIGHT);
(async () => {
  const out = {};
  for (const name of ['chromium', 'firefox']) {
    const browser = await pw[name].launch();
    const page = await browser.newPage();
    await page.goto(process.argv[1]);
    await page.waitForFunction(() => document.querySelector('#blk-b_flow img'), null, { timeout: 30000 });
    await page.waitForTimeout(1500);
    const frame = page.frames().find((f) => f !== page.mainFrame());
    const attempts = await frame.evaluate(async () => {
      const tries = {
        page: () => parent.document.title,
        mark: () => { parent.ran = 1; return parent.ran; },
        top: () => String(top.location.href),
        cookie: () => document.cookie,
        storage: () => localStorage.length,
        fetch: () => fetch('https://cdn.jsdelivr.net/npm/mermaid@11.17.2/package.json'),
      };
      const r = {};
      for (const [k, f] of Object.entries(tries)) {
        try { await f(); r[k] = 'reached'; } catch (e) { r[k] = 'blocked'; }
      }
      return r;
    });
    out[name] = {
      attempts,
      ran: await page.evaluate(() => [Boolean(window.ran), document.title]),
      drawn: await page.evaluate(() => [...document.querySelectorAll('figure.diagram')].map((f) => Boolean(f.querySelector('img')))),
    };
    await browser.close();
  }
  console.log(JSON.stringify(out));
})();
"""


def test_a_hostile_diagram_runs_nothing_in_the_page(tmp_path):
    """Opt-in: set COWORK_TEST_PLAYWRIGHT to a playwright-core package with Chromium
    and Firefox installed (cowork's node_modules has one). Needs jsDelivr."""
    module = os.environ.get("COWORK_TEST_PLAYWRIGHT")
    node = shutil.which("node")
    if not module or not node:
        pytest.skip("COWORK_TEST_PLAYWRIGHT is not set")
    page = tmp_path / "doc.html"
    page.write_text(doc_html(_doc([_diagram(_ADVISORY_POC, id_="b_poc"), _diagram(id_="b_flow")])))
    done = subprocess.run([node, "-e", _BROWSER_CHECK, page.as_uri()], capture_output=True, text=True, timeout=180,
                          check=True, env={**os.environ, "NODE_PATH": str(Path(module).parent)})
    for browser, seen in json.loads(done.stdout).items():
        assert seen["ran"] == [False, "T"], browser
        assert set(seen["attempts"].values()) == {"blocked"}, (browser, seen["attempts"])
        # Both drew: the payload went through Mermaid, not around it.
        assert seen["drawn"] == [True, True], browser
