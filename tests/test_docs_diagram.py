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
    CLASSDEF_TYPES,
    COLOR_NAMES,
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
from cowork.docs.render import PAGE_CSS, PAGE_PALETTES, doc_html
from cowork.services.preview_shim import js_string

# Shared with cowork (components/markdown/drawMermaid.js); see its README. The
# same digest is pinned in cowork's components/markdown/drawMermaid.test.js.
_CONTRACT_BYTES = (Path(__file__).parent / "fixtures" / "docs_diagram" / "contract.json").read_bytes()
_CONTRACT_SHA256 = "d8ff97b9ea2250e83c2924e575618e244539984279679dfd1b31a29761bbb5f6"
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


def _frame_script() -> str:
    (script,) = re.findall(r"<script>(.*?)</script>", FRAME_HTML)
    return script


def test_the_page_fetches_mermaid_pinned_after_load_and_never_runs_it():
    assert MERMAID_INTEGRITY.startswith("sha384-")
    assert f"FRAME={js_string(FRAME_HTML)}," in DIAGRAM_JS
    assert f"SRC={js_string(MERMAID_URL)},INTEGRITY={js_string(MERMAID_INTEGRITY)};" in DIAGRAM_JS
    assert "fetch(SRC,{integrity:INTEGRITY,mode:'cors',credentials:'omit'})" in DIAGRAM_JS
    assert "addEventListener('load',load)" in DIAGRAM_JS
    page_code = DIAGRAM_JS.replace(js_string(FRAME_HTML), "FRAME")
    assert "mermaid.render" not in page_code and "mermaid.initialize" not in page_code
    # One script: no </script> inside the frame's page may end it early.
    assert DIAGRAM_JS.count("</script>") == 1


def test_the_frame_is_sandboxed_without_its_own_origin_and_lives_for_one_pass():
    assert "f.setAttribute('sandbox','allow-scripts')" in DIAGRAM_JS
    assert "allow-same-origin" not in DIAGRAM_JS
    assert "removeEventListener('message',answer);f.remove()" in DIAGRAM_JS


def test_the_frame_runs_its_own_script_and_mermaid_and_fetches_nothing():
    digest = base64.b64encode(hashlib.sha256(_frame_script().encode()).digest()).decode()
    assert FRAME_POLICY == (
        f"default-src 'none'; script-src 'sha256-{digest}' '{MERMAID_INTEGRITY}'; "
        "style-src 'unsafe-inline'; img-src data:; font-src data:")
    assert "<script src" not in FRAME_HTML


# The frame's script under node, with a stand-in window: what it answers, and to whom.
_FRAME_HARNESS = r"""
const posted = [], handlers = [], parent = { postMessage: (m) => posted.push(m) };
const head = { appendChild: (s) => eval(s.textContent) };
const document = { head, createElement: () => ({}) };
const window = globalThis;
function addEventListener(type, f) { handlers.push(f); }
const send = (data, source = parent) => handlers.forEach((f) => f({ source, data }));
(async () => {
  __FRAME__
  send({ id: 1, source: 'flowchart' });
  send({ code: 'window.mermaid = { initialize: (c) => posted.push({ config: c.theme }),'
    + ' render: async (id, s) => { if (s === "bad") throw new Error(); return { svg: "<svg>" + s + "</svg>" }; } };',
    config: { theme: 'base' } });
  send({ id: 2, source: 'flowchart' }, { postMessage() {} });
  send({ id: 3, source: 'flowchart' });
  send({ id: 4, source: 'bad' });
  await new Promise((r) => setTimeout(r, 10));
  console.log(JSON.stringify(posted));
})();
"""


def test_the_frame_answers_its_parent_only(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    done = subprocess.run([node, "-e", _FRAME_HARNESS.replace("__FRAME__", _frame_script())],
                          capture_output=True, text=True, timeout=30, check=True)
    assert json.loads(done.stdout) == [
        {"id": 1},  # before Mermaid: nothing to draw with
        {"config": "base"},
        {"id": 3, "svg": "<svg>flowchart</svg>"},  # id 2 came from another window
        {"id": 4},
    ]


# The same frame, asked to draw one source with the light colour names; it answers
# with the source Mermaid would get.
_NAMES_HARNESS = r"""
const [asked, names] = JSON.parse(process.argv[1]);
const handlers = [], head = { appendChild: (s) => eval(s.textContent) };
const document = { head, createElement: () => ({}) }, window = globalThis;
const parent = { postMessage: (m) => console.log(JSON.stringify(m.svg)) };
function addEventListener(type, f) { handlers.push(f); }
const send = (data) => handlers.forEach((f) => f({ source: parent, data }));
__FRAME__
let ready = false;
globalThis.stub = { initialize: () => { ready = true; }, render: async (id, s) => ({ svg: s }),
  detectType: () => { if (!ready || !asked.type) throw new Error('unknown'); return asked.type; } };
send({ code: 'window.mermaid = globalThis.stub', config: { maxTextSize: 20000 }, names });
send({ id: 1, source: asked.source });
"""


def _drawn_source(source: str, type_: str | None) -> str:
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    done = subprocess.run([node, "-e", _NAMES_HARNESS.replace("__FRAME__", _frame_script()),
                           json.dumps([{"source": source, "type": type_}, _CONTRACT["tones"]["light"]])],
                          capture_output=True, text=True, timeout=30, check=True)
    return json.loads(done.stdout)


@pytest.mark.parametrize("case", _CONTRACT["name_cases"], ids=lambda c: c["why"])
def test_a_colour_name_becomes_a_class_unless_the_source_defines_it(case):
    source = case["source"].ljust(case.get("fill_to", 0), "x")
    lines = "".join(f"\nclassDef {n} fill:{fill},stroke:{ink},color:{ink}"
                    for n, (fill, ink) in _CONTRACT["tones"]["light"].items() if n in case["added"])
    assert _drawn_source(source, case["type"]) == source + lines


def test_a_source_of_no_known_type_is_drawn_as_it_is():
    assert _drawn_source("A:::green", None) == "A:::green"


# The page's own half: `look()` under node, where a token computes to `rgb()` and a
# mix to `color(srgb …)`, as in a browser.
_LOOK_HARNESS = r"""
const probe = { style: {}, remove() {} }, root = {};
const document = { documentElement: root, createElement: () => probe, body: { appendChild: (el) => el },
  querySelectorAll: () => [] };
const matchMedia = () => ({ matches: false }), addEventListener = () => {};
const getComputedStyle = (el) => el === root ? { colorScheme: 'light' }
  : { color: el.style.color.startsWith('color-mix(') ? 'color(srgb 0.2 0.4 0.6)' : 'rgb(1, 2, 255)' };
"""


def test_the_page_resolves_every_colour_before_mermaid_gets_it():
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    script = DIAGRAM_JS.removeprefix("<script>").removesuffix("</script>")
    script = script.replace("async function draw(){", "console.log(JSON.stringify(look()));async function draw(){", 1)
    done = subprocess.run([node, "-e", _LOOK_HARNESS + script], capture_output=True, text=True, timeout=30, check=True)
    seen = json.loads(done.stdout)
    assert seen["names"] == {name: ["#0102ff", "#0102ff"] for name in COLOR_NAMES}
    variables = seen["config"]["themeVariables"]
    assert variables["pie1"] == "rgb(51, 102, 153)"
    assert variables["pieSectionTextColor"] == variables["xyChart"]["titleColor"] == "rgb(1, 2, 255)"
    assert variables["pieOpacity"] == "1"
    # Mermaid splits this one at commas.
    assert variables["xyChart"]["plotColorPalette"] == ", ".join(["#0102ff"] * 8)


def test_the_page_script_parses(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    (tmp_path / "page.js").write_text(DIAGRAM_JS.removeprefix("<script>").removesuffix("</script>"))
    subprocess.run([node, "--check", str(tmp_path / "page.js")], check=True)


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


def test_the_agent_is_told_how_to_colour_a_diagram():
    (section,) = re.findall(r"(?ms)^  - Colours\b.*?(?=^- )", DOC_SKILL_MD)
    assert all(f"`{name}`" in section for name in COLOR_NAMES)
    # Anywhere else a name or a `style` line is a parse error, and the agent can't see it.
    assert "only in flowchart, state, class, ER, requirement and block diagrams" in section
    for form in ("`A[Paid]:::green`", "`ORDER:::green ||--o{ ITEM : has`", "`requirement r1:::green {`",
                 "`class A:::green`", "`class A green`", "`class sg green`"):
        assert form in section
    # Unquoted, a hex colour is a YAML comment.
    assert 'pie1: "#2F6BFF"' in section and not re.search(r"pie1: #", section)
    # These change the fill alone, and the text on it stops being readable.
    assert not any(key in section for key in ("mainBkg", "nodeBorder", "stateBkg"))
    for form in ("`classDef default fill:#0B3D91,stroke:#0B3D91,color:#FFFFFF`", "`class Draft,Done own`",
                 "`actorTextColor`", "`noteTextColor`", "`rowOdd`"):
        assert form in section
    # Each of a gantt's text keys colours the names on two kinds of bars.
    assert "`taskTextColor` for the names on `taskBkgColor` and `critBkgColor`" in section
    assert "`taskTextDarkColor` for those on `activeTaskBkgColor` and `doneTaskBkgColor`" in section


def test_the_fixture_is_the_copy_cowork_pins():
    assert hashlib.sha256(_CONTRACT_BYTES).hexdigest() == _CONTRACT_SHA256


def test_the_version_settings_and_colours_are_the_contracts():
    assert MERMAID_URL == f"https://cdn.jsdelivr.net/npm/mermaid@{_CONTRACT['mermaid_version']}/dist/mermaid.min.js"
    assert CONFIG == _CONTRACT["config"]
    assert THEME_TOKENS == _CONTRACT["theme_variables"]
    assert CLASSDEF_TYPES == _CONTRACT["classdef_types"]


@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_the_palette_is_the_contracts(scheme):
    page = PAGE_PALETTES[scheme]
    assert [page[f"--series-{i}"] for i in range(1, 9)] == _CONTRACT["series"][scheme]
    assert {name: [page[t] for t in tokens] for name, tokens in COLOR_NAMES.items()} == _CONTRACT["tones"][scheme]


def test_the_frame_takes_no_room_and_never_prints():
    assert "iframe.diagram-frame{position:fixed;left:-10000px" in PAGE_CSS
    assert "@media print{iframe.diagram-frame{display:none}}" in PAGE_CSS


# GHSA-7rqq-prvp-x9jh's proof of concept. The pinned Mermaid already stops it,
# so it proves nothing about the frame; it is here as a hostile source that must
# still draw. No semicolon in it: one ends a sequence diagram's line, and the
# source would fail to parse before Mermaid draws anything.
_ADVISORY_POC = (
    "sequenceDiagram\n"
    '    participant A as Alice<img src="x" onerror="window.top.ran=1">$$\\\\text{Alice}$$\n'
    "    A->>John: Hello John, how are you?\n"
    "    Alice-)John: See you later!"
)
# The page is served as a published host serves it. Script that does run in the
# frame (a Mermaid hole not yet known) tries to reach the page, its storage and
# the network; each attempt answers "blocked" or "reached". The page removes its
# frame once it has drawn, so the check keeps it to look inside.
#
# The check also wraps the page's answer listener. Each answer from the frame is
# preceded by a forged one from another window, which the page must ignore. The
# first pass's first answer switches the page to dark and is held until the dark
# pass has drawn, so the late light picture must not replace the dark one.
_BROWSER_CHECK = r"""
const fs = require('fs');
const pw = require(process.env.COWORK_TEST_PLAYWRIGHT);
const [page_file, csp] = process.argv.slice(1);
const PNG = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=', 'base64');
(async () => {
  const out = {};
  for (const name of ['chromium', 'firefox']) {
    const browser = await pw[name].launch();
    const page = await browser.newPage();
    await page.exposeFunction('goDark', () => page.emulateMedia({ colorScheme: 'dark' }));
    await page.addInitScript(() => {
      HTMLIFrameElement.prototype.remove = function () { this.dataset.removed = 'yes'; };
      const forged = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1 1" data-forged="yes"></svg>';
      const add = window.addEventListener, drop = window.removeEventListener, wraps = new Map();
      let passes = 0;
      const darkDrawn = () => new Promise((ok) => {
        const t = setInterval(() => {
          if (document.querySelector('iframe.diagram-frame[data-removed]')) { clearInterval(t); ok(); }
        }, 20);
      });
      window.addEventListener = function (type, fn, opts) {
        if (type !== 'message' || fn.name !== 'answer') return add.call(this, type, fn, opts);
        const pass = ++passes;
        let held = false;
        const wrap = (e) => {
          if (!e.data || !e.data.id) return fn(e);
          fn({ source: window, data: { id: e.data.id, svg: forged } });
          if (pass === 1 && !held) {
            held = true;
            goDark().then(darkDrawn).then(() => fn(e));
          } else {
            fn(e);
          }
        };
        wraps.set(fn, wrap);
        return add.call(this, type, wrap, opts);
      };
      window.removeEventListener = function (type, fn, opts) { return drop.call(this, type, wraps.get(fn) || fn, opts); };
    });
    await page.route('https://doc.test/**', (r) => r.fulfill(r.request().url().endsWith('.png')
      ? { headers: { 'content-type': 'image/png' }, body: PNG }
      : { headers: { 'content-type': 'text/html; charset=utf-8', 'content-security-policy': csp },
          body: fs.readFileSync(page_file) }));
    await page.goto('https://doc.test/doc.html');
    await page.waitForFunction(() => document.querySelectorAll('iframe.diagram-frame[data-removed]').length === 2,
      null, { timeout: 30000 });
    const frame = page.frames().find((f) => f !== page.mainFrame());
    const attempts = await frame.evaluate(async () => {
      const tries = {
        page: () => parent.document.title,
        mark: () => { parent.ran = 1; return parent.ran; },
        top: () => String(top.location.href),
        cookie: () => document.cookie,
        storage: () => localStorage.length,
        fetch: () => fetch('https://cdn.jsdelivr.net/npm/mermaid@12.4.1/package.json'),
        image: () => new Promise((ok, no) => {
          const i = new Image(); i.onload = ok; i.onerror = no; i.src = 'https://doc.test/x.png';
        }),
      };
      const r = {};
      for (const [k, f] of Object.entries(tries)) {
        try { await f(); r[k] = 'reached'; } catch (e) { r[k] = 'blocked'; }
      }
      return r;
    });
    out[name] = {
      attempts,
      ...await page.evaluate(() => {
        const probe = document.body.appendChild(document.createElement('span'));
        probe.style.color = 'var(--bg)';
        const bg = getComputedStyle(probe).color;
        probe.remove();
        const imgs = [...document.querySelectorAll('figure.diagram')].map((f) => f.querySelector('img'));
        return {
          dark: matchMedia('(prefers-color-scheme:dark)').matches,
          drawn: imgs.map(Boolean),
          forged: imgs.some((i) => i && decodeURIComponent(i.src).includes('data-forged')),
          backgrounds: imgs.map((i) => i && i.style.background === bg),
        };
      }),
    };
    await browser.close();
  }
  console.log(JSON.stringify(out));
})();
"""
# A published host's policy (mindshub_services, artifact_gateway/zone_headers.py):
# the frame lives inside its sandbox.
_PUBLISHED_CSP = (
    "sandbox allow-scripts allow-same-origin allow-forms allow-popups allow-popups-to-escape-sandbox allow-modals "
    "allow-downloads; connect-src 'self' https://cdn.jsdelivr.net"
)


def _in_browsers(tmp_path, check: str, diagrams: list) -> dict[str, dict]:
    """What `check` answers for a page of these diagrams, by browser.

    Opt-in: set COWORK_TEST_PLAYWRIGHT to a playwright-core package with Chromium
    and Firefox installed (cowork's node_modules has one). Needs jsDelivr."""
    module = os.environ.get("COWORK_TEST_PLAYWRIGHT")
    node = shutil.which("node")
    if not module or not node:
        pytest.skip("COWORK_TEST_PLAYWRIGHT is not set")
    page = tmp_path / "doc.html"
    page.write_text(doc_html(_doc(diagrams)))
    done = subprocess.run([node, "-e", check, str(page), _PUBLISHED_CSP], capture_output=True, text=True, timeout=180,
                          check=True, env={**os.environ, "NODE_PATH": str(Path(module).parent)})
    return json.loads(done.stdout)


def test_a_hostile_diagram_runs_nothing_in_the_page(tmp_path):
    diagrams = [_diagram(_ADVISORY_POC, id_="b_poc"), _diagram(id_="b_flow")]
    for browser, seen in _in_browsers(tmp_path, _BROWSER_CHECK, diagrams).items():
        assert set(seen["attempts"].values()) == {"blocked"}, (browser, seen["attempts"])
        # Both drew: the payload went through Mermaid, not around it.
        assert seen["drawn"] == [True, True], browser
        assert not seen["forged"], browser
        assert seen["dark"] and seen["backgrounds"] == [True, True], (browser, seen)


# Sources drawn in one page, in light and then in dark; the check answers with
# each picture's SVG and every request that left the page. Where the style sheet
# has a say too, the SVG is also opened on its own and asked what its parts show.
_COLOUR_CHECK = r"""
const fs = require('fs');
const pw = require(process.env.COWORK_TEST_PLAYWRIGHT);
const [page_file, csp] = process.argv.slice(1);
const SHOWN = {
  all_sequence: ['rect.actor-top', 'text.actor tspan', 'rect.note', 'text.noteText'],
  all_gantt: ['rect.task0, rect.crit0', 'text.taskText:not(.activeText0, .doneText0)',
    'rect.active0, rect.done0', 'text.activeText0, text.doneText0'],
  all_er: ['.row-rect-odd path, .row-rect-even path', '.attribute-name text'],
};
(async () => {
  const out = {};
  for (const name of ['chromium', 'firefox']) {
    const browser = await pw[name].launch();
    const page = await browser.newPage();
    const outside = [];
    await page.route('https://outside.test/**', (r) => { outside.push(r.request().url()); return r.abort(); });
    await page.route('https://doc.test/**', (r) => r.fulfill({
      headers: { 'content-type': 'text/html; charset=utf-8', 'content-security-policy': csp }, body: fs.readFileSync(page_file) }));
    out[name] = { outside, shown: { light: {}, dark: {} } };
    const alone = await browser.newPage();
    for (const scheme of ['light', 'dark']) {
      await page.emulateMedia({ colorScheme: scheme });
      await page.goto('https://doc.test/doc.html');
      await page.waitForFunction(() => document.querySelectorAll('figure.diagram img').length > 0
        && !document.querySelector('iframe.diagram-frame'), null, { timeout: 30000 });
      out[name][scheme] = await page.evaluate(() => Object.fromEntries([...document.querySelectorAll('figure.diagram')].map((f) => {
        const img = f.querySelector('img');
        return [f.id.slice(4), img && decodeURIComponent(img.src.slice(img.src.indexOf(',') + 1))];
      })));
      for (const [id, parts] of Object.entries(SHOWN)) {
        await alone.setContent(out[name][scheme][`b_${id}`] || '');
        out[name].shown[scheme][id] = await alone.evaluate((all) => all.map((part) => (
          [...new Set([...document.querySelectorAll(part)].map((el) => getComputedStyle(el).fill))].filter((fill) => fill !== 'none').join())), parts);
      }
    }
    await browser.close();
  }
  console.log(JSON.stringify(out));
})();
"""
# One source for each form the skill teaches.
_NAMED = {
    "flow": "flowchart LR\n  A[Paid]:::green --> B[Ship]",
    "subgraph": "flowchart LR\n  subgraph sg[Team]\n    A --> B\n  end\n  class sg green",
    "er": "erDiagram\n  ORDER:::green ||--o{ ITEM : has",
    "requirement": "requirementDiagram\n  requirement r1:::green {\n    id: 1\n    text: Fast\n  }",
    "class": "classDiagram\n  class A:::green\n  A <|-- B",
    "state": 'stateDiagram-v2\n  state "In review" as A\n  [*] --> A\n  class A green',
    "block": "block-beta\n  A B\n  class A green",
}
_PIE = 'pie showData\n  "Tea" : 40\n  "Coffee" : 35\n  "Water" : 25'


def _front_matter(variables: str, body: str) -> str:
    return f"---\nconfig:\n  themeVariables:\n    {variables}\n---\n{body}"


# The skill's forms for every box at once. No diagram has these colours of its own.
_FILL, _INK = "#0B3D91", "#FFEEDD"
_NOTE_FILL, _NOTE_INK = "#4A1D6B", "#DDFFEE"
_DEFAULT = f"\n  classDef default fill:{_FILL},stroke:{_FILL},color:{_INK}"
_OWN = f"\n  classDef own fill:{_FILL},stroke:{_FILL},color:{_INK}"
_EVERY_BOX = {
    "all_flow": "flowchart LR\n  A[Paid] --> B[Ship]" + _DEFAULT,
    "all_class": "classDiagram\n  class A\n  A <|-- B" + _DEFAULT,
    # Every other row of an entity takes its fill from `rowOdd`, not from the class.
    "all_er": _front_matter(f'rowOdd: "{_FILL}"',
                            "erDiagram\n  ORDER {\n    int id\n    string status\n  }" + _DEFAULT),
    "all_requirement": "requirementDiagram\n  requirement r1 {\n    id: 1\n    text: Fast\n  }" + _DEFAULT,
    # A block diagram ignores `classDef default`.
    "all_block": "block-beta\n  A B" + _OWN + "\n  class A,B own",
    "all_state": "stateDiagram-v2\n  Draft --> Done" + _OWN + "\n  class Draft,Done own",
    "all_sequence": _front_matter(
        f'actorBkg: "{_FILL}"\n    actorBorder: "{_FILL}"\n    actorTextColor: "{_INK}"\n'
        f'    noteBkgColor: "{_NOTE_FILL}"\n    noteTextColor: "{_NOTE_INK}"',
        "sequenceDiagram\n  A->>B: Hello\n  Note over A,B: Later"),
    "all_gantt": _front_matter(
        "\n    ".join(f'{key}: "{colour}"' for key, colour in {
            "taskBkgColor": _FILL, "critBkgColor": _FILL, "taskTextColor": _INK,
            "activeTaskBkgColor": _NOTE_FILL, "doneTaskBkgColor": _NOTE_FILL, "taskTextDarkColor": _NOTE_INK,
        }.items()),
        "gantt\n  dateFormat YYYY-MM-DD\n  Plain :a, 2026-01-01, 9d\n  Active :active, b, after a, 9d\n"
        "  Done :done, c, after b, 9d\n  Crit :crit, d, after c, 9d"),
}
_COLOURED = {
    **_NAMED,
    **_EVERY_BOX,
    "pie": _PIE,
    "pie_own": _front_matter('pie1: "#2F6BFF"\n    pie2: "#FF8A3D"', _PIE),
    "xychart_own": _front_matter('xyChart:\n      plotColorPalette: "#2F6BFF, #FF8A3D"',
                                 "xychart-beta\n  x-axis [a, b]\n  bar [3, 5]\n  line [2, 4]"),
    "mindmap_own": _front_matter('git0: "#2F6BFF"\n    cScale1: "#FF8A3D"', "mindmap\n  root((Plan))\n    A\n    B"),
    "exact": "flowchart LR\n  A:::red --> B\n  style A fill:#BFE8CC,stroke:#1C6236,color:#0F3A1F",
    "own_class": "flowchart LR\n  A:::green --> B\n  classDef green fill:#2F6BFF",
    # Mermaid's filter lets an address through below the top level.
    "address": _front_matter('xyChart:\n      backgroundColor: "url(https://outside.test/a)"',
                             "xychart-beta\n  x-axis [a]\n  bar [3]"),
    # Mermaid would loop up to this number: a frozen tab.
    "runaway": _front_matter("THEME_COLOR_LIMIT: 1000000", "gitGraph\n  commit"),
}


def _rgb(colour: str) -> str:
    return f"rgb({', '.join(str(byte) for byte in bytes.fromhex(colour[1:]))})"


def test_colours_are_drawn_in_light_and_dark(tmp_path):
    diagrams = [_diagram(source, id_=f"b_{name}") for name, source in _COLOURED.items()]
    for browser, seen in _in_browsers(tmp_path, _COLOUR_CHECK, diagrams).items():
        assert seen["outside"] == [], browser
        for scheme in ("light", "dark"):
            drawn = {name.removeprefix("b_"): (svg or "").lower() for name, svg in seen[scheme].items()}
            assert all(drawn.values()), (browser, scheme, [n for n, svg in drawn.items() if not svg])
            fill, ink = _CONTRACT["tones"][scheme]["green"]
            for name in _NAMED:
                assert fill in drawn[name] and ink in drawn[name], (browser, scheme, name)
            slices = re.findall(r'<path[^>]*?fill="([^"]+)"[^>]*?class="piecircle"', drawn["pie"])
            assert len(set(slices)) == 3, (browser, scheme, slices)
            for name in ("pie_own", "xychart_own", "mindmap_own"):
                assert "#2f6bff" in drawn[name] and "#ff8a3d" in drawn[name], (browser, scheme, name)
            for name in _EVERY_BOX.keys() - seen["shown"][scheme].keys():
                # A style sheet can name a colour that no element takes.
                elements = re.sub(r"(?s)<style.*?</style>", "", drawn[name])
                missing = [c for c in (_FILL, _INK) if c.lower() not in elements]
                assert not missing, (browser, scheme, name, missing)
            four = [_rgb(c) for c in (_FILL, _INK, _NOTE_FILL, _NOTE_INK)]
            assert seen["shown"][scheme] == {"all_sequence": four, "all_gantt": four, "all_er": four[:2]}, (browser, scheme)
            assert "#bfe8cc" in drawn["exact"], (browser, scheme)
            assert "#2f6bff" in drawn["own_class"] and fill not in drawn["own_class"], (browser, scheme)
            assert len(drawn["runaway"]) < 100_000, (browser, scheme)
            # The address got into the drawing, so nothing fetching it means something.
            assert "outside.test" in drawn["address"], (browser, scheme)


# How far each label's middle is from its shape's, in the picture the page made.
_MIND_MAP_CHECK = r"""
const fs = require('fs');
const pw = require(process.env.COWORK_TEST_PLAYWRIGHT);
const [page_file, csp] = process.argv.slice(1);
(async () => {
  const out = {};
  for (const name of ['chromium', 'firefox']) {
    const browser = await pw[name].launch();
    const page = await browser.newPage();
    await page.route('https://doc.test/**', (r) => r.fulfill({
      headers: { 'content-type': 'text/html; charset=utf-8', 'content-security-policy': csp }, body: fs.readFileSync(page_file) }));
    out[name] = {};
    for (const scheme of ['light', 'dark']) {
      await page.emulateMedia({ colorScheme: scheme });
      await page.goto('https://doc.test/doc.html');
      await page.waitForFunction(() => document.querySelectorAll('figure.diagram img').length === 2
        && !document.querySelector('iframe.diagram-frame'), null, { timeout: 30000 });
      out[name][scheme] = await page.evaluate(() => {
        const img = document.querySelector('figure.diagram img');
        const holder = document.body.appendChild(document.createElement('div'));
        holder.innerHTML = decodeURIComponent(img.src.slice(img.src.indexOf(',') + 1));
        const middle = (part) => { const box = part.getBoundingClientRect(); return box.x + box.width / 2; };
        return Object.fromEntries([...holder.querySelectorAll('.mindmap-node')].map((node) => {
          const label = node.querySelector('text');
          return [label.textContent.trim(), Math.abs(middle(label) - middle(node.querySelector('.label-container, .node-bkg')))];
        }));
      });
    }
    await browser.close();
  }
  console.log(JSON.stringify(out));
})();
"""


def test_a_mind_maps_labels_are_in_the_middle_of_their_shapes(tmp_path):
    diagrams = [
        _diagram("mindmap\n  root((Product launch))\n    [Square]\n    (Rounded)\n    {{Hexagon}}\n    Plain", id_="b_map"),
        # Mermaid carries this layout engine itself: the frame can load nothing.
        _diagram("---\nconfig:\n  layout: elk\n---\nflowchart LR\n  A --> B", id_="b_elk"),
    ]
    for browser, seen in _in_browsers(tmp_path, _MIND_MAP_CHECK, diagrams).items():
        for scheme, nodes in seen.items():
            assert nodes.keys() == {"Product launch", "Square", "Rounded", "Hexagon", "Plain"}, (browser, scheme)
            assert all(off < 2 for off in nodes.values()), (browser, scheme, nodes)
