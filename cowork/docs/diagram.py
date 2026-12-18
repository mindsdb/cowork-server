"""Mermaid diagrams on a doc's page: which blocks are diagrams, and the script that draws them.

A diagram is a ``code`` block in the ``mermaid`` language. Mermaid needs a
browser, so the page carries the source and the reader's browser draws it, in a
sandboxed frame. The app draws the same blocks itself (cowork,
components/markdown/drawMermaid.js) with the same version, settings and
colours: tests/fixtures/docs_diagram/contract.json pins both.
"""
from __future__ import annotations

import base64
import hashlib
import json
from typing import Any

# The version cowork's package.json resolves to. The hash is of that exact file,
# so the two lines change together.
MERMAID_URL = "https://cdn.jsdelivr.net/npm/mermaid@11.17.2/dist/mermaid.min.js"
MERMAID_INTEGRITY = "sha384-EOXBFmc3gx5mb+vn0vPvvGqACToJD24hhacX5Yx+8NUUQrHIle/Qi5Bg9o3zKwW2"

# Mermaid's settings; `secure` is Mermaid's own list, then what an `init` in the
# source could restyle. `gantt` is sized for the doc's column: at Mermaid's own
# settings its text is too small there, and its dates run into each other.
CONFIG: dict[str, Any] = {
    "startOnLoad": False,
    "securityLevel": "strict",
    "theme": "base",
    "fontFamily": '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif',
    "htmlLabels": False,
    "flowchart": {"htmlLabels": False},
    "gantt": {"useWidth": 648, "axisFormat": "%m-%d"},
    "maxTextSize": 20000,
    "suppressErrorRendering": True,
    "secure": ["secure", "securityLevel", "startOnLoad", "maxTextSize", "suppressErrorRendering", "maxEdges",
               "theme", "themeVariables", "themeCSS", "fontFamily", "htmlLabels", "flowchart"],
}
# The page's colour token each of Mermaid's theme variables takes.
THEME_TOKENS: dict[str, str] = {
    "background": "--surface-2",
    "primaryColor": "--surface",
    "primaryTextColor": "--ink",
    "primaryBorderColor": "--accent",
    "secondaryColor": "--surface-2",
    "tertiaryColor": "--surface-2",
    "lineColor": "--ink-3",
    "textColor": "--ink-2",
    "mainBkg": "--surface",
    "nodeBorder": "--accent",
    "clusterBkg": "--surface-2",
    "clusterBorder": "--line",
    "edgeLabelBackground": "--surface-2",
    "actorBkg": "--surface",
    "actorBorder": "--accent",
    "actorTextColor": "--ink",
    "signalColor": "--ink-3",
    "signalTextColor": "--ink-2",
    "noteBkgColor": "--surface-2",
    "noteTextColor": "--ink-2",
    "noteBorderColor": "--line",
}

DIAGRAM_CSS = """
.tab>figure.diagram{margin:12px 0}
figure.diagram img{display:block;max-width:100%;height:auto;margin:0 auto;pointer-events:none;
-webkit-print-color-adjust:exact;print-color-adjust:exact}
iframe.diagram-frame{position:fixed;left:-10000px;top:0;width:1000px;height:1000px;border:0;visibility:hidden}
@media print{iframe.diagram-frame{display:none}}"""


def is_diagram(block: dict[str, Any]) -> bool:
    return block.get("type") == "code" and str(block.get("language") or "").strip().lower() == "mermaid"


def has_diagram(doc: dict[str, Any]) -> bool:
    """Whether the page has anything to draw."""
    return any(is_diagram(b) and (b.get("code") or "").strip() for t in doc["tabs"] for b in t["blocks"])


# Mermaid runs in a frame of its own: sandboxed without allow-same-origin, so
# its origin is opaque and nothing in it can reach the page, its storage or
# its comment layer. Its policy lets it load only this script and Mermaid, and
# fetch nothing, so a source can't reach another host either. Mermaid's strict
# mode has let script through before; here such a script runs in the frame.
# The frame answers only its parent, and sends back the SVG as text.
_FRAME_JS = (
    "(function(){var busy=Promise.resolve();"
    "function post(m){parent.postMessage(m,'*')}"
    "function draw(m){if(!window.mermaid)return post({id:m.id});"
    "mermaid.initialize(m.config);"
    "return mermaid.render('d'+m.id,m.source).then(function(r){post({id:m.id,svg:r.svg})},function(){post({id:m.id})})}"
    "addEventListener('message',function(e){if(e.source!==parent||!e.data||!e.data.id)return;"
    "var m=e.data;busy=busy.then(function(){return draw(m)})});"
    "addEventListener('load',function(){post({ready:!!window.mermaid})})})()"
)
FRAME_POLICY = (
    "default-src 'none'; "
    f"script-src 'sha256-{base64.b64encode(hashlib.sha256(_FRAME_JS.encode()).digest()).decode()}' {MERMAID_URL}; "
    "style-src 'unsafe-inline'; img-src data:; font-src data:"
)
FRAME_HTML = (
    f'<!DOCTYPE html><html><head><meta charset="utf-8">'
    f'<meta http-equiv="Content-Security-Policy" content="{FRAME_POLICY}">'
    f"<script>{_FRAME_JS}</script>"
    f'<script src="{MERMAID_URL}" integrity="{MERMAID_INTEGRITY}" crossorigin="anonymous"></script>'
    "</head><body></body></html>"
)

# Added after the window's load event: a frame added earlier would hold load and
# DOMContentLoaded until the CDN answers, and the comment layer and the view
# statistics wait for those. A figure whose source does not draw keeps its <pre>,
# and so does one over `maxTextSize` bytes. The page reads its colours itself
# and turns the SVG into an image without ever putting it into its document.
DIAGRAM_JS = r"""<script>(function(){
var CONFIG=__CONFIG__,TOKENS=__TOKENS__,FRAME=__FRAME__;
var d=document,root=d.documentElement,turn=0,seq=0,frame,waiting={},night=matchMedia('(prefers-color-scheme:dark)');
var figures=[].map.call(d.querySelectorAll('figure.diagram'),function(el){return{el:el,source:el.textContent}})
.filter(function(f){return f.source.trim()&&new TextEncoder().encode(f.source).length<=CONFIG.maxTextSize});
var SRGB=/^color\(srgb ([\d.e+-]+) ([\d.e+-]+) ([\d.e+-]+)(?: \/ ([\d.e+-]+))?\)$/;
function plain(c){var m=SRGB.exec(c);if(!m)return c;
var rgb=[m[1],m[2],m[3]].map(function(n){return Math.round(n*255)}).join(', ');
return m[4]===undefined?'rgb('+rgb+')':'rgba('+rgb+', '+m[4]+')'}
function look(){
var probe=d.body.appendChild(d.createElement('span'));
function token(name){probe.style.color='var('+name+')';return plain(getComputedStyle(probe).color)}
var scheme=getComputedStyle(root).colorScheme,dark=scheme==='dark'||(scheme!=='light'&&night.matches);
var colours={darkMode:dark,fontFamily:CONFIG.fontFamily},page=token('--bg');
for(var name in TOKENS)colours[name]=token(TOKENS[name]);
probe.remove();
return{page:page,config:Object.assign({},CONFIG,{themeVariables:colours})}}
function picture(svg,page,source){
var el=new DOMParser().parseFromString(svg,'text/html').querySelector('svg'),img=new Image();
var box=(el.getAttribute('viewBox')||'').split(/[\s,]+/).map(Number);
if(box[2]>0&&box[3]>0){img.width=Math.ceil(box[2]);img.height=Math.ceil(box[3]);
el.setAttribute('width',img.width);el.setAttribute('height',img.height)}
el.style.maxWidth='';
img.alt='Diagram: '+source;img.style.background=page;
img.src='data:image/svg+xml;charset=utf-8,'+encodeURIComponent(new XMLSerializer().serializeToString(el));
return img}
function render(source,config){return new Promise(function(done){var id=++seq;waiting[id]=done;
frame.contentWindow.postMessage({id:id,source:source,config:config},'*')})}
async function draw(){
var mine=++turn,now=look();
for(var i=0;i<figures.length&&mine===turn;i++){
var drawn=await render(figures[i].source,now.config);
if(typeof drawn.svg!=='string')continue;
try{
var img=picture(drawn.svg,now.page,figures[i].source);
await img.decode();
if(mine===turn)figures[i].el.replaceChildren(img)
}catch(e){}}}
addEventListener('message',function(e){
if(!frame||e.source!==frame.contentWindow||!e.data)return;
var m=e.data;
if('ready' in m){if(m.ready){draw();night.addEventListener('change',draw)}return}
var done=waiting[m.id];if(done){delete waiting[m.id];done(m)}});
function load(){
frame=d.createElement('iframe');
frame.className='diagram-frame';frame.setAttribute('sandbox','allow-scripts');
frame.setAttribute('aria-hidden','true');frame.tabIndex=-1;frame.srcdoc=FRAME;
d.body.appendChild(frame)}
if(d.readyState==='complete')load();else addEventListener('load',load);
})()</script>""".replace("__CONFIG__", json.dumps(CONFIG)).replace("__TOKENS__", json.dumps(THEME_TOKENS)).replace(
    # The frame's page sits in a string in this script: no `</script>` may end it early.
    "__FRAME__", json.dumps(FRAME_HTML).replace("</", "<\\/"))
