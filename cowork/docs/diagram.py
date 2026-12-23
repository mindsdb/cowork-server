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
from typing import Any

from cowork.services.preview_shim import js_string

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


# Mermaid runs in a frame of its own, sandboxed without allow-same-origin: its
# origin is opaque, so nothing in it can read or change the page, its storage or
# its cookies. Mermaid's strict mode has let script through before; such a
# script would run in the frame. The frame's policy runs only its own script and
# the pinned Mermaid, and loads nothing, so a diagram can't pull an image or a
# font from another host; script in the frame could still navigate the frame
# itself. The page fetches Mermaid itself and hands the frame its text: Chrome
# keeps nothing an opaque origin downloads, and would fetch it on every view.
# The frame answers only its parent, with each SVG as text.
_FRAME_JS = (
    "(function(){addEventListener('message',function(e){if(e.source!==parent||!e.data)return;var m=e.data;"
    "if(m.code){var s=document.createElement('script');s.textContent=m.code;document.head.appendChild(s);"
    "if(window.mermaid)mermaid.initialize(m.config);return}"
    "if(!window.mermaid)return parent.postMessage({id:m.id},'*');"
    "mermaid.render('d'+m.id,m.source).then(function(r){parent.postMessage({id:m.id,svg:r.svg},'*')},"
    "function(){parent.postMessage({id:m.id},'*')})})})()"
)
FRAME_POLICY = (
    "default-src 'none'; "
    f"script-src 'sha256-{base64.b64encode(hashlib.sha256(_FRAME_JS.encode()).digest()).decode()}' '{MERMAID_INTEGRITY}'; "
    "style-src 'unsafe-inline'; img-src data:; font-src data:"
)
FRAME_HTML = (
    f'<!DOCTYPE html><html><head><meta charset="utf-8">'
    f'<meta http-equiv="Content-Security-Policy" content="{FRAME_POLICY}">'
    f"<script>{_FRAME_JS}</script></head><body></body></html>"
)

# Started after the window's load event: a fetch or a frame started earlier would
# hold load and DOMContentLoaded until the CDN answers, and the comment layer and
# the view statistics wait for those. Each drawing pass (the first, and each
# switch between light and dark) gets a new frame, removed when the pass ends, so
# no process stays behind for a page that only reads. A figure whose source does
# not draw keeps its <pre>, and so does one over `maxTextSize` bytes. The page
# reads its colours itself and turns each SVG into an image without putting it
# into its document.
DIAGRAM_JS = r"""<script>(function(){
var CONFIG=__CONFIG__,TOKENS=__TOKENS__,FRAME=__FRAME__,SRC=__SRC__,INTEGRITY=__INTEGRITY__;
var d=document,root=d.documentElement,turn=0,code,night=matchMedia('(prefers-color-scheme:dark)');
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
function newFrame(){return new Promise(function(ready){
var f=d.createElement('iframe');
f.className='diagram-frame';f.setAttribute('sandbox','allow-scripts');
f.setAttribute('aria-hidden','true');f.tabIndex=-1;f.onload=function(){ready(f)};f.srcdoc=FRAME;
d.body.appendChild(f)})}
async function draw(){
var mine=++turn,now=look(),text;
try{text=await code}catch(e){return}
var f=await newFrame(),w=f.contentWindow,seq=0,waiting={};
function answer(e){var done=e.source===w&&e.data&&waiting[e.data.id];if(done){delete waiting[e.data.id];done(e.data)}}
addEventListener('message',answer);
w.postMessage({code:text,config:now.config},'*');
try{
for(var i=0;i<figures.length&&mine===turn;i++){
var drawn=await new Promise(function(done){waiting[++seq]=done;w.postMessage({id:seq,source:figures[i].source},'*')});
if(typeof drawn.svg!=='string')continue;
try{
var img=picture(drawn.svg,now.page,figures[i].source);
await img.decode();
if(mine===turn)figures[i].el.replaceChildren(img)
}catch(e){}}
}finally{removeEventListener('message',answer);f.remove()}}
function load(){
code=fetch(SRC,{integrity:INTEGRITY,mode:'cors',credentials:'omit'})
.then(function(r){if(!r.ok)throw new Error(r.status);return r.text()});
draw();night.addEventListener('change',draw)}
if(d.readyState==='complete')load();else addEventListener('load',load);
})()</script>"""
for _name, _value in (("CONFIG", CONFIG), ("TOKENS", THEME_TOKENS), ("FRAME", FRAME_HTML), ("SRC", MERMAID_URL),
                      ("INTEGRITY", MERMAID_INTEGRITY)):
    DIAGRAM_JS = DIAGRAM_JS.replace(f"__{_name}__", js_string(_value))
