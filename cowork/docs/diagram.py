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
MERMAID_URL = "https://cdn.jsdelivr.net/npm/mermaid@12.4.1/dist/mermaid.min.js"
MERMAID_INTEGRITY = "sha384-z0cuOi4jvuyyFKlaE/uufTDT1IuX+FasUgwIYWcQpTQbzihEruzZs4waB7YMxREO"

# Mermaid's settings; `secure` is Mermaid's own list, then a number Mermaid loops
# up to while it draws, then what an `init` in the source could restyle. The list
# holds at every depth, so inside `themeVariables` too. `gantt` is sized for
# the doc's column: at Mermaid's own settings its text is too small there, and its
# dates run into each other.
#
# From `layout` to `themeCSS`: Mermaid 12 changed its defaults, and these keep a
# diagram's shape as its author saw it. Mind maps and swimlanes name their own
# layout, as they would take the general one. `themeCSS` hides a line that
# Mermaid's classic look draws under a mind map's plain nodes.
CONFIG: dict[str, Any] = {
    "startOnLoad": False,
    "securityLevel": "strict",
    "theme": "base",
    "fontFamily": '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif',
    "htmlLabels": False,
    "layout": "dagre",
    "look": "classic",
    "flowchart": {"htmlLabels": False, "minNodeWidth": 0, "wrappingWidth": 200},
    "state": {"minNodeWidth": 0, "wrappingWidth": 200},
    "mindmap": {"layout": "cose-bilkent"},
    "swimlane": {"layout": "swimlane"},
    "themeCSS": ".mindmap-node line{stroke-width:0}",
    "gantt": {"useWidth": 648, "axisFormat": "%m-%d"},
    "maxTextSize": 20000,
    "suppressErrorRendering": True,
    "secure": ["secure", "securityLevel", "startOnLoad", "maxTextSize", "suppressErrorRendering", "maxEdges",
               "THEME_COLOR_LIMIT", "theme", "themeCSS", "fontFamily", "htmlLabels", "flowchart"],
}


def _series(i: int, share: int = 100) -> str:
    """The i-th chart colour, or that share of it over the page's surface."""
    token = f"--series-{i % 8 + 1}"
    return token if share == 100 else f"color-mix(in srgb, var({token}) {share}%, var(--surface))"


# What each of Mermaid's theme variables takes: a colour token of the page, a
# `color-mix()` of tokens, a list of tokens, or a value of Mermaid's own.
THEME_TOKENS: dict[str, Any] = {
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
    # 60% leaves the text on a colour at 4.5:1 or better in the built-in doc
    # themes, except on a timeline's events, which Mermaid brightens in dark. A
    # journey's text is the fainter --ink-2, so its colours are fainter too.
    **{f"pie{i + 1}": _series(i, 60) for i in range(12)},
    **{f"cScale{i}": _series(i, 60) for i in range(12)},
    **{f"cScaleLabel{i}": "--ink" for i in range(12)},
    **{f"cScaleInv{i}": "--ink-3" for i in range(12)},
    **{f"git{i}": _series(i, 60) for i in range(8)},
    **{f"gitBranchLabel{i}": "--ink" for i in range(8)},
    **{f"fillType{i}": _series(i, 40) for i in range(8)},
    "pieOpacity": "1",
    "pieStrokeColor": "--surface",
    "pieOuterStrokeColor": "--surface",
    "pieSectionTextColor": "--ink",
    "pieLegendTextColor": "--ink-2",
    "pieTitleTextColor": "--ink-2",
    "taskBkgColor": "--surface",
    "taskBorderColor": "--accent",
    "taskTextColor": "--ink",
    "taskTextDarkColor": "--ink",
    "taskTextLightColor": "--ink",
    "taskTextOutsideColor": "--ink-2",
    "doneTaskBkgColor": "--surface-2",
    "doneTaskBorderColor": "--ink-3",
    "activeTaskBkgColor": _series(0, 60),
    "activeTaskBorderColor": _series(0),
    "critBkgColor": _series(7, 60),
    "critBorderColor": _series(7),
    "gridColor": "--line",
    # Every key of Mermaid's base theme: one left out gets a fixed dark colour.
    "xyChart": {
        "backgroundColor": "--surface-2",
        "titleColor": "--ink",
        "dataLabelColor": "--ink",
        "legendTextColor": "--ink-2",
        **{f"{axis}{part}Color": token for axis in ("xAxis", "yAxis")
           for part, token in (("Title", "--ink-2"), ("Label", "--ink-2"), ("Tick", "--ink-3"), ("Line", "--ink-3"))},
        "plotColorPalette": [_series(i) for i in range(8)],
    },
}
# The colour names a source can use as a class (`A:::green`): the page's tokens
# for the fill, then for the border and the text.
COLOR_NAMES: dict[str, list[str]] = {
    name: [f"--{name}-bg", f"--{name}"] for name in ("green", "red", "yellow", "blue", "purple", "gray")}
# Mermaid's ids of the diagrams whose `classDef` takes a fill.
CLASSDEF_TYPES = ["flowchart-v2", "flowchart-elk", "swimlane", "stateDiagram", "classDiagram", "er", "requirement",
                  "block", "treemap"]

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
#
# `named` adds a `classDef` line for each colour name the source uses and does
# not define itself. It runs after `initialize`: Mermaid knows no diagram types
# before that. cowork does the same (components/markdown/mermaidColors.js).
_FRAME_JS = (
    "(function(){var names={},most=0,types=" + js_string(CLASSDEF_TYPES) + ";"
    "function named(s){var type,own=[],found,out=s;try{type=mermaid.detectType(s)}catch(e){return s}"
    "if(types.indexOf(type)<0)return s;"
    r"var def=/(?:^|;)[ \t]*classdef[ \t]+([\w-]+(?:[ \t]*,[ \t]*[\w-]+)*)/gim;"
    "while(found=def.exec(s))found[1].split(',').forEach(function(n){own.push(n.trim())});"
    r"for(var n in names)if(own.indexOf(n)<0&&new RegExp('\\b'+n+'\\b').test(s))"
    r"out+='\nclassDef '+n+' fill:'+names[n][0]+',stroke:'+names[n][1]+',color:'+names[n][1];"
    "return out.length<=most?out:s}"
    "addEventListener('message',function(e){if(e.source!==parent||!e.data)return;var m=e.data;"
    "if(m.code){var s=document.createElement('script');s.textContent=m.code;document.head.appendChild(s);"
    "if(window.mermaid)mermaid.initialize(m.config);names=m.names;most=m.config.maxTextSize;return}"
    "if(!window.mermaid)return parent.postMessage({id:m.id},'*');"
    "mermaid.render('d'+m.id,named(m.source)).then(function(r){parent.postMessage({id:m.id,svg:r.svg},'*')},"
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
# into its document. Where Mermaid splits a value at commas, a colour goes as hex.
DIAGRAM_JS = r"""<script>(function(){
var CONFIG=__CONFIG__,TOKENS=__TOKENS__,NAMES=__NAMES__,FRAME=__FRAME__,SRC=__SRC__,INTEGRITY=__INTEGRITY__;
var d=document,root=d.documentElement,turn=0,code,night=matchMedia('(prefers-color-scheme:dark)');
var figures=[].map.call(d.querySelectorAll('figure.diagram'),function(el){return{el:el,source:el.textContent}})
.filter(function(f){return f.source.trim()&&new TextEncoder().encode(f.source).length<=CONFIG.maxTextSize});
var SRGB=/^color\(srgb ([\d.e+-]+) ([\d.e+-]+) ([\d.e+-]+)(?: \/ ([\d.e+-]+))?\)$/;
function plain(c){var m=SRGB.exec(c);if(!m)return c;
var rgb=[m[1],m[2],m[3]].map(function(n){return Math.round(n*255)}).join(', ');
return m[4]===undefined?'rgb('+rgb+')':'rgba('+rgb+', '+m[4]+')'}
function hex(c){var m=/^rgba?\((\d+), (\d+), (\d+)/.exec(c);
return m?'#'+m.slice(1,4).map(function(n){return (+n+256).toString(16).slice(1)}).join(''):c}
function look(){
var probe=d.body.appendChild(d.createElement('span'));
function colour(css){probe.style.color=css;return plain(getComputedStyle(probe).color)}
function token(name){return colour('var('+name+')')}
function value(v){
if(Array.isArray(v))return v.map(function(x){return hex(value(x))}).join(', ');
if(typeof v==='object'){var o={};for(var k in v)o[k]=value(v[k]);return o}
return v.slice(0,2)==='--'?token(v):v.slice(0,10)==='color-mix('?colour(v):v}
var scheme=getComputedStyle(root).colorScheme,dark=scheme==='dark'||(scheme!=='light'&&night.matches);
var colours={darkMode:dark,fontFamily:CONFIG.fontFamily},page=token('--bg'),names={};
for(var name in TOKENS)colours[name]=value(TOKENS[name]);
for(name in NAMES)names[name]=NAMES[name].map(function(t){return hex(token(t))});
probe.remove();
return{page:page,names:names,config:Object.assign({},CONFIG,{themeVariables:colours})}}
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
w.postMessage({code:text,config:now.config,names:now.names},'*');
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
for _name, _value in (
    ("CONFIG", CONFIG),
    ("TOKENS", THEME_TOKENS),
    ("NAMES", COLOR_NAMES),
    ("FRAME", FRAME_HTML),
    ("SRC", MERMAID_URL),
    ("INTEGRITY", MERMAID_INTEGRITY),
):
    DIAGRAM_JS = DIAGRAM_JS.replace(f"__{_name}__", js_string(_value))
