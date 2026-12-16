"""Mermaid diagrams on a doc's page: which blocks are diagrams, and the script that draws them.

A diagram is a ``code`` block in the ``mermaid`` language. Mermaid needs a
browser, so the page carries the source and the reader's browser draws it. The
app draws the same blocks itself (cowork, components/markdown/drawMermaid.js)
with the same version, settings and colours:
tests/fixtures/docs_diagram/contract.json pins both.
"""
from __future__ import annotations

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

# While Mermaid draws, its scratch node is a child of <body>, which is a flex row
# on a page with tabs. A source that waits for a slow outside image would shrink
# the content column for that time, so the node is taken out of the flow.
DIAGRAM_CSS = """
body>[id^=ddiagram-]{position:absolute;top:0;left:0;width:100%;visibility:hidden;pointer-events:none}
.tab>figure.diagram{margin:12px 0}
figure.diagram img{display:block;max-width:100%;height:auto;margin:0 auto;pointer-events:none;
-webkit-print-color-adjust:exact;print-color-adjust:exact}"""


def is_diagram(block: dict[str, Any]) -> bool:
    return block.get("type") == "code" and str(block.get("language") or "").strip().lower() == "mermaid"


def has_diagram(doc: dict[str, Any]) -> bool:
    """Whether the page has anything to draw."""
    return any(is_diagram(b) and (b.get("code") or "").strip() for t in doc["tabs"] for b in t["blocks"])


# Added after the window's load event: a script in the page, even a deferred one,
# would hold load and DOMContentLoaded until the CDN answers, and the comment
# layer and the view statistics wait for those. A figure whose source does not
# draw keeps its <pre>. So does one over `maxTextSize` bytes, and one with an image
# shape: the picture could not show the image, and Mermaid waits for it with no
# limit, holding up every diagram after it.
DIAGRAM_JS = r"""<script>(function(){
var CONFIG=__CONFIG__,TOKENS=__TOKENS__;
var d=document,root=d.documentElement,turn=0,night=matchMedia('(prefers-color-scheme:dark)');
var figures=[].map.call(d.querySelectorAll('figure.diagram'),function(el){return{el:el,source:el.textContent}})
.filter(function(f){return f.source.trim()&&!/@\{[^}]*\bimg["']?\s*:/.test(f.source)&&new TextEncoder().encode(f.source).length<=CONFIG.maxTextSize});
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
async function draw(){
var mine=++turn,now=look();
mermaid.initialize(now.config);
for(var i=0;i<figures.length&&mine===turn;i++){
try{
var drawn=await mermaid.render('diagram-'+mine+'-'+i,figures[i].source);
var img=picture(drawn.svg,now.page,figures[i].source);
await img.decode();
if(mine===turn)figures[i].el.replaceChildren(img)
}catch(e){}}}
function load(){
var s=d.createElement('script');
s.src='__URL__';s.integrity='__INTEGRITY__';s.crossOrigin='anonymous';
s.onload=function(){draw();night.addEventListener('change',draw)};
d.head.appendChild(s)}
if(d.readyState==='complete')load();else addEventListener('load',load);
})()</script>""".replace("__CONFIG__", json.dumps(CONFIG)).replace(
    "__TOKENS__", json.dumps(THEME_TOKENS)).replace("__URL__", MERMAID_URL).replace("__INTEGRITY__", MERMAID_INTEGRITY)
