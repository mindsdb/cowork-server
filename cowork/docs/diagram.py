"""Mermaid diagrams on a doc's page: which blocks are diagrams, and the script that draws them.

A diagram is a ``code`` block in the ``mermaid`` language. Mermaid needs a
browser, so the page carries the source and the reader's browser draws it. The
app draws the same blocks itself (cowork, components/markdown/drawMermaid.js):
the settings, the colours and the size limit here follow that file and its
``mermaidThemeVariables``.
"""
from __future__ import annotations

from typing import Any

# The version cowork's package.json resolves to. The hash is of that exact file,
# so the two lines change together.
MERMAID_URL = "https://cdn.jsdelivr.net/npm/mermaid@11.17.2/dist/mermaid.min.js"
MERMAID_INTEGRITY = "sha384-EOXBFmc3gx5mb+vn0vPvvGqACToJD24hhacX5Yx+8NUUQrHIle/Qi5Bg9o3zKwW2"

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
# draw keeps its <pre>.
DIAGRAM_JS = r"""<script>(function(){
var d=document,root=d.documentElement,turn=0,night=matchMedia('(prefers-color-scheme:dark)');
var figures=[].map.call(d.querySelectorAll('figure.diagram'),function(el){return{el:el,source:el.textContent}})
.filter(function(f){return f.source.trim()&&new TextEncoder().encode(f.source).length<=20000});
var FONT='-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif';
var SRGB=/^color\(srgb ([\d.e+-]+) ([\d.e+-]+) ([\d.e+-]+)(?: \/ ([\d.e+-]+))?\)$/;
function plain(c){var m=SRGB.exec(c);if(!m)return c;
var rgb=[m[1],m[2],m[3]].map(function(n){return Math.round(n*255)}).join(', ');
return m[4]===undefined?'rgb('+rgb+')':'rgba('+rgb+', '+m[4]+')'}
function look(){
var probe=d.body.appendChild(d.createElement('span'));
function token(name){probe.style.color='var('+name+')';return plain(getComputedStyle(probe).color)}
var ink=token('--ink'),ink2=token('--ink-2'),ink3=token('--ink-3'),line=token('--line'),surface=token('--surface'),
surface2=token('--surface-2'),accent=token('--accent'),page=token('--bg');
probe.remove();
var scheme=getComputedStyle(root).colorScheme,dark=scheme==='dark'||(scheme!=='light'&&night.matches);
return{page:page,config:{startOnLoad:false,fontFamily:FONT,securityLevel:'strict',theme:'base',htmlLabels:false,
flowchart:{htmlLabels:false},gantt:{useWidth:648},maxTextSize:20000,suppressErrorRendering:true,
secure:['secure','securityLevel','startOnLoad','maxTextSize','suppressErrorRendering','maxEdges',
'theme','themeVariables','themeCSS','fontFamily','htmlLabels','flowchart'],
themeVariables:{darkMode:dark,background:surface2,fontFamily:FONT,primaryColor:surface,primaryTextColor:ink,
primaryBorderColor:accent,secondaryColor:surface2,tertiaryColor:surface2,lineColor:ink3,textColor:ink2,mainBkg:surface,
nodeBorder:accent,clusterBkg:surface2,clusterBorder:line,edgeLabelBackground:surface2,actorBkg:surface,
actorBorder:accent,actorTextColor:ink,signalColor:ink3,signalTextColor:ink2,noteBkgColor:surface2,noteTextColor:ink2,
noteBorderColor:line}}}}
function picture(svg,page){
var el=new DOMParser().parseFromString(svg,'text/html').querySelector('svg'),img=new Image();
var box=(el.getAttribute('viewBox')||'').split(/[\s,]+/).map(Number);
if(box[2]>0&&box[3]>0){img.width=Math.ceil(box[2]);img.height=Math.ceil(box[3]);
el.setAttribute('width',img.width);el.setAttribute('height',img.height)}
el.style.maxWidth='';
img.alt='Diagram';img.style.background=page;
img.src='data:image/svg+xml;charset=utf-8,'+encodeURIComponent(new XMLSerializer().serializeToString(el));
return img}
async function draw(){
var mine=++turn,now=look();
for(var i=0;i<figures.length;i++){
try{
mermaid.initialize(now.config);
var drawn=await mermaid.render('diagram-'+mine+'-'+i,figures[i].source);
var img=picture(drawn.svg,now.page);
await img.decode();
if(mine!==turn)return;
figures[i].el.replaceChildren(img)
}catch(e){if(mine!==turn)return}}}
function load(){
var s=d.createElement('script');
s.src='__URL__';s.integrity='__INTEGRITY__';s.crossOrigin='anonymous';
s.onload=function(){draw();night.addEventListener('change',draw)};
d.head.appendChild(s)}
if(d.readyState==='complete')load();else addEventListener('load',load);
})()</script>""".replace("__URL__", MERMAID_URL).replace("__INTEGRITY__", MERMAID_INTEGRITY)
