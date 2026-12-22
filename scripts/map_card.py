"""The Map goal's card, mocked up from the real Train tab (captured into out/map/card) and a real run.

    python scripts/map_card.py RUN      -> out/map/card.html
"""
import base64, colorsys, io, json, re, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from cppn_studio.document.model import Objective
from cppn_studio.train import maps as M

ROOT = Path(__file__).parent.parent; OUT = ROOT / "out" / "map"; CARD = OUT / "card"; N = 192
name = sys.argv[1]; run = json.loads((OUT / "runs" / f"{name}.json").read_text()); goal = run["goal"]
load = lambda p: torch.from_numpy(np.asarray(Image.open(p).convert("RGBA").resize((N, N), Image.LANCZOS)).copy()).float() / 255
target, made = load(OUT / "targets" / f"{run['target']}.png"), load(OUT / "runs" / f"{name}.png")

def uri(a, size=112, kind="PNG"):
    b = io.BytesIO(); Image.fromarray(a).resize((size, size), Image.LANCZOS).save(b, kind); return f"data:image/{kind.lower()};base64," + base64.b64encode(b.getvalue()).decode()

def show(m, kind):
    if kind == "direction":
        a = (torch.atan2(m[1], m[0]) / (2 * np.pi) % 1).numpy(); v = m[2].sqrt(); v = (v / v.quantile(0.98)).clamp(0, 1).numpy()
        return (np.dstack([v * (0.6 + 0.4 * np.cos(2 * np.pi * (a - k / 3))) for k in range(3)]) * 255).astype(np.uint8)
    lo, hi = (0.0, 1.0) if kind in "rgba" else (float(m.quantile(0.02)), float(m.quantile(0.98)))
    g = ((m - lo) / max(hi - lo, 1e-3)).clamp(0, 1).numpy(); return (np.dstack([g] * 3) * 255).astype(np.uint8)

KINDS = [("brightness", "Brightness"), ("colour", "Colour"), ("saturation", "Saturation"), ("a", "Opacity"), ("edges", "Edges"), ("detail", "Detail"), ("direction", "Direction"), ("r", "Red"), ("g", "Green"), ("b", "Blue")]
sc = goal.get("map_scale", 0.01)
opaque = float(target[..., 3].min()) > 0.99
data = {"kinds": KINDS, "from": {}, "to": {}, "score": {}, "curve": run["scores"][:: max(1, len(run["scores"]) // 150)], "steps": run["steps"], "goal": goal["map_goal"], "f": goal["map_from"], "t": goal["map_to"], "reach": goal.get("map_reach", "global"), "sign": goal.get("map_sign", "either")}
for k, _ in KINDS:
    data["from"][k], data["to"][k] = uri(show(M.feature(target, k, sc), k)), uri(show(M.feature(made, k, sc), k))
for f, _ in KINDS:
    for t, _ in KINDS:
        if (f == "direction") != (t == "direction"): continue
        for reach in ("global", "local"):
            o = Objective(id="m", kind="map", map_from=f, map_to=t, map_reach=reach, map_scale=sc)
            data["score"][f"{f}>{t}>{reach}"] = round(float(M.score(made, M.target_maps(target, o), o, sign=1.0)[0]), 3)

data["flat"] = {}
for k, why in (("colour", "The target has no colour."), ("saturation", "The target has no colour."), ("a", "The target is solid everywhere.")):
    if float(M.feature(target, k, sc).std()) < 0.01: data["flat"][k] = why
css = (CARD / "app.css").read_text(encoding="utf-8")
def font(m):
    f = ROOT / "src/cppn_studio/app/static" / m[1].lstrip("/"); return f'url("data:font/woff2;base64,{base64.b64encode(f.read_bytes()).decode()}")' if f.exists() else m[0]
css = re.sub(r'url\("(/assets/[^"]+)"\)', font, css)
side = (CARD / "side.html").read_text(encoding="utf-8")
ic = lambda d, s=16: f'<svg class="ui-icon" width="{s}" height="{s}" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{d}</svg>'
MAPICON = ic('<rect x="1.5" y="4.500" width="5" height="7" rx="1"/><rect x="9.500" y="4.500" width="5" height="7" rx="1"/><path d="M4 8h7.500M9.800 6.300 11.500 8 9.800 9.700"/>', 14)
trash = re.search(r'<button type="button" class="icon-button" aria-label="Remove this goal".*?</button>', side, re.S)[0]
meter = lambda id, label, value, f, d, helptext: f'<div class="meter-row" id="{id}" role="slider" tabindex="0" data-help="{helptext}" data-help-name="{label}" data-help-keys="Drag · Right-click resets" style="--f:{f};--d:{d}"><span class="meter-name">{label}</span><span class="meter-value">{value}</span></div>'
SIGN = {"positive": ("Same", '<path d="M2 13 14 3"/>'), "negative": ("Opposite", '<path d="M2 3 14 13"/>'), "either": ("Either", '<path d="M2 13 14 3M2 3 14 13" stroke-dasharray="2 2.200"/>')}
sign = "".join(f'<button type="button" data-v="{k}" data-help="{h}" data-help-name="{n}"><i class="kit-icon">{ic(d, 22)}</i><span>{n}</span></button>' for (k, (n, d)), h in zip(SIGN.items(), ("More of From gives more of To.", "More of From gives less of To.", "Takes the way the layer already leans, then keeps to it.")))
card = f'''<div class="kit-goal-settings"><div class="kit-goal-head" data-help="Makes one quality of the layer follow one quality of the target. The colours and pattern stay the layer's own." data-help-name="Image map"><i class="kit-dot" style="background:var(--c-cat-pixels)"></i><span class="kit-card-title">Image map</span><span class="kit-goal-loss" data-help="How strongly the layer follows the target now: 0 not at all, 1 exactly." data-help-name="Score"><i class="kit-series" style="background:var(--c-series-1)"></i>score <b id="now"></b></span><label class="toggle"><input type="checkbox" checked><span>On</span></label>{trash}</div>
<div class="objective-body"><div class="placement"><button type="button" class="placement-canvas" style="width:76px;height:76px" data-help="Choose a different image." data-help-name="Image"><img src="{uri((target[..., :3] * target[..., 3:4] * 255).byte().numpy(), 152)}"></button><dl class="placement-facts"><dt>Image</dt><dd>{run['target']}.png</dd><dt>Canvas</dt><dd>512 × 512</dd><dt>Trains at</dt><dd>192 × 192</dd></dl></div>
<div class="objective-fields">
<div class="map-pair" data-help="Left: what is read from the target. Right: the same places on the layer now. Trained, they look alike." data-help-name="Maps"><figure><img id="pf"><figcaption>Target <b id="nf"></b></figcaption></figure>{ic('<path d="M2 8h11M9.500 4.500 13 8l-3.500 3.500"/>')}<figure><img id="pt"><figcaption>Layer <b id="nt"></b></figcaption></figure></div>
{meter("weight", "Weight", "1", 0.5, 0.5, "How much this goal counts against the others. The bar on its card shows it.")}
<div class="kit-block"><div class="kit-label">From target</div><div class="kit-tiles map-tiles" id="from"></div></div>
<div class="kit-block"><div class="kit-label">To layer</div><div class="kit-tiles map-tiles" id="to"></div></div>
<div class="map-hue" id="hue" data-help="The hue that counts as most. Its opposite counts as least." data-help-name="Hue"><span>Hue</span><i class="map-strip"><i></i></i></div>
{meter("scale", "Scale", "1%", 0.4, 0.4, "The size edges, detail and direction are read at, as a share of the canvas. Smaller follows finer shapes.")}
<div class="kit-block"><div class="kit-label">Follow</div><div class="kit-tiles" id="sign" style="--n:3">{sign}</div></div>
<div class="kit-block"><div class="kit-label">Reach</div><div class="kit-tiles" id="reach" style="--n:2"><button type="button" data-v="global" data-help="One score for the whole picture: overall light and dark areas count most." data-help-name="Whole"><i class="kit-icon"><i class="map-reach"><i style="inset:0"></i></i></i><span>Whole</span></button><button type="button" data-v="local" data-help="A score around every place: outlines and small shapes count as much as large ones." data-help-name="Local"><i class="kit-icon"><i class="map-reach"><i class="win"></i></i></i><span>Local</span></button></div></div>
{meter("window", "Window", "10%", 0.5, 0.5, "The size of a neighbourhood. Smaller cares about fine shapes only, larger about the layout too.")}
{meter("enough", "Enough", "", goal["map_goal"], 0.85, "The score at which the goal stops pulling. Lower keeps more of the layer's own look.")}
<div class="kit-block"><div class="kit-label">Placement</div><div class="kit-chips" style="--n:3"><button type="button" aria-selected="true"><span>Fill</span></button><button type="button"><span>Fit</span></button><button type="button"><span>Stretch</span></button></div></div>
<div class="goal-chart"><div class="kit-label">Score<span id="key"></span></div><svg class="goal-chart-plot" id="chart" width="100%" height="72" data-help="How strongly the layer follows the target over the run. At the line, Enough, the goal stops pulling." data-help-name="Score"></svg></div>
</div></div></div>'''
i = side.index('<div class="kit-goal-settings"'); side = side[:i] + card + "</section></div></div></div></div></div></aside>"
side = re.sub(r'<div class="run-top">.*?(?=<section class="section"><header class="section-head"><h3[^>]*>Goals)', "", side, flags=re.S)
side = re.sub(r'(<span class="kit-goal-name"[^>]*>)Image', r"\1Image map", side)
side = re.sub(r'(<i class="kit-goal-thumb"[^>]*)>', lambda m: f'<i class="kit-goal-thumb" style="background:center/cover url({uri((target[..., :3] * target[..., 3:4] * 255).byte().numpy(), 152)})">', side, count=1)
side = re.sub(r'(<i class="kit-goal-badge"[^>]*>)<svg.*?</svg>', lambda m: m[1] + MAPICON, side, flags=re.S)
side = side[side.index('<div class="rail-tab"'):]
side = side.replace("</section></div></div></div></div></div></aside>", "</section></div></div>")
extra = '''html,body{height:auto!important;overflow:auto!important;margin:0}body{background:var(--c-well)}
.mock{width:min(400px,100vw);margin:0 auto;background:var(--c-panel,var(--c-bench))}.mock .rail-tab{height:auto}.mock .rail-body{overflow:visible;padding-bottom:60px}
.map-pair{display:grid;grid-template-columns:1fr 16px 1fr;gap:6px;align-items:center;color:var(--c-ink-faint);margin:4px 0}.map-pair figure{margin:0}.map-pair img{display:block;width:100%;aspect-ratio:1;border-radius:2px;background:var(--c-well)}.map-pair figcaption{font-size:var(--fs-small);margin-top:3px;white-space:nowrap}.map-pair b{color:var(--c-ink);font-weight:var(--fw-normal);text-transform:lowercase}
.map-tiles{grid-template-columns:repeat(auto-fill,minmax(54px,1fr))!important}.map-tiles span{font-size:10px;letter-spacing:-.01em}.map-tiles button{padding:3px 1px 2px!important}.map-tiles i{display:block;height:var(--tile-pic);margin:0 2px;border-radius:2px;background:center/cover}
.map-tiles button[disabled]{opacity:.4}
.map-hue{display:flex;align-items:center;gap:8px;padding:8px 8px 2px;color:var(--c-ink-dim)}.map-strip{position:relative;flex:1;height:10px;border-radius:5px;background:linear-gradient(90deg,red,#ff0,lime,cyan,blue,#f0f,red)}.map-strip i{position:absolute;left:0;top:-2px;width:10px;height:10px;border:2px solid var(--c-ink);border-radius:50%}
.map-reach{position:relative;display:block;width:24px;height:20px;border:1px solid var(--c-ink-faint);border-radius:2px;overflow:hidden}.map-reach>i{position:absolute;background:var(--c-accent);opacity:.7}.map-reach .win{width:9px;height:9px;border-radius:50%;left:7px;top:5px}
#helpbar{position:fixed;bottom:0;left:50%;transform:translateX(-50%);width:min(400px,100vw);box-sizing:border-box;height:52px;padding:8px 12px;background:var(--c-bench);border-top:1px solid var(--c-line);font-size:var(--fs-small);color:var(--c-ink-dim)}#helpbar b{color:var(--c-ink)}
@media print{#helpbar{display:none}}'''
js = '''const D=__DATA__,$=s=>document.querySelector(s),S={f:D.f,t:D.t,reach:D.reach,sign:D.sign,enough:D.goal},NAME=Object.fromEntries(D.kinds);
const HELP={brightness:'Light and dark.',colour:'How close the colour is to one hue.',saturation:'How strong the colour is.',a:'How solid it is.',edges:'Outlines: how sharply the picture changes.',detail:'Fine texture: how busy the pattern is.',direction:'Which way lines and stripes run. Pairs only with itself.',r:'The red channel.',g:'The green channel.',b:'The blue channel.'};
for(const side of ['from','to'])for(const [k,n] of D.kinds){const b=document.createElement('button');b.type='button';b.dataset.v=k;b.dataset.helpName=n;b.dataset.help=HELP[k];b.innerHTML=`<i style="background-image:url(${D[side][k]})"></i><span>${n}</span>`;$('#'+side).append(b);b.onclick=()=>{const key=side==='from'?'f':'t',o=key==='f'?'t':'f';if(k==='direction')S.f=S.t='direction';else{if(S[o]==='direction')S[o]='brightness';S[key]=k}draw()}}
for(const [k,why] of Object.entries(D.flat)){const b=$(`#from [data-v=${k}]`);b.disabled=true;b.dataset.help=why}
$('#to [data-v=a]').disabled=true;$('#to [data-v=a]').dataset.help='This layer has no transparency: set its output to RGBA in the Network tab.';
for(const g of ['sign','reach'])for(const b of $('#'+g).children)b.onclick=()=>{S[g]=b.dataset.v;draw()};
const fmt={weight:v=>(10**(6*v-3)).toPrecision(2)*1+'',scale:v=>(100*.002*50**v).toFixed(1)+'%',window:v=>Math.round(100*.02*25**v)+'%',enough:v=>v.toFixed(2)};
for(const id in fmt){const m=$('#'+id),d=+m.style.getPropertyValue('--d'),set=v=>{v=Math.max(0,Math.min(1,v));m.style.setProperty('--f',v);m.querySelector('.meter-value').textContent=fmt[id](v);if(id==='enough'){S.enough=v;draw()}};m.set=set;m.onpointerdown=e=>{if(e.button)return;m.setPointerCapture(e.pointerId);const r=m.getBoundingClientRect(),go=e=>set((e.clientX-r.left)/r.width);go(e);m.onpointermove=go;m.onpointerup=()=>m.onpointermove=null};m.oncontextmenu=e=>{e.preventDefault();set(d)}}
function draw(){for(const [g,v] of [['from',S.f],['to',S.t],['sign',S.sign],['reach',S.reach]])for(const b of $('#'+g).children)b.setAttribute('aria-selected',b.dataset.v===v);
$('#pf').src=D.from[S.f];$('#pt').src=D.to[S.t];$('#nf').textContent=NAME[S.f];$('#nt').textContent=NAME[S.t];
const sized=['edges','detail','direction'];$('#scale').hidden=!sized.includes(S.f)&&!sized.includes(S.t);$('#scale').style.display=$('#scale').hidden?'none':'';$('#hue').style.display=S.f==='colour'||S.t==='colour'?'':'none';const dir=S.f==='direction';$('#window').style.display=S.reach==='local'&&!dir?'':'none';$('#reach').parentElement.style.display=dir?'none':'';
const trained=S.f===D.f&&S.t===D.t&&S.reach===D.reach,r=D.score[`${S.f}>${S.t}>${S.reach}`],now=S.sign==='negative'?-r:S.sign==='either'?Math.abs(r):r;$('#now').textContent=(trained?D.curve.at(-1):now).toFixed(2);
const c=$('#chart'),w=c.clientWidth,h=72,f=14,y=v=>3+(h-f-3)*(1-Math.max(0,Math.min(1,v)));let s=`<line x1="0" x2="${w}" y1="${y(0)}" y2="${y(0)}" stroke="var(--c-line)"/><line x1="0" x2="${w}" y1="${y(S.enough)}" y2="${y(S.enough)}" stroke="var(--c-ink-dim)" stroke-dasharray="4 3"/>`;
if(trained)s+=`<path fill="none" stroke="var(--c-series-1)" stroke-width="1.5" d="M${D.curve.map((v,i)=>`${(i/(D.curve.length-1)*w).toFixed(1)} ${y(v).toFixed(1)}`).join('L')}"/>`;
s+=`<text x="3" y="${h-3}">0 steps</text><text x="${w-3}" y="${h-3}" text-anchor="end">${D.steps}</text>`;c.innerHTML=s;$('#key').textContent=trained?`enough ${S.enough.toFixed(2)}`:'not trained on this pair'}
$('#enough').set(D.goal);for(const id of ['scale','window'])$('#'+id).set(+$('#'+id).style.getPropertyValue('--f'));draw();
document.addEventListener('pointerover',e=>{const h=e.target.closest('[data-help]');$('#helpbar').innerHTML=h?`<b>${h.dataset.helpName||''}.</b> ${h.dataset.help}`:''});'''.replace("__DATA__", json.dumps(data))
(OUT / "card.html").write_text(f'<!DOCTYPE html><html lang="en" data-theme="darkroom"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Map goal card</title><style>{css}\n{extra}</style></head><body><div class="mock hover-body tab-body">{side}</div><div id="helpbar"></div><script>{js}</script></body></html>', encoding="utf-8")
print("card.html", (OUT / "card.html").stat().st_size)
