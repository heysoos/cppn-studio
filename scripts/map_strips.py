"""The trial's strips: one PNG per pairing in out/map, a row per starting network."""
import json, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, str(Path(__file__).parent))
from map_jobs import P
OUT = Path(__file__).parent.parent / "out" / "map"; R = OUT / "runs"
STARTS = {"def": "Default shape, seed 3", "def21": "Default shape, seed 21", "fla": "Preset: Flanders Fields", "hyp": "Preset: Hypnosis"}
TITLE = {"text-detail": "Target opacity, layer detail", "bright-detail": "Target brightness, layer detail", "bright-colour": "Target brightness, layer colour", "edges-edges": "Target edges, layer edges (scored place by place)", "direction": "Target stripe angle, layer stripe angle", "bright-local": "Target brightness, layer brightness (scored place by place)"}
W, G, C = 1080, 8, 263
font = lambda n, b=False: ImageFont.truetype("C:/Windows/Fonts/" + ("segoeuib.ttf" if b else "segoeui.ttf"), n)

def pic(p, size=C):
    im = Image.open(p).convert("RGBA").resize((size, size), Image.LANCZOS); bg = Image.new("RGBA", im.size, (96, 96, 96, 255)); bg.alpha_composite(im); return bg.convert("RGB")

def strip(pairing):
    target = P[pairing][0]; rows = list(STARTS); H = 100 + len(rows) * (C + 40)
    im = Image.new("RGB", (W, H), (28, 28, 28)); d = ImageDraw.Draw(im)
    d.text((G, 6), TITLE[pairing], font=font(34, True), fill="white")
    for c, h in enumerate(("Target", "Before", "Map", "Image goal (today)")): d.text((G + c * (C + G - 2), 60), h, font=font(25), fill=(240, 170, 60) if c == 2 else (190, 190, 190))
    for r, k in enumerate(rows):
        y = 98 + r * (C + 40); run = R / f"map.{pairing}.{k}.json"
        if not run.exists(): continue
        j = json.loads(run.read_text())
        for c, p in enumerate((OUT / "targets" / f"{target}.png", R / f"map.{pairing}.{k}.before.png", R / f"map.{pairing}.{k}.png", R / f"image.{target}.{k}.png")):
            if p.exists(): im.paste(pic(p), (G + c * (C + G - 2), y))
        d.text((G, y + C + 3), f"{STARTS[k]}   score {j['scores'][0]:.2f} → {j['scores'][-1]:.2f}   {j['steps']} steps", font=font(22), fill=(215, 215, 215))
    im.save(OUT / f"{list(P).index(pairing) + 1}-{pairing}.png")

def compare(name, title, cells, cols, size=263):
    """A labelled sheet of single runs: cells are (run, label)."""
    rows = -(-len(cells) // cols); im = Image.new("RGB", (G + cols * (size + G), 60 + rows * (size + 38)), (28, 28, 28)); d = ImageDraw.Draw(im)
    d.text((G, 8), title, font=font(30, True), fill="white")
    for i, (run, text) in enumerate(cells):
        x, y = G + i % cols * (size + G), 58 + i // cols * (size + 38)
        if (R / f"{run}.png").exists(): im.paste(pic(R / f"{run}.png", size), (x, y))
        js = R / f"{run}.json"
        if js.exists():
            s = json.loads(js.read_text())["scores"]; text += f"  {s[-1]:.2f}" if s else ""
        d.text((x, y + size + 2), text, font=font(20), fill=(215, 215, 215))
    im.save(OUT / f"{name}.png")

if __name__ == "__main__":
    for p in P: strip(p)
