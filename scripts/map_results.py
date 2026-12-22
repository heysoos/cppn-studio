"""Prints the numbers for out/map/results.md: a table row per run, with the Image goal's result scored by the same map."""
import json, re, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent / "src")]
from cppn_studio.document.model import Objective
from cppn_studio.train import maps as M
OUT = Path(__file__).parent.parent / "out" / "map"; R = OUT / "runs"

def load(p, n): return torch.from_numpy(np.asarray(Image.open(p).convert("RGBA").resize((n, n), Image.LANCZOS)).copy()).float() / 255

def rescored(r, picture):
    n = (r["train"] or {}).get("resolution", 192)
    o = Objective(id="m", **{**r["goal"], "map_floor": 1.0})
    return float(M.score(load(picture, n), M.target_maps(load(OUT / "targets" / f"{r['target']}.png", n), o), o, sign=1.0)[0])

def colour_shift(a, b):
    """How far the picture's colours moved: mean distance between the two sorted colour histograms, 0 to 1."""
    x, y = (torch.sort(load(p, 192)[..., :3].reshape(-1, 3), 0).values for p in (a, b)); return float((x - y).abs().mean())

if __name__ == "__main__":
    for f in sorted(R.glob("*.json")):
        r = json.loads(f.read_text()); tag, k = r["name"].split(".")[0], r["name"].split(".")[-1]
        if not re.match(sys.argv[1], r["name"]) or not r["scores"]: continue
        s = r["scores"]; reach = lambda v: next((str(i) for i, x in enumerate(s) if x >= v), "-")
        img, before = R / f"image.{r['target']}.{k}.png", R / f"{r['name']}.before.png"
        print(f"| {r['name']} | {s[0]:.2f} → {s[-1]:.2f} | {reach(.5)} | {reach(.75)} | {rescored(r, img) if img.exists() else float('nan'):.2f} | {colour_shift(before, R / (r['name'] + '.png')):.2f} | {colour_shift(before, img) if img.exists() else float('nan'):.2f} | {r['sec_per_step'] * 1000:.0f} |")
