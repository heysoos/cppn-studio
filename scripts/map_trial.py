"""Trial runs of the Map goal prototype (train/maps.py), through the app's Session and Trainer, on the CPU.

    PYTHONPATH=src CUDA_VISIBLE_DEVICES=-1 python scripts/map_trial.py sheet
    ... map_trial.py run NAME TARGET START STEPS '{"map_from": ..., "map_to": ...}' ['{"lr": ...}'] [--image] [--anchor W]
Each run leaves out/map/runs/NAME.{png,json,pt}; a run that is already there is skipped.
"""
from __future__ import annotations
import json, math, random, sys, tempfile, time
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from cppn_studio.app.session import Session
from cppn_studio.net.coords import canvas_region
from cppn_studio.render.layer import render_layer
from cppn_studio.train import maps as M
import dataclasses

torch.set_num_threads(6)
OUT = Path(__file__).parent.parent / "out" / "map"
SHOW, RES = 448, 192
F = "C:/Windows/Fonts/"


def text_target(n=1024):
    im = Image.new("RGBA", (n, n), (255, 255, 255, 0)); d = ImageDraw.Draw(im)
    f = ImageFont.truetype(F + "ariblk.ttf", 400)
    d.text((n / 2, n / 2), "FOX", font=f, anchor="mm", fill=(255, 255, 255, 255)); return im


def portrait(n=1024):
    """A shaded head and shoulders, lit from the left, on a mid-dark ground."""
    y, x = np.mgrid[0:n, 0:n] / n * 2 - 1
    ell = lambda cx, cy, rx, ry, soft=0.03: 1 / (1 + np.exp((np.sqrt(((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2) - 1) / soft))
    img = 0.28 + 0.08 * x
    def lay(img, mask, tone): return img * (1 - mask) + tone * mask
    img = lay(img, ell(0, 1.12, 0.85, 0.52), 0.42 - 0.25 * x)          # shoulders
    img = lay(img, ell(0, -0.22, 0.56, 0.66), 0.06)                     # hair
    img = lay(img, ell(0, 0.55, 0.2, 0.3), 0.5 - 0.5 * x)               # neck
    img = lay(img, ell(0, 0.0, 0.43, 0.58), np.clip(0.78 - 0.75 * x - 0.12 * y, 0.12, 1))  # face
    img = lay(img, ell(0, -0.62, 0.4, 0.22, 0.12), 0.07)                # fringe
    for s in (-1, 1):
        img = lay(img, 0.85 * ell(0.18 * s, -0.2, 0.13, 0.028, 0.2), 0.05)      # brows
        img = lay(img, 0.9 * ell(0.18 * s, -0.07, 0.1, 0.05, 0.12), 0.93 - 0.3 * (s > 0))  # eyes
        img = lay(img, ell(0.18 * s, -0.07, 0.045, 0.048, 0.12), 0.02)
    img = lay(img, 0.55 * ell(0.07, 0.1, 0.05, 0.16, 0.3), 0.2)         # nose shadow
    img = lay(img, 0.9 * ell(0, 0.33, 0.16, 0.045, 0.2), 0.12)          # mouth
    a = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(np.dstack([a, a, a, np.full_like(a, 255)]))


def cat(n=1024):
    """A cat's head, flat shapes: outlines to land on."""
    im = Image.new("RGBA", (n, n), (235, 235, 235, 255)); d = ImageDraw.Draw(im); s = n / 1024; ink = (35, 35, 35, 255)
    P = lambda *p: [(a * s, b * s) for a, b in p]
    d.polygon(P((215, 520), (205, 130), (450, 300)), fill=ink); d.polygon(P((809, 520), (819, 130), (574, 300)), fill=ink)
    d.ellipse([190 * s, 250 * s, 834 * s, 860 * s], fill=ink)
    for c in (365, 659):
        d.ellipse([(c - 85) * s, 440 * s, (c + 85) * s, 590 * s], fill=(235, 235, 235, 255)); d.ellipse([(c - 25) * s, 445 * s, (c + 25) * s, 585 * s], fill=ink)
    d.polygon(P((465, 650), (559, 650), (512, 710)), fill=(235, 235, 235, 255))
    return im


def swirl(n=1024):
    """Stripes that turn round two centres, like a fingerprint."""
    y, x = np.mgrid[0:n, 0:n] / n * 2 - 1
    r1, r2 = np.hypot(x + 0.4, y + 0.35), np.hypot(x - 0.42, y - 0.4)
    v = (0.5 + 0.5 * np.cos(2 * math.pi * 5 * np.minimum(r1, r2)) ) * 255
    v = np.asarray(Image.fromarray(v.astype(np.uint8)).filter(ImageFilter.GaussianBlur(6)))
    return Image.fromarray(np.dstack([v, v, v, np.full_like(v, 255)]))


TARGETS = {"text": text_target, "portrait": portrait, "cat": cat, "swirl": swirl}
STARTS = {"default-3": ("default", 3), "default-8": ("default", 8), "default-21": ("default", 21)}


def session(start):
    tmp = Path(tempfile.mkdtemp(prefix="maptrial"))
    s = Session(torch.device("cpu"), tmp / "work", tmp / "home", seed=4)
    lid = s.doc.layers[0].id
    s.apply({"op": "set_canvas", "props": {"width_px": 512, "height_px": 512}})
    name, seed = STARTS.get(start, (start, None))
    recipe = next(p for p in s.presets.list() if p["name"] == name)  # sent whole, as the UI sends it
    props = {k: v for k, v in recipe["net"].items() if k != "seed"}
    s.apply({"op": "apply_preset", "id": lid, "name": name, "props": props, **({"z": recipe["z"]} if recipe.get("z") else {})})
    if seed is not None:
        s.apply({"op": "reseed", "id": lid, "seed": seed})
    return s, next(l for l in s.doc.layers if l.id == lid)


@torch.no_grad()
def picture(s, layer, n=SHOW):
    out = render_layer(layer, s.doc.canvas, canvas_region(s.doc.canvas, n, n), s.ctx)
    return out.clamp(0, 1)


def save(t, path):
    a = t[..., :3] * t[..., 3:4] if t.shape[-1] == 4 else t
    Image.fromarray((a.clamp(0, 1) * 255).byte().numpy()).save(path)


def run(name, target, start, steps, goal, train=None, anchor=0.0, snaps=()):
    out = OUT / "runs" / name
    done = Path(str(out) + ".json")
    if done.exists():
        return json.loads(done.read_text())
    tf = OUT / "targets" / f"{target}.png"
    if not tf.exists(): TARGETS[target]().save(tf)
    s, layer = session(start)
    asset = s.import_asset(tf.read_bytes(), tf.name)["id"]
    save(picture(s, layer), str(out) + ".before.png")
    objs = [{"id": "g", "kind": "map", "asset": asset, **goal}]
    if anchor: objs.append({"id": "anchor", "kind": "anchor", "weight": anchor})
    s.apply({"op": "set_train", "id": layer.id, "props": {"resolution": RES, "max_steps": 0 if snaps else steps, "objectives": objs, **(train or {})}})
    torch.manual_seed(1); random.seed(1)
    s.train_start(layer.id); t = s.trainer; t0 = time.perf_counter()
    for n in snaps:  # what the picture was on the way, in a run that is not stopped by a score or a limit
        while t.status == "running" and t.step < n: s.train_run(30.0, until_step=n)
        save(picture(s, layer), f"{out}.at{n}.png")
    while t.status == "running" and not snaps: s.train_run(30.0)
    took = time.perf_counter() - t0
    after = picture(s, layer); save(after, str(out) + ".png")
    img = Image.open(tf).convert("RGBA").resize((SHOW, SHOW), Image.LANCZOS)
    rec = {"name": name, "target": target, "start": start, "steps": t.step, "sec_per_step": took / max(1, t.step), "goal": goal, "train": train, "anchor": anchor,
           "message": t.message, "loss": [round(h[1], 5) for h in t.history], "scores": [round(float(v), 4) for v in t.map_scores.get("g", [])],
           "contrast": round(float(after[..., :3].mean(-1).std()), 4)}
    done.write_text(json.dumps(rec))
    sc = rec["scores"]
    print(name, "score", (sc[0], sc[-1]) if sc else "-", "loss", rec["loss"][-1], f"{rec['sec_per_step']*1000:.0f} ms/step", t.message, "contrast", rec["contrast"], flush=True)
    return rec


def label(im, text, size=20):
    d = ImageDraw.Draw(im); f = ImageFont.truetype(F + "segoeui.ttf", size); d.text((8, 6), text, font=f, fill="white", stroke_width=3, stroke_fill="black"); return im


def sheet(files, path, cols, size=224):
    rows = math.ceil(len(files) / cols); W = Image.new("RGB", (cols * size, rows * size), "white")
    for i, (p, text) in enumerate(files):
        W.paste(label(Image.open(p).convert("RGB").resize((size, size), Image.LANCZOS), text, 14), (i % cols * size, i // cols * size))
    W.save(path)


if __name__ == "__main__":
    if sys.argv[1] == "sheet":
        fs = []
        for k, f in TARGETS.items():
            p = OUT / "targets" / f"{k}.png"; f().save(p)
            im = Image.new("RGBA", (1024, 1024), (90, 60, 60, 255)); im.alpha_composite(Image.open(p).convert("RGBA")); q = OUT / "runs" / f"_t_{k}.png"; im.convert("RGB").save(q); fs.append((q, k))
        from cppn_studio.app.presets import _trained
        for st in [*STARTS, *_trained()]:
            s, l = session(st); q = OUT / "runs" / f"_s_{st.replace('/', '-')}.png"; save(picture(s, l, 224), q); fs.append((q, f"{st} {l.net.activation} {l.net.widths[:3]}{'a' if l.net.alpha else ''}{len(l.effects)}"))
        sheet(fs, OUT / "runs" / "_sheet.png", 7)
    if sys.argv[1] == "batch":  # a file of {"name", "target", "start", "steps", "goal", "train", "anchor"}, one JSON a line
        for line in Path(sys.argv[2]).read_text().splitlines():
            if line.strip(): run(**json.loads(line))
    if sys.argv[1] == "look":  # look OUT COLS NAME...: the pictures of runs side by side
        fs = []
        for n in sys.argv[4:]:
            p = OUT / "runs" / f"{n}.png"
            if p.exists():
                j = OUT / "runs" / f"{n}.json"; r = json.loads(j.read_text()) if j.exists() else {"scores": []}
                fs.append((p, n + (f"  {r['scores'][0]:.2f}>{r['scores'][-1]:.2f}" if r["scores"] else "")))
        sheet(fs, OUT / "runs" / sys.argv[2], int(sys.argv[3]), 300)
