"""How long everything the engine does takes, dearest first: training, renders, effects, export,
previews over the socket, and single edits.

    python scripts/bench_app.py                              every section
    python scripts/bench_app.py train render                 some of them
    python scripts/bench_app.py --json out/perf/now.json --against out/perf/before.json
    python scripts/bench_app.py train --versus ../old/src    two versions, in turns

Compare versions with --versus: a laptop's card slows by half or more once it is hot, so numbers
from two separate runs can differ for no other reason.

Runs on the graphics card when there is one (`--device cpu` for the CPU), in short bursts, in a
scratch folder. BENCH_SRC names another copy's `src`, to compare two versions with one script.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import math
import os
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, os.environ.get("BENCH_SRC") or str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

VIEW = (2560, 1440)  # what a maximised window on a 1440p screen asks for, about
RESULTS: dict[str, float] = {}  # name -> value; ms unless the name ends in "/s"
AGAINST: dict[str, float] = {}
ONLY = ""  # measure only what has this in its name
DEFAULT = [512, 128, 64, 32, 16, 16, 3]


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def report(name: str, value: float) -> None:
    RESULTS[name] = value
    line = f"  {name:58s} {value:9.2f} {'' if name.endswith('/s') else 'ms'}"
    before = AGAINST.get(name)
    if before:
        gain = value / before if name.endswith("/s") else before / max(value, 1e-9)
        line += f"   was {before:9.2f}   {gain:5.2f}x"
    print(line, flush=True)


def timed(name: str, fn, repeat: int = 7, warm: int = 2) -> None:
    if ONLY not in name:
        return
    for _ in range(warm):
        fn()
    times = []
    for _ in range(repeat):
        sync()
        start = time.perf_counter()
        fn()
        sync()
        times.append((time.perf_counter() - start) * 1000)
    report(name, statistics.median(times))


def photo(w: int = 1600, h: int = 1200, alpha: bool = False) -> bytes:
    """A picture with structure at every size, so nothing compresses or trains trivially."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32) / h
    noise = np.random.default_rng(0).normal(0, 0.04, (h, w, 3))
    rgb = np.stack([0.5 + 0.5 * np.sin(9 * x + 4 * np.sin(5 * y)), 0.5 + 0.5 * np.cos(14 * y * x), np.hypot(x - 0.6, y - 0.5)], -1) + noise
    out = (rgb.clip(0, 1) * 255).astype(np.uint8)
    if alpha:
        a = (np.hypot(x - 0.66, y - 0.5) < 0.3).astype(np.uint8) * 255
        out = np.dstack([out, a])
    buf = io.BytesIO()
    Image.fromarray(out).save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def new_session(device, root: Path, w: int = 3000, h: int = 2000):
    from cppn_studio.app.session import Session

    s = Session(device, root / f"work{time.time_ns()}", root / "home", seed=4)
    s.apply({"op": "set_canvas", "props": {"width_px": w, "height_px": h}})
    return s


def bytes_of(t: torch.Tensor) -> bytes:
    from cppn_studio.app.server import _to_bytes

    return _to_bytes(t)


# ------------------------------------------------------------------ sections


def bench_train(device, root: Path) -> None:
    from cppn_studio.train.losses import vgg_weights_present

    image = {"id": "g", "kind": "image"}
    runs: list[tuple[str, dict, dict, list, list]] = [
        # name, network, training, goals, effects
        ("default net, 256", {}, {}, [image], []),
        ("default net, 512", {}, {"resolution": 512}, [image], []),
        ("small net, 128", {"widths": [64, 64, 64]}, {"resolution": 128}, [image], []),
        ("wide net, 512", {"widths": [512] * 4}, {"resolution": 512}, [image], []),
        ("fourier, 512", {"fourier": True, "fourier_mode": "gaussian"}, {"resolution": 512}, [image], []),
        ("sine, 512", {"widths": [256] * 4, "activation": "sine"}, {"resolution": 512}, [image], []),
        ("oklab, 512", {"output": "oklab"}, {"resolution": 512}, [image], []),
        ("smoothed (ema), 256", {}, {"ema": 0.99}, [image], []),
        ("structure (ssim), 512", {}, {"resolution": 512}, [{**image, "metric": "ssim"}], []),
        ("mix pixels + gradient, 512", {}, {"resolution": 512}, [{**image, "mix_gradient": 1}], []),
        ("mix gradient + laplacian, 512", {}, {"resolution": 512}, [{**image, "mix_pixels": 0, "mix_gradient": 1, "mix_laplacian": 1}], []),
        ("mix wide edges, 512", {}, {"resolution": 512}, [{**image, "mix_gradient": 1, "mix_size": 0.05}], []),
        ("spectral, 512", {}, {"resolution": 512}, [{"id": "g", "kind": "spectral"}], []),
        ("scatter, 512", {}, {"resolution": 512, "sampling": "scatter"}, [image], []),
        ("patches, 256", {}, {"sampling": "patches"}, [image], []),
        ("image + anchor, 512", {}, {"resolution": 512}, [image, {"id": "a", "kind": "anchor", "weight": 0.1}], []),
        ("through blur and glow, 512", {}, {"resolution": 512}, [image], ["blur", "glow"]),
    ]
    if vgg_weights_present():
        runs.append(("style, 256", {}, {}, [{"id": "g", "kind": "style"}], []))
    for name, net, train, goals, effects in runs:
        if ONLY not in f"train {name}":
            continue
        s = new_session(device, root, 1500, 1500)
        layer = s.doc.layers[0].id
        s.apply({"op": "set_net", "id": layer, "props": {"widths": DEFAULT, **net}})
        asset = s.import_asset(photo(), "photo.png")["id"]
        goals = [{**g, **({} if g["kind"] == "anchor" else {"asset": asset})} for g in goals]
        for kind in effects:
            s.apply({"op": "add_effect", "id": layer, "kind": kind})
        s.apply({"op": "set_train", "id": layer, "props": {"resolution": 256, "sampling": "grid", "preview_every": 20, "objectives": goals, **train}})
        s.train_start(layer)
        if s.trainer.status != "running":
            print("  !", name, s.trainer.message)
            continue
        until = time.perf_counter() + 0.6
        while time.perf_counter() < until:
            s.train_run(0.04)
        steps, slices, start = 0, [], time.perf_counter()
        while time.perf_counter() - start < 1.5 and s.trainer.status == "running":
            t = time.perf_counter()
            steps += s.train_run(0.04)["steps"]
            slices.append(time.perf_counter() - t)
        sync()
        report(f"train {name}: steps/s", steps / (time.perf_counter() - start))
        if s.trainer.message:
            print("  !", s.trainer.message)
        s.train_stop()
        s.release_memory()


def bench_render(device, root: Path) -> None:
    from cppn_studio.net.coords import canvas_region
    from cppn_studio.render.layer import render_layer, render_mask

    s = new_session(device, root, 2560, 1440)
    cppn = s.doc.layers[0].id
    asset = s.import_asset(photo(4000, 3000), "photo.png")["id"]
    small = s.import_asset(photo(800, 600, alpha=True), "cut.png")["id"]
    region = canvas_region(s.doc.canvas, *VIEW)
    base = {"widths": DEFAULT, "activation": "tanh", "fourier": False, "output": "rgb", "inputs": ["x", "y", "r"], "image_inputs": [], "alpha": False}
    nets = {
        "default": {},
        "tiny [16,16,3]": {"widths": [16, 16, 3]},
        "wide 4x512": {"widths": [512] * 4},
        "fourier": {"fourier": True},
        "sine 4x256": {"widths": [256] * 4, "activation": "sine"},
        "mfn 4x256": {"widths": [256] * 4, "activation": "mfn"},
        "hsv": {"output": "hsv"},
        "oklab": {"output": "oklab"},
        "mono oklab gradient": {"output": "mono", "gradient_space": "oklab", "gradient": [[0, "#102040"], [0.5, "#ff8040"], [1, "#ffffff"]]},
        "8 expressions": {"inputs": ["x", "y", "r", "a", "sin(x*5)", "cos(y*5)", "x*y", "gauss(r)"]},
        "image input": {"image_inputs": [{"asset": asset, "gain": 1.0}]},
    }
    for name, props in nets.items():
        s.apply({"op": "set_net", "id": cppn, "props": {**base, **props}})
        layer = s.find_layer(cppn)
        timed(f"render {VIEW[0]}x{VIEW[1]} {name}", lambda: bytes_of(render_layer(layer, s.doc.canvas, region, s.ctx)), repeat=5, warm=1)
    s.apply({"op": "set_net", "id": cppn, "props": base})
    layer = s.find_layer(cppn)
    thumb = canvas_region(s.doc.canvas, 96, 54)
    timed("render 96x54 thumbnail", lambda: bytes_of(render_layer(layer, s.doc.canvas, thumb, s.ctx)), repeat=15)
    image = s.find_layer(s.apply({"op": "add_image", "asset": asset}))
    timed("render image layer", lambda: bytes_of(render_layer(image, s.doc.canvas, region, s.ctx)))
    text = s.find_layer(s.apply({"op": "add_text", "props": {"text": "Performance\nreview", "size": 96}}))
    timed("render text layer", lambda: bytes_of(render_layer(text, s.doc.canvas, region, s.ctx)))
    fill = s.find_layer(s.apply({"op": "add_pixels"}))
    timed("render pixel layer", lambda: bytes_of(render_layer(fill, s.doc.canvas, region, s.ctx)))
    s.apply({"op": "set_mask", "id": cppn, "mask": {"asset": small, "channel": "alpha"}})
    layer = s.find_layer(cppn)
    timed("render mask", lambda: bytes_of(render_mask(layer, s.doc.canvas, region, s.ctx)))


def bench_effects(device, root: Path) -> None:
    from cppn_studio.composite.compositor import effected
    from cppn_studio.effects.base import Space, short_side
    from cppn_studio.effects.registry import active_effects, effects
    from cppn_studio.net.coords import canvas_region
    from cppn_studio.render.layer import render_layer

    s = new_session(device, root, 2560, 1440)
    cppn = s.doc.layers[0].id
    region = canvas_region(s.doc.canvas, *VIEW)
    rgba = render_layer(s.doc.layers[0], s.doc.canvas, region, s.ctx)
    for kind in effects():
        made = s.apply({"op": "add_effect", "id": cppn, "kind": kind})
        layer = s.find_layer(cppn)
        fx = active_effects(layer)
        if fx:
            with torch.inference_mode():
                timed(f"effect {kind}", lambda: effected(rgba, layer, fx, Space(region, layer.transform, short_side(s.doc.canvas))), repeat=5, warm=1)
        s.apply({"op": "remove_effect", "id": cppn, "effect": made})


def layered(device, root: Path, w: int, h: int, n: int = 3):
    """A document of `n` networks of blend modes, a masked image, text and an effect."""
    s = new_session(device, root, w, h)
    s.apply({"op": "set_net", "id": s.doc.layers[0].id, "props": {"widths": DEFAULT}})
    for i in range(n - 1):
        new = s.apply({"op": "add_cppn", "preset": "default", "seed": i})
        s.apply({"op": "set_layer", "id": new, "props": {"blend": ["multiply", "screen", "overlay"][i % 3], "opacity": 0.7}})
    s.apply({"op": "add_effect", "id": s.doc.layers[0].id, "kind": "blur"})
    asset = s.import_asset(photo(1600, 1200, alpha=True), "cut.png")["id"]
    s.apply({"op": "add_image", "asset": asset})
    s.apply({"op": "add_text", "props": {"text": "Title", "size": 72}})
    return s


def bench_export(device, root: Path) -> None:
    from cppn_studio.export.export import export_document
    from cppn_studio.export.options import ExportOptions

    s = layered(device, root, 3000, 2000)
    for name, fmt, w, h, ss in (("png8 6000x4000", "png8", 6000, 4000, 1), ("tiff16 6000x4000", "tiff16", 6000, 4000, 1), ("png8 3000x2000, 2x supersampled", "png8", 3000, 2000, 2)):
        path = root / ("out.png" if fmt == "png8" else "out.tif")
        opts = ExportOptions(width=w, height=h, dpi=300, format=fmt, supersample=ss)
        timed(f"export {name}", lambda: export_document(s.doc, s.ctx, path, opts), repeat=2, warm=0)


def bench_edits(device, root: Path) -> None:
    s = layered(device, root, 3000, 2000, n=12)
    first, n = s.doc.layers[0].id, [0]

    def step(cmd, gesture=None):
        def go():
            n[0] += 1
            s.apply(cmd(n[0]), gesture)
        return go

    timed("edit opacity (drag)", step(lambda i: {"op": "set_layer", "id": first, "props": {"opacity": 0.5 + 0.001 * (i % 400)}}, "g1"), repeat=25)
    timed("edit transform (drag)", step(lambda i: {"op": "set_layer", "id": first, "props": {"transform": {"tx": 0.001 * i}}}, "g2"), repeat=25)
    timed("edit latent value (drag)", step(lambda i: {"op": "set_z", "id": first, "z": [0.001 * i] * 16}, "g3"), repeat=25)
    timed("edit weight (drag)", step(lambda i: {"op": "scale_weights", "id": first, "column": 1, "neuron": 0, "factor": 1 + 0.001 * i}, "g4"), repeat=15)
    timed("edit seed", step(lambda i: {"op": "reseed", "id": first, "seed": i}), repeat=15)
    timed("state report", lambda: json.dumps(s.state()), repeat=25)

    def undo_redo():
        s.undo()
        s.redo()

    timed("undo and redo", undo_redo, repeat=15)
    pixels = s.apply({"op": "add_pixels"})
    line = [[-1.2 + 2.4 * i / 60, 0.3 * math.sin(i / 8)] for i in range(61)]
    for size in (0.03, 0.3):
        stroke = {"op": "paint", "points": line, "size": size, "colour": "#ff4400", "seed": 1, "tip": {"shape": "round", "hardness": 0.5}}
        timed(f"stroke on pixels, size {size}", step(lambda i: {**stroke, "id": pixels, "on": "layer", "seed": i}), repeat=7)
        timed(f"stroke on mask, size {size}", step(lambda i: {**stroke, "id": first, "on": "mask", "erase": bool(i % 2), "seed": i}), repeat=7)
    box = {"shape": "ellipse", "box": [-0.6, -0.6, 0.6, 0.6]}
    timed("fill a selection", step(lambda i: {"op": "fill", "id": pixels, "on": "layer", "colour": f"#{i % 256:02x}8040", "selection": box}), repeat=7)
    timed("duplicate a network", step(lambda i: {"op": "duplicate_layer", "id": first}), repeat=3)
    path = root / "bench.cppn"
    timed("save project", lambda: s.save(path), repeat=3, warm=1)
    timed("open project", lambda: s.open(path), repeat=3, warm=1)


class Client:
    """A window, as the engine sees one: a real socket to a real server."""

    def __init__(self, ws):
        self.ws, self.req, self.seq = ws, 0, 0

    async def next(self) -> dict:
        data = await asyncio.wait_for(self.ws.recv(), 60)
        if isinstance(data, bytes):
            (n,) = struct.unpack_from("<I", data)
            return {"type": "frame", **json.loads(data[4 : 4 + n]), "bytes": len(data) - 4 - n}
        return json.loads(data)

    async def until(self, wanted) -> dict:
        while not wanted(msg := await self.next()):
            pass
        return msg

    async def render(self, layer: str, region: dict) -> float:
        """Seconds to the finished picture."""
        self.req += 1
        req, start = self.req, time.perf_counter()
        await self.ws.send(json.dumps({"type": "render", "layer": layer, "kind": "layer", "region": region, "req": req}))
        await self.until(lambda m: m["type"] in ("frame", "render_none") and m.get("req") == req and m.get("final", True))
        return time.perf_counter() - start

    async def cmd(self, cmd: dict, gesture: str | None = None) -> float:
        """Seconds to the state holding the edit."""
        self.seq += 1
        seq, start = self.seq, time.perf_counter()
        await self.ws.send(json.dumps({"type": "cmd", "seq": seq, "cmd": cmd, **({"gesture": gesture} if gesture else {})}))
        await self.until(lambda m: m["type"] == "state" and m.get("ack", 0) >= seq)
        return time.perf_counter() - start


def bench_socket(device, root: Path) -> None:
    import websockets

    from cppn_studio.app.main import free_port, start_server
    from cppn_studio.app.server import create_app
    from cppn_studio.net.coords import canvas_region

    os.environ["CPPN_STUDIO_HOME"] = str(root / "home")  # presets, places and calibration: none of the user's
    s = layered(device, root, 2560, 1440, n=4)
    server, thread = start_server(create_app(s, None), port := free_port())

    async def go():
        async with websockets.connect(f"ws://127.0.0.1:{port}/ws", max_size=None) as ws:
            c = Client(ws)
            await ws.send(json.dumps({"type": "hello", "seq": 0}))
            await c.until(lambda m: m["type"] == "state")
            layer = s.doc.layers[0].id
            r = canvas_region(s.doc.canvas, *VIEW)
            view = {k: getattr(r, k) for k in ("x0", "y0", "x1", "y1", "width", "height")}
            half = {**view, "width": VIEW[0] // 2, "height": VIEW[1] // 2}

            async def median(name, make, repeat=9):
                await make(-1)
                times = [await make(i) for i in range(repeat)]
                report(name, statistics.median(times) * 1000)

            async def edit_then_render(i, region):
                start = time.perf_counter()
                await c.cmd({"op": "set_z", "id": layer, "z": [0.01 * i] * 16}, "drag")
                await c.render(layer, region)
                return time.perf_counter() - start

            await median("socket: edit answered", lambda i: c.cmd({"op": "set_layer", "id": layer, "props": {"opacity": 0.5 + 0.01 * (i + 1)}}, "op"), 25)
            await median(f"socket: picture {VIEW[0]}x{VIEW[1]}", lambda i: c.render(layer, view))
            await median(f"socket: latent drag to sharp picture, {VIEW[0]}x{VIEW[1]}", lambda i: edit_then_render(i, view))
            await median(f"socket: latent drag to sharp picture, {half['width']}x{half['height']}", lambda i: edit_then_render(i, half))

            async def whole(_):  # every layer at once, as after a zoom
                start, waiting = time.perf_counter(), set()
                for l in s.doc.layers:
                    c.req += 1
                    waiting.add(c.req)
                    await ws.send(json.dumps({"type": "render", "layer": l.id, "kind": "layer", "region": view, "req": c.req}))
                while waiting:
                    m = await c.next()
                    if m["type"] == "render_none" or (m["type"] == "frame" and m["final"]):
                        waiting.discard(m["req"])
                return time.perf_counter() - start

            await median(f"socket: zoom, {len(s.doc.layers)} layers {VIEW[0]}x{VIEW[1]}", whole, 5)

            # while training: how soon an edit is answered, how many previews a second arrive, how fast it steps
            asset = s.import_asset(photo(), "photo.png")["id"]
            await c.cmd({"op": "set_train", "id": layer, "props": {"resolution": 256, "sampling": "grid", "preview_every": 10, "through_effects": False, "objectives": [{"id": "g", "kind": "image", "asset": asset}]}})
            await ws.send(json.dumps({"type": "train", "action": "start", "layer": layer}))
            await c.until(lambda m: m["type"] == "keys")
            await median("socket: edit answered while training", lambda i: c.cmd({"op": "set_layer", "id": s.doc.layers[1].id, "props": {"opacity": 0.5 + 0.01 * (i + 1)}}, "op2"), 15)
            start, shown, step0 = time.perf_counter(), 0, s.trainer.step
            while time.perf_counter() - start < 2.0:  # as the canvas does: ask again when the picture's key changes
                await c.render(layer, half)
                await c.until(lambda m: m["type"] == "keys")
                shown += 1
            took = time.perf_counter() - start
            report("socket: training previews shown/s", shown / took)
            report("socket: steps while previewing/s", (s.trainer.step - step0) / took)
            await ws.send(json.dumps({"type": "train", "action": "stop"}))
            await c.until(lambda m: m["type"] == "state")

    try:
        asyncio.run(go())
    finally:
        server.should_exit = True
        thread.join(10)


SECTIONS = {"train": bench_train, "render": bench_render, "effects": bench_effects, "export": bench_export, "socket": bench_socket, "edits": bench_edits}


def versus(old: Path, sections: list[str], only: str) -> None:
    """Each section on both versions in turns (old, new, new, old), and the means side by side."""
    new = os.environ.get("BENCH_SRC") or str(Path(__file__).resolve().parents[1] / "src")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        for section in sections:
            runs: dict[str, list[dict]] = {"old": [], "new": []}
            for i, which in enumerate(("old", "new", "new", "old")):
                out = Path(tmp) / f"{section}{i}.json"
                command = [sys.executable, __file__, section, "--only", only, "--json", str(out)]
                subprocess.run(command, env={**os.environ, "BENCH_SRC": str(old) if which == "old" else new}, stdout=subprocess.DEVNULL, check=True)
                runs[which].append(json.loads(out.read_text(encoding="utf-8")))
            mean = {which: {k: statistics.mean(r[k] for r in made) for k in made[0]} for which, made in runs.items()}
            AGAINST.update(mean["old"])
            print(section)
            for name, value in mean["new"].items():
                report(name, value)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sections", nargs="*", help=", ".join(SECTIONS))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--json", type=Path, help="write the numbers here (added to those already there)")
    p.add_argument("--against", type=Path, help="numbers from an earlier run, to compare with")
    p.add_argument("--versus", type=Path, metavar="SRC", help="another version's src folder: measure both, in turns")
    p.add_argument("--only", default="", help="measure only what has this in its name (train, render, effects, export, edits)")
    args = p.parse_args()
    global ONLY
    ONLY = args.only
    unknown = set(args.sections) - set(SECTIONS)
    if unknown:
        p.error(f"no section {', '.join(sorted(unknown))}: choose from {', '.join(SECTIONS)}")
    if args.versus:
        versus(args.versus, args.sections or list(SECTIONS), args.only)
        return
    if args.against:
        AGAINST.update(json.loads(args.against.read_text(encoding="utf-8")))
    import cppn_studio

    print(f"{Path(cppn_studio.__file__).parent}  on {torch.cuda.get_device_name(0) if args.device == 'cuda' else 'the CPU'}")
    device = torch.device(args.device)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        for name in args.sections or SECTIONS:
            print(name)
            SECTIONS[name](device, Path(tmp))
            if device.type == "cuda":
                torch.cuda.empty_cache()
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        old = json.loads(args.json.read_text(encoding="utf-8")) if args.json.exists() else {}
        args.json.write_text(json.dumps({**old, **RESULTS}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
