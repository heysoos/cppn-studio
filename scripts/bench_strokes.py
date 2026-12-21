"""How long a brush stroke takes in the engine, on the CPU.

    python scripts/bench_strokes.py

Times `stamp_coverage` alone for each tip at sizes 20 and 150 px (about 200 dabs, on a
1500 x 1000 raster), then a whole `paint` command through a Session (stamping, blending and storing
the new raster) on a 1500 x 1000 canvas.
"""

from __future__ import annotations

import math
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.path.insert(0, os.environ.get("BENCH_SRC") or str(Path(__file__).resolve().parents[1] / "src"))  # BENCH_SRC: another copy, to compare

import torch  # noqa: E402

from cppn_studio.paint import tips  # noqa: E402

WIDTH, HEIGHT = 1500, 1000
TIPS = ("hard", "soft", "chalk", "spatter", "airbrush")


def wavy_line(dabs: int, size: float, preset: dict) -> list[list[float]]:
    """A gentle wave across the raster, long enough for about `dabs` dabs of this tip."""
    step = max(preset["tip"].spacing * size, tips.MIN_STEP)
    n, across = 60, step * dabs  # the wave is a little longer than it is across: shorten it to fit
    for _ in range(3):
        line = [[200 + across * i / n, 500 + 0.1 * across * math.sin(i / n * 2 * math.pi)] for i in range(n + 1)]
        length = sum(math.dist(a, b) for a, b in zip(line, line[1:]))
        across *= step * dabs / length
    return line


def best_of(fn, repeat: int = 5) -> float:
    fn()
    times = []
    for _ in range(repeat):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return min(times)


def main() -> None:
    torch.set_num_threads(max(1, torch.get_num_threads()))
    print(f"stamp_coverage at {WIDTH}x{HEIGHT}, CPU, {torch.get_num_threads()} threads")
    for name in TIPS:
        p = tips.PRESETS[name]
        for size in (20, 150):
            points, radius = wavy_line(200, size, p), size / 2
            window = tips.stroke_window(HEIGHT, WIDTH, points, radius, p["tip"])
            dabs = len(tips.dab_centres(points, radius, p["tip"], 1))
            t = best_of(lambda: tips.stamp_coverage(HEIGHT, WIDTH, points, radius, p["tip"], p["flow"], 1, "cpu", window))
            print(f"  {name:8s} {size:4d}px {dabs:4d} dabs  {t * 1000:7.1f} ms")

    from cppn_studio.app.session import Session

    with tempfile.TemporaryDirectory() as tmp:
        s = Session("cpu", Path(tmp) / "work", Path(tmp) / "home", seed=1)
        s.apply({"op": "set_canvas", "props": {"width_px": WIDTH, "height_px": HEIGHT}})
        layer = s.apply({"op": "add_pixels"})
        print(f"paint command on a {WIDTH}x{HEIGHT} canvas (pixel layer and mask)")
        for name in TIPS:
            p = tips.PRESETS[name]
            for size in (20, 150):
                pts = [[(x / WIDTH) * 3 - 1.5, (y / HEIGHT) * 2 - 1] for x, y in wavy_line(200, size, p)]
                for on in ("layer", "mask"):
                    cmd = {"op": "paint", "id": layer, "on": on, "points": pts, "size": size / HEIGHT * 2, "tip": tips.tip_to_json(p["tip"]), "flow": p["flow"], "seed": 1, "colour": "#ff0000"}
                    t = best_of(lambda: s.apply(cmd), repeat=3)
                    print(f"  {name:8s} {size:4d}px on {on:5s}  {t * 1000:7.1f} ms")


if __name__ == "__main__":
    main()
