"""Render-speed model: how many pixels per second a network shape manages on this machine.

Cost is counted in multiply-adds per pixel; one calibration number (multiply-adds per second),
measured by `bench_table`, turns that into pixels per second for any network.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import torch

from ..document.model import NetworkSpec
from ..home import app_home  # noqa: F401  (re-exported: the app imports it from here)
from ..net.cppn import build_network, n_inputs, out_channels

BENCH_SHAPES: dict[str, list[int]] = {
    "preset": [512, 128, 64, 32, 16, 16, 3],
    "wide": [512, 512, 512, 512],
    "small": [64, 64, 64],
}
DEFAULT_MADS_PER_SEC = 2.0e11  # used until a calibration has been saved


def cost_units(spec: NetworkSpec) -> float:
    """Multiply-adds per pixel: in_features * out_features summed over every linear layer."""
    n_in, w = n_inputs(spec), spec.widths
    if spec.activation == "sine":
        first = (n_in + spec.z_dim) * w[0]
    elif spec.activation == "mfn":
        first = (n_in + spec.z_dim) * sum(w)
    elif spec.fourier:
        first = n_in * spec.fourier_dim + 2 * spec.fourier_dim * w[0] + spec.z_dim * w[0]
    else:
        first = n_in * w[0] + spec.z_dim * w[0]
    hidden = sum(w[i] * w[i + 1] for i in range(len(w) - 1))
    return float(first + hidden + w[-1] * out_channels(spec))


def px_per_sec(spec: NetworkSpec, mads_per_sec: float) -> float:
    return mads_per_sec / cost_units(spec)


class Speeds:
    """How fast this machine draws each kind of network, learnt from the renders as they happen.
    A kind not drawn yet is judged by the last one that was, or by the calibration before that."""

    LEAST_PX = 65536  # a smaller picture's time is mostly not the network's
    KEEP = 0.5  # how much of what was known a new render leaves: the card slows and speeds up with heat

    def __init__(self, mads_per_sec: float):
        self.mads_per_sec = mads_per_sec
        self._known: dict[tuple, float] = {}

    @staticmethod
    def _kind(spec: NetworkSpec) -> tuple:
        return (tuple(spec.widths), spec.activation, tuple(spec.activations), spec.fourier, spec.fourier_dim, spec.output, spec.gradient_space, n_inputs(spec))

    def px_per_sec(self, spec: NetworkSpec) -> float:
        return self._known.get(self._kind(spec)) or px_per_sec(spec, self.mads_per_sec)

    def drew(self, spec: NetworkSpec, pixels: int, seconds: float) -> None:
        if pixels < self.LEAST_PX or seconds <= 0:
            return
        rate, kind = pixels / seconds, self._kind(spec)
        before = self._known.get(kind)
        self._known[kind] = rate if before is None else self.KEEP * before + (1 - self.KEEP) * rate
        self.mads_per_sec = self._known[kind] * cost_units(spec)


def measure_px_per_sec(spec: NetworkSpec, device, n_px: int = 262144, repeats: int = 3) -> float:
    """Time the network alone on random inputs: one warm-up run, then the median of `repeats`."""
    device = torch.device(device)
    net = build_network(spec, device)
    inputs = torch.randn(n_px, n_inputs(spec), device=device)
    z = torch.zeros(spec.z_dim, device=device)

    def run() -> float:
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        net(inputs, z)
        if device.type == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter() - start

    with torch.inference_mode():
        run()
        seconds = statistics.median(run() for _ in range(repeats))
    return n_px / max(seconds, 1e-9)


def bench_table(device, n_px: int = 262144) -> dict[str, float]:
    return {name: measure_px_per_sec(NetworkSpec(widths=list(w)), device, n_px) for name, w in BENCH_SHAPES.items()}


def mads_per_sec_from(table: dict[str, float]) -> float:
    return statistics.median(rate * cost_units(NetworkSpec(widths=list(BENCH_SHAPES[name]))) for name, rate in table.items())


def save_calibration(home: Path, mads_per_sec: float) -> None:
    home = Path(home)
    home.mkdir(parents=True, exist_ok=True)
    (home / "bench.json").write_text(json.dumps({"mads_per_sec": mads_per_sec}))


def load_calibration(home: Path) -> float | None:
    try:
        return float(json.loads((Path(home) / "bench.json").read_text())["mads_per_sec"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
