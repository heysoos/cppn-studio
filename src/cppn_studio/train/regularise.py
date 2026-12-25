"""Goals that act on the network and not on its picture (Objective.kind, one of KINDS).

range:    a cost once what goes into a neuron passes where its activation is nearly flat, and it would stop learning.
smooth:   how much each neuron changes from pixel to pixel, against its own spread over the picture.
l1, l2:   the size of the weights: their mean, or mean square.
neurons:  each neuron's weights, in and out, as one group (group lasso), so whole neurons go quiet.
wiring:   L1 where a weight costs more the further apart the two neurons sit in their layers.

A goal at strength 1 is UNIT times the plain value. Range and Smooth read what the neurons do at the
points a step draws (CPPNNet.forward's `watch`); the others read the weights between neurons: not the
Fourier features or a multiplicative network's filters (they are waves), the latent's weights or the biases."""

from __future__ import annotations

import functools
import math

import torch
import torch.nn.functional as F

from ..net.cppn import Seen, n_inputs, output_kinds

NEURON_KINDS = ("range", "smooth")  # read what the neurons do
WEIGHT_KINDS = ("l1", "l2", "neurons", "wiring")  # read the weights alone
KINDS = (*NEURON_KINDS, *WEIGHT_KINDS)

# Strength 1. In tests on five pictures (Soft Colors, 3000 steps at 0.001) Range and Smooth worked at these.
# The weight goals untangled neurons a little here; three times as strong they cost much of the picture.
UNIT = {"range": 0.003, "smooth": 0.003, "l1": 0.01, "l2": 0.01, "neurons": 0.01, "wiring": 0.01}

# How far from 0 an activation's input may go before it is nearly flat: where its slope is about that of
# tanh at 2, a fourteenth of its steepest. Waves and |x| never go flat.
FLAT = {"tanh": 2.0, "sigmoid": 4.0, "gauss": 2.0, "gabor": 2.0}
FLAT_OUT = {"sigmoid": 5.0, "tanh": 2.5, "raw": math.inf}  # an output channel's: more room, for pure colours
QUIET = 0.05  # added to a neuron's spread, so one that does nothing is not divided by nothing
SMOOTH_AT = 128  # pixels along the short side at which Smooth's change from pixel to pixel is counted


# ---- Range
def range_sum(watch: list[Seen], spec) -> torch.Tensor:
    """The plain value of Range, summed over the points."""
    total = watch[-1].pre.sum() * 0
    for seen in watch:
        if seen.name == "out":
            limits = [FLAT_OUT[k] for k in output_kinds(spec)]
            limit = limits[0] if len(set(limits)) == 1 else torch.tensor(limits, device=seen.pre.device)
        elif seen.name in FLAT:
            limit = FLAT[seen.name]
        else:
            continue
        total = total + (F.relu(seen.pre.abs() - limit) ** 2).mean(1).sum()
    return total


def first(watch: list[Seen], n: int) -> list[Seen]:
    """What was seen at the first `n` points only."""
    return [Seen(s.name, s.pre[:n], None if s.post is None else s.post[:n]) for s in watch]


# ---- Smooth
def neighbours(cells: torch.Tensor | None, height: int, width: int, device) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """The pairs of points that touch sideways, and those that touch up and down, as (first, second) places in a
    block of points: a whole (height, width) grid, or only its `cells` (flat places in the grid, in order)."""
    n = height * width
    at = torch.full((n,), -1, dtype=torch.long, device=device)
    cells = torch.arange(n, device=device) if cells is None else cells
    at[cells] = torch.arange(cells.numel(), device=device)
    at = at.reshape(height, width)
    out = []
    for a, b in ((at[:, :-1], at[:, 1:]), (at[:-1], at[1:])):
        both = (a >= 0) & (b >= 0)
        out.append((a[both], b[both]))
    return out


def smooth(watch: list[Seen], height: int, width: int, pairs, short: float) -> torch.Tensor:
    """The plain value of Smooth over a whole (height, width) grid, or over the `pairs` of neighbours it has.
    `short`: the canvas's short side in the grid's pixels."""
    total = 0
    for seen in watch:
        if seen.post is None:
            continue
        h = seen.post
        if pairs is None:
            g = h.reshape(height, width, -1)
            change = (g[1:] - g[:-1]).abs().mean((0, 1)) + (g[:, 1:] - g[:, :-1]).abs().mean((0, 1))
        else:
            change = sum((h[b] - h[a]).abs().sum(0) / max(1, a.numel()) for a, b in pairs)
        total = total + (change / (h.std(0) + QUIET)).mean()
    return total * short / SMOOTH_AT


class SmoothInParts:
    """Smooth over a grid worked through part by part, to the same value and gradient. First `add` every part, without
    gradients; then `value`, and for every part again `push`, whose gradient is that part's share. A part is
    the points from `start`, `own` of them its own and up to `reach` more, so that no pair is cut in two."""

    def __init__(self, pairs, points: int, short: float):
        self.pairs, self.points, self.scale = pairs, points, short / SMOOTH_AT
        self.reach = max((int((b - a).max()) for a, b in pairs if a.numel()), default=0)
        self.sums: list = []

    def _change(self, h: torch.Tensor, start: int, own: int) -> torch.Tensor:
        out = 0
        for a, b in self.pairs:
            here = (a >= start) & (a < start + own)
            out = out + (h[b[here] - start] - h[a[here] - start]).abs().sum(0) / max(1, a.numel())
        return out

    def add(self, watch: list[Seen], start: int, own: int) -> None:
        for i, h in enumerate(s.post for s in watch if s.post is not None):
            mine = h[:own].double()
            part = (mine.sum(0), (mine**2).sum(0), self._change(h, start, own))
            if i == len(self.sums):
                self.sums.append(part)
            else:
                self.sums[i] = tuple(x + y for x, y in zip(self.sums[i], part))

    def value(self) -> torch.Tensor:
        n, self.layers, total = self.points, [], 0
        for s, sq, change in self.sums:
            mean = s / n
            spread = ((sq - n * mean**2).clamp_min(0) / max(1, n - 1)).sqrt()
            mean, spread = mean.to(change.dtype), spread.to(change.dtype)
            self.layers.append((mean, spread, change))
            total = total + (change / (spread + QUIET)).mean()
        return total * self.scale

    def push(self, watch: list[Seen], start: int, own: int) -> torch.Tensor:
        total = 0
        for h, (mean, spread, change) in zip((s.post for s in watch if s.post is not None), self.layers):
            width = spread + QUIET
            mine = h[:own]
            # the spread's own gradient at a point: its distance from the mean, over (n - 1) spreads
            wider = ((mine.detach() - mean) * mine).sum(0) / (max(1, self.points - 1) * spread.clamp_min(1e-12))
            total = total + (self._change(h, start, own) / width - change / width**2 * wider).mean()
        return total * self.scale


# ---- the weights
def matrices(net) -> list[torch.Tensor | None]:
    """The weights between one layer and the next, input to output. The first is None where it only makes waves."""
    if net.mfn:
        first = None
    elif net.sine:
        first = net.first.weight[:, : n_inputs(net.spec)]
    else:
        first = net.inp.weight
    return [first, *(lin.weight for lin in net.hidden), net.readout.weight]


@functools.lru_cache(maxsize=64)
def _distances(rows: int, cols: int, device: torch.device) -> torch.Tensor:
    """How far apart each two neurons sit, each layer spread from 0 to 1, and a little for the closest."""
    with torch.inference_mode(False):
        i, j = (torch.arange(rows, device=device) + 0.5) / rows, (torch.arange(cols, device=device) + 0.5) / cols
        return (i[:, None] - j[None]).abs() + 0.1


def of_weights(kind: str, net) -> torch.Tensor:
    """The plain value of one of WEIGHT_KINDS."""
    ms = matrices(net)
    if kind == "neurons":
        groups = [(0 if a is None else (a**2).mean(1)) + (b**2).mean(0) for a, b in zip(ms[:-1], ms[1:])]
        return sum((g + 1e-10).sqrt().mean() for g in groups)
    ms = [m for m in ms if m is not None]
    if kind == "l1":
        return sum(m.abs().mean() for m in ms)
    if kind == "l2":
        return sum((m**2).mean() for m in ms)
    return sum((m.abs() * _distances(*m.shape, m.device)).mean() for m in ms)
