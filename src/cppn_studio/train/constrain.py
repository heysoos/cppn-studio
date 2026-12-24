"""Weight constraints (TrainSpec.weight_constraint): what stays true of the weights whatever the optimiser does.

"singular": each weight matrix keeps the singular values it has in the layer's original, so a layer goes on
stretching space as much as it did and only the directions turn. Below full strength they may stray from
the original by a factor (see `slack`)."""

from __future__ import annotations

import math

import torch

CONSTRAINTS = ("none", "singular")
EVERY = 10  # steps between corrections: the weights drift little in between
RAMP = 100  # steps a constraint turned on during a run takes to reach its strength
FLOOR = 1e-3  # as a share of the largest singular value: room for ones that were zero, and the least divided by
WAVES = ("proj.", "amp", "freq", "phase", "waves")  # Fourier features are not layers of weights


def slack(strength: float) -> float:
    """The factor singular values may differ by from the original's: 1 at full strength, without end at 0."""
    return math.exp(min(50.0, 0.5 * (1 - strength) / strength)) if strength > 0 else math.inf


def matrices(net) -> list[tuple[str, torch.Tensor]]:
    return [(name, p) for name, p in net.named_parameters() if p.dim() == 2 and p.requires_grad and not name.startswith(WAVES)]


def _gram(w: torch.Tensor) -> torch.Tensor:
    return w.T @ w if w.shape[0] >= w.shape[1] else w @ w.T


def original_values(net, original: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The singular values to hold, smallest first, by matrix."""
    return {name: torch.linalg.svdvals(original[name].double().cpu()).flip(0) for name, _ in matrices(net)}


@torch.no_grad()
def hold_singular(items: list[tuple[torch.Tensor, torch.Tensor]], strength: float) -> None:
    """Bring each (matrix, its original singular values) back within the slack, in place.

    Only the small square product of each matrix with itself leaves the graphics card, all of them in one
    read; what comes back is a small matrix to multiply by."""
    if not items or strength <= 0:
        return
    grams = [_gram(w) for w, _ in items]
    flat = torch.cat([g.flatten() for g in grams]).cpu().double()
    room, at, fixes = slack(strength), 0, []
    for (w, s0), g in zip(items, grams):
        n = g.shape[0]
        values, vectors = torch.linalg.eigh(flat[at : at + n * n].reshape(n, n))
        at += n * n
        now = values.clamp_min(0).sqrt()
        least = FLOOR * float(s0.max().clamp_min(1e-12))
        low, high = s0 / room, (s0 if room == 1 else (s0 + least) * room)
        wanted = torch.minimum(torch.maximum(now, low), high)
        fixes.append((vectors * (wanted / now.clamp_min(least))) @ vectors.T)
    back = torch.cat([f.flatten() for f in fixes]).to(items[0][0].device, items[0][0].dtype)
    at = 0
    for (w, _), g in zip(items, grams):
        n = g.shape[0]
        fix = back[at : at + n * n].reshape(n, n)
        at += n * n
        w.copy_(w @ fix if w.shape[0] >= w.shape[1] else fix @ w)
