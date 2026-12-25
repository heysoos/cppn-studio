"""Trains one CPPN layer in short slices, re-reading its settings from the document every slice."""

from __future__ import annotations

import base64
import contextlib
import copy
import dataclasses
import hashlib
import json
import math
import random
import sys
import time
from collections import deque

import torch
import torch.nn.functional as F

from ..device import memory_limit
from ..document.groups import Order, alone, in_target, read_closure, reads
from ..document.model import CPPNLayer, Document, Objective
from ..composite.compositor import composite_region, effected, groups, padded
from ..effects.base import sample_at, space_on
from ..effects.registry import active_effects, effects as effect_modules, split_warps, stack_reach, warp_points
from ..net.coords import Region, canvas_region, read_region, pixel_size, region_grid, to_layer_space
from ..net.cppn import CPPNNet, fourier_window
from ..net import weights as wview
from ..render.layer import RenderContext, build_inputs, render_mask, to_rgba
from . import edges as E
from . import constrain, optimisers
from . import losses as L
from . import maps as M
from . import regularise as R
from . import sampling as S

MAX_HISTORY = 2000
MAX_TARGETS = 24  # pictures to compare against, kept between steps
COVERED = 1e-3  # a target or mask counts as present above this
ATLAS = 1024  # long side of the picture scattered points read their target from
PATCH_ATLAS = 2048  # at most this for patches, which look closer
PLACE_CELLS = 96  # patches are placed on a map this many cells along its long side
SPOTS = 2000  # scattered points kept from the last step, to show where it looked
CHUNK_BYTES = 1 << 30  # about how much a chunked step holds on the graphics card at once
MARGIN = 1.3  # what a step really holds over the estimate: targets, inputs, the optimiser (measured)
GB = float(1 << 30)
EASE = 50  # steps an optimiser chosen during a run takes to reach the learning rate: its first are full-size
GRAD_DECAY = 0.93  # the watched gradient's average: each step moves it 7% of the way
GRAD_WINDOW = 300  # steps of gradient shares and clipping kept while watched
TRACE_POINTS = 2000  # most points of the change and gradient traces kept while watched; past it, every other goes
# The Learning section's gradient histogram: the sizes |g| of every gradient value on a log scale,
# GRAD_PER_DECADE bars a decade from 10^GRAD_LO up (the ends take what lies beyond), averaged over
# the steps: each step moves it 1 - GRAD_HIST_DECAY of the way (about the last 20 steps).
GRAD_LO = -10
GRAD_PER_DECADE = 4
GRAD_BINS = 14 * GRAD_PER_DECADE  # 1e-10 .. 1e4
GRAD_HIST_DECAY = 0.95
GRAD_HIST_EVERY = 4  # the histogram is taken every this many steps: working it out costs as much as a small network's step


def _on_cpu(value):
    """A copy of an optimiser's state with every tensor on the CPU."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: _on_cpu(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_on_cpu(v) for v in value)
    return copy.deepcopy(value)


def _as_run_here(state: dict, opt) -> dict:
    """An optimiser's saved state, to be carried on the way `opt` runs on this device (a saved
    state also says how it was run, perhaps on another)."""
    how = {k: opt.param_groups[0][k] for k in ("fused", "foreach") if k in opt.param_groups[0]}
    for group in state["param_groups"]:
        group.update(how)
    return state


def trained_effects(layer: CPPNLayer) -> list:
    """The layer's active effects that training sees: all but those whose kind leaves them out."""
    known = effect_modules()
    return [e for e in active_effects(layer) if e.kind in known and known[e.kind].SPEC.training != "skip"]


def through(layer: CPPNLayer) -> bool:
    """Whether training compares the layer after its effects (colour ones included)."""
    return bool(layer.train and layer.train.through_effects and trained_effects(layer))


def split_effects(layer: CPPNLayer) -> tuple[list, list]:
    """The effects training goes through, as (warps, rest). The warps (Mirror, Twirl: see
    registry.split_warps) move the points the network is asked at, so it is asked straight at the
    places the canvas reads from; the rest act on its pixels. Both empty when training does not
    go through the effects."""
    return split_warps(trained_effects(layer)) if through(layer) else ([], [])


def needs_grid(layer: CPPNLayer) -> bool:
    """Whether some effect training goes through reads neighbouring pixels, so it needs a whole grid.
    Warps do not: they move the points instead."""
    known = effect_modules()
    return any(not known[e.kind].SPEC.local for e in split_effects(layer)[1])


def sampling_of(layer: CPPNLayer) -> str:
    """How training samples: the layer's setting, but the even grid for scatter and patches when effects read neighbours."""
    s = layer.train.sampling
    return "grid" if s in ("scatter", "patches") and needs_grid(layer) else s


def layer_points(layer: CPPNLayer, canvas, xy: torch.Tensor, region: Region) -> torch.Tensor:
    """Document points (..., 2) -> where training asks the network, in the layer's own space: moved
    by the warps it trains through first (see split_effects), held to the canvas as the canvas's
    reads are. `region` is the grid the points belong to: its pixels are the ones the warps see."""
    warps = split_effects(layer)[0]
    if warps:
        xy = warp_points(xy, warps, space_on(region, layer, canvas), read_region(canvas))
    return to_layer_space(xy, layer.transform)


SHARED_READS = 0.6  # the grid asks the network only at the spots its warps read when they are fewer than this share of its points


def shared_reads(layer: CPPNLayer, canvas, grid: Region, device) -> dict | None:
    """For a grid whose warps read the same spots for many of its pixels (a kaleidoscope reads one
    wedge of twelve): the grid of the whole canvas at the grid's pixel size they read from
    ("source"), the cells of it they read, each with its bilinear neighbours ("cells", flat indices),
    and where each of the grid's pixels reads ("cols", "rows", (H, W), in the source's pixels). The
    network is then asked once per cell and the picture read from them, as the canvas reads it.
    None without warps, or when they read SHARED_READS of the grid's points or more: asking at
    every moved point is then cheaper."""
    warps = split_effects(layer)[0]
    if not warps:
        return None
    source, _ = padded(grid, math.inf, canvas)
    xy = warp_points(region_grid(grid, device), warps, space_on(grid, layer, canvas), read_region(canvas))
    dx, dy = (source.x1 - source.x0) / source.width, (source.y1 - source.y0) / source.height
    cols, rows = (xy[..., 0] - source.x0) / dx, (xy[..., 1] - source.y0) / dy
    c0 = torch.floor(cols - 0.5).long().clamp(0, source.width - 1)
    r0 = torch.floor(rows - 0.5).long().clamp(0, source.height - 1)
    read = torch.zeros(source.height, source.width, dtype=torch.bool, device=device)
    for r in (r0, (r0 + 1).clamp(max=source.height - 1)):
        for c in (c0, (c0 + 1).clamp(max=source.width - 1)):
            read[r, c] = True
    cells = torch.nonzero(read.flatten()).flatten()
    if cells.numel() >= SHARED_READS * grid.width * grid.height:
        return None
    return {"source": source, "cells": cells, "cols": cols, "rows": rows}


def through_effects(rgba: torch.Tensor, layer: CPPNLayer, region: Region, crop: tuple[int, int, int, int] = (0, 0, 0, 0), *, canvas, reads: dict | None = None) -> torch.Tensor:
    """Straight-alpha (H, W, 4) pixels on `region` as the canvas shows the layer: its
    effects (see compositor.effected), in their training form; then cut back by `crop` (left, top, right, bottom)
    pixels, when `region` was padded for effects that read around them. Straight alpha in and out. `canvas` sets
    what effect sizes are shares of (its short side). The warps are left out: the pixels were drawn at the
    points they move (see layer_points), or `rgba` is the source of `reads` (see shared_reads) and they
    are read from it here."""
    if not through(layer):
        return rgba
    resample = None if reads is None else (lambda pre: sample_at(pre, reads["cols"], reads["rows"]))
    out = effected(rgba, layer, split_effects(layer)[1], space_on(region, layer, canvas), training=True, resample=resample)
    left, top, right, bottom = crop
    return out[top : out.shape[0] - bottom, left : out.shape[1] - right]


def grid_for(layer: CPPNLayer, canvas, region: Region) -> tuple[Region, tuple[int, int, int, int]]:
    """The grid to draw `region` on, and the crop back to it: grown by the effects' reach (as the canvas
    does, see compositor.padded) when some effect reads neighbours, so they see what the canvas shows.
    The warps add no reach: their reads are the points the grid is drawn at."""
    if not needs_grid(layer):
        return region, (0, 0, 0, 0)
    return padded(region, stack_reach(split_effects(layer)[1]) * layer.transform.scale * layer.effect_scale, canvas)


def learning_rate(spec, step: int, start_step: int) -> float:
    """The rate for the step taken after `step` steps, in a run that began at `start_step`.
    A run from the very start warms up over its first `spec.warmup` steps; one that carries on
    does not. "cosine" falls from the rate to lr * lr_end at the step limit, counting this run's
    steps after the warmup; "step", and cosine without a limit, multiply by lr_decay every
    decay_every steps."""
    warm = spec.warmup if start_step == 0 else 0
    if spec.schedule == "cosine" and spec.max_steps > 0:
        span = max(1, spec.max_steps - warm)
        p = min(1.0, max(0.0, (step - start_step - warm) / span))
        lr = spec.lr * (spec.lr_end + (1 - spec.lr_end) * 0.5 * (1 + math.cos(math.pi * p)))
    else:
        lr = spec.lr * spec.lr_decay ** (step // spec.decay_every)
    if warm > 0:
        lr *= min(1.0, (step + 1) / warm)
    return lr


SLOW = ("first.", "proj.", "amp", "freq", "phase", "waves", "inp.", "zin.")  # what feeds the first hidden layer


def _fingerprint(tensors: list[torch.Tensor]) -> list[float]:
    """Three numbers that change when any of the weights does, read from the card once."""
    if not tensors:
        return []
    flat = torch.cat([t.flatten() for t in tensors])
    return torch.stack([flat.sum(), flat.abs().sum(), (flat * torch.arange(1, len(flat) + 1, device=flat.device)).sum()]).tolist()


def slow_parameters(net) -> list:
    """The Fourier features and the first layer: what `first_lr` slows down."""
    return [p for name, p in net.named_parameters() if name.startswith(SLOW)]


class Trainer:
    def __init__(self, layer_id: str, ctx: RenderContext, resume: dict | None = None):
        """`resume` is what `state()` returned when this layer was last trained: the run carries
        on from there. Without it the run starts at step 0 with a new optimiser."""
        self.layer_id, self.ctx = layer_id, ctx
        self.status = "running"  # "running" | "paused" | "stopped"
        self.message: str | None = None  # why it stopped, when it stopped itself
        self.step = 0
        self.lr = 0.0
        self.steps_per_sec = 0.0
        self.last: dict = {"total": None, "objectives": {}}
        self.history: list[list] = []  # [step, total, {objective id: value}, learning rate]
        self._keep_every = 1
        self._opt = None
        self._opt_key = None
        self._split = False  # whether the optimiser has a slower group for the first layer
        self._eased_from: int | None = None  # the step the optimiser was changed at, while its rate climbs back
        self._referred: tuple | None = None  # (optimiser, version) of the original the optimiser was told about
        # The weight constraint: the kind in force, the step it was turned on at (None: from the start of
        # the run, at full strength), and (version, the original's singular values) by matrix.
        self._constraint = resume.get("constraint") if resume else None
        self._constrained_from: int | None = None
        self._singular: tuple | None = None
        self._frozen: tuple | None = None  # (the rate masks, ids of tensors with frozen weights, whether any is partly so)
        self._told_frozen = False  # whether this run has said that partly frozen layers are left out
        self._targets: dict = {}
        self._gains: dict = {}  # objective id -> (its target, settings, edges.gains for them)
        self._looks: tuple = (None, {})  # a document, and what _looks_key found for it
        self._vgg = None
        self._slice: dict = {}  # what the current slice trains on: document, layer, grid
        self._pairs: tuple | None = None  # (key, the grid's points that touch), for Smooth
        self._grid: tuple | None = None  # (key, layer-space coords, network inputs, shared_reads), kept while the key holds
        self._focus: tuple | None = None  # (key, (region, crop)): the grid fitted to the targets' area
        self._cloud: tuple | None = None  # (key, what scattered points are drawn from and compared with)
        # The patches the last step looked at, for showing: {"step", "zoom", "size", "boxes" (K, 4) in
        # document coordinates, "target" (K, P, P, 5), "made" (K, P, P, 4) or None}. None without patches.
        self.look: dict | None = None
        # Some of the scattered points the last step drew, for showing: (step, the region they are
        # positions on, (N, 2) positions). None without scattered points.
        self.spots: tuple | None = None
        self.start_step = 0  # the step this run began at: a step limit counts from here
        self.notices: list[str] = []  # things to tell about the run, taken by the session into the train events
        self._told_grid = False  # whether this run has said that effects made it train on the grid
        self.fits: int | None = None  # when it stopped for want of video memory: a resolution that fits
        self._resume = resume
        # Learning rates of parts of the network (spec.rates): (the chain's tensors that have one, a
        # mask of the same shape multiplying each update), built once per network and rates. None
        # without rates.
        self._rate_masks: tuple[list[torch.Tensor], list[torch.Tensor]] | None = None
        self._rate_key: tuple | None = None
        # Smoothing (spec.ema): the average of the weights, and, between slices while the network
        # shows that average, the raw weights the steps carry on from. Lists in parameter order.
        self._average: list[torch.Tensor] | None = None
        self._raw: list[torch.Tensor] | None = None
        # Watched gradients (watch_grads), for the weights view: in wview.chain order, per weight
        # tensor and bias, an average of minus the gradient ("push"); per step, each chain layer's
        # share of the RMS gradient and whether the step was clipped. All kept on the device.
        self._watch = False
        self._push: list[torch.Tensor] | None = None
        self._push_key: tuple | None = None
        self._shares: deque = deque(maxlen=GRAD_WINDOW)
        self._clips: deque = deque(maxlen=GRAD_WINDOW)
        # Traces over the watched steps: per step kept, per chain layer (weights and bias together),
        # the mean positive and mean negative part of the change since the original and of the push,
        # as (layers, 4) on the device: change +, change -, push +, push -. Every `_trace_every`
        # steps; when they pass TRACE_POINTS, every other one goes and the gap doubles.
        self._trace: list[torch.Tensor] = []
        self._trace_steps: list[int] = []
        self._trace_every = 1
        self._trace_ref: tuple | None = None  # (key, the original's tensors in chain order, on the device)
        self._trace_push: torch.Tensor | None = None  # this step's push part, until the step is taken
        # The gradient histogram (grad_histogram), averaged over the steps, on the device: (3,
        # GRAD_BINS) before clipping, after it, and in [2, 0] the share of steps clipped. Its last
        # report is kept off the device, so a run that stopped still answers.
        self._ghist: torch.Tensor | None = None
        self._ghist_clip = False  # whether the last step clipped or equalised: after differs from before
        self._ghist_sent: tuple | None = None  # (step, report)
        if resume is not None:
            self.step = self.start_step = int(resume["step"])
            self.history = [list(row) for row in resume["history"]]
            self._keep_every = int(resume["keep_every"])

    @property
    def watch_grads(self) -> bool:
        return self._watch

    @watch_grads.setter
    def watch_grads(self, on: bool) -> None:
        if on and not self._watch:  # watching starts afresh
            self._push = self._push_key = None
            self._shares.clear()
            self._clips.clear()
            self._clear_trace()
        self._watch = bool(on)

    def _clear_trace(self) -> None:
        self._trace, self._trace_steps, self._trace_every = [], [], 1
        self._trace_push = None

    @torch.no_grad()
    def _watch_step(self, net) -> None:
        """Fold this step's raw gradient into the watched average and shares (no syncing with the card)."""
        chain = wview.chain(net)
        tensors, layer_of = [], []
        for n, (parts, bias) in enumerate(chain):
            tensors += parts + ([bias] if bias is not None else [])
            layer_of += [n] * len(parts) + ([None] if bias is not None else [])
        grads = [t.grad if t.grad is not None else torch.zeros_like(t) for t in tensors]
        key = tuple((t.shape, t.device) for t in tensors)
        if self._push_key != key:  # a new network (or the first step): start again
            self._push = [torch.zeros_like(t) for t in tensors]
            self._push_key = key
            self._shares.clear()
            self._clips.clear()
            self._clear_trace()
            device = tensors[0].device
            weight_of = [n for n in layer_of if n is not None]
            self._push_index = torch.tensor(weight_of, device=device)
            sizes = torch.zeros(len(chain), device=device)
            sizes.index_add_(0, self._push_index, torch.tensor([float(t.numel()) for t, n in zip(tensors, layer_of) if n is not None], device=device))
            self._push_sizes = sizes
            self._trace_index = torch.tensor([n if n is not None else layer_of[k - 1] for k, n in enumerate(layer_of)], device=device)
            self._trace_sizes = torch.zeros(len(chain), device=device).index_add_(0, self._trace_index, torch.tensor([float(t.numel()) for t in tensors], device=device))
        torch._foreach_mul_(self._push, GRAD_DECAY)
        torch._foreach_add_(self._push, grads, alpha=-(1 - GRAD_DECAY))
        squares = torch.stack(torch._foreach_norm([g for g, n in zip(grads, layer_of) if n is not None])).float() ** 2
        rms = (torch.zeros_like(self._push_sizes).index_add_(0, self._push_index, squares) / self._push_sizes).sqrt()
        self._shares.append(rms / rms.sum().clamp_min(1e-30))
        if self._trace_steps and self.step + 1 < self._trace_steps[-1] + self._trace_every:
            self._trace_push = None
            return
        # the push is minus the gradient: its positive part is the gradient's negative part
        whole = torch.stack(torch._foreach_norm(grads, 1))
        up = whole - torch.stack(torch._foreach_norm(torch._foreach_clamp_min(grads, 0.0), 1))
        self._trace_push = self._per_layer(up, whole)

    def _per_layer(self, up: torch.Tensor, whole: torch.Tensor) -> torch.Tensor:
        """Per tensor sums of the positive part and of the size, to per chain layer means (layers, 2): +, -."""
        pos = torch.zeros_like(self._trace_sizes).index_add_(0, self._trace_index, up.float())
        size = torch.zeros_like(self._trace_sizes).index_add_(0, self._trace_index, whole.float())
        return torch.stack([pos, pos - size], dim=1) / self._trace_sizes[:, None]

    @torch.no_grad()
    def _trace_step(self, net, anchor: dict | None, version: int) -> None:
        """After a watched step: keep its point of the traces, the change measured from `anchor`."""
        push, self._trace_push = self._trace_push, None
        if push is None or anchor is None:
            return
        tensors = [t for parts, bias in wview.chain(net) for t in parts + ([bias] if bias is not None else [])]
        key = (self._push_key, version)
        if self._trace_ref is None or self._trace_ref[0] != key:
            names = {id(p): n for n, p in net.named_parameters()}
            self._trace_ref = (key, [anchor[names[id(t)]].to(t.device, t.dtype) for t in tensors])
        change = torch._foreach_sub([t.detach() for t in tensors], self._trace_ref[1])
        whole = torch.stack(torch._foreach_norm(change, 1))
        up = torch.stack(torch._foreach_norm(torch._foreach_clamp_min(change, 0.0), 1))
        self._trace.append(torch.cat([self._per_layer(up, whole), push], dim=1))
        self._trace_steps.append(self.step)
        if len(self._trace) > TRACE_POINTS:
            self._trace, self._trace_steps = self._trace[::2], self._trace_steps[::2]
            self._trace_every *= 2

    @torch.no_grad()
    def _grad_step(self, before: torch.Tensor, grads: list[torch.Tensor], equalised: bool, clipped: torch.Tensor | None) -> None:
        """Fold this step's gradient histogram, before and after clipping (and equalising), into the
        average. `grads` are the step's gradients, clipped by now (`clipped` is None with clipping
        off). No syncing with the card."""
        changes = equalised or clipped is not None
        same = (not equalised and clipped is not None and before.device.type == "cpu"
                and not bool(clipped))  # on the CPU asking is free: an unclipped step left them as they were
        after = grad_histogram(grads) if changes and not same else before
        clip = torch.zeros_like(before)
        if clipped is not None:
            clip[0] = clipped.float()
        now = torch.stack([before, after, clip])
        if self._ghist is None:
            self._ghist = now
        else:
            self._ghist.lerp_(now, 1.0 - GRAD_HIST_DECAY**GRAD_HIST_EVERY)
        self._ghist_clip = changes

    def grad_report(self) -> dict | None:
        """The averaged gradient histogram (see GRAD_LO), or None before the first step:
        {"lo", "perDecade", "before", "after": shares per bar, "clipped": the share of recent steps
        clipped, "clip": whether clipping or equalising was on (else after is before), "step"}."""
        if self._ghist is None:
            return None
        if self._ghist_sent is None or self._ghist_sent[0] != self.step:
            h = self._ghist.float().cpu()
            before, after = (h[i] / h[i].sum().clamp_min(1e-12) for i in (0, 1))
            report = {"lo": GRAD_LO, "perDecade": GRAD_PER_DECADE, "before": _floats(before), "after": _floats(after), "clipped": round(float(h[2, 0]), 4), "clip": self._ghist_clip, "step": self.step}
            self._ghist_sent = (self.step, report)
        return self._ghist_sent[1]

    def grads(self, net) -> dict | None:
        """What the watched gradients say (see _watch_step), or None when nothing is recorded:
        {"layers": [{"rows", "cols", "w", "b"}] laid out like the weights view, base64 float32,
        "shares": [[a share per chain layer], ...] oldest first, "clipped", "of", "step"}."""
        if self._push is None or not self._shares:
            return None
        b64 = lambda t: base64.b64encode(t.detach().float().cpu().contiguous().numpy().tobytes()).decode()
        layers, at = [], 0
        for parts, bias in wview.chain(net):
            push = self._push[at : at + len(parts)]
            at += len(parts)
            w = torch.cat(push, dim=1)
            b = None
            if bias is not None:
                b = b64(self._push[at])
                at += 1
            layers.append({"rows": w.shape[0], "cols": w.shape[1], "w": b64(w), "b": b})
        clipped = int(torch.stack(list(self._clips)).sum().item()) if self._clips else 0
        return {"layers": layers, "shares": torch.stack(list(self._shares)).tolist(), "clipped": clipped, "of": len(self._clips), "step": self.step, "trace": self._trace_json()}

    def _trace_json(self) -> dict:
        """The traces (see _trace_step): {"steps", "sizes": parameters per layer, "values": base64
        float32 (points, layers, 4): mean + and mean - of the change, then of the push}. The means
        are over all of a layer's parameters, so a layer's mean |x| is its + minus its -."""
        if not self._trace:
            return {"steps": [], "sizes": [], "values": ""}
        values = torch.stack(self._trace).float().cpu().contiguous().numpy()
        return {"steps": list(self._trace_steps), "sizes": [int(v) for v in self._trace_sizes.tolist()], "values": base64.b64encode(values.tobytes()).decode()}

    def state(self) -> dict | None:
        """Everything the next run needs to carry on from here, or None when nothing was trained."""
        if self._opt is None:
            return self._resume  # stopped before its first step: what it was given still stands
        optimizer, trainable = self._opt_key[1], self._opt_key[2]
        return {"step": self.step, "optimizer": optimizer, "trainable": trainable, "opt": _on_cpu(self._opt.state_dict()), "history": [list(row) for row in self.history], "keep_every": self._keep_every, "constraint": self._constraint}

    def release(self) -> None:
        """Let go of everything kept on the graphics card for the steps: the pictures compared
        against, the grid, the optimiser, the feature network. For a run that has stopped. Where
        it left off is kept, off the card, so `state()` answers as before."""
        self._resume = self.state()
        self._opt = self._opt_key = None
        self._targets, self._slice, self._gains = {}, {}, {}
        self._vgg = self._grid = self._focus = self._cloud = None
        self.look = self.spots = None  # only shown while the run goes on

    # ------------------------------------------------------------------ setup

    def _layer(self, doc: Document) -> CPPNLayer | None:
        for layer in doc.layers:
            if layer.id == self.layer_id and isinstance(layer, CPPNLayer):
                return layer
        return None

    def _stop(self, message: str) -> None:
        self.status, self.message = "stopped", message

    def _out_of_memory(self, doc: Document, layer: CPPNLayer, need: int, spare: int | None) -> None:
        """Stop for want of video memory, saying what would fit. `spare` is None when the card
        ran out part way through a step: then the estimate was short, and half of it is aimed at."""
        res = layer.train.resolution
        self.fits = fits_resolution(doc, layer, spare if spare is not None else need // 2)
        heavy = any(o.enabled and o.weight > 0 and o.kind == "style" for o in layer.train.objectives)
        lighter = " Style objectives take the most." if heavy else ""
        free = f" and {spare / GB:.1f} GB is free" if spare is not None else ""
        fewer = "fewer points per step, " if layer.train.sampling == "scatter" else ""
        if self.fits is None:
            self._stop(f"Not enough video memory to train: a step needs about {need / GB:.1f} GB{free}, even at the lowest resolution. Use {fewer}fewer objectives, or close other programs that use the graphics card.{lighter}")
        else:
            self._stop(f"Not enough video memory to train at resolution {res}: a step needs about {need / GB:.1f} GB{free}. Train at resolution {self.fits} or lower, use {fewer}fewer objectives, or close other programs that use the graphics card.{lighter}")

    def _optimizer(self, net, spec):
        key = (id(net), spec.optimizer, spec.trainable)
        split = spec.first_lr != 1.0
        if self._opt_key != key or self._split != split:
            before = self._opt_key[1] if self._opt_key else (self._resume or {}).get("optimizer")
            if before is not None and before != spec.optimizer:
                self._eased_from = self.step
            old = self._opt if self._opt_key == key else None  # only the groups change: keep its memory
            for p in net.parameters():
                p.requires_grad_(True)
            if spec.trainable == "freeze_readout":
                for p in net.readout.parameters():
                    p.requires_grad_(False)
            params = [p for p in net.parameters() if p.requires_grad]
            if split:  # the Fourier features and the first layer in a group of their own
                slow = {id(p) for p in slow_parameters(net)}
                groups = [{"params": [p for p in params if id(p) not in slow]}, {"params": [p for p in params if id(p) in slow], "slow": True}]
                params = [g for g in groups if g["params"]]
            # fused: the whole update in one go on the graphics card, with nothing read back
            fused = {"fused": True} if self.ctx.device.type == "cuda" else {}
            self._opt = optimisers.build(spec, net, params, fused)
            self._opt_key, self._split = key, split
            if old is not None:
                for group in self._opt.param_groups:
                    for p in group["params"]:
                        if p in old.state:
                            self._opt.state[p] = old.state[p]
            else:
                resume, self._resume = self._resume, None
                if resume is not None and resume["opt"] is not None and (resume["optimizer"], resume["trainable"]) == (spec.optimizer, spec.trainable):
                    try:  # the optimiser's memory of the last run: without it the first steps are full-size
                        self._opt.load_state_dict(_as_run_here(_on_cpu(resume["opt"]), self._opt))
                    except (ValueError, KeyError, RuntimeError):
                        pass  # it no longer fits this network: start the optimiser afresh
        optimisers.tune(self._opt, spec)
        self._set_lr(spec)
        return self._opt

    def _refer(self, net, layer: CPPNLayer) -> None:
        """Tell the optimiser how large the original's weights are, again when either is another."""
        version = (id(self._opt), self.ctx.nets.anchor_version(layer))
        if self._referred != version:
            optimisers.refer(self._opt, net, self.ctx.nets.anchor(layer))
            self._referred = version

    def _constrain(self, net, layer: CPPNLayer, now: bool = False) -> None:
        """Hold the weights to the constraint: every few steps, and `now` when the run stops."""
        spec = layer.train
        kind = spec.weight_constraint if spec.weight_constraint != "none" and spec.constraint_strength > 0 else None
        if kind != self._constraint:
            self._constraint = kind
            self._constrained_from = self.step if self.step > 1 else None  # turned on under way: eased in
        if kind is None or not (now or self.step % constrain.EVERY == 0):
            return
        strength = spec.constraint_strength
        if self._constrained_from is not None:
            strength *= min(1.0, (self.step - self._constrained_from) / constrain.RAMP)
            if self.step - self._constrained_from >= constrain.RAMP:
                self._constrained_from = None
        constrain.hold_singular(self._held(net, layer, dict(net.named_parameters())), strength)

    def _held(self, net, layer: CPPNLayer, tensors: dict) -> list:
        """The matrices the constraint holds, out of `tensors` by name, each with its original singular
        values. A matrix with some of its weights frozen is left out: holding it would move them."""
        version = (id(net), self.ctx.nets.anchor_version(layer), layer.train.trainable)
        if self._singular is None or self._singular[0] != version:
            self._singular = (version, constrain.original_values(net, self.ctx.nets.anchor(layer)))
        rated = self._rates(net, layer.train)
        frozen, partly = set(), False
        if rated is not None:
            if self._frozen is None or self._frozen[0] is not rated:
                still = [(id(t), bool((m == 0).any()), bool((m == 0).all())) for t, m in zip(*rated)]
                self._frozen = (rated, {i for i, some, _ in still if some}, any(some and not whole for _, some, whole in still))
            _, frozen, partly = self._frozen
        if partly and not self._told_frozen:
            self._told_frozen = True
            self.notices.append("Layers with frozen weights are left out of the weight constraint.")
        return [(tensors[name], self._singular[1][name]) for name, p in constrain.matrices(net) if id(p) not in frozen]

    def _rates(self, net, spec) -> tuple[list[torch.Tensor], list[torch.Tensor]] | None:
        """The masks of spec.rates for this network (see TrainSpec.rates), made again only when the
        network or the rates change. A column's entry covers the weights and biases into it (chain
        layer column - 1), a neuron's its row and bias, a weight's that one weight; they multiply."""
        if not spec.rates:
            self._rate_masks = self._rate_key = None
            return None
        chain = wview.chain(net)
        key = (id(net), tuple(id(p) for parts, b in chain for p in [*parts, b]), json.dumps(spec.rates, sort_keys=True))
        if key == self._rate_key:
            return self._rate_masks
        tensors, masks = [], []
        for l, (parts, bias) in enumerate(chain):
            mine = [r for r in spec.rates if r["column"] == l + 1]
            if not mine:
                continue
            rows, cols = parts[0].shape[0], sum(p.shape[1] for p in parts)
            w = torch.ones(rows, cols)
            b = torch.ones(rows)
            for r in mine:
                f = 0.0 if r["frozen"] else float(r["scale"])
                n, i = r["neuron"], r["input"]
                if n is not None and not 0 <= n < rows or i is not None and not 0 <= i < cols:
                    continue  # not this network's: left for the session to drop
                if n is None:
                    w *= f
                    b *= f
                elif i is None:
                    w[n] *= f
                    b[n] *= f
                else:
                    w[n, i] *= f
            at = 0
            for p in parts:
                m = w[:, at : at + p.shape[1]]
                at += p.shape[1]
                if not torch.all(m == 1):
                    tensors.append(p)
                    masks.append(m.to(p.device, p.dtype).contiguous())
            if bias is not None and not torch.all(b == 1):
                tensors.append(bias)
                masks.append(b.to(bias.device, bias.dtype))
        self._rate_key, self._rate_masks = key, ((tensors, masks) if tensors else None)
        return self._rate_masks

    def _anneal(self, net, spec) -> None:
        """Open the Fourier window as far as this step has come: the picture shown is the one trained."""
        band = getattr(net, "band", None)
        if band is None:
            return
        progress = self.step / spec.fourier_anneal if spec.fourier_anneal > 0 else 1.0
        if progress < 1 or not bool((band == 1).all()):
            band.copy_(fourier_window(net.waves, progress))

    def _set_lr(self, spec) -> None:
        """The rate for the next step, on every group: the first layer's times first_lr."""
        self.lr = learning_rate(spec, self.step, self.start_step)
        if self._eased_from is not None:
            if self.step - self._eased_from >= EASE:
                self._eased_from = None
            else:
                self.lr *= (self.step - self._eased_from + 1) / EASE
        for group in self._opt.param_groups:
            group["lr"] = self.lr * (spec.first_lr if group.get("slow") else 1.0)

    def _source_key(self, o: Objective):
        """Changes when the picture an objective compares against would."""
        s = self._slice
        if o.source == "layers":  # the target layers as they are arranged now, with what is clipped onto them
            return self._looks_key(None)
        if o.source == "vignette":
            return (o.size, o.softness)
        if o.source == "layer":  # that layer as it is now: its settings and, for a network, its weights
            return self._looks_key(o.layer)
        if o.source == "original":  # the layer's kept weights, seen through its current settings
            layer = s["layer"]
            settings = json.dumps([dataclasses.asdict(layer.net), layer.z, dataclasses.asdict(layer.transform), layer.effects_on, [dataclasses.asdict(e) for e in layer.effects], layer.train.through_effects], sort_keys=True, default=str)
            if self.ctx.nets.anchor(layer) is None:  # none kept yet: it would be the layer as it is now
                now = torch.cat([p.detach().flatten() for p in self.ctx.nets.get(layer).parameters()])
                return ("now", *torch.stack([now.sum(), now.abs().sum(), (now * torch.arange(1, len(now) + 1, device=now.device)).sum()]).tolist(), settings)
            return (self.ctx.nets.anchor_version(layer), settings)
        return (o.asset, o.fit)

    def _looks_key(self, layer_id: str | None) -> str:
        """Changes when a layer's picture would, or (None) that of the target: with their settings, those of what
        groups hold, of the groups they are in and of the layers they read, and the weights of every network
        among them. Every edit makes a new document, so an answer holds as long as it is the same one. A target
        that reads the layer being trained follows it from preview to preview, as the canvas does."""
        doc = self._slice["doc"]
        if self._looks[0] is not doc:
            self._looks = (doc, {})
        known = self._looks[1]
        previews = self.step // max(1, self._slice["layer"].train.preview_every) if self._slice["layer"].train else 0
        if layer_id in known and known[layer_id][0] in (None, previews):
            return known[layer_id][1]
        layers = doc.layers
        order = Order(layers)
        if layer_id is None:
            aims = [l for base, clipped in groups(layers) if in_target(order, base) for l in (base, *clipped)]
            around = {g.id for l in aims for g in order.above(l)}  # a target in a group that is not one has the group's look
        else:
            aims, around = [l for l in layers if l.id == layer_id], set()
        used = read_closure(layers, [l.id for l in aims])
        used |= read_closure(layers, [r for l in layers if l.id in around for r in reads(l)])
        looks, tensors = [], []
        for l in layers:
            if l.id not in used and l.id not in around:
                continue
            row = dataclasses.asdict(l)
            for key in ("name", "folded", "train", "trained_steps"):  # nothing of the picture
                row.pop(key, None)
            looks.append(row)
            if isinstance(l, CPPNLayer) and l.id != self.layer_id:
                tensors += [p.detach() for p in self.ctx.nets.get(l).parameters()]
        follows = previews if self.layer_id in used else None
        told = [layer_id, dataclasses.asdict(doc.canvas), [l.id for l in aims], looks, _fingerprint(tensors), follows]
        key = hashlib.sha1(json.dumps(told, sort_keys=True, default=str).encode()).hexdigest()
        if self.ctx.picture_key is not None:  # a session's document: never changed in place
            known[layer_id] = (follows, key)
        return key

    def _source_image(self, o: Objective, width: int, height: int) -> torch.Tensor:
        """(H, W, 4): what to compare against; alpha is 0 where nothing is asked for."""
        s, ctx = self._slice, self.ctx
        if o.source == "layers":
            image = composite_region(s["doc"], s["region"], ctx, target=True)
            if float(image[..., 3].max()) <= 0:
                raise ValueError("there is nothing to train toward: mark a layer as a target (the target icon in the layer list) and make sure it is visible")
            return image
        if o.source == "vignette":
            return self._part(lambda w, h: L.vignette(w, h, o.size, o.softness, ctx.device), width, height)
        if o.source == "layer":
            other = next((l for l in s["doc"].layers if l.id == o.layer), None)
            if other is None:
                raise ValueError("the layer this objective aims at is no longer in the project: choose another")
            if other.id == s["layer"].id:
                raise ValueError("a layer cannot be trained toward itself: choose another layer, or its original")
            if self.layer_id in {l.id for l in Order(s["doc"].layers).block(other)}:
                raise ValueError("a layer cannot be trained toward a group it is in: choose another layer, or its original")
            return composite_region(Document(s["doc"].canvas, alone(s["doc"].layers, other)), s["region"], ctx)  # by itself, shown or not
        if o.source == "original":
            layer = s["layer"]
            original = CPPNNet(layer.net)
            # a run has taken its original by now; a chart or a preview must not, so before one it reads the weights as they are
            original.load_state_dict(ctx.nets.anchor(layer) or ctx.nets.get(layer).state_dict())
            original.to(ctx.device)
            z = torch.tensor(layer.z, dtype=torch.float32, device=ctx.device)
            drawn, pad = grid_for(layer, s["doc"].canvas, s["region"])  # as wide as the effects need to read around
            flat = self._flat() if drawn == s["region"] else layer_points(layer, s["doc"].canvas, region_grid(drawn, ctx.device), drawn).reshape(-1, 2)
            kept = to_rgba(original(build_inputs(layer.net, flat, ctx, s["aspect"], pixel_size(drawn) / layer.transform.scale), z), layer.net).reshape(drawn.height, drawn.width, 4)
            return through_effects(kept, layer, drawn, pad, canvas=s["doc"].canvas)  # seen as the layer is, so it compares like with like
        return self._part(lambda w, h: L.fit_target(ctx.assets, o.asset, w, h, o.fit, ctx.device), width, height)

    def _part(self, make, width: int, height: int) -> torch.Tensor:
        """A picture made for the whole canvas (`make(width, height)`), for the slice's grid: all
        of it, or the part a fitted grid covers, cut from the whole canvas at that grid's scale."""
        crop = self._slice["crop"]
        if crop is None:
            return make(width, height)
        wv, hv, x0, y0 = crop
        return make(wv, hv)[y0 : y0 + height, x0 : x0 + width].clone()

    def _flat(self) -> torch.Tensor:
        """The slice's grid in the layer's own space, (N, 2)."""
        s = self._slice
        if s["flat"] is None:
            s["flat"] = layer_points(s["layer"], s["doc"].canvas, region_grid(s["region"], self.ctx.device), s["region"]).reshape(-1, 2)
        return s["flat"]

    def _look(self, doc: Document, layer: CPPNLayer, region: Region, crop, keys: dict, flat=None) -> None:
        """Point the trainer at a grid: targets and sources are worked out for this one."""
        canvas = doc.canvas
        self._slice = {"doc": doc, "layer": layer, "region": region, "crop": crop, "flat": flat, "aspect": canvas.width_px / canvas.height_px, "px": pixel_size(region) / layer.transform.scale, "keys": keys}

    def _asked(self, o: Objective, width: int, height: int) -> torch.Tensor | None:
        """(H, W) bool: where on the slice's grid a picture objective asks for something. None
        when it asks for the layer's transparency everywhere."""
        chosen = [c for c in (o.channels or "rgba") if c != "a" or self._slice["layer"].net.alpha]
        if "a" in chosen and o.outside != "free":
            return None
        return self._target(o, width, height)[..., 3] > COVERED

    def _situation(self, layer: CPPNLayer, spec, objectives: list[Objective]) -> tuple:
        """Changes when where the objectives ask for something might."""
        told = json.dumps([[dataclasses.asdict(o) for o in objectives], dataclasses.asdict(layer.transform), dataclasses.asdict(layer.mask) if layer.mask else None, spec.mask_aware, spec.emphasis, layer.net.output, layer.net.alpha], sort_keys=True, default=str)
        return (told, tuple(self._slice["keys"].setdefault(o.id, self._source_key(o)) for o in objectives))

    def _fitted(self, doc: Document, layer: CPPNLayer, spec, objectives: list[Objective], whole: Region, keys: dict, width: int, height: int, max_zoom: float = S.MAX_ZOOM):
        """The grid of about `width` x `height` pixels fitted to the part of the canvas the picture
        objectives ask about, and its crop (see sampling.focus). `whole` is the even training grid."""
        canvas, ctx = doc.canvas, self.ctx
        self._look(doc, layer, whole, None, keys)
        cover = torch.zeros(whole.height, whole.width, dtype=torch.bool, device=ctx.device)
        for o in objectives:
            if o.outside == "fade" and "a" in (o.channels or "rgba") and layer.net.alpha:
                return canvas_region(canvas, width, height), None  # a fade is measured from the whole outline
            asked = self._asked(o, whole.width, whole.height)
            cover |= True if asked is None else asked
        if spec.mask_aware and layer.mask is not None:
            cover &= render_mask(layer, canvas, whole, ctx) > COVERED
        return S.focus(canvas, cover, width, height, max_zoom)

    def aim(self, doc: Document, layer: CPPNLayer, o: Objective, width: int, height: int, plain: bool = False) -> torch.Tensor:
        """(H, W, 4): what a picture objective trains `layer` toward at this size. The target's
        colours, and in alpha what the layer's transparency is asked to be (its fade included).
        Where the target is empty its colours are not trained: those pixels are a middle grey.
        `plain` keeps the target's own transparency in alpha: the target itself, whatever is asked.
        Uses this trainer's own slice, so call it on a trainer that is not running."""
        canvas, device = doc.canvas, self.ctx.device
        region = canvas_region(canvas, width, height)
        flat = layer_points(layer, canvas, region_grid(region, device), region).reshape(-1, 2)
        px = pixel_size(region) / layer.transform.scale
        self._slice = {"doc": doc, "layer": layer, "region": region, "crop": None, "flat": flat, "aspect": canvas.width_px / canvas.height_px, "px": px, "keys": {}}
        with torch.no_grad():
            plain = plain or o.kind == "map"  # its target is read, not aimed at: shown as it is
            target = self._source_image(o, width, height) if plain else self._target(o, width, height)
        colours = torch.where(target[..., 3:4] > 0, target[..., :3], torch.full_like(target[..., :3], 0.5))
        return torch.cat([colours, target[..., 3:4] if plain else target[..., 4:5]], dim=-1)

    def edge_picture(self, doc: Document, layer: CPPNLayer, o: Objective, long_side: int) -> torch.Tensor:
        """(H, W) from 0 to 1: the target's edges as an image goal's mix reads them, its gradient or, with that at
        0, its Laplacian. Read at the training resolution, then shrunk to `long_side`: the finest are thinner
        than a pixel of a small picture. Uses this trainer's own slice, as `aim` does."""
        aspect = doc.canvas.width_px / doc.canvas.height_px
        width, height = grid_size(layer.train.resolution, aspect)
        picture = self.aim(doc, layer, o, width, height, plain=True)
        with torch.no_grad():
            y, a = L.luma(picture[..., :3]), picture[..., 3]
            middle = (y * a).sum() / a.sum().clamp_min(1e-6)  # its empty parts as its own mean: no edge around a cut-out
            seen = E.strength(middle + a * (y - middle), edge_sigma(o, self._slice["region"], aspect), laplacian=o.mix_gradient <= 0 < o.mix_laplacian)
            return L.coarsen(seen, min(1.0, long_side / max(width, height))).clamp(0, 1)

    def chart(self, doc: Document, layer: CPPNLayer, o: Objective, width: int, height: int) -> dict:
        """What a goal's chart in the Train tab draws, the layer as it is now beside what the goal
        aims at, at this size. "histogram" (a picture goal: shares of its pixels by brightness, one
        colour, opacity or, for Structure, edge strength), "channels" (a picture goal on several of
        those: {"series": [{"of", "target", "layer"}]}, each colour and opacity), "profile" (a vignette: the mean from the middle out to the corners),
        "spectrum" (log power by detail size, coarse to fine), "style" (palettes, and how far the
        texture is at each size from 0 the same to 1 far) or "layers" (a weight anchor: how far
        each layer's weights have moved, 0 not at all, and in "weights" the spread of all of them
        beside the anchor's). A spectrum and a style also have "tones", the histograms of their
        pictures as they are compared (none for a falloff, which has no picture). Uses this
        trainer's own slice and targets, so call it on a trainer that is not running."""
        if o.kind == "anchor":
            net = self.ctx.nets.get(layer)
            return {"type": "layers", **weight_chart(net, self.ctx.nets.anchor(layer) or net.state_dict())}
        if o.kind not in ("image", "spectral", "style"):
            raise ValueError(f"a {o.kind} goal has no chart")
        canvas, device = doc.canvas, self.ctx.device
        region = canvas_region(canvas, width, height)
        flat = layer_points(layer, canvas, region_grid(region, device), region).reshape(-1, 2)
        self._slice = {"doc": doc, "layer": layer, "region": region, "crop": None, "flat": flat, "aspect": canvas.width_px / canvas.height_px, "px": pixel_size(region) / layer.transform.scale, "keys": {}}
        with torch.no_grad():
            z = torch.tensor(layer.z, dtype=torch.float32, device=device)
            made = to_rgba(self.ctx.nets.get(layer)(build_inputs(layer.net, flat, self.ctx, self._slice["aspect"], self._slice["px"]), z), layer.net).reshape(height, width, 4)
            made = through_effects(made, layer, region, canvas=canvas)  # the layer as the canvas shows it, as training compares it
            picture = lambda: self._target(dataclasses.replace(o, kind="image", outside="free"), width, height)  # what is compared against, kept between charts
            if o.kind == "spectral":
                target = self._target(o, width, height)
                mine = L.radial_spectrum(made[..., :3], target.shape[-1] + 1, colour=o.spectrum_colour)
                if target.dim() == 2:  # in colour: the mean of the three, on both sides
                    target = target.mean(0)
                if mine.dim() == 2:
                    mine = mine.mean(0)
                both = _floats(torch.cat([target, mine]))
                n = target.shape[-1]
                tones = [] if o.spectrum == "slope" else tone_histograms(picture()[..., :3], made[..., :3], o.spectrum_colour)
                return {"type": "spectrum", "target": both[:n], "layer": both[n:], "band": [o.band_low, o.band_high], "tones": tones}
            if o.kind == "style":
                # both as the loss sees them: whole pictures, empty parts black, faint ones at full strength
                theirs, mine = L.with_colour(picture()[..., :3], o.style_colour), L.with_colour(made[..., :3], o.style_colour)
                gaps = None
                if L.vgg_weights_present():
                    grams = self._target(o, width, height)
                    gaps = style_gaps([L.gram(f) for f in self._vgg(mine)], grams)
                return {"type": "style", "target": palette(theirs), "layer": palette(mine), "gaps": gaps, "tones": tone_histograms(theirs, mine, o.style_colour > 0)}
            target = self._target(o, width, height)
            chosen = [c for c in (o.channels or "rgba") if c != "a" or layer.net.alpha]
            colours = [i for i, c in enumerate("rgb") if c in chosen]
            if o.source == "vignette":
                of = "opacity" if "a" in chosen else "brightness"
                mine = made[..., 3] if of == "opacity" else made[..., colours].mean(-1) if colours else L.luma(made[..., :3])
                return {"type": "profile", "of": of, "target": radial_profile(target[..., 4]), "layer": radial_profile(mine), "edge": 1 / math.sqrt(2)}
            inside = target[..., 3] > COVERED
            bright = (lambda t: L.luma(t[..., :3])) if len(colours) == 3 else (lambda t: t[..., colours].mean(-1))
            series = []
            if colours and o.metric == "ssim":  # Structure: how strong the edges are, not the tones
                # as the loss sees the target: where it is see-through, the layer's own picture (losses.structure_loss)
                alpha = target[..., 3:4]
                seen = torch.cat([alpha * target[..., :3] + (1 - alpha) * made[..., :3], target[..., 3:]], dim=-1)
                if not reads_edges(o):  # else they are charted below, read as wide as the goal reads them
                    series.append({"of": "edges", "target": histogram(edge_strength(bright(seen)), inside), "layer": histogram(edge_strength(bright(made)), inside)})
            elif o.metric == "luma" and len(colours) > 1:  # Brightness: the colours' brightness is what is compared
                series.append({"of": "brightness", "target": histogram(bright(target), inside), "layer": histogram(bright(made), inside)})
            else:  # each colour compared on its own: each its own histogram
                series += [{"of": ("red", "green", "blue")[i], "target": histogram(target[..., i], inside), "layer": histogram(made[..., i], inside)} for i in colours]
            if colours and reads_edges(o):
                sigma = edge_sigma(o, region, self._slice["aspect"])
                alpha = target[..., 3:4]
                seen = alpha * target[..., :3] + (1 - alpha) * made[..., :3]
                series.append({"of": "edges", "target": histogram(E.strength(bright(seen), sigma), inside), "layer": histogram(E.strength(bright(made), sigma), inside)})
            if "a" in chosen and o.metric != "ssim":  # Structure: the edges alone
                where = inside if o.outside == "free" else torch.ones_like(inside)
                series.append({"of": "opacity", "target": histogram(target[..., 4], where), "layer": histogram(made[..., 3], where)})
            if len(series) == 1:
                return {"type": "histogram", **series[0]}
            return {"type": "channels", "series": series}

    def samples(self, doc: Document, layer: CPPNLayer, n: int) -> dict:
        """Where one training step of `layer` looks, chosen as run() chooses: "grid" (the even grid
        over the canvas), "area" (that grid fitted to what the picture goals cover) or "scatter"
        (`n` of the points a step draws). Returns the sampling, the region its grid covers, how
        many pixels or points a step compares, and the points in document coordinates, (N, 2).
        With scattered points: which goals they are for ("scattered"), and which train on the grid
        fitted to their targets instead ("fitted", ids) and that grid's region ("fitted_region").
        Uses this trainer's own slice and targets, so call it on a trainer that is not running."""
        spec, canvas, device = layer.train, doc.canvas, self.ctx.device
        aspect = canvas.width_px / canvas.height_px
        width = spec.resolution if aspect >= 1 else max(8, round(spec.resolution * aspect))
        height = spec.resolution if aspect < 1 else max(8, round(spec.resolution / aspect))
        whole = canvas_region(canvas, width, height)
        objectives = [o for o in spec.objectives if trains(o, layer)]
        pictures = [o for o in objectives if o.kind == "image"]
        scattered = [o for o in pictures if sampling_of(layer) == "scatter" and pointwise(o)]
        keys: dict = {}
        with torch.no_grad():
            if scattered:
                self._look(doc, layer, whole, None, keys)
                cloud = self._gather(doc, layer, spec, scattered, whole, keys)
                points = S.to_document(cloud["region"], S.draw(cloud["density"], max(1, int(n))))
                fit = fitted_goals(layer, pictures)
                fitted_region = None
                if fit:
                    self._look(doc, layer, whole, None, keys)
                    fitted_region, _ = self._fitted(doc, layer, spec, fit, whole, keys, width, height)
                return {"sampling": "scatter", "region": cloud["region"], "count": spec.points or width * height, "points": points,
                        "scattered": [o.id for o in scattered], "fitted": [o.id for o in fit], "fitted_region": fitted_region}
            region, sampling = whole, "grid"
            fit = fitted_goals(layer, pictures)
            if fit:
                self._look(doc, layer, whole, None, keys)
                region, _ = self._fitted(doc, layer, spec, fit, whole, keys, width, height)
                sampling = "area"
            return {"sampling": sampling, "region": region, "count": region.width * region.height, "points": region_grid(region, device).reshape(-1, 2)}

    def _original_weights(self) -> dict:
        layer = self._slice["layer"]
        key = ("anchor", self.ctx.nets.anchor_version(layer))
        if key not in self._targets:
            self._targets[key] = {k: v.to(self.ctx.device) for k, v in self.ctx.nets.ensure_anchor(layer).items()}
        return self._targets[key]

    def _target(self, o: Objective, width: int, height: int):
        """What this objective compares against, computed once per (objective settings, source, size)."""
        if o.kind == "spectral" and o.spectrum == "slope":
            key = (o.kind, o.beta)
        else:
            fade = (o.feather, o.edge) if o.kind == "image" and o.outside == "fade" else None
            look = (o.style_scale, o.style_colour) if o.kind == "style" else (o.spectrum_colour,) if o.kind == "spectral" else (o.map_from,) if o.kind == "map" else ()
            key = (o.kind, o.source, self._slice["keys"].setdefault(o.id, self._source_key(o)), self._slice["region"], fade, look)
        if key not in self._targets:
            if len(self._targets) >= MAX_TARGETS:  # a long session of moving things about: start over
                self._targets.clear()
            device = self.ctx.device
            if o.kind == "spectral" and o.spectrum == "slope":
                value = L.slope_spectrum(o.beta, device=device)
            else:
                with torch.no_grad():
                    image = self._source_image(o, width, height)
                if o.kind == "image":
                    # a fifth plane: what the layer's transparency aims at. The target's own
                    # transparency where it has any; the brightness of a target that is opaque.
                    see_through = float(image[..., 3].min()) < 0.999
                    aim = image[..., 3] if see_through else L.luma(image[..., :3])
                    if o.outside == "fade":  # solid on the target, fading out around its outline
                        aim = L.feathered_alpha(image[..., 3], o.feather, o.edge)
                    value = torch.cat([image, aim[..., None]], dim=-1)
                elif o.kind == "map":
                    value = M.target_map(image, o.map_from)
                elif o.kind == "spectral":
                    value = L.radial_spectrum(image[..., :3], colour=o.spectrum_colour)
                else:
                    if self._vgg is None:
                        self._vgg = L.load_vgg(device)
                    with torch.no_grad():
                        value = [L.gram(f) for f in self._vgg(L.with_colour(L.scaled(image[..., :3], o.style_scale), o.style_colour))]
            if len(self._targets) > 32:
                self._targets.clear()
            self._targets[key] = value
        return self._targets[key]

    def _gather(self, doc: Document, layer: CPPNLayer, spec, objectives: list[Objective], whole: Region, keys: dict, long_side: int = ATLAS) -> dict:
        """What scattered points and patches are drawn from and compared with: over the part of
        the canvas these objectives ask about, a closer picture of each one's target (`long_side`
        pixels or so along its long side), and how likely a point is to land on each of its pixels."""
        canvas, ctx = doc.canvas, self.ctx
        k = max(long_side, spec.resolution) / max(whole.width, whole.height)
        width, height = round(whole.width * k), round(whole.height * k)
        # fitted to a small target the picture is cut from one of the whole canvas: keep that one within 4096 pixels
        region, crop = self._fitted(doc, layer, spec, objectives, whole, keys, width, height, max_zoom=4096 / max(long_side, spec.resolution))
        self._look(doc, layer, region, crop, keys)
        shown = render_mask(layer, canvas, region, ctx) if spec.mask_aware and layer.mask is not None else None
        planes, density = [], torch.zeros(region.height, region.width, device=ctx.device)
        for o in objectives:
            target = self._target(o, region.width, region.height)
            asked = self._asked(o, region.width, region.height)
            cover = torch.ones_like(density) if asked is None else asked.to(density.dtype)
            if shown is not None:
                cover = cover * (shown > COVERED)
            seen = torch.cat([target[..., :3] * target[..., 3:4], target[..., 4:5]], dim=-1)  # colours where there are any, and the transparency aimed at
            density += o.weight * S.density(cover, S.detail(seen), spec.emphasis)
            planes.append(target)
        if shown is not None:
            planes.append(shown.unsqueeze(-1))
        return {"region": region, "px": pixel_size(region) / layer.transform.scale, "density": density, "planes": torch.cat(planes, dim=-1), "masked": shown is not None}

    def _patch_side(self, spec, aspect: float) -> int:
        """How closely the targets are kept for patches: enough for the smallest patch's pixels, within reason."""
        long, short = 2.0 * max(aspect, 1.0), 2.0 * min(aspect, 1.0)
        return min(PATCH_ATLAS, max(ATLAS, round(long * spec.patch_size / (spec.patch_min * short))))

    def _cut(self, cloud: dict, spec, whole: Region) -> tuple | None:
        """One step's patches: their pixel centres (K, P, P, 2) and boxes (K, 4) in document
        coordinates, how many times closer than the even grid the farthest and the closest look,
        the targets read at those very pixels (K, P, P, planes), which of each patch's pixels
        count (K, P, P) and how many of the patches were drawn. The drawn ones come first, each
        the square around its shape, of which only the pixels inside count. The random ones do
        not overlap each other, each has a size of its own, and more of them land where the
        targets have detail. None when there is nowhere to put one."""
        region, size = cloud["region"], spec.patch_size
        if "cells" not in cloud:  # the density on a coarse map, for placing; the targets at several scales, for reading
            f = PLACE_CELLS / max(region.width, region.height)
            cells = (max(1, round(region.height * f)), max(1, round(region.width * f)))
            cloud["cells"] = F.adaptive_avg_pool2d(cloud["density"][None, None], cells)[0, 0]
            cloud["levels"] = S.pyramid(cloud["planes"], 3)
        cells, levels = cloud["cells"], cloud["levels"]
        cell_x, cell_y = (region.x1 - region.x0) / cells.shape[1], (region.y1 - region.y0) / cells.shape[0]
        short = min(whole.x1 - whole.x0, whole.y1 - whole.y0)  # the canvas's short side
        low, high = math.log(spec.patch_min), math.log(spec.patch_max)
        sides = [max(1, round(short * math.exp(random.uniform(low, high)) / cell_x)) for _ in range(spec.patches)]
        placed = S.place(cells, sides)
        shapes = spec.drawn_patches
        if not placed and not shapes:
            return None
        device = cloud["density"].device
        drawn = []
        for shape in shapes:  # the square around it, as wide as the shape is wide or tall
            xs, ys = [p[0] for p in shape], [p[1] for p in shape]
            cx, cy, half = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(max(xs) - min(xs), max(ys) - min(ys)) / 2
            drawn.append([cx - half, cy - half, cx + half, cy + half])
        boxes = torch.tensor(drawn + [[region.x0 + x * cell_x, region.y0 + y * cell_y, region.x0 + (x + k) * cell_x, region.y0 + (y + k) * cell_y] for x, y, k in placed], dtype=torch.float32, device=device)
        points = S.patch_points(boxes, size)
        counts = torch.ones(points.shape[:3], device=device)
        for j, shape in enumerate(shapes):
            counts[j] = S.inside(points[j].reshape(-1, 2), torch.tensor(shape, dtype=torch.float32, device=device)).reshape(size, size)
        there = []
        for j in range(boxes.shape[0]):  # a patch that covers more reads a coarser copy of the targets
            planes = levels[S.level(float(boxes[j, 2] - boxes[j, 0]) / size / pixel_size(region), len(levels))]
            scale = torch.tensor([planes.shape[1] / region.width, planes.shape[0] / region.height], device=device)
            there.append(S.read(planes, S.to_grid(region, points[j].reshape(-1, 2)) * scale).reshape(size, size, -1))
        closer = pixel_size(whole) * size / (boxes[:, 2] - boxes[:, 0])
        return points, boxes, (float(closer.min()), float(closer.max())), torch.stack(there), counts, len(shapes)

    def _close_up(self, cloud: dict, cut: tuple, made: torch.Tensor, objectives: list[Objective], net) -> dict:
        """Each picture objective's loss on this step's patches, averaged over them. `cut` is what
        _cut gave, `made` what the network made at those pixels, (K * P * P, 4)."""
        points, boxes, zoom, there, counts, drawn = cut
        k, size = points.shape[:2]
        made = made.reshape(k, size, size, 4)
        shown = there[..., -1] * counts if cloud["masked"] else counts
        weights = [None if j >= drawn and not cloud["masked"] else shown[j] for j in range(k)]  # a random patch counts whole
        values = {}
        for i, o in enumerate(objectives):
            target = there[..., 5 * i : 5 * i + 5]
            each = [self._loss(o, made[j], weights[j], net, target=target[j]) for j in range(k)]
            values[o.id] = torch.stack(each).mean()
        self.look = {"step": self.step + 1, "zoom": zoom, "size": size, "boxes": boxes, "drawn": drawn, "target": there[..., :5].detach(), "made": made.detach()}
        return values

    def patch_example(self, doc: Document, layer: CPPNLayer) -> dict | None:
        """The patches one step of `layer` would look at, as `look` holds them but with nothing
        made yet: for showing before a run. None when it would not train on patches. Uses this
        trainer's own slice and targets, so call it on a trainer that is not running."""
        spec, canvas = layer.train, doc.canvas
        aspect = canvas.width_px / canvas.height_px
        width = spec.resolution if aspect >= 1 else max(8, round(spec.resolution * aspect))
        height = spec.resolution if aspect < 1 else max(8, round(spec.resolution / aspect))
        whole = canvas_region(canvas, width, height)
        pictures = [o for o in spec.objectives if trains(o, layer) and o.kind == "image"]
        if sampling_of(layer) != "patches" or not pictures:
            return None
        keys: dict = {}
        with torch.no_grad():
            self._look(doc, layer, whole, None, keys)
            cloud = self._gather(doc, layer, spec, pictures, whole, keys, self._patch_side(spec, aspect))
            cut = self._cut(cloud, spec, whole)
        if cut is None:
            return None
        _, boxes, zoom, there, _, drawn = cut
        return {"step": None, "zoom": zoom, "size": spec.patch_size, "boxes": boxes, "drawn": drawn, "target": there[..., :5], "made": None}

    def _loss(self, o: Objective, rgba: torch.Tensor, weight, net, target=None) -> torch.Tensor:
        """`target` is given when the pixels are scattered points and not the slice's grid."""
        if o.kind == "anchor":
            return L.weight_distance(net, self._original_weights())
        if o.kind in R.WEIGHT_KINDS:
            return R.UNIT[o.kind] * R.of_weights(o.kind, net)
        rgb = rgba[..., :3]
        h, w = rgb.shape[:2]
        if target is None:
            target = self._target(o, w, h)
        if o.kind == "image":
            # Each output the objective names is trained toward the target; a layer without
            # transparency has only its colours. All of them is the default.
            has_alpha = self._slice["layer"].net.alpha
            chosen = [c for c in (o.channels or "rgba") if c != "a" or has_alpha]
            if not chosen:
                raise ValueError("this objective trains transparency, and the layer has none: set its output to RGBA in the Network tab")
            colours = [i for i, c in enumerate("rgb") if c in chosen]
            inside = target[..., 3]  # 0 in the bars a "contain" fit leaves and where the target is empty: colour is free there
            pixel_weight = inside if weight is None else inside * weight
            loss = rgba.new_zeros(())
            if colours and reads_edges(o):
                loss = loss + self._edge_loss(o, rgba, target, colours, pixel_weight)
            pixels = None  # the mix: a term at 0 is not worked out
            if o.mix_pixels <= 0:
                pass
            elif len(colours) == 3 and o.metric == "ssim":
                pixels = L.structure_loss(rgb, target, pixel_weight, o.detail, o.scales)
            elif len(colours) == 3:
                pixels = L.image_loss(rgb, target[..., :3], o.metric, o.match_contrast, pixel_weight, o.detail, o.error, o.scales)
            elif colours:  # some of the colours: each against the same colour of the target
                pixels = L.image_loss(rgba[..., colours], target[..., colours], "mse", o.match_contrast, pixel_weight, o.detail, o.error, o.scales)
            if pixels is not None:
                loss = loss + (pixels if o.mix_pixels == 1 else o.mix_pixels * pixels)
            if "a" in chosen:
                # Where the target is empty it asks for nothing, of the transparency as of the
                # colour, unless the objective says to clear those places.
                alpha_weight = pixel_weight if o.outside == "free" else weight
                loss = loss + L.image_loss(rgba[..., 3], target[..., 4], "mse", False, alpha_weight, o.detail, o.error, o.scales)
            return loss
        if o.kind == "map":
            if o.map_to == "a" and not self._slice["layer"].net.alpha:
                raise ValueError("this objective trains transparency, and the layer has none: set its output to RGBA in the Network tab")
            return M.map_loss(rgba, target, o, weight)
        if o.kind == "spectral":
            return L.spectral_loss(rgb, target, o.band_low, o.band_high, o.spectrum_colour)
        if o.kind == "style":
            return L.style_loss(self._vgg(L.with_colour(rgb, o.style_colour)), target, o.style_weights)
        raise ValueError(f"the {o.kind} objective is not available yet")

    def _edge_loss(self, o: Objective, rgba: torch.Tensor, target: torch.Tensor, colours: list[int], weight) -> torch.Tensor:
        """The gradient and Laplacian terms of an image goal's mix, on its colours or their brightness (see edges.py)."""
        grey = len(colours) == 3 and o.metric != "mse"
        whole = colours == [0, 1, 2]

        def read(picture):
            return L.luma(picture[..., :3])[..., None] if grey else picture[..., :3] if whole else picture[..., colours]

        region = self._slice["region"]
        aim = self._target(o, region.width, region.height)  # all of it, also when `target` is a patch: balanced once
        sigma = edge_sigma(o, region, self._slice["aspect"])
        on = (o.mix_gradient > 0, o.mix_laplacian > 0)
        even = o.match_contrast and not (grey and o.metric == "ssim")  # as the pixels are compared
        told = (sigma, o.error, o.detail, o.scales, on, o.metric, even, tuple(colours))
        kept = self._gains.get(o.id)
        if kept is None or kept[0] is not aim or kept[1] != told:
            theirs = L._standardise(read(aim)) if even else read(aim)
            kept = self._gains[o.id] = (aim, told, E.gains(theirs, aim[..., 3], sigma, o.error, o.detail, o.scales, *on, relative=o.metric == "ssim" and grey))
        out, inside = read(rgba), target[..., 3:4]
        # where the target is see-through the layer's own picture, held fixed, stands behind it: no edge around a cut-out
        seen = inside * read(target) + (1 - inside) * out.detach()
        diff = L._standardise(out) - L._standardise(seen) if even else out - seen
        return E.loss(diff, weight, sigma, o.error, o.detail, o.scales, o.mix_gradient, o.mix_laplacian, kept[2])

    # -------------------------------------------------------------------- run

    def _made(self, net, z, layer: CPPNLayer, block: dict, part: slice | None = None, watch: list | None = None) -> torch.Tensor:
        """What the network makes of a block of a step's pixels, or of a part of it: (N, 4). `watch`: a list
        that gets what its neurons did there (CPPNNet.forward).
        A block is {"lxy": positions in the layer's space, or "inputs": the network's inputs
        already built, and "px": the size of a pixel}."""
        if block["inputs"] is not None:
            inputs = block["inputs"] if part is None else block["inputs"][part]
        else:
            lxy = block["lxy"] if part is None else block["lxy"][part]
            inputs = build_inputs(layer.net, lxy, self.ctx, self._slice["aspect"], block["px"])
        return to_rgba(net(inputs, z) if watch is None else net(inputs, z, watch=watch), layer.net)

    def _neighbours(self, grid_key, reads: dict | None, grid: Region) -> list:
        """The pairs of the grid's points that touch, for Smooth: kept while the grid is the same."""
        if self._pairs is None or self._pairs[0] != grid_key:
            at = grid if reads is None else reads["source"]
            self._pairs = (grid_key, R.neighbours(None if reads is None else reads["cells"], at.height, at.width, self.ctx.device))
        return self._pairs[1]

    def run(self, doc: Document, budget_s: float, until_step: int | None = None, between=None, waiting=None) -> dict:
        """Train for about `budget_s` seconds, or until the run has taken `until_step` steps.
        Returns {"steps": n, "preview": whether to repaint}.

        A step is taken whole whenever it fits in the graphics card's free memory (see room): that
        is fastest. One that does not fit is worked through chunk by chunk (see chunk_points),
        which costs a second pass but keeps it out of memory that is not there.
        `between()` is called between those chunks: it may let other work run, and returns True
        to have the step given up, which leaves the network as it was (the slice then ends).
        `waiting()` says whether other work is waiting: the slice then ends after the step it is on."""
        result = {"steps": 0, "preview": False}
        if self.status != "running" or (until_step is not None and self.step >= until_step):
            return result
        layer = self._layer(doc)
        if layer is None or layer.train is None:
            self._stop("The layer being trained is gone.")
            return result
        spec = layer.train
        objectives = [o for o in spec.objectives if trains(o, layer)]
        if not objectives:
            self._stop("Add an objective, or turn one on, to train.")
            return result

        ctx, canvas = self.ctx, doc.canvas
        aspect = canvas.width_px / canvas.height_px
        width = spec.resolution if aspect >= 1 else max(8, round(spec.resolution * aspect))
        height = spec.resolution if aspect < 1 else max(8, round(spec.resolution / aspect))
        whole = canvas_region(canvas, width, height)  # the even grid over the whole canvas
        pictures = [o for o in objectives if o.kind == "image"]
        sampling = sampling_of(layer)
        if sampling != spec.sampling and not self._told_grid:  # effects that read neighbours need the whole grid
            self._told_grid = True
            self.notices.append("Effects that read neighbours train on the full grid.")
        scattered = [o for o in pictures if sampling == "scatter" and pointwise(o)]
        patched = pictures if sampling == "patches" else []  # these are also compared on close-up patches
        neural = {o.kind for o in objectives if o.kind in R.NEURON_KINDS}  # Range and Smooth: read off the neurons, not the picture
        on_grid = [o for o in objectives if o not in scattered and o.kind not in R.NEURON_KINDS]
        if not patched:
            self.look = None
        if not scattered:
            self.spots = None
        started = time.perf_counter()
        net = None
        try:
            net = ctx.nets.get(layer)
            self._unsmooth(net)
            ctx.nets.ensure_anchor(layer)  # the original is whatever the layer was when training first began
            opt = self._optimizer(net, spec)
            self._refer(net, layer)
            self._anneal(net, spec)
            keys: dict = {}  # what each objective's source looks like now, worked out once a slice
            region, crop = whole, None
            fit = fitted_goals(layer, pictures)
            if fit:
                with torch.no_grad():
                    self._look(doc, layer, whole, None, keys)
                    situation = ("area", self._situation(layer, spec, fit), whole)
                    if self._focus is None or self._focus[0] != situation:
                        self._focus = (situation, self._fitted(doc, layer, spec, fit, whole, keys, width, height))
                    region, crop = self._focus[1]
            cloud = None
            if scattered or patched:
                with torch.no_grad():
                    self._look(doc, layer, whole, None, keys)
                    side = self._patch_side(spec, aspect) if patched else ATLAS
                    situation = (spec.sampling, side, self._situation(layer, spec, scattered or patched), whole)
                    if self._cloud is None or self._cloud[0] != situation:
                        self._cloud = (situation, self._gather(doc, layer, spec, scattered or patched, whole, keys, side))
                    cloud = self._cloud[1]
            canvas_grid, pad = grid_for(layer, canvas, region)  # the grid effects are applied on: wider than the area they read around
            px = pixel_size(canvas_grid) / layer.transform.scale
            # The grid and the network's inputs depend only on the layer's placement, its inputs and
            # the grid itself, so they are built once and kept until one of those changes.
            grid_key = (json.dumps([dataclasses.asdict(layer.net), dataclasses.asdict(layer.transform), [dataclasses.asdict(e) for e in split_effects(layer)[0]]], sort_keys=True, default=str), canvas_grid, aspect)
            if self._grid is None or self._grid[0] != grid_key:
                with torch.no_grad():
                    reads = shared_reads(layer, canvas, canvas_grid, ctx.device)
                if reads is None:
                    flat = layer_points(layer, canvas, region_grid(canvas_grid, ctx.device), canvas_grid).reshape(-1, 2)
                else:  # only the spots the warps read, once each
                    flat = to_layer_space(region_grid(reads["source"], ctx.device).reshape(-1, 2)[reads["cells"]], layer.transform)
                with torch.no_grad():
                    fixed = build_inputs(layer.net, flat, ctx, aspect, px) if spec.coord_noise <= 0 else None
                self._grid = (grid_key, flat, fixed, reads)
            _, flat, fixed, reads = self._grid
            if fixed is None and spec.coord_noise <= 0:  # noise was just turned off
                with torch.no_grad():
                    fixed = build_inputs(layer.net, flat, ctx, aspect, px)
                self._grid = (grid_key, flat, fixed, reads)
            self._look(doc, layer, region, crop, keys, flat if canvas_grid == region and reads is None else None)
            z0 = torch.tensor(layer.z, dtype=torch.float32, device=ctx.device)
            with torch.no_grad():
                weight = render_mask(layer, canvas, region, ctx) if spec.mask_aware else None
            draws_a_picture = any(draws(o) for o in on_grid)
            spare, per_point = room(ctx.device), point_bytes(layer.net) + neuron_bytes(layer.net, objectives)
            floor = step_floor(doc, layer, spec.resolution)
            if floor > spare:  # not even in chunks: say so now, rather than crawl in borrowed memory
                self._out_of_memory(doc, layer, floor, spare)
                return result
            params = list(net.parameters())
            whole_picture = picture_bytes(on_grid) * (region.width * region.height if draws_a_picture else 0)

            while True:
                z = z0 + spec.z_noise * torch.randn_like(z0) if spec.z_noise > 0 else z0
                # where this step looks: blocks of pixels the network is asked for
                blocks, points, cut = {}, None, None
                if scattered:  # points drawn afresh every step, each compared with the target at its own place
                    points = S.draw(cloud["density"], spec.points or width * height)
                    self.spots = (self.step + 1, cloud["region"], points[:SPOTS])
                    blocks["points"] = {"lxy": layer_points(layer, canvas, S.to_document(cloud["region"], points), whole), "inputs": None, "px": cloud["px"]}
                if patched:
                    cut = self._cut(cloud, spec, whole)
                    if cut is None:
                        self.look = None
                    else:
                        patch_px = float((cut[1][:, 2] - cut[1][:, 0]).mean()) / spec.patch_size / layer.transform.scale
                        blocks["patches"] = {"lxy": layer_points(layer, canvas, cut[0].reshape(-1, 2), whole), "inputs": None, "px": patch_px}
                # without the whole canvas, the patched goals look only at the patches, if there are any
                this_grid = on_grid if spec.whole_canvas or cut is None else [o for o in on_grid if o not in patched]
                grid_picture = any(draws(o) for o in this_grid)
                # Smooth compares neighbours, which only the grid has; Range reads every point there is
                if grid_picture or "smooth" in neural or (neural and not blocks):
                    if spec.coord_noise > 0:
                        blocks["grid"] = {"lxy": flat + spec.coord_noise * px * torch.randn_like(flat), "inputs": None, "px": px}
                    else:
                        blocks["grid"] = {"lxy": None, "inputs": fixed, "px": px}
                sizes = {name: (b["inputs"] if b["inputs"] is not None else b["lxy"]).shape[0] for name, b in blocks.items()}
                chunk = chunk_points(layer.net)
                split = sum(sizes.values()) > chunk and MARGIN * sum(sizes.values()) * per_point + whole_picture > spare
                seen = {name: [] for name in blocks if "range" in neural or (neural and name == "grid")}
                parts, short = None, 2.0 * min(aspect, 1.0) / pixel_size(canvas_grid)
                if split:
                    # Too much to hold at once. First what the network makes, without keeping what
                    # the backward pass needs; the losses then say how each pixel should change;
                    # further down the network is asked again chunk by chunk, to pass that on.
                    if "smooth" in neural:
                        parts = R.SmoothInParts(self._neighbours(grid_key, reads, canvas_grid), sizes["grid"], short)
                    reach = {name: parts.reach if parts is not None and name == "grid" else 0 for name in blocks}
                    made, ranged = {}, 0.0
                    with torch.no_grad():
                        for name, b in blocks.items():
                            outs = []
                            for i in range(0, sizes[name], chunk):
                                watch, own = [] if name in seen else None, min(chunk, sizes[name] - i)
                                outs.append(self._made(net, z, layer, b, slice(i, i + chunk + reach[name]), watch)[:own])
                                if "range" in neural:
                                    ranged = ranged + R.range_sum(R.first(watch, own), net.spec)
                                if parts is not None and name == "grid":
                                    parts.add(watch, i, own)
                            made[name] = torch.cat(outs)
                    for out in made.values():
                        out.requires_grad_(True)
                else:
                    made = {name: self._made(net, z, layer, b, watch=seen.get(name)) for name, b in blocks.items()}

                values = {}
                if scattered:
                    out = through_effects(made["points"].unsqueeze(1), layer, cloud["region"], canvas=canvas)
                    there = S.read(cloud["planes"], points).unsqueeze(1)
                    shown = there[..., -1] if cloud["masked"] else None
                    for i, o in enumerate(scattered):
                        values[o.id] = self._loss(o, out, shown, net, target=there[..., 5 * i : 5 * i + 5])
                rgba = None
                if grid_picture and reads is not None:  # the read spots into a picture of the whole canvas, read as the canvas reads it
                    src = reads["source"]
                    drawn = made["grid"].new_zeros(src.height * src.width, 4).index_copy(0, reads["cells"], made["grid"])
                    rgba = through_effects(drawn.reshape(src.height, src.width, 4), layer, canvas_grid, pad, canvas=canvas, reads=reads)
                elif grid_picture:
                    rgba = through_effects(made["grid"].reshape(canvas_grid.height, canvas_grid.width, 4), layer, canvas_grid, pad, canvas=canvas)
                for o in this_grid:
                    values[o.id] = self._loss(o, rgba, weight, net)
                if cut is not None:  # the whole canvas and the close-ups count the same
                    close = self._close_up(cloud, cut, through_effects(made["patches"].unsqueeze(1), layer, whole, canvas=canvas).squeeze(1), patched, net)
                    for o in patched:
                        values[o.id] = 0.5 * (values[o.id] + close[o.id]) if o.id in values else close[o.id]
                everywhere = sum(sizes.values())
                read_off = {}  # what Range and Smooth come to: without gradients in a split step, which adds them chunk by chunk
                if "range" in neural:
                    read_off["range"] = R.UNIT["range"] * ((ranged if split else sum(R.range_sum(w, net.spec) for w in seen.values())) / everywhere)
                if "smooth" in neural:
                    at = canvas_grid if reads is None else reads["source"]
                    pairs = None if split or reads is None else self._neighbours(grid_key, reads, canvas_grid)
                    read_off["smooth"] = R.UNIT["smooth"] * (parts.value() if split else R.smooth(seen["grid"], at.height, at.width, pairs, short))
                pull = dict.fromkeys(neural, 0.0)
                for o in objectives:
                    if o.kind in read_off:
                        values[o.id] = read_off[o.kind]
                        pull[o.kind] += o.weight
                total = sum(o.weight * values[o.id] for o in objectives)
                opt.zero_grad(set_to_none=True)
                if total.requires_grad:
                    total.backward()
                # the one place a step waits for the graphics card: every number it reports, read together
                read = torch.stack([total.detach(), *(v.detach() for v in values.values())]).tolist()
                if not math.isfinite(read[0]):
                    self._stop("The loss stopped being a number. Try a lower learning rate.")
                    break
                if split:
                    gave_way = False
                    for name, b in blocks.items():
                        wanted = made[name].grad  # how the losses want each of this block's pixels to change
                        smoothed = parts is not None and name == "grid"
                        for i in range(0, sizes[name], chunk) if wanted is not None or smoothed or "range" in neural else ():
                            if between is not None and between():
                                gave_way = True
                                break
                            watch, own = [] if name in seen else None, min(chunk, sizes[name] - i)
                            out = self._made(net, z, layer, b, slice(i, i + chunk + reach[name]), watch)[:own]
                            ends = [] if wanted is None else [(out, wanted[i : i + own])]
                            if "range" in neural:
                                ends.append((pull["range"] * R.UNIT["range"] / everywhere * R.range_sum(R.first(watch, own), net.spec), None))
                            if smoothed:
                                ends.append((pull["smooth"] * R.UNIT["smooth"] * parts.push(watch, i, own), None))
                            torch.autograd.backward([e for e, _ in ends], [g for _, g in ends])
                        if gave_way:
                            break
                    if gave_way:  # something more urgent turned up: the step is dropped, the network untouched
                        opt.zero_grad(set_to_none=True)
                        break
                if self._watch:
                    self._watch_step(net)
                with_grad = [p.grad for p in params if p.grad is not None]
                before = grad_histogram(with_grad) if with_grad and (self._ghist is None or self.step % GRAD_HIST_EVERY == 0) else None
                clipped = None
                if spec.grad_norm:  # every tensor's gradient to unit size
                    for g in with_grad:
                        g /= g.norm() + 1e-8
                if spec.clip_norm > 0:  # the whole gradient no longer than clip_norm
                    norm = torch.nn.utils.clip_grad_norm_([p for p in params if p.grad is not None], spec.clip_norm)
                    clipped = norm > spec.clip_norm
                    if self._watch:
                        self._clips.append(clipped)
                elif self._watch:
                    self._clips.append(torch.zeros((), dtype=torch.bool, device=ctx.device))
                if before is not None:
                    self._grad_step(before, with_grad, bool(spec.grad_norm), clipped)
                self._set_lr(spec)
                rated = self._rates(net, spec)
                kept = [t.detach().clone() for t in rated[0]] if rated is not None else None
                opt.step()
                if rated is not None:  # each update times its part's rate: p = old + (p - old) * mask
                    with torch.no_grad():
                        for t, old, mask in zip(rated[0], kept, rated[1]):
                            t.sub_(old).mul_(mask).add_(old)
                            if spec.optimizer == "madam":  # a rate above 1 never takes a weight through zero
                                t.copy_(torch.where(t * old < 0, old * 0.1, t))
                self.step += 1
                last = bool(spec.max_steps) and self.step - self.start_step >= spec.max_steps
                self._constrain(net, layer, now=last)
                self._smooth(net, spec)

                if self._watch:
                    self._trace_step(net, ctx.nets.anchor(layer), ctx.nets.anchor_version(layer))
                self._anneal(net, spec)
                result["steps"] += 1
                self.last = {"total": read[0], "objectives": dict(zip(values, read[1:]))}
                self._record()
                if self.step % spec.preview_every == 0:
                    result["preview"] = True
                if last:
                    self._stop("Reached the step limit.")
                    break
                if time.perf_counter() - started >= budget_s or (until_step is not None and self.step >= until_step) or (waiting is not None and waiting()):
                    break
        except torch.OutOfMemoryError:
            if ctx.device.type == "cuda":
                torch.cuda.empty_cache()
            self._out_of_memory(doc, layer, step_floor(doc, layer, spec.resolution), None)
        except Exception as e:  # a bad target, a missing model file: say so instead of dying silently
            self._stop(f"Training stopped: {e}")
        if net is not None:
            self._show_average(net, layer)
        elapsed = time.perf_counter() - started
        if result["steps"]:
            rate = result["steps"] / max(elapsed, 1e-6)
            self.steps_per_sec = rate if not self.steps_per_sec else 0.8 * self.steps_per_sec + 0.2 * rate
            if self.status == "stopped":
                result["preview"] = True
        return result

    def _unsmooth(self, net) -> None:
        """Back to the raw weights, which the steps work on: between slices the network showed their average."""
        raw, self._raw = self._raw, None
        params = list(net.parameters())
        if raw is not None and [r.shape for r in raw] == [p.shape for p in params]:
            with torch.no_grad():
                for p, r in zip(params, raw):
                    p.copy_(r)

    def _smooth(self, net, spec) -> None:
        """After a step: move the average of the weights toward them."""
        params = list(net.parameters())
        if spec.ema <= 0:
            self._average = None
            return
        with torch.no_grad():
            if self._average is None or [a.shape for a in self._average] != [p.shape for p in params]:
                self._average = [p.detach().clone() for p in params]
            else:
                for a, p in zip(self._average, params):
                    a.lerp_(p.detach(), 1.0 - spec.ema)

    def _show_average(self, net, layer: CPPNLayer) -> None:
        """At the end of a slice: the network shows the average, and keeps it once the run has stopped."""
        params = list(net.parameters())
        if self._average is None or [a.shape for a in self._average] != [p.shape for p in params]:
            return
        with torch.no_grad():
            if self.status != "stopped":
                self._raw = [p.detach().clone() for p in params]
            for p, a in zip(params, self._average):
                p.copy_(a)
            if self._constraint is not None and self._constrained_from is None:  # an average of held weights is not held
                constrain.hold_singular(self._held(net, layer, dict(net.named_parameters())), layer.train.constraint_strength)

    @contextlib.contextmanager
    def as_shown(self, net):
        """The network with the weights it shows, for a file written while a step is under way: the
        average, where the raw weights the step works on are in it. They are put back afterwards."""
        params = list(net.parameters())
        inside = self.status == "running" and self._raw is None and self._average is not None
        if not inside or [a.shape for a in self._average] != [p.shape for p in params]:
            yield
            return
        with torch.no_grad():
            raw = [p.detach().clone() for p in params]
            try:
                for p, a in zip(params, self._average):
                    p.copy_(a)
                yield
            finally:
                for p, r in zip(params, raw):
                    p.copy_(r)

    def _record(self) -> None:
        if self.step % self._keep_every == 0:
            self.history.append([self.step, self.last["total"], dict(self.last["objectives"]), self.lr])
        if len(self.history) > MAX_HISTORY:  # keep the chart's cost bounded on long runs
            self.history = self.history[::2]
            self._keep_every *= 2

    def info(self) -> dict:
        return {
            "layer": self.layer_id,
            "status": self.status,
            "step": self.step,
            "stepsPerSec": round(self.steps_per_sec, 2),
            "lr": self.lr,
            "losses": self.last,
            "message": self.message,
            "fitsResolution": self.fits,
            "grads": self.grad_report(),
        }


CHART_BINS = 32  # a histogram's bars
PROFILE_BINS = 24  # steps from the middle of the canvas out to its corners
PALETTE = 6  # colours in a palette


def _floats(t: torch.Tensor) -> list[float]:
    return [round(v, 4) if math.isfinite(v) else 0.0 for v in t.detach().float().cpu().tolist()]


@torch.no_grad()
def grad_histogram(grads: list[torch.Tensor]) -> torch.Tensor:
    """(GRAD_BINS,) shares of the gradients' non-zero values by size, on the device (no syncing):
    bar k holds 10^(GRAD_LO + k / GRAD_PER_DECADE) up to the next. All zeros when every value is 0."""
    g = torch.cat([t.detach().reshape(-1) for t in grads]).abs().float()
    at = ((torch.log10(g.clamp_min(1e-38)) - GRAD_LO) * GRAD_PER_DECADE).floor().clamp(0, GRAD_BINS - 1).long()
    counts = torch.zeros(GRAD_BINS, device=g.device).index_add_(0, at, (g > 0).float())
    return counts / counts.sum().clamp_min(1.0)


def histogram(values: torch.Tensor, where: torch.Tensor | None = None) -> list[float]:
    """Shares of `values` (0 to 1) in each of CHART_BINS bars from 0 to 1, counting only `where`."""
    v = values.flatten() if where is None else values[where]
    if v.numel() == 0:
        return [0.0] * CHART_BINS
    counts = torch.bincount((v.clamp(0, 1) * CHART_BINS).long().clamp(max=CHART_BINS - 1), minlength=CHART_BINS).float()
    return _floats(counts / counts.sum())


def edge_strength(values: torch.Tensor) -> torch.Tensor:
    """(H, W) brightness -> (H, W) how sharply it changes at each pixel, 0 flat to 1 a full black to
    white step from one pixel to the next or sharper, on a square-root scale so faint edges show."""
    v = torch.nn.functional.pad(values[None, None].float(), (1, 1, 1, 1), mode="replicate")[0, 0]
    dx = (v[1:-1, 2:] - v[1:-1, :-2]) / 2
    dy = (v[2:, 1:-1] - v[:-2, 1:-1]) / 2
    return (2 * torch.sqrt(dx * dx + dy * dy)).clamp(0, 1).sqrt()


def radial_profile(values: torch.Tensor) -> list[float]:
    """(H, W) averaged by distance from the middle, measured as the vignette measures it (1 at the
    middle of each edge), in PROFILE_BINS steps out to the corners."""
    h, w = values.shape
    y = (torch.arange(h, dtype=torch.float32, device=values.device) + 0.5) / h * 2 - 1
    x = (torch.arange(w, dtype=torch.float32, device=values.device) + 0.5) / w * 2 - 1
    r = torch.sqrt(x[None, :] ** 2 + y[:, None] ** 2) / math.sqrt(2)
    idx = (r * PROFILE_BINS).long().clamp(max=PROFILE_BINS - 1).flatten()
    sums = torch.zeros(PROFILE_BINS, device=values.device).scatter_add(0, idx, values.flatten().float())
    counts = torch.zeros(PROFILE_BINS, device=values.device).scatter_add(0, idx, torch.ones_like(sums[idx]))
    out, last = [], 0.0
    for s, c in zip(sums.tolist(), counts.tolist()):
        last = s / c if c else last  # a step no pixel falls in keeps the one before
        out.append(round(last, 4))
    return out


def palette(rgb: torch.Tensor) -> list[str]:
    """PALETTE colours, darkest to lightest: the pixels sorted by brightness, in equal shares, each
    share's mean colour as "#rrggbb"."""
    px = rgb.reshape(-1, 3)
    px = px[torch.argsort(L.luma(px))]
    means = torch.stack([part.mean(0) for part in torch.tensor_split(px, PALETTE)])  # read from the graphics card once
    return ["#%02x%02x%02x" % tuple(round(c * 255) for c in mean) for mean in means.clamp(0, 1).tolist()]


def style_gaps(grams: list[torch.Tensor], target_grams: list[torch.Tensor]) -> list[float]:
    """How far the texture is from the target's at each size, as the style loss measures it
    (relative to the target's own size), as a share: 0 the same, toward 1 far."""
    far = torch.stack([((g - t) ** 2).sum() / (t**2).sum().clamp_min(1e-12) for g, t in zip(grams, target_grams)]).tolist()
    return [round(d / (1 + d), 4) for d in far]


def tone_histograms(target: torch.Tensor, made: torch.Tensor, colour: bool) -> list[dict]:
    """The histograms of two (H, W, 3) pictures side by side: red, green and blue, or only their
    brightness. Counted together and read from the graphics card once."""
    of = ("red", "green", "blue") if colour else ("brightness",)
    planes = [t.reshape(-1, 3).T if colour else L.luma(t).reshape(1, -1) for t in (target, made)]
    at = (torch.cat(planes).clamp(0, 1) * CHART_BINS).long().clamp(max=CHART_BINS - 1)
    rows = at + torch.arange(at.shape[0], device=at.device)[:, None] * CHART_BINS
    shares = _floats(torch.bincount(rows.flatten(), minlength=at.shape[0] * CHART_BINS).float() / at.shape[1])
    row = lambda i: shares[i * CHART_BINS : (i + 1) * CHART_BINS]
    return [{"of": name, "target": row(i), "layer": row(i + len(of))} for i, name in enumerate(of)]


def weight_layer(name: str) -> str:
    """Which part of the network a parameter belongs to, named as the weights drawer names it."""
    part, _, rest = name.partition(".")
    if part == "readout":
        return "Out"
    if part == "hidden":
        return f"Layer {int(rest.split('.')[0]) + 2}"
    if part == "filters":  # a multiplicative network's: one for each layer
        return f"Layer {int(rest.split('.')[0]) + 1}"
    return "Fourier" if part in ("waves", "proj", "amp", "freq", "phase") else "Layer 1"


@torch.no_grad()
def weight_chart(net, original: dict[str, torch.Tensor]) -> dict:
    """What a weight anchor's charts draw: each of the network's layers, input to output, with how
    far its weights have moved from `original` as a share of their size (0 not at all), and the
    spread of all the weights now ("layer") beside the original's ("target"), from -reach to reach.
    Worked out on the CPU, where the original is kept: the weights are read once."""
    params = list(net.named_parameters())
    now = torch.cat([p.detach().flatten() for _, p in params]).float().cpu()
    then = torch.cat([original[name].detach().flatten() for name, _ in params]).float().cpu()
    moved: dict[str, list[float]] = {}
    at = 0
    for name, p in params:
        a, b = now[at : at + p.numel()], then[at : at + p.numel()]
        at += p.numel()
        sums = moved.setdefault(weight_layer(name), [0.0, 0.0])
        sums[0] += float(((a - b) ** 2).sum())
        sums[1] += float((b**2).sum())
    order = sorted(moved, key=lambda n: (n == "Out", n != "Fourier", int(n[6:]) if n.startswith("Layer") else 0))
    reach = max(float(now.abs().max()), float(then.abs().max()), 1e-6)
    spread = lambda w: histogram((w / reach + 1) / 2)
    return {
        "names": order,
        "values": [round(math.sqrt(moved[n][0] / max(moved[n][1], 1e-12)), 5) for n in order],
        "weights": {"target": spread(then), "layer": spread(now), "reach": round(reach, 4)},
    }


def point_bytes(spec) -> int:
    """About what one pixel of a step keeps for the backward pass (the estimate the UI makes too)."""
    return 8 * sum(spec.widths) + (30 * spec.fourier_dim if spec.fourier else 0) + 256


# What one pixel of the even grid holds for the backward pass, per objective that compares whole
# pictures there: the picture and its target; SSIM's local averages; the feature network's
# activations for a style (measured: about 2.6 KB a pixel for VGG19 up to relu5_1).
PICTURE_BYTES = {"image": 64, "spectral": 96, "style": 3200, "map": 400}
SSIM_BYTES = 320
EDGE_BYTES = 320  # the gradient and Laplacian terms together


def draws(o: Objective) -> bool:
    """Whether a goal compares pictures: the others act on the network itself."""
    return o.kind != "anchor" and o.kind not in R.KINDS


def neuron_bytes(spec, objectives) -> int:
    """What one pixel of a step keeps besides point_bytes, for the goals that read the neurons there."""
    kinds = {o.kind for o in objectives}
    return ((8 if "range" in kinds else 0) + (24 if "smooth" in kinds else 0)) * sum(spec.widths)


def picture_bytes(objectives) -> int:
    """Bytes a pixel of the grid holds for these objectives' losses: these cannot be chunked."""
    total = 0
    for o in objectives:
        total += PICTURE_BYTES.get(o.kind, 0) + (SSIM_BYTES if o.kind == "image" and o.metric == "ssim" and o.mix_pixels > 0 else 0) + (EDGE_BYTES if reads_edges(o) else 0)
    return total


def grid_size(resolution: int, aspect: float) -> tuple[int, int]:
    """The even training grid's width and height."""
    width = resolution if aspect >= 1 else max(8, round(resolution * aspect))
    height = resolution if aspect < 1 else max(8, round(resolution / aspect))
    return width, height


def step_floor(doc: Document, layer: CPPNLayer, resolution: int) -> int:
    """About the least video memory one training step of `layer` at `resolution` needs: the
    whole-picture losses over the grid, which cannot be chunked, and one chunk of the network."""
    spec = layer.train
    objectives = [o for o in spec.objectives if trains(o, layer)]
    w, h = grid_size(resolution, doc.canvas.width_px / doc.canvas.height_px)
    scattered = [o for o in objectives if o.kind == "image" and sampling_of(layer) == "scatter" and pointwise(o)]
    on_grid = [o for o in objectives if o not in scattered]
    pictured, kinds = any(draws(o) for o in on_grid), {o.kind for o in objectives}
    grid = pictured or "smooth" in kinds or ("range" in kinds and not scattered)
    points = (w * h if grid else 0) + ((spec.points or w * h) if scattered else 0)
    if sampling_of(layer) == "patches" and any(o.kind == "image" for o in objectives):
        points += spec.patches * spec.patch_size**2
    pictures = picture_bytes(on_grid) * w * h if pictured else 0
    per_point = point_bytes(layer.net) + neuron_bytes(layer.net, objectives)
    return int(MARGIN * min(points, chunk_points(layer.net)) * per_point + pictures)


def fits_resolution(doc: Document, layer: CPPNLayer, spare: int) -> int | None:
    """The highest training resolution below the layer's own, in steps of 16, whose steps fit in
    `spare` bytes; None when not even the lowest training resolution fits."""
    from ..document.serialize import TRAIN_RESOLUTION
    for r in range((layer.train.resolution - 1) // 16 * 16, TRAIN_RESOLUTION[0] - 1, -16):
        if step_floor(doc, layer, r) <= spare:
            return r
    return None


def chunk_points(spec) -> int:
    """How many pixels of a chunked step the network works through at once: about CHUNK_BYTES."""
    return max(4096, CHUNK_BYTES // point_bytes(spec))


def room(device) -> int:
    """The memory a step can have: what is free on the graphics card, with what this program
    already holds there for reuse. A step that fits is taken whole, which is the fastest way;
    only one that does not is worked through in chunks."""
    if device.type != "cuda":
        return sys.maxsize
    free, _ = torch.cuda.mem_get_info(device)
    held = torch.cuda.memory_allocated(device)
    spare = free + torch.cuda.memory_reserved(device) - held
    limit = memory_limit(device)  # and no more than the engine is allowed to take
    return spare if limit is None else min(spare, limit - held)


def fitted_goals(layer: CPPNLayer, pictures: list[Objective]) -> list[Objective]:
    """The picture goals the training grid is fitted to: all of them with Target sampling; with
    scattered points, those that cannot be scattered (Structure, blurred or multi-size goals), so
    they still look at the target and not the whole canvas."""
    if layer.train.sampling == "area":
        return pictures
    if sampling_of(layer) == "scatter":
        return [o for o in pictures if not pointwise(o)]
    return []


def pointwise(o: Objective) -> bool:
    """Whether an objective compares pixel with pixel, so that it can be trained on scattered
    points. The others compare whole pictures and keep the even grid."""
    return o.kind == "image" and (o.metric != "ssim" or o.mix_pixels <= 0) and o.detail >= 1.0 and o.scales == 1 and not reads_edges(o)


def reads_edges(o: Objective) -> bool:
    """Whether an image goal's mix has a gradient or a Laplacian. They are read off the colours: a goal for opacity alone has none."""
    return o.kind == "image" and o.channels != "a" and (o.mix_gradient > 0 or o.mix_laplacian > 0)


def trains(o: Objective, layer: CPPNLayer) -> bool:
    """Whether a goal asks for anything: it is on, it weighs something, and, for an image goal, its mix is not all at 0
    (unless it trains the layer's transparency, which the mix leaves alone)."""
    if not o.enabled or o.weight <= 0:
        return False
    return o.kind != "image" or o.mix_pixels > 0 or reads_edges(o) or o.channels == "a" or (layer.net.alpha and "a" in (o.channels or "rgba"))


def edge_sigma(o: Objective, region: Region, aspect: float) -> float:
    """An image goal's edge size in pixels of a grid: a share of the canvas's short side."""
    return o.mix_size * 2.0 * min(aspect, 1.0) / pixel_size(region)
