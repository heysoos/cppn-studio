"""Finds the effect folders and applies a stack of effects to a layer's pixels."""

from __future__ import annotations

import importlib
import math
import warnings
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from types import ModuleType

import torch

from ..document.model import Effect, Transform
from ..net.coords import Region
from .base import GLSL_PRELUDE, GROUPS, Space, clamp_amount, reach_of, resolve, value_of

_DIR = Path(__file__).parent


@lru_cache(maxsize=1)
def effects() -> dict[str, ModuleType]:
    """Every effect module by kind. The folder name is the kind."""
    found: dict[str, ModuleType] = {}
    for d in sorted(_DIR.iterdir()):
        if d.is_dir() and (d / "effect.py").exists():
            mod = importlib.import_module(f"{__package__}.{d.name}.effect")
            if mod.SPEC.kind != d.name:
                raise ValueError(f"effect folder {d.name!r} declares kind {mod.SPEC.kind!r}")
            found[d.name] = mod
    return found


def split_passes(src: str) -> list[str]:
    """Split a .glsl file on //@pass; each pass gets the prelude in front."""
    parts = [s.strip() for s in src.split("//@pass")]
    return [GLSL_PRELUDE + "\n" + s + "\n" for s in parts if s]


def folder_of(kind: str) -> Path:
    return _DIR / kind


def active_effects(layer) -> list:
    """The effects that act on a layer: none while its fx switch is off, else the enabled ones."""
    return [e for e in layer.effects if e.enabled] if layer.effects_on else []


def rebase_params(effect: Effect, transform: Transform) -> Effect:
    """The effect as it must be set once `transform` is baked into the pixels (the layer then sits
    at the identity): sizes grow with its scale, angles turn with its rotation, points move to where
    the transform put them, so the picture is unchanged. Each is held to its range afterwards, so a
    big scale can clamp a size. An angle wraps round its range instead: an angle param's range must be one full period of the effect (Mirror's is a full turn). Settings left at their default are written out, as they too change."""
    mod = effects().get(effect.kind)
    if mod is None:
        return effect
    params = dict(effect.params)
    c, s = math.cos(transform.rotation), math.sin(transform.rotation)
    for p in mod.SPEC.params:
        v = value_of(mod.SPEC, effect.params, p)
        if p.kind == "amount" and p.unit == "size":
            params[p.name] = clamp_amount(p, float(v) * transform.scale)
        elif p.kind == "amount" and p.unit == "angle":
            turned = float(v) + transform.rotation
            if p.min is not None and p.max is not None and p.max > p.min:  # the range is one period of the angle
                turned = p.min + (turned - p.min) % (p.max - p.min)
            params[p.name] = clamp_amount(p, turned)
        elif p.kind == "point":
            x, y = float(v[0]), float(v[1])
            sx, sy = transform.scale_x, transform.scale_y
            params[p.name] = [transform.tx + c * sx * x - s * sy * y, transform.ty + s * sx * x + c * sy * y]
    return Effect(id=effect.id, kind=effect.kind, enabled=effect.enabled, params=params)


def apply_stack(rgba: torch.Tensor, effects_list, space: Space, training: bool = False) -> torch.Tensor:
    """Apply the enabled effects in order. In training, "skip" effects are left out and "soft" ones soft."""
    known = effects()
    warned: set[str] = set()
    for e in effects_list:
        if not e.enabled:
            continue
        mod = known.get(e.kind)
        if mod is None:
            if e.kind not in warned:
                warned.add(e.kind)
                warnings.warn(f"unknown effect kind {e.kind!r}, skipped", stacklevel=2)
            continue
        soft = False
        if training:
            if mod.SPEC.training == "skip":
                continue
            soft = mod.SPEC.training == "soft"
        rgba = mod.apply(rgba, resolve(mod.SPEC, e.params, space), soft)
    return rgba


def is_warp(kind: str) -> bool:
    """Whether the effect is a pure coordinate warp: its module has warp(xs, ys, p), and apply reads the picture there."""
    mod = effects().get(kind)
    return mod is not None and callable(getattr(mod, "warp", None))


def split_warps(effects_list) -> tuple[list, list]:
    """The enabled effects as (warps, rest): the warps that can move the points a picture is drawn at
    instead of its pixels, and the rest, in stack order. A warp counts until the first effect that is
    neither a warp nor local; local effects (each pixel from itself alone) commute with a warp, so
    they may sit in between, and stay in `rest`."""
    known = effects()
    warps, rest, blocked = [], [], False
    for e in effects_list:
        mod = known.get(e.kind)
        if not e.enabled or mod is None:
            continue
        if not blocked and is_warp(e.kind):
            warps.append(e)
            continue
        if not mod.SPEC.local:
            blocked = True
        rest.append(e)
    return warps, rest


def warp_points(xy: torch.Tensor, warps: list, space: Space, bounds: Region) -> torch.Tensor:
    """Document points (..., 2) moved to where the stack of `warps` reads them from, so a picture
    drawn there is the warped picture, exactly. Each warp maps an output position to where it reads
    its input, so a point goes through the last warp first. Positions are in the pixels of
    `space.region`, as apply() sees them; after each warp they are held to the pixel centres of
    `bounds` on that pixel grid, as sample_at holds reads to the drawn grid's edge."""
    known = effects()
    r = space.region
    dx, dy = (r.x1 - r.x0) / r.width, (r.y1 - r.y0) / r.height
    xs, ys = (xy[..., 0] - r.x0) / dx, (xy[..., 1] - r.y0) / dy
    lo_x, hi_x = (bounds.x0 - r.x0) / dx + 0.5, (bounds.x1 - r.x0) / dx - 0.5
    lo_y, hi_y = (bounds.y0 - r.y0) / dy + 0.5, (bounds.y1 - r.y0) / dy - 0.5
    for e in reversed(warps):
        mod = known[e.kind]
        xs, ys = mod.warp(xs, ys, resolve(mod.SPEC, e.params, space))
        xs, ys = xs.clamp(lo_x, hi_x), ys.clamp(lo_y, hi_y)
    return torch.stack([r.x0 + xs * dx, r.y0 + ys * dy], dim=-1)


def stack_reach(effects_list) -> float:
    """The summed reach (shares of the canvas's short side) of the enabled effects; inf if any reads anywhere."""
    known = effects()
    total = 0.0
    for e in effects_list:
        mod = known.get(e.kind)
        if not e.enabled or mod is None:
            continue
        params = {
            p.name: clamp_amount(p, v) if p.kind == "amount" else v
            for p in mod.SPEC.params
            for v in [value_of(mod.SPEC, e.params, p)]
        }
        total += reach_of(mod.REACH, params)
    return total if not math.isnan(total) else math.inf


@lru_cache(maxsize=1)
def catalogue() -> list[dict]:
    """What the UI needs to know about every effect, group by group in GROUPS order (the picker's
    order). Built once and shared: do not change it."""
    out = []
    for kind, mod in sorted(effects().items(), key=lambda km: GROUPS.index(km[1].SPEC.group)):
        s, d = mod.SPEC, folder_of(kind)
        params = []
        for p in s.params:
            q = asdict(p)
            q["choices"] = list(p.choices)
            q["when"] = [p.when[0], list(p.when[1])] if p.when else None
            q["default"] = list(p.default) if isinstance(p.default, tuple) else p.default
            params.append(q)
        out.append(
            {
                "kind": kind,
                "label": s.label,
                "group": s.group,
                "help": s.help,
                "training": s.training,
                "training_note": s.training_note,
                "local": s.local,
                "warp": is_warp(kind),
                "picture": s.picture,
                "reach": mod.REACH,
                "params": params,
                "passes": split_passes((d / "effect.glsl").read_text(encoding="utf-8")),
                "icon": (d / "icon.svg").read_text(encoding="utf-8"),
                "example": (d / "example.py").exists(),
                "preview": s.preview,
            }
        )
    return out
