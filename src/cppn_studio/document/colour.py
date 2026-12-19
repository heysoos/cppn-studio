"""A layer's colour settings, which are now three effects: Invert, Tone curve and Hue / saturation.

Older documents carried them as the layer's `adjust` {exposure, contrast, saturation, hue, invert,
curves}, applied before the effects in the order of composite/adjust.py. `migrate_layer` turns
them into effects at the start of the chain, in that order, so the layer looks the same; the old
`set_layer` command's `adjust` still works through `apply_adjust_props`.
"""

from __future__ import annotations

import copy
import math
import secrets

from .model import Effect

# the order the old colour settings were applied in
COLOUR_KINDS = ("invert", "tone_curve", "hue_saturation")
ADJUST_KEYS = ("exposure", "contrast", "saturation", "hue", "invert", "curves")


def _effect(kind: str, params: dict) -> Effect:
    return Effect(id=f"fx-{secrets.token_hex(3)}", kind=kind, params=params)


def _tidy(curves: dict) -> dict:
    """The curves without the channels and keys that change nothing."""
    out = {}
    for channel, curve in curves.items():
        if not isinstance(curve, dict):
            out[channel] = curve  # left for validation to name
            continue
        kept = {k: v for k, v in curve.items() if v not in (None, 0, 0.0, [], {}) or k not in ("exposure", "contrast", "points", "levels")}
        if kept:
            out[channel] = kept
    return out


def legacy_effects(adjust: dict) -> list[Effect]:
    """The effects that do what an old layer's colour settings did, in the order it applied them."""
    out = []
    if adjust.get("invert"):
        out.append(_effect("invert", {"amount": 1.0}))
    curves = copy.deepcopy(adjust.get("curves") or {})
    every = dict(curves.get("all") or {}) if isinstance(curves.get("all", {}), dict) else curves.get("all")
    if isinstance(every, dict):
        every.pop("exposure", None)  # the old All curve took the layer's own exposure and contrast
        every.pop("contrast", None)
        every.update({k: adjust[k] for k in ("exposure", "contrast") if adjust.get(k)})
        curves["all"] = every
    curves = _tidy(curves) if isinstance(curves, dict) else curves
    if curves:
        out.append(_effect("tone_curve", {"curves": curves}))
    hue, saturation = adjust.get("hue", 0.0), adjust.get("saturation", 0.0)
    if hue or saturation:
        out.append(_effect("hue_saturation", {"hue": hue, "saturation": saturation}))
    return out


def migrate_layer(d: dict) -> dict:
    """A saved layer (a dict) with its old colour settings, if any, turned into effects.
    ValueError when they are not settings that ever worked."""
    from ..composite.adjust import check_curves

    adjust = d.get("adjust")
    d = {k: v for k, v in d.items() if k != "adjust"}
    if adjust is None:
        return d
    if not isinstance(adjust, dict):
        raise ValueError("adjust must be an object")
    _check_numbers(adjust)
    check_curves(adjust.get("curves") or {})
    made = [{"id": e.id, "kind": e.kind, "enabled": True, "params": e.params} for e in legacy_effects(adjust)]
    if not made:
        return d
    effects = [dict(e) for e in d.get("effects", [])] if isinstance(d.get("effects", []), list) else d.get("effects")
    if not d.get("effects_on", True) and isinstance(effects, list):
        # the old settings showed whatever the fx switch said: switch it on, and keep the effects it hid hidden
        for e in effects:
            if isinstance(e, dict):
                e["enabled"] = False
        d["effects_on"] = True
    d["effects"] = made + (effects if isinstance(effects, list) else [])
    return d


def _check_numbers(adjust: dict) -> None:
    for key in ("exposure", "contrast", "saturation", "hue"):
        v = adjust.get(key, 0.0)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f"{key} must be a finite number")


def _first(layer, kind: str) -> Effect | None:
    return next((e for e in layer.effects if e.kind == kind), None)


def _place(layer, kind: str, params: dict) -> Effect:
    """A new colour effect at the start of the chain, after the colour effects that came before it in the old order."""
    rank = COLOUR_KINDS.index(kind)
    at = 0
    while at < len(layer.effects) and layer.effects[at].kind in COLOUR_KINDS and COLOUR_KINDS.index(layer.effects[at].kind) < rank:
        at += 1
    effect = _effect(kind, params)
    layer.effects.insert(at, effect)
    return effect


def apply_adjust_props(layer, props: dict, check) -> None:
    """The old `set_layer` `adjust` props, onto the layer's colour effects: each edits the first
    effect of its kind (switching it on), made at the start of the chain when there is none, and an
    effect left changing nothing is removed. `check(kind, params)` returns the params checked, or raises."""
    if not isinstance(props, dict):
        raise ValueError("adjust must be an object")
    unknown = set(props) - set(ADJUST_KEYS)
    if unknown:
        raise ValueError(f"unknown colour setting {sorted(unknown)[0]!r}")
    _check_numbers(props)
    if "invert" in props:
        if not isinstance(props["invert"], bool):
            raise ValueError("invert must be true or false")
        found = _first(layer, "invert")
        if props["invert"]:
            if found is None:
                _place(layer, "invert", {"amount": 1.0})
            else:
                found.enabled, found.params = True, {**found.params, "amount": 1.0}
        elif found is not None:
            layer.effects.remove(found)
    if any(k in props for k in ("exposure", "contrast", "curves")):
        found = _first(layer, "tone_curve")
        before = (found.params.get("curves") if found is not None else None) or {}
        every = dict(before.get("all") or {})
        curves = copy.deepcopy(props["curves"]) if "curves" in props else copy.deepcopy(before)
        if not isinstance(curves, dict):
            raise ValueError("curves must be an object by channel")
        all_curve = curves.get("all") if "curves" in props else every
        if all_curve is not None and not isinstance(all_curve, dict):
            raise ValueError("the all curve must be an object")
        all_curve = dict(all_curve or {})
        for key in ("exposure", "contrast"):  # kept apart from the curves, as the old settings were
            all_curve[key] = props[key] if key in props else every.get(key, 0.0)
        curves["all"] = all_curve
        from ..composite.adjust import check_curves
        check_curves(curves)  # before tidying, so a bad empty channel is still refused
        curves = check("tone_curve", {"curves": _tidy(curves)})["curves"]
        if found is None:
            if curves:
                _place(layer, "tone_curve", {"curves": curves})
        elif curves:
            found.enabled, found.params = True, {**found.params, "curves": curves}
        else:
            layer.effects.remove(found)
    if "hue" in props or "saturation" in props:
        found = _first(layer, "hue_saturation")
        params = {"hue": 0.0, "saturation": 0.0} if found is None else {"hue": found.params.get("hue", 0.0), "saturation": found.params.get("saturation", 0.0)}
        params.update({k: props[k] for k in ("hue", "saturation") if k in props})
        params = check("hue_saturation", params)
        changes = params["hue"] or params["saturation"]
        if found is None:
            if changes:
                _place(layer, "hue_saturation", params)
        elif changes:
            found.enabled, found.params = True, {**found.params, **params}
        else:
            layer.effects.remove(found)
