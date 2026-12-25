"""What changed in the document while a layer trained, in words, for the marks under the loss chart.

`changes(before, after, layer_id)` compares two documents (as their JSON dicts) and returns one event
per change that can affect how the layer trains: {"kind", "key", "label"} and, for a value that went
from one thing to another, "from" and "to". Kinds: "train" (a training setting), "goal" (an
objective), "network" (the layer's network or latent), "layer" (where it sits, its mask), "target"
(a layer it is trained toward) and "canvas". `describe(event)` is the sentence."""

from __future__ import annotations

TRAIN_LABELS = {
    "optimizer": "Optimiser",
    "adam_momentum": "Momentum",
    "sgd_momentum": "Momentum",
    "muon_momentum": "Momentum",
    "temperature": "Temperature",
    "weight_constraint": "Weight constraint",
    "constraint_strength": "Constraint strength",
    "lr": "Learning rate",
    "lr_decay": "Decay",
    "decay_every": "Decay every",
    "warmup": "Warmup",
    "schedule": "Schedule",
    "lr_end": "End rate",
    "grad_norm": "Equalise gradients",
    "clip_norm": "Clip gradients",
    "first_lr": "First layer rate",
    "fourier_anneal": "Coarse to fine",
    "resolution": "Resolution",
    "z_noise": "Latent noise",
    "coord_noise": "Position noise",
    "trainable": "Trains",
    "mask_aware": "Mask aware",
    "sampling": "Look at",
    "emphasis": "Emphasis",
    "points": "Points per step",
    "max_steps": "Stop after",
    "preview_every": "Preview every",
    "rates": "Layer rates",
}

NET_LABELS = {
    "widths": "Layers",
    "activation": "Activation",
    "activations": "Activations",
    "first_omega0": "First frequency",
    "hidden_omega0": "Hidden frequency",
    "fourier": "Fourier features",
    "fourier_dim": "Fourier size",
    "fourier_scale": "Fourier scale",
    "fourier_mode": "Fourier waves",
    "inputs": "Inputs",
    "normalize_inputs": "Normalise inputs",
    "image_inputs": "Image inputs",
    "coord_scale": "Input scale",
    "z_dim": "Latent size",
    "z_scale": "Latent scale",
    "output": "Output",
    "alpha": "Alpha",
    "gradient": "Gradient",
    "gradient_loop": "Gradient loop",
    "gradient_space": "Gradient mixing",
    "seed": "Seed",
}

GOAL_NAMES = {"image": "Image", "style": "Style", "spectral": "Spectral", "text": "Text", "anchor": "Keep the look",
              "range": "Range", "smooth": "Smooth", "l1": "L1", "l2": "L2", "neurons": "Whole neurons", "wiring": "Wiring"}
IMAGE_SOURCES = {"vignette": "Vignette", "original": "Original look", "layers": "Target layers", "layer": "Layer"}

KINDS = ("train", "goal", "network", "layer", "target", "canvas")


def goal_name(o: dict) -> str:
    if o.get("kind") == "image" and o.get("source") in IMAGE_SOURCES:
        return f"{IMAGE_SOURCES[o['source']]} goal"
    return f"{GOAL_NAMES.get(o.get('kind'), str(o.get('kind', '')).title())} goal"


def _value(v) -> bool:
    """Whether v is shown as a value (from → to), rather than just "changed"."""
    return v is None or isinstance(v, (bool, int, float)) or (isinstance(v, str) and len(v) <= 24)


def _event(kind, key, label, a=None, b=None, say=None) -> dict:
    e = {"kind": kind, "key": key, "label": label}
    if say is None and _value(a) and _value(b):
        e["from"], e["to"] = a, b
    else:
        e["label"] = f"{label} {say or 'changed'}"
    return e


def _fields(kind, key, labels, a: dict, b: dict, skip=()) -> list[dict]:
    out = []
    for k in sorted(a.keys() | b.keys()):
        if k in skip or a.get(k) == b.get(k):
            continue
        out.append(_event(kind, f"{key}.{k}", labels.get(k, k.replace("_", " ").capitalize()), a.get(k), b.get(k)))
    return out


def _goals(a: list, b: list) -> list[dict]:
    old, new = {o["id"]: o for o in a}, {o["id"]: o for o in b}
    out = []
    for i, o in old.items():
        if i not in new:
            out.append(_event("goal", f"goal.{i}", goal_name(o), say="removed"))
    for i, o in new.items():
        if i not in old:
            out.append(_event("goal", f"goal.{i}", goal_name(o), say="added"))
            continue
        p = old[i]
        if p.get("enabled", True) != o.get("enabled", True):
            out.append(_event("goal", f"goal.{i}.enabled", goal_name(o), say="turned on" if o.get("enabled", True) else "turned off"))
        name = goal_name(o)
        for e in _fields("goal", f"goal.{i}", {}, p, o, skip=("id", "enabled")):
            e["label"] = f"{name}: {e['label'][0].lower()}{e['label'][1:]}"
            out.append(e)
    return out


def _within(doc: dict, ids: set[str]) -> dict[str, str]:
    """The layers in these groups, and those the groups are in: id -> its group's id."""
    groups = {l["id"]: l["group"] for l in doc.get("layers", []) if l.get("group")}

    def above(i: str) -> set[str]:
        out = set()
        while i in groups and groups[i] not in out:
            i = groups[i]
            out.add(i)
        return out

    around = {g for i in ids for g in above(i)}
    return {i: g for i, g in groups.items() if above(i) & ids} | {i: groups.get(i, "") for i in around}


def _look(layer: dict | None) -> dict:
    return {k: v for k, v in (layer or {}).items() if k != "folded"}


def _aims(doc: dict, layer: dict | None) -> set[str]:
    """Ids of the layers the training layer is trained toward."""
    ids = {l["id"] for l in doc.get("layers", []) if l.get("target")}
    for o in ((layer or {}).get("train") or {}).get("objectives", []):
        if o.get("source") == "layer" and o.get("layer"):
            ids.add(o["layer"])
    return ids


def changes(before: dict, after: dict, layer_id: str) -> list[dict]:
    old = {l["id"]: l for l in before.get("layers", [])}
    new = {l["id"]: l for l in after.get("layers", [])}
    a, b = old.get(layer_id), new.get(layer_id)
    out: list[dict] = []
    if before.get("canvas") != after.get("canvas"):
        out.append(_event("canvas", "canvas", "Canvas", say="changed"))
    if a is not None and b is not None:
        ta, tb = a.get("train") or {}, b.get("train") or {}
        out += _fields("train", "train", TRAIN_LABELS, ta, tb, skip=("objectives",))
        out += _goals(ta.get("objectives", []), tb.get("objectives", []))
        out += _fields("network", "net", NET_LABELS, a.get("net") or {}, b.get("net") or {})
        if a.get("z") != b.get("z"):
            out.append(_event("network", "z", "Latent", say="changed"))
        if a.get("transform") != b.get("transform"):
            out.append(_event("layer", "transform", "Layer", say="moved"))
        if a.get("mask") != b.get("mask"):
            out.append(_event("layer", "mask", "Mask", say="changed"))
    was, now = _aims(before, a), _aims(after, b)
    for i in sorted(was | now):
        if i == layer_id:
            continue
        name = (new.get(i) or old.get(i) or {}).get("name", "A layer")
        if i not in was:
            out.append(_event("target", f"target.{i}", name, say="became a target"))
        elif i not in now:
            out.append(_event("target", f"target.{i}", name, say="is no longer a target"))
        elif _look(old.get(i)) != _look(new.get(i)):
            out.append(_event("target", f"target.{i}", f"Target layer {name}", say="changed"))
    # what a target group holds, and the look of the groups a target is in, are part of the target
    a_in, b_in = _within(before, was), _within(after, now)
    for i in sorted((a_in.keys() | b_in.keys()) - was - now - {layer_id}):
        if (a_in.get(i), _look(old.get(i))) != (b_in.get(i), _look(new.get(i))) and was & now:
            name = (new.get(i) or old.get(i))["name"]
            out.append(_event("target", f"target.{i}", f"Target layer {name}", say="changed"))
    return out


def _fmt(v) -> str:
    if isinstance(v, bool):
        return "on" if v else "off"
    if isinstance(v, float):
        return f"{v:.3g}"
    if v is None:
        return "none"
    return str(v)


def describe(e: dict) -> str:
    if "from" in e:
        return f"{e['label']} {_fmt(e['from'])} → {_fmt(e['to'])}"
    return e["label"]
