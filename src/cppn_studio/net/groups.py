"""A tanh network's weights in five groups, each of which can be drawn its own way
(NetworkSpec.init_groups):

inputs: the inputs (or their Fourier features) into the first layer; latent: the latent into it;
hidden: between the hidden layers; biases: the hidden neurons'; readout: into the outputs.

The draw (NetworkSpec.init) runs as it always has; then only the changed groups are drawn again, each
matrix from random numbers of its own. So a network without changes is what it always was, and
changing one group leaves the others' weights alone. The UI keeps the same rules for its live
histograms: frontend/src/weights/groups.ts."""

from __future__ import annotations

import dataclasses
import hashlib
import math

import torch

from ..document.model import NetworkSpec
from ..document.serialize import GROUP_FIELDS, WEIGHT_GROUPS, _finite, check_groups
from .cppn import READOUT_GAIN, STANDARD_INITS, TANH_GAIN, WAVES_GAIN, CPPNNet, _matrix, _uniform

_UNIFORM_SD = 1 / math.sqrt(3)  # the spread of a uniform draw in +-1


def group_default(spec: NetworkSpec, group: str) -> dict:
    """How spec.init draws `group`, as an init_groups entry."""
    entry = {"nu": spec.init_nu, "k": spec.init_k}
    if spec.init == "classic":
        inputs = {"dist": "uniform", "spread": _UNIFORM_SD, "per": "none"}
        if spec.fourier:
            gain = 1.0 if spec.fourier_mode == "classic" else WAVES_GAIN * math.sqrt(2)
            inputs = {"dist": "uniform", "spread": _UNIFORM_SD * gain, "per": "in"}
        return entry | {
            "inputs": inputs,
            "latent": {"dist": "uniform", "spread": _UNIFORM_SD, "per": "in"},
            "hidden": {"dist": "normal", "spread": 1.0, "per": "none"},
            "biases": {"dist": "uniform", "spread": _UNIFORM_SD, "per": "in"},
            "readout": {"dist": "normal", "spread": 1.0, "per": "none"},
        }[group]
    if spec.init in STANDARD_INITS:
        spread = {"biases": 0.0, "readout": 1.0}.get(group, TANH_GAIN)
        return entry | {"dist": "normal", "spread": spread, "per": "avg" if spec.init == "xavier" else "in"}
    if group == "biases":
        return entry | {"dist": "normal", "spread": spec.init_bias, "per": "none"}
    return entry | {"dist": spec.init, "spread": spec.init_weight * (READOUT_GAIN if group == "readout" else 1), "per": "in"}


def _alike(a: dict, b: dict) -> bool:
    """Whether two entries draw a group the same way: a setting its distribution does not use may differ."""

    def near(x, y) -> bool:
        return x == y or (_finite(x, y) and abs(x - y) <= 1e-6 * max(1, abs(x), abs(y)))

    return (
        a["dist"] == b["dist"]
        and a["per"] == b["per"]
        and near(a["spread"], b["spread"])
        and (a["dist"] != "student_t" or near(a["nu"], b["nu"]))
        and (a["dist"] != "sparse" or a["k"] == b["k"])
    )


def fill_groups(spec: NetworkSpec, changes: dict | None) -> dict:
    """spec.init_groups with `changes` made to it: each group named takes the settings given and keeps
    its others (the draw's, when it had none of its own); None puts a group back to the draw, or all of
    them in place of `changes`. A group that ends up as the draw has it is not a changed one. Raises
    ValueError on a name there is no group or setting for, and on a bad value."""
    if changes is None:
        return {}
    if not isinstance(changes, dict) or not all(e is None or isinstance(e, dict) for e in changes.values()):
        raise ValueError("init_groups must be an object of groups, each an object of settings or null")
    if unknown := set(changes) - set(WEIGHT_GROUPS):
        raise ValueError(f"init_groups: no group {sorted(map(str, unknown))[0]!r}; the groups are {WEIGHT_GROUPS}")
    out = dict(spec.init_groups)
    for name, change in changes.items():
        if change is None:
            out.pop(name, None)
            continue
        if unknown := set(change) - set(GROUP_FIELDS):
            raise ValueError(f"init_groups: {name} has no setting {sorted(map(str, unknown))[0]!r}; the settings are {GROUP_FIELDS}")
        drawn = group_default(spec, name)
        entry = drawn | out.get(name, {}) | change
        out[name] = {f: entry[f] for f in GROUP_FIELDS}  # in one order, as the UI has it
        check_groups({name: out[name]})  # a bad value is refused, also in a setting not used now
        if _alike(out[name], drawn):
            del out[name]
    return {g: out[g] for g in WEIGHT_GROUPS if g in out}


def _tensors(net: CPPNNet, spec: NetworkSpec, group: str) -> list[tuple[torch.Tensor, int, int]]:
    """The group's tensors, each with its neurons' number of inputs and of outputs. Classic draws the
    inputs and the latent apart, so each counts its own; the other draws treat them as one matrix."""
    if group in ("inputs", "latent"):
        w = (net.inp if group == "inputs" else net.zin).weight
        fan_in = w.shape[1] if spec.init == "classic" else net.inp.in_features + net.zin.in_features
        return [(w, fan_in, w.shape[0])]
    layers = [net.readout] if group == "readout" else net.hidden
    return [(lin.bias if group == "biases" else lin.weight, lin.in_features, lin.out_features) for lin in layers]


def _generator(seed: int, group: str, index: int) -> torch.Generator:
    digest = hashlib.sha256(f"{seed}/{group}/{index}".encode()).digest()
    return torch.Generator().manual_seed(int.from_bytes(digest[:8], "big") >> 1)


@torch.no_grad()
def redraw_groups(net: CPPNNet, spec: NetworkSpec) -> None:
    """Draw spec.init_groups again on a tanh network drawn by spec.init."""
    for group, e in spec.init_groups.items():
        for index, (t, fan_in, fan_out) in enumerate(_tensors(net, spec, group)):
            g = _generator(spec.seed, group, index)
            std = e["spread"] / math.sqrt({"none": 1, "in": fan_in, "avg": (fan_in + fan_out) / 2}[e["per"]])
            if e["dist"] == "uniform":
                _uniform(t, std * math.sqrt(3), g)
                continue
            rows, cols = t.shape if t.dim() == 2 else (t.shape[0], 1)
            as_draw = dataclasses.replace(spec, init=e["dist"], init_weight=std * math.sqrt(cols), init_nu=e["nu"], init_k=e["k"])
            t.copy_(_matrix(rows, cols, as_draw, g).reshape(t.shape))
