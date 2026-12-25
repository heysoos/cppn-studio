"""The one network implementation. Preview, training and export all evaluate this.

tanh:  U = inp(inputs) + zin(z_scale * z); U = tanh(hidden_i(U)) ...; out = sigmoid(readout(U))
       (no activation between the input sum and the first hidden layer)
       spec.activations can name an activation per layer, the input sum being layer 0:
       U = act_0(input sum); U = act_i(hidden_i(U))
tanh + Fourier features: "classic" sends inputs through proj, then amp * cos/sin(p * freq + phase),
       then inp. The other modes are Tancik et al.'s: one set of waves B, then
       inp(cat[cos(2 pi B v), sin(2 pi B v)]), with fourier_scale in cycles across SPAN.
sine:  SIREN over cat[inputs, z_scale * z], sigmoid output
mfn:   a multiplicative filter network (Fathony et al. 2021, FourierNet) over v = cat[inputs, z_scale * z]:
       h = g_0(v); h = (hidden_i(h)) * g_i(v) ...; out = sigmoid(readout(h)), g_i(v) = sin(filter_i(v)).
       Each product adds and subtracts the filters' frequencies, so detail grows with depth.

All initial values are drawn on the CPU from torch.Generator(spec.seed) in a fixed order, so a
seed gives the same image on any device.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from ..document.model import CPPNLayer, NetworkSpec

_COLOUR_CHANNELS = {"rgb": 3, "hsv": 3, "oklab": 3, "evenlab": 3, "mono": 1}

# How the Fourier waves are drawn. classic: the original product of two normals, cos and sin on
# different waves (kept so old seeds look the same). gaussian: B ~ N(0, s^2) (Tancik et al.).
# uniform: B in a box with the same spread. grid: along one input each, log-spaced from one cycle
# to s (NeRF's positional encoding: plaids). octaves: every direction, radius log-uniform from
# one cycle to s (multi-scale, like natural textures).
FOURIER_MODES = ("classic", "gaussian", "uniform", "grid", "octaves")
SPAN = 4.0  # the coordinates' span at the default reach (-2..2): the scale counts cycles across it
INITS = ("classic", "normal", "orthogonal", "student_t", "sparse", "xavier", "kaiming")  # NetworkSpec.init
STANDARD_INITS = ("xavier", "kaiming")  # the textbook training starts: fixed spreads, zero biases
TANH_GAIN = 5.0 / 3.0  # torch.nn.init.calculate_gain("tanh")
READOUT_GAIN = 2.0  # the readout's spread, times init_weight / sqrt(fan-in): colours well into the sigmoid's curve
T_CLAMP = 8.0  # Student-t draws are cut off at this many spreads, so one weight cannot swamp a picture
WAVES_GAIN = 2.5  # inp's bound times sqrt(fourier_dim): first-layer sums of about unit size


# Fixed constants for the parametrised ones: a Gabor ripple has about two cycles under its bell.
GABOR_OMEGA = 4.0  # WIRE's real form, cos(omega u) exp(-(s u)^2)
GABOR_S = 1.0
FINER_OMEGA = 1.0  # FINER, sin(omega (|u| + 1) u): faster waves the further from 0
MFN_CONTRAST = 1.5  # a multiplicative filter network's readout: about 1.5 before the sigmoid


def _gauss(u: torch.Tensor) -> torch.Tensor:
    return torch.exp(-u * u)


def _gabor(u: torch.Tensor) -> torch.Tensor:
    return torch.cos(GABOR_OMEGA * u) * torch.exp(-(GABOR_S * u) ** 2)


def _finer(u: torch.Tensor) -> torch.Tensor:
    return torch.sin(FINER_OMEGA * (u.abs() + 1) * u)


_ACTS = {
    "none": lambda u: u,
    "tanh": torch.tanh,
    "sin": torch.sin,
    "cos": torch.cos,
    "abs": torch.abs,
    "sigmoid": torch.sigmoid,
    "gauss": _gauss,
    "gabor": _gabor,
    "finer": _finer,
}


def layer_activation(spec: NetworkSpec, index: int) -> str:
    """The activation of layer `index` (0 is the input sum) of a tanh network."""
    if index < len(spec.activations):
        return spec.activations[index]
    return "none" if index == 0 else "tanh"


IMAGE_CHANNELS = {"grey": 1, "rgb": 3, "rgba": 4}


def n_inputs(spec: NetworkSpec) -> int:
    return len(spec.inputs) + sum(IMAGE_CHANNELS.get(i.channels, 1) for i in spec.image_inputs)


def out_channels(spec: NetworkSpec) -> int:
    return _COLOUR_CHANNELS[spec.output] + (1 if spec.alpha else 0)


def output_kinds(spec: NetworkSpec) -> list[str]:
    """How each output channel leaves the network: "sigmoid" (0..1), "tanh" (-1..1) or "raw" (any
    real number, for what is periodic: hue, a looped gradient). Alpha is last, always a sigmoid."""
    kinds = {
        "rgb": ["sigmoid"] * 3,
        "hsv": ["raw", "sigmoid", "sigmoid"],
        "oklab": ["sigmoid", "tanh", "tanh"],
        "evenlab": ["sigmoid", "tanh", "tanh"],
        "mono": ["raw" if spec.gradient_loop else "sigmoid"],
    }[spec.output]
    return kinds + (["sigmoid"] if spec.alpha else [])


def seeded_z(seed: int, z_dim: int) -> list[float]:
    g = torch.Generator().manual_seed(seed + 1)
    return torch.randn(z_dim, generator=g).tolist()


def shape_signature(spec: NetworkSpec) -> tuple:
    """Every field that changes parameter shapes or their initial values."""
    return (
        tuple(spec.widths),
        spec.activation,
        spec.first_omega0,
        spec.hidden_omega0,
        spec.fourier,
        spec.fourier_dim,
        spec.fourier_scale,
        spec.fourier_mode,
        n_inputs(spec),
        spec.z_dim,
        out_channels(spec),
        spec.seed,
        *_init_signature(spec),
    )


def _init_signature(spec: NetworkSpec) -> tuple:
    # the groups drawn their own way, if any
    groups = tuple((g, *sorted(entry.items())) for g, entry in sorted(spec.init_groups.items()))
    if spec.init == "classic":
        return groups  # the default draw: nothing to add
    if spec.init in STANDARD_INITS:
        return (spec.init, *groups)  # the scales do not apply
    return (spec.init, spec.init_weight, spec.init_bias, spec.init_nu, spec.init_k, *groups)


class Seen(NamedTuple):
    """One layer at a block of points: its activation ("wave" for a multiplicative network's, "out" for the
    outputs), what went into the activation and what came out (None for the outputs), (N, width)."""

    name: str
    pre: torch.Tensor
    post: torch.Tensor | None


class CPPNNet(nn.Module):
    def __init__(self, spec: NetworkSpec):
        super().__init__()
        self.spec = spec  # read at forward time for z_scale and activations; NetRegistry keeps it current
        self.sine = spec.activation == "sine"
        self.mfn = spec.activation == "mfn"
        self.fourier = spec.fourier and not self.sine and not self.mfn
        self.classic = spec.fourier_mode == "classic"
        self.first_omega0 = spec.first_omega0
        self.hidden_omega0 = spec.hidden_omega0
        n_in, c, w = n_inputs(spec), out_channels(spec), list(spec.widths)

        if self.sine:
            self.first = nn.Linear(n_in + spec.z_dim, w[0])
        elif self.mfn:
            self.filters = nn.ModuleList(nn.Linear(n_in + spec.z_dim, k) for k in w)
        else:
            if self.fourier and not self.classic:
                p = spec.fourier_dim
                self.waves = nn.Parameter(torch.empty(p, n_in))  # cycles per coordinate unit
                # how much of each wave is fed in: all of it, but for annealing (fourier_window)
                self.register_buffer("band", torch.ones(p))
                self.inp = nn.Linear(2 * p, w[0], bias=False)
            elif self.fourier:
                p = spec.fourier_dim
                self.proj = nn.Linear(n_in, p)
                self.amp = nn.Parameter(torch.empty(2, p))
                self.freq = nn.Parameter(torch.empty(2, p))
                self.phase = nn.Parameter(torch.empty(2, p))
                self.inp = nn.Linear(2 * p, w[0], bias=False)
            else:
                self.inp = nn.Linear(n_in, w[0], bias=False)
            self.zin = nn.Linear(spec.z_dim, w[0], bias=False)
        self.hidden = nn.ModuleList(nn.Linear(w[i], w[i + 1]) for i in range(len(w) - 1))
        self.readout = nn.Linear(w[-1], c, bias=self.sine or self.mfn)

    def _finish(self, r: torch.Tensor) -> torch.Tensor:
        """The readout (N, C) through each channel's output function (see output_kinds)."""
        kinds = output_kinds(self.spec)
        if all(k == "sigmoid" for k in kinds):
            return torch.sigmoid(r)
        fns = {"sigmoid": torch.sigmoid, "tanh": torch.tanh, "raw": lambda x: x}
        return torch.stack([fns[k](r[:, i]) for i, k in enumerate(kinds)], dim=1)

    def forward(self, inputs: torch.Tensor, z: torch.Tensor, watch: list | None = None) -> torch.Tensor:
        """inputs (N, n_inputs), z (z_dim,) -> (N, out_channels): in (0, 1), except hue and a
        looped gradient (any number) and OKLab's or Evenlab's a and b (-1 to 1). `watch`: a list that gets
        what each layer with an activation takes in and gives out, then what the outputs take in, as Seen."""
        zs = self.spec.z_scale * z
        if self.sine:
            h = torch.cat([inputs, zs.expand(inputs.shape[0], -1)], dim=1)
            for omega, lin in [(self.first_omega0, self.first), *((self.hidden_omega0, lin) for lin in self.hidden)]:
                u = omega * lin(h)
                h = torch.sin(u)
                if watch is not None:
                    watch.append(Seen("sin", u, h))
            return self._finish(self._read_out(F.linear(h, self.readout.weight, self.readout.bias), watch))
        if self.mfn:
            v = torch.cat([inputs, zs.expand(inputs.shape[0], -1)], dim=1)
            h = u = torch.sin(self.filters[0](v))
            for lin, f in [(None, None), *zip(self.hidden, self.filters[1:])]:
                if lin is not None:
                    u = lin(h)
                    h = u * torch.sin(f(v))
                if watch is not None:
                    watch.append(Seen("wave", u, h))
            return self._finish(self._read_out(F.linear(h, self.readout.weight, self.readout.bias), watch))

        # `u` through (weight, bias) is the layer being worked out, before its activation. A layer
        # without one (the input sum, by default) is folded into the next: two matrices multiplied
        # once, in place of a wide layer for every pixel. The same function, gradients included.
        u, weight, bias = inputs, self.inp.weight, self.zin(zs)
        if self.fourier:
            u, size = self._waves(inputs)
            weight = weight * size
        for i, lin in enumerate([*self.hidden, self.readout]):
            name = layer_activation(self.spec, i)
            if name == "none" and _folds(u.shape[1], *lin.weight.shape):
                bias = F.linear(bias, lin.weight, lin.bias)
                weight = lin.weight @ weight
            else:
                pre = F.linear(u, weight, bias)
                u = _ACTS[name](pre)
                if watch is not None and name != "none":
                    watch.append(Seen(name, pre, u))
                weight, bias = lin.weight, lin.bias
        return self._finish(self._read_out(F.linear(u, weight, bias), watch))

    @staticmethod
    def _read_out(r: torch.Tensor, watch: list | None) -> torch.Tensor:
        if watch is not None:
            watch.append(Seen("out", r, None))
        return r

    def _waves(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`features` before each wave's size, and those sizes: for the next matrix to take in, as the
        first one takes in the frequencies and phases. Pixels pay for the angles, cosines and sines only."""
        if self.classic:
            turns = (self.proj.weight * self.freq[:, :, None]).flatten(0, 1)
            shift = (self.proj.bias * self.freq + self.phase).flatten()
            cos, sin = F.linear(inputs, turns, shift).chunk(2, dim=1)
            return torch.cat([torch.cos(cos), torch.sin(sin)], dim=1), self.amp.flatten()
        p = 2 * math.pi * (inputs @ self.waves.T)
        return torch.cat([torch.cos(p), torch.sin(p)], dim=1), self.band.repeat(2)

    def features(self, inputs: torch.Tensor) -> torch.Tensor:
        """The Fourier features of `inputs` (N, n_inputs): (N, 2 * fourier_dim), cosines first."""
        if not self.classic:
            p = 2 * math.pi * (inputs @ self.waves.T)
            return torch.cat([torch.cos(p) * self.band, torch.sin(p) * self.band], dim=-1)
        p = self.proj(inputs)
        return torch.cat(
            [
                self.amp[0] * torch.cos(p * self.freq[0] + self.phase[0]),
                self.amp[1] * torch.sin(p * self.freq[1] + self.phase[1]),
            ],
            dim=-1,
        )


def _folds(n_in: int, n_out: int, width: int) -> bool:
    """Whether n_in -> n_out in one matrix costs a pixel less than through a linear layer of `width`."""
    return n_in * n_out < width * (n_in + n_out)


ANNEAL_START = 0.1  # the share of the waves, coarsest first, fed in fully from the first step
ANNEAL_SOFT = 0.25  # how gradually each wave fades in, as a share of all of them


@torch.no_grad()
def fourier_window(waves: torch.Tensor, progress: float) -> torch.Tensor:
    """How much of each wave to feed in, `progress` (0..1) through a coarse-to-fine run (BARF):
    the coarsest first, every wave in full at 1. Ranked by size, so any way of drawing them works."""
    p = waves.shape[0]
    if progress >= 1:
        return torch.ones(p, device=waves.device)
    rank = torch.empty(p, device=waves.device)
    rank[waves.norm(dim=1).argsort()] = torch.arange(p, device=waves.device, dtype=rank.dtype) / p
    reach = ANNEAL_START + ANNEAL_SOFT + (1 - ANNEAL_START) * max(0.0, progress)
    w = ((reach - rank) / ANNEAL_SOFT).clamp(0, 1)
    return (1 - torch.cos(math.pi * w)) / 2


def _waves(t: torch.Tensor, mode: str, scale: float, g: torch.Generator) -> None:
    """Draw the waves B (fourier_dim, n_inputs), in cycles per coordinate unit, for `mode`."""
    p, n = t.shape
    top = scale / SPAN
    if mode == "gaussian":
        t.copy_(torch.randn(t.shape, generator=g) * top)
    elif mode == "uniform":
        t.copy_((torch.rand(t.shape, generator=g) * 2 - 1) * top * math.sqrt(3))
    elif mode == "grid":
        per = -(-p // n)  # waves per input
        sizes = torch.tensor([scale ** (k / max(1, per - 1)) / SPAN for k in range(per)])
        t.zero_()
        for j in range(p):
            t[j, j % n] = sizes[j // n]
    else:  # octaves
        d = torch.randn(t.shape, generator=g)
        d = d / d.norm(dim=1, keepdim=True).clamp_min(1e-12)
        r = scale ** torch.rand(p, 1, generator=g) / SPAN
        t.copy_(d * r)


def _uniform(t: torch.Tensor, bound: float, g: torch.Generator) -> None:
    t.copy_((torch.rand(t.shape, generator=g) * 2 - 1) * bound)


def _normal(t: torch.Tensor, std: float, g: torch.Generator) -> None:
    t.copy_(torch.randn(t.shape, generator=g) * std)


@torch.no_grad()
def _init(net: CPPNNet, spec: NetworkSpec) -> None:
    g = torch.Generator().manual_seed(spec.seed)
    if net.sine:
        bound = 1.0 / net.first.in_features
        _uniform(net.first.weight, bound, g)
        _uniform(net.first.bias, bound, g)
        for lin in net.hidden:
            bound = math.sqrt(6.0 / lin.in_features) / spec.hidden_omega0
            _uniform(lin.weight, bound, g)
            _uniform(lin.bias, bound, g)
        bound = 1.0 / math.sqrt(net.readout.in_features)  # PyTorch's default Linear init
        _uniform(net.readout.weight, bound, g)
        _uniform(net.readout.bias, bound, g)
        return
    if net.mfn:
        # the filters' frequencies: up to first_omega0 / 2 radians per unit along each input (15
        # reads as interference, not noise), shared out over the layers (their products add
        # frequencies); phases anywhere round the circle
        scale = 0.5 * spec.first_omega0 / math.sqrt(len(net.filters))
        for f in net.filters:
            _uniform(f.weight, scale, g)
            _uniform(f.bias, math.pi, g)
        # sizes kept from layer to layer (a sine filter halves the variance), so the picture has
        # contrast at any depth; the readout reaches well into the sigmoid's curve
        for lin in net.hidden:
            bound = math.sqrt(6.0 / lin.in_features)
            _uniform(lin.weight, bound, g)
            _uniform(lin.bias, 1.0 / math.sqrt(lin.in_features), g)
        bound = MFN_CONTRAST * math.sqrt(6.0 / net.readout.in_features)
        _uniform(net.readout.weight, bound, g)
        _uniform(net.readout.bias, 1.0 / math.sqrt(net.readout.in_features), g)
        return

    if net.fourier and not net.classic:
        _waves(net.waves, spec.fourier_mode, spec.fourier_scale, g)
        _uniform(net.inp.weight, WAVES_GAIN / math.sqrt(spec.fourier_dim), g)
    elif net.fourier:
        s = spec.fourier_scale
        _normal(net.proj.weight, s, g)
        _normal(net.proj.bias, s, g)
        _normal(net.amp, s, g)
        _normal(net.freq, s, g)
        _normal(net.phase, 1.0, g)
        _uniform(net.inp.weight, 1.0 / math.sqrt(net.inp.in_features), g)
    elif spec.init == "classic":
        _uniform(net.inp.weight, 1.0, g)  # as if each coordinate had its own Linear(1, w0)
    if spec.init != "classic":
        _init_scheme(net, spec, g)
        return
    _uniform(net.zin.weight, 1.0 / math.sqrt(spec.z_dim), g)
    for lin in net.hidden:
        _normal(lin.weight, 1.0, g)
        _uniform(lin.bias, 1.0 / math.sqrt(lin.in_features), g)
    _normal(net.readout.weight, 1.0, g)


def _init_scheme(net: CPPNNet, spec: NetworkSpec, g: torch.Generator) -> None:
    """A tanh network's weights by spec.init: each spread init_weight / sqrt(fan-in), the first
    layer's inputs and latent as one matrix; hidden biases normal with spread init_bias."""
    if spec.init in STANDARD_INITS:
        _init_standard(net, spec, g)
        return
    n_in = net.inp.in_features
    first = _matrix(net.inp.out_features, n_in + spec.z_dim, spec, g)
    net.inp.weight.copy_(first[:, :n_in])
    net.zin.weight.copy_(first[:, n_in:])
    for lin in net.hidden:
        lin.weight.copy_(_matrix(lin.out_features, lin.in_features, spec, g))
        _normal(lin.bias, spec.init_bias, g)
    net.readout.weight.copy_(_matrix(net.readout.out_features, net.readout.in_features, spec, g) * READOUT_GAIN)


def _init_standard(net: CPPNNet, spec: NetworkSpec, g: torch.Generator) -> None:
    """Xavier (Glorot) or Kaiming (He) normal draws with tanh's gain, zero biases: the starts that
    keep a deep network's signals and gradients steady, for training. The readout has gain 1."""

    def draw(rows: int, cols: int, gain: float) -> torch.Tensor:
        std = gain * (math.sqrt(2.0 / (rows + cols)) if spec.init == "xavier" else 1.0 / math.sqrt(cols))
        return torch.randn(rows, cols, generator=g) * std

    n_in = net.inp.in_features
    first = draw(net.inp.out_features, n_in + spec.z_dim, TANH_GAIN)
    net.inp.weight.copy_(first[:, :n_in])
    net.zin.weight.copy_(first[:, n_in:])
    for lin in net.hidden:
        lin.weight.copy_(draw(lin.out_features, lin.in_features, TANH_GAIN))
        lin.bias.zero_()
    net.readout.weight.copy_(draw(net.readout.out_features, net.readout.in_features, 1.0))


def _matrix(rows: int, cols: int, spec: NetworkSpec, g: torch.Generator) -> torch.Tensor:
    std = spec.init_weight / math.sqrt(cols)
    if spec.init == "orthogonal":
        a = torch.randn(max(rows, cols), min(rows, cols), generator=g)
        q, r = torch.linalg.qr(a)
        q = q * torch.sign(torch.diagonal(r))  # a uniform draw over orthogonal matrices
        q = q if rows >= cols else q.T
        # unit rows (or columns): times sqrt(rows / cols) when tall, so each neuron's sum is as big as a normal draw's
        return q * spec.init_weight * math.sqrt(max(rows, cols) / cols)
    if spec.init == "student_t":
        import numpy as np

        rng = np.random.default_rng(int(torch.randint(0, 2**62, (1,), generator=g)))
        t = torch.from_numpy(rng.standard_t(spec.init_nu, size=(rows, cols))).float()
        return t.clamp(-T_CLAMP, T_CLAMP) * std
    w = torch.randn(rows, cols, generator=g) * std
    if spec.init == "sparse":
        k = min(spec.init_k, cols)
        keep = torch.zeros(rows, cols)
        keep.scatter_(1, torch.rand(rows, cols, generator=g).argsort(dim=1)[:, :k], 1.0)
        w = w * keep * math.sqrt(cols / k)  # as much input in all as a dense row
    return w


@torch.no_grad()
def load_matching(net: CPPNNet, state: dict[str, torch.Tensor]) -> int:
    """Copy every tensor of `state` that this network has in the same shape; the rest stay as they are.

    Returns how many were copied. A preset applied to a network whose inputs or shape were kept
    from before (locked) still gets the weights that fit.
    """
    own, copied = net.state_dict(), 0
    for key, value in state.items():
        if key in own and own[key].shape == value.shape:
            own[key].copy_(value)
            copied += 1
    return copied


def reroll_signature(spec: NetworkSpec) -> tuple:
    """The fields that decide what the starting weights mean. Changing one starts the network again;
    any other reshaping (layers, widths, inputs, latent, channels) keeps the weights that fit."""
    return (
        spec.activation,
        spec.first_omega0,
        spec.hidden_omega0,
        spec.fourier,
        spec.fourier_scale,
        spec.fourier_mode,
        spec.seed,
        *_init_signature(spec),
    )


def _input_labels(spec: NetworkSpec) -> list[tuple]:
    """What each input column of `spec` means: an expression (and which repeat of it) or one
    channel of an image input. Columns with the same label mean the same thing in two specs."""
    seen: dict[str, int] = {}
    labels: list[tuple] = []
    for expr in spec.inputs:
        seen[expr] = seen.get(expr, 0) + 1
        labels.append(("in", expr, seen[expr]))
    for img in spec.image_inputs:
        src = (img.asset, img.layer, img.channels)
        for ch in range(IMAGE_CHANNELS.get(img.channels, 1)):
            labels.append(("img", *src, ch))
    return labels


def _column_labels(spec: NetworkSpec, key: str) -> list[tuple] | None:
    """The meaning of each column of the weight `key`, or None where columns line up by position."""
    ins = _input_labels(spec)
    zs = [("z", k) for k in range(spec.z_dim)]
    if key == "first.weight" or (key.startswith("filters.") and key.endswith(".weight")):
        return ins + zs
    if key == "zin.weight":
        return zs
    if key in ("waves", "proj.weight"):
        return ins
    if key == "inp.weight":
        if spec.fourier and spec.activation not in ("sine", "mfn"):
            p = spec.fourier_dim
            return [("cos", k) for k in range(p)] + [("sin", k) for k in range(p)]
        return ins
    return None


@torch.no_grad()
def load_overlap(net: CPPNNet, state: dict[str, torch.Tensor], old_spec: NetworkSpec | None = None) -> None:
    """Carry trained weights into a reshaped network so its picture barely moves.

    Where a tensor kept its shape and meaning it is copied. Where it grew, the part that fits is
    copied: columns are matched by what they mean (an input, a latent value, a Fourier feature)
    when `old_spec` is given, so removing or adding an input anywhere keeps the others' weights.
    Old neurons ignore new inputs (their columns are zero) and new neurons keep their seeded
    weights, so they can still learn. A layer added at the end of a tanh network starts as a pass-
    through (identity, no bias); for sine and Gabor networks it keeps its seeded weights."""
    own = net.state_dict()
    for key, target in own.items():
        old = state.get(key)
        if old is None:
            continue
        old = old.to(target.device, target.dtype)
        new_cols = _column_labels(net.spec, key) if old_spec is not None else None
        old_cols = _column_labels(old_spec, key) if new_cols is not None else None
        if new_cols is not None and old_cols is not None and old.dim() == target.dim() == 2:
            if new_cols == old_cols and old.shape == target.shape:
                target.copy_(old)
                continue
            rows = min(old.shape[0], target.shape[0])
            where = {label: i for i, label in enumerate(old_cols)}
            for j, label in enumerate(new_cols):
                i = where.get(label)
                target[:rows, j] = old[:rows, i] if i is not None else 0
        elif old.shape == target.shape:
            target.copy_(old)
        elif old.dim() == target.dim() == 2:
            rows, cols = min(old.shape[0], target.shape[0]), min(old.shape[1], target.shape[1])
            target[:rows, cols:] = 0
            target[:rows, :cols] = old[:rows, :cols]
        elif old.dim() == target.dim() == 1:
            n = min(old.shape[0], target.shape[0])
            target[:n] = old[:n]
    if not (net.sine or net.mfn):
        for i, lin in enumerate(net.hidden):
            if f"hidden.{i}.weight" not in state and lin.in_features == lin.out_features:
                lin.weight.copy_(torch.eye(lin.in_features))
                lin.bias.zero_()


def build_network(spec: NetworkSpec, device) -> CPPNNet:
    # A network can be asked for in the middle of a render, which computes in inference mode.
    # Weights made there could never be trained, so they are always made outside it.
    with torch.inference_mode(False):
        net = CPPNNet(spec)
        _init(net, spec)
        if spec.init_groups and not net.sine and not net.mfn:
            from .groups import redraw_groups

            redraw_groups(net, spec)
        return net.to(device)


class NetRegistry:
    """Owns the live network (and so the weights) of every CPPN layer, keyed by layer id."""

    def __init__(self, device):
        self.device = device
        self._nets: dict[str, tuple[tuple, CPPNNet]] = {}
        # The "original" of a layer: its weights when training first began (CPU), which the
        # keep-the-look objectives compare against. Kept until updated or the network is rebuilt.
        self._anchors: dict[str, tuple[tuple, dict[str, torch.Tensor], int]] = {}
        self._anchor_count = 0
        # Where a layer's training left off: optimiser state, step count and loss history. The
        # next run carries on from it, so a trained picture is not shaken up by a fresh optimiser
        # at the full learning rate. Dropped when the network is rebuilt.
        self._training: dict[str, tuple[tuple, dict]] = {}
        # Restore points a layer's weights can be put back to (CPU): "preset", the weights a preset
        # loaded, and "trained", where its training last stopped. Dropped when the network is rebuilt.
        self._marks: dict[str, dict[str, tuple[tuple, dict[str, torch.Tensor]]]] = {}

    def get(self, layer: CPPNLayer) -> CPPNNet:
        sig = shape_signature(layer.net)
        entry = self._nets.get(layer.id)
        if entry is None or entry[0] != sig:
            entry = (sig, build_network(layer.net, self.device))
            self._nets[layer.id] = entry
        entry[1].spec = layer.net
        return entry[1]

    def snapshot(self, layer_ids) -> dict:
        """The registry's entries for these layers (None where there is none), for `restore`."""
        return {i: self._nets.get(i) for i in layer_ids}

    def restore(self, snapshot: dict) -> None:
        for layer_id, entry in snapshot.items():
            if entry is None:
                self._nets.pop(layer_id, None)
            else:
                self._nets[layer_id] = entry

    def state(self, layer_id: str) -> dict[str, torch.Tensor]:
        return self._nets[layer_id][1].state_dict()

    def load_state(self, layer: CPPNLayer, state: dict[str, torch.Tensor]) -> None:
        with torch.inference_mode(False):  # see build_network
            net = CPPNNet(layer.net)
            net.load_state_dict(state)
            self._nets[layer.id] = (shape_signature(layer.net), net.to(self.device))

    def anchor(self, layer: CPPNLayer) -> dict[str, torch.Tensor] | None:
        entry = self._anchors.get(layer.id)
        return entry[1] if entry is not None and entry[0] == shape_signature(layer.net) else None

    def anchor_version(self, layer: CPPNLayer) -> int:
        """Changes whenever the layer's original does."""
        entry = self._anchors.get(layer.id)
        return entry[2] if entry is not None and entry[0] == shape_signature(layer.net) else 0

    def set_anchor(self, layer: CPPNLayer, state: dict[str, torch.Tensor] | None = None) -> None:
        """Make these weights (default: the layer's current ones) its original."""
        if state is None:
            state = self.get(layer).state_dict()
        self._anchor_count += 1
        with torch.inference_mode(False):  # see build_network
            kept = {k: v.detach().cpu().clone() for k, v in state.items()}
        self._anchors[layer.id] = (shape_signature(layer.net), kept, self._anchor_count)

    def ensure_anchor(self, layer: CPPNLayer) -> dict[str, torch.Tensor]:
        if self.anchor(layer) is None:
            self.set_anchor(layer)
        return self.anchor(layer)

    def training(self, layer: CPPNLayer) -> dict | None:
        entry = self._training.get(layer.id)
        return entry[1] if entry is not None and entry[0] == shape_signature(layer.net) else None

    def set_training(self, layer: CPPNLayer, state: dict) -> None:
        self._training[layer.id] = (shape_signature(layer.net), state)

    def drop_training(self, layer_id: str) -> None:
        self._training.pop(layer_id, None)

    def swap_anchors(self, kept: dict) -> dict:
        """Put back the originals of these layers (None: it has none) and return what they had, to put
        back in turn: what undo and redo do."""
        had = {i: self._anchors.pop(i, None) for i in kept}
        self._anchors.update({i: entry for i, entry in kept.items() if entry is not None})
        return had

    def mark(self, layer: CPPNLayer, kind: str) -> dict[str, torch.Tensor] | None:
        entry = self._marks.get(layer.id, {}).get(kind)
        return entry[1] if entry is not None and entry[0] == shape_signature(layer.net) else None

    def set_mark(self, layer: CPPNLayer, kind: str, state: dict[str, torch.Tensor] | None = None) -> None:
        """Keep these weights (default: the layer's current ones) as its `kind` restore point."""
        if state is None:
            state = self.get(layer).state_dict()
        with torch.inference_mode(False):  # see build_network
            kept = {k: v.detach().cpu().clone() for k, v in state.items()}
        self._marks.setdefault(layer.id, {})[kind] = (shape_signature(layer.net), kept)

    def marks(self, layer_id: str) -> dict:
        """The layer's restore points as kept, for `put_marks` (undo, copies)."""
        return dict(self._marks.get(layer_id, {}))

    def put_marks(self, layer_id: str, marks: dict) -> None:
        if marks:
            self._marks[layer_id] = dict(marks)
        else:
            self._marks.pop(layer_id, None)

    def anchored(self) -> list[str]:
        return list(self._anchors)

    def drop(self, layer_id: str) -> None:
        self._nets.pop(layer_id, None)
