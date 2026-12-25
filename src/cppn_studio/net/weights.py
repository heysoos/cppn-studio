"""A network's weights as the weights view shows them: a chain of matrices, one per layer of neurons,
each row one neuron's incoming weights (and its bias, where it has one).

tanh: the first layer reads the inputs and the latent (inp and zin side by side, no bias), then the
hidden layers, then the readout (no bias). sine: first, hidden, readout. mfn: its first filter, the
hidden layers and the readout; the later filters are not shown."""

from __future__ import annotations

import torch

from ..document.model import NetworkSpec
from .cppn import IMAGE_CHANNELS, CPPNNet, n_inputs, out_channels

_OUTPUT_LABELS = {"rgb": ["r", "g", "b"], "hsv": ["h", "s", "v"], "oklab": ["L", "a", "b"], "evenlab": ["L", "a", "b"], "mono": ["v"]}


def chain(net: CPPNNet) -> list[tuple[list[torch.Tensor], torch.Tensor | None]]:
    """(the weight tensors laid side by side, the bias or None) for each layer, first to last."""
    hidden = [([lin.weight], lin.bias) for lin in net.hidden]
    if net.sine:
        return [([net.first.weight], net.first.bias), *hidden, ([net.readout.weight], net.readout.bias)]
    if net.mfn:
        f = net.filters[0]
        return [([f.weight], f.bias), *hidden, ([net.readout.weight], net.readout.bias)]
    return [([net.inp.weight, net.zin.weight], None), *hidden, ([net.readout.weight], None)]


def chain_sizes(spec: NetworkSpec) -> list[int]:
    """How many neurons each column of the chain has, from the spec alone: column 0 the inputs (what
    the first matrix reads), then each layer's outputs, the last the network's outputs."""
    tanh = spec.activation not in ("sine", "mfn")
    first = 2 * spec.fourier_dim if tanh and spec.fourier else n_inputs(spec)
    return [first + spec.z_dim, *spec.widths, out_channels(spec)]


def matrix(parts: list[torch.Tensor]) -> torch.Tensor:
    return torch.cat([p.detach() for p in parts], dim=1)


@torch.no_grad()
def write(parts: list[torch.Tensor], w: torch.Tensor) -> None:
    """Put a whole matrix back into the tensors it was laid out from."""
    at = 0
    for p in parts:
        p.copy_(w[:, at : at + p.shape[1]].to(p.device, p.dtype))
        at += p.shape[1]


def input_labels(spec: NetworkSpec) -> list[str]:
    """What each column of the first matrix reads."""
    tanh = spec.activation not in ("sine", "mfn")
    if tanh and spec.fourier:
        p = spec.fourier_dim
        labels = [f"cos {k + 1}" for k in range(p)] + [f"sin {k + 1}" for k in range(p)]
    else:
        labels = list(spec.inputs)
        for n, image in enumerate(spec.image_inputs, 1):
            k = IMAGE_CHANNELS.get(image.channels, 1)
            labels += [f"img{n}"] if k == 1 else [f"img{n} {c}" for c in "rgba"[:k]]
    return labels + [f"z{k + 1}" for k in range(spec.z_dim)]


def output_labels(spec: NetworkSpec) -> list[str]:
    return list(_OUTPUT_LABELS[spec.output]) + (['alpha'] if spec.alpha else [])
