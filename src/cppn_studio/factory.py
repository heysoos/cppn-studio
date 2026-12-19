"""Convenience constructors for layers and documents."""

from __future__ import annotations

from .document.model import Canvas, CPPNLayer, Document, FillLayer, ImageLayer, NetworkSpec, TextLayer, new_id
from .net.cppn import seeded_z
from .net.presets import PRESETS


def new_cppn_layer(name: str, seed: int, **spec_fields) -> CPPNLayer:
    spec = NetworkSpec(seed=seed, **spec_fields)
    return CPPNLayer(id=new_id(), name=name, net=spec, z=seeded_z(seed, spec.z_dim))


def new_image_layer(name: str, asset: str) -> ImageLayer:
    return ImageLayer(id=new_id(), name=name, asset=asset)


def new_fill_layer(name: str, **fields) -> FillLayer:
    return FillLayer(id=new_id(), name=name, **fields)


def new_text_layer(name: str, **fields) -> TextLayer:
    return TextLayer(id=new_id(), name=name, **fields)


def random_document(
    width: int, height: int, n_layers: int, seed: int, dpi: float = 300.0, preset: str = "default"
) -> Document:
    """Layer i is "Layer {i}" with seed + i; the bottom is normal at 100 %, the rest screen at 60 %."""
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; choose from {', '.join(PRESETS)}")
    layers = []
    for i in range(n_layers):
        layer = new_cppn_layer(f"Layer {i}", seed + i, widths=list(PRESETS[preset]))
        if i > 0:
            layer.blend, layer.opacity = "screen", 0.6
        layers.append(layer)
    return Document(canvas=Canvas(width, height, dpi), layers=layers)
