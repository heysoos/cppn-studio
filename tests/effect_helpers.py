"""Pictures and spaces shared by the effect tests."""

import torch

from cppn_studio.document.model import Transform
from cppn_studio.effects import registry
from cppn_studio.effects.base import Space, resolve
from cppn_studio.net.coords import Region

KINDS = sorted(registry.effects())


def ref_image() -> torch.Tensor:
    """64x48 premultiplied RGBA: a soft disc, a hard square, a gradient and transparency."""
    h, w = 48, 64
    yy, xx = torch.meshgrid(torch.arange(h).float(), torch.arange(w).float(), indexing="ij")
    img = torch.zeros(h, w, 4)
    d = ((xx - 16) ** 2 + (yy - 16) ** 2).sqrt()
    a = (1 - d / 10).clamp(0, 1)
    img[..., 0] += a * 0.9
    img[..., 1] += a * 0.3
    img[..., 3] += a
    img[8:24, 36:52] = torch.tensor([0.1, 0.6, 0.8, 1.0])
    g = (torch.arange(w).float() / (w - 1)) * 0.8 + 0.1
    img[30:44, :, 0] = g * 0.5
    img[30:44, :, 1] = g * 0.7
    img[30:44, :, 2] = g
    img[30:44, :, 3] = g
    return img.clamp(0, 1)


def space_for(w=64, h=48):
    aspect = w / h
    return Space(Region(-aspect, -1.0, aspect, 1.0, w, h), Transform())


def defaults(mod):
    return {p.name: p.default for p in mod.SPEC.params}


def space(w=96, h=64, x0=-1.5, x1=1.5, transform=None):
    return Space(Region(x0, -1.0, x1, 1.0, w, h), transform or Transform())


def run(kind, params, x, sp=None, soft=False):
    """Apply one effect over a 3 x 2 region (32 px a unit)."""
    mod = registry.effects()[kind]
    return mod.apply(x, resolve(mod.SPEC, params, sp or space(x.shape[1], x.shape[0])), soft)


def flat(rgb, a=1.0, h=64, w=96):
    x = torch.zeros(h, w, 4)
    x[..., :3] = torch.tensor(rgb) * a
    x[..., 3] = a
    return x


def ramp(h=64, w=96):
    g = torch.linspace(0, 1, w).expand(h, w)
    return torch.stack([g, g, g, torch.ones_like(g)], dim=-1)


def noise_picture(h=64, w=96, seed=3):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(h, w, 4, generator=g)
    x[..., :3] *= x[..., 3:]
    return x
