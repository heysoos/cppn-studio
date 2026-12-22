"""Training losses. Images are (H, W, 3) in [0, 1]; `weight` is an optional (H, W) map of how much each pixel counts."""

from __future__ import annotations

import functools
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..assets.store import AssetStore

VGG_URL = "https://download.pytorch.org/models/vgg19-dcbb9e9d.pth"
VGG_CFG = [64, 64, "M", 128, 128, "M", 256, 256, 256, 256, "M", 512, 512, 512, 512, "M", 512, 512, 512, 512, "M"]
STYLE_TAPS = (1, 6, 11, 20, 29)  # relu1_1, relu2_1, relu3_1, relu4_1, relu5_1 in torchvision's vgg19.features


def fit_target(store: AssetStore, asset: str, width: int, height: int, fit: str, device) -> torch.Tensor:
    """The image fitted to a width x height canvas as (H, W, 4); alpha is 0 where "contain" leaves bars."""
    arr = store.image(asset)
    scale = float(np.iinfo(arr.dtype).max) if np.issubdtype(arr.dtype, np.integer) else 1.0
    img = torch.from_numpy(arr.astype(np.float32) / scale).to(device).permute(2, 0, 1).unsqueeze(0)
    ih, iw = img.shape[2:]
    if fit == "stretch":
        return _resize(img, height, width)[0].permute(1, 2, 0)
    k = max(width / iw, height / ih) if fit == "cover" else min(width / iw, height / ih)
    w, h = max(1, round(iw * k)), max(1, round(ih * k))
    small = _resize(img, h, w)
    out = torch.zeros(1, 4, height, width, device=device)
    # centre: crop what overflows (cover) or pad what is missing (contain)
    sx, sy, dx, dy = max(0, (w - width) // 2), max(0, (h - height) // 2), max(0, (width - w) // 2), max(0, (height - h) // 2)
    cw, ch = min(w, width), min(h, height)
    out[:, :, dy : dy + ch, dx : dx + cw] = small[:, :, sy : sy + ch, sx : sx + cw]
    return out[0].permute(1, 2, 0)


def vignette(width: int, height: int, size: float, softness: float, device=None) -> torch.Tensor:
    """(H, W, 4): an opaque grey picture, white in the middle and fading to black at `size`.

    Distance is measured so that 1 touches the middle of each canvas edge (an ellipse on a canvas
    that is not square); the corners are at about 1.41. The fade takes the last `softness` of the
    way out and is smooth at both ends.
    """
    y = (torch.arange(height, dtype=torch.float32, device=device) + 0.5) / height * 2 - 1
    x = (torch.arange(width, dtype=torch.float32, device=device) + 0.5) / width * 2 - 1
    r = torch.sqrt(x[None, :] ** 2 + y[:, None] ** 2)
    inner = size * (1.0 - softness)
    t = ((r - inner) / max(size - inner, 1e-6)).clamp(0, 1)
    value = 1.0 - t * t * (3.0 - 2.0 * t)
    return torch.stack([value, value, value, torch.ones_like(value)], dim=-1)


def _distance(marked: torch.Tensor) -> torch.Tensor:
    """(H, W) bool -> how far each pixel is, in pixels, from the nearest marked one (0 on them).

    Exact, in two passes: along each row to the nearest marked pixel of that row, then down the
    columns, where the squared distance is the smallest (row distance)^2 + (rows apart)^2.
    """
    h, w = marked.shape
    far = float(2 * (h + w))
    cols = torch.arange(w, dtype=torch.float32, device=marked.device).expand(h, w)
    left = torch.where(marked, cols, torch.full_like(cols, -far)).cummax(dim=1).values
    right = torch.where(marked, cols, torch.full_like(cols, far)).flip(1).cummin(dim=1).values.flip(1)
    along = torch.minimum(cols - left, right - cols) ** 2
    rows = torch.arange(h, dtype=torch.float32, device=marked.device)
    apart = (rows[:, None] - rows[None, :]) ** 2
    out = torch.empty(h, w, dtype=torch.float32, device=marked.device)
    for x in range(0, w, 64):  # a strip of columns at a time keeps the (H, H, columns) table small
        out[:, x : x + 64] = (apart[:, :, None] + along[None, :, x : x + 64]).min(dim=1).values
    return out.sqrt()


def feathered_alpha(alpha: torch.Tensor, feather: float, edge: float) -> torch.Tensor:
    """(H, W) transparency of a target -> one that is solid on the target and fades out around it.

    Distances are fractions of the picture's height, measured from the target's outline (where
    its alpha crosses one half), positive outwards. The result is 1 up to `edge` from the outline
    and falls smoothly to 0 over the next `feather`. A positive `edge` leaves a solid margin
    around the target; a negative one starts the fade inside it. `feather` 0 is a hard edge.
    """
    inside = alpha >= 0.5
    # half a pixel puts the outline between the last pixel inside and the first one outside
    signed = torch.where(inside, 0.5 - _distance(~inside), _distance(inside) - 0.5) / alpha.shape[0]
    t = ((signed - edge) / max(feather, 1e-6)).clamp(0, 1)
    return 1.0 - t * t * (3.0 - 2.0 * t)


def _resize(img: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """(1, C, H, W) resampled. With transparency (C = 4) the colours are weighted by it, so what
    lies under the clear parts does not tint the edges."""
    size = dict(size=(height, width), mode="bilinear", antialias=True, align_corners=False)
    if img.shape[1] != 4:
        return F.interpolate(img, **size).clamp(0, 1)
    alpha = img[:, 3:4]
    out = F.interpolate(torch.cat([img[:, :3] * alpha, alpha], dim=1), **size)
    a = out[:, 3:4].clamp(0, 1)
    colours = torch.where(a > 1e-6, out[:, :3] / a.clamp_min(1e-6), torch.zeros_like(out[:, :3]))
    return torch.cat([colours, a], dim=1).clamp(0, 1)


def _mean(values: torch.Tensor, weight: torch.Tensor | None) -> torch.Tensor:
    if weight is None:
        return values.mean()
    while weight.dim() < values.dim():
        weight = weight.unsqueeze(-1)
    return (values * weight).sum() / (weight.expand_as(values).sum() + 1e-8)


def _standardise(x: torch.Tensor) -> torch.Tensor:
    return (x - x.mean()) / (x.std() + 1e-6)


def luma(img: torch.Tensor) -> torch.Tensor:
    return img.mean(dim=-1)


@functools.lru_cache(maxsize=4)
def _ssim_window(dtype, device) -> torch.Tensor:
    with torch.inference_mode(False):  # kept for training, whoever asks first
        x = torch.arange(11, dtype=dtype, device=device) - 5
        g = torch.exp(-(x**2) / (2 * 1.5**2))
        return (g[:, None] * g[None, :] / g.sum() ** 2)[None, None]


def ssim(a: torch.Tensor, b: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """Structural similarity of two (H, W) images in [0, 1], 11-pixel gaussian window."""
    planes = torch.stack([a, b, a * a, b * b, a * b])[:, None]  # blurred in one go; the edge repeats: no black border
    mu_a, mu_b, aa, bb, ab = F.conv2d(F.pad(planes, (5, 5, 5, 5), mode="replicate"), _ssim_window(a.dtype, a.device))[:, 0].unbind(0)
    var_a, var_b, cov = aa - mu_a**2, bb - mu_b**2, ab - mu_a * mu_b
    c2 = 0.03**2
    # Brightness is compared as SSIM compares it at mid-grey, at every level: the usual
    # (2ab + c1) / (a² + b² + c1) goes flat near black, so dark targets would barely pull.
    brightness = SSIM_MID / (SSIM_MID + (mu_a - mu_b) ** 2)
    score = brightness * (2 * cov + c2) / (var_a + var_b + c2)
    return _mean(score, weight)


SSIM_MID = 2 * 0.5**2  # a² + b² at mid-grey


def structure_loss(out, target, weight=None, detail: float = 1.0, scales: int = 1) -> torch.Tensor:
    """Structure of `out` (H, W, 3) against a target (H, W, 4+) in straight alpha. Where the target
    is see-through, the layer's own picture (held fixed) stands behind it: its edges are measured
    against what the layer draws there, not against the black stored under transparent pixels."""
    alpha = target[..., 3:4]
    seen = alpha * target[..., :3] + (1 - alpha) * out.detach()
    return image_loss(out, seen, "ssim", weight=weight, detail=detail, scales=scales)


def coarsen(img: torch.Tensor, detail: float) -> torch.Tensor:
    """An (H, W) or (H, W, C) image shrunk to `detail` of its size, averaging what is finer away."""
    h, w = img.shape[:2]
    size = (max(2, round(h * detail)), max(2, round(w * detail)))
    planes = img[None, None] if img.dim() == 2 else img.permute(2, 0, 1)[None]
    small = F.interpolate(planes, size=size, mode="bilinear", antialias=True, align_corners=False)
    return small[0, 0] if img.dim() == 2 else small[0].permute(1, 2, 0)


CHARBONNIER_EPS = 1e-3


def image_loss(
    out, target, metric: str = "mse", match_contrast: bool = False, weight=None, detail: float = 1.0, error: str = "squared", scales: int = 1
) -> torch.Tensor:
    """`error` "absolute" is Charbonnier's smooth |d|. `scales` above 1 also compares copies
    blurred to half, a quarter ... of the size (pictures only, not scattered points), averaged."""
    if scales > 1:
        sizes = [detail * 0.5**s for s in range(scales)]
        return sum(image_loss(out, target, metric, match_contrast, weight, d, error) for d in sizes) / scales
    if detail < 1.0:  # compare the layout only: fine texture is averaged away on both sides
        out, target = coarsen(out, detail), coarsen(target, detail)
        weight = None if weight is None else coarsen(weight, detail)
    if metric == "ssim":
        return 1.0 - ssim(luma(out), luma(target), weight)
    if metric == "luma":
        out, target = luma(out), luma(target)
    if match_contrast:
        out, target = _standardise(out), _standardise(target)
    d = out - target
    if error == "absolute":
        return _mean(torch.sqrt(d * d + CHARBONNIER_EPS**2) - CHARBONNIER_EPS, weight)
    return _mean(d * d, weight)


def radial_spectrum(img: torch.Tensor, bins: int = 48, colour: bool = False) -> torch.Tensor:
    """Log power of the luminance by spatial frequency (DC dropped, mean removed), so only its shape
    counts: (bins - 1,). With `colour`, one for each of red, green and blue: (3, bins - 1)."""
    if colour:
        return torch.stack([radial_spectrum(img[..., c : c + 1].expand(*img.shape[:2], 3), bins) for c in range(3)])
    y = luma(img)
    h, w = y.shape
    power = torch.fft.fftshift(torch.fft.fft2(y - y.mean()).abs() ** 2)
    fy = torch.arange(h, device=y.device) - h // 2
    fx = torch.arange(w, device=y.device) - w // 2
    r = torch.sqrt((fy[:, None] / h) ** 2 + (fx[None, :] / w) ** 2)
    idx = (r / 0.5 * bins).long().clamp(max=bins)  # frequencies past Nyquist on the diagonal share the last bin
    sums = torch.zeros(bins + 1, device=y.device, dtype=y.dtype).scatter_add(0, idx.flatten(), power.flatten())
    counts = torch.zeros(bins + 1, device=y.device, dtype=y.dtype).scatter_add(0, idx.flatten(), torch.ones_like(power).flatten())
    spec = torch.log(sums[1:bins] / counts[1:bins].clamp_min(1) + 1e-12)
    return spec - spec.mean()


def slope_spectrum(beta: float, bins: int = 48, device=None) -> torch.Tensor:
    """The spectrum of 1/f^beta noise, in the same form as `radial_spectrum`."""
    f = (torch.arange(1, bins, device=device, dtype=torch.float32) + 0.5) / bins * 0.5
    spec = -beta * torch.log(f)
    return spec - spec.mean()


def falloff_picture(width: int, height: int, beta: float) -> torch.Tensor:
    """(H, W, 4): an example of what a falloff asks for: grey 1/f^beta noise, always the same noise."""
    noise = torch.fft.fft2(torch.randn(height, width, generator=torch.Generator().manual_seed(0)))
    r = torch.sqrt(torch.fft.fftfreq(height)[:, None] ** 2 + torch.fft.fftfreq(width)[None, :] ** 2)
    r[0, 0] = 1.0
    picture = torch.fft.ifft2(noise * r ** (-beta / 2)).real
    grey = (0.5 + 0.2 * (picture - picture.mean()) / picture.std().clamp_min(1e-6)).clamp(0, 1)
    return torch.stack([grey, grey, grey, torch.ones_like(grey)], dim=-1)


def spectral_loss(out: torch.Tensor, target_spectrum: torch.Tensor, low: float = 0.0, high: float = 1.0, colour: bool = False) -> torch.Tensor:
    """How far the spectrum's shape is from the target's, over the frequencies from `low` to `high`
    (fractions of the range; only the shape within it counts). A (3, n) target compares in colour."""
    n = target_spectrum.shape[-1]
    if colour and target_spectrum.dim() == 1:
        target_spectrum = target_spectrum.expand(3, n)  # a falloff: the same for each colour
    spec = radial_spectrum(out, n + 1, colour=target_spectrum.dim() == 2)
    if (low, high) != (0.0, 1.0):
        a = min(int(low * n), n - 2)
        b = max(round(high * n), a + 2)
        spec, target_spectrum = spec[..., a:b], target_spectrum[..., a:b]
        spec = spec - spec.mean(-1, keepdim=True)
        target_spectrum = target_spectrum - target_spectrum.mean(-1, keepdim=True)
    return ((spec - target_spectrum) ** 2).mean()


def with_colour(img: torch.Tensor, amount: float) -> torch.Tensor:
    """The picture with its colour turned down toward its brightness: 1 leaves it, 0 is grey."""
    if amount >= 1.0:
        return img
    y = luma(img)[..., None]
    return y + amount * (img - y)


def scaled(img: torch.Tensor, scale: float, least: int = 16) -> torch.Tensor:
    """(H, W, C) resized by `scale`, never below `least` pixels on its short side."""
    if scale == 1.0:
        return img
    h, w = img.shape[:2]
    k = max(scale, least / min(h, w))
    return _resize(img.permute(2, 0, 1)[None], max(1, round(h * k)), max(1, round(w * k)))[0].permute(1, 2, 0)


class VGGFeatures(nn.Module):
    """VGG19's convolutional stack, returning the activations style transfer uses."""

    def __init__(self):
        super().__init__()
        layers, c = [], 3
        for v in VGG_CFG:
            if v == "M":
                layers.append(nn.MaxPool2d(2, 2))
            else:
                layers += [nn.Conv2d(c, v, 3, padding=1), nn.ReLU(inplace=False)]
                c = v
        self.features = nn.Sequential(*layers[: STYLE_TAPS[-1] + 1])
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, img: torch.Tensor) -> list[torch.Tensor]:
        x = (img.permute(2, 0, 1).unsqueeze(0) - self.mean) / self.std
        taps = []
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in STYLE_TAPS:
                taps.append(x)
        return taps


def vgg_weights_present() -> bool:
    from pathlib import Path

    return (Path(torch.hub.get_dir()) / "checkpoints" / "vgg19-dcbb9e9d.pth").is_file()


def load_vgg(device) -> VGGFeatures:
    """Uses the copy in torch's cache; downloads it (548 MB) the first time if it is not there."""
    net = VGGFeatures()
    state = torch.hub.load_state_dict_from_url(VGG_URL, map_location="cpu", progress=False)
    # only the convolutions up to the last tap; the file also holds the rest of VGG19
    wanted = {k: v for k, v in state.items() if k.startswith("features.") and int(k.split(".")[1]) <= STYLE_TAPS[-1]}
    net.features.load_state_dict({k.removeprefix("features."): v for k, v in wanted.items()}, strict=True)
    for p in net.parameters():
        p.requires_grad_(False)
    return net.eval().to(device)


def weight_distance(net: nn.Module, original: dict[str, torch.Tensor]) -> torch.Tensor:
    """How far the weights have moved from `original`, relative to its size: 0 means untouched."""
    names, params = zip(*net.named_parameters())
    before = torch.cat([original[n].flatten() for n in names])  # all in one row: a few operations, not a few per tensor
    moved = ((torch.cat([p.flatten() for p in params]) - before) ** 2).sum()
    rest = [v.flatten() for n, v in original.items() if n not in names]  # buffers: they count in its size
    return moved / (torch.cat([before, *rest]) ** 2).sum().clamp_min(1e-12)


def gram(features: torch.Tensor) -> torch.Tensor:
    _, c, h, w = features.shape
    f = features.reshape(c, h * w)
    return f @ f.T / (c * h * w)


def style_loss(features: list[torch.Tensor], target_grams: list[torch.Tensor], weights: list[float]) -> torch.Tensor:
    total = features[0].new_zeros(())
    for f, g, w in zip(features, target_grams, weights):
        if w > 0:
            # relative to the target's own size, so every tap and every style weighs alike: 0 is the same texture
            total = total + w * ((gram(f) - g) ** 2).sum() / (g**2).sum().clamp_min(1e-12)
    return total
