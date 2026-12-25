"""The document: plain dataclasses, no torch. Index 0 of ``Document.layers`` is the bottom layer."""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field

BLEND_MODE_NAMES = (
    "normal",
    "multiply",
    "screen",
    "overlay",
    "soft_light",
    "hard_light",
    "add",
    "subtract",
    "difference",
    "darken",
    "lighten",
    "color_dodge",
    "color_burn",
    "hue",
    "saturation",
    "color",
    "luminosity",
)
PASS_THROUGH = "pass_through"  # a group's own mode: its members blend with what is below the group


def new_id() -> str:
    return uuid.uuid4().hex[:12]


@dataclass
class Canvas:
    width_px: int
    height_px: int
    dpi: float = 300.0
    background: str | None = None  # "#rrggbb", or None for transparent
    # where effects laid on the canvas (Grain, Pixelate, Halftone, Dither) start their pattern, in document
    # coordinates, once reframing has moved it with the art; None: the middle of the canvas
    origin: list[float] | None = None
    # [x0, y0, x1, y1] in document coordinates: how far past the canvas effects may read, once it was
    # reframed (a Mirror still reflects the art cropped away); None: to the canvas's edge
    reach: list[float] | None = None

    @property
    def aspect(self) -> float:
        return self.width_px / self.height_px


@dataclass(init=False)
class Transform:
    """Places layer content in the document: doc = t + R(rotation) * diag(scale_x, scale_y) * layer.

    The layer is stretched along its own axes first, then turned, so its frame stays a rectangle.
    A negative scale flips that axis. `scale` (also accepted when making one, as files and
    commands from before 0.3 have it) is the overall size, the geometric mean of the two: setting
    it resizes both and keeps their ratio."""

    tx: float = 0.0
    ty: float = 0.0
    rotation: float = 0.0  # radians
    scale_x: float = 1.0
    scale_y: float = 1.0

    def __init__(self, tx: float = 0.0, ty: float = 0.0, rotation: float = 0.0, scale: float | None = None, scale_x: float = 1.0, scale_y: float = 1.0):
        self.tx, self.ty, self.rotation = tx, ty, rotation
        self.scale_x, self.scale_y = scale_x, scale_y
        if scale is not None:
            self.scale_x, self.scale_y = _times(scale_x, scale), _times(scale_y, scale)

    @property
    def scale(self) -> float:
        try:
            return abs(self.scale_x * self.scale_y) ** 0.5
        except TypeError:
            return float("nan")

    @scale.setter
    def scale(self, value: float) -> None:
        now = self.scale
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if not number or not value > 0:
            self.scale_x = self.scale_y = 0.0 if number else float("nan")  # refused when the document is checked
        elif now > 0 and math.isfinite(now):
            self.scale_x, self.scale_y = self.scale_x * value / now, self.scale_y * value / now
        else:
            self.scale_x = self.scale_y = value

    @property
    def uniform(self) -> bool:
        """The same size along both axes and no flip: a similarity, as every transform was before 0.3."""
        return self.scale_x == self.scale_y


def _times(a, b):
    try:
        return a * b
    except TypeError:
        return float("nan")


@dataclass
class Mask:
    asset: str = ""  # the image the mask is read from, when `layer` is empty
    transform: Transform = field(default_factory=Transform)
    invert: bool = False
    linked: bool = False  # True: follows the layer's transform; False: fixed in document space
    channel: str = "alpha"  # "alpha" | "luma" | "r" | "g" | "b"
    fill: float = 0.0  # the mask past the edge of its image: 0 hides (imported masks), 1 goes on as at the edge (painted ones)
    # A layer's id: the mask is that layer's picture as it looks (colour settings and its own mask
    # applied), read through `channel`; the layer's own id reads its own picture. It stays live, so
    # a CPPN source follows its network. Empty: the mask is the image `asset`. Transform, linked
    # and fill apply to image masks only.
    layer: str = ""


@dataclass
class ImageInputSpec:
    asset: str  # an imported image; empty when `layer` is set
    gain: float = 1.0
    # A layer's id: the input is that layer's picture as it looks (colour settings and its mask
    # applied), live like a mask made from a layer. Never the layer reading it.
    layer: str = ""
    channels: str = "grey"  # "grey" (one input) | "rgb" (three) | "rgba" (four)
    # The canvas it was fitted to, kept when the canvas is changed so that the art stays: [aspect, scale, x, y].
    # An image is fitted to a canvas of that aspect; a layer's picture is read at scale * p + (x, y) for the
    # point p of the layer's space. None: the canvas as it is, [its aspect, 1, 0, 0].
    fit: list[float] | None = None


@dataclass
class NetworkSpec:
    widths: list[int] = field(default_factory=lambda: [512, 128, 64, 32, 16, 16, 3])
    activation: str = "tanh"  # "tanh" | "sine" | "mfn"
    # tanh networks only: the activation of each layer, first to last ("none", "tanh", "sin", "cos",
    # "abs", "sigmoid", "gauss", "gabor", "finer"; see net/cppn.py). Layers the list does not reach
    # keep the original behaviour: none on the first (the input sum), tanh on the rest. Changing an entry keeps the weights.
    activations: list[str] = field(default_factory=list)
    # coordinates span -2..2, twice SIREN's -1..1: 15 here waves like SIREN's 30. An mfn uses it as
    # its filters' overall frequency.
    first_omega0: float = 15.0
    hidden_omega0: float = 30.0
    fourier: bool = False
    fourier_dim: int = 128
    fourier_scale: float = 3.0
    # How the waves are drawn: "classic" | "gaussian" | "uniform" | "grid" | "octaves" (net/cppn.py)
    fourier_mode: str = "classic"
    # What the network is fed: 1 to 8 expressions over x, y, r (radius) and a (angle); see net/expr.py.
    inputs: list[str] = field(default_factory=lambda: ["x", "y", "r"])
    normalize_inputs: bool = False  # map each expression to [-1, 1] over the unit square first
    image_inputs: list[ImageInputSpec] = field(default_factory=list)
    coord_scale: float = 2.0
    z_dim: int = 16
    z_scale: float = 1.0
    # The colour model of the network's outputs: "rgb" | "hsv" | "oklab" | "evenlab" | "mono" (one output through
    # `gradient`). `alpha` adds a last output, transparency, to any of them.
    output: str = "rgb"
    alpha: bool = False
    gradient: list[tuple[float, str]] = field(default_factory=lambda: [(0.0, "#000000"), (1.0, "#ffffff")])
    gradient_loop: bool = False  # "mono": the output wraps round and the stops form a loop
    gradient_space: str = "rgb"  # "mono": colours between stops are mixed in "rgb" | "oklab" | "evenlab"
    # tanh networks only: how the starting weights are drawn from the seed (net/cppn.py). "classic"
    # is the original draw; the rest spread each weight by init_weight / sqrt(fan-in) and each bias
    # by init_bias, as "normal" | "orthogonal" | "student_t" (init_nu degrees of freedom) | "sparse"
    # (init_k non-zero inputs per neuron).
    init: str = "classic"
    init_weight: float = 2.0
    init_bias: float = 0.5
    init_nu: float = 3.0
    init_k: int = 3
    # tanh networks only: the groups of weights ("inputs" | "latent" | "hidden" | "biases" | "readout")
    # drawn their own way, not as `init` has them (net/groups.py). Each entry has every setting: `dist`
    # "uniform" | "normal" | "student_t" | "sparse" | "orthogonal", `spread` (the standard deviation,
    # before `per`), `per` "none" | "in" | "avg" (divided by sqrt of the neuron's inputs, or of the mean of
    # its layer's inputs and outputs), `nu` (student_t) and `k` (sparse).
    init_groups: dict[str, dict] = field(default_factory=dict)
    seed: int = 0


@dataclass(kw_only=True)
class Objective:
    """One term of a training loss. Fields that do not apply to its kind are ignored."""

    id: str
    # "image" | "style" | "spectral" | "map" | "anchor" (stay near the original weights), or one that acts on the
    # network alone (train/regularise.py): "range" | "smooth" | "l1" | "l2" | "neurons" | "wiring"
    kind: str
    weight: float = 1.0
    enabled: bool = True
    # What an image, style or spectral objective compares against: an "image" file (`asset`), the
    # "layers" marked as target, composited, one "layer" (`layer`, whether or not it is showing),
    # the layer's own "original" look, or (image) a "vignette": solid in the middle, fading outwards.
    source: str = "image"
    layer: str | None = None  # source "layer": the id of the layer to aim at
    # image: which of the layer's outputs are trained, as letters of "rgba"; "" is all it has. Colour
    # outputs aim at the same colour of the target; "a" (transparency) aims at the target's own
    # transparency, or at its brightness when the target is opaque everywhere.
    channels: str = ""
    # image: what the layer's transparency is trained to outside the target (around a cropped image,
    # in the bars of a "contain" fit). "free": nothing, like its colour there. "clear": transparent.
    # "fade": solid on the target, fading to transparent around its outline over `feather`, starting
    # `edge` out from it (negative: inside it). Both are fractions of the canvas height.
    outside: str = "free"
    feather: float = 0.1
    edge: float = 0.0
    size: float = 0.8  # vignette: where it has faded out; 1 touches the middle of the canvas edges
    softness: float = 0.5  # vignette: how much of that distance the fade takes; 0 is a hard edge
    asset: str | None = None  # target, style or spectral reference image
    detail: float = 1.0  # image: 1 matches every training pixel; less compares blurred, so only the layout counts
    fit: str = "cover"  # how the image is fitted to the canvas: "cover" | "contain" | "stretch"
    metric: str = "mse"  # image: "mse" | "luma" | "ssim"
    match_contrast: bool = False  # image: standardise output and target before comparing
    error: str = "squared"  # image: "squared" | "absolute" (Charbonnier: sharper edges, kinder to outliers)
    scales: int = 1  # image: also compare copies blurred to 1/2, 1/4 ... (this many sizes in all)
    # image: what the colours' loss is made of (train/edges.py): the comparison by `metric`, the
    # change from pixel to pixel (gradient) and how that change changes (Laplacian). 0 leaves one out.
    mix_pixels: float = 1.0
    mix_gradient: float = 0.0
    mix_laplacian: float = 0.0
    mix_size: float = 0.005  # how wide the gradient and Laplacian read, as a share of the canvas's short side
    style_weights: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0, 1.0, 1.0])  # relu1_1 .. relu5_1
    spectrum: str = "image"  # spectral: match the reference image, or a 1/f^beta "slope"
    beta: float = 2.0
    style_scale: float = 1.0  # style: how big the reference's texture comes out (the reference is resized by this)
    style_colour: float = 1.0  # style: how much colour counts beside texture; 0 matches brightness only
    band_low: float = 0.0  # spectral: the coarsest and finest detail compared, as fractions of the
    band_high: float = 1.0  # frequencies a picture holds (0 coarsest, 1 the finest a pixel can show)
    spectrum_colour: bool = False  # spectral: compare red, green and blue each, not only brightness
    # map (prototype, train/maps.py): the layer's `map_to` is trained to follow the target's `map_from`:
    # high where it is high, low where it is low, or the other way round with `map_invert`.
    map_from: str = "brightness"  # one of maps.FEATURES
    map_to: str = "detail"
    map_invert: bool = False
    map_local: bool = False  # compared in a neighbourhood of every pixel, not over the whole picture
    map_size: float = 0.1  # local: how wide the neighbourhood is, as a share of the canvas's short side


@dataclass(kw_only=True)
class TrainSpec:
    objectives: list[Objective] = field(default_factory=list)
    optimizer: str = "adam"  # "adam" | "sgd" | "muon" | "madam" | "langevin" (train/optimisers.py)
    # Settings of one optimiser each, so each keeps its own while another is chosen
    adam_momentum: float = 0.9
    sgd_momentum: float = 0.0
    muon_momentum: float = 0.95
    temperature: float = 0.25  # langevin: how much noise each step adds; 0 = none
    # "singular": every weight matrix keeps its original's singular values (train/constrain.py)
    weight_constraint: str = "none"  # "none" | "singular"
    constraint_strength: float = 1.0  # 1 holds them exactly; less lets them stray, 0 = no constraint
    lr: float = 1e-3
    lr_decay: float = 1.0  # the learning rate is multiplied by this every decay_every steps
    decay_every: int = 1000
    # The first `warmup` steps of a run from the start climb linearly to the rate; a run that carries
    # on skips it. "cosine" falls from the rate to lr * lr_end at the step limit (max_steps); "step",
    # and cosine without a limit, use lr_decay every decay_every steps. Files saved before these
    # existed load as warmup 0, "step", clip_norm 0 and first_lr 1 (LEGACY_TRAIN in serialize.py).
    warmup: int = 100
    schedule: str = "cosine"  # "step" | "cosine"
    lr_end: float = 0.1
    grad_norm: bool = False  # every tensor's gradient rescaled to unit size ("Equalise gradients")
    clip_norm: float = 1.0  # the whole gradient clipped to this length (clip_grad_norm_); 0 = off
    # Previews and the kept result use an average of the weights over recent steps (EMA): each step
    # moves it 1 - ema of the way. 0 = off; 0.99 averages about the last hundred steps.
    ema: float = 0.0
    first_lr: float = 1.0  # the Fourier features' and the first layer's rate, times the learning rate
    # Fourier waves (not classic) fade in coarsest first over this many steps (BARF); 0 = all at once
    fourier_anneal: int = 0
    resolution: int = 256  # long side of the training grid, in pixels
    z_noise: float = 0.0
    coord_noise: float = 0.0  # in training pixels
    trainable: str = "all"  # "all" | "freeze_readout"
    mask_aware: bool = False
    # Where a step looks: "grid" (an even grid over the whole canvas), "area" (that grid fitted to the
    # part the targets cover), "scatter" (points drawn afresh every step, more where the targets have
    # detail) or "patches" (the grid, and close-up squares where the targets have detail).
    sampling: str = "area"  # files from before sampling existed load as "grid" (serialize.LEGACY_TRAIN)
    emphasis: float = 0.5  # scatter: 0 spreads the points evenly, 1 follows the targets' detail
    points: int = 0  # scatter: points per step; 0 = as many as the even grid has
    # "patches": besides the even grid, every step looks at a few close-up squares of the canvas
    patches: int = 8  # how many
    patch_size: int = 64  # pixels along a side of every patch, whatever it covers
    # how much of the canvas a patch covers, as a share of its short side: each patch picks a size
    # between these, so a smaller one looks closer. A step's patches never overlap.
    patch_min: float = 0.1
    patch_max: float = 0.3
    # shapes drawn on the canvas, each looked at every step besides the random patches: a closed
    # outline of [x, y] points in document coordinates. Only the pixels inside it count.
    drawn_patches: list = field(default_factory=list)
    whole_canvas: bool = True  # patches: the even grid over the whole canvas counts too
    max_steps: int = 0  # 0 = until stopped
    preview_every: int = 20
    through_effects: bool = True  # the loss sees the layer after its effects
    # Learning rates of parts of the network, times the rate: {"column" (1 the first layer of neurons,
    # as in the weights view; its incoming weights and biases), "neuron" (None: the whole column; its
    # row and bias), "input" (None, or one weight of that neuron), "scale" (0 to 10), "frozen"}. A
    # parameter's update is multiplied by every entry that covers it (0 where one is frozen).
    rates: list = field(default_factory=list)


@dataclass(kw_only=True)
class Effect:
    """One effect in a layer's stack. `kind` names a folder in effects/; unknown kinds are kept."""

    id: str
    kind: str
    enabled: bool = True
    params: dict = field(default_factory=dict)  # by name; a missing one takes the effect's default


@dataclass(kw_only=True)
class CPPNLayer:
    id: str
    name: str
    net: NetworkSpec
    z: list[float]
    kind: str = "cppn"
    visible: bool = True
    opacity: float = 1.0
    blend: str = "normal"
    transform: Transform = field(default_factory=Transform)
    mask: Mask | None = None
    target: bool = False  # part of the training target, not of the picture
    clip: bool = False  # clipped to the layer below: it shows only where that layer does (a clipping mask)
    effects: list[Effect] = field(default_factory=list)  # applied in order, after the layer is drawn
    effects_on: bool = True  # the whole stack on or off, keeping each effect's own eye
    effect_scale: float = 1.0  # times each effect's size: what keeps it beside the art when the canvas is reframed
    group: str = ""  # the id of the group it is in; empty: none
    train: TrainSpec | None = None
    trained_steps: int = 0  # training steps behind the current weights; 0 = straight from the seed


@dataclass(kw_only=True)
class ImageLayer:
    """A layer of pixels: an imported image (kind "image", live until rasterized or painted on) or a
    pixel layer (kind "pixels"), made in the app to draw on: its raster grows, in its own space,
    when an edit needs room."""

    id: str
    name: str
    asset: str
    kind: str = "image"  # one of IMAGE_KINDS
    visible: bool = True
    opacity: float = 1.0
    blend: str = "normal"
    transform: Transform = field(default_factory=Transform)
    mask: Mask | None = None
    target: bool = False  # part of the training target, not of the picture
    # The box [x0, y0, x1, y1] in the layer's own space that the raster covers; None: the image is
    # contain-fitted in the canvas, centred (as an imported image is). Set when a raster grows.
    frame: list[float] | None = None
    clip: bool = False  # clipped to the layer below: it shows only where that layer does (a clipping mask)
    effects: list[Effect] = field(default_factory=list)  # applied in order, after the layer is drawn
    effects_on: bool = True  # the whole stack on or off, keeping each effect's own eye
    effect_scale: float = 1.0  # times each effect's size: what keeps it beside the art when the canvas is reframed
    group: str = ""  # the id of the group it is in; empty: none


IMAGE_KINDS = ("image", "pixels")


def is_pixels(layer) -> bool:
    """A pixel layer: the brush, fill and Delete change its own pixels."""
    return isinstance(layer, ImageLayer) and layer.kind == "pixels"


FILL_STYLES = ("solid", "linear", "radial")


@dataclass(kw_only=True)
class FillLayer:
    """One colour, or a gradient. Colours are "#rrggbb" or "#rrggbbaa".

    A gradient lives in the layer's own space, so moving, turning and scaling the layer places it:
    linear runs left to right across the canvas, radial from the layer's centre out to the canvas's
    top and bottom edges."""

    id: str
    name: str
    fill: str = "solid"  # one of FILL_STYLES
    color: str = "#808080"  # the solid colour
    stops: list[tuple[float, str]] = field(default_factory=lambda: [(0.0, "#000000"), (1.0, "#ffffff")])  # the gradient
    kind: str = "fill"
    visible: bool = True
    opacity: float = 1.0
    blend: str = "normal"
    transform: Transform = field(default_factory=Transform)
    mask: Mask | None = None
    target: bool = False  # part of the training target, not of the picture
    clip: bool = False  # clipped to the layer below: it shows only where that layer does (a clipping mask)
    effects: list[Effect] = field(default_factory=list)  # applied in order, after the layer is drawn
    effects_on: bool = True  # the whole stack on or off, keeping each effect's own eye
    effect_scale: float = 1.0  # times each effect's size: what keeps it beside the art when the canvas is reframed
    group: str = ""  # the id of the group it is in; empty: none


TEXT_ALIGNS = ("left", "center", "right", "justify")
TEXT_SCRIPTS = ("none", "sub", "super")
STROKE_POSITIONS = ("outside", "center", "inside")


@dataclass(kw_only=True)
class TextLayer:
    """Type, drawn from a font at whatever resolution the layer is rendered at.

    Point text (`box` None) starts on its first baseline at the layer's origin; paragraph text
    wraps inside `box`, [width, height] in canvas pixels, whose top-left corner is the origin.
    Sizes are in points at the canvas's dpi (`size`, `leading`, `baseline`), the stroke in canvas
    pixels, tracking in thousandths of an em. One style covers the whole layer."""

    id: str
    name: str
    text: str = ""
    font: str = "Arial"  # family, as the font names it
    style: str = "Regular"  # the face within the family, as the font names it
    size: float = 48.0
    leading: float | None = None  # None: auto, 120% of the size
    tracking: float = 0.0
    kerning: bool = True  # the font's own pair kerning
    align: str = "left"  # one of TEXT_ALIGNS; justify only changes paragraph text
    color: str = "#000000"
    stroke_color: str = "#ffffff"
    stroke_width: float = 0.0
    stroke_position: str = "outside"  # one of STROKE_POSITIONS
    hscale: float = 1.0
    vscale: float = 1.0
    baseline: float = 0.0  # shift up, points
    caps: bool = False
    bold: bool = False  # forced: the letters are thickened, whatever face they come from
    italic: bool = False  # forced: the letters are slanted 12 degrees
    underline: bool = False
    script: str = "none"  # one of TEXT_SCRIPTS: smaller and shifted off the baseline
    box: list[float] | None = None
    named: bool = False  # renamed by hand: the name no longer follows the text
    kind: str = "text"
    visible: bool = True
    opacity: float = 1.0
    blend: str = "normal"
    transform: Transform = field(default_factory=Transform)
    mask: Mask | None = None
    target: bool = False  # part of the training target, not of the picture
    clip: bool = False  # clipped to the layer below: it shows only where that layer does (a clipping mask)
    effects: list[Effect] = field(default_factory=list)  # applied in order, after the layer is drawn
    effects_on: bool = True  # the whole stack on or off, keeping each effect's own eye
    effect_scale: float = 1.0  # times each effect's size: what keeps it beside the art when the canvas is reframed
    group: str = ""  # the id of the group it is in; empty: none


@dataclass(kw_only=True)
class GroupLayer:
    """A group of layers. Its members lie directly below it in the document's list, in one unbroken
    run, each naming the group in `group`; groups may lie in groups (document/groups.py).

    Moving, turning or scaling a group changes its members, and its image mask when that is linked.
    `transform` follows along, and is only where its effects see it: their points, angles and sizes are
    placed by it, as by any layer's. It moves nothing the group holds, nor its mask."""

    id: str
    name: str
    folded: bool = False  # in the Layers panel; saved, but not part of any undo step
    kind: str = "group"
    visible: bool = True
    opacity: float = 1.0
    blend: str = PASS_THROUGH
    transform: Transform = field(default_factory=Transform)
    mask: Mask | None = None
    target: bool = False  # part of the training target, with every layer in it
    clip: bool = False  # clipped to the layer below: it shows only where that layer does (a clipping mask)
    effects: list[Effect] = field(default_factory=list)  # applied in order, to the group's finished picture
    effects_on: bool = True  # the whole stack on or off, keeping each effect's own eye
    effect_scale: float = 1.0  # times each effect's size: what keeps it beside the art when the canvas is reframed
    group: str = ""  # the id of the group it is in; empty: none


Layer = CPPNLayer | ImageLayer | FillLayer | TextLayer | GroupLayer


@dataclass
class Document:
    canvas: Canvas
    layers: list[Layer] = field(default_factory=list)
    # the marquee's selection (paint/selection.py's form), kept here so that changing it is an undo step
    selection: dict | None = None
