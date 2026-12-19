# CPPN Maker — Engine Core (Phases 0–1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A headless Python engine that builds a layered CPPN document, renders any region of it, composites layers, saves/loads a `.cppn` project, and exports print-size images by tiles from a command line.

**Architecture:** One PyTorch network implementation evaluated over "regions" (a document-space rectangle plus a pixel size). Preview, tiles and export are all regions, so they agree by construction. Layers are rendered to straight-alpha RGBA and blended by a PyTorch compositor. No UI and no training in this plan.

**Tech Stack:** Python 3.12, PyTorch 2.8.0 + CUDA 12.9, NumPy, Pillow, tifffile, safetensors, pytest.

**Spec:** `docs/superpowers/specs/2026-12-13-cppn-maker-design.md`

**Later plans (not here):** Phase 2 app shell (server, window, WebGL canvas), Phase 3 document editing (undo/redo, masks UI, autosave), Phase 4 training, Phase 5 extras. Snapshots and training setups are added to the project file in Phase 4.

## Global Constraints

- Windows 10, RTX 3080 Laptop GPU, 8 GB VRAM. Everything must also run on CPU (tests do).
- Python 3.12 via `py -3.12`; project venv at `.venv`; run tools as `.venv\Scripts\python -m ...`.
- `torch==2.8.0` from `https://download.pytorch.org/whl/cu129`.
- float32 everywhere for network evaluation and compositing. No autocast, no half precision.
- Exactly one network implementation (`cppn_maker.net.cppn`). Nothing else evaluates networks.
- Pixels are sampled at pixel centres. Row 0 is y = -1 (top). Document space: y ∈ [-1, 1], x ∈ [-aspect, aspect], aspect = width_px / height_px.
- Colours are sRGB-encoded floats in [0, 1]; alpha is straight (not premultiplied) unless a step says otherwise. Blending is on sRGB-encoded values.
- Render-consistency tolerance: max abs difference ≤ 1e-4.
- Source layout: package in `src/cppn_maker/`, tests in `tests/`, mirrored names.
- Commits: local only, never pushed. One commit per task. Every commit message ends with the line `Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>`.
- Tests use small networks (widths like `[32, 16, 8]`) and small canvases so the suite runs in seconds on CPU.

## Review Focus

Failure modes the spec implies but does not spell out; each has a test in the task named.

1. **Imported images that are not 8-bit RGB** (greyscale, palette, CMYK, 16-bit, with alpha, EXIF-rotated): they load as correct RGBA; a mask asking for alpha from an image without alpha falls back to luminance. → Task 5, Task 6.
2. **Export sizes that are not multiples of the tile size, with supersampling:** output is exactly W × H with no seams or dark edge pixels. → Task 11.
3. **Export or save interrupted** (cancel, exception, disk error): no partial file at the target path, and an existing project file is left intact. → Task 9, Task 11.
4. **Degenerate documents and settings** (no layers, all layers hidden or fully transparent, no inputs enabled, empty widths, scale ≤ 0): validation gives a clear error where the setting is invalid; empty or transparent documents render as transparent with no NaN. → Task 2, Task 8.
5. **GPU out of memory mid-render** (large tile, wide network, other apps using VRAM): the render retries with smaller chunks instead of failing. → Task 6.

---

## File Structure

```
pyproject.toml
.gitignore
README.md
src/cppn_maker/
  __init__.py
  device.py              get_device(), DTYPE
  factory.py             new_cppn_layer(), new_image_layer(), random_document()
  cli.py                 argparse entry point: new, info, export, bench
  document/
    __init__.py
    model.py             dataclasses for the document; BLEND_MODE_NAMES
    serialize.py         JSON <-> Document, schema version, validate()
  net/
    __init__.py
    coords.py            Region, grids, tiles, layer-space transform
    cppn.py              CPPNNet, build_network, NetRegistry, seeded_z
    presets.py           PRESETS
  assets/
    __init__.py
    store.py             AssetStore, decode_image
    sample.py            image_extent, sample_image
  render/
    __init__.py
    layer.py             RenderContext, build_inputs, to_rgba, render_layer, render_mask
    bench.py             cost model, calibration, measurement
    progressive.py       plan_passes, render_progressive
  composite/
    __init__.py
    blend.py             BLEND_FUNCS, lum
    adjust.py            apply_adjust
    compositor.py        layer_rgba, composite_region, flatten
  project/
    __init__.py
    file.py              save_project, load_project
  export/
    __init__.py
    options.py           ExportOptions, sizes, limits, errors
    writer.py            TIFF and PNG writers
    export.py            export_document, export_layers
tests/
  conftest.py            device fixture, small-document helpers
  test_*.py              one per module
```

---

### Task 1: Scaffold

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `README.md`, `src/cppn_maker/__init__.py`, `src/cppn_maker/device.py`, `tests/conftest.py`, `tests/test_device.py`

**Interfaces:**
- Produces: `cppn_maker.device.get_device() -> torch.device` (cuda when available, else cpu); `cppn_maker.device.DTYPE = torch.float32`; pytest fixture `device`.

- [ ] **Step 1: Initialise the repo and environment**

```powershell
git init
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu129
```

- [ ] **Step 2: Write `pyproject.toml`, `.gitignore`, `README.md`**

`pyproject.toml`: name `cppn-maker`, version `0.1.0`, `requires-python = ">=3.12"`, build backend `hatchling` with `packages = ["src/cppn_maker"]`, dependencies `numpy>=2.0`, `pillow>=11`, `tifffile>=2025.1`, `safetensors>=0.5` (torch is installed separately because of its index), optional `dev = ["pytest>=8"]`, pytest `testpaths = ["tests"]` and a registered `slow` marker.
`.gitignore`: `.venv/`, `__pycache__/`, `*.egg-info/`, `.pytest_cache/`, `/out/`, `node_modules/`, `dist/`, `*.part`, `*.tmp`.
`README.md`: the four setup commands above plus `pip install -e ".[dev]"`, and `python -m pytest`.

- [ ] **Step 3: Write the failing test** (`tests/test_device.py`)

```python
import torch
from cppn_maker.device import DTYPE, get_device

def test_device_and_dtype():
    dev = get_device()
    assert dev.type == ("cuda" if torch.cuda.is_available() else "cpu")
    assert DTYPE == torch.float32
```

`tests/conftest.py` defines `@pytest.fixture(scope="session") def device(): return get_device()`.

- [ ] **Step 4: Install and run to see it fail**

Run: `.venv\Scripts\python -m pip install -e ".[dev]"` then `.venv\Scripts\python -m pytest tests/test_device.py -v`
Expected: FAIL, `ModuleNotFoundError: cppn_maker.device`.

- [ ] **Step 5: Implement `device.py`; run again**

Expected: PASS. Also run `.venv\Scripts\python -c "import torch; print(torch.cuda.is_available())"` and expect `True` on this machine.

- [ ] **Step 6: Commit** — `chore: scaffold engine package` (include the existing `docs/` folder).

---

### Task 2: Document model, serialisation, validation

**Files:**
- Create: `src/cppn_maker/document/__init__.py`, `model.py`, `serialize.py`
- Test: `tests/test_document.py`

**Interfaces:**
- Produces (all `@dataclass`, in `model.py`):

```python
BLEND_MODE_NAMES = ("normal","multiply","screen","overlay","soft_light","hard_light","add",
    "subtract","difference","darken","lighten","color_dodge","color_burn",
    "hue","saturation","color","luminosity")

class Canvas:      width_px: int; height_px: int; dpi: float = 300.0; background: str | None = None  # "#rrggbb" or None (transparent)
class Transform:   tx: float = 0.0; ty: float = 0.0; rotation: float = 0.0; scale: float = 1.0   # rotation in radians
class ColorAdjust: exposure: float = 0.0; contrast: float = 0.0; saturation: float = 0.0; hue: float = 0.0; invert: bool = False
class Mask:        asset: str; transform: Transform; invert: bool = False; linked: bool = False; channel: str = "alpha"  # "alpha" | "luma"
class WarpSpec:    source: str; fn: str; frequency: float = 1.0      # source "x"|"y"|"r"; fn "abs"|"sin"|"cos"
class ImageInputSpec: asset: str; gain: float = 1.0
class NetworkSpec:
    widths: list[int] = [512, 128, 64, 32, 16, 16, 3]
    activation: str = "tanh"            # "tanh" | "sine"
    first_omega0: float = 30.0; hidden_omega0: float = 30.0
    fourier: bool = False; fourier_dim: int = 128; fourier_scale: float = 3.0
    use_x: bool = True; use_y: bool = True; use_r: bool = True
    warps: list[WarpSpec] = []; image_inputs: list[ImageInputSpec] = []
    coord_scale: float = 2.0
    z_dim: int = 16; z_scale: float = 1.0
    output: str = "rgb"                 # "rgb" | "mono" | "hsv" | "rgba"
    gradient: list[tuple[float, str]] = [(0.0, "#000000"), (1.0, "#ffffff")]   # for "mono"
    seed: int = 0
class CPPNLayer:   id: str; name: str; net: NetworkSpec; z: list[float]; kind: str = "cppn"
                   visible: bool = True; opacity: float = 1.0; blend: str = "normal"
                   transform: Transform; mask: Mask | None = None; adjust: ColorAdjust
class ImageLayer:  same common fields; asset: str; kind: str = "image"
class Document:    canvas: Canvas; layers: list[CPPNLayer | ImageLayer]    # index 0 is the bottom layer
def new_id() -> str        # 12 hex chars
```

- Produces (in `serialize.py`):

```python
SCHEMA_VERSION = 1
class DocumentError(ValueError)
class ProjectVersionError(DocumentError)
def doc_to_json(doc: Document) -> str             # top-level key "schema": 1
def doc_from_json(text: str) -> Document          # raises ProjectVersionError when schema > SCHEMA_VERSION
def validate(doc: Document) -> None               # raises DocumentError naming the layer and field
def referenced_assets(doc: Document) -> set[str]  # image layers, masks, image inputs
```

`validate` rejects: canvas side < 1; `widths` empty or any width < 1; no inputs at all (`use_x`, `use_y`, `use_r` all false and no warps and no image inputs); `z_dim < 1`; `len(z) != z_dim`; `transform.scale <= 0` (layer or mask); `coord_scale <= 0`; opacity outside [0, 1]; blend not in `BLEND_MODE_NAMES`; unknown `activation`, `output`, warp `source`/`fn` or mask `channel`; `fourier=True` with `activation="sine"`; gradient with fewer than 2 stops; duplicate layer ids.

- [ ] **Step 1: Write the failing tests**

```python
def test_json_roundtrip_is_lossless():
    doc = _doc_with_cppn_and_image_and_mask()          # helper in this test file
    assert doc_from_json(doc_to_json(doc)) == doc

def test_schema_newer_than_supported_is_rejected():
    text = doc_to_json(_doc()).replace('"schema": 1', '"schema": 99')
    with pytest.raises(ProjectVersionError): doc_from_json(text)

@pytest.mark.parametrize("mutate, word", [
    (lambda d: setattr(d.layers[0].net, "widths", []), "widths"),
    (lambda d: [setattr(d.layers[0].net, k, False) for k in ("use_x","use_y","use_r")], "inputs"),
    (lambda d: setattr(d.layers[0].transform, "scale", 0.0), "scale"),
    (lambda d: setattr(d.layers[0], "opacity", 1.5), "opacity"),
    (lambda d: setattr(d.layers[0], "blend", "sparkle"), "blend"),
    (lambda d: setattr(d.layers[0], "z", [0.0]), "z"),
    (lambda d: setattr(d.canvas, "width_px", 0), "canvas"),
])
def test_validate_rejects(mutate, word):
    doc = _doc(); mutate(doc)
    with pytest.raises(DocumentError, match=word): validate(doc)

def test_validate_accepts_empty_document():
    validate(Document(canvas=Canvas(100, 50), layers=[]))

def test_referenced_assets_covers_layers_masks_and_inputs(): ...   # asserts the exact set of three ids
```

- [ ] **Step 2: Run** `.venv\Scripts\python -m pytest tests/test_document.py -v` — expect FAIL (import error).
- [ ] **Step 3: Implement `model.py` and `serialize.py`.** Serialise with `dataclasses.asdict`; rebuild layers by their `kind` field; gradient stops serialise as two-element lists and are restored as tuples, so a round trip compares equal. Each `DocumentError` message names the offending field with the word the parametrised test matches (`widths`, `inputs`, `scale`, `opacity`, `blend`, `z`, `canvas`).
- [ ] **Step 4: Run again** — expect PASS.
- [ ] **Step 5: Commit** — `feat: document model with JSON and validation`.

---

### Task 3: Coordinates and regions

**Files:**
- Create: `src/cppn_maker/net/__init__.py`, `src/cppn_maker/net/coords.py`
- Test: `tests/test_coords.py`

**Interfaces:**
- Consumes: `Canvas`, `Transform`.
- Produces:

```python
@dataclass(frozen=True)
class Region: x0: float; y0: float; x1: float; y1: float; width: int; height: int
def canvas_region(canvas: Canvas, width: int | None = None, height: int | None = None) -> Region
def subregion(region: Region, px0: int, py0: int, w: int, h: int) -> Region       # pixel-aligned window of region
def iter_tiles(region: Region, tile: int) -> Iterator[tuple[int, int, Region]]    # (px0, py0, sub), row-major; edge tiles are smaller
def region_grid(region: Region, device) -> torch.Tensor                            # (H, W, 2) float32; [..., 0] = x, [..., 1] = y
def to_layer_space(xy: torch.Tensor, t: Transform) -> torch.Tensor                 # R(-rotation) @ ((xy - (tx, ty)) / scale)
def pixel_size(region: Region) -> float                                            # (x1 - x0) / width
```

`region_grid` computes positions in float64 (`x0 + (i + 0.5) * (x1 - x0) / width`) and casts to float32 last, so a pixel's coordinate does not depend on which region contains it.

- [ ] **Step 1: Write the failing tests**

```python
def test_canvas_region_uses_aspect():
    r = canvas_region(Canvas(200, 100))
    assert (r.x0, r.x1, r.y0, r.y1, r.width, r.height) == (-2.0, 2.0, -1.0, 1.0, 200, 100)

def test_grid_samples_pixel_centres(device):
    g = region_grid(canvas_region(Canvas(200, 100)), device)
    assert g.shape == (100, 200, 2) and g.dtype == torch.float32
    assert g[0, 0].tolist() == pytest.approx([-1.99, -0.99])

def test_tiles_reassemble_to_the_full_grid(device):
    region = canvas_region(Canvas(300, 200)); full = region_grid(region, device)
    out = torch.zeros_like(full)
    for px0, py0, sub in iter_tiles(region, 64):
        out[py0:py0 + sub.height, px0:px0 + sub.width] = region_grid(sub, device)
    assert (out - full).abs().max() <= 1e-6

def test_tiles_cover_exactly_once():   # 300x200 at tile 64 -> 5 x 4 tiles, widths sum to 300, heights to 200

def test_to_layer_space():
    xy = torch.tensor([[1.0, 2.0]])
    out = to_layer_space(xy, Transform(tx=1.0, ty=0.0, rotation=math.pi / 2, scale=2.0))
    assert out[0].tolist() == pytest.approx([1.0, 0.0], abs=1e-6)
```

- [ ] **Step 2: Run** `pytest tests/test_coords.py -v` — expect FAIL.
- [ ] **Step 3: Implement `coords.py`.**
- [ ] **Step 4: Run again** — expect PASS.
- [ ] **Step 5: Commit** — `feat: regions, tiles and layer-space coordinates`.

---

### Task 4: The network

**Files:**
- Create: `src/cppn_maker/net/cppn.py`, `src/cppn_maker/net/presets.py`
- Test: `tests/test_cppn.py`

**Interfaces:**
- Consumes: `NetworkSpec`, `CPPNLayer`.
- Produces:

```python
def n_inputs(spec: NetworkSpec) -> int        # use_x + use_y + use_r + len(warps) + len(image_inputs)
def out_channels(spec: NetworkSpec) -> int    # rgb 3, hsv 3, mono 1, rgba 4
def seeded_z(seed: int, z_dim: int) -> list[float]     # randn from torch.Generator seeded with seed + 1
class CPPNNet(nn.Module):
    def __init__(self, spec: NetworkSpec): ...
    def forward(self, inputs: Tensor, z: Tensor) -> Tensor   # inputs (N, n_inputs), z (z_dim,) -> (N, out_channels) in (0, 1)
def build_network(spec: NetworkSpec, device) -> CPPNNet     # all init drawn on CPU from torch.Generator(spec.seed), then moved
def shape_signature(spec: NetworkSpec) -> tuple            # every field that changes parameter shapes or init, including seed
class NetRegistry:
    def __init__(self, device): ...
    def get(self, layer: CPPNLayer) -> CPPNNet              # builds on first use; rebuilds when shape_signature changed
    def state(self, layer_id: str) -> dict[str, Tensor]
    def load_state(self, layer: CPPNLayer, state: dict[str, Tensor]) -> None
    def drop(self, layer_id: str) -> None
PRESETS: dict[str, list[int]]    # in presets.py
```

**The maths (this is what keeps the notebooks' look; follow it exactly).** `w0..wn` are `spec.widths`, `C = out_channels(spec)`, `zs = z_scale * z`.

*tanh, no Fourier features:*

| Parameter | Shape | Init |
|---|---|---|
| `inp` | Linear(n_inputs → w0), no bias | weights U(-1, 1) |
| `zin` | Linear(z_dim → w0), no bias | weights U(-1/√z_dim, 1/√z_dim) |
| `hidden[i]` | Linear(w_i → w_{i+1}), bias | weights N(0, 1); bias U(-1/√w_i, 1/√w_i) |
| `readout` | Linear(w_n → C), no bias | weights N(0, 1) |

Forward: `U = inp(inputs) + zin(zs)`; for each hidden: `U = tanh(hidden[i](U))`; `out = sigmoid(readout(U))`. There is no activation between the input sum and the first hidden layer. A single-entry `widths` has no hidden layers.

*tanh with Fourier features* (`P = fourier_dim`, `s = fourier_scale`): `proj` = Linear(n_inputs → P) with weights and bias N(0, s); `amp`, `freq` of shape (2, P) ~ N(0, s); `phase` (2, P) ~ N(0, 1); all trainable. `p = proj(inputs)`; `F = cat[amp[0]·cos(p·freq[0] + phase[0]), amp[1]·sin(p·freq[1] + phase[1])]`; then `inp` is Linear(2P → w0), no bias, weights U(-1/√(2P), 1/√(2P)); `U = inp(F) + zin(zs)` and continue as above.

*sine (SIREN):* input is `cat[inputs, zs expanded to N rows]`. `first` = Linear(n_inputs + z_dim → w0), weights and bias U(-1/fan_in, 1/fan_in), output `sin(first_omega0 · first(x))`. `hidden[i]` = Linear(w_i → w_{i+1}), weights and bias U(±√(6/w_i)/hidden_omega0), output `sin(hidden_omega0 · hidden[i](x))`. `readout` = Linear(w_n → C) with bias, PyTorch default init. `out = sigmoid(readout(x))`.

`PRESETS` (from the Dissertation sandbox notebook): `"default": [512,128,64,32,16,16,3]`, `"wide-narrow": [512,32,32,16]`, `"bottleneck": [512,16,512,32,16,3]`, `"soft": [512,64,64,3]`, `"deep": [128,64,32,16,16,5]`, `"zigzag": [256,128,64,16,64,16,3]`, `"tiny": [512,64,3]`, `"fourier": [256,128,64,3,64]`.

- [ ] **Step 1: Write the failing tests**

```python
SMALL = dict(widths=[32, 16, 8], z_dim=4)

def _run(spec, device, n=500):
    net = build_network(spec, device)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(n, n_inputs(spec), generator=g).to(device)
    z = torch.tensor(seeded_z(spec.seed, spec.z_dim), device=device)
    return net(x, z)

@pytest.mark.parametrize("output, c", [("rgb", 3), ("hsv", 3), ("mono", 1), ("rgba", 4)])
def test_output_shape_and_range(device, output, c):
    out = _run(NetworkSpec(**SMALL, output=output), device)
    assert out.shape == (500, c) and out.min() >= 0 and out.max() <= 1

def test_same_seed_same_image_different_seed_differs(device):
    a = _run(NetworkSpec(**SMALL, seed=7), device); b = _run(NetworkSpec(**SMALL, seed=7), device)
    c = _run(NetworkSpec(**SMALL, seed=8), device)
    assert torch.equal(a, b) and not torch.allclose(a, c)

def test_tanh_init_distributions():
    net = build_network(NetworkSpec(widths=[512, 128, 8], z_dim=16), "cpu")
    assert net.inp.weight.abs().max() <= 1.0 and net.inp.weight.std() == pytest.approx(1 / 3 ** 0.5, abs=0.05)
    assert net.zin.weight.abs().max() <= 0.25
    assert net.hidden[0].weight.std() == pytest.approx(1.0, abs=0.05)
    assert net.hidden[0].bias.abs().max() <= 1 / 512 ** 0.5
    assert net.readout.bias is None

def test_sine_init_bounds():
    spec = NetworkSpec(widths=[64, 64], z_dim=4, activation="sine")
    net = build_network(spec, "cpu")
    assert net.first.weight.abs().max() <= 1 / (n_inputs(spec) + 4)
    assert net.hidden[0].weight.abs().max() <= (6 / 64) ** 0.5 / 30.0

def test_fourier_path_runs_and_differs(device):
    a = _run(NetworkSpec(**SMALL), device); b = _run(NetworkSpec(**SMALL, fourier=True, fourier_dim=16), device)
    assert b.shape == a.shape and not torch.allclose(a, b)

def test_single_width_has_no_hidden_layers():
    assert len(build_network(NetworkSpec(widths=[16], z_dim=4), "cpu").hidden) == 0

def test_registry_builds_once_rebuilds_on_shape_change_and_restores_state(device): ...
    # same object returned twice; changing widths returns a new net; state() -> load_state() reproduces outputs exactly

@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs cuda")
def test_cpu_and_cuda_agree():
    spec = NetworkSpec(**SMALL)
    assert (_run(spec, "cpu") - _run(spec, "cuda").cpu()).abs().max() <= 1e-4
```

- [ ] **Step 2: Run** `pytest tests/test_cppn.py -v` — expect FAIL.
- [ ] **Step 3: Implement `cppn.py` and `presets.py`.**
- [ ] **Step 4: Run again** — expect PASS.
- [ ] **Step 5: Commit** — `feat: CPPN network with tanh, Fourier and sine variants`.

---

### Task 5: Assets and image sampling

**Files:**
- Create: `src/cppn_maker/assets/__init__.py`, `store.py`, `sample.py`
- Test: `tests/test_assets.py`

**Interfaces:**
- Produces:

```python
def decode_image(path: Path) -> tuple[np.ndarray, bool]    # (H, W, 4) uint8 or uint16 RGBA, had_alpha
class AssetStore:
    def __init__(self, root: Path): ...                    # a directory; files are <id>.<ext>
    def add_file(self, path: Path) -> str                  # id = first 16 hex chars of sha256 of the bytes; idempotent
    def add_bytes(self, data: bytes, ext: str) -> str
    def path(self, asset_id: str) -> Path                  # KeyError when unknown
    def ids(self) -> list[str]
    def size(self, asset_id: str) -> tuple[int, int]       # (width, height) at level 0
    def has_alpha(self, asset_id: str) -> bool
    def image(self, asset_id: str, level: int = 0) -> np.ndarray   # cached; level n is level 0 box-filtered down by 2**n
    def mean_grey(self, asset_id: str) -> float            # mean of RGB over level 0, in [0, 1]; cached
def image_extent(img_w: int, img_h: int, canvas_aspect: float) -> tuple[float, float]
    # half extents (hx, hy) of the image centred at the origin, contain-fitted inside [-aspect, aspect] x [-1, 1]
def sample_image(store: AssetStore, asset_id: str, xy: Tensor, canvas_aspect: float, px_size: float) -> Tensor
    # xy (h, w, 2) -> (h, w, 4) float32 in [0, 1] on xy.device; all four channels are 0 outside the extent
```

Decoding rules: apply EXIF orientation; `.tif`/`.tiff` are read with tifffile (keeps 16-bit), everything else with Pillow; L, LA, P, RGB, RGBA, CMYK and 16-bit greyscale all become RGBA; alpha is full when the file has none.

`sample_image`: texel size is `2·hy / img_h`; mip level = `clamp(floor(log2(px_size / texel_size)), 0, max_level)`. Find the bounding box of `xy` in that level's pixel coordinates, pad by 1, crop that window from the CPU array, move only the crop to the device as float, and sample it with `grid_sample` (bilinear, `align_corners=False`, `padding_mode="border"`). Then multiply all four channels by an inside-extent mask computed from `xy` (`|x| ≤ hx` and `|y| ≤ hy`). Border padding plus the analytic mask means pixels at the image's edge keep their full colour and alpha instead of fading into the zero padding. This keeps VRAM use proportional to the output, not the source image.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("mode", ["L", "LA", "P", "RGB", "RGBA", "CMYK"])
def test_decode_normalises_every_mode_to_rgba(tmp_path, mode):
    p = tmp_path / ("img.jpg" if mode == "CMYK" else "img.png")
    _mid_grey_image(mode, (6, 4)).save(p)   # helper: mid-grey in that mode; build "P" by converting an RGB image, not Image.new("P")
    arr, had_alpha = decode_image(p)
    assert arr.shape == (4, 6, 4) and had_alpha == (mode in ("LA", "RGBA"))
    assert abs(int(arr[0, 0, 0]) - 128) <= 3 and arr[0, 0, 3] == 255

def test_decode_keeps_16_bit_tiff(tmp_path):
    tifffile.imwrite(tmp_path / "g.tif", np.full((4, 6), 40000, np.uint16))
    arr, _ = decode_image(tmp_path / "g.tif")
    assert arr.dtype == np.uint16 and arr[0, 0, 0] == 40000 and arr[0, 0, 3] == 65535

def test_decode_applies_exif_orientation(tmp_path): ...     # 6x4 image saved with orientation 6 decodes as 4 wide, 6 tall

def test_add_file_is_content_addressed_and_idempotent(tmp_path): ...   # same bytes -> same 16-char id, one file on disk

def test_image_extent_contain_fit():
    assert image_extent(200, 100, 1.0) == pytest.approx((1.0, 0.5))    # wide image on a square canvas
    assert image_extent(100, 200, 2.0) == pytest.approx((0.5, 1.0))    # tall image on a wide canvas

def test_sample_returns_colours_inside_and_zero_outside(tmp_path, device):
    # left half red, right half blue, 64x64, canvas_aspect 1.0
    out = sample_image(store, aid, torch.tensor([[[-0.5, 0.0], [0.5, 0.0], [1.5, 0.0]]], device=device), 1.0, 0.01)
    assert out[0, 0].tolist() == pytest.approx([1, 0, 0, 1], abs=0.01)
    assert out[0, 1].tolist() == pytest.approx([0, 0, 1, 1], abs=0.01)
    assert out[0, 2].tolist() == [0, 0, 0, 0]

def test_edge_pixels_keep_full_colour_and_alpha(tmp_path, device):
    # same asset; a sample at (-0.99, 0.99), just inside the corner, is [1, 0, 0, 1] within 0.01

def test_minified_checkerboard_averages_to_grey(tmp_path, device):
    # 1024x1024 one-pixel checkerboard sampled on an 8x8 grid (px_size 0.25) -> every sample within 0.05 of 0.5
```

- [ ] **Step 2: Run** `pytest tests/test_assets.py -v` — expect FAIL.
- [ ] **Step 3: Implement `store.py` and `sample.py`.**
- [ ] **Step 4: Run again** — expect PASS.
- [ ] **Step 5: Commit** — `feat: asset store and bounded image sampling`.

---

### Task 6: Rendering a layer

**Files:**
- Create: `src/cppn_maker/render/__init__.py`, `src/cppn_maker/render/layer.py`, `src/cppn_maker/factory.py`
- Modify: `tests/conftest.py` (add a `ctx` fixture building a fresh `RenderContext` whose asset folder comes from `tmp_path_factory.mktemp("assets")`, so each test's own `tmp_path` stays empty)
- Test: `tests/test_render_layer.py`

**Interfaces:**
- Consumes: `Region`, `region_grid`, `to_layer_space`, `pixel_size`, `NetRegistry`, `n_inputs`, `AssetStore`, `sample_image`.
- Produces:

```python
@dataclass
class RenderContext: device: torch.device; assets: AssetStore; nets: NetRegistry; chunk_px: int = 262144
class RenderCancelled(Exception)
MIN_CHUNK_PX = 4096
def build_inputs(spec: NetworkSpec, lxy: Tensor, ctx: RenderContext, canvas_aspect: float, px_size: float) -> Tensor
    # lxy (N, 2) layer-space coords -> (N, n_inputs)
def to_rgba(raw: Tensor, spec: NetworkSpec) -> Tensor                   # (N, C) -> (N, 4)
def render_layer(layer, canvas: Canvas, region: Region, ctx: RenderContext, should_cancel=None) -> Tensor
    # (H, W, 4) straight alpha, before mask, opacity and colour adjustments
def render_mask(layer, canvas: Canvas, region: Region, ctx: RenderContext) -> Tensor | None   # (H, W) in [0, 1]; None when no mask
# factory.py
def new_cppn_layer(name: str, seed: int, **spec_fields) -> CPPNLayer    # z = seeded_z(seed, z_dim)
def new_image_layer(name: str, asset: str) -> ImageLayer
def random_document(width: int, height: int, n_layers: int, seed: int, dpi: float = 300.0, preset: str = "default") -> Document
    # layer i is named "Layer {i}" and has seed + i; layer 0 is "normal" at opacity 1.0; the others are "screen" at 0.6
```

`build_inputs`: `p = coord_scale · lxy`, `x = p[:, 0]`, `y = p[:, 1]`, `r = √(x² + y²)`. Column order: x, y, r (each only if enabled), then warps in list order (`abs` → `|src|`; `sin`/`cos` → `fn(frequency · src)`), then image inputs in list order. An image input is `gain · (mean of RGB sampled at lxy − store.mean_grey(asset))` inside the image extent and exactly 0 outside it.

`to_rgba`: `rgb` → alpha 1; `rgba` → fourth channel is alpha; `hsv` → standard HSV→RGB with all three in [0, 1], alpha 1; `mono` → piecewise-linear interpolation through `spec.gradient` stops in sRGB, alpha 1.

`render_layer` for a CPPN layer: grid → `to_layer_space` → evaluate in chunks of `ctx.chunk_px` under `torch.inference_mode()`. Between chunks call `should_cancel()` and raise `RenderCancelled` if it returns true. On `torch.OutOfMemoryError`: `torch.cuda.empty_cache()`, halve the chunk size and retry that chunk; re-raise once the chunk would drop below `MIN_CHUNK_PX`. For an image layer: `sample_image` at layer-space coords. In both, `px_size = pixel_size(region) / layer.transform.scale`.

`render_mask`: sample the mask asset at `to_layer_space(coords, mask.transform)`, where `coords` is the layer-space grid when `mask.linked` else the document grid. Value: `channel == "alpha"` → the alpha channel if `store.has_alpha(asset)` else mean of RGB; `channel == "luma"` → mean of RGB × alpha. Outside the extent the value is 0. `invert` applies last.

- [ ] **Step 1: Write the failing tests**

```python
def _layer(**kw): return new_cppn_layer("a", seed=3, widths=[32, 16, 8], z_dim=4, **kw)
CANVAS = Canvas(300, 200)

def test_tiled_equals_untiled(ctx):
    region = canvas_region(CANVAS); full = render_layer(_layer(), CANVAS, region, ctx)
    out = torch.zeros_like(full)
    for px0, py0, sub in iter_tiles(region, 64):
        out[py0:py0 + sub.height, px0:px0 + sub.width] = render_layer(_layer(), CANVAS, sub, ctx)
    assert (out - full).abs().max() <= 1e-4

def test_pixel_value_does_not_depend_on_region(ctx):
    region = canvas_region(CANVAS); full = render_layer(_layer(), CANVAS, region, ctx)
    part = render_layer(_layer(), CANVAS, subregion(region, 37, 20, 64, 64), ctx)
    assert (part - full[20:84, 37:101]).abs().max() <= 1e-4

def test_translation_moves_the_pattern(ctx):
    region = canvas_region(CANVAS); moved = _layer(); moved.transform.tx = 0.5
    shifted = Region(region.x0 - 0.5, region.y0, region.x1 - 0.5, region.y1, region.width, region.height)
    assert (render_layer(moved, CANVAS, region, ctx) - render_layer(_layer(), CANVAS, shifted, ctx)).abs().max() <= 1e-4

def test_output_modes(ctx):
    region = canvas_region(CANVAS, 30, 20)
    assert (render_layer(_layer(output="rgb"), CANVAS, region, ctx)[..., 3] == 1).all()
    assert render_layer(_layer(output="rgba"), CANVAS, region, ctx)[..., 3].std() > 0
    red = render_layer(_layer(output="mono", gradient=[(0.0, "#000000"), (1.0, "#ff0000")]), CANVAS, region, ctx)
    assert red[..., 1:3].abs().max() == 0 and red[..., 0].max() > 0

def test_hsv_primary_colours():     # to_rgba on rows (0,1,1), (1/3,1,1), (2/3,1,1) gives red, green, blue

def test_oom_halves_the_chunk_and_succeeds(ctx, monkeypatch):
    # patch CPPNNet.forward to raise torch.OutOfMemoryError when inputs.shape[0] > 10000; ctx.chunk_px = 40000
    # render a 300x200 region: result equals the unpatched render within 1e-4

def test_oom_below_minimum_chunk_is_raised(ctx, monkeypatch): ...   # forward always raises -> torch.OutOfMemoryError propagates

def test_cancel_raises(ctx):
    ctx.chunk_px = 4096
    with pytest.raises(RenderCancelled): render_layer(_layer(), CANVAS, canvas_region(CANVAS), ctx, should_cancel=lambda: True)

def test_image_layer_and_mask(ctx, tmp_path):
    # asset: 64x64, left half red, right half blue; canvas 100x100
    # image layer renders red at the left-centre pixel, blue at the right-centre pixel
    # mask from an opaque greyscale PNG (left black, right white), channel="alpha" (no alpha in file) -> falls back to luminance: 0 left, 1 right
    # invert=True swaps them
    # unlinked mask does not move when layer.transform.tx changes; linked mask moves with it

def test_image_input_changes_the_output_only_inside_the_image(ctx, tmp_path): ...
    # a 2:1 non-uniform image on a square canvas, as an image input with gain 1.0, compared with the same layer at gain 0.0
    # (same network shape, so same weights): rows above and below the image extent are equal within 1e-6; rows inside differ

def test_random_document_validates(): validate(random_document(300, 200, 3, seed=1))
```

- [ ] **Step 2: Run** `pytest tests/test_render_layer.py -v` — expect FAIL.
- [ ] **Step 3: Implement `layer.py` and `factory.py`; add the `ctx` fixture.**
- [ ] **Step 4: Run again** — expect PASS.
- [ ] **Step 5: Commit** — `feat: region rendering for CPPN and image layers`.

---

### Task 7: Blend modes and colour adjustments

**Files:**
- Create: `src/cppn_maker/composite/__init__.py`, `blend.py`, `adjust.py`
- Test: `tests/test_blend.py`, `tests/test_adjust.py`

**Interfaces:**
- Consumes: `BLEND_MODE_NAMES`, `ColorAdjust`.
- Produces:

```python
def lum(c: Tensor) -> Tensor                                   # 0.3 R + 0.59 G + 0.11 B, keeps last dim
BLEND_FUNCS: dict[str, Callable[[Tensor, Tensor], Tensor]]     # (cb, cs) -> B(cb, cs); tensors (..., 3) in [0, 1]
def apply_adjust(rgb: Tensor, adj: ColorAdjust) -> Tensor      # (..., 3) -> (..., 3), clamped to [0, 1]
```

Blend formulas are those of the W3C *Compositing and Blending Level 1* specification, section 10 (separable modes and the non-separable `hue`, `saturation`, `color`, `luminosity` with its `Lum`, `Sat`, `ClipColor`, `SetLum`, `SetSat` helpers). Two modes are not in that spec: `add` = `min(1, cb + cs)`, `subtract` = `max(0, cb − cs)`. Guard divisions (`color_dodge` when `cs = 1`, `color_burn` when `cs = 0`) as the spec states.

`apply_adjust` applies, in this order, and returns the input unchanged when every field is at its default:

1. invert: `c = 1 − c`
2. exposure `e` (stops): `c = c · 2^e`
3. contrast `k` ∈ [−1, 1]: `c = (c − 0.5)(1 + k) + 0.5`
4. saturation `s` ∈ [−1, 1]: `c = lum(c) + (c − lum(c))(1 + s)`
5. hue `h` (degrees): rotate the RGB vector by `h` about the axis (1, 1, 1)/√3 (Rodrigues' formula)
6. clamp to [0, 1]

This list is the written spec the WebGL compositor will also follow in Phase 2.

- [ ] **Step 1: Write the failing tests**

```python
def _b(mode, cb, cs): return BLEND_FUNCS[mode](torch.full((1, 3), cb), torch.full((1, 3), cs))[0, 0].item()

def test_every_named_mode_is_implemented(): assert set(BLEND_FUNCS) == set(BLEND_MODE_NAMES)

@pytest.mark.parametrize("mode, cb, cs, expected", [
    ("normal", 0.2, 0.7, 0.7), ("multiply", 0.5, 0.5, 0.25), ("screen", 0.5, 0.5, 0.75),
    ("overlay", 0.25, 0.5, 0.25), ("hard_light", 0.25, 0.75, 0.625), ("soft_light", 0.5, 0.5, 0.5),
    ("add", 0.7, 0.6, 1.0), ("subtract", 0.7, 0.2, 0.5), ("difference", 0.2, 0.7, 0.5),
    ("darken", 0.2, 0.7, 0.2), ("lighten", 0.2, 0.7, 0.7),
    ("color_dodge", 0.5, 0.5, 1.0), ("color_dodge", 0.0, 1.0, 0.0), ("color_dodge", 0.5, 1.0, 1.0),
    ("color_burn", 0.5, 0.5, 0.0), ("color_burn", 1.0, 0.0, 1.0), ("color_burn", 0.5, 0.0, 0.0),
])
def test_separable_modes(mode, cb, cs, expected): assert _b(mode, cb, cs) == pytest.approx(expected, abs=1e-6)

def test_luminosity_takes_lum_from_source_and_colour_from_backdrop():
    cb = torch.tensor([[0.6, 0.3, 0.2]]); cs = torch.tensor([[0.4, 0.4, 0.4]])
    out = BLEND_FUNCS["luminosity"](cb, cs)
    assert lum(out).item() == pytest.approx(lum(cs).item(), abs=1e-5)
    assert out[0, 0] > out[0, 1] > out[0, 2]

def test_color_is_the_mirror_of_luminosity():    # color(cb, cs) == luminosity(cs, cb)
def test_no_mode_produces_nan_or_out_of_range(): # random cb, cs in [0,1] including exact 0 and 1, all 17 modes

# test_adjust.py
def test_defaults_are_identity():      # apply_adjust(x, ColorAdjust()) equals x exactly
def test_exposure():   assert apply_adjust(torch.full((1, 3), 0.25), ColorAdjust(exposure=1.0))[0, 0].item() == pytest.approx(0.5)
def test_contrast():   assert apply_adjust(torch.full((1, 3), 0.75), ColorAdjust(contrast=1.0))[0, 0].item() == pytest.approx(1.0)
def test_saturation_minus_one_is_grey():   # all three channels equal lum(input)
def test_hue_120_turns_red_into_green():   # (1,0,0) -> approx (0,1,0), abs 1e-5
def test_invert():                         # 0.2 -> 0.8
def test_result_is_clamped():              # exposure=3 on 0.9 -> 1.0
```

- [ ] **Step 2: Run** `pytest tests/test_blend.py tests/test_adjust.py -v` — expect FAIL.
- [ ] **Step 3: Implement `blend.py` and `adjust.py`.**
- [ ] **Step 4: Run again** — expect PASS.
- [ ] **Step 5: Commit** — `feat: blend modes and colour adjustments`.

---

### Task 8: The compositor

**Files:**
- Create: `src/cppn_maker/composite/compositor.py`
- Test: `tests/test_compositor.py`

**Interfaces:**
- Consumes: `render_layer`, `render_mask`, `BLEND_FUNCS`, `apply_adjust`.
- Produces:

```python
def layer_rgba(layer, canvas: Canvas, region: Region, ctx: RenderContext, bake_opacity: bool = True, should_cancel=None) -> Tensor
    # (H, W, 4): rgb after colour adjustments; alpha = layer alpha x mask (x opacity when bake_opacity)
def composite_region(doc: Document, region: Region, ctx: RenderContext, should_cancel=None) -> Tensor   # (H, W, 4) straight alpha
def flatten(rgba: Tensor, background: str | None) -> Tensor     # (H, W, 3) over the background colour; None means white
def parse_hex(colour: str) -> tuple[float, float, float]
```

Compositing, bottom layer first, starting from a fully transparent backdrop (`Cb`, `αb`); hidden layers are skipped. For a layer with colour `Cs`, alpha `αs` and blend function `B`:

```
Cm = (1 − αb)·Cs + αb·B(Cb, Cs)
αo = αs + αb·(1 − αs)
Co = (αs·Cm + (1 − αs)·αb·Cb) / αo        where αo > 0;  Co = 0 where αo = 0
```

- [ ] **Step 1: Write the failing tests**

```python
# helper: _flat(ctx, tmp_path, rgb, alpha=255) -> ImageLayer backed by a 4x4 asset of one colour, scaled to cover the canvas
CANVAS = Canvas(40, 40); REGION = canvas_region(CANVAS)

def test_single_opaque_layer_is_unchanged(ctx):
    layer = new_cppn_layer("a", 3, widths=[32, 16, 8], z_dim=4)
    out = composite_region(Document(CANVAS, [layer]), REGION, ctx)
    assert (out - render_layer(layer, CANVAS, REGION, ctx)).abs().max() <= 1e-6

def test_hidden_layers_are_skipped(ctx, tmp_path): ...     # top layer visible=False -> result equals bottom layer alone

def test_normal_at_half_opacity_mixes_evenly(ctx, tmp_path):
    top = _flat(ctx, tmp_path, (255, 255, 255)); top.opacity = 0.5
    out = composite_region(Document(CANVAS, [_flat(ctx, tmp_path, (0, 0, 0)), top]), REGION, ctx)
    assert out[20, 20].tolist() == pytest.approx([0.5, 0.5, 0.5, 1.0], abs=0.01)

def test_multiply_of_two_mid_greys(ctx, tmp_path):         # (128,128,128) multiply over (128,128,128) -> ~0.252, alpha 1
def test_order_matters(ctx, tmp_path):                      # red over blue != blue over red at full opacity
def test_blend_over_transparent_backdrop_shows_source(ctx, tmp_path):   # single "multiply" layer over nothing -> its own colour
def test_mask_scales_alpha(ctx, tmp_path):                  # mask of flat 50% grey -> alpha ~0.5 everywhere
def test_colour_adjust_is_applied_before_blending(ctx, tmp_path):       # invert on a black layer -> white result

def test_empty_and_fully_transparent_documents_are_clean(ctx, tmp_path):
    for doc in (Document(CANVAS, []), Document(CANVAS, [_flat(ctx, tmp_path, (255, 0, 0), alpha=0)])):
        out = composite_region(doc, REGION, ctx)
        assert not torch.isnan(out).any() and out.abs().max() == 0

def test_composite_tiled_equals_untiled(ctx):               # random_document(300, 200, 3, seed=1); tile 64; <= 1e-4
def test_flatten_over_white_and_colour():                   # alpha 0 -> background; alpha 1 -> source; None -> white
def test_layer_rgba_without_opacity_keeps_full_alpha(ctx, tmp_path):    # opacity 0.3, bake_opacity=False -> alpha 1
```

- [ ] **Step 2: Run** `pytest tests/test_compositor.py -v` — expect FAIL.
- [ ] **Step 3: Implement `compositor.py`.**
- [ ] **Step 4: Run again** — expect PASS.
- [ ] **Step 5: Commit** — `feat: PyTorch layer compositor`.

---

### Task 9: Project file

**Files:**
- Create: `src/cppn_maker/project/__init__.py`, `src/cppn_maker/project/file.py`
- Test: `tests/test_project_file.py`

**Interfaces:**
- Consumes: `doc_to_json`, `doc_from_json`, `validate`, `referenced_assets`, `NetRegistry`, `AssetStore`.
- Produces:

```python
class ProjectError(Exception)
def save_project(path: Path, doc: Document, nets: NetRegistry, assets: AssetStore, thumb: np.ndarray | None = None) -> None
def load_project(path: Path, device, workdir: Path) -> tuple[Document, NetRegistry, AssetStore]
```

The `.cppn` file is a zip: `document.json` (deflated), `weights/<layer_id>.safetensors` for every CPPN layer (stored), `assets/<id>.<ext>` for referenced assets only (stored), `thumb.png` when given. Save validates first, writes to `<path>.tmp`, then `os.replace`s it over `path`; on any exception the temp file is deleted and an existing `path` is untouched. Load extracts assets into `workdir`, fills the registry with `load_state`, and raises `ProjectError` for a missing referenced asset or an unreadable zip. A CPPN layer with no weights entry is rebuilt from its seed. Weights are turned into bytes with `safetensors.torch.save(state)` and read back with `safetensors.torch.load(data)`.

- [ ] **Step 1: Write the failing tests**

```python
def test_save_load_render_is_identical(ctx, tmp_path, device):
    doc = random_document(120, 80, 2, seed=5, preset="tiny"); region = canvas_region(doc.canvas)
    with torch.no_grad():                                   # make the weights differ from their seed
        ctx.nets.get(doc.layers[0]).readout.weight.add_(0.5)
    before = composite_region(doc, region, ctx)
    save_project(tmp_path / "p.cppn", doc, ctx.nets, ctx.assets)
    doc2, nets2, assets2 = load_project(tmp_path / "p.cppn", device, tmp_path / "work")
    after = composite_region(doc2, region, RenderContext(device, assets2, nets2))
    assert doc2 == doc and (after - before).abs().max() <= 1e-6

def test_zip_layout_and_only_referenced_assets(ctx, tmp_path):
    # doc with one image layer; store also holds an unreferenced asset
    # names == {"document.json", "weights/<id>.safetensors" per CPPN layer, "assets/<used>.png"}

def test_failed_save_leaves_the_old_file_intact(ctx, tmp_path, monkeypatch):
    # save once; monkeypatch safetensors.torch.save to raise; second save raises;
    # file bytes are unchanged and no "p.cppn.tmp" remains

def test_invalid_document_is_not_saved(ctx, tmp_path):      # opacity 2.0 -> DocumentError, no file created
def test_newer_schema_is_rejected(tmp_path, device):        # ProjectVersionError
def test_missing_asset_is_reported(tmp_path, device):       # zip lacking the asset -> ProjectError naming the asset id
def test_not_a_zip_is_reported(tmp_path, device):           # ProjectError
def test_thumb_is_written_when_given(ctx, tmp_path):        # "thumb.png" in the zip and opens as an image
```

- [ ] **Step 2: Run** `pytest tests/test_project_file.py -v` — expect FAIL.
- [ ] **Step 3: Implement `file.py`.**
- [ ] **Step 4: Run again** — expect PASS.
- [ ] **Step 5: Commit** — `feat: .cppn project file save and load`.

---

### Task 10: Benchmark and progressive passes

**Files:**
- Create: `src/cppn_maker/render/bench.py`, `src/cppn_maker/render/progressive.py`
- Test: `tests/test_bench.py`, `tests/test_progressive.py`

**Interfaces:**
- Consumes: `build_network`, `n_inputs`, `out_channels`, `Region`, `render_layer`.
- Produces:

```python
# bench.py
BENCH_SHAPES = {"preset": [512, 128, 64, 32, 16, 16, 3], "wide": [512, 512, 512, 512], "small": [64, 64, 64]}
DEFAULT_MADS_PER_SEC = 2.0e11          # used until a calibration exists
def cost_units(spec: NetworkSpec) -> float      # multiply-adds per pixel: sum of in_features x out_features over every Linear
def measure_px_per_sec(spec: NetworkSpec, device, n_px: int = 262144, repeats: int = 3) -> float
    # one warm-up run, then the median of `repeats`; torch.cuda.synchronize() around timing on cuda
def bench_table(device, n_px: int = 262144) -> dict[str, float]      # BENCH_SHAPES name -> pixels per second
def mads_per_sec_from(table: dict[str, float]) -> float              # median over shapes of px_per_sec x cost_units
def app_home() -> Path                                               # $CPPN_MAKER_HOME, else ~/.cppn-maker
def save_calibration(home: Path, mads_per_sec: float) -> None        # home/bench.json
def load_calibration(home: Path) -> float | None
def px_per_sec(spec: NetworkSpec, mads_per_sec: float) -> float      # mads_per_sec / cost_units(spec)

# progressive.py
FIRST_PASS_BUDGET_S = 0.04
DOWNSCALE_FACTORS = (1, 2, 4, 8)
def plan_passes(region: Region, pixels_per_sec: float) -> list[Region]
def render_progressive(layer, canvas, region, ctx, pixels_per_sec: float, should_cancel=None) -> Iterator[Tensor]
```

`plan_passes`: pick the smallest factor `d` in `DOWNSCALE_FACTORS` for which `ceil(W/d) · ceil(H/d) / pixels_per_sec ≤ FIRST_PASS_BUDGET_S`; if none qualifies use 8. Return `[region]` when `d == 1`, otherwise `[region at ceil(W/d) × ceil(H/d), region]` (same document rectangle). `render_progressive` yields `render_layer` for each planned pass; an image layer gets a single full pass.

- [ ] **Step 1: Write the failing tests**

```python
def test_cost_units_counts_every_linear():
    spec = NetworkSpec(widths=[512, 128], z_dim=16)          # 3 inputs, rgb
    assert cost_units(spec) == 3 * 512 + 16 * 512 + 512 * 128 + 128 * 3

def test_cost_units_sine_and_fourier(): ...                  # exact sums for one sine spec and one Fourier spec
def test_measure_returns_a_positive_rate(device):
    assert measure_px_per_sec(NetworkSpec(widths=[32, 16], z_dim=4), device, n_px=4096, repeats=1) > 0
def test_calibration_roundtrip(tmp_path):
    assert load_calibration(tmp_path) is None
    save_calibration(tmp_path, 1.5e11); assert load_calibration(tmp_path) == 1.5e11
def test_app_home_honours_env(monkeypatch, tmp_path): ...

R = Region(-1, -1, 1, 1, 1600, 1000)
def test_fast_network_gets_one_full_pass():      assert plan_passes(R, 1e9) == [R]
def test_slow_network_gets_a_small_first_pass():
    first, last = plan_passes(R, 5e6)             # 200k px fit the budget -> factor 4
    assert (first.width, first.height) == (400, 250) and last == R
    assert (first.x0, first.x1, first.y0, first.y1) == (R.x0, R.x1, R.y0, R.y1)
def test_very_slow_network_is_capped_at_factor_8():
    first, _ = plan_passes(R, 1e3); assert (first.width, first.height) == (200, 125)
def test_render_progressive_yields_each_pass(ctx): ...       # shapes match plan_passes; last equals render_layer of the full region
```

- [ ] **Step 2: Run** `pytest tests/test_bench.py tests/test_progressive.py -v` — expect FAIL.
- [ ] **Step 3: Implement both modules.**
- [ ] **Step 4: Run again** — expect PASS.
- [ ] **Step 5: Commit** — `feat: render benchmark and budgeted progressive passes`.

---

### Task 11: Tiled export

**Files:**
- Create: `src/cppn_maker/export/__init__.py`, `options.py`, `writer.py`, `export.py`
- Test: `tests/test_export.py`

**Interfaces:**
- Consumes: `canvas_region`, `iter_tiles`, `composite_region`, `layer_rgba`, `flatten`.
- Produces:

```python
# options.py
TIFF_LIMIT_BYTES = 4 * 1024 ** 3
PNG_LIMIT_BYTES = 2 * 1024 ** 3
class ExportTooLargeError(ValueError)
class ExportCancelled(Exception)
@dataclass
class ExportOptions:
    width: int; height: int; dpi: float = 300.0
    format: str = "tiff16"        # "tiff16" | "png8" | "bigtiff16"
    supersample: int = 1          # 1 | 2 | 4
    alpha: bool = False
    tile: int = 1024              # multiple of 16
def size_from_print(width_in: float, height_in: float, dpi: float) -> tuple[int, int]     # rounded
def estimate_bytes(opts: ExportOptions) -> int                                            # width x height x channels x bytes per sample
def check(opts: ExportOptions, canvas: Canvas) -> None
# writer.py
def srgb_icc() -> bytes                                   # from PIL.ImageCms.createProfile("sRGB")
def write_tiff(path: Path, tiles: Iterator[np.ndarray], width: int, height: int, channels: int, tile: int, dpi: float, big: bool) -> None
def write_png(path: Path, image: np.ndarray, dpi: float) -> None
# export.py
def export_document(doc: Document, ctx: RenderContext, path: Path, opts: ExportOptions, progress=None, should_cancel=None) -> None
def export_layers(doc: Document, ctx: RenderContext, out_dir: Path, opts: ExportOptions, progress=None, should_cancel=None) -> list[Path]
```

`check` raises `ValueError` for an unknown format, a supersample not in (1, 2, 4), a tile not a positive multiple of 16, or an aspect ratio differing from the canvas's by more than 0.5 %; raises `ExportTooLargeError` when `tiff16` exceeds 95 % of `TIFF_LIMIT_BYTES` (message suggests `bigtiff16`, noting Photoshop cannot open it, or `png8`) or `png8` exceeds `PNG_LIMIT_BYTES`.

The written tile edge is `T = max(16, (opts.tile // s) // 16 * 16)` for supersample `s`, so a rendered tile never exceeds `opts.tile` pixels on a side. VRAM for network evaluation is bounded by `ctx.chunk_px` (with the out-of-memory back-off from Task 6), not by the tile size.

Per tile (from `iter_tiles(canvas_region(doc.canvas, W, H), T)`): render the tile's region at `w·s × h·s`; if `s > 1`, premultiply by alpha, average `s × s` blocks, un-premultiply (0 where alpha is 0). Without `alpha`, `flatten` onto `doc.canvas.background`. Quantise with `round(x · 65535)` (uint16) or `round(x · 255)` (uint8).

`write_tiff` uses `tifffile.TiffWriter(path, bigtiff=big)` and one `write(...)` call with the tile iterator, `shape=(height, width, channels)`, `dtype=uint16`, `tile=(tile, tile)`, `photometric="rgb"`, `compression="zlib"`, `resolution=(dpi, dpi)`, `resolutionunit="INCH"`, `iccprofile=srgb_icc()`, and `extrasamples=["unassalpha"]` when there are 4 channels. Edge tiles are zero-padded to the full tile size before being yielded. If tifffile reports that zlib compression needs the `imagecodecs` package, add `imagecodecs` to the project dependencies.

`png8` assembles the full uint8 array in RAM and writes it with Pillow (`dpi` and `icc_profile` set).

Both exports write to `<name>.part` and `os.replace` on success. On `should_cancel()` returning true (checked between tiles) or any exception, the `.part` file is removed; cancellation raises `ExportCancelled`. `progress(done_tiles, total_tiles)` is called after every tile.

`export_layers`: visible layers only, each as RGBA via `layer_rgba(..., bake_opacity=False)`, named `"{order:02d}_{slug}_{blend}_{opacity:03d}.{ext}"` (order 0 = bottom, opacity as a percentage, slug = lower-case name with non-alphanumerics replaced by `-`), plus `manifest.json`: a list of `{"file", "name", "blend", "opacity", "order"}` bottom to top.

- [ ] **Step 1: Write the failing tests**

```python
DOC = lambda: random_document(300, 200, 2, seed=2, preset="tiny")

def test_tiff16_matches_the_composite(ctx, tmp_path):
    doc = DOC(); out = tmp_path / "a.tif"
    export_document(doc, ctx, out, ExportOptions(300, 200, tile=64))
    arr = tifffile.imread(out)
    ref = flatten(composite_region(doc, canvas_region(doc.canvas), ctx), None)
    assert arr.shape == (200, 300, 3) and arr.dtype == np.uint16
    assert np.abs(arr.astype(np.int64) - np.rint(ref.cpu().numpy() * 65535)).max() <= 7    # 1e-4 in 16-bit steps

def test_tiff_carries_dpi_and_srgb_profile(ctx, tmp_path):
    # page.tags["XResolution"] == 300 dpi, ResolutionUnit inch, tag 34675 (ICC) present, is_bigtiff False

def test_no_seams_or_dark_edges_when_size_is_not_a_tile_multiple(ctx, tmp_path):
    # canvas 301 x 203; one image layer from a flat light-grey 301 x 203 asset (covers the canvas exactly); tile 64, supersample 2
    # output shape is (203, 301, 3) and every pixel, including the last row and column, is within 0.01 of full scale of the centre pixel

def test_supersampling_equals_averaging_a_larger_render(ctx, tmp_path):
    # DOC() exported at 300 x 200 with supersample 2, tile 64, equals composite_region at 600 x 400,
    # flattened and averaged over 2 x 2 blocks, within 7 sixteen-bit levels

def test_png8(ctx, tmp_path):            # shape (200, 300, 3), uint8, dpi ~300, icc_profile present
def test_alpha_export_has_four_channels(ctx, tmp_path):       # tiff16 alpha=True -> (200, 300, 4); a doc with no layers -> alpha all 0
def test_bigtiff_flag(ctx, tmp_path):    # format="bigtiff16" -> TiffFile(...).is_bigtiff

def test_size_from_print(): assert size_from_print(24, 36, 300) == (7200, 10800)
def test_oversize_tiff_is_refused_before_rendering(ctx, tmp_path):
    with pytest.raises(ExportTooLargeError, match="bigtiff16"):
        export_document(random_document(40000, 40000, 1, 1, preset="tiny"), ctx, tmp_path / "x.tif", ExportOptions(40000, 40000))
    assert not list(tmp_path.iterdir())
def test_aspect_mismatch_is_refused(ctx, tmp_path): ...       # 300x200 canvas, 300x300 export -> ValueError

def test_cancel_removes_the_partial_file(ctx, tmp_path):
    calls = iter([False, True])
    with pytest.raises(ExportCancelled):
        export_document(DOC(), ctx, tmp_path / "a.tif", ExportOptions(300, 200, tile=64), should_cancel=lambda: next(calls, True))
    assert not list(tmp_path.iterdir())
def test_failure_mid_export_removes_the_partial_file(ctx, tmp_path, monkeypatch): ...    # composite_region raises on the 3rd tile
def test_progress_reports_every_tile(ctx, tmp_path): ...      # 300x200 at tile 64 -> 20 calls, last is (20, 20)

def test_export_layers(ctx, tmp_path):
    doc = DOC(); doc.layers[1].name = "Glow Top"; doc.layers[1].opacity = 0.6; doc.layers[1].blend = "screen"
    files = export_layers(doc, ctx, tmp_path, ExportOptions(300, 200, tile=64))
    assert [f.name for f in files] == ["00_layer-0_normal_100.tif", "01_glow-top_screen_060.tif"]
    assert tifffile.imread(files[1]).shape == (200, 300, 4) and tifffile.imread(files[1])[..., 3].max() == 65535
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest[1] == {"file": "01_glow-top_screen_060.tif", "name": "Glow Top", "blend": "screen", "opacity": 0.6, "order": 1}
def test_export_layers_skips_hidden_layers(ctx, tmp_path): ...
```

- [ ] **Step 2: Run** `pytest tests/test_export.py -v` — expect FAIL.
- [ ] **Step 3: Implement `options.py`, `writer.py`, `export.py`.**
- [ ] **Step 4: Run again** — expect PASS.
- [ ] **Step 5: Commit** — `feat: tiled TIFF/PNG export and per-layer export`.

---

### Task 12: Command line and end-to-end check

**Files:**
- Create: `src/cppn_maker/cli.py`
- Modify: `pyproject.toml` (add `[project.scripts] cppn-maker = "cppn_maker.cli:main"`), `README.md` (usage)
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: `random_document`, `save_project`, `load_project`, `export_document`, `export_layers`, `size_from_print`, `bench_table`, `mads_per_sec_from`, `save_calibration`, `app_home`, `PRESETS`.
- Produces: `main(argv: list[str] | None = None) -> int` (0 on success, 2 on a user error, with the message on stderr).

```
cppn-maker new PATH --width W --height H [--dpi 300] [--layers 1] [--seed 0] [--preset default]
cppn-maker info PATH
cppn-maker export PATH OUT [--width W --height H | --print WIDTHxHEIGHT (inches)] [--dpi D]
                  [--format tiff16|png8|bigtiff16] [--supersample 1|2|4] [--alpha] [--tile 1024] [--layers-dir DIR]
cppn-maker bench [--save]
```

`new` and `export` create missing parent folders. `export` with no size uses the canvas size and DPI. `--layers-dir` additionally runs `export_layers` into that folder. `export` prints tile progress and total time. `info` prints canvas size, print size in inches, and one line per layer (order, name, kind, blend, opacity, widths). `bench` prints pixels per second per shape and, with `--save`, stores the calibration. `ProjectError`, `DocumentError`, `ExportTooLargeError`, `ValueError` and missing files are user errors.

- [ ] **Step 1: Write the failing tests**

```python
def test_new_info_export_end_to_end(tmp_path, capsys):
    p = tmp_path / "a.cppn"; out = tmp_path / "a.tif"
    assert main(["new", str(p), "--width", "300", "--height", "200", "--layers", "2", "--preset", "tiny"]) == 0
    assert main(["info", str(p)]) == 0 and "Layer 1" in capsys.readouterr().out
    assert main(["export", str(p), str(out), "--tile", "64"]) == 0
    assert tifffile.imread(out).shape == (200, 300, 3)

def test_export_by_print_size(tmp_path):         # canvas 300x200; --print 3x2 --dpi 100 -> 300x200 output with 100 dpi tags
def test_export_layers_dir(tmp_path):            # manifest.json exists in the folder
def test_missing_project_is_a_user_error(tmp_path, capsys):
    assert main(["info", str(tmp_path / "nope.cppn")]) == 2 and "nope.cppn" in capsys.readouterr().err
def test_unknown_preset_is_a_user_error(tmp_path, capsys): ...
def test_bench_save_writes_calibration(tmp_path, monkeypatch): ...   # CPPN_MAKER_HOME=tmp_path; bench_table patched to a fixed dict
```

- [ ] **Step 2: Run** `pytest tests/test_cli.py -v` — expect FAIL.
- [ ] **Step 3: Implement `cli.py`; add the script entry; reinstall with `pip install -e ".[dev]"`.**
- [ ] **Step 4: Run the whole suite** — `.venv\Scripts\python -m pytest -v` — expect all PASS.
- [ ] **Step 5: End-to-end check on the GPU (by hand, record the numbers in the commit message)**

```powershell
.venv\Scripts\cppn-maker bench --save
.venv\Scripts\cppn-maker new out\print.cppn --width 7200 --height 10800 --layers 3 --seed 11
.venv\Scripts\cppn-maker export out\print.cppn out\print.tif --supersample 2
.venv\Scripts\cppn-maker export out\print.cppn out\big.tif --width 16000 --height 24000 --format bigtiff16
```

Expected: `bench` prints three rates; both exports finish, with peak VRAM (watch `nvidia-smi`) under 8 GB and process RAM well under the size of the output. `out\print.tif` is about 0.5 GB uncompressed and opens in an image viewer. Opening `out\print.tif` in Photoshop is the user's check.

- [ ] **Step 6: Commit** — `feat: command line for new, info, export and bench`.
