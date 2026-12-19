# CPPN Maker — Design

Date: 2026-12-13
Status: draft, awaiting approval

## Intent

A standalone desktop tool for making layered CPPN art and printing it. It replaces the
CPPN notebooks in `neuralart`, `Dissertation/01_CPPN` and `cppn_exploration` with one
application where the user can generate random CPPN images, train them toward goals,
stack them as layers the way Photoshop does, and export the result at any resolution.

The first real use is a printed piece for a friend: several layers, each with its own
network, each trained differently (one toward an image, one masked by an alpha made in
Photoshop, one toward some other goal), composited and printed large.

## Goals

- **Layers, each with its own model.** Every CPPN layer owns its network, weights,
  settings and training setup. Duplicating a layer copies the weights so the copy can be
  trained differently.
- **Responsive manipulation.** Moving, rotating, scaling, masking, reordering, changing
  opacity or blend mode never waits on the network. Nothing is recomputed unless its
  inputs changed.
- **Training inside the app** with a mix of objectives: image target (colour, luminance,
  SSIM), VGG style, CLIP text, spectral.
- **Arbitrary-resolution export** by tiles, bounded by disk rather than VRAM or RAM.
- **Undo/redo** across everything that changes the document, including training runs.
- **Save/load** one project file holding the document, every layer's weights and the
  imported images.
- **Swappable look.** Themes can be replaced without touching components.

## Non-goals (for now)

- Painting tools, brushes, selections. Masks are made elsewhere and imported.
- PSD read/write. Layers export as separate PNGs with alpha instead.
- CMYK or soft-proofing. Output is sRGB; conversion happens in Photoshop or at the printer.
- A packaged installer. It runs from a venv with a launcher.
- macOS/Linux. Windows only.
- Loading weights from the old notebooks.

## Anti-goals

- A viewport that stutters while dragging a layer, or that re-evaluates networks on every
  frame.
- A preview that looks different from the export.
- Colours, fonts or spacing hardcoded in components, so that re-theming means a rewrite.
- A second, subtly different implementation of the network for preview vs export vs
  training.

## Constraints

- Windows 10, RTX 3080 Laptop GPU with 8 GB VRAM. CLIP and VGG must be loaded lazily and
  released when not in use.
- Python 3.12, PyTorch 2.8 + CUDA 12.9 (the combination already working in
  `cppn_exploration/.venv`). The project gets its own venv.
- Local only. The engine's server binds to `127.0.0.1`. The only network access is the
  first-time download of CLIP and VGG weights.
- All network evaluation in float32, so preview, training and export agree.

## Approaches

Three were considered.

1. **Python/PyTorch engine + web-tech UI in a native window — chosen.** The easiest way
   to a polished interface, and layer compositing can run in WebGL in the UI so
   manipulation is instant. Costs: two languages, and layer rasters cross a local socket.
2. **All-Python Qt (PySide6).** One language, no socket, but a polished look takes far
   more work and the same caching design would still be needed.
3. **Dear PyGui / ImGui.** Fastest to build, but looks like a debug tool and has a low
   ceiling for the layer panel and theming.

A fully native rewrite (Rust/C++) was dropped: it loses CLIP, VGG and evotorch for no
real speed gain, since PyTorch does the GPU work in every option.

The user picked 1.

## How it works

### Two halves

**Engine (Python).** Owns the document, the networks, undo history, training, export and
the project file. It is the single source of truth. One GPU worker thread runs all torch
work from a priority queue: interactive renders first, then training steps, then export
tiles. Training yields between steps so renders stay prompt.

**UI (web, in a native window).** A view of the document. It draws the canvas by
compositing cached layer textures in WebGL2, and sends edit commands to the engine. Cheap
edits (opacity, blend mode, visibility, order, transform, colour adjustments, mask
on/off/invert) are applied in the UI immediately and sent to the engine in parallel.

They talk over one WebSocket: JSON for commands and document patches, binary frames for
layer rasters. The engine serves the built UI as static files; the window is pywebview
(WebView2). In development the same UI opens in a normal browser.

Stack, as my call: FastAPI + uvicorn, pywebview, React + TypeScript + Vite, a small
hand-written WebGL2 compositor (no 3D library).

### Coordinates

- **Document space.** The canvas has a pixel size and a print size (inches or cm at a
  DPI). Document coordinates are normalised: y spans [-1, 1] over the canvas height, x
  spans [-aspect, aspect]. This matches the notebooks' convention.
- **Layer space.** Each layer has a transform (translate, rotate, uniform scale) mapping
  document coordinates to layer coordinates. A CPPN layer additionally has a
  `coord_scale` network setting (the notebooks' `scale`, default 2) that multiplies
  layer coordinates before they reach the network, so an identity transform still gives
  the familiar look. `r` is computed after both.
- **Sampling.** Pixels are sampled at their centres, and row 0 is y = -1 (top).
- **Regions.** Every render is "this layer, this document-space rectangle, this many
  pixels". The viewport, the training grid and each export tile are all regions.
  Coordinates are generated per region on the GPU; no full-resolution grid is ever held.

### Layers

| Type | What it holds |
|---|---|
| CPPN | network settings, weights, latent z, input channels, output mode, training setup, snapshots |
| Image | an imported image (embedded in the project) |

Every layer has: name, visible, opacity, blend mode, transform, optional mask, and colour
adjustments (exposure, contrast, saturation, hue shift, invert).

A **mask** is an imported greyscale image or the alpha channel of an imported PNG/TIFF. It
lives in document space by default (so a mask exported from Photoshop at the canvas
aspect lines up), has its own transform, and can be inverted or linked to the layer's
transform.

Blend modes: normal, multiply, screen, overlay, soft light, hard light, add, subtract,
difference, darken, lighten, colour dodge, colour burn, hue, saturation, colour,
luminosity. Formulas follow the W3C compositing spec. Blending is done on sRGB-encoded
values, as Photoshop does by default.

### Networks

One network implementation, used everywhere. It keeps the notebooks' maths so the output
has the same character:

- Per-input linear layers (no bias) summed into the first hidden layer; inputs are x, y,
  r, any extra input channels, and the latent z.
- Hidden stack of arbitrary widths.
- Weight init N(0, 1) for the tanh family; the SIREN init for sine.
- Output through a sigmoid.

Per-layer settings:

- **Widths**, with presets taken from the "pretty" configurations noted in the
  Dissertation sandbox notebook.
- **Activation**: tanh, or sine (SIREN, with first and hidden ω₀).
- **Fourier features**: on/off, projection size and scale (the learned
  amplitude/frequency/phase front end from `cppn.py`).
- **Inputs**: x, y, r toggles; coordinate warps (abs, sin, cos with a frequency);
  image input channels (luminance of an imported image, with a gain).
- **Latent**: z dimension, z scale, seed, and sliders for z.
- **Output**: RGB, mono with a colour gradient, HSV, or RGBA (network produces its own
  alpha).
- **Seed**: weights are reproducible from seed + settings until the layer is trained.

Changing a setting that alters the network's shape re-initialises the weights from the
seed. This is an undoable step and warns first if the layer has been trained.

### Rendering and caching — the responsiveness rule

Each layer has a cached raster in the UI: a GPU texture covering the visible part of the
document at screen resolution, plus a margin.

**Re-rendered by the engine only when one of these changes:** weights, network settings,
z, input channels, output mode, the layer's transform, or the viewport's pan/zoom.

**Never causes a re-render:** opacity, blend mode, visibility, order, mask, colour
adjustments, or anything about another layer. These are compositor-only.

For transform and viewport changes the UI does not wait: while dragging, the compositor
moves/rotates/scales the cached texture on the GPU at display rate. When the gesture
settles (about 100 ms idle) the engine re-renders that layer at its true new coordinates
and the texture is swapped in. Because a CPPN has no native resolution, the settled
result is always sharp.

Renders are progressive (a quarter-resolution pass first, then full) and cancellable: a
newer request for the same layer supersedes an older one.

Image layers and masks are uploaded to the UI once, downsampled to at most 4096 px on
the long side; the engine keeps the originals for export.

A viewport pan that stays inside the cached margin re-renders nothing. A pan or zoom
that leaves it re-renders the visible CPPN layers one at a time, selected layer first,
while the compositor keeps showing the scaled old textures.

Targets, per layer:

- Compositor edits at display rate, always.
- For the preset-shaped networks (wide first layer, then narrow, e.g.
  `[512, 128, 64, 32, 16, 16]`): settled full-resolution re-render at viewport size in
  under about 150 ms.
- For uniformly wide networks (e.g. `[512, 512, 512, 512]`) the full-resolution pass may
  take several hundred ms. The renderer is budgeted: it picks the first pass's
  resolution so that *something* sharp-enough arrives within about 40 ms for any
  network, then refines.

What may bend to stay interactive is the resolution of intermediate passes. Precision
never does: every pass is float32, and the final pass is always full resolution.

Phase 1 includes a benchmark that measures pixels per second for a range of network
shapes on this GPU; the renderer's budgets are set from those measurements rather than
from the estimates above.

### Compositing

There are two compositors that must agree:

- **WebGL2**, in the UI, for the live canvas.
- **PyTorch**, in the engine, for export and for training through the composite.

Both implement the same list of blend modes, masks, opacity and colour adjustments from
one written spec. An automated check renders a fixture document both ways and compares
them (tolerance 2/255).

### Training

Training is set up per CPPN layer in a Train tab. A training run is a weighted sum of
objectives:

| Objective | Options |
|---|---|
| Image | target image; colour MSE, luminance-only MSE, or SSIM; optional contrast matching (standardise output and target, as the notebooks do) |
| Style | VGG19 Gram-matrix loss against a style image, layers relu1_1 … relu5_1 with per-layer weights |
| Text | CLIP ViT-B/32 similarity to a prompt, with a batch of jittered z and an optional novelty term |
| Spectral | match the radially averaged power spectrum of a reference image, or a target 1/f^β slope |

The spectral objective is new; there is no notebook precedent, so its exact form is a
proposal to tune in use.

Other controls:

- **Scope**: loss on this layer alone, or on the final composite (gradients reach only
  the layer being trained).
- **Mask-aware**: weight pixel losses by the layer's mask, so it only learns where it
  shows.
- **Target placement**: targets are fitted to the canvas (cover, contain or stretch).
  Training evaluates the layer over the canvas at a training resolution, through its
  current transform.
- **Trainable parts**: all; freeze colour readout; freeze a random fraction of layers.
- **Optimiser**: Adam or SGD, learning rate, step-decay schedule, gradient
  normalisation.
- **Regularisers**: z noise, coordinate noise.
- **Resolution**: training resolution, with optional progressive growth.
- **Run control**: start, pause, resume, stop; step budget; live loss chart; canvas
  preview refreshed every N steps.
- **Snapshots**: weights are checkpointed every K steps into a per-layer snapshot strip;
  any snapshot can be restored.

One training run at a time. The rest of the app stays usable while it runs.

### Undo and redo

The engine keeps a command stack. Every document edit is a command with an inverse.

- Continuous gestures (a drag, a slider scrub) collapse into one entry.
- A training run is one entry; undoing it restores the weights from before the run.
- Weights are stored as content-addressed blobs (a few MB each), kept in memory and
  spilled to a temp folder, so undo entries just reference them.
- Viewport pan/zoom and selection are not undoable.
- Default depth 200. History is not saved in the project file.

### Project file

A single `.cppn` file, which is a zip:

```
document.json        versioned schema: canvas, layers, settings, training setups
weights/<layer>.safetensors
snapshots/<layer>/<n>.safetensors
assets/<hash>.<ext>  imported images, masks, targets (embedded, so the file is portable)
thumb.png
```

Saves are atomic (write to a temp file, then rename). Autosave writes a recovery file
every two minutes and at the end of each training run; on launch, an unsaved recovery
file is offered back.

### Export

- Size by pixels, or by print size and DPI.
- Rendered tile by tile: per tile, each visible layer is evaluated, masks and image
  layers are sampled from their full-resolution sources, and the tile is composited in
  PyTorch. Tile size adapts to free VRAM.
- Optional supersampling (2× or 4×) per tile to suppress aliasing from high-frequency
  networks.
- Formats: the files have to open in Photoshop, whose TIFF limit is 4 GB.
  - 16-bit TIFF (classic, not BigTIFF), written tile by tile so the whole image is never
    held in RAM. This is the default for print. For scale: 24 × 36 in at 300 DPI is
    7200 × 10800 px, about 0.5 GB at 16-bit RGB.
  - 8-bit PNG for quick exports and sharing.
  - Above 4 GB the app offers BigTIFF with a warning that Photoshop cannot open it, or
    suggests 8-bit or a smaller size.
  - sRGB profile and DPI embedded in all of them.
- "Export layers": each layer as its own file with alpha, for restacking in Photoshop.
  Baked into each file: the layer's transform, colour adjustments, and its mask (as
  alpha). Not baked: opacity and blend mode, which are set on the Photoshop layer; they
  are written into the filename and a small manifest so the stack can be rebuilt.
- Progress, time estimate and cancel. Also available headless from a command line.

### Interface

```
┌───────────────────────────────────────────────────────────────────────┐
│ File  Edit  Layer  View        project name •         ↶  ↷   Export   │
├────┬───────────────────────────────────────────┬──────────────────────┤
│move│                                           │ LAYERS               │
│rot │                                           │ ◉ Glow      Screen 60│
│zoom│            canvas (WebGL)                 │ ◉ Portrait  Normal   │
│pan │     document frame, pan and zoom          │ ◉ Base      Normal   │
│    │                                           │ + CPPN   + Image     │
│    │                                           ├──────────────────────┤
│    │                                           │ Layer│Network│Train  │
│    │                                           │ (properties of the   │
│    │                                           │  selected layer)     │
├────┴───────────────────────────────────────────┴──────────────────────┤
│ GPU 2.1/8 GB · render 38 ms · training 420/2000 · loss 0.0312         │
└───────────────────────────────────────────────────────────────────────┘
```

A **Variations** drawer shows a grid of thumbnails for the selected layer (new seeds, or
mutations of the current weights or z); clicking one applies it.

### Theming

- Every colour, font, radius, spacing and shadow is a CSS custom property defined in
  `themes/<name>.css`. Components use tokens only.
- Switching theme sets one attribute on the root element. Canvas chrome (checkerboard,
  selection outline, guides) reads the same tokens.
- Unstyled primitives for menus, sliders and dialogs, so no library's look is baked in.
- v1 ships one dark theme and one light theme, the second mainly to prove the swap.
- A check fails the build if a colour literal appears outside the themes folder.

### Quality-of-life included in v1 (my picks)

- Keyboard shortcuts: undo/redo, save, tool keys, nudge with arrows, duplicate, delete.
- Layer panel: drag to reorder, rename, solo, duplicate, thumbnails.
- Variations grid, seed lock and re-roll.
- Architecture presets.
- Target and reference images can be shown as a canvas overlay.
- Autosave and crash recovery.
- Export presets for common print sizes.
- Status bar with VRAM, render time and training progress.

## Build order

Each phase gets its own implementation plan and ends in something usable.

0. **Scaffold.** Git repo, venv, Python package. (The UI skeleton and dev launcher are
   scaffolded at the start of Phase 2, where they are first used.)
1. **Engine core.** Network, coordinates, budgeted progressive region render, the
   render-speed benchmark, PyTorch compositor, project file, headless tile export.
2. **App shell.** Server and socket protocol, window, WebGL compositor, viewport, one
   CPPN layer with the Network tab, variations, theme tokens.
3. **Document.** Multiple layers, image layers, masks, transforms with instant
   manipulation and settled re-render, blend modes, undo/redo, save/load/autosave, export
   dialog. *After this phase the app can make and print layered random CPPN art.*
4. **Training.** Image objectives, then style, then text, then spectral; live view,
   snapshots, composite scope.
5. **Later.** Evolution (evotorch), procedural noise inputs, trainable coordinates,
   latent animation and video, GLSL/TouchDesigner export, adjustment layers, layer
   groups, packaged installer.

## Verification

- A tiled render equals an untiled render of the same region (max difference ≤ 1e-4).
- A pixel has the same value whichever region it is rendered in.
- Save, load, render gives an identical image.
- Undo then redo returns an identical document and identical weight hashes.
- The WebGL and PyTorch composites of a fixture document agree within 2/255.
- Each objective lowers its loss on a tiny fixture within a fixed number of steps.
- A 16k × 16k export completes within VRAM and RAM limits (slow, run by hand).
- A print-size 16-bit TIFF and a set of exported layers open in Photoshop and restack to
  match the app's composite (by hand).
- Dragging a layer over a document with five CPPN layers holds display rate, with no
  engine render requests issued until the gesture settles.

## Left to the builder

- Module and file layout on both sides.
- The exact socket message schema and raster frame format.
- Margin size for cached rasters, settle delay, progressive pass sizes.
- Tile size heuristics.
- State management and component breakdown in the UI.
- The mutation operators behind the Variations grid.
- CLIP augmentations (random crops and the like).
- Test tooling.

## Decisions made on the user's behalf (please check)

The first three are structural: reversing them after Phase 1 means rework. The rest are
cheap to change later.

1. One network per layer; "same model in two layers" means duplicate-then-diverge, not a
   shared model.
2. Blending in sRGB space, to match Photoshop's default behaviour.
3. Float32 everywhere rather than half precision for speed; interactive passes may drop
   resolution, never precision.
4. Masks are imported, not painted, and sit in document space by default.
5. Per-layer colour adjustments in v1; separate adjustment layers later.
6. Export is sRGB 16-bit TIFF or 8-bit PNG, plus per-layer files; no PSD, no CMYK.
7. Exported layers bake transform, colour adjustments and mask; opacity and blend mode
   are left for Photoshop.
8. Undo history is not saved in the project file; snapshots are.
9. One training run at a time.
10. Evolution, noise inputs, video and GLSL export wait until after training works.
11. The UI stack: React + TypeScript + Vite, pywebview window, FastAPI engine.
