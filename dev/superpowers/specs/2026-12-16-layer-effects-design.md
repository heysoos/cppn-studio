# Layer effects: design

16 December 2026. Status: approved by the user, with mockup C (`out/ui-mockups/effects/chain.html`).

## Why

CPPN Maker can make, mask, blend and colour layers, but it cannot transform them: no blur, no
edges, no colour to alpha, no distortion. The user wants a toolbox of layer effects, taken from
Photoshop and After Effects, that changes how a layer looks *and* what training aims for. Effects
are nonlinear steps between the network and the loss, which is new ground for making images:
a network trained through a threshold learns shapes; one trained through a mirror learns symmetry.

It has to stay easy to grow. The first slice has 8 effects; the full set is 20 to 40, and adding
one later should mean writing one folder, not touching ten files.

## Goals

- A per-layer **stack of effects**, applied in order, each with an eye (on/off), reorderable by
  drag, editable at any time. Effects never change the layer's own pixels.
- **Instant response.** Dragging any effect slider redraws the canvas in the same frame, without
  asking the engine, whether or not training is running.
- **What you see is what you get.** The canvas, every thumbnail (layer list, Train tab, preset and
  variation tiles, the effect picker), export and training all show the same effect result.
- **Training through effects**, on by default, with one switch per layer to opt out and a per-effect
  rule for effects that have no useful gradient.
- **Apply**: bakes the stack into pixels, like Rasterize (which it builds on).
- **One folder per effect**, with a fixed shape, so adding an effect is a small, checked task.
- An **Effects tab** beside Network, Train and Layer, for every layer kind.
- **Examples** for the effects that need a setup to show off, placed into the canvas with one click,
  some with training ready to start.
- An **effects style guide** (`docs/effects.md`) that every future effect follows.

## Non-goals (for now)

- Adjustment layers (an effect on everything below).
- Effects that read another layer (displace by layer X, use layer X as a mask). Clipping to the
  layer below already exists (`layer.clip`).
- Layer styles (drop shadow, stroke, bevel) are effects like any other, later.
- Animating effect settings over time.
- Learnable effect settings (training the blur radius).

## Anti-goals: it fails, even if it works, when

- a slider drag lags or stutters, or waits on the engine;
- any view of a layer disagrees with the canvas (the project's most repeated complaint);
- an effect's settings are a wall of text, or hide behind menus;
- adding an effect means editing several unrelated files, or a new effect can ship without its
  checks running.

## Approaches considered

| | How | Trade-off |
|-|-|-|
| **A: each effect written twice, GLSL and PyTorch, with a parity test** | The canvas runs the GLSL on the cached layer picture; export and training run PyTorch | Instant at any time; two implementations, held together by an automatic test per effect |
| B: engine only | Every drag re-runs the effect in PyTorch and sends pixels back | One implementation; drags wait behind training on the single worker thread and share the GPU with it, so speed depends on what else runs |
| C: one source, two targets | Write effects in GLSL and run that in Python too (moderngl) | One implementation, but no gradients, so no training through effects |

**Picked: A.** The user asked for instant response above all, and that rules out B. C rules out
training through effects. The duplication in A is the same one the colour settings already have
(`gl/shaders.ts` mirrors `composite/adjust.py`). What has gone wrong there is that the two were
kept "in step" by hand. Here a test catches any drift, and the test runs for every effect
automatically.

## Design

### Where effects sit in a layer

```
layer content -> colour settings -> effects, in stack order -> mask -> opacity -> blend
```

*My call:* after the colour settings, so effects such as threshold and colour to alpha act on the
colours you see. Clipped layers use their base's alpha after the base's effects.

Effects work on **premultiplied RGBA**, so blurs and warps do not bleed the colour of hidden pixels.
They work in the app's existing colour space, with no conversion to linear light.

### Effects move with the layer (my call)

Effect geometry lives in the **layer's own space**, as Photoshop's smart filters do: moving,
rotating or scaling a layer carries its twirl centre and mirror axis with it, and scaling the layer
scales its blur. A symmetry learned through Mirror survives moving the layer. Training already
works in layer space (`to_layer_space`), so it maps directly; on the canvas the effect runs on the
layer's cached picture before the transform reprojection (`layerLookup`).

### Edges (my call)

Past the edge of what is rendered, effects **repeat the edge pixels** (clamp), Photoshop's default.
Nothing renders past the canvas: not the scheduler, the training grid, thumbnails, export or Apply.
So every view treats the canvas edge alike, and a full-canvas CPPN gets no transparent halo when
blurred. Reach only pads regions *inside* the canvas (screen view of part of it, export tiles,
training patches).

### Sizes are in canvas units

Every size (blur radius, pixel size, choke distance) is a fraction of the canvas's short side, not
pixels. The effect then looks the same on the zoomed canvas, a 64-pixel thumbnail, an 8000-pixel
export and the training grid.

Each effect declares its **reach**: how far outside a pixel it reads, in canvas units, as a
function of its settings. A render of a region is padded by the stack's total reach and cropped
afterwards, in the engine (export tiles, training) and in the UI (the scheduler asks the engine for
the visible region plus that margin). While a drag grows the reach past the margin the GL samples
clamp to the edge of what is cached; the engine fills it in when the drag ends. *My call.*

### One folder per effect

```
src/cppn_maker/effects/
  registry.py          finds every effect folder; the catalogue sent to the UI
  base.py              EffectSpec, Param, the apply/soft/reach signatures, shared GLSL prelude
  blur/
    effect.py          spec (label, group, help, params) + torch apply (+ soft, + reach)
    effect.glsl        one or more passes (a separable blur is two)
    icon.svg
  threshold/ ...
```

- **Python is the source of truth.** The engine sends the catalogue (specs, help, GLSL source,
  icons) to the UI when it connects; the UI compiles the shaders and draws the settings from the
  specs. Nothing about an effect is written in the frontend unless the effect needs a custom
  control (below).
- **Params** use the kit's kinds: `amount` (number in a range), `choice` (chips or tiles), `flag`,
  `colour`, `point` (a place on the canvas, with an on-canvas handle). Each has label, help
  (≤120 characters), default and range. Right-click resets, as everywhere.
- **Pictures** (style rule 3): an effect names one of a few shared pictures for its settings,
  e.g. a before/after split of the layer, a curve for threshold-like effects, the on-canvas handle
  for a point. An effect that truly needs its own control adds `frontend/src/effects/<name>.tsx`,
  the only frontend file an effect may own.
- **Training rule** per effect: `exact` (gradients flow as is: blur, mirror, twirl), `soft` (a
  smooth stand-in while training: threshold becomes a steep S-curve), or `skip` (left out of the
  training render).
- **Saved files stay readable.** An unknown effect kind (a file from a newer version) is kept and
  skipped with a warning. Missing params take their defaults.

- **Examples** (optional, `example.py`): builds a small scene that shows the effect at its best,
  made of ordinary commands, so it is one undo step and saves like anything else. It adds its
  layers to the current document (there are no layer groups; each is named "<effect> example:
  <part>"), above the selected layer,
  with the effect selected in the Effects tab. An example may also set up training (a target and
  goals), so the user can press Start and watch the effect train. It is opened from the effect's
  settings (an Example button) and from its tile in the picker.

  Which effects get one (rule for the effects style guide): an effect gets an example when what it
  does depends on something the user would have to set up first, such as what is below it, a
  particular kind of picture, or training through it. Simple effects that act on any picture
  (blur, sharpen, edges) get none. In the first slice:

  | Effect | Example |
  |-|-|
  | Colour to alpha | black text on white over a CPPN layer: the white drops out, the text stays |
  | Choke / spread | a hard-edged shape over a CPPN, choked so its corners round off |
  | Threshold | a CPPN trained through a threshold toward a target: it learns bold shapes |
  | Mirror | a CPPN trained through a kaleidoscope toward a target: it learns symmetry |

  Example targets are made by the example itself (large rendered text, simple shapes), so nothing
  is bundled and nothing in `target_images/` is used. *My call.*

Checks that run for every folder automatically (pytest, one parametrised test each): spec
complete, help length and vocabulary, GLSL compiles, GLSL and PyTorch agree on reference images
(max error 2/255), gradients flow for `exact`/`soft`, reach covers what is read, default settings
change something.

*Builder's call:* how the parity test runs GLSL. Suggested: moderngl in pytest, skipped where no GL
context exists (CI), with a small prelude mapping GLSL ES 3.00 to desktop 3.30.

### Document and commands

```python
@dataclass
class Effect:
    id: str
    kind: str              # an effect folder's name
    enabled: bool = True
    params: dict = {}      # validated against the spec; missing ones take defaults
# LayerBase gains: effects: list[Effect] = []
# TrainSpec gains: through_effects: bool = True
```

New commands, each one undo step (a drag merges into one, like every setting), listed in
`docs/mcp.md` and so open to the MCP server:

`add_effect {id, kind, at?, params?}`, `set_effect {id, effect, props}`,
`move_effect {id, effect, to}`, `remove_effect {id, effect}`, `apply_effects {id}`.

`apply_effects` bakes the enabled effects through `rasterize_layer` and clears the stack. A CPPN
layer becomes an image layer, exactly as with Rasterize.

### Engine

`layer_rgba` (composite/compositor.py) applies the stack after the colour settings. Composite,
export (tiles padded by reach), Rasterize and Apply pick effects up from it, and so do targets
that are other layers.

**Training does not go through `layer_rgba`:** the trained layer's network output goes straight to
the losses, without its colour settings (and the "composite" scope is not built yet). *My call:*
when `through_effects` is on and the layer has enabled effects, training applies the colour
settings and then the effects to the output, so the loss sees what the canvas shows. Layers
without effects train exactly as today. `skip` effects are left out; `soft` effects use their
stand-in only while training.

**Sampling (my call):** each effect declares whether it is `local` (each pixel depends only on
itself: threshold, colour to alpha) or reads neighbours (blur, edges, twirl, mirror, choke).
Local effects work with every sampling mode. When a neighbour-reading effect is trained through,
the trainer uses the full grid; scatter and patches fall back to it, and the Train tab says so in
a caption. Padding patches by reach can come later.

**Apply** bakes colour settings and enabled effects into pixels, then resets the colour settings
and removes every effect, disabled ones included (Rasterize alone keeps the colour settings live,
which would apply them twice).

### Canvas (WebGL)

A layer with effects takes a detour before compositing: its cached picture, with colour settings,
is drawn into a float framebuffer, run through each enabled effect's passes (ping-pong
framebuffers), then composited with its mask, opacity and blend as now. Layers without effects take
the current path unchanged.

Budget: every first-slice effect redraws a 2560x1440 view within one frame on the user's GPU.
Large blurs may need a downsampled pyramid to meet it.

### Small pictures

`render/ownLook.ts` already gives every small picture of a layer its colour settings, and a test
fails if a view skips it. It gains the effect stack, run through one shared offscreen WebGL
context. The existing test then covers effects too. The + Effect picker's tiles use the same path,
so each tile shows the effect on *this* layer.

### The Effects tab

Shown for every layer kind, after Layer. Its label carries a count when the stack is not empty.

- **The stack**: one row per effect, top to bottom in the order applied. Each row: the effect's
  icon, its name, a live caption (e.g. its main setting), an eye, a drag handle. Clicking a row
  opens its settings. Right-click a row: Duplicate, Remove.
- **Its settings**: the selected effect's params, drawn with `<Setting>`, with its picture. Help
  goes to the help bar.
- **+ Effect**: a picker of tiles grouped by kind (Blur, Edges, Tone, Alpha, Distort, Stylise),
  each showing the effect on the current layer.
- **Header**: Train through effects (switch), Apply.
- **Layers panel**: one marker on a layer row that has effects; clicking it turns the whole stack
  off and on.

**Arrangement: the chain of pictures** (picked 16 Dec from `out/ui-mockups/effects/`; the
detailed mockup is `chain.html`). The stack is drawn as a strip of small pictures, one per step,
each showing the layer *after* that step, starting from the plain layer:

- Steps are numbered in the order applied and read like text: left to right, then onto the next
  row (a turn arrow at each row start). Arrows join the steps; the last step is marked *result*.
- A step that is off stays in place, dimmed, with a dashed arrow into it, and passes its input on.
- Long stacks wrap onto as many rows as needed; past three rows the strip scrolls within itself,
  keeping the selected step in view, so the settings below never move far down.
- Hovering a step shows Duplicate and Remove icons; dragging a step shows where it will land with
  an amber bar; the + tile at the end adds an effect.
- The selected step's settings sit below the strip: its number, icon and name, an Example button
  when it has one, a before/after pair ("into step n" / "out of step n"), then its settings.
- **Icons beside words**, never instead of them on a key control: each tab, Train through, Apply,
  + Effect, Example, each effect, each meter, and chips draw the behaviour they choose (a plain
  circle beside a swirl). 14 px line icons in the ink colour. Training's icon is a **dumbbell**
  (picked 16 Dec from `train-icons.html`, choice 1); Train through is the dumbbell with a small
  amber fx tag in its corner. (The user noted the app lacks icons
  generally; this tab sets the pattern.)

### First slice: 8 effects

| Effect | Group | Training |
|-|-|-|
| Blur (Gaussian) | Blur | exact |
| Sharpen (unsharp mask) | Blur | exact |
| Edges (Sobel, lines on transparent or on colour) | Edges | exact |
| Threshold (level, softness) | Tone | soft |
| Colour to alpha (colour, range) | Alpha | exact |
| Choke / spread (blur the alpha, then re-level it: rounds shapes) | Alpha | exact |
| Twirl (centre, angle, radius) | Distort | exact |
| Mirror (axis through a point, angle; kaleidoscope segments) | Distort | exact |

The rest of the list (motion and radial blur, median, emboss, contour lines, glow, posterize,
gradient map, channel mixer, luminosity to alpha, Blend If, chroma key, alpha crunch, ripple,
polar coordinates, offset/tile, pixelate, halftone, dither, grain, outline, drop shadow) comes
after, one folder each.

## Order of work

1. Engine: `effects/` package, registry, the per-folder checks, Blur only, the model fields and
   commands, `layer_rgba`, export padding. Tests first.
2. Canvas: the catalogue over the WebSocket, the GL detour, the scheduler margin, Blur on the
   canvas; parity test running.
3. Effects tab from the chosen mockup; ownLook with effects; the picker.
4. The other 7 effects, one folder each.
5. Training through effects (the switch, soft stand-ins); try each effect on a target and report
   what trains well.
6. Examples for the four effects above.
7. Apply; the Layers panel marker; docs (guide.md, mcp.md), and `docs/effects.md`: the effects
   style guide (the folder shape, units, training rules, when an effect gets an example, the
   checklist for adding one), in the manner of `docs/ui-style.md`.

## Shared files

The feedback-batch session is changing `document/model.py`, `train/trainer.py`, `protocol.ts` and
`App.tsx` over the next hours. Pull `app` before editing those, and tell that session first. It is
not touching the compositor, `render/`, `composite/` or the tab bar.
