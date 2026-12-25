# Effects style guide

How a layer effect is written in CPPN Studio, so a new one looks and behaves like the ones already
there. An effect is one folder; adding one should touch nothing else. `docs/ui-style.md` has the
rules for the settings controls themselves.

An effect runs here in a layer's pipeline: content, the enabled effects in stack order, mask,
opacity, blend. Colour is effects too (Tone curve, Hue / saturation, Invert, in the Colour group);
a layer has no colour settings of its own.

## The folder

```
src/cppn_studio/effects/<kind>/
  effect.py     SPEC, REACH and apply()
  effect.glsl   the same effect for the canvas: one or more passes, split by a //@pass line
  icon.svg      the effect's picture in the picker and the chain
  example.py    optional: a scene that shows the effect (see Examples)
```

The folder name is the effect's kind and must equal `SPEC.kind`. `registry.py` finds every folder
by itself and sends the UI a catalogue (specs, help, GLSL, icons) when it connects; nothing about
an effect is written in the frontend unless it needs a control of its own. The base types are in
`effects/base.py`.

`effect.py` holds:

- `SPEC`: an `EffectSpec` with `kind`, `label`, `group` (Colour, Blur, Edges, Tone, Alpha, Shape,
  Distort or Stylise; the picker shows them in that order), `help`, `params`, `training`, `local`, `picture` and, for soft and skip, a
  `training_note`.
- `REACH`: how far a pixel reads from, in canvas units, as a function of the settings: `0` for a
  local effect, `"inf"` for one that reads anywhere (Mirror), or
  `{"param": name, "factor": f, "plus": name}` (`factor` times that setting, plus the size of
  another; Twirl's is `{"param": "radius", "factor": 2}`). The engine pads a region by the stack's total reach and crops afterwards.
- `apply(rgba, p, soft=False)`: `rgba` is an (H, W, 4) float32 tensor of premultiplied colour, and
  the result is the same shape and also premultiplied. `p` holds resolved settings (below).
  Use torch operations that keep gradients, so training can go through it.
- `warp(xs, ys, p)`, for an effect that only moves the picture (each output pixel is the input
  read at another place): takes output positions (col, row, any shape, the same pixels `apply`
  sees) and returns where each reads from, `(xs', ys')`. `apply` is then
  `sample_at(rgba, *warp(*pixel_centres(rgba), p))`, so the two cannot drift apart. Mirror,
  Twirl, Ripple, Polar and Repeat have one; any future pure warp should too. Training uses
  it to ask the network straight at the moved places (see Training through).

`Param` is `name`, `kind` (`amount`, `choice`, `flag`, `colour`, `point` or `curves`), `label`, `help`,
`default`, and for amounts `min`, `max`, `unit` and an optional `step` (snaps to multiples from
`min`; 1 for a whole number, as Mirror's segments). A `choice` lists `choices`. `icon` names the
UI icon on the setting's row when its kind and name don't pick one. `like` names another param whose
value this one has until it is set (Repeat's height: its width), and `when`, (a choice param, the choices
it counts for), hides it for the others. The spec's `preview` holds
settings for the picker's tile, strong enough to show the effect at thumbnail size.

A `curves` param (Tone curve's) is {channel: {`exposure`, `contrast`, `levels`, `points`}} for
`all`, `r`, `g`, `b` and `a`, checked by `composite.adjust.check_curves`. Its GLSL gets `p_<name>`, a
257 x 2 lookup table (row 0 the r, g, b, a curves, row 1 the All curve in red, levels folded in),
and `p_<name>_all` (2^exposure, contrast), `p_<name>_all_on`, `p_<name>_exposure`,
`p_<name>_contrast` and `p_<name>_on` (vec4s for r, g, b, a); the UI's `space.ts` and
`tests/test_effects_glsl.py` build them the same way.

## Units and the pixel convention

- **Sizes are a share of the canvas's short side** (its width on a portrait canvas, else its height), not pixels, so an effect looks
  the same on the zoomed canvas, a thumbnail, an export and the training grid. Give the param
  `unit="size"`; `resolve()` hands `apply` pixels.
- **Angles** are `unit="angle"`: a direction in radians, and `resolve()` adds the layer's rotation.
  `unit="turn"` is an amount of turning (Twirl's), in radians, not rotated. The UI shows both in
  degrees. A range for
  an angle is one full period of the effect (Mirror's is 0 to 2π), because Rasterize and Apply wrap
  a rebased angle round it.
- **Points** are `unit="point"`: a place in the layer's own space; `apply` gets (col, row).
- **Space** is where the layer's pixels sit: the render region and the layer's transform.
  Effects live in the layer's space, so moving, turning or scaling a layer carries the twirl centre
  and the mirror line with it, and scaling the layer scales its blur.
- **On the canvas** the UI does the same sums in `effects/space.ts`, from the layer's own transform and
  never from its affine: an affine cannot tell a flip across from a half turn and a flip down, and only
  the turn moves an angle. Each picture carries the transform it was drawn under
  (`render/placements.ts`). While an old picture is shown under a new placement its effects move with
  it, or are run again where that would not look the same (`effectsFollow`). `tests/fixtures/effect_placements.json`
  holds both sides to one set of numbers: after adding an effect or a placed setting, write it again
  with `python tests/test_effect_placements.py`.
- **Patterns on the document** (Grain, Pixelate, Halftone, Dither): `resolve()` also hands `apply` `doc_origin`, the document's (0, 0) as (col, row) of the region's pixels (GLSL `p_doc_origin`). Cells are counted from it, never from the region's corner, so a pan or a different crop gives the same pattern. Keep cells at least one pixel.
- **Pixels** are premultiplied RGBA; coordinates are continuous with pixel centres at +0.5; past the
  edge, reads clamp to the edge pixel (`sample_at`, the GLSL `at()`). The canvas, thumbnails,
  export, Apply and training all treat the edge alike.
- A zero-width smoothstep is a hard step (Threshold's `smooth_step`): never divide by the width.
- Effects work on the colours as they are, with no conversion to linear light.

## Reach and `local`

`local=True` means each pixel depends only on itself (Threshold, Colour to alpha). Anything that
reads neighbours is not local. Reach tells the engine how much extra to render around a region;
Choke's blur widens to |amount| / 3, so its reach follows the amount. While a drag grows the reach
past what is cached, the canvas clamps to the edge of the cache and the engine fills it in when the
drag ends.

## Training rules

Set `training` to one of:

- `exact`: the gradient flows through `apply` as it is (Blur, Choke, Sharpen, Twirl, Mirror, Edges,
  Colour to alpha). `training_note` stays empty.
- `soft`: while training, `apply` is called with `soft=True` and uses a smooth stand-in (Threshold:
  a step at least 0.05 wide). The UI shows "≈ surrogate" on it. `training_note` says what the
  stand-in is. Hovering the mark opens a card with the hard curve, the stand-in and its slope;
  give a new soft effect its curves, equation and sentence in `frontend/src/effects/surrogate.ts`
  (a card without curves shows only the equation and the sentence).
- `skip`: left out of the training render. The UI shows "not trained". `training_note` says why.

`apply_stack(..., training=True)` does the leaving out and the `soft` flag.

## Training through

By default a layer trains through its effects, colour ones included: the picture the goals judge is the one the canvas shows. The "Train through" switch in the Effects tab turns this off per layer. Effects marked "skip" are left out, and "soft" ones train through a smooth stand-in.

Warps (effects with a `warp`: Mirror, Twirl) are not run on pixels in training. The network is asked at the places they read from instead (the last warp of the stack first), held to the canvas as the canvas's reads are, so every point it draws gets a gradient and none is thrown away: the picture and gradient match the pixel path's, without its bilinear smoothing. This holds for the warps before the first effect that reads neighbours; local effects may sit in between, as they commute with a warp. A warp after such an effect (Blur then Mirror) moves blurred pixels and runs on pixels as before. On grid sampling, when the warps read the same spots for many pixels (a kaleidoscope reads one wedge of twelve), the network is asked once at each spot read (with its bilinear neighbours) on a grid of the whole canvas, and the picture is read from those spots as the canvas reads it: the same values as the canvas, at a fraction of the cost. When they read 60% of the grid's points or more (Twirl), it asks at every moved point instead.

Other effects that read neighbouring pixels (anything not local and not such a warp) need the whole picture, so a layer on Scatter or Patches sampling trains on the full grid while one is on. The Train tab says so, and the run's message says it once. Local effects, such as Threshold, and warps keep scatter and patches.

What we saw training each effect for 300 steps on the CPU (96 by 96, a small net, toward a white disc on black, mean squared error):

- Blur, Choke, Sharpen, Twirl, Mirror: trained steadily, no jumps; the loss fell to a fifth to a seventh of where it began.
- Threshold: trained, with one brief rise in the loss. The stand-in step is at least 0.05 wide; a harder step has no gradient to follow, so keep Softness above zero for training.
- Threshold on rgb or rgba steps each channel through the same stand-in; Colormap (exact) trains through its piecewise-linear map, so a flat stretch of a map gives little signal.
- Colour to alpha: trained, but slowly, and it only moves the transparency of the layer, so aim at an image with a clear outline.
- Painterly, Ripple, Polar: trained steadily, no jumps; the loss fell to a fourteenth to a thirtieth of where it began (Painterly through its soft blend, radius 0.03).
- Drop shadow, Glow (on an RGBA layer): trained steadily; the loss fell to about a sixth.
- Stroke (kind `outline`; RGBA layer, width 0.02): trained steadily but slowly (to three quarters), as the line is a flat colour the net only moves by moving the edge.
- Repeat: trains steadily, but a goal that is not itself tiled can only be matched tile by tile (the loss halved).
- Edges: the losses judge straight (not premultiplied) colour, and the lines are one flat colour, so with "Lines" alone the net gets no signal and the loss does not move. "Lines over layer" trains normally; for lines alone, use an RGBA layer and a goal on its opacity. Very thin lines (the default width at a low training resolution) are less than a pixel wide and give little signal either.

## Examples

An effect gets an `example.py` when what it does depends on something the user would have to set
up first: what is below it, a particular kind of picture, or training through it. Effects that act
on any picture (Blur, Sharpen, Edges) get none. Colour to alpha, Choke, Threshold and Mirror have
one.

`example(doc, above, add_asset)` returns a list of ordinary commands, so it is one undo step and
saves like anything else. `effects/scene.py` has the helpers: `picture` and `big_text` draw
targets in code (nothing is bundled and nothing in `target_images/` is used), and `scene` turns a
list of layers (bottom first, each with `effects` and `train`) into `add_cppn` / `add_image`,
`set_layer`, `add_effect`, `set_train` and `move_layer` commands, placing them just above `above`
(or on top). Name each layer "<Label> example: <part>". An example may set up training with a target
layer and goals so that pressing Start shows the effect training. The UI sends the `place_example`
message; the Example button sits in the effect's settings and a mark on its tile in the picker.

## Icons

14 by 14 (`viewBox="0 0 14 14"`), line drawn in `currentColor` so it takes the theme's ink. No hex
colours: a test rejects a `#`.

## Help

Help for the effect, every setting and every training note is a plain sentence: a capital, a full
stop, 120 characters at most, not repeating the label, saying what the extremes do. It shows in the
help bar. Gestures never go in the help.

## Adding an effect

1. Make `src/cppn_studio/effects/<kind>/` with `effect.py`, `effect.glsl` and `icon.svg`. Pick
   `training`, `local`, `REACH` and `picture` (`split` before and after, `curve` for threshold-like
   tone, `handle` for an on-canvas point).
2. Nothing else is registered. One parametrised test each then runs for the folder
   (`tests/test_effects.py`, `test_effects_glsl.py`): the spec is complete, help and notes are the
   right length, the icon is 14 by 14 with no colour literals, default settings change the picture,
   gradients flow (not for `skip`), reach covers what `apply` reads, and the output is
   premultiplied and in range. The GLSL parity test (the shader and `apply` agree within 2/255 on
   reference pictures) needs an OpenGL context through `moderngl` and is skipped on a machine
   without one, so run it somewhere with a GPU before you finish.
3. Write the effect's own tests for what it promises (a constant picture stays constant, zero
   amount is the identity, and so on) and a training try-out; add what you saw to Training through.
4. Add an `example.py` if the rule above says so.
5. `docs/mcp.md` needs nothing new: `add_effect` and `set_effect` take any kind and any settings.
   Saved files with an unknown kind keep it and skip it with a warning; missing settings take their
   defaults.
