# Working with Claude (MCP)

`cppn-studio mcp` is a Model Context Protocol server. It gives Claude the same engine the app
uses: open a project, change it, train, and look at the result.

It runs without a window and works on its own copy in memory. Your project file changes only when
`save_project` is called, and that refuses to replace an existing file unless told to. It does not
connect to an app window that is already open.

## Connect

Claude Code:

```powershell
claude mcp add cppn-studio -- cppn-studio mcp
```

Claude Desktop, in `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "cppn-studio": {
      "command": "cppn-studio",
      "args": ["mcp"]
    }
  }
}
```

This works once the app is installed with `uv tool install` (see the README). From a source
checkout, use the full path to `.venv\Scripts\cppn-studio.exe` (`.venv/bin/cppn-studio` on
macOS and Linux). Add a project path after `mcp` to open it at start.

The server starts the engine (PyTorch, the GPU) only when a tool is first called, and stops it
after 10 minutes without a call, so an open Claude session costs little between uses. The next
call reopens the document as it was, with every image brought in, used by a layer or not; undo cannot
go back past that point, and the reply says so.
`--idle-stop SECONDS` changes the wait; `--idle-stop 0` keeps the engine running.

## Ask

> Open `saves\poster.cppn`. Try twelve seeds for the top layer and show me the sheet.

> Apply the Roses preset to layer 2, zoom it out, and save the result as `saves\poster-b.cppn`.

> Train the background toward `photos\dunes.jpg` for 500 steps and show me before and after.

## Tools

| Tool | What it does |
|---|---|
| `open_project` `path` | Open a `.cppn` file. |
| `new_project` `width` `height` `dpi?` | Start with one random CPPN layer. |
| `get_document` | Canvas and layers (bottom first) as JSON, with every id and setting. |
| `list_presets` | Presets that `apply_preset` accepts. |
| `apply_preset` `layer` `name` | Give a layer a preset's network and weights. |
| `apply` `commands` | Change the document. One call is one undo step; if a command fails, none are kept. |
| `render` `width?` `layer?` `target?` `save_to?` | A picture of the canvas, one layer, or the target layers. |
| `try_variations` `variations` `width?` `columns?` `save_to?` | Draw up to 24 alternatives on one labelled sheet. The document is left as it was. |
| `train` `layer` `steps?` `seconds?` | Train toward the layer's objectives for that many more steps, carrying on from where the layer's training stopped, then stop. One undo step. |
| `undo`, `redo` | Step through history. |
| `import_image` `path` | Bring in an image; returns its asset id. |
| `list_fonts` `query?` | Installed font families and their styles, for `add_text` and `set_text`. |
| `save_project` `path` `overwrite?` | Write a `.cppn` file. |
| `export` `path` `width?` `format?` `supersample?` `overwrite?` | Write `png8`, `tiff16` or `bigtiff16` at any size. |

Speed on an RTX 3080 laptop: a 512 px render takes about 20 ms, a sheet of eight variations about
150 ms, and training runs at 40 to 280 steps per second depending on size.

## Commands

`apply` and `try_variations` take the commands the app itself sends. `id` is a layer id from
`get_document`.

| Command | Fields |
|---|---|
| `set_layer` | `id`, `props`: `name`, `visible`, `opacity`, `blend`, `target`, `clip`, `effects_on` (the master switch for the layer's effects), `transform` {`tx`, `ty`, `rotation`, `scale_x`, `scale_y`}: the layer is stretched along its own axes, then turned by `rotation` (radians), then moved; a negative scale flips that axis, 0 is refused. `scale` still works: one number sets both axes on a layer that is not stretched, and resizes a stretched one keeping its stretch and flips. Files from before 0.3 (one `scale`) open with it on both axes. Colour is effects (`tone_curve`, `hue_saturation`, `invert`: see `add_effect`). The old `adjust` {`exposure`, `contrast`, `saturation`, `hue`, `invert`, `curves`} still works, as one undo step: each key edits the first effect of its kind (switching it on), made at the start of the chain in the order Invert, Tone curve, Hue / saturation when there is none; an effect left changing nothing is removed. `invert` true sets Invert's amount to 1, false removes it; `exposure` and `contrast` are the Tone curve's `all` channel's; `curves` replaces its curves whole (`all` keeps its exposure and contrast unless given); `hue` and `saturation` are Hue / saturation's. |
| `set_net` | `id`, `props`: `widths`, `activation`, `activations`, `inputs`, `coord_scale`, `z_dim`, `z_scale`, `output` (`rgb`, `hsv` (hue wraps round the wheel), `oklab`, `evenlab`, or `mono`: one output through `gradient`, the app's Palette (`palette` and `gradient` are also accepted); `rgba` is still accepted and means `rgb` with `alpha`), `alpha` (true adds a last output, transparency, to any colour model), `gradient` (2 or more `[position, colour]` stops: position 0 to 1, colour `#rrggbb` or `#rgb`; kept sorted and lower case), `gradient_loop` (mono: the output wraps and the stops form a loop, last blending back to first), `gradient_space` (mono: `rgb`, `oklab` or `evenlab`, where colours between stops are mixed), `normalize_inputs`, `fourier`, `fourier_dim`, `fourier_scale`, `fourier_mode` (classic, gaussian, uniform, grid, octaves), `init` (tanh starting weights: classic, normal, orthogonal, student_t, sparse, and the training-standard xavier and kaiming, which have zero biases and ignore the scales) with `init_weight` (σw, spread times 1/√fan-in), `init_bias` (σb), `init_nu` (Student‑t degrees of freedom), `init_k` (sparse: non-zero inputs per neuron), `init_groups` (tanh: groups of weights drawn their own way over `init`: an object with any of `inputs`, `latent`, `hidden`, `biases`, `readout`, each `{dist, spread, per, nu, k}`: `dist` uniform, normal, student_t, sparse or orthogonal (biases: the first three), `spread` the standard deviation (for student_t its scale) before dividing, `per` none, in or avg (divided by 1, √fan-in or √ of the mean of fan-in and fan-out), `nu` for student_t, `k` for sparse. Only the groups and settings named change: `{"hidden": {"dist": "sparse"}}` keeps the group's spread and the other groups. `null` for a group, or for the whole object, goes back to the draw, and setting `init` resets every group. Spread 0 to 1,000,000, `nu` 0.01 to 1,000,000), `image_inputs` (each `{asset, gain, layer, channels}`: an imported image, or `layer` (an id, `asset` empty) for another layer's picture as it looks; `channels` grey, rgb or rgba adds 1, 3 or 4 inputs) |
| `apply_preset` | `id`, `name`, `props?` (network settings), `z?`: a preset's whole recipe and its weights. The `apply_preset` tool looks the preset up and sends this |
| `reseed` | `id`, `seed` |
| `set_weights` | `id`, `layer` (0 is the first layer of neurons), `neuron`, then `input` and `value` for one weight, or `weights` (all its inputs) and/or `bias`. The weights are a chain of matrices: tanh's first reads the inputs then the latent (no bias), its readout has no bias. Training carries on from them |
| `scale_weights` | `id`, `column` (0 the inputs, then each layer of neurons, the last the outputs), optional `neuron` in it, `factor` (any finite number: 0 silences, negative flips the sign). Multiplies the weights and biases into the column or neuron and the weights out of it. Within one gesture (a drag) the factor counts from the weights the gesture began with, so the drag is one undo step |
| `reset_weights` | `id`, `to` (`seed` as seeded (`start` too), `preset` as a preset loaded them, `trained` where training last stopped, `zero`, or `original` from before training; the layer's `restore` list in its weights says which it has); optional `layer`, `neuron`, `input` narrow it down; `bias: true` with a neuron puts back its bias only |
| `set_rate` | `id`, `column` (1 the first layer of neurons, as `scale_weights` counts; the inputs, column 0, have none), optional `neuron` in it and `input` (one weight of that neuron; needs `neuron`), `scale` (0 to 10, times the learning rate) and/or `frozen` (true: no updates). Sets the layer's `train.rates` entry `{column, neuron, input, scale, frozen}`: what is left out keeps its value (at first 1 and false), and an entry back at 1 and not frozen is removed. A column's entry covers the weights and biases into it, a neuron's its incoming weights and bias, a weight's that weight; while training each update is multiplied by every entry that covers it (0 if any is frozen), taking effect on the next step without restarting the run. Entries a changed network no longer has are dropped. Pass a gesture (a scroll) to make many one undo step |
| `reset_rates` | `id`; optional `column` (its entries and those of its neurons and weights), with `neuron` (that neuron's and its weights'), with `input` (that weight's only). Without `column` clears every rate. Clearing nothing is not an error |
| `set_z` | `id`, `z` (list of numbers, `z_dim` long) |
| `add_cppn` | `above?` (a layer's id: right above it, in the group it is in; default: on top), `group?` (on top in that group; both work for every command that adds or pastes layers), `preset?` (a shape preset: `default`, `wide-narrow`, `bottleneck`, `soft`, `deep`, `zigzag`, `tiny` or `fourier`), `seed?`, `id?` (name the new layer, so later commands in a batch can refer to it) |
| `add_image` | `asset`, `above?` (default: on top), `id?` (as for `add_cppn`) |
| `add_pixels` | `above?`, `id?` (as for `add_cppn`): a pixel layer, empty and clear, to paint and fill. Saved with kind `pixels`; projects from before 0.3 (an image layer marked `paint`) open with theirs as pixel layers |
| `add_text` | `props`, `transform?`, `above?`, `id?` (as for `add_cppn`). `props` as for `set_text`; the layer's name follows its text until renamed |
| `set_text` | `id`, `props`: `text`, `font` (a family from `list_fonts`), `style`, `size` (pt at the document's dpi), `leading` (pt; null = auto, 120% of size), `tracking` (1/1000 em), `kerning`, `align` (`left`, `center`, `right`, `justify`), `color`, `stroke_color`, `stroke_width` (canvas px), `stroke_position` (`outside`, `center`, `inside`), `hscale`, `vscale`, `baseline` (pt), `caps`, `bold`, `italic`, `underline` (booleans; forced on any font: bold thickens every outline by 2% of the em each side, italic leans 12°, underline is a rule at the font's own underline position and thickness), `script` (`none`, `sub` or `super`: drawn at the font's OS/2 sub- or superscript size and lifted by its offset, else 0.65 of the size and a lift of 0.14 or 0.33 em), `box` (null for point text, or [width, height] in pt for a paragraph that wraps; lines that don't fit are kept and draw again when the box grows). One style per layer. Scaling through `set_layer` `transform` stays in the transform; only the app bakes an even, unflipped scale into the size (stretches and flips stay in the transform). `rasterize_layer` turns text into pixels |
| `duplicate_layer` | `id`; optional `copy` (a name for the copy, so later commands in a batch can refer to it; one already used is refused) and `above` (the layer it goes above; default: the one copied). A group is copied with all it holds, which keep their names; `members?`: {id: name for its copy} |
| `duplicate_layers` | `copies`: a list of {`id`, `copy?`, `above?`}, each as for `duplicate_layer` and made in turn. Where these layers read each other (a mask, an image input or a goal made from a layer) the copies read the copies; other layers are read as before. The reply lists every copy's id, in the order of `copies` |
| `remove_layer` | `id`; a group goes with all it holds |
| `rasterize_layer` | `id`: a CPPN layer or imported image becomes a pixel layer at the canvas's full resolution, looking the same, ready to paint. Keeps name, blend, opacity, effects, mask and target. Stops training on it |
| `apply_effects` | `id`: bake the layer's active effects into pixels at the canvas's full resolution (like `rasterize_layer`), then clear them. Keeps name, blend, opacity, clip, mask and target. Fails when there are no effects switched on. Stops training on it |
| `apply_mask` | `id`: bake the layer's mask into the alpha of its pixels, then remove the mask. The picture looks the same, unless the layer has effects that read around each pixel or follow its outline (Emboss, Drop shadow, Mirror): the mask used to cut their result, and they now act on the masked pixels. A pixel layer or imported image (which becomes a pixel layer) keeps its place and its pixels off the canvas; a CPPN, fill or text layer is rasterized first (like `rasterize_layer`), as is any layer whose mask is taken from a layer (frozen as it looks now). Effects stay live. Fails when the layer has no mask. Stops training on it |
| `merge_layers` | `ids`: these layers become one pixel layer at the canvas's full resolution, with their effects, masks, opacity, clipping and the blending among them baked in; one id merges that layer into the one below it, in its group. A group merges as one layer, and alone too: then it keeps its id, and its blend unless it was Pass through; hidden layers in it go, targets in it stay below it. Layers merged in a group stay in it, and its look is not baked in. The result is where the topmost was (layers in between end up below it), at 100%, with the bottom one's id and the topmost one's name (the lower one's when one id is given). Its blend is Normal, or the bottom one's when only that keeps the picture; masks, image inputs and goals that read any of them read it. Hidden layers stay, and so do targets picked along with layers of the artwork; targets alone merge into a target. Layers all clipped to one layer that is not merged give a clipped result, or one cut to that layer's shape if only that looks the same. The reply says when the picture changed (merged layers that blended with layers below them, for one). Refused when fewer than two of the layers show. Stops training on a merged layer |
| `merge_visible` | Every layer of the artwork that shows becomes one, as with `merge_layers`, named Merged. Hidden layers and targets stay |
| `stamp_visible` | `id?` (as for `add_cppn`): the same as a new layer on top, named Stamp, keeping the originals |
| `move_layer` | `id`, `index` (0 is the bottom). A group moves with all it holds. Where the index leaves a choice of group, the layer stays in the one it is in, or else goes in as few as it can: `move_layers` leaves no choice |
| `move_layers` | `ids`, and one of `above` or `below` (a layer's id: right beside it, in the group it is in) or `group` (on top in that group; `""` takes them out of every group). They keep their order, and a group moves with all it holds |
| `group` | `ids`: these layers into a new group at the topmost one's place; `id?` (as for `add_cppn`), `name?`. With `ids` empty, an empty group on top, or where `above`, `below` or `group` say (as for `move_layers`). Layers that are all clipped to one that stays out give a group clipped to it |
| `ungroup` | `id`: what the group holds takes its place. Its own opacity, blend, mask and effects go, and the reply says when that changed the picture |
| `transform_layers` | `ids` (layers and groups), and any of `scale` (one number, or [across, down] along the canvas's axes; negative flips), `rotate` (radians) and `move` [dx, dy], done in that order as one thing, `about?` a point [x, y] (default: the centre of the box around them all). For a group, what it holds changes, its image mask when linked, and its own `transform`, which only places its effects. A layer at an angle to an uneven scale is resized evenly |
| `place_layers` | `layers`: {id: {`tx`, `ty`, `rotation`, `scale_x`, `scale_y`}} and `masks?`: {group id: the same}: sets several placements as one edit. A group's own places its effects only: place what it holds as well. What the app sends for a drag; `transform_layers` works them out for you |
| `fold_group` | `id`, `folded`: how the Layers panel shows the group. Saved, but not an undo step |
| `add_effect` | `id` (the layer), `kind` (an effect folder name, e.g. `blur`), `at?` (position in the stack, 0 first; default the end), `params?`. Returns the new effect's id (`fx-` and six hex digits). The colour effects: `tone_curve` {`curves`: {channel: {`exposure` (stops), `contrast`, `levels`, `points`}} for channels `all` (first), `r`, `g`, `b`, `a` (transparency); `levels` is [in black, grey, in white, out black, out white] (grey a gamma from 0.1 to 10, 1 unchanged), applied after the exposure and contrast and before the points; each point is [x, y, l, r, ml, mr] in 0..1 with x rising, slopes ml/mr either side and handle lengths l/r (0 a sharp corner)}; `hue_saturation` {`hue` (degrees, −180 to 180), `saturation` (−1 grey to 1 twice as vivid)}; `invert` {`amount` (0 to 1)}. Projects saved before these existed (schema 3) load with their layers' colour settings as these effects at the start of the chain |
| `set_effect` | `id`, `effect`, `props`: `enabled`, `params` (merged into the effect's current ones). Each known param must have the right type: a number for an amount (held to its range and step), one of its choices, `#rrggbb` for a colour, `[x, y]` for a point, an object by channel for curves. A wrong type is refused; names the effect doesn't have are kept as they are. Angles and turns are radians (the app shows degrees); sizes are shares of the canvas's short side |
| `move_effect` | `id`, `effect`, `to` (the final position in the stack) |
| `remove_effect` | `id`, `effect` |
| `set_mask` | `id`, `mask`: {`asset` (an image) or `layer` (a layer's id, its own included: the mask is that layer's picture as it looks, live), `channel`: `alpha`, `luma`, `r`, `g` or `b`, `invert`, `linked`} or `null` to remove. Masks that would read each other in a loop are refused; painting on a layer's mask paints on an image copy of it |
| `set_mask_props` | `id`, `props`: `invert`, `linked`, `transform` |
| `paint` | `id` (none with `on`: `selection`), `points` [[x, y], …], `size` (diameter), `opacity?` (caps the stroke), `erase?` (removes pixels; on a mask, hides), `colour?`, `on?`: `layer` to paint on a pixel layer instead of the mask, or `selection` to paint on the document's selection, as Quick mask does (a stroke selects, with `erase` it takes away); `tip?`: {`shape`: `round`, `chalk` or `spatter`; `hardness` 0 to 1; `angle` in degrees; `roundness` 0.05 to 1; `spacing` 0.01 to 5 and `scatter` 0 to 4, both fractions of the diameter}, any field left out as the hard round tip; `flow?` (0 to 1, how much each dab adds; default 1); `seed?` (an integer for scatter, chalk and spatter); `selection?` keeps the stroke inside it. With a `tip` the stroke is dabs of it; without one it is the original line brush, softened by `feather?` (0 to 1). A pixel layer that was moved, scaled, turned or stretched stays where it is: where the stroke goes past its pixels, they grow (in the layer's own space, recorded as the layer's `frame`), and a dab is round on the canvas whatever the layer's stretch. Chalk's grain, spatter's drops and scatter lie along the canvas, not turned or flipped with the layer |
| `fill` | `id`, `on`: `layer` (a pixel layer) or `mask`, `colour` (`#rrggbb` or `#rrggbbaa`) or `gradient` {`kind`: `linear` or `radial`, `from` and `to` [x, y] in document coordinates, `stops` 2 to 16 of [position 0 to 1, colour] (any order: they are sorted; the UI's gradient strip sends them)}, `opacity?`, `selection?`. On a mask the fill's brightness is how much shows. A pixel layer that was moved, scaled or turned stays where it is and keeps its pixels off the canvas; its pixels grow to cover what the fill reaches on the canvas (its `frame`, the box [x0, y0, x1, y1] its pixels cover in its own units, records that) |
| `clear` | `id`, `on`: `layer` or `mask`, `selection`: clears those pixels, or hides that part of the mask. A layer with no pixels of its own (a CPPN, text, an imported image) is always hidden there through its mask (made if it has none), so it stays live. A moved layer stays where it is, and its pixels off the canvas are kept |
| `paste_layers` | `above?` (a layer id; default: on top). Adds what was last copied in the app: whole layers (with their weights, original, training and mask; copying is not a command, so the MCP tools cannot copy), or pixels copied from inside a selection, as a new pixel layer where they were. One undo step |
| `set_train` | `id`, `props`: `objectives`, `lr`, `resolution`, `optimizer` (`adam`, `sgd`, `muon`, `madam` or `langevin`), `adam_momentum` (default 0.9), `sgd_momentum` (0), `muon_momentum` (0.95; each 0 to 0.999), `temperature` (`langevin`: noise per step, 0 to 4, default 0.25), `weight_constraint` (`none`, or `singular`: every weight matrix keeps its original's singular values), `constraint_strength` (0 to 1, default 1; lower lets them stray), `lr_decay`, `decay_every`, `warmup` (steps a run from the start climbs to `lr` over; 0 = none; new layers 100), `schedule` (`cosine`, falling to `lr * lr_end` at `max_steps`, or `step`; without `max_steps` both use `lr_decay`), `lr_end` (0 to 1, default 0.1), `clip_norm` (the whole gradient clipped to this length with `clip_grad_norm_`; 0 = off; new layers 1), `ema` (previews and the kept result use the weights averaged over recent steps, each step moving the average `1 - ema` of the way; 0 = off, below 1), `first_lr` (the Fourier features' and first layer's rate as a share of `lr`, above 0 to 10, default 1), `fourier_anneal` (steps over which Fourier waves other than `classic` fade in, coarsest first; 0 = all at once, the default), `grad_norm` (each tensor's gradient rescaled to unit size every step; not clipping), `through_effects` (default true: training compares the layer after its effects; false trains the plain layer; effects marked `skip` are left out and `soft` ones use a stand-in either way), `z_noise`, `coord_noise`, `mask_aware`, `preview_every` (steps between previews), `sampling` (where a step looks, called Area in the app: `grid` Canvas, `area` Target, `scatter` Scattered or `patches` Patches; new layers `area`, files saved before it existed `grid`. Goals that cannot be scattered (structure, blurred copies, more than one scale) use the grid fitted to the target under `scatter`), `emphasis` (0 to 1), `points` (per step; 0 = as many as the grid), `patches` (how many, 1 to 64), `patch_size` (pixels along a side, 16 to 256), `patch_min` and `patch_max` (how much of the canvas a patch covers, as a share of its short side, 0.02 to 1), `drawn_patches` (up to 32 outlines, each a list of 3 to 512 `[x, y]` points in document coordinates, looked at every step besides the random patches; only the pixels inside count), `whole_canvas` (patches: whether the even grid over the whole canvas counts too, default true), `max_steps`, `rates` (learning rates of parts of the network: set them with `set_rate` and `reset_rates`); `trainable: "freeze_readout"` (old files too) becomes a frozen entry on the last column, which follows it when the layer count changes. Files saved before `warmup`, `schedule`, `clip_norm` and `first_lr` existed load as 0, `step`, 0 and 1, and train as before |
| `set_canvas` | `props`: `width_px`, `height_px`, `dpi`, `background`; `layers`: `fit` or `keep`; `offset?` `[x, y]` (with `keep`): where the new canvas's top left lies on the old one, in whole pixels, so its edges move and the art stays; without it `keep` is about the centre |
| `set_selection` | `selection` (a selection, or null for none), `label?` (the undo step's name, e.g. `New selection`, `Subtract from selection`, `Deselect`; default `Select`). The app's marquee selection, kept in the document (`selection` in `get_document`) so that each change to it is an undo step; it does not limit other commands, which take their own `selection` |
| `select_pixels` | `id`, `on?`: `layer` (default: what the layer shows by itself, with its mask and effects, whatever its opacity, blend mode, visibility or clipping) or `mask`, `mode?`: `new` (default), `add`, `subtract` or `intersect` (with nothing selected, each makes a new selection). Makes the selection from those pixels, each selected as strongly as it is opaque; on a mask, as strongly as it reveals. An empty layer leaves the selection as it was, and the reply says so |

### Groups

A group is a layer of kind `group`, listed right after the layers it holds, each of which has its id in `group`. Groups may hold groups, up
to 10 deep. `set_layer`, `add_effect` and `set_mask` work on it as on any layer, but `transform` does not (`transform_layers`): a group's is where its effects are placed. `blend` starts
as `pass_through`: what it holds blends with everything below, and its opacity and mask fade that in. On any other mode, with
active effects, clipped, or with layers clipped to it, the group is composited by itself and drawn as one picture
(`pass_through` is then `normal`). As `target` it takes all it holds along. Masks, image inputs and goals (`layer`) can read a
group wherever they read a layer, unless it holds the layer that reads it. A mask set on a group is `linked` unless you say
otherwise: it moves with what the group holds. A file with groups does not open in 0.3.1 or earlier.

A `selection` is a marquee: {`shape`: `rect` or `ellipse`, `box`: [x0, y0, x1, y1]} in document coordinates; or it is made of pixels: {`shape`: `pixels`, `asset`: a grey image in the project, `box`: where that image lies}, where white is selected and grey is partly selected. `select_pixels` and `paint` make those; pass one on to `paint`, `fill` or `clear` as it is in `get_document`. A project saved with one needs CPPN Studio 0.3.2 or later. It can carry `more`: further shapes, each with `op` `add` (the stronger of the two at each pixel) or `subtract`, taken in order, and `invert`: true to select everything else. Any shape may carry `matrix` [a, b, c, d, e, f], which places it (x' = a x + c y + e, y' = b x + d y + f): the app sets it when a selection turns with its layer.

Brush tips the app offers (`tip` and `flow` for `paint`; spacing is what keeps a round stroke smooth):

| Tip | `tip` | `flow` |
|---|---|---|
| Hard round | `round`, hardness 1, spacing 0.04 | 1 |
| Soft round | `round`, hardness 0, spacing 0.04 | 1 |
| Airbrush | `round`, hardness 0, spacing 0.05 | 0.08 |
| Flat | `round`, hardness 0.8, roundness 0.3, spacing 0.04 | 1 |
| Calligraphy | `round`, hardness 1, angle 45, roundness 0.15, spacing 0.03 | 1 |
| Chalk | `chalk`, hardness 0.6, spacing 0.06 | 1 |
| Spatter | `spatter`, hardness 0.9, spacing 0.6, scatter 0.4 | 1 |

Coordinates: the canvas spans x from −aspect to aspect and y from −1 to 1, where aspect is its
width divided by its height. `rotation` is in radians. Changing `widths` or other shape settings
restarts a layer's weights from its seed.

`activation` is `tanh`, `sine` (SIREN) or `mfn` (a multiplicative filter network: each layer
times sin of a linear map of the inputs; `first_omega0` sets the filters' overall frequency). New
networks start at `first_omega0` 15; a file without it reads 30, the old default. On a tanh network, `activations` lists each layer's
activation, the input sum first; layers it does not reach are `none`, then `tanh`. Each is one of
`none` (linear), `tanh`, `sin`, `cos`, `abs`, `sigmoid`, `gauss` (exp(−u²)), `gabor` (the real
WIRE wavelet, cos(4u)·exp(−u²)) or `finer` (sin((|u|+1)·u)). Changing them keeps the weights.

### Training objectives

Each objective has an `id`, a `kind`, a `weight` and `enabled` (default true).

| Kind | Fields |
|---|---|
| `image` | `source`: `image` (with `asset`), `layers` (the target layers), `layer` (with `layer`: an id), `original`, or `vignette` (with `size`, `softness`); `channels`: letters of `rgba` to train, default all the layer has (`a` aims at the target's transparency, or its brightness when it is opaque); `outside`: `free` (default: alpha is unconstrained where the target is empty), `clear` (transparent there) or `fade` (opaque on the target, fading out around its outline over `feather`, starting `edge` from it; both fractions of the canvas height); `metric` (Match in the app): `mse` Colour, `luma` Brightness or `ssim` Structure; `match_contrast` (standardise brightness and contrast of both before comparing; not with `ssim`); `fit`: `cover`, `contain` or `stretch`; `detail` (1 matches every pixel, less only the layout); `error`: `squared` (default) or `absolute` (Charbonnier: sharper edges); `scales` (1 to 4: also compare blurred copies, each half the size; above 1 keeps the even grid, not scattered points); `mix_pixels` (default 1), `mix_gradient` and `mix_laplacian` (default 0), each 0 to 2: how much the comparison by `metric`, the change from pixel to pixel and the finest lines count, for the colours only (transparency trains as before); `mix_size` (0.002 to 0.05, default 0.005: how wide the last two read, as a share of the canvas's short side). With a gradient or Laplacian the goal keeps the even grid, not scattered points, and the file does not open in 0.3.2 or earlier |
| `style` | `source`: `image` (with `asset`) or `original` (the layer's own look before training); `style_weights`; `style_scale` (0.1 to 4: how big the texture comes out); `style_colour` (0 to 1: how much colour counts) |
| `spectral` | `source`: `image` or `original`, or `spectrum`: `slope` with `beta`; `band_low`, `band_high` (0 to 1, coarsest to finest detail compared); `spectrum_colour` (compare each of R, G, B, not only brightness) |
| `map` | `source`: `image` (with `asset`), `layers`, `layer` or `original`; `map_from`, a quality of the target, and `map_to`, the layer's quality trained to follow it: each `brightness`, `colour`, `saturation`, `a`, `edges`, `detail`, `r`, `g` or `b`; `map_invert` (high where the target is low); `map_local` (compare within a neighbourhood of each pixel, not over the whole picture) and `map_size` (its width, 0.02 to 0.5 of the canvas's short side). Only the pattern of highs and lows counts, not the levels. A file with one does not open in 0.3.1 or earlier |
| `anchor` | none: keeps the weights near the original |
| `range`, `smooth`, `l1`, `l2`, `neurons`, `wiring` | none: regularisers, which act on the network and not on its picture. `range`: a cost where a neuron's input passes the bend of its activation (2 for tanh, gauss and gabor, 4 for sigmoid, none for the others) or an output nears its extreme; `smooth`: each neuron's change from pixel to pixel, against its spread; `l1`, `l2`: the mean size, or squared size, of the weights between neurons; `neurons`: group lasso over each neuron's weights in and out; `wiring`: L1 times the distance between the two neurons' places in their layers. `weight` 1 is a good start for `range` and `smooth` and gentle for the rest. They have no aim picture or chart. A file with one does not open in 0.3.3 or earlier |

The style objective needs torchvision's VGG19 weights, which torch downloads (548 MB) the first time.
