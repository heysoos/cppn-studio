# Using the app

## Starting

```powershell
uv run cppn-studio app [project.cppn]
```

`--browser` opens the UI in your web browser instead of a window. `--no-window --port 8765` only
starts the engine, which answers this computer only. If the app cannot start, the reason is shown
and written to `.cppn-studio/app.log` in your home folder. Unsaved work is autosaved every two minutes
and offered back after a crash.

## Values

Every value is a one-line meter.

| Action | Result |
|---|---|
| Drag the row | change it (Shift for fine steps) |
| Click the number | type a value |
| Right-click | reset |
| Alt-click | lock: Randomise and presets leave it alone |

Point at a setting in the side panel to read what it does in the help bar along the bottom of the
canvas, above the status line; its last line says how to use it, with keyboard keys drawn as
key caps. While a layer or the canvas is being transformed, it shows the keys for that. The layer list, the top bar, the tools and dialogs show their help there too. Windows
(the palette, All effects, dialogs) move by their title bar, reopen where you left them, and a
double-click on the bar centres them again.

## History

The clock beside undo and redo names the last edit. Click it for the ten steps around it, newest first;
undone steps are faded above the current one, and the same edit made to the same layer several times
running is one row (*Paint ×3*). Click a step to go to it, or use Up, Down and Enter; Esc closes the list.
Later steps can still be gone back to until the next edit.

**All…** opens the History window, which has every step on its own row with a picture of the document as
it was just after it. It moves by its title bar and resizes from its corner, and can stay open while
you work; **All…** also brings it back when it is nearly off the screen. The pictures are drawn while the app has nothing else to do, never during training.

The last 200 steps are kept. Opening or starting a project empties the history; it is not saved in the
file. Going to another step during training ends the run, which becomes a step of its own, as undo does. Undone steps cannot be gone to during training:
ending the run deletes them.

## Layers

- Add CPPN, image (several at once) and pixel layers (**+ Pixels**, an empty layer to paint on). Drag to reorder, double-click to rename.
- **Solo**: each layer row has a solo dot between the eye and the target. Soloed layers are the only ones on the canvas, even if they are hidden or targets; solo several at once, or drag down the dots to solo a run of layers. Press Esc to end every solo. Solo is a way of looking: it changes nothing in the project or the export.
- The layer being trained carries a Training tag, and Stop training appears at the top of the panel while a run is going, with an arrow beside it that selects the training layer and opens its Train tab. One layer trains at a time.
- Colours and gradients are laid down with the **Fill** tool (G) on a pixel layer. A project from an earlier version opens with its fill layers turned into pixel layers that look the same, and its paint layers are pixel layers.
- Shift- or Ctrl-click selects several; moving, scaling, rotating and layer settings apply to all of them.
- Drag down the eye or target column to switch many layers at once.
- Right-click a layer for its menu: **Add mask** (or, once it has one, **Paint mask**, **Show mask** / **Hide mask**, **Apply mask** and **Delete mask**), **Clip** / **Release**, **Turn off effects** / **Turn on effects** (layers with effects), **Select pixels**, **Rasterize** (live layers), **Convert** between point and paragraph text (text layers), **Group** (and, on a group, **Ungroup**), **Merge**, **Merge visible**, **Stamp visible**, and **Delete layer** (Delete), which deletes every selected layer. A clipped layer shows only where the layer below it does. Esc closes the menu. Deleting a layer selects the one below it.
- **Groups** hold layers, and other groups, up to 10 deep. **Ctrl+G**, or the folder button, puts the selected layers in a new one; with none selected it is empty. **Ctrl+Shift+G** takes them out again and drops the group's own blend, opacity, mask and effects; a note says so if that changed the picture.
  - The arrow beside the folder folds the group (Alt-click: the groups in it too). Drag rows onto a group to put them in, or between rows: the line's indent and the lit folder show which group they land in. Under a group's last layer, pull left to come out of it. Several selected layers drag together, and Esc drops nothing.
  - A selected group moves, turns, scales, copies, merges and deletes with all it holds. With the Move tool, press a layer in it to drag the whole group; its transform box goes round what its layers show.
  - **Pass through**, a new group's blend, mixes its layers with what is below as if they were not grouped; its opacity and mask then fade all of them together. On any other blend they are first made into one picture, which then blends as a single layer does. Effects, or clipping, need that one picture too: Pass through is then greyed out and reads Normal.
  - The eye, solo dot, target, mask and effects of a group act on everything in it. Its effects follow it as it moves. A mask, image input or training goal can read a group as it can a layer, except one it lies in.
- **Merging** makes one pixel layer at the canvas's full resolution, with effects, masks, opacity, clipping and blending among the merged layers baked in. **Merge** (Ctrl+E) takes the selected layers, or a single one and the layer below it, or a group by itself; **Merge visible** (Ctrl+Shift+E) takes everything showing; **Stamp visible** (Ctrl+Alt+Shift+E) puts the same on top as a new layer and keeps the originals. Each is one undo step, which brings every layer back with its weights and training.
  - The result lies where the topmost merged layer was; layers in between that were not selected end up below it. It takes the topmost one's name, or the lower one's when a single layer is merged down. Its opacity is 100% and its blend Normal, unless the picture stays the same only on the blend mode of the bottom merged layer: three layers on Multiply become one on Multiply.
  - While a merge runs (**Merging…** on a big canvas) the layers going into it cannot be changed, and layers cannot be reordered. The other layers can be edited, and an export waits for the merge to end.
  - Hidden layers stay, and so do targets, unless only targets are selected: they merge into one target.
  - Merging a layer without the ones clipped to it leaves them clipped to the result. Layers merged that are all clipped to one other layer stay clipped to it where that looks the same; otherwise the result is cut to its shape.
  - A mask, image input or training goal made from a merged layer reads the result.
  - A flat picture cannot hold everything: a layer on Screen over one on Multiply blends with everything below, and no single layer does both. A note says when the picture changed; Merge visible avoids it.
- Undo says what it undid: Show layer / Hide layer, Make target / Remove target, Clip / Release clip, Effects on / off. A change to several layers is named in the plural.
- Messages: a note closes by itself or with a click; an error stays until you press **Dismiss**. Failed edits and pictures that are not worth interrupting you are written to `logs/errors.log` in the app's home folder. When a part of the window crashes, a note with **Try again** takes its place, the rest goes on working, and the error goes to the same file.
- A mask's **Source** (Layer tab, Mask) is a row of tiles: **None**, **Image**, **Pixels** (switches on the mask brush to paint the mask) or **Layer** (another layer or this one, picked from a row of chips), read through its **Alpha**, **Light**, **R**, **G** or **B**. A layer's mask stays live: a CPPN source follows its network as it trains. Painting on such a mask turns it into pixels first; undo brings the link back.
- CPPN and imported image layers are live: their pixels come from their settings, so the brush paints only their mask. **Rasterize** (right-click, or the brush bar when Pixels is picked) turns one into a pixel layer you can paint, looking the same; undo brings the live layer back. **+ Layer above** paints on a new layer instead.
- What the brush paints follows the thumbnails: click a layer's picture to paint its pixels, its mask thumbnail to paint the mask (the one painted is outlined). Alt-click the mask thumbnail to see the mask alone; the overlay shows it in red over the artwork. B on a live layer paints its mask.
- A target layer is left out of the artwork and the export; it is what other layers train toward. Any kind of layer can be a target: its row keeps its kind tag (CPPN, Image, Pixel, Text) with a red **Target** tag beside it, on a red tint. A target works like any layer of its kind: move it, transform it, paint it, add effects, and edit target text on the canvas (where the view shows it: Both or Targets).

## Painting

- The **brush** (B) and the **eraser** (E) share one tip. Their bar sits along the top of the canvas.
- **Tips**: hard round, soft round, airbrush, flat, calligraphy, chalk and spatter, as small pictures of a stroke. Right-click the tiles for the hard round tip.
- **Size**, **Hardness** (how much of the tip is solid before it fades), **Opacity** (the most a stroke covers, however often it crosses itself) and **Flow** (how much each dab adds: the airbrush's low flow builds up where you go over it again).
- **Tip** unfolds **Spacing** (the gap between dabs), **Angle** and **Roundness** (a flat or slanted tip) and **Scatter** (dabs land off the line).
- On pixels the brush paints the front of the two colours at the foot of the tool bar (the same pair the fill, gradients and new text use): click a swatch for the **colour window** (see below), X or the arrow swaps them, D or the small pair sets the default colours (white over black). On a mask the swatches show white (Reveal) and black (Hide) instead. The **Recent** row (in the colour, gradient and layer palette windows) holds the colours you have painted with or applied: click one to use it. The eraser removes pixels. Alt-click (brush or fill) picks the front colour from the canvas; Shift-click draws a straight line from the last dab. On a CPPN, image or fill layer the brush and fill paint on a new pixel layer above it (the bar says so).
- **The colour window** is the same for every colour: the two paint colours, gradient and palette stops, effect colours, text fill and stroke, and a new document's background. It has a saturation/value square, a hue strip, an eyedropper, hex, the Recent row, and sliders folded under **HSV** and **Evenlab**. Evenlab's Lightness, Saturation and Hue keep a colour as bright when its hue turns, with the same contrast; Saturation is a share of the most a screen can show there, so every setting is a real colour. The colour changes live, on an undimmed canvas. A hex may end in two digits of transparency for text (`#rrggbbaa`; six digits leave it as it is, `ff` makes it solid); other colours take the first six. Enter applies it, as one undo step; Esc goes back to the colour from before and leaves no step. Right-click a swatch to reset it (a stop goes back to its colour from when the window opened).
- **Alt is its eyedropper**: hold Alt, press and drag, and the colour follows the pointer; release to keep it, Esc during the drag goes back to the colour before the press. On the canvas it takes what you see, over the document's background; it also reads the app's own pictures and plain areas. Where there is no colour to read (a transparent part, a gradient, beside the document) it keeps the last one and says "No colour". The eyedropper button picks one colour anywhere on the screen, where the browser or window supports it; otherwise it picks once inside the app.
- The **Eyedropper** tool (I) takes a paint colour straight from the canvas: click or drag for the foreground colour, with Alt for the background colour. It reads as Alt does in the colour window, keeps the old colour where there is none to read, and Esc during the drag brings it back. The colour joins the Recent row on release; it stays the tool until you pick another.
- On a mask the bar is shorter: **Hide** or **Reveal** (X swaps), four tips, Size, Hardness, Opacity, and how the mask is shown (**Overlay**, **Result**, **Mask only**). The eraser hides.
- While you draw, the canvas shows the stroke dab for dab as the engine paints it.
- The **marquee** (M) selects a **Rectangle** or an **Ellipse**: Shift makes it square, Alt draws it from the centre. With a selection, Shift-drag adds to it, Alt-drag takes away, and a drag inside it moves it (as do the arrow keys, Shift for 10 px); the bar has the same New / Add / Subtract. Ctrl+A selects all, Ctrl+Shift+I inverts, Ctrl+Shift+D brings the last selection back. The brush, the eraser and fill stay inside it. A click, Ctrl+D or Esc deselects. The selection is part of the project: it is saved with it, and undo and redo step through it (New selection, Add to selection, Subtract from selection, Move selection, Select all, Deselect, Reselect, Invert selection).
- **Ctrl-click a layer's thumbnail**, or a group's folder, to select its pixels: what it shows by itself, with its mask and effects. Ctrl-click a mask's thumbnail to select what the mask reveals. With a selection, Ctrl+Shift adds, Ctrl+Alt subtracts, and Ctrl+Shift+Alt keeps only where the two meet. The layer you were on stays selected. Half-transparent pixels are half selected, so painting, filling, deleting and copying follow soft edges; the outline runs where pixels are 50% selected. To cut letters out of a layer of colour: Ctrl-click the text's thumbnail, Ctrl+Shift+I, add a pixel layer, fill it, and hide the text.
- **Quick mask** (Q, or its button under the colours) paints the selection with the brush. Red covers what is not selected: **Add** clears it and **Subtract** (or the eraser) puts it back, soft where the brush is soft. X switches between the two. **Mask only** shows the selection by itself, white on black, and **Invert** swaps it. Fill and the marquee work on the selection too. **Done**, Q or Enter leaves with the selection outlined; Esc leaves and puts back the selection you started with. Each stroke is an undo step. Your tool and brush come back when you leave, and picking another tool or layer leaves too.
- With a selection, **Ctrl+C** copies the pixels inside it of the selected layer as it looks (its effects and mask, at the canvas's resolution; its mask's when the brush is on the mask), and **Ctrl+Shift+C** copies everything that shows (without a selection, the whole canvas). **Ctrl+V** pastes them as a new pixel layer above the selected layer, where they were. **Ctrl+X** copies and then empties the selection; so does **Delete**, without copying. A pixel layer loses those pixels; a CPPN, text or imported image is hidden there through its mask, so it stays live. Without a selection Ctrl+C and Ctrl+V copy and paste whole layers. An image copied in another app pastes as a new image layer. Each paste, cut or delete is one undo step.
- **Fill** (G) works on pixels or a mask like the brush. **Colour**: a click fills all of the layer, or the selection, with the front colour. **Linear** and **Radial**: drag a line and the front colour fades into the second along it, or around its start; the strip in the bar shows the colours: click it for the gradient window (presets, harmonies, cosine waves, up to 16 stops; right-click the strip to go back to foreground → background); the canvas shows the gradient while you drag, and Shift snaps its angle to 15° steps. On a mask it fills with Hide or Reveal.

## Network

The tab shows one section at a time, picked from the rail at its left: **Overview**, **Inputs**, **Output**, **Arch.** (architecture) and **Weights**. Up and Down move along the rail; the tab remembers the last one.

- **Overview**: the network diagram, the input and latent scales, the **seed**, **Randomise** (new values for everything that is not locked) and **Variations**, then the **Presets**: thumbnails of the selected layer in each preset's network. Save your own. Applying one over a trained layer asks "Apply preset <name>?". Clicking a pill in the diagram (an input, the latent, a layer) opens its section.
- **Inputs**: up to eight formulas over `x y r a`, with thumbnails, and the **input scale** (how far the coordinates reach). **+ Image** beside **+ Input** feeds a picture in too: an imported image or another layer as it looks, live. Read it as **Grey** (one input), **RGB** (three) or **RGBA** (four). Image inputs are coral, formulas teal, here and in the diagram. **Fourier features** and the **Latent** sit under the inputs. **Editor** opens the inputs in a larger window, with the helper functions (click one to insert it at the cursor), **Randomise picks from**, Fourier features and the latent beside them; Esc closes it.
- **Architecture**: one width per layer and an activation for each, drawn as its curve: tanh, sin, cos, abs,
  sigmoid, gauss (a bell: soft blobs), Gabor (a ripple under a bell) and FINER (a wave that speeds up
  away from 0: fine detail), or linear. **Activation family** swaps them all for **Sine (SIREN)**
  (First ω₀ starts at 15 in new layers) or **Filters (MFN)**, which multiplies a sine wave of the
  inputs into every layer: crisp interference that grows finer with depth (**Frequency** sets how
  fast).
- **Fourier features** (under Inputs, tanh only) show example waves. **Waves** picks how they are drawn: **Classic** (the original: mostly broad, a few very fine), or one set of waves with cos and sin of each, as in Tancik et al.: **Gauss** (every direction, around the scale), **Even** (spread evenly up to it), **Grid** (along each input: plaids) or **Octaves** (every direction, as many at each octave: natural texture). Outside Classic, **Feature scale** counts cycles across the canvas, and **First layer rate** (Train) sets how fast the waves themselves learn.
- **Outputs** is the colour model, as tiles (RGB, HSV, OKLab, Evenlab, **Palette**), plus an **Alpha** switch that adds transparency to any of them. HSV's hue wraps all the way round the wheel. OKLab gives even-looking, vivid colours; what falls outside what a screen shows is brought in without turning its hue. [Evenlab](https://meetevenlab.vercel.app) (by @XorDev) is close to it, with one lightness equally bright in every hue. **Palette** reads one output through a strip of colours; click the strip for the palette window: presets, a harmony wheel, cosine waves, colours picked from a picture, and the stops themselves. **Loop** wraps the value so the last colour blends back to the first; **Mix** blends in RGB, OKLab or Evenlab, whose blends are softer and greyer. The window edits live and is one undo step; Cancel (Esc) restores the palette. Projects with an RGBA output open as RGB with Alpha on, and look the same.
- **Latent**: a circle with one spoke per value (below 0 inside the
  dashed ring): drag across the spokes to set the values the stroke crosses; right-click a dot resets
  it. After a layer trains, the values it trained with show faintly, and the hooked arrow snaps back
  to them.

## Weights

- **Weights** (Network tab): choosing it on the rail opens the weights drawer under the canvas
  (**Hide weights** or its × closes it). At the top, **New seed** and **Show weights**, then a
  histogram of every weight. For tanh networks, the pad sets the weight and bias spread (σw, σb)
  beside a preview that follows it as you drag, and the tiles below pick how the starting weights
  are drawn: **Classic** (the original look; old seeds stay the same), **Normal**, **Orthogonal**,
  **Student-t**, **Sparse**, **Xavier** and **Kaiming**, each a picture of this layer drawn that
  way, shaped like the canvas.
- **Per group**, folded under the tiles, draws each part of a tanh network its own way: **Inputs**,
  **Latent**, **Hidden**, **Biases** and **Readout**. Pick a group in the diagram or the list; its
  weights light up there and in the histogram at the top. Drag a mark on its histogram to set the
  spread (the picture follows), pick a distribution (Uniform, Normal, Student-t, Sparse or
  Orthogonal; the first three for biases), and divide the spread by 1, √in or √avg for the layer's
  size. A dot marks a changed group: right-click resets it, on the card's title all of them. The
  other groups' weights stay as they are, the pad scales only the groups not changed, and a click on
  a draw tile sets every group again. While a group is changed the **Custom** tile is lit; otherwise
  a click on it opens Per group. Esc cancels a mark's drag. With several layers selected, a change
  goes to that group on each. A project with changed groups does not open in 0.3.1 or older.
- The chip in the section's header says where the weights stand (Seed, Preset, Trained, Edited,
  Training); the icons beside it put them back to the seed, the preset or where training stopped.
- **Show weights** opens a drawer under the canvas with the whole network: **Weights** (red above
  zero, blue below), **Change** (how far each has moved; green and purple) and **Gradients**
  (how hard training pushes each; ochre and teal). The colours are colourblind-safe and fade out
  near zero. Under the histogram and the gradient share, a trace plots the change or the push
  against the training step, for whatever you point at, or the whole network. Drag a neuron to scale its weights (below zero flips them); click it to edit its
  weights and bias one by one; right-click restores. Editing weights stops a running training.
- **Learning rates**: in Gradients, drag up or down (or scroll) on a column, a neuron, or one of
  a picked neuron's links to set its rate relative to the layer's. Alt-click freezes it,
  right-click resets it. Pink is faster, violet slower, grey hatched frozen. The Train tab's
  Learning section has **Change learning rates** (opens this view), **Reset rates** and an **N custom**
  chip. Freezing the Out column keeps the colour layer fixed. Changes apply to a running training
  at once.
- Opening or closing the drawer keeps the canvas where it was: a fitted view stays fitted, a zoomed one stays put.
- While the drawer is open, training records gradients and traces (a few percent slower).

## Train

Start, the loss chart and **Run** stay on top; the rail at the left picks **Goals**, **Learning**, **Warmup** (warmup and gradients) or **Sampling**.

- **+ Goal** asks what to match (**Image**, the layers marked as **Targets**, another **Layer**, or this layer's **Original** from before training) and, with the switch under it, how: **Pixels**, **Style** (texture and colour), **Detail** (the spectrum) or **Map**. **Style** matches texture and colour, not layout (as the VGG19 image network sees them): its **Scale** sets how big the texture comes out, **Colour** how much its colours count (the target's picture shows both), and **Texture sizes** how much each size of texture counts: pointing at one draws the square it looks at on the target. **Detail** matches how much fine and coarse detail there is (the power spectrum), not where: **Coarsest** and **Finest** set the range compared, **In colour** compares each channel. **Map** makes one quality of the layer follow one of the target, such as the target's brightness as the layer's detail: **Target** and **Layer** choose the two, **Invert** swaps high and low, **Local** compares within a neighbourhood as wide as **Size**. A project with a Map goal does not open in 0.3.1 or older. **Falloff** asks for detail that thins out like natural pictures. **Vignette** and **Weight anchor** (keep the network near its starting weights) match nothing. Click a goal's tile to see its settings; right-click it to remove it. Every card is laid out alike: the target's picture, then the settings, then charts of the layer (below the line) against what it aims for (above it); point at a chart to read its values. For **Pixels** the chart is a histogram of each colour it trains (R, G, B and A drawn together; **Brightness** one of brightness) and, for **Structure**, of edge strength from flat to sharp, the opacity or brightness from the middle out for **Vignette**, the power at each detail size for **Detail** (drag its two handles to set **Coarsest** and **Finest**), how different the texture is at each size and the **Main colours** of both for **Style**, and the spread of the weights and how far each layer's have moved for **Weight anchor**. **Style** and **Detail** also have a histogram of tones. The charts update while the layer trains. A target's empty parts count as black for **Style** and **Detail**, and its faint parts at full strength; their charts count them so too. Before the first run an **Original** goal shows the layer as it is now; the original is kept when training starts. **Structure** compares edges and light and dark; where its target is see-through, edges are measured against what the layer draws there, so dark text trains as well as light text.
- **Regularisers** (at the end of the **+ Goal** menu) act on the network and not on its picture, so add them beside a goal that has a target. **Range** keeps each neuron off the flat ends of its activation, where it stops learning; it leaves waves (sin, cos, finer) and abs alone, which have none, and also holds the output colours just short of their extremes. **Smooth** makes each neuron change gently from pixel to pixel. **L1** pulls all weights toward 0 alike, so small ones vanish; **L2** pulls large ones hardest. **Whole neurons** pulls each neuron's weights down together, so weak ones go quiet. **Wiring** is L1 where a weight costs more the further apart its two neurons sit in their layers. Each has a **Strength**. At 1, Range and Smooth are as strong as in our tests, and the other four are gentle: at 3 or more they make tidier neurons but a less exact picture. The four leave biases, the latent's weights, Fourier features and the filters of a Filters (MFN) network alone. The four take almost no time; Range and, more so, Smooth make steps slower. A goal that is off or at 0 costs nothing. A project with one does not open in 0.3.3 or older.
- When no run is going, the total and each goal's loss show the last values the layer reached.
- **R G B A** on an objective chooses which of the layer's outputs it trains. Two objectives can aim different outputs at different things: colour at one picture, transparency at another.
- A layer with **Alpha** on (any colour model) becomes opaque where its target is. **Outside target** sets what its alpha is trained to elsewhere: Ignore (unconstrained), Transparent, or Feathered (a fade around the target's outline, with a width and an edge shift). **Vignette** fades toward the canvas edges: transparency on an RGBA layer, otherwise brightness. Its **Channels** row can put it on any of them, a plain black-and-white vignette or one on red, green or blue.
- **Keep the original**: hold on to the layer's look from before training, by style, by weights, or both.
  Update replaces the kept original with the layer as it is now.
- **Area** (under Sampling) chooses where a step compares the layer with its targets. Canvas is an even grid over the whole canvas. Target, the default, fits that grid to the part the image goals cover, so a cut-out is seen more closely; without an image goal it is the whole canvas. Scattered draws new points every step where the goals ask for something, so the layer also learns the target between the grid's pixels; Emphasis on detail sends more points to edges and texture, and Points per step trades speed against a noisier loss (a slider that ends at what fits in video memory with the layer's network; Same as the grid follows the even grid's count). Goals that compare whole pictures (structure, style, spectrum, layout) use the grid fitted to what they cover. Patches looks at the whole canvas on the grid and, every step, at a few close-up squares cut where the image goals have detail; every image goal is compared on them too, structure and layout included. A step's patches never overlap. Smallest patch and Largest patch set how much of the canvas they cover, and each patch picks a size in between; Patch resolution is the pixels every patch is drawn at, so a smaller patch looks closer. The patches are shown under the Sampling picture: each one's target and, while the layer trains, what the layer makes there. The yellow **+** at the end of the strip draws a patch of your own: outline any shape on the Sampling picture (Esc cancels). Every step looks at it, and only inside it counts; drawn patches are outlined in yellow, come first in the strip, and each has a × to remove it, with **Clear** for all. **Whole canvas** (on by default) keeps the even grid in every step; off, only the patches count.
- Settings can be changed while training runs. Each run is one undo step, in the history where it began: Ctrl+Z during a run stops it and takes back what you did while it ran (a stroke, a setting) first, then the run. So can the network's latent scale, input scale, activations and output colours: the picture jumps, and training then pulls it back toward its goals. Changing the network's shape, inputs or latent size ends the run but keeps the trained weights that fit: new neurons and inputs start silent, and a layer added at the end starts as a pass-through. A new seed, activation, frequency or starting-weight setting rerolls a trained layer, after asking.
- A heavy step (many points or patches, a high resolution, a large network) that does not fit in the free video memory is worked through in chunks instead of stopping or crawling. Between chunks the canvas can redraw, and an edit makes the step give way. A step that fits is taken whole, which is fastest.
- An image goal's **Loss terms** fold sets what counts as a match. **Pixels** is the comparison Match names. **Gradient** matches how the target changes from pixel to pixel: outlines and shading, whatever the colour. **Laplacian** matches the finest lines and texture. Pixels with some Gradient keeps the colours and sharpens the edges; Pixels at 0 with the others up draws the target in colours the network picks. **Edge size** sets how wide the two read, with a picture of the target's edges beside it. A slider at 0 costs nothing. Opacity is trained as before, and with Gradient or Laplacian up a goal trains on the grid, not on scattered points.
- An image goal's **Errors and scales** fold: **Absolute** errors keep edges sharper than **Squared**; **Scales** also compares blurred copies, so the layout counts more.
- **Learning** opens with a histogram of the gradient's sizes (log scale, averaged over recent steps): before clipping above the line, after it below, and the share of steps that were clipped. It shows the layer's last run; the gradient share by layer is in the weights drawer's **Gradients**.
- **Optimiser** sets how each step is taken; it can be changed during a run (the learning rate then climbs back over 50 steps). **Adam** is the usual choice. **SGD** is the plain gradient and needs a higher learning rate. **Muon** changes each layer evenly in every direction: crisp, flat shapes; a step takes longer. **Madam** multiplies weights instead of adding to them, so none changes sign and zeros stay zero: overlapping, faceted planes, most of all from the Sparse start. **Langevin** adds noise to every step: the picture never settles but wanders among ones that fit the goals, so stop when you like it, or undo and train again for another. **Temperature** is how much noise; it fades as the learning rate does (Cosine with a Stop after ends settled). **Momentum** is how much of the last steps carries on.
- **Weight constraint** (under Optimiser): **Singular values** keeps how strongly each layer of the original network stretches what it is given, and lets training only turn the directions. The target's colours may stay out of reach. **Constraint strength** below 100% lets the values stray, as the band under it shows. The original is the one **Keep the original** uses. Layers with frozen weights are left out.
- **Warmup and gradients** (Warmup on the rail) holds the rarely changed ones. **Warmup** climbs to the learning rate over a run's first steps (100 for new layers), so the first steps keep the look; a run that carries on skips it. **Schedule**: Cosine eases the rate down to the **End rate** at Stop after (without a limit, Decay applies); Steps multiplies by Decay every so many steps. **Clip gradients** caps the length of each step's gradient (1 for new layers; 0 turns it off). **Smoothing** shows, and keeps at Stop, the weights averaged over recent steps (0.99 is about the last hundred): steadier previews, less shimmer. **First layer rate** slows the Fourier features and the first layer, which hold the overall layout. **Coarse to fine** (Fourier waves other than Classic) fades the waves in over that many steps, broadest first, so the layout settles before the detail; the canvas shows the waves as far as they have opened. **Equalise layer gradients** rescales each layer's gradient to unit size every step. Projects saved before these existed keep training as they did: no warmup, Steps, no clipping.
- Training carries on where it stopped: the optimiser, the learning-rate schedule and the chart are kept with the layer, in duplicates and pasted copies, and in the saved project. **Start fresh** forgets them.

## Effects

The **Effects** tab (after Layer) is for every kind of layer. Effects change how a layer looks and
what training aims for, and never touch the layer's own pixels, so you can edit or remove them at
any time.

- **+ Effect** opens tiles grouped by kind; each tile shows the effect on this layer. The kinds:
  **Colour** (Brightness / contrast, Colour balance, Colormap, Dither, Gradient map, Hue / saturation, Invert,
  Levels, Posterize, Tone curve, Vignette), **Blur** (Blur, Painterly, Sharpen), **Edges** (Edges,
  Emboss), **Tone** (Threshold), **Alpha** (Choke / spread, Colour to alpha, Opacity), **Shape**
  (Stroke, Fill, Drop shadow, Glow: built from the layer's shape), **Distort** (Mirror, Polar,
  Repeat, Ripple, Twirl) and **Stylise** (Chromatic aberration, Grain, Halftone, Pixelate). Grain,
  Pixelate, Halftone and Dither lay their pattern on the document, so it holds still when you pan or
  zoom; Dither is not trained.
- **+ Effect** shows only your pinned effects (ten to start with); right-click a tile to unpin it.
  **All effects…** at its top, the square button beside + Effect, or **Tab** (while the Effects tab
  shows, or over the canvas) opens every effect in a window: type to search, arrows move, Enter or a click
  adds, Shift-click adds and keeps it open, Esc closes. The pin on a row puts it in + Effect;
  right-click a pin to go back to the default pins. Pins belong to the app, not the project.
- **Colour** is done with effects, so it can sit anywhere in the chain (before a Threshold, after
  a Blur). **Tone curve** has a curve per channel (All, R, G, B, and A for transparency): click to
  add a point and drag it, drag it out or right-click it to remove it; the histogram behind is the
  picture going into the step. Under it are **Levels** (input black, grey and white, output black and
  white) and the channel's **Exposure** and **Contrast** (also the two orange dots). **Hue /
  saturation** has a wheel (around: where red ends up; out from the centre: how vivid) and the two
  sliders. **Invert** turns the colours over; its **Amount** fades it in. A project from an earlier
  version, whose layers had their own colour settings, opens with them as these effects at the start
  of the chain, looking the same.
- The stack is a **chain of small pictures**, read left to right and then onto the next row. Each
  shows the layer after that step, starting from the plain layer, and the last is the result. The
  eye turns a step off (it stays, dimmed, and passes its picture on); drag a step to reorder it
  (an amber bar shows where it lands); right-click for Duplicate and Remove.
- Click a step to see its settings below the chain, with the picture going into it and out of it.
  Drag sliders and the canvas follows at once, even while training. Sizes are a share of the
  canvas's short side (shown as %), so an effect looks the same at any zoom or export size. Angles
  are in degrees; a centre is a pad (drag it, right-click resets). Twirl's centre and
  Mirror's line are handles on the canvas; they move with the layer.
- **Effects on** / **Effects off**, at the top left of the tab, turns all of the layer's effects off and on; each
  step keeps its own eye. The **fx** mark on the layer's row in the Layers list does the same, and so does
  **Turn off effects** in the layer's right-click menu, for every selected layer.
- **Train through** (the dumbbell with a small fx tag) makes training compare the layer as the
  canvas shows it, after its effects, with its goals. It is on by default;
  switch it off to train the plain layer. An effect training does not see exactly is marked: **≈**
  (surrogate: Threshold is trained through a smooth step) or **not trained** (left out); point at
  the mark for a card with the curve you see, the smooth one training uses, its slope and the equation. Effects that read neighbouring pixels make a layer on Scatter or Patches train
  on the full grid while they are on, and the Train tab says so. Mirror and Twirl do not: training
  asks the network straight at the places they read from (unless an effect that reads neighbours
  comes before them). `docs/effects.md` says how each
  effect trained.
- **Apply** bakes the switched-on effects into pixels and removes the
  effects, like Rasterize: it looks the same, but a CPPN becomes a pixel layer. Undo brings
  the live layer back. Rasterize alone keeps the effects live, with their settings adjusted to the
  baked layer.
- **Example** (on effects that need a set-up: Colour to alpha, Choke, Threshold, Mirror) adds a
  small scene above the selected layer, named "<Effect> example: ...", and some are ready to train:
  press Start and watch a network learn bold shapes through Threshold, or symmetry through Mirror.
  It is one undo step.
- **Threshold** works on brightness, opacity, or each channel on its own (**rgb**, or **rgba** with
  opacity too). **Colormap** maps brightness, one channel or opacity onto viridis, magma, inferno,
  plasma, cividis or turbo (Reverse flips it, Amount fades it in).
- **Colour to alpha**: click the colour for the colour window; the dropper beside it, as on every effect colour, picks from the canvas directly: hold the mouse down and
  move, and the colour follows live, read from the picture before this effect; release applies it (one
  undo step), Esc cancels. The strip under it shows the colours around the chosen one, as transparent
  as the effect leaves them, over the opacity curve; drag its two marks to set **Range** and
  **Falloff**; right-click resets both.

## Text

- The **text** tool (T): click for point text, which grows along its line, or drag a box for paragraph text, which wraps inside it. Type on the canvas; Esc or another tool finishes. A new text layer starts from the default settings (the bar's settings with no text selected carry over); the reset button (↺) in the bar and the Type section puts every type setting back, keeping the text, box and transform.
- The **Character** bar along the top and the **Type** section in the Layer tab set the font, size, leading, tracking, kerning, alignment, stroke, scale, baseline and caps. Size and Leading scrub gently; Shift is finer. Hover a font in the list to see it on the text (drawn in the page, nothing changes until you click; a font the page cannot load is drawn by the engine); ↑↓ try each, Esc goes back. After choosing, the font button stays armed (outlined): ↑↓ step through the fonts, also while typing, without moving the caret. The **B I U** and subscript/superscript buttons force those styles on any font (right-click clears them).
- A paragraph box never loses text: a **+** on its corner means lines are hidden, and double-clicking a handle fits the box to the text.
- The box and its handles show while you edit the text. The box handles reshape the box and the text reflows (Shift keeps proportions, Alt resizes from the centre). Ctrl+drag or the transform box (Ctrl+T) scale the whole layer instead: the Layer tab's Scale follows live, and on Enter an even scale goes into the size (shown in pt) while a stretch stays in the transform; type settings never touch the transform.
- **Convert to point / paragraph text** is in the Type section and the layer's right-click menu; nothing moves.
- Editing: Shift or Ctrl with the arrows, Home/End and Ctrl+A select; double-click selects a word,
  triple-click a line; copy and paste are plain text. Ctrl+Enter, Esc or a click outside commits;
  Esc on a new, empty layer removes it. Double-click the text with the Move tool, or its **T**
  thumbnail, to edit it again.
- The font picker searches, shows each name in its own font, lists recent fonts first, and the
  arrows preview fonts live. Each setting has an icon (the bar shows icons only, the Type section a two-column grid);
  **More** in the bar holds V/H scale, Baseline, Kerning, Stroke width and Stroke position, and
  opens under the bar without moving it. Size is in pt at the document's dpi; one style per layer.
- The layer is named after its text until you rename it. The brush paints on a new layer above
  text; **Rasterize** turns it into pixels.

## Tools and shortcuts

| Key | Tool |
|---|---|
| V | move: click selects the layer under the pointer (Shift adds it), drag moves the selected layers; Shift during the drag locks it to horizontal, vertical or 45°; Alt-drag moves a copy of the pressed layer (or of all the selected ones, if it is one of them), and with Shift a copy straight across or down; Esc cancels a drag; double-click text to edit it |
| Arrows | move the selected layers 1 pixel of the document, Shift 10; a held key is one undo step |
| Ctrl+J | duplicate the selected layers in place (Ctrl+D too, while no area is selected). Layers copied together keep to each other: a mask, image input or goal made from one of them is made from its copy |
| B | brush: `[` `]` size, Shift+`[` `]` hardness, 0-9 opacity (0 is 100%), X swaps the colours (on a mask, hide and reveal), D: default colours (white over black) |
| E | eraser: the same keys; removes pixels, on a mask hides |
| M | marquee: Shift square, Alt from the centre; with a selection Shift-drag adds, Alt-drag subtracts, drag inside or the arrows move it; Ctrl+A all, Ctrl+Shift+I invert, Ctrl+D or Esc deselects, Ctrl+Shift+D reselects; Delete empties the selection, Ctrl+X cuts it; each change to the selection is an undo step |
| Q | Quick mask: paint the selection; X switches Add and Subtract; Q or Enter leaves, Esc cancels |
| Ctrl-click a thumbnail | select the pixels of the layer or mask; with Shift add, with Alt subtract, with both intersect |
| Shift+G | grid: Highlight (round the pointer), On, Off; the canvas box has its own setting |
| G | fill: click fills, drag lays a gradient (Shift: 15° steps); X swaps the colours, D: default colours (white over black); Alt-click picks a colour |
| I | eyedropper: click or drag sets the foreground colour from the picture as it shows, Alt the background colour; Esc cancels a drag |
| T | text: click for point text, drag a box for paragraph text |
| H or Space | pan |
| Wheel; Ctrl+0 or middle click | zoom; fit |
| Ctrl+T | transform box: drag a side handle to stretch one way, a corner to stretch both (Shift keeps the proportions, Alt works about the centre; dragging past the opposite side flips), the inside to move (Shift: horizontal, vertical or 45°), outside it to turn (Shift: 15° steps). Enter applies, Esc cancels. Picking another tool or layer, saving, opening, exporting or resizing the canvas first asks "Apply the transformation?": Apply, Don't Apply (puts the layers back) or Cancel (stays in the box); Enter applies, Esc cancels. |
| Ctrl+Alt+C | canvas box: drag a side, a corner or the inside to reframe the picture. Ctrl snaps, Shift keeps the proportions, Alt works about the centre. Enter applies, Esc cancels |
| Ctrl+Z, Ctrl+Y | undo, redo; for several steps at once, see History |
| Ctrl+C, Ctrl+V | copy the selection's pixels (or, with none, the selected layers), paste them above the selected layer; Ctrl+Shift+C copies merged; an image from another app pastes as a layer |
| Ctrl+G, Ctrl+Shift+G | group the selected layers, ungroup |
| Ctrl+E, Ctrl+Shift+E, Ctrl+Alt+Shift+E | merge the selected layers (a single one into the layer below), merge visible, stamp visible |
| Ctrl+S, Ctrl+Alt+Shift+S | save, export |

## Canvas and export

**Reframe it by hand** with File → Transform canvas (Ctrl+Alt+C), a Ctrl-click on the size in the status bar, or the button in the Canvas size window. A box goes round the canvas and the art past its edges
shows dimmed. Drag a side or a corner to crop or let in more, or the inside to slide the canvas over the art, which stays as it is.

- Nothing held: free. **Ctrl** snaps to print and screen sizes, common proportions and whole steps; the **Snap** button keeps
  that on. **Shift** keeps the proportions, **Alt** works about the centre, and they go together.
- **in | px** counts in inches, with print sizes to snap to, or in pixels, with screen sizes.
- The **grid** shows what there is to snap to: the good sizes, and dotted lines along the common proportions. **Shift+G** goes from
  Highlight (round the pointer and the edge that would move) to On to Off. It works without the box too (View → Grid), with
  the canvas's middle and diagonals; it is never exported.
- Images and painted layers end where they end; CPPN layers go on.

File → Canvas size changes the document at any time; layers either scale with it or keep their
size. Export sizes are in pixels or inches at a dpi. PNG is 8-bit; TIFF is 16-bit and opens in
Photoshop.

## Themes

Themes live in `frontend/src/themes/`: copy `darkroom.css`, change the values, and list it in
`index.ts`. `npm run check:theme` fails if a colour is written anywhere else.
