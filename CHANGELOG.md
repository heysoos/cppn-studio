# Changes

## Unreleased

Projects from older versions open as before. A project that uses the Evenlab output, mixes a palette in
Evenlab, has a regulariser goal, or whose canvas was reframed needs this version; all others still open in 0.3.3.

- **Reframe the canvas by hand**: File → Transform canvas (`Ctrl+Alt+C`, or `Ctrl`-click the size in the status bar) puts a box round it to crop, let in more or slide over the
  art, which shows dimmed past the edges. `Ctrl` snaps to print and screen sizes and common proportions, `Shift` keeps the
  proportions, `Alt` works about the centre.
- **A grid** on `Shift+G`: round the pointer, everywhere or off, with the good sizes and proportions.
- The help bar shows the keys while a layer or the canvas is being transformed.
- Changing the canvas no longer changes the size of effects, shifts a network's image inputs, or leaves the selection behind.
- Fixed: `Space` to pan, and the tool keys, did nothing after a text or number field was used. The cursor shows a hand while `Space` is held.
- **Evenlab**, a colour space by @XorDev ([meetevenlab.vercel.app](https://meetevenlab.vercel.app)) in which one lightness
  is equally bright in every hue. It is an **Output** beside OKLab (Network tab), a way to **Mix** a palette's colours
  (softer and greyer than OKLab), and a set of **Lightness**, **Saturation** and **Hue** sliders in the colour window: turning
  the hue there keeps the contrast.
- **Regularisers** (Train tab, **+ Goal**): six goals that shape how the network makes its picture, not what it shows. **Range** keeps
  neurons off the flat ends of their activation, where they stop learning; **Smooth** makes each neuron change gently;
  **L1** and **L2** shrink the weights; **Whole neurons** quiets weak neurons; **Wiring** favours short connections. Each has its own
  strength and loss, and they can be combined.
- **[Credits](https://github.com/heysoos/cppn-studio/blob/main/CREDITS.md)** for the people whose ideas and code the app uses, and the full licences of the font, libraries
  and colours it includes, which earlier versions left out.

## 0.3.3

Projects from older versions open as before. A project with a goal that uses Gradient or Laplacian, or Pixels
at anything but 1, needs 0.3.3, and so does one that uses a new optimiser, a changed momentum, a weight
constraint, or a Repeat in one direction or with tiles that are not square; all others still open in 0.3.2.

- **Three new optimisers**, in an **Optimiser** section of their own (Train tab). **Muon** gives crisp, flat shapes with hard
  edges; **Madam** multiplies weights, so none changes sign: overlapping, faceted planes, most of all from a sparse start;
  **Langevin** adds noise to every step (**Temperature**), so the picture wanders among ones that fit, in colours of its own.
- **Momentum** can be set for Adam, SGD and Muon.
- **Weight constraint: Singular values** keeps each layer's original strengths while training turns its directions.
  **Constraint strength** lets them stray.
- The optimiser can be changed during a run without a jump: the learning rate climbs back over 50 steps.
- **Loss terms on image goals** (Train tab): **Pixels**, **Gradient** and **Laplacian** sliders set how much the
  target's values, its edges and its finest lines each count, and **Edge size** how wide the edges are read, with a
  picture of them. With Pixels at 0 the layer draws the target in colours of its own. A slider at 0 costs nothing.
- An image goal's **Compare** setting is now called **Match**.
- **Repeat goes one way or both** (Effects tab): **Direction** is Both, Horizontal or Vertical, so a line of
  text can be stacked down the canvas whole. Tiles have a **Width** and a **Height** of their own instead of one
  Size. Older projects look the same.
- **All of a layer's effects switch off and on at once** from **Effects on** at the top left of the Effects
  tab, and from a layer's right-click menu, which does it for every selected layer. Before, only the fx mark in the
  Layers list did it.
- **Removing a network layer after training no longer blanks the window** when ∇ Gradients is open under
  the canvas. The same went for undoing with the mouse over a neuron that the undo took away.
- **A part of the window that crashes no longer takes the rest with it**: a note with **Try again** takes
  its place. Errors in the window are written to `logs/errors.log` in the app's home folder, with
  the version, what was open and the names of the last ten steps. The file stays on your computer.

## 0.3.2

Projects from older versions open as before. A project that uses layer groups, a selection made of pixels,
weights set per group or a Map goal needs 0.3.2; all others still open in 0.3.1.

### History

- **The last edit's name shows beside undo and redo.** Click it for the steps around it, and click a step
  to go there: undone steps are faded above the current one, and the same edit made to a layer several
  times running is one row. Up, Down and Enter work too.
- **All…** opens the History window: every step, up to the last 200, with a picture of the document as it
  was. The pictures are drawn while nothing else is going on.

### Colours

- **One colour window for every colour**: paint colours, gradient and palette stops, effect colours,
  text fill and stroke, and a new document's background. Enter applies, Esc cancels, right-click on a
  swatch resets.
- **Hold Alt in the colour window for an eyedropper**: press and drag, and the colour follows the
  pointer over the canvas or the app. Its eyedropper button picks anywhere on the screen where the
  browser supports it.
- **Eyedropper tool** (`I`): click or drag on the canvas sets the foreground colour, with Alt the
  background colour.
- Picking a colour from the canvas shows it beside the pointer, reads the document's background, and
  keeps the last colour over transparent parts, where it used to turn black, and over the panels.
- Typing a hex value shows it at once, and Enter in the field applies the window.
- The colour window no longer dims the canvas, so colours are judged as they are.
- Text colours take a hex with transparency (`#rrggbbaa`).
- On white, black and grey the hue strip moves, and the hue you choose is kept.
- Colours you apply join the **Recent** row, not only those you paint with.
- Windows dragged partly off the screen open again whole.
- Fixed: setting an effect's value and going back to its default left an undo step and lost what
  could be redone.

### Merging layers

- **Merge** (`Ctrl+E`) makes one pixel layer of the selected layers, or of one layer and the one below it.
  **Merge visible** (`Ctrl+Shift+E`) does so with everything showing, and **Stamp visible**
  (`Ctrl+Alt+Shift+E`) puts that on top as a new layer and keeps the originals. All three are in a
  layer's right-click menu.
- Effects, masks, opacity, clipping and blending are baked in. Layers that share a blend mode keep it where
  the picture needs it. When no single layer can look the same, a note says that the picture changed.
- While a merge runs, the layers going into it cannot be changed, and layers cannot be reordered; the others
  can be edited. An export asked for meanwhile is of the merged picture.
- One undo brings every merged layer back, with its weights, training and restore points.
- **Export is now `Ctrl+Alt+Shift+S`**; it was `Ctrl+E`.
- Fixed: undoing a delete, Rasterize or a new seed lost a network's kept original.

### Groups

- **Layers go in groups**, up to 10 deep: `Ctrl+G` or the folder button makes one of the selected layers, and
  `Ctrl+Shift+G` takes it apart. Groups fold, and layers drag in and out of them. On Pass through a group changes nothing in the picture until it is given an
  opacity or a mask; on any other blend mode, with effects or in a clip, what it holds is drawn as one picture.
- Effects on a group follow it when it is moved, turned or scaled, as on a layer.
- `Ctrl`-click on a group's folder selects its pixels, as on a layer's picture.
- Several selected layers drag together in the Layers list.
- A group moves, turns, scales, copies, deletes and merges with all it holds, can be a target, and can be read by masks, image inputs and goals.
- Layer export lists the groups each layer is in, and the MCP tools have commands for groups.
- Projects with groups need 0.3.2; those without still open in 0.3.1.
- Fixed: a key pressed right after an undo or redo that brings back or removes layers acted on the layers from before it.
- Fixed: a run did not follow changes to the weights of a target layer, or to what its mask or image inputs read.
- Fixed: inverting a layer's mask did not redraw what reads that layer's picture.
- Fixed: a text layer read by an image input was drawn at the wrong size.
- Fixed: flipping several layers together did not flip those turned at an angle.

### Moving layers

- A layer with a painted mask that is moved, turned or scaled no longer shows a strip where the mask's picture
  ends: past its edge the mask goes on as it is there. This also changes such layers in projects saved before.
  Imported masks go on hiding what lies outside them.
- The transform box (`Ctrl+T`) of a masked layer goes round what its mask shows, when the mask moves with it.
- **Shift locks a move** to horizontal, vertical or 45°, with the Move tool and in the transform box.
  Pressing or letting go of Shift during the drag switches at once, as it now does for turning in
  15° steps and for scaling.
- **Alt-drag with the Move tool moves a copy** of the selected layers. Add Shift for a copy straight
  across or down. One undo takes back the copy and the move.
- **Ctrl+J duplicates** the selected layers in place. A copy of a layer that others are clipped to
  goes above them, so they stay clipped to the original.
- **Layers copied together keep to each other**, pasted ones too: a mask, an image input or a training
  goal made from a layer that is copied along reads the copy, not the original.
- **Redoing a copy selects it again**, and cancelling a drag keeps what could be redone.
- **Dragging an opaque network** shows the layers under it where it has moved away, not an empty strip.
- A new layer that arrives late no longer takes the selection from what you picked since.
- Letting go of the left button ends a drag even while the right one is held.
- **Arrow keys move layers by the document's pixels** (Shift: 10), whatever the zoom; they used to move
  by the screen's. A held key is one undo step.
- **Esc cancels a Move drag**, and undo in the middle of one takes that drag back.

### Painting

- Fixed: a round brush painted ovals on a layer whose picture is squeezed into its box, as a project
  file can place one.
- Fixed: chalk, spatter and scattered strokes on a turned or flipped layer or mask changed their
  pattern when the button was let go. They now stay as they were drawn.
- Fixed: a faint dark ring appeared round a hard-edged stroke when it was finished, and round any
  hard edge against transparency. It was only on the canvas, never in exports.
- Long strokes no longer slow down as they grow.
- Strokes, fills and Delete settle sooner when the canvas is shown smaller than the layer's own pixels.
- **What you paint is part of its layer at once.** Moving, copying, turning, nudging or picking a layer
  right after a stroke, a fill or Delete takes the new paint along; before, the layer could stay put
  until you let go, leave the stroke behind, or be missed by the Move tool. Masks too.
- Painting right after turning, stretching, moving or zooming no longer cuts the stroke off along the
  edge of the old picture.
- A fill shows with its layer's blend mode, opacity and effects as soon as it is made, and one on a mask
  shows at once.
- The transform box takes in a fresh stroke at once.

### Selections

- **Ctrl-click a layer's thumbnail to select its pixels**, or a mask's to select what it reveals. Add
  Shift to add to the selection, Alt to subtract, both to intersect. Also **Select pixels** in the
  layer's right-click menu. Transparency carries over, so soft edges stay soft.
- **Quick mask** (`Q`): paint a selection with the brush, any tip, hardness and opacity. Red covers what
  is not selected. `X` switches between Add and Subtract, `Q` or Enter finishes, Esc cancels.
- The brush, eraser, fill, gradients, Delete, copy, cut and paste follow these selections, partly
  selected pixels included. They are saved with the project, which 0.3.1 and older then cannot open.
- Fixed: Delete right after undoing a Deselect could delete the whole layer. Keys, clicks and strokes
  made while a selection is being worked out now happen in the order you made them.
- For Claude: `select_pixels`, and `paint` with `on: "selection"`.

### Training goals

- **Map goal** (new, and its settings may still change): one quality of a picture steers another quality of the
  layer, so a photo's brightness can become the layer's detail. Choose brightness, colour, saturation, edges,
  detail, transparency or one colour channel for each side. **Invert** swaps high and low, and **Local** compares
  within a neighbourhood of a chosen size.
- **Every goal's card is laid out alike**: the target's picture with its facts beside it, the settings
  in the same order, then the charts. Point at any chart to read its values.
- **Style and Detail goals have a histogram** of the target's tones and the layer's.
- **Weight anchor** charts the spread of the weights, now against the anchor's, and how far each
  layer has moved, each named and scaled so small changes show.
- **Falloff** shows an example of noise with the falloff it asks for.
- **Layer style and Layer detail** show their target and let you choose the layer.
- Style's **Scale** and **Colour** show on the target's picture. Pointing at a **Texture size** draws
  the square it looks at; a size turned to 0 is dimmed in the chart.
- "Texture gap by size" is now **Texture difference**, "Palette" is **Main colours**, and "Opacity
  from the middle" is **Opacity profile**.
- Fixed: dark opaque target layers showed as an empty checkerboard; a goal with no target showed
  one too, and now says why.
- Fixed: looking at an Original goal's chart before training kept the original there and then, so
  edits made before the first run were not in it.
- Fixed: Outside, Compare and Detail pictures no longer keep an old target or stay empty after one failed
  request, and pictures and charts follow every setting they are drawn from.
- The vignette's picture reads the same in the light theme: light stays, dark fades.
- Fixed: with In colour on, Detail's chart showed a difference where there was none.
- Fixed: "An image's" no longer spills out of its button on the narrowest panel.

### Effects

- Fixed: on a flipped layer, effects with an angle (Mirror, Polar, Emboss, Drop shadow, Chromatic
  aberration) pointed the opposite way on the canvas and in the small pictures. They now look as they
  do in an export; exports have not changed.
- **Stretching and flipping a layer shows its effects as they will be** during the drag, not stretched
  and flipped along with the picture. Grain, Pixelate, Halftone and Dither keep to the document while
  their layer moves.
- Fixed: the rough first picture of a slow layer had its effects at the wrong size and place.

### Weights

- **Per group** (Network tab, Weights): draw the inputs, latent, hidden weights, biases and readout of a
  tanh network each their own way. Pick a group in the diagram or the list, drag its histogram's marks to
  set the spread, and choose its distribution. The other groups keep their weights, and right-click
  resets. Existing projects and seeds look the same.
- A **Custom** tile after Kaiming is lit while any group is changed, and opens Per group.
- A project with changed groups needs 0.3.2; others still open in 0.3.1.

### MCP

- `set_net` takes `init_groups`, the same settings.
- **The MCP server is light while idle**: about 20 MB instead of 150–500 MB and no GPU memory. It
  starts the engine on the first tool call and stops it after 10 minutes without one
  (`--idle-stop`); the next call reopens the document as it was, without its undo history.
- Images brought in but not used by a layer are still there after the engine has stopped for idleness.
- `duplicate_layers` reports the id of every copy, not only the last.
- Fixed: a message that was not a JSON object ended the server and lost the unsaved document. It is now
  refused with an error.

### Speed

- **Training a network on Classic Fourier waves is about 1.5x faster**, and it draws about 15% faster. The other
  waves gain a little. The Structure goal and the weight anchor cost less at small training sizes.

## 0.3.1

A speed update. Projects from 0.3.0 open and look the same.

### Speed

- **Networks draw faster**, most of all the default shape: a layer without an activation is no
  longer worked out for every pixel. The function, and what it learns, are the same.
- **Pictures reach the canvas faster.** They were being compressed on the way to a window on the
  same computer. Now they are not, and opaque pictures go without their transparency, cut-outs,
  text and paint without their empty surroundings.
- **Training** takes more steps a second, and keeps nearly all of them while previews show. An edit
  made during a run is answered at the next step.
- **The canvas repaints only what changed**: drawing or dragging a layer no longer redraws the
  layers under it, and moving the brush over the canvas redraws nothing.
- **Brush strokes** with small tips are several times quicker to land, and large tips follow the
  pointer more closely.
- **Edits, undo, text layers and exports** are quicker. Layers hidden under an opaque network are
  not drawn at all in an export.
- The rough first picture of a slow layer is as sharp as this computer can draw in time: the engine
  learns its speed as it goes.

### Training

- Fixed: **a training run counts as unsaved work from its first step**, not only once it stops. Opening
  or starting another project during a run asks first, and the run is autosaved like any edit.
- A project saved or recovered part way through a run knows how many steps it was trained.

## 0.3.0

CPPN Maker is now **CPPN Studio**. Projects from 0.2.2 open and look the same, and your settings,
presets and recovery copies stay where they were.

### Install

- **Install from PyPI** with one command: install [uv](https://docs.astral.sh/uv/), then
  `uv tool install cppn-studio --torch-backend auto`. It picks the right PyTorch for your graphics
  card. Update later with `uv tool upgrade cppn-studio`.
- **Shortcuts**: on Windows, the first launch puts CPPN Studio on the Desktop and in the Start
  menu; `cppn-studio shortcut` makes them again.
- New install notes cover GPUs, Linux, building from source and uninstalling.

### Name

- The command is `cppn-studio` (was `cppn-maker`), the Python package `cppn_studio`, and the
  GitHub repository `heysoos/cppn-studio` (old links redirect).
- New settings go in `~/.cppn-studio`; an existing `~/.cppn-maker` keeps being used, as does
  `CPPN_MAKER_HOME`. Window layout, theme and pinned effects carry over.
- With Claude: the MCP server is now `cppn-studio mcp`; re-add it under the new command.

### App

- **Target text edits like any text.** A text layer made a training target could not be clicked
  into: the Move tool's double-click and the Type tool's click made a new text layer instead.
  Being a target no longer changes how any kind of layer behaves.
- **Layer rows show kind and target.** Every row keeps its kind tag (CPPN, Image, Pixel, Text); a
  target adds a red Target tag beside it, on the red tint.
- **Move tool icon** is Photoshop's: an arrow with a four-way cross, on its button and as the
  canvas cursor.
- **Help bar keys are key caps.** Keyboard keys in help, keys lines, dialogs and messages show as
  small key caps (`Ctrl+T`, `Alt`-click) instead of "(B)"; tools and buttons name their keys on the
  keys line. Help text is sentence case throughout.
- **Fewer messages.** Copying says nothing. An edit, a picture or a preview that fails no longer
  shows an error to dismiss: it goes to `logs/errors.log` in the app's home folder. Opening,
  saving, exporting, presets and starting training still say when they fail.
- **Autosave failures** now show a message (once until an autosave works again), not only a line
  in app.log.
- **Examples**: `examples/screenshot.cppn`, the project in the README's screenshot.
- The Show switch (Artwork, Both, Targets) centres its icons and labels.
- **Pixel layers**: the paint layer is now called a pixel layer (**+ Pixels** in the Layers
  panel), and the mask sources read None, Image, Pixels and Layer. Projects and recovery copies
  with paint layers open with them as pixel layers. For Claude, `add_pixels` adds one
  (`add_paint` still works).
- **Layer menu** (right-click a layer): icons on every item, grouped as mask, clip, rasterize or
  convert text, then **Delete layer** in red. Add mask (Paint, Show or Hide, Apply, Delete mask
  once it has one), Clip and Release. Esc closes it. Deleting a layer selects the one below.
- **The selection is undoable and saved.** Each marquee change is an undo step with its own name,
  and the selection is kept in the project. For Claude, `set_selection` sets or clears it.
- **Undo says which way**: Show layer / Hide layer, Make target / Remove target, Clip / Release
  clip, Effects on / off; a change to several layers is named in the plural.
- **Blend bar**: help on blend and opacity, and right-click resets them.
- **Messages**: a note closes by itself or on a click; an error keeps its Dismiss button.
- **Weights drawer** opens and closes without moving the canvas. Presets scroll with the rail, and
  applying one to a trained layer asks "Apply preset <name>?". The total and goal losses show their
  last values when no run is going.
- **Free transform** (Ctrl+T) stretches: a side handle stretches one way, a corner both (Shift
  keeps the proportions), and dragging past the opposite side flips. Layers keep a scale for each
  axis; older projects open with their one scale on both. Painting on a stretched pixel layer
  keeps the brush round, and masks stay put when a stretched, turned layer is linked, unlinked or
  rasterized.
- Turned text exports exactly as it shows.
- **Move tool (V)** works like Photoshop's: a click selects the layer under the pointer (Shift
  adds it) and a drag moves it; Ctrl+T turns and scales. The Rotate (R) and Scale (S) tools are
  gone.
- Picking another tool ends a text edit (its bar, highlight and box close). Double-clicking text
  with the Move tool picks the Type tool, so undo and redo while typing keep the text bar.
- Clicked buttons no longer keep focus: Enter after the eraser no longer goes back to the brush,
  and keys (D, Enter, A) no longer draw focus rings. Tab still shows them.
- Ctrl+T works with any tool active: it switches to Move while transforming (a drag on the box
  used to paint, fill or select) and gives the old tool back after.
- Leaving a free transform by picking another tool or layer, saving, opening, exporting or
  resizing the canvas asks "Apply the transformation?" (Apply, Don't Apply, Cancel), as in
  Photoshop; it used to apply silently. Confirm dialogs take Enter for their action (not Discard
  changes) and Esc for Cancel.
- **Colours**: one colour pair at the foot of the tool bar, shared by the brush, fill, gradients
  and new text. Click a swatch for the colour window; X swaps, D resets to white over black. On a
  mask they show Reveal and Hide. A **Recent** row in the colour and palette windows keeps the
  colours you painted with.
- **Gradients**: click the Fill bar's strip for the gradient window (presets, harmonies, up to 16
  stops). Fill has its own bucket cursor.
- **Copy and paste pixels**: with a selection, Ctrl+C copies the selected layer's pixels inside it
  (Ctrl+Shift+C everything that shows), Ctrl+V pastes them as a new pixel layer in place, Ctrl+X
  cuts. Works on every layer kind; live layers are hidden through their mask, not rasterized.
  Images copied in other apps paste as image layers.
- **Text**: the font menu previews a font on hover and steps with the arrow keys, also when closed.
  Bold, italic, underline, subscript and superscript work on any font.
  Font hover is drawn in the page (about 20-70 ms, was 300-600 ms) and changes nothing until
  you click; the font button stays armed after choosing. New text starts from the defaults, and a
  reset button puts every type setting back. Type settings have icons (a grid in the Type
  section); More opens under the bar without moving it. The paragraph box shows only while
  editing. Ctrl+T scale shows live in the Layer tab, and type settings never reset a stretch.
- **Brush**: the first stroke on a live layer shows from its first dab, and strokes settle about
  five times faster (the engine stamps only where each dab lands, and saves the pixels in the
  background).
- After a marquee selection, the canvas, the Layers list and the Effects tab keep updating: undo
  and redo of brush strokes show again, and thumbnails no longer stay blank until a restart.
- **Speed**: the canvas renders only the layers that show (not those under an opaque layer), the
  top and selected ones first, and keeps the sharp picture while zooming until the new one is
  ready.
- Training tests check that training works, not how far the loss falls.
- **Network tab**: the diagram no longer sits above every section; it, the scales, the seed and
  the presets share the first rail section, **Overview**. The diagram fits the panel (its output
  and parameter count were cut off). **Weights** puts New seed and Show weights first, then the
  histogram, the pad and the preview, then the draws; choosing Weights on the rail opens the
  weights drawer (close it as before). The draw tiles are smaller and shaped like the canvas
  (they were cropped to a portrait shape). The status chip no longer touches the title, and the
  step count no longer shifts the header while training.

### Training

- New layers sample on **Target** (the grid fitted to the image goals); older projects keep
  Canvas. **Sampling** sits right below Goals, and its picture no longer flashes the whole-canvas
  grid when you come back to it.
- **Learning** shows a histogram of the gradient's sizes, averaged over recent steps: before
  clipping above the line, after it below, with the share of clipped steps. The button is now
  **Change learning rates**; the share by layer stays in the weights drawer.
- Goal charts fit the goal: a **Colour** goal shows each channel it trains (RGB, or RGBA with
  opacity), **Structure** a histogram of edge strength, target against layer.
- Undoing a training run no longer leaves its step count and loss chart in the Train tab.
- Ctrl+Z during a run stops it and takes back a stroke or setting made while it ran, then the run
  (it used to undo the run and leave the stroke).
- **Structure trains dark targets as well as light ones.** Black text barely trained: the
  transparent ground around it counted as black, so it had no edges, and brightness near black
  hardly pulled. Where a target is see-through, Structure now measures edges against what the
  layer itself draws there, and compares brightness the same way at every level. Black and white
  text now train alike; Structure on other targets trains a little differently from 0.2.
- **Scattered points land on text targets.** Scattered sampling on a text target spread over the
  whole canvas (the text could not be drawn at the needed size); Structure under Scattered trains
  on the grid fitted to the target, not the whole canvas.
- **Sampling** names the goals the scattered points serve, and draws the box that goals which
  compare whole pictures (Structure, Style, Spectrum) train on.
- The **Structure** chart counts a target's see-through pixels as the layer, as the loss does, so
  text edges no longer read as edges against black.
- See-through targets are resized without a fringe of their hidden colour; soft target edges
  train a little differently.
- Compare tiles that failed to load once (during an undo past the target, say) come back when
  the target does.
- Settings that did nothing are gone from the file format: `freeze_fraction`, `scope`,
  `snapshot_every`, and the unbuilt text goal (`prompt`, `z_batch`, `novelty`). Older projects
  that carry them still open; those values are dropped.

### License

- MIT with the Commons Clause: free to use, change and share; what you make with it is yours to
  sell, the software itself is not.

## 0.2.2

Projects from 0.2.1 open and look the same.

### Text

- **Text layers**: click for point text or drag a box for paragraph text, then type on the
  canvas. Font, size, leading, tracking, kerning, alignment, stroke, scale, baseline and caps sit
  in the Character bar and the Type section.
- **Paragraph boxes** wrap and never lose text: a + on the corner marks hidden lines, and
  double-clicking a handle fits the box to the text.
- **Reshape vs scale**: box handles reshape the box and the text reflows (Shift keeps
  proportions, Alt resizes from the centre); Ctrl+drag, the Scale tool or the transform box scale
  the whole layer, and the real size shows in pt.
- **Convert** between point and paragraph text from the Type section or the layer's right-click
  menu; nothing moves.
- Text renders sharp at any export size, the engine and the canvas lay it out the same way, and
  Size and Leading scrub gently (finer with Shift).
- New dependency fontTools; project schema 7 (schema 6 saves still load); MCP tool `list_fonts`.

### Tools

- **Marquee**: Shift-drag adds, Alt-drag subtracts, drag inside or the arrow keys move the
  selection; Select all (Ctrl+A), Invert (Ctrl+Shift+I) and Reselect (Ctrl+Shift+D).
- Brush and fill paint pixels by default, not the mask. On a CPPN or image layer they paint on a
  new paint layer above it, with the full bar.
- Alt-click picks a colour from the canvas; Shift-click draws a straight line from the last dab.
- Gradients show on the canvas while you drag them; Shift snaps the angle to 15° steps.

### Effects

- **Colormap**: viridis, magma, inferno, plasma, cividis or turbo, from brightness, one channel or
  opacity.
- **Threshold** can step each channel on its own (rgb, rgba).
- **Colour to alpha**: a canvas dropper that updates live while you hold the mouse down, and a chart
  of the removed colour, range and falloff with draggable marks.
- Hovering a **≈** mark opens a card with the curve you see, the smooth one training uses and its
  equation.

### Training

- Changing a trained network's shape (a layer, wider layers, more inputs or latent) keeps the
  trained weights: new neurons start silent, a layer added at the end passes its input through.
  Only a new seed or starting setting rerolls, and that asks **Cancel** or **Reroll**.
- The histogram goal chart is a mirrored pair: target above the line, layer below.
- Every control explains itself in the help bar at the bottom; no more hover tooltips.
- Icons on training rows, goal kinds, mask sources, the palette window, brush sliders and the
  weights drawer tabs.

### Fixes

- Reshaping maps weights by what they mean: removing any input, adding one to a sine or Gabor
  network, more Fourier features or a longer latent keep the picture; hand-set latent values stay.
- Shift-click lines on a CPPN layer continue on the paint layer the last stroke made.
- Adding to or subtracting from an inverted selection does what it says.
- The fill preview stays inside the document and clears as soon as the result arrives.
- Esc while dragging an effect's dropper puts the colour back.
- The ≈ mark on chain steps sits clear of Duplicate and Remove.
- Very large type and very wide strokes render (a wide outside stroke was a ring off the canvas).


## 0.2.1

Projects from 0.2 open and look the same. Tidier panels; nothing added or taken away.

- **Section rail** in Network and Train: one section at a time, picked from icons at the left, so
  Output and Weights are one click away instead of at the bottom. The diagram, and Start with the
  loss chart, stay on top.
- Network sections are now Presets, Inputs, Output, Architecture and Weights. Fourier features and
  the latent moved into Inputs.
- **Equation editor**: the Editor button opens the inputs in a larger window with the helper
  functions, Randomise picks from, Fourier features and the latent.
- Thinner sliders with a knob; related sliders sit in pairs (input and latent scale, patch sizes,
  noise, Fourier count and scale, sine ω).
- Sub-labels are small capitals with a hairline, so sections read more clearly.

## 0.2.0

Projects from 0.1 open and look the same.

### Effects

- **32 layer effects**, stacked as a chain of small pictures: colour (Tone curve, Levels, Hue /
  saturation, Gradient map, Posterize, Dither…), blur, edges, alpha, shape (Stroke, Drop shadow,
  Glow), distort (Mirror, Twirl, Ripple, Polar, Repeat) and stylise (Halftone, Grain, Pixelate…).
- **Training sees effects**: a layer learns to look right after its effects, e.g. bold shapes
  through Threshold, symmetry through Mirror.
- Colour settings are now effects, so they can sit anywhere in the chain.
- Apply bakes effects into pixels; All effects (Tab) searches every effect.

### Weights

- **Starting weights**: seven ways to draw them (Classic, Normal, Orthogonal, Student-t, Sparse,
  Xavier, Kaiming), each shown as a picture, with a spread pad and a live preview.
- **Weights drawer** under the canvas: every weight, how far each has moved, and its gradients,
  with traces over the run, in colourblind-safe colours. Drag a neuron to scale it, click it to
  edit weights by hand.
- **Restore points**: back to the seed, the preset, or where training stopped.
- **Learning rates per column, neuron or weight**, and freezing, set by dragging in the drawer.

### Colour

- Output tiles: RGB, HSV, OKLab, Palette, each with an optional Alpha.
- **Palette window**: presets, harmony wheel, cosine waves, colours picked from a picture.

### Training

- Goals as tiles, each with a live chart of what it compares.
- Drawn patches: outline the parts training should look at closely.
- Warmup, cosine schedule, gradient clipping, weight smoothing, sharper (absolute) and
  multi-scale image errors, coarse-to-fine Fourier waves.
- Steps too big for video memory run in chunks instead of failing.

### Network

- New activations: gauss, Gabor, FINER, and multiplicative filter networks (MFN).
- Fourier waves as in Tancik et al. (Gauss, Even, Grid, Octaves).
- Image inputs: feed an image or another layer into the network.
- The latent is a circle of spokes you draw across.

### Painting and layers

- Brush tips (soft, airbrush, chalk, spatter…), eraser, marquee selection, fill and gradients.
- Rasterize and Apply mask turn live layers into paintable pixels.
- Masks from another layer or the layer itself; solo layers; Ctrl+T transform box.

### App

- Help bar under the canvas, Open recent, double-click a `.cppn` to open it.
- Windows move by their title bar and reopen where you left them.

### For Claude (MCP)

- New commands: effects (`add_effect`…), weights (`set_weights`, `scale_weights`,
  `reset_weights`), rates (`set_rate`, `reset_rates`), `rasterize_layer`, `apply_mask`, `fill`,
  `clear`. See `docs/mcp.md`.

## 0.1.1

Install with uv from a release zip.

## 0.1.0

First public release.
