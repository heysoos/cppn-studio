# Feedback batch, 16 December 2026

What the user asked for, what was checked, and the plan. Checked in a scratch copy of the app at
1000 px wide (Train, Network, Layer tabs) and in the code.

## 1. Requests and findings

| # | Request | Finding |
|---|---------|---------|
| 1 | Better name for "curve" in the help | It is a tone curve (Bézier points with handles, as in Photoshop Curves / Lightroom). Help key is `curve` in `CurveEditor.tsx`. |
| 2 | Histogram behind the curve | None today. |
| 3 | Levels sliders under the curve (black, grey, white input; output range) | None today. Levels is a special case of a curve, so it fits: Levels sets the input range and gamma, the curve applies after. |
| 4 | Hint text all over the panels should live in the help bar | Confirmed: Train ("Point at the chart…", "Each run is one undo step…"), Network ("Click a formula…"), Layer (text under the curve, under Mask). Breaks style rule 17. |
| 5 | Wheel over the training log zooms instead of scrolling | Confirmed: `TrainTab.tsx:115` takes every wheel event over the loss chart. Other "dead" spots likely nested scrollers; check each. |
| 6 | Start/Stop training pinned at the top of Train | Not pinned; scrolls away. |
| 7 | Text layers: vector, can be targets, floating Character panel (font, size, bold, italic, fill, stroke, tracking, leading, alignment) | No text layer kind. Needs a new layer kind in engine + UI. |
| 8 | Objectives layout is a mess; clipped text was planned and never fixed | Confirmed clipped: "Match the target l…", "Stay near the o…", "Anchor to the …", preset names on Network. `cppnAudit()` reports nothing: it does not test for clipping, which is why the fix slipped through. |
| 9 | Brush as a real brush, an eraser, a marquee to select and delete | Brush already paints and erases pixels on image and paint layers (mode switch in the brush bar). Missing: an Eraser tool of its own (E), a marquee selection, Delete inside it. |
| 10 | Ctrl+T box is the whole canvas for a small image | Confirmed: `transformBox.ts:9` always uses the canvas frame, not the layer's content bounds. |
| 10b | Ctrl+T: no scale/rotate cursors on edges and corners; Esc should cancel | Confirmed: cursor is only set for the brush (`CanvasView.tsx:289`); no Esc handling in transform mode. |
| 11 | Thumbnails for .cppn files | Saves already contain `thumb.png` (the composite of shown layers). Explorer thumbnails need a native Windows shell extension (why Photoshop leaves it to Bridge). |
| 12 | Double-click a .cppn opens the app | No file association. `cppn-maker app <file>` already opens a file. |
| 13 | Open/Save and Export remember separate folders | Dialogs pass no folder (`app/dialogs.py`), so Windows reuses the last one used by any dialog. |
| 14 | Open Recent | None. |
| 15 | Button labels read like sentences | Confirmed: context menu ("Add a mask and paint on it", "New paint layer above", "Release from the layer below"), tools ("Move layer", "Rotate layer", "Scale layer"). |
| 16 | Inputs: formula chips are a ragged, uncentred run | Confirmed. Mockups A, B, C drawn in the chat. |

## 2. Plan, in order

Small fixes first, then the panel clean-up, then the big features. Each item: failing test first.

1. **Quick fixes**
   - Wheel over the loss chart scrolls the panel; Ctrl+wheel zooms. Check for other nested scrollers.
   - Ctrl+T box from the layer's content bounds (image: its alpha bounds, CPPN/fill: the frame).
     Hover cursors for move, scale (per corner/edge direction) and rotate. Esc restores the
     transforms from the start of the session; Enter commits.
   - Separate last folders for projects and exports, kept in `~/.cppn-maker/settings.json`.
   - File > Open Recent (last 10), with each save's `thumb.png`.
   - `.cppn` file association: per-user registry keys (HKCU, no admin) written by
     `cppn-maker register`, also offered on first run. No Explorer thumbnails.
2. **Wording pass**: menu items and tool names to one or two words ("Paint mask", "Show mask",
   "Delete mask", "+ Layer", "Clip", "Release", "Move", "Rotate", "Scale"). Add the
   long forms to `vocabulary.test.ts` as banned.
3. **Panel clean-up**
   - Move every on-screen hint into help; a test fails on a `.hint` paragraph.
   - Extend `cppnAudit()` to flag any text whose `scrollWidth > clientWidth`; fix every hit at
     320 px (shorter names, two-line cards).
   - Train: Start/Stop and the step count pinned to the top of the tab, always visible while
     the settings below scroll.
   - Objectives redesign: layout C chosen (16 December). One tile per goal (thumbnail, name,
     a bar for its weight) and a + tile; the selected goal's settings always open below, as in
     the layer list. + Goal opens a menu grouped by kind. Replaces the wire map and the add grid.
   - Inputs: layout B, chosen. Columns in, smooth (two wide), discrete; one shared header row
     and one row grid, so tops and bottoms line up. Same height as today.
4. **Curves**: rename to "Tone curve"; histogram of the layer (all or per channel) behind it;
   Levels row under it (black, grey, white input triangles; output black and white). Engine and
   GL shader both apply levels before the curve.
5. **Layer kinds and Rasterize** (comes before painting)
   - Live layers, edited only through their settings: **CPPN**, **Text**, **Image** (an import:
     its original file is kept, so moving and scaling never lose detail).
   - One generic **Layer** of pixels: the brush, eraser, marquee and fill work on it. It
     replaces today's paint layers and painted-on image layers.
   - **Rasterize** (right-click, and Layer menu) turns any live layer into a Layer at the
     canvas's full resolution. One undo step. A CPPN layer loses its network, a text layer its
     text; its mask, blend, opacity, colour settings and target role stay.
   - Every kind can be a target, be masked and be trained toward; only a CPPN layer trains.
   - Live layers are locked to the brush, eraser and marquee (decided 16 December). Painting
     on one asks: Rasterize, or + Layer above.
   - Fill layers stop being a kind: Fill fills a Layer or the selection with a
     colour or gradient. Old saves still open; their fill layers load as Layers.
   - Old saves: image layers with paint become Layers; untouched imports stay Image.
6. **Painting** (mockup in the chat, 16 December)
   - **What the brush paints follows the thumbnail**, as in Photoshop: click a layer's picture
     to paint pixels, its mask thumbnail to paint the mask. The active thumbnail is outlined.
     Clicking the mask thumbnail also picks the brush. CPPN and fill layers have no pixels: B on
     one paints its mask; a pixel stroke on any live layer asks: Rasterize, or + Layer.
   - **Paint bar**: preset tips (hard round, soft round, airbrush, flat, calligraphy, chalk,
     spatter), foreground/background colour (X swaps), Size, Hardness, Opacity, Flow; folded:
     Spacing, Angle, Roundness, Scatter. `[` `]` size, `Shift+[` `]` hardness, 0-9 opacity.
   - **Mask bar**: shown only when painting a mask. Hide/Reveal (X swaps), a few tips, Size,
     Hardness, Opacity, and the Overlay/Result/Mask views as today.
   - **Eraser (E)**: the same tips, removes pixels (on a mask: hides).
   - **Engine**: strokes become stamped dabs of a tip (shape, hardness, angle, roundness,
     spacing, scatter, texture) instead of distance to a line; Opacity caps the stroke, Flow is
     per dab. The canvas preview (`render/strokes.ts`) uses the same tips.
   - **Masks must not change**: a test paints with the hard and soft round tips and checks the
     result matches today's `stroke_coverage` within a pixel's tolerance; existing mask, undo and
     saved-file tests stay green; a preview-against-engine test for every tip.
   - **Marquee (M)**: rectangle and ellipse; Delete clears pixels (or hides in a mask), Ctrl+D
     deselects, the brush stays inside the selection.
7. **Text layers**: new `text` layer kind (text, font, size, weight, italic, fill, stroke,
   tracking, leading, alignment), rendered as vectors at any resolution by the engine; can be a
   target like any layer. Floating Character panel like the brush bar. Spec and mockup first.

8. **Mask sources** (asked 16 December): a mask no longer has to be an imported image.
   - Source: an image (today), another layer, or the layer itself.
   - From a layer: pick which of its channels makes the mask (R, G, B, A or luminance), with
     an Invert switch. A CPPN layer used as a mask stays live: it follows its network.
   - Self-referential: the layer's own channel masks it (e.g. its luminance hides its darks).
   - Painting on a mask with a layer source asks: Rasterize the mask into an image, or cancel.
   - The mask keeps its own transform; the engine and the GL compositor read the same source,
     and export matches the canvas. Old saves load as image masks.
   - Open: whether a layer used as a mask is still drawn itself (likely: its own eye decides).
9. **Patches: the whole canvas, and drawn patches** (asked 16 December)
   - Checked: in Patches sampling every step already trains on the even grid over the whole
     canvas, and the close-ups count the same as it (`trainer.py`, 50/50). There is no switch for
     it. Add **Whole canvas** (on by default); with it off, only the patches count.
   - **Drawn patches**: a yellow **+** in the patches strip starts drawing a patch on the canvas.
     It can be any shape (a freehand outline, closed when the pointer is let go), any size. It is
     trained every step alongside the random patches, sampled at the patch size; inside its
     bounding box, only the pixels inside the shape count. Its points are batched like any patch.
   - Drawn patches show in the strip with the random ones and are outlined on the canvas while the
     Train tab is open; each has its own remove button, and **Clear** removes them all.
   - Stored in the training settings in document coordinates, so they stay put when the layer
     moves. One undo step per patch drawn or removed. Old saves load with none.
   - Tests: a drawn patch is in every step's batch; pixels outside its shape do not count; with
     Whole canvas off the even grid is not compared.
10. **Jump to the training layer** (asked 16 December): an icon button just left of Stop in the
    pinned run bar, no text. It selects the layer that is training and opens its Train tab. Shown
    only while some layer trains; its help names the layer.
11. **Icons and structure in the panels** (asked 16 December; mockups first, nothing built before
    the user picks):
    - Audit every tab (Network, Train, Layer) for labels that are long, vague or repeated, and for
      groups that run together. "Look at" needs a better name.
    - An icon set for the things that recur: goal kinds (an image, target layers, its picture, a
      layer, a vignette, a spectrum, a style image, its look, its weights), canvas, target, learning
      rate, decay, resolution, sampling modes, and the like. Icons go beside short labels or replace
      them where the icon is clear; the help bar keeps the words.
    - Show two or three directions as mockups (icon style, how sections are set apart), then apply
      the chosen one tab by tab.

12. **Loss chart pinned while scrolling Train** (asked 16 December; not asked before): as the
    Train tab scrolls, the loss chart shrinks to a minimum height, then sticks under the pinned
    Start/Stop bar. Scrolling back up grows it again.
13. **Inputs section, and image inputs** (asked 16 December):
    - The fold "What Randomise makes" (`InputsEditor.tsx`) gets a plain header (e.g. "Randomise
      picks from").
    - **+ Image** moves up beside **+ Input**, on its right, and image inputs get their own colour
      so they read apart from formula inputs, in the chip row and the diagram.
    - Checked: an image input today feeds only its brightness (one grey channel).
    - Each image input gets a source: an imported image or a layer on the canvas (live, like the
      mask sources in item 8), and a channel mode: grey, colour (R, G, B as three inputs), or
      colour with alpha. Tests first; old saves load as grey image inputs. Mockup before building.

14. **Right-click a goal tile removes it** (asked 16 December): right-clicking a goal's icon in
    the Train tab's goal tiles removes that goal, one undo step, like resets elsewhere.
15. **The latent as a constellation** (asked 16 December; interactive mockups first): in the
    Network tab, the latent's components sit on a circle, one spoke per component, each a point at
    its value's distance. Drawing across the spokes sets the values the stroke crosses. While a
    layer trains (or after), the trained vector shows faintly behind, with a button to snap back
    to it. Reroll and zero as icon buttons.
16. **Weight initialisation and a weights view** (asked 16 December; research, then interactive
    mockups before building):
    - Choose the initial distribution (uniform, normal, Xavier, He, orthogonal, SIREN, heavy-tailed
      and more from the research) and edit each one's parameters; biases too.
    - A histogram of the weights, and a network view that zooms from the whole net to one layer,
      one neuron, or a neuron's in- and out-weights, where weights can be edited by hand.
    - Quick tools as icons: snap back to the trained values, reroll, set to zero.
    - Research (running): good distributions for these networks, an audit of the Fourier-features
      implementation against Tancik et al., and training tricks worth adopting. Its findings become
      their own plan items.

17. **The help bar under the canvas** (asked 16 December): the help text now shown at the foot of
    the side panel moves to the wide strip along the bottom of the canvas, where it has room for a
    full line. The panel gets that height back.

18. **Training tricks from the research** (`docs/superpowers/research/2026-12-16-init-and-training.md`,
    section 3; no mockups needed, settings folded away):
    - Learning-rate warmup (50-200 steps, skipped when carrying on) and cosine decay to Stop after,
      or decay on a plateau when there is no limit.
    - Real gradient clipping (`clip_grad_norm_`); today's "grad_norm" rescales each tensor to unit
      size, which is not clipping. Keep it, named for what it does.
    - Per-group learning rates: Fourier features and the first layer slower than the rest.
    - Later: averaged weights (EMA) for previews, L1/Charbonnier and multi-scale losses.
19. **Fourier features as in Tancik et al.** (same report, section 2): today each frequency is a
    product of two random normals (the scale acts squared), cos and sin use different frequencies,
    and everything trains at full rate. Add modes beside "classic" (which stays, so old seeds look
    the same): one shared B, sampled gaussian / uniform / log-spaced / log-radius, the scale read
    as cycles across the canvas, trainable off / slow / full; then coarse-to-fine annealing.
20. **More activations** (same report): gauss, Gabor (WIRE), FINER, and a multiplicative-filter
    mode. Cheap to add, new looks. Sine mode note: coordinates span +-2, so the first omega0 acts
    as about 60; consider a default of 15.
    Item 16's init choices take the report's section 1 (a gain x bias-spread pad, a tails slider,
    sparsity, and "classic" as the default that keeps old seeds).

21. **Vignette on any channel** (asked 16 December): the Vignette goal is not tied to alpha. It
    trains the channels its Channels row picks (alpha by default on an RGBA layer, otherwise
    brightness): a plain black-and-white vignette, or one on R, G or B. It no longer needs RGBA.
    (Renamed 16 December: "Edge fade" is Vignette, "Hold net" is Weight anchor.)

22. **Style and Detail explained, with the settings they need** (asked 16 December):
    - Help says how each works and when to use it: Style matches texture and colour statistics
      (VGG19 Gram matrices), not layout; Detail matches how much fine and coarse detail there is
      (the radially averaged power spectrum), not where.
    - Style: a texture **Scale** (how big the reference's texture is on the canvas) and a
      **Colour** amount (how much colour statistics count beside texture).
    - Detail: a **frequency range** (coarsest and finest detail that counts), **Colour** (compare
      each channel, not only brightness).
    - **Falloff** gets its own entry in + Goal (it was three clicks deep as Image > Detail).

## 3. Decisions for the user

- Thumbnails: in-app only (Open Recent, open dialog), no Explorer shell extension.
- Text layers: fonts installed on the system only, or bundled ones too.

23. **A picture for every goal** (asked 16 December; MOCKUP FIRST, the user reviews it before
    any code): each goal's settings show what it compares, target against now, live while
    training.
    - Detail: the radial spectrum, target and now, the Coarsest/Finest band shaded, per channel
      when In colour; Falloff draws its 1/f^beta line.
    - Style: the gap per VGG layer (fine grain to large forms), the target and current palettes.
    - Pixels: per-channel histograms and an error map.
    - Vignette: the radial profile. Weight anchor: the weight spread then and now, drift per layer.
    - The engine sends the curves with the loss history (small: tens of numbers per goal).

24. **The pinned loss chart's labels and markers shrink with it** (asked 16 December): when
    the chart shrinks, the y labels overlap; show fewer, smaller ones so they never overlap,
    and shrink the markers to stay clear. The x axis stays as it is.
