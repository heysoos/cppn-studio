# Canvas box and grid

Status: approved 2026-12-25. Mockup: `dev/prototypes/canvas-box.html` (match it in every detail
not changed below).

## Why

The canvas can only be resized through a form of numbers, always about its centre. The owner mostly makes prints
(and some screen images) and usually changes the canvas to **reframe** the art. They want to do that by hand, as with
`Ctrl+T` on a layer, landing easily on sizes and proportions that are good to print or show.

## Goals

- A box round the canvas. Dragging it crops or lets in more; the art stays where it is.
- Snapping to good sizes, common proportions and whole steps, when asked for.
- A grid that shows what can be snapped to, good-looking enough to leave on, and usable outside the box too.

Not goals: scaling the art with the canvas (the Canvas size form still does that); turning the canvas; rulers,
guides, or layers snapping to the grid; panning with Space without a press (dropped by the owner for now).

It has failed if reframing changes the art itself, or if a key means different things at different times.

## What the owner decided

- The main drag reframes.
- `Ctrl` snaps, always. `Shift` only keeps proportions. `Alt` works about the centre. Nothing held: free. They combine.
- A Snap button keeps snapping on; off to begin with. Snapping never hides the grid.
- `Shift+G` cycles the grid everywhere: Highlight, On, Off. Fill stays on `G` (changed by the owner once built).
- In the box the grid starts at Highlight: lit round the pointer and along the edge that would move. Outside it starts Off.
- The ratio diagonals, the named sizes and the soft clearing round the pointer, as in the mockup. On must look good.

## Behaviour

**The box**
- `Ctrl+Alt+C`, File → Transform canvas, `Ctrl`-click on the size in the status bar, or the button in the Canvas size window. Canvas size… stays for exact numbers, dpi and scaling the art.
- Sides and corners resize; the inside slides the canvas over the art; outside it does nothing.
- `Enter` applies as one undo step, `Esc` cancels. Nothing in the document changes before that. Picking a tool, saving,
  exporting or opening asks to apply first, as the layer box does.
- Outside the canvas the art shows dimmed. Images and pixel layers end where they end.
- By the pointer: the size, its name, its ratio, its pixels. In the bar: Snap, Grid, `in | px`, Apply, Cancel.

**Good sizes**, strongest pull first
1. Named sizes, both ways up. Inches: 8×10, 11×14, 12×18, 16×20, 18×24, 20×30, 24×36, 27×40, squares 12 and 24, T-shirt
   12×16 and 15×18, A4 to A0. Pixels: HD, Full HD, QHD, 4K, 8K, squares 1080 and 2160, 1080×1350, 3000×2000, 1024, 2048, 4096.
2. Common shapes with whole sides: 1:1, 5:4, 4:3, 3:2, 16:9, 2:1, both ways up.
3. The grid's own step, which follows the zoom (1, 2, 6 in...; 8, 16, 32 px...).

**The grid**
- On: fine lines very faint, every fourth stronger, thinning out away from the canvas. Amber corner marks at the named
  sizes, their names only near the pointer. Ratio diagonals named at the window's edge.
- Outside the box it covers the canvas only: the step lines, the two centre lines and the two diagonals.
- The box and the plain view each remember their setting between sessions. It is the app's setting, not the project's,
  and is never exported.

## Approaches to showing what is beyond the canvas

The engine and the UI both stop at the canvas edge today, so this is the part that had to be chosen.

- **A. A still of the surroundings (chosen).** On opening the box, and after a zoom or pan, the engine draws the art as it would
  be on a larger canvas, once, at screen size. The box then moves over that picture with no further drawing. It uses the
  same code that resizes the canvas, so the preview and the result agree. The dimmed area appears a moment after the box.
- **B. Resize the real canvas as you drag.** No separate picture, but every layer is redrawn at each move: slow with several
  layers, and every move is an edit.
- **C. Leave the outside empty.** Least work, but you cannot see what you are letting in, which is the point of reframing.

## Engine

- `set_canvas` with `layers: "keep"` takes an optional offset in pixels: where the new canvas's top left lies on the old
  one. Without it, centred as now. Documented in `docs/mcp.md`, so MCP gets it too.
- **The rule to test:** after a reframe, every pixel inside both the old and the new canvas is what it was, for every kind
  of layer. What broke it, and what holds it now:
  - the selection and hand-drawn training patches move with the layers;
  - effect sizes are shares of the canvas's short side: each layer has an `effect_scale` that makes up for the change, so the
    settings themselves stay as the user made them;
  - image inputs of a network keep the canvas they were fitted to (`ImageInputSpec.fit`);
  - patterns (Grain, Pixelate, Halftone, Dither) start where they did (`Canvas.origin`);
  - effects go on reading what was cropped away, so a Mirror still reflects it (`Canvas.reach`).
- Exception: when the canvas grows, effects that stopped at the old edge now read past it, so they may change near it.

## Testing

- Engine: the rule above, for CPPN, image, pixel, text, group, masked and effect layers, growing and cropping, off centre,
  portrait to landscape and back; undo.
- UI logic: which size a drag lands on for each combination of keys; the `Shift+G` cycle; `G` for Fill.
- In the real UI: every state of `docs/ui-style.md`'s "Done means", side by side with the mockup, in both themes. Speed of the
  still measured on a project with several layers.

## Left to the builder

Pull distances and opacities (start from the mockup), the still's resolution, where the bar sits, keyboards where
`Ctrl+Alt` is AltGr, and which of `in | px` starts chosen (proposal: the one the canvas is a whole number in, else the last used).
