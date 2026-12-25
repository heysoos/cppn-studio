# Canvas box and grid: plan

> Carried out natively in one session (superpowers:executing-plans), as the owner said "build it" after approving the spec.

**Goal:** Reframe the canvas by hand with a box that can snap to good sizes, and a grid on `G`.

**Architecture:** The engine's `set_canvas` learns an offset and leaves the art untouched. A still of the art past the canvas
is one HTTP picture made with that same code. The page adds one folder, `frontend/src/canvasBox/`: pure size and box logic,
a small store, grid drawing, and one overlay component inside the canvas view.

**Spec:** `dev/superpowers/specs/2026-12-25-canvas-box-design.md`. **Mockup:** `dev/prototypes/canvas-box.html`.

## Constraints
- `Ctrl` snaps, `Shift` keeps proportions, `Alt` about the centre, nothing held is free. Snap button off at first.
- `G`: Highlight, On, Off everywhere; the box starts at Highlight, the plain view Off; each remembered. Fill is `Shift+G`.
- Nothing in the document changes before Apply; Apply is one undo step.
- Colours only from themes; help 120 characters at most; labels are nouns already used in the app or Photoshop.

## Review focus (each has a test)
1. Cropping past the middle, and growing on one side only: the art stays at its pixels.
2. Portrait to landscape with a blurred, a text and an image-input layer: same pixels.
3. Undo while the box is open: the box closes and applies nothing stale.
4. A very small or very large canvas: every drag still gives a whole size of at least 16 px.
5. A press or key meant for a layer while the box is open: does not reach it.

## Tasks
- [ ] **1. Engine, `set_canvas` keeps the art.** `session.py`, `render/layer.py`, `model.py`, `paint/selection.py`; `tests/test_reframe.py`.
  - `{"op": "set_canvas", "props": {...}, "layers": "keep", "offset": [x, y]}`: whole pixels, the new top left on the old canvas; refused with `fit`.
  - `ImageInputSpec.fit: [aspect, scale, x, y] | None`: the canvas an input was fitted to; None is the canvas as it is.
  - `selection.placed(selection, scale, x, y)`: a selection moved with the art. Drawn patches move the same way.
  - Effect sizes are multiplied so they stay the pixels they were; effect points follow a layer whose own units change.
- [ ] **2. Engine, the still.** `Session.surroundings(box, width, height, should_cancel) -> (H, W, 4) uint8`, `GET /api/surroundings`; same test file.
- [ ] **3. Page logic.** `canvasBox/sizes.ts` (`land`), `canvasBox/box.ts` (`pull`), `canvasBox/state.ts` (open, rect, snap, unit, grid modes), tests beside them.
- [ ] **4. Page, the box.** `canvasBox/draw.ts`, `CanvasBox.tsx`, `CanvasBoxBar.tsx`; wiring in `CanvasView`, `App`, `TopBar`, `actions.ts`, `shortcuts.ts`.
- [ ] **5. Look at it.** Every state beside the mockup, both themes, speed of the still.
- [ ] **6. Docs.** `guide.md`, `mcp.md`, `CHANGELOG.md`, `CLAUDE.md` layout; full tests; `leftovers.py`.
