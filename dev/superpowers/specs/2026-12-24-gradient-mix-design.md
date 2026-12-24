# Pixels / Gradient / Laplacian mix on the image goal

Status: approved and built (2026-12-24), not released. Replaces section 2 ("Gradients
compare") of `2026-12-21-map-objective-design.md`.

## Why

The owner wants to train towards a target's gradients, and to try pairings in the studio: pixel +
gradient, gradient + Laplacian, all three. Expected: gradients sharpen edges, which CPPNs learn
late; without pixels the target's drawing appears in colours the network picks.

Not goals: the Map goal's Direction feature, the Gradient / Laplacian / Curl flow effects, a new
goal kind. A project that does not use the mix must train exactly as before.

## Approaches

| Approach | Trade-off |
|---|---|
| **Loss term sliders on the image goal (picked by the owner)** | One goal, easy to blend; three or four more controls |
| Gradient and Laplacian as Compare choices | Small UI change; pairing needs duplicate goals kept in sync by hand |
| Trial script first | Evidence before UI; nothing to play with |

## The card

A fold named **Loss terms** (first called Mix), below Match (first called Compare), closed by default:

| Slider | Range | Default | Field |
|---|---|---|---|
| Pixels | 0–2 | 1 | `mix_pixels` |
| Gradient | 0–2 | 0 | `mix_gradient` |
| Laplacian | 0–2 | 0 | `mix_laplacian` |
| Edge size | 0.2–5% of the short side, log | 0.5% | `mix_size` |

- Edge size shows only while Gradient or Laplacian is above 0. Beside it, a small picture of the
  target's edges read at that size, updated as it moves.
- The fold's closed line shows the mix when it is not the default, e.g. "Pixels 1 · Gradient 0.5" (numbers alone when all three count).
- Hidden for vignettes and for goals that train opacity only.
- Right-click resets each slider, as everywhere.
- The goal's chart gains an edge-strength histogram while Gradient or Laplacian is above 0.

## The loss

    loss = pixels · (today's loss) + gradient · G + laplacian · L

- **G** compares the x and y derivatives of a Gaussian, **L** the Laplacian of a Gaussian, both at
  Edge size. Reuse the filters in `train/maps.py`, moved to where both can import them.
- **Follows Compare:** each trained colour with Colour, brightness with Brightness or Structure.
- **Follows** Errors, Detail, Scales, and "Match the pattern, not the overall level".
- **Balance:** G and L are divided by the target's own gradient or Laplacian strength, and, for
  Colour and Brightness, multiplied by the target's own variance, so equal sliders pull about
  equally. The factors come from the whole target, with a floor for flat targets, and are cached
  with it: never worked out per patch, where a flat patch would blow them up.
- **See-through parts:** the layer's own picture, held fixed, stands behind the target, as in
  `structure_loss`. A cut-out's border does not become a false edge.
- **Opacity** trains as today, outside the mix. "Outside target" is unchanged.
- **All three at 0:** the goal's colours are not trained. If nothing else is, the run stops with
  the usual "Add an objective" message.

## Trainer

- With G or L on, the goal reads neighbours: `pointwise` is false, so Scattered sampling trains it
  on the fitted grid, as Structure.
- Patches work: Edge size is measured in the even grid's pixels, so a close-up reads finer edges.
- `picture_bytes` gets a measured figure for the two terms.

## Speed

- **A term at 0 is never computed**, Pixels included: no filters, no cached factors, no video memory
  set aside. The default mix takes today's path, and Scattered stays scattered.
- **Filter the difference, once.** Derivatives are linear, so G and L filter `layer - target`
  instead of each picture: half the filtering, and the target needs none per step.
- **Share passes.** The filters are separable (a row pass, then a column pass), and G and L share
  the passes they have in common. Brightness and Structure filter one plane, not three.
- **Large Edge sizes run on a smaller copy**, so the cost does not grow with the slider.
- Kernels and the balance factors are worked out once and kept until the target, size or
  resolution changes. Nothing is read back from the GPU in a step.
- The edge picture and the edge histogram are made only while they are showing.
- **Bench** (`scripts/bench_app.py --versus`): default mix no slower than before, beyond noise; the
  step time and memory added by G, L and both are reported to the owner.

## Files and commands

- The four fields go on `Objective`, with validation, `protocol.ts` and the settings registry.
- Schema 14, needed only when a goal's mix is not the default. Default fields are left out when
  saving, as the Map fields are, so other projects still open in 0.3.1 or 0.3.2 as they do now.
- MCP takes the fields through `apply`; `docs/mcp.md` and `docs/guide.md` describe them.
- `CHANGELOG.md`, under Unreleased.

## Tests (logic, not convergence)

- G and L are 0 for equal pictures and above 0 for a moved edge; both ignore a brightness shift, L
  also a smooth ramp (away from the canvas border).
- Default mix gives exactly the same loss as before.
- A term at 0 is not called (its function is replaced by one that fails), for each of the three.
- Filtering the difference gives the same loss as filtering both pictures.
- A see-through target's border adds no loss when the layer matches inside it.
- Flat target: finite loss. All sliders 0: no crash.
- A few CPU steps on the grid, Scattered and Patches: finite loss, weights change.
- Save and load; the schema number with and without a mix; bad values rejected.
- UI: vitest for visibility and the fold's line; then driven and screenshotted in every state.

## After it is built

Compare pixel, Structure, pixel + gradient, gradient + Laplacian and all three on a portrait and a
line drawing, same seed and steps. If the Laplacian adds nothing visible, propose dropping it before
release. The owner decides.

## Left to the builder

Where the shared filters live, the look of the edge picture, the floor's value.
