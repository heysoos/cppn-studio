# Gradient mix: build plan

**Goal:** Pixels / Gradient / Laplacian sliders on the image goal, where a slider at 0 costs nothing.
**Spec:** `../specs/2026-12-24-gradient-mix-design.md` (approved 2026-12-24). Built in one session, on
`app`, left uncommitted beside the crash-guard work already there.

## Decisions the spec left open

- New `train/edges.py`; it takes its Gaussian kernels from `maps.py` (`kernel`, now with order 2).
- Both filters are one row convolution and one column convolution of `layer - target`, whatever is on.
- Edge size is a true share of the canvas's short side on the grid, also when the grid is fitted to a
  cut-out. A patch uses the grid's sigma in pixels, so it reads finer edges. Never below 0.6 px.
- Scales keep sigma in pixels, so each smaller copy reads edges twice as wide.
- Balance: `reference / the target's own G or L`, at most 100. Reference: the target's variance
  (at least 0.05²); 1 for Structure.
- `Trainer._gains` keeps one entry a goal, valid while its target tensor and settings are the same.
- The four `mix_` fields are left out of the JSON while all are default, so the UI reads them with
  defaults (`mixOf`).

## Tasks

1. **Document:** fields, validation, schema 14, left out when default. `tests/test_gradient_mix.py`.
2. **Loss:** `edges.kernels`, `edges.derivatives`, `edges.losses`, `edges.gains`, `edges.strength`. Tests: zero on
   equal pictures; blind to a level shift, and L to a ramp; same as filtering both pictures; a flat
   target is finite; no pull at a see-through border.
3. **Trainer:** `_loss`, `pointwise`, `picture_bytes`, `trains()` (a goal with every slider at 0 is
   not run), chart, edge picture. Tests: switched-off terms are never called; the default loss is
   unchanged; grid, area, scatter and patches run; only-zero goal stops with the usual message.
4. **UI:** registry, `mixOf`, the Mix fold, its closed line, the edge picture. vitest.
5. **Docs:** guide, mcp, changelog.
6. **Checks:** full pytest and vitest, theme check, build, `bench_app.py` (new rows, `--versus`), memory
   per pixel measured on the card, the real UI in every state, a cold label test, leftovers.
7. **Comparison:** five mixes on a portrait and a line drawing, same seed and steps.

## Easy to get wrong

- A goal that trains only opacity ignores the mix and stays scattered.
- Pixels 0 on a cut-out: colours free, opacity still trained.
- A tiny canvas or patch, smaller than the filter.
- Dragging Edge size during a run: no growing cache.
- A project saved with a mix, set back to default, opens in 0.3.1 again.
