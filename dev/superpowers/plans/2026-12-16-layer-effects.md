# Layer Effects Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A per-layer stack of effects (first 8: Blur, Sharpen, Edges, Threshold, Colour to alpha, Choke/spread, Twirl, Mirror) that redraws instantly on the canvas, matches in every view, export and training, and lives in an Effects tab drawn as a chain of pictures.

**Architecture:** Each effect is one folder under `src/cppn_maker/effects/` with a spec, a PyTorch `apply` and GLSL passes. Python is the source of truth: the engine sends the catalogue (specs, GLSL, icons) in the `meta` message. The UI runs the GLSL on the cached layer picture, and the engine runs the PyTorch in `layer_rgba` (composite, export, thumbnails, Apply) and in the trainer. A parametrised test checks every folder, including GLSL/PyTorch parity.

**Tech Stack:** Python 3 / PyTorch, pytest, moderngl (new dev dependency, parity test only); React + TypeScript, WebGL2, vitest.

**Spec:** `docs/superpowers/specs/2026-12-16-layer-effects-design.md`. Mockup: `out/ui-mockups/effects/chain.html` (arrangement C), with icons from the same file's `P` set; the training icon is the dumbbell (`train-icons.html`, choice 1).

## Global Constraints

- Branch `app`. Commit as the noreply address in the local git config. Push only when the user asks. Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- **Shared files:** before editing `document/model.py`, `train/trainer.py`, `frontend/src/protocol.ts` or `frontend/src/components/App.tsx`, run `git pull` on `app` (or check `git log` if there is no remote change) and message the "CPM maker feature requests" session with which file and why.
- Write each test first, run it and watch it fail, then implement.
- Engine tests run on the CPU: `CUDA_VISIBLE_DEVICES=-1 .venv\Scripts\python.exe -m pytest -q`. Never leave training running.
- Never touch `target_images/` or `saves/`.
- No colour literals outside `frontend/src/themes/` (`npm run check:theme`). Icons use `currentColor`.
- Help text ≤120 characters. Vocabulary follows `docs/ui-style.md` ("+ Effect", Reset). Right-click resets a control.
- Sizes are fractions of the canvas short side. Effects work on premultiplied RGBA in the app's colour space. Past the rendered edge, samples clamp.
- Pipeline: content → colour settings → enabled effects in stack order → mask → opacity → blend.
- Parity tolerance: max abs error 2/255 per channel on the reference images.
- Budget: every first-slice effect at default settings redraws a 2560×1440 view within one frame (16 ms) on the user's GPU.
- The native app sees UI changes only after `npm run build` and a restart. Tell the user when a rebuild is due.

## Review Focus

1. **A twirl or mirror point on a moved, rotated or scaled layer** must land on the same picture spot on the canvas, in thumbnails, in export and in training. Covered by the Space fixture shared by pytest and vitest (Task 1, Task 6) and by the transformed-layer parity case (Task 6).
2. **Blur near a view edge while zoomed in** must not show a seam or a clamped smear once the engine catches up. Covered by the reach-padded region test (Task 7), and checked by screenshot.
3. **Mirror (unbounded reach) on a large export** (e.g. 8000 px) must finish within the memory guard and match the canvas. Covered by a test in Task 4: a whole-canvas reach renders the layer once per export, not once per tile, and the tiled export equals a one-tile export.
4. **An old project, or one from a newer version with an unknown effect kind,** must open: old files load with no effects, unknown kinds are kept, skipped and warned about, and saved back unchanged. Covered by Task 2 tests.
5. **A paint stroke in progress on a layer that has effects** must show through the effects while drawing, not pop in on release. Covered by the Task 7 check: the detour's input stage shares the stroke and pending code with `LAYER_FRAGMENT`. Checked by screenshot.

---

## File structure

```
src/cppn_maker/effects/
  __init__.py      re-exports: Effect specs API, apply_stack, stack_reach, catalogue
  base.py          Param, EffectSpec, Space, resolve(), GLSL_PRELUDE, split_passes()
  registry.py      discover folders -> {kind: EffectModule}; catalogue(); apply_stack(); stack_reach()
  blur/ sharpen/ edges/ threshold/ colour_to_alpha/ choke/ twirl/ mirror/
    effect.py      SPEC, REACH, apply() (+ example() in 4 of them, in example.py)
    effect.glsl    passes separated by lines "//@pass"
    icon.svg       14x14 viewBox, stroke="currentColor", no fill colours
src/cppn_maker/document/model.py     Effect dataclass; layers gain effects, effects_on; TrainSpec.through_effects
src/cppn_maker/document/serialize.py load/save/validate effects
src/cppn_maker/app/session.py        _op_add_effect/_op_set_effect/_op_move_effect/_op_remove_effect/_op_apply_effects/_op_place_example
src/cppn_maker/composite/compositor.py  layer_rgba runs the stack; padded rendering
src/cppn_maker/export/export.py      padded tiles; whole-canvas cache for unbounded reach
src/cppn_maker/train/trainer.py      training through effects
src/cppn_maker/app/server.py         catalogue in meta
frontend/src/effects/
  catalogue.ts     types for the catalogue; settings defs from a spec
  space.ts         mirrors base.Space (sizes, points, angles -> pixels)
  runner.ts        EffectRunner: compiles passes, runs a stack on a texture (ping-pong RGBA16F)
  icons.tsx        the UI icon set from chain.html (P), as React components
  EffectsTab.tsx   the tab (chain strip, settings, picker)
  effects.test.ts  vitest
frontend/src/gl/compositor.ts   detour for layers with effects
frontend/src/render/scheduler.ts  per-layer padded wanted region
frontend/src/render/ownLook.ts  effects in every small picture
tests/test_effects.py           per-folder checks + per-effect behaviour
tests/test_effects_glsl.py      parity (moderngl; skipped without GL)
tests/test_effect_commands.py   model, serialize, commands, apply, examples
tests/test_train_effects.py     training through effects
tests/fixtures/effect_space.json  shared Space cases (pytest + vitest)
docs/effects.md                 effects style guide
```

**Units convention (decided here, used everywhere):** pixel coordinates are `(column, row)` measured from the raster's first stored row, with pixel `i`'s centre at `i + 0.5`. The engine's `(H, W, 4)` tensors and the GL textures (uploaded without a flip) share this. Params are converted to pixels **on the host** by `resolve()` (Python) and `resolveParams()` (TS), so `apply` and the GLSL only ever see pixels and radians.

---

## Phase 1: Engine

### Task 1: effects package, registry, Blur, per-folder checks

**Files:**
- Create: `src/cppn_maker/effects/{__init__,base,registry}.py`, `src/cppn_maker/effects/blur/{effect.py,effect.glsl,icon.svg}`, `tests/test_effects.py`, `tests/fixtures/effect_space.json`

**Interfaces:**
- Produces:
  - `Param(name: str, kind: Literal["amount","choice","flag","colour","point"], label: str, help: str, default, min: float|None=None, max: float|None=None, choices: tuple[str,...]=(), unit: Literal["size","angle","point",None]=None)`. Note that `unit="angle"` means an orientation, which gets the layer rotation added.
  - `EffectSpec(kind: str, label: str, group: Literal["Blur","Edges","Tone","Alpha","Distort","Stylise"], help: str, params: tuple[Param,...], training: Literal["exact","soft","skip"], local: bool, picture: Literal["split","curve","handle"], training_note: str = "")`. `training_note` (≤120 chars) is required for `soft` and `skip` and empty for `exact`: it says what the surrogate is, or why the effect is left out of training. The UI shows it (Task 8).
  - `Space(region: Region, transform: Transform)` with methods:
    - `.px(size: float) -> float`: canvas units to pixels, `size * 2 * transform.scale / pixel_size(region)`.
    - `.point(xy: tuple[float,float]) -> tuple[float,float]`: a layer-space point to `(col, row)`.
    - `.angle(a: float) -> float`: `a + transform.rotation`, then flipped to row-down pixel axes.
  - `resolve(spec, params: dict, space: Space) -> dict`: fills defaults, clamps to the ranges, converts by unit, maps choice to its index and colour `"#rrggbb"` to a float triple.
  - The effect module contract:
    - `SPEC: EffectSpec`
    - `apply(rgba: Tensor[H,W,4] premultiplied, p: dict (resolved), soft: bool = False) -> Tensor[H,W,4]`
    - `REACH`: `0` (local), `"inf"` (reads anywhere), or `{"param": str, "factor": float, "plus"?: str}`, meaning reach = `factor * params[param] + abs(params[plus])` in canvas units. It is declarative so the UI computes reach from the catalogue without running Python.
  - `base.reach_of(REACH, params: dict) -> float` (`math.inf` for `"inf"`).
  - `registry.effects() -> dict[str, ModuleType]` (cached; folder name = kind).
  - `registry.apply_stack(rgba, effects: list[Effect], space, training: bool = False) -> Tensor`: enabled effects only. Unknown kinds are skipped with one `warnings.warn` per kind. In training, `skip` effects are left out and `soft` effects get `soft=True`.
  - `registry.stack_reach(effects) -> float`: the sum of the enabled effects' reach.
  - `registry.catalogue() -> list[dict]`, one dict per effect: `{kind,label,group,help,training,training_note,local,picture,reach:REACH,params:[...],passes:[glsl...],icon:svg,example:bool}`.
  - `GLSL_PRELUDE: str`: `#version 300 es`, `precision highp float`, `uniform sampler2D uIn` (this pass's input), `uniform sampler2D uOrig` (the effect's input), `uniform vec2 uSize` (pixels), `in vec2 vPx` (pixel coords, centres at .5), `out vec4 outColor`, and `vec4 at(vec2 px)` (bilinear, clamped to the edge). Params arrive as `uniform float|vec2|vec3 p_<name>`.
  - `split_passes(src: str) -> list[str]`: splits on `//@pass` and prefixes the prelude. Each pass defines `vec4 effect()`, and the prelude's `main` writes `outColor = effect()`.

- [ ] **Step 1: Write the failing tests** in `tests/test_effects.py`, parametrised over `registry.effects()`:
  - `test_spec_complete(kind)`: label, group, help and params are present. Every help ≤120 characters and passes the vocabulary list the UI style test uses (reuse it). Defaults are within min/max. Choice defaults are among the choices. The folder has a non-empty `effect.glsl` and an `icon.svg` with `viewBox="0 0 14 14"` and no `#` colours.
  - `test_defaults_change_something(kind)`: `apply` on the reference image `ref_image()` (64×48, a premultiplied asymmetric picture: a soft disc, a hard square, a gradient and transparency) with default params changes the max abs value by more than 1/255.
  - `test_gradients_flow(kind)`, for `training != "skip"`: `apply(x.requires_grad_(), p, soft=True).sum().backward()` gives a finite, non-zero `x.grad`.
  - `test_reach_covers(kind)`, for non-local effects with a finite reach: a 1-pixel change at the centre of a 96×96 image changes no output pixel farther than `ceil(space.px(reach_of(REACH, defaults))) + 1` pixels away (Chebyshev distance).
  - `test_output_premultiplied(kind)`: output in [0,1] and `rgb <= a + 1e-5`.
  - `test_space_fixture()`: every case in `tests/fixtures/effect_space.json` (`{region, transform, size, point, angle} -> {px, point_px, angle_px}`) matches `Space`. Write 4 cases: identity on a 64×48 region of a 4:3 canvas; tx/ty; scale 2; rotation π/6 with an offset region (part of the canvas).
  - Blur only:
    - `test_blur_keeps_constant()`: a constant image stays constant (clamped edges), within 1e-5.
    - `test_blur_keeps_energy()`: one white pixel at the centre of 64×64 with radius 0.02 keeps its alpha sum within 1e-3.
    - `test_blur_reach()`: `reach_of(blur.REACH, {"radius": r}) == 3 * r`.
- [ ] **Step 2: Run `pytest tests/test_effects.py -q`.** Expect a FAIL on the import of `cppn_maker.effects`.
- [ ] **Step 3: Implement `base.py` and `registry.py`**, then Blur:
  - Param `radius`: amount, size, 0–0.1, default 0.01, label "Radius", help "How far the blur spreads, as a share of the canvas's short side."
  - Gaussian with sigma = radius px and taps to ±ceil(3σ), separable, clamped edges, two `//@pass` passes. Radius 0 is the identity.
  - group Blur, training exact, local False, picture split.
  - Draw the icon from the `P.blur` path in `chain.html`.
- [ ] **Step 4: Run `pytest tests/test_effects.py -q`.** Expect a PASS.
- [ ] **Step 5: Commit** "Effects: package, registry, per-folder checks, Blur".

### Task 2: document model and saved files

**Files:** Modify `src/cppn_maker/document/model.py`, `src/cppn_maker/document/serialize.py`. Test: `tests/test_effect_commands.py`.

**Interfaces:**
- Produces:
  - `@dataclass class Effect: id: str; kind: str; enabled: bool = True; params: dict = field(default_factory=dict)`
  - `CPPNLayer`, `ImageLayer` and `FillLayer` each gain `effects: list[Effect] = field(default_factory=list)` and `effects_on: bool = True`. `effects_on` is the Layers-panel fx marker: it switches the whole stack without touching each effect's eye. *Plan's call:* this needs a field, because toggling every `enabled` would lose which ones were off.
  - `TrainSpec` gains `through_effects: bool = True`.
  - `registry.apply_stack` and `stack_reach` return the input / 0 when `layer.effects_on` is False. Callers pass `layer.effects if layer.effects_on else []`; add the helper `active_effects(layer) -> list[Effect]` to `effects/registry.py`.

- [ ] **Step 1: Pull and message the other session** about `model.py`.
- [ ] **Step 2: Write the failing tests:**
  - `test_effects_round_trip`: a layer with two effects (one disabled, custom params) survives `doc_to_json` → `doc_from_json` and is equal.
  - `test_old_file_has_no_effects`: a document JSON without `effects` loads with `[]`, `effects_on=True` and `through_effects=True`.
  - `test_unknown_kind_kept`: `kind: "from_the_future"` loads, `validate` passes, it saves back unchanged, and `apply_stack` warns once and leaves the pixels unchanged.
  - `test_missing_params_take_defaults`: `resolve` of `{}` for blur gives radius 0.01.
  - `test_validate_rejects`: duplicate effect ids within a layer, or a non-dict `params`, raise the module's validation error.
- [ ] **Step 3: Run them.** Expect a FAIL.
- [ ] **Step 4: Implement** the fields, `_layer()` loading (`effects` into `common`), `train_spec` defaults, and `validate`. No `SCHEMA_VERSION` bump: the fields are additive.
- [ ] **Step 5: Run the whole engine suite.** Expect a PASS.
- [ ] **Step 6: Commit** "Document: layer effects and Train through effects".

### Task 3: effect commands

**Files:** Modify `src/cppn_maker/app/session.py`, `docs/mcp.md` (the command list). Test: `tests/test_effect_commands.py`.

**Interfaces:**
- Produces these commands (each one undo step):
  - `add_effect {id, kind, at?: int, params?: dict}`: creates `Effect(id="fx-<hex6>", ...)` and returns it as `created_id`. It inserts at `at`, or appends. An unknown kind raises `CommandError("unknown effect <kind>")`.
  - `set_effect {id, effect, props: {enabled?, params?}}`: merges params.
  - `move_effect {id, effect, to: int}`: `to` is the final index.
  - `remove_effect {id, effect}`.
  - `set_layer` accepts `effects_on`. Add it to `_LAYER_LABELS` with the label "Effects on/off".
- Labels: "Add <Label>", "<Label> settings", "Move <Label>", "Remove <Label>".
- Drags merge through the existing `gesture` argument of `Session.apply`. Nothing new is needed.

- [ ] **Step 1: Write the failing tests:**
  - add, then undo, leaves no effects.
  - set params, then set enabled.
  - move from 0 to 2 of 3 gives the order `[b, c, a]`.
  - remove.
  - an unknown kind raises.
  - `render_key` is unchanged by any effect command (the raster is drawn before effects).
  - two `set_effect` calls with the same gesture make one undo entry.
- [ ] **Step 2: Run them.** Expect a FAIL.
- [ ] **Step 3: Implement the handlers** as `_op_<name>(self, doc, cmd) -> (label, created_id, copy_map)`, using `_find`.
- [ ] **Step 4: Run the tests.** Expect a PASS. Add the four commands and `effects_on` to `docs/mcp.md`.
- [ ] **Step 5: Commit** "Commands: add, set, move and remove effects".

### Task 4: effects in `layer_rgba`, padded regions, export

**Files:** Modify `src/cppn_maker/composite/compositor.py` and `src/cppn_maker/export/export.py`. Tests: `tests/test_compositor.py` and `tests/test_export.py` (add cases).

**Interfaces:**
- Produces:
  - `padded(region: Region, reach: float, canvas) -> tuple[Region, tuple[int,int,int,int]]`: grows the region by `ceil(px(reach))` pixels on each side, without passing the canvas edge (whole-canvas regions grow by nothing). It returns the bigger region and the crop `(left, top, right, bottom)` in pixels. An infinite reach pads to the whole canvas at the same pixel size.
  - `layer_rgba(...)`: same signature. After the colour settings it pads, renders the content and colour settings on the padded region, runs `apply_stack(…, Space(padded_region, layer.transform))`, crops, then applies the mask and opacity. Layers without active effects take the current path (no padding).
- Export: `composite_region` gets padding through `layer_rgba`, so tiles need no change. Exception: a layer whose `stack_reach` is infinite is rendered once per export at full export resolution and cropped per tile. The cache is a dict in `export_document` / `export_layers` passed down as `ctx` state, keyed by layer id.

- [ ] **Step 1: Write the failing tests:**
  - `test_layer_rgba_blurs`: a fill-layer half-square with blur differs from the plain one and still sums to the same alpha within 1%.
  - `test_tiles_match_whole`: export with a blurred layer, tile 64 vs one tile, gives a max abs diff ≤ 1/255. This is the no-seams test.
  - `test_effects_off`: with `effects_on=False` the result is the plain render.
  - `test_unbounded_reach_rendered_once` (Review Focus 3): a document with a Mirror stub kind registered in the test (`reach = inf`, apply = flip) exported in 4 tiles calls `render_layer` for that layer once and equals the one-tile export.
  - `test_clip_uses_base_after_effects`: a layer clipped to a base with a choke stub shows only where the base shows after its effects.
  - `test_order`: colour settings come before effects. A threshold-like stub on a layer with brightness adjust gives the post-adjust result.
- [ ] **Step 2: Run them.** Expect a FAIL.
- [ ] **Step 3: Implement** `padded`, the `layer_rgba` change and the export cache.
- [ ] **Step 4: Run the whole engine suite.** Expect a PASS. Rasterize, thumbnails and targets that are other layers now pick up effects through `layer_rgba`. Check `tests/test_rasterize.py` still passes, since Rasterize uses `render_layer` and keeps effects live.
- [ ] **Step 5: Commit** "Engine: effects in layer_rgba, padded tiles".

## Phase 2: Canvas

### Task 5: the catalogue over the WebSocket

**Files:** Modify `src/cppn_maker/app/server.py` (`_meta`), `frontend/src/protocol.ts` (types), `frontend/src/state/store.ts` (`case "meta"`). Create `frontend/src/effects/catalogue.ts`. Tests: `tests/test_server.py` and `frontend/src/effects/effects.test.ts`.

**Interfaces:**
- Produces:
  - The `meta` message gains `effects: registry.catalogue()`.
  - TS types `EffectParam`, `EffectSpec` (fields as in Task 1, camelCase not needed: keep the names), `Effect {id, kind, enabled, params}`. `LayerBase` gains `effects: Effect[]; effects_on: boolean`, and `TrainSpec` gains `through_effects`.
  - The store holds `effectCatalogue: Record<string, EffectSpec>`.
  - `settingsFor(spec: EffectSpec) -> SettingDef[]` in `catalogue.ts`: params become the existing `frontend/src/settings/` setting definitions.
- [ ] **Step 1: Pull and message the other session** about `protocol.ts`.
- [ ] **Step 2: Write the failing tests:**
  - pytest: the `_meta()` output has `effects` with a blur entry, 2 passes and an icon.
  - vitest: `settingsFor(blurSpec)` gives one amount setting, range 0–0.1, default 0.01.
- [ ] **Step 3: Implement.** Run `pytest`, `npx vitest run` and `npm run build`. Expect a PASS.
- [ ] **Step 4: Commit** "Catalogue of effects sent to the UI".

### Task 6: GLSL parity and the TS Space

**Files:** Create `tests/test_effects_glsl.py` and `frontend/src/effects/space.ts`. Modify `pyproject.toml` (dev extra: `moderngl`), then run `uv lock`.

**Interfaces:**
- Produces:
  - `resolveParams(spec, params, region, transform) -> Record<string, number | number[]>` in `space.ts`. It is the same rule as `base.resolve`, and its uniforms are named `p_<name>`.
  - `run_glsl(passes, rgba, uniforms) -> ndarray` (in the test module): a moderngl standalone context, RGBA32F textures, CLAMP_TO_EDGE, LINEAR. It maps `#version 300 es` to `#version 330`. `uOrig` is the effect's input.
- [ ] **Step 1: Write the failing tests:**
  - pytest `test_parity(kind)`, parametrised, skipped when `moderngl.create_standalone_context()` fails: on `ref_image()` with default params, and with a second params set from `SPEC`'s max values, GLSL vs `apply` max abs error ≤ 2/255.
  - `test_parity_transformed(kind)`: the same on a region with `Transform(tx=.2, ty=-.1, rotation=.5, scale=1.5)`.
  - `test_glsl_compiles(kind)`.
  - vitest: `resolveParams` matches every case in `tests/fixtures/effect_space.json` (import the JSON by relative path).
- [ ] **Step 2: Run them.** Expect a FAIL.
- [ ] **Step 3: Implement `space.ts`** and the test runner. Fix Blur's GLSL until parity holds.
- [ ] **Step 4: Run them.** Expect a PASS, or a SKIP, reported, if no GL context exists.
- [ ] **Step 5: Commit** "Effects: GLSL parity test, Space in the UI".

### Task 7: the GL detour and the scheduler margin

**Files:** Create `frontend/src/effects/runner.ts`. Modify `frontend/src/gl/compositor.ts`, `frontend/src/gl/shaders.ts` and `frontend/src/render/scheduler.ts`. Test: `frontend/src/effects/effects.test.ts`.

**Interfaces:**
- Produces:
  - `class EffectRunner { constructor(gl: WebGL2RenderingContext); setCatalogue(c: Record<string, EffectSpec>): void; run(input: WebGLTexture, width: number, height: number, stack: Effect[], region: Region, toLocal: Affine): WebGLTexture }`. It compiles each pass once (lazily). It ping-pongs `RGBA16F` framebuffers sized to the raster and pooled by size. It returns a premultiplied texture owned by the runner.
  - `planPasses(stack: Effect[], catalogue) -> {kind: string, pass: number}[]` (pure, tested): enabled only, unknown kinds skipped.
  - In `shaders.ts`: extract the source stage of `LAYER_FRAGMENT` (raster sample, pending strokes, live stroke) into a shared GLSL function `vec4 layerSource(vec2 uv)`. Add `SOURCE_FRAGMENT`, which writes `layerSource` → `adjust` → premultiply into the raster's pixel grid. Add a `uniform bool uFromEffects` to `LAYER_FRAGMENT`: when true it samples the runner's output (premultiplied, already adjusted), unpremultiplies, and skips `layerSource`'s stroke code and `adjust`.
  - In `Compositor`: for a layer with active effects, run source → runner. Cache the output per layer, keyed by `raster.key + JSON(adjust, effects, effects_on) + stroke/pending version`, so an idle frame costs nothing. Then draw with `uFromEffects`.
  - In `scheduler.ts`: `paddedRegion(region: Region, reach: number, doc: Doc, maxSide = 4096): Region` mirrors Python `padded`, capped so the long side is ≤ `maxSide` pixels (an unbounded reach lowers resolution rather than growing without end). `wantedRegion` callers that request a layer use it with that layer's reach, computed by `stackReach(effects, catalogue)` in TS from each spec's `reach` (Task 1's `REACH`, same formula as `reach_of`).
- [ ] **Step 1: Write the failing vitest tests:**
  - `planPasses` on `[blur(enabled), unknown, blur(disabled)]` gives 2 passes.
  - `paddedRegion` grows by `ceil(3*0.01*2/pixelSize)` px inside the canvas, stays the same at the canvas edge, and is capped at 4096.
- [ ] **Step 2: Run them.** Expect a FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Verify in the app.**
  - Start the engine: `app --no-window --port 8766` via `preview_start`.
  - Add a CPPN layer and `add_effect blur` through the console's command sender.
  - Check by screenshot that it blurs, that a radius drag updates every frame with no engine round trip (no `render` requests in `read_network_requests` during the drag), and that there are no console errors.
  - Measure a frame time over 60 frames at 2560×1440 (`resize_window`) with `performance.now()` around `draw`: it must be ≤16 ms.
  - A paint stroke on a blurred paint layer shows blurred while drawing (Review Focus 5).
  - Zoom in to an edge and pan: no seam after the engine catches up (Review Focus 2).
- [ ] **Step 5: Commit** "Canvas: effects run in WebGL, padded engine regions".

## Phase 3: The tab

### Task 8: the Effects tab (arrangement C)

**Files:** Create `frontend/src/effects/icons.tsx` and `frontend/src/effects/EffectsTab.tsx`, plus a CSS file in `frontend/src/styles/` with theme tokens. Modify `frontend/src/components/App.tsx` (`Properties()`).

**Interfaces:**
- Consumes: `effectCatalogue`, `settingsFor`, the commands from Task 3, and `<Setting>`.
- Produces:
  - `<EffectsTab layer={layer} />`.
  - The store's `panelTab` accepts `"effects"`, plus `selectedEffect: Record<layerId, effectId>`.
  - `icons.tsx` exports `Icon({name, size=14})` for the names in `chain.html`'s `P`: network, train (dumbbell), layer, fx, through (dumbbell plus amber fx tag via a theme token), apply, plus, eye, eyeoff, dup, del, flask, angle, radius, centre, hand, keep, swirl, turn.
- Behaviour:
  - In `App.tsx`, the tab bar is Network | Train | Layer | Effects for CPPN layers, and Layer | Effects for others. Today `shown = layer.kind === "cppn" ? tab : "layer"`; change it so `"effects"` is honoured for every kind. The label is "Effects", or "Effects 3" when the stack has 3 effects. Every tab button gets its icon.
  - The tab follows `chain.html` exactly:
    - The header holds a Train through switch (CPPN layers only), Apply (Task 15; hidden until then) and + Effect.
    - The strip of numbered step tiles starts from the plain layer. Arrows join the steps, a turn arrow opens each row, and the last step is labelled *result*.
    - An off step is dimmed, with a dashed arrow into it.
    - Hovering a tile shows Duplicate (`add_effect` at index+1 with the same params) and Remove. HTML5 drag-and-drop shows an amber drop bar and sends `move_effect`. Clicking the eye sends `set_effect enabled`.
    - Past three rows the strip scrolls (`max-height` = 3 rows) and `scrollIntoView({block:"nearest"})` keeps the selected tile visible.
    - **Training marks** (asked by the user 16 Dec): a `soft` effect carries a small "≈ surrogate" badge (dumbbell icon plus ≈) on its step tile, in its settings header and on its picker tile; a `skip` effect carries "not trained" (dumbbell struck through). Hovering either sends its `training_note` to the help bar. `exact` effects carry no badge. Vitest: `trainingBadge(spec) -> null | {label, help}` gives null for exact, "≈ surrogate" with the note for soft, "not trained" for skip.
    - Below the strip: number, icon, name, Example button (when `spec.example`), the before/after pair, then the settings via `<Setting>`. Help goes to the help bar.
  - Step tiles show plain coloured squares until Task 9, where they get pictures.
  - Every new control has a visible label and an icon. Right-click resets a setting.
- [ ] **Step 1: Pull and message the other session** about `App.tsx`.
- [ ] **Step 2: Write the failing vitest tests** for the pure helpers in `EffectsTab.tsx`, exported:
  - `chainRows(n: number, perRow: number) -> number[][]`: rows of step indices.
  - `tabLabel(layer) -> string`: "Effects" or "Effects 3".
  - `duplicateCommand(layer, effectId) -> cmd`.
- [ ] **Step 3: Implement.** Then run `npx vitest run`, `npm run check:theme` and `npm run build`. Expect a PASS.
- [ ] **Step 4: Check in the browser pane.**
  - Compare screenshots to `chain.html` with a 2-step and an 11-step stack.
  - Drag to reorder.
  - Toggle an eye.
  - Confirm the `?audit` view shows no unlabelled controls.
- [ ] **Step 5: Commit** "Effects tab: the chain of pictures".

### Task 9: effects in every small picture; the picker

**Files:** Modify `frontend/src/render/ownLook.ts` and `EffectsTab.tsx`. Create `frontend/src/effects/offscreen.ts`.

**Interfaces:**
- Produces:
  - `offscreenRunner() -> {gl, runner: EffectRunner}`: one shared offscreen WebGL2 canvas for the whole app.
  - `ownLook(...)` / `drawOwnLook(...)` gain the layer's active effects, via `upTo?: number` (apply only the first n enabled steps) for the chain tiles and the before/after pair.
  - The picker (+ Effect): a popover of tiles grouped by `spec.group`. Each tile shows the current layer with that effect at default params, drawn via `drawOwnLook` with a temporary stack. The Example mark sits on tiles whose `spec.example` is true.
- [ ] **Step 1: Write the failing test.** Extend the existing "views use ownLook" vitest test with `ownLook` effect plumbing: `stackFor(layer, upTo)` returns the first `upTo` active effects, and none when `effects_on` is false.
- [ ] **Step 2: Run it.** Expect a FAIL.
- [ ] **Step 3: Implement.** The layer list, Train tab, preset and variation tiles all go through `ownLook` already, so they gain effects with no per-view change. Audit each one (WYSIWYG memory): add a blur and confirm every view shows it.
- [ ] **Step 4: Verify.** Run vitest and build, and take screenshots of the layer list, chain tiles and picker with a blurred layer.
- [ ] **Step 5: Commit** "Small pictures and the picker show effects".

## Phase 4: The other seven effects

Each effect is one folder. Task 1's checks and Task 6's parity run on it automatically. Each task adds only that effect's behaviour tests to `tests/test_effects.py`, then implements, runs `pytest tests/test_effects.py tests/test_effects_glsl.py -q`, and commits "Effect: <Label>". Draw icons from `chain.html`. Each effect's `REACH` is given here.

### Task 10: Sharpen and Edges

- **Sharpen**:
  - params: `amount` 0–3, default 1; `radius` size 0–0.05, default 0.004.
  - `out = clamp(x + amount*(x - blur(x)))`, then `rgb = min(rgb, a)`.
  - passes: blur H, blur V, combine with `uOrig`.
  - REACH `{radius, 3}`, exact, group Blur.
  - Tests: constant unchanged; at a hard step edge the bright side exceeds its input (overshoot, before the clamp at 1 for a 0.5→0.8 step).
- **Edges**:
  - params: `width` size 0.0005–0.02, default 0.002 (the Sobel sample distance); `strength` 0–4, default 1; `colour` default `#000000`; `keep` choice ["lines", "lines over layer"], default "lines".
  - `m = clamp(strength * max(|sobel(luma_premult)|, |sobel(alpha)|))`.
  - "lines" gives `(colour*m, m)`; "lines over layer" gives lines-over-input.
  - REACH `{width, 1.5}`, exact, group Edges.
  - Tests: a flat image in "lines" gives alpha 0 everywhere; a vertical step gives alpha > 0.5 in the two columns beside it.

### Task 11: Threshold and Colour to alpha

- **Threshold**:
  - params: `level` 0–1, default 0.5; `softness` 0–0.5, default 0.02; `channel` choice ["luma", "alpha"].
  - luma: `v = smoothstep(level-s, level+s, luma(unpremult rgb))`, output `(v*a, v*a, v*a, a)`.
  - alpha: `a' = smoothstep(...)(a)` with colour kept: `rgb' = rgb/a*a'`.
  - `soft=True` uses `s = max(s, 0.05)`. training_note: "Trains through a smooth step at least 0.05 wide; a hard step has no gradient." training soft, local, picture curve, group Tone.
  - Tests: with softness 0, luma 0.6 maps to 1 and 0.4 to 0; with `soft=True` at softness 0 the gradient at luma 0.52 is non-zero.
- **Colour to alpha**:
  - params: `colour` default `#ffffff`; `range` 0–1, default 0.1; `falloff` 0–1, default 0.3.
  - Unpremultiply, `d = max_c |rgb - colour|`, `t = smoothstep(range, range+falloff, d)`, `rgb' = clamp((rgb - colour*(1-t)) / max(t,1e-4))`, output `(rgb'*t*a, t*a)`.
  - exact, local, group Alpha.
  - Tests: a pixel equal to the colour gets alpha 0; a pixel farther than range+falloff is unchanged; **defining property:** an opaque pixel with 0 < t < 1 composited back over the colour reproduces the input within 1e-4.

### Task 12: Choke / spread

- params: `amount` size −0.05–0.05, default −0.005 (negative chokes, positive spreads); `smooth` size 0.001–0.05, default 0.004.
- Blur RGBA with σ = smooth px. Then `level = Φ(-amount_px/σ)` (the standard normal CDF), so the 0.5 contour of a straight edge moves outward by `amount`. Then `a' = smoothstep(level-0.1, level+0.1, a_blur)`, `rgb' = rgb_blur/max(a_blur,1e-4) * a'`.
- passes: H, V, relevel.
- REACH `{param:"smooth", factor:3, plus:"amount"}`.
- exact, group Alpha.
- Tests: a 0.4-side square spread by +0.02 has alpha sum > the plain one and choked by −0.02 has less; at default the square's corner pixel alpha < 0.5 (rounded).

### Task 13: Twirl and Mirror

- **Twirl**:
  - params: `centre` point, default (0,0); `angle` amount −12.566–12.566 (±4π), default 3.1416, help says turns at the centre; not `unit="angle"`, because it is a twist and not an orientation; `radius` size 0.05–2, default 0.5.
  - For pixel p: `r=|p-c|`; if `r<R`, `θ = angle*(1-r/R)^2` and sample at `c + rot(-θ)(p-c)` (bilinear, clamped); else p.
  - REACH `{radius, 2}`, exact, picture handle, group Distort.
  - Tests: angle 0 is the identity; pixels beyond the radius are unchanged; twirl with the centre on a transformed layer matches the expected pixel (uses Space).
- **Mirror**:
  - params: `centre` point (0,0); `angle` amount `unit="angle"`, 0–3.1416, default 0 (the axis orientation); `segments` amount, integer step 1, 1–12, default 1.
  - segments 1: the side the axis normal points to is reflected over the other.
  - n > 1: polar angle about the centre folded into a wedge of width π/n (kaleidoscope).
  - REACH `"inf"`, exact, picture handle, group Distort.
  - Tests: centre at the grid centre, angle 0, n=1 gives a left-right mirror image within 1e-5; n=4 on a square grid is invariant under 90° rotation within 2/255.

## Phase 5: Training through effects

### Task 14: the trainer, the switch, the caption, a report

**Files:** Modify `src/cppn_maker/train/trainer.py`, `frontend/src/components/TrainTab.tsx` (caption only) and `frontend/src/settings/train.ts` (the `through_effects` setting). Create `tests/test_train_effects.py`.

**Interfaces:**
- Consumes `apply_stack(..., training=True)`, `apply_adjust` / `adjust_alpha` from `composite/adjust.py`, and `active_effects`.
- Produces:
  - `through(layer) -> bool`: `spec.through_effects` and the layer has active effects that are not `skip`.
  - `needs_grid(layer) -> bool`: `through(layer)` and some active non-skip effect is not `local`.
  - In `run()`, where `rgba = made["grid"].reshape(...)`: if `through(layer)`, apply the colour settings (same functions as `layer_rgba`), then `apply_stack(premultiply(rgba), effects, Space(region, layer.transform), training=True)`, then unpremultiply, so the losses keep receiving straight alpha as `to_rgba` gives them today.
  - If `needs_grid` and sampling is scatter or patches, use the grid branch. Report it once through the existing train events as "Effects that read neighbours train on the full grid."
  - The Train tab shows that caption under sampling when `needs_grid` (computed in TS from the catalogue's `local`).
- [ ] **Step 1: Pull and message the other session** about `trainer.py`.
- [ ] **Step 2: Write the failing tests**, on the CPU, 64×64, few steps:
  - `test_through_threshold_changes_loss_input`: with a threshold at level 0.5, the tensor passed to `_loss` is near-binary in luma.
  - `test_through_off_unchanged`: `through_effects=False` gives the same loss input as no effects.
  - `test_gradients_reach_net`: after one step through Blur, the net weights changed.
  - `test_scatter_falls_back`: scatter sampling with Blur uses the grid branch and emits the event once; with Threshold only, scatter is kept.
  - `test_skip_left_out`: a `skip` stub kind is not applied in training.
- [ ] **Step 3: Implement.** Run the engine suite. Expect a PASS.
- [ ] **Step 4: Experiment (report, not a test).** Use the MCP tools on a copy in a scratch project, CPU or a short GPU run, and stop it after. Train each effect through toward a synthetic target (big rendered text or a disc) for 300 steps. Note which ones train well, which are unstable, and what helps (e.g. a threshold's softness). Put the findings in `docs/effects.md` under "Training through".
- [ ] **Step 5: Commit** "Training through effects".

## Phase 6: Examples

### Task 15: examples for four effects

**Files:** Create `example.py` in `colour_to_alpha/`, `choke/`, `threshold/` and `mirror/`. Modify `session.py` (`_op_place_example`) and `EffectsTab.tsx` (the Example button and the picker mark). Test: `tests/test_effect_commands.py`.

**Interfaces:**
- Produces:
  - In each `example.py`: `example(doc: Document, above: str | None) -> list[dict]`, a list of ordinary commands. Layers are named `"<Label> example: <part>"`. Targets are made in code: text via PIL `ImageDraw` with the default font scaled up, or shapes, imported through the existing image-import command with an in-memory or temp asset. Nothing is bundled and `target_images/` is never read.
  - `registry.catalogue()` sets `example: True` for folders with `example.py`.
  - `Session.place_example(kind: str) -> str`, exposed as a WebSocket message (not a document op). It runs `self.apply_all(example(doc, selected))`, so it is one undo step, and returns the id of the layer whose effect should be selected.
  - The four scenes:
    - Colour to alpha: a CPPN layer, plus an image layer of black text on white with colour to alpha `#ffffff`.
    - Choke: a CPPN layer, plus a hard white star or rounded-rectangle image layer with choke −0.01.
    - Threshold: a CPPN layer with threshold 0.5, a target image layer (bold text) marked as target, `through_effects` on, and a goal set so Start works.
    - Mirror: the same pattern with Mirror n=6 and a target disc pattern.
- [ ] **Step 1: Write the failing tests**, parametrised over the 4 kinds:
  - placing adds layers named with the prefix;
  - one `undo` removes them all;
  - for threshold and mirror, the CPPN layer has the effect, a target layer exists, and `through_effects` on, a layer with `target=True` exists, and the CPPN layer's train spec has at least one goal;
  - no file under `target_images/` is opened (monkeypatch `open` / `Path.open` to fail on that path).
- [ ] **Step 2: Run them.** Expect a FAIL.
- [ ] **Step 3: Implement.** Wire the button.
- [ ] **Step 4: Verify.** Run pytest, vitest and build. In the app: Example for Threshold, press Start, watch it train for 20 s, then stop.
- [ ] **Step 5: Commit** "Examples for four effects".

## Phase 7: Apply, the marker, docs

### Task 16: Apply and the Layers-panel fx marker

**Files:** Modify `session.py` (`_op_apply_effects`), `EffectsTab.tsx` (show Apply) and `frontend/src/components/LayersPanel.tsx`. Test: `tests/test_effect_commands.py`.

**Interfaces:**
- `apply_effects {id}`:
  - Renders `layer_rgba` without the mask and with `bake_opacity=False` over the canvas.
  - Builds the image layer exactly as `_op_rasterize_layer` does (reuse its code: factor out `_rasterized(doc, layer, rgba) -> ImageLayer`).
  - Then sets `adjust = ColorAdjust()` and `effects = []`, keeps the mask, opacity, blend and clip, and is one undo step, labelled "Apply effects".
  - No active effects raises `CommandError("no effects to apply")`.
- The LayersPanel row gets an fx icon button (`Icon name="fx"`) when `layer.effects.length > 0`. Clicking it sends `set_layer {effects_on: !effects_on}`, and it is dimmed when off. Title: "Effects on: click to turn them all off." Right-click does nothing extra.
- [ ] **Step 1: Write the failing tests:**
  - apply on a blurred CPPN layer gives an image layer whose `layer_rgba` equals the pre-apply `layer_rgba` within 1/255;
  - after apply, adjust is the default and effects are empty;
  - undo restores the CPPN layer;
  - disabled effects are dropped too;
  - no active effects raises.
- [ ] **Step 2: Run them.** Expect a FAIL.
- [ ] **Step 3: Implement.** Run pytest, vitest, check:theme and build.
- [ ] **Step 4: Check by screenshot:** the marker toggles and the canvas follows.
- [ ] **Step 5: Commit** "Apply effects; fx marker in the layer list".

### Task 17: docs

**Files:** Create `docs/effects.md`. Modify `docs/guide.md` and `docs/mcp.md` (`apply_effects`, `effects_on`, `through_effects`, `place_example`), and `CLAUDE.md`'s layout block (`effects/`).

- [ ] **Step 1: Write `docs/effects.md`** in the manner of `docs/ui-style.md`, covering:
  - the folder shape and the module contract (Task 1 Interfaces);
  - units (canvas short side), Space, and the pixel convention;
  - reach and `local`;
  - training rules exact/soft/skip, with the Task 14 findings;
  - when an effect gets an example (the spec's rule);
  - icon rules (14×14, currentColor);
  - help length and vocabulary;
  - the checklist for adding an effect (folder, the tests that run automatically, the parity skip on machines without GL, `docs/mcp.md` needing nothing new).
- [ ] **Step 2: Update `guide.md`** with an Effects section: the tab, the chain, Train through, Apply, Examples.
- [ ] **Step 3: Run `pytest -q`** (a test checks that the MCP doc lists every op, if one exists). Expect a PASS.
- [ ] **Step 4: Commit** "Docs: effects guide, user guide, MCP commands". Tell the user the UI needs a rebuild and an app restart to try it.
