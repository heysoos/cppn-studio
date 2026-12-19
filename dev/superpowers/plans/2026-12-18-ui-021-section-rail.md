# 0.2.1 Section Rail Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The Network and Train tabs show one section at a time, picked from a rail of picture
buttons. Inputs gets an equation editor window. Sliders get thinner, can sit in pairs, and
sub-labels get a new look.

**Architecture:**
- A small pure module (`kit/rail.ts`) holds which rail section is chosen per tab and saves it like
  fold state.
- A `Rail` component lays out the rail beside a pinned top and the chosen section.
- NetworkTab and TrainTab hand their sections to it.
- The equation editor is a movable window, opened through `useUi`'s dialog like the palette window.
- The three looks are CSS on the existing `.meter-row` and `.kit-label`, plus one `Pair` wrapper.

**Tech Stack:** React 18 + TypeScript, zustand, vitest (`renderToStaticMarkup`, no DOM), plain CSS
with theme variables.

**Spec:** `docs/superpowers/specs/2026-12-18-ui-021-section-rail-design.md`. The approved look is
`out/ui-mockups-021/mock-b.html` (open it in a browser). Its rail CSS is `out/ui-mockups-021/mock-b.css`.

## Global Constraints

- No feature is added or removed. Every control keeps its behaviour, help text and right-click reset.
- Unchanged: the Layers panel and list, the Layer tab, the Effects tab, the tiles' look, number fields,
  goal cards, and the orange for changed values.
- Network rail order: Presets, Inputs, Output, Architecture, Weights. Inputs is chosen the first time.
- Train rail: Goals (the Objectives section), Learning, Warmup (Warmup and gradients), Sampling.
- Pinned above the rail: in Network, the Network section; in Train, `.run-top` and Run.
- "Layers" is renamed "Architecture" (section title and rail label "Arch.").
- Colours only from `themes/` (`npm run check:theme` passes).
- Labels are short and technical. Port the mockup detail for detail.
- Branch `app`. Commit only when the user says so; never touch `saves/` or `target_images/`.
- The user runs the native app: say that it needs `npm run build` and a restart.

## Review Focus

1. **A diagram pill click** (an input, latent ×16, the output, a layer column or an activation)
   switches the rail to the section that edits it, then flashes and focuses the setting, as today.
   The test is in Task 1; the wiring is in Task 3.
2. **A slider with a colour strip** (the hue and saturation meters in the palette window) still
   shows its strip, which now forms the track. Checked in the browser in Task 6.
3. **A saved rail choice that no longer exists** (e.g. "Latent", "Layers", or rubbish in
   localStorage) falls back to the tab's first choice. The test is in Task 1.
4. **The equation window** while the selection changes:
   - It edits the selected CPPN layer, and closes if a non-CPPN layer is selected.
   - Esc closes it.
   - A function chip inserts into the field focused in the window.
   Checked in Task 4.
5. **A narrow side panel** (dragged to its minimum width): paired sliders stack to one column and
   the rail keeps its 60px. The CSS is in Task 7, checked in the browser.

---

### Task 1: Rail state

**Files:**
- Create: `frontend/src/kit/rail.ts`
- Create: `frontend/src/kit/rail.test.ts`
- Modify: `frontend/src/kit/netEdit.ts` (`sectionFor`)
- Modify: `frontend/src/kit/netEdit.test.ts` (the existing `sectionFor` cases, if any)

**Interfaces:**
- Produces:
  - `type RailTab = "network" | "train"`
  - `chosenOf(saved: Record<string, string>, tab: RailTab, names: string[], first: string): string`:
    the saved name if it is in `names`, else `first`.
  - `stepRail(names: string[], current: string, dir: 1 | -1): string`: wraps at both ends.
  - `setRail(tab: RailTab, name: string): void`
  - `useRail(tab: RailTab, names: string[], first: string): [string, (name: string) => void]`:
    persisted in localStorage `"cppn:rail"`, with the same store pattern as `kit/fold.ts`.
  - `sectionFor(link)` now returns rail names:
    - `"z"` → `"Inputs"`
    - `"out"` → `"Output"`
    - `layer:*` and `act:*` → `"Architecture"`
    - anything else → `"Inputs"`

- [ ] **Step 1: Write the failing tests**

```ts
// kit/rail.test.ts
const NET = ["Presets", "Inputs", "Output", "Architecture", "Weights"];
it("keeps what was chosen", () => expect(chosenOf({ network: "Weights" }, "network", NET, "Inputs")).toBe("Weights"));
it("falls back when the saved one is gone", () => {
  expect(chosenOf({ network: "Latent" }, "network", NET, "Inputs")).toBe("Inputs");
  expect(chosenOf({}, "train", ["Objectives"], "Objectives")).toBe("Objectives");
});
it("steps with wrap", () => {
  expect(stepRail(NET, "Weights", 1)).toBe("Presets");
  expect(stepRail(NET, "Presets", -1)).toBe("Weights");
});
// kit/netEdit.test.ts
it("sends diagram links to rail sections", () => {
  expect(sectionFor("z")).toBe("Inputs");
  expect(sectionFor("out")).toBe("Output");
  expect(sectionFor("layer:2")).toBe("Architecture");
  expect(sectionFor("act:0")).toBe("Architecture");
  expect(sectionFor("input:1")).toBe("Inputs");
});
```

- [ ] **Step 2: Run them and check they fail.** Run `cd frontend; npx vitest run src/kit/rail.test.ts src/kit/netEdit.test.ts`. Expect FAIL: there is no module `./rail`, and `sectionFor("z")` is `"Latent"`.
- [ ] **Step 3: Implement `kit/rail.ts` and update `sectionFor`.**
- [ ] **Step 4: Run them and check they pass.** Run the same command. Expect PASS.

### Task 2: Rail component, fixed sections, icons

**Files:**
- Create: `frontend/src/components/Rail.tsx`
- Create: `frontend/src/components/rail.test.tsx`
- Modify: `frontend/src/components/controls.tsx` (`Section`: new prop `fixed?: boolean`)
- Modify: `frontend/src/components/icons.tsx` (seven rail icons)
- Modify: `frontend/src/styles/app.css` (rail styles; port `.mk-rail*` from `mock-b.css`, renamed `.rail*`)

**Interfaces:**
- Consumes: `useRail` and `stepRail` (Task 1).
- Produces:
  - `type RailItem = { name: string; label?: string; icon: ReactNode; content: ReactNode }`
  - `Rail({ tab, items, first, pinned }: { tab: RailTab; items: RailItem[]; first: string; pinned?: ReactNode })`,
    which renders:
    - `div.rail-tab`;
    - `nav.rail[role=tablist][aria-orientation=vertical]`, with one `button.rail-item[role=tab]` per
      item (`aria-selected` on the chosen one; Up/Down call `stepRail`);
    - `div.rail-body`, holding `pinned` and then only the chosen item's `content`.
  - `Section fixed`: a plain `h3` heading (no fold button, no chevron), always open, actions shown.
  - Icons, as SVG `viewBox="0 0 24 24"` with stroke `currentColor` 1.5 and round caps, copied from
    the `I` object in `out/ui-mockups-021/mock-b.js`: `RailInputsIcon`, `RailArchIcon`,
    `RailWeightsIcon`, `RailGoalsIcon`, `RailLearningIcon`, `RailWarmupIcon`, `RailSamplingIcon`.
    Also `RailOutputSwatch`, an `i.rail-swatch` with a 135° r→g→b gradient from `--c-chan-*`.
  - The Presets picture is `<Thumb layer={layer} />` from `LayersPanel.tsx`, the layer's own
    thumbnail. *My call:* preset previews are only drawn while the grid is shown, so they can't
    serve as the icon.

- [ ] **Step 1: Write the failing tests** (`rail.test.tsx`, using `renderToStaticMarkup`):
  - a Rail with items A and B and `first="B"` has `aria-selected="true"` once, on B;
  - it contains B's content and not A's;
  - it renders `pinned` before the content;
  - `<Section fixed title="Inputs">x</Section>` contains `<h3>Inputs</h3>` and not `section-fold`;
  - each rail icon renders `<svg`.
- [ ] **Step 2: Run them and check they fail.** Run `npx vitest run src/components/rail.test.tsx`. Expect FAIL: there is no module `./Rail`.
- [ ] **Step 3: Implement.** The CSS values come from `mock-b.css`:
  - rail column 60px, sticky `top:0`, background `--c-well`;
  - each picture in a 34×30 box with a 7px radius;
  - the chosen item gets `--c-accent-soft` fill, an accent ring, and a 2×26px accent bar at the left;
  - labels 10px, `--c-ink-faint`.
- [ ] **Step 4: Run them and check they pass.** Run the same command. Expect PASS.

### Task 3: Network tab on the rail

**Files:**
- Modify: `frontend/src/components/NetworkTab.tsx`
- Create: `frontend/src/components/InputParts.tsx`

**Interfaces:**
- Consumes: `Rail` and `Section fixed` (Task 2); `setRail` and `sectionFor` (Task 1).
- Produces two components, both used again by Task 4:
  - `FourierSettings({ layer, restart })`: the Fourier toggle and its settings, moved verbatim from
    the Layers section. It renders nothing unless `net.activation === "tanh"`, as today.
  - `LatentSettings({ layer })`: the Constellation or Bars, the `z_dim` setting, and the four latent
    actions (snap back, randomise, zero, lock), moved from the Latent section header to a row beside
    the sub-label.

- [ ] **Step 1: Rebuild the layout.**
  - `NetworkTab` returns
    `<Rail tab="network" first="Inputs" pinned={<Section fixed title="Network" …>(as today)</Section>} items=[…]>`.
  - The items, in this order:
    - **Presets**: `PresetGrid`.
    - **Inputs**: `InputsEditor` with `full={false}`. Then a `kit-label` "Fourier features" and
      `FourierSettings`; then a `kit-label` "Latent" and `LatentSettings`. The header actions are the
      inputs lock and an **Editor** button (Task 4).
    - **Output**: as today.
    - **Architecture**: `ShapeRows`, activation family and the ω settings, without Fourier.
    - **Weights**: as today.
  - Each item's content is a `<Section fixed title=…>`. The section titles are Presets, Inputs,
    Output, Architecture and Weights.
- [ ] **Step 2: Retarget `pick(link)`.** It calls `setRail("network", sectionFor(link))` in place of
  `setFold`; the double rAF, scroll, focus and flash stay. Remove the `setFold` import if it is unused.
- [ ] **Step 3: Check it.**
  - Run `npx vitest run`. Expect all to pass.
  - Run `npm run build`. Expect no type errors.
  - Run the app (`cli app --no-window --port 8766`), click each diagram pill and confirm the right
    section opens with the setting flashed (Review Focus 1).

### Task 4: Equation editor window

**Files:**
- Create: `frontend/src/components/EquationWindow.tsx`
- Modify: `frontend/src/components/InputsEditor.tsx` (prop `full?: boolean`, default `true`)
- Modify: `frontend/src/actions.ts` (the dialog union gains `"equations"`)
- Modify: `frontend/src/components/NetworkTab.tsx` (Editor button; render the window)
- Modify: `frontend/src/styles/app.css` (`.eqw*`; port `.mk-eq*` from `mock-b.css`)
- Test: `frontend/src/components/rail.test.tsx` (add a case)

**Interfaces:**
- Consumes: `FourierSettings` and `LatentSettings` (Task 3).
- Produces:
  - `EquationWindow({ layer, setNet, mayRestart, restart, onAddImage, onClose })`.
  - `InputsEditor full={false}` leaves out `.expr-palette` and the "Randomise picks from"
    `details.fold`. Everything else is unchanged.
  - `export function ExprPalette({ onInsert }: { onInsert: (snippet: string) => void })`: the chip
    grid, extracted so the window and the test can use it.

- [ ] **Step 1: Write the failing test.**
  `renderToStaticMarkup(<ExprPalette onInsert={() => {}} />)` contains `expr-palette`, `>sin<` and
  `>smoothstep<`.
- [ ] **Step 2: Run it and check it fails.** Run `npx vitest run src/components/rail.test.tsx`. Expect FAIL: `ExprPalette` is not exported.
- [ ] **Step 3: Implement.**
  - The window:
    - modelled on `PaletteWindow`: `scrim scrim-faint`, a `role="dialog"` box titled "Inputs",
      `useMovable("equations")`, Esc closes;
    - a title bar with the name and a dim hint: "equations · functions · Fourier · latent";
    - the body is a two-column grid (1.6fr | 1fr):
      - left: `InputsEditor full` (rows, + Input / + Image, functions, Randomise settings);
      - right: `kit-label` Fourier features + `FourierSettings`, then `kit-label` Latent + `LatentSettings`;
    - width `min(880px, 100vw − 100px)`, opening centred 64px from the top.
  - The Editor button: an expand icon and "Editor", `help="Inputs in a bigger window, with the
    functions, Fourier and latent."`. It calls `useUi.getState().open("equations")`.
  - Render the window in `NetworkTab` when `dialog === "equations"`. Since it lives inside NetworkTab,
    it follows the selected CPPN layer and unmounts when the tab does (Review Focus 4).
- [ ] **Step 4: Check it.**
  - Run `npx vitest run`. Expect PASS.
  - In the browser:
    - open the window;
    - type in a field, click a chip, and see it inserted;
    - switch to another CPPN layer and see the window show that layer;
    - select a paint layer and see the window gone;
    - press Esc and see it close.

### Task 5: Train tab on the rail

**Files:**
- Modify: `frontend/src/components/TrainTab.tsx`

- [ ] **Step 1: Move the sections onto the rail.**
  - `TrainTab` returns `<Rail tab="train" first="Objectives" pinned={<>{run-top}{run-spacer}{Run section}</>} items=[…]>`.
  - The items, with their titles and rail labels:

    | Section title | Rail label | Icon |
    |---|---|---|
    | Objectives | Goals | RailGoalsIcon |
    | Learning | Learning | RailLearningIcon |
    | Warmup and gradients | Warmup | RailWarmupIcon |
    | Sampling | Sampling | RailSamplingIcon |

  - Each becomes `Section fixed`, and the Run section too. Contents are unchanged.
- [ ] **Step 2: Keep the chart shrink working.** `useScrolled(topRef)` still reads the tab body's
  scroll. Check that `.run-top` stays sticky inside `.rail-body`; if the rail sits under it, give the
  rail `z-index` 1 and `.run-top` 2.
- [ ] **Step 3: Check it.**
  - Run `npx vitest run` and `npm run build`. Expect both to pass.
  - In the browser:
    - each rail item shows its section;
    - Start/Stop and the chart stay on top while scrolling Sampling;
    - "+ Goal" still opens its menu.

### Task 6: Thin sliders

**Files:**
- Modify: `frontend/src/styles/app.css` (the `.meter-row` block, lines ~332–430)

- [ ] **Step 1: Restyle.** Port the `body.i-slider` rules from `mock-b.css` onto `.meter-row` itself:
  - the name and value on one line, 30px tall with 6px bottom padding;
  - a 2px track at `bottom: 3px` in `--c-line`, filled to `--f` in `--c-accent`;
  - a 10px round knob at `--f` (`::before`): `--c-bench` fill with an accent ring, filled with accent
    on hover or drag;
  - the default tick becomes 1px wide and 6px tall in `--c-ink-dim`.

  The drag (`ROW_PX`), hover value colour, locked state, `meter-edit` and data attributes don't change.
- [ ] **Step 2: Keep colour strips.** `.meter-strip` moves onto the track (`bottom: 3px`, height
  2px), and the accent fill is dropped wherever a strip is shown
  (`.meter-row:has(.meter-strip)`). Review Focus 2.
- [ ] **Step 3: Check it.**
  - Run `npx vitest run src/meter.test.tsx` and `npm run check:theme`. Expect both to pass.
  - In the browser, check sliders in Network, Train, Effects and the palette window, including hue
    and saturation.

### Task 7: Paired sliders

**Files:**
- Modify: `frontend/src/components/controls.tsx` (`Pair`)
- Modify: `frontend/src/styles/app.css` (`.meter-pair`)
- Modify: `NetworkTab.tsx`, `InputParts.tsx`, `TrainTab.tsx` (wrap the pairs)
- Test: `frontend/src/meter.test.tsx` (add a case)

**Interfaces:**
- Produces: `Pair({ children }: { children: ReactNode })` renders `div.meter-pair`.

- [ ] **Step 1: Write the failing test.** `renderToStaticMarkup(<Pair><i/><b/></Pair>)` contains
  `class="meter-pair"`.
- [ ] **Step 2: Run it and check it fails.** Run `npx vitest run src/meter.test.tsx`. Expect FAIL: there is no `Pair`.
- [ ] **Step 3: Implement.**
  - CSS:
    - `.meter-pair{display:grid;grid-template-columns:1fr 1fr;gap:0 10px;container-type:inline-size}`;
    - inside `@container (width < 280px)`, one column (Review Focus 5).
  - Wrap these five pairs and no others:
    - Input scale + Latent scale;
    - Fourier count + Feature scale;
    - Sine first ω + hidden ω;
    - Patch min + Patch max;
    - Latent noise + Coordinate noise.
    *My call* on which ones: they are true neighbours on the same scale.
- [ ] **Step 4: Check it.**
  - Run `npx vitest run`. Expect PASS.
  - In the browser, see the pairs side by side; drag the panel splitter to its narrowest and see
    them stack.

### Task 8: Sub-labels

**Files:**
- Modify: `frontend/src/styles/kit.css` (`.kit-label`, line ~75)

- [ ] **Step 1: Restyle.**
  - `.kit-label`: `align-items:center; gap:8px; font-size:9.5px; letter-spacing:.12em; font-weight:600`.
  - `.kit-label::after`: `content:""; flex:1; height:1px; background:var(--c-line-soft)`.
  - `.kit-label span{order:1}`, so a trailing value sits after the rule.
  - Drop `margin-left` so the rule aligns with the controls.
  - Leave `.goal-chart .kit-label` as it is: add `.goal-chart .kit-label::after{content:none}`.
- [ ] **Step 2: Check it.**
  - Run `npm run check:theme`. Expect PASS.
  - In the browser, look at Output (ALPHA), the Train goal card (TRAINS), the palette window and
    All effects.

### Task 9: Docs, full check, side-by-side

**Files:**
- Modify: `docs/guide.md` (Network and Train sections: the rail, Architecture, Inputs holding
  Fourier and Latent, the Editor window)
- Modify: `CHANGELOG.md` (an "Unreleased" entry, one line per change)
- Modify: anywhere else `grep -rn "Layers section\|Latent section" docs` finds them

- [ ] **Step 1: Update the docs** from the spec's "What changes" list.
- [ ] **Step 2: Run everything.** Run `.venv\Scripts\python.exe -m pytest -q`; in `frontend`, run
  `npx vitest run`, `npm run check:theme` and `npm run build`. All must pass.
- [ ] **Step 3: Compare with the mockup.** Run the app and compare it by eye with `mock-b.html`,
  side by side, for every Network and Train rail item and the Editor window. Fix any difference.
- [ ] **Step 4: Report** to the user what to rebuild and restart, and ask before committing.
