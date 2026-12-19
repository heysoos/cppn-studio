# 0.2.1 UI: section rail

Mockup: `out/ui-mockups-021/mock-b.html` (the approved look). The usage audit behind it is in
`out/ui-mockups-021/findings.md`.

## Why

The settings changed most often sit at the bottom of long tabs. In the Network tab, Output is about
2700px down and Weights is 776px tall. Everything is open, and sections run together visually.
The fix is to reorganise: no feature is added or removed.

## What changes

**Network tab**
- The Network section (diagram, scales, seed, Variations) stays pinned at the top.
- Below it, a rail of picture buttons shows one section at a time, in this order: Presets, Inputs,
  Output, Architecture, Weights. Inputs is shown first.
- Layers is renamed **Architecture**. Its Fourier features toggle and settings move to Inputs.
- **Inputs** holds the input rows, + Input / + Image, Fourier features (toggle and settings) and
  Latent (radar and Dimensions). Latent is no longer a section of its own.
- The helper-function grid and "Randomise picks from" leave the tab. An **Editor** button in the
  Inputs header opens an equation editor window, a movable window over the middle of the screen
  like All Effects. It holds:
  - on the left: the input rows with wide fields, and under them the function grid and Randomise settings;
  - on the right: Fourier features and Latent.

**Train tab**
- The Start/Stop bar, the loss chart and Run stay pinned.
- The rail holds Goals, Learning, Warmup and Sampling.

**Rail look**
- Every icon sits in a 34×30 rounded square. The current section gets an accent fill and a 2px bar
  on the left edge. Labels are 10px and dim.
- Line icons are 1.5px:
  - Inputs: axes and a circle.
  - Architecture: a node graph.
  - Weights: a bell curve over bars.
  - Goals: a target.
  - Learning: a dial.
  - Warmup: a sunrise.
  - Sampling: a dot grid with a patch.
- Picture icons: Presets uses the first preset's thumbnail, and Output an RGB swatch.

**Controls, everywhere**
- **Thin sliders.** The name sits above a 2px track. The track is filled to the value and has a round
  knob. The default stays a small tick, and the value sits at the right. Behaviour is unchanged
  (drag, Shift for fine, click to type, right-click resets).
- **Paired sliders.** Two neighbouring sliders share a row, e.g. Input scale and Latent scale.
- **Sub-labels.** Small caps, 9.5px, letter-spaced, followed by a hairline, so they no longer read as
  section titles.

## Not changing

- The Layers panel and its list (no thumbnail strip).
- The Layer tab.
- The Effects tab.
- The tiles' look, number fields, goal cards, and the orange used for changed values.
- No feature is added or removed.
- Mocks A and C are dropped.

## Left to the builder

- Where the rail's chosen section is remembered (per tab, saved like fold state).
- Which sliders pair up. Only true neighbours of related meaning pair; anything else stays alone.
- Keyboard order in the rail.
- Narrow panels: if the panel is too narrow, paired sliders stack.
- Every colour comes from the themes (`npm run check:theme`).
