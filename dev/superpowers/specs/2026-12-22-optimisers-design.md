# New optimisers (Muon, Madam, Langevin) and weight constraints

Status: **built for 0.3.3** (2026-12-24): Muon, Madam, Langevin, momentum, and Fixed singular values. Fixed histogram was
left out by the owner after the comparison (step 0). Differences from the text below:

- The constraint is called "Singular values". Its strength is a band the values may stray in, not a pull: a pull repeated every
  few steps ends at the original whatever its strength. The picture under it shows that band, not live values.
- Langevin's noise comes from a seed kept with the run, so carrying on repeats exactly and training again wanders elsewhere.
- A default network at 256 px on the RTX 3080 Laptop, a step: Adam 4.4 ms, SGD 4.1, Madam 4.6, Langevin 4.7, Muon 7.5; the
  constraint adds 1 to 2 ms. Adam costs what it did before.

## Why

Training here is usually not meant to reach the target perfectly. A random CPPN with an interesting architecture
and weight distribution is already beautiful. We want optimisers that reach a target by different routes and
leave different marks on the picture.

**Goals:** choose, combine and tune them in the UI; change them during a run without breaking the picture.
**Not goals:** the lowest loss; picking pictures by hand; a long list of near-identical optimisers.
**It has failed if** the new ones look like Adam stopped early.

## The three optimisers

| | How it works | Why it is interesting here |
|---|---|---|
| **Muon** | Evens out each step across all directions of a weight matrix | Coordinate networks lose rank under Adam and keep it under Muon ([paper](https://arxiv.org/abs/2512.14366); smaller gains for SIREN). Perhaps richer detail |
| **Madam** | Multiplies each weight up or down instead of adding to it ([paper](https://arxiv.org/abs/2006.14560)) | Weights never change sign, zeros stay zero, large ones move most. A sparse start stays sparse; perhaps bolder shapes |
| **Langevin** | Gradient descent with random noise added to every step | It never settles: it wanders among pictures that all fit the target about equally well. One target gives endless variations; stop when you like what you see |

Reserves, in order: Lion, SOAP.

**Evolution (CMA-ES, NES) was dropped by the owner on 2026-12-22:** every step draws the picture once per member of
the population, which is too slow and too much for this change.

## UI: Train tab, a new "Optimiser" section

One more icon on the Train tab's rail, after Learning. The Optimiser choice moves here from Learning. Only the
settings of the chosen optimiser show.

```
 OPTIMISER
 [Adam] [SGD] [*Muon*] [Madam] [Langevin]
 Momentum            ▓▓▓▓▓▓▓▓░  0.95

 WEIGHT CONSTRAINT
 [None] [*Fixed histogram*] [Fixed singular values]
 Constraint strength ▓▓▓▓▓▓▓░░  70%

   ▂▅█▅▂        filled: now    outline: the original
```

- **Momentum:** how much past steps carry on. Adam 0.9, SGD 0 (as today), Muon 0.95; Madam and Langevin have none.
- **Temperature** (Langevin only): how much noise. 0 is ordinary descent; high wanders far and may lose the target.
- Each optimiser remembers its own settings.

**Weight constraint** (a separate choice that combines with any optimiser):
- **Fixed histogram:** the original weight values may be rearranged but not changed.
- **Fixed singular values:** each layer stretches space as much as it originally did; only directions turn.
- Constraint strength: 0% is ordinary training, 100% is exact; and a live histogram with the original as an outline.

## Engine

- **Settings:** `TrainSpec` gains per-optimiser settings, `weight_constraint` and its strength; `optimizer` also takes
  "muon" and "madam". Defaults reproduce today's runs exactly and stay out of the JSON.
  Next free schema number (12 is taken by layer groups).
- **`train/optimisers.py`:** a registry (name, how to build it, its settings) replaces the `if adam else sgd`
  in `Trainer._optimizer`. Another optimiser is then one entry.
- **Muon:** our own, as the installed torch 2.8 has none. Hidden matrices with a smaller side of at least 4; Adam for
  the rest. Steps rescaled to Adam's size so one learning rate suits both. Roughly 100+ extra GPU jobs a step.
- **Madam:** weight matrices only, capped at a few times their original spread. Biases use Adam, since a
  bias of zero could never move.
- **Langevin:** steps scaled per weight as Adam's are, so the same learning rate suits it, plus noise.
  - Noise is sized to each layer's original weight spread and shrinks with the learning rate. A constant rate wanders
    for good; the cosine schedule wanders, then settles.
  - Noise alone would make the weights grow without end, so each step also shrinks them slightly, balanced to hold
    the original spread. With no pull from the target it drifts through random networks of about the same weight scale.
  - No noise on the Fourier waves: small changes there shake the whole picture.
  - Noise fills in the zeros of a sparse start. Fixed histogram keeps them.
- **Constraints, `train/constrain.py`:** applied after each step. Fixed histogram
  keeps an unconstrained copy that takes the steps, because in small layers a step is too small for two values to
  swap. Singular values are restored every 10 steps and before each preview.

## Well behaved

| Situation | What happens |
|---|---|
| Optimiser switched during a run | Fresh state; the step climbs back over 50 steps so the picture does not jump |
| Constraint turned on during a run | Strength climbs over 100 steps |
| Frozen or slowed weights (layer rates) | They keep their rates. Fixed histogram rearranges only the free ones. Fixed singular values skips a partly frozen layer, with a notice |
| Smoothing (EMA) | The constraint is applied again to the average shown. With Langevin, it calms the wandering |
| Langevin with frozen weights | They get no noise |
| Resume, undo, save and reopen | The optimiser's state, the noise generator and the unconstrained copy are kept, so the run carries on as if never stopped |

## Order of work

0. **Comparison, throwaway, no app changes.** The same starts (normal, Student-t, sparse) and target; one row each for Adam,
   Muon, Madam and Langevin (two temperatures), each alone and with each constraint; four points in
   training. Controls: Adam with a low rate and Adam with the Weight anchor. **The owner picks what goes on.**
   **Done 2026-12-24** (`dev/prototypes/optimiser_sheet.py`; one drawn target, one seed, 600 steps, 72 px, CPU):
   - Muon, Madam and Langevin each look different from Adam and from every control. Muon: crisp, flat shapes and hard
     edges. Madam: overlapping, faceted planes, strongest on a sparse start. Langevin: own colours, more with temperature.
   - Fixed singular values: the shape arrives, the colours stay away from the target's. Little effect on a normal start.
   - Fixed histogram: hardly any effect on a normal start, and on a sparse one the target never arrives. About 4x Adam's
     time on the CPU, from the sorting (not measured on the card).
   - Muon's steps never shrink on their own, only with the schedule: it moved the weights about 25x further than Adam
     on a normal start.
   - Waiting on the owner's pick.
1. The registry, the Optimiser section, Muon, Madam and Langevin.
2. Weight constraints.
3. `docs/mcp.md`, `docs/guide.md`, `CHANGELOG.md`.

## Tests

Mechanical, never loss thresholds:
- Defaults give bit-identical runs to before; `bench_app.py --versus` shows no slowdown.
- Madam never flips a sign or moves a zero.
- Langevin: the same seed gives the same run; temperature 0 adds no noise; with no goal pulling, the weights' spread stays
  bounded over a long run.
- Fixed histogram at 100%: sorted weights equal the sorted originals, and they did move, on a small layer too.
- Frozen weights never move. Resuming equals not stopping.

UI checks as in `docs/ui-style.md`. Labels: a first cold test on a text sketch failed "Multiplicative" and
"Distribution", now Madam and Fixed histogram. Test all the
names, Langevin and Temperature included, on a real screenshot.
