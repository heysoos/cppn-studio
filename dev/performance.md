# Performance

Measure with `scripts/bench_app.py`; its `--versus OLD\src` runs two versions in turns. Never compare
two separate runs: a hot laptop card halves its clock, which once made unchanged code look 34% slower.
For the canvas, open the app with `?timings` and read `window.__cppnTimings.log`.

## Lessons

1. **Measure from click to pixels**, not one function. A 1440p picture took 262 ms to draw and 932 ms
   to arrive: the socket was compressing it.
2. **Redo only what changed.** Key a result on everything it depends on and keep it while the key holds
   (`gl/reuse.ts`, `state_key`, the trainer's `_grid`).
3. **Read from the graphics card once a step.** `.item()`, `.cpu()`, `float(t)`, `bool(t)` and
   `nonzero` all wait for it: stack the values and read them together.
4. **Batch work for the card, or do it on the CPU.** A stroke of thousands of tiny dabs, one call each,
   was 3-6x slower on the card.
5. **Build large arrays where they are used.** Send the axes and expand there, not the whole grid.
6. **Simplify the maths before tuning the code.** Folding linear layers together (`CPPNNet.forward`)
   beat every other change to drawing.
7. **Long work stops often** to let edits through: between steps, chunks and layers.
8. **Measure the machine, never assume its speed** (`render/bench.py`, `Speeds`).
9. **Prove a shortcut changes nothing**: test it against the slow way (`tests/test_speed.py`), and
   compare the canvas with the engine (`__cppn.readComposite` against `/api/debug/composite`).

## Tried and rejected

- **TF32 matrix products**: 10-25% faster, but up to 131 of 255 levels off on Fourier networks.

## Known limits

- In the browser pane the UI's WebGL ran on the integrated Intel graphics, not the NVIDIA card. Not
  checked in the native window.
- Receiving a 12.7 MB picture still takes the browser about 100 ms.
