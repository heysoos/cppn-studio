# Handoff, 14 December 2026

`CLAUDE.md` has the layout. This note is the state of the work and what comes next.

## What the user wants next

**A clean-up of the UI.** In their words, it is "starting to get a little bit bloated" and "a lot
of the UI needs a look over". Two concrete complaints:

1. Labels are clipped. The new "Around the target: Leave free / Make see-through" control in a
   training objective cannot be read at the default pane width. Other long labels likely have
   the same problem.
2. Tooltips are "not ideal across the board". Many are long paragraphs in `title=` attributes.

**Mockups first.** Before any change to the app, the user wants visual mockups with several
options, so they can pick a style or mix and match techniques. Make no UI changes until they
have chosen.

Start by looking at the app at the user's pane width. The Train tab's objective cards (`frontend/src/components/TrainTab.tsx`) are the densest
part. The user has not yet tested the transparency training described below, so expect feedback
on it.

## How the user likes to work

- Short on tokens: build a working slice first, extras later. Answers short and plain.
- UI: visual controls over text menus, right-click resets a control, rarely used settings
  collapsed. The sibling `website` repo's CPPN page is the reference for look and controls.
- README and docs must stay short and professional. No verbose prose.
- They use the native app window (`.venv\Scripts\cppn-maker-app.exe`). It loads code at launch,
  so tell them to restart it after engine or UI changes.

## State of the branch

Branch `app`, all committed locally, nothing pushed. Tests: 526 engine, 107 UI, all passing.
Untracked and to be left alone: `target_images/`, `saves/`, `out/`.

Done in the last session, newest first:

- **Transparency and channels in training** (`train/trainer.py` `_loss`, `train/losses.py`,
  `document/model.py` `Objective`). An image objective trains the outputs named in `channels`
  (letters of `rgba`, empty means all the layer has). `outside` is `free` (default: where the
  target is empty, nothing is asked of transparency) or `clear`. New sources: `layer` (one other
  layer by id), `original` (now also for image objectives), `vignette` (`size`, `softness`).
  UI: the "Trains R G B A" switches, "A layer" and "A vignette" buttons.
- **Copy and paste of layers** (`Session.copy_layers`, `paste_layers` command, Ctrl+C / Ctrl+V).
  A copy carries weights, the kept original, training settings and mask. Duplicate now also
  copies the original.
- **Training error fixed**: edits that ran in the middle of a render built networks that could
  not be trained. `Worker.run_commands` and `NetRegistry` now build outside inference mode.
- **Brush**: finished strokes stay on screen until the engine's picture arrives
  (`frontend/src/render/strokes.ts`, `PendingStrokes`); they follow pan and zoom; a mask the
  engine rebuilds keeps its look until the new raster arrives (`gl/affine.ts` `maskLookup`).
- **Speed**: mip levels of an image are built about eight times faster (`assets/store.py`
  `_halve`); training builds its coordinate grid once.
- **MCP server**, app icon, short README, `docs/guide.md`, `docs/mcp.md`.

## Open items

- **Hidden-layer targets** (proposed, not approved): let an objective train a range of units in
  a hidden layer toward a target's brightness, as one more option beside R G B A. The user was
  curious but unsure it would look interesting. Ask before building.
- Training state (optimiser, step count, loss history) is kept per layer in `NetRegistry`, copied with duplicates and pastes, restored by undo, and saved in the project file. "Start fresh" in the Train tab clears it. A step limit counts the steps of the current run.
- If a stroke is followed within about 0.1 s by a view change or layer switch and another
  stroke, the first can blink until the engine catches up. Left as is.
- The MCP server is registered for Windows Claude Code only, not mirrored to the WSL setup.
- The MCP tools were tested by script, not from a live Claude chat. There is no MCP tool to set
  a layer's original, and none to copy layers.
- README examples were postponed by the user.
- The eight t-shirt variations in `saves/zaeed-v*.cppn` did not impress the user. Do not build
  on them unless asked.

## Testing in a browser

Run a separate engine so the user's app and its files are untouched:

```
$env:CPPN_MAKER_HOME = "<a fresh scratch folder>"
.venv\Scripts\python.exe -m cppn_maker.cli app --no-window --port 8766
```

Then open `http://127.0.0.1:8766/?fresh=1`. Things that cost time last session:

- The browser caches `index.html`. After a rebuild, change the query string to get the new UI.
- The Claude browser pane throttles redraws to about one a second when idle, so timings read
  from it are not the app's.
- A leftover recovery file shows a "Restore unsaved work?" dialog on load. Use a fresh folder.
- Port 8765 (`.claude/launch.json`) shares `~/.cppn-maker` with the user's app. Avoid it.

## Things that will trip you up

- `src/cppn_maker/app/static/` is git-ignored. Run `npm run build` after UI changes or the
  app serves the old UI.
- Some source files have CRLF line endings. Keep them when editing by script.
- `npm run check:theme` fails on any colour literal outside `frontend/src/themes/`. Use the CSS
  variables.
- Changing a layer's output to RGBA changes the network's shape, which starts it again from its
  seed. The UI warns about this.
- The engine renders in `torch.inference_mode()`. Anything created there cannot be trained.
- Zustand selectors must return stable references: select the array, then filter in the
  component.
