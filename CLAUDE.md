# CPPN Studio

A desktop app for making layered CPPN art: generate, train, mask, composite and export at any
resolution. A Python/PyTorch engine serves a React + WebGL UI in a native window.

## Layout

```
src/cppn_studio/
  cli.py            entry point: new, info, export, app, mcp, bench
  document/         the document model (layers, masks, training settings) and its validation;
                    groups.py: the order of layers in groups, the one place that changes it
  net/              the CPPN network, coordinates, input expressions, presets
  render/           one layer -> pixels (also progressive preview, speed benchmark)
  effects/          layer effects, one folder each (blur, mirror, ...): spec, torch apply, GLSL, icon
  composite/        layers -> one picture (blend modes, colour adjustments)
  assets/           imported and painted images, and sampling them
  paint/            brush strokes on masks and paint layers
  text/             text layers: fonts, layout (shared with the UI) and rendering
  train/            trainer.py (the loop), losses.py (objectives), regularise.py (goals on the network), optimisers.py (how a step is taken),
                    constrain.py (what the weights must keep)
  export/           tiled full-resolution export
  project/          .cppn project files
  app/              session.py (commands, undo, copy/paste), server.py (WebSocket + HTTP),
                    worker.py (the one engine thread), main.py (the window); parts of Session:
                    history.py, merge.py, groups.py, selecting.py (selections made of pixels)
  app/static/       the built UI: git-ignored, made by `npm run build`
  mcp/              MCP server over stdio: server.py (protocol; starts and stops the engine),
                    worker.py (the engine process), studio.py (what each tool does), tools.py
frontend/src/
  components/       the UI: CanvasView, LayersPanel, NetworkTab, TrainTab, LayerTab, controls
  gl/               WebGL compositor and shaders
  state/store.ts    app state; protocol.ts holds the types shared with the engine
  effects/          the Effects tab, the effect catalogue, the offscreen GL runner
  weights/          reading the weights for the Weights section and drawer
  palette/          the palette window and palette maths
  layers/           groups in the page (tree.ts is document/groups.py's twin), dragging rows, merging
  history/          the History list and window
  canvasBox/        the box that reframes the canvas (Ctrl+Alt+C), its good sizes, and the grid (Shift+G)
  input/            shortcuts; gate.ts holds keys and presses while a selection or an undo lands
  text/             the text tool, Character bar and text layout
  render/           what to ask the engine to draw; strokes waiting for the engine
  styles/, themes/  CSS; colours live only in themes/
tests/              pytest, one file per engine area
docs/               guide.md (using the app), mcp.md (MCP tools and every command),
                    effects.md (each effect), releasing.md (the release checklist),
                    ui-style.md (UI rules)
dev/                internal notes: superpowers/ (design specs, plans), handoff, mockup parity
```

## Run and test

```
.venv\Scripts\python.exe -m pytest -q              engine tests
cd frontend; npx vitest run                        UI logic tests
cd frontend; npm run check:theme                   no colour literals outside themes/
cd frontend; npm run build                         type-check and build the UI into app/static
.venv\Scripts\python.exe -m cppn_studio.cli app --no-window --port 8766 --idle-exit 300 --max-minutes 120
                                                   engine + UI in a browser (stops itself)
.venv\Scripts\python.exe scripts\bench_app.py [section] [--versus OLD\src]   speed, or two versions compared
.venv\Scripts\python.exe scripts\leftovers.py [--port N] [--kill]   dev servers, headless browsers left running
```

## How it fits together

- Every edit is a command (`{"op": ...}`) applied by `Session.apply`: validated, one undo step.
  `docs/mcp.md` lists them all. The UI sends the same commands over the WebSocket.
- The engine renders each layer at screen resolution for the visible region; the UI composites
  them in WebGL. Full resolution is only rendered on export.
- All engine work runs on one worker thread (`app/worker.py`); edits jump the queue.
- The MCP server (`cppn-studio mcp [project]`) wraps the same Session. See `docs/mcp.md`.

## Rules

- Work on branch `app`. The remote is the public repo github.com/heysoos/cppn-studio: push only
  when the user asks (`app` to both `origin/app` and `origin/main`). Commit as the noreply
  address set in the local git config, never a personal email.
- Releases: follow `docs/releasing.md` (version in three files, `CHANGELOG.md`, docs, tag; the workflow publishes to PyPI), and
  update it when a release teaches something new. Dependencies live in `pyproject.toml`; run
  `uv lock` after changing them.
- `CREDITS.md` holds core inspirations and the open work a feature is built on, not every textbook method: a new one
  gets its line in the same commit, checked at its source, and the user approves inspirations. Code, fonts or data of
  others that we ship: the full licence goes in `THIRD_PARTY_LICENSES.txt`.
- Never commit or modify `target_images/` or `saves/` (the user's own files).
- The user runs the native app; it only picks up changes after a UI rebuild and a restart.
- UI changes are driven and screenshotted in the real UI in every state before they're called
  done (`docs/ui-style.md`, rules 20–30 and "Done means").
- Leave nothing running, and nothing in the owner's app folder. Every engine started for dev work
  runs with `CPPN_STUDIO_HOME` set to a scratch folder and gets `--idle-exit` and `--max-minutes`;
  headless browsers are Playwright's, closed in a `with`/`finally`. Whoever starts one stops it, and
  `scripts/leftovers.py` (with `--port` for your own engine) prints "none left" before the work is
  reported done; agent reports include that output. Never stop the native app or `cppn-studio mcp`.
- Speed (`dev/performance.md`): redo only what changed, read from the GPU once per step, no per-item
  GPU calls, let edits interrupt long work; bench anything on a hot path with `--versus`.
- Write a failing test before a fix or feature. Keep the UI plain: visual controls over text
  menus, right-click resets a control, rarely used settings folded away.
