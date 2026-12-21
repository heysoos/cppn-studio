# Handoff: 0.3 polish after the owner's first test (2026-12-21)

State: branch `app`, about 62 commits ahead of origin (last push: 6872f1e, the 0.2.2 docs; last tag
v0.2.2). 0.3.0 is committed locally, not pushed, not tagged, not tried on TestPyPI. All tests pass
(pytest about 2175, vitest 827). Release steps: `docs/releasing.md`. Push and tag only when the
owner says so.

The owner tested for a few minutes and found the issues below at first touch. The main complaint:
**features were shipped without being used and looked at in the real UI.** Fix the process
(part C) as well as the bugs.

## A. Issues, triaged

### 0.3.0: must fix before release

**Tools and modes**
1. **V is Photoshop's Move tool.** Merge Move, Rotate and Scale into one tool on V, at the top of
   the tool bar. Click selects the layer under the cursor (as Photoshop's auto-select does), and a
   drag moves it. A thin bounding box with no handles is optional; check how Photoshop shows it.
   Ctrl+T still enters free transform with handles. Remove the R and S tools; update the docs,
   the guide's key table and the tests.
2. **Switching tools ends the current tool's state.** Text editing and highlighted text, the
   floating text bar and the paragraph box all close when you pick another tool (e.g. V).
3. **Double-clicking text with V switches to the Text tool**, so undo/redo while editing don't
   close the text bar. Audit every place where a tool's UI depends on the tool that was active
   before.
4. **Enter after the eraser switches to the brush.** Find out why and remove it. Enter should
   only commit, never change the tool.
5. **Focus rings appear after any key press** (D, Enter, A, others) on tool bar and brush bar
   buttons: a yellow outline or box. Focus is left on buttons, and `:focus-visible` shows once
   the keyboard is used. Shortcuts must not move focus or show rings. Clicked buttons shouldn't
   keep focus, or the ring should only show for Tab navigation. Audit app-wide.
6. **The D key:** check that it actually resets the colour pair. Relabel its help: "D: default
   colours (white over black)". "resets them" is not acceptable wording.

**Text**
7. **Ctrl+T scale on text doesn't sync with the Layer tab.** The tab's scale field shows the new
   value only highlighted and needs Enter. Changing H scale afterwards resets the transform. One
   source of truth: transform changes update every view at once, and no text setting change
   overwrites the transform.
8. **New text layers get the defaults**, not the last layer's settings. Add a reset button
   (all text settings) at the top of the text settings.
9. **The font menu hover is very slow.** Profile it: likely a full re-layout, engine render or
   font load per hover. Make hover previews near-instant (cache faces, local preview, cancel
   stale ones).
10. **Font arrows after closing the menu don't work** (they move the text caret), and nothing
    shows the font control is still active. Copy the Layers panel's blend-mode control, which
    does this right: it keeps the outline while armed, and the arrows step it when closed.
11. **The "More" panel of the floating text bar:**
    - the Out/Center/In buttons are huge; make them small icons
    - opening More makes the left/center/justify buttons jump; nothing may move when it opens
    - redesign it and look at it
12. **The paragraph text box always shows** when the layer is selected. Show it only while
    editing that text.
13. **Text settings need icons** (size, leading, tracking, H/V scale, baseline, kerning, all
    caps): grouped, icon-labelled controls like Photoshop's Character panel. Add the style rule
    in C.

**Sliders**
14. **Some sliders don't follow the mouse** (text sliders: they need several clicks or drags
    before they move). Audit the shared slider/meter control. Pointer capture on press; the value
    jumps to or follows the pointer from the first move; no dead zone. Test every slider kind.

**Colour window**
15. **The colour window has only H/S/V knobs.** Add a real picker: a saturation/value square plus
    a hue strip, hex field, and the Recent row. Knobs can stay folded away.
16. **Caption wording:** replace "Esc puts it back · Enter keeps it" with professional wording,
    e.g. "Enter: apply · Esc: cancel", or OK/Cancel buttons. Audit all captions for this tone
    (style rule 17).

**Marquee and selection**
17. **The finished selection should show marching ants** (animated dashes); the static dashes are
    for while you drag.
18. **Alt-drag subtract draws both boxes** instead of the resulting outline. Render the outline
    of the combined selection (the mask's edge), for add, subtract and ellipse too.
19. **Copy → paste → Ctrl+T scale → Enter leaves the selection at its old place.** After a paste,
    select the pasted pixels' outline or drop the selection. When the layer is transformed while a
    selection exists, decide whether the selection follows (Photoshop: transforming selected
    pixels moves the selection with them).
20. **Delete in a selection on a paint layer lags** (under a second). It should feel instant:
    apply locally like the brush's live preview, or find the slow step (PNG write, a full
    re-render).

**Naming**
21. **Paint layer vs pixel layer.** Photoshop calls a pixel layer just a "layer" (and a
    "pixel mask" vs "vector mask"). The Mask picker in the Layer tab (None / Image / Paint /
    Layer) reads oddly. Proposal: rename the layer kind to **Pixel** layer, and the mask sources
    to None / Image / **Pixels** (a painted mask) / **Layer** (another layer as the mask).
    Photoshop's equivalents: layer mask vs clipping mask; using another layer is closer to a
    clipping mask or a "layer as mask". Confirm the words with the owner before renaming, then
    update vocabulary.test.ts, the docs and the MCP docs. The commands keep their names (`add_paint`)
    for compatibility unless the owner wants new aliases.

    **Decided (owner, 2026-12-21):** Pixel layer, "+ Pixels"; mask sources None / Image / Pixels /
    Layer; command `add_pixels` (`add_paint` stays as a hidden alias); the saved layer kind becomes
    `"pixels"` (old `"paint"` files load and convert). `paint`, `fill`, `clear` and `on: layer|mask`
    keep their names. Must be tested end to end: old files, MCP, UI, copy/paste, undo.

### 0.3.1: next

22. **History panel.** The last action as a subtle clickable label next to undo/redo; it opens a
    dropdown (popover) of the last 10 actions; "All…" opens a history window. Thumbnails per
    step in the window if cheap (the engine already renders thumbs; cache a small one per undo
    step, lazily). Needs a mockup first (owner approves).
23. **Brush a selection** (quick-mask style): a key toggles the selection into a paintable mask
    and back. Photoshop uses Q for Quick Mask; `/` was the owner's idea. Mockup or short design
    first.
24. **"Website" names** for the trained presets in code (files, `_website()`): rename to
    "trained". The owner hasn't decided yet.
25. Leftovers from agents: oval strokes on stretched imported images; effect angles on
    stretched/flipped layers; a faint ring at the end of a live stroke; region-only re-render
    after a stroke (about 70 ms of the settle time).

## B. How to run it

- One session or agent per area. **Write the failing test first, then the fix; then drive the
  real UI** (headless Chromium over CDP, like `scripts/readme_screenshot.py`, or the browser
  pane with `cppn-studio app --no-window` and CPPN_STUDIO_HOME set to a temp folder), and take
  screenshots of every state touched (hover, open, closed, after each key).
- Suggested split, avoiding shared files:
  1. Tools: items 1–6 (store.ts tool logic, shortcuts.ts, tool bar, focus)
  2. Text: items 7–13 (text/, LayerTab text section, font menu)
  3. Controls: items 14–16 (the slider control, colour window, caption audit)
  4. Selection: items 17–20 (marquee rendering, selection after paste/transform, clear speed)
  5. Naming (21): only after the owner confirms the words; it touches many files, so run it last
     on its own
- After merging: full checks, rebuild, then **one fresh Opus agent does a hands-on UI pass** of
  every 0.3 feature using the checklist in C, before the owner tests again.

## C. Process changes to make permanent

Add these to `docs/ui-style.md` (new rules) and to `CLAUDE.md` (Rules), so every feature passes
them before it is called done:

1. **Use it before you ship it.** Every UI change is driven in the real UI, and its states
   (idle, hover, pressed, open, closed, after each related key, after undo/redo, after switching
   tools) are screenshotted and looked at. Passing tests alone is not done.
2. **Dense settings get icons.** A group of more than about four numeric settings (like
   Photoshop's Character panel) uses small icon labels with the value, grouped in rows, not a
   column of word labels. Extends rule 3 (pictures over words).
3. **Nothing moves when something opens.** Opening a "More" fold, a menu or a popover never
   shifts the controls already on screen.
4. **Keys never leave visual residue.** Shortcuts don't move focus; focus rings show only for
   Tab navigation (`:focus-visible` with pointer-initiated focus cleared).
5. **Switching tools closes the old tool's state**, and tool-specific UI belongs to its tool.
   Enter/Esc commit or cancel, never change the tool.
6. **One source of truth per value.** Every view of a value (canvas handles, the Layer tab, the
   floating bar) updates live from the same state; no field shows a stale or uncommitted value.
7. **Keyboard parity.** Any picker that steps with arrows does it the same way as the blend-mode
   control: armed outline, arrows work when closed.
8. **Sliders track the pointer from the first pixel.**
9. **Captions are professional and terse:** "Enter: apply · Esc: cancel", "D: default colours".
   Never "puts it back", "keeps it", "resets them".
10. **New objects start from defaults**, not from the last edited one, unless the owner asks
    otherwise.
11. **Feel is a feature.** Any edit the user makes directly (delete, fill, stroke) shows within a
    frame; if the engine is slower, show a local preview first.

Then add a short "Done means" checklist (items 1, 4, 5, 6 as yes/no questions) at the end of
`docs/ui-style.md`, and require each agent report to state which states it screenshotted.
