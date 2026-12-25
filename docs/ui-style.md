# UI style guide

How settings look in CPPN Studio, so a new one looks like the ones already there. The controls live
in `frontend/src/kit/`; the gallery shows them all (open the app with `?kit`, e.g.
`http://localhost:8766/?kit`).

## The rules

1. **Describe a setting as data first.** Add it to a registry in `frontend/src/settings/`
   (`network.ts`, `layer.ts`, ... and `registry.ts` lists them). Give it a label, a help text, a
   default and, for numbers, a range. `npx vitest run` fails if any of these is missing or wrong.
2. **Draw it with `<Setting spec value onChange />`.** The kind picks the control:

   | kind     | control                         | use for                                             |
   | -------- | ------------------------------- | --------------------------------------------------- |
   | `amount` | meter row: label inside, fill   | any number in a range                               |
   | `choice` | chips (`look: "chips"`)         | 2 to 5 short options, or colours (give `swatch`)    |
   | `choice` | tiles (`look: "tiles"`)         | options you judge by eye: give each a `picture`     |
   | `flag`   | check                           | on or off                                           |

   Right-click resets to the spec's default. Changing something that rebuilds the network sets
   `rebuilds: true`, so a drag sends only when it ends.
3. **Pictures over words.** If an option can be shown, show it: the target's own channels, the
   activation curve, the output's colours. When a setting changes *where* or *how much* something
   applies (a fade, a feather, a vignette, a mask, a threshold), draw a small live picture of the
   result next to its sliders, updated as they move. A slider alone is not enough.
4. **Help in the help bar, not in tooltips.** Every control takes `help`; the help bar under the
   canvas shows it while the mouse is over it, after the label in bold. Write it as a short plain
   sentence that does not repeat the label. Say what the extremes do. Outside a `HoverScope` (the
   Layers panel, the top bar, the tools, dialogs) help and plain titles go to the same help bar
   (`installHelp` in `kit/help.ts`): no browser tooltips, and nothing is left without help.
   - **Two lines at most: 120 characters.** Say what the control is for, not how it works
     inside; no citations. `helpText.test.ts` fails on longer help.
   - **Gestures go on the keys line, never in the help.** The help bar's third line says how to
     use what is pointed at ("Drag, `Shift` for fine · Right-click resets · `Alt`-click locks"). Kit
     controls write it themselves from what they can do (`dragKeys`, `clickKeys` in
     `kit/help.ts`); a custom control passes it as `helpAttrs(name, help, keys)`.
   - **⟲ means "starts the network again".** A setting with `rebuilds: true` (or a control with
     `restarts`) shows it on the keys line; its help does not say it again.
5. **Overview, then settings.** A section may start with a diagram (the network, the objective
   map). Give each part of the diagram and the setting below it the same `link` (e.g.
   `layer:2`, `obj:<id>`); hovering one lights up the other.
6. **Labels above controls** that are not meters (`<Block label>`), in small capitals. Meters keep
   the label inside the bar.
7. **Fold, do not hide.** Something with many settings is a `<Card>` that folds to one line with a
   dot, a small picture, a name and its size. Rarely used settings go in a closed card or a
   `<details className="fold">`; there are no Advanced toggles.
8. **Sections fold.** Every `<Section>` heading folds it (the chevron); the choice is remembered.
   Rarely used sections start folded (`<Section folded>`). Settings that belong to an overview
   (the seed under the network) sit under it as a plain row, not in a section of their own.
9. **Pictures stay small.** Tile pictures and icons are `--tile-pic` tall, whatever the column
   width. A row fills the panel's width: no fixed-width grid columns that leave a strip.
10. **Drawings fill the width and keep text a fixed size.** Lay out charts in real pixels with
   `useWidth()`, not a stretched `viewBox`. Text never sits on a line: labels go on their own
   line under the drawing, or in the help bar.
11. **Hover lights partners only.** A `link` names one thing: a part of a picture and the one
   setting it shows. Never give a third element of the section the same link. To light a partner with another name (a layer bar and its
   activation), add it to `data-link-also`.
12. **Shown when it helps.** A picture that explains a few settings together (the learning-rate
   schedule) shows while the mouse is over one of them or one is being dragged, as an overlay;
   a picture of one setting's effect stays beside it.
13. **Colours only from theme tokens** (`frontend/src/themes/`): `npm run check:theme` fails on a
   colour literal anywhere else. Channel colours are `--c-chan-r/g/b/a`; loss categories are
   `--c-cat-*`.

14. **One word for one thing**, in British spelling. `vocabulary.test.ts` fails on a replaced
    word.

    | say            | for                                              | not                         |
    | -------------- | ------------------------------------------------ | --------------------------- |
    | Randomise      | the dice: new values for what is not locked      | Randomize, Roll, Reroll     |
    | + Noun         | adding something (+ Layer, + Input, + Mask)      | Add an input, Import mask   |
    | Solo           | the dot on a layer row                           | Show only this layer        |
    | Reset          | back to the default (right-click)                | Restore, Clear              |
    | Lock           | keep a value when randomising (Alt-click)        | Pin, Freeze                 |
    | Paint mask     | a label: one or two words, a verb or + Noun      | Add a mask and paint on it  |

15. **Every control looks like one, at any value.** A meter always draws its track, and a tick
    where right-click puts it back, so a meter at 0 still reads as a control. No native
    `<select>` or `<input type="range">`: use `<Setting>`, `Choice` or `Slider`.
16. **One place per fact, one signal per state.** A setting alone under a heading of its own name
    is `bare` (no second label). A number shown in a diagram is not shown again under it. A state
    (a target, a solo) is marked once on a row, not by a tint, a badge and an icon together.
17. **Captions report, help explains.** Text that stays on screen says something live (a count, a
    size, what is selected). How-to sentences belong in help, where they show only when asked for.
18. **Names are never cut short.** Labels, card titles and column headings fit at the narrowest
    panel width (320 px); shorten the name rather than letting it end in an ellipsis.
19. **Per-layer switches live on the row, in one column each.** Eye (shown), solo dot (shown by
    itself), target. Each is a `SweepButton`: press and drag down the column to set a run of
    layers. Panel-wide buttons in the Layers header add or remove layers only.
20. **Use it before you ship it.** Every UI change is driven in the real UI, and its states (idle,
    hover, pressed, open, closed, after each related key, after undo/redo, after switching tools)
    are screenshotted and looked at. Passing tests alone is not done.
21. **Dense settings get icons.** A group of more than about four numeric settings (like
    Photoshop's Character panel) uses small icon labels beside the value, grouped in rows, not a
    column of word labels. Extends rule 3.
22. **Nothing moves when something opens.** Opening a fold, a menu or a popover never shifts the
    controls already on screen.
23. **Keys never leave visual residue.** Shortcuts don't move focus; focus rings show only for
    Tab navigation (`:focus-visible`, with pointer-initiated focus cleared).
24. **Switching tools closes the old tool's state**, and tool-specific UI belongs to its tool.
    Enter and Esc commit or cancel; they never change the tool.
25. **One source of truth per value.** Every view of a value (canvas handles, the Layer tab, the
    floating bar) updates live from the same state; no field shows a stale or uncommitted value.
26. **Keyboard parity.** Any picker that steps with arrows works like the blend-mode control: an
    armed outline, and the arrows step it while it is closed.
27. **Sliders track the pointer from the first pixel.** Pointer capture on press; no dead zone.
    Full-width meters keep the knob under the pointer. In compact bars (brush bar, Character
    bar) a drag is scrubby, as on Photoshop's labels: a step per pixel tuned to the setting, Shift
    for fine.
28. **Captions are professional and terse:** "`Enter`: apply · `Esc`: cancel", "`D`: default colours".
    Never "puts it back", "keeps it", "resets them".
    - **Keys are key caps.** A keyboard key in any help, keys line, caption, toast or dialog text
      is written as `code`, as in Markdown: "`Ctrl+T` transforms", "`Alt`-click locks". `KeyText`
      (`kit/keyText.tsx`) draws it as a key cap; aria-labels get it plain. Never write a key as
      "(B)": a button's key goes on its keys line (`IconButton keys="`Ctrl+D`"`). Mouse gestures
      (click, drag, right-click) are words, not caps.
    - **Sentence case.** The bold name, the help, and each part of a keys line (between " · ")
      start with a capital: "Drag moves · Right-click resets". Labels and names are sentence case
      too ("Fit to window", not "Fit To Window"); proper names and acronyms keep theirs (CPPN, RGB).
    `helpText.test.ts` holds every help string to both.
29. **New objects start from defaults**, not from the last edited one.
30. **Feel is a feature.** An edit the user makes directly (delete, fill, stroke) shows within a
    frame; if the engine is slower, show a local preview first.

## Losses

Every training goal has a category (what it compares) and may be an anchor (it pulls toward
where the layer started). Both come from `frontend/src/settings/objectives.ts`:

| category | colour            | compares                                      | examples                           |
| -------- | ----------------- | --------------------------------------------- | ---------------------------------- |
| Pixels   | `--c-cat-pixels`  | two pictures place by place                   | image, target layers, vignette     |
| Texture  | `--c-cat-texture` | statistics with positions thrown away         | style (Gram), spectrum             |
| Weights  | `--c-cat-weights` | the network itself                            | weight anchor (L2-SP), regularisers |

The category colours the bar on the goal's tile and the dot by its settings. The + Goal menu
asks two things: what to match (`SOURCES`: Image, Targets, Layer, Original) and how (`METHODS`:
Pixels, Style, Detail), plus the goals that match nothing (`OTHER_GOALS`: Vignette, Weight anchor) and those that act on the
network alone (`REGULARISER_GOALS`): these have an icon in place of a target's picture, and no charts.
A goal's name is its source, then its method unless that is pixels: *Image*, *Target style*,
*Original detail*. Names are plain nouns, never "a", "an" or "its". Anchors (the Original source
and Weight anchor) carry the anchor icon. A new loss is one entry in `KINDS` and one in `METHODS`; a
new kind of comparison is one entry in `CATEGORIES` plus a token in `themes/tokens.css`.

Every goal's card has one layout: the picture of what is aimed at with its facts, what shapes that
target, Weight, what is compared, Placement, then the charts (`GoalChart.tsx`): a histogram where there
is a target picture, and one chart of what the method compares. The target is above the line and the
layer below it, the axis's ends are named, and the values at the pointer take the key's place.

## Naming a control

The owner does not check labels one by one, so whoever adds a control makes sure of its name:

1. **Cut first.** Leave out a setting that another one covers (a goal's weight, stopping the run). Fewer
   controls need fewer names.
2. **Borrow the word.** Look for the same control in this app (the vocabulary, rule 14), then Photoshop, then After
   Effects, Figma or Blender, and use their word: Invert, Opacity, Feather, Radius. Note where it came from in the
   commit.
3. **One word, two at most.** A noun, or a verb for a button. No sentences, no coined terms, no words from the
   code or the maths unless the user picks by them (Adam, Student-t).
4. **Explain in the help,** with what the extremes do. If the label only makes sense with the help open,
   go back to 1: the control itself is probably wrong.
5. **Test it cold.** Give a fresh agent only a screenshot of the panel and one line on what the app is, not the code, the
   design or the help. It says what each new control does, and what it would expect to see on moving it. Any
   wrong or vague answer means a new name or a simpler control, then another fresh agent. Report the answers.

## Adding a setting: checklist

- [ ] Spec in a registry, with label, help (≤120 characters, no gestures), default and range.
- [ ] Drawn with `<Setting>`, or with a kit control that takes the same `help`, `link` and reset.
- [ ] If it changes where or how much something applies: a live picture of the result.
- [ ] If it has a part in a diagram: the same `link` on both.
- [ ] `npx vitest run`, `npm run check:theme` and `npm run build` pass; it looks right in `?kit`.
- [ ] `?audit` (or `cppnAudit()` in the console) finds nothing on the tab: it checks that sections
      fold, links are not shared, rows fill the width, tile pictures stay small, no text
      crosses a line and no text is wider than its box. Run it with the panel at 320 px.
- [ ] Its words are in the vocabulary (rule 14), and it looks like a control at any value.
- [ ] Anything the approved mockup draws for it is drawn: see `dev/ui-mockup-parity.md`.

## Done means

A UI change is done only when every answer is yes. Say which states were screenshotted.

- [ ] Was it driven in the real UI, and was each state (idle, hover, pressed, open, closed, after
      each related key, after undo/redo, after switching tools) screenshotted and looked at?
- [ ] After pressing every related key, is there no stray focus ring or moved focus?
- [ ] Does switching tools close this tool's state, and do Enter and Esc leave the tool as it was?
- [ ] Does every view of each value it touches update live, with no stale or uncommitted field?
- [ ] Did a fresh agent, shown only a screenshot, say correctly what each new control does ("Naming a control")?
