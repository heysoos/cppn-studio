# Pixel selections, groups and merging: design for 0.3.2

Status: approved by the owner on 2026-12-22 ("Build as shown", of the mockup). When in doubt, Photoshop is the
North Star, in their words.

Order: part 1, then merging (part 3), then groups (part 2). Merging works on any selected layers, so it
is useful, and testable, before groups exist.

## 1. Selections made of pixels (item 23, Quick mask, and Ctrl-click)

Today a selection is up to 65 rectangles and ellipses. It becomes able to hold a grey picture, 0 to 1
per pixel. Quick mask and Ctrl-click both need it, so they are one item.

- **Form:** a new shape, `{"shape": "pixels", "asset": id, "box": [...]}`, read through its box. It works
  wherever a shape does: `op` add and subtract, `matrix`, `invert`. The picture is an ordinary asset, so
  undo, saving and the clean-up of unused assets cover it. With soft shapes, add is `max(a, b)` and
  subtract is `a * (1 - b)`; for hard shapes this gives today's result.
- **Ctrl-click a layer's thumbnail** selects what the layer shows: its alpha after effects and mask, without
  its opacity, at the canvas's resolution. Ctrl+Shift adds, Ctrl+Alt subtracts, Ctrl+Shift+Alt intersects.
  On the mask thumbnail it selects the mask. On a group's thumbnail, the group's alpha.
- **Ctrl-click on the rest of the row** still adds the layer to the selected layers, as now. Photoshop
  splits the row the same way.
- A layer that covers the canvas selects all of it. A layer that shows nothing leaves the selection
  alone and says so.
- The outline runs at half strength. If the selection is weaker than that everywhere, it has no outline: say
  so, as Photoshop does.
- It is a snapshot: editing the text afterwards does not move the selection.
- One undo step, "Select pixels". MCP: `select_pixels {id, on, mode}`.

This gives the owner's example: Ctrl-click the text, Ctrl+Shift+I, new pixel layer, Fill.

**Live inversion exists already** (checked on 2026-12-22 with the engine; both leave the text editable):
a filled layer whose mask is read from the text layer (Alpha, Invert), with the text hidden; or, on the text
layer itself, Tone curve's transparency channel with its output levels swapped, which gives black with the
letters cut out.

## 2. Groups

### In the document

The layer list stays flat. A group is a layer, `kind: "group"`, with the shared fields every layer has
(name, visible, opacity, blend, mask, clip, target, effects), and every layer gains `group`: the id of the
group it is in, or empty. A group's members lie directly below it in the list, in one unbroken run, and
groups nest up to 10 deep. `validate` enforces this.

Why flat: about 70 places find layers by walking or indexing `doc.layers`. A tree would change all of them; a
flat list with a checked order changes only the ones that composite, move or remove. Files without groups
are unchanged. A file with groups raises the schema version, so 0.3.1 refuses it with a clear message
instead of losing the groups.

The run stays unbroken because only a few commands change the order (add, move, duplicate, paste, remove,
group, ungroup, merge). All of them go through one helper that takes "into this group, at this place".

### How a group looks

**Pass through** is the default blend, as in Photoshop. The members blend with everything below as if there
were no group. With opacity under 100% or a mask, the result is mixed with what was there before the
group: `before + (after - before) * opacity * mask`, premultiplied. At 100% with no mask, grouping changes no
pixel. That is a test: byte-identical, on canvas and in export.

**Any other blend** (Normal, Overlay, ...) isolates the group. Its members are composited alone on
transparency, and that one picture goes through the group's effects, mask and opacity, then blends like a
single layer. So Overlay on a group overlays the finished combination, not each member.

A group is also isolated while it has active effects, clips to another layer, or has layers clipped to it, as each of
those needs one picture. The blend menu then shows Pass through as Normal, and its help says why.

A clip stays inside its group: the bottom member of a group has nothing to clip to.

### Moving, turning and scaling

What a group holds is placed by its own transforms alone. Moving, turning or scaling it changes every member (and the group's
image mask) in one undo step, about the centre of the box around them all. This is Photoshop's behaviour, and
the app already does it for several selected layers (`placeGroup` in `multi.ts`).

The alternative is a group placement applied on top of the members'. It was rejected: painting, selections,
text, effects and masks all read a layer's own transform, and each would have to learn a second one. It would
also allow shears, which a layer cannot hold.

Known limit, the same as with several selected layers today: stretching one way when a member is turned
resizes that member evenly. Moving, turning, even scaling and flipping are exact.

Effects on a group follow it, as a layer's do: a group keeps the placement it was moved to, which only its effects
see. Scaling the group scales its shadow, and Twirl's centre moves along.

### As a target, a mask and an input

- **Target:** a group marked as target takes its members with it. They leave the picture, and training
  aims at the finished group. A member can also be a target by itself, in a group that is not.
- **Goals, masks and image inputs** can pick a group wherever they can pick a layer. They read its finished
  picture. Loops are refused as now; a member reading its own group is a loop.
- **Training a network inside a group** works as now: the loss sees the layer, not the group.
- The target's change check (`_source_key`) must cover the group, its members and their networks' weights. It
  misses weights for target layers today, so that old fault is fixed here.

### In the Layers panel

- A group's row has a fold arrow and a folder in place of the picture. Members are indented. The eye, solo dot, target,
  opacity and blend work as on any row. Members of a hidden group are dimmed.
- **Ctrl+G** groups the selected layers, at the top one's place. **Ctrl+Shift+G** ungroups. Both are in the
  right-click menu, and a folder button beside the other add buttons makes a group.
- Dragging a row onto the middle of a group puts it in; dragging between rows shows, by the line's indent,
  which group it lands in.
- Selecting a group selects it as one thing: Ctrl+T, arrows, Move, copy, duplicate and Delete take all of
  it. Deleting a group deletes its members; one undo brings them back.
- The Move tool picks the layer under the pointer, as now. If that layer is in a selected group, the drag
  moves the group.
- Whether a group is folded is saved with the project and is not an undo step.
- Ungrouping drops the group's own opacity, blend, mask and effects, as in Photoshop. If they changed the look,
  a note says so.

### On the canvas

The engine keeps drawing single layers; the canvas composites groups in WebGL, so moving a member or
sliding the group's opacity stays at 60 frames a second. An isolated group takes one spare picture per level of
nesting.

The hard part is a group's effects at the edge of the view: a blur reads pixels outside it. Members of such a
group are asked for with the effects' reach around the view (the whole canvas for Mirror or Twirl), and the
group is composited at that size first. The caching of layers below the one being edited
(`planFrame`) works on top-level items, so a group counts as one item. Both need a before/after benchmark.

Export, thumbnails, copy merged and training targets share `composite_region`, which walks the groups. Layer
export writes one file per layer as now, lists each layer's group in the manifest, and bakes in nothing of the
group's own look.

### What the canvas and the panel need from the engine (built 2026-12-22)

**The state.** `doc.layers` has a row for each group, `kind: "group"`, right after (above) what it holds, with `name`,
`visible`, `opacity`, `blend` (`pass_through` or any layer's mode), `mask`, `target`, `clip`, `effects`, `effects_on` and
`folded`. Its `transform` (the identity when made) places its effects and nothing else: their points, angles and sizes, as a
layer's does. Never apply it to what the group holds, to the group's picture or to its mask. Every layer in a group has `group`, its id; others have no
such key, and a document without groups sends the state it always did. `renderKeys[group]` changes when what the group holds would
look different, before its own effects and mask; `maskKeys[group]` as for any layer.

**Pictures to ask for.** Those of the members, as now, and each group's mask (`kind: "mask"`). Not the group itself: a
`layer` or `thumb` request for a group works, and gives what it holds, composited without its effects, mask or opacity,
but whole and in one pass. It is for small pictures (a goal's or a mask's source, Ctrl-click), not for the canvas.

**How far around the view.** An isolated group with active effects is composited on the view grown by the reach of its
stack (`stackReach` of its effects, in shares of the canvas's short side, times its `transform`'s scale, as for a layer), stopping
at the canvas's edge; an infinite reach is the whole canvas. So its members, and the masks of its members and of the groups in it, are
asked for on that larger region, a member with effects by its own reach more, and nested groups add up. The group's own mask is
applied after its effects: the view is enough. Without effects of its own a group needs nothing more.

**What the UI works out itself** (the engine's version is in brackets, `document/groups.py` unless named):

- The tree, clipping units per group (`Order`, `clip_units`), and what is hidden, in the target or dimmed with its group (`in_target`,
  `showing` in `app/merge.py`).
- `isolated`: any mode but Pass through, an active effect, clipped to a layer, or any layer clipped to it, hidden ones too. A clip
  flag on the bottom layer of a group means nothing. Isolated, Pass through is Normal (`blend_of`).
- Drawing (`_Stack` in `composite/compositor.py`): a Pass through group at 100% without a mask is skipped, its members drawn as if they lay in its place.
  With an opacity or a mask, the members are drawn over a copy of the backdrop, then
  `mix(before, after, opacity * mask)` on premultiplied colour and alpha. Isolated: members on nothing, then effects, mask, opacity, blend.
- A drag: `placeGroup` in `multi.ts`, over the `transform` of every member, of the group and of the groups in it (`layers`), and over the
  `mask.transform` of those of the groups whose mask is an image and linked (`masks`): `moved_with` lists both. Moving one member alone
  leaves the group's as it is. A linked mask of a group is placed on the canvas, not inside the group's `transform` (`mask_frame`). Send the results as one `place_layers` with the gesture: the engine stores those numbers and works out none, so it
  cannot disagree with what was drawn. `transform_layers` does the same maths for MCP; `tests/fixtures/place_group.json` is read by both
  test suites.
- `applyLocal` needs `group`, `ungroup`, `move_layers`, `place_layers`, `fold_group`, groups in `remove_layer` and `duplicate_layers`
  (name the copies of members with `members: {id: copy}`), and `above` putting a new layer in the group of the one below it.

**Commands to send.** For a drag in the panel, `move_layers` with `above` or `below` a sibling, or `group` for on top in one: the indent
picks the sibling, so the place is never in doubt. A selection may name a group and layers in it: `group`, `move_layers`, `merge_layers`,
`transform_layers` and copying count those once, `duplicate_layers` and `remove_layer` do not, so leave the members out.

Decided while building:

- **An image mask of a group moves with it only when linked**, as a layer's does. `set_mask` on a group links it unless told otherwise.
- **Unlinked masks of members stay** when the group moves, as when the layers are moved together today.
- **Grouping only layers that are clipped to one outside** clips the group to it. A grouped base takes what is still clipped to it
  along, above the group. A layer grouped without its base is released, not clipped to another.
- **Grouping keeps the picture bit for bit** for whole clipping units; one that is cut apart can change.
- **Ungrouping** keeps what was hidden, a target or clipped so.
- **A target in a group that is not one** is drawn with that group's look. A target in a group that is merged stays, below the result.
- **Merging layers of several groups** puts the result in the topmost one's group and does not bake that group's look in; the looks of the
  others are. A group left with nothing by a merge goes; one emptied by moving layers out stays.
- **Effects on a group follow it** when it is moved, turned or scaled, as a layer's do (changed after the first build: see `transform`).
  Flipping mirrors their points, not their angles, as on a layer.

## 3. Merging

- **Merge** (Ctrl+E): several selected layers become one; a selected group becomes one layer; a single layer
  merges into the one below it.
- **Merge visible** (Ctrl+Shift+E): everything showing becomes one layer. Hidden layers and targets stay.
- **Stamp visible** (Ctrl+Alt+Shift+E): the same as a new layer on top, keeping the originals.

The result is a pixel layer at the canvas's full resolution, like Rasterize. It sits where the topmost merged
layer was. Effects, masks, opacity and blending among the merged layers are baked in.

- **A merged isolated group looks the same**, as it was one picture already: the new layer keeps its blend.
- **Layers that blend with something below them** (Multiply over a layer that is not merged, a pass-through
  group) can look different afterwards, since a flat picture cannot hold that. Photoshop has the same limit. A
  note says so when it happens; Merge visible avoids it.
- **Hidden layers:** Merge leaves hidden layers among the selected ones where they are. Merging a group drops its hidden members,
  as in Photoshop.
- **Clipped layers:** merging a base without what is clipped to it leaves them clipped to the result.
- **What read a merged layer:** a merged group passes its id to the result, so masks, inputs and goals that read
  it carry on. The result of merging layers takes the bottom one's id, and readers of the others
  are pointed at it. A network that reads a merged layer therefore keeps an input.
- Merging a network that is training stops the run first, as Rasterize does.
- One undo step brings back every layer, weights included.

**Shortcuts:** Ctrl+E was Export. It is Merge now, as in the approved mockup, and Export is Ctrl+Alt+Shift+S.

## Details settled by the mockup

- The indent comes after the eye, solo and target buttons, which stay in their columns. A clipped layer
  shows an arrow before its picture.
- A drop under a group's last member stays in the group; pulling the pointer left takes it out one level at a
  time. The folder it lands in lights up.
- Pass through is greyed out while effects or clipping isolate the group.
- Select pixels is in the right-click menu too. With Ctrl held, the thumbnail gets a dashed outline.
- A group's Layer tab has no Position section. Solo on a group shows its members; solo on a member shows it
  alone, with the group's look.
- The folder button does what Ctrl+G does. Several selected layers drag together.
- Ctrl-click does not select the layer, as in Photoshop.
- A group's row has a folder, not a small picture of the result.

## Tests

- Grouping any run of layers with Pass through at 100% leaves the picture identical (random documents).
- Canvas against engine for every blend, nested groups, opacity, masks, clips and effects on groups, at rest
  and mid-drag, zoomed in and at the canvas's edge.
- After any random sequence of add, move, group, ungroup, duplicate, paste, delete, merge and undo, the
  runs are unbroken and every `group` exists.
- Merge: an isolated group and Merge visible match the picture before. Undo restores every weight.
- Files: round trip; a file from 0.3.1 opens the same; 0.3.1 refuses a file with groups by name.
- Soft selections: today's shapes give today's coverage exactly; Fill, Delete, Copy and the brush at half strength.

## Building it

1. Pixel selections, Ctrl-click and Quick mask (after History is merged; both change `session.py`).
2. Merging, with the shortcut the owner picks.
3. Groups in the engine: model, files, commands, compositing, targets, masks, MCP.
4. Groups on the canvas and in the panel, from the approved mockup. Benchmark against 0.3.1.

Each step has its own builder, a different tester, and its own merge into `next-0.3.2`.
