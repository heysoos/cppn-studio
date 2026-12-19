# What the approved mockup draws, and where the app stands

The approved mockup is `out/ui-mockups/v2.html`. This list is every picture it draws, checked
against the app, so nothing agreed has to be remembered. Tick an item when the app matches.
Things the app adds beyond the mockup (Fourier waves, the fade profile, the aim preview, the
loss chart) are kept.

## Train

- [x] **Learning-rate schedule** shows only while the mouse is over a learning-rate setting or one
      is being dragged, as an overlay above the Learning section. Draws: log steps with grid
      labels, a steps axis and a dashed stop line. Stop after belongs with the learning settings.
- [x] **Sampling picture** at the top of Sampling: the layer with one dot per trained pixel,
      live with Resolution, Position noise and Masked pixels only (outside the mask dimmed).
      The app's newer modes need theirs too: *area* (the target's area outlined, points inside)
      and *scatter* (points denser where the target has detail, with Emphasis and Points).
      The engine works the layout out (`/api/layers/{id}/samples`), so it is what training does.
- [x] **Objective map**: this layer, its R G B A dots and a W node, wires coloured by category and
      as thick as their weight, one tile per goal; dimmed when off. Hover links tile and card;
      clicking a tile opens its card.
- [x] **Compare** as picture tiles: the target, its brightness, its structure map.
- [x] **Detail** with a thumbnail blurred as much as the setting.
- [x] **Target card**: a large picture of the target.
- [x] **Outside the target** as picture tiles.
- [x] **Texture sizes** as five drag bars (Finest to Largest), open, not sliders in a fold.
- [x] **Trains** chips carry the channel colours; right-click selects all.

## Network

- [x] Diagram: hover lights partners; clicking a glyph cycles its activation.
- [x] Diagram: activation glyphs for sine networks too.
- [x] Diagram: an image input's pill shows the image.
- [x] Presets, input thumbnails, layer rows, activation and output tiles, latent bars.

## Layer

- [x] Before and after, channel chips, curve editor, hue wheel.
- [x] Hue and Saturation meters carry a gradient strip along their bottom.
