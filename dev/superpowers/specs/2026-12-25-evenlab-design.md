# Evenlab: an output, a palette mix and colour window sliders

Status: approved by the owner (2026-12-25), not released.

## Why

Evenlab 0.1 (meetevenlab.vercel.app, @XorDev, MIT) is a colour space like OKLab whose lightness is
CIE L*, so one lightness has one contrast in every hue, and whose straight blends almost never leave
sRGB. Checked in a throwaway script: contrast 4.50 in every hue (OKLab 4.2 to 5.3); 0.2% of fully
vivid blends leave sRGB (OKLab 12%). Its plain blends are greyer than OKLab's.

Not goals: replacing OKLab anywhere, the "vivid" blends round the hues, its difference formula, shades or
chart colours, the Harmony tab (stays OKLCh). Existing projects look the same.

## Approaches

| Approach | Trade-off |
|---|---|
| **Output, Mix and colour window (picked by the owner)** | Every place a colour is made; three small additions |
| The same plus vivid blends | Better palettes perhaps, but new blend code on both sides |
| Output and Mix only | Leaves out the sliders, where steady brightness helps most |

## What is built

- `output: "evenlab"`: sigmoid L, tanh a and b, times 0.5. sRGB reaches 0.49 in b (pure blue), so 0.5 lets
  training reach every colour. L is read as the grey RGB would show, as for OKLab.
- `gradient_space: "evenlab"`: Mix has RGB, OKLab, Evenlab.
- Both use the clip that keeps lightness and direction and gives up chroma.
- Colour window: a folded **Evenlab** section under HSV: Lightness, Saturation (share of the most sRGB can
  show at that lightness and hue) and Hue (the site's corrected hue), each with its colours on the track.
  Like HSV, the values on show survive greys, black and white.
- Schema 17, only when a project uses either.
- The formula is written from the site's published numbers, credited in both files.
- The Output tiles sit three to a row, and Mix is tiles under Wrap: five and three names did not fit beside each other.
