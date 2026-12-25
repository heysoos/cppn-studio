// The colour window is a real picker: a saturation/value square, a hue strip, a hex field and the
// Recent row, with the H/S/V sliders folded away, and a terse keys caption.
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { ColourWindow } from "./PaintPalette";

const html = renderToStaticMarkup(<ColourWindow which="colour" onClose={() => {}} />);

describe("the colour window", () => {
  it("has a saturation/value square and a hue strip", () => {
    expect(html).toContain('aria-label="Saturation and value"');
    expect(html).toContain('aria-label="Hue"');
    expect(html).toContain('class="cp-sv"');
    expect(html).toContain('class="cp-hue"');
  });
  it("has a hex field and the Recent row, even before anything is painted", () => {
    expect(html).toMatch(/Hex/);
    expect(html).toContain('aria-label="Recent"');
  });
  it("folds the HSV and Evenlab sliders away", () => {
    expect(html).toContain("HSV");
    expect(html).toContain("Evenlab");
    expect(html).not.toContain('aria-label="Lightness"');
    expect(html).not.toContain('aria-label="Saturation"');
  });
  it("says Enter: apply · Esc: cancel", () => {
    expect(html).toContain('<kbd class="key" data-tight="">Enter</kbd>: apply · <kbd class="key" data-tight="">Esc</kbd>: cancel');
  });
});
