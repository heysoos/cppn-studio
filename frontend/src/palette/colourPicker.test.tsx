// One colour picker everywhere: no control falls back on the browser's own, and a swatch says how it is used.
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { ColourButton, ColourPicker } from "./ColourPicker";
import { Stops } from "./PaletteWindow";

const SOURCES = import.meta.glob("../**/*.tsx", { query: "?raw", import: "default", eager: true }) as Record<string, string>;

describe("the one colour picker", () => {
  it("no browser colour input is left", () => {
    expect(Object.entries(SOURCES).filter(([file, text]) => !file.includes(".test.") && /type="color"/.test(text)).map(([file]) => file)).toEqual([]);
  });
  it("a swatch opens it on a click and resets on a right-click", () => {
    const html = renderToStaticMarkup(<ColourButton name="Ink" help="" value="#ff000080" resetTo="#000000" onChange={() => {}} />);
    expect(html).toContain('aria-haspopup="dialog"');
    expect(html).toContain("background:#ff0000"); // its alpha is not lost, only not shown
    expect(html).toContain("Click opens the colour window · Right-click resets");
  });
  it("gradient stops are the same swatches", () => {
    const html = renderToStaticMarkup(<Stops stops={[[0, "#000000"], [1, "#ffffff"]]} onChange={() => {}} />);
    expect(html.match(/aria-haspopup="dialog"/g)).toHaveLength(2);
  });
});

describe("the picker's window", () => {
  const html = renderToStaticMarkup(<ColourPicker title="Ink" value="#ff000080" alpha onChange={() => {}} onClose={() => {}} />);
  it("does not dim the picture whose colours are being judged", () => {
    expect(html).toContain('class="scrim scrim-clear"');
  });
  it("shows the alpha of a colour that has one", () => {
    expect(html).toContain('value="#ff000080"');
  });
});
