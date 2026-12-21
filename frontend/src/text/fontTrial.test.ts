import { describe, expect, it } from "vitest";
import { FontTrial, stepFamily } from "./fontTrial";
import { closestStyle, familiesOf, type FaceInfo } from "./fonts";

const face = (family: string, style: string, weight = 400, italic = false): FaceInfo => ({ id: `${family}-${style}`, family, style, weight, italic });
const LIST = [face("Arial", "Regular"), face("Arial", "Bold", 700), face("Segoe UI", "Regular"), face("Segoe UI", "Bold", 700), face("Times", "Regular")];
const families = familiesOf(LIST);
const pick = (fam: (typeof families)[number], from: { font: string; style: string }) => {
  const have = LIST.find((f) => f.family === from.font && f.style === from.style) ?? null;
  return { font: fam.name, style: closestStyle(fam.faces, have).style };
};

function trial(start = { font: "Arial", style: "Bold" }) {
  const seen: { font: string; style: string }[] = [];
  const shown: ({ font: string; style: string } | null)[] = [];
  return { seen, shown, t: new FontTrial(start, (c) => seen.push(c), pick, (c) => shown.push(c)) };
}

describe("trying fonts in the menu", () => {
  it("shows a hovered font as a preview only: the document and the engine are not touched", () => {
    const { seen, shown, t } = trial();
    t.hover(families[1]);
    expect(shown).toEqual([{ font: "Segoe UI", style: "Bold" }]);
    expect(seen).toEqual([]);
  });
  it("drops the preview when the pointer leaves the list", () => {
    const { seen, shown, t } = trial();
    t.hover(families[1]);
    t.leave();
    expect(shown.at(-1)).toBeNull();
    expect(seen).toEqual([]);
  });
  it("shows no preview for the font that already stands", () => {
    const { shown, t } = trial();
    t.hover(families[0]);
    expect(shown).toEqual([null]);
  });
  it("applies a font when it is settled (click, Enter, arrows), once", () => {
    const { seen, shown, t } = trial();
    t.hover(families[2]);
    t.settle(families[2]);
    expect(seen).toEqual([{ font: "Times", style: "Regular" }]);
    expect(shown.at(-1)).toBeNull();
    t.settle(families[2]);
    expect(seen).toHaveLength(1);
  });
  it("keeps an arrowed-to font as the one to go back to after hovering another", () => {
    const { seen, t } = trial();
    t.settle(families[2]);
    t.hover(families[1]);
    t.leave();
    expect(seen.at(-1)).toEqual({ font: "Times", style: "Regular" });
  });
  it("bases each hover on the style the menu began with, so passing over fonts does not wander", () => {
    const { shown, t } = trial({ font: "Arial", style: "Bold" });
    t.hover(families[2]); // Times has only Regular
    t.hover(families[1]); // back to Segoe: Bold again, not Regular
    expect(shown.at(-1)).toEqual({ font: "Segoe UI", style: "Bold" });
  });
  it("cancel restores where the menu began, whatever was arrowed to", () => {
    const { seen, t } = trial();
    t.settle(families[1]);
    t.cancel();
    expect(seen.at(-1)).toEqual({ font: "Arial", style: "Bold" });
  });
  it("cancel with nothing settled changes nothing", () => {
    const { seen, t } = trial();
    t.hover(families[1]);
    t.cancel();
    expect(seen).toEqual([]);
  });
});

describe("a font the page cannot draw", () => {
  it("is put on the text for the engine to draw, and taken off when the pointer leaves", () => {
    const { seen, shown, t } = trial();
    t.hover(families[1], false);
    expect(seen).toEqual([{ font: "Segoe UI", style: "Bold" }]);
    expect(shown.at(-1)).toBeNull();
    t.leave();
    expect(seen.at(-1)).toEqual({ font: "Arial", style: "Bold" });
  });
  it("gives way to a preview of the next font, and back to the standing one under it", () => {
    const { seen, shown, t } = trial();
    t.hover(families[1], false);
    t.hover(families[2]);
    expect(seen.at(-1)).toEqual({ font: "Arial", style: "Bold" });
    expect(shown.at(-1)).toEqual({ font: "Times", style: "Regular" });
  });
});

describe("stepping through the fonts with the arrows", () => {
  it("moves to the next and previous family, stopping at the ends", () => {
    expect(stepFamily(families, "Arial", 1)?.name).toBe("Segoe UI");
    expect(stepFamily(families, "segoe ui", -1)?.name).toBe("Arial");
    expect(stepFamily(families, "Arial", -1)?.name).toBe("Arial");
    expect(stepFamily(families, "Times", 1)?.name).toBe("Times");
  });
  it("starts from an end when the font is not in the list", () => {
    expect(stepFamily(families, "Missing", 1)?.name).toBe("Arial");
    expect(stepFamily(families, "Missing", -1)?.name).toBe("Times");
    expect(stepFamily([], "Arial", 1)).toBeNull();
  });
});
