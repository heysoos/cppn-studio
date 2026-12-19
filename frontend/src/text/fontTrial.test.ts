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
  return { seen, t: new FontTrial(start, (c) => seen.push(c), pick) };
}

describe("trying fonts in the menu", () => {
  it("shows a hovered font, keeping the style the text began with where it can", () => {
    const { seen, t } = trial();
    t.hover(families[1]);
    expect(seen).toEqual([{ font: "Segoe UI", style: "Bold" }]);
  });
  it("puts the font back when the pointer leaves the list", () => {
    const { seen, t } = trial();
    t.hover(families[1]);
    t.leave();
    expect(seen.at(-1)).toEqual({ font: "Arial", style: "Bold" });
  });
  it("does nothing on leaving when nothing was hovered", () => {
    const { seen, t } = trial();
    t.leave();
    expect(seen).toEqual([]);
  });
  it("keeps an arrowed-to font as the one to go back to after hovering another", () => {
    const { seen, t } = trial();
    t.settle(families[2]);
    t.hover(families[1]);
    t.leave();
    expect(seen.at(-1)).toEqual({ font: "Times", style: "Regular" });
  });
  it("bases each hover on the style the menu began with, so passing over fonts does not wander", () => {
    const { seen, t } = trial({ font: "Arial", style: "Bold" });
    t.hover(families[2]); // Times has only Regular
    t.hover(families[1]); // back to Segoe: Bold again, not Regular
    expect(seen.at(-1)).toEqual({ font: "Segoe UI", style: "Bold" });
  });
  it("cancel restores where the menu began, whatever was arrowed to", () => {
    const { seen, t } = trial();
    t.settle(families[1]);
    t.cancel();
    expect(seen.at(-1)).toEqual({ font: "Arial", style: "Bold" });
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
