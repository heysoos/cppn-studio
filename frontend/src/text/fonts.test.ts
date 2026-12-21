import { describe, expect, it, vi } from "vitest";
import { closestStyle, familiesOf, pushRecent, resolveFace, searchFamilies, type FaceInfo } from "./fonts";

const face = (family: string, style: string, weight = 400, italic = false): FaceInfo => ({ id: `${family}-${style}`, family, style, weight, italic });
const LIST = [
  face("Arial", "Regular"),
  face("Arial", "Bold", 700),
  face("Arial", "Italic", 400, true),
  face("Arial Black", "Regular", 900),
  face("Segoe UI", "Light", 300),
  face("Segoe UI", "Regular"),
  face("Times New Roman", "Regular"),
  face("Gill Sans MT", "Regular"),
];

describe("font families", () => {
  it("groups faces by family, in order", () => {
    const fams = familiesOf(LIST);
    expect(fams.map((f) => f.name)).toEqual(["Arial", "Arial Black", "Segoe UI", "Times New Roman", "Gill Sans MT"]);
    expect(fams[0].faces.map((f) => f.style)).toEqual(["Regular", "Bold", "Italic"]);
  });
  it("searches names: starts first, then a word that starts, then anywhere", () => {
    const fams = familiesOf(LIST);
    expect(searchFamilies(fams, "s").map((f) => f.name)).toEqual(["Segoe UI", "Gill Sans MT", "Arial", "Arial Black", "Times New Roman"].filter((n) => n.toLowerCase().includes("s")).sort((a, b) => rank(a) - rank(b)));
    expect(searchFamilies(fams, "ROMAN").map((f) => f.name)).toEqual(["Times New Roman"]);
    expect(searchFamilies(fams, "  ").length).toBe(fams.length);
    expect(searchFamilies(fams, "zzz")).toEqual([]);
    function rank(n: string) {
      const l = n.toLowerCase();
      return l.startsWith("s") ? 0 : l.split(/[\s-]+/).some((w) => w.startsWith("s")) ? 1 : 2;
    }
  });
  it("keeps the most recent fonts first, once each", () => {
    expect(pushRecent(["Arial", "Segoe UI"], "segoe ui")).toEqual(["segoe ui", "Arial"]);
    expect(pushRecent(["a", "b", "c", "d", "e", "f"], "g")).toEqual(["g", "a", "b", "c", "d", "e"]);
  });
});

describe("which face draws a layer", () => {
  it("is the named face, or falls back as the engine does", () => {
    expect(resolveFace(LIST, "arial", "BOLD")).toEqual({ face: LIST[1], exact: true });
    expect(resolveFace(LIST, "Arial", "Condensed")).toEqual({ face: LIST[0], exact: false });
    expect(resolveFace(LIST, "Missing", "Regular")).toEqual({ face: LIST[0], exact: false });
    expect(resolveFace(LIST.slice(4), "Missing", "Regular")).toEqual({ face: LIST[5], exact: false });
    expect(resolveFace([], "Arial", "Regular")).toEqual({ face: null, exact: false });
  });
  it("keeps the style when the family changes, or the nearest weight and slant", () => {
    const segoe = familiesOf(LIST)[2].faces;
    expect(closestStyle(segoe, LIST[0]).style).toBe("Regular");
    expect(closestStyle(segoe, face("X", "Thin", 250)).style).toBe("Light");
    expect(closestStyle(familiesOf(LIST)[0].faces, face("X", "Oblique", 400, true)).style).toBe("Italic");
  });
});

describe("a face the page cannot load", () => {
  it("is marked once and not fetched again, so the engine draws it instead", async () => {
    const { faceFailed, readyFace } = await import("./fonts");
    let fetches = 0;
    vi.stubGlobal("fetch", async () => {
      fetches += 1;
      return { ok: false, json: async () => null };
    });
    vi.stubGlobal("FontFace", class {
      load() {
        fetches += 1;
        return Promise.reject(new Error("OTS parsing error"));
      }
    });
    expect(await readyFace("broken")).toBeNull();
    expect(faceFailed("broken")).toBe(true);
    const after = fetches;
    await readyFace("broken");
    await readyFace("broken");
    expect(fetches).toBe(after);
    vi.unstubAllGlobals();
  });
});
