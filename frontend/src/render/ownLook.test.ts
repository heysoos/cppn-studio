import { describe, expect, it } from "vitest";
import type { Effect, Layer } from "../protocol";
import { ownLook, stackFor, type Look, type RawPicture } from "./ownLook";

const pixels = () => new Uint8ClampedArray([200, 100, 0, 255, 10, 20, 30, 128]);
const raw = (): RawPicture => ({ pixels: pixels(), width: 2, height: 1 });
const look = (effects: Effect[] = [], effects_on = true): Look => ({ effects, effects_on, transform: { tx: 0, ty: 0, scale_x: 1, scale_y: 1, rotation: 0 } });
const fx = (id: string, enabled = true): Effect => ({ id, kind: "blur", enabled, params: { radius: 0.02 } });

describe("a small picture of a layer", () => {
  it("is the engine's pixels when the layer has no effects", () => {
    expect([...ownLook(raw(), look())]).toEqual([...pixels()]);
  });
});

describe("the effects a small picture shows", () => {
  const layer = (effects: Effect[], effects_on = true) => ({ effects, effects_on }) as Pick<Layer, "effects" | "effects_on">;

  it("are the layer's switched-on effects, in order", () => {
    expect(stackFor(layer([fx("a"), fx("b", false), fx("c")])).map((e) => e.id)).toEqual(["a", "c"]);
  });

  it("stop after the first `upTo` switched-on ones: a step's picture", () => {
    const l = layer([fx("a"), fx("b", false), fx("c"), fx("d")]);
    expect(stackFor(l, 0)).toEqual([]);
    expect(stackFor(l, 2).map((e) => e.id)).toEqual(["a", "c"]);
    expect(stackFor(l, 9).map((e) => e.id)).toEqual(["a", "c", "d"]);
  });

  it("are none while the layer's effects are switched off", () => {
    expect(stackFor(layer([fx("a"), fx("c")], false))).toEqual([]);
    expect(stackFor(layer([fx("a")], false), 1)).toEqual([]);
  });

  it("leave a layer whose effects are switched off as the engine drew it, with no GPU", () => {
    expect([...ownLook(raw(), look([fx("a")], false))]).toEqual([...pixels()]);
  });
});

describe("every small picture of a layer", () => {
  // The engine sends a layer's pixels before its effects (colour among them); the canvas adds
  // them. A view that draws those pixels as they come shows the layer differently from the canvas.
  const sources = import.meta.glob(["../components/*.tsx", "../effects/*.tsx"], { query: "?raw", import: "default", eager: true }) as Record<string, string>;

  it("goes through the layer's effects", () => {
    const drawers = Object.entries(sources).filter(([, text]) => /onFrame\("(thumb|variation)"/.test(text));
    expect(drawers.map(([path]) => path.split("/").pop()).sort()).toEqual(["EffectsTab.tsx", "LayersPanel.tsx", "PresetGrid.tsx", "StartingWeights.tsx", "Variations.tsx"]);
    for (const [path, text] of drawers) {
      expect(/drawOwnLook\(/.test(text), `${path} draws a layer without its effects`).toBe(true);
    }
    for (const [path, text] of Object.entries(sources)) expect(/putImageData\(new ImageData\(new Uint8ClampedArray\(frame\.pixels\)/.test(text), `${path} draws the engine's pixels as they come`).toBe(false);
  });

  it("except preset tiles, which show the preset's network alone: an effect's detail is lost at tile size", () => {
    const grid = Object.entries(sources).find(([path]) => path.endsWith("PresetGrid.tsx"))![1];
    expect(grid).toMatch(/drawOwnLook\([^;]*effects_on: false/);
  });
});
