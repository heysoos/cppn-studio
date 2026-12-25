// The layer row's right-click menu: grouped as in Photoshop (mask, clip, rasterize | group | merge | delete), every item
// with an icon, Delete layer last and in the danger colour.
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { cppn, T0 } from "../testDocs";
import type { Layer } from "../protocol";
import { effectsCommands, RowMenu } from "./LayersPanel";

const menu = (layer: Layer) => renderToStaticMarkup(<RowMenu layer={layer} at={{ x: 0, y: 0 }} onClose={() => {}} />);
const masked = cppn("a", { mask: { asset: "m", transform: T0, invert: false, linked: true, channel: "alpha" } });

/** The items in order, a separator as "—". */
function items(html: string): string[] {
  return [...html.matchAll(/<li role="separator"|<button[^>]*role="menuitem"[^>]*>.*?<span class="menu-label">([^<]*)<\/span>/g)].map((m) => m[1] ?? "—");
}

describe("the layer row menu", () => {
  it("groups the mask, clip and rasterize, then grouping, then the merges, then Delete layer alone", () => {
    expect(items(menu(masked))).toEqual(["Paint mask", "Show mask", "Apply mask", "Delete mask", "Clip", "Select pixels", "Rasterize", "—", "Group", "—", "Merge", "Merge visible", "Stamp visible", "—", "Delete layer"]);
    expect(items(menu(cppn("a")))).toEqual(["Add mask", "Clip", "Select pixels", "Rasterize", "—", "Group", "—", "Merge", "Merge visible", "Stamp visible", "—", "Delete layer"]);
  });

  it("has Ungroup for a group, and nothing that needs pixels of its own", () => {
    const { net: _n, z: _z, train: _t, trained_steps: _s, ...base } = masked;
    expect(items(menu({ ...base, kind: "group", folded: false }))).toEqual(["Paint mask", "Show mask", "Delete mask", "Clip", "Select pixels", "—", "Group", "Ungroup", "—", "Merge", "Merge visible", "Stamp visible", "—", "Delete group"]);
  });

  it("turns the layer's effects off and on, when it has any", () => {
    const effects = [{ id: "e", kind: "blur", enabled: true, params: {} }];
    expect(items(menu(cppn("a", { effects })))).toEqual(["Add mask", "Clip", "Turn off effects", "Select pixels", "Rasterize", "—", "Group", "—", "Merge", "Merge visible", "Stamp visible", "—", "Delete layer"]);
    expect(items(menu(cppn("a", { effects, effects_on: false })))).toContain("Turn on effects");
  });

  it("turns the effects of every selected layer that has some the way of the one clicked", () => {
    const effects = [{ id: "e", kind: "blur", enabled: true, params: {} }];
    const layers = [cppn("a", { effects }), cppn("b", { effects, effects_on: false }), cppn("c"), cppn("d", { effects })];
    expect(effectsCommands(layers, ["a", "b", "c"], layers[0])).toEqual([{ op: "set_layer", id: "a", props: { effects_on: false } }]);
    expect(effectsCommands(layers, ["a", "b", "d"], layers[1])).toEqual([{ op: "set_layer", id: "b", props: { effects_on: true } }]);
    expect(effectsCommands(layers, ["a", "d"], layers[0]).map((c) => (c as { id: string }).id)).toEqual(["a", "d"]);
    expect(effectsCommands(layers, ["b"], layers[3]).map((c) => (c as { id: string }).id)).toEqual(["d"]); // not one of the selected: itself alone
  });

  it("names the clip it releases", () => {
    expect(items(menu(cppn("a", { clip: true })))).toContain("Release");
  });

  it("gives every item an icon", () => {
    for (const html of [menu(masked), menu(cppn("a"))]) {
      const buttons = [...html.matchAll(/<button[^>]*role="menuitem"[^>]*>(.*?)<\/button>/g)];
      expect(buttons.length).toBeGreaterThan(0);
      for (const b of buttons) expect(b[1]).toMatch(/<svg/);
    }
  });

  it("draws Delete layer in the danger colour, with its key", () => {
    const del = menu(cppn("a")).match(/<button[^>]*class="([^"]*)"[^>]*>(?:(?!<\/button>).)*Delete layer(?:(?!<\/button>).)*<\/button>/);
    expect(del?.[1]).toContain("menu-danger");
    expect(del?.[0]).toContain("<kbd>Delete</kbd>");
  });

  it("has no plus sign in a label", () => {
    expect(menu(cppn("a"))).not.toMatch(/>\+ /);
  });
});
