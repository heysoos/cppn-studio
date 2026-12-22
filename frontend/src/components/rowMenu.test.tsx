// The layer row's right-click menu: grouped as in Photoshop (mask | clip, rasterize | merge | delete), every item
// with an icon, Delete layer last and in the danger colour.
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { cppn, T0 } from "../testDocs";
import type { Layer } from "../protocol";
import { RowMenu } from "./LayersPanel";

const menu = (layer: Layer, index = 1) => renderToStaticMarkup(<RowMenu layer={layer} index={index} at={{ x: 0, y: 0 }} onClose={() => {}} />);
const masked = cppn("a", { mask: { asset: "m", transform: T0, invert: false, linked: true, channel: "alpha" } });

/** The items in order, a separator as "—". */
function items(html: string): string[] {
  return [...html.matchAll(/<li role="separator"|<button[^>]*role="menuitem"[^>]*>.*?<span class="menu-label">([^<]*)<\/span>/g)].map((m) => m[1] ?? "—");
}

describe("the layer row menu", () => {
  it("groups the mask items, then clip and rasterize, then the merges, then Delete layer alone", () => {
    expect(items(menu(masked))).toEqual(["Paint mask", "Show mask", "Apply mask", "Delete mask", "—", "Clip", "Select pixels", "Rasterize", "—", "Merge", "Merge visible", "Stamp visible", "—", "Delete layer"]);
    expect(items(menu(cppn("a")))).toEqual(["Add mask", "—", "Clip", "Select pixels", "Rasterize", "—", "Merge", "Merge visible", "Stamp visible", "—", "Delete layer"]);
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
