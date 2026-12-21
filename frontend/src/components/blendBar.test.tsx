// The blend mode and opacity above the layer list: they had no help, and right-click did not reset them.
import { describe, expect, it } from "vitest";
import type { Command, Layer } from "../protocol";
import { blendProps, opacityProps } from "./LayersPanel";

const event = () => ({ preventDefault: () => {}, stopPropagation: () => {} }) as never;

describe("the blend bar", () => {
  it("resets the blend mode to Normal and the opacity to 100% with a right-click", () => {
    const sent: Command[] = [];
    const layer = { id: "a", blend: "multiply", opacity: 0.4 } as Layer;
    blendProps(layer, (c) => sent.push(c)).onContextMenu!(event());
    opacityProps(layer, (c) => sent.push(c)).onContextMenu!(event());
    expect(sent).toEqual([
      { op: "set_layer", id: "a", props: { blend: "normal" } },
      { op: "set_layer", id: "a", props: { opacity: 1 } },
    ]);
  });

  it("sends nothing when a control is already at its default", () => {
    const sent: Command[] = [];
    const layer = { id: "a", blend: "normal", opacity: 1 } as Layer;
    blendProps(layer, (c) => sent.push(c)).onContextMenu!(event());
    opacityProps(layer, (c) => sent.push(c)).onContextMenu!(event());
    expect(sent).toEqual([]);
  });

  it("explains both in the help bar, right-click included", () => {
    for (const props of [blendProps, opacityProps].map((f) => f({ id: "a", blend: "normal", opacity: 1 } as Layer, () => {}) as Record<string, unknown>)) {
      expect(props["data-help"]).toBeTruthy();
      expect(String(props["data-help-keys"])).toMatch(/right-click resets/i);
    }
  });
});

// the stylesheet as written (Vitest empties CSS imports); node's fs, typed here as the UI has no node types
const read = async (name: string) => {
  const fs = (await import(/* @vite-ignore */ "node:fs/promises" as string)) as { readFile(p: URL, e: string): Promise<string> };
  return fs.readFile(new URL(`../styles/${name}`, import.meta.url), "utf8");
};

describe("switch buttons", async () => {
  const css = await read("app.css");
  it("keep their on look under the pointer (hovering a target or solo that is on made it look off)", () => {
    expect(css).toMatch(/\.icon-button\[data-active\]:hover:not\(:disabled\)\s*\{[^}]*var\(--c-accent\)/);
  });
  it("wrap the blend mode so its select still fills its column", () => {
    expect(css).toMatch(/\.blend-mode\s*\{[^}]*display:\s*grid/);
  });
});
