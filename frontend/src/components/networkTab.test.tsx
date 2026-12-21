import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { CPPNLayer } from "../protocol";
import { NETWORK_SECTIONS, presetQuestion } from "../kit/netEdit";
import { useApp } from "../state/store";
import { chooseSection } from "./Rail";
import { NetDiagram } from "./NetDiagram";
import { StartingWeights } from "./StartingWeights";

describe("the Network tab's rail", () => {
  it("starts with Overview (the diagram and presets); the rest are their own sections", () => {
    expect(NETWORK_SECTIONS).toEqual(["Overview", "Inputs", "Output", "Architecture", "Weights"]);
  });
});

describe("choosing a section on the rail", () => {
  const items = [
    { name: "A", icon: null, content: null, onEnter: vi.fn() },
    { name: "B", icon: null, content: null, onEnter: vi.fn() },
  ];
  it("tells the section it was entered", () => {
    const choose = vi.fn();
    chooseSection(items, "A", "B", choose);
    expect(choose).toHaveBeenCalledWith("B");
    expect(items[1].onEnter).toHaveBeenCalledOnce();
    expect(items[0].onEnter).not.toHaveBeenCalled();
  });
  it("does not tell it again when it is chosen while showing", () => {
    items[0].onEnter.mockClear();
    chooseSection(items, "A", "A", vi.fn());
    expect(items[0].onEnter).not.toHaveBeenCalled();
  });
});

const net = {
  inputs: ["x", "y", "r"],
  image_inputs: [],
  widths: [8, 8],
  activation: "tanh",
  output: "rgb",
  alpha: false,
  z_dim: 2,
  init: "normal",
  seed: 1,
} as unknown as CPPNLayer["net"];
const layer = { id: "L", kind: "cppn", net, z: [0, 0], train: null, trained_steps: 0, effects: [], effects_on: true, transform: null } as unknown as CPPNLayer;

describe("the Weights section", () => {
  // a server render reads the store's first state
  Object.assign(useApp.getInitialState(), { doc: { canvas: { width_px: 3000, height_px: 2000 } } });
  const html = renderToStaticMarkup(<StartingWeights layer={layer} restart={async () => true} reseed={() => {}} />);
  it("puts New seed and Show weights first, then the histogram, the pad and preview, then the draws", () => {
    const at = (s: string) => {
      const i = html.indexOf(s);
      expect(i, s).toBeGreaterThanOrEqual(0);
      return i;
    };
    expect(at("New seed")).toBeLessThan(at("weights-hist"));
    expect(at("Show weights")).toBeLessThan(at("weights-hist"));
    expect(at("weights-hist")).toBeLessThan(at("scale-pad"));
    expect(at("scale-pad")).toBeLessThan(at("init-preview"));
    expect(at("init-preview")).toBeLessThan(at("init-tiles"));
  });
  it("shapes its pictures like the canvas", () => {
    expect(html).toContain("--canvas-aspect:1.5");
  });
});

// the stylesheets as written (Vitest empties CSS imports); node's fs, typed here as the UI has no node types
const read = async (name: string) => {
  const fs = (await import(/* @vite-ignore */ "node:fs" as string)) as { readFileSync: (p: URL, enc: "utf8") => string };
  return fs.readFileSync(new URL(`../styles/${name}`, import.meta.url), "utf8");
};

describe("section headers", async () => {
  const appCss = await read("app.css");
  const weightsCss = await read("weights.css");
  it("space the title from what follows it, folding or not (the Weights chip touched the title on the rail)", () => {
    const rule = appCss.match(/\.section-head\s*\{[^}]*\}/g)?.find((r: string) => /\bgap:/.test(r));
    expect(rule).toBeTruthy();
  });
  it("keep step counts from shifting the header while training", () => {
    const chip = weightsCss.match(/\.weights-chip\s*\{[^}]*\}/)?.[0] ?? "";
    expect(chip).toContain("tabular-nums");
  });
});

describe("the network diagram", () => {
  const draw = (width: number) =>
    renderToStaticMarkup(<NetDiagram layer={{ ...layer, net: { ...net, gradient: [], z_scale: 1, coord_scale: 2 } } as CPPNLayer} width={width} onCycleAct={() => {}} onWidths={() => {}} onOutput={() => {}} onPick={() => {}} />);
  it("is as wide as the place it is given, so the output and the count are never cut off", () => {
    const html = draw(400);
    expect(html).toMatch(/<svg[^>]*width="400"[^>]*viewBox="0 0 400 196"/);
    expect(html).toMatch(/class="net-count" x="398"/);
  });
  it("is scaled down to fit a narrow place rather than crowd its layers", () => {
    const html = draw(300);
    expect(html).toMatch(/<svg[^>]*width="300"[^>]*viewBox="0 0 340 196"/);
  });
});

describe("applying a preset to a trained layer", () => {
  const q = presetQuestion("Soft Colors", 86);
  it("asks in a preset's words, not a reroll's", () => {
    expect(q.title).toBe("Apply preset Soft Colors?");
    expect(q.ok).toBe("Apply");
    expect(q.text).toMatch(/replaces the network/);
    expect(q.text).toMatch(/86 steps/);
    expect(`${q.title} ${q.text}`).not.toMatch(/reroll/i);
  });
});

describe("the presets", async () => {
  const appCss = await read("app.css");
  it("scroll with the rest of the section, not in a box of their own", () => {
    const grid = appCss.match(/\.preset-grid\s*\{[^}]*\}/)?.[0] ?? "";
    expect(grid).toContain("grid-template-columns");
    expect(grid).not.toMatch(/max-height|overflow/);
  });
});

describe("the network diagram's output", () => {
  const draw = (alpha: boolean) =>
    renderToStaticMarkup(<NetDiagram layer={{ ...layer, net: { ...net, alpha, gradient: [], z_scale: 1, coord_scale: 2 } } as CPPNLayer} width={400} onCycleAct={() => {}} onWidths={() => {}} onOutput={() => {}} onPick={() => {}} />);
  it("names the opacity output alpha, as the weights drawer does", () => {
    expect(draw(true)).toContain("+ alpha");
    expect(draw(false)).not.toContain("alpha");
  });
});
