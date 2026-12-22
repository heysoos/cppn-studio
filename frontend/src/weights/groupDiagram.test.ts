import { describe, expect, it } from "vitest";
import { DIAGRAM_H, dotsFor, groupDiagram } from "./groupDiagram";

const net = { inputs: 3, latent: 16, widths: [128, 12, 4], outputs: 3 };
const WIDTHS = [[8], [16, 3], [128, 12, 4], [512, 128, 64, 32, 16, 16, 3], new Array(32).fill(4096)];

describe("the groups' diagram", () => {
  it("shows a few neurons one by one and at most 12 for a wide layer", () => {
    expect([1, 3, 5, 12, 128, 4096].map(dotsFor)).toEqual([1, 3, 5, 8, 12, 12]);
  });
  it("draws one web per group of weights, however many layers", () => {
    expect(groupDiagram(net, 280).webs.map((w) => w.group)).toEqual(["inputs", "latent", "hidden", "readout"]);
    const one = groupDiagram({ ...net, widths: [8] }, 280);
    expect(one.webs.map((w) => w.group)).toEqual(["inputs", "latent", "readout"]);
    expect([...one.labels, ...one.hits].some((l) => l.group === "hidden" || l.group === "biases")).toBe(false);
  });
  it("leaves out the middle of a deep network", () => {
    const deep = groupDiagram({ ...net, widths: new Array(32).fill(16) }, 280);
    expect(deep.hidden).toHaveLength(6);
    expect(deep.gap).not.toBeNull();
    expect(groupDiagram(net, 280).gap).toBeNull();
  });
  it("stays inside its box, columns in order and apart, at the narrowest panel and with any shape", () => {
    for (const widths of WIDTHS)
      for (const w of [200, 280, 420])
        for (const latent of [1, 256]) {
          const d = groupDiagram({ inputs: 256, latent, widths, outputs: 4 }, w);
          const cols = [d.inputs, ...d.hidden, d.out];
          cols.forEach((c, i) => i && expect(c.x - cols[i - 1].x).toBeGreaterThan(12));
          for (const c of [...cols, d.latent]) for (const y of c.ys) expect(y > 10 && y < d.boxY).toBe(true);
          expect(d.out.x).toBeLessThan(w);
          expect(d.inputs.ys.at(-1)!).toBeLessThan(d.latent.ys[0] - 8);
          for (const h of d.hits) expect(h.x >= 0 && h.x + h.w <= w + 30 && h.y + h.h <= DIAGRAM_H).toBe(true);
          expect(d.webs.reduce((n, x) => n + x.d.length, 0)).toBeLessThan(40_000); // quick to draw
        }
  });
});
