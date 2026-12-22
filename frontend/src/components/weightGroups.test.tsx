import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { NetworkSpec } from "../protocol";
import { withChanges } from "../weights/groups";
import { GroupDiagram, GroupList } from "./WeightGroups";

const net = { inputs: ["x", "y", "r"], image_inputs: [], widths: [128, 12, 4], activation: "tanh", output: "rgb", alpha: false, z_dim: 16, init: "classic", seed: 1 } as unknown as NetworkSpec;
const pick = { picked: "hidden" as const, lit: "biases" as const, changed: ["hidden" as const], onPick: () => {}, onLit: () => {}, onReset: () => {} };

describe("the Per group card", () => {
  const list = (n: NetworkSpec) => renderToStaticMarkup(<GroupList net={n} {...pick} />);
  const diagram = (n: NetworkSpec) => renderToStaticMarkup(<GroupDiagram net={n} width={280} {...pick} />);
  it("lists each group with its distribution and count", () => {
    const html = list({ ...net, init_groups: withChanges(net, { hidden: { dist: "sparse" } }) });
    expect([...html.matchAll(/pg-name">([^<]*)</g)].map((m) => m[1])).toEqual(["Inputs", "Latent", "Hidden", "Biases", "Readout"]);
    expect([...html.matchAll(/pg-dist">([^<]*)</g)].map((m) => m[1])).toEqual(["Uniform", "Uniform", "Sparse", "Uniform", "Normal"]);
    expect([...html.matchAll(/pg-count">([^<]*)</g)].map((m) => m[1])).toEqual(["384", "2,048", "1,584", "16", "12"]);
    expect(html.match(/pg-moved" data-on/g)).toHaveLength(1);
  });
  it("marks one selection in both views, and what is pointed at in either", () => {
    expect(list(net)).toMatch(/data-group="hidden" aria-pressed="true"/);
    expect(list(net)).toMatch(/data-group="biases" aria-pressed="false" data-near="true"/);
    const html = diagram(net);
    expect(html).toMatch(/class="pg-web"[^>]*data-group="hidden" data-on="true"/);
    expect(html).toMatch(/class="pg-biases" data-group="biases" data-near="true"/);
    expect(html).toContain("Hidden •");
  });
  it("leaves out what a network of one layer does not have", () => {
    for (const html of [list({ ...net, widths: [8] }), diagram({ ...net, widths: [8] })]) {
      expect(html).toContain("Readout");
      expect(html).not.toContain("Hidden");
    }
  });
});
