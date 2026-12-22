// Groups in the page against the engine's: the same edits of the same layers give the same order (tests/fixtures/group_tree.json).
import { describe, expect, it } from "vitest";
import type { Command, Doc, GroupLayer, Layer } from "../protocol";
import { applyLocal } from "../state/applyCmd";
import { cppn, doc } from "../testDocs";
import { mergedAway, showingArtwork, toMerge } from "./merge";
import { broken, groupsAround, mustIsolate, othersThan, shownBlend, unfolded } from "./tree";

const fs: { readFileSync(p: URL, enc: string): string } = await import(/* @vite-ignore */ "node:" + "fs");
type Row = [id: string, group: string, flags: string];
type Case = { layers: Row[]; cmd: any; after?: Row[]; refused?: true; taken?: string[]; gone?: string[] };
const cases = JSON.parse(fs.readFileSync(new URL("../../../tests/fixtures/group_tree.json", import.meta.url), "utf-8")) as Case[];

const made = ([id, group, flags]: Row): Layer =>
  ({ ...cppn(id), kind: flags[0] === "g" ? "group" : "pixels", ...(flags[0] === "g" ? { blend: "pass_through", folded: false } : { asset: id }), visible: flags.includes("v"), clip: flags.includes("c"), target: flags.includes("t"), ...(group && { group }) }) as unknown as Layer;
const row = (l: Layer): Row => [l.id, l.group ?? "", (l.kind === "group" ? "g" : "p") + (l.visible ? "v" : "") + (l.clip ? "c" : "") + (l.target ? "t" : "")];
const rows = (d: Doc) => d.layers.map(row);

describe("groups as the engine has them", () => {
  it("every edit of the order gives the engine's", () => {
    for (const c of cases.filter((each) => !each.cmd.op.startsWith("merge"))) {
      const before = doc(...c.layers.map(made));
      const after = applyLocal(before, c.cmd as Command);
      expect(broken(after.layers), JSON.stringify(c)).toBeNull();
      expect(rows(after), JSON.stringify(c)).toEqual(c.after ?? c.layers);
      if (c.refused) expect(after).toBe(before);
    }
  });
  it("a merge takes, and takes away, the same layers", () => {
    for (const c of cases.filter((each) => each.cmd.op.startsWith("merge"))) {
      const layers = c.layers.map(made);
      const visible = c.cmd.op === "merge_visible";
      const all = visible ? showingArtwork(layers) : toMerge(layers, c.cmd.ids);
      const taken = visible && all.length < 2 ? [] : all;
      expect(taken, JSON.stringify(c)).toEqual(c.taken ?? []);
      expect(mergedAway(layers, taken, visible).sort(), JSON.stringify(c)).toEqual(c.gone ?? []);
    }
  });
});

describe("reading the tree", () => {
  const g = (id: string, group = "", extra = {}): GroupLayer => ({ ...made([id, group, "gv"]), ...extra }) as GroupLayer;
  const p = (id: string, group = "", extra = {}): Layer => ({ ...made([id, group, "pv"]), ...extra }) as Layer;
  it("a layer cannot aim at, or read, the groups it is in", () => {
    const layers = [p("a", "in"), g("in", "out"), g("out"), p("b")];
    expect([groupsAround(layers, "a"), othersThan(layers, "a").map((l) => l.id), othersThan(layers, "b").map((l) => l.id)]).toEqual([["in", "out"], ["b"], ["a", "in", "out"]]);
  });
  it("what a folded group holds has no rows, however deep", () => {
    const layers = [p("a", "in"), g("in", "out"), g("out", "", { folded: true }), p("b")];
    expect(unfolded(layers).map((l) => l.id)).toEqual(["out", "b"]);
  });
  it("Pass through reads as Normal while effects or clipping need the group to be one picture", () => {
    const shown = (...layers: Layer[]) => [mustIsolate(layers, layers[1] as GroupLayer), shownBlend(layers, layers[1])];
    expect(shown(p("a", "g"), g("g"))).toEqual([false, "pass_through"]);
    expect(shown(p("a", "g"), g("g", "", { effects: [{ id: "e", kind: "blur", enabled: true, params: {} }] }))).toEqual([true, "normal"]);
    expect(shown(p("a", "g"), g("g", "", { effects: [{ id: "e", kind: "blur", enabled: true, params: {} }], effects_on: false }))).toEqual([false, "pass_through"]);
    expect(shown(p("a", "g"), g("g"), p("b", "", { clip: true }))).toEqual([true, "normal"]);
  });
});
