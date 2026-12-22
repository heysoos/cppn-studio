// What the canvas draws, in order, and how far around the view it reads (the twin of the engine's _Stack).
import { expect, it } from "vitest";
import type { Doc, Layer } from "../protocol";
import { shownDoc } from "../targetView";
import { cppn, doc } from "../testDocs";
import { reachesOf, unitsOf, type Node, type Unit } from "./stack";
import { putBack, placeHeld, takeHold } from "./placing";
import { applyLocal } from "../state/applyCmd";

const p = (id: string, group = "", extra = {}): Layer => ({ ...cppn(id), ...(group && { group }), ...extra }) as Layer;
const g = (id: string, group = "", extra = {}): Layer => ({ ...p(id, group), kind: "group", blend: "pass_through", folded: false, ...extra }) as unknown as Layer;
const say = (units: Unit[]): string => units.map((u) => [node(u.base) + (u.draws ? "" : "-"), ...u.clipped.map((c) => `^${node(c)}`), ...(u.shape ? [`~${node(u.shape)}`] : [])].join("")).join(" ");
const node = (n: Node): string => (n.how === "layer" ? n.layer.id : `${n.layer.id}${n.how === "mixed" ? "%" : ""}(${say(n.kids)})`);
const drawn = (d: Doc) => say(unitsOf(d));

it("a document without groups is its layers", () => expect(drawn(doc(p("a"), p("b", "", { clip: true }), p("c")))).toBe("a^b c"));
it("a Pass through group at full opacity is not there", () => expect(drawn(doc(p("a", "in"), g("in", "g"), p("b", "g"), g("g")))).toBe("a b"));
it("with an opacity or a mask it is mixed, on a mode it is one picture", () => {
  expect(drawn(doc(p("a", "g"), g("g", "", { opacity: 0.5 })))).toBe("g%(a)");
  expect(drawn(doc(p("a", "g"), g("g", "", { mask: {} })))).toBe("g%(a)");
  expect(drawn(doc(p("a", "g"), g("g", "", { blend: "normal" })))).toBe("g(a)");
  expect(drawn(doc(p("a", "g"), g("g"), p("b", "", { clip: true })))).toBe("g(a)^b");
});
it("a clip flag on the bottom of a group means nothing", () => expect(drawn(doc(p("z"), p("a", "g", { clip: true }), p("b", "g"), g("g")))).toBe("z a b"));
it("targets leave the picture, with what is clipped to them, and all a marked group holds", () => {
  const d = doc(p("a", "g"), p("t", "g", { target: true }), p("c", "g", { clip: true }), g("g", "", { blend: "multiply" }), p("m", "h"), g("h", "", { target: true }));
  expect(drawn(shownDoc(d, "picture"))).toBe("g(a)");
  expect(drawn(shownDoc(d, "target"))).toBe("g(t^c) m");
});
it("no work is done twice for the same layers", () => {
  const d = doc(p("a"));
  expect(unitsOf(d)).toBe(unitsOf({ ...d }));
});
it("what a group with effects holds is asked for as far around the view as they read", () => {
  const catalogue = { blur: { params: [{ name: "radius", kind: "number", default: 0.1 }], reach: { terms: [{ param: "radius", k: 1 }] } } } as any;
  const layers = [p("a", "g"), g("g", "", { effects: [{ id: "e", kind: "blur", enabled: true, params: { radius: 0.1 } }] }), p("b")];
  const { layer, mask } = reachesOf(layers, catalogue);
  expect([layer.a === layer.g, mask.a === layer.g, mask.g, layer.b, mask.b]).toEqual([true, true, 0, 0, 0]);
});
it("moving a group moves all in it, its linked mask and what its effects follow, in one edit; and back", () => {
  const mask = { asset: "m", layer: "", linked: true, invert: false, transform: { ...cppn("x").transform } };
  const d = doc(p("a", "in"), g("in", "g", { mask }), p("b", "g"), g("g"), p("z"));
  const held = takeHold(d, ["g", "a"]);
  const cmds = placeHeld(held, { kind: "move", dx: 0.5, dy: 0 });
  expect([cmds.length, (cmds[0] as any).ids]).toEqual([1, ["g"]]);
  const after = cmds.reduce(applyLocal, d);
  expect(after.layers.map((l) => l.transform.tx)).toEqual([0.5, 0.5, 0.5, 0.5, 0]);
  expect(after.layers[1].mask!.transform.tx).toBe(0.5);
  expect(putBack(held).reduce(applyLocal, after).layers).toEqual(d.layers);
  expect(placeHeld(takeHold(d, ["z"]), { kind: "move", dx: 1, dy: 0 })[0].op).toBe("set_layer"); // without groups as ever
});
