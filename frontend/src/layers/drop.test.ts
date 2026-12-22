// Where rows dragged in the Layers panel land.
import { expect, it } from "vitest";
import type { Layer } from "../protocol";
import { move } from "./tree";
import { cppn, doc } from "../testDocs";
import { landing, PULL_PX } from "./drop";

const p = (id: string, group = ""): Layer => ({ ...cppn(id), ...(group && { group }) }) as Layer;
const g = (id: string, group = "", folded = false): Layer => ({ ...p(id, group), kind: "group", blend: "pass_through", folded }) as unknown as Layer;
// from the top: t, out { in { b, a }, c }, z
const d = doc(p("z"), p("c", "out"), p("a", "in"), p("b", "in"), g("in", "out"), g("out"), p("t"));
const at = (ids: string[], over: string, y: number, pulled = 0) => landing(d, ids, over, y, pulled);

it("the middle of a group puts it in, on top", () => expect(at(["t"], "in", 0.5)).toMatchObject({ slot: { group: "in" }, lands: "in", into: "in" }));
it("between rows, the line's indent tells the group", () => {
  expect(at(["t"], "b", 0.2)).toMatchObject({ slot: { above: "b" }, lands: "in", line: { row: "b", side: "top", depth: 2 } });
  expect(at(["t"], "c", 0.2)).toMatchObject({ slot: { above: "c" }, lands: "out", line: { depth: 1 } });
  expect(at(["z"], "t", 0.2)).toMatchObject({ slot: { above: "t" }, lands: null, line: { depth: 0 } });
});
it("under an open group's row is its top; under a folded one's, below it", () => {
  expect(at(["t"], "out", 0.9)).toMatchObject({ slot: { group: "out" }, line: { side: "bottom", depth: 1 } });
  const folded = doc(p("a", "g"), g("g", "", true), p("t"));
  expect(landing(folded, ["t"], "g", 0.9, 0)).toMatchObject({ slot: { below: "g" }, lands: null, line: { depth: 0 } });
});
it("under a group's last layer it stays in it, and pulling left takes it out", () => {
  const lone = doc(p("z"), p("a", "in"), g("in", "out"), g("out"), p("t"));
  const got = [0, 1, 2, 3].map((n) => landing(lone, ["t"], "a", 0.9, n * PULL_PX)!);
  expect(got.map((l) => [l.lands, l.line!.depth])).toEqual([["in", 2], ["out", 1], [null, 0], [null, 0]]);
  expect(got.map((l) => move(lone, ["t"], l.slot).layers.map((x) => x.id).join(""))).toEqual(["ztainout", "ztainout", "ztainout", "ztainout"]);
});
it("nowhere when that is where it is, or in itself", () => {
  expect([at(["t"], "t", 0.2), at(["out"], "a", 0.2), at(["b"], "in", 0.9), at(["t", "out"], "out", 0.5)]).toEqual([null, null, null, null]);
});
