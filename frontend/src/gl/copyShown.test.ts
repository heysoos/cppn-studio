// The eyedropper's copy of what the canvas shows leaves the canvas's own drawing as it was: the next
// frame neither starts over nor stands still when it should not, and nothing is left on the card.
import { beforeEach, describe, expect, it } from "vitest";
import type { Doc, Frame } from "../protocol";
import { cppn, doc } from "../testDocs";
import { Compositor } from "./compositor";

let live: Set<object>;
let broken: number; // deleted twice, or used after it was deleted
let draws: number;
let bound: Record<string, unknown>;
let read: number[][];
let comp: Compositor;

function fakeGl(): any {
  const make = () => {
    const made = {};
    live.add(made);
    return made;
  };
  const drop = (x: object) => void (x && !live.delete(x) && broken++);
  const uses = (x: object | null) => void (x && !live.has(x) && broken++);
  const own: Record<string, unknown> = {
    FRAMEBUFFER_BINDING: "fbo",
    VIEWPORT: "viewport",
    CURRENT_PROGRAM: "program",
    ACTIVE_TEXTURE: "unit",
    createTexture: make,
    createFramebuffer: make,
    deleteTexture: drop,
    deleteFramebuffer: drop,
    bindTexture: (_: number, x: object | null) => uses(x),
    bindFramebuffer: (_: number, x: object | null) => (uses(x), (bound.fbo = x)),
    viewport: (...v: number[]) => (bound.viewport = v),
    useProgram: (p: object) => (bound.program = p),
    activeTexture: (u: number) => (bound.unit = u),
    getParameter: (what: string) => bound[what],
    readPixels: (...a: number[]) => read.push(a.slice(0, 4)),
    drawArrays: () => draws++,
    getError: () => 0,
  };
  return new Proxy(own, { get: (o, k: string) => (k in o ? o[k] : /^[A-Z]/.test(k) ? 1 : () => ({})) });
}

const region = { x0: -1.5, y0: -1, x1: 1.5, y1: 1, width: 3, height: 2 };
const frame = (layer: string): Frame => ({ header: { kind: "layer", layer, req: 1, key: `k${Math.random()}`, width: 3, height: 2, region, final: true, toLocal: [1, 0, 0, 1, 0, 0] }, pixels: new Uint8Array(24) }) as any;
const view = { cx: 0, cy: 0, zoom: 100, width: 300, height: 200, dpr: 1 };
const chrome = { well: [0, 0, 0], checkA: [0, 0, 0], checkB: [0, 0, 0] } as any;
const drawn = (d: Doc) => {
  draws = 0;
  comp.draw(d, view, chrome);
  return draws;
};
const layers = doc(cppn("a", { opacity: 0.5 }), cppn("b", { opacity: 0.5 }), cppn("c", { opacity: 0.5 }));
const edited = doc(layers.layers[0] as any, layers.layers[1] as any, cppn("c", { opacity: 0.6 }));
const kept = () => ["targets", "clipTargets", "readback", "last", "kept", "onScreen", "size", "window", "short", "overlay", "maskOnly"].map((k) => (comp as any)[k]);

beforeEach(() => {
  [live, broken, draws, read, bound] = [new Set(), 0, 0, [], { fbo: null, viewport: [0, 0, 300, 200], program: null, unit: 0 }];
  comp = new Compositor({ width: 300, height: 200, getContext: () => fakeGl() } as any);
  for (const id of ["a", "b", "c"]) comp.setLayerFrame(frame(id), layers);
  drawn(layers);
  drawn(edited);
  drawn(layers); // by now it keeps the composite under the layer being edited
});

describe("a copy of what the canvas shows", () => {
  it("leaves everything the next frame starts from, and the GL state, as they were", () => {
    comp.overlay = "a";
    const [before, state] = [kept(), { ...bound }];
    comp.copyShown(layers, view);
    kept().forEach((x, i) => expect(x).toBe(before[i]));
    expect(bound).toEqual(state);
    comp.overlay = null;
    expect(broken).toBe(0);
  });
  it("the next frame draws as little as it would have, changed or not", () => {
    const usual = drawn(edited);
    drawn(layers);
    const idle = drawn(layers);
    expect(usual).toBeLessThan(4); // three layers and the canvas: not all of them
    for (const other of [false, true]) {
      comp.copyShown(layers, view, other).free();
      expect(drawn(layers)).toBe(idle);
      expect(drawn(edited)).toBe(usual); // not stale, not in full
      expect(drawn(layers)).toBe(usual);
    }
    expect(broken).toBe(0);
  });
  it("is off the card once freed, and freeing it again does nothing", () => {
    const idle = live.size;
    const copy = comp.copyShown(layers, view);
    expect(live.size).toBe(idle + 2); // one texture and its framebuffer
    copy.free();
    copy.free();
    expect(live.size).toBe(idle);
    expect(broken).toBe(0);
  });
  it("reads one pixel, rows counted from the top, and draws nothing for it", () => {
    const copy = comp.copyShown(layers, view);
    draws = 0;
    copy.at(10.7, 0);
    copy.at(0, 199);
    copy.at(-1, 5); // beside it: nothing is read
    expect(read).toEqual([[10, 199, 1, 1], [0, 0, 1, 1]]);
    expect(draws).toBe(0);
    copy.free();
  });
});
