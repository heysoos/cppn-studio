// A new copy of a layer is drawn from its source's textures until the engine sends its own: none is
// deleted while a layer still uses it, and none is left behind.
import { beforeEach, describe, expect, it } from "vitest";
import type { Doc, Frame } from "../protocol";
import { cppn, doc } from "../testDocs";
import { Compositor } from "./compositor";

let live: Set<object>;
let broken: number; // deleted twice, or bound after it was deleted
let comp: Compositor;
let idle: number;

function fakeGl(): any {
  const own: Record<string, unknown> = {
    createTexture: () => {
      const tex = { tex: true };
      live.add(tex);
      return tex;
    },
    deleteTexture: (tex: object) => {
      if (tex && !live.delete(tex)) broken++;
    },
    bindTexture: (_: number, tex: object | null) => {
      if (tex && !live.has(tex)) broken++;
    },
    getError: () => 0,
  };
  return new Proxy(own, { get: (o, k: string) => (k in o ? o[k] : /^[A-Z]/.test(k) ? 1 : () => ({})) });
}

const mask = { asset: "m", channel: "luma", invert: false, linked: true, transform: { tx: 0, ty: 0, rotation: 0, scale_x: 1, scale_y: 1 } } as any;
const region = { x0: -1.5, y0: -1, x1: 1.5, y1: 1, width: 3, height: 2 };
const frame = (layer: string, kind = "layer"): Frame => ({ header: { kind, layer, req: 1, key: `k${Math.random()}`, width: 3, height: 2, region, final: true, toLocal: [1, 0, 0, 1, 0, 0] }, pixels: new Uint8Array(24) }) as any;
const draw = (d: Doc) => comp.draw(d, { cx: 0, cy: 0, zoom: 100, width: 300, height: 200, dpr: 1 }, { well: [0, 0, 0], checkA: [0, 0, 0], checkB: [0, 0, 0] });
const one = doc(cppn("a", { mask }));
const two = doc(cppn("a", { mask }), cppn("b", { mask }));

beforeEach(() => {
  live = new Set();
  broken = 0;
  comp = new Compositor({ width: 300, height: 200, getContext: () => fakeGl() } as any);
  draw(one);
  idle = live.size;
  comp.setLayerFrame(frame("a"), one);
  comp.setMaskFrame(frame("a", "mask"), one);
  draw(one);
  comp.copyPictures("a", "b");
  draw(two);
});

describe("an opaque layer over another", () => {
  const under = () => comp["last"]!.groups.length; // the groups the last frame was made of
  it("hides what is under it only while its picture fills the view", () => {
    const at = (tx: number) => doc(cppn("a"), cppn("b", { transform: { tx, ty: 0, rotation: 0, scale_x: 1, scale_y: 1 } }));
    draw(at(0));
    expect(under()).toBe(1);
    draw(at(0.1)); // dragged aside: its picture leaves a gap
    expect(under()).toBe(2);
    draw(at(0));
    expect(under()).toBe(1);
  });
});

const end = (left: number) => {
  expect(broken).toBe(0);
  expect(live.size - idle).toBe(left);
};

describe("a copy's pictures", () => {
  it("are its source's, with the mask, at no cost in memory", () => {
    expect(comp.shown("b")).toEqual(comp.shown("a"));
    expect(comp.cached().masks.get("b")).toEqual(comp.cached().masks.get("a"));
    end(2);
  });
  it("outlive the source, and go with the last layer to use them", () => {
    const b = doc(cppn("b", { mask }));
    comp.prune(b);
    draw(b);
    end(2);
    comp.prune(doc());
    end(0);
  });
  it("stay with the source when the copy goes (deleted, or undone in mid-drag)", () => {
    comp.prune(one);
    draw(one);
    end(2);
  });
  it.each(["a", "b"])("are replaced for %s alone when its own arrive", (id) => {
    const other = comp.shown(id === "a" ? "b" : "a");
    comp.setLayerFrame(frame(id), two);
    comp.setMaskFrame(frame(id, "mask"), two);
    draw(two);
    expect(comp.shown(id === "a" ? "b" : "a")).toEqual(other);
    expect(comp.shown(id)).not.toEqual(other);
    end(4);
    comp.prune(doc());
    end(0);
  });
});
