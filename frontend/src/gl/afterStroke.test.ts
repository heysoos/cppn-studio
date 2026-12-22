// What the canvas draws from between a stroke and the engine's picture of it: the stroke is on the
// layer's raster, so it moves, copies, is picked and is undone with the layer. No GPU: a stand-in
// context notes what is drawn from which texture, and how it is looked up.
import { beforeEach, describe, expect, it } from "vitest";
import type { Doc, Frame, Layer, Transform } from "../protocol";
import { cppn, doc, T0 } from "../testDocs";
import { localAffine, regionUv, compose } from "./affine";
import { Compositor, type Mark } from "./compositor";

let live: Set<object>;
let broken: number;
let bound: Record<number, object>;
let unit: number;
let sent: Record<string, any>;
let drawn: { tex: object; uv: number[]; hasMask: number; maskUv: number[]; mask: object }[]; // the layers drawn, in order

function fakeGl(): any {
  let program: any = null;
  const own: Record<string, unknown> = {
    createTexture: () => {
      const tex = {};
      live.add(tex);
      return tex;
    },
    deleteTexture: (tex: object) => void (live.delete(tex) || broken++),
    activeTexture: (u: number) => (unit = u),
    bindTexture: (_: number, tex: object) => {
      if (tex && !live.has(tex)) broken++;
      bound[unit] = tex;
    },
    createProgram: () => ({}),
    createShader: () => ({}),
    shaderSource: (s: any, src: string) => (s.src = src),
    attachShader: (p: any, s: any) => (p.src = (p.src ?? "") + s.src),
    useProgram: (p: any) => (program = p),
    getUniformLocation: (_: unknown, name: string) => name,
    uniform1i: (l: string, v: number) => (sent[l] = v),
    uniformMatrix3fv: (l: string, _: boolean, v: number[]) => (sent[l] = [...v]),
    drawArrays: () => program.src.includes("uBackdrop") && drawn.push({ tex: bound[1], uv: sent.uLayerUv, hasMask: sent.uHasMask, maskUv: sent.uMaskUv, mask: bound[2] }),
    getError: () => 0,
  };
  return new Proxy(own, { get: (o, k: string) => (k in o ? o[k] : /^TEXTURE\d$/.test(k) ? Number(k.slice(7)) : /^[A-Z]/.test(k) ? 1 : () => ({})) });
}

const view = { cx: 0, cy: 0, zoom: 100, width: 300, height: 200, dpr: 1 };
const region = { x0: -1.5, y0: -1, x1: 1.5, y1: 1, width: 300, height: 200 };
const chrome = { well: [0, 0, 0], checkA: [0, 0, 0], checkB: [0, 0, 0] } as any;
const T = (t: Partial<Transform>): Transform => ({ ...T0, ...t });
const pixels = (asset: string, more: Partial<Layer> = {}): Layer => ({ ...cppn("p", more as any), kind: "pixels", asset }) as unknown as Layer;
const one = (layer: Layer): Doc => doc(layer as any);
const frame = (key: string, asset: string, t: Transform = T0, kind = "layer"): Frame =>
  ({ header: { kind, layer: "p", req: 1, key, width: 300, height: 200, region, final: true, toLocal: localAffine(t), asset }, pixels: new Uint8Array(4) }) as any;
const stroke = (): Mark => ({ mode: 2, opacity: 1, value: 1, colour: [1, 0, 0], cover: {} as any, window: { cx: 0, cy: 0, halfX: 1.5, halfY: 1 } });
/** Where a raster drawn over `region` under `was` is looked up with the layer placed as `now`. */
const at = (was: Transform, now: Transform) => {
  const place = (t: Transform) => compose(regionUv(region), [1, 0, 0, 1, was.tx - t.tx, was.ty - t.ty]);
  return place(now).map((v) => +v.toFixed(5));
};
const uvOf = (m: number[]) => [m[0], m[1], m[3], m[4], m[6], m[7]].map((v) => +v.toFixed(5));

let comp: Compositor;
const show = (d: Doc) => {
  drawn = [];
  (comp as any).last = null; // draw it all, whatever the last frame was
  comp.draw(d, view, chrome);
  return drawn[drawn.length - 1];
};

beforeEach(() => {
  [live, broken, bound, unit, sent, drawn] = [new Set(), 0, {}, 0, {}, []];
  comp = new Compositor({ width: 300, height: 200, getContext: () => fakeGl() } as any);
});

describe("a layer moved after a stroke, before the engine's picture", () => {
  const a = pixels("a");
  it("moves, though the stroke has given it a new image", () => {
    comp.setLayerFrame(frame("k0", "a"), one(a));
    comp.follow?.(one(a), one(pixels("b"))); // the engine's answer to the stroke
    const moved = pixels("b", { transform: T({ tx: 0.3 }) });
    comp.follow?.(one(pixels("b")), one(moved));
    expect(uvOf(show(one(moved)).uv)).toEqual(at(T0, T({ tx: 0.3 })));
  });

  it("has the stroke on it, also when picked and copied, with one raster for both", () => {
    comp.setLayerFrame(frame("k0", "a"), one(a));
    const before = show(one(a)).tex;
    comp.mark("layer", "p", one(a), view, 1, "k0", stroke);
    const after = show(one(a)).tex;
    expect(after).not.toBe(before);
    drawn = [];
    comp.readComposite(one(a), region);
    expect(drawn[0].tex).toBe(after);
    comp.copyPictures("p", "q");
    expect(show(doc(a as any, { ...a, id: "q" } as any)).tex).toBe(after);
    expect(broken).toBe(0);
  });

  it("goes back to the picture without the stroke when it is undone, and leaves nothing on the card", () => {
    comp.setLayerFrame(frame("k0", "a"), one(a));
    const before = show(one(a)).tex;
    const idle = live.size;
    comp.mark("layer", "p", one(a), view, 1, "k0", stroke);
    comp.mark("layer", "p", one(a), view, 2, undefined, stroke);
    comp.answer(1, { p: "k1" }, {}); // the second is still to be answered
    expect(show(one(a)).tex).not.toBe(before);
    comp.answer(4, { p: "k0" }, {}); // both undone
    expect(show(one(a)).tex).toBe(before);
    expect(comp.cached().layers.get("p")?.key).toBe("k0"); // nothing to ask for
    expect([live.size, broken]).toEqual([idle, 0]);
  });

  it("frees what it held once the engine's picture is here", () => {
    comp.setLayerFrame(frame("k0", "a"), one(a));
    show(one(a));
    const idle = live.size;
    comp.mark("layer", "p", one(a), view, 1, "k0", stroke);
    comp.mark("layer", "p", one(a), view, 2, undefined, stroke);
    comp.setLayerFrame(frame("k2", "b"), one(pixels("b")));
    expect(comp.ahead("layer", "p")).toBeUndefined();
    expect([live.size, broken]).toEqual([idle, 0]);
  });
});

describe("a stroke begun after the layer was turned or moved", () => {
  it("has a raster that reaches all of the canvas in view to go on", () => {
    comp.setLayerFrame(frame("k0", "a"), one(pixels("a")));
    const moved = pixels("a", { transform: T({ tx: 0.8 }) });
    expect(uvOf(show(one(moved)).uv)).toEqual(at(T0, T({ tx: 0.8 }))); // the old picture, cut off at its edge
    comp.prepare("p", one(moved), view);
    expect(uvOf(show(one(moved)).uv)).toEqual(at(T0, T0)); // laid out anew over the view
    expect(comp.cached().layers.has("p")).toBe(false); // the engine's own is still wanted
  });
  it("starts clear on a layer with no picture yet", () => {
    comp.prepare("p", one(pixels("")), view);
    expect(show(one(pixels(""))).tex).toBeDefined();
  });
  it("leaves a picture that serves as it is", () => {
    comp.setLayerFrame(frame("k0", "a"), one(pixels("a")));
    const before = show(one(pixels("a"))).tex;
    comp.prepare("p", one(pixels("a")), view);
    expect(show(one(pixels("a"))).tex).toBe(before);
  });
});

describe("zooming out while a stroke made close up is waiting", () => {
  const close = { ...view, zoom: 400 };
  const nearer = { x0: -0.5, y0: -0.3, x1: 0.5, y1: 0.3, width: 400, height: 240 };
  const at = (f: Frame, r: typeof nearer): Frame => ({ ...f, header: { ...f.header, region: r, width: r.width, height: r.height } }) as any;
  const net = cppn("p", { mask: { asset: "a", transform: T0, invert: false, linked: true, channel: "luma" } as any });
  const held = (kind: "layer" | "mask") => (kind === "mask" ? (comp as any).masks : (comp as any).layers).get("p");
  describe.each(["layer", "mask"] as const)("(%s)", (kind) => {
    const d = kind === "mask" ? one(net) : one(pixels("a"));
    const put = (f: Frame) => (kind === "mask" ? comp.setMaskFrame(f, d) : comp.setLayerFrame(f, d));
    const keys = (k: string): [Record<string, string>, Record<string, string>] => [{ p: k }, { p: k }];
    const paint = (seq: number, key?: string) => comp.mark(kind, "p", d, close, seq, key, stroke);
    beforeEach(() => {
      if (kind === "mask") comp.setLayerFrame(frame("n", undefined as any), d);
      put(frame("k0", "a", T0, kind));
      put(at(frame("k0", "a", T0, kind), nearer)); // zoomed in: the whole picture is set aside
    });
    it("shows the whole picture with every stroke, before and after the engine answers", () => {
      paint(1, "k0");
      paint(2);
      expect(comp.settle(d, close, ...keys("k0"))).toBe(false); // close up nothing serves better
      expect(held(kind).region).toBe(nearer);
      expect(comp.settle(d, view, ...keys("k0"))).toBe(true);
      expect([held(kind).region, held(kind).seq]).toEqual([region, 2]);
      expect(comp.cached()[kind === "mask" ? "masks" : "layers"].has("p")).toBe(false); // the engine's is still wanted
      comp.answer(2, ...keys("k2"));
      expect(comp.settle(d, view, ...keys("k2"))).toBe(false);
      comp.answer(3, ...keys("k0")); // both undone
      expect([held(kind).region, held(kind).seq, held(kind).final]).toEqual([region, undefined, true]);
      expect(broken).toBe(0);
    });
    it("does so too once the engine has answered, its picture still to come", () => {
      paint(1, "k0");
      comp.answer(1, ...keys("k1"));
      expect(comp.settle(d, view, ...keys("k1"))).toBe(true);
      expect([held(kind).region, held(kind).seq]).toEqual([region, 1]);
    });
    it("never shows a whole picture that lacks a stroke the close-up has", () => {
      const wholes = kind === "mask" ? (comp as any).wholeMasks : (comp as any).wholeLayers;
      const without = wholes.get("p");
      paint(1, "k0");
      wholes.set("p", without);
      expect(comp.settle(d, view, ...keys("k0"))).toBe(false);
      expect(held(kind).seq).toBe(1);
      expect(wholes.has("p")).toBe(false);
    });
  });
});

describe("a first stroke on a mask", () => {
  const net = cppn("p");
  const masked = (t: Transform) => cppn("p", { transform: t, mask: { asset: "m", transform: T0, invert: false, linked: true, channel: "luma" } as any });
  const hide = (): Mark => ({ ...stroke(), mode: 1, value: 0 });
  it("shows before the document has the mask, and goes with its layer after", () => {
    comp.setLayerFrame(frame("k0", undefined as any), one(net));
    comp.mark("mask", "p", one(net), view, 1, null, hide);
    comp.prune(one(net));
    const first = show(one(net));
    expect(first.hasMask).toBe(1);
    const moved = cppn("p", { transform: T({ tx: 0.3 }) });
    comp.follow(one(net), one(moved));
    expect(uvOf(show(one(moved)).maskUv)).toEqual(at(T0, T({ tx: 0.3 })));
    comp.follow(one(moved), one(masked(T({ tx: 0.3 }))));
    comp.answer(2, { p: "k1" }, { p: "m1" });
    const then = show(one(masked(T({ tx: 0.3 }))));
    expect(then.mask).toBe(first.mask);
    expect(uvOf(then.maskUv)).toEqual(at(T0, T({ tx: 0.3 })));
  });
  it("goes when it is undone", () => {
    comp.setLayerFrame(frame("k0", undefined as any), one(net));
    comp.mark("mask", "p", one(net), view, 1, null, hide);
    comp.answer(2, { p: "k0" }, { p: null });
    expect(show(one(net)).hasMask).toBe(0);
  });
});
