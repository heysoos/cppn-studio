import { describe, expect, it } from "vitest";
import { fitView, hidesBelow, isFresh, keepWhole, passServes, plan, RequestLedger, showWhole, viewAfterResize, visibleCanvas, wantedRegion, type View } from "../render/scheduler";
import { applyLocal } from "../state/applyCmd";
import { T0, cppn, doc } from "../testDocs";
import type { CPPNLayer } from "../protocol";

describe("render scheduling", () => {
  const d = doc(cppn("a"), cppn("b"));
  const view: View = { cx: 0, cy: 0, zoom: 200, width: 800, height: 600, dpr: 1 };
  const keys = { a: "ka", b: "kb" };
  const noMasks = { a: null, b: null };
  const full = () => ({ key: "", region: wantedRegion(d, view)! });

  it("asks for the visible canvas, padded and clipped, at screen resolution", () => {
    // 800 x 600 at 200 px per unit shows x in [-2, 2], y in [-1.5, 1.5]: the whole 3 x 2 canvas.
    expect(visibleCanvas(d, view)).toEqual({ x0: -1.5, y0: -1, x1: 1.5, y1: 1 });
    expect(wantedRegion(d, view)).toEqual({ x0: -1.5, y0: -1, x1: 1.5, y1: 1, width: 600, height: 400 });
    const zoomed = wantedRegion(d, { ...view, zoom: 2000 })!; // sees x in [-0.2, 0.2], y in [-0.15, 0.15]
    expect(zoomed.x0).toBeCloseTo(-0.2 - 0.4 * 0.12, 9);
    expect(zoomed.width).toBe(Math.round((zoomed.x1 - zoomed.x0) * 2000));
    expect(wantedRegion(d, { ...view, cx: 50 })).toBeNull();
  });

  it("caps the raster size", () => {
    const big = wantedRegion(d, { ...view, zoom: 4000, width: 12000, height: 8000 })!;
    expect(Math.max(big.width, big.height)).toBe(4096);
  });

  it("requests every visible layer when nothing is cached, and nothing when all are fresh", () => {
    const empty = { doc: d, renderKeys: keys, maskKeys: noMasks, layers: new Map(), masks: new Map(), view };
    expect(plan(empty)).toEqual({ layers: ["b", "a"], masks: [] }); // the top first: it decides most of what shows
    const layers = new Map([
      ["a", { ...full(), key: "ka" }],
      ["b", { ...full(), key: "kb" }],
    ]);
    expect(plan({ ...empty, layers })).toEqual({ layers: [], masks: [] });
  });

  it("re-renders only the layer whose key changed, and never for compositor-only edits", () => {
    const layers = new Map([
      ["a", { ...full(), key: "ka" }],
      ["b", { ...full(), key: "kb" }],
    ]);
    const base = { doc: d, renderKeys: keys, maskKeys: noMasks, layers, masks: new Map(), view };
    expect(plan({ ...base, renderKeys: { a: "ka2", b: "kb" } }).layers).toEqual(["a"]);
    const faded = applyLocal(d, { op: "set_layer", id: "a", props: { opacity: 0.2, blend: "screen" } });
    expect(plan({ ...base, doc: faded })).toEqual({ layers: [], masks: [] });
  });

  it("skips hidden layers and picks them up when shown", () => {
    const hidden = applyLocal(d, { op: "set_layer", id: "a", props: { visible: false } });
    const base = { doc: hidden, renderKeys: keys, maskKeys: noMasks, layers: new Map(), masks: new Map(), view };
    expect(plan(base).layers).toEqual(["b"]);
    expect(plan({ ...base, doc: d }).layers).toEqual(["b", "a"]);
  });

  it("keeps a raster through a small pan or zoom-out but replaces it when zooming in past its resolution", () => {
    const cached = { ...full(), key: "ka" };
    expect(isFresh(cached, "ka", d, { ...view, cx: 0.3 })).toBe(true);
    expect(isFresh(cached, "ka", d, { ...view, zoom: 100 })).toBe(true);
    expect(isFresh(cached, "ka", d, { ...view, zoom: 240 })).toBe(true); // within 0.8 of the needed density
    expect(isFresh(cached, "ka", d, { ...view, zoom: 400 })).toBe(false);
    const zoomedIn = { key: "ka", region: wantedRegion(d, { ...view, zoom: 2000 })! };
    expect(isFresh(zoomedIn, "ka", d, { ...view, zoom: 2000, cx: 0.02 })).toBe(true); // inside the padding
    expect(isFresh(zoomedIn, "ka", d, { ...view, zoom: 2000, cx: 0.3 })).toBe(false);
  });

  it("tracks mask rasters by their own key", () => {
    const mask = { asset: "m", transform: { ...T0 }, invert: false, linked: false, channel: "alpha" as const };
    const masked = doc(cppn("a", { mask }), cppn("b"));
    const layers = new Map([
      ["a", { ...full(), key: "ka" }],
      ["b", { ...full(), key: "kb" }],
    ]);
    const base = { doc: masked, renderKeys: keys, maskKeys: { a: "ma", b: null }, layers, masks: new Map(), view };
    expect(plan(base)).toEqual({ layers: [], masks: ["a"] });
    expect(plan({ ...base, masks: new Map([["a", { ...full(), key: "ma" }]]) })).toEqual({ layers: [], masks: [] });
  });

  it("fits the canvas in the view", () => {
    expect(fitView(d, 800, 600, 50)).toEqual({ cx: 0, cy: 0, zoom: Math.min(700 / 3, 500 / 2) });
  });
});

describe("render requests in flight", () => {
  it("asks once for the same picture of the same region", () => {
    const ledger = new RequestLedger();
    expect(ledger.want("layer:a", "k1", "r1")).toBe(1);
    expect(ledger.want("layer:a", "k1", "r1")).toBeNull();
    expect(ledger.want("layer:a", "k2", "r1")).toBe(2);
    expect(ledger.want("layer:b", "k1", "r1")).toBe(3);
  });

  it("accepts frames only from the newest request for a layer", () => {
    const ledger = new RequestLedger();
    const old = ledger.want("layer:a", "k1", "r1")!;
    const newer = ledger.want("layer:a", "k1", "r2")!;
    expect(ledger.accepts("layer:a", old, false)).toBe(false);
    expect(ledger.accepts("layer:a", newer, false)).toBe(true);
    expect(ledger.accepts("layer:a", newer, true)).toBe(true);
  });

  it("asks again once the finished picture is no longer cached", () => {
    const ledger = new RequestLedger();
    const req = ledger.want("layer:a", "k1", "r1")!;
    ledger.accepts("layer:a", req, true);
    expect(ledger.want("layer:a", "k1", "r1")).toBe(2);
  });

  it("forgets layers that left the document, so reopening a project renders them again", () => {
    const ledger = new RequestLedger();
    ledger.want("layer:a", "k1", "r1");
    ledger.want("mask:a", "m1", "r1");
    ledger.want("layer:b", "k1", "r1");
    ledger.keep(new Set(["b"]));
    expect(ledger.want("layer:a", "k1", "r1")).toBe(4);
    expect(ledger.want("mask:a", "m1", "r1")).toBe(5);
    expect(ledger.want("layer:b", "k1", "r1")).toBeNull();
  });

  it("a request that will never be answered can be asked for again", () => {
    const ledger = new RequestLedger();
    const req = ledger.want("mask:a", "m1", "r1")!;
    ledger.settle("mask:a", req + 1); // an answer to some other request changes nothing
    expect(ledger.want("mask:a", "m1", "r1")).toBeNull();
    ledger.settle("mask:a", req);
    expect(ledger.want("mask:a", "m1", "r1")).toBe(req + 1);
    ledger.clear(); // the connection dropped: nothing sent before will be answered
    expect(ledger.want("mask:a", "m1", "r1")).toBe(req + 2);
  });
});

describe("the picture of the whole canvas kept for zooming back out", () => {
  const d = doc(cppn("a"));
  const fit: View = { cx: 0, cy: 0, zoom: 200, width: 800, height: 600, dpr: 1 }; // shows the whole 3 x 2 canvas
  const close: View = { ...fit, zoom: 2000 };
  const whole = { key: "k", region: wantedRegion(d, fit)! };
  const detail = { key: "k", region: wantedRegion(d, close)! };

  it("is kept when a close-up replaces it, and not when another whole picture does", () => {
    expect(keepWhole({ ...whole, final: true }, detail.region, d)).toBe(true);
    expect(keepWhole({ ...whole, final: true }, whole.region, d)).toBe(false);
    expect(keepWhole({ ...detail, final: true }, wantedRegion(d, { ...close, cx: 0.5 })!, d)).toBe(false); // a close-up is not the whole canvas
    expect(keepWhole({ ...whole, final: false }, detail.region, d)).toBe(false); // a rough first pass is not worth keeping
    expect(keepWhole(undefined, detail.region, d)).toBe(false);
  });

  it("is shown again when the view goes back out, so nothing has to be rendered", () => {
    expect(showWhole(detail, whole, "k", d, fit)).toBe(true);
    const layers = new Map([["a", whole]]); // what the compositor reports once it has swapped it in
    expect(plan({ doc: d, renderKeys: { a: "k" }, maskKeys: { a: null }, layers, masks: new Map(), view: fit })).toEqual({ layers: [], masks: [] });
  });

  it("is left alone while the close-up covers what is on screen", () => {
    expect(showWhole(detail, whole, "k", d, close)).toBe(false);
    expect(showWhole(detail, whole, "k", d, { ...close, zoom: 4000 })).toBe(false); // zooming further in
  });

  it("is never shown once the layer has changed", () => {
    expect(showWhole({ ...detail, key: "k2" }, whole, "k2", d, fit)).toBe(false);
    expect(showWhole(detail, undefined, "k", d, fit)).toBe(false);
  });

  it("stands in, though too coarse, when the close-up covers little of what is on screen", () => {
    const between: View = { ...fit, zoom: 400 }; // sees x in [-1, 1], y in [-0.75, 0.75]: far more than the close-up holds
    expect(isFresh(whole, "k", d, between)).toBe(false); // a sharper one is still asked for
    expect(showWhole(detail, whole, "k", d, between)).toBe(true);
  });

  it("does not replace a sharp close-up that still covers most of the screen", () => {
    const nudged: View = { ...close, cx: 0.06 }; // a small pan past the close-up's edge
    expect(showWhole(detail, whole, "k", d, nudged)).toBe(false);
  });
});

describe("wasted renders", () => {
  const view: View = { cx: 0, cy: 0, zoom: 200, width: 800, height: 600, dpr: 1 };
  const keys = { a: "ka", b: "kb", c: "kc" };
  const none = { a: null, b: null, c: null };
  const ask = (d: ReturnType<typeof doc>, extra = {}) => plan({ doc: d, drawn: d, renderKeys: keys, maskKeys: none, layers: new Map(), masks: new Map(), view, ...extra });
  const see = (top: Partial<CPPNLayer>) => ask(doc(cppn("a"), cppn("b"), cppn("c", top))).layers;

  it("does not ask for layers hidden under an opaque layer that is drawn as it is", () => {
    expect(see({})).toEqual(["c"]);
    expect(hidesBelow(cppn("c"))).toBe(true);
  });

  it("asks for them when the layer on top lets anything through (down to the next one that hides all below)", () => {
    expect(see({ opacity: 0.99 })).toEqual(["c", "b"]);
    expect(see({ blend: "multiply" })).toEqual(["c", "b"]);
    expect(see({ mask: { asset: "m", transform: { ...T0 }, invert: false, linked: true, channel: "luma" } })).toEqual(["c", "b"]);
    expect(see({ clip: true })).toEqual(["c", "b"]);
    expect(see({ target: true })).toEqual(["c", "b"]);
    expect(see({ net: { ...cppn("c").net, alpha: true } })).toEqual(["c", "b"]);
    expect(see({ effects: [{ id: "e", kind: "blur", enabled: true, params: {} }] })).toEqual(["c", "b"]);
    expect(see({ visible: false })).toEqual(["b"]); // and then the next one down decides
  });

  it("counts a switched-off effect as no effect", () => {
    expect(see({ effects: [{ id: "e", kind: "blur", enabled: false, params: {} }] })).toEqual(["c"]);
    expect(see({ effects: [{ id: "e", kind: "blur", enabled: true, params: {} }], effects_on: false })).toEqual(["c"]);
  });

  it("only hides by what the canvas draws: none of it while one layer's mask is shown alone", () => {
    const d = doc(cppn("a"), cppn("b"), cppn("c"));
    expect(plan({ doc: d, renderKeys: keys, maskKeys: none, layers: new Map(), masks: new Map(), view }).layers).toEqual(["c", "b", "a"]);
    const soloA = { ...d, layers: d.layers.map((l) => ({ ...l, visible: l.id === "a" })) };
    expect(ask(d, { drawn: soloA }).layers).toEqual(["a"]);
  });

  it("does not ask for the masks of hidden layers either", () => {
    const m = { asset: "m", transform: { ...T0 }, invert: false, linked: true, channel: "luma" as const };
    const d = doc(cppn("a", { mask: m }), cppn("b"));
    expect(plan({ doc: d, drawn: d, renderKeys: keys, maskKeys: { a: "ma", b: null }, layers: new Map(), masks: new Map(), view })).toEqual({ layers: ["b"], masks: [] });
  });

  it("asks for the selected layer first, then from the top down", () => {
    const d = doc(cppn("a", { opacity: 0.5 }), cppn("b", { opacity: 0.5 }), cppn("c", { opacity: 0.5 }));
    expect(ask(d, { first: "a" }).layers).toEqual(["a", "c", "b"]);
    expect(ask(doc(cppn("a"), cppn("b")), { first: "a" }).layers).toEqual(["b"]); // a hidden one is not asked for even when selected
  });

  it("does not ask again for a layer that has not changed when the view pans within what it holds", () => {
    const d = doc(cppn("a"));
    const layers = new Map([["a", { key: "ka", region: wantedRegion(d, { ...view, zoom: 800 })! }]]);
    const zoomed: View = { ...view, zoom: 800 };
    expect(plan({ doc: d, renderKeys: keys, maskKeys: none, layers, masks: new Map(), view: { ...zoomed, cx: 0.02 } }).layers).toEqual([]);
  });
});

describe("rough first passes", () => {
  const d = doc(cppn("a"));
  const view: View = { cx: 0, cy: 0, zoom: 200, width: 800, height: 600, dpr: 1 };
  const sharp = { key: "k", region: wantedRegion(d, view)! };
  const rough = { ...sharp.region, width: sharp.region.width / 8, height: sharp.region.height / 8 };

  it("do not replace a sharper picture of the same layer that still covers the screen", () => {
    expect(passServes(sharp, "k", rough, d, { ...view, cx: 0.05 })).toBe(false);
  });

  it("are shown when the layer changed, nothing is shown yet, or what is shown no longer covers the screen", () => {
    expect(passServes(sharp, "k2", rough, d, view)).toBe(true);
    expect(passServes(undefined, "k", rough, d, view)).toBe(true);
    const closeView: View = { ...view, zoom: 800 };
    const close = { key: "k", region: wantedRegion(d, closeView)! };
    expect(passServes(close, "k", rough, d, { ...closeView, cx: 1 })).toBe(true);
  });
});

describe("outdated requests", () => {
  it("drop the frames of a request a newer zoom replaced", () => {
    const ledger = new RequestLedger();
    const first = ledger.want("layer:a", "k", "zoom 1")!;
    const second = ledger.want("layer:a", "k", "zoom 2")!;
    expect(ledger.accepts("layer:a", first, true)).toBe(false);
    expect(ledger.accepts("layer:a", second, true)).toBe(true);
  });
});

describe("the view when the space for it changes (a drawer docks under it, a panel is resized)", () => {
  const d4 = { ...doc(), canvas: { ...doc().canvas, width_px: 800, height_px: 600 } };
  const edges = (v: { cx: number; cy: number; zoom: number }, w: number, h: number) => {
    // the canvas's edges on screen: left, top, right, bottom
    const a = 800 / 600;
    return [w / 2 + (-a - v.cx) * v.zoom, h / 2 + (-1 - v.cy) * v.zoom, w / 2 + (a - v.cx) * v.zoom, h / 2 + (1 - v.cy) * v.zoom];
  };
  it("stays fitted when it was fitted, the whole canvas showing", () => {
    const fitted = fitView(d4, 1056, 1040);
    const after = viewAfterResize(d4, fitted, { width: 1056, height: 1040 }, { width: 1056, height: 700 });
    expect(after).toEqual(fitView(d4, 1056, 700));
    const [l, t, r, b] = edges(after, 1056, 700);
    expect(l).toBeGreaterThanOrEqual(0);
    expect(t).toBeGreaterThanOrEqual(0);
    expect(r).toBeLessThanOrEqual(1056);
    expect(b).toBeLessThanOrEqual(700);
    // and closing the drawer gives the same view back
    expect(viewAfterResize(d4, after, { width: 1056, height: 700 }, { width: 1056, height: 1040 })).toEqual(fitted);
  });
  it("keeps the picture where it is on screen when zoomed in: the space is taken from the bottom", () => {
    const view = { cx: 0.3, cy: -0.2, zoom: 900 };
    const after = viewAfterResize(d4, view, { width: 1000, height: 1000 }, { width: 1000, height: 700 });
    expect(after.zoom).toBe(900);
    const [l0, t0] = edges(view, 1000, 1000);
    const [l1, t1] = edges(after, 1000, 700);
    expect(l1).toBeCloseTo(l0);
    expect(t1).toBeCloseTo(t0);
  });
  it("keeps a canvas that was all showing all showing, moving it as little as it can", () => {
    // a small canvas low in the view: the drawer would cover its bottom
    const view = { cx: 0, cy: -1.5, zoom: 150 };
    const old = edges(view, 1000, 1000);
    expect(old[3]).toBeLessThanOrEqual(1000);
    const after = viewAfterResize(d4, view, { width: 1000, height: 1000 }, { width: 1000, height: 700 });
    const [, t, , b] = edges(after, 1000, 700);
    expect(after.zoom).toBe(150);
    expect(b).toBeCloseTo(700);
    expect(t).toBeGreaterThanOrEqual(0);
  });
  it("fits a canvas that was all showing but no longer can be at that zoom", () => {
    const view = { cx: 0, cy: 0, zoom: 400 }; // 1067 x 800 on screen in 1100 x 900
    const after = viewAfterResize(d4, view, { width: 1100, height: 900 }, { width: 1100, height: 600 });
    const [l, t, r, b] = edges(after, 1100, 600);
    expect(Math.min(l, t)).toBeGreaterThanOrEqual(0);
    expect(r).toBeLessThanOrEqual(1100);
    expect(b).toBeLessThanOrEqual(600);
  });
  it("leaves the view alone before the space is first known", () => {
    const view = { cx: 0, cy: 0, zoom: 200 };
    expect(viewAfterResize(d4, view, { width: 0, height: 0 }, { width: 800, height: 600 })).toBe(view);
  });
});
