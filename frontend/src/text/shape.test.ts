// Reshaping a paragraph box, scaling a whole text layer, and turning point text into paragraph
// text and back: the picture stays where it was.
import { describe, expect, it } from "vitest";
import fixture from "../../../tests/fixtures/text_layout_cases.json";
import type { TextLayer, Transform } from "../protocol";
import { apply } from "../gl/affine";
import { textToDoc } from "./geometry";
import { layout, type Metrics } from "./layout";
import { TEXT_DEFAULTS } from "./model";
import { bakeScale, fitHeight, reshapeBox, scaled, scaleFactor, shapeTarget, toParagraph, toPoint } from "./shape";

const metrics = fixture.metrics as unknown as Metrics;
const dpi = fixture.dpi;
const unit = 400;

function layer(props: Partial<TextLayer>, transform: Partial<Transform> = {}): TextLayer {
  return {
    ...TEXT_DEFAULTS,
    id: "t",
    name: "Text",
    named: false,
    kind: "text",
    visible: true,
    opacity: 1,
    blend: "normal",
    mask: null,
    target: false,
    clip: false,
    effects: [],
    ...props,
    transform: { tx: 0.1, ty: -0.2, rotation: 0.3, scale_x: 1, scale_y: 1, ...transform },
  } as TextLayer;
}
const lay = (l: TextLayer) => layout(l.text, metrics, dpi, l);
/** Where each drawn glyph's pen sits in the document, by character. */
function pens(l: TextLayer): Record<string, [number, number]> {
  const m = textToDoc(l.transform, unit);
  return Object.fromEntries(lay(l).glyphs.map((g) => [g.ch + g.index, apply(m, g.x, g.y)]));
}
function same(a: Record<string, [number, number]>, b: Record<string, [number, number]>) {
  expect(Object.keys(b).length).toBe(Object.keys(a).length);
  for (const k of Object.keys(a)) {
    expect(b[k][0]).toBeCloseTo(a[k][0], 9);
    expect(b[k][1]).toBeCloseTo(a[k][1], 9);
  }
}
/** Pens without indices, in reading order (the text changes when wrapped lines become hard ones). */
const inOrder = (l: TextLayer) => {
  const m = textToDoc(l.transform, unit);
  return lay(l).glyphs.filter((g) => g.ch !== " ").map((g) => apply(m, g.x, g.y));
};

describe("reshaping a paragraph box", () => {
  it("moves the edge or corner grabbed; the opposite one stays", () => {
    expect(reshapeBox(2, [100, 50], 20, 10, {})).toEqual({ box: [120, 60], at: [0, 0] });
    expect(reshapeBox(0, [100, 50], 20, 10, {})).toEqual({ box: [80, 40], at: [20, 10] });
    expect(reshapeBox(5, [100, 50], 20, 10, {})).toEqual({ box: [120, 50], at: [0, 0] });
    expect(reshapeBox(4, [100, 50], 20, 10, {})).toEqual({ box: [100, 40], at: [0, 10] });
  });
  it("grows from the centre with Alt", () => {
    expect(reshapeBox(2, [100, 50], 20, 10, { alt: true })).toEqual({ box: [140, 70], at: [-20, -10] });
    expect(reshapeBox(7, [100, 50], 20, 0, { alt: true })).toEqual({ box: [60, 50], at: [20, 0] });
  });
  it("keeps its proportions with Shift", () => {
    const r = reshapeBox(2, [100, 50], 50, 5, { shift: true });
    expect(r.box[0] / r.box[1]).toBeCloseTo(2, 9);
    expect(r.box[0]).toBeCloseTo(150, 9);
    expect(r.at).toEqual([0, 0]);
    // an edge handle: the other side grows about its middle
    const e = reshapeBox(5, [100, 50], 100, 0, { shift: true });
    expect(e.box).toEqual([200, 100]);
    expect(e.at).toEqual([0, -25]);
  });
  it("never shrinks to nothing", () => {
    const r = reshapeBox(2, [100, 50], -500, -500, {});
    expect(r.box[0]).toBeGreaterThan(0);
    expect(r.box[1]).toBeGreaterThan(0);
  });
});

describe("scaling a text layer", () => {
  it("measures the factor along the line from the opposite handle", () => {
    expect(scaleFactor(2, [0, 0, 100, 50], 100, 50, false)).toEqual({ s: 2, anchor: [0, 0] });
    expect(scaleFactor(5, [0, 0, 100, 50], -50, 999, false)).toEqual({ s: 0.5, anchor: [0, 25] });
    expect(scaleFactor(2, [0, 0, 100, 50], 50, 25, true)).toEqual({ s: 2, anchor: [50, 25] });
  });
  it("bakes into size, leading, box, stroke and baseline: the picture only grows", () => {
    const l = layer({ text: "one two three four", size: 20, leading: 30, box: [90, 70], stroke_width: 2, baseline: 1, tracking: 50 });
    const out = scaled(l, 1.5, [0, 0], unit);
    expect(out.props).toEqual({ size: 30, leading: 45, box: [135, 105], stroke_width: 3, baseline: 1.5 });
    expect(out.transform.scale_x).toBe(1);
    const big = { ...l, ...out.props, transform: out.transform } as TextLayer;
    // the same lines, every pen 1.5 times as far from the anchor
    expect(lay(big).lines.map((x) => [x.start, x.end])).toEqual(lay(l).lines.map((x) => [x.start, x.end]));
    const m0 = textToDoc(l.transform, unit);
    const m1 = textToDoc(big.transform, unit);
    lay(l).glyphs.forEach((g, i) => {
      const h = lay(big).glyphs[i];
      const [a, b] = [apply(m0, g.x * 1.5, g.y * 1.5), apply(m1, h.x, h.y)];
      expect(b[0]).toBeCloseTo(a[0], 9);
      expect(b[1]).toBeCloseTo(a[1], 9);
    });
  });
  it("keeps the anchor where it was", () => {
    const l = layer({ text: "hi", size: 20, box: [90, 70] });
    const out = scaled(l, 0.5, [90, 70], unit);
    const [a, b] = [apply(textToDoc(l.transform, unit), 90, 70), apply(textToDoc(out.transform, unit), 45, 35)];
    expect(b[0]).toBeCloseTo(a[0], 12);
    expect(b[1]).toBeCloseTo(a[1], 12);
  });
  it("keeps a scale it cannot bake in the transform", () => {
    const l = layer({ text: "hi", size: 8000 });
    const out = scaled(l, 2, [0, 0], unit);
    expect(out.props).toEqual({});
    expect(out.transform.scale_x).toBe(2);
  });
  it("bakes a layer scaled with the transform box, leaving the picture as it is", () => {
    const l = layer({ text: "Hello\nworld", size: 20, align: "center" }, { scale_x: 2.5, scale_y: 2.5 });
    const out = bakeScale(l)!;
    expect(out.props.size).toBeCloseTo(50, 12);
    expect(out.transform.scale_x).toBe(1);
    expect(out.transform.scale_y).toBe(1);
    same(pens(l), pens({ ...l, ...out.props, transform: out.transform } as TextLayer));
    expect(bakeScale(layer({ text: "x" }))).toBeNull();
  });
  it("leaves a stretch or a flip in the transform", () => {
    expect(bakeScale(layer({ text: "x" }, { scale_x: 2, scale_y: 1 }))).toBeNull();
    expect(bakeScale(layer({ text: "x" }, { scale_x: -1, scale_y: -1 }))).toBeNull();
  });
});

describe("point and paragraph text", () => {
  for (const align of ["left", "center", "right", "justify"] as const) {
    it(`turns point text into a box that fits it, nothing moving (${align})`, () => {
      const l = layer({ text: "Hello there\nwide world, again", size: 20, align, tracking: 20 });
      const out = toParagraph(l, lay(l), unit);
      const p = { ...l, ...out.props, transform: out.transform } as TextLayer;
      expect(p.box).not.toBeNull();
      expect(lay(p).overflow).toBe(false);
      expect(lay(p).lines.length).toBe(2);
      same(pens(l), pens(p));
    });
    it(`turns paragraph text into point text, its wrapped lines kept as lines (${align})`, () => {
      const l = layer({ text: "one two three four five", size: 20, align, box: [250, 100] });
      expect(lay(l).overflow).toBe(true);
      const out = toPoint(l, lay(l), unit);
      expect(out.props.box).toBeNull();
      expect(out.props.text).toBe("one two\nthree four\nfive");
      const p = { ...l, ...out.props, transform: out.transform } as TextLayer;
      // the lines the box showed stay put; justified lines close up
      const before = inOrder(l);
      const after = inOrder(p).slice(0, before.length);
      if (align !== "justify")
        before.forEach((a, i) => {
          expect(after[i][0]).toBeCloseTo(a[0], 9);
          expect(after[i][1]).toBeCloseTo(a[1], 9);
        });
      expect(lay(p).lines.length).toBe(3); // hidden lines come back
    });
  }
  it("keeps the text when its lines end in hard breaks", () => {
    const l = layer({ text: "ab\n\ncd", size: 20, box: [300, 300] });
    expect(toPoint(l, lay(l), unit).props.text).toBe("ab\n\ncd");
  });
});

describe("fitting a box to its text", () => {
  it("is as tall as every line", () => {
    const l = layer({ text: "one two three four five", size: 20, box: [90, 40] });
    const h = fitHeight(lay(l));
    const fitted = { ...l, box: [90, h] } as TextLayer;
    expect(lay(fitted).overflow).toBe(false);
    expect(lay({ ...l, box: [90, h - 1] } as TextLayer).overflow).toBe(true);
  });
});

describe("when a text layer's box and handles show", () => {
  const para = { id: "p", kind: "text", visible: true, box: [100, 40] } as unknown as TextLayer;
  it("only while that text is being edited", () => {
    expect(shapeTarget({ editing: para, selected: para })).toBe(para);
    expect(shapeTarget({ editing: null, selected: para })).toBeNull();
  });
});
