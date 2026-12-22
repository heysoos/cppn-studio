// Effects on moved, turned, stretched and flipped layers: the canvas must hand each shader what the
// engine works out (tests/test_effect_placements.py writes those numbers down). Driven from the
// engine's messages to the shader's uniforms, with no GPU.
import { beforeEach, describe, expect, it } from "vitest";
import written from "../../../tests/fixtures/effect_placements.json";
import { handleEngineData, onFrame } from "../net/socket";
import { encodeFrame, type Affine, type Effect, type EffectSpec, type Frame, type Layer, type Region, type Transform } from "../protocol";
import { cppn, doc, stateMsg, T0 } from "../testDocs";
import { localAffine } from "./affine";
import { Compositor } from "./compositor";

const region: Region = written.region;
const catalogue = Object.fromEntries(Object.entries(written.effects).map(([kind, e]) => [kind, { kind, reach: 0, passes: ["void main() {}"], ...e }])) as unknown as Record<string, EffectSpec>;
// one that lays its pattern on the document says so in its shader
for (const kind of ["grain", "pixelate", "halftone", "dither"]) catalogue[kind].passes = ["uniform vec2 p_doc_origin;"];
const NAMES = ["p_doc_origin", ...new Set(Object.values(catalogue).flatMap((e) => e.params.map((p) => `p_${p.name}`)))];

let sent: Record<string, number[]>; // the uniforms last set, by name
let passes: number; // effect passes drawn
/** A stand-in WebGL2 context that notes the uniforms set. */
function fakeGl(): any {
  let program: any = null;
  const own: Record<string, unknown> = {
    createProgram: () => ({ effect: false }),
    shaderSource: (s: any, src: string) => (s.effect = src.includes("void main() {}") || src.includes("p_doc_origin")),
    createShader: () => ({}),
    attachShader: (p: any, s: any) => (p.effect ||= s.effect),
    useProgram: (p: any) => (program = p),
    drawArrays: () => program?.effect && passes++,
    getProgramParameter: (_: unknown, what: string) => (what === "ACTIVE_UNIFORMS" ? NAMES.length : true),
    getActiveUniform: (_: unknown, i: number) => ({ name: NAMES[i], type: "FLOAT" }),
    getUniformLocation: (_: unknown, name: string) => ({ name }),
    uniform1fv: (l: any, v: number[]) => (sent[l.name] = v),
    uniform2fv: (l: any, v: number[]) => (sent[l.name] = v),
    uniformMatrix3fv: (l: any, _: boolean, v: number[]) => (sent[l.name] = [...v]),
  };
  return new Proxy(own, { get: (o, k: string) => (k in o ? o[k] : /^[A-Z]/.test(k) ? k : () => ({})) });
}

let comp: Compositor;
let clock = 0;
const fx = (kind: string): Effect => ({ id: kind, kind, enabled: true, params: {} });
const placed = (kind: string, transform: Transform): Layer => cppn("a", { effects: [fx(kind)], transform });
/** What the engine sends for a layer: its state, then its picture. */
function engineDraws(layer: Layer, size = region, toLocal: Affine = localAffine(layer.transform)): void {
  handleEngineData(JSON.stringify(stateMsg(doc(layer))));
  const header = { kind: "layer", layer: "a", req: 1, key: `k${++clock}`, width: size.width, height: size.height, region, final: true, toLocal };
  handleEngineData(encodeFrame(header, new Uint8Array(4)));
}
const draw = (layer: Layer) => comp.draw(doc(layer), { cx: 0, cy: 0, zoom: 100, width: 300, height: 200, dpr: 1 }, { well: [0, 0, 0], checkA: [0, 0, 0], checkB: [0, 0, 0] });

function expectSettings(kind: string, want: Record<string, number | number[]>): void {
  for (const [name, value] of Object.entries(want)) {
    const got = sent[`p_${name}`];
    [value].flat().forEach((v, i) => expect(got[i], `${kind} ${name}`).toBeCloseTo(v, 6));
  }
}

beforeEach(() => {
  sent = {};
  passes = 0;
  comp = new Compositor({ width: 300, height: 200, getContext: () => fakeGl() } as any);
  comp.setEffectCatalogue(catalogue);
  const off = onFrame("layer", (frame: Frame) => comp.setLayerFrame(frame, doc(cppn("a"))));
  return off;
});

describe.each(written.cases)("a layer $name", (c) => {
  it("runs every effect with the engine's settings", () => {
    for (const [kind, want] of Object.entries(c.want)) {
      const layer = placed(kind, c.transform);
      engineDraws(layer, region, c.toLocal as Affine);
      draw(layer);
      expectSettings(kind, want);
    }
  });

  it("does so while the canvas still has its picture from before, once the effect no longer follows by itself", () => {
    for (const [kind, want] of Object.entries(c.want)) {
      const before = placed(kind, { tx: -0.1, ty: 0.2, rotation: 0.2, scale_x: 1.2, scale_y: 0.9 });
      engineDraws(before);
      draw(before);
      const [was, drawn] = [sent, passes];
      sent = {};
      draw(placed(kind, c.transform));
      if (passes === drawn) expect(want, `${kind} was not run again`).toEqual({ doc_origin: want.doc_origin }); // nothing in it depends on the placement
      else expectSettings(kind, want);
      expect(was).not.toBe(sent);
    }
  });
});

describe("a picture shown under a new placement", () => {
  const T = (t: Partial<Transform>) => ({ ...T0, ...t });

  it("keeps its effects through a move, a turn and a scale: they go with it", () => {
    engineDraws(placed("mirror", T({ scale_x: -1 })));
    draw(placed("mirror", T({ scale_x: -1 })));
    expect(passes).toBe(1);
    draw(placed("mirror", T({ scale_x: -2, scale_y: 2, rotation: 1, tx: 0.4 })));
    expect(passes).toBe(1);
  });

  it("is laid out anew before its effects when it is flipped or stretched, or the pattern stays on the document", () => {
    engineDraws(placed("mirror", T({})));
    draw(placed("mirror", T({})));
    draw(placed("mirror", T({ scale_x: -1 })));
    expect(passes).toBe(2);
    // the result lies on the canvas as it is: the placement is in it
    expect(sent.uLayerUv.map((v) => +v.toFixed(6))).toEqual([+(1 / 3).toFixed(6), 0, 0, 0, 0.5, 0, 0.5, 0.5, 1]);
    engineDraws(placed("grain", T({})));
    draw(placed("grain", T({})));
    const n = passes;
    draw(placed("grain", T({ tx: 0.1 })));
    expect(passes).toBe(n + 1);
    draw(placed("grain", T({ tx: 0.1 })));
    expect(passes).toBe(n + 1); // nothing changed since
  });

  it("is not run again for an effect that only changes colours", () => {
    engineDraws(placed("invert", T({})));
    draw(placed("invert", T({})));
    draw(placed("invert", T({ scale_x: -1, rotation: 1 })));
    expect(passes).toBe(1);
  });
});

describe("a rough first picture, with fewer pixels than its region asks for", () => {
  it("gets sizes and points in its own pixels", () => {
    const layer = placed("vignette", T0);
    engineDraws(layer);
    draw(layer);
    const full = { ...sent };
    engineDraws(layer, { ...region, width: region.width / 4, height: region.height / 4 });
    draw(layer);
    expect(full.p_centre[0]).toBeCloseTo(48, 6);
    expect(sent.p_centre[0]).toBeCloseTo(12, 6);
    expect(sent.p_centre[1]).toBeCloseTo(8, 6);
  });
});
