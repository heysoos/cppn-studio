// Converts the trained presets, defined in a sibling `website` checkout (not part of this repo),
// into this engine's layout.
//   npx vite-node scripts/make-website-presets.ts
// Writes src/cppn_studio/net/website_presets.json (recipes, latents and weights, tensor by tensor)
// and tests/fixtures/website_presets.json (colours from a forward pass over the source's own flat
// weight layout, which the engine must reproduce).
import { writeFileSync } from "node:fs";
import { computeWeightLayout, legacyWeightCount, migrateWeightsFromXYR } from "../../../website/src/components/simulations/cppn/cppn-codegen";
import { compile } from "../../../website/src/components/simulations/cppn/cppn-expr/compile";
import { evalProgram, makeVars } from "../../../website/src/components/simulations/cppn/cppn-expr/eval-js";
import { parse } from "../../../website/src/components/simulations/cppn/cppn-expr/parser";
import { measureRange } from "../../../website/src/components/simulations/cppn/cppn-expr/range";
import { normalizeConfig } from "../../../website/src/components/simulations/cppn/cppn-types";
import { CPPN_PRESETS } from "../../../website/src/data/cppn-presets";
import { makePRNG } from "../../../website/src/lib/webgpu/prng";

const Z_DIM = 16;
const POINTS: [number, number][] = [[0.3, -0.7], [-0.25, 0.5], [0, 0], [0.9, 0.4], [-1.2, -0.1]];
const ACT: Record<string, (v: number) => number> = {
  tanh: Math.tanh,
  sin: Math.sin,
  cos: Math.cos,
  abs: Math.abs,
  sigmoid: (v) => 1 / (1 + Math.exp(-v)),
};

const presets = [];
const fixture: Record<string, number[][]> = {};
for (const preset of CPPN_PRESETS) {
  const cfg = normalizeConfig(preset.config);
  const layout = computeWeightLayout(cfg);
  const raw = preset.weights ?? [];
  const W =
    raw.length === layout.totalCount ? Float32Array.from(raw) : raw.length === legacyWeightCount(cfg) ? migrateWeightsFromXYR(raw, cfg) : null;
  if (W === null) {
    console.log(`skipped ${preset.name}: ${raw.length} weights do not fit its network`);
    continue;
  }
  const widths = cfg.layers.map((l) => l.width);
  const acts = cfg.layers.map((l) => l.activation);
  const w0 = widths[0];
  const n = cfg.inputs.length;

  // the latent of the source's still render: phase 0, per-dimension offsets from seed 0
  const rand = makePRNG(0);
  const offsets = Array.from({ length: Z_DIM }, () => rand() * 2 * Math.PI);
  const bands = Math.max(1, Math.min(4, Math.round(cfg.motion.bands)));
  const perBand = Math.ceil(Z_DIM / bands);
  const z = offsets.map((o, d) => cfg.motion.depth * Math.pow(cfg.motion.falloff, Math.min(Math.floor(d / perBand), bands - 1)) * Math.sin(o));

  // tensors in this engine's layout, each flattened row by row
  const weights: Record<string, number[]> = { "inp.weight": [], "zin.weight": [] };
  for (let i = 0; i < w0; i++) {
    for (let k = 0; k < n; k++) weights["inp.weight"].push(W[layout.wInOffset + k * w0 + i]);
    for (let j = 0; j < Z_DIM; j++) weights["zin.weight"].push(W[layout.wzOffset + j * w0 + i]);
  }
  for (let li = 0; li < widths.length - 1; li++) {
    const inW = widths[li], outW = widths[li + 1]; // prettier-ignore
    const w: number[] = [], b: number[] = []; // prettier-ignore
    for (let i = 0; i < outW; i++) {
      for (let j = 0; j < inW; j++) w.push(W[layout.hiddenWeightOffsets[li] + j * outW + i]);
      b.push(W[layout.hiddenBiasOffsets[li] + i]);
    }
    weights[`hidden.${li}.weight`] = w;
    weights[`hidden.${li}.bias`] = b;
  }
  const lastW = widths[widths.length - 1];
  weights["readout.weight"] = [];
  for (let c = 0; c < 3; c++) for (let j = 0; j < lastW; j++) weights["readout.weight"].push(W[layout.outWeightOffset + j * 3 + c]);

  presets.push({
    name: preset.name,
    net: { widths, activations: acts, inputs: cfg.inputs, normalize_inputs: cfg.normalizeInputs, coord_scale: cfg.scale, z_dim: Z_DIM },
    z,
    weights,
  });

  // reference colours, straight from the flat layout the source's shader reads
  const programs = cfg.inputs.map((src) => {
    const ast = parse(src);
    const prog = compile(ast);
    return { prog, range: measureRange(prog, ast) };
  });
  fixture[preset.name] = POINTS.map(([lx, ly]) => {
    const vars = makeVars(lx * cfg.scale, ly * cfg.scale);
    const inp = programs.map(({ prog, range }) => {
      const v = evalProgram(prog, vars);
      return cfg.normalizeInputs ? (v - range.mid) / range.half : v;
    });
    let h: number[] = [];
    for (let i = 0; i < w0; i++) {
      let s = 0;
      for (let k = 0; k < n; k++) s += inp[k] * W[layout.wInOffset + k * w0 + i];
      for (let j = 0; j < Z_DIM; j++) s += z[j] * W[layout.wzOffset + j * w0 + i];
      h.push(ACT[acts[0]](s));
    }
    for (let li = 0; li < widths.length - 1; li++) {
      const outW = widths[li + 1];
      const next: number[] = [];
      for (let i = 0; i < outW; i++) {
        let s = W[layout.hiddenBiasOffsets[li] + i];
        for (let j = 0; j < h.length; j++) s += h[j] * W[layout.hiddenWeightOffsets[li] + j * outW + i];
        next.push(ACT[acts[li + 1]](s));
      }
      h = next;
    }
    const rgb = [0, 1, 2].map((c) => {
      let s = 0;
      for (let j = 0; j < h.length; j++) s += h[j] * W[layout.outWeightOffset + j * 3 + c];
      return ACT.sigmoid(s);
    });
    return [lx, ly, ...rgb];
  });
}

writeFileSync(new URL("../../src/cppn_studio/net/website_presets.json", import.meta.url), JSON.stringify(presets));
writeFileSync(new URL("../../tests/fixtures/website_presets.json", import.meta.url), JSON.stringify(fixture));
console.log(`wrote ${presets.length} presets: ${presets.map((p) => `${p.name} [${p.net.widths}] (${p.net.inputs})`).join("; ")}`);
