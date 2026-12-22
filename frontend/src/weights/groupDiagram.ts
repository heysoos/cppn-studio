// The Per group card's drawing of a network, in real pixels: a few dots for each layer, however wide,
// and the links between them by group. Many layers are cut short in the middle ("gap").
import type { WeightGroup } from "../protocol";

export const DIAGRAM_H = 132;
const MID = 56;
const MOST_LAYERS = 7;
const BOX_Y = 105;

export type DiagramColumn = { x: number; ys: number[] };
export type Diagram = {
  inputs: DiagramColumn;
  latent: DiagramColumn;
  /** The hidden layers' neurons, first to last; the gap stands between two of them. */
  hidden: DiagramColumn[];
  out: DiagramColumn;
  gap: number | null;
  webs: { group: WeightGroup; d: string }[];
  /** A box under each layer that has biases. */
  biases: { x: number; top: number }[];
  boxY: number;
  labels: { group: WeightGroup; x: number; y: number; anchor: "start" | "middle" | "end" }[];
  /** Where each group is pointed at, the later ones on top. */
  hits: { group: WeightGroup; x: number; y: number; w: number; h: number }[];
};

/** How many dots stand for `n` neurons: all of a few, then more slowly, at most 12. */
export const dotsFor = (n: number) => (n <= 5 ? n : Math.min(12, Math.round(4 + 2.5 * (Math.log2(n) - 2))));

function column(x: number, dots: number, mid = MID): DiagramColumn {
  const step = Math.min(14, dots <= 8 ? 69 / dots : 8.6 - (dots - 8) * 0.25);
  return { x, ys: Array.from({ length: dots }, (_, i) => mid + (i - (dots - 1) / 2) * step) };
}

/** `n` dots from `top` down, at most `step` apart and `room` long. */
function run(x: number, n: number, top: number, step: number, room: number): DiagramColumn {
  const gap = Math.min(step, n > 1 ? room / (n - 1) : step);
  return { x, ys: Array.from({ length: n }, (_, i) => top + i * gap) };
}

const px = (v: number) => +v.toFixed(1);
const web = (a: DiagramColumn, b: DiagramColumn) => a.ys.flatMap((y) => b.ys.map((z) => `M${px(a.x + 4)} ${px(y)}L${px(b.x - 4)} ${px(z)}`)).join("");

export function groupDiagram(net: { inputs: number; latent: number; widths: number[]; outputs: number }, width: number): Diagram {
  const many = net.widths.length > MOST_LAYERS;
  const shown = many ? [...net.widths.slice(0, 4), ...net.widths.slice(-2)] : net.widths;
  const gap = many ? 3 : null; // after this column
  // the first step is wider and the last narrower than those between the layers
  const steps = shown.length - 1 + (many ? 1 : 0);
  const pitch = (0.83 * width) / (1.95 + steps);
  const x0 = 0.12 * width;
  const xs = shown.map((_, i) => x0 + pitch * (1.14 + i + (gap !== null && i > gap ? 1 : 0)));
  const hidden = shown.map((n, i) => column(xs[i], dotsFor(n)));
  const first = hidden[0];
  const last = hidden[hidden.length - 1];
  const inputs = run(x0, Math.min(5, net.inputs), 18, 14, 30);
  const latent = run(x0, Math.min(6, net.latent), 72, 5, 25);
  const out = column(0.95 * width, net.outputs);

  const webs: Diagram["webs"] = [
    { group: "inputs", d: web(inputs, first) },
    { group: "latent", d: web(latent, first) },
  ];
  const between = hidden.slice(1).map((c, i) => (i === gap ? "" : web(hidden[i], c))).join("");
  if (between) webs.push({ group: "hidden", d: between });
  webs.push({ group: "readout", d: web(last, out) });

  const biases = hidden.slice(1).map((c) => ({ x: c.x, top: c.ys[c.ys.length - 1] + 6 }));
  const labels: Diagram["labels"] = [
    { group: "inputs", x: 0, y: 9, anchor: "start" },
    { group: "latent", x: 0, y: 116, anchor: "start" },
  ];
  const clear = last.x < width - 46 || last.ys[0] > 30; // room beside the last layer for the name
  labels.push({ group: "readout", x: width, y: clear ? out.ys[0] - 14 : 9, anchor: "end" });
  const mid = (first.x + inputs.x) / 2;
  const hits: Diagram["hits"] = [
    { group: "inputs", x: 0, y: 0, w: first.x, h: 64 },
    { group: "latent", x: 0, y: 64, w: first.x, h: DIAGRAM_H - 64 },
    { group: "readout", x: last.x, y: 0, w: width - last.x, h: DIAGRAM_H },
  ];
  if (biases.length) {
    const a = biases[0].x;
    labels.push({ group: "hidden", x: (first.x + last.x) / 2, y: 9, anchor: "middle" });
    labels.push({ group: "biases", x: Math.max(mid, (a + last.x) / 2), y: 128, anchor: "middle" });
    hits.push({ group: "hidden", x: first.x, y: 0, w: last.x - first.x, h: BOX_Y - 4 });
    hits.push({ group: "biases", x: a - 24, y: BOX_Y - 4, w: last.x - a + 48, h: DIAGRAM_H - BOX_Y + 4 });
  }
  return { inputs, latent, hidden, out, gap: gap === null ? null : (xs[gap] + xs[gap + 1]) / 2, webs, biases, boxY: BOX_Y, labels, hits };
}
