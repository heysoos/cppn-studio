// What a goal's chart says and where its lines go. The engine sends the numbers
// (GET /api/layers/{id}/chart/{goal}); the chart is drawn in GoalChart.tsx.

/** What a histogram counts: a colour, brightness, opacity, or (a Structure goal) edge strength. */
export type HistogramOf = "brightness" | "red" | "green" | "blue" | "opacity" | "edges";
export type HistogramSeries = { of: HistogramOf; target: number[]; layer: number[] };

export type GoalChartData =
  | ({ type: "histogram" } & HistogramSeries)
  | { type: "channels"; series: HistogramSeries[] }
  | { type: "profile"; of: "opacity" | "brightness"; target: number[]; layer: number[]; edge: number }
  | { type: "spectrum"; target: number[]; layer: number[]; band: [number, number]; tones?: HistogramSeries[] }
  | { type: "style"; target: string[]; layer: string[]; gaps: number[] | null; tones?: HistogramSeries[] }
  | { type: "layers"; names: string[]; values: number[]; weights?: WeightSpread }
  | ({ type: "weights" } & WeightSpread);

/** How many weights have each value, from -reach to reach: the anchor's and the layer's now. */
export type WeightSpread = { target: number[]; layer: number[]; reach: number };

/** The charts a goal's card stacks: first a histogram (of tones, or of a weight anchor's weights), then what
 * its method compares. Pixel goals and the vignette have one. */
export function chartsOf(data: GoalChartData): GoalChartData[] {
  if (data.type === "layers") return data.weights ? [{ type: "weights", ...data.weights }, data] : [data];
  if (data.type !== "spectrum" && data.type !== "style") return [data];
  const tones = data.tones ?? [];
  if (!tones.length) return [data];
  return [tones.length === 1 ? { type: "histogram", ...tones[0] } : { type: "channels", series: tones }, data];
}

/** The sizes of texture a Style goal compares, and about how many training pixels each looks at at
 * once (the reach of VGG19's relu1_1 to relu5_1). */
export const TEXTURE_SIZES = [
  { label: "Finest", px: 3 },
  { label: "Fine", px: 10 },
  { label: "Medium", px: 24 },
  { label: "Large", px: 68 },
  { label: "Largest", px: 156 },
] as const;

export type ChartWords = {
  caption: string;
  /** What the low and high ends of the x axis are. */
  ends: [string, string];
  /** What the line the layer is compared with is called in the key; none for bars. */
  target?: string;
  /** What the layer's side is called in the key: "layer" unless given. */
  layer?: string;
  /** Said on the right of the caption where there is no key. */
  note?: string;
};

const HISTOGRAM_ENDS: Record<string, [string, string]> = { brightness: ["black", "white"], opacity: ["clear", "solid"], edges: ["flat", "sharp"] };
const HISTOGRAM_NAMES: Record<HistogramOf, string> = { brightness: "Brightness", red: "Red", green: "Green", blue: "Blue", opacity: "Opacity", edges: "Edge" };

/** "RGBA" for colours (and opacity) together, else the names joined: "Brightness and opacity". */
function seriesName(series: HistogramSeries[]): string {
  const of = series.map((s) => s.of);
  if (of.every((c) => c === "red" || c === "green" || c === "blue" || c === "opacity")) return of.map((c) => (c === "opacity" ? "A" : c[0].toUpperCase())).join("");
  return of.map((c, i) => (i ? HISTOGRAM_NAMES[c].toLowerCase() : HISTOGRAM_NAMES[c])).join(" and ");
}

export function chartWords(c: GoalChartData): ChartWords {
  switch (c.type) {
    case "histogram":
      return { caption: `${HISTOGRAM_NAMES[c.of]} histogram`, ends: HISTOGRAM_ENDS[c.of] ?? ["none", "full"], target: "target" };
    case "channels":
      return { caption: c.series.some((s) => s.of === "edges") ? "Histograms" : `${seriesName(c.series)} histogram`, ends: ["0", "1"], target: "target" };
    case "profile":
      return { caption: `${c.of === "opacity" ? "Opacity" : "Brightness"} profile`, ends: ["middle", "corner"], target: "asked" };
    case "spectrum":
      return { caption: "Power by detail size", ends: ["coarse", "fine"], target: "target" };
    case "style":
      return { caption: "Texture difference", ends: ["fine", "large"], note: "0 same, 1 far" };
    case "layers":
      return { caption: "Weight change by layer", ends: ["input", "output"], note: largestChange(c.values) };
    case "weights":
      return { caption: "Weight histogram", ends: [signed(-c.reach), signed(c.reach)], target: "anchor", layer: "now" };
  }
}

const signed = (v: number) => (v < 0 ? "−" : "") + Math.abs(v).toFixed(Math.abs(v) < 0.995 ? 2 : 1);
export const share = (v: number) => (v > 1e-7 && v < 0.0005 ? "<0.1%" : `${(v * 100).toFixed(v < 0.0995 ? 1 : 0)}%`);
const largestChange = (values: number[]) => (Math.max(0, ...values) > 0 ? `up to ${share(Math.max(...values))}` : "no change yet");

/** What a chart says at the pointer: where it is on the axis, and each side's value there. */
export type Reading = { index: number; count: number; at: string; target?: string; layer?: string };

/** The value nearest `f`, 0 to 1 along the axis. A chart of several channels takes the channel's own. */
export function readingAt(c: Exclude<GoalChartData, { type: "channels" }>, f: number): Reading | null {
  if (c.type === "histogram" || c.type === "weights") c = { ...c, target: softBins(c.target), layer: softBins(c.layer) }; // the curve drawn, not the bins under it
  const line = c.type === "layers" ? c.values : c.type === "style" ? (c.gaps ?? []) : c.layer;
  const count = line.length;
  if (!count) return null;
  const bars = c.type === "layers" || c.type === "style";
  const index = Math.max(0, Math.min(count - 1, bars ? Math.floor(f * count) : Math.round(f * (count - 1))));
  const middle = (index + 0.5) / count;
  switch (c.type) {
    case "layers":
      return { index, count, at: c.names[index], layer: share(c.values[index]) };
    case "style":
      return { index, count, at: TEXTURE_SIZES[index]?.label ?? "", layer: line[index].toFixed(2) };
    case "spectrum": // power is a natural logarithm, about its own mean
      return { index, count, at: `${Math.round((index / Math.max(1, count - 1)) * 100)}%`, target: decibels(c.target[index]), layer: decibels(c.layer[index]) };
    case "profile": // as Size measures it: 100% at the middle of an edge
      return { index, count, at: `${Math.round((middle / c.edge) * 100)}%`, target: share(c.target[index]), layer: share(c.layer[index]) };
    case "weights":
      return { index, count, at: signed((middle * 2 - 1) * c.reach), target: share(c.target[index]), layer: share(c.layer[index]) };
    case "histogram":
      return { index, count, at: middle.toFixed(2), target: share(c.target[index]), layer: share(c.layer[index]) };
  }
}
const decibels = (v: number) => `${v < 0 ? "−" : "+"}${Math.abs((v * 10) / Math.LN10).toFixed(0)} dB`;

/** The lowest and highest of these lines, with a little room above and below. */
export function span(lines: number[][]): [number, number] {
  const all = lines.flat().filter(Number.isFinite);
  let lo = all.length ? Math.min(...all) : 0;
  let hi = all.length ? Math.max(...all) : 1;
  if (hi - lo < 1e-6) {
    lo -= 0.5;
    hi += 0.5;
  }
  const pad = (hi - lo) * 0.08;
  return [lo - pad, hi + pad];
}

/** A histogram's bins blurred a little, so the shape reads as a smooth tone curve and not as 32 steps. */
export function softBins(values: number[], sigma = 0.9): number[] {
  const reach = Math.ceil(sigma * 2.5);
  const kernel = Array.from({ length: 2 * reach + 1 }, (_, k) => Math.exp(-((k - reach) ** 2) / (2 * sigma * sigma)));
  const total = kernel.reduce((p, k) => p + k, 0);
  const n = values.length;
  // the ends reflect, so no pixels are lost off either side
  const at = (i: number) => values[Math.max(0, Math.min(n - 1, i < 0 ? -i - 1 : i >= n ? 2 * n - i - 1 : i))];
  return values.map((_, i) => kernel.reduce((sum, k, j) => sum + k * at(i + j - reach), 0) / total);
}

/** Catmull-Rom through the values, `per` points between each pair; never below zero. */
function upsample(values: number[], per: number): number[] {
  if (values.length < 2) return values.slice();
  const at = (i: number) => values[Math.max(0, Math.min(values.length - 1, i))];
  const out: number[] = [];
  for (let i = 0; i < values.length - 1; i++) {
    const [p0, p1, p2, p3] = [at(i - 1), at(i), at(i + 1), at(i + 2)];
    for (let s = 0; s < per; s++) {
      const t = s / per;
      const v = 0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t * t * t);
      out.push(Math.max(0, v));
    }
  }
  out.push(Math.max(0, values[values.length - 1]));
  return out;
}

const PANEL_NAMES: Record<HistogramOf, string> = { brightness: "brightness", red: "red", green: "green", blue: "blue", opacity: "opacity", edges: "edges" };

/** A colour goal's chart as small multiples: one mirrored histogram per channel, side by side
 * across `width` with `gap` between them, each named under it. */
export function channelPanels(series: HistogramSeries[], width: number, gap: number) {
  const n = Math.max(1, series.length);
  const w = (width - gap * (n - 1)) / n;
  return series.map((s, i) => ({ ...s, x: i * (w + gap), w, label: PANEL_NAMES[s.of] }));
}

/** The mirrored histogram: the target rising from the middle line, the layer hanging below it, each
 * scaled to its own peak so their shapes compare like a reflection, heights on a square-root scale. Points across `width`. */
export function mirrorShapes(target: number[], layer: number[], width: number, mid: number, half: number, per = 4) {
  const shape = (values: number[], sign: 1 | -1): [number, number][] => {
    // heights on a square-root scale: one big spike (a mostly black picture) leaves the other tones visible
    const fine = upsample(softBins(values).map((v) => Math.sqrt(Math.max(0, v))), per);
    const peak = Math.max(...fine, 1e-9);
    const n = Math.max(1, fine.length - 1);
    return fine.map((v, i) => [(i / n) * width, mid - sign * (v / peak) * half]);
  };
  return { up: shape(target, 1), down: shape(layer, -1) };
}

/** Two lines as areas from the middle, the target up and the layer down, on one scale: `lo` on the line, `hi` at the far edge. */
export function areaShapes(target: number[], layer: number[], width: number, mid: number, half: number, lo: number, hi: number) {
  const shape = (values: number[], sign: 1 | -1): [number, number][] =>
    values.map((v, i) => [(i / Math.max(1, values.length - 1)) * width, mid - sign * Math.max(0, Math.min(1, (v - lo) / (hi - lo))) * half]);
  return { up: shape(target, 1), down: shape(layer, -1) };
}

/** A curve through the points, rounded at each one (quadratic through the midpoints). */
export function smoothPath(points: [number, number][]): string {
  if (!points.length) return "";
  const f = (v: number) => +v.toFixed(1);
  let d = `M${f(points[0][0])} ${f(points[0][1])}`;
  for (let i = 1; i < points.length; i++) {
    const [x0, y0] = points[i - 1];
    const [x1, y1] = points[i];
    d += `Q${f(x0)} ${f(y0)} ${f((x0 + x1) / 2)} ${f((y0 + y1) / 2)}`;
  }
  const [lx, ly] = points[points.length - 1];
  return `${d}L${f(lx)} ${f(ly)}`;
}
