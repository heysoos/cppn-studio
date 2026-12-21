// What a goal's chart says and where its lines go. The engine sends the numbers
// (GET /api/layers/{id}/chart/{goal}); the chart is drawn in GoalChart.tsx.

/** What a histogram counts: a colour, brightness, opacity, or (a Structure goal) edge strength. */
export type HistogramOf = "brightness" | "red" | "green" | "blue" | "opacity" | "edges";
export type HistogramSeries = { of: HistogramOf; target: number[]; layer: number[] };

export type GoalChartData =
  | ({ type: "histogram" } & HistogramSeries)
  | { type: "channels"; series: HistogramSeries[] }
  | { type: "profile"; of: "opacity" | "brightness"; target: number[]; layer: number[]; edge: number }
  | { type: "spectrum"; target: number[]; layer: number[]; band: [number, number] }
  | { type: "style"; target: string[]; layer: string[]; gaps: number[] | null }
  | { type: "layers"; names: string[]; values: number[] };

export type ChartWords = {
  caption: string;
  /** What the low and high ends of the x axis are. */
  ends: [string, string];
  /** What the line the layer is compared with is called in the key; none for bars. */
  target?: string;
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
      return { caption: `${seriesName(c.series)} histogram`, ends: ["0", "1"], target: "target" };
    case "profile":
      return { caption: `${c.of === "opacity" ? "Opacity" : "Brightness"} from the middle`, ends: ["middle", "corner"], target: "asked" };
    case "spectrum":
      return { caption: "Power by detail size", ends: ["coarse", "fine"], target: "target" };
    case "style":
      return { caption: "Texture gap by size", ends: ["fine", "large"], note: "0 = same as target" };
    case "layers":
      return { caption: "Weight change by layer", ends: ["input", "output"], note: "since the anchor was set" };
  }
}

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

/** A line's points across `width`, `lo` at the bottom and `hi` at the top, `inset` from each. */
export function linePoints(values: number[], width: number, height: number, lo: number, hi: number, inset = 0): [number, number][] {
  const n = Math.max(1, values.length - 1);
  return values.map((v, i) => [(i / n) * width, inset + (1 - (v - lo) / (hi - lo)) * (height - 2 * inset)]);
}

export const pathOf = (pts: [number, number][]) => pts.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)} ${y.toFixed(1)}`).join("");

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
