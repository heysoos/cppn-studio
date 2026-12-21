/** Where a training step looks, as the engine works it out (`/api/layers/{id}/samples`): the box
 * its grid covers and Scatter's points, as fractions of the canvas from its top-left. With Scatter,
 * the goals the points are for, and those that compare whole pictures and train on the grid fitted
 * to their targets instead, with that grid's box. */
export type Samples = {
  sampling: "grid" | "area" | "scatter";
  grid: [number, number];
  box: [number, number, number, number];
  count: number;
  points: [number, number][];
  scattered?: string[];
  fitted?: string[];
  fitted_box?: [number, number, number, number] | null;
};

/** A fixed shuffle in [-1, 1], so the jittered dots hold still while nothing changes. */
function wobble(i: number): number {
  const x = Math.sin(i * 12.9898) * 43758.5453;
  return (x - Math.floor(x)) * 2 - 1;
}

/** The dots of a `width` x `height` grid over `box`: one a pixel, or one for every `every` x
 * `every` block when that would be more than `most` across. Position noise (in pixels) jitters
 * each dot by up to half that many of its cells. */
export function gridDots(box: Samples["box"], width: number, height: number, noise: number, most = 40): { dots: [number, number][]; every: number } {
  const every = Math.max(1, Math.ceil(Math.max(width, height) / most));
  const nx = Math.ceil(width / every);
  const ny = Math.ceil(height / every);
  const [x0, y0, x1, y1] = box;
  const cw = (x1 - x0) / nx;
  const ch = (y1 - y0) / ny;
  const dots: [number, number][] = [];
  for (let j = 0; j < ny; j++)
    for (let i = 0; i < nx; i++) {
      const k = j * nx + i;
      dots.push([x0 + (i + 0.5 + wobble(k * 2 + 1) * noise * 0.5) * cw, y0 + (j + 0.5 + wobble(k * 2 + 2) * noise * 0.5) * ch]);
    }
  return { dots, every };
}

/** The line under the picture: how many pixels or points a step compares. */
export function samplingHint(s: Samples, every: number, masked: boolean, names: Record<string, string> = {}): string {
  const n = (v: number) => v.toLocaleString("en-US");
  const where = masked ? ", only where the mask shows" : "";
  if (s.sampling === "scatter") {
    const shown = s.points.length < s.count ? ` ${n(s.points.length)} of one step shown.` : "";
    const named = (ids: string[] = []) => ids.map((id) => names[id] ?? "a goal").join(", ");
    const mixed = !!s.fitted?.length;
    const forWhom = mixed && s.scattered?.length ? ` for ${named(s.scattered)}` : "";
    const boxed = mixed ? ` ${named(s.fitted)} ${s.fitted!.length > 1 ? "compare" : "compares"} whole pictures: ${s.fitted!.length > 1 ? "they train" : "it trains"} on the box.` : "";
    return `${n(s.count)} points a step${forWhom}, drawn afresh each step, denser where the target has detail${where}.${shown}${boxed}`;
  }
  const [w, h] = s.grid;
  const dots = every > 1 ? `a dot for every ${every} × ${every}` : "one dot each";
  return `${s.sampling === "area" ? "Fitted to the targets: " : ""}${w} × ${h} = ${n(s.count)} pixels a step, ${dots}${where}.`;
}

// The engine's last answer for each layer, so the Sampling picture opens on it instead of a
// whole-canvas placeholder that flips to the real samples a moment later.
const lastSamples = new Map<string, Samples>();
export const rememberSamples = (layerId: string, s: Samples) => void lastSamples.set(layerId, s);
export const recallSamples = (layerId: string): Samples | null => lastSamples.get(layerId) ?? null;
