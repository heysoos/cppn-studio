// How far the weight constraint lets singular values stray. The engine's twin is train/constrain.py.

/** The factor they may differ by from the original's: 1 at full strength, without end at 0. */
export const slack = (strength: number) => (strength > 0 ? Math.exp(Math.min(50, (0.5 * (1 - strength)) / strength)) : Infinity);

const N = 24;
const example = Array.from({ length: N }, (_, i) => 0.06 + 0.5 * Math.exp(-3 * (i / (N - 1))) * (1 - 0.35 * (i / (N - 1))));

/** An example layer's values as a line, and the band around it, as SVG paths. */
export function bandPaths(strength: number, width: number, height: number): { line: string; band: string } {
  const room = slack(strength);
  const x = (i: number) => +((i / (N - 1)) * width).toFixed(1);
  const y = (v: number) => +(height - 2 - Math.min(1, Math.max(0, v)) * (height - 4)).toFixed(1);
  const path = (vs: number[]) => vs.map((v, i) => `${x(i)} ${y(v)}`);
  const low = path(example.map((v) => v / room)).reverse();
  return { line: `M${path(example).join("L")}`, band: `M${path(example.map((v) => v * room)).join("L")}L${low.join("L")}Z` };
}
