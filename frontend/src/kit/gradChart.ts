// The Learning section's gradient histogram: what part of it to show. The engine sends the bars
// (Trainer.grad_report, with every training status); the chart is drawn in GradChart.tsx.

/** Shares of the gradient's values by size |g| on a log scale: bar k holds 10^(lo + k / perDecade)
 * up to the next. `before` and `after` clipping (and equalising); `clip` says whether either was on. */
export type GradHistogram = { lo: number; perDecade: number; before: number[]; after: number[]; clipped: number; clip: boolean; step: number };

/** Bars from..to (to not included), always whole decades. */
export type GradWindow = { from: number; to: number };

const MIN_DECADES = 4;
const STRAY = 0.01; // what is left out at either end, of each series

/** The whole decades that hold nearly all of the gradient, before and after, at least MIN_DECADES. */
export function gradWindow(h: GradHistogram): GradWindow {
  const n = h.before.length;
  const per = h.perDecade;
  let first = n;
  let last = -1;
  for (const series of h.clip ? [h.before, h.after] : [h.before]) {
    const total = series.reduce((a, b) => a + b, 0);
    if (total <= 0) continue;
    let sum = 0;
    let i = 0;
    while (i < n - 1 && sum + series[i] <= STRAY * total) sum += series[i++];
    first = Math.min(first, i);
    sum = 0;
    let j = n - 1;
    while (j > 0 && sum + series[j] <= STRAY * total) sum += series[j--];
    last = Math.max(last, j);
  }
  const decades = Math.floor(n / per);
  if (last < first) {
    const mid = Math.round(-4 - h.lo); // nothing yet: around 10^-4
    return clampWindow(mid - MIN_DECADES / 2, mid + MIN_DECADES / 2, decades, per);
  }
  let a = Math.floor(first / per);
  let b = Math.floor(last / per) + 1;
  while (b - a < MIN_DECADES) {
    if (a > 0) a--;
    if (b - a < MIN_DECADES && b < decades) b++;
    if (a === 0 && b === decades) break;
  }
  return clampWindow(a, b, decades, per);
}

function clampWindow(a: number, b: number, decades: number, per: number): GradWindow {
  const width = Math.min(b - a, decades);
  const from = Math.max(0, Math.min(a, decades - width));
  return { from: from * per, to: (from + width) * per };
}

/** A window that holds both: the chart's axis only ever grows while the same run goes on, so it does not jitter. */
export function widen(was: GradWindow | null, now: GradWindow): GradWindow {
  return was ? { from: Math.min(was.from, now.from), to: Math.max(was.to, now.to) } : now;
}

const RAISED: Record<string, string> = { "-": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹" };

/** 10 to the power, written "10⁻⁸". */
export function powerOfTen(e: number): string {
  return "10" + [...String(e)].map((c) => RAISED[c] ?? c).join("");
}
