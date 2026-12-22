// Timings of the canvas's update path, for finding what makes it slow: input, render requests,
// engine frames, texture uploads and composites. Off unless asked for (`?timings` in the address,
// or localStorage "cppn-timings" = "1"); then `window.__cppnTimings` holds the log.

export type Timing = {
  /** ms since the page started (performance.now) */
  t: number;
  what: "input" | "request" | "frame" | "upload" | "composite" | "quick-mask" | "ants" | "stroke-shown" | "stroke-sent" | "stroke-settled";
  layer?: string;
  kind?: string;
  /** how long it took, where that applies */
  ms?: number;
  /** pixels, layers drawn, or similar */
  n?: number;
  note?: string;
};

export class Timings {
  on = false;
  readonly log: Timing[] = [];
  constructor(readonly limit = 5000) {}

  add(entry: Omit<Timing, "t">): void {
    if (!this.on) return;
    this.log.push({ t: performance.now(), ...entry });
    if (this.log.length > this.limit) this.log.splice(0, this.log.length - this.limit);
  }

  /** Time `fn` and log it as `what` (only when on: off, it just runs `fn`). */
  time<T>(what: Timing["what"], fn: () => T, extra: Omit<Timing, "t" | "what" | "ms"> = {}): T {
    if (!this.on) return fn();
    const start = performance.now();
    const out = fn();
    this.add({ what, ms: performance.now() - start, ...extra });
    return out;
  }

  clear(): void {
    this.log.length = 0;
  }
}

export const timings = new Timings();

if (typeof window !== "undefined") {
  try {
    timings.on = new URLSearchParams(window.location.search).has("timings") || window.localStorage?.getItem("cppn-timings") === "1";
  } catch {
    // no storage: stays off
  }
  (window as unknown as { __cppnTimings: Timings }).__cppnTimings = timings;
}
