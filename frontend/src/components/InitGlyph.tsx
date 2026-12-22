// The small chart of a draw's spread, on the Weights section's tiles, chips and list.
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import type { InitScheme } from "../protocol";
import { useApp } from "../state/store";
import { glyphSample, spread } from "../weights/draws";

/** A theme colour, for drawing on a canvas. */
export const css = (name: string) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

/** A canvas drawn at its laid-out size whenever that size, the theme or `deps` change. */
export function useCanvas(draw: (g: CanvasRenderingContext2D, w: number, h: number) => void, deps: unknown[]) {
  const ref = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState({ w: 0, h: 0 });
  const theme = useApp((s) => s.theme);
  useLayoutEffect(() => {
    const el = ref.current!;
    const observer = new ResizeObserver(() => setSize({ w: el.clientWidth, h: el.clientHeight }));
    observer.observe(el);
    return () => observer.disconnect();
  }, []);
  useEffect(() => {
    const c = ref.current!;
    if (!size.w || !size.h) return;
    const dpr = window.devicePixelRatio || 1;
    c.width = Math.round(size.w * dpr);
    c.height = Math.round(size.h * dpr);
    const g = c.getContext("2d")!;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, size.w, size.h);
    draw(g, size.w, size.h);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [size, theme, ...deps]);
  return ref;
}

/** Numbers brought to unit spread, as a tile's chart draws them. */
function unitSpread(values: Float32Array | null | undefined): Float32Array {
  const sd = spread(values ?? []) || 1;
  return (values ?? new Float32Array()).map((v) => v / sd);
}

const npdf = (x: number) => Math.exp((-x * x) / 2) / Math.sqrt(2 * Math.PI);

/** The shape of a draw's spread: its bars and their outline, against a dashed unit normal; `small`,
 *  without it, for a chip or a list. `values`: these numbers' shape, not the draw's. */
export function InitGlyph({ scheme, values, on, small }: { scheme?: InitScheme; values?: Float32Array | null; on: boolean; small?: boolean }) {
  const ref = useCanvas(
    (g, W, H) => {
      const vals = scheme ? glyphSample(scheme) : unitSpread(values);
      const bins = 17;
      const lo = -3.4;
      const hi = 3.4;
      const counts = new Array<number>(bins).fill(0);
      let zeros = 0;
      for (const v of vals) {
        if (v === 0) {
          zeros++;
          continue;
        }
        const b = Math.floor(((v - lo) / (hi - lo)) * bins);
        if (b >= 0 && b < bins) counts[b]++;
      }
      const bw = (hi - lo) / bins;
      const dens = counts.map((c) => c / vals.length / bw);
      const X = (x: number) => 4 + ((x - lo) / (hi - lo)) * (W - 8);
      const Y = (p: number) => H - 3 - (Math.min(p, 0.62) / 0.62) * (H - 6);
      const ink = css(on ? "--c-accent" : "--c-ink-dim");
      g.fillStyle = ink;
      g.globalAlpha = 0.32;
      dens.forEach((p, i) => {
        const x0 = X(lo + i * bw) + 0.5;
        const x1 = X(lo + (i + 1) * bw) - 0.5;
        g.fillRect(x0, Y(p), x1 - x0, H - 3 - Y(p));
      });
      g.globalAlpha = 1;
      if (!small) {
        g.setLineDash([2, 2]);
        g.strokeStyle = css("--c-ink-faint");
        g.lineWidth = 1;
        g.beginPath();
        for (let x = lo; x <= hi; x += 0.05) (x === lo ? g.moveTo : g.lineTo).call(g, X(x), Y(npdf(x)));
        g.stroke();
        g.setLineDash([]);
      }
      g.strokeStyle = ink;
      g.lineWidth = small ? 1.5 : 1.8;
      g.beginPath();
      dens
        .map((p, i) => (dens[i - 1] ?? p) * 0.25 + p * 0.5 + (dens[i + 1] ?? p) * 0.25)
        .forEach((p, i) => (i ? g.lineTo : g.moveTo).call(g, X(lo + (i + 0.5) * bw), Y(p)));
      g.stroke();
      if (zeros / vals.length > 0.2) {
        g.fillStyle = ink;
        g.fillRect(X(0) - 1.5, 3, 3, H - 6); // sparse: the spike at zero
      }
      if (scheme === "orthogonal" && small) {
        const k = W < 45 ? 5 : 8;
        g.lineWidth = 1.2;
        g.beginPath();
        g.moveTo(W - 3 - k, 2);
        g.lineTo(W - 3 - k, 2 + k);
        g.lineTo(W - 3, 2 + k);
        g.stroke();
      } else if (scheme === "orthogonal") {
        g.strokeStyle = ink;
        g.lineWidth = 1.4;
        g.beginPath();
        g.moveTo(W - 14, 4);
        g.lineTo(W - 14, 14);
        g.lineTo(W - 4, 14);
        g.stroke();
        g.strokeRect(W - 14, 11, 3, 3);
      }
      g.strokeStyle = css("--c-line");
      g.lineWidth = 1;
      g.beginPath();
      g.moveTo(2, H - 2.5);
      g.lineTo(W - 2, H - 2.5);
      g.stroke();
    },
    [scheme, values, on, small],
  );
  return <canvas ref={ref} className="init-glyph" aria-hidden />;
}
