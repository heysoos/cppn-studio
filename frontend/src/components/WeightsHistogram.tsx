// A histogram of weights (or of changes to them), and under it a ruler of fixed length: the lit
// stretch is the part of the ruler the histogram spans, so a draw spreading wider shows as a longer
// stretch instead of a histogram that looks the same at every scale.
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { useApp } from "../state/store";
import { histRange, niceStep, signColours, spread } from "../weights/draws";

const css = (name: string) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const fmt = (v: number) => (Math.abs(v) >= 10 ? v.toFixed(0) : v.toFixed(1));
const BINS = 31;

/** A count of the network's numbers, one way everywhere: its weights and biases. */
export const countLabel = (n: number) => `${n.toLocaleString()} params`;

/** `part`: some of the values, standing out from the rest, which are dimmed.
 *  `ruler`: the ruler's half-length, fixed; "grow": it lengthens as the values spread and never shrinks back. */
export function WeightsHistogram({ values, part, ruler, title, className, colours = "w" }: { values: ArrayLike<number> | null; part?: ArrayLike<number> | null; ruler: number | "grow"; title: string; className?: string; /** whose sign colours: weights or their change */ colours?: "w" | "d" }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState({ w: 0, h: 0 });
  const theme = useApp((s) => s.theme);
  const grown = useRef({ title, r: 0 });

  useLayoutEffect(() => {
    const el = canvas.current!;
    const observer = new ResizeObserver(() => setSize({ w: el.clientWidth, h: el.clientHeight }));
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const c = canvas.current!;
    const { w: W, h: H } = size;
    if (!W || !H) return;
    const dpr = window.devicePixelRatio || 1;
    c.width = Math.round(W * dpr);
    c.height = Math.round(H * dpr);
    const g = c.getContext("2d")!;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, W, H);
    const [pos, neg, line, faint, dim, ink, lit] = [...signColours(colours), "--c-line", "--c-ink-faint", "--c-ink-dim", "--c-ink", "--c-ruler"].map(css);
    const n = values?.length ?? 0;
    g.font = "600 11px system-ui, sans-serif";
    g.fillStyle = ink;
    g.textAlign = "left";
    g.fillText(title, 10, 14);
    if (!values || !n) return;
    const m = histRange(values);
    if (grown.current.title !== title) grown.current = { title, r: 0 };
    const R = ruler === "grow" ? (grown.current.r = Math.max(grown.current.r, m * 1.5)) : Math.max(ruler, m);
    g.textAlign = "right";
    g.fillStyle = dim;
    g.font = "11px system-ui, sans-serif";
    const rms = spread(values);
    g.fillText(`RMS ${rms < 0.1 ? rms.toFixed(3) : rms.toFixed(2)}`, W - 10, 14);

    const pad = { l: 10, r: 10, t: 22, b: 38 };
    const iw = W - pad.l - pad.r;
    const ih = H - pad.t - pad.b;
    const y0 = pad.t + ih;
    const binned = (of: ArrayLike<number>) => {
      const counts = new Array<number>(BINS).fill(0);
      for (let i = 0; i < of.length; i++) counts[Math.min(BINS - 1, Math.max(0, Math.floor(((of[i] + m) / (2 * m)) * BINS)))]++;
      return counts;
    };
    const counts = binned(values);
    const top = Math.max(1, ...counts);
    const bars = (of: number[], alpha: number) => {
      g.globalAlpha = alpha;
      of.forEach((k, i) => {
        g.fillStyle = (i + 0.5) / BINS < 0.5 ? neg : pos;
        const h = (k / top) * ih;
        g.fillRect(pad.l + (i * iw) / BINS + 0.5, y0 - h, iw / BINS - 1, h);
      });
      g.globalAlpha = 1;
    };
    bars(counts, part ? 0.25 : 0.85);
    if (part) bars(binned(part), 1);
    g.strokeStyle = line;
    g.lineWidth = 1;
    g.beginPath();
    g.moveTo(pad.l, y0 + 0.5);
    g.lineTo(pad.l + iw, y0 + 0.5);
    const st = niceStep(m);
    for (let v = -Math.floor(m / st) * st; v <= m + 1e-9; v += st) {
      const x = Math.round(pad.l + ((v + m) / (2 * m)) * iw) + 0.5;
      g.moveTo(x, y0);
      g.lineTo(x, y0 + (Math.abs(v) < 1e-9 ? 5 : 3));
    }
    g.stroke();

    // the ruler, always the same length; a funnel joins the histogram's axis to its lit stretch
    const ry = y0 + 16;
    const rx = (v: number) => pad.l + ((v + R) / (2 * R)) * iw;
    const a = rx(-m);
    const b = rx(m);
    g.fillStyle = lit;
    g.globalAlpha = 0.1;
    g.beginPath();
    g.moveTo(pad.l, y0 + 1);
    g.lineTo(pad.l + iw, y0 + 1);
    g.lineTo(b, ry);
    g.lineTo(a, ry);
    g.closePath();
    g.fill();
    g.globalAlpha = 1;
    g.strokeStyle = line;
    g.beginPath();
    g.moveTo(pad.l, ry + 0.5);
    g.lineTo(pad.l + iw, ry + 0.5);
    const rs = niceStep(R, 3);
    for (let v = 0; v <= R + 1e-9; v += rs / 2) {
      const major = Math.abs(v / rs - Math.round(v / rs)) < 1e-6;
      for (const s of v ? [-1, 1] : [1]) {
        const x = Math.round(rx(s * v)) + 0.5;
        g.moveTo(x, ry - (major ? 4 : 2));
        g.lineTo(x, ry + (major ? 4 : 2));
      }
    }
    g.stroke();
    g.strokeStyle = lit;
    g.lineWidth = 3;
    g.lineCap = "round";
    g.beginPath();
    g.moveTo(a, ry + 0.5);
    g.lineTo(b, ry + 0.5);
    g.stroke();
    g.lineCap = "butt";

    // the span's ends at the lit stretch, the ruler's ends faint where there is room
    const ly = H - 5;
    g.font = "700 11px system-ui, sans-serif";
    const left = `−${fmt(m)}`;
    const right = fmt(m);
    const lw = g.measureText(left).width;
    const rw = g.measureText(right).width;
    const la = Math.max(pad.l, a - lw / 2);
    const ra = Math.min(pad.l + iw - rw, b - rw / 2);
    g.textAlign = "left";
    g.fillStyle = lit;
    g.fillText(left, la, ly);
    g.fillText(right, Math.max(ra, la + lw + 6), ly);
    g.font = "11px system-ui, sans-serif";
    g.fillStyle = faint;
    if (la > pad.l + 34) g.fillText(`−${fmt(R)}`, pad.l, ly);
    g.textAlign = "right";
    if (ra + rw < pad.l + iw - 34) g.fillText(fmt(R), pad.l + iw, ly);
  }, [values, part, ruler, title, size, colours, theme]);

  return <canvas ref={canvas} className={className ?? "weights-hist"} />;
}
