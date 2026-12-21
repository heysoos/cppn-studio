// Colour to alpha: the removed colour and the colours around it, each as transparent as the effect
// leaves it, over the curve of opacity against distance. Drag the two marks to set range and falloff.
import { useRef } from "react";
import { helpAttrs } from "../kit";
import { useWidth } from "../kit/useWidth";
import { newGestureId } from "../state/store";
import { alphaAt, colourAt } from "./colourToAlpha";

const H = 52;
const STRIP = 14;
const STEPS = 64;

type Props = {
  colour: string;
  range: number;
  falloff: number;
  defaults: { range: number; falloff: number };
  onChange: (p: { range?: number; falloff?: number }, gesture?: string) => void;
};

export function ColourAlphaChart({ colour, range, falloff, defaults, onChange }: Props) {
  const [ref, width] = useWidth<HTMLDivElement>(240);
  const drag = useRef<{ which: "range" | "end"; gesture: string } | null>(null);
  const top = STRIP + 4;
  const bottom = H - 2;
  const x = (d: number) => d * width;
  const y = (a: number) => bottom - a * (bottom - top);
  const curve = Array.from({ length: STEPS + 1 }, (_, i) => i / STEPS)
    .map((d, i) => `${i ? "L" : "M"}${x(d).toFixed(1)},${y(alphaAt(d, range, falloff)).toFixed(1)}`)
    .join("");
  const end = Math.min(1, range + falloff);
  const at = (e: React.PointerEvent) => {
    const r = (e.currentTarget as Element).getBoundingClientRect();
    return Math.min(1, Math.max(0, (e.clientX - r.left) / r.width));
  };
  const move = (e: React.PointerEvent) => {
    const d = drag.current;
    if (!d) return;
    const v = Math.round(at(e) * 1000) / 1000;
    if (d.which === "range") onChange({ range: v, falloff: Math.max(0, Math.min(1, range + falloff - v)) }, d.gesture);
    else onChange({ falloff: Math.max(0, Math.min(1, v - range)) }, d.gesture);
  };
  return (
    <div
      ref={ref}
      className="fx-c2a"
      {...helpAttrs("Colour to alpha", "Colours by distance from the removed one, as transparent as the effect leaves them; the line is their opacity.", "Drag a mark: range or falloff · Right-click resets")}
      onPointerDown={(e) => {
        const v = at(e);
        // the nearer mark; at the same place, the falloff end when right of it
        const which = Math.abs(v - range) < Math.abs(v - end) || (v < range && range === end) ? "range" : "end";
        drag.current = { which, gesture: newGestureId() };
        (e.currentTarget as Element).setPointerCapture?.(e.pointerId);
        move(e);
      }}
      onPointerMove={move}
      onPointerUp={() => (drag.current = null)}
      onPointerCancel={() => (drag.current = null)}
      onContextMenu={(e) => {
        e.preventDefault();
        onChange(defaults, newGestureId());
      }}
    >
      <div className="fx-c2a-strip" style={{ height: STRIP }} />
      <svg width={width} height={H} className="fx-c2a-svg">
        {Array.from({ length: STEPS }, (_, i) => {
          const d = (i + 0.5) / STEPS;
          const fill = `rgb(${colourAt(colour, d).join(",")})`; // theme-ok: the colours are the picture
          return <rect key={i} x={x(i / STEPS)} y={0} width={width / STEPS + 0.5} height={STRIP} fill={fill} fillOpacity={alphaAt(d, range, falloff)} />;
        })}
        <rect className="fx-c2a-swatch" x={0} y={0} width={6} height={STRIP} style={{ fill: colour }} />
        <rect className="fx-c2a-gone" x={0} y={top} width={x(range)} height={bottom - top} />
        <path className="fx-c2a-curve" d={curve} />
        <line className="fx-c2a-mark" x1={x(range)} x2={x(range)} y1={0} y2={H} />
        <line className="fx-c2a-mark" x1={x(end)} x2={x(end)} y1={0} y2={H} />
        <circle className="fx-c2a-grip" cx={x(range)} cy={y(0)} r={3.5} />
        <circle className="fx-c2a-grip" cx={x(end)} cy={y(1)} r={3.5} />
      </svg>
    </div>
  );
}
