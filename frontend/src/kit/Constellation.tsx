// The latent as a constellation (see latent/constellation.ts): drag across the spokes to set the
// values a stroke crosses; right-click a dot to reset it. The values the layer trained with show
// faintly behind.
import { useRef, useState } from "react";
import { paintAcross, pointOf, spokeAt, type Geometry } from "../latent/constellation";
import { newGestureId } from "../state/store";
import { helpAttrs } from "./help";

type Props = {
  values: readonly number[];
  min: number;
  max: number;
  resetTo: number;
  trained: readonly number[] | null;
  link?: string;
  onChange: (values: number[], gesture: string) => void;
};

const SIZE = 220;
const R = 96;

export function Constellation({ values, min, max, resetTo, trained, link, onChange }: Props) {
  const g: Geometry = { n: values.length, radius: R, min, max };
  const drag = useRef<{ g: string; last: [number, number]; id: number } | null>(null);
  const [local, setLocal] = useState<number[] | null>(null);
  const [hover, setHover] = useState<number | null>(null);
  const lastSent = useRef(0); // a drag sends at most every 50 ms, and always its last values
  const pending = useRef<number[] | null>(null);
  const shown = local ?? values;
  const zeroRing = ((resetTo - min) / (max - min)) * R;
  const where = (e: React.PointerEvent<SVGSVGElement>): [number, number] => {
    const r = e.currentTarget.getBoundingClientRect();
    return [((e.clientX - r.left) / r.width) * SIZE - SIZE / 2, ((e.clientY - r.top) / r.height) * SIZE - SIZE / 2];
  };
  const send = (next: number[], gesture: string, now = false) => {
    pending.current = next;
    if (now || Date.now() - lastSent.current >= 50) {
      lastSent.current = Date.now();
      pending.current = null;
      onChange(next, gesture);
    }
  };
  const shape = (vs: readonly number[]) => vs.map((v, i) => pointOf(g, i, v).join(",")).join(" ");
  const same = trained && trained.length === values.length && trained.every((v, i) => Math.abs(v - values[i]) < 1e-6);
  return (
    <div className="constellation" data-link={link}>
      <svg
        viewBox={`${-SIZE / 2} ${-SIZE / 2} ${SIZE} ${SIZE}`}
        width={SIZE}
        height={SIZE}
        role="group"
        aria-label="Latent"
        {...helpAttrs("Latent", "One spoke per latent value, inside the dashed ring below 0. Changing them morphs the picture.", "Drag across the spokes · Right-click a dot resets it")}
        onPointerDown={(e) => {
          if (e.button !== 0) return;
          e.currentTarget.setPointerCapture(e.pointerId);
          const p = where(e);
          const next = paintAcross(g, shown, null, p);
          drag.current = { g: newGestureId(), last: p, id: e.pointerId };
          setLocal(next);
          send(next, drag.current.g, true);
        }}
        onPointerMove={(e) => {
          const p = where(e);
          setHover(spokeAt(g, ...p));
          const d = drag.current;
          if (!d || d.id !== e.pointerId) return;
          const next = paintAcross(g, shown, d.last, p);
          d.last = p;
          setLocal(next);
          send(next, d.g);
        }}
        onPointerUp={() => {
          const d = drag.current;
          if (d && pending.current) send(pending.current, d.g, true);
          drag.current = null;
          setLocal(null);
        }}
        onPointerLeave={() => setHover(null)}
      >
        <circle className="constellation-rim" r={R} />
        <circle className="constellation-zero" r={zeroRing} />
        {shown.map((_, i) => {
          const [x, y] = pointOf(g, i, max);
          return <line key={i} className="constellation-spoke" data-hover={hover === i || undefined} x1={0} y1={0} x2={x} y2={y} />;
        })}
        {trained && trained.length === values.length && !same && (
          <g className="constellation-trained">
            <polygon points={shape(trained)} />
            {trained.map((v, i) => {
              const [x, y] = pointOf(g, i, v);
              return <circle key={i} cx={x} cy={y} r={2.5} />;
            })}
          </g>
        )}
        <polygon className="constellation-shape" points={shape(shown)} />
        {shown.map((v, i) => {
          const [x, y] = pointOf(g, i, v);
          return (
            <circle
              key={i}
              className="constellation-dot"
              cx={x}
              cy={y}
              r={hover === i ? 4.5 : 3.5}
              onContextMenu={(e) => {
                e.preventDefault();
                if (values[i] !== resetTo) onChange(values.map((w, k) => (k === i ? resetTo : w)), newGestureId());
              }}
            />
          );
        })}
      </svg>
      <span className="constellation-read">{hover !== null && hover < shown.length ? `z${hover + 1} = ${shown[hover].toFixed(2)}` : ""}</span>
    </div>
  );
}
