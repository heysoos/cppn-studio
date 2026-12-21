// A row of bars, each a value you drag up or down; right-click one resets it. Used for the latent
// vector, and for any list of numbers that is easier to judge as a shape than as rows of sliders.
import { useRef, useState } from "react";
import { newGestureId } from "../state/store";
import { helpAttrs } from "./help";

type Props = {
  values: number[];
  min: number;
  max: number;
  /** Bars grow from here (e.g. 0 for values on both sides of zero). */
  base?: number;
  resetTo: number;
  height?: number;
  label: string;
  help: string;
  link?: string;
  labels?: string[];
  onChange: (index: number, value: number, gesture: string) => void;
};

export function Bars({ values, min, max, base = Math.max(min, Math.min(max, 0)), resetTo, height = 44, label, help, link, labels, onChange }: Props) {
  const drag = useRef<{ i: number; y0: number; v0: number; g: string; id: number } | null>(null);
  const [local, setLocal] = useState<{ i: number; v: number } | null>(null);
  const lastSent = useRef(0); // a drag sends at most every 50 ms, and always its last value
  const pending = useRef<number | null>(null);
  const span = max - min;
  const y = (v: number) => height - ((v - min) / span) * height;
  return (
    <div className="kit-bars" data-link={link} style={{ "--n": values.length } as React.CSSProperties} {...helpAttrs(label, help, `Drag a bar up or down, \`Shift\` for fine${resetTo !== undefined ? " · Right-click resets" : ""}`)}>
      {values.map((v0, i) => {
        const v = local?.i === i ? local.v : v0;
        const top = Math.min(y(v), y(base));
        return (
          <div key={i} className="kit-bar">
            <svg
              height={height}
              role="slider"
              aria-label={`${label} ${i + 1}`}
              aria-valuenow={v}
              onPointerDown={(e) => {
                if (e.button !== 0) return;
                e.currentTarget.setPointerCapture(e.pointerId);
                drag.current = { i, y0: e.clientY, v0, g: newGestureId(), id: e.pointerId };
              }}
              onPointerMove={(e) => {
                const d = drag.current;
                if (!d || d.id !== e.pointerId) return;
                const nv = Math.max(min, Math.min(max, d.v0 - ((e.clientY - d.y0) / height) * span * (e.shiftKey ? 0.2 : 1)));
                setLocal({ i, v: nv });
                pending.current = nv;
                if (Date.now() - lastSent.current >= 50) {
                  lastSent.current = Date.now();
                  pending.current = null;
                  onChange(i, nv, d.g);
                }
              }}
              onPointerUp={() => {
                const d = drag.current;
                if (d && pending.current !== null) onChange(d.i, pending.current, d.g);
                pending.current = null;
                drag.current = null;
                setLocal(null);
              }}
              onContextMenu={(e) => {
                e.preventDefault();
                if (v0 !== resetTo) onChange(i, resetTo, newGestureId());
              }}
            >
              <rect className="kit-bar-bg" x="0" y="0" width="100%" height={height} rx="2" />
              <rect className="kit-bar-fill" x="12%" y={top} width="76%" height={Math.max(1, Math.abs(y(v) - y(base)))} />
              <line className="kit-bar-base" x1="0" x2="100%" y1={y(base)} y2={y(base)} />
            </svg>
            {labels && <span>{labels[i]}</span>}
          </div>
        );
      })}
    </div>
  );
}
