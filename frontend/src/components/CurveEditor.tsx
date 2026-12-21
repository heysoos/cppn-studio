// One channel's curve, drawn and edited in place: input across, output up. Points are added by
// clicking, moved by dragging and removed by dragging them out or right-clicking; a selected point
// shows its two handles. The orange dots are the channel's exposure and contrast, dragged up and
// down. The other channels' curves are drawn faintly behind, the picture's histogram behind those.
// Under it, the Levels row: input black, grey and white, then output black and white. Same maths as
// the engine (gl/curves.ts).
import { useEffect, useRef, useState } from "react";
import type { CurveChannel, CurvePoint, Curves, Levels } from "../protocol";
import {
  addPoint,
  channelFn,
  DEFAULT_POINTS,
  gammaFromGrey,
  greyAt,
  IDENTITY_LEVELS,
  levelsAt,
  levelsInverse,
  movePoint,
  removePoint,
  segment,
  setHandle,
  toggleCorner,
  tone,
  toneInverse,
} from "../gl/curves";
import { helpAttrs } from "../kit";
import { newGestureId } from "../state/store";

const W = 360;
const H = 150;
/** Room around the box so points and handles at its edges are drawn whole. */
const PAD = 7;
const HANDLE_AT = { e: 0.3, c: 0.8 };
const SEND_EVERY_MS = 40;
const COLOUR: Record<CurveChannel, string> = {
  all: "var(--c-ink)",
  r: "var(--c-chan-r)",
  g: "var(--c-chan-g)",
  b: "var(--c-chan-b)",
  a: "var(--c-chan-a)",
};

const HELP = {
  curve: "Input across, output up. The orange dots are Exposure and Contrast.",
  node: "A curve point. Its two handles shape the bend.",
  tan: "Direction: the slope through the point. Length: how far the curve holds that direction; longer is rounder.",
  exposure: "Exposure in stops. Same as the Exposure slider.",
  contrast: "Contrast: the slope around mid grey. Same as the Contrast slider.",
};

const KEYS = {
  curve: "Click adds a point · Drag a point out or right-click it to remove · Right-click the background straightens",
  node: "Drag moves · Drag out or right-click removes · Double-click switches sharp corner and smooth bend",
  tan: "Drag sets the bend · `Alt`-drag bends only this side",
  knob: "Drag up raises · Right-click resets",
};

type Props = {
  /** Every channel's curve: this one is edited, the others drawn faintly behind. */
  curves: Curves;
  channel: CurveChannel;
  /** New points for this channel; null straightens it. */
  onPoints: (points: CurvePoint[] | null, gesture: string) => void;
  onTone: (
    patch: { exposure?: number; contrast?: number },
    gesture: string,
  ) => void;
  /** This channel's histogram of the layer's own picture, the tallest bin 1. */
  histogram?: Float32Array;
};

type Drag =
  | { kind: "node"; i: number; out: boolean }
  | { kind: "tan"; i: number; side: "l" | "r" }
  | { kind: "e" | "c"; y0: number; v0: number };

export function CurveEditor({ curves, channel, onPoints, onTone, histogram }: Props) {
  const box = useRef<SVGSVGElement>(null);
  const drag = useRef<Drag | null>(null);
  const gesture = useRef("");
  const lastSent = useRef(0);
  const timer = useRef(0);
  const pending = useRef<(() => void) | null>(null);
  const [local, setLocal] = useState<{
    points?: CurvePoint[];
    exposure?: number;
    contrast?: number;
  } | null>(null);
  const [selected, setSelected] = useState<number | null>(null);
  const [outside, setOutside] = useState(false);
  useEffect(() => setSelected(null), [channel]);
  useEffect(() => () => window.clearTimeout(timer.current), []);

  const own = curves[channel];
  const stored = own?.points?.length ? own.points : DEFAULT_POINTS;
  const points = local?.points ?? stored;
  const e = local?.exposure ?? own?.exposure ?? 0;
  const c = local?.contrast ?? own?.contrast ?? 0;
  // what is drawn: the curve as it will be once the drag is sent
  const lv = own?.levels;
  const f = channelFn({ ...curves, [channel]: { exposure: e, contrast: c, levels: lv, points } }, channel);

  const flush = () => {
    window.clearTimeout(timer.current);
    timer.current = 0;
    if (!pending.current) return;
    lastSent.current = Date.now();
    pending.current();
    pending.current = null;
  };
  const queue = (send: () => void) => {
    pending.current = send;
    const wait = SEND_EVERY_MS - (Date.now() - lastSent.current);
    if (wait <= 0) flush();
    else if (!timer.current) timer.current = window.setTimeout(flush, wait);
  };
  const sendPoints = (next: CurvePoint[] | null) => {
    setLocal((l) => ({ ...l, points: next ?? DEFAULT_POINTS }));
    queue(() => onPoints(next, gesture.current));
  };

  /** Pointer position in the box: u across (0..1), w up (0..1), unclamped. */
  const at = (ev: { clientX: number; clientY: number }) => {
    const svg = box.current!.getBoundingClientRect();
    const k = svg.width / (W + 2 * PAD); // pixels per viewBox unit
    const r = { left: svg.left + PAD * k, top: svg.top + PAD * k, width: W * k, height: H * k };
    return {
      u: (ev.clientX - r.left) / r.width,
      w: 1 - (ev.clientY - r.top) / r.height,
      px: ev.clientX - r.left,
      py: ev.clientY - r.top,
      r,
    };
  };
  // where an input lands on the points' scale: through the tone, then the levels
  const after = (u: number) => {
    const t = Math.min(1, Math.max(0, tone(u, e, c)));
    return lv ? levelsAt(t, lv) : t;
  };

  const begin = (ev: React.PointerEvent, d: Drag) => {
    ev.preventDefault();
    ev.stopPropagation();
    drag.current = d;
    gesture.current = newGestureId();
    box.current!.setPointerCapture(ev.pointerId);
  };

  const onDown = (ev: React.PointerEvent<SVGSVGElement>) => {
    if (ev.button !== 0) return;
    const t = ev.target as SVGElement;
    const node = t.dataset.node;
    const tan = t.dataset.tan as "l" | "r" | undefined;
    const knob = t.dataset.knob as "e" | "c" | undefined;
    if (knob)
      return begin(ev, {
        kind: knob,
        y0: ev.clientY,
        v0: knob === "e" ? e : c,
      });
    if (tan && selected !== null)
      return begin(ev, { kind: "tan", i: selected, side: tan });
    if (node !== undefined) {
      setSelected(Number(node));
      return begin(ev, { kind: "node", i: Number(node), out: false });
    }
    const { u, w } = at(ev);
    const added = addPoint(points, after(u), w);
    setSelected(added.index);
    begin(ev, { kind: "node", i: added.index, out: false });
    sendPoints(added.points);
  };

  const onMove = (ev: React.PointerEvent<SVGSVGElement>) => {
    const d = drag.current;
    if (!d) return;
    const { u, w, px, py, r } = at(ev);
    if (d.kind === "e" || d.kind === "c") {
      const dy = d.y0 - ev.clientY;
      const v =
        d.kind === "e"
          ? Math.min(3, Math.max(-3, d.v0 + dy / 40))
          : Math.min(1, Math.max(-1, d.v0 + dy / 80));
      setLocal((l) => ({
        ...l,
        [d.kind === "e" ? "exposure" : "contrast"]: v,
      }));
      queue(() =>
        onTone(
          d.kind === "e" ? { exposure: v } : { contrast: v },
          gesture.current,
        ),
      );
      return;
    }
    if (d.kind === "tan") {
      sendPoints(setHandle(points, d.i, d.side, after(u), w, ev.altKey));
      return;
    }
    if (d.kind !== "node") return;
    const out =
      points.length > 2 &&
      (px < -24 || py < -24 || px > r.width + 24 || py > r.height + 24);
    d.out = out;
    setOutside(out);
    if (!out) sendPoints(movePoint(points, d.i, after(u), w));
  };

  const onUp = () => {
    const d = drag.current;
    drag.current = null;
    if (d?.kind === "node" && d.out) {
      const next = removePoint(points, d.i);
      setSelected(null);
      if (next) sendPoints(next);
    }
    setOutside(false);
    flush();
    setLocal(null);
  };

  const onContext = (ev: React.MouseEvent<SVGSVGElement>) => {
    ev.preventDefault();
    const t = ev.target as SVGElement;
    const id = newGestureId();
    if (t.dataset.knob)
      return onTone(
        t.dataset.knob === "e" ? { exposure: 0 } : { contrast: 0 },
        id,
      );
    if (t.dataset.node !== undefined) {
      const next = removePoint(points, Number(t.dataset.node));
      setSelected(null);
      if (next) onPoints(next, id);
      return;
    }
    setSelected(null);
    onPoints(null, id);
  };

  const onDouble = (ev: React.MouseEvent<SVGSVGElement>) => {
    const node = (ev.target as SVGElement).dataset.node;
    if (node !== undefined)
      onPoints(toggleCorner(points, Number(node)), newGestureId());
  };

  // drawing: X of a point is the input that the tone and levels take to it
  const X = (x: number) => toneInverse(lv ? levelsInverse(x, lv) : x, e, c) * W;
  const Y = (y: number) => (1 - y) * H;
  const path = (fn: (v: number) => number) => {
    let d = "";
    for (let k = 0; k <= 120; k++)
      d += `${k ? "L" : "M"}${((k / 120) * W).toFixed(1)} ${Y(fn(k / 120)).toFixed(1)}`;
    return d;
  };
  const others =
    channel === "a"
      ? []
      : (["all", "r", "g", "b"] as const).filter((k) => k !== channel);
  const sel = selected !== null && selected < points.length ? selected : null;

  return (
    <>
      <svg
        ref={box}
        className="kit-curve"
        viewBox={`${-PAD} ${-PAD} ${W + 2 * PAD} ${H + 2 * PAD}`}
        onPointerDown={onDown}
        onPointerMove={onMove}
        onPointerUp={onUp}
        onPointerCancel={onUp}
        onContextMenu={onContext}
        onDoubleClick={onDouble}
        {...helpAttrs("Tone curve", HELP.curve, KEYS.curve)}
      >
        <rect className="kit-curve-bg" width={W} height={H} />
        {histogram && (
          <path
            className="kit-curve-hist"
            d={
              `M0 ${H}` +
              [...histogram].map((v, k) => `L${((k / histogram.length) * W).toFixed(1)} ${(H - v * H * 0.9).toFixed(1)}H${(((k + 1) / histogram.length) * W).toFixed(1)}`).join("") +
              `L${W} ${H}Z`
            }
          />
        )}
        {[1, 2, 3].map((k) => (
          <g key={k} className="kit-curve-grid">
            <line x1={(W * k) / 4} x2={(W * k) / 4} y1={0} y2={H} />
            <line y1={(H * k) / 4} y2={(H * k) / 4} x1={0} x2={W} />
          </g>
        ))}
        <path className="kit-curve-diag" d={`M0 ${H} L${W} 0`} />
        {others.map((k) => (
          <path
            key={k}
            className="kit-curve-other"
            d={path(channelFn(curves, k))}
            style={{ stroke: COLOUR[k] }}
          />
        ))}
        <path
          className="kit-curve-line"
          d={path(f)}
          style={{ stroke: COLOUR[channel] }}
          data-alpha={channel === "a" || undefined}
        />
        {(["e", "c"] as const).map((k) => (
          <g key={k} data-link={`col:${k}`}>
            <circle
              className="kit-curve-knob"
              data-knob={k}
              cx={HANDLE_AT[k] * W}
              cy={Y(f(HANDLE_AT[k]))}
              r={6}
              {...helpAttrs(
                k === "e" ? "Exposure" : "Contrast",
                k === "e" ? HELP.exposure : HELP.contrast,
                KEYS.knob,
              )}
            />
          </g>
        ))}
        {sel !== null &&
          (["l", "r"] as const).map((side) => {
            const p = points[sel];
            const nb = points[side === "l" ? sel - 1 : sel + 1];
            if (!nb) return null;
            const s = segment(side === "l" ? nb : p, side === "l" ? p : nb);
            const [hx, hy] = side === "l" ? [s[4], s[5]] : [s[2], s[3]];
            const corner = (side === "l" ? p[2] : p[3]) === 0;
            // a zero-length handle is drawn a little way out so it can be grabbed
            const dir = side === "l" ? -1 : 1;
            const gx = corner ? p[0] + dir * 0.06 * Math.abs(nb[0] - p[0]) : hx;
            const gy = corner
              ? p[1] +
                dir *
                  (side === "l" ? p[4] : p[5]) *
                  0.06 *
                  Math.abs(nb[0] - p[0])
              : hy;
            return (
              <g key={side}>
                <line
                  className="kit-curve-tanline"
                  x1={X(p[0])}
                  y1={Y(p[1])}
                  x2={X(gx)}
                  y2={Y(gy)}
                  data-corner={corner || undefined}
                />
                <circle
                  className="kit-curve-tan"
                  data-tan={side}
                  cx={X(gx)}
                  cy={Y(gy)}
                  r={4.5}
                  {...helpAttrs("Handle", HELP.tan, KEYS.tan)}
                />
              </g>
            );
          })}
        {points.map((p, i) => (
          <rect
            key={i}
            className="kit-curve-node"
            data-node={i}
            data-selected={i === sel || undefined}
            data-out={(outside && i === sel) || undefined}
            x={X(p[0]) - 4.5}
            y={Y(p[1]) - 4.5}
            width={9}
            height={9}
            {...helpAttrs("Tone curve point", HELP.node, KEYS.node)}
          />
        ))}
      </svg>
      <p className="caption kit-curve-caption">{curveCaption(points, sel)}</p>
    </>
  );
}

/** Where the selected point is, in the 0..255 numbers people know from photo editors. */
function curveCaption(
  points: CurvePoint[] | undefined,
  selected: number | null,
): string {
  const p = selected !== null ? points?.[selected] : undefined;
  return p
    ? `Point: in ${Math.round(p[0] * 255)} → out ${Math.round(p[1] * 255)}`
    : "";
}

const LV_H = 38;
const LV_HELP = "Levels: the input range below black and above white is clipped, the grey bends the middle; then the output range.";
const LV_KEYS = "Drag a triangle · Right-click one resets it · Right-click the row resets all";

/** Levels under the curve: on the top bar the input black, grey and white, on the bottom bar the
 * output black and white. Lined up with the curve's box, so the black triangle sits under the input
 * it clips. One drag is one undo step. */
export function LevelsRow({ levels, onChange }: { levels: Levels | undefined; onChange: (levels: Levels | null, gesture: string) => void }) {
  const box = useRef<SVGSVGElement>(null);
  const drag = useRef<{ k: number; gesture: string } | null>(null);
  const [local, setLocal] = useState<Levels | null>(null);
  const l = local ?? levels ?? IDENTITY_LEVELS;
  const [ib, grey, iw, ob, ow] = l;
  const u = (ev: { clientX: number }) => {
    const r = box.current!.getBoundingClientRect();
    const k = r.width / (W + 2 * PAD);
    return Math.min(1, Math.max(0, (ev.clientX - r.left - PAD * k) / (W * k)));
  };
  /** Triangle k (0 in black, 1 grey, 2 in white, 3 out black, 4 out white) moved to v. */
  const moved = (k: number, v: number): Levels => {
    const n: Levels = [...l];
    if (k === 0) n[0] = Math.min(v, iw - 0.02);
    else if (k === 2) n[2] = Math.max(v, ib + 0.02);
    else if (k === 1) n[1] = gammaFromGrey(v, l);
    else n[k] = v;
    return n;
  };
  const send = (n: Levels, gesture: string) => {
    const same = n.every((v, i) => Math.abs(v - IDENTITY_LEVELS[i]) < 1e-4);
    onChange(same ? null : n, gesture);
  };
  const onDown = (ev: React.PointerEvent<SVGSVGElement>) => {
    const k = (ev.target as SVGElement).dataset.lv;
    if (ev.button !== 0 || k === undefined) return;
    ev.preventDefault();
    drag.current = { k: Number(k), gesture: newGestureId() };
    box.current!.setPointerCapture(ev.pointerId);
  };
  const onMove = (ev: React.PointerEvent<SVGSVGElement>) => {
    const d = drag.current;
    if (!d) return;
    const n = moved(d.k, u(ev));
    setLocal(n);
    send(n, d.gesture);
  };
  const onUp = () => {
    drag.current = null;
    setLocal(null);
  };
  const onContext = (ev: React.MouseEvent<SVGSVGElement>) => {
    ev.preventDefault();
    const k = (ev.target as SVGElement).dataset.lv;
    if (k === undefined) return onChange(null, newGestureId());
    const n: Levels = [...l];
    n[Number(k)] = IDENTITY_LEVELS[Number(k)];
    send(n, newGestureId());
  };
  const tri = (k: number, at: number, y: number, kind: "black" | "grey" | "white", name: string) => (
    <path key={k} className="kit-levels-tri" data-lv={k} data-kind={kind} d={`M${at * W} ${y}l-6.5 10h13z`} {...helpAttrs(name, LV_HELP, LV_KEYS)} />
  );
  return (
    <>
      <svg
        ref={box}
        className="kit-levels"
        viewBox={`${-PAD} 0 ${W + 2 * PAD} ${LV_H}`}
        onPointerDown={onDown}
        onPointerMove={onMove}
        onPointerUp={onUp}
        onPointerCancel={onUp}
        onContextMenu={onContext}
        {...helpAttrs("Levels", LV_HELP, LV_KEYS)}
      >
        <defs>
          <linearGradient id="kit-levels-ramp">
            <stop offset="0" className="kit-levels-dark" />
            <stop offset="1" className="kit-levels-light" />
          </linearGradient>
        </defs>
        <rect className="kit-levels-bar" width={W} height={5} fill="url(#kit-levels-ramp)" />
        {tri(0, ib, 5, "black", "Input black")}
        {tri(1, greyAt(l), 5, "grey", "Input grey")}
        {tri(2, iw, 5, "white", "Input white")}
        <rect className="kit-levels-bar" y={21} width={W} height={5} fill="url(#kit-levels-ramp)" />
        {tri(3, ob, 26, "black", "Output black")}
        {tri(4, ow, 26, "white", "Output white")}
      </svg>
      <p className="caption kit-curve-caption">
        {levels || local ? `Levels: in ${Math.round(ib * 255)} · ${grey.toFixed(2)} · ${Math.round(iw * 255)}, out ${Math.round(ob * 255)} · ${Math.round(ow * 255)}` : ""}
      </p>
    </>
  );
}
