// The small chart under a goal's settings: the layer as it is now beside what the goal aims at.
// Sized to the panel row: one caption line with its key, a strip 40-48 px tall, the axis's two
// ends written inside it.
import { useEffect, useRef, useState } from "react";
import type { Objective } from "../protocol";
import { useApp, newGestureId } from "../state/store";
import { useWidth } from "../kit/useWidth";
import { helpAttrs } from "../kit";
import {
  channelPanels,
  chartWords,
  linePoints,
  mirrorShapes,
  pathOf,
  smoothPath,
  span,
  type GoalChartData,
} from "../kit/goalChart";
import { othersKey } from "../training";

const LINE_H = 48;
const BAR_H = 40;
const MIRROR_H = 64;
const FOOT = 11; // the end labels' strip at the bottom
const TOP = 3;
const PANEL_GAP = 8; // between a colour goal's channel panels

const EDGE_HELP =
  "How many pixels sit at each edge strength, flat to sharp: the target against the layer now. Structure compares edges and local contrast, not tones.";

const HELP: Record<GoalChartData["type"], string> = {
  histogram:
    "How many pixels sit at each level: the target against the layer now. Matching shapes mean matching tones.",
  channels:
    "How many pixels sit at each level of each channel: the target against the layer now. Matching shapes mean matching colours.",
  profile:
    "The average from the middle of the canvas out to its corners: what the vignette asks for against the layer now.",
  spectrum:
    "How much detail there is at each size: the target against the layer now. Only sizes between the handles count.",
  style:
    "How far the layer's texture is from the target's at each size, finest grain to largest shapes. Lower is closer.",
  layers:
    "How far each layer's weights have moved since the anchor was set. Strength holds them back.",
};

/** The last chart each goal had, so coming back to the section draws it at once (then asks again). */
const lastCharts = new Map<string, GoalChartData | null>();
export const rememberChart = (layerId: string, goalId: string, data: GoalChartData | null) => void lastCharts.set(`${layerId}/${goalId}`, data);

/** The chart's numbers from the engine, asked again whenever the goal, its target or the layer changes, and every second or so while the layer trains. */
function useGoalChart(layerId: string, o: Objective): GoalChartData | null {
  const key = useApp((s) =>
    JSON.stringify([
      o,
      s.doc!.canvas.width_px,
      s.doc!.canvas.height_px,
      s.anchors[layerId],
      s.renderKeys[layerId],
      othersKey(s.doc!, s.renderKeys, s.maskKeys, layerId),
    ]),
  );
  const training = useApp(
    (s) => s.training?.layer === layerId && s.training.status === "running",
  );
  const [data, setData] = useState<GoalChartData | null>(() => lastCharts.get(`${layerId}/${o.id}`) ?? null);
  useEffect(() => {
    let live = true;
    const got = (d: GoalChartData | null) => {
      rememberChart(layerId, o.id, d);
      setData(d);
    };
    let busy = false;
    const ask = () => {
      if (busy) return; // the engine is still answering the last one
      busy = true;
      fetch(`/api/layers/${layerId}/chart/${o.id}`)
        .then((r) => (r.ok ? r.json() : null))
        .then((d) => live && got(d))
        .catch(() => live && got(null))
        .finally(() => (busy = false));
    };
    const t = setTimeout(ask, 150);
    const again = training ? setInterval(ask, 1200) : 0;
    return () => {
      live = false;
      clearTimeout(t);
      if (again) clearInterval(again);
    };
  }, [layerId, o.id, key, training]);
  return data;
}

function Swatch({ kind }: { kind: "target" | "fill" | "layer" | "layer-fill" | "chans" }) {
  return <i className={`goal-chart-swatch goal-chart-swatch-${kind}`} />;
}

function Ends({
  ends,
  w,
  h,
}: {
  ends: [string, string];
  w: number;
  h: number;
}) {
  return (
    <>
      <text x={3} y={h - 3}>
        {ends[0]}
      </text>
      <text x={w - 3} y={h - 3} textAnchor="end">
        {ends[1]}
      </text>
    </>
  );
}

function Bars({ values, w, h }: { values: number[]; w: number; h: number }) {
  const step = w / Math.max(1, values.length);
  const bw = Math.min(28, step * 0.6);
  const base = h - FOOT;
  return (
    <>
      {values.map((v, i) => {
        const bh = Math.max(v > 0 ? 1 : 0, v * (base - TOP));
        return (
          <rect
            key={i}
            className="goal-chart-bar"
            x={i * step + (step - bw) / 2}
            y={base - bh}
            width={bw}
            height={bh}
            rx={1.5}
          />
        );
      })}
      <line className="goal-chart-base" x1={0} x2={w} y1={base} y2={base} />
    </>
  );
}

/** The two handles that set Detail's band: what lies outside them is dimmed. */
function Band({
  band,
  w,
  h,
  onChange,
}: {
  band: [number, number];
  w: number;
  h: number;
  onChange: (patch: Partial<Objective>, gesture?: string) => void;
}) {
  const drag = useRef<{ which: 0 | 1; g: string; left: number } | null>(null);
  const [local, setLocal] = useState<[number, number] | null>(null);
  const [lo, hi] = local ?? band;
  const set = (which: 0 | 1, v: number, g?: string) => {
    const next: [number, number] =
      which === 0
        ? [Math.max(0, Math.min(v, hi - 0.05)), hi]
        : [lo, Math.min(1, Math.max(v, lo + 0.05))];
    setLocal(next);
    onChange(
      which === 0
        ? { band_low: Math.round(next[0] * 100) / 100 }
        : { band_high: Math.round(next[1] * 100) / 100 },
      g,
    );
  };
  const handle = (which: 0 | 1, f: number) => {
    const at = Math.max(3, Math.min(w - 3, f * w)) / w; // kept whole at the ends
    return (
      <g
        className="goal-chart-handle"
        onPointerDown={(e) => {
          if (e.button !== 0) return;
          e.currentTarget.setPointerCapture(e.pointerId);
          drag.current = {
            which,
            g: newGestureId(),
            left: (
              e.currentTarget.ownerSVGElement as SVGSVGElement
            ).getBoundingClientRect().left,
          };
        }}
        onPointerMove={(e) => {
          const d = drag.current;
          if (d) set(d.which, (e.clientX - d.left) / w, d.g);
        }}
        onPointerUp={() => {
          drag.current = null;
          setLocal(null);
        }}
        onContextMenu={(e) => {
          e.preventDefault();
          onChange(which === 0 ? { band_low: 0 } : { band_high: 1 });
        }}
        {...helpAttrs(
          which === 0 ? "Coarsest" : "Finest",
          which === 0
            ? "The coarsest detail that counts."
            : "The finest detail that counts.",
          "Drag · Right-click resets",
        )}
      >
        <line x1={at * w} x2={at * w} y1={0} y2={h - FOOT} />
        <rect
          x={at * w - 2.5}
          y={(h - FOOT) / 2 - 6}
          width={5}
          height={12}
          rx={1.5}
        />
        <rect
          className="goal-chart-grip"
          x={at * w - 6}
          y={0}
          width={12}
          height={h - FOOT}
        />
      </g>
    );
  };
  return (
    <>
      <rect className="goal-chart-dim" x={0} y={0} width={lo * w} height={h} />
      <rect
        className="goal-chart-dim"
        x={hi * w}
        y={0}
        width={w - hi * w}
        height={h}
      />
      {handle(0, lo)}
      {handle(1, hi)}
    </>
  );
}

function Palette({ target, layer }: { target: string[]; layer: string[] }) {
  const strip = (colours: string[]) => (
    <div className="goal-chart-strip">
      {colours.map((c, i) => (
        <i key={i} style={{ background: c }} />
      ))}
    </div>
  );
  return (
    <div
      className="goal-chart-palette"
      {...helpAttrs(
        "Palette",
        "The target's colours over the layer's, darkest to lightest.",
      )}
    >
      <div className="kit-label">
        Palette<span>target over layer</span>
      </div>
      {strip(target)}
      {strip(layer)}
    </div>
  );
}

export function GoalChart({
  layerId,
  objective: o,
  onChange,
}: {
  layerId: string;
  objective: Objective;
  onChange: (patch: Partial<Objective>, gesture?: string) => void;
}) {
  const data = useGoalChart(layerId, o);
  const [ref, w] = useWidth<HTMLDivElement>(347);
  if (!data) return <div ref={ref} />;
  const words = chartWords(data);
  const bars = data.type === "style" || data.type === "layers";
  const mirrored = data.type === "histogram" || data.type === "channels";
  const h = bars ? BAR_H : mirrored ? MIRROR_H : LINE_H;
  let plot: JSX.Element | null = null;
  if (data.type === "channels") {
    // one small mirrored histogram per channel, side by side: the target (grey) above each middle
    // line, the layer in the channel's colour below it, the channel named underneath
    const mid = (h - FOOT) / 2 + 1;
    plot = (
      <>
        {channelPanels(data.series, w, PANEL_GAP).map((p) => {
          const { up, down } = mirrorShapes(p.target, p.layer, p.w, mid, mid - TOP);
          const close = `L${p.w} ${mid}L0 ${mid}Z`;
          return (
            <g key={p.of} className={`goal-chart-chan goal-chart-chan-${p.of}`} transform={`translate(${p.x.toFixed(1)} 0)`}>
              <path className="goal-chart-mirror-target" d={smoothPath(up) + close} />
              <path className="goal-chart-chan-layer" d={smoothPath(down) + close} />
              <line className="goal-chart-base" x1={0} x2={p.w} y1={mid} y2={mid} />
              <text x={p.w / 2} y={h - 3} textAnchor="middle">
                {p.label}
              </text>
            </g>
          );
        })}
      </>
    );
  } else if (data.type === "histogram") {
    // the target grows up from the middle line and the layer hangs below it: a match is a mirror image
    const mid = (h - FOOT) / 2 + 1;
    const { up, down } = mirrorShapes(data.target, data.layer, w, mid, mid - TOP);
    const close = `L${w} ${mid}L0 ${mid}Z`;
    plot = (
      <>
        <path className="goal-chart-mirror-target" d={smoothPath(up) + close} />
        <path className="goal-chart-mirror-layer" d={smoothPath(down) + close} />
        <line className="goal-chart-base" x1={0} x2={w} y1={mid} y2={mid} />
      </>
    );
  } else if (data.type === "style") {
    plot = data.gaps ? <Bars values={data.gaps} w={w} h={h} /> : null;
  } else if (data.type === "layers") {
    plot = <Bars values={data.values} w={w} h={h} />;
  } else {
    const [lo, hi] =
      data.type === "profile" ? [-0.04, 1.04] : span([data.target, data.layer]);
    const pts = (v: number[]) => linePoints(v, w, h - FOOT, lo, hi, TOP);
    const target = pts(data.target);
    plot = (
      <>
        <path className="goal-chart-target" d={pathOf(target)} />
        <path className="goal-chart-layer" d={pathOf(pts(data.layer))} />
        {data.type === "profile" && (
          <>
            <line
              className="goal-chart-mark"
              x1={data.edge * w}
              x2={data.edge * w}
              y1={0}
              y2={h - FOOT}
            />
            <text x={data.edge * w} y={h - 3} textAnchor="middle">
              edge
            </text>
          </>
        )}
        {data.type === "spectrum" && (
          <Band
            band={[o.band_low, o.band_high]}
            w={w}
            h={h}
            onChange={onChange}
          />
        )}
      </>
    );
  }
  return (
    <div ref={ref} className="kit-block goal-chart">
      {plot && (
        <div {...helpAttrs(words.caption, data.type === "histogram" && data.of === "edges" ? EDGE_HELP : HELP[data.type])}>
          <div className="kit-label">
            {words.caption}
            <span>
              {words.target && data.type === "channels" ? (
                <>
                  <Swatch kind="fill" />
                  {words.target} ▲
                  <Swatch kind="chans" />
                  layer ▼
                </>
              ) : words.target ? (
                <>
                  <Swatch kind={data.type === "histogram" ? "fill" : "target"} />
                  {words.target}
                  {data.type === "histogram" && " ▲"}
                  <Swatch kind={data.type === "histogram" ? "layer-fill" : "layer"} />
                  layer
                  {data.type === "histogram" && " ▼"}
                </>
              ) : (
                words.note
              )}
            </span>
          </div>
          <svg className="goal-chart-plot" width={w} height={h}>
            {plot}
            {data.type !== "channels" && <Ends ends={words.ends} w={w} h={h} />}
          </svg>
        </div>
      )}
      {data.type === "style" && (
        <Palette target={data.target} layer={data.layer} />
      )}
    </div>
  );
}
