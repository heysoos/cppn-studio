// The charts under a goal's settings: the layer as it is now beside what the goal aims at. Every
// one is the same: a caption with its key, a plot, the axis's two ends written under it, and the
// values at the pointer in the key.
import { useEffect, useRef, useState, type ReactNode } from "react";
import type { Objective } from "../protocol";
import { useApp, newGestureId } from "../state/store";
import { useWidth } from "../kit/useWidth";
import { helpAttrs } from "../kit";
import {
  areaShapes,
  channelPanels,
  chartsOf,
  chartWords,
  mirrorShapes,
  readingAt,
  smoothPath,
  span,
  TEXTURE_SIZES,
  type ChartWords,
  type GoalChartData,
  type Reading,
} from "../kit/goalChart";
import { keepAsking } from "../kit/keepAsking";
import { chartKey } from "../training";

const BAR_H = 50;
const MIRROR_H = 64;
const FOOT = 11; // the end labels' strip at the bottom
const BAR_FOOT = 14; // names under bars, clear of the line the bars stand on
const TOP = 3;
const PANEL_GAP = 8; // between a colour goal's channel panels
const READ = "Point to read values";

const EDGE_HELP = "How many pixels sit at each edge strength, flat to sharp. Structure compares edges and contrast, not tones.";

const HELP: Record<GoalChartData["type"], string> = {
  histogram: "How many pixels sit at each level, target against layer. Matching shapes mean matching tones.",
  channels: "How many pixels sit at each level of each channel, target against layer. Matching shapes mean matching colours.",
  profile: "The average from the middle of the canvas (0%) past its edges (100%) to the corners: asked for against now.",
  spectrum: "How strong the detail is at each size, target against layer. Only what is between the handles counts.",
  style: "How far the texture is from the target's at each size: 0 the same, 1 far. A size turned to 0 is dimmed.",
  weights: "How many weights have each value: the anchor's above, the layer's now below. A mirror image has not moved.",
  layers: "How far each layer's weights have moved from the anchor, as a share of their size. Strength holds them back.",
};
/** A histogram on a goal that compares something else: what it is there for. */
const TONES_HELP: Partial<Record<Objective["kind"], string>> = {
  style: "How many pixels sit at each level, target against layer: how much of the colouring has come across.",
  spectral: "How many pixels sit at each level, target against layer. For reference: Detail does not compare tones.",
};

/** The last chart each goal had, so coming back to the section draws it at once (then asks again). */
const lastCharts = new Map<string, GoalChartData | null>();
export const rememberChart = (layerId: string, goalId: string, data: GoalChartData | null) => void lastCharts.set(`${layerId}/${goalId}`, data);

/** The chart's numbers from the engine, asked again whenever the goal, its target or the layer changes, and every second or
 * so while the layer trains; or the engine's reason for having none (no target marked, a layer that is gone). */
function useGoalChart(layerId: string, o: Objective): { data: GoalChartData | null; none: string | null } {
  const key = useApp((s) => chartKey(s, layerId, o));
  const training = useApp(
    (s) => s.training?.layer === layerId && s.training.status === "running",
  );
  const [data, setData] = useState<GoalChartData | null>(() => lastCharts.get(`${layerId}/${o.id}`) ?? null);
  const [none, setNone] = useState<string | null>(null);
  useEffect(() => {
    const got = (d: GoalChartData | null, why: string | null = null) => {
      rememberChart(layerId, o.id, d);
      setData(d);
      setNone(why);
    };
    let stop = () => {};
    let busy = false;
    const ask = (wait: number) => {
      if (busy) return; // the engine is still answering the last one
      busy = true;
      stop = keepAsking(
        async () => {
          const r = await fetch(`/api/layers/${layerId}/chart/${o.id}`);
          const answer = await r.json();
          if (!r.ok) throw { why: answer.message ?? null };
          return answer as GoalChartData;
        },
        (d) => {
          busy = false;
          got(d);
        },
        (e) => {
          const { why } = e as { why?: string | null };
          if (why) got(null, why); // the engine's own answer; after a request that got lost the last chart stays
          if (!training) return;
          stop(); // the next asking is on its way anyway
          busy = false;
        },
        wait,
      );
    };
    ask(150);
    const again = training ? setInterval(() => ask(0), 1200) : 0;
    return () => {
      stop();
      if (again) clearInterval(again);
    };
  }, [layerId, o.id, key, training]);
  return { data, none };
}

type SwatchKind = "fill" | "layer-fill" | "chans";
function Swatch({ kind }: { kind: SwatchKind }) {
  return <i className={`goal-chart-swatch goal-chart-swatch-${kind}`} />;
}

/** The key: the target above ▲, the layer below ▼. While the pointer reads, each side's value stands
 * in its name's place, so the caption stays on its one line. */
function Key({ words, swatch, at }: { words: ChartWords; swatch: SwatchKind; at: Reading | null }) {
  if (!words.target) return at ? <b>{`${at.at}: ${at.layer}`}</b> : <>{words.note}</>;
  return (
    <>
      <Swatch kind="fill" />
      {at ? <b>{at.target}</b> : words.target} ▲
      <Swatch kind={swatch} />
      {at ? <b>{at.layer}</b> : (words.layer ?? "layer")} ▼
    </>
  );
}

/** The axis's two ends; the one the pointer's own label would cover steps aside. */
function Ends({ ends, w, h, at }: { ends: [string, string]; w: number; h: number; at: { x: number; text: string } | null }) {
  const x = at && Math.max(14, Math.min(w - 14, at.x));
  const room = (text: string) => text.length * 5.5 + (at ? at.text.length * 3 : 0) + 6;
  return (
    <>
      {(x === null || x > room(ends[0])) && (
        <text x={3} y={h - 3}>
          {ends[0]}
        </text>
      )}
      {(x === null || x < w - room(ends[1])) && (
        <text x={w - 3} y={h - 3} textAnchor="end">
          {ends[1]}
        </text>
      )}
      {at && (
        <text className="goal-chart-at" x={x!} y={h - 3} textAnchor="middle">
          {at.text}
        </text>
      )}
    </>
  );
}

/** Where the pointer reads: a line down the plot, never in the way of a handle. */
const Mark = ({ x, h }: { x: number; h: number }) => <line className="goal-chart-read" x1={x} x2={x} y1={0} y2={h - FOOT} />;

/** The caption, its key, and the plot. `onAt` hears where the pointer is, 0 to 1 across. */
function Frame({ caption, side, help, name = caption, w, h, onAt, children }: { caption: string; side: ReactNode; help: string; name?: string; w: number; h: number; onAt?: (f: number | null) => void; children?: ReactNode }) {
  return (
    <div className="goal-chart-one" {...helpAttrs(name, help, onAt && READ)}>
      <div className="kit-label">
        {caption}
        <span>{side}</span>
      </div>
      <svg className="goal-chart-plot" width={w} height={h} onPointerMove={(e) => onAt?.((e.clientX - e.currentTarget.getBoundingClientRect().left) / w)} onPointerLeave={() => onAt?.(null)}>
        {children}
      </svg>
    </div>
  );
}

/** The middle of a label `text` long, moved in just far enough to stay whole in a chart `w` wide. */
const within = (x: number, text: string, w: number) => Math.max(text.length * 2.8, Math.min(w - text.length * 2.8, x));

const MID = (MIRROR_H - FOOT) / 2 + 1;
const closed = (w: number) => `L${w} ${MID}L0 ${MID}Z`;

/** One mirrored histogram per channel, side by side: the target (grey) above each middle line, the
 * layer in the channel's colour below it, the channel named underneath. */
function Channels({ data, w, help }: { data: Extract<GoalChartData, { type: "channels" }>; w: number; help: string }) {
  const [f, setF] = useState<number | null>(null);
  const panels = channelPanels(data.series, w, PANEL_GAP);
  const x = f === null ? null : f * w;
  const over = x === null ? null : (panels.find((p) => x < p.x + p.w + PANEL_GAP / 2) ?? panels[panels.length - 1]);
  const at = over && x !== null ? readingAt({ type: "histogram", of: over.of, target: over.target, layer: over.layer }, (x - over.x) / over.w) : null;
  const words = chartWords(data);
  return (
    <Frame caption={words.caption} side={<Key words={words} swatch="chans" at={at} />} help={help} w={w} h={MIRROR_H} onAt={setF}>
      {panels.map((p) => {
        const { up, down } = mirrorShapes(p.target, p.layer, p.w, MID, MID - TOP);
        return (
          <g key={p.of} className={`goal-chart-chan goal-chart-chan-${p.of}`} transform={`translate(${p.x.toFixed(1)} 0)`}>
            <path className="goal-chart-mirror-target" d={smoothPath(up) + closed(p.w)} />
            <path className="goal-chart-chan-layer" d={smoothPath(down) + closed(p.w)} />
            <line className="goal-chart-base" x1={0} x2={p.w} y1={MID} y2={MID} />
            {p === over && at && <Mark x={(at.index / (at.count - 1)) * p.w} h={MIRROR_H} />}
            <text className={p === over && at ? "goal-chart-at" : undefined} x={p === over && at ? within(p.x + p.w / 2, `${p.label} ${at.at}`, w) - p.x : p.w / 2} y={MIRROR_H - 3} textAnchor="middle">
              {p === over && at ? `${p.label} ${at.at}` : p.label}
            </text>
          </g>
        );
      })}
    </Frame>
  );
}

/** The target growing up from the middle line and the layer hanging below it: a match is a mirror
 * image. Histograms each to their own peak; a spectrum and a profile both on one scale. */
function Mirror({ data, w, help, onChange }: { data: Extract<GoalChartData, { type: "histogram" | "weights" | "spectrum" | "profile" }>; w: number; help: string; onChange: (patch: Partial<Objective>, gesture?: string) => void }) {
  const [f, setF] = useState<number | null>(null);
  const at = f === null ? null : readingAt(data, f);
  const words = chartWords(data);
  const counts = data.type === "histogram" || data.type === "weights";
  const [lo, hi] = data.type === "profile" ? [0, 1] : counts ? [0, 0] : span([data.target, data.layer]);
  const { up, down } = counts ? mirrorShapes(data.target, data.layer, w, MID, MID - TOP) : areaShapes(data.target, data.layer, w, MID, MID - TOP, lo, hi);
  const x = at && (at.index / Math.max(1, at.count - 1)) * w;
  const edge = data.type === "profile" ? data.edge * w : null;
  return (
    <Frame caption={words.caption} side={<Key words={words} swatch="layer-fill" at={at} />} help={help} w={w} h={MIRROR_H} onAt={setF}>
      <path className="goal-chart-mirror-target" d={smoothPath(up) + closed(w)} />
      <path className="goal-chart-mirror-layer" d={smoothPath(down) + closed(w)} />
      <line className="goal-chart-base" x1={0} x2={w} y1={MID} y2={MID} />
      {edge !== null && (
        <>
          <line className="goal-chart-mark" x1={edge} x2={edge} y1={0} y2={MIRROR_H - FOOT} />
          {(x === null || Math.abs(x - edge) > 28) && (
            <text x={edge} y={MIRROR_H - 3} textAnchor="middle">
              edge
            </text>
          )}
        </>
      )}
      {x !== null && <Mark x={x} h={MIRROR_H} />}
      {data.type === "spectrum" && <Band band={data.band} w={w} h={MIRROR_H} onChange={onChange} />}
      <Ends ends={words.ends} w={w} h={MIRROR_H} at={at && { x: x!, text: at.at }} />
    </Frame>
  );
}

/** A bar for each size of texture or layer of the network, named under it. */
function BarChart({ data, w, help, off, lit, onLit }: { data: Extract<GoalChartData, { type: "style" | "layers" }>; w: number; help: string; off?: (i: number) => boolean; lit?: number | null; onLit?: (i: number | null) => void }) {
  const [f, setF] = useState<number | null>(null);
  const layers = data.type === "layers";
  const values = layers ? data.values : (data.gaps ?? []);
  const names = layers ? data.names : TEXTURE_SIZES.map((s) => s.label);
  const at = f !== null ? readingAt(data, f) : lit != null ? readingAt(data, (lit + 0.5) / Math.max(1, values.length)) : null;
  const words = chartWords(data);
  // moved weights against the layer that moved most, so a small change still shows; a texture's difference is 0 to 1
  const most = layers ? Math.max(0.001, ...values) : 1;
  const step = w / Math.max(1, names.length);
  const bw = Math.min(28, step * 0.6);
  const base = BAR_H - BAR_FOOT;
  // every name in full, else the number alone, else as many of those as fit
  const short = step < 44;
  const every = Math.max(1, Math.ceil(22 / step));
  return (
    <Frame
      caption={words.caption}
      side={values.length ? <Key words={words} swatch="layer-fill" at={at} /> : "needs the style model"}
      help={help}
      w={w}
      h={BAR_H}
      onAt={(v) => {
        setF(v);
        onLit?.(v === null ? null : (readingAt(data, v)?.index ?? null));
      }}
    >
      {names.map((name, i) => {
        const v = values[i] ?? 0;
        const bh = Math.max(v > 0 ? 1 : 0, (v / most) * (base - TOP));
        const here = at?.index === i;
        return (
          <g key={name} className="goal-chart-column" data-off={off?.(i) || undefined}>
            {here && <rect className="goal-chart-here" x={i * step} y={0} width={step} height={base} />}
            <rect className="goal-chart-bar" x={i * step + (step - bw) / 2} y={base - bh} width={bw} height={bh} rx={1.5} />
            {(i % every === 0 || i === names.length - 1) && (
              <text className={here ? "goal-chart-at" : undefined} x={(i + 0.5) * step} y={BAR_H - 3} textAnchor="middle">
                {short ? name.replace("Layer ", "").replace("Fourier", "F") : name}
              </text>
            )}
          </g>
        );
      })}
      <line className="goal-chart-base" x1={0} x2={w} y1={base} y2={base} />
    </Frame>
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

/** The six colours a Style goal's target and the layer are made of, in equal shares of their pixels. */
function MainColours({ target, layer, off }: { target: string[]; layer: string[]; off: boolean }) {
  const [at, setAt] = useState<number | null>(null);
  const strip = (colours: string[]) => (
    <div className="goal-chart-strip">
      {colours.map((c, i) => (
        <i key={i} style={{ background: c }} />
      ))}
    </div>
  );
  return (
    <div
      className="goal-chart-one goal-chart-colours"
      data-off={off || undefined}
      onPointerMove={(e) => {
        const r = e.currentTarget.getBoundingClientRect();
        setAt(Math.max(0, Math.min(target.length - 1, Math.floor(((e.clientX - r.left) / r.width) * target.length))));
      }}
      onPointerLeave={() => setAt(null)}
      {...helpAttrs("Main colours", "The pixels sorted dark to light in six equal shares, each share's mean colour: the target's over the layer's.", READ)}
    >
      <div className="kit-label">
        Main colours
        <span>{at !== null ? `target ${target[at]}, layer ${layer[at]}` : off ? "not compared" : "target over layer"}</span>
      </div>
      {strip(target)}
      {strip(layer)}
    </div>
  );
}

/** The charts a goal will have, before the engine has answered: their frames keep the card from growing. */
function waiting(o: Objective): { caption: string; h: number }[] {
  const tones = (colour: boolean) => ({ caption: colour ? "RGB histogram" : "Brightness histogram", h: MIRROR_H });
  if (o.kind === "anchor") return [{ caption: "Weight histogram", h: MIRROR_H }, { caption: "Weight change by layer", h: BAR_H }];
  if (o.kind === "style") return [tones(o.style_colour > 0), { caption: "Texture difference", h: BAR_H }];
  if (o.kind === "spectral") return [...(o.spectrum === "slope" ? [] : [tones(o.spectrum_colour)]), { caption: "Power by detail size", h: MIRROR_H }];
  return [];
}

export function GoalChart({
  layerId,
  objective: o,
  onChange,
  size,
  onSize,
}: {
  layerId: string;
  objective: Objective;
  onChange: (patch: Partial<Objective>, gesture?: string) => void;
  /** The size of texture pointed at, here or on its setting. */
  size?: number | null;
  onSize?: (i: number | null) => void;
}) {
  const { data, none } = useGoalChart(layerId, o);
  const [ref, w] = useWidth<HTMLDivElement>(347);
  if (!data) {
    const file = o.kind === "image" && o.source === "image";
    const frames = none ? [] : waiting(o);
    if (file || (!none && !frames.length)) return <div ref={ref} />;
    return (
      <div ref={ref} className="kit-block goal-chart">
        {none && <p className="caption">{none[0].toUpperCase() + none.slice(1)}.</p>}
        {frames.map((f) => (
          <Frame key={f.caption} caption={f.caption} side="" help="Waiting for the engine." w={w} h={f.h} />
        ))}
      </div>
    );
  }
  return (
    <div ref={ref} className="kit-block goal-chart">
      {chartsOf(data).map((c) => {
        const help = (c.type === "histogram" || c.type === "channels") && TONES_HELP[o.kind] ? TONES_HELP[o.kind]! : c.type === "histogram" && c.of === "edges" ? EDGE_HELP : HELP[c.type];
        if (c.type === "channels") return <Channels key={c.type} data={c} w={w} help={help} />;
        if (c.type === "layers") return <BarChart key={c.type} data={c} w={w} help={help} />;
        if (c.type === "style") return <BarChart key={c.type} data={c} w={w} help={help} off={(i) => o.style_weights[i] === 0} lit={size} onLit={onSize} />;
        // the band is the document's, not the chart's: a handle must follow the hand, not the engine's last answer
        return <Mirror key={c.type} data={c.type === "spectrum" ? { ...c, band: [o.band_low, o.band_high] } : c} w={w} help={help} onChange={onChange} />;
      })}
      {data.type === "style" && <MainColours target={data.target} layer={data.layer} off={o.style_colour === 0} />}
    </div>
  );
}
