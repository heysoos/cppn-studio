// Training a CPPN layer: what to aim for, how fast to learn, and a live view of the losses.
// Settings are ordinary document edits; the engine re-reads them every few milliseconds, so
// everything here can be changed while a run is going.
import type { CSSProperties, PointerEvent as RPointerEvent, ReactNode, RefObject } from "react";
import { useEffect, useRef, useState } from "react";
import { chooseImage, send } from "../net/socket";
import { othersThan } from "../layers/tree";
import { DEFAULT_TRAIN, trainOf, type CPPNLayer, type HistoryRow, type MapFeature, type Objective, type RegulariserKind, type TrainEvent, type TrainSpec } from "../protocol";
import { shownLosses } from "../kit/lastLosses";
import { EVENT_KINDS, eventMarks, markHelp, rateSteps, type EventMark } from "../kit/events";
import { CHART_FULL, lossAxis, panView, pinnedHeight, shownSteps, wheelZooms, zoomView, type ChartView } from "../kit/chartView";
import { channelChoices, toggleChannel, trainedChannels } from "../channels";
import { useApp } from "../state/store";
import { Button, IconButton, NumberField, Pair, Section, Segmented, Select, Slider, Toggle } from "./controls";
import { DetailIcon, FadeIcon, FalloffIcon, ImageIcon, L1Icon, L2Icon, LayerIcon, MapIcon, NeuronsIcon, OriginalIcon, PixelsIcon, RailGoalsIcon, RailLearningIcon, RailOptimiserIcon, RailSamplingIcon, RailWarmupIcon, RangeIcon, SmoothIcon, StyleIcon, TargetIcon, TrashIcon, WiringIcon } from "./icons";
import { Rail } from "./Rail";
import { useWidth } from "../kit/useWidth";
import { lrPlan, type LrInput } from "../kit/lr";
import { coarseSize, trainingGrid } from "../kit/coarse";
import { aimKey, maxPoints, othersKey, shownPoints, storedPoints } from "../training";
import { fromDoc, shapeFrom, type Frac, type Patches } from "../patches";
import { PatchStrip, usePatches } from "./PatchStrip";
import { GoalChart } from "./GoalChart";
import { OptimiserSettings } from "./OptimiserSettings";
import { TEXTURE_SIZES } from "../kit/goalChart";
import { fitBox } from "../kit/fitBox";
import { keepAsking, usePicture } from "../kit/keepAsking";
import { GradChart } from "./GradChart";
import { KeepColourFixed, RatesLink, RatesMark } from "./RatesLink";
import { gridDots, recallSamples, rememberSamples, samplingHint, type Samples } from "../kit/samples";
import { afterRemove, selectedGoal } from "../kit/goals";
import { AnchorIcon, Bars, Block, CheckedPicture, Choice, FadeProfile, helpAttrs, IconRow, Setting } from "../kit";
import { TRAIN } from "../settings/train";
import { needsGrid } from "../effects/catalogue";
import { aimsAtFile, asksForSomething, CATEGORIES, describeObjective, goalBadge, goalItem, goalName, isRegulariser, MAP_FEATURES, METHODS, mixAmount, mixLine, mixOf, OBJECTIVE, OTHER_GOALS, readsEdges, REGULARISER_GOALS, SOURCES, weightBar, type AddItem, type GoalBadge, type GoalMethod, type GoalSource } from "../settings/objectives";

const title = goalName;

const SOURCE_ICONS: Record<GoalSource, () => JSX.Element> = { image: ImageIcon, layers: TargetIcon, layer: LayerIcon, original: OriginalIcon };
export const OTHER_ICONS = [FadeIcon, FalloffIcon, () => <AnchorIcon />];
export const REGULARISER_ICONS: Record<RegulariserKind, () => JSX.Element> = { range: RangeIcon, smooth: SmoothIcon, l1: L1Icon, l2: L2Icon, neurons: NeuronsIcon, wiring: WiringIcon };
const METHOD_ICONS: Record<GoalMethod, () => JSX.Element> = { pixels: PixelsIcon, style: StyleIcon, detail: DetailIcon, map: MapIcon };
// a goal tile's corner badge; the anchor has its own mark on the other corner
const BADGE_ICONS: Record<Exclude<GoalBadge, "anchor">, () => JSX.Element> = { ...SOURCE_ICONS, style: StyleIcon, detail: DetailIcon, map: MapIcon, vignette: FadeIcon, falloff: FalloffIcon };

const SERIES = 6;

function cssVar(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function fmt(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "–";
  return Math.abs(value) >= 100 || Math.abs(value) < 0.001 ? value.toExponential(2) : value.toPrecision(3);
}

/** A step size of 1, 2 or 5 times a power of ten that gives about `count` steps across `span`. */
function niceStep(span: number, count: number): number {
  const raw = Math.max(span, 1) / count;
  const pow = 10 ** Math.floor(Math.log10(raw));
  const unit = raw / pow;
  return (unit < 1.5 ? 1 : unit < 3.5 ? 2 : unit < 7.5 ? 5 : 10) * pow;
}

function short(step: number): string {
  return step >= 10000 ? `${+(step / 1000).toFixed(1)}k` : String(step);
}

/**
 * Loss against step on a log scale: the total, and each objective's own (unweighted) loss.
 * Vertical marks show where the learning rate changed, by decay or by hand. Hover to read a step.
 * Under it, a strip marks where settings were changed during the run, coloured by kind.
 * Ctrl+wheel zooms into the steps around the pointer, dragging moves along the run, and a middle- or
 * right-click shows the whole run again. Zoomed at the end, the chart follows a run going on.
 */
function LossChart({ history, objectives, events, height }: { history: HistoryRow[]; objectives: Objective[]; events: TrainEvent[]; height: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const theme = useApp((s) => s.theme);
  const [hover, setHover] = useState<number | null>(null); // x in CSS pixels
  const [readout, setReadout] = useState<HistoryRow | null>(null);
  const [pointed, setPointed] = useState<EventMark | null>(null); // the strip's mark under the pointer
  const pad = { l: 40, r: 8, t: 14, b: 20 };
  const [stripRef, stripWidth] = useWidth<HTMLDivElement>();
  const drawn = history.length >= 2;
  const first = drawn ? history[0][0] : 0;
  const last = drawn ? history[history.length - 1][0] : 1;
  const [view, setView] = useState<ChartView>(null);
  useEffect(() => setView(null), [first]); // another layer's chart, or a run started over
  const { x0, x1, follow } = shownSteps(view, first, last);
  const shown = view ? events.filter((e) => e.step >= x0 && (follow || e.step <= x1)) : events;
  const marks = drawn ? eventMarks(shown, x0, x1, pad.l, stripWidth - pad.r) : [];
  // Ctrl+wheel zooms around the step under the pointer; a plain wheel scrolls the panel
  const boxRef = useRef<HTMLDivElement>(null);
  const span = useRef({ first, last, x0, x1 });
  span.current = { first, last, x0, x1 };
  useEffect(() => {
    const box = boxRef.current;
    if (!box) return;
    const wheel = (e: WheelEvent) => {
      const canvas = ref.current;
      const { first, last, x0, x1 } = span.current;
      if (!canvas || last - first < 2 || !wheelZooms(e)) return;
      e.preventDefault();
      const r = canvas.getBoundingClientRect();
      const t = Math.min(Math.max((e.clientX - r.left - pad.l) / Math.max(r.width - pad.l - pad.r, 1), 0), 1);
      const delta = e.deltaMode === 1 ? e.deltaY * 33 : e.deltaY;
      setView((v) => zoomView(v, first, last, x0 + t * (x1 - x0), Math.exp(delta * 0.002)));
    };
    box.addEventListener("wheel", wheel, { passive: false });
    return () => box.removeEventListener("wheel", wheel);
  }, []); // eslint-disable-line react-hooks/exhaustive-deps
  const drag = useRef<{ x: number; view: ChartView } | null>(null);
  const kinds = (Object.keys(EVENT_KINDS) as (keyof typeof EVENT_KINDS)[]).filter((k) => events.some((e) => e.kind === k));

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    const g = canvas.getContext("2d")!;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    const faint = cssVar("--c-ink-faint");
    const line = cssVar("--c-line-soft");
    const accent = cssVar("--c-accent");
    g.font = `${cssVar("--fs-small")} ${cssVar("--font-ui")}`;
    g.fillStyle = faint;
    g.lineWidth = 1;
    if (history.length < 2) {
      g.textAlign = "center";
      g.fillText("Loss", w / 2, h / 2);
      setReadout(null);
      return;
    }
    const series: { colour: string; value: (row: HistoryRow) => number | undefined; width: number }[] = [
      { colour: cssVar("--c-ink"), value: (row) => row[1], width: 1.6 },
      ...objectives.map((o, i) => ({ colour: cssVar(`--c-series-${(i % SERIES) + 1}`), value: (row: HistoryRow) => row[2][o.id], width: 1.1 })),
    ];
    // the rows in view, and one either side so the lines run to the edges
    const from = Math.max(0, history.findIndex((row) => row[0] >= x0) - 1);
    let to = history.length;
    for (let i = from; i < history.length; i++) if (history[i][0] > x1) { to = i + 1; break; }
    const rows = history.slice(from, to);
    const inView = rows.filter((row) => row[0] >= x0 && row[0] <= x1);
    let lo = Infinity;
    let hi = -Infinity;
    for (const row of inView.length ? inView : rows) {
      for (const s of series) {
        const v = s.value(row);
        if (v !== undefined && v > 0 && Number.isFinite(v)) {
          lo = Math.min(lo, v);
          hi = Math.max(hi, v);
        }
      }
    }
    if (!Number.isFinite(lo)) return;
    const l0 = Math.floor(Math.log10(lo));
    let l1 = Math.ceil(Math.log10(hi));
    if (l1 === l0) l1 += 1;
    const left = pad.l;
    const right = w - pad.r;
    const top = pad.t;
    const bottom = h - pad.b;
    const X = (step: number) => left + ((step - x0) / (x1 - x0)) * (right - left);
    const Y = (v: number) => top + (1 - (Math.log10(v) - l0) / (l1 - l0)) * (bottom - top);
    const crisp = (v: number) => Math.round(v) + 0.5;

    // loss axis: a line per decade, labelled as often as fits; short marks at 2..9 in between.
    // As the chart shrinks the labels get smaller and fewer, so they never overlap.
    const axis = lossAxis(l0, l1, bottom - top);
    const uiFont = g.font;
    g.font = `${axis.font}px ${cssVar("--font-ui")}`;
    g.textAlign = "right";
    g.textBaseline = "middle";
    for (let e = l0; e <= l1; e++) {
      const y = crisp(Y(10 ** e));
      g.strokeStyle = line;
      g.beginPath();
      g.moveTo(left, y);
      g.lineTo(right, y);
      g.stroke();
      if (axis.decades.includes(e)) g.fillText(`1e${e}`, left - 6, y);
      if (e === l1) break;
      g.strokeStyle = faint;
      for (let m = 2; m <= 9; m++) {
        if (!axis.ticks && (m !== 5 || (bottom - top) / (l1 - l0) < 12)) continue;
        const ym = crisp(Y(m * 10 ** e));
        g.beginPath();
        g.moveTo(left - (m === 5 ? 4 : 2), ym);
        g.lineTo(left, ym);
        g.stroke();
        if (axis.halves && (m === 2 || m === 5)) g.fillText(`${m}e${e}`, left - 6, ym);
      }
    }
    g.font = uiFont;

    // step axis: labelled marks at round steps, four short marks between each pair
    const major = niceStep(x1 - x0, Math.max(2, Math.floor((right - left) / 56)));
    const minor = major / 5;
    g.textBaseline = "top";
    g.textAlign = "center";
    for (let step = Math.ceil(x0 / minor) * minor; step <= x1 + 1e-6; step += minor) {
      const isMajor = Math.abs(step / major - Math.round(step / major)) < 1e-6;
      const x = crisp(X(step));
      g.strokeStyle = faint;
      g.beginPath();
      g.moveTo(x, bottom);
      g.lineTo(x, bottom + (isMajor ? 5 : 2));
      g.stroke();
      if (isMajor && x > left + 8 && x < right - 8) g.fillText(short(Math.round(step)), x, bottom + 6);
    }
    g.strokeStyle = faint;
    g.beginPath();
    g.moveTo(crisp(left), top);
    g.lineTo(crisp(left), crisp(bottom));
    g.lineTo(right, crisp(bottom));
    g.stroke();

    // where the layer's learning rates (per column, neuron or weight) were changed: a tick on the step axis
    g.strokeStyle = accent;
    g.lineWidth = 2;
    for (const step of rateSteps(events)) {
      if (step < x0 || step > x1) continue;
      const x = crisp(X(step));
      g.beginPath();
      g.moveTo(x, bottom - 6);
      g.lineTo(x, bottom);
      g.stroke();
    }
    g.lineWidth = 1;

    // where the learning rate changed: every jump, and a smooth schedule (warmup, cosine) only
    // where it has moved a quarter since the last mark; labels only where they fit
    g.textBaseline = "alphabetic";
    g.font = `${axis.font}px ${cssVar("--font-ui")}`;
    let lastLabel = -Infinity; // the right edge of the last label
    let marked = history[Math.max(from, 1) - 1][3];
    for (let i = Math.max(from, 1); i < to; i++) {
      const before = history[i - 1][3];
      const now = history[i][3];
      if (before === undefined || now === undefined || Math.abs(now - before) <= 1e-12 * Math.abs(before)) continue;
      const jump = Math.abs(now - before) > 0.05 * Math.abs(before);
      const moved = marked === undefined || Math.abs(now - marked) >= 0.25 * Math.abs(marked);
      if (!moved && !(jump && i > 1 && history[i - 2][3] === before)) continue;
      marked = now;
      if (history[i][0] < x0 || history[i][0] > x1) continue;
      const x = crisp(X(history[i][0]));
      g.strokeStyle = accent;
      g.globalAlpha = 0.55;
      g.setLineDash([2, 3]);
      g.beginPath();
      g.moveTo(x, top);
      g.lineTo(x, bottom);
      g.stroke();
      g.setLineDash([]);
      g.globalAlpha = 1;
      const text = `lr ${fmt(now)}`;
      const tw = g.measureText(text).width;
      const flip = x + 3 + tw > right;
      const x0Label = flip ? x - 3 - tw : x + 3;
      if (x0Label > lastLabel + 6) {
        g.fillStyle = accent;
        g.textAlign = "left";
        g.fillText(text, x0Label, top - 3);
        g.fillStyle = faint;
        lastLabel = x0Label + tw;
      }
    }

    g.save();
    g.beginPath();
    g.rect(left, top - 2, right - left, bottom - top + 4);
    g.clip();
    for (const s of [...series].reverse()) {
      g.strokeStyle = s.colour;
      g.lineWidth = s.width;
      g.beginPath();
      let pen = false;
      for (const row of rows) {
        const v = s.value(row);
        if (v === undefined || !(v > 0)) {
          pen = false;
          continue;
        }
        if (pen) g.lineTo(X(row[0]), Y(v));
        else g.moveTo(X(row[0]), Y(v));
        pen = true;
      }
      g.stroke();
    }
    g.restore();

    // the steps of the event mark under the pointer
    if (pointed) {
      g.strokeStyle = cssVar(`--c-event-${pointed.kinds[0]}`);
      g.lineWidth = 1.5;
      for (const step of new Set(pointed.events.map((e) => e.step))) {
        if (step < x0 && view) continue;
        const x = crisp(X(Math.min(Math.max(step, x0), x1)));
        g.beginPath();
        g.moveTo(x, top);
        g.lineTo(x, bottom);
        g.stroke();
      }
      g.lineWidth = 1;
    }

    // the step under the pointer
    if (hover !== null && hover >= left && hover <= right) {
      const want = x0 + ((hover - left) / (right - left)) * (x1 - x0);
      const pool = inView.length ? inView : rows;
      let best = pool[0];
      for (const row of pool) if (Math.abs(row[0] - want) < Math.abs(best[0] - want)) best = row;
      const x = crisp(X(best[0]));
      g.strokeStyle = cssVar("--c-ink-dim");
      g.lineWidth = 1;
      g.beginPath();
      g.moveTo(x, top);
      g.lineTo(x, bottom);
      g.stroke();
      for (const s of series) {
        const v = s.value(best);
        if (v === undefined || !(v > 0)) continue;
        g.fillStyle = s.colour;
        g.beginPath();
        g.arc(X(best[0]), Y(v), axis.dot, 0, Math.PI * 2);
        g.fill();
      }
      setReadout(best);
    } else setReadout(null);
  }, [history, objectives, events, theme, hover, pointed, x0, x1, height]); // eslint-disable-line react-hooks/exhaustive-deps

  const zoomed = view !== null && drawn;
  return (
    <div ref={boxRef} className="loss-box">
      <canvas
        ref={ref}
        className="loss-chart"
        style={{ height }}
        data-zoomed={zoomed || undefined}
        data-dragging={drag.current ? true : undefined}
        onPointerDown={(e) => {
          if (e.button === 1) {
            e.preventDefault(); // no autoscroll: the middle button shows the whole run
            setView(null);
          } else if (e.button === 0 && zoomed) {
            drag.current = { x: e.clientX, view };
            e.currentTarget.setPointerCapture(e.pointerId);
          }
        }}
        onPointerMove={(e) => {
          const d = drag.current;
          if (d) {
            const width = Math.max(e.currentTarget.clientWidth - pad.l - pad.r, 1);
            setView(panView(d.view, first, last, (-(e.clientX - d.x) / width) * (x1 - x0)));
          }
          setHover(e.clientX - e.currentTarget.getBoundingClientRect().left);
        }}
        onPointerUp={() => (drag.current = null)}
        onPointerCancel={() => (drag.current = null)}
        onPointerLeave={() => setHover(null)}
        onContextMenu={(e) => {
          e.preventDefault();
          setView(null);
        }}
        {...helpAttrs("Losses", "Loss of each goal per step; lower is closer. Dashed lines: learning rate. Ticks: layer rates.", "Point to read a step · `Ctrl`+wheel zooms · Drag moves along the run · Right-click shows it all")}
      />
      <div ref={stripRef} className="kit-events" {...helpAttrs("Changes", "Where settings were changed during the run. Point at a mark to read what changed.")}>
        {marks.map((m) => {
          const help = markHelp(m);
          return (
            <span
              key={`${m.events[0].step}-${m.events[0].key}`}
              className="kit-event"
              style={{ left: m.x }}
              onPointerEnter={() => setPointed(m)}
              onPointerLeave={() => setPointed(null)}
              {...helpAttrs(help.title, help.text)}
            >
              {m.kinds.map((k) => (
                <b key={k} style={{ background: EVENT_KINDS[k].colour }} />
              ))}
            </span>
          );
        })}
      </div>
      <div className="legend">
        {pointed ? (
          <span className="kit-event-read">
            <b>{markHelp(pointed).title}</b> {markHelp(pointed).text}
          </span>
        ) : readout ? (
          <>
            <span>
              Step <b>{readout[0]}</b>
            </span>
            <span>Total {fmt(readout[1])}</span>
            {readout[3] !== undefined && <span>lr {fmt(readout[3])}</span>}
          </>
        ) : (
          zoomed && <span className="legend-caption">{`Steps ${short(Math.round(x0))}–${short(Math.round(x1))} of ${short(last)}${follow ? ", following the run" : ""}`}</span>
        )}
      </div>
      {kinds.length > 0 && (
        <div className="kit-legend kit-events-legend">
          {kinds.map((k) => (
            <span key={k}>
              <b style={{ background: EVENT_KINDS[k].colour }} />
              {EVENT_KINDS[k].name}
            </span>
          ))}
        </div>
      )}
    </div>
  );
}

/** The engine's answer to an address, or an error. */
async function answered<T>(url: string): Promise<T> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${r.status}`);
  return r.json();
}

const assetSizes = new Map<string, { width: number; height: number }>();

/** The target image's own size in pixels (asked from the engine once per image). */
function useAssetSize(asset: string | null): { width: number; height: number } | null {
  const [size, setSize] = useState(asset ? (assetSizes.get(asset) ?? null) : null);
  useEffect(() => {
    setSize(asset ? (assetSizes.get(asset) ?? null) : null);
    if (!asset || assetSizes.has(asset)) return;
    return keepAsking(
      () => answered<{ width: number; height: number }>(`/api/assets/${asset}/info`),
      (info) => {
        assetSizes.set(asset, info);
        setSize(info);
      },
      () => {},
    );
  }, [asset]);
  return size;
}

const FIT_CSS = { cover: "cover", contain: "contain", stretch: "fill" } as const;
const FIT_TEXT = {
  cover: "fills the canvas; what overflows is cut off",
  contain: "fits inside the canvas; the bars are not trained",
  stretch: "is stretched to the canvas shape",
} as const;

/** The picture box at the top of a goal's card: the canvas to shape, and the grid the layer trains on. */
function useGoalBox() {
  const canvas = useApp((s) => s.doc!.canvas);
  const resolution = useApp((s) => {
    const layer = s.doc!.layers.find((l) => l.id === s.selectedId);
    return layer?.kind === "cppn" ? (layer.train?.resolution ?? DEFAULT_TRAIN.resolution) : DEFAULT_TRAIN.resolution;
  });
  const aspect = canvas.width_px / canvas.height_px;
  const { w: gridW, h: gridH } = trainingGrid(resolution, aspect);
  const box = fitBox(aspect, 132, 76);
  return { canvas, gridW, gridH, boxW: box.w, boxH: box.h };
}

/** A Style goal's target as it is compared: enlarged by Scale, its colour turned down by Colour. */
function styleLook(o: Objective): CSSProperties | undefined {
  if (o.kind !== "style") return undefined;
  return { transform: `scale(${o.style_scale})`, filter: `grayscale(${1 - o.style_colour})` };
}

/** The square a texture size looks at at once, on the target: shown while that size is pointed at. */
function TexturePatch({ size, boxW, boxH, gridW }: { size: number | null; boxW: number; boxH: number; gridW: number }) {
  if (size === null) return null;
  const side = (TEXTURE_SIZES[size].px / gridW) * boxW;
  return <i className="goal-patch" style={{ width: Math.min(side, boxW - 2), height: Math.min(side, boxH - 2) }} />;
}

/** The canvas, to shape, with the image placed on it the way training will see it. */
function Placement({ objective: o, onReplace, size: texture }: { objective: Objective; onReplace: () => void; size: number | null }) {
  const { canvas, gridW, gridH, boxW, boxH } = useGoalBox();
  const size = useAssetSize(o.asset);
  return (
    <div className="placement" {...helpAttrs("Placement", `The frame is your canvas. The image ${FIT_TEXT[o.fit]}.`)}>
      <button type="button" className="placement-canvas" style={{ width: boxW, height: boxH }} onClick={onReplace} title="Choose a different image">
        <EnginePicture src={`/api/assets/${o.asset}/thumb?size=256`} style={{ objectFit: FIT_CSS[o.fit], ...styleLook(o) }} />
        <TexturePatch size={texture} boxW={boxW} boxH={boxH} gridW={gridW} />
      </button>
      <dl className="placement-facts">
        <dt>Image</dt>
        <dd>{size ? `${size.width} × ${size.height}` : "…"}</dd>
        <dt>Canvas</dt>
        <dd>
          {canvas.width_px} × {canvas.height_px}
        </dd>
        <dt>Trains at</dt>
        <dd>
          {gridW} × {gridH}
        </dd>
      </dl>
    </div>
  );
}

/** A picture from the engine; where the engine has none, `empty` says so. */
function EnginePicture({ src, empty, style, className }: { src: string; empty?: string; style?: CSSProperties; className?: string }) {
  const { url, failed } = usePicture(src);
  return (
    <>
      {url && <img className={className} src={url} data-src={src} alt="" style={style} />}
      {failed && empty && <span className="goal-pic-empty">{empty}</span>}
    </>
  );
}

/** The top of a goal's card where the target is not an image file: what is aimed at in the same box
 * Image has, the same facts beside it, and what can be done with it. */
function GoalPicture({ layerId, objective: o, size }: { layerId: string; objective: Objective; size: number | null }) {
  const { canvas, gridW, gridH, boxW, boxH } = useGoalBox();
  const src = useAimSrc(layerId, o, 256, "plain");
  const setTargetView = useApp((s) => s.setTargetView);
  const layers = useApp((s) => s.doc!.layers);
  const kept = useApp((s) => !!s.anchors[layerId]);
  const original = o.kind === "anchor" || o.source === "original";
  const falloff = o.kind === "spectral" && o.source === "image";
  const targets = layers.filter((l) => l.target && l.id !== layerId);
  const pixels = o.kind === "image";
  const raw = pixels || o.kind === "map" ? "" : " Its colours are compared at full strength, see-through or not.";
  const [name, help] =
    o.kind === "anchor"
      ? ["Original", "The picture the anchor's weights make. The goal compares the weights, not the pictures."]
      : original
        ? ["Original", kept ? `This layer's own picture from before training.${raw}` : `This layer as it is now, kept when training starts.${raw}`]
        : o.source === "vignette"
          ? ["Vignette", "Light is where the channels stay, dark where they fade. The network learns the fade."]
          : falloff
            ? ["Example", "Noise with this falloff, to judge it by. Only how much detail it has at each size is aimed for."]
            : ["Target", o.kind === "map" ? "The target as it is now." : pixels ? "The target as it is now. Where it is empty, Outside target decides." : "The target as it is now. Empty parts are compared as black, faint parts at full strength."];
  return (
    <div className="placement" {...helpAttrs(name, help)}>
      {o.source === "vignette" ? (
        <VignettePreview size={o.size} softness={o.softness} />
      ) : (
        <div className="goal-pic" style={{ width: boxW, height: boxH }}>
          <EnginePicture src={src} empty={boxW > 56 && boxH > 20 ? "No target" : ""} style={styleLook(o)} />
          <TexturePatch size={size} boxW={boxW} boxH={boxH} gridW={gridW} />
        </div>
      )}
      <div className="goal-facts">
        <dl className="placement-facts">
          {o.source === "layers" && (
            <>
              <dt>Target</dt>
              <dd data-name>{targets.length === 1 ? targets[0].name : targets.length ? `${targets.length} layers` : "none marked"}</dd>
            </>
          )}
          {original && (
            <>
              <dt>Original</dt>
              <dd>{kept ? "kept" : "not kept yet"}</dd>
            </>
          )}
          {!original && (
            <>
              <dt>Canvas</dt>
              <dd>
                {canvas.width_px} × {canvas.height_px}
              </dd>
            </>
          )}
          {o.kind !== "anchor" && (
            <>
              <dt>Trains at</dt>
              <dd>
                {gridW} × {gridH}
              </dd>
            </>
          )}
        </dl>
        {o.source === "layers" && (
          <Button onClick={() => setTargetView("target")} title="Show only the target layers on the canvas">
            Show target
          </Button>
        )}
        {original && (
          <Button onClick={() => send({ type: "train", action: "anchor", layer: layerId })} title="Make the current picture the original. Only this, a new seed or a preset replace it.">
            Use current
          </Button>
        )}
      </div>
    </div>
  );
}

/** Which of the layer's outputs this objective trains, each chip in its output's colour. Two
 * objectives with different outputs can aim at different things. Right-click: all of them. */
function ChannelChips({ channels, hasAlpha, onChange }: { channels: string; hasAlpha: boolean; onChange: (channels: string) => void }) {
  const help = "The outputs this goal trains. Two goals with different outputs can aim them at different pictures.";
  return (
    <Block label="Trains" help={help}>
      <Choice
        options={channelChoices(hasAlpha)}
        value={[...trainedChannels(channels, hasAlpha)]}
        label="Trains"
        help={help}
        onPick={(c) => (c !== "a" || hasAlpha) && onChange(toggleChannel(channels, c, hasAlpha))}
        onReset={() => channels && onChange("")}
      />
    </Block>
  );
}

/** The vignette as it lies on the canvas: light where the layer stays, dark where it fades away. */
function VignettePreview({ size, softness }: { size: number; softness: number }) {
  const { boxW, boxH } = useGoalBox();
  const inner = Math.round(size * (1 - softness) * 100);
  return (
    <div
      className="vignette-preview"
      style={{ width: boxW, height: boxH, backgroundImage: `radial-gradient(ellipse closest-side, var(--c-stays) ${inner}%, var(--c-fades) ${Math.max(inner + 1, Math.round(size * 100))}%)` }}
      title="The frame is your canvas"
    />
  );
}

/** What an objective trains this layer toward, as the engine computes it: the target, and in its
 * transparency the fade. Beside it, the fade's profile across the outline. */
function AimPreview({ layerId, objective: o }: { layerId: string; objective: Objective }) {
  const canvas = useApp((s) => s.doc!.canvas);
  const aspect = canvas.width_px / canvas.height_px;
  const src = useAimSrc(layerId, o, 240);
  const help = "What this layer is trained toward: see-through where the checks show, its own colours where it is grey.";
  return (
    <div className="kit-fade-row">
      <CheckedPicture src={src} aspect={aspect} width={aspect >= 1 ? 120 : Math.round(120 * aspect)} help={help} />
      {o.outside === "fade" && <FadeProfile feather={o.feather} edge={o.edge} />}
    </div>
  );
}

/** The aim picture's address. `outside` asks for it as that Outside choice would make it, "plain" for
 * the target itself, see-through only where it is empty; the version part changes with anything that
 * changes the picture (aimKey). */
function useAimSrc(layerId: string, o: Objective, size: number, outside: Objective["outside"] | "plain" = o.outside): string {
  const key = useApp((s) => aimKey(s, layerId, o, outside));
  return `/api/layers/${layerId}/aim/${o.id}?size=${size}&${outside === "plain" ? "plain=1" : `outside=${outside}`}&v=${hashKey(key)}`;
}

/** The target's edges as Edge size reads them: the gradient, or the Laplacian when only that counts. */
function EdgePicture({ layerId, objective: o }: { layerId: string; objective: Objective }) {
  const canvas = useApp((s) => s.doc!.canvas);
  const aspect = canvas.width_px / canvas.height_px;
  const { w, h } = fitBox(aspect, 56, 56);
  const { mix_gradient, mix_size } = mixOf(o);
  const key = useApp((s) => {
    const layer = s.doc!.layers.find((l) => l.id === layerId);
    return JSON.stringify([aimKey(s, layerId, o, "plain"), mix_gradient > 0, mix_size, layer?.kind === "cppn" && layer.train?.resolution]);
  });
  const { url } = usePicture(`/api/layers/${layerId}/edges/${o.id}?size=112&v=${hashKey(key)}`);
  return (
    <i className="kit-edge-pic" style={{ width: w, height: h }} {...helpAttrs("Edges", "The target's edges as Gradient and Laplacian read them at this Edge size. Brighter is stronger.")}>
      {url && <img src={url} alt="" />}
    </i>
  );
}

/** What an image goal's loss is made of: the pixels, their gradient, their Laplacian. */
function MixFold({ layerId, objective: o, onChange }: { layerId: string; objective: Objective; onChange: (patch: Partial<Objective>, gesture?: string) => void }) {
  const mix = mixOf(o);
  const line = mixLine(o);
  const [open, setOpen] = useState(false); // the edge picture is made only while it shows
  return (
    <details className="fold kit-mix" onToggle={(e) => setOpen(e.currentTarget.open)}>
      <summary {...helpAttrs("Loss terms", "What counts as a match: the target's values, its edges (Gradient) and its finest lines (Laplacian).")}>
        Loss terms{line && <span className="kit-mix-line">{line}</span>}
      </summary>
      <Setting spec={OBJECTIVE.mix_pixels} value={mix.mix_pixels} onChange={(v, g) => onChange({ mix_pixels: mixAmount(v) }, g)} />
      <Setting spec={OBJECTIVE.mix_gradient} value={mix.mix_gradient} onChange={(v, g) => onChange({ mix_gradient: mixAmount(v) }, g)} />
      <Setting spec={OBJECTIVE.mix_laplacian} value={mix.mix_laplacian} onChange={(v, g) => onChange({ mix_laplacian: mixAmount(v) }, g)} />
      {readsEdges(o) && (
        <div className="kit-with-pic">
          <Setting spec={OBJECTIVE.mix_size} value={mix.mix_size} onChange={(mix_size, g) => onChange({ mix_size }, g)} />
          {open && <EdgePicture layerId={layerId} objective={o} />}
        </div>
      )}
    </details>
  );
}

/** The Outside choices, each drawn on the real target: the layer's own colours, see-through, fading. */
function outsideOptions(urls: Record<Objective["outside"], string | null>) {
  const ground = { free: "var(--c-well)", clear: "var(--checker)", fade: "var(--checker)" } as const;
  return OBJECTIVE.outside.options.map((op) => ({ ...op, picture: `${urls[op.value] ? `url("${urls[op.value]}") center / contain no-repeat, ` : ""}${ground[op.value]}` }));
}

/** The Match choices, each drawn from the real target: its colours, its brightness, its structure. */
function compareOptions(url: string | null) {
  const filter = { mse: undefined, luma: "grayscale(1)", ssim: "url(#kit-structure)" } as const;
  return OBJECTIVE.metric.options.map((op) => ({
    ...op,
    icon: url ? <img className="kit-icon-img" src={url} alt="" style={{ filter: filter[op.value] }} /> : <i className="kit-icon-img" />,
  }));
}

/** Light and dark turned into where they change: a picture of what Structure (SSIM) compares. */
function StructureFilter() {
  return (
    <svg width="0" height="0" className="kit-defs" aria-hidden>
      <filter id="kit-structure" colorInterpolationFilters="sRGB">
        <feColorMatrix type="matrix" values="0.3 0.59 0.11 0 0  0.3 0.59 0.11 0 0  0.3 0.59 0.11 0 0  0 0 0 1 0" />
        <feConvolveMatrix order="3" kernelMatrix="-1 -1 -1 -1 8 -1 -1 -1 -1" preserveAlpha="true" />
        <feComponentTransfer>
          <feFuncR type="linear" slope="1.5" intercept="0.5" />
          <feFuncG type="linear" slope="1.5" intercept="0.5" />
          <feFuncB type="linear" slope="1.5" intercept="0.5" />
        </feComponentTransfer>
      </filter>
    </svg>
  );
}

/** The target shrunk as Detail shrinks both pictures before comparing them, then drawn back up:
 * what is finer than this is left to the layer. */
function DetailPicture({ url, detail }: { url: string | null; detail: number }) {
  const canvas = useApp((s) => s.doc!.canvas);
  const resolution = useApp((s) => {
    const layer = s.doc!.layers.find((l) => l.id === s.selectedId);
    return layer?.kind === "cppn" ? (layer.train?.resolution ?? DEFAULT_TRAIN.resolution) : DEFAULT_TRAIN.resolution;
  });
  const aspect = canvas.width_px / canvas.height_px;
  const { w: W, h: H } = fitBox(aspect, aspect >= 1 ? 56 : 42, aspect >= 1 ? 56 : 42);
  const ref = useRef<HTMLCanvasElement>(null);
  const [img, setImg] = useState<HTMLImageElement | null>(null);
  useEffect(() => {
    if (!url) return setImg(null);
    const next = new Image();
    next.onload = () => setImg(next);
    next.src = url;
    return () => void (next.onload = null);
  }, [url]);
  useEffect(() => {
    const view = ref.current;
    if (!view) return;
    if (!img) return void view.getContext("2d")!.clearRect(0, 0, view.width, view.height); // nothing to show, not the last target
    const dpr = window.devicePixelRatio || 1;
    view.width = Math.round(W * dpr);
    view.height = Math.round(H * dpr);
    const small = coarseSize(resolution, aspect, detail);
    const sw = Math.min(small.w, view.width), sh = Math.min(small.h, view.height);
    const tmp = document.createElement("canvas");
    tmp.width = sw;
    tmp.height = sh;
    const t = tmp.getContext("2d")!;
    t.imageSmoothingQuality = "high";
    t.drawImage(img, 0, 0, sw, sh);
    const g = view.getContext("2d")!;
    g.clearRect(0, 0, view.width, view.height);
    g.imageSmoothingEnabled = true;
    g.imageSmoothingQuality = "high";
    g.drawImage(tmp, 0, 0, view.width, view.height);
  }, [img, detail, resolution, aspect, W, H]);
  return <canvas ref={ref} className="kit-detail-pic" style={{ width: W, height: H }} {...helpAttrs("Detail", "The target as finely as it is compared at this Detail. Anything finer is left to the layer.")} />;
}

function hashKey(text: string): string {
  let h = 0;
  for (let i = 0; i < text.length; i++) h = (Math.imul(h, 31) + text.charCodeAt(i)) | 0;
  return (h >>> 0).toString(36);
}

/** The goals as tiles: a picture, the name and a bar for its weight in its category's colour.
 * Clicking one shows its settings below, right-clicking removes it; the last tile adds a goal. */
function GoalTiles({ objectives, layerId, chosen, onChoose, onRemove, onAdd, disabled }: { objectives: Objective[]; layerId: string; chosen: string | null; onChoose: (id: string) => void; onRemove: (id: string) => void; onAdd: (item: AddItem) => void; disabled: (item: AddItem) => boolean }) {
  const [menu, setMenu] = useState(false);
  const [method, setMethod] = useState<GoalMethod>("pixels");
  const ref = useRef<HTMLDivElement>(null);
  const pick = (item: AddItem) => {
    setMenu(false);
    onAdd(item);
  };
  useEffect(() => {
    if (!menu) return;
    const away = (e: PointerEvent) => !ref.current?.contains(e.target as Node) && setMenu(false);
    const esc = (e: KeyboardEvent) => e.key === "Escape" && setMenu(false);
    window.addEventListener("pointerdown", away);
    window.addEventListener("keydown", esc);
    return () => {
      window.removeEventListener("pointerdown", away);
      window.removeEventListener("keydown", esc);
    };
  }, [menu]);
  return (
    <div ref={ref} className="kit-goals">
      {objectives.map((o) => {
        const look = describeObjective(o);
        const badge = goalBadge(o);
        const Badge = badge && badge !== "anchor" ? BADGE_ICONS[badge] : null;
        return (
          <button
            key={o.id}
            type="button"
            className="kit-goal"
            data-link={`obj:${o.id}`}
            data-selected={o.id === chosen || undefined}
            data-off={!o.enabled || undefined}
            onClick={() => onChoose(o.id)}
            onContextMenu={(e) => {
              e.preventDefault();
              onRemove(o.id);
            }}
            {...helpAttrs(title(o), `${CATEGORIES[look.category].label}. ${look.help}`, `Bar: its ${look.anchor || isRegulariser(o) ? "strength" : "weight"} · Click shows its settings · Right-click removes it`)}
          >
            <span className="kit-goal-pic">
              <GoalThumb o={o} layerId={layerId} />
              {look.anchor && <AnchorIcon />}
              {Badge && (
                <i className="kit-goal-badge">
                  <Badge />
                </i>
              )}
            </span>
            <span className="kit-goal-name">{title(o)}</span>
            <span className="kit-goal-bar">
              <i style={{ width: `${weightBar(o.weight) * 100}%`, background: look.colour }} />
            </span>
          </button>
        );
      })}
      <button type="button" className="kit-goal kit-goal-add" aria-expanded={menu} onClick={() => setMenu((m) => !m)} {...helpAttrs("+ Goal", "Something more for this layer to learn. Goals are added together by their weights.")}>
        +
      </button>
      {menu && (
        <div className="menu-list kit-goal-menu kit-add" role="menu" ref={(el) => el?.scrollIntoView({ block: "nearest" })}>
          <span className="kit-add-head">Match</span>
          <div className="kit-add-tiles">
            {(Object.keys(SOURCES) as GoalSource[]).map((source) => {
              const item = goalItem(source, method);
              const Icon = SOURCE_ICONS[source];
              return (
                <button key={source} type="button" role="menuitem" className="kit-add-tile" disabled={disabled(item)} onClick={() => pick(item)} {...helpAttrs(item.label, item.help)}>
                  <Icon />
                  <span>{SOURCES[source].label}</span>
                </button>
              );
            })}
          </div>
          <span className="kit-add-head">By</span>
          <Segmented value={method} resetTo="pixels" options={(Object.keys(METHODS) as GoalMethod[]).map((m) => { const Icon = METHOD_ICONS[m]; return { value: m, label: METHODS[m].label, icon: <Icon /> }; })} onChange={setMethod} help="How the source is compared: pixel by pixel, by style, by how much detail there is, or one quality following another." />
          <span className="kit-add-head">Other</span>
          <div className="kit-add-tiles kit-add-other">
            {OTHER_GOALS.map((item, i) => {
              const Icon = OTHER_ICONS[i];
              return (
                <button key={item.label} type="button" role="menuitem" className="kit-add-tile" disabled={disabled(item)} onClick={() => pick(item)} {...helpAttrs(item.label, item.help)}>
                  <Icon />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </div>
          <span className="kit-add-head" {...helpAttrs("Regularisers", "They shape how the network makes its picture, not what it shows. Add them beside a goal that has a target.")}>
            Regularisers
          </span>
          <div className="kit-add-tiles kit-add-regularisers">
            {REGULARISER_GOALS.map((item) => {
              const Icon = REGULARISER_ICONS[item.make().kind as RegulariserKind];
              return (
                <button key={item.label} type="button" role="menuitem" className="kit-add-tile" onClick={() => pick(item)} {...helpAttrs(item.label, item.help)}>
                  <Icon />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}

/** The small picture on a goal's tile: what it trains toward, or a regulariser's icon. */
function GoalThumb({ o, layerId }: { o: Objective; layerId: string }) {
  if (!isRegulariser(o)) return <TargetThumb o={o} layerId={layerId} />;
  const Icon = REGULARISER_ICONS[o.kind];
  return (
    <i className="kit-goal-thumb kit-goal-thumb-icon">
      <Icon />
    </i>
  );
}

function TargetThumb({ o, layerId }: { o: Objective; layerId: string }) {
  const src = useAimSrc(layerId, o, 96, "plain");
  if (o.source === "vignette") return <i className="kit-goal-thumb" style={{ background: `radial-gradient(ellipse closest-side, var(--c-stays) ${Math.round(o.size * (1 - o.softness) * 100)}%, var(--c-fades) ${Math.round(o.size * 100)}%)` }} />;
  const file = aimsAtFile(o);
  return (
    <i className={`kit-goal-thumb${file ? "" : " kit-goal-thumb-engine"}`}>
      <EnginePicture src={file ? `/api/assets/${o.asset}/thumb?size=64` : src} />
    </i>
  );
}

const TEXTURE_HELP = "How much each size of texture counts: the square on the target is what it looks at. 0 leaves that size free.";

/** The chosen goal's settings, always open under the tiles: its name and loss now, then its controls. */
function GoalSettings({ objective: o, index, value, layerId, hasAlpha, onChange, onRemove }: { objective: Objective; index: number; value: number | undefined; layerId: string; hasAlpha: boolean; onChange: (patch: Partial<Objective>, gesture?: string) => void; onRemove: () => void }) {
  const layers = useApp((s) => s.doc!.layers);
  const [size, setSize] = useState<number | null>(null); // the size of texture pointed at
  const look = describeObjective(o);
  const colours = o.kind === "image" ? trainedChannels(o.channels, hasAlpha).replace("a", "").length : 3;
  const fromFile = aimsAtFile(o);
  // the target as it is, and as each Outside choice would make it: the pictures on the choices
  const pixels = o.kind === "image"; // the only goals with such choices
  const targetSrc = useAimSrc(layerId, o, 96, "clear");
  const fadeSrc = useAimSrc(layerId, o, 96, "fade");
  const target = usePicture(pixels ? targetSrc : null).url;
  const faded = usePicture(pixels && o.source !== "vignette" && trainedChannels(o.channels, hasAlpha).includes("a") ? fadeSrc : null).url;
  // the colours compared: a dark target is not see-through, whatever is asked of the layer's transparency
  const plainSrc = useAimSrc(layerId, o, 96, "plain");
  const asAsked = fromFile || o.source === "vignette";
  const plain = usePicture(pixels && !asAsked ? plainSrc : null).url;
  const compared = asAsked ? target : plain;
  const replace = async () => {
    const asset = await chooseImage();
    if (asset) onChange({ asset: asset.id });
  };
  const anchored = look.anchor;
  const regulariser = isRegulariser(o); // acts on the network: no target, picture or chart to show
  return (
    <div className="kit-goal-settings" data-link={`obj:${o.id}`} data-off={!o.enabled || undefined}>
      <div className="kit-goal-head" data-anchor={anchored || undefined} {...helpAttrs(title(o), `${CATEGORIES[look.category].label}. ${look.help}`)}>
        <i className="kit-dot" style={{ background: look.colour }} />
        <span className="kit-card-title">{title(o)}</span>
        {anchored && <AnchorIcon />}
        <span className="kit-goal-loss" {...helpAttrs("Loss", regulariser ? "What the network costs by this goal now, before Strength. The coloured mark is its line on the chart above." : "How far this goal is from its aim now: lower is closer. The coloured mark is its line on the chart above.")}>
          <i className="kit-series" style={{ background: `var(--c-series-${(index % SERIES) + 1})` }} />
          loss {fmt(value)}
        </span>
        <Toggle label="On" checked={o.enabled} onChange={(enabled) => onChange({ enabled })} />
        <IconButton title="Remove this goal" onClick={onRemove}>
          <TrashIcon />
        </IconButton>
      </div>
      <div className="objective-body">
        {fromFile ? <Placement objective={o} onReplace={replace} size={size} /> : !regulariser && (o.kind !== "image" || o.source !== "image") && <GoalPicture layerId={layerId} objective={o} size={size} />}
        <div className="objective-fields">
          {o.kind !== "anchor" && (o.source === "layer" || o.source === "original") && (
            <div {...helpAttrs("Aim at", "The picture this goal compares with: this layer's own from before training, or another layer as it looks now.")}>
              <Select
                label="Aim at"
                value={o.source === "original" ? "" : (o.layer ?? "")}
                options={[
                  { value: "", label: "Original" },
                  ...othersThan(layers, layerId).map((l) => ({ value: l.id, label: l.name })).reverse(),
                  ...(o.source === "layer" && !layers.some((l) => l.id === o.layer) ? [{ value: o.layer ?? "?", label: "Missing layer" }] : []),
                ]}
                onChange={(id) => onChange(id ? { source: "layer", layer: id } : { source: "original", layer: null })}
              />
            </div>
          )}
          {o.kind === "spectral" && o.source === "image" && (
            <>
              <Segmented
                label="Aim for"
                value={o.spectrum}
                help="Where the detail to match comes from: an even falloff from coarse to fine, or an image's own."
                options={[
                  { value: "slope", label: "A falloff" },
                  { value: "image", label: "An image's" },
                ]}
                onChange={async (spectrum) => {
                  if (spectrum === "image" && !o.asset) {
                    const asset = await chooseImage();
                    if (asset) onChange({ spectrum, asset: asset.id });
                  } else onChange({ spectrum });
                }}
              />
              {o.spectrum === "slope" && <Setting spec={OBJECTIVE.beta} value={o.beta} onChange={(beta, g) => onChange({ beta }, g)} />}
            </>
          )}
          {o.source === "vignette" && (
            <>
              <Setting spec={OBJECTIVE.size} value={o.size} onChange={(size, g) => onChange({ size }, g)} />
              <Setting spec={OBJECTIVE.softness} value={o.softness} onChange={(softness, g) => onChange({ softness }, g)} />
            </>
          )}
          <Setting spec={OBJECTIVE.weight} label={anchored || regulariser ? "Strength" : "Weight"} value={o.weight} onChange={(weight, g) => onChange({ weight }, g)} />
          {o.kind === "image" && <ChannelChips channels={o.channels} hasAlpha={hasAlpha} onChange={(channels) => onChange({ channels })} />}
          {o.kind === "image" && o.source !== "vignette" && trainedChannels(o.channels, hasAlpha).includes("a") && (
            <>
              <Setting spec={OBJECTIVE.outside} value={o.outside} options={outsideOptions({ free: target, clear: target, fade: faded })} onChange={(outside) => onChange({ outside })} />
              {o.outside === "fade" && <AimPreview layerId={layerId} objective={o} />}
              {o.outside === "fade" && (
                <>
                  <Setting spec={OBJECTIVE.feather} link="fade:feather" value={o.feather} onChange={(feather, g) => onChange({ feather }, g)} />
                  <Setting spec={OBJECTIVE.edge} link="fade:edge" value={o.edge} onChange={(edge, g) => onChange({ edge }, g)} />
                </>
              )}
            </>
          )}
          {o.kind === "image" && o.channels === "a" && !hasAlpha && <p className="caption">No transparency to train: set the output to RGBA in the Network tab; the trained colours are kept.</p>}
          {o.kind === "image" && (
            <div className="kit-with-pic">
              <Setting spec={OBJECTIVE.detail} value={o.detail} onChange={(detail, g) => onChange({ detail }, g)} />
              <DetailPicture url={compared} detail={o.detail} />
            </div>
          )}
          {o.kind === "image" && colours === 3 && (
            <>
              <StructureFilter />
              <Setting spec={OBJECTIVE.metric} value={o.metric} options={compareOptions(compared)} onChange={(metric) => onChange({ metric })} />
              {o.metric !== "ssim" && <Setting spec={OBJECTIVE.match_contrast} value={o.match_contrast} onChange={(match_contrast) => onChange({ match_contrast })} />}
            </>
          )}
          {o.kind === "image" && colours > 0 && o.source !== "vignette" && <MixFold layerId={layerId} objective={o} onChange={onChange} />}
          {o.kind === "image" && (
            <details className="fold">
              <summary>Errors and scales</summary>
              {(o.metric !== "ssim" || colours !== 3) && <Setting spec={OBJECTIVE.error} value={o.error ?? "squared"} onChange={(error) => onChange({ error: error as Objective["error"] })} />}
              <Setting spec={OBJECTIVE.scales} value={o.scales ?? 1} onChange={(scales, g) => onChange({ scales: Math.round(scales) }, g)} />
            </details>
          )}
          {o.kind === "spectral" && (
            <>
              <Setting spec={OBJECTIVE.band_low} value={o.band_low} onChange={(band_low, g) => onChange({ band_low: Math.min(band_low, o.band_high - 0.05) }, g)} />
              <Setting spec={OBJECTIVE.band_high} value={o.band_high} onChange={(band_high, g) => onChange({ band_high: Math.max(band_high, o.band_low + 0.05) }, g)} />
              <Setting spec={OBJECTIVE.spectrum_colour} value={o.spectrum_colour} onChange={(spectrum_colour) => onChange({ spectrum_colour })} />
            </>
          )}
          {o.kind === "style" && <Setting spec={OBJECTIVE.style_scale} value={o.style_scale} onChange={(style_scale, g) => onChange({ style_scale }, g)} />}
          {o.kind === "style" && <Setting spec={OBJECTIVE.style_colour} value={o.style_colour} onChange={(style_colour, g) => onChange({ style_colour }, g)} />}
          {o.kind === "style" && (
            <div
              onPointerMove={(e) => {
                const r = e.currentTarget.getBoundingClientRect();
                setSize(Math.max(0, Math.min(TEXTURE_SIZES.length - 1, Math.floor(((e.clientX - r.left) / r.width) * TEXTURE_SIZES.length))));
              }}
              onPointerLeave={() => setSize(null)}
            >
              <Block label="Texture sizes" note={size === null ? "how much each counts" : `${TEXTURE_SIZES[size].px} px squares, ×${+o.style_weights[size].toFixed(2)}`} help={TEXTURE_HELP}>
                <Bars
                  values={o.style_weights}
                  min={0}
                  max={4}
                  base={0}
                  resetTo={1}
                  height={36}
                  label="Texture sizes"
                  help={TEXTURE_HELP}
                  labels={TEXTURE_SIZES.map((t) => t.label)}
                  onChange={(i, v, g) => onChange({ style_weights: o.style_weights.map((w, j) => (j === i ? v : w)) }, g)}
                />
              </Block>
            </div>
          )}
          {o.kind === "map" && (
            <>
              <MapFeatureSelect label="Target" side="from" value={o.map_from} initial="brightness" onChange={(map_from) => onChange({ map_from })} />
              <MapFeatureSelect label="Layer" side="to" value={o.map_to} initial="detail" onChange={(map_to) => onChange({ map_to })} />
              {o.map_to === "a" && !hasAlpha && <p className="caption">No transparency to train: set the output to RGBA in the Network tab; the trained colours are kept.</p>}
              <div className="kit-goal-flags">
                <Setting spec={OBJECTIVE.map_invert} value={o.map_invert} onChange={(map_invert) => onChange({ map_invert })} />
                <Setting spec={OBJECTIVE.map_local} value={o.map_local} onChange={(map_local) => onChange({ map_local })} />
              </div>
              {o.map_local && <Setting spec={OBJECTIVE.map_size} value={o.map_size} onChange={(map_size, g) => onChange({ map_size }, g)} />}
            </>
          )}
          {fromFile && <Setting spec={OBJECTIVE.fit} value={o.fit} onChange={(fit) => onChange({ fit })} />}
          {o.kind !== "map" && !regulariser && <GoalChart layerId={layerId} objective={o} onChange={onChange} size={size} onSize={setSize} />}
        </div>
      </div>
    </div>
  );
}

/** Which quality of the target, or of the layer, a map goal works with. Right-click: back to the first choice. */
function MapFeatureSelect({ label, side, value, initial, onChange }: { label: string; side: "from" | "to"; value: MapFeature; initial: MapFeature; onChange: (f: MapFeature) => void }) {
  return (
    <div
      onContextMenu={(e) => {
        e.preventDefault();
        onChange(initial);
      }}
      {...helpAttrs(label, MAP_FEATURES[value][side], "Right-click resets")}
    >
      <Select label={label} value={value} options={(Object.keys(MAP_FEATURES) as MapFeature[]).map((f) => ({ value: f, label: MAP_FEATURES[f].label }))} onChange={onChange} />
    </div>
  );
}

/** The learning rate over a run on a log scale: where it starts, its warmup, how it comes down, where it
 * stops and where this layer is. Lays out in real pixels at the panel's width; the powers of ten
 * sit in a gutter at the left and the steps on a line of their own under the plot. */
function LrSchedule({ step, ...input }: LrInput & { step: number }) {
  const [ref, width] = useWidth<SVGSVGElement>();
  const GUT = 30;
  const PLOT = 76;
  const H = PLOT + 14;
  const p = lrPlan(input);
  const W = width - GUT;
  const x = (s: number) => GUT + (s / p.span) * W;
  const y = (v: number) => 4 + (PLOT - 8) * (1 - (Math.log10(v) - p.lo) / (p.hi - p.lo || 1));
  const end = p.stop ?? p.span;
  const d = p.points.map((q, i) => `${i ? "L" : "M"}${x(q.at)} ${y(q.lr)}`).join(" ");
  const steps = (n: number) => (n >= 1000 ? `${+(n / 1000).toPrecision(2)}k` : String(Math.round(n)));
  return (
    <svg ref={ref} className="kit-lr" width="100%" height={H} viewBox={`0 0 ${width} ${H}`}>
      {p.decades.map((e) => (
        <g key={e}>
          <line className="kit-lr-grid" x1={GUT} x2={width} y1={y(10 ** e)} y2={y(10 ** e)} />
          <text x={GUT - 4} y={y(10 ** e) + 3} textAnchor="end">
            1e{e}
          </text>
        </g>
      ))}
      <path className="kit-lr-fill" d={`${d} V${PLOT} H${x(0)} Z`} />
      <path className="kit-lr-line" d={d} />
      {p.stop && <line className="kit-lr-stop" x1={x(p.stop)} x2={x(p.stop)} y1={0} y2={PLOT} />}
      {step > 0 && step < end && <line className="kit-lr-now" x1={x(step)} x2={x(step)} y1={0} y2={PLOT} />}
      <text x={GUT} y={H - 2}>
        0
      </text>
      <text x={width} y={H - 2} textAnchor="end">
        {p.stop ? `stop at ${steps(p.stop)} steps` : `${steps(p.span)} steps, then on`}
      </text>
    </svg>
  );
}

/** Where the schedule pops up: beside the side panel, over the canvas, level with the settings, so it covers none of them. */
function popPlace(group: HTMLElement | null): CSSProperties {
  const side = group?.closest(".side")?.getBoundingClientRect();
  if (!group || !side) return {};
  const top = group.getBoundingClientRect().top;
  return { top: Math.max(8, Math.min(top, window.innerHeight - 140)), right: window.innerWidth - side.left + 8 };
}

/** The settings the schedule explains, with the schedule over them while one is under the mouse or
 * being dragged (docs/ui-style.md: a picture of several settings together shows when it helps). */
function LrGroup({ children, chart }: { children: ReactNode; chart: ReactNode }) {
  const groupRef = useRef<HTMLDivElement>(null);
  const [hover, setHover] = useState(false);
  const [drag, setDrag] = useState(false);
  useEffect(() => {
    if (!drag) return;
    const up = () => setDrag(false);
    window.addEventListener("pointerup", up);
    return () => window.removeEventListener("pointerup", up);
  }, [drag]);
  return (
    <div ref={groupRef} className="kit-lr-group" onPointerEnter={() => setHover(true)} onPointerLeave={() => setHover(false)} onPointerDown={() => setDrag(true)}>
      {(hover || drag) && (
        <div className="kit-lr-pop" style={popPlace(groupRef.current)}>
          <div className="kit-lr-title">LR schedule</div>
          {chart}
        </div>
      )}
      {children}
    </div>
  );
}

export function TrainTab({ layer }: { layer: CPPNLayer }) {
  const sendCmd = useApp((s) => s.sendCmd);
  const notify = useApp((s) => s.notify);
  const forgetGradHist = useApp((s) => s.forgetGradHist);
  const effectCatalogue = useApp((s) => s.effectCatalogue);
  const status = useApp((s) => (s.training && s.training.layer === layer.id ? s.training : null));
  const other = useApp((s) => (s.training && s.training.layer !== layer.id && s.training.status === "running" ? s.training.layer : null));
  const live = useApp((s) => (s.training?.layer === layer.id ? s.trainHistory : null));
  const liveEvents = useApp((s) => (s.training?.layer === layer.id ? s.trainEvents : null));
  const leftOff = useApp((s) => s.trainStates[layer.id] ?? 0);
  // The chart of a layer that is not the one training (another layer is, or the project was just
  // opened) comes from the engine, which keeps every layer's history with its training state.
  const [kept, setKept] = useState<{ history: HistoryRow[]; events: TrainEvent[] }>(KEPT_NONE);
  useEffect(() => {
    if (live || !leftOff) return setKept(KEPT_NONE);
    let current = true;
    fetch(`/api/layers/${layer.id}/history`)
      .then((r) => r.json())
      .then((got: { history: HistoryRow[]; events?: TrainEvent[] }) => current && setKept({ history: got.history, events: got.events ?? [] }))
      .catch(() => {});
    return () => {
      current = false;
    };
  }, [layer.id, leftOff, live === null]);
  const history = live ?? kept.history;
  const losses = shownLosses(status, history);
  const events = liveEvents ?? kept.events;
  const caps = useApp((s) => s.trainCaps);
  const spec = trainOf(layer.train);
  const set = (props: Partial<TrainSpec>, gesture?: string) => sendCmd({ op: "set_train", id: layer.id, props }, gesture);
  const cosine = spec.schedule === "cosine" && spec.max_steps > 0; // then Decay has no say
  const lrChart = <LrSchedule lr={spec.lr} decay={spec.lr_decay} every={spec.decay_every} maxSteps={spec.max_steps} warmup={spec.warmup} schedule={spec.schedule} lrEnd={spec.lr_end} step={status?.step ?? leftOff} />;
  const removeGoal = (id: string) => {
    setChosenId(afterRemove(spec.objectives.map((x) => x.id), id));
    set({ objectives: spec.objectives.filter((x) => x.id !== id) });
  };
  const setObjective = (id: string, patch: Partial<Objective>, gesture?: string) => set({ objectives: spec.objectives.map((o) => (o.id === id ? { ...o, ...patch } : o)) }, gesture);
  const run = (action: "start" | "pause" | "resume" | "stop") => send({ type: "train", action, layer: layer.id });

  const others = othersThan(useApp((s) => s.doc!.layers), layer.id);
  // the goal whose settings show under the tiles; the first while none is chosen
  const [chosenId, setChosenId] = useState<string | null>(null);
  const chosen = selectedGoal(spec.objectives.map((o) => o.id), chosenId);
  const add = async (item: AddItem) => {
    if (item.needs?.includes("style") && !caps.style) notify("The style model (VGG19, 548 MB) will be downloaded the first time this objective runs.");
    let asset: string | null = null;
    if (item.pick) {
      const got = await chooseImage();
      if (!got) return;
      asset = got.id;
    }
    // the newest other layer first
    const objective = item.make({ asset, layer: others[others.length - 1]?.id ?? null, alpha: layer.net.alpha });
    setChosenId(objective.id);
    set({ objectives: [...spec.objectives, objective] });
  };

  const state = status?.status ?? "idle";
  // the patches a step looks at: an example while idle, the last step's while this layer trains
  const [hotPatch, setHotPatch] = useState<number | null>(null);
  const patchKey = JSON.stringify([spec.resolution, spec.sampling, spec.patches, spec.patch_size, spec.patch_min, spec.patch_max, spec.emphasis, spec.mask_aware, spec.objectives, spec.drawn_patches, spec.whole_canvas, layer.mask, layer.transform, layer.net.output]);
  // patches drawn by hand on the Sampling picture: the strip's + waits for one, each is one undo step
  const shapes = spec.drawn_patches ?? [];
  const [drawing, setDrawing] = useState(false);
  useEffect(() => setDrawing(false), [layer.id, spec.sampling]);
  const draw: DrawPatch = {
    on: drawing && spec.sampling === "patches",
    shapes,
    onShape: (shape) => {
      set({ drawn_patches: [...shapes, shape] });
      setDrawing(false);
    },
    onCancel: () => setDrawing(false),
  };
  const patches = usePatches(layer.id, patchKey, spec.sampling === "patches", state === "running");
  const ready = spec.objectives.some((o) => asksForSomething(o, layer.net.alpha));
  // the run bar and the loss chart stay at the top; the chart shrinks as the tab scrolls
  const topRef = useRef<HTMLDivElement>(null);
  const scrolled = useScrolled(topRef);
  return (
    <Rail
      tab="train"
      first="Objectives"
      pinned={
        <>
          <div ref={topRef} className="run-top">
          <div className="row run-row run-bar">
            {state === "running" ? (
              <Button kind="primary" onClick={() => run("pause")}>
                Pause
              </Button>
            ) : state === "paused" ? (
              <Button kind="primary" onClick={() => run("resume")}>
                Resume
              </Button>
            ) : (
              <Button
                kind="primary"
                disabled={!ready}
                onClick={() => run("start")}
                title={!ready ? "Add a goal first" : leftOff ? "Resume: same optimiser state, same point in the LR schedule" : "Train this layer toward its goals"}
              >
                {leftOff ? "Continue training" : "Start training"}
              </Button>
            )}
            {state !== "running" && state !== "paused" && leftOff > 0 && (
              <Button
                onClick={() => {
                  send({ type: "train", action: "reset", layer: layer.id });
                  forgetGradHist(layer.id);
                }}
                title="New optimiser, full learning rate, empty chart. The picture stays, but may shake up.">
                Start fresh
              </Button>
            )}
            {(state === "running" || state === "paused") && <Button onClick={() => run("stop")}>Stop</Button>}
            <span className="run-stats">
              {status ? (
                <>
                  <b>{status.step}</b> steps{state === "running" && status.stepsPerSec ? `, ${Math.round(status.stepsPerSec)} a second` : ""}
                </>
              ) : layer.trained_steps > 0 ? (
                <>
                  <b>{layer.trained_steps}</b> steps
                </>
              ) : (
                "Not trained yet"
              )}
            </span>
          </div>
            <div className="run-chart">
              <LossChart history={history} objectives={spec.objectives} events={events} height={pinnedHeight(scrolled)} />
            </div>
          </div>
          {/* what the chart gave up, kept in the page so its length (and the scroll) stays put */}
          <div className="run-spacer" style={{ height: CHART_FULL - pinnedHeight(scrolled) }} aria-hidden />
          <Section fixed title="Run" help="Each run is one undo step. Everything below can be changed while it runs.">
            {status?.message && <p className="caption run-message">{status.message}</p>}
            {state === "stopped" && status?.fitsResolution && spec.resolution > status.fitsResolution && (
              <div className="run-row">
                <Button
                  kind="primary"
                  onClick={() => {
                    set({ resolution: status.fitsResolution! });
                    run("start");
                  }}
                  title="Lower the training resolution to fit video memory and continue"
                >
                  Train at {status.fitsResolution}
                </Button>
              </div>
            )}
            {other && <p className="caption">Another layer is training. Starting here stops that run.</p>}
            <div className="legend">
              <span>
                <span className="series-dot" style={{ background: "var(--c-ink)" }} />
                Total {fmt(losses.total)}
              </span>
              {status && <span>Learning rate {fmt(status.lr)}</span>}
            </div>
          </Section>
        </>
      }
      items={[
        {
          name: "Objectives",
          label: "Goals",
          icon: <RailGoalsIcon />,
          content: (
            <Section fixed title="Goals" help="What this layer learns. Several goals are added together by their weights.">
              <GoalTiles objectives={spec.objectives} layerId={layer.id} chosen={chosen} onChoose={setChosenId} onRemove={removeGoal} onAdd={add} disabled={(item) => !!item.needs?.includes("other-layer") && others.length === 0} />
              {spec.objectives.length === 0 && <p className="caption">No goals yet</p>}
              {spec.objectives.map(
                (o, i) =>
                  o.id === chosen && (
                    <GoalSettings
                      key={o.id}
                      objective={o}
                      index={i}
                      value={losses.objectives[o.id]}
                      layerId={layer.id}
                      hasAlpha={layer.net.alpha}
                      onChange={(patch, gesture) => setObjective(o.id, patch, gesture)}
                      onRemove={() => removeGoal(o.id)}
                    />
                  ),
              )}
            </Section>
          ),
        },
        {
          name: "Sampling",
          icon: <RailSamplingIcon />,
          content: (
            <Section fixed title="Sampling">
              <SamplingPicture layer={layer} spec={spec} boxes={patches?.boxes} hot={hotPatch} draw={spec.sampling === "patches" ? draw : undefined} />
              {spec.sampling === "patches" && (
                <PatchStrip
                  patches={patches}
                  hot={hotPatch}
                  onHot={setHotPatch}
                  drawing={draw.on}
                  onDraw={setDrawing}
                  onRemove={(i) => set({ drawn_patches: shapes.filter((_, j) => j !== i) })}
                  onClear={() => set({ drawn_patches: [] })}
                />
              )}
              <Setting spec={TRAIN.resolution} value={spec.resolution} onChange={(resolution) => set({ resolution })} />
              <Setting spec={TRAIN.sampling} value={spec.sampling} onChange={(sampling) => set({ sampling: sampling as TrainSpec["sampling"] })} />
              {spec.sampling === "patches" && (
                <>
                  <Setting spec={TRAIN.whole_canvas} value={spec.whole_canvas ?? true} onChange={(whole_canvas) => set({ whole_canvas })} />
                  <Setting spec={TRAIN.patches} value={spec.patches} onChange={(n, g) => set({ patches: Math.round(n) }, g)} />
                  <Pair>
                    <Setting spec={TRAIN.patch_min} value={spec.patch_min} onChange={(v, g) => set({ patch_min: v, patch_max: Math.max(v, spec.patch_max) }, g)} />
                    <Setting spec={TRAIN.patch_max} value={spec.patch_max} onChange={(v, g) => set({ patch_max: v, patch_min: Math.min(v, spec.patch_min) }, g)} />
                  </Pair>
                  <Setting spec={TRAIN.patch_size} value={spec.patch_size} onChange={(patch_size) => set({ patch_size })} />
                  <Setting spec={TRAIN.emphasis} value={spec.emphasis} onChange={(emphasis, g) => set({ emphasis }, g)} />
                </>
              )}
              {(spec.sampling === "scatter" || spec.sampling === "patches") && needsGrid(layer, effectCatalogue) && <p className="caption">Effects that read neighbours train on the full grid.</p>}
              {spec.sampling === "scatter" && (
                <>
                  <Setting spec={TRAIN.emphasis} value={spec.emphasis} onChange={(emphasis, g) => set({ emphasis }, g)} />
                  <PointsPerStep layer={layer} spec={spec} onChange={(points, g) => set({ points }, g)} />
                </>
              )}
              <Pair>
                <Setting spec={TRAIN.z_noise} value={spec.z_noise} onChange={(z_noise, g) => set({ z_noise }, g)} />
                <Setting spec={TRAIN.coord_noise} value={spec.coord_noise} onChange={(coord_noise, g) => set({ coord_noise }, g)} />
              </Pair>
              <Setting spec={TRAIN.mask_aware} value={spec.mask_aware} onChange={(mask_aware) => set({ mask_aware })} />
              <IconRow icon="refresh">
                <NumberField label="Repaint every" resetTo={DEFAULT_TRAIN.preview_every} value={spec.preview_every} digits={0} suffix=" steps" onCommit={(v) => set({ preview_every: Math.max(1, Math.round(v)) })} />
              </IconRow>
            </Section>
          ),
        },
        {
          name: "Learning",
          icon: <RailLearningIcon />,
          content: (
            <Section fixed title="Learning" actions={<RatesMark layer={layer} />}>
              <GradChart layerId={layer.id} trained={!!status || leftOff > 0} />
              <LrGroup chart={lrChart}>
                <Setting spec={TRAIN.lr} value={spec.lr} onChange={(lr, g) => set({ lr }, g)} />
                {!cosine && <Setting spec={TRAIN.lr_decay} value={spec.lr_decay} onChange={(lr_decay, g) => set({ lr_decay }, g)} />}
                {!cosine && spec.lr_decay < 1 && <Setting spec={TRAIN.decay_every} value={spec.decay_every} onChange={(decay_every, g) => set({ decay_every: Math.max(1, Math.round(decay_every)) }, g)} />}
                <div {...helpAttrs("Stop after", "How many steps a run takes. 0 trains until you stop it.")}>
                  <IconRow icon="stop">
                    <NumberField label="Stop after" resetTo={0} value={spec.max_steps} digits={0} suffix=" steps" onCommit={(v) => set({ max_steps: Math.max(0, Math.round(v)) })} />
                  </IconRow>
                </div>
              </LrGroup>
              <RatesLink layer={layer} />
              <KeepColourFixed layer={layer} />
            </Section>
          ),
        },
        {
          name: "Optimiser",
          icon: <RailOptimiserIcon />,
          content: (
            <Section fixed title="Optimiser">
              <OptimiserSettings spec={spec} set={set} />
            </Section>
          ),
        },
        {
          name: "Warmup and gradients",
          label: "Warmup",
          icon: <RailWarmupIcon />,
          content: (
            <Section fixed title="Warmup and gradients">
              <LrGroup chart={lrChart}>
                <Setting spec={TRAIN.warmup} value={spec.warmup} onChange={(warmup, g) => set({ warmup: Math.max(0, Math.round(warmup)) }, g)} />
                <Setting spec={TRAIN.schedule} value={spec.schedule} onChange={(schedule) => set({ schedule: schedule as TrainSpec["schedule"] })} />
                {spec.schedule === "cosine" && <Setting spec={TRAIN.lr_end} value={spec.lr_end} onChange={(lr_end, g) => set({ lr_end }, g)} />}
              </LrGroup>
              <Setting spec={TRAIN.clip_norm} value={spec.clip_norm} onChange={(clip_norm, g) => set({ clip_norm }, g)} />
              <Setting spec={TRAIN.ema} value={spec.ema ?? 0} onChange={(ema, g) => set({ ema }, g)} />
              <Setting spec={TRAIN.first_lr} value={spec.first_lr} onChange={(first_lr, g) => set({ first_lr }, g)} />
              {layer.net.fourier && layer.net.activation !== "sine" && (layer.net.fourier_mode ?? "classic") !== "classic" && (
                <Setting spec={TRAIN.fourier_anneal} value={spec.fourier_anneal ?? 0} onChange={(v, g) => set({ fourier_anneal: Math.max(0, Math.round(v)) }, g)} />
              )}
              <Setting spec={TRAIN.grad_norm} value={spec.grad_norm} onChange={(grad_norm) => set({ grad_norm })} />
            </Section>
          ),
        },
      ]}
    />
  );
}

/** How many scattered points a step compares: a slider that ends at what the video memory holds,
 * with the even grid's count as its resting place. */
function PointsPerStep({ layer, spec, onChange }: { layer: CPPNLayer; spec: TrainSpec; onChange: (points: number, gesture?: string) => void }) {
  const canvas = useApp((s) => s.doc!.canvas);
  const vramTotal = useApp((s) => s.status?.vramTotal ?? 0);
  const g = trainingGrid(spec.resolution, canvas.width_px / canvas.height_px);
  const evenGrid = g.w * g.h;
  const shown = shownPoints(spec.points, evenGrid);
  const top = Math.max(maxPoints(layer.net, vramTotal), shown);
  const times = shown / evenGrid;
  return (
    <>
      <IconRow icon={TRAIN.scatter_points.icon}>
        <Slider label={TRAIN.scatter_points.label} help={TRAIN.scatter_points.help} value={shown} min={TRAIN.scatter_points.min} max={top} log digits={0} resetTo={evenGrid} onChange={(v, gesture) => onChange(storedPoints(v, evenGrid), gesture)} />
      </IconRow>
      <div className="row points-note">
        <Button onClick={() => onChange(0)} disabled={spec.points === 0} help="Use as many points as the even grid has pixels at this resolution, and keep following it when the resolution changes.">
          Match grid
        </Button>
        <span className="caption">
          {spec.points === 0 ? `${evenGrid.toLocaleString()} points, as many as the ${g.w} × ${g.h} grid` : `${times >= 10 ? times.toFixed(0) : times.toFixed(1)}× the grid's ${evenGrid.toLocaleString()}`}
        </span>
      </div>
    </>
  );
}

/** Where a training step looks, drawn over the target: the even grid, the box Area fits it to,
 * or the points Scatter draws, dimmed where a mask hides them. Asked of the engine, so it is
 * what the trainer will really do. */
/** Drawing a patch on the Sampling picture: whether it waits for one, the ones there are, and what to do with a new one. */
type DrawPatch = { on: boolean; shapes: number[][][]; onShape: (shape: number[][]) => void; onCancel: () => void };
type PatchBoxes = { boxes?: Patches["boxes"]; hot?: number | null; draw?: DrawPatch }; // the patches a step looks at, drawn on the picture

function SamplingPicture({ layer, spec, ...marks }: { layer: CPPNLayer; spec: TrainSpec } & PatchBoxes) {
  const o = spec.objectives.find((x) => x.kind === "image" && x.enabled && x.weight > 0);
  return o ? <SamplingOnAim layer={layer} spec={spec} objective={o} {...marks} /> : <SamplingView layer={layer} spec={spec} src={null} {...marks} />;
}

function SamplingOnAim({ layer, spec, objective, ...marks }: { layer: CPPNLayer; spec: TrainSpec; objective: Objective } & PatchBoxes) {
  return <SamplingView layer={layer} spec={spec} src={useAimSrc(layer.id, objective, 320, "clear")} {...marks} />;
}

function SamplingView({ layer, spec, src, boxes, hot, draw }: { layer: CPPNLayer; spec: TrainSpec; src: string | null } & PatchBoxes) {
  const [trail, setTrail] = useState<Frac[] | null>(null); // the outline being drawn, as fractions of the picture
  const drawOn = !!draw?.on;
  const cancel = draw?.onCancel;
  useEffect(() => {
    if (!drawOn) return setTrail(null);
    const key = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      e.stopPropagation();
      setTrail(null);
      cancel?.();
    };
    window.addEventListener("keydown", key, true);
    return () => window.removeEventListener("keydown", key, true);
  }, [drawOn, cancel]);
  const at = (e: RPointerEvent): Frac => {
    const r = e.currentTarget.getBoundingClientRect();
    return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height];
  };
  const pointer = drawOn
    ? {
        onPointerDown: (e: RPointerEvent) => {
          try {
            e.currentTarget.setPointerCapture(e.pointerId); // keep the outline going past the picture's edge
          } catch {
            /* a pointer the browser no longer tracks: draw without capture */
          }
          setTrail([at(e)]);
        },
        onPointerMove: (e: RPointerEvent) => {
          if (!trail) return;
          const p = at(e);
          setTrail((t) => (t ? [...t, p] : t));
        },
        onPointerUp: () => {
          const shape = trail && shapeFrom(trail, aspect);
          setTrail(null);
          if (shape) draw!.onShape(shape);
        },
      }
    : {};
  const canvas = useApp((s) => s.doc!.canvas);
  const others = useApp((s) => othersKey(s.doc!, s.renderKeys, s.maskKeys, layer.id));
  const aspect = canvas.width_px / canvas.height_px;
  const masked = spec.mask_aware && !!layer.mask;
  const maskKey = useApp((s) => hashKey(JSON.stringify([layer.mask, layer.transform, s.maskKeys[layer.id]])));
  const picture = usePicture(src).url;
  const hides = usePicture(masked ? `/api/layers/${layer.id}/mask?size=256&v=${maskKey}` : null).url;
  const key = JSON.stringify([spec.resolution, spec.sampling, spec.emphasis, spec.points, spec.mask_aware, spec.objectives, layer.mask, layer.transform, layer.net.output, canvas.width_px, canvas.height_px, others]);
  const [samples, setSamples] = useState<Samples | null>(() => recallSamples(layer.id));
  // Scattered points are drawn afresh every step: while this layer trains, the picture keeps
  // asking for the ones the last step really used, so they move as the training does.
  const moving = useApp((s) => s.training?.layer === layer.id && s.training.status === "running") && spec.sampling === "scatter";
  useEffect(() => setSamples(recallSamples(layer.id)), [layer.id]); // another layer: its own last samples, not this one's
  useEffect(() => {
    let stop = () => {};
    let busy = false;
    const ask = (wait: number) => {
      if (busy) return; // the engine is still answering the last one
      busy = true;
      stop = keepAsking(
        () => answered<Samples>(`/api/layers/${layer.id}/samples?most=600`),
        (got) => {
          busy = false;
          rememberSamples(layer.id, got);
          setSamples(got);
        },
        () => {
          setSamples(null);
          if (!moving) return;
          stop(); // the next asking is on its way anyway
          busy = false;
        },
        wait,
      );
    };
    ask(200);
    const again = moving ? setInterval(() => ask(0), 500) : 0;
    return () => {
      stop();
      if (again) clearInterval(again);
    };
  }, [layer.id, key, moving]);
  const [ref, W] = useWidth<HTMLDivElement>(300);
  const H = Math.min(200, Math.round(W / aspect));
  const w = Math.round(H * aspect);
  const g = trainingGrid(spec.resolution, aspect);
  const s: Samples = samples ?? { sampling: "grid", grid: [g.w, g.h], box: [0, 0, 1, 1], count: 0, points: [] };
  const { dots, every } = s.sampling === "scatter" ? { dots: s.points, every: 1 } : gridDots(s.box, s.grid[0], s.grid[1], spec.coord_noise);
  const cell = ((s.box[2] - s.box[0]) * w) / Math.ceil(s.grid[0] / every);
  const r = s.sampling === "scatter" ? 1.1 : Math.min(2.2, Math.max(0.8, cell / 5));
  const id = `kit-sample-mask-${layer.id}`;
  const patchy = spec.sampling === "patches"; // the patches are what to look at: the grid's dots would only hide them
  const drawn = dots.map(([x, y], i) => <circle key={i} cx={x * w} cy={y * H} r={r} />);
  const [x0, y0, x1, y1] = s.box;
  const help = "Where each training step compares the layer with its targets, drawn over the first picture goal.";
  return (
    <div ref={ref} className="kit-samples-wrap">
      <div className="kit-samples" style={{ width: w, height: H }} data-drawing={drawOn || undefined} {...pointer} {...helpAttrs("Sampling", help)}>
        <svg width={w} height={H}>
          {picture && <image href={picture} width={w} height={H} preserveAspectRatio="none" />}
          {masked && (
            <mask id={id} maskUnits="userSpaceOnUse" x={0} y={0} width={w} height={H}>
              {hides && <image href={hides} width={w} height={H} preserveAspectRatio="none" />}
            </mask>
          )}
          {s.sampling === "area" && <rect className="kit-samples-box" x={x0 * w} y={y0 * H} width={(x1 - x0) * w} height={(y1 - y0) * H} />}
          {s.sampling === "scatter" && s.fitted_box && (
            <rect className="kit-samples-box" x={s.fitted_box[0] * w} y={s.fitted_box[1] * H} width={(s.fitted_box[2] - s.fitted_box[0]) * w} height={(s.fitted_box[3] - s.fitted_box[1]) * H} />
          )}
          {!patchy && <g className={masked ? "kit-samples-dots kit-samples-hidden" : "kit-samples-dots"}>{drawn}</g>}
          {boxes?.map(([bx0, by0, bx1, by1], i) => (
            <rect key={i} className="patch-box" data-hot={hot === i || undefined} x={bx0 * w} y={by0 * H} width={Math.max(1, (bx1 - bx0) * w)} height={Math.max(1, (by1 - by0) * H)} />
          ))}
          {draw?.shapes.map((shape, i) => (
            <polygon key={i} className="patch-shape" points={fromDoc(shape, aspect).map(([x, y]) => `${x * w},${y * H}`).join(" ")} />
          ))}
          {trail && <polyline className="patch-shape" points={trail.map(([x, y]) => `${x * w},${y * H}`).join(" ")} />}
          {masked && !patchy && (
            <g className="kit-samples-dots" mask={`url(#${id})`}>
              {drawn}
            </g>
          )}
        </svg>
      </div>
      {patchy ? <p className="caption">{spec.whole_canvas === false ? "Every step looks only at the patches drawn here." : `Every step looks at the whole canvas at ${g.w} × ${g.h} pixels, and at the patches drawn here.`}</p> : samples && <p className="caption">{samplingHint(samples, every, masked, Object.fromEntries(spec.objectives.map((o) => [o.id, goalName(o)])))}</p>}
    </div>
  );
}

/** How far the scrolling panel around `ref` has scrolled, in CSS pixels. */
function useScrolled(ref: RefObject<HTMLElement | null>): number {
  const [top, setTop] = useState(0);
  useEffect(() => {
    let box = ref.current?.parentElement ?? null;
    while (box && !/(auto|scroll)/.test(getComputedStyle(box).overflowY)) box = box.parentElement;
    if (!box) return;
    const scroller = box;
    const read = () => setTop(scroller.scrollTop);
    read();
    scroller.addEventListener("scroll", read, { passive: true });
    return () => scroller.removeEventListener("scroll", read);
  }, [ref]);
  return top;
}

const KEPT_NONE: { history: HistoryRow[]; events: TrainEvent[] } = { history: [], events: [] };
