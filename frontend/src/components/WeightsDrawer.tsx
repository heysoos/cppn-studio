// The weights drawer under the canvas. On the left the network: every link, red positive, blue
// negative (Δ: green and purple, ∇: ochre and teal). Drag a column name or a neuron up or down to scale all its weights (through zero, too);
// click a neuron to see its weights in and out as bars on the right, and drag those or its links.
// Three views: the weights, how far they moved (Δ), or how training pushes them (∇, recorded only
// while this view is on). In ∇ the same drags set learning rates instead. Every edit is a command,
// one undo step per drag. Many Fourier inputs are drawn as one block, its strongest link standing
// for the rest.
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import type { CPPNLayer } from "../protocol";
import { HoverScope } from "../kit/HoverScope";
import { helpAttrs } from "../kit/help";
import { newGestureId, selectedLayer, useApp } from "../state/store";
import { allParams, columnSizes, inputGroups, neuronLabel, wire, wireDist2, type WeightLayer, type WeightsView } from "../weights/view";
import { allWeights, useWeights } from "../weights/useWeights";
import { rulerMax, signColours } from "../weights/draws";
import { bandAt, bandNames, bandScales, condense, decodeGrads, difference, gainAt, gradsFor, hasLink, hasNeuron, inkScale, linkShare, neuronShare, percentile, refLabel, smoothShares, spreadLabels, stack, type Grads } from "../weights/live";
import { Button } from "./controls";
import { Guard } from "./Guard";
import { ChangeIcon, CloseIcon, GradientIcon, RateIcon, WeightsIcon } from "./icons";
import { rateAfterDrag, rateAfterWheel, rateLabel, rateOf, scaleLabel, type Rate } from "../weights/rates";
import { countLabel, WeightsHistogram } from "./WeightsHistogram";
import { latestPoint, RestoreIcons, StatusChip } from "./WeightsStatus";
import { WeightsTrace } from "./WeightsTrace";
import { traceBand } from "../weights/trace";

// Named before the app became CPPN Studio; kept so saved choices carry over.
const HEIGHT_KEY = "cppn-maker.weights-height";
const css = (name: string) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

type Mode = "w" | "d" | "g";
type Neuron = { col: number; i?: number };
type Link = { l: number; i: number; j: number }; // band l, from neuron j of column l to neuron i of column l+1
/** An edit being dragged, shown at once while the engine catches up. */
type Draft = { kind: "gain"; col: number; i?: number; factor: number } | { kind: "link"; link: Link; value: number } | { kind: "bias"; l: number; i: number; value: number };

const sameLink = (a: Link | null, b: Link | null) => !!a && !!b && a.l === b.l && a.i === b.i && a.j === b.j;
const colName = (c: number, bands: number) => (c === 0 ? "Inputs" : c === bands ? "Out" : `Layer ${c}`);
const signed = (v: number) => (v >= 0 ? "+" : "") + (Math.abs(v) < 0.01 && v ? v.toExponential(1) : v.toFixed(2));

/** The weights with a dragged edit applied: a gain scales a column's (or a neuron's) weights in and out. */
function withDraft(layers: WeightLayer[], d: Draft | null): WeightLayer[] {
  if (!d) return layers;
  const out = layers.map((l) => ({ ...l, w: l.w.slice(), b: l.b && l.b.slice() }));
  if (d.kind === "bias") {
    const b = out[d.l]?.b;
    if (b) b[d.i] = d.value;
    return out;
  }
  if (d.kind === "link") {
    const l = out[d.link.l];
    if (l) l.w[d.link.i * l.cols + d.link.j] = d.value;
    return out;
  }
  const into = out[d.col - 1];
  if (into) for (let i = 0; i < into.rows; i++) if (d.i === undefined || d.i === i) for (let k = 0; k < into.cols; k++) into.w[i * into.cols + k] *= d.factor;
  const from = out[d.col];
  if (from) for (let j = 0; j < from.rows; j++) for (let k = 0; k < from.cols; k++) if (d.i === undefined || d.i === k) from.w[j * from.cols + k] *= d.factor;
  return out;
}

/** The engine's record of how training pushes each weight: recorded while the drawer is open, so
 * switching views keeps the history; read a few times a second while the Δ or ∇ view shows. */
function useGrads(layerId: string, on: boolean, running: boolean): Grads | null {
  const send = useApp((s) => s.send);
  const [grads, setGrads] = useState<Grads | null>(null);
  useEffect(() => {
    send({ type: "watch_grads", on: true });
    return () => send({ type: "watch_grads", on: false });
  }, [send]);
  useEffect(() => {
    if (!on) return;
    let live = true;
    const read = async () => {
      try {
        const r = await fetch(`/api/layers/${layerId}/grads`);
        const raw = r.ok ? await r.json() : null;
        if (live && raw) setGrads(decodeGrads(raw));
      } catch {
        // the status line says when the engine is unreachable
      }
    };
    read();
    const timer = running ? window.setInterval(read, 300) : 0;
    return () => {
      live = false;
      window.clearInterval(timer);
    };
  }, [layerId, on, running]);
  return grads;
}

function useSize(ref: React.RefObject<HTMLElement | null>) {
  const [size, setSize] = useState({ w: 0, h: 0 });
  useLayoutEffect(() => {
    const el = ref.current!;
    const observer = new ResizeObserver(() => setSize({ w: el.clientWidth, h: el.clientHeight }));
    observer.observe(el);
    return () => observer.disconnect();
  }, [ref]);
  return size;
}

function paint(canvas: HTMLCanvasElement | null, w: number, h: number) {
  if (!canvas || !w || !h) return null;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const g = canvas.getContext("2d")!;
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  return g;
}

type Geom = { xs: number[]; pos: [number, number][][] };
/** `left`: room for the inputs' names, wider when a block of features is named "256 fourier". */
function geometry(sizes: number[], W: number, H: number, left = 48): Geom {
  const n = sizes.length;
  const xs = sizes.map((_, c) => (n === 1 ? W / 2 : left + (c * (W - left - 48)) / (n - 1)));
  const top = 36;
  const bot = H - 14;
  const pos = sizes.map((size, c) => {
    const span = Math.min(bot - top, size * 22);
    const y0 = (top + bot) / 2 - span / 2;
    return Array.from({ length: size }, (_, i) => [xs[c], y0 + (size === 1 ? span / 2 : (i * span) / (size - 1))] as [number, number]);
  });
  return { xs, pos };
}

const radius = (size: number) => (size > 20 ? 3.5 : 5);

export function WeightsDrawer() {
  const open = useApp((s) => s.weightsOpen);
  const setOpen = useApp((s) => s.setWeightsOpen);
  const layer = useApp(selectedLayer);
  const training = useApp((s) => s.training?.status === "running" && s.training.layer === layer?.id);
  const [height, setHeight] = useState(() => Number(localStorage.getItem(HEIGHT_KEY)) || 280);
  if (!open) return null;
  const resize = (e: React.PointerEvent) => {
    e.preventDefault();
    const handle = e.currentTarget as HTMLElement;
    const bottom = handle.parentElement!.getBoundingClientRect().bottom;
    handle.setPointerCapture(e.pointerId);
    const move = (ev: PointerEvent) => {
      const h = Math.round(Math.min(Math.max(bottom - ev.clientY, 160), window.innerHeight - 260));
      setHeight(h);
      localStorage.setItem(HEIGHT_KEY, String(h));
    };
    const up = () => {
      handle.removeEventListener("pointermove", move);
      handle.removeEventListener("pointerup", up);
    };
    handle.addEventListener("pointermove", move);
    handle.addEventListener("pointerup", up);
  };
  return (
    <section className="weights-drawer" style={{ height }} data-training={training || undefined} aria-label="Weights">
      <div className="weights-resize" role="separator" aria-orientation="horizontal" {...helpAttrs("Weights height", "Drag to make the weights taller or shorter.", "Double-click: default height")} onPointerDown={resize} onDoubleClick={() => (localStorage.removeItem(HEIGHT_KEY), setHeight(280))} />
      {layer?.kind === "cppn" ? (
        <Guard key={layer.id} name="Weights">
          <DrawerBody layer={layer} onClose={() => setOpen(false)} />
        </Guard>
      ) : (
        <div className="weights-empty">
          <span>Select a network layer to see its weights.</span>
          <Button onClick={() => setOpen(false)} help="Closes the weights drawer.">
            <CloseIcon /> Close
          </Button>
        </div>
      )}
    </section>
  );
}

// the symbol stays in the help bar's name: Δ Change, ∇ Gradients
const VIEWS: { id: Mode; sym: string; icon: () => JSX.Element; name: string; help: string }[] = [
  { id: "w", sym: "", icon: WeightsIcon, name: "Weights", help: "Every weight: red above zero, blue below." },
  { id: "d", sym: "Δ", icon: ChangeIcon, name: "Change", help: "How far each weight has moved: since training started, or since the last restore point." },
  { id: "g", sym: "∇", icon: GradientIcon, name: "Gradients", help: "How hard, and which way, training pushes each weight, before clipping." },
];

function DrawerBody({ layer, onClose }: { layer: CPPNLayer; onClose: () => void }) {
  const [dragging, setDragging] = useState(false);
  const view = useWeights(layer.id, dragging, true);
  const running = useApp((s) => s.training?.status === "running" && s.training.layer === layer.id);
  const mode = useApp((s) => s.weightsMode);
  const setMode = useApp((s) => s.setWeightsMode);
  const read = useGrads(layer.id, mode !== "w", running);
  const rates = layer.train?.rates ?? [];
  const [focus, setFocus] = useState<{ col: number; i: number } | null>(null);
  const [pointed, setHover] = useState<Neuron | null>(null);
  const [link, setHl] = useState<Link | null>(null);
  const [band, setBand] = useState<number | null>(null); // the band pointed at in the gradient stream
  const [draft, setDraft] = useState<Draft | null>(null);
  // a draft stays on the old weights until the engine's new ones arrive, so nothing jumps back
  useEffect(() => {
    if (!dragging) setDraft(null);
  }, [view, dragging]);
  const shownMode: Mode = mode === "d" && !view?.ref ? "w" : mode;
  const sizes = view ? columnSizes(view) : [];
  // the network can lose layers or neurons (an edit, an undo) while these still name them
  const grads = view && gradsFor(read, view.layers);
  const shownFocus = focus && hasNeuron(sizes, focus) ? focus : null;
  const hover = pointed && hasNeuron(sizes, pointed) ? pointed : null;
  const hl = link && hasLink(sizes, link) ? link : null;
  return (
    <HoverScope bodyClass="weights-body">
      <div className="weights-bar">
        <b className="weights-title">
          <WeightsIcon /> Weights · {layer.name}
        </b>
        {view && <StatusChip layer={layer} view={view} />}
        <span className="weights-views" role="group" aria-label="Show">
          {VIEWS.map((v) => {
            const off = v.id === "d" && !view?.ref;
            return (
              <button
                key={v.id}
                type="button"
                data-on={shownMode === v.id || undefined}
                disabled={off}
                onClick={() => setMode(v.id)}
                {...helpAttrs(`${v.sym} ${v.name}`.trim(), off ? "Nothing to compare with yet: train or edit first." : v.help, v.id === "g" ? "Recorded while the drawer is open: training runs about 3% slower" : undefined)}
              >
                <v.icon />
                {v.name}
              </button>
            );
          })}
        </span>
        <span className="neuron-gap" />
        {shownMode === "g" && <RatesLegend />}
        {shownMode === "g" && <RatesChip layer={layer} rates={rates} />}
        {view && <RestoreIcons layer={layer} view={view} onClose={onClose} />}
        {!view && (
          <button type="button" className="restore-icon" aria-label="Close" onClick={onClose}>
            <CloseIcon />
          </button>
        )}
      </div>
      {view ? (
        <div className="weights-split">
          <Network layer={layer} rates={rates} view={view} mode={shownMode} grads={grads} focus={shownFocus} setFocus={setFocus} hover={hover} setHover={setHover} hl={hl} setHl={setHl} draft={draft} setDraft={setDraft} setDragging={setDragging} running={running} band={shownMode === "g" && !shownFocus ? band : null} />
          <Side layer={layer} rates={rates} view={view} mode={shownMode} grads={grads} focus={shownFocus} setFocus={setFocus} hover={hover} hl={hl} setHl={setHl} draft={draft} setDraft={setDraft} setDragging={setDragging} running={running} band={band} setBand={setBand} />
        </div>
      ) : (
        <div className="weights-empty">Reading the weights…</div>
      )}
    </HoverScope>
  );
}

type Shared = {
  layer: CPPNLayer;
  rates: Rate[];
  view: WeightsView;
  mode: Mode;
  grads: Grads | null;
  focus: { col: number; i: number } | null;
  setFocus: (f: { col: number; i: number } | null) => void;
  hl: Link | null;
  setHl: (l: Link | null) => void;
  draft: Draft | null;
  setDraft: (d: Draft | null) => void;
  setDragging: (on: boolean) => void;
  running: boolean;
};

/** What the links show in each view: the weights, their change, or the push of training. */
function shownLayers(view: WeightsView, mode: Mode, grads: Grads | null, draft: Draft | null): WeightLayer[] {
  const now = withDraft(view.layers, draft);
  if (mode === "d" && view.ref) return difference(now, view.ref.layers);
  if (mode === "g") return grads?.layers ?? now.map((l) => ({ ...l, w: new Float32Array(l.w.length) }));
  return now;
}

/** Edits that every view shares: a gain drag, a single weight drag, a right-click restore. */
function useEdits(layer: CPPNLayer, view: WeightsView, setDraft: (d: Draft | null) => void, setDragging: (on: boolean) => void, running: boolean) {
  const sendCmd = useApp((s) => s.sendCmd);
  const notify = useApp((s) => s.notify);
  const gesture = useRef<string | null>(null);
  const begin = () => {
    if (!gesture.current) {
      gesture.current = newGestureId();
      setDragging(true);
      if (running) notify("Training stopped: weights edited"); // an edit ends the run
    }
    return gesture.current;
  };
  const end = () => {
    gesture.current = null;
    setDragging(false);
  };
  const back = latestPoint(view);
  return {
    back,
    gain(col: number, i: number | undefined, factor: number) {
      const g = begin();
      setDraft({ kind: "gain", col, i, factor });
      sendCmd({ op: "scale_weights", id: layer.id, column: col, ...(i === undefined ? {} : { neuron: i }), factor }, g);
    },
    link(link: Link, value: number) {
      const g = begin();
      setDraft({ kind: "link", link, value });
      sendCmd({ op: "set_weights", id: layer.id, layer: link.l, neuron: link.i, input: link.j, value }, g);
    },
    bias(l: number, i: number, value: number) {
      const g = begin();
      setDraft({ kind: "bias", l, i, value });
      sendCmd({ op: "set_weights", id: layer.id, layer: l, neuron: i, bias: value }, g);
    },
    restoreBias(l: number, i: number) {
      sendCmd({ op: "reset_weights", id: layer.id, to: back, layer: l, neuron: i, bias: true });
    },
    end,
    /** Right-click: a column, a neuron (its weights in and out) or one weight back to the newest restore point. */
    restore(col: number, i?: number) {
      const g = newGestureId();
      const bands = view.layers.length;
      if (col - 1 >= 0) sendCmd({ op: "reset_weights", id: layer.id, to: back, layer: col - 1, ...(i === undefined ? {} : { neuron: i }) }, g);
      if (col < bands) {
        if (i === undefined) sendCmd({ op: "reset_weights", id: layer.id, to: back, layer: col }, g);
        else for (let j = 0; j < view.layers[col].rows; j++) sendCmd({ op: "reset_weights", id: layer.id, to: back, layer: col, neuron: j, input: i }, g);
      }
    },
    restoreLink(k: Link) {
      sendCmd({ op: "reset_weights", id: layer.id, to: back, layer: k.l, neuron: k.i, input: k.j });
    },
  };
}

type Target = { column: number; neuron?: number; input?: number };
const targetKey = (t: Target) => `${t.column}/${t.neuron ?? ""}/${t.input ?? ""}`;
const rateKind = (e: Rate | undefined) => (!e ? null : e.frozen ? "frozen" : e.scale > 1 ? "up" : "down");
const RATE_KEYS = "Scroll or drag up and down sets the learning rate · `Alt`-click freezes · Right-click resets";
const RATE_COLOUR = { frozen: "--c-frozen", up: "--c-rate-up", down: "--c-rate-down" } as const;

/** Learning-rate edits in the ∇ view: the wheel scales a rate (one undo step per run of notches), alt-click freezes, right-click resets. */
function useRateEdits(layer: CPPNLayer, rates: Rate[]) {
  const sendCmd = useApp((s) => s.sendCmd);
  const run = useRef<{ key: string; id: string; t: number; scale: number } | null>(null);
  return {
    wheel(t: Target, notches: number) {
      const key = targetKey(t);
      const now = performance.now();
      const r = run.current;
      const fresh = !r || r.key !== key || now - r.t > 700;
      const from = fresh ? (rateOf(rates, t.column, t.neuron, t.input)?.scale ?? 1) : r!.scale;
      const scale = rateAfterWheel(from, notches);
      run.current = { key, id: fresh ? newGestureId() : r!.id, t: now, scale };
      sendCmd({ op: "set_rate", id: layer.id, ...t, scale }, run.current.id);
    },
    /** One step of a drag: every step of it is one undo step, `gesture`. */
    set(t: Target, scale: number, gesture: string) {
      sendCmd({ op: "set_rate", id: layer.id, ...t, scale }, gesture);
    },
    freeze(t: Target) {
      sendCmd({ op: "set_rate", id: layer.id, ...t, frozen: !rateOf(rates, t.column, t.neuron, t.input)?.frozen });
    },
    reset(t: Target) {
      sendCmd({ op: "reset_rates", id: layer.id, ...t });
    },
  };
}

/** What the rate markers' colours mean. */
function RatesLegend() {
  return (
    <span className="rates-legend" {...helpAttrs("Rate markers", "A tinted column, a ring on a neuron or a diamond on a weight marks a rate set by hand: faster, slower or frozen.")}>
      <i data-kind="up" />
      faster
      <i data-kind="down" />
      slower
      <i data-kind="frozen" />
      frozen
    </span>
  );
}

/** In the ∇ view, when rates were set by hand: how many, and a button that puts them all back. */
function RatesChip({ layer, rates }: { layer: CPPNLayer; rates: Rate[] }) {
  const sendCmd = useApp((s) => s.sendCmd);
  if (!rates.length) return <span className="rates-chip" data-none {...helpAttrs("Learning rates", "Each column, neuron and weight can train at its own rate.", RATE_KEYS)}><RateIcon /> Rates</span>;
  const frozen = rates.filter((e) => e.frozen).length;
  return (
    <span className="rates-chip" {...helpAttrs("Custom learning rates", `${rates.length} set by hand${frozen ? `, ${frozen} frozen` : ""}.`, RATE_KEYS)}>
      <RateIcon /> {rates.length} custom
      <button type="button" aria-label="Reset learning rates" onClick={() => sendCmd({ op: "reset_rates", id: layer.id })} {...helpAttrs("Reset learning rates", "Every column, neuron and weight back to the layer's rate, none frozen.", "Undo brings them back")}>
        <CloseIcon />
      </button>
    </span>
  );
}

function linksOf(f: { col: number; i: number }, sizes: number[]): (Link & { dir: "in" | "out" })[] {
  const out: (Link & { dir: "in" | "out" })[] = [];
  if (f.col > 0) for (let j = 0; j < sizes[f.col - 1]; j++) out.push({ l: f.col - 1, i: f.i, j, dir: "in" });
  if (f.col < sizes.length - 1) for (let i = 0; i < sizes[f.col + 1]; i++) out.push({ l: f.col, i, j: f.i, dir: "out" });
  return out;
}

function Network({ layer, rates, view, mode, grads, focus, setFocus, hover, setHover, hl, setHl, draft, setDraft, setDragging, running, band }: Shared & { hover: Neuron | null; setHover: (n: Neuron | null) => void; band: number | null }) {
  const box = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const { w: W, h: H } = useSize(box);
  const sizes = columnSizes(view);
  const bands = view.layers.length;
  // many Fourier inputs: one block, so the links into the first layer stay readable
  const groups = inputGroups(view.inputs);
  const geom = geometry(groups ? [groups.names.length, ...sizes.slice(1)] : sizes, W, H, groups && groups.members.some((m) => m.length > 1) ? 84 : 48);
  /** Where neuron j of column c is drawn (an input in a block: at the block). */
  const posOf = (c: number, j: number) => geom.pos[c][c === 0 && groups ? groups.of[j] : j];
  const edits = useEdits(layer, view, setDraft, setDragging, running);
  const rateEdits = useRateEdits(layer, rates);
  const gainDrag = useRef<{ col: number; i?: number; y: number; moved: boolean } | null>(null);
  const linkDrag = useRef<{ link: Link; y: number; w0: number } | null>(null);
  // ∇: a drag up or down on a column head or a neuron sets its learning rate, one undo step
  const rateDrag = useRef<{ t: Target; i?: number; y: number; from: number; moved: boolean; gesture: string; last: number } | null>(null);
  const [dragCol, setDragCol] = useState<number | null>(null);
  const norm = useRef<number[]>([]);
  const shown = shownLayers(view, mode, grads, draft);
  const now = withDraft(view.layers, draft);
  const first = groups && shown[0] ? condense(shown[0], groups) : null;
  const nn = (c: number, i: number) => neuronLabel(view, c, i);

  useEffect(() => {
    const g = paint(canvas.current, W, H);
    if (!g) return;
    const [pos, neg, ink, dim, accent, edited] = [...signColours(mode), "--c-ink", "--c-ink-dim", "--c-accent-strong", "--c-st-edited"].map(css);
    const rel = mode !== "w";
    // ∇: each band on its own scale (a band with a small share still shows), eased over time
    let scales = shown.map(() => 1);
    if (mode === "g") {
      scales = bandScales(shown, 0.98).map((s, l) => (norm.current[l] = norm.current[l] ? norm.current[l] * 0.92 + s * 0.08 : s));
    } else if (rel) {
      const all = allWeights({ ...view, layers: shown });
      scales = scales.map(() => Math.max(1e-12, percentile(all, 0.95)));
    }
    const lit = focus ?? hover;
    // a column's hover lights its bands; in ∇ only the band into it, the one its rate acts on
    const litOf = (l: number, i: number, j: number) => {
      if (band !== null) return l === band;
      if (!lit) return true;
      if (lit.i === undefined) return lit.col === l + 1 || (mode !== "g" && lit.col === l);
      return (lit.col === l + 1 && lit.i === i) || (lit.col === l && lit.i === j);
    };
    // with very many links, each neuron's eight strongest inputs, and every link of the lit neurons
    const total = shown.reduce((n, l) => n + l.w.length, 0);
    const few = total <= 6000;
    shown.forEach((full, l) => {
      const L = l === 0 && first ? first.layer : full;
      const real = (i: number, j: number) => (l === 0 && first ? first.member(i, j) : j);
      const scale = scales[l];
      const [a, b] = [geom.pos[l], geom.pos[l + 1]];
      const strokes: { j: number; i: number; colour: string; alpha: number; width: number; isHl: boolean }[] = [];
      let ink = 0;
      for (let i = 0; i < L.rows; i++) {
        let keep: Set<number> | null = null;
        if (!few) {
          const idx = Array.from({ length: L.cols }, (_, k) => k).sort((x, y) => Math.abs(L.w[i * L.cols + y]) - Math.abs(L.w[i * L.cols + x]));
          keep = new Set(idx.slice(0, 8));
        }
        for (let j = 0; j < L.cols; j++) {
          const w = L.w[i * L.cols + j];
          if (w === 0) continue;
          const on = litOf(l, i, real(i, j));
          if (keep && !keep.has(j) && !(lit && on)) continue;
          const isHl = sameLink(hl, { l, i, j: real(i, j) });
          let alpha: number;
          let width: number;
          if (rel) {
            const s = Math.min(1, Math.abs(w) / scale);
            alpha = isHl ? 1 : (on ? (mode === "g" ? 0.85 : 0.9) : 0.05) * (0.04 + 0.96 * s * s);
            width = isHl ? 4 : mode === "g" ? 0.4 + 2.6 * s : 0.4 + 3 * s;
          } else {
            alpha = isHl ? 1 : (on ? 0.85 : 0.07) * Math.min(1, Math.abs(w) * 0.9 + 0.08);
            width = isHl ? Math.min(6, 2 + Math.abs(w) * 1.5) : Math.min(4, 0.4 + Math.abs(w) * 1.2);
          }
          ink += alpha * width * Math.hypot(b[i][0] - a[j][0], b[i][1] - a[j][1]);
          strokes.push({ j, i, colour: w < 0 ? neg : pos, alpha, width, isHl });
        }
      }
      // with nothing picked, dense bands fade so their links cover about the same share of the area
      const fade = lit || band !== null ? 1 : inkScale(ink, Math.max(1, (geom.xs[l + 1] - geom.xs[l]) * H));
      for (const st of strokes) {
        g.strokeStyle = st.colour;
        g.globalAlpha = st.isHl ? 1 : st.alpha * fade;
        g.lineWidth = st.width;
        g.beginPath();
        g.moveTo(a[st.j][0], a[st.j][1]);
        g.bezierCurveTo(...wire(a[st.j], b[st.i]), b[st.i][0], b[st.i][1]);
        g.stroke();
      }
    });
    g.globalAlpha = 1;
    // a column's gain while it is dragged: a capsule round the column, wider as the gain grows
    if (draft?.kind === "gain" && draft.i === undefined) {
      const col = geom.pos[draft.col];
      const x = col[0][0];
      const y0 = col[0][1];
      const y1 = col[col.length - 1][1];
      const hw = Math.min(22, Math.max(5, 9 * Math.abs(draft.factor)));
      g.strokeStyle = edited;
      g.lineWidth = 2;
      g.setLineDash(draft.factor < 0 ? [4, 3] : []);
      g.beginPath();
      g.roundRect(x - hw, y0 - hw, hw * 2, y1 - y0 + hw * 2, hw);
      g.stroke();
      g.setLineDash([]);
      g.fillStyle = edited;
      g.font = "700 12px system-ui";
      g.textAlign = "center";
      g.fillText(`×${draft.factor.toFixed(2)}`, x, y1 + hw + 14);
    }
    const isAt = (n: Neuron | null, c: number, k: number) => !!n && n.col === c && (n.i === undefined || (c === 0 && groups ? groups.of[n.i] === k : n.i === k));
    geom.pos.forEach((col, c) =>
      col.forEach(([x, y], k) => {
        const block = c === 0 && groups ? groups.members[k] : null;
        const rr = block && block.length > 1 ? 6 : radius(sizes[c]);
        const isHover = isAt(hover, c, k);
        const isFocus = !!focus && focus.i !== undefined && isAt(focus, c, k);
        g.fillStyle = isHover || isFocus || (band !== null && (c === band || c === band + 1)) ? ink : dim;
        g.beginPath();
        if (block && block.length > 1) g.roundRect(x - rr, y - rr * 2, rr * 2, rr * 4, rr);
        else g.arc(x, y, isFocus ? rr + 2 : rr, 0, 7);
        g.fill();
        if (isFocus) {
          g.strokeStyle = accent;
          g.lineWidth = 2;
          g.beginPath();
          g.arc(x, y, rr + 5, 0, 7);
          g.stroke();
        }
        // a neuron's gain while it is dragged: a ring, larger as the gain grows, dashed below zero
        if (draft?.kind === "gain" && draft.i !== undefined && isAt({ col: draft.col, i: draft.i }, c, k)) {
          g.strokeStyle = edited;
          g.lineWidth = 2;
          g.setLineDash(draft.factor < 0 ? [3, 3] : []);
          g.beginPath();
          g.arc(x, y, rr * Math.min(2.4, Math.max(0.6, Math.abs(draft.factor))) + 3, 0, 7);
          g.stroke();
          g.setLineDash([]);
          g.font = "700 11px system-ui";
          g.fillStyle = edited;
          g.textAlign = "left";
          g.fillText(`×${draft.factor.toFixed(2)}`, x + rr * 2.4 + 6, y - 5);
        }
        const named = c === 0 || c === bands;
        const room = col.length < 2 || col[1][1] - col[0][1] >= 11;
        if (named && room) {
          g.fillStyle = dim;
          g.font = "12px system-ui";
          g.textAlign = c === 0 ? "right" : "left";
          g.fillText(block ? groups!.names[k] : nn(c, k).slice(0, 8), x + (c === 0 ? -10 : 10), y + 4);
        }
      }),
    );
    if (mode === "g") {
      // rates set by hand: a column's tinted strip, a neuron's ring (dashed, with a snowflake, when frozen), a weight's diamond
      for (const e of rates) {
        const kind = rateKind(e)!;
        const colour = css(RATE_COLOUR[kind]);
        const col = geom.pos[e.column];
        if (!col) continue;
        if (e.neuron === null || e.neuron === undefined) {
          const x = geom.xs[e.column];
          g.globalAlpha = 0.16;
          g.fillStyle = colour;
          g.beginPath();
          // the first and last columns carry their names beside them: the strip stays clear of them
          const [left, right] = e.column === 0 ? [6, 13] : e.column === geom.pos.length - 1 ? [13, 6] : [13, 13];
          g.roundRect(x - left, col[0][1] - 13, left + right, col[col.length - 1][1] - col[0][1] + 26, Math.min(left, right));
          g.fill();
          g.globalAlpha = 1;
          g.strokeStyle = colour;
          g.lineWidth = 1.5;
          g.setLineDash(kind === "frozen" ? [3, 3] : []);
          g.stroke();
          g.setLineDash([]);
        } else if (e.input === null || e.input === undefined) {
          const p = col[e.neuron];
          if (!p) continue;
          const rr = radius(sizes[e.column]);
          g.strokeStyle = colour;
          g.lineWidth = 2;
          g.setLineDash(kind === "frozen" ? [2.5, 2.5] : []);
          g.beginPath();
          g.arc(p[0], p[1], rr + 3.5, 0, 7);
          g.stroke();
          g.setLineDash([]);
          if (kind === "frozen") {
            // frozen: a dark disc with a snowflake, unlike a focused neuron's bright disc and solid ring
            g.fillStyle = css("--c-well");
            g.beginPath();
            g.arc(p[0], p[1], rr + 1, 0, 7);
            g.fill();
            g.lineWidth = 1.2;
            g.beginPath();
            for (let k = 0; k < 3; k++) {
              const t = (k * Math.PI) / 3 + Math.PI / 2;
              const r = Math.max(2.5, rr * 0.9);
              g.moveTo(p[0] - Math.cos(t) * r, p[1] - Math.sin(t) * r);
              g.lineTo(p[0] + Math.cos(t) * r, p[1] + Math.sin(t) * r);
            }
            g.stroke();
          }
        } else {
          const a = geom.pos[e.column - 1] ? posOf(e.column - 1, e.input) : undefined;
          const b = col[e.neuron];
          if (!a || !b) continue;
          const [mx, my] = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
          g.fillStyle = colour;
          g.beginPath();
          g.moveTo(mx, my - 5);
          g.lineTo(mx + 5, my);
          g.lineTo(mx, my + 5);
          g.lineTo(mx - 5, my);
          g.closePath();
          g.fill();
          if (sameLink(hl, { l: e.column - 1, i: e.neuron, j: e.input })) {
            g.font = "700 11px system-ui";
            g.textAlign = "center";
            g.fillText(rateLabel(e), mx, my - 16);
          }
        }
      }
    }
    const tag = (t: string, x: number, y: number, align: "center" | "left") => {
      g.font = "700 12px system-ui";
      const tw = g.measureText(t).width;
      const x0 = Math.min(W - tw - 12, align === "center" ? x - tw / 2 - 5 : x);
      g.fillStyle = css("--c-scrim");
      g.fillRect(x0, y - 11, tw + 10, 19);
      g.fillStyle = ink;
      g.textAlign = "left";
      g.fillText(t, x0 + 5, y + 3);
    };
    if (hl) {
      const L = shown[hl.l];
      const v = L.w[hl.i * L.cols + hl.j];
      const a = posOf(hl.l, hl.j);
      const b = geom.pos[hl.l + 1][hl.i];
      tag(`${nn(hl.l, hl.j)} → ${nn(hl.l + 1, hl.i)}  ${(mode === "d" ? "Δ " : mode === "g" ? "∇ " : "") + signed(v)}`, (a[0] + b[0]) / 2, (a[1] + b[1]) / 2, "center");
    } else if (hover && hover.i !== undefined && hover.col > 0 && !gainDrag.current) {
      // the neuron under the mouse: its name, and its bias (Δ: the bias's change) or, in ∇, its rate
      const p = geom.pos[hover.col][hover.i];
      const bias = shown[hover.col - 1]?.b?.[hover.i];
      const e = rateOf(rates, hover.col, hover.i);
      const value = mode === "g" ? (e ? rateLabel(e) : scaleLabel(1)) : bias === undefined || mode === "d" && !view.ref ? "" : `${mode === "d" ? "Δb" : "b"} ${signed(bias)}`;
      if (p) tag(value ? `${nn(hover.col, hover.i)} · ${value}` : nn(hover.col, hover.i), p[0] + radius(sizes[hover.col]) + 8, p[1] - 12, "left");
    }
    const glow = (x: number) => {
      const grd = g.createLinearGradient(x - 22, 0, x + 22, 0);
      grd.addColorStop(0, "transparent");
      grd.addColorStop(0.5, css("--c-glow"));
      grd.addColorStop(1, "transparent");
      g.fillStyle = grd;
      g.fillRect(x - 22, 30, 44, H - 36);
    };
    if (hover && hover.i === undefined) glow(geom.xs[hover.col]);
    if (band !== null && geom.xs[band + 1] !== undefined) [band, band + 1].forEach((c) => glow(geom.xs[c]));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [view, mode, grads, focus, hover, hl, draft, rates, band, W, H]);

  const at = (e: React.PointerEvent | React.MouseEvent) => {
    const r = canvas.current!.getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top] as const;
  };
  const neuronAt = (x: number, y: number): { col: number; i: number } | null => {
    let best: { col: number; i: number } | null = null;
    let bd = 100;
    geom.pos.forEach((col, c) =>
      col.forEach(([px, py], k) => {
        const d = (px - x) ** 2 + (py - y) ** 2;
        if (d < bd) [bd, best] = [d, { col: c, i: k }];
      }),
    );
    if (!best || !groups || (best as { col: number }).col !== 0) return best;
    const m = groups.members[(best as { i: number }).i];
    return m.length === 1 ? { col: 0, i: m[0] } : null; // a block of inputs is not one neuron
  };
  const linkAt = (x: number, y: number): Link | null => {
    if (!focus) return null;
    let best: Link | null = null;
    let bd = 36;
    for (const k of linksOf(focus, sizes)) {
      // into a block, only the link that stands for it is drawn, and picked
      if (k.l === 0 && groups && first && first.member(k.i, groups.of[k.j]) !== k.j) continue;
      const a = posOf(k.l, k.j);
      const b = geom.pos[k.l + 1][k.i];
      const d = wireDist2(a, b, x, y);
      if (d < bd) [bd, best] = [d, { l: k.l, i: k.i, j: k.j }];
    }
    return best;
  };
  const weightOf = (k: Link) => now[k.l].w[k.i * now[k.l].cols + k.j];
  const canEdit = mode !== "g";
  /** What a rate edit at this point acts on: a neuron (not an input) or a picked neuron's weight. */
  const targetAt = (x: number, y: number): Target | null => {
    const n = neuronAt(x, y);
    if (n) return n.col > 0 ? { column: n.col, neuron: n.i } : null;
    const k = linkAt(x, y);
    return k ? { column: k.l + 1, neuron: k.i, input: k.j } : null;
  };
  const startRate = (t: Target, y: number, i?: number) => {
    rateDrag.current = { t, i, y, from: rateOf(rates, t.column, t.neuron, t.input)?.scale ?? 1, moved: false, gesture: newGestureId(), last: NaN };
  };
  /** A rate drag moved: true while one is going. */
  const moveRate = (clientY: number) => {
    const d = rateDrag.current;
    if (!d) return false;
    if (Math.abs(clientY - d.y) > 3) d.moved = true;
    const scale = rateAfterDrag(d.from, clientY - d.y);
    if (d.moved && scale !== d.last) {
      d.last = scale;
      rateEdits.set(d.t, scale, d.gesture);
    }
    return true;
  };
  // the wheel sets learning rates in the ∇ view (a native listener: React's wheel events cannot stop the page scrolling)
  const wheelRef = useRef<(e: WheelEvent) => void>(() => {});
  wheelRef.current = (e: WheelEvent) => {
    if (mode !== "g") return;
    const head = (e.target as HTMLElement).closest<HTMLElement>("[data-col]");
    const r = canvas.current!.getBoundingClientRect();
    const t: Target | null = head ? (Number(head.dataset.col) > 0 ? { column: Number(head.dataset.col) } : null) : targetAt(e.clientX - r.left, e.clientY - r.top);
    if (!t) return;
    e.preventDefault();
    rateEdits.wheel(t, Math.max(-3, Math.min(3, e.deltaY / 100)));
  };
  useEffect(() => {
    const el = box.current!;
    const on = (e: WheelEvent) => wheelRef.current(e);
    el.addEventListener("wheel", on, { passive: false });
    return () => el.removeEventListener("wheel", on);
  }, []);
  const gradHelp = RATE_KEYS;

  return (
    <div className="weights-net" ref={box}>
      <canvas
        ref={canvas}
        style={{ width: W, height: H }}
        {...(mode === "g"
          ? helpAttrs("Network", "How hard training pushes each weight, each band on its own scale. Click a neuron to reach its weights.", gradHelp)
          : helpAttrs("Network", "Every weight, red above zero, blue below. Drag a neuron to scale its weights; click it to edit them one by one.", `Right-click goes back to the ${latestPoint(view)} weights`))}
        onPointerMove={(e) => {
          const [x, y] = at(e);
          const ld = linkDrag.current;
          if (ld) {
            edits.link(ld.link, +(ld.w0 - (e.clientY - ld.y) / 40).toFixed(3));
            return;
          }
          if (moveRate(e.clientY)) return;
          const gd = gainDrag.current;
          if (gd) {
            if (Math.abs(e.clientY - gd.y) > 3) gd.moved = true;
            if (gd.moved) edits.gain(gd.col, gd.i, gainAt(e.clientY - gd.y));
            return;
          }
          const n = neuronAt(x, y);
          const k = n ? null : linkAt(x, y);
          if (n?.col !== hover?.col || n?.i !== hover?.i) setHover(n);
          if (!sameLink(k, hl)) setHl(k);
          e.currentTarget.style.cursor = n || k ? "ns-resize" : "default";
        }}
        onPointerLeave={() => {
          if (gainDrag.current || linkDrag.current || rateDrag.current) return;
          setHover(null);
          setHl(null);
        }}
        onPointerDown={(e) => {
          if (e.button !== 0) return;
          const [x, y] = at(e);
          if (e.altKey && mode === "g") {
            const t = targetAt(x, y);
            if (t) rateEdits.freeze(t);
            return;
          }
          const n = neuronAt(x, y);
          if (n) {
            e.currentTarget.setPointerCapture(e.pointerId);
            if (canEdit) gainDrag.current = { ...n, y: e.clientY, moved: false };
            else if (n.col > 0) startRate({ column: n.col, neuron: n.i }, e.clientY, n.i);
            else setFocus(focus && focus.col === 0 && focus.i === n.i ? null : n); // an input has no rate: a click picks it
            return;
          }
          const k = linkAt(x, y);
          if (k && canEdit) {
            e.currentTarget.setPointerCapture(e.pointerId);
            linkDrag.current = { link: k, y: e.clientY, w0: weightOf(k) };
            setHl(k);
            return;
          }
          if (focus) setFocus(null); // a click on nothing lets the neuron go
        }}
        onPointerUp={() => {
          if (linkDrag.current) {
            linkDrag.current = null;
            edits.end();
            return;
          }
          const r = rateDrag.current;
          if (r) {
            rateDrag.current = null;
            if (!r.moved && r.i !== undefined) setFocus(focus && focus.col === r.t.column && focus.i === r.i ? null : { col: r.t.column, i: r.i });
            return;
          }
          const d = gainDrag.current;
          if (!d) return;
          gainDrag.current = null;
          if (d.moved) edits.end();
          else if (!d.moved && d.i !== undefined) setFocus(focus && focus.col === d.col && focus.i === d.i ? null : { col: d.col, i: d.i });
        }}
        onContextMenu={(e) => {
          e.preventDefault();
          const [x, y] = at(e);
          if (mode === "g") {
            const t = targetAt(x, y);
            if (t) rateEdits.reset(t);
            return;
          }
          const n = neuronAt(x, y);
          if (n) return edits.restore(n.col, n.i);
          const k = linkAt(x, y);
          if (k) edits.restoreLink(k);
        }}
      />
      {geom.xs.map((x, c) => (
        <div
          key={c}
          className="weights-col-head"
          style={{ left: x }}
          data-col={c}
          data-drag={dragCol === c || undefined}
          data-lit={(band !== null && (c === band || c === band + 1)) || undefined}
          {...(mode === "g"
            ? c > 0
              ? helpAttrs(`${colName(c, bands)} learning rate`, "The rate of this column's incoming weights and biases, relative to the layer's.", gradHelp)
              : helpAttrs("Inputs", "The inputs have no rate: set it on the columns after them.")
            : helpAttrs(`${colName(c, bands)} gain`, `Drag up or down: every weight into and out of ${c === 0 ? "the inputs" : c === bands ? "the outputs" : "this layer"} scales together, through zero.`, `Right-click goes back to the ${latestPoint(view)} weights`))}
          onPointerEnter={() => !gainDrag.current && !rateDrag.current && setHover({ col: c })}
          onPointerLeave={() => !gainDrag.current && !rateDrag.current && setHover(null)}
          onPointerDown={(e) => {
            if (e.button !== 0) return;
            if (mode === "g") {
              if (c === 0) return;
              if (e.altKey) return rateEdits.freeze({ column: c });
              e.currentTarget.setPointerCapture(e.pointerId);
              startRate({ column: c }, e.clientY);
              setDragCol(c);
              return;
            }
            e.currentTarget.setPointerCapture(e.pointerId);
            gainDrag.current = { col: c, y: e.clientY, moved: true };
            setDragCol(c);
          }}
          onPointerMove={(e) => {
            if (moveRate(e.clientY)) return;
            const d = gainDrag.current;
            if (d && d.i === undefined && d.col === c) edits.gain(c, undefined, gainAt(e.clientY - d.y));
          }}
          onPointerUp={() => {
            setDragCol(null);
            if (rateDrag.current) {
              rateDrag.current = null;
              return;
            }
            if (!gainDrag.current) return;
            gainDrag.current = null;
            edits.end();
          }}
          onContextMenu={(e) => {
            e.preventDefault();
            if (mode !== "g") edits.restore(c);
            else if (c > 0) rateEdits.reset({ column: c });
          }}
        >
          {colName(c, bands)}
          {mode === "g" && <ColumnRate rate={rateOf(rates, c)} />}
        </div>
      ))}
    </div>
  );
}

function ColumnRate({ rate }: { rate: Rate | undefined }) {
  if (!rate) return null;
  return (
    <i className="rate-tag" data-kind={rateKind(rate)}>
      {rateLabel(rate)}
    </i>
  );
}

const RULER_HELP = "The ruler under it is fixed: its lit stretch is the bars' span.";

function Side(props: Shared & { hover: Neuron | null; band: number | null; setBand: (b: number | null) => void }) {
  const { view, mode, grads, focus, hover, hl, draft, running, rates, band, setBand } = props;
  // the trace over steps follows the band pointed at, else the focused neuron's, else the whole net
  const tb = traceBand({ band: mode === "g" && !focus ? band : null, hl, hover, focus });
  const trace = (kind: "delta" | "grad") => <WeightsTrace trace={grads?.trace ?? null} kind={kind} band={tb} who={tb === null ? "" : bandNames(view.layers.length)[tb]} running={running} />;
  const traced = mode === "g" ? trace("grad") : mode === "d" && view.ref?.name === "original" ? trace("delta") : null;
  if (focus) return <NeuronPanel {...props} focus={focus} below={traced} />;
  const now = withDraft(view.layers, draft);
  if (mode === "g") {
    return (
      <div className="weights-side">
        <ShareStream grads={grads} bands={view.layers.length} rates={rates} hover={hover} hl={hl} band={band} setBand={setBand} running={running} who={hover?.i !== undefined ? neuronLabel(view, hover.col, hover.i) : hl ? "weight" : ""} />
        {traced}
      </div>
    );
  }
  if (mode === "d" && view.ref) {
    const delta = allParams({ layers: difference(now, view.ref.layers) });
    return (
      <div className="weights-side">
        <div className="weights-side-fill" {...helpAttrs("Change", `How far each weight and bias has moved. ${RULER_HELP}`)}>
          <WeightsHistogram values={delta} ruler="grow" title={`Δ ${refLabel(view.ref.name)}`} colours="d" className="weights-hist weights-hist-fill" />
        </div>
        {traced}
      </div>
    );
  }
  const values = allParams({ layers: now });
  return (
    <div className="weights-side">
      <div className="weights-side-fill" {...helpAttrs("Weights now", `Every weight and bias, blue below zero, red above. ${RULER_HELP}`)}>
        <WeightsHistogram values={values} ruler={rulerMax(props.layer.net)} title={countLabel(values.length)} className="weights-hist weights-hist-fill" />
      </div>
    </div>
  );
}

/** Each band's share of the gradient over the last steps, stacked; pointing at the network lights its
 * part, and pointing at a band lights its columns and links. A frozen band is hatched grey. */
function ShareStream({ grads, bands, rates, hover, hl, band, setBand, running, who }: { grads: Grads | null; bands: number; rates: Rate[]; hover: Neuron | null; hl: Link | null; band: number | null; setBand: (b: number | null) => void; running: boolean; who: string }) {
  const box = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const { w: W, h: H } = useSize(box);
  const bandAtPoint = useRef<(x: number, y: number) => number | null>(() => null);
  useEffect(() => {
    bandAtPoint.current = () => null;
    const g = paint(canvas.current, W, H);
    if (!g) return;
    const [ink, dim, faint, line] = ["--c-ink", "--c-ink-dim", "--c-ink-faint", "--c-line"].map(css);
    g.font = "600 12px system-ui";
    g.textAlign = "left";
    g.fillStyle = ink;
    g.fillText("Gradient share by layer", 12, 18);
    if (!grads || !grads.shares.length) {
      g.fillStyle = faint;
      g.font = "12px system-ui";
      g.textAlign = "center";
      g.fillText(running ? "Recording…" : "Not training", W / 2, H / 2 + 10);
      return;
    }
    const names = bandNames(bands);
    const frozen = names.map((_, l) => !!rateOf(rates, l + 1)?.frozen);
    const hs = smoothShares(grads.shares);
    const n = hs.length;
    const pad = { l: 40, r: 104, t: 32, b: 40 };
    const iw = W - pad.l - pad.r;
    const ih = H - pad.t - pad.b;
    const X = (k: number) => pad.l + ((k + 300 - n) / 299) * iw;
    const Y = (v: number) => pad.t + ih - v * ih;
    const stacks = hs.map(stack);
    // a column's hover lights the band into it: the one its learning rate acts on
    const outline = band !== null ? [band] : hover && hover.i === undefined && hover.col > 0 ? [hover.col - 1] : [];
    const part: Record<number, number> = band !== null ? {} : hover && hover.i !== undefined ? neuronShare(grads.layers, hover.col, hover.i) : hl ? { [hl.l]: linkShare(grads.layers, hl.l, hl.i, hl.j) } : {};
    const dimmed = outline.length > 0 || Object.keys(part).length > 0;
    const shape = (lo: (k: number) => number, hi: (k: number) => number) => {
      g.beginPath();
      for (let k = 0; k < n; k++) (k ? g.lineTo : g.moveTo).call(g, X(k), Y(hi(k)));
      for (let k = n - 1; k >= 0; k--) g.lineTo(X(k), Y(lo(k)));
      g.closePath();
    };
    const last = stacks[n - 1];
    const labelYs = spreadLabels(last.map(([lo, hi]) => Y((lo + hi) / 2) + 4), 13, pad.t + 8, pad.t + ih + 4);
    for (let l = 0; l < bands; l++) {
      const colour = css(`--c-band-${(l % 4) + 1}`);
      const lo = (k: number) => stacks[k][l][0];
      const hi = (k: number) => stacks[k][l][1];
      const frac = part[l];
      const lit = outline.includes(l);
      g.fillStyle = colour;
      if (frozen[l]) {
        g.filter = "saturate(0)";
        g.globalAlpha = 0.3;
      } else if (dimmed && !lit) {
        // the rest step back: grey and faint, so the lit part stands out in so little room
        g.filter = "saturate(0.15)";
        g.globalAlpha = frac !== undefined ? 0.4 : 0.22;
      } else {
        g.globalAlpha = 0.85;
      }
      if (lit) {
        g.globalAlpha = 1;
        g.shadowColor = colour;
        g.shadowBlur = 14;
      }
      shape(lo, hi);
      g.fill();
      g.filter = "none";
      g.shadowBlur = 0;
      if (frozen[l]) {
        // frozen: hatched, its share still shown, as training would push it
        g.save();
        shape(lo, hi);
        g.clip();
        g.globalAlpha = 0.5;
        g.strokeStyle = css("--c-frozen");
        g.lineWidth = 1;
        g.beginPath();
        for (let x = pad.l - ih; x < pad.l + iw; x += 6) {
          g.moveTo(x, pad.t + ih);
          g.lineTo(x + ih, pad.t);
        }
        g.stroke();
        g.restore();
      }
      if (lit) {
        g.globalAlpha = 1;
        g.strokeStyle = ink;
        g.lineWidth = 1.5;
        shape(lo, hi);
        g.stroke();
      }
      if (frac !== undefined) {
        // the pointed neuron's (or weight's) part of this band, lit along its bottom
        g.globalAlpha = 1;
        g.fillStyle = colour;
        g.shadowColor = colour;
        g.shadowBlur = 14;
        shape(lo, (k) => lo(k) + (hi(k) - lo(k)) * frac);
        g.fill();
        g.shadowBlur = 0;
        g.strokeStyle = ink;
        g.lineWidth = 1;
        g.stroke();
      }
      g.globalAlpha = 1;
      g.fillStyle = frac !== undefined || lit ? ink : dimmed || frozen[l] ? faint : dim;
      g.font = frac !== undefined || lit ? "600 11.5px system-ui" : "11.5px system-ui";
      g.textAlign = "left";
      const label = frac !== undefined ? `${who} ${Math.round(frac * 100)}%` : `${names[l]} ${frozen[l] ? "frozen" : `${Math.round((last[l][1] - last[l][0]) * 100)}%`}`;
      g.fillText(label, pad.l + iw + 6, labelYs[l]);
    }
    g.strokeStyle = line;
    g.lineWidth = 1;
    g.strokeRect(pad.l + 0.5, pad.t + 0.5, iw, ih);
    g.fillStyle = faint;
    g.font = "11px system-ui";
    g.textAlign = "right";
    g.fillText("100%", pad.l - 5, pad.t + 8);
    g.fillText("0%", pad.l - 5, pad.t + ih);
    g.textAlign = "left";
    g.fillText("300 steps ago", pad.l, pad.t + ih + 14);
    g.textAlign = "right";
    g.fillText("now", pad.l + iw, pad.t + ih + 14);
    g.textAlign = "left";
    g.fillText(`Clipped ${grads.clipped} / ${grads.of} steps`, 12, H - 8);
    // what is under the mouse: a band in the plot, or a band's label
    bandAtPoint.current = (x, y) => {
      if (x > pad.l + iw && y > pad.t - 6 && y < pad.t + ih + 10) {
        let best: number | null = null;
        labelYs.forEach((ly, l) => Math.abs(ly - 4 - y) < 7 && (best = l));
        return best;
      }
      if (x < pad.l || x > pad.l + iw || y < pad.t || y > pad.t + ih) return null;
      const k = Math.max(0, Math.min(n - 1, Math.round(((x - pad.l) / iw) * 299 - 300 + n)));
      return bandAt(stacks[k], (pad.t + ih - y) / ih);
    };
  }, [grads, bands, rates, hover, hl, band, running, who, W, H]);
  return (
    <div className="weights-side-fill" ref={box} {...helpAttrs("Gradient share by layer", "Each layer's share of the gradient, smoothed over the last 300 steps. A frozen layer is hatched.", "Point at a band, a column, a neuron or a weight to light its part")}>
      <canvas
        ref={canvas}
        style={{ width: W, height: H }}
        onPointerMove={(e) => {
          const r = e.currentTarget.getBoundingClientRect();
          const b = bandAtPoint.current(e.clientX - r.left, e.clientY - r.top);
          if (b !== band) setBand(b);
        }}
        onPointerLeave={() => band !== null && setBand(null)}
      />
    </div>
  );
}

const fmtAxis = (v: number) => (v >= 10 ? v.toFixed(0) : v >= 1 ? v.toFixed(1) : +v.toPrecision(2) + "");
const ROW_MIN = 4; // px: a wide layer's rows scroll rather than shrink further

/** The picked neuron: its bias and its weights in and out, as bars from a zero line, under a scale;
 * drag a bar along its own axis to change it. A wide layer's rows scroll. */
function NeuronPanel({ layer, view, mode, grads, focus, setFocus, hl, setHl, draft, setDraft, setDragging, running, below }: Shared & { focus: { col: number; i: number }; below?: React.ReactNode }) {
  const box = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const { w: W, h: H } = useSize(box);
  const sizes = columnSizes(view);
  const bands = view.layers.length;
  const edits = useEdits(layer, view, setDraft, setDragging, running);
  type Row = { k: Link } | { bias: { l: number; i: number } };
  const items = useRef<{ row: Row; perPx: number; hit: (x: number, y: number) => boolean }[]>([]);
  const drag = useRef<{ row: Row; x: number; v0: number; perPx: number } | null>(null);
  const [hoverBias, setHoverBias] = useState(false);
  const shown = shownLayers(view, mode, grads, draft);
  const now = withDraft(view.layers, draft);
  const val = (k: Link, ls = shown) => ls[k.l].w[k.i * ls[k.l].cols + k.j];
  const biasOf = (ls: WeightLayer[]) => (focus.col > 0 ? ls[focus.col - 1]?.b?.[focus.i] : undefined);
  const nn = (c: number, i: number) => neuronLabel(view, c, i);
  const ks = linksOf(focus, sizes);
  const ins = ks.filter((k) => k.dir === "in");
  const outs = ks.filter((k) => k.dir === "out");
  const canEdit = mode !== "g";
  const bias = biasOf(shown);
  const hasBias = focus.col > 0 && !!view.layers[focus.col - 1]?.b;
  const TOP = 34; // the title and the scale above the rows
  const longest = Math.max(ins.length + (hasBias ? 1 : 0), outs.length);
  const CH = Math.max(H, TOP + longest * ROW_MIN + 4);

  useEffect(() => {
    const g = paint(canvas.current, W, CH);
    if (!g) return;
    const [pos, neg, dim, faint, line, ink] = [...signColours(mode), "--c-ink-dim", "--c-ink-faint", "--c-line", "--c-ink"].map(css);
    const mags = ks.map((k) => Math.abs(val(k))).sort((a, b) => a - b);
    const m = Math.max(mode === "w" ? 0.5 : 1e-9, mags[Math.floor((mags.length - 1) * 0.9)] ?? 0); // one huge weight does not shrink the rest
    items.current = [];
    const groups = ([[ins, `IN · ${ins.length} from ${colName(focus.col - 1, bands)}`, hasBias], [outs, `OUT · ${outs.length} to ${colName(focus.col + 1, bands)}`, false]] as const).filter(([a]) => a.length);
    const gw = (W - (groups.length - 1) * 12) / groups.length;
    groups.forEach(([arr, title, withBias], gi) => {
      const x0 = gi * (gw + 12);
      const rows: { row: Row; v: number; name: string }[] = [
        ...(withBias && bias !== undefined ? [{ row: { bias: { l: focus.col - 1, i: focus.i } }, v: bias, name: "bias" }] : []),
        ...arr.map((k) => ({ row: { k } as Row, v: val(k), name: k.dir === "in" ? nn(k.l, k.j) : nn(k.l + 1, k.i) })),
      ];
      const rh = Math.max(ROW_MIN, Math.min(16, (CH - TOP - 2) / rows.length));
      const labels = rh >= 10;
      const cx = x0 + gw / 2 + (labels ? 14 : 0);
      const half = gw / 2 - (labels ? 16 : 2);
      g.font = "600 11.5px system-ui";
      g.fillStyle = faint;
      g.textAlign = "left";
      g.fillText(title, x0, 11);
      // the scale: zero in the middle, the bars' reach at the ends
      g.font = "10.5px system-ui";
      g.fillStyle = faint;
      g.strokeStyle = line;
      g.lineWidth = 1;
      g.beginPath();
      g.moveTo(cx - half, TOP - 4.5);
      g.lineTo(cx + half, TOP - 4.5);
      for (const x of [cx - half, cx, cx + half]) {
        g.moveTo(Math.round(x) + 0.5, TOP - 8);
        g.lineTo(Math.round(x) + 0.5, TOP - 2);
      }
      g.stroke();
      g.textAlign = "left";
      g.fillText(`−${fmtAxis(m)}`, cx - half, TOP - 10);
      g.textAlign = "center";
      g.fillText("0", cx, TOP - 10);
      g.textAlign = "right";
      g.fillText(`+${fmtAxis(m)}`, cx + half, TOP - 10);
      g.strokeStyle = dim;
      g.beginPath();
      g.moveTo(Math.round(cx) + 0.5, TOP);
      g.lineTo(Math.round(cx) + 0.5, TOP + rh * rows.length);
      g.stroke();
      rows.forEach(({ row, v, name }, r) => {
        const y = TOP + r * rh;
        const len = Math.min(1, Math.abs(v) / m) * half;
        const on = "k" in row ? sameLink(row.k, hl) : hoverBias;
        if (on) {
          g.fillStyle = ink;
          g.globalAlpha = 0.08;
          g.fillRect(x0, y, gw, rh);
        }
        g.fillStyle = v < 0 ? neg : pos;
        g.globalAlpha = on ? 1 : 0.85;
        const gap = rh > 5 ? 1 : 0;
        g.fillRect(v < 0 ? cx - len : cx, y + gap, Math.max(1, len), Math.max(1, rh - 2 * gap));
        g.globalAlpha = 1;
        if ("bias" in row) {
          // the bias: its own row, set apart by a line under it
          g.strokeStyle = line;
          g.beginPath();
          g.moveTo(x0, y + rh + 0.5);
          g.lineTo(x0 + gw, y + rh + 0.5);
          g.stroke();
        }
        if (labels || "bias" in row) {
          g.font = "bias" in row ? "italic 11px system-ui" : "11px system-ui";
          g.fillStyle = dim;
          g.textAlign = "left";
          g.fillText(name, x0, y + Math.min(rh, 13) - 3);
        }
        items.current.push({ row, perPx: m / half, hit: (x, yy) => x >= x0 && x <= x0 + gw && yy >= y && yy < y + rh });
      });
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [view, mode, grads, focus, hl, hoverBias, draft, W, CH]);

  const hitAt = (e: React.PointerEvent | React.MouseEvent) => {
    const r = canvas.current!.getBoundingClientRect();
    const x = e.clientX - r.left;
    const y = e.clientY - r.top;
    return items.current.find((it) => it.hit(x, y)) ?? null;
  };
  const read = hl && ks.some((k) => sameLink(k, hl)) ? hl : null;
  const v = read ? val(read) : hoverBias && bias !== undefined ? bias : 0;
  const prefix = mode === "d" ? "Δ " : mode === "g" ? "∇ " : "";
  return (
    <div className="weights-side">
      <div className="weights-nhead">
        <b>
          {colName(focus.col, bands)} · {nn(focus.col, focus.i)}
        </b>
        <span className="neuron-gap" />
        <button type="button" className="weights-x" aria-label="Let go" onClick={() => setFocus(null)} {...helpAttrs("Let go", "Back to the whole network.")}>
          <CloseIcon />
        </button>
      </div>
      <div className="weights-side-fill weights-side-scroll" ref={box} {...helpAttrs("Weights in and out", canEdit ? "The neuron's bias and every weight into and out of it, as bars from zero." : "How hard training pushes the neuron's bias and each weight in and out.", canEdit ? `Drag left or right · Right-click goes back to the ${latestPoint(view)} value` : undefined)}>
        <canvas
          ref={canvas}
          style={{ width: W, height: CH }}
          onPointerMove={(e) => {
            const d = drag.current;
            if (d) {
              const value = +(d.v0 + (e.clientX - d.x) * d.perPx).toFixed(3);
              return "k" in d.row ? edits.link(d.row.k, value) : edits.bias(d.row.bias.l, d.row.bias.i, value);
            }
            const it = hitAt(e);
            const k = it && "k" in it.row ? it.row.k : null;
            if (!sameLink(k, hl)) setHl(k);
            const b = !!it && "bias" in it.row;
            if (b !== hoverBias) setHoverBias(b);
            e.currentTarget.style.cursor = it && canEdit ? "ew-resize" : "default";
          }}
          onPointerLeave={() => {
            if (drag.current) return;
            setHl(null);
            setHoverBias(false);
          }}
          onPointerDown={(e) => {
            if (e.button !== 0 || !canEdit) return;
            const it = hitAt(e);
            if (!it) return;
            e.currentTarget.setPointerCapture(e.pointerId);
            drag.current = { row: it.row, x: e.clientX, perPx: it.perPx, v0: "k" in it.row ? val(it.row.k, now) : (biasOf(now) ?? 0) };
          }}
          onPointerUp={() => {
            if (!drag.current) return;
            drag.current = null;
            edits.end();
          }}
          onContextMenu={(e) => {
            e.preventDefault();
            if (!canEdit) return;
            const it = hitAt(e);
            if (!it) return;
            if ("k" in it.row) edits.restoreLink(it.row.k);
            else edits.restoreBias(it.row.bias.l, it.row.bias.i);
          }}
        />
      </div>
      <div className="weights-nread">
        {read && (
          <>
            <b>
              {nn(read.l, read.j)} → {nn(read.l + 1, read.i)}
            </b>{" "}
            <span data-sign={v < 0 ? "neg" : "pos"}>{prefix + signed(v)}</span>
          </>
        )}
        {!read && hoverBias && bias !== undefined && (
          <>
            <b>bias</b> <span data-sign={v < 0 ? "neg" : "pos"}>{prefix + signed(v)}</span>
          </>
        )}
      </div>
      {below}
    </div>
  );
}
