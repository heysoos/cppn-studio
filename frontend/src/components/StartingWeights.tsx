// The Network tab's "Weights", top to bottom: New seed and the button that opens the weights drawer
// under the canvas; a histogram of every weight; the weight and bias scales on one pad beside a
// larger picture of the chosen draw; how a tanh network's weights are drawn from its seed (a tile
// per way, each showing the picture that draw gives this layer and the shape of its spread).
// Pictures take the canvas's shape. While the pad is dragged the picture and the histogram follow
// it; the network changes when the drag ends.
import { type CSSProperties, useEffect, useLayoutEffect, useRef, useState } from "react";
import type { CPPNLayer, InitScheme, NetworkSpec } from "../protocol";
import { DEFAULT_NET } from "../protocol";
import { helpAttrs } from "../kit/help";
import { Block } from "../kit/Card";
import { Setting } from "../kit/Setting";
import { onFrame, onMessage, send } from "../net/socket";
import { Paced, PictureTargets } from "../render/livePictures";
import { drawOwnLook, lookKey, rawPicture, type RawPicture } from "../render/ownLook";
import { NETWORK } from "../settings/network";
import { useApp } from "../state/store";
import { redrawn, type Busy } from "../weights/busy";
import { initTiles, rememberTile } from "../weights/initTiles";
import { glyphSample, paramTotal, rulerMax, sampleParams } from "../weights/draws";
import { useWeights } from "../weights/useWeights";
import { allParams } from "../weights/view";
import { Button } from "./controls";
import { DiceIcon, WeightsIcon } from "./icons";
import { countLabel, WeightsHistogram } from "./WeightsHistogram";
import { RestoreIcons, StatusChip } from "./WeightsStatus";

type InitProps = Partial<Pick<NetworkSpec, "init" | "init_weight" | "init_bias" | "init_nu" | "init_k">>;

/** Draws with their own fixed spreads: the pad does not apply to them. */
const FIXED: InitScheme[] = ["classic", "xavier", "kaiming"];
const css = (name: string) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

/** A canvas drawn at its laid-out size whenever that size or `deps` change. */
function useCanvas(draw: (g: CanvasRenderingContext2D, w: number, h: number) => void, deps: unknown[]) {
  const ref = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState({ w: 0, h: 0 });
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
  }, [size, ...deps]);
  return ref;
}

const npdf = (x: number) => Math.exp((-x * x) / 2) / Math.sqrt(2 * Math.PI);

/** The shape of a draw's spread: its bars and their outline, against a dashed unit normal. */
export function InitGlyph({ scheme, on }: { scheme: InitScheme; on: boolean }) {
  const ref = useCanvas(
    (g, W, H) => {
      const vals = glyphSample(scheme);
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
      g.setLineDash([2, 2]);
      g.strokeStyle = css("--c-ink-faint");
      g.lineWidth = 1;
      g.beginPath();
      for (let x = lo; x <= hi; x += 0.05) (x === lo ? g.moveTo : g.lineTo).call(g, X(x), Y(npdf(x)));
      g.stroke();
      g.setLineDash([]);
      g.strokeStyle = ink;
      g.lineWidth = 1.8;
      g.beginPath();
      dens
        .map((p, i) => (dens[i - 1] ?? p) * 0.25 + p * 0.5 + (dens[i + 1] ?? p) * 0.25)
        .forEach((p, i) => (i ? g.lineTo : g.moveTo).call(g, X(lo + (i + 0.5) * bw), Y(p)));
      g.stroke();
      if (zeros / vals.length > 0.2) {
        g.fillStyle = ink;
        g.fillRect(X(0) - 1.5, 3, 3, H - 6); // sparse: the spike at zero
      }
      if (scheme === "orthogonal") {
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
    [scheme, on],
  );
  return <canvas ref={ref} className="init-glyph" aria-hidden />;
}

const PREVIEW_PX = 112; // the long side of each preview, drawn by the engine
const SETTLE_MS = 60; // the tiles are asked for again shortly after a change
const STUCK_MS = 1500; // a drag picture that never comes back stops holding up the next
let initReq = 4_000_000;

/** What a draw would look like on this layer: each way's picture at the set scales, and while the pad
 *  is dragged, the chosen way's picture at the dragged scales, as fast as the engine draws it. */
function useInitPictures(layer: CPPNLayer, scheme: InitScheme, props: InitProps, drag: InitProps | null): (name: string) => (el: HTMLCanvasElement | null) => void {
  const targets = useRef(new PictureTargets<HTMLCanvasElement>((el) => el.isConnected));
  const raws = useRef<Map<string, RawPicture>>(null!);
  const latest = useRef({ req: 0, order: [] as string[] });
  const current = useRef(layer);
  current.current = layer;
  const canvas = useApp((s) => s.doc!.canvas);
  const look = lookKey(layer);
  const itemsFor = (p: InitProps, only?: InitScheme) =>
    NETWORK.init.options.filter((o) => !only || o.value === only).map(({ value }) => ({ name: value, net: FIXED.includes(value) ? { init: value } : { ...p, init: value } }));
  const payload = JSON.stringify(itemsFor(props));
  const dragPayload = drag ? JSON.stringify(itemsFor(drag, scheme)) : null;
  const own = JSON.stringify([layer.net, layer.z, canvas.width_px, canvas.height_px]);
  const tilesKey = `${own}|${payload}`;
  const asked = useRef({ req: 0, key: "" }); // the last request for every tile, not a drag's
  raws.current ??= initTiles(layer.id, tilesKey) ?? new Map();
  const draw = (name: string) => targets.current.targets(name).forEach((el) => drawOwnLook(el, raws.current.get(name), current.current));
  const ask = (items: string) => {
    latest.current = { req: ++initReq, order: [] };
    send({ type: "variations", layer: current.current.id, mode: "init", size: PREVIEW_PX, req: latest.current.req, items: JSON.parse(items) });
    return latest.current.req;
  };
  const stuck = useRef<ReturnType<typeof setTimeout>>();
  const dragReq = useRef(0);
  const paced = useRef<Paced<string>>();
  const pacer = () =>
    new Paced<string>((items) => {
      dragReq.current = ask(items);
      clearTimeout(stuck.current);
      stuck.current = setTimeout(() => paced.current?.done(), STUCK_MS);
    });

  // only the newest request's pictures are drawn: an older one finishing late never paints over it
  useEffect(() => {
    const offMessage = onMessage((message) => {
      if (message.type === "variations" && message.req === latest.current.req) latest.current.order = message.names ?? [];
    });
    const offFrame = onFrame("variation", (frame) => {
      if (frame.header.req !== latest.current.req) return;
      const name = latest.current.order[frame.header.index ?? -1];
      if (name === undefined) return;
      const picture = rawPicture(frame);
      raws.current.set(name, picture);
      if (frame.header.req === asked.current.req) rememberTile(current.current.id, asked.current.key, name, picture);
      draw(name);
      if (frame.header.req === dragReq.current) {
        clearTimeout(stuck.current);
        paced.current?.done();
      }
    });
    return () => {
      offMessage();
      offFrame();
      clearTimeout(stuck.current);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // every tile, at the scales that are set
  useEffect(() => {
    const kept = initTiles(layer.id, tilesKey);
    if (kept && kept.size === JSON.parse(payload).length) {
      // the same pictures were drawn before (a return to the section): show them, ask nothing
      raws.current = kept;
      kept.forEach((_, name) => draw(name));
      return;
    }
    const timer = setTimeout(() => (asked.current = { req: ask(payload), key: tilesKey }), SETTLE_MS);
    return () => clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [layer.id, own, payload]);

  // the chosen way, following the pad
  useEffect(() => {
    if (dragPayload === null) {
      paced.current = undefined;
      return;
    }
    paced.current ??= pacer();
    paced.current.ask(dragPayload);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [dragPayload]);

  // the layer's effects changed: the pictures follow, as the canvas does
  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(() => raws.current.forEach((_, name) => draw(name)), [look]);

  return (name) => (el) => {
    if (!el) return;
    targets.current.attach(el, name);
    if (raws.current.has(name)) drawOwnLook(el, raws.current.get(name), current.current);
  };
}


const W_MIN = 0.25;
const W_MAX = 16;
const B_MAX = 2;
const PAD = { l: 48, r: 16, t: 14, b: 44 };
const toX = (w: number) => Math.log(w / W_MIN) / Math.log(W_MAX / W_MIN);
const fromX = (x: number) => W_MIN * (W_MAX / W_MIN) ** Math.min(1, Math.max(0, x));

/** A symbol with its subscript: σ large, the letter small and lowered. */
function symbol(g: CanvasRenderingContext2D, sub: string, x: number, y: number, centre: boolean) {
  const big = "italic 700 19px Georgia, serif";
  const small = "italic 700 13px Georgia, serif";
  g.font = big;
  const bw = g.measureText("σ").width;
  g.font = small;
  const sw = g.measureText(sub).width;
  const x0 = centre ? x - (bw + sw + 1) / 2 : x;
  g.textAlign = "left";
  g.font = big;
  g.fillText("σ", x0, y);
  g.font = small;
  g.fillText(sub, x0 + bw + 1, y + 5);
}

/** σw across (log), σb up: one dot, dragged; the change is sent when the drag ends. */
function ScalePad({ weight, bias, disabled, onCommit, onDrag }: { weight: number; bias: number; disabled: boolean; onCommit: (w: number, b: number) => void; onDrag: (at: [number, number] | null) => void }) {
  const [drag, setDragState] = useState<[number, number] | null>(null);
  const setDrag = (at: [number, number] | null) => {
    setDragState(at);
    onDrag(at);
  };
  const [w, b] = drag ?? [weight, bias];
  const ref = useCanvas(
    (g, W, H) => {
      const iw = W - PAD.l - PAD.r;
      const ih = H - PAD.t - PAD.b;
      g.font = "600 13px system-ui, sans-serif";
      g.fillStyle = css("--c-ink-dim");
      g.strokeStyle = css("--c-line-soft");
      g.lineWidth = 1;
      for (const v of [0.25, 1, 4, 16]) {
        const x = PAD.l + toX(v) * iw;
        g.beginPath();
        g.moveTo(x + 0.5, PAD.t);
        g.lineTo(x + 0.5, PAD.t + ih);
        g.stroke();
        g.textAlign = v === 0.25 ? "left" : v === 16 ? "right" : "center";
        g.fillText(String(v), x + (v === 0.25 ? -2 : v === 16 ? 2 : 0), PAD.t + ih + 17);
      }
      for (const v of [0, 1, 2]) {
        const y = PAD.t + (1 - v / B_MAX) * ih;
        g.beginPath();
        g.moveTo(PAD.l, y + 0.5);
        g.lineTo(PAD.l + iw, y + 0.5);
        g.stroke();
        g.textAlign = "right";
        g.fillText(String(v), PAD.l - 8, y + (v === 2 ? 9 : v === 0 ? 0 : 4));
      }
      g.fillStyle = css("--c-ink");
      symbol(g, "w", PAD.l + iw / 2, H - 11, true);
      symbol(g, "b", 6, PAD.t + ih * 0.5 - 12, false);
      const x = PAD.l + toX(w) * iw;
      const y = PAD.t + (1 - b / B_MAX) * ih;
      const accent = css("--c-accent");
      g.strokeStyle = accent;
      g.globalAlpha = 0.35;
      g.setLineDash([3, 3]);
      g.beginPath();
      g.moveTo(x, PAD.t + ih);
      g.lineTo(x, y);
      g.lineTo(PAD.l, y);
      g.stroke();
      g.setLineDash([]);
      g.globalAlpha = 1;
      g.fillStyle = accent;
      g.beginPath();
      g.arc(x, y, 7, 0, 2 * Math.PI);
      g.fill();
      g.font = "700 14px system-ui, sans-serif";
      const label = `${w.toFixed(2)}, ${b.toFixed(2)}`;
      const tw = g.measureText(label).width;
      const lx = Math.min(Math.max(x - tw / 2, PAD.l + 2), PAD.l + iw - tw - 2);
      const ly = y < PAD.t + 24 ? y + 24 : y - 12;
      g.fillStyle = css("--c-scrim");
      g.fillRect(lx - 4, ly - 14, tw + 8, 19);
      g.fillStyle = css("--c-ink");
      g.textAlign = "left";
      g.fillText(label, lx, ly);
    },
    [w, b],
  );
  const at = (e: { clientX: number; clientY: number; currentTarget: Element }): [number, number] => {
    const r = e.currentTarget.getBoundingClientRect();
    const iw = r.width - PAD.l - PAD.r;
    const ih = r.height - PAD.t - PAD.b;
    return [+fromX((e.clientX - r.left - PAD.l) / iw).toFixed(2), +(B_MAX * Math.min(1, Math.max(0, 1 - (e.clientY - r.top - PAD.t) / ih))).toFixed(2)];
  };
  return (
    <div
      className="scale-pad"
      data-disabled={disabled || undefined}
      {...helpAttrs("Weight and bias scales", disabled ? "This draw has its own fixed spreads. Pick Normal, Orthogonal, Student‑t or Sparse to set these." : "Across: weight σ, each weight's spread. Up: bias σ, the biases' spread.", disabled ? undefined : "Drag · Right-click resets both")}
      onPointerDown={(e) => {
        if (disabled || e.button !== 0) return;
        e.currentTarget.setPointerCapture(e.pointerId);
        setDrag(at(e));
      }}
      onPointerMove={(e) => drag && setDrag(at(e))}
      onPointerUp={() => {
        if (!drag) return;
        setDrag(null);
        if (drag[0] !== weight || drag[1] !== bias) onCommit(drag[0], drag[1]);
      }}
      onContextMenu={(e) => {
        e.preventDefault();
        if (!disabled) onCommit(DEFAULT_NET.init_weight, DEFAULT_NET.init_bias);
      }}
    >
      <canvas ref={ref} />
    </div>
  );
}

/** The Weights section's header: where the weights stand, and the buttons that put them back. */
export function WeightsActions({ layer }: { layer: CPPNLayer }) {
  const view = useWeights(layer.id);
  if (!view) return null;
  return (
    <>
      <StatusChip layer={layer} view={view} />
      <span className="section-gap" />
      <RestoreIcons layer={layer} view={view} />
    </>
  );
}

export function StartingWeights({ layer, restart, reseed }: { layer: CPPNLayer; restart: (props: InitProps) => Promise<boolean>; reseed: () => void }) {
  const net = layer.net;
  const open = useApp((s) => s.weightsOpen);
  const setOpen = useApp((s) => s.setWeightsOpen);
  const canvas = useApp((s) => s.doc!.canvas);
  const tanh = net.activation === "tanh";
  const scheme = net.init ?? "classic";
  const [drag, setDrag] = useState<[number, number] | null>(null);
  const others = { init_nu: net.init_nu ?? DEFAULT_NET.init_nu, init_k: net.init_k ?? DEFAULT_NET.init_k };
  const set = { init_weight: net.init_weight ?? DEFAULT_NET.init_weight, init_bias: net.init_bias ?? DEFAULT_NET.init_bias, ...others };
  const dragged = drag && { init_weight: drag[0], init_bias: drag[1], ...others };
  const picture = useInitPictures(layer, scheme, set, dragged);
  const view = useWeights(layer.id, drag !== null);
  const values = dragged ? sampleParams(net, { init: scheme, ...dragged }) : view && allParams(view);
  // drawn this way, but trained or edited since: the tile is outlined, not lit
  const moved = useApp((s) => s.training?.layer === layer.id && s.training.status === "running") || view?.status === "trained" || view?.status === "edited";
  const [busy, setBusy] = useState<(Busy & { tile: InitScheme }) | null>(null);
  useEffect(() => {
    if (!busy) return;
    const off = onFrame("layer", (frame) => redrawn(busy, frame.header, useApp.getState().renderKeys[busy.layer]) && setBusy(null));
    const timer = setTimeout(() => setBusy(null), 20_000);
    return () => {
      off();
      clearTimeout(timer);
    };
  }, [busy]);
  const buttons = (
    <div className="row weights-buttons">
      <Button onClick={reseed} help="A new seed: new starting weights drawn the same way.">
        <DiceIcon /> New seed
      </Button>
      <Button kind={open ? "primary" : "plain"} onClick={() => setOpen(!open)} help="Opens the weights under the canvas: see every neuron's inputs and drag them by hand.">
        <WeightsIcon /> {open ? "Hide weights" : "Show weights"}
      </Button>
    </div>
  );
  const aspect = +(canvas.width_px / canvas.height_px).toFixed(4);
  return (
    <div className="starting-weights" style={{ "--canvas-aspect": aspect } as CSSProperties}>
      {buttons}
      {tanh ? (
        <>
          <div {...helpAttrs("Weights now", "Every weight and bias in this network, blue below zero, red above. Follows the pad, training and your edits.")}>
            <WeightsHistogram values={values} ruler={rulerMax(net)} title={countLabel(paramTotal(net))} />
          </div>
          <div className="init-pad-row">
            <ScalePad weight={set.init_weight} bias={set.init_bias} disabled={FIXED.includes(scheme)} onDrag={setDrag} onCommit={(init_weight, init_bias) => void restart({ init_weight, init_bias })} />
            <div className="init-preview" {...helpAttrs("Preview", "This layer drawn the chosen way at these scales, before any training. Follows the pad live.")}>
              <canvas ref={picture(scheme)} />
              <span>as drawn, before training</span>
            </div>
          </div>
          <Block label={NETWORK.init.label} help={NETWORK.init.help}>
            <div
              className="init-tiles"
              role="radiogroup"
              aria-label={NETWORK.init.label}
              onContextMenu={(e) => {
                e.preventDefault();
                if (scheme !== "classic") void restart({ init: "classic" });
              }}
            >
              {NETWORK.init.options.map((o) => (
                <button
                  key={o.value}
                  type="button"
                  role="radio"
                  aria-checked={scheme === o.value}
                  className="init-tile"
                  data-on={(scheme === o.value && !moved) || undefined}
                  data-drawn={(scheme === o.value && moved) || undefined}
                  data-busy={busy?.tile === o.value || undefined}
                  onClick={() => {
                    if (scheme === o.value) return;
                    const since = useApp.getState().renderKeys[layer.id];
                    void restart({ init: o.value }).then((ok) => ok && setBusy({ layer: layer.id, since, tile: o.value }));
                  }}
                  {...helpAttrs(o.label, o.help, "Click to draw this way · Right-click goes back to Classic")}
                >
                  <canvas ref={picture(o.value)} />
                  <InitGlyph scheme={o.value} on={scheme === o.value} />
                  <span>{o.label}</span>
                </button>
              ))}
            </div>
          </Block>
          {scheme === "student_t" && <Setting spec={NETWORK.init_nu} value={net.init_nu ?? DEFAULT_NET.init_nu} onChange={(init_nu) => void restart({ init_nu })} />}
          {scheme === "sparse" && <Setting spec={NETWORK.init_k} value={net.init_k ?? DEFAULT_NET.init_k} onChange={(init_k) => void restart({ init_k: Math.max(1, Math.round(init_k)) })} />}
        </>
      ) : (
        <p className="weights-note">{net.activation === "sine" ? "Sine (SIREN)" : "Filters (MFN)"} networks draw their own starting weights, matched to their waves.</p>
      )}
    </div>
  );
}
