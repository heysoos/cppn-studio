// What the rest of the UI needs to know about the training run, beyond the Train tab.
import { groupsAround } from "./layers/tree";
import { DEFAULT_TRAIN, type Doc, type Objective, type TrainStatus } from "./protocol";

type Run = Pick<TrainStatus, "layer" | "status"> | null;

/** Whether this layer is the one being trained right now, and if so whether the run is going or paused. */
export function trainingMark(run: Run, layerId: string): "running" | "paused" | null {
  if (!run || run.layer !== layerId) return null;
  return run.status === "running" || run.status === "paused" ? run.status : null;
}

/** Changes when what the other layers put on the canvas would: their pictures and masks, and
 * everything applied when they are put together (effects, colour ones included, opacity, blend, shown or not,
 * target or not, clipping, order). The pictures of what a layer trains toward are drawn again on
 * it. The layer's own look is left out: it changes with every training step. */
export function othersKey(doc: Doc, renderKeys: Record<string, string | undefined>, maskKeys: Record<string, string | null | undefined>, layerId: string): string {
  const others = doc.layers.filter((l) => l.id !== layerId);
  const around = groupsAround(doc.layers, layerId); // their pictures hold this layer's
  return JSON.stringify([
    doc.layers.findIndex((l) => l.id === layerId),
    others.map((l) => [l.id, l.group, around.includes(l.id) || (renderKeys[l.id] ?? null), maskKeys[l.id] ?? null, l.visible, l.opacity, l.blend, l.target, l.clip, l.effects_on ? l.effects.filter((e) => e.enabled) : [], l.kind === "group" && l.transform, l.mask?.invert ?? null]),
  ]);
}

/** What of the app's state the engine's pictures are drawn from. */
export type Looks = { doc: Doc | null; anchors: Record<string, number | string | undefined>; renderKeys: Record<string, string | undefined>; maskKeys: Record<string, string | null | undefined> };

/** The effects a layer is trained through. */
function throughEffects(s: Looks, layerId: string) {
  const l = s.doc?.layers.find((x) => x.id === layerId);
  if (!l) return null;
  return [l.effects_on ? l.effects.filter((e) => e.enabled).map((e) => [e.kind, e.params]) : [], l.kind === "cppn" ? (l.train ?? DEFAULT_TRAIN).through_effects : true];
}

/** Changes when the layer's original would look different: the weights kept (until any are, the ones it has now) and
 * every setting they are drawn through now, as the engine's `_source_key` lists them. */
function originalKey(s: Looks, layerId: string) {
  const l = s.doc?.layers.find((x) => x.id === layerId);
  return [s.anchors[layerId] ?? ["now", s.renderKeys[layerId]], l?.kind === "cppn" && [l.net, l.z], l?.transform, throughEffects(s, layerId)];
}

/** Changes with everything a goal's aim picture is drawn from: the goal, the canvas, and what its source shows.
 * `outside`: as another Outside choice would make it, or "plain" for the target itself. */
export function aimKey(s: Looks, layerId: string, o: Objective, outside: Objective["outside"] | "plain"): string {
  const { width_px, height_px } = s.doc!.canvas;
  return JSON.stringify([
    o.kind, o.source, o.asset, o.fit, o.layer, o.channels, outside,
    outside === "fade" && [o.feather, o.edge],
    o.source === "vignette" && [o.size, o.softness],
    o.kind === "spectral" && [o.spectrum, o.beta],
    width_px, height_px,
    (o.source === "original" || o.kind === "anchor") && originalKey(s, layerId),
    othersKey(s.doc!, s.renderKeys, s.maskKeys, layerId), // an original can read their pictures too
  ]);
}

/** Changes with everything a goal's chart is drawn from: its aim, all its settings, and the layer as it is now. */
export function chartKey(s: Looks, layerId: string, o: Objective): string {
  return JSON.stringify([o, aimKey(s, layerId, o, "plain"), s.renderKeys[layerId], throughEffects(s, layerId)]);
}

/** The most points a step may be asked for: the engine refuses more. */
export const MAX_POINTS = 1 << 22;

type NetSize = { widths: number[]; fourier: boolean; fourier_dim: number };

/** About how many bytes of video memory one training point takes: what every layer keeps of it
 * for the backward pass. From measurements on the engine, rounded up. */
export function pointBytes(net: NetSize): number {
  return 8 * net.widths.reduce((sum, w) => sum + w, 0) + (net.fourier ? 30 * net.fourier_dim : 0) + 256;
}

/** The top of the points-per-step slider: what fits in half the card's video memory, within
 * what the engine accepts. Without a graphics card it is a fixed, modest number. */
export function maxPoints(net: NetSize, vramTotal: number): number {
  if (vramTotal <= 0) return 262144;
  return Math.min(MAX_POINTS, Math.max(65536, Math.floor(vramTotal / 2 / pointBytes(net))));
}

/** Points per step as shown: 0 is stored for "as many as the even grid has". */
export function shownPoints(points: number, evenGrid: number): number {
  return points || evenGrid;
}

/** The reverse: set to exactly the grid's count, it goes on following the grid. */
export function storedPoints(shown: number, evenGrid: number): number {
  const points = Math.round(shown);
  return points === evenGrid ? 0 : points;
}

/** Whether there is a run to stop. */
export function liveRun(run: Run): boolean {
  return !!run && (run.status === "running" || run.status === "paused");
}
