// Composites cached layer rasters on the GPU. Nothing here talks to the engine: opacity, blend,
// masks, order, effects and in-flight transforms are all resolved from what is cached.
import { reachesOf, unitsOf, type Node, type ShownDoc, type Unit } from "../layers/stack";
import { blendOf, isGroup } from "../layers/tree";
import type { Affine, Doc, EffectSpec, Frame, Layer, Region, Transform } from "../protocol";
import { canvasRect, fillsGaps, hidesBelow, isFresh, keepWhole, MAX_SIDE, MIN_DENSITY_RATIO, paddedRegion, PADDING, showWhole, wantedRegion, type Cached, type View } from "../render/scheduler";
import { compose, covers, IDENTITY, imageOf, invert, layerLookup, layerSpace, localAffine, maskAffine, maskAfter, maskLookup, maskSpace, near, pictureAfter, placementNow, regionUv, toMat3, type Rendered } from "./affine";
import { EffectFailed, EffectRunner, effectKey, planPasses } from "../effects/runner";
import { effectsFollow, layerReach, shortSide } from "../effects/space";
import { engineLayer, placementOf } from "../render/placements";
import { ahead, answered, trimmed, type Marked } from "../render/strokes";
import { lookOf, planFrame, same, type Signature } from "./reuse";
import { BLEND_INDEX, GRID_VERTEX, LAYER_FRAGMENT, MARK_FRAGMENT, MIX_FRAGMENT, PREMULTIPLY_FRAGMENT, PRESENT_FRAGMENT, SOURCE_FRAGMENT, VERTEX } from "./shaders";

/** The part of the document being drawn: its centre and half its width and height. */
type Window = { cx: number; cy: number; halfX: number; halfY: number };
interface Raster extends Rendered, Marked<Raster> {
  tex: WebGLTexture;
  key: string;
  transform: Transform;
  final: boolean;
  width: number;
  height: number;
  serial: number;
  /** Masks: what the mask holds past the raster (0 unless a stroke has just made it). */
  edge?: number;
  /** Masks: it went into the layer's pixels, whose picture on hand is still the one from before. */
  frozen?: boolean;
}
type Target = { fbo: WebGLFramebuffer; tex: WebGLTexture };
/** The pixels something is drawn on: the screen's, or those of a group drawn wider than the view for its effects
 *  (rows from the top, as the effects take them: `halfY` is then negative). */
type Grid = { window: Window; width: number; height: number };
/** Where one stack of units is drawn: a target to draw on that is not `used`, and what to do with one no longer read. */
type Level = { spare: (used: Target) => Target; done: (target: Target) => void };
/** What a group holds, drawn: straight colour on the pixels of the grid it was asked for on, or, after its effects,
 *  premultiplied over `region`. `drawn`: the part of the document it is right on. */
type GroupPicture = { tex: WebGLTexture; of: Signature; bytes: number; region?: Region; drawn?: Region };

/** How much of the graphics card the pictures of groups may take from one frame to the next. */
const CENTRE: readonly number[] = [0, 0];
const GROUP_BYTES = 256 * 2 ** 20;
type RGB = [number, number, number];
export type Chrome = { well: RGB; checkA: RGB; checkB: RGB };

function compile(gl: WebGL2RenderingContext, type: number, source: string): WebGLShader {
  const shader = gl.createShader(type)!;
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(`shader: ${gl.getShaderInfoLog(shader)}`);
  return shader;
}

class Program {
  readonly program: WebGLProgram;
  private readonly locations = new Map<string, WebGLUniformLocation | null>();
  constructor(
    private readonly gl: WebGL2RenderingContext,
    fragment: string,
    vertex = VERTEX,
  ) {
    this.program = gl.createProgram()!;
    const shaders = [compile(gl, gl.VERTEX_SHADER, vertex), compile(gl, gl.FRAGMENT_SHADER, fragment)];
    for (const s of shaders) gl.attachShader(this.program, s);
    gl.bindAttribLocation(this.program, 0, "aPos");
    gl.linkProgram(this.program);
    if (!gl.getProgramParameter(this.program, gl.LINK_STATUS)) throw new Error(`link: ${gl.getProgramInfoLog(this.program)}`);
    for (const s of shaders) {
      gl.detachShader(this.program, s);
      gl.deleteShader(s);
    }
  }
  loc(name: string): WebGLUniformLocation | null {
    if (!this.locations.has(name)) this.locations.set(name, this.gl.getUniformLocation(this.program, name));
    return this.locations.get(name)!;
  }
}

export function parseHex(colour: string): RGB {
  return [1, 3, 5].map((i) => parseInt(colour.slice(i, i + 2), 16) / 255) as RGB;
}

export type LiveStroke = {
  layer: string;
  /** 1 paints the mask toward `value`, 2 paints `colour` on the pixels, 3 erases pixels. */
  mode: 1 | 2 | 3;
  opacity: number;
  value: number;
  colour: [number, number, number];
  canvas: HTMLCanvasElement;
  dirty: boolean;
};

/** A finished stroke, fill or clear, as it goes on a raster: `cover` holds how much of it each point takes
 *  (red channel, rows from the top) over the part of the document in `window`. */
export type Mark = {
  /** As a live stroke's. */
  mode: 1 | 2 | 3;
  opacity: number;
  value: number;
  colour: [number, number, number];
  cover: HTMLCanvasElement;
  window: Window;
  /** The colour at each point, when it is not `colour` all over. */
  colours?: HTMLCanvasElement;
};

/** Whether a group's picture, right on `drawn` and made over `region`, still serves a view that sees `seen` and would
 *  now be made over `wanted`: it reaches all of that, about as sharp. */
function serves(drawn: Region, region: Region, seen: Region, wanted: Region): boolean {
  const eps = 1e-9;
  const reaches = drawn.x0 <= seen.x0 + eps && drawn.y0 <= seen.y0 + eps && drawn.x1 >= seen.x1 - eps && drawn.y1 >= seen.y1 - eps;
  const density = (r: Region) => r.width / (r.x1 - r.x0);
  return reaches && density(region) >= density(wanted) * MIN_DENSITY_RATIO;
}

/** Whether a mask goes on past the raster on hand as it is at that raster's edge: a painted one's does (see
 *  Mask.fill). One a first stroke has begun is known only where it was drawn: past that it shows all. */
const goesOn = (layer: Layer, raster: Raster): boolean => (layer.mask ? !layer.mask.layer && (layer.mask.fill ?? 0) > 0 : raster.edge === undefined);

export class Compositor {
  private readonly gl: WebGL2RenderingContext;
  private readonly layerProgram: Program;
  private readonly sourceProgram: Program;
  private readonly markProgram: Program;
  private readonly effects: EffectRunner;
  private effectCatalogue: Record<string, EffectSpec> = {};
  /** Each layer with effects: its picture after them, and what it was made from. */
  private readonly effected = new Map<string, { key: string; tex: WebGLTexture }>();
  /** Bumped whenever the live stroke's picture changes. */
  private strokeVersion = 0;
  private serial = 0;
  /** The view being composited: where the screen-space live stroke sits. */
  private window: Window = { cx: 0, cy: 0, halfX: 1, halfY: 1 };
  private short = 2; // the canvas's short side (canvas units): effect sizes are shares of it
  private origin: readonly number[] = CENTRE; // where patterns laid on the canvas start
  private readonly presentProgram: Program;
  private readonly floatTargets: boolean;
  private readonly white: WebGLTexture;
  private targets: Target[] = [];
  private readonly mixProgram: Program;
  private readonly premultiplyProgram: Program;
  /** One clear pixel: what the first layer of a stack is drawn over. */
  private readonly nothing: Target;
  private grid: Grid = { window: this.window, width: 1, height: 1 };
  /** The groups' pictures, by their node's key, the one used last at the end. */
  private groupPictures = new Map<string, GroupPicture>();
  /** Set to a layer id to draw that layer's mask, in grey, in place of the picture. */
  maskOnly: string | null = null;
  /** Set to a layer id to draw that layer whole, tinted red where its mask hides it. */
  overlay: string | null = null;
  /** The brush stroke being drawn: its coverage (red channel of `canvas`, screen space) is applied to `layer` live. */
  stroke: LiveStroke | null = null;
  private strokeTex: WebGLTexture | null = null;
  private readback: Target | null = null;
  /** The live frame last drawn: the view and settings it was drawn under, and its groups. */
  private last: { frame: Signature; groups: Signature[] } | null = null;
  /** The composite of that frame's first groups, which the next frame starts from (see reuse.ts). */
  private kept: { target: Target; groups: Signature[] } | null = null;
  /** What is on the screen, to leave it there while nothing changes. */
  private onScreen: Signature | undefined;
  private size = { width: 0, height: 0 };
  private readonly layers = new Map<string, Raster>();
  private readonly masks = new Map<string, Raster>();
  /** Each layer's (and mask's) last finished picture of the whole canvas, kept when a close-up
   *  took its place: zooming back out shows it again instead of rendering every layer anew. */
  private readonly wholeLayers = new Map<string, Raster>();
  private readonly wholeMasks = new Map<string, Raster>();

  constructor(private readonly canvas: HTMLCanvasElement) {
    const gl = canvas.getContext("webgl2", { antialias: false, alpha: false, premultipliedAlpha: false });
    if (!gl) throw new Error("WebGL2 is not available");
    this.gl = gl;
    this.floatTargets = !!gl.getExtension("EXT_color_buffer_float");
    this.layerProgram = new Program(gl, LAYER_FRAGMENT);
    this.sourceProgram = new Program(gl, SOURCE_FRAGMENT, GRID_VERTEX);
    this.markProgram = new Program(gl, MARK_FRAGMENT, GRID_VERTEX);
    this.effects = new EffectRunner(gl);
    this.presentProgram = new Program(gl, PRESENT_FRAGMENT);
    this.mixProgram = new Program(gl, MIX_FRAGMENT);
    this.premultiplyProgram = new Program(gl, PREMULTIPLY_FRAGMENT, GRID_VERTEX);

    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.disable(gl.BLEND);
    gl.disable(gl.DEPTH_TEST);

    this.white = this.texture(1, 1, gl.R8, gl.RED, gl.UNSIGNED_BYTE, new Uint8Array([255]));
    this.nothing = { fbo: null as unknown as WebGLFramebuffer, tex: this.texture(1, 1, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4)) };
  }

  // ----------------------------------------------------------------- rasters

  private texture(width: number, height: number, internal: number, format: number, type: number, data: ArrayBufferView | null): WebGLTexture {
    const gl = this.gl;
    const tex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, internal, width, height, 0, format, type, data);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return tex;
  }

  private store(map: Map<string, Raster>, whole: Map<string, Raster>, frame: Frame, doc: Doc, internal: number, format: number): void {
    const { header, pixels } = frame;
    if (!header.region || !header.toLocal || !header.key) return;
    const old = map.get(header.layer);
    if (old && keepWhole(old, header.region, doc)) {
      this.forget(whole, header.layer);
      whole.set(header.layer, old);
    }
    const gl = this.gl;
    const opaque = header.channels === 3;
    // (a texture made without pixels is clear, and one without alpha reads as opaque)
    const tex = this.texture(header.width, header.height, opaque ? gl.RGB8 : internal, opaque ? gl.RGB : format, gl.UNSIGNED_BYTE, header.box ? null : pixels);
    if (header.box && header.box[2] > 0) gl.texSubImage2D(gl.TEXTURE_2D, 0, ...header.box, format, gl.UNSIGNED_BYTE, pixels);
    this.serial += 1;
    const raster: Raster = { tex, key: header.key, region: header.region, toLocal: header.toLocal, transform: header.transform ?? placementOf(header.toLocal), final: header.final, asset: header.asset, width: header.width, height: header.height, serial: this.serial };
    map.set(header.layer, this.inStep(raster, header.layer, map === this.masks, header.invert ?? false, doc));
    if (old) this.free(old);
    // the picture of the pixels a mask went into has it in
    if (map === this.layers && this.masks.get(header.layer)?.frozen) this.forget(this.masks, header.layer);
  }

  /** A picture of the document as the engine has it, while the page's own is behind it: the edit that drew
   *  the layer's placement into its pixels, or redrew its mask, has been made there and not answered here. */
  private inStep(raster: Raster, id: string, mask: boolean, inverted: boolean, doc: Doc): Raster {
    const [here, there] = [doc.layers.find((l) => l.id === id), engineLayer(id)];
    if (!here || !there) return raster;
    // where the engine had the layer when it drew this: moves made here since then still move it
    const placed = { ...here, transform: there.transform } as Layer;
    if (mask) {
      if (!here.mask || raster.asset === undefined || raster.asset === here.mask.asset) return raster;
      return { ...raster, moved: { from: raster.toLocal, to: maskAffine(placed) }, flip: inverted !== here.mask.invert };
    }
    if (here.kind === there.kind || raster.asset === imageOf(here)) return raster;
    return { ...raster, moved: { from: raster.toLocal, to: localAffine(here.transform), was: raster.transform, now: here.transform } };
  }

  private get rasters(): Map<string, Raster>[] {
    return [this.layers, this.masks, this.wholeLayers, this.wholeMasks];
  }

  /** Delete the textures of a raster and of those under it, once no layer uses them (a new copy shares its source's). */
  private free(raster: Raster): void {
    const used = new Set<WebGLTexture>();
    for (const map of this.rasters) for (const top of map.values()) for (let r: Raster | undefined = top; r; r = r.base) used.add(r.tex);
    for (let r: Raster | undefined = raster; r; r = r.base) if (!used.has(r.tex)) this.gl.deleteTexture(r.tex);
  }

  /** Show a copy of a layer with the pictures of the layer it was made from, until its own arrive. */
  copyPictures(from: string, to: string): void {
    for (const map of this.rasters) {
      const raster = map.get(from);
      if (raster && !map.has(to)) map.set(to, raster);
    }
  }

  /** A layer raster from the engine: RGBA8, straight alpha, before its effects, mask and opacity. */
  setLayerFrame(frame: Frame, doc: Doc): void {
    this.store(this.layers, this.wholeLayers, frame, doc, this.gl.RGBA8, this.gl.RGBA);
  }

  setMaskFrame(frame: Frame, doc: Doc): void {
    this.store(this.masks, this.wholeMasks, frame, doc, this.gl.R8, this.gl.RED);
  }

  private forget(map: Map<string, Raster>, id: string): void {
    const raster = map.get(id);
    map.delete(id);
    if (raster) this.free(raster);
  }

  /** Forget every raster of these layers. */
  drop(ids: Iterable<string>): void {
    for (const id of ids) {
      for (const map of this.rasters) this.forget(map, id);
      this.dropEffected(id);
    }
  }

  /**
   * Put back the kept picture of the whole canvas wherever it now serves better than the one on
   * show (see `showWhole`). Returns whether anything changed. Kept pictures of a layer that has
   * changed since are thrown away.
   */
  settle(doc: Doc, view: View, renderKeys: Record<string, string>, maskKeys: Record<string, string | null>): boolean {
    let changed = false;
    const pass = (shown: Map<string, Raster>, whole: Map<string, Raster>, keys: Record<string, string | null>) => {
      for (const [id, kept] of whole) {
        const now = shown.get(id);
        // both ahead by the same strokes: one can stand for the other. The document's key is of neither
        const same = ahead(now) && kept.seq === now!.seq;
        const key = same ? kept.key : keys[id];
        if (!key || kept.key !== key || (ahead(now) && !same)) {
          this.forget(whole, id);
          continue;
        }
        if (!showWhole(now, kept, key, doc, view)) continue;
        this.forget(shown, id);
        shown.set(id, kept);
        whole.delete(id);
        changed = true;
      }
    };
    pass(this.layers, this.wholeLayers, renderKeys);
    pass(this.masks, this.wholeMasks, maskKeys);
    return changed;
  }

  /** Forget rasters of layers that no longer exist (or masks that were removed). */
  prune(doc: Doc): void {
    const live = new Map(doc.layers.map((l) => [l.id, l]));
    for (const id of [...this.layers.keys()]) if (!live.has(id)) this.forget(this.layers, id);
    for (const id of [...this.wholeLayers.keys()]) if (!live.has(id)) this.forget(this.wholeLayers, id);
    for (const id of [...this.wholeMasks.keys()]) if (!live.get(id)?.mask) this.forget(this.wholeMasks, id);
    // a layer not drawn (gone, hidden, fully transparent) keeps no effect output
    for (const id of [...this.effected.keys()]) {
      const layer = live.get(id);
      if (!layer || !layer.visible || layer.opacity <= 0) this.dropEffected(id);
    }
    for (const key of [...this.groupPictures.keys()]) {
      const group = live.get(key.replace("#", ""));
      if (!isGroup(group) || !group.visible || group.opacity <= 0) this.dropGroupPicture(key);
    }
    for (const id of [...this.masks.keys()]) {
      const layer = live.get(id);
      if (!layer || !this.maskOf(layer)) this.forget(this.masks, id);
    }
  }

  /** The mask raster a layer is drawn with: its mask's, or that of one the page's document does not
   *  have: a first stroke on it still to be answered, or one gone into the layer's pixels. */
  private maskOf(layer: Layer): Raster | undefined {
    const raster = this.masks.get(layer.id);
    return raster && (layer.mask || raster.frozen || ahead(raster)) ? raster : undefined;
  }

  // ------------------------------------------------- strokes the engine has not drawn yet

  /**
   * The document changed. A raster follows its layer; one whose image was replaced goes on from where
   * it was (see Moved in affine.ts).
   */
  follow(before: Doc, after: Doc): void {
    const old = new Map(before.layers.map((l) => [l.id, l]));
    for (const layer of after.layers) {
      const was = old.get(layer.id);
      if (!was || was === layer) continue;
      for (const map of [this.layers, this.wholeLayers]) {
        const raster = map.get(layer.id);
        if (raster) map.set(layer.id, pictureAfter(raster, was, layer));
      }
      for (const map of [this.masks, this.wholeMasks]) {
        const raster = map.get(layer.id);
        const next = raster && maskAfter(raster, was, layer);
        if (next) map.set(layer.id, next);
        else if (raster) this.forget(map, layer.id);
      }
    }
  }

  /** The last command a raster on show is ahead of the engine's pictures by, if it is. */
  ahead(kind: "layer" | "mask", id: string): number | undefined {
    return (kind === "mask" ? this.masks : this.layers).get(id)?.seq;
  }

  /** The engine's state came in: a stroke that was undone or refused leaves the raster it was on. Returns whether any did.
   *  `except`: layers whose rasters are not of the document as it is now (see render/hold.ts). */
  answer(lastAck: number, renderKeys: Record<string, string>, maskKeys: Record<string, string | null>, except: string[] = []): boolean {
    let changed = false;
    for (const map of this.rasters) {
      const keys = map === this.layers || map === this.wholeLayers ? renderKeys : maskKeys;
      for (const [id, raster] of map) {
        if (raster.frozen || except.includes(id)) continue; // in the layer's pixels: it goes when their picture comes
        const next = answered(raster, lastAck, keys[id]);
        if (next === raster) continue;
        if (next) map.set(id, next);
        else map.delete(id);
        if (next?.tex !== raster.tex) {
          this.free(raster);
          changed = true;
        }
      }
    }
    return changed;
  }

  /** Before a stroke begins on a layer's pixels: a raster that reaches all of the canvas in view, as sharp
   *  as the screen, with the layer where it now is (clear for a layer with no picture yet). */
  prepare(id: string, doc: Doc, view: View): void {
    const layer = doc.layers.find((l) => l.id === id);
    if (layer) this.lay("layer", layer, doc, view);
  }

  /**
   * Put a finished stroke, fill or clear on a layer's raster, or its mask's, as the engine will: from here
   * on it is part of the picture the canvas goes by. `seq` is its command; `key` the picture the document
   * called for without it, when that is known. `mark` makes it for the part of the document a raster covers.
   */
  mark(kind: "layer" | "mask", id: string, doc: Doc, view: View, seq: number, key: string | null | undefined, mark: (region: Region) => Mark): void {
    const layer = doc.layers.find((l) => l.id === id);
    if (!layer) return;
    const whole = (kind === "mask" ? this.wholeMasks : this.wholeLayers).get(id);
    this.lay(kind, layer, doc, view, { seq, key, mark });
    // the kept whole picture has it too, or it would be missing where that one fills in
    if (!whole) return;
    const [map, space] = kind === "mask" ? [this.wholeMasks, maskSpace(layer, whole)] : [this.wholeLayers, layerSpace(layer, whole)];
    if (!near(whole.toLocal, space)) return this.forget(map, id);
    map.set(id, this.relaid(kind, layer, doc, whole, undefined, whole.region, { seq, key, mark }));
  }

  private lay(kind: "layer" | "mask", layer: Layer, doc: Doc, view: View, stroke?: { seq: number; key: string | null | undefined; mark: (region: Region) => Mark }): void {
    const mask = kind === "mask";
    const [map, wholes] = mask ? [this.masks, this.wholeMasks] : [this.layers, this.wholeLayers];
    const old = mask ? this.maskOf(layer) : map.get(layer.id);
    const reach = reachesOf(doc.layers, this.effectCatalogue)[kind][layer.id] ?? 0;
    const placed = old && near(old.toLocal, mask ? maskSpace(layer, old) : layerSpace(layer, old));
    // a rough picture has fewer pixels than its region says
    const serves = placed && isFresh({ key: "", region: { ...old.region, width: old.width, height: old.height } }, "", doc, view, reach);
    if (serves && !stroke) return;
    const wanted = wantedRegion(doc, view);
    const region = serves ? old.region : wanted ? paddedRegion(wanted, reach, doc) : old?.region;
    if (!region) return;
    const whole = wholes.get(layer.id);
    const under = old && whole && fillsGaps(old, whole) ? whole : undefined;
    const next = this.relaid(kind, layer, doc, old, under, region, stroke);
    if (old && placed && !stroke && keepWhole(old, region, doc)) {
      this.forget(wholes, layer.id);
      wholes.set(layer.id, old);
    }
    const shown = map.get(layer.id);
    map.set(layer.id, next);
    if (shown) this.free(shown);
  }

  /** `old` (and `under` it, where it does not reach) drawn over `region` with the layer where it now is, and `stroke` on it. */
  private relaid(kind: "layer" | "mask", layer: Layer, doc: Doc, old: Raster | undefined, under: Raster | undefined, region: Region, stroke?: { seq: number; key: string | null | undefined; mark: (region: Region) => Mark }): Raster {
    const gl = this.gl;
    const mask = kind === "mask";
    const lookup = (r: Raster): Affine => (mask ? maskLookup(layer, r).uv : layerLookup(layer, r));
    const space: Affine = old ? (mask ? maskSpace(layer, old) : layerSpace(layer, old)) : mask ? maskSpace(layer, { toLocal: IDENTITY, region }) : localAffine(layer.transform);
    // on the grid it is on already, every pixel is read where it is, and none is smoothed
    const same = !!old && old.region === region && near(old.toLocal, space);
    const [width, height] = same ? [old.width, old.height] : [region.width, region.height];
    const toDoc = invert(regionUv(region));
    const target = mask ? this.target(this.texture(width, height, gl.R8, gl.RED, gl.UNSIGNED_BYTE, null)) : this.makeTarget(width, height, false);
    const p = this.markProgram;
    gl.bindFramebuffer(gl.FRAMEBUFFER, target.fbo);
    gl.viewport(0, 0, width, height);
    gl.useProgram(p.program);
    const m = stroke?.mark(region);
    const sheets: WebGLTexture[] = [];
    const sheet = (canvas: HTMLCanvasElement | undefined): WebGLTexture => {
      if (!canvas) return this.white;
      const tex = this.texture(1, 1, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, null);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, canvas);
      sheets.push(tex);
      return tex;
    };
    const [cover, colours] = [sheet(m?.cover), sheet(m?.colours)];
    ([["uFrom", old?.tex], ["uWhole", under?.tex], ["uCover", cover], ["uColours", colours]] as const).forEach(([name, tex], unit) => {
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, tex ?? this.white);
      gl.uniform1i(p.loc(name), unit);
    });
    const inverted = mask && (old ? maskLookup(layer, old).invert : !!layer.mask?.invert);
    const edge = old ? (old.edge ?? 0) : inverted ? 0 : 1; // a stroke on no mask makes one that shows all
    const canvas = canvasRect(doc);
    gl.uniform1i(p.loc("uMask"), mask ? 1 : 0);
    gl.uniform1i(p.loc("uHasFrom"), old ? 1 : 0);
    gl.uniformMatrix3fv(p.loc("uFromUv"), false, toMat3(same || !old ? IDENTITY : compose(lookup(old), toDoc)));
    gl.uniform1i(p.loc("uHasWhole"), under ? 1 : 0);
    if (under) gl.uniformMatrix3fv(p.loc("uWholeUv"), false, toMat3(compose(lookup(under), toDoc)));
    gl.uniform1f(p.loc("uEdge"), edge);
    gl.uniform1i(p.loc("uExtend"), mask && old && goesOn(layer, old) ? 1 : 0);
    gl.uniform1i(p.loc("uInverted"), inverted ? 1 : 0);
    gl.uniformMatrix3fv(p.loc("uGridDoc"), false, toMat3(toDoc));
    gl.uniform2f(p.loc("uCanvasHalf"), canvas.x1, canvas.y1);
    gl.uniform1i(p.loc("uMode"), m?.mode ?? 0);
    gl.uniform1i(p.loc("uHasColours"), m?.colours ? 1 : 0);
    if (m) {
      gl.uniform4f(p.loc("uCoverView"), m.window.cx, m.window.cy, m.window.halfX, m.window.halfY);
      gl.uniform3fv(p.loc("uColour"), m.colour);
      gl.uniform1f(p.loc("uValue"), m.value);
      gl.uniform1f(p.loc("uOpacity"), m.opacity);
    }
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.deleteFramebuffer(target.fbo);
    for (const tex of sheets) gl.deleteTexture(tex);

    this.serial += 1;
    const transform = mask || !old ? layer.transform : placementNow(layer, old);
    const made: Raster = { tex: target.tex, key: old?.key ?? "", region, toLocal: space, transform, final: false, asset: old ? old.asset : mask ? layer.mask?.asset : imageOf(layer), moved: old?.moved, flip: old?.flip, width, height, serial: this.serial, ...(mask && { edge }) };
    if (!stroke) return old && ahead(old) ? { ...made, seq: old.seq, stands: old.stands, base: old.base } : made;
    return { ...made, seq: stroke.seq, base: old && trimmed<Raster>({ ...old, stands: stroke.key ?? old.stands }) };
  }

  /** The raster on show for a layer, rough or not. */
  shown(id: string): Cached | undefined {
    const raster = this.layers.get(id);
    return raster && { key: raster.key, region: raster.region };
  }

  cached(): { layers: Map<string, Cached>; masks: Map<string, Cached> } {
    const pick = (map: Map<string, Raster>) => new Map([...map].filter(([, r]) => r.final).map(([id, r]) => [id, { key: r.key, region: r.region }]));
    return { layers: pick(this.layers), masks: pick(this.masks) };
  }

  // ----------------------------------------------------------------- targets

  private makeTarget(width: number, height: number, float: boolean): Target {
    const gl = this.gl;
    const tex = float
      ? this.texture(width, height, gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT, null)
      : this.texture(width, height, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, null);
    return this.target(tex);
  }

  private target(tex: WebGLTexture): Target {
    const gl = this.gl;
    const fbo = gl.createFramebuffer()!;
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    return { fbo, tex };
  }

  private dropTarget(target: Target | null): void {
    if (!target) return;
    this.gl.deleteFramebuffer(target.fbo);
    this.gl.deleteTexture(target.tex);
  }

  private ensureTargets(width: number, height: number): void {
    if (this.size.width === width && this.size.height === height && this.targets.length === 3) return;
    this.last = this.kept = null;
    this.targets.forEach((t) => this.dropTarget(t));
    this.dropTarget(this.readback);
    this.readback = null;
    // two to draw back and forth between, and one that holds what is kept from frame to frame
    this.targets = [0, 1, 2].map(() => this.makeTarget(width, height, this.floatTargets));
    this.size = { width, height };
  }

  // ----------------------------------------------------------------- drawing

  /** The stroke being drawn on `layer` (only on the live canvas). */
  private strokeOn(layer: Layer, live: boolean): LiveStroke | null {
    return live && this.stroke && this.stroke.layer === layer.id && this.strokeTex ? this.stroke : null;
  }

  /** What `layerSource` reads, for either program: the raster and the stroke. */
  private bindSource(p: Program, layer: Layer, raster: Raster, live: boolean, lookup: Affine): void {
    const gl = this.gl;
    this.bindStroke(p, layer, live);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, raster.tex);
    gl.uniform1i(p.loc("uLayer"), 1);
    gl.uniformMatrix3fv(p.loc("uUvDoc"), false, toMat3(invert(lookup)));
  }

  /** The stroke being drawn on a layer's pixels or its mask, if one is. */
  private bindStroke(p: Program, layer: Layer, live: boolean): void {
    const gl = this.gl;
    const stroke = this.strokeOn(layer, live);
    gl.uniform2f(p.loc("uScreenCenter"), this.window.cx, this.window.cy);
    gl.uniform2f(p.loc("uScreenHalf"), this.window.halfX, this.window.halfY);
    gl.activeTexture(gl.TEXTURE4);
    gl.bindTexture(gl.TEXTURE_2D, stroke ? this.strokeTex : this.white);
    gl.uniform1i(p.loc("uStroke"), 4);
    gl.uniform1i(p.loc("uStrokeMode"), stroke ? stroke.mode : 0);
    if (stroke) {
      gl.uniform1f(p.loc("uStrokeOpacity"), stroke.opacity);
      gl.uniform1f(p.loc("uStrokeValue"), stroke.value);
      gl.uniform3fv(p.loc("uStrokeColour"), stroke.colour);
    }
  }

  /** The effects' catalogue from the engine: the GLSL of every effect's passes. */
  setEffectCatalogue(catalogue: Record<string, EffectSpec>): void {
    if (catalogue === this.effectCatalogue) return;
    this.effectCatalogue = catalogue;
    this.effects.setCatalogue(catalogue);
    for (const key of [...this.groupPictures.keys()]) this.dropGroupPicture(key);
    for (const id of [...this.effected.keys()]) this.dropEffected(id);
  }

  private dropEffected(id: string): void {
    const old = this.effected.get(id);
    if (old) this.effects.release(old.tex);
    this.effected.delete(id);
  }

  /**
   * A layer with effects: its pixels after its effects, premultiplied, on its raster's pixel grid,
   * and how to look them up from a document point. Made again only when something it is made from
   * changes, so an idle frame costs nothing. Null for a layer without active effects.
   *
   * The raster may still be the one from before the layer was placed anew. Its effects are then
   * placed with it where that comes to the same, else the raster is placed first, over the same part
   * of the document, and the effects run on that, as the engine will.
   */
  private effectsFor(layer: Layer, raster: Raster, live: boolean, lookup: Affine): { tex: WebGLTexture; lookup: Affine } | null {
    if (!layer.effects_on || !planPasses(layer.effects, this.effectCatalogue, this.effects.failed).length) {
      this.dropEffected(layer.id);
      return null;
    }
    const stroke = this.strokeOn(layer, live);
    // the stroke is looked up by screen position: then the placement counts too
    const strokes = stroke && stroke.mode !== 1 ? [this.strokeVersion, lookup, { ...this.window, mode: stroke.mode, opacity: stroke.opacity, colour: stroke.colour }] : null;
    const now = placementNow(layer, raster);
    const follows = effectsFollow(layer.effects, this.effectCatalogue, raster.transform, now);
    const placed = follows ? lookup : regionUv(raster.region);
    const key = effectKey(layer, raster.serial, [strokes, this.short * (layer.effect_scale ?? 1), ...this.origin, follows ? null : now]);
    const cached = this.effected.get(layer.id);
    if (cached?.key === key) return { tex: cached.tex, lookup: placed };

    const gl = this.gl;
    const fbo = gl.getParameter(gl.FRAMEBUFFER_BINDING) as WebGLFramebuffer | null;
    const viewport = gl.getParameter(gl.VIEWPORT) as Int32Array;
    const { width, height } = raster;
    const source = this.effects.target(width, height);
    try {
      gl.bindFramebuffer(gl.FRAMEBUFFER, source.fbo);
      gl.viewport(0, 0, width, height);
      gl.useProgram(this.sourceProgram.program);
      this.bindSource(this.sourceProgram, layer, raster, live, lookup);
      gl.uniformMatrix3fv(this.sourceProgram.loc("uGridUv"), false, toMat3(follows ? IDENTITY : compose(lookup, invert(placed))));
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      const out = this.effects.run(source.tex, width, height, layer.effects, raster.region, follows ? raster.transform : now, this.short * (layer.effect_scale ?? 1), this.origin);
      if (out !== source.tex) this.effects.release(source.tex);
      this.dropEffected(layer.id);
      this.effected.set(layer.id, { key, tex: out });
      return { tex: out, lookup: placed };
    } catch (e) {
      // an effect's shader failed here (the runner logged it and leaves it out from now on):
      // draw this layer the plain way this frame rather than dark
      if (!(e instanceof EffectFailed)) throw e;
      this.effects.release(source.tex);
      this.dropEffected(layer.id);
      return null;
    } finally {
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.viewport(viewport[0], viewport[1], viewport[2], viewport[3]);
      gl.useProgram(this.layerProgram.program);
    }
  }

  /** The pixels drawn on from here: the program's view of them, and the target. */
  private aim(p: Program, target: Target): void {
    const gl = this.gl;
    const { window, width, height } = this.grid;
    gl.bindFramebuffer(gl.FRAMEBUFFER, target.fbo);
    gl.viewport(0, 0, width, height);
    gl.useProgram(p.program);
    gl.uniform2f(p.loc("uCenter"), window.cx, window.cy);
    gl.uniform2f(p.loc("uHalf"), window.halfX, window.halfY);
  }

  /** What `maskShown` reads: a layer's or a group's own mask. */
  private bindMask(p: Program, layer: Layer): void {
    const gl = this.gl;
    const mask = this.maskOf(layer);
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, mask ? mask.tex : this.white);
    gl.uniform1i(p.loc("uMask"), 2);
    gl.uniform1i(p.loc("uHasMask"), mask ? 1 : 0);
    if (mask) {
      const look = maskLookup(layer, mask);
      gl.uniformMatrix3fv(p.loc("uMaskUv"), false, toMat3(look.uv));
      gl.uniform1i(p.loc("uMaskInvert"), look.invert ? 1 : 0); // mask rasters arrive un-inverted
      gl.uniform1f(p.loc("uMaskEdge"), mask.edge ?? 0);
      gl.uniform1i(p.loc("uMaskExtend"), goesOn(layer, mask) ? 1 : 0);
    }
    const wholeMask = mask ? this.wholeMasks.get(layer.id) : undefined;
    const wholeMaskOn = !!mask && !!wholeMask && fillsGaps(mask, wholeMask);
    gl.activeTexture(gl.TEXTURE8);
    gl.bindTexture(gl.TEXTURE_2D, wholeMaskOn ? wholeMask!.tex : this.white);
    gl.uniform1i(p.loc("uWholeMask"), 8);
    gl.uniform1i(p.loc("uHasWholeMask"), wholeMaskOn ? 1 : 0);
    if (wholeMaskOn) gl.uniformMatrix3fv(p.loc("uWholeMaskUv"), false, toMat3(maskLookup(layer, wholeMask!).uv));
  }

  /** One layer over a backdrop: from its raster, or, for a group, the picture of what it holds (null: its mask alone). */
  private drawLayer(layer: Layer, from: Raster | GroupPicture | null, target: Target, backdrop: WebGLTexture, clip: WebGLTexture | null = null, maskOnly = false, live = false): void {
    const gl = this.gl;
    const p = this.layerProgram;
    const raster = from && "key" in from ? from : null;
    const group = raster ? null : (from as GroupPicture | null);
    const lookup = raster ? layerLookup(layer, raster) : IDENTITY;
    const fx = raster && !maskOnly ? this.effectsFor(layer, raster, live, lookup) : null;
    this.aim(p, target);
    if (raster) this.bindSource(p, layer, raster, live, lookup);
    else this.bindStroke(p, layer, live);
    if (fx || !raster) {
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, fx?.tex ?? group?.tex ?? this.white);
      gl.uniform1i(p.loc("uLayer"), 1);
    }
    gl.uniform1i(p.loc("uFromEffects"), fx || group?.region ? 1 : 0);
    gl.uniform1i(p.loc("uOfGroup"), group && !group.region ? 1 : 0);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, backdrop);
    gl.activeTexture(gl.TEXTURE3);
    gl.bindTexture(gl.TEXTURE_2D, clip ?? this.white);

    gl.uniform1i(p.loc("uBackdrop"), 0);
    gl.uniform1i(p.loc("uClip"), 3);
    gl.uniform1i(p.loc("uHasClip"), clip ? 1 : 0);
    gl.uniform1i(p.loc("uMaskOnly"), maskOnly ? 1 : 0);
    gl.uniform1i(p.loc("uMaskOverlay"), live && this.overlay === layer.id ? 1 : 0);
    gl.uniformMatrix3fv(p.loc("uLayerUv"), false, toMat3(fx ? fx.lookup : group?.region ? regionUv(group.region) : lookup));
    this.bindMask(p, layer);
    // where the raster (and mask) on show do not reach, the kept whole pictures stand in
    const whole = this.wholeLayers.get(layer.id);
    const wholeOn = !fx && !!raster && !!whole && fillsGaps(raster, whole);
    gl.activeTexture(gl.TEXTURE7);
    gl.bindTexture(gl.TEXTURE_2D, wholeOn ? whole!.tex : this.white);
    gl.uniform1i(p.loc("uWhole"), 7);
    gl.uniform1i(p.loc("uHasWhole"), wholeOn ? 1 : 0);
    if (wholeOn) gl.uniformMatrix3fv(p.loc("uWholeUv"), false, toMat3(layerLookup(layer, whole!)));
    gl.uniform1f(p.loc("uOpacity"), layer.opacity);
    gl.uniform1i(p.loc("uBlend"), BLEND_INDEX[blendOf(layer)] ?? 0);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }

  // ----------------------------------------------------------------- groups

  /** A target of the grid's size, until it is given back. */
  private lease(): Target {
    return this.effects.target(this.grid.width, this.grid.height);
  }

  /** Units over `start`, on targets of their own; `start` itself when none of them shows. */
  private stacked(units: Unit[], start: Target, doc: Doc, live: boolean): Target {
    const level: Level = { spare: () => this.lease(), done: (t) => void (t !== start && this.effects.release(t.tex)) };
    let src = start;
    for (const unit of units.slice(this.topmostCover(units, doc))) src = this.paintUnit(unit, src, level, doc, live);
    return src;
  }

  /** What a group holds, by itself, on the pixels of the grid. */
  private inside(node: Node, doc: Doc, live: boolean): Target {
    const made = this.stacked(node.kids, this.nothing, doc, live);
    if (made !== this.nothing) return made;
    const gl = this.gl;
    const empty = this.lease();
    gl.bindFramebuffer(gl.FRAMEBUFFER, empty.fbo);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    return empty;
  }

  /** Where a group with effects that read `reach` around each pixel is drawn: what of the canvas is on the grid
   *  (`seen`); on the screen with some more around it, so that a small pan needs no new one (`drawn`); and that much
   *  further as the effects read (`region`). Null when none of the canvas is there. */
  private around(doc: Doc, reach: number, spareRoom: boolean): { seen: Region; drawn: Region; region: Region } | null {
    const { window: w, width, height } = this.grid;
    const c = canvasRect(doc);
    const [halfX, halfY] = [w.halfX, Math.abs(w.halfY)];
    const [x0, y0, x1, y1] = [Math.max(c.x0, w.cx - halfX), Math.max(c.y0, w.cy - halfY), Math.min(c.x1, w.cx + halfX), Math.min(c.y1, w.cy + halfY)];
    if (x1 <= x0 || y1 <= y0) return null;
    const seen = { x0, y0, x1, y1, width: Math.max(1, Math.round(((x1 - x0) / (2 * halfX)) * width)), height: Math.max(1, Math.round(((y1 - y0) / (2 * halfY)) * height)) };
    const drawn = spareRoom ? paddedRegion(seen, (PADDING * Math.max(x1 - x0, y1 - y0)) / shortSide(doc.canvas), doc, MAX_SIDE, c) : seen;
    return { seen, drawn, region: paddedRegion(drawn, reach, doc) };
  }

  private dropGroupPicture(key: string): void {
    const old = this.groupPictures.get(key);
    if (old) this.effects.release(old.tex);
    this.groupPictures.delete(key);
  }

  private keepGroupPicture(key: string, picture: GroupPicture): GroupPicture {
    this.dropGroupPicture(key);
    this.groupPictures.set(key, picture);
    return picture;
  }

  /** Let the pictures used longest ago go, once there are too many: for when none is about to be drawn from. */
  private trimGroupPictures(): void {
    let bytes = 0;
    for (const p of this.groupPictures.values()) bytes += p.bytes;
    for (const [key, p] of this.groupPictures) {
      if (bytes <= GROUP_BYTES) return;
      bytes -= p.bytes;
      this.dropGroupPicture(key);
    }
  }

  /** What a group holds as one picture, its effects on it. The one there is serves until something it is made of
   *  changes, so sliding the group's opacity, or editing beside it, makes none. Null when it is out of view. */
  private groupPicture(node: Node, doc: Doc, live: boolean): GroupPicture | null {
    const { layer, key } = node;
    const { grid } = this;
    const passes = layer.effects_on ? planPasses(layer.effects, this.effectCatalogue, this.effects.failed).length : 0;
    const holds = [this.short, ...this.origin, this.effectCatalogue, this.effects.failed.size, doc.canvas.width_px / doc.canvas.height_px, ...node.kids.flatMap((u) => this.unitFrom(u, live))];
    const old = this.groupPictures.get(key);
    const again = (picture: GroupPicture) => {
      this.groupPictures.delete(key);
      this.groupPictures.set(key, picture); // used last
      return picture;
    };
    if (!passes) {
      const { cx, cy, halfX, halfY } = grid.window;
      const of = [cx, cy, halfX, halfY, grid.width, grid.height, ...holds];
      if (old && !old.region && same(old.of, of)) return again(old);
      const { tex } = this.inside(node, doc, live);
      return this.keepGroupPicture(key, { tex, of, bytes: grid.width * grid.height * 8 });
    }
    const at = this.around(doc, layerReach(layer, this.effectCatalogue), live && grid.window === this.window);
    if (!at) return null;
    const of = [...holds, JSON.stringify([layer.effects, layer.transform, layer.effect_scale])];
    if (old?.region && old.drawn && same(old.of, of) && serves(old.drawn, old.region, at.seen, at.region)) return again(old);
    const gl = this.gl;
    const { region } = at;
    const { width, height } = region;
    this.grid = { window: { cx: (region.x0 + region.x1) / 2, cy: (region.y0 + region.y1) / 2, halfX: (region.x1 - region.x0) / 2, halfY: -(region.y1 - region.y0) / 2 }, width, height };
    const straight = this.inside(node, doc, live);
    const source = this.lease();
    const p = this.premultiplyProgram;
    this.aim(p, source);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, straight.tex);
    gl.uniform1i(p.loc("uPicture"), 0);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    this.effects.release(straight.tex);
    this.grid = grid;
    let tex: WebGLTexture;
    try {
      tex = this.effects.run(source.tex, width, height, layer.effects, region, layer.transform, this.short * (layer.effect_scale ?? 1), this.origin);
    } catch (e) {
      this.effects.release(source.tex);
      if (!(e instanceof EffectFailed)) throw e;
      return this.groupPicture(node, doc, live); // without that effect, which is left out from now on
    }
    if (tex !== source.tex) this.effects.release(source.tex);
    return this.keepGroupPicture(key, { tex, of, bytes: width * height * 8, region, drawn: at.drawn });
  }

  /** A Pass through group with an opacity or a mask: `src` part of the way to what its members make of it. */
  private drawMixed(node: Node, src: Target, level: Level, doc: Doc, live: boolean): Target {
    const { layer } = node;
    const after = this.stacked(node.kids, src, doc, live);
    if (after === src) return src; // nothing in it shows
    const gl = this.gl;
    const washed = live && this.overlay === layer.id;
    const cover = washed ? this.inside(node, doc, live) : null;
    const dst = level.spare(src);
    const p = this.mixProgram;
    this.aim(p, dst);
    this.bindStroke(p, layer, live);
    this.bindMask(p, layer);
    ([["uBefore", src.tex, 0], ["uAfter", after.tex, 1], ["uCover", cover?.tex ?? this.white, 3]] as const).forEach(([name, tex, unit]) => {
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.uniform1i(p.loc(name), unit);
    });
    gl.uniform1f(p.loc("uOpacity"), layer.opacity);
    gl.uniform1i(p.loc("uMaskOverlay"), washed ? 1 : 0);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    this.effects.release(after.tex);
    if (cover) this.effects.release(cover.tex);
    return dst;
  }

  /** A layer with what is clipped to it over `start`: returns the target that holds the result. */
  private paintUnit({ base, draws, clipped, shape }: Unit, start: Target, level: Level, doc: Doc, live: boolean): Target {
    if (!this.maskOnly && (!base.layer.visible || base.layer.opacity <= 0)) return start; // a hidden base hides what is clipped to it
    let src = start;
    const from = (node: Node) => (node.how === "layer" ? (this.layers.get(node.layer.id) ?? null) : this.groupPicture(node, doc, live));
    const draw = (node: Node, clip: WebGLTexture | null) => {
      const { layer } = node;
      const maskOnly = this.maskOnly === layer.id;
      if (!maskOnly && (!layer.visible || layer.opacity <= 0)) return;
      let next = src;
      if (node.how === "mixed") next = this.drawMixed(node, src, level, doc, live);
      else {
        const bare = maskOnly && isGroup(layer); // a group has no raster, and its mask needs none
        const picture = bare ? null : from(node);
        if (!picture && !bare) return;
        next = level.spare(src);
        this.drawLayer(layer, picture, next, src.tex, clip, maskOnly, live);
      }
      if (next !== src) level.done(src);
      src = next;
    };
    if (draws) draw(base, null);
    if (clipped.length) {
      // the base drawn alone: its alpha is the shape the layers clipped to it are cut to
      const of = shape ?? base;
      const picture = from(of);
      if (picture) {
        const alone = this.lease();
        this.drawLayer(of.layer, picture, alone, this.nothing.tex, null, false, live);
        for (const node of clipped) draw(node, alone.tex);
        this.effects.release(alone.tex);
      }
    }
    if (this.groupPictures.size) this.trimGroupPictures();
    return src;
  }

  /** The topmost of `units` that hides all those under it, whose picture fills the view: one dragged aside leaves a
   *  gap where what is under it shows. 0 when none does. */
  private topmostCover(units: Unit[], doc: Doc): number {
    if (this.maskOnly) return 0;
    for (let i = units.length - 1; i > 0; i--) {
      const { base, draws } = units[i];
      if (draws && hidesBelow(base.layer) && this.layers.has(base.layer.id) && this.fillsView(base.layer, doc)) return i;
    }
    return 0;
  }

  /** What is drawn: the units of the document, or, for a mask by itself, only its layer. */
  private unitsShown(doc: ShownDoc, live: boolean): Unit[] {
    if (this.maskOnly) {
      const layer = doc.layers.find((l) => l.id === this.maskOnly);
      return layer ? [{ base: { layer, how: "layer", kids: [], key: layer.id }, draws: true, clipped: [] }] : [];
    }
    // a group whose mask is only here yet (a stroke has just begun it) is drawn as a group all the same
    const masked = doc.layers.filter((l) => isGroup(l) && !l.mask && (this.maskOf(l) || this.strokeOn(l, live) || (live && this.overlay === l.id)));
    return masked.length ? unitsOf(doc, new Set(masked.map((l) => l.id))) : unitsOf(doc);
  }

  /** Everything a unit is drawn from (see drawnFrom), with all that the groups in it hold. */
  private unitFrom({ base, draws, clipped, shape }: Unit, live: boolean): Signature {
    if (base.how === "layer" && !clipped.length) return this.drawnFrom(base.layer, live);
    return [draws, ...[base, ...clipped, ...(shape ? [shape] : [])].flatMap((node) => [node.how, ...this.drawnFrom(node.layer, live), node.kids.length, ...node.kids.flatMap((u) => this.unitFrom(u, live))])];
  }

  /** Everything the live canvas draws a layer from, for telling whether it would look the same again. */
  private drawnFrom(layer: Layer, live = true): Signature {
    const stroke = this.strokeOn(layer, live);
    // (strokes waiting for the engine are in the rasters: each makes a new one, see `mark`)
    return [lookOf(layer), this.layers.get(layer.id), this.masks.get(layer.id), this.wholeLayers.get(layer.id), this.wholeMasks.get(layer.id), this.overlay === layer.id, stroke, stroke ? this.strokeVersion : 0];
  }

  /** Whether the pictures on hand of a layer, placed as it now is, fill all of the canvas on the grid. */
  private fillsView(layer: Layer, doc: Doc): boolean {
    const { cx, cy, halfX, halfY: down } = this.grid.window;
    const halfY = Math.abs(down);
    const c = canvasRect(doc);
    const [x0, y0, x1, y1] = [Math.max(c.x0, cx - halfX), Math.max(c.y0, cy - halfY), Math.min(c.x1, cx + halfX), Math.min(c.y1, cy + halfY)];
    if (x1 <= x0 || y1 <= y0) return true; // none of it is in view
    return [this.layers.get(layer.id), this.wholeLayers.get(layer.id)].some((r) => !!r && covers(layerLookup(layer, r), x0, y0, x1, y1));
  }

  /** The canvas was cleared (setting its size does that): the next draw is made in full. */
  cleared(): void {
    this.onScreen = undefined;
  }

  /** Composite the visible layers for `view`; returns the target holding the straight-alpha result. */
  private composite(doc: ShownDoc, view: Window, width: number, height: number, live = false): Target {
    const gl = this.gl;
    if (live && this.stroke?.dirty) {
      if (!this.strokeTex) {
        this.strokeTex = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, this.strokeTex);
        for (const [name, value] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, name, value);
      }
      gl.bindTexture(gl.TEXTURE_2D, this.strokeTex);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true); // canvas rows run top down, the composite bottom up
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, this.stroke.canvas);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      this.stroke.dirty = false;
      this.strokeVersion += 1;
    }
    this.ensureTargets(width, height);
    gl.viewport(0, 0, width, height);
    gl.clearColor(0, 0, 0, 0);

    this.window = view;
    this.grid = { window: view, width, height };
    this.short = shortSide(doc.canvas);
    this.origin = doc.canvas.origin ?? CENTRE;
    const all = this.unitsShown(doc, live);
    const units = all.slice(this.topmostCover(all, doc)); // nothing under what hides it is drawn: it would not show
    this.effects.keepFree = doc.layers.some(isGroup) ? 8 : 4; // each level of groups takes two or three at once
    const pictures = this.groupPictures;
    if (!live) this.groupPictures = new Map(); // another size, maybe another document: the canvas's own stay as they are
    // a live frame starts from what the last one left standing; any other is drawn whole
    let start = 0;
    let keep = 0;
    let signatures: Signature[] = [];
    if (live) {
      const frame: Signature = [view.cx, view.cy, view.halfX, view.halfY, this.short, ...this.origin, this.effectCatalogue, this.effects.failed.size, this.maskOnly];
      signatures = units.map((unit) => this.unitFrom(unit, true));
      const before = this.last && same(this.last.frame, frame) ? this.last.groups : [];
      if (!before.length) this.kept = null;
      ({ from: start, keep } = planFrame(signatures, before, this.kept?.groups ?? []));
      this.last = { frame, groups: signatures };
    } else this.last = this.kept = null;
    const level: Level = { spare: (used) => this.targets.find((t) => t !== used && t !== this.kept?.target)!, done: () => {} };
    let src: Target;
    if (start) src = this.kept!.target;
    else {
      this.kept = null;
      src = this.targets[0];
      gl.bindFramebuffer(gl.FRAMEBUFFER, src.fbo);
      gl.clear(gl.COLOR_BUFFER_BIT);
    }
    for (let g = start; g < units.length; g++) {
      if (keep && g === keep) this.kept = { target: src, groups: signatures.slice(0, keep) };
      src = this.paintUnit(units[g], src, level, doc, live);
    }
    if (!live) {
      for (const key of [...this.groupPictures.keys()]) this.dropGroupPicture(key);
      this.groupPictures = pictures;
    }
    return src;
  }

  private present(doc: Doc, view: Window, composite: Target, dpr: number, chrome: Chrome | null): void {
    const gl = this.gl;
    const p = this.presentProgram;
    gl.useProgram(p.program);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, composite.tex);
    gl.uniform1i(p.loc("uComposite"), 0);
    gl.uniform2f(p.loc("uCenter"), view.cx, view.cy);
    gl.uniform2f(p.loc("uHalf"), view.halfX, view.halfY);
    gl.uniform1i(p.loc("uRaw"), chrome ? 0 : 1);
    if (chrome) {
      gl.uniform2f(p.loc("uCanvasHalf"), doc.canvas.width_px / doc.canvas.height_px, 1);
      gl.uniform3fv(p.loc("uWell"), chrome.well);
      gl.uniform3fv(p.loc("uCheckA"), chrome.checkA);
      gl.uniform3fv(p.loc("uCheckB"), chrome.checkB);
      gl.uniform1f(p.loc("uCheckSize"), 8 * dpr);
      gl.uniform1i(p.loc("uHasBackground"), doc.canvas.background ? 1 : 0);
      gl.uniform3fv(p.loc("uBackground"), doc.canvas.background ? parseHex(doc.canvas.background) : [0, 0, 0]);
    }
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }

  /** Draw the document as seen through `view` (sizes in CSS pixels; the canvas is view size x dpr). */
  draw(doc: ShownDoc, view: View, chrome: Chrome, sync = false): void {
    const width = this.canvas.width;
    const height = this.canvas.height;
    if (width === 0 || height === 0) return;
    const window: Window = { cx: view.cx, cy: view.cy, halfX: view.width / 2 / view.zoom, halfY: view.height / 2 / view.zoom };
    const before = this.last;
    const composite = this.composite(doc, window, width, height, true);
    const under = [chrome, view.dpr, width, height, doc.canvas.width_px, doc.canvas.height_px, doc.canvas.background];
    const { frame, groups } = this.last!;
    const unchanged = !!before && same(before.frame, frame) && before.groups.length === groups.length && groups.every((g, i) => same(g, before.groups[i]));
    if (unchanged && same(this.onScreen, under)) return; // the canvas goes on showing it
    this.onScreen = under;
    this.gl.bindFramebuffer(this.gl.FRAMEBUFFER, null);
    this.gl.viewport(0, 0, width, height);
    this.present(doc, window, composite, view.dpr, chrome);
    if (sync) this.gl.readPixels(0, 0, 1, 1, this.gl.RGBA, this.gl.UNSIGNED_BYTE, new Uint8Array(4)); // wait for the GPU: for timings only
  }

  /**
   * A private copy, on the graphics card, of the document as `view` shows it: straight alpha, with the
   * strokes under way but no mask wash, background or checkerboard. For the eyedropper: `at` reads one
   * pixel (device pixels from the top left) without drawing anything. It is composited afresh, as the
   * canvas's own buffer does not outlast the frame, on targets of its own, so nothing the next frame
   * reuses is touched. `other`: the document is not the one on the canvas, so it is drawn without
   * strokes or mask view, and the effect pictures the canvas keeps are set aside. Free it when done.
   */
  copyShown(doc: ShownDoc, view: View, other = false): { at: (x: number, y: number) => Uint8Array; free: () => void } {
    const gl = this.gl;
    const [width, height] = [Math.max(1, this.canvas.width), Math.max(1, this.canvas.height)];
    const window: Window = { cx: view.cx, cy: view.cy, halfX: view.width / 2 / view.zoom, halfY: view.height / 2 / view.zoom };
    const held = { targets: this.targets, readback: this.readback, last: this.last, kept: this.kept, onScreen: this.onScreen, size: this.size, window: this.window, short: this.short, origin: this.origin, overlay: this.overlay, maskOnly: this.maskOnly };
    const bound = { fbo: gl.getParameter(gl.FRAMEBUFFER_BINDING) as WebGLFramebuffer | null, viewport: gl.getParameter(gl.VIEWPORT) as Int32Array, program: gl.getParameter(gl.CURRENT_PROGRAM) as WebGLProgram | null, unit: gl.getParameter(gl.ACTIVE_TEXTURE) as number };
    const effected = other ? [...this.effected] : [];
    if (other) this.effected.clear();
    Object.assign(this, { targets: [], readback: null, last: null, kept: null, size: { width: 0, height: 0 }, overlay: null, maskOnly: other ? null : held.maskOnly });
    const copy = this.makeTarget(width, height, false);
    try {
      const composite = this.composite(doc, window, width, height, !other);
      gl.bindFramebuffer(gl.FRAMEBUFFER, copy.fbo);
      gl.viewport(0, 0, width, height);
      this.present(doc, window, composite, view.dpr, null);
    } finally {
      for (const t of this.targets) this.dropTarget(t);
      if (other) for (const id of [...this.effected.keys()]) this.dropEffected(id);
      for (const [id, kept] of effected) this.effected.set(id, kept);
      Object.assign(this, held);
      gl.bindFramebuffer(gl.FRAMEBUFFER, bound.fbo);
      gl.viewport(bound.viewport[0], bound.viewport[1], bound.viewport[2], bound.viewport[3]);
      gl.useProgram(bound.program);
      gl.activeTexture(bound.unit);
    }
    let live = true;
    return {
      at: (x, y) => {
        const px = new Uint8Array(4);
        if (!live || x < 0 || y < 0 || x >= width || y >= height) return px;
        const fbo = gl.getParameter(gl.FRAMEBUFFER_BINDING) as WebGLFramebuffer | null;
        gl.bindFramebuffer(gl.FRAMEBUFFER, copy.fbo);
        gl.readPixels(Math.floor(x), height - 1 - Math.floor(y), 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px); // rows run bottom up
        gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
        return px;
      },
      free: () => {
        if (live) this.dropTarget(copy);
        live = false;
      },
    };
  }

  /**
   * The straight-alpha composite of `region` as RGBA8 rows from the top: the same thing the
   * engine's composite_region returns, for parity checks.
   */
  readComposite(doc: ShownDoc, region: Region): Uint8Array {
    const gl = this.gl;
    const { width, height } = region;
    // exactly the region, even when rounding its pixel size left the pixels slightly non-square
    const view: Window = { cx: (region.x0 + region.x1) / 2, cy: (region.y0 + region.y1) / 2, halfX: (region.x1 - region.x0) / 2, halfY: (region.y1 - region.y0) / 2 };
    const composite = this.composite(doc, view, width, height);
    if (!this.readback) this.readback = this.makeTarget(width, height, false);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.readback.fbo);
    gl.viewport(0, 0, width, height);
    this.present(doc, view, composite, 1, null);
    const flipped = new Uint8Array(width * height * 4);
    gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, flipped);
    const out = new Uint8Array(flipped.length);
    for (let y = 0; y < height; y++) out.set(flipped.subarray((height - 1 - y) * width * 4, (height - y) * width * 4), y * width * 4);
    this.size = { width: 0, height: 0 }; // force the on-screen targets to be rebuilt at canvas size
    return out;
  }
}
