// Training goals (losses), sorted by what they compare. The category gives a goal its colour on
// its tile's bar and its dot by its settings; "anchor" marks a goal that
// pulls toward where the layer started. A new kind of loss is one entry in KINDS, and a new kind
// of comparison one entry in CATEGORIES (plus a --c-cat-* token in themes/tokens.css).
import { newObjective, REGULARISERS, type MapFeature, type Objective, type RegulariserKind } from "../protocol";
import { amount, choice, flag } from "./spec";

export type Category = "pixels" | "texture" | "weights";

export const CATEGORIES: Record<Category, { label: string; colour: string; help: string }> = {
  pixels: { label: "Pixels", colour: "var(--c-cat-pixels)", help: "Compare two pictures place by place: colour or brightness (MSE), or local structure (SSIM). Where things are matters." },
  texture: { label: "Texture", colour: "var(--c-cat-texture)", help: "Compares statistics, not positions: style (which features occur together) and spectrum (fine and coarse detail)." },
  weights: { label: "Weights", colour: "var(--c-cat-weights)", help: "Act on the network itself, not on its picture: regularisers." },
};

export const ANCHOR_HELP = "Anchors pull toward where this layer started instead of toward something new. Any kind of loss can be one.";

type Kind = Objective["kind"];

/** Each kind of loss: its category and help. Its name comes from goalName. */
const KINDS: Record<Kind, { category: Category; help: string; anchorHelp?: string }> = {
  image: {
    category: "pixels",
    help: "Compares this layer's picture with the target, pixel by pixel.",
    anchorHelp: "Compares this layer's picture with its own picture from before training, pixel by pixel.",
  },
  style: {
    category: "texture",
    help: "Matches texture and colour, not layout: which features an image network (VGG19) sees occurring together.",
    anchorHelp: "Keeps the texture and colour this layer had before training, not positions, so the layout can change.",
  },
  spectral: {
    category: "texture",
    help: "Matches how much fine and coarse detail there is (the power spectrum), not where it is or its colour.",
  },
  anchor: {
    category: "weights",
    help: "Pulls every weight back toward its starting value (L2-SP). Strength is how hard it pulls.",
  },
  map: {
    category: "pixels",
    help: "One quality of this layer follows one quality of the target. The rest of its look stays free.",
    anchorHelp: "One quality of this layer follows one quality of its own picture from before training.",
  },
  range: { category: "weights", help: "Keeps neurons off the flat ends of their activation, where they stop learning." },
  smooth: { category: "weights", help: "Makes each neuron change gently across the picture, so patterns get softer inside the network." },
  l1: { category: "weights", help: "Pulls every weight toward 0 by the same amount: small ones vanish, large ones stay." },
  l2: { category: "weights", help: "Pulls every weight toward 0, large ones hardest: many small weights, none large." },
  neurons: { category: "weights", help: "Pulls each neuron's weights down together, so weak neurons go quiet and few do the work." },
  wiring: { category: "weights", help: "Weights cost more the further apart their neurons sit, so neighbours connect to neighbours." },
};

/** Whether a goal acts on the network alone: it has no target, no picture and no chart. */
export const isRegulariser = <T extends Pick<Objective, "kind">>(o: T): o is T & { kind: RegulariserKind } => (REGULARISERS as readonly string[]).includes(o.kind);

export type ObjectiveLook = { category: Category; colour: string; anchor: boolean; name: string; help: string };

export function describeObjective(o: Pick<Objective, "kind" | "source" | "spectrum">): ObjectiveLook {
  const k = KINDS[o.kind];
  const anchor = o.kind === "anchor" || o.source === "original";
  return {
    category: k.category,
    colour: CATEGORIES[k.category].colour,
    anchor,
    name: goalName(o),
    help: (anchor && k.anchorHelp) || k.help,
  };
}

/** An objective's own settings. */
export const OBJECTIVE = {
  weight: amount({
    label: "Weight",
    help: "How much this goal counts against the others. The bar on its card shows it.",
    min: 0.001,
    max: 1000,
    log: true,
    digits: 3,
    default: 1,
  }),
  detail: amount({
    label: "Detail",
    help: "How fine the match is. At 100% every pixel counts; lower compares blurred pictures, so fine texture stays free.",
    min: 0.02,
    max: 1,
    log: true,
    digits: 2,
    default: 1,
  }),
  outside: choice({
    label: "Outside target",
    help: "What this layer is trained to where the target is empty: left free, see-through, or fading out around it.",
    default: "free",
    look: "tiles",
    options: [
      { value: "free", label: "Ignore" },
      { value: "clear", label: "Transparent" },
      { value: "fade", label: "Feathered" },
    ],
  }),
  feather: amount({ label: "Feather", help: "Width of the fade, as a share of the canvas height. 0 is a hard edge.", min: 0, max: 0.5, displayScale: 100, digits: 0, suffix: "%", default: 0.1 }),
  edge: amount({
    label: "Shift edge",
    help: "Where the fade starts from the target's outline. Above 0 keeps an opaque margin; below 0 starts inside it.",
    min: -0.2,
    max: 0.2,
    displayScale: 100,
    digits: 0,
    suffix: "%",
    default: 0,
  }),
  size: amount({ label: "Size", help: "Where the vignette has faded out: 100% touches the middle of the canvas edges.", min: 0.1, max: 1.5, displayScale: 100, digits: 0, suffix: "%", default: 0.8 }),
  softness: amount({ label: "Softness", help: "How much of the way from the middle the fade takes. 0 is a hard edge.", min: 0, max: 1, displayScale: 100, digits: 0, suffix: "%", default: 0.5 }),
  metric: choice({
    label: "Match",
    help: "What counts as a match. Colour: every channel. Brightness: light and dark only. Structure: local patterns.",
    default: "mse",
    look: "tiles",
    options: [
      { value: "mse", label: "Colour" },
      { value: "luma", label: "Brightness" },
      { value: "ssim", label: "Structure" },
    ],
  }),
  match_contrast: flag({
    label: "Match the pattern, not the overall level",
    help: "Evens out brightness and contrast first, so the right shapes are not penalised for being darker or flatter.",
    default: false,
  }),
  error: choice({
    label: "Errors",
    help: "Squared smooths over small misses. Absolute keeps edges sharper and shrugs off a few far-off pixels.",
    default: "squared",
    options: [
      { value: "squared", label: "Squared" },
      { value: "absolute", label: "Absolute" },
    ],
  }),
  scales: amount({ label: "Scales", help: "Also compare blurred copies, each half the size, so the overall layout counts more.", min: 1, max: 4, digits: 0, default: 1 }),
  mix_pixels: amount({ label: "Pixels", help: "How much matching the target's own values counts, as Match says. At 0 the colours are free to drift.", min: 0, max: 2, digits: 2, default: 1 }),
  mix_gradient: amount({ label: "Gradient", help: "How much matching the change from pixel to pixel counts: outlines and shading, whatever the colour.", min: 0, max: 2, digits: 2, default: 0 }),
  mix_laplacian: amount({ label: "Laplacian", help: "How much matching the finest lines and texture counts. Smooth shading and colour are ignored.", min: 0, max: 2, digits: 2, default: 0 }),
  mix_size: amount({ label: "Edge size", help: "How wide Gradient and Laplacian read, as a share of the canvas. Small follows fine lines, large soft shapes.", min: 0.002, max: 0.05, log: true, displayScale: 100, digits: 1, suffix: "%", default: 0.005 }),
  fit: choice({
    label: "Placement",
    help: "How the image sits on the canvas. Fill crops it; Fit shows all of it; Stretch distorts it.",
    default: "cover",
    options: [
      { value: "cover", label: "Fill" },
      { value: "contain", label: "Fit" },
      { value: "stretch", label: "Stretch" },
    ],
  }),
  style_scale: amount({ label: "Scale", help: "How big the target's texture comes out on this layer. 2 doubles its grain; 0.5 halves it.", min: 0.25, max: 4, log: true, digits: 2, suffix: "×", default: 1 }),
  style_colour: amount({ label: "Colour", help: "How much the target's colours count beside its texture. 0% matches texture only, in any colour.", min: 0, max: 1, displayScale: 100, digits: 0, suffix: "%", default: 1 }),
  band_low: amount({ label: "Coarsest", help: "The coarsest detail compared, from the largest shapes (0%) up. Coarser detail is left free.", min: 0, max: 0.95, displayScale: 100, digits: 0, suffix: "%", default: 0 }),
  band_high: amount({ label: "Finest", help: "The finest detail compared, up to single pixels (100%). Finer detail is left free.", min: 0.05, max: 1, displayScale: 100, digits: 0, suffix: "%", default: 1 }),
  spectrum_colour: flag({ label: "In colour", help: "Compare the detail of red, green and blue each. Off: brightness only, colours are free.", default: false }),
  map_invert: flag({ label: "Invert", help: "Swaps strong and weak. With Detail, white text on black gives smooth letters in a busy pattern.", default: false }),
  map_local: flag({ label: "Local", help: "Compares each spot with what is around it, not the whole picture, so dim text beside bright text counts as much.", default: false }),
  map_size: amount({ label: "Size", help: "How far around each spot to look, as a share of the canvas. Small follows thin strokes, large whole letters.", min: 0.02, max: 0.5, log: true, displayScale: 100, digits: 0, suffix: "%", default: 0.1 }),
  beta: amount({ label: "Falloff β", help: "How fast detail thins out from coarse to fine. 2 is like a natural photo; lower is busier, higher is smoother.", min: 0, max: 4, default: 2 }),
};

export type Mix = Required<Pick<Objective, "mix_pixels" | "mix_gradient" | "mix_laplacian" | "mix_size">>;

/** An image goal's mix: the engine leaves it out while it is all at its defaults. */
export function mixOf(o: Objective): Mix {
  const { mix_pixels, mix_gradient, mix_laplacian, mix_size } = OBJECTIVE;
  return { mix_pixels: o.mix_pixels ?? mix_pixels.default, mix_gradient: o.mix_gradient ?? mix_gradient.default, mix_laplacian: o.mix_laplacian ?? mix_laplacian.default, mix_size: o.mix_size ?? mix_size.default };
}

/** A mix slider's value as kept: as it is shown, so that one that reads 0 is 0 and its term is not worked out. */
export const mixAmount = (v: number): number => Math.round(v * 100) / 100;

/** Whether Edge size does anything: something reads edges. */
export const readsEdges = (o: Objective): boolean => mixOf(o).mix_gradient > 0 || mixOf(o).mix_laplacian > 0;

/** The loss terms in a few words for their closed fold: "Gradient 1" for one, "0 · 1 · 0.25" (in the sliders' order) for more, as their names do not fit the narrowest panel. Nothing for pixels alone, as they start. */
export function mixLine(o: Objective): string {
  const m = mixOf(o);
  if (m.mix_pixels === OBJECTIVE.mix_pixels.default && !readsEdges(o)) return "";
  const terms = ["mix_pixels", "mix_gradient", "mix_laplacian"] as const;
  const on = terms.filter((k) => m[k] > 0);
  if (!on.length) return "Off";
  const shown = (k: (typeof terms)[number]) => String(+m[k].toFixed(2));
  return on.length === 1 ? `${OBJECTIVE[on[0]].label} ${shown(on[0])}` : terms.map(shown).join(" · ");
}

/** Whether an image goal asks for anything of the layer's colours or transparency (the engine's `trains`). */
export function asksForSomething(o: Objective, hasAlpha: boolean): boolean {
  if (!o.enabled || o.weight <= 0) return false;
  return o.kind !== "image" || o.channels === "a" || mixOf(o).mix_pixels > 0 || readsEdges(o) || (hasAlpha && (o.channels || "rgba").includes("a"));
}

/** What a map goal can read from the target (`from`) and move on the layer (`to`), each with its help. */
export const MAP_FEATURES: Record<MapFeature, { label: string; from: string; to: string }> = {
  brightness: { label: "Brightness", from: "Light parts are strong, dark parts weak. In white text on black, the letters are strong.", to: "Lighter where the target is strong, darker where it is weak. White text on black: light letters." },
  colour: { label: "Colour", from: "Red parts are strong, cyan parts weak. In red text on cyan, the letters are strong.", to: "Redder where the target is strong, more cyan where it is weak. White text on black: red letters." },
  saturation: { label: "Saturation", from: "Vivid parts are strong, grey parts weak. In red text on grey, the letters are strong.", to: "More vivid where the target is strong, greyer where it is weak. White text on black: vivid letters." },
  a: { label: "Opacity", from: "Solid parts are strong, clear parts weak. A target that is solid all over is read by its brightness.", to: "More solid where the target is strong, clearer where it is weak. White text on black: solid letters." },
  edges: { label: "Edges", from: "Outlines are strong, flat parts weak. In white text on black, the rims of the letters are strong.", to: "Sharp lines where the target is strong, calm where it is weak. With Edges as Target: outlined letters." },
  detail: { label: "Detail", from: "Busy pattern is strong, smooth parts weak. In grainy text on a plain ground, the letters are strong.", to: "Busy pattern where the target is strong, smooth where it is weak. White text on black: busy letters." },
  r: { label: "Red", from: "The more red, the stronger. In white text on black, the letters are strong.", to: "More red where the target is strong, less where it is weak. White text on black: letters with more red." },
  g: { label: "Green", from: "The more green, the stronger. In white text on black, the letters are strong.", to: "More green where the target is strong, less where it is weak. White text on black: letters with more green." },
  b: { label: "Blue", from: "The more blue, the stronger. In white text on black, the letters are strong.", to: "More blue where the target is strong, less where it is weak. White text on black: letters with more blue." },
};

/** 0..1 along the weight slider, for the bar on an objective's card. */
export function weightBar(weight: number): number {
  const { min, max } = OBJECTIVE.weight;
  return (Math.log10(Math.max(min, Math.min(max, weight))) - Math.log10(min)) / (Math.log10(max) - Math.log10(min));
}

/** One goal the + Goal menu can add. */
export type AddItem = {
  label: string;
  help: string;
  /** Asks for an image file first. */
  pick?: boolean;
  /** Needs the style model or another layer: the tab warns or holds it back. */
  needs?: readonly ("style" | "other-layer")[];
  /** `alpha`: the layer has transparency. */
  make: (with_?: { asset?: string | null; layer?: string | null; alpha?: boolean }) => Objective;
};

// The + Goal menu asks two things: what to match (the source) and how (the method).
export type GoalSource = "image" | "layers" | "layer" | "original";
export type GoalMethod = "pixels" | "style" | "detail" | "map";

export const SOURCES: Record<GoalSource, { label: string; one: string; help: string }> = {
  image: { label: "Image", one: "Image", help: "An image file." },
  layers: { label: "Targets", one: "Target", help: "The layers marked as target, as arranged." },
  layer: { label: "Layer", one: "Layer", help: "Another layer as it looks now, shown or not." },
  original: { label: "Original", one: "Original", help: "This layer's own picture from before training." },
};

export const METHODS: Record<GoalMethod, { label: string; kind: "image" | "style" | "spectral" | "map"; help: string }> = {
  pixels: { label: "Pixels", kind: "image", help: "Pixel by pixel: where things are matters." },
  style: { label: "Style", kind: "style", help: "Texture and colour, not layout: the look of brushwork and grain." },
  detail: { label: "Detail", kind: "spectral", help: "How busy or smooth at each scale, not where: the power spectrum." },
  map: { label: "Map", kind: "map", help: "One quality follows another: its brightness as this layer's detail." },
};

const REGULARISER_NAMES: Record<RegulariserKind, string> = { range: "Range", smooth: "Smooth", l1: "L1", l2: "L2", neurons: "Whole neurons", wiring: "Wiring" };

/** A goal's name: its source, and its method unless that is pixels. */
export function goalName(o: Pick<Objective, "kind" | "source" | "spectrum">): string {
  if (o.kind === "anchor") return "Weight anchor";
  if (isRegulariser(o)) return REGULARISER_NAMES[o.kind];
  if (o.source === "vignette") return "Vignette";
  if (o.kind === "spectral" && o.source === "image" && o.spectrum !== "image") return "Falloff";
  const source = SOURCES[o.source as GoalSource];
  if (o.kind === "image") return source.label;
  return `${source.one} ${o.kind === "style" ? "style" : o.kind === "map" ? "map" : "detail"}`;
}

export type GoalBadge = GoalSource | "style" | "detail" | "map" | "vignette" | "falloff" | "anchor";

/** The icon in a goal tile's corner: the one it was picked by in the + Goal menu. A goal that
 * compares by style or detail shows its method; one that compares pixels, its source. */
export function goalBadge(o: Pick<Objective, "kind" | "source" | "spectrum">): GoalBadge | null {
  if (o.kind === "anchor") return "anchor";
  if (isRegulariser(o)) return null; // its picture is its icon
  if (o.source === "vignette") return "vignette";
  if (o.kind === "spectral") return o.source === "image" && o.spectrum !== "image" ? "falloff" : "detail";
  if (o.kind === "style" || o.kind === "map") return o.kind;
  return o.source as GoalSource;
}

/** The goal that matches `source` by `method`. */
export function goalItem(source: GoalSource, method: GoalMethod): AddItem {
  const kind = METHODS[method].kind;
  const needs = [...(method === "style" ? (["style"] as const) : []), ...(source === "layer" ? (["other-layer"] as const) : [])];
  const make = (w?: { asset?: string | null; layer?: string | null }): Objective => {
    const o = newObjective(kind, source === "image" ? (w?.asset ?? null) : null, source);
    if (source === "layer") o.layer = w?.layer ?? null;
    if (source === "original" && kind === "style") o.weight = 0.3; // 0.03 is a light touch, 3 barely lets the picture change
    return o;
  };
  return { label: goalName(make({ asset: "?" })), help: `${SOURCES[source].help} ${METHODS[method].help}`, pick: source === "image", needs: needs.length ? needs : undefined, make };
}

/** Goals that match nothing: a shape for the transparency, and a brake on the network. */
export const OTHER_GOALS: AddItem[] = [
  { label: "Vignette", help: "Fade toward the edges of the canvas: transparency on an RGBA layer, otherwise brightness. Any channels.", make: (w) => ({ ...newObjective("image", null, "vignette"), channels: w?.alpha ? "a" : "rgb" }) },
  { label: "Falloff", help: "Detail that thins out from coarse to fine like natural pictures (1/f noise): smooth or busy.", make: () => newObjective("spectral", null, "image") },
  { label: "Weight anchor", help: "Hold the network near its starting weights: the further they move, the more it costs.", make: () => ({ ...newObjective("anchor", null), weight: 10 }) },
];

/** Goals that shape how the network does it, whatever it draws. Strength 1 is the engine's UNIT (train/regularise.py). */
export const REGULARISER_GOALS: AddItem[] = REGULARISERS.map((kind) => ({ label: REGULARISER_NAMES[kind], help: KINDS[kind].help, make: () => newObjective(kind, null) }));

/** Whether a goal's target is an image file, placed on the canvas by its Placement. */
export function aimsAtFile(o: Pick<Objective, "kind" | "source" | "spectrum" | "asset">): boolean {
  return o.source === "image" && !!o.asset && o.kind !== "anchor" && !isRegulariser(o) && (o.kind !== "spectral" || o.spectrum === "image");
}
