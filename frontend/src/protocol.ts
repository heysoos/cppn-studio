import type { Rate } from "./weights/rates";
// Types shared with the engine, and the binary frame codec.
import type { Tip } from "./render/tips";
import type { Gradient, Selection } from "./state/selection";

/** How a network's Fourier waves are drawn: see net/cppn.py. */
export type FourierMode = "classic" | "gaussian" | "uniform" | "grid" | "octaves";

/** Places a layer: document = (tx, ty) + turn(rotation) * (scale_x * x, scale_y * y). A negative scale flips that axis. */
export type Transform = { tx: number; ty: number; rotation: number; scale_x: number; scale_y: number };
/** [x, y, l, r, ml, mr]: a point, its handle lengths (fractions of the gap to each neighbour) and the slopes either side. */
export type CurvePoint = [number, number, number, number, number, number];
export type CurveChannel = "all" | "r" | "g" | "b" | "a";
/** [in black, grey, in white, out black, out white]; grey is a gamma, 1 leaves mid grey. */
export type Levels = [number, number, number, number, number];
/** One channel's curve: exposure (stops) and contrast, then levels, then points. */
export type ChannelCurve = { exposure?: number; contrast?: number; levels?: Levels; points?: CurvePoint[] };
/** The Tone curve effect's `curves`: a curve by channel, All first, then R, G, B; A bends transparency. */
export type Curves = Partial<Record<CurveChannel, ChannelCurve>>;
/** `fill` is the mask past the edge of its image: 0 hides (imported masks), 1 goes on as at the edge (painted ones). */
export type MaskChannel = "alpha" | "luma" | "r" | "g" | "b";
// `layer`: a layer's id (its own included) whose picture makes the mask, live; empty or missing: the image `asset`
export type Mask = { asset: string; transform: Transform; invert: boolean; linked: boolean; channel: MaskChannel; fill?: number; layer?: string };
export type ImageChannels = "grey" | "rgb" | "rgba";
/** `asset` is empty when the input is made from a layer (its id in `layer`). */
export type ImageInput = { asset: string; gain: number; layer?: string; channels?: ImageChannels; fit?: number[] | null };
export type GradientStop = [number, string];

export type NetworkSpec = {
  widths: number[];
  activation: "tanh" | "sine" | "mfn";
  /** tanh networks: each layer's activation, the input sum first. Layers it does not reach: none, then tanh. */
  activations: string[];
  first_omega0: number;
  hidden_omega0: number;
  fourier: boolean;
  fourier_dim: number;
  fourier_scale: number;
  /** How the waves are drawn (net/cppn.py); classic keeps old seeds as they were. */
  fourier_mode: FourierMode;
  /** 1 to 8 expressions over x, y, r, a (see src/expr). */
  inputs: string[];
  normalize_inputs: boolean;
  image_inputs: ImageInput[];
  coord_scale: number;
  z_dim: number;
  z_scale: number;
  /** The colour model of the outputs; `alpha` adds transparency to any of them. */
  output: "rgb" | "mono" | "hsv" | "oklab" | "evenlab";
  alpha: boolean;
  gradient: GradientStop[];
  /** Gradient output: the value wraps round and the stops form a loop. */
  gradient_loop: boolean;
  /** Gradient output: colours between stops are mixed in this space. */
  gradient_space: "rgb" | "oklab" | "evenlab";
  /** tanh networks: how the starting weights are drawn from the seed (net/cppn.py). Classic: the original draw. */
  init?: InitScheme;
  /** σw: each weight's spread, times 1/√(inputs it has). */
  init_weight?: number;
  /** σb: the hidden biases' spread. */
  init_bias?: number;
  /** Student‑t degrees of freedom. */
  init_nu?: number;
  /** Sparse: non-zero inputs per neuron. */
  init_k?: number;
  /** The groups of weights drawn their own way, not as `init` has them (net/groups.py). */
  init_groups?: Partial<Record<WeightGroup, GroupEntry>>;
  seed: number;
};
/** What set_net takes: `init_groups` as changes to the groups, or null for all of them back to the draw. */
export type NetChanges = Partial<Omit<NetworkSpec, "seed" | "init_groups">> & { init_groups?: GroupChanges | null };
export type WeightGroup = "inputs" | "latent" | "hidden" | "biases" | "readout";
export type GroupDist = "uniform" | "normal" | "student_t" | "sparse" | "orthogonal";
/** `spread`: the standard deviation, before dividing by 1, √(the neuron's inputs) or √(the mean of its
 *  layer's inputs and outputs) as `per` says; `nu`: Student‑t; `k`: Sparse. */
/** Changes to init_groups: each group takes the settings given and keeps its others; null: back to the draw. */
export type GroupChanges = Partial<Record<WeightGroup, Partial<GroupEntry> | null>>;
export type GroupEntry = { dist: GroupDist; spread: number; per: "none" | "in" | "avg"; nu: number; k: number };
export type InitScheme = "classic" | "normal" | "orthogonal" | "student_t" | "sparse" | "xavier" | "kaiming";

/** The engine's defaults for a new network: what right-click reset goes back to. */
export const DEFAULT_NET = {
  first_omega0: 15,
  hidden_omega0: 30,
  fourier_dim: 128,
  fourier_scale: 3,
  coord_scale: 2,
  z_dim: 16,
  z_scale: 1,
  init_weight: 2,
  init_bias: 0.5,
  init_nu: 3,
  init_k: 3,
} as const;

type LayerBase = {
  id: string;
  name: string;
  visible: boolean;
  opacity: number;
  blend: string;
  transform: Transform;
  mask: Mask | null;
  /** Part of the training target, not of the picture. */
  target: boolean;
  /** Clipped to the layer below: it shows only where that layer does (a clipping mask). */
  clip: boolean;
  /** Effects on the layer's pixels, applied in order, and the layer's fx switch for all of them. */
  effects: Effect[];
  effects_on: boolean;
  /** Times each effect's size: holds it to the art when the canvas is reframed. 1 when left out. */
  effect_scale?: number;
  /** The id of the group it is in; missing when in none. */
  group?: string;
};

/** One setting of an effect, as the engine describes it. */
export type EffectParam = {
  name: string;
  kind: "amount" | "choice" | "flag" | "colour" | "point" | "curves";
  label: string;
  help: string;
  default: number | string | boolean | number[] | Curves;
  min: number | null;
  max: number | null;
  choices: string[];
  /** size: a share of the canvas's short side; angle: a direction; turn: an amount of turning (radians); point: a layer-space point. */
  unit: "size" | "angle" | "turn" | "point" | null;
  /** Amounts snap to multiples of this from the minimum (1: a whole number). */
  step?: number | null;
  /** The icon on the setting's row, when its kind and name do not pick a fitting one. */
  icon?: string | null;
  /** Until it is set it has this other param's value, not `default`. */
  like?: string | null;
  /** [a choice param, the choices it counts for]: hidden for the others. */
  when?: [string, string[]] | null;
};
/** What the engine says about one kind of effect (the catalogue in its meta message). */
export type EffectSpec = {
  kind: string;
  label: string;
  group: "Colour" | "Blur" | "Edges" | "Tone" | "Alpha" | "Shape" | "Distort" | "Stylise";
  help: string;
  training: "exact" | "soft" | "skip";
  training_note: string;
  local: boolean;
  /** A pure coordinate warp (Mirror, Twirl): training asks the network at the moved places instead of moving pixels. */
  warp?: boolean;
  picture: "split" | "curve" | "handle";
  /** How far (canvas units) the effect reads from: 0 local, "inf" anywhere, else factor x a setting (+ |another|). */
  reach: EffectReach;
  params: EffectParam[];
  /** The GLSL fragment shader of each pass, prelude included. */
  passes: string[];
  /** The icon's SVG text. */
  icon: string;
  example: boolean;
  /** Settings for the picker's picture of the effect, strong enough to show at a thumbnail's size. */
  preview?: Effect["params"];
};
export type EffectReach = 0 | "inf" | { param: string; factor: number; plus?: string };
export type Effect = { id: string; kind: string; enabled: boolean; params: Record<string, number | string | boolean | number[] | Curves> };
/** Goals that act on the network and not on its picture (train/regularise.py). */
export const REGULARISERS = ["range", "smooth", "l1", "l2", "neurons", "wiring"] as const;
export type RegulariserKind = (typeof REGULARISERS)[number];
export type Objective = {
  id: string;
  /** "anchor" holds the weights near the layer's original ones. */
  kind: "image" | "style" | "spectral" | "anchor" | "map" | RegulariserKind;
  weight: number;
  enabled: boolean;
  /** What it compares against: an image file, the layers marked as target, one layer, the layer's own original look, or a vignette. */
  source: "image" | "layers" | "layer" | "original" | "vignette";
  /** source "layer": the id of the layer to aim at. */
  layer: string | null;
  /** image: the outputs it trains, as letters of "rgba"; "" is all the layer has. */
  channels: string;
  /** image: what transparency is trained to outside the target: nothing ("free"), transparent ("clear"), or a fade around its outline ("fade"). */
  outside: "free" | "clear" | "fade";
  /** fade: its width, and where it starts measured out from the target's outline; fractions of the canvas height. */
  feather: number;
  edge: number;
  /** vignette: where it has faded out (1 touches the middle of the canvas edges), and how much of the way the fade takes. */
  size: number;
  softness: number;
  /** image: 1 matches every training pixel; less compares blurred pictures, so only the layout counts. */
  detail: number;
  asset: string | null;
  fit: "cover" | "contain" | "stretch";
  metric: "mse" | "luma" | "ssim";
  match_contrast: boolean;
  /** image: how a miss counts. Absolute is Charbonnier's smooth |d|. */
  error: "squared" | "absolute";
  /** image: also compare blurred copies, each half the size; this many sizes in all (1-4). */
  scales: number;
  /** image: how much the pixels, their gradient and their Laplacian each count, and how wide the last two read (a share
   * of the canvas's short side). Left out while all are at their defaults: read them with mixOf (settings/objectives.ts). */
  mix_pixels?: number;
  mix_gradient?: number;
  mix_laplacian?: number;
  mix_size?: number;
  style_weights: number[];
  spectrum: "image" | "slope";
  beta: number;
  /** style: how big the reference's texture comes out; style_colour: how much colour counts (0: brightness only). */
  style_scale: number;
  style_colour: number;
  /** spectral: the detail compared, from coarsest (0) to finest (1); spectrum_colour: each colour, not only brightness. */
  band_low: number;
  band_high: number;
  spectrum_colour: boolean;
  /** map: what is read from the target, what follows it on the layer, and whether it follows the other way round. */
  map_from: MapFeature;
  map_to: MapFeature;
  map_invert: boolean;
  /** map: compared around every spot instead of over the whole picture; map_size is how wide, a share of the short side. */
  map_local: boolean;
  map_size: number;
};
export type MapFeature = "brightness" | "colour" | "saturation" | "a" | "edges" | "detail" | "r" | "g" | "b";

export type TrainSpec = {
  /** The loss sees the layer after its effects. */
  through_effects: boolean;
  objectives: Objective[];
  optimizer: "adam" | "sgd" | "muon" | "madam" | "langevin";
  /** Settings of one optimiser each. These and the constraint are left out while at their defaults: read them with trainOf. */
  adam_momentum: number;
  sgd_momentum: number;
  muon_momentum: number;
  /** langevin: how much noise each step adds. */
  temperature: number;
  /** "singular": every weight matrix keeps its original's singular values; below strength 1 they may stray. */
  weight_constraint: "none" | "singular";
  constraint_strength: number;
  lr: number;
  lr_decay: number;
  decay_every: number;
  /** Steps a run from the start climbs to lr over; 0 = none. Old files load as 0. */
  warmup: number;
  /** "cosine" falls to lr * lr_end at max_steps; "step" (and cosine without a limit) uses lr_decay. */
  schedule: "step" | "cosine";
  lr_end: number;
  /** Each tensor's gradient rescaled to unit size every step. */
  grad_norm: boolean;
  /** The whole gradient clipped to this length; 0 = off. */
  clip_norm: number;
  /** Previews and the kept result use the weights averaged over recent steps (EMA); 0 = off. */
  ema: number;
  /** The Fourier features' and first layer's rate, as a share of lr. */
  first_lr: number;
  /** Fourier waves (not classic) fade in coarsest first over this many steps; 0 = all at once. */
  fourier_anneal: number;
  resolution: number;
  z_noise: number;
  coord_noise: number;
  trainable: "all" | "freeze_readout";
  mask_aware: boolean;
  /** Where a step looks: an even grid over the canvas, that grid fitted to the targets' area, or points scattered toward their detail. */
  sampling: "grid" | "area" | "scatter" | "patches";
  /** scatter: 0 spreads the points evenly, 1 follows the targets' detail. */
  emphasis: number;
  /** scatter: points per step; 0 = as many as the even grid has. */
  points: number;
  /** patches: how many close-up squares a step looks at besides the even grid, and the pixels along a side of each. */
  patches: number;
  patch_size: number;
  /** patches: how much of the canvas a patch covers, as a share of its short side; each picks a size between these. */
  patch_min: number;
  patch_max: number;
  /** patches: shapes drawn by hand, each a list of [x, y] document points, looked at every step. */
  drawn_patches: number[][][];
  /** patches: whether every step also looks at the whole canvas; off, only the patches count. */
  whole_canvas: boolean;
  max_steps: number;
  /** Learning rates by column, neuron or weight, relative to lr; frozen ones do not train. */
  rates?: Rate[];
  preview_every: number;
};

/** The engine's defaults, for showing settings before the first edit creates them. */
export const DEFAULT_TRAIN: TrainSpec = {
  through_effects: true,
  objectives: [],
  optimizer: "adam",
  adam_momentum: 0.9,
  sgd_momentum: 0,
  muon_momentum: 0.95,
  temperature: 0.25,
  weight_constraint: "none",
  constraint_strength: 1,
  lr: 1e-3,
  lr_decay: 1,
  decay_every: 1000,
  warmup: 100,
  schedule: "cosine",
  lr_end: 0.1,
  grad_norm: false,
  clip_norm: 1,
  ema: 0,
  first_lr: 1,
  fourier_anneal: 0,
  resolution: 256,
  z_noise: 0,
  coord_noise: 0,
  trainable: "all",
  mask_aware: false,
  sampling: "area",
  emphasis: 0.5,
  points: 0,
  patches: 8,
  patch_size: 64,
  patch_min: 0.1,
  patch_max: 0.3,
  drawn_patches: [],
  whole_canvas: true,
  max_steps: 0,
  preview_every: 20,
};

/** A layer's training settings, whole: the document leaves some out while they are at their defaults. */
export const trainOf = (train: TrainSpec | null | undefined): TrainSpec => (train ? { ...DEFAULT_TRAIN, ...train } : DEFAULT_TRAIN);

export function newObjective(kind: Objective["kind"], asset: string | null, source: Objective["source"] = "image"): Objective {
  return {
    id: `o${Date.now().toString(36)}${Math.floor(Math.random() * 1296).toString(36)}`,
    kind,
    weight: 1,
    enabled: true,
    source,
    layer: null,
    channels: "",
    outside: "free",
    feather: 0.1,
    edge: 0,
    size: 0.8,
    softness: 0.5,
    detail: 1,
    asset,
    fit: "cover",
    metric: "mse",
    match_contrast: false,
    error: "squared",
    scales: 1,
    mix_pixels: 1,
    mix_gradient: 0,
    mix_laplacian: 0,
    mix_size: 0.005,
    style_weights: [1, 1, 1, 1, 1],
    spectrum: asset ? "image" : "slope",
    beta: 2,
    style_scale: 1,
    style_colour: 1,
    band_low: 0,
    band_high: 1,
    spectrum_colour: false,
    map_from: "brightness",
    map_to: "detail",
    map_invert: false,
    map_local: false,
    map_size: 0.1,
  };
}

/** step, total loss, each objective's loss, learning rate */
export type HistoryRow = [number, number, Record<string, number>, number?];
/** A setting changed during a run, at the step it had reached (see app/events.py). */
export type TrainEventKind = "train" | "goal" | "network" | "layer" | "target" | "canvas";
/** A project opened or saved lately; `thumb` is the URL of the picture saved in it. */
export type RecentProject = { path: string; name: string; folder: string; thumb: string };
export type TrainEvent = { step: number; kind: TrainEventKind; key: string; label: string; from?: unknown; to?: unknown; text: string };
import type { GradHistogram } from "./kit/gradChart";
export type TrainStatus = {
  layer: string | null;
  status: "idle" | "running" | "paused" | "stopped";
  step: number;
  stepsPerSec: number;
  lr: number;
  losses: { total: number | null; objectives: Record<string, number> };
  message: string | null;
  /** When it stopped for want of video memory: a training resolution that fits. */
  fitsResolution?: number | null;
  /** The run's gradient histogram, averaged over recent steps; null before its first step. */
  grads?: GradHistogram | null;
};

export type CPPNLayer = LayerBase & { kind: "cppn"; net: NetworkSpec; z: number[]; train: TrainSpec | null; trained_steps: number };
/** "image": an imported image, live; "pixels": a pixel layer, made in the app to draw on. */
export type ImageLayer = LayerBase & {
  kind: "image" | "pixels";
  asset: string;
  /** The box [x0, y0, x1, y1] the raster covers in the layer's own units, once it has grown; absent: fitted to the canvas. */
  frame?: number[] | null;
};
/** One colour or a gradient; colours are "#rrggbb" or "#rrggbbaa". A gradient is placed by the layer's transform. */
/** Type. Sizes in points at the canvas dpi, the stroke in canvas pixels, tracking in 1/1000 em.
 *  Point text (`box` null) starts on its first baseline at the layer's origin; paragraph text wraps
 *  inside `box` ([width, height], canvas pixels) whose top-left corner is the origin. */
export type TextProps = {
  text: string;
  font: string;
  style: string;
  size: number;
  leading: number | null;
  tracking: number;
  kerning: boolean;
  align: TextAlign;
  color: string;
  stroke_color: string;
  stroke_width: number;
  stroke_position: StrokePosition;
  hscale: number;
  vscale: number;
  baseline: number;
  caps: boolean;
  /** Forced styles: drawn on any face, whether or not it has a bold or italic of its own. */
  bold: boolean;
  italic: boolean;
  underline: boolean;
  script: TextScript;
  box: [number, number] | null;
};
export type TextScript = "none" | "sub" | "super";
export type TextAlign = "left" | "center" | "right" | "justify";
export type StrokePosition = "outside" | "center" | "inside";
export type TextLayer = LayerBase & TextProps & { kind: "text"; /** Renamed by hand: the name no longer follows the text. */ named: boolean };
/** A group of layers. Its members lie directly below it in the document's list, in one unbroken run (layers/tree.ts).
 *  `blend`: "pass_through", or any layer's mode. `transform` places nothing but its effects: moving a group moves
 *  what it holds, and this along with them (layers/placing.ts). */
export type GroupLayer = LayerBase & { kind: "group"; /** In the Layers panel: saved, not an undo step. */ folded: boolean };
export type Layer = CPPNLayer | ImageLayer | TextLayer | GroupLayer;

/** `origin`: where patterns laid on the canvas start; `reach`: how far past it effects may read, once art was cropped
 *  away there. Both in document coordinates, there only once the canvas was reframed. */
export type Canvas = { width_px: number; height_px: number; dpi: number; background: string | null; origin?: number[] | null; reach?: number[] | null };
/** `selection` is the marquee's: part of the document so that changing it is an undo step. */
export type Doc = { canvas: Canvas; layers: Layer[]; selection?: Selection | null };
export type Region = { x0: number; y0: number; x1: number; y1: number; width: number; height: number };

/** [a, b, c, d, e, f]: x' = a x + c y + e, y' = b x + d y + f */
export type Affine = [number, number, number, number, number, number];

/** A copy to make: `copy` names it, `above` is the layer it goes above, `members` names the copies of what a group holds. */
export type CopyAsked = { id: string; copy?: string; above?: string; members?: Record<string, string> };

export type Command =
  | { op: "set_layer"; id: string; props: Partial<Omit<LayerBase, "id" | "mask" | "transform">> & { transform?: Partial<Transform> } }
  | { op: "set_net"; id: string; props: NetChanges }
  | { op: "set_train"; id: string; props: Partial<TrainSpec> }
  | { op: "reseed"; id: string; seed: number }
  | { op: "set_weights"; id: string; layer: number; neuron: number; input?: number; value?: number; weights?: number[]; bias?: number }
  | { op: "reset_weights"; id: string; to: "seed" | "preset" | "trained" | "start" | "zero" | "original"; layer?: number; neuron?: number; input?: number; bias?: boolean }
  | { op: "scale_weights"; id: string; column: number; neuron?: number; factor: number }
  | { op: "set_rate"; id: string; column: number; neuron?: number; input?: number; scale?: number; frozen?: boolean }
  | { op: "reset_rates"; id: string; column?: number; neuron?: number; input?: number }
  | { op: "set_z"; id: string; z: number[] }
  | { op: "add_pixels"; above?: string; id?: string }
  | { op: "add_text"; props: Partial<TextProps>; transform?: Partial<Transform>; above?: string; id?: string }
  | { op: "set_text"; id: string; props: Partial<TextProps> }
  // with `tip`, dabs of that tip (`flow` per dab, `seed` for its random parts); without, the original line brush (`feather`)
  | { op: "paint"; id: string; on: "mask" | "layer"; points: [number, number][]; size: number; feather?: number; opacity: number; erase: boolean; colour?: string; tip?: Tip; flow?: number; seed?: number; selection?: Selection }
  // Quick mask: the same stroke, on the selection
  | { op: "paint"; on: "selection"; points: [number, number][]; size: number; opacity: number; erase: boolean; tip?: Tip; flow?: number; seed?: number }
  // fill all of a layer, or a selection, with a colour or a gradient; clear empties a selection
  | { op: "fill"; id: string; on: "mask" | "layer"; colour?: string; gradient?: Gradient; opacity?: number; selection?: Selection }
  | { op: "clear"; id: string; on: "mask" | "layer"; selection: Selection }
  | { op: "apply_preset"; id: string; name: string; props: NetChanges; z?: number[] }
  | { op: "set_mask"; id: string; mask: (Partial<Mask> & ({ asset: string } | { layer: string })) | null }
  | { op: "set_mask_props"; id: string; props: Partial<Omit<Mask, "transform">> & { transform?: Partial<Transform> } }
  | { op: "add_cppn"; seed?: number; preset?: string }
  | { op: "add_image"; asset: string; above?: string }
  | { op: "remove_layer"; id: string }
  /** `copy` names the copy, `above` the layer it goes above (default: the one copied). */
  | { op: "duplicate_layer"; id: string; copy?: string; above?: string }
  /** Made in turn, as one edit: what these layers read of each other, the copies read of the copies. */
  | { op: "duplicate_layers"; copies: CopyAsked[] }
  | { op: "rasterize_layer"; id: string }
  /** Into one pixel layer, which keeps the bottom one's id; a single id merges into the layer below. */
  | { op: "merge_layers"; ids: string[] }
  | { op: "merge_visible" }
  | { op: "stamp_visible" }
  | { op: "apply_effects"; id: string }
  | { op: "apply_mask"; id: string }
  | { op: "paste_layers"; above?: string | null }
  | { op: "move_layer"; id: string; index: number }
  /** Layers (a group with all it holds) right above or below another, in the group that one is in; or on top in `group` ("": out of every group). */
  | { op: "move_layers"; ids: string[]; above?: string; below?: string; group?: string }
  /** Into a new group at the topmost one's place. With no ids, an empty group where `above`, `below` or `group` say. */
  | { op: "group"; ids: string[]; id?: string; name?: string; above?: string; below?: string; group?: string }
  | { op: "ungroup"; id: string }
  /** What a drag of several layers, or of a group, sends: placements worked out here (`placeGroup`), as one edit. `masks`: groups'
   *  linked image masks, by the group's id; `ids`: what is selected, which names the undo step. */
  | { op: "place_layers"; layers: Record<string, Partial<Transform>>; masks?: Record<string, Partial<Transform>>; ids?: string[] }
  /** How the Layers panel shows a group: saved, not an undo step. */
  | { op: "fold_group"; id: string; folded: boolean }
  | { op: "add_effect"; id: string; kind: string; at?: number; params?: Effect["params"] }
  | { op: "set_effect"; id: string; effect: string; props: { enabled?: boolean; params?: Effect["params"] } }
  | { op: "move_effect"; id: string; effect: string; to: number }
  | { op: "remove_effect"; id: string; effect: string }
  | { op: "set_canvas"; props: Partial<Canvas>; layers?: "fit" | "keep"; offset?: [number, number] }
  | { op: "set_selection"; selection: Selection | null; label?: string }
  /** Ctrl-click on a layer's picture: selects what it shows, or its mask. */
  | { op: "select_pixels"; id: string; on: "layer" | "mask"; mode: "new" | "add" | "subtract" | "intersect" };

/** Asks the engine to add an effect's example scene above a layer (or on top). */
export type PlaceExampleMessage = { type: "place_example"; kind: string; above?: string | null };

/** A network recipe: everything but the seed. What it leaves out is at its default (see presets.ts).
 *  Trained presets also carry a latent, and weights the engine keeps (`weights: true`). */
export type Preset = { name: string; builtin: boolean; net: Partial<Omit<NetworkSpec, "seed" | "image_inputs">>; z?: number[]; weights?: boolean };

export type UndoInfo = { canUndo: boolean; canRedo: boolean; undoLabel: string | null; redoLabel: string | null };
/** A step of the undo history. `op` is the command it began with, `layer` the name its layer had then
 * ("2 layers" for several; null: none), `on` the same for two steps over the same layers. */
export type Step = { id: number; label: string; op: string; layer: string | null; on: string | null; /** It changes the selection. */ selects?: boolean; /** It changes which layers there are, their order or their groups. */ regroups?: boolean };
/** What changed in the history: of the steps from `first` on the first `keep` stay, then come `steps`. `at`: the one the document is at. */
export type HistoryPatch = { first: number; keep: number; steps: Step[]; at: number };
export type ProjectInfo = { path: string | null; name: string; dirty: boolean };

export type StateMessage = {
  type: "state";
  ack?: number;
  /** The newest undo, redo or jump of this window's that the state includes. */
  stepped?: number;
  created?: string;
  /** A layer the engine wants selected (the one an example is about); `created` is then its effect. */
  select?: string;
  doc: Doc;
  renderKeys: Record<string, string>;
  maskKeys: Record<string, string | null>;
  /** Layers whose original (their weights from before training) is kept, with a number that changes when it does. */
  anchors?: Record<string, number>;
  /** Layers whose training can be carried on, with the step it left off at. */
  trainStates?: Record<string, number>;
  undo: UndoInfo;
  /** Only when the history changed. */
  history?: HistoryPatch;
  project: ProjectInfo;
  recovery?: { name: string; savedAt: string };
};

export type ServerMessage =
  | StateMessage
  | { type: "meta"; presets: Preset[]; blendModes: string[]; train?: { style: boolean; text: boolean }; recent?: RecentProject[]; effects?: EffectSpec[] }
  | ({ type: "train_status"; history: HistoryRow[]; reset: boolean; events?: TrainEvent[] } & Partial<TrainStatus>)
  | { type: "keys"; renderKeys: Record<string, string>; maskKeys: Record<string, string | null> }
  | { type: "error"; message: string; ack?: number; quiet?: boolean } // quiet: logged by the engine, not shown
  /** Something the engine did on its own (a failed autosave): shown like an error, but no edit of this window's failed. */
  | { type: "notice"; message: string; kind: "error" | "info" }
  | { type: "picked"; purpose: string; req: number | null; path: string | null }
  | { type: "render_none"; layer: string; kind: "layer" | "mask" | "thumb"; req: number }
  | { type: "variations"; layer: string; mode: "seed" | "z" | "preset" | "init"; req: number; items: ({ seed: number; z: number[] } | null)[]; names?: string[] }
  | { type: "export_progress"; stage: "image" | "layers"; done: number; total: number }
  | { type: "export_done"; path: string }
  | { type: "export_cancelled" }
  /** Pictures of steps, as data URLs, by step id; sent while the History window is open. */
  | { type: "step_pictures"; pictures: Record<string, string> };

export type FrameHeader = {
  kind: "layer" | "mask" | "thumb" | "variation";
  layer: string;
  req: number;
  key?: string;
  width: number;
  height: number;
  region?: Region;
  final: boolean;
  index?: number;
  toLocal?: Affine;
  /** The layer placement the picture was drawn under. Not the engine's: added on arrival (render/placements.ts). */
  transform?: Transform;
  /** The image a mask raster, or an image layer's raster, was made from. */
  asset?: string;
  /** Mask rasters: the mask's invert switch when it was rendered (the raster itself is not inverted). */
  invert?: boolean;
  /** Layer pictures: 3 when the picture is opaque and its pixels are RGB; RGBA without it. */
  channels?: 3;
  /** Layer pictures: the pixels are of this part only, [x, y, width, height]; the rest is clear. */
  box?: [number, number, number, number];
};

export type Frame = { header: FrameHeader; pixels: Uint8Array };

/** 4-byte little-endian header length, UTF-8 JSON header, then raw pixels. */
export function decodeFrame(data: ArrayBuffer): Frame {
  const n = new DataView(data).getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(data, 4, n))) as FrameHeader;
  return { header, pixels: new Uint8Array(data, 4 + n) };
}

export function encodeFrame(header: object, pixels: Uint8Array): ArrayBuffer {
  const head = new TextEncoder().encode(JSON.stringify(header));
  const out = new Uint8Array(4 + head.length + pixels.length);
  new DataView(out.buffer).setUint32(0, head.length, true);
  out.set(head, 4);
  out.set(pixels, 4 + head.length);
  return out.buffer;
}
