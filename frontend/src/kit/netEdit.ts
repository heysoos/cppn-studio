// What the network diagram's direct edits do: click the output, drag a layer, add one.
import type { NetworkSpec } from "../protocol";
import { NETWORK } from "../settings/network";
import { MAX_LAYERS, MAX_WIDTH, MIN_WIDTH } from "../randomize";

/** As many layers as the Architecture section allows. */
export const MOST_LAYERS = MAX_LAYERS * 4;

/** The output choice after this one, in the order the Output section shows them. */
export function nextOutput(o: NetworkSpec["output"]): NetworkSpec["output"] {
  const all = NETWORK.output.options.map((x) => x.value);
  return all[(all.indexOf(o) + 1) % all.length];
}

/** A layer's units after dragging its bar `dy` pixels (up is negative): every 40 px doubles or
 * halves them, every 160 with Shift, within what a layer may have. */
export function dragUnits(start: number, dy: number, fine: boolean): number {
  return Math.min(MAX_WIDTH, Math.max(MIN_WIDTH, Math.round(start * 2 ** (-dy / (fine ? 160 : 40)))));
}

/** The widths with one more layer at the end, as wide as the last. */
export function addLayer(widths: number[]): number[] {
  return [...widths, widths.length ? widths[widths.length - 1] : NETWORK.width.default];
}

/** The Network tab's rail, top to bottom: the diagram, seed and presets first, then one section each. */
export const NETWORK_SECTIONS = ["Overview", "Inputs", "Output", "Architecture", "Weights"] as const;

/** The Network tab section that edits the diagram part with this link. */
export function sectionFor(link: string): string {
  if (link === "z") return "Inputs";
  if (link === "out") return "Output";
  if (link.startsWith("layer:") || link.startsWith("act:")) return "Architecture";
  return "Inputs";
}

/** The settings that decide what the starting weights mean: changing one starts a trained layer
 * again from its seed. Anything else (layers, widths, inputs, latent, channels) keeps its weights. */
const REROLL_PROPS = ["seed", "activation", "first_omega0", "hidden_omega0", "fourier", "fourier_scale", "fourier_mode", "init", "init_weight", "init_bias", "init_nu", "init_k", "init_groups"];

export const rerolls = (props: object) => Object.keys(props).some((k) => REROLL_PROPS.includes(k));

/** The question before a preset replaces a trained layer's network. */
export function presetQuestion(name: string, steps: number): { title: string; text: string; ok: string } {
  return { title: `Apply preset ${name}?`, text: `It replaces the network and starts its weights again from the seed, after ${steps} steps of training. Undo brings them back.`, ok: "Apply" };
}
