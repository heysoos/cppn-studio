// Small pieces of the palette window and the Output section that are worth testing on their own.
import type { Doc, NetworkSpec } from "../protocol";

export type Channel = { letter: string; fill: string };

const LAB: Channel[] = [
  { letter: "L", fill: "var(--c-ink-dim)" },
  { letter: "a", fill: "var(--c-series-4)" },
  { letter: "b", fill: "var(--c-series-2)" },
];

const COLOUR: Record<NetworkSpec["output"], Channel[]> = {
  rgb: [
    { letter: "R", fill: "var(--c-chan-r)" },
    { letter: "G", fill: "var(--c-chan-g)" },
    { letter: "B", fill: "var(--c-chan-b)" },
  ],
  hsv: [
    { letter: "H", fill: "var(--c-series-5)" },
    { letter: "S", fill: "var(--c-series-4)" },
    { letter: "V", fill: "var(--c-ink-dim)" },
  ],
  oklab: LAB,
  evenlab: LAB,
  mono: [{ letter: "t", fill: "var(--c-ink-faint)" }],
};

/** The network's outputs for a colour model, alpha last. */
export function outputChannels(output: NetworkSpec["output"], alpha: boolean): Channel[] {
  return alpha ? [...COLOUR[output], { letter: "α", fill: "var(--checker)" }] : COLOUR[output];
}

/** Changing the colour model rebuilds the network only when its number of outputs changes: to or from Palette. */
export const outputRestarts = (from: NetworkSpec["output"], to: NetworkSpec["output"]) => (from === "mono") !== (to === "mono");

/** The hue under a point on the wheel, in degrees: 0 to the right of the centre, going clockwise on screen. */
export function wheelHue(x: number, y: number, cx: number, cy: number): number {
  const a = (Math.atan2(y - cy, x - cx) * 180) / Math.PI;
  return (a + 360) % 360;
}

/** Pictures to pick colours from: this layer's training targets first, then every image layer; each once. */
export function imageSources(doc: Doc, layerId: string): { asset: string; label: string }[] {
  const out: { asset: string; label: string }[] = [];
  const add = (asset: string | null | undefined, label: string) => {
    if (asset && !out.some((s) => s.asset === asset)) out.push({ asset, label });
  };
  const me = doc.layers.find((l) => l.id === layerId);
  if (me && me.kind === "cppn") for (const o of me.train?.objectives ?? []) if (o.source === "image") add(o.asset, "Target");
  for (const l of doc.layers) if (l.kind === "image" || l.kind === "pixels") add(l.asset, l.name);
  return out;
}
