// Image inputs: a picture fed to a CPPN, from an imported image or another layer as it looks,
// read as grey (one network input), RGB (three) or RGBA (four).
import type { ImageChannels, ImageInput, Layer } from "../protocol";
import { groupsAround } from "./tree";

export const CHANNEL_WIDTH: Record<ImageChannels, number> = { grey: 1, rgb: 3, rgba: 4 };

const channelsOf = (input: ImageInput): ImageChannels => input.channels ?? "grey";

/** How many values the network is fed per pixel: formulas, then every image input's channels. */
export function inputColumns(net: { inputs: string[]; image_inputs: ImageInput[] }): number {
  return net.inputs.length + net.image_inputs.reduce((n, i) => n + CHANNEL_WIDTH[channelsOf(i)], 0);
}

/** What an image input can be made from: its image, another image, or any layer but `self`. */
export function imageSourceOptions(self: string, layers: Layer[], input: ImageInput): { value: string; label: string }[] {
  const from = input.layer;
  const around = groupsAround(layers, self); // a layer cannot read a group it is in
  return [
    ...(from ? [] : [{ value: "image", label: "Image" }]),
    { value: "pick", label: from ? "An image…" : "Another image…" },
    ...layers
      .filter((l) => l.id !== self && !around.includes(l.id))
      .map((l) => ({ value: l.id, label: l.name }))
      .reverse(),
    ...(from && !layers.some((l) => l.id === from) ? [{ value: from, label: "A layer that is gone" }] : []),
  ];
}

/** The diagram's pills for image inputs: one per channel the network is fed. */
export function imagePills(inputs: ImageInput[]): { index: number; tag: string }[] {
  return inputs.flatMap((input, index) => {
    const c = channelsOf(input);
    return c === "grey" ? [{ index, tag: "" }] : [..."RGBA".slice(0, CHANNEL_WIDTH[c])].map((tag) => ({ index, tag }));
  });
}
