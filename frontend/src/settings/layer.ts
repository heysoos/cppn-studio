// The Layer tab's settings.
import type { Mask } from "../protocol";
import { amount, choice, flag } from "./spec";

/** The colour channels a curve can edit; "all" applies to every colour channel. */
export const CHANNELS = ["all", "r", "g", "b", "a"] as const;
export type Channel = (typeof CHANNELS)[number];

export const LAYER = {
  tx: amount({ label: "X", icon: "posX", help: "Position across. The canvas is 2 units tall, centred on 0. The move tool drags it on the canvas.", min: -3, max: 3, digits: 3, default: 0 }),
  ty: amount({ label: "Y", icon: "posY", help: "Position down. The canvas is 2 units tall, centred on 0.", min: -3, max: 3, digits: 3, default: 0 }),
  rotation: amount({ label: "Rotation", icon: "rotate", help: "Turns the layer about its centre. On the canvas: `Ctrl+T`, drag outside the box; `Shift` snaps to 15°.", min: -Math.PI, max: Math.PI, displayScale: 180 / Math.PI, digits: 1, suffix: "°", default: 0 }),
  scale: amount({ label: "Scale", icon: "scale", help: "Size: 100% is as made. On the canvas: `Ctrl+T`, drag a handle.", min: 0.05, max: 20, log: true, displayScale: 100, digits: 1, suffix: "%", default: 1 }),
  exposure: amount({ label: "Exposure", help: "In stops: +1 doubles the light. Same as the left orange dot on the curve.", min: -3, max: 3, suffix: " st", default: 0 }),
  contrast: amount({ label: "Contrast", help: "Steepens the curve around the middle grey. Same as the right orange dot on the curve.", min: -1, max: 1, displayScale: 100, digits: 0, default: 0 }),
  saturation: amount({ label: "Saturation", help: "−100 is grey, 0 unchanged, +100 more vivid. Same as the distance from the wheel's centre.", min: -1, max: 1, displayScale: 100, digits: 0, default: 0, strip: "var(--g-sat-strip)" }),
  hue: amount({ label: "Hue", help: "Turns every colour around the wheel. The strip shows what red becomes.", min: -180, max: 180, digits: 0, suffix: "°", default: 0, strip: "var(--g-hue-strip)" }),
  invert: flag({ label: "Invert", help: "Turns the colours over: light becomes dark.", default: false }),
  channel: choice<Channel>({
    label: "Channel",
    help: "Which curve the points and the two sliders below edit. All applies to every colour channel; A edits transparency.",
    default: "all",
    options: [
      { value: "all", label: "All", swatch: "linear-gradient(90deg, var(--c-chan-r) 0 25%, var(--c-chan-g) 25% 50%, var(--c-chan-b) 50% 75%, var(--c-chan-a) 75%)" },
      { value: "r", label: "R", swatch: "var(--c-chan-r)" },
      { value: "g", label: "G", swatch: "var(--c-chan-g)" },
      { value: "b", label: "B", swatch: "var(--c-chan-b)" },
      { value: "a", label: "A", swatch: "var(--c-chan-a)" },
    ],
  }),
  mask_channel: choice<Mask["channel"]>({
    label: "Read from",
    help: "Which part of the picture decides where the layer shows.",
    default: "alpha",
    options: [
      { value: "alpha", label: "Alpha", swatch: "var(--c-chan-a)", help: "The picture's transparency: shows where it is solid." },
      { value: "luma", label: "Light", help: "The picture's brightness: shows where it is light." },
      { value: "r", label: "R", swatch: "var(--c-chan-r)", help: "The red channel: shows where the picture is red." },
      { value: "g", label: "G", swatch: "var(--c-chan-g)", help: "The green channel: shows where the picture is green." },
      { value: "b", label: "B", swatch: "var(--c-chan-b)", help: "The blue channel: shows where the picture is blue." },
    ],
  }),
  mask_invert: flag({ label: "Invert", help: "Shows the layer where the mask is dark instead of light.", default: false, icon: "contrast" }),
  mask_linked: flag({ label: "Move with the layer", help: "Moving, turning or scaling the layer takes the mask along.", default: true, icon: "link" }),
};
