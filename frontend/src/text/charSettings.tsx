// The dense type settings, labelled with small icons as Photoshop's Character panel does: the
// name and help show in the help bar on hover.
import type { ReactNode } from "react";
import { AllCapsIcon, BaselineIcon, HScaleIcon, KerningIcon, LeadingIcon, StrokeWidthIcon, TrackingIcon, TypeSizeIcon, VScaleIcon } from "../components/icons";

type Key = "size" | "leading" | "tracking" | "hscale" | "vscale" | "baseline" | "kerning" | "caps" | "stroke_width";

export const CHAR_SETTINGS: Record<Key, { label: string; help: string; icon: ReactNode }> = {
  size: { label: "Size", help: "Type size in points, at the canvas's dpi.", icon: <TypeSizeIcon /> },
  leading: { label: "Leading", help: "Space from one baseline to the next. Auto is 120% of the size.", icon: <LeadingIcon /> },
  tracking: { label: "Tracking", help: "Space added between all letters, in thousandths of an em.", icon: <TrackingIcon /> },
  kerning: { label: "Kerning", help: "Spaces letter pairs as the font says (AV, To…): Metrics, or Off.", icon: <KerningIcon /> },
  vscale: { label: "V scale", help: "Stretches the letters up and down.", icon: <VScaleIcon /> },
  hscale: { label: "H scale", help: "Stretches the letters across.", icon: <HScaleIcon /> },
  baseline: { label: "Baseline shift", help: "Raises (or with a negative value, lowers) the letters off their line.", icon: <BaselineIcon /> },
  stroke_width: { label: "Stroke", help: "Outline width in canvas pixels; 0 draws none.", icon: <StrokeWidthIcon /> },
  caps: { label: "All caps", help: "Shows the text in capitals; what you typed is kept.", icon: <AllCapsIcon /> },
};

/** The Character grid, two settings to a row. */
export const CHAR_ROWS: Exclude<Key, "caps">[][] = [
  ["size", "leading"],
  ["tracking", "kerning"],
  ["vscale", "hscale"],
  ["baseline", "stroke_width"],
];
