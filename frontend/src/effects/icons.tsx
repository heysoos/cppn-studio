// The Effects tab's line icons, drawn in the current text
// colour. Training is a dumbbell; "through" is the dumbbell with the Effects tab's fx tag on it.

const DUMBBELL = '<path d="M5 8h6"/><rect x="2.6" y="4.5" width="2.4" height="7" rx=".6"/><rect x="11" y="4.5" width="2.4" height="7" rx=".6"/><path d="M1.2 6.5v3M14.8 6.5v3"/>';
// the fx tag: an accent badge with the fx mark cut out of it (colours come from the theme, via CSS)
const FX_TAG =
  '<g transform="translate(10.2 10.4) scale(.32)"><rect class="icon-tag" x="-1" y="-1" width="18" height="16" rx="3"/><g class="icon-tag-mark" stroke-width="2"><path d="M6.5 2.5C4.5 2.5 5 5 4.7 7.5S4 12 2.5 12"/><path d="M2.8 6h4"/><path d="M9 6l5 6M14 6l-5 6"/></g></g>';

// small filled dots, for the sampling and resolution glyphs
const dots = (pts: readonly (readonly [number, number])[], r: number) => pts.map(([x, y]) => `<circle cx="${x}" cy="${y}" r="${r}" fill="currentColor" stroke="none"/>`).join("");
// an n-by-n grid of dots over the box: finer as n grows
const dotGrid = (n: number) => {
  const at = Array.from({ length: n }, (_, i) => +(1.5 + (13 * (i + 0.5)) / n).toFixed(2));
  return dots(at.flatMap((y) => at.map((x) => [x, y] as const)), +(Math.min(1.5, 3.2 / n)).toFixed(2));
};
const FRAME = '<rect x="1.5" y="1.5" width="13" height="13" rx="1.5" opacity=".45"/>';

const PATHS = {
  network: '<circle cx="3" cy="4" r="1.6"/><circle cx="3" cy="12" r="1.6"/><circle cx="13" cy="8" r="1.6"/><path d="M4.5 4.6l7 2.8M4.5 11.4l7-2.8"/>',
  train: DUMBBELL,
  untrained: `<g opacity=".6">${DUMBBELL}</g><path d="M2.5 13.5l11-11"/>`,
  layer: '<path d="M8 2l6 3-6 3-6-3z"/><path d="M2 8.5l6 3 6-3"/>',
  fx: '<path d="M6 3.5C4 3.5 4.5 6 4.2 8.5S3.5 13 2 13"/><path d="M2.5 7h4"/><path d="M8.5 7l5 6M13.5 7l-5 6"/>',
  through: DUMBBELL + FX_TAG,
  apply: '<rect x="3.5" y="9" width="9" height="4" rx="1"/><path d="M6 9V6.5a2 2 0 1 1 4 0V9"/><path d="M2 15h12"/>',
  plus: '<path d="M8 3v10M3 8h10"/>',
  eye: '<path d="M1 8s2.5-5 7-5 7 5 7 5-2.5 5-7 5-7-5-7-5z"/><circle cx="8" cy="8" r="2" fill="currentColor"/>',
  eyeoff: '<path d="M1 8s2.5-5 7-5 7 5 7 5-2.5 5-7 5-7-5-7-5z" opacity=".6"/><path d="M2.5 13.5l11-11"/>',
  dup: '<rect x="5" y="5" width="8" height="8" rx="1.2"/><path d="M3 10.5V4a1 1 0 0 1 1-1h6.5"/>',
  del: '<path d="M3 4.5h10M6.5 4.5V3h3v1.5M4.5 4.5l.7 8.5h5.6l.7-8.5"/>',
  eyedropper: '<path d="M10.5 2.5a1.8 1.8 0 0 1 2.6 2.6l-1.6 1.6.8.8-1.1 1.1-3.8-3.8 1.1-1.1.8.8z"/><path d="M8.3 5.9 3.6 10.6 3 13l2.4-.6 4.7-4.7"/>',
  flask: '<path d="M6 2h4M7 2v4L3 12.6c-.4.7.1 1.4.9 1.4h8.2c.8 0 1.3-.7.9-1.4L9 6V2"/><path d="M4.6 10h6.8"/>',
  angle: '<path d="M3 13h10"/><path d="M3 13l8-7"/><path d="M8 13a5 5 0 0 0-1.4-3.5"/>',
  radius: '<circle cx="8" cy="8" r="6"/><path d="M8 8h6"/><circle cx="8" cy="8" r=".9" fill="currentColor"/>',
  centre: '<rect x="2" y="2" width="12" height="12" rx="1.5"/><path d="M8 5.5v5M5.5 8h5"/>',
  // the icon on a setting's row, by its kind or (Param.icon in the engine's spec) by what it does
  swatch: '<rect x="2.5" y="2.5" width="11" height="11" rx="2"/><rect x="5.5" y="5.5" width="5" height="5" rx="1" fill="currentColor"/>',
  choice: '<circle cx="4" cy="5" r="1.6"/><circle cx="4" cy="11" r="1.6" fill="currentColor"/><path d="M8 5h6M8 11h6"/>',
  flag: '<rect x="1.5" y="4.5" width="13" height="7" rx="3.5"/><circle cx="11" cy="8" r="2" fill="currentColor"/>',
  amount: '<path d="M2 12.5L14 4v8.5z"/>',
  soft: '<circle cx="8" cy="8" r="2.4" fill="currentColor"/><circle cx="8" cy="8" r="5.8" stroke-dasharray="1.4 1.8"/>',
  levels: '<path d="M2 13.5h12"/><path d="M4 13.5v-3M6.7 13.5V5M9.3 13.5V7.5M12 13.5v-5"/>',
  opacity: '<circle cx="8" cy="8" r="5.8"/><path d="M8 2.2a5.8 5.8 0 0 1 0 11.6z" fill="currentColor" opacity=".45"/>',
  threshold: '<path d="M2 12.5h6v-9h6"/>',
  shift: '<circle cx="3.5" cy="8" r="1.6"/><path d="M6.5 8H14M11 5l3 3-3 3"/>',
  contrast: '<circle cx="8" cy="8" r="5.8"/><path d="M8 2.2a5.8 5.8 0 0 1 0 11.6z" fill="currentColor"/>',
  brightness: '<circle cx="8" cy="8" r="2.6"/><path d="M8 1.5v2M8 12.5v2M1.5 8h2M12.5 8h2M3.4 3.4l1.4 1.4M11.2 11.2l1.4 1.4M3.4 12.6l1.4-1.4M11.2 4.8l1.4-1.4"/>',
  wave: '<path d="M1.5 8c1.6-4.5 3.4-4.5 4.4 0s2.9 4.5 4.3 0 2.8-4.5 4.3 0"/>',
  grid: '<rect x="2" y="2" width="12" height="12" rx="1"/><path d="M2 8h12M8 2v12"/>',
  width: '<path d="M2 4v8M14 4v8M2 8h12M4.5 5.5 2 8l2.5 2.5M11.5 5.5 14 8l-2.5 2.5"/>',
  height: '<path d="M4 2h8M4 14h8M8 2v12M5.5 4.5 8 2l2.5 2.5M5.5 11.5 8 14l2.5-2.5"/>',
  wedges: '<circle cx="8" cy="8" r="6"/><path d="M8 2v12M2.8 5l10.4 6M2.8 11l10.4-6"/>',
  arrow: '<path d="M3 8h10M10 5l3 3-3 3"/>',
  hand: '<path d="M5.5 8V3.5a1 1 0 0 1 2 0V7"/><path d="M7.5 7V2.8a1 1 0 0 1 2 0V7"/><path d="M9.5 7V3.6a1 1 0 0 1 2 0V9c0 3-1.5 5-4 5S4 13 3 11l-1-2a1 1 0 0 1 1.7-1L5.5 10"/>',
  keep: '<circle cx="8" cy="8" r="6"/><path d="M5 8h6"/>',
  swirl: '<path d="M8 8a1.4 1.4 0 0 1 1.4 1.4A2.8 2.8 0 0 1 6.6 12.2 4.2 4.2 0 0 1 2.4 8 5.6 5.6 0 0 1 8 2.4 7 7 0 0 1 15 9.4"/>',
  turn: '<path d="M13 2v4a2 2 0 0 1-2 2H3"/><path d="M5.5 5.5L3 8l2.5 2.5"/>',
  pin: '<path d="M6 2h4l-.6 4 2.6 2.5H4L6.6 6z"/><path d="M8 8.5V14"/>',
  all: '<rect x="2" y="2" width="5" height="5" rx="1"/><rect x="9" y="2" width="5" height="5" rx="1"/><rect x="2" y="9" width="5" height="5" rx="1"/><path d="M11.5 9v5M9 11.5h5"/>',
  search: '<circle cx="7" cy="7" r="4.5"/><path d="M10.3 10.3l3.7 3.7"/>',
  // a layer's place, turn and size: the canvas tools' own shapes
  posX: '<path d="M1.5 8h13M1.5 8l2.5-2.5M1.5 8l2.5 2.5M14.5 8L12 5.5M14.5 8L12 10.5"/>',
  posY: '<path d="M8 1.5v13M8 1.5L5.5 4M8 1.5L10.5 4M8 14.5L5.5 12M8 14.5l2.5-2.5"/>',
  rotate: '<path d="M13.5 8a5.5 5.5 0 1 1-1.8-4.1M13.5 2v3h-3"/>',
  scale: '<path d="M2.5 13.5v-4M2.5 13.5h4M2.5 13.5l11-11M13.5 2.5v4M13.5 2.5h-4"/>',
  layerSrc: '<rect x="2.5" y="2.5" width="11" height="11" rx="1.5"/><circle cx="6" cy="6.5" r="1.2"/><path d="M3 12l3.5-3.5 2.5 2.5 1.8-1.8L13 11.5"/>',
  // the Train tab's rows: learning, warmup and sampling
  stepSize: '<path d="M1.5 13.5h13" opacity=".45"/><circle cx="3.2" cy="10.6" r="1.3" fill="currentColor"/><path d="M4.4 9C6 4.4 10.4 4 12.4 9.6"/><path d="M10.3 8.9l2.1.9.6-2.2"/>',
  decay: '<path d="M2.5 2.5C3.6 8.6 6.6 11 13.5 11"/><path d="M2.5 13.5h11" opacity=".5"/>',
  every: '<path d="M2.5 4.5v7M13.5 4.5v7M2.5 8h11M5 5.5 2.5 8 5 10.5M11 5.5l2.5 2.5-2.5 2.5"/>',
  stop: '<path d="M1.5 13.5h8" opacity=".5"/><path d="M10.5 14V2.5"/><path d="M10.5 3h4l-1.2 2 1.2 2h-4" fill="currentColor"/>',
  warmup: '<path d="M1.5 12.5h2.5L9 4.5h5.5"/><path d="M1.5 14.5h13" opacity=".35"/>',
  steps: '<path d="M2 3.5h3v3h3v3h3v3h3"/>',
  cosine: '<path d="M2 3.5C6.5 3.5 9.5 12.5 14 12.5"/>',
  lrEnd: '<path d="M2 3C6 3 8 11.5 11.5 11.5"/><circle cx="13" cy="11.5" r="1.4" fill="currentColor"/>',
  clip: '<path d="M2 13.5 5.5 6h5l3.5 7.5"/><path d="M1.5 6h13" opacity=".5"/><path d="M5.5 6 8 2l2.5 4" stroke-dasharray="1.2 1.6" opacity=".6"/>',
  smooth: '<path d="M1.5 11.5l2-3 2 3.5 2-4 2 3.5 2-3 3 2" opacity=".4"/><path d="M1.5 8C5.5 5.8 10 8 14.5 5.8"/>',
  momentum: '<circle cx="11" cy="8" r="3.2"/><path d="M1.5 5.2h4.3M2.8 8h3M1.5 10.8h4.3" opacity=".6"/>',
  temperature: '<path d="M6.3 9.4V3.6a1.7 1.7 0 0 1 3.4 0v5.8a3 3 0 1 1-3.4 0z"/><path d="M8 6v5"/><circle cx="8" cy="11.8" r="1.1" fill="currentColor"/>',
  hold: '<path d="M2 3.5h12M2 12.5h12" opacity=".45"/><path d="M2 8c2-3 3.5-3 5 0s3.5 3 7 0"/>',
  firstLayer: `${dots([[3.5, 3.5], [3.5, 8], [3.5, 12.5]], 1.5)}<path d="M5 3.8l6.6 2M5 8l6.6-2M5 8l6.6 2M5 12.2l6.6-2" opacity=".45"/><circle cx="13" cy="5.8" r="1.3" opacity=".45"/><circle cx="13" cy="10.2" r="1.3" opacity=".45"/>`,
  chirp: '<path d="M1.5 8C2.7 2.5 4.6 2.5 5.6 8S8.2 12.4 9 8s1.6-3.4 2.2 0 1.2 2.6 1.6 0 .8-1.4 1.2 0"/>',
  patches: '<rect x="2" y="2.5" width="5.5" height="5.5" rx="1"/><rect x="9.5" y="5" width="4" height="4" rx=".8"/><rect x="4" y="10.5" width="3.5" height="3.5" rx=".7"/>',
  patchSmall: `${FRAME}<rect x="4" y="8" width="4" height="4" rx=".7"/>`,
  patchLarge: `${FRAME}<rect x="3.8" y="3.8" width="8.4" height="8.4" rx="1"/>`,
  emphasis: `<path d="M1.5 12.5h6V3.5h7" opacity=".45"/>${dots([[5.8, 5.4], [9.4, 5.6], [5.6, 9], [9.2, 8.8], [9.6, 12], [12.6, 11.6], [2.8, 6.4]], 0.9)}`,
  points: dots([[3, 4], [8.5, 2.6], [13, 5], [5.6, 8.2], [11, 9], [2.8, 12.6], [8, 13], [13.2, 12.8]], 1),
  latentNoise: '<path d="M1.5 13.5h13" opacity=".45"/><circle cx="8" cy="7.5" r="2.2"/><path d="M3.8 4.6a4.4 4.4 0 0 0 0 5.8M12.2 4.6a4.4 4.4 0 0 1 0 5.8"/>',
  positionNoise: '<rect x="2" y="6.5" width="6" height="6" rx="1" stroke-dasharray="1.3 1.5" opacity=".6"/><rect x="7.5" y="3" width="6" height="6" rx="1"/><path d="M5 9.5 10.5 6" opacity=".6"/>',
  mask: '<rect x="2" y="3" width="12" height="10" rx="1.5"/><circle cx="8" cy="8" r="2.6"/>',
  refresh: '<path d="M13 6.5A5.2 5.2 0 0 0 3.4 5M3 9.5a5.2 5.2 0 0 0 9.6 1.5"/><path d="M3.2 2.5v2.8H6M12.8 13.5v-2.8H10"/>',
  loop: '<path d="M5 4.5h6a3.5 3.5 0 0 1 0 7H5a3.5 3.5 0 0 1 0-7"/><path d="M8.6 2.4 10.8 4.5 8.6 6.6"/>',
  link: '<path d="M7 9a2.6 2.6 0 0 0 3.7 0l2.4-2.4a2.6 2.6 0 0 0-3.7-3.7L8.6 3.7"/><path d="M9 7a2.6 2.6 0 0 0-3.7 0L2.9 9.4a2.6 2.6 0 0 0 3.7 3.7l.8-.8"/>',
  // where a training step looks: the whole canvas, the target's area, scattered points, patches
  sGrid: `${FRAME}${dots([4.5, 8, 11.5].flatMap((y) => [4.5, 8, 11.5].map((x) => [x, y] as const)), 0.95)}`,
  sArea: `${FRAME}<rect x="4.5" y="4.5" width="7" height="7" rx="1"/>${dots([[6.8, 6.8], [9.2, 6.8], [6.8, 9.2], [9.2, 9.2]], 0.8)}`,
  sScatter: `${FRAME}${dots([[4.5, 4.8], [9.6, 4], [11.8, 8.4], [6.6, 8.6], [4.2, 11.8], [9.4, 11.8]], 0.95)}`,
  sPatches: `${FRAME}<rect x="3.5" y="3.5" width="4.5" height="4.5" rx=".8"/><rect x="8.5" y="8.5" width="4" height="4" rx=".8"/>`,
  // training resolutions: a grid that gets finer
  res64: dotGrid(2),
  res128: dotGrid(3),
  res256: dotGrid(4),
  res384: dotGrid(5),
  res512: dotGrid(6),
  // brush bar sliders and the mask views
  sizeup: '<circle cx="4" cy="11.5" r="1.6" fill="currentColor"/><circle cx="10" cy="6" r="4.2"/>',
  hardness: '<circle cx="8" cy="8" r="5.5"/><circle cx="8" cy="8" r="3.2" fill="currentColor" stroke="none"/>',
  flow: '<path d="M8 2.2c2.6 3.4 4 5.4 4 7.3a4 4 0 0 1-8 0c0-1.900 1.400-3.900 4-7.300z"/><path d="M6.300 10a1.900 1.900 0 0 0 1.500 1.600" opacity=".7"/>',
  viewoverlay: '<rect x="2" y="2" width="12" height="12" rx="1.500"/><path d="M2 8h12v4.5a1.500 1.500 0 0 1-1.500 1.500h-9A1.500 1.500 0 0 1 2 12.500z" fill="currentColor" opacity=".45" stroke="none"/>',
  viewresult: '<rect x="2" y="2" width="12" height="12" rx="1.500"/><circle cx="8" cy="8" r="3" fill="currentColor" opacity=".45"/>',
  viewmask: '<rect x="2" y="2" width="12" height="12" rx="1.500"/><path d="M8 2h4.5A1.500 1.500 0 0 1 14 3.5v9a1.500 1.500 0 0 1-1.500 1.500H8z" fill="currentColor" stroke="none"/>',
  both: '<rect x="2" y="2" width="8" height="8" rx="1.200"/><rect x="6" y="6" width="8" height="8" rx="1.200"/>',
  // a mask from nothing
  none: '<circle cx="8" cy="8" r="5.5"/><path d="M4.2 11.8l7.6-7.6"/>',
} as const;

export type IconName = keyof typeof PATHS;

export function Icon({ name, size = 14 }: { name: IconName; size?: number }) {
  return (
    <svg
      className="ui-icon"
      width={size}
      height={size}
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.4"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      dangerouslySetInnerHTML={{ __html: PATHS[name] }}
    />
  );
}

/** An effect's own icon, from the SVG text the engine sends with its catalogue entry. */
export function EffectIcon({ svg }: { svg: string }) {
  return <span className="effect-icon" aria-hidden="true" dangerouslySetInnerHTML={{ __html: svg }} />;
}

/** Whether a name (from the engine's spec) is one of these icons. */
export function isIconName(name: unknown): name is IconName {
  return typeof name === "string" && Object.prototype.hasOwnProperty.call(PATHS, name);
}
