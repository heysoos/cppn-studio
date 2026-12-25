// Line icons drawn in the current text colour.
import type { ReactNode } from "react";
import { Icon as PathIcon } from "../effects/icons";
import { EYEDROPPER_SHAPE, MOVE_SHAPE } from "../cursors";

function Icon({ children, size = 16 }: { children: ReactNode; size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {children}
    </svg>
  );
}

export const MoveIcon = () => (
  <Icon>
    <path d={MOVE_SHAPE} />
  </Icon>
);
export const EyedropperIcon = () => (
  <Icon>
    <path d={EYEDROPPER_SHAPE} />
  </Icon>
);
export const HandIcon = () => (
  <Icon>
    <path d="M5.5 8V3.2a1 1 0 0 1 2 0V7m0-4.5a1 1 0 0 1 2 0V7m0-3.3a1 1 0 0 1 2 0V8m0-2.3a1 1 0 0 1 2 0V10a4.5 4.5 0 0 1-4.5 4.5c-2 0-3-.8-4-2.3L3 9.5a1 1 0 0 1 1.7-1L5.5 9.6" />
  </Icon>
);
// Eye, Plus, Copy and Trash are drawn from the Effects icons, so every caller shows the same picture.
export const EyeIcon = ({ off }: { off?: boolean }) => <PathIcon name={off ? "eyeoff" : "eye"} size={16} />;
export const PlusIcon = () => <PathIcon name="plus" size={16} />;
export const ImageIcon = () => (
  <Icon>
    <rect x="2" y="3" width="12" height="10" rx="1" />
    <path d="m2.500 11 3-3 2.500 2.500 2-2 3.5 3.5" />
    <circle cx="10.500" cy="6" r="0.900" />
  </Icon>
);
export const StopIcon = () => (
  <Icon>
    <rect x="4" y="4" width="8" height="8" rx="1" fill="currentColor" />
  </Icon>
);
export const CopyIcon = () => <PathIcon name="dup" size={16} />;
export const TrashIcon = () => <PathIcon name="del" size={16} />;
export const UndoIcon = () => (
  <Icon>
    <path d="M5.500 3 2.500 6l3 3M2.500 6h7a4 4 0 0 1 0 8h-3" />
  </Icon>
);
export const RedoIcon = () => (
  <Icon>
    <path d="M10.500 3l3 3-3 3M13.5 6h-7a4 4 0 0 0 0 8h3" />
  </Icon>
);
/** One picture's quality driving another's: two pictures and an arrow. */
export const MapIcon = () => (
  <Icon>
    <rect x="1.500" y="4.5" width="5" height="7" rx="1" />
    <rect x="9.500" y="4.5" width="5" height="7" rx="1" />
    <path d="M4 8h7.500M9.800 6.300 11.500 8 9.800 9.700" />
  </Icon>
);
/** Every value to zero: a dot at the centre of a ring. */
export const ZeroIcon = () => (
  <Icon>
    <circle cx="8" cy="8" r="5.500" />
    <circle cx="8" cy="8" r="1" />
  </Icon>
);
/** Learning rates set by hand: a gauge's needle. */
export const RateIcon = () => (
  <Icon>
    <path d="M2.5 11.5a5.5 5.5 0 0 1 11 0" />
    <path d="M8 11.5 11 6.5" />
    <circle cx="8" cy="11.5" r="1" />
  </Icon>
);
/** Back to the values it trained with: a hooked arrow onto a dashed ring. */
export const SnapBackIcon = () => (
  <Icon>
    <circle cx="10" cy="9.500" r="3.5" strokeDasharray="1.600 1.400" />
    <path d="M4.5 3 2 5.500 4.5 8M2 5.500h5a3 3 0 0 1 3 3" />
  </Icon>
);
export const DiceIcon = () => (
  <Icon>
    <rect x="2.500" y="2.500" width="11" height="11" rx="2" />
    <circle cx="5.700" cy="5.700" r="0.600" />
    <circle cx="10.300" cy="10.300" r="0.600" />
    <circle cx="8" cy="8" r="0.600" />
    <circle cx="10.300" cy="5.700" r="0.600" />
    <circle cx="5.700" cy="10.300" r="0.600" />
  </Icon>
);
export const LockIcon = ({ open }: { open?: boolean }) => (
  <Icon>
    <rect x="3.5" y="7.500" width="9" height="6" rx="1" />
    <path d={open ? "M5.500 7.500V5a2.500 2.500 0 0 1 4.800-1" : "M5.500 7.500V5a2.500 2.500 0 0 1 5 0v2.500"} />
  </Icon>
);
export const FitIcon = () => (
  <Icon>
    <path d="M2.500 6v-3.5H6M10 2.500h3.5V6M13.5 10v3.5H10M6 13.5H2.500V10" />
  </Icon>
);
export const TargetIcon = () => (
  <Icon>
    <circle cx="8" cy="8" r="5.5" />
    <circle cx="8" cy="8" r="2" />
    <path d="M8 1v2.500M8 12.500V15M1 8h2.500M12.500 8H15" />
  </Icon>
);
/** Go to: an arrow into a bar, for jumping to something elsewhere in the app. */
export const GoToIcon = () => (
  <Icon>
    <path d="M2 8h8.500M7.500 4.5 11 8l-3.5 3.5M13.5 3v10" />
  </Icon>
);
export const BrushIcon = () => (
  <Icon>
    <path d="M13.5 2.500 7 9l-1 2 2-1 6.500-6.500a.700.700 0 0 0-1-1Z" />
    <path d="M5.500 10.500c-1.500 0-2.500 1-2.500 2.500 0 .500-.500 1-1 1 2.500.500 4.5-.500 4.5-2.500" />
  </Icon>
);
export const EraserIcon = () => (
  <Icon>
    <path d="M9.500 2.500 13.5 6.500 7 13H4.5L2.500 11Z" />
    <path d="M6 6l4 4M7 13h6.500" />
  </Icon>
);
/** The marquee: a dashed rectangle. */
export const MarqueeIcon = () => (
  <Icon>
    <path d="M2.500 4.5v-2h2M7 2.500h2M11.500 2.500h2v2M13.5 7v2M13.5 11.500v2h-2M9 13.5H7M4.5 13.5h-2v-2M2.500 9V7" />
  </Icon>
);
/** Fill: a tipped bucket pouring. */
export const BucketIcon = () => (
  <Icon>
    <path d="M7.500 2 2.500 7l4.5 4.5 5-5Z" />
    <path d="M2.500 7h10M13.5 9.500c-.800 1.200-1.200 2-1.200 2.600a1.200 1.200 0 0 0 2.400 0c0-.600-.400-1.400-1.200-2.600Z" />
  </Icon>
);
export const MaskIcon = () => (
  <Icon>
    <rect x="2" y="3" width="12" height="10" rx="1.500" />
    <circle cx="8" cy="8" r="2.600" />
  </Icon>
);
/** Apply mask: the mask baked into the layer, a filled hole. */
export const ApplyMaskIcon = () => (
  <Icon>
    <rect x="2" y="3" width="12" height="10" rx="1.500" />
    <circle cx="8" cy="8" r="2.600" fill="currentColor" />
  </Icon>
);
/** Delete mask: the mask struck through. */
export const DeleteMaskIcon = () => (
  <Icon>
    <rect x="2" y="3" width="12" height="10" rx="1.500" />
    <circle cx="8" cy="8" r="2.600" />
    <path d="M2.500 14.5 13.5 1.500" />
  </Icon>
);
/** Merge: layers pressed into the solid one under them. */
export const MergeIcon = () => (
  <Icon>
    <path d="M2.500 3h11M2.500 6h11" />
    <path d="M8 7.500v3M6.300 9 8 10.700 9.700 9" />
    <rect x="2.500" y="12" width="11" height="2" rx="0.600" fill="currentColor" />
  </Icon>
);
/** Merge visible: all the layers over one solid one. */
export const MergeVisibleIcon = () => (
  <Icon>
    <path d="M2.500 2.500h11M2.500 5h11M2.500 7.500h11" />
    <rect x="2.500" y="11" width="11" height="3" rx="0.600" fill="currentColor" />
  </Icon>
);
/** Stamp visible: a rubber stamp. */
export const StampIcon = () => (
  <Icon>
    <path d="M6 8.500 6.500 6a2 2 0 1 1 3 0l0.500 2.500" />
    <path d="M3 11.500v-1.500a1.500 1.500 0 0 1 1.500-1.500h7a1.500 1.500 0 0 1 1.500 1.500v1.500Z" />
    <path d="M3 14h10" />
  </Icon>
);
/** Quick mask: a dashed frame with a filled dot, as Photoshop's. */
export const QuickMaskIcon = () => (
  <Icon>
    <rect x="2" y="3" width="12" height="10" rx="1.5" strokeDasharray="2.2 1.8" />
    <circle cx="8" cy="8" r="2.8" fill="currentColor" stroke="none" />
  </Icon>
);
export const MinusIcon = () => (
  <Icon>
    <path d="M3 8h10" />
  </Icon>
);
export const CheckIcon = () => (
  <Icon size={13}>
    <path d="M3 8.5l3.5 3.5L13 4.5" />
  </Icon>
);
/** Clip: the arrow a clipped row shows. */
export const ClipIcon = ({ size }: { size?: number }) => (
  <Icon size={size}>
    <path d="M4.5 2.500v6a2.500 2.500 0 0 0 2.500 2.500h6" />
    <path d="m10.500 8.500 2.500 2.500-2.500 2.500" />
  </Icon>
);
const FOLDER = "M2 12V4.3a.8.8 0 0 1 .8-.8h3.4l1.5 1.8h5.5a.8.8 0 0 1 .8.8V12a.8.8 0 0 1-.8.8H2.8A.8.8 0 0 1 2 12Z";
/** A group of layers. */
export const FolderIcon = ({ size }: { size?: number }) => (
  <Icon size={size}>
    <path d={FOLDER} />
  </Icon>
);
/** Ungroup: the folder going. */
export const UngroupIcon = () => (
  <Icon>
    <path d={FOLDER} strokeDasharray="2 1.8" />
  </Icon>
);
/** Folds a group's rows away; turned when they are. */
export const FoldIcon = () => (
  <Icon size={14}>
    <path d="M4.5 6.2 8 9.8l3.5-3.6" />
  </Icon>
);
export const LayerIcon = () => (
  <Icon>
    <path d="M8 2.5 14 5.5 8 8.5 2 5.5Z" />
    <path d="m2 8.5 6 3 6-3" opacity="0.5" />
  </Icon>
);
/** Before training: a turn back. */
export const OriginalIcon = () => (
  <Icon>
    <path d="M2.5 8a5.5 5.5 0 1 0 1.6-3.9M2.5 2.5v3h3" />
    <path d="M8 5v3l2 1.5" />
  </Icon>
);
/** Fading out toward the edges. */
/** Falloff: power dropping from coarse to fine detail, like 1/f. */
export const FalloffIcon = () => (
  <Icon>
    <path d="M2.5 2.5C3.5 9 7 12.5 13.5 13" />
    <path d="M2.5 13.5h11" strokeDasharray="1.5 2" />
  </Icon>
);

/** Range: an activation's S, kept between its flat ends. */
export const RangeIcon = () => (
  <Icon>
    <path d="M5 12C7.500 12 8.500 4 11 4" />
    <path d="M1.500 12H5M11 4h3.500" opacity="0.4" strokeDasharray="1.5 1.5" />
    <path d="M5 2v12M11 2v12" opacity="0.6" />
  </Icon>
);
/** Smooth: a jagged line over a gentle one. */
export const SmoothIcon = () => (
  <Icon>
    <path d="M1.500 5.500 3.500 2.500l2 3.500 2-3.500 2 3.500 2-3.500 2 3" opacity="0.45" />
    <path d="M1.500 12C4.500 7.500 6.500 9 8 10.500s3.500 3 6.500-1" />
  </Icon>
);
/** L1: few weights, the rest gone. */
export const L1Icon = () => (
  <Icon>
    <path d="M2 13.500h12" opacity="0.45" />
    <path d="M4 13.500V3M11 13.500V6" strokeWidth="2" />
    <path d="M6.500 13h.01M8.500 13h.01M13 13h.01" strokeWidth="1.6" />
  </Icon>
);
/** L2: many weights, all small. */
export const L2Icon = () => (
  <Icon>
    <path d="M2 13.500h12" opacity="0.45" />
    <path d="M3.500 13.500V9M6.500 13.500V7.500M9.500 13.500v-5M12.500 13.500V9.500" strokeWidth="2" />
  </Icon>
);
/** Whole neurons: a column of them, some gone quiet. */
export const NeuronsIcon = () => (
  <Icon>
    <circle cx="4.500" cy="5" r="2.200" fill="currentColor" />
    <circle cx="11.500" cy="5" r="2.200" strokeDasharray="1.3 1.3" opacity="0.6" />
    <circle cx="4.500" cy="11.500" r="2.200" strokeDasharray="1.3 1.3" opacity="0.6" />
    <circle cx="11.500" cy="11.500" r="2.200" fill="currentColor" />
  </Icon>
);
/** Wiring: neurons joined straight across, the long way faint. */
export const WiringIcon = () => (
  <Icon>
    <path d="M4.500 3.500h7M4.500 8h7M4.500 12.500h7" />
    <path d="M4.300 4.300l7.400 7.400" opacity="0.4" strokeDasharray="1.5 1.5" />
    <circle cx="3" cy="3.500" r="1.300" />
    <circle cx="3" cy="8" r="1.300" />
    <circle cx="3" cy="12.500" r="1.300" />
    <circle cx="13" cy="3.500" r="1.300" />
    <circle cx="13" cy="8" r="1.300" />
    <circle cx="13" cy="12.500" r="1.300" />
  </Icon>
);

export const FadeIcon = () => (
  <Icon>
    <circle cx="8" cy="8" r="3" />
    <circle cx="8" cy="8" r="6" strokeDasharray="1.5 2" />
  </Icon>
);
/** A network's weights: three nodes on the left wired to two on the right. */
export const WeightsIcon = () => (
  <Icon>
    <circle cx="3" cy="3.5" r="1.300" />
    <circle cx="3" cy="8" r="1.300" />
    <circle cx="3" cy="12.500" r="1.300" />
    <circle cx="13" cy="5.500" r="1.300" />
    <circle cx="13" cy="10.500" r="1.300" />
    <path d="M4.300 3.700 11.700 5.300M4.300 8 11.700 5.700M4.300 8l7.400 2.300M4.300 12.300l7.400-1.600" />
  </Icon>
);
/** Back to how the seed drew it: a sprout. */
export const SeedIcon = () => (
  <Icon>
    <path d="M8 14V8.500" />
    <path d="M8 9C8 6 6 4.5 3 4.5 3 7.500 5 9 8 9z" />
    <path d="M8 7.500c0-2.600 1.800-4 4.800-4 0 2.800-1.800 4.300-4.800 4z" />
  </Icon>
);
/** Back to what a preset loaded: a framed picture. */
export const PresetIcon = () => (
  <Icon>
    <rect x="2" y="2.500" width="12" height="11" rx="1.600" />
    <path d="M2 10.500l3.400-3.400 2.600 2.600 2-2 4 4" />
    <circle cx="10.600" cy="5.600" r="1.100" />
  </Icon>
);
/** Back to where training stopped: a dumbbell. */
export const TrainedIcon = () => (
  <Icon>
    <path d="M1.500 8h13" />
    <rect x="3" y="5" width="2.200" height="6" rx="0.600" />
    <rect x="10.800" y="5" width="2.200" height="6" rx="0.600" />
    <path d="M1.500 6.500v3M14.5 6.500v3" />
  </Icon>
);
/** Close a drawer or panel. */
export const CloseIcon = () => (
  <Icon>
    <path d="M4 4l8 8M12 4l-8 8" />
  </Icon>
);

/** History: a clock going back. */
export const HistoryIcon = OriginalIcon;
/** A network: three inputs into two outputs. */
export const NetworkIcon = () => (
  <Icon>
    <circle cx="3" cy="3.5" r="1.3" />
    <circle cx="3" cy="8" r="1.3" />
    <circle cx="3" cy="12.5" r="1.3" />
    <circle cx="13" cy="5.5" r="1.3" />
    <circle cx="13" cy="10.5" r="1.3" />
    <path d="M4.3 3.7 11.7 5.3M4.3 8 11.7 5.7M4.3 8l7.4 2.3M4.3 12.3l7.4-1.6" />
  </Icon>
);
/** Opening a project: a folder. */
export const OpenIcon = () => (
  <Icon>
    <path d="M2.5 13V3.5h4l1.5 2h5.5V13Z" />
  </Icon>
);

/** Compare by style: a brush stroke across a swatch. */
export const StyleIcon = () => (
  <Icon>
    <rect x="2" y="2" width="12" height="12" rx="1.6" opacity="0.45" />
    <path d="M3 12.6c1.6.4 3-.6 4.2-2.4s2.4-3.4 3.6-4.6 2.2-2 3.2-2.4c-.4 1.4-1.2 3-2.6 4.6S8.6 11 7 12.2s-2.6 1.4-4 .4Z" fill="currentColor" strokeWidth="1" />
  </Icon>
);
/** Compare by detail: a power spectrum, strong at coarse scales and thinning toward fine ones. */
export const DetailIcon = () => (
  <Icon>
    <path d="M2 14h12" opacity="0.45" />
    <path d="M3.5 12V2.5M6.5 12V6M9.5 12V8.5M12.5 12v-2" />
  </Icon>
);
/** Compare pixel by pixel: a grid of squares. */
export const PixelsIcon = () => (
  <Icon>
    <rect x="2" y="2" width="12" height="12" rx="1" />
    <path d="M6 2v12M10 2v12M2 6h12M2 10h12" opacity="0.6" />
    <path d="M2.7 2.7h2.6v2.6H2.7zM10.7 6.7h2.6v2.6h-2.6zM6.7 10.7h2.6v2.6H6.7z" fill="currentColor" stroke="none" />
  </Icon>
);
/** A palette preset: a colour bar with its stops under it. */
export const RampIcon = () => (
  <Icon>
    <rect x="1.5" y="4" width="13" height="8" rx="1.4" />
    <g fill="currentColor" stroke="none">
      <rect x="5.5" y="4" width="3" height="8" opacity="0.3" />
      <rect x="8.5" y="4" width="3" height="8" opacity="0.6" />
      <path d="M11.5 4h1.6A1.4 1.4 0 0 1 14.5 5.4v5.2a1.4 1.4 0 0 1-1.4 1.4h-1.6Z" opacity="0.9" />
    </g>
  </Icon>
);
/** Colour harmony: a wheel with three colours picked from its rim. */
export const HarmonyIcon = () => (
  <Icon>
    <circle cx="8" cy="8" r="6" opacity="0.5" />
    <path d="M8 8V2.8M8 8l4.5 2.6M8 8l-4.5 2.6" />
    <circle cx="8" cy="2.2" r="1.1" fill="currentColor" />
    <circle cx="13.1" cy="11" r="1.1" fill="currentColor" />
    <circle cx="2.9" cy="11" r="1.1" fill="currentColor" />
  </Icon>
);
/** A cosine wave. */
export const WaveIcon = () => (
  <Icon>
    <path d="M1.5 8c1.6-4.5 3.4-4.5 4.4 0s2.9 4.5 4.3 0 2.8-4.5 4.3 0" />
  </Icon>
);
/** Loops: the end runs back into the start. */
export const LoopIcon = () => (
  <Icon>
    <path d="M5 4.5h6a3.5 3.5 0 0 1 0 7H5a3.5 3.5 0 0 1 0-7" />
    <path d="M8.6 2.4 10.8 4.5 8.6 6.6" />
  </Icon>
);
/** How far each weight moved (Δ). */
export const ChangeIcon = () => (
  <Icon>
    <path d="M8 2.5 14 13H2Z" />
  </Icon>
);
/** How training pushes each weight (∇). */
export const GradientIcon = () => (
  <Icon>
    <path d="M2 3h12L8 13.5Z" />
  </Icon>
);
/** Nothing: a struck-through circle. */
export const NoneIcon = () => (
  <Icon>
    <circle cx="8" cy="8" r="5.5" />
    <path d="M4.2 11.8l7.6-7.6" />
  </Icon>
);

// The section rail's pictures: 24-unit line drawings, sized by the rail.
function RailIcon({ children }: { children: ReactNode }) {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {children}
    </svg>
  );
}
/** Axes with a circle on them: the coordinates the network reads. */
export const RailInputsIcon = () => (
  <RailIcon>
    <path d="M12 3.5v17M3.5 12h17" opacity=".45" />
    <circle cx="12" cy="12" r="5.5" />
    <circle cx="12" cy="12" r="1.3" fill="currentColor" stroke="none" />
  </RailIcon>
);
/** A small node graph: the layers and their links. */
export const RailArchIcon = () => (
  <RailIcon>
    <path opacity=".4" d="M5 8 12 5M5 8 12 12M5 8 12 19M5 16 12 5M5 16 12 12M5 16 12 19M12 5 19 8M12 12 19 8M12 19 19 8M12 5 19 16M12 12 19 16M12 19 19 16" />
    <g fill="currentColor" stroke="none">
      {[[5, 8], [5, 16], [12, 5], [12, 12], [12, 19], [19, 8], [19, 16]].map(([x, y]) => (
        <circle key={`${x},${y}`} cx={x} cy={y} r="1.9" />
      ))}
    </g>
  </RailIcon>
);
/** A bell curve over bars: the spread of the starting weights. */
export const RailWeightsIcon = () => (
  <RailIcon>
    <g fill="currentColor" stroke="none" opacity=".35">
      {[2, 5, 10, 14, 10, 5, 2].map((h, i) => (
        <rect key={i} x={3.2 + i * 2.6} y={20 - h} width="2" height={h} rx=".6" />
      ))}
    </g>
    <path d="M2.5 19.5C7 19.5 8.5 5 12 5s5 14.5 9.5 14.5" />
  </RailIcon>
);
export const RailGoalsIcon = () => (
  <RailIcon>
    <circle cx="12" cy="12" r="8" />
    <circle cx="12" cy="12" r="4.2" />
    <circle cx="12" cy="12" r="1.2" fill="currentColor" stroke="none" />
  </RailIcon>
);
/** A dial: how fast it learns. */
export const RailLearningIcon = () => (
  <RailIcon>
    <path d="M4 17a8 8 0 0 1 16 0" />
    <path d="M6.3 11.5 7.4 12.3M12 9v1.4M17.7 11.5 16.6 12.3" opacity=".5" />
    <path d="M12 17 15.5 11.5" />
    <circle cx="12" cy="17" r="1.4" fill="currentColor" stroke="none" />
  </RailIcon>
);
/** A winding way down to a mark: how the steps are taken. */
export const RailOptimiserIcon = () => (
  <RailIcon>
    <path d="M3 5c5 0 7 2 6 5s2 4 5 3 4 1 4.5 4" />
    <circle cx="3.5" cy="5" r="1.3" fill="currentColor" stroke="none" />
    <circle cx="18.6" cy="18.6" r="2" />
  </RailIcon>
);
/** A sunrise: the warmup. */
export const RailWarmupIcon = () => (
  <RailIcon>
    <path d="M3 18h18" />
    <path d="M7 18a5 5 0 0 1 10 0" />
    <path d="M12 6.5v2.2M5.6 9.6l1.5 1.5M18.4 9.6l-1.5 1.5M3.5 14.5h1.8M18.7 14.5h1.8" opacity=".55" />
  </RailIcon>
);
/** A grid of samples with one patch. */
export const RailSamplingIcon = () => (
  <RailIcon>
    <g fill="currentColor" stroke="none" opacity=".45">
      {[5, 12, 19].flatMap((y) => [5, 12, 19].map((x) => <circle key={`${x},${y}`} cx={x} cy={y} r="1.3" />))}
    </g>
    <rect x="8.5" y="8.5" width="7" height="7" rx="1.5" />
  </RailIcon>
);
/** Opens something in a bigger window. */
export const ExpandIcon = () => (
  <Icon>
    <path d="M9.5 2.5h4v4M13.5 2.5 9 7M6.5 13.5h-4v-4M2.5 13.5 7 9" />
  </Icon>
);
/** The Type tool: a T. */
export const TypeIcon = () => (
  <Icon>
    <path d="M3 4V2.5h10V4M8 2.5v11M6 13.5h4" />
  </Icon>
);
/** Paragraph alignment: lines pushed left, centred, right, or spread to both edges. */
export const AlignIcon = ({ align }: { align: "left" | "center" | "right" | "justify" }) => {
  const rows: [number, number][] = align === "left" ? [[2.5, 13.5], [2.5, 10], [2.5, 12], [2.5, 8.5]] : align === "center" ? [[2.5, 13.5], [4.5, 11.5], [3.5, 12.5], [5.5, 10.5]] : align === "right" ? [[2.5, 13.5], [6, 13.5], [4, 13.5], [7.5, 13.5]] : [[2.5, 13.5], [2.5, 13.5], [2.5, 13.5], [2.5, 9]];
  return (
    <Icon>
      <path d={rows.map(([a, b], i) => `M${a} ${3.5 + i * 3}H${b}`).join("")} />
    </Icon>
  );
};

/** Forced type styles: bold, italic, underline, subscript, superscript. */
export const FaceStyleIcon = ({ style }: { style: "bold" | "italic" | "underline" | "sub" | "super" }) => {
  const paths = {
    bold: "M4.5 2.5v11M4.5 2.5h3.7a2.6 2.6 0 0 1 0 5.2H4.5m3.9 0a2.9 2.9 0 0 1 0 5.8H4.5",
    italic: "M6.5 2.5h5M4.5 13.5h5M9.5 2.5l-3 11",
    underline: "M4.5 2.5v5a3.5 3.5 0 0 0 7 0v-5M3 14h10",
    sub: "M1.5 3l6 7M7.5 3l-6 7M10.5 11.3a1.4 1.4 0 0 1 2.8 0c0 1-2.8 1.7-2.8 3.2h2.8",
    super: "M1.5 6l6 7M7.5 6l-6 7M10.5 2.8a1.4 1.4 0 0 1 2.8 0c0 1-2.8 1.7-2.8 3.2h2.8",
  } as const;
  return (
    <Icon>
      <path d={paths[style]} />
    </Icon>
  );
};

/** The character settings, as Photoshop's Character panel labels them. */
export const TypeSizeIcon = () => (
  <Icon>
    <path d="M6.5 3h8M10.5 3v10.5M1.5 7.5h4.5M3.75 7.5v6" />
  </Icon>
);
export const LeadingIcon = () => (
  <Icon>
    <path d="M1.5 6.5 3.5 2l2 4.5M2.2 5h2.6M1.5 14l2-4.5 2 4.5M2.2 12.5h2.6M12 2v12M10.3 3.7 12 2l1.7 1.7M10.3 12.3 12 14l1.7-1.7" />
  </Icon>
);
export const TrackingIcon = () => (
  <Icon>
    <path d="M1.5 2.5 4 9.5l2.5-7M8.5 9.5l2.5-7 2.5 7M9.4 7h3.2M2 13.5h12M3.5 12 2 13.5 3.5 15M12.5 12l1.5 1.5-1.5 1.5" />
  </Icon>
);
export const KerningIcon = () => (
  <Icon>
    <path d="M1.5 2.5 4.3 11l2.8-8.5M6 11l2.8-8.5 2.8 8.5M7 8.2h3.6M3.5 14h3M10.5 14h3" />
  </Icon>
);
export const VScaleIcon = () => (
  <Icon>
    <path d="M1.5 3h7M5 3v10.5M12.5 2v12M10.8 3.7 12.5 2l1.7 1.7M10.8 12.3l1.7 1.7 1.7-1.7" />
  </Icon>
);
export const HScaleIcon = () => (
  <Icon>
    <path d="M3.5 2h9M8 2v7.5M2 13.5h12M3.7 11.8 2 13.5l1.7 1.7M12.3 11.8l1.7 1.7-1.7 1.7" />
  </Icon>
);
export const BaselineIcon = () => (
  <Icon>
    <path d="M1.5 10 4.5 2.5l3 7.5M2.7 7.5h3.6M1.5 13.5h13M12 11V3M10.3 4.7 12 3l1.7 1.7" />
  </Icon>
);
export const StrokeWidthIcon = () => (
  <Icon>
    <circle cx="8" cy="8" r="5.8" />
    <circle cx="8" cy="8" r="2.6" />
  </Icon>
);
export const AllCapsIcon = () => (
  <Icon>
    <path d="M1.5 3.5h6M4.5 3.5v9M8.5 3.5h6M11.5 3.5v9" />
  </Icon>
);
/** Where the outline sits on the letters' edge: a band outside it, across it, or inside it. */
export const StrokePositionIcon = ({ at }: { at: "outside" | "center" | "inside" }) => {
  const band = { outside: [1.5, 5], center: [3, 7], inside: [5, 8] }[at];
  const ring = (a: number) => `M${a} ${a}H${16 - a}V${16 - a}H${a}Z`;
  return (
    <Icon>
      <path d={ring(band[0]) + ring(band[1])} fill="currentColor" fillOpacity="0.45" fillRule="evenodd" stroke="none" />
      <path d={ring(5)} />
    </Icon>
  );
};
export const ChevronIcon = ({ up }: { up?: boolean }) => (
  <Icon size={12}>
    <path d={up ? "M4 10l4-4 4 4" : "M4 6l4 4 4-4"} />
  </Icon>
);
