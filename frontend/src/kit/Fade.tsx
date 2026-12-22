import { fadeAt, fadeSpan } from "./fadeMath";
import { helpAttrs } from "./help";
import { usePicture } from "./keepAsking";
import { useWidth } from "./useWidth";

/** A picture from the engine over the transparency checks. While a new one is on its way the last
 * one stays, so dragging a slider never blanks it. */
export function CheckedPicture({ src, aspect, width, help, link }: { src: string | null; aspect: number; width: number; help: string; link?: string }) {
  const { url, failed } = usePicture(src);
  return (
    <div className="kit-checked" style={{ width, height: Math.round(width / aspect) }} {...helpAttrs("Preview", help)} data-link={link}>
      {url && <img src={url} alt="" />}
      {(failed || !src) && <span className="kit-checked-empty">No picture yet</span>}
    </div>
  );
}

const H = 66;
const TOP = 8;
const BASE = 40;
const MARK = 46; // the feather bracket, under the plot
const TEXT = 62; // labels sit on their own line under the bracket, never on a line
const CHAR = 5.6; // width of one 10px label character, for keeping labels apart

/** The fade across the target's outline: how opaque the layer is asked to be, from inside the
 * target (left) out into the empty canvas (right). The bracket is the feather, the tick the edge.
 * Drawn in real pixels at the panel's width, so its text stays 10px and clear of the lines. */
export function FadeProfile({ feather, edge }: { feather: number; edge: number }) {
  const [ref, W] = useWidth<SVGSVGElement>();
  const [lo, hi] = fadeSpan(feather, edge);
  const x = (d: number) => ((d - lo) / (hi - lo)) * W;
  const y = (a: number) => BASE - a * (BASE - TOP);
  const steps = 64;
  let line = "";
  for (let i = 0; i <= steps; i++) {
    const d = lo + ((hi - lo) * i) / steps;
    line += `${i ? "L" : "M"}${x(d).toFixed(1)},${y(fadeAt(d, feather, edge)).toFixed(1)}`;
  }
  const pct = (v: number) => `${Math.round(v * 100)}%`;
  const target = "◂ target";
  const targetRight = target.length * CHAR + 2;
  const label = `feather ${pct(feather)}`;
  const half = (label.length * CHAR) / 2;
  const mid = Math.min(W - half - 1, Math.max(targetRight + 8 + half, (x(edge) + x(edge + feather)) / 2));
  return (
    <svg ref={ref} className="kit-fade" width="100%" height={H} viewBox={`0 0 ${W} ${H}`} {...helpAttrs("The fade", "How opaque the layer is trained to be, from inside the target (left) to the empty canvas (right).")}>
      <rect className="kit-fade-target" x={0} y={TOP} width={x(0)} height={BASE - TOP} />
      <path className="kit-fade-area" d={`${line}L${W},${BASE}L0,${BASE}Z`} />
      <path className="kit-fade-line" d={line} />
      <line className="kit-fade-outline" x1={x(0)} x2={x(0)} y1={TOP - 4} y2={BASE} />
      <text className="kit-fade-label" x={2} y={TEXT}>
        {target}
      </text>
      <g data-link="fade:feather" {...helpAttrs("Feather", `The fade is ${pct(feather)} of the canvas height wide.`)}>
        <path className="kit-fade-mark" d={`M${x(edge)},${MARK - 4}v4H${x(edge + feather)}v-4`} />
        <text className="kit-fade-label" x={mid} y={TEXT} textAnchor="middle">
          {label}
        </text>
      </g>
      <g data-link="fade:edge" {...helpAttrs("Shift edge", edge === 0 ? "The fade starts at the target's outline." : `The fade starts ${pct(Math.abs(edge))} of the canvas height ${edge > 0 ? "outside" : "inside"} the outline.`)}>
        <line className="kit-fade-mark" x1={x(edge)} x2={x(edge)} y1={TOP} y2={MARK} />
        <circle className="kit-fade-dot" cx={x(edge)} cy={TOP} r={3} />
      </g>
    </svg>
  );
}
