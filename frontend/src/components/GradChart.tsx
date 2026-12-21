// The Learning section's gradient histogram: how big the run's gradients are, on a log scale,
// averaged over the last few steps; before clipping rising from the middle line, after it hanging
// below. The share of the gradient each layer gets is in ∇ Gradients under the canvas.
// Always the same height: before a run it waits empty, after one it keeps the last.
import { useRef } from "react";
import { useApp } from "../state/store";
import { useWidth } from "../kit/useWidth";
import { helpAttrs } from "../kit";
import { mirrorShapes, smoothPath } from "../kit/goalChart";
import { gradWindow, powerOfTen, widen, type GradWindow } from "../kit/gradChart";

const H = 64;
const FOOT = 11; // the axis labels' strip at the bottom
const TOP = 3;

const HELP =
  "How big the gradient's values are, averaged over recent steps: before clipping above the line, after it below. Clipping scales the whole gradient down, so the lower shape sits further left.";
const HELP_UNCLIPPED = "How big the gradient's values are, averaged over recent steps. Clipping is off.";

/** `trained`: whether the layer has a run to show; after undoing its only run it has none, and the histogram waits again (redo brings it back). */
export function GradChart({ layerId, trained }: { layerId: string; trained: boolean }) {
  const kept = useApp((s) => s.gradHists[layerId] ?? null);
  const hist = trained ? kept : null;
  const [ref, w] = useWidth<HTMLDivElement>(347);
  // the axis only widens while the same run goes on, so it does not jitter; another layer or run starts over
  const axis = useRef<{ layer: string; step: number; win: GradWindow } | null>(null);
  let win: GradWindow | null = null;
  if (hist) {
    const k = axis.current;
    const same = k && k.layer === layerId && hist.step >= k.step;
    win = widen(same ? k.win : null, gradWindow(hist));
    axis.current = { layer: layerId, step: hist.step, win };
  }
  const plotH = H - FOOT;
  const mid = hist?.clip ? plotH / 2 + 1 : plotH;
  let shapes: JSX.Element | null = null;
  const ticks: JSX.Element[] = [];
  if (hist && win) {
    const cut = (v: number[]) => v.slice(win!.from, win!.to);
    const half = hist.clip ? mid - TOP : plotH - TOP;
    const { up, down } = mirrorShapes(cut(hist.before), cut(hist.after), w, mid, half);
    const close = `L${w} ${mid}L0 ${mid}Z`;
    shapes = (
      <>
        <path className="goal-chart-mirror-target" d={smoothPath(up) + close} />
        {hist.clip && <path className="goal-chart-mirror-layer" d={smoothPath(down) + close} />}
      </>
    );
    // a tick and a label at each decade; the labels thinned so they never crowd
    const decades = (win.to - win.from) / hist.perDecade;
    const every = Math.max(1, Math.ceil(decades / Math.max(1, Math.floor(w / 46))));
    for (let d = 0; d <= decades; d++) {
      const x = (d / decades) * w;
      const e = hist.lo + win.from / hist.perDecade + d;
      ticks.push(<line key={`t${d}`} className="goal-chart-mark" x1={x} x2={x} y1={0} y2={plotH} />);
      if ((d % every === 0 && (d === 0 || decades - d >= every)) || d === decades)
        ticks.push(
          <text key={`l${d}`} x={d === 0 ? 3 : d === decades ? w - 3 : x} y={H - 3} textAnchor={d === 0 ? "start" : d === decades ? "end" : "middle"}>
            {powerOfTen(e)}
          </text>,
        );
    }
  }
  return (
    <div ref={ref} className="kit-block goal-chart grad-chart" {...helpAttrs("Gradient histogram", hist && !hist.clip ? HELP_UNCLIPPED : HELP, "Share by layer: ∇ Gradients")}>
      <div className="kit-label">
        Gradients
        <span>
          {!hist ? (
            "while training"
          ) : hist.clip ? (
            <>
              <i className="goal-chart-swatch goal-chart-swatch-fill" />
              before ▲
              <i className="goal-chart-swatch goal-chart-swatch-layer-fill" />
              after ▼<span className="grad-chart-clipped">{Math.round(hist.clipped * 100)}% clipped</span>
            </>
          ) : (
            "no clipping"
          )}
        </span>
      </div>
      <svg className="goal-chart-plot" width={w} height={H}>
        {ticks}
        {shapes}
        {hist?.clip && <line className="goal-chart-base" x1={0} x2={w} y1={mid} y2={mid} />}
        {!hist && <line className="goal-chart-base" x1={0} x2={w} y1={plotH} y2={plotH} />}
      </svg>
    </div>
  );
}
