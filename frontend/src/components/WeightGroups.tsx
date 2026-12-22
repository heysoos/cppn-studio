// The Weights section's "Per group" card: a drawing of the network and a list of its groups of
// weights, two views of one selection, then the picked group's histogram (drag its marks to set the
// spread), its distribution, what the spread is divided by, and the distribution's own setting.
// While a mark or a meter is dragged the layer's picture shows over the list, drawn that way.
import { type RefObject, useEffect, useRef, useState } from "react";
import { Card } from "../kit/Card";
import { Choice } from "../kit/Choice";
import { useFold } from "../kit/fold";
import { clickKeys, helpAttrs } from "../kit/help";
import { Setting } from "../kit/Setting";
import { useWidth } from "../kit/useWidth";
import { outputChannels } from "../palette/window";
import type { GroupChanges, GroupEntry, NetworkSpec, WeightGroup } from "../protocol";
import { NETWORK } from "../settings/network";
import { chainShapes } from "../weights/draws";
import { DIAGRAM_H, groupDiagram, type DiagramColumn } from "../weights/groupDiagram";
import { axisFor, countShort, distAllowed, groupEntry, GROUPS, groupsChanged, groupsIn, groupSize, markOf, spreadAt, withChanges, type Groups, type Parts } from "../weights/groups";
import { markDragKey } from "../weights/markDrag";
import { css, InitGlyph, useCanvas } from "./InitGlyph";

/** The card's name in the fold memory. */
export const PER_GROUP = "Per group";
const PICK_KEYS = "Click picks · Right-click resets · ⟲ starts the network again";
const RESTARTS = clickKeys({ reset: true, restarts: true });
const GLYPH = { uniform: "classic", normal: "normal", student_t: "student_t", sparse: "sparse", orthogonal: "orthogonal" } as const;
const byName = Object.fromEntries(GROUPS.map((g) => [g.value, g]));
const distName = (d: GroupEntry["dist"]) => NETWORK.group_dist.options.find((o) => o.value === d)!.label;

type Pick = { picked: WeightGroup; lit: WeightGroup | null; changed: WeightGroup[]; onPick: (g: WeightGroup) => void; onLit: (g: WeightGroup | null) => void; onReset: (g: WeightGroup) => void };

/** The network from its inputs to its outputs, each group's part to point at and pick. */
export function GroupDiagram({ net, width, picked, lit, changed, onPick, onLit, onReset }: Pick & { net: NetworkSpec; width: number }) {
  const shapes = chainShapes(net);
  const d = groupDiagram({ inputs: shapes[0].cols - net.z_dim, latent: net.z_dim, widths: net.widths, outputs: shapes[shapes.length - 1].rows }, width);
  const outs = outputChannels(net.output, net.alpha);
  const state = (g: WeightGroup) => ({ "data-group": g, "data-on": picked === g || undefined, "data-near": lit === g || undefined });
  const dots = (c: DiagramColumn, r: number, key: string) => c.ys.map((y, i) => <circle key={`${key}${i}`} cx={c.x} cy={y} r={r} />);
  return (
    <svg className="pg-net" width={width} height={DIAGRAM_H} viewBox={`0 0 ${width} ${DIAGRAM_H}`} role="img" aria-label="The network's groups of weights">
      {d.webs.map((w) => (
        <path key={w.group} className="pg-web" d={w.d} {...state(w.group)} />
      ))}
      <g className="pg-dots">
        {dots(d.inputs, 3, "i")}
        {d.hidden.map((c, i) => dots(c, i === d.hidden.length - 1 && c.ys.length < 6 ? 3 : 2, `h${i}-`))}
        {d.gap !== null && [-6, 0, 6].map((dx) => <circle key={dx} cx={d.gap! + dx} cy={(d.inputs.ys[0] + d.latent.ys[0]) / 2 + 11} r={1.5} />)}
        {d.out.ys.map((y, i) => (
          <circle key={`o${i}`} cx={d.out.x} cy={y} r={3} style={net.output === "rgb" && i < 3 ? { fill: outs[i].fill } : undefined} />
        ))}
      </g>
      {d.latent.ys.map((y, i) => (
        <rect key={i} className="pg-latent" x={d.latent.x - 1.5} y={y - 1.5} width={3} height={3} />
      ))}
      <g className="pg-biases" {...state("biases")}>
        {d.biases.map((b, i) => (
          <path key={i} d={`M${b.x} ${b.top}V${d.boxY}M${b.x - 4.5} ${d.boxY + 0.5}h9v9h-9z`} />
        ))}
      </g>
      {d.labels.map((l) => (
        <text key={l.group} x={l.x} y={l.y} textAnchor={l.anchor} {...state(l.group)}>
          {byName[l.group].label}
          {changed.includes(l.group) && " •"}
        </text>
      ))}
      {d.hits.map((h) => (
        <rect
          key={h.group}
          className="pg-hit"
          data-hit={h.group}
          x={h.x}
          y={h.y}
          width={h.w}
          height={h.h}
          onMouseEnter={() => onLit(h.group)}
          onMouseLeave={() => onLit(null)}
          onClick={() => onPick(h.group)}
          onContextMenu={(e) => {
            e.preventDefault();
            onReset(h.group);
          }}
          {...helpAttrs(byName[h.group].label, byName[h.group].help, PICK_KEYS)}
        />
      ))}
    </svg>
  );
}

/** The diagram at the card's width: a component of its own, so it is measured whenever the card opens. */
function FittedDiagram(props: Pick & { net: NetworkSpec }) {
  const [box, width] = useWidth<HTMLDivElement>(280);
  return (
    <div className="pg-fit" ref={box}>
      <GroupDiagram {...props} width={width} />
    </div>
  );
}

/** One line per group: its name, the shape it is drawn from, how many numbers it has, and a dot when changed. */
export function GroupList({ net, picked, lit, changed, onPick, onLit, onReset }: Pick & { net: NetworkSpec }) {
  return (
    <div className="pg-list" role="group" aria-label="Groups">
      {groupsIn(net).map((g) => {
        const dist = groupEntry(net, g).dist;
        return (
          <button
            key={g}
            type="button"
            className="pg-line"
            data-group={g}
            aria-pressed={picked === g}
            data-near={lit === g || undefined}
            onMouseEnter={() => onLit(g)}
            onMouseLeave={() => onLit(null)}
            onClick={() => onPick(g)}
            onContextMenu={(e) => {
              e.preventDefault();
              onReset(g);
            }}
            {...helpAttrs(byName[g].label, byName[g].help, PICK_KEYS)}
          >
            <span className="pg-name">{byName[g].label}</span>
            <InitGlyph scheme={GLYPH[dist]} on={picked === g} small />
            <span className="pg-dist">{distName(dist)}</span>
            <span className="pg-count">{countShort(groupSize(net, g))}</span>
            <i className="pg-moved" data-on={changed.includes(g) || undefined} />
          </button>
        );
      })}
    </div>
  );
}

const BINS = 41;
const SIDE = 4; // clear space either side of the axis
const GRAB = 9; // a press this close to a mark takes hold of it where it is

const tick = (v: number) => (v < 0 ? "−" : "") + String(+Math.abs(v).toPrecision(3));

/** The picked group's numbers, with two marks for their spread: drag either. */
function GroupHistogram({ name, values, mark, uniform, axis, dragging, onDrag, onDrop, onCancel, onReset }: { name: string; values: Float32Array | null; mark: number; uniform: boolean; axis: number; dragging: boolean; onDrag: (mark: number) => void; onDrop: () => void; onCancel: () => void; onReset: () => void }) {
  const hold = useRef<number | null>(null); // from the mark to the pointer, while one is held
  const latest = useRef({ dragging, onCancel });
  latest.current = { dragging, onCancel };
  // Esc and undo cancel a drag; no other key gets at the document under it
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (hold.current === null) return;
      const does = markDragKey(e, latest.current.dragging);
      if (does === "cancel" || does === "stop") {
        e.preventDefault();
        e.stopImmediatePropagation();
      }
      if (does !== "cancel" && does !== "end") return;
      hold.current = null;
      latest.current.onCancel();
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, []);
  const ref = useCanvas(
    (g, W, H) => {
      const y0 = H - 16;
      const iw = W - 2 * SIDE;
      if (values?.length) {
        const counts = new Array<number>(BINS).fill(0);
        let zeros = 0;
        for (let i = 0; i < values.length; i++) {
          if (values[i] === 0) zeros++;
          else counts[Math.min(BINS - 1, Math.max(0, Math.floor(((values[i] + axis) / (2 * axis)) * BINS)))]++;
        }
        const top = Math.max(1, ...counts); // sparse: the zeros' spike is cut off, so the rest can be seen
        counts[(BINS - 1) / 2] += zeros;
        const [neg, pos] = [css("--c-wneg"), css("--c-wpos")];
        counts.forEach((n, i) => {
          g.fillStyle = (i + 0.5) / BINS < 0.5 ? neg : pos;
          const h = Math.min(1, n / top) * (y0 - 20);
          g.fillRect(SIDE + (i * iw) / BINS + 0.3, y0 - h, iw / BINS - 0.6, h);
        });
      }
      g.strokeStyle = css("--c-line");
      g.beginPath();
      g.moveTo(SIDE, y0 + 0.5);
      g.lineTo(W - SIDE, y0 + 0.5);
      g.stroke();
      const X = (v: number) => SIDE + ((v + axis) / (2 * axis)) * iw;
      g.strokeStyle = g.fillStyle = css("--c-accent");
      for (const side of [-1, 1]) {
        const x = X(side * Math.min(axis, mark));
        g.beginPath();
        g.moveTo(x, 18);
        g.lineTo(x, y0);
        g.stroke();
        g.beginPath();
        g.arc(x, 20, 4.5, 0, 2 * Math.PI);
        g.fill();
      }
      g.font = "11px system-ui, sans-serif";
      g.fillStyle = css("--c-ink-dim");
      for (const t of [-1, -0.5, 0, 0.5, 1]) {
        g.textAlign = t === -1 ? "left" : t === 1 ? "right" : "center";
        g.fillText(tick(t * axis), X(t * axis), H - 4);
      }
      g.textAlign = "right";
      g.fillText(`${uniform ? "±" : "σ"} ${tick(mark)}`, W - 8, 13);
      g.textAlign = "left";
      g.font = "600 11px system-ui, sans-serif";
      g.fillStyle = css("--c-ink");
      g.fillText(name, 8, 13);
    },
    [name, values, mark, uniform, axis],
  );
  const perPx = (el: Element) => (2 * axis) / (el.getBoundingClientRect().width - 2 * SIDE);
  const from0 = (e: { clientX: number; currentTarget: Element }) => {
    const r = e.currentTarget.getBoundingClientRect();
    return Math.abs(e.clientX - r.left - r.width / 2);
  };
  const at = (e: { clientX: number; currentTarget: Element }) => {
    const out = from0(e) - hold.current!;
    return out < 1 ? 0 : Math.min(axis, out * perPx(e.currentTarget));
  };
  return (
    <canvas
      ref={ref}
      className="pg-big"
      data-dragging={dragging || undefined}
      {...helpAttrs(name, "This group's numbers. The marks show how far the draw spreads them.", "Drag a mark sets the spread, `Esc` cancels · Right-click resets · ⟲ starts the network again")}
      onPointerDown={(e) => {
        if (e.button !== 0) return;
        e.currentTarget.setPointerCapture(e.pointerId);
        const off = from0(e) - Math.min(axis, mark) / perPx(e.currentTarget);
        hold.current = Math.abs(off) <= GRAB ? off : 0;
        if (hold.current === 0) onDrag(at(e));
      }}
      onPointerMove={(e) => hold.current !== null && onDrag(at(e))}
      onPointerUp={() => {
        if (hold.current === null) return;
        hold.current = null;
        onDrop();
      }}
      onPointerCancel={() => {
        hold.current = null;
        onCancel();
      }}
      onContextMenu={(e) => {
        e.preventDefault();
        if (hold.current === null) onReset();
      }}
    />
  );
}

type Props = {
  layerId: string;
  /** The network as it is set. */
  net: NetworkSpec;
  /** Each group's numbers, following a drag. */
  parts: Parts | null;
  picked: WeightGroup;
  lit: WeightGroup | null;
  onPick: (g: WeightGroup) => void;
  onLit: (g: WeightGroup | null) => void;
  /** The groups as they are while something is dragged; null: let go without a change. */
  onDrag: (groups: Groups | null, g: WeightGroup) => void;
  onChange: (changes: GroupChanges, g: WeightGroup) => void;
  onResetAll: () => void;
  /** Draws the layer as the drag has it. */
  live: (el: HTMLCanvasElement | null) => void;
  /** The card, for bringing it into view (showCard). */
  root: RefObject<HTMLDivElement>;
};

/** Bring the opened card into view: all of it, or its top when it is taller than the panel. */
export function showCard(card: HTMLElement | null): void {
  const panel = card?.closest(".hover-body");
  card?.scrollIntoView({ block: panel && card.offsetHeight > panel.clientHeight ? "start" : "nearest" });
}

export function WeightGroups({ layerId, net, parts, picked, lit, onPick, onLit, onDrag, onChange, onResetAll, live, root }: Props) {
  const [open, toggle] = useFold(PER_GROUP, true);
  const [drag, setDrag] = useState<Partial<GroupEntry> | null>(null);
  const axis = useRef({ of: "", half: 1 });

  const shown = drag ? { ...net, init_groups: withChanges(net, { [picked]: drag }) } : net;
  const changed = groupsChanged(shown);
  const entry = groupEntry(shown, picked);
  const mark = markOf(shown, picked, entry);
  const of = `${layerId}/${picked}`;
  if (axis.current.of !== of) axis.current = { of, half: axisFor(mark) };
  else if (!drag || !("spread" in drag)) axis.current.half = axisFor(mark, axis.current.half);

  const follow = (patch: Partial<GroupEntry> | null) => {
    setDrag(patch);
    onDrag(patch && withChanges(net, { [picked]: patch }), picked);
  };
  const change = (g: WeightGroup, patch: Partial<GroupEntry> | null) => {
    const changes = { [g]: patch };
    if (JSON.stringify(withChanges(net, changes)) !== JSON.stringify(net.init_groups ?? {})) onChange(changes, g);
  };
  const reset = (g: WeightGroup) => change(g, null);
  const pick = { picked, lit, changed, onPick, onLit, onReset: reset };
  const own = entry.dist === "sparse" ? "k" : "nu";

  return (
    <div className="pg" ref={root}>
      <Card
        title={PER_GROUP}
        value={changed.length ? `${changed.length} changed` : ""}
        open={open}
        onToggle={() => {
          toggle();
          if (!open) requestAnimationFrame(() => showCard(root.current));
        }}
        onReset={() => changed.length && onResetAll()}
        help="How each part of the network is drawn. The draw above sets them all; change one here."
        keys="Click to open or close · Right-click goes back to the draw above"
      >
        <FittedDiagram net={shown} {...pick} />
        <div className="pg-lines">
          <GroupList net={shown} {...pick} />
          {drag && (
            <div className="pg-live">
              <canvas ref={live} />
            </div>
          )}
        </div>
        <GroupHistogram
          name={byName[picked].label}
          values={parts && parts[picked].v}
          mark={mark}
          uniform={entry.dist === "uniform"}
          axis={axis.current.half}
          dragging={drag !== null}
          onDrag={(to) => follow({ spread: spreadAt(net, picked, groupEntry(net, picked), to) })}
          onDrop={() => {
            if (!drag) return;
            follow(null);
            change(picked, drag);
          }}
          onCancel={() => follow(null)}
          onReset={() => reset(picked)}
        />
        <div className="kit-chips pg-dists" role="radiogroup" aria-label={NETWORK.group_dist.label}>
          {NETWORK.group_dist.options
            .filter((o) => distAllowed(picked, o.value))
            .map((o) => (
              <button
                key={o.value}
                type="button"
                role="radio"
                aria-label={o.label}
                aria-checked={entry.dist === o.value}
                aria-selected={entry.dist === o.value}
                onClick={() => change(picked, { dist: o.value })}
                onContextMenu={(e) => {
                  e.preventDefault();
                  reset(picked);
                }}
                {...helpAttrs(o.label, o.help, RESTARTS)}
              >
                <InitGlyph scheme={GLYPH[o.value]} on={entry.dist === o.value} small />
              </button>
            ))}
        </div>
        <Choice options={NETWORK.group_per.options} value={entry.per} label={NETWORK.group_per.label} help={NETWORK.group_per.help} restarts onPick={(per) => change(picked, { per })} onReset={() => change(picked, { per: groupEntry({ ...net, init_groups: {} }, picked).per })} />
        {/* always there, so nothing below moves as the distribution changes */}
        <div className="pg-own" {...(entry.dist !== "sparse" && entry.dist !== "student_t" && { "data-na": "", inert: "" })}>
          <Setting
            key={own}
            spec={own === "k" ? NETWORK.init_k : NETWORK.group_nu}
            value={groupEntry(net, picked)[own]}
            onDrag={(v) => follow(v === null ? null : { [own]: own === "k" ? Math.max(1, Math.round(v)) : v })}
            onChange={(v) => change(picked, { [own]: own === "k" ? Math.max(1, Math.round(v)) : v })}
          />
        </div>
      </Card>
    </div>
  );
}
