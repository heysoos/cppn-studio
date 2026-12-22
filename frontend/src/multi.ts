// Working on several layers at once: which layers a click selects, how a group of layers moves,
// turns and scales together, and which edits made to one selected layer apply to all of them.
import { isGroup, isLowest, orderOf, PASS_THROUGH } from "./layers/tree";
import type { Command, Layer, Transform } from "./protocol";

export type PickMode = "only" | "toggle" | "range";

/** The selection after clicking layer `id`. The main layer (the one the panels show) is the last. */
export function pickLayers(order: string[], selected: string[], main: string | null, id: string, mode: PickMode): string[] {
  if (mode === "toggle") {
    const without = selected.filter((s) => s !== id);
    return selected.includes(id) && without.length ? without : [...without, id];
  }
  if (mode === "range" && main && order.includes(main)) {
    const from = order.indexOf(main);
    const to = order.indexOf(id);
    const step = to >= from ? 1 : -1;
    const range: string[] = [];
    for (let i = from; i !== to + step; i += step) range.push(order[i]);
    return range;
  }
  return [id];
}

export type GroupMove =
  | { kind: "move"; dx: number; dy: number }
  | { kind: "rotate"; pivot: [number, number]; angle: number }
  | { kind: "scale"; pivot: [number, number]; factor: number }
  /** A stretch along the axes of a frame turned by `rotation`: fx along its x, fy along its y. */
  | { kind: "stretch"; pivot: [number, number]; rotation: number; fx: number; fy: number };

/** A layer stretched along a turned frame about a pivot. A layer square to that frame (turned the
 * same, or a quarter turn off) stretches along its own axes; any other is resized evenly by the mean
 * of the two, as a placement cannot shear, and flipped by turning it the other way. The engine's twin is
 * `placed` in document/groups.py: tests/fixtures/place_group.json holds both to the same numbers. */
function stretched(t: Transform, how: Extract<GroupMove, { kind: "stretch" }>): Partial<Transform> {
  const [px, py] = how.pivot;
  const [c, s] = [Math.cos(how.rotation), Math.sin(how.rotation)];
  // the layer's origin in the frame, stretched, and back
  const [u, v] = [c * (t.tx - px) + s * (t.ty - py), -s * (t.tx - px) + c * (t.ty - py)];
  const [su, sv] = [u * how.fx, v * how.fy];
  const [tx, ty] = [px + c * su - s * sv, py + s * su + c * sv];
  const turn = (((t.rotation - how.rotation) / (Math.PI / 2)) % 2 + 2) % 2; // quarter turns off the frame
  const quarter = Math.abs(turn - Math.round(turn)) < 1e-6;
  if (!quarter) {
    const k = Math.sqrt(Math.abs(how.fx * how.fy));
    const flipped = how.fx * how.fy < 0 && { rotation: 2 * how.rotation - t.rotation };
    return { tx, ty, ...flipped, scale_x: t.scale_x * k * Math.sign(how.fx), scale_y: t.scale_y * k * Math.sign(how.fy) };
  }
  const swapped = Math.round(turn) % 2 === 1;
  const [ax, ay] = swapped ? [how.fy, how.fx] : [how.fx, how.fy];
  return { tx, ty, scale_x: t.scale_x * ax, scale_y: t.scale_y * ay };
}

/** Where each layer of a group goes: moved alike, or turned or scaled about one shared point. */
export function placeGroup(starts: { id: string; transform: Transform }[], how: GroupMove): { id: string; transform: Partial<Transform> }[] {
  return starts.map(({ id, transform: t }) => {
    if (how.kind === "move") return { id, transform: { tx: t.tx + how.dx, ty: t.ty + how.dy } };
    const [px, py] = how.pivot;
    const [x, y] = [t.tx - px, t.ty - py];
    if (how.kind === "scale") return { id, transform: { tx: px + x * how.factor, ty: py + y * how.factor, scale_x: t.scale_x * how.factor, scale_y: t.scale_y * how.factor } };
    if (how.kind === "stretch") return { id, transform: stretched(t, how) };
    const [c, s] = [Math.cos(how.angle), Math.sin(how.angle)];
    return { id, transform: { tx: px + c * x - s * y, ty: py + s * x + c * y, rotation: t.rotation + how.angle } };
  });
}

/** A move held to the direction it mostly follows (Shift): across, down or diagonal. */
export function lockMove(dx: number, dy: number): [number, number] {
  const [ax, ay] = [Math.abs(dx), Math.abs(dy)];
  if (Math.max(ax, ay) === 0) return [0, 0];
  const steep = Math.tan(Math.PI / 8); // halfway between an axis and the diagonal
  if (ay <= ax * steep) return [dx, 0];
  if (ax <= ay * steep) return [0, dy];
  const along = (ax + ay) / 2; // the nearest point on the diagonal
  return [Math.sign(dx) * along, Math.sign(dy) * along];
}

/** `members`: for a group, the copy of each layer in it. */
export type Copy = { source: string; copy: string; above: string; members?: Record<string, string> };

/** The copies to make of the selected layers, in order. Each goes right above its layer. A layer that
 * others are clipped to has its copy above all of them, or they would be clipped to the copy; those of
 * them that are copied too are clipped to it. A group is copied with all it holds. */
export function planCopies(layers: Layer[], selected: string[], newId: () => string): Copy[] {
  const out: Copy[] = [];
  const order = orderOf(layers);
  const chosen = new Set(order.roots(selected));
  const add = (source: Layer, above: string) => {
    const copy = newId();
    const members = isGroup(source) && Object.fromEntries(order.flat(source.id).map((l) => [l.id, newId()]));
    out.push({ source: source.id, copy, above, ...(members && { members }) });
    return copy;
  };
  for (const { base, clipped } of order.units()) {
    const over = clipped.filter((l) => chosen.has(l));
    if (chosen.has(base)) {
      let top = add(base, (clipped[clipped.length - 1] ?? base).id);
      for (const l of over) top = add(l, top);
    } else for (const l of over) add(l, l.id);
  }
  return out;
}

const SHARED_LAYER_PROPS = new Set(["visible", "opacity", "blend", "target", "clip"]);

/** The commands to send for an edit: the edit itself, repeated for the other selected layers when
 *  it is a setting they can share. Names, placements and latents stay with their own layer. */
export function fanOut(cmd: Command, selected: string[], layers: Layer[]): Command[] {
  if (selected.length < 2 || !("id" in cmd) || !cmd.id || !selected.includes(cmd.id)) return [cmd];
  const others = layers.filter((layer) => layer.id !== cmd.id && selected.includes(layer.id));
  if (cmd.op === "set_layer" && Object.keys(cmd.props).every((key) => SHARED_LAYER_PROPS.has(key))) {
    // the bottom layer of a group, or of all, has nothing to be clipped to, and only a group can pass through
    const takes = (layer: Layer) => !(cmd.props.clip && isLowest(layers, layer)) && !(cmd.props.blend === PASS_THROUGH && !isGroup(layer));
    return [cmd, ...others.filter(takes).map((layer) => ({ ...cmd, id: layer.id }))];
  }
  if (cmd.op === "set_net") return [cmd, ...others.filter((layer) => layer.kind === "cppn").map((layer) => ({ ...cmd, id: layer.id }))];
  return [cmd];
}
