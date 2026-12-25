// Draws the grid over the canvas: the good sizes for the side or corner in hand, the proportions, the steps.
import { HANDLES, place, type Rect } from "./box";
import { NAMED, RATIOS, STOPS, stepAt, type Unit } from "./sizes";

type Ctx = CanvasRenderingContext2D;
export type Look = { grid: string; edge: string; size: string; font: string };
/** Canvas pixels to screen pixels, and the screen's size. */
export type Screen = { x: (v: number) => number; y: (v: number) => number; scale: number; width: number; height: number };
export type Pointer = [number, number] | null;

const FINE = 0.15;
const STRONG = 0.34; // every fourth line
const NAMES = 230; // screen pixels from the pointer that names show, with all of the grid on
const px = (v: number) => Math.round(v) + 0.5;

/** A line and its dark other side, so that it reads over light art and dark. */
function rule(c: Ctx, look: Look, x0: number, y0: number, x1: number, y1: number, alpha: number, colour = look.grid): void {
  const [ex, ey] = x0 === x1 ? [1, 0] : [0, 1];
  c.beginPath();
  c.moveTo(x0 + ex, y0 + ey);
  c.lineTo(x1 + ex, y1 + ey);
  c.globalAlpha = alpha * 0.8;
  c.strokeStyle = look.edge;
  c.stroke();
  c.beginPath();
  c.moveTo(x0, y0);
  c.lineTo(x1, y1);
  c.globalAlpha = alpha;
  c.strokeStyle = colour;
  c.stroke();
}

function label(c: Ctx, look: Look, dpr: number, width: number, text: string, x: number, y: number, alpha: number, colour = look.grid): void {
  if (alpha < 0.02 || x < 4 || x + c.measureText(text).width > width - 4) return;
  c.globalAlpha = alpha;
  c.shadowColor = c.strokeStyle = look.edge;
  c.shadowBlur = 3 * dpr;
  c.lineWidth = 3;
  c.lineJoin = "round";
  c.globalAlpha = alpha * 0.7;
  c.strokeText(text, x, y);
  c.shadowBlur = 0;
  c.shadowColor = "transparent";
  c.lineWidth = 1;
  c.globalAlpha = alpha;
  c.fillStyle = colour;
  c.fillText(text, x, y);
}

export type Stops = { from: Rect; handle: number; centre: boolean; unit: Unit; per: number; all: boolean; on?: string; pointer: Pointer };

/** Every stop of one handle of the box, drawn whole; `fog` then leaves what is to be seen. */
export function drawStops(c: Ctx, s: Screen, look: Look, dpr: number, { from, handle, centre, unit, per, all, on, pointer }: Stops): void {
  const dir = HANDLES[handle];
  const step = stepAt(unit, per * s.scale);
  const { most } = STOPS[unit];
  /** Where the handle is, on screen, at a size in the unit. */
  const at = (w: number, h: number): [number, number] => {
    const r = place(from, w * per, h * per, handle, centre);
    return [s.x(r.x + (r.w * (dir[0] + 1)) / 2), s.y(r.y + (r.h * (dir[1] + 1)) / 2)];
  };
  const [mx, my] = pointer ?? [-9999, -9999];
  c.lineWidth = 1;
  c.font = look.font;
  c.textBaseline = "middle";

  // the steps: only those on screen are walked
  const lines = (along: 0 | 1, size: number) => {
    const moves = dir[along] !== 0;
    if (!moves && !all) return;
    const where = (n: number) => (moves ? at(n * step, n * step)[along] : along === 0 ? s.x(from.x + n * step * per) : s.y(from.y + n * step * per));
    const [zero, gap] = [where(0), where(1) - where(0)];
    const ends = [(-9 - zero) / gap, (size + 9 - zero) / gap].sort((a, b) => a - b);
    for (let n = Math.max(all ? -Infinity : 1, Math.ceil(ends[0])); n <= ends[1]; n++) {
      const v = px(where(n));
      const strong = n % 4 === 0 ? STRONG : FINE;
      if (along === 0) rule(c, look, v, 0, v, s.height, strong);
      else rule(c, look, 0, v, s.width, v, strong);
    }
  };
  lines(0, s.width);
  lines(1, s.height);

  const write = (text: string, x: number, y: number, alpha: number, colour?: string) => label(c, look, dpr, s.width, text, x, y, alpha, colour);
  if (dir[0] && dir[1]) {
    const [ox, oy] = at(0, 0);
    const placed: [number, number][] = [];
    const clear = (x: number, y: number) => !placed.some(([a, b]) => Math.abs(a - x) < 92 && Math.abs(b - y) < 18) && !!placed.push([x, y]);
    for (const z of NAMED[unit]) {
      const [x, y] = at(z.w, z.h);
      const d = Math.hypot(x - mx, y - my);
      if (x < -20 || y < -20 || x > s.width + 20 || y > s.height + 20 || (!all && d > 320)) continue;
      c.globalAlpha = 1;
      c.strokeStyle = look.size;
      c.lineWidth = 1.5;
      c.beginPath();
      c.moveTo(x - dir[0] * 12, y);
      c.lineTo(x, y);
      c.lineTo(x, y - dir[1] * 12);
      c.stroke();
      c.lineWidth = 1;
      const [lx, ly] = [dir[0] > 0 ? x + 9 : x - 9 - c.measureText(z.name).width, y + dir[1] * 12];
      if (z.name !== on && (!all || d < NAMES) && clear(lx, ly)) write(z.name, lx, ly, all ? Math.min(1, 2 * (1 - d / NAMES)) : 0.95, look.size);
    }
    for (const [a, b] of RATIOS) {
      const [x, y] = at(a, b);
      const n = Math.hypot(x - ox, y - oy);
      const [vx, vy] = [(x - ox) / n, (y - oy) / n];
      const along = (mx - ox) * vx + (my - oy) * vy;
      const off = Math.abs((mx - ox) * vy - (my - oy) * vx);
      if (!all && (along < 0 || off > 200)) continue;
      const far = s.width + s.height + Math.hypot(ox, oy);
      c.setLineDash([2, 5]);
      rule(c, look, ox + vx * 60, oy + vy * 60, ox + vx * far, oy + vy * far, 0.55);
      c.setLineDash([]);
      if (all) {
        // named where the line leaves the window
        const end = Math.min(vx > 0 ? (s.width - 34 - ox) / vx : (34 - ox) / vx, vy > 0 ? (s.height - 18 - oy) / vy : (18 - oy) / vy);
        const [ex, ey] = [ox + vx * end, oy + vy * end];
        if (end > 0 && clear(ex, ey)) write(`${a}:${b}`, ex - 10, ey, 0.9);
      } else {
        const [lx, ly] = [ox + vx * (along - 95), oy + vy * (along - 95)];
        if (along > 130 && clear(lx, ly)) write(`${a}:${b}`, lx - 8, ly, 0.75);
      }
    }
  } else {
    // a side: its stops are lines across its way
    const [w, h] = [from.w / per, from.h / per];
    const side = dir[0] ? 0 : 1;
    const stops: [number, number, string, string][] = [
      ...NAMED[unit].filter((z) => Math.abs(side === 0 ? z.h - h : z.w - w) * per < 0.75).map((z): [number, number, string, string] => [z.w, z.h, z.name, look.size]),
      ...RATIOS.map(([a, b]): [number, number, string, string] => (side === 0 ? [(h * a) / b, h, `${a}:${b}`, look.grid] : [w, (w * b) / a, `${a}:${b}`, look.grid])),
    ];
    const seen: number[] = [];
    for (const [sw, sh, name, colour] of stops) {
      if (Math.max(sw, sh) > most * 4) continue;
      const v = at(sw, sh)[side];
      if (seen.some((o) => Math.abs(o - v) < 2)) continue;
      const row = seen.filter((o) => Math.abs(o - v) < 90).length;
      seen.push(v);
      if (side === 0) {
        rule(c, look, px(v), 0, px(v), s.height, 0.8, colour);
        write(name, v + 7, my - 34 - row * 18, 0.95, colour);
      } else {
        rule(c, look, 0, px(v), s.width, px(v), 0.8, colour);
        write(name, mx + 26, v - 10, 0.95, colour);
      }
    }
  }
  c.globalAlpha = 1;
}

/** The canvas's own grid, while the box is not open: the steps from its top left, its middle and its diagonals. */
export function drawView(c: Ctx, s: Screen, look: Look, unit: Unit, per: number, w: number, h: number): void {
  const step = stepAt(unit, per * s.scale) * per;
  const [x0, y0, x1, y1] = [s.x(0), s.y(0), s.x(w), s.y(h)];
  c.save();
  c.beginPath();
  c.rect(x0, y0, x1 - x0, y1 - y0);
  c.clip();
  c.lineWidth = 1;
  const [top, bottom, left, right] = [Math.max(0, y0), Math.min(s.height, y1), Math.max(0, x0), Math.min(s.width, x1)];
  for (let n = Math.max(1, Math.floor((left - x0) / (step * s.scale))); n * step < w && s.x(n * step) <= right; n++) rule(c, look, px(s.x(n * step)), top, px(s.x(n * step)), bottom, n % 4 ? FINE : STRONG);
  for (let n = Math.max(1, Math.floor((top - y0) / (step * s.scale))); n * step < h && s.y(n * step) <= bottom; n++) rule(c, look, left, px(s.y(n * step)), right, px(s.y(n * step)), n % 4 ? FINE : STRONG);
  rule(c, look, px(s.x(w / 2)), top, px(s.x(w / 2)), bottom, 0.6);
  rule(c, look, left, px(s.y(h / 2)), right, px(s.y(h / 2)), 0.6);
  c.setLineDash([2, 5]);
  rule(c, look, x0, y0, x1, y1, 0.9);
  rule(c, look, x1, y0, x0, y1, 0.9);
  c.restore();
  c.globalAlpha = 1;
}

export type Light = {
  /** How much shows round the pointer and the edge held, and everywhere: 0 to 1 each. */
  near: number;
  all: number;
  /** The handle in hand, or nearest the pointer; null while the box is not open. */
  handle: number | null;
  dragging: boolean;
  pointer: Pointer;
  /** Where the pointer was: how long ago, 0 now to 1 gone. */
  trail: { x: number; y: number; age: number }[];
  /** How fast it goes, 0 to 1. */
  speed: number;
  /** The box on screen. */
  box: Rect;
};

const FALL = [[0, 1], [0.3, 0.8], [0.6, 0.32], [0.82, 0.08], [1, 0]] as const;

/** Leaves of what is drawn on `c` only what the light falls on. Fast moves open it wide, to look for a stop; slowing
 *  down draws it in to the few that matter. `m` is a scratch canvas of the same size. */
export function fog(c: Ctx, m: Ctx, width: number, height: number, { near, all, handle, dragging, pointer, trail, speed, box }: Light): void {
  const spotlight = (x: number, y: number, rx: number, ry: number, a: number) => {
    if (a <= 0) return;
    m.save();
    m.translate(x, y);
    m.scale(rx, ry);
    const fall = m.createRadialGradient(0, 0, 0, 0, 0, 1);
    for (const [t, k] of FALL) fall.addColorStop(t, `rgba(0,0,0,${k * a})`); // theme-ok: only how much is let through
    m.fillStyle = fall;
    m.fillRect(-1, -1, 2, 2);
    m.restore();
  };
  m.clearRect(0, 0, width, height);
  const [cx, cy] = [box.x + box.w / 2, box.y + box.h / 2];
  if (all > 0.01) {
    const fall = m.createRadialGradient(cx, cy, 0, cx, cy, Math.max(Math.hypot(width, height), Math.hypot(box.w, box.h)) * 0.62);
    for (const [t, k] of [[0, 0.42], [0.45, 0.5], [0.8, 0.3], [1, 0.16]]) fall.addColorStop(t, `rgba(0,0,0,${k * all})`); // theme-ok: as above
    m.fillStyle = fall;
    m.fillRect(0, 0, width, height);
  }
  const dir = handle === null ? null : HANDLES[handle];
  if (dir) {
    const [x, y] = [box.x + (box.w * (dir[0] + 1)) / 2, box.y + (box.h * (dir[1] + 1)) / 2];
    const along = (dragging ? 0.6 : 0.4) * near;
    if (dir[0]) spotlight(x, cy, 60, box.h / 2 + 90, along);
    if (dir[1]) spotlight(cx, y, box.w / 2 + 90, 60, along);
    if (dragging) spotlight(x, y, 90, 90, 0.8 * near);
  }
  if (pointer) {
    const r = (dragging ? 150 : 110) + speed * 110;
    const [kx, ky] = !dir || (dir[0] && dir[1]) ? [1, 1] : dir[0] ? [1.5, 0.8] : [0.8, 1.5];
    for (const p of trail) spotlight(p.x, p.y, r * 0.7 * kx, r * 0.7 * ky, 0.22 * (1 - p.age) * near);
    spotlight(pointer[0], pointer[1], r * kx, r * ky, near);
  }
  c.save();
  c.setTransform(1, 0, 0, 1, 0, 0);
  c.globalCompositeOperation = "destination-in";
  c.drawImage(m.canvas, 0, 0);
  c.restore();
}
