// One drag on a meter row (the shared Slider): the knob follows the pointer along the track from the
// first pixel, at the track's own width, so it stays under the pointer. A press on the track line
// jumps there; a press on the knob or the name grabs it where it is. Shift is finer.

/** The row on screen: the track runs along its bottom edge, the full width. */
export type Track = { left: number; width: number; top: number; bottom: number };
export type Press = { x: number; y: number; /** on the number, which a click opens for typing */ onValue: boolean };

/** Used when the row has no width yet (not laid out). */
export const ROW_FALLBACK_PX = 240;
/** Shift moves this share of the pointer's travel. */
export const FINE = 0.12;
/** The track line's band at the bottom of the row: a press here jumps the knob. */
const TRACK_BAND = 10;
/** A press this close to the knob's centre grabs it without a jump. */
const KNOB_R = 7;
/** Only a press on the number waits this far before dragging, so a click there can type. */
const VALUE_SLOP = 3;

const clamp01 = (p: number) => Math.min(1, Math.max(0, p));

export class MeterDrag {
  /** The position to show at once on press (a jump on the track), or null for none. */
  readonly start: number | null;
  /** True once the drag has changed the value; the click that ends it then does nothing. */
  moved = false;
  private readonly width: number;
  private readonly x0: number;
  private readonly valueSlop: boolean;
  private anchorX: number;
  private anchorP: number;
  private fine: boolean | null = null;
  private p: number;

  constructor(track: Track, p0: number, press: Press) {
    this.width = track.width > 0 ? track.width : ROW_FALLBACK_PX;
    this.x0 = press.x;
    this.valueSlop = press.onValue;
    const knobX = track.left + clamp01(p0) * this.width;
    const onTrack = track.width > 0 && press.y >= track.bottom - TRACK_BAND && !press.onValue;
    const onKnob = Math.abs(press.x - knobX) <= KNOB_R;
    this.start = onTrack && !onKnob ? clamp01((press.x - track.left) / this.width) : null;
    this.p = this.start ?? clamp01(p0);
    this.anchorX = press.x;
    this.anchorP = this.p;
  }

  /** The position for the pointer at x, or null while a press on the number has not yet moved. */
  move(x: number, shift: boolean): number | null {
    if (!this.moved && this.valueSlop && Math.abs(x - this.x0) < VALUE_SLOP) return null;
    if (this.fine !== null && shift !== this.fine) {
      // re-anchor where the knob is, so switching Shift does not jump
      this.anchorX = x;
      this.anchorP = this.p;
    }
    this.fine = shift;
    // a move straight up or down is not a drag yet
    if (!this.moved && x === this.x0) return null;
    this.moved = true;
    this.p = clamp01(this.anchorP + ((x - this.anchorX) / this.width) * (shift ? FINE : 1));
    return this.p;
  }
}

// ---- scrub: the compact bars' meters, like Photoshop's scrubby labels ----

/** A meter's step per pixel at a value, in the meter's own units. */
export type ScrubStep = (value: number) => number;

/** Share of the value a log meter moves per pixel (brush size: small brushes stay fine, big ones move). */
const LOG_SHARE = 0.015;
/** A straight meter crosses its range in about this many steps. */
const LINEAR_STEPS = 150;

/** A round 1-2-5 number at or above x. */
const nice = (x: number) => {
  const p = 10 ** Math.floor(Math.log10(x));
  const m = x / p;
  return (m <= 1 + 1e-9 ? 1 : m <= 2 + 1e-9 ? 2 : m <= 5 + 1e-9 ? 5 : 10) * p;
};

/** The default step: a share of the value on a log meter, a round step on a straight one; never
 * less than one shown unit (`digits` after the point, in display units). */
export function scrubStepFor({ min, max, log, digits, displayScale }: { min: number; max: number; log: boolean; digits: number; displayScale: number }): ScrubStep {
  const unit = 10 ** -digits / displayScale;
  if (log) return (v) => Math.max(unit, Math.abs(v) * LOG_SHARE);
  const step = Math.max(unit, nice(((max - min) * displayScale) / LINEAR_STEPS) / displayScale);
  return () => step;
}

/** One scrub: relative, a step per pixel of sideways travel from the first pixel, a tenth with Shift. */
export class MeterScrub {
  moved = false;
  private v: number;
  private lastX: number;
  private carry = 0;
  private readonly x0: number;
  private readonly valueSlop: boolean;

  constructor(v0: number, private readonly step: ScrubStep, private readonly min: number, private readonly max: number, press: { x: number; onValue: boolean }) {
    this.v = v0;
    this.lastX = this.x0 = press.x;
    this.valueSlop = press.onValue;
  }

  /** The value for the pointer at x, or null while there is nothing to change yet. */
  move(x: number, shift: boolean): number | null {
    if (!this.moved && this.valueSlop && Math.abs(x - this.x0) < VALUE_SLOP) return null;
    if (!this.moved && x === this.x0) return null;
    this.moved = true;
    // whole pixels, one at a time so a step that grows with the value compounds; fractions carry over
    const travel = x - this.lastX + this.carry;
    this.lastX = x;
    const px = Math.trunc(travel);
    this.carry = travel - px;
    const k = shift ? 0.1 : 1;
    for (let i = 0; i < Math.abs(px); i++) this.v = Math.min(this.max, Math.max(this.min, this.v + Math.sign(px) * this.step(this.v) * k));
    return this.v;
  }
}
