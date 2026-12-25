// One visit to the colour picker: the colour it began with, the one it is at, and the hue, saturation
// and value on show (HSV's and Evenlab's), which say more than the colour does while that is grey or black.
import { hsvToHex } from "./colour";
import { followLsh, lshToHex, type LSH } from "./evenlab";
import { followHsv, type HSV } from "./picker";

type Hooks = {
  /** Take a colour: only ever one that differs from the last. */
  change: (value: string) => void;
  /** Put back exactly what was there (a value not set, one that follows another); without it, the first colour is sent. */
  restore?: () => void;
  /** Show the hue, saturation and value again though the colour is the same. */
  redraw: () => void;
};

/** Colours are "#rrggbb", or "#rrggbbaa" where the control holds an alpha, which stays unless a whole new value is taken. */
export class Visit {
  hsv: HSV = [0, 0, 0];
  /** Evenlab's lightness, saturation and hue. */
  lsh: LSH = [0, 0, 0];
  original: string;
  private value: string;
  private touched = false;

  constructor(value: string, public hooks: Hooks) {
    this.original = this.value = value;
    this.follow(value);
  }

  /** The control's colour now. Until the first edit here, a change from elsewhere (an undo landing late) is what to go back to. */
  follow(value: string): void {
    this.value = value;
    if (!this.touched) this.original = value;
    this.hsv = followHsv(this.hsv, value.slice(0, 7));
    this.lsh = followLsh(this.lsh, value.slice(0, 7));
  }

  /** Take a colour, its alpha left as it is. */
  set(hex: string): void {
    this.take(hex + this.value.slice(7));
  }

  /** Take a whole value, alpha and all. */
  take(value: string): void {
    if (value === this.value) return;
    this.touched = true;
    this.value = value;
    this.hooks.change(value);
  }

  put(h: number, s: number, v: number): void {
    this.hsv = [h, s, v];
    this.set(hsvToHex(h, s, v));
    this.hooks.redraw();
  }

  putLsh(lsh: LSH): void {
    this.lsh = lsh;
    this.set(lshToHex(lsh));
    this.hooks.redraw();
  }

  cancel(): void {
    if (!this.touched) return;
    if (this.hooks.restore) this.hooks.restore();
    else this.take(this.original);
  }

  /** The colour applied, for the Recent row; null when nothing changed, which leaves what was there. */
  apply(): string | null {
    if (this.value !== this.original) return this.value.slice(0, 7);
    this.cancel();
    return null;
  }
}
