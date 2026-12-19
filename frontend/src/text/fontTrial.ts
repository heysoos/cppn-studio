// Trying fonts on the text from the font menu: hovering shows a font, leaving the list puts back
// the one that stands, the arrows (and typing in the search) make a font stand, Escape goes back to
// where the menu began. Kept apart from the component so it can be tested.
import type { Family } from "./fonts";

export type FontChoice = { font: string; style: string };

export class FontTrial {
  /** The font that stands: where the menu began, or what the arrows last moved to. */
  base: FontChoice;
  /** The font on the text now. */
  applied: FontChoice;

  constructor(
    private readonly start: FontChoice,
    private readonly apply: (choice: FontChoice) => void,
    /** The family's face closest to `from`'s weight and slant. */
    private readonly pick: (family: Family, from: FontChoice) => FontChoice,
  ) {
    this.base = start;
    this.applied = start;
  }

  private show(choice: FontChoice): void {
    if (choice.font === this.applied.font && choice.style === this.applied.style) return;
    this.applied = choice;
    this.apply(choice);
  }

  /** Show a family while the pointer is over it. The style comes from the standing font, so passing over
   * a family with few styles does not change what the next one starts from. */
  hover(family: Family): void {
    this.show(this.pick(family, this.base));
  }

  /** The pointer left the list: back to the font that stands. */
  leave(): void {
    this.show(this.base);
  }

  /** Make a family stand (arrows, Enter, a click). */
  settle(family: Family): void {
    this.base = this.pick(family, this.base);
    this.show(this.base);
  }

  /** Escape: back to where the menu began. */
  cancel(): void {
    this.base = this.start;
    this.show(this.start);
  }
}

/** The family one step on from `name` (stopping at the ends); from a font not in the list, an end. */
export function stepFamily(families: Family[], name: string, dir: 1 | -1): Family | null {
  if (!families.length) return null;
  const at = families.findIndex((f) => f.name.toLowerCase() === name.toLowerCase());
  if (at < 0) return dir > 0 ? families[0] : families[families.length - 1];
  return families[Math.min(families.length - 1, Math.max(0, at + dir))];
}
