// Trying fonts on the text from the font menu: hovering previews a font (drawn in the page only: the
// document, the engine and undo are not touched), leaving the list drops the preview, the arrows
// (and a click, Enter) make a font stand and apply it, Escape goes back to where the menu began.
// Kept apart from the component so it can be tested.
import type { Family } from "./fonts";

export type FontChoice = { font: string; style: string };

const same = (a: FontChoice, b: FontChoice) => a.font === b.font && a.style === b.style;

export class FontTrial {
  /** The font that stands: where the menu began, or what the arrows last moved to. */
  base: FontChoice;
  /** The font on the text in the document now. */
  applied: FontChoice;

  constructor(
    private readonly start: FontChoice,
    /** Put a font on the text (the document, one undo step for the menu). */
    private readonly apply: (choice: FontChoice) => void,
    /** The family's face closest to `from`'s weight and slant. */
    private readonly pick: (family: Family, from: FontChoice) => FontChoice,
    /** Show a font on the text in the page only; null shows the text as it is. */
    private readonly preview: (choice: FontChoice | null) => void = () => {},
  ) {
    this.base = start;
    this.applied = start;
  }

  /** Put a font on the text in the document, unless it is there already. */
  private put(choice: FontChoice): void {
    if (same(choice, this.applied)) return;
    this.applied = choice;
    this.apply(choice);
  }

  private set(choice: FontChoice): void {
    // applied first, so the preview gives way to the new font, never for a moment to the old one
    this.put(choice);
    this.preview(null);
  }

  /** Preview a family while the pointer is over it. The style comes from the standing font, so passing
   * over a family with few styles does not change what the next one starts from. A face the page
   * cannot draw (`drawable` false) is put on the text for the engine to draw instead. */
  hover(family: Family, drawable = true): void {
    const choice = this.pick(family, this.base);
    if (!drawable) return this.set(choice);
    this.put(this.base);
    this.preview(same(choice, this.applied) ? null : choice);
  }

  /** The pointer left the list: the text as it stands. */
  leave(): void {
    this.set(this.base);
  }

  /** Make a family stand and apply it (arrows, Enter, a click). */
  settle(family: Family): void {
    this.base = this.pick(family, this.base);
    this.set(this.base);
  }

  /** Escape: back to where the menu began. */
  cancel(): void {
    this.base = this.start;
    this.set(this.start);
  }
}

/** The family one step on from `name` (stopping at the ends); from a font not in the list, an end. */
export function stepFamily(families: Family[], name: string, dir: 1 | -1): Family | null {
  if (!families.length) return null;
  const at = families.findIndex((f) => f.name.toLowerCase() === name.toLowerCase());
  if (at < 0) return dir > 0 ? families[0] : families[families.length - 1];
  return families[Math.min(families.length - 1, Math.max(0, at + dir))];
}
