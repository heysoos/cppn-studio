// One word for one thing, in British spelling (docs/ui-style.md, rule 14). This reads the UI's
// source and fails on a word the vocabulary has replaced.
import { describe, expect, it } from "vitest";

const SOURCES = import.meta.glob(["./**/*.{ts,tsx}", "!./**/*.test.{ts,tsx}"], { query: "?raw", import: "default", eager: true }) as Record<string, string>;

/** Replaced word -> the word to use instead. */
const REPLACED: [RegExp, string][] = [
  [/\bRandomiz/, "Randomise (British spelling)"],
  [/\bRoll\b/, "Randomise: the dice is always called Randomise"],
  [/Add an input/, "+ Input: adding is always + Noun"],
  [/Import mask/, "+ Mask: adding is always + Noun"],
  [/Show only this layer/, "the solo dot on the layer row"],
  [/helpAttrs\("Curve/, "Tone curve: the curve is always named for what it does"],
  // a label is one or two words, never a sentence (docs/ui-style.md, rule 14)
  [/Add a mask and paint on it|Paint on the mask/, "Paint mask, or + Mask"],
  [/Show the mask|Back to the picture/, "Show mask / Hide mask"],
  [/Remove the mask/, "Delete mask"],
  [/New paint layer above/, "+ Layer"],
  [/Clip to the layer below|Release from the layer below/, "Clip / Release"],
  [/"(Move|Rotate|Scale) layer/, "Move, Rotate, Scale"],
  [/"Add (a CPPN|image|a paint|a pixel|a fill) layer/, "+ Noun: + CPPN layer, + Image, + Pixels"],
  // a layer of pixels made to paint on is a pixel layer (0.3; it was a paint layer)
  [/label: "Paint"/, "Pixels: the mask source tile"],
  [/[Pp]aint layer|\+ Paint\b|"add_paint"|\.paint\b|paint: true/, "pixel layer, + Pixels, add_pixels, kind \"pixels\""],
  [/Pan the view|Fit canvas in window/, "Hand, Fit to window"],
  [/Change the canvas|Save as a preset|Use the current picture instead|Show the target|Same as the grid/, "a one or two word label"],
  // captions and help are professional and terse (docs/ui-style.md, rules 17 and 28)
  [/puts (it|things|them) back/i, "`Esc`: cancel, or name the value it resets to"],
  [/keeps it\b/i, "`Enter`: apply"],
  [/resets them\b|D resets/, "`D`: default colours, or name what is reset"],
];

describe("the UI's words", () => {
  const files = Object.entries(SOURCES);

  it("reads the UI's source", () => {
    expect(files.length).toBeGreaterThan(20);
  });

  it.each(REPLACED)("never uses %s", (word, instead) => {
    const found = files.flatMap(([file, text]) => text.split("\n").flatMap((line, i) => (word.test(line) ? [`${file}:${i + 1}  use ${instead}`] : [])));
    expect(found).toEqual([]);
  });
});
