// One visit to the colour picker: what is sent on the way, what Recent gets, and what a cancel leaves.
import { describe, expect, it } from "vitest";
import { Visit } from "./visit";

function visit(value: string, restore?: () => void) {
  const sent: string[] = [];
  let drawn = 0;
  const v = new Visit(value, { change: (hex) => (sent.push(hex), v.follow(hex)), restore, redraw: () => drawn++ });
  return { v, sent, drawn: () => drawn };
}

describe("a visit to the colour picker", () => {
  it("remembers the colour applied, in six digits, and nothing else", () => {
    const a = visit("#0a7f3c");
    a.v.set("#11ee99");
    expect(a.v.apply()).toBe("#11ee99");
    const b = visit("#ff000080");
    b.v.set("#112233");
    expect(b.sent).toEqual(["#11223380"]); // its transparency stays
    expect(b.v.apply()).toBe("#112233");
    expect(visit("#0a7f3c").v.apply()).toBeNull(); // opened and closed
    const c = visit("#0a7f3c");
    c.v.set("#112233");
    c.v.set("#0a7f3c");
    expect(c.v.apply()).toBeNull(); // back where it began
  });
  it.each(["#ffffff", "#000000", "#808080"])("keeps the hue chosen on %s, and sends nothing while the colour is the same", (grey) => {
    const { v, sent, drawn } = visit(grey);
    v.put(240, v.hsv[1], v.hsv[2]);
    expect(v.hsv[0]).toBe(240);
    expect(drawn()).toBe(1);
    expect(sent).toEqual([]);
    v.follow(grey); // drawn again for some other reason
    expect(v.hsv[0]).toBe(240);
    v.put(v.hsv[0], 1, 1);
    expect(sent).toEqual(["#0000ff"]);
  });
  it("keeps the saturation chosen on black", () => {
    const { v, sent } = visit("#000000");
    v.put(120, 0.7, 0);
    expect([v.hsv, sent]).toEqual([[120, 0.7, 0], []]);
  });
  it("keeps Evenlab's hue and saturation on white, and its values while they make the colour", () => {
    const { v, sent } = visit("#ffffff");
    v.putLsh([1, 0.6, 210]);
    expect([v.lsh, sent]).toEqual([[1, 0.6, 210], []]);
    v.putLsh([0.5, 0.6, 210]);
    expect([v.lsh, sent.length]).toEqual([[0.5, 0.6, 210], 1]);
    v.put(0, 0, 0.5); // grey, from the square
    expect(v.lsh[2]).toBe(210);
  });
  it("a cancel restores what was there, not a value that looks like it", () => {
    let restored = 0;
    const { v, sent } = visit("#aa3300", () => restored++);
    v.set("#112233");
    v.cancel();
    expect([restored, sent]).toEqual([1, ["#112233"]]);
    const untouched = visit("#aa3300", () => restored++);
    untouched.v.cancel();
    expect(restored).toBe(1);
    const plain = visit("#AA3300");
    plain.v.set("#112233");
    plain.v.cancel();
    expect(plain.sent).toEqual(["#112233", "#AA3300"]);
  });
  it("applying the colour it began with leaves what was there too", () => {
    let restored = 0;
    const { v } = visit("#aa3300", () => restored++);
    v.set("#112233");
    v.set("#aa3300");
    v.apply();
    expect(restored).toBe(1);
  });
  it("a change from elsewhere before the first edit is what a cancel goes back to", () => {
    const { v, sent } = visit("#aa3300");
    v.follow("#445566");
    v.set("#112233");
    v.cancel();
    expect(sent[1]).toBe("#445566");
  });
});
