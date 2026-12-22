import { expect, it } from "vitest";
import { settled } from "./settling";

const s = { layer: "a", groups: ["hidden" as const], seq: 7 };

it("waits for weights asked for after the engine made the edit, however long that takes", () => {
  expect(settled(s, { layer: "a", ack: 6, asked: "old", key: "old" })).toBe(false); // the edit is on its way
  expect(settled(s, { layer: "a", ack: 7, asked: "old", key: "new" })).toBe(false); // made; the weights shown are from before
  expect(settled(s, { layer: "a", ack: 7, asked: "new", key: "new" })).toBe(true);
});
it("ends when the engine refused the edit, or another layer is shown", () => {
  expect(settled(s, { layer: "a", ack: 7, asked: "old", key: "old" })).toBe(true);
  expect(settled(s, { layer: "b", ack: 0, asked: undefined, key: undefined })).toBe(true);
});
