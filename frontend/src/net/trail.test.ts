import { describe, expect, it } from "vitest";
import { Trail } from "./trail";

const after = (...messages: object[]) => {
  const trail = new Trail();
  messages.forEach((m) => trail.note(m));
  return trail.steps();
};
const cmd = (op: string, more: object = {}) => ({ type: "cmd", seq: 1, cmd: { op, id: "a1b2", ...more } });

describe("the trail of recent steps", () => {
  it("names commands, the settings they change and other requests, never their values", () => {
    expect(after({ type: "train", action: "start", layer: "a1b2" }, cmd("set_net", { props: { widths: [36, 5] } }), { type: "undo", asked: 4 }, { type: "save", path: "C:/me/secret.cppn" })).toEqual(["train start", "set_net widths", "undo", "save"]);
  });

  it("counts a drag as one step", () => {
    expect(after(cmd("set_layer", { props: { x: 1 } }), cmd("set_layer", { props: { x: 2 } }), cmd("set_layer", { props: { y: 2 } }))).toEqual(["set_layer x ×2", "set_layer y"]);
  });

  it("leaves out what the page asks for by itself, and keeps the last ten", () => {
    expect(after({ type: "render" }, { type: "hello" }, { type: "ui_error" }, { type: "watch_grads", on: true })).toEqual([]);
    const many = after(...Array.from({ length: 14 }, (_, i) => cmd(`op${i}`)));
    expect(many).toHaveLength(10);
    expect(many[9]).toBe("op13");
  });
});
