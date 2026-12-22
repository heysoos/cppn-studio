// While something waits for the selection, all that is done after it waits too, and is then done in order.
import { beforeEach, describe, expect, it } from "vitest";
import { selectPixels, undo } from "../actions";
import { useHistory } from "../history/steps";
import { setCover } from "../render/covers";
import "../state/remembered";
import { DEFAULT_BRUSH } from "../state/brush";
import { dropHeld, holding, selectionPending } from "../state/selecting";
import type { Selection } from "../state/selection";
import { layersComing, setSender, useApp } from "../state/store";
import { cppn, doc, stateMsg } from "../testDocs";
import { gate, holdEvent } from "./gate";
import { onShortcut } from "./shortcuts";

const PICTURE: Selection = { shape: "pixels", asset: "aa", box: [-1, -1, 1, 1] };
const app = () => useApp.getState();
let sent: any[] = [];
const did = () => sent.filter((m) => m.type !== "remember").map((m) => (m.type === "cmd" ? `${m.cmd.op}${m.cmd.id ? ` ${m.cmd.id}` : ""}` : m.type));
const answer = (selection: Selection | null, stepped = app().stepsAsked) => app().receive({ ...stateMsg({ ...doc(cppn("a"), cppn("b")), selection }), ack: app().lastSeq, stepped } as any);
const turn = () => new Promise((done) => setTimeout(done));

/** An event as the browser's are: its fields are read off it, also to make another like it. */
class Input extends Event {
  [field: string]: any;
  constructor(type: string, like: any) {
    super(type, { cancelable: true });
    for (const field of ["key", "ctrlKey", "metaKey", "shiftKey", "altKey", "buttons", "x"]) this[field] = like[field];
  }
}
let page: EventTarget;
let heard: string[];
const fire = (type: string, fields: object = {}, on = page) => {
  const event = new Input(type, fields);
  on.dispatchEvent(event);
  return event;
};

beforeEach(() => {
  sent = [];
  dropHeld();
  setSender((m) => sent.push(m));
  useApp.setState({ connected: true, doc: null, lastSeq: 0, lastAck: 0, selecting: 0, stepsAsked: 0, stepsDone: 0, stepSelecting: 0, selectionSent: 0, stepRegrouping: 0, layersSent: 0, selectedId: null, selectedIds: [], selection: null, lastSelection: null, copiedFrom: null, quick: null, tool: "move", transforming: false, brush: { ...DEFAULT_BRUSH } });
  answer(null);
  sent = [];
  setCover("aa", { levels: [], width: 4, height: 4, strongest: 1 });
  page = new EventTarget();
  heard = [];
  gate(page);
  page.addEventListener("keydown", (e) => onShortcut(e as any));
  for (const type of ["pointerdown", "pointermove", "pointerup"]) page.addEventListener(type, (e) => heard.push(`${type}${(e as any).x ?? ""} ${app().tool} ${app().selectedId}`));
});

describe("after a Ctrl-click", () => {
  it("Delete and then undo are done in that order", async () => {
    app().select("b");
    selectPixels("a", "layer");
    fire("keydown", { key: "Delete" });
    fire("keydown", { key: "z", ctrlKey: true });
    expect(did()).toEqual(["select_pixels a"]);
    answer(PICTURE);
    await turn();
    expect(did()).toEqual(["select_pixels a", "clear b", "undo"]);
  });

  it("Delete goes by the layer there was, not by the one picked after it", async () => {
    app().select("b");
    page.addEventListener("click", () => app().select("a"));
    selectPixels("a", "layer");
    fire("keydown", { key: "Delete" });
    expect(fire("click").defaultPrevented).toBe(true);
    expect(app().selectedId).toBe("b");
    answer(PICTURE);
    await turn();
    expect(did()).toEqual(["select_pixels a", "clear b"]);
    expect(app().selectedId).toBe("a");
  });

  it("a held drag is made with the tool there was, and what follows it keeps its place", async () => {
    app().select("b");
    app().setTool("brush");
    page.addEventListener("pointerdown", (e) => selectionPending(app()) && !holding() && holdEvent(e)); // as the canvas does
    selectPixels("a", "layer");
    heard = [];
    fire("pointerdown", { buttons: 1, x: 1 });
    fire("pointermove", { buttons: 1, x: 2 });
    fire("pointerup", { buttons: 0, x: 3 });
    fire("keydown", { key: "v" });
    expect(app().tool).toBe("brush");
    heard = [];
    answer(PICTURE);
    await turn();
    expect(heard).toEqual(["pointerdown1 brush b", "pointermove2 brush b", "pointerup3 brush b"]);
    expect(app().tool).toBe("move");
  });

  it("holds nothing while nothing waits, nor a pointer that only looks", () => {
    selectPixels("a", "layer");
    fire("pointerdown", { buttons: 1 });
    fire("pointerup", { buttons: 0 });
    fire("keydown", { key: "b" });
    expect([app().tool, heard.length]).toEqual(["brush", 2]);
    fire("keydown", { key: "Delete" });
    fire("pointermove", { buttons: 0 });
    expect(heard.length).toBe(3);
  });

  it("an edit made by a control the browser works waits its turn", async () => {
    app().select("b");
    selectPixels("a", "layer");
    fire("keydown", { key: "Delete" });
    app().sendCmd({ op: "set_layer", id: "b", props: { opacity: 0.5 } });
    expect(did()).toEqual(["select_pixels a"]);
    answer(PICTURE);
    await turn();
    expect(did()).toEqual(["select_pixels a", "clear b", "set_layer b"]);
  });
});

describe("a merge that waited", () => {
  it("keeps what is given back after it off the layers going into it", async () => {
    app().select("a");
    app().select("b", "range");
    selectPixels("a", "layer");
    fire("keydown", { key: "Delete" });
    fire("keydown", { key: "e", ctrlKey: true });
    fire("keydown", { key: "Delete" });
    fire("keydown", { key: "z", ctrlKey: true });
    expect(did()).toEqual(["select_pixels a"]);
    answer(PICTURE);
    await turn();
    expect(did()).toEqual(["select_pixels a", "clear b", "merge_layers", "undo"]);
    expect(app().message?.text).toMatch(/^Merging/);
    useApp.setState({ merging: null, message: null });
  });
});

describe("an undo", () => {
  const step = (id: number, selects = false) => ({ id, label: "x", op: "x", layer: null, on: null, ...(selects && { selects }) });
  const history = (...steps: ReturnType<typeof step>[]) => useHistory.setState({ steps, at: 2 });

  it("of a change to the selection: Delete right after it waits for what it brings", async () => {
    app().select("b");
    history(step(0), step(1), step(2, true));
    undo();
    fire("keydown", { key: "Delete" });
    expect(did()).toEqual(["undo"]); // (it would have deleted the layer)
    answer(PICTURE);
    await turn();
    expect(did()).toEqual(["undo", "clear b"]);
  });

  it("of anything else keeps nothing waiting, whether or not there is a selection", () => {
    for (const selection of [null, PICTURE]) {
      answer(selection);
      history(step(0), step(1, true), step(2), step(3), step(4, true));
      undo();
      expect(selectionPending(app())).toBe(false);
    }
  });

  it("counts the undos on their way, the way a jump goes, and an edit the history does not list yet", () => {
    history(step(0), step(1, true), step(2), step(3));
    undo();
    expect(selectionPending(app())).toBe(false);
    undo();
    expect(selectionPending(app())).toBe(true);
    answer(null);
    app().goStep({ type: "jump", step: 3 });
    expect(selectionPending(app())).toBe(false);
    app().goStep({ type: "jump", step: 0 });
    expect(selectionPending(app())).toBe(true);
    answer(null);
    history(step(0), step(1), step(2));
    app().setSelection(null);
    undo();
    expect(selectionPending(app())).toBe(true);
  });
});

describe("an undo that brings or takes layers", () => {
  const step = (id: number, regroups = false) => ({ id, label: "x", op: "x", layer: null, on: null, ...(regroups && { regroups }) });

  it("keeps the next key and press for the layers it leaves, in their order", async () => {
    app().select("b");
    useHistory.setState({ steps: [step(0), step(1), step(2, true)], at: 2 });
    undo();
    fire("keydown", { key: "Control", ctrlKey: true });
    fire("keydown", { key: "Delete" });
    fire("pointerdown", { buttons: 1 });
    expect([did(), heard.length]).toEqual([["undo"], 0]);
    answer(null);
    await turn();
    await turn();
    expect([did(), heard.length]).toEqual([["undo", "remove_layer b"], 1]);
  });
  it("lets the next undo through, and waits for the last of them", () => {
    useHistory.setState({ steps: [step(0), step(1, true), step(2)], at: 2 });
    undo();
    expect(layersComing(app())).toBe(false); // a stroke, a slider: what follows starts at once
    fire("keydown", { key: "z", ctrlKey: true });
    expect([did(), layersComing(app())]).toEqual([["undo", "undo"], true]);
    answer(null);
    useHistory.setState({ steps: [step(0), step(1), step(2, true)], at: 1 });
    app().goStep({ type: "redo" });
    expect(layersComing(app())).toBe(true);
    answer(null);
    app().goStep({ type: "jump", step: 2 });
    expect(layersComing(app())).toBe(true);
  });
  it("knows of a group just made, which the history does not list yet", () => {
    useHistory.setState({ steps: [step(0)], at: 0 });
    app().sendCmd({ op: "group", ids: ["a"], id: "g", name: "G" });
    undo();
    expect(layersComing(app())).toBe(true);
  });
});

describe("in Quick mask", () => {
  beforeEach(() => {
    app().select("b");
    useApp.setState({ quick: { before: null, tool: "move", brush: { ...DEFAULT_BRUSH }, view: "overlay" }, tool: "brush" });
  });
  const stroke = () => app().sendCmd({ op: "paint", on: "selection", points: [[0, 0]], size: 0.1, opacity: 1, erase: false } as any);

  it("a stroke waits behind an Invert that waits, and starts at once behind another stroke", async () => {
    stroke();
    fire("pointerdown", { buttons: 1 });
    expect(heard.length).toBe(1);
    fire("pointerup", { buttons: 0 });
    fire("keydown", { key: "I", ctrlKey: true, shiftKey: true });
    fire("pointerdown", { buttons: 1 });
    expect(heard.length).toBe(2);
    answer(PICTURE);
    await turn();
    expect(heard.length).toBe(3);
    expect(sent.at(-1).cmd.selection).toMatchObject({ asset: "aa", invert: true });
  });

  it("Ctrl+X leaves the layer and the clipboard alone; Ctrl+D with nothing selected does nothing", () => {
    answer(PICTURE);
    sent = [];
    const cut = fire("keydown", { key: "x", ctrlKey: true });
    expect([did(), cut.defaultPrevented, app().selection]).toEqual([[], true, PICTURE]);
    answer(null);
    sent = [];
    expect(fire("keydown", { key: "d", ctrlKey: true }).defaultPrevented).toBe(true);
    expect([did(), !!app().quick]).toEqual([[], true]);
  });
});

describe("without a connection", () => {
  it("what was held, before or during it, is dropped; a button let go is not", async () => {
    app().select("b");
    selectPixels("a", "layer");
    fire("pointerdown", { buttons: 1 });
    fire("keydown", { key: "Delete" });
    fire("pointerup", { buttons: 0 });
    app().setConnected(false);
    expect(heard.length).toBe(2);
    fire("keydown", { key: "Delete" });
    undo();
    app().setConnected(true);
    answer(null);
    await turn();
    expect(did()).toEqual(["select_pixels a", "undo"]);
    expect(selectionPending(app())).toBe(false);
  });
});

describe("the pictures of the selections the page remembers", () => {
  const told = () => sent.filter((m) => m.type === "remember").map((m) => m.pictures);
  it("are named to the engine as they change, and again to a new connection", () => {
    useApp.setState({ lastSelection: PICTURE });
    useApp.setState({ copiedFrom: { ...PICTURE, asset: "cc", more: [{ ...PICTURE, op: "add", asset: "bb" }] } });
    useApp.setState({ quick: { before: PICTURE, tool: "move", brush: { ...DEFAULT_BRUSH }, view: "overlay" } });
    expect(told()).toEqual([["aa"], ["aa", "bb", "cc"]]);
    app().setConnected(false);
    sent = [];
    app().setConnected(true);
    expect(told()).toEqual([["aa", "bb", "cc"]]);
  });
});
