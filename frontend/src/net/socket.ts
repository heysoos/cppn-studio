// The one connection to the engine: JSON messages go to the store, binary frames to whoever listens.
import { decodeFrame, type Frame, type FrameHeader, type ServerMessage } from "../protocol";
import { arrivedUnder, noteEngineDoc } from "../render/placements";
import { setSender, useApp } from "../state/store";
import { Pending } from "./pending";
import { trail } from "./trail";

type FrameListener = (frame: Frame) => void;
type MessageListener = (message: ServerMessage) => void;

const frameListeners = new Map<FrameHeader["kind"], Set<FrameListener>>();
const messageListeners = new Set<MessageListener>();
let socket: WebSocket | null = null;
let retry = 0;

export function onFrame(kind: FrameHeader["kind"], fn: FrameListener): () => void {
  if (!frameListeners.has(kind)) frameListeners.set(kind, new Set());
  frameListeners.get(kind)!.add(fn);
  return () => frameListeners.get(kind)!.delete(fn);
}

export function onMessage(fn: MessageListener): () => void {
  messageListeners.add(fn);
  return () => messageListeners.delete(fn);
}

export function send(message: object): void {
  trail.note(message);
  if (socket && socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify(message));
}

/** One WebSocket payload from the engine: a JSON message (a malformed one is skipped with a warning) or a binary frame. */
export function handleEngineData(data: string | ArrayBuffer): void {
  if (typeof data === "string") {
    let message: ServerMessage;
    try {
      message = JSON.parse(data) as ServerMessage;
    } catch (error) {
      console.warn("Skipped a malformed engine message:", error);
      return;
    }
    if (message.type === "picked" && message.req !== null) picks.resolve(message.req, message.path);
    if (message.type === "state") noteEngineDoc(message.doc);
    useApp.getState().receive(message);
    messageListeners.forEach((fn) => fn(message));
  } else {
    const frame = decodeFrame(data);
    frame.header.transform = arrivedUnder(frame.header);
    frameListeners.get(frame.header.kind)?.forEach((fn) => fn(frame));
  }
}

export function connect(): void {
  const scheme = location.protocol === "https:" ? "wss" : "ws";
  socket = new WebSocket(`${scheme}://${location.host}/ws`);
  socket.binaryType = "arraybuffer";
  socket.onopen = () => {
    retry = 0;
    useApp.getState().setConnected(true);
    // tell the engine how far this window's edits got, so its states are stamped to match
    send({ type: "hello", seq: useApp.getState().lastSeq });
  };
  socket.onmessage = (event) => handleEngineData(event.data);
  socket.onclose = () => {
    useApp.getState().setConnected(false);
    picks.cancel(null); // its answer will not come
    retry = Math.min(retry + 1, 6);
    setTimeout(connect, 250 * 2 ** retry);
  };
}

const picks = new Pending<string | null>();

setSender(send);

/** Ask the engine to show a native file dialog; resolves with the chosen path, or null if cancelled. */
export function pick(purpose: "open" | "save" | "export" | "layers_dir", hint?: string): Promise<string | null> {
  if (!socket || socket.readyState !== WebSocket.OPEN) return Promise.resolve(null);
  const request = picks.begin();
  if (!request) return Promise.resolve(null); // a dialog is already open
  send({ type: "pick", purpose, hint, req: request.id });
  return request.promise;
}

export type AssetInfo = { id: string; width: number; height: number; hasAlpha: boolean };

export async function uploadAsset(file: File): Promise<AssetInfo> {
  const response = await fetch(`/api/assets?name=${encodeURIComponent(file.name)}`, { method: "POST", body: file });
  const body = await response.json();
  if (!response.ok) throw new Error(body.message ?? `${file.name} could not be imported`);
  return body as AssetInfo;
}

/** Let the user choose image files and upload them; resolves with the stored assets, in the order chosen
 *  (empty if cancelled). A file that cannot be read is reported and left out. */
export function chooseImages(multiple = true): Promise<AssetInfo[]> {
  return new Promise((resolve) => {
    const input = document.createElement("input");
    input.type = "file";
    input.multiple = multiple;
    input.accept = "image/png,image/jpeg,image/tiff,image/webp,.tif,.tiff";
    input.onchange = async () => {
      const assets: AssetInfo[] = [];
      for (const file of Array.from(input.files ?? [])) {
        try {
          assets.push(await uploadAsset(file));
        } catch (error) {
          useApp.getState().notify(`${file.name}: ${(error as Error).message}`, "error");
        }
      }
      resolve(assets);
    };
    input.oncancel = () => resolve([]);
    input.click();
  });
}

/** Let the user choose one image file, upload it, and resolve with the stored asset (null if cancelled). */
export async function chooseImage(): Promise<AssetInfo | null> {
  return (await chooseImages(false))[0] ?? null;
}
