// The art past the canvas's edges, while the canvas box is open: one picture from the engine, made anew once the
// view or the document has settled, rough first and then sharp.
import type { Rect } from "./box";

export type Still = { box: Rect; picture: ImageBitmap };

const SETTLE_MS = 120;
const AGAIN_MS = 250;
const MOST = 2048; // pixels along its long side
const ROOM = 0.25; // how much more than the view it takes in, on each side

export class Surroundings {
  still: Still | null = null;
  private asked = "";
  private timer = 0;
  private turn = 0;

  constructor(private readonly changed: () => void) {}

  /** The view, in canvas pixels, at `density` picture pixels each; `key` changes when the art does. */
  want(view: Rect, density: number, key: string): void {
    const want = JSON.stringify([key, Math.round(view.x), Math.round(view.y), Math.round(view.w), Math.round(view.h), density]);
    if (want === this.asked) return;
    this.asked = want;
    const box = { x: Math.floor(view.x - view.w * ROOM), y: Math.floor(view.y - view.h * ROOM), w: Math.ceil(view.w * (1 + 2 * ROOM)), h: Math.ceil(view.h * (1 + 2 * ROOM)) };
    const k = Math.min(density, MOST / Math.max(box.w, box.h));
    const turn = ++this.turn;
    window.clearTimeout(this.timer);
    this.timer = window.setTimeout(() => void this.fetch(turn, box, [k / 4, k]), this.still ? SETTLE_MS : 0);
  }

  private async fetch(turn: number, box: Rect, densities: number[]): Promise<void> {
    for (const [n, k] of densities.entries()) {
      const [width, height] = [Math.max(1, Math.round(box.w * k)), Math.max(1, Math.round(box.h * k))];
      try {
        const reply = await fetch(`/api/surroundings?x=${box.x}&y=${box.y}&w=${box.w}&h=${box.h}&width=${width}&height=${height}`);
        if (turn !== this.turn) return;
        if (reply.status === 409) {
          this.timer = window.setTimeout(() => void this.fetch(turn, box, densities.slice(n)), AGAIN_MS);
          return;
        }
        if (!reply.ok) return;
        const picture = await createImageBitmap(await reply.blob());
        if (turn !== this.turn) return picture.close();
        this.still?.picture.close();
        this.still = { box, picture };
        this.changed();
      } catch {
        return; // the engine is away: the box works without it
      }
    }
  }

  drop(): void {
    window.clearTimeout(this.timer);
    this.turn++;
    this.asked = "";
    this.still?.picture.close();
    this.still = null;
  }
}
