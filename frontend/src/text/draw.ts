// Draw a text layer in the page, with the same face and layout the engine draws it with
// (text/render.py), so the picture shown while typing is the one that comes back.
import type { Affine, TextLayer } from "../protocol";
import type { Layout } from "./layout";
import { cssFamily } from "./fonts";

/** "#rrggbb" or "#rrggbbaa" -> css colour without alpha, and the alpha. */
export function splitColour(hex: string): [string, number] {
  const h = hex.replace("#", "");
  return [`#${h.slice(0, 6)}`, h.length >= 8 ? parseInt(h.slice(6, 8), 16) / 255 : 1];
}

/** Forced styles, as the engine draws them (text/render.py): the same numbers. */
export const BOLD_EM = 0.02; // every outline grows by this much of the em, each side
export const ITALIC_SLANT = Math.tan((12 * Math.PI) / 180); // how far the top leans, per unit of height

const blank = (ch: string) => /^\s$/u.test(ch);

function scratch(width: number, height: number): CanvasRenderingContext2D {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  return canvas.getContext("2d")!;
}

/**
 * Draw `layer` laid out as `lay` with face `faceId` into a width x height RGBA picture; `m` takes
 * text pixels to the picture's pixels. Returns straight-alpha RGBA bytes, as the engine sends.
 */
export function drawText(layer: TextLayer, lay: Layout, faceId: string, m: Affine, width: number, height: number): Uint8Array {
  const f = Math.sqrt(Math.abs(m[0] * m[3] - m[1] * m[2])) || 1; // picture pixels per text pixel
  const turn: [number, number, number, number] = [m[0] / f, m[1] / f, m[2] / f, m[3] / f];
  const squeeze = layer.hscale / layer.vscale;
  const emPx = lay.size * layer.vscale * f;
  const font = `${emPx}px "${cssFamily(faceId)}"`;
  const br = layer.bold && emPx * BOLD_EM >= 0.02 ? emPx * BOLD_EM : 0;
  const lean = layer.italic ? ITALIC_SLANT : 0;
  const rules = layer.underline ? lay.rules : [];
  const glyphs = lay.glyphs.filter((g) => !blank(g.ch));
  const each = (ctx: CanvasRenderingContext2D, draw: (ch: string) => void) => {
    ctx.font = font;
    ctx.textBaseline = "alphabetic";
    ctx.textAlign = "left";
    (ctx as CanvasRenderingContext2D & { fontKerning: string }).fontKerning = "none";
    ctx.lineJoin = "round";
    for (const g of glyphs) {
      // the glyph's origin in the picture, then its own size there (squeezed for horizontal scale)
      const x = m[0] * g.x + m[2] * g.y + m[4];
      const y = m[1] * g.x + m[3] * g.y + m[5];
      const a = turn[0] * squeeze;
      const b = turn[1] * squeeze;
      // the lean is in the glyph's own frame, before the squeeze, as the engine leans it
      ctx.setTransform(a, b, turn[2] - lean * a, turn[3] - lean * b, x, y);
      draw(g.ch);
    }
    ctx.setTransform(1, 0, 0, 1, 0, 0);
  };
  const out = scratch(width, height);
  const [fill, fillAlpha] = splitColour(layer.color);
  const w = layer.stroke_width * f;

  /** Every letter and rule grown by `dg` (the rules by `dg - br`: only the letters are emboldened);
   * a negative amount shrinks them. In one colour. */
  const shape = (dg: number, colour: string): HTMLCanvasElement => {
    const grown = (d: number, paint: (ctx: CanvasRenderingContext2D, stroke: boolean) => void) => {
      const ctx = scratch(width, height);
      ctx.fillStyle = colour;
      ctx.strokeStyle = colour;
      paint(ctx, false);
      if (d !== 0) {
        ctx.lineWidth = 2 * Math.abs(d);
        if (d < 0) ctx.globalCompositeOperation = "destination-out";
        paint(ctx, true);
      }
      return ctx.canvas;
    };
    const parts = [
      grown(dg, (ctx, stroke) => each(ctx, (ch) => (stroke ? ctx.strokeText(ch, 0, 0) : ctx.fillText(ch, 0, 0)))),
    ];
    if (rules.length) {
      const dr = dg - br;
      parts.push(
        grown(dr, (ctx, stroke) => {
          const lw = ctx.lineWidth;
          ctx.setTransform(m[0], m[1], m[2], m[3], m[4], m[5]);
          ctx.lineWidth = lw / f; // the line is measured in picture pixels, drawn in text pixels
          ctx.lineJoin = "round";
          for (const [x0, x1, top, bottom] of rules) (stroke ? ctx.strokeRect : ctx.fillRect).call(ctx, x0, top, x1 - x0, bottom - top);
          ctx.setTransform(1, 0, 0, 1, 0, 0);
        }),
      );
    }
    if (parts.length === 1) return parts[0];
    parts[0].getContext("2d")!.drawImage(parts[1], 0, 0);
    return parts[0];
  };
  const minus = (a: HTMLCanvasElement, b: HTMLCanvasElement) => {
    const ctx = a.getContext("2d")!;
    ctx.globalCompositeOperation = "destination-out";
    ctx.drawImage(b, 0, 0);
    ctx.globalCompositeOperation = "source-over";
    return a;
  };

  if (w <= 0.02) {
    out.globalAlpha = fillAlpha;
    out.drawImage(shape(br, fill), 0, 0);
  } else {
    const [stroke, strokeAlpha] = splitColour(layer.stroke_color);
    if (layer.stroke_position === "outside") {
      out.globalAlpha = strokeAlpha;
      out.drawImage(shape(br + w, stroke), 0, 0); // the band and everything inside it, under the fill
      out.globalAlpha = fillAlpha;
      out.drawImage(shape(br, fill), 0, 0);
    } else {
      // the band lies across the edge (centre) or inside it (the whole width), over the fill
      const band =
        layer.stroke_position === "center"
          ? minus(shape(br + w / 2, stroke), shape(br - w / 2, stroke))
          : minus(shape(br, stroke), shape(br - w, stroke));
      out.globalAlpha = fillAlpha;
      out.drawImage(shape(br, fill), 0, 0);
      out.globalAlpha = strokeAlpha;
      out.drawImage(band, 0, 0);
    }
  }
  return new Uint8Array(out.getImageData(0, 0, width, height).data.buffer);
}
