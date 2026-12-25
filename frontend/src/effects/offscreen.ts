// One offscreen WebGL2 canvas for the whole app: every small picture of a layer (the layer list,
// the Train and Layer tabs, preset and variation tiles, the Effects tab and its picker) runs the
// layer's effects here, with the same EffectRunner and shaders as the canvas, so none of them shows
// the layer differently from it.
import type { Effect, EffectSpec, Region, Transform } from "../protocol";
import { useApp } from "../state/store";
import { EffectFailed, EffectRunner } from "./runner";

type Offscreen = { gl: WebGL2RenderingContext; runner: EffectRunner; buffers: Map<string, Buffers> };

let shared: Offscreen | null = null;
let unavailable = false;

/** The app's one offscreen WebGL2 canvas and its effect runner; null where there is no WebGL2. */
export function offscreenRunner(): Offscreen | null {
  if (shared && !shared.gl.isContextLost()) return shared;
  if (unavailable || typeof document === "undefined") return null;
  const gl = document.createElement("canvas").getContext("webgl2", { antialias: false, alpha: true, premultipliedAlpha: false });
  if (!gl) {
    unavailable = true;
    return null;
  }
  // the runner draws a full-screen strip from attribute 0
  gl.bindVertexArray(gl.createVertexArray());
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.pixelStorei(gl.PACK_ALIGNMENT, 1);
  gl.disable(gl.BLEND);
  gl.disable(gl.DEPTH_TEST);
  shared = { gl, runner: new EffectRunner(gl), buffers: new Map() };
  straight.delete(gl);
  return shared;
}

// premultiplied (the runner's output) back to straight alpha, as the canvas's layer pass does
const STRAIGHT_VERTEX = `#version 300 es
in vec2 aPos;
out vec2 vUv;
void main() { gl_Position = vec4(aPos, 0.0, 1.0); vUv = aPos * 0.5 + 0.5; }`;
const STRAIGHT_FRAGMENT = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uIn;
out vec4 outColor;
void main() {
  vec4 p = texture(uIn, vUv);
  outColor = p.a > 1e-8 ? vec4(p.rgb / p.a, p.a) : vec4(0.0);
}`;
const straight = new Map<WebGL2RenderingContext, WebGLProgram>();

function straightProgram(gl: WebGL2RenderingContext): WebGLProgram {
  const known = straight.get(gl);
  if (known) return known;
  const program = gl.createProgram()!;
  for (const [type, src] of [[gl.VERTEX_SHADER, STRAIGHT_VERTEX], [gl.FRAGMENT_SHADER, STRAIGHT_FRAGMENT]] as const) {
    const s = gl.createShader(type)!;
    gl.shaderSource(s, src);
    gl.compileShader(s);
    gl.attachShader(program, s);
    gl.deleteShader(s);
  }
  gl.bindAttribLocation(program, 0, "aPos");
  gl.linkProgram(program);
  straight.set(gl, program);
  return program;
}

/** What one picture size needs, kept for the next picture of that size: the float input texture
 *  and its upload buffer, the byte texture and framebuffer the result is read back from. */
type Buffers = { input: WebGLTexture; premul: Float32Array; bytes: WebGLTexture; fbo: WebGLFramebuffer; result: Uint8Array };
const KEEP_SIZES = 8; // the layer list, the tabs, the tiles: a few sizes at a time

function buffersFor(off: Offscreen, width: number, height: number): Buffers {
  const { gl, buffers } = off;
  const key = `${width}x${height}`;
  const known = buffers.get(key);
  if (known) {
    buffers.delete(key); // most recently used last
    buffers.set(key, known);
    return known;
  }
  const texture = (internal: number, format: number, type: number) => {
    const tex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, internal, width, height, 0, format, type, null);
    for (const [name, value] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, name, value);
    return tex;
  };
  const input = texture(gl.RGBA16F, gl.RGBA, gl.FLOAT);
  const bytes = texture(gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE);
  const fbo = gl.createFramebuffer()!;
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, bytes, 0);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  const made: Buffers = { input, premul: new Float32Array(width * height * 4), bytes, fbo, result: new Uint8Array(width * height * 4) };
  buffers.set(key, made);
  while (buffers.size > KEEP_SIZES) {
    const [oldest, old] = buffers.entries().next().value as [string, Buffers];
    buffers.delete(oldest);
    gl.deleteFramebuffer(old.fbo);
    gl.deleteTexture(old.bytes);
    gl.deleteTexture(old.input);
  }
  return made;
}

/**
 * `pixels` (RGBA8, straight alpha, as the engine drew them) with `stack` run over them, as
 * straight-alpha RGBA8 rows in the same order. `region` is the pixels' part of the canvas and
 * `transform` the layer placement they were rendered under, `short` the canvas's short side: effect
 * sizes are resolved against them, so a blur looks the same, relative to the picture, at any
 * picture size. Null when there is no WebGL2 here.
 */
export function runEffects(pixels: Uint8ClampedArray, width: number, height: number, stack: Effect[], region: Region, transform: Transform, short: number, catalogue: Record<string, EffectSpec> = useApp.getState().effectCatalogue, origin?: readonly number[]): Uint8ClampedArray<ArrayBuffer> | null {
  const off = offscreenRunner();
  return off ? runEffectsOn(off, pixels, width, height, stack, region, transform, short, catalogue, origin) : null;
}

/** runEffects on a given offscreen context. Its textures and framebuffer are kept for each size. */
export function runEffectsOn(off: Offscreen, pixels: Uint8ClampedArray, width: number, height: number, stack: Effect[], region: Region, transform: Transform, short: number, catalogue: Record<string, EffectSpec>, origin?: readonly number[]): Uint8ClampedArray<ArrayBuffer> {
  const { gl, runner } = off;
  runner.setCatalogue(catalogue);
  const b = buffersFor(off, width, height);
  // premultiplied, in floats: the canvas's source pass writes a float target too
  const premul = b.premul;
  for (let i = 0; i < premul.length; i += 4) {
    const a = pixels[i + 3] / 255;
    premul[i] = (pixels[i] / 255) * a;
    premul[i + 1] = (pixels[i + 1] / 255) * a;
    premul[i + 2] = (pixels[i + 2] / 255) * a;
    premul[i + 3] = a;
  }
  gl.bindTexture(gl.TEXTURE_2D, b.input);
  gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, width, height, gl.RGBA, gl.FLOAT, premul);
  let out: WebGLTexture = b.input;
  try {
    for (;;) {
      try {
        out = runner.run(b.input, width, height, stack, region, transform, short, origin);
        break;
      } catch (e) {
        // that effect's shader failed here: the runner leaves it out from now on, as the canvas does
        if (!(e instanceof EffectFailed)) throw e;
      }
    }
    // to straight-alpha bytes
    gl.bindFramebuffer(gl.FRAMEBUFFER, b.fbo);
    gl.viewport(0, 0, width, height);
    const program = straightProgram(gl);
    gl.useProgram(program);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, out);
    gl.uniform1i(gl.getUniformLocation(program, "uIn"), 0);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, b.result); // row 0 is the pixels' row 0
    return new Uint8ClampedArray(b.result); // a copy: the buffer is used again by the next picture of this size
  } finally {
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    if (out !== b.input) runner.release(out);
  }
}
