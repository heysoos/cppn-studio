// Runs a layer's effects on the GPU: the live canvas's twin of the engine's registry.apply_stack.
// Each pass is the effect's GLSL (prelude included) drawn over the raster's pixel grid, reading the
// previous pass as uIn and the effect's input as uOrig. Row 0 of every texture here is row 0 of
// the engine's raster (the region's y0): vPx is (column, row) + 0.5, as in the engine's tensors.
import type { Affine, Effect, EffectSpec, Layer, Region, Transform } from "../protocol";
import { fromAffine, invert } from "../gl/affine";
import { resolveParams, type Lut, type Uniforms } from "./space";

export type PassStep = { kind: string; pass: number };
export type Target = { fbo: WebGLFramebuffer; tex: WebGLTexture; width: number; height: number };

/**
 * The passes to draw, in order: every pass of each enabled effect the catalogue knows, leaving
 * out the kinds in `failed` (their shader did not compile here).
 */
export function planPasses(stack: Effect[], catalogue: Record<string, EffectSpec>, failed: ReadonlySet<string> = new Set()): PassStep[] {
  return stack.flatMap((e) => {
    const spec = e.enabled && !failed.has(e.kind) ? catalogue[e.kind] : undefined;
    return spec ? spec.passes.map((_, pass) => ({ kind: e.kind, pass })) : [];
  });
}

/** The layer placement a raster was rendered under, from its document -> layer affine. */
export function transformOf(toLocal: Affine): Transform {
  return fromAffine(invert(toLocal)); // layer -> document: rotation * stretch, then the offset
}

/**
 * What a layer's effect output is made from: its raster, its effects, and the strokes painted on
 * its pixels (null when none). Opacity, blend, mask and the rest come later.
 */
export function effectKey(layer: Layer, rasterSerial: number, strokes: unknown): string {
  return JSON.stringify([rasterSerial, layer.effects, layer.effects_on, strokes]);
}

/** A pass's shader did not compile or link: that effect is left out from now on. */
export class EffectFailed extends Error {
  constructor(readonly kind: string, message: string) {
    super(message);
  }
}

const EFFECT_VERTEX = `#version 300 es
in vec2 aPos;
uniform vec2 uSize;
out vec2 vPx;
void main() { gl_Position = vec4(aPos, 0.0, 1.0); vPx = (aPos * 0.5 + 0.5) * uSize; }`;

/** Free targets kept for reuse, of any size; more than this and the oldest are deleted. */
const KEEP_FREE = 4;
/** Lookup tables (curves) kept, by their key; more than this and the oldest are deleted. */
const KEEP_LUTS = 8;
/** Lookup tables are bound from this texture unit up: 0 and 1 are uIn and uOrig. */
const LUT_UNIT = 2;

type Pass = { program: WebGLProgram; uniforms: Map<string, { loc: WebGLUniformLocation; type: number }> };

export class EffectRunner {
  private catalogue: Record<string, EffectSpec> = {};
  private readonly passes = new Map<string, Pass>();
  private free: Target[] = [];
  private readonly leased = new Map<WebGLTexture, Target>();
  private readonly float: boolean;
  private readonly broken = new Set<string>();
  private readonly luts = new Map<string, WebGLTexture>();
  /** Kinds whose shader failed to compile or link, left out of every run. */
  get failed(): ReadonlySet<string> {
    return this.broken;
  }

  constructor(private readonly gl: WebGL2RenderingContext) {
    this.float = !!gl.getExtension("EXT_color_buffer_float");
  }

  setCatalogue(c: Record<string, EffectSpec>): void {
    if (c === this.catalogue) return;
    this.catalogue = c;
    for (const p of this.passes.values()) this.gl.deleteProgram(p.program);
    this.passes.clear();
  }

  /** A target of this size, yours until `release(target.tex)`. */
  target(width: number, height: number): Target {
    const gl = this.gl;
    const i = this.free.findIndex((t) => t.width === width && t.height === height);
    let t: Target;
    if (i >= 0) {
      t = this.free.splice(i, 1)[0];
    } else {
      const tex = gl.createTexture()!;
      gl.bindTexture(gl.TEXTURE_2D, tex);
      if (this.float) gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, width, height, 0, gl.RGBA, gl.HALF_FLOAT, null);
      else gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      for (const [name, value] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, name, value);
      const fbo = gl.createFramebuffer()!;
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      t = { fbo, tex, width, height };
    }
    this.leased.set(t.tex, t);
    return t;
  }

  /** Give back a texture from `target` or `run`. */
  release(tex: WebGLTexture): void {
    const t = this.leased.get(tex);
    if (!t) return;
    this.leased.delete(tex);
    this.free.push(t);
    while (this.free.length > KEEP_FREE) {
      const old = this.free.shift()!;
      this.gl.deleteFramebuffer(old.fbo);
      this.gl.deleteTexture(old.tex);
    }
  }

  private pass(kind: string, index: number): Pass | null {
    const id = `${kind}:${index}`;
    const known = this.passes.get(id);
    if (known) return known;
    const source = this.catalogue[kind]?.passes[index];
    if (!source) return null;
    const gl = this.gl;
    const shaders: WebGLShader[] = [];
    const program = gl.createProgram()!;
    const fail = (log: string | null): never => {
      for (const s of shaders) gl.deleteShader(s);
      gl.deleteProgram(program);
      this.broken.add(kind);
      console.warn(`effect ${id} is left out: its shader failed: ${log}`);
      throw new EffectFailed(kind, `effect ${id}: ${log}`);
    };
    for (const [type, src] of [[gl.VERTEX_SHADER, EFFECT_VERTEX], [gl.FRAGMENT_SHADER, source]] as const) {
      const s = gl.createShader(type)!;
      shaders.push(s);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) fail(gl.getShaderInfoLog(s));
      gl.attachShader(program, s);
    }
    gl.bindAttribLocation(program, 0, "aPos");
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) fail(gl.getProgramInfoLog(program));
    for (const s of shaders) {
      gl.detachShader(program, s);
      gl.deleteShader(s); // the linked program keeps what it needs
    }
    const uniforms = new Map<string, { loc: WebGLUniformLocation; type: number }>();
    const count = gl.getProgramParameter(program, gl.ACTIVE_UNIFORMS) as number;
    for (let i = 0; i < count; i++) {
      const info = gl.getActiveUniform(program, i)!;
      uniforms.set(info.name, { loc: gl.getUniformLocation(program, info.name)!, type: info.type });
    }
    const pass = { program, uniforms };
    this.passes.set(id, pass);
    return pass;
  }

  /** A lookup table's texture: RGBA16F, linear, made once per key. */
  private lut(table: Lut): WebGLTexture {
    const known = this.luts.get(table.key);
    if (known) {
      this.luts.delete(table.key); // most recently used goes last
      this.luts.set(table.key, known);
      return known;
    }
    const gl = this.gl;
    const tex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, table.width, table.height, 0, gl.RGBA, gl.FLOAT, table.data);
    for (const [name, value] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, name, value);
    this.luts.set(table.key, tex);
    while (this.luts.size > KEEP_LUTS) {
      const [oldest, old] = this.luts.entries().next().value as [string, WebGLTexture];
      this.luts.delete(oldest);
      gl.deleteTexture(old);
    }
    return tex;
  }

  private setUniforms(pass: Pass, values: Uniforms): void {
    const gl = this.gl;
    let unit = LUT_UNIT;
    for (const [name, value] of Object.entries(values)) {
      const u = pass.uniforms.get(name);
      if (!u) continue; // the compiler dropped an unused uniform
      if (!Array.isArray(value) && typeof value === "object") {
        const tex = this.lut(value);
        gl.activeTexture(gl.TEXTURE0 + unit);
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.uniform1i(u.loc, unit++);
        continue;
      }
      const v = Array.isArray(value) ? value : [value];
      const ints = [gl.SAMPLER_2D, gl.INT, gl.BOOL, gl.INT_VEC2, gl.BOOL_VEC2, gl.INT_VEC3, gl.BOOL_VEC3, gl.INT_VEC4, gl.BOOL_VEC4].includes(u.type as never);
      const fns = ints ? [gl.uniform1iv, gl.uniform2iv, gl.uniform3iv, gl.uniform4iv] : [gl.uniform1fv, gl.uniform2fv, gl.uniform3fv, gl.uniform4fv];
      fns[v.length - 1].call(gl, u.loc, ints ? v.map(Math.round) : v);
    }
  }

  /**
   * Run the enabled effects of `stack` over `input` (premultiplied RGBA of `region`'s pixels,
   * rendered with the placement `toLocal`, on a canvas whose short side is `short`; a texture from `target`). Returns a premultiplied
   * texture of the same size, owned by the runner, `input` itself if no pass ran: hand it back
   * with `release` when done with it. Changes the bound framebuffer, program, viewport and
   * texture units 0 and 1 (and 2 up for an effect with a lookup table); unit 0 is left active.
   */
  run(input: WebGLTexture, width: number, height: number, stack: Effect[], region: Region, toLocal: Affine, short: number): WebGLTexture {
    const gl = this.gl;
    const transform = transformOf(toLocal);
    let current = null as Target | null; // null: still the input
    const texOf = (t: Target | null) => (t ? t.tex : input);
    gl.viewport(0, 0, width, height);
    for (const effect of stack) {
      const spec = effect.enabled && !this.broken.has(effect.kind) ? this.catalogue[effect.kind] : undefined;
      if (!spec) continue;
      const uniforms = resolveParams(spec, effect.params, region, transform, short);
      const orig: Target | null = current;
      for (let i = 0; i < spec.passes.length; i++) {
        let pass: Pass | null;
        try {
          pass = this.pass(effect.kind, i);
        } catch (e) {
          // give back what this run holds; the caller's input stays theirs
          if (current) this.release(current.tex);
          if (orig && orig !== current) this.release(orig.tex);
          throw e;
        }
        if (!pass) continue;
        const out = this.target(width, height);
        gl.bindFramebuffer(gl.FRAMEBUFFER, out.fbo);
        gl.useProgram(pass.program);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, texOf(current));
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, texOf(orig));
        this.setUniforms(pass, { uIn: 0, uOrig: 1, uSize: [width, height], ...uniforms });
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
        if (current && current !== orig) this.release(current.tex);
        current = out;
      }
      if (orig && orig !== current) this.release(orig.tex);
    }
    gl.activeTexture(gl.TEXTURE0);
    if (!current) return input; // nothing ran
    return current.tex;
  }
}
