// GLSL for the live canvas. The blend modes and compositing formula mirror composite/blend.py and
// composite/compositor.py in the engine. Keep them in step. Colour is an effect (effects/<kind>/effect.glsl).

export const BLEND_INDEX: Record<string, number> = {
  normal: 0,
  multiply: 1,
  screen: 2,
  overlay: 3,
  soft_light: 4,
  hard_light: 5,
  add: 6,
  subtract: 7,
  difference: 8,
  darken: 9,
  lighten: 10,
  color_dodge: 11,
  color_burn: 12,
  hue: 13,
  saturation: 14,
  color: 15,
  luminosity: 16,
};

export const VERTEX = `#version 300 es
in vec2 aPos;
uniform vec2 uCenter;   // document point at the middle of the target
uniform vec2 uHalf;     // half the target's size in document units
out vec2 vDoc;
out vec2 vScreen;
void main() {
  vDoc = uCenter + vec2(aPos.x, -aPos.y) * uHalf;   // document y runs downwards
  vScreen = aPos * 0.5 + 0.5;
  gl_Position = vec4(aPos, 0.0, 1.0);
}`;

const BLEND_LIB = `
const float EPS = 1e-12;
float lum(vec3 c) { return dot(c, vec3(0.3, 0.59, 0.11)); }
float sat(vec3 c) { return max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b)); }
vec3 clipColor(vec3 c) {
  float l = lum(c);
  float n = min(c.r, min(c.g, c.b));
  float x = max(c.r, max(c.g, c.b));
  if (n < 0.0) c = l + (c - l) * l / max(l - n, EPS);
  if (x > 1.0) c = l + (c - l) * (1.0 - l) / max(x - l, EPS);
  return clamp(c, 0.0, 1.0);
}
vec3 setLum(vec3 c, float l) { return clipColor(c + (l - lum(c))); }
vec3 setSat(vec3 c, float s) {
  float mn = min(c.r, min(c.g, c.b));
  float rng = max(c.r, max(c.g, c.b)) - mn;
  return rng > 0.0 ? (c - mn) * s / max(rng, EPS) : vec3(0.0);
}
vec3 screenB(vec3 cb, vec3 cs) { return cb + cs - cb * cs; }
vec3 hardLight(vec3 cb, vec3 cs) { return mix(screenB(cb, 2.0 * cs - 1.0), cb * 2.0 * cs, step(cs, vec3(0.5))); }
vec3 softLight(vec3 cb, vec3 cs) {
  vec3 d = mix(sqrt(max(cb, 0.0)), ((16.0 * cb - 12.0) * cb + 4.0) * cb, step(cb, vec3(0.25)));
  return mix(cb + (2.0 * cs - 1.0) * (d - cb), cb - (1.0 - 2.0 * cs) * cb * (1.0 - cb), step(cs, vec3(0.5)));
}
float dodge1(float cb, float cs) { return cb <= 0.0 ? 0.0 : (cs >= 1.0 ? 1.0 : min(1.0, cb / max(1.0 - cs, EPS))); }
float burn1(float cb, float cs) { return cb >= 1.0 ? 1.0 : (cs <= 0.0 ? 0.0 : 1.0 - min(1.0, (1.0 - cb) / max(cs, EPS))); }
vec3 blend(int mode, vec3 cb, vec3 cs) {
  if (mode == 0) return cs;
  if (mode == 1) return cb * cs;
  if (mode == 2) return screenB(cb, cs);
  if (mode == 3) return hardLight(cs, cb);
  if (mode == 4) return softLight(cb, cs);
  if (mode == 5) return hardLight(cb, cs);
  if (mode == 6) return min(cb + cs, 1.0);
  if (mode == 7) return max(cb - cs, 0.0);
  if (mode == 8) return abs(cb - cs);
  if (mode == 9) return min(cb, cs);
  if (mode == 10) return max(cb, cs);
  if (mode == 11) return vec3(dodge1(cb.r, cs.r), dodge1(cb.g, cs.g), dodge1(cb.b, cs.b));
  if (mode == 12) return vec3(burn1(cb.r, cs.r), burn1(cb.g, cs.g), burn1(cb.b, cs.b));
  if (mode == 13) return setLum(setSat(cs, sat(cb)), lum(cb));
  if (mode == 14) return setLum(setSat(cb, sat(cs)), lum(cb));
  if (mode == 15) return setLum(cs, lum(cb));
  return setLum(cb, lum(cs));
}
`;

// Over a raster's own pixel grid (row 0 = the region's y0, as the engine's tensors): the layer's
// source and the effect passes are drawn here.
export const GRID_VERTEX = `#version 300 es
in vec2 aPos;
out vec2 vUv;
void main() {
  vUv = aPos * 0.5 + 0.5;
  gl_Position = vec4(aPos, 0.0, 1.0);
}`;

const SMOOTHED = `
// A picture between its pixels. Its colours are straight and black where it is see-through, so where
// alpha changes they are weighed by it: smoothed as they are, that black would ring every hard edge.
vec4 smoothed(sampler2D picture, vec2 uv) {
  vec4 plain = texture(picture, uv);
  if (plain.a <= 0.0 || plain.a >= 1.0) return plain; // all clear, or all opaque: nothing to weigh
  ivec2 last = textureSize(picture, 0) - 1;
  vec2 at = uv * vec2(last + 1) - 0.5;
  ivec2 p = ivec2(floor(at));
  vec2 f = at - floor(at);
  vec4 a = texelFetch(picture, clamp(p, ivec2(0), last), 0);
  vec4 b = texelFetch(picture, clamp(p + ivec2(1, 0), ivec2(0), last), 0);
  vec4 c = texelFetch(picture, clamp(p + ivec2(0, 1), ivec2(0), last), 0);
  vec4 d = texelFetch(picture, clamp(p + ivec2(1, 1), ivec2(0), last), 0);
  vec4 w = vec4((1.0 - f.x) * (1.0 - f.y), f.x * (1.0 - f.y), (1.0 - f.x) * f.y, f.x * f.y) * vec4(a.a, b.a, c.a, d.a);
  float alpha = w.x + w.y + w.z + w.w;
  return alpha > 0.0 ? vec4((a.rgb * w.x + b.rgb * w.y + c.rgb * w.z + d.rgb * w.w) / alpha, alpha) : vec4(0.0);
}
bool inside(vec2 uv) { return uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0; }
`;

// The stroke being drawn, wherever what is drawn now sits: a group may be drawn on a grid of its own.
const STROKE_LIB = `
uniform vec2 uScreenCenter; // the view: document point at the middle of the screen
uniform vec2 uScreenHalf;   // and half its size in document units
uniform sampler2D uStroke; // the brush stroke being drawn, as coverage in screen space
uniform int uStrokeMode;   // 0 none, 1 on the mask, 2 paint on the pixels, 3 erase pixels
uniform float uStrokeOpacity;
uniform float uStrokeValue;   // mask strokes: 0 hides, 1 reveals
uniform vec3 uStrokeColour;
${SMOOTHED}vec2 toScreen(vec2 doc) { return 0.5 + 0.5 * vec2(doc.x - uScreenCenter.x, uScreenCenter.y - doc.y) / uScreenHalf; }
// The stroke in progress: its coverage at a screen point (none off the screen).
float strokeCover(vec2 screen) {
  return uStrokeMode != 0 && inside(screen) ? texture(uStroke, screen).r * uStrokeOpacity : 0.0;
}
`;

// A layer's pixels before its mask and opacity: the raster with the stroke being drawn (layerSource).
const SOURCE_LIB = `
${STROKE_LIB}
uniform sampler2D uLayer;
uniform mat3 uUvDoc;       // layer texture coordinate -> document point
vec4 layerSource(vec2 uv) {
  vec2 doc = (uUvDoc * vec3(uv, 1.0)).xy;
  vec4 src = inside(uv) ? smoothed(uLayer, uv) : vec4(0.0);
  // The stroke in progress is applied here exactly as the engine will apply it on release, so
  // what is seen while drawing is what stays.
  float sc = strokeCover(toScreen(doc));
  if (uStrokeMode == 2) {
    float na = sc + src.a * (1.0 - sc);
    if (na > 0.0) src.rgb = (uStrokeColour * sc + src.rgb * src.a * (1.0 - sc)) / na;
    src.a = na;
  }
  if (uStrokeMode == 3) src.a *= 1.0 - sc;
  return src;
}
`;

// A layer's source, premultiplied, over its raster's pixel grid (with GRID_VERTEX): what its effects
// run on. uGridUv: grid -> layer texture coordinate, the same unless the layer has been placed anew.
export const SOURCE_FRAGMENT = `#version 300 es
precision highp float;
in vec2 vUv;
uniform mat3 uGridUv;
out vec4 outColor;
${BLEND_LIB}
${SOURCE_LIB}
void main() {
  vec4 src = layerSource((uGridUv * vec3(vUv, 1.0)).xy);
  outColor = vec4(src.rgb * src.a, src.a);
}`;

// A layer's raster, or its mask's, laid over a pixel grid (with GRID_VERTEX) with a finished stroke, fill
// or clear on it, as the engine will draw it: what the canvas goes on from until the engine's own arrives.
export const MARK_FRAGMENT = `#version 300 es
precision highp float;
in vec2 vUv;
uniform bool uMask;        // a mask's raster (one channel) rather than a layer's
uniform sampler2D uFrom;   // the raster so far
uniform mat3 uFromUv;      // grid -> its texture coordinate
uniform bool uHasFrom;
uniform sampler2D uWhole;  // the kept picture of the whole canvas, where that one does not reach
uniform mat3 uWholeUv;
uniform bool uHasWhole;
uniform float uEdge;       // what a mask holds past its raster,
uniform bool uExtend;      // or, with this, what it holds at the nearest point of its edge
uniform bool uInverted;    // the mask is shown inverted
uniform mat3 uGridDoc;     // grid -> document point
uniform vec2 uCanvasHalf;  // nothing marks past the canvas's edge
uniform int uMode;         // 0 nothing, 1 on the mask, 2 paint, 3 erase
uniform sampler2D uCover;  // how much of it each point takes (red channel), over uCoverView
uniform vec4 uCoverView;   // centre and half extent, in the document
uniform sampler2D uColours; // the colour at each point, when it is not all one
uniform bool uHasColours;
uniform vec3 uColour;
uniform float uValue;
uniform float uOpacity;
out vec4 outColor;
${SMOOTHED}
void main() {
  vec2 doc = (uGridDoc * vec3(vUv, 1.0)).xy;
  vec2 uv = (uFromUv * vec3(vUv, 1.0)).xy;
  vec2 wuv = (uWholeUv * vec3(vUv, 1.0)).xy;
  vec2 at = 0.5 + 0.5 * (doc - uCoverView.xy) / uCoverView.zw; // rows from the top
  bool on = uMode != 0 && inside(at) && all(lessThanEqual(abs(doc), uCanvasHalf));
  float cover = on ? texture(uCover, at).r * uOpacity : 0.0;
  vec4 paint = uHasColours && on ? texture(uColours, at) : vec4(uColour, 1.0);
  cover *= paint.a;
  if (uMask) {
    float m = uHasFrom && inside(uv) ? texture(uFrom, uv).r : uHasWhole && inside(wuv) ? texture(uWhole, wuv).r : uHasFrom && uExtend ? (uHasWhole ? texture(uWhole, wuv).r : texture(uFrom, uv).r) : uEdge;
    float value = uHasColours ? (paint.r + paint.g + paint.b) / 3.0 : uValue;
    outColor = vec4(mix(m, uInverted ? 1.0 - value : value, cover), 0.0, 0.0, 1.0);
    return;
  }
  vec4 src = uHasFrom && inside(uv) ? smoothed(uFrom, uv) : uHasWhole && inside(wuv) ? smoothed(uWhole, wuv) : vec4(0.0);
  if (uMode == 2) {
    float a = cover + src.a * (1.0 - cover);
    if (a > 0.0) src.rgb = (paint.rgb * cover + src.rgb * src.a * (1.0 - cover)) / a;
    src.a = a;
  }
  if (uMode == 3) src.a *= 1.0 - cover;
  outColor = src;
}`;

// How much a layer's or a group's own mask shows at a point (maskShown), the stroke being drawn on it included.
// Needs STROKE_LIB.
const MASK_LIB = `
uniform sampler2D uMask;
uniform mat3 uMaskUv;      // document point -> mask texture coordinate
uniform bool uHasMask;
uniform bool uMaskInvert;
uniform float uMaskEdge;   // what the mask holds past its raster,
uniform bool uMaskExtend;  // or, with this, what it holds at the nearest point of its edge
uniform sampler2D uWholeMask; // the kept picture of the whole mask, where that one does not reach
uniform mat3 uWholeMaskUv;
uniform bool uHasWholeMask;
float maskShown(vec2 doc) {
  float shown = 1.0;
  if (uHasMask) {
    vec2 muv = (uMaskUv * vec3(doc, 1.0)).xy;
    vec2 wmuv = (uWholeMaskUv * vec3(doc, 1.0)).xy;
    float m = inside(muv) ? texture(uMask, muv).r : uHasWholeMask && inside(wmuv) ? texture(uWholeMask, wmuv).r : uMaskExtend ? (uHasWholeMask ? texture(uWholeMask, wmuv).r : texture(uMask, muv).r) : uMaskEdge;
    shown = uMaskInvert ? 1.0 - m : m;
  }
  if (uStrokeMode == 1) shown = mix(shown, uStrokeValue, strokeCover(toScreen(doc)));
  return shown;
}
const vec4 WASH = vec4(1.0, 0.1, 0.08, 0.62); // over what a mask hides, while it is painted: a red, and how strong
`;

// One layer over the backdrop accumulated so far.
export const LAYER_FRAGMENT = `#version 300 es
precision highp float;
in vec2 vDoc;
in vec2 vScreen;
uniform sampler2D uBackdrop;
uniform mat3 uLayerUv;     // document point -> layer texture coordinate
uniform sampler2D uClip;   // the layer this one is clipped to, drawn alone, in screen space
uniform bool uHasClip;
uniform bool uMaskOnly;    // draw the layer's mask itself, in grey
uniform bool uMaskOverlay; // draw the layer unmasked, tinted red where its mask hides it
uniform bool uFromEffects; // uLayer is the layer after its effects: premultiplied, strokes in
uniform bool uOfGroup;     // uLayer is what a group holds, on the very pixels being drawn
uniform float uOpacity;
uniform int uBlend;
// The kept picture of the whole canvas (and of the mask), drawn where the raster on show does not
// reach after the view moved, until the new one arrives: no empty bands in the meantime.
uniform sampler2D uWhole;
uniform mat3 uWholeUv;
uniform bool uHasWhole;
out vec4 outColor;
${BLEND_LIB}
${SOURCE_LIB}
${MASK_LIB}
void main() {
  vec4 back = texture(uBackdrop, vScreen);
  vec3 cb = back.rgb;
  float ab = back.a;

  vec2 uv = (uLayerUv * vec3(vDoc, 1.0)).xy;
  vec3 cs;
  float as;
  if (uOfGroup) {
    vec4 all = texelFetch(uLayer, ivec2(gl_FragCoord.xy), 0);
    cs = all.rgb;
    as = all.a * uOpacity;
  } else if (uFromEffects) {
    vec4 fx = inside(uv) ? texture(uLayer, uv) : vec4(0.0);
    cs = fx.a > 1e-8 ? clamp(fx.rgb / fx.a, 0.0, 1.0) : vec3(0.0); // float targets can overshoot
    as = fx.a * uOpacity;
  } else {
    vec4 src = layerSource(uv);
    if (uHasWhole && !inside(uv)) {
      vec2 wuv = (uWholeUv * vec3(vDoc, 1.0)).xy;
      if (inside(wuv)) src = smoothed(uWhole, wuv);
    }
    cs = src.rgb;
    as = src.a * uOpacity;
  }
  float shown = maskShown(vDoc); // the layer's own mask
  if (uMaskOnly) { outColor = vec4(vec3(shown), 1.0); return; }
  if (uMaskOverlay) {
    // the whole layer, with what its mask hides washed in red: see the picture and the mask at once
    cs = mix(cs, WASH.rgb, WASH.a * (1.0 - shown));
    shown = 1.0;
  }
  if (uHasClip) shown *= texture(uClip, vScreen).a;
  as *= shown;

  vec3 cm = (1.0 - ab) * cs + ab * blend(uBlend, cb, cs);
  float ao = as + ab * (1.0 - as);
  vec3 co = ao > 0.0 ? (as * cm + (1.0 - as) * ab * cb) / max(ao, 1e-8) : vec3(0.0);
  outColor = vec4(co, ao);
}`;

// A Pass through group with an opacity or a mask: the backdrop goes part of the way to what the group's members
// made of it, on premultiplied colour (the engine's `_mixed`).
export const MIX_FRAGMENT = `#version 300 es
precision highp float;
in vec2 vDoc;
uniform sampler2D uBefore;
uniform sampler2D uAfter;
uniform float uOpacity;
uniform bool uMaskOverlay; // the whole group, washed in red where its mask hides it
uniform sampler2D uCover;  // then: the group's members by themselves, for where there is anything to wash
out vec4 outColor;
${STROKE_LIB}
${MASK_LIB}
void main() {
  ivec2 at = ivec2(gl_FragCoord.xy);
  vec4 before = texelFetch(uBefore, min(at, textureSize(uBefore, 0) - 1), 0); // one clear pixel when there is nothing under it
  vec4 after = texelFetch(uAfter, at, 0);
  float shown = maskShown(vDoc);
  float amount = uOpacity * (uMaskOverlay ? 1.0 : shown);
  float ao = mix(before.a, after.a, amount);
  vec3 co = ao > 0.0 ? mix(before.rgb * before.a, after.rgb * after.a, amount) / max(ao, 1e-8) : vec3(0.0);
  if (uMaskOverlay) co = mix(co, WASH.rgb, WASH.a * (1.0 - shown) * texelFetch(uCover, at, 0).a);
  outColor = vec4(co, ao);
}`;

// What a group holds, as its effects take it: premultiplied, on the same pixels.
export const PREMULTIPLY_FRAGMENT = `#version 300 es
precision highp float;
uniform sampler2D uPicture;
out vec4 outColor;
void main() {
  vec4 c = texelFetch(uPicture, ivec2(gl_FragCoord.xy), 0);
  outColor = vec4(c.rgb * c.a, c.a);
}`;

// The finished composite over the canvas background (or a checkerboard), with the surround dimmed.
export const PRESENT_FRAGMENT = `#version 300 es
precision highp float;
in vec2 vDoc;
in vec2 vScreen;
uniform sampler2D uComposite;
uniform vec2 uCanvasHalf;    // (aspect, 1)
uniform vec3 uWell;
uniform vec3 uCheckA;
uniform vec3 uCheckB;
uniform vec3 uBackground;
uniform bool uHasBackground;
uniform float uCheckSize;    // in device pixels
uniform bool uRaw;           // parity checks: output the straight-alpha composite untouched
out vec4 outColor;
void main() {
  vec4 c = texture(uComposite, vScreen);
  if (uRaw) { outColor = c; return; }
  if (abs(vDoc.x) > uCanvasHalf.x || abs(vDoc.y) > uCanvasHalf.y) { outColor = vec4(uWell, 1.0); return; }
  vec3 under = uBackground;
  if (!uHasBackground) {
    vec2 cell = floor(gl_FragCoord.xy / uCheckSize);
    under = mod(cell.x + cell.y, 2.0) < 1.0 ? uCheckA : uCheckB;
  }
  outColor = vec4(c.rgb * c.a + under * (1.0 - c.a), 1.0);
}`;
