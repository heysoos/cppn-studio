//@pass
// The curves as a 257 x 2 lookup table: row 0 the r, g, b and a curves, row 1 the All curve (in red).
uniform sampler2D p_curves;
uniform vec2 p_curves_all;      // the All curve's 2^exposure and contrast
uniform float p_curves_all_on;  // the All curve has levels or points
uniform vec4 p_curves_exposure; // r, g, b, a: 2^exposure
uniform vec4 p_curves_contrast;
uniform vec4 p_curves_on;       // r, g, b, a have levels or points
vec4 lut(float v, float row) { return texture(p_curves, vec2((clamp(v, 0.0, 1.0) * 256.0 + 0.5) / 257.0, row)); }
vec4 effect() {
    vec4 p = at(vPx);
    float a = p.a;
    vec3 c = p.rgb / max(a, 1e-6);
    c = (c * p_curves_all.x - 0.5) * (1.0 + p_curves_all.y) + 0.5;
    if (p_curves_all_on > 0.5) c = vec3(lut(c.r, 0.75).r, lut(c.g, 0.75).r, lut(c.b, 0.75).r);
    c = (c * p_curves_exposure.rgb - 0.5) * (1.0 + p_curves_contrast.rgb) + 0.5;
    if (p_curves_on.r > 0.5) c.r = lut(c.r, 0.25).r;
    if (p_curves_on.g > 0.5) c.g = lut(c.g, 0.25).g;
    if (p_curves_on.b > 0.5) c.b = lut(c.b, 0.25).b;
    float a2 = (a * p_curves_exposure.a - 0.5) * (1.0 + p_curves_contrast.a) + 0.5;
    if (p_curves_on.a > 0.5) a2 = lut(a2, 0.25).a;
    a2 = clamp(a2, 0.0, 1.0);
    return vec4(clamp(c, 0.0, 1.0) * a2, a2);
}
