//@pass
uniform vec3 p_colour;
uniform float p_range;
uniform float p_falloff;
vec4 effect() {
    vec4 c = at(vPx);
    vec3 rgb = c.rgb / max(c.a, 1e-6);
    vec3 diff = abs(rgb - p_colour);
    float d = max(diff.r, max(diff.g, diff.b));
    float t;
    if (p_falloff <= 0.0) {
        t = d >= p_range ? 1.0 : 0.0;
    } else {
        float x = clamp((d - p_range) / p_falloff, 0.0, 1.0);
        t = x * x * (3.0 - 2.0 * x);
    }
    vec3 o = clamp((rgb - p_colour * (1.0 - t)) / max(t, 1e-4), 0.0, 1.0);
    return vec4(o * t * c.a, t * c.a);
}
