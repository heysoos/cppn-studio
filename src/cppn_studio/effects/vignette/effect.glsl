//@pass
uniform vec2 p_centre;
uniform float p_amount;
uniform float p_radius;
uniform float p_softness;
vec4 effect() {
    vec4 px = at(vPx);
    vec2 q = vPx - p_centre;
    float d = sqrt(dot(q, q) + 1e-20);
    float lo = p_radius * (1.0 - p_softness);
    float dark;
    if (p_radius - lo <= 0.0) {
        dark = d >= p_radius ? 1.0 : 0.0;
    } else {
        float t = clamp((d - lo) / (p_radius - lo), 0.0, 1.0);
        dark = t * t * (3.0 - 2.0 * t);
    }
    return vec4(px.rgb * (1.0 - p_amount * dark), px.a);
}
