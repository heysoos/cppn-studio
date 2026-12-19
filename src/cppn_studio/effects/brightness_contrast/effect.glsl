//@pass
uniform float p_brightness;
uniform float p_contrast;
vec4 effect() {
    vec4 px = at(vPx);
    float a = px.a;
    vec3 c = px.rgb / max(a, 1e-6);
    c = clamp((c - 0.5) * pow(4.0, p_contrast) + 0.5 + 0.5 * p_brightness, 0.0, 1.0);
    return vec4(c * a, a);
}
