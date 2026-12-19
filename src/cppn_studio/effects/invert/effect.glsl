//@pass
uniform float p_amount;
vec4 effect() {
    vec4 c = at(vPx);
    float a = c.a;
    vec3 s = c.rgb / max(a, 1e-6);
    s = clamp(s + p_amount * (1.0 - 2.0 * s), 0.0, 1.0);
    return vec4(s * a, a);
}
