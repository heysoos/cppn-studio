//@pass
uniform float p_levels;
vec4 effect() {
    vec4 px = at(vPx);
    float a = px.a;
    vec3 x = px.rgb / max(a, 1e-6) * (p_levels - 1.0);
    vec3 out_ = vec3(0.0);
    for (int k = 1; k < 16; k++) {
        if (float(k) >= p_levels) break;
        out_ += vec3(greaterThanEqual(x, vec3(float(k) - 0.5 + 1e-3)));
    }
    return vec4(out_ / (p_levels - 1.0) * a, a);
}
