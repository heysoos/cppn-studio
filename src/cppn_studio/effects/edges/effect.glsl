//@pass
uniform float p_width;
uniform float p_strength;
uniform vec3 p_colour;
uniform int p_keep;
float luma(vec2 px) {
    vec4 c = at(px);
    return dot(c.rgb, vec3(0.299, 0.587, 0.114));
}
vec4 effect() {
    float w = p_width;
    vec2 e = vec2(w, 0.0), f = vec2(0.0, w);
    // Sobel over samples w pixels apart, scaled so a full step reads 1
    float gxl = (luma(vPx + vec2(w, -w)) + 2.0 * luma(vPx + e) + luma(vPx + vec2(w, w))
               - luma(vPx + vec2(-w, -w)) - 2.0 * luma(vPx - e) - luma(vPx + vec2(-w, w))) / 4.0;
    float gyl = (luma(vPx + vec2(-w, w)) + 2.0 * luma(vPx + f) + luma(vPx + vec2(w, w))
               - luma(vPx + vec2(-w, -w)) - 2.0 * luma(vPx - f) - luma(vPx + vec2(w, -w))) / 4.0;
    float gxa = (at(vPx + vec2(w, -w)).a + 2.0 * at(vPx + e).a + at(vPx + vec2(w, w)).a
               - at(vPx + vec2(-w, -w)).a - 2.0 * at(vPx - e).a - at(vPx + vec2(-w, w)).a) / 4.0;
    float gya = (at(vPx + vec2(-w, w)).a + 2.0 * at(vPx + f).a + at(vPx + vec2(w, w)).a
               - at(vPx + vec2(-w, -w)).a - 2.0 * at(vPx - f).a - at(vPx + vec2(w, -w)).a) / 4.0;
    float m = clamp(p_strength * max(sqrt(gxl * gxl + gyl * gyl + 1e-20), sqrt(gxa * gxa + gya * gya + 1e-20)), 0.0, 1.0);
    vec4 lines = vec4(p_colour * m, m);
    if (p_keep == 1) {
        vec4 x = texture(uOrig, vPx / uSize);
        return lines + x * (1.0 - m);
    }
    return lines;
}
