//@pass
uniform float p_amount;
uniform float p_size;
uniform bool p_coloured;
uniform vec2 p_doc_origin;
float hashUnit(ivec2 i, uint salt) {
    uint x = (uint(i.x) * 73856093u) ^ (uint(i.y) * 19349663u) ^ salt;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return float(x >> 8) / 16777216.0;
}
vec4 effect() {
    float cell = max(p_size, 1.0);
    ivec2 i = ivec2(floor((vPx - p_doc_origin) / cell));
    vec3 n = p_coloured ? vec3(hashUnit(i, 0u), hashUnit(i, 1013904223u), hashUnit(i, 1664525u)) : vec3(hashUnit(i, 0u));
    n = (n - 0.5) * p_amount;
    vec4 px = at(vPx);
    float a = px.a;
    vec3 c = clamp(px.rgb / max(a, 1e-6) + n, 0.0, 1.0);
    return vec4(c * a, a);
}
