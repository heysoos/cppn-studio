//@pass
uniform float p_levels;
uniform float p_size;
uniform vec2 p_doc_origin;
int b2(int u, int v) { return (2 * u + 3 * v) & 3; }
vec4 effect() {
    float cell = max(p_size, 1.0);
    ivec2 i = ivec2(floor((vPx - p_doc_origin) / cell));
    int x = i.x & 3, y = i.y & 3;
    int bayer = 4 * b2(x & 1, y & 1) + b2(x >> 1, y >> 1);
    float t = (float(bayer) + 0.5) / 16.0;
    vec4 px = at(vPx);
    float a = px.a;
    vec3 v = px.rgb / max(a, 1e-6) * (p_levels - 1.0);
    vec3 base = floor(v);
    vec3 out_ = (base + vec3(greaterThan(v - base, vec3(t)))) / (p_levels - 1.0);
    return vec4(clamp(out_, 0.0, 1.0) * a, a);
}
