//@pass
uniform float p_size;
uniform vec3 p_ink;
uniform vec3 p_paper;
uniform vec2 p_doc_origin;
vec4 effect() {
    float cell = max(p_size, 1.0);
    vec2 centre = p_doc_origin + (floor((vPx - p_doc_origin) / cell) + 0.5) * cell;
    vec4 c = at(centre);
    float luma = clamp(dot(c.rgb / max(c.a, 1e-6), vec3(0.299, 0.587, 0.114)), 0.0, 1.0);
    float radius = 0.75 * cell * sqrt(max(1.0 - luma, 1e-12));
    vec2 q = vPx - centre;
    float dist = sqrt(dot(q, q) + 1e-20);
    float edge = 0.5;
    float t = clamp((dist - (radius - edge)) / (2.0 * edge), 0.0, 1.0);
    float cover = (1.0 - t * t * (3.0 - 2.0 * t)) * clamp(radius / edge, 0.0, 1.0);
    float a = at(vPx).a;
    return vec4(mix(p_paper, p_ink, cover) * a, a);
}
