//@pass
uniform float p_size;
uniform vec2 p_doc_origin;
vec4 effect() {
    float cell = max(p_size, 1.0);
    vec2 centre = p_doc_origin + (floor((vPx - p_doc_origin) / cell) + 0.5) * cell;
    return at(centre);
}
