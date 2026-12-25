//@pass
uniform vec2 p_centre;
uniform float p_size;
uniform float p_height;
uniform float p_direction;
uniform float p_angle;
uniform float p_mirror;
float fold(float d, float size) {
    float t = d / size + 0.5;
    float k = floor(t);
    float f = t - k;
    if (p_mirror > 0.5 && k - 2.0 * floor(k / 2.0) > 0.5) f = 1.0 - f;
    return size * (f - 0.5);
}
vec4 effect() {
    vec2 d = vPx - p_centre;
    float c = cos(p_angle), s = sin(p_angle);
    float u = d.x * c + d.y * s, v = -d.x * s + d.y * c;
    if (p_direction < 1.5) u = fold(u, max(p_size, 1e-6));
    if (p_direction < 0.5 || p_direction > 1.5) v = fold(v, max(p_height, 1e-6));
    return at(p_centre + vec2(u * c - v * s, u * s + v * c));
}
