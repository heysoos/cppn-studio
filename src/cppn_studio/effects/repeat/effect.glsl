//@pass
uniform vec2 p_centre;
uniform float p_size;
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
    float size = max(p_size, 1e-6);
    float c = cos(p_angle), s = sin(p_angle);
    float u = fold(d.x * c + d.y * s, size);
    float v = fold(-d.x * s + d.y * c, size);
    return at(p_centre + vec2(u * c - v * s, u * s + v * c));
}
