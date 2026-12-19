//@pass
uniform float p_hue;
uniform float p_saturation;
// Rodrigues rotation about the grey axis (1, 1, 1) / sqrt(3), as composite/adjust.py's _hue_matrix
mat3 hueMatrix(float degrees) {
    float t = radians(degrees);
    float c = cos(t), s = sin(t);
    float a = c + (1.0 - c) / 3.0;
    float b = (1.0 - c) / 3.0 - s / sqrt(3.0);
    float d = (1.0 - c) / 3.0 + s / sqrt(3.0);
    return mat3(a, d, b, b, a, d, d, b, a); // column-major: rows [a b d], [d a b], [b d a]
}
vec4 effect() {
    vec4 p = at(vPx);
    float a = p.a;
    vec3 c = p.rgb / max(a, 1e-6);
    float g = dot(c, vec3(0.3, 0.59, 0.11));
    c = g + (c - g) * (1.0 + p_saturation);
    c = hueMatrix(p_hue) * c;
    return vec4(clamp(c, 0.0, 1.0) * a, a);
}
