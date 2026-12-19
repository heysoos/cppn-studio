//@pass
uniform float p_shape;
uniform vec2 p_centre;
uniform float p_amount;
uniform float p_wavelength;
uniform float p_angle;
vec4 effect() {
    vec2 d = vPx - p_centre;
    float k = 6.28318530717959 / max(p_wavelength, 1e-6);
    if (p_shape > 0.5) {
        float r = sqrt(dot(d, d) + 1e-20);
        return at(vPx + d * (p_amount * sin(k * r) / r));
    }
    float c = cos(p_angle), s = sin(p_angle);
    float u = d.x * c + d.y * s, v = -d.x * s + d.y * c;
    float du = p_amount * sin(k * v), dv = p_amount * sin(k * u);
    return at(vPx + vec2(du * c - dv * s, du * s + dv * c));
}
