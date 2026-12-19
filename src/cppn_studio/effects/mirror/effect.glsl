//@pass
uniform vec2 p_centre;
uniform float p_angle;
uniform float p_segments;
vec4 effect() {
    vec2 d = vPx - p_centre;
    if (p_segments < 1.5) {
        vec2 n = vec2(cos(p_angle), sin(p_angle));
        return at(vPx - 2.0 * max(dot(d, n), 0.0) * n);
    }
    float wedge = 3.14159265358979 / p_segments;
    float start = p_angle + 1.57079632679490;
    float r = length(d);
    float phi = atan(d.y, d.x) - start;
    phi = phi - 2.0 * wedge * floor(phi / (2.0 * wedge));
    phi = wedge - abs(phi - wedge);
    float a = start + phi;
    return at(p_centre + r * vec2(cos(a), sin(a)));
}
