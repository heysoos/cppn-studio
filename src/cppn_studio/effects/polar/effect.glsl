//@pass
uniform vec2 p_centre;
uniform float p_radius;
uniform float p_angle;
vec4 effect() {
    vec2 d = vPx - p_centre;
    float c = cos(p_angle), s = sin(p_angle);
    float u = d.x * c + d.y * s, v = -d.x * s + d.y * c;
    float across = p_radius / 3.14159265358979 * atan(v, u);
    float down = 2.0 * length(d) - p_radius;
    return at(p_centre + vec2(across * c - down * s, across * s + down * c));
}
