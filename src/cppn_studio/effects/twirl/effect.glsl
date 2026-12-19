//@pass
uniform vec2 p_centre;
uniform float p_angle;
uniform float p_radius;
vec4 effect() {
    vec2 d = vPx - p_centre;
    float r = sqrt(dot(d, d) + 1e-20);
    float k = 1.0 - min(r / p_radius, 1.0);
    float t = p_angle * k * k;
    float c = cos(t), s = sin(t);
    return at(p_centre + vec2(d.x * c + d.y * s, -d.x * s + d.y * c));
}
