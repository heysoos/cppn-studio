//@pass
uniform float p_shift;
uniform float p_angle;
vec4 effect() {
    vec2 d = vec2(cos(p_angle), sin(p_angle)) * p_shift;
    vec4 r = at(vPx - d);
    vec4 g = at(vPx);
    vec4 b = at(vPx + d);
    return vec4(r.r, g.g, b.b, max(max(r.a, g.a), b.a));
}
