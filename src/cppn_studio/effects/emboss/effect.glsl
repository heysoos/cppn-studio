//@pass
uniform float p_angle;
uniform float p_depth;
uniform float p_width;
float luma(vec4 c) { return dot(c.rgb, vec3(0.299, 0.587, 0.114)); }
vec4 effect() {
    vec2 d = vec2(cos(p_angle), sin(p_angle)) * p_width;
    float slope = luma(at(vPx + d)) - luma(at(vPx - d));
    float v = clamp(0.5 + p_depth * slope, 0.0, 1.0);
    float a = at(vPx).a;
    return vec4(vec3(v * a), a);
}
