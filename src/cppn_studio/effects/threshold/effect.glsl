//@pass
uniform float p_level;
uniform float p_softness;
uniform int p_channel;
float stepper(float v) {
    if (p_softness <= 0.0) return v >= p_level ? 1.0 : 0.0;
    float t = clamp((v - (p_level - p_softness)) / (2.0 * p_softness), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}
vec4 effect() {
    vec4 c = at(vPx);
    float a = c.a;
    if (p_channel >= 2) {
        float a2 = p_channel == 3 ? stepper(a) : a;
        vec3 s = c.rgb / max(a, 1e-6);
        return vec4(vec3(stepper(s.r), stepper(s.g), stepper(s.b)) * a2, a2);
    }
    if (p_channel == 1) {
        float a2 = stepper(a);
        return vec4(c.rgb / max(a, 1e-6) * a2, a2);
    }
    vec3 s = c.rgb / max(a, 1e-6);
    float v = stepper(dot(s, vec3(0.299, 0.587, 0.114))) * a;
    return vec4(v, v, v, a);
}
