//@pass
uniform vec3 p_shadows;
uniform vec3 p_mids;
uniform vec3 p_highlights;
uniform float p_amount;
vec4 effect() {
    vec4 px = at(vPx);
    float a = px.a;
    vec3 c = px.rgb / max(a, 1e-6);
    float l = clamp(dot(c, vec3(0.299, 0.587, 0.114)), 0.0, 1.0);
    vec3 mapped = l < 0.5 ? mix(p_shadows, p_mids, clamp(l * 2.0, 0.0, 1.0))
                          : mix(p_mids, p_highlights, clamp(l * 2.0 - 1.0, 0.0, 1.0));
    return vec4(mix(c, mapped, p_amount) * a, a);
}
