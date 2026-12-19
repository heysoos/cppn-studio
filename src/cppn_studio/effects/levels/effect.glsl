//@pass
uniform float p_black;
uniform float p_white;
uniform float p_midtones;
vec4 effect() {
    vec4 px = at(vPx);
    float a = px.a;
    vec3 c = px.rgb / max(a, 1e-6);
    float white = max(p_white, p_black + 0.01);
    vec3 v = clamp((c - p_black) / (white - p_black), 1e-6, 1.0);
    v = pow(v, vec3(1.0 / p_midtones));
    v = mix(v, vec3(0.0), vec3(lessThanEqual(c, vec3(p_black))));
    return vec4(v * a, a);
}
