//@pass
uniform vec3 p_shadows;
uniform vec3 p_midtones;
uniform vec3 p_highlights;
vec4 effect() {
    vec4 px = at(vPx);
    float a = px.a;
    vec3 c = px.rgb / max(a, 1e-6);
    float l = dot(c, vec3(0.299, 0.587, 0.114));
    float ws = (1.0 - l) * (1.0 - l);
    float wh = l * l;
    float wm = 1.0 - ws - wh;
    const float grey = 128.0 / 255.0;
    c = clamp(c + ws * (p_shadows - grey) + wm * (p_midtones - grey) + wh * (p_highlights - grey), 0.0, 1.0);
    return vec4(c * a, a);
}
