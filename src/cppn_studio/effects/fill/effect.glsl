//@pass
uniform vec3 p_colour;
uniform float p_amount;
vec4 effect() {
    vec4 px = at(vPx);
    return vec4(px.rgb * (1.0 - p_amount) + p_colour * px.a * p_amount, px.a);
}
