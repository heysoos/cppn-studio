//@pass
uniform float p_amount;
vec4 effect() {
    return at(vPx) * p_amount;
}
