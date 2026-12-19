//@pass
uniform float p_blur;
vec4 effect() {
    float sigma = p_blur;
    if (sigma < 1e-4) return at(vPx);
    int n = int(ceil(3.0 * sigma));
    // past 16 taps a side the taps spread out to a stride of n / 16, read between pixels
    int k = min(n, 16);
    float stride = float(n) / float(k);
    vec4 sum = vec4(0.0);
    float wsum = 0.0;
    for (int i = -k; i <= k; i++) {
        float t = float(i) * stride;
        float w = exp(-t * t / (2.0 * sigma * sigma));
        sum += w * at(vPx + vec2(t, 0.0));
        wsum += w;
    }
    return sum / wsum;
}
//@pass
uniform float p_blur;
vec4 effect() {
    float sigma = p_blur;
    if (sigma < 1e-4) return at(vPx);
    int n = int(ceil(3.0 * sigma));
    // past 16 taps a side the taps spread out to a stride of n / 16, read between pixels
    int k = min(n, 16);
    float stride = float(n) / float(k);
    vec4 sum = vec4(0.0);
    float wsum = 0.0;
    for (int i = -k; i <= k; i++) {
        float t = float(i) * stride;
        float w = exp(-t * t / (2.0 * sigma * sigma));
        sum += w * at(vPx + vec2(0.0, t));
        wsum += w;
    }
    return sum / wsum;
}
//@pass
uniform float p_distance;
uniform float p_angle;
uniform float p_opacity;
uniform vec3 p_colour;
vec4 effect() {
    float sh = p_opacity * at(vPx - p_distance * vec2(cos(p_angle), sin(p_angle))).a;
    vec4 o = texture(uOrig, vPx / uSize);
    return o + (1.0 - o.a) * vec4(p_colour * sh, sh);
}
