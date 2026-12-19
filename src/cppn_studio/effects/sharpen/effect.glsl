//@pass
uniform float p_radius;
vec4 effect() {
    float sigma = p_radius;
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
uniform float p_radius;
vec4 effect() {
    float sigma = p_radius;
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
uniform float p_amount;
vec4 effect() {
    vec4 b = at(vPx);
    vec4 x = texture(uOrig, vPx / uSize);
    vec4 o = clamp(x + p_amount * (x - b), 0.0, 1.0);
    o.rgb = min(o.rgb, vec3(o.a));
    return o;
}
