//@pass
uniform float p_threshold;
vec4 effect() {
    vec4 c = at(vPx);
    float l = dot(c.rgb, vec3(0.299, 0.587, 0.114));
    return c * clamp((l - p_threshold) / max(1.0 - p_threshold, 1e-3), 0.0, 1.0);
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
uniform float p_strength;
uniform vec3 p_colour;
vec4 effect() {
    vec4 g = at(vPx);
    float ga = min(p_strength * g.a, 1.0);
    vec4 glow = vec4(min(p_strength * p_colour * g.rgb, vec3(ga)), ga);
    vec4 o = texture(uOrig, vPx / uSize);
    return o + glow - o * glow;
}
