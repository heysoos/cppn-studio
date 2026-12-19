//@pass
uniform float p_smooth;
uniform float p_amount;
vec4 effect() {
    float sigma = max(max(p_smooth, abs(p_amount) / 3.0), 1e-4);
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
uniform float p_smooth;
uniform float p_amount;
vec4 effect() {
    float sigma = max(max(p_smooth, abs(p_amount) / 3.0), 1e-4);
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
uniform float p_smooth;
// the standard normal CDF; erf by Abramowitz & Stegun 7.1.26 (error under 1.5e-7)
float phi(float z) {
    float x = z * 0.70710678;
    float t = 1.0 / (1.0 + 0.3275911 * abs(x));
    float y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-x * x);
    return 0.5 * (1.0 + (x < 0.0 ? -y : y));
}
vec4 effect() {
    vec4 b = at(vPx);
    float sigma = max(max(p_smooth, abs(p_amount) / 3.0), 1e-4);
    float level = phi(-p_amount / sigma);
    float w = max(min(0.1, min(level, 1.0 - level)), 1e-6);
    float a2 = smoothstep(level - w, level + w, b.a);
    vec3 rgb = b.rgb / max(b.a, 1e-4) * a2;
    return vec4(min(rgb, vec3(a2)), a2);
}
