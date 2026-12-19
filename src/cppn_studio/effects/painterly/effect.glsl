//@pass
uniform float p_radius;
vec4 effect() {
    int n = max(1, int(floor(p_radius + 0.5)));
    int stride = (n + 4) / 5;
    int count = n / stride + 1;
    float inv = 1.0 / float(count * count);
    vec4 mean[4];
    float var[4];
    float lo = 1e9;
    for (int q = 0; q < 4; q++) {
        vec2 dir = vec2(q == 0 || q == 2 ? -1.0 : 1.0, q < 2 ? -1.0 : 1.0) * float(stride);
        vec4 m = vec4(0.0);
        float l1 = 0.0, l2 = 0.0;
        for (int j = 0; j < count; j++) {
            for (int i = 0; i < count; i++) {
                vec4 c = at(vPx + dir * vec2(float(i), float(j)));
                float l = dot(c.rgb, vec3(0.299, 0.587, 0.114));
                m += c;
                l1 += l;
                l2 += l * l;
            }
        }
        mean[q] = m * inv;
        l1 *= inv;
        var[q] = max(l2 * inv - l1 * l1, 0.0);
        lo = min(lo, var[q]);
    }
    vec4 sum = vec4(0.0);
    float wsum = 0.0;
    for (int q = 0; q < 4; q++) {
        float w = exp(-(var[q] - lo) / 1e-4);
        sum += w * mean[q];
        wsum += w;
    }
    return sum / wsum;
}
