#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
using std::clamp;
using std::max;
using std::min;
struct Vec {
    float x, y, z;
};
struct RGBA {
    float r = 0, g = 0, b = 0, a = 0, mass = 0, z = 1.e6;
};
struct Pt {
    float u, v, z, alpha;
    const uint8_t *rgb;
};
inline uint8_t byte(float a) { return static_cast<uint8_t>(clamp(a + 0.5f, 0.f, 255.f)); }
// Unproject the moving depth image in the film camera. Apply the virtual camera
// transform about the subject, then rasterize a new z-tested cloud of surfels.
extern "C" int scatter(const uint16_t *depth, const uint8_t *alphas, const uint8_t *color, int w,
                       int h, int x0, int y0, const float *K, const float *pose, const float *lens,
                       int stride, int W, int H, const float *sceneZ, uint8_t *target, int view,
                       float size) {
    const float finv = 1.f / K[0];
    const float cx = K[1], cy = K[2];
    const float f = lens[0], ox = lens[1], oy = lens[2];
    std::vector<Pt> pts;
    pts.reserve(w * h / (stride * stride));
    int count = 0;
    for (int y = (stride - y0 % stride) % stride; y < h; y += stride) {
        for (int x = (stride - x0 % stride) % stride; x < w; x += stride) {
            const int i = y * w + x;
            if (!depth[i] || alphas[i] < (view ? 95 : 4))
                continue;
            count++;
            const float Z = depth[i] * .0004f;
            const float X = (x + x0 + .5f - cx) * finv * Z;
            const float Y = (y + y0 + .5f - cy) * finv * Z;
            float tx = X * pose[0] + Y * pose[1] + Z * pose[2] + pose[3];
            float ty = X * pose[4] + Y * pose[5] + Z * pose[6] + pose[7];
            float tz = X * pose[8] + Y * pose[9] + Z * pose[10] + pose[11];
            if (tz < .03f)
                continue;
            float u = ox - .5f + tx * f / tz, v = oy - .5f + ty * f / tz;
            if (u < -6 || v < -6 || u > W + 6 || v > H + 6)
                continue;
            pts.push_back({u, v, tz, alphas[i] * (1.f / 255), color + 3 * i});
        }
    }
    float scale = view ? size : 1.62f;
    float s = scale * scale;
    // For the native gate, Gaussian filtering with a sub-pixel reconstruction radius.
    // For inspection, use opaque disc centres and transparent edges.
    std::vector<RGBA> dest(W * H);
    float lut[2049];
    for (int i = 0; i < 2049; i++)
        lut[i] = std::exp(-1.72f * i * s / 2048.f);
    for (auto &p : pts) {
        int xl = max(0, int(p.u - scale + .9999f)), xr = min(W - 1, int(p.u + scale));
        int yl = max(0, int(p.v - scale + .9999f)), yr = min(H - 1, int(p.v + scale));
        for (int y = yl; y <= yr; y++)
            for (int x = xl; x <= xr; x++) {
                float a = x - p.u, b = y - p.v, r = a * a + b * b;
                if (r >= s)
                    continue;
                int j = x + y * W;
                if (sceneZ && sceneZ[j] > .01f && p.z > sceneZ[j] + .38f && y < .731f * H)
                    continue;
                auto &o = dest[j];
                if (p.z > o.z + (view ? .018f : .14f))
                    continue;
                if (p.z < o.z - (view ? .018f : .14f)) {
                    o = RGBA{};
                }
                o.z = min(p.z, o.z);
                float dens = view ? min(1.f, (s - r) * .72f) : lut[int(r * 2048.f / s)];
                float wgt = dens * p.alpha;
                o.r += wgt * p.rgb[0];
                o.g += wgt * p.rgb[1];
                o.b += wgt * p.rgb[2];
                o.a += wgt;
                o.mass += dens;
            }
    }
    for (int i = 0; i < W * H; i++) {
        auto &o = dest[i];
        if (o.a < .001f)
            continue;
        float A = view ? min(1.f, o.a) : min(1.f, o.a / max(.0001f, o.mass));
        float gain = A / o.a;
        uint8_t *rgb = target + 3 * i;
        if (view) {
            float zNorm = clamp((lens[3] - o.z) * 1.86f + .52f, 0.f, 1.f);
            float R = o.r / o.a, G = o.g / o.a, B = o.b / o.a;
            float L = .30f * R + .6f * G + .10f * B;
            float k = .50f + .44f * zNorm;
            float e = max(0.f, 1.f - L / 155.f);
            float edge = .78f * e * e;
            float w = lens[4];
            o.r = o.a * ((1 - w) * (R * 1.39f + 27.f + edge * 53.f) + w * (56.f + 189.f * zNorm));
            o.g = o.a * ((1 - w) * (G * 1.35f + 27.f + edge * 84.f) + w * (125.f + 85.f * k));
            o.b = o.a * ((1 - w) * (B * 1.29f + 27.f + edge * 119.f) + w * (232.f - 126.f * zNorm));
        }
        rgb[0] = byte((1 - A) * rgb[0] + gain * o.r);
        rgb[1] = byte((1 - A) * rgb[1] + gain * o.g);
        rgb[2] = byte((1 - A) * rgb[2] + gain * o.b);
    }
    return count;
}
