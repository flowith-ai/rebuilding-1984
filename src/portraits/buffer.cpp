#include <cmath>
#include <algorithm>
using namespace std;
struct Vertex {
    float x, y, z, nx, ny, nz, s, u, v;
};
struct Hit {
    float z, x, y, w, s, wire, u, v;
};
struct Face {
    int a, b, c, bits;
};
extern "C" void fill(Hit *buf, int W, int H, Vertex *vs, Face *ts, int count) {
    for (int i = 0; i < count; i++) {
        Face t = ts[i];
        Vertex a = vs[t.a], b = vs[t.b], c = vs[t.c];
        int x1 = max(0, (int)ceil(min(a.x, min(b.x, c.x)))),
            x2 = min(W - 1, (int)floor(max(a.x, max(b.x, c.x))));
        int y1 = max(0, (int)ceil(min(a.y, min(b.y, c.y)))),
            y2 = min(H - 1, (int)floor(max(a.y, max(b.y, c.y))));
        if (x2 < x1 || y2 < y1)
            continue;
        float dx = b.x - a.x, dy = b.y - a.y, dx2 = c.x - a.x, dy2 = c.y - a.y;
        float det = dx * dy2 - dy * dx2;
        if (abs(det) < .00001)
            continue;
        float Ux = dy2 / det, Uy = -dx2 / det, Vx = -dy / det, Vy = dx / det;
        float h1 = (t.bits & 1) ? 1.f / hypotf(Ux + Vx, Uy + Vy) : 1e9f;
        float h2 = (t.bits & 2) ? 1.f / hypotf(Ux, Uy) : 1e9f;
        float h3 = (t.bits & 4) ? 1.f / hypotf(Vx, Vy) : 1e9f;
        for (int y = y1; y <= y2; y++) {
            float u0 = Ux * (x1 - a.x) + Uy * (y - a.y), v0 = Vx * (x1 - a.x) + Vy * (y - a.y);
            Hit *out = buf + y * W + x1;
            for (int x = x1; x <= x2; x++, out++) {
                float u = u0 + Ux * (x - x1), v = v0 + Vx * (x - x1), w = 1.f - u - v;
                if (min(u, min(v, w)) < -.000002f)
                    continue;
                float z = w * a.z + u * b.z + v * c.z;
                if (z <= out->z)
                    continue;
                float nx = w * a.nx + u * b.nx + v * c.nx, ny = w * a.ny + u * b.ny + v * c.ny,
                      nz = w * a.nz + u * b.nz + v * c.nz;
                float len = 1.f / sqrtf(nx * nx + ny * ny + nz * nz + .0000001f);
                float line =
                    clamp(1.1f - min((t.bits & 1) ? w * h1 : 2.f,
                                     min((t.bits & 2) ? u * h2 : 2.f, (t.bits & 4) ? v * h3 : 2.f)),
                          0.f, 1.f);
                *out = {z,
                        nx * len,
                        ny * len,
                        nz * len,
                        a.s,
                        line,
                        a.u * w + b.u * u + c.u * v,
                        a.v * w + b.v * u + c.v * v};
            }
        }
    }
}

// Soft circular surfels. Retain the weighted colour of the nearest stratum.
extern "C" void surfels(float *buf, int W, int H, const float *p, int count) {
    for (int i = 0; i < count; i++, p += 7) {
        float x = p[0], y = p[1], z = p[2], r = p[3], inv = 1.f / (r * r);
        int u0 = max(0, int(ceilf(x - r))), u1 = min(W - 1, int(x + r));
        int v0 = max(0, int(ceilf(y - r))), v1 = min(H - 1, int(y + r));
        for (int v = v0; v <= v1; v++)
            for (int u = u0; u <= u1; u++) {
                float r2 = ((x - u) * (x - u) + (y - v) * (y - v)) * inv;
                if (r2 >= 1)
                    continue;
                float *a = buf + (v * W + u) * 5;
                if (a[0] > z + .038f)
                    continue;
                if (a[0] < z - .038f) {
                    a[1] = a[2] = a[3] = a[4] = 0.f;
                }
                a[0] = max(a[0], z);
                float w = (1 - r2) * (1 - r2);
                a[1] += w;
                a[2] += w * p[4];
                a[3] += w * p[5];
                a[4] += w * p[6];
            }
    }
}
