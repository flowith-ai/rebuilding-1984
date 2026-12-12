#include <metal_stdlib>
using namespace metal;
struct Camera {
    float4x4 view, shadow;
    float4 eye, dims, time, key, fill, atm, misc, fx;
};
struct V {
    float4 p, n, c;
};
struct Instance {
    float4x4 M;
    float4 control;
};
struct Out {
    float4 position [[position]];
    float3 world, normal, local, color, edge;
    float depth;
    float4 code [[flat]];
};
struct Surface {
    half4 geom [[color(0)]];
    half4 pigment [[color(1)]];
};
inline float hash(float2 p) {
    float3 a = fract(float3(p.xyx) * .1031);
    a += dot(a, a.yzx + 33.33);
    return fract((a.x + a.y) * a.z);
}
inline float3 ray(float2 uv, float f) { return float3((uv - .5) * float2(1440, -1080) / f, -1); }
inline float sq(float a) { return a * a; }
inline float smooth(float a, float b, float x) { return smoothstep(a, b, x); }
inline float2 rotate2(float2 v, float a) {
    return float2(v.x * cos(a) - v.y * sin(a), v.y * cos(a) + v.x * sin(a));
}
inline float hash(uint2 p, uint frame = 0) {
    uint h = p.x * 1664525u + p.y * 1013904223u + frame * 15731u;
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;
    return float(h) * (1.f / 4294967296.f);
}
inline float noise(float2 p) {
    float2 q = floor(p);
    uint2 i = uint2(int2(q));
    float2 a = fract(p);
    a = a * a * (3.f - 2.f * a);
    return mix(mix(hash(i), hash(i + uint2(1, 0)), a.x),
               mix(hash(i + uint2(0, 1)), hash(i + uint2(1, 1)), a.x), a.y);
}
inline float fbm(float2 x) {
    float value = 0, amp = .53333;
    for (int j = 0; j < 4; j++) {
        value += noise(x) * amp;
        x = rotate2(x, 1.24) * 2.11 + 7.1;
        amp *= .5;
    }
    return value;
}
inline float profile(float2 v, float2 r) {
    float2 t = v / r;
    return exp(-dot(t, t));
}
inline float sdBox(float3 p, float3 b, float radius) {
    float3 d = abs(p) - b;
    return length(max(d, 0.f)) + min(max(d.x, max(d.y, d.z)), 0.f) - radius;
}
inline float propSurface(float3 q, thread float &part) {
    float head = sdBox(q, float3(.055, .018, .02), .0031);
    float end = sdBox(float3(abs(q.x) - .052, q.yz), float3(.006, .018, .018), .0027);
    float grip = max(length(q.xz) - (.009 + .0017 * smooth(.31, .51, q.y)), abs(q.y - .257) - .255);
    float cap = sdBox(q - float3(0, .512, 0), float3(.010, .002, .011), .0011);
    float join = sdBox(q - float3(0, .023, 0), float3(.015, .012, .014), .004);
    float d = min(min(head, end), min(join, min(grip, cap)));
    part = d == end ? 2. : d == grip ? 3. : d == cap ? 4. : 1.;
    return d;
}
inline float3 flightBG(float2 p, float dt) {
    float x = p.x + .0318 * dt + .018 * p.y - .00023 * dt * dt;
    float side = .424 + .013 * p.y;
    float wall = smooth(side - .018, side + .014, x) * (1. - smooth(1.038, 1.054, x));
    float fog = fbm(float2(x * 8.2 - p.y * 1.3, p.y * 3.6 - .036 * dt) + 32.);
    float haze = fbm(float2(x * 21.4 - p.y * 2., p.y * 6. - .024 * dt) + 44.);
    float w = profile(float2(x - .697, p.y - .994), float2(.41, .85));
    float3 back = float3(.016, .014, .034) +
                  float3(.321, .383, .516) * (wall * (.065 + w) * (.32 + .99 * fog + .26 * haze));
    back += float3(.06, .065, .078) * max(0., wall * haze * 2.8 - 1.65);
    back += float3(.07, .078, .14) * (1 - smooth(.002, .015, abs(x - 1.046)));
    back += float3(.059, .06, .081) * smooth(1.788, 1.835, x) * (.34 + haze);
    back += float3(.016, .016, .018) * noise(p * 155.);
    return back;
}
inline float3 flyingProp(float2 p, float dt, float3 bg, int pass) {
    float a = -.347 - dt * .1245 - .00036 * dt * dt;
    // roll about its local axis and turn toward the lens
    float b = .26 + .86 * sin(.61 + dt * .327), c = .87 + .17 * dt;
    float2 hp =
        float2(.261 + .0144 * dt + .000774 * dt * dt, .314 + .00425 * dt + .032 * sin(.153 * dt));
    float3 pos = float3((p - hp) * float2(1.333333, 1.), 0);
    float3 l = normalize(float3(sin(a) * cos(b * .56), cos(a) * cos(b * .56), sin(b * .56)));
    float3 u = normalize(cross(l, float3(0, 0, 1)));
    float3 v = cross(u, l);
    float3x3 T = float3x3(u * cos(c) + v * sin(c), l, v * cos(c) - u * sin(c));
    float sz = 1.066 + .022 * dt;
    float3 ro = transpose(T) * (pos + float3(0, 0, -1.14)) / sz;
    float3 rd = transpose(T) * float3(0, 0, 1);
    float k = 0;
    float mat = 0;
    for (int j = 0; j < 48; j++) {
        float d = propSurface(ro + rd * k, mat);
        k += d;
        if (k > 2.36)
            return bg;
        if (d < .00029) {
            float e = .00032;
            float m;
            float3 q = ro + rd * k;
            float3 n = normalize(
                float3(propSurface(q + float3(e, 0, 0), m) - propSurface(q - float3(e, 0, 0), m),
                       propSurface(q + float3(0, e, 0), m) - propSurface(q - float3(0, e, 0), m),
                       propSurface(q + float3(0, 0, e), m) - propSurface(q - float3(0, 0, e), m)));
            float3 normal = T * n;
            if (pass == 6)
                return float3(.5) + .5 * float3(normal.x, -normal.y, -normal.z);
            if (pass == 7)
                return mix(float3(.29, .34, .405), float3(1, .98, .92),
                           saturate(.35 + .65 * dot(normal, normalize(float3(-.7, -.65, -.53))))) +
                       pow(max(.0, 1 + normal.z), 2.) * .17;
            float3 r = reflect(float3(0, 0, 1), normal);
            float lum1 = pow(saturate(dot(normal, normalize(float3(-.6, .74, -.54)))), 5.);
            float refl = pow(saturate(dot(r, normalize(float3(.6, .77, .14)))), 9.) +
                         pow(saturate(dot(r, normalize(float3(-.72, -.43, -.3)))), 14.);
            float rim = pow(saturate(1 + normal.z), 2.);
            float shine = (mat == 3. ? .29 : .77) * refl + .243 * rim;
            float3 steel = float3(.025, .025, .038) + float3(.29, .313, .375) * lum1 +
                           float3(.74, .83, 1.) * shine;
            if (mat == 1.)
                steel += float3(.924, .855, .789) * exp(-sq((dt - 15.71) / 3.92)) *
                         smoothstep(.13, .57, -normal.z);
            if (mat == 2. || mat == 4.)
                steel += float3(.83, .82, .89) *
                         (.06 + .22 * lum1 + .94 * profile(float2(dt - 17., .1), float2(5.6, 1.))) *
                         smooth(-.05, .55, -normal.z);
            if (mat == 3.)
                steel = steel * float3(.74, .67, .6) + float3(.45, .48, .56) * refl + .119 * rim;
            return steel;
        }
    }
    return bg;
}
inline float3 deform(V a, float4 c, constant Camera &cam) {
    float3 p = a.p.xyz;
    int mat = int(a.p.w);
    if (mat == 3 || mat == 4 || mat == 19) {
        float open = c.y * a.n.w;
        float lips = exp(-sq((p.y + (mat == 4 ? .064 : .072)) / .014) - sq(p.x / .033)) *
                     smoothstep(.002, .020, p.z);
        float round = saturate(c.y * 41.);
        p.y -= open;
        p.z -= open * (.258 + 1.92 * c.y);
        if (mat != 19) {
            p.x *= 1. - .187 * round * lips;
            p.z += .0025 * round * lips;
            p.y += .0024 * round * lips * (1. - a.n.w);
            float blink = saturate(c.w);
            if (mat == 4) {
                float pressure = exp(-sq((abs(p.x) - .023) / .027) - sq((p.y - .013) / .013)) *
                                 smoothstep(.007, .02, p.z);
                p.y +=
                    pressure * (.00177 * sin(cam.time.x * .314 + .53 * sign(p.x)) - .00166 * round);
                blink = saturate(blink * (1. + .067 * sign(p.x)));
                p.x *= 1. - .085 * exp(-sq((p.y + .063) / .013)) * smoothstep(.002, .016, p.z) *
                                cos(cam.time.x * .407);
            }
            if (blink > .001 && p.z > .005) {
                float t = mat == 4 ? -.0015 : -.0033;
                float m = blink * exp(-powr(abs((abs(p.x) - .0295) / .015), 4.)) *
                          smoothstep(.005, .014, p.z);
                float h = p.y - t;
                p.y -= m * (.0082 * smoothstep(-.001, .003, h) - .0015) * exp(-sq(h / .014));
                p.z += .00082 * m * exp(-sq(h / .01));
            }
        }
    } else if (mat == 5) {
        p.z -= .004 * c.w;
    } else if (mat == 6) {
        p += a.n.w * c.yzw;
        p.x += .0021 * a.n.w * sin(cam.time.x * .47 + 43. * p.z + 74. * p.y);
        p.y += .00183 * a.n.w * sin(cam.time.x * .88 + 65. * p.x);
    } else if (mat == 17) {
        p.z += a.n.w * (.0017 + .0023 * c.w) * sin(p.x * 21. + cam.time.x * .58 + p.y * 27.);
    } else if (mat == 1) {
        p.z += a.n.w * c.w * .013 * sin(p.x * 42 + cam.time.x * .77 + p.y * 31);
    }
    return p;
}
vertex float4 cast(uint i [[vertex_id]], uint j [[instance_id]], constant Camera &c [[buffer(0)]],
                   device const V *vx [[buffer(1)]], device const uint4 *tri [[buffer(2)]],
                   device const Instance *x [[buffer(3)]]) {
    V a = vx[tri[i / 3][i % 3]];
    Instance u = x[j + uint(a.c.w - 1.)];
    return c.shadow * u.M * float4(deform(a, u.control, c), 1);
}
vertex Out project(uint i [[vertex_id]], uint j [[instance_id]], constant Camera &c [[buffer(0)]],
                   device const V *vx [[buffer(1)]], device const uint4 *tri [[buffer(2)]],
                   device const Instance *x [[buffer(3)]]) {
    uint4 t = tri[i / 3];
    V a = vx[t[i % 3]];
    Instance u = x[j + uint(a.c.w - 1.)];
    Out o;
    float4 w = u.M * float4(deform(a, u.control, c), 1);
    float4 eye = c.view * w;
    float z = -eye.z;
    o.position = float4(eye.xy * c.eye.w * float2(1.5, 2.), z - .025, z);
    o.position.xy += c.misc.zw * float2(2., -2.) * z;
    o.depth = z;
    o.world = w.xyz;
    float3x3 r = float3x3(u.M[0].xyz, u.M[1].xyz, u.M[2].xyz);
    float3 sc = float3(dot(r[0], r[0]), dot(r[1], r[1]), dot(r[2], r[2]));
    o.normal = normalize(r * (a.n.xyz / max(sc, float3(1e-10))));
    o.local = a.p.xyz;
    o.color = a.c.xyz * u.control.x;
    o.edge = 0;
    o.edge[i % 3] = 1.;
    o.code = float4(a.p.w, float(t.w), u.control.z, u.control.y);
    return o;
}
inline float g(float x) { return exp(-x * x); }
inline float ga(float2 v, float w, float h) { return g(v.x / w) * g(v.y / h); }
inline float fall(float a, float b, float x) { return 1. - smoothstep(a, b, x); }
inline float power(float u, float e) { return pow(saturate(u), e); }
inline float softshadow(float3 p, constant Camera &c, depth2d<float> depth) {
    constexpr sampler sm(coord::normalized, address::clamp_to_edge, filter::linear,
                         compare_func::less_equal);
    float3 a = (c.shadow * float4(p, 1)).xyz;
    if (any(abs(a.xy) > .999) || a.z < 0. || a.z > 1.)
        return 1.;
    float2 uv = a.xy * float2(.5, -.5) + .5;
    float s = 0.;
    float th = hash(floor(uv * 3122.)) * 6.28;
    for (int i = 0; i < 9; i++) {
        float2 dir = float2(cos(th), sin(th));
        th += 2.4;
        s += depth.sample_compare(sm, uv + .00048 * sqrt(float(i)) * dir, a.z - .00022);
    }
    return s * .111111;
}
constexpr sampler linearS(filter::linear, address::clamp_to_edge);
inline float letter(texture2d<float> atlas, float2 uv, float4 box) {
    if (any(uv < 0.) || any(uv > 1.))
        return 0.;
    return atlas.sample(linearS, (box.xy + uv * box.zw) / 2048.).r;
}
inline float3 monitor(float2 uv, constant Camera &c, texture2d<float> feed,
                      texture2d<float> atlas) {
    float2 r = uv - .5;
    float2 q = .5 + r * (.963 + .161 * dot(r, r));
    q.x += .00141 * sin(q.y * 269. + c.time.x * .61) + .0009 * sin(2.8 * c.time.x);
    float b = 0.;
    for (int j = 0; j < 13; j++) {
        float t = 2.396 * float(j);
        float2 off = float2(cos(t), sin(t)) * .00163 * sqrt(float(j));
        b += feed.sample(linearS, q + off).g;
    }
    b = b / 13.;
    float2 iris = float2(abs(q.x - .556), q.y);
    float gx = (q.x - .556);
    float hi = fbm(q * float2(161., 194.) + c.time.x * .32);
    b *= .835 + .341 * hi;
    b *= 1. - .693 * ga(float2(q.x - .532, q.y - .792), .112, .035);
    b += .213 * ga(float2(q.x - .482, q.y - .874), .092, .037);
    b += .071 * ga(float2(q.x - .627, q.y - .596), .161, .077);
    b *= 1. - .23 * ga(float2(gx, q.y - .775), .172, .108);
    float band = ga(q - float2(.529, .217), .28, .105);
    float gleam = pow(max(0., sin(q.x * 33.47 + q.y * 4.1)), 7.) * g((q.y - .197) / .036);
    b = max(.0, b * (1. - .501 * band) + .118 * gleam + .044 * fbm(q * 33.2) +
                    .017 * noise(float2(q.y * 304., c.time.x)));
    b *= 1. - .818 * smoothstep(.18, .373, abs(q.x - .546));
    b *= 1. - .412 * smoothstep(.681, .912, q.y);
    b *= 1. - .46 * ga(float2(q.x - .506, q.y - .792), .122, .079);
    b += .043 * g((q.x - .548) / .16) * g((q.y - .513) / .081);
    b += .054 * g((q.y - .55) / .292) * g((q.x - .56) / .243);
    b *= 1. - .894 * g((q.x - .534) / .087) * g((q.y - .459) / .063);
    b *= 1. - .31 * ga(iris - float2(.154, .262), .127, .091);
    b += .082 * ga(iris - float2(.186, .219), .16, .067);
    b += .28 * ga(iris - float2(.16, .202), .101, .018);
    b += .127 * ga(iris - float2(.109, .258), .071, .016);
    b += .17 * ga(iris - float2(.234, .209), .018, .083);
    b += .14 * ga(iris - float2(.265, .247), .012, .105);
    b += .24 * ga(iris - float2(.053, .151), .031, .024);
    b += .156 * ga(iris - float2(.31, .338), .023, .129);
    b *= 1. - .31 * ga(iris - float2(.064, .449), .031, .047);
    b += .151 * g((q.y - .193 + .031 * sin(42. * q.x)) / .016) * g((q.x - .575) / .239);
    b *= 1. - .873 * fall(.038, .153, q.y);
    b += .14 * gleam;
    b *= 1. - .44 * ga(q - float2(.245, .469), .213, .478);
    b *= 1. - .23 * g((q.x - .506) / .106) * g((q.y - .823) / .061);
    float a = smoothstep(.148, .352, b);
    float3 col = mix(float3(.047, .101, .235), float3(.866, .984, 1.215), a) * (.892 + .17 * b);
    float characters = letter(atlas, q, float4(0, 0, 1024, 768));
    characters += .23 * letter(atlas, q + float2(-.003, .001), float4(0, 0, 1024, 768));
    characters += .32 * ga(q - float2(.119, .125), .039, .052);
    int txt = int(c.fx.x);
    float ty = letter(atlas, (q - float2(.035, .826)) / float2(.921, .087),
                      float4(1024, 64 * txt, 1024, 64));
    if (c.time.x > 1010. && c.time.x < 1058.)
        ty *= 1. -
              smoothstep(.195 + .0134 * (c.time.x - 1011.), .211 + .0134 * (c.time.x - 1011.), q.x);
    col += float3(.718, .951, 1.352) * (1.461 * characters + 1.49 * ty);
    col += .075 * noise(q * float2(265., 300.) + c.time.x);
    col *=
        .956 + .066 * cos(uv.y * 998. + .69 * c.time.x) + .092 * sin(uv.y * 24. - .51 * c.time.x);
    float2 edge = abs(r) - float2(.421, .398);
    float rim = 1. - smoothstep(.084, .107, length(max(edge, 0.)));
    return mix(float3(.019, .036, .063), col, rim);
}
fragment Surface paint(Out a [[stage_in]], constant Camera &c [[buffer(0)]],
                       depth2d<float> depth [[texture(0)]], texture2d<float> feed [[texture(1)]],
                       texture2d<float> atlas [[texture(2)]]) {
    int scene = int(c.time.y), mode = int(c.dims.w), m = int(a.code.x);
    float frame = c.time.x;
    float3 p = a.world, L = c.key.xyz, N = normalize(a.normal), E = normalize(c.eye.xyz - p);
    if (dot(N, E) < 0.)
        N = -N;
    float3 H = normalize(E + L);
    float3 al = a.color;
    float3 q = a.local;
    float shade = softshadow(p + N * c.fx.y, c, depth);
    float lam = dot(N, L), nv = saturate(dot(N, E)), nh = saturate(dot(N, H));
    float edge = power(1. - nv, 2.65);
    float3 vN = (c.view * float4(N, 0)).xyz;
    float3 cold = float3(.645, .786, 1.), warm = float3(1., .933, .874);
    float3 col;
    float spec = .055, rough = 31.;
    float3 emission = 0;
    bool skin = m == 2 || m == 3 || m == 4 || m == 5 || m == 19;
    bool colored = m == 2 || m == 4 || m == 6 || m == 13 || m == 12 || m == 17;

    if (m == 3 || m == 4) {
        bool f = m == 4;
        float x = abs(q.x), y = q.y, z = q.z;
        float yM = scene == 9 ? -.073 : (f ? -.0675 : -.071);
        float2 uv = float2(x, y);
        float pores = fbm(uv * 583. + q.z * 181.);
        float flush = ga(uv - float2(.041, -.035), .028, .02);
        float lips = ga(uv - float2(.0, yM + .0015 - .0015 * cos(x * 314.)), f ? .019 : .023,
                        f ? .0075 : .006);
        float socket = ga(uv - float2(.032, -.001), .023, .014);
        float ridge =
            (y - (f ? .013 : .012) - .005 * sin((x - .015) * 77.) + .16 * max(.0, .03 - x));
        float brow = g(ridge / (f ? .003 : .004)) * smoothstep(.006, .016, x) * fall(.04, .055, x);
        float bead = ga(uv - float2(.01, -.047), .005, .0028);
        float under = ga(uv - float2(.032, -.0105), .017, .0051);
        float beard = fall(-.062, -.024, y) * smoothstep(-.045, .018, z);
        float fr = smoothstep(-.019, .012, z);
        al *= .876 + .235 * pores + .065 * noise(q.xy * 2014.);
        al *= 1. - fr * (socket * (f ? .424 : .31) + brow * (.3 + .51 * pores) + .53 * bead +
                         .14 * under);
        al *= mix(float3(1.), float3(1., .46, .43),
                  fr * min(1., lips * (f ? .789 : 1.32) + (f ? .118 : .32) * flush));
        if (!f)
            al *= 1. - beard * (.086 + .125 * pores);
        float wrinkles = sin(768. * (y + .0015 * sin(82. * x))) + .4 * sin(1613. * y - 36. * x);
        al *= 1. + .034 * wrinkles * g((y - .039) / .017) * fr;
        float v = ga(uv - float2(.037, -.018), .014, .008);
        float tear = ga(uv - float2(.031, f ? -.0062 : -.0074), .011, .0012);
        float lashes =
            ga(uv - float2(.031, (f ? .0033 : .001) - .0013 * sq((x - .031) / .009)), .014, .0018);
        float crease = ga(uv - float2(.029, .006 - .0013 * sq((x - .031) / .011)), .012, .0013);
        float philtrum = ga(uv - float2(.003, f ? -.05 : -.058), .002, .008);
        float fold = g((x - .021 + .385 * (y + .048)) / .0028) * g((y + .061) / .021);
        float hairline = f ? smoothstep(.056, .081, y + .031 * sq(x / .065) + .009 * pores) : 0.;
        float flecks = fbm(uv * 152. + 17.72 * q.z);
        al *= 1. - fr * (.24 * v + .11 * tear + (f ? .74 : .45) * lashes + .18 * crease +
                         .124 * philtrum + .14 * fold + .52 * hairline);
        al += fr * tear * .037 * float3(1., .78, .7);
        al *= .807 + .344 * flecks + .063 * noise(q.xy * 1074.);
        if (!f)
            al *= 1. - .138 * beard * smoothstep(.62, .88, noise(uv * 1294.));
        if (!f)
            al = mix(al, float3(dot(al, float3(.32, .57, .11))), .55);
        if (f) {
            al *= mix(float3(1.), float3(.872, .653, .598), fr * socket);
            al *= 1. - fr * (.48 * ga(uv - float2(.013, -.044), .0048, .003) +
                             .28 * ga(uv - float2(.012, -.053), .021, .003) +
                             .11 * ga(uv - float2(.034, -.054), .009, .016));
            al *= 1. - fr * (.126 * ga(uv - float2(.022, -.063), .004, .006) +
                             .181 * ga(uv - float2(.011, -.079), .013, .004));
            al *= 1. - fr * .38 * ga(uv - float2(.03, .004), .018, .004);
            al *= 1. + fr * (.209 * ga(uv - float2(.02, .022), .023, .017) +
                             .147 * ga(uv - float2(.032, -.02), .011, .005));
            al *= .808 + .366 * fbm(q.xy * 315. + q.z * 474.);
        }
        spec = (.122 + .18 * lips + .081 * g(x / .021)) * (.39 + 1.14 * pores);
        rough = 39. + pores * 42.;
    } else if (m == 5) {
        float2 look = float2(.016 + a.code.z, scene == 2 ? -.007 : .011);
        float2 r = float2((abs(q.x) - .0293) * (q.x < 0 ? -1. : 1.), q.y + .0015) / .0152 - look;
        float radius = length(r);
        bool hero = scene == 3 || scene == 6;
        float ring = hero ? fall(.36, .407, radius) : fall(.335, .39, radius);
        al = mix(al * .77, float3(.12, .183, .205) * (.82 + .74 * noise(r * 19.)), ring);
        al *= 1. - .51 * g((radius - .343) / .041);
        al *= 1. - .89 * fall(.154, .209, radius);
        al *= .831 + .153 * noise(float2(atan2(r.y, r.x) * 14., radius * 4.));
        al *= .874 - .267 * smoothstep(.024, .29, r.y);
        emission = float3(1.38, 1.47, 1.61) * ga(r - float2(.164, .154), .063, .053);
        emission += float3(.59, .68, .762) * ga(r - float2(.209, .097), .031, .027);
        spec = .69;
        rough = 175;
        if (hero) {
            emission *= .213 + .436 * smoothstep(-.009, .021, q.x);
            spec = .276;
            rough = 132.;
            al *= .753 + .155 * g((radius - .212) / .071);
        }
    } else if (m == 6) {
        float ribbon = fbm(float2(541. * q.x + 129. * q.y, 324. * q.z + 127. * q.y));
        spec = .182 + .27 * ribbon;
        rough = 28.;
        al *= .773 + .452 * ribbon;
        emission = (edge * .172 + .031) * al * max(.25, shade);
        emission += float3(.36, .302, .275) * power(abs(dot(H, N)), 7.) * (.26 + ribbon) * shade;
    } else if (m == 8 || m == 22) {
        spec = m == 8 ? .07 : .22;
        rough = 46;
    } else if (m == 1 || m == 12 || m == 13 || m == 17) {
        float f = fbm((q.xy + .73 * q.z) * 37.);
        float fibers = noise(p.xy * 1081. + p.z * 453.);
        al *= m == 17 ? .923 + .103 * fbm(q.xy * 137.) + .045 * fibers
                      : .708 + .45 * f + .12 * fibers;
        if (m == 17)
            al *= .983 + .024 * sin(q.x * 2402.);
        if (m == 1) {
            float wrinkle = fbm(float2(q.x * 28. + q.y * 8. + q.z * 21., q.y * 13. + q.x * 6.));
            al *= .586 + .782 * wrinkle;
            float yarn = fbm(float2(148. * q.x + 222. * q.z, 86. * q.y + 56. * q.x));
            al *= .62 + .714 * yarn;
        }
        if (m == 1)
            al *= .92 + .11 * noise((p.xy + p.z * .7) * 4.);
        spec = .045;
        rough = 17.;
        if (m == 17 && q.z > .04) {
            float a1 = letter(atlas,
                              float2((q.x - .087 * (q.y - 1.19) +
                                      .004 * sin(66. * q.y + 19. * q.x) + .003 * cos(105. * q.x)) /
                                             .267 +
                                         .532,
                                     (1.207 - q.y + .0017 * sin(q.x * 58.)) / .269),
                              float4(1024, 768, 640, 700));
            float band = smoothstep(.012, .049, q.x);
            float3 mark = mix(float3(.049, .043, .084), float3(.893, .564, .284),
                              ga(q.xy - float2(.008, 1.12), .019, .071) * 1.27);
            mark = mix(mark, float3(.773, .21, .129), ga(q.xy - float2(-.04, 1.036), .043, .01));
            al = mix(al, mark, a1 * (.71 + .16 * f + .08 * band));
        }
    } else if (m == 9 || m == 15 || m == 16) {
        float3 R = reflect(-E, N);
        float z1 = R.x + .19 * R.z;
        float stripes = .6 * g((z1 - .12) / .073) + g((z1 + .82) / .092) +
                        .57 * g((z1 + .55) / .017) + .85 * g((z1 - .82) / .12);
        emission = (.011 + .087 * max(R.y, .0) + stripes * (m == 16 ? .79 : .27)) * cold;
        al *= m == 16 ? .17 : .64;
        spec = 1.31;
        rough = 77;
    } else if (m == 7 || m == 14 || m == 20) {
        float2 uv = abs(N.y) > .75 ? p.xz : (abs(N.z) > .72 ? p.xy : p.zy);
        float dirt = fbm(uv * 1.71) + .43 * fbm(uv * 17.) + .22 * noise(uv * 216.);
        al *= .43 + .7 * dirt;
        al *= 1. - .27 * fall(.0, .032, abs(fract(uv.x / 2.) - .5));
        if (m == 14) {
            spec = .42;
            rough = 41.;
            al *= .75;
        }
        if (m == 7) {
            spec = .23;
            rough = 25.;
        }
        if (m == 20 && abs(N.z) > .7 && abs(p.x) > 1.2) {
            float2 b = float2((abs(p.x) - 1.84) / 5.84, (4.9 - p.y) / 3.47);
            if (p.x < 0.)
                b.x = 1. - b.x;
            emission = .42 * cold * letter(atlas, b, float4(0, 800, 1024, 706));
        }
    } else if (m == 10) {
        emission = al * 3.21;
        al = 0.;
    } else if (m == 11 || m == 18) {
        float2 uv = q.xy * float2(1, -1) + .5;
        emission = monitor(uv, c, feed, atlas) * (m == 11 ? .78 : 1.);
        if (scene == 4 && frame >= 1166.)
            emission = mix(emission, float3(1.24, 1.13, 1.11), smoothstep(1166., 1171., frame));
        al = 0.;
        spec = 0.;
    } else if (m == 21) {
        emission = al * .85;
        al *= .1;
    }
    if (m == 2) {
        float sebum = fbm(q.xy * 197. + 97. * q.z);
        spec = .128 + .153 * sebum;
        rough = 52.;
        al *= .825 + .227 * sebum + .102 * fbm(q.xy * 46. + 31. * q.z);
        al *= float3(.959, .967, 1.062);
    }
    // Key, soft top light, reflected light, edge from the light well
    float bounce = (.36 + .64 * saturate(.52 + .49 * N.y));
    float incidence = saturate((lam + (skin ? .25 : .084)) / (skin ? 1.25 : 1.084));
    float diffuse = incidence * mix(c.fill.w, 1., shade);
    float3 rimDir = normalize(float3(-.56, .69, -.66));
    float rim = power(dot(N, rimDir), 3.8) * (.21 + edge * .85);
    float gl = spec * power(nh, rough) * shade;
    float3 keyColor = colored ? warm : float3(.803, .868, 1.);
    if (scene == 9)
        keyColor = float3(1.);
    float3 lit =
        (al * (diffuse * keyColor * c.key.w + c.fill.xyz * bounce) + gl * keyColor * .91 * c.key.w);
    lit += al * cold * (rim + .105 * edge) * c.key.w;
    if (scene == 1 || scene == 10) {
        float rail = power(N.x * .72 - N.y * .52 + N.z * .18, 1.71);
        lit += (al * .55 + .021) * cold * rail;
        if (frame >= 295. && frame < 415. && (m == 1 || m == 22 || m == 3))
            lit += cold * al * .91 * power(N.x * .738 + N.z * .589, 2.);
        if (m == 14) {
            float tracks =
                power(.5 + .5 * cos(46.54 * p.x), 8.) + .51 * power(.5 + .5 * sin(27. * p.z), 12.);
            float scratch = power(.5 + .5 * sin(212. * p.x + .44 * noise(p.xz * 75.)), 6.);
            float lustre = power(noise(p.xz * float2(8., 19.)), 2.) * power(N.y, 2.);
            lit += cold * (.041 + .087 * scratch + .163 * tracks + .67 * lustre) *
                   (.42 + .58 * shade) * (.24 + .76 * power(N.y, 2.));
        }
        if (scene == 10 && (m == 22 || m == 1 || m == 9)) {
            lit *= .83 + .13 * smoothstep(.09, .6, p.y);
            if (m == 22)
                lit += al * cold * (.17 + 1.05 * power(.87 * N.x + .371 * N.z + .31 * N.y, 2.28));
        }
        if (m == 9 && p.y < .023)
            lit += cold * .762 * power(dot(N, normalize(float3(.56, .74, .38))), 3.8) *
                   (.21 + .81 * noise(p.xz * 7.1));
        if (m == 9 && p.y > .023)
            emission *= .292;
        if ((m == 1 || m == 3) && scene == 1 && frame < 183.)
            lit *= .53 + .32 * shade;
        if ((m == 1 || m == 3) && scene == 1 && frame >= 295.)
            lit *= .482 + .473 * smoothstep(-.329, .221, p.x);
        if (m == 11)
            emission *= 1.314;
        if (m == 7) {
            float a1 = g((p.y - .51) / .94) * (.44 + .56 * smoothstep(-.85, .61, p.x));
            float a2 = g((p.y - 2.37) / .68) * (.25 + .36 * cos(2.5 * p.z));
            float side = smoothstep(-.39, .86, p.x);
            float wall = .141 + 1.273 * a1 + .861 * a2;
            float pat = .65 + .46 * fbm(float2(p.z * 1.452 + p.y * .789, p.y * 4.22));
            float band = 1. - .93 * g((p.z + 9.71) / 2.31);
            lit = cold * al * wall * pat * band * (.471 + 1.292 * side);
            if (p.z < -16.)
                lit *= .426;
            float striations = .65 + .41 * noise(float2(p.z * 3.126, p.y * 5.32)) +
                               .43 * fbm(float2(17.1 * p.z + p.y * 3., p.y * 6.2));
            lit *= striations;
            if (frame >= 295. && frame < 377.)
                lit += cold * (.19 + 1.048 * smoothstep(.48, .951, p.x)) * g((p.y - .733) / .519) *
                       (.327 + .78 * pat) * smoothstep(-24., -16., p.z);
            if (frame < 183.)
                lit *= .76 + 1.01 * power(-p.x, 1.3);
            if (frame < 183. && p.z < -8.6)
                lit *= .171;
            if (scene == 10)
                lit *= .556;
        }
    } else if (scene == 4 || scene == 7) {
        if (m == 9 || m == 20 || m == 0) {
            lit *= .533;
            emission *= .188;
        }
        float d = length(p - float3(0, 4., -12.));
        float a0 = (.35 + .65 * exp(-.08 * d)) *
                   (.13 + .91 * power(dot(N, normalize(float3(0, 4., -12.) - p)), 1.6));
        lit += cold * (al * .44 + .1 * edge) * a0;
    } else if (scene == 3 || scene == 6 || scene == 12) {
        if (m == 20 || m == 7)
            lit *= .374;
        if (m == 20 && scene == 6)
            emission *= 3.064;
        if (m == 20 && scene == 3)
            emission *= 1.904;
        if (m == 16 && scene == 12)
            emission *= 2.91;
        float beam = g(p.x / 1.22) * g((p.z + 7.) / 5.);
        if (m == 14)
            lit += cold * beam * (frame > 752. ? .329 : .71);
        if (colored)
            lit += warm * al * (.017 + .079 * power(-N.x * .68 + N.z * .66, 2.));
        if (m == 6)
            lit += al * .39 * power(N.y + .34 * N.x, 2.);
        if (scene == 3 && frame < 430.)
            lit *= .716 + .284 * smoothstep(184., 194., frame);
        if (scene == 3 && m == 6) {
            lit += al * .121;
            lit *= .454 + .68 * smoothstep(-.47, .519, N.x);
        }
        if (scene == 3 && frame < 576.) {
            if (m == 17 || m == 12) {
                lit += al * (.159 + .23 * power(N.z, 1.2));
                lit *= float3(1.017, 1.058, 1.276);
                if (m == 17)
                    lit *= .939 + .12 * smoothstep(-.027, .029, q.x);
            }
            if (m == 0 || m == 9)
                lit += float3(.064, .077, .098) * power(N.y * .69 + N.z * .87, 2.1);
            if (m == 6)
                lit *= float3(1., 1.021, 1.14);
            if (m == 2) {
                lit += al * (.097 + .23 * power(N.y + .36 * N.z, 2.1));
                lit += float3(.367, .36, .37) * power(N.x * .742 + N.y * .237 + N.z * .634, 21.) *
                       shade;
                if (q.y > 1.207) {
                    float ridge = ga(float2(q.x - .067, q.y - 1.311 - .392 * q.x), .071, .011);
                    lit += warm * .133 * ridge;
                    lit *= 1. - .496 * ga(float2(q.x - .053, q.y - 1.311), .042, .023);
                }
            }
            if (m == 4) {
                lit += al * (.062 + .286 * power(N.z * .576 + N.x * .773 + N.y * .16, 2.2));
                lit += float3(.187, .14, .105) * power(-N.y * .669 + N.z * .618 + N.x * .442, 4.8);
                lit *= float3(.994, 1.027, 1.089);
            }
            if (m == 13)
                lit = lit * .798 + al * .171;
            if (m == 2 || m == 4) {
                lit *= float3(.901, .992, 1.073);
                lit += float3(.759, .803, .893) * power(N.x * .842 + N.z * .487 + N.y * .328, 43.) *
                       shade;
                lit += float3(.418, .337, .271) *
                       power(N.z * .828 + N.y * .318 - N.x * .449, 6.74) * shade;
                lit *= 1. - .348 * g((q.y - .008) / .021) * g((abs(q.x) - .031) / .023);
            }
            if (frame > 520. && colored) {
                float k = smoothstep(527., 536., frame) * fall(561., 566., frame) +
                          smoothstep(570., 575., frame);
                lit *= .139 + .861 * k;
                if (m == 6)
                    lit += al * .04;
            }
        }
        if (scene == 3 && m == 4)
            lit *= .907;
        if (scene == 3 && m == 17)
            lit += al * .145;
        if (scene == 3 && frame >= 765. && frame < 837.) {
            if (m == 1 || m == 3)
                lit *= .36;
            if (m == 20 || m == 9 || m == 0) {
                lit *= .34;
                emission *= .41;
            }
            if (colored)
                lit *= .862;
            if (m == 14)
                lit *= .673;
        }
        if (scene == 12 && m == 16)
            emission *= .17 + .81 * power(N.x * .86 + N.z * .38, 1.8) +
                        .51 * power(-N.x * .76 + N.z * .59, 4.);
        if (scene == 12 && m == 9)
            emission *= .19;
        if (scene == 12 && m == 1)
            lit *= .37;
        if (scene == 6 && colored) {
            lit += al * cold * (.378 + .714 * edge) * power(-N.x + .36 * N.y, 1.83);
            if (m == 6)
                lit += .354 * al * power(N.y - .369 * N.x, 1.8);
            if (m == 13)
                lit += al * .169;
            if (m == 17)
                lit += al * .085;
            lit *= .599 + .771 * saturate(-N.x);
            lit += cold * al * (.77 * power(-N.x + .183 * N.y + .217 * N.z, 6.) + .147 * edge);
            if (m == 12 || m == 13)
                lit += al * .162;
            if (m == 2 || m == 4 || m == 6 || m == 17 || m == 13 || m == 12) {
                float lightFront = power(dot(N, normalize(float3(-.922, .352, .144))), 3.);
                lit *= float3(.724, .727, .788);
                lit += float3(.437, .502, .653) * al * lightFront;
                lit += float3(.262, .305, .394) * power(-N.x + .18 * N.y, 9.);
                if (m == 12)
                    lit += float3(.32, .328, .35);
                if (m == 17)
                    lit = lit * (.743 + .26 * lightFront) + float3(.056, .061, .084);
                if (m == 6)
                    lit *= .695;
                if (m == 2 && frame >= 1083.)
                    lit *= .764;
                if (m == 13)
                    lit *= .72 + .48 * lightFront;
                if (m == 2 || m == 4)
                    lit *= .55 + .62 * lightFront;
                if (m == 6)
                    lit += al * float3(.117, .137, .164) * power(N.y, 2.);
                if (m == 4)
                    lit += al * .149;
                if (m == 12 && q.y < .983)
                    lit += .296;
            }
            if (m == 6)
                lit += cold * al * (.283 * power(N.y, 2.33) + .163 * power(-N.x, 1.54));
            if (m == 2 && p.y < .83)
                lit *= .67;
            if (m == 2 && p.y > 1.26)
                lit *= .826;
            if (m == 17) {
                lit += al * float3(.551, .585, .652) * power(-N.x + .58 * N.y, 1.7);
                lit *= .86 + .14 * power(-N.x, 2.);
                lit += al * float3(.233, .251, .319) * (.477 + .524 * power(-N.x + .44 * N.z, 2.));
            }
            if (m == 4) {
                lit *= .779;
                lit += al * float3(.675, .692, .733) * power(-N.x + .317 * N.y, 2.41);
                lit += .31 * al * power(-N.x + .316 * N.z, 1.32);
            }
        }
    } else if (scene == 5 || scene == 11) {
        lit += al * cold *
               (.169 * power(N.y * .67 + N.z * .742, 2.) + 1.2 * power(N.x + .38 * N.y, 3.) * edge);
        if (m == 20 || m == 7)
            lit = cold * al * .535;
        if (scene == 5 && m == 1)
            lit *= .686;
        if (m == 9 || m == 0) {
            emission *= .14;
            lit += float3(.201, .22, .232) * smoothstep(4.2, 5.5, a.depth);
        }
        if (m == 9 || m == 0)
            lit *= .26;
        if (m == 3 || m == 1 || m == 5 || m == 19) {
            float edgeRay = power(dot(N, normalize(float3(.317, .333, .907))), 2.2);
            lit *= .61 + .33 * smoothstep(-.3, .58, N.z);
            lit += al * cold * (edgeRay * 1.043 + .177 * edge) * (.414 + .79 * shade);
            if (m == 3 || m == 5)
                lit *= .85;
            if (m == 19)
                lit *= .082;
        }
        if (scene == 11 && (m == 1 || m == 3)) {
            float blast = power(N.z * .916 + N.y * .31 + N.x * .44, 1.88);
            lit += cold * al * (1.26 * blast + .244) * (.429 + .571 * shade);
        }
        if (m == 1 || m == 3)
            lit += cold * al *
                   (.19 * power(N.z - .31 * N.x, 3.) + 1.14 * power(.997 * N.x + .179 * N.y, 3.));
        if (scene == 5 && (m == 3 || m == 1 || m == 5 || m == 22)) {
            float backKey = dot(N, normalize(float3(.736, .281, .676)));
            float grazing = power(backKey, 3.9);
            float specRim = power(dot(N, normalize(float3(.099, .43, .9))), 12.);
            float lift = smoothstep(.84, 3.67, a.depth);
            lit = lit * (.355 + .67 * lift) +
                  cold * (m == 1 ? al : al * .87) *
                      (.942 * grazing + .51 * specRim + .47 * power(N.y, 4.)) *
                      (.184 + .831 * shade);
            if (m == 3)
                lit += cold * .18 * power(N.z + .36 * N.x, 8.) * (.15 + .85 * shade);
            if (m == 1)
                lit += cold * .11 * al * power(N.z + .288 * N.y, 5.);
            lit *= .884 + .135 * noise(q.xy * 213. + q.z * 139.);
        }
        if (scene == 5 && (m == 0 || m == 9) && a.depth > 4.62)
            lit = float3(.288, .317, .365);
        if (scene == 5 && (m == 3 || m == 1 || m == 5 || m == 22)) {
            float rake = power(dot(N, normalize(float3(-.047, .23, .971))), 4.2);
            float specL = power(dot(N, normalize(float3(-.437, .32, .86))), 14.);

            float lift = .38 + .62 * shade;
            if (m == 1)
                lit =
                    lit * 1.08 + cold * al * (1.29 * rake + .747 * power(N.y, 3.21) + .133) * lift;
            if (m == 3 || m == 5)
                lit += cold * ((al * (.747 * rake + .334 * power(N.y, 5.) + .044) + .159 * specL) *
                               (.68 + .311 * shade));
            if (m == 1)
                lit *= .891;
            if (m == 22)
                lit += cold * .062 * rake;
        }
        if (scene == 11 && m == 3)
            lit += cold * (.174 + .494 * power(N.z + .26 * N.y, 3.2));
        if (scene == 11 && m == 1)
            lit += cold * (.247 + .208 * power(N.z + .34 * N.y, 3.2));
    } else if (scene == 9) {
        lit = al * (.077 + 1.396 * incidence * (.829 + .171 * shade)) + gl * .56;
        if (m == 5)
            lit = al * .196 + gl * .72;
        if (m == 19) {
            lit = al * .056;
            emission = 0.;
        }
        if (m == 3) {
            lit *= .197 + .803 * fall(.033, .061, abs(q.x - .003));
            lit *= 1. - .547 * ga(float2(abs(q.x) - .025 + .33 * (.046 + q.y), q.y + .063), .00162,
                                  .027);
            lit *= 1. - .24 * ga(float2(abs(q.x) - .029, q.y), .025, .014);
            lit *= 1. - .851 * ga(float2(q.x, q.y + .047), .021, .008);
            lit *= 1. - .755 * ga(float2(q.x, q.y + .0715), .025, .0049);
            lit += .312 * ga(float2(q.x, q.y + .082), .016, .005);
            lit *= 1. - .172 * g((q.y + .004) / .018);
        }
        if (m == 21)
            emission *= 1.13;
        if (m == 9)
            lit *= .28;
    }
    if (m == 19 && scene != 9) {
        lit = al * (.089 + .446 * diffuse);
        emission = 0.;
    }
    if (scene == 3 && frame < 576.) {
        if (m == 4 || m == 2) {
            lit *= float3(.807, .805, .869);
            lit += float3(.257, .204, .191) * power(nh, 86.) * shade;
            if (m == 4)
                lit *= .773 + .209 * smoothstep(-.036, .021, q.x);
            lit += al * float3(.077, .046, .036) * (1. - shade) * saturate(.77 + lam);
        }
        if (m == 6) {
            float light = 1.32 * smoothstep(.012, .146, q.y) + .236 * smoothstep(.0, .09, q.x);
            lit *= float3(.969, .971, .965);
            lit += float3(.372, .343, .33) * al * light * (.127 + .746 * shade);
        }
        if (m == 2) {
            float rim1 = power(dot(N, normalize(float3(.563, .633, .529))), 18.);
            float mid = power(dot(N, normalize(float3(.866, .247, .411))), 13.);
            lit *= float3(.946, .937, .953);
            lit += float3(.611, .513, .478) * rim1 * (.30 + .70 * shade);
            lit += float3(.286, .307, .376) * mid * shade;
            lit += float3(.147, .067, .064) * power(N.z, 2.);
        }
        if ((m == 2 || m == 4) && frame < 428.)
            lit *= .913 + .177 * smoothstep(-.079, .068, p.x);
        if (m == 6)
            lit += .089 * al;
        if (m == 0 && q.x < -.42)
            lit += .123 * al + .098 * power(N.y, 2.);
        if (m == 17)
            lit *= float3(.945, .992, 1.048) * (.918 + .131 * smoothstep(-.132, .105, q.x));
        if (m == 2 || m == 4)
            lit += float3(.239, .157, .112) *
                   power(dot(N, normalize(float3(-.23, .78, .58))), 18.) * shade;
        if (m == 4)
            lit += .059 * al * saturate(.65 + N.z);
        if (m == 12 && q.y < 1.0)
            lit += .174;
        if (m == 12)
            lit += float3(.369, .367, .351);
        if (m == 2)
            lit += .154 * al * power(N.y + .425 * N.z, 4.) +
                   .276 * warm * power(.568 * N.z + .647 * N.x + .508 * N.y, 15.) * shade;
        if (m == 17)
            lit *= float3(1.081, .996, 1.04);
        if (m == 4) {
            float front = smoothstep(-.043, .014, q.z);
            float2 uv = float2(abs(q.x), q.y);
            float subtone = noise(q.xy * 842. + q.z * 432.);
            float sheen = .59 + .96 * subtone;
            float cross = smoothstep(-.044, .049, q.x);
            float sideLight = power(dot(N, normalize(float3(.68, .221, .699))), 6.);
            float catchLight = power(dot(N, normalize(float3(.586, .247, .772))), 27.);
            float sweating = .65 * ga(uv - float2(.018, .039), .035, .018) +
                             .69 * ga(uv - float2(.035, -.026), .026, .017) +
                             .84 * ga(uv - float2(.006, -.028), .008, .023) +
                             .37 * ga(uv - float2(.018, -.088), .036, .016);
            lit *= float3(.972, 1.053, 1.132) * (.733 + .365 * cross);
            lit += al * float3(.853, .983, 1.095) * (.083 + .342 * sideLight) *
                   smoothstep(.004, .053, q.x);
            lit += warm * sheen * (.429 * catchLight + .112 * sideLight) * sweating;
            lit += .144 * al * front * ga(uv - float2(.006, -.073), .024, .009);
            lit *= 1. - .312 * front * ga(uv - float2(.029, -.0021), .021, .013);
            float broad = ga(q.xy - float2(.038, -.012), .027, .081) +
                          .48 * ga(q.xy - float2(.016, .038), .039, .018);
            float diffusePlane = smoothstep(-.023, .061, q.x + .032 * N.x);
            float jawLine = ga(uv - float2(.067, -.067), .027, .054);
            lit *= .52 - .105 * jawLine;
            lit += al * broad * .224 + .222 * al * diffusePlane * front;
            lit += al * .151 * front * ga(q.xy - float2(.006, -.016), .033, .068);
            lit += float3(.139, .144, .156) *
                   power(dot(N, normalize(float3(.398, .47, .848))), 18.) * broad;
            lit += al * .068 * front * smoothstep(-.021, .024, q.x);
            lit *= 1. - .296 * front * ga(uv - float2(.025, -.001), .016, .014);
            lit *= float3(.941, 1.094, 1.282);
            lit += .182 * al * ga(q.xy - float2(.019, -.068), .034, .027);
            lit *= 1. - .26 * ga(q.xy - float2(.051, -.039), .019, .017);
            lit += .198 * al * ga(q.xy - float2(.017, .017), .022, .028);
            lit += .055 * al * ga(q.xy - float2(.026, -.013), .019, .015);
            lit += .079 * al * ga(q.xy - float2(-.017, -.082), .037, .024);
            lit *= 1. - .196 * ga(uv - float2(.011, -.064), .014, .003);
            lit += warm * .154 * ga(uv - float2(.017, -.021), .019, .009) *
                   power(N.z + .414 * N.x, 2.27);
            lit *= 1. - .194 * front * ga(uv - float2(.009, -.047), .017, .007);
            lit += float3(.12, .105, .095) * power(dot(N, normalize(float3(-.68, .736, .14))), 9.);
        }
        if (m == 2) {
            float f = fbm((p.xy + p.z * .73) * 183.);
            float key = power(dot(N, normalize(float3(.452, .572, .673))), 18.);
            float sweat = power(dot(N, normalize(float3(.383, .553, .751))), 69.);
            float skinGlint = power(dot(N, normalize(float3(-.561, .716, .457))), 49.);
            lit *= float3(.803, .817, .836) * (.566 + .584 * f);
            lit += (.414 * key + 1.47 * sweat + .659 * skinGlint) * (.39 + .8 * f) * warm *
                   mix(.31, 1., shade);
            lit += float3(.172, .112, .097) * power(dot(N, normalize(float3(.45, .061, .89))), 4.);
            lit *= .63 + .296 * smoothstep(-.66, .39, p.x);
            if (q.y > 1.19 && q.y < 1.58)
                lit *= mix(1., .62 + .316 * smoothstep(-.023, .108, q.x),
                           smoothstep(1.19, 1.274, q.y));
            if (p.y > 1.194 && p.y < 1.47) {
                float cap = smoothstep(1.194, 1.284, p.y) * fall(1.388, 1.47, p.y);
                float local = 1. - smoothstep(.09, .15, abs(q.x));
                lit += warm * cap * (.13 + .286 * (1. - local)) *
                       power(dot(N, normalize(float3(-.132, .751, .643))), 47.) * (.36 + 1.12 * f);
                lit += warm * cap * (.198 + 1.21 * smoothstep(.102, .174, abs(q.x))) *
                       power(dot(N, normalize(float3(.201, .345, .916))), 21.) * shade;
                lit += warm * cap * 1.024 *
                       power(dot(N, normalize(float3(-.283, .511, .815))), 44.) * (.56 + .74 * f);
                lit *= .91 + .129 * smoothstep(1.2, 1.4, p.y);
            }
            if (q.y < .059 && q.y > -.059 && abs(q.x) < .074 && abs(q.z) < .097)
                lit += .58 * al * power(N.z + .431 * N.y, 2.);
            lit += float3(.089, .058, .053) * power(N.z, 4.);
            lit += warm * .548 * power(dot(N, normalize(float3(-.421, .846, .373))), 37.) * shade;
        }
        if (m == 6) {
            float patch = fbm(float2(q.x * 84. + q.y * 34., q.y * 132. - 46. * q.z));
            lit *= .538 + .563 * patch;
            lit += al *
                   (.272 * smoothstep(.041, .13, q.y + .31 * q.x) +
                    .126 * smoothstep(.021, .096, q.x)) *
                   (.73 + patch);
            lit *= 1. - .43 * ga(q.xy - float2(-.054, .064), .066, .069);
            lit *= .595 + .435 * smoothstep(-.085, .044, q.x + .404 * q.y);
            float arc = smoothstep(.063, .139, q.y + .362 * q.x);
            lit += al * arc * (.151 + .383 * patch);
            float centerLight = smoothstep(-.021, .062, q.x + .049 * smoothstep(.053, .117, q.y));
            lit += al * (.093 + .34 * patch) * centerLight;
            lit *= .583 + .562 * patch + .065 * noise(q.xy * 1121.);
            lit += .172 * al * ga(q.xy - float2(-.043, .083), .033, .029);
            lit += al * ga(q.xy - float2(.079, .02), .022, .035) * .691;
            lit += al * ga(q.xy - float2(-.062, .083), .047, .026) * .177;
            lit *= 1. - .316 * ga(q.xy - float2(-.009, .123), .037, .014);
            lit += al * ga(q.xy - float2(.064, .037), .028, .041) * (.08 + .55 * patch);
            lit += al * .446 * ga(q.xy - float2(-.044, .115), .025, .025) * (.4 + .94 * patch);
            lit += .092 * al * power(dot(N, normalize(float3(.52, .44, .73))), 2.);
            lit *= float3(1.01, 1.018, 1.133);
        }
        if (m == 17)
            lit *= .969 + .279 * smoothstep(-.04, .038, q.x);
        if (m == 12 && q.y < .1)
            lit *= .269;
        if (m == 5) {
            lit *= .439 + .61 * smoothstep(.006, .037, q.x);
            emission *= .396 + .961 * smoothstep(.006, .038, q.x);
        }
        if (m == 6 && frame > 520.)
            lit *= .384;
        if (m == 2 && frame > 520.) {
            float low = fall(.741, 1.041, p.y);
            float lamp = smoothstep(529., 536., frame) * fall(561., 570., frame);
            lit *= .519 + .34 * low;
            lit += al * low * (.24 + lamp * .479) * (.56 + .44 * power(N.z, 3.));
            lit += low * warm * lamp * .533 * power(N.z * .712 + N.x * .56 + N.y * .233, 11.);
        }
        if (m == 2)
            lit *= mix(.603 + .176 * power(N.z, 2.), 1., smoothstep(.729, .925, p.y));
        if (m == 2 && p.y > 1.1)
            lit += warm * .427 * power(dot(N, normalize(float3(-.391, .711, .583))), 22.) * shade;
        if (m == 12 && q.y > .21)
            lit *= float3(.978, .986, 1.09);
        if (m == 12 && frame > 520. && p.y < .41)
            lit *= .572;
        if (m == 2 && frame > 520.)
            lit *= .823 + .177 * smoothstep(.773, .937, p.y);
        if (m == 2 && p.y > 1.23 && frame < 428.)
            lit *= .943 + .078 * smoothstep(-.012, .14, q.x);
        if (m == 17) {
            lit *= float3(.944, 1.034, 1.129);
            lit += .138 * al * power(N.y + .692 * N.z, 2.3);
            lit *= 1. - .157 * ga(q.xy - float2(-.051, 1.18), .06, .086);
        }
        if (m == 13)
            lit += al * .115 * power(dot(N, normalize(float3(.776, .41, .49))), 3.);
    }
    if (scene == 11 || scene == 5) {
        bool fabric = m == 1;
        if (m == 1 || m == 3 || m == 5 || m == 19 || m == 22) {
            float2 uv0 = float2(q.x + .788 * q.z, q.y + .163 * q.x);
            float grain = fbm(uv0 * 197.4);
            float loft = fbm(uv0 * float2(67., 37.) + 5.2 * grain);
            float3 projector = normalize(float3(-.444, .204, .908));
            float nd = dot(N, projector);
            float sidelight = power(dot(N, normalize(float3(-.201, .43, .871))), 2.62);
            float occl = .28 + .72 * shade;
            float kick = power(dot(N, normalize(float3(.78, .18, .63))), 2.37);
            float softness = power(nd * .84 + .16, 1.16);
            float fiberLight = .62 + .37 * grain + .366 * loft;
            float scatter = power(dot(N, normalize(float3(-.51, .26, .817))), 17.);
            float3 tone = mix(float3(.66, .74, .866), float3(.71, .785, .932), sidelight);
            float neckAO = 1.;
            if (m == 3) {
                float front = smoothstep(-.02, .012, q.z);
                float noseFold =
                    g((abs(q.x) - .018 + .32 * (q.y + .046)) / .0031) * g((q.y + .059) / .022);
                float cheek = ga(float2(abs(q.x) - .043, q.y + .041), .022, .019);
                float lip = g((q.y + .07) / .009) * g(q.x / .026);
                float eyes = ga(float2(abs(q.x) - .031, q.y + .001), .019, .0074);
                float temporal = ga(float2(abs(q.x) - .064, q.y - .004), .009, .028);
                al *= 1. - front * (.43 * eyes + .22 * cheek + .22 * noseFold + .27 * lip) -
                      .149 * temporal;
                al *= .831 + .269 * grain + .064 * loft;
                if (q.y < .16) {
                    float scalp = smoothstep(.025, .06, q.y + .043 * fall(-.11, .011, q.z));
                    al *= 1. - .132 * scalp;
                    neckAO = 1. - .27 * ga(float2(q.y + .119, q.z + .03), .022, .074);
                } else if (q.y < .72)
                    neckAO = .71 + .17 * power(N.z, 1.);
            }
            if (scene == 11) {
                float diffuseFront =
                    softness * 1.08 + .262 * sidelight + .143 * kick + .402 * power(N.y, 2.17);
                if (fabric) {
                    float softFill = .19 + .082 * power(-N.x, 2.);
                    float drape = grain * .18 + loft * .193 + .789;
                    lit = al * tone * (softFill + (.183 + .84 * occl) * diffuseFront) * drape;
                    lit += al * tone * (.75 * power(N.y, 1.83) + .26 * edge) * fiberLight;
                    float cotton = fbm(float2(uv0.x * 31.4, uv0.y * 12. + uv0.x * 8.3));
                    float rimFront = power(dot(N, normalize(float3(-.512, .191, .886))), 1.58);
                    float sky = power(dot(N, normalize(float3(-.632, .69, .375))), 2.47);
                    lit += tone * al * (1.234 * rimFront + .782 * sky + .091) *
                           (.603 + .872 * cotton) * (.412 + .588 * shade);
                    lit *= 1. - .39 * smoothstep(.126, .208, abs(q.x)) * g((q.y - .348) / .076) *
                                    power(-N.x + .05, 2.);
                    lit *= 1. - .124 * g((q.y - .388) / .066) * smoothstep(.153, .23, abs(q.x));
                } else if (m == 19) {
                    lit = al * .625;
                } else {
                    lit =
                        al * tone * neckAO *
                        (.081 + (.609 + .391 * occl) * (1.51 * softness + .163 * kick +
                                                        .154 * power(N.y, 3.) + .425 * sidelight));
                    lit +=
                        tone *
                        (.34 * scatter + .259 * power(N.y * .935 + N.z * .354, 12.) + .14 * edge) *
                        occl;
                    if (m == 5) {
                        lit *= .23;
                        emission *= .31;
                    }
                    if (m == 3) {
                        lit += float3(.21, .27, .32) *
                               power(-N.x * .56 + .29 * N.y + .814 * N.z, 2.16);
                        if (q.y < .16) {
                            lit += .23 * power(N.y * .85 + N.z * .46, 4.);
                            lit *= 1. - .121 * smoothstep(.033, .064, q.y);
                            float plane = ga(float2(abs(q.x) - .053, q.y + .037), .021, .044) *
                                          smoothstep(-.054, -.021, q.z);
                            float earlobe = ga(float2(abs(q.x) - .077, q.y + .021), .012, .024);
                            lit *= 1. - .38 * plane;
                            lit *= .423 + .724 * smoothstep(-.067, .009, q.z);
                            lit += .571 * earlobe * power(-N.x + .2 * N.z, 1.5);
                        } else {
                            lit *= .71;
                            lit *= .615 + .493 * smoothstep(-.49, .314, N.z);
                        }
                    }
                }
                if (m == 1) {
                    lit *= .82 + .303 * power(-N.x + .55 * N.z, 2.);
                    lit *= .75 + .242 * smoothstep(-.127, .171, q.z);
                    lit += tone * al * .43 * power(-N.x + .63 * N.z, 2.3);
                }
                if (m == 22)
                    lit *= .59;
            } else {
                lit *= .78;
                lit += al * tone * (.21 + .88 * shade) *
                       (.89 * sidelight + .84 * kick + .54 * power(N.y, 3.)) * fiberLight;
                float rimLight = power(N.z + .19 * N.y + .23 * N.x, 4.15);
                float indirect = power(N.y * .793 + N.z * .669, 6.);
                lit += al * tone * (1.41 * rimLight + .85 * indirect) * (.37 + .63 * shade);
                lit *= .417 + .566 * smoothstep(-.53, .055, N.x);
                if (m == 3)
                    lit *= .84 * neckAO;
                if (m == 1)
                    lit *= .69 + .36 * grain + .21 * loft;
            }
        }
    }
    if (scene == 1 || scene == 10) {
        float dist = a.depth;
        bool wide = frame < 183.;
        if (m == 1 || m == 3 || m == 22 || m == 5) {
            float range =
                wide ? 1. - smoothstep(5.95, 7.2, dist) : 1. - smoothstep(2.72, 3.43, dist);
            float stripe = power(dot(N, normalize(float3(.91, .14, .391))), 1.78);
            float grazing = power(dot(N, normalize(float3(.935, -.33, .122))), 1.42);
            float3 edgeKey = float3(.738, .831, .989);
            float loft = fbm((q.xy + .524 * q.z) * 296.2);
            float glow = .53 + .47 * shade;
            lit *= .68 + .23 * range;
            lit *= .547 + .452 * range;
            lit += edgeKey * al * (.443 + .77 * loft) * glow * (.24 + .76 * range) *
                   (.78 * stripe + .47 * grazing + .27 * power(N.y, 4.61));
            if (wide) {
                lit *= .38 + 1.07 * smoothstep(.079, .238, p.x + .023);
                if (m == 1)
                    lit += cold * al * .52 * range *
                           power(N.z * .61 + N.x * .41 + .35 * N.y, 2.62) *
                           smoothstep(.42, .97, p.y);
                if (m == 1)
                    lit += cold * al * (.17 + .77 * power(N.y + .691 * N.x, 2.)) * range *
                           (.64 + .36 * shade) * g((p.x + .074) / .119) * fall(.42, .669, p.y);
                if (m == 1) {
                    lit += cold * al * .154 * stripe * fall(.52, .904, p.y);
                    lit *= .896 - .141 * stripe;
                    lit += cold * al *
                           (.079 + .363 * power(N.z * .814 + N.y * .333 - .21 * N.x, 3.)) * range *
                           smoothstep(.269, .806, p.y);
                    lit += cold * al * range * (.18 + 1.435 * power(N.x * .897 + N.y * .446, 2.)) *
                           g((p.x + .067) / .122) * g((p.y - .461) / .174);
                    float legLight = power(dot(N, normalize(float3(.863, .088, .517))), 2.34);
                    lit += al * range * float3(.863, .887, 1.) * 1.87 * legLight *
                           g((p.y - .362) / .338) * smoothstep(-.09, .039, p.x);
                    lit += al * cold * .827 * range * power(N.x * .992 + N.z * .07, 1.93) *
                           g((p.y - .91) / .45);
                    lit *= .427 + .573 * smoothstep(.05, .331, p.y);
                }
                if (m == 1)
                    lit *= 1. - .24 * smoothstep(1.14, 1.44, p.y);
                if (m == 3)
                    lit *= 1. - .29 * smoothstep(1.33, 1.55, p.y);
                lit *= .538 + range * .569;
                if (m == 3)
                    lit *= 1.54;
                if (m == 1 && p.y < .646)
                    lit *= 1.104;
            } else if (scene != 10) {
                lit += edgeKey * al * glow * (stripe + .41 * power(N.z + .42 * N.x, 2.)) * 2.22 *
                       range;
                lit *= .126 + 1.113 * smoothstep(-.117, .224, p.x);
                lit *= .914 - .852 * fall(.57, 1.49, dist);
                if (m == 1)
                    lit += cold * al * .623 * power(N.z + .49 * N.y, 3.) * range *
                           smoothstep(.39, 1.4, dist);
                if (m == 1)
                    lit *= 1. - fall(-.197, -.041, q.y) * (.179 + .711 * power(-N.y, 1.4));
                if (m == 3)
                    lit += al * float3(.19, .138, .097);
            } else {
                lit += edgeKey * al * glow * (stripe + .391 * power(N.z + .3 * N.x, 2.)) * 1.87;
                lit *= .15 + 1.143 * smoothstep(-.142, .154, p.x + .016);
                lit *= .44 + .55 * smoothstep(.5, 1.48, dist);
            }
            lit *= .902 + .196 * loft;
        }
        if (m == 11) {
            emission = emission * float3(.61, 1.05, 1.65) + float3(.012, .033, .091);
        }
        if (m == 0 && p.z < -14.)
            lit = cold * .012;
        if (m == 9 && p.y < .033)
            lit *= (wide ? .751 : 1.15);
        if (m == 14 && wide)
            lit *= .813;
        if (m == 7) {
            float seam = fbm(float2(p.z * 2.98 + p.y * .877, p.x * 3.25 + p.y * 1.43));
            float mottling = fbm(p.xy * 17.2 + float2(p.z * 11.8, p.z * 22.4));
            float marking = smoothstep(.42, .713, seam);
            float panel = power(.51 + .49 * cos(p.z * 2.428 + .123 * seam), 3.8);
            float sky = smoothstep(.36, 1.35, p.x) * g((p.y - .369) / .597);
            float top = g((p.y - 2.28) / .36) * g((p.x - .08) / .754);
            lit *= .61 + .67 * seam + .67 * (mottling - .5);
            lit *= .89 + .231 * marking;
            if (wide) {
                lit *= .66 + .59 * sky;
                lit += cold * top * (.03 + panel * (.61 + 1.21 * marking)) *
                       smoothstep(-11., -5., p.z);
                lit += cold * .26 * marking * smoothstep(.57, .68, p.x) * g((p.y - 1.57) / .47);
                lit *= 1. - .926 * fall(-10., -6., p.z);
            } else if (scene == 1) {
                lit *= .91 + .52 * sky;
                lit += .74 * cold * fall(-4., -1., p.z) * smoothstep(.42, 1., p.x);
                lit += cold * top * (.4 + marking) * smoothstep(-5., -9., p.z);
            } else
                lit *= 1.26;
        }
    }
    // The moving key has a white hot core and a softer reflected side.
    if (scene == 3 && frame < 576.) {
        if (m == 4) {
            float2 u = float2(abs(q.x), q.y);
            float skinSide = smoothstep(-.019, .022, q.z);
            float wrap = saturate(.443 + .46 * N.x + .126 * N.y + .26 * N.z);
            float socket = ga(u - float2(.031, -.001), .019, .017);
            float lip = ga(u - float2(.001, -.068), .016, .004);
            float corner = ga(u - float2(.014, -.071), .005, .0029);
            float keyPlane = smoothstep(-.009, .047, q.x + .009 * N.x);
            float cheek = ga(q.xy - float2(.043, -.026), .026, .045);
            float tzone = ga(q.xy - float2(.005, -.032), .014, .021);
            float hot = ga(q.xy - float2(.038, .032), .025, .029);
            float malar = ga(q.xy - float2(.038, -.022), .026, .021);
            float chin = ga(u - float2(.014, -.093), .028, .017);
            float bounce = ga(q.xy - float2(-.024, -.057), .053, .049);
            float keyBand = ga(q.xy - float2(.031, -.008), .018, .091);
            float3 reflected =
                float3(.896, .694, .607) * (.108 + wrap * .462) * (.41 + .59 * shade);
            lit = lit * float3(.773, .804, .795) + reflected * (bounce * .246 + keyPlane * .427);
            lit += float3(.92, .81, .767) *
                   (.159 * hot + .121 * tzone + .208 * cheek + .062 * keyBand) * wrap * skinSide;
            lit *= float3(.968, .978, 1.06);
            float upper = ga(q.xy - float2(.036, .033), .018, .034);
            lit *= 1. - .158 * upper - .281 * ga(q.xy - float2(.021, -.028), .017, .023);
            lit += float3(.186, .136, .113) * bounce * (.5 + .5 * power(N.z, .6)) * (1. - socket);
            lit += float3(.157, .12, .091) * ga(q.xy - float2(-.016, .032), .021, .041) *
                   power(N.y * .33 + N.z * .75, 3.);
            lit += float3(.088, .056, .038) * ga(q.xy - float2(-.018, -.022), .019, .018) *
                   power(N.z, 2.);
            lit += float3(.176, .186, .187) * ga(q.xy - float2(.05, -.025), .009, .061);
            lit *= 1. - .198 * ga(q.xy - float2(.017, -.063), .023, .024);
            lit += .149 * ga(q.xy - float2(-.005, -.034), .008, .006) * power(N.z, 4.);
            lit += float3(.51, .455, .369) * skinSide * chin * keyPlane * .203;
            lit += float3(.174, .141, .12) * powr(wrap, 5.) * malar;
            lit *= 1. - .37 * socket - .142 * lip - .6 * corner;
            lit *= 1. - .257 * ga(float2(abs(q.x) - .008, q.y + .046), .007, .005);
            lit *= 1. - .213 * ga(q.xy - float2(.006, .032), .023, .028);
            lit += float3(.051, .041, .036) * ga(q.xy - float2(-.019, .027), .042, .019);
            lit += float3(.126, .109, .096) * ga(q.xy - float2(.009, -.075), .011, .0025);
            lit += float3(.051, .032, .031) * ga(q.xy - float2(-.007, -.071), .019, .004);
            lit *= 1. - .192 * ga(q.xy - float2(.028, -.048), .014, .018);
        }
        if (m == 19)
            lit += al * .482;
        if (m == 4) {
            float2 uv = float2(abs(q.x), q.y);
            float hollow = ga(uv - float2(.032, -.001), .016, .011);
            lit *= 1. - .27 * hollow;
            lit *= 1. - .137 * ga(q.xy - float2(-.032, -.051), .041, .036);
            lit *= 1. - .182 * ga(q.xy - float2(.004, -.085), .009, .0054);
            lit += float3(.118, .092, .079) * ga(q.xy - float2(.031, -.072), .021, .022);
            lit += float3(.14, .135, .111) * ga(q.xy - float2(.027, .022), .024, .023);
            lit += float3(.109, .087, .074) * ga(q.xy - float2(.019, -.045), .005, .004);
            lit += float3(.056, .048, .046) * ga(q.xy - float2(-.006, -.046), .006, .006);
        }
        if (m == 5) {
            lit *= .827;
            emission *= 1.51;
            float2 glint = float2(q.x + .0267, q.y - .0002);
            emission += float3(.126, .148, .164) * ga(glint, .00137, .00125);
        }
        if (m == 6) {
            float cl = fbm(q.xy * float2(171., 79.) + .044 * q.z);
            float s0 = ga(q.xy - float2(-.056, .093), .04, .041);
            float s1 = ga(q.xy - float2(-.079, .06), .021, .045);
            float s2 = ga(q.xy - float2(.059, .044), .032, .081);
            float s3 = ga(q.xy - float2(.0, .074), .027, .021);
            lit *= float3(.943, .988, 1.031) * (1. - .371 * s3);
            lit += float3(.94, .806, .734) * (.24 * s0 + .162 * s1 + .413 * s2) * (.21 + 1.07 * cl);
            lit *= 1. - .447 * ga(q.xy - float2(-.055, .064), .053, .044) -
                   .282 * ga(q.xy - float2(.047, .106), .048, .031);
            lit += .234 * ga(q.xy - float2(-.063, .094), .008, .017);
            lit *= 1. - .374 * ga(q.xy - float2(-.038, .087), .039, .049);
            lit += .146 * ga(q.xy - float2(-.073, .055), .032, .058) * (.27 + 1.53 * cl);
            lit += al * float3(.29, .248, .234) * ga(q.xy - float2(.02, .131), .118, .025);
        }
        if (frame > 520. && (colored || m == 5 ||
                             (p.y < .16 && p.z > -13. && abs(p.x) < .332 && (m == 1 || m == 22)))) {
            float y = p.y;
            float beam =
                smoothstep(529.1, 536.8, frame + 2.04 * y) * fall(556., 566., frame + 1.83 * y);
            beam += smoothstep(570.3, 575.6, frame + .09 * y);
            float side = power(dot(N, normalize(float3(.922, .143, .518))), 2.91);
            float edgeHot = power(dot(N, normalize(float3(.55, .19, .817))), 19.);
            float top = power(dot(N, normalize(float3(.061, .847, .508))), 6.);
            float right = smoothstep(-.184, .014, p.x);
            float dir = (.68 + .49 * right) * (.27 + .73 * shade);
            float floorLight = fall(.6, .861, y);
            if (m == 2) {
                float skinRough = fbm(q.xy * 121. + q.z * 17.);
                float3 amber = float3(1., .819, .671);
                lit *= float3(.711, .773, .819) * (.583 + .47 * beam);
                lit += amber * beam * dir * (.049 + .90 * side + .762 * edgeHot + .444 * top) *
                       (.361 + .882 * skinRough) * (.647 + .253 * floorLight);
                lit *= 1. - .41 * ga(float2(p.y - .68, p.x), .086, .219);
            }
            if (m == 4 || m == 6 || m == 5)
                lit *= .697 + .46 * beam;
            if (m == 17 || m == 12) {
                lit *= .664 + beam * .522;
                lit += float3(.997, .933, .868) * beam * dir * (.183 + .678 * side + .494 * top);
            }
            if (m == 13)
                lit *= .513 + beam * .437;
            if (m == 2 && p.y < .976) {
                float sideCross = smoothstep(-.074, .013, p.x);
                float swing = -cos((frame - 534.7) * .2303);
                float pop = saturate(.48 + (sideCross - .5) * swing * 1.02);
                float softness = 1. - smoothstep(.639, .976, p.y);
                lit *= mix(1., .443 + .582 * pop, softness);
                lit += beam * float3(.596, .483, .442) * pop * power(N.x * .551 + N.z * .829, 11.) *
                       softness;
            }
            if (m == 2)
                lit *= mix(1., .681 + .275 * right, smoothstep(1.087, 1.25, p.y));
            if (m == 17)
                lit *= .527 + .547 * smoothstep(-.109, .11, p.x);
            if (m == 12 && p.y < .408)
                lit *= .667;
            if (m == 1 || m == 22)
                lit *= .081 + .596 * beam * dir;
        }
    }
    if (scene == 5 && frame < 653.) {
        float sideBeam = power(dot(N, normalize(float3(.019, .236, .947))), 2.01);
        float edgeLight = power(dot(N, normalize(float3(-.409, .282, .913))), 10.5);
        if (m == 3) {
            float front = smoothstep(-.078, .024, q.z);
            lit *= .332 + .512 * front;
            lit += float3(.582, .678, .884) * (.15 * sideBeam + .242 * edgeLight) * front *
                   (.32 + .68 * shade);
        }
        if (m == 1) {
            float rim = power(dot(N, normalize(float3(-.399, .196, .936))), 2.5);
            lit *= .214 + .319 * smoothstep(-.43, .36, N.x);
            lit += float3(.523, .672, .915) * al * (.413 + .591 * shade) *
                   (1.254 * sideBeam + .761 * edgeLight + .497 * rim);
            float grazingTop = power(dot(N, normalize(float3(.144, .936, .357))), 5.);
            float silverRim = power(dot(N, normalize(float3(.260, .53, .81))), 7.);
            float speckle = fbm(float2(q.x * 84. + q.z * 107., q.y * 141.));
            lit += float3(.451, .564, .787) * (.94 * grazingTop + .828 * silverRim) *
                   (.161 + 1.341 * speckle) * (.25 + .75 * shade);
            lit *= .896 + .29 * smoothstep(2.21, 4.67, a.depth);
        }
    }
    if (scene == 3 && frame < 428.) {
        float moving = frame < 196. ? smoothstep(185.5, 192.6, frame)
                                    : 1. - .158 * smoothstep(420., 424., frame);
        float bright = power(dot(vN, normalize(float3(.662, .384, .528))), 19.);
        float skinMark = fbm(q.xy * 193. + q.z * 237.);
        float3 warmSkin = float3(1., .821, .761);
        if (m == 2) {
            float edgeLight = power(dot(vN, normalize(float3(.741, .327, .547))), 10.);
            float hardEdge = power(dot(vN, normalize(float3(.352, .761, .47))), 23.);
            float turn = smoothstep(-.216, .073, p.x);
            float scatter = .23 + .8 * skinMark + .151 * noise(q.yz * 416.);
            float shoulder = smoothstep(1.192, 1.278, p.y);
            lit *= float3(1.06, .986, .923) * (.59 + .33 * turn) * (.613 + .453 * moving) *
                   (.775 + .41 * skinMark);
            lit += warmSkin * scatter * (.348 + .652 * moving) * (.43 + .57 * shade) *
                   (.29 + turn * .846) *
                   (.272 * edgeLight + .514 * bright + .762 * hardEdge +
                    .409 * shoulder * power(dot(vN, normalize(float3(.161, .85, .504))), 37.));
            lit += al * (.061 + .11 * turn) * smoothstep(-.39, .7, vN.z);
        }
        if (m == 4 || m == 5 || m == 19) {
            lit *= float3(1.054, .984, .938) * (.563 + .532 * moving);
            if (m == 4) {
                float skinFront = smoothstep(-.011, .009, q.z);
                float tzone = ga(q.xy - float2(.002, -.021), .012, .053);
                float crest = ga(q.xy - float2(.021, .042), .037, .026);
                float cheek = ga(q.xy - float2(.042, -.024), .025, .024);
                float lower = ga(q.xy - float2(.0, -.069), .022, .01);
                float mouth = ga(q.xy - float2(.0, -.067), .033, .014);
                float rim = power(dot(vN, normalize(float3(.866, .33, .452))), 5.);
                float root = float(smoothstep(-.022, .036, q.x));
                lit *= 1. - (.16 * crest + .27 * mouth + .156 * tzone) * skinFront;
                lit += warmSkin * moving * (.34 + .99 * skinMark) * (.2 + .8 * root) *
                       (.342 * rim + .138 * bright) *
                       (.32 + .51 * tzone + .8 * cheek + .51 * crest);
                lit += warmSkin * (.979 * moving + .12) * (.028 + .094 * bright) * (.3 + skinMark) *
                       skinFront;
                lit *= .884 + .232 * skinMark;
                lit *= 1. - .328 * ga(float2(abs(q.x) - .031, q.y + .006), .019, .016) * skinFront;
                lit *= 1. - .16 * lower;
            }
            if (m == 5)
                emission *= 1.47;
        }
        if (m == 6) {
            float tuft = fbm(float2(q.x * 313. + q.z * 62., q.y * 349.));
            float shadow = 1. - smoothstep(-.083, .033, q.x + .423 * (q.y - .045));
            float curl = smoothstep(.031, .093, q.y);
            float halo = power(vN.y * .73 + .389 * vN.x + .36 * vN.z, 2.);
            lit *= float3(.981, .939, .926) * (.661 + .371 * moving) * (1. - .577 * shadow) *
                   (.58 + .784 * tuft);
            lit += float3(1., .842, .741) * (.28 + tuft) * (.71 + .54 * moving) *
                   (.17 * halo + .37 * curl) * (.097 + .73 * smoothstep(-.094, .008, q.x));
            emission *= .559;
        }
        if (m == 17 || m == 12)
            lit *= float3(1.05, 1.034, 1.03) * (.87 + .192 * moving);
        // RESPONSE
        float3 density = 0.;
        float2 uvMM = q.xy * 1000.;
        if (m == 4) {
            density += float3(0.64707, 0.61390, 0.59135) * ga(uvMM - float2(0.0, 0.0), 92.0, 125.0);
            density +=
                float3(0.63220, 0.61435, 0.59434) * ga(uvMM - float2(-17.0, 52.0), 28.0, 24.0);
            density +=
                float3(0.12496, 0.10770, 0.09435) * ga(uvMM - float2(-41.0, 37.0), 20.0, 29.0);
            density +=
                float3(0.05272, 0.03908, 0.10415) * ga(uvMM - float2(-55.0, 12.0), 17.0, 24.0);
            density +=
                float3(-1.08515, -1.17104, -1.13260) * ga(uvMM - float2(-24.0, 18.0), 16.0, 9.0);
            density +=
                float3(0.48068, 0.49731, 0.48920) * ga(uvMM - float2(-43.0, 12.0), 13.0, 6.0);
            density +=
                float3(-0.01629, -0.12935, -0.16461) * ga(uvMM - float2(-32.0, 0.0), 17.0, 12.0);
            density +=
                float3(-1.31438, -1.29418, -1.22091) * ga(uvMM - float2(-15.0, -5.0), 9.0, 13.0);
            density +=
                float3(-0.59737, -0.44682, -0.41426) * ga(uvMM - float2(-36.0, -12.0), 15.0, 7.0);
            density +=
                float3(-0.69324, -0.77028, -0.74838) * ga(uvMM - float2(-46.0, -20.0), 13.0, 10.0);
            density +=
                float3(0.23908, 0.29283, 0.35610) * ga(uvMM - float2(-57.0, -27.0), 12.0, 22.0);
            density +=
                float3(-1.58394, -1.61248, -1.55509) * ga(uvMM - float2(-25.0, -28.0), 12.0, 16.0);
            density +=
                float3(-0.51938, -0.58050, -0.55880) * ga(uvMM - float2(-42.0, -43.0), 16.0, 17.0);
            density +=
                float3(0.22826, 0.22537, 0.24053) * ga(uvMM - float2(-51.0, -54.0), 13.0, 24.0);
            density +=
                float3(-0.50689, -0.55390, -0.53403) * ga(uvMM - float2(-25.0, -54.0), 16.0, 11.0);
            density +=
                float3(-0.31752, -0.37254, -0.39396) * ga(uvMM - float2(-34.0, -71.0), 12.0, 18.0);
            density +=
                float3(-0.50219, -0.53153, -0.52855) * ga(uvMM - float2(-21.0, -65.0), 8.0, 6.0);
            density +=
                float3(-0.77402, -0.82050, -0.82838) * ga(uvMM - float2(-13.0, -85.0), 17.0, 10.0);
            density +=
                float3(-0.27774, -0.30677, -0.26792) * ga(uvMM - float2(-10.0, -44.0), 6.0, 5.0);
            density +=
                float3(-0.73559, -0.77277, -0.74872) * ga(uvMM - float2(-8.0, -36.0), 9.0, 7.0);
            density +=
                float3(0.01179, -0.05492, -0.12534) * ga(uvMM - float2(-59.0, 0.0), 12.0, 68.0);
            density +=
                float3(-1.00001, -1.04871, -1.02470) * ga(uvMM - float2(-7.0, -55.0), 7.0, 7.0);
            density +=
                float3(-0.56064, -0.64277, -0.62053) * ga(uvMM - float2(-23.0, -41.0), 11.0, 8.0);
            density +=
                float3(-1.36562, -1.29122, -1.27882) * ga(uvMM - float2(-22.0, -20.0), 15.0, 9.0);
            density +=
                float3(-0.54000, -0.56655, -0.53757) * ga(uvMM - float2(-9.0, -67.0), 9.0, 5.0);
            density +=
                float3(-0.74213, -0.82242, -0.80424) * ga(uvMM - float2(-7.0, -73.0), 11.0, 5.0);
            density +=
                float3(-0.71026, -0.77063, -0.80611) * ga(uvMM - float2(-10.0, -99.0), 17.0, 14.0);
            density +=
                float3(0.28573, 0.33297, 0.31651) * ga(uvMM - float2(17.0, 52.0), 28.0, 24.0);
            density +=
                float3(-0.38827, -0.39350, -0.33912) * ga(uvMM - float2(41.0, 37.0), 20.0, 29.0);
            density +=
                float3(-0.27564, -0.33472, -0.30798) * ga(uvMM - float2(55.0, 12.0), 17.0, 24.0);
            density +=
                float3(-0.28724, -0.26536, -0.23520) * ga(uvMM - float2(24.0, 18.0), 16.0, 9.0);
            density += float3(0.26591, 0.33677, 0.39094) * ga(uvMM - float2(43.0, 12.0), 13.0, 6.0);
            density +=
                float3(-0.15854, -0.15316, -0.19330) * ga(uvMM - float2(32.0, 0.0), 17.0, 12.0);
            density += float3(0.07823, 0.06082, 0.02913) * ga(uvMM - float2(15.0, -5.0), 9.0, 13.0);
            density +=
                float3(-0.65438, -0.62776, -0.62007) * ga(uvMM - float2(36.0, -12.0), 15.0, 7.0);
            density +=
                float3(-0.71740, -0.78008, -0.79148) * ga(uvMM - float2(46.0, -20.0), 13.0, 10.0);
            density +=
                float3(-0.31541, -0.40596, -0.39898) * ga(uvMM - float2(57.0, -27.0), 12.0, 22.0);
            density +=
                float3(-0.59806, -0.55720, -0.56211) * ga(uvMM - float2(25.0, -28.0), 12.0, 16.0);
            density +=
                float3(-0.50235, -0.54730, -0.51127) * ga(uvMM - float2(42.0, -43.0), 16.0, 17.0);
            density +=
                float3(0.06785, 0.08622, 0.07239) * ga(uvMM - float2(51.0, -54.0), 13.0, 24.0);
            density +=
                float3(-0.16682, -0.16053, -0.12126) * ga(uvMM - float2(25.0, -54.0), 16.0, 11.0);
            density +=
                float3(-0.08328, -0.09036, -0.05767) * ga(uvMM - float2(34.0, -71.0), 12.0, 18.0);
            density += float3(0.00578, 0.07176, 0.12634) * ga(uvMM - float2(21.0, -65.0), 8.0, 6.0);
            density +=
                float3(-0.44841, -0.50197, -0.48021) * ga(uvMM - float2(13.0, -85.0), 17.0, 10.0);
            density += float3(0.04532, 0.05898, 0.03923) * ga(uvMM - float2(10.0, -44.0), 6.0, 5.0);
            density += float3(0.23422, 0.29021, 0.33971) * ga(uvMM - float2(8.0, -36.0), 9.0, 7.0);
            density += float3(0.65188, 0.80854, 0.81115) * ga(uvMM - float2(59.0, 0.0), 12.0, 68.0);
            density += float3(0.21389, 0.27840, 0.25708) * ga(uvMM - float2(7.0, -55.0), 7.0, 7.0);
            density +=
                float3(0.07470, 0.07562, 0.10211) * ga(uvMM - float2(23.0, -41.0), 11.0, 8.0);
            density +=
                float3(-0.98435, -1.04380, -1.02325) * ga(uvMM - float2(22.0, -20.0), 15.0, 9.0);
            density +=
                float3(-0.66508, -0.67907, -0.73636) * ga(uvMM - float2(9.0, -67.0), 9.0, 5.0);
            density +=
                float3(-0.18924, -0.17603, -0.20578) * ga(uvMM - float2(7.0, -73.0), 11.0, 5.0);
            density +=
                float3(-0.26081, -0.18849, -0.17713) * ga(uvMM - float2(10.0, -99.0), 17.0, 14.0);
            density +=
                float3(-1.79467, -1.75960, -1.77346) * ga(uvMM - float2(0.0, 29.0), 16.0, 17.0);
            density += float3(0.24126, 0.31123, 0.28394) * ga(uvMM - float2(0.0, 10.0), 12.0, 12.0);
            density +=
                float3(-1.24802, -1.29052, -1.29466) * ga(uvMM - float2(0.0, -17.0), 7.0, 15.0);
            density +=
                float3(-0.16645, -0.14754, -0.14869) * ga(uvMM - float2(0.0, -31.0), 7.0, 11.0);
            density +=
                float3(-0.08495, -0.09297, -0.12999) * ga(uvMM - float2(0.0, -39.0), 8.0, 5.0);
            density +=
                float3(-0.53685, -0.60966, -0.64042) * ga(uvMM - float2(0.0, -49.0), 13.0, 6.0);
            density +=
                float3(-0.37900, -0.37755, -0.40359) * ga(uvMM - float2(0.0, -62.0), 15.0, 5.0);
            density +=
                float3(-0.57912, -0.58422, -0.59791) * ga(uvMM - float2(0.0, -77.0), 14.0, 6.0);
            density +=
                float3(0.75122, 0.70570, 0.67688) * ga(uvMM - float2(0.0, -106.0), 24.0, 11.0);
        }
        if (m == 6) {
            density +=
                float3(0.07013, 0.08105, 0.06858) * ga(uvMM - float2(-90.0, -17.0), 26.0, 25.0);
            density +=
                float3(0.68445, 0.64428, 0.60214) * ga(uvMM - float2(-90.0, 11.0), 26.0, 25.0);
            density +=
                float3(0.66142, 0.66835, 0.61019) * ga(uvMM - float2(-90.0, 39.0), 26.0, 25.0);
            density +=
                float3(0.80843, 0.79349, 0.79048) * ga(uvMM - float2(-90.0, 67.0), 26.0, 25.0);
            density +=
                float3(1.09035, 1.15127, 1.14612) * ga(uvMM - float2(-90.0, 95.0), 26.0, 25.0);
            density +=
                float3(-0.28133, -0.21058, -0.17904) * ga(uvMM - float2(-90.0, 123.0), 26.0, 25.0);
            density +=
                float3(-0.16524, -0.18226, -0.20065) * ga(uvMM - float2(-60.0, -17.0), 26.0, 25.0);
            density +=
                float3(-0.37619, -0.47563, -0.51341) * ga(uvMM - float2(-60.0, 11.0), 26.0, 25.0);
            density +=
                float3(0.22847, 0.24047, 0.29818) * ga(uvMM - float2(-60.0, 39.0), 26.0, 25.0);
            density +=
                float3(-0.89232, -0.99227, -1.01324) * ga(uvMM - float2(-60.0, 67.0), 26.0, 25.0);
            density +=
                float3(-0.47567, -0.49273, -0.55187) * ga(uvMM - float2(-60.0, 95.0), 26.0, 25.0);
            density +=
                float3(0.02897, 0.09643, 0.23973) * ga(uvMM - float2(-60.0, 123.0), 26.0, 25.0);
            density +=
                float3(0.34437, 0.30403, 0.25996) * ga(uvMM - float2(-30.0, 67.0), 26.0, 25.0);
            density +=
                float3(0.30616, 0.34241, 0.35603) * ga(uvMM - float2(-30.0, 95.0), 26.0, 25.0);
            density +=
                float3(-0.34378, -0.37348, -0.40488) * ga(uvMM - float2(-30.0, 123.0), 26.0, 25.0);
            density +=
                float3(0.05005, 0.06270, -0.07579) * ga(uvMM - float2(0.0, 67.0), 26.0, 25.0);
            density +=
                float3(-0.12491, -0.06778, -0.00489) * ga(uvMM - float2(0.0, 95.0), 26.0, 25.0);
            density +=
                float3(0.02038, -0.00875, -0.01816) * ga(uvMM - float2(0.0, 123.0), 26.0, 25.0);
            density +=
                float3(0.71325, 0.83567, 0.90929) * ga(uvMM - float2(30.0, 67.0), 26.0, 25.0);
            density +=
                float3(0.64982, 0.69960, 0.76630) * ga(uvMM - float2(30.0, 95.0), 26.0, 25.0);
            density +=
                float3(-0.05230, -0.06223, -0.08047) * ga(uvMM - float2(30.0, 123.0), 26.0, 25.0);
            density +=
                float3(0.36125, 0.33459, 0.31662) * ga(uvMM - float2(60.0, -17.0), 26.0, 25.0);
            density +=
                float3(0.14567, 0.11856, 0.11474) * ga(uvMM - float2(60.0, 11.0), 26.0, 25.0);
            density +=
                float3(0.36167, 0.37765, 0.41774) * ga(uvMM - float2(60.0, 39.0), 26.0, 25.0);
            density +=
                float3(0.08367, 0.07819, 0.08834) * ga(uvMM - float2(60.0, 67.0), 26.0, 25.0);
            density +=
                float3(-0.13346, -0.14860, -0.17072) * ga(uvMM - float2(60.0, 95.0), 26.0, 25.0);
            density +=
                float3(-0.10322, -0.11525, -0.13535) * ga(uvMM - float2(60.0, 123.0), 26.0, 25.0);
            density +=
                float3(-0.34687, -0.39012, -0.42987) * ga(uvMM - float2(90.0, -17.0), 26.0, 25.0);
            density +=
                float3(-0.08386, -0.09312, -0.10219) * ga(uvMM - float2(90.0, 11.0), 26.0, 25.0);
            density +=
                float3(-0.01870, -0.02000, -0.00781) * ga(uvMM - float2(90.0, 39.0), 26.0, 25.0);
            density +=
                float3(-0.19390, -0.20789, -0.23323) * ga(uvMM - float2(90.0, 67.0), 26.0, 25.0);
            density +=
                float3(0.20736, 0.21744, 0.23143) * ga(uvMM - float2(90.0, 95.0), 26.0, 25.0);
            density +=
                float3(-0.19823, -0.19468, -0.18152) * ga(uvMM - float2(90.0, 123.0), 26.0, 25.0);
        }
        if (m == 4 || m == 6)
            lit *= exp(clamp(density, -1.51, 1.32) * (m == 4 ? .461 : .745));
        // ENDRSP
        if (m == 4) {
            float glabella = ga(q.xy - float2(.012, .024), .026, .019);
            float rim = ga(q.xy - float2(.048, .006), .022, .067);
            lit += float3(.051, .041, .031) * glabella * (.12 + .88 * moving);
            lit += float3(.126, .098, .093) * rim * (.29 + .71 * moving);
            lit *= 1. - .141 * ga(q.xy - float2(.018, .041), .031, .047);
            lit *= 1. - .215 * ga(float2(abs(q.x) - .028, q.y), .02, .008);
        }
    }
    if (scene == 6 && frame > 940. && (colored || m == 5 || m == 19)) {
        float3 side = normalize(float3(-1., .36, -.057));
        float wrap = saturate(dot(vN, side) * .783 + .247);
        float kicker = power(dot(vN, normalize(float3(-.91, .19, -.327))), 3.6);
        float soft = power(dot(vN, normalize(float3(-.788, .491, .395))), 3.2);
        float grazing = power(1. - nv, 1.53) * saturate(.26 - .87 * vN.x);
        float3 lamp = float3(.913, .932, 1.) * (.57 + .43 * shade);
        if (m == 6) {
            float glint = fbm(q.xy * 388. + q.z * 246.);
            float tuft = .11 + .89 * smoothstep(-.078, .124, q.y);
            float3 fill = al * float3(.137, .101, .087);
            lit = fill * (.263 + .327 * tuft + .371 * glint) + .065 * lit;
            lit += lamp * al * (.254 * wrap + .365 * soft + 1.37 * kicker + .64 * grazing) *
                   (.48 + .65 * tuft) * (.36 + glint);
            lit += lamp * al * (.015 + .335 * soft + .288 * wrap + 1.34 * grazing) * (.439 + tuft) *
                   (.28 + glint);
            lit += lamp * al * (.17 + .6 * glint) * ga(q.xy - float2(-.032, .114), .087, .044);
            lit *= .64 + .655 * tuft;
            emission *= .16;
        } else if (m == 2 || m == 4) {
            float subsurface = power(.69 * wrap + .31 * soft, 1.86);
            lit = lit * .239 + al * float3(1., .823, .742) * (.065 + .44 * subsurface);
            lit += lamp * (float3(.39, .232, .188) * soft + .615 * kicker + .52 * grazing);
            if (m == 4)
                lit += al * float3(.117, .099, .091) * (.1 + .9 * wrap);
            lit += lamp * float3(1., .923, .897) * (.142 * soft + .734 * grazing + 1.8 * kicker);
            lit *= .684 + .32 * wrap;
            if (m == 4) {
                float side = smoothstep(-.008, .062, -q.x);
                lit = lit * (.381 + .92 * side) + al * .084;
                lit += lamp * (1.24 * grazing + .279 * soft) * side;
            }
        } else if (m == 17 || m == 12 || m == 13) {
            float k = m == 13 ? .25 : .19;
            lit = lit * .209 + al * (float3(.138, .146, .203) * k + .115);
            lit += lamp * al * (.32 * wrap + 1.04 * soft + 1.91 * kicker + 1.89 * grazing);
            lit *= .587 + .482 * wrap;
            lit += lamp * al * (.334 * soft + 1.9 * grazing);
            if (m == 13)
                lit *= float3(1.41, .858, .611);
        }
    }
    if (scene == 6 && frame > 1078. && m == 4) {
        float upper = ga(q.xy - float2(-.004, -.057), .023, .003);
        float lower = ga(q.xy - float2(-.008, -.066), .017, .0038);
        lit += float3(.351, .221, .165) * smoothstep(.016, .03, q.z) * (upper + .661 * lower);
    }
    if (scene == 6 && frame > 1078. && m == 19)
        lit = al * float3(.63, .57, .551);
    if (scene == 3 && frame > 520. && frame < 576. && (colored || m == 5 || m == 19)) {
        float window = smoothstep(559., 565., frame) * fall(570., 576., frame);
        float high = power(dot(vN, normalize(float3(.774, .283, .55))), 3.);
        float e = power(dot(vN, normalize(float3(.912, .427, .271))), 7.);
        float3 tint = float3(1., .886, .781);
        lit *= 1. + window * (.573 + .48 * high);
        lit += al * tint * window * (.079 + .63 * high + 1.552 * e + .227 * power(vN.y, 3.));
        if (m == 6)
            lit += tint * al * window * (.692 * power(vN.y + .55 * vN.x, 3.1) + .232 * edge);
        if (m == 2)
            lit += tint * (window + .23) * (.118 * high + .154 * e) * (.62 + .79 * fbm(q.xy * 83.));
    }
    if (scene == 2) {
        float3 sideKey = float3(.796, .863, 1.);
        float ray = power(dot(vN, normalize(float3(.936, .081, .339))), 2.51);
        float bounce = power(dot(vN, normalize(float3(.69, -.56, .448))), 2.79);
        float grazing = power(dot(vN, normalize(float3(.96, -.21, -.2))), 2.);
        float hit = smoothstep(-.094, .031, p.x) * fall(.102, .215, p.x);
        if (m == 3 || m == 5 || m == 8 || m == 22 || m == 9) {
            float glint = fbm(q.xy * 514. + q.z * 251.);
            lit *= .861 + .347 * glint;
            lit += hit * sideKey * (.223 * ray + .273 * bounce + .641 * grazing) *
                   (.418 + .798 * glint) * (.43 + .57 * shade);
            if (m == 3)
                lit += al * (.065 + .048 * hit) * smoothstep(-.042, .006, q.z);
            if (m == 5)
                emission *= 2.28;
            if (m == 22 || m == 9 || m == 8)
                lit += sideKey * (.054 + .242 * bounce + .223 * ray + .175 * grazing) *
                       (.426 + .814 * glint);
            if (m == 3)
                lit += al * sideKey * (.442 * bounce + .156 * ray) * hit;
        }
    }
    if (scene == 5 || scene == 11) {
        if (m == 1 || m == 3) {
            float side = power(dot(vN, normalize(float3(.858, .386, .401))), 2.61);
            float rim = power(dot(vN, normalize(float3(.782, .548, -.089))), 2.14);
            float graze = power(dot(vN, normalize(float3(.952, -.157, .322))), 4.);
            float fabric = fbm(q.xy * 119. + q.z * 126.);
            float3 lamp = float3(.648, .737, 1.);
            if (scene == 11) {
                if (m == 1) {
                    float broad = .137 + .35 * side + .17 * graze + .135 * rim;
                    lit = mix(lit, lamp * al * (.863 + broad) * (.795 + .429 * fabric), .387);
                    lit *= 1. - .201 * ga(float2(q.y - .428, abs(q.x) - .162), .069, .081);
                    lit *= float3(.914, .957, .987);
                } else {
                    lit = lit * float3(.902, .938, .985) +
                          float3(.031, .058, .111) * (.3 + .89 * side);
                }
            } else {
                lit += lamp * al * (.192 * side + .386 * rim + .273 * graze + .057 * edge) *
                       (.36 + .64 * shade) * (.47 + .995 * fabric);
                if (m == 1) {
                    float lap = power(dot(vN, normalize(float3(.393, .891, .062))), 2.97);
                    lit +=
                        lamp * al * (.282 * lap + .127 * side + .074 * edge) * (.51 + .78 * fabric);
                    lit += float3(.139, .178, .259) * (.421 + .57 * shade) *
                           power(vN.y + .415 * vN.x, 3.5) * smoothstep(.3, .91, p.y);
                    lit *= .896 + .337 * smoothstep(1.47, 2.94, a.depth);
                }
            }
        }
    }
    if (scene == 1 || scene == 10) {
        if (m == 1 || m == 3 || m == 22) {
            float3 lamp = float3(.711, .821, .994);
            float hemi = saturate(.163 + .716 * vN.x + .28 * vN.y + .13 * vN.z);
            float edge0 = power(dot(vN, normalize(float3(.989, -.072, .086))), 3.);
            float fleck = fbm(q.xy * 108. + q.z * 47.);
            float broad = power(dot(vN, normalize(float3(.623, .34, .669))), 2.52);
            float front = fall(3.19, 5.73, a.depth);
            if (frame < 183.) {
                lit *= 1. - .194 * smoothstep(.19, .63, p.y) * fall(.6, .94, p.y);
                lit += lamp * al * (.198 * broad + .43 * edge0 + .084 * hemi) *
                       fall(5.72, 8.01, a.depth) * (.637 + .559 * fleck) * (.362 + .638 * shade);
                if (m == 3)
                    lit += lamp * al * .286 * broad;
            } else if (scene == 1) {
                lit += al * float3(.87, .907, .969) * (.4 + .664 * fleck) *
                       (1.764 * broad + 1.23 * edge0 + .497 * hemi) * front *
                       (.369 + .631 * shade) * smoothstep(-.163, .127, p.x) *
                       smoothstep(.437, 1.319, a.depth);
                lit *= .68 + .416 * smoothstep(-.099, .071, p.x);
            } else {
                lit += lamp * al * front * (.227 * broad + .54 * edge0) * (.51 + .826 * fleck) *
                       smoothstep(.34, 1.046, a.depth);
            }
        }
        if (m == 11)
            emission *= 2.26;
        if (m == 7 && frame < 183.) {
            float scuff = fbm(p.zy * float2(7., 11.3) + p.x * 11.2);
            float shine = fbm(p.zy * float2(29.1, 67.2) - p.x * 40.3);
            lit += float3(.479, .609, .845) * (.119 + 1.37 * scuff * scuff) * (.17 + .52 * shine) *
                   smoothstep(.34, 1.24, p.x) * g((p.y - 1.27) / .686);
        }
    }
    if (scene == 3 && frame < 576.) {
        if (m == 7 || m == 20 || m == 0 || m == 9) {
            float scale = fbm(float2(p.z * 9.6 + p.x * 18.3, p.y * 16.1));
            float sandy = fbm(float2(p.y * 126.7, p.x * 96.7 + p.z * 107.3));
            float chipped =
                fbm(float2(p.y * 31.9, p.x * 7. + p.z * 13.97) + float2(scale * .56 + sandy * .31));
            float chips = smoothstep(.61, .872, chipped);
            float scale0 = fall(9.3, 12., -p.z) * smoothstep(1.13, 1.29, abs(p.x));
            float3 wall = float3(.482, .637, .832);
            lit *= .47 + .86 * scale + .264 * sandy;
            lit += wall * (.649 * chips + .034 * sandy) * scale0 * (.23 + 1.02 * chipped);
            if (p.x < 0.)
                lit += wall * fbm(p.zy * 49.) * .092 * chips;
        }
        if (m == 14 && frame > 520.) {
            float light = power(.51 + .49 * cos((p.z + 7.35) * 3.), 2.31);
            float gritty = fbm(p.xz * 107.4) * fbm(p.xz * 22.6);
            lit = lit * (.75 + .47 * gritty + .16 * light) + cold * (.188 + .65 * light) *
                                                                 (.22 + 1.26 * gritty) * shade *
                                                                 fall(.49, 1.04, abs(p.x));
        }
        if (m == 12 && p.y < .51)
            lit *= 1.4;
    }
    if (scene == 6 && frame > 940.) {
        if (m == 10)
            emission *= 1.57;
        if (m == 20)
            emission *= .42;
        if (m == 2 && p.y < .836) {
            lit += float3(.601, .573, .644) * power(-vN.x + .097 * vN.z, 3.4);
            lit *= .953;
        }
        if (m == 6) {
            float w = smoothstep(.024, .126, q.y);
            lit += al * (.597 + .54 * w) *
                   (.084 * power(vN.y, 1.84) + .482 * power(-vN.x + .352 * vN.y, 1.561));
        }
        if (m == 13)
            lit *= .789 + .324 * power(-vN.x + .199 * vN.y, 2.);
    }
    if (scene == 3 && frame < 428.) {
        if (m == 4) {
            float forehead = ga(q.xy - float2(.027, .034), .024, .027);
            float eye = ga(float2(abs(q.x) - .031, q.y + .001), .021, .014);
            float arch = ga(float2(abs(q.x) - .03, q.y - .016), .022, .008);
            float cheek = ga(q.xy - float2(.041, -.019), .021, .016);
            float muzzle = ga(q.xy - float2(.008, -.061), .035, .019);
            float ear = smoothstep(.039, .072, q.x);
            lit *= 1. - .302 * forehead - .246 * eye;
            lit += float3(.174, .151, .141) * cheek * power(vN.z + .39 * vN.x, 4.);
            lit += float3(.077, .067, .062) * (arch + .73 * muzzle) * smoothstep(-.028, .022, q.x);
            lit += al * .036 * (1. - eye) + float3(.078, .056, .044) * ear;
            lit *= 1. - .236 * ga(float2(abs(q.x) - .016, q.y + .059), .009, .004);
        }
        if (m == 6) {
            float separation = ga(q.xy - float2(-.011, .069), .019, .033);
            float crest = ga(q.xy - float2(-.032, .109), .053, .047);
            lit *= 1. - .39 * separation;
            lit += float3(.328, .251, .191) * crest * (.19 + .63 * fbm(q.xy * 551. + q.z * 111.));
        }
        if (m == 2) {
            float glisten = power(dot(vN, normalize(float3(.315, .659, .684))), 47.);
            float specular = power(dot(vN, normalize(float3(.791, .299, .548))), 29.);
            lit += float3(1., .763, .617) * (.62 * specular + .919 * glisten) *
                   (.19 + .84 * shade) * (.32 + fbm(q.yz * 194.));
            lit *= .79 + .24 * smoothstep(-.246, -.121, p.x);
        }
    }
    if (scene == 2) {
        if (m == 3) {
            float fr = smoothstep(-.036, .015, q.z);
            float eye = ga(float2(abs(q.x) - .031, q.y + .002), .016, .019);
            float plane = smoothstep(-.027, .032, q.x) * fr;
            float rim = power(vN.x + .38 * vN.z, 4.);
            lit += float3(.294, .329, .411) * (.34 + .72 * fbm(q.xy * 867.)) *
                   (.093 + plane * (.184 + .45 * rim)) * (1. - .57 * eye);
            lit += float3(.174, .203, .25) * ga(q.xy - float2(.032, -.014), .019, .007);
            lit += float3(.219, .197, .209) * ga(q.xy - float2(.014, -.068), .023, .005);
            lit += float3(.242, .274, .314) * plane *
                   power(dot(vN, normalize(float3(.572, -.576, .53))), 5.);
        }
        if (m == 5) {
            emission *= 2.02;
            emission +=
                float3(.928, 1.018, 1.16) * ga(float2(q.x - .031, q.y - .00096), .0021, .00167);
        }
        if (m == 22 || m == 9)
            lit += al * float3(.594, .702, .974) * (.081 + .937 * power(vN.x - .32 * vN.y, 2.12));
    }
    if (scene == 11 && m == 3 && q.y < .184) {
        float ear = ga(float2(abs(q.x) - .076, q.y + .021), .023, .029) * fall(-.048, .006, q.z);
        float cheek = ga(float2(abs(q.x) - .043, q.y + .024), .031, .021);
        float under = ga(float2(abs(q.x) - .035, q.y + .05), .024, .017);
        float temporal =
            ga(float2(abs(q.x) - .061, q.y - .01), .023, .049) * smoothstep(-.081, -.012, q.z);
        lit *= float3(.916, .946, .993) * (1. - .168 * under - .137 * temporal);
        lit += float3(.53, .64, .98) * (.264 * cheek * smoothstep(-.035, .007, q.z) + .255 * ear) *
               (1. - .72 * under) * (.554 + .78 * power(vN.x + .26 * vN.z, 3.));
    }
    if (scene == 11 && m == 1) {
        float collar = smoothstep(.361, .517, q.y) * smoothstep(.065, .132, q.z) * g(q.x / .032);
        lit *= 1. - .461 * collar;
    }
    if (scene == 6 && frame > 940.) {
        float back = fall(949., 954., frame) +
                     smoothstep(974., 981., frame) * fall(989., 997., frame) +
                     smoothstep(1058., 1064., frame) * fall(1073., 1078., frame);
        if (m == 6) {
            float top = smoothstep(.024, .123, q.y);
            lit *= 1. - .576 * top * back;
            lit += al * float3(.104, .091, .078) * power(-vN.x, 2.8) * back;
        }
        if (m == 12 && q.y > 1.103 && q.x < .168 && q.x > -.17 && frame > 1077.)
            lit += float3(.691, .674, .591);
        if (m == 17) {
            float rim = power(-vN.x + .107 * vN.z, 5.);
            lit += al * float3(.443, .587, .84) * rim;
        }
        if (m == 4 && frame > 1079.) {
            lit *= .76 + .256 * smoothstep(-.023, .062, -q.x);
            lit += float3(.424, .302, .26) * ga(q.xy - float2(-.003, -.066), .025, .0046);
        }
    }
    if (scene == 11 && m == 3 && q.y > .372) {
        lit += float3(.154, .203, .317) * (.48 + .78 * power(vN.x + .41 * vN.z, 1.75));
    }
    // Runner in the two frontal shots. Limit oral bounce to the front of the arch,
    // let the lower lip occlude the enamel and move the corneal highlight with the view.
    if (scene == 3 && frame < 428.) {
        float walkIntoKey = frame < 196. ? smoothstep(185., 192.6, frame)
                                         : 1. - .31 * smoothstep(419., 425., frame);
        float3 skinKey = float3(.989, .808, .752);
        float faceTurn = smoothstep(-.018, .041, q.x + .006 * vN.x);
        if (m == 19) {
            float incisor = g(q.x / .0083);
            float enamel = smoothstep(.08, .322, al.x);
            float gap = smoothstep(.012, .023, q.z);
            float behind = .039 + .054 * smoothstep(-.014, .017, q.x);
            lit = al * float3(1., .837, .754) * (.063 + .104 * gap) +
                  enamel *
                      (float3(.74, .658, .626) * (.029 + incisor * .209 + .019 * faceTurn) * gap +
                       skinKey * behind * (.127 + .272 * walkIntoKey));
            lit += float3(.013, .006, .005) * incisor;
        }
        if (m == 4) {
            float skin = smoothstep(-.024, .018, q.z);
            float2 st = float2(abs(q.x), q.y);
            float upper = ga(st - float2(.003, -.063), .013, .0058);
            float lower = ga(st - float2(.002, -.075), .014, .0053);
            float under = ga(st - float2(.001, -.085), .013, .0048);
            float side = ga(st - float2(.024, -.069), .007, .01);
            float socket = ga(st - float2(.031, -.001), .020, .015);
            float orbit = ga(st - float2(.031, -.014), .021, .0067);
            float nose = ga(q.xy - float2(.008, -.029), .008, .024);
            float zygoma = ga(q.xy - float2(.035, -.028), .021, .011);
            float philtrum = ga(st - float2(.005, -.051), .008, .007);
            float hairShade = ga(q.xy - float2(-.018, .047), .035, .021);
            float high = power(dot(vN, normalize(float3(.391, .426, .761))), 11.);
            float main = power(dot(vN, normalize(float3(.714, .271, .579))), 12.);
            float secondary = power(dot(vN, normalize(float3(-.122, .726, .65))), 17.);
            float grain = .704 + .593 * noise(q.xy * 436. + 50. * q.z);
            lit *= 1. - (.135 * socket + .17 * under + .138 * side + .184 * upper + .13 * orbit +
                         .128 * hairShade) *
                            skin;
            lit += skinKey * skin * (.408 + .641 * walkIntoKey) * grain *
                   ((.163 * high + .114 * main + .055) * nose + (.154 * main + .093) * zygoma +
                    (.052 + .135 * high) * philtrum + .121 * orbit * faceTurn * high);
            lit +=
                skin * float3(.255, .138, .102) * lower * (.176 + .919 * secondary + .428 * high);
            lit *= mix(float3(1.), float3(1.038, .866, .89), skin * (upper + lower));
        }
        if (m == 5) {
            float spark = power(dot(vN, normalize(float3(.225, .204, .952))), 104.);
            float gleam = power(dot(vN, normalize(float3(.373, .11, .912))), 33.);
            float iris = ga(float2(abs(q.x) - .03, q.y), .006, .006);
            lit = lit * (1.12 + .33 * faceTurn) +
                  float3(.042, .039, .044) * faceTurn * (1. - .91 * iris);
            emission +=
                float3(.91, .93, 1.) * (.41 + .639 * faceTurn) * (.417 * spark + .082 * gleam);
        }
        if (m == 6) {
            float crown = ga(q.xy - float2(-.033, .109), .045, .048);
            float key = ga(q.xy - float2(.074, .071), .056, .073);
            float stria = fbm(float2(q.x * 358. + q.y * 108., q.y * 77. - q.z * 130.));
            float root = ga(q.xy - float2(.003, .070), .027, .018);
            lit *= 1. - .314 * key - .287 * root;
            lit += float3(.853, .829, .797) * (.268 + .66 * stria) * crown *
                   (.214 + .283 * smoothstep(.04, .124, q.y));
            lit *= mix(float3(1.), float3(.945, .995, 1.018), crown + key * .417);
        }
    }

    col = lit + emission;
    if (scene == 2 && m == 3) {
        float rimGlow = power(dot(N, normalize(float3(.658, .037, .75))), 12.);
        col += float3(.066, .055, .044) * rimGlow;
        col *= .709 + .482 * fbm(a.local.xy * 247.);
        col += cold * .156 * power(N.z * .64 + N.x * .816 - .19 * N.y, 13.) * (.76 + .24 * shade);
        col += cold * .143 * power(N.z * .815 + N.x * .31 + .642 * N.y, 15.) * shade;
        col += cold * .108 * power(N.z * .412 + N.x * .757 - .543 * N.y, 8.);
        col *= 1. - .19 * ga(float2(abs(q.x) - .029, q.y), .027, .012);
        col += .127 * cold * power(-N.y * .92 + .371 * N.x, 3.) * smoothstep(.211, .751, dot(E, N));
    }
    // Grazing light from the wall. Keep the neck in a separate light group
    // from the face and shade the upper sternomastoid under the jaw.
    if (scene == 2 && m == 22) {
        float visor = power(dot(vN, normalize(float3(.877, -.031, .484))), 6.);
        col += float3(.66, .707, .941) * (.106 + .36 * visor) * smoothstep(.003, .041, q.x);
    }
    if (scene == 2 && m == 3) {
        if (q.y > .35) {
            float span = smoothstep(-.041, .049, q.x);
            float cord = power(dot(vN, normalize(float3(.71, -.29, .7))), 5.);
            float upper = fall(.546, .597, q.y);
            float under = fall(.459, .472, q.y);
            float fade = (.28 + .72 * upper) * (.94 - .37 * under);
            col = float3(.437, .492, .628) *
                  (.15 + .231 * span + .944 * cord + .47 * span * power(vN.x + .38 * vN.z, 2.8)) *
                  fade;
            col += float3(.581, .637, .734) * .251 * g((q.x - .009 - .56 * (q.y - .522)) / .017) *
                   g((q.y - .505) / .092);
            col *= .628 + .452 * fbm(q.xy * 231. + q.z * 88.);
        } else {
            float fr = smoothstep(-.061, .009, q.z);
            float2 st = float2(abs(q.x), q.y);
            float sun = smoothstep(-.019, .054, q.x + .008 * vN.x);
            float3 ice = float3(.744, .836, 1.);
            float brow = ga(q.xy - float2(.014, .007), .013, .018);
            float socket = ga(st - float2(.031, -.002), .021, .013);
            float lid = ga(st - float2(.031, -.007), .014, .0038);
            float zyg = ga(q.xy - float2(.043, -.023), .022, .017);
            float cheek = ga(q.xy - float2(.044, -.046), .021, .017);
            float chin = ga(st - float2(.003, -.09), .023, .014);
            float septum = ga(st - float2(.002, -.04), .012, .007);
            float nostril = ga(st - float2(.009, -.047), .0043, .0024);
            float wing = ga(q.xy - float2(.013, -.042), .0056, .0051);
            float philtrum = ga(q.xy - float2(.006, -.057), .005, .009);
            float lip = ga(st - float2(.002, -.068), .024, .0076);
            float jaw = ga(q.xy - float2(.035, -.083), .023, .018);
            float hot = power(dot(vN, normalize(float3(.664, -.564, .687))), 15.);
            float rim = power(dot(vN, normalize(float3(.979, -.226, .162))), 9.);
            float pores = .667 + .546 * fbm(q.xy * 304. + q.z * 281.) + .104 * noise(q.yz * 902.);
            col *= .657 - (.237 * cheek + .314 * jaw + .144 * chin) * fr;
            col +=
                ice * fr * (.14 + .238 * sun) * (.616 + .37 * vN.z) * (.713 + .437 * shade) * pores;
            col += ice * fr *
                   (.239 * brow + .263 * zyg + .463 * lid * sun + .096 * philtrum + .095 * chin +
                    .688 * wing + .081 * septum) *
                   (.72 + .415 * hot) * pores;
            col += float3(.75, .716, .735) * (.084 * lip + .126 * cheek) * pores;
            col += ice * (.346 * hot + .518 * rim) * fr * (.318 + .68 * sun);
            float fold = g((st.x - .019 + .42 * (st.y + .05)) / .0039) * g((st.y + .059) / .017);
            float cut = ga(st - float2(.006, -.069), .019, .0015);
            col *= 1. - (.161 * socket + .473 * nostril + .114 * fold + .31 * cut +
                         .24 * ga(st - float2(.012, -.08), .019, .0038)) *
                            fr;
            col += ice * sun *
                   (.183 * ga(q.xy - float2(.038, -.014), .016, .007) +
                    .232 * ga(q.xy - float2(.014, -.039), .007, .01) +
                    .157 * ga(q.xy - float2(.048, .024), .02, .019));
            col *= .766 + .391 * fbm(q.yx * 452. + 173. * q.z);
            col += float3(.18, .098, .085) * lip * sun;
            col +=
                float3(.729, .834, .919) *
                (.224 * zyg + .18 * cheek + .132 * lid + .057 * brow + .122 * wing - .062 * lip) *
                sun;
        }
    }
    if (scene == 2 && m == 3 && q.y < .25) {
        float key = power(dot(vN, normalize(float3(.677, .224, .71))), 18.);
        float chin = ga(q.xy - float2(.023, -.077), .025, .019);
        float ridge = ga(q.xy - float2(.008, -.035), .011, .017);
        col += float3(.899, .858, .836) * (.242 * key + .444 * ridge + .081 * chin);
    }
    if (scene == 2 && m == 5) {
        float2 r = float2((abs(q.x) - .0293) * sign(q.x), q.y + .0015) / .0152 -
                   float2(.041 + a.code.z, -.072);
        float pupil = fall(.16, .218, length(r));
        float iris = fall(.325, .389, length(r));
        float edge = fall(.28, .57, abs(r.y));
        float lamp = smoothstep(-.039, .038, q.x);
        float3 tone = float3(.534, .628, .792) * (.597 - .221 * iris - .199 * pupil);
        col = (.19 + 1.24 * lamp) * tone * (.493 + .507 * edge) * (.75 + .31 * noise(r * 24.));
        col +=
            float3(.97, 1., 1.06) * (.074 + 1.186 * lamp) * ga(r - float2(.134, .071), .089, .061);
    }

    // Window reflection, fill from the blue walls and a soft occlusion under the brow.
    if (scene == 3 && frame < 428.) {
        float key = frame < 196. ? smoothstep(184.7, 192.1, frame)
                                 : 1. - .166 * smoothstep(420., 425., frame);
        float3 sun = float3(.982, .827, .776);
        float3 bounce = float3(.53, .508, .566);
        float2 st = float2(abs(q.x), q.y);
        float plane = smoothstep(-.022, .047, q.x + .016 * vN.x);
        float iris = ga(st - float2(.03, -.0007), .016, .011);
        float shadow = ga(st - float2(.03, .0006), .025, .017);
        float cheeks = ga(st - float2(.042, -.028), .017, .014);
        float temple = ga(st - float2(.056, .006), .011, .026);
        if (m == 4) {
            float fr = smoothstep(-.027, .012, q.z);
            float lip = ga(st - float2(.005, -.067), .022, .0075);
            float upper = ga(st - float2(.004, -.064), .02, .0033);
            float brow = g((st.y - .012 - .0049 * sin((st.x - .015) * 77.)) / .0044) *
                         smoothstep(.007, .016, st.x) * fall(.041, .056, st.x);
            float droplet = ga(st - float2(.007, -.046), .0044, .0021);
            float wing = ga(q.xy - float2(.013, -.042), .007, .004);
            float chin = ga(st - float2(.003, -.092), .027, .011);
            float bridge = ga(q.xy - float2(.005, -.019), .011, .024);
            float frown = ga(st - float2(.017, -.068), .006, .004);
            float lwr = ga(st - float2(.031, -.009), .016, .002);
            float arch = ga(q.xy - float2(.013, .026), .029, .017);
            float fold = g((st.x - .017 + .443 * (st.y + .049)) / .0045) * g((st.y + .061) / .016);
            float light = power(dot(vN, normalize(float3(.845, .46, .302))), 2.47);
            float key2 = power(dot(vN, normalize(float3(.946, .257, .409))), 13.);
            float gloss = power(dot(vN, normalize(float3(.582, .422, .72))), 28.);
            float high = power(dot(vN, normalize(float3(.409, .754, .486))), 18.);
            float diffuse = (.053 + .564 * plane + .129 * light) * (.72 + .28 * shade);
            float patch = .762 + .462 * fbm(q.xy * 173. + q.z * 121.);
            float tint = .716 + .491 * fbm(q.xy * 521. + q.z * 296.);
            float hairline = smoothstep(.052, .087, q.y + .026 * sq(q.x / .052));
            float3 flesh = float3(.832, .519, .473);
            float3 skinLight = flesh * diffuse * (.662 + .387 * key) * (.911 + .14 * vN.z);
            skinLight +=
                (bounce * (.083 + .066 * vN.z) + sun * (.111 * plane + .12 * light + .097 * key2)) *
                (.64 + .43 * key);
            skinLight += sun *
                         (.249 * gloss + .213 * high + .614 * bridge + .489 * wing + .118 * arch +
                          .251 * cheeks + .084 * chin) *
                         key * (.26 + .79 * plane);
            skinLight += sun * (.19 * lwr + .147 * temple) * plane;
            skinLight *= 1. - (.29 * shadow + .309 * iris + .251 * brow + .54 * droplet +
                               .134 * lip + .201 * frown + .27 * upper + .16 * fold) *
                                  fr;
            skinLight *= 1. - hairline * .698;
            skinLight *= mix(float3(1.), float3(.927, .623, .692), fr * lip);
            skinLight *= mix(float3(1.), float3(1.035, .879, .893), cheeks);
            skinLight *= patch * tint;
            col = mix(col, skinLight, .56 * fr + .14);
            col *= 1. - fr * (.169 * shadow + .246 * iris + .244 * brow + .154 * fold);
            col += sun * ga(q.xy - float2(.041, -.018), .018, .012) * (.17 + .182 * gloss);
            col += sun * ga(q.xy - float2(.026, .026), .023, .028) * (.173 * key2 + .081 * arch);
            col *= 1. - .327 * ga(q.xy - float2(.009, -.031), .008, .018);
            col += sun *
                   (.196 * ga(q.xy - float2(.012, -.045), .006, .005) +
                    .11 * ga(q.xy - float2(.04, -.054), .011, .019)) *
                   key;
            col *= 1. - .368 * ga(q.xy - float2(-.031, -.003), .024, .018);
            col += sun * .229 * ga(q.xy - float2(.022, -.059), .011, .025) * key;
            col += sun * .203 * ga(q.xy - float2(.038, -.051), .013, .03) * key;
            col += sun * .231 * ga(q.xy - float2(.006, -.074), .018, .002);
        }
        if (m == 5) {
            float2 r = float2((abs(q.x) - .02883) * sign(q.x), q.y + .001) / .0137 -
                       float2(.008 + a.code.z, .018);
            float rad = length(r);
            float ir = fall(.365, .425, rad);
            float rim = g((rad - .363) / .039);
            float pupil = fall(.191, .255, rad);
            float lamp = .208 + .792 * smoothstep(-.035, .032, q.x);
            float3 pigment = mix(float3(.312, .287, .287),
                                 float3(.136, .133, .128) *
                                     (.64 + .713 * noise(float2(atan2(r.x, r.y) * 21., rad * 3.))),
                                 ir);
            col = pigment * (1. - .642 * rim - .931 * pupil) * (.056 + .667 * lamp) *
                  (.44 + .62 * fall(.05, .36, r.y));
            col += float3(1.19, 1.22, 1.28) * (.127 + 1.583 * lamp) *
                   ga(r - float2(.158, .11), .096, .091);
            col += float3(.26, .25, .256) * lamp * ga(r - float2(.276, -.136), .055, .032);
        }
        if (m == 6) {
            float left = smoothstep(-.094, -.026, q.x);
            float top = smoothstep(.036, .129, q.y);
            float occ = ga(q.xy - float2(-.027, .079), .052, .022);
            float tint = noise(q.xy * 285. + q.z * 337.);
            col *= float3(.958, .994, 1.048) * (.512 + .181 * tint + .069 * left);
            col += float3(.713, .639, .582) * (.209 + .16 * tint) * top * (.32 + .66 * left);
            col *= (1. - .244 * occ);
            float flank = ga(q.xy - float2(-.056, .057), .043, .05);
            col += float3(.87, .832, .786) * flank * (.148 + .214 * tint);
            col *= 1. - .19 * ga(q.xy - float2(.089, .017), .025, .062);
            col *= mix(float3(1.), float3(.857, .922, 1.026), flank);
        }
        if (m == 2 && q.y > 1.23 && q.y < 1.57) {
            float throat = ga(q.xy - float2(0., 1.39), .075, .128);
            col *= .704 - throat * .216;
            col +=
                sun * ga(q.xy - float2(-.146, 1.35), .061, .064) * (.161 + 1.012 * power(vN.y, 4.));
            col += sun * (.079 + .297 * key) * ga(q.xy - float2(.034, 1.398), .029, .082);
            col += sun * .458 * power(dot(vN, normalize(float3(.552, .62, .62))), 13.) * key *
                   (1. - .69 * throat);
        }
    }

    if (scene == 3 && frame > 520. && frame < 576. && p.z > -13.) {
        float light = .153 + .638 * g((frame - 534.7) / 2.27) + 1.18 * g((frame - 546.71) / 2.73) +
                      1.284 * g((frame - 562.78) / 3.12) + .817 * g((frame - 574.3) / 1.94);
        float key = power(dot(vN, normalize(float3(.674, .267, .74))), 9.);
        float front = power(dot(vN, normalize(float3(.884, .172, .492))), 5.);
        float hairRim = power(dot(vN, normalize(float3(.355, .859, .391))), 4.);
        float3 coldBounce = float3(.583, .678, .883);
        float3 fleshBounce = float3(1.06, .792, .668);
        if (m == 2) {
            float knee = fall(.742, .87, p.y);
            float high = .297 + .932 * light;
            float gloss = power(dot(vN, normalize(float3(.569, .228, .791))), 29.);
            float sweat = .282 + .718 * fbm(p.xy * 94. + p.z * 67.);
            col *= .687 + .208 * knee;
            col += fleshBounce * high *
                   (.264 * key + .398 * front + .533 * gloss + .171 * hairRim) *
                   (.619 + .747 * sweat);
            col += coldBounce * (.084 * key + .093 * front + .04 * gloss +
                                 .228 * knee * power(-vN.x - .081 * vN.z, 6.));
        }
        if (m == 4 || m == 5 || m == 19) {
            float socket = ga(float2(abs(q.x), q.y) - float2(.031, -.001), .024, .014);
            col *= .612 + .206 * light - .28 * socket;
            col += fleshBounce * (.391 + light) * (.158 * key + .326 * front + .051 * hairRim) *
                   (1. - .71 * socket);
        }
        if (m == 6)
            col = col * float3(.571, .713, .815) +
                  (.13 + .419 * light) * float3(.867, .859, .816) * (.53 * front + hairRim);
        if (m == 12 && p.y > .7)
            col *= .466;
        if (m == 12 && p.y < .6)
            col += float3(.243, .206, .189) * (.37 + .61 * key);
        if (m == 17) {
            col *= .75;
            col += al * coldBounce * (.116 + .172 * key + .411 * front + .609 * light * key);
        }
        if (m == 1 && p.y < .846) {
            col += al * float3(.581, .544, .45) * (.32 + .72 * key + .53 * front);
        }
        if (m == 13 && p.y > .57 && p.y < 1.)
            col = col * float3(1.1, .897, .722) + al * (.083 + .31 * front + .268 * hairRim);
        if (m == 0 && p.y > .736)
            col += coldBounce * (.221 + .84 * light) * power(vN.y, 7.);
        if (m == 14) {
            float2 a1 = p.xz - float2(-.029, -10.012892);
            float2 b1 = p.xz - float2(-.115, -9.144373);
            float2 a2 = p.xz - float2(.015, -8.319890);
            float2 b2 = p.xz - float2(-.094, -7.583359);
            float groundDark = ga(a1 - float2(0., .061), .119, .262) * g((frame - 528.73) / 4.8) +
                               ga(b1 - float2(0., .061), .119, .262) * g((frame - 542.61) / 4.8) +
                               ga(a2 - float2(0., .061), .119, .262) * g((frame - 556.1) / 4.8) +
                               ga(b2 - float2(0., .061), .119, .262) * g((frame - 570.) / 4.8);
            col *= 1. - .738 * groundDark;
        }
    }

    // High window on the right. Grazing light on the brow, right nostril,
    // wet lower eyelid, collar bone and flyaways moves with the head.
    if (scene == 3 && frame < 428.) {
        float flux = frame < 196. ? (.713 + .327 * smoothstep(183., 191., frame))
                                  : (1. - .114 * smoothstep(419., 427., frame));
        float3 warmth = float3(1.02, .84, .768);
        float3 white = float3(1., .968, .951);
        float3 amber = float3(.98, .749, .645);
        float side = smoothstep(-.009, .039, q.x + .013 * vN.x);
        if (m == 4) {
            float sideplane = smoothstep(-.005, .045, q.x + .008 * vN.x);
            float cheek = ga(q.xy - float2(.029, -.027), .021, .014);
            float socket = ga(q.xy - float2(.034, -.007), .017, .023);
            float shadeLine = ga(q.xy - float2(-.028, -.008), .022, .016);
            float wetlid = ga(q.xy - float2(.035, -.007), .008, .0011);
            float upper = ga(q.xy - float2(.031, .016), .023, .005);
            float nose = ga(q.xy - float2(.007, -.024), .006, .022);
            float baseNose = ga(q.xy - float2(.013, -.041), .005, .0056);
            float temple = ga(q.xy - float2(.047, .01), .014, .039);
            float bow = ga(q.xy - float2(.017, .031), .022, .015);
            float brow = ga(q.xy - float2(-.009, .055), .018, .0051);
            float lip = ga(q.xy - float2(.012, -.068), .022, .009);
            float frag = ga(q.xy - float2(.026, -.055), .009, .028);
            float chin = ga(q.xy - float2(.018, -.084), .021, .016);
            float gloss = power(dot(vN, normalize(float3(.502, .614, .654))), 34.);
            float wash = power(dot(vN, normalize(float3(.842, .193, .502))), 6.);
            float wrinkle = .634 + .647 * fbm(q.xy * 241. + q.z * 151.);
            float face = smoothstep(-.047, .006, q.z);
            float3 value = col * (.782 + .071 * sideplane);
            value *= 1. - .309 * cheek - .391 * socket - .234 * shadeLine - .31 * upper - .17 * lip;
            value += amber * (.047 + .114 * wash) * (.34 + .66 * face);
            value += warmth * wrinkle * flux *
                     (.112 * sideplane + .191 * temple + .237 * frag + .136 * chin);
            value += white * wrinkle * flux *
                     (.527 * nose + .693 * baseNose + .217 * bow + .088 * brow + .242 * wetlid +
                      .204 * gloss + .081 * wash);
            value += white * wrinkle * flux *
                     (.132 * ga(q.xy - float2(-.012, -.043), .0049, .003) +
                      .111 * ga(q.xy - float2(.006, -.076), .015, .003));
            value *= 1. - .688 * ga(q.xy - float2(.008, -.045), .0048, .0033) -
                     .146 * ga(q.xy - float2(.023, -.065), .005, .01);
            value *= 1. - .196 * ga(q.xy - float2(.044, -.034), .017, .027) -
                     .203 * ga(q.xy - float2(.031, .002), .016, .014);
            value += float3(.069, .023, .011) * ga(q.xy - float2(-.018, -.04), .047, .059);
            float2 d = float2(abs(q.x), q.y);
            float alar = ga(d - float2(.0093, -.0436), .0053, .0039);
            float crease = ga(d - float2(.018, -.041), .0027, .008);
            float caustic = ga(q.xy - float2(.0136, -.0401), .0031, .0047);
            float lipcorner = ga(d - float2(.0196, -.0684), .0053, .0041);
            float liprim = ga(q.xy - float2(.008, -.0738), .0117, .0023);
            float philtrum = ga(q.xy - float2(.0003, -.0527), .0031, .0067);
            float tip = ga(q.xy - float2(.0033, -.0364), .0049, .0034);
            float wrinkle2 = g((d.y - .0118 - .0044 * sin((d.x - .019) * 99.)) / .0022) *
                             smoothstep(.009, .018, d.x) * fall(.041, .052, d.x);
            value *= float3(.964, .913, .927) * (1. - .184 * crease - .44 * lipcorner -
                                                 .34 * philtrum - .748 * alar - .418 * wrinkle2);
            value += white * flux *
                     (.372 * tip + .293 * caustic + .104 * liprim +
                      .104 * ga(q.xy - float2(.042, .026), .014, .006));
            value += float3(.057, .035, .026) * ga(q.xy - float2(-.032, -.023), .041, .057);
            col = mix(col, value, .919 * face);
        }
        if (m == 5) {
            col *= .628;
            float2 dr = float2((abs(q.x) - .02883) * sign(q.x), q.y + .001) / .0137 -
                        float2(.008 + a.code.z, .018);
            col += white * .093 * side * smoothstep(.253, .589, length(dr)) * fall(.04, .27, dr.y);
            col += white * side * .77 * ga(dr - float2(.149, .104), .103, .088);
        }
        if (m == 6) {
            float low = fall(.067, .117, q.y);
            float edge = smoothstep(-.051, .038, q.x + q.y * .14);
            float gloss = power(dot(vN, normalize(float3(.398, .539, .735))), 4.);
            float wave = g((q.y - .09 + .42 * q.x) / .025);
            float f = .56 + .924 * fbm(float2(481. * q.x - 136. * q.y, 107. * q.z + 121. * q.y));
            col *= .605 + .168 * edge + .063 * f;
            col += float3(.919, .871, .952) * flux * f *
                   ((.158 + .13 * gloss) * edge + .217 * (1. - low) + .181 * wave);
        }
        if (m == 2 && q.y > 1.24 && q.y < 1.54) {
            float sideKey = power(dot(vN, normalize(float3(-.409, .715, .62))), 11.);
            float window = power(dot(vN, normalize(float3(.601, .347, .686))), 16.);
            float cord = ga(q.xy - float2(.032, 1.428), .022, .107);
            float shoulder = ga(q.xy - float2(-.16, 1.331), .078, .069);
            float scatter = .393 + .966 * fbm(q.xy * 197. + q.z * 221.);
            col *= float3(.724, .691, .712) * (.91 + .14 * scatter);
            col += amber * flux * scatter * (.424 * cord + .172 * window + .131 * sideKey);
            col += white * flux * scatter * shoulder * (.055 + .407 * sideKey);
        }
    }
    if (scene == 2 && mode == 0) {
        float glint = smoothstep(-.013, .025, q.x);
        float3 wall = float3(.815, .874, 1.);
        if (m == 5) {
            float2 r = float2((abs(q.x) - .0293) * sign(q.x), q.y + .0015) / .0152 -
                       float2(.041 + a.code.z, -.072);
            col *= .824;
            col += wall * glint *
                   (.109 * smoothstep(.313, .52, length(r)) +
                    .482 * ga(r - float2(.133, .104), .099, .068));
        }
        if (m == 3 && q.y < .211) {
            float fleck = power(dot(vN, normalize(float3(.84, -.27, .461))), 18.);
            float nose = ga(q.xy - float2(.011, -.036), .0067, .012);
            float brow = ga(q.xy - float2(.032, .008), .017, .004);
            float cheek = ga(q.xy - float2(.038, -.012), .014, .01);
            col += wall * (.312 * fleck + .674 * nose + .08 * brow + .314 * cheek) * glint;
        }
        if (m == 22 || m == 9 || m == 8) {
            float spot = power(dot(vN, normalize(float3(.728, -.491, .475))), 9.);
            float rim = power(dot(vN, normalize(float3(.681, .21, .719))), 24.);
            col += wall * (.096 + .615 * spot + .588 * rim) * (.193 + .807 * glint);
        }
    }
    if (mode > 0) {
        float soft = dot(vN, normalize(float3(-.62, .77, .47)));
        col = (float3(.58, .615, .659) + float3(.41, .38, .34) * soft) * (.66 + .34 * shade) +
              edge * .14 + gl * .13;
        if (mode == 2)
            col = col * float3(.169, .22, .31) + float3(.016, .024, .038);
        if (mode == 3)
            col = vN * float3(.5, .5, .5) + .5;
        if (mode == 4)
            col = cold * exp(-a.depth * .66 / c.time.z);
        if (mode == 5)
            col = float3(q.x * 3. + .5, q.y * 3. + .5, m / 32.);
        if (mode == 7) {
            // Lighting holdouts. Empty pixels expose the window, blue selects the
            // neck and green carries directional bounce from the dress set.
            float spec = power(dot(vN, normalize(float3(.792, .061, .619))), 8.);
            float low = power(dot(vN, normalize(float3(.872, -.444, .287))), 5.);
            float head = m == 3 && q.y < .2 ? 1. : 0.;
            float neck = m == 3 && q.y > .2 ? 1. : 0.;
            float lateral = smoothstep(-.031, .044, q.x);
            float2 st = float2(abs(q.x), q.y);
            float w =
                head * (.42 * spec + .29 * low + .25 * ga(st - float2(.029, -.008), .016, .004) +
                        .36 * ga(st - float2(.013, -.041), .007, .005));
            if (m == 5)
                w = .087;
            if (m == 22 || m == 9)
                w = .29 * spec + .26 * low;
            col = float3(0., w * (.13 + .87 * lateral), neck);
        }
        if (mode == 6)
            col = float3(q.z * 3. + .5, shade, nv);
    }
    float3 d = a.edge / max(fwidth(a.edge), float3(.0000001));
    uint mask = uint(a.code.y);
    float dist =
        min(min(mask & 1 ? d.x : 99., mask & 2 ? d.y : 99.), mask & 4 ? d.z : 99.) / c.dims.z;
    float line = (1. - smoothstep(.16, .85, dist)) *
                 smoothstep(.4, 2.8, 1. / (max(fwidth(a.edge.x), fwidth(a.edge.y)) * c.dims.z));
    Surface o;
    o.geom = half4(half3(vN), half(a.depth));
    o.pigment = half4(half3(max(col, 0.)), half(line));
    return o;
}
kernel void resolve(uint2 xy [[thread_position_in_grid]], constant Camera &c [[buffer(0)]],
                    texture2d<half, access::read> geo [[texture(0)]],
                    texture2d<half, access::read> alb [[texture(1)]],
                    texture2d<half, access::write> ldr [[texture(2)]]) {
    int s = int(c.dims.z), mode = int(c.dims.w), scene = int(c.time.y);
    float2 size = c.dims.xy;
    float2 uv = (float2(xy) + .5) / size;
    float n = c.time.x;
    float3 col = 0.;
    float z = 0., wire = 0.;
    float3 N = 0;
    for (int i = 0; i < s; i++)
        for (int j = 0; j < s; j++) {
            uint2 p = xy * s + uint2(i, j);
            float4 q = float4(geo.read(p));
            float4 a = float4(alb.read(p));
            col += a.rgb;
            wire += a.w;
            if ((z == 0. || z > q.w) && q.w > 0.) {
                z = q.w;
                N = q.xyz;
            }
        }
    float inv = 1. / float(s * s);
    col *= inv;
    wire *= inv;
    float2 pix = uv - .5 - c.misc.zw;
    if (scene == 8) {
        uv -= c.misc.zw;
        float3 bg = mode == 0 ? flightBG(uv, n - 1112.) * .593 : float3(.06, .083, .121);
        col = 0.;
        int count = mode == 0 ? 9 : 1;
        for (int k = 0; k < count; k++)
            col += flyingProp(uv, n - 1112. + (float(k) / float(count) - .5) * .41, bg,
                              mode == 3   ? 6
                              : mode == 0 ? 0
                                          : 7);
        ldr.write(half4(half3(col / float(count)), half(0)), xy);
        return;
    }
    if (z == 0.) {
        z = 57.;
        col = mode == 7  ? float3(1., 0., 0.)
              : mode > 0 ? float3(.085, .115, .15)
                         : float3(.009, .014, .025);
    } else if (mode < 3) {
        float angle = hash(xy) * 6.28;
        float2 dir = float2(cos(angle), sin(angle));
        float occ = 0.;
        float width = c.eye.w * size.y;
        float radius = clamp(z * .12, .035, .45);
        for (int i = 0; i < 19; i++) {
            float t = (float(i) + .65) / 19.;
            float r = 1.7 + min(.112 * size.y, radius * width / z) * t * t;
            float2 d = r * dir;
            int2 test = int2((float2(xy) + .5 + d) * s);
            float b = float(geo.read(uint2(clamp(test, int2(0), int2(size * s) - 1))).w);
            float3 delta = float3(d * float2(1., -1.) * z / width +
                                      (b - z) * pix * float2(1.333, -1.) / c.eye.w,
                                  z - b);
            float l = length(delta);
            occ += saturate(dot(N, delta) / max(.0001, l) - .105 - .00044 * z / max(.0001, l)) *
                   fall(radius * .35, radius, l);
            dir = float2(-.73737 * dir.x - .67549 * dir.y, .67549 * dir.x - .73737 * dir.y);
        }
        col *= exp(-occ * (mode == 0 ? .173 : .134));
        if (mode == 2)
            col = mix(col, float3(.618, .87, .975), wire * .937);
    }
    if (mode > 0) {
        ldr.write(half4(half3(col), half(0)), xy);
        return;
    }
    float2 u = uv * float2(1.333, 1.);
    float smoke = fbm(u * 4. + float2(-.0033, .0018) * n) + .32 * fbm(u * 9.5 - .003 * n);
    float fog = 1. - exp(-max(z - c.fx.z, 0.) * c.atm.w * (.62 + .61 * smoke));
    if (scene == 3 && n < 576.)
        fog *= .48 + .52 * smoothstep(7.5, 13., z);
    col = mix(col, c.atm.xyz * (.52 + .74 * smoke), fog);
    float3 blue = float3(.588, .714, .973);
    if (scene == 3 || scene == 6 || scene == 12) {
        float beam = profile(uv - c.fx.xw, float2(scene == 6 ? .088 : .191, .64));
        col += blue * beam * smoke * smoothstep(c.time.z * .962, c.time.z + 4., z) *
               (scene == 6 ? .371 : .287);
        if (scene == 3 && n >= 765. && n < 837.) {
            col += blue * smoke *
                   (.314 * g((uv.x - .484) / .074) * g((uv.y - .328) / .246) +
                    .237 * g((uv.x - .799) / .359) * g((uv.y - .437) / .223)) *
                   smoothstep(4.3, 7.6, z);
            col *= 1. - .27 * smoothstep(.61, .99, uv.y);
        }
        if (scene == 6) {
            col += blue * .071 * smoke * smoothstep(3., 8., z);
            col += blue * .061 * smoke * g((uv.x - .252) / .105) * g((uv.y - .631) / .314) *
                   smoothstep(2.77, 4., z);
            col *= .597 + .42 * smoothstep(.87, 2.77, z);
            col += blue * g((uv.x - .255) / .127) * g((uv.y - .61) / .233) *
                   smoothstep(2.47, 3.6, z) * .132;
            if (z > 3.6)
                col *= .649 + .401 * smoothstep(3.6, 7., z);
            col += float3(.044, .077, .109) * smoothstep(2.88, 6., z) * g((uv.x - .271) / .093) *
                   g((uv.y - .614) / .201);
            col *= 1. - .283 * fall(.08, .37, uv.x);
        }
        if (scene != 6 && n < 576.) {
            float wall = smoothstep(.202, .252, abs(uv.x - .5));
            float dirt = fbm(uv * float2(28., 14.));
            col *= 1. - .625 * smoothstep(.25, .461, abs(uv.x - .5));
            col += wall *
                   (.051 * fbm(uv * float2(26., 31.)) + .159 * power((dirt - .391) * 2., 2.)) *
                   blue * smoothstep(3., 4.72, z);
            if (scene == 3) {
                float irregular = fbm(uv * float2(71., 57.) + float2(.003 * n, 0.));
                col *= 1. - .211 * smoothstep(.23, .461, abs(uv.x - .5));
                col *= 1. - .155 * wall * smoothstep(.356, .871, dirt + .21 * irregular);
                col += blue * (.053 * irregular + .061 * power((dirt - .522) * 2.61, 2.)) * wall;
            }
            if (scene == 3 && n > 520.) {
                float floorGate = smoothstep(10.98, 12.97, z) * g((uv.x - .505) / .203);
                float patterned = fbm(float2(uv.x * 72., uv.y * 169.));
                col += float3(.742, .805, .87) * floorGate * (.23 + .59 * patterned) *
                       (1.61 * g((uv.y - .814) / .018) + 1.33 * g((uv.y - .927) / .032));
                float rock = fbm(uv * float2(44., 34.) + 17.);
                float vertical = fbm(uv * float2(271., 36.));
                col +=
                    blue * (.084 * rock + .492 * power((vertical - .46) * 2.4, 1.5) * rock) * wall;
                col += blue * .591 * smoothstep(16., 19., z) * g((uv.y - .779) / .017) *
                       g((uv.x - .509) / .226);
                col *= 1. - .44 * wall;
                col *= .948 - .12 * smoothstep(8.7, 13., z);
                col += float3(.314, .338, .396) * g((uv.y - .908) / .076) * g((uv.x - .5) / .277) *
                       smoothstep(6.7, 11., z);
            }
        }
    }
    if (scene == 5 || scene == 11) {
        if (scene == 5) {
            col *= .84 + .242 * smoothstep(1.3, 4.1, z);
            col +=
                float3(.047, .039, .053) * (fbm(uv * 21. + .016 * n) - .52) * smoothstep(3., 6., z);
        }
        if (z > 5.1 && scene == 5) {
            float haze = smoothstep(5., 9., z);
            col = mix(col, float3(.329, .363, .419) * (.58 + .37 * smoke), .48 * haze);
        }
        if (scene == 5 && n < 653.) {
            float foreground = 1. - smoothstep(2., 5.8, z);
            col *= 1. - .244 * foreground;
            col = max(float3(0.), col - .017 * foreground);
            col += float3(.33, .407, .565) * smoothstep(4.1, 6.8, z) * smoothstep(.5, .981, uv.x) *
                   g((uv.y - .655) / .415) * .33;
        }
        float ceiling = fall(.0, .564, uv.y);
        float back = smoothstep(5.55, 9.52, z);
        float3 mist =
            mix(float3(.231, .304, .411), float3(.85, .747, .675), smoothstep(.307, .982, uv.x));
        col = mix(col, mist * (.701 + .381 * smoke), back * .283);
        col *= .816 + smoothstep(.293, .913, uv.x) * .39;
        col += float3(.117, .098, .097) * g((uv.x - .946) / .148) * g((uv.y - .581) / .312) *
               smoothstep(2., 5.4, z);
        col +=
            float3(.629, .662, .771) * (.362 + .148 * smoke) * ceiling * smoothstep(5.32, 8.37, z);
        col += float3(.399, .361, .342) * smoke * smoothstep(5.1, 9.1, z) * g((uv.x - .965) / .54);
    }
    if (scene == 1 || scene == 10) {
        if (n < 183.) {
            float p = g((uv.x - .764) / .206) * g((uv.y - .652) / .275);
            col += blue * p * .019 * smoothstep(2.961, 3.7, z);
            col += blue * .056 * g((uv.x - .573) / .088) * g((uv.y - .562) / .342) *
                   smoothstep(3., 4.1, z);
        }
        if (n < 183.) {
            float aperture = length((uv - float2(.446, .496)) * float2(1.26, 1.));
            float dark = fall(.318, .362, aperture) * smoothstep(7.6, 10.1, z);
            col = mix(col, float3(.009, .012, .019), .78 * dark);
            col += blue * .77 * power(1. - saturate((uv.y - .76) * 9.), 1.) * .78 *
                   fall(.371, .442, aperture) * smoothstep(.323, .365, aperture) *
                   smoothstep(6.14, 8., z) * smoothstep(.47, .672, uv.x);
            col += blue * .321 * g((uv.y - .75) / .19) * g((uv.x - .85) / .178) *
                   smoothstep(4., 5.43, z);
            col *= .805 + .228 * smoothstep(.58, .764, uv.x);
            col *= 1. - .2 * g((uv.y - .788) / .183) * g((uv.x - .509) / .122) *
                            smoothstep(5.21, 5.82, z);
            col *= 1. - .32 * g((uv.x - .46) / .094) * g((uv.y - .511) / .338) *
                            smoothstep(3.51, 5.71, z);
            col += float3(.193, .295, .416) * smoothstep(7., 10., z) * g((uv.y - .197) / .055) *
                   g((uv.x - .342) / .23);
            col += blue * .145 * g((uv.y - .844) / .074) * g((uv.x - .73) / .208) *
                   smoothstep(3.6, 5.36, z);
        }
        if (n < 183. && uv.y > .684)
            col += blue * max(.0, uv.y - .684) * .409 * noise(uv * 87.);
        if (n > 294. && n < 377.)
            col *= .56 + .44 * smoothstep(.143, .85, uv.x + .44 * uv.y);
        if (n > 376.)
            col *= .787;
        if (n < 183.)
            col += float3(.037, .05, .089) * g((uv.x - .78) / .209) * g((uv.y - .738) / .238) *
                   smoothstep(1., 3., z);
        if (n >= 295. && n < 377.)
            col += float3(.35, .429, .545) * g((uv.x - .263) / .056) * g((uv.y - .801) / .094) *
                   smoothstep(8., 12., z);
        if (n >= 295. && n < 377.)
            col += float3(.113, .176, .218) * g((uv.x - .217) / .09) * g((uv.y - .719) / .131) *
                   smoothstep(3., 6., z);
    }
    if (scene == 2) {
        col *= .26 + .72 * smoothstep(.156, .693, uv.x);
        col += float3(.013, .023, .031) * g((uv.x - .188) / .294) * smoothstep(1.34, 1.999, z);
        float pass = smoothstep(.38, .74, uv.x);
        float ray = power(dot(N, normalize(float3(.84, -.119, .52))), 3.);
        col += float3(.564, .665, .901) * (.06 + .195 * ray) * pass *
               (.18 + .907 * smoothstep(1.45, 1.79, z));
        col *= 1. - .175 * g((uv.y - .716) / .19) * (1. - pass);
        if (z > 8.)
            col = mix(float3(.025, .054, .051), float3(1.47, 2.11, 3.43),
                      smoothstep(.056, .744, uv.x) * (.52 + smoke * .464)) +
                  g((uv.y - .776) / .21) * (.28 + .37 * smoothstep(.43, .812, uv.x));
    }
    if (scene == 4 || scene == 7) {
        if (n > 649. && n < 696.)
            col += blue * .265 * smoke * smoothstep(1.37, 4.7, z);
        if (n > 649. && n < 696.)
            col += float3(.057, .027, .053) * fall(.37, .84, uv.x);
        if (n >= 862. && n < 1168. && scene == 4)
            col += blue * .083 * smoke * smoothstep(2.1, 6.1, z);
        if (n >= 428. && n < 521.) {
            col *= .861 + .09 * smoothstep(.19, .467, uv.y);
            col += blue * .086 * smoke * fall(.0, .681, uv.y);
            col *= 1. - .61 * smoothstep(.464, .789, uv.y);
        }
        if (n < 521.)
            col += blue * .269 * fall(0., .701, uv.y) * smoothstep(6., 12., z) * smoke;
        float a = profile(uv - float2(c.fx.w, .34), float2(.422, .52));
        col += blue * a * smoke * .12 * smoothstep(1., 6., z);
        if (n >= 1164. && n < 1205.) {
            float2 center = n < 1184. ? float2(.506, .42) : float2(.405, .45);
            float h = n < 1184. ? (n - 1165.) / 17. : (n - 1181.) / 26.;
            float t = saturate(h);
            float d = length((uv - center) * float2(1.2, 1.));
            float hit = saturate(1. - smoothstep(.012, .08 + .84 * t, d * (1.19 - .33 * smoke)));
            float3 pulse = mix(blue * 2.15, float3(2.7, 2.26, 1.96), power(hit * 1.83, 3.));
            hit = saturate(hit + .71 * (1. - smoothstep(.09, .512, d)) * smoothstep(.12, .44, h));
            col += blue * (.19 + .35 * smoke) * smoothstep(.14, .495, h);
            col +=
                pulse * hit * (.17 + .93 * smoothstep(1., 6., z)) * smoothstep(.0, .25, h) * 2.18;
            if (n >= 1168. && n < 1184.) {
                float layer = .46 + .144 * smoke + .514 * smoothstep(1168., 1180., n);
                float nd = length((uv - float2(.494, .295)) * float2(1.03, .81));
                float tint = fall(.322, .521 + layer * .15, nd + .047 * smoke);
                float fill = smoothstep(6.4, 9.61, z);
                float3 hot = float3(1.124, 1.024, .943);
                float3 cool = mix(blue * (.449 + .332 * smoke), float3(.751, .948, 1.037), tint);
                float heat = fall(.29, .48, nd + .041 * smoke - .129 * smoothstep(1169., 1179., n));
                heat = saturate(heat + .9 * pow(fall(.041, .196, abs(uv.x - .5)), 2.));
                col = mix(mix(col * .53 + blue * .176, cool, fill * .887), hot,
                          heat * (.191 + .813 * fill));
                col += blue * (.147 + .314 * tint) * saturate(1. - fill);
            }
            if (n >= 1184.) {
                float q = smoothstep(1185., 1204., n);
                float2 xy = uv - float2(.497, .319);
                float energy = (.24 + q * .943 + .09 * smoke) *
                               fall(.066, .645, length(xy * float2(1.17, .735)));
                float3 spray = mix(float3(.23, .374, .582), float3(1.25, 1.139, .998),
                                   saturate(energy * 1.31 + .111));
                float mask = smoothstep(1.14, 5.21, z);
                float edge1 = fall(.596, .822 - .065 * uv.y, uv.x);
                float mask2 = fall(.778 - .043 * uv.y, .793 - .043 * uv.y, uv.x);
                float3 fog = blue * smoke * (.119 + .215 * energy);
                col = mix(.018 + blue * .034 * smoke,
                          mix(float3(.087, .129, .191), spray + fog, edge1), mask);
                col += max(.0, energy - .142) * blue * smoothstep(1.212, 3.271, z) * .67;
                col += float3(.321, .294, .261) * mask2 * smoothstep(9., 11., z) *
                       smoothstep(.219, .431, uv.x);
                col *= .712 + .203 * smoke;
                col += blue * .32 * fall(.10, .39, uv.x) * smoothstep(1.14, 2.86, z);
            }
        }
    }
    if (scene == 11) {
        float drift = n - 1205.;
        float mist = fbm(uv * 4.2 + float2(.016 * drift, -.011 * drift));
        float fumes = fbm(uv * float2(11.4, 7.3) + float2(.013 * drift, -.008 * drift));
        float density = .151 + .514 * smoothstep(30., 218., drift);
        float screen = smoothstep(.23, .96, uv.x);
        float travel = 1. - exp(-max(0., z - 2.28) * .325);
        float3 vapor =
            mix(float3(.764, .857, .996), float3(.988, .94, .853), smoothstep(97., 211., drift));
        float fogA =
            .129 + density * (.67 + .216 * mist) + .244 * travel + (.126 + .149 * mist) * screen;
        float3 sky = vapor * (.744 + .19 * mist + .094 * fumes);
        col = mix(col, sky, saturate(fogA));
        col += float3(.016, .018, .038);
        if (z > 6.1)
            col = mix(col, sky * .79, smoothstep(6.1, 10., z) * .648);
    }
    float dof = clamp(abs(1. - c.time.z / z) * c.time.w, 0., 16.) * size.y / 1080.;
    if (scene == 9)
        dof = 0.;
    if (scene == 2)
        dof *= 1.13;
    if (scene == 5 || scene == 11)
        dof *= .52;
    ldr.write(half4(half3(col), half(dof)), xy);
}
kernel void film(uint2 xy [[thread_position_in_grid]], constant Camera &c [[buffer(0)]],
                 device uchar4 *out [[buffer(1)]], texture2d<half> ldr [[texture(2)]]) {
    float2 size = c.dims.xy;
    float2 uv = (float2(xy) + .5) / size;
    int mode = int(c.dims.w);
    int scene = int(c.time.y);
    float4 cur = float4(ldr.sample(linearS, uv));
    float3 col = cur.xyz;
    float n = c.time.x;
    float seed = hash(xy, uint(n));
    if (mode == 0 && scene != 9) {
        float angle = seed * 6.28;
        float2 dir = float2(cos(angle), sin(angle));
        float3 bloom = 0.;
        float3 lens = 0.;
        for (int k = 0; k < 23; k++) {
            float t = (float(k) + seed) / 23.;
            float2 haze = dir * (.002 + .039 * t * t) * float2(.75, 1.);
            float3 sample0 = float3(ldr.sample(linearS, uv + haze).rgb);
            bloom += max(sample0 - .49, 0.);
            float2 delta = dir * (sqrt(t) * cur.w + .54);

            float4 q = float4(ldr.sample(linearS, uv + delta / size));
            lens += mix(q.xyz, col, saturate((cur.w - q.w - 2.) * .17));
            dir = float2(-.73737 * dir.x - .67549 * dir.y, .67549 * dir.x - .73737 * dir.y);
        }
        col = (lens + bloom * c.misc.y) / 23.;
        col *= c.misc.x;
        float vignette = 1. - .41 * smoothstep(.26, .785, length((uv - .5) * float2(1.095, 1.)));
        col *= vignette;
        float grey = dot(col, float3(.263, .665, .072));
        col = mix(float3(grey), col,
                  scene == 1 || scene == 2 || scene == 5 || scene == 11 || scene == 10 ? .721
                  : scene == 3                                                         ? .919
                                                                                       : .86);
        if (n > 1167. && n < 1205.)
            col = min(col, float3(1.317, 1.113, .956));
        col = max(.0, (col - .012) * 1.08);
        col = mix(col, .74 + .286 * (1. - exp(-3.48 * (col - .74))), step(.74, col));
        col = pow(max(float3(.0), col), float3(.91, .899, .896));
        col += float3(.008, .009, .018);
        if (scene == 5 || scene == 11 || scene == 1 || scene == 10 || scene == 2) {
            float grit = noise(float2(xy) * .544 + float(n) * 3.747) +
                         noise(float2(xy) * .287 + float(n) * 7.213) - 1.;
            col += grit * (.009 + .009 * col.g);
        }
        col += ((seed - .5) + (hash(xy + uint2(437, 5), uint(n)) - .5)) * (.0125 + .006 * col.g);
    }
    out[xy.y * uint(size.x) + xy.x] = uchar4(saturate(float4(col, 1.)) * 255. + .5);
}
