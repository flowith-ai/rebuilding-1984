"""Workwear in metres. Individual patterns for the light undershirt, sleeveless
smock and soft work trousers. Row coordinates on both sides of the hinge
share the same transported frame so the garment is continuous through a bend."""

from mesh import *
from human import human

slate = a([0.425, 0.464, 0.529])
shirt = a([0.496, 0.525, 0.584])
stone = a([0.457, 0.458, 0.455])


def closed(c):
    return np.vstack((c, c[:1]))


def rib(t, c=0.1):
    return np.tanh(np.sin(t) * 2.03) * (0.5 + 0.5 * np.cos(t - c))


@lru_cache(None)
def smock(cut, walk=False, lod=0):
    m = Mesh()
    K, L = [(92, 80), (48, 42), (24, 23)][lod]
    th, s = np.meshgrid(np.arange(K) * 2 * pi / K, np.linspace(0, 1, L))
    ph = cut * 4.728
    # A long loose hem for the tunnel. The seated version piles onto the lap.
    bottom = -0.302 if walk else -0.07
    bands = [
        [bottom, 0.229 if walk else 0.192, 0.157 if walk else 0.146],
        [bottom + 0.014, 0.223 if walk else 0.192, 0.15],
        [bottom + 0.058, 0.219 if walk else 0.189, 0.145],
    ]
    bands += [
        [0.037, 0.196, 0.132],
        [0.077, 0.186, 0.126],
        [0.185, 0.162, 0.115],
        [0.301, 0.177, 0.12],
        [0.392, 0.193, 0.123],
        [0.449, 0.208, 0.109],
        [0.465, 0.237, 0.10],
        [0.49, 0.228, 0.095],
        [0.537, 0.153, 0.083],
        [0.561, 0.102, 0.079],
        [0.567, 0.088, 0.072],
    ]
    y = bottom + (0.567 - bottom) * s
    w, d = PchipInterpolator(a(bands)[:, 0], a(bands)[:, 1:], axis=0)(y).transpose(2, 0, 1)
    x = np.sin(th)
    z = np.cos(th)
    fr = z.clip(0, 1)
    u = abs(x)
    # Scoop out the neckline. Compress the armholes and keep the cloth slack below them.
    k = (
        0.806
        if walk
        else 1.057 + 0.183 * cos(ph) + (0.079 if cut == 0 else -0.218 if cut == 1 else 0.06)
    )
    neckdrop = 0.063 * k * fr**1.92 + 0.007 * x + 0.0062 * np.sin(ph + 2.0 * th) * fr
    y -= neckdrop * smooth(0.365, 0.572, y) ** 1.56
    y += (
        0.008 * np.sin(3 * th + ph) * bell((s - 0.17) / 0.23)
        + 0.005 * x
        + 0.004 * np.sin(th * 6 + ph) * bell((s - 0.924) / 0.08)
    )
    w += 0.008 * np.sin(2 * th + ph) * s
    b = th + 0.022 * np.sin(8 * y + ph + 3 * th) + 0.123 * fr * np.sin(5 * y + th + ph)
    # Long gravity folds. Small transverse compression folds occur at the waist only.
    f = (
        0.0072 * np.sin(7 * b + ph)
        + 0.004 * np.sin(11 * b - ph)
        + 0.0031 * np.sin(16 * b + 0.4 * ph)
        + 0.0012 * rb(b, ph, y)
    ) * (0.66 + 0.53 * s)
    f += 0.0068 * rib(24 * b + ph - 3 * y) * bell((y - 0.43) / 0.129)
    f -= 0.0092 * bell((u - 0.74 - 0.105 * np.sin(7 * y + ph)) / 0.081) * bell((y - 0.339) / 0.137)
    f += 0.0072 * bell((u - 0.642 - 0.16 * np.sin(7 * y + ph)) / 0.094) * bell((y - 0.34) / 0.136)
    crease = y - 0.078 + 0.041 * x * np.sin(2 * th + ph) + 0.011 * np.sin(6 * th + ph)
    if walk:
        f *= 1.196
        w *= 1.045 - 0.058 * bell((y - 0.115) / 0.17)
        f += 0.008 * rib(57 * y + ph - 2 * th) * bell((y + 0.19) / 0.08) + 0.002 * bell(
            (s - 0.068) / 0.011
        )
    else:
        f += (0.014 * np.cos(64 * crease + 0.4) + 0.0047 * np.cos(112 * crease + 0.9)) * bell(
            crease / 0.071
        )
        f += 0.007 * bell((y - 0.13 - 0.112 * x * np.sin(3 * th + ph)) / 0.034) * fr
    if not walk:
        # Enough slack for the lower folds to turn outwards onto the lap.
        f *= 1.086
        w += 0.026 * bell((y - 0.096) / 0.123) - 0.002 * bell((y - 0.29) / 0.137)
        d += 0.056 * fr * bell((y - 0.065) / 0.10) + 0.013 * fr * bell((y - 0.167) / 0.108)
        f += 0.009 * rib(27 * y + 6 * th + ph) * bell((y - 0.357) / 0.137)
        f += fr * (0.027 * bell((crease - 0.038) / 0.015) - 0.007 * bell((crease - 0.067) / 0.018))
        f -= (
            0.0106
            * fr
            * bell((u - 0.54 - 0.162 * np.sin(y * 11 + ph)) / 0.105)
            * bell((y - 0.27) / 0.144)
        )
    # Diagonal tension between placket, underarm and centre of gravity.
    v1 = y - 0.392 + 0.373 * u + 0.032 * np.sin(2.1 * th + ph)
    f += fr * (0.0053 * bell(v1 / 0.028) - 0.0035 * bell((v1 + 0.039) / 0.017))
    f += 0.0033 * fr * np.cos(47 * y + np.sin(9 * th + ph) * 2 + 3 * x) * bell((y - 0.207) / 0.118)
    w -= 0.013 * bell((y - 0.477) / 0.036)
    f *= 1.0 - 0.59 * smooth(0.91, 1.0, s)
    # A flat lapped opening with a single corded edge.
    placket = x + 0.017 * np.sin(19 * y + ph) + 0.014 * np.sin(7 * y)
    f += (
        fr
        * smooth(0.234, 0.413, y)
        * (0.008 * bell((placket + 0.019) / 0.045) - 0.006 * bell((placket - 0.033) / 0.028))
    )
    z0 = (
        (0.007 if walk else 0.014) * s
        - 0.016 * bell((y - 0.456) / 0.116)
        + 0.014 * fr * bell((y - 0.399) / 0.092)
    )
    pts = np.stack(((w + f) * x, y, (d + f) * z + z0), 2)
    col = slate * (0.976 + 0.066 * sin(ph))
    shade = (
        1.0
        - 0.136 * bell((y - 0.412) / 0.055) * u**4
        - 0.15 * bell((placket - 0.044) / 0.038) * fr * smooth(0.248, 0.37, y)
        + 0.048 * np.cos(3 * b - ph)
    )
    m.add(pts, grid(L, K), shade.reshape(-1, 1) * col, CLOTH)
    if lod < 2:
        # Folded neck binding, narrow rolled edge and two nested stitches.
        edge = pts[-1]
        base = pts[-1 - max(3, L // 23)]
        a0 = np.linspace(0, 1, 9)[:, None, None]
        inward = unit(edge - [0, 0.525, -0.008])
        roll = edge + (base - edge) * a0 + inward * (0.0027 + 0.004 * np.sin(pi * a0))
        roll[:, :, 1] += (0.002 * np.sin(8 * th[-1] + ph) + 0.002 * np.cos(5 * th[-1]))[None, :]
        m.add(roll, grid(9, K), col * 0.91, CLOTH)
        roll[:, :, 2] += 0.0023 * fr[-1] ** 2
        m.cord(closed(roll[0]), 0.0041, col * 0.716, CLOTH, 7)
        m.cord(closed(roll[4]), 0.00122, col * 0.92, CLOTH, 7)
        m.cord(closed(roll[-1]), 0.00125, col * 0.962, CLOTH, 6)
        m.cord(closed(pts[1]), 0.0029, col * 0.91, CLOTH, 5)
        if walk:
            m.cord(closed(pts[max(1, L // 16)]), 0.0021, col * 0.918, CLOTH, 5)
        # The yoke follows the smock from the nape to the armhole. Only the
        # turned edge projects beyond the cap of the undershirt.
        if not walk:
            # Short, offset placket floats over the sternum with a stitched edge.
            start = int(np.searchsorted(y[:, 0], 0.241))
            fly = pts[start:, 0].copy()
            fly[:, 2] = np.maximum(
                fly[:, 2] + 0.011, 0.119 + 0.012 * bell((fly[:, 1] - 0.379) / 0.123)
            )
            fly[:, 2] -= 0.039 * smooth(0.404, 0.518, fly[:, 1])
            m.cord(fly, 0.0056, col * 0.792, CLOTH, 8)
            m.cord(fly + [0.006, 0, 0.0019], 0.0024, col * 0.593, CLOTH, 6)
            for v0 in fly[7:-3:9]:
                m.orb(v0 + [0.002, 0, 0.005], (0.0048, 0.0048, 0.0029), col * 0.61, CLOTH, 9, 6)
        for side in (-1, 1):
            ids = side * np.arange(K // 7, K // 2 - K // 7 + 1)
            top = int((L - 1) * (0.546 - bottom) / (0.567 - bottom))
            low = int((L - 1) * (0.388 - bottom) / (0.567 - bottom))
            front = pts[low:top, ids].copy()
            r = np.linspace(1, 0, len(front))[:, None]
            edge = np.sin(th[0, ids]) ** 6
            front[:, :, 0] += side * (0.002 + 0.032 * edge * r**1.46)
            front[:, :, 2] += 0.003 * np.cos(th[0, ids])
            front[:, :, 1] += 0.025 * edge * r + 0.002 * np.sin(4 * th[0, ids] + ph)
            m.add(front, grid(len(front), len(ids), False), col * 0.955, CLOTH)
            m.cord(front[0], 0.0029, col * 0.896, CLOTH, 7)
            m.cord(front[1], 0.0014, col * 0.81, CLOTH, 6)
        for s0 in (-1, 1):
            j = int((L - 1) * (0.484 - bottom) / (0.567 - bottom))
            for delta in (0,):
                row = pts[j + delta].copy()
                row[:, 1] += 0.0024
                m.cord(closed(row), 0.00127, col * 0.956, CLOTH, 5)
                if lod:
                    break
            m.cord(pts[:j, (K // 4) * s0], 0.002, col * 0.874, CLOTH, 5)
        j = int(np.searchsorted(y[:, 0], 0.258))
        for k0 in (0, -1):
            m.cord(pts[j:, k0] + [0, 0, 0.0012], 0.0019, col * 0.75, CLOTH, 5)
        for k0 in np.linspace(j + 1, L - 4, 4, dtype=int):
            m.orb(pts[k0, 0] + [0, 0, 0.001], (0.0043, 0.0043, 0.0026), slate * 0.64, CLOTH, 8, 5)
        if walk:
            # A fine communication lead draped over the front of the smock.
            m.cord(
                [
                    (-0.076, 0.627, 0.062),
                    (-0.093, 0.555, 0.098),
                    (-0.093, 0.455, 0.127),
                    (-0.063, 0.346, 0.145),
                    (-0.011, 0.31, 0.154),
                    (0.033, 0.273, 0.156),
                    (0.008, 0.146, 0.167),
                ],
                0.0035,
                stone * 1.13,
                RUBBER,
                7,
                32,
            )
            m.cord([(0.011, 0.156, 0.167), (0.007, 0.096, 0.178)], 0.008, iron, METAL, 7)
            for d0 in (1, -1):
                side = d0 * np.arange(1, K // 9)
                row = int(np.searchsorted(y[:, 2], 0.33))
                m.cord(pts[row, side, :] + [0, 0, 0.004], 0.002, slate * 0.75, CLOTH, 6)
    b, _ = m.done()
    b[:, 7] = 0.28 + 0.59 * bell((b[:, 1] - 0.27) / 0.152)
    return m


def rb(t, p, y):
    return np.sin(24 * t + p + 3 * y) + np.sin(33 * t - 5 * y) + 0.71 * np.sin(51 * t + 9 * y + p)


@lru_cache(None)
def throat_m(variant, lod, portrait=False):
    # Section planes in torso coordinates. Start the trapezius below the collar.
    # The two SCM heads curve separately from behind the ear to the sternum.
    m = Mesh()
    K, L = (96, 67) if not lod else (28, 22)
    t, y = np.meshgrid(np.arange(K) * 2 * pi / K, np.linspace(0.401, 0.679, L))
    x = np.sin(t)
    z = np.cos(t)
    u = abs(x)
    fr = smooth(-0.36, 0.51, z)
    ab = a(
        [
            [0.401, 0.091, 0.068, 0.002],
            [0.458, 0.073, 0.061, -0.009],
            [0.489, 0.064, 0.057, -0.01],
            [0.514, 0.053, 0.051, -0.008],
            [0.551, 0.0456, 0.046, -0.006],
            [0.577, 0.0447, 0.0459, -0.003],
            [0.607, 0.0454, 0.046, 0.003],
            [0.639, 0.046, 0.045, 0.009],
            [0.679, 0.039, 0.035, 0.009],
        ]
    )
    w, d, delta = PchipInterpolator(ab[:, 0], ab[:, 1:], axis=0)(y).transpose(2, 0, 1)
    w *= 1.0 + 0.039 * sin(variant * 3.54)
    d *= 1.0 + 0.024 * cos(variant * 1.96)
    if portrait:
        w *= 1.077 - 0.025 * bell((y - 0.582) / 0.017)
        w += 0.0045 * smooth(0.585, 0.548, y) + 0.0035 * bell((y - 0.599) / 0.022)
        d *= 1.063
        w += (
            0.0046 * bell((y - 0.507) / 0.037)
            + 0.0066 * smooth(0.572, 0.472, y)
            + 0.0021 * bell((y - 0.508) / 0.026)
        )
        delta -= 0.0093 * smooth(0.571, 0.473, y)
        d += 0.004 * bell((y - 0.539) / 0.048)
        # Recede under the mandibular ramus and keep the nape rounded behind the ear.
        w -= 0.0108 * smooth(0.559, 0.606, y) + 0.003 * smooth(0.586, 0.643, y)
        w += 0.0021 * bell((y - 0.552) / 0.021)
        delta -= 0.0113 * smooth(0.549, 0.603, y) + 0.0034 * bell((y - 0.577) / 0.026)
        w -= 0.0042 * bell((y - 0.592) / 0.023)
        w += 0.0028 * bell((y - 0.556) / 0.021)
        d -= 0.0072 * smooth(0.578, 0.629, y)
        d += 0.0028 * bell((y - 0.583) / 0.021)
        d += 0.005 * bell((y - 0.54) / 0.034)
    else:
        w += 0.0036 * smooth(0.51, 0.44, y)
    side = np.sign(x)
    rh = y + 0.0024 * side
    mastoid = 0.216 + 4.67 * (rh - 0.461) + 0.017 * np.sin(35 * y + variant)
    cord = bell((u - mastoid) / 0.148) + 0.382 * bell((u - mastoid - 0.214) / 0.085)
    lift = bell((y - 0.552) / 0.081)
    f = 0.0048 * cord * lift * fr
    f -= 0.00165 * bell((u - mastoid + 0.142) / 0.096) * lift * fr
    f += 0.0021 * bell((y - 0.537) / 0.01) * bell(x / 0.225) * fr
    f += 0.0028 * bell((y - 0.551) / 0.021) * bell(x / 0.17) * fr
    f -= 0.0011 * bell((y - 0.524 + 0.003 * x) / 0.0034) * bell(x / 0.43) * fr
    f += 0.00051 * bell((y - 0.514 + 0.004 * x) / 0.0046) * bell(x / 0.54) * fr
    f -= 0.0014 * bell(x / 0.186) * bell((y - 0.476) / 0.021) * fr
    f += 0.00064 * np.sin(3 * t - 0.36 * variant) * lift
    if portrait:
        f *= 1.0 - 0.66 * smooth(0.564, 0.61, y)
    col = stone * (0.941 + 0.027 * sin(1.342 * variant))
    under = 1.0 - 0.34 * smooth(0.556, 0.624, y) * fr - 0.106 * bell((y - 0.494) / 0.027)
    pts = np.stack((x * (w + f), y, z * (d + f) + delta + 0.0027 * lift), 2)
    if portrait:
        from mesh import normals

        b = normals(pts.reshape(-1, 3), grid(L, K)).reshape(L, K, 3)
        # Blend the surface normals at the sides, where the neck folds under the jaw.
        m1 = bell((y - 0.588) / 0.019) * smooth(0.19, 0.84, u)
        aim = unit(np.stack((x, -0.65 - 0.22 * z, z * 0.57), 2))
        b = unit(b + 1.29 * m1[:, :, None] * aim)
        under *= 1.0 - 0.222 * m1
        m.add(pts, grid(L, K), col * under.reshape(-1, 1), FACE, n=b.reshape(-1, 3))
    else:
        m.add(pts, grid(L, K), col * under.reshape(-1, 1), FACE)
    return m


@lru_cache(None)
def portrait_coat():
    # Continuous woven yoke. Raise its back edge and fold the ribbed binding
    # over the collar without a second concentric cylinder.
    m = Mesh()
    R, K = 113, 128
    rings = a(
        [
            [-0.14, 0.192, 0.146],
            [0.10, 0.173, 0.139],
            [0.292, 0.199, 0.145],
            [0.405, 0.229, 0.145],
            [0.469, 0.245, 0.124],
            [0.506, 0.237, 0.108],
            [0.526, 0.207, 0.093],
            [0.551, 0.156, 0.089],
            [0.573, 0.114, 0.087],
            [0.595, 0.084, 0.075],
            [0.598, 0.072, 0.066],
            [0.601, 0.061, 0.061],
            [0.603, 0.055, 0.055],
        ]
    )
    u = np.linspace(0, 1, R)
    v = 1.0 - (1.0 - u) ** 2.45
    th, y = np.meshgrid(np.arange(K) * 2 * pi / K, -0.14 + 0.743 * v)
    w, d = PchipInterpolator(rings[:, 0], rings[:, 1:], axis=0)(y).transpose(2, 0, 1)
    x = np.sin(th)
    z = np.cos(th)
    f = smooth(-0.19, 0.79, z)
    radial = (
        0.0038 * np.sin(13 * th + 3 * np.cos(12 * y))
        + 0.0049 * np.cos(19 * th - 1.9 * np.sin(14 * y))
        + 0.0021 * np.sin(32 * th + 27 * y)
    )
    radial *= 1.0 - 0.85 * smooth(0.544, 0.598, y)
    fold = (
        0.0029 * np.cos(5 * th - 11 * y)
        + 0.0021 * np.sin(12 * th + 51 * y)
        + 0.0017 * np.sin(28 * th - 6 * y)
    )
    k = smooth(0.397, 0.598, y)
    rise = (0.004 - 0.035 * f**2 + 0.003 * x + fold) * k
    rise += 0.0032 * bell((y - 0.589) / 0.006)
    w += 0.015 * bell((y - 0.589) / 0.005)
    d += 0.011 * bell((y - 0.589) / 0.005)
    pts = np.stack([x * (w + radial), y + rise, z * (d + radial) + 0.011 * k], axis=2)
    m.add(pts, grid(R, K), slate, CLOTH)
    for j, rad in [(-20, 0.0028), (-17, 0.0013), (-8, 0.003)]:
        m.cord(closed(pts[j]), rad, slate * 0.864, CLOTH, 7)
    for s in (-1, 1):
        line = pts[8:-11, int(K / 4) * s]
        m.cord(line, 0.0023, slate * 0.86, CLOTH, 8)
        m.cord(line + [0.0011 * s, 0.0001, 0.0053], 0.0011, slate * 0.935, CLOTH, 6)
    edge = pts[14:-8, 0, :]
    m.cord(edge, 0.0029, slate * 0.83, CLOTH, 7)
    m.cord(edge + [0.007, 0.0, -0.0007], 0.0017, slate * 0.73, CLOTH, 7)
    return m


@lru_cache(None)
def palm(s, curve=0, lod=0):
    # Use the articulated hand of the base cage. Establish a local frame at the wrist,
    # then progressively flex MCP and interphalangeal joints toward the palm.
    src, groups, j = human("m")
    o = j["l-hand"]
    d = unit(j["l-finger-3-1"] - o)
    t = j["l-finger-2-1"] - j["l-finger-5-1"]
    fwd = unit(t - d * (t @ d))
    out = np.cross(fwd, d)
    if out[0] < 0:
        out = -out
    raw = (src - o) @ np.stack([out, -d, fwd], axis=1)
    q = groups["body"]
    q = q[(raw[q, 1].max(1) < 0.039) & (src[q, 0].min(1) > 0.374)]
    ind, q1 = np.unique(q, return_inverse=True)
    q = q1.reshape(-1, 4)
    p = raw[ind].copy()
    x, y, z = p.T
    # Narrow the spaces between the fingers and leave a slight stagger at the tips.
    z *= 0.946
    finger = smooth(-0.032, 0.016, x) * smooth(-0.079, -0.094, y)
    curl = [1.05, 1.37, 0.82, 0.56][curve]
    for b, theta in [(0.076, 0.68), (0.111, 0.77), (0.136, 0.42)]:
        k = (
            (0.45 + 0.55 * float(curve != 3))
            * theta
            * curl
            * smooth(-0.034, -0.006, x)
            * smooth(b - 0.008, b + 0.008, -y)
        )
        u = x.copy()
        v0 = y.copy() + b
        x[:] = u * np.cos(k) + v0 * np.sin(k)
        y[:] = -b - u * np.sin(k) + v0 * np.cos(k)
    x *= s
    if not lod:
        p, q = subdiv(p, q)
    m = Mesh()
    m.add(p, q, stone * 1.04, FACE)
    return m


@lru_cache(None)
def shoe(lod):
    m = Mesh()
    m.lathe(
        [
            (-0.081, 0.0002, 0.001, 0.054),
            (-0.081, 0.048, 0.116, 0.055),
            (-0.077, 0.053, 0.127, 0.055),
            (-0.065, 0.054, 0.129, 0.055),
            (-0.057, 0.053, 0.128, 0.055),
        ],
        (0.118, 0.129, 0.145),
        RUBBER,
        24,
        power=0.73,
    )
    m.lathe(
        [
            (-0.059, 0.053, 0.127, 0.055),
            (-0.05, 0.055, 0.13, 0.055),
            (-0.03, 0.054, 0.129, 0.055),
            (-0.018, 0.052, 0.118, 0.048),
            (0.005, 0.05, 0.085, 0.021),
            (0.022, 0.047, 0.068, 0.013),
            (0.055, 0.047, 0.055, 0),
            (0.107, 0.049, 0.054, -0.002),
            (0.113, 0.048, 0.054, -0.002),
        ],
        (0.367, 0.403, 0.456),
        CLOTH,
        18 if lod else 34,
        steps=11 if lod else 30,
        f=0.017,
        power=0.8,
    )
    if not lod:
        for z in (0.058, 0.069, 0.082, 0.095):
            y = 0.038 - 0.54 * (z - 0.048)
            m.cord(
                [(-0.028, y - 0.006, z), (0, y + 0.003, z), (0.026, y - 0.006, z)],
                0.0023,
                slate * 0.8,
                CLOTH,
                6,
                8,
            )
        for sign in (-1, 1):
            m.cord(
                [
                    (sign * 0.045, -0.013, 0.117),
                    (sign * 0.051, -0.025, 0.143),
                    (sign * 0.031, -0.027, 0.171),
                    (0, -0.027, 0.178),
                ],
                0.00145,
                stone,
                CLOTH,
                5,
                9,
            )
    return m


@lru_cache(None)
def flat_pattern(leg, lod, cut, sitting):
    # The first and last bands have the same material coordinates in every pose.
    k, h = [(42, 69), (24, 39), (14, 24)][lod]
    t0 = np.linspace(-0.193, 1.944 if leg else 2.0, h)
    if leg:
        t0 = np.r_[
            t0[t0 < 1.692],
            np.array([1.696, 1.713, 1.721, 1.735, 1.773, 1.815, 1.848, 1.878, 1.886, 1.900, 1.907]),
        ]
    s, t = np.meshgrid(np.arange(k) * (2 * pi / k), t0)
    co = np.cos(s)
    si = np.sin(s)
    ph = cut * 1.973
    if leg:
        pr = [
            [-0.193, 0.041, 0.048],
            [-0.12, 0.083, 0.088],
            [0.015, 0.095, 0.105],
            [0.233, 0.09, 0.104],
            [0.574, 0.079, 0.087],
            [0.889, 0.073, 0.078],
            [1.0, 0.070, 0.076],
            [1.187, 0.068, 0.081],
            [1.482, 0.068, 0.075],
            [1.644, 0.064, 0.073],
            [1.701, 0.065, 0.072],
            [1.713, 0.064, 0.071],
            [1.721, 0.071, 0.078],
            [1.755, 0.072, 0.081],
            [1.87, 0.07, 0.075],
            [1.886, 0.068, 0.074],
            [1.9, 0.059, 0.065],
            [1.91, 0.033, 0.037],
        ]
    else:
        pr = [
            [-0.193, 0.002, 0.002],
            [-0.168, 0.023, 0.024],
            [-0.061, 0.053, 0.054],
            [0.146, 0.064, 0.067],
            [0.279, 0.062, 0.062],
            [0.749, 0.056, 0.055],
            [1.001, 0.055, 0.058],
            [1.182, 0.056, 0.063],
            [1.58, 0.049, 0.055],
            [1.793, 0.045, 0.046],
            [1.853, 0.044, 0.048],
            [1.9, 0.043, 0.047],
            [1.955, 0.043, 0.045],
            [2.0, 0.041, 0.0435],
        ]
    pr = a(pr)
    w, d = PchipInterpolator(pr[:, 0], pr[:, 1:], axis=0)(t).transpose(2, 0, 1)
    # Tapered vertical ribs, puckering over the bent joint and tension collapsing into the cuff.
    r = s + 0.12 * np.sin(4 * t + 2 * s + ph) + 0.114 * np.sin(1.86 * t + ph)
    wrinkle = (
        0.0039 * np.sin(5 * r + ph)
        + 0.0022 * np.sin(8 * r - 0.7 * ph)
        + 0.0016 * np.cos(13 * r + ph - 2 * t)
    )
    bend = t + 0.098 * np.cos(s + ph) + 0.063 * si + 0.018 * np.sin(3 * s + ph)
    crease = (
        0.0073 * rib(24 * bend + ph)
        + 0.0051 * np.cos(16 * bend - 2.54 * co + ph)
        + 0.0047 * rib(32 * t + 2 * si)
    )
    if leg:
        wrinkle += crease * (
            0.39 * bell((t - 0.247) / 0.19)
            + 0.747 * bell((t - 1.02) / 0.265)
            + 0.78 * bell((t - 1.59) / 0.18)
        )
        wrinkle += 0.0036 * bell((abs(si) - 0.115) / 0.097)
        wrinkle *= 1.0 - 0.71 * smooth(1.67, 1.74, t)
        wrinkle += 0.0013 * np.sin(4 * s + ph)
        t += 0.029 * si * bell((t - 1.83) / 0.31)
    else:
        wrinkle += crease * (0.21 + 0.82 * bell((t - 1.01) / 0.25) + 0.48 * bell((t - 1.69) / 0.21))
        wrinkle += 0.0038 * bell((abs(si) - 0.115) / 0.097) * bell((t - 0.41) / 0.55)
        wrinkle *= 0.47 + 0.53 * smooth(-0.17, 0.23, t)
        wrinkle *= 1.0 - 0.72 * smooth(1.78, 1.916, t)
        wrinkle += 0.00195 * bell((t - 1.89) / 0.017)
        t += 0.024 * si * bell((t - 1.952) / 0.24)
    if leg and not sitting:
        w *= 1.189
        d *= 1.147
        wrinkle *= 0.928
        wrinkle += 0.0057 * np.sin(34 * bend + ph) * bell((t - 0.82) / 0.196)
    if leg and sitting:
        wrinkle *= 0.714
        w *= 1.034
        d *= 1.021
    if not leg:
        w *= 1.031
        d *= 1.047
        wrinkle *= 0.974
    if not sitting and leg:
        w += 0.0024 * bell((t - 1.056) / 0.129)
        wrinkle += 0.006 * bell((t - 0.992 + 0.137 * si) / 0.057) - 0.004 * bell(
            (t - 1.069 + 0.148 * si) / 0.058
        )
        wrinkle += 0.0037 * rib(39 * t - 3.16 * si - 2 * co + ph) * bell((t - 1.528) / 0.196)
        wrinkle += 0.0036 * rib(21 * t + 7 * co) * bell((t - 1.77) / 0.089)
    if sitting and not leg:
        wrinkle += 0.0096 * bell((t - 1.072 + 0.144 * co) / 0.074) - 0.006 * bell(
            (t - 1.152 + 0.17 * co) / 0.048
        )
        wrinkle += 0.0051 * bell((t - 1.288 - 0.132 * co) / 0.056)
    # A lengthwise crease runs from the seat to the instep and breaks
    # over the moving knee. Bias the cuff towards the outside of the shoe.
    if leg:
        crease = si + 0.184 * np.sin(3.67 * t + 0.612 * ph)
        wrinkle += 0.0068 * bell(crease / 0.225) * co**2 + 0.0021 * np.sin(8 * s + 1.81 * t + ph)
        if not sitting:
            w *= 1.013 + 0.081 * bell((t - 1.62) / 0.28)
            wrinkle += 0.0041 * np.cos(7 * s + 0.85 * t + ph) * bell((t - 1.28) / 0.514)
    else:
        wrinkle += 0.0028 * np.sin(7 * s + 1.17 * t + ph) * bell((t - 0.448) / 0.529)
    x = (w + wrinkle) * si
    z = (d + wrinkle) * co
    shade = np.ones_like(t)
    if leg:
        shade -= 0.21 * smooth(1.686, 1.718, t)
        shade -= 0.22 * bell((t - 1.71) / 0.023)
    else:
        shade -= 0.22 * smooth(1.813, 1.878, t)
        shade -= 0.359 * bell((t - 0.042) / 0.286)
    shade *= 1 - 0.16 * bell(co / 0.076)
    q = grid(len(t0), k)
    tri = np.empty((2 * len(q), 4), "i")
    tri[::2, :3] = q[:, [0, 1, 2]]
    tri[1::2, :3] = q[:, [0, 2, 3]]
    tri[::2, 3] = 5
    tri[1::2, 3] = 3
    base = np.zeros((t.size, 12), "f")
    base[:, 3] = CLOTH
    base[:, 11] = 1
    base[:, 8:11] = (
        shade.reshape(-1, 1) * (slate * 0.927 if leg else shirt * 0.883) * (1 + 0.074 * sin(ph))
    )
    base[:, 7] = 0.22 + 0.75 * np.sin(t.ravel() * pi) ** 2
    return (
        t[:, :, None],
        x[:, :, None],
        z[:, :, None],
        smooth(0.806, 1.20, t[:, :, None]),
        base,
        tri,
    )


def limb(A, B, C, leg, lod, cut, sitting=False, idx=None):
    t, x, z, h, b, tri = flat_pattern(leg, lod, cut, sitting)
    if leg and not sitting:
        x = x * 1.089
        z = z * 1.057
    u = B - A
    v1 = C - B
    # Choose an axis in the anatomical plane, including nearly horizontal thighs.
    a0 = unit(u)
    a1 = unit(v1)
    tangent = unit(a0 + (a1 - a0) * h)
    side = unit([1, 0, 0] - tangent * tangent[:, :, :1])
    forward = np.empty_like(side)
    forward[:, :, 0] = tangent[:, :, 1] * side[:, :, 2] - tangent[:, :, 2] * side[:, :, 1]
    forward[:, :, 1] = tangent[:, :, 2] * side[:, :, 0] - tangent[:, :, 0] * side[:, :, 2]
    forward[:, :, 2] = tangent[:, :, 0] * side[:, :, 1] - tangent[:, :, 1] * side[:, :, 0]
    coords = A + t * u + (t - 1) * h * (v1 - u) + x * side + z * forward
    across = np.roll(coords, -1, 1) - np.roll(coords, 1, 1)
    along = np.empty_like(coords)
    along[1:-1] = coords[2:] - coords[:-2]
    along[0] = coords[1] - coords[0]
    along[-1] = coords[-1] - coords[-2]
    norm = unit(np.cross(along, across))
    m = Mesh()
    data = b.copy()
    data[:, :3] = coords.reshape(-1, 3)
    data[:, 4:7] = norm.reshape(-1, 3)
    m.v = [data]
    m.n = len(b)
    m.t = [tri]
    if idx is not None:
        m.slot = ("limb", leg, idx, lod, cut)
    return m


def draped(cut, lod, id, thighs, phase):
    # Project the leg capsules onto each horizontal section of the skirt.
    # The two sides of the hem follow the thighs independently, with loose fabric
    # bridging the centre. Normal correction uses the material gradient.
    src = smock(cut, True, lod)
    b, tr = src.done()
    b = b.copy()
    ids = np.flatnonzero(b[:, 1] < 0.16)
    p = b[ids, :3].copy()
    x, y, z = p.T

    def stretch(x, y, z):
        signed = smooth(-0.156, 0.156, x)
        loose = 0.0065 * np.sin(y * 32.0 + x * 13.0 + phase)
        v0 = 0.0
        for side, (hip, knee) in enumerate(thighs):
            u = ((hip[1] - y) / (hip[1] - knee[1])).clip(0.0, 1.0)
            thigh = hip[2] + u * (knee[2] - hip[2])
            center = hip[0] + u * (knee[0] - hip[0])
            r = 0.095 + 0.015 * u
            v0 += ((1.0 - signed) if side == 0 else signed) * (
                thigh + 0.11 - 0.111 + (0.019 + 0.025 * u) * bell((x - center) / 0.114)
            )
        front = smooth(-0.05, 0.084, z)
        offset = front * smooth(0.164, -0.084, y) * (0.027 + v0 + loose)
        return offset

    extra = stretch(x, y, z)
    dx = (stretch(x + 0.001, y, z) - extra) * 1000.0
    dy = (stretch(x, y + 0.001, z) - extra) * 1000.0
    b[ids, 2] += extra
    b[ids, 1] += smooth(-0.013, -0.295, y) * extra * 0.209
    b[ids, 0] += x * 0.017 * smooth(0.101, -0.213, y)
    N = b[ids, 4:7].copy()
    N[:, 0] -= N[:, 2] * dx
    N[:, 1] -= N[:, 2] * dy
    b[ids, 4:7] = unit(N)
    m = Mesh()
    m.slot = ("drape", id, lod, cut)
    m.v = [b]
    m.t = [tr]
    m.n = len(b)
    return m
