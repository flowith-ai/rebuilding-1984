"""Swept rib-knit fabric on torso and twin hem sections on moving thighs."""

from mesh import *

snow = (0.942, 0.936, 0.949)
scarlet = (0.81, 0.192, 0.075)


@lru_cache(None)
def kit():
    b = Mesh()
    # A single skin from the rib cage up to the jaw. Collar and paired tendons
    # modify the surface itself to keep the specular highlight continuous.
    K = 128
    profile = a(
        [
            [1.182, 0.157, 0.139, 0.012],
            [1.23, 0.165, 0.105, 0.009],
            [1.267, 0.168, 0.098, 0.002],
            [1.299, 0.177, 0.094, 0.0],
            [1.333, 0.172, 0.082, -0.002],
            [1.351, 0.158, 0.071, -0.003],
            [1.363, 0.119, 0.064, -0.002],
            [1.377, 0.075, 0.057, 0.0],
            [1.402, 0.055, 0.056, 0.007],
            [1.46, 0.051, 0.059, 0.009],
            [1.501, 0.057, 0.068, 0.012],
        ]
    )

    def samples(y):
        return PchipInterpolator(profile[:, 0], profile[:, 1:], axis=0)(y).transpose(2, 0, 1)

    ang, y = np.meshgrid(np.arange(K) * 2 * pi / K, np.linspace(1.214, 1.501, 87))
    s = np.sin(ang)
    c = np.cos(ang)
    r, d, off = samples(y)
    x = r * s
    u = abs(x)
    z = d * c + off
    chest = np.maximum(c, 0)
    t = y - 1.303 - 0.324 * u - 0.005 * np.sin(61 * u + 0.22) + 0.036 * x
    clav = (0.0057 * bell(t / 0.0095) - 0.0047 * bell((t + 0.018) / 0.016)) * bell(
        (u - 0.071) / 0.06
    )
    v0 = u - 0.013 - 0.329 * (y - 1.33)
    z += chest * (
        0.003 * bell((x - 0.043) / 0.032) * bell((y - 1.31) / 0.047)
        + clav
        - 0.012 * bell(x / 0.021) * bell((y - 1.332) / 0.039)
        + 0.0096 * bell(v0 / 0.009) * bell((y - 1.389) / 0.082)
    )
    z += chest * (
        0.0031 * bell((y - 1.396) / 0.005) * bell(u / 0.014)
        - 0.007 * bell((u - 0.123) / 0.019) * bell((y - 1.314) / 0.048)
    )
    z -= 0.024 * chest * smooth(1.258, 1.211, y)
    x *= 1.0 - 0.096 * smooth(1.292, 1.214, y)
    b.add(np.stack([x, y, z], 2), grid(len(y), K), (0.746, 0.438, 0.331), SKIN)
    # Sewn neckline. The four fabric tips share a bridge over each shoulder.
    K = 172
    rows = 85
    ang, t = np.meshgrid(np.arange(K) * 2 * pi / K, np.linspace(0, 1, rows))
    s = np.sin(ang)
    c = np.cos(ang)
    u = abs(s)
    front = a(
        [
            [0, 1.223],
            [0.19, 1.228],
            [0.371, 1.238],
            [0.519, 1.277],
            [0.603, 1.325],
            [0.671, 1.366],
            [0.734, 1.367],
            [0.799, 1.321],
            [0.863, 1.262],
            [0.932, 1.211],
            [1.0, 1.188],
        ]
    )
    neckline = PchipInterpolator(*front.T)(u)
    neckline += 0.052 * bell(u / 0.48) * (c < 0)
    neckline -= 0.011 * bell(u / 0.526)
    y = 0.894 + t * (neckline - 0.894)
    prof = a(
        [
            [0.89, 0.154, 0.111, 0.0],
            [0.938, 0.145, 0.107, -0.001],
            [1.017, 0.131, 0.093, 0.002],
            [1.069, 0.135, 0.097, 0.001],
            [1.102, 0.143, 0.105, 0.009],
            [1.155, 0.163, 0.132, 0.012],
            [1.19, 0.166, 0.125, 0.015],
            [1.222, 0.163, 0.116, 0.011],
            [1.29, 0.172, 0.102, 0.0],
            [1.344, 0.171, 0.078, -0.002],
            [1.369, 0.171, 0.025, -0.003],
        ]
    )
    r, d, off = PchipInterpolator(prof[:, 0], prof[:, 1:], axis=0)(y).transpose(2, 0, 1)
    x = r * s
    z = d * c + off
    z += 0.024 * bell((abs(x) - 0.068) / 0.056) * bell((y - 1.179) / 0.054) * np.maximum(c, 0)
    z -= 0.012 * bell(x / 0.034) * bell((y - 1.284) / 0.089) * np.maximum(c, 0)
    z += 0.011 * np.minimum(0.0, c) * bell((y - 1.244) / 0.11)
    folds = (
        0.0033 * np.sin(15 * ang + 13 * y + np.sin(31.0 * y))
        + 0.0032 * np.cos(27 * ang + 1.99 * np.sin(5 * ang + 10 * y))
    ) * bell((y - 0.936) / 0.088)
    folds += (
        0.0028 * np.sin(91 * y + 4.32 * np.sin(ang * 4) + 13 * s) ** 7 * bell((y - 1.024) / 0.096)
    )
    folds += (
        0.0023
        * np.cos(113 * y - 10 * np.abs(s) + 4 * np.sin(ang * 3)) ** 9
        * bell((y - 1.087) / 0.083)
    )
    folds += (
        0.0018
        * np.cos(11.0 * ang + 12.0 * y + 3.6 * np.sin(2.3 * y + 4.0 * ang))
        * bell((y - 1.054) / 0.106)
    )
    folds += (
        0.0037
        * np.sin(56 * y + 4 * ang + 11 * s) ** 5
        * bell((y - 1.153) / 0.091)
        * bell(u / 0.629)
    )
    folds += (
        0.0026
        * np.sin(101 * y + 15 * u + 7 * s)
        * bell((y - 1.28) / 0.067)
        * bell((u - 0.722) / 0.123)
    )
    p = np.stack([x + s * folds, y, z + c * folds], 2)
    b.add(
        p,
        grid(rows, K),
        snow,
        PRINT,
        wt=(bell((y - 0.968) / 0.081) * (0.4 + 0.6 * np.cos(ang * 11 + y * 32))).ravel(),
    )
    rim = np.vstack([p[-1], p[-1, 0]])
    b.cord(rim, 0.0033, snow, WHITE, 9)
    b.cord(np.vstack([p[-2], p[-2, 0]]), 0.0023, a(snow) * 0.944, WHITE, 8)
    for side in [-1, 1]:
        x = np.linspace(0.104, 0.134, 11)
        z = np.linspace(-0.044, 0.048, 19)
        x, z = np.meshgrid(x, z)
        y = 1.368 - 0.011 * ((x - 0.118) / 0.019) ** 2 - 0.018 * ((z - 0.002) / 0.049) ** 2
        b.add(np.stack([x * side, y, z], 2), grid(19, 11, False), snow, WHITE)
        b.cord(np.stack([x[:, 0] * side, y[:, 0], z[:, 0]], 1), 0.0027, snow, WHITE, 8)
    # Components on the belt
    player = T(0.091, 0.925, 0.122) @ Y(0.278) @ Z(0.131)
    b.box((0, 0, 0), (0.068, 0.112, 0.036), ink, RUBBER, player)
    b.box((0, 0.005, 0.021), (0.067, 0.105, 0.012), snow, WHITE, player)
    b.box((0, 0.029, 0.028), (0.053, 0.037, 0.002), (0.204, 0.216, 0.27), RUBBER, player)
    b.box((-0.016, 0.053, 0.011), (0.013, 0.011, 0.015), silver, METAL, player)
    b.pipe((0.011, 0.05, 0.002), (0.011, 0.071, 0.002), 0.0041, ink, RUBBER, m=player)
    for i in range(8):
        b.box(
            (-0.021 + 0.006 * i, -0.028, 0.027),
            (0.002, 0.02, 0.001),
            (0.453, 0.451, 0.445),
            METAL,
            player,
        )
    return b


def pants(b, H, legs, n):
    m = Mesh()
    m.slot = "shorts"
    # Each surface starts with half of the same elliptical waist seam and opens
    # to an oblique cuff attached to a thigh. Blend in world space, including twist.
    k = 64
    rows = 33
    o = np.linspace(0, 1, k + 1)
    t = np.linspace(0, 1, rows)
    a1, t = np.meshgrid(o, t)
    angle = a1 * 2 * pi - pi
    outer = smooth(0.03, 0.97, a1)
    for side, (hip, knee) in zip([-1, 1], legs):
        ang = pi * a1
        rb = H[:3, 0]
        front = H[:3, 2]
        d = unit(knee - hip)
        axis = unit(rb - d * (d @ rb))
        ahead = unit(np.cross(d, axis))
        # Top and compression band, gathered fabric at the waistband
        y = 0.942 - 0.26 * t
        wrinkle = 0.0024 * np.cos(54 * ang + 2 * np.sin(t * 8 + ang))
        X = side * (0.146 + 0.031 * smooth(0.0, 0.58, t) + wrinkle) * np.sin(ang)
        Z = (0.116 + 0.031 * smooth(0.0, 0.62, t) + wrinkle) * np.cos(ang)
        if n >= 943:
            Z *= 1.0 + 0.077 * smooth(0.04, 0.55, t)
            X *= 1.0 + 0.039 * smooth(0.06, 0.58, t)
        A = xf(b, np.stack([X, y, Z], 2))
        W = xf(H, np.stack([X, y - 0.847, Z], 2))
        W = 0.37 * W + 0.63 * A
        mix0 = smooth(0.1, 0.749, t)[:, :, None]
        A = A * (1 - mix0) + W * mix0
        # last 12% of the short leg rolls back on itself
        h = 0.153 + 0.014 * np.maximum(0.0, np.sin(angle)) + 0.01 * np.cos(2 * angle) + 0.007 * side
        if n < 576:
            front = max(0.0, float(d[2]))
            h -= 0.033 + 0.026 * bell(angle / 1.11) + 0.021 * front + 0.005 * side
            h += 0.0041 * np.cos(3.0 * angle - 0.45 * n + side)
        h = h - 0.244 * (1 - t)
        U = (0.093 + 0.007 * t) * np.cos(angle)
        V = (0.117 + 0.004 * t) * (-np.sin(angle))
        if n >= 943:
            U *= 1.041
            V *= 1.079
            h += 0.018 * float(smooth(1077.0, 1084.0, n))
        Y = hip + d * h[:, :, None] + side * axis * U[:, :, None] + ahead * V[:, :, None]
        # Settle the cloth in the follow-through instead of ridging along the outer leg.
        relax = float(smooth(1078.0, 1086.0, n))
        Y += relax * (b[:3, 1] * 0.002 - ahead * 0.009)
        mix1 = smooth(0.117, 0.96, t)[:, :, None]
        # Keep a shared centre seam along the rise.
        mix1 *= smooth(0.0, 0.17, np.minimum(a1, 1 - a1) + 0.32 * smooth(0.45, 0.96, t))[:, :, None]
        f = (
            0.00398 * np.sin(11 * angle - 4 * t + side * 1.3)
            + 0.0029 * np.sin(14 * angle + 2.3 * np.cos(4 * angle + 0.16 * n) + 8 * t)
            + 0.0032 * np.cos(4 * angle + 11 * t + 2.9 * np.sin(angle * 2) - 0.17 * n) ** 5
        )
        f *= smooth(0.0, 0.158, t) * smooth(0.0, 0.15, np.minimum(a1, 1 - a1))
        if n >= 943:
            f *= 0.595
        f += 0.0028 * np.exp(-np.square((t - 0.958) / 0.024))
        p = (
            A * (1 - mix1)
            + Y * mix1
            + f[:, :, None]
            * (side * axis * np.cos(angle)[:, :, None] - ahead * np.sin(angle)[:, :, None])
        )
        if n >= 943:
            # Bias-cut running shorts, flat side seam with a lifted outer edge.
            lift = bell(angle / 0.931) * (0.018 + 0.009 * side) + 0.008 * np.cos(angle)
            p += lift[:, :, None] * (-d) * smooth(0.56, 0.98, t)[:, :, None]
            p += (
                0.0044
                * bell((t - 0.854 + 0.103 * np.cos(angle)) / 0.071)[:, :, None]
                * ahead
                * np.sin(angle)[:, :, None]
            )
            p += (
                0.0015
                * np.sin(12 * angle - 7 * t + 0.03 * n)[:, :, None]
                * smooth(0.06, 0.62, t)[:, :, None]
                * side
                * axis
            )
        m.add(p, grid(rows, k + 1, False), a(scarlet) * [1.039, 1.085, 0.766], RED)
        m.cord(p[-1], 0.00251, a(scarlet) * 0.86, RED, 7)
        m.cord(p[4:, k // 2], 0.00285, a(scarlet) * 1.016, RED, 7)
    m.lathe(
        [(0.896, 0.148, 0.11), (0.91, 0.157, 0.12), (0.932, 0.154, 0.119), (0.941, 0.147, 0.111)],
        (0.76, 0.152, 0.076),
        RED,
        76,
        b,
        f=0.022,
        steps=9,
    )
    for s in [-1, 1]:
        m.cord(
            [
                (s * 0.003, 0.932, 0.118),
                (0.011 * s, 0.91, 0.125),
                (0.006 * s, 0.879, 0.132),
                (s * 0.024, 0.838, 0.149),
            ],
            0.00168,
            (0.82, 0.75, 0.681),
            WHITE,
            8,
            15,
            m=b,
        )
    return m
