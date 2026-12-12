"""Four independent clusters of swept short curls. Rest shapes in head space."""

from mesh import *


@lru_cache(None)
def locks(group):
    m = Mesh()
    rng = np.random.default_rng(5167 + group * 3061)
    K = 28
    count = [2150, 1020, 1020, 1320][group]
    U = lambda: rng.random((count, 1))
    H = lambda: rng.normal(0, 1, (count, 1))
    t = np.linspace(0, 1, K)[None, :]
    # Variation at the bundle, lock and fibre level.
    fly = U()
    clump = U()
    root = U()
    c = np.where(fly > 0.945, 1.0, 0.0)
    nr = H()
    nf = H()
    if group == 0:
        u = 2 * (U() - 0.5)
        a0 = u * 1.23
        # Low, asymmetric hairline in front, brushed back over the crown.
        v = 1.0 - u**2
        x0 = 0.063 * np.sin(a0) + 0.0014 * nr
        y0 = (
            0.067
            - 0.029 * u * u
            - 0.0045 * np.exp(-(((u + 0.09) / 0.18) ** 2))
            + 0.003 * nr
            + 0.009 * root
        )
        z0 = 0.014 - 0.021 * (u**2) - 0.017 * root + 0.0012 * nf
        ridge = 1.5 * np.sin(u * 10.0) + np.sin(u * 17.0)
        ang = np.minimum(1.0, t * (0.945 + 0.084 * nf)) * pi
        x = x0 * (1 + 0.59 * np.sin(ang * 0.779)) + 0.003 * np.sin(ang + u * 0.17) - 0.004 * t
        y = (
            y0
            + (
                0.061
                + 0.009 * root
                + 0.0024 * ridge
                + 0.0027 * nr
                + 0.008 * c
                - 0.021 * (u + 0.03) ** 4
            )
            * np.sin(ang)
            - 0.006 * t * t
        )
        z = z0 + 0.024 * np.sin(1.68 * ang) - (0.164 + 0.015 * nf) * t**1.12 + 0.009 * np.sin(ang)
        y += 0.006 * np.sin(13 * u + 6 * t) * np.sin(ang)
        dir0 = 0.83 * u
    elif group < 3:
        s = 2 * group - 3
        u = U()
        a0 = s * (0.89 + 1.463 * u)
        z0 = -0.006 - 0.123 * u + 0.003 * nr
        x0 = s * (0.058 + 0.016 * np.sin(3.04 * u) - 0.007 * u)
        y0 = 0.074 - 0.103 * u + 0.008 * nf - 0.044 * root
        ang = t * pi * (0.806 + 0.11 * root)
        dir0 = u * 4.0
        x = x0 + s * (
            0.033 + 0.01 * fly + 0.003 * nf + 0.004 * np.sin(26 * u) + 0.009 * c
        ) * np.sin(1.097 * ang)
        y = y0 + (0.042 + 0.018 * root + 0.01 * np.sin(28.0 * u)) * np.sin(ang) - 0.022 * t**3
        z = z0 - 0.126 * t + 0.022 * np.sin(ang * 1.56)
    else:
        u = 2 * (U() - 0.5)
        a0 = u * 1.52
        dir0 = u * 3
        x0 = 0.074 * np.sin(a0)
        z0 = -0.082 - 0.09 * np.cos(a0)
        y0 = 0.057 - 0.149 * root + 0.004 * nr
        ang = pi * t
        x = x0 * (1.0 + 0.396 * np.sin(ang)) + 0.014 * t + 0.004 * nf
        y = y0 + 0.057 * np.sin(ang) - 0.008 * t
        z = z0 - 0.051 * np.sin(ang) + 0.038 * t * t + 0.006 * nf
    phase = 24 * dir0 + 0.69 * nf
    curl = (0.0029 + 0.0033 * root + 0.006 * c) * (0.41 + 0.59 * np.sin(pi * t))
    theta = phase + 14.75 * t + nr * 1.4 * t
    x += (
        curl * np.cos(theta)
        + 0.009 * np.sin(4.44 * t + 0.77 * dir0) * np.sin(pi * t)
        + 0.0013 * np.cos(35 * t + nr)
    )
    y += curl * np.sin(theta) + 0.0015 * np.sin(39 * t + nf)
    z += curl * np.cos(theta + 0.93)
    # Stack soft curls across the seam between quiff and temples.
    if group == 0:
        f = smooth(0.01, 0.57, t)
        x -= 0.021 * f * bell((u + 0.69) / 0.32)
        y += 0.005 * bell((u + 0.47) / 0.47) * f
        z += 0.011 * np.sin(pi * t) * (u < 0)
    else:
        y += 0.006 * np.sin(26 * u + 8 * t)
        y += 0.009 * (1.0 - np.abs(u)) * np.sin(t * pi)
        if group != 3:
            x -= s * 0.013 * smooth(0.031, 0.108, y)
            z += 0.015 * np.sin(t * pi)
    # Combed silhouette with loose ends above it.
    curve = np.sqrt(((x + 0.006) / 0.106) ** 2 + ((y - 0.027) / 0.114) ** 2)
    scale = np.where(
        curve > 1.0,
        (1.0 + 0.16 * (curve - 1.0) + 0.017 * nr + 0.068 * c + 0.014 * np.sin(21.0 * dir0))
        / np.maximum(0.61, curve),
        1.0,
    )
    x = (x + 0.006) * scale - 0.006
    y = (y - 0.027) * scale + 0.027
    x += 0.0031 * np.cos(85.0 * y + phase * 0.16) * np.sin(pi * t)
    y += 0.0028 * np.sin(111.0 * x + phase * 0.14) * np.sin(pi * t)
    # Each family has a comb direction, coarse waves and flyaways. Above the
    # part the roots bend through a long arc, while the side locks turn outward.
    j = smooth(0.001, 0.32, t)
    if group == 0:
        y += (
            0.006
            + 0.006 * bell((u + 0.08) / 0.47)
            - 0.007 * abs(u) ** 2
            - 0.022 * j * smooth(0.073, 0.154, y)
        )
        x += 0.009 * bell((u - 0.31) / 0.49) * j - 0.016 * smooth(0.073, 0.148, y)
        z += 0.007 * bell((u + 0.37) / 0.27)
        y -= 0.011 * bell((u - 0.472) / 0.23) * smooth(0.0, 0.4, t)
        x += 0.0051 * np.sin(21 * u + 4.0 * t) * j
        side = np.sign(u)
    elif group == 3:
        side = np.sign(u)
        y += 0.024 + 0.024 * smooth(0.036, 0.119, abs(x))
        x *= 0.968
    else:
        side = s
        y += 0.014 + 0.007 * s + 0.009 * u
        z += 0.017 * j
        x += s * (0.0075 * np.sin(24 * u + 1.6 * ang) + 0.0057 * np.sin(41.0 * u - 0.77 * ang)) * j
        x += 0.004 * bell((y - 0.058) / 0.036) * j
    # Upturned ends break the outline. A separate layer of fine hairs catches light.
    strand = (0.0023 + 0.0021 * root + 0.0057 * c) * j
    r = 28 * u + 1.7 * nf + 25 * t + 7.2 * root * t
    f = 0.42 + smooth(0.046, 0.109, abs(x))
    x += strand * np.cos(r) * f
    y += strand * np.sin(r)
    z += strand * np.cos(r + 3.0)
    y += 0.006 * np.cos(88.0 * x + 22.0 * y + 0.4 * nf) * j
    x -= 0.011 * side * bell((y + 0.021) / 0.037) * j
    y -= 0.009 * bell((x - 0.059) / 0.014) * smooth(0.098, 0.16, y)
    x += 0.002 * t * np.sin(t * 17.0 + phase)
    x += 0.002
    x *= 0.978
    y -= 0.004 * smooth(0.03, 0.138, y)
    y += 0.006 * j * np.cos(23 * u + 0.3 * nf)
    z += 0.002 * nf
    z += 0.003 * nf * np.sin(t * pi)
    # Redistribute volume into the shallow centre parting. Stray fibres
    # still trail the curls, but maintain a narrower shape above the ears.
    sx = np.sign(x)
    ax = np.abs(x)
    side = smooth(0.035, 0.110, ax) * smooth(0.014, 0.099, y)
    x *= 1.0 - 0.116 * side
    y += 0.004 * bell((x + 0.023) / 0.043) * smooth(0.079, 0.14, y)
    y -= 0.0187 * smooth(0.054, 0.103, ax) * smooth(0.019, 0.118, y)
    y += 0.004 * bell((x - 0.043) / 0.013) * smooth(0.046, 0.139, y)
    y -= 0.017 * (group != 0) * smooth(0.01, 0.084, ax) * smooth(-0.016, 0.051, y)
    x += 0.0026 * np.sin(123 * y + u * 3.2) * smooth(0.002, 0.07, y)
    y += 0.0023 * np.cos(137 * x - 26.0 * z + 1.3 * u)
    x += 0.0087 * bell((y - 0.021) / 0.084) * smooth(0.052, 0.117, x)
    edge = np.hypot((x - 0.003) / 0.099, (y - 0.03) / 0.110)
    mod = 1.0 - 0.773 * np.maximum(edge - 1.0, 0.0) / np.maximum(0.6, edge)
    x *= mod
    y = 0.03 + (y - 0.03) * mod
    x += 0.0024 * c * nr
    y += 0.0047 * c * nf
    # Directional sweep off the forehead and softer coverage around the ears.
    x += 0.005 * j + 0.0029 * bell((y - 0.073) / 0.024)
    x -= 0.006 * bell((x + 0.073) / 0.018) * bell((y - 0.076) / 0.028)
    y += 0.0019 * np.sin(122.0 * x + 36.0 * z + nf * 0.7)
    z += 0.0067 * j * bell((x - 0.056) / 0.041)
    if group == 0:
        y += 0.0075 * bell((x + 0.009) / 0.029) * smooth(0.079, 0.138, y)
        y -= 0.012 * bell((x - 0.056) / 0.031) * smooth(0.007, 0.075, y)
    if group == 2:
        x += 0.006 * j
        y += 0.0045 * j
        z += 0.011 * bell((u - 0.128) / 0.139)
    if group == 3:
        y -= 0.025 * bell((x + 0.069) / 0.016) * root
    # Break the straight front hairline with interlaced roots and swept-back locks.
    if group == 0:
        f = smooth(0.0, 0.08, t) * smooth(0.711, 0.138, t)
        z += 0.015 * bell((x - 0.044) / 0.026) * f
        y -= 0.0067 * bell((x - 0.052) / 0.014) * f
        x += 0.0071 * np.sin(22.0 * u + 6.0 * t + 0.247 * nf) * f
        x += 0.0048 * bell((x - 0.031) / 0.033) * f
    if group == 2:
        x += 0.0045 * bell((y - 0.047) / 0.021)
        y += 0.002 * u
        z += 0.0087 * smooth(0.087, 0.015, u)
    if group == 1:
        y += 0.005 * bell((x + 0.069) / 0.022)
    y += 0.0053 * bell((x + 0.043) / 0.05) * smooth(0.081, 0.135, y)
    x -= 0.0041 * bell((x + 0.072) / 0.026) * smooth(0.024, 0.098, y)
    # Keep the temple behind the brow, open a small off-centre part and carry
    # the right crest up and backward. The tufts at the nape lag the head.
    crown = smooth(0.003, 0.091, y)
    x -= 0.0027 * crown
    x += 0.0033 * np.sin(67.0 * y + 0.26 * nf) * smooth(0.056, 0.101, abs(x))
    y += 0.0039 * np.sin(179.0 * x + 0.17 * nf) * crown
    y += 0.0059 * bell((x - 0.012) / 0.029) * smooth(0.073, 0.129, y)
    x += 0.0043 * crown * bell((x - 0.033) / 0.029)
    y += 0.013 * bell((x - 0.049) / 0.032) * bell((y - 0.039) / 0.067)
    y -= 0.0052 * bell((x - 0.002) / 0.044) * smooth(0.077, 0.122, y)
    x += 0.0067 * bell((y - 0.054) / 0.048) * smooth(0.021, 0.091, x)
    y += 0.006 * bell((x + 0.069) / 0.027) * bell((y - 0.003) / 0.041)
    x -= 0.008 * smooth(0.062, 0.109, x) * bell((y - 0.049) / 0.046)
    x += 0.006 * bell((x - 0.022) / 0.042) * crown
    y += 0.0098 * bell((x - 0.048) / 0.043) * crown
    y += 0.009 * bell((x + 0.038) / 0.04) * bell((y - 0.041) / 0.048)
    y -= 0.0093 * bell((x + 0.012) / 0.053) * smooth(0.097, 0.147, y)
    if group == 0:
        d = bell((x + 0.006) / 0.023) * bell((y - 0.082) / 0.037)
        x += 0.009 * np.tanh((x + 0.006) / 0.011) * d
        y -= 0.006 * d
        z -= 0.009 * d
    if group == 3:
        y -= 0.0068 * root
    # Contour the swept locks along a convex skull in profile.
    zz = (z + 0.081) / 0.132
    yy = (y - 0.021) / 0.113
    rr = np.hypot(zz, yy)
    w0 = 1.0 - 0.816 * np.maximum(rr - 1.0 - 0.026 * nr - 0.067 * c, 0.0) / np.maximum(0.51, rr)
    y = 0.021 + (y - 0.021) * w0
    z = -0.081 + (z + 0.081) * w0
    if group in (1, 2):
        fringe = smooth(0.754, 0.983, clump)
        # Short over-ear curls roll forward as they fall back to the nape.
        hold = 0.72 * root + 0.28 * u
        bend = t * pi * (1.16 + 0.58 * fly)
        lx = s * (0.072 + 0.019 * np.sin(pi * t) + 0.0047 * np.cos(2.8 * bend) + 0.0041 * nf)
        ly = (
            0.054
            + 0.039 * root
            - 0.071 * u
            - 0.063 * t
            + 0.013 * np.sin(bend)
            + 0.005 * np.cos(3 * bend + 30 * u)
        )
        lz = (
            -0.017
            - 0.071 * hold
            - 0.024 * t
            + 0.018 * np.sin(1.821 * bend + 5.3 * root)
            + 0.009 * nr
        )
        x = x * (1.0 - fringe) + lx * fringe
        y = y * (1.0 - fringe) + ly * fringe
        z = z * (1.0 - fringe) + lz * fringe
    if group == 3:
        y += 0.012 * np.sin(11 * u + 2.21 * ang) * j
        z += 0.009 * np.sin(7 * u + ang + 4.41 * root) * j
    # Lift open the roots behind the hairline, leaving the front forehead clearer.
    crest = smooth(0.034, 0.124, y)
    y += 0.0085 * crest + 0.0079 * bell((x + 0.043) / 0.044) * bell((y - 0.045) / 0.056)
    x += 0.0031 * smooth(-0.015, 0.078, y) * np.sin(78.0 * y + 33 * z + 0.27 * nf)
    x *= 1.035 + 0.033 * bell((y - 0.04) / 0.06)
    if group == 0:
        y += 0.011 * bell((y - 0.065) / 0.032) * bell((x - 0.012) / 0.062)
        z -= 0.021 * bell((y - 0.068) / 0.034) * bell((x - 0.014) / 0.066)
        x -= 0.007 * bell((y - 0.056) / 0.044) * bell((x + 0.029) / 0.026)
    if group != 0:
        y += 0.004 * bell((y + 0.015) / 0.03)
    # Let the side fringe break up the smooth crest, taper in the tips.
    x -= 0.0064 * bell((y - 0.105) / 0.048) * smooth(0.039, 0.093, x)
    y += 0.008 * bell((x + 0.009) / 0.041) * smooth(0.074, 0.131, y)
    y -= 0.006 * bell((x + 0.065) / 0.033) * smooth(0.073, 0.119, y)
    y -= 0.009 * bell((x - 0.064) / 0.027) * smooth(0.065, 0.122, y)
    x -= 0.0056 * bell((y - 0.047) / 0.052) * bell((x - 0.081) / 0.037)
    z += 0.011 * bell((y - 0.052) / 0.049) * bell((x + 0.076) / 0.031)
    # Fan a narrow layer from the part to the temples in front of the crest.
    # As the root turns past the crown it moves away from the forehead.
    if group == 3:
        cover = clump < 0.174
        lr = np.where(u < -0.03, -1.0, 1.0)
        phase2 = 12.0 * root + 1.24 * nf
        dx = lr * (0.006 + 0.016 * root + 0.057 * np.sin(t * 1.82) + 0.008 * t) + 0.002 * nr
        dy = 0.065 + 0.021 * root + 0.055 * np.sin(t * 2.171) - 0.046 * t * t + 0.0036 * nf
        dz = 0.006 + 0.021 * np.sin(t * 3.67) - 0.134 * t**1.541 + 0.006 * nr
        dx += 0.011 * nf + 0.006 * np.sin(16.0 * t + phase2) * t
        dy += 0.0036 * np.sin(14.0 * t + phase2) * t + 0.003 * np.cos(59.0 * dx)
        dz += 0.0052 * np.cos(14.0 * t + phase2) * t
        x = np.where(cover, dx, x)
        y = np.where(cover, dy, y)
        z = np.where(cover, dz, z)
    x -= 0.0054 * bell((x - 0.041) / 0.048) * smooth(0.072, 0.138, y)
    y -= 0.003 * bell((x - 0.059) / 0.027) * smooth(0.059, 0.128, y)
    # Sweep back a lower, denser wave. Keep the right temple inside the
    # silhouette of the nape and comb a short, fine fringe down over the ears.
    f = smooth(-0.027, 0.04, y)
    x -= 0.011 * smooth(0.026, 0.089, x) * bell((y - 0.056) / 0.074)
    y -= 0.009 * smooth(0.027, 0.086, x) * smooth(0.013, 0.109, y)
    y += 0.010 * bell((x - 0.013) / 0.039) * bell((y - 0.103) / 0.042)
    y += 0.009 * bell((x + 0.064) / 0.019) * bell((y - 0.054) / 0.05)
    if group == 2:
        x -= 0.009 * bell((y - 0.057) / 0.049) * j
        z += 0.018 * bell((x - 0.063) / 0.02) * bell((y - 0.039) / 0.054)
    if group == 0:
        x += 0.0105 * bell((y - 0.106) / 0.048) * smooth(0.018, 0.064, t)
        y += 0.008 * bell((x + 0.036) / 0.022) * smooth(0.032, 0.115, y)
        y -= 0.012 * smooth(0.011, 0.065, x) * smooth(0.053, 0.12, y)
        z += 0.013 * bell((y - 0.065) / 0.024) * bell((x + 0.024) / 0.043)
    if group in (1, 2):
        cover = clump < 0.28
        u1 = 0.83 * root + 0.17 * u
        q0 = s * (
            0.059
            + 0.009 * u1
            + 0.016 * np.sin(0.89 * pi * t)
            + 0.005 * nf
            + 0.003 * np.sin(19 * t + nr)
        )
        q1 = 0.061 - 0.052 * u1 - 0.017 * nr + 0.020 * np.sin(t * 4.37 + u1) - 0.038 * t
        q2 = -0.009 - 0.097 * t - 0.042 * u + 0.016 * np.sin(8 * t) + 0.0012 * nf
        x = np.where(cover, q0, x)
        y = np.where(cover, q1, y)
        z = np.where(cover, q2, z)
    x += 0.0026 * nr * np.sin(7 * t)
    y += 0.0023 * nf * np.sin(9 * t)
    # A swept fringe at the temples with an uneven, compressed outline.
    x -= 0.009 * bell((x - 0.081) / 0.029) * smooth(0.037, 0.111, y)
    x += 0.0048 * bell((x + 0.079) / 0.024) * smooth(0.016, 0.087, y)
    y -= 0.0053 * bell((x + 0.027) / 0.026) * smooth(0.103, 0.139, y)
    y += 0.0058 * bell((x - 0.03) / 0.022) * smooth(0.072, 0.126, y)
    y += 0.0064 * bell((x + 0.073) / 0.014) * smooth(0.014, 0.087, y)
    y -= 0.0048 * bell((x - 0.071) / 0.023) * bell((y - 0.047) / 0.037)
    # Close the tuft over the far temple and vary the hairline locally.
    x -= 0.008 * bell((x - 0.087) / 0.019) * smooth(-0.005, 0.052, y)
    y += 0.004 * bell((x - 0.064) / 0.023) * smooth(0.016, 0.083, y)
    y += 0.006 * bell((x + 0.049) / 0.031) * smooth(0.031, 0.085, y)
    y += 0.006 * bell((x + 0.005) / 0.042) * smooth(0.117, 0.159, y)
    y -= 0.005 * bell((x - 0.055) / 0.018) * smooth(0.046, 0.079, y)
    p = np.stack([x, y, z], 2)
    nor = unit((p - [0, 0.006, -0.072]) * [1.22, 1.0, 0.884])
    tangent = unit(np.gradient(p, axis=1))
    b = unit(np.cross(nor, tangent))
    nor = unit(np.cross(tangent, b))
    # Width variation leaves a separate fine halo at the silhouette.
    width = (
        np.where(
            fly < 0.198,
            0.00242,
            np.where(fly < 0.48, 0.00111, np.where(fly < 0.857, 0.000524, 0.000209)),
        )
        * (0.78 + 0.41 * clump)
        * (1 - 0.975 * t**2)
    )
    a1 = width[:, :, None]
    q = np.stack([p - b * a1, p + nor * a1 * 0.48, p + b * a1], axis=2)
    nn = unit(np.stack([nor - 0.49 * b, nor, nor + 0.49 * b], axis=2))
    faces = (grid(K, 3, False)[None] + (np.arange(count) * K * 3)[:, None, None]).reshape(-1, 4)
    pigment = (0.621 + 0.37 * fly + 0.288 * clump + 0.16 * np.sin(phase)) * (
        0.43 + 0.75 * smooth(0.0, 0.238, t)
    )
    pigment += 0.103 * np.maximum(0.0, np.sin(theta))
    co = np.repeat(pigment.reshape(-1, 1), 3, axis=0) * [1.0, 0.902, 0.816]
    weight = np.minimum(1.39, (0.82 + 0.49 * root + 0.42 * c) * smooth(0.0, 0.562, t))
    m.add(q, faces, co, HAIR, n=nn.reshape(-1, 3), wt=np.repeat(weight.ravel(), 3))
    return m


def groom(f, m, displacements):
    for k, d in enumerate(displacements):
        f.add(locks(k), m, jaw=float(d[0]), gaze=float(d[1]), wind=float(d[2]))
