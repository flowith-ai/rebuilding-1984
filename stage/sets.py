from mesh import *


@lru_cache(None)
def glass():
    b = Mesh()
    x, y = np.meshgrid(np.linspace(-0.5, 0.5, 38), np.linspace(-0.5, 0.5, 29))
    z = 0.038 * (1.0 - 2.0 * x * x - 2.0 * y * y)
    b.add(np.stack([x, y, z], 2), grid(29, 38, False), silver, MONITOR)
    return b


@lru_cache(None)
def tunnel():
    b = Mesh()
    o = v(0, 1.064, 0)
    # Nested sections, seams and expansion rings along the tube
    for i in range(12):
        z = 3.3 - i * 2.58
        b.lathe(
            [
                (-2.58, 1.36),
                (-2.55, 1.36),
                (-2.51, 1.377),
                (-0.067, 1.377),
                (-0.03, 1.36),
                (0.001, 1.36),
            ],
            (0.49, 0.553, 0.618),
            WALL,
            88,
            T(*(o + [0, 0, z])) @ X(pi / 2),
        )
        for r, h, c, j in [(1.354, 0.014, iron, 0.0), (1.352, 0.008, silver, -0.064)]:
            b.ring((0, 1.064, z + j), r, h, c, METAL, 82)
        for a0 in np.arange(24) * pi / 12 + 0.081:
            x = 1.358 * sin(a0)
            y = 1.064 + 1.358 * cos(a0)
            b.orb((x, y, z + 0.015), (0.011, 0.011, 0.009), iron, METAL, 7, 5)
        b.box((0, -0.061, z - 1.29), (1.72, 0.111, 2.574), ink, TILES)
        for jj in range(22):
            zz = z - 2.58 * jj / 22
            b.box((0, -0.009, zz), (1.598, 0.017, 0.077), (0.215, 0.232, 0.252), TILES)
            for s in [-1, 1]:
                b.box((0.599 * s, -0.002, zz), (0.115, 0.012, 0.087), iron, METAL)
        for x in [-0.811, -0.788, -0.491, 0.0, 0.491, 0.788, 0.811]:
            b.box((x, -0.017, z - 1.29), (0.024, 0.035, 2.567), iron, METAL)
        for t in [1.94, 2.8, -1.06, -1.071]:
            x = 1.354 * cos(t)
            y = 1.064 + 1.354 * sin(t)
            b.pipe((x, y, z - 2.58), (x, y, z), 0.009, iron, METAL, 8)
        for k in range(-4, 5):
            x = k * 0.135
            for j in range(11):
                zz = z - 0.23455 * j
                b.box((x, 0.0002, zz), (0.119, 0.004, 0.198), (0.19, 0.209, 0.224), TILES)
                if i < 3:
                    for t in (-1, 1):
                        b.box((x + 0.036 * t, 0.0021, zz), (0.005, 0.007, 0.149), iron, METAL)
                    b.box((x, 0.003, zz + 0.08), (0.073, 0.006, 0.017), silver, METAL)
                    b.orb((x, 0.0028, zz - 0.071), (0.009, 0.005, 0.009), silver, METAL, 7, 4)
        for j in range(5):
            t = 2.81 + j * 0.022
            b.pipe(
                (1.347 * cos(t), 1.064 + 1.347 * sin(t), z - 2.57),
                (1.347 * cos(t), 1.064 + 1.347 * sin(t), z),
                0.008,
                iron,
                STEEL,
                8,
            )
    b.box((0, 1.2, -15.25), (4, 3, 0.1), (0.013, 0.02, 0.03), STEEL)
    return b


@lru_cache(None)
def monitor_body():
    m = Mesh()
    m.box((0, 0, -0.143), (0.356, 0.273, 0.26), ink, STEEL)
    m.box((0, 0, -0.049), (0.341, 0.263, 0.095), (0.147, 0.164, 0.19), RUBBER)
    m.box((0, 0, -0.009), (0.262, 0.213, 0.023), ink, RUBBER)
    for i in range(8):
        m.box((0.143, 0.079 - i * 0.014, 0.004), (0.02, 0.005, 0.004), iron, METAL)
    for y in [-0.051, -0.085]:
        m.pipe((0.143, y, 0), (0.143, y, 0.014), 0.012, silver, METAL)
    m.pipe((-0.137, 0.0, -0.209), (-0.361, 0.006, -0.252), 0.038, iron, METAL)
    m.cord(
        [
            (0, -0.136, -0.164),
            (-0.054, -0.272, -0.121),
            (-0.156, -0.358, -0.23),
            (-0.276, -0.339, -0.48),
        ],
        0.009,
        ink,
        RUBBER,
        7,
        14,
    )
    return m


def passage(f, n):
    f.add(tunnel(), cast=False)
    for i in range(0, 8):
        if n < 183:
            m = (
                T(-0.933, 1.197, -1.974 - 2.779 * i + (n - 105) * 0.032)
                @ Y(0.129)
                @ Z(0.016)
                @ S(0.884)
            )
        else:
            m = T(-1.05, 1.045, -1.862 - 3.44 * i) @ Y(0.311) @ Z(0.04) @ S(0.738)
        if i == -1 and n > 183:
            continue
        if i == -1:
            m = T(-0.012, 0.092, 0.023) @ m @ S(0.942)
        f.add(monitor_body(), m, cast=False)
        f.add(glass(), m @ T(-0.009, 0, 0.007) @ S(0.24, 0.185, 0.226), cast=False)


@lru_cache(None)
def fan():
    b = Mesh()
    for r, w, c in [
        (0.91, 0.087, iron),
        (0.814, 0.028, silver),
        (0.641, 0.033, iron),
        (0.398, 0.021, silver),
        (0.175, 0.028, ink),
    ]:
        b.ring((0, 0, 0), r, w, c, METAL, 54)
    b.pipe((0, 0, -0.116), (0, 0, 0.017), 0.141, iron, METAL, 27)
    for k in range(9):
        M = Z(pi * k / 4.5)
        b.box((0.406, 0.016, -0.071), (0.571, 0.135, 0.026), ink, STEEL, M @ X(0.38))
        b.box((0.456, 0.0, 0.001), (0.881, 0.025, 0.056), iron, METAL, M)
    return b


@lru_cache(None)
def theatre(front=True):
    b = Mesh()
    b.box((0, -0.14, -3), (34, 0.272, 51), (0.19, 0.219, 0.25), TILES)
    for j in range(24):
        b.box((0, -0.0068, j * 1.18 - 18), (2.09, 0.014, 1.173), (0.354, 0.376, 0.395), TILES)
    for s in (-1, 1):
        b.box((s * 1.052, 0.012, -4.0), (0.033, 0.025, 27), iron, METAL)
        b.box((s * 9.421, 5.7, -5.1), (0.13, 11.4, 33), (0.255, 0.289, 0.342), CONCRETE)
        for j in range(11):
            z = 7.0 - 2.47 * j
            b.box((9.21 * s, 4.52, z), (0.42, 9.04, 0.68), iron, CONCRETE)
            b.box((9.13 * s, 4.52, z + 0.348), (0.49, 9.04, 0.095), ink, STEEL)
            if j % 2:
                b.pipe((8.946 * s, 0.02, z + 0.51), (8.946 * s, 10.0, z + 0.51), 0.069, iron, METAL)
                b.pipe((8.82 * s, 0.02, z + 0.61), (8.82 * s, 10.0, z + 0.61), 0.042, ink, STEEL)
        for j in range(5 if front else 0):
            b.pipe(
                (s * (1.35 + j * 0.162), 7.4, -23.0),
                (s * (1.35 + j * 0.162), 7.4, 7.0),
                0.07,
                iron,
                STEEL,
            )
    b.box((0, 10.1, -3), (21, 0.21, 38), ink, STEEL)
    if front:
        for s in (-1, 1):
            b.box((5.68 * s, 5.4, -8.91), (8.85, 10.8, 1.23), (0.219, 0.225, 0.249), CONCRETE)
            b.box((1.463 * s, 4.47, -8.15), (0.46, 8.94, 0.336), (0.145, 0.157, 0.188), STEEL)
            b.box((1.226 * s, 4.31, -8.04), (0.064, 8.62, 0.137), iron, METAL)
            for y in [0.162, 0.25, 5.56, 7.07]:
                b.box((5.614 * s, y, -8.262), (8.43, 0.051, 0.037), ink, STEEL)
            for i in range(3):
                b.pipe(
                    ((1.62 + i * 0.093) * s, 0, -8.03),
                    ((1.62 + i * 0.093) * s, 9, -8.03),
                    0.028,
                    iron,
                    STEEL,
                )
            for x, y, r in [(2.59, 6.03, 1.23), (3.22, 4.49, 0.759)]:
                if s < 0:
                    x += 0.599
                    y -= 0.15
                b.merge(fan(), T(x * s, y, -8.05) @ S(r))
            b.box((s * 1.602, 4.1, -16.1), (0.272, 8.2, 14.1), (0.283, 0.318, 0.397), WALL)
            for j in range(5):
                z = -10.0 - j * 2.49
                b.box((s * 1.361, 3.0, z), (0.208, 6.0, 0.22), iron, STEEL)
                b.pipe((s * 1.29, 0.0, z + 0.18), (s * 1.29, 5.8, z + 0.18), 0.049, ink, RUBBER)
        for i in range(9):
            z = -8.66 - 2.54 * i
            b.pipe((0, 7.624, z), (0, 7.6, z), 0.035, iron, STEEL)
            b.lathe(
                [(7.274, 0.291), (7.327, 0.319), (7.522, 0.129), (7.579, 0.055)],
                ink,
                METAL,
                24,
                T(0, 0, z),
            )
            b.orb((0, 7.255, z), (0.286, 0.055, 0.286), (0.965, 0.982, 1.0), LIGHT, 20, 6)
        b.box((0, 3.8, -23.86), (3.41, 7.61, 0.15), (0.082, 0.121, 0.201), LIGHT)
    else:
        b.box((0, 5.51, -12.68), (22, 11.2, 0.57), (0.178, 0.197, 0.235), CONCRETE)
        for s in [-1, 1]:
            for j in range(7):
                x = (4.31 + j * 0.168) * s
                b.pipe((x, 0, -12.186), (x, 10.741, -12.186), 0.062, iron, METAL)
            for j in [0, 1]:
                b.merge(fan(), T(6.35 * s, 3.69 + j * 2.61, -11.92) @ S(1.33))
        b.box((0, 4.546, -12.08), (8.682, 6.37, 0.324), ink, STEEL)
        b.box((0, 4.546, -11.84), (8.359, 6.196, 0.193), (0.115, 0.128, 0.146), RUBBER)
        for s in [-1, 1]:
            b.box((4.232 * s, 4.546, -11.713), (0.09, 6.29, 0.072), iron, METAL)
        for j in range(11):
            b.box(
                (0, j * 0.125, -10.71 - j * 0.173),
                (9.56, 0.135, 1.44),
                (0.213, 0.22, 0.246),
                CONCRETE,
            )
    return b


def hall(f, front=True):
    f.add(theatre(front), cast=False)
    if not front:
        f.add(glass(), T(0, 4.546, -11.719) @ S(8.265, 6.135, 1.72), cast=False)
