from faces import *
from kinematics import perform, stride
from dynamics import dynamics, headset
from groom import groom
from sweep import grasp, continuous_leg
from anatomy import arm_skin, fingers

uniform = (0.441, 0.463, 0.513)
denim = (0.272, 0.307, 0.361)
ash = (0.49, 0.43, 0.405)
snow = (0.86, 0.872, 0.91)
scarlet = (0.758, 0.178, 0.075)


@lru_cache(None)
def jacket(guard=False, low=False):
    b = Mesh()
    coat = (0.113, 0.122, 0.148) if guard else uniform
    k = 16 if low else 48
    b.lathe(
        [
            (-0.171, 0.144, 0.105),
            (-0.163, 0.217, 0.156),
            (-0.142, 0.218, 0.157),
            (-0.119, 0.21, 0.152),
            (0.034, 0.196, 0.147),
            (0.141, 0.176, 0.141),
            (0.299, 0.195, 0.146),
            (0.421, 0.231, 0.149),
            (0.49, 0.25, 0.131),
            (0.542, 0.223, 0.123),
            (0.573, 0.151, 0.105),
            (0.592, 0.085, 0.081),
        ],
        coat,
        CLOTH,
        k,
        f=0.151,
        steps=18 if low else 59,
        seed=3,
        power=0.85,
    )
    b.lathe(
        [
            (0.524, 0.091, 0.089),
            (0.561, 0.14, 0.138),
            (0.574, 0.128, 0.111),
            (0.582, 0.113, 0.092),
            (0.596, 0.076, 0.069),
        ],
        coat,
        CLOTH,
        k,
        f=0.112,
        steps=9,
        seed=1,
    )
    if not low:
        # Placket, buttons, breast pocket and folded collar
        b.cord(
            [
                (0.005, y, r + 0.004)
                for y, r in [
                    (-0.145, 0.154),
                    (0.072, 0.147),
                    (0.31, 0.15),
                    (0.448, 0.159),
                    (0.54, 0.135),
                ]
            ],
            0.008,
            denim,
            CLOTH,
            7,
            16,
        )
        for i in range(6):
            y = -0.079 + i * 0.11
            b.orb((0.016, y, 0.155 + 0.01 * sin(7 * y)), (0.008, 0.008, 0.004), ink, STEEL, 10, 6)
        for s in (-1, 1):
            pts = [
                (0.015, 0.505, 0.151),
                (0.056, 0.487, 0.154),
                (0.107, 0.538, 0.104),
                (0.076, 0.59, 0.076),
                (0.051, 0.589, 0.123),
                (0.023, 0.501, 0.154),
            ]
            b.add(
                a(pts) * [s, 1, 1],
                [[0, 1, 4], [1, 2, 4], [2, 3, 4], [4, 5, 0]],
                a(coat) * 1.08,
                CLOTH,
            )
            b.cord(a(pts[:4]) * [s, 1, 1], 0.005, coat, CLOTH)
        b.box((0.087, 0.291, 0.127), (0.094, 0.126, 0.008), coat, CLOTH, Y(0.12))
        b.box((0.087, 0.351, 0.137), (0.102, 0.021, 0.012), a(coat) * 0.87, CLOTH, Y(0.12))
    if guard:
        b.lathe(
            [
                (0.012, 0.198, 0.151),
                (0.015, 0.216, 0.172),
                (0.071, 0.211, 0.162),
                (0.078, 0.192, 0.149),
            ],
            ink,
            RUBBER,
            24,
            power=0.86,
        )
        b.box((0, 0.046, 0.17), (0.104, 0.068, 0.021), silver, METAL)
        for s in (-1, 1):
            b.box((0.18 * s, 0.049, 0.111), (0.098, 0.133, 0.074), ink, RUBBER, Y(s * 0.35))
    return b


@lru_cache(None)
def helmet():
    m = Mesh()
    m.orb((0, 0, -0.056), (0.137, 0.171, 0.156), (0.065, 0.067, 0.079), RUBBER, 36, 19)
    m.lathe(
        [
            (-0.105, 0.143, 0.122, -0.032),
            (-0.098, 0.151, 0.124, -0.032),
            (0.006, 0.146, 0.144, -0.043),
            (0.019, 0.151, 0.139, -0.043),
            (0.035, 0.157, 0.161, -0.05),
            (0.051, 0.14, 0.128, -0.05),
        ],
        (0.094, 0.108, 0.13),
        GLASS,
        52,
    )
    for y in (0.023, 0.038):
        m.lathe([(y, 0.153, 0.163, -0.05), (y + 0.01, 0.153, 0.164, -0.05)], iron, METAL, 42)
    m.lathe(
        [
            (-0.089, 0.085, 0.087, -0.044),
            (-0.074, 0.142, 0.156, -0.033),
            (-0.067, 0.143, 0.157, -0.033),
            (0.041, 0.142, 0.168, -0.039),
        ],
        (0.16, 0.195, 0.253),
        GLASS,
        52,
    )
    for s in (-1, 1):
        m.box((s * 0.129, -0.025, 0.046), (0.014, 0.13, 0.029), iron, METAL)
        m.orb((s * 0.137, 0, -0.056), (0.018, 0.061, 0.058), ink, RUBBER)
    return m


@lru_cache(None)
def sleeve(part=0, guard=False, low=False):
    m = Mesh()
    r = [0.10, 0.087, 0.124, 0.105][part]
    cloth = (0.086, 0.092, 0.118) if guard else uniform if part < 2 else denim
    seq = [
        [
            (-0.21, 0.24),
            (-0.12, 0.73),
            (0.06, 1.005),
            (0.19, 1.04),
            (0.61, 0.88),
            (0.88, 0.85),
            (1.01, 0.78),
            (1.14, 0.05),
        ],
        [
            (-0.18, 0.24),
            (-0.04, 0.91),
            (0.18, 1.0),
            (0.41, 0.905),
            (0.82, 0.75),
            (0.89, 0.67),
            (0.99, 0.673),
            (1.004, 0.38),
        ],
        [(-0.21, 0.1), (-0.04, 0.936), (0.24, 1.0), (0.89, 0.774), (1.04, 0.785), (1.194, 0.14)],
        [
            (-0.142, 0.12),
            (-0.031, 0.921),
            (0.13, 0.994),
            (0.49, 0.85),
            (0.72, 0.88),
            (0.81, 0.938),
            (0.963, 0.825),
            (1.0, 0.665),
            (1.012, 0.13),
        ],
    ][part]
    m.lathe(
        [(y, u * r, u * r * (0.907 if part < 2 else 0.997)) for y, u in seq],
        cloth,
        CLOTH,
        12 if low else 42,
        f=0.129 if part != 3 else 0.139,
        steps=10 if low else 52,
        seed=part,
    )
    if part == 3:
        m.lathe(
            [
                (0.721, 0.085, 0.093),
                (0.743, 0.102, 0.106),
                (0.78, 0.11, 0.111),
                (0.889, 0.102, 0.104),
                (0.905, 0.096, 0.091),
                (0.908, 0.068, 0.071),
            ],
            a(uniform) * 0.89,
            CLOTH,
            28,
            f=0.031,
            steps=9,
        )
        m.lathe([(0.889, 0.104), (0.903, 0.103)], denim, CLOTH, 25)
    if part == 1:
        m.lathe(
            [(0.872, r * 0.71), (0.89, r * 0.78), (0.99, r * 0.72), (1, r * 0.56)],
            a(cloth) * 0.86,
            CLOTH,
            18,
            f=0.067,
        )
    if not low and part in (0, 1):
        # French seams on the sleeves and collapsed folds near the crook.
        pts = m.v[0][:, :3].reshape(52, 42, 3)
        for j in [5, 16, 33]:
            m.cord(pts[3:48, j], 0.0036, a(cloth) * 1.13, CLOTH, 6)
        for idx in [6, 8] if part == 0 else [42, 45]:
            m.cord(np.vstack([pts[idx], pts[idx, :1]]), 0.0035, a(cloth) * 0.904, CLOTH, 7)
    b, t = m.done()
    b[:, 7] = np.sin(b[:, 1] * pi) ** 2
    return m


@lru_cache(None)
def boot(sport=False, low=False):
    m = Mesh()
    # Toe to heel profile, padded sole and upper
    col = (0.935, 0.341, 0.184) if sport else (0.236, 0.251, 0.272)
    m.lathe(
        [
            (-0.087, 0.047, 0.115, 0.075),
            (-0.083, 0.067, 0.139, 0.07),
            (-0.065, 0.071, 0.141, 0.07),
            (-0.054, 0.068, 0.14, 0.07),
        ],
        (0.542, 0.44, 0.325) if sport else ink,
        RUBBER,
        18 if low else 32,
        power=0.71,
    )
    m.lathe(
        [
            (-0.063, 0.066, 0.137, 0.07),
            (-0.042, 0.069, 0.137, 0.069),
            (-0.017, 0.065, 0.115, 0.051),
            (0.018, 0.059, 0.079, 0.018),
            (0.059, 0.057, 0.061, 0.006),
            (0.072, 0.056, 0.058, 0.006),
        ],
        col,
        CLOTH if sport else RUBBER,
        16 if low else 28,
        power=0.76,
        steps=10,
    )
    if not low:
        for i in range(5):
            z = 0.061 + i * 0.018
            y = 0.043 - 0.7 * (z - 0.061)
            m.cord(
                [(-0.042, y - 0.01, z), (0, y + 0.002, z + 0.005), (0.042, y - 0.01, z - 0.006)],
                0.0037,
                snow if sport else iron,
                CLOTH,
                5,
            )
        if sport:
            for s in [-1, 1]:
                m.cord(
                    [(s * 0.061, 0, -0.006), (s * 0.063, -0.027, 0.055), (s * 0.064, -0.025, 0.14)],
                    0.006,
                    scarlet,
                    RED,
                )
        else:
            for i in range(12):
                m.box((0, -0.084, -0.041 + 0.0204 * i), (0.102, 0.008, 0.008), ink, RUBBER)
    return m


@lru_cache(None)
def hand(kind="m", low=False):
    m = Mesh()
    tone = flesh if kind == "f" else ink if kind == "g" else ash
    mat = SKIN if kind == "f" else RUBBER if kind == "g" else FACE
    if kind == "f":
        skin = (0.812, 0.497, 0.371)
        m.orb((0, 0.007, -0.014), (0.038, 0.037, 0.029), skin, SKIN, 22, 13)
        for i in range(4):
            x = (i - 1.5) * 0.0183
            length = [0.944, 1.0, 0.984, 0.859][i]
            pts = [
                (x * 0.871, 0.019, -0.019),
                (x, 0.038, 0.011),
                (x - 0.002, 0.032, 0.031),
                (x - 0.002, 0.009, 0.036),
                (x + 0.001, -0.018 * length, 0.029),
                (x + 0.003, -0.029 * length, 0.009),
                (x + 0.003, -0.023 * length, -0.005),
            ]
            radii = np.interp(
                np.arange(23),
                [0, 2, 5, 8, 12, 15, 17, 20, 22],
                [0.012, 0.012, 0.0112, 0.0108, 0.0094, 0.0092, 0.0082, 0.0073, 0.003],
            )
            m.cord(pts, radii * length, skin, SKIN, 13, 23)
            m.orb((x, 0.033, 0.013), (0.0105, 0.0079, 0.0091), skin, SKIN, 13, 9)
        m.cord(
            [
                (-0.018, 0.016, -0.014),
                (-0.032, -0.004, -0.018),
                (-0.039, -0.028, -0.002),
                (-0.024, -0.033, 0.008),
                (-0.013, -0.028, 0.01),
            ],
            np.linspace(0.015, 0.008, 17),
            skin,
            SKIN,
            11,
            17,
        )
        return m
    m.orb((0, 0.002, 0), (0.048, 0.038, 0.035), tone, mat, 14, 8)
    for j in range(4):
        x = (j - 1.5) * 0.02
        y = 0.002 * abs(j - 1)
        pts = [
            (x, 0.022 + y, 0.013),
            (x, 0.019 + y, 0.038),
            (x, -0.006, 0.042),
            (x, -0.024, 0.028),
            (x, -0.019, 0.014),
        ]
        m.cord(pts, 0.011 * (1 - 0.05 * (j == 3)), tone, mat, 6 if low else 9, 0 if low else 12)
    m.cord(
        [
            (-0.03, 0.008, -0.01),
            (-0.047, -0.012, 0.004),
            (-0.041, -0.029, 0.022),
            (-0.018, -0.029, 0.027),
        ],
        0.013,
        tone,
        mat,
        7,
        8,
    )
    return m


from benches import sit
from twill import smock, throat_m


@lru_cache(None)
def tunic(variant, low=False):
    lod = 2 if low else 1
    m = Mesh()
    m.merge(smock(variant, False, lod))
    m.merge(throat_m(variant, lod))
    return m


def bend(p, q, d, l1, l2):
    u = q - p
    t = max(1.0e-5, np.linalg.norm(u))
    u /= t
    h = np.clip((l1 * l1 + t * t - l2 * l2) / (2 * t), 0.0, l1)
    out = unit(d - u * (u @ d))
    return p + h * u + sqrt(max(0.0, l1 * l1 - h * h)) * out


def walk(f, n, root, phase, seed=0, guard=False, lod=False):
    t = phase
    scroll = sin(t * 2.0)
    jolt = -0.023 * cos(2 * t) if not guard else -0.042 * cos(2 * t)
    pel = v(0.014 * cos(t), 0.907 + jolt, 0)
    upper = root @ T(*pel) @ Y(0.124 * cos(t)) @ X(0.132 if guard else 0.018) @ Z(0.017 * sin(t))
    f.add(jacket(guard, lod) if guard else tunic(seed % 4, lod), upper, 0.873 + 0.123 * cos(seed))
    if guard:
        f.add(helmet(), upper @ T(0, 0.742, 0.027) @ X(-0.058))
    else:
        M = (
            upper
            @ T(0, 0.732, 0.058)
            @ Y(-0.119 * cos(t) + 0.059 * sin(seed * 4.2))
            @ X(-0.037 + 0.027 * scroll)
            @ T(0, 0, 0.075)
        )
        f.add(head("m", 2 if lod else 1, 1 + seed % 5), M, 0.844 + 0.14 * cos(seed * 0.4))
        if seed % 4 == 2:
            f.add(mask(), M)
    for s in [-1, 1]:
        a0 = t + (pi if s < 0 else 0)
        a0 = a0 % (2 * pi)
        w = a0 / pi
        if guard:
            foot = v(s * 0.12, 0.102 + 0.28 * max(0.0, -sin(a0)) ** 1.23, 0.349 * cos(a0) - 0.105)
        else:
            # Constant ground velocity in stance, Hermite return in swing
            foot = v(
                s * 0.121,
                0.088 + 0.112 * max(0.0, -sin(a0)) ** 1.35,
                0.289 * (1 - 2 * w) if w < 1 else -0.289 * cos(pi * (w - 1)),
            )
        hip = pel + v(0.092 * s, 0, 0.035 * s * cos(t))
        knee = bend(hip, foot, v(0.069 * s, 0, 1), 0.432, 0.439)
        arm = v(s * 0.211, 0.488, 0.0)
        if guard:
            el = arm + v(0.107 * s, -0.243, -0.08 - 0.186 * cos(a0))
            h = el + v(-0.102 * s, 0.146 - 0.16 * cos(a0), 0.245)
        else:
            el = arm + v(0.036 * s, -0.295, -0.063 - 0.115 * cos(a0))
            h = el + v(-0.015 * s, -0.255 + 0.028 * cos(a0), 0.079 - 0.12 * cos(a0))
        for i, (p, q) in enumerate([(arm, el), (el, h), (hip, knee), (knee, foot)]):
            f.add(sleeve(i, guard, lod), (upper if i < 2 else root) @ segment(p, q))
        f.add(
            boot(False, lod),
            root @ T(*foot) @ Y(0.065 * s) @ X((0.82 if guard else 0.31) * max(0.0, -sin(a0))),
        )
        f.add(
            hand("g" if guard else "m", lod),
            upper @ T(*(h + v(0, -0.024, 0.015))) @ Y(1.45 * s) @ Z(0.41),
        )


@lru_cache(None)
def mask():
    m = Mesh()
    # Costume for the front of the procession. The contour narrows
    # above the cheek and turns down into the corrugated lead.
    shell = (0.168, 0.181, 0.209)
    m.lathe(
        [
            (-0.112, 0.017, 0.019, 0.041),
            (-0.101, 0.032, 0.024, 0.043),
            (-0.084, 0.049, 0.028, 0.039),
            (-0.06, 0.047, 0.031, 0.037),
            (-0.032, 0.034, 0.029, 0.033),
            (-0.009, 0.024, 0.024, 0.03),
            (0.002, 0.018, 0.018, 0.026),
            (0.006, 0.004, 0.008, 0.024),
        ],
        shell,
        RUBBER,
        42,
        steps=39,
        power=0.846,
    )
    m.cord(
        [(0, -0.014, 0.057), (0, -0.048, 0.071), (-0.004, -0.073, 0.073), (0, -0.098, 0.07)],
        0.0027,
        iron,
        RUBBER,
        7,
        16,
    )
    for s in (-1, 1):
        m.cord(
            [
                (0.01 * s, 0.002, 0.044),
                (0.021 * s, -0.009, 0.047),
                (0.031 * s, -0.041, 0.056),
                (0.043 * s, -0.063, 0.052),
                (0.043 * s, -0.077, 0.049),
                (0.025 * s, -0.105, 0.047),
            ],
            0.0028,
            a([0.239, 0.262, 0.286]),
            RUBBER,
            7,
            21,
        )
        m.cord(
            [
                (0.033 * s, -0.069, 0.057),
                (0.056 * s, -0.052, 0.016),
                (0.068 * s, -0.037, -0.029),
                (0.073 * s, -0.021, -0.064),
                (0.058 * s, -0.042, -0.129),
            ],
            0.0059,
            ink,
            RUBBER,
            9,
            25,
        )
        m.cord(
            [(0.023 * s, -0.099, 0.053), (0.054 * s, -0.083, 0.02), (0.073 * s, -0.056, -0.041)],
            0.0046,
            iron,
            RUBBER,
            7,
            11,
        )
        m.orb((s * 0.041, -0.061, 0.055), (0.0042, 0.0087, 0.005), ink, RUBBER, 14, 9)
        m.orb((s * 0.053, -0.054, 0.023), (0.0048, 0.005, 0.005), silver, METAL, 14, 9)
    m.cord(
        [(0, -0.076, 0.058), (0, -0.087, 0.074), (0, -0.100, 0.076)], 0.014, shell, RUBBER, 16, 11
    )
    ts = np.linspace(0, 1, 253)
    line = PchipInterpolator(
        [0, 0.11, 0.227, 0.43, 0.72, 1.0],
        a(
            [
                [0, -0.091, 0.077],
                [0.002, -0.119, 0.073],
                [-0.016, -0.141, 0.059],
                [-0.066, -0.175, 0.047],
                [-0.084, -0.232, 0.016],
                [-0.071, -0.331, -0.013],
            ]
        ),
        axis=0,
    )(ts)
    m.cord(line, 0.0136 + 0.00148 * np.cos(ts * 82 * pi), (0.268, 0.308, 0.352), RUBBER, 16)
    return m


from costume import kit, pants
from neck import throat, shirt


@lru_cache(None)
def leg(idx):
    b = Mesh()
    seq = (
        [
            (0.144, 0.005),
            (0.234, 0.051),
            (0.307, 0.074),
            (0.399, 0.083),
            (0.507, 0.081),
            (0.674, 0.071),
            (0.794, 0.061),
            (0.861, 0.052),
            (0.934, 0.052),
            (0.991, 0.049),
            (1.067, 0.035),
            (1.095, 0.027),
            (1.122, 0.001),
        ]
        if not idx
        else [
            (-0.104, 0.002),
            (-0.047, 0.043),
            (0.04, 0.047),
            (0.215, 0.057),
            (0.31, 0.058),
            (0.64, 0.039),
            (0.81, 0.031),
            (1.022, 0.031),
        ]
    )
    b.lathe(
        [(q, r, r * (1.24 if not idx else 1.11), 0.011 * sin(5 * q)) for q, r in seq],
        flesh,
        SKIN,
        27,
        steps=24,
    )
    if idx:
        b.lathe(
            [(0.687, 0.031), (0.698, 0.042), (0.804, 0.038), (0.956, 0.036), (1.061, 0.042)],
            snow,
            WHITE,
            24,
            f=0.038,
            steps=18,
        )
        for j in [0.726, 0.777]:
            b.lathe([(j, 0.041), (j + 0.024, 0.04)], scarlet, RED, 24)
    return b


@lru_cache(None)
def prop():
    b = Mesh()
    b.lathe(
        [
            (-0.561, 0.002),
            (-0.558, 0.018),
            (-0.516, 0.016),
            (0.403, 0.014),
            (0.477, 0.018),
            (0.479, 0.002),
        ],
        (0.273, 0.181, 0.116),
        STEEL,
        21,
        Z(-pi / 2),
    )
    b.box((-0.51, 0, 0), (0.085, 0.173, 0.081), (0.186, 0.197, 0.216), STEEL)
    for s in [-1, 1]:
        b.box((-0.51, s * 0.084, 0), (0.085, 0.025, 0.086), iron, METAL)
    b.box((-0.564, 0, 0), (0.016, 0.042, 0.041), silver, METAL)
    return b


def runner(f, n, base, t, spin=None):
    phase = t * 2 * pi
    poses = perform(n, base, t, spin)
    if poses is not None:
        root, torso, hips, bar, M, hands, rc, phase = poses
    else:
        swing = cos(phase)
        bounce = -0.032 * cos(2 * phase)
        root = base @ T(0.016 * swing, bounce, 0)
        hips = root @ T(0, 0.843, 0) @ Y(-swing * 0.149)
        torso = (
            root
            @ T(0, 0.875, 0)
            @ Y(swing * 0.137)
            @ X(0.12 + 0.025 * sin(phase * 2))
            @ Z(-0.048 * swing)
            @ T(0, -0.875, 0)
        )
        turn = -0.047 * swing
        tilt = -0.093 + 0.022 * cos(phase * 2)
        bar = (
            torso
            @ T(0.071, 0.976 + 0.024 * sin(2 * phase - 0.4), 0.247 + 0.033 * cos(phase))
            @ Z(
                -0.203
                + 0.061 * sin(phase + 0.4)
                + (-0.231 * float(smooth(786.0, 823.0, n)) if 765 <= n < 837 else 0.0)
            )
            @ Y(0.098 * swing)
        )
        if 521 <= n < 576 or 765 <= n < 837:
            pitch = np.interp(
                n,
                [
                    521,
                    530,
                    538,
                    542,
                    548,
                    553,
                    557,
                    561,
                    567,
                    571,
                    575,
                    765,
                    782,
                    788,
                    795,
                    802,
                    809,
                    821,
                    831,
                    836,
                ],
                [
                    -0.012,
                    -0.201,
                    -0.15,
                    -0.088,
                    -0.008,
                    0.045,
                    -0.082,
                    -0.138,
                    -0.224,
                    -0.173,
                    -0.02,
                    -0.118,
                    -0.083,
                    -0.121,
                    -0.362,
                    -0.061,
                    0.05,
                    -0.291,
                    -0.357,
                    -0.18,
                ],
            )
            bar = (
                torso
                @ T(0.032, 0.975 + 0.036 * sin(2 * phase - 0.4), 0.269 + 0.018 * cos(phase))
                @ Z(pitch)
                @ Y(0.081 * swing)
            )
        hands = [xf(bar, (s * 0.302, 0, 0)) for s in [-1, 1]]
        M = torso @ T(0, 1.531, 0.074) @ Y(turn) @ X(tilt) @ Z(0.079 * sin(phase)) @ S(1.09)
        rc = None
    f.add(throat(kit(), torso, M), torso)
    f.add(shirt(kit()), torso, wind=0.42 + 0.37 * sin(phase))
    wires, lag = dynamics(n, torso, M)
    f.add(headset(wires), torso)
    air = float(smooth(1076, 1089, n)) * float(smooth(1118, 1104, n))
    blink = float(
        bell((n - 527.2) / 1.01)
        + 0.92 * bell((n - 985.2) / 1.16)
        + 0.72 * bell((n - 1075.0) / 1.19)
    )
    blink += 0.079 + 0.034 * cos(n * 0.268) + 0.073 * float(bell((n - 420.0) / 4.2)) + 0.067 * air
    blink = min(1.0, blink)
    # Air is drawn in as the jaw relaxes and the gaze anticipates the turn.
    jaw = (
        0.00104
        + 0.00143 * (1 + sin(0.294 * n - 0.43))
        + 0.0286 * air
        + 0.0052 * float(smooth(1095, 1106, n))
    )
    jaw += (
        0.00118 * float(bell((n - 426.9) / 3.4))
        + 0.00063 * (1 + sin(0.635 * n))
        + 0.0033 * float(bell((n - 425.4) / 2.73))
    )
    if n < 428:
        # Breath intake between strides, then a quick release of the lower lip.
        jaw += (
            0.0032
            + 0.0041 * float(bell((n - 193.4) / 2.8))
            - 0.0013 * float(bell((n - 419.3) / 1.8))
        )
        jaw += (
            0.00315
            + 0.00445 * float(bell((n - 423.5) / 2.55))
            + 0.0012 * float(bell((n - 187.0) / 2.5))
        )
        blink *= 0.51
    if 521 <= n < 576:
        jaw += 0.0036 + 0.0024 * cos(phase * 2.0 - 0.52)
        blink += 0.054 + 0.036 * cos(2 * phase + 0.27)
    fix = (
        0.028 * sin(n * 0.14)
        - 0.046 * float(smooth(418.5, 420.0, n))
        + 0.051 * float(smooth(421.0, 426.0, n))
    )
    fix += (
        0.091 * float(bell((n - 996.0) / 4.7))
        + 0.106 * float(bell((n - 1076.0) / 4.7))
        - 0.064 * air
    )
    f.add(head("f", 0), M, jaw=jaw, gaze=fix, wind=blink)
    groom(f, M, lag)
    if spin is None or n < 1083.75:
        mass = bar @ X(
            1.51 if 183 <= n < 196 or 415 <= n < 428 else 0.545 if spin is None else 0.064
        )
        if 183 <= n < 196 or 415 <= n < 428:
            mass = mass @ T(0.029, 0.0, 0.0) @ S(0.978, 0.661, 0.772)
        f.add(prop(), mass)
    legs = []
    for i, s in enumerate([-1, 1]):
        handpos = hands[i]
        shoulder = xf(torso, [s * 0.169, 1.314, 0.004])
        if spin is None:
            shoulder += torso[:3, :3] @ v(
                0.0017 * s, 0.006 * s * sin(phase + 0.53), 0.010 * s * cos(phase - 0.388)
            )
        else:
            elev = float(smooth(0.018, 0.385, handpos[1] - shoulder[1]))
            clavicle = unit(handpos - shoulder)
            shoulder += clavicle * (0.014 + 0.011 * elev) + torso[:3, :3] @ v(
                -0.009 * s * elev, 0.009 * elev, 0.009
            )
        pole = torso[:3, :3] @ v(s * 0.324, -0.643 if s < 0 else 0.32, -1.18)
        if spin is not None:
            pole = torso[:3, :3] @ v(s, -0.671, -0.368)
        if spin is not None:
            pole = torso[:3, :3] @ v(0.618 * s, -0.846, -0.47)
            if n > 1081.78:
                guide = rc[i][0] - shoulder
                w0 = float(smooth(1081.78, 1084.3, n))
                pole = (1.0 - w0) * pole + w0 * guide * 6.0
        elbow = bend(shoulder, handpos, pole, 0.283, 0.333)
        if rc is not None:
            goal, w = rc[i]
            if spin is None:
                # Preserve the photographed bend plane and correct the two bone lengths.
                direct = unit(handpos - shoulder)
                radius = goal - shoulder
                perp = radius - direct * (radius @ direct)
                exact = bend(shoulder, handpos, perp, 0.281, 0.303)
                elbow = 0.76 * goal + 0.24 * exact
            else:
                elbow = elbow * (1.0 - w) + goal * w
                # Radius and ulna keep a small bend even just before release.
                d = unit(handpos - shoulder)
                towards = 0.485 * handpos + 0.515 * shoulder
                tension = 0.94 * float(smooth(0.423, 0.592, np.linalg.norm(handpos - shoulder)))
                if s > 0 and n > 1081:
                    tension = max(tension, 0.816 * float(smooth(1081.0, 1085.0, n)))
                elbow = elbow * (1 - tension) + towards * tension
                if n >= 1083.75:
                    # Restore the elbow on a plane that follows the palm,
                    # while preserving its measured bend direction in the gate.
                    hint = goal - shoulder
                    fixed = bend(shoulder, handpos, hint - d * (d @ hint), 0.272, 0.323)
                    k = float(smooth(1083.75, 1086.0, n)) * (0.57 if s < 0 else 0.273)
                    elbow = elbow * (1.0 - k) + fixed * k
        wrist = handpos + unit(elbow - handpos) * 0.044
        f.add(arm_skin(torso, s, shoulder, elbow, wrist))
        if spin is not None and n >= 1083.75:
            f.add(fingers(s, torso, elbow, wrist, float(smooth(1083.75, 1093.0, n)) * 0.722, n))
        else:
            fingers1, H = grasp(s, bar, handpos, wrist, elbow, spin, n)
            f.add(fingers1, H)
        hip = xf(hips, (s * 0.082, 0, 0))
        h = phase + (pi if s < 0 else 0)
        if spin is None and n < 576:
            from footwork import running_leg

            knee, foot, ankle = running_leg(n, s, hip, root)
        elif spin is None:
            off, ankle = stride(n, s, phase)
            foot = xf(base, off)
            knee = bend(hip, foot, root[:3, :3] @ v(s * 0.048, 0, 1), 0.395, 0.397)
        else:
            from pivot import step

            knee, foot, ankle = step(n, s, hip, root)
            ankle = Y(-atan2(root[0, 2], root[2, 2])) @ ankle
        legs.append((hip, knee))
        f.add(continuous_leg(s, hip, knee, foot, hips))
        f.add(
            boot(True),
            T(*foot) @ frame(*root[:3, :3].T) @ ankle @ S(0.767 if n < 576 else 0.669, 1.0, 0.818),
        )
    f.add(pants(torso, hips, legs, n))
