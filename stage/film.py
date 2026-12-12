from engine import *
from players import *
from seats import audience
from optics import offset, lookups
from procession import walk_man
from speaker import speakers, profiles
from sets import *
import sys, time, subprocess as sp

cuts = [
    0,
    105,
    183,
    196,
    274,
    295,
    377,
    415,
    428,
    521,
    576,
    653,
    693,
    765,
    837,
    862,
    943,
    959,
    972,
    1011,
    1058,
    1112,
    1142,
    1168,
    1184,
    1205,
    1423,
    1444,
    1519,
    1527,
]


def lerp(a, b, t):
    return a + (b - a) * t


def tc(n):
    return np.searchsorted(cuts, n, side="right") - 1


def fraction(n):
    i = tc(n)
    return (n - cuts[i]) / max(1, cuts[i + 1] - cuts[i] - 1)


@lru_cache(None)
def intro():
    db = np.load("tower.npz")
    v = db["v"]
    b = np.zeros((len(v), 12), "f")
    b[:, :3] = v[:, :3]
    b[:, 4:7] = v[:, 4:7]
    b[:, 8:11] = 0.4
    b[:, 11] = v[:, 3] + 1.0
    m = Mesh()
    m.v = [b]
    m.n = len(b)
    m.t = [db["t"].astype("i")]
    return m, db["x"]


def crane(f, n, mode, angle=0.0):
    m, x = intro()
    x = x[int(np.clip(round((n - 18) * 2), 0, 174))]
    f.add(m, cast=False)
    f.extra = x[1:-1]
    cam = x[-1].copy()
    eye = cam[:3, 3]
    target = eye - cam[:3, 2] * 20
    if angle:
        cam = cam @ T(angle * 6, 0, 0) @ Y(angle * 0.31)
    return f.draw(n, 0, eye, target, 20 * 1080 / 1300, mode=mode, cam=cam, lens=0, extent=40)


def broadcast(f, n, mode=0, angle=0):
    # Second camera on the presenter, with keyed consonants, vowels and breath
    vowel, h, x = speakers(n)
    x += 0.001 + 0.013 * float(smooth(1010, 1052, n)) * float(smooth(1064, 1058, n))
    jaw = 0.0012 + 0.023 * vowel + 0.001 * (0.5 + 0.5 * sin(n * 0.69))
    headM = (
        Y(h + 0.011 * sin(0.34 * n))
        @ X(-0.089 + 0.032 * sin(0.116 * n))
        @ Z(-0.029 + 0.016 * sin(n * 0.12))
    )
    f.add(
        head("b", 0),
        headM @ S(0.949, 1.0, 1.0),
        jaw=jaw,
        gaze=0.032 * cos(n * 0.124),
        wind=0.772 * float(bell((n - 911.0) / 1.6)),
    )
    return f.draw(
        n,
        9,
        (angle * 0.242, -0.054, 0.464),
        (x, -0.042, 0.004),
        0.148,
        mode=mode,
        key=(0.084, 0.716, 0.715),
        extent=0.188,
        lens=0,
    )


def phrase(n):
    return int(np.searchsorted([338, 428, 453, 512, 641, 895, 917, 945, 991, 1022, 1122], n))


def crowd(f, n, rows=8, cols=8, behind=False, side=False, post=False, start=0, where=0):
    for j in range(rows):
        for s in [-1, 1] if not side else [1]:
            for i in range(cols):
                x = (1.213 + 0.589 * i) * s if not side else -0.438 + 0.609 * i
                z = start - j * 0.904
                lod = 2
                if side:
                    lod = 0 if j == 0 and abs(x - where) < 3.31 else 1 if j < 2 else 2
                elif j < 2 and i <= 2:
                    lod = 1
                if behind and i > 5 + j:
                    continue
                sit(f, n, z, x, lod, 24 + i * 7 + j * 8 + 3 * s, post, behind)


def guards(f, n, z, spread=1):
    for j in range(4):
        x = [0.454, -0.462, 0.112, -0.696][j] * spread + (0.139 if j == 1 and n >= 837 else 0.0)
        walk(
            f,
            n,
            T(x, 0, z - j * 0.725)
            @ Y(0.104 * sin(n * 0.189 + j))
            @ Z(0.089 * sin(n * 0.136 + j * 2.1)),
            n * 0.193 + 1.86 * j,
            j,
            True,
            j > 2,
        )


def spin_keys(n):
    keys = [
        [943, 2.10, 0.482, 0.10, 0.502, 0],
        [949, 2.58, 0.012, 0.16, 0.502, 0],
        [954, 4.122, -0.609, 0.285, 0.456, 0],
        [960, 5.314, -0.47, 0.17, 0.515, 0],
        [966, 6.015, 0.45, 0.017, 0.553, 0],
        [972, 7.082, 1.07, -0.146, 0.54, 0],
        [978, 8.326, 0.695, 0.02, 0.543, 0],
        [984, 8.846, 0.278, 0.092, 0.522, 0],
        [992, 9.987, -0.528, 0.24, 0.49, 0],
        [998, 11.233, -0.444, 0.262, 0.51, 0],
        [1004, 12.52, 0.836, -0.044, 0.516, 0],
        [1010, 13.56, 1.31, -0.19, 0.57, 0],
        [1058, 14.41, 0.795, -0.097, 0.503, 0],
        [1064, 14.974, 0.289, 0.079, 0.537, 0],
        [1069, 15.66, -0.101, 0.176, 0.547, 0],
        [1074, 16.391, -0.533, 0.234, 0.508, 0],
        [1077, 17.308, -0.458, 0.226, 0.526, 0],
        [1080, 17.819, 0.427, 0.028, 0.534, 0],
        [1083, 17.538, 1.177, -0.186, 0.545, 0],
        [1086, 17.482, 1.583, -0.205, 0.553, 0],
        [1088, 17.56, 1.704, -0.178, 0.573, 0.08],
        [1093, 17.624, 1.793, -0.18, 0.529, 0.58],
        [1100, 17.702, 1.848, -0.192, 0.497, 0.898],
        [1111, 17.749, 1.88, -0.134, 0.514, 1.0],
    ]
    return spin_curve(float(n), str(keys))


@lru_cache(None)
def trajectory(k):
    import ast

    q = a(ast.literal_eval(k))
    return PchipInterpolator(q[:, 0], q[:, 1:], axis=0)


def spin_curve(n, k):
    return trajectory(k)(n)


def take(f, n, mode=0, angle=0.0):
    i = tc(n)
    t = fraction(n)

    def shoot(scene, eye, aim, height, **kw):
        if angle:
            if i in (5, 6):
                # The near figure walks past this low camera. Follow a curved dolly
                # beside the column and keep the optical centre clear of both legs.
                side = np.tanh(4.8 * angle)
                eye = a(eye) + a(
                    [(0.179 if side > 0 else 0.394) * side, 0.044 * side * side, 0.29 * side * side]
                )
                height *= 1.0 + 0.15 * abs(side)
            else:
                eye = xf(T(*aim) @ Y(angle) @ T(*(-a(aim))), eye)
                height *= 1 + 0.35 * abs(angle)
        dx, dy, k = offset(n, i if i > 0 else 1)
        if i in (0, 1):
            dy, k = 0.056, 0.0
        if i in (10, 12, 25):
            dx *= 0.25
            dy = 0.008
            k *= 0.227
        if i == 5:
            dx -= 0.018
            dy = -0.143
            k = -0.063
        correction = lookups("lens", i, n)
        if correction is not None:
            sx, sy, sf = correction
            dx += sx / 240.0
            dy += sy / 180.0
            k += 0.01 * sf
        return f.draw(n, scene, eye, aim, height / (1.0 + k), mode=mode, shift=(dx, dy), **kw)

    if i in (0, 1, 5, 6):
        scr = broadcast(f, n) if not mode and i != 6 else None
        passage(f, n)
        if i in (0, 1):
            k = (n - 105) / 77.0
            lead = -1.58 + (n - 105) * 0.0324
            # Track alongside the column with a slow increase in screen magnification.
            distance = 5.78 - 0.663 * k
            for j in range(13):
                walk_man(
                    f,
                    n,
                    T(-0.061 * min(1, j) + 0.073 * sin(j * 2.24), 0, lead - j * 0.816),
                    j,
                    1,
                    mask,
                )
            return shoot(
                1,
                (-0.966, 0.644, lead + distance),
                (-0.025, 0.642 - 0.082 * k, lead),
                2.109 - 0.239 * k,
                screen=scr,
                key=(0.906, 0.124, 0.361),
                strength=1.583,
                extent=2.36,
                anchor=(0.17, 0.95, lead),
                fill=(0.089, 0.107, 0.144, 0.071),
                fog=(0.142, 0.177, 0.239, 0.018),
                lens=5.1,
                exposure=1.0,
                bloom=0.338,
                aux=(0, 2.55, 0.5),
            )
        if i == 5:
            for j in range(14):
                z = 2.086 + (n - 295) * 0.034 - j * 0.945
                if z > 3.69:
                    continue
                walk_man(f, n, T(-0.092 + 0.019 * sin(j * 2.37), 0, z), j, 5, mask)
            return shoot(
                1,
                (-0.693, 0.203, 3.27),
                (-0.052, 1.118, -0.71),
                2.022,
                screen=scr,
                key=(0.923, 0.211, 0.354),
                strength=1.674,
                extent=2.55,
                fill=(0.081, 0.093, 0.115, 0.056),
                fog=(0.104, 0.105, 0.108, 0.012),
                lens=5.14,
                exposure=0.74,
                aux=(0, 1.86, 0.51),
            )
        for j in range(7):
            z = 1.479 + (n - 377) * 0.0368 - j * 0.847
            walk_man(f, n, T(-0.043, 0, z), j, 6, mask)
        return shoot(
            10,
            (-0.641, 0.211, 2.83),
            (0.016, 0.117, 0.91),
            0.557,
            key=(0.917, 0.093, 0.372),
            strength=2.53,
            fill=(0.068, 0.081, 0.106, 0.031),
            extent=2.0,
            fog=(0.179, 0.219, 0.337, 0.013),
            lens=19.0,
            exposure=0.953,
            aux=(0, 1.3, 0.5),
        )
    if i == 3:
        # Long lens, a procession crossing a narrow shaft of side light
        times = [196, 201, 209, 214, 221, 227, 232, 238, 245, 252, 261, 273]
        tracks = [
            [1.042, 1.07, 1.07, 1.14, 1.37, 1.5, 1.6, 1.8, 2, 2, 2, 2],
            [0.556, 0.574, 0.646, 0.747, 1.045, 1.126, 1.135, 1.131, 1.203, 1.35, 1.51, 1.75],
            [0.209, 0.186, 0.19, 0.317, 0.494, 0.555, 0.51, 0.481, 0.646, 0.874, 0.94, 1.01],
            [-0.05, -0.06, -0.046, 0.013, 0.14, 0.116, 0.091, 0.074, 0.281, 0.496, 0.495, 0.559],
            [-0.38, -0.38, -0.32, -0.23, -0.19, -0.18, -0.124, -0.109, 0.021, 0.102, 0.197, 0.199],
        ]
        for k in range(5):
            off = PchipInterpolator(times, tracks[k])(n)
            if off > 1.39 or off < -0.36:
                continue
            step = (n - 199) / 27.0 - k + 1
            z = 0.72 + 0.312 * step
            x = (
                0.008 * (k == 2)
                + 0.002 * (k == 3)
                + 0.044 * (k == 2) * float(bell((n - 248.0) / 8.37))
                + 0.014 * (k == 1) * float(bell((n - 204.0) / 6.1))
                + (off - 0.5) * 0.368 * (2.6 - z) / 1.86
                - 0.012
                - 0.013 * (k == 1) * float(smooth(205.0, 222.0, n))
            )
            if k == 1:
                x -= 0.014 * float(bell((n - 225.0) / 10.2)) + 0.021 * float(
                    bell((n - 207.0) / 6.2)
                )
            h = (
                1.648
                - 0.029 * float(k == 1) * float(bell((n - 222.0) / 6.57))
                + 0.008 * cos(n * 0.26 + k)
                + 0.0019 * sin(n * 0.078 + 1.51 * k)
            )
            # The camera tracks a row. Off-screen figures are still close
            # enough to occlude the adjacent shoulders and the light behind.
            if k in (0, 1, 2, 3, 4):
                dt = (
                    196,
                    201,
                    205,
                    210,
                    214,
                    218,
                    222,
                    227,
                    232,
                    238,
                    241,
                    245,
                    248,
                    252,
                    256,
                    261,
                    266,
                    270,
                    274,
                )
                lateral = [
                    (
                        -0.012,
                        -0.013,
                        -0.012,
                        -0.005,
                        0.017,
                        0.03,
                        0.03,
                        0.03,
                        0.03,
                        0.03,
                        0.03,
                        0.03,
                        0.03,
                        0.03,
                        0.03,
                        0.03,
                        0.03,
                        0.03,
                        0.03,
                    ),
                    (
                        0.02,
                        0.023,
                        0.014,
                        0.002,
                        0.013,
                        -0.005,
                        -0.009,
                        0.009,
                        -0.018,
                        -0.013,
                        -0.029,
                        -0.047,
                        -0.072,
                        -0.083,
                        -0.07,
                        -0.06,
                        -0.053,
                        -0.05,
                        -0.05,
                    ),
                    (
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        -0.021,
                        -0.065,
                        -0.066,
                        -0.103,
                        -0.119,
                        -0.127,
                        -0.137,
                        -0.106,
                        -0.083,
                    ),
                    (
                        0.033,
                        0.03,
                        0.017,
                        0.012,
                        0.01,
                        0.069,
                        0.11,
                        0.127,
                        0.131,
                        0.124,
                        0.083,
                        0.035,
                        0.021,
                        0.044,
                        0.034,
                        0.031,
                        0.008,
                        0.032,
                        0.062,
                    ),
                    (
                        0.03,
                        0.08,
                        0.05,
                        0.045,
                        0.058,
                        0.064,
                        0.077,
                        0.103,
                        0.115,
                        0.125,
                        0.089,
                        0.057,
                        0.053,
                        0.078,
                        0.067,
                        0.045,
                        0.019,
                        0.036,
                        0.08,
                    ),
                ]
                drop = [
                    (
                        0.017,
                        0.022,
                        0.02,
                        0.008,
                        0.004,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                    ),
                    (
                        0.062,
                        0.072,
                        0.066,
                        0.061,
                        0.058,
                        0.061,
                        0.049,
                        0.055,
                        0.069,
                        0.094,
                        0.092,
                        0.001,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                    ),
                    (
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.033,
                        0.062,
                        0.038,
                        -0.024,
                        -0.035,
                        -0.034,
                        -0.035,
                        -0.02,
                        0.029,
                    ),
                    (
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.083,
                        0.068,
                        0.056,
                        0.045,
                        0.038,
                        0.04,
                        0.031,
                        -0.015,
                        0.027,
                        0.126,
                    ),
                    (
                        0.02,
                        0.021,
                        0.026,
                        0.03,
                        0.03,
                        0.035,
                        0.054,
                        0.049,
                        0.046,
                        0.082,
                        0.079,
                        0.05,
                        0.062,
                        0.071,
                        0.079,
                        0.11,
                        0.113,
                        0.147,
                        0.156,
                    ),
                ]
                tr = trajectory(str([[a, b, c] for a, b, c in zip(dt, lateral[k], drop[k])]))(n)
                x += float(tr[0]) * 0.305 * (2.6 - z) / 1.86
                h -= float(tr[1]) * 0.229 * (2.6 - z) / 1.86
            yaw = 0.249 + 0.052 * (k == 3) + 0.067 * sin(n * 0.093 + 2 * k) + 0.034 * (k == 1)
            M = (
                T(x, h, z)
                @ S(1.051 if k == 2 else 0.957, 1.017, 1.023)
                @ Y(yaw)
                @ X(-0.011 + 0.021 * cos(n * 0.26 + k))
                @ Z(0.031 * sin(0.047 * n + k))
            )
            from twill import throat_m, portrait_coat

            f.add(
                portrait_coat(),
                T(x - 0.022, h - 0.723, z - 0.085) @ Y(0.138) @ S(0.926, 0.962, 0.975),
            )
            # Carry the upper neck with the head. Keep the spine underneath the ear.
            spinal = xf(M, (0.0, -0.105, -0.069))
            f.add(
                throat_m(k, 0, True),
                T(*(spinal + v(-0.001, 0.0, 0.005)))
                @ Y(yaw * 0.77)
                @ X(0.124)
                @ Z(-0.095)
                @ T(0.0, -0.588, 0.0),
                0.86,
            )
            f.add(
                head("m", 0, [1, 3, 6, 5, 4][k]),
                M,
                0.851 if k in (1, 2) else 0.67,
                jaw=0.00014,
                gaze=0.069 + 0.037 * sin(n * 0.127 + k),
                wind=0.841 * float(bell((n - 248.0 - k * 2.23) / 1.317)),
            )
            if k in (1, 4):
                f.add(mask(), M @ T(0.0, -0.006, -0.002))
        return shoot(
            2,
            (0.0, 1.568, 2.6),
            (0.0, 1.594, 0.741),
            0.229,
            focus=1.77 + 0.044 * sin(n * 0.21),
            lens=61.0,
            key=(0.938, -0.301, -0.075),
            strength=1.53,
            fill=(0.082, 0.097, 0.126, 0.039),
            extent=0.631,
            anchor=(0.0, 1.612, 0.795),
            fog=(0.294, 0.344, 0.479, 0.215),
            aux=(0, 1.838, 0.5),
            bloom=0.543,
        )
    if i in (2, 4, 7, 9, 13, 14, 16, 17, 18, 20):
        hall(f)
        if i in (2, 7, 9, 4, 14, 17):
            chase = i in (4, 14, 17)
            if i == 9:
                from kinematics import approach

                z = approach(n)
                guards(f, n, -21.23 + 2.1 * t)
                runner(f, n, T(0.014, 0, z), (n - 521) * 0.063 + 0.765)
                return shoot(
                    3,
                    (0.0, 0.786, -0.34),
                    (0.012, 1.275, -8.42),
                    2.124,
                    key=(0.895, 0.561, 0.048),
                    strength=1.74,
                    extent=1.31,
                    anchor=(0, 1, z),
                    focus=-z - 0.34,
                    lens=3.0,
                    fog=(0.312, 0.366, 0.492, 0.025),
                    aux=(0.504, 3.1, 0.16),
                    fill=(0.109, 0.121, 0.172, 0.04),
                    bloom=0.61,
                    exposure=0.922,
                )
            if chase:
                z = -8.89 + t * 1.506
                guards(f, n, z)
                return shoot(
                    12,
                    (0.022, 0.873, -4.015),
                    (0.053, 1.442, z - 0.48),
                    1.291 if i == 4 else 0.912,
                    key=(0.92, 0.65, 0.44),
                    anchor=(0.25, 1.3, z),
                    extent=1.28,
                    lens=18.0,
                    fill=(0.074, 0.096, 0.12, 0.013),
                    fog=(0.285, 0.332, 0.434, 0.024),
                    aux=(0.406, 4.25, 0.155),
                    bloom=0.816,
                    exposure=0.821,
                )
            z = -8.966 + 0.613 * t
            runner(
                f, n, T(0, 0, z), (n - 185) * 0.071 + 0.207 if i == 2 else (n - 415) * 0.057 + 0.281
            )
            return shoot(
                3,
                (-0.085, 1.047, -3.62),
                (0, 1.268, z),
                1.592 - 0.263 * t if i == 2 else 1.204 - 0.202 * t,
                key=(0.942, 0.532, -0.187),
                strength=1.86,
                extent=0.89,
                lens=16.0,
                fog=(0.262, 0.313, 0.425, 0.042),
                aux=(0.504, 4.74, 0.15),
                fill=(0.13, 0.129, 0.153, 0.052),
                bloom=0.33,
                exposure=1.058,
            )
        crowd(f, n, rows=6, cols=9, start=-2.81 if i != 13 else -1.29)
        if i == 13:
            z = -10.17 + 5.311 * t
            runner(f, n, T(0.0, 0, z), n * 0.067 + 0.21)
            return shoot(
                3,
                (0.118, 1.376, 3.24),
                (0.139, 2.432, -6.0),
                6.91,
                key=(0.712, 0.721, 0.069),
                extent=3.61,
                anchor=(0, 1, z),
                lens=2.0,
                fog=(0.171, 0.212, 0.282, 0.019),
                aux=(0.49, 3.44, 0.293),
                fill=(0.084, 0.096, 0.132, 0.024),
                bloom=0.643,
                exposure=0.906,
            )
        k = spin_keys(n)
        dx = np.interp(
            n,
            [943, 952, 959, 972, 983, 994, 1010, 1058, 1073, 1081, 1096, 1111],
            [
                0.038,
                0.093,
                0.162,
                -0.043,
                -0.032,
                -0.011,
                -0.073,
                -0.115,
                -0.06,
                0.053,
                0.004,
                -0.059,
            ],
        )
        runner(f, n, T(dx, 0.051, 0.0), n * 0.062, k)
        guards(f, n, -13.3 + (n - 943) * 0.051, 0.94)
        return shoot(
            6,
            (-0.463, 0.619, 2.23),
            (-0.139 + 0.279 * float(smooth(1058, 1083, n)), 1.15, 0.04),
            1.462 if n < 1058 else 1.436,
            key=(-0.775, 0.284, -0.548),
            strength=1.395,
            extent=1.495,
            lens=4.0,
            fill=(0.153, 0.165, 0.233, 0.062),
            fog=(0.231, 0.263, 0.356, 0.069),
            aux=(0.222, 1.32, 0.254),
            bloom=0.713,
            exposure=1.0,
            roll=-0.069,
        )
    if i in (10, 12, 25):
        end = i == 25
        eye, aim, h, focus = audience(f, n, i)
        return shoot(
            11 if end else 5,
            eye,
            aim,
            h,
            key=(0.911, 0.322, 0.219),
            strength=2.06 if not end else 1.246,
            fill=(0.036, 0.057, 0.086, 0.014),
            extent=3.52,
            anchor=aim,
            lens=6.87,
            fog=(0.698, 0.677, 0.682, 0.036),
            aux=(0, focus + 0.31, 0.4),
            bloom=0.591,
            exposure=0.918,
        )
    if i == 21:
        return shoot(8, (0, 0, 3), (0, 0, 0), 2.0)
    if i in (8, 11, 15, 19, 22, 23, 24):
        scr = broadcast(f, n) if mode == 0 else None
        hall(f, False)
        if i == 8:
            crowd(f, n, rows=10, cols=9, behind=True, start=1.0)
            eye = (-0.13, 1.778, 4.92)
            aim = (0, 0.616, -11.72)
            height = 20.97 - 0.49 * t
        elif i in (11, 24):
            crowd(f, n, rows=4, cols=6, behind=True, start=-5.32)
            eye = (7.911, 1.127, -1.444)
            aim = (0.796, 3.664, -11.71)
            height = 9.162
        elif i == 19:
            eye = (0.52, 4.37, -3.32)
            aim = (0.0, 4.652, -11.71)
            height = 6.024
        elif i == 24:
            crowd(f, n, rows=5, cols=4, behind=True, start=-3.13)
            eye = (2.49, 1.14, -0.984)
            aim = (0.74, 3.913, -11.71)
            height = 8.547
        else:
            crowd(f, n, rows=7, cols=6, behind=True, start=-2.333)
            eye = (-0.044, 0.563, 1.08)
            aim = (0.0, 3.61, -11.71)
            height = 8.738 + 0.053 * sin(n * 0.054)
        if i in (11, 15, 22, 23, 24):
            profiles(f, n, eye, aim, height)
        if i == 8:
            for s in [-1, 1]:
                for j in range(5):
                    d = [2.536, 3.667, 4.611, 6.12, 7.477][j] + 0.132 * s
                    x = (0.862 + 0.09 * sin(j * 6.9 + s)) * s
                    if i == 11:
                        x = eye[0] - 0.97 * d + 0.642 * s
                        d += 0.097
                    elif i == 24:
                        x += 1.4
                    if i == 8:
                        x *= 0.716
                        d += 1.27
                    if i == 8 or i == 11 or i == 24 or j < 2:
                        z = eye[2] - d
                        f.add(jacket(False, True), T(x, 0.898, z) @ Y(pi), 0.44)
                        for side in [-1, 1]:
                            f.add(
                                sleeve(0, False, True),
                                segment(
                                    (x + 0.208 * side, 1.372, z),
                                    (x + 0.259 * side, 1.006, z - 0.02),
                                ),
                                0.414,
                            )
                            f.add(
                                sleeve(1, False, True),
                                segment(
                                    (x + 0.259 * side, 1.006, z - 0.02),
                                    (x + 0.219 * side, 0.767, z - 0.044),
                                ),
                                0.414,
                            )
                            f.add(
                                sleeve(2, False, True),
                                segment((x + 0.106 * side, 0.927, z), (x + 0.112 * side, 0.412, z)),
                                0.393,
                            )
                            f.add(
                                sleeve(3, False, True),
                                segment((x + 0.112 * side, 0.412, z), (x + 0.132 * side, 0.068, z)),
                                0.393,
                            )
                        f.add(head("m", 1, 2 + j % 2), T(x, 1.615, z - 0.028) @ Y(pi), 0.54)
                    else:
                        sit(f, n, eye[2] - d, x, 1, j + 84, back=True)
        if i == 22 or i == 23:
            u = min(1.0, (n - 1142) / 25.0)
            if n < 1169:
                f.add(
                    prop(),
                    T(-0.463 + 0.42 * u, 5.466 - 1.352 * u, -6.27 - 5.258 * u)
                    @ Z(-1.244 + u * 4.47)
                    @ Y(0.42)
                    @ S(1.046),
                )
        return shoot(
            4 if i != 19 else 7,
            eye,
            aim,
            height,
            key=(0.277, 0.473, -0.88),
            strength=0.649,
            extent=7.0,
            anchor=(0, 1, -4),
            screen=scr,
            lens=2.2 if i != 19 else 0.0,
            fog=(0.207, 0.271, 0.428, 0.038 if i == 8 else 0.028 if i == 11 else 0.014),
            aux=(phrase(n), 1.994, 0.5 if i != 11 else 0.593),
            fill=(0.038, 0.05, 0.092, 0.013),
            bloom=0.542,
            exposure=0.823 if i == 8 else 0.974,
        )
    raise ValueError(n)
