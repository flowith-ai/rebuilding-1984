from players import *
from scipy.interpolate import PchipInterpolator


# Camera tracks are specified at the leading actor's head, in aperture coordinates.
# A later row crosses the eyeline as the dolly travels between the benches.
@lru_cache(None)
def tracking(i):
    paths = {
        10: [
            [576, 0.211, 0.231, 0.928],
            [584, 0.228, 0.221, 0.909],
            [591, 0.301, 0.212, 0.838],
            [598, 0.363, 0.187, 0.806],
            [603, 0.457, 0.164, 0.763],
            [612, 0.55, 0.154, 0.701],
            [621, 0.747, 0.113, 0.648],
            [628, 0.962, 0.071, 0.608],
            [634, 1.204, 0.024, 0.587],
            [642, 1.456, -0.02, 0.568],
            [652, 1.726, -0.05, 0.568],
        ],
        12: [
            [693, 0.689, 0.261, 0.72],
            [700, 0.872, 0.217, 0.659],
            [708, 1.186, 0.146, 0.613],
            [716, 1.476, 0.102, 0.588],
            [731, 2.17, 0.031, 0.541],
            [747, 3.088, -0.074, 0.49],
            [764, 4.45, -0.13, 0.421],
        ],
        25: [
            [1205, 0.177, 0.198, 1.23],
            [1222, 0.185, 0.197, 1.216],
            [1232, 0.206, 0.178, 1.157],
            [1241, 0.251, 0.179, 1.055],
            [1248, 0.358, 0.167, 0.982],
            [1253, 0.431, 0.132, 0.906],
            [1259, 0.613, 0.061, 0.743],
            [1265, 0.926, 0.014, 0.623],
            [1269, 1.165, -0.067, 0.562],
            [1275, 2.15, -0.093, 0.51],
            [1295, 4.0, -0.22, 0.39],
            [1422, 5.5, -0.27, 0.34],
        ],
    }
    d = np.asarray(paths[i])
    return PchipInterpolator(d[:, 0], d[:, 1:], axis=0)


def audience(f, n, i):
    end = i == 25
    dolly = n
    if end and n >= 1275:
        # Each new aisle reveals another block of seats.
        dolly = 1275.0
    u, w, h = tracking(i)(dolly)
    theta = 0.842 if i == 10 else 0.825 if i == 12 else 0.878
    d = (2.073 if i == 10 else 2.04 if i == 12 else 2.268) * h
    fw = v(sin(theta), 0, -cos(theta))
    lat = v(cos(theta), 0, sin(theta))
    eps = 0.041
    aim = v(0, 1.186 - (0.5 - w) * h, 0.048) - lat * ((u - 0.5) * h * 4 / 3)
    eye = aim - fw * d + v(0, eps, 0)
    # The blocks are separated by service aisles. Use a little vertical staggering to keep the far rows visible.
    if i == 10:
        k = (n - 576) / 76
        a1 = np.interp(n, [576, 601, 621, 636, 652], [0.063, 0.066, 0.149, 0.286, 0.39])
        scale = np.interp(n, [576, 620, 652], [1.69, 1.315, 1.148])
        b1 = np.interp(n, [576, 623, 652], [0.32, 0.336, 0.318])
    elif i == 12:
        a1 = np.interp(
            n, [693, 707, 717, 728, 745, 754, 764], [0.036, 0.085, 0.152, 0.258, 0.434, 0.57, 0.717]
        )
        scale = np.interp(n, [693, 707, 735, 764], [1.504, 1.4, 1.239, 0.936])
        b1 = np.interp(n, [693, 721, 764], [0.305, 0.288, 0.249])
    else:
        a1 = np.interp(dolly, [1205, 1241, 1253, 1268, 1275], [0.082, 0.105, 0.12, 0.186, 0.269])
        scale = np.interp(dolly, [1205, 1232, 1251, 1269, 1275], [2.24, 2.1, 1.85, 1.38, 1.28])
        b1 = np.interp(dolly, [1205, 1246, 1269], [0.32, 0.304, 0.271])
    if not end:
        if i == 10:
            scale *= 1.044
        scale *= 0.951
        b1 -= 0.008
    hall_anchor = eye + fw * 5.5
    # Low detail shells further back. Reconstruct the point on the full pinhole ray
    # from the chosen screen anchor and lens, then lay out equally spaced benches.
    from sets import theatre, fan

    f.add(theatre(True), T(-5.0, 0, -3.0), cast=False)
    if not end:
        for j in range(2):
            f.add(
                fan(),
                T(*(hall_anchor + lat * (-1.168) + v(0, 0.644 - 0.308 * j, 0)))
                @ Y(-theta)
                @ S(0.157),
                cast=False,
            )
    for j in range(10 if end else 5):
        if end and j > 0:
            # Continuous tracks on the succeeding benches. No wrap or temporal cuts.
            age = n - [1269, 1303, 1329, 1354, 1378, 1396, 1418, 1441, 1462, 1480][j]
            if age > 10:
                continue
            scale = np.interp(
                age,
                [-190, -100, -56, -39, -28, -18, -10, -6, 0, 8],
                [4.9, 3.09, 2.23, 1.84, 1.517, 1.309, 1.087, 0.984, 0.8, 0.654],
            )
            a1 = np.interp(
                age,
                [-190, -100, -56, -39, -28, -18, -10, -6, 0, 8],
                [-0.463, -0.256, -0.169, -0.058, 0.073, 0.201, 0.381, 0.648, 1.137, 2.117],
            )
            b1 = np.interp(
                age,
                [-190, -80, -40, -23, -12, 0, 8],
                [0.39, 0.347, 0.294, 0.273, 0.209, 0.107, -0.04],
            )
            D = d * scale / h
            r = eye + D * fw + lat * ((a1 - 0.5) * scale * 4 / 3)
            r[1] = 0
            r[2] -= 0.042
        elif j == 0:
            r = v(0.0, 0, 0)
        else:
            D = d * scale / h
            r = eye + D * fw + lat * ((a1 - 0.5) * scale * 4 / 3)
            r[1] = 0
            r[2] -= 0.06 + 1.11 * (j - 1)
        first = 0 if j == 0 else (-1 if end else -1 if i == 12 and j == 1 else -2 if j == 1 else -4)
        seed0 = 0
        for k in range(first, 10 if j == 0 else 12):
            pos = r + v(
                0.605 * k + (0.013 if j == 0 and k > 1 else -0.048 if j == 0 and k == 1 else 0.0),
                0,
                0.018 * sin(k * 1.67 + j),
            )
            if i == 10:
                if j == 0:
                    pos[0] -= min(3, k) * 0.014
                    pos[2] -= 0.019 * min(3, k)
                if j >= 1:
                    pos[0] += 0.032 + max(0, k) * 0.017
            z = (pos - eye) @ fw
            if z <= 0.32:
                continue
            x = (pos - eye) @ lat
            if abs(x) > 0.75 * z * h / d + 0.474:
                continue
            lod = (
                0
                if (j == 0 and k < 4) or (j == 1 and k <= 2)
                else 1
                if (end and k < 6) or (j < 4 and k < 8)
                else 2
            )
            seed = 23 + j * 13 + 7 * k + seed0
            lift = (
                0
                if j == 0
                else 1.189 - (0.5 - w) * h + eps * (1 - D / d) + (0.5 - b1) * scale - 1.189
            )
            lift = max(-0.187, min(0.28, lift))
            if end and j == 0 and k > 0:
                pos += v(-0.012 if k == 1 else 0.0, 0.0, -0.052 if k == 1 else 0.0)
            sit(f, n, pos[2], pos[0], lod, seed, post=end, row=j, place=k, base=lift)
    return eye, aim, h, d
