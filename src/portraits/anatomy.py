from .geom import *
from .mesh import grid

# Iris centres in the two measured reference poses. The eyes behind the frames
# stay recessed. A separate catchlight comes from the glass in front of them.
pupil = {2: ((348.4, 208.5), (523.0, 206.8)), 3: ((308.0, 212.0), (483.0, 205.0))}


def radius(k, x, y):
    (xl, yl), (xr, yr) = pupil[k]
    return np.minimum(np.hypot((x - xl) / 0.978, y - yl), np.hypot((x - xr) / 0.957, y - yr))


def refine(k, xyz, t, j):
    # Refine the curved surfaces while displaying the coarser control loops.
    parts = Mesh()
    tx, ty, s = pose(k)[:3]
    for mat in [3, 5, 19]:
        tri = t[j[t[:, 0]] == mat]
        q = np.c_[tri[::2, :3], tri[1::2, 2]]
        ids, mapping = np.unique(q.ravel(), return_inverse=True)
        p = xyz[ids].copy()
        q = mapping.reshape(-1, 4)
        x = tx + p[:, 0] * s
        y = ty - p[:, 1] * s
        z = p[:, 2]

        def g(x0, y0, sx, sy):
            return np.exp(-(((x - x0) / sx) ** 2) - ((y - y0) / sy) ** 2)

        f = ramp(-30, 12, z)
        if k == 2:
            # More exposed sclera on the sunlit side and a smaller triangular tear duct.
            p[:, 0] += f * (
                1.12 * g(519, 211, 51, 26) + 1.25 * g(548, 210, 22, 21) - 1.34 * g(480, 218, 21, 25)
            )
            p[:, 1] += f * (
                1.14 * g(518, 193, 49, 17) - 0.36 * g(513, 220, 32, 17) + 0.48 * g(342, 192, 31, 16)
            )
            if mat == 3:
                p[:, 2] += f * (
                    0.88 * g(505, 244, 47, 20)
                    - 0.47 * g(520, 253, 39, 10)
                    + 0.41 * g(356, 232, 65, 17)
                )
                p[:, 2] += f * (
                    0.75 * g(517, 153, 57, 13)
                    - 0.71 * g(461, 165, 8, 36)
                    - 0.69 * g(422, 166, 7, 28)
                )
                p[:, 2] += f * (
                    0.82 * g(428, 474, 40, 21)
                    - 0.78 * g(434, 450, 44, 14)
                    + 0.64 * g(442, 431, 50, 9)
                )
                p[:, 0] += (
                    ramp(555, 596, x)
                    * ramp(-25, -61, z)
                    * (0.73 * g(596, 318, 41, 46) - 0.71 * g(609, 242, 38, 32))
                )
                p[:, 2] += ramp(541, 581, x) * 1.1 * g(601, 234, 46, 23)
        else:
            p[:, 1] += f * (0.43 * g(300, 198, 48, 14) + 0.5 * g(482, 192, 42, 12))
            p[:, 2] += f * (
                1.51 * g(288, 282, 53, 52) + 1.22 * g(475, 286, 32, 46) - 0.86 * g(392, 429, 36, 13)
            )
            p[:, 0] += ramp(-40, -70, z) * (0.94 * g(151, 240, 23, 54) - 0.7 * g(189, 319, 20, 26))
            p[:, 2] += f * (
                0.77 * g(371, 364, 54, 11) + 0.54 * g(431, 370, 28, 10) - 0.73 * g(383, 382, 49, 7)
            )
        if mat != 19:
            p, q = subdiv(p, q)
            x = tx + p[:, 0] * s
            y = ty - p[:, 1] * s
            z = p[:, 2]
            f = ramp(-25, 8, z)
            if mat == 5:
                # Spherical corneal cap with raised central section and smoothly rolled limbus.
                dr = radius(k, x, y) / s
                p[:, 2] += (
                    0.58 * np.exp(-0.5 * (dr / 4.83) ** 2)
                    + 0.11 * np.exp(-(((dr - 5.0) / 1.13) ** 2))
                ) * ramp(-6.0, 6.0, z)
            else:
                for side, (a, b) in zip([-1, 1], pupil[k]):
                    e = (x - a) / 41.0
                    gate = np.exp(-((e / 0.97) ** 4)) * f
                    up = b - 13.0 + 12.0 * e**2 + 0.8 * side * e
                    low = b + 17.0 - 7.0 * e**2 - 1.6 * side * e
                    fold = -0.58 * np.exp(-(((y - up + 8.0) / 4.35) ** 2)) + 0.41 * np.exp(
                        -(((y - up + 3.0) / 3.7) ** 2)
                    )
                    bag = 0.47 * np.exp(-(((y - low - 5.0) / 7.0) ** 2)) - 0.48 * np.exp(
                        -(((y - low - 12.0) / 4.7) ** 2)
                    )
                    p[:, 2] += gate * (fold + bag)
                # Malar fold and philtrum. The smile line follows the nostril wing.
                center, mouth = (436, 415) if k == 2 else (399, 374)
                ampl = 1 if k == 2 else 0.69
                d = y - mouth
                p[:, 2] += (
                    ampl
                    * f
                    * (
                        0.32 * np.exp(-(((abs(x - center) - 8) / 5.7) ** 2))
                        - 0.49 * np.exp(-(((x - center) / 5.0) ** 2))
                    )
                    * np.exp(-(((d + 39) / 25.0) ** 2))
                )
                u = np.clip(1.0 + d / 80.0, 0.0, 1.0)
                a = 44.0 + 33.0 * (1.0 - (1.0 - u) ** 2)
                p[:, 2] -= (
                    ampl
                    * f
                    * 0.81
                    * np.exp(-(((abs(x - center) - a) / 7.7) ** 2) - ((d + 24.0) / 52.0) ** 2)
                )
        parts.add(p, q, (0.6, 0.52, 0.49), mat)
        if mat != 19:
            # Each child has two original edges incident on its old corner.
            parts.t[-1][::2, 3] = 4
            parts.t[-1][1::2, 3] = 2
    out, tri = parts.done()
    return out[:, :3].astype(float), tri, out[:, 3]
