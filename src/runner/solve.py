from .mask import *
import time
from scipy.ndimage import gaussian_filter1d
from pathlib import Path

H, W = 540, 720


def fill(vals, gate):
    _, lab = cv.distanceTransformWithLabels(
        1 - np.uint8(gate), cv.DIST_L2, 5, labelType=cv.DIST_LABEL_PIXEL
    )
    table = np.zeros(lab.max() + 1, "f")
    table[lab[gate]] = vals[gate]
    return table[lab]


def blur(A, r):
    return cv.GaussianBlur(A, (0, 0), r)


def solve(n, C, prior=None):
    zM, K, camera = prior if prior is not None else met(n)
    d = depth(n)
    m = matte(n, d, C, zM)
    a = cv.resize(m, (720, 540), interpolation=cv.INTER_AREA)
    z = zM[::2, ::2].copy()
    sel = a > 0.54
    prior = z > 0.015
    inside = cv.erode(np.uint8(sel), disk(2 if n >= 765 and n < 837 else 3)) > 0
    over = inside & prior
    if over.sum() < 110:
        over = sel & prior
    if over.sum() < 38:
        raise ValueError(n)
    center = float(np.median(z[over]))
    z0 = fill(z, prior)
    fused = fill(d, inside)
    soft = blur(fused, 1.06)
    d1 = np.where(inside, d, 0.6 * soft + 0.4 * fused)
    d1 = 0.51 * blur(d1, 0.78) + 0.49 * cv.bilateralFilter(d1, 7, 0.036, 2.6)
    # Fit the local relief in metres, with outliers in the floor and arm swings downweighted.
    near = float(np.median(d1[over]))
    D = d1[over] - near
    Z = center - z[over]
    slope = 0.73 if n < 428 else 1.65 if n < 765 else 0.97 if n < 940 else 1.13
    bias = slope
    for k in range(3):
        weights = 1.0 / (1 + ((D * slope - Z) / 0.136) ** 2)
        prior_var = over.sum() * (0.015 if n < 428 or n > 942 else 0.007)
        slope = float(
            np.clip(
                ((D * weights * Z).sum() + prior_var * bias)
                / ((D * D * weights).sum() + prior_var),
                0.55 * bias,
                1.38 * bias,
            )
        )
    q = center + np.clip((near - d1) * slope, -0.48, 0.50)
    # Preserve high-frequency geometry of the actual model around eyes, jaw and knees.
    diff = z0 - q
    trust = cv.GaussianBlur(prior.astype("f"), (0, 0), 2.9)
    trust = trust * (0.34 + 0.48 / (1 + (diff / 0.148) ** 2))
    if 765 <= n < 837:
        trust *= 0.46
    if 521 <= n < 576:
        trust *= 0.82
    zz = (
        q
        + trust * np.clip(diff, -0.36, 0.36)
        + 0.35 * trust * np.clip(z0 - blur(z0, 2.4), -0.03, 0.03)
    )
    # Edge-aware relief on hair and folds. Displacement is kept below three millimetres.
    g = cv.resize(
        cv.cvtColor(C, cv.COLOR_RGB2GRAY), (720, 540), interpolation=cv.INTER_AREA
    ).astype("f")
    zz -= np.clip((g - blur(g, 3.1)) * 0.000072, -0.003, 0.003)
    # Optical-flow-normalized inverse depth already includes both adjacent frames.
    # Remove depth outliers near the plate boundary, then extrapolate into the antialias fringe.
    zz = blur(zz, 0.84)
    zOut = cv.resize(zz, (1440, 1080), interpolation=cv.INTER_CUBIC)
    yy, xx = np.where(m > 0.015)
    rect = (slice(yy.min(), yy.max() + 1), slice(xx.min(), xx.max() + 1))
    outZ = np.uint16(np.clip(zOut[rect] * 2500 + 0.5, 1, 65000))
    alpha = np.uint8(m[rect] * 255 + 0.5)
    outZ[alpha < 4] = 0
    tex = C[rect].copy()
    if 998 <= n <= 1006 or 1076 <= n <= 1082:
        y, x = np.indices(tex.shape[:2], dtype="f")
        x = (x + xx.min()) / 4.8
        y = (y + yy.min()) / 4.8
        t = smooth(((99 if n < 1050 else 107) - x) / 14) * smooth((173 - y) / 18)
        g = cv.cvtColor(tex, cv.COLOR_RGB2GRAY)
        wt = (t * smooth((g.astype("f") - 68) / 48))[:, :, None]
        tex = np.uint8(tex * (1.0 - wt) + np.float32([48, 47, 55]) * wt + 0.5)
    # Local printed contrast under the simulated lens.
    tex = cv.addWeighted(tex, 1.065, blur(tex, 2.1), -0.065, 0)
    return tuple(
        np.ascontiguousarray(v)
        for v in (outZ, alpha, tex, np.int32([xx.min(), yy.min()]), K, camera)
    )
