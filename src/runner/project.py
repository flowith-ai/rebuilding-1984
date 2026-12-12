from .mask import *
from studio.look import factor
import ctypes as ct, time, math
from math import cos, sin, pi

cv.setNumThreads(3)
lib = ct.CDLL(str(CLOUD))


def ptr(x):
    return ct.c_void_p(x.ctypes.data) if x is not None else None


def span(n):
    j = next(i for i, (a, b) in enumerate(shots) if a <= n < b)
    a, b = shots[j]
    return j, float((n - a) / (b - a - 1))


def pose(x0, y0, z0, yaw, pitch=0, aim=None):
    U = np.array([[cos(yaw), 0, sin(yaw)], [0, 1, 0], [-sin(yaw), 0, cos(yaw)]])
    V = np.array([[1, 0, 0], [0, cos(pitch), -sin(pitch)], [0, sin(pitch), cos(pitch)]])
    R = V @ U
    center = np.array([x0, y0, z0])
    return np.ascontiguousarray(
        np.column_stack([R, (center if aim is None else aim) - R @ center]), dtype="f"
    )


def cloud(source, dest, cam, lens, stride=1, env=None, r=1.8):
    z, a, c, xy, K, _ = source
    K = K.astype("f")
    lens = np.asarray(lens, dtype="f")
    h, w = z.shape
    h1, w1 = dest.shape[:2]
    return lib.scatter(
        ptr(z),
        ptr(a),
        ptr(c),
        w,
        h,
        int(xy[0]),
        int(xy[1]),
        ptr(K),
        ptr(cam),
        ptr(lens),
        int(stride),
        w1,
        h1,
        ptr(env),
        ptr(dest),
        int(env is None),
        ct.c_float(r),
    )


@lru_cache(None)
def back():
    y, x = np.mgrid[:810, :1080].astype("f")
    v = np.exp(-(((x - 546) / 513.0) ** 2 + ((y - 382) / 578.0) ** 2))
    bg = np.array([10, 13, 18]) + v[:, :, None] * np.array([13, 18, 23])
    return np.uint8(bg)


def center(n, src):
    z, a, c, xy, K, _ = src
    j, t = span(n)
    xo, yo = xy
    zm = np.median(z[z > 0]) * 0.0004
    focal, cx, cy = K
    X, Y, h = [
        (710, 623, 966),
        (706, 590, 1060),
        (727, 690 - 60 * t, 902 + 149 * t),
        (690 + 14 * t, 785 + 13 * t, 262 + 144 * t * t),
        (858, 592, 1154),
        (791 - 55 * t, 565, 1240),
        (628 - 115 * t, 562, 1240),
    ][j]
    az = ((X - cx) * zm / focal, (Y - cy) * zm / focal, zm)
    return az, h


def inspection(n, src, yaw=None):
    j, t = span(n)
    a, h = center(n, src)
    z = src[0]
    K = src[4]
    if yaw is None:
        yaw = [
            -0.165 + 0.364 * t,
            0.17 - 0.366 * t,
            0.313 * sin(5.41 * t - 1.12),
            -0.28 + 0.62 * t,
            0.106 - 0.31 * t,
            -0.253 + 0.495 * t,
            0.263 * cos(pi * t),
        ][j]
    target = np.array([0.0, 0.0, a[2]])
    orbit = factor("runner_orbit")
    cam = pose(*a, yaw * orbit, 0.074 * sin(5 * t) * orbit, target)
    width = 1080
    height = 810
    img = back().copy()
    # A model-space ground grid with an independent orbit.
    step = [4, 4, 4, 1, 4, 4, 4][j]
    R = math.sqrt(0.57 + (0.442 * 810 * step / h) ** 2)
    lens = [
        K[0] * height / h,
        540,
        393,
        a[2],
        0.02
        + (
            0.95 * smooth((t - 0.22) / 0.46)
            if j in (2, 4)
            else 0.83 * (1.0 - smooth(t / 0.54))
            if j == 5
            else 0.0
        ),
    ]
    for ix in range(43, 1050, 62):
        for iy in range(40, 785, 62):
            cv.circle(img, (ix, iy), 1, (55, 66, 75), -1, cv.LINE_AA)
    num = cloud(src, img, cam, lens, step, None, R)
    return img, num, cam, lens


def remaster(n, src, background, env):
    j, t = span(n)
    z, a, c, xy, K, M = src
    background = background.copy()
    pivot, h = center(n, src)
    yaw = 0.0047 * sin(pi * t) * [-1, 1, -1, -1, 1, -1, 1][j]
    cam = pose(*pivot, yaw, 0.0014 * sin(pi * t))
    # Foot contact and broad ambient occlusion over the floor.
    if j in (2, 3):
        floorY = round(
            np.interp(
                n, [521, 528, 575, 765, 787, 810, 836], [1059, 1085, 1277, 887, 914, 950, 1027]
            )
        )
        xx, yy = np.meshgrid(np.arange(490, 948, dtype="f"), np.arange(810, 1080, dtype="f"))
        mid = 695 + 9 * t if j == 3 else 740.0
        sigma = 6 + 4 * t if j == 3 else 11
        shadow = np.exp(
            -(((xx - mid) / (49 + 34 * t)) ** 2) - ((yy - floorY) / (sigma * 1.36)) ** 2
        )
        background[810:, 490:948] = np.uint8(
            background[810:, 490:948] * (1.0 - 0.34 * shadow[:, :, None])
        )
    count = cloud(src, background, cam, K, 1, env)
    # Match the film response on both sides of the matte.
    if j == 3:
        v = np.linspace(0, 1, 1080, dtype="f")[:, None]
        bg = 0.09 * np.exp(-(((v - 0.811) / 0.047) ** 2)) + 0.048 * np.exp(
            -(((v - 0.42) / 0.059) ** 2)
        )
        background = cv.convertScaleAbs(background, alpha=1.074, beta=-6)
        background = np.uint8(np.clip(background * (1 + bg[:, :, None]), 0, 255))
    glare = cv.resize(
        cv.GaussianBlur(
            cv.resize(background, (288, 216), interpolation=cv.INTER_AREA), (0, 0), 3.4
        ),
        (1440, 1080),
    )
    background = cv.addWeighted(background, 0.985 if j <= 3 else 0.993, glare, 0.035, 0.0)
    grain = np.empty((648, 864), "uint8")
    cv.setRNGSeed(38643 + n)
    cv.randn(grain, 128.0, 2.71 if j == 2 else 2.22 if j >= 3 else 1.77)
    grain = cv.cvtColor(
        cv.resize(grain, (1440, 1080), interpolation=cv.INTER_CUBIC), cv.COLOR_GRAY2RGB
    )
    background = cv.addWeighted(background, 1.0, grain, 1.0, -128.0)
    return background, count
